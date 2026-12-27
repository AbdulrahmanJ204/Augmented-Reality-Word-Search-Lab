"""AR Word Search Lab: the window. It knows nothing about any algorithm.

Layout (like the Unity editor): top toolbar; camera views top left; timing, metrics and settings below them;
the inspector (pipelines, stages, sliders) on the right.
All processing runs in ui/engine.py on a background thread; this file only draws and sends commands.
"""

import copy
import json
import queue
import time
from dataclasses import asdict, fields
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.controller.config import ControllerConfig
from ar_wordsearch.controller.factory import DEFAULT_CHOICES
from ar_wordsearch.core import describe, get, names
from ar_wordsearch.evaluation import ConfusionMatrix, load_truth
from ar_wordsearch.input_source.camera import DEFAULT_BACKEND
from ar_wordsearch.models import PuzzleDefinition, State
from . import theme as T
from .engine import ROLES, Bundle, Engine, Slot
from .source_dialog import SourceDialog
from ar_wordsearch.testbench import TESTS

from .widgets import LAYOUTS, ImageView, ParamPanel, Slider, ViewerArea, fmt

ITEMS = ROLES + ["controller"]
BUDGET_MS = 1000 / 15  # the PDF's 15 FPS
PRESET_VERSION = 1
DEFAULT_PRESET_PATH = Path.home() / ".ar_wordsearch" / "default_preset.json"


def state_color(state: State) -> str:
    return {
        State.SEARCH: T.MUTED,
        State.LOCK: T.WARN,
        State.READ: T.WARN,
        State.TRACK: T.GOOD,
        State.LOST: T.BAD,
    }[state]


class Lab:
    def __init__(self, root: tk.Tk):
        self.root = root
        T.apply(root)
        root.title("AR Word Search Lab")
        root.geometry("1560x900")
        root.minsize(1100, 640)
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.puzzle = PuzzleDefinition("none", [])
        self.slots: list[Slot] = [Slot("A", Pipeline(build_stages(), self.puzzle))]
        self.selected_slot = "A"
        self.engine = Engine(self.slots)
        self.playing = False
        self.truth = None
        self._render_stub = False
        self._view_auto = True
        self.camera_names: list[str] = []
        self.view_label = ""
        self.views_by_slot: dict[str, dict] = {}
        self._seen_id = 0
        self._last_info = 0.0
        self._inspect_job = None
        self._last_bundle: Bundle | None = None
        self.panel_layout_var = tk.StringVar(value="Side-by-side")
        self._preview_slider_job: str | None = None
        self._updating_preview_slider = False
        self._experiment_frame_count = 0

        self._build_ui()
        self.source_dialog = SourceDialog(self)
        try:
            if DEFAULT_PRESET_PATH.exists():
                self._apply_preset_data(
                    json.loads(DEFAULT_PRESET_PATH.read_text(encoding="utf-8"))
                )
        except (OSError, ValueError, TypeError, KeyError) as error:
            self.status.set(f"Could not load startup preset: {error}")
        self._rebuild_slots_ui()
        self._on_role()
        self._update_marks()
        self.engine.start()
        T.title_bar(root)
        self.scan_cameras(DEFAULT_BACKEND)
        self.root.bind_all("<space>", self._on_space)
        self._poll()

    # =============================== layout ===============================

    def _build_ui(self) -> None:
        root = self.root
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self._build_topbar()

        def split(parent, orient):
            return tk.PanedWindow(
                parent,
                orient=orient,
                sashwidth=8,
                bg=T.BG,
                bd=0,
                sashrelief="flat",
                opaqueresize=False,
            )  # drag a thin line, relayout once on release (no lag)

        main = split(root, "horizontal")
        main.grid(row=1, column=0, sticky="nsew", padx=8, pady=8)
        work = split(
            main,
            "horizontal"
            if self.panel_layout_var.get() == "Side-by-side"
            else "vertical",
        )
        self.work_paned = work
        cameras = self._card(work, "Cameras", "SAGE")
        self._build_center(cameras).pack(fill="both", expand=True)
        self.camera_panel = cameras
        work.add(cameras, minsize=260, stretch="always")
        results = self._card(work, "Results", "PEACH")
        self._build_bottom(results).pack(fill="both", expand=True)
        self.results_panel = results
        # Keep enough room for the Results controls (including the Words path buttons)
        # on first launch. The sash is positioned after Tk has completed layout below.
        work.add(results, minsize=205, width=360, height=250, stretch="never")
        main.add(work, minsize=600, stretch="always")
        main.add(self._build_inspector(main), minsize=320, width=390, stretch="never")
        self.status = tk.StringVar(value="Pick a source to begin.")
        ttk.Label(
            root, textvariable=self.status, style="Bar.Muted.TLabel", padding=(14, 6)
        ).grid(row=2, column=0, sticky="ew")
        root.after_idle(self._position_results_panel)

    def _position_results_panel(self) -> None:
        """Set an initial size for the Results pane in the selected arrangement."""
        if not hasattr(self, "work_paned") or not self.work_paned.winfo_exists():
            return
        self.root.update_idletasks()
        width = self.work_paned.winfo_width()
        height = self.work_paned.winfo_height()
        if width < 700 or height < 300:
            self.root.after(100, self._position_results_panel)
            return
        if self.panel_layout_var.get() == "Side-by-side":
            self.work_paned.paneconfigure(self.camera_panel, minsize=360, stretch="always")
            self.work_paned.paneconfigure(self.results_panel, minsize=320, stretch="never")
            results_width = min(max(round(width * 0.36), 320), width - 360)
            self.work_paned.sash_place(0, width - results_width, 0)
        else:
            self.work_paned.paneconfigure(self.camera_panel, minsize=260, stretch="always")
            self.work_paned.paneconfigure(self.results_panel, minsize=205, stretch="never")
            self.work_paned.sash_place(0, 0, max(260, height - 245))

    def _set_panel_layout(self, layout: str) -> None:
        self.panel_layout_var.set(layout)
        self.work_paned.configure(
            orient="horizontal" if layout == "Side-by-side" else "vertical"
        )
        self.root.after_idle(self._position_results_panel)

    def _build_topbar(self) -> None:
        bar = ttk.Frame(self.root, style="Bar.TFrame", padding=(12, 8))
        bar.grid(row=0, column=0, sticky="ew")
        bar.columnconfigure((0, 2), weight=1, uniform="side")
        left, middle, right = (ttk.Frame(bar, style="Bar.TFrame") for _ in range(3))
        left.grid(row=0, column=0, sticky="w")
        middle.grid(row=0, column=1)
        right.grid(row=0, column=2, sticky="e")
        self.source_text = tk.StringVar(value="No source")
        self.words_text = tk.StringVar(value="No words")
        for text in (self.source_text, self.words_text):
            ttk.Button(
                left,
                textvariable=text,
                style="Chip.TButton",
                command=self.show_source_dialog,
            ).pack(side="left", padx=(0, 6))
        self.play_btn = ttk.Button(
            middle,
            text="Play",
            style="Accent.TButton",
            width=7,
            command=self.toggle_play,
        )
        self.play_btn.pack(side="left", padx=(0, 4))
        for text, command in (
            ("Step", lambda: self.engine.post(self.engine.step)),
            ("Prev", lambda: self.engine.post(self.engine.browse, -1)),
            ("Next", lambda: self.engine.post(self.engine.browse, 1)),
            ("Reset", self.reset),
        ):
            ttk.Button(
                middle, text=text, style="Ghost.TButton", width=5, command=command
            ).pack(side="left")

        self.force_var = tk.StringVar(value=State.SEARCH.value)
        self.record_var = tk.BooleanVar(value=False)
        self.debug_var = tk.BooleanVar(value=False)
        options = ttk.Menubutton(right, text="Options")
        options.pack(side="right")
        self.test_var = tk.StringVar(value="Test: off")
        test = ttk.Combobox(
            right,
            textvariable=self.test_var,
            values=list(TESTS),
            state="readonly",
            width=23,
        )
        test.pack(side="right", padx=(0, 8))
        test.bind("<<ComboboxSelected>>", self._on_test)
        self.menu = tk.Menu(options, tearoff=False, bd=0)
        force = tk.Menu(self.menu, tearoff=False, bd=0)
        for state in State:
            force.add_radiobutton(
                label=state.value,
                value=state.value,
                variable=self.force_var,
                command=lambda s=state: self.engine.post(self.engine.force, s),
            )
        self.menu.add_checkbutton(
            label="Debug images",
            variable=self.debug_var,
            command=lambda: setattr(self.engine, "debug", self.debug_var.get()),
        )
        self.menu.add_checkbutton(
            label="Record experiment",
            variable=self.record_var,
            command=lambda: self.engine.post(
                self.engine.set_record, self.record_var.get()
            ),
        )
        self.menu.add_command(
            label="Open experiment preview...",
            command=self.open_experiment_preview,
        )
        self.menu.add_cascade(label="Force state", menu=force)
        self.menu.add_separator()
        self.menu.add_command(label="Light mode", command=self.toggle_theme)
        self.theme_item = self.menu.index("end")
        options.configure(menu=self.menu)
        self._color_menus()
        self.perf_label = tk.Label(
            right, text="", bg=T.PANEL, fg=T.MUTED, font=("Segoe UI", 10)
        )
        self.perf_label.pack(side="right", padx=(0, 14))
        self.state_label = tk.Label(
            right, text="SEARCH", bg=T.PANEL, fg=T.MUTED, font=("Segoe UI", 11, "bold")
        )
        self.state_label.pack(side="right", padx=(0, 10))

    def _on_test(self, event=None) -> None:
        for slot in self.slots:
            slot.words = ""
        role = TESTS[self.test_var.get()]
        if role:
            self.role_var.set(role)
            self._on_role()
        self.view_label = ""
        self.engine.post(self.engine.set_test, role)

    def _color_menus(self) -> None:
        menus = [self.menu, *self.menu.winfo_children()]
        if hasattr(self, "preset_menu"):
            menus.append(self.preset_menu)
        if hasattr(self, "metric_menu"):
            menus.extend([self.metric_menu, *self.metric_submenus])
        for menu in menus:
            menu.configure(
                bg=T.RAISED,
                fg=T.TEXT,
                activebackground=T.ACCENT_DIM,
                activeforeground=T.TEXT,
                selectcolor=T.TEXT,
            )

    def _card(self, parent, title: str, marker: str) -> tk.Frame:
        """A bordered box with a header strip; the colored tab tells the areas apart."""
        box = tk.Frame(
            parent,
            bg=T.PANEL,
            highlightthickness=1,
            highlightbackground=T.BORDER,
            highlightcolor=T.BORDER,
        )
        head = tk.Frame(box, bg=T.RAISED)
        head.pack(fill="x")
        tk.Frame(head, bg=getattr(T, marker), width=6).pack(side="left", fill="y")
        tk.Label(
            head,
            text=title,
            bg=T.RAISED,
            fg=T.TEXT,
            font=("Segoe UI", 10, "bold"),
            padx=10,
            pady=4,
        ).pack(side="left")
        return box

    def _build_inspector(self, parent) -> ttk.Frame:
        left = ttk.Frame(parent, style="Panel.TFrame")
        left.configure(style="TFrame")
        pipes = self._card(left, "Pipelines", "LILAC")
        pipes.pack(fill="x")
        stages = self._card(left, "Stages", "LILAC")
        stages.pack(fill="x", pady=8)
        settings = self._card(left, "Parameters", "LILAC")
        settings.pack(fill="both", expand=True)
        head = ttk.Frame(pipes, style="Panel.TFrame", padding=(10, 6, 10, 0))
        head.pack(fill="x")
        ttk.Button(
            head, text="Remove", style="Ghost.TButton", command=self.remove_slot
        ).pack(side="right")
        ttk.Button(
            head, text="Duplicate", style="Ghost.TButton", command=self.duplicate_slot
        ).pack(side="right")
        preset_menu = tk.Menu(
            head, tearoff=False, bg=T.RAISED, fg=T.TEXT,
            activebackground=T.ACCENT_DIM, activeforeground=T.TEXT,
        )
        preset_menu.add_command(label="Save preset...", command=self.save_preset)
        preset_menu.add_command(label="Load preset...", command=self.load_preset)
        preset_menu.add_command(
            label="Set current as startup default", command=self.save_startup_preset
        )
        self.preset_menu = preset_menu
        ttk.Menubutton(
            head, text="Presets", style="Ghost.TMenubutton", menu=preset_menu
        ).pack(side="right", padx=(0, 4))
        self.chips = ttk.Frame(pipes, style="Panel.TFrame", padding=(14, 4, 12, 0))
        self.chips.pack(fill="x")
        self.slot_var = tk.StringVar(value="A")
        self.summary_var = tk.StringVar()
        ttk.Label(
            pipes,
            textvariable=self.summary_var,
            style="Panel.Muted.TLabel",
            padding=(14, 8, 14, 10),
            wraplength=340,
            font=("Segoe UI", 9),
        ).pack(fill="x")
        nav = ttk.Frame(stages, style="Panel.TFrame", padding=(8, 8))
        nav.pack(fill="x")
        nav.columnconfigure((0, 1), weight=1, uniform="nav")
        self.role_var = tk.StringVar(value=ROLES[0])
        self.nav_buttons = {}
        for index, role in enumerate(ITEMS):
            button = ttk.Radiobutton(
                nav,
                text=role,
                value=role,
                variable=self.role_var,
                style="Nav.TRadiobutton",
                command=self._on_role,
            )
            button.grid(row=index // 2, column=index % 2, sticky="ew", padx=2, pady=1)
            self.nav_buttons[role] = button
        main = ttk.Frame(settings, style="Panel.TFrame")
        main.pack(fill="both", expand=True)
        top = ttk.Frame(main, style="Panel.TFrame", padding=(14, 12, 14, 2))
        top.pack(fill="x")
        self.role_title = ttk.Label(top, text="", style="Title.TLabel")
        self.role_title.pack(side="left")
        self.impl_var = tk.StringVar()
        self.impl_box = ttk.Combobox(
            top, textvariable=self.impl_var, state="readonly", width=14
        )
        self.impl_box.pack(side="right")
        self.impl_box.bind("<<ComboboxSelected>>", self._on_impl)
        self.params = ParamPanel(main, self._on_param)
        self.params.pack(fill="both", expand=True)
        return left

    def _build_center(self, parent) -> ttk.Frame:
        center = ttk.Frame(parent, style="TFrame")
        bar = ttk.Frame(center, style="TFrame", padding=(12, 10, 12, 8))
        bar.pack(fill="x")
        ttk.Label(bar, text="View", style="Muted.TLabel").pack(side="left")
        self.view_var = tk.StringVar()
        self.view_box = ttk.Combobox(
            bar, textvariable=self.view_var, state="readonly", width=34
        )
        self.view_box.pack(side="left", padx=8)
        self.view_box.bind("<<ComboboxSelected>>", self._on_view)
        ttk.Button(
            bar, text="Save view", style="Ghost.TButton", command=self.save_view
        ).pack(side="left")
        self.layout_var = tk.StringVar(value=LAYOUTS[0])
        layout = ttk.Combobox(
            bar,
            textvariable=self.layout_var,
            values=LAYOUTS,
            state="readonly",
            width=13,
        )
        layout.pack(side="right")
        layout.bind(
            "<<ComboboxSelected>>",
            lambda e: self.viewer.set_layout(self.layout_var.get()),
        )
        ttk.Label(bar, text="Views", style="Muted.TLabel").pack(
            side="right", padx=(10, 6)
        )
        self.panel_layout_box = ttk.Combobox(
            bar,
            textvariable=self.panel_layout_var,
            values=("Stacked", "Side-by-side"),
            state="readonly",
            width=14,
        )
        self.panel_layout_box.pack(side="right", padx=(10, 4))
        self.panel_layout_box.bind(
            "<<ComboboxSelected>>",
            lambda _: self._set_panel_layout(self.panel_layout_var.get()),
        )
        ttk.Label(bar, text="Panels", style="Muted.TLabel").pack(side="right")
        self.hint = ttk.Label(bar, text="", style="Faint.TLabel")
        self.hint.pack(side="right")
        self.experiment_controls = ttk.Frame(bar, style="TFrame")
        self.experiment_frame_var = tk.StringVar(value="Frame —")
        self.experiment_slider_var = tk.DoubleVar(value=0.0)
        ttk.Label(
            self.experiment_controls,
            textvariable=self.experiment_frame_var,
            style="Muted.TLabel",
        ).pack(side="left", padx=(8, 4))
        self.experiment_slider = ttk.Scale(
            self.experiment_controls,
            from_=0,
            to=0,
            variable=self.experiment_slider_var,
            command=self._on_experiment_slider,
            length=170,
        )
        self.experiment_slider.pack(side="left")
        self.experiment_slider.bind(
            "<ButtonRelease-1>", self._seek_experiment_slider
        )
        self.viewer = ViewerArea(center, self.select_slot)
        self.viewer.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        return center

    def _build_bottom(self, parent) -> ttk.Frame:
        right = ttk.Frame(parent, style="Panel.TFrame")
        tabs = ttk.Frame(right, style="Panel.TFrame", padding=(10, 10, 10, 0))
        tabs.pack(fill="x")
        self.tab_var = tk.StringVar(value="Timing")
        for text in ("Timing", "Metrics", "Settings", "Words"):
            ttk.Radiobutton(
                tabs,
                text=text,
                value=text,
                variable=self.tab_var,
                style="Tab.TRadiobutton",
                command=self._show_tab,
            ).pack(side="left", padx=2)
        ttk.Separator(right).pack(fill="x", pady=(8, 0))
        self.tab_frames: dict[str, ttk.Frame] = {}

        frame = self.tab_frames["Timing"] = ttk.Frame(right, style="Panel.TFrame")
        timing_table = ttk.Frame(frame, style="Panel.TFrame")
        timing_table.pack(fill="both", expand=True, padx=(8, 8), pady=(8, 0))
        self.timing_tree = ttk.Treeview(timing_table, show="headings", selectmode="none")
        timing_y = ttk.Scrollbar(timing_table, orient="vertical", command=self.timing_tree.yview)
        timing_x = ttk.Scrollbar(timing_table, orient="horizontal", command=self.timing_tree.xview)
        self.timing_tree.configure(yscrollcommand=timing_y.set, xscrollcommand=timing_x.set)
        self.timing_tree.tag_configure("default", foreground=T.MUTED)
        self.timing_tree.tag_configure("total", foreground=T.TEXT)
        self.timing_tree.grid(row=0, column=0, sticky="nsew")
        timing_y.grid(row=0, column=1, sticky="ns")
        timing_x.grid(row=1, column=0, sticky="ew")
        timing_table.rowconfigure(0, weight=1)
        timing_table.columnconfigure(0, weight=1)
        self.budget_label = tk.Label(
            frame, text="", bg=T.PANEL, fg=T.MUTED, anchor="w", padx=14, pady=10
        )
        self.budget_label.pack(fill="x")

        frame = self.tab_frames["Metrics"] = ttk.Frame(right, style="Panel.TFrame")
        metrics_toolbar = ttk.Frame(frame, style="Panel.TFrame", padding=(10, 6, 10, 4))
        metrics_toolbar.pack(fill="x")
        ttk.Label(
            metrics_toolbar,
            text="Compare per-stage metrics",
            style="Panel.Muted.TLabel",
        ).pack(side="left", fill="x", expand=True)
        self.metric_filter_vars: dict[str, tk.BooleanVar] = {}
        self._metric_menu_keys: tuple[str, ...] = ()
        self.metric_menu = tk.Menu(
            self.root, tearoff=False, bg=T.RAISED, fg=T.TEXT,
            activebackground=T.ACCENT_DIM, activeforeground=T.TEXT,
        )
        self.metric_submenus: list[tk.Menu] = []
        self.metric_filter_button = ttk.Menubutton(
            metrics_toolbar, text="Show metrics", style="TMenubutton"
        )
        self.metric_filter_button["menu"] = self.metric_menu
        self.metric_filter_button.pack(side="right")
        self.metric_count_label = ttk.Label(
            frame, text="Enable Debug images or pause to collect metrics.",
            style="Panel.Faint.TLabel", anchor="w", padding=(12, 3),
        )
        self.metric_count_label.pack(fill="x")
        metrics_table = ttk.Frame(frame, style="Panel.TFrame")
        metrics_table.pack(fill="both", expand=True, padx=(8, 8), pady=(2, 8))
        self.metrics_tree = ttk.Treeview(
            metrics_table, show="tree headings", selectmode="none"
        )
        self.metrics_tree.tag_configure("metric", foreground=T.TEXT, font=("Segoe UI", 9))
        self.metrics_tree.tag_configure(
            "group", foreground=T.ACCENT, font=("Segoe UI", 9, "bold")
        )
        metrics_y = ttk.Scrollbar(
            metrics_table, orient="vertical", command=self.metrics_tree.yview
        )
        metrics_x = ttk.Scrollbar(
            metrics_table, orient="horizontal", command=self.metrics_tree.xview
        )
        self.metrics_tree.configure(
            yscrollcommand=metrics_y.set, xscrollcommand=metrics_x.set
        )
        self.metrics_tree.grid(row=0, column=0, sticky="nsew")
        metrics_y.grid(row=0, column=1, sticky="ns")
        metrics_x.grid(row=1, column=0, sticky="ew")
        metrics_table.rowconfigure(0, weight=1)
        metrics_table.columnconfigure(0, weight=1)
        self._metric_values: dict[str, dict[str, float]] = {}
        self._metric_error: str | None = None

        frame = self.tab_frames["Words"] = ttk.Frame(right, style="Panel.TFrame")
        self.word_matches: dict[str, object] = {}
        self.word_selection: dict[str, str] = {}
        self.word_filter_text = tk.StringVar()
        self.word_filter_status = tk.StringVar(value="All statuses")
        self.word_counts = tk.StringVar(value="Found 0   Uncertain 0   Missing 0")
        self.word_filter_text.trace_add("write", lambda *_: self._refresh_words())
        # Keep the requested path visible until the engine publishes a result
        # containing that selection. This prevents an older UI snapshot from
        # immediately reverting the label after a button click.
        self.pending_word_paths: dict[tuple[str, str], int] = {}
        self._updating_words = False

        word_summary = ttk.Frame(frame, style="Panel.TFrame", padding=(12, 8, 12, 2))
        word_summary.pack(fill="x")
        ttk.Label(
            word_summary, textvariable=self.word_counts, style="Panel.Muted.TLabel"
        ).pack(side="left")
        word_filter = ttk.Frame(frame, style="Panel.TFrame", padding=(10, 4, 10, 2))
        word_filter.pack(fill="x")
        ttk.Entry(word_filter, textvariable=self.word_filter_text).pack(
            side="left", fill="x", expand=True, padx=(0, 6)
        )
        self.word_filter_box = ttk.Combobox(
            word_filter,
            textvariable=self.word_filter_status,
            values=("All statuses", "Found", "Uncertain", "Missing"),
            state="readonly",
            width=14,
        )
        self.word_filter_box.pack(side="right")
        self.word_filter_box.bind("<<ComboboxSelected>>", lambda _: self._refresh_words())

        word_table = ttk.Frame(frame, style="Panel.TFrame")
        word_table.pack(fill="both", expand=True)
        self.word_tree = ttk.Treeview(
            word_table,
            columns=("word", "status", "paths"),
            show="headings",
            selectmode="browse",
            height=5,
        )
        self.word_tree.heading("word", text="Word", anchor="w")
        self.word_tree.heading("status", text="Status", anchor="center")
        self.word_tree.heading("paths", text="Paths", anchor="center")
        self.word_tree.column("word", width=180, anchor="w", stretch=True)
        self.word_tree.column("status", width=125, anchor="center", stretch=False)
        self.word_tree.column("paths", width=65, anchor="center", stretch=False)
        word_scroll = ttk.Scrollbar(word_table, orient="vertical", command=self.word_tree.yview)
        self.word_tree.configure(yscrollcommand=word_scroll.set)
        self.word_tree.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=(2, 2))
        word_scroll.pack(side="right", fill="y", padx=(0, 8), pady=(2, 2))
        self.word_tree.tag_configure("found", foreground=T.GOOD)
        self.word_tree.tag_configure("uncertain", foreground=T.WARN)
        self.word_tree.tag_configure("missing", foreground=T.MUTED)
        self.word_tree.bind("<<TreeviewSelect>>", self._on_word_selected)
        word_controls = ttk.Frame(frame, style="Panel.TFrame", padding=(10, 4, 10, 8))
        word_controls.pack(fill="x")
        self.word_path_label = ttk.Label(
            word_controls, text="Select a word", style="Panel.TLabel"
        )
        self.word_path_label.pack(side="left", expand=True, anchor="w")
        self.word_prev_btn = ttk.Button(
            word_controls, text="‹ Previous", style="Ghost.TButton",
            command=lambda: self._cycle_word_path(-1), state="disabled"
        )
        self.word_prev_btn.pack(side="right", padx=(6, 0))
        self.word_next_btn = ttk.Button(
            word_controls, text="Next ›", style="Ghost.TButton",
            command=lambda: self._cycle_word_path(1), state="disabled"
        )
        self.word_next_btn.pack(side="right")

        frame = self.tab_frames["Settings"] = ttk.Frame(right, style="Panel.TFrame")
        row = ttk.Frame(frame, style="Panel.TFrame", padding=(12, 8, 12, 4))
        row.pack(fill="x")
        self.all_settings = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            row,
            text="Show every setting",
            variable=self.all_settings,
            style="Panel.TCheckbutton",
            command=self._refresh_settings,
        ).pack(side="left")
        self.settings_tree = self._make_tree(frame)
        self._show_tab()
        return right

    def _make_tree(self, parent) -> ttk.Treeview:
        tree = ttk.Treeview(parent, show="headings", selectmode="none")
        tree.tag_configure("default", foreground=T.MUTED)
        tree.tag_configure("changed", foreground=T.TEXT)
        tree.tag_configure("diff", foreground=T.WARN)
        tree.tag_configure("total", foreground=T.TEXT)
        tree.pack(fill="both", expand=True, padx=(8, 4))
        return tree

    def _show_tab(self) -> None:
        for frame in self.tab_frames.values():
            frame.pack_forget()
        self.tab_frames[self.tab_var.get()].pack(fill="both", expand=True)

    # ================================ theme ================================

    def toggle_theme(self) -> None:
        colors = T.set_mode("light" if T.MODE == "dark" else "dark")
        T.apply(self.root)
        self._recolor(self.root, colors)
        for tree in (self.timing_tree, self.metrics_tree, self.settings_tree, self.word_tree):
            for tag, color in (
                ("default", T.MUTED),
                ("changed", T.TEXT),
                ("diff", T.WARN),
                ("total", T.TEXT),
            ):
                tree.tag_configure(tag, foreground=color)
        self.metrics_tree.tag_configure("metric", foreground=T.TEXT)
        self.metrics_tree.tag_configure("group", foreground=T.ACCENT)
        self.menu.entryconfigure(
            self.theme_item, label="Light mode" if T.MODE == "dark" else "Dark mode"
        )
        self._color_menus()
        T.title_bar(self.root)
        T.title_bar(self.source_dialog)

    def _recolor(self, widget, colors: dict[str, str]) -> None:
        """Plain tk widgets do not follow ttk styles, so their colors are swapped one by one."""
        for option in (
            "bg",
            "fg",
            "insertbackground",
            "highlightbackground",
            "highlightcolor",
        ):
            try:
                value = str(widget.cget(option))
                if value in colors:
                    widget.configure(**{option: colors[value]})
            except tk.TclError:
                pass
        if isinstance(widget, ttk.Combobox):  # its dropdown list is created once by Tk
            popdown = self.root.tk.call("ttk::combobox::PopdownWindow", widget)
            self.root.tk.call(
                f"{popdown}.f.l",
                "configure",
                "-background",
                T.RAISED,
                "-foreground",
                T.TEXT,
                "-selectbackground",
                T.ACCENT_DIM,
                "-selectforeground",
                T.TEXT,
            )
        if isinstance(widget, Slider):
            widget._redraw()
        if isinstance(widget, ImageView):
            widget._draw()
        for child in widget.winfo_children():
            self._recolor(child, colors)

    # ============================== pipelines ==============================

    def current_slot(self) -> Slot:
        return next(s for s in self.slots if s.name == self.selected_slot)

    def _rebuild_slots_ui(self) -> None:
        for child in self.chips.winfo_children():
            child.destroy()
        for slot in self.slots:
            ttk.Radiobutton(
                self.chips,
                text=slot.name,
                value=slot.name,
                variable=self.slot_var,
                style="Chip.TRadiobutton",
                command=lambda: self.select_slot(self.slot_var.get()),
            ).pack(side="left", padx=(0, 6))
        self.slot_var.set(self.selected_slot)
        self.viewer.set_slots([s.name for s in self.slots], self.selected_slot)
        self.hint.config(
            text="click an image to select its pipeline" if len(self.slots) > 1 else ""
        )
        columns = ["stage"] + [s.name for s in self.slots]
        for tree, first, label in (
            (self.timing_tree, 135, "Stage / metric"),
            (self.settings_tree, 150, "Setting"),
        ):
            tree.configure(columns=columns)
            for index, column in enumerate(columns):
                tree.heading(
                    column, text=label if index == 0 else column,
                    anchor="w" if index == 0 else "center",
                )
                tree.column(
                    column,
                    width=first if index == 0 else 90,
                    minwidth=first if index == 0 else 70,
                    anchor="w" if index == 0 else "center",
                    stretch=index == 0,
                )
        self._refresh_settings()
        if self._last_bundle is not None:
            results = [self._last_bundle.slots.get(s.name) for s in self.slots]
            self._update_metrics_table(results)

    def select_slot(self, name: str) -> None:
        self.selected_slot = name
        self.slot_var.set(name)
        self.viewer.mark_selected(name)
        self._show_params()
        self._update_marks()
        self._update_badges()
        self._refresh_words()

    def duplicate_slot(self) -> None:
        if len(self.slots) >= 6:
            return
        source = self.current_slot()
        base = source.pipeline
        stages = base.stages
        pipeline = Pipeline(
            build_stages(
                {r: s.name for r, s in stages.items()},
                {r: copy.deepcopy(s.config) for r, s in stages.items()},
            ),
            self.puzzle,
            copy.deepcopy(base.config),
        )
        name = next(
            letter for letter in "ABCDEF" if letter not in {s.name for s in self.slots}
        )
        self.slots.append(Slot(name, pipeline))
        self.selected_slot = name
        self._rebuild_slots_ui()
        self._show_params()
        self._update_marks()
        self.status.set(
            f"Pipeline {name} is a copy of {source.name} with the same settings. "
            "Change it, then compare."
        )
        self.request_inspect()

    def _preset_data(self) -> dict:
        return {
            "format_version": PRESET_VERSION,
            "puzzle": {
                "puzzle_id": self.puzzle.puzzle_id,
                "words": list(self.puzzle.words),
            },
            "pipelines": [
                {
                    "name": slot.name,
                    "stages": {
                        role: {
                            "implementation": stage.name,
                            "config": asdict(stage.config),
                        }
                        for role, stage in slot.pipeline.stages.items()
                    },
                    "controller": asdict(slot.pipeline.config),
                }
                for slot in self.slots
            ],
        }

    @staticmethod
    def _make_config(config_class, values: dict, label: str):
        if not isinstance(values, dict):
            raise ValueError(f"{label} config must be an object")
        allowed = {item.name for item in fields(config_class)}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown {label} settings: {', '.join(sorted(unknown))}")
        return config_class(**values)

    def _apply_preset_data(self, data: dict) -> None:
        if not isinstance(data, dict) or data.get("format_version") != PRESET_VERSION:
            raise ValueError(f"Unsupported preset version (expected {PRESET_VERSION})")
        puzzle_data = data.get("puzzle", {"puzzle_id": "none", "words": []})
        if not isinstance(puzzle_data, dict):
            raise ValueError("Preset puzzle must be an object")
        puzzle_id = puzzle_data.get("puzzle_id", "none")
        words = puzzle_data.get("words", [])
        if not isinstance(puzzle_id, str) or not isinstance(words, list) or not all(
            isinstance(word, str) for word in words
        ):
            raise ValueError("Preset puzzle ID and words have invalid types")
        puzzle = PuzzleDefinition(puzzle_id, words)
        pipeline_data = data.get("pipelines")
        if not isinstance(pipeline_data, list) or not 1 <= len(pipeline_data) <= 6:
            raise ValueError("Preset must contain between 1 and 6 pipelines")

        slots = []
        seen_names = set()
        for item in pipeline_data:
            if not isinstance(item, dict):
                raise ValueError("Each preset pipeline must be an object")
            name = item.get("name")
            if name not in tuple("ABCDEF") or name in seen_names:
                raise ValueError(f"Invalid or duplicate pipeline name: {name!r}")
            seen_names.add(name)
            stage_data = item.get("stages")
            if not isinstance(stage_data, dict) or set(stage_data) != set(ROLES):
                raise ValueError(f"Pipeline {name} must define every stage: {', '.join(ROLES)}")
            choices = {}
            configs = {}
            for role in ROLES:
                setting = stage_data[role]
                if not isinstance(setting, dict):
                    raise ValueError(f"{name}.{role} must be an object")
                implementation = setting.get("implementation")
                if not isinstance(implementation, str):
                    raise ValueError(f"{name}.{role} is missing its implementation")
                stage_class = get(role, implementation)
                config_values = setting.get("config", {})
                configs[role] = self._make_config(
                    stage_class.Config, config_values, f"{name}.{role}"
                )
                choices[role] = implementation
            controller = self._make_config(
                ControllerConfig,
                item.get("controller", {}),
                f"{name}.controller",
            )
            pipeline = Pipeline(build_stages(choices, configs), puzzle, controller)
            slots.append(Slot(name, pipeline))

        self.puzzle = puzzle
        self.slots[:] = slots
        self.selected_slot = slots[0].name
        self.words_text.set(f"{len(puzzle.words)} words")
        if hasattr(self, "source_dialog"):
            self.source_dialog.words_text.delete("1.0", "end")
            self.source_dialog.words_text.insert("1.0", "\n".join(puzzle.words))
            self.source_dialog.words_info.set(
                f"{puzzle.puzzle_id}: {len(puzzle.words)} words"
            )
        self.engine.post(self.engine.reset)
        if hasattr(self, "chips"):
            self._rebuild_slots_ui()
            self._show_params()
            self._update_marks()
            self._refresh_words()

    def _write_preset(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self._preset_data(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(path)

    def save_preset(self) -> None:
        path = filedialog.asksaveasfilename(
            parent=self.root,
            title="Save pipeline preset",
            defaultextension=".json",
            filetypes=[("JSON preset", "*.json")],
        )
        if not path:
            return
        try:
            self._write_preset(Path(path))
        except OSError as error:
            messagebox.showerror("Save preset", str(error), parent=self.root)
            return
        self.status.set(f"Saved preset: {path}")

    def save_startup_preset(self) -> None:
        try:
            self._write_preset(DEFAULT_PRESET_PATH)
        except OSError as error:
            messagebox.showerror("Startup preset", str(error), parent=self.root)
            return
        self.status.set(f"Saved startup default: {DEFAULT_PRESET_PATH}")

    def load_preset(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root,
            title="Load pipeline preset",
            filetypes=[("JSON preset", "*.json"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            self._apply_preset_data(data)
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror("Load preset", str(error), parent=self.root)
            return
        self.status.set(f"Loaded preset: {path}")

    def open_experiment_preview(self) -> None:
        folder = filedialog.askdirectory(
            parent=self.root, title="Open saved experiment"
        )
        if not folder:
            return
        try:
            manifest = json.loads(
                (Path(folder) / "manifest.json").read_text(encoding="utf-8")
            )
            if manifest.get("complete") is not True:
                raise ValueError("Experiment recording was not finalized")
            self._apply_preset_data(manifest)
        except (OSError, json.JSONDecodeError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror("Open experiment", str(error), parent=self.root)
            return
        self.record_var.set(False)
        self.view_label = ""
        self.role_var.set("render")
        self.engine.post(self.engine.open_experiment, folder)
        self.status.set(f"Opening experiment: {folder}")

    def remove_slot(self) -> None:
        if len(self.slots) <= 1:
            return
        self.slots[:] = [s for s in self.slots if s.name != self.selected_slot]
        self.selected_slot = self.slots[0].name
        self._rebuild_slots_ui()
        self._show_params()
        self._update_marks()
        self.request_inspect()

    # ======================== stage selection and tuning ========================

    def _on_role(self) -> None:
        self.engine.role = self.role_var.get()
        self.view_label = ""  # let the new stage choose its own view
        self._show_params()
        self.request_inspect()

    def _show_params(self) -> None:
        slot, role = self.current_slot(), self.role_var.get()
        if role == "controller":
            config = slot.pipeline.config
            self.impl_box.config(values=[], state="disabled")
            self.impl_var.set("")
            self.role_title.config(text="controller")
        else:
            stage = slot.pipeline.stages[role]
            config = stage.config
            self.impl_box.config(values=names(role), state="readonly")
            self.impl_var.set(stage.name)
            self.role_title.config(text=role + ("  (stub)" if stage.is_stub else ""))
        self.params.show(config)

    def _on_impl(self, event=None) -> None:
        slot, role = self.current_slot(), self.role_var.get()
        if (
            role == "controller"
            or self.impl_var.get() == slot.pipeline.stages[role].name
        ):
            return
        slot.pipeline.stages[role] = get(
            role, self.impl_var.get()
        )()  # fresh config with its defaults
        self._show_params()
        self._update_marks()
        self._refresh_settings()
        self.request_inspect()

    def _on_param(self, spec, value) -> None:
        self._update_marks()
        self._refresh_settings()
        self.request_inspect()

    def request_inspect(self) -> None:
        """Paused: re-run the selected stage on the current frame. Playing picks changes up by itself."""
        if self.playing:
            return
        if self._inspect_job is not None:
            self.root.after_cancel(self._inspect_job)
        self._inspect_job = self.root.after(
            150, self._send_inspect
        )  # wait while a slider is dragged

    def _send_inspect(self) -> None:
        self._inspect_job = None
        self.engine.role = self.role_var.get()
        self.engine.request_inspect()

    # ----- what is applied: markers, summary, settings table -----

    @staticmethod
    def _config_of(slot: Slot, role: str):
        return (
            slot.pipeline.config
            if role == "controller"
            else slot.pipeline.stages[role].config
        )

    def _changed(self, slot: Slot, role: str) -> int:
        config = self._config_of(slot, role)
        return sum(getattr(config, s.name) != s.default for s in describe(type(config)))

    def _update_marks(self) -> None:
        slot = self.current_slot()
        parts, total = [], 0
        for role in ITEMS:
            count = self._changed(slot, role)
            total += count
            text = role
            if count:
                text += f"   {count}"
            if role != "controller" and slot.pipeline.stages[role].is_stub:
                text += "   stub"
            self.nav_buttons[role].config(text=text)
            if (
                role != "controller"
                and slot.pipeline.stages[role].name != DEFAULT_CHOICES[role]
            ):
                parts.append(f"{role} uses '{slot.pipeline.stages[role].name}'")
        if not parts and not total:
            summary = f"Pipeline {slot.name}: every setting is at its default."
        else:
            summary = f"Pipeline {slot.name}: " + ", ".join(
                parts
                + (
                    [
                        f"{total} setting{'s' if total != 1 else ''} "
                        "changed from default"
                    ]
                    if total
                    else []
                )
            )
        self.summary_var.set(
            summary
            + "  Changed ones are highlighted; see the Settings tab to compare pipelines."
        )

    def _slot_settings(self, slot: Slot) -> dict[str, tuple[str, bool]]:
        out: dict[str, tuple[str, bool]] = {}
        for role in ITEMS:
            if role != "controller":
                stage = slot.pipeline.stages[role]
                out[role] = (stage.name, stage.name != DEFAULT_CHOICES[role])
            config = self._config_of(slot, role)
            for spec in describe(type(config)):
                value = getattr(config, spec.name)
                out[f"{role}.{spec.name}"] = (fmt(value), value != spec.default)
        return out

    def _refresh_settings(self) -> None:
        tree = self.settings_tree
        tree.delete(*tree.get_children())
        per_slot = [self._slot_settings(s) for s in self.slots]
        labels: list[str] = []
        for settings in per_slot:
            labels += [label for label in settings if label not in labels]
        for label in labels:
            cells = [settings.get(label, ("-", False)) for settings in per_slot]
            changed = any(c[1] for c in cells)
            if "." in label and not changed and not self.all_settings.get():
                continue
            tag = (
                "diff"
                if len({c[0] for c in cells}) > 1
                else "changed" if changed else "default"
            )
            tree.insert("", "end", values=[label, *[c[0] for c in cells]], tags=(tag,))

    # =============================== source ===============================

    def show_source_dialog(self) -> None:
        self.source_dialog.show()
        T.title_bar(self.source_dialog)

    def open_source(self, spec: str) -> None:
        self.view_label = ""
        self._hide_experiment_controls()
        self.status.set("Opening source...")
        self.engine.post(self.engine.open, spec, self.source_dialog.max_width())
        self.source_dialog.withdraw()

    def _on_experiment_slider(self, value: str) -> None:
        if self._updating_preview_slider or not self._experiment_frame_count:
            return
        if self._preview_slider_job is not None:
            self.root.after_cancel(self._preview_slider_job)
        frame_id = max(0, min(int(float(value)), self._experiment_frame_count - 1))
        self.experiment_frame_var.set(
            f"Frame {frame_id + 1} / {self._experiment_frame_count}"
        )
        self._preview_slider_job = self.root.after(
            90, lambda index=frame_id: self.engine.post(self.engine.seek_experiment, index)
        )

    def _seek_experiment_slider(self, event=None) -> None:
        if self._preview_slider_job is not None:
            self.root.after_cancel(self._preview_slider_job)
            self._preview_slider_job = None
        if self._experiment_frame_count:
            frame_id = max(
                0,
                min(
                    int(round(self.experiment_slider_var.get())),
                    self._experiment_frame_count - 1,
                ),
            )
            self.engine.post(self.engine.seek_experiment, frame_id)

    def _show_experiment_controls(self, details: dict) -> None:
        self._experiment_frame_count = int(details["frame_count"])
        maximum = max(0, self._experiment_frame_count - 1)
        self.experiment_slider.configure(from_=0, to=maximum)
        self._updating_preview_slider = True
        self.experiment_slider_var.set(0)
        self._updating_preview_slider = False
        self.experiment_frame_var.set(f"Frame 1 / {self._experiment_frame_count}")
        self.experiment_controls.pack(side="right", padx=(8, 0))

    def _hide_experiment_controls(self) -> None:
        self._experiment_frame_count = 0
        if self._preview_slider_job is not None:
            self.root.after_cancel(self._preview_slider_job)
            self._preview_slider_job = None
        self.experiment_controls.pack_forget()

    def scan_cameras(self, backend: str) -> None:
        self.engine.post(self.engine.scan, backend)

    def set_puzzle(self, puzzle: PuzzleDefinition) -> None:
        self.puzzle = puzzle
        for slot in self.slots:
            slot.pipeline.puzzle = puzzle
        self.words_text.set(f"{len(puzzle.words)} words")
        self.source_dialog.words_info.set(
            f"{puzzle.puzzle_id}: {len(puzzle.words)} words"
        )
        self.request_inspect()

    def load_truth(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.source_dialog,
            title="grid.txt (true letters, one row per line)",
            filetypes=[("Text", "*.txt"), ("All files", "*.*")],
        )
        if not path:
            return
        try:
            self.truth = load_truth(path)
        except (ValueError, OSError) as error:
            messagebox.showerror("Ground truth", str(error), parent=self.source_dialog)
            return
        self.clear_confusion()
        self.source_dialog.truth_info.set(
            f"{len(self.truth)}x{len(self.truth[0])} letters. "
            "Pick the view 'reader: confusion matrix'."
        )
        self.request_inspect()

    def save_confusion(self) -> None:
        slot = self.current_slot()
        matrix = slot.confusion if slot.confusion.readings else slot.single
        if matrix is None:
            messagebox.showinfo(
                "Confusion matrix",
                "Nothing to save yet: load a ground truth, then Play until "
                "the grid is read (or inspect the reader stage on a frame).",
                parent=self.source_dialog,
            )
            return
        paths = matrix.save(
            Path("results"), time.strftime(f"confusion_{slot.name}_%Y%m%d_%H%M%S")
        )
        self.status.set(
            f"Saved {', '.join(p.name for p in paths)} in the results folder"
        )

    def clear_confusion(self) -> None:
        for slot in self.slots:
            slot.confusion.clear()
            slot.single = None

    # =============================== transport ===============================

    def toggle_play(self) -> None:
        if self.playing:
            self.engine.post(self.engine.set_playing, False)
        elif self.engine.source is None and self.engine.frame is None:
            self.show_source_dialog()
        else:
            self.engine.post(self.engine.set_playing, True)

    def reset(self) -> None:
        self.engine.post(self.engine.reset)

    def _on_space(self, event) -> None:
        if event.widget.winfo_class() in (
            "Text",
            "TEntry",
            "Entry",
            "TCombobox",
            "TSpinbox",
        ):
            return
        self.toggle_play()

    # ================================ results ================================

    def _poll(self) -> None:
        try:
            while True:
                self._on_event(*self.engine.events.get_nowait())
        except queue.Empty:
            pass
        bundle = self.engine.latest
        if bundle is not None and self.engine.latest_id != self._seen_id:
            self._seen_id = self.engine.latest_id
            self._on_bundle(bundle)
        self.root.after(30, self._poll)

    def _on_event(self, kind: str, value) -> None:
        if kind == "source":
            if value is None:
                self.source_text.set("No source")
            else:
                length = f", {value.length} frames" if value.length else ""
                self.source_text.set(
                    f"{value.kind}  {value.name}  {value.width}x{value.height}"
                )
                self.status.set(
                    f"{value.kind}: {value.name}  {value.width}x{value.height}{length}"
                )
        elif kind == "status":
            self.status.set(value)
        elif kind == "error":
            self._show_error(value)
        elif kind == "playing":
            self.playing = value
            self.play_btn.config(text="Pause" if value else "Play")
        elif kind == "record":
            self.record_var.set(value)
        elif kind == "experiment":
            if value is None:
                self._hide_experiment_controls()
            else:
                self._metric_values = {}
                self._metric_order = []
                self._metric_menu_keys = ()
                self.metric_filter_vars.clear()
                self._metric_error = None
                self._show_experiment_controls(value)
        elif kind == "cameras":
            self.camera_names = [f"Camera {i}" for i in value]
            self.source_dialog.set_cameras(self.camera_names)
            self.status.set(
                f"{len(self.camera_names)} camera(s) found"
                if self.camera_names
                else "No camera found. Check that no other program uses it, then Rescan."
            )
        elif kind == "reset":
            self.state_label.config(text="SEARCH", fg=T.MUTED)
            self.perf_label.config(text="")

    def _show_error(self, text: str) -> None:
        self.status.set("ERROR: " + (text.strip().splitlines() or ["?"])[-1])
        self._metric_error = (text.strip().splitlines() or ["Pipeline error"])[-1]
        self.tab_var.set("Metrics")
        self._show_tab()

    def _on_bundle(self, bundle: Bundle) -> None:
        self._last_bundle = bundle
        live = bundle.mode == "live"
        preview = bundle.mode == "experiment"
        if preview and bundle.experiment is not None:
            frame_id = int(bundle.experiment["playback_index"])
            self._updating_preview_slider = True
            self.experiment_slider_var.set(frame_id)
            self._updating_preview_slider = False
            self.experiment_frame_var.set(
                f"Frame {frame_id + 1} / {self._experiment_frame_count}"
            )
            for slot_name, pipeline_data in bundle.experiment["pipelines"].items():
                words = pipeline_data.get("words", [])
                found = sum(word.get("status") == "found" for word in words)
                self_slot = next((slot for slot in self.slots if slot.name == slot_name), None)
                if self_slot is not None:
                    self_slot.words = f"{found}/{len(words)}"
        per_slot: dict[str, dict] = {}
        for slot in self.slots:
            result = bundle.slots.get(slot.name)
            if result is None:
                continue
            if result.error:
                self._show_error(f"Pipeline {slot.name}\n{result.error}")
            solver = result.results.get("solver")
            if solver is not None:
                matches = solver.output.matches
                slot.words = (
                    f"{sum(m.status == 'found' for m in matches)}/{len(matches)}"
                )
            per_slot[slot.name] = self._collect_views(slot, bundle, result, live)
        if not any(result and result.error for result in bundle.slots.values()):
            self._metric_error = None
        self.views_by_slot = per_slot
        self._refresh_words()
        labels: list[str] = []
        for views in per_slot.values():
            labels += [label for label in views if label not in labels]
        self.view_box["values"] = labels
        if self.view_label not in labels or (self._view_auto and live):
            self.view_label = self._preferred(labels, live)   # follows the state until the user picks a view
            self._view_auto = True
        self.view_var.set(self.view_label)
        self._show_views(bundle, live)
        self._update_info(bundle, live)

    def _preferred(self, labels: list[str], live: bool) -> str:
        if live and "AR output" in labels and not self._render_stub:   # a stub renderer draws nothing real
            return "AR output"
        role = self.role_var.get()
        for label in labels:
            if label.startswith(f"{role}: "):
                return label
        if role == "render" and "AR output" in labels:
            return "AR output"
        return (
            "Input frame" if "Input frame" in labels else (labels[0] if labels else "")
        )

    def _collect_views(self, slot: Slot, bundle: Bundle, result, live: bool) -> dict:
        frame, results = bundle.frame, result.results
        views = {"Input frame": frame.image}
        for role in ROLES:
            if role not in results:
                continue
            for name, image in results[role].debug_images.items():
                if not (
                    isinstance(image, np.ndarray)
                    and image.ndim in (2, 3)
                    and image.size
                ):
                    continue  # debug_images must be images, not numbers or None
                views[f"{role}: {name}"] = image
            if (
                role == "grid" and bundle.debug
            ):  # a convenience drawn by the UI, not by the stage
                grid = results["grid"].output
                if grid.found and grid.corners is not None:
                    overlay = frame.image.copy()
                    cv2.polylines(
                        overlay,
                        [grid.corners.astype(np.int32).reshape(-1, 1, 2)],
                        True,
                        (0, 255, 0),
                        3,
                    )
                    views["grid: corners on frame"] = overlay
        if self.truth is not None and bundle.mode != "experiment":
            if live:
                if "reader" in results:
                    slot.confusion.add(
                        results["reader"].output, self.truth, f"frame {frame.frame_id}"
                    )
                if slot.confusion.readings:
                    views["reader: confusion matrix"] = slot.confusion.render()
            elif "reader" in results:
                single = ConfusionMatrix()
                if (
                    single.add(
                        results["reader"].output, self.truth, f"frame {frame.frame_id}"
                    )
                    is not None
                ):
                    views["reader: confusion matrix"] = single.render()
                    slot.single = single
        self._render_stub = bool(getattr(slot.pipeline.stages.get("render"), "is_stub", False))
        if bundle.mode == "experiment":
            rendered = bundle.preview_images.get(slot.name)
            if rendered is not None:
                views["AR output"] = rendered
        elif "render" in results and results["render"].output is not None:
            views["AR output"] = results["render"].output.image
        return views

    def _show_views(self, bundle: Bundle, live: bool) -> None:
        images, captions = {}, {}
        for slot in self.slots:
            images[slot.name] = self.views_by_slot.get(slot.name, {}).get(
                self.view_label
            )
            result = bundle.slots.get(slot.name)
            caption = slot.name
            if (
                bundle.mode in ("live", "experiment")
                and result is not None
                and result.state is not None
            ):
                caption += f"   {result.state.value}   {result.fps:.0f} fps"
            if slot.words:
                caption += f"   words {slot.words}"
            if result is not None and result.note:
                caption += f"   {result.note}"
            captions[slot.name] = caption
        self.viewer.show(images, captions)

    def _solution_for_slot_result(self, result):
        if result is None:
            return None
        if getattr(result, "solution", None) is not None:
            return result.solution
        solver = result.results.get("solver")
        return solver.output if solver is not None else None

    def _refresh_words(self) -> None:
        """Refresh the Words tab from the currently selected pipeline's latest result."""
        if not hasattr(self, "word_tree"):
            return
        bundle = self._last_bundle
        result = bundle.slots.get(self.selected_slot) if bundle else None
        solution = self._solution_for_slot_result(result)
        matches = list(getattr(solution, "matches", []) or [])
        selection = self.word_tree.selection()
        selected_match = self.word_matches.get(selection[0]) if selection else None
        previous_word = self.word_selection.get(
            self.selected_slot,
            getattr(selected_match, "word", None),
        )
        for match in matches:
            key = (self.selected_slot, str(getattr(match, "word", "")))
            pending = self.pending_word_paths.get(key)
            if pending is not None and getattr(match, "selected_path", 0) == pending:
                self.pending_word_paths.pop(key, None)
        self.word_matches = {str(i): match for i, match in enumerate(matches)}
        counts = {
            status: sum(getattr(match, "status", "missing") == status for match in matches)
            for status in ("found", "uncertain", "missing")
        }
        self.word_counts.set(
            f"Found {counts['found']}   ·   Uncertain {counts['uncertain']}   ·   "
            f"Missing {counts['missing']}"
        )
        query = self.word_filter_text.get().strip().casefold()
        status_filter = self.word_filter_status.get().casefold()
        visible_matches = {
            iid: match
            for iid, match in self.word_matches.items()
            if query in str(getattr(match, "word", "")).casefold()
            and (
                status_filter == "all statuses"
                or getattr(match, "status", "missing") == status_filter
            )
        }

        self._updating_words = True
        try:
            self.word_tree.delete(*self.word_tree.get_children())
            selected_iid = None
            for iid, match in visible_matches.items():
                paths = len(getattr(match, "paths", []) or [])
                status = str(getattr(match, "status", "missing"))
                word = str(getattr(match, "word", ""))
                status_label = "? Uncertain" if status == "uncertain" else status.capitalize()
                self.word_tree.insert(
                    "", "end", iid=iid,
                    values=(word, status_label, paths),
                    tags=(status if status in ("found", "uncertain", "missing") else "missing",),
                )
                if word == previous_word and selected_iid is None:
                    selected_iid = iid
            if selected_iid is None and visible_matches:
                selected_iid = next(
                    (
                        iid
                        for iid, match in visible_matches.items()
                        if getattr(match, "status", "missing") == "uncertain"
                    ),
                    next(iter(visible_matches)),
                )
            if selected_iid is not None:
                self.word_tree.selection_set(selected_iid)
                self.word_tree.focus(selected_iid)
                self.word_selection[self.selected_slot] = str(
                    getattr(visible_matches[selected_iid], "word", "")
                )
            elif self.word_matches:
                self.word_tree.insert(
                    "", "end", values=("No words match these filters", "", "")
                )
        finally:
            self._updating_words = False
        self._update_word_controls()

    def _selected_word_match(self):
        selection = self.word_tree.selection() if hasattr(self, "word_tree") else ()
        return self.word_matches.get(selection[0]) if selection else None

    def _on_word_selected(self, event=None) -> None:
        if self._updating_words:
            return
        match = self._selected_word_match()
        if match is not None:
            self.word_selection[self.selected_slot] = match.word
        self._update_word_controls()

    def _update_word_controls(self) -> None:
        match = self._selected_word_match()
        if match is None:
            text = (
                "No words match these filters"
                if self.word_matches
                else "No solver results yet"
            )
            self.word_path_label.config(text=text, style="Panel.Muted.TLabel")
            self.word_prev_btn.config(state="disabled")
            self.word_next_btn.config(state="disabled")
            return
        paths = getattr(match, "paths", []) or []
        count = len(paths)
        key = (self.selected_slot, match.word)
        index = self.pending_word_paths.get(
            key, getattr(match, "selected_path", 0)
        ) if count else 0
        status = str(getattr(match, "status", "missing"))
        status_text = "? UNCERTAIN" if status == "uncertain" else status.upper()
        word = str(getattr(match, "word", ""))
        if count:
            index = max(0, min(index, count - 1))
            path_text = f"Path {index + 1} of {count}"
        else:
            path_text = "No path"
        cells = getattr(match, "cells", []) or []
        location = ""
        if cells:
            row, col = cells[0]
            location = f"  ·  Start {row + 1},{col + 1}"
            direction = getattr(match, "direction", None)
            direction_names = {
                (-1, 0): "N", (1, 0): "S", (0, -1): "W", (0, 1): "E",
                (-1, -1): "NW", (-1, 1): "NE", (1, -1): "SW", (1, 1): "SE",
            }
            if direction in direction_names:
                location += f" {direction_names[direction]}"
        self.word_path_label.config(
            text=f"{status_text}  ·  {word}  ·  {path_text}{location}",
            style="Panel.Accent.TLabel" if status == "uncertain" else "Panel.TLabel",
        )
        preview = self._last_bundle is not None and self._last_bundle.mode == "experiment"
        state = "normal" if count > 1 and not preview else "disabled"
        self.word_prev_btn.config(state=state)
        self.word_next_btn.config(state=state)

    def _cycle_word_path(self, delta: int) -> None:
        if self._last_bundle is not None and self._last_bundle.mode == "experiment":
            return
        match = self._selected_word_match()
        if match is None or len(getattr(match, "paths", []) or []) < 2:
            return
        count = len(match.paths)
        key = (self.selected_slot, match.word)
        current = self.pending_word_paths.get(
            key, getattr(match, "selected_path", 0)
        )
        current = max(0, min(current, count - 1))
        next_index = (current + delta) % count
        self.pending_word_paths[key] = next_index
        self._update_word_controls()
        self.engine.post(
            self.engine.select_path, self.selected_slot, match.word, next_index
        )

    def _on_view(self, event=None) -> None:
        self.view_label = self.view_var.get()
        self._view_auto = False
        if self._last_bundle is not None:
            self._show_views(self._last_bundle, self._last_bundle.mode == "live")

    def save_view(self) -> None:
        image = self.views_by_slot.get(self.selected_slot, {}).get(self.view_label)
        if image is None:
            return
        folder = Path("snapshots")
        folder.mkdir(exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in self.view_label)
        path = (
            folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{self.selected_slot}_{safe}.png"
        )
        ok, data = cv2.imencode(".png", image)
        if ok:
            data.tofile(str(path))  # works on Windows paths with any characters
            self.status.set(f"Saved {path}")

    # ============================ timing, metrics, badges ============================

    def _update_badges(self) -> None:
        bundle = self._last_bundle
        result = bundle.slots.get(self.selected_slot) if bundle else None
        if result is None or result.state is None:
            return
        self.state_label.config(text=result.state.value, fg=state_color(result.state))
        color = T.GOOD if result.total_ms <= BUDGET_MS else T.WARN
        self.perf_label.config(
            text=f"{result.fps:.0f} fps   {result.total_ms:.0f} ms", fg=color
        )

    def _update_info(self, bundle: Bundle, live: bool) -> None:
        self._update_badges()
        now = time.perf_counter()
        if (
            live and now - self._last_info < 0.25
        ):  # the tables do not need 30 updates a second
            return
        self._last_info = now
        tree = self.timing_tree
        tree.delete(*tree.get_children())
        results = [bundle.slots.get(s.name) for s in self.slots]
        for role in ROLES:
            cells = [
                f"{r.results[role].timing_ms:.1f}" if r and role in r.results else "-"
                for r in results
            ]
            if any(c != "-" for c in cells):
                stub = " · stub" if self.slots[0].pipeline.stages[role].is_stub else ""
                tree.insert("", "end", values=[role + stub, *cells], tags=("default",))
        tree.insert(
            "",
            "end",
            values=["total ms", *[f"{r.total_ms:.1f}" if r else "-" for r in results]],
            tags=("total",),
        )
        if live or bundle.mode == "experiment":
            tree.insert(
                "",
                "end",
                values=["fps", *[f"{r.fps:.1f}" if r else "-" for r in results]],
                tags=("total",),
            )
            tree.insert(
                "",
                "end",
                values=[
                    "state",
                    *[r.state.value if r and r.state else "-" for r in results],
                ],
                tags=("total",),
            )
        tree.insert(
            "",
            "end",
            values=["words found", *[s.words or "-" for s in self.slots]],
            tags=("total",),
        )
        selected = bundle.slots.get(self.selected_slot)
        if selected is not None:
            over = selected.total_ms > BUDGET_MS
            fps_text = f"{selected.fps:.1f} FPS" if selected.fps else "FPS —"
            self.budget_label.config(
                text=f"Selected {self.selected_slot}  ·  {selected.total_ms:.1f} ms / "
                f"{BUDGET_MS:.1f} ms frame budget  ·  {fps_text}",
                fg=T.WARN if over else T.GOOD,
            )
        self._update_metrics_table(results)

    def _update_metrics_table(self, results: list) -> None:
        values: dict[str, dict[str, float]] = {}
        order: list[str] = []
        for slot, result in zip(self.slots, results):
            if result is None:
                continue
            for role in ROLES:
                stage_result = result.results.get(role)
                if stage_result is None:
                    continue
                for name, value in stage_result.metrics.items():
                    key = f"{role}|{name}"
                    if key not in values:
                        values[key] = {}
                        order.append(key)
                    values[key][slot.name] = value

        self._metric_values = values
        if self._last_bundle is not None and self._last_bundle.mode == "experiment":
            previous_order = list(getattr(self, "_metric_order", []))
            order = previous_order + [key for key in order if key not in previous_order]
            for key in order:
                values.setdefault(key, {})
        self._metric_order = order
        menu_keys = tuple(order)
        if menu_keys != self._metric_menu_keys:
            self._metric_menu_keys = menu_keys
            self.metric_menu.delete(0, "end")
            for submenu in self.metric_submenus:
                submenu.destroy()
            self.metric_submenus.clear()
            self.metric_menu.add_command(
                label="Show all", command=lambda: self._set_all_metrics_visible(True)
            )
            self.metric_menu.add_command(
                label="Hide all", command=lambda: self._set_all_metrics_visible(False)
            )
            self.metric_menu.add_separator()
            roles = list(dict.fromkeys(key.split("|", 1)[0] for key in order))
            for role in roles:
                submenu = tk.Menu(
                    self.metric_menu,
                    tearoff=False,
                    bg=T.RAISED,
                    fg=T.TEXT,
                    activebackground=T.ACCENT_DIM,
                    activeforeground=T.TEXT,
                )
                self.metric_submenus.append(submenu)
                submenu.add_command(
                    label="Show all",
                    command=lambda stage=role: self._set_stage_metrics_visible(stage, True),
                )
                submenu.add_command(
                    label="Hide all",
                    command=lambda stage=role: self._set_stage_metrics_visible(stage, False),
                )
                submenu.add_separator()
                for key in order:
                    metric_role, metric_name = key.split("|", 1)
                    if metric_role != role:
                        continue
                    if key not in self.metric_filter_vars:
                        self.metric_filter_vars[key] = tk.BooleanVar(
                            master=self.root, value=True
                        )
                    submenu.add_checkbutton(
                        label=metric_name.replace("_", " ").capitalize(),
                        variable=self.metric_filter_vars[key],
                        command=self._render_metrics_table,
                    )
                self.metric_menu.add_cascade(
                    label=role.replace("_", " ").title(), menu=submenu
                )
        self._render_metrics_table()

    def _set_all_metrics_visible(self, visible: bool) -> None:
        for key in self._metric_order:
            self.metric_filter_vars[key].set(visible)
        self._render_metrics_table()

    def _set_stage_metrics_visible(self, role: str, visible: bool) -> None:
        for key in self._metric_order:
            metric_role, _ = key.split("|", 1)
            if metric_role == role:
                self.metric_filter_vars[key].set(visible)
        self._render_metrics_table()

    def _render_metrics_table(self) -> None:
        slots = [slot.name for slot in self.slots]
        columns = list(slots)
        self.metrics_tree.configure(columns=columns)
        self.metrics_tree.heading("#0", text="Stage / metric", anchor="w")
        self.metrics_tree.column(
            "#0", width=190, minwidth=150, anchor="w", stretch=True
        )
        for slot_name in slots:
            marker = "  ●" if slot_name == self.selected_slot else ""
            self.metrics_tree.heading(
                slot_name, text=f"{slot_name}{marker}", anchor="center"
            )
            self.metrics_tree.column(
                slot_name, width=82, minwidth=70, anchor="center", stretch=False
            )

        self.metrics_tree.delete(*self.metrics_tree.get_children())
        visible_by_role: dict[str, list[str]] = {}
        for key in self._metric_order:
            if self.metric_filter_vars.get(key) is None or self.metric_filter_vars[key].get():
                role, _ = key.split("|", 1)
                visible_by_role.setdefault(role, []).append(key)

        for role, keys in visible_by_role.items():
            parent_id = f"stage:{role}"
            self.metrics_tree.insert(
                "", "end", iid=parent_id, text=role.replace("_", " ").title(),
                values=("",) * len(slots), open=True, tags=("group",),
            )
            for key in keys:
                _, metric_name = key.split("|", 1)
                by_slot = self._metric_values[key]
                row = []
                for slot_name in slots:
                    value = by_slot.get(slot_name)
                    if value is None:
                        row.append("—")
                    elif np.isfinite(value):
                        row.append(f"{value:.3f}")
                    elif np.isnan(value):
                        row.append("nan")
                    else:
                        row.append("inf" if value > 0 else "-inf")
                self.metrics_tree.insert(
                    parent_id,
                    "end",
                    iid=f"metric:{key}",
                    text=metric_name.replace("_", " ").capitalize(),
                    values=row,
                    tags=("metric",),
                )

        if self._metric_error:
            self.metric_count_label.config(text=f"Pipeline error: {self._metric_error}")
        elif not self._metric_order:
            self.metric_count_label.config(
                text="No metrics yet. Enable Debug images or pause to inspect."
            )
        else:
            visible_count = sum(len(keys) for keys in visible_by_role.values())
            self.metric_count_label.config(
                text=f"Showing {visible_count} of {len(self._metric_order)} metrics "
                f"across {len(slots)} pipelines"
            )

    # ================================== close ==================================

    def _on_close(self) -> None:
        self.engine.shutdown()
        self.engine.join(timeout=2.0)
        self.root.destroy()


def main() -> None:
    try:  # sharp text on Windows high-DPI screens
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    Lab(root)
    root.mainloop()


if __name__ == "__main__":
    main()
