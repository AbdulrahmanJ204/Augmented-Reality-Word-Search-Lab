"""AR Word Search Lab: the window. It knows nothing about any algorithm.

Layout (like the Unity editor): top toolbar; camera views top left; timing, metrics and settings below them;
the inspector (pipelines, stages, sliders) on the right.
All processing runs in ui/engine.py on a background thread; this file only draws and sends commands.
"""

import copy
import queue
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from ar_wordsearch.controller import Pipeline, build_stages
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

        self._build_ui()
        self.source_dialog = SourceDialog(self)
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
        work = split(main, "vertical")
        self.work_paned = work
        cameras = self._card(work, "Cameras", "SAGE")
        self._build_center(cameras).pack(fill="both", expand=True)
        work.add(cameras, minsize=260, stretch="always")
        results = self._card(work, "Results", "PEACH")
        self._build_bottom(results).pack(fill="both", expand=True)
        # Keep enough room for the Results controls (including the Words path buttons)
        # on first launch. The sash is positioned after Tk has completed layout below.
        work.add(results, minsize=205, height=250, stretch="never")
        main.add(work, minsize=600, stretch="always")
        main.add(self._build_inspector(main), minsize=320, width=390, stretch="never")
        self.status = tk.StringVar(value="Pick a source to begin.")
        ttk.Label(
            root, textvariable=self.status, style="Bar.Muted.TLabel", padding=(14, 6)
        ).grid(row=2, column=0, sticky="ew")
        root.after(150, self._position_results_panel)

    def _position_results_panel(self) -> None:
        """Give the bottom Results pane a usable initial height."""
        if not hasattr(self, "work_paned") or not self.work_paned.winfo_exists():
            return
        height = self.work_paned.winfo_height()
        if height <= 0:
            self.root.after(100, self._position_results_panel)
            return
        desired_results_height = 245
        sash_y = max(260, height - desired_results_height)
        self.work_paned.sash_place(0, 0, sash_y)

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
            label="Record",
            variable=self.record_var,
            command=lambda: setattr(self.engine, "record", self.record_var.get()),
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
        for menu in (self.menu, *self.menu.winfo_children()):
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
        ttk.Label(bar, text="Layout", style="Muted.TLabel").pack(
            side="right", padx=(10, 6)
        )
        self.hint = ttk.Label(bar, text="", style="Faint.TLabel")
        self.hint.pack(side="right")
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
        self.timing_tree = self._make_tree(frame)
        self.budget_label = tk.Label(
            frame, text="", bg=T.PANEL, fg=T.MUTED, anchor="w", padx=14, pady=10
        )
        self.budget_label.pack(fill="x")

        frame = self.tab_frames["Metrics"] = ttk.Frame(right, style="Panel.TFrame")
        self.metrics = tk.Text(
            frame,
            bg=T.PANEL,
            fg=T.TEXT,
            relief="flat",
            bd=0,
            font=T.MONO,
            wrap="word",
            padx=14,
            pady=12,
            highlightthickness=0,
            state="disabled",
        )
        self.metrics.pack(fill="both", expand=True)

        frame = self.tab_frames["Words"] = ttk.Frame(right, style="Panel.TFrame")
        self.word_matches: dict[str, object] = {}
        self.word_selection: dict[str, str] = {}
        # Keep the requested path visible until the engine publishes a result
        # containing that selection. This prevents an older UI snapshot from
        # immediately reverting the label after a button click.
        self.pending_word_paths: dict[tuple[str, str], int] = {}
        self._updating_words = False
        self.word_tree = ttk.Treeview(
            frame,
            columns=("word", "status", "paths"),
            show="headings",
            selectmode="browse",
            height=4,
        )
        self.word_tree.heading("word", text="Word", anchor="w")
        self.word_tree.heading("status", text="Status", anchor="center")
        self.word_tree.heading("paths", text="Paths", anchor="center")
        self.word_tree.column("word", width=180, anchor="w", stretch=True)
        self.word_tree.column("status", width=125, anchor="center", stretch=False)
        self.word_tree.column("paths", width=65, anchor="center", stretch=False)
        self.word_tree.pack(fill="both", expand=True, padx=10, pady=(8, 2))
        self.word_tree.tag_configure("found", foreground=T.GOOD)
        self.word_tree.tag_configure("uncertain", foreground=T.WARN)
        self.word_tree.tag_configure("missing", foreground=T.MUTED)
        self.word_tree.bind("<<TreeviewSelect>>", self._on_word_selected)
        word_controls = ttk.Frame(frame, style="Panel.TFrame", padding=(10, 3, 10, 8))
        word_controls.pack(fill="x")
        self.word_path_label = ttk.Label(
            word_controls, text="Select a word", style="Panel.Muted.TLabel"
        )
        self.word_path_label.pack(side="left", expand=True, anchor="w")
        self.word_prev_btn = ttk.Button(
            word_controls, text="Previous path", style="Ghost.TButton",
            command=lambda: self._cycle_word_path(-1), state="disabled"
        )
        self.word_prev_btn.pack(side="right", padx=(4, 0))
        self.word_next_btn = ttk.Button(
            word_controls, text="Next path", style="Ghost.TButton",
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
        for tree in (self.timing_tree, self.settings_tree, self.word_tree):
            for tag, color in (
                ("default", T.MUTED),
                ("changed", T.TEXT),
                ("diff", T.WARN),
                ("total", T.TEXT),
            ):
                tree.tag_configure(tag, foreground=color)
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
        for tree, first in ((self.timing_tree, 110), (self.settings_tree, 150)):
            tree.configure(columns=columns)
            for column in columns:
                tree.heading(
                    column, text="" if column == "stage" else column, anchor="w"
                )
                tree.column(
                    column,
                    width=first if column == "stage" else 70,
                    anchor="w",
                    stretch=column != "stage",
                )
        self._refresh_settings()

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
        self.status.set("Opening source...")
        self.engine.post(self.engine.open, spec, self.source_dialog.max_width())
        self.source_dialog.withdraw()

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
        self._set_metrics(text)
        self.tab_var.set("Metrics")
        self._show_tab()

    def _on_bundle(self, bundle: Bundle) -> None:
        self._last_bundle = bundle
        live = bundle.mode == "live"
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
        if self.truth is not None:  # evaluation needs the true letters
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
        if "render" in results:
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
            if live and result is not None and result.state is not None:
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
        previous_word = self.word_selection.get(self.selected_slot)
        for match in matches:
            key = (self.selected_slot, str(getattr(match, "word", "")))
            pending = self.pending_word_paths.get(key)
            if pending is not None and getattr(match, "selected_path", 0) == pending:
                self.pending_word_paths.pop(key, None)
        self.word_matches = {str(i): match for i, match in enumerate(matches)}

        self._updating_words = True
        try:
            self.word_tree.delete(*self.word_tree.get_children())
            selected_iid = None
            for iid, match in self.word_matches.items():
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
            if selected_iid is None and self.word_matches:
                selected_iid = next(iter(self.word_matches))
            if selected_iid is not None:
                self.word_tree.selection_set(selected_iid)
                self.word_tree.focus(selected_iid)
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
            self.word_path_label.config(text="No solver results")
            self.word_prev_btn.config(state="disabled")
            self.word_next_btn.config(state="disabled")
            return
        paths = getattr(match, "paths", []) or []
        count = len(paths)
        key = (self.selected_slot, match.word)
        index = self.pending_word_paths.get(
            key, getattr(match, "selected_path", 0)
        ) if count else 0
        if count:
            index = max(0, min(index, count - 1))
            self.word_path_label.config(text=f"Path {index + 1} of {count}")
        else:
            self.word_path_label.config(text="No path available")
        state = "normal" if count > 1 else "disabled"
        self.word_prev_btn.config(state=state)
        self.word_next_btn.config(state=state)

    def _cycle_word_path(self, delta: int) -> None:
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
        self.word_path_label.config(text=f"Path {next_index + 1} of {count}")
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
                stub = " (stub)" if self.slots[0].pipeline.stages[role].is_stub else ""
                tree.insert("", "end", values=[role + stub, *cells], tags=("default",))
        tree.insert(
            "",
            "end",
            values=["total ms", *[f"{r.total_ms:.1f}" if r else "-" for r in results]],
            tags=("total",),
        )
        if live:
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
            self.budget_label.config(
                text=f"Pipeline {self.selected_slot}: {selected.total_ms:.1f} ms of "
                f"{BUDGET_MS:.1f} ms (15 FPS budget)",
                fg=T.WARN if over else T.GOOD,
            )
        lines = []
        for slot, result in zip(self.slots, results):
            if result is None:
                continue
            lines.append(f"[{slot.name}]")
            lines += [
                f"  {role}.{key} = {value:.3f}"
                for role in ROLES
                if role in result.results
                for key, value in result.results[role].metrics.items()
            ]
            if not any(result.results[r].metrics for r in result.results):
                lines.append("  (no metrics: tick Debug images, or pause and inspect)")
            lines.append("")
        if not any(r and r.error for r in results):
            self._set_metrics("\n".join(lines))

    def _set_metrics(self, text: str) -> None:
        self.metrics.config(state="normal")
        self.metrics.delete("1.0", "end")
        self.metrics.insert("1.0", text)
        self.metrics.config(state="disabled")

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
