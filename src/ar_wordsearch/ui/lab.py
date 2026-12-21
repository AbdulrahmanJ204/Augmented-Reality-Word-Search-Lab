"""AR Word Search LAB: the Tkinter window. It knows nothing about any algorithm."""
import queue
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from ar_wordsearch.controller import Pipeline, build_stages
from ar_wordsearch.core import StageContext, get, names
from ar_wordsearch.evaluation import ConfusionMatrix, load_truth
from ar_wordsearch.input_source import open_source
from ar_wordsearch.input_source.camera import BACKENDS, DEFAULT_BACKEND, FORMATS, list_cameras
from ar_wordsearch.models import Frame, PuzzleDefinition, RenderInput, SolverInput, State, TrackInput
from ar_wordsearch.puzzle_loader.loader import load_words, parse_words
from .widgets import ImageView, ParamPanel

ROLES = ["preprocess", "grid", "reader", "solver", "tracker", "render"]   # pipeline order
ITEMS = ROLES + ["controller"]
BUDGET_MS = 1000 / 15                                                      # the PDF's 15 FPS


class Lab:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("AR Word Search LAB")
        root.geometry("1500x880")
        root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.puzzle = PuzzleDefinition("none", [])
        self.pipeline = Pipeline(build_stages(), self.puzzle)
        self.source = None
        self.frame: Frame | None = None          # the frame Inspect works on
        self.views: dict[str, np.ndarray] = {}   # label -> image available in the View box
        self.playing = False
        self.writer = None
        self.selected = ROLES[0]
        self.truth = None                         # ground-truth letters, for the confusion matrix
        self.confusion = ConfusionMatrix()
        self._single: ConfusionMatrix | None = None   # the matrix of the last inspected frame
        self._refresh_job = None

        self._cameras: list[int] = []
        self._scan_results: queue.Queue = queue.Queue()
        self._build_ui()
        self._scan_cameras()
        self._update_stage_list()
        self._select_role(self.selected)

    # ---------- layout ----------

    def _build_ui(self) -> None:
        root = self.root
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)
        left, center, right = (ttk.Frame(root, padding=6) for _ in range(3))
        left.grid(row=0, column=0, sticky="ns")
        center.grid(row=0, column=1, sticky="nsew")
        right.grid(row=0, column=2, sticky="ns")
        self.status = tk.StringVar(value="Open a source to begin.")
        ttk.Label(root, textvariable=self.status, relief="sunken", anchor="w",
                  padding=3).grid(row=1, column=0, columnspan=3, sticky="ew")
        self._build_left(left)
        self._build_center(center)
        self._build_right(right)

    def _build_left(self, left) -> None:
        source = ttk.LabelFrame(left, text="Source", padding=6)
        source.pack(fill="x")
        self.source_var = tk.StringVar(value="")            # what open_source() receives: "0", a path...
        ttk.Label(source, text="Camera").grid(row=0, column=0, sticky="w")
        self.camera_var = tk.StringVar(value="Scanning...")
        self.camera_box = ttk.Combobox(source, textvariable=self.camera_var, state="readonly")
        self.camera_box.grid(row=1, column=0, columnspan=2, sticky="ew")
        self.camera_box.bind("<<ComboboxSelected>>", lambda e: self._open_camera())
        ttk.Button(source, text="Refresh", command=self._scan_cameras).grid(row=1, column=2, sticky="ew", padx=(4, 0))
        options = ttk.Frame(source)
        options.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(3, 0))
        ttk.Label(options, text="Backend").grid(row=0, column=0, sticky="w")
        ttk.Label(options, text="Format").grid(row=0, column=1, sticky="w", padx=(6, 0))
        self.backend_var = tk.StringVar(value=DEFAULT_BACKEND)
        backend_box = ttk.Combobox(options, textvariable=self.backend_var, values=list(BACKENDS),
                                   state="readonly", width=16)
        backend_box.grid(row=1, column=0, sticky="ew")
        backend_box.bind("<<ComboboxSelected>>", lambda e: self._scan_cameras())
        self.format_var = tk.StringVar(value=FORMATS[0])
        ttk.Combobox(options, textvariable=self.format_var, values=FORMATS, state="readonly",
                     width=9).grid(row=1, column=1, sticky="ew", padx=(6, 0))
        ttk.Button(source, text="Open camera", command=self._open_camera).grid(
            row=3, column=0, columnspan=3, sticky="ew", pady=3)
        ttk.Separator(source).grid(row=4, column=0, columnspan=3, sticky="ew", pady=3)
        ttk.Button(source, text="Video / image...", command=self._pick_file).grid(row=5, column=0, columnspan=2, sticky="ew")
        ttk.Button(source, text="Folder...", command=self._pick_folder).grid(row=5, column=2, sticky="ew", padx=(4, 0))
        ttk.Label(source, text="Max width (0 = original)").grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.max_width_var = tk.IntVar(value=1280)
        ttk.Spinbox(source, from_=0, to=4000, increment=160, textvariable=self.max_width_var,
                    width=6).grid(row=6, column=2, pady=(4, 0))
        for column in range(3):
            source.columnconfigure(column, weight=1)

        words = ttk.LabelFrame(left, text="Words (one per line)", padding=6)
        words.pack(fill="x", pady=6)
        self.words_text = tk.Text(words, height=6, width=34)
        self.words_text.pack(fill="x")
        buttons = ttk.Frame(words)
        buttons.pack(fill="x", pady=3)
        ttk.Button(buttons, text="Load file...", command=self._load_words_file).pack(side="left")
        ttk.Button(buttons, text="Apply", command=self._apply_words).pack(side="left", padx=4)
        self.words_info = tk.StringVar(value="No words loaded")
        ttk.Label(words, textvariable=self.words_info).pack(anchor="w")
        truth = ttk.Frame(words)
        truth.pack(fill="x", pady=(4, 0))
        ttk.Button(truth, text="Ground truth...", command=self._load_truth).pack(side="left")
        ttk.Button(truth, text="Save confusion", command=self._save_confusion).pack(side="left", padx=4)
        ttk.Button(truth, text="Clear", command=self._clear_confusion).pack(side="left")
        self.truth_info = tk.StringVar(value="No ground truth (grid.txt)")
        ttk.Label(words, textvariable=self.truth_info).pack(anchor="w")

        stages = ttk.LabelFrame(left, text="Stages (click one to tune it)", padding=6)
        stages.pack(fill="x")
        self.stage_list = tk.Listbox(stages, height=len(ITEMS), exportselection=False)
        self.stage_list.pack(fill="x")
        self.stage_list.bind("<<ListboxSelect>>", self._on_stage_select)
        self.impl_var = tk.StringVar()
        self.impl_box = ttk.Combobox(stages, textvariable=self.impl_var, state="readonly")
        self.impl_box.pack(fill="x", pady=(4, 0))
        self.impl_box.bind("<<ComboboxSelected>>", self._change_impl)

        params = ttk.LabelFrame(left, text="Parameters", padding=4)
        params.pack(fill="both", expand=True, pady=6)
        self.params = ParamPanel(params, self._schedule_refresh)
        self.params.pack(fill="both", expand=True)

    def _build_center(self, center) -> None:
        bar = ttk.Frame(center)
        bar.pack(fill="x")
        self.play_btn = ttk.Button(bar, text="Play", command=self._toggle_play)
        self.play_btn.pack(side="left")
        for text, command in [("Step", self._step), ("< Prev", lambda: self._browse(-1)),
                              ("Next >", lambda: self._browse(1)), ("Reset", self._reset)]:
            ttk.Button(bar, text=text, command=command).pack(side="left", padx=2)
        self.debug_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Debug images (slower)",
                        variable=self.debug_var).pack(side="left", padx=10)
        self.record_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Record input", variable=self.record_var).pack(side="left")
        self.force_var = tk.StringVar(value=State.SEARCH.value)
        force = ttk.Combobox(bar, textvariable=self.force_var, values=[s.value for s in State],
                             state="readonly", width=8)
        force.pack(side="right")
        force.bind("<<ComboboxSelected>>", self._force_state)
        ttk.Label(bar, text="Force state:").pack(side="right", padx=4)

        views = ttk.Frame(center)
        views.pack(fill="x", pady=4)
        ttk.Label(views, text="View:").pack(side="left")
        self.view_var = tk.StringVar()
        self.view_box = ttk.Combobox(views, textvariable=self.view_var, state="readonly", width=44)
        self.view_box.pack(side="left", padx=4)
        self.view_box.bind("<<ComboboxSelected>>", self._on_view_selected)
        ttk.Button(views, text="Save view", command=self._save_view).pack(side="left")

        self.image_view = ImageView(center)
        self.image_view.pack(fill="both", expand=True)

    def _build_right(self, right) -> None:
        ttk.Label(right, text="FSM state (Play and Step)").pack(anchor="w")
        self.state_var = tk.StringVar(value=State.SEARCH.value)
        ttk.Label(right, textvariable=self.state_var, font=("Segoe UI", 20, "bold")).pack(anchor="w")
        self.fps_var = tk.StringVar()
        ttk.Label(right, textvariable=self.fps_var).pack(anchor="w")
        self.timing = ttk.Treeview(right, columns=("stage", "ms"), show="headings", height=7)
        self.timing.heading("stage", text="Stage")
        self.timing.heading("ms", text="ms")
        self.timing.column("stage", width=170)
        self.timing.column("ms", width=70, anchor="e")
        self.timing.pack(fill="x", pady=6)
        self.budget_label = ttk.Label(right, text="")
        self.budget_label.pack(anchor="w")
        ttk.Label(right, text="Metrics / errors").pack(anchor="w", pady=(8, 0))
        self.metrics_text = tk.Text(right, width=42, height=18, state="disabled", wrap="word")
        self.metrics_text.pack(fill="both", expand=True)

    # ---------- source and words ----------

    def _scan_cameras(self) -> None:
        """Probe camera indexes in a background thread (it can take seconds), then fill the list."""
        self._stop_play()
        if self.source is not None:                 # an open camera cannot be probed, so let it go first
            self.source.release()
            self.source = None
        self.camera_var.set("Scanning...")
        self.camera_box.config(values=[])
        backend = self.backend_var.get()
        threading.Thread(target=lambda: self._scan_results.put(list_cameras(backend=backend)), daemon=True).start()
        self.root.after(200, self._poll_scan)

    def _poll_scan(self) -> None:
        try:
            self._cameras = self._scan_results.get_nowait()
        except queue.Empty:
            self.root.after(200, self._poll_scan)
            return
        names = [f"Camera {index}" for index in self._cameras]
        self.camera_box.config(values=names)
        self.camera_var.set(names[0] if names else "No camera found")
        if not names:
            self.status.set("No camera found. Check that no other program uses it, then press Refresh.")

    def _open_camera(self) -> None:
        text = self.camera_var.get()
        if not text.startswith("Camera "):
            messagebox.showinfo("Camera", "No camera selected. Press Refresh to scan again.")
            return
        self.source_var.set(f"{text.split()[1]}:{self.backend_var.get()}:{self.format_var.get()}")
        self._open_source(autoplay=True)

    def _pick_folder(self) -> None:
        path = filedialog.askdirectory()
        if path:
            self.source_var.set(path)
            self._open_source()

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[
            ("Images or video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*")])
        if path:
            self.source_var.set(path)
            self._open_source()

    def _open_source(self, autoplay: bool = False) -> None:
        self._stop_play()
        try:
            width = int(self.max_width_var.get())
        except tk.TclError:
            width = 1280
        if self.source is not None:
            self.source.release()
            self.source = None
        try:
            self.source = open_source(self.source_var.get().strip(), width)
        except Exception as error:
            messagebox.showerror("Cannot open source", str(error))
            return
        self.pipeline.reset()
        self.view_var.set("")                       # show the live output of the new source
        info = self.source.info()
        # Image folders are independent photos, so the motion check makes no sense for them.
        config = self.pipeline.stages["preprocess"].config
        if hasattr(config, "check_motion"):
            config.check_motion = info.kind != "folder"
            if self.selected == "preprocess":
                self.params.show(config)
        length = f", {info.length} frames" if info.length else ""
        self.status.set(f"{info.kind}: {info.name}  {info.width}x{info.height}{length}")
        self._load_frame(self.source.read())
        if autoplay or info.kind == "camera":        # a camera is only useful live
            self._toggle_play()

    def _load_truth(self) -> None:
        path = filedialog.askopenfilename(title="grid.txt (true letters, one row per line)",
                                          filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.truth = load_truth(path)
        except (ValueError, OSError) as error:
            messagebox.showerror("Ground truth", str(error))
            return
        self.confusion.clear()
        self.truth_info.set(f"Truth: {len(self.truth)}x{len(self.truth[0])} letters. "
                            "View 'reader: confusion matrix' (live: accumulates)")
        self._schedule_refresh()

    def _save_confusion(self) -> None:
        matrix = self.confusion if self.confusion.readings else self._single
        if matrix is None:
            messagebox.showinfo("Confusion matrix", "Nothing to save yet: load a ground truth, then Play "
                                "until the grid is read (or inspect the reader stage on a frame).")
            return
        paths = matrix.save(Path("results"), time.strftime("confusion_%Y%m%d_%H%M%S"))
        self.status.set(f"Saved {', '.join(p.name for p in paths)} in the results folder")

    def _clear_confusion(self) -> None:
        self.confusion.clear()
        self.status.set("Confusion matrix cleared")

    def _load_words_file(self) -> None:
        path = filedialog.askopenfilename(filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            puzzle = load_words(path)
        except (ValueError, OSError) as error:
            messagebox.showerror("Words file", str(error))
            return
        self.words_text.delete("1.0", "end")
        self.words_text.insert("1.0", "\n".join(puzzle.words))    # shows the cleaned words
        self._set_puzzle(puzzle)

    def _apply_words(self) -> None:
        try:
            puzzle = parse_words(self.words_text.get("1.0", "end"), "typed")
        except ValueError as error:
            messagebox.showerror("Words", str(error))
            return
        self._set_puzzle(puzzle)

    def _set_puzzle(self, puzzle: PuzzleDefinition) -> None:
        self.puzzle = puzzle
        self.pipeline.puzzle = puzzle
        self.words_info.set(f"{puzzle.puzzle_id}: {len(puzzle.words)} words")
        self._schedule_refresh()

    # ---------- stage selection and tuning ----------

    def _update_stage_list(self) -> None:
        index = ITEMS.index(self.selected)
        self.stage_list.delete(0, "end")
        for role in ITEMS:
            stub = role in self.pipeline.stages and self.pipeline.stages[role].is_stub
            self.stage_list.insert("end", f"{role}   [STUB]" if stub else role)
        self.stage_list.selection_set(index)

    def _on_stage_select(self, event=None) -> None:
        selection = self.stage_list.curselection()
        if selection:
            self._select_role(ITEMS[selection[0]])

    def _select_role(self, role: str) -> None:
        self.selected = role
        if role == "controller":
            self.impl_var.set("")
            self.impl_box.config(values=[], state="disabled")
            self.params.show(self.pipeline.config)
        else:
            stage = self.pipeline.stages[role]
            self.impl_box.config(values=names(role), state="readonly")
            self.impl_var.set(stage.name)
            self.params.show(stage.config)
        self.view_var.set("")                       # let the new stage choose its own view
        self._schedule_refresh()

    def _change_impl(self, event=None) -> None:
        role = self.selected
        self.pipeline.stages[role] = get(role, self.impl_var.get())()
        self._update_stage_list()
        self.params.show(self.pipeline.stages[role].config)
        self._schedule_refresh()

    # ---------- inspect: one frame, real upstream stages, up to the selected stage ----------

    def _schedule_refresh(self) -> None:
        if self.playing:                            # Play picks up new settings on the next frame
            return
        if self._refresh_job is not None:
            self.root.after_cancel(self._refresh_job)
        self._refresh_job = self.root.after(150, self._refresh)     # wait while a slider is dragged

    def _refresh(self) -> None:
        self._refresh_job = None
        if self.frame is None or self.playing:
            return
        role = self.selected
        if role == "controller":
            self._show_views({"Input frame": self.frame.image}, "Input frame")
            return
        try:
            results = self._inspect(role)
        except Exception as error:
            self._report_error(error)
            self._show_views({"Input frame": self.frame.image}, "Input frame")
            return
        views = self._collect_views(self.frame, results, debug=True)
        self._show_views(views, self._preferred_view(views, role))
        self._update_info(results)
        if role in results:
            self.status.set(f"Inspected '{role}' on frame {self.frame.frame_id} {self.frame.name}")
        else:
            self.status.set(f"'{role}' was not run: no grid was found in this frame.")

    def _inspect(self, role: str) -> dict:
        ctx = StageContext(debug=True)
        stages = self.pipeline.stages
        for stage in stages.values():
            stage.reset()                           # a single frame has no "previous frame"
        results: dict = {}

        def run(name, inp):
            results[name] = stages[name].run(inp, ctx)
            return results[name].output

        frame = self.frame
        pre = run("preprocess", frame)
        if role == "preprocess":
            return results
        grid = run("grid", pre)
        if role == "grid" or not grid.found:
            return results
        letters = run("reader", grid)
        if role == "reader":
            return results
        solution = run("solver", SolverInput(letters, self.puzzle))
        if role == "solver":
            return results
        track = run("tracker", TrackInput(pre, start_from=grid))
        if role == "tracker":
            return results
        homography = track.homography if track.ok else grid.homography
        run("render", RenderInput(frame, homography, grid, solution, "INSPECT", 0.0))
        return results

    # ---------- views ----------

    def _collect_views(self, frame: Frame, results: dict, debug: bool, accumulate: bool = False) -> dict:
        views = {"Input frame": frame.image}
        for role in ROLES:
            if role not in results:
                continue
            for name, image in results[role].debug_images.items():
                views[f"{role}: {name}"] = image
            if role == "grid" and debug:            # a convenience drawn by the UI, not by the stage
                grid = results["grid"].output
                if grid.found and grid.corners is not None:
                    overlay = frame.image.copy()
                    cv2.polylines(overlay, [grid.corners.astype(np.int32).reshape(-1, 1, 2)],
                                  True, (0, 255, 0), 3)
                    views["grid: corners on frame"] = overlay
        if self.truth is not None:                      # evaluation: needs the true letters
            if accumulate:                              # live: add each reading to the running matrix
                if "reader" in results:
                    self.confusion.add(results["reader"].output, self.truth, f"frame {frame.frame_id}")
                if self.confusion.readings:
                    views["reader: confusion matrix"] = self.confusion.render()
            elif "reader" in results:                   # inspecting one frame: show only that frame
                single = ConfusionMatrix()
                if single.add(results["reader"].output, self.truth, f"frame {frame.frame_id}") is not None:
                    views["reader: confusion matrix"] = single.render()
                    self._single = single
        if "render" in results:
            views["AR output"] = results["render"].output.image
        return views

    @staticmethod
    def _preferred_view(views: dict, role: str) -> str:
        for label in views:
            if label.startswith(f"{role}: "):
                return label
        return "AR output" if role == "render" else "Input frame"

    def _show_views(self, views: dict, prefer: str) -> None:
        self.views = views
        self.view_box["values"] = list(views)
        label = self.view_var.get()
        if label not in views:                      # keep the user's choice while it still exists
            label = prefer if prefer in views else "Input frame"
        self.view_var.set(label)
        self.image_view.show(views[label])

    def _on_view_selected(self, event=None) -> None:
        image = self.views.get(self.view_var.get())
        if image is not None:
            self.image_view.show(image)

    def _save_view(self) -> None:
        label = self.view_var.get()
        image = self.views.get(label)
        if image is None:
            return
        folder = Path("snapshots")
        folder.mkdir(exist_ok=True)
        safe = "".join(c if c.isalnum() else "_" for c in label)
        path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}_{safe}.png"
        ok, data = cv2.imencode(".png", image)
        if ok:
            data.tofile(str(path))                  # works on Windows paths with any characters
            self.status.set(f"Saved {path}")

    # ---------- info panel ----------

    def _update_info(self, results: dict, state: State | None = None, fps: float | None = None,
                     total: float | None = None) -> None:
        for row in self.timing.get_children():
            self.timing.delete(row)
        for role in ROLES:
            if role in results:
                stub = " [STUB]" if self.pipeline.stages[role].is_stub else ""
                self.timing.insert("", "end", values=(role + stub, f"{results[role].timing_ms:.1f}"))
        if total is None:
            total = sum(result.timing_ms for result in results.values())
        self.budget_label.config(text=f"{total:.1f} ms of {BUDGET_MS:.1f} ms (15 FPS budget)",
                                 foreground="red" if total > BUDGET_MS else "green")
        if fps is not None:
            self.fps_var.set(f"{fps:.1f} FPS (median of the last 30 frames)")
        if state is not None:
            self.state_var.set(state.value)
        lines = [f"{role}.{key} = {value:.3f}"
                 for role in ROLES if role in results
                 for key, value in results[role].metrics.items()]
        self._set_text("\n".join(lines))

    def _set_text(self, text: str) -> None:
        self.metrics_text.config(state="normal")
        self.metrics_text.delete("1.0", "end")
        self.metrics_text.insert("1.0", text)
        self.metrics_text.config(state="disabled")

    def _report_error(self, error: Exception) -> None:
        self.status.set(f"ERROR: {type(error).__name__}: {error}")
        self._set_text(traceback.format_exc())      # shows which file and line failed

    # ---------- play, step, browse ----------

    def _toggle_play(self) -> None:
        if self.playing:
            self._stop_play()
        elif self.source is None:
            messagebox.showinfo("Play", "Open a source first.")
        else:
            self.playing = True
            self.play_btn.config(text="Pause")
            self._tick()

    def _stop_play(self) -> None:
        self.playing = False
        self.play_btn.config(text="Play")
        self._close_writer()

    def _tick(self) -> None:
        if not self.playing:
            return
        frame = self.source.read()
        if frame is None:
            self._stop_play()
            self.status.set("Camera stopped giving frames." if self.source.info().kind == "camera"
                            else "End of source.")
            return
        self._record(frame)
        self._process_live(frame)
        self.root.after(1, self._tick)

    def _step(self) -> None:
        if self.source is None:
            return
        self._stop_play()
        frame = self.source.read()
        if frame is None:
            self.status.set("End of source.")
            return
        self._process_live(frame)

    def _process_live(self, frame: Frame) -> None:
        """The full pipeline with the FSM: the same call the Demo app makes."""
        self.frame = frame
        ctx = StageContext(debug=self.debug_var.get())
        try:
            report = self.pipeline.process_frame(frame, ctx)
        except Exception as error:
            self._stop_play()
            self._report_error(error)
            return
        views = self._collect_views(frame, report.results, debug=ctx.debug, accumulate=True)
        self._show_views(views, "AR output")
        self._update_info(report.results, report.state, report.fps, report.total_ms)
        self.status.set(f"Frame {frame.frame_id}")

    def _browse(self, delta: int) -> None:
        if self.source is None or self.source.info().kind == "camera":
            return
        self._stop_play()
        target = (self.frame.frame_id if self.frame else -1) + delta
        length = self.source.info().length
        if target < 0 or (length and target >= length):
            return
        self.source.seek(target)
        self._load_frame(self.source.read())

    def _load_frame(self, frame: Frame | None) -> None:
        if frame is None:
            self.status.set("Could not read a frame from this source.")
            return
        self.frame = frame
        self._schedule_refresh()

    def _reset(self) -> None:
        self._stop_play()
        self.pipeline.reset()
        self.state_var.set(State.SEARCH.value)
        if self.source is not None:
            self.source.reset()
            self._load_frame(self.source.read())

    def _force_state(self, event=None) -> None:
        self.pipeline.force_state(State(self.force_var.get()))
        self.state_var.set(self.force_var.get())

    # ---------- recording raw input ----------

    def _record(self, frame: Frame) -> None:
        if not self.record_var.get():
            self._close_writer()
            return
        if self.writer is None:
            folder = Path("recordings")
            folder.mkdir(exist_ok=True)
            height, width = frame.image.shape[:2]
            path = folder / f"{time.strftime('%Y%m%d_%H%M%S')}.mp4"
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
            self.status.set(f"Recording the raw input to {path}")
        self.writer.write(frame.image)

    def _close_writer(self) -> None:
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def _on_close(self) -> None:
        self._stop_play()
        if self.source is not None:
            self.source.release()
        self.root.destroy()


def main() -> None:
    try:                                            # sharp text on Windows high-DPI screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    root = tk.Tk()
    Lab(root)
    root.mainloop()


if __name__ == "__main__":
    main()