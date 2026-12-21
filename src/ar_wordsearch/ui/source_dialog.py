"""The 'Source and puzzle' window: everything that is set once and then left alone, kept off the main screen."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ar_wordsearch.input_source.camera import BACKENDS, DEFAULT_BACKEND, FORMATS
from ar_wordsearch.puzzle_loader.loader import load_words, parse_words
from . import theme as T


class SourceDialog(tk.Toplevel):
    def __init__(self, lab):
        super().__init__(lab.root)
        self.lab = lab
        self.title("Source and puzzle")
        self.configure(bg=T.PANEL)
        self.geometry("440x700")
        self.minsize(400, 560)
        self.protocol("WM_DELETE_WINDOW", self.withdraw)
        body = ttk.Frame(self, style="Panel.TFrame", padding=16)
        body.pack(fill="both", expand=True)

        self._section(body, "Camera")
        self.camera_var = tk.StringVar(value="Scanning...")
        self.camera_box = ttk.Combobox(body, textvariable=self.camera_var, state="readonly")
        self.camera_box.pack(fill="x")
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x", pady=(8, 0))
        self.backend_var = tk.StringVar(value=DEFAULT_BACKEND)
        backend = ttk.Combobox(row, textvariable=self.backend_var, values=list(BACKENDS), state="readonly", width=16)
        backend.pack(side="left")
        backend.bind("<<ComboboxSelected>>", lambda e: self.scan())
        self.format_var = tk.StringVar(value=FORMATS[0])
        ttk.Combobox(row, textvariable=self.format_var, values=FORMATS, state="readonly",
                     width=9).pack(side="left", padx=8)
        ttk.Button(row, text="Rescan", command=self.scan).pack(side="right")
        ttk.Label(body, text="Backend and pixel format: try Media Foundation or YUY2 if a virtual camera "
                             "looks wrong.", style="Panel.Faint.TLabel", wraplength=380,
                  font=("Segoe UI", 9)).pack(anchor="w", pady=(6, 8))
        ttk.Button(body, text="Open camera", style="Accent.TButton", command=self._open_camera).pack(fill="x")

        self._section(body, "Video, photo or folder")
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Button(row, text="Video or image...", command=self._pick_file).pack(side="left")
        ttk.Button(row, text="Folder...", command=self._pick_folder).pack(side="left", padx=8)
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x", pady=(10, 0))
        ttk.Label(row, text="Shrink inputs wider than (px, 0 = off)", style="Panel.Muted.TLabel").pack(side="left")
        self.width_var = tk.IntVar(value=1280)
        ttk.Spinbox(row, from_=0, to=4000, increment=160, textvariable=self.width_var, width=6).pack(side="right")

        self._section(body, "Words (one per line)")
        self.words_text = tk.Text(body, height=7, bg=T.RAISED, fg=T.TEXT, insertbackground=T.TEXT, relief="flat",
                                  bd=0, padx=8, pady=6, font=T.MONO, highlightthickness=0)
        self.words_text.pack(fill="x")
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x", pady=(8, 0))
        ttk.Button(row, text="Load file...", command=self._load_words_file).pack(side="left")
        ttk.Button(row, text="Apply", style="Accent.TButton", command=self._apply_words).pack(side="left", padx=8)
        self.words_info = tk.StringVar(value="No words loaded")
        ttk.Label(row, textvariable=self.words_info, style="Panel.Muted.TLabel").pack(side="right")

        self._section(body, "Evaluation (confusion matrix)")
        row = ttk.Frame(body, style="Panel.TFrame")
        row.pack(fill="x")
        ttk.Button(row, text="Ground truth...", command=lab.load_truth).pack(side="left")
        ttk.Button(row, text="Save", command=lab.save_confusion).pack(side="left", padx=8)
        ttk.Button(row, text="Clear", command=lab.clear_confusion).pack(side="left")
        self.truth_info = tk.StringVar(value="No grid.txt loaded")
        ttk.Label(body, textvariable=self.truth_info, style="Panel.Muted.TLabel").pack(anchor="w", pady=(6, 0))
        self.withdraw()

    @staticmethod
    def _section(parent, text: str) -> None:
        ttk.Label(parent, text=text.upper(), style="Panel.Faint.TLabel",
                  font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(18, 6))

    def show(self) -> None:
        self.deiconify()
        self.lift()

    def max_width(self) -> int:
        try:
            return int(self.width_var.get())
        except tk.TclError:
            return 1280

    def set_cameras(self, names: list[str]) -> None:
        self.camera_box.config(values=names)
        self.camera_var.set(names[0] if names else "No camera found")

    def scan(self) -> None:
        self.camera_var.set("Scanning...")
        self.camera_box.config(values=[])
        self.lab.scan_cameras(self.backend_var.get())

    def _open_camera(self) -> None:
        text = self.camera_var.get()
        if not text.startswith("Camera "):
            messagebox.showinfo("Camera", "No camera selected. Press Rescan.", parent=self)
            return
        self.lab.open_source(f"{text.split()[1]}:{self.backend_var.get()}:{self.format_var.get()}")

    def _pick_file(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=[
            ("Images or video", "*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.lab.open_source(path)

    def _pick_folder(self) -> None:
        path = filedialog.askdirectory(parent=self)
        if path:
            self.lab.open_source(path)

    def _load_words_file(self) -> None:
        path = filedialog.askopenfilename(parent=self, filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not path:
            return
        try:
            puzzle = load_words(path)
        except (ValueError, OSError) as error:
            messagebox.showerror("Words file", str(error), parent=self)
            return
        self.words_text.delete("1.0", "end")
        self.words_text.insert("1.0", "\n".join(puzzle.words))    # shows the cleaned words
        self.lab.set_puzzle(puzzle)

    def _apply_words(self) -> None:
        try:
            puzzle = parse_words(self.words_text.get("1.0", "end"), "typed")
        except ValueError as error:
            messagebox.showerror("Words", str(error), parent=self)
            return
        self.lab.set_puzzle(puzzle)
