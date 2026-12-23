"""Themed widgets: ImageView, Slider, ScrollFrame, ParamPanel (shows what differs from defaults), ViewerArea."""
import tkinter as tk
from tkinter import ttk
from typing import Callable

import cv2
import numpy as np

from ar_wordsearch.core import describe
from . import theme as T


class ImageView(tk.Canvas):
    """Shows a numpy image scaled to fit. Redraws are debounced while the window is being resized."""

    def __init__(self, master):
        super().__init__(master, bg=T.BG, highlightthickness=0, bd=0)
        self._image = None
        self._message = ""
        self._photo = None            # Tk drops an image that nobody references
        self._job = None
        self.bind("<Configure>", self._on_configure)

    def show(self, image: np.ndarray | None, message: str = "") -> None:
        self._image, self._message = image, message
        self._draw()

    def _on_configure(self, event) -> None:
        if self._job is not None:
            self.after_cancel(self._job)
        self._job = self.after(70, self._draw)          # wait until resizing pauses

    def _draw(self) -> None:
        self._job = None
        cw, ch = self.winfo_width(), self.winfo_height()
        if cw < 8 or ch < 8:
            return
        self.delete("all")
        image = self._image
        if image is None:
            if self._message:
                self.create_text(cw // 2, ch // 2, text=self._message, fill=T.FAINT)
            return
        if image.dtype != np.uint8:    # float debug images: stretch to 0..255
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ih, iw = image.shape[:2]
        scale = min(cw / iw, ch / ih, 4.0)
        w, h = max(1, int(iw * scale)), max(1, int(ih * scale))
        if (w, h) != (iw, ih):
            image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        data = b"P6 %d %d 255\n" % (w, h) + rgb.tobytes()      # PPM: no PNG encoding needed
        self._photo = tk.PhotoImage(width=w, height=h, data=data, format="PPM")
        self.create_image(cw // 2, ch // 2, image=self._photo)


class Slider(tk.Canvas):
    """A thin slider drawn by hand so it matches the theme. command(value) is called only on user changes."""

    def __init__(self, master, minimum: float, maximum: float, value: float, step: float,
                 command: Callable[[float], None], is_int: bool, background: str | None = None):
        super().__init__(master, height=22, bg=background or T.PANEL, highlightthickness=0, bd=0, cursor="hand2")
        self._min, self._max, self._step, self._int = minimum, maximum, step, is_int
        self._command = command
        self._value = value
        self.bind("<Configure>", lambda e: self._redraw())
        self.bind("<Button-1>", self._on_mouse)
        self.bind("<B1-Motion>", self._on_mouse)

    def set(self, value: float) -> None:
        self._value = value
        self._redraw()

    def _fraction(self) -> float:
        return 0.0 if self._max == self._min else (self._value - self._min) / (self._max - self._min)

    def _redraw(self) -> None:
        self.delete("all")
        w, pad = self.winfo_width(), 8
        if w < 20:
            return
        x = pad + self._fraction() * (w - 2 * pad)
        self.create_line(pad, 11, w - pad, 11, fill=T.BORDER, width=3, capstyle="round")
        self.create_line(pad, 11, x, 11, fill=T.ACCENT, width=3, capstyle="round")
        self.create_oval(x - 6, 5, x + 6, 17, fill=T.TEXT, outline=T.BG, width=2)

    def _on_mouse(self, event) -> None:
        w, pad = self.winfo_width(), 8
        fraction = min(1.0, max(0.0, (event.x - pad) / max(1, w - 2 * pad)))
        value = self._min + fraction * (self._max - self._min)
        value = round((value - self._min) / self._step) * self._step + self._min
        value = min(self._max, max(self._min, value))
        value = int(round(value)) if self._int else round(value, 6)
        if value != self._value:
            self._value = value
            self._redraw()
            self._command(value)


class ScrollFrame(ttk.Frame):
    """A frame with a vertical scrollbar. Put widgets in self.body."""

    def __init__(self, master):
        super().__init__(master, style="Panel.TFrame")
        self._canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg=T.PANEL)
        bar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self.body = ttk.Frame(self._canvas, style="Panel.TFrame")
        self.body.bind("<Configure>", lambda e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        window = self._canvas.create_window((0, 0), window=self.body, anchor="nw")
        self._canvas.bind("<Configure>", lambda e: self._canvas.itemconfigure(window, width=e.width))
        self._canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, event) -> None:
        try:
            widget = self.winfo_containing(event.x_root, event.y_root)
        except (KeyError, tk.TclError):
            # ttk Combobox popdown windows can disappear during mouse-wheel events.
            return

        try:
            while widget is not None:
                if widget is self:
                    amount = -int(event.delta / 120)
                    self._canvas.yview_scroll(amount, "units")
                    return
                widget = widget.master
        except (KeyError, tk.TclError):
            return


def fmt(value) -> str:
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


class ParamPanel(ScrollFrame):
    """One row per config field. Edits go straight into the config object; fields that differ
    from their default are highlighted and get a 'reset' link."""

    def __init__(self, master, on_change: Callable):
        super().__init__(master)
        self._on_change = on_change

    def show(self, config) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        self._config = config
        if config is None:
            ttk.Label(self.body, text="No parameters", style="Panel.Faint.TLabel").pack(padx=14, pady=14)
            return
        specs = describe(type(config))
        groups = list(dict.fromkeys(spec.group for spec in specs))     # groups in order of first use
        for group in groups:
            if group:
                band = tk.Frame(self.body, bg=T.RAISED)
                band.pack(fill="x", padx=14, pady=(18, 0))
                tk.Frame(band, bg=T.LILAC, width=6).pack(side="left", fill="y")
                tk.Label(band, text=group, bg=T.RAISED, fg=T.TEXT, font=("Segoe UI", 10, "bold"),
                         padx=10, pady=5).pack(side="left")
            for spec in specs:
                if spec.group == group:
                    self._add_row(config, spec)

    def _add_row(self, config, spec) -> None:
        row = ttk.Frame(self.body, style="Panel.TFrame")
        row.pack(fill="x", padx=14, pady=(10, 0))
        head = ttk.Frame(row, style="Panel.TFrame")
        head.pack(fill="x")
        name = ttk.Label(head, text=spec.name, style="Panel.TLabel")
        name.pack(side="left")
        reset = ttk.Button(head, text="reset", style="Link.TButton")
        value_label = ttk.Label(head, style="Panel.Muted.TLabel")
        value_label.pack(side="right")
        widgets = {}

        def mark() -> None:
            changed = getattr(config, spec.name) != spec.default
            name.configure(style="Panel.Accent.TLabel" if changed else "Panel.TLabel")
            if changed:
                reset.pack(side="right", padx=(0, 8))
            else:
                reset.pack_forget()
            value_label.configure(text=fmt(getattr(config, spec.name)))

        def set_value(new_value, notify: bool = True) -> None:
            setattr(config, spec.name, new_value)
            mark()
            if notify:
                self._on_change(spec, new_value)

        def do_reset() -> None:
            set_value(spec.default)
            widgets["apply"](spec.default)

        reset.configure(command=do_reset)
        value = getattr(config, spec.name)

        if spec.type is bool:
            var = tk.BooleanVar(value=value)
            ttk.Checkbutton(row, text="enabled", variable=var, style="Panel.TCheckbutton",
                            command=lambda: set_value(var.get())).pack(anchor="w", pady=(2, 0))
            widgets["apply"] = var.set
            row._var = var
        elif spec.choices:
            var = tk.StringVar(value=value)
            box = ttk.Combobox(row, textvariable=var, values=spec.choices, state="readonly")
            box.pack(fill="x", pady=(2, 0))
            box.bind("<<ComboboxSelected>>", lambda e: set_value(var.get()))
            widgets["apply"] = var.set
            row._var = var
        elif spec.type in (int, float) and spec.minimum is not None and spec.maximum is not None:
            is_int = spec.type is int
            step = spec.step or (1 if is_int else (spec.maximum - spec.minimum) / 100)
            slider = Slider(row, spec.minimum, spec.maximum, value, step, set_value, is_int)
            slider.pack(fill="x", pady=(2, 0))
            widgets["apply"] = slider.set
        elif spec.type in (int, float, str):
            var = tk.StringVar(value=str(value))
            entry = ttk.Entry(row, textvariable=var)
            entry.pack(fill="x", pady=(2, 0))

            def commit(event=None) -> None:
                try:
                    set_value(spec.type(var.get()))
                except ValueError:
                    var.set(str(getattr(config, spec.name)))   # invalid text: back to the old value
            entry.bind("<Return>", commit)
            entry.bind("<FocusOut>", commit)
            widgets["apply"] = lambda v: var.set(str(v))
            row._var = var
        else:
            raise TypeError(f"Config field '{spec.name}' has unsupported type {spec.type}")
        if spec.help:
            ttk.Label(row, text=spec.help, style="Panel.Faint.TLabel", wraplength=300,
                      font=("Segoe UI", 9)).pack(anchor="w", pady=(2, 0))
        mark()


LAYOUTS = ["Auto", "Side by side", "Stacked", "Grid", "Selected only"]


class ViewerArea(ttk.Frame):
    """One image pane per pipeline. The panes always fill the whole area. Clicking one selects its pipeline."""

    def __init__(self, master, on_select: Callable[[str], None]):
        super().__init__(master, style="TFrame")
        self._on_select = on_select
        self._panes: dict[str, tuple[ttk.Frame, ttk.Label, ImageView]] = {}
        self._selected = ""
        self._mode = LAYOUTS[0]
        self._aspect = 4 / 3
        self._grid_size = (0, 0)
        self.bind("<Configure>", lambda e: self._arrange())

    def set_slots(self, names: list[str], selected: str) -> None:
        for frame, _, _ in self._panes.values():
            frame.destroy()
        self._panes.clear()
        for name in names:
            frame = ttk.Frame(self, style="TFrame")
            head = ttk.Label(frame, text=name, style="Pane.TLabel")
            head.pack(fill="x")
            view = ImageView(frame)
            view.pack(fill="both", expand=True)
            for widget in (head, view):
                widget.bind("<Button-1>", lambda e, n=name: self._on_select(n))
            self._panes[name] = (frame, head, view)
        self.mark_selected(selected)

    def set_layout(self, mode: str) -> None:
        self._mode = mode
        self._arrange()

    def _columns(self, count: int) -> int:
        if self._mode == "Side by side":
            return count
        if self._mode == "Stacked" or count == 1:
            return 1
        if self._mode == "Grid":
            return 2 if count <= 4 else 3
        width, height = max(1, self.winfo_width()), max(1, self.winfo_height())

        def image_size(columns: int) -> float:          # height an image gets with this many columns
            rows = -(-count // columns)
            return min(width / columns / self._aspect, height / rows)

        return max(range(1, count + 1), key=image_size)

    def _arrange(self) -> None:
        names = list(self._panes)
        if self._mode == "Selected only":
            names = [n for n in names if n == self._selected]
        if not names:
            return
        columns = self._columns(len(names))
        rows = -(-len(names) // columns)
        for frame, _, _ in self._panes.values():
            frame.grid_forget()
        for index, name in enumerate(names):
            self._panes[name][0].grid(row=index // columns, column=index % columns, sticky="nsew", padx=2, pady=2)
        # reset every column and row first: Tk otherwise keeps space for ones that are now empty
        for i in range(max(6, *self._grid_size)):
            self.columnconfigure(i, weight=1 if i < columns else 0, uniform="col" if i < columns else "")
            self.rowconfigure(i, weight=1 if i < rows else 0, uniform="row" if i < rows else "")
        self._grid_size = (columns, rows)

    def mark_selected(self, name: str) -> None:
        self._selected = name
        for key, (_, head, _) in self._panes.items():
            head.configure(style="PaneSel.TLabel" if key == name else "Pane.TLabel")
        self._arrange()

    def show(self, images: dict[str, np.ndarray | None], captions: dict[str, str]) -> None:
        images = {k: v for k, v in images.items() if isinstance(v, np.ndarray) and v.ndim in (2, 3) and v.size}
        first = next(iter(images.values()), None)
        if first is not None:
            aspect = first.shape[1] / first.shape[0]
            if abs(aspect - self._aspect) > 0.01:
                self._aspect = aspect
                self._arrange()
        for name, (_, head, view) in self._panes.items():
            head.configure(text=captions.get(name, name))
            view.show(images.get(name), "nothing to show here")
