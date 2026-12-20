"""Reusable widgets: an image viewer and a panel generated from a config dataclass."""
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from ar_wordsearch.core import describe


class ImageView(tk.Canvas):
    """Shows a numpy image scaled to fit. A Canvas, so the image never changes the widget's size."""

    def __init__(self, master):
        super().__init__(master, bg="#202020", highlightthickness=0)
        self._image = None
        self._photo = None            # Tk drops an image that nobody references
        self.bind("<Configure>", lambda e: self._redraw())

    def show(self, image: np.ndarray) -> None:
        self._image = image
        self._redraw()

    def _redraw(self) -> None:
        self.delete("all")
        image = self._image
        if image is None:
            return
        if image.dtype != np.uint8:    # float debug images: stretch to 0..255
            image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        ih, iw = image.shape[:2]
        cw, ch = self.winfo_width(), self.winfo_height()
        scale = min(cw / iw, ch / ih, 4.0)
        if scale <= 0:
            return
        w, h = max(1, int(iw * scale)), max(1, int(ih * scale))
        if (w, h) != (iw, ih):
            interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
            image = cv2.resize(image, (w, h), interpolation=interpolation)
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)
        data = b"P6 %d %d 255\n" % (w, h) + rgb.tobytes()      # PPM: no PNG encoding needed
        self._photo = tk.PhotoImage(width=w, height=h, data=data, format="PPM")
        self.create_image(cw // 2, ch // 2, image=self._photo)


class ScrollFrame(ttk.Frame):
    """A frame with a vertical scrollbar. Put widgets in self.body."""

    def __init__(self, master, width: int = 320):
        super().__init__(master)
        self._canvas = tk.Canvas(self, highlightthickness=0, width=width)
        bar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self.body = ttk.Frame(self._canvas)
        self.body.bind("<Configure>",
                       lambda e: self._canvas.configure(scrollregion=self._canvas.bbox("all")))
        window = self._canvas.create_window((0, 0), window=self.body, anchor="nw")
        self._canvas.bind("<Configure>", lambda e: self._canvas.itemconfigure(window, width=e.width))
        self._canvas.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self._canvas.pack(side="left", fill="both", expand=True)
        self.bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_wheel(self, event) -> None:
        widget = self.winfo_containing(event.x_root, event.y_root)
        while widget is not None:                     # scroll only if the pointer is inside this frame
            if widget is self:
                self._canvas.yview_scroll(-int(event.delta / 120), "units")
                return
            widget = widget.master


class ParamPanel(ScrollFrame):
    """Builds one widget per config field. Edits go straight into the config object."""

    def __init__(self, master, on_change):
        super().__init__(master)
        self._on_change = on_change

    def show(self, config) -> None:
        for child in self.body.winfo_children():
            child.destroy()
        if config is None:
            return
        for spec in describe(type(config)):
            row = ttk.Frame(self.body)
            row.pack(fill="x", padx=6, pady=3)
            ttk.Label(row, text=spec.name).pack(anchor="w")
            self._add_widget(row, config, spec)
            if spec.help:
                ttk.Label(row, text=spec.help, foreground="gray", wraplength=270).pack(anchor="w")

    def _add_widget(self, row, config, spec) -> None:
        value = getattr(config, spec.name)

        def set_value(new_value) -> None:
            setattr(config, spec.name, new_value)
            self._on_change()

        if spec.type is bool:
            var = tk.BooleanVar(value=value)
            widget = ttk.Checkbutton(row, variable=var, command=lambda: set_value(var.get()))
        elif spec.choices:
            var = tk.StringVar(value=value)
            widget = ttk.Combobox(row, textvariable=var, values=spec.choices, state="readonly")
            widget.bind("<<ComboboxSelected>>", lambda e: set_value(var.get()))
        elif spec.type in (int, float) and spec.minimum is not None and spec.maximum is not None:
            is_int = spec.type is int
            step = spec.step or (1 if is_int else (spec.maximum - spec.minimum) / 100)
            var = None
            widget = tk.Scale(row, from_=spec.minimum, to=spec.maximum, resolution=step,
                              orient="horizontal")
            widget.set(value)                         # set BEFORE connecting, or it counts as a change
            widget.configure(command=lambda v: set_value(int(float(v)) if is_int else float(v)))
        elif spec.type in (int, float, str):
            var = tk.StringVar(value=str(value))
            widget = ttk.Entry(row, textvariable=var)

            def commit(event=None) -> None:
                try:
                    set_value(spec.type(var.get()))
                except ValueError:
                    var.set(str(getattr(config, spec.name)))   # invalid text: go back to the old value
            widget.bind("<Return>", commit)
            widget.bind("<FocusOut>", commit)
        else:
            raise TypeError(f"Config field '{spec.name}' has unsupported type {spec.type}")
        widget._var = var                             # keep the Tk variable alive
        widget.pack(fill="x")