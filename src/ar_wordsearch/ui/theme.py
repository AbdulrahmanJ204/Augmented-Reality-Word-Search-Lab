"""Soft pastel minimalist look with light and dark modes. All colors live here."""
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

_NAMES = "BG PANEL RAISED HOVER BORDER TEXT MUTED FAINT ACCENT ACCENT_DIM FILL ON_ACCENT GOOD WARN BAD LAVENDER SAGE PEACH LILAC".split()
# 60% BG, 30% PANEL/RAISED, 10% pastels: periwinkle (ACCENT), sage (GOOD), peach (WARN), lavender (selection).
# Every color is unique inside a palette: the theme switch maps old colors to new ones.
PALETTES = {
    "light": "#dde0e9 #f8f8fa #e9ebf1 #dcdfe9 #bfc3d1 #2b2f3a #4d5364 #555b6c #4757a6 #dbe0f7 #b9c3f0 #1f2440 #335c43 #834928 #923750 #e2d9f6 #a5cdb0 #f2bd9c #c3b2ec".split(),
    "dark": "#0f1116 #20232c #2a2e39 #353a48 #474e61 #dfe2ea #b0b6c6 #9aa1b4 #aab6ee #353c5c #b4bff2 #1a1e33 #a9cdb0 #ecc0a2 #e8a5b4 #453b62 #8fbf9b #dea786 #a996de".split(),
}
MODE = "dark"
MONO = ("Consolas", 9)


def set_mode(mode: str) -> dict[str, str]:
    """Switch the palette and return {old color: new color}."""
    global MODE
    old = PALETTES[MODE]
    MODE = mode
    globals().update(zip(_NAMES, PALETTES[mode]))
    return dict(zip(old, PALETTES[mode]))


set_mode(MODE)


def apply(root: tk.Tk) -> None:
    root.configure(bg=BG)
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont"):
        tkfont.nametofont(name).configure(family="Segoe UI", size=10)
    root.option_add("*TCombobox*Listbox.background", RAISED)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT_DIM)
    root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
    root.option_add("*TCombobox*Listbox.borderWidth", 0)

    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=BG, foreground=TEXT, bordercolor=BORDER, lightcolor=BORDER,
                darkcolor=BORDER, focuscolor=BG, troughcolor=BG, relief="flat")

    # frames and labels, one family per surface color
    for prefix, color in (("", BG), ("Panel.", PANEL), ("Bar.", PANEL), ("Card.", RAISED)):
        s.configure(f"{prefix}TFrame", background=color)
        s.configure(f"{prefix}TLabel", background=color, foreground=TEXT)
        s.configure(f"{prefix}Muted.TLabel", background=color, foreground=MUTED)
        s.configure(f"{prefix}Faint.TLabel", background=color, foreground=FAINT)
        s.configure(f"{prefix}Accent.TLabel", background=color, foreground=WARN)
        s.configure(f"{prefix}TCheckbutton", background=color, foreground=TEXT, indicatorbackground=RAISED,
                    indicatorforeground=ACCENT, upperbordercolor=BORDER, lowerbordercolor=BORDER)
        s.map(f"{prefix}TCheckbutton", background=[("active", color)],
              indicatorbackground=[("selected", ACCENT_DIM), ("!selected", RAISED)])
    s.configure("Title.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 11, "bold"))
    s.configure("Pane.TLabel", background=RAISED, foreground=MUTED, padding=(10, 4))
    s.configure("PaneSel.TLabel", background=LAVENDER, foreground=TEXT, padding=(10, 4))

    # buttons
    s.configure("TButton", background=RAISED, foreground=TEXT, padding=(12, 6), borderwidth=0, relief="flat")
    s.map("TButton", background=[("active", HOVER), ("disabled", PANEL)], foreground=[("disabled", FAINT)])
    s.configure("Accent.TButton", background=SAGE, foreground=ON_ACCENT, padding=(16, 6))
    s.map("Accent.TButton", background=[("active", GOOD)])
    s.configure("Ghost.TButton", background=PANEL, foreground=MUTED, padding=(10, 6))
    s.map("Ghost.TButton", background=[("active", HOVER)], foreground=[("active", TEXT), ("disabled", FAINT)])
    s.configure("Link.TButton", background=PANEL, foreground=ACCENT, padding=(4, 0))
    s.map("Link.TButton", background=[("active", PANEL)], foreground=[("active", TEXT)])
    s.configure("Chip.TButton", background=RAISED, foreground=TEXT, padding=(12, 5))

    s.configure("TMenubutton", background=RAISED, foreground=TEXT, arrowcolor=MUTED, padding=(12, 6),
                borderwidth=0, relief="flat")
    s.map("TMenubutton", background=[("active", HOVER)])

    # selectable pieces without the radio indicator: pipeline chips, stage navigation, right-panel tabs
    plain = [("Radiobutton.padding", {"sticky": "nswe", "children": [("Radiobutton.label", {"sticky": "nswe"})]})]
    for name, bg, pad, anchor in (("Nav", PANEL, (10, 6), "w"), ("Chip", RAISED, (14, 5), "center"),
                                  ("Tab", PANEL, (12, 6), "center")):
        s.layout(f"{name}.TRadiobutton", plain)
        s.configure(f"{name}.TRadiobutton", background=bg, foreground=MUTED, padding=pad, anchor=anchor,
                    borderwidth=0, relief="flat")
        s.map(f"{name}.TRadiobutton", background=[("selected", LAVENDER if name == "Chip" else ACCENT_DIM), ("active", HOVER)],
              foreground=[("selected", TEXT), ("active", TEXT)])

    # inputs
    s.configure("TCombobox", fieldbackground=RAISED, background=RAISED, foreground=TEXT, arrowcolor=MUTED,
                bordercolor=RAISED, lightcolor=RAISED, darkcolor=RAISED, padding=5, selectbackground=RAISED,
                selectforeground=TEXT)
    s.map("TCombobox", fieldbackground=[("readonly", RAISED)], background=[("active", HOVER)],
          arrowcolor=[("active", TEXT)], selectbackground=[("readonly", RAISED)],
          selectforeground=[("readonly", TEXT)])
    s.configure("TEntry", fieldbackground=RAISED, foreground=TEXT, insertcolor=TEXT, bordercolor=RAISED,
                lightcolor=RAISED, darkcolor=RAISED, padding=5)
    s.configure("TSpinbox", fieldbackground=RAISED, foreground=TEXT, arrowcolor=MUTED, bordercolor=RAISED,
                lightcolor=RAISED, darkcolor=RAISED, background=RAISED, padding=4)

    s.configure("Vertical.TScrollbar", background=RAISED, troughcolor=PANEL, bordercolor=PANEL,
                lightcolor=PANEL, darkcolor=PANEL, arrowcolor=PANEL, gripcount=0, arrowsize=8)
    s.map("Vertical.TScrollbar", background=[("active", HOVER)])
    s.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {"sticky": "ns", "children": [
        ("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])

    s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=26,
                borderwidth=0, relief="flat")
    s.map("Treeview", background=[("selected", ACCENT_DIM)], foreground=[("selected", TEXT)])
    s.configure("Treeview.Heading", background=PANEL, foreground=FAINT, relief="flat", padding=(6, 6),
                font=("Segoe UI", 9))
    s.map("Treeview.Heading", background=[("active", PANEL)])
    s.layout("Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
    s.configure("TSeparator", background=BORDER)


def title_bar(window: tk.Misc) -> None:
    """Color the Windows title bar to match. Windows 11 takes exact colors, Windows 10 only dark or light."""
    try:
        import ctypes
        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())

        def send(attribute: int, value: int) -> None:
            data = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data))

        def colorref(color: str) -> int:               # Windows wants 0x00BBGGRR
            return int(color[5:7] + color[3:5] + color[1:3], 16)

        send(20, int(MODE == "dark"))
        send(35, colorref(BG))
        send(36, colorref(TEXT))
    except (AttributeError, OSError):                  # not Windows
        pass
