# SPDX-License-Identifier: GPL-3.0-or-later
"""Light theme, ttk styles and small layout helpers for the QWIK windows.

Everything visual lives here: colour tokens, fonts, spacing, the ttk styles and
the helpers (section, field, button_bar, tooltip, fit_window, ScrollableFrame,
table). Windows call apply_theme(root) once, before any widget is created, and
then use the style names below. Colours are set explicitly, also for plain Tk
widgets, so macOS dark mode cannot produce white text on a white background.
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import font as tkfont
from tkinter import ttk

# ---------------------------------------------------------------- tokens

BG = "#F6F7F9"          # window background
SURFACE = "#FFFFFF"     # cards, fields, tables
SIDEBAR = "#EEF1F5"     # navigation column, table headers, status bar
BORDER = "#D5DAE1"
TEXT = "#1B2430"
MUTED = "#5A6675"
ACCENT = "#1F5FA8"
ACCENT_HOVER = "#194E8A"
ACCENT_TINT = "#E3EDF8"
ACCENT_DISABLED = "#9DB8D6"
DANGER = "#B3261E"
DANGER_HOVER = "#8F1E17"
ZEBRA = "#F3F6FA"
FOCUS = ACCENT          # focus ring colour (entries, buttons, checks)
WHITE = "#FFFFFF"

# One categorical palette for every chart (dashboards, networks' legends).
CATEGORICAL = (
    "#1F5FA8",  # blue
    "#B45309",  # amber
    "#2E7D32",  # green
    "#7B1FA2",  # purple
    "#0E7490",  # teal
    "#BE185D",  # rose
    "#4D5B6E",  # slate
    "#8A6D00",  # olive
)

# Spacing in pixels: multiples of 4 only.
SP_XS = 4
SP_SM = 8
SP_MD = 12
SP_LG = 16
SP_XL = 24

MIN_WINDOW = (1024, 640)
MAIN_WINDOW = (1280, 820)

_FONTS: dict[str, tkfont.Font] = {}


# ---------------------------------------------------------------- fonts

def _default_family_and_size(root):
    base = tkfont.nametofont("TkDefaultFont", root=root)
    family = base.actual("family")
    size = abs(int(base.actual("size") or 13))
    return family, max(11, size)


def make_fonts(root):
    """Named fonts derived from TkDefaultFont: UI, bold, heading (+3), small (-1), mono.

    Japanese text uses the same family: macOS and Windows fall back to a CJK face
    for glyphs the family lacks, so no family name is hard-coded here.
    """
    family, size = _default_family_and_size(root)
    specs = {
        "ui": dict(family=family, size=size),
        "bold": dict(family=family, size=size, weight="bold"),
        "heading": dict(family=family, size=size + 3, weight="bold"),
        "small": dict(family=family, size=max(9, size - 1)),
        "mono": dict(family="Menlo" if sys.platform == "darwin" else "Courier", size=size),
    }
    fonts = {}
    for key, options in specs.items():
        name = f"Qwik.{key}"
        if name in root.tk.call("font", "names"):
            fonts[key] = tkfont.Font(root=root, name=name, exists=True)
            fonts[key].configure(**options)
        else:
            fonts[key] = tkfont.Font(root=root, name=name, **options)
    _FONTS.clear()
    _FONTS.update(fonts)
    return fonts


def font(key):
    """Named font by key ('ui', 'bold', 'heading', 'small', 'mono'); call after apply_theme."""
    return _FONTS[key]


# ---------------------------------------------------------------- styles

def apply_theme(root):
    """Set the light theme on root. Safe to call before any other window exists."""
    fonts = make_fonts(root)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass
    root.configure(background=BG)
    _option_defaults(root, fonts["ui"])
    _configure_styles(style, fonts)
    return fonts


def _option_defaults(root, ui_font):
    """Colours for plain Tk widgets (Text, Canvas, Listbox, Menu, Toplevel, combobox popdown)."""
    root.option_add("*Font", ui_font, 80)
    root.option_add("*Background", SURFACE, 80)
    root.option_add("*Foreground", TEXT, 80)
    root.option_add("*Toplevel.background", BG, 80)
    root.option_add("*Canvas.background", SURFACE, 80)
    root.option_add("*Text.background", SURFACE, 80)
    root.option_add("*Text.foreground", TEXT, 80)
    root.option_add("*Text.insertBackground", TEXT, 80)
    root.option_add("*Listbox.background", SURFACE, 80)
    root.option_add("*Listbox.foreground", TEXT, 80)
    root.option_add("*Listbox.selectBackground", ACCENT, 80)
    root.option_add("*Listbox.selectForeground", WHITE, 80)
    root.option_add("*TCombobox*Listbox.background", SURFACE, 80)
    root.option_add("*TCombobox*Listbox.foreground", TEXT, 80)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT, 80)
    root.option_add("*TCombobox*Listbox.selectForeground", WHITE, 80)
    root.option_add("*Menu.background", SURFACE, 80)
    root.option_add("*Menu.foreground", TEXT, 80)
    root.option_add("*Menu.activeBackground", ACCENT, 80)
    root.option_add("*Menu.activeForeground", WHITE, 80)
    root.option_add("*Menu.selectColor", TEXT, 80)
    root.option_add("*Menu.disabledForeground", MUTED, 80)
    root.option_add("*Entry.background", SURFACE, 80)
    root.option_add("*Entry.foreground", TEXT, 80)
    root.option_add("*Entry.insertBackground", TEXT, 80)
    root.option_add("*Entry.selectBackground", ACCENT, 80)
    root.option_add("*Entry.selectForeground", WHITE, 80)
    root.option_add("*Entry.disabledBackground", BG, 80)
    root.option_add("*Entry.disabledForeground", MUTED, 80)


def _configure_styles(style, fonts):
    ui, bold, heading, small = fonts["ui"], fonts["bold"], fonts["heading"], fonts["small"]
    style.configure(
        ".",
        background=BG,
        foreground=TEXT,
        font=ui,
        bordercolor=BORDER,
        lightcolor=SURFACE,
        darkcolor=BORDER,
        troughcolor=SIDEBAR,
        fieldbackground=SURFACE,
        selectbackground=ACCENT,
        selectforeground=WHITE,
        insertcolor=TEXT,
        focuscolor=FOCUS,
    )
    style.map(".", foreground=[("disabled", MUTED)])

    # Frames and labels
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=SURFACE, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("Sidebar.TFrame", background=SIDEBAR)
    style.configure("StatusBar.TFrame", background=SIDEBAR, bordercolor=BORDER, relief="solid", borderwidth=1)
    style.configure("TLabel", background=BG, foreground=TEXT, font=ui)
    style.configure("Heading.TLabel", background=BG, foreground=TEXT, font=heading)
    style.configure("Sidebar.TLabel", background=SIDEBAR, foreground=TEXT, font=bold)
    style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=ui)
    style.configure("Status.TLabel", background=SIDEBAR, foreground=TEXT, font=ui)
    style.configure("Hint.TLabel", background=BG, foreground=MUTED, font=small)
    style.configure("Card.TLabel", background=SURFACE, foreground=TEXT, font=ui)
    style.configure("CardHeading.TLabel", background=SURFACE, foreground=TEXT, font=bold)
    style.configure("CardMuted.TLabel", background=SURFACE, foreground=MUTED, font=ui)
    style.configure("CardHint.TLabel", background=SURFACE, foreground=MUTED, font=small)
    style.configure("CardStatus.TLabel", background=SURFACE, foreground=TEXT, font=ui)
    style.configure("Separator.TSeparator", background=BORDER)
    style.configure("TSeparator", background=BORDER)

    # Buttons: quiet by default, one Primary per view or dialog, Danger for destructive actions.
    style.configure(
        "TButton",
        background=SURFACE,
        foreground=TEXT,
        bordercolor=BORDER,
        lightcolor=SURFACE,
        darkcolor=BORDER,
        focuscolor=FOCUS,
        padding=(SP_MD, SP_SM - 2),
        relief="flat",
        font=ui,
    )
    style.map(
        "TButton",
        background=[("disabled", BG), ("pressed", ACCENT_TINT), ("active", ACCENT_TINT)],
        foreground=[("disabled", MUTED)],
        bordercolor=[("focus", FOCUS)],
    )
    style.configure("TMenubutton", background=SURFACE, foreground=TEXT, bordercolor=BORDER, padding=(SP_MD, SP_SM - 2))
    style.map("TMenubutton", background=[("disabled", BG), ("active", ACCENT_TINT)], foreground=[("disabled", MUTED)])
    style.configure(
        "Primary.TButton",
        background=ACCENT,
        foreground=WHITE,
        bordercolor=ACCENT,
        lightcolor=ACCENT,
        darkcolor=ACCENT,
        padding=(SP_MD, SP_SM - 2),
        font=bold,
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", ACCENT_DISABLED), ("pressed", ACCENT_HOVER), ("active", ACCENT_HOVER)],
        foreground=[("disabled", WHITE)],
        bordercolor=[("focus", TEXT)],
    )
    style.configure(
        "Danger.TButton",
        background=DANGER,
        foreground=WHITE,
        bordercolor=DANGER,
        lightcolor=DANGER,
        darkcolor=DANGER,
        padding=(SP_MD, SP_SM - 2),
    )
    style.map(
        "Danger.TButton",
        background=[("disabled", ACCENT_DISABLED), ("pressed", DANGER_HOVER), ("active", DANGER_HOVER)],
        foreground=[("disabled", WHITE)],
    )
    # Sidebar navigation: flat, left aligned; the current page is marked with the 'selected' state.
    style.configure(
        "Nav.TButton",
        background=SIDEBAR,
        foreground=TEXT,
        bordercolor=SIDEBAR,
        lightcolor=SIDEBAR,
        darkcolor=SIDEBAR,
        anchor="w",
        padding=(SP_LG, SP_SM),
    )
    style.map(
        "Nav.TButton",
        background=[("selected", ACCENT_TINT), ("active", ACCENT_TINT)],
        foreground=[("selected", ACCENT), ("disabled", MUTED)],
    )

    # Fields: visible focus ring (accent border) on entries, comboboxes and spinboxes.
    for name in ("TEntry", "TCombobox", "TSpinbox"):
        style.configure(
            name,
            fieldbackground=SURFACE,
            foreground=TEXT,
            bordercolor=BORDER,
            lightcolor=BORDER,
            darkcolor=BORDER,
            insertcolor=TEXT,
            padding=(SP_SM, SP_XS),
            arrowcolor=MUTED,
        )
        style.map(
            name,
            fieldbackground=[("readonly", SURFACE), ("disabled", BG)],
            foreground=[("disabled", MUTED)],
            bordercolor=[("focus", FOCUS)],
            lightcolor=[("focus", FOCUS)],
            darkcolor=[("focus", FOCUS)],
        )

    # Checks and radios: clear on/off states and a dimmed disabled state.
    for name in ("TCheckbutton", "TRadiobutton"):
        style.configure(
            name,
            background=BG,
            foreground=TEXT,
            focuscolor=FOCUS,
            indicatorbackground=SURFACE,
            indicatorforeground=ACCENT,
            indicatormargin=(0, 0, SP_XS, 0),
            font=ui,
        )
        style.map(
            name,
            background=[("active", BG)],
            indicatorbackground=[("disabled", BG), ("selected", ACCENT_TINT)],
            indicatorforeground=[("disabled", BORDER), ("selected", ACCENT)],
            foreground=[("disabled", MUTED)],
        )
    style.configure("Card.TCheckbutton", background=SURFACE)
    style.map("Card.TCheckbutton", background=[("active", SURFACE)])
    style.configure("Card.TRadiobutton", background=SURFACE)
    style.map("Card.TRadiobutton", background=[("active", SURFACE)])

    # Tables
    style.configure(
        "Treeview",
        background=SURFACE,
        fieldbackground=SURFACE,
        foreground=TEXT,
        bordercolor=BORDER,
        rowheight=_row_height(fonts["ui"]),
        font=ui,
    )
    style.map(
        "Treeview",
        background=[("selected", ACCENT)],
        foreground=[("selected", WHITE)],
    )
    style.configure(
        "Treeview.Heading",
        background=SIDEBAR,
        foreground=TEXT,
        bordercolor=BORDER,
        lightcolor=SIDEBAR,
        darkcolor=SIDEBAR,
        font=bold,
        relief="flat",
        padding=(SP_XS, SP_XS),
    )
    style.map("Treeview.Heading", background=[("active", ACCENT_TINT)])

    # Notebook (dashboards and dialogs with several tabs)
    style.configure("TNotebook", background=BG, bordercolor=BORDER)
    style.configure("TNotebook.Tab", background=SIDEBAR, foreground=MUTED, padding=(SP_MD, SP_SM - 2), font=ui)
    style.map(
        "TNotebook.Tab",
        background=[("selected", SURFACE)],
        foreground=[("selected", TEXT)],
    )

    # Scrollbars and progress
    for name in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        style.configure(
            name,
            background=BORDER,
            troughcolor=BG,
            bordercolor=BG,
            arrowcolor=MUTED,
            lightcolor=BORDER,
            darkcolor=BORDER,
            gripcount=0,
        )
        style.map(name, background=[("active", MUTED), ("pressed", MUTED)])
    for name in ("Horizontal.TProgressbar", "Vertical.TProgressbar"):
        style.configure(name, background=ACCENT, troughcolor=ACCENT_TINT, bordercolor=ACCENT_TINT, lightcolor=ACCENT, darkcolor=ACCENT)

    # Paned windows (split between table and detail)
    style.configure("TPanedwindow", background=BG)


def _row_height(ui_font):
    """Treeview row height from the font's line spacing, so no text is clipped."""
    return max(20, int(ui_font.metrics("linespace")) + SP_SM)


def row_height(widget_font=None):
    """Public version of the row height for tables built outside this module."""
    return _row_height(widget_font or font("ui"))


# ---------------------------------------------------------------- layout helpers

def section(parent, title, hint=None, wraplength=520):
    """A white card with a bold title and an optional muted hint. Returns the card;
    add the content to card.body and pack the card."""
    card = ttk.Frame(parent, style="Card.TFrame", padding=SP_MD)
    ttk.Label(card, text=title, style="CardHeading.TLabel").pack(anchor="w")
    if hint:
        ttk.Label(card, text=hint, style="CardHint.TLabel", wraplength=wraplength, justify="left").pack(
            anchor="w", pady=(SP_XS, 0)
        )
    body = ttk.Frame(card, style="Card.TFrame")
    body.pack(fill=tk.BOTH, expand=True, pady=(SP_SM, 0))
    card.body = body
    return card


def field(parent, label, make_widget, hint=None, label_width=18, style="TLabel", hint_style="Hint.TLabel"):
    """One labelled row: label, the widget, and an optional hint. make_widget(row) must create the
    widget with row as its parent; a ready widget is accepted only if its parent is row's child.
    Returns the row frame (pack or grid it). Use hint_style='CardHint.TLabel' inside cards."""
    row = ttk.Frame(parent, style="Card.TFrame" if hint_style == "CardHint.TLabel" else "TFrame")
    ttk.Label(row, text=label, width=label_width, anchor="w", style=style).grid(row=0, column=0, sticky="w")
    widget = make_widget(row) if callable(make_widget) else make_widget
    widget.grid(row=0, column=1, sticky="w", padx=(SP_SM, 0))
    if hint:
        ttk.Label(row, text=hint, style=hint_style).grid(row=0, column=2, sticky="w", padx=(SP_SM, 0))
    row.columnconfigure(2, weight=1)
    return row


def button_bar(parent, pad=(SP_MD, SP_SM, SP_MD, SP_MD)):
    """Footer row for dialogs, packed at the bottom so it stays visible. Pack the buttons with
    side=tk.RIGHT in the order primary first, then Cancel: pack puts the first one rightmost."""
    bar = ttk.Frame(parent, padding=pad)
    bar.pack(side=tk.BOTTOM, fill=tk.X)
    bar.is_footer = True
    return bar


class Tooltip:
    """Shows text after a short delay on hover and on keyboard focus. set_text() may change it any time."""

    def __init__(self, widget, text, delay_ms=500):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self._after = None
        self._window = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<FocusIn>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<FocusOut>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def set_text(self, text):
        self.text = text

    def _schedule(self, _event=None):
        if not self.text:
            return
        self._cancel()
        self._after = self.widget.after(self.delay_ms, self._show)

    def _cancel(self):
        if self._after is not None:
            try:
                self.widget.after_cancel(self._after)
            except tk.TclError:
                pass
            self._after = None

    def _show(self):
        self._after = None
        if self._window is not None or not self.text:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        window = tk.Toplevel(self.widget)
        window.wm_overrideredirect(True)
        window.wm_geometry(f"+{x}+{y}")
        label = tk.Label(
            window,
            text=self.text,
            justify="left",
            background="#1B2430",
            foreground=WHITE,
            relief="solid",
            borderwidth=1,
            padx=SP_SM,
            pady=SP_XS,
            wraplength=360,
            font=font("small"),
        )
        label.pack()
        self._window = window

    def _hide(self, _event=None):
        self._cancel()
        if self._window is not None:
            self._window.destroy()
            self._window = None


def menubutton_with_commands(parent, text, commands):
    """Menu button whose menu holds (label, command) pairs. Use for result windows with more than two exports."""
    button = ttk.Menubutton(parent, text=text)
    menu = tk.Menu(button, tearoff=False)
    for label, command in commands:
        menu.add_command(label=label, command=command)
    button["menu"] = menu
    return button


def tooltip(widget, text):
    """Attach a tooltip to widget (hover and keyboard focus). Returns the Tooltip."""
    tip = Tooltip(widget, text)
    widget._qwik_tooltip = tip
    return tip


def tooltip_text(widget):
    """Text of the tooltip attached with tooltip(), or '' when there is none."""
    tip = getattr(widget, "_qwik_tooltip", None)
    return tip.text if tip is not None else ""


def screen_size(win):
    """Usable size for a window in pixels: the whole screen minus about 80 px for the menu bar and dock.
    Tests patch this function to 1024x640 and 1280x820."""
    return win.winfo_screenwidth(), max(240, win.winfo_screenheight() - 80)


def fit_window(win, width, height, minw=None, minh=None, parent=None):
    """Size win to width x height, capped to screen_size() (never to the parent window). Centre it on
    parent when parent is mapped, otherwise on the usable screen, and keep it on screen. The minimum
    size keeps content from being squeezed below minw/minh."""
    win.update_idletasks()
    usable_w, usable_h = screen_size(win)
    w = min(width, max(320, usable_w))
    h = min(height, max(240, usable_h))
    if parent is not None and parent.winfo_viewable() and parent.winfo_width() > 1:
        x = parent.winfo_rootx() + (parent.winfo_width() - w) // 2
        y = parent.winfo_rooty() + (parent.winfo_height() - h) // 2
    else:
        x = (usable_w - w) // 2
        y = (usable_h - h) // 2
    x = min(max(0, x), max(0, usable_w - w))
    y = min(max(0, y), max(0, usable_h - h))
    win.geometry(f"{w}x{h}+{x}+{y}")
    win.minsize(min(minw or w, w), min(minh or h, h))
    return w, h


def dialog_size(win, width, height, minw=None, minh=None):
    """fit_window for a window, centred on its parent. Use once per window, before its content is built."""
    return fit_window(win, width, height, minw, minh, parent=win.master)


def bind_keys(win, close, primary=None):
    """Esc and the window's close button call close(). Return runs primary() unless the focus is in a
    multi-line Text. Pass primary=None for windows that have no primary action."""
    win.bind("<Escape>", lambda _event: close(), add="+")
    win.protocol("WM_DELETE_WINDOW", close)
    if primary is not None:
        def run_primary(event):
            if isinstance(event.widget, tk.Text):
                return None
            primary()
            return "break"

        win.bind("<Return>", run_primary, add="+")


WHEEL_OWN_CLASSES = ("Treeview", "Text", "Listbox", "TCombobox", "Combobox", "Spinbox", "TSpinbox")


class ScrollableFrame(ttk.Frame):
    """A frame whose content scrolls vertically. Put content in .inner.

    The mouse wheel scrolls the frame under the pointer. Each toplevel has one wheel handler, shared by
    all scroll frames in it, so one wheel event scrolls one step, and closing a window does not affect
    other windows. Trees, text boxes, listboxes and comboboxes keep their own wheel behaviour.
    """

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0, background=BG)
        self.scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.inner = ttk.Frame(self)
        self._window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner.bind("<Configure>", self._update_region)
        self.canvas.bind("<Configure>", self._match_width)
        _install_wheel_router(self.winfo_toplevel())

    def _update_region(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _match_width(self, event):
        self.canvas.itemconfigure(self._window_id, width=event.width)

    def scroll_for_wheel(self, event):
        """Scroll by one step for a wheel event; nothing happens when the content fits."""
        if event.num == 4:
            units = -1
        elif event.num == 5:
            units = 1
        elif sys.platform == "darwin":
            units = -1 if event.delta > 0 else 1 if event.delta < 0 else 0
        else:
            units = -int(event.delta / 120) or (-1 if event.delta > 0 else 1)
        first, last = self.canvas.yview()
        if units and not (first <= 0.0 and last >= 1.0):
            self.canvas.yview_scroll(units, "units")


def _wheel_target(widget, top):
    """The ScrollableFrame that should scroll for a wheel event over widget, or None when a control
    inside it (tree, text box, list, combobox) or nothing scrollable is under the pointer."""
    node = widget
    while node is not None and node is not top:
        if isinstance(node, ScrollableFrame):
            return node
        if node.winfo_class() in WHEEL_OWN_CLASSES:
            return None
        node = node.master
    return None


def _install_wheel_router(top):
    """One wheel handler per toplevel (idempotent)."""
    if getattr(top, "_qwik_wheel_router", False):
        return
    top._qwik_wheel_router = True

    def route(event):
        try:
            widget = top.winfo_containing(event.x_root, event.y_root)
        except (tk.TclError, KeyError):
            widget = None
        if widget is None:
            return None
        frame = _wheel_target(widget, top)
        if frame is not None:
            frame.scroll_for_wheel(event)
        return None

    for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        top.bind(sequence, route, add="+")


def table(parent, columns, headings=None, widths=None, sortable=False, height=10, show="headings"):
    """Treeview with vertical and horizontal scrollbars, in its own frame.

    columns: column ids; headings: dict id -> text (defaults to the ids);
    widths: dict id -> pixel width. sortable=True makes the headers sort by
    that column (use only where the order carries no meaning of its own).
    Returns the Treeview; tree.container is the frame to grid/pack.
    """
    container = ttk.Frame(parent)
    tree = ttk.Treeview(container, columns=tuple(columns), show=show, height=height)
    headings = headings or {}
    widths = widths or {}
    for column in columns:
        tree.heading(column, text=headings.get(column, column))
        tree.column(column, width=widths.get(column, 140), anchor="w", stretch=True)
    if sortable:
        for column in columns:
            tree.heading(column, command=lambda c=column: sort_table(tree, c))
    y_scroll = ttk.Scrollbar(container, orient=tk.VERTICAL, command=tree.yview)
    x_scroll = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=tree.xview)
    tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
    tree.grid(row=0, column=0, sticky="nsew")
    y_scroll.grid(row=0, column=1, sticky="ns")
    x_scroll.grid(row=1, column=0, sticky="ew")
    container.rowconfigure(0, weight=1)
    container.columnconfigure(0, weight=1)
    tree.container = container
    tree.tag_configure("odd", background=ZEBRA)
    return tree


def restripe(tree):
    """Zebra-tag the rows of a table in display order; call after inserting or sorting rows."""
    for index, item in enumerate(tree.get_children("")):
        tags = [t for t in tree.item(item, "tags") if t != "odd"]
        if index % 2:
            tags.append("odd")
        tree.item(item, tags=tags)


def sort_table(tree, column, reverse=None):
    """Sort rows by one column; numbers sort as numbers, everything else as text."""
    items = list(tree.get_children(""))

    def key(item):
        value = tree.set(item, column)
        try:
            return (0, float(str(value).replace(",", "")), "")
        except ValueError:
            return (1, 0.0, str(value).casefold())

    if reverse is None:
        reverse = getattr(tree, "_sort_state", {}).get(column) == "asc"
    items.sort(key=key, reverse=reverse)
    for index, item in enumerate(items):
        tree.move(item, "", index)
    state = getattr(tree, "_sort_state", {})
    state.clear()
    state[column] = "desc" if reverse else "asc"
    tree._sort_state = state
    restripe(tree)

