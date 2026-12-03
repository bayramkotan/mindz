"""Colour themes, fonts and the application style sheet."""
from __future__ import annotations

from importlib import resources

from PySide6.QtGui import QColor, QFont, QFontDatabase

THEMES = {
    # ink-blue graphite with a mint signal colour: the mindz look
    "mint": {
        "bg": "#0C1014", "surface": "#11161B", "surface2": "#161D23", "raised": "#1D252C",
        "line": "#25303A", "line2": "#33404C", "text": "#E8EEF0", "muted": "#8C99A3", "faint": "#56636D",
        "accent": "#5BE0B3", "accent_text": "#06140F",
        "pos": "#F2A65A", "neg": "#4FB3E8", "zero": "#1A2229",
        "wire": "#33404C", "wire_on": "#5BE0B3",
        "f": "#EF6F6C", "i": "#8FD694", "g": "#B49BFF", "o": "#F2C65A",
        "r": "#6EA8F7", "z": "#EE8FC6", "h": "#4FB3E8", "c": "#4FB3E8",
        "good": "#8FD694", "bad": "#EF6F6C",
        "pixel_on": "#E8EEF0", "pixel_off": "#141A20",
    },
    # deep graphite with warm paper-white text; amber = positive, teal = negative
    "night": {
        "bg": "#0E1014", "surface": "#14171C", "surface2": "#1A1E25", "raised": "#21262E",
        "line": "#2A3039", "line2": "#363D48", "text": "#ECE7DE", "muted": "#8A919C", "faint": "#5A616C",
        "accent": "#E9B353", "accent_text": "#14110B",
        "pos": "#F0A24A", "neg": "#3FB8C6", "zero": "#232830",
        "wire": "#39404B", "wire_on": "#E9B353",
        "f": "#EC6B6B", "i": "#8DCB7C", "g": "#B79AF2", "o": "#EAC45A",
        "r": "#6EA8F7", "z": "#E98BC2", "h": "#5FB4F2", "c": "#5FB4F2",
        "good": "#8DCB7C", "bad": "#EC6B6B",
        "pixel_on": "#ECE7DE", "pixel_off": "#181B21",
    },
    # warm paper, ink text; same semantic hues, darker for contrast
    "paper": {
        "bg": "#F3EFE6", "surface": "#FAF8F3", "surface2": "#EEE9DE", "raised": "#FFFFFF",
        "line": "#DED7C8", "line2": "#CFC6B4", "text": "#1C1F24", "muted": "#6B6F76", "faint": "#A39C8E",
        "accent": "#B8661B", "accent_text": "#FFFFFF",
        "pos": "#D27A1F", "neg": "#16889A", "zero": "#E6E0D3",
        "wire": "#CFC6B4", "wire_on": "#B8661B",
        "f": "#C84646", "i": "#4E9A3E", "g": "#7A5BC4", "o": "#B8921C",
        "r": "#2F6FC8", "z": "#B54D8A", "h": "#2A7FBF", "c": "#2A7FBF",
        "good": "#4E9A3E", "bad": "#C84646",
        "pixel_on": "#1C1F24", "pixel_off": "#ECE6D9",
    },
    # violet-blue evening
    "dusk": {
        "bg": "#121222", "surface": "#181830", "surface2": "#1F1F3B", "raised": "#272748",
        "line": "#2F2F52", "line2": "#3C3C66", "text": "#EAE6F5", "muted": "#9A96B8", "faint": "#66638A",
        "accent": "#F2A65A", "accent_text": "#1A1208",
        "pos": "#F2A65A", "neg": "#62C6E6", "zero": "#25254A",
        "wire": "#3A3A60", "wire_on": "#F2A65A",
        "f": "#F27A8A", "i": "#8FD694", "g": "#B9A2FF", "o": "#F2D06B",
        "r": "#7FB2FF", "z": "#F29BD4", "h": "#6FC3FF", "c": "#6FC3FF",
        "good": "#8FD694", "bad": "#F27A8A",
        "pixel_on": "#EAE6F5", "pixel_off": "#1C1C36",
    },
    # cool nordic greys and frost blue
    "fjord": {
        "bg": "#232831", "surface": "#2A303B", "surface2": "#313845", "raised": "#3A4250",
        "line": "#3F4756", "line2": "#4C5566", "text": "#ECEFF4", "muted": "#A3ACBC", "faint": "#6E7889",
        "accent": "#88C0D0", "accent_text": "#14181F",
        "pos": "#EBCB8B", "neg": "#81A1C1", "zero": "#323946",
        "wire": "#4C5566", "wire_on": "#88C0D0",
        "f": "#D08770", "i": "#A3BE8C", "g": "#B48EAD", "o": "#EBCB8B",
        "r": "#81A1C1", "z": "#C79BC0", "h": "#8FBCBB", "c": "#8FBCBB",
        "good": "#A3BE8C", "bad": "#BF616A",
        "pixel_on": "#ECEFF4", "pixel_off": "#2C323D",
    },
    # true black for OLED screens and dark rooms
    "oled": {
        "bg": "#000000", "surface": "#0A0A0A", "surface2": "#121212", "raised": "#1A1A1A",
        "line": "#222222", "line2": "#2E2E2E", "text": "#F2F2F2", "muted": "#8C8C8C", "faint": "#555555",
        "accent": "#FFB547", "accent_text": "#000000",
        "pos": "#FFB547", "neg": "#31C8D8", "zero": "#161616",
        "wire": "#2E2E2E", "wire_on": "#FFB547",
        "f": "#FF6B6B", "i": "#7CDB84", "g": "#B892FF", "o": "#FFD25C",
        "r": "#5EA8FF", "z": "#FF8AD0", "h": "#4FB8FF", "c": "#4FB8FF",
        "good": "#7CDB84", "bad": "#FF6B6B",
        "pixel_on": "#F2F2F2", "pixel_off": "#101010",
    },
    # old paper, brown ink
    "sepia": {
        "bg": "#F1E7D3", "surface": "#F7EFDF", "surface2": "#EADCC2", "raised": "#FBF6EA",
        "line": "#D8C7A6", "line2": "#C9B48D", "text": "#3B2E1E", "muted": "#7A6A52", "faint": "#A8977A",
        "accent": "#A0522D", "accent_text": "#FFF8EE",
        "pos": "#B8621B", "neg": "#2E7D7A", "zero": "#E6D8BC",
        "wire": "#C9B48D", "wire_on": "#A0522D",
        "f": "#B5443B", "i": "#5A8A3A", "g": "#7A5A9E", "o": "#B08A1E",
        "r": "#3A6EA5", "z": "#A44D7C", "h": "#2F6F9F", "c": "#2F6F9F",
        "good": "#5A8A3A", "bad": "#B5443B",
        "pixel_on": "#3B2E1E", "pixel_off": "#E8DAC0",
    },
    # deep green with moss and sun
    "forest": {
        "bg": "#0F1712", "surface": "#142019", "surface2": "#1A2920", "raised": "#213428",
        "line": "#284033", "line2": "#335040", "text": "#E6EFE3", "muted": "#93A896", "faint": "#5E7563",
        "accent": "#E8C25A", "accent_text": "#151105",
        "pos": "#E8C25A", "neg": "#5CC8B0", "zero": "#1C2C22",
        "wire": "#335040", "wire_on": "#E8C25A",
        "f": "#E5786A", "i": "#9AD27A", "g": "#B49AE8", "o": "#E8C25A",
        "r": "#6DB2E8", "z": "#E59AC8", "h": "#62C2D6", "c": "#62C2D6",
        "good": "#9AD27A", "bad": "#E5786A",
        "pixel_on": "#E6EFE3", "pixel_off": "#16241B",
    },
    # maximum legibility: black, white and pure signal colours
    "contrast": {
        "bg": "#000000", "surface": "#000000", "surface2": "#0D0D0D", "raised": "#161616",
        "line": "#7A7A7A", "line2": "#BDBDBD", "text": "#FFFFFF", "muted": "#E0E0E0", "faint": "#BDBDBD",
        "accent": "#FFE600", "accent_text": "#000000",
        "pos": "#FFE600", "neg": "#00E5FF", "zero": "#1A1A1A",
        "wire": "#9E9E9E", "wire_on": "#FFE600",
        "f": "#FF5252", "i": "#69F0AE", "g": "#E040FB", "o": "#FFE600",
        "r": "#40C4FF", "z": "#FF80AB", "h": "#00E5FF", "c": "#00E5FF",
        "good": "#69F0AE", "bad": "#FF5252",
        "pixel_on": "#FFFFFF", "pixel_off": "#1A1A1A",
    },
}
THEME_ORDER = ["mint", "night", "paper", "dusk", "fjord", "oled", "sepia", "forest", "contrast"]

UI_FONT = "Inter"
DISPLAY_FONT = "Inter Display"
MONO_FONT = "JetBrains Mono"
UI_SCALE = 1.0          # interface text size, set from Settings
DIAGRAM_SCALE = 1.0     # diagram text size, set from Settings
BUNDLED_UI = "Inter"
BUNDLED_MONO = "JetBrains Mono"


def set_fonts(ui: str | None = None, mono: str | None = None, ui_scale: float | None = None,
              diagram_scale: float | None = None) -> None:
    """Apply the font choices from Settings; display titles follow the UI font unless it is Inter."""
    global UI_FONT, DISPLAY_FONT, MONO_FONT, UI_SCALE, DIAGRAM_SCALE
    if ui:
        UI_FONT = ui
        DISPLAY_FONT = "Inter Display" if ui == BUNDLED_UI else ui
    if mono:
        MONO_FONT = mono
    if ui_scale:
        UI_SCALE = float(ui_scale)
    if diagram_scale:
        DIAGRAM_SCALE = float(diagram_scale)


def load_fonts() -> None:
    folder = resources.files("mindz.assets").joinpath("fonts")
    for entry in folder.iterdir():
        if entry.name.endswith(".ttf"):
            QFontDatabase.addApplicationFontFromData(entry.read_bytes())


def font(size: float, weight: QFont.Weight = QFont.Weight.Normal, family: str = UI_FONT) -> QFont:
    f = QFont(family)
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


def mono(size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    return font(size, weight, MONO_FONT)


class Palette:
    """Attribute access to a theme's colours as QColor."""

    def __init__(self, name: str = "mint") -> None:
        self.name = name if name in THEMES else "mint"
        self.hex = THEMES[self.name]
        for k, v in self.hex.items():
            setattr(self, k, QColor(v))

    def role(self, key: str) -> QColor:
        return QColor(self.hex.get(key, self.hex["accent"]))

    def cat(self, k: int) -> QColor:
        """k-th categorical colour (clusters, classes, attention heads)."""
        keys = ("h", "pos", "i", "f", "g", "z", "o", "r")
        return QColor(self.hex[keys[int(k) % len(keys)]])

    def heat(self, v: float, scale: float = 1.0) -> QColor:
        """Diverging colour: teal (negative) — surface (0) — amber (positive)."""
        if v != v:  # NaN = not computed yet
            return QColor(self.hex["surface2"])
        a = max(-1.0, min(1.0, v / scale if scale else 0.0))
        base = QColor(self.hex["zero"])
        tgt = QColor(self.hex["pos"] if a >= 0 else self.hex["neg"])
        k = abs(a) ** 0.8
        return QColor(
            int(base.red() + (tgt.red() - base.red()) * k),
            int(base.green() + (tgt.green() - base.green()) * k),
            int(base.blue() + (tgt.blue() - base.blue()) * k),
        )

    def unit(self, v: float, color: QColor) -> QColor:
        """0…1 value as a mix from surface to the given colour (for gates)."""
        if v != v:
            return QColor(self.hex["surface2"])
        base = QColor(self.hex["zero"])
        k = max(0.0, min(1.0, v))
        return QColor(
            int(base.red() + (color.red() - base.red()) * k),
            int(base.green() + (color.green() - base.green()) * k),
            int(base.blue() + (color.blue() - base.blue()) * k),
        )


_ARROWS: dict[str, str] = {}


def _arrow(color: str) -> str:
    """A small chevron for combo boxes, drawn once per colour into a temp file (style sheets need a file)."""
    if color in _ARROWS:
        return _ARROWS[color]
    import tempfile
    from pathlib import Path

    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QImage, QPainter, QPen
    img = QImage(20, 20, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    pa = QPainter(img)
    pa.setRenderHint(QPainter.RenderHint.Antialiasing)
    pa.setPen(QPen(QColor(color), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
    pa.drawPolyline([QPointF(5, 8), QPointF(10, 13), QPointF(15, 8)])
    pa.end()
    path = Path(tempfile.gettempdir()) / f"mindz-arrow-{color.lstrip('#')}.png"
    try:
        img.save(str(path))
    except Exception:  # noqa: BLE001 - no arrow is better than no window
        return ""
    _ARROWS[color] = path.as_posix()
    return _ARROWS[color]


def stylesheet(p: Palette) -> str:
    h = p.hex
    k = UI_SCALE

    def pt(x: float) -> str:
        return f"{x * k:.1f}pt"
    return f"""
* {{ font-family: "{UI_FONT}"; }}
QMainWindow, QWidget#root {{ background: {h['bg']}; color: {h['text']}; }}
QWidget {{ color: {h['text']}; font-size: {pt(10)}; }}
QToolTip {{ background: {h['raised']}; color: {h['text']}; border: 1px solid {h['line2']}; padding: 6px 8px; border-radius: 6px; }}

QMenuBar {{ background: {h['bg']}; color: {h['muted']}; padding: 2px 8px; border-bottom: 1px solid {h['line']}; }}
QMenuBar::item {{ padding: 6px 10px; border-radius: 6px; background: transparent; }}
QMenuBar::item:selected {{ background: {h['surface2']}; color: {h['text']}; }}
QMenu {{ background: {h['raised']}; border: 1px solid {h['line2']}; padding: 6px; border-radius: 10px; }}
QMenu::item {{ padding: 7px 28px 7px 14px; border-radius: 6px; color: {h['text']}; }}
QMenu::item:selected {{ background: {h['surface2']}; }}
QMenu::item:disabled {{ color: {h['faint']}; }}
QMenu::separator {{ height: 1px; background: {h['line']}; margin: 5px 8px; }}
QMenu::indicator {{ width: 14px; height: 14px; left: 6px; }}

QFrame#sidebar, QFrame#explain {{ background: {h['surface']}; border: none; }}
QFrame#sidebar {{ border-right: 1px solid {h['line']}; }}
QFrame#explain {{ border-left: 1px solid {h['line']}; }}
QFrame#card {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 12px; }}
QFrame#stage {{ background: {h['bg']}; }}
QFrame#transport {{ background: {h['surface']}; border-top: 1px solid {h['line']}; }}

QLabel#eyebrow {{ color: {h['faint']}; font-size: {pt(8)}; font-weight: 600; letter-spacing: 1.6px; }}
QLabel#muted {{ color: {h['muted']}; }}
QLabel#phaseTitle {{ font-family: "{DISPLAY_FONT}"; font-size: {pt(17)}; font-weight: 600; color: {h['text']}; }}
QLabel#counter {{ font-family: "{MONO_FONT}"; color: {h['muted']}; font-size: {pt(9)}; }}
QLabel#chip {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 9px; padding: 2px 9px; color: {h['muted']}; font-family: "{MONO_FONT}"; font-size: {pt(9)}; }}
QLabel#formula {{ font-family: "{MONO_FONT}"; font-size: {pt(9.5)}; color: {h['text']}; background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 9px 11px; }}

QPushButton {{ background: {h['surface2']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 6px 12px; color: {h['text']}; }}
QPushButton:hover {{ border-color: {h['line2']}; background: {h['raised']}; }}
QPushButton:pressed {{ background: {h['surface']}; }}
QPushButton:checked {{ background: {h['accent']}; color: {h['accent_text']}; border-color: {h['accent']}; }}
QPushButton#seg {{ border-radius: 0; padding: 5px 10px; font-size: {pt(9)}; }}
QPushButton#segL {{ border-top-left-radius: 7px; border-bottom-left-radius: 7px; border-top-right-radius: 0; border-bottom-right-radius: 0; padding: 5px 10px; font-size: {pt(9)}; }}
QPushButton#segR {{ border-top-right-radius: 7px; border-bottom-right-radius: 7px; border-top-left-radius: 0; border-bottom-left-radius: 0; padding: 5px 10px; font-size: {pt(9)}; }}
QPushButton#icon {{ background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 6px; }}
QPushButton#icon:hover {{ background: {h['surface2']}; border-color: {h['line']}; }}
QPushButton#icon:checked {{ background: {h['surface2']}; border-color: {h['accent']}; }}
QPushButton#play {{ background: {h['accent']}; border: none; border-radius: 22px; }}
QPushButton#play:hover {{ background: {h['o']}; }}
QPushButton#speedBtn {{ font-family: "{MONO_FONT}"; font-size: {pt(13)}; padding: 0; }}
QPushButton#link {{ background: transparent; border: none; color: {h['accent']}; padding: 2px 0; text-align: left; }}
QPushButton#link:hover {{ text-decoration: underline; }}

QSpinBox, QComboBox {{ background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 7px; padding: 4px 8px; min-height: 20px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: url({_arrow(h['muted'])}); width: 10px; height: 10px; margin-right: 8px; }}
QComboBox QAbstractItemView {{ background: {h['raised']}; border: 1px solid {h['line2']}; selection-background-color: {h['surface2']}; outline: none; padding: 4px; }}
QSpinBox::up-button, QSpinBox::down-button {{ width: 0; border: none; }}

QListWidget {{ background: transparent; border: none; outline: none; }}
QListWidget::item {{ padding: 6px 8px; border-radius: 7px; color: {h['muted']}; }}
QListWidget::item:hover {{ background: {h['surface2']}; color: {h['text']}; }}
QListWidget::item:selected {{ background: {h['surface2']}; color: {h['accent']}; }}

QTextBrowser {{ background: transparent; border: none; color: {h['text']}; font-size: {pt(10.5)}; selection-background-color: {h['accent']}; }}

QSlider::groove:horizontal {{ height: 4px; background: {h['line']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {h['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; background: {h['text']}; border: 2px solid {h['accent']}; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {h['line2']}; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QSplitter::handle {{ background: {h['line']}; }}
"""
