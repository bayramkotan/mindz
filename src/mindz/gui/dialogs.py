"""Settings window."""
from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QDoubleSpinBox, QFontComboBox, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea,
                               QSpinBox, QTabWidget, QVBoxLayout, QWidget)

from ..core.i18n import LANGS, lang_name, ui
from . import theme
from .player import SPEEDS
from .theme import THEME_ORDER, Palette


class ThemeSwatch(QWidget):
    """A small preview of a theme: its background, a card, a gate and the heat colours."""

    def __init__(self, name: str, parent=None) -> None:
        super().__init__(parent)
        self.pal = Palette(name)
        self.setFixedSize(150, 62)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self.pal
        p.setPen(QPen(pal.line2, 1))
        p.setBrush(pal.bg)
        p.drawRoundedRect(QRectF(1, 1, 148, 60), 10, 10)
        p.setBrush(pal.surface2)
        p.drawRoundedRect(QRectF(10, 10, 60, 42), 8, 8)
        for k in range(4):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(pal.cat(k))
            p.drawRoundedRect(QRectF(16 + k * 13, 34, 10, 12), 3, 3)
        p.setBrush(pal.text)
        p.drawRoundedRect(QRectF(16, 18, 40, 6), 3, 3)
        for k, v in enumerate((-1, -0.5, 0, 0.5, 1)):
            p.setBrush(pal.heat(v))
            p.drawRoundedRect(QRectF(80 + k * 12, 18, 10, 26), 3, 3)
        p.end()


class SettingsDialog(QDialog):
    changed = Signal()

    def __init__(self, settings, lang: str, parent=None) -> None:
        super().__init__(parent)
        self.s = settings
        self.lang = lang
        self.setWindowTitle(ui(lang, "settings").rstrip("…").rstrip("."))
        self.setMinimumSize(640, 520)
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        lay.addWidget(tabs)

        # ------------------------------------------------ appearance
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(self._eyebrow(ui(lang, "theme").upper()))
        grid = QGridLayout()
        self.theme_btns = {}
        for i, name in enumerate(THEME_ORDER):
            box = QVBoxLayout()
            sw = ThemeSwatch(name)
            b = QPushButton(ui(lang, "theme_" + name))
            b.setCheckable(True)
            b.setChecked(self.s.get("theme") == name)
            b.clicked.connect(lambda _=False, n=name: self._set("theme", n))
            box.addWidget(sw)
            box.addWidget(b)
            w = QWidget()
            w.setLayout(box)
            grid.addWidget(w, i // 3, i % 3)
            self.theme_btns[name] = b
        form.addLayout(grid)
        fl = QFormLayout()
        self.ui_font = QFontComboBox()
        self.ui_font.setCurrentFont(QFont(self.s.get("ui_font") or theme.BUNDLED_UI))
        self.ui_font.currentFontChanged.connect(lambda f: self._set("ui_font", f.family()))
        self.mono_font = QFontComboBox()
        self.mono_font.setFontFilters(QFontComboBox.FontFilter.MonospacedFonts)
        self.mono_font.setCurrentFont(QFont(self.s.get("mono_font") or theme.BUNDLED_MONO))
        self.mono_font.currentFontChanged.connect(lambda f: self._set("mono_font", f.family()))
        self.ui_scale = QSpinBox()
        self.ui_scale.setRange(80, 150)
        self.ui_scale.setSuffix(" %")
        self.ui_scale.setValue(int(round(100 * float(self.s.get("ui_scale", 1.0)))))
        self.ui_scale.valueChanged.connect(lambda v: self._set("ui_scale", v / 100))
        self.dg_scale = QSpinBox()
        self.dg_scale.setRange(70, 160)
        self.dg_scale.setSuffix(" %")
        self.dg_scale.setValue(int(round(100 * float(self.s.get("diagram_scale", 1.0)))))
        self.dg_scale.valueChanged.connect(lambda v: self._set("diagram_scale", v / 100))
        fl.addRow(ui(lang, "ui_font"), self.ui_font)
        fl.addRow(ui(lang, "mono_font"), self.mono_font)
        fl.addRow(ui(lang, "ui_scale"), self.ui_scale)
        fl.addRow(ui(lang, "diagram_scale"), self.dg_scale)
        form.addLayout(fl)
        form.addStretch(1)
        tabs.addTab(page, ui(lang, "appearance"))

        # ------------------------------------------------ language
        page = QWidget()
        v = QVBoxLayout(page)
        self.langs = QListWidget()
        for code in LANGS:
            it = QListWidgetItem(f"{lang_name(code)}   ·   {code}")
            it.setData(Qt.ItemDataRole.UserRole, code)
            self.langs.addItem(it)
            if code == lang:
                self.langs.setCurrentItem(it)
        self.langs.itemClicked.connect(lambda it: self._set("lang", it.data(Qt.ItemDataRole.UserRole)))
        v.addWidget(self.langs)
        tabs.addTab(page, ui(lang, "language"))

        # ------------------------------------------------ playback
        page = QWidget()
        fl2 = QFormLayout(page)
        self.speed = QComboBox()
        for i, sp in enumerate(SPEEDS):
            self.speed.addItem(f"{sp:g}×", i)
        self.speed.setCurrentIndex(int(self.s.get("speed_i", 3)))
        self.speed.currentIndexChanged.connect(lambda i: self._set("speed_i", i))
        fl2.addRow(ui(lang, "default_speed"), self.speed)
        tabs.addTab(page, ui(lang, "playback"))

        row = QHBoxLayout()
        reset = QPushButton(ui(lang, "reset_defaults"))
        reset.clicked.connect(self._reset)
        close = QPushButton(ui(lang, "close"))
        close.clicked.connect(self.accept)
        row.addWidget(reset)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def _eyebrow(self, text):
        lab = QLabel(text)
        lab.setObjectName("eyebrow")
        return lab

    def _set(self, key, value) -> None:
        self.s[key] = value
        if key == "theme":
            for n, b in self.theme_btns.items():
                b.setChecked(n == value)
        self.s.save()
        self.changed.emit()

    def _reset(self) -> None:
        for k, v in (("theme", "mint"), ("ui_font", None), ("mono_font", None), ("ui_scale", 1.0),
                     ("diagram_scale", 1.0), ("speed_i", 3)):
            self.s[k] = v
        self.s.save()
        self.changed.emit()
        self.accept()
