"""Settings window: general, appearance, fonts, playback, export, updates and shortcuts."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QFont, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFontComboBox, QFormLayout, QGridLayout, QHBoxLayout,
                               QLabel, QListWidget, QListWidgetItem, QPushButton, QSpinBox, QTabWidget,
                               QTableWidget, QTableWidgetItem, QHeaderView, QVBoxLayout, QWidget)

from .. import __version__
from ..core.i18n import LANGS, lang_name, ui
from . import theme
from .player import SPEEDS
from .theme import THEME_ORDER, Palette

SHORTCUTS = [("Space", "play_pause"), ("← / →", "step_back_fwd"), ("Home / End", "start_end"), ("+ / −", "speed"),
             ("L", "loop"), ("1 … 9", "sc_topic"), ("Ctrl+PgUp / PgDown", "sc_prev_next"), ("Ctrl+D", "data_edit"),
             ("Ctrl+T", "data_table"), ("Ctrl+I", "data_import"), ("Ctrl+O", "open_session"),
             ("Ctrl+S", "save_session"), ("Ctrl+P", "export_pdf"), ("Ctrl+Shift+E", "export_png"),
             ("Ctrl+R", "reset_params"), ("Ctrl+B / Ctrl+E", "sc_panels"), ("Ctrl+L", "lesson"),
             ("F1 / F2 / F3", "sc_levels"), ("F11", "fullscreen"), ("Ctrl+,", "settings"), ("Ctrl+Q", "quit")]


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
    action = Signal(str)          # "check_updates" | "install_update"

    def __init__(self, settings, lang: str, parent=None, latest: str | None = None) -> None:
        super().__init__(parent)
        self.s = settings
        self.lang = lang
        L = lang
        self.setWindowTitle(ui(L, "settings").rstrip("…").rstrip("."))
        self.setMinimumSize(760, 600)
        lay = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.setObjectName("settingsTabs")
        lay.addWidget(tabs)

        # ------------------------------------------------ general
        page = QWidget()
        v = QVBoxLayout(page)
        v.addWidget(self._eyebrow(ui(L, "language").upper()))
        self.langs = QListWidget()
        self.langs.setMaximumHeight(250)
        for code in LANGS:
            it = QListWidgetItem(f"{lang_name(code)}   ·   {code}")
            it.setData(Qt.ItemDataRole.UserRole, code)
            self.langs.addItem(it)
            if code == lang:
                self.langs.setCurrentItem(it)
        self.langs.itemClicked.connect(lambda it: self._set("lang", it.data(Qt.ItemDataRole.UserRole)))
        v.addWidget(self.langs)
        v.addSpacing(8)
        v.addWidget(self._eyebrow(ui(L, "set_start").upper()))
        v.addWidget(self._check("reopen_topic", ui(L, "set_reopen"), True))
        v.addWidget(self._check("live_params", ui(L, "set_live"), True))
        lv = QComboBox()
        for k in ("simple", "detail", "math"):
            lv.addItem(ui(L, "level_" + k), k)
        lv.setCurrentIndex(max(0, lv.findData(self.s.get("level", "simple"))))
        lv.currentIndexChanged.connect(lambda i: self._set("level", lv.itemData(i)))
        f = QFormLayout()
        f.addRow(ui(L, "set_level"), lv)
        v.addLayout(f)
        v.addStretch(1)
        tabs.addTab(page, ui(L, "set_general"))

        # ------------------------------------------------ appearance
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(self._eyebrow(ui(L, "theme").upper()))
        grid = QGridLayout()
        self.theme_btns = {}
        for i, name in enumerate(THEME_ORDER):
            box = QVBoxLayout()
            sw = ThemeSwatch(name)
            b = QPushButton(ui(L, "theme_" + name))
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
        self.ui_scale = self._pct("ui_scale", 80, 150)
        self.dg_scale = self._pct("diagram_scale", 70, 160)
        fl.addRow(ui(L, "ui_scale"), self.ui_scale)
        fl.addRow(ui(L, "diagram_scale"), self.dg_scale)
        form.addLayout(fl)
        form.addStretch(1)
        tabs.addTab(page, ui(L, "appearance"))

        # ------------------------------------------------ fonts
        page = QWidget()
        fv = QVBoxLayout(page)
        fl = QFormLayout()
        self.ui_font = QFontComboBox()
        self.ui_font.setCurrentFont(QFont(self.s.get("ui_font") or theme.BUNDLED_UI))
        self.ui_font.currentFontChanged.connect(lambda f: (self._set("ui_font", f.family()), self._preview()))
        self.mono_font = QFontComboBox()
        self.mono_font.setFontFilters(QFontComboBox.FontFilter.MonospacedFonts)
        self.mono_font.setCurrentFont(QFont(self.s.get("mono_font") or theme.BUNDLED_MONO))
        self.mono_font.currentFontChanged.connect(lambda f: (self._set("mono_font", f.family()), self._preview()))
        fl.addRow(ui(L, "ui_font"), self.ui_font)
        fl.addRow(ui(L, "mono_font"), self.mono_font)
        fv.addLayout(fl)
        reset_f = QPushButton(ui(L, "set_bundled_fonts"))
        reset_f.clicked.connect(self._bundled_fonts)
        fv.addWidget(reset_f, 0, Qt.AlignmentFlag.AlignLeft)
        fv.addSpacing(10)
        fv.addWidget(self._eyebrow(ui(L, "set_preview").upper()))
        self.pv_text = QLabel(ui(L, "set_preview_text"))
        self.pv_text.setWordWrap(True)
        self.pv_mono = QLabel("ŷ = w·x + b   L = (1/n)·Σ (ŷ − y)²   softmax(Q·Kᵀ / √d) · V   0123456789")
        self.pv_mono.setWordWrap(True)
        fv.addWidget(self.pv_text)
        fv.addWidget(self.pv_mono)
        fv.addStretch(1)
        tabs.addTab(page, ui(L, "set_fonts"))
        self._preview()

        # ------------------------------------------------ playback
        page = QWidget()
        pv = QVBoxLayout(page)
        fl2 = QFormLayout()
        self.speed = QComboBox()
        for i, sp in enumerate(SPEEDS):
            self.speed.addItem(f"{sp:g}×", i)
        self.speed.setCurrentIndex(int(self.s.get("speed_i", 3)))
        self.speed.currentIndexChanged.connect(lambda i: self._set("speed_i", i))
        fl2.addRow(ui(L, "default_speed"), self.speed)
        pv.addLayout(fl2)
        pv.addWidget(self._check("loop", ui(L, "loop"), False))
        pv.addWidget(self._check("autoplay", ui(L, "autoplay"), False))
        pv.addStretch(1)
        tabs.addTab(page, ui(L, "playback"))

        # ------------------------------------------------ export
        page = QWidget()
        xv = QVBoxLayout(page)
        fl3 = QFormLayout()
        sc = QComboBox()
        for k in (1, 2, 3, 4):
            sc.addItem(f"{1200 * k} × {680 * k}", k)
        sc.setCurrentIndex(max(0, sc.findData(int(self.s.get("export_scale", 2)))))
        sc.currentIndexChanged.connect(lambda i: self._set("export_scale", sc.itemData(i)))
        fl3.addRow(ui(L, "set_png_size"), sc)
        gw = QComboBox()
        for k in (640, 960, 1280, 1920):
            gw.addItem(f"{k} px", k)
        gw.setCurrentIndex(max(0, gw.findData(int(self.s.get("gif_width", 960)))))
        gw.currentIndexChanged.connect(lambda i: self._set("gif_width", gw.itemData(i)))
        fl3.addRow(ui(L, "set_anim_width"), gw)
        fps = QSpinBox()
        fps.setRange(1, 30)
        fps.setSuffix(" fps")
        fps.setValue(int(self.s.get("gif_fps", 4)))
        fps.valueChanged.connect(lambda x: self._set("gif_fps", x))
        fl3.addRow(ui(L, "set_anim_fps"), fps)
        xv.addLayout(fl3)
        xv.addSpacing(6)
        xv.addWidget(self._eyebrow("PDF"))
        xv.addWidget(self._check("pdf_all_frames", ui(L, "set_pdf_all"), False))
        xv.addWidget(self._check("pdf_explain", ui(L, "set_pdf_explain"), True))
        xv.addWidget(self._check("pdf_light", ui(L, "set_pdf_light"), True))
        xv.addStretch(1)
        tabs.addTab(page, ui(L, "export"))

        # ------------------------------------------------ updates
        page = QWidget()
        uv = QVBoxLayout(page)
        cur = QLabel(ui(L, "set_version", v=__version__) +
                     (("   ·   " + ui(L, "set_latest", v=latest)) if latest else ""))
        cur.setObjectName("lessonTitle")
        uv.addWidget(cur)
        uv.addWidget(self._check("auto_update", ui(L, "set_auto_update"), True))
        row = QHBoxLayout()
        b1 = QPushButton(ui(L, "check_updates"))
        b1.clicked.connect(lambda: self.action.emit("check_updates"))
        b2 = QPushButton(ui(L, "upd_install"))
        b2.setObjectName("primary")
        b2.clicked.connect(lambda: self.action.emit("install_update"))
        row.addWidget(b1)
        row.addWidget(b2)
        row.addStretch(1)
        uv.addLayout(row)
        note = QLabel(ui(L, "set_update_note"))
        note.setWordWrap(True)
        note.setObjectName("muted")
        uv.addWidget(note)
        uv.addStretch(1)
        tabs.addTab(page, ui(L, "set_updates"))

        # ------------------------------------------------ shortcuts
        page = QWidget()
        sv = QVBoxLayout(page)
        tab = QTableWidget(len(SHORTCUTS), 2)
        tab.setHorizontalHeaderLabels([ui(L, "set_key"), ui(L, "set_action")])
        tab.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        tab.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        tab.verticalHeader().setVisible(False)
        tab.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        for r, (k, a) in enumerate(SHORTCUTS):
            tab.setItem(r, 0, QTableWidgetItem(k))
            tab.setItem(r, 1, QTableWidgetItem(ui(L, a).rstrip("…")))
        sv.addWidget(tab)
        tabs.addTab(page, ui(L, "shortcuts"))

        row = QHBoxLayout()
        reset = QPushButton(ui(L, "reset_defaults"))
        reset.clicked.connect(self._reset)
        close = QPushButton(ui(L, "close"))
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        row.addWidget(reset)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)

    def _eyebrow(self, text):
        lab = QLabel(text)
        lab.setObjectName("eyebrow")
        return lab

    def _check(self, key: str, text: str, default: bool) -> QCheckBox:
        c = QCheckBox(text)
        c.setChecked(bool(self.s.get(key, default)))
        c.toggled.connect(lambda on, k=key: self._set(k, bool(on)))
        return c

    def _pct(self, key: str, lo: int, hi: int) -> QSpinBox:
        b = QSpinBox()
        b.setRange(lo, hi)
        b.setSingleStep(5)
        b.setSuffix(" %")
        b.setValue(int(round(100 * float(self.s.get(key, 1.0)))))
        b.valueChanged.connect(lambda x, k=key: self._set(k, x / 100))
        return b

    def _preview(self) -> None:
        if not hasattr(self, "pv_text"):
            return
        f = QFont(self.s.get("ui_font") or theme.BUNDLED_UI)
        f.setPointSizeF(13)
        self.pv_text.setFont(f)
        m = QFont(self.s.get("mono_font") or theme.BUNDLED_MONO)
        m.setPointSizeF(12)
        self.pv_mono.setFont(m)

    def _bundled_fonts(self) -> None:
        self.s["ui_font"] = None
        self.s["mono_font"] = None
        self.ui_font.blockSignals(True)
        self.mono_font.blockSignals(True)
        self.ui_font.setCurrentFont(QFont(theme.BUNDLED_UI))
        self.mono_font.setCurrentFont(QFont(theme.BUNDLED_MONO))
        self.ui_font.blockSignals(False)
        self.mono_font.blockSignals(False)
        self.s.save()
        self._preview()
        self.changed.emit()

    def _set(self, key, value) -> None:
        self.s[key] = value
        if key == "theme":
            for n, b in self.theme_btns.items():
                b.setChecked(n == value)
        self.s.save()
        self.changed.emit()

    def _reset(self) -> None:
        from ..settings import DEFAULTS
        keep = {"lang", "topic", "params", "data", "recent", "last_dir", "geometry", "last_update_check"}
        for k, v in DEFAULTS.items():
            if k not in keep:
                self.s[k] = v if not isinstance(v, (dict, list)) else type(v)()
        self.s.save()
        self.changed.emit()
        self.accept()
