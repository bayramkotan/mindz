"""Editors for your own data: a points table, a 10×10 pixel canvas and a text box."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ..core import userdata
from ..core.i18n import ui


def _btn(text: str, fn, name: str = "") -> QPushButton:
    b = QPushButton(text)
    if name:
        b.setObjectName(name)
    b.setCursor(Qt.CursorShape.PointingHandCursor)
    b.clicked.connect(fn)
    return b


class PointTableDialog(QDialog):
    """Your points as a table: type numbers, add and delete rows, load or save a CSV file."""

    def __init__(self, topic: str, data, lang: str, parent=None, last_dir: str = "") -> None:
        super().__init__(parent)
        self.topic, self.lang, self.last_dir = topic, lang, last_dir
        self.kind = userdata.KIND[topic]
        self.result_data = None
        self.setWindowTitle(f"{ui(lang, 'data_table')} · {ui(lang, topic)}")
        self.resize(520, 600)
        lay = QVBoxLayout(self)
        x0, x1, y0, y1 = userdata.BOUNDS[topic]
        info = QLabel(ui(lang, "data_table_hint", x0=f"{x0:g}", x1=f"{x1:g}", y0=f"{y0:g}", y1=f"{y1:g}",
                         n=userdata.MIN_POINTS[topic]))
        info.setWordWrap(True)
        info.setObjectName("muted")
        lay.addWidget(info)
        cols = ["x", "y"] + ([ui(lang, "data_class")] if self.kind == "cls" else [])
        self.table = QTableWidget(0, len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setDefaultSectionSize(28)
        lay.addWidget(self.table, 1)
        self.count = QLabel()
        self.count.setObjectName("muted")
        for row in data or []:
            self._add_row(row, update=False)
        tools = QHBoxLayout()
        tools.addWidget(_btn("+ " + ui(lang, "data_add_row"), lambda: self._add_row([0.0, 0.0, 0])))
        tools.addWidget(_btn("− " + ui(lang, "data_del_rows"), self._del_rows))
        tools.addStretch(1)
        tools.addWidget(_btn(ui(lang, "data_import") + "…", self._load))
        tools.addWidget(_btn(ui(lang, "data_export") + "…", self._save))
        lay.addLayout(tools)
        lay.addWidget(self.count)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(ui(lang, "data_use"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(ui(lang, "cancel"))
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.table.itemChanged.connect(lambda *_: self._update_count())
        self._update_count()

    def _add_row(self, row, update: bool = True) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        for c in range(2):
            self.table.setItem(r, c, QTableWidgetItem(f"{float(row[c]):g}"))
        if self.kind == "cls":
            box = QComboBox()
            box.addItems(["0", "1"])
            box.setCurrentIndex(1 if len(row) > 2 and int(row[2]) else 0)
            self.table.setCellWidget(r, 2, box)
        if update:
            self._update_count()

    def _del_rows(self) -> None:
        for r in sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(r)
        self._update_count()

    def rows(self) -> list:
        out = []
        for r in range(self.table.rowCount()):
            try:
                x = float(self.table.item(r, 0).text().replace(",", "."))
                y = float(self.table.item(r, 1).text().replace(",", "."))
            except (AttributeError, ValueError):
                continue
            row = [x, y]
            if self.kind == "cls":
                row.append(self.table.cellWidget(r, 2).currentIndex())
            out.append(row)
        return out

    def _update_count(self) -> None:
        self.count.setText(ui(self.lang, "data_count", n=len(self.rows())))

    def _load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, ui(self.lang, "data_import"), self.last_dir,
                                              "CSV / JSON (*.csv *.tsv *.txt *.json *.mindz);;* (*)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8") as fh:
                data = userdata.parse_points(fh.read(), self.topic)
        except (OSError, ValueError, userdata.DataError) as e:
            QMessageBox.warning(self, ui(self.lang, "data_import"), _err(self.lang, e))
            return
        self.table.setRowCount(0)
        for row in data:
            self._add_row(row, update=False)
        self._update_count()

    def _save(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, ui(self.lang, "data_export"),
                                              f"{self.last_dir}/mindz-{self.topic}.csv".lstrip("/"), "CSV (*.csv)")
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(userdata.points_csv(self.topic, self.rows()))

    def _ok(self) -> None:
        try:
            self.result_data = userdata.validate(self.topic, self.rows())
        except userdata.DataError as e:
            QMessageBox.warning(self, ui(self.lang, "data_table"), _err(self.lang, e))
            return
        self.accept()


class PixelGrid(QWidget):
    """10×10 picture: left button draws, right button erases, the wheel sets the grey."""

    changed = Signal()

    def __init__(self, img, pal, parent=None) -> None:
        super().__init__(parent)
        self.img = [list(r) for r in img]
        self.pal = pal
        self.ink = 1.0
        self.setMinimumSize(360, 360)

    def _cell(self, pos):
        s = min(self.width(), self.height()) / userdata.IMG
        c, r = int(pos.x() // s), int(pos.y() // s)
        if 0 <= r < userdata.IMG and 0 <= c < userdata.IMG:
            return r, c
        return None

    def _paint_at(self, e) -> None:
        rc = self._cell(e.position())
        if rc is None:
            return
        v = 0.0 if e.buttons() & Qt.MouseButton.RightButton else self.ink
        if self.img[rc[0]][rc[1]] != v:
            self.img[rc[0]][rc[1]] = v
            self.changed.emit()
            self.update()

    def mousePressEvent(self, e) -> None:
        self._paint_at(e)

    def mouseMoveEvent(self, e) -> None:
        if e.buttons():
            self._paint_at(e)

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        s = min(self.width(), self.height()) / userdata.IMG
        for r in range(userdata.IMG):
            for c in range(userdata.IMG):
                v = float(self.img[r][c])
                col = QColor(self.pal.surface2)
                ink = QColor(self.pal.accent)
                col = QColor(int(col.red() + (ink.red() - col.red()) * v), int(col.green() + (ink.green() - col.green()) * v),
                             int(col.blue() + (ink.blue() - col.blue()) * v))
                p.setPen(QPen(self.pal.line, 1))
                p.setBrush(col)
                p.drawRoundedRect(QRectF(c * s + 2, r * s + 2, s - 4, s - 4), 5, 5)
        p.end()


class PixelDialog(QDialog):
    def __init__(self, img, pal, lang: str, parent=None, last_dir: str = "") -> None:
        super().__init__(parent)
        self.lang, self.last_dir = lang, last_dir
        self.result_data = None
        self.setWindowTitle(ui(lang, "data_draw"))
        lay = QVBoxLayout(self)
        hint = QLabel(ui(lang, "data_draw_hint"))
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.grid = PixelGrid(img, pal)
        lay.addWidget(self.grid, 1)
        row = QHBoxLayout()
        self.ink = QComboBox()
        for v in (1.0, 0.75, 0.5, 0.25):
            self.ink.addItem(f"{int(v * 100)} %", v)
        self.ink.currentIndexChanged.connect(lambda i: setattr(self.grid, "ink", self.ink.itemData(i)))
        row.addWidget(QLabel(ui(lang, "data_ink")))
        row.addWidget(self.ink)
        row.addStretch(1)
        row.addWidget(_btn(ui(lang, "data_clear"), self._clear))
        row.addWidget(_btn(ui(lang, "data_invert"), self._invert))
        row.addWidget(_btn(ui(lang, "data_load_image") + "…", self._load))
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(ui(lang, "data_use"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(ui(lang, "cancel"))
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(460, 560)

    def _clear(self) -> None:
        self.grid.img = [[0.0] * userdata.IMG for _ in range(userdata.IMG)]
        self.grid.update()

    def _invert(self) -> None:
        self.grid.img = [[round(1.0 - v, 3) for v in r] for r in self.grid.img]
        self.grid.update()

    def _load(self) -> None:
        from .export import image_to_gray
        path, _ = QFileDialog.getOpenFileName(self, ui(self.lang, "data_load_image"), self.last_dir,
                                              "Images (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.svg)")
        if not path:
            return
        try:
            self.grid.img = userdata.image_from_gray(image_to_gray(path))
        except (ValueError, userdata.DataError) as e:
            QMessageBox.warning(self, ui(self.lang, "data_load_image"), _err(self.lang, e))
            return
        self.grid.update()

    def _ok(self) -> None:
        self.result_data = userdata.validate("conv", self.grid.img)
        self.accept()


class TextDialog(QDialog):
    """A text to tokenize or a corpus for word vectors: type, paste or load a .txt file."""

    def __init__(self, topic: str, text: str, lang: str, parent=None, last_dir: str = "") -> None:
        super().__init__(parent)
        self.topic, self.lang, self.last_dir = topic, lang, last_dir
        self.result_data = None
        self.setWindowTitle(ui(lang, "data_text_title" if topic == "tokens" else "data_corpus_title"))
        lay = QVBoxLayout(self)
        hint = QLabel(ui(lang, "data_text_hint" if topic == "tokens" else "data_corpus_hint"))
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.edit = QPlainTextEdit(text or "")
        lay.addWidget(self.edit, 1)
        row = QHBoxLayout()
        row.addWidget(_btn(ui(lang, "data_load_text") + "…", self._load))
        row.addStretch(1)
        self.count = QLabel()
        self.count.setObjectName("muted")
        row.addWidget(self.count)
        lay.addLayout(row)
        self.edit.textChanged.connect(self._update_count)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.button(QDialogButtonBox.StandardButton.Ok).setText(ui(lang, "data_use"))
        bb.button(QDialogButtonBox.StandardButton.Cancel).setText(ui(lang, "cancel"))
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.resize(620, 460)
        self._update_count()

    def _update_count(self) -> None:
        t = self.edit.toPlainText()
        self.count.setText(ui(self.lang, "data_words", n=len(t.split()), c=len(t)))

    def _load(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, ui(self.lang, "data_load_text"), self.last_dir,
                                              "Text (*.txt *.md *.csv);;* (*)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8", errors="replace") as fh:
                self.edit.setPlainText(fh.read()[:20000])
        except OSError as e:
            QMessageBox.warning(self, ui(self.lang, "data_load_text"), str(e))

    def _ok(self) -> None:
        try:
            self.result_data = userdata.validate(self.topic, self.edit.toPlainText())
        except userdata.DataError as e:
            QMessageBox.warning(self, self.windowTitle(), _err(self.lang, e))
            return
        self.accept()


def _err(lang: str, e: Exception) -> str:
    if isinstance(e, userdata.DataError):
        return ui(lang, str(e), n="")
    return f"{ui(lang, 'data_bad_file')}\n{e}"


__all__ = ["PointTableDialog", "PixelDialog", "TextDialog", "QPointF"]
