"""What the main window does with files and data: your own data (canvas, table, picture, text),
import and export (PDF, PNG, SVG, GIF, MP4, CSV, JSON), sessions, recent files and updates."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QFileDialog, QHBoxLayout, QLabel, QMessageBox, QProgressDialog,
                               QPushButton, QVBoxLayout, QWidget)

from .. import __version__
from ..core import topics, userdata
from ..core.i18n import ui
from ..settings import add_recent
from . import export as ex

RELEASES = "https://github.com/bayramkotan/mindz/releases"
ISSUES = "https://github.com/bayramkotan/mindz/issues"


def vtuple(v: str):
    out = []
    for part in v.split("."):
        num = "".join(ch for ch in part if ch.isdigit())
        out.append(int(num) if num else 0)
    return tuple(out)


class _Bridge(QObject):
    latest = Signal(str, str, bool)       # version, error, quiet
    installed = Signal(bool, str)         # ok, output


class ActionsMixin:
    """Mixed into MainWindow; uses self.s (settings), self.topic, self.lang, self.trace, self.views, self.player."""

    # ================================================================== data panel in the sidebar
    def _build_data_box(self, parent_layout) -> None:
        self._bridge = _Bridge()
        self._bridge.latest.connect(self._update_result)
        self._bridge.installed.connect(self._install_result)
        self.lbl_data = QLabel()
        self.lbl_data.setObjectName("eyebrow")
        parent_layout.addWidget(self.lbl_data)
        self.data_box = QWidget()
        v = QVBoxLayout(self.data_box)
        v.setContentsMargins(0, 4, 0, 0)
        v.setSpacing(6)
        self.data_state = QLabel()
        self.data_state.setObjectName("muted")
        self.data_state.setWordWrap(True)
        v.addWidget(self.data_state)
        row1, row2 = QHBoxLayout(), QHBoxLayout()
        row1.setSpacing(6)
        row2.setSpacing(6)
        self.b_edit = QPushButton()
        self.b_edit.setCheckable(True)
        self.b_edit.setObjectName("dataBtn")
        self.b_edit.toggled.connect(self.set_edit_mode)
        self.b_table = QPushButton()
        self.b_table.setObjectName("dataBtn")
        self.b_table.clicked.connect(self.open_data_editor)
        self.b_import = QPushButton()
        self.b_import.setObjectName("dataBtn")
        self.b_import.clicked.connect(self.import_data)
        self.b_builtin = QPushButton()
        self.b_builtin.setObjectName("dataBtn")
        self.b_builtin.clicked.connect(self.use_builtin_data)
        for b in (self.b_edit, self.b_table, self.b_import, self.b_builtin):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        row1.addWidget(self.b_edit, 1)
        row1.addWidget(self.b_table, 1)
        row2.addWidget(self.b_import, 1)
        row2.addWidget(self.b_builtin, 1)
        v.addLayout(row1)
        v.addLayout(row2)
        parent_layout.addWidget(self.data_box)

    def custom_data(self, topic: str | None = None):
        return (self.s.get("data") or {}).get(topic or self.topic)

    def _refresh_data_box(self) -> None:
        L = self.lang
        kind = userdata.KIND.get(self.topic)
        has = kind is not None
        self.lbl_data.setVisible(has)
        self.data_box.setVisible(has)
        if not has:
            return
        self.lbl_data.setText(ui(L, "data"))
        d = self.custom_data()
        if d:
            n = len(d) if kind in ("xy", "pts", "cls") else (len(str(d).split()) if kind in ("text", "corpus") else 100)
            self.data_state.setText("● " + ui(L, "data_custom_n" if kind in ("xy", "pts", "cls") else "data_custom", n=n))
        else:
            self.data_state.setText("○ " + ui(L, "data_builtin"))
        points = kind in ("xy", "pts", "cls")
        self.b_edit.setVisible(points)
        self.b_edit.setText(ui(L, "data_edit"))
        self.b_table.setText({"img": ui(L, "data_draw"), "text": ui(L, "data_text"), "corpus": ui(L, "data_text")}
                             .get(kind, ui(L, "data_table")))
        self.b_import.setText(ui(L, "data_import"))
        self.b_builtin.setText(ui(L, "data_builtin_btn"))
        self.b_builtin.setEnabled(bool(d))
        self.b_edit.blockSignals(True)
        self.b_edit.setChecked(bool(getattr(self, "editing", False)) and points)
        self.b_edit.blockSignals(False)
        if hasattr(self, "act_edit"):
            self.act_edit.setEnabled(points)
            self.act_edit.setChecked(self.b_edit.isChecked())

    def _edit_hint(self) -> str:
        kind = userdata.KIND.get(self.topic)
        return ui(self.lang, "data_hint_cls" if kind == "cls" else "data_hint_pts")

    def set_edit_mode(self, on: bool) -> None:
        kind = userdata.KIND.get(self.topic)
        on = bool(on) and kind in ("xy", "pts", "cls")
        if self.topic == "diffusion" and self.params().get("shape") == "images":
            on = False
        self.editing = on
        for k, v in self.views.items():
            v.set_edit(None, [])
        if on:
            data = self.custom_data() or userdata.from_trace(self.topic, self.trace) or []
            self.views[self.topic].set_edit(kind, data, self._edit_hint())
            self.player.pause()
            self.player.last()
        self._refresh_data_box()

    def _canvas_data(self, data: list) -> None:
        """A click, drag or removal on the canvas: keep the points and recompute the run."""
        try:
            clean = userdata.validate(self.topic, data)
        except userdata.DataError as e:
            self.views[self.topic].update()
            self.statusBar().showMessage(ui(self.lang, str(e)), 4000)
            return
        self._store_data(clean, keep_index=True)

    def _store_data(self, data, keep_index: bool = False) -> None:
        self.s.setdefault("data", {})[self.topic] = data
        if userdata.KIND.get(self.topic) == "text":     # the tokenizer text is the "text" parameter
            self.s["data"].pop(self.topic, None)
            self.s["params"].setdefault(self.topic, {})["text"] = data
        self.s.save()
        self.rebuild(keep_index=keep_index)
        if getattr(self, "editing", False):
            self.views[self.topic].set_edit(userdata.KIND[self.topic], self.custom_data(), self._edit_hint())
            self.player.last()
        self._build_params()
        self._refresh_data_box()

    def use_builtin_data(self) -> None:
        (self.s.get("data") or {}).pop(self.topic, None)
        self.s.save()
        self.rebuild()
        if getattr(self, "editing", False):
            self.set_edit_mode(True)
        self._build_params()
        self._refresh_data_box()
        self.statusBar().showMessage(ui(self.lang, "data_builtin"), 3000)

    def open_data_editor(self) -> None:
        from .datatools import PixelDialog, PointTableDialog, TextDialog
        kind = userdata.KIND.get(self.topic)
        if kind is None:
            return
        last = self.s.get("last_dir", "")
        if kind == "img":
            img = self.custom_data() or userdata.from_trace("conv", self.trace)
            dlg = PixelDialog(img, self.pal, self.lang, self, last)
        elif kind in ("text", "corpus"):
            if kind == "text":
                text = self.params().get("text") or topics.DEFAULT_TEXT.get(self.lang, topics.DEFAULT_TEXT["en"])
            else:
                from ..core import lexicon
                text = self.custom_data() or lexicon.CORPUS[lexicon.data_lang(self.lang)].replace(" . ", ".\n")
            dlg = TextDialog(self.topic, text, self.lang, self, last)
        else:
            data = self.custom_data() or userdata.from_trace(self.topic, self.trace) or []
            dlg = PointTableDialog(self.topic, data, self.lang, self, last)
        dlg.setStyleSheet(self.styleSheet())
        if dlg.exec() and dlg.result_data is not None:
            self._store_data(dlg.result_data)

    def import_data(self) -> None:
        kind = userdata.KIND.get(self.topic)
        if kind is None:
            return
        L = self.lang
        filters = {"img": "Images (*.png *.jpg *.jpeg *.bmp *.gif *.webp *.svg)",
                   "text": "Text (*.txt *.md);;* (*)", "corpus": "Text (*.txt *.md);;* (*)"}
        path, _ = QFileDialog.getOpenFileName(self, ui(L, "data_import"), self.s.get("last_dir", ""),
                                              filters.get(kind, "CSV / JSON (*.csv *.tsv *.txt *.json *.mindz);;* (*)"))
        if not path:
            return
        self.s["last_dir"] = str(Path(path).parent)
        try:
            if kind == "img":
                data = userdata.image_from_gray(ex.image_to_gray(path))
            elif kind in ("text", "corpus"):
                data = userdata.validate(self.topic, Path(path).read_text(encoding="utf-8", errors="replace"))
            else:
                data = userdata.parse_points(Path(path).read_text(encoding="utf-8", errors="replace"), self.topic)
        except (OSError, ValueError, userdata.DataError) as e:
            msg = ui(L, str(e)) if isinstance(e, userdata.DataError) else f"{ui(L, 'data_bad_file')}\n{e}"
            QMessageBox.warning(self, ui(L, "data_import"), msg)
            return
        self._store_data(data)
        self.statusBar().showMessage(ui(L, "data_loaded", f=Path(path).name), 4000)

    def export_data(self) -> None:
        kind = userdata.KIND.get(self.topic)
        if kind is None:
            return
        data = self.custom_data() or (self.params().get("text") if kind == "text" else
                                      userdata.from_trace(self.topic, self.trace))
        if kind == "text" and not data:
            data = topics.DEFAULT_TEXT.get(self.lang, topics.DEFAULT_TEXT["en"])
        ext = {"img": "json", "text": "txt", "corpus": "txt"}.get(kind, "csv")
        path = self._save_name(ui(self.lang, "export_data"), f"mindz-{self.topic}-data.{ext}",
                               {"csv": "CSV (*.csv);;JSON (*.json)", "json": "JSON (*.json)", "txt": "Text (*.txt)"}[ext])
        if not path:
            return
        if path.endswith(".json"):
            Path(path).write_text(json.dumps({"app": "mindz", "topic": self.topic, "data": data}, ensure_ascii=False),
                                  encoding="utf-8")
        elif ext == "txt":
            Path(path).write_text(str(data or ""), encoding="utf-8")
        else:
            Path(path).write_text(userdata.points_csv(self.topic, data or []), encoding="utf-8")
        self._done(path)

    # ================================================================== export
    def _save_name(self, title: str, name: str, filt: str) -> str:
        start = str(Path(self.s.get("last_dir") or Path.home()) / name)
        path, _ = QFileDialog.getSaveFileName(self, title, start, filt)
        if path:
            self.s["last_dir"] = str(Path(path).parent)
            self.s.save()
        return path

    def _done(self, path: str) -> None:
        self.statusBar().showMessage(ui(self.lang, "export_done", f=path), 6000)

    def _stamp(self) -> str:
        return f"mindz-{self.topic}-{self.player.index + 1:03d}"

    def _progress(self, title: str):
        dlg = QProgressDialog(title, None, 0, 100, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(200)
        dlg.setValue(0)

        def step(k, n):
            dlg.setValue(int(100 * k / max(1, n)))
            QApplication.processEvents()
        return dlg, step

    def _export_palette(self, view, light: bool):
        from .theme import Palette
        old = view.pal
        if light:
            view.pal = Palette("paper")
        return old

    def export_png(self) -> None:
        path = self._save_name(ui(self.lang, "export_png"), self._stamp() + ".png", "PNG (*.png)")
        if path:
            ex.save_png(self.views[self.topic], self.player.index, path, int(self.s.get("export_scale", 2)))
            self._done(path)

    def export_svg(self) -> None:
        path = self._save_name(ui(self.lang, "export_svg"), self._stamp() + ".svg", "SVG (*.svg)")
        if path:
            ex.save_svg(self.views[self.topic], self.player.index, path, ui(self.lang, self.topic))
            self._done(path)

    def export_gif(self) -> None:
        path = self._save_name(ui(self.lang, "export_gif"), f"mindz-{self.topic}.gif", "GIF (*.gif)")
        if not path:
            return
        dlg, step = self._progress(ui(self.lang, "export_gif"))
        try:
            ex.save_gif(self.views[self.topic], path, int(self.s.get("gif_width", 960)), int(self.s.get("gif_fps", 4)),
                        step)
        except ImportError:
            QMessageBox.warning(self, ui(self.lang, "export_gif"), ui(self.lang, "export_need_pillow"))
            return
        finally:
            dlg.close()
        self._done(path)

    def export_mp4(self) -> None:
        if not ex.ffmpeg_path():
            QMessageBox.information(self, ui(self.lang, "export_mp4"), ui(self.lang, "export_need_ffmpeg"))
            return
        path = self._save_name(ui(self.lang, "export_mp4"), f"mindz-{self.topic}.mp4", "MP4 (*.mp4)")
        if not path:
            return
        dlg, step = self._progress(ui(self.lang, "export_mp4"))
        try:
            ex.save_mp4(self.views[self.topic], path, max(640, int(self.s.get("gif_width", 960))),
                        int(self.s.get("gif_fps", 4)), step)
        except (OSError, subprocess.CalledProcessError) as e:
            QMessageBox.warning(self, ui(self.lang, "export_mp4"), str(e))
            return
        finally:
            dlg.close()
        self._done(path)

    def export_pdf(self) -> None:
        path = self._save_name(ui(self.lang, "export_pdf"), f"mindz-{self.topic}-{self.lang}.pdf", "PDF (*.pdf)")
        if not path:
            return
        view = self.views[self.topic]
        old = self._export_palette(view, bool(self.s.get("pdf_light", True)))
        dlg, step = self._progress(ui(self.lang, "export_pdf"))
        try:
            ex.save_pdf(view, path, topic=self.topic, lang=self.lang, params=self.params(),
                        custom=bool(self.custom_data()), level=self.s.get("level", "detail"),
                        every=bool(self.s.get("pdf_all_frames", False)), explain=bool(self.s.get("pdf_explain", True)),
                        progress=step)
        finally:
            view.pal = old
            view.update()
            dlg.close()
        self._done(path)

    # ================================================================== sessions
    def new_session(self) -> None:
        if QMessageBox.question(self, ui(self.lang, "new_session"), ui(self.lang, "new_session_q")) != \
                QMessageBox.StandardButton.Yes:
            return
        self.s["params"] = {}
        self.s["data"] = {}
        self.s.save()
        self.session_path = None
        self.set_edit_mode(False)
        self.select_topic(self.topic)

    def save_session(self, as_new: bool = False) -> None:
        path = getattr(self, "session_path", None)
        if as_new or not path:
            path = self._save_name(ui(self.lang, "save_session_as"), f"mindz-{self.topic}.mindz", "mindz (*.mindz)")
            if not path:
                return
            if not path.endswith(".mindz"):
                path += ".mindz"
        sess = ex.session_dict(topic=self.topic, lang=self.lang, params=dict(self.s.get("params") or {}),
                               data=dict(self.s.get("data") or {}), index=self.player.index,
                               level=self.s.get("level", "simple"))
        ex.save_session(path, sess)
        self.session_path = path
        add_recent(self.s, path)
        self._build_menu()
        self._done(path)

    def open_session(self, path: str | None = None) -> None:
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, ui(self.lang, "open_session"), self.s.get("last_dir", ""),
                                                  "mindz (*.mindz);;JSON (*.json)")
            if not path:
                return
        try:
            sess = ex.load_session(path)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, ui(self.lang, "open_session"), f"{ui(self.lang, 'data_bad_file')}\n{e}")
            self.s["recent"] = [r for r in self.s.get("recent", []) if r != path]
            self.s.save()
            self._build_menu()
            return
        self.s["params"] = {k: dict(v) for k, v in sess["params"].items() if k in topics.TOPICS and isinstance(v, dict)}
        data = {}
        for k, v in sess["data"].items():
            try:
                data[k] = userdata.validate(k, v)
            except (userdata.DataError, ValueError):
                pass
        self.s["data"] = data
        self.s["last_dir"] = str(Path(path).parent)
        if sess.get("level") in ("simple", "detail", "math"):
            self.s["level"] = sess["level"]
        self.session_path = path
        add_recent(self.s, path)
        self.set_edit_mode(False)
        if sess.get("lang") and sess["lang"] != self.lang:
            self.lang = sess["lang"]
            self.s["lang"] = self.lang
            self.retranslate()
        self._build_menu()
        self.select_topic(sess["topic"])
        self.player.seek(min(int(sess.get("index", 0)), len(self.trace) - 1), animate=False)
        self.statusBar().showMessage(ui(self.lang, "data_loaded", f=Path(path).name), 4000)

    def _fill_recent(self, menu) -> None:
        menu.clear()
        recent = [r for r in self.s.get("recent", []) if r]
        for r in recent:
            a = menu.addAction(Path(r).name)
            a.setToolTip(r)
            a.triggered.connect(lambda _=False, r=r: self.open_session(r))
        if recent:
            menu.addSeparator()
            menu.addAction(ui(self.lang, "recent_clear")).triggered.connect(self._clear_recent)
        else:
            a = menu.addAction(ui(self.lang, "recent_none"))
            a.setEnabled(False)

    def _clear_recent(self) -> None:
        self.s["recent"] = []
        self.s.save()
        self._build_menu()

    # ================================================================== updates
    def check_updates(self, quiet: bool = False) -> None:
        if not quiet:
            self.statusBar().showMessage(ui(self.lang, "upd_checking"), 3000)
        self.s["last_update_check"] = int(time.time())
        self.s.save()

        def work():
            try:
                with urllib.request.urlopen("https://pypi.org/pypi/mindz/json", timeout=8) as r:
                    latest = json.load(r)["info"]["version"]
                self._bridge.latest.emit(latest, "", quiet)
            except Exception as e:  # noqa: BLE001 - shown to the user
                self._bridge.latest.emit("", str(e), quiet)

        threading.Thread(target=work, daemon=True).start()

    def auto_check_updates(self) -> None:
        if self.s.get("auto_update", True) and time.time() - float(self.s.get("last_update_check", 0)) > 86400:
            self.check_updates(quiet=True)

    def _update_result(self, latest: str, err: str, quiet: bool) -> None:
        L = self.lang
        self.latest_version = latest or None
        if err:
            if not quiet:
                QMessageBox.warning(self, ui(L, "check_updates"), ui(L, "upd_fail", err=err))
            return
        if vtuple(latest) > vtuple(__version__):
            box = QMessageBox(self)
            box.setWindowTitle(ui(L, "check_updates"))
            box.setText(ui(L, "upd_new", new=latest, cur=__version__))
            b_now = box.addButton(ui(L, "upd_install"), QMessageBox.ButtonRole.AcceptRole)
            box.addButton(ui(L, "upd_later"), QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() is b_now:
                self.install_update()
        elif not quiet:
            QMessageBox.information(self, ui(L, "check_updates"), ui(L, "upd_latest", v=__version__))

    def install_update(self) -> None:
        """pip install --upgrade mindz with this Python (pipx and venv installs included); the portable
        builds open the releases page instead."""
        if getattr(sys, "frozen", False):
            QDesktopServices.openUrl(QUrl(RELEASES))
            return
        self.statusBar().showMessage(ui(self.lang, "upd_installing"))

        def work():
            cmd = [sys.executable, "-m", "pip", "install", "--upgrade", "mindz"]
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=600,
                                   env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
                self._bridge.installed.emit(r.returncode == 0, (r.stdout + r.stderr)[-1500:])
            except Exception as e:  # noqa: BLE001
                self._bridge.installed.emit(False, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _install_result(self, ok: bool, out: str) -> None:
        L = self.lang
        self.statusBar().clearMessage()
        if ok:
            if QMessageBox.question(self, ui(L, "upd_install"), ui(L, "upd_done")) == QMessageBox.StandardButton.Yes:
                self.s.save()
                subprocess.Popen([sys.executable, "-m", "mindz"])
                QApplication.quit()
        else:
            QMessageBox.warning(self, ui(L, "upd_install"), ui(L, "upd_install_fail") + "\n\n" + out)

    def open_url(self, url: str) -> None:
        QDesktopServices.openUrl(QUrl(url))
