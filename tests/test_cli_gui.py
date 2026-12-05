"""Command line and a headless run of the window through every topic."""
import os
import pathlib

import pytest

from mindz import __version__
from mindz.cli import main
from mindz.core import topics

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_version_flags(capsys):
    for flag in ("-v", "-V", "--version"):
        assert main([flag]) == 0
        assert capsys.readouterr().out.strip() == f"mindz {__version__}"


def test_cli_run_every_topic(capsys):
    assert main(["topics", "--lang", "tr"]) == 0
    for t in topics.TOPICS:
        assert main(["run", t, "--lang", "en"]) == 0
    assert main(["run", "linreg", "--lr", "0.18", "--steps", "5"]) == 0
    assert main(["run", "tokens", "--text", "low lower lowest", "--merges", "3"]) == 0
    assert main(["run", "attention", "--causal", "true"]) == 0
    assert main(["run", "beam", "--width", "2", "--lang", "tr"]) == 0
    assert main(["run", "sampling", "--method", "greedy", "--top-p", "0.9"]) == 0
    assert main(["explain", "temperature", "--level", "math"]) == 0
    assert main(["explain", "nope"]) == 2
    out = capsys.readouterr().out
    assert "▁low" in out


def test_window_walks_every_topic(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from mindz.gui.main_window import MainWindow
    from mindz.gui.theme import load_fonts
    from mindz.settings import Settings

    app = QApplication.instance() or QApplication([])
    load_fonts()
    s = Settings(pathlib.Path(tmp_path) / "settings.json")
    w = MainWindow(s)
    w.resize(1400, 900)
    w.show()
    for lang in ("tr", "en", "ar"):
        w.set_lang(lang)
        for t in topics.TOPICS:
            w.select_topic(t)
            for i in range(len(w.trace)):
                w.player.seek(i, animate=False)
                w.views[t].set_frame(i, 0.5)
                w.views[t].grab()
    for lang in ("az", "de", "fr", "es", "ru", "fa", "zh"):
        w.set_lang(lang)
        for t in topics.TOPICS:
            w.select_topic(t)
            w.player.seek(len(w.trace) - 1, animate=False)
            w.views[t].set_frame(len(w.trace) - 1, 1.0)
            w.views[t].grab()
            w.show_concept(w.trace.frames[-1].concept, pin=True)
    w.set_theme("paper")
    w.select_topic("linreg")
    w._set_param("lr", 0.3)
    assert w.trace.meta["diverged"]
    w.reset_params()
    assert not w.trace.meta["diverged"]
    w.close()
    app.processEvents()
