"""Your own data, import and export, sessions, settings window (v0.0.4)."""
import json
import os

import numpy as np
import pytest

from mindz.core import topics, userdata

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.mark.parametrize("topic", userdata.POINT_TOPICS + ["conv"])
def test_own_data_round_trip(topic):
    tr = topics.build(topic, "en")
    data = userdata.validate(topic, userdata.from_trace(topic, tr))
    tr2 = topics.build(topic, "en", data=data)
    assert len(tr2.frames) > 2
    if topic == "linreg":
        assert np.allclose(sorted(tr2.meta["x"]), sorted(r[0] for r in data))


def test_validation_rules():
    with pytest.raises(userdata.DataError, match="data_few"):
        userdata.validate("linreg", [[0, 0]])
    with pytest.raises(userdata.DataError, match="data_classes"):
        userdata.validate("knn", [[0, 0, 0], [0.1, 0.1, 0]])
    with pytest.raises(userdata.DataError, match="data_img"):
        userdata.validate("conv", [[0] * 9] * 10)
    assert userdata.validate("kmeans", [[-5, 99], [3, 3]]) == [[0.0, 10.0], [3.0, 3.0]]   # pulled to the edge
    assert userdata.validate("mlp", [[0, 0, 0.9], [1, 1, 0]])[0][2] == 1


def test_parse_csv_json_and_decimal_commas():
    assert userdata.parse_points("x,y\n1,2\n3,4\n", "linreg") == [[1.0, 2.0], [3.0, 4.0]]
    assert userdata.parse_points("x;y;c\n0,1;0,2;1\n0,5;0,3;0\n", "tree") == [[0.1, 0.2, 1], [0.5, 0.3, 0]]
    assert userdata.parse_points("1 2\n3\t4\n", "linreg") == [[1.0, 2.0], [3.0, 4.0]]
    assert len(userdata.parse_points(json.dumps({"data": [[0, 0, 0], [1, 1, 1]]}), "knn")) == 2
    assert userdata.parse_points("[[0,0,0],[1,1,1]]", "knn")[1] == [1.0, 1.0, 1]


def test_small_corpus_and_picture():
    tr = topics.build("embed", "en", data="the robot reads the book. the robot writes code. the child reads the book")
    assert "robot" in tr.meta["vocab"]
    g = np.full((40, 40), 255.0)
    g[10:30, 18:22] = 0
    img = np.array(userdata.image_from_gray(g))
    assert img.shape == (10, 10) and img[5, 4:6].min() > 0.9 and img[0, 0] < 0.1
    assert topics.build("conv", "en", data=img.tolist()).frames[0].values["img"][5][4] > 0.9


def test_overfit_own_points_have_no_truth_curve():
    pts = [[x, np.sin(3 * x)] for x in np.linspace(-1, 1, 10)]
    tr = topics.build("overfit", "en", data=userdata.validate("overfit", pts))
    assert tr.meta["truth"] is None


@pytest.fixture(scope="module")
def app():
    from PySide6.QtWidgets import QApplication
    from mindz.gui.theme import load_fonts
    a = QApplication.instance() or QApplication([])
    load_fonts()
    return a


def test_exports(app, tmp_path):
    from mindz.gui import export as ex
    from mindz.gui.views.ml_views import KNNView
    v = KNNView()
    v.set_lang("de")
    v.set_trace(topics.build("knn", "de"))
    v.set_frame(0, 1.0)
    ex.save_png(v, len(v.trace) - 1, str(tmp_path / "a.png"), 1)
    ex.save_svg(v, 3, str(tmp_path / "a.svg"))
    ex.save_gif(v, str(tmp_path / "a.gif"), width=320, fps=6)
    n = ex.save_pdf(v, str(tmp_path / "a.pdf"), topic="knn", lang="de", params=topics.defaults("knn"), custom=False)
    assert n >= 3
    assert (tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG"
    assert b"<svg" in (tmp_path / "a.svg").read_bytes()[:400]
    assert (tmp_path / "a.gif").read_bytes()[:3] == b"GIF"
    assert (tmp_path / "a.pdf").read_bytes()[:4] == b"%PDF"
    assert v.index == 0                                   # exporting does not move the view
    if ex.ffmpeg_path():
        ex.save_mp4(v, str(tmp_path / "a.mp4"), width=320, fps=6)
        assert (tmp_path / "a.mp4").stat().st_size > 1000


def test_session_round_trip(tmp_path):
    from mindz.gui import export as ex
    s = ex.session_dict(topic="tree", lang="fr", params={"tree": {"depth": 5}},
                        data={"tree": [[0, 0, 0], [1, 1, 1]]}, index=3, level="detail")
    ex.save_session(str(tmp_path / "x.mindz"), s)
    back = ex.load_session(str(tmp_path / "x.mindz"))
    assert back["topic"] == "tree" and back["params"]["tree"]["depth"] == 5 and back["data"]["tree"][1][2] == 1
    (tmp_path / "bad.mindz").write_text("{}")
    with pytest.raises(ValueError):
        ex.load_session(str(tmp_path / "bad.mindz"))


def test_window_data_editing_and_sessions(app, tmp_path):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QMouseEvent
    from mindz.gui.main_window import MainWindow
    from mindz.settings import Settings
    w = MainWindow(Settings(tmp_path / "s.json"))
    w.resize(1500, 950)
    w.show()
    w.select_topic("knn")
    w.set_edit_mode(True)
    v = w.views["knn"]
    v.grab()
    n0 = len(v.edit_data)
    q = v._xf.map(v.data_plot.pt(0.9, -0.9))
    btn = Qt.MouseButton.RightButton
    v.mousePressEvent(QMouseEvent(QEvent.Type.MouseButtonPress, q, q, btn, btn, Qt.KeyboardModifier.NoModifier))
    assert len(w.custom_data()) == n0 + 1 and w.custom_data()[-1][2] == 1
    assert w.trace.frames[0].values["X"].shape[0] == n0 + 1
    w._store_data(userdata.validate("knn", [[-.5, -.5, 0], [.5, .5, 1], [.4, .6, 1]]))
    assert w.trace.frames[0].values["X"].shape[0] == 3
    path = str(tmp_path / "k.mindz")
    w.session_path = path
    w.save_session()
    w.use_builtin_data()
    assert w.custom_data() is None
    w.open_session(path)
    assert w.topic == "knn" and len(w.custom_data()) == 3 and path in w.s["recent"]
    # every slider and menu entry is there and works
    w.select_topic("linreg")
    box = w.param_widgets["lr"]
    box.slider.setValue(box.slider.maximum())
    w._apply_live()
    assert w.params()["lr"] == 0.3
    names = [a.text() for a in w.menuBar().actions()]
    assert len(names) == 7
    from mindz.gui.dialogs import SettingsDialog
    for lang in ("en", "ar", "zh"):
        d = SettingsDialog(w.s, lang, w, "9.9.9")
        d.grab()
        d.close()
    w.close()


def test_rust_texts_are_up_to_date():
    """rust/i18n.json is generated from the Python texts: python tools/export_i18n.py"""
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("export_i18n", root / "tools" / "export_i18n.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert json.loads((root / "rust" / "i18n.json").read_text(encoding="utf-8")) == json.loads(json.dumps(mod.dump()))
