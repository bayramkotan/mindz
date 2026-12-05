"""Main window: topics and their settings on the left, the simulation in the middle,
explanations and lessons on the right."""
from __future__ import annotations

import re

from PySide6.QtCore import QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QFormLayout, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QRadioButton, QScrollArea, QSizePolicy, QSlider, QSpinBox, QStackedWidget, QTabWidget,
                               QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from ..core import glossary, lessons, lexicon, topics, userdata
from ..core.i18n import LANGS, is_rtl, lang_name, phase, ui
from ..settings import Settings
from . import theme
from .actions import ISSUES, RELEASES, ActionsMixin
from .dialogs import SettingsDialog
from .player import SPEEDS, Player
from .theme import THEME_ORDER, Palette, stylesheet
from .views.attention_view import AttentionView
from .views.kmeans_view import KMeansView
from .views.linreg_view import LinRegView
from .views.ml_views import KNNView, LogRegView, OverfitView, TreeView
from .views.mlp_view import MLPView
from .views.more_views import (BeamView, BlockView, ConvView, DiffusionView, EmbedView, LearnAttnView,
                               QLearnView)
from .views.sampling_view import SamplingView
from .views.tokens_view import TokensView
from .widgets import Logo, Timeline, TopicCard, icon

TOPIC_CONCEPTS = {
    "linreg": ["machine_learning", "dataset", "model_line", "parameters", "prediction", "residual", "mse",
               "loss_surface", "gradient", "gradient_descent", "learning_rate", "update", "convergence"],
    "kmeans": ["clustering", "centroid", "assignment", "centroid_update", "inertia", "convergence_km", "k_choice"],
    "mlp": ["deep_learning", "classification", "input_layer", "neuron", "weights", "activation", "output_neuron",
            "cross_entropy", "backprop", "gradient_descent", "epoch", "decision_boundary", "hidden_lines"],
    "tokens": ["tokenization", "corpus", "characters", "pair_count", "merge", "vocabulary", "subword", "token_id"],
    "attention": ["transformer", "embedding", "positional", "query", "key", "value", "attention_scores",
                  "attention_weights", "attention_mix", "self_attention", "causal_mask", "multi_head"],
    "sampling": ["ai", "language_model", "logits", "temperature", "softmax", "top_k", "top_p", "sampling", "greedy",
                 "autoregressive", "generation"],
    "logreg": ["logistic_regression", "classification", "neuron", "sigmoid", "cross_entropy", "gradient", "update",
               "epoch", "decision_boundary"],
    "overfit": ["train_val", "model_capacity", "underfitting", "overfitting", "regularization"],
    "knn": ["knn", "distance", "neighbours", "vote", "decision_boundary", "k_tradeoff"],
    "tree": ["decision_tree", "gini", "split", "leaf", "tree_depth"],
    "conv": ["image_pixels", "filter", "convolution", "feature_map", "relu", "pooling", "cnn"],
    "embed": ["distributional", "context_window", "cooccurrence", "ppmi", "svd", "cosine", "word_vectors"],
    "block": ["transformer", "transformer_block", "multi_head", "concat_heads", "output_projection", "residual_conn",
              "layer_norm", "ffn"],
    "learnattn": ["learned_attention", "query", "key", "query_key_match", "attention_mix", "backprop", "epoch"],
    "beam": ["language_model", "greedy", "beam_search", "beam_expand", "beam_prune"],
    "qlearn": ["reinforcement", "agent", "reward", "q_value", "epsilon_greedy", "q_update", "episode", "policy"],
    "diffusion": ["generative", "forward_diffusion", "noise_schedule", "reverse_diffusion", "denoiser", "memorization"],
}
TEXT_PRESETS = {
    "tokens": {"tr": [topics.DEFAULT_TEXT["tr"], "yapay zeka yapay sinir ağları yapay öğrenme öğrenen öğrenci",
                      "geliyorum geliyorsun geliyor gidiyorum gidiyorsun gidiyor"],
               "en": [topics.DEFAULT_TEXT["en"], "learning learner learned teaching teacher taught",
                      "unhappy unkind unfair happy kind fair happiness kindness fairness"]},
    "attention": lexicon.PRESETS,
    "block": lexicon.PRESETS,
}


def eyebrow(text: str = "") -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("eyebrow")
    return lab


def _plain(html: str) -> str:
    return re.sub(r"<[^>]+>", "", html)


class ConceptPopup(QFrame):
    """Small bubble next to the clicked element: plain-language first, 'more' opens the panel."""

    more = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.key = ""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.box = QFrame()
        self.box.setObjectName("popup")
        outer.addWidget(self.box)
        lay = QVBoxLayout(self.box)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(8)
        self.title = QLabel()
        self.title.setObjectName("popupTitle")
        self.body = QLabel()
        self.body.setWordWrap(True)
        self.body.setTextFormat(Qt.TextFormat.RichText)
        self.body.setObjectName("popupBody")
        self.btn = QPushButton()
        self.btn.setObjectName("link")
        self.btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn.clicked.connect(lambda: (self.hide(), self.more.emit(self.key)))
        lay.addWidget(self.title)
        lay.addWidget(self.body)
        lay.addWidget(self.btn, 0, Qt.AlignmentFlag.AlignLeft)
        self.setFixedWidth(340)

    def show_concept(self, key: str, lang: str, pos: QPoint, pal: Palette) -> None:
        self.key = key
        g = glossary.get(key, lang)
        self.title.setText(g["title"])
        self.body.setText(g["simple"])
        self.btn.setText(ui(lang, "more"))
        h = pal.hex
        self.box.setStyleSheet(
            f"QFrame#popup {{ background: {h['raised']}; border: 1px solid {h['line2']}; border-radius: 14px; }}"
            f"QLabel#popupTitle {{ font-family: '{theme.DISPLAY_FONT}'; font-size: {13 * theme.UI_SCALE:.1f}pt;"
            f" font-weight: 600; color: {h['text']}; }}"
            f"QLabel#popupBody {{ color: {h['muted']}; font-size: {10 * theme.UI_SCALE:.1f}pt; }}")
        self.adjustSize()
        scr = QApplication.screenAt(pos) or QApplication.primaryScreen()
        geo = scr.availableGeometry()
        self.move(min(pos.x() + 14, geo.right() - self.width() - 8), min(pos.y() + 14, geo.bottom() - self.height() - 8))
        self.show()


class LessonPanel(QWidget):
    """Guided steps for the current model, each tied to a moment of the run, and a question."""

    go = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.steps, self.quiz, self.i, self.lang = [], None, 0, "tr"
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        lay.setSpacing(10)
        self.count = QLabel()
        self.count.setObjectName("counter")
        self.title = QLabel()
        self.title.setObjectName("lessonTitle")
        self.title.setWordWrap(True)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        row = QHBoxLayout()
        self.b_prev, self.b_go, self.b_next = QPushButton(), QPushButton(), QPushButton()
        self.b_go.setObjectName("primary")
        for b in (self.b_prev, self.b_go, self.b_next):
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            row.addWidget(b)
        self.b_prev.clicked.connect(lambda: self._move(-1))
        self.b_next.clicked.connect(lambda: self._move(1))
        self.b_go.clicked.connect(lambda: self.steps and self.go.emit(self.steps[self.i]["phase"]))
        lay.addWidget(self.count)
        lay.addWidget(self.title)
        lay.addWidget(self.text)
        lay.addLayout(row)
        lay.addSpacing(16)
        self.q_eye = eyebrow()
        self.q = QLabel()
        self.q.setWordWrap(True)
        lay.addWidget(self.q_eye)
        lay.addWidget(self.q)
        self.opts = [QRadioButton() for _ in range(4)]
        for o in self.opts:
            lay.addWidget(o)
        crow = QHBoxLayout()
        self.b_check = QPushButton()
        self.b_check.clicked.connect(self._check)
        self.result = QLabel()
        crow.addWidget(self.b_check)
        crow.addWidget(self.result, 1)
        lay.addLayout(crow)
        lay.addStretch(1)

    def load(self, model: str, lang: str) -> None:
        self.lang = lang
        self.steps, self.quiz = lessons.lesson(model, lang)
        self.i = 0
        self.b_prev.setText("← " + ui(lang, "prev"))
        self.b_next.setText(ui(lang, "next") + " →")
        self.b_go.setText(ui(lang, "lesson_go"))
        self.q_eye.setText(ui(lang, "quiz"))
        self.b_check.setText(ui(lang, "check"))
        self.result.setText("")
        if self.quiz:
            self.q.setText(self.quiz["q"])
            for o, t in zip(self.opts, self.quiz["options"]):
                o.setText(t)
                o.setAutoExclusive(False)
                o.setChecked(False)
                o.setAutoExclusive(True)
        for w in (self.q_eye, self.q, self.b_check, *self.opts):
            w.setVisible(self.quiz is not None)
        self._show()

    def _show(self) -> None:
        if not self.steps:
            self.title.setText("")
            self.text.setText("")
            self.count.setText("")
            return
        st = self.steps[self.i]
        self.count.setText(f"{self.i + 1} / {len(self.steps)}")
        self.title.setText(st["title"])
        self.text.setText(f"<div style='line-height:150%'>{st['text']}</div>")
        self.b_prev.setEnabled(self.i > 0)
        self.b_next.setEnabled(self.i < len(self.steps) - 1)

    def _move(self, d: int) -> None:
        self.i = max(0, min(len(self.steps) - 1, self.i + d))
        self._show()
        self.go.emit(self.steps[self.i]["phase"])

    def _check(self) -> None:
        picked = next((k for k, o in enumerate(self.opts) if o.isChecked()), None)
        if picked is None:
            return
        ok = picked == self.quiz["answer"]
        self.result.setText(("✓ " + ui(self.lang, "right")) if ok else ("✗ " + ui(self.lang, "try_again")))
        self.result.setStyleSheet(f"color: {'#8DCB7C' if ok else '#EC6B6B'}; font-weight: 600;")


class MainWindow(ActionsMixin, QMainWindow):
    def __init__(self, settings: Settings | None = None) -> None:
        super().__init__()
        self.s = settings or Settings()
        self.lang = self.s["lang"] if self.s["lang"] in LANGS else "en"
        self._apply_fonts()
        self.pal = Palette(self.s["theme"])
        self.topic = self.s["topic"] if self.s["topic"] in topics.TOPICS and self.s.get("reopen_topic", True) \
            else "linreg"
        self.editing = False
        self.session_path = None
        self.latest_version = None
        self._live = QTimer(self)
        self._live.setSingleShot(True)
        self._live.setInterval(140)
        self._live.timeout.connect(self._apply_live)
        self._pending: dict = {}
        self.trace = None
        self.follow = True
        self.concept = "machine_learning"
        self.param_widgets: dict = {}
        self.player = Player(self)
        self.player.speed_i = int(self.s.get("speed_i", 3))
        self.player.loop = bool(self.s.get("loop", False))
        self.popup = ConceptPopup(self)
        self.popup.more.connect(self._more)

        self.setWindowTitle(f"mindz {__version__}")
        scr = QApplication.primaryScreen()
        if scr is not None:
            g = scr.availableGeometry()
            self.resize(min(1920, int(g.width() * 0.94)), min(1120, int(g.height() * 0.92)))
        else:
            self.resize(1640, 960)
        self.setMinimumSize(1200, 760)
        self._build()
        self._build_menu()
        self.player.frameChanged.connect(self._on_frame)
        self.player.indexChanged.connect(self._on_index)
        self.player.stateChanged.connect(self._on_state)
        self.apply_theme()
        self.retranslate()
        self.select_topic(self.topic)
        QTimer.singleShot(2500, self.auto_check_updates)

    # ================================================================== layout
    def _build(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        h = QHBoxLayout(root)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        # ---------------- left: topics, settings, concepts
        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(292)
        outer = QVBoxLayout(self.sidebar)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("sideInner")
        sl = QVBoxLayout(inner)
        sl.setContentsMargins(14, 14, 18, 14)
        sl.setSpacing(4)
        scroll.setWidget(inner)
        outer.addWidget(scroll)
        self.logo = Logo()
        sl.addWidget(self.logo)
        sl.addSpacing(4)
        self.cards = {}
        self.chapter_labels = {}
        grp = QButtonGroup(self)
        for ch, keys in topics.CHAPTERS:
            lab = eyebrow()
            self.chapter_labels[ch] = lab
            sl.addSpacing(6)
            sl.addWidget(lab)
            for k in keys:
                c = TopicCard(k, "", "")
                c.clicked.connect(lambda _=False, k=k: self.select_topic(k))
                grp.addButton(c)
                self.cards[k] = c
                sl.addWidget(c)
        sl.addSpacing(12)
        self.lbl_params = eyebrow()
        sl.addWidget(self.lbl_params)
        self.params_box = QWidget()
        self.params_lay = QFormLayout(self.params_box)
        self.params_lay.setContentsMargins(0, 4, 0, 0)
        self.params_lay.setHorizontalSpacing(10)
        self.params_lay.setVerticalSpacing(8)
        self.params_lay.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        sl.addWidget(self.params_box)
        sl.addSpacing(12)
        self._build_data_box(sl)
        sl.addSpacing(12)
        self.lbl_concepts = eyebrow()
        sl.addWidget(self.lbl_concepts)
        self.concepts = QListWidget()
        self.concepts.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.concepts.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.concepts.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.concepts.setMinimumHeight(240)
        self.concepts.itemClicked.connect(lambda it: self.show_concept(it.data(Qt.ItemDataRole.UserRole), pin=True))
        sl.addWidget(self.concepts, 1)
        h.addWidget(self.sidebar)

        # ---------------- centre: header, stage, transport
        centre = QWidget()
        cl = QVBoxLayout(centre)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)
        head = QFrame()
        hl = QHBoxLayout(head)
        hl.setContentsMargins(28, 18, 28, 6)
        self.phase_title = QLabel()
        self.phase_title.setObjectName("phaseTitle")
        self.t_chip = QLabel()
        self.t_chip.setObjectName("chip")
        self.counter = QLabel()
        self.counter.setObjectName("counter")
        hl.addWidget(self.phase_title)
        hl.addSpacing(10)
        hl.addWidget(self.t_chip, 0, Qt.AlignmentFlag.AlignVCenter)
        hl.addStretch(1)
        self.hint = QLabel()
        self.hint.setObjectName("muted")
        hl.addWidget(self.hint)
        hl.addSpacing(16)
        hl.addWidget(self.counter)
        cl.addWidget(head)
        self.stage = QStackedWidget()
        self.views = {"linreg": LinRegView(), "kmeans": KMeansView(), "mlp": MLPView(), "tokens": TokensView(),
                      "attention": AttentionView(), "sampling": SamplingView(), "logreg": LogRegView(),
                      "overfit": OverfitView(), "knn": KNNView(), "tree": TreeView(), "conv": ConvView(),
                      "embed": EmbedView(), "block": BlockView(), "learnattn": LearnAttnView(), "beam": BeamView(),
                      "qlearn": QLearnView(), "diffusion": DiffusionView()}
        for v in self.views.values():
            v.clicked.connect(self._canvas_click)
            v.dataEdited.connect(self._canvas_data)
            self.stage.addWidget(v)
        cl.addWidget(self.stage, 1)

        tr = QFrame()
        tr.setObjectName("transport")
        tl = QVBoxLayout(tr)
        tl.setContentsMargins(24, 8, 24, 12)
        tl.setSpacing(4)
        self.timeline = Timeline()
        self.timeline.seek.connect(lambda i: (self.player.pause(), self.player.seek(i, animate=True)))
        tl.addWidget(self.timeline)
        row = QHBoxLayout()
        row.setSpacing(6)
        self.b_first = self._ibtn("first", self.player.first)
        self.b_prev = self._ibtn("prev", lambda: self.player.step(-1))
        self.b_play = QPushButton()
        self.b_play.setObjectName("play")
        self.b_play.setFixedSize(44, 44)
        self.b_play.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.b_play.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_play.clicked.connect(self.player.toggle)
        self.b_next = self._ibtn("next", lambda: self.player.step(1))
        self.b_last = self._ibtn("last", self.player.last)
        self.b_loop = self._ibtn("loop", self._toggle_loop)
        self.b_loop.setCheckable(True)
        self.b_loop.setChecked(self.player.loop)
        for b in (self.b_first, self.b_prev, self.b_play, self.b_next, self.b_last):
            row.addWidget(b)
        row.addSpacing(10)
        row.addWidget(self.b_loop)
        row.addStretch(1)
        self.lbl_speed = QLabel()
        self.lbl_speed.setObjectName("muted")
        row.addWidget(self.lbl_speed)
        self.b_slow, self.b_fast = QPushButton("−"), QPushButton("+")
        self.speed_val = QLabel()
        self.speed_val.setObjectName("chip")
        self.speed_val.setMinimumWidth(54)
        self.speed_val.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for b, fn in ((self.b_slow, self._slower), (self.b_fast, self._faster)):
            b.setFixedSize(32, 32)
            b.setObjectName("speedBtn")
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.clicked.connect(fn)
        row.addWidget(self.b_slow)
        row.addWidget(self.speed_val)
        row.addWidget(self.b_fast)
        tl.addLayout(row)
        cl.addWidget(tr)
        h.addWidget(centre, 1)

        # ---------------- right: explanation and lesson tabs
        self.explain = QFrame()
        self.explain.setObjectName("explain")
        self.explain.setFixedWidth(372)
        el = QVBoxLayout(self.explain)
        el.setContentsMargins(18, 14, 18, 14)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("rightTabs")
        el.addWidget(self.tabs)
        page = QWidget()
        pl = QVBoxLayout(page)
        pl.setContentsMargins(0, 10, 0, 0)
        pl.setSpacing(10)
        self.lbl_now = eyebrow()
        pl.addWidget(self.lbl_now)
        card = QFrame()
        card.setObjectName("card")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(16, 14, 16, 14)
        cv.setSpacing(10)
        self.now_text = QLabel()
        self.now_text.setWordWrap(True)
        self.now_text.setTextFormat(Qt.TextFormat.RichText)
        self.now_text.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        self.lbl_formula = eyebrow()
        self.formula = QLabel()
        self.formula.setObjectName("formula")
        self.formula.setWordWrap(True)
        self.formula.setTextFormat(Qt.TextFormat.PlainText)
        self.formula.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        cv.addWidget(self.now_text)
        cv.addWidget(self.lbl_formula)
        cv.addWidget(self.formula)
        pl.addWidget(card)
        pl.addSpacing(6)
        erow = QHBoxLayout()
        self.lbl_explain = eyebrow()
        erow.addWidget(self.lbl_explain)
        erow.addStretch(1)
        self.level_btns = {}
        lg = QButtonGroup(self)
        for k, name in zip(glossary.LEVELS, ("segL", "seg", "segR")):
            b = QPushButton()
            b.setObjectName(name)
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=k: self.set_level(k))
            lg.addButton(b)
            erow.addWidget(b)
            self.level_btns[k] = b
        self.level_btns[self.s["level"] if self.s["level"] in glossary.LEVELS else "simple"].setChecked(True)
        pl.addLayout(erow)
        self.browser = QTextBrowser()
        self.browser.setOpenLinks(False)
        self.browser.anchorClicked.connect(lambda url: self.show_concept(url.toString().split(":", 1)[-1], pin=True))
        pl.addWidget(self.browser, 1)
        self.b_follow = QPushButton()
        self.b_follow.setObjectName("link")
        self.b_follow.setCursor(Qt.CursorShape.PointingHandCursor)
        self.b_follow.clicked.connect(self._follow_again)
        pl.addWidget(self.b_follow, 0, Qt.AlignmentFlag.AlignLeft)
        self.tabs.addTab(page, "")
        self.lesson = LessonPanel()
        self.lesson.go.connect(self._go_phase)
        self.tabs.addTab(self.lesson, "")
        h.addWidget(self.explain)
        self.sidebar.setVisible(bool(self.s["show_left"]))
        self.explain.setVisible(bool(self.s["show_right"]))

    def _ibtn(self, kind: str, fn) -> QPushButton:
        b = QPushButton()
        b.setObjectName("icon")
        b.setFixedSize(38, 38)
        b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        b.setCursor(Qt.CursorShape.PointingHandCursor)
        b.setProperty("kind", kind)
        b.clicked.connect(fn)
        return b

    # ================================================================== topic settings
    def params(self, topic: str | None = None) -> dict:
        topic = topic or self.topic
        out = topics.defaults(topic)
        out.update({k: v for k, v in (self.s["params"].get(topic) or {}).items() if k in out})
        return out

    def _set_param(self, key: str, value) -> None:
        self.s["params"].setdefault(self.topic, {})[key] = value
        self.s.save()
        self.rebuild()

    def _choice_label(self, key: str, v) -> str:
        prefix = {"dataset": "ds_", "image": "img_", "kernel": "k_", "shape": "shape_", "method": "m_"}
        if key in prefix:
            return ui(self.lang, prefix[key] + v)
        if key in ("top_k", "top_p", "lam") and v == 0:
            return ui(self.lang, "topk_off")
        return f"{v:g}" if isinstance(v, float) else str(v)

    def _build_params(self) -> None:
        while self.params_lay.rowCount():
            self.params_lay.removeRow(0)
        self.param_widgets = {}
        vals = self.params()
        L = self.lang
        for key, (kind, spec, _default) in topics.PARAMS[self.topic].items():
            label = QLabel(ui(L, "p_" + key))
            label.setObjectName("muted")
            if kind == "choice" and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in spec):
                w = self._slider_choice(key, spec, vals[key])
            elif kind == "choice":
                w = QComboBox()
                for v in spec:
                    w.addItem(self._choice_label(key, v), v)
                idx = max(0, spec.index(vals[key]) if vals[key] in spec else 0)
                w.setCurrentIndex(idx)
                w.currentIndexChanged.connect(lambda i, k=key, w=w: self._set_param(k, w.itemData(i)))
            elif kind == "int" and spec[1] - spec[0] <= 160:
                w = self._slider_int(key, spec, int(vals[key]))
            elif kind == "int":
                w = QSpinBox()
                w.setRange(*spec)
                w.setValue(int(vals[key]))
                w.setKeyboardTracking(False)
                w.valueChanged.connect(lambda v, k=key: self._set_param(k, int(v)))
            elif kind == "bool":
                w = QCheckBox()
                w.setChecked(bool(vals[key]))
                w.toggled.connect(lambda on, k=key: self._set_param(k, bool(on)))
            elif kind in ("start", "beamstart", "word"):
                w = QComboBox()
                LL = L if L in lexicon.STARTS else "en"
                if kind == "start":
                    items = lexicon.STARTS[LL]
                elif kind == "beamstart":
                    items = lexicon.BEAM_STARTS[LL]
                else:
                    from ..core.more_dl import cooccurrence, sentences
                    items = cooccurrence(sentences(LL, self.custom_data("embed")))[0]
                for v in items:
                    w.addItem(v, v)
                i = w.findData(vals[key])
                w.setCurrentIndex(max(0, i))
                w.currentIndexChanged.connect(lambda i, k=key, w=w: self._set_param(k, w.itemData(i)))
            else:   # text
                box = QWidget()
                v = QVBoxLayout(box)
                v.setContentsMargins(0, 0, 0, 0)
                v.setSpacing(6)
                edit = QLineEdit(vals[key])
                edit.setPlaceholderText(ui(L, "sentence_hint" if key == "sentence" else "text_hint"))
                edit.setToolTip(edit.placeholderText())
                edit.returnPressed.connect(lambda k=key, e=edit: self._set_param(k, e.text().strip()))
                presets = QComboBox()
                presets.addItem(ui(L, "presets") + " …", "")
                for t in TEXT_PRESETS[self.topic].get(L, TEXT_PRESETS[self.topic]["en"]):
                    presets.addItem(t if len(t) < 34 else t[:32] + "…", t)

                def pick(i, k=key, e=edit, c=presets):
                    t = c.itemData(i)
                    if t:
                        e.setText(t)
                        self._set_param(k, t)
                presets.activated.connect(pick)
                v.addWidget(edit)
                v.addWidget(presets)
                self.params_lay.addRow(label)
                self.params_lay.addRow(box)
                self.param_widgets[key] = edit
                continue
            w.setFocusPolicy(Qt.FocusPolicy.StrongFocus if kind != "choice" else Qt.FocusPolicy.ClickFocus)
            if isinstance(w, QWidget) and w.property("slider"):
                self.params_lay.addRow(label)
                self.params_lay.addRow(w)
                self.param_widgets[key] = w
                continue
            self.params_lay.addRow(label, w)
            self.param_widgets[key] = w
        reset = QPushButton(ui(L, "reset_params"))
        reset.setObjectName("link")
        reset.setCursor(Qt.CursorShape.PointingHandCursor)
        reset.clicked.connect(self.reset_params)
        self.params_lay.addRow(reset)

    # ---------------- sliders: the run is recomputed while you drag (or when you let go)
    def _slider_row(self, key: str, slider: QSlider, text: str) -> QWidget:
        box = QWidget()
        box.setProperty("slider", True)
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        lab = QLabel(text)
        lab.setObjectName("sliderVal")
        lab.setMinimumWidth(52)
        lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.setOrientation(Qt.Orientation.Horizontal)
        slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        h.addWidget(slider, 1)
        h.addWidget(lab)
        box.value_label = lab
        box.slider = slider
        return box

    def _slider_int(self, key: str, spec, value: int) -> QWidget:
        s = QSlider()
        s.setRange(*spec)
        s.setValue(value)
        s.setPageStep(max(1, (spec[1] - spec[0]) // 10))
        box = self._slider_row(key, s, str(value))
        s.valueChanged.connect(lambda v, k=key, b=box: (b.value_label.setText(str(v)), self._live_param(k, int(v))))
        s.sliderReleased.connect(lambda k=key, s=s: self._commit_param(k, int(s.value())))
        return box

    def _slider_choice(self, key: str, spec, value) -> QWidget:
        s = QSlider()
        s.setRange(0, len(spec) - 1)
        s.setPageStep(1)
        s.setTickPosition(QSlider.TickPosition.TicksBelow)
        s.setTickInterval(1)
        i = spec.index(value) if value in spec else 0
        s.setValue(i)
        box = self._slider_row(key, s, self._choice_label(key, spec[i]))
        s.valueChanged.connect(lambda j, k=key, b=box, sp=spec: (b.value_label.setText(self._choice_label(k, sp[j])),
                                                                 self._live_param(k, sp[j])))
        s.sliderReleased.connect(lambda k=key, s=s, sp=spec: self._commit_param(k, sp[s.value()]))
        return box

    def _live_param(self, key: str, value) -> None:
        self._pending[key] = value
        slider = self.param_widgets.get(key)
        dragging = slider is not None and hasattr(slider, "slider") and slider.slider.isSliderDown()
        if dragging and not self.s.get("live_params", True):
            return
        self._live.start()

    def _apply_live(self) -> None:
        if not self._pending:
            return
        self.s["params"].setdefault(self.topic, {}).update(self._pending)
        self._pending = {}
        self.s.save()
        self.rebuild(keep_index=True, quiet=True)

    def _commit_param(self, key: str, value) -> None:
        self._pending[key] = value
        self._live.stop()
        self._apply_live()

    def reset_params(self) -> None:
        self.s["params"].pop(self.topic, None)
        self.s.save()
        self._build_params()
        self.rebuild()

    # ================================================================== menu
    def _act(self, menu, text, fn, shortcut=None, checkable=False, checked=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
            a.setShortcutContext(Qt.ShortcutContext.ApplicationShortcut)
        a.setCheckable(checkable)
        if checkable:
            a.setChecked(checked)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def _build_menu(self) -> None:
        mb = self.menuBar()
        mb.clear()
        L = self.lang
        pts = userdata.KIND.get(self.topic) in ("xy", "pts", "cls")

        m = mb.addMenu(ui(L, "menu_file"))
        self._act(m, ui(L, "new_session"), self.new_session, "Ctrl+N")
        self._act(m, ui(L, "open_session") + "…", self.open_session, "Ctrl+O")
        rm = m.addMenu(ui(L, "recent"))
        self._fill_recent(rm)
        self._act(m, ui(L, "save_session"), self.save_session, "Ctrl+S")
        self._act(m, ui(L, "save_session_as") + "…", lambda: self.save_session(True), "Ctrl+Shift+S")
        m.addSeparator()
        self._act(m, ui(L, "data_import") + "…", self.import_data, "Ctrl+I")
        em = m.addMenu(ui(L, "export"))
        self._act(em, ui(L, "export_pdf") + "…", self.export_pdf, "Ctrl+P")
        em.addSeparator()
        self._act(em, ui(L, "export_png") + "…", self.export_png, "Ctrl+Shift+E")
        self._act(em, ui(L, "export_svg") + "…", self.export_svg)
        em.addSeparator()
        self._act(em, ui(L, "export_gif") + "…", self.export_gif)
        self._act(em, ui(L, "export_mp4") + "…", self.export_mp4)
        em.addSeparator()
        self._act(em, ui(L, "export_data") + "…", self.export_data)
        m.addSeparator()
        self._act(m, ui(L, "settings"), self.open_settings, "Ctrl+,")
        m.addSeparator()
        self._act(m, ui(L, "quit"), self.close, "Ctrl+Q")

        m = mb.addMenu(ui(L, "menu_view"))
        tm = m.addMenu(ui(L, "theme"))
        g = QActionGroup(self)
        for k in THEME_ORDER:
            g.addAction(self._act(tm, ui(L, "theme_" + k), lambda _=False, k=k: self.set_theme(k), checkable=True,
                                  checked=self.pal.name == k))
        lm = m.addMenu(ui(L, "language"))
        g2 = QActionGroup(self)
        for k in LANGS:
            g2.addAction(self._act(lm, lang_name(k), lambda _=False, k=k: self.set_lang(k), checkable=True,
                                   checked=self.lang == k))
        zm = m.addMenu(ui(L, "text_size"))
        for pct in (90, 100, 110, 125, 140):
            self._act(zm, f"{pct} %", lambda _=False, v=pct: self._set_scale(v / 100), checkable=True,
                      checked=abs(float(self.s.get("ui_scale", 1.0)) * 100 - pct) < 1)
        m.addSeparator()
        self._act(m, ui(L, "show_left"), lambda on: self._panel("show_left", self.sidebar, on), "Ctrl+B", True,
                  self.sidebar.isVisible())
        self._act(m, ui(L, "show_right"), lambda on: self._panel("show_right", self.explain, on), "Ctrl+E", True,
                  self.explain.isVisible())
        self._act(m, ui(L, "fullscreen"), self._fullscreen, "F11", True, self.isFullScreen())

        m = mb.addMenu(ui(L, "menu_play"))
        self._act(m, ui(L, "play_pause"), self.player.toggle, "Space")
        self._act(m, ui(L, "step_fwd"), lambda: self.player.step(1), "Right")
        self._act(m, ui(L, "step_back"), lambda: self.player.step(-1), "Left")
        self._act(m, ui(L, "to_start"), self.player.first, "Home")
        self._act(m, ui(L, "to_end"), self.player.last, "End")
        m.addSeparator()
        self._act(m, ui(L, "faster"), self._faster, "+")
        self._act(m, ui(L, "slower"), self._slower, "-")
        self.act_loop = self._act(m, ui(L, "loop"), lambda on: self._toggle_loop(on), "L", True, self.player.loop)
        self._act(m, ui(L, "autoplay"), lambda on: self._set_flag("autoplay", on), None, True,
                  bool(self.s.get("autoplay")))

        m = mb.addMenu(ui(L, "menu_topic"))
        g3 = QActionGroup(self)
        for ch, keys in topics.CHAPTERS:
            sub = m.addMenu(ui(L, "mch_" + ch))
            for k in keys:
                n = topics.TOPICS.index(k) + 1
                g3.addAction(self._act(sub, f"{ui(L, k)} — {ui(L, k + '_sub')}", lambda _=False, k=k: self.select_topic(k),
                                       str(n) if n <= 9 else None, True, self.topic == k))
        m.addSeparator()
        self._act(m, ui(L, "prev_topic"), lambda: self._step_topic(-1), "Ctrl+PgUp")
        self._act(m, ui(L, "next_topic"), lambda: self._step_topic(1), "Ctrl+PgDown")
        self._act(m, ui(L, "reset_params"), self.reset_params, "Ctrl+R")

        m = mb.addMenu(ui(L, "menu_data"))
        self.act_edit = self._act(m, ui(L, "data_edit"), lambda on: self.set_edit_mode(on), "Ctrl+D", True,
                                  bool(self.editing))
        self.act_edit.setEnabled(pts)
        kind = userdata.KIND.get(self.topic)
        a = self._act(m, {"img": ui(L, "data_draw"), "text": ui(L, "data_text"), "corpus": ui(L, "data_text")}
                      .get(kind, ui(L, "data_table")) + "…", self.open_data_editor, "Ctrl+T")
        a.setEnabled(kind is not None)
        a = self._act(m, ui(L, "data_import") + "…", self.import_data)
        a.setEnabled(kind is not None)
        a = self._act(m, ui(L, "export_data") + "…", self.export_data)
        a.setEnabled(kind is not None)
        m.addSeparator()
        a = self._act(m, ui(L, "data_builtin_btn"), self.use_builtin_data)
        a.setEnabled(bool(self.custom_data()))

        m = mb.addMenu(ui(L, "menu_learn"))
        self._act(m, ui(L, "lesson"), lambda: (self._panel("show_right", self.explain, True),
                                                self.tabs.setCurrentIndex(1)), "Ctrl+L")
        m.addSeparator()
        for n, k in enumerate(glossary.LEVELS, 1):
            self._act(m, ui(L, "level_" + k), lambda _=False, k=k: self.set_level(k), f"F{n}")

        m = mb.addMenu(ui(L, "menu_help"))
        self._act(m, ui(L, "shortcuts"), self._shortcuts, "Ctrl+/")
        m.addSeparator()
        self._act(m, ui(L, "check_updates"), lambda: self.check_updates(False))
        self._act(m, ui(L, "upd_install"), self.install_update)
        self._act(m, ui(L, "release_notes"), lambda: self.open_url(RELEASES))
        self._act(m, ui(L, "report_issue"), lambda: self.open_url(ISSUES))
        m.addSeparator()
        self._act(m, ui(L, "about"), self._about)

    def _set_flag(self, key: str, on) -> None:
        self.s[key] = bool(on)
        self.s.save()

    def _set_scale(self, v: float) -> None:
        self.s["ui_scale"] = v
        self.s.save()
        self._apply_fonts()
        self.apply_theme()
        self._build_menu()
        self.retranslate()

    def _fullscreen(self, on) -> None:
        self.showFullScreen() if on else self.showNormal()

    def _step_topic(self, d: int) -> None:
        i = (topics.TOPICS.index(self.topic) + d) % len(topics.TOPICS)
        self.select_topic(topics.TOPICS[i])

    # ================================================================== theme / fonts / language
    def _apply_fonts(self) -> None:
        theme.set_fonts(self.s.get("ui_font") or theme.BUNDLED_UI, self.s.get("mono_font") or theme.BUNDLED_MONO,
                        float(self.s.get("ui_scale", 1.0)), float(self.s.get("diagram_scale", 1.0)))
        app = QApplication.instance()
        if app is not None:
            f = QFont(theme.UI_FONT)
            f.setPointSizeF(10 * theme.UI_SCALE)
            app.setFont(f)

    def apply_theme(self) -> None:
        self.setStyleSheet(stylesheet(self.pal) + self._extra_qss())
        for w in [self.logo, self.timeline, *self.cards.values(), *self.views.values()]:
            if hasattr(w, "set_palette"):
                w.set_palette(self.pal)
            else:
                w.pal = self.pal
                w.update()
        for b in (self.b_first, self.b_prev, self.b_next, self.b_last, self.b_loop):
            b.setIcon(icon(b.property("kind"), self.pal.text))
        self._on_state(self.player.playing)

    def _extra_qss(self) -> str:
        h = self.pal.hex
        k = theme.UI_SCALE
        return f"""
QWidget#sideInner {{ background: {h['surface']}; }}
QLineEdit {{ background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 6px 9px;
            font-family: "{theme.MONO_FONT}"; font-size: {10.5 * k:.1f}pt; }}
QLineEdit:focus {{ border-color: {h['accent']}; }}
QCheckBox {{ color: {h['muted']}; spacing: 8px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border-radius: 4px; border: 1px solid {h['line2']}; background: {h['bg']}; }}
QCheckBox::indicator:checked {{ background: {h['accent']}; border-color: {h['accent']}; }}
QRadioButton {{ color: {h['text']}; spacing: 8px; padding: 3px 0; }}
QRadioButton::indicator {{ width: 14px; height: 14px; border-radius: 8px; border: 2px solid {h['line2']}; background: {h['bg']}; }}
QRadioButton::indicator:checked {{ border-color: {h['accent']}; background: {h['accent']}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {h['muted']}; padding: 7px 14px; border: none;
               border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {h['text']}; border-bottom: 2px solid {h['accent']}; }}
QLabel#lessonTitle {{ font-family: "{theme.DISPLAY_FONT}"; font-size: {15 * k:.1f}pt; font-weight: 600; }}
QPushButton#primary {{ background: {h['accent']}; color: {h['accent_text']}; border-color: {h['accent']}; }}
QDialog {{ background: {h['surface']}; }}
QTabWidget QWidget {{ background: transparent; }}
QScrollArea {{ background: transparent; }}
QPushButton#dataBtn {{ padding: 6px 8px; border-radius: 8px; font-size: {9.5 * k:.1f}pt; }}
QPushButton#dataBtn:checked {{ background: {h['accent']}; color: {h['accent_text']}; border-color: {h['accent']}; }}
QPushButton#dataBtn:disabled {{ color: {h['faint']}; }}
QLabel#sliderVal {{ font-family: "{theme.MONO_FONT}"; color: {h['text']}; background: {h['bg']};
                   border: 1px solid {h['line']}; border-radius: 6px; padding: 2px 6px; }}
QSlider::groove:horizontal {{ height: 4px; background: {h['line']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {h['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {h['text']}; border: 3px solid {h['accent']}; width: 12px; height: 12px;
                             margin: -7px 0; border-radius: 9px; }}
QSlider::handle:horizontal:hover {{ background: {h['accent']}; }}
QStatusBar {{ background: {h['surface']}; color: {h['muted']}; }}
QProgressDialog {{ background: {h['surface']}; }}
QTableWidget {{ background: {h['bg']}; gridline-color: {h['line']}; border: 1px solid {h['line']}; border-radius: 8px; }}
QHeaderView::section {{ background: {h['surface2']}; color: {h['muted']}; border: none; padding: 5px; }}
QPlainTextEdit {{ background: {h['bg']}; border: 1px solid {h['line']}; border-radius: 8px; padding: 6px;
                 font-family: "{theme.MONO_FONT}"; }}
"""

    def set_theme(self, name: str) -> None:
        self.pal = Palette(name)
        self.s["theme"] = name
        self.s.save()
        self.apply_theme()
        self._refresh_text()

    def set_lang(self, lang: str) -> None:
        self.lang = lang
        self.s["lang"] = lang
        self.s.save()
        self.retranslate()
        self._build_menu()
        self.rebuild(keep_index=True)

    def retranslate(self) -> None:
        L = self.lang
        QApplication.setLayoutDirection(Qt.LayoutDirection.RightToLeft if is_rtl(L) else Qt.LayoutDirection.LeftToRight)
        self.logo.tagline = ui(L, "app_tagline")
        self.logo.update()
        for ch, lab in self.chapter_labels.items():
            lab.setText(ui(L, "ch_" + ch))
        for k, c in self.cards.items():
            c.title = ui(L, k)
            c.sub = ui(L, k + "_sub")
            c.update()
        self.lbl_params.setText(ui(L, "params"))
        self.lbl_concepts.setText(ui(L, "concepts"))
        self.lbl_now.setText(ui(L, "now"))
        self.lbl_formula.setText(ui(L, "formula"))
        self.lbl_explain.setText(ui(L, "explain"))
        for k, b in self.level_btns.items():
            b.setText(ui(L, "level_" + k))
        self.tabs.setTabText(0, ui(L, "tab_explain"))
        self.tabs.setTabText(1, ui(L, "tab_lesson"))
        self.lbl_speed.setText(ui(L, "speed"))
        self.hint.setText(ui(L, "click_hint"))
        self.b_follow.setText("↺  " + ui(L, "follow"))
        for v in self.views.values():
            v.set_lang(L)
        self.lesson.load(self.topic, L)
        self._build_params()
        self._fill_concepts()
        if hasattr(self, "data_box"):
            self._refresh_data_box()
        if self.trace is not None:
            self.timeline.set_trace(self.trace, self._titles())
        self._refresh_text()

    # ================================================================== topic / trace
    def select_topic(self, key: str) -> None:
        self.topic = key
        self.cards[key].setChecked(True)
        self.s["topic"] = key
        self.s.save()
        self.stage.setCurrentWidget(self.views[key])
        self.follow = True
        was_editing = self.editing
        self.set_edit_mode(False)
        self._build_params()
        self._fill_concepts()
        self.lesson.load(key, self.lang)
        self.rebuild()
        if was_editing and userdata.KIND.get(key) in ("xy", "pts", "cls"):
            self.set_edit_mode(True)
        self._refresh_data_box()
        self._build_menu()
        if self.s.get("autoplay") and not self.editing:
            self.player.play()

    def rebuild(self, keep_index: bool = False, quiet: bool = False) -> None:
        if not quiet:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        data = self.custom_data()
        if self.topic == "diffusion" and self.params().get("shape") == "images":
            data = None
        try:
            self.trace = topics.build(self.topic, lang=self.lang, data=data, **self.params())
        except Exception as e:  # noqa: BLE001 - bad own data must not take the window down
            if data is None:
                raise
            self.statusBar().showMessage(f"{ui(self.lang, 'data_bad_file')} {e}", 6000)
            (self.s.get("data") or {}).pop(self.topic, None)
            self.trace = topics.build(self.topic, lang=self.lang, **self.params())
        finally:
            if not quiet:
                QApplication.restoreOverrideCursor()
        idx = min(self.player.index, len(self.trace) - 1) if keep_index else 0
        view = self.views[self.topic]
        view.set_trace(self.trace)
        self.timeline.set_trace(self.trace, self._titles())
        self.player.load(len(self.trace))
        if keep_index:
            self.player.seek(idx, animate=False)

    def _titles(self) -> list[str]:
        return [_plain(phase(self.lang, fr.phase, **fr.extra)[0]) for fr in self.trace.frames]

    def _fill_concepts(self) -> None:
        self.concepts.clear()
        for k in TOPIC_CONCEPTS[self.topic]:
            it = QListWidgetItem(_plain(glossary.get(k, self.lang)["title"]))
            it.setData(Qt.ItemDataRole.UserRole, k)
            self.concepts.addItem(it)

    def _go_phase(self, ph: str) -> None:
        if self.trace is None:
            return
        for i, fr in enumerate(self.trace.frames):
            if fr.phase == ph:
                self.player.pause()
                self.player.seek(i, animate=True)
                return

    # ================================================================== playback → UI
    def _on_frame(self, i: int, progress: float) -> None:
        self.views[self.topic].set_frame(i, progress)
        self.timeline.set_index(i, progress)

    def _on_index(self, i: int) -> None:
        self._refresh_text()

    def _on_state(self, playing: bool) -> None:
        self.b_play.setIcon(icon("pause" if playing else "play", self.pal.accent_text, 24))
        self.speed_val.setText(f"{SPEEDS[self.player.speed_i]:g}×")

    def _chapter(self) -> str:
        for ch, keys in topics.CHAPTERS:
            if self.topic in keys:
                return ui(self.lang, "ch_" + ch)
        return ""

    def _refresh_text(self) -> None:
        if self.trace is None:
            return
        fr = self.trace[self.player.index]
        title, body = phase(self.lang, fr.phase, **fr.extra)
        self.phase_title.setText(_plain(title))
        self.counter.setText(f"{ui(self.lang, 'step')} {self.player.index + 1} / {len(self.trace)}")
        self.t_chip.setText(self._chapter())
        self.now_text.setText(f"<div style='line-height:145%'>{body}</div>")
        self.formula.setText(fr.formula)
        self._fit_labels()
        if self.follow:
            self.show_concept(fr.concept, pin=False)
        self.b_follow.setVisible(not self.follow)

    def _fit_labels(self) -> None:
        w = max(200, self.explain.width() - 36 - 32)
        for lab in (self.now_text, self.formula):
            lab.setMinimumHeight(lab.heightForWidth(w) + (0 if lab is self.now_text else 4))

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if hasattr(self, "now_text"):
            self._fit_labels()

    # ================================================================== explanations
    def set_level(self, level: str) -> None:
        self.s["level"] = level
        self.s.save()
        self.level_btns[level].setChecked(True)
        self.show_concept(self.concept, pin=not self.follow)

    def show_concept(self, key: str, pin: bool = False) -> None:
        if not key or key not in glossary.G:
            return
        self.concept = key
        if pin:
            self.follow = False
            self.b_follow.setVisible(True)
        level = self.s.get("level", "simple")
        g = glossary.get(key, self.lang)
        h = self.pal.hex
        body = g[level]
        if level == "math":
            body = (f"<div style=\"font-family:'{theme.MONO_FONT}'; font-size:{10.5 * theme.UI_SCALE:.1f}pt; "
                    f"line-height:175%; background:{h['bg']}; padding:10px;\">{body}</div>")
        rel = glossary.related(key)
        rel_html = ""
        if rel:
            links = " &nbsp;·&nbsp; ".join(
                f"<a href='concept:{r}' style='color:{h['accent']}; text-decoration:none'>"
                f"{_plain(glossary.get(r, self.lang)['title'])}</a>" for r in rel)
            rel_html = (f"<p style='margin-top:18px; color:{h['faint']}; font-size:{8 * theme.UI_SCALE:.1f}pt; "
                        f"letter-spacing:1px'>{ui(self.lang, 'related').upper()}</p><p style='line-height:160%'>{links}</p>")
        self.browser.setHtml(
            f"<div style='color:{h['text']}'>"
            f"<p style=\"font-family:'{theme.DISPLAY_FONT}'; font-size:{15 * theme.UI_SCALE:.1f}pt; font-weight:600; "
            f"margin:0 0 10px 0\">{g['title']}</p>"
            f"<div style='font-size:{10.5 * theme.UI_SCALE:.1f}pt; line-height:160%'>{body}</div>{rel_html}</div>")
        for i in range(self.concepts.count()):
            it = self.concepts.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == key:
                self.concepts.setCurrentItem(it)
                break
        else:
            self.concepts.clearSelection()

    def _canvas_click(self, concept: str, element: str, gpos: QPointF) -> None:
        self.tabs.setCurrentIndex(0)
        self.show_concept(concept, pin=True)
        self.popup.show_concept(concept, self.lang, gpos.toPoint(), self.pal)

    def _more(self, key: str) -> None:
        if not self.explain.isVisible():
            self._panel("show_right", self.explain, True)
        self.tabs.setCurrentIndex(0)
        self.set_level("detail")
        self.show_concept(key, pin=True)

    def _follow_again(self) -> None:
        self.follow = True
        self._refresh_text()

    # ================================================================== windows
    def open_settings(self) -> None:
        dlg = SettingsDialog(self.s, self.lang, self, self.latest_version)
        dlg.setStyleSheet(self.styleSheet())
        dlg.action.connect(lambda a: self.check_updates(False) if a == "check_updates" else self.install_update())

        def changed():
            self._apply_fonts()
            self.pal = Palette(self.s["theme"])
            self.player.speed_i = int(self.s.get("speed_i", 3))
            self.player.loop = bool(self.s.get("loop", False))
            self.b_loop.setChecked(self.player.loop)
            lv = self.s.get("level", "simple")
            if lv in self.level_btns:
                self.level_btns[lv].setChecked(True)
            self.apply_theme()
            dlg.setStyleSheet(self.styleSheet())
            if self.s["lang"] != self.lang:
                self.set_lang(self.s["lang"])
            else:
                self._build_menu()
                self.retranslate()
            for v in self.views.values():
                v.update()
        dlg.changed.connect(changed)
        dlg.exec()

    # ================================================================== misc actions
    def _panel(self, key, widget, on) -> None:
        widget.setVisible(bool(on))
        self.s[key] = bool(on)
        self.s.save()

    def _toggle_loop(self, on) -> None:
        self.player.loop = bool(on)
        self.b_loop.setChecked(self.player.loop)
        if hasattr(self, "act_loop"):
            self.act_loop.setChecked(self.player.loop)
        self.s["loop"] = self.player.loop
        self.s.save()

    def _faster(self) -> None:
        self.player.faster()
        self._speed_changed()

    def _slower(self) -> None:
        self.player.slower()
        self._speed_changed()

    def _speed_changed(self) -> None:
        self.speed_val.setText(f"{SPEEDS[self.player.speed_i]:g}×")
        self.s["speed_i"] = self.player.speed_i
        self.s.save()

    def _shortcuts(self) -> None:
        QMessageBox.information(self, ui(self.lang, "shortcuts"), ui(self.lang, "shortcuts_text"))

    def _about(self) -> None:
        QMessageBox.about(self, ui(self.lang, "about"), ui(self.lang, "about_text", v=__version__))

    def closeEvent(self, e) -> None:
        self.s.save()
        super().closeEvent(e)
