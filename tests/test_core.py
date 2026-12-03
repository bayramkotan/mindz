"""The recorded runs, their texts and the reference results shared with the npm and Rust packages."""
import json
import pathlib

import numpy as np
import pytest

from mindz.core import glossary, lessons, lexicon, topics
from mindz.core.i18n import LANGS, PHASES, UI, phase
from mindz.core.rng import Rng

ROOT = pathlib.Path(__file__).resolve().parents[1]
GOLDEN = json.loads((ROOT / "tests" / "golden.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("topic", topics.TOPICS)
@pytest.mark.parametrize("lang", list(LANGS))
def test_every_topic_builds_and_is_explained(topic, lang):
    tr = topics.build(topic, lang=lang)
    assert len(tr) >= 5
    for fr in tr.frames:
        assert fr.phase in PHASES[lang], fr.phase
        title, body = phase(lang, fr.phase, **fr.extra)
        assert title and body and "{" not in title + body
        assert fr.concept in glossary.G, fr.concept


def test_every_phase_and_ui_string_in_both_languages():
    assert set(PHASES["tr"]) == set(PHASES["en"])
    assert set(UI["tr"]) == set(UI["en"])


def test_glossary_complete_and_links_resolve():
    for key, entry in glossary.G.items():
        for lang in ("tr", "en"):
            for level in ("title", *glossary.LEVELS):
                assert entry[lang][level], (key, lang, level)
        for r in entry["related"]:
            assert r in glossary.G, (key, r)


def test_lessons_point_at_real_phases():
    for topic in topics.TOPICS:
        phases = {fr.phase for fr in topics.build(topic).frames}
        for lang in ("tr", "en"):
            steps, quiz = lessons.lesson(topic, lang)
            assert steps and quiz and 0 <= quiz["answer"] < len(quiz["options"])
            for st in steps:
                assert st["phase"] in phases, (topic, st["phase"])


def test_rng_and_linreg_match_golden():
    r = Rng(42)
    assert [r.next_u32() for _ in GOLDEN["rng42"]] == GOLDEN["rng42"]
    for c in GOLDEN["linreg"]:
        x, y = topics.linreg_data(c["params"]["seed"], c["params"]["noise"])
        assert np.allclose(x, c["x"], rtol=0, atol=1e-12) and np.allclose(y, c["y"], rtol=0, atol=1e-12)


def test_bpe_matches_golden():
    for c in GOLDEN["tokens"]:
        order, count, split, vocab, history = topics.bpe(c["params"]["text"], c["params"]["merges"], c["params"]["lang"])
        assert order == c["words"]
        assert [[a, b, n] for (a, b), n, *_ in history] == c["merges"]
        assert vocab == c["vocab"]


def test_gradient_descent_learns_and_large_rate_diverges():
    good = topics.build("linreg", lr=0.08, steps=60)
    w = good.frames[-1].values["w"]
    assert abs(w - good.meta["wopt"]) < 0.02
    bad = topics.build("linreg", lr=0.3, steps=60)
    assert bad.meta["diverged"] and bad.frames[-1].phase == "lr_diverged"


def test_kmeans_converges_and_never_raises_J():
    tr = topics.build("kmeans", k=3, seed=4)
    assert tr.frames[-1].phase == "km_done"
    js = [f.values["inertia"] for f in tr.frames if f.phase in ("km_assign", "km_update")]
    assert all(b <= a + 1e-9 for a, b in zip(js, js[1:]))


@pytest.mark.parametrize("dataset", ["xor", "circle", "moons", "spiral"])
def test_neural_network_learns(dataset):
    tr = topics.build("mlp", dataset=dataset, hidden=8, lr=3.0)
    assert tr.frames[-1].values["acc"] >= 0.95


def test_attention_rows_sum_to_one_and_causal_mask():
    tr = topics.build("attention", lang="en", sentence=lexicon.PRESETS["en"][0])
    A = tr.frames[-1].values["A"]
    assert np.allclose(A.sum(axis=1), 1)
    words = tr.meta["words"]
    assert words[int(np.argmax(A[words.index("it")]))] == "cat"
    c = topics.build("attention", lang="en", causal=True).frames[-1].values["A"]
    assert np.allclose(np.triu(c, 1), 0)


def test_turkish_lowercase():
    assert topics.lower("KEDİLER IŞIK", "tr") == "kediler ışık"
    assert topics.lower("KEDİ", "en") == "kedi"


def test_sampling_temperature_and_top_k():
    tr = topics.build("sampling", lang="en", temperature=0.5, top_k=3, seed=1)
    soft = [f for f in tr.frames if f.phase == "sp_softmax"]
    assert soft and all(abs(f.values["probs"].sum() + f.values["rest"] - 1) < 1e-9 for f in soft)
    kept = [f for f in tr.frames if f.phase == "sp_topk"]
    assert kept and all(np.count_nonzero(f.values["kept"]) <= 3 for f in kept)
    assert tr.frames[-1].phase == "sp_done"
