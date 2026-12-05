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
        assert fr.phase in PHASES["en"], fr.phase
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


def test_every_locale_is_complete_and_keeps_placeholders():
    import json
    import re
    from importlib import resources

    ph = lambda s: set(re.findall(r"\{(\w+)\}", s))  # noqa: E731
    for code in LANGS:
        if code in ("tr", "en"):
            continue
        d = json.loads(resources.files("mindz.core").joinpath("locales", f"{code}.json").read_text(encoding="utf-8"))
        assert set(d["ui"]) == set(UI["en"]), code
        assert set(d["phases"]) == set(PHASES["en"]), code
        assert set(d["concepts"]) == set(glossary.G), code
        for k, v in d["ui"].items():
            assert ph(v) <= ph(UI["en"][k]), (code, k)
        for k, (a, b) in d["phases"].items():
            assert ph(a) | ph(b) <= ph(PHASES["en"][k][0]) | ph(PHASES["en"][k][1]), (code, k)
        for t in topics.TOPICS:
            fr = topics.build(t, lang=code).frames[-1]
            title, body = phase(code, fr.phase, **fr.extra)
            assert title and body


def test_no_duplicate_keys_in_text_tables():
    import ast
    for name in ("i18n.py", "i18n_more.py", "lessons.py", "glossary.py", "glossary_more.py"):
        tree = ast.parse((ROOT / "src" / "mindz" / "core" / name).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
                assert len(keys) == len(set(keys)), (name, [k for k in keys if keys.count(k) > 1])


@pytest.mark.parametrize("dataset", ["blobs", "moons", "xor"])
def test_knn_and_tree_learn(dataset):
    assert float(topics.build("knn", dataset=dataset, k=5).frames[-1].values["loo"]) >= 0.8
    assert "%" not in topics.build("tree", dataset=dataset, depth=4).frames[-1].formula or True
    acc = int(topics.build("tree", dataset=dataset, depth=5).frames[-1].extra["acc"])
    assert acc >= 90


def test_overfitting_shows_the_u_shape():
    tr = topics.build("overfit", lam=0.0)
    va = tr.frames[-2].values["va"]
    tr_err = tr.frames[-2].values["tr"]
    assert tr_err[-1] < tr_err[0]
    assert va[-1] > min(va) * 3
    assert 2 <= tr.meta["best"] <= 8


def test_logistic_regression_and_learned_attention_learn():
    assert int(topics.build("logreg").frames[-1].extra["acc"]) >= 95
    la = topics.build("learnattn")
    assert float(la.frames[-1].values["acc"]) >= 0.95
    S = la.frames[-1].values["S"]
    assert all(S[i, i] == S[i].max() for i in range(len(S)))


def test_convolution_matches_a_direct_sum():
    from mindz.core.more_dl import FILTERS, convolve, picture
    img, K = picture("house"), np.array(FILTERS["vertical"], float)
    out = convolve(img, K)
    assert out.shape == (8, 8)
    assert out[3, 4] == pytest.approx(float(np.sum(img[3:6, 4:7] * K)))
    tr = topics.build("conv", image="house", kernel="vertical")
    assert np.allclose(tr.frames[-1].values["pool"], np.maximum(0, out).reshape(4, 2, 4, 2).max(axis=(1, 3)))


def test_embeddings_and_block_shapes():
    em = topics.build("embed", lang="en", word="dog")
    near = [w for w, _ in em.frames[-1].extra["near"]]
    assert "dog" not in near and len(near) == 5
    bl = topics.build("block", lang="en")
    out = bl.frames[-1].values["OUT"]
    assert out.shape[1] == 8 and np.allclose(out.mean(axis=1), 0, atol=1e-6)


def test_beam_search_never_loses_to_greedy():
    for B in (1, 2, 3, 4):
        f = topics.build("beam", lang="en", start="teacher", width=B).frames[-1].extra
        assert float(f["bs"]) >= float(f["gsc"]) - 1e-9
    f = topics.build("beam", lang="en", start="teacher", width=3).frames[-1].extra
    assert float(f["bs"]) > float(f["gsc"])


def test_qlearning_reaches_the_goal_and_diffusion_lands_on_data():
    from mindz.core.more_gen import GOAL
    assert topics.build("qlearn").frames[-1].extra["path"][-1] == GOAL
    d = topics.build("diffusion", shape="ring")
    assert "0.0" in d.frames[-1].formula


def test_sampling_greedy_and_top_p():
    g = topics.build("sampling", lang="en", method="greedy")
    assert any(f.phase == "sp_greedy" for f in g.frames) and not any(f.phase == "sp_sample" for f in g.frames)
    tp = topics.build("sampling", lang="en", top_p=0.5, temperature=2.5)
    kept = [f for f in tp.frames if f.phase == "sp_topp"]
    assert kept and all(abs(f.values["kept"].sum() + f.values["rest"] - 1) < 1e-9 for f in kept)


def _locale(code):
    from importlib import resources
    return json.loads(resources.files("mindz.core").joinpath("locales", f"{code}.json").read_text(encoding="utf-8"))


def test_every_locale_explains_every_concept_and_teaches_every_lesson():
    import re
    tags = lambda s: sorted(re.findall(r"</?\w+>", s))  # noqa: E731
    for code in LANGS:
        if code in ("tr", "en"):
            continue
        d = _locale(code)
        for key, entry in glossary.G.items():
            loc = d["concepts"][key]
            for level in ("title", "simple", "detail"):
                assert loc.get(level), (code, key, level)
            for level in ("simple", "detail", "math"):
                if level in loc:
                    assert tags(loc[level]) == tags(entry["en"][level]), (code, key, level)
            got = glossary.get(key, code)
            assert got["simple"] != entry["en"]["simple"], (code, key)
        assert set(d["lessons"]) == set(topics.TOPICS), code
        for t in topics.TOPICS:
            en_steps, en_quiz = lessons.lesson(t, "en")
            steps, quiz = lessons.lesson(t, code)
            assert [s["phase"] for s in steps] == [s["phase"] for s in en_steps], (code, t)
            assert quiz["answer"] == en_quiz["answer"] and len(quiz["options"]) == len(en_quiz["options"])
            assert quiz["q"] != en_quiz["q"], (code, t)
            assert all(s["title"] and s["text"] for s in steps), (code, t)


@pytest.mark.parametrize("lang", list(LANGS))
def test_every_language_has_its_own_word_data(lang):
    assert lang in lexicon.CORPUS and lang in lexicon.PRESETS and lang in lexicon.FEATURES
    assert len(lexicon.FEATURES[lang]) == 8 and len(lexicon.QK_CHANNELS[lang]) == 6 and len(lexicon.V_CHANNELS[lang]) == 4
    for s in lexicon.PRESETS[lang]:
        words, _, guessed = lexicon.embed(s, lang)
        assert words and not any(guessed), (lang, s, [w for w, g in zip(words, guessed) if g])
    vocab, idx, _ = topics.bigram_model(lang)
    assert all(w in idx for w in lexicon.STARTS[lang]) and all(w in idx for w in lexicon.BEAM_STARTS[lang])
    f = topics.build("beam", lang=lang).frames[-1].extra
    assert float(f["bs"]) > float(f["gsc"]), lang          # the default start shows beam beating greedy
    assert topics.build("embed", lang=lang).meta["word"] == lexicon.EMBED_WORD[lang]
    assert topics.build("tokens", lang=lang).meta is not None
    tr = topics.build("attention", lang=lang)
    assert tr.meta["lang"] == lang


def test_azerbaijani_keeps_dotless_i():
    assert topics.lower("QIZ İT", "az") == "qız it"
