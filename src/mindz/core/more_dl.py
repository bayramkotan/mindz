"""Convolution and word embeddings, recorded step by step.

    conv   a 3×3 filter sliding over a small picture, ReLU and 2×2 max pooling
    embed  word vectors from co-occurrence counts: window, counts, PPMI, SVD, nearest words
"""
from __future__ import annotations

import numpy as np

from . import lexicon
from .trace import Recorder, Trace

# ====================================================================== convolution
_PICS = {
    "smile": [
        "..######..",
        ".#......#.",
        "#..#..#..#",
        "#........#",
        "#........#",
        "#.#....#.#",
        "#..####..#",
        "#........#",
        ".#......#.",
        "..######..",
    ],
    "house": [
        "....##....",
        "...####...",
        "..######..",
        ".########.",
        "##########",
        ".#......#.",
        ".#.##...#.",
        ".#.##.#.#.",
        ".#....#.#.",
        ".########.",
    ],
    "seven": [
        "..........",
        ".########.",
        ".########.",
        "......##..",
        ".....##...",
        "....##....",
        "...##.....",
        "...##.....",
        "..##......",
        "..........",
    ],
    "cross": [
        "#........#",
        ".#......#.",
        "..#....#..",
        "...#..#...",
        "....##....",
        "....##....",
        "...#..#...",
        "..#....#..",
        ".#......#.",
        "#........#",
    ],
}
FILTERS = {
    "vertical": [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]],
    "horizontal": [[-1, -1, -1], [0, 0, 0], [1, 1, 1]],
    "diagonal": [[0, 1, 1], [-1, 0, 1], [-1, -1, 0]],
    "blur": [[1 / 9] * 3] * 3,
    "sharpen": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
}


def picture(name: str) -> np.ndarray:
    rows = _PICS.get(name, _PICS["smile"])
    return np.array([[1.0 if c == "#" else 0.0 for c in r] for r in rows])


def convolve(img, K):
    n, k = img.shape[0], K.shape[0]
    m = n - k + 1
    out = np.zeros((m, m))
    for r in range(m):
        for c in range(m):
            out[r, c] = float(np.sum(img[r:r + k, c:c + k] * K))
    return out


def build_conv(image="smile", kernel="vertical", data=None) -> Trace:
    img = np.array(data, float) if data else picture(image)
    K = np.array(FILTERS.get(kernel, FILTERS["vertical"]), float)
    full = convolve(img, K)
    m = full.shape[0]
    rec = Recorder()
    rec.set(img=img)
    rec.add("cv_image", -1, ["img"], [], f"X ∈ {{0, 1}}^{img.shape[0]}×{img.shape[1]}", "image_pixels")
    rec.set(K=K, out=np.full((m, m), np.nan))
    rec.add("cv_kernel", -1, ["K"], [], "K = " + "  ".join("[" + " ".join(f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.2f}"
                                                                         for v in row) + "]" for row in K),
            "filter", kernel=kernel)
    out = np.full((m, m), np.nan)
    for c in range(m):
        out[0, c] = full[0, c]
        prod = img[0:3, c:c + 3] * K
        rec.set(out=out, prod=prod)
        rec.add("cv_slide", 0, ["img", "K", "out", "win"], ["slide"],
                f"y[0,{c}] = Σ X[0:3,{c}:{c + 3}] ⊙ K = {full[0, c]:.2f}", "convolution",
                r=0, c=c, v=f"{full[0, c]:.2f}")
    for r in range(1, m):
        out[r] = full[r]
        rec.set(out=out, prod=img[r:r + 3, m - 1:m + 2] * K)
        rec.add("cv_row", r, ["out", "win"], ["slide"], f"y[{r},·] = [" + ", ".join(f"{v:.1f}" for v in full[r]) + "]",
                "feature_map", r=r, c=m - 1, row=r)
    rec.clear("prod")
    relu = np.maximum(0, full)
    rec.set(relu=relu)
    rec.add("cv_relu", m, ["relu"], [], f"ReLU(y) = max(0, y)   {int(np.sum(full < 0))} → 0", "relu",
            neg=int(np.sum(full < 0)))
    pool = relu.reshape(m // 2, 2, m // 2, 2).max(axis=(1, 3))
    rec.set(pool=pool)
    rec.add("cv_pool", m + 1, ["pool"], [], f"max-pool 2×2: {m}×{m} → {m // 2}×{m // 2}", "pooling")
    rec.add("cv_done", m + 2, ["img", "pool"], [], f"{img.shape[0]}×{img.shape[1]} → {pool.shape[0]}×{pool.shape[1]}", "cnn",
            a=img.size, b=pool.size)
    return Trace("conv", rec.frames, {"image": image, "kernel": kernel, "m": m})


# ====================================================================== word embeddings
STOP = {"en": set("the a an with to of from is very lot".split()), "tr": set("ile çok bir".split())}
STOP.update({k: set(v.split()) for k, v in lexicon.STOP_MORE.items()})
WINDOW = 2
TOP = 14


def sentences(lang: str, corpus: str | None = None):
    L = lang if lang in lexicon.CORPUS else "en"
    if corpus:
        from .userdata import corpus_sentences
        got = corpus_sentences(corpus, L, STOP.get(L, set()))
        if got:
            return got
    out = []
    for s in lexicon.CORPUS[L].split(" . "):
        ws = [w for w in s.split() if w != "." and w not in STOP.get(L, set())]
        if ws:
            out.append(ws)
    return out


def cooccurrence(sents):
    vocab = sorted({w for s in sents for w in s})
    ix = {w: i for i, w in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    for s in sents:
        for i, w in enumerate(s):
            for j in range(max(0, i - WINDOW), min(len(s), i + WINDOW + 1)):
                if j != i:
                    C[ix[w], ix[s[j]]] += 1
    return vocab, ix, C


def ppmi(C):
    tot = C.sum()
    pw = C.sum(axis=1) / tot
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.log((C / tot) / np.outer(pw, pw))
    P[~np.isfinite(P)] = 0
    return np.maximum(P, 0)


def build_embed(word="", lang="en", data=None) -> Trace:
    L = lang if lang in lexicon.CORPUS else "en"
    sents = sentences(L, data)
    vocab, ix, C = cooccurrence(sents)
    freq = C.sum(axis=1)
    if word not in ix:
        word = lexicon.EMBED_WORD[L] if lexicon.EMBED_WORD[L] in ix else vocab[int(np.argmax(freq))]
    top = [vocab[i] for i in np.argsort(-freq, kind="stable")[:TOP]]
    if word not in top:
        top = top[:-1] + [word]
    rec = Recorder()
    rec.add("em_corpus", -1, ["text"], [], f"#S = {len(sents)}   |V| = {len(vocab)}   ±{WINDOW}",
            "distributional", sents=[" ".join(s) for s in sents], n=len(sents), nv=len(vocab), win=-1)
    # walk a window over the first sentence that contains the word
    si = next(i for i, s in enumerate(sents) if word in s)
    s = sents[si]
    part = np.zeros_like(C)
    for k, w in enumerate(s):
        ctx = [s[j] for j in range(max(0, k - WINDOW), min(len(s), k + WINDOW + 1)) if j != k]
        for c in ctx:
            part[ix[w], ix[c]] += 1
        rec.add("em_window", k, ["text", "win"], [], f"w = \"{w}\"   c ∈ {ctx}", "context_window",
                sents=[" ".join(x) for x in sents], si=si, k=k, w=w, ctx=" ".join(ctx), win=k, top=top,
                M=[[part[ix[a], ix[b]] for b in top] for a in top])
    sub = np.array([[C[ix[a], ix[b]] for b in top] for a in top])
    rec.set(M=sub)
    allsents = [" ".join(x) for x in sents]
    rec.add("em_counts", len(s), ["matrix"], [], f"C[w, c] = Σ [c ∈ w ± {WINDOW}]   (Σ = {int(C.sum())})",
            "cooccurrence", top=top, sents=allsents)
    P = ppmi(C)
    rec.set(M=np.array([[P[ix[a], ix[b]] for b in top] for a in top]))
    rec.add("em_ppmi", len(s) + 1, ["matrix"], [], "PPMI(w, c) = max(0, log P(w, c) / (P(w)·P(c)))", "ppmi", top=top, sents=allsents)
    U, S, _ = np.linalg.svd(P)
    E8 = U[:, :8] * S[:8]
    # the map: the two main directions of the length-normalised 8-D vectors (cosine geometry)
    nrm8 = E8 / np.maximum(1e-9, np.linalg.norm(E8, axis=1, keepdims=True))
    cen = nrm8 - nrm8.mean(axis=0)
    _, _, Vt = np.linalg.svd(cen, full_matrices=False)
    E2 = cen @ Vt[:2].T
    rec.set(E2=E2)
    rec.add("em_svd", len(s) + 2, ["map"], [], f"PPMI ≈ U·Σ·Vᵀ;  vector(w) = U[w, :2]·Σ[:2]   σ = {S[0]:.2f}, {S[1]:.2f}",
            "svd", top=top, vocab=vocab, sents=allsents)
    nrm = E8 / np.maximum(1e-9, np.linalg.norm(E8, axis=1, keepdims=True))
    sim = nrm @ nrm[ix[word]]
    order = [i for i in np.argsort(-sim, kind="stable") if i != ix[word]][:5]
    near = [(vocab[i], float(sim[i])) for i in order]
    rec.add("em_near", len(s) + 3, ["map", "near"], [], f"cos(u, v) = u·v / (‖u‖·‖v‖)   " +
            ", ".join(f"{w} {v:.2f}" for w, v in near[:3]), "cosine", top=top, vocab=vocab, word=word, near=near,
            n1=near[0][0], n2=near[1][0], n3=near[2][0], sents=allsents)
    rec.add("em_done", len(s) + 4, ["map"], [], f"ℝ^{len(vocab)}×{len(vocab)}  →  ℝ^{len(vocab)}×8  →  ℝ^{len(vocab)}×2",
            "word_vectors", top=top, vocab=vocab, word=word, near=near, sents=allsents)
    return Trace("embed", rec.frames, {"vocab": vocab, "word": word, "lang": L})
