"""More Transformer and language-model lessons, recorded step by step.

    block      one full Transformer block: three attention heads, concat, W_O, residual,
               layer norm, feed-forward network, residual, layer norm
    learnattn  an attention head that learns its W_Q and W_K by gradient descent
    beam       greedy decoding against beam search on the bigram language model
"""
from __future__ import annotations

import math

import numpy as np

from . import lexicon
from .trace import Recorder, Trace, softmax

# ====================================================================== Transformer block
HEADS = [(0, 1), (2, 3), (4, 5)]          # query/key channels of each head in lexicon.WQ / WK
HEAD_SCALE = [1.0, 1.0, 2.5]              # each head has its own weights; the position head is sharper here
D_FF = 16


def layer_norm(X):
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-5
    return (X - mu) / sd


def _w_o() -> np.ndarray:
    """Concatenated heads (3 × 4 value channels) → model width 8.
    Value channel thing/alive/action/quality goes back to noun/living/verb/adjective."""
    W = np.zeros((12, 8))
    for h in range(3):
        for c, dim in enumerate((0, 1, 2, 4)):
            W[h * 4 + c, dim] = 0.6
    return W


def build_block(sentence="", lang="en") -> Trace:
    sentence = sentence.strip() or lexicon.PRESETS[lang if lang in lexicon.PRESETS else "en"][0]
    words, X, guessed = lexicon.embed(sentence, lang)
    n = len(words)
    rec = Recorder()
    base = dict(words=words, guessed=guessed)
    rec.set(X=X)
    rec.add("bl_input", -1, ["X"], [], f"X ∈ ℝ^{n}×8", "transformer", n=n, **base)
    V = X @ lexicon.WV
    heads = []
    for h, ch in enumerate(HEADS):
        Q = X @ lexicon.WQ[:, ch] * HEAD_SCALE[h]
        K = X @ lexicon.WK[:, ch] * HEAD_SCALE[h]
        A = np.array([softmax(Q[i] @ K.T / math.sqrt(len(ch))) for i in range(n)])
        heads.append(A @ V)
        rec.set(**{f"A{h}": A})
        top = [words[int(np.argmax(A[i]))] for i in range(n)]
        rec.add("bl_head", h, [f"A{h}"], [f"h{h}"], f"head {h + 1}: softmax(Q₍{h + 1}₎·K₍{h + 1}₎ᵀ / √2)·V", "multi_head",
                h=h + 1, ex=f"{words[-1]} → {top[-1]}", **base)
    Hcat = np.concatenate(heads, axis=1)
    rec.set(H=Hcat)
    rec.add("bl_concat", 3, ["H"], [], f"[head₁; head₂; head₃] ∈ ℝ^{n}×12", "concat_heads", **base)
    M = Hcat @ _w_o()
    rec.set(M=M)
    rec.add("bl_proj", 4, ["M"], ["proj"], "MHA(X) = [head₁; head₂; head₃]·W_O   (12 → 8)", "output_projection", **base)
    R1 = X + M
    rec.set(R1=R1)
    rec.add("bl_res1", 5, ["R1"], ["res1"], "X' = X + MHA(X)", "residual_conn", **base)
    N1 = layer_norm(R1)
    rec.set(N1=N1)
    rec.add("bl_norm1", 6, ["N1"], [], "LayerNorm(x) = (x − mean(x)) / std(x)", "layer_norm", **base)
    rng = np.random.default_rng(7)
    W1 = rng.normal(0, 0.5, (8, D_FF))
    b1 = rng.normal(0, 0.1, D_FF)
    W2 = rng.normal(0, 0.35, (D_FF, 8))
    Hh = np.maximum(0, N1 @ W1 + b1)
    rec.set(F1=Hh)
    rec.add("bl_ffn1", 7, ["F1"], ["ffn"], f"h = ReLU(X'·W₁ + b₁)   (8 → {D_FF}),  {int(np.mean(Hh > 0) * 100)}% > 0", "ffn",
            alive=int(np.mean(Hh > 0) * 100), **base)
    F2 = Hh @ W2
    rec.set(F2=F2)
    rec.add("bl_ffn2", 8, ["F2"], ["ffn"], f"FFN(X') = h·W₂   ({D_FF} → 8)", "ffn", **base)
    R2 = N1 + F2
    rec.set(R2=R2)
    rec.add("bl_res2", 9, ["R2"], ["res2"], "X'' = X' + FFN(X')", "residual_conn", **base)
    out = layer_norm(R2)
    rec.set(OUT=out)
    rec.add("bl_norm2", 10, ["OUT"], [], "Y = LayerNorm(X'')", "layer_norm", **base)
    rec.add("bl_done", 11, ["OUT"], [], f"Y ∈ ℝ^{n}×8  →  block₂, block₃, …   (GPT-3: 96)", "transformer_block", **base)
    return Trace("block", rec.frames, {"words": words, "lang": lang})


# ====================================================================== learning attention
TYPES = 4
SEQ = 5
DK = 4
LA_SNAPS = [1, 2, 4, 8, 15, 25, 40, 60, 90, 130, 180, 250, 350, 500]


def la_examples(n: int, seed: int):
    rng = np.random.default_rng(seed)
    T = np.zeros((n, SEQ), int)
    Q = np.zeros(n, int)
    for r in range(n):
        q = int(rng.integers(TYPES))
        others = [t for t in range(TYPES) if t != q]
        row = rng.choice(others, SEQ)
        row[int(rng.integers(SEQ))] = q
        T[r], Q[r] = row, q
    Vv = np.round(rng.uniform(-1, 1, (n, SEQ)), 2)
    y = Vv[np.arange(n), np.argmax(T == Q[:, None], axis=1)]
    return T, Q, Vv, y


def la_forward(Wq, Wk, T, Q, Vv):
    q = Wq[Q]                                  # n × d
    k = Wk[T]                                  # n × SEQ × d
    s = np.einsum("nd,nsd->ns", q, k) / math.sqrt(DK)
    s = s - s.max(axis=1, keepdims=True)
    a = np.exp(s)
    a /= a.sum(axis=1, keepdims=True)
    pred = np.sum(a * Vv, axis=1)
    return q, k, a, pred


def la_grads(Wq, Wk, T, Q, Vv, y):
    q, k, a, pred = la_forward(Wq, Wk, T, Q, Vv)
    n = len(y)
    g = 2 * (pred - y) / n                     # ∂L/∂pred
    da = g[:, None] * Vv
    ds = a * (da - np.sum(a * da, axis=1, keepdims=True)) / math.sqrt(DK)
    dq = np.einsum("ns,nsd->nd", ds, k)
    dk = ds[:, :, None] * q[:, None, :]
    gWq = np.zeros_like(Wq)
    gWk = np.zeros_like(Wk)
    np.add.at(gWq, Q, dq)
    np.add.at(gWk, T.ravel(), dk.reshape(-1, DK))
    return gWq, gWk, float(np.mean((pred - y) ** 2)), a, pred


def build_learnattn(lr=2.0, seed=3) -> Trace:
    lr = float(lr)
    T, Q, Vv, y = la_examples(96, int(seed))
    rng = np.random.default_rng(int(seed) + 1)
    Wq = rng.normal(0, 0.4, (TYPES, DK))
    Wk = rng.normal(0, 0.4, (TYPES, DK))
    rec = Recorder()
    ex = 0
    rec.set(T=T[ex], Q=Q[ex], Vv=Vv[ex], y=y[ex])
    rec.add("la_task", -1, ["task"], [], f"N = {len(y)}   y = vⱼ  where  type(j) = type(q)", "learned_attention",
            n=len(y))
    losses = []

    def snap():
        _, _, a, pred = la_forward(Wq, Wk, T, Q, Vv)
        loss = float(np.mean((pred - y) ** 2))
        acc = float(np.mean(np.abs(pred - y) < 0.1))
        rec.set(Wq=Wq, Wk=Wk, S=Wq @ Wk.T / math.sqrt(DK), a=a[ex], pred=pred[ex], loss=loss, acc=acc,
                losses=np.array(losses))
        return loss, acc

    _, _, a, pred = la_forward(Wq, Wk, T, Q, Vv)
    losses.append(float(np.mean((pred - y) ** 2)))
    snap()
    rec.add("la_init", 0, ["S", "attn"], [], "W_Q, W_K ~ N(0, 0.4²)   score(type_q, type_k) = (W_Q·W_Kᵀ)[q, k] / √4",
            "query_key_match")
    pv = float(rec.values["pred"])
    rec.add("la_forward", 0, ["attn", "pred"], [], f"ŷ = Σⱼ aⱼ·vⱼ = {pv:.3f}   y = {y[ex]:.2f}   (ŷ − y)² = {(pv - y[ex]) ** 2:.3f}",
            "attention_mix", pred=f"{pv:.3f}", yv=f"{y[ex]:.2f}")
    gWq, gWk, loss, _, _ = la_grads(Wq, Wk, T, Q, Vv, y)
    rec.set(gS=gWq @ Wk.T + Wq @ gWk.T)
    rec.add("la_backward", 0, ["S", "grad"], ["back"], f"L = mean((ŷ − y)²) = {loss:.4f}\n∂L/∂W_Q, ∂L/∂W_K through softmax",
            "backprop", loss=f"{loss:.4f}")
    rec.clear("gS")
    ep = 0
    for target in LA_SNAPS:
        while ep < target:
            gWq, gWk, loss, _, _ = la_grads(Wq, Wk, T, Q, Vv, y)
            Wq = Wq - lr * gWq
            Wk = Wk - lr * gWk
            ep += 1
            losses.append(float(np.mean((la_forward(Wq, Wk, T, Q, Vv)[3] - y) ** 2)))
        loss, acc = snap()
        rec.add("la_epoch", ep, ["S", "attn"], [], f"#{ep}   L = {loss:.4f}   ✓ {acc * 100:.0f}%   (|ŷ − y| < 0.1)",
                "epoch", ep=ep, loss=f"{loss:.4f}", acc=f"{acc * 100:.0f}")
    loss, acc = snap()
    S = Wq @ Wk.T
    diag = float(np.mean(np.diag(S)) - np.mean(S[~np.eye(TYPES, dtype=bool)]))
    rec.add("la_done", ep, ["S"], [], f"diag − off-diag of W_Q·W_Kᵀ = {diag:.2f}   ✓ {acc * 100:.0f}%", "learned_attention",
            acc=f"{acc * 100:.0f}", diag=f"{diag:.2f}")
    return Trace("learnattn", rec.frames, {"types": TYPES, "seq": SEQ, "lr": lr})


# ====================================================================== beam search
def build_beam(start="", width=3, length=6, lang="en") -> Trace:
    from .topics import bigram_model, ALPHA
    L = lang if lang in lexicon.CORPUS else "en"
    vocab, idx, C = bigram_model(L)
    start = start if start in idx else lexicon.BEAM_STARTS[L][0]
    B = int(width)
    logP = np.log((C + ALPHA) / (C + ALPHA).sum(axis=1, keepdims=True))
    end = idx["."]
    rec = Recorder()
    # greedy for comparison
    g = [start]
    gs = 0.0
    for _ in range(int(length)):
        if g[-1] == ".":
            break
        row = logP[idx[g[-1]]]
        j = int(np.argmax(row))
        gs += float(row[j])
        g.append(vocab[j])
    beams = [([start], 0.0, False)]
    tree = [{"step": 0, "text": [start], "score": 0.0, "kept": True, "parent": -1}]
    keyof = {(start,): 0}
    rec.add("bm_start", -1, ["tree"], [], f"log P(w₁ … w_T) = Σ log P(w_t | w_t−1)   B = {B}", "beam_search",
            tree=[dict(n) for n in tree], greedy=g, gs=gs, B=B, w=start, step=0)
    for t in range(1, int(length) + 1):
        cands = []
        for text, sc, done in beams:
            if done:
                cands.append((text, sc, True, keyof[tuple(text)]))
                continue
            row = logP[idx[text[-1]]]
            for j in np.argsort(-row, kind="stable")[:B + 1]:
                cands.append((text + [vocab[j]], sc + float(row[j]), vocab[j] == ".", keyof[tuple(text)]))
        cands.sort(key=lambda c: -c[1])
        new_nodes = []
        for k, (text, sc, done, parent) in enumerate(cands):
            if tuple(text) in keyof:
                continue
            node = {"step": t, "text": text, "score": sc, "kept": False, "parent": parent}
            tree.append(node)
            keyof[tuple(text)] = len(tree) - 1
            new_nodes.append(len(tree) - 1)
        rec.add("bm_expand", t, ["tree"], [], f"#candidates = {len(cands)}:   score + log P(w | w_t−1)", "beam_expand",
                tree=[dict(n) for n in tree], greedy=g, gs=gs, B=B, step=t, n=len(cands))
        kept = cands[:B]
        for text, sc, done, parent in kept:
            tree[keyof[tuple(text)]]["kept"] = True
        beams = [(text, sc, done) for text, sc, done, _ in kept]
        rec.add("bm_prune", t, ["tree"], [], f"top-{B}:  " + "   ".join(f"{' '.join(b[0][-2:])} ({b[1]:.2f})" for b in beams),
                "beam_prune", tree=[dict(n) for n in tree], greedy=g, gs=gs, B=B, step=t,
                best=" ".join(beams[0][0]), bs=f"{beams[0][1]:.2f}")
        if all(d for _, _, d in beams):
            break
    best = max(beams, key=lambda b: b[1])
    rec.add("bm_done", int(length) + 1, ["tree", "compare"], [],
            f"beam:   {' '.join(best[0])}   log P = {best[1]:.2f}\ngreedy: {' '.join(g)}   log P = {gs:.2f}", "greedy",
            tree=[dict(n) for n in tree], greedy=g, gs=gs, B=B, step=int(length) + 1, best=" ".join(best[0]),
            bs=f"{best[1]:.2f}", gtext=" ".join(g), gsc=f"{gs:.2f}")
    return Trace("beam", rec.frames, {"B": B, "lang": L, "length": int(length)})
