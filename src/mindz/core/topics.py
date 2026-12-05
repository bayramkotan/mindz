"""The six lessons of mindz as real computations recorded step by step.

Each ``build_<topic>`` function runs the algorithm once with real arithmetic and
writes every small operation down as a :class:`~mindz.core.trace.Frame`. The GUI
only plays these frames back, so every number on screen is a number the algorithm
actually produced.

    linreg     linear regression learnt by gradient descent      (machine learning)
    kmeans     k-means clustering                                (machine learning)
    mlp        a small neural network learning a 2-D pattern      (deep learning)
    tokens     byte-pair encoding, the tokenizer of LLMs          (NLP)
    attention  self-attention, the core of the Transformer        (Transformers)
    sampling   choosing the next word: temperature and top-k      (language models)
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import lexicon
from .rng import Rng
from .trace import Recorder, Trace, fmt_vec, sigmoid, softmax

CHAPTERS = [("ml", ["linreg", "logreg", "overfit", "knn", "tree", "kmeans"]), ("dl", ["mlp", "conv"]),
            ("nlp", ["tokens", "embed"]), ("transformer", ["attention", "block", "learnattn", "sampling", "beam"]),
            ("rl", ["qlearn"]), ("gen", ["diffusion"])]
TOPICS = [k for _, keys in CHAPTERS for k in keys]
LANG_TOPICS = {"tokens", "attention", "sampling", "embed", "block", "beam"}

# parameters shown in the sidebar for every topic: key → (kind, choices or range, default)
PARAMS = {
    "linreg": {"lr": ("choice", [0.01, 0.03, 0.08, 0.18, 0.3], 0.08), "steps": ("int", (5, 120), 40),
               "noise": ("choice", [0.0, 0.4, 0.8, 1.4], 0.8), "seed": ("int", (0, 9999), 3)},
    "kmeans": {"k": ("int", (2, 6), 3), "seed": ("int", (0, 9999), 4), "blobs": ("int", (2, 5), 3)},
    "mlp": {"dataset": ("choice", ["xor", "circle", "moons", "spiral"], "circle"),
            "hidden": ("choice", [2, 3, 4, 6, 8], 4), "lr": ("choice", [0.1, 0.3, 1.0, 3.0], 1.0),
            "seed": ("int", (0, 9999), 2)},
    "tokens": {"text": ("text", None, ""), "merges": ("int", (1, 40), 10)},
    "attention": {"sentence": ("text", None, ""), "causal": ("bool", None, False)},
    "sampling": {"start": ("start", None, ""), "method": ("choice", ["sample", "greedy"], "sample"),
                 "temperature": ("choice", [0.2, 0.5, 0.8, 1.0, 1.5, 2.5], 0.8),
                 "top_k": ("choice", [0, 3, 5, 10], 0), "top_p": ("choice", [0.0, 0.5, 0.8, 0.9, 0.95], 0.0),
                 "length": ("int", (3, 16), 10), "seed": ("int", (0, 9999), 7)},
    "logreg": {"lr": ("choice", [0.1, 0.5, 1.0, 3.0], 1.0), "seed": ("int", (0, 9999), 4)},
    "overfit": {"lam": ("choice", [0.0, 0.0001, 0.01, 0.1, 1.0], 0.0), "noise": ("choice", [0.1, 0.25, 0.5], 0.25),
                "seed": ("int", (0, 9999), 5)},
    "knn": {"k": ("choice", [1, 3, 5, 9, 15, 31], 5), "dataset": ("choice", ["blobs", "moons", "xor"], "blobs"),
            "seed": ("int", (0, 9999), 3)},
    "tree": {"depth": ("int", (1, 6), 3), "dataset": ("choice", ["moons", "blobs", "xor"], "moons"),
             "seed": ("int", (0, 9999), 2)},
    "conv": {"image": ("choice", ["smile", "house", "seven", "cross"], "smile"),
             "kernel": ("choice", ["vertical", "horizontal", "diagonal", "blur", "sharpen"], "vertical")},
    "embed": {"word": ("word", None, "")},
    "block": {"sentence": ("text", None, "")},
    "learnattn": {"lr": ("choice", [0.5, 2.0, 5.0], 2.0), "seed": ("int", (0, 9999), 3)},
    "beam": {"start": ("beamstart", None, ""), "width": ("int", (1, 5), 3), "length": ("int", (3, 10), 8)},
    "qlearn": {"epsilon": ("choice", [0.05, 0.2, 0.5, 1.0], 0.2), "seed": ("int", (0, 9999), 1)},
    "diffusion": {"shape": ("choice", ["spiral", "ring", "moons", "images"], "spiral"), "seed": ("int", (0, 9999), 2)},
}


def defaults(topic: str) -> dict:
    return {k: v[2] for k, v in PARAMS[topic].items()}


def build(topic: str, lang: str = "en", **params) -> Trace:
    p = defaults(topic)
    p.update({k: v for k, v in params.items() if k in p and v is not None})
    data = params.get("data")
    from . import more_dl, more_gen, more_ml, more_tf
    fn = {"linreg": build_linreg, "kmeans": build_kmeans, "mlp": build_mlp, "tokens": build_tokens,
          "attention": build_attention, "sampling": build_sampling, "logreg": more_ml.build_logreg,
          "overfit": more_ml.build_overfit, "knn": more_ml.build_knn, "tree": more_ml.build_tree,
          "conv": more_dl.build_conv, "embed": more_dl.build_embed, "block": more_tf.build_block,
          "learnattn": more_tf.build_learnattn, "beam": more_tf.build_beam, "qlearn": more_gen.build_qlearn,
          "diffusion": more_gen.build_diffusion}[topic]
    if data is not None:
        from .userdata import KIND
        if KIND.get(topic) in ("xy", "pts", "cls", "img", "corpus"):
            p["data"] = data
    if topic in LANG_TOPICS:
        return fn(lang=lang if lang in lexicon.CORPUS else "en", **p)
    return fn(**p)


def _r(x, d=3) -> str:
    return f"{x:.{d}f}"


# ====================================================================== linear regression
TRUE_W, TRUE_B = 0.8, 1.0
START_W, START_B = -0.6, 3.6


def linreg_data(seed: int = 3, noise: float = 0.8, n: int = 18):
    """n points around y = 0.8·x + 1, x in [−2, 4]; uniform noise so every language gets the same data."""
    r = Rng(seed)
    pts = []
    for _ in range(n):
        x = r.uniform(-2.0, 4.0)
        y = TRUE_W * x + TRUE_B + r.uniform(-noise, noise)
        pts.append((x, y))
    pts.sort()
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def gd_step(x, y, w, b, lr):
    yhat = w * x + b
    e = yhat - y
    loss = float(np.mean(e * e))
    dw = float(2.0 * np.mean(e * x))
    db = float(2.0 * np.mean(e))
    return yhat, e, loss, dw, db, w - lr * dw, b - lr * db


def build_linreg(lr=0.08, steps=40, noise=0.8, seed=3, data=None) -> Trace:
    if data:
        d = np.array(sorted(map(tuple, data)), float)
        x, y = d[:, 0], d[:, 1]
    else:
        x, y = linreg_data(int(seed), float(noise))
    n = len(x)
    A = np.vstack([x, np.ones(n)]).T
    wopt, bopt = np.linalg.lstsq(A, y, rcond=None)[0]
    rec = Recorder()
    w, b = START_W, START_B
    path, losses = [(w, b)], []
    rec.set(x=x, y=y, w=w, b=b)
    rec.add("lr_data", 0, ["points"], [], f"n = {n}   ({_r(x.min(), 2)} ≤ x ≤ {_r(x.max(), 2)})", "dataset", n=n)
    rec.set(path=np.array(path))
    rec.add("lr_init", 0, ["line"], [], f"ŷ = w·x + b = {_r(w, 2)}·x + {_r(b, 2)}", "model_line", w=_r(w, 2), b=_r(b, 2))
    diverged = False
    for k in range(1, int(steps) + 1):
        yhat, e, loss, dw, db, w2, b2 = gd_step(x, y, w, b, lr)
        losses.append(loss)
        if k == 1:
            rec.set(yhat=yhat)
            rec.add("lr_predict", k, ["line", "yhat"], [], f"ŷ₁ = {_r(w, 2)}·({_r(x[0], 2)}) + {_r(b, 2)} = {_r(yhat[0])}   …",
                    "prediction", k=k)
            rec.set(err=e)
            rec.add("lr_error", k, ["err"], [], f"e = ŷ − y = {fmt_vec(e, 2, 5)}", "residual", k=k)
            rec.set(loss=loss, losses=np.array(losses))
            rec.add("lr_loss", k, ["loss"], [], f"L = (1/n)·Σ e² = {_r(loss, 4)}", "mse", k=k, loss=_r(loss, 4))
            rec.set(dw=dw, db=db)
            rec.add("lr_grad", k, ["grad"], ["grad"],
                    f"∂L/∂w = (2/n)·Σ e·x = {_r(dw, 4)}\n∂L/∂b = (2/n)·Σ e = {_r(db, 4)}", "gradient",
                    k=k, dw=_r(dw, 4), db=_r(db, 4))
        w, b = w2, b2
        path.append((w, b))
        if not (abs(w) < 1e3 and abs(b) < 1e3 and math.isfinite(loss) and loss < 1e6):
            diverged = True
        rec.set(w=w, b=b, path=np.array(path), loss=loss, losses=np.array(losses), dw=dw, db=db,
                yhat=w * x + b, err=(w * x + b) - y)
        if k == 1:
            rec.add("lr_update", k, ["line", "step"], ["step"],
                    f"w ← w − η·∂L/∂w = {_r(path[-2][0], 3)} − {lr:g}·({_r(dw, 3)}) = {_r(w, 3)}\n"
                    f"b ← b − η·∂L/∂b = {_r(path[-2][1], 3)} − {lr:g}·({_r(db, 3)}) = {_r(b, 3)}",
                    "update", k=k, lr=f"{lr:g}", w=_r(w, 3), b=_r(b, 3))
        else:
            rec.add("lr_step", k, ["line", "step"], ["step"],
                    f"#{k}   L = {_r(loss, 4)}   w = {_r(w, 3)}   b = {_r(b, 3)}", "learning_rate",
                    k=k, loss=_r(loss, 4), w=_r(w, 3), b=_r(b, 3))
        if diverged:
            rec.add("lr_diverged", k, ["line"], [], f"η = {lr:g}  →  L = {loss:.3g}", "learning_rate", lr=f"{lr:g}")
            break
    if not diverged:
        final = float(np.mean((w * x + b - y) ** 2))
        best = float(np.mean((wopt * x + bopt - y) ** 2))
        rec.set(loss=final)
        rec.add("lr_done", int(steps), ["line", "opt"], [],
                f"GD   w = {_r(w, 3)},  b = {_r(b, 3)},  L = {_r(final, 4)}\n"
                f"θ*   w = {_r(wopt, 3)},  b = {_r(bopt, 3)},  L = {_r(best, 4)}", "convergence",
                w=_r(w, 3), b=_r(b, 3), wo=_r(wopt, 3), bo=_r(bopt, 3))
    return Trace("linreg", rec.frames, {"x": x, "y": y, "lr": lr, "wopt": float(wopt), "bopt": float(bopt),
                                        "start": (START_W, START_B), "diverged": diverged})


# ====================================================================== k-means
BLOB_CENTRES = [(2.6, 7.2), (7.4, 7.0), (5.0, 2.6), (8.0, 2.4), (1.8, 2.2)]


def kmeans_data(blobs: int = 3, seed: int = 11, per: int = 22):
    rng = np.random.default_rng(seed)
    pts = []
    for c in BLOB_CENTRES[:blobs]:
        pts.append(rng.normal(c, 0.95, size=(per, 2)))
    X = np.clip(np.vstack(pts), 0.3, 9.7)
    return X


def build_kmeans(k=3, seed=4, blobs=3, data=None) -> Trace:
    k, blobs = int(k), int(blobs)
    X = np.array(data, float)[:, :2] if data else kmeans_data(blobs)
    k = min(k, len(X))
    rng = np.random.default_rng(int(seed))
    C = X[rng.choice(len(X), size=k, replace=False)].copy()
    rec = Recorder()
    rec.set(X=X)
    rec.add("km_data", 0, ["points"], [], f"n = {len(X)}, k = {k}", "clustering", n=len(X), k=k)
    trail = [C.copy()]
    rec.set(C=C, trail=np.array(trail))
    rec.add("km_init", 0, ["centroids"], [], "C = " + "  ".join(f"({c[0]:.1f}, {c[1]:.1f})" for c in C),
            "centroid", k=k)
    labels = None
    for it in range(1, 21):
        d = np.linalg.norm(X[:, None, :] - C[None, :, :], axis=2)
        new = d.argmin(axis=1)
        inertia = float(np.sum(d[np.arange(len(X)), new] ** 2))
        changed = len(X) if labels is None else int(np.sum(new != labels))
        labels = new
        rec.set(labels=labels.astype(float), inertia=inertia)
        sizes = [int(np.sum(labels == j)) for j in range(k)]
        rec.add("km_assign", it, ["points", "links"], [], f"cᵢ = argminⱼ ‖xᵢ − μⱼ‖   |Sⱼ| = {sizes}   Δ = {changed}",
                "assignment", it=it, changed=changed)
        if changed == 0 and it > 1:
            rec.add("km_done", it, ["centroids"], [], f"J = Σ ‖xᵢ − μ_cᵢ‖² = {inertia:.2f}", "convergence_km",
                    it=it, J=f"{inertia:.2f}")
            break
        for j in range(k):
            if np.any(labels == j):
                C[j] = X[labels == j].mean(axis=0)
        trail.append(C.copy())
        d = np.linalg.norm(X - C[labels], axis=1)
        inertia = float(np.sum(d ** 2))
        rec.set(C=C, trail=np.array(trail), inertia=inertia)
        rec.add("km_update", it, ["centroids", "trail"], ["move"],
                "μⱼ = mean(xᵢ : cᵢ = j)   " + "  ".join(f"({c[0]:.2f}, {c[1]:.2f})" for c in C), "centroid_update",
                it=it, J=f"{inertia:.2f}")
    return Trace("kmeans", rec.frames, {"k": k, "blobs": blobs})


# ====================================================================== neural network (MLP)
def mlp_data(name: str = "circle", seed: int = 5):
    rng = np.random.default_rng(seed)
    if name == "xor":
        n = 25
        pts, lab = [], []
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append(rng.normal((0.5 * sx, 0.5 * sy), 0.17, size=(n, 2)))
                lab += [1.0 if sx * sy > 0 else 0.0] * n
        X = np.vstack(pts)
        y = np.array(lab)
    elif name == "moons":
        n = 50
        t = rng.uniform(0, math.pi, n)
        a = np.c_[np.cos(t), np.sin(t)]
        b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
        X = np.vstack([a, b]) + rng.normal(0, 0.08, (2 * n, 2))
        X = (X - np.array([0.5, 0.25])) * np.array([0.72, 1.15])
        y = np.r_[np.zeros(n), np.ones(n)]
    elif name == "spiral":
        n = 60
        r = np.linspace(0.12, 1.0, n)
        t = np.linspace(0, 1.75 * math.pi, n)
        X = np.vstack([np.c_[r * np.cos(t), r * np.sin(t)], np.c_[-r * np.cos(t), -r * np.sin(t)]])
        X = X + rng.normal(0, 0.03, X.shape)
        y = np.r_[np.zeros(n), np.ones(n)]
    else:
        n = 50
        r_in = np.sqrt(rng.uniform(0, 1, n)) * 0.42
        r_out = rng.uniform(0.66, 0.98, n)
        t1, t2 = rng.uniform(0, 2 * math.pi, n), rng.uniform(0, 2 * math.pi, n)
        X = np.vstack([np.c_[r_in * np.cos(t1), r_in * np.sin(t1)], np.c_[r_out * np.cos(t2), r_out * np.sin(t2)]])
        y = np.r_[np.ones(n), np.zeros(n)]
    return X, y


GRID = 36
LIM = 1.25
SNAPSHOTS = [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 140, 200, 280, 400, 550, 750, 1000]


def mlp_forward(W1, b1, W2, b2, X):
    Z = X @ W1.T + b1
    H = np.tanh(Z)
    o = sigmoid(H @ W2 + b2)
    return Z, H, o


def bce(o, y) -> float:
    eps = 1e-9
    return float(-np.mean(y * np.log(o + eps) + (1 - y) * np.log(1 - o + eps)))


def mlp_grads(W1, b1, W2, b2, X, y):
    Z, H, o = mlp_forward(W1, b1, W2, b2, X)
    n = len(X)
    d_out = (o - y) / n                        # ∂L/∂(pre-sigmoid), BCE + sigmoid
    gW2 = H.T @ d_out
    gb2 = float(d_out.sum())
    dH = np.outer(d_out, W2) * (1 - H * H)
    gW1 = dH.T @ X
    gb1 = dH.sum(axis=0)
    return gW1, gb1, gW2, gb2


def _grid_probs(W1, b1, W2, b2):
    g = np.linspace(-LIM, LIM, GRID)
    gx, gy = np.meshgrid(g, -g)
    P = mlp_forward(W1, b1, W2, b2, np.c_[gx.ravel(), gy.ravel()])[2]
    return P.reshape(GRID, GRID)


def build_mlp(dataset="circle", hidden=4, lr=1.0, seed=2, data=None) -> Trace:
    if data:
        d = np.array(data, float)
        X, y = d[:, :2], d[:, 2]
    else:
        X, y = mlp_data(dataset)
    H = int(hidden)
    rng = np.random.default_rng(int(seed))
    W1 = rng.normal(0, 1.2, (H, 2))
    b1 = rng.normal(0, 0.3, H)
    W2 = rng.normal(0, 0.8, H)
    b2 = 0.0
    rec = Recorder()
    rec.set(X=X, yc=y)
    rec.add("nn_data", 0, ["points"], [], f"{len(X)} × (x₁, x₂) → y ∈ {{0, 1}}", "classification", n=len(X))

    def snap(**kw):
        Z, Hh, o = mlp_forward(W1, b1, W2, b2, X)
        rec.set(W1=W1, b1=b1, W2=W2, b2=b2, grid=_grid_probs(W1, b1, W2, b2), loss=bce(o, y),
                acc=float(np.mean((o > 0.5) == (y > 0.5))), **kw)

    losses = []
    snap()
    Z, Hh, o = mlp_forward(W1, b1, W2, b2, X)
    losses.append(bce(o, y))
    rec.set(losses=np.array(losses))
    rec.add("nn_init", 0, ["net", "region"], [], f"W₁ ∈ ℝ^({H}×2), b₁ ∈ ℝ^{H}, w₂ ∈ ℝ^{H}, b₂ ∈ ℝ   ~ N(0, σ²)",
            "weights", h=H)
    i = int(np.argmax(np.abs(X[:, 0]) + np.abs(X[:, 1]) * 0.5))   # a sample away from the centre reads well
    xs = X[i]
    rec.set(sx=xs)
    rec.add("nn_input", 0, ["in", "sample"], ["in"], f"x = ({xs[0]:.2f}, {xs[1]:.2f})   y = {int(y[i])}", "input_layer",
            x1=f"{xs[0]:.2f}", x2=f"{xs[1]:.2f}", yv=int(y[i]))
    z = W1 @ xs + b1
    rec.set(sz=z)
    rec.add("nn_hidden", 0, ["W1", "z"], ["W1"], f"z = W₁·x + b₁ = {fmt_vec(z, 2)}", "neuron")
    h = np.tanh(z)
    rec.set(sh=h)
    rec.add("nn_act", 0, ["h"], [], f"h = tanh(z) = {fmt_vec(h, 2)}", "activation")
    oo = float(sigmoid(W2 @ h + b2))
    rec.set(so=oo)
    rec.add("nn_out", 0, ["W2", "out"], ["W2"], f"ŷ = σ(w₂·h + b₂) = σ({W2 @ h + b2:.2f}) = {oo:.3f}", "output_neuron",
            o=f"{oo:.3f}")
    rec.add("nn_loss", 0, ["out", "loss"], [], f"L = −mean(y·log ŷ + (1−y)·log(1−ŷ)) = {losses[0]:.4f}", "cross_entropy",
            loss=f"{losses[0]:.4f}")
    gW1, gb1, gW2, gb2 = mlp_grads(W1, b1, W2, b2, X, y)
    rec.set(gW1=gW1, gW2=gW2)
    rec.add("nn_backward", 0, ["W1", "W2", "grad"], ["back2", "back1"],
            f"∂L/∂w₂ = {fmt_vec(gW2, 3)}\n‖∂L/∂W₁‖ = {np.linalg.norm(gW1):.4f}", "backprop")
    W1 = W1 - lr * gW1
    b1 = b1 - lr * gb1
    W2 = W2 - lr * gW2
    b2 = b2 - lr * gb2
    snap(gW1=gW1, gW2=gW2)
    rec.add("nn_update", 1, ["net", "region"], ["back2", "back1"], f"W ← W − η·∂L/∂W   (η = {lr:g})", "update",
            lr=f"{lr:g}")
    rec.clear("sx", "sz", "sh", "so", "gW1", "gW2")
    epoch = 1
    for target in SNAPSHOTS[1:]:
        while epoch < target:
            gW1, gb1, gW2, gb2 = mlp_grads(W1, b1, W2, b2, X, y)
            W1 = W1 - lr * gW1
            b1 = b1 - lr * gb1
            W2 = W2 - lr * gW2
            b2 = b2 - lr * gb2
            epoch += 1
            losses.append(bce(mlp_forward(W1, b1, W2, b2, X)[2], y))
        snap(losses=np.array(losses))
        acc = rec.values["acc"]
        rec.add("nn_epoch", epoch, ["net", "region"], [],
                f"#{epoch}   L = {losses[-1]:.4f}   ✓ {acc * 100:.0f}%", "epoch",
                ep=epoch, loss=f"{losses[-1]:.4f}", acc=f"{acc * 100:.0f}")
    acc = rec.values["acc"]
    rec.add("nn_done", epoch, ["net", "region", "lines"], [], f"✓ {acc * 100:.0f}%   L = {losses[-1]:.4f}   zⱼ(x) = 0  (j = 1…{H})",
            "hidden_lines", acc=f"{acc * 100:.0f}", h=H)
    return Trace("mlp", rec.frames, {"dataset": dataset, "hidden": H, "sample": i, "lim": LIM, "grid": GRID})


# ====================================================================== BPE tokenizer
DEFAULT_TEXT = {
    "tr": "evler evlerde evde ev kitaplar kitaplarda kitap okullar okullarda okul",
    "en": "low lower lowest new newer newest wide wider widest slow slower slowest",
}
DEFAULT_TEXT.update({k: v[0] for k, v in lexicon.TOKEN_TEXTS.items()})
WORD_MARK = "▁"


PUNCT = lexicon.PUNCT


def lower(text: str, lang: str = "en") -> str:
    """Lower case; Turkish and Azerbaijani dotted and dotless I are kept apart (İ → i, I → ı)."""
    return lexicon.lower(text, lang)


def split_words(text: str, lang: str = "en") -> list[str]:
    return [w for w in re.split(r"\s+", re.sub(PUNCT, " ", lower(text, lang))) if w]


def bpe_words(text: str, lang: str = "en"):
    """Unique words in order of first appearance and how often each occurs."""
    words = split_words(text, lang)
    order, count = [], {}
    for w in words:
        if w not in count:
            order.append(w)
            count[w] = 0
        count[w] += 1
    return order, count


def pair_counts(split: dict, order: list, count: dict) -> list:
    """(pair, count) in order of first appearance."""
    out: dict = {}
    for w in order:
        toks = split[w]
        for a, b in zip(toks, toks[1:]):
            out[(a, b)] = out.get((a, b), 0) + count[w]
    return list(out.items())


def bpe(text: str, merges: int = 10, lang: str = "en"):
    order, count = bpe_words(text, lang)
    split = {w: [WORD_MARK] + list(w) for w in order}
    vocab = []
    for w in order:
        for t in split[w]:
            if t not in vocab:
                vocab.append(t)
    history = []
    for _ in range(int(merges)):
        pc = pair_counts(split, order, count)
        if not pc:
            break
        best, bc = pc[0]
        for pair, c in pc:
            if c > bc:
                best, bc = pair, c
        if bc < 2:
            break
        new = best[0] + best[1]
        for w in order:
            toks, out, i = split[w], [], 0
            while i < len(toks):
                if i + 1 < len(toks) and toks[i] == best[0] and toks[i + 1] == best[1]:
                    out.append(new)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            split[w] = out
        if new not in vocab:
            vocab.append(new)
        history.append((best, bc, pc, {w: list(split[w]) for w in order}, list(vocab)))
    return order, count, split, vocab, history


def build_tokens(text="", merges=10, lang="en") -> Trace:
    text = text.strip() or DEFAULT_TEXT.get(lang, DEFAULT_TEXT["en"])
    order, count, split, vocab, history = bpe(text, merges, lang)
    rec = Recorder()
    chars = sum((len(w) + 1) * count[w] for w in order)
    first = {w: [WORD_MARK] + list(w) for w in order}
    base_vocab = []
    for w in order:
        for t in first[w]:
            if t not in base_vocab:
                base_vocab.append(t)
    rec.add("tk_text", 0, ["text"], [], f"N = {sum(count.values())}   |W| = {len(order)}", "corpus",
            words=order, count=count, split=first, vocab=base_vocab, n=sum(count.values()))
    rec.add("tk_split", 0, ["words", "vocab"], [], f"V = {{{', '.join(base_vocab[:14])}{', …' if len(base_vocab) > 14 else ''}}}   |V| = {len(base_vocab)}",
            "characters", words=order, count=count, split=first, vocab=base_vocab, nv=len(base_vocab))
    prev = first
    prev_vocab = base_vocab
    for m, (best, bc, pc, sp, voc) in enumerate(history, 1):
        top = sorted(pc, key=lambda kv: -kv[1])[:8]
        rec.add("tk_count", m, ["pairs"], [], "count(a, b) = Σ freq(w)·[ab ∈ w]   " +
                "  ".join(f"{a}{b}:{c}" for (a, b), c in top[:4]), "pair_count",
                words=order, count=count, split=prev, vocab=prev_vocab, pairs=top, best=best, bc=bc, m=m)
        tokens_now = sum(len(sp[w]) * count[w] for w in order)
        rec.add("tk_merge", m, ["words", "vocab", "pairs"], ["merge"],
                f"{best[0]} + {best[1]} → {best[0] + best[1]}   |V| = {len(voc)}   #tokens = {tokens_now}",
                "merge", words=order, count=count, split=sp, vocab=voc, pairs=top, best=best, bc=bc, m=m,
                a=best[0], b=best[1], ab=best[0] + best[1])
        prev, prev_vocab = sp, voc
    tokens_now = sum(len(split[w]) * count[w] for w in order)
    ids = {t: i for i, t in enumerate(vocab)}
    seq = []
    for w in split_words(text, lang):
        seq.extend(split[w])
    rec.add("tk_done", len(history), ["words", "vocab", "ids"], [],
            f"#chars = {chars} → #tokens = {tokens_now}   (×{chars / max(1, tokens_now):.2f})\n"
            f"ids = [{', '.join(str(ids[t]) for t in seq[:16])}{', …' if len(seq) > 16 else ''}]",
            "token_id", words=order, count=count, split=split, vocab=vocab, seq=seq, ids=ids,
            chars=chars, ntok=tokens_now)
    return Trace("tokens", rec.frames, {"text": text, "merges": len(history)})


# ====================================================================== self-attention
def build_attention(sentence="", causal=False, lang="en") -> Trace:
    sentence = sentence.strip() or lexicon.PRESETS[lang if lang in lexicon.PRESETS else "en"][0]
    words, E, guessed = lexicon.embed(sentence, lang)
    n = len(words)
    Q, K, V = E @ lexicon.WQ, E @ lexicon.WK, E @ lexicon.WV
    dk = Q.shape[1]
    rec = Recorder()
    base = dict(words=words, guessed=guessed)
    rec.set(E=E)
    rec.add("at_embed", -1, ["E"], [], f"X ∈ ℝ^{n}×{E.shape[1]}   ({' · '.join(lexicon.FEATURES[lang if lang in lexicon.FEATURES else 'en'])})",
            "embedding", n=n, **base)
    rec.set(Q=Q)
    rec.add("at_q", -1, ["E", "Q"], ["q"], f"Q = X·W_Q   ({n}×{dk})", "query", **base)
    rec.set(K=K)
    rec.add("at_k", -1, ["E", "K"], ["k"], f"K = X·W_K   ({n}×{dk})", "key", **base)
    rec.set(V=V)
    rec.add("at_v", -1, ["E", "V"], ["v"], f"V = X·W_V   ({n}×{V.shape[1]})", "value", **base)
    S = np.full((n, n), np.nan)
    A = np.full((n, n), np.nan)
    O = np.full((n, V.shape[1]), np.nan)
    for i in range(n):
        s = Q[i] @ K.T / math.sqrt(dk)
        if causal:
            s = np.where(np.arange(n) <= i, s, -np.inf)
        S[i] = np.where(np.isfinite(s), s, np.nan)
        rec.set(S=S)
        j = int(np.nanargmax(S[i]))
        rec.add("at_score", i, ["Q", "K", "S"], ["score"],
                f"s_{i}j = q_{i}·k_j / √{dk} = [{', '.join('−∞' if not np.isfinite(v) else f'{v:.2f}' for v in s)}]",
                "attention_scores", i=i, w=words[i], **base)
        a = softmax(np.where(np.isfinite(s), s, -1e9))
        if causal:
            a = np.where(np.arange(n) <= i, a, 0.0)
        A[i] = a
        rec.set(A=A)
        j = int(np.argmax(a))
        rec.add("at_softmax", i, ["S", "A"], ["soft"],
                f"a_{i} = softmax(s_{i}) = [{', '.join(f'{v:.2f}' for v in a)}]", "attention_weights",
                i=i, w=words[i], top=words[j], p=f"{a[j] * 100:.0f}", **base)
        O[i] = a @ V
        rec.set(O=O)
        rec.add("at_mix", i, ["A", "V", "O"], ["mix"], f"o_{i} = Σⱼ a_{i}j · v_j = {fmt_vec(O[i], 2)}", "attention_mix",
                i=i, w=words[i], top=words[j], **base)
    rec.add("at_done", n, ["A", "O"], [], f"softmax(Q·Kᵀ / √{dk}) · V", "self_attention", **base)
    return Trace("attention", rec.frames, {"words": words, "causal": bool(causal), "lang": lang})


# ====================================================================== next-word sampling
ALPHA = 0.005


def bigram_model(lang: str):
    toks = lexicon.CORPUS[lang if lang in lexicon.CORPUS else "en"].split()
    vocab = sorted(set(toks))
    idx = {w: i for i, w in enumerate(vocab)}
    C = np.zeros((len(vocab), len(vocab)))
    for a, b in zip(toks, toks[1:]):
        if a != ".":
            C[idx[a], idx[b]] += 1
    return vocab, idx, C


def build_sampling(start="", method="sample", temperature=0.8, top_k=0, top_p=0.0, length=10, seed=7,
                   lang="en") -> Trace:
    L = lang if lang in lexicon.CORPUS else "en"
    vocab, idx, C = bigram_model(L)
    start = start if start in idx else lexicon.STARTS[L][0]
    rng = np.random.default_rng(int(seed))
    T = float(temperature)
    k = int(top_k)
    tp = float(top_p)
    greedy = method == "greedy"
    text = [start]
    rec = Recorder()
    rec.add("sp_start", 0, ["text"], [], f"P(w_t | w_t−1) = count(w_t−1, w_t) / count(w_t−1)   |V| = {len(vocab)}",
            "language_model", text=list(text), nv=len(vocab), w=start)
    for t in range(1, int(length) + 1):
        prev = text[-1]
        row = C[idx[prev]]
        logits = np.log(row + ALPHA)
        order = np.argsort(-logits, kind="stable")
        show = list(order[:8])
        lab = [vocab[j] for j in show]
        base = dict(text=list(text), labels=lab, prev=prev)
        rec.set(logits=logits[show], scaled=np.full(8, np.nan), probs=np.full(8, np.nan), kept=np.full(8, np.nan))
        rec.add("sp_logits", t, ["text", "bars"], [], f"z = log(count({prev}, ·) + α) = [{', '.join(f'{v:.2f}' for v in logits[show][:5])}, …]",
                "logits", n=t, **base)
        z = logits / T
        rec.set(scaled=z[show])
        rec.add("sp_temp", t, ["bars", "temp"], [], f"z / T = z / {T:g} = [{', '.join(f'{v:.2f}' for v in z[show][:5])}, …]",
                "temperature", T=f"{T:g}", **base)
        p = softmax(z)
        rec.set(probs=p[show], rest=float(1 - p[show].sum()))
        rec.add("sp_softmax", t, ["bars"], [], f"p = softmax(z / T) = [{', '.join(f'{v:.2f}' for v in p[show][:5])}, …]   Σ = 1",
                "softmax", top=lab[0], pp=f"{p[show[0]] * 100:.0f}", rest=f"{(1 - p[show].sum()) * 100:.1f}", **base)
        q = p.copy()
        if greedy:
            rec.set(kept=q[show], rest=float(1 - q[show].sum()))
            j = int(np.argmax(q))
            w = vocab[j]
            shown = j in show
            rec.add("sp_greedy", t, ["bars", "pick"], ["pick"], f"argmax p = \"{w}\"   (p = {q[j]:.3f})", "greedy",
                    w=w, pw=f"{q[j] * 100:.1f}", pick=(show.index(j) if shown else -1), **base)
        else:
            if 0 < k < len(q):
                cut = np.zeros_like(q)
                cut[order[:k]] = q[order[:k]]
                q = cut / cut.sum()
                rec.set(kept=q[show], rest=float(1 - q[show].sum()))
                rec.add("sp_topk", t, ["bars", "cut"], [], f"p' = p·[w ∈ top-{k}] / {p[order[:k]].sum():.3f}",
                        "top_k", k=k, **base)
            if 0 < tp < 1:
                srt = np.argsort(-q, kind="stable")
                cs = np.cumsum(q[srt])
                keep = srt[: int(np.searchsorted(cs, tp) + 1)]
                cut = np.zeros_like(q)
                cut[keep] = q[keep]
                mass = float(q[keep].sum())
                q = cut / mass
                rec.set(kept=q[show], rest=float(1 - q[show].sum()))
                rec.add("sp_topp", t, ["bars", "cut"], [], f"min |S| : Σ_S p ≥ {tp:g}  →  |S| = {len(keep)},  Σ = {mass:.3f}",
                        "top_p", P=f"{tp:g}", nk=len(keep), **base)
            if not (0 < k < len(p)) and not (0 < tp < 1):
                rec.set(kept=q[show], rest=float(1 - q[show].sum()))
            u = float(rng.uniform())
            j = int(np.searchsorted(np.cumsum(q), u, side="right"))
            j = min(j, len(vocab) - 1)
            w = vocab[j]
            rec.set(u=u)
            shown = j in show
            rec.add("sp_sample", t, ["bars", "needle"], ["pick"], f"u = {u:.3f}  →  \"{w}\"   (p = {q[j]:.3f})", "sampling",
                    u=f"{u:.3f}", w=w, pw=f"{q[j] * 100:.1f}", pick=(show.index(j) if shown else -1), **base)
        text.append(w)
        rec.add("sp_append", t, ["text"], [], " ".join(text), "autoregressive", w=w, text=list(text), labels=lab,
                prev=prev, pick=(show.index(j) if shown else -1))
        rec.clear("u")
        if w == ".":
            break
    rec.add("sp_done", int(length) + 1, ["text"], [], " ".join(text), "generation", text=list(text),
            T=f"{T:g}", k=k)
    return Trace("sampling", rec.frames, {"T": T, "k": k, "p": tp, "greedy": greedy, "lang": L})
