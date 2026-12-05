"""More machine-learning lessons, each a real run recorded step by step.

    logreg   logistic regression: one neuron, its line and the sigmoid
    overfit  polynomial regression of growing degree: training vs validation error, ridge
    knn      k nearest neighbours: distances, the k closest, the vote, the whole map
    tree     a decision tree (CART, Gini): every split, the impurity scan, the regions
"""
from __future__ import annotations

import math

import numpy as np

from .trace import Recorder, Trace, fmt_vec, sigmoid

LIM = 1.25
GRID = 36


def _grid(fn, lim=LIM, n=GRID):
    g = np.linspace(-lim, lim, n)
    gx, gy = np.meshgrid(g, -g)
    return fn(np.c_[gx.ravel(), gy.ravel()]).reshape(n, n)


def bce(p, y) -> float:
    eps = 1e-9
    return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))


# ====================================================================== logistic regression
LG_SNAPS = [1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300]


def logreg_data(seed: int = 4, n: int = 30):
    rng = np.random.default_rng(seed)
    a = rng.normal((-0.45, -0.35), 0.28, (n, 2))
    b = rng.normal((0.45, 0.4), 0.28, (n, 2))
    X = np.clip(np.vstack([a, b]), -1.15, 1.15)
    y = np.r_[np.zeros(n), np.ones(n)]
    return X, y


def _cls(data):
    d = np.array(data, float)
    return d[:, :2], d[:, 2]


def build_logreg(lr=1.0, seed=4, data=None) -> Trace:
    X, y = _cls(data) if data else logreg_data(int(seed))
    lr = float(lr)
    w = np.array([-0.9, 0.6])
    b = 0.3
    rec = Recorder()
    losses = []

    def snap():
        p = sigmoid(X @ w + b)
        rec.set(w=w, b=b, z=X @ w + b, p=p, loss=bce(p, y), acc=float(np.mean((p > .5) == (y > .5))),
                grid=_grid(lambda G: sigmoid(G @ w + b)))
        return p

    rec.set(X=X, yc=y)
    p = snap()
    rec.add("lg_data", 0, ["points"], [], f"n = {len(X)}   y ∈ {{0, 1}}", "classification", n=len(X))
    losses.append(bce(p, y))
    rec.set(losses=np.array(losses))
    rec.add("lg_init", 0, ["line", "region"], [], f"z = w·x + b = {w[0]:.2f}·x₁ + {w[1]:.2f}·x₂ + {b:.2f}",
            "logistic_regression", w1=f"{w[0]:.2f}", w2=f"{w[1]:.2f}", b=f"{b:.2f}")
    i = int(np.argmax(X[:, 0] + X[:, 1]))
    xs = X[i]
    z = float(xs @ w + b)
    rec.set(sx=xs, sz=z)
    rec.add("lg_z", 0, ["sample", "z"], [], f"z = {w[0]:.2f}·{xs[0]:.2f} + {w[1]:.2f}·{xs[1]:.2f} + {b:.2f} = {z:.3f}",
            "neuron", z=f"{z:.3f}")
    rec.set(sp=float(sigmoid(z)))
    rec.add("lg_sigmoid", 0, ["sample", "sig"], [], f"p = σ(z) = 1 / (1 + e^(−{z:.3f})) = {sigmoid(z):.3f}", "sigmoid",
            p=f"{sigmoid(z):.3f}", yv=int(y[i]))
    rec.add("lg_loss", 0, ["loss"], [], f"L = −mean(y·log p + (1−y)·log(1−p)) = {losses[0]:.4f}", "cross_entropy",
            loss=f"{losses[0]:.4f}")
    g = (p - y)
    gw = X.T @ g / len(X)
    gb = float(g.mean())
    rec.set(gw=gw, gb=gb)
    rec.add("lg_grad", 0, ["grad"], ["grad"], f"∂L/∂w = mean((p − y)·x) = {fmt_vec(gw, 3)}\n∂L/∂b = mean(p − y) = {gb:.3f}",
            "gradient")
    w = w - lr * gw
    b = b - lr * gb
    rec.clear("sx", "sz", "sp")
    p = snap()
    losses.append(bce(p, y))
    rec.set(losses=np.array(losses))
    rec.add("lg_update", 1, ["line", "region"], ["grad"], f"w ← w − η·∂L/∂w = {fmt_vec(w, 3)},  b = {b:.3f}   (η = {lr:g})",
            "update", lr=f"{lr:g}")
    rec.clear("gw", "gb")
    ep = 1
    for target in LG_SNAPS[1:]:
        while ep < target:
            p = sigmoid(X @ w + b)
            g = p - y
            w = w - lr * (X.T @ g / len(X))
            b = b - lr * float(g.mean())
            ep += 1
            losses.append(bce(sigmoid(X @ w + b), y))
        snap()
        rec.set(losses=np.array(losses))
        acc = rec.values["acc"]
        rec.add("lg_epoch", ep, ["line", "region"], [], f"#{ep}   L = {losses[-1]:.4f}   ✓ {acc * 100:.0f}%   ‖w‖ = {np.linalg.norm(w):.2f}",
                "epoch", ep=ep, loss=f"{losses[-1]:.4f}", acc=f"{acc * 100:.0f}")
    acc = rec.values["acc"]
    rec.add("lg_done", ep, ["line", "region", "normal"], [], f"w = {fmt_vec(w, 2)}, b = {b:.2f}   ✓ {acc * 100:.0f}%",
            "decision_boundary", acc=f"{acc * 100:.0f}")
    return Trace("logreg", rec.frames, {"sample": i, "lim": LIM, "grid": GRID})


# ====================================================================== overfitting
MAXDEG = 12


def overfit_data(noise: float = 0.25, seed: int = 5, n: int = 12):
    rng = np.random.default_rng(seed)

    def f(x):
        return np.sin(np.pi * x) * 0.9 + 0.3 * x

    xt = np.sort(rng.uniform(-1, 1, n))
    xv = np.sort(rng.uniform(-1, 1, n))
    return xt, f(xt) + rng.normal(0, noise, n), xv, f(xv) + rng.normal(0, noise, n), f


def poly(x, d):
    return np.vander(np.asarray(x, float), d + 1, increasing=True)


def ridge(x, y, d, lam):
    A = poly(x, d)
    reg = lam * np.eye(d + 1)
    reg[0, 0] = 0.0
    return np.linalg.solve(A.T @ A + reg + 1e-12 * np.eye(d + 1), A.T @ y)


def build_overfit(lam=0.0, noise=0.25, seed=5, data=None) -> Trace:
    lam, noise = float(lam), float(noise)
    if data:   # your points: every second one (in x order) is held out for validation
        d = np.array(sorted(map(tuple, data)), float)
        xt, yt, xv, yv, f = d[0::2, 0], d[0::2, 1], d[1::2, 0], d[1::2, 1], None
    else:
        xt, yt, xv, yv, f = overfit_data(noise, int(seed))
    rec = Recorder()
    rec.set(xt=xt, yt=yt, xv=xv, yv=yv)
    rec.add("of_data", 0, ["train", "val"], [], f"n_train = {len(xt)}   n_val = {len(xv)}", "train_val",
            n=len(xt))
    tr_err, va_err = [], []
    xs = np.linspace(-1.05, 1.05, 160)
    for d in range(1, MAXDEG + 1):
        wv = ridge(xt, yt, d, lam)
        et = float(np.mean((poly(xt, d) @ wv - yt) ** 2))
        ev = float(np.mean((poly(xv, d) @ wv - yv) ** 2))
        tr_err.append(et)
        va_err.append(ev)
        rec.set(curve=poly(xs, d) @ wv, tr=np.array(tr_err), va=np.array(va_err), deg=d, et=et, ev=ev,
                wnorm=float(np.linalg.norm(wv[1:])))
        concept = "underfitting" if d <= 2 else ("overfitting" if ev > 1.6 * min(va_err) and d > 4 else "model_capacity")
        rec.add("of_fit", d, ["curve", "errors"], [],
                f"ŷ = w₀ + w₁x + … + w_{d}x^{d}   (λ = {lam:g})\nMSE train = {et:.4f}   MSE val = {ev:.4f}",
                concept, d=d, et=f"{et:.4f}", ev=f"{ev:.4f}")
    best = int(np.argmin(va_err)) + 1
    wv = ridge(xt, yt, best, lam)
    rec.set(curve=poly(xs, best) @ wv, deg=best, et=tr_err[best - 1], ev=va_err[best - 1],
            wnorm=float(np.linalg.norm(wv[1:])))
    rec.add("of_done", MAXDEG + 1, ["curve", "best"], [],
            f"best degree = {best}   MSE val = {va_err[best - 1]:.4f}", "regularization",
            best=best, ev=f"{va_err[best - 1]:.4f}", lam=f"{lam:g}")
    return Trace("overfit", rec.frames, {"xs": xs, "truth": None if f is None else f(xs), "lam": lam, "best": best})


# ====================================================================== k nearest neighbours
def two_class_data(name: str, seed: int, n: int = 40):
    rng = np.random.default_rng(seed)
    if name == "moons":
        t = rng.uniform(0, math.pi, n)
        a = np.c_[np.cos(t), np.sin(t)]
        b = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
        X = np.vstack([a, b]) + rng.normal(0, 0.12, (2 * n, 2))
        X = (X - np.array([0.5, 0.25])) * np.array([0.72, 1.15])
        y = np.r_[np.zeros(n), np.ones(n)]
    elif name == "xor":
        pts, lab = [], []
        for sx in (-1, 1):
            for sy in (-1, 1):
                pts.append(rng.normal((0.5 * sx, 0.5 * sy), 0.2, (n // 2, 2)))
                lab += [1.0 if sx * sy > 0 else 0.0] * (n // 2)
        X, y = np.vstack(pts), np.array(lab)
    else:   # three blobs
        cs = [(-0.55, 0.45), (0.55, 0.5), (0.0, -0.55)]
        X = np.vstack([rng.normal(c, 0.26, (n * 2 // 3, 2)) for c in cs])
        y = np.repeat(np.arange(3.0), n * 2 // 3)
    return np.clip(X, -1.2, 1.2), y


def knn_predict(X, y, Q, k):
    d = np.linalg.norm(Q[:, None, :] - X[None, :, :], axis=2)
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    labs = y[idx].astype(int)
    nc = int(y.max()) + 1
    votes = np.stack([(labs == c).sum(axis=1) for c in range(nc)], axis=1)
    # tie → class of the nearest neighbour among the tied classes
    out = np.empty(len(Q))
    for r in range(len(Q)):
        top = np.flatnonzero(votes[r] == votes[r].max())
        out[r] = next(int(l) for l in labs[r] if l in top)
    return out


def build_knn(k=5, dataset="blobs", seed=3, data=None) -> Trace:
    X, y = _cls(data) if data else two_class_data(dataset, int(seed))
    k = min(int(k), len(X))
    nc = int(y.max()) + 1
    rng = np.random.default_rng(int(seed) + 100)
    queries = rng.uniform(-0.9, 0.9, (3, 2))
    rec = Recorder()
    rec.set(X=X, yc=y)
    rec.add("kn_data", -1, ["points"], [], f"n = {len(X)}   classes = {nc}   k = {k}", "knn", n=len(X), k=k)
    for qi, q in enumerate(queries):
        d = np.linalg.norm(X - q, axis=1)
        order = np.argsort(d, kind="stable")
        rec.set(q=q, dist=d, order=order.astype(float), kk=0)
        rec.add("kn_query", qi, ["query"], [], f"q = ({q[0]:.2f}, {q[1]:.2f})", "knn", qn=qi + 1)
        rec.add("kn_dist", qi, ["query", "lines"], [], f"dᵢ = ‖xᵢ − q‖ = √((x₁ − {q[0]:.2f})² + (x₂ − {q[1]:.2f})²)",
                "distance", qn=qi + 1)
        rec.set(kk=k)
        rec.add("kn_nearest", qi, ["query", "near"], [], f"k = {k}: d ≤ {d[order[k - 1]]:.3f}   "
                + "  ".join(f"{d[j]:.2f}" for j in order[:min(k, 6)]) + (" …" if k > 6 else ""),
                "neighbours", k=k, r=f"{d[order[k - 1]]:.2f}")
        votes = [int(np.sum(y[order[:k]] == c)) for c in range(nc)]
        pred = int(knn_predict(X, y, q[None, :], k)[0])
        rec.set(votes=np.array(votes, float), pred=pred)
        rec.add("kn_vote", qi, ["query", "near", "vote"], [], f"votes = {votes}  →  ŷ = {pred}", "vote",
                k=k, c=pred, votes=" / ".join(map(str, votes)))
        rec.clear("votes", "pred")
    rec.clear("q", "dist", "order", "kk")
    grid = _grid(lambda G: knn_predict(X, y, G, k), lim=LIM, n=60)
    pred = knn_predict(X, y, X, k)
    loo = []
    for i in range(len(X)):
        m = np.ones(len(X), bool)
        m[i] = False
        loo.append(knn_predict(X[m], y[m], X[i:i + 1], k)[0] == y[i])
    acc = float(np.mean(loo))
    rec.set(grid=grid, train_acc=float(np.mean(pred == y)), loo=acc)
    rec.add("kn_map", 3, ["map"], [], f"ŷ(x) for x ∈ [−1.25, 1.25]²,  k = {k}", "decision_boundary", k=k)
    rec.add("kn_done", 4, ["map"], [], f"train ✓ {np.mean(pred == y) * 100:.0f}%   LOO ✓ {acc * 100:.0f}%",
            "k_tradeoff", k=k, tr=f"{np.mean(pred == y) * 100:.0f}", lo=f"{acc * 100:.0f}")
    return Trace("knn", rec.frames, {"k": k, "nc": nc, "queries": queries, "lim": LIM})


# ====================================================================== decision tree
def gini(y, nc):
    if len(y) == 0:
        return 0.0
    p = np.bincount(y.astype(int), minlength=nc) / len(y)
    return float(1 - np.sum(p * p))


def best_split(X, y, nc):
    """Best (feature, threshold) by weighted Gini; also the scan of both features for the view."""
    best = (None, None, gini(y, nc), None)
    scans = []
    n = len(y)
    for f in (0, 1):
        xs = np.unique(X[:, f])
        ths = (xs[:-1] + xs[1:]) / 2 if len(xs) > 1 else np.array([])
        sc = []
        for t in ths:
            m = X[:, f] <= t
            g = (m.sum() * gini(y[m], nc) + (~m).sum() * gini(y[~m], nc)) / n
            sc.append((float(t), g))
            if g < best[2] - 1e-12:
                best = (f, float(t), g, None)
        scans.append(sc)
    return best[0], best[1], best[2], scans


def build_tree(depth=3, dataset="moons", seed=2, data=None) -> Trace:
    depth = int(depth)
    X, y = _cls(data) if data else two_class_data(dataset, int(seed))
    nc = int(y.max()) + 1
    rec = Recorder()
    rec.set(X=X, yc=y)
    nodes = [{"id": 0, "box": (-LIM, LIM, -LIM, LIM), "idx": np.arange(len(X)), "depth": 0, "parent": -1,
              "split": None, "leaf": True}]

    def node_meta():
        out = []
        for nd in nodes:
            yy = y[nd["idx"]]
            counts = np.bincount(yy.astype(int), minlength=nc).tolist()
            out.append({"id": nd["id"], "box": nd["box"], "depth": nd["depth"], "parent": nd["parent"],
                        "split": nd["split"], "leaf": nd["leaf"], "counts": counts, "major": int(np.argmax(counts)),
                        "gini": gini(yy, nc)})
        return out

    rec.add("tr_data", -1, ["points"], [], f"n = {len(X)}   Gini = 1 − Σ pₖ² = {gini(y, nc):.3f}", "decision_tree",
            nodes=node_meta(), cur=0, g=f"{gini(y, nc):.3f}")
    queue = [0]
    step = 0
    while queue:
        nid = queue.pop(0)
        nd = nodes[nid]
        yy = y[nd["idx"]]
        if nd["depth"] >= depth or gini(yy, nc) == 0 or len(yy) < 4:
            continue
        f, t, g, scans = best_split(X[nd["idx"]], yy, nc)
        if f is None:
            continue
        g0 = gini(yy, nc)
        rec.add("tr_scan", step, ["node", "scan"], [], f"#{nid}: n = {len(yy)}, G = {g0:.3f}\n"
                f"x{'₁₂'[f]} ≤ {t:.2f}  →  G_split = {g:.3f}", "gini",
                nodes=node_meta(), cur=nid, scans=scans, f=f, th=t, g0=f"{g0:.3f}", g=f"{g:.3f}", nid=nid,
                feat=f"x{'₁₂'[f]}", thr=f"{t:.2f}")
        x0, x1, y0, y1 = nd["box"]
        m = X[nd["idx"], f] <= t
        lb = (x0, t, y0, y1) if f == 0 else (x0, x1, y0, t)
        rb = (t, x1, y0, y1) if f == 0 else (x0, x1, t, y1)
        nd["split"] = (f, t)
        nd["leaf"] = False
        for box, sel in ((lb, nd["idx"][m]), (rb, nd["idx"][~m])):
            nodes.append({"id": len(nodes), "box": box, "idx": sel, "depth": nd["depth"] + 1, "parent": nid,
                          "split": None, "leaf": True})
            queue.append(len(nodes) - 1)
        rec.add("tr_split", step, ["node", "split"], ["split"], f"x{'₁₂'[f]} ≤ {t:.2f}:  {int(m.sum())} ← | → {int((~m).sum())}   "
                f"ΔGini = {g0 - g:.3f}", "split", nodes=node_meta(), cur=nid, f=f, th=t,
                feat=f"x{'₁₂'[f]}", thr=f"{t:.2f}", gain=f"{g0 - g:.3f}")
        step += 1

    def predict(P):
        out = np.empty(len(P))
        for r, pnt in enumerate(P):
            nid = 0
            while not nodes[nid]["leaf"]:
                f, t = nodes[nid]["split"]
                kids = [c for c in nodes if c["parent"] == nid]
                nid = kids[0]["id"] if pnt[f] <= t else kids[1]["id"]
            out[r] = int(np.argmax(np.bincount(y[nodes[nid]["idx"]].astype(int), minlength=nc)))
        return out

    acc = float(np.mean(predict(X) == y))
    leaves = sum(1 for nd in nodes if nd["leaf"])
    rec.add("tr_done", step, ["regions"], [], f"#leaves = {leaves}   depth ≤ {depth}   ✓ {acc * 100:.0f}%", "tree_depth",
            nodes=node_meta(), cur=-1, acc=f"{acc * 100:.0f}", leaves=leaves, depth=depth)
    return Trace("tree", rec.frames, {"nc": nc, "lim": LIM, "depth": depth})
