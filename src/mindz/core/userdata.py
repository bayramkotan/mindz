"""Your own data for a lesson: points you click on the canvas, edit in a table or load from a
file, a picture for convolution, a text for tokenization, a corpus for word vectors.

Data are plain JSON-friendly lists so they can live in the settings and in session files:
- "xy"   (linreg, overfit):          [[x, y], …]
- "pts"  (kmeans, diffusion):        [[x, y], …]
- "cls"  (logreg, knn, tree, mlp):   [[x, y, class], …]   class 0 or 1
- "img"  (conv):                     10 rows × 10 numbers in 0…1
- "text" (tokens):                   a string (the text parameter)
- "corpus" (embed):                  a string, sentences separated by full stops or new lines
"""
from __future__ import annotations

import json
import re

import numpy as np

KIND = {"linreg": "xy", "overfit": "xy", "kmeans": "pts", "diffusion": "pts", "logreg": "cls", "knn": "cls",
        "tree": "cls", "mlp": "cls", "conv": "img", "tokens": "text", "embed": "corpus"}
POINT_TOPICS = [t for t, k in KIND.items() if k in ("xy", "pts", "cls")]

# the data window of every point lesson (x0, x1, y0, y1): what the canvas shows
BOUNDS = {"linreg": (-2.6, 4.6, -3.0, 7.0), "overfit": (-1.05, 1.05, -2.1, 2.1), "kmeans": (0.0, 10.0, 0.0, 10.0),
          "diffusion": (-3.2, 3.2, -3.2, 3.2), "logreg": (-1.2, 1.2, -1.2, 1.2), "knn": (-1.25, 1.25, -1.25, 1.25),
          "tree": (-1.25, 1.25, -1.25, 1.25), "mlp": (-1.25, 1.25, -1.25, 1.25)}
MIN_POINTS = {"linreg": 2, "overfit": 4, "kmeans": 2, "diffusion": 3, "logreg": 2, "knn": 2, "tree": 2, "mlp": 2}
MAX_POINTS = 600
IMG = 10


class DataError(ValueError):
    """Data that a lesson cannot use; the message is a key of the interface texts."""


def clamp(topic: str, x: float, y: float) -> tuple[float, float]:
    x0, x1, y0, y1 = BOUNDS[topic]
    return float(min(max(x, x0), x1)), float(min(max(y, y0), y1))


def validate(topic: str, data):
    """Return clean data for ``topic`` or raise DataError."""
    kind = KIND.get(topic)
    if kind is None:
        raise DataError("data_none")
    if kind in ("text", "corpus"):
        text = str(data or "").strip()
        if not text:
            raise DataError("data_empty")
        return text[:20000]
    if kind == "img":
        a = np.asarray(data, dtype=float)
        if a.shape != (IMG, IMG) or not np.all(np.isfinite(a)):
            raise DataError("data_img")
        return np.clip(a, 0.0, 1.0).round(3).tolist()
    out = []
    for row in data or []:
        try:
            vals = [float(v) for v in row]
        except (TypeError, ValueError):
            continue
        if len(vals) < 2 or not all(np.isfinite(vals[:3])):
            continue
        x, y = clamp(topic, vals[0], vals[1])
        if kind == "cls":
            c = 1 if len(vals) > 2 and vals[2] >= 0.5 else 0
            out.append([round(x, 4), round(y, 4), c])
        else:
            out.append([round(x, 4), round(y, 4)])
    out = out[:MAX_POINTS]
    if len(out) < MIN_POINTS[topic]:
        raise DataError("data_few")
    if kind == "cls" and len({r[2] for r in out}) < 2:
        raise DataError("data_classes")
    return out


# ------------------------------------------------------------------ from a lesson's run
def from_trace(topic: str, trace):
    """The data a run used, in the format above (to start editing from what is on screen)."""
    f0 = trace.frames[0].values
    kind = KIND.get(topic)
    if topic == "linreg":
        return [[float(a), float(b)] for a, b in zip(trace.meta["x"], trace.meta["y"])]
    if topic == "overfit":
        xs = list(f0["xt"]) + list(f0["xv"])
        ys = list(f0["yt"]) + list(f0["yv"])
        pts = sorted(zip(xs, ys))
        return [[float(a), float(b)] for a, b in pts]
    if topic == "kmeans":
        return [[float(a), float(b)] for a, b in f0["X"]]
    if topic == "diffusion":
        X = np.asarray(f0["x"])
        if X.shape[1] != 2:
            return []
        return [[float(a), float(b)] for a, b in X]
    if kind == "cls":
        X, y = np.asarray(f0["X"]), np.asarray(f0.get("yc", f0.get("y")))
        return [[float(a), float(b), int(c)] for (a, b), c in zip(X, y)]
    if topic == "conv":
        return np.asarray(f0["img"], float).tolist()
    return None


# ------------------------------------------------------------------ files
def parse_points(text: str, topic: str):
    """Points from CSV / TSV / whitespace text or JSON (a list, {"data": …} or a mindz session)."""
    s = text.strip().lstrip("﻿")
    if s.startswith("[") or s.startswith("{"):
        obj = json.loads(s)
        if isinstance(obj, dict):
            obj = obj.get("data", obj.get("points", obj.get("custom", {}).get(topic) if isinstance(obj.get("custom"), dict)
                                    else None))
        return validate(topic, obj)
    delim = "\t" if "\t" in s else (";" if ";" in s else ",")
    rows = []
    for line in s.splitlines():
        cells = [c.strip() for c in line.split(delim)] if delim in line else line.split()
        try:
            nums = [float(c.replace(",", ".") if delim != "," else c) for c in cells if c]
        except ValueError:
            continue                  # a header or a text line
        if nums:
            rows.append(nums)
    return validate(topic, rows)


def points_csv(topic: str, data) -> str:
    kind = KIND[topic]
    head = "x,y,class" if kind == "cls" else "x,y"
    lines = [head] + [",".join(f"{v:g}" if isinstance(v, float) else str(v) for v in row) for row in data]
    return "\n".join(lines) + "\n"


def image_from_gray(gray) -> list:
    """A 10×10 picture from any grey image array (0 black … 255 white): dark = ink = 1."""
    g = np.asarray(gray, dtype=float)
    if g.ndim != 2 or g.size == 0:
        raise DataError("data_img")
    h, w = g.shape
    out = np.zeros((IMG, IMG))
    for r in range(IMG):
        for c in range(IMG):
            blk = g[r * h // IMG:max(r * h // IMG + 1, (r + 1) * h // IMG),
                    c * w // IMG:max(c * w // IMG + 1, (c + 1) * w // IMG)]
            out[r, c] = blk.mean()
    out = 1.0 - out / 255.0
    lo, hi = out.min(), out.max()
    if hi - lo > 1e-6:
        out = (out - lo) / (hi - lo)
    return out.round(3).tolist()


def corpus_sentences(text: str, lang: str, stop: set):
    """Sentences (lists of words) of a corpus you typed or loaded."""
    from .topics import split_words
    out = []
    for s in re.split(r"[.!?。！？\n]+", text):
        ws = [w for w in split_words(s, lang) if w not in stop]
        if len(ws) >= 2:
            out.append(ws)
    return out
