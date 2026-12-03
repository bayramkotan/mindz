"""Write tests/golden.json: reference results of the Python package that the npm
(js/test.js) and crates.io (rust/lib.rs tests) packages must reproduce.

    python tools/make_golden.py
"""
from __future__ import annotations

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mindz.core import topics  # noqa: E402
from mindz.core.rng import Rng  # noqa: E402

LINREG = [dict(lr=0.08, steps=40, noise=0.8, seed=3), dict(lr=0.18, steps=12, noise=1.4, seed=7),
          dict(lr=0.3, steps=40, noise=0.4, seed=1)]
TOKENS = [dict(text=topics.DEFAULT_TEXT["tr"], merges=10, lang="tr"),
          dict(text=topics.DEFAULT_TEXT["en"], merges=10, lang="en"),
          dict(text="Kedi, kediler; kedicik! KEDİLER kedi IŞIK ışıklar", merges=6, lang="tr"),
          dict(text="The newest, NEWER; new! \"news\" (newer)", merges=5, lang="en")]


def linreg_case(c):
    x, y = topics.linreg_data(c["seed"], c["noise"])
    w, b = topics.START_W, topics.START_B
    steps = []
    for k in range(1, c["steps"] + 1):
        _, _, loss, dw, db, w, b = topics.gd_step(x, y, w, b, c["lr"])
        steps.append({"k": k, "loss": loss, "w": w, "b": b})
        if not (abs(w) < 1e3 and abs(b) < 1e3 and loss < 1e6):
            break
    return {"params": c, "x": list(x), "y": list(y), "steps": steps}


def tokens_case(c):
    order, count, split, vocab, history = topics.bpe(c["text"], c["merges"], c["lang"])
    return {"params": c, "words": order, "merges": [[a, b, n] for (a, b), n, *_ in history],
            "split": [split[w] for w in order], "vocab": vocab}


def main():
    r = Rng(42)
    data = {"rng42": [r.next_u32() for _ in range(6)],
            "linreg": [linreg_case(c) for c in LINREG],
            "tokens": [tokens_case(c) for c in TOKENS]}
    out = ROOT / "tests" / "golden.json"
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
