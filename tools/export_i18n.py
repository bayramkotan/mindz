"""Write rust/i18n.json: interface texts, step narration, concepts and lessons in all ten languages,
taken from the Python package, so the Rust desktop app speaks exactly like the Python one.

    python tools/export_i18n.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mindz.core import glossary, lessons, topics  # noqa: E402
from mindz.core.i18n import LANGS, PHASES, UI, is_rtl, lang_name, locale, ui  # noqa: E402


def dump() -> dict:
    from mindz.gui.theme import THEME_ORDER, THEMES
    out = {"langs": list(LANGS), "topics": topics.TOPICS,
           "chapters": [[ch, keys] for ch, keys in topics.CHAPTERS],
           "params": {t: {k: [kind, spec, default] for k, (kind, spec, default) in ps.items()}
                      for t, ps in topics.PARAMS.items()},
           "themes": {k: THEMES[k] for k in THEME_ORDER}, "theme_order": list(THEME_ORDER), "data": {}}
    for L in LANGS:
        ui_keys = UI["en"].keys()
        d = {"name": lang_name(L), "rtl": is_rtl(L),
             "ui": {k: ui(L, k) for k in ui_keys},
             "phases": {k: list(PHASES[L][k] if L in PHASES else
                                                                locale(L).get("phases", {}).get(k, PHASES["en"][k]))
                        for k in PHASES["en"]},
             "concepts": {k: {f: glossary.get(k, L)[f] for f in ("title", "simple", "detail", "math")}
                          for k in glossary.G},
             "lessons": {}}
        for t in topics.TOPICS:
            steps, quiz = lessons.lesson(t, L)
            d["lessons"][t] = {"steps": [[s["title"], s["text"], s["phase"]] for s in steps],
                               "q": quiz["q"], "options": quiz["options"], "answer": quiz["answer"]}
        out["data"][L] = d
    return out


if __name__ == "__main__":
    p = ROOT / "rust" / "i18n.json"
    p.write_text(json.dumps(dump(), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(p, p.stat().st_size)
