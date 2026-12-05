"""Command line: ``mindz`` / ``mz``.

No arguments opens the window. Subcommands work in a terminal:

    mz topics                          list the topics
    mz run linreg --lr 0.18            print every step of a run with its numbers
    mz run tokens --text "low lower lowest" --merges 5
    mz run sampling --temperature 1.5 --top-k 5
    mz concepts                        list every concept key
    mz explain gradient --level math
    mz update                          upgrade mindz with this Python's pip
    mz -v | -V | --version
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

from . import __version__

VERSION_FLAGS = {"-v", "-V", "--version", "--Version", "-version", "--v", "--V"}


def _plain(s: str) -> str:
    s = s.replace("<br>", "\n").replace("<sub>", "").replace("</sub>", "").replace("<sup>", "^").replace("</sup>", "")
    s = re.sub(r"<[^>]+>", "", s)
    return s.replace("&lt;", "<").replace("&gt;", ">").replace("&nbsp;", " ")


def _num(v: str):
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in VERSION_FLAGS for a in argv):
        print(f"mindz {__version__}")
        return 0
    if not argv or argv[0] == "gui":
        from .gui.app import run
        return run()

    from .core import glossary, topics
    from .core.i18n import LANGS, phase, ui
    from .settings import system_lang

    ap = argparse.ArgumentParser(prog="mindz", description="Learn AI step by step: ML, neural networks, NLP, Transformers")
    ap.add_argument("--lang", choices=list(LANGS), default=None, help="tr, en, az, de, fr, es, ru, ar, fa or zh")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("topics")
    r = sub.add_parser("run")
    r.add_argument("topic", choices=topics.TOPICS)
    for key in sorted({k for p in topics.PARAMS.values() for k in p}):
        r.add_argument("--" + key.replace("_", "-"), dest=key, default=None)
    sub.add_parser("concepts")
    e = sub.add_parser("explain")
    e.add_argument("concept")
    e.add_argument("--level", choices=glossary.LEVELS, default="detail")
    sub.add_parser("update")
    # --lang may stand anywhere on the line
    lang_arg = None
    rest = []
    it = iter(argv)
    for a in it:
        if a == "--lang":
            lang_arg = next(it, None)
        elif a.startswith("--lang="):
            lang_arg = a.split("=", 1)[1]
        else:
            rest.append(a)
    args = ap.parse_args(rest)
    lang = lang_arg if lang_arg in LANGS else system_lang()

    if args.cmd == "topics":
        for ch, keys in topics.CHAPTERS:
            print(ui(lang, "ch_" + ch))
            for k in keys:
                print(f"  {k:10s} {ui(lang, k)} — {ui(lang, k + '_sub')}")
        return 0
    if args.cmd == "run":
        params = {}
        for key, (kind, _, _) in topics.PARAMS[args.topic].items():
            v = getattr(args, key, None)
            if v is None:
                continue
            if kind == "bool":
                params[key] = str(v).lower() in ("1", "true", "yes", "on")
            elif kind in ("text", "start"):
                params[key] = v
            else:
                params[key] = _num(v)
        tr = topics.build(args.topic, lang=lang, **params)
        for k, fr in enumerate(tr.frames, 1):
            title = _plain(phase(lang, fr.phase, **fr.extra)[0])
            lines = fr.formula.split("\n")
            print(f"{k:3d}  {title:34s} {lines[0]}")
            for extra in lines[1:]:
                print(" " * 40 + extra)
        return 0
    if args.cmd == "concepts":
        for k in glossary.keys():
            print(f"{k:20s} {_plain(glossary.get(k, lang)['title'])}")
        return 0
    if args.cmd == "explain":
        try:
            g = glossary.get(args.concept, lang)
        except KeyError:
            print(f"unknown concept: {args.concept}  (see: mindz concepts)", file=sys.stderr)
            return 2
        print(_plain(g["title"]))
        print()
        print(_plain(g[args.level]))
        return 0
    if args.cmd == "update":
        return subprocess.call([sys.executable, "-m", "pip", "install", "-U", "mindz"])
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
