"""User settings in a small JSON file (read once at start, written on change)."""
from __future__ import annotations

import json
import locale
import os
import sys
from pathlib import Path

DEFAULTS = {
    "lang": None,          # None → system language on first start
    "theme": "mint",
    "level": "simple",
    "speed_i": 3,
    "loop": False,
    "topic": "linreg",
    "params": {},          # topic → {parameter: value}
    "show_left": True,
    "show_right": True,
    "geometry": None,
    "ui_font": None,
    "mono_font": None,
    "ui_scale": 1.0,
    "diagram_scale": 1.0,
}


def config_dir() -> Path:
    if sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "mindz"


def system_lang() -> str:
    try:
        loc = (locale.getlocale()[0] or os.environ.get("LANG", "")).lower()
    except ValueError:
        loc = os.environ.get("LANG", "").lower()
    from .core.i18n import LANGS
    code = loc[:2]
    if "turkish" in loc:
        code = "tr"
    return code if code in LANGS else "en"


class Settings(dict):
    def __init__(self, path: Path | None = None) -> None:
        super().__init__(DEFAULTS)
        self.path = path or (config_dir() / "settings.json")
        try:
            self.update(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        self["params"] = {k: dict(v) for k, v in (self.get("params") or {}).items() if isinstance(v, dict)}
        if not self.get("lang"):
            self["lang"] = system_lang()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self, indent=2, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass
