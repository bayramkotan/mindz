"""The npm (js/) and crates.io (rust/) packages: same version, same name, same reference results."""
import json
import pathlib
import re
import subprocess
import sys

from mindz import __version__

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_versions_match_everywhere():
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    cargo = re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1)
    npm = json.loads((ROOT / "package.json").read_text())["version"]
    lock = re.search(r'name = "mindz"\nversion = "([^"]+)"', (ROOT / "Cargo.lock").read_text()).group(1)
    assert __version__ == pyproject == cargo == npm == lock


def test_package_names_are_mindz():
    # npm refuses "mindz" as too similar to existing names, so npm uses mindz-js (like qubitz-js)
    pkg = json.loads((ROOT / "package.json").read_text())
    assert pkg["name"] == "mindz-js" and "mindz" in pkg["bin"]
    assert re.search(r'^name = "mindz"', (ROOT / "Cargo.toml").read_text(), re.M)
    assert re.search(r'^name = "mindz"', (ROOT / "pyproject.toml").read_text(), re.M)


def test_golden_file_is_up_to_date(tmp_path):
    before = (ROOT / "tests" / "golden.json").read_text(encoding="utf-8")
    subprocess.check_call([sys.executable, str(ROOT / "tools" / "make_golden.py")], stdout=subprocess.DEVNULL)
    assert (ROOT / "tests" / "golden.json").read_text(encoding="utf-8") == before
