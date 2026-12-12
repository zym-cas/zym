"""Locate the Batch C12h ``zym`` Python package and put it on ``sys.path``.

The suite must run from a plain checkout: no maturin, no installed wheel. The
release build already produces the extension as ``target/release/lib_zym.so``
whose init symbol is ``PyInit__zym``, so the package is assembled in a scratch
directory with the extension copied in as ``_zym.so``.
"""

from __future__ import annotations

import pathlib
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
PKG_SRC = ROOT / "crates" / "zym-py" / "python" / "zym"
CANDIDATES = (
    ROOT / "target" / "release" / "lib_zym.so",
    ROOT / "target" / "debug" / "lib_zym.so",
)


def _extension() -> pathlib.Path:
    for path in CANDIDATES:
        if path.exists():
            return path
    raise SystemExit(
        "no zym extension found; build it first:\n"
        "  cargo +1.100.1 build --release -p zym-py"
    )


def _stage() -> pathlib.Path:
    """Assemble ``<scratch>/zym/{__init__.py,_zym.so}`` and return the parent."""
    ext = _extension()
    scratch = ROOT / "benchmarks" / "compare" / "opamp_global_opt" / "work" / "py"
    pkg = scratch / "zym"
    stale = not (pkg / "_zym.so").exists() or (
        (pkg / "_zym.so").stat().st_mtime < ext.stat().st_mtime
    )
    if stale:
        if pkg.exists():
            shutil.rmtree(pkg)
        pkg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(PKG_SRC, pkg)
        shutil.copy2(ext, pkg / "_zym.so")
    return scratch




def install() -> pathlib.Path:
    """Make ``import zym`` work and return the scratch parent directory."""
    scratch = _stage()
    if str(scratch) not in sys.path:
        sys.path.insert(0, str(scratch))
    return scratch


install()
