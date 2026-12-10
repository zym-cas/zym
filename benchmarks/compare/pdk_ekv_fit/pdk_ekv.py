"""Shared infrastructure for the open-source PDK -> Zym EKV extraction suite.

Everything here is deliberately dependency-free beyond numpy: the ngspice side
writes plain ``wrdata`` text files, the Zym side talks to the compiled
``zym-circuit`` plans directly.

Layout (all machine-local artefacts live in ``work/`` which is gitignored):

    work/pdk/ciel/sky130A/             sky130 PDK (installed by setup_pdk.sh)
    work/pdk/gf180mcu_fd_pr/           GF180MCU (companion / fallback)
    work/decks/                        generated ngspice decks
    work/data/                         ground-truth + extracted npz
    work/raw/                          raw wrdata dumps
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
WORK = HERE / "work"
DECKS = WORK / "decks"
DATA = WORK / "data"
RAW = WORK / "raw"

SKY130_ROOT = WORK / "pdk" / "ciel" / "sky130A"
SKY130_LIB = SKY130_ROOT / "libs.tech" / "ngspice" / "sky130.lib.spice"
GF180_ROOT = WORK / "pdk" / "gf180mcu_fd_pr"
GF180_DESIGN = GF180_ROOT / "models" / "ngspice" / "design.ngspice"

CORNERS = ("tt", "ff", "ss")


def ensure_dirs() -> None:
    for path in (DECKS, DATA, RAW):
        path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# PDK selection
# ---------------------------------------------------------------------------


@dataclass
class Pdk:
    """Which open-source PDK the pipeline runs on."""

    family: str                    # "sky130" | "gf180mcu"
    vdd: float
    l_analog: float                # metres
    l_min: float                   # metres
    nmos_w: float                  # metres
    pmos_w: float
    nmos_w_min: float
    pmos_w_min: float
    unit_scale: float              # ngspice geometry unit (metres per layout unit)
    corner_names: dict = field(default_factory=lambda: {"tt": "tt", "ff": "ff", "ss": "ss"})

    @property
    def label(self) -> str:
        return f"{self.family} VDD={self.vdd:g}V L={self.l_analog * 1e6:g}/{self.l_min * 1e6:g}um"


# sky130 01v8: `nfet_01v8` / `pfet_01v8` are *subcircuits* over binned BSIM4
# models and `all.spice` sets `.option scale=1.0u`, so instance `w=` / `l=` are
# plain micrometre numbers.
#
# The BSIM4 model library is binned on a fixed (L, W) grid; the W bins of the
# 01v8 devices are
#   0.36 0.39 0.42 0.52 0.54 0.55 0.58 0.60 0.61 0.64 0.65 0.74 0.84 1.0
#   1.26 1.68 2.0 3.0 5.0 7.0   (um)
# so every width used anywhere in this suite is snapped to that grid.  L bins
# are 0.15 0.18 0.25 0.5 1 2 4 8 20 um, and both lengths used here are exact
# bin centres.
SKY130 = Pdk(
    family="sky130",
    vdd=1.8,
    l_analog=0.5e-6,
    l_min=0.15e-6,
    nmos_w=5.0e-6,
    pmos_w=7.0e-6,
    nmos_w_min=2.0e-6,
    pmos_w_min=2.0e-6,
    unit_scale=1e-6,
)

# GF180MCU 03v3: primitive `M` cards, everything in metres.
GF180 = Pdk(
    family="gf180mcu",
    vdd=3.3,
    l_analog=0.5e-6,
    l_min=0.28e-6,
    nmos_w=5.0e-6,
    pmos_w=10.0e-6,
    nmos_w_min=2.0e-6,
    pmos_w_min=4.0e-6,
    unit_scale=1.0,
)

SKY130_W_BINS = (
    0.36e-6, 0.39e-6, 0.42e-6, 0.52e-6, 0.54e-6, 0.55e-6, 0.58e-6, 0.60e-6,
    0.61e-6, 0.64e-6, 0.65e-6, 0.74e-6, 0.84e-6, 1.0e-6, 1.26e-6, 1.68e-6,
    2.0e-6, 3.0e-6, 5.0e-6, 7.0e-6,
)


def snap_width(pdk: Pdk, w: float) -> float:
    """Snaps a width onto the BSIM4 bin grid (identity off sky130)."""
    if pdk.family != "sky130":
        return float(w)
    bins = np.asarray(SKY130_W_BINS)
    return float(bins[int(np.argmin(np.abs(np.log(bins) - np.log(max(w, 1e-9))))) ])


def pdk_available(pdk: Pdk) -> bool:
    if pdk.family == "sky130":
        return SKY130_LIB.is_file()
    return GF180_DESIGN.is_file()


def load_pdk_choice() -> Pdk:
    """Reads the PDK chosen by ``setup_pdk.sh``; defaults to sky130."""
    marker = WORK / "pdk" / "selected.json"
    if marker.is_file():
        family = json.loads(marker.read_text())["family"]
        return SKY130 if family == "sky130" else GF180
    return SKY130 if pdk_available(SKY130) else GF180


# ---------------------------------------------------------------------------
# ngspice driver
# ---------------------------------------------------------------------------


def ngspice_version() -> str:
    out = subprocess.run([NGSPICE, "-v"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "ngspice-" in line:
            return line.strip(" *")
    return "unknown"


NGSPICE = os.environ.get("NGSPICE", shutil.which("ngspice") or "ngspice")


@dataclass
class NgspiceResult:
    tag: str
    deck: Path
    stdout: str
    stderr: str
    wall_s: float
    files: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        text = self.stdout + self.stderr
        bad = ("fatal error", "Error in netlist", "no matching model",
               "Mismatch:", "Cannot compute substitute", "singular matrix")
        return not any(token.lower() in text.lower() for token in bad)


def corner_lib(pdk: Pdk) -> str:
    """The ``.lib`` line selecting the sky130 corner models."""
    return f'.lib "{SKY130_LIB}"'


def include_pdk(pdk: Pdk) -> str:
    if pdk.family == "sky130":
        return ""
    return f'.include "{GF180_DESIGN}"\n.lib "{GF180_ROOT / "models/ngspice/sm141064.ngspice"}"'


def device_line(pdk: Pdk, name: str, d: str, g: str, s: str, b: str, w: float, l: float,
                polarity: str) -> str:
    """One device instantiation in PDK-native syntax."""
    if pdk.family == "sky130":
        subckt = "sky130_fd_pr__nfet_01v8" if polarity == "n" else "sky130_fd_pr__pfet_01v8"
        return f"X{name} {d} {g} {s} {b} {subckt} w={w / 1e-6:.6g} l={l / 1e-6:.6g}"
    device = "nfet_03v3" if polarity == "n" else "pfet_03v3"
    return f"M{name} {d} {g} {s} {b} {device} W={w * 1e6:.6g}u L={l * 1e6:.6g}u"


def run_ngspice(deck: str, tag: str, timeout: float = 900.0) -> NgspiceResult:
    """Runs one batch deck from ``work/`` so ``.spiceinit`` is picked up."""
    ensure_dirs()
    path = DECKS / f"{tag}.cir"
    path.write_text(deck)
    start = time.perf_counter()
    proc = subprocess.run(
        [NGSPICE, "-b", str(path)],
        cwd=str(WORK),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    wall = time.perf_counter() - start
    return NgspiceResult(tag, path, proc.stdout, proc.stderr, wall)


def wrdata_scale(path: Path) -> np.ndarray:
    """The shared sweep axis of a ``wrdata`` dump."""
    raw = np.atleast_2d(np.loadtxt(path))
    return raw[:, 0]


def wrdata(path: Path, n_vectors: int) -> np.ndarray:
    """Reads a ``wrdata`` dump with ``n_vectors`` columns.

    ``wrdata`` emits ``(scale_i, value_i)`` blocks, so the value columns are the
    odd indices.
    """
    raw = np.loadtxt(path)
    raw = np.atleast_2d(raw)
    cols = [raw[:, 2 * i + 1] for i in range(n_vectors)]
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# BSIM4 corner/shape bookkeeping
# ---------------------------------------------------------------------------


def bsim_name(pdk: Pdk, polarity: str) -> str:
    """Internal BSIM4 device name used with ``@m.<...>[param]`` queries."""
    if pdk.family == "sky130":
        model = "nfet_01v8" if polarity == "n" else "pfet_01v8"
        return f"msky130_fd_pr__{model}"
    return "nfet_03v3" if polarity == "n" else "pfet_03v3"


# ---------------------------------------------------------------------------
# device sizing table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Geometry:
    polarity: str        # "n" | "p"
    corner: str          # "tt" | "ff" | "ss"
    length: str          # "analog" | "min"

    @property
    def tag(self) -> str:
        return f"{self.polarity}_{self.corner}_{self.length}"


def sizes(pdk: Pdk) -> list[Geometry]:
    out = []
    for pol in ("n", "p"):
        for corner in CORNERS:
            out.append(Geometry(pol, corner, "analog"))
        out.append(Geometry(pol, "tt", "min"))
    return out


def geometry_of(pdk: Pdk, geom: Geometry) -> tuple[float, float]:
    """``(W, L)`` in metres for a characterisation slot."""
    if geom.length == "analog":
        l = pdk.l_analog
        w = pdk.nmos_w if geom.polarity == "n" else pdk.pmos_w
    else:
        l = pdk.l_min
        w = pdk.nmos_w_min if geom.polarity == "n" else pdk.pmos_w_min
    return snap_width(pdk, w), l


# ---------------------------------------------------------------------------
# DC sweep grid shared by every stage
# ---------------------------------------------------------------------------

VSB_VALUES = (0.0, 0.3, 0.6)
VDS_TRANSFER = 0.5          # fraction of VDD used for the "saturation" curve
VDS_LINEAR = 0.05           # absolute 50 mV triode curve
VGS_STEP = 5e-3             # 5 mV transfer sweep resolution
VDS_STEP = 10e-3            # 10 mV output-family resolution

#: Output-family gate biases as a fraction of ``|VGS|`` sweep range.
VGS_FAMILY = (0.55, 0.65, 0.75, 0.85, 1.0)


def transfer_grid(vdd: float) -> np.ndarray:
    return np.arange(0.0, vdd + VGS_STEP * 0.5, VGS_STEP)


def output_grid(vdd: float) -> np.ndarray:
    return np.arange(0.0, vdd + VDS_STEP * 0.5, VDS_STEP)
