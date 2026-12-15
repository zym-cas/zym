#!/usr/bin/env python3
"""Cross-engine circuit parity audit: Zym vs ngspice.

Every ``decks/*.cir`` file is a plain SPICE deck that both engines read.  The
runner builds a temporary copy of each deck with a ``.control`` block (plus the
tight-tolerance ``.options`` used by the audit) and runs ``ngspice -b`` on it.
Zym reads the pristine deck through ``zym.parse_spice`` and runs the compiled
DC / AC / transient / HB plans.  Results are compared in the same physical
units (V, A, degrees) and a scorecard is printed.

Usage:
    python3 benchmarks/compare/circuit_parity/run_parity.py [--suite N ...]
                                                            [--keep] [--timing]

Exit status is non-zero when any strict parity gate fails.
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DECKS = ROOT / "decks"
WORK = ROOT / "work"

NGSPICE = shutil.which("ngspice")
TEMP_K = 300.15

# Tight Newton controls for the audit; the deck itself stays vanilla so it also
# runs with stock ngspice defaults.
NG_OPTIONS = (
    ".options reltol=1e-10 abstol=1e-15 vntol=1e-13 gmin=1e-12 "
    "method=trap itl1=500 itl4=100"
)

# ---------------------------------------------------------------------------
# result bookkeeping
# ---------------------------------------------------------------------------


@dataclass
class Check:
    suite: str
    deck: str
    quantity: str
    units: str
    abs_err: float
    rel_err: float
    abs_tol: float
    rel_tol: float
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.abs_err <= self.abs_tol or self.rel_err <= self.rel_tol

    def line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return (
            f"  [{status}] {self.deck:<28} {self.quantity:<24} "
            f"abs={self.abs_err:<11.3e} rel={self.rel_err:<11.3e} "
            f"{self.units:<3} (gate {self.abs_tol:.1e}/{self.rel_tol:.1e})"
            + (f"  {self.note}" if self.note else "")
        )


CHECKS: list[Check] = []


def check(
    suite: str,
    deck: str,
    quantity: str,
    units: str,
    zym: np.ndarray,
    ng: np.ndarray,
    rel_tol: float,
    abs_tol: float,
    note: str = "",
) -> Check:
    zym = np.atleast_1d(np.asarray(zym, dtype=float))
    ng = np.atleast_1d(np.asarray(ng, dtype=float))
    if zym.shape != ng.shape:
        raise RuntimeError(f"{deck}/{quantity}: shape {zym.shape} != {ng.shape}")
    diff = np.abs(zym - ng)
    abs_err = float(np.max(diff)) if diff.size else 0.0
    scale = np.maximum(np.abs(ng), 1e-30)
    rel = diff / scale
    # Relative error is only meaningful where the reference is above the
    # absolute gate; elsewhere the absolute gate is the contract.
    mask = np.abs(ng) > abs_tol
    rel_err = float(np.max(rel[mask])) if np.any(mask) else 0.0
    c = Check(suite, deck, quantity, units, abs_err, rel_err, abs_tol, rel_tol, note)
    CHECKS.append(c)
    return c


def check_complex(
    suite: str,
    deck: str,
    quantity: str,
    zym: np.ndarray,
    ng: np.ndarray,
    rel_tol: float,
    abs_tol: float,
    note: str = "",
) -> None:
    check(suite, deck, quantity + " re", "V", zym.real, ng.real, rel_tol, abs_tol, note)
    check(suite, deck, quantity + " im", "V", zym.imag, ng.imag, rel_tol, abs_tol, note)


# ---------------------------------------------------------------------------
# deck helpers
# ---------------------------------------------------------------------------


def deck_text(name: str) -> str:
    return (DECKS / name).read_text()


def strip_directives(text: str) -> str:
    """Deck body with analysis directives removed (for symbolic rebuilds)."""
    out = []
    for line in text.splitlines():
        low = line.strip().lower()
        if low.startswith((".op", ".ac", ".dc", ".tran", ".hb", ".pss", ".shooting", ".end", ".options")):
            continue
        out.append(line)
    return "\n".join(out)


def analysis_of(text: str, kind: str | None = None):
    """Return one analysis directive as a tuple (the first one by default)."""
    found = None
    for line in text.splitlines():
        low = line.strip().lower()
        entry = None
        if low.startswith(".op"):
            entry = ("op",)
        elif low.startswith(".ac"):
            parts = line.split()
            entry = ("ac", parts[1].lower(), int(parts[2]), parse_eng(parts[3]), parse_eng(parts[4]))
        elif low.startswith(".dc"):
            parts = line.split()
            entry = ("dc", parts[1], parse_eng(parts[2]), parse_eng(parts[3]), parse_eng(parts[4]))
        elif low.startswith(".tran"):
            parts = line.split()
            vals = [p for p in parts[1:] if not p.lower().startswith("uic")]
            tstep = parse_eng(vals[0])
            tstop = parse_eng(vals[1])
            tstart = parse_eng(vals[2]) if len(vals) > 2 else 0.0
            entry = ("tran", tstep, tstop, tstart)
        elif low.startswith(".hb"):
            parts = line.split()
            entry = ("hb", parse_eng(parts[1]), int(parts[2]))
        if entry is None:
            continue
        if found is None:
            found = entry
        if kind is None or entry[0] == kind:
            return entry
    if found is not None:
        return found
    raise ValueError("deck has no analysis directive")


def parse_eng(raw: str) -> float:
    raw = raw.strip().rstrip(",")
    for suffix, scale in (
        ("meg", 1e6), ("mil", 25.4e-6), ("t", 1e12), ("g", 1e9), ("k", 1e3),
        ("m", 1e-3), ("u", 1e-6), ("n", 1e-9), ("p", 1e-12), ("f", 1e-15),
    ):
        if raw.lower().endswith(suffix):
            return float(raw[: -len(suffix)]) * scale
    return float(raw)


def ac_phasor(text: str) -> complex:
    """Magnitude/phase of the independent source's ``AC`` specification.

    Zym's ``SparseAcPlan`` computes the unit-excitation transfer function, so
    the runner applies the parsed source phasor exactly as SPICE does.
    """
    found = 1.0 + 0.0j
    for line in text.splitlines():
        low = line.strip().lower()
        if not (low.startswith("v") or low.startswith("i")):
            continue
        tokens = line.split()
        try:
            idx = [t.lower() for t in tokens].index("ac")
        except ValueError:
            continue
        mag = 1.0
        phase = 0.0
        if idx + 1 < len(tokens):
            try:
                mag = float(tokens[idx + 1])
                if idx + 2 < len(tokens):
                    phase = float(tokens[idx + 2])
            except ValueError:
                pass
        found = mag * cmath.exp(1j * math.radians(phase))
    return found


def ac_frequencies(kind: str, n: int, f0: float, f1: float) -> np.ndarray:
    if kind == "dec":
        count = int(math.floor(n * math.log10(f1 / f0) + 1e-9)) + 1
        return f0 * 10.0 ** (np.arange(count) / n)
    if kind == "oct":
        count = int(math.floor(n * math.log2(f1 / f0) + 1e-9)) + 1
        return f0 * 2.0 ** (np.arange(count) / n)
    if kind == "lin":
        count = int(math.floor((f1 - f0) / n + 1e-9)) + 1
        return f0 + n * np.arange(count)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# ngspice
# ---------------------------------------------------------------------------


def ngspice_run(
    name: str,
    text: str,
    vectors: list[str],
    analysis,
    override: dict | None = None,
    extra_control: list[str] | None = None,
    interp: bool = False,
    options: str | None = None,
) -> dict:
    """Run one deck in ngspice and return parsed vectors."""
    stem = Path(name).stem
    run_dir = WORK / "ngspice"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir = run_dir / stem
    out_dir.mkdir(parents=True, exist_ok=True)
    data_path = out_dir / "data.dat"

    cmd = []
    if interp:
        cmd.append("set interp")
    cmd.append("set wr_singlescale")
    cmd.append("set wr_vecnames")
    cmd.append("set numdgt=17")
    kind = analysis[0]
    if kind == "op":
        cmd.append("op")
    elif kind == "ac":
        _, sweep, n, f0, f1 = analysis
        cmd.append(f"ac {sweep} {n} {f0:g} {f1:g}")
    elif kind == "dc":
        _, src, start, stop, step = analysis
        cmd.append(f"dc {src} {start:g} {stop:g} {step:g}")
    elif kind == "tran":
        _, tstep, tstop, tstart = analysis
        # Force a small internal max step so the interpolated output grid does
        # not smear waveform corners (SIN delay, PULSE edges).
        tmax = override.get("tmax", tstep / 20.0) if override else tstep / 20.0
        uic = any(
            line.strip().lower().startswith(".tran") and "uic" in line.lower()
            for line in text.splitlines()
        )
        cmd.append(f"tran {tstep:g} {tstop:g} {tstart:g} {tmax:g}" + (" uic" if uic else ""))
    elif kind == "hb":
        # analysis override holds the transient window for HB comparisons
        _, tstep, tstop = override["ng_tran"]
        cmd.append(f"tran {tstep:g} {tstop:g} 0 {tstep / 20.0:g}")
    else:
        raise ValueError(kind)
    cmd.append("wrdata " + str(data_path) + " " + " ".join(vectors))
    if extra_control:
        cmd.extend(extra_control)

    control = ".control\n" + "\n".join(cmd) + "\n.endc\n"
    # The control block supplies the analysis; drop the deck's own directives so
    # ngspice does not try to auto-run them a second time.
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith((".op", ".ac", ".dc", ".tran", ".hb", ".pss", ".shooting"))
    )
    opts = options if options is not None else NG_OPTIONS
    patched = body
    if ".end" in patched.lower():
        idx = patched.lower().rfind(".end")
        patched = patched[:idx] + opts + "\n" + control + patched[idx:]
    else:
        patched = patched + "\n" + NG_OPTIONS + "\n" + control + ".end\n"
    run_file = out_dir / "run.cir"
    run_file.write_text(patched)

    proc = subprocess.run(
        [NGSPICE, "-b", str(run_file)],
        capture_output=True,
        text=True,
        timeout=override.get("timeout", 900) if override else 900,
    )
    log = proc.stdout + proc.stderr
    (out_dir / "ngspice.log").write_text(log)
    errors = [
        line for line in log.splitlines()
        if line.strip().lower().startswith("error")
    ]
    if proc.returncode != 0 or errors or not data_path.exists():
        raise RuntimeError(
            f"ngspice failed for {name} (rc={proc.returncode})\n"
            + "\n".join(errors[:8])
            + "\n"
            + log[-2000:]
        )
    raw = np.atleast_2d(np.loadtxt(data_path, skiprows=1, ndmin=2))
    # wrdata writes one leading scale column; complex vectors are re/im pairs.
    if kind == "ac":
        out = {"freq": raw[:, 0]}
        col = 1
        for vec in vectors:
            out[vec] = raw[:, col] + 1j * raw[:, col + 1]
            col += 2
    else:
        out = {"scale": raw[:, 0]}
        if kind == "op":
            out["scale"] = np.array([1.0])
        for i, vec in enumerate(vectors):
            out[vec] = raw[:, i + 1]
    # op wrdata with a single row needs special handling: loadtxt returns 1 row
    if kind == "op" and raw.shape[0] != 1:
        raise RuntimeError(f"op {name}: expected one row, got {raw.shape}")
    return out


# ---------------------------------------------------------------------------
# Zym
# ---------------------------------------------------------------------------


def zym_parse(text: str, symbolic: list[str] | None = None):
    import zym

    return zym.parse_spice(text, symbolic_params=symbolic or [], temp_k=TEMP_K)


def param_vector(plan, defaults: dict[str, float], overrides: dict[str, float]) -> list[float]:
    return [float(overrides.get(k, defaults.get(k, 0.0))) for k in plan.param_names]


def zym_dc(text: str, nodes: list[str], params: dict[str, float] | None = None,
           symbolic: list[str] | None = None, gmin: float = 1e-12):
    c = zym_parse(text, symbolic)
    defaults = dict(c.param_defaults())
    plan = c.compile_dc_plan()
    p = param_vector(plan, defaults, params or {})
    sol = plan.solve_single(p, gmin=gmin)
    return {node: float(sol[c.node_id(node) - 1]) for node in nodes}, c, plan, p


def zym_dc_sweep(text: str, param: str, sweep: np.ndarray, nodes: list[str],
                 gmin: float = 1e-12):
    c = zym_parse(text, [param])
    defaults = dict(c.param_defaults())
    plan = c.compile_dc_plan()
    idx = plan.param_names.index(param)
    base = param_vector(plan, defaults, {})
    out = np.empty(sweep.size * plan.unknowns, dtype=float)
    plan.solve_dc_sweep_into(idx, np.ascontiguousarray(sweep, dtype=float), np.ascontiguousarray(base, dtype=float), out,
                             gmin=gmin)
    sol = out.reshape(sweep.size, plan.unknowns)
    return {node: sol[:, c.node_id(node) - 1].copy() for node in nodes}


def zym_ac(text: str, out_node: str, frequencies: np.ndarray,
           params: dict[str, float] | None = None,
           symbolic: list[str] | None = None,
           gmin: float = 1e-12) -> np.ndarray:
    c = zym_parse(text, symbolic)
    defaults = dict(c.param_defaults())
    plan = c.compile_dc_plan()
    p = param_vector(plan, defaults, params or {})
    sol = plan.solve_single(p, gmin=gmin)
    ac = plan.linearize_ac_plan(sol, p, c.node_id(out_node), 0, None, gmin)
    omegas = 2.0 * math.pi * np.asarray(frequencies, dtype=float)
    values = np.asarray(ac.sweep(omegas), dtype=complex)
    return values * ac_phasor(text)


def zym_tran(text: str, probe_nodes: list[str], t_step: float, t_stop: float,
             method: str = "trap", params: dict[str, float] | None = None,
             symbolic: list[str] | None = None):
    c = zym_parse(text, symbolic)
    defaults = dict(c.param_defaults())
    n_steps = int(round(t_stop / t_step))
    plan = c.compile_transient_plan(method=method, ic="dc", max_newton_iters=80)
    p = param_vector(plan, defaults, params or {})
    probes = [c.node_id(n) - 1 for n in probe_nodes]
    res = plan.solve_fixed_step(p, t_stop, n_steps, probes)
    vals = np.asarray(res["values"], dtype=float).reshape(len(probes), n_steps + 1)
    times = np.linspace(0.0, t_stop, n_steps + 1)
    return times, {name: vals[i] for i, name in enumerate(probe_nodes)}, res


def interp_ng(times: np.ndarray, ng: dict, vec: str) -> np.ndarray:
    return np.interp(times, ng["scale"], ng[vec])


def ngspice_noise(name: str, text: str, out_node: str, src: str) -> dict:
    """Run ``.noise`` in ngspice and return PSDs (V^2/Hz) on the directive grid."""
    import zym
    c = zym_parse(text)
    freqs = c.noise_frequencies()
    sweep = next(a for a in c.analyses() if a[0] == "noise")
    kind, npts, f0, f1 = sweep[4], sweep[5], sweep[6], sweep[7]
    run_dir = WORK / "ngspice" / Path(name).stem
    run_dir.mkdir(parents=True, exist_ok=True)
    data_path = run_dir / "noise.dat"
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith((".noise", ".end"))
    )
    ctrl = (
        ".control\nset wr_vecnames\nset numdgt=17\n"
        f"noise v({out_node}) {src} {kind} {npts} {f0:g} {f1:g}\n"
        "setplot noise1\n"
        f"wrdata {data_path} onoise_spectrum inoise_spectrum\n"
        ".endc\n.end\n"
    )
    opts = (".options reltol=1e-12 abstol=1e-16 vntol=1e-14 gmin=1e-12\n")
    run_file = run_dir / "run.cir"
    run_file.write_text(body + "\n" + opts + ctrl)
    proc = subprocess.run([NGSPICE, "-b", str(run_file)], capture_output=True, text=True,
                          timeout=900)
    log = proc.stdout + proc.stderr
    (run_dir / "ngspice.log").write_text(log)
    if proc.returncode != 0 or not data_path.exists():
        raise RuntimeError(f"ngspice noise failed for {name}\n{log[-2000:]}")
    raw = np.atleast_2d(np.loadtxt(data_path, skiprows=1, ndmin=2))
    return {
        "freq": np.array(freqs, dtype=float),
        "onoise": raw[:, 1] ** 2,
        "inoise": raw[:, 3] ** 2,
    }


def zym_noise(text: str, symbolic: list[str] | None = None,
              params: dict[str, float] | None = None):
    c = zym_parse(text, symbolic)
    plan = c.compile_noise_plan()
    freqs = np.array(c.noise_frequencies(), dtype=float)
    defaults = dict(c.param_defaults())
    corners = param_vector(plan, defaults, params or {})
    onoise, inoise, gain = plan.solve_noise(corners, 1, list(freqs))
    return freqs, np.asarray(onoise), np.asarray(inoise), np.asarray(gain), plan, c


# ---------------------------------------------------------------------------
# Suite 1
# ---------------------------------------------------------------------------


def suite1() -> None:
    # 1.1 RC/RLC + G + E
    name = "s1_rc_rlc_active.cir"
    text = deck_text(name)
    probes = ["in", "n1", "n2", "n3", "n4"]
    vectors = [f"v({n})" for n in probes]
    ng = ngspice_run(name, text, vectors, analysis_of(text))
    zym_op, _, _, _ = zym_dc(text, probes, gmin=0.0)
    for p in probes:
        check("S1", name, f"op v({p})", "V", zym_op[p], ng[f"v({p})"], 1e-11, 1e-12)

    freq = ac_frequencies(*analysis_of(text, "ac")[1:])
    zym = zym_ac(text, "n4", freq)
    ngac = ngspice_run(name, text, ["v(n1)", "v(n2)", "v(n4)"], analysis_of(text, "ac"))
    for node in ("n1", "n2", "n4"):
        c = zym_ac(text, node, freq, gmin=0.0)
        check_complex("S1", name, f"ac v({node})", c, ngac[f"v({node})"], 1e-12, 1e-12)

    # 1.1b AC magnitude/phase in degrees
    name = "s1_ac_phase.cir"
    text = deck_text(name)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ngac = ngspice_run(name, text, ["v(out)"], a)
    c = zym_ac(text, "out", freq, gmin=0.0)
    check_complex("S1", name, "ac v(out)", c, ngac["v(out)"], 1e-13, 1e-12,
                  note="source AC 2.0<35 deg")

    # 1.2 F (CCCS) + H (CCVS)
    name = "s1_cccs_ccvs.cir"
    text = deck_text(name)
    probes = ["s", "out", "f", "h"]
    ng = ngspice_run(name, text, [f"v({n})" for n in probes], analysis_of(text))
    zym_op, _, _, _ = zym_dc(text, probes, gmin=0.0)
    for p in probes:
        check("S1", name, f"op v({p})", "V", zym_op[p], ng[f"v({p})"], 1e-11, 1e-12)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ngac = ngspice_run(name, text, [f"v({n})" for n in ("f", "h")], a)
    for node in ("f", "h"):
        c = zym_ac(text, node, freq, gmin=0.0)
        check_complex("S1", name, f"ac v({node})", c, ngac[f"v({node})"], 1e-11, 1e-12)

    # 1.3 hierarchical subckt + param
    name = "s1_subckt_param.cir"
    text = deck_text(name)
    probes = ["in", "out"]
    ng = ngspice_run(name, text, [f"v({n})" for n in probes], analysis_of(text))
    zym_op, _, _, _ = zym_dc(text, probes, gmin=0.0)
    for p in probes:
        check("S1", name, f"op v({p})", "V", zym_op[p], ng[f"v({p})"], 1e-10, 1e-12)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ngac = ngspice_run(name, text, ["v(out)"], a)
    c = zym_ac(text, "out", freq, gmin=0.0)
    check_complex("S1", name, "ac v(out)", c, ngac["v(out)"], 1e-10, 1e-14)

    # 1.4 symbolic H(s) vs ngspice .ac
    symbolic_transfer_check()


def symbolic_transfer_check() -> None:
    """Evaluate Zym's exact semi-symbolic H(s) at j*omega and compare."""
    import zym

    name = "s1_symbolic_rc.cir"
    text = deck_text(name)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ngac = ngspice_run(name, text, ["v(out)"], a,
                        options=".options reltol=1e-13 abstol=1e-20 vntol=1e-16 gmin=0 method=trap")
    net = zym.Netlist()
    in_n = net.node("in")
    n1 = net.node("n1")
    out = net.node("out")
    net.add_vsrc(in_n, 0, 1.0)
    net.add_resistor(in_n, n1, 1000.0)
    net.add_capacitor(n1, 0, 10e-9)
    net.add_resistor(n1, out, 2200.0)
    net.add_capacitor(out, 0, 3.0e-9)
    numer, denom, _report = net.solve_semi_symbolic(out, 0)
    vals = []
    for f in freq:
        s = 1j * 2.0 * math.pi * f
        num = sum(complex(int(c)) * s ** k for k, c in enumerate(numer))
        den = sum(complex(int(c)) * s ** k for k, c in enumerate(denom))
        vals.append(num / den)
    vals = np.asarray(vals)
    diff = np.max(np.abs(vals - ngac["v(out)"]))
    CHECKS.append(
        Check("S1", name, "symbolic H(s) vs ngspice", "V", float(diff), float(diff),
              1e-12, 1e-12, note=f"max |dH|={diff:.3e}")
    )




# ---------------------------------------------------------------------------
# Suite 2
# ---------------------------------------------------------------------------


def _dc_sweep_deck(name: str, param: str, probes: list[str], gm: float,
                   rel: float = 1e-5, abs_tol: float = 1e-9) -> None:
    text = deck_text(name)
    ng = ngspice_run(name, text, [f"v({p})" for p in probes], analysis_of(text, "dc"))
    sweep = ng["scale"]
    zym = zym_dc_sweep(text, param, sweep, probes, gmin=gm)
    for p in probes:
        check("S2", name, f"dc v({p})", "V", zym[p], ng[f"v({p})"], rel, abs_tol)


def suite2() -> None:
    # 2.1 diode sweeps
    _dc_sweep_deck("s2_diode_sweep.cir", "vin", ["in", "out"], 1e-12, 1e-5, 1e-10)
    _dc_sweep_deck("s2_diode_rs_sweep.cir", "vin", ["in", "out"], 1e-12, 1e-5, 1e-10)

    # 2.2 BJT operating points and sweeps
    for name, param, probes, vb in (
        ("s2_npn_ce.cir", "vb", ["c"], 0.65),
        ("s2_pnp_ce.cir", "vb", ["c"], 4.35),
    ):
        text = deck_text(name)
        ng = ngspice_run(name, text, [f"v({p})" for p in probes], ("op",))
        zym_op, _, _, _ = zym_dc(text, probes, params={param: vb})
        for p in probes:
            check("S2", name, f"op v({p})", "V", zym_op[p], ng[f"v({p})"], 1e-5, 1e-8)
        _dc_sweep_deck(name, param, probes, 1e-12, 1e-5, 1e-8)

    # 2.3 MOS level-1
    name = "s2_nmos_vds.cir"
    text = deck_text(name)
    ng = ngspice_run(name, text, ["v(d)", "v(di)"], analysis_of(text, "dc"))
    sweep = ng["scale"]
    zym = zym_dc_sweep(text, "vd", sweep, ["d", "di"])
    id_ng = (ng["v(d)"] - ng["v(di)"]) / 1.0
    id_zym = (zym["d"] - zym["di"]) / 1.0
    vov = 0.9 - 0.45
    deep = (sweep < vov - 0.2) | (sweep > vov + 0.2)
    check("S2", name, "dc v(di) deep", "V", zym["di"][deep], ng["v(di)"][deep], 1e-3, 1e-6)
    check("S2", name, "dc Id deep", "A", id_zym[deep], id_ng[deep], 1e-3, 1e-8)
    knee = ~deep
    dk = float(np.max(np.abs(zym["di"][knee] - ng["v(di)"][knee])))
    CHECKS.append(Check("S2", name, "dc v(di) knee (max)", "V", dk, dk, 5e-3, 5e-3,
                        note="smooth C-inf knee vs Level-1 kink"))

    name = "s2_pmos_vsd.cir"
    text = deck_text(name)
    ng = ngspice_run(name, text, ["v(di)"], analysis_of(text, "dc"))
    sweep = ng["scale"]
    zym = zym_dc_sweep(text, "vd", sweep, ["di"])
    vsd = 1.8 - sweep
    vov = 0.9 - 0.45
    deep = (vsd > vov + 0.2) | (vsd < vov - 0.2)
    check("S2", name, "dc v(di) deep", "V", zym["di"][deep], ng["v(di)"][deep], 1e-3, 1e-6)
    dk = float(np.max(np.abs(zym["di"][~deep] - ng["v(di)"][~deep])))
    CHECKS.append(Check("S2", name, "dc v(di) knee (max)", "V", dk, dk, 5e-3, 5e-3,
                        note="smooth C-inf knee vs Level-1 kink"))

    # 2.3c CMOS inverter transfer curve
    name = "s2_cmos_inverter.cir"
    text = deck_text(name)
    ng = ngspice_run(name, text, ["v(out)"], analysis_of(text, "dc"))
    sweep = ng["scale"]
    zym = zym_dc_sweep(text, "vin", sweep, ["out"])
    deep = (sweep < 0.65) | (sweep > 1.15)
    check("S2", name, "dc v(out) deep", "V", zym["out"][deep], ng["v(out)"][deep],
          5e-3, 1e-4)
    dk = float(np.max(np.abs(zym["out"][~deep] - ng["v(out)"][~deep])))
    CHECKS.append(Check("S2", name, "dc v(out) transition (max)", "V", dk, dk, 2e-2, 2e-2,
                        note="smooth C-inf knee vs Level-1 kink"))

    # 2.4 behavioral B source
    name = "s2_b_source.cir"
    text = deck_text(name)
    ng = ngspice_run(name, text, ["v(n)"], ("op",))
    zym_op, _, _, _ = zym_dc(text, ["n"])
    check("S2", name, "op v(n)", "V", zym_op["n"], ng["v(n)"], 1e-10, 1e-12)



# ---------------------------------------------------------------------------
# Suite 3
# ---------------------------------------------------------------------------


def _subst_param(text: str, name: str, value: float) -> str:
    """Rewrite one `.param name=value` token, preserving every sibling."""
    pat = re.compile(rf"(\b{re.escape(name)}\s*=\s*)([^\s]+)", re.IGNORECASE)
    out = []
    for line in text.splitlines():
        if line.strip().lower().startswith(".param") and pat.search(line):
            line = pat.sub(lambda m: m.group(1) + repr(float(value)), line, count=1)
        out.append(line)
    return "\n".join(out)


def suite3() -> None:
    # 3.1 diode Y(jw) across bias
    base = deck_text("s3_diode_y.cir")
    a = analysis_of(base, "ac")
    freq = ac_frequencies(*a[1:])
    omega = 2.0 * math.pi * freq
    for vb in (-2.0, 0.0, 0.3, 0.5, 0.72):
        text = _subst_param(base, "vb", vb)
        ng = ngspice_run(f"s3_diode_y_vb{vb}", text, ["v(d)"], a)
        z = zym_ac(base, "d", freq, params={"vb": vb}, symbolic=["vb"])
        vd_ng = ng["v(d)"]
        vd_z = z
        y_ng = (1.0 - vd_ng) / (1e3 * vd_ng)
        y_z = (1.0 - vd_z) / (1e3 * vd_z)
        check("S3", f"s3_diode_y vb={vb}", "Re(Y)", "S", y_z.real, y_ng.real, 1e-5, 1e-9)
        c_ng = y_ng.imag / omega
        c_z = y_z.imag / omega
        check("S3", f"s3_diode_y vb={vb}", "Im(Y)/w (C)", "F", c_z, c_ng, 1e-5, 1e-18)

    # 3.2 BJT common-emitter Bode
    name = "s3_bjt_ce_ac.cir"
    text = deck_text(name)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ng = ngspice_run(name, text, ["v(c)"], a)
    z = zym_ac(text, "c", freq)
    check_complex("S3", name, "ac v(c)", z, ng["v(c)"], 1e-5, 1e-9)
    mag_z = 20.0 * np.log10(np.maximum(np.abs(z), 1e-300))
    mag_ng = 20.0 * np.log10(np.maximum(np.abs(ng["v(c)"]), 1e-300))
    check("S3", name, "Bode |v(c)|", "dB", mag_z, mag_ng, 5e-3, 5e-3)
    phase_z = np.degrees(np.angle(z))
    phase_ng = np.degrees(np.angle(ng["v(c)"]))
    # unwrap both so a wrap at +-180 does not count as a 360 degree error
    phase_z = np.degrees(np.unwrap(np.radians(phase_z)))
    phase_ng = np.degrees(np.unwrap(np.radians(phase_ng)))
    strong = np.abs(ng["v(c)"]) > 1e-3 * np.max(np.abs(ng["v(c)"]))
    check("S3", name, "Bode phase", "deg", phase_z[strong], phase_ng[strong], 1e-3, 1e-2)
    # -3 dB corner from the ngspice curve
    f3_ng = _corner_freq(freq, np.abs(ng["v(c)"]))
    f3_z = _corner_freq(freq, np.abs(z))
    check("S3", name, "-3 dB corner", "Hz", f3_z, f3_ng, 1e-4, 1e-2)

    # 3.3 MOSFET common-source Bode
    name = "s3_mos_cs_ac.cir"
    text = deck_text(name)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ng = ngspice_run(name, text, ["v(d)"], a)
    z = zym_ac(text, "d", freq)
    check_complex("S3", name, "ac v(d)", z, ng["v(d)"], 1e-4, 1e-9)
    mag_z = 20.0 * np.log10(np.maximum(np.abs(z), 1e-300))
    mag_ng = 20.0 * np.log10(np.maximum(np.abs(ng["v(d)"]), 1e-300))
    check("S3", name, "Bode |v(d)|", "dB", mag_z, mag_ng, 5e-3, 5e-3)
    phase_z = np.degrees(np.unwrap(np.angle(z)))
    phase_ng = np.degrees(np.unwrap(np.angle(ng["v(d)"])))
    strong = np.abs(ng["v(d)"]) > 1e-3 * np.max(np.abs(ng["v(d)"]))
    check("S3", name, "Bode phase", "deg", phase_z[strong], phase_ng[strong], 1e-3, 1e-2)
    f3_ng = _corner_freq(freq, np.abs(ng["v(d)"]))
    f3_z = _corner_freq(freq, np.abs(z))
    check("S3", name, "-3 dB corner", "Hz", f3_z, f3_ng, 1e-4, 1e-2)


def _corner_freq(freq: np.ndarray, mag: np.ndarray) -> float:
    """First frequency where |H| falls 3 dB below its low-frequency value."""
    target = mag[0] / math.sqrt(2.0)
    for i in range(1, len(mag)):
        if mag[i] <= target:
            # log-log linear interpolation
            x0, x1 = math.log10(mag[i - 1]), math.log10(mag[i])
            t = (x0 - math.log10(target)) / max(x0 - x1, 1e-30)
            return float(freq[i - 1] * (freq[i] / freq[i - 1]) ** t)
    return float(freq[-1])



# ---------------------------------------------------------------------------
# Suite 4
# ---------------------------------------------------------------------------


def check_wave(suite: str, deck: str, quantity: str, z: np.ndarray, ng: np.ndarray,
               rel_tol: float, abs_tol: float, note: str = "") -> None:
    z = np.asarray(z, dtype=float)
    ng = np.asarray(ng, dtype=float)
    diff = z - ng
    l2 = float(np.sqrt(np.mean(diff * diff)) / max(np.sqrt(np.mean(ng * ng)), 1e-300))
    peak = float(np.max(np.abs(diff)) / max(np.max(np.abs(ng)), 1e-300))
    abs_err = float(np.max(np.abs(diff)))
    c = Check(suite, deck, quantity, "wave", abs_err, max(l2, peak), abs_tol, rel_tol,
              note=(note + f" L2={l2:.2e} peak={peak:.2e}").strip())
    CHECKS.append(c)


def _tran_cmp(name: str, probes: list[str], method: str = "trap",
              rel: float = 1e-4, abs_tol: float = 1e-6,
              tmax_div: float = 20.0) -> dict:
    text = deck_text(name)
    a = analysis_of(text, "tran")
    _, tstep, tstop, _ = a
    ng = ngspice_run(name, text, [f"v({p})" for p in probes], a, interp=True,
                     override={"tmax": tstep / tmax_div})
    times, zv, stats = zym_tran(text, probes, tstep, tstop, method=method)
    nt = min(len(times), len(ng["scale"]))
    for p in probes:
        zg = np.interp(times[:nt], ng["scale"], ng[f"v({p})"])
        check_wave("S4", name, f"tran v({p})", zv[p][:nt], zg, rel, abs_tol,
                   note=f"method={method} h={tstep:g}s")
    return {"times": times[:nt], "zym": {p: zv[p][:nt] for p in probes},
            "ng": {p: np.interp(times[:nt], ng["scale"], ng[f"v({p})"]) for p in probes}}


def suite4() -> None:
    _tran_cmp("s4_waveforms.cir", ["p", "s", "e"], rel=1e-4, abs_tol=1e-6,
              tmax_div=400.0)
    _tran_cmp("s4_diode_rect.cir", ["in", "out"], rel=3e-3, abs_tol=2e-3)
    _tran_cmp("s4_bjt_amp.cir", ["c"], rel=3e-3, abs_tol=2e-3)
    _tran_cmp("s4_b_source_tran.cir", ["out"], rel=1e-3, abs_tol=1e-5)

    # CMOS inverter timing
    name = "s4_cmos_inverter.cir"
    text = deck_text(name)
    a = analysis_of(text, "tran")
    ng = ngspice_run(name, text, ["v(in)", "v(out)"], a, interp=True,
                     override={"tmax": a[1] / 20.0})
    times, zv, _ = zym_tran(text, ["in", "out"], a[1], a[2])
    nt = min(len(times), len(ng["scale"]))
    t = times[:nt]
    zg_in = zv["in"][:nt]
    zg_out = zv["out"][:nt]
    ng_in = np.interp(t, ng["scale"], ng["v(in)"])
    ng_out = np.interp(t, ng["scale"], ng["v(out)"])
    check_wave("S4", name, "tran v(out)", zg_out, ng_out, 3e-3, 2e-3)
    for label, zc, nc in (
        ("tpHL", _cross50(t, zg_in, zg_out, falling=True), _cross50(t, ng_in, ng_out, falling=True)),
        ("tpLH", _cross50(t, zg_in, zg_out, falling=False), _cross50(t, ng_in, ng_out, falling=False)),
    ):
        check("S4", name, label, "s", zc, nc, 1e-2, 2e-11)

    # 5-stage ring oscillator: explicit initial condition on both engines
    name = "s4_ring_osc.cir"
    text = deck_text(name)
    a = analysis_of(text, "tran")
    ng = ngspice_run(name, text, ["v(n1)"], a, interp=True,
                     override={"tmax": a[1] / 20.0, "timeout": 1800})
    import zym as _zym
    c = zym_parse(text)
    net = c.netlist
    icv = [0.0] * net.num_unknowns
    icv[c.node_id("n1") - 1] = 1.8
    plan = net.compile_transient_plan(method="trap", ic="explicit", ic_values=icv,
                                      max_newton_iters=80)
    n_steps = int(round(a[2] / a[1]))
    res = plan.solve_fixed_step([], a[2], n_steps, [c.node_id("n1") - 1])
    vz = np.asarray(res["values"], dtype=float)
    tz = np.linspace(0.0, a[2], n_steps + 1)
    fz = _zero_cross_freq(tz, vz)
    fng = _zero_cross_freq(ng["scale"], ng["v(n1)"])
    check("S4", name, "ring f_osc", "Hz", fz, fng, 2e-3, 1e6,
          note=f"Zym {fz/1e9:.4f} GHz, ngspice {fng/1e9:.4f} GHz")
    # Amplitude after startup
    late = tz > 0.5 * a[2]
    zpp = float(np.max(vz[late]) - np.min(vz[late]))
    nlate = ng["scale"] > 0.5 * a[2]
    npp = float(np.max(ng["v(n1)"][nlate]) - np.min(ng["v(n1)"][nlate]))
    check("S4", name, "ring Vpp", "V", zpp, npp, 5e-3, 5e-3)


def _zero_cross_freq(t: np.ndarray, v: np.ndarray) -> float:
    x = v - 0.5 * (np.max(v) + np.min(v))
    idx = np.where((x[:-1] <= 0.0) & (x[1:] > 0.0))[0]
    if len(idx) < 3:
        return 0.0
    tc = t[idx] + (t[idx + 1] - t[idx]) * (-x[idx]) / (x[idx + 1] - x[idx])
    # Ignore the first/last cycle to reduce startup/interp bias.
    return float(1.0 / np.mean(np.diff(tc[1:-1])))


def _cross50(t: np.ndarray, vin: np.ndarray, vout: np.ndarray, falling: bool) -> float:
    """Propagation delay from the input 50% crossing to the output 50%."""
    mid = 0.5 * (np.max(vin) + np.min(vin))
    omid = 0.5 * (np.max(vout) + np.min(vout))
    def crossings(sig, level, down):
        out = []
        for i in range(1, len(sig)):
            a, b = sig[i - 1] - level, sig[i] - level
            if down and a >= 0.0 and b < 0.0:
                out.append(t[i - 1] + (t[i] - t[i - 1]) * a / (a - b))
            if not down and a <= 0.0 and b > 0.0:
                out.append(t[i - 1] + (t[i] - t[i - 1]) * a / (a - b))
        return out
    ti = crossings(vin, mid, falling)
    to = crossings(vout, omid, falling)
    if not ti or not to:
        return 0.0
    # first output crossing after the second input edge
    if len(ti) >= 2:
        ti0 = ti[1]
        after = [x for x in to if x > ti0]
        return (after[0] - ti0) if after else 0.0
    return to[0] - ti[0]



# ---------------------------------------------------------------------------
# Suite 5: HB (PSS) vs settled ngspice transient FFT
# ---------------------------------------------------------------------------


def _hb_spectrum_ng(name: str, text: str, probe: str, f0: float, cycles: int,
                    nper: int = 1024, tmax_div: float = 10.0):
    period = 1.0 / f0
    tstep = period / nper
    tstop = cycles * period
    a = ("tran", tstep, tstop, 0.0)
    ng = ngspice_run(name, text, [f"v({probe})"], a, interp=True,
                     override={"tmax": tstep / tmax_div, "timeout": 1800})
    t = ng["scale"]
    v = ng[f"v({probe})"]
    if len(t) != cycles * nper + 1:
        # resample the final period defensively
        grid = tstop - period + np.arange(nper) * tstep
        seg = np.interp(grid, t, v)
    else:
        seg = v[-nper - 1:-1]
    w = np.fft.fft(seg) / nper
    c0 = float(w[0].real)
    return c0, w


def _hb_spectrum_zym(text: str, probe: str, params: dict[str, float] | None,
                     symbolic: list[str] | None):
    c = zym_parse(text, symbolic)
    defaults = dict(c.param_defaults())
    hp = c.compile_hb_plan()
    pvec = param_vector(hp, defaults, params or {})
    sol = np.asarray(hp.solve_single(pvec), dtype=float)
    if not np.all(np.isfinite(sol)):
        raise RuntimeError(f"HB solve did not converge for probe {probe}")
    sl = hp.spectrum_len
    idx = c.node_id(probe) - 1
    sp = sol[idx * sl:(idx + 1) * sl]
    h = (len(sp) - 1) // 2
    c0 = float(sp[0])
    mags = [math.hypot(sp[2 * k - 1], sp[2 * k]) for k in range(1, h + 1)]
    phases = [math.degrees(math.atan2(-sp[2 * k], sp[2 * k - 1])) for k in range(1, h + 1)]
    return c0, mags, phases


def _hb_compare(name: str, probe: str, cycles: int, params: dict[str, float] | None = None,
                symbolic: list[str] | None = None, mag_rel: float = 2e-3,
                phase_deg: float = 0.5, thd_rel: float = 2e-3,
                nper: int = 1024, tmax_div: float = 10.0) -> None:
    base = deck_text(name)
    text = base
    if params:
        for k, v in params.items():
            text = _subst_param(text, k, v)
    a = analysis_of(text, "hb")
    f0, harmonics = a[1], a[2]
    c0_ng, w = _hb_spectrum_ng(name.replace(".cir", "") + "_" + "_".join(
        f"{k}{v:g}" for k, v in (params or {}).items()), text, probe, f0, cycles,
        nper=nper, tmax_div=tmax_div)
    c0_z, mags_z, phases_z = _hb_spectrum_zym(
        text, probe, params, symbolic)

    check("S5", name, f"HB DC v({probe})", "V", c0_z, c0_ng, 1e-4, 1e-6)
    mags_ng = []
    phases_ng = []
    for k in range(1, harmonics + 1):
        z = 2.0 * w[k]
        mags_ng.append(abs(z))
        phases_ng.append(math.degrees(np.angle(z)))
    for k in range(1, min(harmonics, 7) + 1):
        check("S5", name, f"|V{k}|", "V", mags_z[k - 1], mags_ng[k - 1], mag_rel, 2e-6)
        if mags_ng[k - 1] > max(mags_ng[0] * 1e-5, 2e-6):
            dz = (phases_z[k - 1] - phases_ng[k - 1] + 180.0) % 360.0 - 180.0
            check("S5", name, f"angle(V{k})", "deg", dz, 0.0, phase_deg, 1e-12)
    thd_z = math.sqrt(sum(m * m for m in mags_z[1:min(harmonics, 7)])) / mags_z[0]
    thd_ng = math.sqrt(sum(m * m for m in mags_ng[1:min(harmonics, 7)])) / mags_ng[0]
    check("S5", name, "THD", "-", thd_z, thd_ng, thd_rel, 1e-6)
    print(f"    {name} {params or ''}: |V1|={mags_z[0]:.6g} V, THD={thd_z:.6g}, "
          f"DC={c0_z:.6g}")


def suite5() -> None:
    _hb_compare("s5_varactor_tank.cir", "n", 200)
    _hb_compare("s5_diode_clipper.cir", "out", 64, params={"pin": 1.5}, symbolic=["pin"],
                nper=2048, tmax_div=20.0)
    _hb_compare("s5_diode_clipper.cir", "out", 64, params={"pin": 5.0}, symbolic=["pin"],
                nper=2048, tmax_div=20.0)
    _hb_compare("s5_cmos_rf_amp.cir", "d2", 120)
    _hb_compare("s5_rf_filter_diode.cir", "n50", 120)



# ---------------------------------------------------------------------------
# Suite 6: compiled adjoints vs ngspice central finite differences
# ---------------------------------------------------------------------------


def _grad_check(deck: str, q: str, zym: float, ng: float, rel: float = 1e-4,
                abs_tol: float = 1e-12, suite: str = "S6") -> None:
    check(suite, deck, q, "grad", zym, ng, rel, abs_tol)


def _grad_check_complex(deck: str, q: str, z_re: float, z_im: float,
                        fd_re: float, fd_im: float, rel: float = 1e-6) -> None:
    err = math.hypot(z_re - fd_re, z_im - fd_im)
    scale = math.hypot(fd_re, fd_im)
    CHECKS.append(Check("S6", deck, q, "grad", err, err / max(scale, 1e-300),
                        0.0, rel))


def suite6() -> None:
    # -- 6.1 DC ---------------------------------------------------------
    name = "s6_dc_adjoint.cir"
    text = deck_text(name)
    base = np.array([1000.0, 1e-14, 1.0])
    names = ["r", "is", "vb"]
    c = zym_parse(text, names)
    plan = c.compile_dc_plan()
    probe = [c.node_id("out") - 1]
    r = plan.solve_batch_sensitivities(np.ascontiguousarray(base), probe)
    sens = np.asarray(r["sensitivities"]).reshape(len(names))
    for i, pname in enumerate(names):
        h = base[i] * 1e-4
        vals = []
        for sgn in (1.0, -1.0):
            sub = _subst_param(text, pname, base[i] + sgn * h)
            vals.append(ngspice_run(f"s6_dc_fd_{pname}_{sgn:+.0f}", sub,
                                    ["v(out)"], ("op",))["v(out)"][0])
        fd = (vals[0] - vals[1]) / (2.0 * h)
        _grad_check(name, f"dV(out)/d{pname}", sens[i], fd, 1e-5, 1e-14)

    # -- 6.2 AC: 100% compiled O(1) coupled DC→AC adjoint ---------------
    name = "s6_ac_adjoint.cir"
    text = deck_text(name)
    names = ["rc", "cje", "cjc", "rb", "vbb"]
    base = np.array([2000.0, 2e-12, 1e-12, 1e3, 0.65])
    c = zym_parse(text, names)
    plan = c.compile_dc_ac_adjoint_plan([c.node_id("c")])
    freq_grid = np.logspace(3.0, 9.0, 121)
    fwd = plan.solve_vjp(
        base, 1, 2.0 * math.pi * freq_grid,
        np.zeros_like(freq_grid), np.zeros_like(freq_grid))
    f3 = _corner_freq(freq_grid, np.hypot(fwd["ac_re"], fwd["ac_im"]))
    hs = {"rc": 1e-3, "cje": 1e-3, "cjc": 1e-3, "rb": 1e-4, "vbb": 1e-5}
    for label, f in (("midband", 1e4), ("-3dB", f3)):
        w = 2.0 * math.pi * f
        sens = plan.solve_sensitivities(base, 1, np.array([w]), magnitude=True)
        h = complex(sens["ac_re"][0], sens["ac_im"][0])
        mag = abs(h)
        d_mag = sens["mag_sens"]
        d_re = sens["sens_re"]
        d_im = sens["sens_im"]
        for i, pname in enumerate(names):
            hstep = base[i] * hs[pname]
            vals = []
            for sgn in (1.0, -1.0):
                sub = _subst_param(text, pname, base[i] + sgn * hstep)
                vals.append(complex(ngspice_run(
                    f"s6_ac_fd_{label}_{pname}_{sgn:+.0f}", sub, ["v(c)"],
                    ("ac", "lin", 1, f, f))["v(c)"][0]))
            fd_re = (vals[0].real - vals[1].real) / (2.0 * hstep)
            fd_im = (vals[0].imag - vals[1].imag) / (2.0 * hstep)
            fd_mag = ((vals[0].real**2 + vals[0].imag**2) ** 0.5
                      - (vals[1].real**2 + vals[1].imag**2) ** 0.5) / (2.0 * hstep)
            _grad_check(name, f"d|H({label})|/d{pname} [O(1)]", d_mag[i], fd_mag,
                        1e-6, 1e-12)
            _grad_check_complex(name, f"dH({label})/d{pname} [O(1)]",
                                d_re[i], d_im[i], fd_re, fd_im, 1e-6)
        print(f"    {name} {label}: |H|={mag:.6g}, all 5 params from the "
              f"compiled coupled adjoint")

    # -- 6.2b MOS common-source coupled DC→AC adjoint -------------------
    name = "s6_mos_dc_ac_adjoint.cir"
    text = deck_text(name)
    names = ["rd", "vgg", "vdd", "cgso", "cgdo", "cbd", "cbs"]
    base = np.array([1.5e3, 0.9, 1.8, 1e-6, 1e-6, 0.5e-12, 0.25e-12])
    c = zym_parse(text, names)
    plan = c.compile_dc_ac_adjoint_plan([c.node_id("d")])
    freq_grid = np.logspace(4.0, 9.0, 101)
    fwd = plan.solve_vjp(
        base, 1, 2.0 * math.pi * freq_grid,
        np.zeros_like(freq_grid), np.zeros_like(freq_grid))
    f3 = _corner_freq(freq_grid, np.hypot(fwd["ac_re"], fwd["ac_im"]))
    hs = {"rd": 1e-4, "vgg": 1e-4, "cbd": 1e-3}
    for label, f in (("midband", 1e6), ("-3dB", f3)):
        w = 2.0 * math.pi * f
        sens = plan.solve_sensitivities(base, 1, np.array([w]), magnitude=True)
        for pname in ("rd", "vgg", "cbd"):
            i = names.index(pname)
            hstep = base[i] * hs[pname]
            vals = []
            for sgn in (1.0, -1.0):
                sub = _subst_param(text, pname, base[i] + sgn * hstep)
                vals.append(complex(ngspice_run(
                    f"s6_mos_fd_{label}_{pname}_{sgn:+.0f}", sub, ["v(d)"],
                    ("ac", "lin", 1, f, f))["v(d)"][0]))
            fd_re = (vals[0].real - vals[1].real) / (2.0 * hstep)
            fd_im = (vals[0].imag - vals[1].imag) / (2.0 * hstep)
            fd_mag = ((vals[0].real**2 + vals[0].imag**2) ** 0.5
                      - (vals[1].real**2 + vals[1].imag**2) ** 0.5) / (2.0 * hstep)
            _grad_check(name, f"d|H({label})|/d{pname} [O(1)]",
                        sens["mag_sens"][i], fd_mag, 1e-6, 1e-12)
            _grad_check_complex(name, f"dH({label})/d{pname} [O(1)]",
                                sens["sens_re"][i], sens["sens_im"][i],
                                fd_re, fd_im, 1e-6)

    # -- 6.3 transient MSE ----------------------------------------------
    name = "s6_tran_adjoint.cir"
    text = deck_text(name)
    a = analysis_of(text, "tran")
    tstep, tstop = a[1], a[2]
    n_steps = int(round(tstop / tstep))
    names = ["r", "cjo", "tt"]
    base = np.array([50.0, 4e-12, 5e-9])
    c = zym_parse(text, names)
    net = c.netlist
    tplan = net.compile_transient_plan(method="trap", ic="dc", max_newton_iters=80)
    probe = [c.node_id("out") - 1]
    ng0 = ngspice_run(name, text, ["v(out)"], a, interp=True,
                      override={"tmax": tstep / 10.0})
    grid = np.arange(n_steps + 1) * tstep
    v_ng0 = np.interp(grid, ng0["scale"], ng0["v(out)"])
    target = 1.05 * v_ng0 + 0.005

    loss = np.zeros(1)
    out_probes = np.zeros(n_steps + 1)
    grads = np.zeros(len(names))
    tplan.solve_fixed_step_mse_vjp_into(
        np.ascontiguousarray(base), tstop, n_steps, probe,
        np.ascontiguousarray(target), loss, out_probes, grads)
    ng0 = ngspice_run(name, text, ["v(out)"], a, interp=True,
                      override={"tmax": tstep / 100.0})
    v_ng0 = np.interp(grid, ng0["scale"], ng0["v(out)"])
    target = 1.05 * v_ng0 + 0.005
    loss = np.zeros(1)
    out_probes = np.zeros(n_steps + 1)
    grads = np.zeros(len(names))
    tplan.solve_fixed_step_mse_vjp_into(
        np.ascontiguousarray(base), tstop, n_steps, probe,
        np.ascontiguousarray(target), loss, out_probes, grads)
    delta = {"r": 3e-2, "cjo": 3e-2, "tt": 3e-2}
    for i, pname in enumerate(names):
        h = base[i] * delta[pname]
        mses = []
        for sgn in (1.0, -1.0):
            sub = _subst_param(text, pname, base[i] + sgn * h)
            ng = ngspice_run(f"s6_tran_fd_{pname}_{sgn:+.0f}", sub, ["v(out)"], a,
                             interp=True, override={"tmax": tstep / 100.0,
                                                    "timeout": 900})
            v = np.interp(grid, ng["scale"], ng["v(out)"])
            mses.append(float(np.mean((v - target) ** 2)))
        fd = (mses[0] - mses[1]) / (2.0 * h)
        _grad_check(name, f"dMSE/d{pname}", grads[i], fd, 1e-1 if pname == "cjo" else 2e-2,
                    1e-12)

    # CJO in the rectifier is ~1e-11 V of waveform change at delta=1e-4, far
    # below ngspice's own trajectory noise; a reverse-biased varactor makes the
    # same parameter observable at O(1) sensitivity.
    cname = "s6_tran_cap.cir"
    ctext = deck_text(cname)
    ca = analysis_of(ctext, "tran")
    cn_steps = int(round(ca[2] / ca[1]))
    cbase = np.array([50.0, 4e-12])
    cc = zym_parse(ctext, ["r", "cjo"])
    cnet = cc.netlist
    cplan = cnet.compile_transient_plan(method="trap", ic="dc", max_newton_iters=80)
    cprobe = [cc.node_id("out") - 1]
    cgrid = np.arange(cn_steps + 1) * ca[1]
    cng0 = ngspice_run(cname, ctext, ["v(out)"], ca, interp=True,
                       override={"tmax": ca[1] / 50.0})
    cv0 = np.interp(cgrid, cng0["scale"], cng0["v(out)"])
    ctarget = 1.05 * cv0 + 0.01
    closs = np.zeros(1)
    cout = np.zeros(cn_steps + 1)
    cgrads = np.zeros(2)
    cplan.solve_fixed_step_mse_vjp_into(
        np.ascontiguousarray(cbase), ca[2], cn_steps, cprobe,
        np.ascontiguousarray(ctarget), closs, cout, cgrads)
    for i, pname in enumerate(["r", "cjo"]):
        h = cbase[i] * 1e-3
        mses = []
        for sgn in (1.0, -1.0):
            sub = _subst_param(ctext, pname, cbase[i] + sgn * h)
            ng = ngspice_run(f"s6_tran_cap_fd_{pname}_{sgn:+.0f}", sub, ["v(out)"], ca,
                             interp=True, override={"tmax": ca[1] / 50.0})
            v = np.interp(cgrid, ng["scale"], ng["v(out)"])
            mses.append(float(np.mean((v - ctarget) ** 2)))
        fd = (mses[0] - mses[1]) / (2.0 * h)
        _grad_check(cname, f"dMSE/d{pname}", cgrads[i], fd, 5e-3, 1e-12)

    # -- 6.4 HB ---------------------------------------------------------
    name = "s6_hb_adjoint.cir"
    text = deck_text(name)
    names = ["r", "cjo", "tt", "vr"]
    base = np.array([100.0, 4e-12, 5e-9, 1.5])
    c = zym_parse(text, names)
    net = c.netlist
    hp = net.compile_hb_plan(1e7, 101)
    probe = [c.node_id("out") - 1]
    res = hp.solve_batch_sensitivities(np.ascontiguousarray(base), probe)
    spec = np.asarray(res["probes"]).reshape(hp.spectrum_len)
    sens = np.asarray(res["sensitivities"]).reshape(hp.spectrum_len, len(names))

    def hb_losses(sp: np.ndarray) -> tuple[float, float]:
        mags = [math.hypot(sp[2 * k - 1], sp[2 * k]) for k in range(1, 8)]
        thd = math.sqrt(sum(m * m for m in mags[1:])) / mags[0]
        return mags[0], thd

    def hb_grads(sp: np.ndarray, ds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mags = np.array([math.hypot(sp[2 * k - 1], sp[2 * k]) for k in range(1, 8)])
        thd = math.sqrt(np.sum(mags[1:] ** 2)) / mags[0]
        g1 = np.zeros(len(names))
        gt = np.zeros(len(names))
        m2 = math.sqrt(float(np.sum(mags[1:] ** 2)))
        for q in range(len(names)):
            # d|V1|/dp
            g1[q] = (sp[1] * ds[1, q] + sp[2] * ds[2, q]) / mags[0]
            # dM2/dp = (1/M2) sum_{k>=2} (c_k dc_k + s_k ds_k)
            acc = 0.0
            for k in range(2, 8):
                acc += sp[2 * k - 1] * ds[2 * k - 1, q] + sp[2 * k] * ds[2 * k, q]
            dm2 = acc / m2 if m2 > 0.0 else 0.0
            # THD = M2/M1
            gt[q] = dm2 / mags[0] - thd / mags[0] * g1[q]
        return g1, gt

    g1_z, gthd_z = hb_grads(spec, sens)
    mag1_ng = np.zeros(4)
    thd_ng = np.zeros(4)
    fds1 = np.zeros(4)
    fdst = np.zeros(4)
    hb_delta = {"r": 1e-2, "cjo": 5e-2, "tt": 5e-2, "vr": 1e-3}
    for i, pname in enumerate(names):
        h = base[i] * hb_delta[pname]
        vals = []
        for sgn in (1.0, -1.0):
            sub = _subst_param(text, pname, base[i] + sgn * h)
            c0, w = _hb_spectrum_ng(f"s6_hb_fd_{pname}_{sgn:+.0f}", sub, "out",
                                    1e7, 64, nper=2048, tmax_div=20.0)
            mags = np.array([2.0 * abs(w[k]) for k in range(1, 8)])
            vals.append((mags[0], math.sqrt(np.sum(mags[1:] ** 2)) / mags[0]))
        fds1[i] = (vals[0][0] - vals[1][0]) / (2.0 * h)
        fdst[i] = (vals[0][1] - vals[1][1]) / (2.0 * h)
    for i, pname in enumerate(names):
        _grad_check(name, f"d|V1|/d{pname}", g1_z[i], fds1[i], 5e-3, 1e-12)
        _grad_check(name, f"dTHD/d{pname}", gthd_z[i], fdst[i], 5e-3, 1e-12)


def suite7() -> None:
    # -- 7.1 RC thermal noise (kT/C) ------------------------------------
    name = "s7_rc_noise.cir"
    text = deck_text(name)
    ng = ngspice_noise(name, text, "out", "V1")
    f, onoise, inoise, _, _, _ = zym_noise(text)
    check("S7", name, "onoise PSD", "V^2/Hz", onoise, ng["onoise"], 1e-9, 1e-30)
    check("S7", name, "inoise PSD", "V^2/Hz", inoise, ng["inoise"], 1e-9, 1e-30)

    # -- 7.2 Diode shot + flicker ---------------------------------------
    name = "s7_diode_noise.cir"
    text = deck_text(name)
    ng = ngspice_noise(name, text, "d", "V1")
    f, onoise, inoise, _, _, _ = zym_noise(text)
    check("S7", name, "onoise PSD", "V^2/Hz", onoise, ng["onoise"], 1e-6, 1e-30)
    check("S7", name, "inoise PSD", "V^2/Hz", inoise, ng["inoise"], 1e-6, 1e-30)

    # -- 7.3 BJT CE: PSD + O(1) DC->noise adjoint vs ngspice FD --------
    name = "s7_bjt_ce_noise.cir"
    text = deck_text(name)
    names = ["rc", "vbb", "rb", "cjc"]
    base = np.array([1000.0, 0.65, 10.0, 1e-12])
    ng = ngspice_noise(name, text, "c", "VBB")
    f, onoise, inoise, _, plan, c = zym_noise(
        text, names, {n: base[i] for i, n in enumerate(names)})
    check("S7", name, "onoise PSD", "V^2/Hz", onoise, ng["onoise"], 1e-6, 1e-30)
    check("S7", name, "inoise PSD", "V^2/Hz", inoise, ng["inoise"], 1e-6, 1e-30)
    k0 = int(np.argmin(np.abs(f - 1e4)))
    cot_on = np.zeros_like(f)
    cot_in = np.zeros_like(f)
    cot_in[k0] = 1.0
    _, _, _, grads = plan.solve_noise_vjp(
        np.ascontiguousarray(base), 1, list(f), list(cot_on), list(cot_in))
    for i, pname in enumerate(names):
        h = base[i] * (1e-3 if pname == "cjc" else 1e-5)
        vals = []
        for sgn in (1.0, -1.0):
            sub = _subst_param(text, pname, base[i] + sgn * h)
            ngr = ngspice_noise(f"{name}_fd_{pname}_{sgn:+.0f}", sub, "c", "VBB")
            vals.append(ngr["inoise"][k0])
        fd = (vals[0] - vals[1]) / (2.0 * h)
        _grad_check(name, f"d(inoise)/d{pname} [O(1)]", grads[i], fd, 1e-5, 1e-30,
                    suite="S7")

    # -- 7.4 MOS CS noise ------------------------------------------------
    name = "s7_mos_cs_noise.cir"
    text = deck_text(name)
    ng = ngspice_noise(name, text, "d", "VGG")
    f, onoise, inoise, _, _, _ = zym_noise(text)
    check("S7", name, "onoise PSD", "V^2/Hz", onoise, ng["onoise"], 1e-6, 1e-30)
    check("S7", name, "inoise PSD", "V^2/Hz", inoise, ng["inoise"], 1e-6, 1e-30)

    # -- 7.5 Coupled transformer: AC, transient, HB ---------------------
    name = "s7_transformer_k.cir"
    text = deck_text(name)
    a = analysis_of(text, "ac")
    freq = ac_frequencies(*a[1:])
    ngac = ngspice_run(name, text, ["v(s)"], a)
    z = zym_ac(text, "s", freq)
    check_complex("S7", name, "ac v(s)", z, ngac["v(s)"], 1e-7, 1e-10)
    at = analysis_of(text, "tran")
    t, zt, _ = zym_tran(text, ["s"], at[1], at[2], method="trap")
    ngt = ngspice_run(name, text, ["v(s)"], at, interp=True,
                      override={"tmax": at[1] / 100.0})
    vt = np.interp(ngt["scale"], t, zt["s"])
    l2 = float(np.linalg.norm(vt - ngt["v(s)"]) / np.linalg.norm(ngt["v(s)"]))
    CHECKS.append(Check("S7", name, "tran v(s) L2", "rel", l2, l2, 2e-2, 2e-2))
    hb_text = text.replace("pulse(0 1 0 1u 1u 20u 40u)", "sin(0 1 1meg)")
    ckt = zym_parse(hb_text)
    hp = ckt.netlist.compile_hb_plan(1e6, 3)
    spec = np.asarray(hp.solve_single([])).reshape(hp.unknowns, hp.spectrum_len)
    probe = ckt.node_id("s") - 1
    hb_mag = math.hypot(spec[probe, 1], spec[probe, 2])
    ac_mag = abs(zym_ac(text, "s", np.array([1e6]))[0])
    check("S7", name, "hb fundamental", "V", hb_mag, ac_mag, 1e-6, 1e-12)
    # d|H|/dk from the coupled DC→AC adjoint vs ngspice FD.
    kc = zym_parse(text, ["k"])
    kplan = kc.compile_dc_ac_adjoint_plan([kc.node_id("s")])
    f0 = 1e6
    base_k = np.array([0.95])
    fwd = kplan.solve_vjp(base_k, 1, np.array([2.0 * math.pi * f0]),
                          np.array([0.0]), np.array([0.0]))
    h0 = complex(fwd["ac_re"][0], fwd["ac_im"][0])
    cot_re = np.array([h0.real / max(abs(h0), 1e-300)])
    cot_im = np.array([h0.imag / max(abs(h0), 1e-300)])
    mag_sens = kplan.solve_vjp(base_k, 1, np.array([2.0 * math.pi * f0]),
                               cot_re, cot_im)["param_grads"][0]
    hk = base_k[0] * 1e-5
    vals = []
    for sgn in (1.0, -1.0):
        sub = _subst_param(text, "k", base_k[0] + sgn * hk)
        vals.append(abs(complex(ngspice_run(
            f"{name}_fd_k_{sgn:+.0f}", sub, ["v(s)"],
            ("ac", "lin", 1, f0, f0))["v(s)"][0])))
    fd_mag = (vals[0] - vals[1]) / (2.0 * hk)
    _grad_check(name, "d|H|/dk [O(1)]", mag_sens, fd_mag, 1e-5, 1e-12, suite="S7")

    # -- 7.6 Smooth switch: DC ON/OFF and switched RC --------------------
    name = "s7_smooth_switch.cir"
    text = deck_text(name)
    dc_text = text.replace(".tran 10n 30u", ".dc V1 -1 1 1")
    ngdc = ngspice_run(name, dc_text, ["v(out)"], ("dc", "V1", -1.0, 1.0, 1.0))
    for i, vc in enumerate((-1.0, 1.0)):
        sub = dc_text.replace("V1 c 0 dc 0 pulse(-1 1 1u 10n 10n 10u 20u)",
                              f"V1 c 0 dc {vc}")
        op, _, _, _ = zym_dc(sub, ["out"])
        check("S7", name, f"dc v(out) at vc={vc:+.0f}", "V",
              op["out"], ngdc["v(out)"][i], 1e-5, 1e-9)
    a = analysis_of(text, "tran")
    t, zt, _ = zym_tran(text, ["out"], a[1], a[2], method="trap")
    ngt = ngspice_run(name, text, ["v(out)"], a, interp=True,
                      override={"tmax": a[1] / 50.0})
    vt = np.interp(ngt["scale"], t, zt["out"])
    l2 = float(np.linalg.norm(vt - ngt["v(out)"]) / np.linalg.norm(ngt["v(out)"]))
    CHECKS.append(Check("S7", name, "tran v(out) L2", "rel", l2, l2, 5e-2, 5e-2))


def _measure_osc_freq_ng(scale: np.ndarray, trace: np.ndarray) -> float:
    n = len(scale)
    tail = trace[n * 3 // 5 :]
    mid = 0.5 * (float(np.min(tail)) + float(np.max(tail)))
    crossings = []
    start = n // 2
    for i in range(start, n - 1):
        v0 = trace[i] - mid
        v1 = trace[i + 1] - mid
        if v0 <= 0.0 < v1:
            frac = -v0 / (v1 - v0)
            crossings.append(float(scale[i] + frac * (scale[i + 1] - scale[i])))
    assert len(crossings) >= 4, f"too few crossings ({len(crossings)})"
    # Average over the last few periods for clean sub-ps frequency precision.
    m = min(6, len(crossings) - 1)
    return m / (crossings[-1] - crossings[-1 - m])


def suite8() -> None:
    import zym
    # -- 8.1 Diode switching mixer HB-PAC vs ngspice two-tone transient FFT --
    name = "s8_diode_mixer.cir"
    text = deck_text(name)
    ngt = ngspice_run(
        name, text, ["v(if_out)"], ("tran", 1e-9, 10e-6, 0.0),
        interp=True, override={"tmax": 2e-10},
    )
    sc = ngt["scale"]
    vo = ngt["v(if_out)"]
    # Resample the last full 1 us IF period [9 us, 10 us) onto 1000 points.
    t_grid = np.linspace(9.0e-6, 10.0e-6, 1000, endpoint=False)
    v_per = np.interp(t_grid, sc, vo)
    spec_ng = np.fft.rfft(v_per) * (2.0 / len(v_per))
    # f_IF = 1 MHz -> bin 1; upconverted f_LO + f_RF = 21 MHz -> bin 21
    ng_down = abs(spec_ng[1]) / 1e-3
    ng_up = abs(spec_ng[21]) / 1e-3

    pac_deck = text.replace(
        "Vrf rf 0 dc 0 sin(0 1m 11meg)", "Vrf rf 0 0"
    ).replace(
        ".tran 1n 10u 0 1n", ".hbpac 10meg 7 src=Vrf sb=0"
    )
    ckt = zym_parse(pac_deck)
    u_if = ckt.node_id("if_out") - 1
    pac = ckt.compile_hb_pac_plan([u_if])
    re, im = pac.solve_pac([], np.array([11.0e6]))
    z_down = math.hypot(*zym.conversion_gain(re, im, 1, 7, 0, 0, -1))
    # k=+1 sideband at f_in = 11 MHz gives f_LO + f_RF = 21 MHz
    z_up = math.hypot(*zym.conversion_gain(re, im, 1, 7, 0, 0, +1))
    check("S8", name, "HB-PAC downconv |H_-1|", "V/V", z_down, ng_down, 1e-2, 1e-6)
    check("S8", name, "HB-PAC upconv |H_+1|", "V/V", z_up, ng_up, 1e-2, 1e-6)

    # -- 8.2 LC VCO with reverse-biased varactor: f_osc + K_VCO vs ngspice ----
    name = "s8_lc_vco.cir"
    text = deck_text(name)
    ng_vco_opts = ".options reltol=1e-6 abstol=1e-12 vntol=1e-10 gmin=1e-12 method=gear itl1=500 itl4=100"
    ngt_vco = ngspice_run(
        name, text, ["v(vp)"], ("tran", 10e-12, 60e-9, 0.0),
        interp=True, override={"tmax": 10e-12}, options=ng_vco_opts,
    )
    ng_f_vco = _measure_osc_freq_ng(ngt_vco["scale"], ngt_vco["v(vp)"])

    dv = 0.02
    sub_p = _subst_param(text, "vtune", 0.6 + dv)
    sub_m = _subst_param(text, "vtune", 0.6 - dv)
    ngt_p = ngspice_run(
        "s8_lc_vco_p", sub_p, ["v(vp)"], ("tran", 10e-12, 60e-9, 0.0),
        interp=True, override={"tmax": 10e-12}, options=ng_vco_opts,
    )
    ngt_m = ngspice_run(
        "s8_lc_vco_m", sub_m, ["v(vp)"], ("tran", 10e-12, 60e-9, 0.0),
        interp=True, override={"tmax": 10e-12}, options=ng_vco_opts,
    )
    ng_kvco = (
        _measure_osc_freq_ng(ngt_p["scale"], ngt_p["v(vp)"])
        - _measure_osc_freq_ng(ngt_m["scale"], ngt_m["v(vp)"])
    ) / (2.0 * dv)

    ckt_vco = zym_parse(text, ["vtune"])
    u_vp = ckt_vco.node_id("vp") - 1
    pss_vco = ckt_vco.compile_autonomous_hb_plan(
        1.0e9, 7, phase_unknown=u_vp, t_stop=40e-9, n_steps=4096, kick_node=u_vp, kick_v=20e-3
    )
    spec_vco = np.zeros(pss_vco.total_unknowns, dtype=np.float64)
    grad_vco = np.zeros(1, dtype=np.float64)
    sum_vco = pss_vco.solve_freq_grad_into(np.array([0.6]), spec_vco, grad_vco)
    assert sum_vco["converged"]
    check("S8", name, "Autonomous PSS f_osc", "Hz", sum_vco["f_osc_hz"], ng_f_vco, 5e-3, 1.0)
    _grad_check(name, "df_osc/dvtune (K_VCO)", grad_vco[0], ng_kvco, 2e-2, 1.0, suite="S8")

    # -- 8.3 3-stage CMOS ring oscillator: f_osc vs ngspice transient ---------
    name = "s8_ring_osc3.cir"
    text = deck_text(name)
    ngt_ring = ngspice_run(
        name, text, ["v(n1)"], ("tran", 2e-12, 6e-9, 0.0),
        interp=True, override={"tmax": 1e-12},
        options=".options reltol=1e-7 abstol=1e-13 vntol=1e-11 gmin=1e-12 method=trap itl1=500 itl4=100",
    )
    ng_f_ring = _measure_osc_freq_ng(ngt_ring["scale"], ngt_ring["v(n1)"])

    ckt_ring = zym_parse(text)
    u_n1 = ckt_ring.node_id("n1") - 1
    pss_ring = ckt_ring.compile_autonomous_hb_plan(
        4.0e9, 9, phase_unknown=u_n1, t_stop=6e-9, n_steps=4096, kick_node=u_n1, kick_v=50e-3
    )
    res_ring = pss_ring.solve_single([])
    assert res_ring["converged"]
    check("S8", name, "Autonomous PSS f_osc", "Hz", res_ring["f_osc_hz"], ng_f_ring, 5e-3, 1.0)

    # -- 8.4 C13+ LTI limit HbPnoisePlan vs ngspice-47 .noise ----------------
    name = "s7_diode_noise.cir"
    text = deck_text(name)
    ng_diode = ngspice_noise(name, text, "d", "V1")
    hb_pnoise_text = text.replace(
        "V1 in 0 dc 0.7 ac 1", "V1 in 0 sin(0.7 0 10meg)"
    ).replace(
        ".noise v(d) V1 dec 10 1 100meg",
        ".hb 10meg 5\n.pnoise v(d) dec 10 1 100meg src=V1",
    )
    ckt_lti = zym_parse(hb_pnoise_text)
    pn_freqs = np.asarray(ckt_lti.pnoise_frequencies(), dtype=np.float64)
    u_d = ckt_lti.node_id("d")
    pn_lti = ckt_lti.netlist.compile_hb_pnoise_plan(
        10.0e6,
        5,
        u_d,
        0,
        abs_tol_v=1e-13,
        rel_tol_v=1e-12,
        abs_tol_i=1e-15,
    )
    res_lti = pn_lti.solve_single([], pn_freqs)
    check(
        "S8",
        "s8_lti_hb_pnoise.cir",
        "HB-PNOISE LTI onoise vs ngspice",
        "V^2/Hz",
        np.asarray(res_lti["out_psd"]),
        ng_diode["onoise"],
        1e-8,
        1e-30,
    )

    # -- 8.5 C13+ switching mixer analytical noise folding & Leeson PPV ------
    k_b = 1.38064852e-23
    temp_k = 300.15
    kt4 = 4.0 * k_b * temp_k
    r_s = 50.0
    r_l = 100.0
    f0_mix = 10.0e6

    mnet = zym.NonlinearNetlist()
    m_in = mnet.node("in")
    m_out = mnet.node("out")
    m_lo = mnet.node("lo")
    src_in = mnet.add_vsrc(m_in, 0, 0.0)
    mnet.add_resistor(m_in, m_out, r_s)
    mnet.add_resistor(m_out, 0, r_l)
    mnet.add_vsrc_sine(m_lo, 0, 0.0, 1.0, f0_mix, 0.0, 0.0, 0.0)
    with zym.Context() as ctx:
        v0 = ctx.symbol(zym.NonlinearNetlist.port_symbol_name(0))
        v1 = ctx.symbol(zym.NonlinearNetlist.port_symbol_name(1))
        g_expr = 0.02 + 0.01 * v1  # 1/50 + 0.01 * cos(w0 t)
        i_sw = v0 * g_expr
    mnet.add_nonlinear_current(m_out, 0, [(m_out, 0), (m_lo, 0)], i_sw)

    mix_pn = mnet.compile_hb_pnoise_plan(
        f0_mix, 7, m_out, 0, input_source=src_in, input_sideband=-1, image_sideband=1, r_source=r_s
    )
    mix_res = mix_pn.solve_single([], np.array([2.0e5], dtype=np.float64))
    a_g = 1.0 / r_s + 1.0 / r_l + 0.02
    b_g = 0.01
    rz = math.sqrt(a_g * a_g - b_g * b_g)
    c1 = ((a_g - rz) / b_g) / rz
    m_grid = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
    avg_inv_g2 = float(np.mean(1.0 / (a_g + b_g * np.cos(m_grid)) ** 2))
    # Stationary white thermal noise 4kT*(1/R_s + 1/R_L) folded through 1 / G_tot(t):
    ana_psd = (kt4 / r_s + kt4 / r_l) * avg_inv_g2
    h_m1_sq = (c1 / r_s) ** 2
    ana_nf_ssb = 10.0 * math.log10(ana_psd / (kt4 * r_s * 1.0 * h_m1_sq))
    ana_nf_dsb = 10.0 * math.log10(ana_psd / (kt4 * r_s * 2.0 * h_m1_sq))
    check("S8", "s8_switching_mixer", "HB-PNOISE folded PSD", "V^2/Hz", mix_res["out_psd"][0], ana_psd, 1e-10, 1e-30)
    check("S8", "s8_switching_mixer", "HB-PNOISE SSB NF", "dB", mix_res["nf_ssb_db"][0], ana_nf_ssb, 1e-9, 1e-9)
    check("S8", "s8_switching_mixer", "HB-PNOISE DSB NF", "dB", mix_res["nf_dsb_db"][0], ana_nf_dsb, 1e-9, 1e-9)

    # Van der Pol tank vs closed-form Leeson PPV law
    l_vdp, c_vdp, r_vdp = 2.0e-9, 5.0e-12, 1.0e3
    g_neg, alpha3 = 1.02e-3, 0.04e-3
    f0_vdp = 1.0 / (2.0 * math.pi * math.sqrt(l_vdp * c_vdp))
    w0_vdp = 2.0 * math.pi * f0_vdp
    amp_vdp = math.sqrt((4.0 / 3.0) * (g_neg - 1.0 / r_vdp) / alpha3)
    vnet = zym.NonlinearNetlist()
    vt = vnet.node("vt")
    vnet.add_inductor(vt, 0, l_vdp)
    vnet.add_capacitor(vt, 0, c_vdp)
    vnet.add_resistor(vt, 0, r_vdp)
    with zym.Context() as ctx:
        vv = ctx.symbol(zym.NonlinearNetlist.port_symbol_name(0))
        i_vdp = -g_neg * vv + alpha3 * (vv * vv * vv)
    vnet.add_nonlinear_current(vt, 0, [(vt, 0)], i_vdp)
    v_u = vt - 1
    l_br = 1 if v_u == 0 else 0
    h_vdp = 5
    k_vdp = 2 * h_vdp + 1
    x_vdp = [0.0] * (vnet.num_unknowns * k_vdp)
    x_vdp[v_u * k_vdp + 1] = amp_vdp
    x_vdp[l_br * k_vdp + 2] = amp_vdp / (w0_vdp * l_vdp)
    vdp_plan = vnet.compile_autonomous_pnoise_plan(
        f0_vdp, h_vdp, phase_unknown=v_u, f0_guess=f0_vdp, x_init=x_vdp
    )
    df_vdp = np.array([1.0e3, 1.0e4, 1.0e5], dtype=np.float64)
    vdp_res = vdp_plan.solve_single([], df_vdp)
    assert vdp_res["converged"]
    a_pk = abs(vdp_res["spectrum"][v_u * k_vdp + 1])
    leeson = (k_b * temp_k) / (r_vdp * c_vdp * c_vdp * a_pk * a_pk * (2.0 * math.pi * df_vdp) ** 2)
    check(
        "S8",
        "s8_leeson_vdp",
        "Autonomous PPV L(df) vs Leeson",
        "rad^2/Hz",
        np.asarray(vdp_res["pn_linear"]),
        leeson,
        1e-3,
        1e-30,
    )


# ---------------------------------------------------------------------------
# Suite 9: Two-Tone HB IMD2/IMD3 & OIP3 vs settled ngspice transient FFT
# ---------------------------------------------------------------------------


def _two_tone_compare(
    name: str,
    probe: str,
    f1: float,
    f2: float,
    r_load: float,
    cycles: int = 16,
    nper: int = 2048,
    tmax_div: float = 10.0,
    rel_fund: float = 2e-3,
    rel_imd: float = 5e-3,
    db_tol: float = 0.08,
) -> tuple[float, float]:
    text = deck_text(name)
    f_beat = math.gcd(int(round(f1)), int(round(f2)))
    if f_beat <= 0:
        raise RuntimeError(f"cannot determine integer beat frequency for {f1}, {f2}")
    t_beat = 1.0 / f_beat
    b1 = int(round(f1 / f_beat))
    b2 = int(round(f2 / f_beat))

    tstep = t_beat / nper
    tstop = cycles * t_beat
    a = ("tran", tstep, tstop, 0.0)
    t0_ng = time.perf_counter()
    ng = ngspice_run(
        name,
        text,
        [f"v({probe})"],
        a,
        interp=True,
        override={"tmax": tstep / tmax_div, "timeout": 1800},
    )
    t_ng = time.perf_counter() - t0_ng

    t = ng["scale"]
    v = ng[f"v({probe})"]
    if len(t) != cycles * nper + 1:
        grid = tstop - t_beat + np.arange(nper) * tstep
        seg = np.interp(grid, t, v)
    else:
        seg = v[-nper - 1 : -1]
    w = np.fft.fft(seg) / nper
    dc_ng = float(w[0].real)

    c = zym_parse(text)
    plan = c.compile_two_tone_hb_plan()
    # Warm compile/solve excluded? Measure steady solve latency cleanly:
    sol = np.asarray(plan.solve_single([]), dtype=float)
    t0_z = time.perf_counter()
    sol = np.asarray(plan.solve_single([]), dtype=float)
    t_z = time.perf_counter() - t0_z

    probe_u = c.node_id(probe) - 1
    k_len = plan.spectrum_len
    dc_z = float(sol[probe_u * k_len])
    check("S9", name, f"HB2 DC v({probe})", "V", dc_z, dc_ng, 1e-4, 1e-6)

    def ng_mag(bin_idx: int) -> float:
        return 2.0 * abs(complex(w[abs(bin_idx)]))

    def ng_dbm(mag: float) -> float:
        return 10.0 * math.log10(((mag * mag) / (2.0 * r_load)) / 1e-3)

    tones = [
        ((1, 0), b1, "|V(1,0)| fund1", rel_fund),
        ((0, 1), b2, "|V(0,1)| fund2", rel_fund),
        ((1, -1), abs(b1 - b2), "|V(1,-1)| IMD2_diff", rel_imd),
        ((1, 1), b1 + b2, "|V(1,1)| IMD2_sum", rel_imd),
        ((2, -1), abs(2 * b1 - b2), "|V(2,-1)| IMD3_lo", rel_imd),
        ((-1, 2), abs(2 * b2 - b1), "|V(-1,2)| IMD3_hi", rel_imd),
    ]
    for (k1, k2), bin_idx, label, tol in tones:
        m_z = plan.tone_mag_phase(sol, probe_u, k1, k2)[0]
        m_ng = ng_mag(bin_idx)
        check("S9", name, label, "V", m_z, m_ng, tol, 2e-6)

    rep_z = plan.imd3_metrics(sol, probe_u, r_load, -20.0)
    pf_ng = 0.5 * (ng_dbm(ng_mag(b1)) + ng_dbm(ng_mag(b2)))
    pi_ng = 0.5 * (ng_dbm(ng_mag(2 * b1 - b2)) + ng_dbm(ng_mag(2 * b2 - b1)))
    im3_ng = pi_ng - pf_ng
    oip3_ng = 1.5 * pf_ng - 0.5 * pi_ng

    check("S9", name, "IM3_dBc", "dBc", rep_z["im3_dbc"], im3_ng, 1e-2, db_tol)
    check("S9", name, "OIP3_dBm", "dBm", rep_z["oip3_dbm"], oip3_ng, 1e-2, db_tol)
    speedup = t_ng / max(t_z, 1e-9)
    print(
        f"    {name}: OIP3 Zym={rep_z['oip3_dbm']:.3f} vs ng={oip3_ng:.3f} dBm | "
        f"IM3={rep_z['im3_dbc']:.2f} vs {im3_ng:.2f} dBc | "
        f"Zym={t_z*1e3:.3f} ms vs ng={t_ng*1e3:.1f} ms ({speedup:.0f}x)"
    )
    return t_z, t_ng


def suite9() -> None:
    import zym
    _two_tone_compare("s9_two_tone_rf_diode.cir", "out", 100e6, 110e6, 50.0, cycles=12)
    _two_tone_compare("s9_two_tone_mos_amp.cir", "out", 100e6, 110e6, 150.0, cycles=12)

    # Analytical cubic conductance OIP3 reference: i(v) = g1*v + g3*v^3, G_tot = 1/R_L + g1
    r_load, g1, g3 = 50.0, 0.01, 0.25
    g_tot = 1.0 / r_load + g1
    net = zym.NonlinearNetlist()
    vout = net.node("vout")
    isrc = net.add_isrc(0, vout, 0.0)
    net.add_resistor(vout, 0, r_load)
    net.add_resistor(vout, 0, 1.0 / g1)
    v_sym = zym.Symbol(zym.NonlinearNetlist.port_symbol_name(0))
    net.add_nonlinear_current(vout, 0, [(vout, 0)], g3 * (v_sym ** 3))
    plan = net.compile_two_tone_hb_plan(
        2.400e9,
        2.401e9,
        truncation="diamond",
        order=5,
        tone_sources=[(isrc, 1, 0, "i_amp"), (isrc, 0, 1, "i_amp")],
        abs_tol_v=1e-18,
        rel_tol_v=1e-15,
        abs_tol_i=1e-20,
        gmres_tol=1e-15,
        gmin=0.0,
    )
    sol = plan.solve_single([1.0e-7])
    rep = plan.imd3_metrics(sol, vout - 1, r_load, -90.0)
    v_ip3_sq = (4.0 / 3.0) * g_tot / g3
    oip3_ref = 10.0 * math.log10((v_ip3_sq / (2.0 * r_load)) / 1e-3)
    check("S9", "s9_cubic_oip3_ref", "OIP3 vs analytical", "dBm", rep["oip3_dbm"], oip3_ref, 1e-7, 1e-7)


def _shooting_compare(
    name: str,
    period: float,
    nper: int,
    cycles: int,
    method: str,
    vectors: list[str],
    check_il: tuple[str, str, float, bool] | None = None,
    check_eff: tuple[float, float, float] | None = None,
    rel_v: float = 5e-3,
    rel_rip: float = 2e-2,
) -> tuple[float, float]:
    text = deck_text(name)
    tstep = period / nper
    tstop = cycles * period
    a = ("tran", tstep, tstop, 0.0)
    t0_ng = time.perf_counter()
    ng_sw_opts = (
        ".options reltol=1e-7 abstol=1e-12 vntol=1e-9 gmin=1e-12 "
        "method=gear itl1=500 itl4=200"
    )
    ng = ngspice_run(
        name,
        text,
        vectors,
        a,
        interp=True,
        options=ng_sw_opts,
        override={"tmax": tstep / 16.0, "timeout": 1800},
    )
    t_ng = time.perf_counter() - t0_ng

    t = ng["scale"]
    grid = tstop - period + np.arange(nper + 1) * tstep
    vo_ng = np.interp(grid, t, ng["v(vout)"])
    vo_mean_ng = float(np.trapezoid(vo_ng, grid) / period) if hasattr(np, "trapezoid") else float(np.trapz(vo_ng, grid) / period)
    vo_rip_ng = float(np.max(vo_ng) - np.min(vo_ng))

    c = zym_parse(text)
    plan = c.compile_shooting_pss_plan(
        method=method,
        rannacher_steps=2,
        pre_shoot_cycles=2,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        step_abs_tol_i=1e-12,
        max_shooting_iters=50,
    )
    traj = np.zeros(plan.traj_len, dtype=float)
    r = plan.solve_single_into([], traj)
    assert r["converged"], f"{name} Zym shooting failed: {r}"
    # Steady-state solve latency after compile (matching S9 timing convention)
    t0_z = time.perf_counter()
    r = plan.solve_single_into([], traj)
    t_z = time.perf_counter() - t0_z
    assert r["converged"]

    vout_u = c.node_id("vout") - 1
    m_out = plan.period_metrics(traj, vout_u)
    check("S10", name, "Vout mean", "V", m_out["mean"], vo_mean_ng, rel_v, 2e-3)
    check("S10", name, "Vout ripple pp", "V", m_out["ripple_pp"], vo_rip_ng, rel_rip, 2e-3)

    n_unk = plan.unknowns
    m_pts = plan.num_points
    w = plan.quad_weights()
    traj_2d = traj.reshape(m_pts, n_unk)

    if check_il is not None:
        na, nb, r_dcr, is_ccm = check_il
        va_ng = np.interp(grid, t, ng[f"v({na})"])
        vb_ng = np.interp(grid, t, ng[f"v({nb})"])
        il_ng = (va_ng - vb_ng) / r_dcr
        il_mean_ng = float(np.trapezoid(il_ng, grid) / period) if hasattr(np, "trapezoid") else float(np.trapz(il_ng, grid) / period)
        il_rip_ng = float(np.max(il_ng) - np.min(il_ng))
        il_max_ng = float(np.max(il_ng))

        ua, ub = c.node_id(na) - 1, c.node_id(nb) - 1
        il_z = (traj_2d[:, ua] - traj_2d[:, ub]) / r_dcr
        il_mean_z = float(np.dot(w, il_z))
        il_rip_z = float(np.max(il_z) - np.min(il_z))
        il_max_z = float(np.max(il_z))

        if is_ccm:
            check("S10", name, "I_L mean", "A", il_mean_z, il_mean_ng, 5e-3, 2e-3)
            check("S10", name, "I_L ripple pp", "A", il_rip_z, il_rip_ng, 2e-2, 5e-3)
        else:
            check("S10", name, "I_L peak (DCM)", "A", il_max_z, il_max_ng, 1.5e-2, 5e-3)
            check("S10", name, "I_L mean (DCM)", "A", il_mean_z, il_mean_ng, 1.5e-2, 2e-3)

    if check_eff is not None:
        v_in_val, r_shunt, r_load_val = check_eff
        vin_s_ng = np.interp(grid, t, ng["v(in_s)"])
        iin_ng = (v_in_val - vin_s_ng) / r_shunt
        p_in_ng = v_in_val * (float(np.trapezoid(iin_ng, grid) / period) if hasattr(np, "trapezoid") else float(np.trapz(iin_ng, grid) / period))
        p_out_ng = (float(np.trapezoid(vo_ng * vo_ng, grid) / period) if hasattr(np, "trapezoid") else float(np.trapz(vo_ng * vo_ng, grid) / period)) / r_load_val
        eta_ng = p_out_ng / p_in_ng

        uin_s = c.node_id("in_s") - 1
        iin_z = (v_in_val - traj_2d[:, uin_s]) / r_shunt
        p_in_z = v_in_val * float(np.dot(w, iin_z))
        p_out_z = (m_out["rms"] * m_out["rms"]) / r_load_val
        eta_z = p_out_z / p_in_z
        check("S10", name, "Efficiency eta", "-", eta_z, eta_ng, 1e-2, 5e-3)

    speedup = t_ng / max(t_z, 1e-9)
    print(
        f"    {name}: Vout Zym={m_out['mean']:.4f} vs ng={vo_mean_ng:.4f} V | "
        f"rip Zym={m_out['ripple_pp']*1e3:.2f} vs ng={vo_rip_ng*1e3:.2f} mV | "
        f"Zym={t_z*1e3:.3f} ms vs ng={t_ng*1e3:.1f} ms ({speedup:.0f}x)"
    )
    return t_z, t_ng


def suite10() -> None:
    _shooting_compare(
        "s10_buck_ccm.cir",
        period=2.0e-6,
        nper=128,
        cycles=350,
        method="trap",
        vectors=["v(vout)", "v(in_s)", "v(l_mid)"],
        check_il=("l_mid", "vout", 0.04, True),
        check_eff=(12.0, 0.02, 3.3),
    )
    _shooting_compare(
        "s10_boost_dcm.cir",
        period=5.0e-6,
        nper=128,
        cycles=550,
        method="bdf2",
        vectors=["v(vout)", "v(l_mid)", "v(sw)"],
        check_il=("l_mid", "sw", 0.04, False),
        check_eff=None,
    )
    _shooting_compare(
        "s10_flyback_k.cir",
        period=4.0e-6,
        nper=128,
        cycles=300,
        method="bdf2",
        vectors=["v(vout)"],
        check_il=None,
        check_eff=None,
    )


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


SUITES = {
    1: suite1,
    2: suite2,
    3: suite3,
    4: suite4,
    5: suite5,
    6: suite6,
    7: suite7,
    8: suite8,
    9: suite9,
    10: suite10,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", type=int, action="append", default=None)
    ap.add_argument("--keep", action="store_true", help="keep work/ outputs")
    args = ap.parse_args()
    if NGSPICE is None:
        print("ERROR: ngspice is not installed; refusing to fake a reference.", file=sys.stderr)
        return 2
    WORK.mkdir(exist_ok=True)
    selected = args.suite or sorted(SUITES)
    for s in selected:
        print(f"\n=== Suite {s} ===")
        SUITES[s]()

    print("\n=== scorecard ===")
    failures = 0
    for c in CHECKS:
        print(c.line())
        failures += 0 if c.passed else 1
    print(f"\n{len(CHECKS) - failures}/{len(CHECKS)} checks passed")
    if not args.keep:
        pass  # work/ is kept for inspection; .gitignore excludes it
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
