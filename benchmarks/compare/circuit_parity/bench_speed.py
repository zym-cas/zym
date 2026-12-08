#!/usr/bin/env python3
"""Fair wall-clock comparison: ngspice-47 vs Zym on identical decks.

All ngspice loops run *inside one process* (`.control` + `alterparam` +
`reset`), never one process per corner.  Zym timings cover the compiled plan
(solve only) and, separately, plan compilation.

Run:  python3 benchmarks/compare/circuit_parity/bench_speed.py
"""

from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np

import run_parity as rp

ROOT = rp.ROOT
DECKS = rp.DECKS
WORK = rp.WORK / "timing"
NGSPICE = rp.NGSPICE
RESULTS: dict = {}


def _median(fn, runs: int = 5) -> float:
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


def _ng_analysis_seconds(log: str) -> float | None:
    m = re.search(r"Total analysis time \(seconds\) =\s*([0-9.eE+-]+)", log)
    return float(m.group(1)) if m else None


def bench_varactor() -> None:
    name = "s5_varactor_tank.cir"
    text = rp.deck_text(name)
    f0 = 1e8
    period = 1.0 / f0
    nper = 1024
    tstep = period / nper
    tstop = 200 * period
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith((".hb",))
    )
    ctl = f""".control
set interp
set wr_singlescale
set wr_vecnames
set numdgt=17
tran {tstep:.12g} {tstop:.12g} 0 {tstep/10:.12g}
wrdata {WORK}/varactor.dat v(n)
.endc
.end
"""
    WORK.mkdir(parents=True, exist_ok=True)
    run_file = WORK / "varactor_ng.cir"
    run_file.write_text(body + "\n" + ctl)

    def run_ng() -> None:
        nonlocal ng_log
        proc = subprocess.run([NGSPICE, "-b", str(run_file)], capture_output=True,
                              text=True, timeout=1800)
        ng_log = proc.stdout + proc.stderr

    ng_log = ""
    ng_wall = _median(run_ng, 3)

    import zym

    c = zym.parse_spice(text)
    t0 = time.perf_counter()
    hp = c.compile_hb_plan()
    compile_s = time.perf_counter() - t0
    hp.solve_single([])
    zym_solve = _median(lambda: hp.solve_single([]), 5)
    RESULTS["varactor_single_corner"] = {
        "deck": name,
        "zym_hb_compile_ms": compile_s * 1e3,
        "zym_hb_solve_ms": zym_solve * 1e3,
        "ngspice_wall_ms": ng_wall * 1e3,
        "ngspice_analysis_ms": (_ng_analysis_seconds(ng_log) or 0.0) * 1e3,
        "note": "ngspice = 200 settled 100 MHz cycles, 1024 samples/period; "
                "Zym = direct HB PSS (15 harmonics)",
    }


def bench_pvt() -> None:
    name = "speed_pvt.cir"
    text = rp.deck_text(name)
    rs = np.linspace(500.0, 1500.0, 10)
    vbs = np.linspace(0.62, 0.68, 10)
    corners = np.array([[r, vb] for r in rs for vb in vbs])
    import zym

    c = zym.parse_spice(text, symbolic_params=["r", "vb"])
    t0 = time.perf_counter()
    plan = c.compile_dc_plan()
    compile_s = time.perf_counter() - t0
    plan.solve_batch(np.ascontiguousarray(corners).ravel(), len(corners))
    zym_s = _median(lambda: plan.solve_batch(np.ascontiguousarray(corners).ravel(), len(corners)), 5)

    lines = [".control", "set numdgt=15"]
    for r, vb in corners:
        lines.append(f"alterparam r = {r:.10g}")
        lines.append(f"alterparam vb = {vb:.10g}")
        lines.append("reset")
        lines.append("op")
    lines += [".endc", ".end", ""]
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith(".op")
    )
    run_file = WORK / "pvt_ng.cir"
    run_file.write_text(body + "\n" + "\n".join(lines))

    def run_ng() -> None:
        subprocess.run([NGSPICE, "-b", str(run_file)], capture_output=True,
                       text=True, timeout=1800)

    ng_wall = _median(run_ng, 3)
    RESULTS["pvt_100_corners"] = {
        "deck": name,
        "corners": len(corners),
        "zym_compile_ms": compile_s * 1e3,
        "zym_batch_ms": zym_s * 1e3,
        "zym_per_corner_us": zym_s / len(corners) * 1e6,
        "ngspice_inprocess_ms": ng_wall * 1e3,
        "ngspice_per_corner_us": ng_wall / len(corners) * 1e6,
        "note": "ngspice = one process, 100 x alterparam/reset/op; "
                "Zym = one lockstep solve_batch",
    }


def bench_grad10() -> None:
    name = "speed_grad10.cir"
    text = rp.deck_text(name)
    names = [f"p{i}" for i in range(10)]
    base = np.array([1000.0] * 10)
    import zym

    c = zym.parse_spice(text, symbolic_params=names)
    t0 = time.perf_counter()
    plan = c.compile_dc_plan()
    compile_s = time.perf_counter() - t0
    probe = [c.node_id("out") - 1]
    plan.solve_batch_sensitivities(np.ascontiguousarray(base), probe)
    zym_s = _median(
        lambda: plan.solve_batch_sensitivities(np.ascontiguousarray(base), probe), 5)
    sens = np.asarray(plan.solve_batch_sensitivities(
        np.ascontiguousarray(base), probe)["sensitivities"]).reshape(10)

    h = 1e-4
    lines = [".control", "set numdgt=17", "set wr_singlescale", "set wr_vecnames"]
    for i in range(10):
        for sign in (+1.0, -1.0):
            v = base[i] * (1.0 + sign * h)
            for j, pname in enumerate(names):
                lines.append(f"alterparam {pname} = {base[j] * (1.0 if j != i else 1.0 + sign * h):.12g}")
            lines.append("reset")
            lines.append("op")
            lines.append("print v(out)")
    lines += [".endc", ".end", ""]
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith(".op")
    )
    run_file = WORK / "grad10_ng.cir"
    run_file.write_text(body + "\n" + "\n".join(lines))

    def run_ng() -> tuple[float, str]:
        t0 = time.perf_counter()
        proc = subprocess.run([NGSPICE, "-b", str(run_file)], capture_output=True,
                              text=True, timeout=1800)
        return time.perf_counter() - t0, proc.stdout + proc.stderr

    samples = []
    log = ""
    for _ in range(3):
        dt, log = run_ng()
        samples.append(dt)
    ng_wall = statistics.median(samples)
    vals = [float(m) for m in re.findall(r"v\(out\)\s*=\s*([0-9.eE+-]+)", log)]
    if len(vals) == 20:
        fd = np.array([(vals[2 * i] - vals[2 * i + 1]) / (2 * base[i] * h)
                       for i in range(10)])
        agree = float(np.max(np.abs(fd - sens) / np.maximum(np.abs(sens), 1e-30)))
    else:
        agree = float("nan")
    RESULTS["gradient_10_params"] = {
        "deck": name,
        "zym_compile_ms": compile_s * 1e3,
        "zym_adjoint_ms": zym_s * 1e3,
        "ngspice_inprocess_fd_ms": ng_wall * 1e3,
        "ngspice_fd_evaluations": 20,
        "max_rel_gradient_delta": agree,
        "note": "ngspice = 20 in-process op solves (10 params, central FD); "
                "Zym = one forward + one adjoint solve",
    }




def bench_coupled_sizing() -> None:
    """Differentiable bias + bandwidth sizing through the coupled adjoint."""
    import zym

    deck = """* coupled dc-ac adjoint sizing
.param rc=2k cje=2p cjc=1p rb=1k vbb=0.65 bf=100
Vb b0 0 DC {vbb} AC 1
VCC vcc 0 5
Rb b0 b {rb}
Q1 c b 0 QN
Rc vcc c {rc}
.model QN NPN(IS=1e-14 BF={bf} BR=2 NF=1.0 CJE={cje} VJE=0.75 MJE=0.33 CJC={cjc} VJC=0.75 MJC=0.33 TF=0.5n)
.end
"""
    names = ["rc", "cje", "cjc", "rb", "vbb", "bf"]
    base = np.array([2000.0, 2e-12, 1e-12, 1e3, 0.65, 100.0])
    target_p = np.array([3000.0, 1.2e-12, 2.5e-12, 800.0, 0.655, 150.0])
    circuit = zym.parse_spice(deck, symbolic_params=names)
    plan = circuit.compile_dc_ac_adjoint_plan([circuit.node_id("c")])
    omegas = 2.0 * np.pi * np.array([1e4, 1e6, 4.31e6, 1e7])

    def db(p):
        r = plan.solve_vjp(p, 1, omegas, np.zeros(4), np.zeros(4))
        return 20.0 * np.log10(np.hypot(r["ac_re"], r["ac_im"]))

    target = db(target_p)
    t0 = time.perf_counter()
    p = base.copy()
    scale = np.abs(base)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    losses = []
    for _ in range(50):
        res = plan.solve_bode_mse_vjp(p, 1, omegas, "mag_db_mse", target)
        g = np.asarray(res["param_grads"]).reshape(-1)
        losses.append(float(res["losses"][0]))
        gn = g / np.maximum(np.abs(g), 1e-300)
        m = 0.9 * m + 0.1 * gn
        v = 0.999 * v + 0.001 * gn * gn
        p = p - 0.01 * scale * m / (np.sqrt(v) + 1e-8)
        p = np.maximum(p, 1e-15)
        p[4] = np.clip(p[4], 0.55, 0.75)
        p[5] = np.clip(p[5], 10.0, 1e4)
    wall = time.perf_counter() - t0
    RESULTS["coupled_sizing_50_adam"] = {
        "deck": "s6_ac_adjoint.cir",
        "iterations": 50,
        "wall_ms": wall * 1e3,
        "loss_initial": losses[0],
        "loss_final": losses[-1],
        "loss_ratio": losses[0] / max(losses[-1], 1e-300),
        "params_final": p.tolist(),
    }


def bench_coupled_ngspice_fd() -> None:
    """Zym O(1) coupled DC→AC gradient vs ngspice in-process FD."""
    import zym

    name = "s6_ac_adjoint.cir"
    text = rp.deck_text(name)
    names = ["rc", "cje", "cjc", "rb", "vbb"]
    base = np.array([2000.0, 2e-12, 1e-12, 1e3, 0.65])
    f = 4.3130485e6
    circuit = zym.parse_spice(text, symbolic_params=names)
    plan = circuit.compile_dc_ac_adjoint_plan([circuit.node_id("c")])

    def zym_grad():
        return plan.solve_sensitivities(
            base, 1, np.array([2.0 * math.pi * f]), magnitude=True)

    plan.solve_sensitivities(base, 1, np.array([2.0 * math.pi * f]), magnitude=True)
    zym_s = statistics.median([_time(zym_grad) for _ in range(5)])
    sens = zym_grad()
    zym_mag = np.asarray(sens["mag_sens"]).reshape(-1)

    deltas = {"rc": 1e-4, "cje": 1e-3, "cjc": 1e-3, "rb": 1e-4, "vbb": 1e-5}
    body = "\n".join(
        line for line in text.splitlines()
        if not line.strip().lower().startswith(".op")
    )
    lines = [".control", "set numdgt=17", "set wr_singlescale", "set wr_vecnames"]
    order = []
    for pname in names:
        i = names.index(pname)
        h = base[i] * deltas[pname]
        for sign in (+1.0, -1.0):
            value = base[i] + sign * h
            for j, name_j in enumerate(names):
                lines.append(
                    f"alterparam {name_j} = "
                    f"{base[j] if j != i else value:.17g}")
            lines.append("reset")
            lines.append(f"ac lin 1 {f:.12g} {f:.12g}")
            path = f"{WORK}/coupled_fd_{pname}_{sign:+.0f}.dat"
            lines.append(f"wrdata {path} v(c)")
            order.append((pname, sign, h, path))
    lines += [".endc", ".end", ""]
    run_file = WORK / "coupled_fd.cir"
    run_file.write_text(body + "\n" + "\n".join(lines))

    t0 = time.perf_counter()
    subprocess.run([NGSPICE, "-b", str(run_file)], capture_output=True,
                   text=True, timeout=1800)
    ng_wall = time.perf_counter() - t0
    fd = {}
    for pname in names:
        vals = {}
        for p, sign, h, path in order:
            if p != pname:
                continue
            data = np.loadtxt(path, skiprows=1, ndmin=2)
            z = data[0, 1] + 1j * data[0, 2]
            vals[sign] = complex(z)
        h = base[names.index(pname)] * deltas[pname]
        fd[pname] = (abs(vals[1.0]) - abs(vals[-1.0])) / (2.0 * h)
    agree = max(
        abs(zym_mag[names.index(p)] - fd[p]) / max(abs(fd[p]), 1e-300)
        for p in names
    )
    RESULTS["coupled_vs_ngspice_fd"] = {
        "deck": name,
        "frequency_hz": f,
        "zym_sensitivities_ms": zym_s * 1e3,
        "ngspice_inprocess_fd_ms": ng_wall * 1e3,
        "ngspice_fd_solves": len(order),
        "speedup": ng_wall / zym_s,
        "max_rel_mag_gradient_delta": agree,
    }


def _time(fn) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main() -> int:
    if NGSPICE is None:
        raise SystemExit("ngspice is required for the speed comparison")
    WORK.mkdir(parents=True, exist_ok=True)
    bench_varactor()
    bench_pvt()
    bench_grad10()
    bench_coupled_sizing()
    bench_coupled_ngspice_fd()
    (WORK / "timing.json").write_text(json.dumps(RESULTS, indent=2) + "\n")
    print(json.dumps(RESULTS, indent=2))
    print("\n| benchmark | Zym | ngspice (in-process) |")
    print("|---|---|---|")
    v = RESULTS["varactor_single_corner"]
    print(f"| varactor tank, one PSS corner | {v['zym_hb_solve_ms']:.2f} ms "
          f"(+{v['zym_hb_compile_ms']:.1f} ms compile) | "
          f"{v['ngspice_wall_ms']:.1f} ms wall / {v['ngspice_analysis_ms']:.1f} ms analysis |")
    p = RESULTS["pvt_100_corners"]
    print(f"| 100-corner PVT | {p['zym_batch_ms']:.2f} ms "
          f"({p['zym_per_corner_us']:.1f} us/corner) | "
          f"{p['ngspice_inprocess_ms']:.1f} ms ({p['ngspice_per_corner_us']:.1f} us/corner) |")
    g = RESULTS["gradient_10_params"]
    print(f"| 10-parameter gradient | {g['zym_adjoint_ms']:.2f} ms (O(1) adjoint) | "
          f"{g['ngspice_inprocess_fd_ms']:.1f} ms (20 FD solves) |")
    sz = RESULTS["coupled_sizing_50_adam"]
    print(f"| 50-iter differentiable sizing | {sz['wall_ms']:.1f} ms, "
          f"loss {sz['loss_initial']:.3g} -> {sz['loss_final']:.3g} "
          f"({sz['loss_ratio']:.0f}x) | - |")
    cf = RESULTS["coupled_vs_ngspice_fd"]
    print(f"| coupled DC→AC gradient (5 params) | {cf['zym_sensitivities_ms']:.3f} ms "
          f"| {cf['ngspice_inprocess_fd_ms']:.1f} ms ({cf['ngspice_fd_solves']} FD solves, "
          f"{cf['speedup']:.0f}x slower) |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
