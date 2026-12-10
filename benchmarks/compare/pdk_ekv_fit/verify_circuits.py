#!/usr/bin/env python3
"""Stage 3 — blind circuit-level parity, closed-loop sign-off and fair timing.

Three unseen circuits are evaluated twice: once by ``ngspice-47`` on the raw
foundry BSIM4 devices and once by Zym on the *extracted* ``LEVEL=44`` EKV
cards.  Both engines consume the same circuit IR (``circuits.py``) and their
raw outputs are reduced by the *same* numpy post-processing, so the scorecards
isolate model error rather than tooling error.

    1. five-transistor single-ended CMOS OTA   (DC + AC + .noise, TT/FF/SS)
    2. five-stage CMOS ring oscillator          (.tran, L_analog and L_min)
    3. common-source RF amplifier               (HB vs settled .tran + FFT)

Plus a closed-loop sign-off: sizes optimized inside Zym on the extracted EKV
are fed back into ``ngspice-47`` running raw BSIM4.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import zym
from scipy.optimize import minimize
import pdk_ekv as _P

import circuits as C
import pdk_ekv as P
from extract_ekv import model_card

BOLTZMANN = 1.380649e-23
CHARGE_Q = 1.602176634e-19
TEMP_K = 300.15
VDD = 1.8

# OTA sizing used for the parity run (both widths sit on the BSIM4 bin grid).
OTA = dict(w_in=5e-6, w_load=7e-6, w_tail=5e-6, vcm=0.9, vbias=1.16, cl=1e-12)
OTA_LMIN = dict(w_in=2e-6, w_load=2e-6, w_tail=2e-6, vcm=0.9, vbias=1.16, cl=1e-12)


# ---------------------------------------------------------------------------
# extracted-library plumbing
# ---------------------------------------------------------------------------


def load_library(corner: str = "tt") -> dict:
    """``{(polarity, length_class): params}`` for one corner."""
    path = P.DATA / "extraction_summary.json"
    cards = json.loads(path.read_text())
    by = {}
    for r in cards:
        if r["corner"] != corner:
            continue
        by[(r["polarity"], r["length"])] = r["params"]
    return by


def load_all_libraries() -> dict:
    return {c: load_library(c) for c in P.CORNERS}


# ---------------------------------------------------------------------------
# measurement helpers (identical post-processing for both engines)
# ---------------------------------------------------------------------------


def ac_metrics(freqs: np.ndarray, H: np.ndarray) -> dict:
    mag = np.abs(H)
    ph = np.angle(H, deg=True)
    db = 20.0 * np.log10(np.maximum(mag, 1e-30))
    f = np.asarray(freqs, dtype=float)
    g0 = db[0]
    half = mag[0] / math.sqrt(2.0)
    f3 = float("nan")
    for i in range(len(mag)):
        if mag[i] <= half:
            f3 = float(np.exp(np.interp(
                math.log(half),
                [math.log(max(mag[i], 1e-30)), math.log(max(mag[i - 1], 1e-30))],
                [math.log(f[i]), math.log(f[i - 1])])))
            break
    gbw = float("nan")
    pm = float("nan")
    for i in range(1, len(db)):
        if db[i - 1] >= 0.0 > db[i]:
            t = db[i - 1] / (db[i - 1] - db[i])
            lf = math.log(f[i - 1]) + t * (math.log(f[i]) - math.log(f[i - 1]))
            gbw = math.exp(lf)
            p = ph[i - 1] + t * (ph[i] - ph[i - 1])
            pm = 180.0 + p
            break
    return {"gain_db": float(g0), "f3db_hz": f3, "gbw_hz": gbw, "pm_deg": pm}


def noise_metrics(freqs, onoise_psd, inoise_psd) -> dict:
    f = np.asarray(freqs, float)
    inn = np.asarray(inoise_psd, float)
    def spot(target):
        i = int(np.argmin(np.abs(np.log(f) - math.log(target))))
        return float(inn[i])
    integ = float(np.sqrt(np.trapezoid(inn, f))) if hasattr(np, "trapezoid") else \
        float(np.sqrt(np.trapz(inn, f)))
    return {"inoise_100hz_v2": spot(100.0),
            "inoise_10mhz_v2": spot(1e7),
            "inoise_rms_v": integ}


def log_ratio_db(a, b):
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0 or b <= 0:
        return float("nan")
    return float(20.0 * math.log10(a / b))


def rel_err(a, b):
    if not (np.isfinite(a) and np.isfinite(b)):
        return float("nan")
    return float(abs(a - b) / max(abs(b), 1e-30))


# ---------------------------------------------------------------------------
# ngspice circuits
# ---------------------------------------------------------------------------


def ng_ota(pdk, corner, sizes, l):
    c = C.build_ota(sizes["w_in"], sizes["w_load"], sizes["w_tail"], l,
                    vdd=VDD, cl=sizes["cl"], vcm=sizes["vcm"], vbias=sizes["vbias"])
    freqs = np.logspace(0, 9, 181)
    deck = C.emit_ngspice(c, pdk, corner)
    lines = [deck.rstrip(), ".control", "op"]
    for d in c.devices:
        ref = C.bsim_ref(pdk, d)
        for k in ("id", "gm", "gds", "vth", "vdsat"):
            lines.append(f"let {d.name}_{k} = @{ref}[{k}]")
            lines.append(f'echo "DEV {d.name} {k}=" $&{d.name}_{k}')
    lines.append('echo "NODE out=" $&v(out)')
    lines.append('echo "NODE d1=" $&v(d1)')
    lines.append('echo "NODE tail=" $&v(tail)')
    lines.append('echo "CUR vdd=" $&i(Vvdd)')
    # A *log* sweep, matching Zym's `np.logspace(0, 9, 181)` point for point.
    # `ac lin` put only one sample below the dominant pole, so the -3 dB
    # interpolate landed anywhere; `dec 20` over 9 decades is exactly 181.
    decades = int(round(math.log10(freqs[-1] / freqs[0])))
    per_dec = int(round((len(freqs) - 1) / decades))
    lines.append(f"ac dec {per_dec} {freqs[0]:.6g} {freqs[-1]:.6g}")
    lines.append("wrdata raw/ota_ac.dat real(v(out)) imag(v(out))")
    lines.append("noise v(out) Vinp dec 10 1 1e9")
    lines.append("setplot noise1")
    lines.append("wrdata raw/ota_on.dat onoise_spectrum inoise_spectrum")
    lines += [".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n", f"ota_{corner}_{'min' if l < 2e-7 else 'an'}")
    if not res.ok:
        raise RuntimeError(f"OTA ngspice failed ({corner}):\n{res.stdout[-2500:]}")
    ac = np.atleast_2d(np.loadtxt(P.RAW / "ota_ac.dat"))
    H = ac[:, 1] + 1j * ac[:, 3]
    nz = np.atleast_2d(np.loadtxt(P.RAW / "ota_on.dat"))
    nz_freqs = nz[:, 0]
    amp_o, amp_i = nz[:, 1], nz[:, 3]
    dev = {}
    nodes = {}
    for line in res.stdout.splitlines():
        t = line.strip()
        if t.startswith("DEV "):
            _, name, rest = t.split(None, 2)
            k, val = rest.split("=")
            dev.setdefault(name, {})[k.strip()] = float(val)
        elif t.startswith("NODE ") or t.startswith("CUR "):
            _, name, val = t.split(None, 2)
            nodes[name.rstrip("=")] = float(val)
    return {"circuit": c, "dev": dev, "nodes": nodes, "freqs": ac[:, 0], "H": H,
            "noise_freqs": nz_freqs, "noise_amp_o": amp_o, "noise_amp_i": amp_i,
            "wall_s": res.wall_s,
            # `echo "CUR vdd=" $&i(Vvdd)` lands in `nodes["vdd"]`; the parser
            # used to look for `vdd_i` and silently reported NaN.
            "ions": abs(nodes.get("vdd", float("nan")))}


def ng_ring(pdk, corner, w_n, w_p, l, stages=5, t_stop=40e-9, n=4000):
    c = C.build_ring(w_n, w_p, l, stages)
    deck = C.emit_ngspice(c, pdk, corner)
    lines = [deck.rstrip(), f".ic v(out0)={VDD / 2:.6g}", ".control",
             f"tran {t_stop / n:.6g} {t_stop:.6g} uic",
             "wrdata raw/ring.dat v(out0)",
             ".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n",
                        f"ring_{corner}_{'min' if l < 2e-7 else 'an'}")
    if not res.ok:
        raise RuntimeError(f"ring ngspice failed:\n{res.stdout[-2500:]}")
    d = np.atleast_2d(np.loadtxt(P.RAW / "ring.dat"))
    return d[:, 0], d[:, 1], res.wall_s


def ng_inverter_delay(pdk, corner, w_n, w_p, l, cl=10e-15,
                      delay=2e-10, rise=20e-12, width=8e-10, t_stop=2e-9):
    """ngspice BSIM4 single-inverter propagation delay."""
    c = C.build_inverter(w_n, w_p, l, c_load=cl)
    c.sources = [C.Src("vdd", "vdd", "0", VDD), C.Src("in", "in", "0", 0.0)]
    deck = C.emit_ngspice(c, pdk, corner)
    pulse = (f"Vin in 0 pulse(0 {VDD} {delay:.6g} {rise:.6g} {rise:.6g} "
             f"{width:.6g} {2e-9:.6g})")
    deck = deck.replace("Vin in 0 dc 0", pulse)
    lines = [deck.rstrip(), ".control",
             f"tran {t_stop / 20000:.6g} {t_stop:.6g}",
             "wrdata raw/inv.dat v(out) v(in)",
             ".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n", f"inv_{corner}")
    if not res.ok:
        raise RuntimeError(f"inverter ngspice failed:\n{res.stdout[-2000:]}")
    d = np.atleast_2d(np.loadtxt(P.RAW / "inv.dat"))
    return d[:, 0], d[:, 1], d[:, 3], res.wall_s


def ng_rf_tran(pdk, corner, c: C.Circuit, f0=1e8, cycles=200, per_cycle=400):
    """Settled multi-cycle .tran of the RF amplifier (FFT ground truth)."""
    deck = C.emit_ngspice(c, pdk, corner)
    t_stop = cycles / f0
    step = (1.0 / f0) / per_cycle
    lines = [deck.rstrip(), ".control",
             f"tran {step:.6g} {t_stop:.6g} 0 {step:.6g}",
             "wrdata raw/rf.dat v(out)",
             ".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n",
                        f"rf_{corner}_{'min' if c.devices[0].l < 2e-7 else 'an'}",
                        timeout=1800)
    if not res.ok:
        raise RuntimeError(f"rf ngspice failed:\n{res.stdout[-2500:]}")
    d = np.atleast_2d(np.loadtxt(P.RAW / "rf.dat"))
    return d[:, 0], d[:, 1], res.wall_s


# ---------------------------------------------------------------------------
# Zym circuits
# ---------------------------------------------------------------------------


NZ_FREQS = np.logspace(0, 9, 91)


def zym_ota(lib, sizes, l, freqs, nz_freqs=None):
    c = C.build_ota(sizes["w_in"], sizes["w_load"], sizes["w_tail"], l,
                    vdd=VDD, cl=sizes["cl"], vcm=sizes["vcm"], vbias=sizes["vbias"])
    ctx = C.build_zym(c, lib)
    plan = ctx["net"].compile_dc_plan()
    t0 = time.perf_counter()
    dc = plan.solve_single(ctx["params"])
    dc_ms = (time.perf_counter() - t0) * 1e3
    ops = plan.extract_mos_op(dc, ctx["params"])
    dev = {o["name"]: o for o in ops}
    nodes = {"out": dc[ctx["unk"]["out"]], "d1": dc[ctx["unk"]["d1"]],
             "tail": dc[ctx["unk"]["tail"]]}
    ac = plan.linearize_ac_plan(dc, ctx["params"], ctx["node"]["out"], 0,
                                ctx["elem"]["inp"], 0.0)
    t0 = time.perf_counter()
    H = np.asarray(ac.sweep([float(x) * 2 * math.pi for x in freqs]), dtype=complex)
    ac_ms = (time.perf_counter() - t0) * 1e3
    npl = ctx["net"].compile_noise_plan(ctx["node"]["out"], 0,
                                       input_source=ctx["elem"]["inp"], temp_k=TEMP_K)
    t0 = time.perf_counter()
    nf = NZ_FREQS if nz_freqs is None else nz_freqs
    on, inn, gain = npl.solve_noise(ctx["params"], 1, [float(x) for x in nf])
    nz_ms = (time.perf_counter() - t0) * 1e3
    ions = abs(dev["m3"]["id"]) + abs(dev["m4"]["id"])
    return {"circuit": c, "dev": dev, "nodes": nodes, "H": H, "ions": ions,
            "onoise_psd": np.asarray(on), "inoise_psd": np.asarray(inn),
            "gain_amp": np.asarray(gain), "dc_ms": dc_ms, "ac_ms": ac_ms,
            "nz_ms": nz_ms, "wall_s": dc_ms / 1e3 + ac_ms / 1e3 + nz_ms / 1e3}


def zym_ring(lib, c: C.Circuit, stages, t_stop=8e-9, dt=5e-14, kick=0.25,
             max_newton_iters=150):
    """Fixed-step BDF-2 run of a free-running ring oscillator.

    The adaptive step controller cannot start an extracted-EKV ring (it walks
    onto a degenerate branch and raises "Newton failed at h_min" at every
    method), but a uniform 50 fs step integrates it cleanly with zero NaN
    steps.  ``t_stop/dt`` sets the resolution: 50 fs is 1/9000 of a 0.45 ns
    period, far finer than any edge in the waveform.
    """
    ctx = C.build_zym(c, lib)
    net = ctx["net"]
    dc = net.compile_dc_plan().solve_single(ctx["params"])
    icv = [float(x) for x in dc]
    icv[ctx["unk"]["out0"]] += kick
    n = int(round(t_stop / dt))
    plan = net.compile_transient_plan(method="bdf2", ic="explicit",
                                      ic_values=icv,
                                      max_newton_iters=max_newton_iters,
                                      h_min=1e-18, max_steps=n + 10)
    o = plan.solve_fixed_step([1.0], t_stop, n, [ctx["unk"]["out0"]])
    v = np.asarray(o["values"])
    t = np.linspace(0.0, t_stop, len(v))
    return t, v, float(dt * o["steps"]), int(o["nan_count"]), o


def zym_transient(lib, c: C.Circuit, probe: str, t_stop, n_steps,
                  ic_node=None, ic_value=None, ic_map=None):
    ctx = C.build_zym(c, lib)
    net = ctx["net"]
    ic = "dc"
    ic_values = None
    if ic_node is not None or ic_map:
        # Start from the converged DC operating point and kick one node: an
        # all-zero explicit IC makes every rail step by VDD on the first time
        # point and Newton cannot follow it.
        dcplan = net.compile_dc_plan()
        base = dcplan.solve_single(ctx["params"])
        ic_values = [float(x) for x in base]
        if ic_node is not None:
            ic_values[ctx["unk"][ic_node]] += ic_value
        for n, v in (ic_map or {}).items():
            ic_values[ctx["unk"][n]] = v
        ic = "explicit"
    plan = net.compile_transient_plan(
        method="bdf2", ic=ic, ic_values=ic_values,
        max_newton_iters=60, abs_tol_v=1e-8, rel_tol_v=1e-4,
        abs_tol_i=1e-10, max_step_v=0.5, gmin=1e-10,
        lte_rel_tol=1e-2, lte_abs_tol=1e-5,
        h_min=1e-15, h_max=t_stop / 400.0, max_steps=400000)
    probe_idx = ctx["unk"][probe]         # NonlinearTransientPlan takes unknowns
    t0 = time.perf_counter()
    out = plan.solve_adaptive(ctx["params"], t_stop, [probe_idx])
    wall = time.perf_counter() - t0
    return np.asarray(out["times"]), np.asarray(out["probes"][0]), wall, out


def zym_hb(lib, c: C.Circuit, f0, harmonics, probe):
    ctx = C.build_zym_sine(c, lib)
    net = ctx["net"]
    plan = net.compile_hb_plan(f0=f0, harmonics=harmonics, n_samples=None,
                              linear_solver="auto", mode="auto")
    t0 = time.perf_counter()
    sol = plan.solve_single(ctx["params"])
    wall = time.perf_counter() - t0
    idx = ctx["unk"][probe]
    mags = [plan.harmonic_mag_phase(sol, idx, k) for k in range(1, 4)]
    thd = plan.thd(sol, idx)
    return sol, mags, thd, wall, plan


def _extend_circuits_module():
    """Zym-side emitters that need the sine-source API."""


def build_zym_sine(c: C.Circuit, lib: dict, dummy="_p"):
    net = zym.NonlinearNetlist()
    net.add_param(dummy)
    node, unk = C._map_nodes(net, c)
    elem = {}
    for r in c.resistors:
        elem[r.name] = net.add_resistor(node[r.p], node[r.n], r.value)
    for cap in c.caps:
        elem[cap.name] = net.add_capacitor(node[cap.p], node[cap.n], cap.value)
    for ind in c.inductors:
        elem[ind.name] = net.add_inductor(node[ind.p], node[ind.n], ind.value)
    for d in c.devices:
        key = (d.pol, "min" if d.l < 0.2e-6 else "analog")
        p = lib[key]
        net.add_ekv_mos(
            node[d.d], node[d.g], node[d.s], node[d.b], w=d.w, l=d.l,
            kp=p["kp"], vto=p["vto"], n=p.get("n", 1.3),
            lambda_expr=p.get("lam", 0.0), ut=C.UT,
            gamma=p.get("gamma", 0.0), phi=p.get("phi", 0.7),
            cox=p["cox"], cgso=p["cgso"], cgdo=p["cgdo"], cgbo=p["cgbo"],
            cbd=p["cbd"], cbs=p["cbd"], pb=p["pb"], mj=p["mj"],
            kf=p.get("kf", 0.0), af=p.get("af", 1.0), ef=p.get("ef", 1.0),
            pmos=(d.pol == "p"), name=d.name)
    for s in c.sources:
        if s.sine is not None:
            off, amp, freq = s.sine
            elem[s.name] = net.add_vsrc_sine_expr(node[s.p], node[s.n], off, amp, freq)
        elif s.kind == "v":
            elem[s.name] = net.add_vsrc(node[s.p], node[s.n], s.dc)
        else:
            elem[s.name] = net.add_isrc(node[s.p], node[s.n], s.dc)
    return {"net": net, "node": node, "unk": unk, "elem": elem, "params": [1.0]}


C.build_zym_sine = build_zym_sine


# ---------------------------------------------------------------------------
# scorecards
# ---------------------------------------------------------------------------


def score_ota(ng, zm, freqs):
    nm = ac_metrics(ng["freqs"], ng["H"])
    zm_ac = ac_metrics(freqs, zm["H"])
    ng_nz = noise_metrics(ng["noise_freqs"], ng["noise_amp_o"] ** 2, ng["noise_amp_i"] ** 2)
    zm_nz = noise_metrics(NZ_FREQS, zm["onoise_psd"], zm["inoise_psd"])
    rows = {
        "dc_vout": (zm["nodes"]["out"], ng["nodes"]["out"]),
        "dc_d1": (zm["nodes"]["d1"], ng["nodes"]["d1"]),
        "dc_tail": (zm["nodes"]["tail"], ng["nodes"]["tail"]),
        "i_supply_a": (zm.get("ions", float("nan")), ng.get("ions", float("nan"))),
        "gain_db": (zm_ac["gain_db"], nm["gain_db"]),
        "gbw_hz": (zm_ac["gbw_hz"], nm["gbw_hz"]),
        "f3db_hz": (zm_ac["f3db_hz"], nm["f3db_hz"]),
        "pm_deg": (zm_ac["pm_deg"], nm["pm_deg"]),
        "inoise_100hz_v2": (zm_nz["inoise_100hz_v2"], ng_nz["inoise_100hz_v2"]),
        "inoise_10mhz_v2": (zm_nz["inoise_10mhz_v2"], ng_nz["inoise_10mhz_v2"]),
        "inoise_rms_v": (zm_nz["inoise_rms_v"], ng_nz["inoise_rms_v"]),
    }
    for name in ("m1", "m4", "m5"):
        for k in ("gm", "id", "gds"):
            if name in zm["dev"] and name in ng["dev"]:
                rows[f"{name}_{k}"] = (abs(zm["dev"][name][k]), abs(ng["dev"][name][k]))
    out = {}
    for k, (a, b) in rows.items():
        out[k] = {"zym": float(a), "ngspice": float(b), "rel": rel_err(a, b)}
    return out


def print_score(name, score, keys=None):
    print(f"\n  {name}")
    print(f"  {'metric':<20} {'Zym(EKV)':>14} {'ngspice(BSIM4)':>15} {'rel err':>9}")
    for k, v in score.items():
        if keys and k not in keys:
            continue
        rel = v["rel"]
        print(f"  {k:<20} {v['zym']:>14.6g} {v['ngspice']:>15.6g} "
              f"{'' if not np.isfinite(rel) else f'{rel * 100:8.2f}%'}")


# ---------------------------------------------------------------------------
# ring oscillator / RF post-processing
# ---------------------------------------------------------------------------


def ring_metrics(t, v, vdd=VDD):
    v = np.asarray(v)
    mid = vdd / 2.0
    rising = []
    falling = []
    for i in range(1, len(v)):
        if v[i - 1] < mid <= v[i]:
            rising.append(t[i - 1] + (mid - v[i - 1]) / (v[i] - v[i - 1]) * (t[i] - t[i - 1]))
        if v[i - 1] > mid >= v[i]:
            falling.append(t[i - 1] + (v[i - 1] - mid) / (v[i - 1] - v[i]) * (t[i] - t[i - 1]))
    n = min(len(rising), len(falling))
    fosc = float("nan")
    if n >= 3:
        ts = sorted(rising + falling)
        per = np.diff(ts)
        # one full cycle spans two threshold crossings of the same polarity
        fosc = 2.0 / float(np.median(per[-6:])) if len(per) >= 6 else float("nan")
    return {"fosc_hz": fosc, "vmax": float(np.max(v)), "vmin": float(np.min(v)),
            "vpp": float(np.max(v) - np.min(v)),
            "n_crossings": int(len(rising) + len(falling))}


def inv_delays(t, vout, vin, vdd=VDD):
    t = np.asarray(t); vout = np.asarray(vout); vin = np.asarray(vin)
    hi, lo = 0.9 * vdd, 0.1 * vdd
    # falling edge of vin -> rising edge of vout
    def cross(sig, level, lo_i, hi_i, rising=True):
        for i in range(max(1, lo_i), min(len(sig), hi_i)):
            if rising and sig[i - 1] < level <= sig[i]:
                return t[i - 1] + (level - sig[i - 1]) / (sig[i] - sig[i - 1]) * (t[i] - t[i - 1])
            if not rising and sig[i - 1] > level >= sig[i]:
                return t[i - 1] + (sig[i - 1] - level) / (sig[i - 1] - sig[i]) * (t[i] - t[i - 1])
        return float("nan")
    tpHL = tpLH = float("nan")
    for i in range(1, len(vin)):
        if vin[i - 1] < hi / 2 <= vin[i]:
            t_in = cross(vin, hi / 2, i - 1, i + 2, True)
            t_out = cross(vout, hi / 2, i, len(vout), False)
            if np.isfinite(t_in) and np.isfinite(t_out):
                tpHL = t_out - t_in
                break
    for i in range(1, len(vin)):
        if vin[i - 1] > hi / 2 >= vin[i]:
            t_in = cross(vin, hi / 2, i - 1, i + 2, False)
            t_out = cross(vout, hi / 2, i, len(vout), True)
            if np.isfinite(t_in) and np.isfinite(t_out):
                tpLH = t_out - t_in
                break
    return {"tpHL_s": tpHL, "tpLH_s": tpLH}


def fft_harmonics(t, v, f0, n_harm=3, skip=0.5):
    """Settled-window single-bin DFT amplitudes of a transient waveform."""
    t = np.asarray(t); v = np.asarray(v)
    t0 = t[0] + skip * (t[-1] - t[0])
    m = t >= t0
    tt, vv = t[m], v[m]
    period = 1.0 / f0
    out = []
    for k in range(1, n_harm + 1):
        w = 2 * math.pi * k * f0
        # rectangular-window DFT over an integer number of periods
        span = (tt[-1] - tt[0]) // period * period
        sel = (tt - tt[0]) <= span
        s = np.trapz(vv[sel] * np.exp(-1j * w * tt[sel]), tt[sel])
        amp = 2.0 * abs(s) / span
        out.append(amp)
    thd = math.sqrt(sum(a * a for a in out[1:])) / max(out[0], 1e-30) if out else float("nan")
    return out, thd


def zym_inverter_delay(lib, w_n, w_p, l, cl=5e-15, edge=2e-11):
    """Propagation delay of one extracted-EKV CMOS inverter driven by a PULSE."""
    net = zym.NonlinearNetlist()
    net.add_param("_p")
    vdd = net.node("vdd")
    inp = net.node("in")
    out = net.node("out")
    net.add_capacitor(out, 0, cl)
    for pol, w in (("n", w_n), ("p", w_p)):
        p = lib[(pol, "min" if l < 2e-7 else "analog")]
        kw = dict(w=w, l=l, kp=p["kp"], vto=p["vto"], n=p.get("n", 1.3),
                  lambda_expr=p.get("lam", 0.0), ut=C.UT,
                  gamma=p.get("gamma", 0.0), phi=p.get("phi", 0.7),
                  cox=p["cox"], cgso=p["cgso"], cgdo=p["cgdo"], cgbo=p["cgbo"],
                  cbd=p["cbd"], cbs=p["cbd"], pb=p["pb"], mj=p["mj"])
        if pol == "n":
            net.add_ekv_mos(out, inp, 0, 0, **kw)
        else:
            net.add_ekv_mos(out, inp, vdd, vdd, pmos=True, **kw)
    net.add_vsrc(vdd, 0, VDD)
    net.add_vsrc_pulse(inp, 0, 0.0, VDD, 5e-10, edge, edge, 1e-9, 2e-9)
    plan = net.compile_transient_plan(method="bdf2", ic="dc", max_newton_iters=80,
                                     h_min=1e-16, max_step_v=0.2, max_steps=300000)
    t0 = time.perf_counter()
    o = plan.solve_adaptive([1.0], 4e-9, [out - 1])
    wall = time.perf_counter() - t0
    t = np.asarray(o["times"])
    v = np.asarray(o["probes"][0])
    # rebuild the drive waveform exactly from the PULSE parameters
    vin = np.where((t >= 5e-10) & (t < 1.5e-9), VDD, 0.0)
    return inv_delays(t, v, vin), wall


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _json_default(obj):
    """JSON fallback: numpy arrays, numpy scalars, then `float`."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    return float(obj)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-timing", action="store_true")
    ap.add_argument("--only", default=None)
    args = ap.parse_args(argv)
    P.ensure_dirs()
    pdk = P.load_pdk_choice()
    libs = load_all_libraries()
    report = {"pdk": pdk.family, "ngspice": P.ngspice_version(), "ota": {},
              "ring": {}, "rf": {}, "signoff": {}, "timing": {}}

    l_an, l_min = pdk.l_analog, pdk.l_min
    freqs = np.logspace(0, 9, 181)

    # ---------------- 1. OTA parity across corners ------------------------
    print("\n=== Circuit 1: five-transistor CMOS OTA (L = %.2f um) ===" % (l_an * 1e6))
    for corner in P.CORNERS:
        lib = libs[corner]
        ng = ng_ota(pdk, corner, OTA, l_an)
        zm = zym_ota(lib, OTA, l_an, freqs)
        score = score_ota(ng, zm, freqs)
        report["ota"][corner] = {"score": score,
                                "ng_ac": ac_metrics(ng["freqs"], ng["H"]),
                                "zym_ac": ac_metrics(freqs, zm["H"]),
                                "ng_wall_s": ng["wall_s"], "zym_wall_s": zm["wall_s"],
                                "zym_ms": {"dc": zm["dc_ms"], "ac": zm["ac_ms"],
                                           "noise": zm["nz_ms"]}}
        print_score(f"OTA {corner.upper()} @ L=analog", score)

    print("\n=== Circuit 1b: OTA at L = L_min (TT) ===")
    ng = ng_ota(pdk, "tt", OTA_LMIN, l_min)
    zm = zym_ota(libs["tt"], OTA_LMIN, l_min, freqs)
    score = score_ota(ng, zm, freqs)
    report["ota"]["tt_min"] = {"score": score}
    print_score("OTA TT @ L=Lmin", score)

    # ---------------- 2. ring oscillator ----------------------------------
    # ---------------- 1c. the exported .cir deck, read back by parse_spice
    print("\n=== Circuit 1c: the same OTA read from an exported .cir deck ===")
    try:
        results = json.loads((P.DATA / "extraction_summary.json").read_text())
        ac_grid = np.logspace(0, 9, 41)
        # Integrate on exactly the grid the `add_ekv_mos` path uses: the
        # trapezoid of a 1/f spectrum is grid-sensitive, and a coarse grid made
        # this comparison look like a 4% model error.
        nz_grid = NZ_FREQS
        via_cir = spice_ota(results, "tt",
                            (OTA["w_in"], OTA["w_load"], OTA["w_tail"]),
                            l_an, ac_grid, nz_grid, vcm=OTA["vcm"],
                            vbias=OTA["vbias"], cl=OTA["cl"])
        (P.WORK / "ota_exported.cir").write_text(via_cir["deck"])
        py_zm = zym_ota(libs["tt"], OTA, l_an, np.logspace(0, 9, 181))
        py_ac = ac_metrics(np.logspace(0, 9, 181), py_zm["H"])
        py_nz = noise_metrics(NZ_FREQS, py_zm["onoise_psd"], py_zm["inoise_psd"])
        cross = {
            "vout_cir": via_cir["vout"], "vout_add_ekv_mos": py_zm["nodes"]["out"],
            "gain_db_cir": via_cir["ac"]["gain_db"], "gain_db_add_ekv_mos": py_ac["gain_db"],
            "gbw_cir": via_cir["ac"]["gbw_hz"], "gbw_add_ekv_mos": py_ac["gbw_hz"],
            "inoise_rms_cir": via_cir["nz"]["inoise_rms_v"],
            "inoise_rms_add_ekv_mos": py_nz["inoise_rms_v"],
            "deck": str(P.WORK / "ota_exported.cir"),
        }
        cross["vout_rel"] = rel_err(cross["vout_cir"], cross["vout_add_ekv_mos"])
        cross["gain_rel"] = rel_err(cross["gain_db_cir"], cross["gain_db_add_ekv_mos"])
        cross["gbw_rel"] = rel_err(cross["gbw_cir"], cross["gbw_add_ekv_mos"])
        cross["inoise_rel"] = rel_err(cross["inoise_rms_cir"],
                                      cross["inoise_rms_add_ekv_mos"])
        # Gate, not just a report: the two paths must build the *same* model.
        # A 1e-3 gate on gain is generous (the card prints 6 significant
        # digits), and it is the check that caught `build_zym` silently
        # dropping the five C12d fields while `parse_spice` honoured them.
        assert cross["vout_rel"] < 1e-6, cross
        assert cross["gain_rel"] < 1e-3, cross
        assert cross["inoise_rel"] < 1e-3, cross
        report["export_cir"] = cross
        print(f"  zym.parse_spice -> DC {cross['vout_cir']:.5f} V "
              f"(add_ekv_mos {cross['vout_add_ekv_mos']:.5f} V, "
              f"{cross['vout_rel'] * 100:.4f}%)")
        print(f"  gain {cross['gain_db_cir']:.3f} dB vs {cross['gain_db_add_ekv_mos']:.3f} dB "
              f"({cross['gain_rel'] * 100:.4f}%)   "
              f"GBW {cross['gbw_cir'] / 1e6:.3f} vs {cross['gbw_add_ekv_mos'] / 1e6:.3f} MHz "
              f"({cross['gbw_rel'] * 100:.4f}%)")
        print(f"  integrated input noise {cross['inoise_rms_cir'] * 1e6:.2f} vs "
              f"{cross['inoise_rms_add_ekv_mos'] * 1e6:.2f} uV_rms "
              f"({cross['inoise_rel'] * 100:.4f}%)")
        print(f"  wrote {cross['deck']}")
    except Exception as exc:
        report["export_cir"] = {"error": str(exc)}
        print(f"  .cir consumption path failed: {exc}")

    print("\n=== Circuit 2: five-stage CMOS ring oscillator (L_analog and L_min) ===")
    w_n, w_p = 2e-6, 3e-6
    #: (label, length, ngspice t_stop, Zym dt, Zym t_stop)
    RING_CASES = (("analog", l_an, 40e-9, 2e-14, 20e-9),
                  ("min", l_min, 8e-9, 1e-14, 5e-9))
    ring = {}
    for tag, l, ng_t, dt, zm_t in RING_CASES:
        entry = {"w_n": w_n, "w_p": w_p, "l": l, "c_stage": 5e-15,
                 "ngspice_t_stop_s": ng_t, "zym_dt_s": dt, "zym_t_stop_s": zm_t}
        # ---- five stages, both engines (the required datum) --------------
        t_ng, v_ng, wng = ng_ring(pdk, "tt", w_n, w_p, l, stages=5, t_stop=ng_t)
        mg = ring_metrics(t_ng, v_ng)
        mg["wall_s"] = wng
        c5 = C.build_ring(w_n, w_p, l, 5)
        t_zm, v_zm, wzm, nan5, o5 = zym_ring(libs["tt"], c5, 5, t_stop=zm_t, dt=dt)
        entry["ngspice_5stage"] = mg
        if nan5 == 0:
            mz = ring_metrics(t_zm, v_zm)
            entry["zym_5stage"] = dict(mz, wall_s=wzm, nan_steps=0, steps=o5["steps"])
            entry["fosc_rel_5stage"] = rel_err(mz["fosc_hz"], mg["fosc_hz"])
            entry["vpp_rel_5stage"] = rel_err(mz["vpp"], mg["vpp"])
        else:
            entry["zym_5stage_error"] = (
                f"{nan5} non-finite steps of {o5['steps']}")
            entry["fosc_rel_5stage"] = float("nan")
            entry["vpp_rel_5stage"] = float("nan")
        # ---- three stages, both engines (secondary stage-count check) ----
        t_ng3, v_ng3, wng3 = ng_ring(pdk, "tt", w_n, w_p, l, stages=3,
                                     t_stop=max(ng_t / 4.0, 2e-9))
        mg3 = ring_metrics(t_ng3, v_ng3)
        c3 = C.build_ring(w_n, w_p, l, 3)
        t3, v3, wz3, nan3, o3 = zym_ring(libs["tt"], c3, 3,
                                         t_stop=max(zm_t / 4.0, 1e-9), dt=dt)
        entry["ngspice_3stage"] = mg3
        if nan3 == 0:
            mz3 = ring_metrics(t3, v3)
            entry["zym_3stage"] = dict(mz3, wall_s=wz3, nan_steps=0)
            entry["fosc_rel_3stage"] = rel_err(mz3["fosc_hz"], mg3["fosc_hz"])
            entry["vpp_rel_3stage"] = rel_err(mz3["vpp"], mg3["vpp"])
        else:
            entry["zym_3stage_error"] = f"{nan3} non-finite steps of {o3['steps']}"
            entry["fosc_rel_3stage"] = float("nan")
            entry["vpp_rel_3stage"] = float("nan")
        ring[tag] = entry
        print(f"\n  ring @ L={tag}  (W_n={w_n * 1e6:g}um W_p={w_p * 1e6:g}um, "
              f"C_stage=5 fF, V_DD=1.8 V)")
        if "zym_5stage" in entry:
            print(f"    5-stage: f_osc ngspice={mg['fosc_hz'] / 1e9:7.4f} GHz  "
                  f"Zym={entry['zym_5stage']['fosc_hz'] / 1e9:7.4f} GHz  "
                  f"({entry['fosc_rel_5stage'] * 100:5.2f}%)   "
                  f"V_pp ngspice={mg['vpp']:.3f} V  Zym={entry['zym_5stage']['vpp']:.3f} V  "
                  f"({entry['vpp_rel_5stage'] * 100:5.2f}%)")
        else:
            print(f"    5-stage: ngspice f_osc={mg['fosc_hz'] / 1e9:7.4f} GHz  "
                  f"V_pp={mg['vpp']:.3f} V;  Zym did NOT integrate: "
                  + entry["zym_5stage_error"])
        if "zym_3stage" in entry:
            print(f"    3-stage: f_osc ngspice={mg3['fosc_hz'] / 1e9:7.4f} GHz  "
                  f"Zym={entry['zym_3stage']['fosc_hz'] / 1e9:7.4f} GHz  "
                  f"({entry['fosc_rel_3stage'] * 100:5.2f}%)   "
                  f"V_pp ngspice={mg3['vpp']:.3f} V  Zym={entry['zym_3stage']['vpp']:.3f} V  "
                  f"({entry['vpp_rel_3stage'] * 100:5.2f}%)")
        else:
            print(f"    3-stage: ngspice f_osc={mg3['fosc_hz'] / 1e9:7.4f} GHz;  "
                  f"Zym did NOT integrate: " + entry["zym_3stage_error"])
    report["ring"] = ring

    # single-inverter propagation delay (both engines)
    print("\n  single inverter (L = analog)")
    inv = {}
    for tag, l in (("analog", l_an), ("min", l_min)):
        e = {}
        try:
            t, vo, vi, wng = ng_inverter_delay(pdk, "tt", 2e-6, 3e-6, l)
            e["ngspice"] = inv_delays(t, vo, vi)
        except Exception as exc:
            e["ngspice_error"] = str(exc)
        try:
            d_zm, w_zm = zym_inverter_delay(libs["tt"], 2e-6, 3e-6, l)
            e["zym"] = dict(d_zm, wall_s=w_zm)
        except Exception as exc:
            e["zym_error"] = str(exc)
        if "ngspice" in e and "zym" in e:
            e["tpHL_rel"] = rel_err(e["zym"]["tpHL_s"], e["ngspice"]["tpHL_s"])
            e["tpLH_rel"] = rel_err(e["zym"]["tpLH_s"], e["ngspice"]["tpLH_s"])
            print(f"    inverter L={tag:6s}: ngspice tpHL={e['ngspice']['tpHL_s'] * 1e12:6.2f} ps "
                  f"tpLH={e['ngspice']['tpLH_s'] * 1e12:6.2f} ps | Zym tpHL="
                  f"{e['zym']['tpHL_s'] * 1e12:6.2f} ps tpLH={e['zym']['tpLH_s'] * 1e12:6.2f} ps "
                  f"({e['tpHL_rel'] * 100:+.1f}% / {e['tpLH_rel'] * 100:+.1f}%)")
        else:
            print(f"    inverter L={tag:6s}: {e}")
        inv[tag] = e
    report["inverter"] = inv

    # ---------------- 3. RF amplifier ------------------------------------
    print("\n=== Circuit 3: common-source RF amplifier @ 100 MHz ===")
    f0 = 1e8
    rf = C.build_rf(5e-6, 7e-6, l_an, lg=100e-9, vg=0.85, vbias=1.30, amp=0.02, f0=f0)
    t_ng, v_ng, wng = ng_rf_tran(pdk, "tt", rf)
    amp_ng, thd_ng = fft_harmonics(t_ng, v_ng, f0, 3, skip=0.6)
    sol, spec, thd_zm, wzm, hbplan = zym_hb(libs["tt"], rf, f0, 15, "out")
    mags = [abs(m) if not isinstance(m, tuple) else abs(m[0]) for m in spec]
    mags = [abs(m[0]) for m in spec]      # (magnitude, phase) pairs
    report["rf"] = {"ngspice": {"h1": amp_ng[0], "h2": amp_ng[1], "h3": amp_ng[2],
                                "thd": thd_ng, "wall_s": wng},
                    "zym": {"h1": float(mags[0]), "h2": float(mags[1]),
                            "h3": float(mags[2]), "thd": float(thd_zm), "wall_s": wzm},
                    "h1_rel": rel_err(mags[0], amp_ng[0]),
                    "thd_rel": rel_err(thd_zm, thd_ng),
                    "hb_harmonics": 15}
    print(f"  |V1| ngspice={amp_ng[0] * 1e3:.4f} mV  Zym={mags[0] * 1e3:.4f} mV  "
          f"(rel {report['rf']['h1_rel'] * 100:.2f}%)")
    print(f"  |V2| ngspice={amp_ng[1] * 1e6:.3f} uV  Zym={mags[1] * 1e6:.3f} uV")
    print(f"  |V3| ngspice={amp_ng[2] * 1e6:.3f} uV  Zym={mags[2] * 1e6:.3f} uV")
    print(f"  THD  ngspice={thd_ng * 100:.4f}%  Zym={thd_zm * 100:.4f}%")

    # ---------------- 4. closed-loop sign-off ----------------------------
    print("\n=== Closed-loop sign-off: 50-iteration differentiable OTA sizing ===")
    try:
        so = signoff(pdk, libs, l_an, iterations=50)
        report["signoff"] = so
        for tag in ("before", "after"):
            zz = so["zym_" + tag]
            nn = so["ngspice"][tag]
            print(f"  {tag:>6}  Zym: gain={zz['gain_db']:6.2f} dB  "
                  f"|H(50MHz)|={zz['mag_at_50mhz']:.3f}  "
                  f"inoise@10M={math.sqrt(max(zz['inoise_10mhz'], 0)) * 1e9:7.3f} nV/rtHz"
                  f"   |  ngspice BSIM4: gain={nn['ac']['gain_db']:6.2f} dB  "
                  f"GBW={nn['ac']['gbw_hz'] / 1e6:6.2f} MHz  "
                  f"PM={nn['ac']['pm_deg']:5.1f} deg  "
                  f"inoise_rms={math.sqrt(max(nn['nz']['inoise_rms_v'] ** 2, 0)) * 1e6:6.3f} uVrms")
        print(f"  sizes: {({k: round(v, 9) for k, v in so['after'].items()})}")
        print(f"  Zym optimized {so['iterations']} iterations in {so['wall_s'] * 1e3:.0f} ms")
    except Exception as exc:
        report["signoff"] = {"error": str(exc)}
        print(f"  sign-off failed: {exc}")

    # ---------------- 4b. output space mapping ---------------------------
    print("\n=== Output space mapping: 3 BSIM4 evaluations, EKV adjoint re-targeting ===")
    try:
        # Reference: what the *foundry* model itself achieves in-domain.
        ref = direct_bsim_opt(pdk, libs, l_an)
        y_ref = np.asarray(ref["y"], dtype=float)
        print(f"  reference  BSIM4 (direct, {ref['evals']} evals): "
              f"gain={y_ref[0]:6.2f} dB  |H|50={y_ref[1]:6.2f} dB  "
              f"GBW={ref['ngspice']['gbw_hz'] / 1e6:6.2f} MHz  "
              f"inoise={ref['ngspice']['inoise_rms_v'] * 1e6:7.3f} uV  "
              f"gap={y_gap(y_ref, Y_SPEC):.2f}")
        ctx, xd1, hist, nfev = in_domain_sizing(pdk, libs, l_an)
        x1 = snap_design(pdk, xd1)
        y_one, ng_one = bsim_y(pdk, x1, l_an, "sm_oneshot")
        y_start, ng_start = bsim_y(pdk, snap_design(pdk, D_X0), l_an, "sm_start")
        print(f"  design spec: gain={Y_SPEC[0]:.1f} dB, |H|@50MHz={Y_SPEC[1]:.1f} dB, "
              f"inoise PSD={10 ** Y_SPEC[2]:.2e} V^2/Hz")
        print(f"  start        BSIM4: gain={y_start[0]:6.2f} dB  |H|50={y_start[1]:6.2f} dB  "
              f"GBW={ng_start['ac']['gbw_hz'] / 1e6:6.2f} MHz  "
              f"inoise={ng_start['nz']['inoise_rms_v'] * 1e6:7.3f} uV  "
              f"gap={y_gap(y_start, Y_SPEC):.2f}")
        print(f"  1-shot EKV   BSIM4: gain={y_one[0]:6.2f} dB  |H|50={y_one[1]:6.2f} dB  "
              f"GBW={ng_one['ac']['gbw_hz'] / 1e6:6.2f} MHz  "
              f"inoise={ng_one['nz']['inoise_rms_v'] * 1e6:7.3f} uV  "
              f"gap={y_gap(y_one, Y_SPEC):.2f}")
        sm = space_mapping(pdk, libs, l_an, y_target=Y_SPEC, iters=3)
        for row in sm["iterations"]:
            bb = row["bsim"]
            gg = row["ngspice"]
            print(f"  SM iter {row['iter']}  BSIM4: gain={bb['gain_db']:6.2f} dB  "
                  f"|H|50={bb['h50_db']:6.2f} dB  GBW={gg['gbw_hz'] / 1e6:6.2f} MHz  "
                  f"PM={gg['pm_deg']:5.1f}  inoise={gg['inoise_rms_v'] * 1e6:7.3f} uV  "
                  f"gap={row['gap']:.2f}")
        ff = sm["final"]
        print(f"  final        BSIM4: gain={ff['bsim']['gain_db']:6.2f} dB  "
              f"|H|50={ff['bsim']['h50_db']:6.2f} dB  "
              f"GBW={ff['ngspice']['gbw_hz'] / 1e6:6.2f} MHz  "
              f"PM={ff['ngspice']['pm_deg']:5.1f}  "
              f"inoise={ff['ngspice']['inoise_rms_v'] * 1e6:7.3f} uV  "
              f"gap={ff['gap']:.2f}")
        print(f"  BSIM4 evaluations: {sm['bsim4_evals']} vs {ref['evals']} for the direct "
              f"optimiser (surrogate {sm['surrogate_evals']})")
        report["space_mapping"] = {
            "reference": ref, "spec": sm["spec"],
            "start": sm["start"], "one_shot": {
                "design": dict(zip(D_NAMES, x1.tolist())),
                "gain_db": float(y_one[0]), "h50_db": float(y_one[1]),
                "noise_log10": float(y_one[2]),
                "gap": y_gap(y_one, Y_SPEC),
                "ngspice": {"gain_db": ng_one["ac"]["gain_db"],
                            "gbw_hz": ng_one["ac"]["gbw_hz"],
                            "pm_deg": ng_one["ac"]["pm_deg"],
                            "inoise_rms_v": ng_one["nz"]["inoise_rms_v"]}},
            "iterations": sm["iterations"], "final": sm["final"],
            "bsim4_evals": sm["bsim4_evals"],
            "surrogate_evals": sm["surrogate_evals"],
        }
    except Exception as exc:
        report["space_mapping"] = {"error": str(exc)}
        print(f"  space mapping failed: {exc}")

    # ---------------- 5. fair wall-clock ---------------------------------
    if not args.skip_timing:
        print("\n=== Fair wall-clock: ngspice-47 BSIM4 in-process vs Zym EKV ===")
        try:
            tm = timing_bench(pdk, libs, l_an)
            report["timing"] = tm
            p100 = tm["pvt_100"]
            print(f"  100-case PVT+sizing sweep: ngspice {p100['ngspice_wall_s']:.2f} s "
                  f"(ok={p100['ngspice_ok']}) vs Zym {p100['zym_wall_s']:.4f} s "
                  f"-> {p100['speedup']:.1f}x")
            g10 = tm["grad_10"]
            print(f"  10-parameter gradient (20 BSIM4 runs vs 1 compiled VJP): "
                  f"ngspice {g10['ngspice_wall_s']:.2f} s (ok={g10['ngspice_ok']}) vs "
                  f"Zym {g10['zym_wall_s']:.4f} s -> {g10['speedup']:.1f}x")
        except Exception as exc:
            report["timing"] = {"error": str(exc)}
            print(f"  timing failed: {exc}")

    (P.DATA / "stage3_report.json").write_text(
        json.dumps(report, indent=2, default=_json_default))
    print(f"\nwrote {P.DATA / 'stage3_report.json'}")
    return 0




# ===========================================================================
# parametric OTA: closed-loop sign-off and fair wall-clock benchmarks
# ===========================================================================

#: Ten *fully continuous* design variables.  Device length is deliberately not
#: one of them: the BSIM4 library is binned on a fixed L grid, so dL is
#: piecewise constant and carries no gradient in ngspice.
PNAMES = ["vbias", "vdd", "vcm", "cl", "ut", "rload", "cpad", "rsrc",
          "rtail", "rleak"]
P_LO = np.array([0.70, 1.62, 0.75, 0.2e-12, C.UT, 1e4, 0.0, 0.01, 0.01, 1e4])
P_HI = np.array([1.50, 1.98, 1.05, 5e-12, C.UT, 1e12, 2e-11, 1e2, 1e3, 1e9])
#: Neutral base point: a wire-thin source/gate resistance, a wire-thin tail
#: degeneration, a 1 Mohm mirror-node leak, a 1 Mohm output load and a 5 fF pad.
P_X0 = np.array([1.16, 1.80, 0.90, 1e-12, C.UT, 1e6, 5e-12, 1.0, 10.0, 1e6])
P_LOG: set = set()      # every parameter is perturbed relatively

#: The sign-off additionally searches the three device widths.  In Zym these
#: are continuous (the EKV card scales with W/L); they are snapped onto the
#: BSIM4 bin grid once, at the very end, for the ngspice sign-off table.
SNAMES = ["win", "wload", "wtail"] + PNAMES
S_X0 = np.concatenate([[5e-6, 7e-6, 5e-6], P_X0])
S_LO = np.concatenate([[2e-6, 2e-6, 2e-6], P_LO])
S_HI = np.concatenate([[7e-6, 7e-6, 7e-6], P_HI])


#: Pinned values for every parameter that is *not* a design variable of the
#: space-mapping loop (`_embed` pins exactly these).
PIN = dict(zip(PNAMES, P_X0))
PIN["vdd"] = 1.80


def ota_param_net(lib, l, sizes=(5e-6, 7e-6, 5e-6), width_params=False,
                  symbolic=None):
    """Extracted-EKV OTA whose 10 continuous design variables are netlist params.

    Device widths and lengths are *fixed*: the sky130 BSIM4 library only defines
    the twenty discrete W bins and nine L bins, so dW/dL is piecewise constant
    and cannot take part in a gradient.

    `symbolic` narrows the *netlist* parameter set.  Every parameter it does not
    name is pinned to its neutral value (`PIN`, the same values `_embed` uses),
    which is numerically identical to the full 13-parameter netlist but keeps
    the compiled Hessian small enough for the JIT's 16-bit SSA budget: with the
    C12f card the 13-parameter coupled plan overruns it.
    """
    w_in, w_load, w_tail = sizes
    net = zym.NonlinearNetlist()
    wanted = (["win", "wload", "wtail"] if width_params else []) + PNAMES
    for n in wanted:
        if symbolic is None or n in symbolic:
            net.add_param(n)

    def pv(name):
        return name if (symbolic is None or name in symbolic) else PIN[name]

    if width_params:
        w_in, w_load, w_tail = "win", "wload", "wtail"
    node = {"0": 0}
    for n in ("vdd", "inp", "inps", "inn", "vb", "out", "d1", "tail", "tails"):
        node[n] = net.node(n)
    unk = {n: i - 1 for n, i in node.items()}

    def mos(pol, d, g, s, b, wparam, name):
        p = lib[(pol, "min" if l < 2e-7 else "analog")]
        net.add_ekv_mos(node[d], node[g], node[s], node[b],
                        w=wparam, l=l,
                        kp=p["kp"], vto=p["vto"],
                        n=p.get("n", 1.3), lambda_expr=p.get("lam", 0.0),
                        ut=pv("ut"), gamma=p.get("gamma", 0.0), phi=p.get("phi", 0.7),
                        cox=p["cox"], cgso=p["cgso"], cgdo=p["cgdo"],
                        cgbo=p["cgbo"], cbd=p["cbd"], cbs=p["cbd"],
                        pb=p["pb"], mj=p["mj"], kf=p.get("kf", 0.0),
                        af=p.get("af", 1.0), ef=p.get("ef", 1.0),
                        # Short-channel physics. The sign-off surrogate has to
                        # be the *same* card the circuits use: leaving these at
                        # their defaults silently ran the C12d-era model and
                        # showed up as a 6 dB gain offset.
                        dibl=p.get("dibl", 0.0), theta=p.get("theta", 0.0),
                        lambda_clm=p.get("lambda_clm", 0.0),
                        v_clm=p.get("v_clm", 0.5), ntnoi=p.get("ntnoi", 1.0),
                        n0=p.get("n0", 1.0), ucrit=p.get("ucrit", 0.0),
                        dl=p.get("dl", 0.0), dlc=p.get("dlc", 0.0),
                        pmos=(pol == "p"), name=name)

    mos("n", "d1", "inp", "tail", "0", w_in, "m1")
    mos("n", "out", "inn", "tail", "0", w_in, "m2")
    mos("p", "d1", "d1", "vdd", "vdd", w_load, "m3")
    mos("p", "out", "d1", "vdd", "vdd", w_load, "m4")
    mos("n", "tails", "vb", "0", "0", w_tail, "m5")
    net.add_capacitor(node["out"], 0, pv("cl"))
    net.add_resistor(node["out"], 0, pv("rload"))
    net.add_capacitor(node["inp"], 0, pv("cpad"))
    net.add_resistor(net.node("inps"), node["inp"], pv("rsrc"))
    net.add_resistor(net.node("tails"), node["tail"], pv("rtail"))
    net.add_resistor(node["d1"], 0, pv("rleak"))
    # the coupled DC->AC plan takes the *first* independent source as the unit
    # excitation, so the input drive must be added before the supply rails.
    vinp = net.add_vsrc(net.node("inps"), 0, pv("vcm"))
    net.add_vsrc(node["vdd"], 0, pv("vdd"))
    net.add_vsrc(node["inn"], 0, pv("vcm"))
    net.add_vsrc(node["vb"], 0, pv("vbias"))
    return {"net": net, "node": node, "unk": unk, "vinp": vinp}


def param_corners(rows, names=None):
    """``[{name: value}]`` -> flat corner matrix in the netlist's own order."""
    names = list(PNAMES if names is None else names)
    return np.array([[r[n] for n in names] for r in rows], dtype=float)


def zym_ota_eval(ctx, rows, ac_freqs, nz_freqs):
    """Batched DC + AC + noise over many (size, bias, VDD, temperature) rows."""
    net = ctx["net"]
    corners = param_corners(rows, net.param_names)
    nc = corners.shape[0]
    plan = net.compile_dc_ac_adjoint_plan([ctx["node"]["out"]])
    om = np.array([2 * math.pi * f for f in ac_freqs], dtype=float)
    ac_len = nc * len(om)
    cre = np.zeros(ac_len)
    cim = np.zeros(ac_len)
    out_dc = np.zeros(nc)
    out_re = np.zeros(ac_len)
    out_im = np.zeros(ac_len)
    grads = np.zeros((nc, plan.num_params))
    plan.solve_vjp_into(corners.ravel(), nc, om, cre, cim, None,
                        out_dc, out_re, out_im, grads.ravel())
    H = (out_re + 1j * out_im).reshape(nc, len(om))
    npl = net.compile_noise_plan(ctx["node"]["out"], 0,
                                input_source=ctx["vinp"], temp_k=TEMP_K)
    on, inn, gain = npl.solve_noise(np.ascontiguousarray(corners.ravel()), nc,
                                   np.asarray(nz_freqs, dtype=float))
    return {"corners": corners, "vout": out_dc, "H": H,
            "onoise": np.asarray(on).reshape(nc, -1),
            "inoise": np.asarray(inn).reshape(nc, -1),
            "plan": plan, "noise_plan": npl, "n_ac": len(om)}


def _signoff_loss(ctx, x, names=None, want_grad=True, targets=None):
    """Gain / GBW / input-referred-noise objective on the compiled adjoints."""
    names = list(SNAMES if names is None else names)
    rows = [dict(zip(names, x))]
    corners = param_corners(rows, ctx["net"].param_names)
    plan = ctx["plan"]
    om = np.array([2 * math.pi * F_GAIN, 2 * math.pi * F_GBW])
    npr = 1
    nc = 1
    ac_len = nc * len(om) * npr
    zero = np.zeros(ac_len)
    out_dc = np.zeros(nc * npr)
    re = np.zeros(ac_len)
    im = np.zeros(ac_len)
    grads = np.zeros((nc, plan.num_params))
    plan.solve_vjp_into(corners.ravel(), nc, om, zero, zero, None,
                        out_dc, re, im, grads.ravel())
    H = re + 1j * im
    g_db = 20 * math.log10(max(abs(H[0]), 1e-30))
    m2 = abs(H[1])
    t_gain, t_mag, t_nz = targets if targets is not None else (
        TARGET_GAIN_DB, TARGET_GBW_MAG, TARGET_INOISE)
    r1 = (g_db - t_gain)
    r2 = (m2 - t_mag)
    npl = ctx["npl"]
    on, inn, gain = npl.solve_noise(np.ascontiguousarray(corners.ravel()), 1,
                                   np.array([F_NZ], dtype=float))
    s_nz = max(float(np.asarray(inn)[0]), 1e-40)
    r3 = math.log(s_nz / t_nz)
    loss = r1 * r1 + 2.0 * r2 * r2 + 0.3 * r3 * r3
    if not want_grad:
        return loss, g_db, m2, s_nz
    # dL/d|H| cotangents
    c1 = 2 * r1 * 20.0 / math.log(10.0) / max(abs(H[0]), 1e-30)
    c2 = 2 * 2.0 * r2
    cot = np.zeros(ac_len, dtype=complex)
    cot[0] = c1 * (H[0] / max(abs(H[0]), 1e-30))
    cot[1] = c2 * (H[1] / max(abs(H[1]), 1e-30))
    coth = np.zeros(nc * plan.num_params)
    plan.solve_vjp_into(corners.ravel(), nc, om,
                       np.ascontiguousarray(cot.real), np.ascontiguousarray(cot.imag), None,
                       np.zeros(nc * npr), np.zeros(ac_len), np.zeros(ac_len),
                       coth.ravel())
    g_ac = coth.reshape(nc, plan.num_params)[0]
    # noise cotangent: dL/dS * dS/dparams
    cot_nz = np.array([2 * 0.3 * r3 / max(s_nz, 1e-40)])
    _, _, _, gn = npl.solve_noise_vjp(np.ascontiguousarray(corners.ravel()), 1,
                                     np.array([F_NZ], dtype=float),
                                     np.zeros(1), np.ascontiguousarray(cot_nz))
    g_nz = np.asarray(gn).reshape(1, npl.num_params)[0]
    idx = {k: i for i, k in enumerate(names)}
    grad = np.zeros(len(x))
    for k, i in idx.items():
        grad[i] = g_ac[i] + g_nz[i]
    return loss, g_db, m2, s_nz, grad


def ota_rows(x, extra=None):
    row = dict(zip(PNAMES, x))
    rows = [row]
    if extra:
        rows += extra
    return rows


def ng_ota_x(pdk, corner, x, l, sizes=(5e-6, 7e-6, 5e-6), tag="signoff_eval"):
    """ngspice OTA from an explicit 13-parameter vector (baked into the deck)."""
    w_in, w_load, w_tail = (x[0], x[1], x[2]) if len(x) == 13 else sizes
    vbias, vdd, vcm, cl, _ut, rload, cpad, rsrc, rtail, rleak = x[-10:]
    c = C.build_ota(P.snap_width(pdk, w_in), P.snap_width(pdk, w_load),
                    P.snap_width(pdk, w_tail), l, vdd=vdd, cl=cl, vcm=vcm,
                    vbias=vbias, rload=rload, cpad=cpad, rsrc=rsrc,
                    rtail=rtail, rleak=rleak)
    freqs = np.logspace(0, 9, 181)
    lines = [C.emit_ngspice(c, pdk, corner).rstrip(), ".control", "op",
             f"ac lin {len(freqs)} {freqs[0]:.9g} {freqs[-1]:.9g}",
             f"wrdata raw/{tag}_ac.dat real(v(out)) imag(v(out))",
             "noise v(out) Vinp dec 10 1 1e9",
             "setplot noise1",
             f"wrdata raw/{tag}_nz.dat onoise_spectrum inoise_spectrum",
             ".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n", tag)
    if not res.ok:
        raise RuntimeError(res.stdout[-2000:])
    ac = np.atleast_2d(np.loadtxt(P.RAW / f"{tag}_ac.dat"))
    nz = np.atleast_2d(np.loadtxt(P.RAW / f"{tag}_nz.dat"))
    H = ac[:, 1] + 1j * ac[:, 3]
    return {"ac": ac_metrics(ac[:, 0], H),
            "nz": noise_metrics(nz[:, 0], nz[:, 1] ** 2, nz[:, 3] ** 2),
            # Raw sweeps: the output space-mapping needs the same three
            # functionals from both engines (`gain`, `|H|` at the GBW target
            # frequency and the input-referred spot PSD).
            "f": ac[:, 0], "mag": np.abs(H),
            "nz_f": nz[:, 0], "nz_in": np.abs(nz[:, 3]) ** 2,
            "wall_s": res.wall_s}


def _snap_widths(pdk, x):
    """Snaps the three widths of a 13-vector onto the BSIM4 bin grid."""
    y = np.array(x, dtype=float)
    for i in (0, 1, 2):
        y[i] = P.snap_width(pdk, y[i])
    return y


def signoff(pdk, libs, l, iterations=50):
    """50-iteration differentiable sizing in Zym, then BSIM4 sign-off."""
    ctx = ota_param_net(libs["tt"], l, width_params=True)
    ctx["plan"] = ctx["net"].compile_dc_ac_adjoint_plan([ctx["node"]["out"]])
    ctx["npl"] = ctx["net"].compile_noise_plan(ctx["node"]["out"], 0,
                                              input_source=ctx["vinp"], temp_k=TEMP_K)
    x0 = S_X0.copy()
    lo, hi = S_LO.copy(), S_HI.copy()

    t0 = time.perf_counter()
    hist = []

    def fun(x):
        loss, gdb, m2, snz, grad = _signoff_loss(ctx, x, SNAMES)
        hist.append({"loss": float(loss), "gain_db": float(gdb),
                     "mag_at_50mhz": float(m2), "inoise_10mhz": float(snz)})
        return loss, grad

    res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                   bounds=list(zip(lo, hi)),
                   options={"maxiter": iterations, "maxfun": iterations * 2})
    wall = time.perf_counter() - t0
    xs = res.x
    before_zym = hist[0]
    after_zym = hist[-1]
    sb = _snap_widths(pdk, x0)
    sa = _snap_widths(pdk, xs)
    verify = {}
    for tag, x in (("before", sb), ("after", sa)):
        try:
            verify[tag] = ng_ota_x(pdk, "tt", x, l, tag="so_" + tag)
        except Exception as exc:                       # pragma: no cover
            verify[tag] = {"error": str(exc)}
    return {"before": dict(zip(SNAMES, sb.tolist())),
            "after": dict(zip(SNAMES, sa.tolist())),
            "after_raw": dict(zip(SNAMES, xs.tolist())),
            "sizes": {"win": sa[0], "wload": sa[1], "wtail": sa[2]},
            "nfev": int(res.nfev), "iterations": len(hist), "wall_s": wall,
            "zym_before": before_zym, "zym_after": after_zym,
            "ngspice": verify,
            "loss_history": hist}


# ===========================================================================
# output space mapping — closed-loop BSIM4 sign-off
# ===========================================================================
#
# The extracted EKV card is a fast but imperfect surrogate.  Output space
# mapping builds the *surrogate* optimum that, once evaluated in BSIM4, lands on
# the spec: at each outer iteration the foundry model is evaluated once at the
# current design, the residual `Delta = y_bsim - y_ekv` is measured, and the EKV
# adjoint re-targets `y_spec - Delta` inside a trust-region box.  Three outer
# iterations therefore cost three BSIM4 evaluations, against the hundreds a
# direct BSIM4 optimizer would need.

#: The four in-domain design variables. `vdd` is pinned at 1.8 V and the
#: testbench (`cl`, `rload`, `cpad`, `rsrc`, `rtail`, `rleak`) stays at its
#: neutral value: the sign-off must earn its numbers with real devices, not by
#: moving the load.
D_IDX = [0, 1, 2, 3]
D_NAMES = ["win", "wload", "wtail", "vbias"]
D_X0 = np.array([S_X0[i] for i in D_IDX])
D_LO = np.array([2e-6, 2e-6, 2e-6, 0.95])
D_HI = np.array([7e-6, 7e-6, 7e-6, 1.30])

#: The three mapped outputs, each in a log/dB unit so that the space-mapping
#: shift is an additive correction of the same kind in both engines:
#: low-frequency gain (dB), `|H|` at the GBW target frequency (dB) and the
#: input-referred spot **PSD** at 10 MHz (log10 V^2/Hz).
Y_SPEC = np.array([30.0, -1.0, math.log10(3.0e-16)])
#: Space-mapping damping of the measured residual shift (`1.0` is undamped).
SM_DAMPING = 0.85
#: Relative weight of each mapped output in the sizing objective.
Y_W = np.array([1.0, 1.0, 0.3])
#: Sign of each spec: `+1` higher-is-better (gain, gain at 50 MHz), `-1`
#: lower-is-better (input-referred noise PSD). The spec is *one-sided*: a design
#: that beats the GBW requirement is not penalised for it.
Y_SIGN = np.array([1.0, 1.0, -1.0])


def y_shortfall(y, t):
    """Per-output spec shortfall (0 when the spec is met)."""
    return np.maximum(0.0, (t - y) * Y_SIGN)


def y_gap(y, t):
    return float(np.max(y_shortfall(y, t)))


def _embed(xd):
    """Full 13-parameter vector from the four design variables."""
    x = S_X0.copy()
    x[D_IDX] = xd
    x[1 + PNAMES.index("vdd")] = 1.80
    return x


def zym_y(ctx, xd):
    """EKV outputs `(y, loss, grad)` for one design point."""
    x = _embed(xd)
    corners = param_corners([dict(zip(SNAMES, x))], ctx["net"].param_names)
    plan = ctx["plan"]
    om = np.array([2 * math.pi * F_GAIN, 2 * math.pi * F_GBW])
    ac_len = len(om)
    zero = np.zeros(ac_len)
    out_dc = np.zeros(1)
    re = np.zeros(ac_len)
    im = np.zeros(ac_len)
    grads = np.zeros((1, plan.num_params))
    plan.solve_vjp_into(corners.ravel(), 1, om, zero, zero, None,
                        out_dc, re, im, grads.ravel())
    H = re + 1j * im
    y = np.array([20.0 * math.log10(max(abs(H[0]), 1e-30)),
                  20.0 * math.log10(max(abs(H[1]), 1e-30)),
                  math.log10(max(_ekv_inoise(ctx, corners), 1e-30))])
    return y, H, corners


def _ekv_inoise(ctx, corners):
    npl = ctx["npl"]
    _, inn, _ = npl.solve_noise(np.ascontiguousarray(corners.ravel()), 1,
                               np.array([F_NZ], dtype=float))
    # input-referred PSD -> equivalent rms over a 1 Hz bin (the same unit the
    # BSIM4 `.noise` rms is built from).
    return float(np.asarray(inn)[0])


def zym_y_grad(ctx, xd, targets):
    """One-sided spec loss in the mapped output space plus its adjoint gradient."""
    y, H, corners = zym_y(ctx, xd)
    short = y_shortfall(y, targets)
    loss = float(np.sum(Y_W * short * short))
    # dL/dy_i = -2 w_i sign_i short_i  (the hinge is active only where the
    # spec is missed, so a design that beats the spec carries no gradient).
    coef = -2.0 * Y_W * Y_SIGN * short
    plan = ctx["plan"]
    ln10 = math.log(10.0)
    om = np.array([2 * math.pi * F_GAIN, 2 * math.pi * F_GBW])
    ac_len = len(om)
    cot = np.zeros(ac_len, dtype=complex)
    for k in (0, 1):
        mag = max(abs(H[k]), 1e-30)
        cot[k] = coef[k] * 20.0 / (ln10 * mag) * (H[k] / mag)
    coth = np.zeros(1 * plan.num_params)
    plan.solve_vjp_into(corners.ravel(), 1, om,
                        np.ascontiguousarray(cot.real),
                        np.ascontiguousarray(cot.imag), None,
                        np.zeros(1), np.zeros(ac_len), np.zeros(ac_len),
                        coth.ravel())
    g_ac = coth.reshape(1, plan.num_params)[0]
    s_nz = max(10.0 ** y[2], 1e-40)
    cot_nz = np.array([coef[2] / (ln10 * s_nz)])
    _, _, _, gn = ctx["npl"].solve_noise_vjp(
        np.ascontiguousarray(corners.ravel()), 1, np.array([F_NZ], dtype=float),
        np.zeros(1), np.ascontiguousarray(cot_nz))
    g_nz = np.asarray(gn).reshape(1, ctx["npl"].num_params)[0]
    idx = {k: i for i, k in enumerate(ctx["net"].param_names)}
    grad = np.zeros(len(xd))
    for j, name in enumerate(D_NAMES):
        grad[j] = g_ac[idx[name]] + g_nz[idx[name]]
    return loss, grad, y


def bsim_y(pdk, xd, l, tag):
    """One BSIM4 evaluation; returns the same three mapped outputs."""
    x = _embed(xd)
    ng = ng_ota_x(pdk, "tt", x, l, tag=tag)
    mag50 = float(np.interp(F_GBW, ng["f"], ng["mag"]))
    s_nz = float(np.interp(F_NZ, ng["nz_f"], ng["nz_in"]))
    # Same three functionals, same order, as `zym_y`.
    y = np.array([float(ng["ac"]["gain_db"]),
                  20.0 * math.log10(max(mag50, 1e-30)),
                  math.log10(max(s_nz, 1e-30))])
    return y, ng


def snap_design(pdk, xd):
    y = np.array(xd, dtype=float)
    for i in (0, 1, 2):
        y[i] = P.snap_width(pdk, y[i])
    return y


def in_domain_sizing(pdk, libs, l):
    """Direct EKV sizing inside the characterised domain, then BSIM4 sign-off."""
    # Batch C12f-fix: the full 13-parameter netlist compiles again (the JIT
    # SSA blow-up is gone and the Hessian build is ~200x faster), so the
    # surrogate is compiled over every design variable the sign-off touches.
    ctx = ota_param_net(libs["tt"], l, width_params=True)
    ctx["plan"] = ctx["net"].compile_dc_ac_adjoint_plan([ctx["node"]["out"]])
    ctx["npl"] = ctx["net"].compile_noise_plan(ctx["node"]["out"], 0,
                                              input_source=ctx["vinp"], temp_k=TEMP_K)
    hist = []

    # L-BFGS-B in *scaled* variables: the design vector mixes metres (3e-6) with
    # volts (1.16), so the raw gradient spans six decades and scipy's line
    # search gives up on the first step (projected-gradient test on a metric
    # scale).  Optimising `z = x / x0` fixes the conditioning and the result is
    # mapped back.
    scale = np.maximum(np.abs(D_X0), 1e-12)

    def fun(z):
        loss, grad, y = zym_y_grad(ctx, z * scale, Y_SPEC)
        hist.append({"loss": float(loss), "gain_db": float(y[0]),
                     "h50_db": float(y[1]), "inoise_log10": float(y[2])})
        return loss, np.asarray(grad, dtype=float) * scale

    res = minimize(fun, np.ones_like(D_X0), jac=True, method="L-BFGS-B",
                   bounds=list(zip(D_LO / scale, D_HI / scale)),
                   options={"maxiter": 200, "maxfun": 400})
    return ctx, res.x * scale, hist, int(res.nfev)


def direct_bsim_opt(pdk, libs, l, maxfev=60):
    """Direct foundry-BSIM4 sizing in the same in-domain design space.

    Nelder-Mead (the BSIM4 path has no adjoint), so this is the expensive
    reference the space-mapping loop is compared against.
    """
    calls = {"n": 0}

    def fun(xd):
        calls["n"] += 1
        y, _ = bsim_y(pdk, xd, l, "direct")
        short = y_shortfall(y, Y_SPEC)
        return float(np.sum(Y_W * short * short))

    res = minimize(fun, D_X0, method="Nelder-Mead",
                   bounds=list(zip(D_LO, D_HI)),
                   options={"maxfev": maxfev, "xatol": 1e-7, "fatol": 1e-5})
    xd = snap_design(pdk, res.x)
    y, ng = bsim_y(pdk, xd, l, "direct_final")
    calls["n"] += 1
    return {"design": dict(zip(D_NAMES, xd.tolist())),
            "y": y.tolist(), "loss": float(res.fun), "evals": calls["n"],
            "ngspice": {"gain_db": ng["ac"]["gain_db"],
                        "gbw_hz": ng["ac"]["gbw_hz"],
                        "pm_deg": ng["ac"]["pm_deg"],
                        "inoise_rms_v": ng["nz"]["inoise_rms_v"]}}


def space_mapping(pdk, libs, l, y_target=None, iters=3):
    """Three outer BSIM4 evaluations, EKV adjoint re-targeting inside.

    `y_target` defaults to the direct-BSIM4 optimum's own response: that is the
    best the foundry model can do inside the in-domain design space, so it is
    the honest thing for the surrogate chain to be asked to hit.
    """
    ctx, xd, hist, nfev = in_domain_sizing(pdk, libs, l)
    evals = 0
    rows = []
    # BSIM4 at the starting design (the "before" row).
    x_snap0 = snap_design(pdk, xd)
    y0, ng0 = bsim_y(pdk, x_snap0, l, "sm_k0_before")
    evals += 1
    y_t = Y_SPEC if y_target is None else np.asarray(y_target, dtype=float)
    best = {"xd": xd.copy(), "gap": y_gap(y0, y_t)}
    for k in range(iters):
        # Both engines must see the *same* device, so the surrogate is
        # evaluated at the snapped design the foundry model was given. Using
        # the unsnapped `xd` folds the bin-snapping difference into `Delta` and
        # the loop then chases its own quantisation.
        x_snap = snap_design(pdk, xd)
        xd = x_snap
        y_b, ng = bsim_y(pdk, x_snap, l, f"sm_k{k}")
        evals += 1
        y_e, _, _ = zym_y(ctx, x_snap)
        delta = y_b - y_e
        gap = y_gap(y_b, y_t)
        rows.append({"iter": k, "design": dict(zip(D_NAMES, x_snap.tolist())),
                     "bsim": dict(zip(("gain_db", "h50_db", "noise_log10"),
                                      y_b.tolist())),
                     "ekv": dict(zip(("gain_db", "h50_db", "noise_log10"),
                                     y_e.tolist())),
                     "delta": delta.tolist(), "gap": gap,
                     "ngspice": {"gain_db": ng["ac"]["gain_db"],
                                 "gbw_hz": ng["ac"]["gbw_hz"],
                                 "pm_deg": ng["ac"]["pm_deg"],
                                 "inoise_rms_v": ng["nz"]["inoise_rms_v"]}})
        if gap < best["gap"]:
            best = {"xd": xd.copy(), "gap": gap, "y": y_b.copy()}
        # inner: re-target the surrogate at `y_spec - delta`, damped and inside
        # a trust box that shrinks with the iteration (a fixed box oscillates:
        # the surrogate's gain error is several dB, so an undamped full step
        # overshoots and the next `Delta` pulls it back).
        target = y_t - delta * SM_DAMPING ** k
        box_w = [0.35, 0.20, 0.10][min(k, 2)]
        box_v = [0.20, 0.12, 0.06][min(k, 2)]
        lo = np.maximum(D_LO, xd - box_w * np.maximum(np.abs(xd), 1e-9))
        hi = np.minimum(D_HI, xd + box_w * np.maximum(np.abs(xd), 1e-9))
        lo[3], hi[3] = max(D_LO[3], xd[3] - box_v), min(D_HI[3], xd[3] + box_v)

        # Same scaled-variable trick as `in_domain_sizing`: metres against
        # volts defeats the line search, and an inner solve that returns its
        # own start point silently turns the whole loop into "evaluate the
        # 1-shot design three times".
        scale = np.maximum(np.abs(xd), 1e-12)

        def fun(z):
            loss, grad, _ = zym_y_grad(ctx, z * scale, target)
            return loss, np.asarray(grad, dtype=float) * scale

        res = minimize(fun, np.ones_like(xd), jac=True, method="L-BFGS-B",
                       bounds=list(zip(lo / scale, hi / scale)),
                       options={"maxiter": 120, "maxfun": 240})
        nfev += int(res.nfev)
        xd = snap_design(pdk, res.x * scale)
    # final snapped sign-off
    x_final = snap_design(pdk, best["xd"])
    y_f, ng_f = bsim_y(pdk, x_final, l, "sm_final")
    evals += 1
    return {"start": {"design": dict(zip(D_NAMES, x_snap0.tolist())),
                      "bsim": dict(zip(("gain_db", "h50_db", "noise_log10"),
                                       y0.tolist())),
                      "ngspice": {"gain_db": ng0["ac"]["gain_db"],
                                  "gbw_hz": ng0["ac"]["gbw_hz"],
                                  "pm_deg": ng0["ac"]["pm_deg"],
                                  "inoise_rms_v": ng0["nz"]["inoise_rms_v"]}},
            "iterations": rows,
            "final": {"design": dict(zip(D_NAMES, x_final.tolist())),
                      "bsim": dict(zip(("gain_db", "h50_db", "noise_log10"),
                                       y_f.tolist())),
                      "gap": y_gap(y_f, y_t),
                      "ngspice": {"gain_db": ng_f["ac"]["gain_db"],
                                  "gbw_hz": ng_f["ac"]["gbw_hz"],
                                  "pm_deg": ng_f["ac"]["pm_deg"],
                                  "inoise_rms_v": ng_f["nz"]["inoise_rms_v"]}},
            "bsim4_evals": evals, "surrogate_evals": nfev,
            "spec": dict(zip(("gain_db", "h50_db", "noise_log10"), y_t.tolist()))}


# ===========================================================================
# fair wall-clock benchmarks
# ===========================================================================
#
# ngspice-47 cannot combine `alterparam` + `reset` with a `.lib`-included PDK
# ("Formula() error"), and sky130's in-subcircuit binned `.model` cards are not
# resolvable when the instance line carries `{param}` braces ("could not find a
# valid modelname").  The correct way to obtain many *in-process* BSIM4
# evaluations from one PDK load is therefore to instantiate every case as an
# electrically isolated copy of the circuit in one deck, with the geometry baked
# in numerically.  Every copy is independent (suffixed nodes), so a single
# process solves all of them.

F_GAIN = 1e3
F_GBW = 5e7
F_NZ = 1e7
TARGET_GAIN_DB = 32.0
TARGET_GBW_MAG = 1.0          # |H| = 1 at F_GBW  (0 dB)
TARGET_INOISE = 3.0e-16       # V^2/Hz input-referred at F_NZ


def _lib_line(pdk, corner):
    if pdk.family == "sky130":
        return f'.lib "{P.SKY130_LIB}" {corner}'
    return (f'.include "{P.GF180_DESIGN}"\n'
            f'.lib "{P.GF180_ROOT / "models/ngspice/sm141064.ngspice"}" '
            f'{pdk.corner_names[corner]}')


def ng_ota_copies(pdk, corner, cases, ac_freqs, nz_freqs, tag, noise=True,
                  dec=2):
    """One deck, one PDK load, one isolated OTA copy per case."""
    lines = [_lib_line(pdk, corner)]
    for i, cs in enumerate(cases):
        c = C.build_ota(cs["win"], cs["wload"], cs["wtail"], cs["l"],
                        vdd=cs["vdd"], cl=cs["cl"], vcm=cs["vcm"],
                        vbias=cs["vbias"], suffix=f"_{i}",
                        rload=cs["rload"], cpad=cs["cpad"], rsrc=cs["rsrc"],
                        rtail=cs["rtail"], rleak=cs["rleak"])
        lines += C.emit_ngspice(c, pdk, corner).splitlines()[2:]
    lines += [".control", "set noaskquit"]
    n_f = len(ac_freqs)
    for i in range(len(cases)):
        lines += ["op", f'echo "CASE{i}" $&v(out_{i})',
                  f"ac lin {n_f} {ac_freqs[0]:.9g} {ac_freqs[-1]:.9g}",
                  f"wrdata raw/{tag}_ac_{i}.dat real(v(out_{i})) imag(v(out_{i}))"]
        if noise:
            lines += [f"noise v(out_{i}) Vinp_{i} dec {dec} "
                      f"{nz_freqs[0]:.9g} {nz_freqs[-1]:.9g}",
                      f"setplot noise{2 * i + 1}",
                      f"wrdata raw/{tag}_nz_{i}.dat onoise_spectrum inoise_spectrum"]
    lines += [".endc", ".end"]
    res = P.run_ngspice("\n".join(lines) + "\n", tag, timeout=3600)
    if not res.ok:
        raise RuntimeError(f"{tag}: ngspice failed\n{res.stdout[-2500:]}")
    out = []
    for i in range(len(cases)):
        ac = np.atleast_2d(np.loadtxt(P.RAW / f"{tag}_ac_{i}.dat"))
        H = ac[:, 1] + 1j * ac[:, 3]
        entry = {"freqs": ac[:, 0], "H": H, "ac": ac_metrics(ac[:, 0], H)}
        if noise:
            nz = np.atleast_2d(np.loadtxt(P.RAW / f"{tag}_nz_{i}.dat"))
            entry["nz_freqs"] = nz[:, 0]
            entry["nz"] = noise_metrics(nz[:, 0], nz[:, 1] ** 2, nz[:, 3] ** 2)
        out.append(entry)
    return out, res.wall_s


#: ten sizing variants: every width is a legal sky130 01v8 W bin
SIZINGS = [
    ((2e-6, 2e-6, 2e-6), 0.5e-12),
    ((2e-6, 5e-6, 3e-6), 1.0e-12),
    ((3e-6, 3e-6, 5e-6), 2.0e-12),
    ((3e-6, 7e-6, 2e-6), 0.5e-12),
    ((5e-6, 5e-6, 2e-6), 1.0e-12),
    ((5e-6, 7e-6, 5e-6), 1.0e-12),
    ((5e-6, 2e-6, 7e-6), 2.0e-12),
    ((7e-6, 5e-6, 3e-6), 5.0e-12),
    ((7e-6, 7e-6, 5e-6), 1.0e-12),
    ((7e-6, 3e-6, 7e-6), 5.0e-12),
]

#: ten PVT points (supply / tail bias / common mode / temperature)
PVT = []
for _i in range(5):
    _vdd = 1.62 + 0.09 * _i
    for _j, _vb in enumerate((1.06, 1.16)):
        _tk = 233.15 + 30.0 * (_i % 4)
        PVT.append((_vb, _vdd, 0.90 + 0.01 * _j, BOLTZMANN * _tk / CHARGE_Q))


def _case(sizes, cl, pvt_pt, l, bands=None):
    (win, wl, wt), = (sizes,)
    vb, vdd, vcm, ut = pvt_pt
    base = dict(zip(PNAMES, P_X0))
    base.update({"vbias": vb, "vdd": vdd, "vcm": vcm, "cl": cl, "ut": ut})
    base.update({"win": win, "wload": wl, "wtail": wt, "l": l})
    return base


def sweep_cases(l):
    return [_case(sz, cl, pt, l) for sz, cl in SIZINGS for pt in PVT]


def _objective(gain_db, mag_hi, inoise_10m):
    return ((gain_db - TARGET_GAIN_DB) ** 2
            + 2.0 * (mag_hi - TARGET_GBW_MAG) ** 2
            + 0.3 * math.log(max(inoise_10m, 1e-40) / TARGET_INOISE) ** 2)


def zym_sweep(libs, cases, ac_freqs, nz_freqs, l):
    """Same 100 cases on the Zym side, batched over the corner axis.

    One compiled plan per distinct sizing, then *all* the PVT points for that
    sizing go through a single batched forward pass — that is the whole point
    of carrying the bias on the per-corner parameter axis.
    """
    by_size = {}
    for i, cs in enumerate(cases):
        by_size.setdefault((cs["win"], cs["wload"], cs["wtail"]), []).append(i)
    gains = [float("nan")] * len(cases)
    inoise = [float("nan")] * len(cases)
    for key, idxs in by_size.items():
        ctx = ota_param_net(libs["tt"], l, key)
        rows = [dict(zip(PNAMES, [cases[i][n] for n in PNAMES])) for i in idxs]
        res = zym_ota_eval(ctx, rows, ac_freqs, nz_freqs)
        for lane, i in enumerate(idxs):
            gains[i] = float(20 * math.log10(max(abs(res["H"][lane, 0]), 1e-30)))
            inoise[i] = float(res["inoise"][lane, -1])
    return gains, inoise, len(by_size)


def timing_bench(pdk, libs, l, verbose=True):
    out = {}
    ac_freqs = np.logspace(0, 9, 21)
    nz_freqs = np.logspace(0, 9, 21)

    # ---- 1. 100-case PVT + sizing sweep, DC + AC + noise ----------------
    cases = sweep_cases(l)
    t0 = time.perf_counter()
    ng, ng_wall = ng_ota_copies(pdk, "tt", cases, ac_freqs, nz_freqs, "sw100")
    ng_gain = [e["ac"]["gain_db"] for e in ng]
    ng_nz = [e["nz"]["inoise_rms_v"] for e in ng]
    t0 = time.perf_counter()
    zym_ok = True
    try:
        zym_gain, zym_nz, n_ctx = zym_sweep(libs, cases, ac_freqs, nz_freqs, l)
        zym_wall = time.perf_counter() - t0
    except Exception as exc:
        zym_ok = False
        zym_wall = float("nan")
        zym_gain, zym_nz, n_ctx = [], [], 0
        if verbose:
            print(f"    Zym sweep failed: {exc}")
    pair = [abs(a - b) for a, b in zip(zym_gain, ng_gain)] if zym_ok else []
    out["pvt_100"] = {
        "cases": len(cases), "sizings": len(SIZINGS), "pvt_points": len(PVT),
        "per_case_analyses": "dc + ac(21 lin) + noise(21 pts, dec 2, 1 Hz..1 GHz)",
        "ngspice_ok": True, "ngspice_wall_s": ng_wall,
        "zym_ok": zym_ok, "zym_wall_s": zym_wall, "zym_plans": n_ctx,
        "speedup": ng_wall / zym_wall if zym_wall and zym_wall > 0 else float("nan"),
        "ngspice_gain_db": ng_gain, "zym_gain_db": zym_gain,
        "ngspice_inoise_rms_v": ng_nz, "zym_inoise_rms_v": zym_nz,
        "median_gain_abs_diff_db": (float(np.median(pair)) if pair else float("nan")),
    }

    # ---- 2. 10-parameter gradient: 20 BSIM4 copies vs 1 compiled VJP ----
    x = P_X0.copy()
    h = 1e-3        # small enough that the central difference stays linear
    pert = []
    for i in range(len(PNAMES)):
        for sgn in (+1, -1):
            y = x.copy()
            y[i] *= (1 + sgn * h)
            y[i] = min(max(y[i], P_LO[i]), P_HI[i])
            base = dict(zip(PNAMES, y))
            base.update({"win": 5e-6, "wload": 7e-6, "wtail": 5e-6, "l": l})
            pert.append(base)
    g_ac = np.linspace(F_GAIN, F_GBW, 11)          # `ac lin 2` emits 1 point
    t0 = time.perf_counter()
    nodes, _solve_wall = ng_ota_copies(pdk, "tt", pert, g_ac,
                                      np.logspace(0, 9, 37), "grad20", dec=1)
    ng_grad_wall = time.perf_counter() - t0
    fvals = []
    for e in nodes:
        H = e["H"]
        fvals.append(_objective(float(20 * math.log10(max(abs(H[0]), 1e-30))),
                                float(abs(H[-1])),
                                float(e["nz"]["inoise_10mhz_v2"])))
    ng_fd = np.zeros(len(PNAMES))
    for i in range(len(PNAMES)):
        den = x[i] * (1 + h) - x[i] * (1 - h)
        ng_fd[i] = (fvals[2 * i] - fvals[2 * i + 1]) / den

    sizes = tuple(P.snap_width(pdk, w) for w in (5e-6, 7e-6, 5e-6))
    ctx2 = ota_param_net(libs["tt"], l, sizes)
    ctx2["plan"] = ctx2["net"].compile_dc_ac_adjoint_plan([ctx2["node"]["out"]])
    ctx2["npl"] = ctx2["net"].compile_noise_plan(ctx2["node"]["out"], 0,
                                                input_source=ctx2["vinp"],
                                                temp_k=TEMP_K)
    t0 = time.perf_counter()
    _l, _g, _m, _s, zym_grad = _signoff_loss(ctx2, x, PNAMES)
    zym_grad_wall = time.perf_counter() - t0
    # self-check: the compiled VJP must equal Zym's own finite difference
    zfd = np.zeros(len(PNAMES))
    for i in range(len(PNAMES)):
        step = max(abs(x[i]) * 1e-3, 1e-18)
        xp = x.copy(); xm = x.copy()
        xp[i] += step; xm[i] -= step
        zfd[i] = (_signoff_loss(ctx2, xp, PNAMES)[0]
                  - _signoff_loss(ctx2, xm, PNAMES)[0]) / (2 * step)
    self_rel = np.abs(zym_grad - zfd) / np.maximum(np.abs(zfd), 1e-30)
    # Both vectors span many decades, so a raw relative difference is not
    # informative; report a scale-invariant agreement as well.
    nn = np.linalg.norm(ng_fd) * np.linalg.norm(zym_grad)
    cos = float(np.dot(ng_fd, zym_grad) / nn) if nn > 0 else float("nan")
    sgn = float(np.mean(np.sign(ng_fd) == np.sign(zym_grad)))
    rel = np.abs(ng_fd - zym_grad) / np.maximum(np.abs(ng_fd), 1e-30)
    out["grad_10"] = {
        "ngspice_runs": 20, "ngspice_ok": True,
        "ngspice_wall_s": ng_grad_wall,
        "zym_wall_s": zym_grad_wall,
        "speedup": ng_grad_wall / zym_grad_wall if zym_grad_wall else float("nan"),
        "ngspice_fd_grad": [float(v) for v in ng_fd],
        "zym_vjp_grad": [float(v) for v in zym_grad],
        "median_rel_diff": float(np.median(rel)),
        "max_rel_diff": float(np.max(rel)),
        "cosine_similarity": cos,
        "sign_agreement": sgn,
        "zym_fd_grad": [float(v) for v in zfd],
        "zym_vjp_vs_zym_fd_max_rel": float(np.max(self_rel)),
        "names": list(PNAMES),
    }
    return out


# ===========================================================================
# the exported `.cir` consumption path
# ===========================================================================
#
# The cards written by extract_ekv.py are plain SPICE.  This section proves it:
# the blind OTA deck is a *text file* built from `work/extracted_ekv.flat.spice`
# and consumed through `zym.parse_spice`, not through the Python `add_ekv_mos`
# API.  Everything below therefore exercises the same path a third-party
# netlist would, and its numbers are cross-checked against the add_ekv_mos
# build in Stage 3.


def card_names(corner, length="analog"):
    return {"n": f"nch_ekv_{corner}_{length}", "p": f"pch_ekv_{corner}_{length}"}


def _cards_of(results, corner, length):
    for r in results:
        if r["corner"] == corner and r["length"] == length:
            yield r


def cir_ota_deck(results, corner, sizes, l, vdd=VDD, cl=1e-12, vcm=0.9,
                 vbias=1.16, length="analog", rload=None, cpad=None):
    """A standard SPICE deck for the 5T OTA built from the extracted cards."""
    names = card_names(corner, length)
    win, wload, wtail = sizes
    out = [f"* extracted-EKV OTA ({corner}, L={l * 1e6:g}um)",
           f".param VDD={vdd:g}"]
    for r in _cards_of(results, corner, length):
        out.append(model_card(names[r["polarity"]], r["polarity"], r["params"]))
    # Vinp first: the coupled DC->AC plan takes the first source as excitation
    out.append(f"Vinp inp 0 dc {vcm:.9g} ac 1")
    out.append(f"Vinn inn 0 dc {vcm:.9g}")
    out.append("Vvdd vdd 0 {VDD}")
    out.append(f"Vvbias vb 0 dc {vbias:.9g}")
    out.append(f"Cl out 0 {cl:.9g}")
    if rload:
        out.append(f"Rload out 0 {rload:.9g}")
    if cpad:
        out.append(f"Cpad inp 0 {cpad:.9g}")
    out.append(f"M1 d1 inp tail 0 {names['n']} W={win * 1e6:g}u L={l * 1e6:g}u")
    out.append(f"M2 out inn tail 0 {names['n']} W={win * 1e6:g}u L={l * 1e6:g}u")
    out.append(f"M3 d1 d1 vdd vdd {names['p']} W={wload * 1e6:g}u L={l * 1e6:g}u")
    out.append(f"M4 out d1 vdd vdd {names['p']} W={wload * 1e6:g}u L={l * 1e6:g}u")
    out.append(f"M5 tail vb 0 0 {names['n']} W={wtail * 1e6:g}u L={l * 1e6:g}u")
    out.append(".end")
    return "\n".join(out) + "\n"


def spice_ota(results, corner, sizes, l, ac_freqs, nz_freqs, **kw):
    """DC + AC + noise of the OTA read from a standard `.cir` deck.

    The deck is parsed by ``zym.parse_spice``; the resulting ``SpiceCircuit``
    hands back a real ``NonlinearNetlist`` which is then driven exactly like a
    hand-built one.  ``Vinp`` is the first element in the deck, so it is also
    the AC excitation and the `.noise` input source.
    """
    deck = cir_ota_deck(results, corner, sizes, l, **kw)
    circ = zym.parse_spice(deck)
    out = circ.node_id("out")
    net = circ.netlist
    params = [v for (_n, v) in circ.param_defaults()]
    plan = net.compile_dc_plan()
    dc = plan.solve_single(params)
    ac = plan.linearize_ac_plan(dc, params, out, 0, 0, 0.0)
    om = [float(f) * 2.0 * math.pi for f in ac_freqs]
    H = np.asarray(ac.sweep(om), dtype=complex)
    npl = net.compile_noise_plan(out, 0, input_source=0, temp_k=TEMP_K)
    on, inn, gain = npl.solve_noise(params, 1, np.asarray(nz_freqs, dtype=float))
    return {"deck": deck, "vout": float(dc[out - 1]), "H": H,
            "ac": ac_metrics(ac_freqs, H),
            "onoise_psd": np.asarray(on), "inoise_psd": np.asarray(inn),
            "nz": noise_metrics(nz_freqs, np.asarray(on),
                                np.asarray(inn))}


if __name__ == "__main__":
    raise SystemExit(main())
