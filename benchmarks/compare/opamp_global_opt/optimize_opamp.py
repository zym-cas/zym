"""3-Stage Global Optimization & Sky130 BSIM4 Space-Mapping for the 32-FET Op-Amp.

Stages:
  1. 1,024-sample Sobol global search in 16D log-space (batched AVX-512 DC,
     Noise, 32-FET Pelgrom VJP, and linearize_ac_plan) -> 24 diverse basins.
  2. Multi-basin L-BFGS-B adjoint refinement on TT (60 iters x 24 basins) ->
     Top-6 feasible basins -> full TT/FF/SS SmoothMax worst-case PVT refinement
     (40 iters), plus a single Local-Only baseline from nominal sizing.
  3. Discrete Sky130 analog-bin snapping (5 um NMOS / 7 um PMOS, L = 0.5 um)
     + 4-iteration Output Space-Mapping against raw ngspice-47 BSIM4 across
     TT/FF/SS + final TT/FF/SS BSIM4 sign-off (all 8 specs including direct
     BSIM4 Pelgrom 3*sigma_Vos) + closed-loop unity-gain BSIM4 transient step.
"""

from __future__ import annotations

import concurrent.futures
import json
import math
import multiprocessing
import os
import pathlib
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import bsim  # noqa: E402
import opamp_32t as m  # noqa: E402

WORK = HERE / "work"
CORNERS = ("tt", "ff", "ss")

#: Lower / upper bounds in DESIGN_VARS order.
LB = np.array([m.BOUNDS[k][0] for k in m.DESIGN_VARS], dtype=np.float64)
UB = np.array([m.BOUNDS[k][1] for k in m.DESIGN_VARS], dtype=np.float64)
LOG_SPAN = np.log(UB / LB)

#: Hard industrial sign-off targets: (sense, target, scale).
SPECS: dict[str, tuple[str, float, float]] = {
    "gain_db":      ("ge", 80.0,    5.0),
    "gbw_hz":       ("ge", 50.0e6,  10.0e6),
    "dm_pm_deg":    ("ge", 60.0,    10.0),
    "cmfb1_pm_deg": ("ge", 60.0,    10.0),
    "cmfb2_pm_deg": ("ge", 60.0,    10.0),
    "noise_rms_v":  ("le", 50.0e-6, 10.0e-6),
    "vos_3sigma_v": ("le", 3.0e-3,  0.5e-3),
    "worst_margin": ("ge", 0.080,   0.020),
}

#: EKV Stage-2 headroom targets so BSIM4 residual shift + bin snapping stay feasible.
EKV_STAGE2_TARGETS: dict[str, float] = {
    "gain_db":      82.0,
    "gbw_hz":       54.0e6,
    "dm_pm_deg":    63.0,
    "cmfb1_pm_deg": 63.0,
    "cmfb2_pm_deg": 63.0,
    "noise_rms_v":  45.0e-6,
    "vos_3sigma_v": 2.40e-3,
    "worst_margin": 0.092,  # applied to smooth_margin (rho=120)
}

RHO_MARGIN = 120.0
SMOOTHMAX_TAU = 20.0
PENALTY_WEIGHT = 250.0
POWER_REF_W = 1.0e-3  # 1 mW reference -> objective power term ~0.4..1.2


def u_to_pv16(u: np.ndarray) -> np.ndarray:
    u_c = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    return LB * np.exp(LOG_SPAN * u_c)


def pv16_to_u(pv16: np.ndarray) -> np.ndarray:
    ratio = np.clip(np.asarray(pv16, dtype=np.float64), LB, UB) / LB
    return np.clip(np.log(ratio) / LOG_SPAN, 0.0, 1.0)


def check_specs(metrics: dict[str, Any], specs: dict = SPECS) -> tuple[bool, float, dict[str, float]]:
    """Return ``(all_pass, max_norm_violation, {spec: norm_violation})``."""
    viols: dict[str, float] = {}
    for key, (sense, target, scale) in specs.items():
        val = float(metrics.get(key, float("nan")))
        if not math.isfinite(val):
            viols[key] = 10.0
            continue
        v = (target - val) / scale if sense == "ge" else (val - target) / scale
        viols[key] = v
    max_v = max(viols.values())
    return (max_v <= 0.0), max_v, viols


def check_corners_feasible(by_corner: dict[str, dict[str, Any]]) -> tuple[bool, float, str]:
    worst_v = -1e9
    worst_c = "tt"
    for c, met in by_corner.items():
        _, mv, _ = check_specs(met)
        if mv > worst_v:
            worst_v = mv
            worst_c = c
    return (worst_v <= 0.0), worst_v, worst_c


def _smooth_margin_from_ops(ops: list[dict], rho: float = RHO_MARGIN) -> float:
    m0 = np.array([abs(op["vds"]) - op["vdsat"] for op in ops], dtype=np.float64)
    m_min = float(np.min(m0))
    return m_min - math.log(float(np.sum(np.exp(-rho * (m0 - m_min))))) / rho


def _single_corner_loss_and_grad(
    eng: m.CornerEngine,
    u: np.ndarray,
    targets: dict[str, float],
    cache: dict[str, Any],
    shifts: dict[str, float] | None = None,
) -> tuple[float, np.ndarray, dict[str, Any]]:
    """Single-corner C1 objective + exact adjoint gradient w.r.t. normalized ``u``."""
    pv16 = u_to_pv16(u)
    z = eng.evaluate(pv16, need_grads=False, init=cache.get("sol"))
    if not z.get("converged", False) or not (z["ok_dm"] and z["ok_c1"] and z["ok_c2"]):
        return 1.0e4, np.zeros(len(m.DESIGN_VARS), dtype=np.float64), z
    cache["sol"] = z["sol"]

    sh = shifts or {}
    sm = _smooth_margin_from_ops(z["ops"], rho=RHO_MARGIN)
    vals = {
        "gain_db":      z["gain_db"] + sh.get("gain_db", 0.0),
        "gbw_hz":       z["gbw_hz"] + sh.get("gbw_hz", 0.0),
        "dm_pm_deg":    z["dm_pm_deg"] + sh.get("dm_pm_deg", 0.0),
        "cmfb1_pm_deg": z["cmfb1_pm_deg"] + sh.get("cmfb1_pm_deg", 0.0),
        "cmfb2_pm_deg": z["cmfb2_pm_deg"] + sh.get("cmfb2_pm_deg", 0.0),
        "noise_rms_v":  z["noise_rms_v"] + sh.get("noise_rms_v", 0.0),
        "vos_3sigma_v": z["vos_3sigma_v"] + sh.get("vos_3sigma_v", 0.0),
        "smooth_margin": sm + sh.get("worst_margin", 0.0),
    }

    p_val = z["p_ddq"] + sh.get("p_ddq", 0.0)
    loss = p_val / POWER_REF_W
    w_metrics: dict[str, float] = {"p_ddq": 1.0 / POWER_REF_W}

    for key, (sense, _orig_tgt, scale) in SPECS.items():
        tgt = targets[key]
        m_key = "smooth_margin" if key == "worst_margin" else key
        v = (tgt - vals[m_key]) / scale if sense == "ge" else (vals[m_key] - tgt) / scale
        if v > 0.0:
            loss += 0.5 * PENALTY_WEIGHT * (v * v)
            dv_dval = (-1.0 / scale) if sense == "ge" else (1.0 / scale)
            w_metrics[m_key] = PENALTY_WEIGHT * v * dv_dval

    _, g_pv16 = eng.eval_weighted_grad(pv16, z, w_metrics, rho_margin=RHO_MARGIN)
    g_u = g_pv16 * pv16 * LOG_SPAN
    return float(loss), g_u, z


def _pvt_loss_and_grad(
    engines: dict[str, m.CornerEngine],
    u: np.ndarray,
    targets: dict[str, float],
    caches: dict[str, dict[str, Any]],
    shifts: dict[str, dict[str, float]] | None = None,
) -> tuple[float, np.ndarray, dict[str, dict[str, Any]]]:
    """Multi-corner TT/FF/SS SmoothMax worst-case PVT objective + exact adjoint grad."""
    pv16 = u_to_pv16(u)
    zs: dict[str, dict[str, Any]] = {}
    sm_map: dict[str, float] = {}
    for c in CORNERS:
        z = engines[c].evaluate(pv16, need_grads=False, init=caches[c].get("sol"))
        if not z.get("converged", False) or not (z["ok_dm"] and z["ok_c1"] and z["ok_c2"]):
            return 1.0e4, np.zeros(len(m.DESIGN_VARS), dtype=np.float64), {}
        caches[c]["sol"] = z["sol"]
        zs[c] = z
        sm_map[c] = _smooth_margin_from_ops(z["ops"], rho=RHO_MARGIN)

    # Power term: SmoothMax across TT/FF/SS with mild tau=10 (dominated by FF power).
    p_vals = np.array([
        (zs[c]["p_ddq"] + (shifts[c].get("p_ddq", 0.0) if shifts else 0.0)) / POWER_REF_W
        for c in CORNERS
    ])
    p_max = float(np.max(p_vals))
    tau_p = 8.0
    exp_p = np.exp(tau_p * (p_vals - p_max))
    s_p = float(np.sum(exp_p))
    loss = p_max + math.log(s_p) / tau_p
    w_p = exp_p / s_p  # d(loss_p)/d(p_c_norm)

    w_corner: dict[str, dict[str, float]] = {
        c: {"p_ddq": float(w_p[idx]) / POWER_REF_W} for idx, c in enumerate(CORNERS)
    }

    for key, (sense, _orig_tgt, scale) in SPECS.items():
        tgt = targets[key]
        m_key = "smooth_margin" if key == "worst_margin" else key
        v_c = np.empty(len(CORNERS), dtype=np.float64)
        for idx, c in enumerate(CORNERS):
            sh_val = shifts[c].get(key, 0.0) if shifts else 0.0
            raw = sm_map[c] if m_key == "smooth_margin" else zs[c][key]
            val = raw + sh_val
            v_c[idx] = (tgt - val) / scale if sense == "ge" else (val - tgt) / scale
        v_max = float(np.max(v_c))
        exps = np.exp(SMOOTHMAX_TAU * (v_c - v_max))
        s_exps = float(np.sum(exps))
        v_smax = v_max + math.log(s_exps) / SMOOTHMAX_TAU
        if v_smax > 0.0:
            loss += 0.5 * PENALTY_WEIGHT * (v_smax * v_smax)
            dphi_dv = PENALTY_WEIGHT * v_smax
            sm_weights = exps / s_exps
            dv_dval = (-1.0 / scale) if sense == "ge" else (1.0 / scale)
            for idx, c in enumerate(CORNERS):
                w_corner[c][m_key] = dphi_dv * float(sm_weights[idx]) * dv_dval

    g_pv16 = np.zeros(len(m.DESIGN_VARS), dtype=np.float64)
    for c in CORNERS:
        _, gc = engines[c].eval_weighted_grad(pv16, zs[c], w_corner[c], rho_margin=RHO_MARGIN)
        g_pv16 += gc
    g_u = g_pv16 * pv16 * LOG_SPAN
    return float(loss), g_u, zs


def _run_tt_lbfgs(u0: np.ndarray, targets: dict[str, float], maxiter: int = 60,
                  eng: m.CornerEngine | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    if eng is None:
        eng = m.CornerEngine("tt")
    cache: dict[str, Any] = {}
    best = {"loss": float("inf"), "u": u0.copy(), "z": None}
    nfev = 0

    def obj(u_vec: np.ndarray):
        nonlocal nfev
        nfev += 1
        loss, g_u, z = _single_corner_loss_and_grad(eng, u_vec, targets, cache)
        if z.get("converged", False) and loss < best["loss"]:
            best["loss"] = loss
            best["u"] = np.clip(u_vec, 0.0, 1.0).copy()
            best["z"] = z
        return loss, g_u

    res = minimize(
        obj, np.clip(u0, 0.0, 1.0), method="L-BFGS-B", jac=True,
        bounds=[(0.0, 1.0)] * len(m.DESIGN_VARS),
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7},
    )
    pv_best = u_to_pv16(best["u"])
    zf = eng.evaluate(pv_best, need_grads=False, init=cache.get("sol"))
    feas, max_v, _ = check_specs(zf, {k: (s, targets[k], sc) for k, (s, _, sc) in SPECS.items()})
    hard_feas, hard_v, _ = check_specs(zf, SPECS)
    return {
        "u": best["u"].tolist(),
        "pv16": pv_best.tolist(),
        "loss": float(best["loss"]),
        "nit": int(res.nit),
        "nfev": int(nfev),
        "elapsed_s": time.perf_counter() - t0,
        "feasible_targets": feas,
        "feasible_hard": hard_feas,
        "max_v": float(max_v),
        "hard_v": float(hard_v),
        "p_ddq": float(zf["p_ddq"]) if zf.get("converged") else float("inf"),
        "metrics": _compact_metrics(zf),
    }


def _run_pvt_lbfgs(u0: np.ndarray, targets: dict[str, float], maxiter: int = 40,
                   engines: dict[str, m.CornerEngine] | None = None,
                   bounds_u: list[tuple[float, float]] | None = None,
                   shifts: dict[str, dict[str, float]] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    if engines is None:
        cards = m.load_cards()
        engines = {c: m.CornerEngine(c, cards) for c in CORNERS}
    caches: dict[str, dict[str, Any]] = {c: {} for c in CORNERS}
    best = {"loss": float("inf"), "u": u0.copy(), "zs": None}
    nfev = 0
    bnds = bounds_u or [(0.0, 1.0)] * len(m.DESIGN_VARS)

    def obj(u_vec: np.ndarray):
        nonlocal nfev
        nfev += 1
        loss, g_u, zs = _pvt_loss_and_grad(engines, u_vec, targets, caches, shifts=shifts)
        if zs and loss < best["loss"]:
            best["loss"] = loss
            best["u"] = u_vec.copy()
            best["zs"] = zs
        return loss, g_u

    res = minimize(
        obj, u0, method="L-BFGS-B", jac=True, bounds=bnds,
        options={"maxiter": maxiter, "ftol": 1e-11, "gtol": 1e-7},
    )
    pv_best = u_to_pv16(best["u"])
    zs_f = {c: engines[c].evaluate(pv_best, need_grads=False, init=caches[c].get("sol")) for c in CORNERS}
    feas_hard, hard_v, _ = check_corners_feasible(zs_f)
    return {
        "u": best["u"].tolist(),
        "pv16": pv_best.tolist(),
        "loss": float(best["loss"]),
        "nit": int(res.nit),
        "nfev": int(nfev),
        "elapsed_s": time.perf_counter() - t0,
        "feasible_hard": feas_hard,
        "hard_v": float(hard_v),
        "tt_p_ddq": float(zs_f["tt"]["p_ddq"]),
        "corners": {c: _compact_metrics(zs_f[c]) for c in CORNERS},
    }


def _compact_metrics(z: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "i_ddq", "p_ddq", "gain_db", "dc_gain", "gbw_hz", "dm_pm_deg",
        "cmfb1_pm_deg", "cmfb2_pm_deg", "cmfb1_ugbw_hz", "cmfb2_ugbw_hz",
        "noise_rms_v", "vos_3sigma_v", "worst_margin", "worst_device",
        "o1", "outp", "outn",
    )
    out = {}
    for k in keys:
        v = z.get(k)
        if isinstance(v, (int, float, np.floating)):
            out[k] = float(v)
        elif v is not None:
            out[k] = v
    return out


# Worker globals for ProcessPoolExecutor
_W_TT_ENG: m.CornerEngine | None = None
_W_PVT_ENGS: dict[str, m.CornerEngine] | None = None


def _init_tt_worker():
    global _W_TT_ENG
    _W_TT_ENG = m.CornerEngine("tt")


def _worker_tt(args):
    idx, u0, maxiter = args
    res = _run_tt_lbfgs(np.asarray(u0, dtype=np.float64), EKV_STAGE2_TARGETS, maxiter=maxiter, eng=_W_TT_ENG)
    res["basin_idx"] = idx
    return res


def _init_pvt_worker():
    global _W_PVT_ENGS
    cards = m.load_cards()
    _W_PVT_ENGS = {c: m.CornerEngine(c, cards) for c in CORNERS}


def _worker_pvt(args):
    idx, u0, maxiter = args
    res = _run_pvt_lbfgs(np.asarray(u0, dtype=np.float64), EKV_STAGE2_TARGETS, maxiter=maxiter, engines=_W_PVT_ENGS)
    res["basin_idx"] = idx
    return res


def stage1_sobol_search(n_samples: int = 1024, n_basins: int = 24) -> dict[str, Any]:
    """Sample 1,024 Sobol designs via batched AVX-512 passes -> 24 diverse basins."""
    print(f"\n=== Stage 1: Sobol Global Seeding ({n_samples} samples -> {n_basins} diverse basins) ===")
    t_stage0 = time.perf_counter()
    eng = m.CornerEngine("tt")
    sampler = qmc.Sobol(d=len(m.DESIGN_VARS), scramble=True, seed=2026)
    u_all = sampler.random_base2(m=int(math.log2(n_samples)))
    pv16_all = u_to_pv16(u_all)
    pv48_all = np.zeros((n_samples, m.N_SYMBOLIC_PARAMS), dtype=np.float64)
    pv48_all[:, :len(m.DESIGN_VARS)] = pv16_all

    # 1. Batched AVX-512 DC solve
    t0 = time.perf_counter()
    dc_res = eng.dc_plan.solve_batch(pv48_all.ravel(), n_samples, mode="auto", tol=1e-12)
    t_dc = time.perf_counter() - t0
    conv_mask = np.asarray(dc_res["converged_mask"], dtype=bool)
    sols_all = np.asarray(dc_res["solutions"], dtype=np.float64).reshape(n_samples, -1)
    conv_idx = np.where(conv_mask)[0]
    n_conv = len(conv_idx)
    print(f"  Batched DC (1,024): {n_conv}/{n_samples} converged in {t_dc:.2f} s")

    # 2. Batched Noise forward pass on all converged designs
    t0 = time.perf_counter()
    pv16_conv = pv16_all[conv_idx]
    _, inoise_batch, _ = eng.noise_plan.solve_noise(pv16_conv.ravel().tolist(), n_conv, eng.noise_freqs)
    inoise_arr = np.asarray(inoise_batch, dtype=np.float64).reshape(n_conv, len(eng.noise_freqs))
    trapz = getattr(np, "trapezoid", None) or np.trapz
    noise_rms_conv = np.sqrt(np.maximum(0.0, trapz(inoise_arr, eng.noise_freqs, axis=1)))
    t_noise = time.perf_counter() - t0
    print(f"  Batched Noise ({n_conv}): {t_noise:.2f} s")

    # 3. Batched DC VJP for 1-pass Pelgrom 3*sigma_Vos
    t0 = time.perf_counter()
    cots = np.tile(np.array([1.0, -1.0]), n_conv)
    vjp_res = eng.dc_plan.solve_batch_vjp(
        np.ascontiguousarray(pv48_all[conv_idx].ravel()),
        [eng.outp_idx, eng.outn_idx], cots, mode="auto",
    )
    g_dvt_conv = np.asarray(vjp_res["param_grads"], dtype=np.float64).reshape(
        n_conv, m.N_SYMBOLIC_PARAMS
    )[:, len(m.DESIGN_VARS):]
    t_vjp = time.perf_counter() - t0
    print(f"  Batched 32-FET Pelgrom VJP ({n_conv}): {t_vjp:.2f} s")

    # 4. linearize_ac_plan AC metrics + MOS saturation margins
    t0 = time.perf_counter()
    candidates = []
    for k, orig_i in enumerate(conv_idx):
        sol = sols_all[orig_i]
        pv16 = pv16_all[orig_i]
        pv48 = pv48_all[orig_i]
        if not np.all(np.isfinite(sol)):
            continue
        ops = eng.dc_plan.extract_mos_op(sol, pv48)
        worst_margin = float(min(abs(op["vds"]) - op["vdsat"] for op in ops))
        i_ddq = float(-sol[eng.vdd_br_idx])
        p_ddq = m.VDD * i_ddq
        if not math.isfinite(p_ddq) or p_ddq <= 0.0:
            continue

        lac_dm = eng.dc_plan.linearize_ac_plan(sol, pv48, eng.outp_node, eng.outn_node, excitation=0, gmin=0.0)
        z_dc = lac_dm.solve_omega(2.0 * math.pi * 1.0)
        dc_gain = abs(complex(z_dc[0], z_dc[1]))
        gain_db = 20.0 * math.log10(max(dc_gain, 1e-30))

        fu_dm, _, _, hu_dm, _, ok_dm = m._find_ugbw_and_slopes(
            eng.dc_plan, sol, pv48, "dm", eng.f_grid, eng.outp_node, eng.outn_node, 0
        )
        dm_pm = m._pm_from_transfer(1.0 + 0j, hu_dm) if ok_dm else -120.0
        fu_c1, _, _, hu_c1, _, ok_c1 = m._find_ugbw_and_slopes(
            eng.dc_plan, sol, pv48, "cmfb1", eng.f_grid, eng.o1_node, eng.o2_node, 3
        )
        cm1_pm = m._pm_from_transfer(1.0 + 0j, hu_c1) if ok_c1 else -120.0
        fu_c2, _, _, hu_c2, _, ok_c2 = m._find_ugbw_and_slopes(
            eng.dc_plan, sol, pv48, "cmfb2", eng.f_grid, eng.outp_node, eng.outn_node, 4
        )
        cm2_pm = m._pm_from_transfer(1.0 + 0j, hu_c2) if ok_c2 else -120.0

        sig_dvt = eng.pelgrom_sigma_dvt(pv16)
        vos_out = math.sqrt(float(np.sum((g_dvt_conv[k] * sig_dvt) ** 2)))
        vos_3sigma = 3.0 * vos_out / max(dc_gain, 1e-30)

        met = {
            "gain_db": gain_db,
            "gbw_hz": fu_dm if ok_dm else 1.0,
            "dm_pm_deg": dm_pm,
            "cmfb1_pm_deg": cm1_pm,
            "cmfb2_pm_deg": cm2_pm,
            "noise_rms_v": float(noise_rms_conv[k]),
            "vos_3sigma_v": vos_3sigma,
            "worst_margin": worst_margin,
            "p_ddq": p_ddq,
        }
        # Score by sum of squared normalized violations + mild power bias
        v_terms = []
        for skey, (sense, tgt, sc) in SPECS.items():
            v = (tgt - met[skey]) / sc if sense == "ge" else (met[skey] - tgt) / sc
            v_terms.append(max(0.0, v) ** 2)
        miss_pen = (0 if ok_dm else 25.0) + (0 if ok_c1 else 25.0) + (0 if ok_c2 else 25.0)
        score = float(sum(v_terms)) + miss_pen + 0.05 * (p_ddq / POWER_REF_W)
        candidates.append({"orig_idx": int(orig_i), "u": u_all[orig_i], "score": score, "metrics": met})
    t_ac = time.perf_counter() - t0
    print(f"  AC + Margins ({len(candidates)} valid): {t_ac:.2f} s")

    # Select 24 diverse top basins in normalized [0, 1]^16 log-space
    candidates.sort(key=lambda r: r["score"])
    selected: list[dict] = []
    used: set[int] = set()
    for min_dist in (0.65, 0.50, 0.35, 0.0):
        for cand in candidates:
            if len(selected) >= n_basins:
                break
            if cand["orig_idx"] in used:
                continue
            if all(float(np.linalg.norm(cand["u"] - s["u"])) >= min_dist for s in selected):
                selected.append(cand)
                used.add(cand["orig_idx"])
        if len(selected) >= n_basins:
            break

    pairwise = [
        float(np.linalg.norm(selected[i]["u"] - selected[j]["u"]))
        for i in range(len(selected)) for j in range(i + 1, len(selected))
    ]
    total_s = time.perf_counter() - t_stage0
    print(
        f"  Selected {len(selected)} basins (best score={selected[0]['score']:.3f}, "
        f"min pairwise u-dist={min(pairwise):.3f}) in {total_s:.2f} s"
    )
    return {
        "n_samples": n_samples,
        "n_converged": n_conv,
        "n_basins": len(selected),
        "elapsed_s": total_s,
        "breakdown_s": {"dc_batch": t_dc, "noise_batch": t_noise, "vjp_batch": t_vjp, "ac_margins": t_ac},
        "min_pairwise_u_dist": min(pairwise) if pairwise else 0.0,
        "basins": [{"orig_idx": s["orig_idx"], "u": s["u"].tolist(), "score": s["score"]} for s in selected],
    }


def stage2_refine(basins: list[dict], tt_iters: int = 60, pvt_iters: int = 40) -> dict[str, Any]:
    """Stage 2: 24-basin TT refinement + Top-6 TT/FF/SS SmoothMax PVT + Local-Only baseline."""
    print(f"\n=== Stage 2: Multi-Basin Adjoint Refinement ({len(basins)} TT x {tt_iters} + Top-6 PVT x {pvt_iters}) ===")
    max_workers = min(6, max(1, os.cpu_count() or 4))
    mp_ctx = multiprocessing.get_context("spawn")

    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_ctx, initializer=_init_tt_worker) as pool:
        tt_results = list(pool.map(_worker_tt, [(i, b["u"], tt_iters) for i, b in enumerate(basins)]))
    t_tt = time.perf_counter() - t0
    tt_results.sort(key=lambda r: (0 if r["feasible_targets"] else 1, r["max_v"], r["p_ddq"]))
    n_feas_tt = sum(1 for r in tt_results if r["feasible_targets"])
    n_feas_hard_tt = sum(1 for r in tt_results if r["feasible_hard"])
    print(
        f"  24-basin TT ({max_workers} workers): {t_tt:.2f} s | "
        f"feasible(targets)={n_feas_tt}/24 feasible(hard)={n_feas_hard_tt}/24 | "
        f"best TT P_ddq={tt_results[0]['p_ddq']*1e3:.3f} mW"
    )

    # Top-6 feasible distinct basins -> TT/FF/SS SmoothMax PVT refinement
    top6 = tt_results[:6]
    t0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(6, max_workers), mp_context=mp_ctx, initializer=_init_pvt_worker) as pool:
        pvt_results = list(pool.map(_worker_pvt, [(r["basin_idx"], r["u"], pvt_iters) for r in top6]))
    t_pvt = time.perf_counter() - t0
    pvt_results.sort(key=lambda r: (0 if r["feasible_hard"] else 1, r["hard_v"], r["tt_p_ddq"]))
    global_winner = pvt_results[0]
    print(
        f"  Top-6 TT/FF/SS PVT refinement ({min(6, max_workers)} workers): {t_pvt:.2f} s | "
        f"winner basin #{global_winner['basin_idx']}: feas={global_winner['feasible_hard']} "
        f"TT P_ddq={global_winner['tt_p_ddq']*1e3:.3f} mW"
    )

    # Local-only baseline from nominal sizing (identical TT 60 + PVT 40 budget)
    print("  Running Local-Only baseline from nominal sizing...")
    t0 = time.perf_counter()
    u_nom = pv16_to_u(m.design_to_vec16(m.nominal_sizing()))
    loc_tt = _run_tt_lbfgs(u_nom, EKV_STAGE2_TARGETS, maxiter=tt_iters)
    loc_pvt = _run_pvt_lbfgs(np.asarray(loc_tt["u"], dtype=np.float64), EKV_STAGE2_TARGETS, maxiter=pvt_iters)
    t_local = time.perf_counter() - t0
    print(
        f"  Local-Only baseline: {t_local:.2f} s | feas={loc_pvt['feasible_hard']} "
        f"TT P_ddq={loc_pvt['tt_p_ddq']*1e3:.3f} mW"
    )

    return {
        "tt_24_elapsed_s": t_tt,
        "pvt_6_elapsed_s": t_pvt,
        "total_global_s": t_tt + t_pvt,
        "tt_nfev_total": sum(r["nfev"] for r in tt_results),
        "pvt_nfev_total": sum(r["nfev"] for r in pvt_results),
        "n_feasible_tt_24": n_feas_tt,
        "n_feasible_hard_tt_24": n_feas_hard_tt,
        "tt_summary": [
            {k: v for k, v in r.items() if k != "u"} for r in tt_results
        ],
        "pvt_6_results": pvt_results,
        "global_winner": global_winner,
        "local_only": {"tt": loc_tt, "pvt": loc_pvt, "elapsed_s": t_local},
    }


def _eval_bsim_all_corners(design: dict[str, float], tag: str) -> tuple[dict[str, Any], float]:
    """Run ngspice-47 BSIM4 full AC+Noise+OP + Pelgrom 3*sigma_Vos across TT/FF/SS."""
    t0 = time.perf_counter()

    def _one(c: str) -> tuple[str, dict[str, Any]]:
        full = bsim.eval_bsim_full(design, c, m.SCHEMATIC, m.RATIOS, m.WIDTH_VARS, tag=tag)
        pelg = bsim.eval_bsim_pelgrom(
            design, c, m.SCHEMATIC, m.RATIOS, m.WIDTH_VARS, full["dc_gain"], tag=f"{tag}_vos"
        )
        full["vos_3sigma_v"] = pelg["vos_3sigma_v"]
        full["pelgrom_elapsed_s"] = pelg["elapsed_s"]
        return c, full

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = dict(pool.map(_one, CORNERS))
    return results, time.perf_counter() - t0


def _eval_ekv_all_corners(engines: dict[str, m.CornerEngine], pv16: np.ndarray) -> dict[str, dict[str, Any]]:
    return {c: engines[c].evaluate(pv16, need_grads=False) for c in CORNERS}


def stage3_space_mapping_signoff(global_winner: dict[str, Any]) -> dict[str, Any]:
    """Stage 3: Discrete Sky130 bin snapping + 4-iter BSIM4 Output Space-Mapping + Step check."""
    print("\n=== Stage 3: Sky130 Bin Snapping & 4-Iter Output Space-Mapping Sign-Off ===")
    cards = m.load_cards()
    engines = {c: m.CornerEngine(c, cards) for c in CORNERS}

    d_cur = bsim.snap_design_bins(m.vec16_to_design(global_winner["pv16"]))
    tr_radii = [0.22, 0.14, 0.08, 0.05]
    guards = [1.2, 0.9, 0.6, 0.35]  # shrinking guard margins above hard specs
    osm_history = []
    best_entry: dict[str, Any] | None = None
    total_bsim_s = 0.0
    total_ekv_reopt_s = 0.0
    total_ekv_nfev = 0

    for it in range(4):
        bsim_c, dt_b = _eval_bsim_all_corners(d_cur, tag=f"osm{it}")
        total_bsim_s += dt_b
        pv_cur = m.design_to_vec16(d_cur)
        ekv_c = _eval_ekv_all_corners(engines, pv_cur)
        feas, max_v, worst_c = check_corners_feasible(bsim_c)
        tt_p = float(bsim_c["tt"]["p_ddq"])

        rec = {
            "iter": it,
            "design": dict(d_cur),
            "feasible": feas,
            "worst_violation": float(max_v),
            "worst_corner": worst_c,
            "tt_p_ddq": tt_p,
            "bsim_elapsed_s": dt_b,
            "bsim_corners": {c: _compact_metrics(bsim_c[c]) for c in CORNERS},
            "ekv_corners": {c: _compact_metrics(ekv_c[c]) for c in CORNERS},
        }
        osm_history.append(rec)
        print(
            f"  OSM iter {it} BSIM4: feas={feas} (worst_v={max_v:+.3f} @ {worst_c}) "
            f"TT P_ddq={tt_p*1e3:.3f} mW | SS GBW={bsim_c['ss']['gbw_hz']*1e-6:.2f}MHz "
            f"SS Vos={bsim_c['ss']['vos_3sigma_v']*1e3:.2f}mV worst_m={min(bsim_c[c]['worst_margin'] for c in CORNERS)*1e3:+.1f}mV"
        )

        # Monotonic acceptance on true BSIM4 metrics
        if best_entry is None:
            best_entry = rec
            best_full_bsim = bsim_c
        elif (feas and not best_entry["feasible"]) or (feas and best_entry["feasible"] and tt_p < best_entry["tt_p_ddq"]) or (not best_entry["feasible"] and max_v < best_entry["worst_violation"]):
            best_entry = rec
            best_full_bsim = bsim_c

        # Compute residual shift Delta = y_BSIM4(x_k) - y_EKV(x_k) per corner
        shifts: dict[str, dict[str, float]] = {c: {} for c in CORNERS}
        for c in CORNERS:
            for k in (*SPECS.keys(), "p_ddq"):
                shifts[c][k] = float(bsim_c[c][k]) - float(ekv_c[c][k])

        # Space-mapped EKV trust-region re-optimization centered at best feasible (or current)
        u_ctr = pv16_to_u(m.design_to_vec16(best_entry["design"]))
        r = tr_radii[it]
        bnds = [(max(0.0, float(u_ctr[j]) - r), min(1.0, float(u_ctr[j]) + r)) for j in range(len(m.DESIGN_VARS))]
        g = guards[it]
        targets_it = {
            "gain_db":      80.0 + 1.5 * g,
            "gbw_hz":       (50.0 + 2.0 * g) * 1e6,
            "dm_pm_deg":    60.0 + 2.0 * g,
            "cmfb1_pm_deg": 60.0 + 2.0 * g,
            "cmfb2_pm_deg": 60.0 + 2.0 * g,
            "noise_rms_v":  (50.0 - 2.0 * g) * 1e-6,
            "vos_3sigma_v": (3.0 - 0.12 * g) * 1e-3,
            "worst_margin": 0.080 + 0.008 * g,
        }
        reopt = _run_pvt_lbfgs(u_ctr, targets_it, maxiter=28, engines=engines, bounds_u=bnds, shifts=shifts)
        total_ekv_reopt_s += reopt["elapsed_s"]
        total_ekv_nfev += reopt["nfev"]
        d_cur = bsim.snap_design_bins(m.vec16_to_design(reopt["pv16"]))

    # Final evaluation of the 4th snapped candidate + sign-off selection
    bsim_final, dt_f = _eval_bsim_all_corners(d_cur, tag="osm_final")
    total_bsim_s += dt_f
    ekv_final = _eval_ekv_all_corners(engines, m.design_to_vec16(d_cur))
    feas_f, max_vf, worst_cf = check_corners_feasible(bsim_final)
    tt_pf = float(bsim_final["tt"]["p_ddq"])
    final_rec = {
        "iter": 4,
        "design": dict(d_cur),
        "feasible": feas_f,
        "worst_violation": float(max_vf),
        "worst_corner": worst_cf,
        "tt_p_ddq": tt_pf,
        "bsim_elapsed_s": dt_f,
        "bsim_corners": {c: _compact_metrics(bsim_final[c]) for c in CORNERS},
        "ekv_corners": {c: _compact_metrics(ekv_final[c]) for c in CORNERS},
    }
    osm_history.append(final_rec)
    print(
        f"  OSM final BSIM4: feas={feas_f} (worst_v={max_vf:+.3f} @ {worst_cf}) "
        f"TT P_ddq={tt_pf*1e3:.3f} mW"
    )
    if (feas_f and not best_entry["feasible"]) or (feas_f and best_entry["feasible"] and tt_pf < best_entry["tt_p_ddq"]) or (not best_entry["feasible"] and max_vf < best_entry["worst_violation"]):
        best_entry = final_rec
        best_full_bsim = bsim_final

    # Closed-loop unity-gain BSIM4 transient step response across TT/FF/SS
    winner_design = best_entry["design"]
    t0_step = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        step_res = dict(pool.map(
            lambda c: (c, bsim.eval_bsim_step(winner_design, c, m.SCHEMATIC, m.RATIOS, m.WIDTH_VARS, tag="signoff_step")),
            CORNERS,
        ))
    t_step = time.perf_counter() - t0_step
    for c in CORNERS:
        sr = step_res[c]
        print(
            f"  BSIM4 Step [{c.upper()}]: 1%-settle={sr['worst_settle_1pct_ns']:.1f}ns "
            f"0.1%-settle={sr['worst_settle_01pct_ns']:.1f}ns "
            f"overshoot={sr['worst_overshoot_pct']:.2f}% final_err={sr['neg_step']['final_err_mv']:+.3f}mV"
        )

    assert best_entry["feasible"], (
        f"BSIM4 Sign-Off failed ({best_entry['worst_corner']} max_v={best_entry['worst_violation']:.3f})"
    )

    return {
        "osm_history": osm_history,
        "winner": best_entry,
        "winner_devices_bsim": {c: best_full_bsim[c]["devices"] for c in CORNERS},
        "step_response": step_res,
        "timings_s": {
            "bsim_osm_and_signoff": total_bsim_s,
            "ekv_osm_reopt": total_ekv_reopt_s,
            "bsim_step_tran": t_step,
            "total": total_bsim_s + total_ekv_reopt_s + t_step,
        },
        "ekv_osm_nfev": total_ekv_nfev,
    }


def run_pipeline(save_path: pathlib.Path = WORK / "opamp_opt_results.json") -> dict[str, Any]:
    t_all0 = time.perf_counter()
    # Nominal reference across TT/FF/SS in BSIM4 (with direct BSIM4 Pelgrom)
    nom_design = m.nominal_sizing()
    nom_bsim, t_nom_b = _eval_bsim_all_corners(nom_design, tag="nom_ref")
    cards = m.load_cards()
    engines = {c: m.CornerEngine(c, cards) for c in CORNERS}
    nom_ekv = _eval_ekv_all_corners(engines, m.design_to_vec16(nom_design))

    s1 = stage1_sobol_search(n_samples=1024, n_basins=24)
    s2 = stage2_refine(s1["basins"], tt_iters=60, pvt_iters=40)
    s3 = stage3_space_mapping_signoff(s2["global_winner"])

    # Also evaluate Local-Only winner in BSIM4 for exact apples-to-apples scorecard comparison!
    loc_design = bsim.snap_design_bins(m.vec16_to_design(s2["local_only"]["pvt"]["pv16"]))
    loc_bsim, _ = _eval_bsim_all_corners(loc_design, tag="local_only_bsim")

    total_wall = time.perf_counter() - t_all0

    # Measure single BSIM4 eval wall time for fair BSIM4-only global optimization equivalence
    # Sobol samples need 1 BSIM4 eval each; each L-BFGS-B 16D eval needs 1+16=17 forward-FD BSIM4 evals.
    single_bsim_full_s = float(np.mean([nom_bsim[c]["elapsed_s"] for c in CORNERS]))
    total_ekv_evals_global = s1["n_samples"] + s2["tt_nfev_total"] + 3 * s2["pvt_nfev_total"]
    equiv_bsim_evals = s1["n_samples"] + 17 * (s2["tt_nfev_total"] + 3 * s2["pvt_nfev_total"])
    equiv_bsim_only_s = equiv_bsim_evals * single_bsim_full_s

    results = {
        "nominal": {
            "design": nom_design,
            "ekv_corners": {c: _compact_metrics(nom_ekv[c]) for c in CORNERS},
            "bsim_corners": {c: _compact_metrics(nom_bsim[c]) for c in CORNERS},
        },
        "stage1": s1,
        "stage2": s2,
        "local_only_bsim": {
            "design": loc_design,
            "bsim_corners": {c: _compact_metrics(loc_bsim[c]) for c in CORNERS},
        },
        "stage3": s3,
        "speedup": {
            "single_bsim_full_s": single_bsim_full_s,
            "total_ekv_evals_global": total_ekv_evals_global,
            "equiv_bsim_evals": equiv_bsim_evals,
            "equiv_bsim_only_s": equiv_bsim_only_s,
            "zym_global_s": s1["elapsed_s"] + s2["total_global_s"],
            "zym_end_to_end_s": total_wall,
        },
    }
    WORK.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full optimization results to {save_path} (total pipeline {total_wall:.1f} s)")
    return results


if __name__ == "__main__":
    run_pipeline()
