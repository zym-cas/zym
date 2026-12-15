"""Batch C14 Python end-to-end verification: Two-Tone Harmonic Balance, O(1) Adjoint VJP, and SciPy L-BFGS-B LNA/PA OIP3 Optimization."""

import math
import time
import numpy as np
from scipy.optimize import minimize

import zym


def _build_ekv_rf_amp():
    net = zym.NonlinearNetlist()
    vdd = net.node("vdd")
    vbias = net.node("vbias")
    rf_in = net.node("rf_in")
    gate = net.node("gate")
    drain = net.node("drain")
    src_deg = net.node("src_deg")
    out = net.node("out")

    vdd_src = net.add_vsrc(vdd, 0, 1.8)
    net.add_vsrc(vbias, 0, "v_bias")
    rf_src = net.add_vsrc(rf_in, vbias, 0.0)
    net.add_resistor(rf_in, gate, 50.0)

    net.add_ekv_mos(
        drain,
        gate,
        src_deg,
        0,
        w="w_fet",
        l=0.18e-6,
        kp=2.4e-4,
        vto=0.42,
        cox=9.0e-3,
        lambda_expr=0.06,
        cbd="c_j0",
        cbs="c_j0",
    )
    # Inductive source degeneration + choke/tank + AC-coupled load
    net.add_inductor(src_deg, 0, "l_deg")
    net.add_inductor(vdd, drain, "l_tank")
    net.add_capacitor(drain, 0, "c_tank")
    net.add_capacitor(drain, out, 100.0e-12)
    net.add_resistor(out, 0, "r_load")

    out_unk = out - 1
    br_vdd = (net.num_nodes - 1) + vdd_src
    return net, rf_src, out_unk, br_vdd


def test_spice_hb2_directive_diamond_and_box():
    deck_diamond = """\
* Two-tone diode stage with .hb2 Diamond
Vrf1 n1 0 SIN(0 0.02 2.400G)
Vrf2 n2 n1 SIN(0 0.02 2.401G)
R1 n2 mid 50
D1 mid 0 DMOD
.model DMOD D(IS=1e-12 N=1 CJO=0.1p)
.hb2 2.400G 2.401G 5
.end
"""
    ckt = zym.parse_spice(deck_diamond)
    analyses = ckt.analyses()
    assert any(isinstance(a, tuple) and a[0] == "hb2" and a[3] == "diamond" for a in analyses)
    plan = ckt.compile_two_tone_hb_plan()
    assert plan.spectrum_len == 61
    sol = plan.solve_single([])
    u_mid = ckt.node_id("mid") - 1
    rep = plan.imd3_metrics(sol, u_mid, 50.0, -30.0)
    assert rep["im3_dbc"] < -40.0
    assert math.isfinite(rep["oip3_dbm"])

    deck_box = """\
* Mixer with .hb2 Box truncation
Vlo nlo 0 SIN(0 0.35 1.0G)
Vrf nrf nlo SIN(0 0.02 10M)
R1 nrf nif 50
D1 nif 0 DMOD
.model DMOD D(IS=1e-10 N=1)
.hb2 1.0G 10M 7 3
.end
"""
    ckt_box = zym.parse_spice(deck_box)
    analyses_box = ckt_box.analyses()
    assert any(isinstance(a, tuple) and a[0] == "hb2" and a[3] == "box" for a in analyses_box)
    plan_box = ckt_box.compile_two_tone_hb_plan()
    assert plan_box.spectrum_len == 105
    sol_box = plan_box.solve_single([])
    u_if = ckt_box.node_id("nif") - 1
    mix_mag, _ = plan_box.tone_mag_phase(sol_box, u_if, 1, 1)
    assert mix_mag > 1e-4


def test_rf_ekv_amp_two_tone_imd3_oip3_vjp_and_sweep():
    net, rf_src, out_unk, _ = _build_ekv_rf_amp()
    plan = net.compile_two_tone_hb_plan(
        2.400e9,
        2.401e9,
        truncation="diamond",
        order=5,
        tone_sources=[
            (rf_src, 1, 0, "v_rf1"),
            (rf_src, 0, 1, "v_rf2"),
        ],
        abs_tol_v=1e-14,
        rel_tol_v=1e-14,
        abs_tol_i=1e-15,
        gmres_tol=1e-14,
    )
    assert plan.spectrum_len == 61
    names = plan.param_names
    p_map = {
        "v_bias": 0.72,
        "w_fet": 80.0e-6,
        "c_j0": 30.0e-15,
        "l_deg": 0.25e-9,
        "l_tank": 2.2e-9,
        "c_tank": 1.9e-12,
        "r_load": 50.0,
        "v_rf1": 0.04,
        "v_rf2": 0.04,
    }
    base = np.array([p_map[n] for n in names], dtype=np.float64)
    idx_rload = names.index("r_load")

    sol = plan.solve_single(base)
    rep = plan.imd3_metrics(sol, out_unk, p_map["r_load"], -18.0)
    assert rep["im3_dbc"] < -10.0

    # Verify OIP3 VJP via solve_vjp_from_spectrum_into + oip3_cotangent_into
    cot = np.zeros(plan.total_unknowns, dtype=np.float64)
    plan.oip3_cotangent_into(sol, out_unk, cot)
    grads_oip3 = np.zeros(len(names), dtype=np.float64)
    plan.solve_vjp_from_spectrum_into(base, 1, sol, cot, grads_oip3)
    grads_oip3[idx_rload] += -10.0 / (math.log(10.0) * p_map["r_load"])

    # Also verify solve_batch_vjp_into on |X_{2,-1}|^2 via probe API
    slot_2m1 = plan.tone_slot(2, -1)
    assert slot_2m1 is not None
    c_2m1, s_2m1, _ = slot_2m1
    probes = np.array([out_unk], dtype=np.uintp)
    d_loss = np.zeros(plan.spectrum_len, dtype=np.float64)
    v_2m1_c = sol[out_unk * plan.spectrum_len + c_2m1]
    v_2m1_s = sol[out_unk * plan.spectrum_len + s_2m1]
    d_loss[c_2m1] = 2.0 * v_2m1_c
    d_loss[s_2m1] = 2.0 * v_2m1_s
    out_probes = np.zeros(plan.spectrum_len, dtype=np.float64)
    grads_im3_pow = np.zeros(len(names), dtype=np.float64)
    vjp_info = plan.solve_batch_vjp_into(base, probes, d_loss, out_probes, grads_im3_pow)
    assert vjp_info["converged"] == 1

    # 5-point central finite differences
    for i, name in enumerate(names):
        v = base[i]
        h = 5e-5 if 0.005 <= abs(v) <= 0.05 else 5e-4 * max(abs(v), 1e-12)
        oip3_vals = []
        im3_pow_vals = []
        for m in (-2.0, -1.0, 1.0, 2.0):
            pp = base.copy()
            pp[i] += m * h
            sp = plan.solve_single(pp)
            oip3_vals.append(plan.imd3_metrics(sp, out_unk, pp[idx_rload], -18.0)["oip3_dbm"])
            mag_im3, _ = plan.tone_mag_phase(sp, out_unk, 2, -1)
            im3_pow_vals.append(mag_im3 * mag_im3)
        fd_oip3 = (oip3_vals[0] - 8.0 * oip3_vals[1] + 8.0 * oip3_vals[2] - oip3_vals[3]) / (12.0 * h)
        fd_im3 = (im3_pow_vals[0] - 8.0 * im3_pow_vals[1] + 8.0 * im3_pow_vals[2] - im3_pow_vals[3]) / (12.0 * h)
        rel_oip3 = abs(grads_oip3[i] - fd_oip3) / max(abs(fd_oip3), 1e-6)
        rel_im3 = abs(grads_im3_pow[i] - fd_im3) / max(abs(fd_im3), 1e-12)
        assert rel_oip3 < 1e-7, f"{name} OIP3 VJP mismatch: {grads_oip3[i]} vs {fd_oip3} (rel={rel_oip3:.2e})"
        assert rel_im3 < 1e-7, f"{name} |IM3|^2 VJP mismatch: {grads_im3_pow[i]} vs {fd_im3} (rel={rel_im3:.2e})"

    # Zero-copy 64-pt ordered P_in compression sweep
    n_pts = 64
    idx_rf1 = names.index("v_rf1")
    idx_rf2 = names.index("v_rf2")
    amps = 0.010 * (1.076 ** np.arange(n_pts))
    corners = np.tile(base, (n_pts, 1))
    corners[:, idx_rf1] = amps
    corners[:, idx_rf2] = amps
    out_buf = np.zeros(n_pts * plan.total_unknowns, dtype=np.float64)
    sw = plan.solve_sweep_into(corners, n_pts, out_buf)
    assert sw["converged"] == n_pts
    gain0 = plan.tone_mag_phase(out_buf[: plan.total_unknowns], out_unk, 1, 0)[0] / amps[0]
    gain_last = plan.tone_mag_phase(out_buf[-plan.total_unknowns :], out_unk, 1, 0)[0] / amps[-1]
    assert gain_last < gain0 * 0.9


def test_scipy_lbfgsb_lna_oip3_linearity_optimization():
    net, rf_src, out_unk, br_vdd = _build_ekv_rf_amp()
    plan = net.compile_two_tone_hb_plan(
        2.400e9,
        2.401e9,
        truncation="diamond",
        order=5,
        tone_sources=[
            (rf_src, 1, 0, 0.03),
            (rf_src, 0, 1, 0.03),
        ],
        abs_tol_v=1e-12,
        rel_tol_v=1e-12,
        abs_tol_i=1e-13,
        gmres_tol=1e-12,
    )
    names = plan.param_names
    p_map = {
        "v_bias": 0.65,
        "w_fet": 80.0e-6,
        "c_j0": 25.0e-15,
        "l_deg": 0.15e-9,
        "l_tank": 2.2e-9,
        "c_tank": 1.9e-12,
        "r_load": 50.0,
    }
    base = np.array([p_map[n] for n in names], dtype=np.float64)
    opt_names = ["w_fet", "v_bias", "r_load", "l_deg"]
    opt_idx = [names.index(n) for n in opt_names]
    idx_rload = names.index("r_load")

    k = plan.spectrum_len
    slot_10 = plan.tone_slot(1, 0)
    assert slot_10 is not None
    c_10, s_10, _ = slot_10
    idx_c10 = out_unk * k + c_10
    idx_s10 = out_unk * k + s_10
    idx_idc = br_vdd * k  # V_dd branch DC unknown = -I_dc

    v_rf = 0.03
    v_dd = 1.8
    # Initial metrics
    sol0 = plan.solve_single(base)
    rep0 = plan.imd3_metrics(sol0, out_unk, p_map["r_load"], -20.0)
    oip3_init = rep0["oip3_dbm"]
    gain0 = math.hypot(sol0[idx_c10], sol0[idx_s10]) / v_rf
    pdc0 = -v_dd * sol0[idx_idc]

    gain_target = max(gain0 * 0.98, 1.15)
    pdc_budget = pdc0 * 1.15

    # Parameterize optimization variables in log-space u = log(x / x0)
    x0_opt = base[opt_idx].copy()
    bounds = [
        (math.log(0.4), math.log(2.5)),   # w_fet: 32u..200u
        (math.log(0.58 / p_map["v_bias"]), math.log(0.95 / p_map["v_bias"])),  # v_bias: 0.58..0.95 V
        (math.log(25.0 / p_map["r_load"]), math.log(120.0 / p_map["r_load"])), # r_load: 25..120 Ohm
        (math.log(0.5), math.log(4.0)),   # l_deg: 0.075n..0.60n
    ]

    spec = np.zeros(plan.total_unknowns, dtype=np.float64)
    cot_oip3 = np.zeros(plan.total_unknowns, dtype=np.float64)
    cot_total = np.zeros(plan.total_unknowns, dtype=np.float64)
    grads = np.zeros(len(names), dtype=np.float64)

    def obj_and_grad(u):
        p = base.copy()
        x_val = x0_opt * np.exp(u)
        p[opt_idx] = x_val
        info = plan.solve_single_into(p, spec)
        assert info["converged"]

        r_l = float(p[idx_rload])
        rep = plan.imd3_metrics(spec, out_unk, r_l, -20.0)
        oip3 = rep["oip3_dbm"]

        c10 = float(spec[idx_c10])
        s10 = float(spec[idx_s10])
        gain2 = (c10 * c10 + s10 * s10) / (v_rf * v_rf)
        gain2_min = gain_target * gain_target
        gain_viol = max(0.0, (gain2_min - gain2) / gain2_min)

        pdc = float(-v_dd * spec[idx_idc])
        pdc_viol = max(0.0, (pdc - pdc_budget) / pdc_budget)

        # Objective: maximize OIP3 (minimize -OIP3) + smooth hinge penalties on gain & DC power
        w_gain = 400.0
        w_pdc = 800.0
        loss = -oip3 + 0.5 * w_gain * gain_viol * gain_viol + 0.5 * w_pdc * pdc_viol * pdc_viol

        # Exact cotangent combining OIP3 + gain + DC power in a single VJP solve
        plan.oip3_cotangent_into(spec, out_unk, cot_oip3)
        cot_total[:] = -cot_oip3
        if gain_viol > 0.0:
            dloss_dgain2 = -w_gain * gain_viol / gain2_min
            scale = dloss_dgain2 * (2.0 / (v_rf * v_rf))
            cot_total[idx_c10] += scale * c10
            cot_total[idx_s10] += scale * s10
        if pdc_viol > 0.0:
            dloss_dpdc = w_pdc * pdc_viol / pdc_budget
            cot_total[idx_idc] += dloss_dpdc * (-v_dd)

        plan.solve_vjp_from_spectrum_into(p, 1, spec, cot_total, grads)
        # Explicit r_load dependence in -OIP3_dBm
        grads[idx_rload] += 10.0 / (math.log(10.0) * r_l)

        grad_u = grads[opt_idx] * x_val
        return float(loss), grad_u

    t0 = time.perf_counter()
    res = minimize(
        obj_and_grad,
        np.zeros(len(opt_idx), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 25},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert res.success or res.nit >= 3

    p_opt = base.copy()
    p_opt[opt_idx] = x0_opt * np.exp(res.x)
    sol_opt = plan.solve_single(p_opt)
    rep_opt = plan.imd3_metrics(sol_opt, out_unk, float(p_opt[idx_rload]), -20.0)
    oip3_opt = rep_opt["oip3_dbm"]
    gain_opt = math.hypot(sol_opt[idx_c10], sol_opt[idx_s10]) / v_rf
    pdc_opt = float(-v_dd * sol_opt[idx_idc])

    delta_oip3 = oip3_opt - oip3_init
    print(
        f"\nSciPy L-BFGS-B EKV LNA/PA OIP3 Optimization: {res.nit} iters ({res.nfev} evals) in {elapsed_ms:.2f} ms | "
        f"OIP3: {oip3_init:.2f} -> {oip3_opt:.2f} dBm (+{delta_oip3:.2f} dB) | "
        f"Gain: {gain0:.3f} -> {gain_opt:.3f} | Pdc: {pdc0*1e3:.2f} -> {pdc_opt*1e3:.2f} mW"
    )
    assert delta_oip3 > 3.0, f"expected >= +3 dB OIP3 gain, got {delta_oip3:.2f} dB"
    assert gain_opt >= gain_target * 0.97, f"gain missed target: {gain_opt} vs {gain_target}"
    assert pdc_opt <= pdc_budget * 1.03, f"DC power exceeded budget: {pdc_opt} vs {pdc_budget}"
