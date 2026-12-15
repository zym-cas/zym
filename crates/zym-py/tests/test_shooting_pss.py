"""Batch C15 Python end-to-end verification: Breakpoint-Aligned Shooting PSS, Floquet Stability, O(1) Periodic Adjoint VJP, and SciPy L-BFGS-B Buck Converter Sizing."""

import math
import time
import numpy as np
from scipy.optimize import minimize

import zym


def _smooth_gate_expr(period: float, duty_sym, v_off: float, v_on: float, sharpness: float = 28.0):
    t = zym.Symbol("t")
    omega = (2.0 * math.pi) / period
    phase = zym.cos(omega * t) - zym.cos(math.pi * duty_sym)
    gate01 = 0.5 * (1.0 + zym.tanh(sharpness * phase))
    return v_off + (v_on - v_off) * gate01


def _build_parametric_buck(period: float = 2.0e-6):
    net = zym.NonlinearNetlist()
    vin_n = net.node("vin")
    ctrl = net.node("ctrl")
    sw = net.node("sw")
    l_mid = net.node("l_mid")
    vout = net.node("vout")
    c_esr_n = net.node("c_esr")

    p_vin = net.add_param("v_in")
    p_l = net.add_param("l_val")
    p_c = net.add_param("c_val")
    p_esr = net.add_param("r_esr")
    p_load = net.add_param("r_load")
    p_ron = net.add_param("r_on")
    p_duty = net.add_param("duty")

    vin_src = net.add_vsrc(vin_n, 0, p_vin)
    gate_expr = _smooth_gate_expr(period, zym.Symbol("duty"), 0.0, 5.0, 28.0)
    net.add_vsrc_waveform(ctrl, 0, {"type": "expr", "expr": gate_expr})

    net.add_smooth_switch(vin_n, sw, ctrl, 0, p_ron, 1.0e6, 2.5, 0.25)
    net.add_diode_with_cap(0, sw, 2.0e-7, 0.035, 30.0e-12, 0.6, 0.5, 0.5, 1.0e-9)
    il_idx = net.add_inductor(sw, l_mid, p_l)
    net.add_resistor(l_mid, vout, 0.03)
    net.add_resistor(vout, c_esr_n, p_esr)
    net.add_capacitor(c_esr_n, 0, p_c)
    net.add_resistor(vout, 0, p_load)

    vout_u = vout - 1
    n_nodes = net.num_nodes - 1
    ivin_u = n_nodes + 0  # vin_src is branch 0; ctrl waveform is branch 1
    il_u = n_nodes + 2    # inductor is branch 2
    return net, vout_u, il_u, ivin_u


def _fd_5pt(fn, params: np.ndarray, idx: int, h: float) -> float:
    p = params.copy()
    p[idx] = params[idx] - 2.0 * h
    fm2 = fn(p)
    p[idx] = params[idx] - h
    fm1 = fn(p)
    p[idx] = params[idx] + h
    fp1 = fn(p)
    p[idx] = params[idx] + 2.0 * h
    fp2 = fn(p)
    return (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)


def test_buck_ccm_floquet_vjp_and_sweep():
    period = 2.0e-6  # 500 kHz
    net, vout_u, il_u, ivin_u = _build_parametric_buck(period)
    plan = net.compile_shooting_pss_plan(
        period,
        steps_per_period=128,
        min_edge_steps=4,
        method="trap",
        rannacher_steps=2,
        pre_shoot_cycles=2,
        abs_tol_v=1e-12,
        rel_tol_v=1e-12,
        step_abs_tol_i=1e-13,
        max_shooting_iters=50,
    )
    names = plan.param_names
    p_map = {
        "v_in": 12.0,
        "l_val": 22.0e-6,
        "c_val": 47.0e-6,
        "r_esr": 0.015,
        "r_load": 3.3,
        "r_on": 0.04,
        "duty": 0.32,
    }
    params = np.array([p_map[n] for n in names], dtype=np.float64)

    res = plan.solve_single(params)
    assert res["converged"]
    assert res["residual_inf"] < 1e-10
    assert 0.0 < res["floquet_spectral_radius"] < 1.0

    tg = plan.time_grid()
    assert len(tg) == plan.num_points
    assert abs(tg[0]) < 1e-18 and abs(tg[-1] - period) < 1e-15
    bps = plan.breakpoints()
    assert bps[0] == 0.0 and abs(bps[-1] - period) < 1e-15

    traj = res["traj"]
    vm_out = plan.period_metrics(traj, vout_u)
    vm_il = plan.period_metrics(traj, il_u)
    assert abs(vm_out["mean"] - p_map["duty"] * p_map["v_in"]) < 0.8
    assert vm_il["min"] > 0.2  # CCM

    mults = plan.floquet_multipliers(params, traj[: plan.unknowns])
    assert 1 <= len(mults) <= plan.unknowns
    for re_m, im_m in mults:
        assert math.hypot(re_m, im_m) < 1.0

    # VJP 5-point central FD check on combined power metric (mean Vout + smooth ripple + RMS I_L + I_in)
    beta = 60.0
    stride = plan.traj_len
    n_unk = plan.unknowns
    weights = plan.quad_weights()
    cot = np.zeros(stride, dtype=np.float64)
    tmp_cot = np.zeros(stride, dtype=np.float64)

    plan.period_mean_cotangent_into(vout_u, tmp_cot)
    cot += tmp_cot
    plan.smooth_ripple_cotangent_into(traj, vout_u, tmp_cot, beta=beta)
    cot += 0.25 * tmp_cot
    plan.period_rms_cotangent_into(traj, il_u, tmp_cot)
    cot += 0.15 * tmp_cot
    cot[np.arange(plan.num_points) * n_unk + ivin_u] += -0.08 * weights

    trajs_out = np.zeros(stride, dtype=np.float64)
    grads = np.zeros(plan.num_params, dtype=np.float64)
    vjp_info = plan.solve_vjp_into(params, 1, cot, trajs_out, grads)
    assert vjp_info["converged"] == 1

    tmp_traj = np.zeros(stride, dtype=np.float64)

    def eval_loss(p):
        r = plan.solve_single_into(p, tmp_traj)
        assert r["converged"]
        return (
            plan.period_mean(tmp_traj, vout_u)
            + 0.25 * plan.smooth_ripple_pp(tmp_traj, vout_u, beta=beta)
            + 0.15 * plan.period_rms(tmp_traj, il_u)
            - 0.08 * plan.period_mean(tmp_traj, ivin_u)
        )

    for k, name in enumerate(names):
        rel_h = 5e-3 if name in ("c_val", "r_esr") else (5e-4 if name == "l_val" else 1e-4)
        step = max(abs(params[k]) * rel_h, 1e-12)
        fd = _fd_5pt(eval_loss, params, k, step)
        denom = max(abs(grads[k]), abs(fd), 1e-12)
        rel = abs(grads[k] - fd) / denom
        tol = 5e-6 if abs(grads[k]) < 0.2 else 1e-7
        assert rel < tol, f"Buck[{name}] got={grads[k]:.10e} fd={fd:.10e} rel={rel:.2e}"

    # Zero-copy solve_batch_into & solve_sweep_into
    duties = np.linspace(0.22, 0.45, 8)
    corners = np.tile(params, (len(duties), 1))
    corners[:, names.index("duty")] = duties
    batch_out = np.zeros(len(duties) * stride, dtype=np.float64)
    sweep_out = np.zeros(len(duties) * stride, dtype=np.float64)

    rb = plan.solve_batch_into(corners, len(duties), batch_out)
    rs = plan.solve_sweep_into(corners, len(duties), sweep_out)
    assert rb["converged"] == len(duties)
    assert rs["converged"] == len(duties)
    assert np.max(np.abs(batch_out - sweep_out)) < 1e-9

    v_means = [
        plan.period_mean(sweep_out[i * stride : (i + 1) * stride], vout_u)
        for i in range(len(duties))
    ]
    assert np.all(np.diff(v_means) > 0.2)


def test_boost_dcm_and_spice_shooting_directives():
    # Hard-switching Boost DCM with BDF2 + Rannacher
    period = 5.0e-6
    net = zym.NonlinearNetlist()
    vin_n = net.node("vin")
    ctrl = net.node("ctrl")
    sw = net.node("sw")
    l_mid = net.node("l_mid")
    vout = net.node("vout")
    c_esr_n = net.node("c_esr")

    net.add_vsrc(vin_n, 0, 5.0)
    net.add_vsrc_waveform(
        ctrl,
        0,
        {
            "type": "pulse",
            "v1": 0.0,
            "v2": 5.0,
            "delay": 0.05 * period,
            "rise": 0.02 * period,
            "fall": 0.02 * period,
            "width": 0.35 * period,
            "period": period,
        },
    )
    il_idx = net.add_inductor(vin_n, l_mid, 3.0e-6)
    net.add_resistor(l_mid, sw, 0.04)
    net.add_smooth_switch(sw, 0, ctrl, 0, 0.08, 5.0e5, 2.5, 0.3)
    net.add_diode_with_cap(sw, vout, 2.0e-7, 0.035, 25.0e-12, 0.6, 0.5, 0.5, 1.0e-9)
    net.add_resistor(vout, c_esr_n, 0.05)
    net.add_capacitor(c_esr_n, 0, 15.0e-6)
    net.add_resistor(vout, 0, 90.0)

    vout_u = vout - 1
    il_u = (net.num_nodes - 1) + 2  # vin=0, ctrl=1, inductor=2

    plan = net.compile_shooting_pss_plan(
        period,
        steps_per_period=128,
        method="bdf2",
        rannacher_steps=2,
        pre_shoot_cycles=2,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        step_abs_tol_i=1e-12,
        max_shooting_iters=50,
    )
    res = plan.solve_single([])
    assert res["converged"] and res["residual_inf"] < 1e-10
    vo_m = plan.period_metrics(res["traj"], vout_u)
    il_m = plan.period_metrics(res["traj"], il_u)
    assert vo_m["mean"] > 5.5
    assert abs(il_m["min"]) < 0.05 and il_m["max"] > 0.2

    # SPICE .pss <f0> shooting & .shooting <period>
    deck_shooting = """\
* SPICE Shooting PSS Buck converter
Vin in 0 dc 12
Vctrl ctrl 0 dc 0 pulse(0 5 100n 30n 30n 670n 2u)
S1 in sw ctrl 0 SWMOD
D1 0 sw DMOD
L1 sw vout 22u
Rload vout 0 4
C1 vout 0 22u
.model SWMOD SW(VT=2.5 VH=-0.25 RON=0.05 ROFF=1e6)
.model DMOD D(IS=2e-7 N=1.3 CJO=20p)
.shooting 2u steps=96
.end
"""
    c1 = zym.parse_spice(deck_shooting)
    assert any(a[0] == "shooting_pss" for a in c1.analyses())
    sp1 = c1.compile_shooting_pss_plan(method="trap", rannacher_steps=2)
    r1 = sp1.solve_single([])
    assert r1["converged"] and r1["residual_inf"] < 1e-9
    v_buck = sp1.period_mean(r1["traj"], c1.node_id("vout") - 1)
    assert 3.0 < v_buck < 5.0

    deck_pss = deck_shooting.replace(".shooting 2u steps=96", ".pss 500k shooting steps=96")
    c2 = zym.parse_spice(deck_pss)
    sp2 = c2.compile_shooting_pss_plan(method="trap", rannacher_steps=2)
    r2 = sp2.solve_single([])
    assert r2["converged"] and abs(sp2.period_mean(r2["traj"], c2.node_id("vout") - 1) - v_buck) < 1e-9


def test_scipy_lbfgsb_buck_converter_sizing():
    period = 2.0e-6  # 500 kHz
    net, vout_u, _il_u, ivin_u = _build_parametric_buck(period)
    plan = net.compile_shooting_pss_plan(
        period,
        steps_per_period=128,
        min_edge_steps=4,
        method="trap",
        rannacher_steps=2,
        pre_shoot_cycles=2,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        step_abs_tol_i=1e-12,
        max_shooting_iters=50,
    )
    names = plan.param_names
    p_map = {
        "v_in": 12.0,
        "l_val": 4.5e-6,     # suboptimal small L (large current & voltage ripple)
        "c_val": 4.0e-6,     # suboptimal small C (excessive ripple > 50 mV)
        "r_esr": 0.015,
        "r_load": 1.65,      # 2 A load at 3.3 V -> 6.6 W output power
        "r_on": 0.65,        # lossy initial FET R_on
        "duty": 0.30,        # poorly regulated initial duty (~2.5 V under 2 A drop)
    }
    base = np.array([p_map[n] for n in names], dtype=np.float64)
    opt_names = ["l_val", "c_val", "r_on", "duty"]
    opt_idx = [names.index(n) for n in opt_names]

    v_in = p_map["v_in"]
    r_load = p_map["r_load"]
    v_target = 3.300
    ripple_limit = 0.014  # steer smooth ripple well below 20 mV hard cap
    beta = 120.0
    # Gate-drive loss tradeoff: P_gate = k_qg / R_on (limits shrinking R_on infinitely)
    k_qg = 2.0e-3  # optimal R_on around ~40-60 mOhm at 2 A load

    stride = plan.traj_len
    n_unk = plan.unknowns
    weights = plan.quad_weights()
    traj = np.zeros(stride, dtype=np.float64)
    cot_v = np.zeros(stride, dtype=np.float64)
    cot_rms = np.zeros(stride, dtype=np.float64)
    cot_rip = np.zeros(stride, dtype=np.float64)
    cot_tot = np.zeros(stride, dtype=np.float64)
    grads = np.zeros(plan.num_params, dtype=np.float64)
    idx_vin_col = np.arange(plan.num_points) * n_unk + ivin_u

    def eval_metrics(p):
        r = plan.solve_single_into(p, traj)
        assert r["converged"]
        vm = plan.period_mean(traj, vout_u)
        v2 = plan.period_rms(traj, vout_u) ** 2
        p_out = v2 / r_load
        iin_avg = plan.period_mean(traj, ivin_u)
        p_in = -v_in * iin_avg + k_qg / p[names.index("r_on")]
        eta = p_out / max(p_in, 1e-12)
        rip_pp = plan.period_ripple_pp(traj, vout_u)
        return vm, rip_pp, eta, p_in, p_out

    vm0, rip0, eta0, _, _ = eval_metrics(base)
    assert abs(vm0 - v_target) > 0.4
    assert rip0 > 0.025

    x0_opt = base[opt_idx].copy()
    bounds = [
        (math.log(3.5e-6 / x0_opt[0]), math.log(60.0e-6 / x0_opt[0])),   # L: 3.5..60 uH
        (math.log(3.5e-6 / x0_opt[1]), math.log(80.0e-6 / x0_opt[1])),   # C: 3.5..80 uF
        (math.log(0.015 / x0_opt[2]), math.log(0.80 / x0_opt[2])),       # R_on: 15..800 mOhm
        (math.log(0.20 / x0_opt[3]), math.log(0.48 / x0_opt[3])),        # duty: 0.20..0.48
    ]

    eval_count = [0]

    def obj_and_grad(u):
        p = base.copy()
        x_val = x0_opt * np.exp(u)
        p[opt_idx] = x_val

        r = plan.solve_single_into(p, traj)
        if not r["converged"]:
            return 1e6, np.zeros_like(u)

        vm = plan.period_mean(traj, vout_u)
        v_rms = plan.period_rms(traj, vout_u)
        srip = plan.smooth_ripple_pp(traj, vout_u, beta=beta)
        iin_avg = plan.period_mean(traj, ivin_u)
        r_on = p[names.index("r_on")]
        l_val = p[names.index("l_val")]
        c_val = p[names.index("c_val")]

        p_out = (v_rms * v_rms) / r_load
        p_in_buck = -v_in * iin_avg
        p_in_tot = p_in_buck + k_qg / r_on
        eta = p_out / max(p_in_tot, 1e-12)

        # Exact C1-smooth softplus hinge on smooth ripple exceeding ripple_limit
        exc = srip - ripple_limit
        k_soft = 600.0
        z = k_soft * exc
        if z > 0.0:
            soft_exc = (z + math.log1p(math.exp(-z))) / k_soft
            sig_exc = 1.0 / (1.0 + math.exp(-z))
        else:
            ez = math.exp(max(-80.0, z))
            soft_exc = math.log1p(ez) / k_soft
            sig_exc = ez / (1.0 + ez)

        # Regulation + ripple cap + maximize exact efficiency (eta = P_out / P_in_tot) + LC volume penalty
        w_reg = 25000.0
        w_rip = 40000.0
        w_eta = 20.0
        w_lc = 0.05
        loss = (
            w_reg * (vm - v_target) ** 2
            + w_rip * (soft_exc ** 2)
            - w_eta * eta
            + w_lc * ((l_val / 22.0e-6) + (c_val / 35.0e-6))
        )

        # Build exact trajectory cotangent: d(eta)/d(v_rms) = 2*v_rms/(r_load*p_in_tot), d(eta)/d(iin) = p_out*v_in/p_in_tot^2
        d_vm = 2.0 * w_reg * (vm - v_target)
        d_vrms = -w_eta * (2.0 * v_rms / (r_load * p_in_tot))
        d_srip = 2.0 * w_rip * soft_exc * sig_exc
        d_iin = -w_eta * (p_out * v_in / (p_in_tot * p_in_tot))

        plan.period_mean_cotangent_into(vout_u, cot_v)
        plan.period_rms_cotangent_into(traj, vout_u, cot_rms)
        plan.smooth_ripple_cotangent_into(traj, vout_u, cot_rip, beta=beta)
        cot_tot[:] = d_vm * cot_v + d_vrms * cot_rms + d_srip * cot_rip
        cot_tot[idx_vin_col] += d_iin * weights

        grads.fill(0.0)
        plan.solve_vjp_from_traj_into(p, 1, traj, cot_tot, grads)

        # Explicit objective terms not inside the circuit trajectory: d(-w_eta * p_out / p_in_tot)/d(r_on)
        grads[names.index("r_on")] += -w_eta * p_out * k_qg / (p_in_tot * p_in_tot * r_on * r_on)
        grads[names.index("l_val")] += w_lc / 22.0e-6
        grads[names.index("c_val")] += w_lc / 35.0e-6

        grad_u = grads[opt_idx] * x_val
        eval_count[0] += 1
        return float(loss), grad_u

    t0 = time.perf_counter()
    res_opt = minimize(
        obj_and_grad,
        np.zeros(len(opt_idx)),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-8, "maxiter": 40},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    p_opt = base.copy()
    p_opt[opt_idx] = x0_opt * np.exp(res_opt.x)
    vm_f, rip_f, eta_f, pin_f, pout_f = eval_metrics(p_opt)

    print(
        f"\n[Buck 500kHz Sizing L-BFGS-B] nit={res_opt.nit} nfev={eval_count[0]} "
        f"wall={elapsed_ms:.2f} ms | "
        f"Vout: {vm0:.3f} -> {vm_f:.4f} V | rip_pp: {rip0*1e3:.2f} -> {rip_f*1e3:.2f} mV | "
        f"eta: {eta0*100:.2f}% -> {eta_f*100:.2f}% | "
        f"L={p_opt[names.index('l_val')]*1e6:.2f} uH, C={p_opt[names.index('c_val')]*1e6:.2f} uF, "
        f"Ron={p_opt[names.index('r_on')]*1e3:.1f} mOhm, D={p_opt[names.index('duty')]:.4f}"
    )

    assert abs(vm_f - v_target) < 0.005
    assert rip_f <= 0.020
    assert eta_f > eta0 + 0.02
    assert pout_f / pin_f == eta_f
