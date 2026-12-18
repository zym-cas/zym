"""End-to-end tests for Batch A1 Symbolic Approximation Engine (Templates 1, 2, 3)."""

import math
import sys

import numpy as np

import zym


def test_no_sympy_or_mpmath_imported_at_startup():
    import subprocess

    code = (
        "import sys, zym; "
        "net = zym.NonlinearNetlist(zym.Context()); "
        "v = net.node('v'); out = net.node('o'); "
        "net.add_vsrc(v, 0, 1.0); net.add_resistor(v, out, 100.0); "
        "assert 'sympy' not in sys.modules and 'mpmath' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", code])


def test_template1_analog_ic_ekv_borrowed_and_one_shot():
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vdd = net.node("vdd")
    vin = net.node("vin")
    gate = net.node("gate")
    out = net.node("out")

    net.add_vsrc(vdd, 0, 1.8)
    net.add_vsrc(vin, 0, 0.72)
    net.add_resistor(vin, gate, 100.0)
    net.add_resistor(vdd, out, 10_000.0)
    net.add_capacitor(out, 0, 1.0e-12)

    net.add_ekv_mos(
        out,
        gate,
        0,
        0,
        w=20.0e-6,
        l=0.5e-6,
        kp=1.8e-4,
        vto=0.45,
        lambda_expr=0.05,
        cox=8.5e-3,
        cgso=2.0e-10,
        cgdo=2.0e-10,
        kf=1.0e-24,
        af=1.0,
    )

    pelgrom = zym.PelgromParams()
    cfg = zym.ApproxConfig(max_rel_error=0.05, fold_parallel=True)

    res1 = zym.approx_analog_ic(
        net,
        out,
        0,
        input_source=1,
        spot_freq_hz=1.0e4,
        pelgrom=pelgrom,
        config=cfg,
    )
    assert res1.dc_gain.certified
    assert res1.transfer.certified
    assert res1.dc_gain.active_regime.startswith("mos:")
    assert res1.inoise_psd is not None and res1.inoise_psd.certified
    assert res1.offset_variance is not None and res1.offset_variance.certified
    assert len(res1.dominant_poles) >= 1 and res1.dominant_poles[0].certified

    # `.formula` must belong to the same Context (`ctx`) and compose in `zym.Expr` arithmetic
    probe_sym = ctx.symbol("delta_g")
    combined = res1.dc_gain.formula + probe_sym
    assert isinstance(combined, zym.Expr)
    assert probe_sym.name in [s.name for s in combined.free_symbols]
    assert "\\parallel" in res1.dc_gain.latex or "\\parallel" in res1.transfer.latex
    assert res1.dc_gain._repr_latex_() == f"$${res1.dc_gain.latex}$$"
    assert isinstance(res1.dc_gain.symbol_bindings, dict) and len(res1.dc_gain.symbol_bindings) > 0

    # Borrowed-plan fast path
    dc_plan = net.compile_dc_plan()
    dc_x = dc_plan.solve_single()
    noise_plan = net.compile_noise_plan(out, 0, input_source=1)
    res2 = zym.approx_analog_ic_from_plans(
        net,
        dc_plan,
        dc_x,
        out,
        0,
        noise_plan=noise_plan,
        input_source=1,
        spot_freq_hz=1.0e4,
        pelgrom=pelgrom,
        config=cfg,
    )
    assert res2.dc_gain.certified
    assert abs(res2.dc_gain.approx_value - res1.dc_gain.approx_value) < 1e-12


def test_template2_power_ssa_buck_ccm_and_boost_ccm_dcm():
    # Buck CCM (one-shot & borrowed-plan)
    period = 2.0e-6
    duty = 0.40
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vin = net.node("vin")
    ctrl = net.node("ctrl")
    sw = net.node("sw")
    vout = net.node("vout")

    net.add_vsrc(vin, 0, 24.0)
    net.add_vsrc_waveform(
        ctrl,
        0,
        {
            "type": "pulse",
            "v1": 0.0,
            "v2": 5.0,
            "delay": 0.04 * period,
            "rise": 0.008 * period,
            "fall": 0.008 * period,
            "width": (duty - 0.008) * period,
            "period": period,
        },
    )
    net.add_smooth_switch(vin, sw, ctrl, 0, 0.005, 1.0e6, 2.5, 0.2)
    net.add_diode(0, sw, 1.0e-5, 0.005)
    l_idx = net.add_inductor(sw, vout, 22.0e-6)
    net.add_capacitor(vout, 0, 22.0e-6)
    net.add_resistor(vout, 0, 6.0)

    pss = net.compile_shooting_pss_plan(
        period,
        steps_per_period=128,
        min_edge_steps=4,
        method="trap",
        rannacher_steps=2,
        linear_solver="direct_monodromy",
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
    )
    sol = pss.solve_single()
    assert sol["converged"]

    buck = zym.approx_power_ssa_from_plan(
        net,
        pss,
        sol["traj"],
        vout,
        0,
        inductor_elem=l_idx,
    )
    assert buck.conversion_ratio.active_regime == "power_ccm"
    assert buck.conversion_ratio.certified
    assert abs(buck.conversion_ratio.approx_value - duty) < 1e-6
    assert buck.rhp_zero is None
    assert buck.inductor_ripple.certified
    assert buck.output_ripple.certified
    assert isinstance(buck.conversion_ratio.formula + ctx.symbol("k"), zym.Expr)

    # Boost CCM (+ RHP zero)
    net_b = zym.NonlinearNetlist(ctx)
    vin_b = net_b.node("vin")
    ctrl_b = net_b.node("ctrl")
    sw_b = net_b.node("sw")
    vout_b = net_b.node("vout")
    d_boost = 0.50
    net_b.add_vsrc(vin_b, 0, 12.0)
    net_b.add_vsrc_waveform(
        ctrl_b,
        0,
        {
            "type": "pulse",
            "v1": 0.0,
            "v2": 5.0,
            "delay": 0.04 * period,
            "rise": 0.008 * period,
            "fall": 0.008 * period,
            "width": (d_boost - 0.008) * period,
            "period": period,
        },
    )
    lb_idx = net_b.add_inductor(vin_b, sw_b, 15.0e-6)
    net_b.add_smooth_switch(sw_b, 0, ctrl_b, 0, 0.005, 1.0e6, 2.5, 0.2)
    net_b.add_diode(sw_b, vout_b, 1.0e-5, 0.005)
    net_b.add_capacitor(vout_b, 0, 47.0e-6)
    net_b.add_resistor(vout_b, 0, 12.0)

    boost = zym.approx_power_ssa(
        net_b,
        period,
        vout_b,
        0,
        steps_per_period=128,
        min_edge_steps=4,
        method="trap",
        rannacher_steps=2,
        linear_solver="direct_monodromy",
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        inductor_elem=lb_idx,
    )
    assert boost.conversion_ratio.active_regime == "power_ccm"
    assert boost.conversion_ratio.certified
    assert abs(boost.conversion_ratio.approx_value - 2.0) < 1e-6
    assert boost.rhp_zero is not None and boost.rhp_zero.certified


def test_template3_osc_leeson_and_rf_iip3_and_taylor3():
    ctx = zym.Context()

    # 3A: RLC VdP Oscillator Leeson Phase Noise
    l_val = 2.0e-9
    c_val = 5.0e-12
    r_tank = 1.0e3
    g_neg = 1.02e-3
    alpha3 = 0.04e-3

    net_osc = zym.NonlinearNetlist(ctx)
    vt = net_osc.node("vt")
    net_osc.add_inductor(vt, 0, l_val)
    net_osc.add_capacitor(vt, 0, c_val)
    net_osc.add_resistor(vt, 0, r_tank)

    v0 = ctx.symbol(net_osc.port_symbol_name(0))
    i_neg = -g_neg * v0 + alpha3 * (v0 ** 3)
    net_osc.add_nonlinear_current(vt, 0, [(vt, 0)], i_neg)

    f0_nom = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
    amp0 = math.sqrt((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3)
    harmonics = 5
    k = 2 * harmonics + 1
    x_init = [0.0] * (net_osc.num_unknowns * k)
    x_init[0 * k + 1] = amp0
    x_init[1 * k + 2] = amp0 / (2.0 * math.pi * f0_nom * l_val)

    offsets = np.array([1.0e3, 1.0e4, 1.0e5], dtype=np.float64)
    pnoise_plan = net_osc.compile_autonomous_pnoise_plan(
        f0_nom,
        harmonics,
        phase_unknown=0,
        f0_guess=f0_nom,
        x_init=x_init,
    )
    pnoise_res = pnoise_plan.solve_single([], offsets)

    osc_approx = zym.approx_osc_leeson_from_plan(
        net_osc,
        pnoise_plan,
        pnoise_res,
        tank_p=vt,
        offsets_hz=offsets,
    )
    assert osc_approx.phase_noise.active_regime == "osc_harmonic_lc"
    assert osc_approx.phase_noise.certified
    assert osc_approx.f0.certified
    assert osc_approx.q_loaded.certified
    assert osc_approx.excess_noise_factor.certified

    # 3B: BJT CE Physical sqrt(8) * V_T IIP3 & Taylor3 jet
    vt_val = 0.02585
    r_load = 50.0
    net_rf = zym.NonlinearNetlist(ctx)
    vcc = net_rf.node("vcc")
    vb = net_rf.node("vb")
    vc = net_rf.node("vc")
    net_rf.add_vsrc(vcc, 0, 3.3)
    v_in = net_rf.add_vsrc(vb, 0, 0.72)
    net_rf.add_resistor(vcc, vc, r_load)
    net_rf.add_bjt_ebers_moll(vc, vb, 0, 1.0e-15, 100.0, 1.0, vt_val)

    dc_plan = net_rf.compile_dc_plan()
    dc_x = dc_plan.solve_single()
    i0, g1, g2, g3 = zym.extract_device_taylor3_at_dc(net_rf, 0, dc_x)
    assert abs((g1 / g3) - 6.0 * vt_val * vt_val) / (6.0 * vt_val * vt_val) < 1e-10
    assert i0 > 0.0 and g2 > 0.0

    cfg = zym.ApproxConfig(symbol_level="physical")
    hb_plan = net_rf.compile_two_tone_hb_plan(
        10.0e6,
        11.0e6,
        tone_sources=[(v_in, 1, 0, 2.0e-3), (v_in, 0, 1, 2.0e-3)],
        order=5,
        abs_tol_v=1e-14,
        rel_tol_v=1e-14,
    )
    spec = hb_plan.solve_single()
    rf_res = zym.approx_rf_iip3_from_plan(
        net_rf,
        hb_plan,
        spec,
        vc,
        r_load,
        input_source=v_in,
        drive="direct_voltage",
        r_ref=50.0,
        config=cfg,
    )
    assert rf_res.iip3_v.active_regime == "rf_weak_cubic"
    assert rf_res.iip3_v.certified
    assert rf_res.iip3_dbm.certified
    assert abs(rf_res.iip3_v.approx_value - math.sqrt(8.0) * vt_val) < 1e-9
    assert isinstance(rf_res.iip3_v.formula + ctx.symbol("margin"), zym.Expr)


def test_template2_sepic_4th_order_topology_agnostic():
    period = 5.0e-6
    duty = 0.40
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vin = net.node("vin")
    ctrl = net.node("ctrl")
    sw = net.node("sw")
    d_an = net.node("d_an")
    vout = net.node("vout")

    net.add_vsrc(vin, 0, 12.0)
    net.add_vsrc_waveform(
        ctrl,
        0,
        {
            "type": "pulse",
            "v1": 0.0,
            "v2": 5.0,
            "delay": 0.04 * period,
            "rise": 0.008 * period,
            "fall": 0.008 * period,
            "width": (duty - 0.008) * period,
            "period": period,
        },
    )
    net.add_inductor(vin, sw, 200.0e-6)
    net.add_smooth_switch(sw, 0, ctrl, 0, 5e-3, 1.0e6, 2.5, 0.2)
    net.add_capacitor(sw, d_an, 10.0e-6)
    net.add_inductor(d_an, 0, 200.0e-6)
    net.add_diode(d_an, vout, 5e-3, 0.01)
    net.add_capacitor(vout, 0, 47.0e-6)
    net.add_resistor(vout, 0, 10.0)

    pss = net.compile_shooting_pss_plan(
        period,
        steps_per_period=128,
        min_edge_steps=4,
        method="trap",
        rannacher_steps=2,
        linear_solver="direct_monodromy",
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
    )
    sol = pss.solve_single()
    assert sol["converged"]

    res = zym.approx_power_ssa_from_plan(net, pss, sol["traj"], vout, 0)
    assert res.state_count == 4
    assert res.conversion_ratio.active_regime == "power_ccm"
    assert res.conversion_ratio.certified
    expected_m = duty / (1.0 - duty)
    assert abs((res.conversion_ratio.approx_value - expected_m) / expected_m) < 0.02
    assert len(res.inductor_ripples) == 2
    assert all(rep.certified for _, rep in res.inductor_ripples)
    assert res.rhp_zero is not None and res.rhp_zero.certified
    assert isinstance(res.conversion_ratio.formula + ctx.symbol("m_pad"), zym.Expr)


def test_template4_loop_stability_tian_borrowed_and_one_shot():
    ctx = zym.Context()
    cfg = zym.ApproxConfig(max_err_deg=3.0)
    assert cfg.max_err_deg == 3.0
    cfg.max_err_deg = 2.5
    assert cfg.max_err_deg == 2.5
    cfg.max_err_deg = 3.0

    net = zym.NonlinearNetlist(ctx)
    vdd = net.node("vdd")
    vbias = net.node("vbias")
    inp = net.node("inp")
    inn = net.node("inn")
    tail = net.node("tail")
    d1 = net.node("d1")
    out1 = net.node("out1")
    out = net.node("out")

    net.add_vsrc(vdd, 0, 1.8)
    net.add_vsrc(vbias, 0, 0.68)
    net.add_vsrc(inn, 0, 0.90)
    probe_idx = net.add_vsrc(out, inp, 0.0)

    def add_mos(d, g, s, b, pol, w, l):
        net.add_ekv_mos(
            d,
            g,
            s,
            b,
            w=w,
            l=l,
            kp=1.8e-4,
            vto=0.45,
            lambda_expr=0.05,
            cox=8.5e-3,
            cgso=2.0e-10,
            cgdo=2.0e-10,
            pmos=(pol == "pmos"),
        )

    add_mos(vbias, vbias, 0, 0, "nmos", 20.0e-6, 1.0e-6)
    add_mos(tail, vbias, 0, 0, "nmos", 40.0e-6, 1.0e-6)
    add_mos(d1, inp, tail, 0, "nmos", 30.0e-6, 0.5e-6)
    add_mos(out1, inn, tail, 0, "nmos", 30.0e-6, 0.5e-6)
    add_mos(d1, d1, vdd, vdd, "pmos", 25.0e-6, 0.5e-6)
    add_mos(out1, d1, vdd, vdd, "pmos", 25.0e-6, 0.5e-6)
    add_mos(out, out1, vdd, vdd, "pmos", 120.0e-6, 0.5e-6)
    add_mos(out, vbias, 0, 0, "nmos", 40.0e-6, 1.0e-6)
    net.add_capacitor(out1, out, 10.0e-12)
    net.add_capacitor(out, 0, 2.0e-12)

    res1 = zym.approx_loop_stability(
        net,
        break_elem=probe_idx,
        f_min=1.0,
        f_max=1.0e9,
        config=cfg,
    )
    assert res1.loop_gain.certified
    assert res1.dc_loop_gain.certified
    assert res1.loop_gain.active_regime.startswith("loop_stable")
    assert res1.ugf_hz is not None and res1.ugf_hz.certified
    assert res1.phase_margin_deg is not None and res1.phase_margin_deg.certified
    assert res1.phase_margin_deg.err_deg is not None and res1.phase_margin_deg.err_deg <= 3.0
    assert res1.phase_margin_deg._repr_latex_() == f"$${res1.phase_margin_deg.latex}$$"
    assert isinstance(res1.phase_margin_deg.formula + ctx.symbol("pm_pad"), zym.Expr)

    dc_plan = net.compile_dc_plan()
    dc_x = dc_plan.solve_single()
    res2 = zym.approx_loop_stability_from_plan(
        net,
        dc_plan,
        dc_x,
        break_elem=probe_idx,
        f_min=1.0,
        f_max=1.0e9,
        config=cfg,
    )
    assert res2.loop_gain.certified
    assert res2.phase_margin_deg is not None and res2.phase_margin_deg.certified
    assert abs(res2.phase_margin_deg.approx_value - res1.phase_margin_deg.approx_value) < 1e-9


def test_template5_switched_cap_borrowed_and_one_shot():
    f_clk = 1.0e6
    r_on = 40.0e3
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vin = net.node("vin")
    n_l = net.node("n_l")
    n_r = net.node("n_r")
    n_pl = net.node("n_pl")
    n_pr = net.node("n_pr")
    vsum = net.node("vsum")
    vout = net.node("vout")
    clk1 = net.node("clk1")
    clk2 = net.node("clk2")

    net.add_vsrc_sine(clk1, 0, 0.0, 2.0, f_clk, 0.0, 0.0, 0.0)
    net.add_vsrc_sine(clk2, 0, 0.0, 2.0, f_clk, 0.0, 0.0, 180.0)
    in_src = net.add_vsrc(vin, 0, 0.0)
    for p, n in [(vin, n_l), (n_r, 0), (vout, n_pl), (n_pr, 0)]:
        net.add_smooth_switch(p, n, clk1, 0, r_on, 1.0e9, 0.6, 0.15)
    for p, n in [(n_l, 0), (n_r, vsum), (n_pl, vsum), (n_pr, 0)]:
        net.add_smooth_switch(p, n, clk2, 0, r_on, 1.0e9, 0.6, 0.15)
    net.add_capacitor(n_l, n_r, 1.0e-12)
    net.add_capacitor(n_pl, n_pr, 1.0e-12)
    net.add_capacitor(vsum, vout, 5.0e-12)
    net.add_vcvs(vout, 0, 0, vsum, 1.0e4)
    net.add_resistor(vsum, 0, 1.0e9)
    net.add_resistor(vout, 0, 1.0e9)

    f_grid = [2.0e4, 8.0e4, 2.0e5]
    res1 = zym.approx_switched_cap(
        net,
        in_src,
        vout,
        0,
        f_clk,
        7,
        f_sig_grid=f_grid,
        max_iters=80,
    )
    assert res1.transfer_z.active_regime == "sc_complete_settling"
    assert res1.settling_ratio >= 5.0
    assert res1.transfer_z.certified
    assert res1.dc_gain.certified
    assert res1.eq_resistance is not None and res1.eq_resistance.certified
    assert res1.ktc_noise_var is not None and res1.ktc_noise_var.certified
    assert res1.transfer_z._repr_latex_() == f"$${res1.transfer_z.latex}$$"
    assert isinstance(res1.transfer_z.formula + ctx.symbol("z_pad"), zym.Expr)

    pac_plan = net.compile_hb_pac_plan(
        f_clk,
        7,
        [vout - 1],
        input_source=in_src,
        max_iters=80,
    )
    pnoise_plan = net.compile_hb_pnoise_plan(
        f_clk,
        7,
        vout,
        0,
        input_source=in_src,
        max_iters=80,
    )
    res2 = zym.approx_switched_cap_from_plans(
        net,
        pac_plan,
        in_src,
        vout,
        0,
        f_clk,
        pnoise_plan=pnoise_plan,
        f_sig_grid=f_grid,
    )
    assert res2.transfer_z.certified
    assert res2.ktc_noise_var is not None and res2.ktc_noise_var.certified
    assert abs(res2.ktc_noise_var.approx_value - res1.ktc_noise_var.approx_value) < 1e-18
