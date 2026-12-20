"""End-to-end tests for Batch A2b Symbolic-to-Sizing Reverse Synthesis Engine."""

import math
import sys

import zym


def test_sizing_never_imports_scipy_sympy_mpmath():
    import subprocess

    code = (
        "import sys, zym; "
        "_ = zym.DesignVar('x', 1.0, 2.0, 'log'); "
        "_ = zym.SpecTarget.ge('dc_gain_db', 50.0, 0.25); "
        "_ = zym.SizingConfig(); "
        "assert 'scipy' not in sys.modules; "
        "assert 'sympy' not in sys.modules; "
        "assert 'mpmath' not in sys.modules"
    )
    subprocess.check_call([sys.executable, "-c", code])


def _ekv_card(net, d, g, s, b, w, l, pol="nmos"):
    return net.add_ekv_mos(
        d,
        g,
        s,
        b,
        w=w,
        l=l,
        kp=1.8e-4,
        vto=0.45,
        pmos=(pol == "pmos"),
        lambda_expr=0.05,
        cox=8.5e-3,
        cgso=2.0e-10,
        cgdo=2.0e-10,
        kf=1.0e-24,
        af=1.0,
    )


def test_domain1_miller_opamp_sizing_warm_vs_cold():
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vdd = net.node("vdd")
    vbias = net.node("vbias")
    inp = net.node("inp")
    inn = net.node("inn")
    tail = net.node("tail")
    d1 = net.node("d1")
    out1 = net.node("out1")
    out = net.node("out")

    w_in_sym = ctx.symbol("W_in")
    w_2_sym = ctx.symbol("W_2")
    c_c_sym = ctx.symbol("C_c")
    i_bias_sym = ctx.symbol("I_bias")
    net.add_param("W_in")
    net.add_param("W_2")
    net.add_param("C_c")
    net.add_param("I_bias")

    net.add_vsrc(vdd, 0, 1.8)
    in_src = net.add_vsrc(inp, 0, 0.90)
    net.add_vsrc(inn, 0, 0.90)
    net.add_isrc(vdd, vbias, i_bias_sym)

    d_bias = _ekv_card(net, vbias, vbias, 0, 0, 20.0e-6, 1.0e-6, "nmos")
    net.set_mos_name(d_bias, "mbias")
    d_tail = _ekv_card(net, tail, vbias, 0, 0, 40.0e-6, 1.0e-6, "nmos")
    net.set_mos_name(d_tail, "mtail")
    d_m1 = _ekv_card(net, d1, inp, tail, 0, w_in_sym, 0.5e-6, "nmos")
    net.set_mos_name(d_m1, "m1")
    d_m2 = _ekv_card(net, out1, inn, tail, 0, w_in_sym, 0.5e-6, "nmos")
    net.set_mos_name(d_m2, "m2")
    d_m3 = _ekv_card(net, d1, d1, vdd, vdd, 25.0e-6, 0.5e-6, "pmos")
    net.set_mos_name(d_m3, "m3")
    d_m4 = _ekv_card(net, out1, d1, vdd, vdd, 25.0e-6, 0.5e-6, "pmos")
    net.set_mos_name(d_m4, "m4")
    d_m6 = _ekv_card(net, out, out1, vdd, vdd, w_2_sym, 0.5e-6, "pmos")
    net.set_mos_name(d_m6, "m6")
    d_m7 = _ekv_card(net, out, vbias, 0, 0, 0.8 * w_2_sym, 1.0e-6, "nmos")
    net.set_mos_name(d_m7, "m7")

    net.add_capacitor(out1, out, c_c_sym)
    net.add_capacitor(out, 0, 4.0e-12)

    dc_plan = net.compile_dc_plan()
    ac_adj = dc_plan.compile_dc_ac_adjoint_plan_with_excitation(net, [out], in_src)
    noise_plan = net.compile_noise_plan(out, 0, input_source=in_src)

    design_vars = [
        zym.DesignVar("W_in", 5.0e-6, 400.0e-6, "log"),
        zym.DesignVar("W_2", 20.0e-6, 400.0e-6, "log"),
        zym.DesignVar("C_c", 1.0e-12, 100.0e-12, "log"),
        zym.DesignVar("I_bias", 10.0e-6, 400.0e-6, "log"),
    ]
    specs = [
        zym.SpecTarget.ge("dc_gain_db", 50.0, 0.25),
        zym.SpecTarget.ge("f_ugf", 18.0e6, 2.0e5),
        zym.SpecTarget.ge("pm_deg", 60.0, 0.5),
        zym.SpecTarget.le("inoise_v_rt_hz", 30.0e-9, 1.0e-9),
    ]
    cfg_warm = zym.SizingConfig(use_symbolic_warm_start=True, recertify_final=True)
    res_warm = zym.size_analog_ic_from_plans(
        net,
        dc_plan,
        ac_adj,
        out,
        in_src,
        design_vars,
        specs,
        noise_plan=noise_plan,
        f_noise=1.0e6,
        config=cfg_warm,
    )
    assert res_warm.all_specs_met
    assert len(res_warm.symbolic_trace) >= 1
    assert len(res_warm.final_reports) >= 1 and all(
        r.certified for r in res_warm.final_reports
    )

    cfg_cold = zym.SizingConfig(use_symbolic_warm_start=False, recertify_final=False)
    res_cold = zym.size_analog_ic_from_plans(
        net,
        dc_plan,
        ac_adj,
        out,
        in_src,
        design_vars,
        specs,
        noise_plan=noise_plan,
        f_noise=1.0e6,
        config=cfg_cold,
    )
    assert res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters


def test_domain2_boost_ccm_sizing_and_recertification():
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    t_sym = ctx.symbol("t")
    vin_n = net.node("vin")
    ctrl = net.node("ctrl")
    sw = net.node("sw")
    vout = net.node("vout")

    d_sym = ctx.symbol("D")
    l_sym = ctx.symbol("L")
    c_sym = ctx.symbol("C")
    net.add_param("D")
    net.add_param("L")
    net.add_param("C")

    period = 5.0e-6
    f_sw = 1.0 / period
    v_in = 12.0
    net.add_vsrc(vin_n, 0, v_in)

    phase = (2.0 * math.pi / period) * t_sym
    thresh = math.pi * d_sym
    gate = 5.0 * 0.5 * (zym.tanh(10.0 * (zym.cos(phase) - zym.cos(thresh))) + 1.0)
    net.add_vsrc_waveform(ctrl, 0, {"type": "expr", "expr": gate})

    l_idx = net.add_inductor(vin_n, sw, l_sym)
    net.add_smooth_switch(sw, 0, ctrl, 0, 0.05, 5.0e5, 2.5, 0.6)
    net.add_diode(sw, vout, 1e-5, 0.025)
    net.add_capacitor(vout, 0, c_sym)
    net.add_resistor(vout, 0, 15.0)

    plan = net.compile_shooting_pss_plan(
        period,
        steps_per_period=256,
        method="bdf2",
        rannacher_steps=2,
        pre_shoot_cycles=2,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
    )
    design_vars = [
        zym.DesignVar("D", 0.15, 0.75, "logit"),
        zym.DesignVar("L", 10.0e-6, 400.0e-6, "log"),
        zym.DesignVar("C", 10.0e-6, 400.0e-6, "log"),
    ]
    specs = [
        zym.SpecTarget.eq("v_out", 24.0, 0.25),
        zym.SpecTarget.le("delta_il", 0.80, 0.04),
        zym.SpecTarget.le("delta_vo", 0.08, 0.005),
    ]
    cfg = zym.SizingConfig(use_symbolic_warm_start=True, recertify_final=True)
    res = zym.size_power_converter_from_plan(
        net,
        plan,
        v_in,
        vout,
        f_sw,
        design_vars,
        specs,
        inductor_elem_idx=l_idx,
        duty_param_name="D",
        config=cfg,
    )
    assert res.all_specs_met
    assert res.opt_params["D"] > 0.45 and res.opt_params["D"] < 0.60
    assert len(res.symbolic_trace) >= 1
    assert len(res.final_reports) >= 3 and all(
        r.certified and r.active_regime == "power_ccm" for r in res.final_reports
    )


def test_domain3_lc_vco_and_degenerated_lna_sizing():
    # 3A: LC VCO
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    vt = net.node("vt")
    l_sym = ctx.symbol("L_tank")
    c_sym = ctx.symbol("C_tank")
    g_sym = ctx.symbol("g_neg")
    net.add_param("L_tank")
    net.add_param("C_tank")
    net.add_param("g_neg")

    net.add_inductor(vt, 0, l_sym)
    net.add_capacitor(vt, 0, c_sym)
    net.add_resistor(vt, 0, 1.0e3)
    v0 = ctx.symbol(zym.NonlinearNetlist.port_symbol_name(0))
    net.add_nonlinear_current(
        vt, 0, [(vt, 0)], -g_sym * v0 + 0.5e-3 * (v0 ** 3)
    )

    l_nom = 2.5e-9
    c_nom = 4.0e-12
    f0_nom = 1.0 / (2.0 * math.pi * math.sqrt(l_nom * c_nom))
    g_nom = 1.8e-3
    amp0 = math.sqrt((4.0 / 3.0) * (g_nom - 1.0e-3) / 0.5e-3)
    harmonics = 5
    k = 2 * harmonics + 1
    # Unknown order: vt node = 0, inductor branch = 1
    x_init = [0.0] * (2 * k)
    x_init[1] = amp0
    x_init[k + 2] = amp0 / (2.0 * math.pi * f0_nom * l_nom)

    pnoise_plan = net.compile_autonomous_pnoise_plan(
        f0_nom,
        harmonics,
        phase_unknown=0,
        f0_guess=f0_nom,
        x_init=x_init,
    )
    res_osc = zym.size_osc_leeson_from_plan(
        net,
        pnoise_plan,
        vt,
        2.0e9,
        1.0e5,
        [
            zym.DesignVar("L_tank", 1.0e-9, 6.0e-9, "log"),
            zym.DesignVar("C_tank", 1.0e-12, 12.0e-12, "log"),
            zym.DesignVar("g_neg", 1.15e-3, 4.0e-3, "log"),
        ],
        [
            zym.SpecTarget.eq("f_osc", 2.0e9, 2.0e6),
            zym.SpecTarget.le("phase_noise_dbc", -122.0, 0.25),
        ],
    )
    assert res_osc.all_specs_met
    assert len(res_osc.symbolic_trace) >= 1
    assert len(res_osc.final_reports) >= 2 and all(
        r.certified for r in res_osc.final_reports
    )

    # 3B: Degenerated EKV LNA
    ctx_rf = zym.Context()
    net_rf = zym.NonlinearNetlist(ctx_rf)
    vdd = net_rf.node("vdd")
    vin = net_rf.node("vin")
    gate = net_rf.node("gate")
    src_n = net_rf.node("src_n")
    out = net_rf.node("out")

    r_sym = ctx_rf.symbol("R_deg")
    v_sym = ctx_rf.symbol("V_bias")
    w_sym = ctx_rf.symbol("W_lna")
    net_rf.add_param("R_deg")
    net_rf.add_param("V_bias")
    net_rf.add_param("W_lna")

    r_s = 50.0
    r_load = 500.0
    net_rf.add_vsrc(vdd, 0, 1.8)
    rf_src = net_rf.add_vsrc(vin, 0, v_sym)
    net_rf.add_resistor(vin, gate, r_s)
    net_rf.add_resistor(vdd, out, r_load)
    net_rf.add_resistor(src_n, 0, r_sym)
    net_rf.add_ekv_mos(
        out,
        gate,
        src_n,
        src_n,
        w=w_sym,
        l=0.5e-6,
        kp=2.0e-4,
        vto=0.45,
        pmos=False,
        lambda_expr=0.02,
    )
    v_tone = 5.0e-3
    pin_dbm = 10.0 * math.log10(((v_tone / 2.0) ** 2 / (2.0 * r_s)) * 1000.0)
    hb2_plan = net_rf.compile_two_tone_hb_plan(
        100.0e6,
        101.0e6,
        truncation="diamond",
        order=5,
        tone_sources=[(rf_src, 1, 0, v_tone, 0.0), (rf_src, 0, 1, v_tone, 0.0)],
        abs_tol_v=1e-13,
        rel_tol_v=1e-13,
    )
    dc_rf = net_rf.compile_dc_plan()
    res_rf = zym.size_rf_iip3_from_plan(
        net_rf,
        hb2_plan,
        out,
        rf_src,
        out - 1,
        r_load,
        pin_dbm,
        [
            zym.DesignVar("R_deg", 50.0, 180.0, "log"),
            zym.DesignVar("V_bias", 0.75, 1.05, "linear"),
            zym.DesignVar("W_lna", 25.0e-6, 80.0e-6, "log"),
        ],
        [
            zym.SpecTarget.ge("gain_db", 3.0, 0.25),
            zym.SpecTarget.ge("iip3_dbm", 10.0, 0.25),
        ],
        dc_plan=dc_rf,
        drive="series_matched",
        r_ref=r_s,
    )
    assert res_rf.all_specs_met
    assert len(res_rf.final_reports) >= 2 and all(
        r.certified and r.active_regime == "rf_weak_cubic" for r in res_rf.final_reports
    )
