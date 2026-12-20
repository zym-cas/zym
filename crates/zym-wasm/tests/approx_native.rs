//! Native parity tests for Batch A1 + A2a `zym-wasm` approximation APIs
//! (`camelCase` getters/setters, non-consuming handles, `circuit-lite` clean).

use std::f64::consts::TAU;

use wasm_bindgen::JsError;
use zym_circuit::approx::{
    AnalogIcRequest, AnalogIcSizingRequest, DesignVar, LoopStabilityRequest, OscLeesonRequest,
    OscSizingRequest, PelgromParams, PowerSizingRequest, PowerSsaRequest, RfDriveConvention,
    RfIip3Request, RfIip3SizingRequest, SpecTarget, SwitchedCapRequest, SymbolLevel, VarScale,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, DcSolveConfig, EkvMosValues,
    ElemValue, HbConfig, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, MosPolarity,
    NoiseConfig, NoisePlan, NonlinearDcPlan, ShootingLinearSolver, ShootingPssConfig,
    ShootingPssPlan, SimdMode, TransientMethod, TwoToneHbConfig, TwoToneHbPlan, TwoToneSource,
    TwoToneTruncation, GND,
};
use zym_core::RegionKind;
use zym_wasm::{
    approx_analog_ic_from_plans_native, approx_analog_ic_native,
    approx_loop_stability_from_plan_native, approx_loop_stability_native,
    approx_osc_leeson_from_plan_native, approx_power_ssa_from_plan_native,
    approx_rf_iip3_from_plan_native, approx_switched_cap_from_plans_native,
    approx_switched_cap_native, extract_device_taylor3_at_dc_native,
    size_analog_ic_from_plans_native, size_osc_leeson_from_plan_native,
    size_power_converter_from_plan_native, size_rf_iip3_from_plan_native, ZymApproxConfig,
    ZymAutonomousPnoisePlan, ZymContext, ZymCoupledDcAcAdjointPlan, ZymDesignVar, ZymHbPacPlan,
    ZymHbPnoisePlan, ZymNoisePlan, ZymNonlinearDcPlan, ZymNonlinearNetlist, ZymPelgromParams,
    ZymShootingPssPlan, ZymSizingConfig, ZymSpecTarget, ZymTwoToneHbPlan,
};

fn ok<T>(r: Result<T, JsError>) -> T {
    match r {
        Ok(v) => v,
        Err(_) => panic!("unexpected JsError (native builds cannot format it)"),
    }
}

#[test]
fn wasm_config_and_pelgrom_getters_setters() {
    let mut cfg = ZymApproxConfig::new();
    assert!((cfg.max_rel_error() - 0.05).abs() < 1e-12);
    assert_eq!(cfg.max_err_db(), Some(0.5));
    assert_eq!(cfg.max_err_deg(), Some(3.0));
    assert_eq!(cfg.symbol_level(), "small_signal");
    assert!(cfg.fold_parallel());
    cfg.set_max_rel_error(0.03);
    cfg.set_max_err_deg(Some(2.5));
    cfg.set_fold_parallel(false);
    ok(cfg.set_symbol_level("physical"));
    assert!((cfg.max_rel_error() - 0.03).abs() < 1e-12);
    assert_eq!(cfg.max_err_deg(), Some(2.5));
    assert!(!cfg.fold_parallel());
    assert_eq!(cfg.symbol_level(), "physical");

    let mut pel = ZymPelgromParams::new(None, None, None, None);
    assert!((pel.a_vt_n() - 5.0e-9).abs() < 1e-18);
    pel.set_a_vt_n(6.0e-9);
    assert!((pel.a_vt_n() - 6.0e-9).abs() < 1e-18);
}

#[test]
fn wasm_approx_templates_non_consuming_handles_and_arena_binding() {
    let ctx = ZymContext::new(None);
    let delta = ok(ctx.symbol("delta"));

    // Template ①: Common-source EKV + Pelgrom mismatch + non-consuming handle reuse
    let mut wn_ic = ZymNonlinearNetlist::new(&ctx);
    let (vdd, vin, gate, out) = {
        let net = wn_ic.net_mut_native();
        let vdd = net.node("vdd");
        let vin = net.node("vin");
        let gate = net.node("gate");
        let out = net.node("out");
        net.add_vsrc(vdd, GND, 1.8);
        net.add_vsrc(vin, GND, 0.72);
        net.add_resistor(vin, gate, 100.0);
        net.add_resistor(vdd, out, 10_000.0);
        net.add_capacitor(out, GND, 1.0e-12);
        let mut m1 = EkvMosValues::with_geometry(20.0e-6, 0.5e-6, 1.8e-4, 0.45);
        m1.polarity = MosPolarity::Nmos;
        m1.lambda = ElemValue::Numeric(0.05);
        m1.cox = ElemValue::Numeric(8.5e-3);
        m1.kf = ElemValue::Numeric(1.0e-24);
        m1.af = ElemValue::Numeric(1.0);
        net.add_ekv_mos_values(out, gate, GND, GND, &m1).unwrap();
        (vdd, vin, gate, out)
    };
    let _ = (vdd, vin, gate);
    let mut req_ic = AnalogIcRequest::new(out, GND, &[]);
    req_ic.input_source = Some(1);
    req_ic.spot_freq_hz = 1.0e4;
    req_ic.pelgrom = Some(PelgromParams::default());

    let res_ic = ok(approx_analog_ic_native(&wn_ic, &req_ic));
    // Non-consuming getters: calling getters twice leaves report & formulas intact.
    let dc1 = res_ic.dc_gain();
    let dc2 = res_ic.dc_gain();
    assert!(dc1.certified());
    assert_eq!(dc1.latex(), dc2.latex());
    assert!(dc1.latex().contains("\\parallel") || res_ic.transfer().latex().contains("\\parallel"));
    assert!(dc1.active_regime().starts_with("mos:"));
    assert!(!dc1.symbol_bindings_native().is_empty());

    let f_ic = dc1.formula();
    let sum_ic = ok(f_ic.add(&delta));
    assert!(ok(sum_ic.to_infix(Some(true), None)).contains("delta"));
    assert!(!res_ic.dominant_poles_native().is_empty());
    assert!(res_ic.inoise_psd().unwrap().certified());
    assert!(res_ic.offset_variance().unwrap().certified());

    // Borrowed-plan fast path on Template ①
    let dc_plan =
        ZymNonlinearDcPlan::from_raw_native(NonlinearDcPlan::compile(wn_ic.net_native()).unwrap());
    let dc_x = dc_plan
        .plan_native()
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(1);
    let noise_plan =
        ZymNoisePlan::from_raw_native(NoisePlan::compile(wn_ic.net_native(), ncfg).unwrap());
    let res_ic_fast = ok(approx_analog_ic_from_plans_native(
        &wn_ic,
        &dc_plan,
        &dc_x,
        Some(&noise_plan),
        &req_ic,
    ));
    assert!(res_ic_fast.dc_gain().certified());

    // Template ②: Buck CCM
    let period = 2.0e-6;
    let duty = 0.40;
    let mut wn_pwr = ZymNonlinearNetlist::new(&ctx);
    let (vout_pwr, l_idx_pwr) = {
        let net = wn_pwr.net_mut_native();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin_n, GND, 24.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (duty - 0.008) * period,
            period,
        );
        net.add_smooth_switch(
            vin_n,
            sw,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(GND, sw, ElemValue::Numeric(1e-5), ElemValue::Numeric(0.005))
            .unwrap();
        let l_idx = net.add_inductor(sw, vout, 22.0e-6);
        net.add_capacitor(vout, GND, 22.0e-6);
        net.add_resistor(vout, GND, 6.0);
        (vout, l_idx)
    };
    let mut pss_cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(64)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    pss_cfg.abs_tol_v = 1e-11;
    pss_cfg.rel_tol_v = 1e-11;
    let pss_plan = ZymShootingPssPlan::from_raw_native(
        ShootingPssPlan::compile(wn_pwr.net_native(), &pss_cfg).unwrap(),
    );
    let (traj, pss_res) = pss_plan.plan_native().solve_single(&[]).unwrap();
    assert!(pss_res.converged);
    let mut req_pwr = PowerSsaRequest::new(vout_pwr, GND, &[]);
    req_pwr.inductor_elem = Some(l_idx_pwr);
    let res_pwr = ok(approx_power_ssa_from_plan_native(
        &wn_pwr, &pss_plan, &traj, &req_pwr,
    ));
    assert_eq!(res_pwr.conversion_ratio().active_regime(), "power_ccm");
    assert!(res_pwr.conversion_ratio().certified());
    assert!((res_pwr.conversion_ratio().approx_value() - duty).abs() < 1e-6);
    assert!(res_pwr.inductor_ripple().certified());
    assert!(res_pwr.output_ripple().certified());

    // Template ③A: RLC VdP Oscillator Leeson
    let mut wn_osc = ZymNonlinearNetlist::new(&ctx);
    let (vt, osc_plan, osc_res, offsets) = {
        let l_val = 2.0e-9;
        let c_val = 5.0e-12;
        let r_tank = 1.0e3;
        let g_neg = 1.02e-3_f64;
        let alpha3 = 0.04e-3_f64;
        let net = wn_osc.net_mut_native();
        let vt = net.node("vt");
        net.add_inductor(vt, GND, l_val);
        net.add_capacitor(vt, GND, c_val);
        net.add_resistor(vt, GND, r_tank);
        let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
        let neg_g = net
            .arena()
            .rat(RegionKind::Base, -(g_neg * 1e6).round() as i64, 1_000_000);
        let al = net
            .arena()
            .rat(RegionKind::Base, (alpha3 * 1e6).round() as i64, 1_000_000);
        let lin_t = net.arena().mul(RegionKind::Base, &[neg_g, v0]);
        let v3 = net
            .arena()
            .pow(RegionKind::Base, v0, net.arena().int(RegionKind::Base, 3));
        let cub_t = net.arena().mul(RegionKind::Base, &[al, v3]);
        let i_neg = net.arena().add(RegionKind::Base, &[lin_t, cub_t]);
        net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);
        let f0_nom = 1.0 / (TAU * (l_val * c_val).sqrt());
        let amp0 = ((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3).sqrt();
        let v_unk = net.net().node_unknown(vt).unwrap();
        let harmonics = 5usize;
        let k = 2 * harmonics + 1;
        let mut pcfg =
            AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
        let mut x_init = vec![0.0; net.unknowns() * k];
        x_init[v_unk * k + 1] = amp0;
        let l_br = usize::from(v_unk == 0);
        x_init[l_br * k + 2] = amp0 / (TAU * f0_nom * l_val);
        pcfg.auto.startup = AutoStartup::Guess {
            f0_hz: f0_nom,
            x_init,
        };
        let plan = AutonomousPnoisePlan::compile(net, &pcfg).unwrap();
        let offsets = [1.0e3, 1.0e4, 1.0e5];
        let pres = plan.solve_single(&[], &offsets).unwrap();
        (
            vt,
            ZymAutonomousPnoisePlan::from_raw_native(plan),
            pres,
            offsets,
        )
    };
    let mut req_osc = OscLeesonRequest::new(&offsets, &[]);
    req_osc.tank_p = Some(vt);
    let res_osc = ok(approx_osc_leeson_from_plan_native(
        &wn_osc, &osc_plan, &osc_res, &req_osc,
    ));
    assert_eq!(res_osc.phase_noise().active_regime(), "osc_harmonic_lc");
    assert!(res_osc.phase_noise().certified());
    assert!(res_osc.f0().certified());
    assert!(res_osc.q_loaded().certified());

    // Template ③B: BJT CE Physical + 3-Jet Taylor
    let vt_val = 0.02585;
    let r_load = 50.0;
    let mut wn_rf = ZymNonlinearNetlist::new(&ctx);
    let (vc, v_in) = {
        let net = wn_rf.net_mut_native();
        let vcc = net.node("vcc");
        let vb = net.node("vb");
        let vc = net.node("vc");
        net.add_vsrc(vcc, GND, 3.3);
        let v_in = net.add_vsrc(vb, GND, 0.72);
        net.add_resistor(vcc, vc, r_load);
        net.add_bjt_ebers_moll(vc, vb, GND, 1e-15, 100.0, 1.0, vt_val)
            .unwrap();
        (vc, v_in)
    };
    let dc_rf = NonlinearDcPlan::compile(wn_rf.net_native()).unwrap();
    let dc_x_rf = dc_rf
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let jet = ok(extract_device_taylor3_at_dc_native(
        &wn_rf,
        0,
        &dc_x_rf,
        &[],
        0,
    ));
    assert!((jet[1] / jet[3] - 6.0 * vt_val * vt_val).abs() < 1e-10);

    let mut hb_cfg = TwoToneHbConfig::new(10.0e6, 11.0e6, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(v_in, 1, 0, 2.0e-3),
            TwoToneSource::cos(v_in, 0, 1, 2.0e-3),
        ]);
    hb_cfg.abs_tol_v = 1e-14;
    hb_cfg.rel_tol_v = 1e-14;
    let hb_plan = ZymTwoToneHbPlan::from_raw_native(
        TwoToneHbPlan::compile(wn_rf.net_native(), &hb_cfg).unwrap(),
    );
    let spec = hb_plan.plan_native().solve_single(&[]).unwrap();
    let mut req_rf = RfIip3Request::new(
        vc,
        r_load,
        RfDriveConvention::DirectVoltage { r_ref: 50.0 },
        &[],
    );
    req_rf.input_source = Some(v_in);
    req_rf.config.symbol_level = SymbolLevel::Physical;
    let res_rf = ok(approx_rf_iip3_from_plan_native(
        &wn_rf, &hb_plan, &spec, &req_rf,
    ));
    assert_eq!(res_rf.iip3_v().active_regime(), "rf_weak_cubic");
    assert!(res_rf.iip3_v().certified());
    assert!(res_rf.iip3_dbm().certified());
    assert!((res_rf.iip3_v().approx_value() - 8.0_f64.sqrt() * vt_val).abs() < 1e-9);
}

#[test]
fn wasm_a2a_sepic_tian_loop_stability_and_switched_cap_native() {
    let ctx = ZymContext::new(None);
    let delta = ok(ctx.symbol("delta"));

    // 1. Topology-agnostic 4th-order SEPIC CCM SSA
    let period = 5.0e-6;
    let duty = 0.40;
    let mut wn_sepic = ZymNonlinearNetlist::new(&ctx);
    let vout_sepic = {
        let net = wn_sepic.net_mut_native();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let d_an = net.node("d_an");
        let vout = net.node("vout");
        net.add_vsrc(vin_n, GND, 12.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (duty - 0.008) * period,
            period,
        );
        net.add_inductor(vin_n, sw, 200.0e-6);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_capacitor(sw, d_an, 10.0e-6);
        net.add_inductor(d_an, GND, 200.0e-6);
        net.add_diode(
            d_an,
            vout,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(0.01),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47.0e-6);
        net.add_resistor(vout, GND, 10.0);
        vout
    };
    let mut sepic_cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    sepic_cfg.abs_tol_v = 1e-11;
    sepic_cfg.rel_tol_v = 1e-11;
    let sepic_plan = ZymShootingPssPlan::from_raw_native(
        ShootingPssPlan::compile(wn_sepic.net_native(), &sepic_cfg).unwrap(),
    );
    let (sepic_traj, sepic_pss) = sepic_plan.plan_native().solve_single(&[]).unwrap();
    assert!(sepic_pss.converged);
    let req_sepic = PowerSsaRequest::new(vout_sepic, GND, &[]);
    let res_sepic = ok(approx_power_ssa_from_plan_native(
        &wn_sepic,
        &sepic_plan,
        &sepic_traj,
        &req_sepic,
    ));
    assert_eq!(res_sepic.state_count(), 4);
    assert_eq!(res_sepic.inductor_ripples_native().len(), 2);
    assert!(res_sepic.conversion_ratio().certified());
    assert!(res_sepic.rhp_zero().unwrap().certified());
    let f_sepic = res_sepic.conversion_ratio().formula();
    assert!(ok(ok(f_sepic.add(&delta)).to_infix(Some(true), None)).contains("delta"));

    // 2. Template ④: Feedback 2-stage Miller op-amp (one-shot + borrowed-plan)
    let mut wn_loop = ZymNonlinearNetlist::new(&ctx);
    let probe_idx = {
        let net = wn_loop.net_mut_native();
        let vdd = net.node("vdd");
        let vbias = net.node("vbias");
        let inp = net.node("inp");
        let inn = net.node("inn");
        let tail = net.node("tail");
        let d1 = net.node("d1");
        let out1 = net.node("out1");
        let out = net.node("out");
        net.add_vsrc(vdd, GND, 1.8);
        net.add_vsrc(vbias, GND, 0.68);
        net.add_vsrc(inn, GND, 0.90);
        let probe_idx = net.add_vsrc(out, inp, 0.0);
        let card = |pol: MosPolarity, w: f64, l: f64| {
            let mut m = EkvMosValues::with_geometry(w, l, 1.8e-4, 0.45);
            m.polarity = pol;
            m.lambda = ElemValue::Numeric(0.05);
            m.cox = ElemValue::Numeric(8.5e-3);
            m.cgso = ElemValue::Numeric(2.0e-10);
            m.cgdo = ElemValue::Numeric(2.0e-10);
            m
        };
        net.add_ekv_mos_values(
            vbias,
            vbias,
            GND,
            GND,
            &card(MosPolarity::Nmos, 20e-6, 1e-6),
        )
        .unwrap();
        net.add_ekv_mos_values(tail, vbias, GND, GND, &card(MosPolarity::Nmos, 40e-6, 1e-6))
            .unwrap();
        let m_in = card(MosPolarity::Nmos, 30e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
        net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
        let m_load = card(MosPolarity::Pmos, 25e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
        net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
        net.add_ekv_mos_values(
            out,
            out1,
            vdd,
            vdd,
            &card(MosPolarity::Pmos, 120e-6, 0.5e-6),
        )
        .unwrap();
        net.add_ekv_mos_values(out, vbias, GND, GND, &card(MosPolarity::Nmos, 40e-6, 1e-6))
            .unwrap();
        net.add_capacitor(out1, out, 10.0e-12);
        net.add_capacitor(out, GND, 2.0e-12);
        probe_idx
    };
    let mut req_loop = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req_loop.f_min = 1.0;
    req_loop.f_max = 1.0e9;

    let res_loop_1 = ok(approx_loop_stability_native(&wn_loop, &req_loop));
    assert!(res_loop_1.loop_gain().certified());
    let pm1 = res_loop_1.phase_margin_deg().unwrap();
    let pm2 = res_loop_1.phase_margin_deg().unwrap();
    assert!(pm1.certified());
    assert_eq!(pm1.latex(), pm2.latex());
    assert!(pm1.err_deg().unwrap() <= 3.0);
    assert!(res_loop_1
        .loop_gain()
        .active_regime()
        .starts_with("loop_stable"));
    assert!(ok(ok(pm1.formula().add(&delta)).to_infix(Some(true), None)).contains("delta"));

    let loop_dc_plan = ZymNonlinearDcPlan::from_raw_native(
        NonlinearDcPlan::compile(wn_loop.net_native()).unwrap(),
    );
    let loop_dc_x = loop_dc_plan
        .plan_native()
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let res_loop_fast = ok(approx_loop_stability_from_plan_native(
        &wn_loop,
        &loop_dc_plan,
        &loop_dc_x,
        &req_loop,
    ));
    assert!(res_loop_fast.loop_gain().certified());
    assert!(res_loop_fast.ugf_hz().unwrap().certified());
    assert!(res_loop_fast.phase_margin_deg().unwrap().certified());

    // 3. Template ⑤: Switched-Capacitor 1st-Order LPF (H = 7, one-shot + borrowed-plans)
    let f_clk = 1.0e6;
    let mut wn_sc = ZymNonlinearNetlist::new(&ctx);
    let (in_src, vout_sc, u_out) = {
        let r_on = 40.0e3;
        let net = wn_sc.net_mut_native();
        let vin = net.node("vin");
        let n_l = net.node("n_l");
        let n_r = net.node("n_r");
        let n_pl = net.node("n_pl");
        let n_pr = net.node("n_pr");
        let vsum = net.node("vsum");
        let vout = net.node("vout");
        let clk1 = net.node("clk1");
        let clk2 = net.node("clk2");
        net.add_vsrc_sine(clk1, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 0.0);
        net.add_vsrc_sine(clk2, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 180.0);
        let in_src = net.add_vsrc(vin, GND, 0.0);
        for (p, n) in [(vin, n_l), (n_r, GND), (vout, n_pl), (n_pr, GND)] {
            net.add_smooth_switch(
                p,
                n,
                clk1,
                GND,
                ElemValue::Numeric(r_on),
                ElemValue::Numeric(1.0e9),
                ElemValue::Numeric(0.6),
                ElemValue::Numeric(0.15),
            )
            .unwrap();
        }
        for (p, n) in [(n_l, GND), (n_r, vsum), (n_pl, vsum), (n_pr, GND)] {
            net.add_smooth_switch(
                p,
                n,
                clk2,
                GND,
                ElemValue::Numeric(r_on),
                ElemValue::Numeric(1.0e9),
                ElemValue::Numeric(0.6),
                ElemValue::Numeric(0.15),
            )
            .unwrap();
        }
        net.add_capacitor(n_l, n_r, 1.0e-12);
        net.add_capacitor(n_pl, n_pr, 1.0e-12);
        net.add_capacitor(vsum, vout, 5.0e-12);
        net.add_vcvs(vout, GND, GND, vsum, 1.0e4);
        net.add_resistor(vsum, GND, 1.0e9);
        net.add_resistor(vout, GND, 1.0e9);
        let u_out = net.net().node_unknown(vout).unwrap();
        (in_src, vout, u_out)
    };
    let mut hb_cfg = HbConfig::new(f_clk, 7);
    hb_cfg.max_iters = 80;
    let mut req_sc = SwitchedCapRequest::new(in_src, vout_sc, GND, f_clk, &[]);
    req_sc.f_sig_grid = vec![2.0e4, 8.0e4, 2.0e5];

    let res_sc_1 = ok(approx_switched_cap_native(&wn_sc, &hb_cfg, &req_sc));
    assert!(res_sc_1.transfer_z().certified());
    assert!(res_sc_1.ktc_noise_var().unwrap().certified());
    assert!(res_sc_1.settling_ratio() >= 5.0);
    assert_eq!(
        res_sc_1.transfer_z().active_regime(),
        "sc_complete_settling"
    );

    let pac_plan = ZymHbPacPlan::from_raw_native(
        HbPacPlan::compile(
            wn_sc.net_native(),
            &HbPacConfig {
                hb: hb_cfg.clone(),
                input_source: Some(in_src),
                input_sideband: 0,
                probes: vec![u_out],
            },
        )
        .unwrap(),
    );
    let mut pn_cfg = HbPnoiseConfig::new(f_clk, 7, vout_sc, GND);
    pn_cfg.hb = hb_cfg;
    pn_cfg.input_source = Some(in_src);
    let pnoise_plan = ZymHbPnoisePlan::from_raw_native(
        HbPnoisePlan::compile(wn_sc.net_native(), &pn_cfg).unwrap(),
    );

    let res_sc_fast = ok(approx_switched_cap_from_plans_native(
        &wn_sc,
        &pac_plan,
        Some(&pnoise_plan),
        &req_sc,
    ));
    assert!(res_sc_fast.transfer_z().certified());
    assert!(res_sc_fast.eq_resistance().unwrap().certified());
    assert!(res_sc_fast.ktc_noise_var().unwrap().certified());
    assert!(
        ok(ok(res_sc_fast.transfer_z().formula().add(&delta)).to_infix(Some(true), None))
            .contains("delta")
    );
}

#[test]
fn wasm_a2b_sizing_all_three_domains_and_camel_case_getters_native() {
    let mut dv = ok(ZymDesignVar::new(
        "W_in".into(),
        10.0e-6,
        120.0e-6,
        Some("log".into()),
        None,
    ));
    assert_eq!(dv.name(), "W_in");
    assert_eq!(dv.scale(), "log");
    dv.set_lb(20.0e-6);
    assert!((dv.lb() - 20.0e-6).abs() < 1e-18);

    let sp = ZymSpecTarget::ge("dc_gain_db".into(), 6.0, Some(0.25), None);
    assert_eq!(sp.metric(), "dc_gain_db");
    assert_eq!(sp.sense(), "ge");

    let mut scfg = ZymSizingConfig::new();
    assert!(scfg.use_symbolic_warm_start());
    scfg.set_max_iters(25);
    assert_eq!(scfg.max_iters(), 25);

    let ctx = ZymContext::new(None);
    let pad = ok(ctx.symbol("wasm_size_pad"));

    // 1. Domain 1: EKV common-source sizing
    let mut wn_ic = ZymNonlinearNetlist::new(&ctx);
    let (in_ic, out_ic) = {
        let net = wn_ic.net_mut_native();
        let vdd = net.node("vdd");
        let vin = net.node("vin");
        let gate = net.node("gate");
        let out = net.node("out");
        let w_sym = net.param("W_in");
        let c_sym = net.param("C_l");
        net.add_vsrc(vdd, GND, 1.8);
        let in_src = net.add_vsrc(vin, GND, 0.72);
        net.add_resistor(vin, gate, 100.0);
        net.add_resistor(vdd, out, 2_000.0);
        net.add_capacitor(out, GND, ElemValue::Sym(c_sym));
        let mut m1 = EkvMosValues::with_geometry(20.0e-6, 0.5e-6, 1.8e-4, 0.45);
        m1.w = ElemValue::Sym(w_sym);
        m1.polarity = MosPolarity::Nmos;
        m1.lambda = ElemValue::Numeric(0.05);
        m1.cox = ElemValue::Numeric(8.5e-3);
        net.add_ekv_mos_values(out, gate, GND, GND, &m1).unwrap();
        (in_src, out)
    };
    let dc_ic =
        ZymNonlinearDcPlan::from_raw_native(NonlinearDcPlan::compile(wn_ic.net_native()).unwrap());
    let ac_ic = ZymCoupledDcAcAdjointPlan::from_raw_native(
        dc_ic
            .plan_native()
            .compile_dc_ac_adjoint_plan_with_excitation(wn_ic.net_native(), &[out_ic], Some(in_ic))
            .unwrap(),
    );
    let mut ncfg = NoiseConfig::new(out_ic, GND);
    ncfg.input_source = Some(in_ic);
    let noise_ic =
        ZymNoisePlan::from_raw_native(NoisePlan::compile(wn_ic.net_native(), ncfg).unwrap());
    let mut req_ic = AnalogIcSizingRequest::new(
        out_ic,
        GND,
        in_ic,
        vec![
            DesignVar::new("W_in", 20.0e-6, 120.0e-6, VarScale::Log),
            DesignVar::new("C_l", 0.5e-12, 8.0e-12, VarScale::Log),
        ],
        vec![
            SpecTarget::ge("dc_gain_db", 6.0, 0.25),
            SpecTarget::ge("f_ugf", 25.0e6, 5.0e5),
        ],
        &[],
    );
    req_ic.f_noise = Some(1.0e5);
    req_ic.config.max_iters = 25;
    let res_ic = ok(size_analog_ic_from_plans_native(
        &wn_ic,
        &dc_ic,
        &ac_ic,
        Some(&noise_ic),
        &req_ic,
    ));
    assert!(res_ic.all_specs_met());
    assert!(!res_ic.opt_params_native().is_empty());
    let reports_ic = res_ic.final_reports_native();
    assert!(!reports_ic.is_empty() && reports_ic.iter().all(|r| r.certified()));
    assert!(
        ok(ok(reports_ic[0].formula().add(&pad)).to_infix(Some(true), None))
            .contains("wasm_size_pad")
    );

    // 2. Domain 2: Boost CCM sizing
    let mut wn_pwr = ZymNonlinearNetlist::new(&ctx);
    let period = 5.0e-6;
    let (out_pwr, l_pwr) = {
        let net = wn_pwr.net_mut_native();
        let t_sym = net.time_symbol_id();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        let d_sym = net.param("D");
        let l_sym = net.param("L");
        let c_sym = net.param("C");
        net.add_vsrc(vin_n, GND, 12.0);
        let w = net.real_expr(TAU / period).unwrap();
        let pi = net.real_expr(std::f64::consts::PI).unwrap();
        let k = net.real_expr(10.0).unwrap();
        let half = net.real_expr(0.5).unwrap();
        let span = net.real_expr(5.0).unwrap();
        let a = net.arena();
        let t_e = a.intern_sym(RegionKind::Base, t_sym);
        let d_e = a.intern_sym(RegionKind::Base, d_sym);
        let c1 = a.intern_fun(
            RegionKind::Base,
            zym_core::FunKind::Cos,
            &[a.mul(RegionKind::Base, &[w, t_e])],
        );
        let c2 = a.intern_fun(
            RegionKind::Base,
            zym_core::FunKind::Cos,
            &[a.mul(RegionKind::Base, &[pi, d_e])],
        );
        let diff = a.sub(RegionKind::Base, c1, c2);
        let th = a.intern_fun(
            RegionKind::Base,
            zym_core::FunKind::Tanh,
            &[a.mul(RegionKind::Base, &[k, diff])],
        );
        let gate = a.mul(
            RegionKind::Base,
            &[
                span,
                a.mul(
                    RegionKind::Base,
                    &[half, a.add(RegionKind::Base, &[th, zym_core::ExprId::ONE])],
                ),
            ],
        );
        net.add_vsrc_expr(ctrl, GND, gate, t_sym);
        let l_idx = net.add_inductor(vin_n, sw, ElemValue::Sym(l_sym));
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.05),
            ElemValue::Numeric(5.0e5),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.6),
        )
        .unwrap();
        net.add_diode(
            sw,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.025),
        )
        .unwrap();
        net.add_capacitor(vout, GND, ElemValue::Sym(c_sym));
        net.add_resistor(vout, GND, 15.0);
        (vout, l_idx)
    };
    let mut pss_cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(256)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    pss_cfg.abs_tol_v = 1e-11;
    pss_cfg.rel_tol_v = 1e-11;
    let pss_plan = ZymShootingPssPlan::from_raw_native(
        ShootingPssPlan::compile(wn_pwr.net_native(), &pss_cfg).unwrap(),
    );
    let mut req_pwr = PowerSizingRequest::new(
        12.0,
        out_pwr,
        1.0 / period,
        vec![
            DesignVar::new("D", 0.20, 0.70, VarScale::Logit),
            DesignVar::new("L", 20.0e-6, 300.0e-6, VarScale::Log),
            DesignVar::new("C", 20.0e-6, 300.0e-6, VarScale::Log),
        ],
        vec![
            SpecTarget::eq("v_out", 24.0, 0.25),
            SpecTarget::le("delta_il", 0.80, 0.04),
        ],
        &[],
    );
    req_pwr.inductor_elem_idx = Some(l_pwr);
    req_pwr.duty_param_name = Some("D".into());
    req_pwr.config.max_iters = 25;
    let res_pwr = ok(size_power_converter_from_plan_native(
        &wn_pwr, &pss_plan, &req_pwr,
    ));
    assert!(res_pwr.all_specs_met());
    assert!(!res_pwr.symbolic_trace_native().is_empty());
    assert!(res_pwr
        .final_reports_native()
        .iter()
        .all(|r| r.certified() && r.active_regime() == "power_ccm"));

    // 3. Domain 3A (LC VCO) + 3B (Degenerated LNA)
    let mut wn_osc = ZymNonlinearNetlist::new(&ctx);
    let (vt_osc, osc_cfg) = {
        let l_nom = 2.5e-9_f64;
        let c_nom = 4.0e-12_f64;
        let net = wn_osc.net_mut_native();
        let vt = net.node("vt");
        let l_sym = net.param("L_tank");
        let c_sym = net.param("C_tank");
        let g_sym = net.param("g_neg");
        net.add_inductor(vt, GND, ElemValue::Sym(l_sym));
        net.add_capacitor(vt, GND, ElemValue::Sym(c_sym));
        net.add_resistor(vt, GND, 1.0e3);
        let alpha3 = net.real_expr(0.5e-3).unwrap();
        let a = net.arena();
        let v0 = a.intern_sym(RegionKind::Base, net.port_symbol(0));
        let g_id = a.intern_sym(RegionKind::Base, g_sym);
        let i_neg = a.add(
            RegionKind::Base,
            &[
                a.neg(RegionKind::Base, a.mul(RegionKind::Base, &[g_id, v0])),
                a.mul(
                    RegionKind::Base,
                    &[
                        alpha3,
                        a.pow(RegionKind::Base, v0, a.int(RegionKind::Base, 3)),
                    ],
                ),
            ],
        );
        net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);
        let f0 = 1.0 / (TAU * (l_nom * c_nom).sqrt());
        let amp0 = ((4.0_f64 / 3.0) * (1.8e-3 - 1.0e-3) / 0.5e-3).sqrt();
        let v_unk = net.net().node_unknown(vt).unwrap();
        let k = 11usize;
        let mut cfg = AutonomousPnoiseConfig::new(f0, 5).with_phase_unknown(v_unk as u32);
        let mut x_init = vec![0.0; net.unknowns() * k];
        x_init[v_unk * k + 1] = amp0;
        let l_br = usize::from(v_unk == 0);
        x_init[l_br * k + 2] = amp0 / (TAU * f0 * l_nom);
        cfg.auto.startup = AutoStartup::Guess { f0_hz: f0, x_init };
        (vt, cfg)
    };
    let osc_plan = ZymAutonomousPnoisePlan::from_raw_native(
        AutonomousPnoisePlan::compile(wn_osc.net_native(), &osc_cfg).unwrap(),
    );
    let req_osc = OscSizingRequest::new(
        vt_osc,
        GND,
        2.0e9,
        1.0e5,
        vec![
            DesignVar::new("L_tank", 1.5e-9, 5.0e-9, VarScale::Log),
            DesignVar::new("C_tank", 2.0e-12, 8.0e-12, VarScale::Log),
            DesignVar::new("g_neg", 1.2e-3, 3.0e-3, VarScale::Log),
        ],
        vec![
            SpecTarget::eq("f_osc", 2.0e9, 2.0e6),
            SpecTarget::le("phase_noise_dbc", -121.0, 0.5),
        ],
        &[],
    );
    let res_osc = ok(size_osc_leeson_from_plan_native(
        &wn_osc, &osc_plan, &req_osc,
    ));
    assert!(res_osc.all_specs_met());
    assert!(res_osc.final_reports_native().iter().all(|r| r.certified()));

    let mut wn_rf = ZymNonlinearNetlist::new(&ctx);
    let v_tone = 5.0e-3_f64;
    let r_s = 50.0_f64;
    let r_load = 500.0_f64;
    let (rf_src, out_rf, probe_rf, hb2_cfg) = {
        let net = wn_rf.net_mut_native();
        let vdd = net.node("vdd");
        let vin = net.node("vin");
        let gate = net.node("gate");
        let src_n = net.node("src_n");
        let out = net.node("out");
        let r_sym = net.param("R_deg");
        let v_sym = net.param("V_bias");
        let w_sym = net.param("W_lna");
        net.add_vsrc(vdd, GND, 1.8);
        let rf_src = net.add_vsrc(vin, GND, ElemValue::Sym(v_sym));
        net.add_resistor(vin, gate, r_s);
        net.add_resistor(vdd, out, r_load);
        net.add_resistor(src_n, GND, ElemValue::Sym(r_sym));
        let mut m1 = EkvMosValues::with_geometry(40.0e-6, 0.5e-6, 2.0e-4, 0.45);
        m1.w = ElemValue::Sym(w_sym);
        m1.polarity = MosPolarity::Nmos;
        m1.lambda = ElemValue::Numeric(0.02);
        net.add_ekv_mos_values(out, gate, src_n, src_n, &m1)
            .unwrap();
        let probe = net.net().node_unknown(out).unwrap();
        let mut cfg =
            TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 5 })
                .with_tone_sources(vec![
                    TwoToneSource::cos(rf_src, 1, 0, v_tone),
                    TwoToneSource::cos(rf_src, 0, 1, v_tone),
                ]);
        cfg.abs_tol_v = 1e-13;
        cfg.rel_tol_v = 1e-13;
        (rf_src, out, probe, cfg)
    };
    let hb2_plan = ZymTwoToneHbPlan::from_raw_native(
        TwoToneHbPlan::compile(wn_rf.net_native(), &hb2_cfg).unwrap(),
    );
    let dc_rf =
        ZymNonlinearDcPlan::from_raw_native(NonlinearDcPlan::compile(wn_rf.net_native()).unwrap());
    let pin_dbm = RfDriveConvention::SeriesMatched { r_s }.peak_v_to_dbm(v_tone);
    let mut req_rf = RfIip3SizingRequest::new(
        out_rf,
        rf_src,
        probe_rf,
        r_load,
        pin_dbm,
        vec![
            DesignVar::new("R_deg", 50.0, 180.0, VarScale::Log),
            DesignVar::new("V_bias", 0.75, 1.05, VarScale::Linear),
            DesignVar::new("W_lna", 25.0e-6, 80.0e-6, VarScale::Log),
        ],
        vec![
            SpecTarget::ge("gain_db", 3.0, 0.25),
            SpecTarget::ge("iip3_dbm", 10.0, 0.25),
        ],
        &[],
    );
    req_rf.drive = RfDriveConvention::SeriesMatched { r_s };
    let res_rf = ok(size_rf_iip3_from_plan_native(
        &wn_rf,
        &hb2_plan,
        Some(&dc_rf),
        &req_rf,
    ));
    assert!(res_rf.all_specs_met());
    assert!(res_rf
        .final_reports_native()
        .iter()
        .all(|r| r.certified() && r.active_regime() == "rf_weak_cubic"));
}
