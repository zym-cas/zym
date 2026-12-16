//! Verification suite for Template ③ (Autonomous Oscillator Leeson Phase Noise
//! & RF 3rd-Order Weak-Nonlinearity IIP3 + 3-Jet Taylor Extraction).

use std::f64::consts::TAU;
use std::time::Instant;

use zym_circuit::approx::{
    approx_osc_leeson_from_plan, approx_rf_iip3, approx_rf_iip3_from_plan,
    extract_device_taylor3_at_dc, ActiveRegime, ApproxConfig, OscLeesonRequest, RfDriveConvention,
    RfIip3Request, SymbolLevel,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, DcSolveConfig, EkvMosValues,
    ElemValue, MosPolarity, NonlinearDcPlan, NonlinearNetlist, SimdMode, TwoToneHbConfig,
    TwoToneHbPlan, TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::{Arena, RegionKind};

#[test]
fn rlc_vdp_oscillator_leeson_phase_noise_exact() {
    let l_val = 2.0e-9;
    let c_val = 5.0e-12;
    let r_tank = 1.0e3;
    let g_neg = 1.02e-3_f64;
    let alpha3 = 0.04e-3_f64;

    let mut net = NonlinearNetlist::new();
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

    let mut cfg = AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
    let n_u = net.unknowns();
    let mut x_init = vec![0.0; n_u * k];
    x_init[v_unk * k + 1] = amp0;
    let l_br = if v_unk == 0 { 1 } else { 0 };
    x_init[l_br * k + 2] = amp0 / (TAU * f0_nom * l_val);
    cfg.auto.startup = AutoStartup::Guess {
        f0_hz: f0_nom,
        x_init,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
    let offsets = [1.0e3, 1.0e4, 1.0e5];
    let pnoise_res = plan.solve_single(&[], &offsets).unwrap();

    let out_arena = Arena::new(4);
    let mut req = OscLeesonRequest::new(&offsets, &[]);
    req.tank_p = Some(vt);

    let res = approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
    assert_eq!(res.phase_noise.active_regime, ActiveRegime::OscHarmonicLc);
    assert!(
        res.f0.certified && res.q_loaded.certified && res.excess_noise_factor.certified,
        "tank summaries failed: f0={:?} q={:?} f={:?}",
        res.f0.rel_error,
        res.q_loaded.rel_error,
        res.excess_noise_factor.rel_error
    );
    assert!(
        res.phase_noise.certified,
        "RLC Leeson failed: rel={:.3e}, db={:?}, latex={}",
        res.phase_noise.rel_error, res.phase_noise.err_db, res.phase_noise.latex
    );
}

#[test]
fn ekv_lc_vco_leeson_certified_and_borrowed_speed() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vp = net.node("vp");
    let vn = net.node("vn");

    let vdd_src = net.add_vsrc(vdd, GND, 1.2);
    net.add_inductor(vdd, vp, 8.0e-9);
    net.add_inductor(vdd, vn, 8.0e-9);
    net.add_resistor(vdd, vp, 1.2e3);
    net.add_resistor(vdd, vn, 1.2e3);
    net.add_capacitor(vp, GND, 3.0e-12);
    net.add_capacitor(vn, GND, 3.0e-12);

    let mut nmos = EkvMosValues::with_geometry(35.0e-6, 0.5e-6, 2.0e-4, 0.45);
    nmos.polarity = MosPolarity::Nmos;
    nmos.cox = ElemValue::Numeric(8.5e-3);
    nmos.cbd = ElemValue::Numeric(4.0e-15);
    nmos.cbs = ElemValue::Numeric(4.0e-15);
    nmos.kf = ElemValue::Numeric(1.0e-23);
    nmos.af = ElemValue::Numeric(1.0);
    nmos.ef = 1.15;
    nmos.ntnoi = ElemValue::Numeric(1.5);
    net.add_ekv_mos_values(vp, vn, GND, GND, &nmos).unwrap();
    net.add_ekv_mos_values(vn, vp, GND, GND, &nmos).unwrap();

    let u_vp = net.net().node_unknown(vp).unwrap() as u32;
    let mut cfg = AutonomousPnoiseConfig::new(1.0e9, 7)
        .with_phase_unknown(u_vp)
        .with_supply_sources(vec![vdd_src]);
    cfg.auto.startup = AutoStartup::TransientFft {
        t_stop: Some(40.0e-9),
        n_steps: 4096,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
    let offsets = [1.0e4, 1.0e6, 1.0e7];
    let pnoise_res = plan.solve_single(&[], &offsets).unwrap();
    assert!(pnoise_res.summary.hb.converged);

    let out_arena = Arena::new(4);
    let mut req = OscLeesonRequest::new(&offsets, &[]);
    req.tank_p = Some(vp);
    req.tank_n = Some(vn);

    let res = approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
    assert_eq!(res.phase_noise.active_regime, ActiveRegime::OscHarmonicLc);
    assert!(
        res.f0.certified && res.q_loaded.certified,
        "VCO f0/Q failed: f0_rel={:.3e} q_rel={:.3e}",
        res.f0.rel_error,
        res.q_loaded.rel_error
    );
    assert!(
        res.phase_noise.certified,
        "EKV LC VCO Leeson failed: rel={:.3e}, db={:?}, oracle={:.2} approx={:.2} | f0={:.3e} Q={:.2} F={:.3} (oracle={:.3}) | dbc={:?} | latex={}",
        res.phase_noise.rel_error,
        res.phase_noise.err_db,
        res.phase_noise.oracle_value,
        res.phase_noise.approx_value,
        res.f0.approx_value,
        res.q_loaded.approx_value,
        res.excess_noise_factor.approx_value,
        res.excess_noise_factor.oracle_value,
        pnoise_res.dbc_per_hz,
        res.phase_noise.latex
    );
    assert!(
        !res.phase_noise.latex.contains("\\sqrt{")
            && !res
                .phase_noise
                .symbol_bindings
                .iter()
                .any(|(k, _)| k == "L_eff"),
        "expected VCO Leeson to eliminate redundant tank sqrt(C/L)*sqrt(C*L) and L_eff, got latex={}, binds={:?}",
        res.phase_noise.latex,
        res.phase_noise.symbol_bindings
    );

    // Borrowed-plan latency (< 0.8 ms release)
    for _ in 0..3 {
        let _ = approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
    }
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    #[cfg(not(debug_assertions))]
    assert!(
        avg_ms < 0.8,
        "LC VCO Leeson borrowed path exceeded 0.8 ms: {avg_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(avg_ms < 50.0, "unexpectedly slow: {avg_ms:.2} ms");
}

#[test]
fn cmos_ring_oscillator_tags_hard_switching_ring() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vdd_src = net.add_vsrc(vdd, GND, 1.8);
    let nodes: Vec<_> = (0..5).map(|i| net.node(&format!("n{i}"))).collect();

    let mut nmos = EkvMosValues::with_geometry(6.0e-6, 0.5e-6, 2.0e-4, 0.40);
    nmos.polarity = MosPolarity::Nmos;
    nmos.cox = ElemValue::Numeric(8.5e-3);
    nmos.cbd = ElemValue::Numeric(4.0e-15);
    nmos.cbs = ElemValue::Numeric(4.0e-15);
    nmos.kf = ElemValue::Numeric(1.0e-23);
    nmos.ntnoi = ElemValue::Numeric(1.4);

    let mut pmos = nmos.clone();
    pmos.polarity = MosPolarity::Pmos;
    pmos.w = ElemValue::Numeric(12.0e-6);
    pmos.kp = ElemValue::Numeric(1.2e-4);

    for i in 0..5 {
        let in_n = nodes[i];
        let out_n = nodes[(i + 1) % 5];
        net.add_ekv_mos_values(out_n, in_n, GND, GND, &nmos)
            .unwrap();
        net.add_ekv_mos_values(out_n, in_n, vdd, vdd, &pmos)
            .unwrap();
        net.add_capacitor(out_n, GND, 40.0e-15);
    }

    let u0 = net.net().node_unknown(nodes[0]).unwrap() as u32;
    let mut cfg = AutonomousPnoiseConfig::new(2.0e9, 7)
        .with_phase_unknown(u0)
        .with_supply_sources(vec![vdd_src]);
    cfg.auto.abs_tol_v = 1e-13;
    cfg.auto.abs_tol_i = 1e-15;
    cfg.auto.rel_tol_v = 1e-12;
    cfg.auto.startup = AutoStartup::TransientFft {
        t_stop: Some(8.0e-9),
        n_steps: 4096,
        kick_node: Some(u0),
        kick_v: 50.0e-3,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
    let offsets = [1.0e4, 1.0e6];
    let pnoise_res = plan.solve_single(&[], &offsets).unwrap();

    let out_arena = Arena::new(4);
    let mut req = OscLeesonRequest::new(&offsets, &[]);
    req.tank_p = Some(nodes[0]);
    let res = approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
    assert_eq!(
        res.phase_noise.active_regime,
        ActiveRegime::OscHardSwitchingRing
    );
    assert!(!res.phase_noise.certified);
}

#[test]
fn taylor3_jet_matches_fd_and_is_sub_2us_on_ekv_and_bjt() {
    // 1. EKV MOSFET 3-jet accuracy vs central FD
    let mut mos_net = NonlinearNetlist::new();
    let vdd = mos_net.node("vdd");
    let vg = mos_net.node("vg");
    let out = mos_net.node("out");
    mos_net.add_vsrc(vdd, GND, 1.8);
    mos_net.add_vsrc(vg, GND, 0.85);
    mos_net.add_resistor(vdd, out, 2.0e3);
    let m1 = EkvMosValues::with_geometry(20.0e-6, 0.5e-6, 2.0e-4, 0.45);
    mos_net.add_ekv_mos_values(out, vg, GND, GND, &m1).unwrap();

    let dc_plan = NonlinearDcPlan::compile(&mos_net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let jet_mos = extract_device_taylor3_at_dc(&mos_net, 0, &dc_x, &[], 0).unwrap();

    // Central FD over direct gate perturbation on EKV DC current
    let eval_i = |dv: f64| -> f64 {
        let mut x = dc_x.clone();
        let ug = mos_net.net().node_unknown(vg).unwrap();
        x[ug] += dv;
        let mut outs = vec![0.0; dc_plan.output_count()];
        dc_plan
            .eval_outputs_into(&x, &[], 1, SimdMode::Off, &mut outs)
            .unwrap();
        outs[0]
    };
    let h = 1.0e-4;
    let im2 = eval_i(-2.0 * h);
    let im1 = eval_i(-h);
    let i0 = eval_i(0.0);
    let ip1 = eval_i(h);
    let ip2 = eval_i(2.0 * h);
    let g1_fd = (-ip2 + 8.0 * ip1 - 8.0 * im1 + im2) / (12.0 * h);
    let g2_fd = ((-ip2 + 16.0 * ip1 - 30.0 * i0 + 16.0 * im1 - im2) / (12.0 * h * h)) / 2.0;
    let h3 = 2.0e-3;
    let j_m2 = eval_i(-2.0 * h3);
    let j_m1 = eval_i(-h3);
    let j_p1 = eval_i(h3);
    let j_p2 = eval_i(2.0 * h3);
    let g3_fd = ((j_p2 - 2.0 * j_p1 + 2.0 * j_m1 - j_m2) / (2.0 * h3 * h3 * h3)) / 6.0;
    assert!(
        (jet_mos[1] - g1_fd).abs() / g1_fd.abs() < 1e-6,
        "EKV g1={} vs fd={}",
        jet_mos[1],
        g1_fd
    );
    assert!(
        (jet_mos[2] - g2_fd).abs() / g2_fd.abs() < 1e-6,
        "EKV g2={} vs fd={}",
        jet_mos[2],
        g2_fd
    );
    assert!(
        (jet_mos[3] - g3_fd).abs() / g3_fd.abs().max(1e-9) < 1e-4,
        "EKV g3={} vs fd={}",
        jet_mos[3],
        g3_fd
    );

    // 2. BJT Ebers-Moll 3-jet sub-2us check (`g1/g3 = 6 V_T^2`)
    let mut bjt_net = NonlinearNetlist::new();
    let vcc = bjt_net.node("vcc");
    let vb = bjt_net.node("vb");
    let vc = bjt_net.node("vc");
    bjt_net.add_vsrc(vcc, GND, 3.0);
    bjt_net.add_vsrc(vb, GND, 0.72);
    bjt_net.add_resistor(vcc, vc, 500.0);
    let vt_val = 0.02585;
    bjt_net
        .add_bjt_ebers_moll(vc, vb, GND, 1e-15, 100.0, 1.0, vt_val)
        .unwrap();
    let dc_bjt = NonlinearDcPlan::compile(&bjt_net).unwrap();
    let x_bjt = dc_bjt
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();

    for _ in 0..10 {
        let _ = extract_device_taylor3_at_dc(&bjt_net, 0, &x_bjt, &[], 0).unwrap();
    }
    let iters = 200;
    let t0 = Instant::now();
    let mut jet_bjt = [0.0; 4];
    for _ in 0..iters {
        jet_bjt = extract_device_taylor3_at_dc(&bjt_net, 0, &x_bjt, &[], 0).unwrap();
    }
    let avg_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
    let ratio = jet_bjt[1] / jet_bjt[3];
    let expected = 6.0 * vt_val * vt_val;
    assert!((ratio - expected).abs() / expected < 1e-10);
    #[cfg(not(debug_assertions))]
    assert!(avg_us < 2.0, "Taylor3 exceeded 2 us: {avg_us:.2} us");
    #[cfg(debug_assertions)]
    let _ = avg_us;
}

#[test]
fn bjt_ce_physical_sqrt8_vt_and_drive_conventions() {
    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let vb = net.node("vb");
    let vc = net.node("vc");
    let vt_val = 0.02585;
    let r_load = 50.0;

    net.add_vsrc(vcc, GND, 3.3);
    let v_in = net.add_vsrc(vb, GND, 0.72);
    net.add_resistor(vcc, vc, r_load);
    net.add_bjt_ebers_moll(vc, vb, GND, 1e-15, 100.0, 1.0, vt_val)
        .unwrap();

    let mut cfg = TwoToneHbConfig::new(10.0e6, 11.0e6, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(v_in, 1, 0, 2.0e-3),
            TwoToneSource::cos(v_in, 0, 1, 2.0e-3),
        ]);
    cfg.abs_tol_v = 1e-14;
    cfg.rel_tol_v = 1e-14;
    let plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
    let spec = plan.solve_single(&[]).unwrap();

    let out_arena = Arena::new(4);
    let mut req = RfIip3Request::new(
        vc,
        r_load,
        RfDriveConvention::DirectVoltage { r_ref: 50.0 },
        &[],
    );
    req.input_source = Some(v_in);
    req.config = ApproxConfig {
        symbol_level: SymbolLevel::Physical,
        ..ApproxConfig::default()
    };

    let res = approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap();
    assert_eq!(res.iip3_v.active_regime, ActiveRegime::RfWeakCubic);
    let expected_v = 8.0_f64.sqrt() * vt_val;
    assert!(
        (res.iip3_v.approx_value - expected_v).abs() / expected_v < 1e-10,
        "expected BJT sqrt(8) V_T = {expected_v:.6}, got {:.6} (latex={})",
        res.iip3_v.approx_value,
        res.iip3_v.latex
    );
    assert!(
        res.iip3_v.certified && res.iip3_dbm.certified,
        "BJT IIP3 not certified: v_rel={:.3e} dbm_err={:?}",
        res.iip3_v.rel_error,
        res.iip3_dbm.err_db
    );
}

#[test]
fn degenerated_lna_pass2_feedback_dbm_and_compression_guard() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let gate = net.node("gate");
    let src_n = net.node("src_n");
    let out = net.node("out");
    let r_load = 500.0;
    let r_s = 50.0;

    net.add_vsrc(vdd, GND, 1.8);
    let rf_src = net.add_vsrc(vin, GND, 0.90);
    net.add_resistor(vin, gate, r_s);
    net.add_resistor(vdd, out, r_load);
    net.add_resistor(src_n, GND, 120.0); // resistive source degeneration => strong g2^2 feedback!

    let mut m1 = EkvMosValues::with_geometry(40.0e-6, 0.5e-6, 2.0e-4, 0.45);
    m1.polarity = MosPolarity::Nmos;
    m1.lambda = ElemValue::Numeric(0.02);
    net.add_ekv_mos_values(out, gate, src_n, src_n, &m1)
        .unwrap();

    // 1. Weak-drive regime: Pass-2 feedback active, SeriesMatched dBm certified & < 0.8 ms
    let mut cfg = TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, 5.0e-3),
            TwoToneSource::cos(rf_src, 0, 1, 5.0e-3),
        ]);
    cfg.abs_tol_v = 1e-14;
    cfg.rel_tol_v = 1e-14;
    let plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
    let spec = plan.solve_single(&[]).unwrap();

    let out_arena = Arena::new(4);
    let mut req = RfIip3Request::new(out, r_load, RfDriveConvention::SeriesMatched { r_s }, &[]);
    req.input_source = Some(rf_src);

    let res = approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap();
    assert!(
        res.pass2_feedback_active,
        "expected Pass-2 g2^2 feedback with Rs=120: g1={} g2={} g3={}",
        res.g1, res.g2, res.g3
    );
    assert!(
        res.iip3_dbm.certified && res.iip3_v.certified,
        "degenerated LNA not certified: v_rel={:.3e} dbm_err={:?} oracle={:.2} approx={:.2} latex={}",
        res.iip3_v.rel_error,
        res.iip3_dbm.err_db,
        res.iip3_dbm.oracle_value,
        res.iip3_dbm.approx_value,
        res.iip3_v.latex
    );
    assert!(
        res.iip3_v
            .symbol_bindings
            .iter()
            .any(|(k, _)| k.starts_with("R_"))
            && !res
                .iip3_v
                .symbol_bindings
                .iter()
                .any(|(k, _)| k == "A_1" || k == "Z_fb"),
        "expected degenerated LNA IIP3 to expose degeneration resistor symbolically instead of A_1/Z_fb, got latex={}, binds={:?}",
        res.iip3_v.latex,
        res.iip3_v.symbol_bindings
    );

    for _ in 0..3 {
        let _ = approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap();
    }
    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        let _ = approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap();
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
    #[cfg(not(debug_assertions))]
    assert!(
        avg_ms < 0.8,
        "Degenerated LNA borrowed IIP3 exceeded 0.8 ms: {avg_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(avg_ms < 50.0, "unexpectedly slow: {avg_ms:.2} ms");

    // 2. Heavy-drive compression test cleanly tags `RfStrongCompression` (`certified == false`)
    let mut heavy_cfg =
        TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 7 })
            .with_tone_sources(vec![
                TwoToneSource::cos(rf_src, 1, 0, 0.45),
                TwoToneSource::cos(rf_src, 0, 1, 0.45),
            ]);
    heavy_cfg.abs_tol_v = 1e-12;
    let res_heavy = approx_rf_iip3(&out_arena, &net, &heavy_cfg, &req).unwrap();
    assert_eq!(
        res_heavy.iip3_dbm.active_regime,
        ActiveRegime::RfStrongCompression
    );
    assert!(!res_heavy.iip3_dbm.certified);
}
