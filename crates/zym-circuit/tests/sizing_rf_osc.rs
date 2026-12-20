use std::f64::consts::TAU;
use std::time::Instant;

use zym_circuit::approx::{
    size_osc_leeson_from_plan, size_rf_iip3_from_plan, ActiveRegime, DesignVar, OscSizingRequest,
    RfDriveConvention, RfIip3SizingRequest, SpecTarget, VarScale,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, EkvMosValues, ElemValue,
    MosPolarity, NonlinearDcPlan, NonlinearNetlist, TwoToneHbConfig, TwoToneHbPlan, TwoToneSource,
    TwoToneTruncation, GND,
};
use zym_core::{Arena, RegionKind};

fn median_ms_of_15(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut t = [0.0f64; 15];
    for s in &mut t {
        let t0 = Instant::now();
        f();
        *s = t0.elapsed().as_secs_f64() * 1e3;
    }
    t.sort_by(|a, b| a.total_cmp(b));
    t[7]
}

#[test]
fn lc_vco_ppv_gradient_check_and_warm_vs_cold_sizing() {
    let l_nom = 2.5e-9_f64;
    let c_nom = 4.0e-12_f64;
    let r_tank = 1.0e3_f64;

    let mut net = NonlinearNetlist::new();
    let vt = net.node("vt");
    let l_sym = net.param("L_tank");
    let c_sym = net.param("C_tank");
    let g_sym = net.param("g_neg");

    net.add_inductor(vt, GND, ElemValue::Sym(l_sym));
    net.add_capacitor(vt, GND, ElemValue::Sym(c_sym));
    net.add_resistor(vt, GND, r_tank);

    // Cubic van der Pol active core: i_nl(v) = -g_neg * v + alpha3 * v^3
    let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
    let g_id = net.arena().intern_sym(RegionKind::Base, g_sym);
    let alpha3 = net.real_expr(0.5e-3).unwrap();
    let neg_gv = net.arena().neg(
        RegionKind::Base,
        net.arena().mul(RegionKind::Base, &[g_id, v0]),
    );
    let v3 = net
        .arena()
        .pow(RegionKind::Base, v0, net.arena().int(RegionKind::Base, 3));
    let cub_t = net.arena().mul(RegionKind::Base, &[alpha3, v3]);
    let i_neg = net.arena().add(RegionKind::Base, &[neg_gv, cub_t]);
    net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);

    let f0_nom = 1.0 / (TAU * (l_nom * c_nom).sqrt());
    let g_nom = 1.8e-3_f64;
    let amp0 = ((4.0 / 3.0) * (g_nom - 1.0 / r_tank) / 0.5e-3).sqrt();
    let v_unk = net.net().node_unknown(vt).unwrap();
    let harmonics = 5usize;
    let k = 2 * harmonics + 1;

    let mut cfg = AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
    let n_u = net.unknowns();
    let mut x_init = vec![0.0; n_u * k];
    x_init[v_unk * k + 1] = amp0;
    let l_br = if v_unk == 0 { 1 } else { 0 };
    x_init[l_br * k + 2] = amp0 / (TAU * f0_nom * l_nom);
    cfg.auto.startup = AutoStartup::Guess {
        f0_hz: f0_nom,
        x_init,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();

    // 1. PPV VJP gradient check vs central FD
    let test_p = [l_nom, c_nom, g_nom];
    let offsets = [1.0e5];
    let mut spec = vec![0.0; plan.total_unknowns()];
    let mut pn_lin = [0.0; 1];
    let mut pn_dbc = [0.0; 1];
    let mut fom = [0.0; 1];
    let mut grads = [0.0; 3];
    let sum = plan
        .solve_pnoise_vjp_into(
            &test_p,
            &offsets,
            &[0.0],
            Some(&[1.0]),
            None,
            1e-9,
            None,
            &mut spec,
            &mut pn_lin,
            &mut pn_dbc,
            &mut fom,
            &mut grads,
        )
        .unwrap();
    assert!(sum.hb.converged);
    for m in 0..3 {
        let h = test_p[m] * 1e-5;
        let eval_f = |v: f64| -> f64 {
            let mut p = test_p;
            p[m] = v;
            let r = plan.solve_single(&p, &offsets).unwrap();
            r.dbc_per_hz[0] + 1e-9 * r.summary.hb.f_osc_hz
        };
        let fd = (eval_f(test_p[m] + h) - eval_f(test_p[m] - h)) / (2.0 * h);
        let rel = (grads[m] - fd).abs() / fd.abs().max(1e-12);
        assert!(rel < 1e-4, "VCO VJP mismatch p[{m}]: {} vs {fd}", grads[m]);
    }

    // 2. Closed-loop VCO sizing to f_osc = 2.0 GHz, PN <= -122 dBc/Hz @ 100 kHz
    let design_vars = vec![
        DesignVar::new("L_tank", 1.0e-9, 6.0e-9, VarScale::Log),
        DesignVar::new("C_tank", 1.0e-12, 12.0e-12, VarScale::Log),
        DesignVar::new("g_neg", 1.15e-3, 4.0e-3, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("f_osc", 2.0e9, 2.0e6),
        SpecTarget::le("phase_noise_dbc", -122.0, 0.25),
    ];

    let out_arena = Arena::new(4);
    let mut req_warm = OscSizingRequest::new(
        vt,
        GND,
        2.0e9,
        1.0e5,
        design_vars.clone(),
        specs.clone(),
        &[],
    );
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let res_warm = size_osc_leeson_from_plan(&net, &plan, &req_warm, &out_arena).expect("vco warm");
    assert!(
        res_warm.all_specs_met,
        "VCO warm sizing failed specs: metrics={:#?} opt={:?}",
        res_warm.metrics, res_warm.opt_params
    );
    assert!(!res_warm.symbolic_trace.is_empty());
    assert!(
        !res_warm.final_reports.is_empty() && res_warm.final_reports.iter().all(|r| r.certified),
        "VCO final reports uncertified: {:?}",
        res_warm
            .final_reports
            .iter()
            .map(|r| (r.certified, r.rel_error, &r.latex))
            .collect::<Vec<_>>()
    );

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;
    let res_cold = size_osc_leeson_from_plan(&net, &plan, &req_cold, &out_arena).expect("vco cold");
    assert!(
        res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters,
        "VCO warm iters ({}) > cold ({})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );

    let med_ms = median_ms_of_15(|| {
        let _ = size_osc_leeson_from_plan(&net, &plan, &req_warm, &out_arena).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 50.0,
        "VCO borrowed sizing exceeded 50 ms: {med_ms:.2} ms (warm iters={}, cold iters={})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 4000.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn degenerated_lna_hb2_gradient_check_and_sizing() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let gate = net.node("gate");
    let src_n = net.node("src_n");
    let out = net.node("out");
    let r_load = 500.0;
    let r_s = 50.0;

    let rs_deg_sym = net.param("R_deg");
    let vg_dc_sym = net.param("V_bias");
    let w_sym = net.param("W_lna");

    net.add_vsrc(vdd, GND, 1.8);
    let rf_src = net.add_vsrc(vin, GND, ElemValue::Sym(vg_dc_sym));
    net.add_resistor(vin, gate, r_s);
    net.add_resistor(vdd, out, r_load);
    net.add_resistor(src_n, GND, ElemValue::Sym(rs_deg_sym));

    let mut m1 = EkvMosValues::with_geometry(40.0e-6, 0.5e-6, 2.0e-4, 0.45);
    m1.w = ElemValue::Sym(w_sym);
    m1.polarity = MosPolarity::Nmos;
    m1.lambda = ElemValue::Numeric(0.02);
    net.add_ekv_mos_values(out, gate, src_n, src_n, &m1)
        .unwrap();

    let v_tone = 5.0e-3_f64;
    let drive = RfDriveConvention::SeriesMatched { r_s };
    let pin_dbm = drive.peak_v_to_dbm(v_tone);

    let out_probe_idx = net.net().node_unknown(out).unwrap();
    let mut cfg = TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, v_tone),
            TwoToneSource::cos(rf_src, 0, 1, v_tone),
        ]);
    cfg.abs_tol_v = 1e-13;
    cfg.rel_tol_v = 1e-13;
    let hb2_plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();

    // 1. TwoToneHb VJP gradient check vs central FD
    let test_p = [120.0, 0.90, 40.0e-6];
    let spec = hb2_plan.solve_single(&test_p).unwrap();
    let n_hb = hb2_plan.unknowns() * hb2_plan.spectrum_len();
    let mut cot_oip3 = vec![0.0; n_hb];
    let mut cot_imd3 = vec![0.0; n_hb];
    hb2_plan
        .oip3_cotangent_into(&spec, out_probe_idx, &mut cot_oip3)
        .unwrap();
    hb2_plan
        .imd3_cotangent_into(&spec, out_probe_idx, &mut cot_imd3)
        .unwrap();
    let mut cot_iip3 = vec![0.0; n_hb];
    let mut cot_gain = vec![0.0; n_hb];
    let mut tot_cot = vec![0.0; n_hb];
    for i in 0..n_hb {
        cot_iip3[i] = -0.5 * cot_imd3[i];
        cot_gain[i] = cot_oip3[i] + 0.5 * cot_imd3[i];
        tot_cot[i] = cot_iip3[i] + cot_gain[i];
    }
    let mut g_hb = [0.0; 3];
    hb2_plan
        .solve_vjp_from_spectrum_into(&test_p, 1, &spec, &tot_cot, &mut g_hb)
        .unwrap();
    for k in 0..3 {
        let h = test_p[k] * 1e-4;
        let eval_f = |v: f64| -> f64 {
            let mut p = test_p;
            p[k] = v;
            let sp = hb2_plan.solve_single(&p).unwrap();
            let m = hb2_plan
                .imd3_metrics(&sp, out_probe_idx, r_load, pin_dbm)
                .unwrap();
            let g_db = 0.5 * (m.p_fund1_dbm + m.p_fund2_dbm) - pin_dbm;
            m.iip3_dbm + g_db
        };
        let fd = (eval_f(test_p[k] + h) - eval_f(test_p[k] - h)) / (2.0 * h);
        let rel = (g_hb[k] - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "LNA HB2 VJP mismatch p[{k}]: {} vs {fd}",
            g_hb[k]
        );
    }

    // 2. Closed-loop LNA sizing: Gain >= 3.0 dB and IIP3 >= +10.0 dBm
    let design_vars = vec![
        DesignVar::new("R_deg", 50.0, 180.0, VarScale::Log),
        DesignVar::new("V_bias", 0.75, 1.05, VarScale::Linear),
        DesignVar::new("W_lna", 25.0e-6, 80.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::ge("gain_db", 3.0, 0.25),
        SpecTarget::ge("iip3_dbm", 10.0, 0.25),
    ];

    let out_arena = Arena::new(4);
    let mut req_warm = RfIip3SizingRequest::new(
        out,
        rf_src,
        out_probe_idx,
        r_load,
        pin_dbm,
        design_vars.clone(),
        specs.clone(),
        &[],
    );
    req_warm.drive = drive;
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let res_warm = size_rf_iip3_from_plan(&net, &hb2_plan, Some(&dc_plan), &req_warm, &out_arena)
        .expect("lna warm");
    assert!(
        res_warm.all_specs_met,
        "LNA warm sizing failed specs: metrics={:#?} opt={:?}",
        res_warm.metrics, res_warm.opt_params
    );
    assert!(
        !res_warm.symbolic_trace.is_empty(),
        "expected non-empty symbolic_trace for Degenerated EKV LNA"
    );
    assert!(
        !res_warm.final_reports.is_empty()
            && res_warm
                .final_reports
                .iter()
                .all(|r| r.certified && r.active_regime == ActiveRegime::RfWeakCubic),
        "LNA final reports failed: {:?}",
        res_warm
            .final_reports
            .iter()
            .map(|r| (
                r.certified,
                r.rel_error,
                r.err_db,
                r.oracle_value,
                r.approx_value,
                r.active_regime.tag(),
                &r.latex
            ))
            .collect::<Vec<_>>()
    );

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;
    let res_cold = size_rf_iip3_from_plan(&net, &hb2_plan, Some(&dc_plan), &req_cold, &out_arena)
        .expect("lna cold");
    assert!(
        res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters,
        "LNA warm iters ({}) > cold ({})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );

    let med_ms = median_ms_of_15(|| {
        let _ =
            size_rf_iip3_from_plan(&net, &hb2_plan, Some(&dc_plan), &req_warm, &out_arena).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 50.0,
        "LNA borrowed sizing exceeded 50 ms: {med_ms:.2} ms (warm iters={}, cold iters={})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 4000.0, "unexpectedly slow: {med_ms:.2} ms");
}
