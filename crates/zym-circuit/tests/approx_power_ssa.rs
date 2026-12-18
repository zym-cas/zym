//! Verification suite for Template ② (Hard-Switching Power Electronics SSA,
//! RHP Zero, DCM Charge Balance & Ripple).

use std::collections::HashMap;
use std::time::Instant;

use zym_circuit::approx::{
    approx_power_ssa, approx_power_ssa_from_plan, ActiveRegime, DropStage, PowerSsaRequest,
};
use zym_circuit::{
    ElemValue, NonlinearNetlist, ShootingLinearSolver, ShootingPssConfig, ShootingPssPlan,
    TransientMethod, GND,
};
use zym_core::Arena;

fn median_ms_of_15(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut times = [0.0f64; 15];
    for slot in &mut times {
        let t0 = Instant::now();
        f();
        *slot = t0.elapsed().as_secs_f64() * 1e3;
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[7]
}

#[test]
fn buck_ccm_ssa_ripple_and_borrowed_speed() {
    let period = 2.0e-6; // 500 kHz
    let duty = 0.40;
    let v_in = 24.0;
    let l_val = 22.0e-6;
    let c_val = 22.0e-6;
    let r_load = 6.0;

    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let vout = net.node("vout");

    net.add_vsrc(vin_n, GND, v_in);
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
    // Near-ideal freewheeling Schottky diode so textbook M(D) = D certifies within 5%
    net.add_diode(GND, sw, ElemValue::Numeric(1e-5), ElemValue::Numeric(0.005))
        .unwrap();
    let l_idx = net.add_inductor(sw, vout, l_val);
    net.add_capacitor(vout, GND, c_val);
    net.add_resistor(vout, GND, r_load);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let (traj, pss_res) = plan.solve_single(&[]).unwrap();
    assert!(pss_res.converged);

    let out_arena = Arena::new(4);
    let mut req = PowerSsaRequest::new(vout, GND, &[]);
    req.inductor_elem = Some(l_idx);

    let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
    assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
    assert!(
        res.conversion_ratio.certified,
        "Buck M(D) failed: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
        res.conversion_ratio.rel_error,
        res.conversion_ratio.oracle_value,
        res.conversion_ratio.approx_value,
        res.conversion_ratio.latex
    );
    assert!(
        (res.conversion_ratio.approx_value - duty).abs() < 1e-6,
        "expected M = D = {duty}, got {} (latex={})",
        res.conversion_ratio.approx_value,
        res.conversion_ratio.latex
    );
    assert!(
        res.rhp_zero.is_none(),
        "Buck CCM should not have an RHP zero, got {:?}",
        res.rhp_zero
    );
    let gvd = res.control_to_output.as_ref().expect("Buck G_vd(s)");
    assert!(
        gvd.certified,
        "Buck G_vd failed: rel={:.3e}, db={:?}, latex={}",
        gvd.rel_error, gvd.err_db, gvd.latex
    );
    assert!(
        res.inductor_ripple.certified,
        "Buck Delta I_L failed: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
        res.inductor_ripple.rel_error,
        res.inductor_ripple.oracle_value,
        res.inductor_ripple.approx_value,
        res.inductor_ripple.latex
    );
    assert!(
        res.output_ripple.certified,
        "Buck Delta V_o failed: rel={:.3e}, oracle={:.5}, approx={:.5}, latex={}",
        res.output_ripple.rel_error,
        res.output_ripple.oracle_value,
        res.output_ripple.approx_value,
        res.output_ripple.latex
    );

    // Borrowed-plan fast path (< 0.10 ms release median of 15)
    let med_ms = median_ms_of_15(|| {
        let _ = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 0.10,
        "Buck borrowed PowerSSA median exceeded 0.10 ms: {med_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn boost_ccm_and_dcm_rhp_zero_and_charge_balance() {
    let period = 5.0e-6; // 200 kHz
    let v_in = 12.0;
    let duty = 0.40;
    let c_val = 47.0e-6;

    // 1. Boost CCM
    {
        let l_val = 47.0e-6;
        let r_load = 18.0;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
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
        let l_idx = net.add_inductor(vin_n, sw, l_val);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(
            sw,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, c_val);
        net.add_resistor(vout, GND, r_load);

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let (traj, pss_res) = plan.solve_single(&[]).unwrap();
        assert!(pss_res.converged);

        let out_arena = Arena::new(4);
        let mut req = PowerSsaRequest::new(vout, GND, &[]);
        req.inductor_elem = Some(l_idx);
        let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();

        assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
        assert!(
            res.conversion_ratio.certified,
            "Boost CCM M failed: rel={:.3e}, latex={}",
            res.conversion_ratio.rel_error, res.conversion_ratio.latex
        );
        assert!(
            !res.conversion_ratio.latex.contains("D^{2}"),
            "expected Boost CCM M(D) to cancel quadratic denominator, got latex={}",
            res.conversion_ratio.latex
        );
        let expected_m = 1.0 / (1.0 - duty);
        assert!(
            (res.conversion_ratio.approx_value - expected_m).abs() / expected_m < 0.02,
            "Boost M got {:.4} vs {:.4}",
            res.conversion_ratio.approx_value,
            expected_m
        );
        let wz = res.rhp_zero.as_ref().expect("Boost CCM RHP zero");
        assert!(
            wz.certified && wz.approx_value > 0.0,
            "Boost RHP zero failed: rel={:.3e}, val={:.3e}, latex={}",
            wz.rel_error,
            wz.approx_value,
            wz.latex
        );
        assert!(
            !wz.latex.contains("V_{in}"),
            "expected Boost CCM RHP zero to cancel V_in cleanly, got latex={}",
            wz.latex
        );
        let expected_wz = (1.0 - duty) * (1.0 - duty) * r_load / l_val;
        assert!(
            (wz.approx_value - expected_wz).abs() / expected_wz < 0.03,
            "Boost RHP zero got {:.4e} vs {:.4e} ({})",
            wz.approx_value,
            expected_wz,
            wz.latex
        );
        assert!(res.inductor_ripple.certified);
        assert!(
            res.output_ripple.certified,
            "Boost CCM output ripple failed: rel={:.3e}, oracle={:.5}, approx={:.5}",
            res.output_ripple.rel_error,
            res.output_ripple.oracle_value,
            res.output_ripple.approx_value
        );
        // Check symbol_bindings reproduces approx_value
        let sym_map: HashMap<String, f64> = wz.symbol_bindings.iter().cloned().collect();
        let d_b = sym_map["D"];
        let r_b = sym_map["R"];
        let l_b = sym_map["L"];
        let ron_b = sym_map.get("R_on").copied().unwrap_or(0.0);
        let rl_b = sym_map.get("R_L").copied().unwrap_or(0.0);
        let from_binds = ((1.0 - d_b).powi(2) * r_b - ron_b - rl_b) / l_b;
        assert!(
            (from_binds - wz.approx_value).abs() / wz.approx_value < 1e-12,
            "wz approx={} vs formula={}, latex={}, binds={:?}",
            wz.approx_value,
            from_binds,
            wz.latex,
            sym_map
        );
    }

    // 2. Boost DCM
    {
        let l_val = 4.0e-6;
        let r_load = 120.0;
        let duty_dcm = 0.35;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (duty_dcm - 0.008) * period,
            period,
        );
        let l_idx = net.add_inductor(vin_n, sw, l_val);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(
            sw,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, c_val);
        net.add_resistor(vout, GND, r_load);

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Bdf2)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 50;

        let out_arena = Arena::new(4);
        let mut req = PowerSsaRequest::new(vout, GND, &[]);
        req.inductor_elem = Some(l_idx);

        // One-shot wrapper test here too!
        let res = approx_power_ssa(&out_arena, &net, &cfg, &req).expect("Boost DCM one-shot");
        assert_eq!(
            res.conversion_ratio.active_regime,
            ActiveRegime::PowerDcm,
            "Flyback DCM regime mismatch: margin={:?} oracle={:.4} approx={:.4} dil_oracle={:.4}",
            res.conversion_ratio.regime_margin,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.inductor_ripple.oracle_value
        );
        assert!(res.rhp_zero.is_none());
        assert!(res.control_to_output.is_none());
        assert!(
            res.conversion_ratio.certified,
            "Boost DCM M failed: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            res.conversion_ratio.rel_error,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
        assert!(
            !res.conversion_ratio.latex.contains("V_{in}"),
            "expected Boost DCM M to be dimensionless without V_in, got latex={}",
            res.conversion_ratio.latex
        );
        let ke = 2.0 * l_val / (period * r_load);
        let expected_dcm_m = 0.5 * (1.0 + (1.0 + 4.0 * duty_dcm * duty_dcm / ke).sqrt());
        assert!(
            (res.conversion_ratio.approx_value - expected_dcm_m).abs() / expected_dcm_m < 0.03,
            "Boost DCM M got {:.4} vs {:.4}",
            res.conversion_ratio.approx_value,
            expected_dcm_m
        );
        assert!(
            res.inductor_ripple.certified,
            "Boost DCM I_pk failed: rel={:.3e}, oracle={:.4}, approx={:.4}",
            res.inductor_ripple.rel_error,
            res.inductor_ripple.oracle_value,
            res.inductor_ripple.approx_value
        );
    }
}

#[test]
fn flyback_ccm_and_dcm_tight_coupling_magnetizing_reduction() {
    let period = 4.0e-6; // 250 kHz
    let v_in = 24.0;
    let duty = 0.40;
    let l_p = 80.0e-6f64;
    let l_s = 20.0e-6f64; // n = 0.5
    let n_ratio = (l_s / l_p).sqrt();
    let k_cpl = 0.998;

    // 1. Flyback CCM
    {
        let r_load = 8.0;
        let c_val = 47.0e-6;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let lp_sw = net.node("lp_sw");
        let sec_d = net.node("sec_d");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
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
        let lp_idx = net.add_inductor(vin_n, lp_sw, l_p);
        net.add_smooth_switch(
            lp_sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.25),
        )
        .unwrap();
        // Snubber across primary switch
        net.add_resistor(lp_sw, vin_n, 4.0e3);

        let ls_idx = net.add_inductor(GND, sec_d, l_s);
        net.add_mutual_inductance(lp_idx, ls_idx, k_cpl).unwrap();
        net.add_diode(
            sec_d,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, c_val);
        net.add_resistor(vout, GND, r_load);

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 50;
        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let (traj, pss_res) = plan.solve_single(&[]).unwrap();
        assert!(pss_res.converged);

        let out_arena = Arena::new(4);
        let mut req = PowerSsaRequest::new(vout, GND, &[]);
        req.inductor_elem = Some(lp_idx);
        let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();

        assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
        assert!(
            res.conversion_ratio.certified,
            "Flyback CCM M failed: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            res.conversion_ratio.rel_error,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
        assert!(
            !res.conversion_ratio.latex.contains("\\frac{D}{\\frac"),
            "expected Flyback CCM M without nested fractions, got latex={}",
            res.conversion_ratio.latex
        );
        let wz = res.rhp_zero.as_ref().expect("Flyback CCM RHP zero");
        let expected_wz = (1.0 - duty) * (1.0 - duty) * r_load / (n_ratio * n_ratio * duty * l_p);
        assert!(
            wz.certified && (wz.approx_value - expected_wz).abs() / expected_wz < 0.03,
            "Flyback RHP zero got {:.4e} vs {:.4e} ({})",
            wz.approx_value,
            expected_wz,
            wz.latex
        );
        assert!(
            !wz.latex.contains("V_{in}"),
            "expected Flyback CCM RHP zero to cancel V_in, got latex={}",
            wz.latex
        );
        assert!(
            res.inductor_ripple.certified,
            "Flyback magnetizing ripple failed: rel={:.3e}, oracle={:.4}, approx={:.4}",
            res.inductor_ripple.rel_error,
            res.inductor_ripple.oracle_value,
            res.inductor_ripple.approx_value
        );

        // Borrowed-plan fast path (< 0.10 ms release median of 15)
        let med_ms = median_ms_of_15(|| {
            let _ = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
        });
        #[cfg(not(debug_assertions))]
        assert!(
            med_ms < 0.10,
            "Flyback borrowed PowerSSA median exceeded 0.10 ms: {med_ms:.3} ms"
        );
        #[cfg(debug_assertions)]
        assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
    }

    // 2. Flyback DCM (`M = n D sqrt(1 / K_e)`)
    {
        let r_load = 160.0;
        let c_val = 22.0e-6;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let lp_sw = net.node("lp_sw");
        let sec_d = net.node("sec_d");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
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
        let lp_idx = net.add_inductor(vin_n, lp_sw, l_p);
        net.add_smooth_switch(
            lp_sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.25),
        )
        .unwrap();
        net.add_resistor(lp_sw, vin_n, 4.0e3);

        let ls_idx = net.add_inductor(GND, sec_d, l_s);
        net.add_mutual_inductance(lp_idx, ls_idx, k_cpl).unwrap();
        net.add_diode(
            sec_d,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, c_val);
        net.add_resistor(vout, GND, r_load);

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Bdf2)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 60;
        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let (traj, pss_res) = plan.solve_single(&[]).unwrap();
        assert!(pss_res.converged);

        let out_arena = Arena::new(4);
        let mut req = PowerSsaRequest::new(vout, GND, &[]);
        req.inductor_elem = Some(lp_idx);
        let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();

        assert_eq!(
            res.conversion_ratio.active_regime,
            ActiveRegime::PowerDcm,
            "Flyback DCM regime mismatch: margin={:?} oracle={:.4} approx={:.4} dil_oracle={:.4}",
            res.conversion_ratio.regime_margin,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.inductor_ripple.oracle_value
        );
        assert!(res.rhp_zero.is_none());
        assert!(
            res.conversion_ratio.certified,
            "Flyback DCM M failed: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            res.conversion_ratio.rel_error,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
        let ke = 2.0 * n_ratio * n_ratio * l_p / (period * r_load);
        let expected_m = n_ratio * duty * (1.0 / ke).sqrt();
        assert!(
            (res.conversion_ratio.approx_value - expected_m).abs() / expected_m < 0.03,
            "Flyback DCM M got {:.4} vs {:.4}",
            res.conversion_ratio.approx_value,
            expected_m
        );
    }
}

#[test]
fn parasitic_sbg_pruning_vs_retention() {
    let period = 2.0e-6;
    let duty = 0.50;
    let build_buck = |ron: f64| {
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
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
        net.add_smooth_switch(
            vin_n,
            sw,
            ctrl,
            GND,
            ElemValue::Numeric(ron),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(GND, sw, ElemValue::Numeric(5e-2), ElemValue::Numeric(0.01))
            .unwrap();
        net.add_inductor(sw, vout, 22.0e-6);
        net.add_capacitor(vout, GND, 22.0e-6);
        net.add_resistor(vout, GND, 4.0);
        (net, vout)
    };

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let out_arena = Arena::new(4);

    // Small R_on = 5 mOhm (< 0.13% of R_load=4) -> pruned at SbgTopology!
    let (net_small, vout_small) = build_buck(0.005);
    let res_small = approx_power_ssa(
        &out_arena,
        &net_small,
        &cfg,
        &PowerSsaRequest::new(vout_small, GND, &[]),
    )
    .unwrap();
    assert!(
        res_small
            .conversion_ratio
            .dropped_terms
            .iter()
            .any(|d| d.stage == DropStage::SbgTopology && d.description.contains("R_on")),
        "expected R_on to be dropped at SbgTopology: {:?}",
        res_small.conversion_ratio.dropped_terms
    );
    assert!(res_small.conversion_ratio.certified);

    // Large R_on = 0.8 Ohm (~10% gain loss on R_load=4) -> retained symbolically & still certified!
    let (net_big, vout_big) = build_buck(0.8);
    let res_big = approx_power_ssa(
        &out_arena,
        &net_big,
        &cfg,
        &PowerSsaRequest::new(vout_big, GND, &[]),
    )
    .unwrap();
    assert!(
        res_big.conversion_ratio.latex.contains("R_{\\text{on}}")
            || res_big.conversion_ratio.latex.contains("R_{on}")
            || res_big
                .conversion_ratio
                .symbol_bindings
                .iter()
                .any(|(k, _)| k == "R_on"),
        "expected large R_on retained in formula: latex={} binds={:?}",
        res_big.conversion_ratio.latex,
        res_big.conversion_ratio.symbol_bindings
    );
    assert!(
        res_big.conversion_ratio.certified,
        "lossy Buck M(D, R_on) not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
        res_big.conversion_ratio.rel_error,
        res_big.conversion_ratio.oracle_value,
        res_big.conversion_ratio.approx_value,
        res_big.conversion_ratio.latex
    );
}

#[test]
fn cuk_4th_order_ccm_ssa_dual_ripples_and_speed() {
    let period = 5.0e-6; // 200 kHz
    let duty = 0.40;
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let d_an = net.node("d_an");
    let vout = net.node("vout");

    net.add_vsrc(vin_n, GND, v_in);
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
    net.add_diode(
        d_an,
        GND,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(0.01),
    )
    .unwrap();
    net.add_inductor(d_an, vout, 200.0e-6);
    net.add_capacitor(vout, GND, 47.0e-6);
    net.add_resistor(vout, GND, 10.0);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).expect("compile cuk");
    let (traj, pss_res) = plan.solve_single(&[]).expect("shoot cuk");
    assert!(pss_res.converged);

    let out_arena = Arena::new(4);
    let req = PowerSsaRequest::new(vout, GND, &[]);
    let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).expect("cuk approx");

    assert_eq!(res.state_count, 4, "expected 4th-order state space for Cuk");
    assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
    assert!(
        res.conversion_ratio.certified,
        "Cuk M(D) not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
        res.conversion_ratio.rel_error,
        res.conversion_ratio.oracle_value,
        res.conversion_ratio.approx_value,
        res.conversion_ratio.latex
    );
    let expected_m = -duty / (1.0 - duty);
    assert!(
        ((res.conversion_ratio.approx_value - expected_m) / expected_m).abs() < 0.02,
        "expected Cuk M(D) ~ {expected_m:.4}, got {:.4} (latex={})",
        res.conversion_ratio.approx_value,
        res.conversion_ratio.latex
    );
    assert_eq!(
        res.inductor_ripples.len(),
        2,
        "expected dual inductor ripples for Cuk, got {:?}",
        res.inductor_ripples
    );
    for (name, r) in &res.inductor_ripples {
        assert!(
            r.certified,
            "Cuk inductor ripple {name} not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            r.rel_error, r.oracle_value, r.approx_value, r.latex
        );
    }
    assert!(
        res.output_ripple.certified,
        "Cuk output ripple not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}, latex={}",
        res.output_ripple.rel_error,
        res.output_ripple.oracle_value,
        res.output_ripple.approx_value,
        res.output_ripple.latex
    );
    let g_vd = res.control_to_output.as_ref().expect("Cuk G_vd(s)");
    assert!(
        g_vd.certified,
        "Cuk G_vd(s) not certified: rel={:.3e}, db={:?}, latex={}",
        g_vd.rel_error, g_vd.err_db, g_vd.latex
    );

    let med_ms = median_ms_of_15(|| {
        let _ = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 0.50,
        "Cuk borrowed PowerSSA median exceeded 0.50 ms: {med_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn sepic_4th_order_ccm_and_dcm_rhp_zero() {
    let period = 5.0e-6; // 200 kHz
    let v_in = 12.0;

    // 1. SEPIC CCM (4th order, M = D/(1-D), dual ripples, RHP zero)
    {
        let duty = 0.40;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let d_an = net.node("d_an");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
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

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        let plan = ShootingPssPlan::compile(&net, &cfg).expect("compile sepic ccm");
        let (traj, pss_res) = plan.solve_single(&[]).expect("shoot sepic ccm");
        assert!(pss_res.converged);

        let out_arena = Arena::new(4);
        let req = PowerSsaRequest::new(vout, GND, &[]);
        let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req)
            .expect("sepic ccm approx");

        assert_eq!(
            res.state_count, 4,
            "expected 4th-order state space for SEPIC"
        );
        assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
        assert!(
            res.conversion_ratio.certified,
            "SEPIC M(D) not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            res.conversion_ratio.rel_error,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
        let expected_m = duty / (1.0 - duty);
        assert!(
            ((res.conversion_ratio.approx_value - expected_m) / expected_m).abs() < 0.02,
            "expected SEPIC M(D) ~ {expected_m:.4}, got {:.4} (latex={})",
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
        assert_eq!(res.inductor_ripples.len(), 2);
        for (name, r) in &res.inductor_ripples {
            assert!(
                r.certified,
                "SEPIC inductor ripple {name} not certified: rel={:.3e}, oracle={:.4}, approx={:.4}",
                r.rel_error, r.oracle_value, r.approx_value
            );
        }
        let g_vd = res.control_to_output.as_ref().expect("SEPIC G_vd(s)");
        assert!(
            g_vd.certified,
            "SEPIC G_vd(s) not certified: rel={:.3e}, db={:?}, latex={}",
            g_vd.rel_error, g_vd.err_db, g_vd.latex
        );
        let rhpz = res.rhp_zero.as_ref().expect("expected SEPIC RHP zero");
        assert!(
            rhpz.certified && rhpz.approx_value > 0.0,
            "SEPIC RHP zero failed: rel={:.3e}, oracle={:.2}, approx={:.2}, latex={}",
            rhpz.rel_error,
            rhpz.oracle_value,
            rhpz.approx_value,
            rhpz.latex
        );
        assert!(
            !rhpz.latex.contains("V_{in}") && rhpz.latex.len() < 120,
            "expected compact SEPIC CCM RHP zero without V_in, got len={} latex={}",
            rhpz.latex.len(),
            rhpz.latex
        );

        let med_ms = median_ms_of_15(|| {
            let _ = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
        });
        #[cfg(not(debug_assertions))]
        assert!(
            med_ms < 0.50,
            "SEPIC borrowed PowerSSA median exceeded 0.50 ms: {med_ms:.3} ms"
        );
        #[cfg(debug_assertions)]
        assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
    }

    // 2. SEPIC DCM (diode current returns to 0 in interval 3)
    {
        let duty = 0.35;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let d_an = net.node("d_an");
        let vout = net.node("vout");

        net.add_vsrc(vin_n, GND, v_in);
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
        net.add_inductor(vin_n, sw, 40.0e-6);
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
        net.add_capacitor(sw, d_an, 4.7e-6);
        net.add_inductor(d_an, GND, 40.0e-6);
        net.add_diode(
            d_an,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.01),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 4.7e-6);
        net.add_resistor(vout, GND, 120.0);

        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Bdf2)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 60;
        let out_arena = Arena::new(4);
        let res = approx_power_ssa(
            &out_arena,
            &net,
            &cfg,
            &PowerSsaRequest::new(vout, GND, &[]),
        )
        .expect("sepic dcm approx");

        assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerDcm);
        assert!(
            res.conversion_ratio.certified,
            "SEPIC DCM M not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
            res.conversion_ratio.rel_error,
            res.conversion_ratio.oracle_value,
            res.conversion_ratio.approx_value,
            res.conversion_ratio.latex
        );
    }
}

#[test]
fn synchronous_buck_ccm_complementary_switches_zero_diodes() {
    let period = 2.0e-6; // 500 kHz
    let duty = 0.50;
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl_hs = net.node("ctrl_hs");
    let ctrl_ls = net.node("ctrl_ls");
    let sw = net.node("sw");
    let vout = net.node("vout");

    net.add_vsrc(vin_n, GND, v_in);
    // High-side gate pulse: sharp symmetric edges so effective duty tracks D=0.50
    net.add_vsrc_pulse(
        ctrl_hs,
        GND,
        0.0,
        5.0,
        0.04 * period,
        0.002 * period,
        0.002 * period,
        (duty - 0.002) * period,
        period,
    );
    // Complementary low-side gate pulse (inverted from HS, zero shoot-through deadtime kickback)
    net.add_vsrc_pulse(
        ctrl_ls,
        GND,
        5.0,
        0.0,
        0.04 * period,
        0.002 * period,
        0.002 * period,
        (duty - 0.002) * period,
        period,
    );
    net.add_smooth_switch(
        vin_n,
        sw,
        ctrl_hs,
        GND,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.15),
    )
    .unwrap();
    net.add_smooth_switch(
        GND,
        sw,
        ctrl_ls,
        GND,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.15),
    )
    .unwrap();
    net.add_inductor(sw, vout, 22.0e-6);
    net.add_capacitor(vout, GND, 22.0e-6);
    net.add_resistor(vout, GND, 4.0);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let out_arena = Arena::new(4);
    let res = approx_power_ssa(
        &out_arena,
        &net,
        &cfg,
        &PowerSsaRequest::new(vout, GND, &[]),
    )
    .expect("sync buck approx");

    assert_eq!(res.conversion_ratio.active_regime, ActiveRegime::PowerCcm);
    assert!(
        res.conversion_ratio.certified,
        "Sync Buck M(D) not certified: rel={:.3e}, oracle={:.4}, approx={:.4}, latex={}",
        res.conversion_ratio.rel_error,
        res.conversion_ratio.oracle_value,
        res.conversion_ratio.approx_value,
        res.conversion_ratio.latex
    );
    assert!(
        res.inductor_ripple.certified,
        "Sync Buck dI_L not certified: rel={:.3e}, oracle={:.4}, approx={:.4}",
        res.inductor_ripple.rel_error,
        res.inductor_ripple.oracle_value,
        res.inductor_ripple.approx_value
    );
    assert!(
        res.output_ripple.certified,
        "Sync Buck dV_o not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}",
        res.output_ripple.rel_error, res.output_ripple.oracle_value, res.output_ripple.approx_value
    );
}
