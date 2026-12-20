use std::f64::consts::PI;
use std::time::Instant;

use zym_circuit::approx::{
    size_power_converter_from_plan, ActiveRegime, DesignVar, PowerSizingRequest, SpecTarget,
    VarScale,
};
use zym_circuit::{
    ElemValue, NonlinearNetlist, ShootingLinearSolver, ShootingPssConfig, ShootingPssPlan,
    TransientMethod, GND,
};
use zym_core::{Arena, FunKind, RegionKind};

fn smooth_gate_expr(
    net: &mut NonlinearNetlist,
    time_sym: zym_core::SymbolId,
    period: f64,
    duty_sym: zym_core::SymbolId,
    v_off: f64,
    v_on: f64,
    sharpness: f64,
) -> zym_core::ExprId {
    let omega_e = net.real_expr((2.0 * PI) / period).unwrap();
    let pi_e = net.real_expr(PI).unwrap();
    let k_e = net.real_expr(sharpness).unwrap();
    let half_e = net.real_expr(0.5).unwrap();
    let span_e = net.real_expr(v_on - v_off).unwrap();
    let voff_e = net.real_expr(v_off).unwrap();

    let arena = net.arena();
    let t = arena.intern_sym(RegionKind::Base, time_sym);
    let d = arena.intern_sym(RegionKind::Base, duty_sym);
    let phase = arena.mul(RegionKind::Base, &[omega_e, t]);
    let c_phase = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[phase]);
    let half_d = arena.mul(RegionKind::Base, &[pi_e, d]);
    let c_thresh = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[half_d]);
    let neg_ct = arena.neg(RegionKind::Base, c_thresh);
    let diff = arena.add(RegionKind::Base, &[c_phase, neg_ct]);
    let arg = arena.mul(RegionKind::Base, &[k_e, diff]);
    let th = arena.intern_fun(RegionKind::Base, FunKind::Tanh, &[arg]);
    let th_p1 = arena.add(RegionKind::Base, &[th, zym_core::ExprId::ONE]);
    let gate01 = arena.mul(RegionKind::Base, &[half_e, th_p1]);
    let scaled = arena.mul(RegionKind::Base, &[span_e, gate01]);
    arena.add(RegionKind::Base, &[voff_e, scaled])
}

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

fn build_parametric_boost() -> (
    NonlinearNetlist,
    ShootingPssPlan,
    zym_circuit::NodeId,
    usize,
    f64,
) {
    let period = 5.0e-6; // 200 kHz
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let vout = net.node("vout");

    let d_sym = net.param("D");
    let l_sym = net.param("L");
    let c_sym = net.param("C");

    net.add_vsrc(vin_n, GND, v_in);
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, d_sym, 0.0, 5.0, 10.0);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);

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

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(256)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    (net, plan, vout, l_idx, period)
}

#[test]
fn boost_ccm_shooting_gradient_check_and_warm_vs_cold_sizing() {
    let (net, plan, vout, l_idx, period) = build_parametric_boost();
    let v_in = 12.0;
    let f_sw = 1.0 / period;

    // 1. Verify ShootingPssPlan mean & smooth_ripple VJP gradients vs central FD
    let by_name = |nm: &str| match nm {
        "D" => 0.45,
        "L" => 50.0e-6,
        "C" => 47.0e-6,
        other => panic!("unexpected param {other}"),
    };
    let test_p: Vec<f64> = plan.param_names().iter().map(|n| by_name(n)).collect();
    let n_unk = plan.unknowns();
    let traj_len = plan.traj_len();
    let vout_u = net.net().node_unknown(vout).unwrap();
    let il_br = net.net().elements()[l_idx].branch().unwrap();
    let il_u = net.net().branch_unknown(il_br);
    let mut traj = vec![0.0; traj_len];
    let r0 = plan.solve_single_into(&test_p, &mut traj).unwrap();
    assert!(r0.converged);

    let mut cot = vec![0.0; traj_len];
    plan.period_mean_cotangent_into(vout_u, &mut cot).unwrap();
    plan.add_smooth_ripple_cotangent_into(&traj, il_u, 20.0, 0.5, &mut cot)
        .unwrap();
    let mut g_vjp = vec![0.0; test_p.len()];
    plan.solve_vjp_from_traj_into(&test_p, 1, &traj, &cot, &mut g_vjp)
        .unwrap();
    for k in 0..test_p.len() {
        let h = test_p[k] * 1e-5;
        let eval_fn = |val: f64| -> f64 {
            let mut p = test_p.clone();
            p[k] = val;
            let mut tr = vec![0.0; traj_len];
            plan.solve_single_into(&p, &mut tr).unwrap();
            let mv = plan.period_metrics(&tr, vout_u).unwrap().mean;
            let ri = plan.smooth_ripple_pp(&tr, il_u, 20.0).unwrap();
            mv + 0.5 * ri
        };
        let fd = (eval_fn(test_p[k] + h) - eval_fn(test_p[k] - h)) / (2.0 * h);
        let rel = (g_vjp[k] - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "Boost VJP mismatch p[{k}] ({}): {} vs {fd}",
            plan.param_names()[k],
            g_vjp[k]
        );
    }
    let _ = n_unk;

    // 2. Closed-loop sizing (D, L, C) to hit V_out = 24 V, Delta_IL <= 0.8 A, Delta_Vo <= 0.08 V
    let design_vars = vec![
        DesignVar::new("D", 0.15, 0.75, VarScale::Logit),
        DesignVar::new("L", 10.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("C", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("v_out", 24.0, 0.25),
        SpecTarget::le("delta_il", 0.80, 0.04),
        SpecTarget::le("delta_vo", 0.08, 0.005),
    ];

    let out_arena = Arena::new(4);
    let mut req_warm =
        PowerSizingRequest::new(v_in, vout, f_sw, design_vars.clone(), specs.clone(), &[]);
    req_warm.inductor_elem_idx = Some(l_idx);
    req_warm.duty_param_name = Some("D".into());
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let res_warm =
        size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).expect("boost warm");
    assert!(
        res_warm.all_specs_met,
        "Boost warm sizing failed specs: metrics={:#?} opt={:?}",
        res_warm.metrics, res_warm.opt_params
    );
    assert!(
        !res_warm.symbolic_trace.is_empty(),
        "expected symbolic_trace for Boost"
    );
    assert!(
        !res_warm.final_reports.is_empty()
            && res_warm
                .final_reports
                .iter()
                .all(|r| r.certified && r.active_regime == ActiveRegime::PowerCcm),
        "expected certified PowerCcm final_reports: {:?}",
        res_warm
            .final_reports
            .iter()
            .map(|r| (r.certified, r.active_regime.tag(), &r.latex))
            .collect::<Vec<_>>()
    );

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;
    let res_cold =
        size_power_converter_from_plan(&net, &plan, &req_cold, &out_arena).expect("boost cold");
    assert_eq!(
        res_cold.warm_start_ms, 0.0,
        "Boost cold mode must report warm_start_ms == 0.0, got {}",
        res_cold.warm_start_ms
    );
    assert!(
        res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters,
        "Boost warm iters ({}) > cold ({})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );

    let med_ms = median_ms_of_15(|| {
        let _ = size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 40.0,
        "Boost borrowed sizing exceeded 40 ms: {med_ms:.2} ms (warm iters={}, cold iters={})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 3000.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn sepic_4th_order_ccm_sizing_and_speed() {
    let period = 5.0e-6; // 200 kHz
    let f_sw = 1.0 / period;
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let d_an = net.node("d_an");
    let vout = net.node("vout");

    let d_sym = net.param("D");
    let l1_sym = net.param("L_1");
    let c_o_sym = net.param("C_o");

    net.add_vsrc(vin_n, GND, v_in);
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, d_sym, 0.0, 5.0, 7.5);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);

    let l1_idx = net.add_inductor(vin_n, sw, ElemValue::Sym(l1_sym));
    net.add_smooth_switch(
        sw,
        GND,
        ctrl,
        GND,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.8),
    )
    .unwrap();
    net.add_capacitor(sw, d_an, 15.0e-6);
    net.add_inductor(d_an, GND, ElemValue::Sym(l1_sym));
    net.add_diode(
        d_an,
        vout,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(5e-3),
    )
    .unwrap();
    net.add_capacitor(vout, GND, ElemValue::Sym(c_o_sym));
    net.add_resistor(vout, GND, 12.0);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(160)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(1)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();

    // Size SEPIC (M = D/(1-D)) to boost 12 V -> 18 V with low ripple
    let design_vars = vec![
        DesignVar::new("D", 0.20, 0.80, VarScale::Logit),
        DesignVar::new("L_1", 20.0e-6, 600.0e-6, VarScale::Log),
        DesignVar::new("C_o", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("v_out", 18.0, 0.25),
        SpecTarget::le("delta_il", 0.70, 0.04),
        SpecTarget::le("delta_vo", 0.06, 0.005),
    ];

    let out_arena = Arena::new(4);
    let mut req_warm =
        PowerSizingRequest::new(v_in, vout, f_sw, design_vars.clone(), specs.clone(), &[]);
    req_warm.inductor_elem_idx = Some(l1_idx);
    req_warm.duty_param_name = Some("D".into());
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let res_warm =
        size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).expect("sepic warm");
    assert!(
        res_warm.all_specs_met,
        "SEPIC warm sizing failed specs: metrics={:#?} opt={:?}",
        res_warm.metrics, res_warm.opt_params
    );
    assert!(!res_warm.symbolic_trace.is_empty());
    assert!(
        !res_warm.final_reports.is_empty()
            && res_warm
                .final_reports
                .iter()
                .all(|r| r.certified && r.active_regime == ActiveRegime::PowerCcm),
        "SEPIC final reports uncertified: {:?}",
        res_warm
            .final_reports
            .iter()
            .map(|r| (
                r.certified,
                r.active_regime.tag(),
                r.oracle_value,
                r.approx_value,
                r.rel_error,
                &r.latex
            ))
            .collect::<Vec<_>>()
    );

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;
    let res_cold =
        size_power_converter_from_plan(&net, &plan, &req_cold, &out_arena).expect("sepic cold");
    assert_eq!(
        res_cold.warm_start_ms, 0.0,
        "SEPIC cold mode must report warm_start_ms == 0.0, got {}",
        res_cold.warm_start_ms
    );
    for st in &res_warm.symbolic_trace {
        assert!(
            !st.solved_expr_latex.contains("-v_{out_target} - 1"),
            "SEPIC trace should not contain unsimplified double negative: {}",
            st.solved_expr_latex
        );
    }
    assert!(
        res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters,
        "SEPIC warm iters ({}) > cold ({})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );

    let med_ms = median_ms_of_15(|| {
        let _ = size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 60.0,
        "SEPIC borrowed sizing exceeded 60 ms: {med_ms:.2} ms (warm iters={}, cold iters={})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 4000.0, "unexpectedly slow: {med_ms:.2} ms");
}
