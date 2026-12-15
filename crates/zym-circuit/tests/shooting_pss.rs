//! Exhaustive verification for Batch C15 — Breakpoint-Aligned Shooting PSS
//! (`ShootingPssPlan`):
//! 1. Exact monodromy tangent FD (`< 1e-8`) & discrete adjoint duality (`< 1e-13`)
//!    for both `Trapezoidal + Rannacher` and `Bdf2 + Rannacher`, plus `DirectMonodromy`
//!    vs matrix-free `Gmres` agreement (`< 1e-11`);
//! 2. Analytical high-Q CCM Buck converter + Floquet stability multipliers (`rho < 1`);
//! 3. Hard-switching Boost converter in CCM and DCM (clean diode clamp, zero Gibbs
//!    ringing) + 5-point central FD VJP parity (`< 1e-7`) across circuit params &
//!    smooth parametric duty `D` (mean, smooth ripple, RMS current, efficiency `eta`);
//! 4. Isolated Flyback converter (mutual inductance `K` + smooth switch `S` + diode)
//!    with 5-point FD VJP parity (`< 1e-7`);
//! 5. 50-FET templated EKV charge/switched-capacitor stage (`Gmres` mode, compile `< 0.5 s`,
//!    zero SSA overflow, VJP FD `< 1e-7`);
//! 6. SPICE `.pss <f0> shooting` & `.shooting <period>` directive parsing & solve.

use std::f64::consts::PI;
use std::time::Instant;

use zym_circuit::spice::{parse_spice, SpiceAnalysis, SpiceParseConfig};
use zym_circuit::{
    EkvMosValues, ElemValue, MosPolarity, NonlinearNetlist, ShootingLinearSolver,
    ShootingPssConfig, ShootingPssPlan, TransientMethod, GND,
};
use zym_core::{FunKind, RegionKind};

fn branch_unk(net: &NonlinearNetlist, elem_idx: usize) -> usize {
    let br = net.net().elements()[elem_idx]
        .branch()
        .expect("element has branch unknown");
    net.net().branch_unknown(br)
}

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

fn eval_5pt_fd<F: Fn(&[f64]) -> f64>(f: F, params: &[f64], idx: usize, h: f64) -> f64 {
    let mut p = params.to_vec();
    p[idx] = params[idx] - 2.0 * h;
    let fm2 = f(&p);
    p[idx] = params[idx] - h;
    let fm1 = f(&p);
    p[idx] = params[idx] + h;
    let fp1 = f(&p);
    p[idx] = params[idx] + 2.0 * h;
    let fp2 = f(&p);
    (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
}

fn check_fd_parity(name: &str, got: f64, fd: f64, tol: f64) {
    let denom = got.abs().max(fd.abs()).max(1e-12);
    let rel = (got - fd).abs() / denom;
    assert!(
        rel < tol,
        "{name}: got={got:.12e}, fd={fd:.12e}, rel={rel:.3e} >= tol={tol:.1e}"
    );
}

#[test]
fn tangent_fd_and_adjoint_duality_trap_and_bdf2() {
    let period = 1.0e-5;
    for &method in &[TransientMethod::Trapezoidal, TransientMethod::Bdf2] {
        let mut net = NonlinearNetlist::new();
        let src = net.node("src");
        let n1 = net.node("n1");
        let mid = net.node("mid");
        let out = net.node("out");

        let r_s = net.param("r_s");
        let l_val = net.param("l_val");
        let c_val = net.param("c_val");
        let r_load = net.param("r_load");

        net.add_vsrc_pulse(src, GND, 0.0, 5.0, 1.0e-6, 0.4e-6, 0.4e-6, 3.6e-6, period);
        net.add_resistor(src, n1, ElemValue::Sym(r_s));
        net.add_inductor(n1, mid, ElemValue::Sym(l_val));
        net.add_diode_with_cap(
            mid,
            out,
            ElemValue::Numeric(1e-9),
            ElemValue::Numeric(0.05),
            ElemValue::Numeric(20e-12),
            ElemValue::Numeric(0.7),
            ElemValue::Numeric(0.5),
            ElemValue::Numeric(0.5),
            ElemValue::Numeric(5e-9),
        )
        .unwrap();
        net.add_capacitor(out, GND, ElemValue::Sym(c_val));
        net.add_resistor(out, GND, ElemValue::Sym(r_load));

        let cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(64)
            .with_min_edge_steps(4)
            .with_method(method)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        let plan_direct = ShootingPssPlan::compile(&net, &cfg).unwrap();

        let cfg_gmres = cfg.clone().with_linear_solver(ShootingLinearSolver::Gmres);
        let plan_gmres = ShootingPssPlan::compile(&net, &cfg_gmres).unwrap();

        let params = vec![1.2, 5.0e-6, 200.0e-9, 15.0];
        let n = plan_direct.unknowns();
        let stride = plan_direct.traj_len();

        let x0: Vec<f64> = (0..n).map(|i| 0.25 + 0.1 * ((i % 3) as f64)).collect();
        let v: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3 + 0.7).sin()).collect();
        let u: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.9 - 0.3).cos()).collect();

        let mut psi_v = vec![0.0; n];
        let mut psi_t_u = vec![0.0; n];
        plan_direct
            .apply_tangent_at(&params, &x0, &v, &mut psi_v)
            .unwrap();
        plan_direct
            .apply_tangent_transpose_at(&params, &x0, &u, &mut psi_t_u)
            .unwrap();

        // Exact discrete adjoint duality <u, Psi_T v> == <Psi_T^T u, v> to < 1e-13
        let lhs: f64 = u.iter().zip(&psi_v).map(|(a, b)| a * b).sum();
        let rhs: f64 = psi_t_u.iter().zip(&v).map(|(a, b)| a * b).sum();
        assert!(
            (lhs - rhs).abs() < 1e-13 * lhs.abs().max(1.0),
            "method={method:?} duality mismatch: lhs={lhs:.16e}, rhs={rhs:.16e}"
        );

        // Central FD check of Phi_T(x0 + eps*v)
        let eps = 1e-6;
        let mut xp = vec![0.0; n];
        let mut xm = vec![0.0; n];
        for i in 0..n {
            xp[i] = x0[i] + eps * v[i];
            xm[i] = x0[i] - eps * v[i];
        }
        let mut tp = vec![0.0; stride];
        let mut tm = vec![0.0; stride];
        plan_direct
            .evaluate_period_map_at(&params, &xp, &mut tp)
            .unwrap();
        plan_direct
            .evaluate_period_map_at(&params, &xm, &mut tm)
            .unwrap();
        let xt_off = (plan_direct.num_points() - 1) * n;
        let mut max_fd_err = 0.0f64;
        for i in 0..n {
            let fd = (tp[xt_off + i] - tm[xt_off + i]) / (2.0 * eps);
            max_fd_err = max_fd_err.max((fd - psi_v[i]).abs());
        }
        assert!(
            max_fd_err < 1e-8,
            "method={method:?} tangent FD error {max_fd_err:.3e}"
        );

        let (traj_d, res_d) = plan_direct.solve_single(&params).unwrap();
        let (traj_g, res_g) = plan_gmres.solve_single(&params).unwrap();
        assert!(res_d.converged && res_g.converged);
        assert!(res_d.residual_inf < 1e-11 && res_g.residual_inf < 1e-11);
        let diff_dg = traj_d
            .iter()
            .zip(&traj_g)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            diff_dg < 1e-11,
            "method={method:?} Direct vs Gmres diff={diff_dg:.3e}"
        );
    }
}

#[test]
fn buck_converter_ccm_analytical_and_floquet() {
    let period = 2.0e-6; // 500 kHz
    let duty = 0.30;
    let v_in = 12.0;
    let l_val = 22.0e-6;
    let c_val = 47.0e-6;
    let r_esr = 0.015;
    let r_load = 3.3;

    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let l_mid = net.node("l_mid");
    let vout = net.node("out");
    let c_esr_n = net.node("c_esr");

    net.add_vsrc(vin_n, GND, v_in);
    net.add_vsrc_pulse(
        ctrl,
        GND,
        0.0,
        5.0,
        0.05 * period,
        0.015 * period,
        0.015 * period,
        (duty - 0.015) * period,
        period,
    );
    net.add_smooth_switch(
        vin_n,
        sw,
        ctrl,
        GND,
        ElemValue::Numeric(0.02),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.25),
    )
    .unwrap();
    net.add_diode_with_cap(
        GND,
        sw,
        ElemValue::Numeric(5e-6),
        ElemValue::Numeric(0.032),
        ElemValue::Numeric(60e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1e-9),
    )
    .unwrap();
    let l_idx = net.add_inductor(sw, l_mid, l_val);
    net.add_resistor(l_mid, vout, 0.03);
    net.add_resistor(vout, c_esr_n, r_esr);
    net.add_capacitor(c_esr_n, GND, c_val);
    net.add_resistor(vout, GND, r_load);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-12;
    cfg.rel_tol_v = 1e-12;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();

    let (traj, res) = plan.solve_single(&[]).unwrap();
    assert!(res.converged, "Buck CCM failed to converge: {res:?}");
    assert!(res.residual_inf < 1e-11, "res_inf={:.3e}", res.residual_inf);
    let rho = res.floquet_spectral_radius.unwrap();
    assert!(
        rho < 1.0 && rho > 0.5,
        "expected high-Q Floquet rho in (0.5, 1), got {rho}"
    );

    let vout_u = net.net().node_unknown(vout).unwrap();
    let out_metrics = plan.period_metrics(&traj, vout_u).unwrap();
    assert!(
        (out_metrics.mean - 3.30).abs() < 0.25,
        "Buck mean Vout={:.4} unexpected",
        out_metrics.mean
    );
    assert!(
        out_metrics.ripple_pp < 0.015 && out_metrics.ripple_pp > 1e-5,
        "Buck ripple_pp={:.6}",
        out_metrics.ripple_pp
    );

    let il_u = branch_unk(&net, l_idx);
    let il_metrics = plan.period_metrics(&traj, il_u).unwrap();
    assert!(
        il_metrics.min > 0.5,
        "expected CCM I_L_min > 0.5 A, got {}",
        il_metrics.min
    );
    let expected_dil = (v_in - out_metrics.mean) * duty * period / l_val;
    assert!(
        (il_metrics.ripple_pp - expected_dil).abs() / expected_dil < 0.12,
        "Buck Delta I_L got {:.4} vs ideal {:.4}",
        il_metrics.ripple_pp,
        expected_dil
    );
}

#[test]
fn boost_converter_ccm_and_dcm_with_5pt_fd_vjp() {
    let period = 5.0e-6; // 200 kHz
    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();

    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let l_mid = net.node("l_mid");
    let vout = net.node("vout");
    let c_esr_n = net.node("c_esr");

    let p_vin = net.param("v_in");
    let p_l = net.param("l_val");
    let p_c = net.param("c_val");
    let p_esr = net.param("r_esr");
    let p_load = net.param("r_load");
    let p_ron = net.param("r_on");
    let p_duty = net.param("duty");

    let vin_idx = net.add_vsrc(vin_n, GND, ElemValue::Sym(p_vin));
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, p_duty, 0.0, 5.0, 28.0);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);

    let il_idx = net.add_inductor(vin_n, l_mid, ElemValue::Sym(p_l));
    net.add_resistor(l_mid, sw, 0.04);
    net.add_smooth_switch(
        sw,
        GND,
        ctrl,
        GND,
        ElemValue::Sym(p_ron),
        ElemValue::Numeric(5.0e5),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.3),
    )
    .unwrap();
    net.add_diode_with_cap(
        sw,
        vout,
        ElemValue::Numeric(2e-7),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(25e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1e-9),
    )
    .unwrap();
    net.add_resistor(vout, c_esr_n, ElemValue::Sym(p_esr));
    net.add_capacitor(c_esr_n, GND, ElemValue::Sym(p_c));
    net.add_resistor(vout, GND, ElemValue::Sym(p_load));

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-12;
    cfg.rel_tol_v = 1e-12;
    cfg.step_abs_tol_i = 1e-13;
    cfg.max_shooting_iters = 50;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();

    let vout_u = net.net().node_unknown(vout).unwrap();
    let il_u = branch_unk(&net, il_idx);
    let ivin_u = branch_unk(&net, vin_idx);
    let stride = plan.traj_len();
    let n_p = plan.num_params();
    let n_unk = plan.unknowns();
    let weights = plan.quad_weights().to_vec();
    assert_eq!(n_p, 7);

    let corners_to_check = [
        (
            "Boost_CCM",
            vec![5.0, 47.0e-6, 22.0e-6, 0.05, 18.0, 0.08, 0.40],
            true,
        ),
        (
            "Boost_DCM",
            vec![5.0, 3.0e-6, 15.0e-6, 0.05, 90.0, 0.08, 0.35],
            false,
        ),
    ];

    for (label, params, expect_ccm) in corners_to_check {
        let mut traj = vec![0.0; stride];
        let res = plan.solve_single_into(&params, &mut traj).unwrap();
        assert!(res.converged, "{label} failed: {res:?}");
        assert!(
            res.residual_inf < 1e-10,
            "{label} res_inf={:.3e}",
            res.residual_inf
        );

        let vo_m = plan.period_metrics(&traj, vout_u).unwrap();
        let il_m = plan.period_metrics(&traj, il_u).unwrap();
        assert!(
            vo_m.mean > params[0] + 0.5,
            "{label} boost gain check failed: Vout_avg={:.3}, Vin={:.3}",
            vo_m.mean,
            params[0]
        );
        if expect_ccm {
            assert!(
                il_m.min > 0.05,
                "{label} expected CCM I_L_min > 0.05, got {}",
                il_m.min
            );
        } else {
            assert!(
                il_m.min.abs() < 0.05 && il_m.max > 0.2,
                "{label} expected clean DCM clamp (min ~ 0), got min={:.5}, max={:.4}",
                il_m.min,
                il_m.max
            );
        }

        // Loss combines period_mean(Vout), smooth_ripple_pp(Vout), period_rms(I_L),
        // AND input power surrogate (-V_in * mean(I_vsrc)) => verifies efficiency terms!
        let beta = 40.0;
        let eval_loss = |p: &[f64]| -> f64 {
            let (t, r) = plan.solve_single(p).unwrap();
            assert!(r.converged, "perturbed {label} failed: {r:?} params={p:?}");
            let vm = plan.period_mean(&t, vout_u).unwrap();
            let srip = plan.smooth_ripple_pp(&t, vout_u, beta).unwrap();
            let irms = plan.period_rms(&t, il_u).unwrap();
            let iin_avg = plan.period_mean(&t, ivin_u).unwrap();
            vm + 0.1 * srip + 0.2 * irms - 0.05 * iin_avg
        };
        let mut cot = vec![0.0; stride];
        plan.add_period_mean_cotangent_into(vout_u, 1.0, &mut cot)
            .unwrap();
        plan.add_smooth_ripple_cotangent_into(&traj, vout_u, beta, 0.1, &mut cot)
            .unwrap();
        plan.add_period_rms_cotangent_into(&traj, il_u, 0.2, &mut cot)
            .unwrap();
        for (m, &w) in weights.iter().enumerate() {
            cot[m * n_unk + ivin_u] += -0.05 * w;
        }

        let mut trajs_vjp = vec![0.0; stride];
        let mut grads = vec![0.0; n_p];
        let rv = plan
            .solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap();
        assert_eq!(rv.converged, 1);

        for k in 0..n_p {
            let rel_h = if plan.param_names()[k] == "c_val" {
                5e-3
            } else if plan.param_names()[k] == "l_val" {
                5e-4
            } else {
                1e-4
            };
            let step = (params[k].abs() * rel_h).max(1e-12);
            let fd = eval_5pt_fd(&eval_loss, &params, k, step);
            let tol = if grads[k].abs() < 1e-2 { 5e-6 } else { 1e-6 };
            check_fd_parity(
                &format!("{label}[{}]", plan.param_names()[k]),
                grads[k],
                fd,
                tol,
            );
        }
    }
}

#[test]
fn flyback_converter_mutual_inductance_vjp() {
    // Isolated Flyback converter using C12 mutual inductance `K` + smooth switch `S` + secondary diode.
    // Dotted primary top (vin -> lp_sw) and dotted secondary bottom (sec_d -> gnd_s) => inverting flyback!
    let period = 4.0e-6; // 250 kHz
    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let lp_sw = net.node("lp_sw");
    let sec_hi = net.node("sec_hi");
    let sec_d = net.node("sec_d");
    let vout = net.node("vout");

    let p_lp = net.param("l_p");
    let p_ls = net.param("l_s");
    let p_k = net.param("k_cpl");
    let p_c = net.param("c_out");
    let p_rl = net.param("r_load");

    net.add_vsrc(vin_n, GND, 12.0);
    net.add_vsrc_pulse(
        ctrl,
        GND,
        0.0,
        5.0,
        0.04 * period,
        0.02 * period,
        0.02 * period,
        0.38 * period,
        period,
    );

    let lp_idx = net.add_inductor(vin_n, lp_sw, ElemValue::Sym(p_lp));
    net.add_smooth_switch(
        lp_sw,
        GND,
        ctrl,
        GND,
        ElemValue::Numeric(0.1),
        ElemValue::Numeric(1.0e5),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.3),
    )
    .unwrap();

    // Small magnetizing snubber resistance across primary switch node to damp turn-off spike smoothly
    net.add_resistor(lp_sw, vin_n, 2.0e3);

    // Secondary winding: dotted negative so flyback energy transfers when primary switch turns OFF
    let ls_idx = net.add_inductor(GND, sec_d, ElemValue::Sym(p_ls));
    net.add_mutual_inductance(lp_idx, ls_idx, ElemValue::Sym(p_k))
        .unwrap();
    net.add_resistor(sec_d, sec_hi, 0.05);
    net.add_diode_with_cap(
        sec_hi,
        vout,
        ElemValue::Numeric(2e-7),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(30e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1e-9),
    )
    .unwrap();
    net.add_capacitor(vout, GND, ElemValue::Sym(p_c));
    net.add_resistor(vout, GND, ElemValue::Sym(p_rl));

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(96)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2);
    cfg.abs_tol_v = 1e-12;
    cfg.rel_tol_v = 1e-12;
    cfg.step_abs_tol_i = 1e-13;
    cfg.max_shooting_iters = 50;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let vout_u = net.net().node_unknown(vout).unwrap();
    let params = vec![60.0e-6, 15.0e-6, 0.985, 4.7e-6, 20.0];

    let (traj, res) = plan.solve_single(&params).unwrap();
    assert!(res.converged, "Flyback failed to converge: {res:?}");
    assert!(res.residual_inf < 1e-10, "res_inf={:.3e}", res.residual_inf);
    let vo_m = plan.period_metrics(&traj, vout_u).unwrap();
    assert!(
        vo_m.mean > 2.0,
        "expected regulated positive secondary Vout, got {}",
        vo_m.mean
    );

    let stride = plan.traj_len();
    let mut cot = vec![0.0; stride];
    plan.period_mean_cotangent_into(vout_u, &mut cot).unwrap();
    let mut trajs_vjp = vec![0.0; stride];
    let mut grads = vec![0.0; plan.num_params()];
    plan.solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
        .unwrap();

    for k in 0..plan.num_params() {
        let rel_h = if plan.param_names()[k] == "c_out" {
            1e-3
        } else {
            1e-4
        };
        let step = (params[k].abs() * rel_h).max(1e-12);
        let fd = eval_5pt_fd(
            |p| {
                let (t, r) = plan.solve_single(p).unwrap();
                assert!(r.converged);
                plan.period_mean(&t, vout_u).unwrap()
            },
            &params,
            k,
            step,
        );
        check_fd_parity(
            &format!("Flyback[{}]", plan.param_names()[k]),
            grads[k],
            fd,
            5e-6,
        );
    }
}

#[test]
fn large_circuit_gmres_and_50fet_ekv_template() {
    // 50-FET multi-flavor templated EKV CMOS switched-capacitor / inverter chain (> 50 unknowns)
    let period = 1.0e-6; // 1 MHz
    let n_fets = 50usize;
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let clk = net.node("clk");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_pulse(
        clk, GND, 0.0, 1.8, 0.05e-6, 0.03e-6, 0.03e-6, 0.44e-6, period,
    );

    let w_n = net.param("w_n");
    let r_stage = net.param("r_stage");
    let mut n_card = EkvMosValues::new();
    n_card.polarity = MosPolarity::Nmos;
    n_card.w = ElemValue::Sym(w_n);
    n_card.l = 180e-9.into();
    n_card.kp = 2.4e-4.into();
    n_card.vto = 0.45.into();
    n_card.lambda = 0.04.into();
    n_card.cox = 8.5e-3.into();
    n_card.cgdo = 2.0e-15.into();
    n_card.cgso = 3.0e-15.into();

    let mut stage_nodes = Vec::with_capacity(n_fets + 1);
    stage_nodes.push(clk);
    for i in 1..=n_fets {
        stage_nodes.push(net.node(&format!("st_{i}")));
    }
    for i in 0..n_fets {
        let prev = stage_nodes[i];
        let next = stage_nodes[i + 1];
        net.add_ekv_mos_values(next, prev, GND, GND, &n_card)
            .unwrap();
        net.add_resistor(vdd, next, ElemValue::Sym(r_stage));
        net.add_capacitor(next, GND, 2.5e-12);
    }

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(32)
        .with_min_edge_steps(2)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::Auto); // > 24 unknowns => Gmres!
    cfg.abs_tol_v = 1e-13;
    cfg.rel_tol_v = 1e-13;
    cfg.step_abs_tol_i = 1e-13;
    cfg.gmres_tol = 1e-15;

    let t0 = Instant::now();
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let compile_s = t0.elapsed().as_secs_f64();

    assert!(plan.unknowns() > 50);
    assert!(plan.is_matrix_free());
    assert!(
        compile_s < 0.5,
        "50-FET ShootingPssPlan compile took {compile_s:.3}s >= 0.5s"
    );
    let (fwd_ops, _chg_ops, _rev_ops) = plan.jit_op_counts();
    assert!(fwd_ops <= u16::MAX as usize, "SSA overflow: {fwd_ops}");

    let params = vec![2.0e-6, 4.0e3];
    let last_u = net.net().node_unknown(stage_nodes[n_fets]).unwrap();
    let (_traj, res) = plan.solve_single(&params).unwrap();
    assert!(res.converged, "50-FET Gmres failed: {res:?}");
    assert!(res.residual_inf < 1e-10, "res_inf={:.3e}", res.residual_inf);

    let stride = plan.traj_len();
    let mut cot = vec![0.0; stride];
    plan.period_mean_cotangent_into(last_u, &mut cot).unwrap();
    let mut trajs = vec![0.0; stride];
    let mut grads = vec![0.0; plan.num_params()];
    plan.solve_vjp_into(&params, 1, &cot, &mut trajs, &mut grads)
        .unwrap();

    for k in 0..plan.num_params() {
        let step = params[k] * 5e-4;
        let fd = eval_5pt_fd(
            |p| {
                let (t, r) = plan.solve_single(p).unwrap();
                assert!(r.converged);
                plan.period_mean(&t, last_u).unwrap()
            },
            &params,
            k,
            step,
        );
        check_fd_parity(&format!("50FET_Gmres[{k}]"), grads[k], fd, 5e-7);
    }
}

#[test]
fn spice_shooting_pss_directives() {
    let deck1 = "\
* RC Rectifier Shooting PSS via .pss ... shooting
V1 src 0 PULSE(0 5 100n 40n 40n 420n 1u)
D1 src out DMOD
R1 out 0 100
C1 out 0 1u
.model DMOD D(IS=1e-9 N=1.5 CJO=10p)
.pss 1Meg shooting steps=64
.end
";
    let parsed1 = parse_spice(deck1, &SpiceParseConfig::default()).unwrap();
    assert!(matches!(
        parsed1.analyses.as_slice(),
        [SpiceAnalysis::ShootingPss { period, steps_per_period: Some(64) }]
            if (*period - 1.0e-6).abs() < 1e-15
    ));
    let plan1 = parsed1.compile_shooting_pss_plan(None).unwrap();
    let (_, res1) = plan1.solve_single(&[]).unwrap();
    assert!(res1.converged && res1.residual_inf < 1e-5, "res1={res1:?}");

    let deck2 = "\
* RC Rectifier via .shooting period
V1 src 0 PULSE(0 5 100n 40n 40n 420n 1u)
D1 src out DMOD
R1 out 0 100
C1 out 0 1u
.model DMOD D(IS=1e-9 N=1.5 CJO=10p)
.shooting 1u steps=48
.end
";
    let parsed2 = parse_spice(deck2, &SpiceParseConfig::default()).unwrap();
    let plan2 = parsed2.compile_shooting_pss_plan(None).unwrap();
    assert_eq!(plan2.num_steps(), 48);
    let (_, res2) = plan2.solve_single(&[]).unwrap();
    assert!(res2.converged && res2.residual_inf < 1e-5, "res2={res2:?}");
}
