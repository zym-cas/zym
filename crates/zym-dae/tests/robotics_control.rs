use std::sync::Arc;

use zym_core::{Arena, ExprId, FunKind, RegionKind};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DiscreteAdjointPlan,
    InitialCondition, LinearCoeff, SimdMode, SteadyConfig, SteadyPlan, TimeStepper,
    TransientConfig, TransientPlan,
};

fn sym_e(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn rel_err(a: f64, b: f64) -> f64 {
    let denom = a.abs().max(b.abs()).max(1e-12);
    (a - b).abs() / denom
}

fn build_cart_pole() -> (Arena, DaeCompiledModel) {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);

    let x_id = b.add_differential_state(arena.symbol("x"));
    let v_id = b.add_differential_state(arena.symbol("v"));
    let th_id = b.add_differential_state(arena.symbol("theta"));
    let om_id = b.add_differential_state(arena.symbol("omega"));
    let u_id = b.add_control(arena.symbol("u"));

    let mc_id = b.add_param(arena.symbol("mc"));
    let _mp_id = b.add_param(arena.symbol("mp"));
    let l_id = b.add_param(arena.symbol("L"));
    let g_id = b.add_param(arena.symbol("g"));
    let damp_id = b.add_param(arena.symbol("b"));

    let _ = (x_id, u_id);
    let v = sym_e(&arena, "v");
    let th = sym_e(&arena, "theta");
    let om = sym_e(&arena, "omega");
    let u = sym_e(&arena, "u");
    let mc = sym_e(&arena, "mc");
    let mp = sym_e(&arena, "mp");
    let l = sym_e(&arena, "L");
    let g = sym_e(&arena, "g");
    let _damp = sym_e(&arena, "b");

    let sin_th = arena.intern_fun(RegionKind::Base, FunKind::Sin, &[th]);
    let cos_th = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[th]);
    let two = arena.int(RegionKind::Base, 2);
    let l2 = arena.pow(RegionKind::Base, l, two);

    // Row 0: dx/dt - v = 0
    b.add_linear_m(0, x_id, LinearCoeff::Const(1.0));
    b.add_linear_g(0, v_id, LinearCoeff::Const(-1.0));

    // Row 1: d/dt((mc + mp)*v + mp*L*omega*cos(theta)) + b*v - u = 0
    let mc_plus_mp = arena.add(RegionKind::Base, &[mc, mp]);
    let q1_a = arena.mul(RegionKind::Base, &[mc_plus_mp, v]);
    let q1_b = arena.mul(RegionKind::Base, &[mp, l, om, cos_th]);
    b.add_q_nl(1, arena.add(RegionKind::Base, &[q1_a, q1_b]));
    b.add_linear_g(1, v_id, LinearCoeff::Param(damp_id));
    let neg_u = arena.neg(RegionKind::Base, u);
    b.add_f_nl(1, neg_u);

    // Row 2: dtheta/dt - omega = 0
    b.add_linear_m(2, th_id, LinearCoeff::Const(1.0));
    b.add_linear_g(2, om_id, LinearCoeff::Const(-1.0));

    // Row 3: d/dt(mp*L^2*omega + mp*L*v*cos(theta)) + mp*L*v*omega*sin(theta) - mp*g*L*sin(theta) = 0
    let q3_a = arena.mul(RegionKind::Base, &[mp, l2, om]);
    let q3_b = arena.mul(RegionKind::Base, &[mp, l, v, cos_th]);
    b.add_q_nl(3, arena.add(RegionKind::Base, &[q3_a, q3_b]));
    let f3_a = arena.mul(RegionKind::Base, &[mp, l, v, om, sin_th]);
    let f3_b = arena.neg(
        RegionKind::Base,
        arena.mul(RegionKind::Base, &[mp, g, l, sin_th]),
    );
    b.add_f_nl(3, arena.add(RegionKind::Base, &[f3_a, f3_b]));

    let _ = (mc_id, l_id, g_id);
    let model = b.compile().expect("cart-pole compile");
    (arena, model)
}

fn eval_cart_pole_loss(
    tp: &TransientPlan,
    params: &[f64],
    x0: &[f64],
    u_seq: &[f64],
    cfg: &TransientConfig,
    x_target: &[f64; 4],
    wk: &mut zym_dae::DaeWorkspace,
) -> f64 {
    let n = tp.model().n_states();
    let n_steps = cfg.n_steps;
    let mut traj = vec![0.0; (n_steps + 1) * n];
    let ctrl = ControlSchedule::PiecewiseConstant {
        data: u_seq,
        n_controls: 1,
    };
    let st = tp
        .solve_fixed_step_into(params, x0, ctrl, cfg, &mut traj, wk)
        .unwrap();
    assert!(st.converged);

    let mut loss = 0.0;
    let x_end = &traj[n_steps * n..(n_steps + 1) * n];
    for i in 0..n {
        let d = x_end[i] - x_target[i];
        loss += 0.5 * d * d;
    }
    let dt = cfg.dt;
    for k in 1..=n_steps {
        let xk = &traj[k * n..(k + 1) * n];
        loss += 0.5 * dt * (0.2 * xk[0] * xk[0] + 0.5 * xk[2] * xk[2]);
    }
    loss
}

#[test]
fn scenario_a1_cart_pole_50step_discrete_adjoint_matches_5pt_fd() {
    let (_arena, model) = build_cart_pole();
    let model = Arc::new(model);
    let tp = TransientPlan::new(model.clone());
    let adj = DiscreteAdjointPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let n = model.n_states();
    let n_steps = 50usize;
    let dt = 0.01;
    let params = [1.0, 0.25, 0.6, 9.81, 0.08]; // mc, mp, L, g, b
    let x0 = [0.1, -0.2, 0.25, -0.15];
    let x_target = [0.3, 0.0, 0.0, 0.0];
    let mut u_seq: Vec<f64> = (0..n_steps)
        .map(|k| 1.5 * ((k as f64) * 0.15).sin())
        .collect();

    for (label, method, rannacher, storage) in [
        (
            "bdf2_cached",
            TimeStepper::Bdf2,
            0usize,
            AdjointStorage::CachedLu,
        ),
        (
            "trap_recomp",
            TimeStepper::Trapezoidal,
            0,
            AdjointStorage::TrajectoryRecompute,
        ),
        (
            "rannacher2_trap_ckpt",
            TimeStepper::Trapezoidal,
            2,
            AdjointStorage::BinomialCheckpoint { max_snapshots: 8 },
        ),
    ] {
        let cfg = TransientConfig {
            method,
            rannacher_steps: rannacher,
            ic: InitialCondition::Fixed,
            t_start: 0.0,
            dt,
            n_steps,
            abs_tol: 1e-13,
            rel_tol: 1e-13,
            max_newton_iters: 40,
            ..Default::default()
        };
        let ctrl = ControlSchedule::PiecewiseConstant {
            data: &u_seq,
            n_controls: 1,
        };
        let (fwd, resolved) = adj
            .forward_for_adjoint_into(&params, &x0, ctrl, &cfg, storage, &mut wk)
            .unwrap();
        assert!(fwd.converged, "{label} forward failed");

        let traj = wk.adjoint_trajectory();
        let mut dl_dx = vec![0.0; (n_steps + 1) * n];
        for k in 1..=n_steps {
            dl_dx[k * n + 0] += dt * 0.2 * traj[k * n + 0];
            dl_dx[k * n + 2] += dt * 0.5 * traj[k * n + 2];
        }
        for i in 0..n {
            dl_dx[n_steps * n + i] += traj[n_steps * n + i] - x_target[i];
        }

        let mut grad_x0 = vec![0.0; n];
        let mut grad_p = vec![0.0; params.len()];
        let mut grad_u = vec![0.0; n_steps];
        adj.reverse_adjoint_into(
            &params,
            ctrl,
            &cfg,
            resolved,
            &dl_dx,
            &mut grad_x0,
            &mut grad_p,
            &mut grad_u,
            &mut wk,
        )
        .unwrap();

        // 5-point central FD on all 50 controls, all 4 x0, all 5 params
        let eps = 5e-4;
        let mut max_rel_u = 0.0f64;
        for k in 0..n_steps {
            let orig = u_seq[k];
            let mut f = |delta: f64| {
                u_seq[k] = orig + delta;
                eval_cart_pole_loss(&tp, &params, &x0, &u_seq, &cfg, &x_target, &mut wk)
            };
            let fd = (-f(2.0 * eps) + 8.0 * f(eps) - 8.0 * f(-eps) + f(-2.0 * eps)) / (12.0 * eps);
            u_seq[k] = orig;
            let r = rel_err(grad_u[k], fd);
            max_rel_u = max_rel_u.max(r);
            assert!(
                r < 1e-9,
                "{label} grad_u[{k}]: adj={} fd={fd} rel={r}",
                grad_u[k]
            );
        }

        let mut x0_mut = x0;
        let mut max_rel_x0 = 0.0f64;
        for i in 0..n {
            let orig = x0_mut[i];
            let mut f = |delta: f64| {
                x0_mut[i] = orig + delta;
                eval_cart_pole_loss(&tp, &params, &x0_mut, &u_seq, &cfg, &x_target, &mut wk)
            };
            let fd = (-f(2.0 * eps) + 8.0 * f(eps) - 8.0 * f(-eps) + f(-2.0 * eps)) / (12.0 * eps);
            x0_mut[i] = orig;
            let r = rel_err(grad_x0[i], fd);
            max_rel_x0 = max_rel_x0.max(r);
            assert!(
                r < 1e-9,
                "{label} grad_x0[{i}]: adj={} fd={fd} rel={r}",
                grad_x0[i]
            );
        }

        let mut p_mut = params;
        let mut max_rel_p = 0.0f64;
        for i in 0..params.len() {
            let orig = p_mut[i];
            let h = eps * orig.abs().max(1.0);
            let mut f = |delta: f64| {
                p_mut[i] = orig + delta;
                eval_cart_pole_loss(&tp, &p_mut, &x0, &u_seq, &cfg, &x_target, &mut wk)
            };
            let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
            p_mut[i] = orig;
            let r = rel_err(grad_p[i], fd);
            max_rel_p = max_rel_p.max(r);
            assert!(
                r < 1e-9,
                "{label} grad_p[{i}]: adj={} fd={fd} rel={r}",
                grad_p[i]
            );
        }

        eprintln!("[{label}] max_rel: u={max_rel_u:.3e}, x0={max_rel_x0:.3e}, p={max_rel_p:.3e}");
    }
}

#[test]
fn scenario_a2_pendulum_baumgarte_index_reduction_and_adjoint() {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);

    let x_id = b.add_differential_state(arena.symbol("x"));
    let y_id = b.add_differential_state(arena.symbol("y"));
    let vx_id = b.add_differential_state(arena.symbol("vx"));
    let vy_id = b.add_differential_state(arena.symbol("vy"));
    let lam_id = b.add_algebraic_state(arena.symbol("lambda"));

    let m_id = b.add_param(arena.symbol("m"));
    let l_id = b.add_param(arena.symbol("L"));
    let g_id = b.add_param(arena.symbol("g"));
    let _ = l_id;

    let x = sym_e(&arena, "x");
    let y = sym_e(&arena, "y");
    let lam = sym_e(&arena, "lambda");
    let m = sym_e(&arena, "m");
    let l = sym_e(&arena, "L");
    let g = sym_e(&arena, "g");
    let two = arena.int(RegionKind::Base, 2);

    // Row 0: dx/dt - vx = 0
    b.add_linear_m(0, x_id, LinearCoeff::Const(1.0));
    b.add_linear_g(0, vx_id, LinearCoeff::Const(-1.0));
    // Row 1: dy/dt - vy = 0
    b.add_linear_m(1, y_id, LinearCoeff::Const(1.0));
    b.add_linear_g(1, vy_id, LinearCoeff::Const(-1.0));
    // Row 2: m*dvx/dt + x*lambda = 0
    b.add_linear_m(2, vx_id, LinearCoeff::Param(m_id));
    b.add_f_nl(2, arena.mul(RegionKind::Base, &[x, lam]));
    // Row 3: m*dvy/dt + y*lambda + m*g = 0
    b.add_linear_m(3, vy_id, LinearCoeff::Param(m_id));
    let y_lam = arena.mul(RegionKind::Base, &[y, lam]);
    let mg = arena.mul(RegionKind::Base, &[m, g]);
    b.add_f_nl(3, arena.add(RegionKind::Base, &[y_lam, mg]));

    // Row 4: Automatic Baumgarte index reduction of h(x, y) = x^2 + y^2 - L^2 = 0
    let x2 = arena.pow(RegionKind::Base, x, two);
    let y2 = arena.pow(RegionKind::Base, y, two);
    let l2 = arena.pow(RegionKind::Base, l, two);
    let h_expr = arena.sub(RegionKind::Base, arena.add(RegionKind::Base, &[x2, y2]), l2);
    b.reduce_index_baumgarte(4, h_expr, &[x_id, y_id], &[vx_id, vy_id], 500.0, 500.0);
    let _ = (g_id, lam_id);

    let model = Arc::new(b.compile().expect("pendulum compile"));
    let tp = TransientPlan::new(model.clone());
    let adj = DiscreteAdjointPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let n = model.n_states();
    let n_steps = 100usize;
    let dt = 0.0005;
    let params = [1.2, 1.0, 9.81]; // m, L, g
    let theta0 = 0.4f64;
    let x0_init = params[1] * theta0.sin();
    let y0_init = -params[1] * theta0.cos();
    let lam0 = params[0] * params[2] * theta0.cos() / params[1];
    let x0 = [x0_init, y0_init, 0.0, 0.0, lam0];

    let cfg = TransientConfig {
        method: TimeStepper::Bdf2,
        rannacher_steps: 2,
        ic: InitialCondition::Fixed,
        t_start: 0.0,
        dt,
        n_steps,
        abs_tol: 1e-10,
        rel_tol: 1e-10,
        max_newton_iters: 40,
        ..Default::default()
    };

    let (fwd, resolved) = adj
        .forward_for_adjoint_into(
            &params,
            &x0,
            ControlSchedule::Zero,
            &cfg,
            AdjointStorage::Auto,
            &mut wk,
        )
        .unwrap();
    assert!(fwd.converged);

    let traj = wk.adjoint_trajectory();
    let mut max_drift = 0.0f64;
    for k in 0..=n_steps {
        let xk = traj[k * n];
        let yk = traj[k * n + 1];
        let drift = (xk * xk + yk * yk - params[1] * params[1]).abs();
        max_drift = max_drift.max(drift);
    }
    assert!(
        max_drift < 1e-8,
        "Baumgarte constraint drift too high: {max_drift}"
    );

    // Terminal loss L = 0.5 * (x_N^2 + vx_N^2)
    let mut dl_dx = vec![0.0; (n_steps + 1) * n];
    dl_dx[n_steps * n + 0] = traj[n_steps * n + 0];
    dl_dx[n_steps * n + 2] = traj[n_steps * n + 2];

    let mut grad_x0 = vec![0.0; n];
    let mut grad_p = vec![0.0; params.len()];
    let mut grad_u = [];
    adj.reverse_adjoint_into(
        &params,
        ControlSchedule::Zero,
        &cfg,
        resolved,
        &dl_dx,
        &mut grad_x0,
        &mut grad_p,
        &mut grad_u,
        &mut wk,
    )
    .unwrap();

    let eval_pend = |p_val: &[f64], x0_val: &[f64], wk: &mut zym_dae::DaeWorkspace| -> f64 {
        let mut t_buf = vec![0.0; (n_steps + 1) * n];
        let st = tp
            .solve_fixed_step_into(p_val, x0_val, ControlSchedule::Zero, &cfg, &mut t_buf, wk)
            .unwrap();
        assert!(st.converged);
        let xn = t_buf[n_steps * n + 0];
        let vxn = t_buf[n_steps * n + 2];
        0.5 * (xn * xn + vxn * vxn)
    };

    let eps = 1e-4;
    let mut x0_m = x0;
    for i in 0..n {
        let orig = x0_m[i];
        let mut f = |d: f64| {
            x0_m[i] = orig + d;
            eval_pend(&params, &x0_m, &mut wk)
        };
        let fd = (-f(2.0 * eps) + 8.0 * f(eps) - 8.0 * f(-eps) + f(-2.0 * eps)) / (12.0 * eps);
        x0_m[i] = orig;
        let abs_diff = (grad_x0[i] - fd).abs();
        let r = rel_err(grad_x0[i], fd);
        assert!(
            abs_diff < 1e-11 || r < 1e-8,
            "pendulum grad_x0[{i}]: adj={} fd={fd} abs={abs_diff} rel={r}",
            grad_x0[i]
        );
    }
    let mut p_m = params;
    for i in 0..params.len() {
        let orig = p_m[i];
        let h = eps * orig.abs().max(1.0);
        let mut f = |d: f64| {
            p_m[i] = orig + d;
            eval_pend(&p_m, &x0, &mut wk)
        };
        let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
        p_m[i] = orig;
        let abs_diff = (grad_p[i] - fd).abs();
        let r = rel_err(grad_p[i], fd);
        assert!(
            abs_diff < 1e-11 || r < 1e-8,
            "pendulum grad_p[{i}]: adj={} fd={fd} abs={abs_diff} rel={r}",
            grad_p[i]
        );
    }
    eprintln!("[pendulum_baumgarte] max_drift={max_drift:.3e}");
}

#[test]
fn scenario_a3_64_corner_lockstep_simd_matches_scalar() {
    let (_arena, model) = build_cart_pole();
    let model = Arc::new(model);
    let tp = TransientPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let n = model.n_states();
    let np = model.n_params();
    let n_corners = 64usize;
    let n_steps = 40usize;
    let u_const = [0.4f64];

    let mut params_batch = vec![0.0; n_corners * np];
    let mut x0_batch = vec![0.0; n_corners * n];
    for c in 0..n_corners {
        let f = (c as f64) / (n_corners as f64);
        params_batch[c * np + 0] = 0.9 + 0.3 * f;
        params_batch[c * np + 1] = 0.2 + 0.1 * f;
        params_batch[c * np + 2] = 0.5 + 0.2 * f;
        params_batch[c * np + 3] = 9.81;
        params_batch[c * np + 4] = 0.05 + 0.05 * f;

        x0_batch[c * n + 0] = 0.05 * (f - 0.5);
        x0_batch[c * n + 1] = -0.1 * f;
        x0_batch[c * n + 2] = 0.15 + 0.1 * f;
        x0_batch[c * n + 3] = -0.05 * f;
    }

    let stride = (n_steps + 1) * n;
    let mut traj_scalar = vec![0.0; n_corners * stride];
    let mut conv_scalar = vec![false; n_corners];
    let mut traj_simd = vec![0.0; n_corners * stride];
    let mut conv_simd = vec![false; n_corners];

    let mut cfg = TransientConfig {
        method: TimeStepper::Bdf2,
        dt: 0.015,
        n_steps,
        abs_tol: 1e-12,
        rel_tol: 1e-12,
        simd_mode: SimdMode::Off,
        ..Default::default()
    };
    tp.solve_fixed_step_batch_into(
        n_corners,
        &params_batch,
        &x0_batch,
        ControlSchedule::Constant(&u_const),
        &cfg,
        &mut traj_scalar,
        &mut conv_scalar,
        &mut wk,
    )
    .unwrap();

    cfg.simd_mode = SimdMode::Auto;
    tp.solve_fixed_step_batch_into(
        n_corners,
        &params_batch,
        &x0_batch,
        ControlSchedule::Constant(&u_const),
        &cfg,
        &mut traj_simd,
        &mut conv_simd,
        &mut wk,
    )
    .unwrap();

    assert!(conv_scalar.iter().all(|&b| b));
    assert!(conv_simd.iter().all(|&b| b));
    let mut max_diff = 0.0f64;
    for i in 0..traj_scalar.len() {
        max_diff = max_diff.max((traj_scalar[i] - traj_simd[i]).abs());
    }
    assert!(
        max_diff < 1e-12,
        "64-corner SIMD vs scalar mismatch: {max_diff}"
    );

    // Also verify SteadyPlan 64-corner batch on cart-pole equilibrium (inverted/hanging)
    let sp = SteadyPlan::new(model.clone());
    let mut x_steady_s = x0_batch.clone();
    let mut x_steady_v = x0_batch.clone();
    let mut c_s = vec![false; n_corners];
    let mut c_v = vec![false; n_corners];
    let mut it_s = vec![0; n_corners];
    let mut it_v = vec![0; n_corners];
    let mut res_s = vec![0.0; n_corners];
    let mut res_v = vec![0.0; n_corners];
    let u0_batch = vec![0.0; n_corners];
    let scfg_s = SteadyConfig {
        simd_mode: SimdMode::Off,
        ..Default::default()
    };
    let scfg_v = SteadyConfig {
        simd_mode: SimdMode::Auto,
        ..Default::default()
    };
    sp.solve_batch_into(
        n_corners,
        &params_batch,
        Some(&u0_batch),
        &mut x_steady_s,
        &mut c_s,
        &mut it_s,
        &mut res_s,
        &scfg_s,
        &mut wk,
    )
    .unwrap();
    sp.solve_batch_into(
        n_corners,
        &params_batch,
        Some(&u0_batch),
        &mut x_steady_v,
        &mut c_v,
        &mut it_v,
        &mut res_v,
        &scfg_v,
        &mut wk,
    )
    .unwrap();
    assert!(c_s.iter().all(|&b| b) && c_v.iter().all(|&b| b));
    let steady_diff: f64 = x_steady_s
        .iter()
        .zip(&x_steady_v)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    assert!(steady_diff < 1e-12, "steady batch diff: {steady_diff}");
}
