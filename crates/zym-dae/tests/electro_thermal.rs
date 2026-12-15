use std::sync::Arc;

use zym_core::{Arena, ExprId, RegionKind};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DiscreteAdjointPlan,
    InitialCondition, KernelTemplateDef, LinearCoeff, LinearizedFreqPlan, ParamBinding,
    SteadyConfig, SteadyPlan, TimeStepper, TransientConfig, TransientPlan,
};

fn sym_e(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn rel_err(a: f64, b: f64) -> f64 {
    let denom = a.abs().max(b.abs()).max(1e-12);
    (a - b).abs() / denom
}

fn build_electro_thermal() -> (Arena, DaeCompiledModel) {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);

    let v1_id = b.add_algebraic_state(arena.symbol("v1"));
    let v2_id = b.add_algebraic_state(arena.symbol("v2"));
    let t1_id = b.add_differential_state(arena.symbol("t1"));
    let t2_id = b.add_differential_state(arena.symbol("t2"));

    let vin_id = b.add_control(arena.symbol("vin"));

    // Params: [g_in, g_12, r0, alpha_t, g_th, c_th0, beta_c]
    let g_in_id = b.add_param(arena.symbol("g_in"));
    let g_12_id = b.add_param(arena.symbol("g_12"));
    let r0_id = b.add_param(arena.symbol("r0"));
    let alpha_id = b.add_param(arena.symbol("alpha_t"));
    let g_th_id = b.add_param(arena.symbol("g_th"));
    let c_th0_id = b.add_param(arena.symbol("c_th0"));
    let beta_c_id = b.add_param(arena.symbol("beta_c"));

    // Linear electrical & thermal conductances
    b.add_linear_g(0, v1_id, LinearCoeff::Param(g_in_id));
    b.add_linear_g(0, v1_id, LinearCoeff::Param(g_12_id));
    b.add_linear_g(
        0,
        v2_id,
        LinearCoeff::AffineParam {
            param: g_12_id,
            scale: -1.0,
            offset: 0.0,
        },
    );
    b.add_linear_g(
        1,
        v1_id,
        LinearCoeff::AffineParam {
            param: g_12_id,
            scale: -1.0,
            offset: 0.0,
        },
    );
    b.add_linear_g(1, v2_id, LinearCoeff::Param(g_12_id));

    // b_lin[0] = g_in * vin
    let g_in_e = sym_e(&arena, "g_in");
    let vin_e = sym_e(&arena, "vin");
    b.add_linear_b(
        0,
        LinearCoeff::Expr(arena.mul(RegionKind::Base, &[g_in_e, vin_e])),
    );

    // Thermal linear conductances: 1.2 * g_th * t1 - 0.2 * g_th * t2
    b.add_linear_g(
        2,
        t1_id,
        LinearCoeff::AffineParam {
            param: g_th_id,
            scale: 1.2,
            offset: 0.0,
        },
    );
    b.add_linear_g(
        2,
        t2_id,
        LinearCoeff::AffineParam {
            param: g_th_id,
            scale: -0.2,
            offset: 0.0,
        },
    );
    b.add_linear_g(
        3,
        t1_id,
        LinearCoeff::AffineParam {
            param: g_th_id,
            scale: -0.2,
            offset: 0.0,
        },
    );
    b.add_linear_g(
        3,
        t2_id,
        LinearCoeff::AffineParam {
            param: g_th_id,
            scale: 1.2,
            offset: 0.0,
        },
    );

    // Reusable 2-port nonlinear electro-thermal cell template:
    // Ports: (v, temp); Slots: (r0_s, alpha_s, c_th0_s, beta_c_s)
    let lv = arena.symbol("lv");
    let lt = arena.symbol("lt");
    let sr0 = arena.symbol("sr0");
    let salpha = arena.symbol("salpha");
    let scth = arena.symbol("scth");
    let sbeta = arena.symbol("sbeta");

    let lv_e = arena.intern_sym(RegionKind::Base, lv);
    let lt_e = arena.intern_sym(RegionKind::Base, lt);
    let sr0_e = arena.intern_sym(RegionKind::Base, sr0);
    let salpha_e = arena.intern_sym(RegionKind::Base, salpha);
    let scth_e = arena.intern_sym(RegionKind::Base, scth);
    let sbeta_e = arena.intern_sym(RegionKind::Base, sbeta);

    let two = arena.int(RegionKind::Base, 2);
    let c_002 = arena.float(RegionKind::Base, 0.02);
    let lt2 = arena.pow(RegionKind::Base, lt_e, two);
    let lv2 = arena.pow(RegionKind::Base, lv_e, two);
    let r_factor = arena.add(
        RegionKind::Base,
        &[
            ExprId::ONE,
            arena.mul(RegionKind::Base, &[salpha_e, lt_e]),
            arena.mul(RegionKind::Base, &[c_002, lt2]),
        ],
    );
    let r_expr = arena.mul(RegionKind::Base, &[sr0_e, r_factor]);
    let minus_one = arena.int(RegionKind::Base, -1);
    let inv_r = arena.pow(RegionKind::Base, r_expr, minus_one);

    // f_v = v / R(T), f_t = -v^2 / R(T)
    let f_v = arena.mul(RegionKind::Base, &[lv_e, inv_r]);
    let f_t = arena.neg(RegionKind::Base, arena.mul(RegionKind::Base, &[lv2, inv_r]));
    // q_t = c_th0 * T * (1 + beta_c * T)
    let cap_factor = arena.add(
        RegionKind::Base,
        &[ExprId::ONE, arena.mul(RegionKind::Base, &[sbeta_e, lt_e])],
    );
    let q_t = arena.mul(RegionKind::Base, &[scth_e, lt_e, cap_factor]);

    let et_tpl = KernelTemplateDef {
        state_ports: vec![lv, lt],
        control_ports: vec![],
        param_slots: vec![sr0, salpha, scth, sbeta],
        time_sym: None,
        q_exprs: vec![ExprId::ZERO, q_t],
        f_exprs: vec![f_v, f_t],
    };

    let bindings = [
        ParamBinding::Global(r0_id.index() as u32),
        ParamBinding::Global(alpha_id.index() as u32),
        ParamBinding::Global(c_th0_id.index() as u32),
        ParamBinding::Global(beta_c_id.index() as u32),
    ];
    b.add_kernel_instance(&et_tpl, &[v1_id, t1_id], &[], &bindings, &[0, 2]);
    b.add_kernel_instance(&et_tpl, &[v2_id, t2_id], &[], &bindings, &[1, 3]);

    // Observable: y = v2 + 0.05 * t2^2 (nonlinear observable to exercise d2g/dx^2 too)
    let v2_e = sym_e(&arena, "v2");
    let t2_e = sym_e(&arena, "t2");
    let t2_sq = arena.pow(RegionKind::Base, t2_e, two);
    let obs = arena.add(
        RegionKind::Base,
        &[
            v2_e,
            arena.mul(
                RegionKind::Base,
                &[arena.float(RegionKind::Base, 0.05), t2_sq],
            ),
        ],
    );
    b.add_observable(obs);
    let _ = vin_id;

    let model = b.compile().expect("electro-thermal compile");
    assert_eq!(model.template_count(), 1, "two cells must share 1 template");
    (arena, model)
}

#[test]
fn scenario_b1_steady_ptc_and_implicit_vjp() {
    let (_arena, model) = build_electro_thermal();
    let model = Arc::new(model);
    let sp = SteadyPlan::new(model.clone());
    let mut wk = model.new_workspace();

    // Cold solve from zero
    let params = [0.5, 0.25, 2.0, 0.15, 0.4, 0.05, 0.08];
    let u0 = [4.0];
    let mut x = [0.0; 4];
    let cfg = SteadyConfig {
        abs_tol: 1e-13,
        ..Default::default()
    };
    let res = sp
        .solve_checked_into(&params, &u0, &mut x, &cfg, &mut wk)
        .unwrap();
    assert!(
        res.converged && res.residual < 1e-12,
        "res={}",
        res.residual
    );

    // Steady VJP check: L(x*) = 0.5 * (v2^2 + t1^2 + 0.3 * t2^2)
    let dl_dx = [0.0, x[1], x[2], 0.3 * x[3]];
    let mut grad_p = vec![0.0; params.len()];
    let mut grad_u = vec![0.0; 1];
    sp.solve_vjp_into(
        &params,
        &u0,
        &x,
        &dl_dx,
        &mut grad_p,
        &mut grad_u,
        &cfg,
        &mut wk,
    )
    .unwrap();

    let eval_ss = |p_v: &[f64], u_v: &[f64], wk: &mut zym_dae::DaeWorkspace| -> f64 {
        let mut xv = [0.0; 4];
        let r = sp.solve_checked_into(p_v, u_v, &mut xv, &cfg, wk).unwrap();
        assert!(r.converged);
        0.5 * (xv[1] * xv[1] + xv[2] * xv[2] + 0.3 * xv[3] * xv[3])
    };

    let eps = 1e-4;
    let mut p_m = params;
    for i in 0..params.len() {
        let orig = p_m[i];
        let h = eps * orig.abs().max(1.0);
        let mut f = |d: f64| {
            p_m[i] = orig + d;
            eval_ss(&p_m, &u0, &mut wk)
        };
        let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
        p_m[i] = orig;
        let abs_d = (grad_p[i] - fd).abs();
        let r = rel_err(grad_p[i], fd);
        assert!(
            abs_d < 1e-11 || r < 1e-9,
            "steady grad_p[{i}]: adj={} fd={fd} abs={abs_d} rel={r}",
            grad_p[i]
        );
    }
    let mut u_m = u0;
    let orig_u = u_m[0];
    let mut fu = |d: f64| {
        u_m[0] = orig_u + d;
        eval_ss(&params, &u_m, &mut wk)
    };
    let fd_u = (-fu(2.0 * eps) + 8.0 * fu(eps) - 8.0 * fu(-eps) + fu(-2.0 * eps)) / (12.0 * eps);
    let ru = rel_err(grad_u[0], fd_u);
    assert!(
        ru < 1e-9,
        "steady grad_u0: adj={} fd={fd_u} rel={ru}",
        grad_u[0]
    );

    // Dedicated cold-start PTC test:
    // System with zero Jacobian at origin x = [0, 0]:
    // f0 = x0^3 + x0*x1 - 1.0 = 0
    // f1 = x1^2 - x0 - 0.5 = 0
    // At x = [0, 0], J(0) = [[0, 0], [-1, 0]] (singular!), so direct Newton fails,
    // and C12i PTC regularizes diagonals and polishes to exact g=0 solution.
    let arena2 = Arena::new(1);
    let mut b2 = DaeBuilder::new(&arena2);
    let x0_id = b2.add_differential_state(arena2.symbol("x0"));
    let x1_id = b2.add_differential_state(arena2.symbol("x1"));
    let _ = (x0_id, x1_id);
    let x0e = sym_e(&arena2, "x0");
    let x1e = sym_e(&arena2, "x1");
    let two = arena2.int(RegionKind::Base, 2);
    let three = arena2.int(RegionKind::Base, 3);
    let f0 = arena2.add(
        RegionKind::Base,
        &[
            arena2.pow(RegionKind::Base, x0e, three),
            arena2.mul(RegionKind::Base, &[x0e, x1e]),
            arena2.float(RegionKind::Base, -1.0),
        ],
    );
    let f1 = arena2.add(
        RegionKind::Base,
        &[
            arena2.pow(RegionKind::Base, x1e, two),
            arena2.neg(RegionKind::Base, x0e),
            arena2.float(RegionKind::Base, -0.5),
        ],
    );
    b2.add_f_nl(0, f0);
    b2.add_f_nl(1, f1);
    let m2 = Arc::new(b2.compile().unwrap());
    let sp2 = SteadyPlan::new(m2.clone());
    let mut wk2 = m2.new_workspace();
    let mut x_ptc = [0.0, 0.0];
    let ptc_cfg = SteadyConfig {
        abs_tol: 1e-12,
        enable_ptc: true,
        enable_source_stepping: false,
        ..Default::default()
    };
    let r_ptc = sp2
        .solve_checked_into(&[], &[], &mut x_ptc, &ptc_cfg, &mut wk2)
        .unwrap();
    assert!(
        r_ptc.converged && r_ptc.used_ptc && r_ptc.residual < 1e-12,
        "r_ptc={r_ptc:?}"
    );
}

#[test]
fn scenario_b2_transient_steady_init_discrete_adjoint() {
    let (_arena, model) = build_electro_thermal();
    let model = Arc::new(model);
    let tp = TransientPlan::new(model.clone());
    let adj = DiscreteAdjointPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let n = model.n_states();
    let n_steps = 30usize;
    let params = [0.5, 0.25, 2.0, 0.15, 0.4, 0.05, 0.08];
    let x0_guess = [0.0; 4];
    let mut u_seq: Vec<f64> = (0..n_steps + 1)
        .map(|k| 3.5 + 1.0 * ((k as f64) * 0.2).sin())
        .collect();

    for (label, method, rannacher) in [
        ("bdf2_steady_ic", TimeStepper::Bdf2, 0usize),
        (
            "rannacher2_trap_steady_ic",
            TimeStepper::Trapezoidal,
            2usize,
        ),
    ] {
        let cfg = TransientConfig {
            method,
            rannacher_steps: rannacher,
            ic: InitialCondition::Steady,
            t_start: 0.0,
            dt: 0.01,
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
            .forward_for_adjoint_into(
                &params,
                &x0_guess,
                ctrl,
                &cfg,
                AdjointStorage::Auto,
                &mut wk,
            )
            .unwrap();
        assert!(fwd.converged);

        let traj = wk.adjoint_trajectory();
        let mut dl_dx = vec![0.0; (n_steps + 1) * n];
        for k in 0..=n_steps {
            let w = if k == n_steps { 1.0 } else { 0.05 };
            dl_dx[k * n + 2] = w * traj[k * n + 2];
            dl_dx[k * n + 3] = w * traj[k * n + 3];
        }

        let mut grad_x0 = vec![0.0; n];
        let mut grad_p = vec![0.0; params.len()];
        let mut grad_u = vec![0.0; n_steps + 1];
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
        assert!(grad_x0.iter().all(|&v| v == 0.0));

        let eval_loss = |p_v: &[f64], u_v: &[f64], wk: &mut zym_dae::DaeWorkspace| -> f64 {
            let mut t_buf = vec![0.0; (n_steps + 1) * n];
            let c = ControlSchedule::PiecewiseConstant {
                data: u_v,
                n_controls: 1,
            };
            let st = tp
                .solve_fixed_step_into(p_v, &x0_guess, c, &cfg, &mut t_buf, wk)
                .unwrap();
            assert!(st.converged);
            let mut loss = 0.0;
            for k in 0..=n_steps {
                let w = if k == n_steps { 1.0 } else { 0.05 };
                let t1 = t_buf[k * n + 2];
                let t2 = t_buf[k * n + 3];
                loss += 0.5 * w * (t1 * t1 + t2 * t2);
            }
            loss
        };

        let eps = 1e-4;
        let mut p_m = params;
        for i in 0..params.len() {
            let orig = p_m[i];
            let h = eps * orig.abs().max(1.0);
            let mut f = |d: f64| {
                p_m[i] = orig + d;
                eval_loss(&p_m, &u_seq, &mut wk)
            };
            let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
            p_m[i] = orig;
            let r = rel_err(grad_p[i], fd);
            assert!(
                r < 1e-9,
                "{label} grad_p[{i}]: adj={} fd={fd} rel={r}",
                grad_p[i]
            );
        }
        for k in 0..=n_steps {
            let orig = u_seq[k];
            let mut f = |d: f64| {
                u_seq[k] = orig + d;
                eval_loss(&params, &u_seq, &mut wk)
            };
            let fd = (-f(2.0 * eps) + 8.0 * f(eps) - 8.0 * f(-eps) + f(-2.0 * eps)) / (12.0 * eps);
            u_seq[k] = orig;
            let abs_d = (grad_u[k] - fd).abs();
            let r = rel_err(grad_u[k], fd);
            assert!(
                abs_d < 1e-11 || r < 1e-9,
                "{label} grad_u[{k}]: adj={} fd={fd} rel={r}",
                grad_u[k]
            );
        }
        eprintln!("[{label}] steady-init transient discrete adjoint verified (< 1e-9)");
    }
}

#[test]
fn scenario_b3_coupled_equilibrium_to_frequency_adjoint() {
    let (_arena, model) = build_electro_thermal();
    let model = Arc::new(model);
    let sp = SteadyPlan::new(model.clone());
    let fp = LinearizedFreqPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let params = [0.5, 0.25, 2.0, 0.15, 0.4, 0.05, 0.08];
    let u0 = [4.0];
    let scfg = SteadyConfig {
        abs_tol: 1e-13,
        ..Default::default()
    };
    let mut x_star = [0.0; 4];
    let sres = sp
        .solve_checked_into(&params, &u0, &mut x_star, &scfg, &mut wk)
        .unwrap();
    assert!(sres.converged);

    let freqs_s = [[0.0, 0.5], [0.0, 3.0], [0.0, 15.0], [0.0, 80.0]];
    let k_len = freqs_s.len();
    let u_in = vec![[1.0, 0.0]; k_len];
    let mut x_out = vec![[0.0, 0.0]; k_len * 4];
    let mut y_out = vec![[0.0, 0.0]; k_len];

    fp.sweep_into(
        &params, &u0, &x_star, &freqs_s, &u_in, &mut x_out, &mut y_out, 0.0, &mut wk,
    )
    .unwrap();

    // Loss L = 0.5 * sum_k (|Y_k|^2 + 0.1 * |X_{k, 2}|^2)
    let mut dl_dy = vec![[0.0, 0.0]; k_len];
    let mut dl_dx = vec![[0.0, 0.0]; k_len * 4];
    for k in 0..k_len {
        dl_dy[k] = y_out[k];
        dl_dx[k * 4 + 2] = [0.1 * x_out[k * 4 + 2][0], 0.1 * x_out[k * 4 + 2][1]];
    }

    let mut grad_p = vec![0.0; params.len()];
    let mut grad_u0 = vec![0.0; 1];
    fp.solve_vjp_into(
        &params,
        &u0,
        &x_star,
        &freqs_s,
        &u_in,
        Some(&dl_dx),
        Some(&dl_dy),
        &mut grad_p,
        &mut grad_u0,
        0.0,
        &mut wk,
    )
    .unwrap();

    let eval_freq_loss = |p_v: &[f64], u_v: &[f64], wk: &mut zym_dae::DaeWorkspace| -> f64 {
        let mut xs = [0.0; 4];
        let sr = sp.solve_checked_into(p_v, u_v, &mut xs, &scfg, wk).unwrap();
        assert!(sr.converged);
        let mut xo = vec![[0.0, 0.0]; k_len * 4];
        let mut yo = vec![[0.0, 0.0]; k_len];
        fp.sweep_into(p_v, u_v, &xs, &freqs_s, &u_in, &mut xo, &mut yo, 0.0, wk)
            .unwrap();
        let mut loss = 0.0;
        for k in 0..k_len {
            loss += 0.5 * (yo[k][0] * yo[k][0] + yo[k][1] * yo[k][1]);
            let t1 = xo[k * 4 + 2];
            loss += 0.5 * 0.1 * (t1[0] * t1[0] + t1[1] * t1[1]);
        }
        loss
    };

    let eps = 1e-4;
    let mut p_m = params;
    let mut max_rel_p = 0.0f64;
    for i in 0..params.len() {
        let orig = p_m[i];
        let h = eps * orig.abs().max(1.0);
        let mut f = |d: f64| {
            p_m[i] = orig + d;
            eval_freq_loss(&p_m, &u0, &mut wk)
        };
        let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
        p_m[i] = orig;
        let r = rel_err(grad_p[i], fd);
        max_rel_p = max_rel_p.max(r);
        assert!(
            r < 1e-8,
            "coupled freq grad_p[{i}]: adj={} fd={fd} rel={r}",
            grad_p[i]
        );
    }

    let mut u_m = u0;
    let orig_u = u_m[0];
    let mut fu = |d: f64| {
        u_m[0] = orig_u + d;
        eval_freq_loss(&params, &u_m, &mut wk)
    };
    let fd_u = (-fu(2.0 * eps) + 8.0 * fu(eps) - 8.0 * fu(-eps) + fu(-2.0 * eps)) / (12.0 * eps);
    let ru = rel_err(grad_u0[0], fd_u);
    assert!(
        ru < 1e-8,
        "coupled freq grad_u0: adj={} fd={fd_u} rel={ru}",
        grad_u0[0]
    );
    eprintln!("[coupled_freq_vjp] max_rel_p={max_rel_p:.3e}, rel_u0={ru:.3e}");
}
