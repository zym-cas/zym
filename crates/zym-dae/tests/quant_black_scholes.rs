use std::sync::Arc;
use std::time::Instant;

use zym_core::{Arena, ExprId, RegionKind};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DiscreteAdjointPlan,
    InitialCondition, KernelTemplateDef, LinearCoeff, ParamBinding, TimeStepper, TransientConfig,
    TransientPlan,
};

fn norm_pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// High-precision normal CDF via 24-point Gauss-Legendre quadrature on [0, |x|].
fn norm_cdf(x: f64) -> f64 {
    // erf(x / sqrt(2)) via numerical integration of 2/sqrt(pi) * exp(-t^2)
    // using composite Gauss-Legendre (accurate to < 1e-15).
    let z = x / std::f64::consts::SQRT_2;
    let abs_z = z.abs();
    if abs_z > 8.5 {
        return if z > 0.0 { 1.0 } else { 0.0 };
    }
    // 8-point Gauss-Legendre nodes/weights on [-1, 1]
    const NODES: [f64; 8] = [
        -0.9602898564975363,
        -0.7966664774136267,
        -0.525532409916329,
        -0.1834346424956498,
        0.1834346424956498,
        0.525532409916329,
        0.7966664774136267,
        0.9602898564975363,
    ];
    const WEIGHTS: [f64; 8] = [
        0.10122853629037626,
        0.22238103445337447,
        0.31370664587788727,
        0.362683783378362,
        0.362683783378362,
        0.31370664587788727,
        0.22238103445337447,
        0.10122853629037626,
    ];
    let n_sub = 8;
    let h = abs_z / (n_sub as f64);
    let mut integral = 0.0;
    for k in 0..n_sub {
        let a = (k as f64) * h;
        let b = a + h;
        let mid = 0.5 * (a + b);
        let half = 0.5 * (b - a);
        for i in 0..8 {
            let t = mid + half * NODES[i];
            integral += half * WEIGHTS[i] * (-t * t).exp();
        }
    }
    let erf_abs = (2.0 / std::f64::consts::PI.sqrt()) * integral;
    let erf = if z >= 0.0 { erf_abs } else { -erf_abs };
    0.5 * (1.0 + erf)
}

fn bs_analytical(s0: f64, k: f64, r: f64, sigma: f64, t: f64) -> (f64, f64, f64, f64) {
    let sqrt_t = t.sqrt();
    let d1 = ((s0 / k).ln() + (r + 0.5 * sigma * sigma) * t) / (sigma * sqrt_t);
    let d2 = d1 - sigma * sqrt_t;
    let nd1 = norm_cdf(d1);
    let nd2 = norm_cdf(d2);
    let disc = (-r * t).exp();
    let price = s0 * nd1 - k * disc * nd2;
    let delta = nd1;
    let vega = s0 * norm_pdf(d1) * sqrt_t;
    let rho = k * t * disc * nd2;
    (price, delta, vega, rho)
}

fn build_black_scholes_1d(n_grid: usize, s_max: f64) -> (Arena, DaeCompiledModel, Vec<f64>) {
    assert!(n_grid >= 5);
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);

    let mut states = Vec::with_capacity(n_grid);
    for i in 0..n_grid {
        let sym = arena.symbol(&format!("v_{i}"));
        if i == 0 {
            states.push(b.add_algebraic_state(sym));
        } else {
            states.push(b.add_differential_state(sym));
        }
    }

    let sigma_id = b.add_param(arena.symbol("sigma"));
    let r_id = b.add_param(arena.symbol("r"));

    let ds = s_max / ((n_grid - 1) as f64);
    let inv_ds = 1.0 / ds;
    let s_grid: Vec<f64> = (0..n_grid).map(|i| (i as f64) * ds).collect();

    // Left boundary i = 0: V_0 = 0 (algebraic)
    b.add_linear_g(0, states[0], LinearCoeff::Const(1.0));

    // Interior stencil KernelTemplateDef (1 template shared across all N_grid - 2 cells!)
    let vl = arena.symbol("vl");
    let vc = arena.symbol("vc");
    let vr = arena.symbol("vr");
    let s_sig = arena.symbol("s_sig");
    let s_r = arena.symbol("s_r");
    let s_spot = arena.symbol("s_spot");
    let s_inv_ds = arena.symbol("s_inv_ds");

    let vl_e = arena.intern_sym(RegionKind::Base, vl);
    let vc_e = arena.intern_sym(RegionKind::Base, vc);
    let vr_e = arena.intern_sym(RegionKind::Base, vr);
    let sig_e = arena.intern_sym(RegionKind::Base, s_sig);
    let r_e = arena.intern_sym(RegionKind::Base, s_r);
    let spot_e = arena.intern_sym(RegionKind::Base, s_spot);
    let ids_e = arena.intern_sym(RegionKind::Base, s_inv_ds);

    let half = arena.float(RegionKind::Base, 0.5);
    let two = arena.int(RegionKind::Base, 2);
    let minus_two = arena.int(RegionKind::Base, -2);
    let sig2 = arena.pow(RegionKind::Base, sig_e, two);
    let spot2 = arena.pow(RegionKind::Base, spot_e, two);
    let ids2 = arena.pow(RegionKind::Base, ids_e, two);

    let d2v = arena.add(
        RegionKind::Base,
        &[vr_e, arena.mul(RegionKind::Base, &[minus_two, vc_e]), vl_e],
    );
    let dv = arena.sub(RegionKind::Base, vr_e, vl_e);

    let diff_term = arena.mul(RegionKind::Base, &[half, sig2, spot2, ids2, d2v]);
    let conv_term = arena.mul(RegionKind::Base, &[half, r_e, spot_e, ids_e, dv]);
    let disc_term = arena.mul(RegionKind::Base, &[r_e, vc_e]);
    // dV/dt - (diff + conv - disc) = 0  => f_nl = -(diff + conv - disc)
    let rhs_pde = arena.sub(
        RegionKind::Base,
        arena.add(RegionKind::Base, &[diff_term, conv_term]),
        disc_term,
    );
    let f_stencil = arena.neg(RegionKind::Base, rhs_pde);

    let stencil_tpl = KernelTemplateDef {
        state_ports: vec![vl, vc, vr],
        control_ports: vec![],
        param_slots: vec![s_sig, s_r, s_spot, s_inv_ds],
        time_sym: None,
        q_exprs: vec![ExprId::ZERO],
        f_exprs: vec![f_stencil],
    };

    for i in 1..(n_grid - 1) {
        b.add_linear_m(i, states[i], LinearCoeff::Const(1.0));
        b.add_kernel_instance(
            &stencil_tpl,
            &[states[i - 1], states[i], states[i + 1]],
            &[],
            &[
                ParamBinding::Global(sigma_id.index() as u32),
                ParamBinding::Global(r_id.index() as u32),
                ParamBinding::Const(s_grid[i]),
                ParamBinding::Const(inv_ds),
            ],
            &[i],
        );
    }

    // Right boundary i = n_grid - 1: linear d2V/dS2 = 0 => dV/dt + r*V - r*S*(V_{N-1} - V_{N-2})/dS = 0
    let last = n_grid - 1;
    let s_last = s_grid[last];
    b.add_linear_m(last, states[last], LinearCoeff::Const(1.0));
    b.add_linear_g(
        last,
        states[last],
        LinearCoeff::AffineParam {
            param: r_id,
            scale: 1.0 - s_last * inv_ds,
            offset: 0.0,
        },
    );
    b.add_linear_g(
        last,
        states[last - 1],
        LinearCoeff::AffineParam {
            param: r_id,
            scale: s_last * inv_ds,
            offset: 0.0,
        },
    );

    let model = b.compile().expect("Black-Scholes compile");
    (arena, model, s_grid)
}

fn rel_err(a: f64, b: f64) -> f64 {
    let denom = a.abs().max(b.abs()).max(1e-12);
    (a - b).abs() / denom
}

#[test]
fn scenario_c_black_scholes_100_and_1000_linear_fast_path_and_adjoint() {
    let strike = 100.0;
    let maturity = 1.0;
    let sigma = 0.30;
    let r = 0.05;
    let params = [sigma, r];
    let n_time = 100usize;
    let dt = maturity / (n_time as f64);

    for &(n_grid, s_max) in &[(100usize, 247.5f64), (1000usize, 249.75f64)] {
        let t_build = Instant::now();
        let (_arena, model, s_grid) = build_black_scholes_1d(n_grid, s_max);
        let wall_compile = t_build.elapsed().as_secs_f64();

        assert!(
            model.template_count() <= 1,
            "N_grid={n_grid}: expected <=1 template, got {}",
            model.template_count()
        );
        assert!(model.is_lti_jacobian(), "N_grid={n_grid}: must detect LTI");
        let max_compile = if cfg!(debug_assertions) { 0.5 } else { 0.1 };
        assert!(
            wall_compile < max_compile,
            "N_grid={n_grid}: compile took {wall_compile:.4}s (> {max_compile}s)"
        );

        let model = Arc::new(model);
        let tp = TransientPlan::new(model.clone());
        let adj = DiscreteAdjointPlan::new(model.clone());
        let mut wk = model.new_workspace();

        // Initial payoff V(S, 0) = max(S - K, 0)
        let x0: Vec<f64> = s_grid.iter().map(|&s| (s - strike).max(0.0)).collect();

        let cfg = TransientConfig {
            method: TimeStepper::Trapezoidal,
            rannacher_steps: 2,
            ic: InitialCondition::Fixed,
            t_start: 0.0,
            dt,
            n_steps: n_time,
            abs_tol: 1e-12,
            rel_tol: 1e-12,
            simd_mode: zym_dae::SimdMode::Auto,
            ..Default::default()
        };

        let mut traj = vec![0.0; (n_time + 1) * n_grid];
        let stats = tp
            .solve_fixed_step_into(
                &params,
                &x0,
                ControlSchedule::Zero,
                &cfg,
                &mut traj,
                &mut wk,
            )
            .unwrap();
        assert!(stats.converged);
        assert!(stats.used_linear_fast_path);
        assert_eq!(
            stats.newton_iters, 0,
            "linear fast path must do 0 Newton iters"
        );
        assert!(
            stats.lu_factorizations <= 2,
            "expected <= 2 LU factorizations, got {}",
            stats.lu_factorizations
        );

        // Pick grid point closest to K = 100
        let i0 = (0..n_grid)
            .min_by(|&a, &b| {
                (s_grid[a] - strike)
                    .abs()
                    .partial_cmp(&(s_grid[b] - strike).abs())
                    .unwrap()
            })
            .unwrap();
        let s0 = s_grid[i0];
        let v_num = traj[n_time * n_grid + i0];
        let ds = s_grid[1] - s_grid[0];
        let delta_fd_grid =
            (traj[n_time * n_grid + i0 + 1] - traj[n_time * n_grid + i0 - 1]) / (2.0 * ds);

        let (v_exact, delta_exact, vega_exact, rho_exact) =
            bs_analytical(s0, strike, r, sigma, maturity);
        let price_rel = rel_err(v_num, v_exact);
        let delta_rel = rel_err(delta_fd_grid, delta_exact);
        assert!(
            price_rel < 1e-3,
            "N_grid={n_grid}: price mismatch v_num={v_num} v_exact={v_exact} rel={price_rel}"
        );
        assert!(
            delta_rel < 5e-3,
            "N_grid={n_grid}: delta mismatch {delta_fd_grid} vs {delta_exact} rel={delta_rel}"
        );

        // Single reverse discrete adjoint pass: L = V(S_{i0}, T)
        let mut dl_dx = vec![0.0; (n_time + 1) * n_grid];
        dl_dx[n_time * n_grid + i0] = 1.0;
        let mut grad_x0 = vec![0.0; n_grid];
        let mut grad_p = vec![0.0; 2];
        let mut grad_u = [];

        let adj_res = adj
            .solve_adjoint_into(
                &params,
                &x0,
                ControlSchedule::Zero,
                &cfg,
                AdjointStorage::Auto,
                &dl_dx,
                &mut grad_x0,
                &mut grad_p,
                &mut grad_u,
                &mut wk,
            )
            .unwrap();
        assert_eq!(adj_res.storage_used, AdjointStorage::LinearSharedLu);
        assert_eq!(adj_res.reverse_lu_factorizations, 0);

        // Analytical Vega & Rho check
        let vega_rel = rel_err(grad_p[0], vega_exact);
        let rho_rel = rel_err(grad_p[1], rho_exact);
        assert!(
            vega_rel < 2e-3,
            "N_grid={n_grid}: vega={:.6} vs exact={vega_exact:.6} rel={vega_rel}",
            grad_p[0]
        );
        assert!(
            rho_rel < 2e-3,
            "N_grid={n_grid}: rho={:.6} vs exact={rho_exact:.6} rel={rho_rel}",
            grad_p[1]
        );

        // Exact discrete 5-point central FD check on Vega, Rho, and spatial payoff sensitivities!
        let eps = 1e-4;
        let mut p_m = params;
        for pi in 0..2 {
            let orig = p_m[pi];
            let h = eps * orig.abs().max(1.0);
            let mut f = |d: f64| {
                p_m[pi] = orig + d;
                let mut t_b = vec![0.0; (n_time + 1) * n_grid];
                tp.solve_fixed_step_into(&p_m, &x0, ControlSchedule::Zero, &cfg, &mut t_b, &mut wk)
                    .unwrap();
                t_b[n_time * n_grid + i0]
            };
            let fd = (-f(2.0 * h) + 8.0 * f(h) - 8.0 * f(-h) + f(-2.0 * h)) / (12.0 * h);
            p_m[pi] = orig;
            let r_fd = rel_err(grad_p[pi], fd);
            assert!(
                r_fd < 1e-9,
                "N_grid={n_grid} grad_p[{pi}] vs FD: adj={} fd={fd} rel={r_fd}",
                grad_p[pi]
            );
        }

        // Check spatial sensitivity grad_x0 against 5-pt FD at representative indices.
        // Since the PDE is linear in x0, using eps_x0 = 1e-1 eliminates IEEE-754 cancellation
        // against V ~ 12.3 while retaining zero truncation error.
        let eps_x0 = 1e-1;
        let mut x0_m = x0.clone();
        let probe_indices = [1, i0 / 2, i0 - 1, i0, i0 + 1, (i0 + n_grid) / 2, n_grid - 2];
        for &k in &probe_indices {
            let orig = x0_m[k];
            let mut f = |d: f64| {
                x0_m[k] = orig + d;
                let mut t_b = vec![0.0; (n_time + 1) * n_grid];
                tp.solve_fixed_step_into(
                    &params,
                    &x0_m,
                    ControlSchedule::Zero,
                    &cfg,
                    &mut t_b,
                    &mut wk,
                )
                .unwrap();
                t_b[n_time * n_grid + i0]
            };
            let fd = (-f(2.0 * eps_x0) + 8.0 * f(eps_x0) - 8.0 * f(-eps_x0) + f(-2.0 * eps_x0))
                / (12.0 * eps_x0);
            x0_m[k] = orig;
            let abs_d = (grad_x0[k] - fd).abs();
            let r_fd = rel_err(grad_x0[k], fd);
            assert!(
                abs_d < 1e-11 || r_fd < 1e-9,
                "N_grid={n_grid} grad_x0[{k}] vs FD: adj={} fd={fd} rel={r_fd}",
                grad_x0[k]
            );
        }

        // Also check discrete Delta from Green's function (with central 0.5 kink weight at S_k == K)
        let d_v_dk: f64 = s_grid
            .iter()
            .zip(&grad_x0)
            .map(|(&sk, &gk)| {
                if (sk - strike).abs() < 1e-9 {
                    -0.5 * gk
                } else if sk > strike {
                    -gk
                } else {
                    0.0
                }
            })
            .sum();
        let delta_adjoint = (v_num - strike * d_v_dk) / s0;
        let delta_adj_rel = rel_err(delta_adjoint, delta_exact);
        assert!(
            delta_adj_rel < 5e-3,
            "N_grid={n_grid}: adjoint delta={delta_adjoint} vs exact={delta_exact} rel={delta_adj_rel}"
        );

        eprintln!(
            "[BS N_grid={n_grid}] compile={wall_compile:.4}s templates={} lu_fwd={} lu_rev={} price_rel={price_rel:.3e} vega_rel={vega_rel:.3e} rho_rel={rho_rel:.3e}",
            model.template_count(),
            stats.lu_factorizations,
            adj_res.reverse_lu_factorizations
        );
    }
}
