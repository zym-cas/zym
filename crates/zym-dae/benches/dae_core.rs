use std::sync::Arc;

use criterion::{criterion_group, criterion_main, Criterion};
use zym_core::{Arena, ExprId, FunKind, RegionKind};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DiscreteAdjointPlan,
    InitialCondition, KernelTemplateDef, LinearCoeff, LinearizedFreqPlan, ParamBinding, SimdMode,
    SteadyConfig, SteadyPlan, TimeStepper, TransientConfig, TransientPlan,
};

fn sym_e(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn build_bs_model(n_grid: usize, s_max: f64) -> (Arena, Arc<DaeCompiledModel>, Vec<f64>) {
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

    b.add_linear_g(0, states[0], LinearCoeff::Const(1.0));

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
    let d2v = arena.add(
        RegionKind::Base,
        &[vr_e, arena.mul(RegionKind::Base, &[minus_two, vc_e]), vl_e],
    );
    let dv = arena.sub(RegionKind::Base, vr_e, vl_e);
    let f_stencil = arena.neg(
        RegionKind::Base,
        arena.sub(
            RegionKind::Base,
            arena.add(
                RegionKind::Base,
                &[
                    arena.mul(
                        RegionKind::Base,
                        &[
                            half,
                            arena.pow(RegionKind::Base, sig_e, two),
                            arena.pow(RegionKind::Base, spot_e, two),
                            arena.pow(RegionKind::Base, ids_e, two),
                            d2v,
                        ],
                    ),
                    arena.mul(RegionKind::Base, &[half, r_e, spot_e, ids_e, dv]),
                ],
            ),
            arena.mul(RegionKind::Base, &[r_e, vc_e]),
        ),
    );
    let tpl = KernelTemplateDef {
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
            &tpl,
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
    let model = Arc::new(b.compile().unwrap());
    (arena, model, s_grid)
}

fn build_cart_pole_model() -> (Arena, Arc<DaeCompiledModel>) {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);
    let x_id = b.add_differential_state(arena.symbol("x"));
    let v_id = b.add_differential_state(arena.symbol("v"));
    let th_id = b.add_differential_state(arena.symbol("theta"));
    let om_id = b.add_differential_state(arena.symbol("omega"));
    let _u_id = b.add_control(arena.symbol("u"));
    let _mc_id = b.add_param(arena.symbol("mc"));
    let _mp_id = b.add_param(arena.symbol("mp"));
    let _l_id = b.add_param(arena.symbol("L"));
    let _g_id = b.add_param(arena.symbol("g"));
    let damp_id = b.add_param(arena.symbol("b"));

    let v = sym_e(&arena, "v");
    let th = sym_e(&arena, "theta");
    let om = sym_e(&arena, "omega");
    let u = sym_e(&arena, "u");
    let mc = sym_e(&arena, "mc");
    let mp = sym_e(&arena, "mp");
    let l = sym_e(&arena, "L");
    let g = sym_e(&arena, "g");
    let sin_th = arena.intern_fun(RegionKind::Base, FunKind::Sin, &[th]);
    let cos_th = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[th]);
    let two = arena.int(RegionKind::Base, 2);
    let l2 = arena.pow(RegionKind::Base, l, two);

    b.add_linear_m(0, x_id, LinearCoeff::Const(1.0));
    b.add_linear_g(0, v_id, LinearCoeff::Const(-1.0));

    let q1 = arena.add(
        RegionKind::Base,
        &[
            arena.mul(
                RegionKind::Base,
                &[arena.add(RegionKind::Base, &[mc, mp]), v],
            ),
            arena.mul(RegionKind::Base, &[mp, l, om, cos_th]),
        ],
    );
    b.add_q_nl(1, q1);
    b.add_linear_g(1, v_id, LinearCoeff::Param(damp_id));
    b.add_f_nl(1, arena.neg(RegionKind::Base, u));

    b.add_linear_m(2, th_id, LinearCoeff::Const(1.0));
    b.add_linear_g(2, om_id, LinearCoeff::Const(-1.0));

    let q3 = arena.add(
        RegionKind::Base,
        &[
            arena.mul(RegionKind::Base, &[mp, l2, om]),
            arena.mul(RegionKind::Base, &[mp, l, v, cos_th]),
        ],
    );
    b.add_q_nl(3, q3);
    let f3 = arena.add(
        RegionKind::Base,
        &[
            arena.mul(RegionKind::Base, &[mp, l, v, om, sin_th]),
            arena.neg(
                RegionKind::Base,
                arena.mul(RegionKind::Base, &[mp, g, l, sin_th]),
            ),
        ],
    );
    b.add_f_nl(3, f3);
    let model = Arc::new(b.compile().unwrap());
    (arena, model)
}

fn build_electro_thermal_model() -> (Arena, Arc<DaeCompiledModel>) {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);
    let v1_id = b.add_algebraic_state(arena.symbol("v1"));
    let v2_id = b.add_algebraic_state(arena.symbol("v2"));
    let t1_id = b.add_differential_state(arena.symbol("t1"));
    let t2_id = b.add_differential_state(arena.symbol("t2"));
    let _vin_id = b.add_control(arena.symbol("vin"));

    let g_in_id = b.add_param(arena.symbol("g_in"));
    let g_12_id = b.add_param(arena.symbol("g_12"));
    let r0_id = b.add_param(arena.symbol("r0"));
    let alpha_id = b.add_param(arena.symbol("alpha_t"));
    let g_th_id = b.add_param(arena.symbol("g_th"));
    let c_th0_id = b.add_param(arena.symbol("c_th0"));
    let beta_c_id = b.add_param(arena.symbol("beta_c"));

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
    let g_in_e = sym_e(&arena, "g_in");
    let vin_e = sym_e(&arena, "vin");
    b.add_linear_b(
        0,
        LinearCoeff::Expr(arena.mul(RegionKind::Base, &[g_in_e, vin_e])),
    );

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
    let minus_one = arena.int(RegionKind::Base, -1);
    let r_expr = arena.mul(
        RegionKind::Base,
        &[
            sr0_e,
            arena.add(
                RegionKind::Base,
                &[
                    ExprId::ONE,
                    arena.mul(RegionKind::Base, &[salpha_e, lt_e]),
                    arena.mul(
                        RegionKind::Base,
                        &[
                            arena.float(RegionKind::Base, 0.02),
                            arena.pow(RegionKind::Base, lt_e, two),
                        ],
                    ),
                ],
            ),
        ],
    );
    let inv_r = arena.pow(RegionKind::Base, r_expr, minus_one);
    let f_v = arena.mul(RegionKind::Base, &[lv_e, inv_r]);
    let f_t = arena.neg(
        RegionKind::Base,
        arena.mul(
            RegionKind::Base,
            &[arena.pow(RegionKind::Base, lv_e, two), inv_r],
        ),
    );
    let q_t = arena.mul(
        RegionKind::Base,
        &[
            scth_e,
            lt_e,
            arena.add(
                RegionKind::Base,
                &[ExprId::ONE, arena.mul(RegionKind::Base, &[sbeta_e, lt_e])],
            ),
        ],
    );
    let tpl = KernelTemplateDef {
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
    b.add_kernel_instance(&tpl, &[v1_id, t1_id], &[], &bindings, &[0, 2]);
    b.add_kernel_instance(&tpl, &[v2_id, t2_id], &[], &bindings, &[1, 3]);
    b.add_observable(sym_e(&arena, "v2"));
    let model = Arc::new(b.compile().unwrap());
    (arena, model)
}

fn bench_compile_scaling(c: &mut Criterion) {
    let mut g = c.benchmark_group("dae_compile_scaling");
    g.bench_function("bs_100_compile", |b| {
        b.iter(|| build_bs_model(100, 247.5));
    });
    g.bench_function("bs_1000_compile", |b| {
        b.iter(|| build_bs_model(1000, 249.75));
    });
    g.finish();
}

fn bench_black_scholes(c: &mut Criterion) {
    let mut g = c.benchmark_group("dae_black_scholes");
    let (_a100, m100, grid100) = build_bs_model(100, 247.5);
    let tp100 = TransientPlan::new(m100.clone());
    let adj100 = DiscreteAdjointPlan::new(m100.clone());
    let mut wk100 = m100.new_workspace();
    let x0_100: Vec<f64> = grid100.iter().map(|&s| (s - 100.0).max(0.0)).collect();
    let params = [0.30, 0.05];
    let n_time = 100usize;
    let mut traj100 = vec![0.0; (n_time + 1) * 100];
    let mut dl100 = vec![0.0; (n_time + 1) * 100];
    dl100[n_time * 100 + 40] = 1.0;
    let mut gx0_100 = vec![0.0; 100];
    let mut gp = [0.0; 2];
    let mut gu = [];

    let cfg_fast = TransientConfig {
        method: TimeStepper::Trapezoidal,
        rannacher_steps: 2,
        ic: InitialCondition::Fixed,
        t_start: 0.0,
        dt: 0.01,
        n_steps: n_time,
        force_nonlinear: false,
        ..Default::default()
    };
    let cfg_nl = TransientConfig {
        force_nonlinear: true,
        ..cfg_fast.clone()
    };

    g.bench_function("bs_100_fwd_linear_fast_path", |b| {
        b.iter(|| {
            tp100
                .solve_fixed_step_into(
                    &params,
                    &x0_100,
                    ControlSchedule::Zero,
                    &cfg_fast,
                    &mut traj100,
                    &mut wk100,
                )
                .unwrap();
        });
    });
    g.bench_function("bs_100_fwd_forced_nonlinear", |b| {
        b.iter(|| {
            tp100
                .solve_fixed_step_into(
                    &params,
                    &x0_100,
                    ControlSchedule::Zero,
                    &cfg_nl,
                    &mut traj100,
                    &mut wk100,
                )
                .unwrap();
        });
    });
    g.bench_function("bs_100_adj_linear_shared_lu", |b| {
        b.iter(|| {
            adj100
                .solve_adjoint_into(
                    &params,
                    &x0_100,
                    ControlSchedule::Zero,
                    &cfg_fast,
                    AdjointStorage::LinearSharedLu,
                    &dl100,
                    &mut gx0_100,
                    &mut gp,
                    &mut gu,
                    &mut wk100,
                )
                .unwrap();
        });
    });
    g.bench_function("bs_100_adj_forced_nonlinear_recompute", |b| {
        b.iter(|| {
            adj100
                .solve_adjoint_into(
                    &params,
                    &x0_100,
                    ControlSchedule::Zero,
                    &cfg_nl,
                    AdjointStorage::TrajectoryRecompute,
                    &dl100,
                    &mut gx0_100,
                    &mut gp,
                    &mut gu,
                    &mut wk100,
                )
                .unwrap();
        });
    });

    let (_a1k, m1k, grid1k) = build_bs_model(1000, 249.75);
    let tp1k = TransientPlan::new(m1k.clone());
    let adj1k = DiscreteAdjointPlan::new(m1k.clone());
    let mut wk1k = m1k.new_workspace();
    let x0_1k: Vec<f64> = grid1k.iter().map(|&s| (s - 100.0).max(0.0)).collect();
    let mut traj1k = vec![0.0; (n_time + 1) * 1000];
    let mut dl1k = vec![0.0; (n_time + 1) * 1000];
    dl1k[n_time * 1000 + 400] = 1.0;
    let mut gx0_1k = vec![0.0; 1000];

    g.bench_function("bs_1000_fwd_linear_fast_path", |b| {
        b.iter(|| {
            tp1k.solve_fixed_step_into(
                &params,
                &x0_1k,
                ControlSchedule::Zero,
                &cfg_fast,
                &mut traj1k,
                &mut wk1k,
            )
            .unwrap();
        });
    });
    g.bench_function("bs_1000_adj_linear_shared_lu", |b| {
        b.iter(|| {
            adj1k
                .solve_adjoint_into(
                    &params,
                    &x0_1k,
                    ControlSchedule::Zero,
                    &cfg_fast,
                    AdjointStorage::LinearSharedLu,
                    &dl1k,
                    &mut gx0_1k,
                    &mut gp,
                    &mut gu,
                    &mut wk1k,
                )
                .unwrap();
        });
    });

    g.finish();
}

fn bench_robotics_simd(c: &mut Criterion) {
    let mut g = c.benchmark_group("dae_robotics_64corner_simd");
    let (_a, model) = build_cart_pole_model();
    let tp = TransientPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let n = 4usize;
    let np = 5usize;
    let n_corners = 64usize;
    let n_steps = 40usize;
    let u_const = [0.4f64];
    let mut params_batch = vec![0.0; n_corners * np];
    let mut x0_batch = vec![0.0; n_corners * n];
    for i in 0..n_corners {
        let f = (i as f64) / (n_corners as f64);
        params_batch[i * np + 0] = 0.9 + 0.3 * f;
        params_batch[i * np + 1] = 0.2 + 0.1 * f;
        params_batch[i * np + 2] = 0.5 + 0.2 * f;
        params_batch[i * np + 3] = 9.81;
        params_batch[i * np + 4] = 0.05 + 0.05 * f;
        x0_batch[i * n + 2] = 0.15 + 0.1 * f;
    }
    let mut traj = vec![0.0; n_corners * (n_steps + 1) * n];
    let mut conv = vec![false; n_corners];

    for (name, mode) in [
        ("scalar", SimdMode::Off),
        ("avx2", SimdMode::Avx2),
        ("avx512", SimdMode::Avx512),
    ] {
        if !mode.is_available() {
            continue;
        }
        let cfg = TransientConfig {
            method: TimeStepper::Bdf2,
            dt: 0.015,
            n_steps,
            simd_mode: mode,
            ..Default::default()
        };
        g.bench_function(name, |b| {
            b.iter(|| {
                tp.solve_fixed_step_batch_into(
                    n_corners,
                    &params_batch,
                    &x0_batch,
                    ControlSchedule::Constant(&u_const),
                    &cfg,
                    &mut traj,
                    &mut conv,
                    &mut wk,
                )
                .unwrap();
            });
        });
    }
    g.finish();
}

fn bench_electro_thermal(c: &mut Criterion) {
    let mut g = c.benchmark_group("dae_electro_thermal");
    let (_a, model) = build_electro_thermal_model();
    let sp = SteadyPlan::new(model.clone());
    let fp = LinearizedFreqPlan::new(model.clone());
    let mut wk = model.new_workspace();

    let params = [0.5, 0.25, 2.0, 0.15, 0.4, 0.05, 0.08];
    let u0 = [4.0];
    let scfg = SteadyConfig::default();
    let mut x_star = [0.0; 4];
    sp.solve_checked_into(&params, &u0, &mut x_star, &scfg, &mut wk)
        .unwrap();

    let freqs: Vec<[f64; 2]> = (0..64).map(|k| [0.0, 0.1 * 1.15f64.powi(k)]).collect();
    let u_in = vec![[1.0, 0.0]; freqs.len()];
    let mut x_out = vec![[0.0, 0.0]; freqs.len() * 4];
    let mut y_out = vec![[0.0, 0.0]; freqs.len()];
    let dl_dy = vec![[1.0, 0.1]; freqs.len()];
    let mut gp = vec![0.0; params.len()];
    let mut gu = [0.0; 1];

    g.bench_function("steady_solve", |b| {
        b.iter(|| {
            x_star = [0.0; 4];
            sp.solve_checked_into(&params, &u0, &mut x_star, &scfg, &mut wk)
                .unwrap();
        });
    });
    g.bench_function("freq_sweep_64pts", |b| {
        b.iter(|| {
            fp.sweep_into(
                &params, &u0, &x_star, &freqs, &u_in, &mut x_out, &mut y_out, 0.0, &mut wk,
            )
            .unwrap();
        });
    });
    g.bench_function("coupled_freq_vjp_64pts", |b| {
        b.iter(|| {
            fp.solve_vjp_into(
                &params,
                &u0,
                &x_star,
                &freqs,
                &u_in,
                None,
                Some(&dl_dy),
                &mut gp,
                &mut gu,
                0.0,
                &mut wk,
            )
            .unwrap();
        });
    });

    g.finish();
}

criterion_group!(
    benches,
    bench_compile_scaling,
    bench_black_scholes,
    bench_robotics_simd,
    bench_electro_thermal
);
criterion_main!(benches);
