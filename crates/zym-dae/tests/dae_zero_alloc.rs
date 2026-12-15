use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use zym_core::{Arena, ExprId, FunKind, RegionKind};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DiscreteAdjointPlan,
    InitialCondition, KernelTemplateDef, LinearCoeff, LinearizedFreqPlan, ParamBinding, SimdMode,
    SteadyConfig, SteadyPlan, TimeStepper, TransientConfig, TransientPlan,
};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<F: FnOnce()>(f: F) -> usize {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    f();
    COUNTING.store(false, Ordering::SeqCst);
    ALLOC_COUNT.load(Ordering::SeqCst)
}

fn sym_e(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, s)
}

fn build_nonlinear_et() -> (Arena, Arc<DaeCompiledModel>) {
    let arena = Arena::new(1);
    let mut b = DaeBuilder::new(&arena);

    let v1_id = b.add_algebraic_state(arena.symbol("v1"));
    let t1_id = b.add_differential_state(arena.symbol("t1"));
    let _u_id = b.add_control(arena.symbol("vin"));

    let gin_id = b.add_param(arena.symbol("gin"));
    let r0_id = b.add_param(arena.symbol("r0"));
    let alpha_id = b.add_param(arena.symbol("alpha"));
    let gth_id = b.add_param(arena.symbol("gth"));
    let cth_id = b.add_param(arena.symbol("cth"));

    b.add_linear_g(0, v1_id, LinearCoeff::Param(gin_id));
    let gin_e = sym_e(&arena, "gin");
    let vin_e = sym_e(&arena, "vin");
    b.add_linear_b(
        0,
        LinearCoeff::Expr(arena.mul(RegionKind::Base, &[gin_e, vin_e])),
    );
    b.add_linear_g(1, t1_id, LinearCoeff::Param(gth_id));

    let v1 = sym_e(&arena, "v1");
    let t1 = sym_e(&arena, "t1");
    let r0 = sym_e(&arena, "r0");
    let alpha = sym_e(&arena, "alpha");
    let cth = sym_e(&arena, "cth");
    let two = arena.int(RegionKind::Base, 2);
    let minus_one = arena.int(RegionKind::Base, -1);

    let r_t = arena.mul(
        RegionKind::Base,
        &[
            r0,
            arena.add(
                RegionKind::Base,
                &[
                    ExprId::ONE,
                    arena.mul(RegionKind::Base, &[alpha, t1]),
                    arena.mul(
                        RegionKind::Base,
                        &[
                            arena.float(RegionKind::Base, 0.02),
                            arena.pow(RegionKind::Base, t1, two),
                        ],
                    ),
                ],
            ),
        ],
    );
    let inv_r = arena.pow(RegionKind::Base, r_t, minus_one);
    b.add_f_nl(0, arena.mul(RegionKind::Base, &[v1, inv_r]));
    b.add_f_nl(
        1,
        arena.neg(
            RegionKind::Base,
            arena.mul(
                RegionKind::Base,
                &[arena.pow(RegionKind::Base, v1, two), inv_r],
            ),
        ),
    );
    b.add_q_nl(
        1,
        arena.mul(
            RegionKind::Base,
            &[
                cth,
                t1,
                arena.add(
                    RegionKind::Base,
                    &[
                        ExprId::ONE,
                        arena.mul(RegionKind::Base, &[arena.float(RegionKind::Base, 0.05), t1]),
                    ],
                ),
            ],
        ),
    );
    b.add_observable(v1);

    let _ = (r0_id, alpha_id, cth_id);
    let model = Arc::new(b.compile().unwrap());
    (arena, model)
}

fn build_bs_100() -> (Arena, Arc<DaeCompiledModel>) {
    let n_grid = 100usize;
    let s_max = 400.0;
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
                ParamBinding::Const((i as f64) * ds),
                ParamBinding::Const(inv_ds),
            ],
            &[i],
        );
    }
    let last = n_grid - 1;
    let s_last = (last as f64) * ds;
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
    (arena, model)
}

#[test]
fn zero_heap_allocations_after_warmup() {
    // 1. Nonlinear electro-thermal model: Steady + Freq + Transient + TrajectoryRecompute Adjoint
    let (_a1, nl_model) = build_nonlinear_et();
    let sp = SteadyPlan::new(nl_model.clone());
    let fp = LinearizedFreqPlan::new(nl_model.clone());
    let tp = TransientPlan::new(nl_model.clone());
    let adj = DiscreteAdjointPlan::new(nl_model.clone());
    let mut wk = nl_model.new_workspace();

    let params = [0.5, 2.0, 0.15, 0.4, 0.05];
    let u0 = [4.0];
    let scfg = SteadyConfig::default();
    let mut x_star = [0.0; 2];
    let dl_dx = [1.0, 0.5];
    let mut grad_p = [0.0; 5];
    let mut grad_u0 = [0.0; 1];

    // Warm-up Steady solve + VJP
    let r = sp
        .solve_checked_into(&params, &u0, &mut x_star, &scfg, &mut wk)
        .unwrap();
    assert!(r.converged);
    sp.solve_vjp_into(
        &params,
        &u0,
        &x_star,
        &dl_dx,
        &mut grad_p,
        &mut grad_u0,
        &scfg,
        &mut wk,
    )
    .unwrap();

    let alloc_steady_solve = measure_allocs(|| {
        x_star = [0.0; 2];
        let _ = sp
            .solve_checked_into(&params, &u0, &mut x_star, &scfg, &mut wk)
            .unwrap();
    });
    assert_eq!(
        alloc_steady_solve, 0,
        "SteadyPlan::solve_checked_into allocated"
    );

    let alloc_steady_vjp = measure_allocs(|| {
        sp.solve_vjp_into(
            &params,
            &u0,
            &x_star,
            &dl_dx,
            &mut grad_p,
            &mut grad_u0,
            &scfg,
            &mut wk,
        )
        .unwrap();
    });
    assert_eq!(alloc_steady_vjp, 0, "SteadyPlan::solve_vjp_into allocated");

    // Warm-up Freq sweep + VJP
    let freqs = [[0.0, 1.0], [0.0, 10.0], [0.0, 100.0]];
    let u_in = [[1.0, 0.0]; 3];
    let mut x_out = [[0.0, 0.0]; 6];
    let mut y_out = [[0.0, 0.0]; 3];
    let dl_dy = [[1.0, 0.2]; 3];
    wk.ensure_freq_points(freqs.len());
    fp.sweep_into(
        &params, &u0, &x_star, &freqs, &u_in, &mut x_out, &mut y_out, 0.0, &mut wk,
    )
    .unwrap();
    fp.solve_vjp_into(
        &params,
        &u0,
        &x_star,
        &freqs,
        &u_in,
        None,
        Some(&dl_dy),
        &mut grad_p,
        &mut grad_u0,
        0.0,
        &mut wk,
    )
    .unwrap();

    let alloc_freq_sweep = measure_allocs(|| {
        fp.sweep_into(
            &params, &u0, &x_star, &freqs, &u_in, &mut x_out, &mut y_out, 0.0, &mut wk,
        )
        .unwrap();
    });
    assert_eq!(
        alloc_freq_sweep, 0,
        "LinearizedFreqPlan::sweep_into allocated"
    );

    let alloc_freq_vjp = measure_allocs(|| {
        fp.solve_vjp_into(
            &params,
            &u0,
            &x_star,
            &freqs,
            &u_in,
            None,
            Some(&dl_dy),
            &mut grad_p,
            &mut grad_u0,
            0.0,
            &mut wk,
        )
        .unwrap();
    });
    assert_eq!(
        alloc_freq_vjp, 0,
        "LinearizedFreqPlan::solve_vjp_into allocated"
    );

    // Warm-up Nonlinear BDF-2 Transient + TrajectoryRecompute Adjoint
    let n_steps = 25usize;
    let tcfg = TransientConfig {
        method: TimeStepper::Bdf2,
        rannacher_steps: 1,
        ic: InitialCondition::Fixed,
        t_start: 0.0,
        dt: 0.01,
        n_steps,
        ..Default::default()
    };
    let x0_nl = [0.0, 0.0];
    let mut nl_traj = vec![0.0; (n_steps + 1) * 2];
    let dl_dx_traj = vec![0.1; (n_steps + 1) * 2];
    let mut grad_x0 = [0.0; 2];
    let mut grad_u_nl = vec![0.0; n_steps + 1];
    let u_seq = vec![3.0; n_steps + 1];
    let ctrl_nl = ControlSchedule::PiecewiseConstant {
        data: &u_seq,
        n_controls: 1,
    };

    wk.ensure_horizon(n_steps, false);
    tp.solve_fixed_step_into(&params, &x0_nl, ctrl_nl, &tcfg, &mut nl_traj, &mut wk)
        .unwrap();
    adj.solve_adjoint_into(
        &params,
        &x0_nl,
        ctrl_nl,
        &tcfg,
        AdjointStorage::TrajectoryRecompute,
        &dl_dx_traj,
        &mut grad_x0,
        &mut grad_p,
        &mut grad_u_nl,
        &mut wk,
    )
    .unwrap();

    let alloc_nl_transient = measure_allocs(|| {
        tp.solve_fixed_step_into(&params, &x0_nl, ctrl_nl, &tcfg, &mut nl_traj, &mut wk)
            .unwrap();
    });
    assert_eq!(
        alloc_nl_transient, 0,
        "Nonlinear BDF-2 TransientPlan allocated"
    );

    let alloc_nl_adjoint = measure_allocs(|| {
        adj.solve_adjoint_into(
            &params,
            &x0_nl,
            ctrl_nl,
            &tcfg,
            AdjointStorage::TrajectoryRecompute,
            &dl_dx_traj,
            &mut grad_x0,
            &mut grad_p,
            &mut grad_u_nl,
            &mut wk,
        )
        .unwrap();
    });
    assert_eq!(
        alloc_nl_adjoint, 0,
        "Nonlinear TrajectoryRecompute DiscreteAdjointPlan allocated"
    );

    // 2. 100-node Black-Scholes Linear Fast Path + LinearSharedLu Adjoint
    let (_a2, bs_model) = build_bs_100();
    let bs_tp = TransientPlan::new(bs_model.clone());
    let bs_adj = DiscreteAdjointPlan::new(bs_model.clone());
    let mut bs_wk = bs_model.new_workspace();

    let bs_n = 100usize;
    let bs_steps = 50usize;
    let bs_params = [0.25, 0.05];
    let bs_x0: Vec<f64> = (0..bs_n)
        .map(|i| ((i as f64) * 400.0 / 99.0 - 100.0).max(0.0))
        .collect();
    let mut bs_traj = vec![0.0; (bs_steps + 1) * bs_n];
    let mut bs_dl_dx = vec![0.0; (bs_steps + 1) * bs_n];
    bs_dl_dx[bs_steps * bs_n + 25] = 1.0;
    let mut bs_grad_x0 = vec![0.0; bs_n];
    let mut bs_grad_p = [0.0; 2];
    let mut bs_grad_u = [];
    let bs_cfg = TransientConfig {
        method: TimeStepper::Trapezoidal,
        rannacher_steps: 2,
        ic: InitialCondition::Fixed,
        t_start: 0.0,
        dt: 0.02,
        n_steps: bs_steps,
        simd_mode: SimdMode::Auto,
        ..Default::default()
    };

    bs_wk.ensure_horizon(bs_steps, false);
    bs_tp
        .solve_fixed_step_into(
            &bs_params,
            &bs_x0,
            ControlSchedule::Zero,
            &bs_cfg,
            &mut bs_traj,
            &mut bs_wk,
        )
        .unwrap();
    bs_adj
        .solve_adjoint_into(
            &bs_params,
            &bs_x0,
            ControlSchedule::Zero,
            &bs_cfg,
            AdjointStorage::LinearSharedLu,
            &bs_dl_dx,
            &mut bs_grad_x0,
            &mut bs_grad_p,
            &mut bs_grad_u,
            &mut bs_wk,
        )
        .unwrap();

    let alloc_bs_transient = measure_allocs(|| {
        bs_tp
            .solve_fixed_step_into(
                &bs_params,
                &bs_x0,
                ControlSchedule::Zero,
                &bs_cfg,
                &mut bs_traj,
                &mut bs_wk,
            )
            .unwrap();
    });
    assert_eq!(
        alloc_bs_transient, 0,
        "Black-Scholes linear fast path allocated"
    );

    let alloc_bs_adjoint = measure_allocs(|| {
        bs_adj
            .solve_adjoint_into(
                &bs_params,
                &bs_x0,
                ControlSchedule::Zero,
                &bs_cfg,
                AdjointStorage::LinearSharedLu,
                &bs_dl_dx,
                &mut bs_grad_x0,
                &mut bs_grad_p,
                &mut bs_grad_u,
                &mut bs_wk,
            )
            .unwrap();
    });
    assert_eq!(
        alloc_bs_adjoint, 0,
        "Black-Scholes LinearSharedLu DiscreteAdjointPlan allocated"
    );

    // Silence unused FunKind import if any
    let _ = FunKind::Sin;
}
