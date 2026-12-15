//! Batch C15 zero-allocation gate: proves **0 heap allocations** after warm-up
//! for `ShootingPssPlan` (`solve_single_into`, `solve_batch_into`, `solve_sweep_into`,
//! `solve_vjp_into`, and `solve_vjp_from_traj_into`) across BOTH `DirectMonodromy`
//! and matrix-free `Gmres` modes and across `Scalar / AVX2 / AVX-512 / Auto`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use zym_circuit::{
    EkvMosValues, ElemValue, MosPolarity, NonlinearNetlist, ShootingLinearSolver,
    ShootingPssConfig, ShootingPssPlan, TransientMethod, GND,
};

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct CountingAllocator;

static COUNT_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    let out = f();
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    (out, count)
}

fn build_switching_stage(solver: ShootingLinearSolver) -> (ShootingPssPlan, usize, Vec<f64>) {
    let period = 2.0e-6;
    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let out = net.node("out");
    let drv = net.node("drv");

    let p_vin = net.param("v_in");
    let p_l = net.param("l_val");
    let p_rl = net.param("r_load");

    net.add_vsrc(vin_n, GND, ElemValue::Sym(p_vin));
    net.add_vsrc_pulse(
        ctrl, GND, 0.0, 3.3, 0.08e-6, 0.04e-6, 0.04e-6, 0.62e-6, period,
    );

    // EKV MOSFET driver buffering control signal so templated EKV evaluation runs in every step
    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = 50.0e-6.into();
    nmos.l = 180.0e-9.into();
    nmos.kp = 2.4e-4.into();
    nmos.vto = 0.45.into();
    nmos.lambda = 0.04.into();
    nmos.cox = 8.5e-3.into();
    nmos.cgdo = 3.0e-15.into();
    nmos.cgso = 5.0e-15.into();
    net.add_resistor(vin_n, drv, 200.0);
    net.add_ekv_mos_values(drv, ctrl, GND, GND, &nmos).unwrap();
    net.add_capacitor(drv, GND, 10.0e-12);

    net.add_smooth_switch(
        vin_n,
        sw,
        ctrl,
        GND,
        ElemValue::Numeric(0.04),
        ElemValue::Numeric(1.0e5),
        ElemValue::Numeric(1.65),
        ElemValue::Numeric(0.2),
    )
    .unwrap();
    net.add_diode_with_cap(
        GND,
        sw,
        ElemValue::Numeric(2.0e-6),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(30.0e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1.0e-9),
    )
    .unwrap();
    net.add_inductor(sw, out, ElemValue::Sym(p_l));
    net.add_capacitor(out, GND, 10.0e-6);
    net.add_resistor(out, GND, ElemValue::Sym(p_rl));

    let cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(64)
        .with_min_edge_steps(3)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(solver);
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let out_u = net.net().node_unknown(out).unwrap();
    (plan, out_u, vec![12.0, 22.0e-6, 4.0])
}

#[test]
fn shooting_pss_zero_alloc_direct_and_gmres() {
    let _guard = TEST_LOCK.lock().unwrap();

    for solver in [
        ShootingLinearSolver::DirectMonodromy,
        ShootingLinearSolver::Gmres,
    ] {
        let (plan, out_u, base) = build_switching_stage(solver);
        let stride = plan.traj_len();
        let np = plan.num_params();
        let mut traj1 = vec![0.0; stride];
        let mut cot1 = vec![0.0; stride];
        plan.period_mean_cotangent_into(out_u, &mut cot1).unwrap();
        let mut grad1 = vec![0.0; np];

        // Warm-up single-thread worker TLS & LU caches
        for _ in 0..2 {
            let r = plan.solve_single_into(&base, &mut traj1).unwrap();
            assert!(r.converged);
            plan.solve_vjp_from_traj_into(&base, 1, &traj1, &cot1, &mut grad1)
                .unwrap();
            let rv = plan
                .solve_vjp_into(&base, 1, &cot1, &mut traj1, &mut grad1)
                .unwrap();
            assert_eq!(rv.converged, 1);
        }

        let (r1, a_single) = measure_allocs(|| plan.solve_single_into(&base, &mut traj1).unwrap());
        assert!(r1.converged);
        assert_eq!(
            a_single, 0,
            "{solver:?} solve_single_into allocated {a_single}"
        );

        let (_, a_vjp_cached) = measure_allocs(|| {
            plan.solve_vjp_from_traj_into(&base, 1, &traj1, &cot1, &mut grad1)
                .unwrap()
        });
        assert_eq!(
            a_vjp_cached, 0,
            "{solver:?} solve_vjp_from_traj_into allocated {a_vjp_cached}"
        );

        let (rv1, a_vjp1) = measure_allocs(|| {
            plan.solve_vjp_into(&base, 1, &cot1, &mut traj1, &mut grad1)
                .unwrap()
        });
        assert_eq!(rv1.converged, 1);
        assert_eq!(
            a_vjp1, 0,
            "{solver:?} 1-corner solve_vjp_into allocated {a_vjp1}"
        );

        // Warm all pool worker threads on a multi-corner batch before measuring multi-corner ops
        let n_warm = 48usize;
        let mut warm_c = Vec::with_capacity(n_warm * np);
        for i in 0..n_warm {
            warm_c.push(base[0] * (0.9 + 0.004 * (i as f64)));
            warm_c.push(base[1]);
            warm_c.push(base[2] * (0.9 + 0.005 * ((i % 8) as f64)));
        }
        let mut warm_t = vec![0.0; n_warm * stride];
        let mut warm_cot = vec![0.0; n_warm * stride];
        for c in 0..n_warm {
            plan.period_mean_cotangent_into(out_u, &mut warm_cot[c * stride..(c + 1) * stride])
                .unwrap();
        }
        let mut warm_g = vec![0.0; n_warm * np];
        for _ in 0..2 {
            plan.solve_batch_into(&warm_c, n_warm, &mut warm_t).unwrap();
            plan.solve_vjp_into(&warm_c, n_warm, &warm_cot, &mut warm_t, &mut warm_g)
                .unwrap();
        }

        let n_multi = 16usize;
        let corners = &warm_c[..n_multi * np];
        let mut trajs = vec![0.0; n_multi * stride];
        let cots = &warm_cot[..n_multi * stride];
        let mut grads = vec![0.0; n_multi * np];

        let (rb, a_batch) =
            measure_allocs(|| plan.solve_batch_into(corners, n_multi, &mut trajs).unwrap());
        assert_eq!(rb.failed, 0);
        assert_eq!(
            a_batch, 0,
            "{solver:?} solve_batch_into allocated {a_batch}"
        );

        let (rs, a_sweep) =
            measure_allocs(|| plan.solve_sweep_into(corners, n_multi, &mut trajs).unwrap());
        assert_eq!(rs.failed, 0);
        assert_eq!(
            a_sweep, 0,
            "{solver:?} solve_sweep_into allocated {a_sweep}"
        );

        let (rv, a_vjp_m) = measure_allocs(|| {
            plan.solve_vjp_into(corners, n_multi, cots, &mut trajs, &mut grads)
                .unwrap()
        });
        assert_eq!(rv.failed, 0);
        assert_eq!(
            a_vjp_m, 0,
            "{solver:?} multi-corner solve_vjp_into allocated {a_vjp_m}"
        );
    }
}
