//! the fixed-step transient hot loop performs zero heap allocations.
//!
//! This lives in its own integration-test binary so the global allocation
//! counter is not polluted by other tests running concurrently.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_circuit::{
    InitialCondition, NonlinearNetlist, NonlinearTransientPlan, SimdMode, TransientConfig, GND,
};

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

/// The two tests share the process-wide counter, so their measurement
/// windows must not overlap: the harness runs them on separate threads.
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// An `R`-`C`-diode ladder driven by a pulse: one nonlinear device, one
/// capacitor and one resistor per stage, so the hot loop exercises the fused
/// Jacobian, the reactive companion stamps and the history updates.
fn ladder(stages: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let p_vdd = net.param("vdd");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0);
    let _ = p_vdd;
    let mut prev = src;
    let mut last = src;
    for _ in 0..stages {
        let node = net.add_node();
        net.add_resistor(prev, node, 25.0);
        net.add_diode(node, GND, 1e-13, 0.025_852).expect("diode");
        net.add_capacitor(node, GND, 1e-13);
        prev = node;
        last = node;
    }
    (net, last.0 as usize - 1)
}

/// Same ladder, but with symbolic diode `Is`/`nVt` and capacitor values so the
/// adjoint fused-program path is exercised during the VJP measurement.
fn param_ladder(stages: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    let p_c = net.param("c");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0);
    let mut prev = src;
    let mut last = src;
    for _ in 0..stages {
        let node = net.add_node();
        net.add_resistor(prev, node, 25.0);
        net.add_diode(node, GND, p_is, p_nvt).expect("diode");
        net.add_capacitor(node, GND, p_c);
        prev = node;
        last = node;
    }
    (net, last.0 as usize - 1)
}

#[test]
fn transient_hot_loop_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, probe) = ladder(20);
    let cfg = TransientConfig {
        method: zym_circuit::TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg).expect("plan");
    let n = plan.unknowns();
    let n_steps = 60usize;

    for &(mode, cases) in &[
        (SimdMode::Off, 1usize),
        (SimdMode::Avx2, 4usize),
        (SimdMode::Avx512, 8usize),
        (SimdMode::Auto, 8usize),
    ] {
        if !mode.is_available() {
            continue;
        }
        let corners: Vec<f64> = (0..cases).map(|i| 2.0 + 0.25 * i as f64).collect();
        let mut out = vec![0.0f64; cases * (n_steps + 1)];
        let run = |out: &mut [f64]| {
            plan.solve_fixed_step_into(&corners, cases, None, 1e-9, n_steps, &[probe], out, mode)
                .expect("solve")
        };
        // Warm every thread-local scratch block and the native JIT kernels.
        for _ in 0..3 {
            run(&mut out);
        }
        ALLOCATIONS.store(0, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::SeqCst);
        let stats = run(&mut out);
        ACTIVE.store(false, Ordering::SeqCst);
        let allocations = ALLOCATIONS.load(Ordering::Relaxed);
        assert_eq!(stats.fallback_steps, 0, "{mode:?} used the cold rescue");
        assert_eq!(stats.failed, 0, "{mode:?} not converged: {stats:?}");
        assert_eq!(stats.nan_count, 0, "{mode:?} produced NaNs");
        assert_eq!(probe < n, true, "probe inside the unknown vector");
        assert_eq!(out.len(), cases * (n_steps + 1), "waveform layout");
        assert_eq!(
            allocations, 0,
            "{mode:?} performed {allocations} heap allocation(s) in the transient loop"
        );
    }
}

#[test]
fn transient_adjoint_hot_loop_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, probe) = param_ladder(20);
    let n_steps = 60usize;
    let stride = n_steps + 1;
    // A handful of distinct, small corner scales keep every lane finite.
    for method in [
        zym_circuit::TransientMethod::BackwardEuler,
        zym_circuit::TransientMethod::Trapezoidal,
        zym_circuit::TransientMethod::Bdf2,
    ] {
        let cfg = TransientConfig {
            method,
            ic: InitialCondition::DcOp,
            ..Default::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
        for &(mode, cases) in &[
            (SimdMode::Off, 1usize),
            (SimdMode::Avx2, 4usize),
            (SimdMode::Avx512, 8usize),
            (SimdMode::Auto, 8usize),
        ] {
            if !mode.is_available() {
                continue;
            }
            let n_params = plan.param_count();
            let mut corners = Vec::with_capacity(cases * n_params);
            for i in 0..cases {
                corners.extend_from_slice(&[2.0 + 0.25 * i as f64, 1e-13, 0.025_852]);
            }
            let mut dloss = vec![0.0f64; cases * stride];
            for i in 0..cases {
                for n in 0..stride {
                    dloss[i * stride + n] = 0.01 * (1 + (i + n) % 5) as f64;
                }
            }
            let mut probes = vec![0.0f64; cases * stride];
            let mut grads = vec![0.0f64; cases * n_params];
            let target = vec![0.0f64; cases * stride];
            let mut loss = vec![0.0f64; cases];
            let mut run = |probes: &mut [f64], grads: &mut [f64]| {
                let stats = plan
                    .solve_fixed_step_vjp_into(
                        &corners,
                        1e-9,
                        n_steps,
                        &[probe],
                        &dloss,
                        probes,
                        grads,
                        &cfg,
                        mode,
                    )
                    .expect("vjp");
                plan.solve_fixed_step_mse_vjp_into(
                    &corners,
                    1e-9,
                    n_steps,
                    &[probe],
                    &target,
                    &mut loss,
                    probes,
                    grads,
                    &cfg,
                    mode,
                )
                .expect("mse vjp");
                stats
            };
            for _ in 0..3 {
                run(&mut probes, &mut grads);
            }
            ALLOCATIONS.store(0, Ordering::Relaxed);
            ACTIVE.store(true, Ordering::SeqCst);
            let stats = run(&mut probes, &mut grads);
            ACTIVE.store(false, Ordering::SeqCst);
            let allocations = ALLOCATIONS.load(Ordering::Relaxed);
            assert_eq!(stats.failed, 0, "{method:?}/{mode:?}: {stats:?}");
            assert_eq!(
                stats.fallback_steps, 0,
                "{method:?}/{mode:?} used a cold rescue: {stats:?}"
            );
            assert_eq!(stats.nan_count, 0, "{method:?}/{mode:?}: {stats:?}");
            assert_eq!(
                allocations, 0,
                "{method:?}/{mode:?} performed {allocations} heap allocation(s) in the transient adjoint loop"
            );
        }
    }
}
