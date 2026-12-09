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

/// Parametric junction-capacitance ladder: every stage carries a diode with
/// the full depletion + diffusion charge model, so the forward Newton loop and
/// both adjoint entry points replay the charge companion kernels.
fn charge_ladder(stages: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    let p_cjo = net.param("cjo");
    let p_vj = net.param("vj");
    let p_m = net.param("m");
    let p_tt = net.param("tt");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0);
    let mut prev = src;
    let mut last = src;
    for _ in 0..stages {
        let node = net.add_node();
        net.add_resistor(prev, node, 25.0);
        net.add_diode_with_cap(node, GND, p_is, p_nvt, p_cjo, p_vj, p_m, 0.5, p_tt)
            .expect("diode with cap");
        prev = node;
        last = node;
    }
    (net, last.0 as usize - 1)
}

#[test]
fn charge_transient_hot_loops_allocate_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, probe) = charge_ladder(12);
    let n_steps = 50usize;
    let stride = n_steps + 1;
    let base = [1e-13f64, 0.025_852, 4e-12, 0.7, 0.333, 5e-9];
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
        assert_eq!(plan.param_count(), base.len());
        for &(mode, cases) in &[
            (SimdMode::Off, 1usize),
            (SimdMode::Avx2, 4usize),
            (SimdMode::Avx512, 8usize),
            (SimdMode::Auto, 8usize),
        ] {
            if !mode.is_available() {
                continue;
            }
            let mut corners = Vec::with_capacity(cases * base.len());
            for i in 0..cases {
                let s = 1.0 + 0.05 * i as f64;
                corners.extend_from_slice(&[
                    base[0] * s,
                    base[1],
                    base[2] * s,
                    base[3],
                    base[4],
                    base[5] * s,
                ]);
            }
            let mut out = vec![0.0f64; cases * stride];
            let mut probes = vec![0.0f64; cases * stride];
            let mut grads = vec![0.0f64; cases * base.len()];
            let mut dloss = vec![0.0f64; cases * stride];
            for i in 0..cases {
                for n in 0..stride {
                    dloss[i * stride + n] = 0.01 * (1 + (i + n) % 5) as f64;
                }
            }
            let target = vec![0.0f64; cases * stride];
            let mut loss = vec![0.0f64; cases];
            let run = |out: &mut [f64], probes: &mut [f64], grads: &mut [f64], loss: &mut [f64]| {
                let stats = plan
                    .solve_fixed_step_into(
                        &corners,
                        cases,
                        None,
                        1e-9,
                        n_steps,
                        &[probe],
                        out,
                        mode,
                    )
                    .expect("forward");
                plan.solve_fixed_step_vjp_into(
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
                    loss,
                    probes,
                    grads,
                    &cfg,
                    mode,
                )
                .expect("mse vjp");
                stats
            };
            for _ in 0..3 {
                run(&mut out, &mut probes, &mut grads, &mut loss);
            }
            ALLOCATIONS.store(0, Ordering::Relaxed);
            ACTIVE.store(true, Ordering::SeqCst);
            let stats = run(&mut out, &mut probes, &mut grads, &mut loss);
            ACTIVE.store(false, Ordering::SeqCst);
            let allocations = ALLOCATIONS.load(Ordering::Relaxed);
            assert_eq!(stats.failed, 0, "{method:?}/{mode:?}: {stats:?}");
            assert_eq!(
                stats.fallback_steps, 0,
                "{method:?}/{mode:?} used a cold rescue: {stats:?}"
            );
            assert_eq!(
                allocations, 0,
                "{method:?}/{mode:?} performed {allocations} heap allocation(s) with nonlinear charges"
            );
        }
    }
}

#[test]
fn transformer_mutual_bdf2_vjp_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let p = net.node("p");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    net.add_vsrc_sine(vin, GND, 0.0, 1.0, 1e5, 0.0, 0.0, 0.0);
    net.add_resistor(vin, p, 50.0);
    let a = net.add_inductor(p, GND, zym_circuit::ElemValue::Sym(l1));
    let b = net.add_inductor(s, GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, b, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, GND, 1e3);
    net.add_diode(s, GND, 1e-14, 0.025_864_8).unwrap();
    let cfg = TransientConfig {
        method: zym_circuit::TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        ..TransientConfig::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).unwrap();
    let base = [0.95, 1e-3, 4e-3];
    let n_steps = 20;
    let probe = [s.0 as usize - 1];
    let dloss = vec![1.0; n_steps + 1];
    let mut probes = vec![0.0; n_steps + 1];
    let mut grads = vec![0.0; 3];
    let run = |probes: &mut [f64], grads: &mut [f64]| {
        plan.solve_fixed_step_vjp_into(
            &base,
            2e-6,
            n_steps,
            &probe,
            &dloss,
            probes,
            grads,
            &cfg,
            SimdMode::Off,
        )
        .unwrap();
    };
    for _ in 0..3 {
        run(&mut probes, &mut grads);
    }
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::SeqCst);
    run(&mut probes, &mut grads);
    ACTIVE.store(false, Ordering::SeqCst);
    let allocations = ALLOCATIONS.load(Ordering::Relaxed);
    assert_eq!(allocations, 0, "mutual BDF2 VJP allocated {allocations}");
}
