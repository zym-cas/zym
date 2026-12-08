//! Harmonic Balance hot loops perform zero heap allocations.
//!
//! This lives in its own integration-test binary so the global allocation
//! counter is not polluted by other tests running concurrently.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_circuit::{HarmonicBalancePlan, HbConfig, HbLinearSolver, NonlinearNetlist, SimdMode, GND};
use zym_core::{ExprId, RegionKind};

const F0: f64 = 1.0e6;
const VT: f64 = 0.025_852;

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

/// The tests share the process-wide counter, so their measurement windows
/// must not overlap: the harness runs them on separate threads.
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

/// Diode detector AC-coupled to a biased common-source NMOS stage, with every
/// device parameter promoted to a corner parameter and a symbolic-amplitude
/// sine (the `Waveform::Expr` source programme and its partials).
fn chain() -> (NonlinearNetlist, [f64; 10]) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let a = net.node("a");
    let b = net.node("b");
    let out = net.node("out");
    let vref = net.node("vref");
    let vdd = net.node("vdd");
    net.add_vsrc(vref, GND, 1.2);
    net.add_vsrc(vdd, GND, 5.0);
    let sym = |net: &mut NonlinearNetlist, name: &str| -> ExprId {
        let sym = net.param(name);
        net.arena().intern_sym(RegionKind::Base, sym)
    };
    let vrf = sym(&mut net, "vrf");
    net.add_vsrc_sine_expr(vin, GND, ExprId::ZERO, vrf, F0);
    let r = net.param("r");
    net.add_resistor(vin, a, r);
    let is = sym(&mut net, "is");
    let nvt = sym(&mut net, "nvt");
    let tt = sym(&mut net, "tt");
    net.add_diode_with_cap(a, GND, is, nvt, 2.0e-12, 0.7, 0.35, 0.5, tt)
        .expect("diode");
    let c = net.param("c");
    net.add_capacitor(a, b, c);
    net.add_resistor(b, vref, 1.0e6);
    let beta_n = sym(&mut net, "beta_n");
    let vth_n = sym(&mut net, "vth_n");
    net.add_mosfet_smooth(out, b, GND, beta_n, vth_n, 0.02, 0.05)
        .expect("nmos");
    let rl = net.param("rl");
    net.add_resistor(out, vdd, rl);
    let cl = net.param("cl");
    net.add_capacitor(out, GND, cl);
    (
        net,
        [
            0.3,      // vrf
            1.0e3,    // r
            1.0e-14,  // is
            2.0 * VT, // nvt
            0.5e-9,   // tt
            470e-12,  // c
            4.0e-3,   // beta_n
            0.7,      // vth_n
            2.0e3,    // rl
            1.0e-12,  // cl
        ],
    )
}

/// Hard clipper whose large drives need the cold RF-drive stepping rescue.
fn clipper() -> (NonlinearNetlist, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let sym = net.param("vrf");
    let vrf = net.arena().intern_sym(RegionKind::Base, sym);
    net.add_vsrc_sine_expr(vin, GND, ExprId::ZERO, vrf, F0);
    net.add_resistor(vin, out, 50.0);
    net.add_diode_with_cap(out, GND, 1.0e-12, VT, 1.0e-12, 0.7, 0.35, 0.5, 0.5e-9)
        .expect("diode");
    net.add_capacitor(out, GND, 1.0e-9);
    (net, vec![12.0, 3.0, 2.0, 8.0, 20.0, 5.0, 14.0, 17.0])
}

fn combos() -> Vec<(SimdMode, HbLinearSolver)> {
    let mut out = Vec::new();
    for mode in [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ] {
        if !mode.is_available() {
            continue;
        }
        for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
            out.push((mode, solver));
        }
    }
    out
}

fn plan(net: &NonlinearNetlist, mode: SimdMode, solver: HbLinearSolver) -> HarmonicBalancePlan {
    let config = HbConfig::new(F0, 7)
        .with_linear_solver(solver)
        .with_simd(mode);
    HarmonicBalancePlan::compile(net, &config).expect("plan")
}

/// Blocks per warm-up dispatch. The worker pool holds at most 64 threads and
/// every worker allocates its `HbWorker` scratch on its first block, so a
/// dispatch this wide leaves every one of them warm; the measured windows
/// below then assert that no *steady-state* call allocates.
const WARM_BLOCKS: usize = 64;

/// Corners for `blocks` lockstep blocks, amplitude-ramped from `base[0]`.
fn ramp_corners(base: &[f64], cases: usize) -> Vec<f64> {
    (0..cases)
        .flat_map(|i| {
            let mut corner = base.to_vec();
            corner[0] = 0.2 + 0.05 * i as f64;
            corner
        })
        .collect()
}

/// Runs `f` with the allocation counter armed.
fn measured<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::SeqCst);
    let value = f();
    ACTIVE.store(false, Ordering::SeqCst);
    (value, ALLOCATIONS.load(Ordering::Relaxed))
}

#[test]
fn forward_hot_loop_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, base) = chain();
    for (mode, solver) in combos() {
        let plan = plan(&net, mode, solver);
        let w = plan.lanes();
        let row = plan.solution_len();
        // Warm every pool worker with one wide dispatch (see `WARM_BLOCKS`).
        {
            let warm = ramp_corners(&base, WARM_BLOCKS * w);
            let mut out = vec![0.0f64; warm.len() / plan.param_count() * row];
            let cases = warm.len() / plan.param_count();
            plan.solve_batch_into(&warm, cases, &mut out)
                .expect("warm-up");
        }
        // Two lockstep blocks of `w` corners.
        let cases = 2 * w;
        let corners: Vec<f64> = (0..cases)
            .flat_map(|i| {
                let mut corner = base.to_vec();
                corner[0] = 0.2 + 0.05 * i as f64;
                corner
            })
            .collect();
        let mut out = vec![0.0f64; cases * row];
        let (mut iterations, mut residuals, mut converged) = (
            vec![0usize; cases],
            vec![f64::INFINITY; cases],
            vec![false; cases],
        );
        let solve = |out: &mut [f64],
                     iterations: &mut [usize],
                     residuals: &mut [f64],
                     converged: &mut [bool]| {
            plan.solve_batch_into_with_status(
                &corners, cases, out, iterations, residuals, converged,
            )
            .expect("solve")
        };
        let mut run = || solve(&mut out, &mut iterations, &mut residuals, &mut converged);
        // Warm every thread-local scratch block (one per pool thread) and the
        // native / interpreted evaluators before taking the measurement.
        for _ in 0..3 {
            assert_eq!(run(), 0);
        }
        drop(run);
        assert!(converged.iter().all(|&ok| ok), "{mode:?} {solver:?}");
        let (fallbacks, allocations) =
            measured(|| solve(&mut out, &mut iterations, &mut residuals, &mut converged));
        assert_eq!(fallbacks, 0);
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in the forward solve"
        );
        // The status-free entry point keeps its status in thread-local buffers.
        for _ in 0..3 {
            plan.solve_batch_into(&corners, cases, &mut out)
                .expect("solve");
        }
        let (result, allocations) = measured(|| {
            plan.solve_batch_into(&corners, cases, &mut out)
                .expect("solve")
        });
        assert_eq!(result.converged, cases);
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in solve_batch_into"
        );
    }
}

#[test]
fn cold_rescue_path_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, amps) = clipper();
    for (mode, solver) in combos() {
        // Starve the lockstep Newton so the batched continuation rescue (or,
        // on the scalar backend, the scalar ladder) has to run: the damped
        // Newton would otherwise converge these drives on its own.
        let lanes = plan(&net, mode, solver).lanes();
        let mut config = HbConfig::new(F0, 7)
            .with_linear_solver(solver)
            .with_simd(mode);
        config.max_iters = if lanes > 1 { 3 } else { 8 };
        let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
        // Warm every pool worker first: a one-block rescue dispatch only ever
        // reaches one of them.
        {
            let w = plan.lanes();
            let warm = ramp_corners(&[0.5], WARM_BLOCKS * w);
            let cases = WARM_BLOCKS * w;
            let mut out = vec![0.0f64; cases * plan.solution_len()];
            plan.solve_batch_into(&warm, cases, &mut out)
                .expect("warm-up");
        }
        // The first drives fill the lockstep block; `12 V`, `3 V` and `2 V`
        // overflow the 50-iteration budget from the DC start.
        let cases = amps.len().min(plan.lanes());
        let drives = &amps[..cases];
        let row = plan.solution_len();
        let mut out = vec![0.0f64; cases * row];
        let (mut iterations, mut residuals, mut converged) = (
            vec![0usize; cases],
            vec![f64::INFINITY; cases],
            vec![false; cases],
        );
        let solve = |out: &mut [f64],
                     iterations: &mut [usize],
                     residuals: &mut [f64],
                     converged: &mut [bool]| {
            plan.solve_batch_into_with_status(&drives, cases, out, iterations, residuals, converged)
                .expect("solve")
        };
        for _ in 0..3 {
            solve(&mut out, &mut iterations, &mut residuals, &mut converged);
        }
        assert!(converged.iter().all(|&ok| ok), "{mode:?} {solver:?}");
        assert!(
            iterations.iter().all(|&it| it > config.max_iters),
            "{mode:?} {solver:?}: a corner converged without the rescue: {iterations:?}"
        );
        let (_, allocations) =
            measured(|| solve(&mut out, &mut iterations, &mut residuals, &mut converged));
        assert!(converged.iter().all(|&ok| ok), "{mode:?} {solver:?}");
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in the rescue"
        );
    }
}

/// The ordered power sweep — including its warm start seeds — allocates
/// nothing once the thread-local scratch is warm.
#[test]
fn sweep_hot_loop_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, _amps) = clipper();
    for (mode, solver) in combos() {
        let plan = plan(&net, mode, solver);
        let w = plan.lanes();
        let base = vec![0.5f64];
        // The measured sweep has the same shape as the warm-up: 128 lockstep
        // blocks, i.e. sixteen chunks of eight blocks, so the dispatch needs
        // (and therefore warms) every pool worker. The same workers claim the
        // chunks on the next dispatch, so the measurement window sees only
        // warm thread-local scratch.
        let cases = 128 * w;
        let sweep: Vec<f64> = (0..cases)
            .map(|i| 0.5 + 7.5 * i as f64 / (cases - 1) as f64)
            .collect();
        let mut out = vec![0.0f64; cases * plan.solution_len()];
        // Warm every pool worker: the sweep runs in at most `threads` chunks of
        // at least eight blocks, so 128 blocks reach all sixteen of them. One
        // dispatch can leave the odd worker idle (the dispatcher also claims a
        // chunk), so repeat it; the measured call below only needs eight of
        // them, which makes the coverage robust.
        {
            let mut warm_out = vec![0.0f64; cases * plan.solution_len()];
            let warm_sweep: Vec<f64> = (0..cases).map(|i| 0.4 + 0.01 * (i % 400) as f64).collect();
            for _ in 0..4 {
                let _ = plan.solve_sweep_into(0, &warm_sweep, &base, &mut warm_out);
            }
        }
        for _ in 0..3 {
            let result = plan
                .solve_sweep_into(0, &sweep, &base, &mut out)
                .expect("sweep");
            assert_eq!(result.converged, cases, "{mode:?} {solver:?}: {result:?}");
        }
        let (result, allocations) = measured(|| {
            plan.solve_sweep_into(0, &sweep, &base, &mut out)
                .expect("sweep")
        });
        assert_eq!(result.converged, cases);
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in the sweep"
        );
    }
}

#[test]
fn adjoint_hot_loops_allocate_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, base) = chain();
    for (mode, solver) in combos() {
        eprintln!("adjoint combo {mode:?} {solver:?}");
        let plan = plan(&net, mode, solver);
        let w = plan.lanes();
        let cases = w;
        let (n_params, k) = (plan.param_count(), plan.spectrum_len());
        let probes: Vec<usize> = (0..plan.unknowns()).collect();
        let n_probek = probes.len() * k;
        let corners: Vec<f64> = (0..cases)
            .flat_map(|i| {
                let mut corner = base.to_vec();
                corner[0] = 0.2 + 0.05 * i as f64;
                corner
            })
            .collect();
        let d_loss: Vec<f64> = (0..cases * n_probek)
            .map(|i| ((i * 7 + 3) % 11) as f64 / 3.0 - 1.5)
            .collect();
        let mut probes_out = vec![0.0; cases * n_probek];
        let mut grads = vec![0.0; cases * n_params];
        let mut sens = vec![0.0; cases * n_probek * n_params];

        // Warm every pool worker with one wide dispatch.
        {
            let warm = ramp_corners(&base, WARM_BLOCKS * w);
            let warm_cases = warm.len() / n_params;
            let mut warm_probes = vec![0.0; warm_cases * n_probek];
            let mut warm_grads = vec![0.0; warm_cases * n_params];
            let warm_loss: Vec<f64> = (0..warm_cases * n_probek)
                .map(|i| ((i * 5 + 1) % 13) as f64 / 2.0 - 1.0)
                .collect();
            plan.solve_batch_vjp_into(
                &warm,
                &probes,
                &warm_loss,
                &mut warm_probes,
                &mut warm_grads,
            )
            .expect("warm-up vjp");
        }

        eprintln!("  warm done, cases={cases}");
        let run_vjp = |probes_out: &mut [f64], grads: &mut [f64]| {
            plan.solve_batch_vjp_into(&corners, &probes, &d_loss, probes_out, grads)
                .expect("vjp")
        };
        let run_sens = |probes_out: &mut [f64], sens: &mut [f64]| {
            plan.solve_batch_sensitivities_into(&corners, &probes, probes_out, sens)
                .expect("sensitivities")
        };
        for _ in 0..3 {
            assert_eq!(run_vjp(&mut probes_out, &mut grads).converged, cases);
            assert_eq!(run_sens(&mut probes_out, &mut sens).converged, cases);
        }
        let (result, allocations) = measured(|| run_vjp(&mut probes_out, &mut grads));
        assert_eq!(result.converged, cases);
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in the VJP"
        );
        let (result, allocations) = measured(|| run_sens(&mut probes_out, &mut sens));
        assert_eq!(result.converged, cases);
        assert_eq!(
            allocations, 0,
            "{mode:?} {solver:?}: {allocations} heap allocation(s) in the sensitivities"
        );
    }
}
