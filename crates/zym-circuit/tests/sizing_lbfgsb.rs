use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use zym_circuit::approx::lbfgsb::{
    minimize_box, minimize_with_workspace_into, LbfgsbConfig, LbfgsbWorkspace, VarScale,
};

static SERIAL_TEST: Mutex<()> = Mutex::new(());
struct CountingAlloc;

static TRACKING: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn rosenbrock(x: &[f64], g: &mut [f64]) -> Result<(f64, bool), &'static str> {
    g.fill(0.0);
    let mut f = 0.0;
    for i in 0..x.len() - 1 {
        let a = 1.0 - x[i];
        let b = x[i + 1] - x[i] * x[i];
        f += a * a + 100.0 * b * b;
        g[i] += -2.0 * a - 400.0 * x[i] * b;
        g[i + 1] += 200.0 * b;
    }
    Ok((f, f < 1e-12))
}

#[test]
fn lbfgsb_solves_unconstrained_and_bound_active_rosenbrock() {
    let _g = SERIAL_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = LbfgsbConfig {
        max_iters: 120,
        gtol: 1e-7,
        ftol: 1e-12,
        ..Default::default()
    };

    // 1. Interior optimum at (1, 1) for 2D and 6D Rosenbrock
    let x0_2d = [-1.2, 1.0];
    let lb_2d = [-3.0, -3.0];
    let ub_2d = [3.0, 3.0];
    let s_2d = [VarScale::Linear; 2];
    let out = minimize_box(&x0_2d, &lb_2d, &ub_2d, &s_2d, &cfg, rosenbrock).expect("2d");
    assert!(out.converged, "2D did not converge: {out:?}");
    assert!(out.f < 1e-10, "f={}", out.f);
    assert!((out.x[0] - 1.0).abs() < 1e-5);
    assert!((out.x[1] - 1.0).abs() < 1e-5);

    let x0_6d = [-0.5, 1.5, -0.5, 1.5, -0.5, 1.5];
    let lb_6d = [-2.0; 6];
    let ub_6d = [2.0; 6];
    let s_6d = [VarScale::Linear; 6];
    let out6 = minimize_box(&x0_6d, &lb_6d, &ub_6d, &s_6d, &cfg, rosenbrock).expect("6d");
    assert!(out6.converged, "6D did not converge: {out6:?}");
    assert!(out6.f < 1e-9, "f6={}", out6.f);

    // 2. Active-bound optimum: x0 in [1.5, 3.0] => x0* = 1.5, x1* ~ 2.25
    let x0_act = [2.5, 0.0];
    let lb_act = [1.5, -1.0];
    let ub_act = [3.0, 3.0];
    let out_act = minimize_box(&x0_act, &lb_act, &ub_act, &s_2d, &cfg, rosenbrock).expect("act");
    assert!(
        out_act.converged,
        "active bound did not converge: {out_act:?}"
    );
    assert!((out_act.x[0] - 1.5).abs() < 1e-5, "x0={}", out_act.x[0]);
    assert!(
        (out_act.x[1] - 2.25).abs() < 1e-3,
        "x1={} (expected ~2.25)",
        out_act.x[1]
    );
}

#[test]
fn lbfgsb_multi_decade_log_and_logit_scaling() {
    let _g = SERIAL_TEST.lock().unwrap_or_else(|e| e.into_inner());
    // Targets: x0 = 2.5e-10 (Log in [1e-12, 1e-8]), x1 = 4.2e4 (Log in [1e3, 1e6]),
    // x2 = 0.73 (Logit in (0.05, 0.95)), x3 = -1.2 (Linear in [-5, 5]).
    let target = [2.5e-10, 4.2e4, 0.73, -1.2];
    let x0 = [1.0e-11, 5.0e5, 0.2, 3.0];
    let lb = [1e-12, 1e3, 0.05, -5.0];
    let ub = [1e-8, 1e6, 0.95, 5.0];
    let scales = [
        VarScale::Log,
        VarScale::Log,
        VarScale::Logit,
        VarScale::Linear,
    ];
    let mut cfg = LbfgsbConfig::default();
    cfg.max_iters = 50;
    cfg.gtol = 1e-8;

    let obj = |x: &[f64], g: &mut [f64]| -> Result<(f64, bool), &'static str> {
        // Relative quadratic loss spanning 15 orders of magnitude in physical units
        let mut f = 0.0;
        let mut all_ok = true;
        for i in 0..4 {
            let r = (x[i] - target[i]) / target[i].abs();
            f += 0.5 * r * r;
            g[i] = r / target[i].abs();
            if r.abs() > 1e-6 {
                all_ok = false;
            }
        }
        Ok((f, all_ok))
    };

    // Gradient FD check at initial point
    let mut g_ana = [0.0; 4];
    let (_, _) = obj(&x0, &mut g_ana).unwrap();
    for i in 0..4 {
        let eps = x0[i].abs().max(1.0) * 1e-7;
        let mut xp = x0;
        let mut xm = x0;
        xp[i] += eps;
        xm[i] -= eps;
        let mut gd = [0.0; 4];
        let fp = obj(&xp, &mut gd).unwrap().0;
        let fm = obj(&xm, &mut gd).unwrap().0;
        let fd = (fp - fm) / (2.0 * eps);
        let rel = (g_ana[i] - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-5,
            "grad mismatch dim {i}: ana={} fd={fd}",
            g_ana[i]
        );
    }

    let out = minimize_box(&x0, &lb, &ub, &scales, &cfg, obj).expect("multi-decade");
    assert!(out.converged, "failed: {out:?}");
    assert!(out.iters < 35, "too many iters: {}", out.iters);
    for i in 0..4 {
        let rel = (out.x[i] - target[i]).abs() / target[i].abs();
        assert!(rel < 1e-5, "dim {i}: got {}, want {}", out.x[i], target[i]);
    }
}

#[test]
fn lbfgsb_workspace_zero_allocations_on_reuse() {
    let _g = SERIAL_TEST.lock().unwrap_or_else(|e| e.into_inner());
    let x0 = [1.0e-11, 5.0e5, 0.2, 3.0];
    let lb = [1e-12, 1e3, 0.05, -5.0];
    let ub = [1e-8, 1e6, 0.95, 5.0];
    let scales = [
        VarScale::Log,
        VarScale::Log,
        VarScale::Logit,
        VarScale::Linear,
    ];
    let cfg = LbfgsbConfig::default();
    let mut ws = LbfgsbWorkspace::new(4, cfg.memory_m);
    let mut x_out = [0.0; 4];

    let obj = |x: &[f64], g: &mut [f64]| -> Result<(f64, bool), &'static str> {
        let target = [2.5e-10, 4.2e4, 0.73, -1.2];
        let mut f = 0.0;
        let mut ok = true;
        for i in 0..4 {
            let r = (x[i] - target[i]) / target[i].abs();
            f += 0.5 * r * r;
            g[i] = r / target[i].abs();
            if r.abs() > 1e-5 {
                ok = false;
            }
        }
        Ok((f, ok))
    };

    // Warm run
    let _ = minimize_with_workspace_into(&mut ws, &x0, &lb, &ub, &scales, &cfg, obj, &mut x_out)
        .expect("warm");

    // Measured run must perform ZERO heap allocations
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    TRACKING.store(true, Ordering::SeqCst);
    let (_, _, iters, evals, converged, _) =
        minimize_with_workspace_into(&mut ws, &x0, &lb, &ub, &scales, &cfg, obj, &mut x_out)
            .expect("zero alloc");
    TRACKING.store(false, Ordering::SeqCst);
    let allocs = ALLOC_COUNT.load(Ordering::SeqCst);

    assert!(converged);
    assert!(iters > 0 && evals > 1);
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations inside L-BFGS-B loop, got {allocs}"
    );
}
