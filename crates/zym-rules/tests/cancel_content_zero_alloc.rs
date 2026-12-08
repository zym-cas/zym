//! The numeric-content pass must not allocate on a coprime pair.
//!
//! `cancel` and `rat_normal` sit on the hot path of the rational engine, whose
//! flat coprime shapes (`(a*x^2 + b*x + c)/d`) run millions of times in a
//! metric derivation. The content scan therefore folds a `u64` binary GCD over
//! the top-level coefficients and aborts the moment it reaches one, before any
//! arena write, any `Vec` and any `MPoly` conversion. This test pins that by
//! counting every heap allocation of the process.
//!
//! The counter lives in its own integration-test binary so parallel tests
//! cannot pollute the measurement window, and the window itself is serialised
//! through a lock.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_core::{Arena, ExprId, FunKind, RegionKind};
use zym_rules::{cancel, cancel_numeric_content, rat_normal};

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

/// The tests share the process-wide counter, so their measurement windows must
/// not overlap: the harness runs them on separate threads.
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

const B: RegionKind = RegionKind::Base;

fn sym(a: &Arena, name: &str) -> ExprId {
    a.intern_sym(B, a.symbol(name))
}

fn fun(a: &Arena, kind: FunKind, x: ExprId) -> ExprId {
    a.intern_fun(B, kind, &[x])
}

/// Runs `f` `iters` times with the allocation counter armed and returns the
/// number of heap allocations observed per call.
fn allocations_per_call(iters: usize, mut f: impl FnMut()) -> usize {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // One unmeasured call primes this thread's thread-local scratch buffers and
    // any lazily built table, so the window below measures the steady state.
    f();
    ACTIVE.store(true, Ordering::SeqCst);
    ALLOCATIONS.store(0, Ordering::SeqCst);
    for _ in 0..iters {
        f();
    }
    ACTIVE.store(false, Ordering::SeqCst);
    ALLOCATIONS.load(Ordering::SeqCst) / iters
}

#[test]
fn coprime_content_pass_never_allocates() {
    let a = Arena::new(16);
    let x = sym(&a, "x");

    // `(a*x^2 + b*x + c)/d`: the flat coprime rational of the R2 benchmark.
    let num = a.add(
        B,
        &[
            a.mul(B, &[sym(&a, "a"), a.pow(B, x, a.int(B, 2))]),
            a.mul(B, &[sym(&a, "b"), x]),
            sym(&a, "c"),
        ],
    );
    let flat = a.mul(B, &[num, a.pow(B, sym(&a, "d"), a.int(B, -1))]);

    // `(e + f + g)^3 * (h + k) / (m * n)`: the medium coprime shape.
    let sum3 = a.add(B, &[sym(&a, "e"), sym(&a, "f"), sym(&a, "g")]);
    let medium_num = a.mul(
        B,
        &[
            a.pow(B, sum3, a.int(B, 3)),
            a.add(B, &[sym(&a, "h"), sym(&a, "k")]),
        ],
    );
    let medium = a.mul(
        B,
        &[
            medium_num,
            a.pow(B, a.mul(B, &[sym(&a, "m"), sym(&a, "n")]), a.int(B, -1)),
        ],
    );

    // `(p + q + r + s + t)^12 / (u * v * w)`: the large coprime power.
    let sum5 = a.add(
        B,
        &[
            sym(&a, "p"),
            sym(&a, "q"),
            sym(&a, "r"),
            sym(&a, "s"),
            sym(&a, "t"),
        ],
    );
    let large = a.mul(
        B,
        &[
            a.pow(B, sum5, a.int(B, 12)),
            a.pow(
                B,
                a.mul(B, &[sym(&a, "u"), sym(&a, "v"), sym(&a, "w")]),
                a.int(B, -1),
            ),
        ],
    );

    // A transcendental pair with unit content: the scan has to read the sine
    // coefficient and stop, without building anything.
    let trig = a.mul(
        B,
        &[
            a.add(
                B,
                &[
                    fun(&a, FunKind::Sin, x),
                    a.mul(B, &[a.int(B, 3), fun(&a, FunKind::Cos, x)]),
                ],
            ),
            a.pow(
                B,
                a.add(B, &[fun(&a, FunKind::Sin, x), a.int(B, 2)]),
                a.int(B, -1),
            ),
        ],
    );

    for (label, expr) in [
        ("flat", flat),
        ("medium", medium),
        ("large", large),
        ("trig", trig),
    ] {
        let run = || {
            std::hint::black_box(cancel_numeric_content(&a, expr));
        };
        run();
        let per_call = allocations_per_call(64, run);
        assert_eq!(
            per_call, 0,
            "{label} coprime pair: the content pass allocated {per_call} time(s) per call"
        );
        assert_eq!(
            cancel_numeric_content(&a, expr),
            expr,
            "{label} coprime pair: the content pass rewrote a unit-content pair"
        );
    }
}

/// The whole pipelines allocate for their own reasons (`MPoly` scratch vectors,
/// factor scans), so these are budgets rather than zeroes. They are pinned so
/// that a content pass which starts allocating — or which starts running before
/// the coprime early exit — shows up here.
#[test]
fn coprime_pipelines_stay_within_their_allocation_budget() {
    let a = Arena::new(16);
    let x = sym(&a, "x");

    let num = a.add(
        B,
        &[
            a.mul(B, &[sym(&a, "a"), a.pow(B, x, a.int(B, 2))]),
            a.mul(B, &[sym(&a, "b"), x]),
            sym(&a, "c"),
        ],
    );
    let flat = a.mul(B, &[num, a.pow(B, sym(&a, "d"), a.int(B, -1))]);

    let sum5 = a.add(
        B,
        &[
            sym(&a, "p"),
            sym(&a, "q"),
            sym(&a, "r"),
            sym(&a, "s"),
            sym(&a, "t"),
        ],
    );
    let large = a.mul(
        B,
        &[
            a.pow(B, sum5, a.int(B, 12)),
            a.pow(
                B,
                a.mul(B, &[sym(&a, "u"), sym(&a, "v"), sym(&a, "w")]),
                a.int(B, -1),
            ),
        ],
    );

    // Measured: cancel 1 / rat_normal 6 for the flat pair, cancel 20 /
    // rat_normal 9 for the large power.
    for (label, expr, budget) in [
        ("flat cancel", flat, 1usize),
        ("flat rat_normal", flat, 6),
        ("large cancel", large, 20),
        ("large rat_normal", large, 9),
    ] {
        let run = || {
            if label.ends_with("cancel") {
                std::hint::black_box(cancel(&a, expr));
            } else {
                std::hint::black_box(rat_normal(&a, expr));
            }
        };
        run();
        let per_call = allocations_per_call(64, run);
        assert!(
            per_call <= budget,
            "{label}: {per_call} allocations per call exceeds the pinned budget of {budget}"
        );
    }
}
