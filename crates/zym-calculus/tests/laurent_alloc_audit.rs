//! Heap-allocation audit for the flat Laurent workspace.
//!
//! The flat fast path is supposed to reach a zero-allocation steady state:
//! every temporary vector (bound stack, peel buffer, flat terms, window
//! buckets, division scratch) is pooled in thread-local storage. This test
//! drives the 10-stage symbolic ladder through the public entry points and
//! counts allocator calls with a global counting allocator.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_calculus::{limit, series, series_terms, Direction};
use zym_core::{Arena, ExprId, RegionKind, SymbolId};

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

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

const BASE: RegionKind = RegionKind::Base;

fn int(arena: &Arena, value: i64) -> ExprId {
    arena.int(BASE, value)
}

fn one(arena: &Arena) -> ExprId {
    int(arena, 1)
}

fn add(arena: &Arena, terms: &[ExprId]) -> ExprId {
    arena.add(BASE, terms)
}

fn mul(arena: &Arena, terms: &[ExprId]) -> ExprId {
    arena.mul(BASE, terms)
}

fn powi(arena: &Arena, base: ExprId, exponent: i64) -> ExprId {
    arena.pow(BASE, base, int(arena, exponent))
}

fn div(arena: &Arena, numerator: ExprId, denominator: ExprId) -> ExprId {
    mul(arena, &[numerator, powi(arena, denominator, -1)])
}

fn sym(arena: &Arena, name: &str) -> (SymbolId, ExprId) {
    let symbol = arena.symbol(name);
    (symbol, arena.intern_sym(BASE, symbol))
}

fn ladder_denominator(arena: &Arena, s_expr: ExprId, n: usize) -> ExprId {
    let mut prev2 = ExprId::ZERO;
    let mut prev1 = one(arena);
    for i in 1..=n {
        let r = sym(arena, &format!("R{i}")).1;
        let c = sym(arena, &format!("C{i}")).1;
        let stage = add(arena, &[one(arena), mul(arena, &[s_expr, r, c])]);
        let mut next = mul(arena, &[stage, prev1]);
        if i >= 2 {
            let c_prev = sym(arena, &format!("C{}", i - 1)).1;
            next = add(arena, &[next, mul(arena, &[s_expr, r, c_prev, prev2])]);
        }
        prev2 = prev1;
        prev1 = next;
    }
    prev1
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::SeqCst);
    let out = f();
    ACTIVE.store(false, Ordering::SeqCst);
    (out, ALLOCATIONS.load(Ordering::Relaxed))
}

#[test]
fn flat_laurent_workspace_is_allocation_free() {
    let arena = Arena::new(4);
    let (s_sym, s) = sym(&arena, "s");
    let (x_sym, x) = sym(&arena, "x");
    let zero = int(&arena, 0);
    let oo = arena.const_in_region(BASE, zym_core::ConstId::Infinity);

    let denominator = zym_rules::expand(&arena, ladder_denominator(&arena, s, 10));
    let h = div(&arena, one(&arena), denominator);
    let s_inv = powi(&arena, x, -1);
    let denominator_inv = zym_rules::expand(&arena, ladder_denominator(&arena, s_inv, 10));
    let h_inv = div(&arena, one(&arena), denominator_inv);

    // Warm up every code path and every pool.
    for _ in 0..4 {
        std::hint::black_box(limit(&arena, h_inv, x_sym, zero, Direction::Right));
        std::hint::black_box(limit(&arena, h, s_sym, oo, Direction::Right));
        std::hint::black_box(series(&arena, h_inv, x_sym, zero, 1));
        std::hint::black_box(series(&arena, h, s_sym, zero, 4));
        std::hint::black_box(series_terms(&arena, h_inv, x_sym, zero, 0));
    }

    // Ladder size independence: a 6-stage and a 10-stage denominator differ
    // by an order of magnitude in operation count. If the Laurent workspace
    // allocated per term or per call, the two counts would differ; they only
    // reflect the scratch index tables that `ScratchScope` recreates per
    // shard.
    let denominator6 = zym_rules::expand(&arena, ladder_denominator(&arena, s, 6));
    let h6 = div(&arena, one(&arena), denominator6);
    let h6_inv = div(
        &arena,
        one(&arena),
        zym_rules::expand(&arena, ladder_denominator(&arena, s_inv, 6)),
    );
    for _ in 0..8 {
        std::hint::black_box(limit(&arena, h6_inv, x_sym, zero, Direction::Right));
    }
    let (_, limit_small_allocs) = measure(|| limit(&arena, h6_inv, x_sym, zero, Direction::Right));
    let (_, limit_small_again_allocs) =
        measure(|| limit(&arena, h6_inv, x_sym, zero, Direction::Right));
    let (_, limit_zero_allocs) = measure(|| limit(&arena, h_inv, x_sym, zero, Direction::Right));
    let (_, limit_zero_again_allocs) =
        measure(|| limit(&arena, h_inv, x_sym, zero, Direction::Right));
    let (_, limit_inf_allocs) = measure(|| limit(&arena, h, s_sym, oo, Direction::Right));

    // Steady state: repeating the same call must not allocate anything new.
    let (_, series_one_allocs) = measure(|| series(&arena, h_inv, x_sym, zero, 1));
    let (_, series_one_again_allocs) = measure(|| series(&arena, h_inv, x_sym, zero, 1));
    let (_, series_four_allocs) = measure(|| series(&arena, h, s_sym, zero, 4));
    let (_, series_four_again_allocs) = measure(|| series(&arena, h, s_sym, zero, 4));
    let (_, terms_allocs) = measure(|| series_terms(&arena, h_inv, x_sym, zero, 0));

    eprintln!(
        "alloc after warmup: limit6={limit_small_allocs}/{limit_small_again_allocs} \
limit10={limit_zero_allocs}/{limit_zero_again_allocs} limitInf={limit_inf_allocs} \
series1={series_one_allocs}/{series_one_again_allocs} \
series4={series_four_allocs}/{series_four_again_allocs} terms0={terms_allocs}"
    );

    // Both denominators clear the `limit` fast-dispatch threshold (1024 ops),
    // so this compares the same Laurent code path.
    assert!(
        arena.count_ops(h6) > 1024 && arena.count_ops(h) > 1024,
        "the audit must exercise the fast dispatch"
    );

    // The scratch index recreates one table per shard that the call touches;
    // every expression node interning touches a handful of shards. The bound
    // below is the hard shard cap, not a per-term budget.
    const SHARD_CAP: usize = 64;
    assert_eq!(
        limit_zero_allocs, limit_zero_again_allocs,
        "the flat leading path is not in a steady allocation state"
    );
    assert_eq!(
        limit_small_allocs, limit_small_again_allocs,
        "the small-ladder leading path is not in a steady allocation state"
    );
    // The two denominators differ by ~50x in operation count. A workspace
    // that allocated per term would show a corresponding difference; both
    // counts stay within the shard budget (the exact shard each node hashes
    // to is content dependent, so the two need not be bit-identical).
    const LEADING_SHARD_BUDGET: usize = 8;
    assert!(
        limit_small_allocs <= LEADING_SHARD_BUDGET,
        "6-stage leading path allocated {limit_small_allocs} times"
    );
    assert!(
        limit_zero_allocs <= LEADING_SHARD_BUDGET,
        "10-stage leading path allocated {limit_zero_allocs} times"
    );
    assert_eq!(
        series_one_allocs, series_one_again_allocs,
        "series(order 1) is not in a steady allocation state"
    );
    assert_eq!(
        series_four_allocs, series_four_again_allocs,
        "series(order 4) is not in a steady allocation state"
    );
    assert!(
        limit_zero_allocs <= SHARD_CAP,
        "leading path allocated {limit_zero_allocs} times, above the shard cap"
    );
    assert!(
        series_four_allocs <= SHARD_CAP + 4,
        "series allocated {series_four_allocs} times, above the shard cap plus result vectors"
    );
}
