// P0 benchmark: arena interning throughput and the zero-allocation cache-hit
// red line.
//
// A global counting allocator verifies that 1M repeated `add`/`mul` cache hits
// perform exactly zero heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use criterion::{criterion_group, criterion_main, Criterion};
use zym_core::{Arena, RegionKind};

struct CountingAlloc;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static TRACKING: AtomicBool = AtomicBool::new(false);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if TRACKING.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn setup() -> (Arena, zym_core::ExprId, zym_core::ExprId) {
    let arena = Arena::new(16);
    let sx = arena.symbol("x");
    let sy = arena.symbol("y");
    let x = arena.intern_sym(RegionKind::Base, sx);
    let y = arena.intern_sym(RegionKind::Base, sy);
    // Warm up every thread-local scratch buffer and the interning path.
    let sum = arena.add(RegionKind::Base, &[x, y]);
    let prod = arena.mul(RegionKind::Base, &[sum, x]);
    // Intern the exact benchmark expressions before tracking starts.
    black_box(arena.add(RegionKind::Base, &[x, y]));
    black_box(arena.mul(RegionKind::Base, &[x, y]));
    black_box(arena.parallel(RegionKind::Base, &[x, y]));
    for _ in 0..1000 {
        black_box(arena.parallel(RegionKind::Base, &[x, y]));
        black_box(arena.add(RegionKind::Base, &[x, y]));
        black_box(arena.mul(RegionKind::Base, &[sum, x]));
        black_box(arena.add(RegionKind::Base, &[prod, y]));
    }
    (arena, x, y)
}

fn bench_cache_hits(c: &mut Criterion) {
    let (arena, x, y) = setup();
    let mut group = c.benchmark_group("arena_intern");

    group.bench_function("add_cache_hit_1m_zero_alloc", |b| {
        b.iter(|| {
            ALLOCATIONS.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);
            for _ in 0..1_000_000 {
                black_box(arena.add(RegionKind::Base, &[x, y]));
            }
            TRACKING.store(false, Ordering::SeqCst);
            let n = ALLOCATIONS.load(Ordering::SeqCst);
            assert_eq!(n, 0, "cache-hit add allocated {n} times");
            n
        })
    });

    group.bench_function("mul_cache_hit_1m_zero_alloc", |b| {
        b.iter(|| {
            ALLOCATIONS.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);
            for _ in 0..1_000_000 {
                black_box(arena.mul(RegionKind::Base, &[x, y]));
            }
            TRACKING.store(false, Ordering::SeqCst);
            let n = ALLOCATIONS.load(Ordering::SeqCst);
            assert_eq!(n, 0, "cache-hit mul allocated {n} times");
            n
        })
    });

    group.bench_function("parallel_cache_hit_1m_zero_alloc", |b| {
        b.iter(|| {
            ALLOCATIONS.store(0, Ordering::SeqCst);
            TRACKING.store(true, Ordering::SeqCst);
            for _ in 0..1_000_000 {
                black_box(arena.parallel(RegionKind::Base, &[x, y]));
            }
            TRACKING.store(false, Ordering::SeqCst);
            let n = ALLOCATIONS.load(Ordering::SeqCst);
            assert_eq!(n, 0, "cache-hit parallel allocated {n} times");
            n
        })
    });

    // Reference throughput for a cache-hit path with coefficient folding.
    let two = arena.int(RegionKind::Base, 2);
    let two_x = arena.mul(RegionKind::Base, &[two, x]);
    group.bench_function("add_like_terms_1m", |b| {
        b.iter(|| {
            for _ in 0..1_000_000 {
                black_box(arena.add(RegionKind::Base, &[two_x, two_x]));
            }
        })
    });

    group.finish();
}

criterion_group!(benches, bench_cache_hits);
criterion_main!(benches);
