//! Batch S1 performance probe: large symbolic rational series and limits.
//!
//! The 10-stage RC ladder is built from its exact continuant recurrence:
//!
//! `D[-1] = 0`, `D[0] = 1`,
//! `D[n] = (1 + s R_n C_n) D[n-1] + s R_n C[n-1] D[n-2]`
//!
//! with `H(s) = 1 / D[10](s)`.  Expanding the recurrence produces the flat
//! symbolic denominator with thousands of terms, the shape the circuit solver
//! hands to `series`.

use std::time::Instant;

use zym_calculus::{limit, series, series_terms, Direction};
use zym_core::{Arena, ConstId, ExprId, RegionKind};

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(RegionKind::Base, v)
}

fn one(arena: &Arena) -> ExprId {
    int(arena, 1)
}

fn mul(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.mul(RegionKind::Base, xs)
}

fn add(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.add(RegionKind::Base, xs)
}

fn pow(arena: &Arena, base: ExprId, exp: i64) -> ExprId {
    arena.pow(RegionKind::Base, base, int(arena, exp))
}

fn inv(arena: &Arena, e: ExprId) -> ExprId {
    pow(arena, e, -1)
}

fn symbol(arena: &Arena, name: &str) -> ExprId {
    let sym = arena.symbol(name);
    arena.intern_sym(RegionKind::Base, sym)
}

/// The exact symbolic denominator of an `n`-stage RC ladder in `s_expr`.
fn ladder_denominator(arena: &Arena, s_expr: ExprId, n: usize) -> ExprId {
    let mut prev2 = ExprId::ZERO;
    let mut prev1 = one(arena);
    for i in 1..=n {
        let r = symbol(arena, &format!("R{i}"));
        let c = symbol(arena, &format!("C{i}"));
        let src = mul(arena, &[s_expr, r, c]);
        let stage = add(arena, &[one(arena), src]);
        let mut next = mul(arena, &[stage, prev1]);
        if i >= 2 {
            let c_prev = symbol(arena, &format!("C{}", i - 1));
            let coupling = mul(arena, &[s_expr, r, c_prev, prev2]);
            next = add(arena, &[next, coupling]);
        }
        prev2 = prev1;
        prev1 = next;
    }
    prev1
}

fn timed<T>(label: &str, f: impl FnOnce() -> T) -> T {
    eprintln!("[start] {label}");
    let start = Instant::now();
    let out = f();
    println!(
        "{label:<52} {:>12.3} ms",
        start.elapsed().as_secs_f64() * 1e3
    );
    use std::io::Write;
    let _ = std::io::stdout().flush();
    out
}

fn main() {
    let only = std::env::var("ONLY").unwrap_or_default();
    let want = |name: &str| only.is_empty() || only.split(',').any(|part| part == name);
    let arena = Arena::new(4);
    let s_sym = arena.symbol("s");
    let s = arena.intern_sym(RegionKind::Base, s_sym);
    let x_sym = arena.symbol("x");
    let x = arena.intern_sym(RegionKind::Base, x_sym);
    let zero = int(&arena, 0);
    let oo = arena.const_in_region(RegionKind::Base, ConstId::Infinity);

    let den = timed("build ladder denominator (DAG)", || {
        ladder_denominator(&arena, s, 10)
    });
    let den_flat = timed("expand ladder denominator", || {
        zym_rules::expand(&arena, den)
    });
    println!(
        "den ops: dag={} flat={}  chars: dag={} flat={}",
        arena.count_ops(den),
        arena.count_ops(den_flat),
        zym_syntax::format_infix(&arena, den).len(),
        zym_syntax::format_infix(&arena, den_flat).len()
    );
    let h = timed("build H = 1/D (expanded)", || inv(&arena, den_flat));
    let s_inv = inv(&arena, x);
    let den_inv_flat = timed("expand ladder denominator in 1/x", || {
        zym_rules::expand(&arena, ladder_denominator(&arena, s_inv, 10))
    });
    let h_inv = timed("build H(1/x) (expanded D in 1/x)", || {
        inv(&arena, den_inv_flat)
    });
    println!(
        "H ops={} chars={}   H(1/x) ops={} chars={}",
        arena.count_ops(h),
        zym_syntax::format_infix(&arena, h).len(),
        arena.count_ops(h_inv),
        zym_syntax::format_infix(&arena, h_inv).len()
    );

    // The historical 17.96 s reproducer.
    if want("ladder1") {
        let _ = timed("series(H(1/x), x, 0, 1)", || {
            series(&arena, h_inv, x_sym, zero, 1)
        });
    }
    if want("ladder12") {
        let _ = timed("series(H(1/x), x, 0, 12)", || {
            series(&arena, h_inv, x_sym, zero, 12)
        });
    }
    if want("ladder0") {
        let _ = timed("series(H(s), s, 0, 4)", || {
            series(&arena, h, s_sym, zero, 4)
        });
    }
    if want("ladder_inf_series") {
        let _ = timed("series(H(s), s, +oo, 1)", || {
            series(&arena, h, s_sym, oo, 1)
        });
    }
    if want("limit_inf") {
        let _ = timed("limit(H(s), s, +oo, Right)", || {
            limit(&arena, h, s_sym, oo, Direction::Right)
        });
    }
    if want("limit_zero") {
        let _ = timed("limit(H(1/x), x, 0, Right)", || {
            limit(&arena, h_inv, x_sym, zero, Direction::Right)
        });
    }
    if want("terms0") {
        let _ = timed("series_terms(H(1/x), x, 0, 0)", || {
            series_terms(&arena, h_inv, x_sym, zero, 0)
        });
    }

    // Small transcendental workloads must not regress.
    let xe = x;
    let exp_sin = arena.fun(
        RegionKind::Base,
        zym_core::FunKind::Exp,
        &[arena.fun(RegionKind::Base, zym_core::FunKind::Sin, &[xe])],
    );
    if want("exp_sin") {
        for _ in 0..3 {
            let start = Instant::now();
            for _ in 0..200 {
                std::hint::black_box(series(&arena, exp_sin, x_sym, zero, 12));
            }
            println!(
                "{:<52} {:>12.3} us/iter",
                "series exp(sin(x)) O(x^12)",
                start.elapsed().as_secs_f64() * 1e6 / 200.0
            );
        }
    }

    // Shared-DAG depth stress.
    if want("p12") {
        let mut p = add(&arena, &[one(&arena), x]);
        for _ in 0..12 {
            p = add(&arena, &[mul(&arena, &[p, p]), x]);
        }
        let _ = timed("series(p_12 shared DAG, x, 0, 6)", || {
            series(&arena, p, x_sym, zero, 6)
        });
        let _ = timed("series(p_12 shared DAG, x, 0, 8)", || {
            series(&arena, p, x_sym, zero, 8)
        });
    }
}
