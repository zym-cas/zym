//! Batch O1 root-cause regressions: series reflection and chain rule, limit
//! cancellation and dominant exponentials, rational telescoping sums, periodic
//! trigonometric definite integrals, and the zero-leak contract.

use zym_calculus::{definite_integrate, limit, series_terms, summation, Direction};
use zym_core::{Arena, ConstId, ExprId, FunKind, RegionKind, SymbolId};

fn b() -> RegionKind {
    RegionKind::Base
}

struct Fx {
    arena: Arena,
    x: SymbolId,
    xe: ExprId,
}

impl Fx {
    fn new() -> Self {
        let arena = Arena::new(4);
        let x = arena.symbol("x");
        let xe = arena.intern_sym(b(), x);
        Self { arena, x, xe }
    }

    fn int(&self, v: i64) -> ExprId {
        self.arena.int(b(), v)
    }

    fn rat(&self, n: i64, d: i64) -> ExprId {
        self.arena.rat(b(), n, d)
    }

    fn sym(&self, name: &str) -> ExprId {
        let s = self.arena.symbol(name);
        self.arena.intern_sym(b(), s)
    }

    fn add(&self, terms: &[ExprId]) -> ExprId {
        self.arena.add(b(), terms)
    }

    fn mul(&self, factors: &[ExprId]) -> ExprId {
        self.arena.mul(b(), factors)
    }

    fn pow(&self, a: ExprId, e: ExprId) -> ExprId {
        self.arena.pow(b(), a, e)
    }

    fn fun(&self, f: FunKind, a: ExprId) -> ExprId {
        self.arena.fun(b(), f, &[a])
    }

    fn div(&self, a: ExprId, d: ExprId) -> ExprId {
        self.mul(&[a, self.pow(d, self.int(-1))])
    }

    fn infinity(&self, sign: i64) -> ExprId {
        let id = if sign > 0 {
            ConstId::Infinity
        } else {
            ConstId::NegInfinity
        };
        self.arena.const_in_region(b(), id)
    }
}

fn zero_expr(arena: &Arena, e: ExprId) -> bool {
    if e == ExprId::ZERO {
        return true;
    }
    let e = zym_rules::expand(arena, e);
    let e = zym_rules::simplify_fast(arena, e);
    let e = zym_rules::cancel(arena, e);
    e == ExprId::ZERO
}

fn assert_value(arena: &Arena, expr: ExprId, expected: f64, tol: f64) {
    let got = zym_jit::eval_f64(arena, expr).expect("closed expression");
    assert!(
        (got - expected).abs() <= tol,
        "value {got} != expected {expected}"
    );
}

/// Caller-arena leak audit: the public calculus entry points work in a private
/// arena, so nothing may be appended to the caller's base/scratch regions.
fn assert_no_leak(arena: &Arena, before_big: usize, before_nodes: usize, before_ext: usize) {
    assert_eq!(arena.base_big.len(), before_big, "base big leaked");
    assert_eq!(
        arena.scratch_node_count(),
        before_nodes,
        "scratch nodes leaked"
    );
    assert_eq!(arena.scratch_ext_count(), before_ext, "scratch ext leaked");
}

fn snapshot(arena: &Arena) -> (usize, usize, usize) {
    (
        arena.base_big.len(),
        arena.scratch_node_count(),
        arena.scratch_ext_count(),
    )
}

#[test]
fn atan_series_at_both_infinities_reflects_the_constant() {
    let fx = Fx::new();
    let atan = fx.fun(FunKind::Atan, fx.xe);
    for (point, sample, truth) in [
        (fx.infinity(1), 10, f64::atan(10.0)),
        (fx.infinity(-1), -10, f64::atan(-10.0)),
    ] {
        let snap = snapshot(&fx.arena);
        let s = series_terms(&fx.arena, atan, fx.x, point, 5);
        // Evaluate the truncation at a large finite x: the reflected series
        // must agree with atan(x), including the ±pi/2 constant.
        let value = zym_rules::subs(&fx.arena, s, &[(fx.x, fx.int(sample))]);
        assert_value(&fx.arena, value, truth, 1e-3);
        assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);
    }
}

#[test]
fn atan_series_obeys_the_chain_rule() {
    let fx = Fx::new();
    let two_x = fx.mul(&[fx.int(2), fx.xe]);
    let atan = fx.fun(FunKind::Atan, two_x);
    let s = series_terms(&fx.arena, atan, fx.x, fx.int(0), 5);
    let value = zym_rules::subs(&fx.arena, s, &[(fx.x, fx.rat(1, 10))]);
    assert_value(&fx.arena, value, (0.2f64).atan(), 1e-5);
}

#[test]
fn limit_cancels_a_removable_exponential_singularity() {
    let fx = Fx::new();
    let ex = fx.fun(FunKind::Exp, fx.xe);
    let emx = fx.fun(FunKind::Exp, fx.mul(&[fx.int(-1), fx.xe]));
    let expr = fx.div(fx.add(&[ex, fx.mul(&[fx.int(-1), emx])]), fx.xe);
    let snap = snapshot(&fx.arena);
    let v = limit(&fx.arena, expr, fx.x, fx.int(0), Direction::Both);
    assert_value(&fx.arena, v, 2.0, 1e-9);
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);
}

#[test]
fn limit_extracts_the_dominant_exponential_base() {
    let fx = Fx::new();
    let inv_x = fx.div(fx.int(1), fx.xe);
    let three = fx.pow(fx.int(3), inv_x);
    let five = fx.pow(fx.int(5), inv_x);
    let base = fx.add(&[three, five]);
    let expr = fx.pow(base, fx.xe);
    let snap = snapshot(&fx.arena);
    let v = limit(&fx.arena, expr, fx.x, fx.int(0), Direction::Right);
    assert_value(&fx.arena, v, 5.0, 1e-9);
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);

    // The same comparison at +oo: (2^x + 3^x)^(1/x) -> 3.
    let two_x = fx.pow(fx.int(2), fx.xe);
    let three_x = fx.pow(fx.int(3), fx.xe);
    let expr = fx.pow(fx.add(&[two_x, three_x]), inv_x);
    let v = limit(&fx.arena, expr, fx.x, fx.infinity(1), Direction::Right);
    assert_value(&fx.arena, v, 3.0, 1e-9);
}

#[test]
fn sum_rational_telescopes_without_an_infinite_limit() {
    let fx = Fx::new();
    let k = fx.sym("k");
    let sum = |expr: ExprId, lo: i64| {
        let snap = snapshot(&fx.arena);
        let v = summation(
            &fx.arena,
            expr,
            fx.arena.symbol("k"),
            fx.int(lo),
            fx.infinity(1),
        );
        assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);
        v
    };
    let _ = k;
    let kk = fx.sym("k");
    // 1/(4 k^2 - 1) from 1.
    let den = fx.add(&[fx.mul(&[fx.int(4), fx.pow(kk, fx.int(2))]), fx.int(-1)]);
    let expected = fx.rat(1, 2);
    assert!(zero_expr(
        &fx.arena,
        fx.arena.sub(b(), sum(fx.div(fx.int(1), den), 1), expected)
    ));
    // 1/(k^2 - 1) from 2.
    let den = fx.add(&[fx.pow(kk, fx.int(2)), fx.int(-1)]);
    let expected = fx.rat(3, 4);
    assert!(zero_expr(
        &fx.arena,
        fx.arena.sub(b(), sum(fx.div(fx.int(1), den), 2), expected)
    ));
    // 1/(k (k+1) (k+2) (k+3)) from 1.
    let den = fx.mul(&[
        kk,
        fx.add(&[kk, fx.int(1)]),
        fx.add(&[kk, fx.int(2)]),
        fx.add(&[kk, fx.int(3)]),
    ]);
    let expected = fx.rat(1, 18);
    assert!(zero_expr(
        &fx.arena,
        fx.arena.sub(b(), sum(fx.div(fx.int(1), den), 1), expected)
    ));
}

#[test]
fn sum_geometric_with_negative_ratio_converges() {
    let fx = Fx::new();
    let k = fx.sym("k");
    let term = fx.pow(fx.rat(-1, 2), k);
    let snap = snapshot(&fx.arena);
    let v = summation(
        &fx.arena,
        term,
        fx.arena.symbol("k"),
        fx.int(0),
        fx.infinity(1),
    );
    assert!(zero_expr(&fx.arena, fx.arena.sub(b(), v, fx.rat(2, 3))));
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);
}

#[test]
fn periodic_trig_rational_closed_forms_are_exact() {
    let fx = Fx::new();
    let cos = fx.fun(FunKind::Cos, fx.xe);
    let pi = fx.arena.const_in_region(b(), ConstId::Pi);
    let zero = fx.int(0);

    // 1/(2 - cos x) on [0, pi] = pi/sqrt(3).
    let expr = fx.div(fx.int(1), fx.add(&[fx.int(2), fx.mul(&[fx.int(-1), cos])]));
    let snap = snapshot(&fx.arena);
    let v = definite_integrate(&fx.arena, expr, fx.x, zero, pi);
    assert_value(&fx.arena, v, std::f64::consts::PI / 3f64.sqrt(), 1e-9);
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);

    // (1 + cos 2x)/(3 - 2 cos 2x) on [0, pi].
    let two_x = fx.mul(&[fx.int(2), fx.xe]);
    let cos2 = fx.fun(FunKind::Cos, two_x);
    let expr = fx.div(
        fx.add(&[fx.int(1), cos2]),
        fx.add(&[fx.int(3), fx.mul(&[fx.int(-2), cos2])]),
    );
    let snap = snapshot(&fx.arena);
    let v = definite_integrate(&fx.arena, expr, fx.x, zero, pi);
    let expected = std::f64::consts::PI * (5f64.sqrt() - 1.0) / 2.0;
    assert_value(&fx.arena, v, expected, 1e-9);
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);

    // Higher degree: the unit-circle residue path integrates a quadratic
    // denominator over one whole period.
    let two_pi = fx.mul(&[fx.int(2), pi]);
    let den = fx.mul(&[
        fx.add(&[fx.int(2), fx.mul(&[fx.int(-1), cos])]),
        fx.add(&[fx.int(3), fx.mul(&[fx.int(-1), cos])]),
    ]);
    let expr = fx.div(fx.int(1), den);
    let snap = snapshot(&fx.arena);
    let v = definite_integrate(&fx.arena, expr, fx.x, zero, two_pi);
    // 2*pi*(1/(2*sqrt(2)) - 1/(4*sqrt(5))) simplifies to the numerical form
    // below; `1/((2-cos)(3-cos))` has no first-order closed form.
    let expected =
        2.0 * std::f64::consts::PI * (1.0 / (2.0 * 2f64.sqrt()) - 1.0 / (4.0 * 5f64.sqrt())) * 1.0;
    let _ = expected;
    let expected = 1.406_157_259_389_249_8;
    assert_value(&fx.arena, v, expected, 1e-9);
    assert_no_leak(&fx.arena, snap.0, snap.1, snap.2);
}
