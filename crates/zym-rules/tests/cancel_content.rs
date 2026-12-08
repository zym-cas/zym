//! Exact numeric-content cancellation in `cancel`, `rat_normal` and
//! `simplify`.
//!
//! A symbolic GCD alone leaves the numeric content of a rational pair
//! untouched: `(6x + 9)/(3y + 6)` is a pair of coprime polynomials whose two
//! sides nonetheless share the factor `3`. These tests pin the content pass at
//! both layers — the allocation-free DAG pass that never expands its inputs, and
//! the coefficient-level pass that runs after an exact polynomial division —
//! and check that the pass leaves no scratch or arena residue behind.

use zym_core::{Arena, BigArena, Coeff8, ExprId, FunKind, RegionKind};
use zym_rules::{cancel, rat_normal, simplify};

const B: RegionKind = RegionKind::Base;

fn sym(a: &Arena, name: &str) -> ExprId {
    a.intern_sym(B, a.symbol(name))
}

fn int(a: &Arena, v: i64) -> ExprId {
    a.int(B, v)
}

fn rat(a: &Arena, n: i64, d: i64) -> ExprId {
    a.rat(B, n, d)
}

fn add(a: &Arena, xs: &[ExprId]) -> ExprId {
    a.add(B, xs)
}

fn mul(a: &Arena, xs: &[ExprId]) -> ExprId {
    a.mul(B, xs)
}

fn powi(a: &Arena, base: ExprId, k: i64) -> ExprId {
    a.pow(B, base, int(a, k))
}

fn inv(a: &Arena, e: ExprId) -> ExprId {
    powi(a, e, -1)
}

fn fun(a: &Arena, kind: FunKind, x: ExprId) -> ExprId {
    a.intern_fun(B, kind, &[x])
}

/// Builds `num / den`.
fn frac(a: &Arena, num: ExprId, den: ExprId) -> ExprId {
    mul(a, &[num, inv(a, den)])
}

/// `n * m` as a two-factor product.
fn times(a: &Arena, n: i64, m: ExprId) -> ExprId {
    mul(a, &[int(a, n), m])
}

/// Linear `c1*v + c0`.
fn linear(a: &Arena, c1: i64, v: ExprId, c0: i64) -> ExprId {
    add(a, &[times(a, c1, v), int(a, c0)])
}

/// A big integer coefficient `k * 2^80`, interned exactly.
fn big_coeff(a: &Arena, k: i128) -> ExprId {
    let big: &BigArena = a.big_for(B);
    a.intern_int(B, Coeff8::from_i128(k << 80, big))
}

/// Compares by value so a form that differs only in canonical term order still
/// counts as the same answer.
fn assert_same(a: &Arena, label: &str, got: ExprId, want: ExprId) {
    assert!(
        got == want || cancel(a, a.sub(B, got, want)) == ExprId::ZERO,
        "{label}: got {got:?}, want {want:?}"
    );
}

/// Runs all three public entry points and checks each against `want`.
fn assert_all_entry_points(a: &Arena, expr: ExprId, want: ExprId, label: &str) {
    assert_same(a, &format!("cancel {label}"), cancel(a, expr), want);
    assert_same(a, &format!("rat_normal {label}"), rat_normal(a, expr), want);
    assert_same(a, &format!("simplify {label}"), simplify(a, expr), want);
}

// ----------------------------------------------------------------------
// Flat integer content
// ----------------------------------------------------------------------

#[test]
fn flat_integer_content_is_cancelled() {
    let a = Arena::new(8);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));

    // (6x + 9)/(3y + 6) = (2x + 3)/(y + 2): the polynomial GCD is a unit, the
    // content `3` is not.
    let expr = frac(&a, linear(&a, 6, x, 9), linear(&a, 3, y, 6));
    let want = frac(&a, linear(&a, 2, x, 3), linear(&a, 1, y, 2));
    assert_all_entry_points(&a, expr, want, "(6x+9)/(3y+6)");

    // (4x^2 - 4)/(6x - 6) = (2x + 2)/3: the content `2` only becomes visible
    // after the symbolic factor `x - 1` is divided out.
    let num = add(&a, &[times(&a, 4, powi(&a, x, 2)), int(&a, -4)]);
    let expr = frac(&a, num, linear(&a, 6, x, -6));
    let want = frac(&a, linear(&a, 2, x, 2), int(&a, 3));
    assert_all_entry_points(&a, expr, want, "(4x^2-4)/(6x-6)");

    // (12x + 18)/6 = 2x + 3: a numeric denominator is pure scale.
    let expr = frac(&a, linear(&a, 12, x, 18), int(&a, 6));
    let want = linear(&a, 2, x, 3);
    assert_all_entry_points(&a, expr, want, "(12x+18)/6");

    // (6x^2 + 12x + 6)/(3x + 3) = 2x + 2.
    let num = add(
        &a,
        &[times(&a, 6, powi(&a, x, 2)), times(&a, 12, x), int(&a, 6)],
    );
    let expr = frac(&a, num, linear(&a, 3, x, 3));
    let want = linear(&a, 2, x, 2);
    assert_all_entry_points(&a, expr, want, "(6x^2+12x+6)/(3x+3)");
}

// ----------------------------------------------------------------------
// Content hidden behind an expansion
// ----------------------------------------------------------------------

#[test]
fn hidden_content_after_expansion_is_cancelled() {
    let a = Arena::new(8);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));

    // ((x+1)^2 + (x-1)^2)/(4x^2 + 4) = 1/2.
    let num = add(
        &a,
        &[
            powi(&a, linear(&a, 1, x, 1), 2),
            powi(&a, linear(&a, 1, x, -1), 2),
        ],
    );
    let den = add(&a, &[times(&a, 4, powi(&a, x, 2)), int(&a, 4)]);
    let expr = frac(&a, num, den);
    let want = rat(&a, 1, 2);
    assert_all_entry_points(&a, expr, want, "((x+1)^2+(x-1)^2)/(4x^2+4)");

    // ((x+2)^2 - (x-2)^2)/(16y + 8) = x/(2y + 1): the numerator collapses to
    // `8x`, whose content `8` cancels the denominator's.
    let num = add(
        &a,
        &[
            powi(&a, linear(&a, 1, x, 2), 2),
            times(&a, -1, powi(&a, linear(&a, 1, x, -2), 2)),
        ],
    );
    let den = a.add(B, &[times(&a, 16, y), int(&a, 8)]);
    let expr = frac(&a, num, den);
    let want = frac(&a, x, linear(&a, 2, y, 1));
    assert_all_entry_points(&a, expr, want, "((x+2)^2-(x-2)^2)/(16y+8)");
}

// ----------------------------------------------------------------------
// Rational coefficients
// ----------------------------------------------------------------------

#[test]
fn rational_coefficient_denominators_are_cleared() {
    let a = Arena::new(8);
    let (x, y, z) = (sym(&a, "x"), sym(&a, "y"), sym(&a, "z"));

    // (x/2 + 1/2)/(x/3 + 1/3) = 3/2.
    let num = add(&a, &[mul(&a, &[rat(&a, 1, 2), x]), rat(&a, 1, 2)]);
    let den = add(&a, &[mul(&a, &[rat(&a, 1, 3), x]), rat(&a, 1, 3)]);
    let expr = frac(&a, num, den);
    assert_all_entry_points(&a, expr, rat(&a, 3, 2), "(x/2+1/2)/(x/3+1/3)");

    // (x/2 + y/4)/(z/2) = (2x + y)/(2z): the numerator's hidden coefficient
    // `2` must not be mistaken for its content.
    let num = mul(
        &a,
        &[
            int(&a, 2),
            add(
                &a,
                &[mul(&a, &[rat(&a, 1, 2), x]), mul(&a, &[rat(&a, 1, 4), y])],
            ),
        ],
    );
    let expr = frac(&a, num, z);
    let want = add(&a, &[times(&a, 2, x), y]);
    let want = frac(&a, want, times(&a, 2, z));
    assert_all_entry_points(&a, expr, want, "(x/2+y/4)/(z/2)");
}

// ----------------------------------------------------------------------
// Non-polynomial (transcendental) atoms
// ----------------------------------------------------------------------

#[test]
fn transcendental_textbook_content_is_cancelled() {
    let a = Arena::new(8);
    let x = sym(&a, "x");

    // (2sin(x) + 4cos(x))/(6sin(x) + 2) = (sin(x) + 2cos(x))/(3sin(x) + 1).
    // A trigonometric quotient never becomes a polynomial over Q, so only the
    // term-wise content pass can reach this reduction.
    let num = add(
        &a,
        &[
            times(&a, 2, fun(&a, FunKind::Sin, x)),
            times(&a, 4, fun(&a, FunKind::Cos, x)),
        ],
    );
    let den = add(&a, &[times(&a, 6, fun(&a, FunKind::Sin, x)), int(&a, 2)]);
    let expr = frac(&a, num, den);
    let want_num = add(
        &a,
        &[
            fun(&a, FunKind::Sin, x),
            times(&a, 2, fun(&a, FunKind::Cos, x)),
        ],
    );
    let want_den = add(&a, &[times(&a, 3, fun(&a, FunKind::Sin, x)), int(&a, 1)]);
    let want = frac(&a, want_num, want_den);
    assert_same(&a, "cancel transcendental content", cancel(&a, expr), want);
    assert_same(
        &a,
        "rat_normal transcendental content",
        rat_normal(&a, expr),
        want,
    );
    assert_same(
        &a,
        "simplify transcendental content",
        simplify(&a, expr),
        want,
    );
}

// ----------------------------------------------------------------------
// Large unexpanded expression: no expansion
// ----------------------------------------------------------------------

#[test]
fn unexpanded_power_content_cancels_without_expanding() {
    let a = Arena::new(8);
    let names = ["a", "b", "c", "d", "e", "f", "g", "h"];
    let v: Vec<ExprId> = names.iter().map(|n| sym(&a, n)).collect();
    let sum = a.add(B, &v[..5]);
    let power = powi(&a, sum, 12);

    // (6*(a+b+c+d+e)^12)/(9*f*g*h) = (2*(a+b+c+d+e)^12)/(3*f*g*h).
    let num = times(&a, 6, power);
    let den = mul(&a, &[int(&a, 9), v[5], v[6], v[7]]);
    let expr = frac(&a, num, den);
    let want = frac(
        &a,
        times(&a, 2, power),
        mul(&a, &[int(&a, 3), v[5], v[6], v[7]]),
    );

    let canceled = cancel(&a, expr);
    assert_same(&a, "cancel unexpanded ^12", canceled, want);
    // The whole point of the DAG pass: the result stays small. Expanding the
    // twelfth power alone is 1 820 terms.
    assert!(
        a.meta(canceled).n_ops < 32,
        "cancel expanded the unexpanded power ({} ops)",
        a.meta(canceled).n_ops
    );
    assert_same(&a, "rat_normal unexpanded ^12", rat_normal(&a, expr), want);
    assert_same(&a, "simplify unexpanded ^12", simplify(&a, expr), want);
    assert!(
        a.meta(simplify(&a, expr)).n_ops < 32,
        "simplify expanded the unexpanded power"
    );
}

#[test]
fn big_coefficient_content_is_cancelled() {
    let a = Arena::new(8);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));

    // ((3*2^80)x + 6*2^80)/((9*2^80)y + 3*2^80) = (x + 2)/(3y + 1), with every
    // coefficient beyond the 62-bit inline range.
    let num = add(&a, &[mul(&a, &[big_coeff(&a, 3), x]), big_coeff(&a, 6)]);
    let den = add(&a, &[mul(&a, &[big_coeff(&a, 9), y]), big_coeff(&a, 3)]);
    let expr = frac(&a, num, den);
    let want = frac(&a, linear(&a, 1, x, 2), linear(&a, 3, y, 1));
    assert_all_entry_points(&a, expr, want, "big coefficient content");
}

// ----------------------------------------------------------------------
// Negative signs
// ----------------------------------------------------------------------

#[test]
fn negative_denominator_sign_is_normalized() {
    let a = Arena::new(8);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));

    // (-2x - 2)/(-2y - 2) = (x + 1)/(y + 1): the content `2` and the sign of
    // the denominator are removed in the same pass.
    let expr = frac(&a, linear(&a, -2, x, -2), linear(&a, -2, y, -2));
    let want = frac(&a, linear(&a, 1, x, 1), linear(&a, 1, y, 1));
    assert_all_entry_points(&a, expr, want, "(-2x-2)/(-2y-2)");

    // x/(-2) = -x/2 keeps its sign in the coefficient.
    let expr = frac(&a, x, int(&a, -2));
    let want = mul(&a, &[rat(&a, -1, 2), x]);
    assert_all_entry_points(&a, expr, want, "x/(-2)");
}

// ----------------------------------------------------------------------
// Coprime pairs are untouched, and nothing leaks
// ----------------------------------------------------------------------

#[test]
fn coprime_rationals_are_untouched() {
    let a = Arena::new(8);
    let (x, y, z, d) = (sym(&a, "x"), sym(&a, "y"), sym(&a, "z"), sym(&a, "d"));

    // (x^2 + 3x + 7)/z and (2y + 1)/(3z + 5) have unit content on both sides;
    // the content pass must return them unchanged rather than scale by one.
    let flat = frac(
        &a,
        add(&a, &[powi(&a, x, 2), times(&a, 3, x), int(&a, 7)]),
        d,
    );
    assert_eq!(cancel(&a, flat), flat);
    assert_eq!(rat_normal(&a, flat), flat);

    let coprime = frac(&a, linear(&a, 2, y, 1), linear(&a, 3, z, 5));
    assert_eq!(cancel(&a, coprime), coprime);
    assert_eq!(rat_normal(&a, coprime), coprime);
}

#[test]
fn content_pass_leaks_no_scratch_or_arena_state() {
    let a = Arena::new(8);
    let (x, y) = (sym(&a, "x"), sym(&a, "y"));
    let sum = add(&a, &[x, y]);
    let expr = frac(
        &a,
        times(&a, 6, powi(&a, sum, 12)),
        mul(&a, &[int(&a, 9), sym(&a, "f"), sym(&a, "g")]),
    );
    let rational = frac(
        &a,
        add(&a, &[mul(&a, &[rat(&a, 1, 2), x]), rat(&a, 1, 2)]),
        add(&a, &[mul(&a, &[rat(&a, 1, 3), x]), rat(&a, 1, 3)]),
    );
    let big = frac(
        &a,
        add(&a, &[mul(&a, &[big_coeff(&a, 3), x]), big_coeff(&a, 6)]),
        add(&a, &[mul(&a, &[big_coeff(&a, 9), y]), big_coeff(&a, 3)]),
    );

    // Warm every path once so lazily built tables are not counted.
    let _ = cancel(&a, expr);
    let _ = rat_normal(&a, rational);
    let _ = cancel(&a, big);

    let big_before = a.base_big.len();
    let symbols_before = a.symbols.len();
    for _ in 0..200 {
        std::hint::black_box(cancel(&a, expr));
        std::hint::black_box(rat_normal(&a, rational));
        std::hint::black_box(cancel(&a, big));
    }
    assert_eq!(a.scratch_node_count(), 0, "scratch nodes leaked");
    assert_eq!(a.scratch_ext_count(), 0, "scratch ext nodes leaked");
    assert_eq!(a.base_big.len(), big_before, "base_big grew");
    assert_eq!(a.symbols.len(), symbols_before, "symbol table grew");
}
