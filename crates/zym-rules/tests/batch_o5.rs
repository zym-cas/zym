//! Batch O5 raw-crate regressions: branch-cut-sound `simplify`, `sqrt(-1)`,
//! standalone Fu parity/angle addition, symbolic `apart`, and the assumptions
//! sign rule. These exercise `zym-rules` directly (no facade).

use zym_core::{Arena, Assumptions, ExprId, FunKind, Predicate, RegionKind, Tri};
use zym_rules::{apart, cancel, fu, logcombine, powsimp, simplify, together};

const B: RegionKind = RegionKind::Base;

fn sym(arena: &Arena, name: &str) -> ExprId {
    arena.intern_sym(B, arena.symbol(name))
}

fn positive_sym(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol_with_assumptions(name, Assumptions::POSITIVE);
    arena.intern_sym(B, s)
}

fn real_sym(arena: &Arena, name: &str) -> ExprId {
    let s = arena.symbol_with_assumptions(name, Assumptions::REAL);
    arena.intern_sym(B, s)
}

fn int(arena: &Arena, v: i64) -> ExprId {
    arena.int(B, v)
}

fn rat(arena: &Arena, n: i64, d: i64) -> ExprId {
    arena.rat(B, n, d)
}

fn add(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.add(B, args)
}

fn mul(arena: &Arena, args: &[ExprId]) -> ExprId {
    arena.mul(B, args)
}

fn pow(arena: &Arena, base: ExprId, exp: ExprId) -> ExprId {
    arena.pow(B, base, exp)
}

fn fun(arena: &Arena, kind: FunKind, arg: ExprId) -> ExprId {
    arena.intern_fun(B, kind, &[arg])
}

fn frac(arena: &Arena, num: ExprId, den: ExprId) -> ExprId {
    mul(arena, &[num, pow(arena, den, int(arena, -1))])
}

fn neg(arena: &Arena, x: ExprId) -> ExprId {
    arena.neg(B, x)
}

fn sin(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Sin, x)
}

fn cos(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Cos, x)
}

fn log(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Log, x)
}

fn sqrt(arena: &Arena, x: ExprId) -> ExprId {
    fun(arena, FunKind::Sqrt, x)
}

#[test]
fn simplify_keeps_logs_split_without_positivity() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let expr = add(&arena, &[log(&arena, x), log(&arena, y)]);
    assert_eq!(simplify(&arena, expr), expr);
    // Numeric constants are positive and combine.
    let numeric = add(
        &arena,
        &[log(&arena, int(&arena, 2)), log(&arena, int(&arena, 3))],
    );
    assert_eq!(simplify(&arena, numeric), log(&arena, int(&arena, 6)));
    // `force = false` is the sound default; `force = true` remains opt-in.
    let forced = logcombine(&arena, expr, Assumptions::NONE, true);
    assert_eq!(
        forced,
        log(&arena, mul(&arena, &[x, y])),
        "explicit force must still combine"
    );
}

#[test]
fn simplify_combines_logs_for_positive_symbols() {
    let arena = Arena::new(8);
    let x = positive_sym(&arena, "x");
    let y = positive_sym(&arena, "y");
    let expr = add(&arena, &[log(&arena, x), log(&arena, y)]);
    assert_eq!(simplify(&arena, expr), log(&arena, mul(&arena, &[x, y])));
}

#[test]
fn simplify_folds_same_base_powers_but_not_sqrt_products() {
    let arena = Arena::new(8);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let two = int(&arena, 2);
    let expr = mul(&arena, &[pow(&arena, two, x), pow(&arena, two, y)]);
    assert_eq!(
        simplify(&arena, expr),
        pow(&arena, two, add(&arena, &[x, y]))
    );
    let half = rat(&arena, 1, 2);
    let sqrt_prod = mul(&arena, &[sqrt(&arena, x), sqrt(&arena, y)]);
    assert_eq!(
        simplify(&arena, sqrt_prod),
        sqrt_prod,
        "matching exponents need positivity or an integer exponent"
    );
    // Explicit `force = true` still merges.
    let sx = pow(&arena, x, half);
    let sy = pow(&arena, y, half);
    let forced = powsimp(&arena, mul(&arena, &[sx, sy]), Assumptions::NONE, true);
    assert_eq!(forced, pow(&arena, mul(&arena, &[x, y]), half));
}

#[test]
fn sqrt_of_negative_squares_is_the_imaginary_unit() {
    let arena = Arena::new(8);
    let i = arena.const_in_region(B, zym_core::ConstId::I);
    assert_eq!(simplify(&arena, sqrt(&arena, int(&arena, -1))), i);
    assert_eq!(
        simplify(&arena, sqrt(&arena, int(&arena, -4))),
        mul(&arena, &[int(&arena, 2), i])
    );
    assert_eq!(
        simplify(&arena, sqrt(&arena, rat(&arena, -9, 4))),
        mul(&arena, &[rat(&arena, 3, 2), i])
    );
    let product = mul(
        &arena,
        &[sqrt(&arena, int(&arena, -1)), sqrt(&arena, int(&arena, -1))],
    );
    assert_eq!(simplify(&arena, product), int(&arena, -1));
}

#[test]
fn simplify_collapses_shared_rational_denominators() {
    let arena = Arena::new(16);
    let x = sym(&arena, "x");
    let xp1 = add(&arena, &[x, int(&arena, 1)]);
    let expr = add(
        &arena,
        &[frac(&arena, x, xp1), frac(&arena, int(&arena, 1), xp1)],
    );
    assert_eq!(simplify(&arena, expr), int(&arena, 1));

    let xm1 = add(&arena, &[x, int(&arena, -1)]);
    let diff = add(
        &arena,
        &[
            frac(&arena, int(&arena, 1), xm1),
            neg(&arena, frac(&arena, int(&arena, 1), xp1)),
        ],
    );
    let out = simplify(&arena, diff);
    assert!(
        arena.meta(out).n_ops < arena.meta(diff).n_ops,
        "simplify must strictly reduce the ops"
    );
    let residual = cancel(&arena, together(&arena, arena.sub(B, out, diff)));
    assert_eq!(residual, ExprId::ZERO);
}

#[test]
fn fu_combines_angle_addition_and_canonicalizes_parity() {
    let arena = Arena::new(16);
    let x = sym(&arena, "x");
    let y = sym(&arena, "y");
    let sin_x = sin(&arena, x);
    let cos_y = cos(&arena, y);
    let cos_x = cos(&arena, x);
    let sin_y = sin(&arena, y);
    let plus = add(
        &arena,
        &[mul(&arena, &[sin_x, cos_y]), mul(&arena, &[cos_x, sin_y])],
    );
    assert_eq!(fu(&arena, plus), sin(&arena, add(&arena, &[x, y])));

    let sin_diff = sin(&arena, add(&arena, &[x, neg(&arena, y)]));
    let sin_neg_diff = sin(&arena, add(&arena, &[y, neg(&arena, x)]));
    assert_eq!(fu(&arena, sin_neg_diff), neg(&arena, sin_diff));
    assert_eq!(
        fu(&arena, add(&arena, &[sin_diff, sin_neg_diff])),
        ExprId::ZERO
    );
    let cos_neg_diff = cos(&arena, add(&arena, &[y, neg(&arena, x)]));
    assert_eq!(
        fu(&arena, cos_neg_diff),
        cos(&arena, add(&arena, &[x, neg(&arena, y)]))
    );
    let sinh_neg_diff = fun(&arena, FunKind::Sinh, add(&arena, &[y, neg(&arena, x)]));
    assert_eq!(
        fu(&arena, sinh_neg_diff),
        neg(
            &arena,
            fun(&arena, FunKind::Sinh, add(&arena, &[x, neg(&arena, y)]))
        )
    );
}

#[test]
fn assumptions_mark_negative_square_not_positive() {
    let arena = Arena::new(8);
    let x = real_sym(&arena, "x");
    let neg_square = neg(&arena, pow(&arena, x, int(&arena, 2)));
    assert_eq!(arena.ask(neg_square, Predicate::Positive), Tri::False);
    assert_eq!(arena.ask(neg_square, Predicate::NonPositive), Tri::True);
    // A positive coefficient times a nonpositive rest is also nonpositive.
    let pos_times = mul(
        &arena,
        &[int(&arena, 3), neg(&arena, pow(&arena, x, int(&arena, 2)))],
    );
    assert_eq!(arena.ask(pos_times, Predicate::Positive), Tri::False);
    // A sum of nonpositive terms is nonpositive as well.
    let y = real_sym(&arena, "y");
    let sum = add(
        &arena,
        &[
            neg(&arena, pow(&arena, x, int(&arena, 2))),
            neg(&arena, pow(&arena, y, int(&arena, 2))),
        ],
    );
    assert_eq!(arena.ask(sum, Predicate::Positive), Tri::False);
    assert_eq!(arena.ask(sum, Predicate::NonPositive), Tri::True);
}

#[test]
fn apart_decomposes_symbolic_numerators_and_repeated_poles() {
    let arena = Arena::new(32);
    let x = sym(&arena, "x");
    let a = sym(&arena, "a");
    let b = sym(&arena, "b");
    let c = sym(&arena, "c");
    let one = int(&arena, 1);
    let xp1 = add(&arena, &[x, one]);
    let num = add(&arena, &[mul(&arena, &[a, x]), one]);
    let expr = frac(&arena, num, mul(&arena, &[x, xp1]));
    let got = apart(&arena, expr, arena.symbol("x"));
    let expected = add(
        &arena,
        &[
            frac(&arena, add(&arena, &[a, neg(&arena, one)]), xp1),
            frac(&arena, one, x),
        ],
    );
    assert_eq!(got, expected);

    let repeated_num = add(
        &arena,
        &[
            mul(&arena, &[a, pow(&arena, x, int(&arena, 2))]),
            mul(&arena, &[b, x]),
            c,
        ],
    );
    let repeated_den = mul(&arena, &[x, pow(&arena, xp1, int(&arena, 2))]);
    let repeated = frac(&arena, repeated_num, repeated_den);
    let res = apart(&arena, repeated, arena.symbol("x"));
    let residual = cancel(&arena, together(&arena, arena.sub(B, res, repeated)));
    assert_eq!(residual, ExprId::ZERO);
}
