//! Batch O5 regressions: branch-cut soundness for `simplify`, the unified
//! never-bloat key, `sqrt(-1) -> I`, symbolic-coefficient `apart`, standalone
//! `Fu` parity/product-to-sum, and the assumptions `-x^2` sign rule.

use zym::raw::zym_core::{Predicate, Tri};
use zym::{Assumptions, Context, Expr};

fn parse(ctx: &Context, text: &str) -> Expr {
    ctx.parse(text)
        .unwrap_or_else(|e| panic!("parse `{text}`: {e}"))
}

fn same(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    let diff = a.clone() - b.clone();
    diff.is_zero() || diff.is_zero_symbolic()
}

fn assert_simplify_same(ctx: &Context, input: &str, expected: &str) {
    let e = parse(ctx, input);
    let out = e.simplify();
    let expected = parse(ctx, expected);
    assert!(
        same(&out, &expected),
        "simplify({input}) = {out}, expected {expected}"
    );
}

fn assert_simplify_unchanged(ctx: &Context, input: &str) {
    let e = parse(ctx, input);
    let out = e.simplify();
    assert_eq!(
        out.to_infix(),
        e.to_infix(),
        "simplify({input}) must not rewrite without assumptions"
    );
}

#[test]
fn logcombine_is_branch_cut_sound() {
    let ctx = Context::new();
    // Without positivity, `log(x) + log(y)` is only equal to `log(x*y)` on the
    // principal branch, so `simplify` must keep it split.
    assert_simplify_unchanged(&ctx, "log(x) + log(y)");
    // Positive numeric constants are provably safe.
    assert_simplify_same(&ctx, "log(2) + log(3)", "log(6)");
    // Explicit `force = true` remains available to callers who opt in.
    assert_eq!(
        parse(&ctx, "log(x) + log(y)").logcombine(true),
        parse(&ctx, "log(x*y)")
    );
    // Positive symbols combine because the assumption is carried by the
    // symbol leaf itself. A fresh context avoids re-registering `x` (symbol
    // assumptions are immutable).
    let assumed = Context::new();
    let combined = assumed.with_assumptions(Assumptions::POSITIVE, |c| {
        let x = c.symbol("x");
        let y = c.symbol("y");
        (x.ln() + y.ln()).simplify()
    });
    assert_eq!(combined.to_infix(), "log(x*y)");
}

#[test]
fn powsimp_is_branch_cut_sound() {
    let ctx = Context::new();
    // Matching bases are unconditional.
    assert_simplify_same(&ctx, "2^x*2^y", "2^(x + y)");
    assert_simplify_same(&ctx, "2^x/2^(x + 1)", "1/2");
    // Matching exponents are NOT merged without positivity/integrality.
    assert_simplify_unchanged(&ctx, "sqrt(x)*sqrt(y)");
    // `(-1)^(1/2)` is `I`; two factors multiply to `-1`, never to `1` from
    // wrongly merging the exponents.
    assert_simplify_same(&ctx, "(-1)^(1/2)*(-1)^(1/2)", "-1");
    assert_simplify_same(&ctx, "sqrt(-1)*sqrt(-1)", "-1");
    // Explicit force keeps the historical unrestricted exponent merge for
    // power nodes (`sqrt` itself is a `Fun` leaf, which `powsimp` leaves
    // alone by design).
    assert_eq!(
        parse(&ctx, "x^(1/2)*y^(1/2)").powsimp(true),
        parse(&ctx, "(x*y)^(1/2)")
    );
}

#[test]
fn sqrt_of_negative_squares_uses_the_imaginary_unit() {
    let ctx = Context::new();
    assert_simplify_same(&ctx, "sqrt(-1)", "I");
    assert_simplify_same(&ctx, "sqrt(-4)", "2*I");
    assert_simplify_same(&ctx, "sqrt(-9/4)", "(3/2)*I");
    // Non-square negative radicands stay untouched.
    assert_simplify_unchanged(&ctx, "sqrt(-2)");
}

#[test]
fn exp_hyperbolic_identity_survives_the_unified_key() {
    let ctx = Context::new();
    // `2*sinh(x)` has a higher trig count than the exponential form but fewer
    // ops; the ops-primary `SimplifyKey` still accepts it.
    assert_simplify_same(&ctx, "exp(x) - exp(-x)", "2*sinh(x)");
    assert_simplify_same(
        &ctx,
        "(2*exp(x) - 2*exp(-x))/(exp(x) + exp(-x))",
        "2*tanh(x)",
    );
}

#[test]
fn rational_denominators_collapse_inside_simplify() {
    let ctx = Context::new();
    // A numeric coefficient over an additive polynomial is already folded by
    // `simplify_fast`, so the rational-normal gate may stay on
    // `HAS_NON_POS_INT_POW` alone.
    assert_simplify_same(&ctx, "1/2*(2*x + 2)", "x + 1");
    assert_simplify_same(&ctx, "x/(x + 1) + 1/(x + 1)", "1");
    // `2/((x-1)(x+1))` is the factored `2/(x^2-1)` and uses fewer ops.
    let e = parse(&ctx, "1/(x - 1) - 1/(x + 1)");
    let out = e.simplify();
    assert!(
        out.n_ops() < e.n_ops(),
        "simplify did not reduce {e} ({} -> {} ops): {out}",
        e.n_ops(),
        out.n_ops()
    );
    for xv in [2.0, 3.0, 7.0] {
        let at = |ex: &Expr| {
            ex.subs(&[(parse(&ctx, "x"), ctx.float(xv))])
                .evalf()
                .unwrap_or_else(|err| panic!("evalf at x={xv}: {err}"))
        };
        let (before, after) = (at(&e), at(&out));
        assert!(
            (before - after).abs() < 1e-9,
            "simplify changed the value at x={xv}: {before} vs {after}"
        );
    }
    // A sum of unrelated fractions must not bloat.
    let flat = parse(&ctx, "1/x + 1/y");
    assert_eq!(flat.simplify().to_infix(), "1/x + 1/y");
}

#[test]
fn simplify_never_bloats_on_random_shapes() {
    let ctx = Context::new();
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    fn gen(ctx: &Context, next: &mut impl FnMut() -> u64, depth: u32) -> Expr {
        match if depth == 0 { next() % 4 } else { next() % 10 } {
            0 => parse(ctx, "x"),
            1 => parse(ctx, "y"),
            2 => parse(ctx, "z"),
            3 => ctx.int((next() % 7) as i64 - 3),
            4 => gen(ctx, next, depth - 1) + gen(ctx, next, depth - 1),
            5 => gen(ctx, next, depth - 1) - gen(ctx, next, depth - 1),
            6 => gen(ctx, next, depth - 1) * gen(ctx, next, depth - 1),
            7 => gen(ctx, next, depth - 1) / (gen(ctx, next, depth - 1).powi(2) + ctx.one()),
            8 => gen(ctx, next, depth - 1).powi(2),
            _ => match next() % 4 {
                0 => gen(ctx, next, depth - 1).sin(),
                1 => gen(ctx, next, depth - 1).cos(),
                2 => gen(ctx, next, depth - 1).exp(),
                _ => (gen(ctx, next, depth - 1).powi(2) + ctx.one()).ln(),
            },
        }
    }
    for _ in 0..3200 {
        let e = gen(&ctx, &mut next, 4);
        let out = e.simplify();
        let before = (e.n_ops(), e.n_trig());
        let after = (out.n_ops(), out.n_trig());
        assert!(
            after <= before,
            "simplify bloated {e} ({before:?} -> {after:?}): {out}"
        );
    }
}

#[test]
fn apart_supports_symbolic_coefficients() {
    let ctx = Context::new();
    let x = parse(&ctx, "x");
    let e = parse(&ctx, "(a*x + 1)/(x*(x + 1))");
    let got = e.apart(&x);
    let expected = parse(&ctx, "(a - 1)/(x + 1) + 1/x");
    assert_eq!(got, expected, "symbolic Heaviside decomposition: {got}");

    let repeated = parse(&ctx, "(a*x^2 + b*x + c)/(x*(x + 1)^2)");
    let res = repeated.apart(&x);
    let residual = (res.clone() - repeated.clone()).together().cancel();
    assert!(
        residual.is_zero() || residual.is_zero_symbolic(),
        "repeated-pole decomposition is wrong: {res} (residual {residual})"
    );

    let distinct = parse(&ctx, "(a*x + b)/((x + p)*(x + q))");
    let res = distinct.apart(&x);
    let residual = (res.clone() - distinct.clone()).together().cancel();
    assert!(
        residual.is_zero() || residual.is_zero_symbolic(),
        "symbolic distinct-factor decomposition is wrong: {res} (residual {residual})"
    );
}

#[test]
fn standalone_fu_combines_angle_addition_forms() {
    let ctx = Context::new();
    let cases = [
        ("sin(x)*cos(y) + cos(x)*sin(y)", "sin(x + y)"),
        ("sin(x)*cos(y) - cos(x)*sin(y)", "sin(x - y)"),
        ("cos(x)*cos(y) - sin(x)*sin(y)", "cos(x + y)"),
        ("cos(x)*cos(y) + sin(x)*sin(y)", "cos(x - y)"),
        // The `sin*sin` term can sort first with a negative relative sign;
        // that orientation used to drop the extra minus.
        ("cos(2*x)*cos(x) - sin(2*x)*sin(x)", "cos(3*x)"),
        ("cos(1)*cos(3) - sin(1)*sin(3)", "cos(4)"),
    ];
    for (input, expected) in cases {
        let got = parse(&ctx, input).fu();
        let expected = parse(&ctx, expected);
        assert!(
            same(&got, &expected),
            "fu({input}) = {got}, expected {expected}"
        );
    }
}

#[test]
fn fu_canonicalizes_odd_even_arguments() {
    let ctx = Context::new();
    let cases = [
        ("sin(y - x)", "-sin(x - y)"),
        ("cos(y - x)", "cos(x - y)"),
        ("tan(y - x)", "-tan(x - y)"),
        ("sinh(y - x)", "-sinh(x - y)"),
        ("cosh(y - x)", "cosh(x - y)"),
        ("sin(x - y) + sin(y - x)", "0"),
        ("sin(x - y)/2 + sin(y - x)/2", "0"),
    ];
    for (input, expected) in cases {
        let got = parse(&ctx, input).fu();
        let expected = parse(&ctx, expected);
        assert_eq!(got, expected, "fu({input}) = {got}");
    }
}

#[test]
fn assumptions_prove_negative_square_is_not_positive() {
    let ctx = Context::new();
    let neg_square = ctx.with_assumptions(Assumptions::REAL, |c| {
        let x = c.symbol("x");
        -(x.powi(2))
    });
    let positive = ctx.with_arena(|a| a.ask(neg_square.raw_id(), Predicate::Positive));
    let nonpositive = ctx.with_arena(|a| a.ask(neg_square.raw_id(), Predicate::NonPositive));
    assert_eq!(positive, Tri::False, "-x^2 must not be positive for real x");
    assert_eq!(nonpositive, Tri::True, "-x^2 must be nonpositive");
}

#[test]
fn expand_trig_is_an_explicit_bounded_transform() {
    let ctx = Context::new();
    assert_eq!(
        parse(&ctx, "sin(2*x)").expand_trig(),
        parse(&ctx, "2*sin(x)*cos(x)")
    );
    assert_eq!(
        parse(&ctx, "cos(x - y)").expand_trig(),
        parse(&ctx, "cos(x)*cos(y) + sin(x)*sin(y)")
    );
    assert_eq!(
        parse(&ctx, "sin(3*x)").expand_trig(),
        parse(&ctx, "3*sin(x) - 4*sin(x)^3")
    );
}

#[test]
fn new_paths_leave_no_scratch_or_base_leaks() {
    let ctx = Context::new();
    let exprs = [
        parse(&ctx, "log(x) + log(y)"),
        parse(&ctx, "sqrt(-1)*sqrt(-1)"),
        parse(&ctx, "1/(x - 1) - 1/(x + 1)"),
        parse(&ctx, "sin(x)*cos(y) + cos(x)*sin(y)"),
        parse(&ctx, "sin(x - y) + sin(y - x)"),
        parse(&ctx, "(a*x^2 + b*x + c)/(x*(x + 1)^2)"),
    ];
    let x = parse(&ctx, "x");
    // Warm-up: one-time constant registration (Fu resolves `pi` while probing
    // cofunction arguments) is not a per-call leak.
    for e in &exprs {
        let _ = e.simplify();
        let _ = e.fu();
        let _ = e.expand_trig();
    }
    let _ = parse(&ctx, "(a*x + 1)/(x*(x + 1))").apart(&x);
    let _ = parse(&ctx, "(a*x^2 + b*x + c)/(x*(x + 1)^2)").apart(&x);

    let (symbols, big) = ctx.with_arena(|a| (a.symbols.len(), a.base_big.len()));
    for e in &exprs {
        let _ = e.simplify();
        let _ = e.fu();
        let _ = e.expand_trig();
    }
    let _ = parse(&ctx, "(a*x + 1)/(x*(x + 1))").apart(&x);
    let _ = parse(&ctx, "(a*x^2 + b*x + c)/(x*(x + 1)^2)").apart(&x);
    ctx.with_arena(|a| {
        assert_eq!(a.scratch_node_count(), 0, "scratch nodes leaked");
        assert_eq!(a.scratch_ext_count(), 0, "scratch extensions leaked");
        assert_eq!(a.symbols.len(), symbols, "base symbols changed");
        assert_eq!(a.base_big.len(), big, "base big values changed");
    });
}
