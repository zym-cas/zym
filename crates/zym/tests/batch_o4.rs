//! Batch O4 regressions: gated multi-pass `simplify` (rational cancellation,
//! powsimp, exp-hyperbolic), the tangent-addition Fu fast path, and the
//! no-inflation contract.

use zym::Context;

fn parse(ctx: &Context, text: &str) -> zym::Expr {
    ctx.parse(text)
        .unwrap_or_else(|e| panic!("parse `{text}`: {e}"))
}

fn same(a: &zym::Expr, b: &zym::Expr) -> bool {
    if a == b {
        return true;
    }
    let diff = a.clone() - b.clone();
    diff.is_zero() || diff.is_zero_symbolic()
}

fn assert_simplify(ctx: &Context, input: &str, expected: &str, max_ops: u16) {
    let e = parse(ctx, input);
    let out = e.simplify();
    assert!(
        out.n_ops() <= max_ops,
        "simplify({input}) = {out} ({} ops), expected <= {max_ops} ops",
        out.n_ops()
    );
    assert!(
        out.n_ops() <= e.n_ops(),
        "simplify inflated {input}: {} -> {} ops",
        e.n_ops(),
        out.n_ops()
    );
    let expected = parse(ctx, expected);
    assert!(
        same(&out, &expected),
        "simplify({input}) = {out}, expected {expected}"
    );
}

#[test]
fn simplify_cancels_rational_functions() {
    let ctx = Context::new();
    let cases = [
        ("(x^3 - 3*x^2*y + 3*x*y^2 - y^3)/(x - y)^2", "x - y", 1),
        ("(x^3 - 6*x^2 + 11*x - 6)/(x^2 - 3*x + 2)", "x - 3", 1),
        ("(a*x + b*x + a*y + b*y)/(a + b)", "x + y", 1),
        ("(x^3 + 2*x^2 + x)/(x^2 + x)", "x + 1", 1),
        ("(x^2 - 1)/(x - 1)", "x + 1", 1),
        ("(x^6 - x^4)/(x^4 - x^2)", "x^2", 1),
        ("(x*y + x + y + 1)/(x + 1)", "y + 1", 1),
        ("(x^2 + 2*x*y + y^2)/(x + y)", "x + y", 1),
        ("-x-y-(x+y)^(-1)*y^2+(x+y)^(-1)*x^2", "-2*y", 2),
        ("1/(sqrt(5)/2 + 1/2 - (sqrt(5)/2 + 1/2)^2)", "-1", 1),
    ];
    for (input, expected, max_ops) in cases {
        assert_simplify(&ctx, input, expected, max_ops);
    }
}

#[test]
fn simplify_folds_powers_and_hyperbolics() {
    let ctx = Context::new();
    assert_simplify(&ctx, "2^x/2^(x + 1)", "1/2", 1);
    assert_simplify(
        &ctx,
        "(2*exp(x) - 2*exp(-x))/(exp(x) + exp(-x))",
        "2*tanh(x)",
        2,
    );
}

#[test]
fn fu_tangent_addition_is_a_fast_identity() {
    let ctx = Context::new();
    let cases = [
        ("(tan(a) + tan(b))/(tan(a)*tan(b) - 1)", "-tan(a + b)", 3),
        ("(-tan(a) - tan(b))/(tan(a)*tan(b) - 1)", "tan(a + b)", 2),
        ("(tan(a) + tan(b))/(1 - tan(a)*tan(b))", "tan(a + b)", 2),
        ("(tan(a) - tan(b))/(1 + tan(a)*tan(b))", "tan(a - b)", 2),
    ];
    for (input, expected, max_ops) in cases {
        let e = parse(&ctx, input);
        let out = e.fu();
        assert!(
            out.n_ops() <= max_ops,
            "fu({input}) = {out} ({} ops)",
            out.n_ops()
        );
        let expected = parse(&ctx, expected);
        assert!(
            same(&out, &expected),
            "fu({input}) = {out}, expected {expected}"
        );
    }
}

#[test]
fn simplify_never_inflates_random_shapes() {
    let ctx = Context::new();
    for text in [
        "sin(x)^2 + cos(x)^2",
        "(x + 1)^3",
        "sqrt(8)/2*x",
        "exp(x)*exp(-x)",
        "log(x) + log(2)",
        "sinh(x)/cosh(x)",
        "(x^2 - 1)/(x - 1) + 1",
        "tan(x + y) - tan(x)/(1 - tan(x)*tan(y))",
    ] {
        let e = parse(&ctx, text);
        let out = e.simplify();
        assert!(
            out.n_ops() <= e.n_ops(),
            "simplify inflated {text}: {} -> {} ops ({out})",
            e.n_ops(),
            out.n_ops()
        );
    }
}

#[test]
fn quartic_roots_use_the_canonical_imaginary_unit() {
    let ctx = Context::new();
    let x = parse(&ctx, "x");
    let roots = parse(&ctx, "x^4 - 1").roots_with_multiplicity(&x);
    let i = parse(&ctx, "I");
    let neg_i = parse(&ctx, "-I");
    assert!(
        roots.iter().any(|(root, _)| *root == i),
        "missing root I in {roots:?}"
    );
    assert!(
        roots.iter().any(|(root, _)| *root == neg_i),
        "missing root -I in {roots:?}"
    );
}
