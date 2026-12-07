//! Batch O3 regressions: limit continuity/squeeze/log-normalisation,
//! polynomial-geometric and zeta/eta summation, rational-power integration,
//! palindromic-quartic denominators, Euler Beta/Gamma kernels, and the
//! no-symbol-growth contract for repeated calls.

use zym::mp::{dps_to_prec, BigFloat};
use zym::{Context, Expr, LimitDir};

fn parse(ctx: &Context, text: &str) -> Expr {
    ctx.parse(text)
        .unwrap_or_else(|e| panic!("parse `{text}`: {e}"))
}

/// Structural or exact-zero equality.
fn same(a: &Expr, b: &Expr) -> bool {
    if a == b {
        return true;
    }
    let diff = a.clone() - b.clone();
    diff.is_zero() || diff.is_zero_symbolic()
}

fn assert_limit(ctx: &Context, expr: &str, var: &str, point: &str, expected: &str) {
    let e = parse(ctx, expr);
    let v = parse(ctx, var);
    let p = parse(ctx, point);
    let expected = parse(ctx, expected);
    let got = e.limit(&v, &p, LimitDir::Both);
    assert!(
        same(&got, &expected),
        "limit({expr}, {var} -> {point}) = {got}, expected {expected}"
    );
}

fn assert_sum(ctx: &Context, expr: &str, var: &str, lo: &str, hi: &str, expected: &str) {
    let e = parse(ctx, expr);
    let v = parse(ctx, var);
    let l = parse(ctx, lo);
    let h = parse(ctx, hi);
    let expected = parse(ctx, expected);
    let got = e.summation(&v, &l, &h);
    assert!(
        same(&got, &expected),
        "sum({expr}, {var}={lo}..{hi}) = {got}, expected {expected}"
    );
}

/// Real arbitrary-precision value of a constant expression.
fn mp_real(expr: &Expr, dps: u32) -> BigFloat {
    let evaluated = expr.evalf_mp(dps.max(1));
    let (re, im) = evaluated.as_real_imag();
    let prec = dps_to_prec(dps.max(1)) + 64;
    let re_value = re
        .context()
        .with_arena(|arena| arena.bigfloat_of(re.raw_id()).cloned())
        .unwrap_or_else(|| BigFloat::zero(prec))
        .with_prec(prec);
    let im_value = im
        .context()
        .with_arena(|arena| arena.bigfloat_of(im.raw_id()).cloned())
        .unwrap_or_else(|| BigFloat::zero(prec))
        .with_prec(prec);
    let tolerance = BigFloat::parse_decimal("1e-30", prec).expect("tolerance");
    assert!(
        im_value.abs().cmp(&tolerance).is_le(),
        "expected a real value, got imaginary part {}",
        im_value.to_decimal_string(20)
    );
    re_value
}

fn assert_mp_close(expr: &Expr, truth: &str, dps: u32) {
    let prec = dps_to_prec(dps.max(1)) + 128;
    let value = mp_real(expr, dps);
    let expected = BigFloat::parse_decimal(truth, prec).expect("truth literal");
    let relative = value.sub(&expected, prec).abs().div(&expected.abs(), prec);
    let tolerance = BigFloat::parse_decimal("1e-9", prec).expect("tolerance");
    assert!(
        relative.cmp(&tolerance).is_le(),
        "value {} vs {truth}: relative error {}",
        value.to_decimal_string(dps),
        relative.to_decimal_string(30)
    );
}

#[test]
fn limit_closed_forms() {
    let ctx = Context::new();
    // Continuous composition and exact constant folding.
    assert_limit(&ctx, "(sqrt(4+x)-2)/x", "x", "0", "1/4");
    assert_limit(&ctx, "asin(sin(x)/x)", "x", "0", "pi/2");
    // Bounded oscillation times a vanishing factor.
    assert_limit(&ctx, "sin(x)/x", "x", "oo", "0");
    // 1^oo and the exponential-logarithm normalisation.
    assert_limit(&ctx, "((1+x)^(1/x)-E)/x", "x", "0", "-E/2");
    assert_limit(&ctx, "1+(1+1/x)^x", "x", "oo", "1 + E");
    // log of a dominant exponential and polynomial-log leading terms.
    assert_limit(&ctx, "x-log(1+exp(x))", "x", "oo", "0");
    assert_limit(
        &ctx,
        "(-x^3*log(x)^3+(x-1)*(x+1)^2*log(x+1)^3)/(x^2*log(x)^3)",
        "x",
        "oo",
        "1",
    );
}

#[test]
fn sum_closed_forms() {
    let ctx = Context::new();
    assert_sum(&ctx, "1/n^2", "n", "1", "oo", "pi^2/6");
    assert_sum(&ctx, "1/n^4", "n", "1", "oo", "pi^4/90");
    assert_sum(&ctx, "3^(-n)", "n", "4", "oo", "1/54");
    assert_sum(&ctx, "k/(2^k)", "k", "0", "oo", "2");
    assert_sum(&ctx, "k^2/2^k", "k", "0", "oo", "6");
    assert_sum(&ctx, "k^3/2^k", "k", "0", "oo", "26");
    assert_sum(&ctx, "(-1)^k/(2*k+1)", "k", "0", "oo", "pi/4");
    assert_sum(&ctx, "1/k^2", "k", "1", "10", "1968329/1270080");
    // Finite symbolic geometric tail: verify at a concrete upper bound.
    let expr = parse(&ctx, "2^(-k)");
    let var = parse(&ctx, "k");
    let lo = parse(&ctx, "0");
    let hi = parse(&ctx, "n");
    let symbolic = expr.summation(&var, &lo, &hi);
    let n = parse(&ctx, "n");
    let seven = parse(&ctx, "7");
    let value = symbolic.subs(&[(n, seven)]);
    let target = parse(&ctx, "2 - 1/2^7");
    assert!(same(&value, &target), "2^(-k) sum at n=7 = {value}");
}

#[test]
fn factorial_taylor_series() {
    let ctx = Context::new();
    let k = parse(&ctx, "k");
    let zero = parse(&ctx, "0");
    let inf = parse(&ctx, "oo");
    // Gosper has no polynomial antidifference for 1/k!; these are the direct
    // Taylor recognitions.
    let cases = [
        ("x^k/factorial(k)", "0", "exp(x)"),
        ("2^k/factorial(k)", "0", "exp(2)"),
        ("(-1)^k/factorial(k)", "0", "exp(-1)"),
        ("x^(2*k)/factorial(2*k)", "0", "cosh(x)"),
        ("(-1)^k*x^(2*k)/factorial(2*k)", "0", "cos(x)"),
        ("x^(2*k+1)/factorial(2*k+1)", "0", "sinh(x)"),
        ("(-1)^k*x^(2*k+1)/factorial(2*k+1)", "0", "sin(x)"),
        ("(-1)^k/factorial(2*k)", "0", "cos(1)"),
        ("(-1)^k/factorial(2*k+1)", "0", "sin(1)"),
        ("x^k/factorial(k)", "1", "exp(x) - 1"),
        ("(-1)^k/factorial(2*k)", "1", "cos(1) - 1"),
    ];
    for (expr, lo, expected) in cases {
        let e = parse(&ctx, expr);
        let l = parse(&ctx, lo);
        let got = e.summation(&k, &l, &inf);
        let expected = parse(&ctx, expected);
        assert!(
            same(&got, &expected),
            "sum({expr}, k={lo}..oo) = {got}, expected {expected}"
        );
    }
    // The symbolic identity holds numerically away from the origin as well.
    let got = parse(&ctx, "x^(2*k)/factorial(2*k)").summation(&k, &zero, &inf);
    let x = parse(&ctx, "x");
    let point = parse(&ctx, "0.7");
    let at = got.subs(&[(x, point)]);
    let expected = parse(&ctx, "cosh(0.7)");
    let diff = at - expected;
    assert!(diff.abs().evalf().unwrap() < 1e-12, "cosh series mismatch");
}

#[test]
fn shifted_and_scaled_series() {
    let ctx = Context::new();
    let k = parse(&ctx, "k");
    let zero = parse(&ctx, "0");
    let inf = parse(&ctx, "oo");
    // sum (-1)^k/(k+2), k = 0..oo = 1 - log(2).
    let a = parse(&ctx, "(-1)^k/(k+2)").summation(&k, &zero, &inf);
    assert_mp_close(
        &a,
        "0.30685281944005469058276787854182343192449986563971",
        40,
    );
    // sum 1/(2k+2)^2, k = 0..oo = zeta(2)/4.
    let b = parse(&ctx, "1/(2*k+2)^2").summation(&k, &zero, &inf);
    assert_mp_close(
        &b,
        "0.41123351671205660911810379166150629730473747530161",
        40,
    );
}

#[test]
fn odd_zeta_and_dirichlet_eta_special_values() {
    let ctx = Context::new();
    let var = parse(&ctx, "n");
    let lo = parse(&ctx, "1");
    let inf = parse(&ctx, "oo");
    let zeta3 = parse(&ctx, "1/n^3").summation(&var, &lo, &inf);
    assert_mp_close(
        &zeta3,
        "1.2020569031595942853997381615114499907649862923405",
        40,
    );
    let eta2 = parse(&ctx, "(-1)^(k+1)/k^2").summation(
        &parse(&ctx, "k"),
        &parse(&ctx, "1"),
        &parse(&ctx, "oo"),
    );
    assert_mp_close(
        &eta2,
        "0.8224670334241132182362075833230125946094749506034",
        40,
    );
}

#[test]
fn integrate_closed_forms() {
    let ctx = Context::new();
    let x = parse(&ctx, "x");
    // Generalized rational-power integration by parts.
    let antiderivative = parse(&ctx, "x^(4/3)*log(x)").integrate(&x);
    let expected = parse(&ctx, "3*x^(7/3)*log(x)/7 - 9*x^(7/3)/49");
    assert!(same(&antiderivative, &expected), "got {antiderivative}");
    // Rational-quadratic, tangent, rational power, quintic and Beta kernels.
    let cases = [
        (
            "1/(1+x^4)",
            "0",
            "1",
            "0.8669729873399110375739951638828707136522",
        ),
        (
            "tan(x)",
            "0",
            "pi/4",
            "0.3465735902799726547086160607290882840378",
        ),
        (
            "x^(4/3)*log(x)",
            "0",
            "1",
            "-0.183673469387755102040816326530612244898",
        ),
        (
            "1/(x^5+1)",
            "2",
            "4",
            "0.01443610888867404530189106465699693777877",
        ),
        (
            "sqrt(1-x^3)",
            "0",
            "1",
            "0.8413092631952725567050114474301764812778",
        ),
        (
            "1/sqrt(1-x^3)",
            "0",
            "1",
            "1.402182105325454261175019079050294135463",
        ),
    ];
    for (expr, lo, hi, truth) in cases {
        let f = parse(&ctx, expr);
        let l = parse(&ctx, lo);
        let h = parse(&ctx, hi);
        let got = f.integrate_definite(&x, &l, &h);
        assert_mp_close(&got, truth, 40);
    }
}

#[test]
fn gamma_special_values_are_accurate_at_40_dps() {
    let ctx = Context::new();
    let prec = dps_to_prec(40) + 32;
    for (text, truth) in [
        (
            "gamma(1/3)",
            "2.6789385347077476336556929409746776441286893779573011009504283275904176101677438",
        ),
        (
            "gamma(5/6)",
            "1.128787029908125961260901090258842013326787441664755451752083514333770510987504",
        ),
    ] {
        let value = mp_real(&parse(&ctx, text), 40);
        let expected = BigFloat::parse_decimal(truth, prec).unwrap();
        let relative = value.sub(&expected, prec).abs().div(&expected.abs(), prec);
        let tolerance = BigFloat::parse_decimal("1e-40", prec).unwrap();
        assert!(
            relative.cmp(&tolerance).is_le(),
            "{text}: relative error {}",
            relative.to_decimal_string(45)
        );
    }
}

#[test]
fn repeated_calls_do_not_leak_or_grow_symbols() {
    let ctx = Context::new();
    let x = parse(&ctx, "x");
    let n = parse(&ctx, "n");
    let z = parse(&ctx, "0");
    let one = parse(&ctx, "1");
    let inf = parse(&ctx, "oo");
    let exprs = [
        parse(&ctx, "((1+x)^(1/x)-E)/x"),
        parse(&ctx, "sin(x)/x"),
        parse(&ctx, "x-log(1+exp(x))"),
    ];
    let sums = [
        parse(&ctx, "1/n^2"),
        parse(&ctx, "k^3/2^k"),
        parse(&ctx, "(-1)^k/(2*k+1)"),
        parse(&ctx, "x^k/factorial(k)"),
        parse(&ctx, "(-1)^k/factorial(2*k)"),
    ];
    let integrals = [
        parse(&ctx, "x^(4/3)*log(x)"),
        parse(&ctx, "1/(x^5+1)"),
        parse(&ctx, "sqrt(1-x^3)"),
    ];
    let (symbols, big) = ctx.with_arena(|a| (a.symbols.len(), a.base_big.len()));
    for _ in 0..40 {
        for e in &exprs {
            let _ = e.limit(&x, &z, LimitDir::Both);
        }
        for e in &exprs[1..] {
            let _ = e.limit(&x, &inf, LimitDir::Both);
        }
        for e in &sums {
            let var = parse(&ctx, "k");
            let _ = e.summation(&var, &z, &inf);
        }
        let _ = integrals[0].integrate(&x);
        for e in &integrals[1..] {
            let _ = e.integrate_definite(&x, &z, &one);
        }
        let _ = parse(&ctx, "1/n^2").summation(&n, &one, &inf);
        ctx.with_arena(|a| {
            assert_eq!(a.scratch_node_count(), 0, "scratch nodes leaked");
            assert_eq!(a.scratch_ext_count(), 0, "scratch extensions leaked");
            assert_eq!(a.symbols.len(), symbols, "symbol table grew");
            assert_eq!(a.base_big.len(), big, "base big values grew");
        });
    }
}
