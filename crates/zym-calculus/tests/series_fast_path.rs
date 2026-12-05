//! Batch S1: exactness and performance of the structural Laurent engine.
//!
//! These tests build the 10-stage symbolic RC ladder from its exact continuant
//! recurrence, then check that the new rational/Laurent path returns the same
//! series as the mathematical expansion while staying in the millisecond
//! range. The hidden-zero cases are the soundness boundary: a false valuation
//! here would silently drop the pole/zero that the caller is looking for.

use std::collections::HashMap;
use std::time::Instant;

use zym_calculus::{leading_term, limit, series, series_terms, Direction};
use zym_core::{Arena, ConstId, ExprId, FunKind, Op, RegionKind, SymbolId};

const BASE: RegionKind = RegionKind::Base;

fn int(arena: &Arena, value: i64) -> ExprId {
    arena.int(BASE, value)
}

fn one(arena: &Arena) -> ExprId {
    int(arena, 1)
}

fn zero(arena: &Arena) -> ExprId {
    int(arena, 0)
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

fn fun(arena: &Arena, kind: FunKind, argument: ExprId) -> ExprId {
    arena.fun(BASE, kind, &[argument])
}

/// The exact symbolic denominator of an `n`-stage RC ladder in `s_expr`.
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

fn ladder_parameters() -> HashMap<String, f64> {
    let mut values = HashMap::new();
    for i in 1..=10 {
        values.insert(format!("R{i}"), 100.0 + 17.0 * i as f64);
        values.insert(format!("C{i}"), 1e-6 * (1.0 + 0.13 * i as f64));
    }
    values
}

/// Evaluates an expression numerically at `(var, x)` and the given symbols.
fn eval(arena: &Arena, expr: ExprId, var: SymbolId, x: f64, values: &HashMap<String, f64>) -> f64 {
    match arena.op(expr) {
        Op::Zero => 0.0,
        Op::Int | Op::Rat => {
            let coefficient = arena.coeff_of(expr).expect("coefficient");
            if let Some(value) = coefficient.as_small_int() {
                value as f64
            } else if let Some((numerator, denominator)) = coefficient.as_small_rat() {
                numerator as f64 / denominator as f64
            } else {
                arena
                    .coeff_to_string(coefficient)
                    .parse::<f64>()
                    .expect("numeric coefficient")
            }
        }
        Op::Sym => {
            let symbol = SymbolId(arena.node(expr).payload);
            if symbol == var {
                x
            } else {
                *values
                    .get(arena.symbols.name(symbol))
                    .unwrap_or_else(|| panic!("no value for {}", arena.symbols.name(symbol)))
            }
        }
        Op::Add => arena
            .children_of(expr)
            .iter()
            .map(|&child| eval(arena, child, var, x, values))
            .sum(),
        Op::Mul => arena
            .children_of(expr)
            .iter()
            .map(|&child| eval(arena, child, var, x, values))
            .product(),
        Op::Pow => {
            let children = arena.children_of(expr);
            let base = eval(arena, children[0], var, x, values);
            let exponent = eval(arena, children[1], var, x, values);
            base.powf(exponent)
        }
        Op::Fun => {
            let argument = eval(arena, arena.children_of(expr)[0], var, x, values);
            match arena.fun_kind(expr) {
                Some(FunKind::Sin) => argument.sin(),
                Some(FunKind::Cos) => argument.cos(),
                Some(FunKind::Exp) => argument.exp(),
                Some(FunKind::Log) => argument.ln(),
                Some(FunKind::Sqrt) => argument.sqrt(),
                other => panic!("unsupported function {other:?}"),
            }
        }
        Op::Ext => match arena.const_id(expr) {
            Some(ConstId::Pi) => std::f64::consts::PI,
            Some(ConstId::E) => std::f64::consts::E,
            other => panic!("unsupported constant {other:?}"),
        },
    }
}

/// Mathematical zero test used by the exactness assertions.
fn is_zero_expr(arena: &Arena, expr: ExprId) -> bool {
    if expr == ExprId::ZERO {
        return true;
    }
    let cancelled = zym_rules::cancel(arena, expr);
    cancelled == ExprId::ZERO || zym_rules::is_zero_symbolic(arena, cancelled) == Some(true)
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, tolerance: f64, label: &str) {
    let error = (actual - expected).abs();
    assert!(
        error <= tolerance,
        "{label}: actual={actual:.17e} expected={expected:.17e} error={error:.3e} > {tolerance:.1e}"
    );
}

#[test]
fn ladder_series_limit_and_speed() {
    let arena = Arena::new(4);
    let (s_sym, s) = sym(&arena, "s");
    let (x_sym, x) = sym(&arena, "x");
    let zero = zero(&arena);
    let infinity = arena.const_in_region(BASE, ConstId::Infinity);

    let denominator = zym_rules::expand(&arena, ladder_denominator(&arena, s, 10));
    let h = div(&arena, one(&arena), denominator);
    let s_inv = powi(&arena, x, -1);
    let denominator_inv = zym_rules::expand(&arena, ladder_denominator(&arena, s_inv, 10));
    let h_inv = div(&arena, one(&arena), denominator_inv);

    let parameters = ladder_parameters();
    let x_value = 1e-18f64;
    let s_value = 1e-4f64;
    let expected_h_inv = eval(&arena, h_inv, x_sym, x_value, &parameters);
    let expected_h = eval(&arena, h, s_sym, s_value, &parameters);

    // Inclusive degree semantics: degree 0 of a valuation-10 series is zero.
    let constant = series_terms(&arena, h_inv, x_sym, zero, 0);
    assert!(is_zero_expr(&arena, constant), "degree 0 must vanish");

    // x^10 / (R1...R10 C1...C10).
    let term10 = series_terms(&arena, h_inv, x_sym, zero, 10);
    let mut factors = Vec::new();
    for i in 1..=10 {
        factors.push(sym(&arena, &format!("R{i}")).1);
        factors.push(sym(&arena, &format!("C{i}")).1);
    }
    let product = mul(&arena, &factors);
    let exact10 = mul(&arena, &[powi(&arena, x, 10), powi(&arena, product, -1)]);
    assert!(
        is_zero_expr(&arena, add(&arena, &[term10, arena.neg(BASE, exact10)])),
        "x^10 coefficient is not 1/(product R_i C_i)"
    );
    let expected10 = eval(&arena, term10, x_sym, x_value, &parameters);
    assert_close(
        expected10,
        expected_h_inv,
        1e-12,
        "x^10 coefficient of the ladder",
    );

    // x^10 and x^11 together; x^12 and above are truncated.
    let term11 = series_terms(&arena, h_inv, x_sym, zero, 11);
    assert_close(
        eval(&arena, term11, x_sym, x_value, &parameters),
        expected_h_inv,
        1e-12,
        "x^10..x^11 of the ladder",
    );

    // Low-frequency Taylor expansion `1 - s*(sum RC) + ...`.
    let taylor = series_terms(&arena, h, s_sym, zero, 3);
    assert_close(
        eval(&arena, taylor, s_sym, s_value, &parameters),
        expected_h,
        1e-12,
        "low-frequency Taylor expansion",
    );

    // Limits at infinity / at zero.
    let limit_inf = limit(&arena, h, s_sym, infinity, Direction::Right);
    assert!(is_zero_expr(&arena, limit_inf), "H(s) -> 0 at infinity");
    let limit_zero = limit(&arena, h_inv, x_sym, zero, Direction::Right);
    assert!(is_zero_expr(&arena, limit_zero), "H(1/x) -> 0 at zero");

    if !cfg!(debug_assertions) {
        let started = Instant::now();
        std::hint::black_box(series(&arena, h_inv, x_sym, zero, 1));
        let order1 = started.elapsed();
        assert!(
            order1.as_millis() < 10,
            "series(H(1/x), 0, 1) took {order1:?}"
        );

        let started = Instant::now();
        std::hint::black_box(series(&arena, h_inv, x_sym, zero, 12));
        let order12 = started.elapsed();
        assert!(
            order12.as_millis() < 10,
            "series(H(1/x), 0, 12) took {order12:?}"
        );

        let started = Instant::now();
        std::hint::black_box(limit(&arena, h, s_sym, infinity, Direction::Right));
        let limit_time = started.elapsed();
        assert!(
            limit_time.as_millis() < 5,
            "limit(H(s), s, +oo) took {limit_time:?}"
        );

        let started = Instant::now();
        std::hint::black_box(limit(&arena, h_inv, x_sym, zero, Direction::Right));
        let limit_zero_time = started.elapsed();
        assert!(
            limit_zero_time.as_millis() < 5,
            "limit(H(1/x), x, 0) took {limit_zero_time:?}"
        );
    }
}

#[test]
fn hidden_zero_leading_coefficients_are_detected() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let (s_sym, s) = sym(&arena, "s");
    let (_, a) = sym(&arena, "a");
    let (_, b) = sym(&arena, "b");
    let (_, c) = sym(&arena, "c");
    let (_, d) = sym(&arena, "d");
    let zero = zero(&arena);

    // `(a + b)^2 - a^2 - 2ab - b^2` is identically zero but not structurally
    // zero: the top bucket must be certified by the exact MPoly probe.
    let hidden = add(
        &arena,
        &[
            powi(&arena, add(&arena, &[a, b]), 2),
            arena.neg(BASE, powi(&arena, a, 2)),
            arena.neg(BASE, mul(&arena, &[int(&arena, 2), a, b])),
            arena.neg(BASE, powi(&arena, b, 2)),
        ],
    );

    let denominator = add(
        &arena,
        &[
            mul(&arena, &[hidden, powi(&arena, x, -10)]),
            mul(&arena, &[c, powi(&arena, x, -9)]),
            d,
        ],
    );
    let h = div(&arena, one(&arena), denominator);

    let degree9 = series_terms(&arena, h, x_sym, zero, 9);
    let expected = mul(&arena, &[powi(&arena, x, 9), powi(&arena, c, -1)]);
    assert!(
        is_zero_expr(&arena, add(&arena, &[degree9, arena.neg(BASE, expected)])),
        "hidden zero at x^-10 was not skipped"
    );

    // Nonlinear hidden zero in a denominator degree: `s^4 / D -> 1/c`.
    let denominator_s = add(
        &arena,
        &[
            mul(&arena, &[hidden, powi(&arena, s, 5)]),
            mul(&arena, &[c, powi(&arena, s, 4)]),
            one(&arena),
        ],
    );
    let ratio = div(&arena, powi(&arena, s, 4), denominator_s);
    let value = limit(
        &arena,
        ratio,
        s_sym,
        arena.const_in_region(BASE, ConstId::Infinity),
        Direction::Right,
    );
    assert!(
        is_zero_expr(
            &arena,
            add(&arena, &[value, arena.neg(BASE, powi(&arena, c, -1))])
        ),
        "nonlinear hidden zero at the leading degree was not skipped"
    );

    // Transcendental hidden zero: `sin(a)^2 + cos(a)^2 - 1`.
    let trig = add(
        &arena,
        &[
            powi(&arena, fun(&arena, FunKind::Sin, a), 2),
            powi(&arena, fun(&arena, FunKind::Cos, a), 2),
            int(&arena, -1),
        ],
    );
    let denominator_trig = add(
        &arena,
        &[
            mul(&arena, &[trig, powi(&arena, s, 3)]),
            powi(&arena, s, 2),
            one(&arena),
        ],
    );
    let ratio_trig = div(&arena, powi(&arena, s, 2), denominator_trig);
    let value_trig = limit(
        &arena,
        ratio_trig,
        s_sym,
        arena.const_in_region(BASE, ConstId::Infinity),
        Direction::Right,
    );
    assert_close(
        eval(
            &arena,
            value_trig,
            s_sym,
            0.0,
            &HashMap::from([("a".into(), 0.371)]),
        ),
        1.0,
        1e-12,
        "transcendental hidden zero",
    );
}

#[test]
fn laurent_and_transcendental_series_do_not_regress() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let zero = zero(&arena);
    let one = one(&arena);
    let values = HashMap::new();

    let reciprocal_sin = div(&arena, one, fun(&arena, FunKind::Sin, x));
    let laurent = series_terms(&arena, reciprocal_sin, x_sym, zero, 4);
    assert_close(
        eval(&arena, laurent, x_sym, 0.1, &values),
        1.0 / 0.1f64.sin(),
        1e-4,
        "1/sin(x) Laurent expansion",
    );

    let exp_over_x2 = div(&arena, fun(&arena, FunKind::Exp, x), powi(&arena, x, 2));
    let exp_laurent = series_terms(&arena, exp_over_x2, x_sym, zero, 4);
    assert_close(
        eval(&arena, exp_laurent, x_sym, 0.1, &values),
        0.1f64.exp() / 0.1f64.powi(2),
        1e-5,
        "exp(x)/x^2 Laurent expansion",
    );

    let exp_sin = fun(&arena, FunKind::Exp, fun(&arena, FunKind::Sin, x));
    let exp_sin_series = series_terms(&arena, exp_sin, x_sym, zero, 8);
    assert_close(
        eval(&arena, exp_sin_series, x_sym, 0.3, &values),
        0.3f64.sin().exp(),
        1e-8,
        "exp(sin(x)) Taylor expansion",
    );

    let sqrt = fun(&arena, FunKind::Sqrt, add(&arena, &[one, x]));
    let sqrt_series = series_terms(&arena, sqrt, x_sym, zero, 8);
    assert_close(
        eval(&arena, sqrt_series, x_sym, 0.3, &values),
        1.3f64.sqrt(),
        1e-6,
        "sqrt(1+x) expansion",
    );

    let log = fun(&arena, FunKind::Log, add(&arena, &[one, x]));
    let log_series = series_terms(&arena, log, x_sym, zero, 8);
    assert_close(
        eval(&arena, log_series, x_sym, 0.3, &values),
        1.3f64.ln(),
        1e-5,
        "log(1+x) expansion",
    );

    // Non-zero expansion points keep using the general branch.
    let at_one = series_terms(&arena, exp_sin, x_sym, one, 6);
    assert_close(
        eval(&arena, at_one, x_sym, 1.01, &values),
        1.01f64.sin().exp(),
        1e-9,
        "exp(sin(x)) at x=1",
    );
    let pi_over_two = arena.const_in_region(BASE, ConstId::Pi);
    let half_pi = mul(&arena, &[pi_over_two, powi(&arena, int(&arena, 2), -1)]);
    let at_half_pi = series_terms(&arena, exp_sin, x_sym, half_pi, 6);
    let point = std::f64::consts::FRAC_PI_2 + 0.01;
    assert_close(
        eval(&arena, at_half_pi, x_sym, point, &values),
        point.sin().exp(),
        1e-8,
        "exp(sin(x)) at pi/2",
    );
}

#[test]
fn shared_dag_series_is_memoized() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let zero = zero(&arena);
    let mut p = add(&arena, &[one(&arena), x]);
    for _ in 0..12 {
        p = add(&arena, &[mul(&arena, &[p, p]), x]);
    }

    let started = Instant::now();
    let terms = series_terms(&arena, p, x_sym, zero, 6);
    std::hint::black_box(&terms);
    let elapsed = started.elapsed();
    if !cfg!(debug_assertions) {
        assert!(elapsed.as_millis() < 2, "p_12 series took {elapsed:?}");
    }

    // The depth-12 coefficients overflow binary64, so verify the exact low
    // terms on a depth-6 instance and only the constant term here.
    let mut q = add(&arena, &[one(&arena), x]);
    for _ in 0..6 {
        q = add(&arena, &[mul(&arena, &[q, q]), x]);
    }
    let q_terms = series_terms(&arena, q, x_sym, zero, 6);
    assert_close(
        eval(&arena, q_terms, x_sym, 1e-6, &HashMap::new()),
        eval(&arena, q, x_sym, 1e-6, &HashMap::new()),
        1e-12,
        "shared-DAG polynomial expansion",
    );

    // `leading_term` reaches the same structural path.
    let (coefficient, exponent) =
        leading_term(&arena, p, x_sym, zero, Direction::Right).expect("leading");
    assert_eq!(exponent.to_i64(&arena.base_big), Some(0));
    assert!(is_zero_expr(
        &arena,
        add(&arena, &[coefficient, arena.neg(BASE, one(&arena))])
    ));
}

#[test]
fn mixed_calls_leave_no_scratch_or_bigval_leak() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let zero = zero(&arena);
    let infinity = arena.const_in_region(BASE, ConstId::Infinity);
    let expression = div(
        &arena,
        add(&arena, &[x, one(&arena)]),
        add(&arena, &[powi(&arena, x, 2), one(&arena)]),
    );
    let transcendental = fun(&arena, FunKind::Exp, fun(&arena, FunKind::Sin, x));
    let base_big_before = arena.base_big.len();
    let symbols_before = arena.symbols.len();

    for i in 0..200 {
        std::hint::black_box(series(&arena, expression, x_sym, zero, 6));
        std::hint::black_box(series_terms(&arena, transcendental, x_sym, zero, 6));
        std::hint::black_box(leading_term(
            &arena,
            expression,
            x_sym,
            zero,
            Direction::Right,
        ));
        std::hint::black_box(limit(&arena, expression, x_sym, infinity, Direction::Right));
        if i % 2 == 0 {
            std::hint::black_box(limit(&arena, transcendental, x_sym, zero, Direction::Right));
        }
    }

    assert_eq!(
        arena.base_big.len(),
        base_big_before,
        "public entry points appended BigVals"
    );
    assert_eq!(
        arena.symbols.len(),
        symbols_before,
        "public entry points interned base symbols"
    );
    assert_eq!(arena.scratch_node_count(), 0, "scratch nodes leaked");
    assert_eq!(arena.scratch_ext_count(), 0, "scratch extensions leaked");
}

/// Whether the expression tree contains an `O(...)` node.
fn contains_order(arena: &Arena, root: ExprId) -> bool {
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if arena
            .ext_of(id)
            .map(|ext| ext.kind == zym_core::ExtKind::Order)
            .unwrap_or(false)
        {
            return true;
        }
        stack.extend(arena.children_of(id).iter().copied());
    }
    false
}

#[test]
fn order_terms_only_on_taylor_series() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let zero = zero(&arena);

    // A pole at the expansion point is Laurent: no `O(t^N)` remainder.
    let pole = div(&arena, one(&arena), x);
    let laurent = series(&arena, pole, x_sym, zero, 2);
    assert!(
        !contains_order(&arena, laurent),
        "Laurent series grew an O term"
    );

    // A branch point is Puiseux: also no order term.
    let branch = fun(&arena, FunKind::Sqrt, x);
    let puiseux = series(&arena, branch, x_sym, zero, 2);
    assert!(
        !contains_order(&arena, puiseux),
        "Puiseux series grew an O term"
    );

    // A Taylor series keeps the inclusive-order contract.
    let taylor = series(
        &arena,
        div(&arena, one(&arena), add(&arena, &[one(&arena), x])),
        x_sym,
        zero,
        2,
    );
    assert!(
        contains_order(&arena, taylor),
        "Taylor series lost its O term"
    );
}

#[test]
fn flat_extreme_hidden_zero_steps_to_the_next_exponent() {
    let arena = Arena::new(4);
    let (x_sym, x) = sym(&arena, "x");
    let (_, a) = sym(&arena, "a");
    let (_, b) = sym(&arena, "b");
    let (_, c) = sym(&arena, "c");
    let zero = zero(&arena);

    // Two flat terms cancel at x^-10: the single-bucket streamer must not
    // report valuation -10 with a zero leading coefficient.
    let cancelled = add(
        &arena,
        &[
            mul(&arena, &[a, powi(&arena, x, -10)]),
            arena.neg(BASE, mul(&arena, &[a, powi(&arena, x, -10)])),
            mul(&arena, &[c, powi(&arena, x, -9)]),
            one(&arena),
        ],
    );
    let h = div(&arena, one(&arena), cancelled);
    let degree9 = series_terms(&arena, h, x_sym, zero, 9);
    let expected = mul(&arena, &[powi(&arena, x, 9), powi(&arena, c, -1)]);
    assert!(
        is_zero_expr(&arena, add(&arena, &[degree9, arena.neg(BASE, expected)])),
        "flat hidden zero at the extreme exponent was not skipped"
    );

    // The nested form from the specification falls back to the generic
    // engine and must give the same answer.
    let ab = add(&arena, &[a, b]);
    let hidden = add(&arena, &[ab, arena.neg(BASE, ab)]);
    let nested = add(
        &arena,
        &[
            mul(&arena, &[hidden, powi(&arena, x, -10)]),
            mul(&arena, &[c, powi(&arena, x, -9)]),
            one(&arena),
        ],
    );
    let nested_h = div(&arena, one(&arena), nested);
    let nested_degree9 = series_terms(&arena, nested_h, x_sym, zero, 9);
    assert!(
        is_zero_expr(
            &arena,
            add(&arena, &[nested_degree9, arena.neg(BASE, expected)])
        ),
        "nested hidden zero was not skipped"
    );
}

#[test]
fn mixed_flat_and_nested_add_falls_back_exactly() {
    let arena = Arena::new(4);
    let (s_sym, s) = sym(&arena, "s");
    let (_, r1) = sym(&arena, "R1");
    let (_, c1) = sym(&arena, "C1");
    let (_, r2) = sym(&arena, "R2");
    let (_, c2) = sym(&arena, "C2");
    let zero = zero(&arena);

    // A nested product of sums next to flat monomials: the flat streamer
    // must decline and the fused bound path must produce the same series.
    let nested = powi(
        &arena,
        add(&arena, &[one(&arena), mul(&arena, &[s, r1, c1])]),
        2,
    );
    let denominator = add(&arena, &[nested, mul(&arena, &[s, r2, c2]), one(&arena)]);
    let h = div(&arena, one(&arena), denominator);
    let truncated = series_terms(&arena, h, s_sym, zero, 3);

    let parameters = HashMap::from([
        ("R1".to_string(), 120.0),
        ("C1".to_string(), 2.2e-6),
        ("R2".to_string(), 340.0),
        ("C2".to_string(), 0.7e-6),
    ]);
    let s_value = 1e-3;
    let expected = eval(&arena, h, s_sym, s_value, &parameters);
    let actual = eval(&arena, truncated, s_sym, s_value, &parameters);
    assert_close(actual, expected, 1e-12, "mixed flat/nested expansion");

    // Exactly zero at the constant term is also covered by the same path.
    let constant = series_terms(&arena, h, s_sym, zero, 0);
    assert!(!is_zero_expr(&arena, constant));
}
