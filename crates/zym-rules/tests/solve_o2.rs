//! Batch O2 regressions: composite shells, symbolic/algebraic closed forms,
//! transcendental polynomialisation, radical/domain validation and the
//! zero-leak/symbol-growth contract.

use zym_core::{Arena, ExprId, FunKind, RegionKind, SymbolId};
use zym_rules::{free_symbols, roots_with_multiplicity, solve_expr, subs};

fn b() -> RegionKind {
    RegionKind::Base
}

struct Fx {
    arena: Arena,
}

impl Fx {
    fn new() -> Self {
        Self {
            arena: Arena::new(8),
        }
    }

    fn int(&self, v: i64) -> ExprId {
        self.arena.int(b(), v)
    }

    fn sym(&self, name: &str) -> (SymbolId, ExprId) {
        let s = self.arena.symbol(name);
        (s, self.arena.intern_sym(b(), s))
    }

    fn add(&self, xs: &[ExprId]) -> ExprId {
        self.arena.add(b(), xs)
    }

    fn mul(&self, xs: &[ExprId]) -> ExprId {
        self.arena.mul(b(), xs)
    }

    fn pow(&self, base: ExprId, exp: ExprId) -> ExprId {
        self.arena.pow(b(), base, exp)
    }

    fn fun(&self, kind: FunKind, arg: ExprId) -> ExprId {
        self.arena.fun(b(), kind, &[arg])
    }

    fn div(&self, num: ExprId, den: ExprId) -> ExprId {
        self.mul(&[num, self.pow(den, self.int(-1))])
    }
}

fn complex_value(arena: &Arena, expr: ExprId) -> Option<[f64; 2]> {
    let program =
        zym_jit::ir::compile(arena, &[], &[expr], zym_jit::ir::CompileConfig::default()).ok()?;
    let mut out = [[0.0f64; 2]];
    let mut scratch = vec![[0.0f64; 2]; program.scratch_len()];
    zym_jit::interp::eval_complex(&program, &[], &mut out, &mut scratch).ok()?;
    Some(out[0])
}

/// Every returned root must make the original expression vanish numerically.
fn assert_root_residuals(fx: &Fx, expr: ExprId, var: SymbolId, roots: &[ExprId]) {
    for &root in roots {
        let residual = subs(&fx.arena, expr, &[(var, root)]);
        if !free_symbols(&fx.arena, residual).is_empty() {
            continue;
        }
        let value = complex_value(&fx.arena, residual).unwrap_or_else(|| {
            panic!("root {root:?} residual is not numerically evaluable");
        });
        let magnitude = (value[0] * value[0] + value[1] * value[1]).sqrt();
        assert!(
            magnitude <= 1e-6,
            "root {root:?} residual magnitude {magnitude} for {expr:?}"
        );
    }
}

fn solve_count(fx: &Fx, expr: ExprId, var: SymbolId) -> Vec<ExprId> {
    let roots = solve_expr(&fx.arena, expr, var);
    assert_root_residuals(fx, expr, var, &roots);
    roots
}

#[test]
fn composite_cubic_shell_does_not_expand() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let sqrt2 = fx.fun(FunKind::Sqrt, fx.int(2));
    let inner = fx.add(&[xe, sqrt2]);
    let expr = fx.add(&[fx.pow(inner, fx.int(3)), fx.int(-7)]);
    let roots = solve_count(&fx, expr, x);
    assert_eq!(roots.len(), 3);
    // The shell keeps the algebraic constant out of an expanded Cardano form.
    assert!(roots.iter().all(|&r| fx.arena.count_ops(r) < 64));
}

#[test]
fn binomial_and_symbolic_coefficient_roots_are_complete() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let (_, y) = fx.sym("y");
    let cube = fx.add(&[fx.pow(xe, fx.int(3)), fx.mul(&[fx.int(-1), y])]);
    assert_eq!(solve_count(&fx, cube, x).len(), 3);

    let (_, a) = fx.sym("a");
    let shifted = fx.pow(fx.add(&[a, fx.int(1)]), fx.int(5));
    let expr = fx.add(&[fx.mul(&[a, fx.pow(xe, fx.int(3))]), shifted]);
    assert_eq!(solve_count(&fx, expr, x).len(), 3);

    let even = fx.add(&[
        fx.mul(&[fx.pow(xe, fx.int(4)), fx.int(1)]),
        fx.pow(xe, fx.int(2)),
        fx.int(1),
    ]);
    assert_eq!(solve_count(&fx, even, x).len(), 4);
}

#[test]
fn algebraic_coefficient_factorisation_uses_the_quadratic_field() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let sqrt2 = fx.fun(FunKind::Sqrt, fx.int(2));
    // (x + 1 + 2s)(x - 1 + 2s)(x - 2 + 2s) with s = sqrt(2).
    let expr = fx.add(&[
        fx.pow(xe, fx.int(3)),
        fx.mul(&[
            fx.add(&[fx.mul(&[fx.int(6), sqrt2]), fx.int(-2)]),
            fx.pow(xe, fx.int(2)),
        ]),
        fx.mul(&[fx.add(&[fx.int(23), fx.mul(&[fx.int(-8), sqrt2])]), xe]),
        fx.add(&[fx.mul(&[fx.int(14), sqrt2]), fx.int(-14)]),
    ]);
    let roots = solve_count(&fx, expr, x);
    assert_eq!(roots.len(), 3);
    assert!(roots.iter().all(|&r| fx.arena.count_ops(r) < 32));
}

#[test]
fn transcendental_inversions_and_domains_are_exact() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    // atan(x) - 1 -> tan(1)
    let atan = fx.fun(FunKind::Atan, xe);
    assert_eq!(solve_count(&fx, fx.add(&[atan, fx.int(-1)]), x).len(), 1);

    // x*log(x-1): roots 0 and 2, no rejected positive-domain artifact.
    let log = fx.fun(FunKind::Log, fx.add(&[xe, fx.int(-1)]));
    let roots = solve_count(&fx, fx.mul(&[xe, log]), x);
    assert_eq!(roots.len(), 2);

    // log(x-3)+log(x+3): only +sqrt(10), the negative branch is outside the
    // principal log domain of the original equation.
    let expr = fx.add(&[
        fx.fun(FunKind::Log, fx.add(&[xe, fx.int(-3)])),
        fx.fun(FunKind::Log, fx.add(&[xe, fx.int(3)])),
    ]);
    let roots = solve_count(&fx, expr, x);
    assert_eq!(roots.len(), 1);
    let value = complex_value(&fx.arena, roots[0]).expect("sqrt(10)");
    assert!((value[0] - 10f64.sqrt()).abs() < 1e-9);
}

#[test]
fn exponential_and_hyperbolic_polynomialisation() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let two_x = fx.pow(fx.int(2), xe);
    let four_x = fx.pow(fx.int(4), xe);
    let expr = fx.add(&[two_x, four_x]);
    assert_eq!(solve_count(&fx, expr, x).len(), 1);

    let sinh = fx.fun(FunKind::Sinh, xe);
    let tanh = fx.fun(FunKind::Tanh, xe);
    assert_eq!(solve_count(&fx, fx.add(&[sinh, tanh]), x).len(), 2);

    let lo = fx.fun(FunKind::Tanh, fx.add(&[xe, fx.int(-1)]));
    let hi = fx.fun(FunKind::Tanh, fx.add(&[xe, fx.int(1)]));
    let expr = fx.add(&[fx.mul(&[lo, hi]), fx.int(1)]);
    assert_eq!(solve_count(&fx, expr, x).len(), 4);
}

#[test]
fn radical_and_variable_exponent_equations_are_validated() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    // x + sqrt(x) - 2 -> only 1 (4 is extraneous).
    let sqrt_x = fx.fun(FunKind::Sqrt, xe);
    let roots = solve_count(&fx, fx.add(&[xe, sqrt_x, fx.int(-2)]), x);
    assert_eq!(roots.len(), 1);
    assert_eq!(roots[0], fx.int(1));

    // sqrt(x) + sqrt(sqrt(x)) - 4 -> (sqrt(17)-1)^4/16.
    let nested = fx.fun(FunKind::Sqrt, sqrt_x);
    let roots = solve_count(&fx, fx.add(&[sqrt_x, nested, fx.int(-4)]), x);
    assert_eq!(roots.len(), 1);
    let value = complex_value(&fx.arena, roots[0]).expect("numeric");
    assert!((value[0] - 5.946_024_684_7).abs() < 1e-6);

    // x^(2/x) = 2 has the two positive solutions 2 and 4.
    let inv = fx.div(fx.int(1), xe);
    let expr = fx.add(&[fx.pow(xe, fx.mul(&[fx.int(2), inv])), fx.int(-2)]);
    let mut values: Vec<i64> = solve_count(&fx, expr, x)
        .into_iter()
        .filter_map(|r| zym_rules::engine::expr_rational(&fx.arena, r).map(|q| q.0 as i64))
        .collect();
    values.sort_unstable();
    assert_eq!(values, vec![2, 4]);
}

#[test]
fn repeated_solves_do_not_leak_arena_state() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let sqrt2 = fx.fun(FunKind::Sqrt, fx.int(2));
    let shell = fx.add(&[fx.pow(fx.add(&[xe, sqrt2]), fx.int(3)), fx.int(-7)]);
    let two_x = fx.pow(fx.int(2), xe);
    let four_x = fx.pow(fx.int(4), xe);
    let exponential = fx.add(&[two_x, four_x]);
    let sqrt_x = fx.fun(FunKind::Sqrt, xe);
    let nested = fx.fun(FunKind::Sqrt, sqrt_x);
    let radical = fx.add(&[sqrt_x, nested, fx.int(-4)]);
    let (_, a) = fx.sym("a");
    let (_, b) = fx.sym("b");
    let cubic = fx.add(&[fx.pow(xe, fx.int(3)), fx.mul(&[a, xe]), b]);
    let sin = fx.fun(FunKind::Sin, xe);
    let trig = fx.add(&[fx.pow(sin, fx.int(2)), sin, fx.int(-2)]);

    for expr in [shell, exponential, radical, cubic, trig] {
        let _ = solve_expr(&fx.arena, expr, x);
    }
    let big = fx.arena.base_big.len();
    let symbols = fx.arena.symbols.len();
    for _ in 0..100 {
        for expr in [shell, exponential, radical, cubic, trig] {
            let _ = solve_expr(&fx.arena, expr, x);
            let _ = roots_with_multiplicity(&fx.arena, expr, x);
        }
        assert_eq!(fx.arena.scratch_node_count(), 0, "scratch nodes leaked");
        assert_eq!(fx.arena.scratch_ext_count(), 0, "scratch ext leaked");
        assert_eq!(fx.arena.base_big.len(), big, "base big leaked");
        assert_eq!(
            fx.arena.symbols.len(),
            symbols,
            "global symbol table grew across repeated solves"
        );
    }
}

#[test]
fn symbolic_cardano_and_ferrari_closed_forms() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let (a_sym, a) = fx.sym("a");
    let (b_sym, b) = fx.sym("b");
    let (c_sym, c) = fx.sym("c");

    // x^3 + a*x + b -> three Cardano roots.
    let cubic = fx.add(&[fx.pow(xe, fx.int(3)), fx.mul(&[a, xe]), b]);
    let roots = solve_expr(&fx.arena, cubic, x);
    assert_eq!(roots.len(), 3);
    for &root in &roots {
        let residual = subs(&fx.arena, cubic, &[(x, root)]);
        let residual = subs(
            &fx.arena,
            residual,
            &[(a_sym, fx.int(2)), (b_sym, fx.int(3))],
        );
        let value = complex_value(&fx.arena, residual).expect("numeric cubic root");
        let magnitude = (value[0] * value[0] + value[1] * value[1]).sqrt();
        assert!(magnitude <= 1e-6, "cubic residual {magnitude}");
    }

    // x^4 + a*x^2 + b*x + c -> four Ferrari roots.
    let quartic = fx.add(&[
        fx.pow(xe, fx.int(4)),
        fx.mul(&[a, fx.pow(xe, fx.int(2))]),
        fx.mul(&[b, xe]),
        c,
    ]);
    let roots = solve_expr(&fx.arena, quartic, x);
    assert_eq!(roots.len(), 4);
    for &root in &roots {
        let residual = subs(&fx.arena, quartic, &[(x, root)]);
        let residual = subs(
            &fx.arena,
            residual,
            &[(a_sym, fx.int(2)), (b_sym, fx.int(3)), (c_sym, fx.int(1))],
        );
        let value = complex_value(&fx.arena, residual).expect("numeric quartic root");
        let magnitude = (value[0] * value[0] + value[1] * value[1]).sqrt();
        assert!(magnitude <= 1e-5, "quartic residual {magnitude}");
    }
}

#[test]
fn sin_cos_quadratic_normalisation() {
    let fx = Fx::new();
    let (x, xe) = fx.sym("x");
    let sin = fx.fun(FunKind::Sin, xe);
    let cos = fx.fun(FunKind::Cos, xe);
    let sin2 = fx.pow(sin, fx.int(2));
    let cos2 = fx.pow(cos, fx.int(2));

    // sin^2 + sin - 2 = (sin-1)(sin+2): two real and two complex roots.
    let expr = fx.add(&[sin2, sin, fx.int(-2)]);
    assert_eq!(solve_expr(&fx.arena, expr, x).len(), 4);

    // 2*cos^2 + cos - 1 = (2cos-1)(cos+1): four principal roots.
    let expr = fx.add(&[fx.mul(&[fx.int(2), cos2]), cos, fx.int(-1)]);
    assert_eq!(solve_expr(&fx.arena, expr, x).len(), 4);

    // Homogeneous quadratic -> tan(x) = ±1.
    let expr = fx.add(&[sin2, fx.mul(&[fx.int(-1), cos2])]);
    assert_eq!(solve_expr(&fx.arena, expr, x).len(), 2);
}
