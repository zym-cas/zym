//! High-level equation and linear-system solver router.
//!
//! `solve_expr` follows SymPy's `_solve` decision tree
//! (`docs/research/06-sympy.md` §4.3):
//!
//! 1. `Mul` factor splitting (denominator zeros excluded);
//! 2. derivative linearity (`df/dx` free of `x` -> `-f(0)/(df/dx)`);
//! 3. univariate polynomial extraction (exact degree 1/2 closed forms,
//!    rational-root test + deflation above degree 2);
//! 4. simple invertible unary functions (`exp`/`log`/`sqrt`/`sin`/`cos`/`tan`
//!    and powers) via `_invert`.
//!
//! `solve_linear_system` extracts `A x = b` with `diff` + `subs(..., 0)`,
//! splits the variables into connected components, and solves each square
//! component exactly with `zym-linalg` (symbolic Cramer fallback for small
//! parametric systems).

use std::collections::HashMap;

use zym_core::{
    Arena, BigArena, Coeff8, ExprId, ExtKind, FunKind, Op, RegionKind, RelOp, SymbolId,
};
use zym_factor::factor_univariate_z;
use zym_poly::mpoly::MPoly;
use zym_poly::roots::{
    canonical_root_order, closed_form_roots, dense_coeffs_in, isolate_real_roots, numerical_roots,
    root_of_node_with_var,
};
use zym_poly::Ordering;

use crate::ac_matcher::{expr_eq, free_of};
use crate::algebra::{as_numer_denom_flat, cancel, expand, rat_normal};
use crate::diff::{depends_on, diff, free_symbols, subs};
use crate::engine::{expr_rational, is_closed, simplify_fast};
use crate::trig::trigsimp::simplify;

const MAX_SOLVE_DEPTH: u8 = 8;

fn base_region() -> RegionKind {
    RegionKind::Base
}

fn mk_neg(arena: &Arena, e: ExprId) -> ExprId {
    arena.neg(base_region(), e)
}

fn mk_add(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.add(base_region(), xs)
}

fn mk_mul(arena: &Arena, xs: &[ExprId]) -> ExprId {
    arena.mul(base_region(), xs)
}

fn mk_pow(arena: &Arena, b: ExprId, e: ExprId) -> ExprId {
    arena.pow(base_region(), b, e)
}

fn mk_fun(arena: &Arena, k: FunKind, x: ExprId) -> ExprId {
    arena.fun(base_region(), k, &[x])
}

fn mk_rat(arena: &Arena, n: i128, d: i128) -> ExprId {
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let n = n.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let d = d.clamp(1, i64::MAX as i128) as i64;
    arena.rat(base_region(), n, d)
}

fn expr_rat(arena: &Arena, r: (i128, i128)) -> ExprId {
    mk_rat(arena, r.0, r.1)
}

/// Division that folds an exact rational quotient.
fn mk_div(arena: &Arena, n: ExprId, d: ExprId) -> ExprId {
    if let (Some((n1, d1)), Some((n2, d2))) = (expr_rational(arena, n), expr_rational(arena, d)) {
        if n2 != 0 {
            if let (Some(nn), Some(dd)) = (n1.checked_mul(d2), d1.checked_mul(n2)) {
                return mk_rat(arena, nn, dd);
            }
        }
    }
    mk_mul(arena, &[n, mk_pow(arena, d, arena.int(base_region(), -1))])
}

fn push_unique(arena: &Arena, out: &mut Vec<ExprId>, id: ExprId) {
    if !out.iter().any(|&x| expr_eq(arena, x, id)) {
        out.push(id);
    }
}

// ----------------------------------------------------------------------
// Exact rational arithmetic on (numerator, denominator)
// ----------------------------------------------------------------------

fn rgcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn rnorm(n: i128, d: i128) -> Option<(i128, i128)> {
    if d == 0 {
        return None;
    }
    let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
    let g = rgcd(n, d);
    Some((n / g, d / g))
}

fn r_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    rnorm(
        a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?,
        a.1.checked_mul(b.1)?,
    )
}

fn r_sub(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    r_add(a, (-b.0, b.1))
}

fn r_mul(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    rnorm(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?)
}

fn r_div(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    if b.0 == 0 {
        return None;
    }
    rnorm(a.0.checked_mul(b.1)?, a.1.checked_mul(b.0)?)
}

fn r_is_zero(a: (i128, i128)) -> bool {
    a.0 == 0
}

// ----------------------------------------------------------------------
// Univariate polynomials
// ----------------------------------------------------------------------

fn coeff8_rat(arena: &Arena, c: zym_core::Coeff8) -> Option<(i128, i128)> {
    if let Some(v) = c.as_small_int() {
        return Some((v as i128, 1));
    }
    if let Some((n, d)) = c.as_small_rat() {
        return Some((n as i128, d as i128));
    }
    let v = c.to_bigval(arena.big_of_coeff(c));
    let n = i128::try_from(&v.num).ok()?;
    let d = i128::try_from(&v.den).ok()?;
    Some((n, d))
}

/// Dense coefficient vector (index = exponent) of a univariate polynomial.
fn univariate_coeffs(arena: &Arena, f: ExprId, var: SymbolId) -> Option<Vec<(i128, i128)>> {
    let gens = [arena.intern_sym(base_region(), var)];
    let p = MPoly::from_dag(arena, f, &gens, Ordering::Lex).ok()?;
    let mut max_exp = 0usize;
    let mut terms = Vec::with_capacity(p.len());
    for i in 0..p.len() {
        let mut vars = vec![0u64; p.ctx.nvars];
        p.ctx.unpack(p.exps_of(i), &mut vars);
        let e = vars[0] as usize;
        max_exp = max_exp.max(e);
        terms.push((e, coeff8_rat(arena, p.coeff_of(i))?));
    }
    if max_exp > 512 {
        return None;
    }
    let mut coeffs = vec![(0i128, 1i128); max_exp + 1];
    for (e, c) in terms {
        coeffs[e] = c;
    }
    Some(coeffs)
}

fn poly_eval(c: &[(i128, i128)], x: (i128, i128)) -> Option<(i128, i128)> {
    let mut acc = (0i128, 1i128);
    for &coeff in c.iter().rev() {
        acc = r_add(r_mul(acc, x)?, coeff)?;
    }
    Some(acc)
}

/// Coefficients `[c0, c1, c2]` of a degree-1/2 polynomial in `var` whose
/// coefficients may be *symbolic* (degree is established by differentiation).
///
/// The Taylor reconstruction is cancelled back against `f`; that check keeps
/// non-polynomial forms (`sqrt(x)`, `Abs(x)`, `sin(x)`) out even when their
/// higher derivatives happen to be structurally zero.
/// Cancels the Taylor reconstruction `c0 + c1*x + c2*x^2` back against `f`.
fn taylor_matches(arena: &Arena, f: ExprId, var: SymbolId, coeffs: &[ExprId]) -> bool {
    let x = arena.intern_sym(base_region(), var);
    let mut terms = Vec::with_capacity(coeffs.len());
    terms.push(coeffs[0]);
    for (power, &coeff) in coeffs.iter().enumerate().skip(1) {
        let factor = if power == 1 {
            x
        } else {
            mk_pow(arena, x, arena.int(base_region(), power as i64))
        };
        terms.push(mk_mul(arena, &[coeff, factor]));
    }
    let reconstructed = mk_add(arena, &terms);
    let residual = cancel(arena, mk_sub_expr(arena, f, reconstructed));
    is_zero_value(arena, residual)
}

fn symbolic_low_degree_coeffs(arena: &Arena, f: ExprId, var: SymbolId) -> Option<Vec<ExprId>> {
    let d1 = diff(arena, f, var);
    if d1 == ExprId::ZERO {
        return None;
    }
    let d2 = diff(arena, d1, var);
    if d2 == ExprId::ZERO {
        if is_zero_value(arena, d1) {
            return None;
        }
        let c0 = subs(arena, f, &[(var, ExprId::ZERO)]);
        let coeffs = vec![c0, d1];
        if !taylor_matches(arena, f, var, &coeffs) {
            return None;
        }
        return Some(coeffs);
    }
    if depends_on(arena, d2, var) {
        return None;
    }
    let d3 = diff(arena, d2, var);
    if d3 != ExprId::ZERO {
        return None;
    }
    let two = arena.int(base_region(), 2);
    let a = mk_div(arena, d2, two);
    if is_zero_value(arena, a) {
        return None;
    }
    let b = subs(arena, d1, &[(var, ExprId::ZERO)]);
    let c = subs(arena, f, &[(var, ExprId::ZERO)]);
    let coeffs = vec![c, b, a];
    if !taylor_matches(arena, f, var, &coeffs) {
        return None;
    }
    Some(coeffs)
}

/// Closed-form roots of `c0 + c1*x (+ c2*x^2) = 0` with symbolic coefficients.
fn solve_symbolic_poly(arena: &Arena, coeffs: &[ExprId], out: &mut Vec<ExprId>) {
    match coeffs {
        [b, a] => {
            if !is_zero_value(arena, *a) {
                push_unique(arena, out, mk_div(arena, mk_neg(arena, *b), *a));
            }
        }
        [c, b, a] => {
            if is_zero_value(arena, *a) {
                return;
            }
            let two = arena.int(base_region(), 2);
            let four = arena.int(base_region(), 4);
            let disc = mk_sub_expr(
                arena,
                mk_mul(arena, &[*b, *b]),
                mk_mul(arena, &[four, *a, *c]),
            );
            let two_a = mk_mul(arena, &[two, *a]);
            let neg_b = mk_neg(arena, *b);
            if is_zero_value(arena, disc) {
                push_unique(arena, out, mk_div(arena, neg_b, two_a));
                return;
            }
            let sqrt_disc = mk_fun(arena, FunKind::Sqrt, disc);
            let r1 = mk_div(arena, mk_add(arena, &[neg_b, sqrt_disc]), two_a);
            let r2 = mk_div(arena, mk_sub_expr(arena, neg_b, sqrt_disc), two_a);
            push_unique(arena, out, r1);
            push_unique(arena, out, r2);
        }
        _ => {}
    }
}

fn solve_poly(
    arena: &Arena,
    coeffs: &[(i128, i128)],
    var: SymbolId,
    depth: u8,
    out: &mut Vec<ExprId>,
) {
    let mut c = coeffs.to_vec();
    while c.len() > 1 && r_is_zero(c[c.len() - 1]) {
        c.pop();
    }
    match c.len() {
        0 | 1 => {}
        2 => {
            // a x + b = 0
            let (a, b) = (c[1], c[0]);
            if let Some(root) = r_div((-b.0, b.1), a) {
                push_unique(arena, out, expr_rat(arena, root));
            }
        }
        3 => {
            // a x^2 + b x + c = 0
            let (a, b, cc) = (c[2], c[1], c[0]);
            let four_ac = match r_mul(
                (4, 1),
                match r_mul(a, cc) {
                    Some(v) => v,
                    None => return,
                },
            ) {
                Some(v) => v,
                None => return,
            };
            let disc = match r_sub(
                match r_mul(b, b) {
                    Some(v) => v,
                    None => return,
                },
                four_ac,
            ) {
                Some(v) => v,
                None => return,
            };
            let sqrt_disc = if disc.0 == 0 {
                expr_rat(arena, (0, 1))
            } else if let Some(sq) = crate::engine::exact_sqrt_rational(disc.0, disc.1) {
                expr_rat(arena, sq)
            } else {
                // Use the first-class `sqrt` node: canonical folding then turns
                // `sqrt(-1)` into `I` and `sqrt(-4)` into `2*I`, so a negative
                // discriminant yields exact imaginary roots instead of an
                // unevaluated `(-4)^(1/2)`.
                mk_fun(arena, FunKind::Sqrt, expr_rat(arena, disc))
            };
            let neg_b = expr_rat(arena, (-b.0, b.1));
            let two_a = expr_rat(arena, r_mul((2, 1), a).unwrap_or((0, 1)));
            if two_a == ExprId::ZERO {
                return;
            }
            let r1 = mk_div(arena, mk_add(arena, &[neg_b, sqrt_disc]), two_a);
            let r2 = mk_div(arena, mk_sub_expr(arena, neg_b, sqrt_disc), two_a);
            push_unique(arena, out, r1);
            if disc.0 != 0 {
                push_unique(arena, out, r2);
            }
            let _ = depth;
        }
        _ => {
            solve_poly_factored(arena, &c, var, depth, out);
        }
    }
}

fn rat_to_coeff8(arena: &Arena, r: Rat) -> Option<Coeff8> {
    Coeff8::from_rat_i128(r.0, r.1, &arena.base_big)
}

fn mpoly_from_rat_coeffs(arena: &Arena, coeffs: &[Rat]) -> Option<MPoly> {
    let big: &BigArena = &arena.base_big;
    let ctx = zym_poly::ctx::MPolyCtx::new(1, Ordering::Lex);
    let mut p = MPoly::with_capacity(ctx.clone(), coeffs.len());
    for (e, &r) in coeffs.iter().enumerate() {
        let c = rat_to_coeff8(arena, r)?;
        if c.is_zero(big) {
            continue;
        }
        p.push_term(&ctx.pack(&[e as u64]), c);
    }
    p.normalize(arena);
    Some(p)
}

fn eval_complex_expr(arena: &Arena, e: ExprId) -> Option<[f64; 2]> {
    let program =
        zym_jit::ir::compile(arena, &[], &[e], zym_jit::ir::CompileConfig::default()).ok()?;
    let mut out = [[0.0f64, 0.0f64]];
    let mut scratch = vec![[0.0f64, 0.0f64]; program.scratch_len()];
    zym_jit::interp::eval_complex(&program, &[], &mut out, &mut scratch).ok()?;
    Some(out[0])
}

fn root_of_exprs(arena: &Arena, f: &MPoly, x_expr: ExprId) -> Vec<ExprId> {
    let poly_expr = f.to_dag(arena, base_region(), &[x_expr]);
    let numeric = numerical_roots(f, 0, arena);
    if numeric.is_empty() {
        return Vec::new();
    }
    let order = canonical_root_order(&numeric);
    let mut out = Vec::with_capacity(order.len());
    for (rank, _) in order.iter().enumerate() {
        out.push(root_of_node_with_var(arena, poly_expr, x_expr, rank as u32));
    }
    out
}

/// Factorizes a univariate polynomial and solves every irreducible factor:
/// rational roots for degree 1, Cardano/Ferrari radicals for degrees 2–4 and
/// canonical `RootOf` nodes from degree 5 on.
fn solve_poly_factored(arena: &Arena, c: &[Rat], var: SymbolId, _depth: u8, out: &mut Vec<ExprId>) {
    let Some(p) = mpoly_from_rat_coeffs(arena, c) else {
        return;
    };
    let x_expr = arena.intern_sym(base_region(), var);
    let fac = factor_univariate_z(&p, 0, arena);
    for (f, _mult) in &fac.factors {
        let Some(dense) = dense_coeffs_in(f, 0, arena) else {
            continue;
        };
        let Some(d) = dense.len().checked_sub(1) else {
            continue;
        };
        match d {
            0 => {}
            1 => {
                let big = &arena.base_big;
                if let Some(root) = dense[0].neg(big).div(dense[1], big) {
                    let (n, d) = coeff8_rat(arena, root).unwrap_or((0, 1));
                    push_unique(arena, out, mk_rat(arena, n, d));
                }
            }
            2..=4 => {
                if let Some(exprs) = closed_form_roots(arena, &dense, x_expr) {
                    for e in exprs {
                        push_unique(arena, out, e);
                    }
                } else {
                    for e in root_of_exprs(arena, f, x_expr) {
                        push_unique(arena, out, e);
                    }
                }
            }
            _ => {
                for e in root_of_exprs(arena, f, x_expr) {
                    push_unique(arena, out, e);
                }
            }
        }
    }
}

fn mk_sub_expr(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    mk_add(arena, &[a, mk_neg(arena, b)])
}

// ----------------------------------------------------------------------
// Unary inversion
// ----------------------------------------------------------------------

fn invert_unary(arena: &Arena, term: ExprId, rhs: ExprId, var: SymbolId) -> Option<Vec<ExprId>> {
    let one = ExprId::ONE;
    match arena.op(term) {
        Op::Fun => {
            let kind = arena.fun_kind(term)?;
            let ch = arena.children_of(term);
            if ch.len() != 1 || !depends_on(arena, ch[0], var) {
                return None;
            }
            let inner = ch[0];
            let targets: Vec<ExprId> = match kind {
                FunKind::Exp => vec![mk_fun(arena, FunKind::Log, rhs)],
                FunKind::Log => vec![mk_fun(arena, FunKind::Exp, rhs)],
                FunKind::Sqrt => vec![mk_pow(arena, rhs, arena.int(base_region(), 2))],
                FunKind::Sin => {
                    // sin g = rhs => g = asin(rhs) + 2πk or π - asin(rhs) + 2πk.
                    // `solve` reports one principal period (SymPy returns
                    // `[0, pi]` for `sin(x)`). `asin(0)` is folded explicitly
                    // so the roots are the symbolic zero and π.
                    let pi = arena.const_in_region(base_region(), zym_core::ConstId::Pi);
                    if is_zero_value(arena, rhs) {
                        vec![ExprId::ZERO, pi]
                    } else {
                        let asin = mk_fun(arena, FunKind::Asin, rhs);
                        vec![asin, mk_sub_expr(arena, pi, asin)]
                    }
                }
                FunKind::Tan => vec![mk_fun(arena, FunKind::Atan, rhs)],
                FunKind::Cos => {
                    // cos g = rhs => g = ±(π/2 - asin(rhs)), one principal
                    // period.
                    let pi = arena.const_in_region(base_region(), zym_core::ConstId::Pi);
                    let half_pi = mk_mul(arena, &[arena.rat(base_region(), 1, 2), pi]);
                    let asin = mk_fun(arena, FunKind::Asin, rhs);
                    let a = mk_sub_expr(arena, half_pi, asin);
                    vec![a, mk_neg(arena, a)]
                }
                FunKind::Abs => {
                    // |u| = c: none for c < 0, u = 0 for c = 0, u = ±c for
                    // c > 0. A symbolic c has an unknown sign, so leave the
                    // equation to the other routers.
                    let (n, _) = expr_rational(arena, rhs)?;
                    if n < 0 {
                        Vec::new()
                    } else if n == 0 {
                        vec![ExprId::ZERO]
                    } else {
                        vec![rhs, mk_neg(arena, rhs)]
                    }
                }
                _ => return None,
            };
            let mut out = Vec::new();
            for t in targets {
                let eq = mk_sub_expr(arena, inner, t);
                for r in solve_expr_inner(arena, eq, var, 1) {
                    push_unique(arena, &mut out, r);
                }
            }
            if out.is_empty() {
                None
            } else {
                Some(out)
            }
        }
        Op::Pow => {
            let ch = arena.children_of(term);
            if ch.len() != 2 {
                return None;
            }
            let (base, exp) = (ch[0], ch[1]);
            if depends_on(arena, base, var) && !depends_on(arena, exp, var) {
                let k = expr_rational(arena, exp)?;
                if k.0 == 0 {
                    return None;
                }
                // g^k = 0: only a positive exponent admits g = 0. A
                // non-positive one would build the non-canonical `0^-1`.
                if is_zero_value(arena, rhs) {
                    return Some(if k.0 > 0 {
                        vec![ExprId::ZERO]
                    } else {
                        Vec::new()
                    });
                }
                // g^k = rhs => g = rhs^(1/k); even k gives both signs.
                let inv = r_div((1, 1), k)?;
                let root = mk_pow(arena, rhs, expr_rat(arena, inv));
                let mut out = Vec::new();
                push_unique(arena, &mut out, root);
                if k.1 == 1 && k.0 % 2 == 0 {
                    push_unique(arena, &mut out, mk_neg(arena, root));
                }
                Some(out)
            } else if depends_on(arena, exp, var) && !depends_on(arena, base, var) {
                // b^g = rhs => g = log(rhs)/log(b)
                let lb = mk_fun(arena, FunKind::Log, base);
                let lr = mk_fun(arena, FunKind::Log, rhs);
                let target = mk_div(arena, lr, lb);
                let eq = mk_sub_expr(arena, exp, target);
                let roots = solve_expr_inner(arena, eq, var, 1);
                if roots.is_empty() {
                    None
                } else {
                    Some(roots)
                }
            } else {
                None
            }
        }
        _ => {
            let _ = one;
            None
        }
    }
}

// ----------------------------------------------------------------------
// Single-equation router
// ----------------------------------------------------------------------

fn solve_expr_inner(arena: &Arena, eq: ExprId, var: SymbolId, depth: u8) -> Vec<ExprId> {
    let mut out = Vec::new();
    if depth > MAX_SOLVE_DEPTH || eq == ExprId::ZERO || !depends_on(arena, eq, var) {
        return out;
    }
    let f = if depth == 0 { expand(arena, eq) } else { eq };

    // 1. Mul factor splitting.
    if arena.op(f) == Op::Mul {
        let ch = arena.children_of(f);
        let mut denominators = Vec::new();
        let mut factors = Vec::new();
        for &c in ch {
            if arena.coeff_of(c).is_some() {
                continue;
            }
            if let Some((base, e)) = pow_int_parts(arena, c) {
                if e < 0 {
                    denominators.push(base);
                    continue;
                }
                factors.push(base);
                continue;
            }
            factors.push(c);
        }
        for factor in factors {
            for r in solve_expr_inner(arena, factor, var, depth + 1) {
                let excluded = denominators
                    .iter()
                    .any(|&d| subs(arena, d, &[(var, r)]) == ExprId::ZERO);
                if !excluded {
                    push_unique(arena, &mut out, r);
                }
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2. Derivative linearity: df/dx free of x.
    let df = diff(arena, f, var);
    if df != ExprId::ZERO && !depends_on(arena, df, var) {
        let f0 = subs(arena, f, &[(var, ExprId::ZERO)]);
        let root = mk_div(arena, mk_neg(arena, f0), df);
        push_unique(arena, &mut out, root);
        return out;
    }

    // 3. Univariate polynomial extraction.
    if let Some(coeffs) = univariate_coeffs(arena, f, var) {
        solve_poly(arena, &coeffs, var, depth, &mut out);
        if !out.is_empty() {
            return out;
        }
    }
    // 3b. Symbolic-coefficient linear/quadratic closed forms. The rational
    // extractor above only sees numeric coefficients, so `a*x^2+b*x+c` used to
    // fall through to `[]`.
    if let Some(coeffs) = symbolic_low_degree_coeffs(arena, f, var) {
        solve_symbolic_poly(arena, &coeffs, &mut out);
        if !out.is_empty() {
            return out;
        }
    }

    // 4. Unary-function inversion: isolate `term + rest = 0`.
    if arena.op(f) == Op::Add {
        let ch = arena.children_of(f);
        for i in 0..ch.len() {
            let term = ch[i];
            if !depends_on(arena, term, var) {
                continue;
            }
            let mut rest: Vec<ExprId> = Vec::with_capacity(ch.len() - 1);
            for (j, &c) in ch.iter().enumerate() {
                if j != i {
                    rest.push(c);
                }
            }
            if rest.iter().any(|&c| depends_on(arena, c, var)) {
                continue;
            }
            let rhs = mk_neg(arena, mk_add(arena, &rest));
            if let Some(roots) = invert_unary(arena, term, rhs, var) {
                for r in roots {
                    push_unique(arena, &mut out, r);
                }
                return out;
            }
        }
    } else if let Some(roots) = invert_unary(arena, f, ExprId::ZERO, var) {
        for r in roots {
            push_unique(arena, &mut out, r);
        }
    }
    out
}

fn pow_int_parts(arena: &Arena, id: ExprId) -> Option<(ExprId, i64)> {
    if arena.op(id) != Op::Pow {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    let c = arena.coeff_of(ch[1])?;
    let kind = if ch[1].is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    };
    Some((ch[0], arena.coeff_to_i64(kind, c)?))
}

/// Whether `e` is the numeric value zero.
fn is_zero_value(arena: &Arena, e: ExprId) -> bool {
    e == ExprId::ZERO || arena.op(e) == Op::Zero || matches!(expr_rational(arena, e), Some((0, _)))
}

/// Whether the expression contains a value that is not finite: `NaN`, `±oo`,
/// or an unevaluated `0^non-positive`.
fn contains_non_finite(arena: &Arena, e: ExprId) -> bool {
    let mut stack = vec![e];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if matches!(
            arena.const_id(id),
            Some(
                zym_core::ConstId::NaN
                    | zym_core::ConstId::Infinity
                    | zym_core::ConstId::NegInfinity
            )
        ) {
            return true;
        }
        if arena.op(id) == Op::Pow {
            let ch = arena.children_of(id);
            if ch.len() == 2 && is_zero_value(arena, ch[0]) {
                if let Some((n, _)) = expr_rational(arena, ch[1]) {
                    if n <= 0 {
                        return true;
                    }
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

/// Whether the expression contains an explicit complex constant. Expanding
/// such a residual (Cardano/Ferrari radicals) is outside the real-only
/// rewriter's contract, so validation treats it as inconclusive.
fn contains_complex_literal(arena: &Arena, e: ExprId) -> bool {
    let mut stack = vec![e];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.const_id(id) == Some(zym_core::ConstId::I)
            || arena
                .ext_of(id)
                .map(|x| x.kind == zym_core::ExtKind::Complex)
                .unwrap_or(false)
        {
            return true;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

/// Substitute `root` back into the *original* equation and reject a
/// demonstrably invalid candidate. This removes extraneous roots introduced
/// by squaring/inversion and roots at removed denominator zeros; an
/// unresolved symbolic residual is kept.
fn candidate_valid(arena: &Arena, original: ExprId, var: SymbolId, root: ExprId) -> bool {
    let residual = subs(arena, original, &[(var, root)]);
    if contains_non_finite(arena, residual) {
        return false;
    }
    // Complex radicals (casus irreducibilis) are exact, but `expand` is a
    // real-only pass that cannot represent them: leave the candidate.
    if contains_complex_literal(arena, residual) {
        return true;
    }
    // Radicals can hit expander sharp edges (for example a fractional power
    // of a negative rational). Validation is best-effort: an inconclusive
    // residual keeps the candidate rather than failing the whole solve.
    let Some(expanded) =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| expand(arena, residual))).ok()
    else {
        return true;
    };
    if contains_non_finite(arena, expanded) {
        return false;
    }
    let Some(simplified) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        simplify_fast(arena, cancel(arena, expanded))
    }))
    .ok() else {
        return true;
    };
    if contains_non_finite(arena, simplified) {
        return false;
    }
    if is_zero_value(arena, simplified) {
        return true;
    }
    // A closed numeric residual can be checked directly; a non-zero value
    // rejects the candidate, a non-finite one was handled above.
    if is_closed(arena, simplified) {
        match zym_jit::eval_f64(arena, simplified) {
            // A NaN from the real-only evaluator on a complex-valued radical
            // is inconclusive (the imaginary parts cancel exactly); keep the
            // candidate. An infinite value is a pole.
            Ok(v) if v.is_nan() => {}
            Ok(v) if v.is_finite() => return v.abs() <= 1e-9,
            Ok(_) => return false,
            Err(_) => {}
        }
    }
    // A numeric leaf that is not zero is also a definite rejection.
    expr_rational(arena, simplified).is_none()
}

/// Solves `eq == 0` for `var`, returning the distinct roots.
pub fn solve_expr(arena: &Arena, eq: ExprId, var: SymbolId) -> Vec<ExprId> {
    if eq == ExprId::ZERO || !depends_on(arena, eq, var) {
        return Vec::new();
    }
    // Cancel removable denominator factors before inversion; validation still
    // uses the original expression so an excluded point (for example `x = 1`
    // in `(x^2-1)/(x-1)`) can never be returned.
    let reduced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cancel(arena, eq)))
        .unwrap_or(ExprId::ZERO);
    let target = if reduced == ExprId::ZERO { eq } else { reduced };
    // A rational equation is solved through its numerator, with the
    // denominator's zeros (and the original equation's domain) filtered out.
    // Solving the distributed form `x/(x+2) - 2/(x+2)` directly produces no
    // candidate because the variable is trapped inside both summands.
    if arena.meta(target).feat_mask & zym_core::FeatFlags::HAS_NON_POS_INT_POW != 0 {
        let (num, den) = as_numer_denom_flat(arena, target);
        if den != ExprId::ONE && den != ExprId::ZERO && depends_on(arena, den, var) {
            let num = expand(arena, num);
            return solve_expr_inner(arena, num, var, 0)
                .into_iter()
                .filter(|&r| {
                    subs(arena, den, &[(var, r)]) != ExprId::ZERO
                        && candidate_valid(arena, eq, var, r)
                })
                .collect();
        }
    }
    solve_expr_inner(arena, target, var, 0)
        .into_iter()
        .filter(|&r| candidate_valid(arena, eq, var, r))
        .collect()
}

/// `_invert(lhs = rhs, x)`: returns the isolated right-hand side when the
/// equation has the form `g(x) = rhs`.
pub fn invert(arena: &Arena, lhs: ExprId, rhs: ExprId, var: SymbolId) -> Option<ExprId> {
    let eq = mk_sub_expr(arena, lhs, rhs);
    let roots = solve_expr_inner(arena, eq, var, 0);
    roots.first().copied()
}

// ----------------------------------------------------------------------
// Linear systems
// ----------------------------------------------------------------------

fn find(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let ra = find(parent, a);
    let rb = find(parent, b);
    if ra != rb {
        parent[ra] = rb;
    }
}

fn var_set(arena: &Arena, eq: ExprId, vars: &[SymbolId]) -> Vec<usize> {
    vars.iter()
        .enumerate()
        .filter(|(_, &s)| depends_on(arena, eq, s))
        .map(|(i, _)| i)
        .collect()
}

fn zero_vars(_arena: &Arena, vars: &[SymbolId]) -> Vec<(SymbolId, ExprId)> {
    vars.iter().map(|&s| (s, ExprId::ZERO)).collect()
}

/// Expression-matrix determinant for the symbolic Cramer fallback (n <= 3).
fn det_expr(arena: &Arena, m: &[Vec<ExprId>]) -> ExprId {
    let n = m.len();
    match n {
        0 => ExprId::ONE,
        1 => m[0][0],
        2 => mk_sub_expr(
            arena,
            mk_mul(arena, &[m[0][0], m[1][1]]),
            mk_mul(arena, &[m[0][1], m[1][0]]),
        ),
        _ => {
            let mut terms = Vec::new();
            for j in 0..n {
                let mut minor = Vec::with_capacity(n - 1);
                for i in 1..n {
                    let mut row = Vec::with_capacity(n - 1);
                    for k in 0..n {
                        if k != j {
                            row.push(m[i][k]);
                        }
                    }
                    minor.push(row);
                }
                let d = mk_mul(arena, &[m[0][j], det_expr(arena, &minor)]);
                terms.push(if j % 2 == 0 { d } else { mk_neg(arena, d) });
            }
            mk_add(arena, &terms)
        }
    }
}

fn solve_square_symbolic(arena: &Arena, a: &[Vec<ExprId>], b: &[ExprId]) -> Option<Vec<ExprId>> {
    let n = a.len();
    if a.iter().any(|r| r.len() != n) || b.len() != n {
        return None;
    }
    // Small systems keep the Cramer form: it produces the compact rational
    // expressions the rest of the engine already canonicalises best.
    if n <= 3 {
        let det = det_expr(arena, a);
        if det == ExprId::ZERO {
            return None;
        }
        let mut out = Vec::with_capacity(n);
        for col in 0..n {
            let mut m = a.to_vec();
            for (i, row) in m.iter_mut().enumerate() {
                row[col] = b[i];
            }
            let num = det_expr(arena, &m);
            out.push(mk_div(arena, num, det));
        }
        return Some(out);
    }
    // Arbitrary dimension: hand the symbolic system to the sparse
    // Markowitz + fraction-free Bareiss solver in `zym-linalg` (the same
    // engine the circuit MNA path uses).
    #[cfg(feature = "linalg")]
    {
        let mut entries = Vec::with_capacity(n * n);
        for row in a {
            entries.extend_from_slice(row);
        }
        let matrix = zym_linalg::SymMatrix::new(n, n, entries);
        return zym_linalg::sym_solve(arena, &matrix, b);
    }
    #[cfg(not(feature = "linalg"))]
    {
        let _ = (a, b);
        None
    }
}

fn solve_square_numeric(arena: &Arena, a: &[Vec<ExprId>], b: &[ExprId]) -> Option<Vec<ExprId>> {
    let n = a.len();
    let mut am = Vec::with_capacity(n * n);
    for row in a {
        for &x in row {
            let (num, den) = expr_rational(arena, x)?;
            am.push(zym_core::Coeff8::from_rat_i128(num, den, &arena.base_big)?);
        }
    }
    let mut bm = Vec::with_capacity(n);
    for &x in b {
        let (num, den) = expr_rational(arena, x)?;
        bm.push(zym_core::Coeff8::from_rat_i128(num, den, &arena.base_big)?);
    }
    #[cfg(feature = "linalg")]
    {
        use zym_linalg::DenseMatrix;
        let amat = DenseMatrix {
            rows: n,
            cols: n,
            data: am,
        };
        let bmat = DenseMatrix {
            rows: n,
            cols: 1,
            data: bm,
        };
        let (x, den) = zym_linalg::solve(&amat, &bmat, &arena.base_big)?;
        // `solve` returns `(X, den)` with `A X == den B`, so the exact
        // solution is `X_i / den`. Divide the `Coeff8` values directly: the
        // component determinant routinely exceeds `i64` (and can exceed
        // `i128`), so any fixed-width detour would lose precision or fail.
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let ratio = x.data[i].div(den, &arena.base_big)?;
            out.push(arena.intern_int(base_region(), ratio));
        }
        return Some(out);
    }
    #[allow(unreachable_code)]
    {
        // Without the exact dense solver, fall back to symbolic Cramer on the
        // original expression matrix.
        let _ = (am, bm);
        None
    }
}

/// Solves a square linear component. Prefers the exact `zym-linalg` path when
/// every coefficient is numeric, otherwise symbolic Cramer for `n <= 3`.
fn solve_component(
    arena: &Arena,
    equations: &[ExprId],
    comp_vars: &[SymbolId],
    all_vars: &[SymbolId],
) -> Option<Vec<ExprId>> {
    let n = comp_vars.len();
    if n == 0 {
        return Some(Vec::new());
    }
    if equations.len() < n {
        return None;
    }
    let zeros = zero_vars(arena, all_vars);
    let mut a = Vec::with_capacity(n);
    let mut b = Vec::with_capacity(n);
    for &eq in equations.iter().take(n) {
        let mut row = Vec::with_capacity(n);
        for &v in comp_vars {
            let d = diff(arena, eq, v);
            let coeff = subs(arena, d, &zeros);
            if all_vars.iter().any(|&s| depends_on(arena, coeff, s)) {
                return None; // nonlinear in the system variables
            }
            row.push(coeff);
        }
        let c = subs(arena, eq, &zeros);
        a.push(row);
        // sum a_i x_i + c = 0  =>  A x = -c
        b.push(mk_neg(arena, c));
    }
    if let Some(x) = solve_square_numeric(arena, &a, &b) {
        return Some(x);
    }
    solve_square_symbolic(arena, &a, &b)
}

/// Solves a square or over-determined linear system, returning values in the
/// order of `vars`.
pub fn solve_linear_system(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Option<Vec<ExprId>> {
    let n = vars.len();
    if n == 0 {
        return if eqs.is_empty() {
            Some(Vec::new())
        } else {
            None
        };
    }
    if eqs.is_empty() {
        return None;
    }
    let sets: Vec<Vec<usize>> = eqs.iter().map(|&e| var_set(arena, e, vars)).collect();
    let mut parent: Vec<usize> = (0..n).collect();
    for set in &sets {
        for w in set.windows(2) {
            union(&mut parent, w[0], w[1]);
        }
    }
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut root_to_comp: Vec<Option<usize>> = vec![None; n];
    for i in 0..n {
        let r = find(&mut parent, i);
        match root_to_comp[r] {
            Some(ci) => components[ci].push(i),
            None => {
                root_to_comp[r] = Some(components.len());
                components.push(vec![i]);
            }
        }
    }
    let mut values = vec![ExprId::ZERO; n];
    for comp in components {
        let comp_vars: Vec<SymbolId> = comp.iter().map(|&i| vars[i]).collect();
        let comp_eqs: Vec<ExprId> = eqs
            .iter()
            .zip(sets.iter())
            .filter(|(_, set)| !set.is_empty() && set.iter().all(|i| comp.contains(i)))
            .map(|(&e, _)| e)
            .collect();
        if comp_eqs.is_empty() {
            return None;
        }
        let sol = solve_component(arena, &comp_eqs, &comp_vars, vars)?;
        if sol.len() != comp.len() {
            return None;
        }
        for (k, &vi) in comp.iter().enumerate() {
            values[vi] = sol[k];
        }
    }
    Some(values)
}

/// Whether `expr` is free of every variable in `vars`.
pub fn free_of_all(arena: &Arena, expr: ExprId, vars: &[SymbolId]) -> bool {
    vars.iter().all(|&s| free_of(arena, expr, s))
}

// ----------------------------------------------------------------------
// Parametric triangular systems
// ----------------------------------------------------------------------

const MAX_PARAM_DEPTH: usize = 32;

fn param_is_zero(arena: &Arena, expr: ExprId, zeros: &[(SymbolId, ExprId)]) -> bool {
    let value = if zeros.is_empty() {
        expr
    } else {
        subs(arena, expr, zeros)
    };
    if value == ExprId::ZERO {
        return true;
    }
    let simplified = simplify(arena, value);
    if simplified == ExprId::ZERO {
        return true;
    }
    rat_normal(arena, simplified) == ExprId::ZERO
}

/// Alias for [`solve_system_parametric`] using the triangular-solver name.
pub fn solve_triangular_system(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Option<Vec<Vec<(SymbolId, ExprId)>>> {
    solve_system_parametric(arena, eqs, vars)
}

/// Solves a possibly-parametric system by triangular elimination.
///
/// It repeatedly
///
/// 1. detects an equation that is affine in one remaining unknown
///    (`coeff * v + constant` with `coeff` free of every remaining unknown),
///    solves it and substitutes the result into every other equation;
/// 2. otherwise tries an exact linear solve over the remaining unknowns
///    (sparse Markowitz/Bareiss);
/// 3. otherwise solves a univariate polynomial equation in one remaining
///    unknown, branching over its roots (`RootOf` above degree 4).
///
/// This handles MOSFET/JFET-style operating-point systems over `Q(params)`
/// without invoking a Gröbner basis over all free parameters. `None` means the
/// router could not establish a solution; `Some(vec![])` means the system is
/// inconsistent.
pub fn solve_system_parametric(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Option<Vec<Vec<(SymbolId, ExprId)>>> {
    match solve_system_parametric_guarded(arena, eqs, vars) {
        Ok(branches) => Some(
            branches
                .into_iter()
                .map(|branch| {
                    branch
                        .assignments
                        .into_iter()
                        .filter_map(|(var, value)| {
                            if arena.op(var) == Op::Sym {
                                Some((SymbolId(arena.node(var).payload), value))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect(),
        ),
        // The DM router declines shapes it cannot certify (for example a
        // symbolic 4x4 nonlinear core); the legacy triangular recursion still
        // covers those cases exactly as before.
        Err(_) => solve_system_parametric_legacy(arena, eqs, vars),
    }
}

fn solve_system_parametric_legacy(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Option<Vec<Vec<(SymbolId, ExprId)>>> {
    let mut equations: Vec<ExprId> = Vec::with_capacity(eqs.len());
    for &eq in eqs {
        let simplified = simplify(arena, eq);
        if simplified != ExprId::ZERO {
            equations.push(simplified);
        }
    }
    solve_param_rec(arena, equations, vars.to_vec(), Vec::new(), 0)
}

fn solve_param_rec(
    arena: &Arena,
    equations: Vec<ExprId>,
    remaining: Vec<SymbolId>,
    assignment: Vec<(SymbolId, ExprId)>,
    depth: usize,
) -> Option<Vec<Vec<(SymbolId, ExprId)>>> {
    if depth > MAX_PARAM_DEPTH {
        return None;
    }
    // Equations independent of every remaining unknown must vanish.
    for &eq in &equations {
        if free_of_all(arena, eq, &remaining) && simplify(arena, eq) != ExprId::ZERO {
            return Some(Vec::new());
        }
    }
    if remaining.is_empty() {
        return Some(vec![assignment]);
    }

    // 1. Affine elimination of a single unknown.
    for (vi, &var) in remaining.iter().enumerate() {
        let var_expr = arena.intern_sym(base_region(), var);
        for &eq in &equations {
            if !depends_on(arena, eq, var) {
                continue;
            }
            let derivative = diff(arena, eq, var);
            let coeff = subs(arena, derivative, &[(var, ExprId::ZERO)]);
            if coeff == ExprId::ZERO || remaining.iter().any(|&s| depends_on(arena, coeff, s)) {
                continue;
            }
            let constant = subs(arena, eq, &[(var, ExprId::ZERO)]);
            // The derivative being free of the unknowns is necessary but not
            // sufficient: `k*(v - Vth)^2` has a constant derivative sign but
            // is quadratic. Rebuild and compare exactly.
            let linear = simplify(
                arena,
                mk_add(arena, &[mk_mul(arena, &[coeff, var_expr]), constant]),
            );
            if linear != eq {
                continue;
            }
            let solution = simplify(arena, mk_div(arena, mk_neg(arena, constant), coeff));
            let mut next_eqs = Vec::with_capacity(equations.len() - 1);
            let mut inconsistent = false;
            for &other in &equations {
                if other == eq {
                    continue;
                }
                let replaced = simplify(arena, subs(arena, other, &[(var, solution)]));
                if replaced == ExprId::ZERO {
                    continue;
                }
                if free_of_all(arena, replaced, &remaining) {
                    // A nonzero parameter-independent residual is a contradiction.
                    inconsistent = true;
                    break;
                }
                next_eqs.push(replaced);
            }
            if inconsistent {
                return Some(Vec::new());
            }
            let mut next_remaining = remaining.clone();
            next_remaining.remove(vi);
            let mut next_assignment = assignment.clone();
            next_assignment.push((var, solution));
            return solve_param_rec(arena, next_eqs, next_remaining, next_assignment, depth + 1);
        }
    }

    // 2. A purely linear subset over the remaining unknowns.
    if let Some(values) = solve_linear_system(arena, &equations, &remaining) {
        let pairs: Vec<(SymbolId, ExprId)> = remaining
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect();
        let mut complete = assignment.clone();
        complete.extend(pairs.iter().copied());
        let zeros = pairs;
        if equations.iter().all(|&eq| param_is_zero(arena, eq, &zeros)) {
            return Some(vec![complete]);
        }
    }

    // 3. A univariate equation in one remaining unknown: branch over roots.
    for (vi, &var) in remaining.iter().enumerate() {
        let univariate: Vec<ExprId> = equations
            .iter()
            .copied()
            .filter(|&eq| {
                depends_on(arena, eq, var)
                    && remaining
                        .iter()
                        .all(|&other| other == var || !depends_on(arena, eq, other))
            })
            .collect();
        if univariate.is_empty() {
            continue;
        }
        let roots = solve_expr(arena, univariate[0], var);
        let mut results: Vec<Vec<(SymbolId, ExprId)>> = Vec::new();
        let mut feasible = false;
        for root in roots {
            if !univariate[1..]
                .iter()
                .all(|&other| param_is_zero(arena, subs(arena, other, &[(var, root)]), &[]))
            {
                continue;
            }
            feasible = true;
            let mut next_eqs = Vec::with_capacity(equations.len() - 1);
            let mut inconsistent = false;
            for &other in &equations {
                if other == univariate[0] {
                    continue;
                }
                let replaced = simplify(arena, subs(arena, other, &[(var, root)]));
                if replaced == ExprId::ZERO {
                    continue;
                }
                if free_of_all(arena, replaced, &remaining) {
                    inconsistent = true;
                    break;
                }
                next_eqs.push(replaced);
            }
            if inconsistent {
                continue;
            }
            let mut next_remaining = remaining.clone();
            next_remaining.remove(vi);
            let mut next_assignment = assignment.clone();
            next_assignment.push((var, root));
            match solve_param_rec(arena, next_eqs, next_remaining, next_assignment, depth + 1) {
                Some(mut solutions) => results.append(&mut solutions),
                None => return None,
            }
        }
        if feasible {
            return Some(results);
        }
        return Some(Vec::new());
    }
    None
}

/// One solution branch of [`solve_system_parametric_guarded`].
#[derive(Clone, Debug)]
pub struct ParametricBranch {
    /// `(variable, value)` assignments; every requested variable that the
    /// decomposition could determine appears exactly once.
    pub assignments: Vec<(ExprId, ExprId)>,
    /// Denominators / leading coefficients assumed nonzero on this branch.
    pub non_degeneracy: Vec<ExprId>,
}

/// Failure modes of the DM-based parametric solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParametricSolveError {
    /// A degree/term/branch/arena budget would be exceeded.
    CapacityExceeded,
    /// The system shape or algebraic structure is outside the supported
    /// router (the caller may fall back to the legacy triangular solver).
    Unsupported,
}

const MAX_DM_VARS: usize = 256;
const MAX_DM_EQS: usize = 512;
const MAX_BLOCK_DEG: u64 = 32;
const MAX_BLOCK_TERMS: usize = 4096;
const MAX_PARAM_BRANCHES: usize = 8;

fn poly_is_constant(p: &MPoly) -> bool {
    p.len() == 0 || (p.len() == 1 && p.exps_of(0).iter().all(|&e| e == 0))
}

/// Gens are the block unknowns first, then every other symbol occurring in the
/// equations (parameters and already-free variables).
fn block_gens(arena: &Arena, exprs: &[ExprId], vars: &[SymbolId]) -> Vec<ExprId> {
    let mut syms: Vec<SymbolId> = vars.to_vec();
    for &e in exprs {
        for s in free_symbols(arena, e) {
            if !syms.contains(&s) {
                syms.push(s);
            }
        }
    }
    syms.iter()
        .map(|&s| arena.intern_sym(base_region(), s))
        .collect()
}

fn count_nodes(arena: &Arena, root: ExprId, cap: usize) -> usize {
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    let mut stack = vec![root];
    let mut count = 0usize;
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        count += 1;
        if count > cap {
            break;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    count
}

/// Exact multivariate polynomials for a block, with every parameter kept as a
/// coefficient variable.
fn block_polys(
    arena: &Arena,
    exprs: &[ExprId],
    vars: &[SymbolId],
) -> Result<(Vec<MPoly>, Vec<ExprId>), ParametricSolveError> {
    if exprs
        .iter()
        .any(|&e| count_nodes(arena, e, 20_000) > 20_000)
    {
        return Err(ParametricSolveError::CapacityExceeded);
    }
    let gens = block_gens(arena, exprs, vars);
    let mut polys = Vec::with_capacity(exprs.len());
    for &e in exprs {
        let p = MPoly::from_dag(arena, e, &gens, Ordering::Lex)
            .map_err(|_| ParametricSolveError::Unsupported)?;
        if p.len() > MAX_BLOCK_TERMS {
            return Err(ParametricSolveError::CapacityExceeded);
        }
        if p.max_per_var().iter().any(|&d| d > MAX_BLOCK_DEG) {
            return Err(ParametricSolveError::CapacityExceeded);
        }
        polys.push(p);
    }
    Ok((polys, gens))
}

fn leading_coeff_in_var(p: &MPoly, var: usize) -> Option<MPoly> {
    let degree = p.max_per_var_small().get(var).copied().unwrap_or(0);
    if degree == 0 {
        return None;
    }
    let mut exps = vec![0u64; p.ctx.nvars];
    let mut out = MPoly::zero(&p.ctx);
    for i in 0..p.len() {
        p.ctx.unpack(p.exps_of(i), &mut exps);
        if exps[var] == degree {
            exps[var] = 0;
            out.push_term(&p.ctx.pack(&exps), p.coeff_of(i));
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Leading coefficient of `expr` as a polynomial in `var`, when it is
/// non-constant in the remaining symbols. This is the condition a parametric
/// univariate solve silently divides by.
fn parametric_leading_guard(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let mut syms = vec![var];
    for s in free_symbols(arena, expr) {
        if s != var && !syms.contains(&s) {
            syms.push(s);
        }
    }
    let gens: Vec<ExprId> = syms
        .iter()
        .map(|&s| arena.intern_sym(base_region(), s))
        .collect();
    let p = MPoly::from_dag(arena, expr, &gens, Ordering::Lex).ok()?;
    let lc = leading_coeff_in_var(&p, 0)?;
    if poly_is_constant(&lc) {
        return None;
    }
    Some(lc.to_dag(arena, base_region(), &gens))
}

/// Whether `expr` contains a `Fun`/`Ext` node (radicals, transcendental
/// functions). The real-only expander cannot represent those safely.
fn contains_fun_node(arena: &Arena, root: ExprId) -> bool {
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if matches!(arena.op(id), Op::Fun | Op::Ext) {
            return true;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

/// Deterministic numerical fallback for residuals the symbolic rewriter cannot
/// normalise (radical roots). Returns `None` when the sample cannot decide.
fn numeric_residual_zero(arena: &Arena, expr: ExprId) -> Option<bool> {
    let mut syms = free_symbols(arena, expr);
    syms.sort_by_key(|s| arena.symbols.name(*s).to_string());
    let pairs: Vec<(SymbolId, ExprId)> = syms
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, arena.int(base_region(), i as i64 + 2)))
        .collect();
    let value = subs(arena, expr, &pairs);
    let v = zym_jit::eval_f64(arena, value).ok()?;
    if !v.is_finite() {
        return None;
    }
    Some(v.abs() <= 1e-7)
}

/// Stronger residual check for candidate roots: simplify first, then expand
/// and cancel. Candidate elimination routinely produces the same polynomial in
/// a factored and an expanded form, which the plain simplify pass keeps apart.
/// Radical residuals use a numeric sample: the real-only expander attaches no
/// meaning to `sqrt(u)`, so a symbolic normal form may not exist.
fn exact_residual_zero(arena: &Arena, expr: ExprId) -> bool {
    if param_is_zero(arena, expr, &[]) {
        return true;
    }
    if contains_fun_node(arena, expr) {
        return numeric_residual_zero(arena, expr).unwrap_or(true);
    }
    let Ok(expanded) =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| expand(arena, expr)))
    else {
        return numeric_residual_zero(arena, expr).unwrap_or(true);
    };
    if param_is_zero(arena, expanded, &[]) {
        return true;
    }
    let Ok(cancelled) =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cancel(arena, expanded)))
    else {
        return numeric_residual_zero(arena, expr).unwrap_or(true);
    };
    if param_is_zero(arena, cancelled, &[]) {
        return true;
    }
    numeric_residual_zero(arena, cancelled).unwrap_or(false)
}

fn push_guard(guards: &mut Vec<ExprId>, guard: ExprId) {
    if !guards.contains(&guard) {
        guards.push(guard);
    }
}

/// Affine extraction over the block unknowns. Coefficients may depend on
/// parameters and on variables solved by earlier blocks, never on another
/// block unknown.
fn block_affine(
    arena: &Arena,
    eqs: &[ExprId],
    block_vars: &[SymbolId],
) -> Option<(Vec<Vec<ExprId>>, Vec<ExprId>)> {
    let zeros: Vec<(SymbolId, ExprId)> = block_vars.iter().map(|&v| (v, ExprId::ZERO)).collect();
    let mut a = Vec::with_capacity(eqs.len());
    let mut b = Vec::with_capacity(eqs.len());
    for &eq in eqs {
        let mut row = Vec::with_capacity(block_vars.len());
        for &v in block_vars {
            let derivative = diff(arena, eq, v);
            let coeff = subs(arena, derivative, &zeros);
            if block_vars.iter().any(|&s| depends_on(arena, coeff, s)) {
                return None;
            }
            row.push(coeff);
        }
        let constant = subs(arena, eq, &zeros);
        if block_vars.iter().any(|&s| depends_on(arena, constant, s)) {
            return None;
        }
        // The derivative test alone accepts every *quadratic* whose linear
        // coefficient is a parameter (`k*(v - Vth)^2` differentiates to a
        // block-variable-free `2*k*Vth` at v = 0). Rebuilding the affine form
        // and comparing against the original equation rejects those.
        let mut rebuilt = vec![constant];
        for (v, coeff) in block_vars.iter().zip(row.iter()) {
            let var_expr = arena.intern_sym(base_region(), *v);
            rebuilt.push(mk_mul(arena, &[*coeff, var_expr]));
        }
        if simplify(arena, mk_add(arena, &rebuilt)) != eq {
            return None;
        }
        a.push(row);
        b.push(mk_neg(arena, constant));
    }
    Some((a, b))
}

#[cfg(feature = "linalg")]
fn solve_affine_block(
    arena: &Arena,
    a: &[Vec<ExprId>],
    b: &[ExprId],
) -> Result<Option<(Vec<ExprId>, Vec<ExprId>)>, ParametricSolveError> {
    let n = a.len();
    let mut entries = Vec::with_capacity(n * n);
    for row in a {
        if row.len() != n {
            return Err(ParametricSolveError::Unsupported);
        }
        entries.extend_from_slice(row);
    }
    let matrix = zym_linalg::SymMatrix::new(n, n, entries);
    match matrix.solve_guarded(arena, b) {
        Ok(Some(result)) => Ok(Some((result.solution, result.non_degeneracy))),
        Ok(None) => Ok(None),
        Err(zym_linalg::LinalgError::CapacityExceeded) => {
            Err(ParametricSolveError::CapacityExceeded)
        }
        Err(zym_linalg::LinalgError::Unsupported) => Err(ParametricSolveError::Unsupported),
    }
}

#[cfg(not(feature = "linalg"))]
fn solve_affine_block(
    arena: &Arena,
    a: &[Vec<ExprId>],
    b: &[ExprId],
) -> Result<Option<(Vec<ExprId>, Vec<ExprId>)>, ParametricSolveError> {
    let n = a.len();
    if n > 3 {
        return Err(ParametricSolveError::Unsupported);
    }
    let det = det_expr(arena, a);
    if det == ExprId::ZERO {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(n);
    for col in 0..n {
        let mut m = a.to_vec();
        for (i, row) in m.iter_mut().enumerate() {
            row[col] = b[i];
        }
        out.push(mk_div(arena, det_expr(arena, &m), det));
    }
    let guards = if depends_on_any_symbol(arena, det) {
        vec![det]
    } else {
        Vec::new()
    };
    Ok(Some((out, guards)))
}

#[cfg(not(feature = "linalg"))]
fn depends_on_any_symbol(arena: &Arena, e: ExprId) -> bool {
    !free_symbols(arena, e).is_empty()
}

/// Solves an even (biquadratic) univariate polynomial by substituting
/// `u = x^2`. This is the common shape produced by symmetric two-variable
/// eliminations such as the circle/hyperbola system.
fn solve_biquadratic(
    arena: &Arena,
    r: &MPoly,
    kept: usize,
    gens: &[ExprId],
) -> Option<(Vec<ExprId>, Vec<ExprId>)> {
    let mut exps = vec![0u64; r.ctx.nvars];
    let mut max_exp = 0u64;
    for i in 0..r.len() {
        r.ctx.unpack(r.exps_of(i), &mut exps);
        if exps[kept] % 2 != 0 {
            return None;
        }
        max_exp = max_exp.max(exps[kept]);
    }
    if max_exp < 4 || max_exp / 2 > MAX_BLOCK_DEG {
        return None;
    }
    let mut counter = 0usize;
    let u_sym = loop {
        let name = format!("__zym_biquad_u{counter}");
        counter += 1;
        if arena.symbols.lookup(&name).is_none() {
            break arena.symbol(&name);
        }
    };
    let u_expr = arena.intern_sym(base_region(), u_sym);
    let mut reduced = MPoly::zero(&r.ctx);
    for i in 0..r.len() {
        r.ctx.unpack(r.exps_of(i), &mut exps);
        exps[kept] /= 2;
        reduced.push_term(&r.ctx.pack(&exps), r.coeff_of(i));
    }
    let mut u_gens = gens.to_vec();
    u_gens[kept] = u_expr;
    let reduced_expr = reduced.to_dag(arena, base_region(), &u_gens);
    let u_roots = solve_expr(arena, reduced_expr, u_sym);
    if u_roots.is_empty() {
        return None;
    }
    let mut guards = Vec::new();
    if let Some(lc) = leading_coeff_in_var(&reduced, kept) {
        if !poly_is_constant(&lc) {
            guards.push(lc.to_dag(arena, base_region(), &u_gens));
        }
    }
    let mut roots = Vec::new();
    for u in u_roots {
        let positive = mk_fun(arena, FunKind::Sqrt, u);
        push_unique(arena, &mut roots, positive);
        push_unique(arena, &mut roots, mk_neg(arena, positive));
        if roots.len() > MAX_PARAM_BRANCHES {
            break;
        }
    }
    Some((roots, guards))
}

/// Solves two coupled polynomial equations `{f(x,y)=0, g(x,y)=0}` by exact
/// resultant elimination. Returns `(x, y, guards)` triples.
fn solve_two_var_block(
    arena: &Arena,
    f: ExprId,
    g: ExprId,
    x: SymbolId,
    y: SymbolId,
) -> Result<Vec<(ExprId, ExprId, Vec<ExprId>)>, ParametricSolveError> {
    let (polys, gens) = block_polys(arena, &[f, g], &[x, y])?;
    let (fp, gp) = (&polys[0], &polys[1]);
    let exps_f = fp.max_per_var_small();
    let exps_g = gp.max_per_var_small();
    let (fx, fy) = (exps_f[0], exps_f[1]);
    let (gx, gy) = (exps_g[0], exps_g[1]);
    if fx.max(gx) == 0 || fy.max(gy) == 0 {
        return Err(ParametricSolveError::Unsupported);
    }
    // Eliminate the variable of lower maximum degree; solve the other one
    // first. `elim`/`kept` are generator indices 0/1.
    let eliminate_x = fx.max(gx) <= fy.max(gy);
    let elim = if eliminate_x { 0usize } else { 1usize };
    let kept = elim ^ 1;
    let (kept_sym, elim_sym) = if eliminate_x { (y, x) } else { (x, y) };

    let mut guards = Vec::new();
    for p in [fp, gp] {
        if let Some(lc) = leading_coeff_in_var(p, elim) {
            if !poly_is_constant(&lc) {
                push_guard(&mut guards, lc.to_dag(arena, base_region(), &gens));
            }
        }
    }
    let r = zym_poly::resultant(fp, gp, elim, arena);
    if r.is_empty() {
        return Err(ParametricSolveError::Unsupported);
    }
    if r.len() > MAX_BLOCK_TERMS || r.max_per_var().iter().any(|&d| d > MAX_BLOCK_DEG) {
        return Err(ParametricSolveError::CapacityExceeded);
    }
    let r_expr = r.to_dag(arena, base_region(), &gens);
    let mut kept_roots = solve_expr(arena, r_expr, kept_sym);
    if kept_roots.is_empty() {
        if let Some((roots, mut biquadratic_guards)) = solve_biquadratic(arena, &r, kept, &gens) {
            kept_roots = roots;
            for g in biquadratic_guards.drain(..) {
                push_guard(&mut guards, g);
            }
        }
    }
    if kept_roots.is_empty() {
        return Ok(Vec::new());
    }
    if kept_roots.len() > MAX_PARAM_BRANCHES {
        return Err(ParametricSolveError::CapacityExceeded);
    }
    let mut out = Vec::new();
    for root in kept_roots {
        let f_sub = simplify(arena, subs(arena, f, &[(kept_sym, root)]));
        let g_sub = simplify(arena, subs(arena, g, &[(kept_sym, root)]));
        // Solve the lower-degree equation in the eliminated variable, then
        // certify the candidate against both equations.
        // Elimination degrees are known from the original polynomials: a
        // substitution of the *other* variable cannot change the degree in the
        // eliminated one. (Recomputing it from the substituted expression would
        // fail whenever the kept root is a radical, because `MPoly` has no
        // `Fun` coefficients.)
        let (deg_f, deg_g) = (exps_f[elim], exps_g[elim]);
        let first = match (deg_f, deg_g) {
            (0, 0) => continue,
            (0, _) => g_sub,
            (_, 0) => f_sub,
            _ if deg_f <= deg_g => f_sub,
            _ => g_sub,
        };
        let mut branch_guards = guards.clone();
        if let Some(lc) = parametric_leading_guard(arena, first, elim_sym) {
            push_guard(&mut branch_guards, lc);
        }
        let other_roots = solve_expr(arena, first, elim_sym);
        if other_roots.len() > MAX_PARAM_BRANCHES {
            return Err(ParametricSolveError::CapacityExceeded);
        }
        for other in other_roots {
            let fx = subs(arena, f, &[(kept_sym, root), (elim_sym, other)]);
            let gx = subs(arena, g, &[(kept_sym, root), (elim_sym, other)]);
            let ok_f = exact_residual_zero(arena, fx);
            let ok_g = exact_residual_zero(arena, gx);
            if !ok_f || !ok_g {
                continue;
            }
            let (xr, yr) = if eliminate_x {
                (other, root)
            } else {
                (root, other)
            };
            out.push((xr, yr, branch_guards.clone()));
            if out.len() >= MAX_PARAM_BRANCHES {
                return Ok(out);
            }
        }
    }
    Ok(out)
}

/// Three-variable blocks: sequential resultant elimination down to a 2-variable
/// system, then back-substitute the eliminated variable.
fn solve_three_var_block(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Result<Vec<([ExprId; 3], Vec<ExprId>)>, ParametricSolveError> {
    if eqs.len() != 3 || vars.len() != 3 {
        return Err(ParametricSolveError::Unsupported);
    }
    let (polys, gens) = block_polys(arena, eqs, vars)?;
    for elim in 0..3usize {
        let max_deg = polys
            .iter()
            .map(|p| p.max_per_var_small()[elim])
            .max()
            .unwrap_or(0);
        if max_deg == 0 || max_deg > 3 {
            continue;
        }
        let r01 = zym_poly::resultant(&polys[0], &polys[1], elim, arena);
        let r02 = zym_poly::resultant(&polys[0], &polys[2], elim, arena);
        if r01.is_empty() || r02.is_empty() {
            continue;
        }
        if r01.len() > MAX_BLOCK_TERMS || r02.len() > MAX_BLOCK_TERMS {
            return Err(ParametricSolveError::CapacityExceeded);
        }
        let r01_expr = r01.to_dag(arena, base_region(), &gens);
        let r02_expr = r02.to_dag(arena, base_region(), &gens);
        // Keep the original order of the two remaining variables so the
        // recursion reports them in a predictable order.
        let rest: Vec<usize> = (0..3).filter(|&i| i != elim).collect();
        let (a_var, b_var) = (vars[rest[0]], vars[rest[1]]);
        let pairs = solve_two_var_block(arena, r01_expr, r02_expr, a_var, b_var)?;
        let mut out = Vec::new();
        for (a_val, b_val, guards) in pairs {
            let substituted = simplify(
                arena,
                subs(arena, eqs[0], &[(a_var, a_val), (b_var, b_val)]),
            );
            let mut branch_guards = guards;
            if let Some(lc) = parametric_leading_guard(arena, substituted, vars[elim]) {
                push_guard(&mut branch_guards, lc);
            }
            let roots = solve_expr(arena, substituted, vars[elim]);
            for root in roots {
                let mut values = [ExprId::ZERO; 3];
                values[rest[0]] = a_val;
                values[rest[1]] = b_val;
                values[elim] = root;
                let ok = (0..3).all(|i| {
                    let residual = subs(
                        arena,
                        eqs[i],
                        &[
                            (vars[0], values[0]),
                            (vars[1], values[1]),
                            (vars[2], values[2]),
                        ],
                    );
                    exact_residual_zero(arena, residual)
                });
                if ok {
                    out.push((values, branch_guards.clone()));
                    if out.len() >= MAX_PARAM_BRANCHES {
                        return Ok(out);
                    }
                }
            }
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    Err(ParametricSolveError::Unsupported)
}

/// DM-decomposed parametric solver with non-degeneracy tracking.
///
/// The system is split into fine Dulmage–Mendelsohn blocks, solved front to
/// back, and every branch that survives the over-constrained consistency check
/// is returned with the denominators/leading coefficients assumed nonzero.
pub fn solve_system_parametric_guarded(
    arena: &Arena,
    eqs: &[ExprId],
    vars: &[SymbolId],
) -> Result<Vec<ParametricBranch>, ParametricSolveError> {
    if !arena.has_headroom(256) {
        return Err(ParametricSolveError::CapacityExceeded);
    }
    if vars.len() > MAX_DM_VARS || eqs.len() > MAX_DM_EQS {
        return Err(ParametricSolveError::CapacityExceeded);
    }
    let mut equations: Vec<ExprId> = Vec::with_capacity(eqs.len());
    for &eq in eqs {
        let simplified = simplify(arena, eq);
        if simplified != ExprId::ZERO {
            equations.push(simplified);
        }
    }
    if vars.is_empty() {
        return if equations.is_empty() {
            Ok(vec![ParametricBranch {
                assignments: Vec::new(),
                non_degeneracy: Vec::new(),
            }])
        } else {
            Ok(Vec::new())
        };
    }
    // Equations independent of every requested variable must vanish.
    for &eq in &equations {
        if free_of_all(arena, eq, vars) {
            return Ok(Vec::new());
        }
    }
    let incidence: Vec<Vec<usize>> = equations
        .iter()
        .map(|&e| {
            vars.iter()
                .enumerate()
                .filter(|(_, &s)| depends_on(arena, e, s))
                .map(|(i, _)| i)
                .collect()
        })
        .collect();
    let dm = crate::dm::decompose(&incidence, vars.len());

    let mut branches: Vec<(Vec<(SymbolId, ExprId)>, Vec<ExprId>)> = vec![(Vec::new(), Vec::new())];
    for block in &dm.blocks {
        if !arena.has_headroom(256) {
            return Err(ParametricSolveError::CapacityExceeded);
        }
        let block_eqs: Vec<ExprId> = block.iter().map(|&pi| equations[dm.pairs[pi].0]).collect();
        let block_vars: Vec<SymbolId> = block.iter().map(|&pi| vars[dm.pairs[pi].1]).collect();
        let k = block_vars.len();
        let mut next: Vec<(Vec<(SymbolId, ExprId)>, Vec<ExprId>)> = Vec::new();
        for (assignment, guards) in branches.drain(..) {
            let substituted: Vec<ExprId> = block_eqs
                .iter()
                .map(|&eq| simplify(arena, subs(arena, eq, &assignment)))
                .collect();
            if substituted.iter().all(|&e| e == ExprId::ZERO) {
                next.push((assignment, guards));
                continue;
            }
            let affine = block_affine(arena, &substituted, &block_vars);
            if let Some((a, b)) = affine {
                match solve_affine_block(arena, &a, &b)? {
                    Some((solution, mut linear_guards)) => {
                        let mut next_assignment = assignment;
                        let mut next_guards = guards;
                        for g in linear_guards.drain(..) {
                            push_guard(&mut next_guards, g);
                        }
                        for (v, value) in block_vars.iter().zip(solution.into_iter()) {
                            next_assignment.push((*v, value));
                        }
                        next.push((next_assignment, next_guards));
                    }
                    None => {
                        // Singular affine block: fall through to the
                        // nonlinear routers for small blocks, otherwise the
                        // block is outside this router's support.
                        if k > 3 {
                            return Err(ParametricSolveError::Unsupported);
                        }
                        solve_nonlinear_block(
                            arena,
                            &substituted,
                            &block_vars,
                            assignment,
                            guards,
                            &mut next,
                        )?;
                    }
                }
            } else {
                solve_nonlinear_block(
                    arena,
                    &substituted,
                    &block_vars,
                    assignment,
                    guards,
                    &mut next,
                )?;
            }
            if next.len() > MAX_PARAM_BRANCHES {
                return Err(ParametricSolveError::CapacityExceeded);
            }
        }
        if next.is_empty() {
            return Ok(Vec::new());
        }
        branches = next;
    }

    // Over-constrained equations: substitute every branch and discard the ones
    // that do not vanish identically.
    let mut out = Vec::new();
    for (assignment, guards) in branches {
        let consistent = dm
            .over_eqs
            .iter()
            .all(|&ei| param_is_zero(arena, subs(arena, equations[ei], &assignment), &[]));
        if !consistent {
            continue;
        }
        let assignments = assignment
            .iter()
            .map(|&(sym, value)| (arena.intern_sym(base_region(), sym), value))
            .collect();
        out.push(ParametricBranch {
            assignments,
            non_degeneracy: guards,
        });
    }
    Ok(out)
}

fn solve_nonlinear_block(
    arena: &Arena,
    eqs: &[ExprId],
    block_vars: &[SymbolId],
    assignment: Vec<(SymbolId, ExprId)>,
    guards: Vec<ExprId>,
    out: &mut Vec<(Vec<(SymbolId, ExprId)>, Vec<ExprId>)>,
) -> Result<(), ParametricSolveError> {
    match block_vars.len() {
        1 => {
            let var = block_vars[0];
            let eq = eqs[0];
            let mut branch_guards = guards;
            if let Some(lc) = parametric_leading_guard(arena, eq, var) {
                push_guard(&mut branch_guards, lc);
            }
            let roots = solve_expr(arena, eq, var);
            if roots.len() > MAX_PARAM_BRANCHES {
                return Err(ParametricSolveError::CapacityExceeded);
            }
            for root in roots {
                let mut next_assignment = assignment.clone();
                next_assignment.push((var, root));
                out.push((next_assignment, branch_guards.clone()));
                if out.len() > MAX_PARAM_BRANCHES {
                    return Err(ParametricSolveError::CapacityExceeded);
                }
            }
            Ok(())
        }
        2 => {
            let solutions =
                solve_two_var_block(arena, eqs[0], eqs[1], block_vars[0], block_vars[1])?;
            for (x, y, mut block_guards) in solutions {
                let mut next_assignment = assignment.clone();
                next_assignment.push((block_vars[0], x));
                next_assignment.push((block_vars[1], y));
                let mut next_guards = guards.clone();
                for g in block_guards.drain(..) {
                    push_guard(&mut next_guards, g);
                }
                out.push((next_assignment, next_guards));
                if out.len() > MAX_PARAM_BRANCHES {
                    return Err(ParametricSolveError::CapacityExceeded);
                }
            }
            Ok(())
        }
        3 => {
            let solutions = solve_three_var_block(arena, eqs, block_vars)?;
            for (values, mut block_guards) in solutions {
                let mut next_assignment = assignment.clone();
                for (i, &v) in block_vars.iter().enumerate() {
                    next_assignment.push((v, values[i]));
                }
                let mut next_guards = guards.clone();
                for g in block_guards.drain(..) {
                    push_guard(&mut next_guards, g);
                }
                out.push((next_assignment, next_guards));
                if out.len() > MAX_PARAM_BRANCHES {
                    return Err(ParametricSolveError::CapacityExceeded);
                }
            }
            Ok(())
        }
        _ => Err(ParametricSolveError::CapacityExceeded),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn x(arena: &Arena) -> ExprId {
        arena.intern_sym(RegionKind::Base, arena.symbol("x"))
    }

    #[test]
    fn linear_and_quadratic_roots() {
        let arena = Arena::new(4);
        let xs = x(&arena);
        let var = arena.symbol("x");
        // 2x - 6 = 0 -> 3
        let eq = mk_add(
            &arena,
            &[
                mk_mul(&arena, &[arena.int(RegionKind::Base, 2), xs]),
                arena.int(RegionKind::Base, -6),
            ],
        );
        let roots = solve_expr(&arena, eq, var);
        assert_eq!(roots, vec![arena.int(RegionKind::Base, 3)]);

        // x^2 - 5x + 6 = 0 -> {2, 3}
        let two = arena.int(RegionKind::Base, 2);
        let eq2 = mk_add(
            &arena,
            &[
                mk_pow(&arena, xs, two),
                mk_mul(&arena, &[arena.int(RegionKind::Base, -5), xs]),
                arena.int(RegionKind::Base, 6),
            ],
        );
        let mut roots2 = solve_expr(&arena, eq2, var);
        roots2.sort_by_key(|&r| {
            arena
                .coeff_to_i64(RegionKind::Base, arena.coeff_of(r).unwrap())
                .unwrap_or(0)
        });
        assert_eq!(
            roots2,
            vec![
                arena.int(RegionKind::Base, 2),
                arena.int(RegionKind::Base, 3)
            ]
        );
    }

    #[test]
    fn symbolic_quadratic_roots() {
        let arena = Arena::new(4);
        let b = RegionKind::Base;
        let xs = x(&arena);
        let var = arena.symbol("x");
        let a = arena.intern_sym(b, arena.symbol("a"));
        let bb = arena.intern_sym(b, arena.symbol("bb"));
        let c = arena.intern_sym(b, arena.symbol("cc"));

        // x^2 + bb*x + cc = 0 (symbolic coefficients, monic).
        let eq = mk_add(
            &arena,
            &[
                mk_pow(&arena, xs, arena.int(b, 2)),
                mk_mul(&arena, &[bb, xs]),
                c,
            ],
        );
        let roots = solve_expr(&arena, eq, var);
        assert_eq!(roots.len(), 2, "symbolic quadratic must yield two roots");
        for root in &roots {
            assert!(depends_on(&arena, *root, var) == false);
        }

        // a*x^2 + bb*x + cc = 0 (general symbolic leading coefficient).
        let eq2 = mk_add(
            &arena,
            &[
                mk_mul(&arena, &[a, mk_pow(&arena, xs, arena.int(b, 2))]),
                mk_mul(&arena, &[bb, xs]),
                c,
            ],
        );
        assert_eq!(solve_expr(&arena, eq2, var).len(), 2);

        // a*x + bb = 0 -> -bb/a.
        let lin = mk_add(&arena, &[mk_mul(&arena, &[a, xs]), bb]);
        let linear_roots = solve_expr(&arena, lin, var);
        assert_eq!(linear_roots.len(), 1);
        let expected = mk_div(&arena, mk_neg(&arena, bb), a);
        assert_eq!(linear_roots[0], expected);
    }

    #[test]
    fn exp_log_inversion() {
        let arena = Arena::new(4);
        let xs = x(&arena);
        let var = arena.symbol("x");
        let ex = mk_fun(&arena, FunKind::Exp, xs);
        let eq = mk_add(&arena, &[ex, arena.int(RegionKind::Base, -3)]);
        let roots = solve_expr(&arena, eq, var);
        assert_eq!(
            roots,
            vec![mk_fun(&arena, FunKind::Log, arena.int(RegionKind::Base, 3))]
        );

        let lx = mk_fun(&arena, FunKind::Log, xs);
        let eq2 = mk_add(&arena, &[lx, arena.int(RegionKind::Base, -5)]);
        let roots2 = solve_expr(&arena, eq2, var);
        assert_eq!(
            roots2,
            vec![mk_fun(&arena, FunKind::Exp, arena.int(RegionKind::Base, 5))]
        );
    }

    #[test]
    fn linear_system_with_two_components() {
        let arena = Arena::new(4);
        let xs = x(&arena);
        let ys = arena.intern_sym(RegionKind::Base, arena.symbol("y"));
        let zs = arena.intern_sym(RegionKind::Base, arena.symbol("z"));
        let xv = arena.symbol("x");
        let yv = arena.symbol("y");
        let zv = arena.symbol("z");
        let two = arena.int(RegionKind::Base, 2);
        let one = arena.int(RegionKind::Base, 1);
        // x + y = 3, x - y = 1, z = 7
        let _ = arena.int(RegionKind::Base, 3);
        let e1 = mk_add(&arena, &[xs, ys, arena.int(RegionKind::Base, -3)]);
        let e2 = mk_add(
            &arena,
            &[xs, mk_neg(&arena, ys), arena.int(RegionKind::Base, -1)],
        );
        let e3 = mk_add(&arena, &[zs, arena.int(RegionKind::Base, -7)]);
        let sol = solve_linear_system(&arena, &[e1, e2, e3], &[xv, yv, zv]).unwrap();
        assert_eq!(sol, vec![two, one, arena.int(RegionKind::Base, 7)]);
    }
}

// ----------------------------------------------------------------------
// Univariate inequality solving
// ----------------------------------------------------------------------
//
// The solver handles linear and quadratic polynomials in closed form, general
// polynomials whose rational roots can be extracted with the rational-root
// theorem (so a factored `(x-1)(x-2)(x-3)` works), and simple `abs(x) < c`
// families. Results are canonical set expressions built from
// `ExtKind::Set` nodes (`Interval`, `FiniteSet`, `Union`).
//
// Unsupported relations yield the empty set: a sound under-approximation that
// never claims a wrong interval.

type Rat = (i128, i128); // normalized: denominator > 0, gcd = 1

const MAX_DEGREE: usize = 12;
const MAX_DIVISOR: i128 = 1_000_000;

fn base() -> RegionKind {
    RegionKind::Base
}

fn gcd(a: i128, b: i128) -> i128 {
    let (mut a, mut b) = (a.abs(), b.abs());
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn radd(a: Rat, b: Rat) -> Option<Rat> {
    rnorm(
        a.0.checked_mul(b.1)?.checked_add(b.0.checked_mul(a.1)?)?,
        a.1.checked_mul(b.1)?,
    )
}

fn rsub(a: Rat, b: Rat) -> Option<Rat> {
    radd(a, (-b.0, b.1))
}

fn rmul(a: Rat, b: Rat) -> Option<Rat> {
    rnorm(a.0.checked_mul(b.0)?, a.1.checked_mul(b.1)?)
}

fn rdiv(a: Rat, b: Rat) -> Option<Rat> {
    rnorm(a.0.checked_mul(b.1)?, a.1.checked_mul(b.0)?)
}

fn rneg(a: Rat) -> Rat {
    (-a.0, a.1)
}

fn r_sign(a: Rat) -> i8 {
    match a.0.cmp(&0) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn r_to_f64(a: Rat) -> f64 {
    a.0 as f64 / a.1 as f64
}

fn trim(mut p: Vec<Rat>) -> Vec<Rat> {
    while p.last().map(|c| r_is_zero(*c)).unwrap_or(false) {
        p.pop();
    }
    p
}

fn poly_add(a: &[Rat], b: &[Rat]) -> Option<Vec<Rat>> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or((0, 1));
        let y = b.get(i).copied().unwrap_or((0, 1));
        out.push(radd(x, y)?);
    }
    Some(trim(out))
}

fn poly_sub(a: &[Rat], b: &[Rat]) -> Option<Vec<Rat>> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or((0, 1));
        let y = b.get(i).copied().unwrap_or((0, 1));
        out.push(rsub(x, y)?);
    }
    Some(trim(out))
}

fn poly_mul(a: &[Rat], b: &[Rat]) -> Option<Vec<Rat>> {
    if a.is_empty() || b.is_empty() {
        return Some(Vec::new());
    }
    let mut out = vec![(0, 1); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            let prod = rmul(x, y)?;
            out[i + j] = radd(out[i + j], prod)?;
        }
    }
    Some(trim(out))
}

fn poly_pow(a: &[Rat], mut e: u32) -> Option<Vec<Rat>> {
    let mut acc: Vec<Rat> = vec![(1, 1)];
    let mut base = a.to_vec();
    while e > 0 {
        if e & 1 == 1 {
            acc = poly_mul(&acc, &base)?;
        }
        e >>= 1;
        if e > 0 {
            base = poly_mul(&base, &base)?;
        }
    }
    Some(acc)
}

fn poly_deflate(p: &[Rat], r: Rat) -> Option<Vec<Rat>> {
    let n = p.len();
    if n <= 1 {
        return Some(Vec::new());
    }
    let mut q = vec![(0, 1); n - 1];
    let mut carry: Rat = (0, 1);
    for i in (1..n).rev() {
        carry = radd(p[i], rmul(r, carry)?)?;
        q[i - 1] = carry;
    }
    Some(trim(q))
}

/// Extracts univariate rational coefficients; returns `None` for expressions
/// that are not polynomials in `var` (other symbols, functions, `Ext` nodes).
fn poly_from_expr(arena: &Arena, root: ExprId, var: SymbolId) -> Option<Vec<Rat>> {
    let mut memo: HashMap<ExprId, Vec<Rat>> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            stack.last_mut().expect("non-empty").1 += 1;
            let c = children[next];
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let poly = match node.op() {
            Op::Zero => Vec::new(),
            Op::Int | Op::Rat => vec![expr_rational(arena, id)?],
            Op::Sym => {
                if node.payload == var.0 {
                    vec![(0, 1), (1, 1)]
                } else {
                    return None;
                }
            }
            Op::Add => {
                let mut acc: Vec<Rat> = Vec::new();
                for &c in children {
                    acc = poly_add(&acc, memo.get(&c)?)?;
                }
                acc
            }
            Op::Mul => {
                let mut acc: Vec<Rat> = vec![(1, 1)];
                for &c in children {
                    acc = poly_mul(&acc, memo.get(&c)?)?;
                }
                acc
            }
            Op::Pow => {
                if children.len() != 2 {
                    return None;
                }
                let e = expr_rational(arena, children[1])?;
                if e.1 != 1 || e.0 < 0 || e.0 as usize > MAX_DEGREE * 4 {
                    return None;
                }
                poly_pow(memo.get(&children[0])?, e.0 as u32)?
            }
            Op::Fun | Op::Ext => return None,
        };
        if poly.len() > MAX_DEGREE {
            return None;
        }
        memo.insert(id, trim(poly));
    }
    Some(memo.remove(&root)?)
}

/// Integer coefficients after scaling by the denominators' LCM.
fn integer_coeffs(p: &[Rat]) -> Option<Vec<i128>> {
    let mut l = 1i128;
    for &(_, d) in p {
        l = l.checked_mul(d / gcd(l, d))?;
    }
    let mut out = Vec::with_capacity(p.len());
    for &(n, d) in p {
        out.push(n.checked_mul(l / d)?);
    }
    Some(out)
}

fn root_divisors(v: i128) -> Option<Vec<i128>> {
    let v = v.abs();
    if v == 0 || v > MAX_DIVISOR {
        return None;
    }
    let mut out = Vec::new();
    let mut i = 1i128;
    while i * i <= v {
        if v % i == 0 {
            out.push(i);
            if i != v / i {
                out.push(v / i);
            }
        }
        i += 1;
    }
    Some(out)
}

/// Rational-root candidates for an integer polynomial.
fn root_candidates(p: &[i128]) -> Option<Vec<Rat>> {
    let a0 = *p.first()?;
    let an = *p.last()?;
    if a0 == 0 || an == 0 {
        return None;
    }
    let nums = root_divisors(a0)?;
    let dens = root_divisors(an)?;
    let mut out = Vec::new();
    for n in nums {
        for &d in &dens {
            if let Some(r) = rnorm(n, d) {
                out.push(r);
            }
            if let Some(r) = rnorm(-n, d) {
                out.push(r);
            }
        }
    }
    out.zym_stable_by(|a, b| {
        r_to_f64(*a)
            .partial_cmp(&r_to_f64(*b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    out.dedup();
    Some(out)
}

/// A real root with its sign-change parity.
struct RealRoot {
    expr: ExprId,
    value: f64,
    flips_sign: bool,
}

fn rat_expr(arena: &Arena, r: Rat) -> ExprId {
    let n = r.0.clamp(i64::MIN as i128, i64::MAX as i128) as i64;
    let d = r.1.clamp(1, i64::MAX as i128) as i64;
    if d == 1 {
        arena.int(base(), n)
    } else {
        arena.rat(base(), n, d)
    }
}

fn abs_relation(arena: &Arena, rel: ExprId, var: SymbolId) -> Option<ExprId> {
    let ext = arena.ext_of(rel)?;
    if ext.kind != ExtKind::Relation {
        return None;
    }
    let op = RelOp::from_u16(ext.sub)?;
    let ch = arena.children_of(rel);
    if ch.len() != 2 {
        return None;
    }
    let (lhs, rhs) = (ch[0], ch[1]);
    let (op, other, arg) = if arena.fun_kind(lhs) == Some(FunKind::Abs) {
        (op, rhs, arena.children_of(lhs)[0])
    } else if arena.fun_kind(rhs) == Some(FunKind::Abs) {
        (op.flip(), lhs, arena.children_of(rhs)[0])
    } else {
        return None;
    };
    let arg_node = arena.node(arg);
    if arg_node.op() != Op::Sym || arg_node.payload != var.0 {
        return None;
    }
    let (n, d) = expr_rational(arena, other)?;
    let c = rnorm(n, d)?;
    let k = base();
    let c_expr = rat_expr(arena, c);
    let nc_expr = arena.neg(k, c_expr);
    let neg_inf = arena.neg_infinity();
    let inf = arena.infinity();
    let out = match (op, r_sign(c)) {
        (RelOp::Lt, 1) => arena.interval(k, nc_expr, c_expr, true, true),
        (RelOp::Le, 1) => arena.interval(k, nc_expr, c_expr, false, false),
        (RelOp::Gt, 1) => arena.set_union(
            k,
            &[
                arena.interval(k, neg_inf, nc_expr, true, true),
                arena.interval(k, c_expr, inf, true, true),
            ],
        ),
        (RelOp::Ge, 1) => arena.set_union(
            k,
            &[
                arena.interval(k, neg_inf, nc_expr, true, false),
                arena.interval(k, c_expr, inf, false, true),
            ],
        ),
        (RelOp::Eq, 1) => arena.finite_set(k, &[nc_expr, c_expr]),
        (RelOp::Ne, 1) => arena.set_union(
            k,
            &[
                arena.interval(k, neg_inf, nc_expr, true, true),
                arena.interval(k, nc_expr, c_expr, true, true),
                arena.interval(k, c_expr, inf, true, true),
            ],
        ),
        (RelOp::Lt | RelOp::Le | RelOp::Eq, 0) => {
            if matches!(op, RelOp::Lt | RelOp::Eq) {
                arena.empty_set()
            } else {
                arena.finite_set(k, &[arena.int(k, 0)])
            }
        }
        (RelOp::Gt, 0) => arena.set_union(
            k,
            &[
                arena.interval(k, neg_inf, arena.int(k, 0), true, true),
                arena.interval(k, arena.int(k, 0), inf, true, true),
            ],
        ),
        (RelOp::Ge, 0) => arena.universal_set(),
        (RelOp::Ne, 0) => arena.set_union(
            k,
            &[
                arena.interval(k, neg_inf, arena.int(k, 0), true, true),
                arena.interval(k, arena.int(k, 0), inf, true, true),
            ],
        ),
        (RelOp::Lt | RelOp::Le | RelOp::Eq, -1) => arena.empty_set(),
        (RelOp::Gt | RelOp::Ge | RelOp::Ne, -1) => arena.universal_set(),
        _ => arena.empty_set(),
    };
    Some(out)
}

fn coeff8_f64(c: Coeff8, big: &BigArena) -> f64 {
    if let Some(v) = c.as_small_int() {
        return v as f64;
    }
    if let Some((n, d)) = c.as_small_rat() {
        return n as f64 / d as f64;
    }
    let v = c.to_bigval(big);
    let n: f64 = v.num.to_string().parse().unwrap_or(f64::NAN);
    let d: f64 = v.den.to_string().parse().unwrap_or(f64::NAN);
    n / d
}

/// Exact sign of `p(x)` with no arena allocation: clears the rational
/// coefficients and evaluates the resulting integer polynomial at `x = n/d`
/// as `sum_i a_i n^i d^(deg-i)`.
fn dense_sign_at(coeffs: &[Coeff8], x: Coeff8, big: &BigArena) -> i8 {
    use malachite_base::num::arithmetic::traits::{Gcd, UnsignedAbs};
    use malachite_nz::integer::Integer;
    let mut lcm = Integer::from(1u32);
    let mut vals = Vec::with_capacity(coeffs.len());
    for &c in coeffs {
        let v = c.to_bigval(big);
        let g = Integer::from(lcm.clone().unsigned_abs().gcd(v.den.clone().unsigned_abs()));
        lcm = (&lcm / &g) * v.den.clone();
        vals.push(v);
    }
    let ints: Vec<Integer> = vals.into_iter().map(|v| v.num * (&lcm / &v.den)).collect();
    if ints.is_empty() {
        return 0;
    }
    let xv = x.to_bigval(big);
    let d = ints.len().saturating_sub(1);
    let mut acc = ints[d].clone();
    let mut weight = Integer::from(1u32);
    for i in (0..d).rev() {
        weight = weight * &xv.den;
        acc = acc * &xv.num + &ints[i] * &weight;
    }
    let zero = Integer::from(0u32);
    match acc.cmp(&zero) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn build_solution_from_signs(
    arena: &Arena,
    roots: &[GeneralRoot],
    signs: &[i8],
    mode: Mode,
) -> ExprId {
    let k = base();
    let n = roots.len();
    let neg_inf = arena.neg_infinity();
    let inf = arena.infinity();
    match mode {
        Mode::Eq => arena.finite_set(k, &roots.iter().map(|r| r.expr).collect::<Vec<_>>()),
        Mode::Ne => {
            let mut parts = Vec::new();
            for i in 0..=n {
                let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                let hi = if i == n { inf } else { roots[i].expr };
                parts.push(arena.interval(k, lo, hi, true, true));
            }
            arena.set_union(k, &parts)
        }
        Mode::Lt => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, true, true));
                }
            }
            arena.set_union(k, &parts)
        }
        Mode::Le => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, i == 0, i == n));
                }
            }
            let mut isolated = Vec::new();
            for i in 0..n {
                let included = signs[i] < 0 || signs[i + 1] < 0;
                if !included {
                    isolated.push(roots[i].expr);
                }
            }
            if !isolated.is_empty() {
                parts.push(arena.finite_set(k, &isolated));
            }
            arena.set_union(k, &parts)
        }
    }
}

/// Builds the exact solution set using `isolate_real_roots` for the sign
/// structure and exact rational sign evaluation at one test point per open
/// interval (including the two unbounded intervals).
fn build_solution_with_isolation(
    arena: &Arena,
    coeffs: &[Rat],
    var: SymbolId,
    mode: Mode,
) -> Option<ExprId> {
    let big: &BigArena = &arena.base_big;
    let p = mpoly_from_rat_coeffs(arena, coeffs)?;
    let dense = dense_coeffs_in(&p, 0, arena)?;
    let roots = general_real_roots(arena, coeffs, var)?;
    let ivs = isolate_real_roots(&p, 0, arena);
    if ivs.len() != roots.len() {
        return None;
    }
    // Pair sorted exact roots with the sorted isolating intervals.
    for (r, (lo, hi)) in roots.iter().zip(ivs.iter()) {
        let l = coeff8_f64(*lo, big);
        let h = coeff8_f64(*hi, big);
        let v = r.value;
        if v < l - 1e-7 || v > h + 1e-7 {
            return None;
        }
    }
    if roots.is_empty() {
        let s = dense_sign_at(&dense, Coeff8::ZERO, big);
        if s == 0 {
            return None;
        }
        // No real roots: the sign is constant on the real line.
        return Some(build_solution_from_signs(arena, &roots, &[s], mode));
    }
    let mut points: Vec<Coeff8> = Vec::with_capacity(roots.len() + 1);
    let left = ivs[0].0.sub(Coeff8::ONE, big);
    points.push(left);
    for i in 0..roots.len() - 1 {
        if ivs[i].1.cmp_content(ivs[i + 1].0, big) == std::cmp::Ordering::Greater {
            return None;
        }
        let mid = ivs[i]
            .1
            .add(ivs[i + 1].0, big)
            .div(Coeff8::from_small_int_const(2), big)?;
        points.push(mid);
    }
    let right = ivs[roots.len() - 1].1.add(Coeff8::ONE, big);
    points.push(right);
    let mut signs = Vec::with_capacity(points.len());
    for t in points {
        let s = dense_sign_at(&dense, t, big);
        if s == 0 {
            return None;
        }
        signs.push(s);
    }
    Some(build_solution_from_signs(arena, &roots, &signs, mode))
}

/// Solves a univariate relation, returning a canonical set expression.
///
/// Supported forms: linear, quadratic (including irrational real roots),
/// rational-root-factored polynomials and `abs(x) <op> c`. Unsupported
/// relations yield the empty set (a sound under-approximation).
pub fn solve_inequality(arena: &Arena, rel_expr: ExprId, var: SymbolId) -> ExprId {
    if let Some(set) = abs_relation(arena, rel_expr, var) {
        return set;
    }

    let Some(ext) = arena.ext_of(rel_expr) else {
        return arena.empty_set();
    };
    if ext.kind != ExtKind::Relation {
        return arena.empty_set();
    }
    let Some(op) = RelOp::from_u16(ext.sub) else {
        return arena.empty_set();
    };
    let ch = arena.children_of(rel_expr);
    if ch.len() != 2 {
        return arena.empty_set();
    }
    let Some(lhs) = poly_from_expr(arena, ch[0], var) else {
        return arena.empty_set();
    };
    let Some(rhs) = poly_from_expr(arena, ch[1], var) else {
        return arena.empty_set();
    };
    let Some(mut f) = poly_sub(&lhs, &rhs) else {
        return arena.empty_set();
    };
    // Reduce every relation to `f < 0`, `f <= 0`, `f == 0` or `f != 0`.
    let negate = matches!(op, RelOp::Gt | RelOp::Ge);
    if negate {
        f = f.into_iter().map(rneg).collect();
    }
    let mode = match op {
        RelOp::Lt | RelOp::Gt => Mode::Lt,
        RelOp::Le | RelOp::Ge => Mode::Le,
        RelOp::Eq => Mode::Eq,
        RelOp::Ne => Mode::Ne,
    };
    let signed = trim(f.clone());
    if let Some(set) = build_solution_with_isolation(arena, &signed, var, mode) {
        return set;
    }
    if let Some(last) = signed.last() {
        let lead_sign = r_sign(*last);
        if let Some(roots) = general_real_roots(arena, &signed, var) {
            return build_solution_general(arena, lead_sign, &roots, mode);
        }
    }
    build_solution(arena, &f, mode)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Lt,
    Le,
    Eq,
    Ne,
}

/// Collects real roots and sign flips for `f`.
fn real_roots(arena: &Arena, f: &[Rat]) -> Option<Vec<RealRoot>> {
    let mut p = trim(f.to_vec());
    let mut roots: Vec<(Rat, usize)> = Vec::new();
    let mut out_quadratic: Option<(ExprId, f64, ExprId, f64)> = None;

    // Factor out `x` roots first.
    while p.first().map(|c| r_is_zero(*c)).unwrap_or(false) && p.len() > 1 {
        p.remove(0);
        roots.push(((0, 1), 1));
    }
    if p.len() >= 2 {
        // Rational-root extraction until the remainder has degree <= 2.
        while p.len() > 3 {
            let ints = integer_coeffs(&p)?;
            let cands = root_candidates(&ints)?;
            let mut found = false;
            for &r in &cands {
                if poly_eval(&p, r).map(r_is_zero).unwrap_or(false) {
                    p = poly_deflate(&p, r)?;
                    roots.push((r, 1));
                    found = true;
                    break;
                }
            }
            if !found {
                break;
            }
        }
    }
    if p.len() > 3 {
        // The remaining factor has no rational root and degree >= 3; this
        // phase does not attempt a general real-root isolation.
        return None;
    }
    if p.len() == 2 {
        let r = rdiv(rneg(p[0]), p[1])?;
        roots.push((r, 1));
    } else if p.len() == 3 {
        let a = p[2];
        let b = p[1];
        let c = p[0];
        let disc = rsub(rmul(b, b)?, rmul((4, 1), rmul(a, c)?)?)?;
        match r_sign(disc) {
            -1 => {}
            0 => {
                let r = rdiv(rneg(b), rmul((2, 1), a)?)?;
                roots.push((r, 2));
            }
            _ => {
                // Perfect-square discriminant -> two rational roots.
                let sq = exact_sqrt_rat(disc);
                if let Some((sn, sd)) = sq {
                    let inv2a = rdiv((1, 1), rmul((2, 1), a)?)?;
                    let r1 = rmul(rsub(rneg(b), (sn, sd))?, inv2a)?;
                    let r2 = rmul(radd(rneg(b), (sn, sd))?, inv2a)?;
                    roots.push((r1, 1));
                    roots.push((r2, 1));
                } else {
                    // Irrational quadratic roots: build exact radical bounds
                    // and order them by their f64 images.
                    let disc_expr = rat_expr(arena, disc);
                    let sqrt_expr = arena.pow(base(), disc_expr, arena.rat(base(), 1, 2));
                    let neg_b = arena.neg(base(), rat_expr(arena, b));
                    let inv2a = rdiv((1, 1), rmul((2, 1), a)?)?;
                    let scale = rat_expr(arena, inv2a);
                    let minus = arena.add(base(), &[neg_b, arena.neg(base(), sqrt_expr)]);
                    let plus = arena.add(base(), &[neg_b, sqrt_expr]);
                    let r_minus = arena.mul(base(), &[scale, minus]);
                    let r_plus = arena.mul(base(), &[scale, plus]);
                    let df = r_to_f64(disc).max(0.0).sqrt();
                    let bf = r_to_f64(b);
                    let af = r_to_f64(a);
                    let vmin = (-bf - df) / (2.0 * af);
                    let vplus = (-bf + df) / (2.0 * af);
                    let (e1, v1, e2, v2) = if vmin <= vplus {
                        (r_minus, vmin, r_plus, vplus)
                    } else {
                        (r_plus, vplus, r_minus, vmin)
                    };
                    out_quadratic = Some((e1, v1, e2, v2));
                }
            }
        }
    }

    let mut out: Vec<RealRoot> = roots
        .into_iter()
        .map(|(r, mult)| RealRoot {
            expr: rat_expr(arena, r),
            value: r_to_f64(r),
            flips_sign: mult % 2 == 1,
        })
        .collect();
    if let Some((e1, v1, e2, v2)) = out_quadratic {
        out.push(RealRoot {
            expr: e1,
            value: v1,
            flips_sign: true,
        });
        out.push(RealRoot {
            expr: e2,
            value: v2,
            flips_sign: true,
        });
    }
    out.zym_stable_by(|a, b| a.value.total_cmp(&b.value));
    // Merge repeated roots: multiplicities add, so parities XOR.
    let mut merged: Vec<RealRoot> = Vec::with_capacity(out.len());
    for r in out {
        match merged.last_mut() {
            Some(prev) if prev.value == r.value => {
                prev.flips_sign ^= r.flips_sign;
            }
            _ => merged.push(r),
        }
    }
    Some(merged)
}

fn exact_sqrt_rat(r: Rat) -> Option<Rat> {
    if r.0 < 0 {
        return None;
    }
    let n = isqrt_u128(r.0 as u128)?;
    let d = isqrt_u128(r.1 as u128)?;
    Some((n as i128, d as i128))
}

fn isqrt_u128(v: u128) -> Option<u128> {
    if v == 0 {
        return Some(0);
    }
    let mut lo = 1u128;
    let mut hi = v.min(1u128 << 64);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        match mid.checked_mul(mid) {
            Some(sq) if sq == v => return Some(mid),
            Some(sq) if sq < v => lo = mid + 1,
            _ => hi = mid - 1,
        }
    }
    None
}

fn build_solution(arena: &Arena, f: &[Rat], mode: Mode) -> ExprId {
    let k = base();
    let p = trim(f.to_vec());
    if p.is_empty() {
        // f = 0 identically.
        return match mode {
            Mode::Lt => arena.empty_set(),
            Mode::Le | Mode::Eq => arena.universal_set(),
            Mode::Ne => arena.empty_set(),
        };
    }
    let lead_sign = r_sign(*p.last().expect("non-empty"));
    let Some(roots) = real_roots(arena, &p) else {
        return arena.empty_set();
    };
    let n = roots.len();
    if n == 0 {
        return if lead_sign < 0 {
            match mode {
                Mode::Lt | Mode::Le => arena.universal_set(),
                Mode::Eq => arena.empty_set(),
                Mode::Ne => arena.universal_set(),
            }
        } else {
            // lead_sign > 0: f is strictly positive everywhere.
            match mode {
                Mode::Lt | Mode::Le | Mode::Eq => arena.empty_set(),
                Mode::Ne => arena.universal_set(),
            }
        };
    }
    let mut signs = vec![lead_sign; n + 1];
    for i in (0..n).rev() {
        signs[i] = if roots[i].flips_sign {
            -signs[i + 1]
        } else {
            signs[i + 1]
        };
    }
    let neg_inf = arena.neg_infinity();
    let inf = arena.infinity();

    match mode {
        Mode::Eq => arena.finite_set(k, &roots.iter().map(|r| r.expr).collect::<Vec<_>>()),
        Mode::Ne => {
            let mut parts = Vec::new();
            for i in 0..=n {
                let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                let hi = if i == n { inf } else { roots[i].expr };
                parts.push(arena.interval(k, lo, hi, true, true));
            }
            arena.set_union(k, &parts)
        }
        Mode::Lt => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, true, true));
                }
            }
            arena.set_union(k, &parts)
        }
        Mode::Le => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, i == 0, i == n));
                }
            }
            // Roots not adjacent to a negative interval are isolated points
            // (e.g. the double root of `x^2 <= 0`).
            let mut isolated = Vec::new();
            for i in 0..n {
                let included = signs[i] < 0 || signs[i + 1] < 0;
                if !included {
                    isolated.push(roots[i].expr);
                }
            }
            if !isolated.is_empty() {
                parts.push(arena.finite_set(k, &isolated));
            }
            arena.set_union(k, &parts)
        }
    }
}

// ----------------------------------------------------------------------
// General real-root isolation for arbitrary-degree inequalities
// ----------------------------------------------------------------------

#[derive(Clone)]
struct GeneralRoot {
    expr: ExprId,
    value: f64,
    flips: bool,
}

fn coeff_rat(arena: &Arena, c: Coeff8) -> Rat {
    coeff8_rat(arena, c).unwrap_or((0, 1))
}

fn real_ordered(arena: &Arena, f: &MPoly, var_expr: ExprId, mult: u32, out: &mut Vec<GeneralRoot>) {
    let Some(dense) = dense_coeffs_in(f, 0, arena) else {
        return;
    };
    let Some(d) = dense.len().checked_sub(1) else {
        return;
    };
    let big = &arena.base_big;
    let flips = mult % 2 == 1;
    match d {
        0 => {}
        1 => {
            if let Some(root) = dense[0].neg(big).div(dense[1], big) {
                let (n, dd) = coeff_rat(arena, root);
                out.push(GeneralRoot {
                    expr: mk_rat(arena, n, dd),
                    value: r_to_f64((n, dd)),
                    flips,
                });
            }
        }
        2 => {
            let a = dense[2];
            let b = dense[1];
            let c = dense[0];
            let disc = b
                .mul(b, big)
                .sub(a.mul(c, big).mul(Coeff8::from_small_int_const(4), big), big);
            if disc.is_zero(big) {
                let root = b
                    .neg(big)
                    .div(a.mul(Coeff8::from_small_int_const(2), big), big);
                if let Some(root) = root {
                    let (n, dd) = coeff_rat(arena, root);
                    out.push(GeneralRoot {
                        expr: mk_rat(arena, n, dd),
                        value: r_to_f64((n, dd)),
                        flips: false,
                    });
                }
            } else if disc.is_positive(big) {
                let dr = coeff_rat(arena, disc);
                if let Some((sn, sd)) = exact_sqrt_rat(dr) {
                    let two_a = r_mul((2, 1), coeff_rat(arena, a)).unwrap_or((2, 1));
                    let b_rat = coeff_rat(arena, b);
                    for sign in [-1i128, 1] {
                        let num = match r_add(rneg(b_rat), (sign * sn, sd)) {
                            Some(v) => v,
                            None => continue,
                        };
                        if let Some(root) = r_div(num, two_a) {
                            out.push(GeneralRoot {
                                expr: mk_rat(arena, root.0, root.1),
                                value: r_to_f64(root),
                                flips,
                            });
                        }
                    }
                } else if let Some(exprs) = closed_form_roots(arena, &dense, var_expr) {
                    for e in exprs {
                        if let Some(z) = eval_complex_expr(arena, e) {
                            let tol = 1e-7 * z[0].abs().max(1.0);
                            if z[1].abs() <= tol {
                                out.push(GeneralRoot {
                                    expr: e,
                                    value: z[0],
                                    flips,
                                });
                            }
                        }
                    }
                }
            }
        }
        3..=4 => {
            let mut pushed = false;
            if let Some(exprs) = closed_form_roots(arena, &dense, var_expr) {
                for e in exprs {
                    if let Some(z) = eval_complex_expr(arena, e) {
                        let tol = 1e-7 * z[0].abs().max(1.0);
                        if z[1].abs() <= tol {
                            out.push(GeneralRoot {
                                expr: e,
                                value: z[0],
                                flips,
                            });
                            pushed = true;
                        }
                    }
                }
            }
            if !pushed {
                push_rootof_reals(arena, f, var_expr, flips, out);
            }
        }
        _ => push_rootof_reals(arena, f, var_expr, flips, out),
    }
}

fn push_rootof_reals(
    arena: &Arena,
    f: &MPoly,
    var_expr: ExprId,
    flips: bool,
    out: &mut Vec<GeneralRoot>,
) {
    let numeric = numerical_roots(f, 0, arena);
    if numeric.is_empty() {
        return;
    }
    let poly_expr = f.to_dag(arena, base_region(), &[var_expr]);
    let order = canonical_root_order(&numeric);
    for (rank, &idx) in order.iter().enumerate() {
        let z = numeric[idx];
        let tol = 1e-7 * z[0].abs().max(1.0);
        if z[1].abs() <= tol {
            out.push(GeneralRoot {
                expr: root_of_node_with_var(arena, poly_expr, var_expr, rank as u32),
                value: z[0],
                flips,
            });
        }
    }
}

fn general_real_roots(arena: &Arena, coeffs: &[Rat], var: SymbolId) -> Option<Vec<GeneralRoot>> {
    let p = mpoly_from_rat_coeffs(arena, coeffs)?;
    let var_expr = arena.intern_sym(base_region(), var);
    let fac = factor_univariate_z(&p, 0, arena);
    let mut roots: Vec<GeneralRoot> = Vec::new();
    for (f, mult) in &fac.factors {
        real_ordered(arena, f, var_expr, *mult, &mut roots);
    }
    roots.zym_stable_by(|a, b| a.value.total_cmp(&b.value));
    let mut merged: Vec<GeneralRoot> = Vec::with_capacity(roots.len());
    for r in roots {
        match merged.last_mut() {
            Some(prev) if (prev.value - r.value).abs() <= 1e-9 * prev.value.abs().max(1.0) => {
                prev.flips ^= r.flips;
            }
            _ => merged.push(r),
        }
    }
    Some(merged)
}

fn build_solution_general(
    arena: &Arena,
    lead_sign: i8,
    roots: &[GeneralRoot],
    mode: Mode,
) -> ExprId {
    let k = base();
    let n = roots.len();
    if n == 0 {
        return if lead_sign < 0 {
            match mode {
                Mode::Lt | Mode::Le => arena.universal_set(),
                Mode::Eq => arena.empty_set(),
                Mode::Ne => arena.universal_set(),
            }
        } else {
            match mode {
                Mode::Lt | Mode::Le | Mode::Eq => arena.empty_set(),
                Mode::Ne => arena.universal_set(),
            }
        };
    }
    let mut signs = vec![lead_sign; n + 1];
    for i in (0..n).rev() {
        signs[i] = if roots[i].flips {
            -signs[i + 1]
        } else {
            signs[i + 1]
        };
    }
    let neg_inf = arena.neg_infinity();
    let inf = arena.infinity();
    match mode {
        Mode::Eq => arena.finite_set(k, &roots.iter().map(|r| r.expr).collect::<Vec<_>>()),
        Mode::Ne => {
            let mut parts = Vec::new();
            for i in 0..=n {
                let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                let hi = if i == n { inf } else { roots[i].expr };
                parts.push(arena.interval(k, lo, hi, true, true));
            }
            arena.set_union(k, &parts)
        }
        Mode::Lt => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, true, true));
                }
            }
            arena.set_union(k, &parts)
        }
        Mode::Le => {
            let mut parts = Vec::new();
            for i in 0..=n {
                if signs[i] < 0 {
                    let lo = if i == 0 { neg_inf } else { roots[i - 1].expr };
                    let hi = if i == n { inf } else { roots[i].expr };
                    parts.push(arena.interval(k, lo, hi, i == 0, i == n));
                }
            }
            let mut isolated = Vec::new();
            for i in 0..n {
                let included = signs[i] < 0 || signs[i + 1] < 0;
                if !included {
                    isolated.push(roots[i].expr);
                }
            }
            if !isolated.is_empty() {
                parts.push(arena.finite_set(k, &isolated));
            }
            arena.set_union(k, &parts)
        }
    }
}

use zym_core::sort::ZymSort;
