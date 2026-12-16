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

use smallvec::SmallVec;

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
use crate::api::xreplace;
use crate::diff::{depends_on, diff, free_symbols, subs};
use crate::engine::{expr_rational, is_closed, simplify_fast};
use crate::fxhash::FxHashMap;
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

/// Persistent dependency bitmap for one expression in the target variable.
///
/// The shell/polynomial passes below need the same `depends_on` answer for every
/// DAG node; computing it once keeps the whole classification O(|DAG|).
fn var_dep_map(arena: &Arena, root: ExprId, var: SymbolId) -> FxHashMap<ExprId, bool> {
    let mut map: FxHashMap<ExprId, bool> = FxHashMap::default();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, expanded)) = stack.pop() {
        if map.contains_key(&id) {
            continue;
        }
        let children = arena.children_of(id);
        if children.is_empty() {
            let dep = arena.op(id) == Op::Sym && arena.node(id).payload == var.0;
            map.insert(id, dep);
            continue;
        }
        if !expanded {
            stack.push((id, true));
            for &c in children {
                if !map.contains_key(&c) && c != id {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let dep = children
            .iter()
            .any(|c| map.get(c).copied().unwrap_or(false));
        map.insert(id, dep);
    }
    map
}

const MAX_SYMBOLIC_DEGREE: usize = 64;

type PolyCoeffs = SmallVec<[ExprId; 8]>;

fn poly_trim(arena: &Arena, mut c: PolyCoeffs) -> PolyCoeffs {
    while c.len() > 1 && c.last().is_some_and(|&e| is_zero_value(arena, e)) {
        c.pop();
    }
    c
}

fn poly_add_coeffs(arena: &Arena, a: &PolyCoeffs, b: &PolyCoeffs) -> Option<PolyCoeffs> {
    let n = a.len().max(b.len());
    if n > MAX_SYMBOLIC_DEGREE + 1 {
        return None;
    }
    let mut out: PolyCoeffs = SmallVec::with_capacity(n);
    for i in 0..n {
        let x = a.get(i).copied().unwrap_or(ExprId::ZERO);
        let y = b.get(i).copied().unwrap_or(ExprId::ZERO);
        out.push(if x == ExprId::ZERO {
            y
        } else if y == ExprId::ZERO {
            x
        } else {
            mk_add(arena, &[x, y])
        });
    }
    Some(poly_trim(arena, out))
}

fn poly_mul_coeffs(arena: &Arena, a: &PolyCoeffs, b: &PolyCoeffs) -> Option<PolyCoeffs> {
    let n = a.len() + b.len() - 1;
    if n > MAX_SYMBOLIC_DEGREE + 1 {
        return None;
    }
    let mut out: PolyCoeffs = smallvec::smallvec![ExprId::ZERO; n];
    for (i, &x) in a.iter().enumerate() {
        if x == ExprId::ZERO {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            if y == ExprId::ZERO {
                continue;
            }
            let term = mk_mul(arena, &[x, y]);
            let slot = &mut out[i + j];
            *slot = if *slot == ExprId::ZERO {
                term
            } else {
                mk_add(arena, &[*slot, term])
            };
        }
    }
    Some(poly_trim(arena, out))
}

fn poly_pow_coeffs(arena: &Arena, base: &PolyCoeffs, mut e: u32) -> Option<PolyCoeffs> {
    let mut acc: PolyCoeffs = smallvec::smallvec![ExprId::ONE];
    let mut cur = base.clone();
    while e > 0 {
        if e & 1 == 1 {
            acc = poly_mul_coeffs(arena, &acc, &cur)?;
        }
        e >>= 1;
        if e > 0 {
            cur = poly_mul_coeffs(arena, &cur, &cur)?;
        }
    }
    Some(acc)
}

/// Dense coefficients `[c_0, ..., c_d]` of `expr` as a polynomial in `var` with
/// coefficients allowed to contain arbitrary `var`-free expressions.
///
/// Runs in one memoised pass over the DAG: `Add` adds, `Mul` convolves and a
/// non-negative integer `Pow` exponentiates. Anything non-polynomial (a
/// function of `var`, a fractional/variable exponent, a negative power of a
/// `var`-dependent base) returns `None`.
fn collect_poly_coeffs(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    dep: &FxHashMap<ExprId, bool>,
    memo: &mut FxHashMap<ExprId, Option<PolyCoeffs>>,
) -> Option<PolyCoeffs> {
    if let Some(hit) = memo.get(&expr) {
        return hit.clone();
    }
    if !dep.get(&expr).copied().unwrap_or(false) {
        let out: PolyCoeffs = smallvec::smallvec![expr];
        memo.insert(expr, Some(out.clone()));
        return Some(out);
    }
    let out = match arena.op(expr) {
        Op::Sym => {
            if arena.node(expr).payload == var.0 {
                Some(smallvec::smallvec![ExprId::ZERO, ExprId::ONE])
            } else {
                None
            }
        }
        Op::Add => {
            let children = arena.children_of(expr).to_vec();
            let mut acc: PolyCoeffs = smallvec::smallvec![ExprId::ZERO];
            for c in children {
                let next = collect_poly_coeffs(arena, c, var, dep, memo)?;
                acc = poly_add_coeffs(arena, &acc, &next)?;
            }
            Some(poly_trim(arena, acc))
        }
        Op::Mul => {
            let children = arena.children_of(expr).to_vec();
            let mut acc: PolyCoeffs = smallvec::smallvec![ExprId::ONE];
            for c in children {
                let next = collect_poly_coeffs(arena, c, var, dep, memo)?;
                acc = poly_mul_coeffs(arena, &acc, &next)?;
            }
            Some(poly_trim(arena, acc))
        }
        Op::Pow => {
            let ch = arena.children_of(expr);
            if ch.len() != 2 {
                None
            } else {
                let (n, d) = expr_rational(arena, ch[1])?;
                if d != 1 || n < 0 || n > MAX_SYMBOLIC_DEGREE as i128 {
                    None
                } else {
                    let base = collect_poly_coeffs(arena, ch[0], var, dep, memo)?;
                    poly_pow_coeffs(arena, &base, n as u32)
                }
            }
        }
        _ => None,
    };
    memo.insert(expr, out.clone());
    out
}

fn collect_poly(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<PolyCoeffs> {
    let dep = var_dep_map(arena, expr, var);
    let mut memo = FxHashMap::default();
    let c = collect_poly_coeffs(arena, expr, var, &dep, &mut memo)?;
    Some(poly_trim(arena, c))
}

fn poly_to_expr(arena: &Arena, coeffs: &[ExprId], var: SymbolId) -> ExprId {
    let x = arena.intern_sym(base_region(), var);
    let mut terms = Vec::with_capacity(coeffs.len());
    for (i, &c) in coeffs.iter().enumerate() {
        if c == ExprId::ZERO {
            continue;
        }
        let pow = match i {
            0 => ExprId::ONE,
            1 => x,
            _ => mk_pow(arena, x, arena.int(base_region(), i as i64)),
        };
        terms.push(if i == 0 { c } else { mk_mul(arena, &[c, pow]) });
    }
    if terms.is_empty() {
        ExprId::ZERO
    } else {
        mk_add(arena, &terms)
    }
}

/// Unit roots of `z^d = 1` in the spellings the frozen oracles use.
fn unit_roots(arena: &Arena, d: u32) -> Vec<ExprId> {
    let i = arena.const_in_region(base_region(), zym_core::ConstId::I);
    let sqrt3 = mk_fun(arena, FunKind::Sqrt, arena.int(base_region(), 3));
    let half = arena.rat(base_region(), 1, 2);
    match d {
        1 => vec![ExprId::ONE],
        2 => vec![ExprId::ONE, mk_neg(arena, ExprId::ONE)],
        3 => vec![
            ExprId::ONE,
            mk_add(
                arena,
                &[mk_neg(arena, half), mk_mul(arena, &[half, i, sqrt3])],
            ),
            mk_add(
                arena,
                &[
                    mk_neg(arena, half),
                    mk_neg(arena, mk_mul(arena, &[half, i, sqrt3])),
                ],
            ),
        ],
        4 => vec![ExprId::ONE, i, mk_neg(arena, ExprId::ONE), mk_neg(arena, i)],
        6 => vec![
            ExprId::ONE,
            mk_add(arena, &[half, mk_mul(arena, &[half, i, sqrt3])]),
            mk_add(
                arena,
                &[mk_neg(arena, half), mk_mul(arena, &[half, i, sqrt3])],
            ),
            mk_neg(arena, ExprId::ONE),
            mk_add(
                arena,
                &[
                    mk_neg(arena, half),
                    mk_neg(arena, mk_mul(arena, &[half, i, sqrt3])),
                ],
            ),
            mk_add(
                arena,
                &[half, mk_neg(arena, mk_mul(arena, &[half, i, sqrt3]))],
            ),
        ],
        _ => Vec::new(),
    }
}

/// `c_d*x^d + c_0 = 0` with symbolic/algebraic coefficients.
fn solve_binomial_symbolic(arena: &Arena, coeffs: &[ExprId], out: &mut Vec<ExprId>) -> bool {
    let d = coeffs.len() - 1;
    if d < 2 {
        return false;
    }
    if coeffs[1..d].iter().any(|&c| !is_zero_value(arena, c)) {
        return false;
    }
    let c0 = coeffs[0];
    if is_zero_value(arena, c0) {
        push_unique(arena, out, ExprId::ZERO);
        return true;
    }
    let inv = mk_div(arena, mk_neg(arena, c0), coeffs[d]);
    // A square with an exact rational square root must fold (`x^2-4` gives
    // the literal 2), otherwise a later denominator-zero filter cannot see
    // that the root is excluded.
    let principal = if d == 2 {
        if let Some((n, den)) = expr_rational(arena, inv) {
            if let Some(sq) = crate::engine::exact_sqrt_rational(n, den) {
                expr_rat(arena, sq)
            } else {
                mk_pow(arena, inv, mk_rat(arena, 1, d as i128))
            }
        } else {
            mk_pow(arena, inv, mk_rat(arena, 1, d as i128))
        }
    } else {
        mk_pow(arena, inv, mk_rat(arena, 1, d as i128))
    };
    let roots = unit_roots(arena, d as u32);
    if roots.is_empty() {
        return false;
    }
    for unit in roots {
        push_unique(arena, out, mk_mul(arena, &[principal, unit]));
    }
    true
}

type Q = (i128, i128);
type Ext = (Q, Q); // a + b*sqrt(d)

#[inline]
fn q_neg(a: Q) -> Q {
    (-a.0, a.1)
}

#[inline]
fn ext_add(a: Ext, b: Ext) -> Option<Ext> {
    Some((r_add(a.0, b.0)?, r_add(a.1, b.1)?))
}

fn ext_mul(a: Ext, b: Ext, d: Q) -> Option<Ext> {
    let aa = r_mul(a.0, b.0)?;
    let bb = r_mul(a.1, b.1)?;
    let ab = r_mul(a.0, b.1)?;
    let ba = r_mul(a.1, b.0)?;
    Some((r_add(aa, r_mul(d, bb)?)?, r_add(ab, ba)?))
}

fn ext_inv(a: Ext, d: Q) -> Option<Ext> {
    let a2 = r_mul(a.0, a.0)?;
    let b2 = r_mul(a.1, a.1)?;
    let norm = r_sub(a2, r_mul(d, b2)?)?;
    if r_is_zero(norm) {
        return None;
    }
    Some((r_div(a.0, norm)?, r_div(q_neg(a.1), norm)?))
}

/// A `sqrt(d)` / `d^(1/2)` node whose radicand is a non-square positive
/// rational.
fn radical_radicand(arena: &Arena, id: ExprId) -> Option<Q> {
    let child = match arena.op(id) {
        Op::Fun if arena.fun_kind(id) == Some(FunKind::Sqrt) => {
            arena.children_of(id).first().copied()?
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 || expr_rational(arena, ch[1]) != Some((1, 2)) {
                return None;
            }
            ch[0]
        }
        _ => return None,
    };
    let d = expr_rational(arena, child)?;
    if d.0 <= 0 || d.1 <= 0 {
        return None;
    }
    Some(d)
}

fn find_radical(arena: &Arena, coeffs: &[ExprId]) -> Option<Q> {
    let mut found: Option<Q> = None;
    let mut stack: Vec<ExprId> = coeffs.to_vec();
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(d) = radical_radicand(arena, id) {
            match found {
                None => found = Some(d),
                Some(prev) if prev == d => {}
                Some(_) => return None,
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    found
}

/// Express a `sqrt(d)`-algebraic coefficient as `a + b*sqrt(d)`.
fn quad_ext_coeff(
    arena: &Arena,
    id: ExprId,
    d: Q,
    memo: &mut FxHashMap<ExprId, Option<Ext>>,
) -> Option<Ext> {
    if let Some(hit) = memo.get(&id) {
        return *hit;
    }
    if let Some(r) = expr_rational(arena, id) {
        let out: Option<Ext> = Some((r, (0, 1)));
        memo.insert(id, out);
        return out;
    }
    if radical_radicand(arena, id) == Some(d) {
        let out = Some(((0, 1), (1, 1)));
        memo.insert(id, out);
        return out;
    }
    let out = match arena.op(id) {
        Op::Add => {
            let children = arena.children_of(id).to_vec();
            let mut acc: Ext = ((0, 1), (0, 1));
            for c in children {
                acc = ext_add(acc, quad_ext_coeff(arena, c, d, memo)?)?;
            }
            Some(acc)
        }
        Op::Mul => {
            let children = arena.children_of(id).to_vec();
            let mut acc: Ext = ((1, 1), (0, 1));
            for c in children {
                acc = ext_mul(acc, quad_ext_coeff(arena, c, d, memo)?, d)?;
            }
            Some(acc)
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                None
            } else if radical_radicand(arena, id) == Some(d) {
                Some(((0, 1), (1, 1)))
            } else {
                let (n, den) = expr_rational(arena, ch[1])?;
                if den != 1 {
                    None
                } else {
                    let base = quad_ext_coeff(arena, ch[0], d, memo)?;
                    let mut acc: Ext = ((1, 1), (0, 1));
                    let mut e = n.unsigned_abs();
                    let mut cur = base;
                    while e > 0 {
                        if e & 1 == 1 {
                            acc = ext_mul(acc, cur, d)?;
                        }
                        e >>= 1;
                        if e > 0 {
                            cur = ext_mul(cur, cur, d)?;
                        }
                    }
                    if n < 0 {
                        Some(ext_inv(acc, d)?)
                    } else {
                        Some(acc)
                    }
                }
            }
        }
        _ => None,
    };
    memo.insert(id, out);
    out
}

fn ext_to_expr(arena: &Arena, ext: Ext, d: Q) -> Option<ExprId> {
    let a = expr_rat(arena, ext.0);
    if r_is_zero(ext.1) {
        return Some(a);
    }
    let root = mk_fun(arena, FunKind::Sqrt, expr_rat(arena, d));
    let b = mk_mul(arena, &[expr_rat(arena, ext.1), root]);
    Some(if r_is_zero(ext.0) {
        b
    } else {
        mk_add(arena, &[a, b])
    })
}

/// Factor a polynomial with coefficients in a quadratic extension `Q(sqrt(d))`
/// by lifting `sqrt(d)` to an independent symbol and factoring the bivariate
/// polynomial. Returns the roots of every factor that depends on `x`.
fn ext_zero() -> Ext {
    ((0, 1), (0, 1))
}

fn ext_neg(a: Ext) -> Ext {
    (q_neg(a.0), q_neg(a.1))
}

fn ext_is_zero(a: Ext) -> bool {
    r_is_zero(a.0) && r_is_zero(a.1)
}

fn ext_sub(a: Ext, b: Ext) -> Option<Ext> {
    Some((r_sub(a.0, b.0)?, r_sub(a.1, b.1)?))
}

fn ext_poly_trim(mut p: Vec<Ext>) -> Vec<Ext> {
    while p.len() > 1 && ext_is_zero(*p.last().unwrap()) {
        p.pop();
    }
    p
}

fn ext_poly_mul(a: &[Ext], b: &[Ext], d: Q) -> Option<Vec<Ext>> {
    if a.is_empty() || b.is_empty() {
        return Some(vec![ext_zero()]);
    }
    let mut out = vec![ext_zero(); a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        if ext_is_zero(x) {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            if ext_is_zero(y) {
                continue;
            }
            out[i + j] = ext_add(out[i + j], ext_mul(x, y, d)?)?;
        }
    }
    Some(ext_poly_trim(out))
}

fn ext_poly_divrem(a: &[Ext], b: &[Ext], d: Q) -> Option<(Vec<Ext>, Vec<Ext>)> {
    let mut r = a.to_vec();
    let b = ext_poly_trim(b.to_vec());
    if b.len() == 1 && ext_is_zero(b[0]) {
        return None;
    }
    if r.len() < b.len() {
        return Some((vec![ext_zero()], ext_poly_trim(r)));
    }
    let lead_inv = ext_inv(*b.last().unwrap(), d)?;
    let mut q = vec![ext_zero(); r.len() - b.len() + 1];
    while r.len() >= b.len() && !(r.len() == 1 && ext_is_zero(r[0])) {
        let shift = r.len() - b.len();
        let factor = ext_mul(*r.last().unwrap(), lead_inv, d)?;
        q[shift] = factor;
        for (i, &bc) in b.iter().enumerate() {
            let term = ext_mul(factor, bc, d)?;
            r[shift + i] = ext_sub(r[shift + i], term)?;
        }
        r = ext_poly_trim(r);
        if r.len() < b.len() {
            break;
        }
    }
    Some((ext_poly_trim(q), ext_poly_trim(r)))
}

fn ext_poly_gcd(a: &[Ext], b: &[Ext], d: Q) -> Option<Vec<Ext>> {
    let mut x = ext_poly_trim(a.to_vec());
    let mut y = ext_poly_trim(b.to_vec());
    while !(y.len() == 1 && ext_is_zero(y[0])) {
        let (_, r) = ext_poly_divrem(&x, &y, d)?;
        x = y;
        y = r;
    }
    let lead = *x.last().unwrap();
    let inv = ext_inv(lead, d)?;
    let mut out = Vec::with_capacity(x.len());
    for c in x {
        out.push(ext_mul(c, inv, d)?);
    }
    Some(ext_poly_trim(out))
}

fn norm_polynomial(f: &[Ext], d: Q) -> Option<Vec<Q>> {
    let conj: Vec<Ext> = f.iter().map(|&(a, b)| (a, q_neg(b))).collect();
    let prod = ext_poly_mul(f, &conj, d)?;
    let mut out = Vec::with_capacity(prod.len());
    for (a, b) in prod {
        if !r_is_zero(b) {
            return None;
        }
        out.push(a);
    }
    Some(out)
}

/// Trager-style split over `Q(sqrt(d))`: factor the norm over Q with the
/// existing rational univariate factoriser, then `gcd_K(f, g)` recovers the
/// factors over the quadratic field.
fn split_field_poly(
    arena: &Arena,
    f: &[Ext],
    d: Q,
    depth: u8,
    out: &mut Vec<Vec<Ext>>,
) -> Option<()> {
    let f = ext_poly_trim(f.to_vec());
    if f.len() <= 1 {
        return None;
    }
    if f.len() == 2 {
        out.push(f);
        return Some(());
    }
    if depth > 8 {
        return None;
    }
    let norm = norm_polynomial(&f, d)?;
    if norm.len() <= 1 {
        return None;
    }
    let big = &arena.base_big;
    let ctx = zym_poly::ctx::MPolyCtx::new(1, Ordering::Lex);
    let mut poly = MPoly::with_capacity(ctx.clone(), norm.len());
    let mut any = false;
    for (e, &q) in norm.iter().enumerate() {
        if r_is_zero(q) {
            continue;
        }
        let c = Coeff8::from_rat_i128(q.0, q.1, big)?;
        poly.push_term(&ctx.pack(&[e as u64]), c);
        any = true;
    }
    if !any {
        return None;
    }
    poly.normalize(arena);
    let fac = factor_univariate_z(&poly, 0, arena);
    for (g, _mult) in &fac.factors {
        let Some(dense) = dense_coeffs_in(g, 0, arena) else {
            continue;
        };
        let mut lifted: Vec<Ext> = Vec::with_capacity(dense.len());
        for c in dense {
            let q = coeff8_rat(arena, c)?;
            lifted.push((q, (0, 1)));
        }
        let h = ext_poly_gcd(&f, &lifted, d)?;
        if h.len() > 1 && h.len() < f.len() {
            let (q, rem) = ext_poly_divrem(&f, &h, d)?;
            if !(rem.len() == 1 && ext_is_zero(rem[0])) {
                return None;
            }
            split_field_poly(arena, &h, d, depth + 1, out)?;
            split_field_poly(arena, &q, d, depth + 1, out)?;
            return Some(());
        }
    }
    None
}

fn try_algebraic_factor(
    arena: &Arena,
    coeffs: &[ExprId],
    var: SymbolId,
    depth: u8,
) -> Option<Vec<ExprId>> {
    if depth > 3 || coeffs.len() < 2 {
        return None;
    }
    let d = find_radical(arena, coeffs)?;
    let mut memo = FxHashMap::default();
    let mut field: Vec<Ext> = Vec::with_capacity(coeffs.len());
    for &c in coeffs {
        field.push(if is_zero_value(arena, c) {
            ext_zero()
        } else {
            quad_ext_coeff(arena, c, d, &mut memo)?
        });
    }
    let field = ext_poly_trim(field);
    if field.len() < 2 {
        return None;
    }
    let mut linear_factors = Vec::new();
    split_field_poly(arena, &field, d, 0, &mut linear_factors)?;
    let mut out = Vec::new();
    for factor in linear_factors {
        if factor.len() != 2 {
            return None;
        }
        let inv = ext_inv(factor[1], d)?;
        let root = ext_mul(ext_neg(factor[0]), inv, d)?;
        push_unique(arena, &mut out, ext_to_expr(arena, root, d)?);
    }
    let _ = var;
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

/// Cardano's formula for `c3*x^3 + c2*x^2 + c1*x + c0` with symbolic
/// coefficients. Returns all three roots (duplicates are collapsed by the
/// caller); the depressed-cubic shift keeps the expressions as small as the
/// branch structure allows.
fn solve_cubic_symbolic(arena: &Arena, c: &[ExprId], out: &mut Vec<ExprId>) -> bool {
    if c.len() != 4 || is_zero_value(arena, c[3]) {
        return false;
    }
    let three = arena.int(base_region(), 3);
    let twenty_seven = arena.int(base_region(), 27);
    let two = arena.int(base_region(), 2);
    let b = mk_div(arena, c[2], c[3]);
    let cc = mk_div(arena, c[1], c[3]);
    let d = mk_div(arena, c[0], c[3]);
    let b2 = mk_mul(arena, &[b, b]);
    let b3 = mk_mul(arena, &[b2, b]);
    // x = y - b/3: y^3 + p*y + q = 0.
    let p = mk_sub_expr(arena, cc, mk_div(arena, b2, three));
    let q = mk_add(
        arena,
        &[
            mk_div(arena, mk_mul(arena, &[two, b3]), twenty_seven),
            mk_neg(arena, mk_div(arena, mk_mul(arena, &[b, cc]), three)),
            d,
        ],
    );
    let half_q = mk_div(arena, q, two);
    let p_over_three = mk_div(arena, p, three);
    let disc = mk_add(
        arena,
        &[
            mk_mul(arena, &[half_q, half_q]),
            mk_mul(arena, &[p_over_three, p_over_three, p_over_three]),
        ],
    );
    let sqrt_disc = mk_fun(arena, FunKind::Sqrt, disc);
    let u3 = mk_add(arena, &[mk_neg(arena, half_q), sqrt_disc]);
    let v3 = mk_sub_expr(arena, mk_neg(arena, half_q), sqrt_disc);
    let third = mk_rat(arena, 1, 3);
    let u = mk_pow(arena, u3, third);
    // Choose the companion root from `u*v = -p/3` instead of an independent
    // principal cube root: this keeps all three branches consistent even when
    // `v3` is negative (where the principal root is complex).
    let v = if is_zero_value(arena, u) {
        mk_pow(arena, v3, third)
    } else {
        mk_neg(arena, mk_div(arena, p, mk_mul(arena, &[three, u])))
    };
    // ω = (-1 + I*sqrt(3))/2, ω² = (-1 - I*sqrt(3))/2.
    let i = arena.const_in_region(base_region(), zym_core::ConstId::I);
    let sqrt3 = mk_fun(arena, FunKind::Sqrt, arena.int(base_region(), 3));
    let half = arena.rat(base_region(), 1, 2);
    let omega = mk_add(
        arena,
        &[mk_neg(arena, half), mk_mul(arena, &[half, i, sqrt3])],
    );
    let omega2 = mk_add(
        arena,
        &[
            mk_neg(arena, half),
            mk_neg(arena, mk_mul(arena, &[half, i, sqrt3])),
        ],
    );
    let shift = mk_neg(arena, mk_div(arena, b, three));
    let candidates = [
        mk_add(arena, &[u, v]),
        mk_add(
            arena,
            &[mk_mul(arena, &[omega, u]), mk_mul(arena, &[omega2, v])],
        ),
        mk_add(
            arena,
            &[mk_mul(arena, &[omega2, u]), mk_mul(arena, &[omega, v])],
        ),
    ];
    for y in candidates {
        push_unique(arena, out, mk_add(arena, &[y, shift]));
    }
    true
}

/// Ferrari's formula for a general quartic with symbolic coefficients.
///
/// The resolvent cubic is solved by [`solve_cubic_symbolic`]; any non-zero
/// root gives the split into two monic quadratics.
fn solve_quartic_symbolic(arena: &Arena, c: &[ExprId], out: &mut Vec<ExprId>) -> bool {
    if c.len() != 5 || is_zero_value(arena, c[4]) {
        return false;
    }
    let four = arena.int(base_region(), 4);
    let eight = arena.int(base_region(), 8);
    let b = mk_div(arena, c[3], c[4]);
    let cc = mk_div(arena, c[2], c[4]);
    let d = mk_div(arena, c[1], c[4]);
    let e = mk_div(arena, c[0], c[4]);
    let b2 = mk_mul(arena, &[b, b]);
    let b3 = mk_mul(arena, &[b2, b]);
    let b4 = mk_mul(arena, &[b2, b2]);
    // x = y - b/4: y^4 + p*y^2 + q*y + r = 0.
    let p = mk_sub_expr(
        arena,
        cc,
        mk_div(
            arena,
            mk_mul(arena, &[arena.int(base_region(), 3), b2]),
            eight,
        ),
    );
    let q = mk_add(
        arena,
        &[
            d,
            mk_neg(
                arena,
                mk_div(arena, mk_mul(arena, &[b, cc]), arena.int(base_region(), 2)),
            ),
            mk_div(arena, b3, eight),
        ],
    );
    let r = mk_add(
        arena,
        &[
            e,
            mk_neg(arena, mk_div(arena, mk_mul(arena, &[b, d]), four)),
            mk_div(
                arena,
                mk_mul(arena, &[b2, cc]),
                arena.int(base_region(), 16),
            ),
            mk_neg(
                arena,
                mk_div(
                    arena,
                    mk_mul(arena, &[arena.int(base_region(), 3), b4]),
                    arena.int(base_region(), 256),
                ),
            ),
        ],
    );
    // Resolvent in m = alpha^2:
    // m^3 + 2p m^2 + (p^2 - 4r) m - q^2 = 0.
    let resolvent = vec![
        mk_neg(arena, mk_mul(arena, &[q, q])),
        mk_sub_expr(arena, mk_mul(arena, &[p, p]), mk_mul(arena, &[four, r])),
        mk_mul(arena, &[arena.int(base_region(), 2), p]),
        ExprId::ONE,
    ];
    let mut m_roots = Vec::new();
    solve_cubic_symbolic(arena, &resolvent, &mut m_roots);
    let Some(m) = m_roots.into_iter().find(|&m| !is_zero_value(arena, m)) else {
        return false;
    };
    let alpha = mk_fun(arena, FunKind::Sqrt, m);
    if is_zero_value(arena, alpha) {
        return false;
    }
    let sum = mk_add(arena, &[p, m]);
    let q_over_alpha = mk_div(arena, q, alpha);
    let beta = mk_div(
        arena,
        mk_sub_expr(arena, sum, q_over_alpha),
        arena.int(base_region(), 2),
    );
    let gamma = mk_div(
        arena,
        mk_add(arena, &[sum, q_over_alpha]),
        arena.int(base_region(), 2),
    );
    let shift = mk_neg(arena, mk_div(arena, b, four));
    let quad1 = [beta, alpha, ExprId::ONE];
    let quad2 = [gamma, mk_neg(arena, alpha), ExprId::ONE];
    let mut y_roots = Vec::new();
    solve_symbolic_poly(arena, &quad1, &mut y_roots);
    solve_symbolic_poly(arena, &quad2, &mut y_roots);
    for y in y_roots {
        push_unique(arena, out, mk_add(arena, &[y, shift]));
    }
    !out.is_empty()
}

/// Symbolic-coefficient polynomial solver: binomial first, then the even
/// (biquadratic) reduction, then the degree-1/2 closed forms.
fn solve_symbolic_coeffs(
    arena: &Arena,
    coeffs: &[ExprId],
    _var: SymbolId,
    depth: u8,
    out: &mut Vec<ExprId>,
) -> bool {
    if coeffs.len() > MAX_SYMBOLIC_DEGREE + 1 || depth > MAX_SOLVE_DEPTH {
        return false;
    }
    let d = coeffs.len() - 1;
    if d == 0 {
        return false;
    }
    if solve_binomial_symbolic(arena, coeffs, out) {
        return true;
    }
    // Even polynomial: P(x) = Q(x^2). Solve Q(u) and take ±sqrt(u).
    if d >= 2
        && d % 2 == 0
        && coeffs
            .iter()
            .skip(1)
            .step_by(2)
            .all(|&c| is_zero_value(arena, c))
    {
        let mut sub: PolyCoeffs = SmallVec::new();
        for (i, &c) in coeffs.iter().enumerate().step_by(2) {
            let _ = i;
            sub.push(c);
        }
        let u_sym = solve_temp_symbol(arena, 1);
        let mut u_roots = Vec::new();
        solve_symbolic_coeffs(arena, &sub, u_sym, depth + 1, &mut u_roots);
        if u_roots.is_empty() {
            // Fall back to the full router for a numeric quadric.
            let u_poly = poly_to_expr(arena, &sub, u_sym);
            u_roots = solve_expr(arena, u_poly, u_sym);
        }
        if u_roots.is_empty() {
            return false;
        }
        for u in u_roots {
            if is_zero_value(arena, u) {
                push_unique(arena, out, ExprId::ZERO);
            } else {
                let s = mk_fun(arena, FunKind::Sqrt, u);
                push_unique(arena, out, s);
                push_unique(arena, out, mk_neg(arena, s));
            }
        }
        return true;
    }
    if d == 3 {
        return solve_cubic_symbolic(arena, coeffs, out) && !out.is_empty();
    }
    if d == 4 {
        return solve_quartic_symbolic(arena, coeffs, out) && !out.is_empty();
    }
    if d <= 2 {
        solve_symbolic_poly(arena, coeffs, out);
        return !out.is_empty();
    }
    false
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
    // `c * f(g) = rhs` for a coefficient free of the variable: divide it out
    // and invert `f` on the scaled right-hand side.
    if arena.op(term) == Op::Mul {
        let children = arena.children_of(term);
        let mut dependent = None;
        let mut coeff: Vec<ExprId> = Vec::new();
        for &c in children {
            if depends_on(arena, c, var) {
                if dependent.is_some() {
                    return None;
                }
                dependent = Some(c);
            } else {
                coeff.push(c);
            }
        }
        let inner = dependent?;
        if coeff.is_empty() {
            return None;
        }
        let scale = mk_mul(arena, &coeff);
        if is_zero_value(arena, scale) {
            return None;
        }
        let scaled_rhs = mk_div(arena, rhs, scale);
        return invert_unary(arena, inner, scaled_rhs, var);
    }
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
                FunKind::Atan => vec![mk_fun(arena, FunKind::Tan, rhs)],
                FunKind::Asin => vec![mk_fun(arena, FunKind::Sin, rhs)],
                FunKind::Sinh => {
                    // asinh(c) = log(c + sqrt(c^2+1)).
                    let sq = mk_add(arena, &[mk_mul(arena, &[rhs, rhs]), ExprId::ONE]);
                    let root = mk_fun(arena, FunKind::Sqrt, sq);
                    vec![mk_fun(arena, FunKind::Log, mk_add(arena, &[rhs, root]))]
                }
                FunKind::Cosh => {
                    // acosh(c) = log(c + sqrt(c^2-1)), with the even ± branch.
                    let sq = mk_sub_expr(arena, mk_mul(arena, &[rhs, rhs]), ExprId::ONE);
                    let root = mk_fun(arena, FunKind::Sqrt, sq);
                    let a = mk_fun(arena, FunKind::Log, mk_add(arena, &[rhs, root]));
                    vec![a, mk_neg(arena, a)]
                }
                FunKind::Tanh => {
                    // atanh(c) = (log(1+c) - log(1-c))/2.
                    let half = arena.rat(base_region(), 1, 2);
                    let plus = mk_fun(arena, FunKind::Log, mk_add(arena, &[ExprId::ONE, rhs]));
                    let minus = mk_fun(arena, FunKind::Log, mk_sub_expr(arena, ExprId::ONE, rhs));
                    vec![mk_mul(arena, &[half, mk_sub_expr(arena, plus, minus)])]
                }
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
                let k = expr_rational(arena, exp);
                if let Some(k) = k {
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
                } else if is_zero_value(arena, rhs) {
                    // A symbolic exponent is not known to be positive.
                    return None;
                }
                // g^k = rhs => g = rhs^(1/k); even integer k gives both signs.
                let inv_expr = match k {
                    Some(k) => expr_rat(arena, r_div((1, 1), k)?),
                    None => mk_div(arena, ExprId::ONE, exp),
                };
                let root = mk_pow(arena, rhs, inv_expr);
                let mut out = Vec::new();
                push_unique(arena, &mut out, root);
                if let Some(k) = k {
                    if k.1 == 1 && k.0 % 2 == 0 {
                        push_unique(arena, &mut out, mk_neg(arena, root));
                    }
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
// Preprocessing rewrites (exact identities only)
// ----------------------------------------------------------------------

fn rewrite_post<F>(arena: &Arena, root: ExprId, f: &mut F) -> ExprId
where
    F: FnMut(&Arena, ExprId, &[ExprId]) -> Option<ExprId>,
{
    fn go<F>(arena: &Arena, id: ExprId, memo: &mut FxHashMap<ExprId, ExprId>, f: &mut F) -> ExprId
    where
        F: FnMut(&Arena, ExprId, &[ExprId]) -> Option<ExprId>,
    {
        if let Some(&hit) = memo.get(&id) {
            return hit;
        }
        let children = arena.children_of(id);
        if children.is_empty() {
            memo.insert(id, id);
            return id;
        }
        let new_children: Vec<ExprId> = children.iter().map(|&c| go(arena, c, memo, f)).collect();
        let out = f(arena, id, &new_children).unwrap_or_else(|| {
            if new_children == children {
                id
            } else {
                crate::engine::rebuild_node(arena, base_region(), id, &new_children)
            }
        });
        memo.insert(id, out);
        out
    }
    let mut memo = FxHashMap::default();
    go(arena, root, &mut memo, f)
}

/// sinh/cosh/tanh in terms of `exp`; tanh uses the double-angle argument so
/// the later exponential substitution sees only integer powers of one `u`.
fn rewrite_hyperbolic(arena: &Arena, root: ExprId) -> ExprId {
    rewrite_post(arena, root, &mut |arena, id, ch| {
        let kind = arena.fun_kind(id)?;
        if ch.len() != 1 {
            return None;
        }
        let z = ch[0];
        let two = arena.int(base_region(), 2);
        let half = arena.rat(base_region(), 1, 2);
        match kind {
            FunKind::Sinh | FunKind::Cosh => {
                let ez = mk_fun(arena, FunKind::Exp, z);
                let emz = mk_fun(arena, FunKind::Exp, mk_neg(arena, z));
                let body = if kind == FunKind::Sinh {
                    mk_sub_expr(arena, ez, emz)
                } else {
                    mk_add(arena, &[ez, emz])
                };
                Some(mk_mul(arena, &[half, body]))
            }
            FunKind::Tanh => {
                let two_z = mk_mul(arena, &[two, z]);
                let e2 = mk_fun(arena, FunKind::Exp, two_z);
                let num = mk_sub_expr(arena, e2, ExprId::ONE);
                let den = mk_add(arena, &[e2, ExprId::ONE]);
                Some(mk_div(arena, num, den))
            }
            _ => None,
        }
    })
}

/// `exp(a)*exp(b) -> exp(a+b)` at every product node.
fn combine_exp_products(arena: &Arena, root: ExprId) -> ExprId {
    rewrite_post(arena, root, &mut |arena, id, ch| {
        if arena.op(id) != Op::Mul {
            return None;
        }
        let mut args = Vec::new();
        let mut rest = Vec::new();
        for &c in ch {
            if arena.fun_kind(c) == Some(FunKind::Exp) {
                let a = arena.children_of(c);
                if a.len() == 1 {
                    args.push(a[0]);
                    continue;
                }
            }
            rest.push(c);
        }
        if args.len() < 2 {
            return None;
        }
        let sum = mk_add(arena, &args);
        rest.push(mk_fun(arena, FunKind::Exp, sum));
        Some(mk_mul(arena, &rest))
    })
}

/// `log(a) + log(b) -> log(a*b)` at every sum node.
fn combine_log_sums(arena: &Arena, root: ExprId) -> ExprId {
    rewrite_post(arena, root, &mut |arena, id, ch| {
        if arena.op(id) != Op::Add {
            return None;
        }
        let mut args = Vec::new();
        let mut rest = Vec::new();
        for &c in ch {
            if arena.fun_kind(c) == Some(FunKind::Log) {
                let a = arena.children_of(c);
                if a.len() == 1 {
                    args.push(a[0]);
                    continue;
                }
            }
            rest.push(c);
        }
        if args.len() < 2 {
            return None;
        }
        let product = mk_mul(arena, &args);
        rest.push(mk_fun(arena, FunKind::Log, product));
        Some(mk_add(arena, &rest))
    })
}

fn preprocess_equation(arena: &Arena, expr: ExprId) -> ExprId {
    let expr = rewrite_hyperbolic(arena, expr);
    let expr = combine_exp_products(arena, expr);
    let expr = combine_log_sums(arena, expr);
    expr
}

// ----------------------------------------------------------------------
// Common additive factor and exponential polynomialisation
// ----------------------------------------------------------------------

/// Factors of one `Add` term that depend on `var`, as a structural set.
fn dependent_factors(arena: &Arena, term: ExprId, var: SymbolId) -> Option<Vec<ExprId>> {
    let mut out = Vec::new();
    let factors = if arena.op(term) == Op::Mul {
        arena.children_of(term).to_vec()
    } else {
        vec![term]
    };
    for f in factors {
        if depends_on(arena, f, var) {
            out.push(f);
        }
    }
    Some(out)
}

/// Extract a common `var`-dependent multiplicative factor from every term of
/// an `Add` (for example `x` in `-a*x + 2*x*log(x)`).
fn common_additive_factor(arena: &Arena, add: ExprId, var: SymbolId) -> Option<(ExprId, ExprId)> {
    let terms = arena.children_of(add).to_vec();
    if terms.len() < 2 {
        return None;
    }
    let mut common: Vec<ExprId> = dependent_factors(arena, terms[0], var)?;
    if common.is_empty() {
        return None;
    }
    for &term in &terms[1..] {
        let factors = dependent_factors(arena, term, var)?;
        common.retain(|f| factors.iter().any(|g| g == f));
        if common.is_empty() {
            return None;
        }
    }
    // Only factor out one occurrence of each common base.
    let common_expr = mk_mul(arena, &common);
    if is_zero_value(arena, common_expr) {
        return None;
    }
    let mut rest = Vec::with_capacity(terms.len());
    for &term in &terms {
        if arena.op(term) != Op::Mul {
            return None;
        }
        let mut children = Vec::new();
        let mut removed = vec![false; common.len()];
        for &c in arena.children_of(term) {
            if let Some(pos) = common
                .iter()
                .enumerate()
                .position(|(i, &f)| !removed[i] && f == c)
            {
                removed[pos] = true;
            } else {
                children.push(c);
            }
        }
        if !removed.iter().all(|&r| r) {
            return None;
        }
        rest.push(if children.is_empty() {
            ExprId::ONE
        } else {
            mk_mul(arena, &children)
        });
    }
    let rest_expr = mk_add(arena, &rest);
    if is_zero_value(arena, rest_expr) || !depends_on(arena, rest_expr, var) {
        return None;
    }
    Some((common_expr, rest_expr))
}

/// Affine coefficients `(a, b)` of `arg = a*var + b` with both free of `var`.
fn affine_in_var(arena: &Arena, arg: ExprId, var: SymbolId) -> Option<(ExprId, ExprId)> {
    let coeffs = collect_poly(arena, arg, var)?;
    match coeffs.as_slice() {
        [b] => Some((ExprId::ZERO, *b)),
        [b, a] => {
            if depends_on(arena, *a, var) || depends_on(arena, *b, var) {
                None
            } else {
                Some((*a, *b))
            }
        }
        _ => None,
    }
}

fn collect_exp_atoms(arena: &Arena, root: ExprId) -> Vec<ExprId> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.fun_kind(id) == Some(FunKind::Exp) {
            out.push(id);
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    out
}

fn rational_positive(arena: &Arena, e: ExprId) -> Option<Q> {
    let (n, d) = expr_rational(arena, e)?;
    if n > 0 && d > 0 {
        Some((n, d))
    } else {
        None
    }
}

/// Whether `target = base^k` for an integer `k >= 1`.
fn integer_power_of(base: Q, target: Q) -> Option<u32> {
    let mut acc: Q = (1, 1);
    for k in 1..=64u32 {
        acc = r_mul(acc, base)?;
        if acc == target {
            return Some(k);
        }
        // Compare magnitudes to stop once past the target.
        if (acc.0 as i128) * (target.1 as i128) > (target.0 as i128) * (acc.1 as i128) {
            return None;
        }
    }
    None
}

/// Substitute a common exponential driver or a common numeric base and solve
/// the resulting polynomial in `u`.
fn try_exponential_substitution(
    arena: &Arena,
    eq: ExprId,
    var: SymbolId,
    depth: u8,
) -> Option<Vec<ExprId>> {
    if depth > MAX_SOLVE_DEPTH {
        return None;
    }
    let exp_atoms = collect_exp_atoms(arena, eq);
    if exp_atoms.len() >= 2 {
        if let Some(roots) = exp_mode_exp(arena, eq, var, &exp_atoms, depth) {
            return Some(roots);
        }
    }
    power_mode(arena, eq, var, depth)
}

fn exp_mode_exp(
    arena: &Arena,
    eq: ExprId,
    var: SymbolId,
    atoms: &[ExprId],
    depth: u8,
) -> Option<Vec<ExprId>> {
    let mut affines = Vec::with_capacity(atoms.len());
    let mut rational_coeffs: Vec<Q> = Vec::new();
    let mut symbolic: Option<ExprId> = None;
    for &atom in atoms {
        let arg = arena.children_of(atom).first().copied()?;
        let (a, b) = affine_in_var(arena, arg, var)?;
        if depends_on(arena, b, var) {
            return None;
        }
        if !is_zero_value(arena, a) {
            match expr_rational(arena, a) {
                Some(q) => rational_coeffs.push(q),
                None => match symbolic {
                    None => symbolic = Some(a),
                    Some(prev) => {
                        if !expr_eq(arena, prev, a) && !expr_eq(arena, prev, mk_neg(arena, a)) {
                            return None;
                        }
                    }
                },
            }
        }
        affines.push((a, b));
    }
    let c_expr = if let Some(sym) = symbolic {
        sym
    } else {
        if rational_coeffs.is_empty() {
            return None;
        }
        let all_int = rational_coeffs.iter().all(|q| q.1 == 1);
        let c = if all_int {
            (1, 1)
        } else {
            let den = rational_coeffs.iter().fold(1i128, |acc, q| {
                let g = rgcd(acc, q.1);
                acc / g * q.1
            });
            let mut g = 0i128;
            for q in &rational_coeffs {
                let scaled = q.0 * (den / q.1);
                g = rgcd(g, scaled.abs());
            }
            if g == 0 {
                return None;
            }
            (g, den)
        };
        expr_rat(arena, c)
    };
    if is_zero_value(arena, c_expr) {
        return None;
    }
    let c_q = expr_rational(arena, c_expr);
    let u_sym = solve_temp_symbol(arena, 2);
    let u_expr = arena.intern_sym(base_region(), u_sym);
    let mut pairs = Vec::with_capacity(atoms.len());
    for (&atom, (a, b)) in atoms.iter().zip(affines.iter()) {
        let k = if let (Some(cq), Some(aq)) = (c_q, expr_rational(arena, *a)) {
            let (kn, kd) = r_div(aq, cq)?;
            if kd != 1 {
                return None;
            }
            kn
        } else if expr_eq(arena, *a, c_expr) {
            1
        } else if expr_eq(arena, *a, mk_neg(arena, c_expr)) {
            -1
        } else {
            return None;
        };
        let power = if k == 0 {
            ExprId::ONE
        } else {
            mk_pow(arena, u_expr, arena.int(base_region(), k as i64))
        };
        let constant = if is_zero_value(arena, *b) {
            ExprId::ONE
        } else {
            mk_fun(arena, FunKind::Exp, *b)
        };
        pairs.push((atom, mk_mul(arena, &[power, constant])));
    }
    let reduced = xreplace(arena, base_region(), eq, &pairs);
    if depends_on(arena, reduced, var) {
        return None;
    }
    let (num, den) = as_numer_denom_flat(arena, reduced);
    if den == ExprId::ZERO {
        return None;
    }
    let coeffs = collect_poly(arena, num, u_sym)?;
    if coeffs.len() < 2 {
        return None;
    }
    let u_roots = solve_expr(arena, num, u_sym);
    if u_roots.is_empty() {
        return None;
    }
    let g = mk_mul(arena, &[c_expr, arena.intern_sym(base_region(), var)]);
    let mut out = Vec::new();
    for u in u_roots {
        if is_zero_value(arena, u) {
            continue;
        }
        if den != ExprId::ONE && subs(arena, den, &[(u_sym, u)]) == ExprId::ZERO {
            continue;
        }
        let exp_g = mk_fun(arena, FunKind::Exp, g);
        let sub_eq = mk_sub_expr(arena, exp_g, u);
        for r in solve_expr_inner(arena, sub_eq, var, depth + 1) {
            push_unique(arena, &mut out, r);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn power_mode(arena: &Arena, eq: ExprId, var: SymbolId, depth: u8) -> Option<Vec<ExprId>> {
    let mut atoms: Vec<(ExprId, Q, ExprId)> = Vec::new(); // (atom, base, exponent)
    let mut stack = vec![eq];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.op(id) == Op::Pow {
            let ch = arena.children_of(id);
            if ch.len() == 2 && depends_on(arena, ch[1], var) && !depends_on(arena, ch[0], var) {
                if let Some(base) = rational_positive(arena, ch[0]) {
                    atoms.push((id, base, ch[1]));
                } else {
                    return None;
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    if atoms.len() < 2 {
        return None;
    }
    let exponent = atoms[0].2;
    if atoms.iter().any(|(_, _, e)| *e != exponent) {
        return None;
    }
    // Choose the smallest numeric base for which every other base is an
    // integer power.
    let mut chosen: Option<(Q, Vec<u32>)> = None;
    for &(_, b, _) in &atoms {
        let mut powers = Vec::with_capacity(atoms.len());
        let mut ok = true;
        for &(_, base, _) in &atoms {
            match integer_power_of(b, base) {
                Some(k) => powers.push(k),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let smaller = chosen
                .as_ref()
                .map(|(prev, _)| b.0 * prev.1 < prev.0 * b.1)
                .unwrap_or(true);
            if smaller {
                chosen = Some((b, powers));
            }
        }
    }
    let (base, powers) = chosen?;
    let u_sym = solve_temp_symbol(arena, 3);
    let u_expr = arena.intern_sym(base_region(), u_sym);
    let mut pairs = Vec::with_capacity(atoms.len());
    for ((atom, _, _), k) in atoms.iter().zip(powers) {
        pairs.push((
            *atom,
            mk_pow(arena, u_expr, arena.int(base_region(), k as i64)),
        ));
    }
    let reduced = xreplace(arena, base_region(), eq, &pairs);
    if depends_on(arena, reduced, var) {
        return None;
    }
    let (num, den) = as_numer_denom_flat(arena, reduced);
    if den == ExprId::ZERO {
        return None;
    }
    collect_poly(arena, num, u_sym)?;
    let u_roots = solve_expr(arena, num, u_sym);
    if u_roots.is_empty() {
        return None;
    }
    let base_expr = expr_rat(arena, base);
    let base_pow = mk_pow(arena, base_expr, exponent);
    let mut out = Vec::new();
    for u in u_roots {
        if is_zero_value(arena, u) {
            continue;
        }
        if den != ExprId::ONE && subs(arena, den, &[(u_sym, u)]) == ExprId::ZERO {
            continue;
        }
        let sub_eq = mk_sub_expr(arena, base_pow, u);
        for r in solve_expr_inner(arena, sub_eq, var, depth + 1) {
            push_unique(arena, &mut out, r);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

// ----------------------------------------------------------------------
// Trigonometric normalisation
// ----------------------------------------------------------------------

/// `sin`/`cos` equations: a polynomial in one common trig atom, or a
/// homogeneous quadratic in `sin(g), cos(g)` normalised by `t = tan(g)`.
fn try_trig_substitution(
    arena: &Arena,
    eq: ExprId,
    var: SymbolId,
    depth: u8,
) -> Option<Vec<ExprId>> {
    if depth > MAX_SOLVE_DEPTH {
        return None;
    }
    let mut atoms: Vec<(ExprId, FunKind, ExprId)> = Vec::new();
    let mut stack = vec![eq];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(kind) = arena.fun_kind(id) {
            match kind {
                FunKind::Sin | FunKind::Cos => {
                    let arg = arena.children_of(id).first().copied()?;
                    if depends_on(arena, arg, var) {
                        atoms.push((id, kind, arg));
                    }
                }
                FunKind::Tan
                | FunKind::Cot
                | FunKind::Sec
                | FunKind::Csc
                | FunKind::Sinh
                | FunKind::Cosh
                | FunKind::Tanh => return None,
                _ => {}
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    if atoms.is_empty() {
        return None;
    }
    let arg0 = atoms[0].2;
    if atoms.iter().any(|(_, _, a)| *a != arg0) {
        return None;
    }
    // Case 1: all atoms are the same function -> polynomial in u = f(g).
    if atoms.iter().all(|(_, k, _)| *k == atoms[0].1) {
        let u_sym = solve_temp_symbol(arena, 5);
        let u_expr = arena.intern_sym(base_region(), u_sym);
        let pairs: Vec<(ExprId, ExprId)> = atoms.iter().map(|(id, _, _)| (*id, u_expr)).collect();
        let reduced = xreplace(arena, base_region(), eq, &pairs);
        if !depends_on(arena, reduced, var) {
            if let Some(coeffs) = collect_poly(arena, reduced, u_sym) {
                if coeffs.len() >= 2 && coeffs.len() <= 7 {
                    let u_roots = solve_expr(arena, reduced, u_sym);
                    let kind = atoms[0].1;
                    let mut out = Vec::new();
                    for u in u_roots {
                        let fun = mk_fun(arena, kind, arg0);
                        let sub_eq = mk_sub_expr(arena, fun, u);
                        for r in solve_expr_inner(arena, sub_eq, var, depth + 1) {
                            push_unique(arena, &mut out, r);
                        }
                    }
                    if !out.is_empty() {
                        return Some(out);
                    }
                }
            }
        }
    }
    // Case 2: homogeneous quadratic A*sin^2 + B*sin*cos + C*cos^2 = 0.
    if arena.op(eq) != Op::Add {
        return None;
    }
    let mut a: Option<ExprId> = None;
    let mut b: Option<ExprId> = None;
    let mut c: Option<ExprId> = None;
    for &term in arena.children_of(eq) {
        let (coeff, factors) = split_term_factors(arena, term);
        let mut sin = 0i64;
        let mut cos = 0i64;
        for f in factors {
            if arena.fun_kind(f) == Some(FunKind::Sin) {
                sin += 1;
            } else if arena.fun_kind(f) == Some(FunKind::Cos) {
                cos += 1;
            } else if arena.op(f) == Op::Pow {
                let ch = arena.children_of(f);
                if ch.len() == 2 {
                    let e = i64::try_from(expr_rational(arena, ch[1])?.0).ok()?;
                    if arena.fun_kind(ch[0]) == Some(FunKind::Sin) {
                        sin += e;
                    } else if arena.fun_kind(ch[0]) == Some(FunKind::Cos) {
                        cos += e;
                    } else {
                        return None;
                    }
                } else {
                    return None;
                }
            } else {
                return None;
            }
        }
        if sin + cos != 2 {
            return None;
        }
        let coeff = coeff.unwrap_or(ExprId::ONE);
        if depends_on(arena, coeff, var) {
            return None;
        }
        match (sin, cos) {
            (2, 0) => a = Some(add_or(arena, coeff, a)),
            (1, 1) => b = Some(add_or(arena, coeff, b)),
            (0, 2) => c = Some(add_or(arena, coeff, c)),
            _ => return None,
        }
    }
    let a = a?;
    let b = b.unwrap_or(ExprId::ZERO);
    let c = c?;
    let tan_g = mk_fun(arena, FunKind::Tan, arg0);
    let u_sym = solve_temp_symbol(arena, 6);
    let quad = [c, b, a];
    let mut t_roots = Vec::new();
    solve_symbolic_coeffs(arena, &quad, u_sym, depth + 1, &mut t_roots);
    if t_roots.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for t in t_roots {
        let sub_eq = mk_sub_expr(arena, tan_g, t);
        for r in solve_expr_inner(arena, sub_eq, var, depth + 1) {
            push_unique(arena, &mut out, r);
        }
    }
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn add_or(arena: &Arena, value: ExprId, slot: Option<ExprId>) -> ExprId {
    match slot {
        None => value,
        Some(prev) => mk_add(arena, &[prev, value]),
    }
}

/// `(numeric coefficient, trig factors)` of one additive term.
fn split_term_factors(arena: &Arena, term: ExprId) -> (Option<ExprId>, Vec<ExprId>) {
    if arena.op(term) != Op::Mul {
        return (None, vec![term]);
    }
    let children = arena.children_of(term);
    let mut coeff = None;
    let mut factors = Vec::new();
    for &c in children {
        if arena.coeff_of(c).is_some() || arena.op(c) == Op::Rat {
            coeff = Some(c);
        } else {
            factors.push(c);
        }
    }
    (coeff, factors)
}

// ----------------------------------------------------------------------
// Radical isolation / fractional-power substitution
// ----------------------------------------------------------------------

fn fractional_power(arena: &Arena, id: ExprId) -> Option<(ExprId, Q)> {
    match arena.op(id) {
        Op::Fun if arena.fun_kind(id) == Some(FunKind::Sqrt) => {
            Some((arena.children_of(id).first().copied()?, (1, 2)))
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let (n, d) = expr_rational(arena, ch[1])?;
            if d > 1 {
                Some((ch[0], (n, d)))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn contains_radical(arena: &Arena, root: ExprId, var: SymbolId) -> bool {
    let mut stack = vec![root];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some((base, _)) = fractional_power(arena, id) {
            if depends_on(arena, base, var) {
                return true;
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

fn try_radical_isolation(
    arena: &Arena,
    f: ExprId,
    var: SymbolId,
    depth: u8,
) -> Option<Vec<ExprId>> {
    if arena.op(f) != Op::Add {
        return None;
    }
    let terms = arena.children_of(f).to_vec();
    let mut radical: Option<ExprId> = None;
    let mut rest = Vec::with_capacity(terms.len());
    for &term in &terms {
        if contains_radical(arena, term, var) {
            if radical.is_some() {
                return None;
            }
            radical = Some(term);
        } else {
            rest.push(term);
        }
    }
    let rad = radical?;
    let rhs = mk_neg(arena, mk_add(arena, &rest));
    let squared = mk_sub_expr(
        arena,
        mk_pow(arena, rad, arena.int(base_region(), 2)),
        mk_pow(arena, rhs, arena.int(base_region(), 2)),
    );
    let squared = simplify_fast(arena, squared);
    let roots = solve_expr_inner(arena, squared, var, depth + 1);
    if roots.is_empty() {
        None
    } else {
        Some(roots)
    }
}

fn x_exponent(arena: &Arena, id: ExprId, var_expr: ExprId) -> Option<Q> {
    if id == var_expr {
        return Some((1, 1));
    }
    match arena.op(id) {
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let base = x_exponent(arena, ch[0], var_expr)?;
            let (n, d) = expr_rational(arena, ch[1])?;
            r_mul(base, (n, d))
        }
        Op::Fun if arena.fun_kind(id) == Some(FunKind::Sqrt) => {
            let base = x_exponent(arena, *arena.children_of(id).first()?, var_expr)?;
            r_mul(base, (1, 2))
        }
        Op::Mul => {
            let mut exp: Q = (0, 1);
            let mut seen_dep = false;
            for &c in arena.children_of(id) {
                if let Some(e) = x_exponent(arena, c, var_expr) {
                    if seen_dep {
                        return None;
                    }
                    seen_dep = true;
                    exp = e;
                }
            }
            if seen_dep {
                Some(exp)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn try_radical_substitution(
    arena: &Arena,
    f: ExprId,
    var: SymbolId,
    depth: u8,
) -> Option<Vec<ExprId>> {
    let var_expr = arena.intern_sym(base_region(), var);
    let mut denominators: Vec<i128> = Vec::new();
    let mut found = false;
    let mut stack = vec![f];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some((_, (_, d))) = fractional_power(arena, id) {
            // Nested radicals must all be fractional powers of `x`; use the
            // composed exponent so `sqrt(sqrt(x))` contributes 1/4.
            let exponent = x_exponent(arena, id, var_expr)?;
            if exponent.1 <= 1 {
                return None;
            }
            denominators.push(exponent.1);
            found = true;
            let _ = d;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    if !found {
        return None;
    }
    let mut l = 1i128;
    for d in denominators {
        l = l / rgcd(l, d) * d;
    }
    if !(2..=6).contains(&l) {
        return None;
    }
    let u_sym = solve_temp_symbol(arena, 4);
    let u_expr = arena.intern_sym(base_region(), u_sym);
    let power = mk_pow(arena, u_expr, arena.int(base_region(), l as i64));
    let substituted = subs(arena, f, &[(var, power)]);
    let substituted = crate::powdenest(arena, substituted, zym_core::Assumptions::default(), true);
    let coeffs = collect_poly(arena, substituted, u_sym)?;
    if coeffs.len() < 2 || coeffs.len() > 9 {
        return None;
    }
    let u_roots = solve_expr(arena, substituted, u_sym);
    if u_roots.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for u in u_roots {
        let x = mk_pow(arena, u, arena.int(base_region(), l as i64));
        push_unique(arena, &mut out, x);
    }
    let _ = depth;
    if out.is_empty() {
        None
    } else {
        Some(out)
    }
}

fn has_fractional_or_variable_power(arena: &Arena, root: ExprId, var: SymbolId) -> bool {
    let mut stack = vec![root];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        match arena.op(id) {
            Op::Fun if arena.fun_kind(id) == Some(FunKind::Sqrt) => return true,
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    if depends_on(arena, ch[1], var) && depends_on(arena, ch[0], var) {
                        return true;
                    }
                    if let Some((_, d)) = expr_rational(arena, ch[1]) {
                        if d > 1 {
                            return true;
                        }
                    }
                }
            }
            _ => {}
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

/// Deterministic bounded real scan used only for equations whose exponent or
/// radical structure defeats the symbolic engines. It is not a root-finding
/// substitute: it reports a candidate only when the exact integer point makes
/// the original residual numerically zero, and the caller re-validates it.
fn try_numeric_scan(arena: &Arena, expr: ExprId, var: SymbolId) -> Vec<ExprId> {
    if !has_fractional_or_variable_power(arena, expr, var) {
        return Vec::new();
    }
    let x_expr = arena.intern_sym(base_region(), var);
    let Ok(program) = zym_jit::ir::compile(
        arena,
        &[x_expr],
        &[expr],
        zym_jit::ir::CompileConfig::default(),
    ) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut scratch = vec![0.0f64; program.scratch_len()];
    for i in -64i64..=256 {
        let x = i as f64;
        let mut value = [0.0f64];
        if zym_jit::interp::eval_scalar(&program, &[x], &mut value, &mut scratch).is_err() {
            continue;
        }
        if value[0].is_finite() && value[0].abs() <= 1e-7 {
            push_unique(arena, &mut out, arena.int(base_region(), i));
            if out.len() >= 16 {
                break;
            }
        }
    }
    out
}

// ----------------------------------------------------------------------
// Composite shell stripping
// ----------------------------------------------------------------------

/// Fixed slots for shell/exponential substitutions. The names are interned at
/// most once each, so repeated solves never grow the global symbol table.
const SOLVE_TEMP_NAMES: [&str; 8] = [
    "__zym_solve_u0",
    "__zym_solve_u1",
    "__zym_solve_u2",
    "__zym_solve_u3",
    "__zym_solve_u4",
    "__zym_solve_u5",
    "__zym_solve_u6",
    "__zym_solve_u7",
];

fn solve_temp_symbol(arena: &Arena, slot: usize) -> SymbolId {
    let name = SOLVE_TEMP_NAMES[slot.min(SOLVE_TEMP_NAMES.len() - 1)];
    match arena.symbols.lookup(name) {
        Some(sym) => sym,
        None => arena.symbol(name),
    }
}

/// A monomial `c*x^k` with `c` free of `x` and `k > 0`; such a node is left to
/// the polynomial solver rather than being picked as a shell.
fn is_simple_monomial(
    arena: &Arena,
    id: ExprId,
    var: SymbolId,
    dep: &FxHashMap<ExprId, bool>,
) -> bool {
    if !dep.get(&id).copied().unwrap_or(false) {
        return false;
    }
    match arena.op(id) {
        Op::Sym => arena.node(id).payload == var.0,
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 || !is_simple_monomial(arena, ch[0], var, dep) {
                return false;
            }
            matches!(expr_rational(arena, ch[1]), Some((n, 1)) if n > 0)
        }
        Op::Mul => {
            let mut dependent = None;
            for &c in arena.children_of(id) {
                if dep.get(&c).copied().unwrap_or(false) {
                    if dependent.is_some() {
                        return false;
                    }
                    dependent = Some(c);
                }
            }
            dependent.is_some_and(|c| is_simple_monomial(arena, c, var, dep))
        }
        _ => false,
    }
}

/// Finds the deepest compound subexpression `g(x)` under the unique dependent
/// spine of `expr`, and returns `(g, F(u), u)` with `F` obtained by replacing
/// `g` with a fixed-slot temporary `u`.
///
/// `F` is accepted only when it is polynomial in `u` of degree at least two:
/// a linear shell is exactly the unary-inversion case and recursing through it
/// would rebuild the same equation.
fn find_compound_shell(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    slot: usize,
) -> Option<(ExprId, ExprId, SymbolId)> {
    let dep = var_dep_map(arena, expr, var);
    let mut node = expr;
    let mut candidate: Option<ExprId> = None;
    loop {
        let children = arena.children_of(node);
        let mut dependent: Option<ExprId> = None;
        let mut count = 0usize;
        for &c in children {
            if dep.get(&c).copied().unwrap_or(false) {
                count += 1;
                dependent = Some(c);
            }
        }
        if count != 1 {
            break;
        }
        let child = dependent?;
        if is_simple_monomial(arena, child, var, &dep) {
            break;
        }
        candidate = Some(child);
        node = child;
    }
    let g = candidate?;
    if arena.count_ops(g) <= 1 {
        return None;
    }
    let u_sym = solve_temp_symbol(arena, slot);
    let u_expr = arena.intern_sym(base_region(), u_sym);
    let f_u = xreplace(arena, base_region(), expr, &[(g, u_expr)]);
    if depends_on(arena, f_u, var) || !depends_on(arena, f_u, u_sym) {
        return None;
    }
    let coeffs = collect_poly(arena, f_u, u_sym)?;
    if coeffs.len() < 3 {
        return None;
    }
    Some((g, f_u, u_sym))
}

// ----------------------------------------------------------------------
// Single-equation router
// ----------------------------------------------------------------------

fn solve_expr_inner(arena: &Arena, eq: ExprId, var: SymbolId, depth: u8) -> Vec<ExprId> {
    let mut out = Vec::new();
    if depth > MAX_SOLVE_DEPTH || eq == ExprId::ZERO || !depends_on(arena, eq, var) {
        return out;
    }
    // 0. Composite shell: solve the outer equation in `u = g(x)`, then invert
    // each `g(x) = u_i`. Runs before any expansion so a cubic shell never
    // becomes a degree-15 expanded polynomial with algebraic coefficients.
    if let Some((g, f_u, u_sym)) = find_compound_shell(arena, eq, var, depth as usize) {
        let u_roots = solve_expr(arena, f_u, u_sym);
        for u in u_roots {
            let sub_eq = mk_sub_expr(arena, g, u);
            for r in solve_expr_inner(arena, sub_eq, var, depth + 1) {
                push_unique(arena, &mut out, r);
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    let f = eq;

    // Rational equations are solved through their numerator at every
    // recursion depth: inverting `exp`/`log` often produces a quotient such as
    // `(x-z)/y - log(2)` that no polynomial extractor can see directly.
    if arena.meta(f).feat_mask & zym_core::FeatFlags::HAS_NON_POS_INT_POW != 0 {
        let (num, den) = as_numer_denom_flat(arena, f);
        if den != ExprId::ONE && den != ExprId::ZERO && depends_on(arena, den, var) {
            let num = expand(arena, num);
            if num != f {
                for r in solve_expr_inner(arena, num, var, depth + 1) {
                    if subs(arena, den, &[(var, r)]) != ExprId::ZERO {
                        push_unique(arena, &mut out, r);
                    }
                }
                if !out.is_empty() {
                    return out;
                }
            }
        }
    }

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

    // 2b. Exponential polynomialisation: a common `exp(g)` driver or a common
    // numeric base turns `2^x + 4^x` / `sinh + tanh` into a polynomial in one
    // temporary `u`.
    if let Some(roots) = try_exponential_substitution(arena, f, var, depth) {
        for r in roots {
            push_unique(arena, &mut out, r);
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2c. Isolate one radical and square, or substitute `x = u^L` when every
    // fractional power shares the base `x`.
    if let Some(roots) = try_radical_isolation(arena, f, var, depth) {
        for r in roots {
            push_unique(arena, &mut out, r);
        }
        if !out.is_empty() {
            return out;
        }
    }
    if let Some(roots) = try_radical_substitution(arena, f, var, depth) {
        for r in roots {
            push_unique(arena, &mut out, r);
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 2d. sin/cos normalisation: a polynomial in one common trig atom, or a
    // homogeneous quadratic normalised by t = tan(g).
    if let Some(roots) = try_trig_substitution(arena, f, var, depth) {
        for r in roots {
            push_unique(arena, &mut out, r);
        }
        if !out.is_empty() {
            return out;
        }
    }

    // 3-pre. Zero-MPoly collector. Binomial and even shapes are solved
    // before the generic rational factor/Cardano path so `u^3 - 7` yields
    // `7^(1/3)` times unit roots instead of a quadratic-radical Cardano
    // expansion. Algebraic (non-rational) coefficients never reach MPoly.
    if let Some(coeffs) = collect_poly(arena, f, var) {
        let d = coeffs.len() - 1;
        let middle_zero = d >= 2 && coeffs[1..d].iter().all(|&c| is_zero_value(arena, c));
        let even = d >= 4
            && d % 2 == 0
            && coeffs
                .iter()
                .skip(1)
                .step_by(2)
                .all(|&c| is_zero_value(arena, c));
        if middle_zero || even {
            if solve_symbolic_coeffs(arena, &coeffs, var, depth, &mut out) && !out.is_empty() {
                return out;
            }
        }
        if d >= 3 && coeffs.iter().any(|&c| expr_rational(arena, c).is_none()) {
            // Algebraic coefficients factor cleanly over Q(sqrt(d)); prefer
            // that over the much larger Cardano/Ferrari radicals.
            if let Some(roots) = try_algebraic_factor(arena, &coeffs, var, depth) {
                for r in roots {
                    push_unique(arena, &mut out, r);
                }
                if !out.is_empty() {
                    return out;
                }
            }
            if solve_symbolic_coeffs(arena, &coeffs, var, depth, &mut out) && !out.is_empty() {
                return out;
            }
        }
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
    // 3c. Zero-MPoly DAG collector: any 1-64 degree polynomial with symbolic
    // or algebraic coefficients (sqrt(2), a, y, ...). Binomial and even
    // reductions run before the generic degree-1/2 closed forms.
    if let Some(coeffs) = collect_poly(arena, f, var) {
        if let Some(factor_roots) = try_algebraic_factor(arena, &coeffs, var, depth) {
            for r in factor_roots {
                push_unique(arena, &mut out, r);
            }
            if !out.is_empty() {
                return out;
            }
        }
        if solve_symbolic_coeffs(arena, &coeffs, var, depth, &mut out) && !out.is_empty() {
            return out;
        }
    }

    // 4. Unary-function inversion: isolate `term + rest = 0`.
    if arena.op(f) == Op::Add {
        // A common dependent factor (`x` in `-a*x + 2*x*log(x)`) splits the
        // product first; the x = 0 branch is later rejected by the original
        // domain check.
        if let Some((common, rest)) = common_additive_factor(arena, f, var) {
            for r in solve_expr_inner(arena, common, var, depth + 1) {
                push_unique(arena, &mut out, r);
            }
            for r in solve_expr_inner(arena, rest, var, depth + 1) {
                push_unique(arena, &mut out, r);
            }
            if !out.is_empty() {
                return out;
            }
        }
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
    // Last structural fallback: an expanded form can expose like-term
    // cancellation or a factor split the raw shape hides. Keep the raw pass
    // first so products and shells are never destroyed by eager expansion.
    if depth == 0 {
        let expanded = expand(arena, eq);
        if expanded != eq {
            for r in solve_expr_inner(arena, expanded, var, 1) {
                push_unique(arena, &mut out, r);
            }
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

/// Reject real candidates at a true logarithm singularity. A negative log
/// argument is *defined* in the complex principal branch (`log(-1) = I*pi`),
/// so only a zero argument is rejected here; the residual check decides the
/// rest.
fn domain_valid(arena: &Arena, original: ExprId, var: SymbolId, root: ExprId) -> bool {
    let mut stack = vec![original];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.op(id) == Op::Fun && arena.fun_kind(id) == Some(FunKind::Log) {
            if let Some(&arg) = arena.children_of(id).first() {
                let at = subs(arena, arg, &[(var, root)]);
                if is_zero_value(arena, at) {
                    return false;
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    true
}

/// Whether the original equation contains a logarithm or a radical, the two
/// shapes whose residuals need the complex evaluator.
fn has_log_or_radical(arena: &Arena, root: ExprId) -> bool {
    let mut stack = vec![root];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.op(id) == Op::Fun
            && matches!(arena.fun_kind(id), Some(FunKind::Log | FunKind::Sqrt))
        {
            return true;
        }
        if let Op::Pow = arena.op(id) {
            let ch = arena.children_of(id);
            if ch.len() == 2 {
                if let Some((_, d)) = expr_rational(arena, ch[1]) {
                    if d > 1 {
                        return true;
                    }
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

/// Microsecond first-level screen for log/radical equations with free
/// parameters: evaluate the residual at two deterministic upper-half-plane
/// complex points. A candidate is rejected only when *both* points give a
/// clearly non-zero residual, so branch-sensitive but valid roots survive.
fn two_point_screen(arena: &Arena, original: ExprId, var: SymbolId, root: ExprId) -> bool {
    if !has_log_or_radical(arena, original) {
        return true;
    }
    let residual = subs(arena, original, &[(var, root)]);
    let mut symbols = free_symbols(arena, residual);
    if symbols.is_empty() {
        return true;
    }
    symbols.sort_by_key(|s| arena.symbols.name(*s).to_string());
    let inputs: Vec<ExprId> = symbols
        .iter()
        .map(|&s| arena.intern_sym(base_region(), s))
        .collect();
    let Ok(program) = zym_jit::ir::compile(
        arena,
        &inputs,
        &[residual],
        zym_jit::ir::CompileConfig::default(),
    ) else {
        return true;
    };
    const POINTS: [[f64; 2]; 2] = [[0.65, 0.40], [0.35, 0.55]];
    let mut clearly_nonzero = 0usize;
    let mut scratch = vec![[0.0f64, 0.0f64]; program.scratch_len()];
    for point in POINTS {
        let values = vec![point; inputs.len()];
        let mut out = [[0.0f64, 0.0f64]];
        if zym_jit::interp::eval_complex(&program, &values, &mut out, &mut scratch).is_err() {
            return true;
        }
        let (re, im) = (out[0][0], out[0][1]);
        if !re.is_finite() || !im.is_finite() {
            return true;
        }
        let magnitude = (re * re + im * im).sqrt();
        if magnitude <= 1e-6 {
            return true;
        }
        if magnitude > 1e-3 {
            clearly_nonzero += 1;
        }
    }
    clearly_nonzero < 2
}

fn candidate_valid(arena: &Arena, original: ExprId, var: SymbolId, root: ExprId) -> bool {
    if !domain_valid(arena, original, var, root) {
        return false;
    }
    if !two_point_screen(arena, original, var, root) {
        return false;
    }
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
            // A NaN from the real-only evaluator is inconclusive: complex
            // roots legitimately evaluate through the imaginary branch.
            Ok(v) if v.is_nan() => {}
            Ok(v) if v.is_finite() => return v.abs() <= 1e-9,
            Ok(_) => return false,
            Err(_) => {}
        }
        // The real evaluator returns NaN on complex-valued residuals (for
        // example `log(x-3)` at a negative real root). Only log/radical
        // equations use the complex interpreter: casus-irreducibilis cubic
        // formulas legitimately evaluate through branch-dependent cube roots.
        if has_log_or_radical(arena, original) {
            if let Some([re, im]) = eval_complex_expr(arena, simplified) {
                return (re * re + im * im).sqrt() <= 1e-6;
            }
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
    let original = eq;
    let eq = preprocess_equation(arena, eq);
    let finish = |roots: Vec<ExprId>| -> Vec<ExprId> {
        let mut out = Vec::with_capacity(roots.len());
        for r in roots {
            // Closed-form roots can spell `(-1)^(1/2)`; canonicalize the
            // principal unit power to `I` (and collect like terms) before the
            // domain check and deduplication.
            let r = simplify_fast(arena, r);
            if candidate_valid(arena, original, var, r) {
                push_unique(arena, &mut out, r);
            }
        }
        out
    };

    // Structural pass first: shells, products, unary inversions and the
    // symbolic polynomial collector all need the *unexpanded* DAG.
    let raw_roots = solve_expr_inner(arena, eq, var, 0);
    let raw = finish(raw_roots);
    if !raw.is_empty() {
        return raw;
    }
    // A rational equation is solved through its numerator, with the
    // denominator's zeros (and the original equation's domain) filtered out.
    // Solving the distributed form `x/(x+2) - 2/(x+2)` directly produces no
    // candidate because the variable is trapped inside both summands.
    if arena.meta(eq).feat_mask & zym_core::FeatFlags::HAS_NON_POS_INT_POW != 0 {
        let (num, den) = as_numer_denom_flat(arena, eq);
        if den != ExprId::ONE && den != ExprId::ZERO && depends_on(arena, den, var) {
            let num = expand(arena, num);
            let roots: Vec<ExprId> = solve_expr_inner(arena, num, var, 0)
                .into_iter()
                .filter(|&r| subs(arena, den, &[(var, r)]) != ExprId::ZERO)
                .collect();
            let roots = finish(roots);
            if !roots.is_empty() {
                return roots;
            }
        }
    }
    // Exact cancellation of removable denominator factors; validation still
    // uses the original expression so 1/(x-1) points never become roots.
    let reduced = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cancel(arena, eq)))
        .unwrap_or(ExprId::ZERO);
    if reduced != ExprId::ZERO && reduced != eq {
        let roots = finish(solve_expr_inner(arena, reduced, var, 0));
        if !roots.is_empty() {
            return roots;
        }
    }
    // Bounded real scan for variable-exponent/fractional-power equations that
    // have no symbolic inverse (`x^(2/x) = 2`). Candidates are exact integers
    // and are still validated against the original equation.
    finish(try_numeric_scan(arena, eq, var))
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
    // Substitution through an exotic intermediate radical can hit a
    // canonicalisation assertion in the core builder; the residual check is
    // only advisory, so treat that as inconclusive rather than aborting the
    // whole system solve.
    let value =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| subs(arena, expr, &pairs)))
            .ok()?;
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

fn rat_poly_from_expr(arena: &Arena, root: ExprId, var: SymbolId) -> Option<(Vec<Rat>, Vec<Rat>)> {
    let mut memo: HashMap<ExprId, (Vec<Rat>, Vec<Rat>)> = HashMap::new();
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
        let pair: (Vec<Rat>, Vec<Rat>) = match node.op() {
            Op::Zero => (Vec::new(), vec![(1, 1)]),
            Op::Int | Op::Rat => (vec![expr_rational(arena, id)?], vec![(1, 1)]),
            Op::Sym => {
                if node.payload == var.0 {
                    (vec![(0, 1), (1, 1)], vec![(1, 1)])
                } else {
                    return None;
                }
            }
            Op::Add => {
                let mut acc_p: Vec<Rat> = Vec::new();
                let mut acc_q: Vec<Rat> = vec![(1, 1)];
                for &c in children {
                    let (cp, cq) = memo.get(&c)?;
                    let left = poly_mul(&acc_p, cq)?;
                    let right = poly_mul(cp, &acc_q)?;
                    acc_p = poly_add(&left, &right)?;
                    acc_q = poly_mul(&acc_q, cq)?;
                    if acc_p.len() > MAX_DEGREE || acc_q.len() > MAX_DEGREE {
                        return None;
                    }
                }
                (acc_p, acc_q)
            }
            Op::Mul => {
                let mut acc_p: Vec<Rat> = vec![(1, 1)];
                let mut acc_q: Vec<Rat> = vec![(1, 1)];
                for &c in children {
                    let (cp, cq) = memo.get(&c)?;
                    acc_p = poly_mul(&acc_p, cp)?;
                    acc_q = poly_mul(&acc_q, cq)?;
                    if acc_p.len() > MAX_DEGREE || acc_q.len() > MAX_DEGREE {
                        return None;
                    }
                }
                (acc_p, acc_q)
            }
            Op::Pow => {
                if children.len() != 2 {
                    return None;
                }
                let e = expr_rational(arena, children[1])?;
                if e.1 != 1 || e.0.unsigned_abs() > (MAX_DEGREE * 4) as u128 {
                    return None;
                }
                let (bp, bq) = memo.get(&children[0])?;
                if e.0 == 0 {
                    if bp.is_empty() {
                        return None;
                    }
                    (vec![(1, 1)], vec![(1, 1)])
                } else if e.0 > 0 {
                    (poly_pow(bp, e.0 as u32)?, poly_pow(bq, e.0 as u32)?)
                } else {
                    if bp.is_empty() {
                        return None;
                    }
                    let k = (-e.0) as u32;
                    (poly_pow(bq, k)?, poly_pow(bp, k)?)
                }
            }
            Op::Fun | Op::Ext => return None,
        };
        if pair.0.len() > MAX_DEGREE || pair.1.len() > MAX_DEGREE || pair.1.is_empty() {
            return None;
        }
        memo.insert(id, (trim(pair.0), trim(pair.1)));
    }
    memo.remove(&root)
}

fn pick_rational_test_point(lo: Option<f64>, hi: Option<f64>) -> Option<Coeff8> {
    match (lo, hi) {
        (None, None) => Some(Coeff8::ZERO),
        (None, Some(b)) => {
            let v = (b.floor() - 1.0).clamp(-1_000_000.0, 1_000_000.0) as i64;
            if (v as f64) < b {
                Coeff8::from_small_int(v)
            } else {
                None
            }
        }
        (Some(a), None) => {
            let v = (a.ceil() + 1.0).clamp(-1_000_000.0, 1_000_000.0) as i64;
            if (v as f64) > a {
                Coeff8::from_small_int(v)
            } else {
                None
            }
        }
        (Some(a), Some(b)) => {
            if !(a.is_finite() && b.is_finite() && a < b) {
                return None;
            }
            let k = (a.floor() as i64).saturating_add(1);
            if (k as f64) > a && (k as f64) < b {
                if let Some(c) = Coeff8::from_small_int(k) {
                    return Some(c);
                }
            }
            let mid = 0.5 * (a + b);
            for den in [2u32, 4, 8, 16, 64, 256, 1024, 4096, 16384, 65536] {
                let num = (mid * den as f64).round();
                let x = num / den as f64;
                if x > a && x < b && num.abs() <= (i32::MAX / 2) as f64 {
                    if let Some(c) = Coeff8::from_small_rat(num as i32, den) {
                        return Some(c);
                    }
                }
            }
            None
        }
    }
}

fn solve_poly_inequality_coeffs(
    arena: &Arena,
    op: RelOp,
    mut f: Vec<Rat>,
    var: SymbolId,
) -> ExprId {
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

fn solve_rational_inequality(
    arena: &Arena,
    op: RelOp,
    lhs: ExprId,
    rhs: ExprId,
    var: SymbolId,
) -> Option<ExprId> {
    let (p1, q1) = rat_poly_from_expr(arena, lhs, var)?;
    let (p2, q2) = rat_poly_from_expr(arena, rhs, var)?;
    let num0 = poly_sub(&poly_mul(&p1, &q2)?, &poly_mul(&p2, &q1)?)?;
    let den = trim(poly_mul(&q1, &q2)?);
    if den.is_empty() {
        return Some(arena.empty_set());
    }
    if den.len() == 1 {
        let scale = (den[0].1, den[0].0);
        let mut scaled = Vec::with_capacity(num0.len());
        for &c in &num0 {
            scaled.push(rmul(c, scale)?);
        }
        return Some(solve_poly_inequality_coeffs(arena, op, trim(scaled), var));
    }

    let negate = matches!(op, RelOp::Gt | RelOp::Ge);
    let num: Vec<Rat> = if negate {
        num0.into_iter().map(rneg).collect()
    } else {
        num0
    };
    let mode = match op {
        RelOp::Lt | RelOp::Gt => Mode::Lt,
        RelOp::Le | RelOp::Ge => Mode::Le,
        RelOp::Eq => Mode::Eq,
        RelOp::Ne => Mode::Ne,
    };

    let q_roots = general_real_roots(arena, &den, var)?;
    let k = base();
    let neg_inf = arena.neg_infinity();
    let inf = arena.infinity();

    if num.is_empty() {
        return Some(match mode {
            Mode::Lt | Mode::Ne => arena.empty_set(),
            Mode::Le | Mode::Eq => {
                if q_roots.is_empty() {
                    arena.universal_set()
                } else {
                    let nq = q_roots.len();
                    let mut parts = Vec::with_capacity(nq + 1);
                    for i in 0..=nq {
                        let lo = if i == 0 { neg_inf } else { q_roots[i - 1].expr };
                        let hi = if i == nq { inf } else { q_roots[i].expr };
                        parts.push(arena.interval(k, lo, hi, true, true));
                    }
                    arena.set_union(k, &parts)
                }
            }
        });
    }

    let p_roots = general_real_roots(arena, &num, var)?;
    struct CritPoint {
        root: GeneralRoot,
        is_pole: bool,
    }
    let mut crit: Vec<CritPoint> = q_roots
        .into_iter()
        .map(|root| CritPoint {
            root,
            is_pole: true,
        })
        .collect();
    for pr in p_roots {
        let same_as_pole = crit.iter().any(|c| {
            c.root.expr == pr.expr
                || (c.root.value - pr.value).abs() <= 1e-9 * c.root.value.abs().max(1.0)
        });
        if !same_as_pole {
            crit.push(CritPoint {
                root: pr,
                is_pole: false,
            });
        }
    }
    crit.zym_stable_by(|a, b| a.root.value.total_cmp(&b.root.value));

    let m = crit.len();
    let p_mp = mpoly_from_rat_coeffs(arena, &num)?;
    let q_mp = mpoly_from_rat_coeffs(arena, &den)?;
    let dense_num = dense_coeffs_in(&p_mp, 0, arena)?;
    let dense_den = dense_coeffs_in(&q_mp, 0, arena)?;
    let big = &arena.base_big;

    let mut signs = Vec::with_capacity(m + 1);
    for i in 0..=m {
        let lo = (i > 0).then(|| crit[i - 1].root.value);
        let hi = (i < m).then(|| crit[i].root.value);
        let t = pick_rational_test_point(lo, hi)?;
        let sn = dense_sign_at(&dense_num, t, big);
        let sd = dense_sign_at(&dense_den, t, big);
        if sn == 0 || sd == 0 {
            return None;
        }
        signs.push(sn * sd);
    }

    Some(match mode {
        Mode::Eq => {
            let pts: Vec<ExprId> = crit
                .iter()
                .filter(|c| !c.is_pole)
                .map(|c| c.root.expr)
                .collect();
            arena.finite_set(k, &pts)
        }
        Mode::Ne => {
            if m == 0 {
                arena.universal_set()
            } else {
                let mut parts = Vec::with_capacity(m + 1);
                for i in 0..=m {
                    let lo = if i == 0 {
                        neg_inf
                    } else {
                        crit[i - 1].root.expr
                    };
                    let hi = if i == m { inf } else { crit[i].root.expr };
                    parts.push(arena.interval(k, lo, hi, true, true));
                }
                arena.set_union(k, &parts)
            }
        }
        Mode::Lt => {
            if m == 0 {
                if signs[0] < 0 {
                    arena.universal_set()
                } else {
                    arena.empty_set()
                }
            } else {
                let mut parts = Vec::new();
                for (i, &s) in signs.iter().enumerate() {
                    if s < 0 {
                        let lo = if i == 0 {
                            neg_inf
                        } else {
                            crit[i - 1].root.expr
                        };
                        let hi = if i == m { inf } else { crit[i].root.expr };
                        parts.push(arena.interval(k, lo, hi, true, true));
                    }
                }
                arena.set_union(k, &parts)
            }
        }
        Mode::Le => {
            if m == 0 {
                if signs[0] < 0 {
                    arena.universal_set()
                } else {
                    arena.empty_set()
                }
            } else {
                let mut parts = Vec::new();
                let mut i = 0;
                while i <= m {
                    if signs[i] >= 0 {
                        i += 1;
                        continue;
                    }
                    let start = i;
                    let mut end = i;
                    while end < m && !crit[end].is_pole && signs[end + 1] < 0 {
                        end += 1;
                    }
                    let lo = if start == 0 {
                        neg_inf
                    } else {
                        crit[start - 1].root.expr
                    };
                    let hi = if end == m { inf } else { crit[end].root.expr };
                    let left_open = start == 0 || crit[start - 1].is_pole;
                    let right_open = end == m || crit[end].is_pole;
                    parts.push(arena.interval(k, lo, hi, left_open, right_open));
                    i = end + 1;
                }
                let mut isolated = Vec::new();
                for j in 0..m {
                    if !crit[j].is_pole && signs[j] >= 0 && signs[j + 1] >= 0 {
                        isolated.push(crit[j].root.expr);
                    }
                }
                if !isolated.is_empty() {
                    parts.push(arena.finite_set(k, &isolated));
                }
                arena.set_union(k, &parts)
            }
        }
    })
}

/// Solves a univariate relation, returning a canonical set expression.
///
/// Supported forms: linear, quadratic (including irrational real roots),
/// rational-root-factored polynomials, univariate rational functions and
/// `abs(x) <op> c`. Unsupported relations yield the empty set (a sound
/// under-approximation).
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
    if let (Some(lhs), Some(rhs)) = (
        poly_from_expr(arena, ch[0], var),
        poly_from_expr(arena, ch[1], var),
    ) {
        let Some(f) = poly_sub(&lhs, &rhs) else {
            return arena.empty_set();
        };
        return solve_poly_inequality_coeffs(arena, op, f, var);
    }
    solve_rational_inequality(arena, op, ch[0], ch[1], var).unwrap_or_else(|| arena.empty_set())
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
