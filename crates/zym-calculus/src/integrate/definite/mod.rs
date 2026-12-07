//! Definite integration: FTC, pole guard and the four Batch I2 engines.

mod beta_gamma;
mod contour;
mod periodic;
mod series_euler;
mod symmetry;

use zym_core::{Arena, Coeff8, ConstId, ExprId, FunKind, Op, RegionKind, SymbolId};

use crate::dpoly;
use crate::util;
use crate::Direction;

use super::rational::dense_to_mpoly;
use super::{affine, integrate_local, special_values};

const MAX_ENGINE_DEPTH: usize = 8;

// ----------------------------------------------------------------------
// Definite integration
// ----------------------------------------------------------------------

/// Endpoint limit, summing termwise first so bounded terms (e.g. a sum of
/// arctangents) are not lost to the leading-term machinery at infinity.
fn endpoint_limit(
    arena: &Arena,
    f: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
) -> Option<ExprId> {
    if arena.op(f) == Op::Add {
        let mut finite: Vec<ExprId> = Vec::with_capacity(arena.children_of(f).len());
        let mut divergent: Vec<ExprId> = Vec::new();
        for &c in arena.children_of(f) {
            match crate::limit::limit_value(arena, c, var, point, dir) {
                Some(v)
                    if util::infinity_sign(arena, v).is_none()
                        && arena.const_id(v) != Some(ConstId::NaN) =>
                {
                    finite.push(v)
                }
                _ => divergent.push(c),
            }
        }
        // Divergent terms are summed first so dominant infinities can cancel
        // inside one limit (e.g. the log terms of a rational antiderivative).
        if !divergent.is_empty() {
            let rest = arena.add(RegionKind::Base, &divergent);
            let v = crate::limit::limit_value(arena, rest, var, point, dir)
                .or_else(|| crate::limit::limit_value(arena, f, var, point, dir))?;
            if util::infinity_sign(arena, v).is_some() || arena.const_id(v) == Some(ConstId::NaN) {
                return None;
            }
            finite.push(v);
        }
        return Some(zym_rules::simplify_fast(
            arena,
            arena.add(RegionKind::Base, &finite),
        ));
    }
    crate::limit::limit_value(arena, f, var, point, dir)
}

pub(crate) fn definite_local(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    definite_depth(arena, expr, var, lo, hi, 0)
}

fn finite_rational(arena: &Arena, e: ExprId) -> Option<f64> {
    let (n, d) = util::rational(arena, e)?;
    Some(n as f64 / d as f64)
}

pub(crate) fn definite_depth(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
    depth: usize,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if depth > MAX_ENGINE_DEPTH {
        return None;
    }
    if !util::free_of(arena, lo, var) || !util::free_of(arena, hi, var) {
        return None;
    }
    if lo == hi {
        // Empty interval; only refuse when the integrand has a pole there.
        if let Some((n, d)) = util::rational(arena, lo) {
            let point = util::build_rat(arena, k, n, d);
            if let Some(v) = crate::limit::limit_value(arena, expr, var, point, Direction::Right) {
                if util::infinity_sign(arena, v).is_some() {
                    return None;
                }
            }
        }
        return Some(ExprId::ZERO);
    }
    // Reversed bounds.
    if let (Some(a), Some(b)) = (finite_rational(arena, lo), finite_rational(arena, hi)) {
        if a > b {
            let v = definite_depth(arena, expr, var, hi, lo, depth + 1)?;
            return Some(arena.neg(k, v));
        }
    }
    match pole_verdict(arena, expr, var, lo, hi) {
        PoleVerdict::None => {}
        PoleVerdict::Inert => return None,
        PoleVerdict::Same(sign) => {
            return Some(if sign > 0 {
                arena.const_in_region(k, ConstId::Infinity)
            } else {
                arena.const_in_region(k, ConstId::NegInfinity)
            })
        }
    }
    // Split a linear sum only when every summand converges individually; a
    // divergent child aborts the split and leaves the original (possibly
    // cancelling) sum to the engines.
    if arena.op(expr) == Op::Add {
        let children = arena.children_of(expr);
        if children.len() > 1 {
            let mut parts: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut all_finite = true;
            for &c in children {
                match definite_depth(arena, c, var, lo, hi, depth + 1) {
                    Some(v) if util::infinity_sign(arena, v).is_none() => parts.push(v),
                    _ => {
                        all_finite = false;
                        break;
                    }
                }
            }
            if all_finite {
                return Some(arena.add(k, &parts));
            }
        }
    }
    // The specialized engines are deterministic templates and are much
    // cheaper than a failed indefinite integration attempt; run them first so
    // the shared deadline is not consumed by a non-elementary FTC search.
    let engines: [fn(&Arena, ExprId, SymbolId, ExprId, ExprId, usize) -> Option<ExprId>; 5] = [
        periodic::try_periodic,
        symmetry::try_symmetry,
        beta_gamma::try_beta_gamma,
        series_euler::try_series_euler,
        contour::try_contour,
    ];
    for engine in engines {
        if let Some(v) = engine(arena, expr, var, lo, hi, depth + 1) {
            return Some(zym_rules::trigsimp(arena, special_values::reduce(arena, v)));
        }
    }
    if let Some(v) = try_ftc(arena, expr, var, lo, hi) {
        return Some(zym_rules::trigsimp(arena, special_values::reduce(arena, v)));
    }
    None
}

fn try_ftc(arena: &Arena, expr: ExprId, var: SymbolId, lo: ExprId, hi: ExprId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let f_opt = integrate_local(arena, expr, var, 0);
    let f = f_opt?;
    let hi_dir = if util::infinity_sign(arena, hi).is_some() {
        Direction::Right
    } else {
        Direction::Left
    };
    let upper = endpoint_limit(arena, f, var, hi, hi_dir)?;
    let lower = endpoint_limit(arena, f, var, lo, Direction::Right)?;
    let out = arena.sub(k, upper, lower);
    Some(zym_rules::simplify_fast(arena, out))
}

// ----------------------------------------------------------------------
// Shared pattern helpers
// ----------------------------------------------------------------------

pub(crate) fn is_zero_expr(arena: &Arena, e: ExprId) -> bool {
    e == ExprId::ZERO || util::is_zero(arena, e)
}

pub(crate) fn is_one_expr(arena: &Arena, e: ExprId) -> bool {
    e == ExprId::ONE || util::is_one(arena, e)
}

pub(crate) fn is_pos_inf(arena: &Arena, e: ExprId) -> bool {
    util::infinity_sign(arena, e) == Some(1)
}

pub(crate) fn is_neg_inf(arena: &Arena, e: ExprId) -> bool {
    util::infinity_sign(arena, e) == Some(-1)
}

/// `e = q * pi` with a rational `q`.
pub(crate) fn pi_multiple(arena: &Arena, e: ExprId) -> Option<(i128, i128)> {
    if arena.const_id(e) == Some(ConstId::Pi) {
        return Some((1, 1));
    }
    if arena.op(e) == Op::Mul {
        let mut rational: Option<(i128, i128)> = None;
        let mut pi_count = 0usize;
        for &c in arena.children_of(e) {
            if arena.const_id(c) == Some(ConstId::Pi) {
                pi_count += 1;
            } else if let Some(r) = util::rational(arena, c) {
                rational = Some(r);
            } else {
                return None;
            }
        }
        if pi_count == 1 {
            let (n, d) = rational.unwrap_or((1, 1));
            return Some((n, d));
        }
    }
    None
}

pub(crate) fn bound_f64(arena: &Arena, e: ExprId) -> Option<f64> {
    if let Some((n, d)) = util::rational(arena, e) {
        return Some(n as f64 / d as f64);
    }
    if let Some((n, d)) = pi_multiple(arena, e) {
        return Some(n as f64 / d as f64 * std::f64::consts::PI);
    }
    None
}

pub(crate) fn is_pi_over(arena: &Arena, e: ExprId, n: i128, d: i128) -> bool {
    pi_multiple(arena, e) == Some((n, d))
}

pub(crate) fn factors_of<'a>(arena: &'a Arena, e: ExprId) -> Vec<ExprId> {
    if arena.op(e) == Op::Mul {
        arena.children_of(e).to_vec()
    } else {
        vec![e]
    }
}

/// Base and exponent of `Pow(base, exp)`, or `(base, 1)` for a bare atom and
/// `(base, 1/2)` for `sqrt(base)`.
pub(crate) fn base_exp(arena: &Arena, f: ExprId) -> (ExprId, ExprId) {
    if arena.op(f) == Op::Pow {
        let ch = arena.children_of(f);
        if ch.len() == 2 {
            return (ch[0], ch[1]);
        }
    }
    if arena.fun_kind(f) == Some(FunKind::Sqrt) {
        let ch = arena.children_of(f);
        if ch.len() == 1 {
            return (ch[0], arena.rat(RegionKind::Base, 1, 2));
        }
    }
    (f, ExprId::ONE)
}

pub(crate) fn log_power(arena: &Arena, f: ExprId) -> Option<(ExprId, i64)> {
    if arena.fun_kind(f) == Some(FunKind::Log) {
        let ch = arena.children_of(f);
        if ch.len() == 1 {
            return Some((ch[0], 1));
        }
    }
    if arena.op(f) == Op::Pow {
        let ch = arena.children_of(f);
        if ch.len() == 2 && arena.fun_kind(ch[0]) == Some(FunKind::Log) {
            let n = util::int_value(arena, ch[1])?;
            let arg = arena.children_of(ch[0]);
            if arg.len() == 1 && n >= 0 {
                return Some((arg[0], n));
            }
        }
    }
    None
}

pub(crate) fn is_sym(arena: &Arena, e: ExprId, var: SymbolId) -> bool {
    arena.op(e) == Op::Sym && zym_core::SymbolId(arena.node(e).payload) == var
}

pub(crate) fn is_positive(arena: &Arena, e: ExprId) -> Option<bool> {
    if let Some((n, _)) = util::rational(arena, e) {
        return Some(n > 0);
    }
    if arena.ask(e, zym_core::Predicate::Positive).is_true() {
        return Some(true);
    }
    if arena.ask(e, zym_core::Predicate::Negative).is_true() {
        return Some(false);
    }
    None
}

pub(crate) fn is_one_minus(arena: &Arena, e: ExprId, var: SymbolId) -> bool {
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let coeffs = util::poly_coeffs(arena, e, var, var_expr);
    matches!(coeffs.as_deref(), Some([a, b]) if util::is_one(arena, *a) && util::rational(arena, *b) == Some((-1, 1)))
}

pub(crate) fn is_one_plus(arena: &Arena, e: ExprId, var: SymbolId) -> bool {
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let coeffs = util::poly_coeffs(arena, e, var, var_expr);
    matches!(coeffs.as_deref(), Some([a, b]) if util::is_one(arena, *a) && util::rational(arena, *b) == Some((1, 1)))
}

#[allow(dead_code)]
pub(crate) fn log_expr(arena: &Arena, e: ExprId) -> ExprId {
    arena.fun(RegionKind::Base, FunKind::Log, &[e])
}

enum PoleVerdict {
    None,
    Same(i8),
    Inert,
}

fn pole_verdict(arena: &Arena, expr: ExprId, var: SymbolId, lo: ExprId, hi: ExprId) -> PoleVerdict {
    let (Some(lo_f), Some(hi_f)) = (f64_of(arena, lo), f64_of(arena, hi)) else {
        return PoleVerdict::None;
    };
    if !(lo_f < hi_f) {
        return PoleVerdict::None;
    }
    let (_, den) = util::split_fraction(arena, expr);
    if !util::is_numeric_one(arena, den) {
        if let Some(dense) = dpoly::expr_to_dense(arena, den, var) {
            let mp = dense_to_mpoly(arena, &dense, 1, 0);
            let roots = zym_poly::isolate_real_roots(&mp, 0, arena);
            for (a, b) in roots {
                let (Some(af), Some(bf)) = (f64_of_coeff(arena, a), f64_of_coeff(arena, b)) else {
                    continue;
                };
                if af > lo_f && bf < hi_f {
                    return classify_pole(arena, expr, var, a, b);
                }
            }
        }
    }
    if let Some(verdict) = trig_pole_verdict(arena, expr, var, lo_f, hi_f) {
        return verdict;
    }
    PoleVerdict::None
}

fn classify_pole(arena: &Arena, expr: ExprId, var: SymbolId, a: Coeff8, b: Coeff8) -> PoleVerdict {
    let k = RegionKind::Base;
    if a.content_eq(b, &arena.base_big) {
        let Some((n, d)) = util::coeff_rat(&arena.base_big, a) else {
            return PoleVerdict::Inert;
        };
        let point = util::build_rat(arena, k, n, d);
        let right = crate::limit::limit_value(arena, expr, var, point, Direction::Right)
            .and_then(|v| util::infinity_sign(arena, v));
        let left = crate::limit::limit_value(arena, expr, var, point, Direction::Left)
            .and_then(|v| util::infinity_sign(arena, v));
        return match (right, left) {
            (Some(r), Some(l)) if r == l => PoleVerdict::Same(r),
            _ => PoleVerdict::Inert,
        };
    }
    // Irrational root: probe the signs at the isolating interval endpoints.
    let (Some((an, ad)), Some((bn, bd))) = (
        util::coeff_rat(&arena.base_big, a),
        util::coeff_rat(&arena.base_big, b),
    ) else {
        return PoleVerdict::Inert;
    };
    let pa = util::build_rat(arena, k, an, ad);
    let pb = util::build_rat(arena, k, bn, bd);
    let sa = crate::limit::eval_at_point(arena, expr, var, pa).and_then(|v| sign_value(arena, v));
    let sb = crate::limit::eval_at_point(arena, expr, var, pb).and_then(|v| sign_value(arena, v));
    match (sa, sb) {
        (Some(x), Some(y)) if x == y && x != 0 => PoleVerdict::Same(x),
        _ => PoleVerdict::Inert,
    }
}

fn sign_value(arena: &Arena, v: ExprId) -> Option<i8> {
    if let Some((n, _)) = util::rational(arena, v) {
        return Some(if n > 0 {
            1
        } else if n < 0 {
            -1
        } else {
            0
        });
    }
    if arena.ask(v, zym_core::Predicate::Positive).is_true() {
        Some(1)
    } else if arena.ask(v, zym_core::Predicate::Negative).is_true() {
        Some(-1)
    } else {
        None
    }
}

fn trig_pole_verdict(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo_f: f64,
    hi_f: f64,
) -> Option<PoleVerdict> {
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let mut stack = vec![expr];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some(fk) = arena.fun_kind(id) {
            let phase = match fk {
                FunKind::Tan | FunKind::Sec => Some(std::f64::consts::FRAC_PI_2),
                FunKind::Cot | FunKind::Csc => Some(0.0),
                _ => None,
            };
            if let Some(base) = phase {
                let u = arena.children_of(id)[0];
                if let Some((a, b)) = affine(arena, u, var, var_expr) {
                    let (Some((an, ad)), Some((bn, bd))) =
                        (util::rational(arena, a), util::rational(arena, b))
                    else {
                        continue;
                    };
                    let af = an as f64 / ad as f64;
                    let bf = bn as f64 / bd as f64;
                    if af == 0.0 {
                        continue;
                    }
                    let pi = std::f64::consts::PI;
                    let k_lo = ((lo_f * af + bf - base) / pi).ceil() as i64;
                    let k_hi = ((hi_f * af + bf - base) / pi).floor() as i64;
                    if k_hi < k_lo {
                        continue;
                    }
                    for kk in k_lo..=k_hi {
                        let pole_u = base + kk as f64 * pi;
                        let x_f = (pole_u - bf) / af;
                        if !(x_f > lo_f && x_f < hi_f) {
                            continue;
                        }
                        let pi_term = arena.mul(
                            RegionKind::Base,
                            &[arena.int(RegionKind::Base, kk), arena.pi()],
                        );
                        let shift = if base == 0.0 {
                            pi_term
                        } else {
                            arena.add(
                                RegionKind::Base,
                                &[arena.rat(RegionKind::Base, 1, 2), pi_term],
                            )
                        };
                        let point = util::div(
                            arena,
                            RegionKind::Base,
                            arena.sub(RegionKind::Base, shift, b),
                            a,
                        );
                        let right =
                            crate::limit::limit_value(arena, expr, var, point, Direction::Right)
                                .and_then(|v| util::infinity_sign(arena, v));
                        let left =
                            crate::limit::limit_value(arena, expr, var, point, Direction::Left)
                                .and_then(|v| util::infinity_sign(arena, v));
                        return Some(match (right, left) {
                            (Some(r), Some(l)) if r == l => PoleVerdict::Same(r),
                            _ => PoleVerdict::Inert,
                        });
                    }
                }
            }
        }
        for &c in arena.children_of(id) {
            stack.push(c);
        }
    }
    None
}

fn f64_of(arena: &Arena, e: ExprId) -> Option<f64> {
    let (n, d) = util::rational(arena, e)?;
    Some(n as f64 / d as f64)
}

fn f64_of_coeff(arena: &Arena, c: Coeff8) -> Option<f64> {
    let (n, d) = util::coeff_rat(&arena.base_big, c)?;
    Some(n as f64 / d as f64)
}
