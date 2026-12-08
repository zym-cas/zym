//! SymPy-parity algebraic and transcendental simplification utilities.
//!
//! Every entry point is explicit-stack, runs inside a [`ScratchScope`] and
//! promotes its result to the base region:
//!
//! * [`powsimp`] / [`powdenest`] — power combination and nesting;
//! * [`logcombine`] / [`expand_log`] — logarithmic combination and splitting;
//! * [`radsimp`] / [`sqrtdenest`] — denominator rationalization and radical
//!   denesting;
//! * [`nsimplify`] — numeric leaves to exact rationals / simple constants.
//!
//! Power and logarithm rewrites are assumption-aware: a rewrite is applied
//! when the relevant positivity/realness predicates are provable from the
//! arena's per-symbol [`Assumptions`], when the caller supplies a global
//! `extra` assumption set, or when `force` is true (SymPy's `force=True`).

use hashbrown::HashMap;
use zym_core::{
    Arena, Assumptions, ConstId, ExprId, ExtKind, FeatFlags, FunKind, Op, Predicate, RegionKind,
    ScratchScope, Tri,
};

use crate::engine::{exact_sqrt_rational, expr_rational, rebuild_node, Rewriter, RuleDb};

#[inline]
fn kind_of(id: ExprId) -> RegionKind {
    if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

fn structurally_eq(arena: &Arena, a: ExprId, b: ExprId) -> bool {
    a == b
        || (arena.op(a) == arena.op(b)
            && arena.meta(a).hash64 == arena.meta(b).hash64
            && arena.structural_cmp(a, b).is_eq())
}

fn int_value(arena: &Arena, id: ExprId) -> Option<i64> {
    let c = arena.coeff_of(id)?;
    arena.coeff_to_i64(kind_of(id), c)
}

fn rational_value(arena: &Arena, id: ExprId) -> Option<(i128, i128)> {
    expr_rational(arena, id)
}

fn is_one(arena: &Arena, id: ExprId) -> bool {
    id == ExprId::ONE || int_value(arena, id) == Some(1)
}

fn extra_has(extra: Assumptions, pred: Predicate) -> bool {
    match pred {
        Predicate::Positive => extra.contains(Assumptions::POSITIVE),
        Predicate::NonNegative => {
            extra.contains(Assumptions::NONNEGATIVE) || extra.contains(Assumptions::POSITIVE)
        }
        Predicate::Real => {
            extra.contains(Assumptions::REAL)
                || extra.contains(Assumptions::POSITIVE)
                || extra.contains(Assumptions::NEGATIVE)
                || extra.contains(Assumptions::NONNEGATIVE)
                || extra.contains(Assumptions::NONPOSITIVE)
                || extra.contains(Assumptions::INTEGER)
                || extra.contains(Assumptions::RATIONAL)
        }
        Predicate::Integer => extra.contains(Assumptions::INTEGER),
        Predicate::NonZero => extra.contains(Assumptions::NONZERO),
        _ => false,
    }
}

fn provable(arena: &Arena, id: ExprId, pred: Predicate, extra: Assumptions) -> bool {
    match arena.ask(id, pred) {
        Tri::True => true,
        Tri::False => false,
        Tri::Unknown => extra_has(extra, pred),
    }
}

fn assume_positive(arena: &Arena, id: ExprId, extra: Assumptions, force: bool) -> bool {
    force
        || provable(arena, id, Predicate::Positive, extra)
        || (provable(arena, id, Predicate::Real, extra)
            && provable(arena, id, Predicate::NonNegative, extra)
            && provable(arena, id, Predicate::NonZero, extra))
}

fn assume_real(arena: &Arena, id: ExprId, extra: Assumptions, force: bool) -> bool {
    force || provable(arena, id, Predicate::Real, extra)
}

fn assume_integer(arena: &Arena, id: ExprId, extra: Assumptions, force: bool) -> bool {
    force || int_value(arena, id).is_some() || provable(arena, id, Predicate::Integer, extra)
}

fn bottom_up_rewrite<F>(arena: &Arena, expr: ExprId, mut f: F) -> ExprId
where
    F: FnMut(&Arena, RegionKind, ExprId) -> Option<ExprId>,
{
    let _scratch = ScratchScope::enter(arena);
    let db = RuleDb::new();
    let mut rw = Rewriter::new(arena, &db);
    // Two passes let a rewrite exposed by an inner one (e.g. a new power
    // product inside a freshly built logarithm) settle without recursion.
    let mut out = expr;
    for _ in 0..3 {
        let next = rw.bottom_up(out, |ctx, id| {
            f(ctx.arena, ctx.region, id).filter(|&cand| cand != id)
        });
        if next == out {
            break;
        }
        out = next;
    }
    arena.promote_to_base(out)
}

// ======================================================================
// powsimp / powdenest
// ======================================================================

/// Splits `sum` into `c+ exp(u) + c- exp(-u)` with rational coefficients.
fn exp_pair(arena: &Arena, sum: ExprId) -> Option<((i128, i128), (i128, i128), ExprId)> {
    if arena.op(sum) != Op::Add || arena.children_of(sum).len() != 2 {
        return None;
    }
    let mut pos: Option<((i128, i128), ExprId)> = None;
    let mut neg: Option<((i128, i128), ExprId)> = None;
    for &term in arena.children_of(sum) {
        let factors: Vec<ExprId> = if arena.op(term) == Op::Mul {
            arena.children_of(term).to_vec()
        } else {
            vec![term]
        };
        let mut coeff = (1i128, 1i128);
        let mut exp_arg: Option<ExprId> = None;
        for f in factors {
            if arena.fun_kind(f) == Some(zym_core::FunKind::Exp) {
                let ch = arena.children_of(f);
                if ch.len() != 1 || exp_arg.is_some() {
                    return None;
                }
                exp_arg = Some(ch[0]);
                continue;
            }
            let (n, d) = crate::engine::expr_rational(arena, f)?;
            coeff.0 = coeff.0.checked_mul(n)?;
            coeff.1 = coeff.1.checked_mul(d)?;
        }
        let arg = exp_arg?;
        // `exp(-u)` is stored with the canonical `Mul(-1, u)` argument.
        let (sign, u) = if arena.op(arg) == Op::Mul {
            let ch = arena.children_of(arg);
            if ch.len() == 2 {
                let c0 = crate::engine::expr_rational(arena, ch[0]);
                let c1 = crate::engine::expr_rational(arena, ch[1]);
                match (c0, c1) {
                    (Some((n, d)), None) if d == 1 && n == -1 => (-1i8, ch[1]),
                    (None, Some((n, d))) if d == 1 && n == -1 => (-1i8, ch[0]),
                    _ => (1i8, arg),
                }
            } else {
                (1i8, arg)
            }
        } else {
            (1i8, arg)
        };
        let slot = if sign > 0 { &mut pos } else { &mut neg };
        if slot.is_some() {
            return None;
        }
        *slot = Some((coeff, u));
    }
    let (cp, up) = pos?;
    let (cn, un) = neg?;
    if !crate::ac_matcher::expr_eq(arena, up, un) {
        return None;
    }
    Some((cp, cn, up))
}

fn rat_eq(x: (i128, i128), y: (i128, i128)) -> Option<bool> {
    Some(x.0.checked_mul(y.1)? == y.0.checked_mul(x.1)?)
}

fn rat_neg_eq_zero(x: (i128, i128), y: (i128, i128)) -> Option<bool> {
    Some(x.0.checked_mul(y.1)?.checked_add(y.0.checked_mul(x.1)?)? == 0)
}

/// `(a e^u - a e^-u)/(b e^u + b e^-u) = (a/b) tanh(u)`, the coth variant,
/// and the bare `c(e^u ± e^-u) = 2c sinh/cosh(u)`.
pub fn exp_hyperbolic(arena: &Arena, expr: ExprId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let (num, den) = crate::algebra::as_numer_denom_flat(arena, expr);
    let (an, ann, u) = match exp_pair(arena, num) {
        Some(v) => v,
        None => return None,
    };
    let sinh_like = rat_neg_eq_zero(an, ann)?;
    let cosh_like = rat_eq(an, ann)?;
    if !sinh_like && !cosh_like {
        return None;
    }
    if den != ExprId::ONE {
        let (bn, bnn, du) = match exp_pair(arena, den) {
            Some(v) => v,
            None => return None,
        };
        if !crate::ac_matcher::expr_eq(arena, u, du) {
            return None;
        }
        // b e^u + b e^-u: equal coefficients.
        if !rat_eq(bn, bnn)? || bn.0 == 0 {
            return None;
        }
        // k = an / bn
        let (kn, kd) = (an.0.checked_mul(bn.1)?, an.1.checked_mul(bn.0)?);
        if kd == 0 {
            return None;
        }
        let (kn, kd) = if kd < 0 { (-kn, -kd) } else { (kn, kd) };
        let tanh = arena.fun(k, zym_core::FunKind::Tanh, &[u]);
        let base = if sinh_like {
            tanh
        } else {
            arena.pow(k, tanh, arena.int(k, -1))
        };
        let kexpr = if (kn, kd) == (1, 1) {
            base
        } else {
            let c = zym_core::Coeff8::from_rat_i128(kn, kd, arena.big_for(k))?;
            arena.mul(k, &[arena.intern_int(k, c), base])
        };
        return Some(kexpr);
    }
    // Bare numerator: `c(e^u - e^-u) = 2c sinh(u)`.
    let two = zym_core::Coeff8::from_i128(2, arena.big_for(k));
    let c = zym_core::Coeff8::from_rat_i128(an.0, an.1, arena.big_for(k))?;
    let coeff = arena.intern_int(k, two.mul(c, arena.big_for(k)));
    let fun = if sinh_like {
        arena.fun(k, zym_core::FunKind::Sinh, &[u])
    } else {
        arena.fun(k, zym_core::FunKind::Cosh, &[u])
    };
    Some(arena.mul(k, &[coeff, fun]))
}

/// Combines powers with matching bases and matching exponents.
///
/// * `x^a * x^b -> x^(a+b)` when the exponents are integers, the base is
///   provably positive, or `force`;
/// * `a^c * b^c -> (a*b)^c` when `c` is an integer, every base is provably
///   positive, or `force`.
pub fn powsimp(arena: &Arena, expr: ExprId, assumptions: Assumptions, force: bool) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        (arena.op(id) == Op::Mul)
            .then(|| powsimp_mul(arena, region, id, assumptions, force))
            .flatten()
    })
}

fn powsimp_mul(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    extra: Assumptions,
    force: bool,
) -> Option<ExprId> {
    let children = arena.children_of(id);
    let start = if arena.node(id).flags & zym_core::NodeFlags::HAS_COEFF != 0 {
        1
    } else {
        0
    };
    if children.len() <= start + 1 {
        return None;
    }
    let coeff = (start == 1).then(|| children[0]);
    let mut items: Vec<(ExprId, ExprId)> = Vec::with_capacity(children.len() - start);
    for &factor in &children[start..] {
        if arena.op(factor) == Op::Pow && arena.children_of(factor).len() == 2 {
            let ch = arena.children_of(factor);
            items.push((ch[0], ch[1]));
        } else {
            items.push((factor, ExprId::ONE));
        }
    }

    // Pass 1: matching bases.
    let mut consumed = vec![false; items.len()];
    let mut grouped: Vec<(ExprId, ExprId)> = Vec::with_capacity(items.len());
    for i in 0..items.len() {
        if consumed[i] {
            continue;
        }
        let (base, exp) = items[i];
        let mut same: Vec<usize> = Vec::new();
        for j in (i + 1)..items.len() {
            if !consumed[j] && structurally_eq(arena, items[j].0, base) {
                same.push(j);
            }
        }
        if same.is_empty() {
            grouped.push((base, exp));
            continue;
        }
        let mut exps = vec![exp];
        exps.extend(same.iter().map(|&j| items[j].1));
        // SymPy's `powsimp(x**a*x**b) -> x**(a+b)` is unconditional; only
        // exponent matching (below) needs the positivity/integer guard.
        let all_int = exps.iter().all(|&e| int_value(arena, e).is_some());
        let sum = if all_int {
            let total: i128 = exps
                .iter()
                .filter_map(|&e| int_value(arena, e))
                .map(i128::from)
                .sum();
            let c = zym_core::Coeff8::from_i128(total, arena.big_for(region));
            arena.intern_int(region, c)
        } else {
            let sum = arena.add(region, &exps);
            // Collect the exponent sum so `x - (x + 1)` folds to `-1` before
            // it is stored back under the common base.
            if arena.meta(sum).n_ops <= 64 {
                let collected = crate::engine::simplify_fast(arena, sum);
                if arena.meta(collected).n_ops < arena.meta(sum).n_ops {
                    collected
                } else {
                    let expanded = crate::algebra::expand(arena, sum);
                    if arena.meta(expanded).n_ops < arena.meta(sum).n_ops {
                        expanded
                    } else {
                        sum
                    }
                }
            } else {
                sum
            }
        };
        grouped.push((base, sum));
        for j in same {
            consumed[j] = true;
        }
    }

    // Pass 2: matching exponents.
    let mut out_factors: Vec<ExprId> = Vec::with_capacity(grouped.len());
    let mut taken = vec![false; grouped.len()];
    for i in 0..grouped.len() {
        if taken[i] {
            continue;
        }
        let (base, exp) = grouped[i];
        if is_one(arena, exp) {
            out_factors.push(base);
            continue;
        }
        let mut same: Vec<usize> = Vec::new();
        for j in (i + 1)..grouped.len() {
            if !taken[j]
                && !is_one(arena, grouped[j].1)
                && structurally_eq(arena, grouped[j].1, exp)
            {
                same.push(j);
            }
        }
        let integer = int_value(arena, exp).is_some();
        let all_positive = assume_positive(arena, base, extra, false)
            && same
                .iter()
                .all(|&j| assume_positive(arena, grouped[j].0, extra, false));
        if same.is_empty() || !(integer || all_positive || force) {
            out_factors.push(arena.pow(region, base, exp));
            continue;
        }
        let mut bases = vec![base];
        bases.extend(same.iter().map(|&j| grouped[j].0));
        for j in same {
            taken[j] = true;
        }
        let product = arena.mul(region, &bases);
        out_factors.push(arena.pow(region, product, exp));
    }

    let mut all: Vec<ExprId> = Vec::with_capacity(out_factors.len() + 1);
    if let Some(c) = coeff {
        all.push(c);
    }
    all.extend(out_factors);
    let out = arena.mul(region, &all);
    (out != id).then_some(out)
}

/// Flattens nested powers.
///
/// `(x^a)^b -> x^(a*b)` when `b` is an integer, `x` is provably positive with
/// `b` real, or `force`; `sqrt(x^2)` becomes `x` for positive `x` and
/// `|x|` for real `x`.
pub fn powdenest(arena: &Arena, expr: ExprId, assumptions: Assumptions, force: bool) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        powdenest_node(arena, region, id, assumptions, force)
    })
}

fn powdenest_node(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    extra: Assumptions,
    force: bool,
) -> Option<ExprId> {
    match arena.op(id) {
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let (base, outer) = (ch[0], ch[1]);
            let inner = if arena.op(base) == Op::Pow {
                let ic = arena.children_of(base);
                (ic.len() == 2).then(|| (ic[0], ic[1]))
            } else {
                None
            };
            if let Some((b, a)) = inner {
                // sqrt(x^(2k)) where the outer exponent is a half.
                if is_half(arena, outer) {
                    if let Some(k) = int_value(arena, a) {
                        if k > 0 && k % 2 == 0 {
                            if assume_positive(arena, b, extra, force) {
                                let e = arena.int(region, k / 2);
                                return Some(arena.pow(region, b, e));
                            }
                            if assume_real(arena, b, extra, force) {
                                let abs = arena.intern_fun(region, FunKind::Abs, &[b]);
                                let e = arena.int(region, k / 2);
                                return Some(arena.pow(region, abs, e));
                            }
                        }
                    }
                }
                if assume_integer(arena, outer, extra, force)
                    || (assume_positive(arena, b, extra, force)
                        && assume_real(arena, outer, extra, force))
                    || force
                {
                    let product = arena.mul(region, &[a, outer]);
                    return Some(arena.pow(region, b, product));
                }
            }
            None
        }
        Op::Fun => {
            if arena.fun_kind(id) != Some(FunKind::Sqrt) {
                return None;
            }
            let arg = arena.children_of(id);
            if arg.len() != 1 {
                return None;
            }
            let arg = arg[0];
            if arena.op(arg) != Op::Pow {
                return None;
            }
            let ch = arena.children_of(arg);
            if ch.len() != 2 {
                return None;
            }
            let (base, exp) = (ch[0], ch[1]);
            let k = int_value(arena, exp)?;
            if k <= 0 || k % 2 != 0 {
                return None;
            }
            if assume_positive(arena, base, extra, force) {
                let e = arena.int(region, k / 2);
                return Some(arena.pow(region, base, e));
            }
            if assume_real(arena, base, extra, force) {
                let abs = arena.intern_fun(region, FunKind::Abs, &[base]);
                return Some(arena.pow(region, abs, arena.int(region, k / 2)));
            }
            None
        }
        _ => None,
    }
}

fn is_half(arena: &Arena, id: ExprId) -> bool {
    rational_value(arena, id) == Some((1, 2))
}

// ======================================================================
// logcombine / expand_log
// ======================================================================

/// Merges `a*log(x) + b*log(y)` into `log(x^a * y^b)`.
///
/// Requires every logarithm argument to be positive and every coefficient to
/// be real (or `force`).
pub fn logcombine(arena: &Arena, expr: ExprId, assumptions: Assumptions, force: bool) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        if arena.op(id) != Op::Add {
            return None;
        }
        let terms = arena.children_of(id);
        let mut logs: Vec<(ExprId, ExprId)> = Vec::new();
        let mut rest: Vec<ExprId> = Vec::new();
        for &t in terms {
            match split_log_coefficient(arena, region, t, assumptions, force) {
                Some((coeff, arg)) if assume_positive(arena, arg, assumptions, force) => {
                    logs.push((coeff, arg))
                }
                _ => rest.push(t),
            }
        }
        if logs.len() < 2 {
            return None;
        }
        let mut factors: Vec<ExprId> = Vec::with_capacity(logs.len());
        for (coeff, arg) in logs {
            factors.push(if is_one(arena, coeff) {
                arg
            } else {
                arena.pow(region, arg, coeff)
            });
        }
        let product = arena.mul(region, &factors);
        let log = arena.intern_fun(region, FunKind::Log, &[product]);
        rest.push(log);
        Some(arena.add(region, &rest))
    })
}

/// Splits `c * log(x)` into `(c, x)`.
fn split_log_coefficient(
    arena: &Arena,
    region: RegionKind,
    term: ExprId,
    extra: Assumptions,
    force: bool,
) -> Option<(ExprId, ExprId)> {
    if arena.op(term) == Op::Fun && arena.fun_kind(term) == Some(FunKind::Log) {
        let args = arena.children_of(term);
        return (args.len() == 1).then(|| (ExprId::ONE, args[0]));
    }
    if arena.op(term) != Op::Mul {
        return None;
    }
    let children = arena.children_of(term);
    let mut log_at: Option<usize> = None;
    for (i, &c) in children.iter().enumerate() {
        if arena.op(c) == Op::Fun && arena.fun_kind(c) == Some(FunKind::Log) {
            if log_at.is_some() {
                return None;
            }
            log_at = Some(i);
        }
    }
    let at = log_at?;
    let args = arena.children_of(children[at]);
    if args.len() != 1 {
        return None;
    }
    let mut cofactors: Vec<ExprId> = Vec::with_capacity(children.len() - 1);
    cofactors.extend_from_slice(&children[..at]);
    cofactors.extend_from_slice(&children[at + 1..]);
    if cofactors.is_empty() {
        return Some((ExprId::ONE, args[0]));
    }
    let coeff = if cofactors.len() == 1 {
        cofactors[0]
    } else {
        arena.mul(region, &cofactors)
    };
    (assume_real(arena, coeff, extra, force) || int_value(arena, coeff).is_some())
        .then(|| (coeff, args[0]))
}

/// Splits `log(x*y)` and `log(x^n)`.
pub fn expand_log(arena: &Arena, expr: ExprId, assumptions: Assumptions, force: bool) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        expand_log_node(arena, region, id, assumptions, force)
    })
}

fn expand_log_node(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    extra: Assumptions,
    force: bool,
) -> Option<ExprId> {
    if arena.op(id) != Op::Fun || arena.fun_kind(id) != Some(FunKind::Log) {
        return None;
    }
    let args = arena.children_of(id);
    if args.len() != 1 {
        return None;
    }
    let arg = args[0];
    match arena.op(arg) {
        Op::Mul => {
            let factors = arena.children_of(arg);
            let start = if arena.node(arg).flags & zym_core::NodeFlags::HAS_COEFF != 0 {
                1
            } else {
                0
            };
            if factors.len() <= start + 1 {
                // A single coefficient times one factor: `log(2*x)` still
                // splits into `log(2) + log(x)` only when both are positive.
            }
            if factors.len() < 2 {
                return None;
            }
            if !factors
                .iter()
                .all(|&f| assume_positive(arena, f, extra, force))
            {
                return None;
            }
            let logs: Vec<ExprId> = factors
                .iter()
                .map(|&f| arena.intern_fun(region, FunKind::Log, &[f]))
                .collect();
            Some(arena.add(region, &logs))
        }
        Op::Pow => {
            let ch = arena.children_of(arg);
            if ch.len() != 2 {
                return None;
            }
            let (base, exp) = (ch[0], ch[1]);
            if arena.const_id(base) == Some(ConstId::E) && assume_real(arena, exp, extra, force) {
                return Some(exp);
            }
            if !assume_positive(arena, base, extra, force) || !assume_real(arena, exp, extra, force)
            {
                return None;
            }
            let log = arena.intern_fun(region, FunKind::Log, &[base]);
            Some(arena.mul(region, &[exp, log]))
        }
        Op::Fun if arena.fun_kind(arg) == Some(FunKind::Exp) => {
            let inner = arena.children_of(arg);
            if inner.len() == 1 && assume_real(arena, inner[0], extra, force) {
                Some(inner[0])
            } else {
                None
            }
        }
        _ => None,
    }
}

// ======================================================================
// expand_trig
// ======================================================================

/// Expands trigonometric angle sums and small integer multiples:
///
/// * `sin(a ± b)`, `cos(a ± b)`, `tan(a ± b)` via the addition formulas;
/// * `sin(2x)`, `cos(2x)`, `tan(2x)`, `sin(3x)`, `cos(3x)`, `tan(3x)`.
///
/// One bounded bottom-up pass; the result is promoted to the base region.
/// This is an explicit user-facing transform (SymPy `expand_trig`), not part
/// of the zero-bloat `simplify` pipeline.
pub fn expand_trig(arena: &Arena, expr: ExprId) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        expand_trig_node(arena, region, id)
    })
}

/// Canonical negation of a trig argument: sums are negated term by term so
/// `y - x` becomes `x - y` instead of `-1*(y - x)`.
fn negate_trig_arg(arena: &Arena, region: RegionKind, arg: ExprId) -> ExprId {
    if arena.op(arg) == Op::Add {
        let terms: Vec<ExprId> = arena
            .children_of(arg)
            .iter()
            .map(|&t| arena.neg(region, t))
            .collect();
        arena.add(region, &terms)
    } else {
        arena.neg(region, arg)
    }
}

fn expand_trig_node(arena: &Arena, region: RegionKind, id: ExprId) -> Option<ExprId> {
    if arena.op(id) != Op::Fun {
        return None;
    }
    let kind = arena.fun_kind(id)?;
    if !matches!(kind, FunKind::Sin | FunKind::Cos | FunKind::Tan) {
        return None;
    }
    let arg = arena.children_of(id).first().copied()?;

    // Angle sum/difference: `arg = a + rest`.
    if arena.op(arg) == Op::Add {
        let ch = arena.children_of(arg);
        if ch.len() < 2 {
            return None;
        }
        let a = ch[0];
        let rest = if ch.len() == 2 {
            ch[1]
        } else {
            arena.add(region, &ch[1..])
        };
        if rest == ExprId::ZERO {
            return None;
        }
        // Pull the sign of the trailing part out before splitting it into
        // sin/cos, so `cos(x - y)` expands to `cos(x)cos(y) + sin(x)sin(y)`
        // rather than keeping `cos(-y)`/`sin(-y)`.
        let rest_neg = crate::trig::fu::is_negative_expr(arena, rest)
            || crate::trig::fu::negative_leading_add(arena, rest);
        let rest = if rest_neg {
            negate_trig_arg(arena, region, rest)
        } else {
            rest
        };
        let sa = arena.intern_fun(region, FunKind::Sin, &[a]);
        let ca = arena.intern_fun(region, FunKind::Cos, &[a]);
        let sr = arena.intern_fun(region, FunKind::Sin, &[rest]);
        let cr = arena.intern_fun(region, FunKind::Cos, &[rest]);
        return Some(match kind {
            FunKind::Sin => {
                let t1 = arena.mul(region, &[sa, cr]);
                let t2 = arena.mul(region, &[ca, sr]);
                arena.add(
                    region,
                    &[t1, if rest_neg { arena.neg(region, t2) } else { t2 }],
                )
            }
            FunKind::Cos => {
                let t1 = arena.mul(region, &[ca, cr]);
                let t2 = arena.mul(region, &[sa, sr]);
                arena.add(
                    region,
                    &[t1, if rest_neg { t2 } else { arena.neg(region, t2) }],
                )
            }
            FunKind::Tan => {
                let ta = arena.intern_fun(region, FunKind::Tan, &[a]);
                let tr = arena.intern_fun(region, FunKind::Tan, &[rest]);
                let t2 = if rest_neg { arena.neg(region, tr) } else { tr };
                let num = arena.add(region, &[ta, t2]);
                let prod = arena.mul(region, &[ta, tr]);
                let den = arena.add(
                    region,
                    &[
                        ExprId::ONE,
                        if rest_neg {
                            prod
                        } else {
                            arena.neg(region, prod)
                        },
                    ],
                );
                arena.mul(
                    region,
                    &[num, arena.pow(region, den, arena.int(region, -1))],
                )
            }
            _ => return None,
        });
    }

    // Small integer multiple: `arg = k*u` with `k = ±2, ±3`.
    let (k, u) = if arena.op(arg) == Op::Mul {
        let ch = arena.children_of(arg);
        if arena.node(arg).flags & zym_core::NodeFlags::HAS_COEFF == 0 || ch.len() < 2 {
            return None;
        }
        let k = int_value(arena, ch[0])?;
        let unit = if ch.len() == 2 {
            ch[1]
        } else {
            arena.mul(region, &ch[1..])
        };
        (k, unit)
    } else {
        return None;
    };
    if !(2..=3).contains(&k.abs()) {
        return None;
    }
    let sign = if k < 0 { -1 } else { 1 };
    let two = arena.int(region, 2);
    let out = match (kind, k.abs()) {
        (FunKind::Sin, 2) => {
            let s = arena.intern_fun(region, FunKind::Sin, &[u]);
            let c = arena.intern_fun(region, FunKind::Cos, &[u]);
            arena.mul(region, &[two, s, c])
        }
        (FunKind::Cos, 2) => {
            let s = arena.intern_fun(region, FunKind::Sin, &[u]);
            let c = arena.intern_fun(region, FunKind::Cos, &[u]);
            let c2 = arena.pow(region, c, two);
            let s2 = arena.pow(region, s, two);
            arena.add(region, &[c2, arena.neg(region, s2)])
        }
        (FunKind::Tan, 2) => {
            let t = arena.intern_fun(region, FunKind::Tan, &[u]);
            let num = arena.mul(region, &[two, t]);
            let t2 = arena.pow(region, t, two);
            let den = arena.add(region, &[ExprId::ONE, arena.neg(region, t2)]);
            arena.mul(
                region,
                &[num, arena.pow(region, den, arena.int(region, -1))],
            )
        }
        (FunKind::Sin, 3) => {
            let s = arena.intern_fun(region, FunKind::Sin, &[u]);
            let s3 = arena.pow(region, s, arena.int(region, 3));
            let four = arena.int(region, 4);
            arena.add(
                region,
                &[
                    arena.mul(region, &[arena.int(region, 3), s]),
                    arena.neg(region, arena.mul(region, &[four, s3])),
                ],
            )
        }
        (FunKind::Cos, 3) => {
            let c = arena.intern_fun(region, FunKind::Cos, &[u]);
            let c3 = arena.pow(region, c, arena.int(region, 3));
            let four = arena.int(region, 4);
            arena.add(
                region,
                &[
                    arena.mul(region, &[four, c3]),
                    arena.neg(region, arena.mul(region, &[arena.int(region, 3), c])),
                ],
            )
        }
        (FunKind::Tan, 3) => {
            let t = arena.intern_fun(region, FunKind::Tan, &[u]);
            let t3 = arena.pow(region, t, arena.int(region, 3));
            let num = arena.add(
                region,
                &[
                    arena.mul(region, &[arena.int(region, 3), t]),
                    arena.neg(region, t3),
                ],
            );
            let t2 = arena.pow(region, t, two);
            let den = arena.add(
                region,
                &[
                    ExprId::ONE,
                    arena.neg(region, arena.mul(region, &[arena.int(region, 3), t2])),
                ],
            );
            arena.mul(
                region,
                &[num, arena.pow(region, den, arena.int(region, -1))],
            )
        }
        _ => return None,
    };
    // sin/tan are odd, cos is even.
    Some(if sign < 0 && kind != FunKind::Cos {
        arena.neg(region, out)
    } else {
        out
    })
}

// ======================================================================
// radsimp / sqrtdenest
// ======================================================================

fn contains_sqrt(arena: &Arena, expr: ExprId) -> bool {
    if arena.meta(expr).feat_mask & FeatFlags::HAS_SQRT == 0 && !has_half_power(arena, expr) {
        return false;
    }
    let mut stack = vec![expr];
    let mut seen: HashMap<ExprId, ()> = HashMap::new();
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        if arena.op(id) == Op::Fun && arena.fun_kind(id) == Some(FunKind::Sqrt) {
            return true;
        }
        if arena.op(id) == Op::Pow {
            let ch = arena.children_of(id);
            if ch.len() == 2 && is_half(arena, ch[1]) {
                return true;
            }
        }
        if !arena.node(id).is_leaf() {
            stack.extend_from_slice(arena.children_of(id));
        }
    }
    false
}

fn has_half_power(arena: &Arena, expr: ExprId) -> bool {
    let mut stack = vec![expr];
    let mut seen: HashMap<ExprId, ()> = HashMap::new();
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        if arena.op(id) == Op::Pow {
            let ch = arena.children_of(id);
            if ch.len() == 2 && is_half(arena, ch[1]) {
                return true;
            }
        }
        if !arena.node(id).is_leaf() {
            stack.extend_from_slice(arena.children_of(id));
        }
    }
    false
}

fn sqrt_factor(arena: &Arena, id: ExprId) -> Option<(ExprId, Vec<ExprId>)> {
    if arena.op(id) == Op::Fun && arena.fun_kind(id) == Some(FunKind::Sqrt) {
        let args = arena.children_of(id);
        return (args.len() == 1).then(|| (args[0], Vec::new()));
    }
    if arena.op(id) == Op::Pow {
        let ch = arena.children_of(id);
        if ch.len() == 2 && is_half(arena, ch[1]) {
            return Some((ch[0], Vec::new()));
        }
    }
    if arena.op(id) == Op::Mul {
        let children = arena.children_of(id);
        for (i, &c) in children.iter().enumerate() {
            if let Some((rad, mut rest)) = sqrt_factor(arena, c) {
                for (j, &other) in children.iter().enumerate() {
                    if j != i {
                        rest.push(other);
                    }
                }
                return Some((rad, rest));
            }
        }
    }
    None
}

/// Rationalizes square-root denominators:
///
/// * `1/sqrt(a) -> sqrt(a)/a`;
/// * `1/(a + b*sqrt(c)) -> (a - b*sqrt(c)) / (a^2 - b^2*c)`;
/// * `1/(sqrt(a) + sqrt(b)) -> (sqrt(a) - sqrt(b)) / (a - b)`;
/// * three-term radical denominators by repeated conjugation.
pub fn radsimp(arena: &Arena, expr: ExprId) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        radsimp_node(arena, region, id)
    })
}

fn radsimp_node(arena: &Arena, region: RegionKind, id: ExprId) -> Option<ExprId> {
    let (num, den) = if arena.op(id) == Op::Pow {
        let ch = arena.children_of(id);
        if ch.len() == 2 && int_value(arena, ch[1]) == Some(-1) {
            (ExprId::ONE, ch[0])
        } else {
            return None;
        }
    } else if arena.op(id) == Op::Mul {
        let children = arena.children_of(id);
        let mut den_at: Option<usize> = None;
        for (i, &c) in children.iter().enumerate() {
            if arena.op(c) == Op::Pow {
                let ch = arena.children_of(c);
                if ch.len() == 2 && int_value(arena, ch[1]) == Some(-1) {
                    if den_at.is_some() {
                        return None;
                    }
                    den_at = Some(i);
                }
            }
        }
        let at = den_at?;
        let ch = arena.children_of(children[at]);
        let mut num_factors: Vec<ExprId> = Vec::with_capacity(children.len() - 1);
        num_factors.extend_from_slice(&children[..at]);
        num_factors.extend_from_slice(&children[at + 1..]);
        let num = if num_factors.is_empty() {
            ExprId::ONE
        } else {
            arena.mul(region, &num_factors)
        };
        (num, ch[0])
    } else {
        return None;
    };
    if !contains_sqrt(arena, den) {
        return None;
    }
    let out = rationalize_denominator(arena, region, num, den)?;
    (out != id).then_some(out)
}

fn rationalize_denominator(
    arena: &Arena,
    region: RegionKind,
    mut num: ExprId,
    mut den: ExprId,
) -> Option<ExprId> {
    for _ in 0..8 {
        if !contains_sqrt(arena, den) {
            break;
        }
        let terms: Vec<ExprId> = if arena.op(den) == Op::Add {
            arena.children_of(den).to_vec()
        } else {
            vec![den]
        };
        if terms.len() == 1 {
            let (rad, rest) = sqrt_factor(arena, terms[0])?;
            // 1/(c*sqrt(r)) = c*sqrt(r) / (c^2*r) = sqrt(r)/(c*r).
            let sqrt = arena.intern_fun(region, FunKind::Sqrt, &[rad]);
            num = arena.mul(region, &[num, sqrt]);
            let rest_prod = if rest.is_empty() {
                ExprId::ONE
            } else {
                arena.mul(region, &rest)
            };
            den = arena.mul(region, &[rad, rest_prod]);
            continue;
        }
        // Pick the last term that carries a square root and conjugate it away:
        //   (A + t)/(A + t) with t radical -> (A - t) / (A^2 - t^2).
        let Some(rad_at) = terms.iter().rposition(|&t| contains_sqrt(arena, t)) else {
            break;
        };
        let t = terms[rad_at];
        let mut others: Vec<ExprId> = Vec::with_capacity(terms.len() - 1);
        others.extend_from_slice(&terms[..rad_at]);
        others.extend_from_slice(&terms[rad_at + 1..]);
        let a = if others.is_empty() {
            ExprId::ZERO
        } else {
            arena.add(region, &others)
        };
        let conj = arena.sub(region, a, t);
        num = arena.mul(region, &[num, conj]);
        let a2 = arena.pow(region, a, arena.int(region, 2));
        let t2 = radical_square(arena, region, t);
        let new_den = arena.sub(region, a2, t2);
        den = simplify_sqrt_powers(arena, region, crate::algebra::expand(arena, new_den));
    }
    if contains_sqrt(arena, den) {
        return None;
    }
    let inv = arena.pow(region, den, arena.int(region, -1));
    let out = arena.mul(region, &[num, inv]);
    Some(crate::engine::simplify_fast(arena, out))
}

fn radical_square(arena: &Arena, region: RegionKind, term: ExprId) -> ExprId {
    match sqrt_factor(arena, term) {
        Some((rad, rest)) => {
            // (c_i * sqrt(r))^2 = r * prod c_i^2, with each factor's own
            // square root folded (so `2*sqrt(a)*sqrt(b)` squares to `4ab`).
            let mut factors: Vec<ExprId> = Vec::with_capacity(rest.len() + 1);
            factors.push(rad);
            for f in rest {
                factors.push(square_factor(arena, region, f));
            }
            arena.mul(region, &factors)
        }
        None => square_factor(arena, region, term),
    }
}

/// `x^2` with nested square roots folded.
fn square_factor(arena: &Arena, region: RegionKind, x: ExprId) -> ExprId {
    if let Some((rad, rest)) = sqrt_factor(arena, x) {
        let mut factors: Vec<ExprId> = Vec::with_capacity(rest.len() + 1);
        factors.push(rad);
        for f in rest {
            factors.push(square_factor(arena, region, f));
        }
        return arena.mul(region, &factors);
    }
    let sq = arena.pow(region, x, arena.int(region, 2));
    simplify_sqrt_powers(arena, region, sq)
}

/// Folds `sqrt(r)^(2k) -> r^k` and `sqrt(r)^(2k+1) -> r^k*sqrt(r)`.
fn simplify_sqrt_powers(arena: &Arena, region: RegionKind, expr: ExprId) -> ExprId {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let child = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if child != id && !memo.contains_key(&child) {
                stack.push((child, 0));
            }
            continue;
        }
        stack.pop();
        let children = arena.children_of(id);
        let mut changed = false;
        let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
        for &c in children {
            let nc = memo.get(&c).copied().unwrap_or(c);
            if nc != c {
                changed = true;
            }
            new_children.push(nc);
        }
        let out = if arena.op(id) == Op::Pow && new_children.len() == 2 {
            let (base, exp) = (new_children[0], new_children[1]);
            if let Some(k) = int_value(arena, exp) {
                if let Some((rad, rest)) = sqrt_factor(arena, base) {
                    if rest.is_empty() && k >= 0 {
                        let half = k / 2;
                        let mut parts: Vec<ExprId> = Vec::with_capacity(2);
                        if half > 0 {
                            parts.push(arena.pow(region, rad, arena.int(region, half)));
                        }
                        if k % 2 == 1 {
                            parts.push(arena.intern_fun(region, FunKind::Sqrt, &[rad]));
                        }
                        let value = if parts.is_empty() {
                            ExprId::ONE
                        } else {
                            arena.mul(region, &parts)
                        };
                        memo.insert(id, value);
                        continue;
                    }
                }
            }
            if changed {
                arena.pow(region, base, exp)
            } else {
                id
            }
        } else if changed {
            rebuild_node(arena, region, id, &new_children)
        } else {
            id
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Denests `sqrt(a + b*sqrt(c))` when `a^2 - b^2*c` is a rational square.
pub fn sqrtdenest(arena: &Arena, expr: ExprId) -> ExprId {
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        sqrtdenest_node(arena, region, id)
    })
}

fn sqrtdenest_node(arena: &Arena, region: RegionKind, id: ExprId) -> Option<ExprId> {
    let arg = if arena.op(id) == Op::Fun && arena.fun_kind(id) == Some(FunKind::Sqrt) {
        let args = arena.children_of(id);
        (args.len() == 1).then(|| args[0])?
    } else if arena.op(id) == Op::Pow {
        let ch = arena.children_of(id);
        (ch.len() == 2 && is_half(arena, ch[1])).then(|| ch[0])?
    } else {
        return None;
    };
    if arena.op(arg) != Op::Add {
        return None;
    }
    let terms = arena.children_of(arg);
    if terms.len() != 2 {
        return None;
    }
    let mut rational: Option<(i128, i128)> = None;
    let mut radical: Option<(i128, i128, i128, i128)> = None; // (b_n,b_d,c_n,c_d)
    for &t in terms {
        if let Some(r) = rational_value(arena, t) {
            if rational.is_some() {
                return None;
            }
            rational = Some(r);
            continue;
        }
        let (b, c) = split_radical_coefficient(arena, t)?;
        if radical.is_some() {
            return None;
        }
        radical = Some((b.0, b.1, c.0, c.1));
    }
    let (a_n, a_d) = rational?;
    let (b_n, b_d, c_n, c_d) = radical?;

    // d = a^2 - b^2*c over the common denominator.
    let a_num = a_n;
    let a_den = a_d;
    let b_num = b_n;
    let b_den = b_d;
    let c_num = c_n;
    let c_den = c_d;
    let d_num = a_num * a_num * b_den * b_den * c_den - b_num * b_num * c_num * a_den * a_den;
    let d_den = a_den * a_den * b_den * b_den * c_den;
    if d_den == 0 || d_num < 0 {
        return None;
    }
    let (r_n, r_d) = exact_sqrt_rational(d_num, d_den)?;
    let two = 2i128;
    // u = (a + r)/2, v = (a - r)/2
    let u_num = a_num * r_d + r_n * a_den;
    let u_den = two * a_den * r_d;
    let v_num = a_num * r_d - r_n * a_den;
    let v_den = two * a_den * r_d;
    let (u_num, u_den) = reduce_ratio(u_num, u_den)?;
    let (v_num, v_den) = reduce_ratio(v_num, v_den)?;
    if u_num < 0 || v_num < 0 {
        return None;
    }
    let sqrt_u = sqrt_of_rational(arena, region, u_num, u_den)?;
    let sqrt_v = if v_num == 0 {
        ExprId::ZERO
    } else {
        sqrt_of_rational(arena, region, v_num, v_den)?
    };
    let out = if b_num >= 0 {
        arena.add(region, &[sqrt_u, sqrt_v])
    } else {
        arena.sub(region, sqrt_u, sqrt_v)
    };
    (out != id).then_some(out)
}

fn split_radical_coefficient(arena: &Arena, term: ExprId) -> Option<((i128, i128), (i128, i128))> {
    let (rad, rest) = sqrt_factor(arena, term)?;
    let rest_prod = if rest.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(RegionKind::Scratch, &rest)
    };
    let b = rational_value(arena, rest_prod)?;
    let c = rational_value(arena, rad)?;
    Some((b, c))
}

fn reduce_ratio(num: i128, den: i128) -> Option<(i128, i128)> {
    if den == 0 {
        return None;
    }
    let mut a = num;
    let mut b = den;
    if b < 0 {
        a = -a;
        b = -b;
    }
    let g = gcd_i128(a.unsigned_abs(), b.unsigned_abs()) as i128;
    Some((a / g, b / g))
}

fn gcd_i128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// `sqrt(num/den)`, folding perfect rational squares.
fn sqrt_of_rational(arena: &Arena, region: RegionKind, num: i128, den: i128) -> Option<ExprId> {
    let val = rational_expr(arena, region, num, den)?;
    if is_one(arena, val) {
        return Some(ExprId::ONE);
    }
    if let Some((sn, sd)) = exact_sqrt_rational(num, den) {
        return rational_expr(arena, region, sn, sd);
    }
    Some(arena.intern_fun(region, FunKind::Sqrt, &[val]))
}

fn rational_expr(arena: &Arena, region: RegionKind, num: i128, den: i128) -> Option<ExprId> {
    if num < i64::MIN as i128
        || num > i64::MAX as i128
        || den < i64::MIN as i128
        || den > i64::MAX as i128
    {
        return None;
    }
    if den == 1 {
        return Some(arena.int(region, num as i64));
    }
    Some(arena.rat(region, num as i64, den as i64))
}

// ======================================================================
// nsimplify
// ======================================================================

/// Converts float leaves to exact rationals (continued-fraction convergents)
/// or simple rational multiples of `pi`, `e`, `sqrt(2)` and `sqrt(3)`.
pub fn nsimplify(arena: &Arena, expr: ExprId, tol: f64) -> ExprId {
    let tol = if tol > 0.0 { tol } else { 1e-10 };
    bottom_up_rewrite(arena, expr, |arena, region, id| {
        nsimplify_node(arena, region, id, tol)
    })
}

fn nsimplify_node(arena: &Arena, region: RegionKind, id: ExprId, tol: f64) -> Option<ExprId> {
    let ext = arena.ext_of(id)?;
    if ext.kind != ExtKind::Float {
        return None;
    }
    let value = f64::from_bits(ext.aux_u64());
    if !value.is_finite() {
        return None;
    }
    if value == value.round() && value.abs() < 1e15 {
        return Some(arena.int(region, value as i64));
    }
    let sqrt2 = std::f64::consts::SQRT_2;
    let sqrt3 = 3.0f64.sqrt();
    let bases: [(f64, NsimplifyBase); 4] = [
        (std::f64::consts::PI, NsimplifyBase::Const(ConstId::Pi)),
        (std::f64::consts::E, NsimplifyBase::Const(ConstId::E)),
        (sqrt2, NsimplifyBase::Sqrt(2)),
        (sqrt3, NsimplifyBase::Sqrt(3)),
    ];
    for (base_value, base) in bases {
        if base_value == 0.0 {
            continue;
        }
        let scaled = value / base_value;
        let Some((p, q)) = cf_rational(scaled, 1000, tol / base_value.abs()) else {
            continue;
        };
        if q == 0 {
            continue;
        }
        let base_expr = match base {
            NsimplifyBase::Const(c) => arena.const_in_region(region, c),
            NsimplifyBase::Sqrt(n) => {
                let arg = arena.int(region, n);
                arena.intern_fun(region, FunKind::Sqrt, &[arg])
            }
        };
        let coeff = if q == 1 {
            arena.int(region, p as i64)
        } else if p >= i64::MIN as i128
            && p <= i64::MAX as i128
            && q >= i64::MIN as i128
            && q <= i64::MAX as i128
        {
            arena.rat(region, p as i64, q as i64)
        } else {
            continue;
        };
        return Some(arena.mul(region, &[coeff, base_expr]));
    }
    if let Some((num, den)) = cf_rational(value, 1_000_000, tol) {
        return rational_expr(arena, region, num, den);
    }
    None
}

enum NsimplifyBase {
    Const(ConstId),
    Sqrt(i64),
}

/// Continued-fraction convergents with bounded denominator.
fn cf_rational(x: f64, max_den: i128, tol: f64) -> Option<(i128, i128)> {
    if !x.is_finite() {
        return None;
    }
    if x == x.round() && x.abs() < 1e15 {
        return Some((x as i128, 1));
    }
    let mut h0 = 0i128;
    let mut h1 = 1i128;
    let mut k0 = 1i128;
    let mut k1 = 0i128;
    let mut frac = x;
    for _ in 0..64 {
        let a = frac.floor();
        if !a.is_finite() || a.abs() > 1e15 {
            return None;
        }
        let a = a as i128;
        let h2 = a.checked_mul(h1)?.checked_add(h0)?;
        let k2 = a.checked_mul(k1)?.checked_add(k0)?;
        if k2 == 0 || k2 > max_den {
            return None;
        }
        if k2 > 0 {
            let approx = h2 as f64 / k2 as f64;
            if (approx - x).abs() <= tol {
                return Some((h2, k2));
            }
        }
        h0 = h1;
        h1 = h2;
        k0 = k1;
        k1 = k2;
        let rem = frac - a as f64;
        if rem.abs() < 1e-15 {
            return None;
        }
        frac = 1.0 / rem;
    }
    None
}
