//! `trigsimp` fast-path pattern table and the `simplify` front end.
//!
//! The 45 patterns mirror SymPy's `_trigpats()` division / add / identity /
//! artifact tables (`docs/research/06-sympy.md` §4.2.2). Division patterns are
//! order-sensitive and use an exponent-counting fast path before the generic
//! structural matchers. The final candidate is chosen by [`Measure`] with the
//! original expression first on ties, and `simplify` applies SymPy's
//! `ratio = 1.7` inflation guard.

use zym_core::{Arena, Assumptions, ExprId, FeatFlags, FunKind, Op};

use crate::ac_matcher::expr_eq;
use crate::cost::Measure;
use crate::engine::{simplify_ground, simplify_local, Rewriter, RuleCtx, RuleDb};
use crate::fxhash::FxHashMap;
use crate::trig::fu::{
    call, fun_arg, int_coeff, is_trig_fun, neg, pow_int, rebuild_product, split_coeff,
    split_signed, tr10i_rule,
};

/// SymPy `simplify` inflation guard.
pub const SIMPLIFY_RATIO: f64 = 1.7;

/// Number of fast patterns in [`FAST_PATTERN_NAMES`].
pub const FAST_PATTERN_COUNT: usize = 45;

/// Names of the 45 patterns, in evaluation order.
pub const FAST_PATTERN_NAMES: [&str; FAST_PATTERN_COUNT] = [
    // 0..8: division (order-sensitive)
    "sin^a/cos^a -> tan^a",
    "cos^a/sin^a -> cot^a",
    "1/cos -> sec",
    "1/sin -> csc",
    "sin^2/cos^2 -> tan^2",
    "cos^2/sin^2 -> cot^2",
    "sin^3/cos^3 -> tan^3",
    "cos^3/sin^3 -> cot^3",
    "sin^a*csc^a -> 1",
    // 9..15
    "cos^a*sec^a -> 1",
    "tan^a*cot^a -> 1",
    "tan^a/sec^a -> sin^a",
    "cot^a/csc^a -> cos^a",
    "tan^a*cos^a -> sin^a",
    "cot^a*sin^a -> cos^a",
    // 15..30: identity / add
    "sin^2+cos^2 -> 1",
    "1-sin^2 -> cos^2",
    "1-cos^2 -> sin^2",
    "1+tan^2 -> sec^2",
    "1+cot^2 -> csc^2",
    "sec^2-1 -> tan^2",
    "csc^2-1 -> cot^2",
    "sec^2-tan^2 -> 1",
    "csc^2-cot^2 -> 1",
    "cos^2-sin^2 -> cos(2x)",
    "sin^2-cos^2 -> -cos(2x)",
    "2*sin*cos -> sin(2x)",
    "1+cos(2x) -> 2cos^2(x)",
    "1-cos(2x) -> 2sin^2(x)",
    "1+sin(2x) -> (sin x+cos x)^2",
    // 30..39: angle addition
    "sin cos + cos sin -> sin(a+b)",
    "sin cos - cos sin -> sin(a-b)",
    "cos cos - sin sin -> cos(a+b)",
    "cos cos + sin sin -> cos(a-b)",
    "tan a+tan b -> sin(a+b)/(cos a cos b)",
    "tan a-tan b -> sin(a-b)/(cos a cos b)",
    "cot x+tan x -> 2/sin(2x)",
    "cot x-tan x -> 2cot(2x)",
    "sec^a/tan^a -> csc^a",
    "csc^a/cot^a -> sec^a",
    // 40..44: artifacts
    "A - A cos^2 -> A sin^2",
    "A - A sin^2 -> A cos^2",
    "A - A cos^-2 -> -A tan^2",
    "A - A sin^-2 -> -A cot^2",
    "A cos^2 - A -> -A sin^2",
];

fn trig_pow(ctx: &RuleCtx<'_>, kind: FunKind, arg: ExprId, e: i64) -> ExprId {
    let f = call(ctx, kind, arg);
    if e == 1 {
        f
    } else {
        ctx.arena.pow(ctx.region, f, ctx.arena.int(ctx.region, e))
    }
}

fn product_entries(
    ctx: &RuleCtx<'_>,
    id: ExprId,
) -> Option<(Option<ExprId>, Vec<(FunKind, ExprId, i64)>)> {
    let (coeff, factors) = split_coeff(ctx.arena, id);
    let mut entries = Vec::with_capacity(factors.len());
    for f in factors {
        let (kind, arg, e) = super::fu::trig_factor(ctx.arena, f)?;
        entries.push((kind, arg, e));
    }
    Some((coeff, entries))
}

fn times_coeff(ctx: &RuleCtx<'_>, coeff: Option<ExprId>, e: ExprId) -> ExprId {
    match coeff {
        Some(c) => ctx.arena.mul(ctx.region, &[c, e]),
        None => e,
    }
}

fn same_arg(arena: &Arena, a: ExprId, b: ExprId) -> bool {
    expr_eq(arena, a, b)
}

// ----------------------------------------------------------------------
// Division patterns (0..7)
// ----------------------------------------------------------------------

fn division_pattern(index: usize, ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    // 1/cos and 1/sin are bare Pow nodes.
    if index == 2 || index == 3 {
        let (base, e) = pow_int(arena, id)?;
        if e != -1 {
            return None;
        }
        if index == 2 {
            let arg = fun_arg(arena, base, FunKind::Cos)?;
            return Some(call(ctx, FunKind::Sec, arg));
        }
        let arg = fun_arg(arena, base, FunKind::Sin)?;
        return Some(call(ctx, FunKind::Csc, arg));
    }

    let (coeff, entries) = product_entries(ctx, id)?;
    if entries.len() != 2 {
        return None;
    }
    let (k1, a1, e1) = entries[0];
    let (k2, a2, e2) = entries[1];
    let same = same_arg(arena, a1, a2);
    match index {
        0 | 4 | 6 => {
            if k1 == FunKind::Sin
                && k2 == FunKind::Cos
                && same
                && e1 != 0
                && e1 == -e2
                && (index == 0 || e1 == if index == 4 { 2 } else { 3 })
            {
                return Some(times_coeff(ctx, coeff, trig_pow(ctx, FunKind::Tan, a1, e1)));
            }
        }
        1 | 5 | 7 => {
            if k1 == FunKind::Cos
                && k2 == FunKind::Sin
                && same
                && e1 != 0
                && e1 == -e2
                && (index == 1 || e1 == if index == 5 { 2 } else { 3 })
            {
                return Some(times_coeff(ctx, coeff, trig_pow(ctx, FunKind::Cot, a1, e1)));
            }
        }
        8 | 9 | 10 => {
            if !same || e1 != e2 {
                return None;
            }
            let (want_a, want_b) = match index {
                8 => (FunKind::Sin, FunKind::Csc),
                9 => (FunKind::Cos, FunKind::Sec),
                _ => (FunKind::Tan, FunKind::Cot),
            };
            if (k1 == want_a && k2 == want_b) || (k1 == want_b && k2 == want_a) {
                return Some(times_coeff(ctx, coeff, ExprId::ONE));
            }
        }
        11 | 38 => {
            // tan/sec -> sin ; sec/tan -> csc
            let (num_kind, out) = if index == 11 {
                (FunKind::Tan, FunKind::Sin)
            } else {
                (FunKind::Sec, FunKind::Csc)
            };
            if same {
                if k1 == num_kind && k2 != num_kind && e1 != 0 && e2 == -e1 {
                    return Some(times_coeff(ctx, coeff, trig_pow(ctx, out, a1, e1)));
                }
                if k2 == num_kind && k1 != num_kind && e2 != 0 && e1 == -e2 {
                    return Some(times_coeff(ctx, coeff, trig_pow(ctx, out, a2, e2)));
                }
            }
        }
        12 | 39 => {
            // cot/csc -> cos ; csc/cot -> sec
            let (num_kind, out) = if index == 12 {
                (FunKind::Cot, FunKind::Cos)
            } else {
                (FunKind::Csc, FunKind::Sec)
            };
            if same {
                if k1 == num_kind && k2 != num_kind && e1 != 0 && e2 == -e1 {
                    return Some(times_coeff(ctx, coeff, trig_pow(ctx, out, a1, e1)));
                }
                if k2 == num_kind && k1 != num_kind && e2 != 0 && e1 == -e2 {
                    return Some(times_coeff(ctx, coeff, trig_pow(ctx, out, a2, e2)));
                }
            }
        }
        13 | 14 => {
            if !same || e1 != e2 {
                return None;
            }
            let (want_a, other_kind, out) = if index == 13 {
                (FunKind::Tan, FunKind::Cos, FunKind::Sin)
            } else {
                (FunKind::Cot, FunKind::Sin, FunKind::Cos)
            };
            if (k1 == want_a && k2 == other_kind) || (k2 == want_a && k1 == other_kind) {
                let arg = if k1 == want_a { a1 } else { a2 };
                let e = if k1 == want_a { e1 } else { e2 };
                return Some(times_coeff(ctx, coeff, trig_pow(ctx, out, arg, e)));
            }
        }
        _ => {}
    }
    None
}

// ----------------------------------------------------------------------
// Add / identity patterns
// ----------------------------------------------------------------------

fn signed_trig(ctx: &RuleCtx<'_>, term: ExprId) -> Option<(i64, FunKind, ExprId, i64)> {
    let (sign, _, factors) = split_signed(ctx, term);
    if factors.len() != 1 {
        return None;
    }
    let (kind, arg, e) = super::fu::trig_factor(ctx.arena, factors[0])?;
    Some((sign, kind, arg, e))
}

fn signed_const(ctx: &RuleCtx<'_>, term: ExprId) -> Option<(i64, ExprId)> {
    let (sign, mag, factors) = split_signed(ctx, term);
    if !factors.is_empty() {
        return None;
    }
    Some((sign, mag.unwrap_or(ExprId::ONE)))
}

/// Signed coefficient expression of a term (`-2` for `-2*sin(x)`).
fn signed_coeff(ctx: &RuleCtx<'_>, sign: i64, coeff: Option<ExprId>) -> ExprId {
    let mag = coeff.unwrap_or(ExprId::ONE);
    if sign < 0 {
        ctx.arena.neg(ctx.region, mag)
    } else {
        mag
    }
}

#[derive(Clone, Copy)]
enum AddTerm {
    /// `c*sin(u)^e` / `c*cos(u)^e` with `e = ±2` (or `e = 1` for the mixed
    /// angle-addition forms).
    Pure {
        signed: ExprId,
        kind: FunKind,
        arg: ExprId,
        exp: i64,
    },
    /// `c*sin(u)*cos(v)`.
    Mixed {
        signed: ExprId,
        sin_arg: ExprId,
        cos_arg: ExprId,
    },
    Const {
        signed: ExprId,
    },
    Other,
}

/// Single-pass `Add` merger for the additive trig identities that dominate
/// the corpus. Bucketing is keyed by the angle `ExprId`, so each term is
/// classified once and each bucket is resolved once (`O(k)` expected).
///
/// Handles coefficient-aware Pythagoras (`a sin^2 + b cos^2`), the reciprocal
/// artifact pairs (`a/sin^2 - a`, `a/cos^2 - a`), and the angle-addition pair
/// `c sin(u) cos(v) ± c cos(u) sin(v)`. Anything else is left to the 45-pattern
/// table and Fu.
pub(crate) fn fast_add_merge(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let children = arena.children_of(id);
    if children.len() < 2 || children.len() > 32 {
        return None;
    }
    let mut terms: smallvec::SmallVec<[AddTerm; 32]> = smallvec::SmallVec::new();
    let mut used = [false; 32];
    for &term in children {
        let (sign, coeff, factors) = split_signed(ctx, term);
        if factors.is_empty() {
            terms.push(AddTerm::Const {
                signed: signed_coeff(ctx, sign, coeff),
            });
            continue;
        }
        if factors.len() == 1 {
            if let Some((kind, arg, exp)) = super::fu::trig_factor(arena, factors[0]) {
                if matches!(kind, FunKind::Sin | FunKind::Cos)
                    && (exp == 1 || exp == 2 || exp == -2)
                {
                    terms.push(AddTerm::Pure {
                        signed: signed_coeff(ctx, sign, coeff),
                        kind,
                        arg,
                        exp,
                    });
                    continue;
                }
            }
            terms.push(AddTerm::Other);
            continue;
        }
        if factors.len() == 2 {
            if let (Some((k1, a1, e1)), Some((k2, a2, e2))) = (
                super::fu::trig_factor(arena, factors[0]),
                super::fu::trig_factor(arena, factors[1]),
            ) {
                if e1 == 1 && e2 == 1 {
                    let mixed = if k1 == FunKind::Sin && k2 == FunKind::Cos {
                        Some((a1, a2))
                    } else if k1 == FunKind::Cos && k2 == FunKind::Sin {
                        Some((a2, a1))
                    } else {
                        None
                    };
                    if let Some((sin_arg, cos_arg)) = mixed {
                        terms.push(AddTerm::Mixed {
                            signed: signed_coeff(ctx, sign, coeff),
                            sin_arg,
                            cos_arg,
                        });
                        continue;
                    }
                }
            }
        }
        terms.push(AddTerm::Other);
    }

    let mut replacements: smallvec::SmallVec<[ExprId; 16]> = smallvec::SmallVec::new();
    let mut changed = false;

    // Angle buckets: combine sin^2/cos^2 and match reciprocal artifacts with
    // a constant term of the opposite sign.
    let mut buckets: FxHashMap<ExprId, smallvec::SmallVec<[usize; 4]>> = FxHashMap::default();
    for (i, t) in terms.iter().enumerate() {
        if let AddTerm::Pure {
            kind,
            arg,
            exp: 2 | -2,
            ..
        } = t
        {
            let _ = kind;
            buckets.entry(*arg).or_default().push(i);
        }
    }
    for (arg, idx) in buckets {
        let mut sin2 = None;
        let mut cos2 = None;
        let mut sin_inv = None;
        let mut cos_inv = None;
        for &i in &idx {
            if let AddTerm::Pure {
                signed, kind, exp, ..
            } = terms[i]
            {
                match (kind, exp) {
                    (FunKind::Sin, 2) => sin2 = Some((i, signed)),
                    (FunKind::Cos, 2) => cos2 = Some((i, signed)),
                    (FunKind::Sin, -2) => sin_inv = Some((i, signed)),
                    (FunKind::Cos, -2) => cos_inv = Some((i, signed)),
                    _ => {}
                }
            }
        }
        if let (Some((i, a)), Some((j, b))) = (sin2, cos2) {
            // Only positive coefficients combine directly; a negative pair is
            // the negation of `|a| sin^2 + |b| cos^2` and is left alone.
            let a_pos = arena.ask(a, zym_core::Predicate::Positive).is_true();
            let b_pos = arena.ask(b, zym_core::Predicate::Positive).is_true();
            if a_pos && b_pos {
                used[i] = true;
                used[j] = true;
                if expr_eq(arena, a, b) {
                    replacements.push(a);
                } else {
                    let cos2e = trig_pow(ctx, FunKind::Cos, arg, 2);
                    let diff = arena.sub(ctx.region, b, a);
                    let term = arena.mul(ctx.region, &[diff, cos2e]);
                    replacements.push(arena.add(ctx.region, &[a, term]));
                }
                changed = true;
            }
        }
        for (inv, fun) in [(sin_inv, FunKind::Cot), (cos_inv, FunKind::Tan)] {
            let Some((i, a)) = inv else { continue };
            // Find a constant `-a`.
            let neg_a = arena.neg(ctx.region, a);
            if let Some(j) = terms.iter().position(
                |t| matches!(t, AddTerm::Const { signed } if expr_eq(arena, *signed, neg_a)),
            ) {
                if !used[j] {
                    used[i] = true;
                    used[j] = true;
                    let f = call(ctx, fun, arg);
                    let f2 = arena.pow(ctx.region, f, arena.int(ctx.region, 2));
                    replacements.push(arena.mul(ctx.region, &[a, f2]));
                    changed = true;
                }
            }
        }
    }

    // Mixed angle-addition pairs, bucketed by (sin argument, cos argument).
    let mut mixed: FxHashMap<(ExprId, ExprId), smallvec::SmallVec<[usize; 2]>> =
        FxHashMap::default();
    for (i, t) in terms.iter().enumerate() {
        if let AddTerm::Mixed {
            sin_arg, cos_arg, ..
        } = t
        {
            mixed.entry((*sin_arg, *cos_arg)).or_default().push(i);
        }
    }
    let mut visited: FxHashMap<(ExprId, ExprId), bool> = FxHashMap::default();
    for ((sin_arg, cos_arg), idx) in &mixed {
        if *visited.get(&(*sin_arg, *cos_arg)).unwrap_or(&false) {
            continue;
        }
        // `sin(u)cos(v)` pairs with `cos(u)sin(v)`, whose bucketed key is
        // `(v, u)`. The equal-angle case `u == v` pairs within one bucket.
        let (i, j) = if sin_arg == cos_arg {
            if idx.len() != 2 {
                continue;
            }
            visited.insert((*sin_arg, *cos_arg), true);
            (idx[0], idx[1])
        } else {
            let other_key = (*cos_arg, *sin_arg);
            let Some(other) = mixed.get(&other_key) else {
                continue;
            };
            visited.insert((*sin_arg, *cos_arg), true);
            visited.insert(other_key, true);
            if idx.len() != 1 || other.len() != 1 {
                continue;
            }
            (idx[0], other[0])
        };
        if used[i] || used[j] || i == j {
            continue;
        }
        let AddTerm::Mixed { signed: a, .. } = terms[i] else {
            continue;
        };
        let AddTerm::Mixed { signed: b, .. } = terms[j] else {
            continue;
        };
        // `sin u cos v + cos u sin v = sin(u+v)`; a sign flip on the second
        // term selects the difference. The shared coefficient factors out.
        let a_neg = arena.ask(a, zym_core::Predicate::Negative).is_true();
        let b_neg = arena.ask(b, zym_core::Predicate::Negative).is_true();
        if a_neg != b_neg && !expr_eq(arena, a, b) {
            // Opposite signs: require equal magnitudes to factor a coefficient.
            if !expr_eq(arena, arena.neg(ctx.region, a), b) {
                continue;
            }
        } else if !expr_eq(arena, a, b) {
            continue;
        }
        let mag = if a_neg { arena.neg(ctx.region, a) } else { a };
        let sign = if a_neg { -1 } else { 1 };
        let arg = if a_neg == b_neg {
            arena.add(ctx.region, &[*sin_arg, *cos_arg])
        } else {
            arena.add(ctx.region, &[*sin_arg, neg(ctx, *cos_arg)])
        };
        let s = call(ctx, FunKind::Sin, arg);
        let out = if mag == ExprId::ONE {
            s
        } else {
            arena.mul(ctx.region, &[mag, s])
        };
        used[i] = true;
        used[j] = true;
        replacements.push(if sign < 0 { neg(ctx, out) } else { out });
        changed = true;
    }

    if !changed {
        return None;
    }
    let mut parts: smallvec::SmallVec<[ExprId; 32]> = smallvec::SmallVec::new();
    for (i, &term) in children.iter().enumerate() {
        if !used[i] {
            parts.push(term);
        }
    }
    parts.extend(replacements);
    Some(arena.add(ctx.region, &parts))
}

fn add_identity(index: usize, ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    let (t1, t2) = (ch[0], ch[1]);

    match index {
        15 => {
            // `a*sin(u)^2 + b*cos(u)^2 = b + (a - b)*cos(u)^2` (and the
            // equivalent sine-residual form). The coefficients must be carried
            // through: `2*sin^2 + 2*cos^2` is 2, not 1, and `5*cos^2 + 2*sin^2`
            // is `2 + 3*cos^2`. Keep the `cos^2` residual because TR7 can turn
            // it into a first-harmonic `cos(2u)` term.
            let (s1, c1, f1) = split_signed(ctx, t1);
            let (s2, c2, f2) = split_signed(ctx, t2);
            if f1.len() != 1 || f2.len() != 1 {
                return None;
            }
            let (k1, a1, e1) = super::fu::trig_factor(arena, f1[0])?;
            let (k2, a2, e2) = super::fu::trig_factor(arena, f2[0])?;
            let pair = |k1: FunKind, k2: FunKind| {
                let mut v = [k1, k2];
                v.zym_stable_by_key(|k| *k as u32);
                v
            };
            if s1 > 0
                && s2 > 0
                && e1 == 2
                && e2 == 2
                && same_arg(arena, a1, a2)
                && pair(k1, k2) == [FunKind::Sin, FunKind::Cos]
            {
                let (sin_c, cos_c) = if k1 == FunKind::Sin {
                    (c1.unwrap_or(ExprId::ONE), c2.unwrap_or(ExprId::ONE))
                } else {
                    (c2.unwrap_or(ExprId::ONE), c1.unwrap_or(ExprId::ONE))
                };
                if expr_eq(arena, sin_c, cos_c) {
                    return Some(sin_c);
                }
                let arg = if k1 == FunKind::Sin { a1 } else { a2 };
                let cos2 = trig_pow(ctx, FunKind::Cos, arg, 2);
                let diff = arena.sub(ctx.region, cos_c, sin_c);
                let term = arena.mul(ctx.region, &[diff, cos2]);
                return Some(arena.add(ctx.region, &[sin_c, term]));
            }
        }
        16 | 17 => {
            for (ct, tt) in [(t1, t2), (t2, t1)] {
                let Some((sc, mag)) = signed_const(ctx, ct) else {
                    continue;
                };
                // `1 - cos^2 = sin^2` only for a unit constant: `4 - cos^2`
                // must stay `4 - cos^2`, not collapse to `sin^2`.
                if mag != ExprId::ONE {
                    continue;
                }
                let Some((st, kind, arg, e)) = signed_trig(ctx, tt) else {
                    continue;
                };
                let want = if index == 16 {
                    FunKind::Sin
                } else {
                    FunKind::Cos
                };
                let out = if index == 16 {
                    FunKind::Cos
                } else {
                    FunKind::Sin
                };
                if kind == want && e == 2 && st == -sc {
                    let o = trig_pow(ctx, out, arg, 2);
                    return Some(if sc < 0 { neg(ctx, o) } else { o });
                }
            }
        }
        18 | 19 => {
            for (ct, tt) in [(t1, t2), (t2, t1)] {
                let (sc, _) = signed_const(ctx, ct)?;
                let (st, kind, arg, e) = signed_trig(ctx, tt)?;
                let (want, out) = if index == 18 {
                    (FunKind::Tan, FunKind::Sec)
                } else {
                    (FunKind::Cot, FunKind::Csc)
                };
                if kind == want && e == 2 && sc == st {
                    let o = trig_pow(ctx, out, arg, 2);
                    return Some(if sc < 0 { neg(ctx, o) } else { o });
                }
            }
        }
        20 | 21 => {
            for (tt, ct) in [(t1, t2), (t2, t1)] {
                let (st, kind, arg, e) = signed_trig(ctx, tt)?;
                let (sc, _) = signed_const(ctx, ct)?;
                let (want, out) = if index == 20 {
                    (FunKind::Sec, FunKind::Tan)
                } else {
                    (FunKind::Csc, FunKind::Cot)
                };
                if kind == want && e == 2 && st == -sc {
                    let o = trig_pow(ctx, out, arg, 2);
                    return Some(if st < 0 { neg(ctx, o) } else { o });
                }
            }
        }
        22 | 23 => {
            let (s1, k1, a1, e1) = signed_trig(ctx, t1)?;
            let (s2, k2, a2, e2) = signed_trig(ctx, t2)?;
            let (want_a, want_b, _) = if index == 22 {
                (FunKind::Sec, FunKind::Tan, ())
            } else {
                (FunKind::Csc, FunKind::Cot, ())
            };
            if e1 == 2 && e2 == 2 && same_arg(arena, a1, a2) && s1 == -s2 {
                let ok = (k1 == want_a && k2 == want_b) || (k1 == want_b && k2 == want_a);
                if ok {
                    // `sec^2 - tan^2 = +1` and `tan^2 - sec^2 = -1` (and the
                    // csc/cot pair): the sign belongs to the Sec/Csc term, not
                    // to whichever term happens to sort first.
                    let sec_sign = if k1 == want_a {
                        s1
                    } else if k2 == want_a {
                        s2
                    } else {
                        return None;
                    };
                    let out = ExprId::ONE;
                    return Some(if sec_sign < 0 { neg(ctx, out) } else { out });
                }
            }
        }
        24 | 25 => {
            let (s1, k1, a1, e1) = signed_trig(ctx, t1)?;
            let (s2, k2, a2, e2) = signed_trig(ctx, t2)?;
            if e1 == 2 && e2 == 2 && same_arg(arena, a1, a2) && s1 == -s2 {
                let pair = {
                    let mut v = [k1, k2];
                    v.zym_stable_by_key(|k| *k as u32);
                    v
                };
                if pair == [FunKind::Sin, FunKind::Cos] {
                    let two_x = arena.mul(ctx.region, &[arena.int(ctx.region, 2), a1]);
                    let c2 = call(ctx, FunKind::Cos, two_x);
                    let s2v = if k1 == FunKind::Cos { s1 } else { s2 };
                    return Some(if s2v < 0 { neg(ctx, c2) } else { c2 });
                }
            }
        }
        27 | 28 | 29 => {
            for (ct, tt) in [(t1, t2), (t2, t1)] {
                let (sc, _) = signed_const(ctx, ct)?;
                let (st, kind, arg, e) = signed_trig(ctx, tt)?;
                if e != 1 {
                    continue;
                }
                let want = if index == 27 {
                    FunKind::Cos
                } else {
                    FunKind::Sin
                };
                if kind != want {
                    continue;
                }
                // These identities apply to a genuine double angle `f(2u)`;
                // a bare `f(x)` would turn into a half-angle form that is not
                // simpler.
                let (coeff, body) = split_coeff(arena, arg);
                let k = match coeff.and_then(|c| int_coeff(arena, c)) {
                    Some(k) if k % 2 == 0 && k != 0 && !body.is_empty() => k,
                    _ => continue,
                };
                let _ = k;
                let half = arena.mul(ctx.region, &[arena.rat(ctx.region, 1, 2), arg]);
                let two = arena.int(ctx.region, 2);
                if index == 29 {
                    if sc == st {
                        let s = call(ctx, FunKind::Sin, half);
                        let c = call(ctx, FunKind::Cos, half);
                        let inner = arena.add(ctx.region, &[s, c]);
                        let sq = arena.pow(ctx.region, inner, two);
                        return Some(if sc < 0 { neg(ctx, sq) } else { sq });
                    }
                    continue;
                }
                let rel = st * sc;
                let want_rel = if index == 27 { 1 } else { -1 };
                if rel != want_rel {
                    continue;
                }
                let out = if index == 27 {
                    let c = call(ctx, FunKind::Cos, half);
                    arena.mul(ctx.region, &[two, arena.pow(ctx.region, c, two)])
                } else {
                    let s = call(ctx, FunKind::Sin, half);
                    arena.mul(ctx.region, &[two, arena.pow(ctx.region, s, two)])
                };
                return Some(if sc < 0 { neg(ctx, out) } else { out });
            }
        }
        30..=33 => {
            return tr10i_rule(ctx, id);
        }
        34 | 35 => {
            let (s1, _, f1) = split_signed(ctx, t1);
            let (s2, _, f2) = split_signed(ctx, t2);
            if f1.len() != 1 || f2.len() != 1 {
                return None;
            }
            let a = fun_arg(arena, f1[0], FunKind::Tan)?;
            let b = fun_arg(arena, f2[0], FunKind::Tan)?;
            let sign_out = if s1 < 0 { -1 } else { 1 };
            let rel = s2 * sign_out;
            let arg = if rel < 0 {
                arena.add(ctx.region, &[a, neg(ctx, b)])
            } else {
                arena.add(ctx.region, &[a, b])
            };
            let s = call(ctx, FunKind::Sin, arg);
            let ca = call(ctx, FunKind::Cos, a);
            let cb = call(ctx, FunKind::Cos, b);
            let inv = arena.pow(
                ctx.region,
                arena.mul(ctx.region, &[ca, cb]),
                arena.int(ctx.region, -1),
            );
            let out = arena.mul(ctx.region, &[s, inv]);
            return Some(if sign_out < 0 { neg(ctx, out) } else { out });
        }
        36 | 37 => {
            for (pt, tt) in [(t1, t2), (t2, t1)] {
                let (sp, _, fp) = split_signed(ctx, pt);
                let (st, _, ft) = split_signed(ctx, tt);
                if fp.len() != 1 || ft.len() != 1 || sp < 0 {
                    continue;
                }
                let (kp, a) = is_trig_fun(arena, fp[0])?;
                let (kt, b) = is_trig_fun(arena, ft[0])?;
                if !same_arg(arena, a, b) {
                    continue;
                }
                let two_x = arena.mul(ctx.region, &[arena.int(ctx.region, 2), a]);
                if index == 36 && kp == FunKind::Cot && kt == FunKind::Tan {
                    let s = call(ctx, FunKind::Sin, two_x);
                    let inv = arena.pow(ctx.region, s, arena.int(ctx.region, -1));
                    return Some(arena.mul(ctx.region, &[arena.int(ctx.region, 2), inv]));
                }
                if index == 37 && kp == FunKind::Cot && kt == FunKind::Tan && st < 0 {
                    let c = call(ctx, FunKind::Cot, two_x);
                    return Some(arena.mul(ctx.region, &[arena.int(ctx.region, 2), c]));
                }
            }
        }
        _ => {}
    }
    None
}

// ----------------------------------------------------------------------
// Artifact patterns
// ----------------------------------------------------------------------

fn artifact_pattern(
    ctx: &RuleCtx<'_>,
    id: ExprId,
    want_kind: FunKind,
    want_exp: i64,
    complement: FunKind,
    negate: bool,
) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    for (pos, negt) in [(ch[0], ch[1]), (ch[1], ch[0])] {
        let (sp, cp, fp) = split_signed(ctx, pos);
        if sp < 0 {
            continue;
        }
        let (sn, cn, fn_) = split_signed(ctx, negt);
        if sn > 0 {
            continue;
        }
        // Locate the target trig power among the negative term's factors.
        let mut trig_idx = None;
        for (i, &f) in fn_.iter().enumerate() {
            if let Some((kind, arg, e)) = super::fu::trig_factor(arena, f) {
                if kind == want_kind && e == want_exp {
                    trig_idx = Some((i, arg));
                    break;
                }
            }
        }
        let Some((ti, arg)) = trig_idx else {
            continue;
        };
        let a_expr = rebuild_product(ctx, cp, &fp);
        let mut rest = Vec::with_capacity(fn_.len());
        for (i, &f) in fn_.iter().enumerate() {
            if i != ti {
                rest.push(f);
            }
        }
        let rest_expr = rebuild_product(ctx, cn, &rest);
        if !expr_eq(arena, a_expr, rest_expr) {
            continue;
        }
        let comp = call(ctx, complement, arg);
        let comp2 = arena.pow(ctx.region, comp, arena.int(ctx.region, 2));
        let body = arena.mul(ctx.region, &[a_expr, comp2]);
        return Some(if negate { neg(ctx, body) } else { body });
    }
    // Reversed form: A*cos^2 - A -> -A*sin^2.
    if negate {
        for (pos, negt) in [(ch[0], ch[1]), (ch[1], ch[0])] {
            let (sp, cp, fp) = split_signed(ctx, pos);
            if sp < 0 {
                continue;
            }
            let (sn, cn, fn_) = split_signed(ctx, negt);
            if sn > 0 {
                continue;
            }
            let mut trig_idx = None;
            for (i, &f) in fp.iter().enumerate() {
                if let Some((kind, arg, e)) = super::fu::trig_factor(arena, f) {
                    if kind == want_kind && e == want_exp {
                        trig_idx = Some((i, arg));
                        break;
                    }
                }
            }
            let Some((ti, arg)) = trig_idx else {
                continue;
            };
            let a_expr = rebuild_product(ctx, cn, &fn_);
            let mut rest = Vec::with_capacity(fp.len());
            for (i, &f) in fp.iter().enumerate() {
                if i != ti {
                    rest.push(f);
                }
            }
            let rest_expr = rebuild_product(ctx, cp, &rest);
            if !expr_eq(arena, a_expr, rest_expr) {
                continue;
            }
            let comp = call(ctx, complement, arg);
            let comp2 = arena.pow(ctx.region, comp, arena.int(ctx.region, 2));
            let body = arena.mul(ctx.region, &[a_expr, comp2]);
            // The reversed shape is already the negation of the forward
            // artifact (`A*cos^-2 - A = +A*tan^2`), so it must not be negated
            // a second time.
            return Some(body);
        }
    }
    None
}

// ----------------------------------------------------------------------
// Dispatcher
// ----------------------------------------------------------------------

fn apply_fast(index: usize, ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if index < 15 || index == 38 || index == 39 {
        return division_pattern(index, ctx, id);
    }
    if index <= 29 {
        return add_identity(index, ctx, id);
    }
    if index <= 39 {
        if index == 26 {
            // 2 sin cos -> sin(2x)
            if arena.op(id) != Op::Mul {
                return None;
            }
            let (coeff, entries) = product_entries(ctx, id)?;
            let k = int_coeff(arena, coeff?)?;
            if k != 2 || entries.len() != 2 {
                return None;
            }
            let (k1, a1, e1) = entries[0];
            let (k2, a2, e2) = entries[1];
            let pair = {
                let mut v = [k1, k2];
                v.zym_stable_by_key(|x| *x as u32);
                v
            };
            if pair == [FunKind::Sin, FunKind::Cos] && e1 == 1 && e2 == 1 && same_arg(arena, a1, a2)
            {
                let two_x = arena.mul(ctx.region, &[arena.int(ctx.region, 2), a1]);
                return Some(call(ctx, FunKind::Sin, two_x));
            }
            return None;
        }
        return add_identity(index, ctx, id);
    }
    match index {
        40 => artifact_pattern(ctx, id, FunKind::Cos, 2, FunKind::Sin, false),
        41 => artifact_pattern(ctx, id, FunKind::Sin, 2, FunKind::Cos, false),
        42 => artifact_pattern(ctx, id, FunKind::Cos, -2, FunKind::Tan, true),
        43 => artifact_pattern(ctx, id, FunKind::Sin, -2, FunKind::Cot, true),
        44 => artifact_pattern(ctx, id, FunKind::Cos, 2, FunKind::Sin, true),
        _ => None,
    }
}

/// One bottom-up pass through the 45-pattern table.
pub fn fast_pass(arena: &Arena, expr: ExprId) -> ExprId {
    // Every fast pattern needs a trig atom and at least one of the composite
    // heads (division, sum, or power). A tree with none of those cannot match
    // any of the 45 entries, so skip the rebuild-bearing traversal entirely.
    let feat = arena.meta(expr).feat_mask;
    if feat & zym_core::FeatFlags::HAS_ANY_TRIG == 0
        || feat
            & (zym_core::FeatFlags::HAS_ADD
                | zym_core::FeatFlags::HAS_MUL
                | zym_core::FeatFlags::HAS_POW)
            == 0
    {
        return expr;
    }
    let db = RuleDb::new();
    let mut rw = Rewriter::new(arena, &db);
    let out = rw.bottom_up(expr, |ctx, id| {
        if false {
            if let Some(out) = fast_add_merge(ctx, id) {
                return Some(out);
            }
        }
        for index in 0..FAST_PATTERN_COUNT {
            if let Some(out) = apply_fast(index, ctx, id) {
                return Some(out);
            }
        }
        None
    });
    arena.promote_to_base(out)
}

fn best_first(arena: &Arena, candidates: &[ExprId]) -> ExprId {
    let mut best = candidates[0];
    let mut bm = Measure::of(arena, best);
    for &id in &candidates[1..] {
        let m = Measure::of(arena, id);
        if m < bm {
            best = id;
            bm = m;
        }
    }
    best
}

/// The one canonical simplicity key used by every `simplify` decision.
///
/// `count_ops` is primary (SymPy's `simplify` objective), and the trig-atom
/// count is the tie-break, so `2*exp(x)/(exp(x)+exp(-x)) -> 2*tanh(x)` wins on
/// ops while a pure trig collapse still wins when the op count is unchanged.
/// The intermediate candidate picker and the final never-bloat guard share
/// this comparator, so they cannot disagree about what "simpler" means.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SimplifyKey {
    ops: u16,
    trig: u16,
}

impl SimplifyKey {
    /// Reads the key in `O(1)` from the aggregated node metadata.
    #[inline(always)]
    fn of(arena: &Arena, id: ExprId) -> Self {
        let m = arena.meta(id);
        Self {
            ops: m.n_ops,
            trig: m.n_trig,
        }
    }
}

/// Minimum [`SimplifyKey`]; ties keep the earlier candidate (the original
/// expression is always first, which makes the pipeline deterministic).
fn best_by_ops(arena: &Arena, candidates: &[ExprId]) -> ExprId {
    let mut best = candidates[0];
    let mut best_key = SimplifyKey::of(arena, best);
    for &id in &candidates[1..] {
        let key = SimplifyKey::of(arena, id);
        if key < best_key {
            best = id;
            best_key = key;
        }
    }
    best
}

/// `trigsimp` matching front end: repeated fast passes followed by Fu, keeping
/// the minimum measure with the original first on ties.
pub fn trigsimp(arena: &Arena, expr: ExprId) -> ExprId {
    let _scratch = zym_core::ScratchScope::enter(arena);
    // Direct Morrie product-to-sum. A top-level product of at least four
    // cosines over the doubling chain `x, 2x, ..., 2^(n-1)x` has the closed
    // form `sin(2^n x) / (2^n sin x)`, and Fu then applies one TR11 split.
    // That candidate is what the generic pipeline selects, but reaching it
    // costs ~10 whole-tree passes plus several `expand`/`cancel` rounds;
    // `morrie_fast_candidate` reproduces the exact two rewrites.
    if let Some(morrie) = super::fu::morrie_fast_candidate(arena, expr) {
        // Keep the input unless the candidate strictly lowers the measure
        // (the original-first tie-break `best_first` uses everywhere).
        let best = best_first(arena, &[expr, morrie]);
        return arena.promote_to_base(best);
    }
    let mut cur = expr;
    for _ in 0..12 {
        let next = fast_pass(arena, cur);
        if next == cur {
            break;
        }
        cur = next;
    }
    // Prefer the Fu result derived from the original expression on ties, so
    // a fast-pass detour can never mask an equally cheap direct rewrite.
    let fu_orig = super::fu::fu(arena, expr);
    let fu_out = super::fu::fu(arena, cur);
    let best = best_first(arena, &[expr, cur, fu_orig, fu_out]);
    arena.promote_to_base(best)
}

/// `simplify`: gated multi-pass minimum selection.
///
/// Candidates are computed in one outer [`zym_core::ScratchScope`], compared
/// with the one canonical [`SimplifyKey`] (`count_ops`, then trig atoms), and
/// only the winner is promoted to the base region at the end. If no candidate
/// is strictly smaller than the input, the original `ExprId` is returned, so
/// `simplify` can never inflate an expression.
///
/// Every expensive pass is gated by [`FeatFlags`]: no trig/hyperbolic bit
/// means no `trigsimp`/`fu`, no log bit means no `logcombine`, no power bit
/// means no `powsimp`/`powdenest`, and no radical bit means no
/// `radsimp`/`sqrtdenest`.
///
/// Branch cuts are respected: `logcombine` and `powsimp` run with
/// `force = false`, so `log(x) + log(y)` stays separate (and
/// `sqrt(x)*sqrt(y)` never merges) unless the positivity is provable.
pub fn simplify(arena: &Arena, expr: ExprId) -> ExprId {
    // A leaf is already its own normal form. Returning before entering the
    // scratch scope keeps the hottest trivial call at O(1).
    if matches!(arena.op(expr), Op::Zero | Op::Int | Op::Rat | Op::Sym) {
        return expr;
    }
    let _scratch = zym_core::ScratchScope::enter(arena);
    let feat = arena.meta(expr).feat_mask;
    let before = SimplifyKey::of(arena, expr);
    // Cheap Stage-1 cleanup and the monotonic table. The ground pass only has
    // `Fun`-headed rules and the local pass only handles exp/log/sqrt shapes,
    // so the O(1) feature mask can skip them outright.
    let pre = crate::engine::simplify_fast(arena, expr);
    let ground = if feat & FeatFlags::HAS_FUN != 0 {
        simplify_ground(arena, pre)
    } else {
        pre
    };
    let local = if feat & (FeatFlags::HAS_EXP | FeatFlags::HAS_SQRT | FeatFlags::HAS_LOG) != 0 {
        simplify_local(arena, ground)
    } else {
        ground
    };
    let mut best = best_by_ops(arena, &[expr, pre, ground, local]);

    // `cancel`/`rat_normal` only change an expression with a denominator, and
    // every such shape sets `HAS_NON_POS_INT_POW` (negative, fractional, or
    // symbolic exponent). A rational coefficient without any power
    // (`(12x + 18)/6` is `1/6 * (12x + 18)`) needs the same normalisation, which
    // is what `HAS_RAT` marks. Pure polynomials like `(a+b)^12` or
    // `x^5 + 3*x^2 + 1` skip the GCD work in one cycle.
    let transcendental = FeatFlags::HAS_ANY_TRIG
        | FeatFlags::HAS_HYPER
        | FeatFlags::HAS_EXP
        | FeatFlags::HAS_LOG
        | FeatFlags::HAS_SPECIAL
        | FeatFlags::HAS_EXT
        | FeatFlags::HAS_CUSTOM_FUN;
    let algebraic = feat & transcendental == 0;
    let rational_shape = feat & (FeatFlags::HAS_NON_POS_INT_POW | FeatFlags::HAS_RAT) != 0;
    if algebraic && rational_shape {
        let normalized = crate::algebra::rat_normal(arena, expr);
        let canceled = crate::algebra::cancel(arena, expr);
        best = best_by_ops(arena, &[best, normalized, canceled]);
    } else if feat & FeatFlags::HAS_NON_POS_INT_POW != 0 {
        // A transcendental quotient never becomes a polynomial, so the exact
        // `cancel`/`rat_normal` stages cannot run. Its numeric content can
        // still cancel term-wise, which is a single structural scan:
        // `(2*sin(x) + 4*cos(x))/(6*sin(x) + 2)` -> `(sin(x) + 2*cos(x))/(3*sin(x) + 1)`.
        let reduced = crate::algebra::cancel_numeric_content(arena, expr);
        best = best_by_ops(arena, &[best, reduced]);
    }

    // A sum of fractions with a shared algebraic denominator: collect it and
    // cancel the common factor. The unified key accepts it only when it is
    // strictly smaller, so `1/x + 1/y` keeps its flat form.
    if arena.op(expr) == Op::Add
        && feat & FeatFlags::HAS_NON_POS_INT_POW != 0
        && algebraic
        && arena.meta(expr).n_ops <= 256
    {
        let collected = crate::algebra::together(arena, expr);
        let canceled = crate::algebra::cancel(arena, collected);
        best = best_by_ops(arena, &[best, collected, canceled]);
    }

    // Same-base power folding: `2^x/2^(x+1) -> 1/2` needs `powdenest` before
    // `powsimp` so the reciprocal power is exposed as a single exponent.
    // `force = false` keeps the exponent-matching merge (for example
    // `sqrt(x)*sqrt(y)`) behind a positivity/integer guard.
    if feat & FeatFlags::HAS_POW != 0 {
        let denested = crate::simp_extra::powdenest(arena, expr, Assumptions::NONE, false);
        let combined = crate::simp_extra::powsimp(arena, denested, Assumptions::NONE, false);
        best = best_by_ops(arena, &[best, combined]);
    }

    // Logarithm combination only when a log atom is present. `force = false`
    // keeps `log(x) + log(y)` separate unless both arguments are provably
    // positive; numeric constants and assumed-positive symbols still combine.
    if feat & FeatFlags::HAS_LOG != 0 {
        let combined = crate::simp_extra::logcombine(arena, expr, Assumptions::NONE, false);
        best = best_by_ops(arena, &[best, combined]);
    }

    // Radical denesting/rationalisation only when a radical is present.
    if feat & (FeatFlags::HAS_SQRT | FeatFlags::HAS_NON_POS_INT_POW) != 0 {
        let rationalized = crate::simp_extra::radsimp(arena, expr);
        let denested = crate::simp_extra::sqrtdenest(arena, expr);
        best = best_by_ops(arena, &[best, rationalized, denested]);
    }

    // Exponential ratios that are exactly tanh/coth (or bare sinh/cosh).
    if feat & FeatFlags::HAS_EXP != 0 {
        if let Some(hyperbolic) = crate::simp_extra::exp_hyperbolic(arena, expr) {
            best = best_by_ops(arena, &[best, hyperbolic]);
        }
    }

    // Trig/hyperbolic passes only when the corresponding bits are present.
    // When `trigsimp` has already removed every trig/hyperbolic atom, Fu has
    // nothing left to match and is skipped in one cycle.
    if feat & (FeatFlags::HAS_ANY_TRIG | FeatFlags::HAS_HYPER) != 0 {
        let trig = trigsimp(arena, best);
        best = best_by_ops(arena, &[best, trig]);
        let cur_feat = arena.meta(best).feat_mask;
        if cur_feat & (FeatFlags::HAS_ANY_TRIG | FeatFlags::HAS_HYPER) != 0 {
            let fu_out = super::fu::fu(arena, best);
            best = best_by_ops(arena, &[best, fu_out]);
        }
    }

    // Cheap zero-inflation post-pass over the current winner. When no gated
    // pass changed anything there is nothing for it to settle, so skip it.
    if best != expr {
        let post = crate::engine::simplify_fast(arena, best);
        best = best_by_ops(arena, &[best, post]);
    }

    // Same comparator as every intermediate decision: the original wins
    // unless the candidate is strictly simpler.
    let out = if SimplifyKey::of(arena, best) < before {
        best
    } else {
        expr
    };
    arena.promote_to_base(out)
}

/// Applies one fast pattern bottom-up (test helper).
pub fn apply_fast_pattern(arena: &Arena, index: usize, expr: ExprId) -> Option<ExprId> {
    let db = RuleDb::new();
    let mut rw = Rewriter::new(arena, &db);
    let mut hit = false;
    let out = rw.bottom_up(expr, |ctx, id| {
        if let Some(out) = apply_fast(index, ctx, id) {
            hit = true;
            Some(out)
        } else {
            None
        }
    });
    if hit {
        Some(arena.promote_to_base(out))
    } else {
        None
    }
}

/// Exposes the pattern count as a compile-time assertion target.
const _: () = assert!(FAST_PATTERN_NAMES.len() == FAST_PATTERN_COUNT);

use zym_core::sort::ZymSort;
