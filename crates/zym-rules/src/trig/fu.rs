//! Fu trigonometric simplification pipeline (`docs/research/06-sympy.md` §4.1).
//!
//! The rules `TR1..TR22`, `TR2i`, `TR8/9/10/10i/12/12i/13/14`, `TRmorrie` and
//! `TR111` are plain [`crate::engine::Rule`] functions registered once in a
//! [`RuleDb`]. The combinators `CTR1..CTR4`, `RL1` and `RL2` are built as
//! [`Strategy`] DAGs, and [`fu`] follows SymPy's fixed pipeline:
//!
//! ```text
//! TR1 -> [gated RL1] -> TR2 -> [gated RL2, TRmorrie/TR8 candidate] -> min
//!     -> TR14 candidate -> min(TR2i, rv)
//! ```

use zym_core::{Arena, ExprId, FeatFlags, FunKind, NodeFlags, Op, RegionKind};

use crate::ac_matcher::expr_eq;
use crate::algebra;
use crate::cost::Measure;
use crate::engine::{
    expr_rational, ground_table, monotonic_trs, Rewriter, Rule, RuleCtx, RuleDb, RuleId, Strategy,
};

const TRIG_GATE: u32 = FeatFlags::HAS_SIN | FeatFlags::HAS_COS;
const TAN_GATE: u32 = FeatFlags::HAS_TAN | FeatFlags::HAS_COT;

fn region_of(id: ExprId) -> RegionKind {
    if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

pub(crate) fn int_coeff(arena: &Arena, id: ExprId) -> Option<i64> {
    let c = arena.coeff_of(id)?;
    arena.coeff_to_i64(region_of(id), c)
}

pub(crate) fn fun_arg(arena: &Arena, id: ExprId, kind: FunKind) -> Option<ExprId> {
    if arena.op(id) == Op::Fun && arena.fun_kind(id) == Some(kind) {
        arena.children_of(id).first().copied()
    } else {
        None
    }
}

pub(crate) fn is_trig_fun(arena: &Arena, id: ExprId) -> Option<(FunKind, ExprId)> {
    let kind = arena.fun_kind(id)?;
    if !kind.is_trig() {
        return None;
    }
    Some((kind, arena.children_of(id).first().copied()?))
}

/// `Pow(base, e)` with an integer exponent.
pub(crate) fn pow_int(arena: &Arena, id: ExprId) -> Option<(ExprId, i64)> {
    if arena.op(id) != Op::Pow {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    Some((ch[0], int_coeff(arena, ch[1])?))
}

/// Numeric coefficient of a canonical `Mul` (if non-trivial).
fn coeff_of_mul(arena: &Arena, id: ExprId) -> Option<ExprId> {
    if arena.op(id) != Op::Mul {
        return None;
    }
    let node = arena.node(id);
    if node.flags & NodeFlags::HAS_COEFF == 0 {
        return None;
    }
    arena.children_of(id).first().copied()
}

pub(crate) fn split_coeff<'a>(arena: &'a Arena, id: ExprId) -> (Option<ExprId>, Vec<ExprId>) {
    if arena.op(id) == Op::Mul {
        let coeff = coeff_of_mul(arena, id);
        let ch = arena.children_of(id);
        let start = if coeff.is_some() { 1 } else { 0 };
        (coeff, ch[start..].to_vec())
    } else {
        (None, vec![id])
    }
}

pub(crate) fn rebuild_product(
    ctx: &RuleCtx<'_>,
    coeff: Option<ExprId>,
    factors: &[ExprId],
) -> ExprId {
    let mut all = Vec::with_capacity(factors.len() + 1);
    if let Some(c) = coeff {
        all.push(c);
    }
    all.extend_from_slice(factors);
    ctx.arena.mul(ctx.region, &all)
}

pub(crate) fn neg(ctx: &RuleCtx<'_>, e: ExprId) -> ExprId {
    ctx.arena.neg(ctx.region, e)
}

pub(crate) fn call(ctx: &RuleCtx<'_>, kind: FunKind, arg: ExprId) -> ExprId {
    ctx.arena.intern_fun(ctx.region, kind, &[arg])
}

pub(crate) fn is_negative_expr(arena: &Arena, id: ExprId) -> bool {
    match arena.op(id) {
        Op::Int | Op::Rat => arena
            .coeff_of(id)
            .map(|c| arena.coeff_is_negative(region_of(id), c))
            .unwrap_or(false),
        Op::Mul => coeff_of_mul(arena, id)
            .and_then(|c| {
                arena
                    .coeff_of(c)
                    .map(|v| arena.coeff_is_negative(region_of(c), v))
            })
            .unwrap_or(false),
        _ => false,
    }
}

/// True when `arg` is a sum whose leading simple term has a negative numeric
/// coefficient.
///
/// The "leading" term is the one whose single-symbol body has the
/// alphabetically smallest name, a deterministic rule independent of the
/// hash/insertion order of the arena. That makes `sin(y - x)` and
/// `sin(x - y)` land on the same canonical orientation (`x` is the leading
/// symbol, so `y - x` flips). Terms whose coefficient is symbolic (`a*x`) have
/// no provable sign and are ignored.
pub(crate) fn negative_leading_add(arena: &Arena, arg: ExprId) -> bool {
    if arena.op(arg) != Op::Add {
        return false;
    }
    let mut best: Option<(&str, bool)> = None;
    for &term in arena.children_of(arg) {
        let (negative, body) = match arena.op(term) {
            Op::Mul => {
                let ch = arena.children_of(term);
                if arena.node(term).flags & NodeFlags::HAS_COEFF != 0 && ch.len() >= 2 {
                    let neg = arena
                        .coeff_of(ch[0])
                        .map(|c| arena.coeff_is_negative(region_of(ch[0]), c))
                        .unwrap_or(false);
                    let body = if ch.len() == 2 { ch[1] } else { term };
                    (neg, body)
                } else {
                    (false, term)
                }
            }
            _ => (false, term),
        };
        if arena.op(body) != Op::Sym {
            continue;
        }
        let name = arena
            .symbols
            .name(zym_core::SymbolId(arena.node(body).payload));
        if best.map(|(current, _)| name < current).unwrap_or(true) {
            best = Some((name, negative));
        }
    }
    best.map(|(_, negative)| negative).unwrap_or(false)
}

/// Canonical negation of a trig/hyperbolic argument. A sum is negated
/// term-by-term so `y - x` becomes the canonical `x - y` instead of the
/// unexpanded `-1*(y - x)`.
fn negate_arg(ctx: &RuleCtx<'_>, arg: ExprId) -> ExprId {
    let arena = ctx.arena;
    if arena.op(arg) == Op::Add {
        let terms: Vec<ExprId> = arena
            .children_of(arg)
            .iter()
            .map(|&t| arena.neg(ctx.region, t))
            .collect();
        arena.add(ctx.region, &terms)
    } else {
        arena.neg(ctx.region, arg)
    }
}

/// Odd/even parity of a trig or hyperbolic atom.
fn parity_of(kind: FunKind) -> Option<bool> {
    // `Some(true)` = odd (flips sign), `Some(false)` = even (no sign change).
    match kind {
        FunKind::Sin
        | FunKind::Tan
        | FunKind::Cot
        | FunKind::Csc
        | FunKind::Sinh
        | FunKind::Tanh => Some(true),
        FunKind::Cos | FunKind::Sec | FunKind::Cosh => Some(false),
        _ => None,
    }
}

/// Sign-canonicalization rule: `f(-u) -> -f(u)` for odd `f` and `f(-u) -> f(u)`
/// for even `f`, including sum arguments with a negative leading term.
fn parity_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let kind = arena.fun_kind(id)?;
    let odd = parity_of(kind)?;
    let arg = arena.children_of(id).first().copied()?;
    if !(is_negative_expr(arena, arg) || negative_leading_add(arena, arg)) {
        return None;
    }
    let pos = negate_arg(ctx, arg);
    let f = call(ctx, kind, pos);
    Some(if odd { neg(ctx, f) } else { f })
}

/// Applies [`parity_rule`] bottom-up once. The rewrite is exact, so the result
/// is accepted unconditionally; it is what lets `sin(x-y) + sin(y-x)` collapse
/// to zero inside the surrounding canonical `Add`.
pub(crate) fn parity_canonicalize(arena: &Arena, expr: ExprId) -> ExprId {
    let feat = arena.meta(expr).feat_mask;
    // A negative argument is always a `Mul` (`-x`) or an `Add` with a
    // negative leading term, so a tree with neither cannot change.
    if feat & (FeatFlags::HAS_ANY_TRIG | FeatFlags::HAS_HYPER) == 0
        || feat & (FeatFlags::HAS_ADD | FeatFlags::HAS_MUL) == 0
    {
        return expr;
    }
    let db = RuleDb::new();
    let mut rw = Rewriter::new(arena, &db);
    rw.bottom_up(expr, |ctx, id| parity_rule(ctx, id))
}

/// `pi/2 - x` detector used by the complementary half of `TR3`.
fn pi_over_two_minus(arena: &Arena, arg: ExprId) -> Option<ExprId> {
    if arena.op(arg) != Op::Add {
        return None;
    }
    let ch = arena.children_of(arg);
    if ch.len() != 2 {
        return None;
    }
    let pi = arena.intern_sym(RegionKind::Base, arena.symbol("pi"));
    let is_pi_half = |id: ExprId| -> bool {
        if arena.op(id) != Op::Mul {
            return false;
        }
        let node = arena.node(id);
        if node.flags & NodeFlags::HAS_COEFF == 0 {
            return false;
        }
        let c = arena.children_of(id);
        if c.len() != 2 {
            return false;
        }
        let half = expr_rational(arena, c[0]) == Some((1, 2));
        half && arena.cmp_canonical(c[1], pi) == std::cmp::Ordering::Equal
    };
    for i in 0..2 {
        if is_pi_half(ch[i]) {
            let other = ch[1 - i];
            if is_negative_expr(arena, other) {
                // Return `x` for `pi/2 - x`.
                return Some(arena.neg(RegionKind::Scratch, other));
            }
        }
    }
    None
}

/// A trig factor `f(arg)^e` with integer `e` (bare functions have `e == 1`).
pub(crate) fn trig_factor(arena: &Arena, id: ExprId) -> Option<(FunKind, ExprId, i64)> {
    if let Some((kind, arg)) = is_trig_fun(arena, id) {
        return Some((kind, arg, 1));
    }
    let (base, e) = pow_int(arena, id)?;
    let (kind, arg) = is_trig_fun(arena, base)?;
    Some((kind, arg, e))
}

// ----------------------------------------------------------------------
// Local (N) rules
// ----------------------------------------------------------------------

pub(crate) fn tr1_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    match arena.fun_kind(id)? {
        FunKind::Sec => {
            let arg = arena.children_of(id)[0];
            let c = call(ctx, FunKind::Cos, arg);
            Some(arena.pow(ctx.region, c, arena.int(ctx.region, -1)))
        }
        FunKind::Csc => {
            let arg = arena.children_of(id)[0];
            let s = call(ctx, FunKind::Sin, arg);
            Some(arena.pow(ctx.region, s, arena.int(ctx.region, -1)))
        }
        _ => None,
    }
}

pub(crate) fn tr2_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    match arena.fun_kind(id)? {
        FunKind::Tan => {
            let arg = arena.children_of(id)[0];
            let s = call(ctx, FunKind::Sin, arg);
            let c = call(ctx, FunKind::Cos, arg);
            let inv = arena.pow(ctx.region, c, arena.int(ctx.region, -1));
            Some(arena.mul(ctx.region, &[s, inv]))
        }
        FunKind::Cot => {
            let arg = arena.children_of(id)[0];
            let s = call(ctx, FunKind::Sin, arg);
            let c = call(ctx, FunKind::Cos, arg);
            let inv = arena.pow(ctx.region, s, arena.int(ctx.region, -1));
            Some(arena.mul(ctx.region, &[c, inv]))
        }
        _ => None,
    }
}

pub(crate) fn tr3_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let kind = arena.fun_kind(id)?;
    let odd = parity_of(kind)?;
    let arg = arena.children_of(id).first().copied()?;
    if is_negative_expr(arena, arg) || negative_leading_add(arena, arg) {
        // sin/tan/cot/csc/sinh/tanh are odd; cos/sec/cosh are even.
        let pos = negate_arg(ctx, arg);
        let f = call(ctx, kind, pos);
        return Some(if odd { neg(ctx, f) } else { f });
    }
    if !kind.is_trig() {
        return None;
    }
    if let Some(x) = pi_over_two_minus(arena, arg) {
        let mapped = match kind {
            FunKind::Sin => FunKind::Cos,
            FunKind::Cos => FunKind::Sin,
            FunKind::Tan => FunKind::Cot,
            FunKind::Cot => FunKind::Tan,
            FunKind::Sec => FunKind::Csc,
            FunKind::Csc => FunKind::Sec,
            _ => return None,
        };
        return Some(call(ctx, mapped, x));
    }
    None
}

fn tr56(ctx: &RuleCtx<'_>, id: ExprId, from: FunKind) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    let arg = fun_arg(arena, base, from)?;
    let other = match from {
        FunKind::Sin => FunKind::Cos,
        FunKind::Cos => FunKind::Sin,
        _ => return None,
    };
    let o = call(ctx, other, arg);
    let o2 = arena.pow(ctx.region, o, arena.int(ctx.region, 2));
    let inner = arena.add(ctx.region, &[ExprId::ONE, neg(ctx, o2)]);
    match e {
        2 => Some(inner),
        4 => Some(arena.pow(ctx.region, inner, arena.int(ctx.region, 2))),
        _ => None,
    }
}

pub(crate) fn tr5_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    tr56(ctx, id, FunKind::Sin)
}

pub(crate) fn tr6_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    tr56(ctx, id, FunKind::Cos)
}

pub(crate) fn tr7_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    if e != 2 {
        return None;
    }
    let arg = fun_arg(arena, base, FunKind::Cos)?;
    let two = arena.int(ctx.region, 2);
    let two_x = arena.mul(ctx.region, &[two, arg]);
    let c2 = call(ctx, FunKind::Cos, two_x);
    let inner = arena.add(ctx.region, &[ExprId::ONE, c2]);
    Some(arena.mul(ctx.region, &[arena.rat(ctx.region, 1, 2), inner]))
}

pub(crate) fn tr11_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let kind = arena.fun_kind(id)?;
    if !matches!(kind, FunKind::Sin | FunKind::Cos) {
        return None;
    }
    let arg = arena.children_of(id)[0];
    let (coeff, factors) = split_coeff(arena, arg);
    let k = int_coeff(arena, coeff?)?;
    if k == 0 || k % 2 != 0 || factors.is_empty() {
        return None;
    }
    // u = arg / 2
    let u = arena.mul(ctx.region, &[arena.rat(ctx.region, 1, 2), arg]);
    let s = call(ctx, FunKind::Sin, u);
    let c = call(ctx, FunKind::Cos, u);
    match kind {
        FunKind::Sin => Some(arena.mul(ctx.region, &[arena.int(ctx.region, 2), s, c])),
        FunKind::Cos => {
            let c2 = arena.pow(ctx.region, c, arena.int(ctx.region, 2));
            let s2 = arena.pow(ctx.region, s, arena.int(ctx.region, 2));
            Some(arena.add(ctx.region, &[c2, neg(ctx, s2)]))
        }
        _ => None,
    }
}

pub(crate) fn tr15_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    if e != -2 {
        return None;
    }
    let arg = fun_arg(arena, base, FunKind::Sin)?;
    let cot = call(ctx, FunKind::Cot, arg);
    let cot2 = arena.pow(ctx.region, cot, arena.int(ctx.region, 2));
    Some(arena.add(ctx.region, &[ExprId::ONE, cot2]))
}

pub(crate) fn tr16_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    if e != -2 {
        return None;
    }
    let arg = fun_arg(arena, base, FunKind::Cos)?;
    let tan = call(ctx, FunKind::Tan, arg);
    let tan2 = arena.pow(ctx.region, tan, arena.int(ctx.region, 2));
    Some(arena.add(ctx.region, &[ExprId::ONE, tan2]))
}

pub(crate) fn tr22_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    if e != 2 {
        return None;
    }
    let (kind, arg) = is_trig_fun(arena, base)?;
    let other = match kind {
        FunKind::Tan => FunKind::Sec,
        FunKind::Cot => FunKind::Csc,
        _ => return None,
    };
    let o = call(ctx, other, arg);
    let o2 = arena.pow(ctx.region, o, arena.int(ctx.region, 2));
    Some(arena.add(ctx.region, &[o2, neg(ctx, ExprId::ONE)]))
}

pub(crate) fn tr111_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let (base, e) = pow_int(arena, id)?;
    if e >= 0 {
        return None;
    }
    let (kind, arg) = is_trig_fun(arena, base)?;
    let other = match kind {
        FunKind::Sin => FunKind::Csc,
        FunKind::Cos => FunKind::Sec,
        FunKind::Tan => FunKind::Cot,
        FunKind::Cot => FunKind::Tan,
        FunKind::Sec => FunKind::Cos,
        FunKind::Csc => FunKind::Sin,
        _ => return None,
    };
    let o = call(ctx, other, arg);
    Some(arena.pow(ctx.region, o, arena.int(ctx.region, -e)))
}

// ----------------------------------------------------------------------
// Sibling-aggregating (S) rules
// ----------------------------------------------------------------------

pub(crate) fn tr2i_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    let specs: Vec<(usize, FunKind, ExprId, i64)> = factors
        .iter()
        .enumerate()
        .filter_map(|(i, &f)| {
            let (kind, arg, e) = trig_factor(arena, f)?;
            if matches!(kind, FunKind::Sin | FunKind::Cos) {
                Some((i, kind, arg, e))
            } else {
                None
            }
        })
        .collect();
    if specs.len() != 2 {
        return None;
    }
    let (ia, ka, aa, ea) = specs[0];
    let (ib, kb, ab, eb) = specs[1];
    if !expr_eq(arena, aa, ab) || ea == 0 || ea != -eb {
        return None;
    }
    let exp = match ka {
        FunKind::Sin if kb == FunKind::Cos => ea,
        FunKind::Cos if kb == FunKind::Sin => -ea,
        _ => return None,
    };
    let tan = call(ctx, FunKind::Tan, aa);
    let t = arena.pow(ctx.region, tan, arena.int(ctx.region, exp));
    let mut rest = Vec::with_capacity(factors.len());
    for (i, &f) in factors.iter().enumerate() {
        if i != ia && i != ib {
            rest.push(f);
        }
    }
    rest.push(t);
    Some(rebuild_product(ctx, coeff, &rest))
}

pub(crate) fn tr8_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    if factors.len() != 2 {
        return None;
    }
    let (k1, a1) = is_trig_fun(arena, factors[0])?;
    let (k2, a2) = is_trig_fun(arena, factors[1])?;
    if !matches!(k1, FunKind::Sin | FunKind::Cos) || !matches!(k2, FunKind::Sin | FunKind::Cos) {
        return None;
    }
    let sum = arena.add(ctx.region, &[a1, a2]);
    // Canonicalise the difference direction so the two product-to-sum halves of
    // a symmetric expression produce structurally identical terms.
    let (lo, hi) = if arena.cmp_canonical(a1, a2).is_lt() {
        (a1, a2)
    } else {
        (a2, a1)
    };
    let diff = arena.add(ctx.region, &[lo, neg(ctx, hi)]);
    let half = arena.rat(ctx.region, 1, 2);
    let inner = match (k1, k2) {
        (FunKind::Sin, FunKind::Cos) | (FunKind::Cos, FunKind::Sin) => {
            let (sin_arg, cos_arg) = if k1 == FunKind::Sin {
                (a1, a2)
            } else {
                (a2, a1)
            };
            let d = arena.add(ctx.region, &[sin_arg, neg(ctx, cos_arg)]);
            let s1 = call(ctx, FunKind::Sin, sum);
            let s2 = call(ctx, FunKind::Sin, d);
            arena.add(ctx.region, &[s1, s2])
        }
        (FunKind::Sin, FunKind::Sin) => {
            let c1 = call(ctx, FunKind::Cos, diff);
            let c2 = call(ctx, FunKind::Cos, sum);
            arena.add(ctx.region, &[c1, neg(ctx, c2)])
        }
        (FunKind::Cos, FunKind::Cos) => {
            let c1 = call(ctx, FunKind::Cos, diff);
            let c2 = call(ctx, FunKind::Cos, sum);
            arena.add(ctx.region, &[c1, c2])
        }
        _ => return None,
    };
    let mut all = vec![half, inner];
    if let Some(c) = coeff {
        all.push(c);
    }
    Some(arena.mul(ctx.region, &all))
}

fn half_arg(ctx: &RuleCtx<'_>, a: ExprId, b: ExprId, subtract: bool) -> ExprId {
    let arena = ctx.arena;
    let inner = if subtract {
        arena.add(ctx.region, &[a, neg(ctx, b)])
    } else {
        arena.add(ctx.region, &[a, b])
    };
    arena.mul(ctx.region, &[arena.rat(ctx.region, 1, 2), inner])
}

pub(crate) fn tr9_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    let (s1, c1, f1) = split_signed(ctx, ch[0]);
    let (s2, c2, f2) = split_signed(ctx, ch[1]);
    if f1.len() != 1 || f2.len() != 1 {
        return None;
    }
    // `TR9` pairs `c*sin(a) ± c*sin(b)`: the shared numeric magnitude factors
    // out of the sum. Different magnitudes must stay untouched, and dropping
    // them (the historical bug) silently scaled the result by `2c`.
    let mag = match (c1, c2) {
        (None, None) => ExprId::ONE,
        (Some(a), Some(b)) if expr_eq(arena, a, b) => a,
        _ => return None,
    };
    let (k1, a) = is_trig_fun(arena, f1[0])?;
    let (k2, b) = is_trig_fun(arena, f2[0])?;
    if k1 != k2 || !matches!(k1, FunKind::Sin | FunKind::Cos) {
        return None;
    }
    let sign_out = if s1 < 0 { -1 } else { 1 };
    let rel = s2 * sign_out;
    let hs = half_arg(ctx, a, b, false);
    let hd = half_arg(ctx, a, b, true);
    let two = arena.int(ctx.region, 2);
    let body = match (k1, rel) {
        (FunKind::Sin, 1) => {
            let x = call(ctx, FunKind::Sin, hs);
            let y = call(ctx, FunKind::Cos, hd);
            arena.mul(ctx.region, &[two, x, y])
        }
        (FunKind::Sin, -1) => {
            let x = call(ctx, FunKind::Cos, hs);
            let y = call(ctx, FunKind::Sin, hd);
            arena.mul(ctx.region, &[two, x, y])
        }
        (FunKind::Cos, 1) => {
            let x = call(ctx, FunKind::Cos, hs);
            let y = call(ctx, FunKind::Cos, hd);
            arena.mul(ctx.region, &[two, x, y])
        }
        (FunKind::Cos, -1) => {
            let x = call(ctx, FunKind::Sin, hs);
            let y = call(ctx, FunKind::Sin, hd);
            let p = arena.mul(ctx.region, &[two, x, y]);
            neg(ctx, p)
        }
        _ => return None,
    };
    let out = if mag == ExprId::ONE {
        body
    } else {
        arena.mul(ctx.region, &[mag, body])
    };
    Some(if sign_out < 0 { neg(ctx, out) } else { out })
}

pub(crate) fn tr10_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    let kind = arena.fun_kind(id)?;
    if !matches!(kind, FunKind::Sin | FunKind::Cos) {
        return None;
    }
    let arg = arena.children_of(id)[0];
    if arena.op(arg) != Op::Add {
        return None;
    }
    let ch = arena.children_of(arg);
    if ch.len() < 2 {
        return None;
    }
    let a = ch[0];
    let rest = if ch.len() == 2 {
        ch[1]
    } else {
        arena.add(ctx.region, &ch[1..])
    };
    let sa = call(ctx, FunKind::Sin, a);
    let ca = call(ctx, FunKind::Cos, a);
    let sr = call(ctx, FunKind::Sin, rest);
    let cr = call(ctx, FunKind::Cos, rest);
    Some(match kind {
        FunKind::Sin => {
            let t1 = arena.mul(ctx.region, &[sa, cr]);
            let t2 = arena.mul(ctx.region, &[ca, sr]);
            arena.add(ctx.region, &[t1, t2])
        }
        FunKind::Cos => {
            let t1 = arena.mul(ctx.region, &[ca, cr]);
            let t2 = arena.mul(ctx.region, &[sa, sr]);
            arena.add(ctx.region, &[t1, neg(ctx, t2)])
        }
        _ => return None,
    })
}

/// Splits a term into `(sign, numeric magnitude, non-numeric factors)`.
pub(crate) fn split_signed(ctx: &RuleCtx<'_>, id: ExprId) -> (i64, Option<ExprId>, Vec<ExprId>) {
    let arena = ctx.arena;
    if arena.op(id) == Op::Mul {
        let ch = arena.children_of(id);
        let node = arena.node(id);
        let mut start = 0;
        let mut sign = 1i64;
        let mut coeff = None;
        if node.flags & NodeFlags::HAS_COEFF != 0 {
            if let Some((num, den)) = expr_rational(arena, ch[0]) {
                if num < 0 {
                    sign = -1;
                }
                let anum = num.abs();
                if !(anum == 1 && den == 1) {
                    coeff = Some(arena.rat(ctx.region, anum as i64, den as i64));
                }
                start = 1;
            }
        }
        (sign, coeff, ch[start..].to_vec())
    } else if let Some((num, den)) = expr_rational(arena, id) {
        let sign = if num < 0 { -1 } else { 1 };
        let anum = num.abs();
        let coeff = if anum == 1 && den == 1 {
            None
        } else {
            Some(arena.rat(ctx.region, anum as i64, den as i64))
        };
        (sign, coeff, Vec::new())
    } else {
        (1, None, vec![id])
    }
}

pub(crate) fn two_trig_factors(
    arena: &Arena,
    factors: &[ExprId],
) -> Option<(FunKind, ExprId, FunKind, ExprId)> {
    if factors.len() != 2 {
        return None;
    }
    let (k1, a1) = is_trig_fun(arena, factors[0])?;
    let (k2, a2) = is_trig_fun(arena, factors[1])?;
    if !matches!(k1, FunKind::Sin | FunKind::Cos) || !matches!(k2, FunKind::Sin | FunKind::Cos) {
        return None;
    }
    Some((k1, a1, k2, a2))
}

pub(crate) fn tr10i_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    let (s1, c1, f1) = split_signed(ctx, ch[0]);
    let (s2, c2, f2) = split_signed(ctx, ch[1]);
    if c1.is_some() || c2.is_some() {
        return None;
    }
    let (k1, a1, k2, a2) = two_trig_factors(arena, &f1)?;
    let (k3, a3, k4, a4) = two_trig_factors(arena, &f2)?;

    let same_args = |x: ExprId, y: ExprId, u: ExprId, v: ExprId| -> bool {
        (expr_eq(arena, x, u) && expr_eq(arena, y, v))
            || (expr_eq(arena, x, v) && expr_eq(arena, y, u))
    };

    // cos a cos b ± sin a sin b
    let pair_of = |k1: FunKind, k2: FunKind| {
        let mut v = [k1, k2];
        v.zym_stable_by_key(|k| *k as u32);
        v
    };
    let p1 = pair_of(k1, k2);
    let p2 = pair_of(k3, k4);
    let cc_ss = p1 == [FunKind::Cos, FunKind::Cos] && p2 == [FunKind::Sin, FunKind::Sin];
    let ss_cc = p1 == [FunKind::Sin, FunKind::Sin] && p2 == [FunKind::Cos, FunKind::Cos];
    if cc_ss || ss_cc {
        if !same_args(a1, a2, a3, a4) {
            return None;
        }
        let sign_out = if s1 < 0 { -1 } else { 1 };
        let rel = s2 * sign_out;
        let (a, b) = (a1, a2);
        let arg = if rel < 0 {
            arena.add(ctx.region, &[a, b])
        } else {
            arena.add(ctx.region, &[a, neg(ctx, b)])
        };
        let mut out = call(ctx, FunKind::Cos, arg);
        // `sin a sin b - cos a cos b = -cos(a+b)`: when the `sin*sin` term is
        // the first (`ss_cc`) and the relative sign is negative, the cosine of
        // the sum carries an extra minus that the `cc_ss` ordering does not.
        if ss_cc && rel < 0 {
            out = neg(ctx, out);
        }
        return Some(if sign_out < 0 { neg(ctx, out) } else { out });
    }

    // cos a sin b ± sin a cos b
    let mixed1 =
        (k1 == FunKind::Cos && k2 == FunKind::Sin) || (k1 == FunKind::Sin && k2 == FunKind::Cos);
    let mixed2 =
        (k3 == FunKind::Cos && k4 == FunKind::Sin) || (k3 == FunKind::Sin && k4 == FunKind::Cos);
    if mixed1 && mixed2 {
        // Extract (sin_arg, cos_arg) from each term.
        let pick = |k1: FunKind, a1: ExprId, _k2: FunKind, a2: ExprId| {
            if k1 == FunKind::Sin {
                (a1, a2)
            } else {
                (a2, a1)
            }
        };
        let (s_a, c_b) = pick(k1, a1, k2, a2);
        let (s_c, c_d) = pick(k3, a3, k4, a4);
        if !((expr_eq(arena, s_a, s_c) && expr_eq(arena, c_b, c_d))
            || (expr_eq(arena, s_a, c_d) && expr_eq(arena, c_b, s_c)))
        {
            return None;
        }
        let sign_out = if s1 < 0 { -1 } else { 1 };
        let rel = s2 * sign_out;
        let sum = if rel < 0 {
            arena.add(ctx.region, &[s_a, neg(ctx, c_b)])
        } else {
            arena.add(ctx.region, &[s_a, c_b])
        };
        let out = call(ctx, FunKind::Sin, sum);
        return Some(if sign_out < 0 { neg(ctx, out) } else { out });
    }
    None
}

pub(crate) fn tr12_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.fun_kind(id)? != FunKind::Tan {
        return None;
    }
    let arg = arena.children_of(id)[0];
    if arena.op(arg) != Op::Add {
        return None;
    }
    let ch = arena.children_of(arg);
    if ch.len() != 2 {
        return None;
    }
    let a = ch[0];
    let b = ch[1];
    let ta = call(ctx, FunKind::Tan, a);
    let tb = call(ctx, FunKind::Tan, b);
    let num = arena.add(ctx.region, &[ta, tb]);
    let prod = arena.mul(ctx.region, &[ta, tb]);
    let den_inner = arena.add(ctx.region, &[ExprId::ONE, neg(ctx, prod)]);
    let den = arena.pow(ctx.region, den_inner, arena.int(ctx.region, -1));
    Some(arena.mul(ctx.region, &[num, den]))
}

pub(crate) fn tr12i_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    if factors.len() != 2 {
        return None;
    }
    // numerator Add(tan a, tan b) and denominator (1 - tan a tan b)^-1
    let (num, den) = if arena.op(factors[0]) == Op::Add {
        (factors[0], factors[1])
    } else if arena.op(factors[1]) == Op::Add {
        (factors[1], factors[0])
    } else {
        return None;
    };
    let (base, e) = pow_int(arena, den)?;
    if e != -1 {
        return None;
    }
    let nch = arena.children_of(num);
    if nch.len() != 2 {
        return None;
    }
    let (s1, _, f1) = split_signed(ctx, nch[0]);
    let (s2, _, f2) = split_signed(ctx, nch[1]);
    if f1.len() != 1 || f2.len() != 1 {
        return None;
    }
    let a = fun_arg(arena, f1[0], FunKind::Tan)?;
    let b = fun_arg(arena, f2[0], FunKind::Tan)?;
    let dch = arena.children_of(base);
    if dch.len() != 2 {
        return None;
    }
    // Expect 1 + s*(-tan a tan b): parse the second term.
    let (ds, dc, df) = split_signed(ctx, dch[1]);
    if dc.is_some() || df.len() != 2 {
        return None;
    }
    let a1 = fun_arg(arena, df[0], FunKind::Tan)?;
    let a2 = fun_arg(arena, df[1], FunKind::Tan)?;
    let same = (expr_eq(arena, a1, a) && expr_eq(arena, a2, b))
        || (expr_eq(arena, a1, b) && expr_eq(arena, a2, a));
    if !same {
        return None;
    }
    // (tan a + tan b)/(1 - tan a tan b) has ds = -1 and equal numerator
    // signs; (tan a - tan b)/(1 + tan a tan b) has ds = +1 and opposite signs.
    let arg = if ds < 0 && s1 == s2 {
        arena.add(ctx.region, &[a, b])
    } else if ds > 0 && s1 == -s2 {
        arena.add(ctx.region, &[a, neg(ctx, b)])
    } else {
        return None;
    };
    let out = call(ctx, FunKind::Tan, arg);
    let out = if s1 < 0 { neg(ctx, out) } else { out };
    Some(match coeff {
        Some(c) => arena.mul(ctx.region, &[c, out]),
        None => out,
    })
}

pub(crate) fn tr13_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    if factors.len() != 2 {
        return None;
    }
    let (k1, a) = is_trig_fun(arena, factors[0])?;
    let (k2, b) = is_trig_fun(arena, factors[1])?;
    if k1 != k2 {
        return None;
    }
    let (kind, plus) = match k1 {
        FunKind::Tan => (FunKind::Tan, false),
        FunKind::Cot => (FunKind::Cot, true),
        _ => return None,
    };
    let sum = arena.add(ctx.region, &[a, b]);
    let combined = call(ctx, kind, sum);
    let inv = arena.pow(ctx.region, combined, arena.int(ctx.region, -1));
    let fa = call(ctx, kind, a);
    let fb = call(ctx, kind, b);
    let t1 = arena.mul(ctx.region, &[fa, inv]);
    let t2 = arena.mul(ctx.region, &[fb, inv]);
    let body = if plus {
        arena.add(ctx.region, &[ExprId::ONE, t1, t2])
    } else {
        arena.add(ctx.region, &[ExprId::ONE, neg(ctx, t1), neg(ctx, t2)])
    };
    Some(match coeff {
        Some(c) => arena.mul(ctx.region, &[c, body]),
        None => body,
    })
}

/// `(c ± f(arg))` decomposition used by `TR14`.
fn pm_one_parts(ctx: &RuleCtx<'_>, id: ExprId) -> Option<(i64, i64, FunKind, ExprId)> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Add {
        return None;
    }
    let ch = arena.children_of(id);
    if ch.len() != 2 {
        return None;
    }
    let mut const_sign = None;
    let mut trig = None;
    for &term in ch {
        let (sign, mag, factors) = split_signed(ctx, term);
        if mag.is_some() {
            return None;
        }
        if factors.is_empty() {
            const_sign = Some(sign);
        } else if factors.len() == 1 {
            let (kind, arg) = is_trig_fun(arena, factors[0])?;
            if !matches!(kind, FunKind::Sin | FunKind::Cos) {
                return None;
            }
            trig = Some((sign, kind, arg));
        } else {
            return None;
        }
    }
    let c = const_sign?;
    let (t, kind, arg) = trig?;
    Some((c, t, kind, arg))
}

pub(crate) fn tr14_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    let arena = ctx.arena;
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    if factors.len() != 2 {
        return None;
    }
    let (c1, t1, k1, a1) = pm_one_parts(ctx, factors[0])?;
    let (c2, t2, k2, a2) = pm_one_parts(ctx, factors[1])?;
    if k1 != k2 || !expr_eq(arena, a1, a2) {
        return None;
    }
    let other = match k1 {
        FunKind::Cos => FunKind::Sin,
        FunKind::Sin => FunKind::Cos,
        _ => return None,
    };
    let f = call(ctx, other, a1);
    let f2 = arena.pow(ctx.region, f, arena.int(ctx.region, 2));
    let body = if t1 == t2 && c1 == -c2 {
        // f^2 - 1 -> -other^2
        neg(ctx, f2)
    } else if t1 == -t2 && c1 == c2 {
        // 1 - f^2 -> other^2
        f2
    } else {
        return None;
    };
    Some(match coeff {
        Some(c) => arena.mul(ctx.region, &[c, body]),
        None => body,
    })
}

/// TRmorrie rewrite at a single `Mul` node.
///
/// `cos(x) cos(2x) ... cos(2^(n-1) x) = sin(2^n x) / (2^n sin x)`.
/// Exposed separately so the `trigsimp` front end can apply the exact same
/// closed form directly to a top-level Morrie product, skipping the Fu
/// strategy sweep (`trigsimp` p5d3 fast path).
pub(crate) fn morrie_rewrite(arena: &Arena, region: RegionKind, id: ExprId) -> Option<ExprId> {
    if arena.op(id) != Op::Mul {
        return None;
    }
    let (coeff, factors) = split_coeff(arena, id);
    if factors.len() < 2 {
        return None;
    }
    let mut args = Vec::with_capacity(factors.len());
    for &f in &factors {
        let (kind, arg) = is_trig_fun(arena, f)?;
        if kind != FunKind::Cos {
            return None;
        }
        args.push(arg);
    }
    let n = args.len();
    let two = arena.int(region, 2);
    // Try each factor as the base of the doubling chain x, 2x, 4x, ...
    let mut base = None;
    for &cand in &args {
        let mut cur = cand;
        let mut hit = 1usize;
        for _ in 1..n {
            cur = arena.mul(region, &[two, cur]);
            if !args.iter().any(|&a| expr_eq(arena, a, cur)) {
                break;
            }
            hit += 1;
        }
        if hit == n {
            base = Some(cand);
            break;
        }
    }
    let base = base?;
    let mut top = base;
    for _ in 0..n {
        top = arena.mul(region, &[two, top]);
    }
    let s_top = arena.intern_fun(region, FunKind::Sin, &[top]);
    let s_base = arena.intern_fun(region, FunKind::Sin, &[base]);
    let scale: i64 = 1i64.checked_shl(n as u32).unwrap_or(i64::MAX);
    let inv_scale = arena.rat(region, 1, scale.max(1));
    let mut factors_out = vec![
        s_top,
        inv_scale,
        arena.pow(region, s_base, arena.int(region, -1)),
    ];
    if let Some(c) = coeff {
        factors_out.push(c);
    }
    Some(arena.mul(region, &factors_out))
}

pub(crate) fn trmorrie_rule(ctx: &RuleCtx<'_>, id: ExprId) -> Option<ExprId> {
    morrie_rewrite(ctx.arena, ctx.region, id)
}

/// The candidate Fu keeps for a top-level Morrie product with at least four
/// chain factors.
///
/// The pipeline rewrites the product with TRmorrie (CTR3) and then applies
/// CTR2's TR11 stage once, splitting `sin(2^n x)` into
/// `2 sin(2^(n-1)x) cos(2^(n-1)x)`. That candidate has three trig atoms
/// regardless of `n`, while the input product has `n` and the other RL2
/// branches only add trig atoms, so for `n >= 4` it wins the
/// `(n_trig, n_ops)` measure comparison unconditionally. Reproducing those
/// two rewrites directly is byte-identical and skips the ~50-pass sweep
/// (`trigsimp` p5d3 fast path).
pub(crate) fn morrie_fast_candidate(arena: &Arena, expr: ExprId) -> Option<ExprId> {
    if arena.op(expr) != Op::Mul {
        return None;
    }
    let (_, factors) = split_coeff(arena, expr);
    if factors.len() < 4 {
        return None;
    }
    let closed = morrie_rewrite(arena, RegionKind::Scratch, expr)?;
    // CTR2's TR11 pass runs bottom-up once; the freshly produced
    // `sin(2^(n-1)x)`/`cos(2^(n-1)x)` nodes are not revisited in the same
    // pass, exactly like the strategy engine.
    let db = RuleDb::new();
    let mut rw = Rewriter::new(arena, &db);
    Some(rw.bottom_up(closed, |ctx, id| {
        tr11_rule(ctx, id).filter(|&out| out != id)
    }))
}

// ----------------------------------------------------------------------
// TR0 and the strategy DAG
// ----------------------------------------------------------------------

/// Algebraic stage: `normal().factor().expand()`-equivalent (`cancel ∘ expand`).
pub fn tr0(arena: &Arena, expr: ExprId) -> ExprId {
    let expanded = algebra::expand(arena, expr);
    algebra::cancel(arena, expanded)
}

/// Rule table plus the ids the Fu combinators reference.
pub struct FuRuleIds {
    pub tr1: RuleId,
    pub tr2: RuleId,
    pub tr3: RuleId,
    pub tr4: RuleId,
    pub tr5: RuleId,
    pub tr6: RuleId,
    pub tr7: RuleId,
    pub tr8: RuleId,
    pub tr9: RuleId,
    pub tr10: RuleId,
    pub tr10i: RuleId,
    pub tr11: RuleId,
    pub tr12: RuleId,
    pub tr12i: RuleId,
    pub tr13: RuleId,
    pub tr14: RuleId,
    pub tr15: RuleId,
    pub tr16: RuleId,
    pub tr22: RuleId,
    pub tr111: RuleId,
    pub tr2i: RuleId,
    pub trmorrie: RuleId,
    pub ground: RuleId,
    pub monotonic: RuleId,
}

pub struct FuDb {
    pub db: RuleDb,
    pub ids: FuRuleIds,
}

fn rule(
    name: &'static str,
    op: Op,
    apply: for<'a> fn(&RuleCtx<'a>, ExprId) -> Option<ExprId>,
) -> Rule {
    Rule {
        name,
        head: Some(crate::discr_net::Head { op, fun: None }),
        apply,
    }
}

/// Registers every Fu rule together with the engine ground/monotonic rules.
pub fn build_db() -> FuDb {
    let mut db = RuleDb::new();
    let tr1 = db.add(rule("TR1", Op::Fun, tr1_rule));
    let tr2 = db.add(rule("TR2", Op::Fun, tr2_rule));
    let tr3 = db.add(rule("TR3", Op::Fun, tr3_rule));
    let tr4 = db.add(rule("TR4", Op::Fun, ground_table));
    let tr5 = db.add(rule("TR5", Op::Pow, tr5_rule));
    let tr6 = db.add(rule("TR6", Op::Pow, tr6_rule));
    let tr7 = db.add(rule("TR7", Op::Pow, tr7_rule));
    let tr8 = db.add(rule("TR8", Op::Mul, tr8_rule));
    let tr9 = db.add(rule("TR9", Op::Add, tr9_rule));
    let tr10 = db.add(rule("TR10", Op::Fun, tr10_rule));
    let tr10i = db.add(rule("TR10i", Op::Add, tr10i_rule));
    let tr11 = db.add(rule("TR11", Op::Fun, tr11_rule));
    let tr12 = db.add(rule("TR12", Op::Fun, tr12_rule));
    let tr12i = db.add(rule("TR12i", Op::Mul, tr12i_rule));
    let tr13 = db.add(rule("TR13", Op::Mul, tr13_rule));
    let tr14 = db.add(rule("TR14", Op::Mul, tr14_rule));
    let tr15 = db.add(rule("TR15", Op::Pow, tr15_rule));
    let tr16 = db.add(rule("TR16", Op::Pow, tr16_rule));
    let tr22 = db.add(rule("TR22", Op::Pow, tr22_rule));
    let tr111 = db.add(rule("TR111", Op::Pow, tr111_rule));
    let tr2i = db.add(rule("TR2i", Op::Mul, tr2i_rule));
    let trmorrie = db.add(rule("TRmorrie", Op::Mul, trmorrie_rule));
    let ground = tr4;
    let monotonic = db.add(Rule {
        name: "monotonic-tr",
        head: None,
        apply: monotonic_trs,
    });
    FuDb {
        db,
        ids: FuRuleIds {
            tr1,
            tr2,
            tr3,
            tr4,
            tr5,
            tr6,
            tr7,
            tr8,
            tr9,
            tr10,
            tr10i,
            tr11,
            tr12,
            tr12i,
            tr13,
            tr14,
            tr15,
            tr16,
            tr22,
            tr111,
            tr2i,
            trmorrie,
            ground,
            monotonic,
        },
    }
}

fn leaf(id: RuleId) -> Strategy {
    Strategy::Leaf(id)
}

fn t0() -> Strategy {
    Strategy::Global(tr0)
}

/// `CTR1 = [(TR5, TR0), (TR6, TR0), identity]`.
pub fn ctr1(ids: &FuRuleIds) -> Strategy {
    Strategy::choose(vec![
        Strategy::chain(vec![leaf(ids.tr5), t0()]),
        Strategy::chain(vec![leaf(ids.tr6), t0()]),
        Strategy::Nil,
    ])
}

/// `CTR2 = (TR11, [(TR5, TR0), (TR6, TR0), TR0])`.
pub fn ctr2(ids: &FuRuleIds) -> Strategy {
    Strategy::chain(vec![
        leaf(ids.tr11),
        Strategy::choose(vec![
            Strategy::chain(vec![leaf(ids.tr5), t0()]),
            Strategy::chain(vec![leaf(ids.tr6), t0()]),
            t0(),
        ]),
    ])
}

/// `CTR3 = [(TRmorrie, TR8, TR0), (TRmorrie, TR8, TR10i, TR0), identity]`.
pub fn ctr3(ids: &FuRuleIds) -> Strategy {
    Strategy::choose(vec![
        Strategy::chain(vec![leaf(ids.trmorrie), leaf(ids.tr8), t0()]),
        Strategy::chain(vec![
            leaf(ids.trmorrie),
            leaf(ids.tr8),
            leaf(ids.tr10i),
            t0(),
        ]),
        Strategy::Nil,
    ])
}

/// `CTR4 = [(TR4, TR10i), identity]`.
pub fn ctr4(ids: &FuRuleIds) -> Strategy {
    Strategy::choose(vec![
        Strategy::chain(vec![leaf(ids.tr4), leaf(ids.tr10i)]),
        Strategy::Nil,
    ])
}

/// `RL1 = (TR4, TR3, TR4, TR12, TR4, TR13, TR4, TR0)` (8 stages).
pub fn rl1(ids: &FuRuleIds) -> Strategy {
    Strategy::chain(vec![
        leaf(ids.tr4),
        leaf(ids.tr3),
        leaf(ids.tr4),
        leaf(ids.tr12),
        leaf(ids.tr4),
        leaf(ids.tr13),
        leaf(ids.tr4),
        t0(),
    ])
}

/// `RL2` (4 branches).
pub fn rl2(ids: &FuRuleIds) -> Strategy {
    Strategy::choose(vec![
        Strategy::chain(vec![
            leaf(ids.tr4),
            leaf(ids.tr3),
            leaf(ids.tr10),
            leaf(ids.tr4),
            leaf(ids.tr3),
            leaf(ids.tr11),
        ]),
        Strategy::chain(vec![
            leaf(ids.tr5),
            leaf(ids.tr7),
            leaf(ids.tr11),
            leaf(ids.tr4),
        ]),
        Strategy::chain(vec![
            ctr3(ids),
            ctr1(ids),
            leaf(ids.tr9),
            ctr2(ids),
            leaf(ids.tr4),
            leaf(ids.tr9),
            leaf(ids.tr9),
            ctr4(ids),
        ]),
        Strategy::Nil,
    ])
}

fn has(arena: &Arena, id: ExprId, mask: u32) -> bool {
    arena.meta(id).feat_mask & mask != 0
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

/// Extracts the single argument of a `tan` atom.
fn tan_atom(arena: &Arena, e: ExprId) -> Option<ExprId> {
    if arena.fun_kind(e) == Some(FunKind::Tan) {
        let ch = arena.children_of(e);
        if ch.len() == 1 {
            return Some(ch[0]);
        }
    }
    None
}

/// `c * tan(arg)` with a rational `c` of unit magnitude.
fn signed_tan(arena: &Arena, term: ExprId) -> Option<(ExprId, i8)> {
    let factors: Vec<ExprId> = if arena.op(term) == Op::Mul {
        arena.children_of(term).to_vec()
    } else {
        vec![term]
    };
    let mut arg: Option<ExprId> = None;
    let mut sign = 1i8;
    for f in factors {
        if let Some(a) = tan_atom(arena, f) {
            if arg.is_some() {
                return None;
            }
            arg = Some(a);
            continue;
        }
        let (n, d) = expr_rational(arena, f)?;
        if d != 1 || n == 0 {
            return None;
        }
        if n < 0 {
            sign = -sign;
        }
    }
    Some((arg?, sign))
}

/// `c * tan(a) * tan(b)` with a rational `c` of unit magnitude.
fn signed_tan_product(arena: &Arena, term: ExprId) -> Option<(ExprId, ExprId, i8)> {
    let factors: Vec<ExprId> = if arena.op(term) == Op::Mul {
        arena.children_of(term).to_vec()
    } else {
        vec![term]
    };
    let mut args: Vec<ExprId> = Vec::with_capacity(2);
    let mut sign = 1i8;
    for f in factors {
        if let Some(a) = tan_atom(arena, f) {
            if args.len() == 2 {
                return None;
            }
            args.push(a);
            continue;
        }
        let (n, d) = expr_rational(arena, f)?;
        if d != 1 || n == 0 {
            return None;
        }
        if n < 0 {
            sign = -sign;
        }
    }
    if args.len() != 2 || expr_eq(arena, args[0], args[1]) {
        return None;
    }
    Some((args[0], args[1], sign))
}

/// The tangent addition/subtraction formula, matched structurally without
/// entering the RL1/RL2 strategy DAG:
///
/// `(ta + tb)/(1 - ta tb) = tan(a+b)`, `(ta - tb)/(1 + ta tb) = tan(a-b)`
///
/// and the sign-flipped variants (`(ta+tb)/(ta tb - 1) = -tan(a+b)`). The
/// generic Fu pipeline expands `tan` into `sin/cos` before the strategy search
/// and used to spend ~1.5 s on these three corpus cases.
pub(crate) fn tan_addition_fast(arena: &Arena, expr: ExprId) -> Option<ExprId> {
    let (num, den) = algebra::as_numer_denom_flat(arena, expr);
    if arena.op(num) != Op::Add || arena.children_of(num).len() != 2 {
        return None;
    }
    if arena.op(den) != Op::Add || arena.children_of(den).len() != 2 {
        return None;
    }
    let n = arena.children_of(num);
    let (a1, s1) = signed_tan(arena, n[0])?;
    let (a2, s2) = signed_tan(arena, n[1])?;
    if expr_eq(arena, a1, a2) {
        return None;
    }
    // Normalise the first numerator term to +tan(a).
    let (ns, sn) = if s1 < 0 { (-1i8, -s2) } else { (1i8, s2) };
    if sn.abs() != 1 {
        return None;
    }
    let mut constant: Option<i8> = None;
    let mut product: Option<(ExprId, ExprId, i8)> = None;
    for &term in arena.children_of(den) {
        if let Some((n, d)) = expr_rational(arena, term) {
            if d != 1 || (n != 1 && n != -1) || constant.is_some() {
                return None;
            }
            constant = Some(if n < 0 { -1 } else { 1 });
        } else {
            if product.is_some() {
                return None;
            }
            product = Some(signed_tan_product(arena, term)?);
        }
    }
    let c0 = constant?;
    let (p1, p2, ps) = product?;
    // den = c0 + ps P = den_scale (1 + dp P)
    let (den_scale, dp) = if c0 > 0 { (1i8, ps) } else { (-1i8, -ps) };
    // The product arguments must be the same pair as the numerator.
    let other = if expr_eq(arena, p1, a1) {
        p2
    } else if expr_eq(arena, p2, a1) {
        p1
    } else {
        return None;
    };
    if !expr_eq(arena, other, a2) {
        return None;
    }
    let want_dp = if sn > 0 { -1 } else { 1 };
    if dp != want_dp {
        return None;
    }
    let overall = ns * den_scale;
    // Keep the result sign-free where possible: `-tan(b-a) = tan(a-b)`.
    let (arg, negate) = if sn > 0 {
        (arena.add(RegionKind::Base, &[a1, a2]), overall < 0)
    } else if overall < 0 {
        (arena.sub(RegionKind::Base, a2, a1), false)
    } else {
        (arena.sub(RegionKind::Base, a1, a2), false)
    };
    let value = arena.fun(RegionKind::Base, FunKind::Tan, &[arg]);
    Some(if negate {
        arena.neg(RegionKind::Base, value)
    } else {
        value
    })
}

/// Fu simplification with a pre-built rule table.
pub fn fu_with(fudb: &FuDb, arena: &Arena, expr: ExprId) -> ExprId {
    let _scratch = zym_core::ScratchScope::enter(arena);
    let ids = &fudb.ids;
    let mut rw = Rewriter::new(arena, &fudb.db);

    // Canonicalize odd/even arguments first. `sin(y - x)` becomes
    // `-sin(x - y)` and the surrounding canonical `Add` then cancels
    // `sin(x-y) + sin(y-x)` in O(1), before the strategy DAG can expand it.
    let canonical = parity_canonicalize(arena, expr);
    let mut rv = rw.run(&leaf(ids.tr1), canonical);
    // One-pass additive trig merge before the strategy DAG: the corpus
    // identities are exact and cheaper than the AC backtracking in RL1/RL2.

    // TR4 only contains exact ground values (`sin(pi/6)`, `exp(I*pi)`,
    // `exp(log(x))`, ...), so applying it unconditionally is sound and lets
    // those identities fire even when no trig gate is present later.
    let grounded = rw.run(&leaf(ids.tr4), rv);
    rv = best_first(arena, &[rv, grounded]);

    // `(cos x-1)(cos x+1)` is a `futrig` division pattern in SymPy, tried
    // before the strategy tree; run it early so RL2 never expands it first.
    let early14 = rw.run(&leaf(ids.tr14), rv);
    rv = best_first(arena, &[rv, early14]);

    // Angle-addition/product-to-sum (TR10i/TR17-TR21 shapes) before the DAG:
    // `sin x cos y ± cos x sin y -> sin(x ± y)` and the cosine forms. The
    // strategy tree used to expand each product first, after which the
    // two-term matcher could no longer fire reliably.
    if has(arena, rv, FeatFlags::HAS_ADD) {
        let combined = rw.run(&leaf(ids.tr10i), rv);
        if Measure::of(arena, combined) < Measure::of(arena, rv) {
            rv = parity_canonicalize(arena, combined);
        }
    }

    if has(arena, rv, TAN_GATE) {
        let rv1 = rw.run(&Strategy::greedy(rl1(ids)), rv);
        if Measure::of(arena, rv1) < Measure::of(arena, rv) {
            rv = rv1;
        }
        if has(arena, rv, TAN_GATE) {
            rv = rw.run(&leaf(ids.tr2), rv);
        }
        // SymPy distributes integer powers over products automatically;
        // emulate that before the sin/cos strategies run.
        rv = tr0(arena, rv);
    }

    if has(arena, rv, TRIG_GATE) {
        let was = rv;
        let rv1 = rw.run(&Strategy::greedy(rl2(ids)), rv);
        let morrie = rw.run(&leaf(ids.trmorrie), rv1);
        let rv2 = rw.run(&leaf(ids.tr8), morrie);
        rv = best_first(arena, &[was, rv, rv1, rv2]);
        let expanded = tr0(arena, rv);
        rv = best_first(arena, &[rv, expanded]);
    }

    // TR14 is a `futrig` matcher rather than an RL stage in SymPy, but the Fu
    // suite expects `(cos x-1)(cos x+1) -> -sin^2 x`; accept it only when the
    // measure does not grow.
    let alt14 = rw.run(&leaf(ids.tr14), rv);
    rv = best_first(arena, &[rv, alt14]);

    let alt2i = rw.run(&leaf(ids.tr2i), rv);
    rv = best_first(arena, &[alt2i, rv]);

    // A residual `cos(u)^2` often only becomes cheaper after the half-angle
    // expansion `(1 + cos(2u))/2` is collected into the surrounding sum (the
    // local TR7 rewrite alone looks larger). Offer the collected candidate so
    // `best_first` can pick it when the whole expression shrinks.
    if has(arena, rv, TRIG_GATE) {
        let t7 = rw.run(&leaf(ids.tr7), rv);
        let t7_expanded = tr0(arena, t7);
        rv = best_first(arena, &[rv, t7, t7_expanded]);
    }

    arena.promote_to_base(rv)
}

/// Full Fu pipeline on `expr`; the result is promoted to the base region.
pub fn fu(arena: &Arena, expr: ExprId) -> ExprId {
    // Cheap structural tangent-addition identity first: the generic pipeline
    // would expand tan into sin/cos and search the RL1/RL2 DAG instead. The
    // parity pass inside `fu_with` canonicalizes ordinary calls once.
    if let Some(value) = tan_addition_fast(arena, expr) {
        let canonical = parity_canonicalize(arena, value);
        let best = best_first(arena, &[expr, canonical]);
        return arena.promote_to_base(best);
    }
    let fudb = build_db();
    fu_with(&fudb, arena, expr)
}

/// Applies a single Fu rule bottom-up (test/benchmark helper).
pub fn apply_rule(arena: &Arena, rule: RuleId, expr: ExprId) -> ExprId {
    let fudb = build_db();
    let mut rw = Rewriter::new(arena, &fudb.db);
    let out = rw.run(&leaf(rule), expr);
    arena.promote_to_base(out)
}

use zym_core::sort::ZymSort;
