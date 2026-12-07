//! Directional and two-sided limits: direct extended-real evaluation and
//! exact-constant folding, O(|DAG|) continuous-function composition, the
//! bounded-oscillation squeeze, exact series leading terms (including
//! logarithmic terms), Gruntz mrv rewriting at infinity, and a bounded
//! L'Hôpital fallback.
//!
//! Every undetermined case returns `None` internally, which the public
//! [`limit`] turns into an inert `ExtKind::Limit` node. A sign is never
//! guessed: when `arena.ask` cannot decide it, the limit stays inert.

use zym_core::{Arena, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, SymbolId};
use zym_poly::mpoly::MPoly;
use zym_rules::fxhash::FxHashMap;

use crate::series;
use crate::util;
use crate::Direction;

const MAX_DEPTH: usize = 10;
const MAX_LHOPITAL: usize = 6;
/// Total recursive `limit_finite` calls allowed for one top-level entry.
///
/// `MAX_DEPTH` alone still permits exponential branching: every L'Hôpital
/// step evaluates numerator and denominator limits and then recurses, and
/// growth comparisons recurse too. The counter makes adversarial inputs bail
/// out to the inert `Limit` node in bounded time.
const MAX_WORK: u32 = 1024;

thread_local! {
    static WORK_BUDGET: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Saves and restores the thread-local work budget, so nested public entries
/// (for example a definite integral evaluating both endpoint limits) each get
/// a fresh allowance.
struct WorkBudget {
    prev: u32,
}

impl WorkBudget {
    fn enter() -> Self {
        Self {
            prev: WORK_BUDGET.with(|b| b.replace(MAX_WORK)),
        }
    }
}

impl Drop for WorkBudget {
    fn drop(&mut self) {
        WORK_BUDGET.with(|b| b.set(self.prev));
    }
}

/// Consumes one unit of the current entry's work budget.
#[inline]
fn spend_work() -> bool {
    WORK_BUDGET.with(|b| {
        let left = b.get();
        if left == 0 {
            false
        } else {
            b.set(left - 1);
            true
        }
    })
}

/// Extended-real value used by the direct evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Val {
    Fin(ExprId),
    PosInf,
    NegInf,
    Indet,
}

impl Val {
    fn into_expr(self, arena: &Arena) -> Option<ExprId> {
        match self {
            Val::Fin(e) => Some(e),
            Val::PosInf => Some(arena.const_in_region(RegionKind::Base, ConstId::Infinity)),
            Val::NegInf => Some(arena.const_in_region(RegionKind::Base, ConstId::NegInfinity)),
            Val::Indet => None,
        }
    }
}

fn inf(arena: &Arena, sign: i8) -> ExprId {
    if sign >= 0 {
        arena.const_in_region(RegionKind::Base, ConstId::Infinity)
    } else {
        arena.const_in_region(RegionKind::Base, ConstId::NegInfinity)
    }
}

// ----------------------------------------------------------------------
// Public entry point
// ----------------------------------------------------------------------

/// Directional limit of `expr` as `var -> point`.
///
/// Returns the exact value (possibly `+oo` / `-oo`) or the canonical inert
/// `ExtKind::Limit` node when no value can be established.
pub fn limit(arena: &Arena, expr: ExprId, var: SymbolId, point: ExprId, dir: Direction) -> ExprId {
    let _stage = zym_core::stage::timer("calc_limit");
    let _budget = WorkBudget::enter();
    // Large rational functions: resolve the leading term in the caller's
    // arena before paying for the private-arena copy. Small expressions keep
    // the direct path, where the copy is cheaper than an extra DAG scan.
    if arena.count_ops(expr) > 1024 {
        let point_is_zero = arena.op(point) == Op::Zero;
        let at_infinity = util::infinity_sign(arena, point).is_some();
        if (point_is_zero || at_infinity) && !(point_is_zero && dir == Direction::Both) {
            let side = if dir == Direction::Left { -1i8 } else { 1i8 };
            if let Some(value) = rational_leading_limit(arena, expr, var, point, side) {
                return value;
            }
        }
    }
    let local = zym_core::private_arena();
    let (Some(local_expr), Some(local_point)) = (
        local.copy_expr_from(arena, expr, RegionKind::Base),
        local.copy_expr_from(arena, point, RegionKind::Base),
    ) else {
        return crate::inert::inert_limit(arena, RegionKind::Base, expr, var, point, dir);
    };
    let local_var = local.symbols.intern(arena.symbols.name(var));
    match limit_local(&local, local_expr, local_var, local_point, dir, 0) {
        Some(v) => arena
            .copy_expr_from(&local, util::fold_exact_values(&local, v), RegionKind::Base)
            .unwrap_or_else(|| {
                crate::inert::inert_limit(arena, RegionKind::Base, expr, var, point, dir)
            }),
        None => crate::inert::inert_limit(arena, RegionKind::Base, expr, var, point, dir),
    }
}

fn limit_local(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Option<ExprId> {
    if depth > MAX_DEPTH {
        return None;
    }
    if !spend_work() {
        return None;
    }
    if util::free_of(arena, expr, var) {
        return Some(expr);
    }
    if util::is_nan(arena, point) || !util::free_of(arena, point, var) {
        return None;
    }
    // Additive splitting: when every summand has a finite limit, the limit of
    // the sum is their sum. A divergent child aborts the split so genuine
    // infinity cancellation still reaches the series/mrv engines.
    if arena.op(expr) == Op::Add {
        let children = arena.children_of(expr);
        let mut vals: Vec<ExprId> = Vec::with_capacity(children.len());
        let mut all = true;
        for &c in children {
            match limit_local(arena, c, var, point, dir, depth + 1) {
                Some(v) if util::infinity_sign(arena, v).is_none() && !util::is_nan(arena, v) => {
                    vals.push(v)
                }
                _ => {
                    all = false;
                    break;
                }
            }
        }
        if all {
            return Some(zym_rules::simplify_fast(
                arena,
                arena.add(RegionKind::Base, &vals),
            ));
        }
    }
    // Multiplicative splitting: when every factor has a finite limit the
    // product limit is the product. An infinite or undecided factor aborts so
    // indeterminate products still reach the series engines.
    if arena.op(expr) == Op::Mul {
        let factors = arena.children_of(expr);
        let mut vals: Vec<ExprId> = Vec::with_capacity(factors.len());
        let mut all = true;
        for &f in factors {
            match limit_local(arena, f, var, point, dir, depth + 1) {
                Some(v) if util::infinity_sign(arena, v).is_none() && !util::is_nan(arena, v) => {
                    vals.push(v)
                }
                _ => {
                    all = false;
                    break;
                }
            }
        }
        if all {
            return Some(zym_rules::simplify_fast(
                arena,
                arena.mul(RegionKind::Base, &vals),
            ));
        }
    }
    // Continuity fast path: a limit of `exp(f)` is `exp(limit(f))`, with the
    // two extended-real boundaries. The elementary unary functions are
    // continuous on their real domains, so `asin(sin(x)/x) -> asin(1)` is
    // resolved without expanding a composite series.
    if arena.op(expr) == Op::Fun {
        let args = arena.children_of(expr);
        if args.len() == 1 {
            if let Some(kind) = arena.fun_kind(expr) {
                let arg = args[0];
                if let Some(inner) = limit_local(arena, arg, var, point, dir, depth + 1) {
                    let inner = util::fold_exact_values(arena, inner);
                    match kind {
                        FunKind::Exp => {
                            return match util::infinity_sign(arena, inner) {
                                Some(s) if s > 0 => Some(inf(arena, 1)),
                                Some(_) => Some(ExprId::ZERO),
                                None => Some(arena.fun(RegionKind::Base, FunKind::Exp, &[inner])),
                            };
                        }
                        FunKind::Log => {
                            if util::infinity_sign(arena, inner) == Some(1) {
                                return Some(inf(arena, 1));
                            }
                            if util::is_numeric_zero(arena, inner) {
                                if dir == Direction::Right {
                                    return Some(inf(arena, -1));
                                }
                            } else if sign_of(arena, inner) == Some(1) {
                                return Some(arena.fun(RegionKind::Base, FunKind::Log, &[inner]));
                            }
                        }
                        FunKind::Sin
                        | FunKind::Cos
                        | FunKind::Atan
                        | FunKind::Sinh
                        | FunKind::Cosh
                        | FunKind::Tanh
                        | FunKind::Asin
                        | FunKind::Sqrt => {
                            let finite = util::infinity_sign(arena, inner).is_none()
                                && !util::is_nan(arena, inner);
                            let in_domain = match kind {
                                FunKind::Sqrt => {
                                    util::is_numeric_zero(arena, inner)
                                        || arena
                                            .ask(inner, zym_core::Predicate::NonNegative)
                                            .is_true()
                                }
                                FunKind::Asin => util::rational(arena, inner)
                                    .is_some_and(|(n, d)| d > 0 && -d <= n && n <= d),
                                _ => true,
                            };
                            if finite && in_domain {
                                return Some(arena.fun(RegionKind::Base, kind, &[inner]));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    if let Some(sign) = util::infinity_sign(arena, point) {
        let pval = if sign > 0 { Val::PosInf } else { Val::NegInf };
        return limit_at_infinity(arena, expr, var, pval, depth);
    }
    let (right, left) = match dir {
        Direction::Both => (true, true),
        Direction::Right => (true, false),
        Direction::Left => (false, true),
    };
    let mut value: Option<ExprId> = None;
    for side in [1i8, -1i8] {
        let active = if side > 0 { right } else { left };
        if !active {
            continue;
        }
        let v = limit_finite(arena, expr, var, point, side, depth)?;
        match value {
            None => value = Some(v),
            Some(prev) => {
                if prev != v {
                    return None;
                }
            }
        }
    }
    value
}

/// Errors that no higher truncation order can repair: an essential
/// singularity or a pole oscillation is order independent, so the limit
/// engine should stop retrying and move on to the mrv stage.
fn terminal_series_error(e: &crate::error::CalculusError) -> bool {
    matches!(
        e,
        crate::error::CalculusError::Unsupported("essential singularity")
            | crate::error::CalculusError::Unsupported("oscillation at a pole")
    )
}

// ----------------------------------------------------------------------
// Finite points
// ----------------------------------------------------------------------

/// Sign of `u` on the approach `x -> point` from `side` (`+1` right, `-1`
/// left), from the first non-zero Taylor coefficient at the point.
///
/// `x = point + side*t` with `t > 0`, so a `k`-th derivative contributes
/// `sign(u^(k)(point)) * side^k`. Returns `None` when no low-order derivative
/// decides the sign; the caller then leaves the `abs` node untouched rather
/// than guessing.
fn sign_on_side(arena: &Arena, u: ExprId, var: SymbolId, point: ExprId, side: i8) -> Option<i8> {
    if util::free_of(arena, u, var) {
        return sign_of(arena, u);
    }
    if let Some(v) = eval_at_point(arena, u, var, point) {
        match sign_of(arena, v) {
            Some(0) => {}
            decided => return decided,
        }
    } else if arena.op(u) != Op::Zero {
        // A pole / indeterminate value: derivatives do not describe a punctured
        // neighbourhood, so leave the caller's `abs` in place.
        return None;
    }
    let mut d = u;
    for k in 1..=4u32 {
        d = zym_rules::diff(arena, d, var);
        let v = eval_at_point(arena, d, var, point)?;
        match sign_of(arena, v) {
            Some(0) => continue,
            Some(s) => return Some(if side < 0 && k % 2 == 1 { -s } else { s }),
            None => return None,
        }
    }
    None
}

/// Rewrites `abs(u)` to `u` or `-u` when the sign of `u` on this one-sided
/// approach is known, bottom-up. The Taylor series and L'Hôpital engines
/// cannot represent `abs`, so handling it here also keeps `abs(x)/x` from
/// exhausting the recursive work budget.
fn simplify_directional_abs(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
) -> ExprId {
    if arena.meta(expr).feat_mask & zym_core::FeatFlags::HAS_ABS == 0 {
        return expr;
    }
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let kids: Vec<ExprId> = children
            .iter()
            .map(|&c| memo.get(&c).copied().unwrap_or(c))
            .collect();
        let out = if node.op() == Op::Fun
            && arena.fun_kind(id) == Some(FunKind::Abs)
            && kids.len() == 1
            && zym_rules::depends_on(arena, kids[0], var)
        {
            match sign_on_side(arena, kids[0], var, point, side) {
                Some(1) => kids[0],
                Some(-1) => arena.neg(RegionKind::Base, kids[0]),
                _ => zym_rules::rebuild_node(arena, RegionKind::Base, id, &kids),
            }
        } else if node.is_leaf() {
            id
        } else if kids != children {
            zym_rules::rebuild_node(arena, RegionKind::Base, id, &kids)
        } else {
            id
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Rewrites `base^exp` as `exp(exp * log(base))` when both sides depend on the
/// variable, resolving `0^0`/`1^inf`-style indeterminate powers.
///
/// Returns `None` when the rewritten limit is not finite/extended-real or when
/// neither the base nor the exponent is variable-dependent.
fn pow_via_log(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
    depth: usize,
) -> Option<ExprId> {
    if arena.op(expr) != Op::Pow {
        return None;
    }
    let children = arena.children_of(expr);
    if children.len() != 2 {
        return None;
    }
    let (base, exp) = (children[0], children[1]);
    if !zym_rules::depends_on(arena, base, var) || !zym_rules::depends_on(arena, exp, var) {
        return None;
    }
    let dir = if side > 0 {
        Direction::Right
    } else {
        Direction::Left
    };
    if let Some(v) = pow_via_dominant_term(arena, base, exp, var, point, dir, depth)
        .and_then(|f| limit_from_log(arena, f))
    {
        return Some(v);
    }
    let log_base = arena.intern_fun(RegionKind::Base, FunKind::Log, &[base]);
    let product = arena.mul(RegionKind::Base, &[exp, log_base]);
    let l = limit_local(arena, product, var, point, dir, depth + 1)?;
    limit_from_log(arena, l)
}

/// Turns `exp(limit)` back into an expression (folding `exp(log c) = c`).
fn limit_from_log(arena: &Arena, l: ExprId) -> Option<ExprId> {
    if util::is_nan(arena, l) {
        return None;
    }
    if util::is_numeric_zero(arena, l) {
        return Some(ExprId::ONE);
    }
    match util::infinity_sign(arena, l) {
        Some(s) if s > 0 => Some(inf(arena, 1)),
        Some(_) => Some(ExprId::ZERO),
        None => {
            let e = arena.intern_fun(RegionKind::Base, FunKind::Exp, &[l]);
            Some(arena.promote_to_base(zym_rules::simplify_fast(arena, e)))
        }
    }
}

/// `b^h` with a variable-free positive rational base and `h -> ±oo`.
fn constant_base_power_limit(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
    depth: usize,
) -> Option<ExprId> {
    if arena.op(expr) != Op::Pow {
        return None;
    }
    let children = arena.children_of(expr);
    if children.len() != 2 {
        return None;
    }
    let (base, exp) = (children[0], children[1]);
    if !util::free_of(arena, base, var) || !zym_rules::depends_on(arena, exp, var) {
        return None;
    }
    let (n, d) = util::rational(arena, base)?;
    if n <= 0 || d <= 0 {
        return None;
    }
    let dir = if side > 0 {
        Direction::Right
    } else {
        Direction::Left
    };
    let lh = limit_local(arena, exp, var, point, dir, depth + 1)?;
    let s = util::infinity_sign(arena, lh)?;
    if n == d {
        return Some(ExprId::ONE);
    }
    // h -> +oo with b > 1 grows; h -> -oo with 0 < b < 1 grows.
    let grows = (s > 0) == (n > d);
    Some(if grows { inf(arena, 1) } else { ExprId::ZERO })
}

/// Dominant-term extraction for `log(Σ c_i^(h))` as `h -> +oo`.
///
/// Every variable term must be an exponential `c_i^h` over the same driver
/// `h`, with a positive rational base. The largest base is factored out:
/// `log(Σ c_i^h) = h*log(c_max) + log(1 + Σ (c_i/c_max)^h)`, and the
/// remainder tends to zero. This is the Gruntz comparison at the exponential
/// level, without expanding the sum or creating temporary symbols.
fn pow_via_dominant_term(
    arena: &Arena,
    base: ExprId,
    exp: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Option<ExprId> {
    let (h, cmax, max_term) = dominant_exponential(arena, base, var, point, dir, depth)?;
    let c_max = util::build_rat(arena, RegionKind::Base, cmax.0, cmax.1);
    let log_max = arena.fun(RegionKind::Base, FunKind::Log, &[c_max]);
    // exp * h * log(c_max): `h*log(c_max)` is `log(c_max^h)`.
    let main = arena.mul(RegionKind::Base, &[exp, h, log_max]);
    let l_main = limit_local(arena, main, var, point, dir, depth + 1)?;
    // Remainder: log(1 + s), s -> 0. If g -> finite and g*s -> 0, then
    // g*log(1+s) = (g*s)*(log(1+s)/s) -> 0.
    let mut ratios: Vec<ExprId> = Vec::new();
    for &term in arena.children_of(base) {
        if term == max_term {
            continue;
        }
        let ratio = if util::free_of(arena, term, var) {
            // Constant term: c / c_max^h, exponentially small.
            let inv = util::build_pow(
                arena,
                RegionKind::Base,
                max_term,
                arena.int(RegionKind::Base, -1),
            );
            arena.mul(RegionKind::Base, &[term, inv])
        } else {
            let p = arena.children_of(term);
            let (n, d) = util::rational(arena, p[0])?;
            // (c_i / c_max)^h = (n*c_max.d / (d*c_max.n))^h.
            let num = n.checked_mul(cmax.1)?;
            let den = d.checked_mul(cmax.0)?;
            let ratio_base = util::build_rat(arena, RegionKind::Base, num, den);
            arena.pow(RegionKind::Base, ratio_base, h)
        };
        ratios.push(ratio);
    }
    let s = arena.add(RegionKind::Base, &ratios);
    let l_s = limit_local(arena, s, var, point, dir, depth + 1)?;
    if !util::is_numeric_zero(arena, l_s) {
        return None;
    }
    // `s -> 0`; a bounded multiplier `g` gives `g*s -> 0` and therefore
    // `g*log(1+s) -> 0`.
    let l_g = limit_local(arena, exp, var, point, dir, depth + 1)?;
    if util::is_nan(arena, l_g) || util::infinity_sign(arena, l_g).is_some() {
        let g_s = arena.mul(RegionKind::Base, &[exp, s]);
        let l_gs = limit_local(arena, g_s, var, point, dir, depth + 1)?;
        if !util::is_numeric_zero(arena, l_gs) {
            return None;
        }
    }
    Some(l_main)
}

/// Finds `(driver h, max base c, max term)` for an Add of `c_i^h` terms.
fn dominant_exponential(
    arena: &Arena,
    base: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
    depth: usize,
) -> Option<(ExprId, (i128, i128), ExprId)> {
    if arena.op(base) != Op::Add {
        return None;
    }
    let children = arena.children_of(base);
    if children.len() < 2 {
        return None;
    }
    let mut driver: Option<ExprId> = None;
    let mut best: Option<((i128, i128), ExprId)> = None;
    for &term in children {
        if util::free_of(arena, term, var) {
            continue;
        }
        if arena.op(term) != Op::Pow {
            return None;
        }
        let p = arena.children_of(term);
        if p.len() != 2 {
            return None;
        }
        let (n, d) = util::rational(arena, p[0])?;
        if n <= 0 || d <= 0 {
            return None;
        }
        if !zym_rules::depends_on(arena, p[1], var) {
            return None;
        }
        match driver {
            None => driver = Some(p[1]),
            Some(h) if h == p[1] => {}
            _ => return None,
        }
        let c = (n, d);
        match best {
            None => best = Some((c, term)),
            Some((b, _)) => {
                let lhs = c.0.checked_mul(b.1)?;
                let rhs = b.0.checked_mul(c.1)?;
                if lhs > rhs {
                    best = Some((c, term));
                }
            }
        }
    }
    let (h, (cmax, max_term)) = (driver?, best?);
    // The maximum must be unique; a tie has cancellation we cannot order.
    let mut count = 0;
    for &term in children {
        if util::free_of(arena, term, var) {
            continue;
        }
        let (n, d) = util::rational(arena, arena.children_of(term)[0])?;
        if n.checked_mul(cmax.1)? == cmax.0.checked_mul(d)? {
            count += 1;
        }
    }
    if count != 1 {
        return None;
    }
    // The driver must grow without bound in the approach direction.
    let lh = limit_local(arena, h, var, point, dir, depth + 1)?;
    if util::infinity_sign(arena, lh) != Some(1) {
        return None;
    }
    Some((h, (cmax.0, cmax.1), max_term))
}

/// Classical `0/0` at a top-level quotient: some denominator factor vanishes
/// at `point` while the numerator side also vanishes. Canonical substitution
/// collapses such a product to a literal zero before the indeterminate form is
/// visible, so a direct zero must be re-checked by the series engine.
fn quotient_zero_at_vanishing_denominator(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
) -> bool {
    if arena.op(expr) != Op::Mul {
        return false;
    }
    let mut vanishing = false;
    let mut numerator: Vec<ExprId> = Vec::new();
    for &child in arena.children_of(expr) {
        if arena.op(child) == Op::Pow {
            let p = arena.children_of(child);
            if p.len() == 2 {
                let negative = arena
                    .coeff_of(p[1])
                    .and_then(|c| {
                        arena.coeff_to_i64(
                            if p[1].is_scratch() {
                                RegionKind::Scratch
                            } else {
                                RegionKind::Base
                            },
                            c,
                        )
                    })
                    .is_some_and(|k| k < 0);
                if negative && zym_rules::depends_on(arena, p[0], var) {
                    let at_point = util::subs_symbol(arena, RegionKind::Base, p[0], var, point);
                    if util::is_numeric_zero(arena, at_point) {
                        vanishing = true;
                        continue;
                    }
                }
            }
        }
        numerator.push(child);
    }
    if !vanishing {
        return false;
    }
    let num = if numerator.len() == 1 {
        numerator[0]
    } else {
        arena.mul(RegionKind::Base, &numerator)
    };
    let at_point = util::subs_symbol(arena, RegionKind::Base, num, var, point);
    util::is_numeric_zero(arena, at_point)
}

/// Whether the DAG contains a `Pow(base, k)` with a negative integer `k`.
///
/// Cheap guard for the `rat_normal` fast path: plain polynomial limits never
/// enter it.
fn has_inverse_power(arena: &Arena, root: ExprId) -> bool {
    let mut seen = hashbrown::HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.op(id) == Op::Pow {
            let children = arena.children_of(id);
            if children.len() == 2 {
                if let Some(k) = arena.coeff_of(children[1]).and_then(|c| {
                    arena.coeff_to_i64(
                        if children[1].is_scratch() {
                            RegionKind::Scratch
                        } else {
                            RegionKind::Base
                        },
                        c,
                    )
                }) {
                    if k < 0 {
                        return true;
                    }
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

fn limit_finite(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
    depth: usize,
) -> Option<ExprId> {
    if depth > MAX_DEPTH {
        return None;
    }
    if !spend_work() {
        return None;
    }
    // Resolve `abs` against the approach direction before any engine that
    // cannot represent it (`abs(x)` as `x -> 0+` is `x`, as `x -> 0-` `-x`).
    let expr = simplify_directional_abs(arena, expr, var, point, side);
    // Structural rational fast path at the origin: the certified leading term
    // avoids both denominator flattening and the general series expansion.
    if arena.op(point) == Op::Zero {
        if let Some(value) = rational_leading_limit(arena, expr, var, point, side) {
            return Some(value);
        }
    }
    // Nested rational expressions (`A / (1 + B/x)`, `(a/eps)/(b/eps + c)`)
    // flatten to one quotient before substitution. Without this the direct
    // evaluator sees a removable singularity and the limit stays inert even
    // though the value is finite.
    let has_inv = has_inverse_power(arena, expr);
    if has_inv {
        let normal = zym_rules::rat_normal(arena, expr);
        if normal != expr {
            if let Some(v) = limit_finite(arena, normal, var, point, side, depth + 1) {
                return Some(v);
            }
        }
    }
    // 1. A variable power `f(x)^g(x)` is evaluated through
    // `exp(g(x) * log(f(x)))` before any structural substitution. Direct
    // substitution of `(1+x)^(1/x)` would replace the base by its limiting 1
    // and then apply `1^x = 1`, losing the `e` from the exponent; the log form
    // keeps both sides variable until the limit is resolved.
    if let Some(v) = pow_via_log(arena, expr, var, point, side, depth) {
        return Some(v);
    }
    // A constant base raised to a diverging exponent: `b^h -> 0/1/oo`
    // according to whether `b` is below/equal/above one. The direct evaluator
    // cannot see this because canonical building turns `1/0` in the exponent
    // into NaN before the extended value is visible.
    if let Some(v) = constant_base_power_limit(arena, expr, var, point, side, depth) {
        return Some(v);
    }
    // 2. Direct substitution with extended-real folding. Canonical building
    // can collapse `(exp(0) - exp(0)) / 0` to a literal zero before the
    // indeterminate `0/0` is visible, so a zero result is not trusted when a
    // denominator factor vanishes at the point: the series engine resolves
    // that removable singularity exactly.
    let substituted = util::subs_symbol(arena, RegionKind::Base, expr, var, point);
    // A substitution that eliminated the variable and evaluates without a
    // pole is the continuous value; this covers `atan(-1)`, `log(sqrt(2)/2)`
    // and the algebraic endpoints of rational antiderivatives without asking
    // the series engine to expand a constant.
    if util::free_of(arena, substituted, var)
        && !util::is_nan(arena, substituted)
        && util::infinity_sign(arena, substituted).is_none()
    {
        let (_, den) = util::split_fraction(arena, expr);
        let den_at = util::fold_exact_values(
            arena,
            util::subs_symbol(arena, RegionKind::Base, den, var, point),
        );
        if !util::is_numeric_zero(arena, den_at)
            && !util::is_nan(arena, den_at)
            && crate::integrate::verify::eval_f64(arena, substituted, var, 0.0).is_some()
        {
            return Some(util::fold_exact_values(arena, substituted));
        }
    }
    let direct = fold_val(arena, substituted, var, Val::Fin(point), side);
    if let Some(v) = direct.into_expr(arena) {
        let suspicious =
            v == ExprId::ZERO && quotient_zero_at_vanishing_denominator(arena, expr, var, point);
        if !suspicious {
            return Some(v);
        }
    }
    // 2. Exact series leading term, starting small and bumping only when
    // every computed term cancels.
    for order in [4u32, 8, 12, 20, 32, 48, 64] {
        let _t = zym_core::stage::timer("calc_limit_series");
        let res = series::series_raw(arena, expr, var, point, order, side);
        if let Err(e) = &res {
            if terminal_series_error(e) {
                break;
            }
        }
        let Ok((terms, _, log_sym)) = res else {
            continue;
        };
        let mut chosen: Option<(Coeff8, ExprId)> = None;
        for &(e, c) in &terms {
            let c = util::fold_exact_values(arena, c);
            if util::is_numeric_zero(arena, c) {
                continue;
            }
            chosen = Some((e, c));
            break;
        }
        let Some((e, c)) = chosen else {
            return Some(ExprId::ZERO);
        };
        return apply_leading_term(arena, var, c, e, log_sym, false, depth);
    }
    // 3. Bounded L'Hôpital fallback.
    lhopital(arena, expr, var, point, side, depth)
}

// ----------------------------------------------------------------------
// Infinity
// ----------------------------------------------------------------------

/// Limit from the certified leading term of a rational/Laurent function.
///
/// The structural engine returns the exact `(t-exponent, coefficient)` pair at
/// zero or at infinity without expanding the numerator or denominator. A
/// positive exponent gives zero, a zero exponent gives the coefficient, and a
/// negative exponent diverges with the sign of the coefficient (times the
/// approach side for an odd pole at zero). An unknown sign stays inert.
fn rational_leading_limit(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
) -> Option<ExprId> {
    let _scope = zym_core::ScratchScope::enter(arena);
    let (exponent, coefficient) = crate::laurent::rational_leading(arena, expr, var, point, side)?;
    let coefficient = arena.promote_to_base(coefficient);
    match exponent.cmp(&0) {
        std::cmp::Ordering::Greater => Some(ExprId::ZERO),
        std::cmp::Ordering::Equal => {
            let simplified = zym_rules::simplify_fast(arena, coefficient);
            Some(arena.promote_to_base(simplified))
        }
        std::cmp::Ordering::Less => {
            // `rational_leading` already folds the approach-side parity into
            // the coefficient for a finite point; flipping again here would
            // cancel it.
            let sign = sign_of(arena, coefficient)?;
            Some(inf(arena, sign))
        }
    }
}

/// True when `expr` contains no explicit imaginary constant; enough for the
/// bounded-oscillation squeeze, where only real arguments give `[-1, 1]`.
fn is_real_valued(arena: &Arena, expr: ExprId) -> bool {
    // O(1) rejection: an explicit complex leaf anywhere in the subtree.
    if arena.meta(expr).feat_mask & zym_core::FeatFlags::HAS_COMPLEX != 0 {
        return false;
    }
    let mut stack = vec![expr];
    let mut seen: FxHashMap<ExprId, ()> = FxHashMap::default();
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        if arena.const_id(id) == Some(ConstId::I) {
            return false;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    true
}

/// `sin`, `cos`, `atan`, `tanh` (and non-negative powers of them) are bounded
/// on the real line.
fn bounded_factor(arena: &Arena, f: ExprId, var: SymbolId) -> bool {
    if let Some(kind) = arena.fun_kind(f) {
        let ch = arena.children_of(f);
        return ch.len() == 1
            && matches!(
                kind,
                FunKind::Sin | FunKind::Cos | FunKind::Atan | FunKind::Tanh
            )
            && is_real_valued(arena, ch[0]);
    }
    if arena.op(f) == Op::Pow {
        let ch = arena.children_of(f);
        if ch.len() == 2 {
            if let Some((n, d)) = util::rational(arena, ch[1]) {
                if n > 0 && d > 0 {
                    return bounded_factor(arena, ch[0], var);
                }
            }
        }
    }
    false
}

/// `bounded(x) * rest(x)` with `rest -> 0` has limit zero.
fn bounded_times_zero(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    depth: usize,
) -> Option<ExprId> {
    if arena.op(expr) != Op::Mul {
        return None;
    }
    // `feat_mask` is maintained per node, so the whole-DAG probe is O(1):
    // no bounded oscillation atom means no squeeze.
    let mask = arena.meta(expr).feat_mask;
    let bounded_mask = zym_core::FeatFlags::HAS_SIN
        | zym_core::FeatFlags::HAS_COS
        | zym_core::FeatFlags::HAS_ATAN
        | zym_core::FeatFlags::HAS_TANH;
    if mask & bounded_mask == 0 {
        return None;
    }
    let factors = arena.children_of(expr);
    if factors.len() < 2 {
        return None;
    }
    let mut rest: Vec<ExprId> = Vec::with_capacity(factors.len());
    let mut has_bounded = false;
    for &f in factors {
        if bounded_factor(arena, f, var) {
            has_bounded = true;
        } else {
            rest.push(f);
        }
    }
    if !has_bounded || rest.is_empty() {
        return None;
    }
    let rest = arena.mul(RegionKind::Base, &rest);
    let v = limit_local(arena, rest, var, point, Direction::Right, depth + 1)?;
    if util::is_numeric_zero(arena, v) {
        Some(ExprId::ZERO)
    } else {
        None
    }
}

/// `log(A + b exp(u)) = u + log(A exp(-u) + b)` when `u -> +oo`.
fn rewrite_log_exp_dominant(arena: &Arena, expr: ExprId, var: SymbolId, depth: usize) -> ExprId {
    let k = RegionKind::Base;
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let mut kids: Vec<ExprId> = Vec::with_capacity(children.len());
        let mut changed = false;
        for &c in children {
            let nc = memo.get(&c).copied().unwrap_or(c);
            changed |= nc != c;
            kids.push(nc);
        }
        let node = if changed {
            zym_rules::rebuild_node(arena, k, id, &kids)
        } else {
            id
        };
        let out = if arena.fun_kind(node) == Some(FunKind::Log) && kids.len() == 1 {
            dominant_log_rewrite(arena, kids[0], var, depth).unwrap_or(node)
        } else {
            node
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

fn dominant_log_rewrite(arena: &Arena, arg: ExprId, var: SymbolId, depth: usize) -> Option<ExprId> {
    let k = RegionKind::Base;
    if arena.op(arg) != Op::Add {
        return None;
    }
    let mut exp_term: Option<(ExprId, (i128, i128))> = None; // (u, b)
    let mut others: Vec<ExprId> = Vec::new();
    for &t in arena.children_of(arg) {
        let (mut coeff, mut exp_arg) = ((1i128, 1i128), None);
        let factors: Vec<ExprId> = if arena.op(t) == Op::Mul {
            arena.children_of(t).to_vec()
        } else {
            vec![t]
        };
        for f in factors {
            if arena.fun_kind(f) == Some(FunKind::Exp) {
                let ch = arena.children_of(f);
                if ch.len() != 1 || exp_arg.is_some() {
                    return None;
                }
                exp_arg = Some(ch[0]);
                continue;
            }
            coeff = util::rat_mul_pair(coeff, util::rational(arena, f)?)?;
        }
        match exp_arg {
            Some(u) if !util::free_of(arena, u, var) => {
                if exp_term.is_some() || coeff.0 <= 0 {
                    return None;
                }
                exp_term = Some((u, coeff));
            }
            _ => {
                if !util::free_of(arena, t, var) {
                    return None;
                }
                others.push(t);
            }
        }
    }
    let (u, b) = exp_term?;
    let inf = arena.const_in_region(k, ConstId::Infinity);
    let lu = limit_local(arena, u, var, inf, Direction::Right, depth + 1)?;
    if util::infinity_sign(arena, lu) != Some(1) {
        return None;
    }
    let neg_u = arena.neg(k, u);
    let exp_neg = arena.fun(k, FunKind::Exp, &[neg_u]);
    let b_expr = util::build_rat(arena, k, b.0, b.1);
    let inner = if others.is_empty() {
        b_expr
    } else {
        let a = arena.add(k, &others);
        let scaled = arena.mul(k, &[a, exp_neg]);
        arena.add(k, &[scaled, b_expr])
    };
    let log = arena.fun(k, FunKind::Log, &[inner]);
    Some(arena.add(k, &[u, log]))
}

/// `log(c_d x^d + ...) = d log(x) + log(c_d) + log(1 + lower/(c_d x^d))`
/// for a polynomial argument with positive leading coefficient.
fn rewrite_log_shift(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let mut kids: Vec<ExprId> = Vec::with_capacity(children.len());
        let mut changed = false;
        for &c in children {
            let nc = memo.get(&c).copied().unwrap_or(c);
            changed |= nc != c;
            kids.push(nc);
        }
        let node = if changed {
            zym_rules::rebuild_node(arena, k, id, &kids)
        } else {
            id
        };
        let out = if arena.fun_kind(node) == Some(FunKind::Log) && kids.len() == 1 {
            log_shift_one(arena, kids[0], var, big).unwrap_or(node)
        } else {
            node
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

fn log_shift_one(
    arena: &Arena,
    arg: ExprId,
    var: SymbolId,
    big: &zym_core::BigArena,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let dense = crate::dpoly::expr_to_dense(arena, arg, var)?;
    let d = dense.len().checked_sub(1)?;
    if d == 0 {
        return None;
    }
    let (ln, ld) = util::coeff_rat(big, *dense.last()?)?;
    if ln <= 0 || ld <= 0 {
        return None;
    }
    if dense[..d].iter().all(|c| c.is_zero(big)) {
        return None;
    }
    let x = arena.intern_sym(k, var);
    let mut v_terms: Vec<ExprId> = vec![ExprId::ONE];
    for (i, &c) in dense.iter().enumerate().take(d) {
        if c.is_zero(big) {
            continue;
        }
        let (cn, cd) = util::coeff_rat(big, c)?;
        // c / lead = (cn ld) / (cd ln)
        let ratio = util::build_rat(arena, k, cn.checked_mul(ld)?, cd.checked_mul(ln)?);
        let power = arena.pow(k, x, arena.int(k, i as i64 - d as i64));
        v_terms.push(arena.mul(k, &[ratio, power]));
    }
    let v = arena.add(k, &v_terms);
    let mut terms: Vec<ExprId> = Vec::with_capacity(3);
    if d > 0 {
        let log_x = arena.fun(k, FunKind::Log, &[x]);
        terms.push(arena.mul(k, &[arena.int(k, d as i64), log_x]));
    }
    if (ln, ld) != (1, 1) {
        terms.push(arena.fun(k, FunKind::Log, &[util::build_rat(arena, k, ln, ld)]));
    }
    terms.push(arena.fun(k, FunKind::Log, &[v]));
    Some(arena.add(k, &terms))
}

fn rat_sign(x: (i128, i128)) -> Option<i8> {
    if x.1 == 0 {
        return None;
    }
    let v = x.0.checked_mul(x.1.signum())?;
    Some(if v > 0 {
        1
    } else if v < 0 {
        -1
    } else {
        0
    })
}

/// Parses `1 + c x^(-k)` with rational `c` and `k > 0`.
fn parse_delta_arg(
    arena: &Arena,
    arg: ExprId,
    var: SymbolId,
) -> Option<((i128, i128), (i128, i128))> {
    if arena.op(arg) != Op::Add || arena.children_of(arg).len() != 2 {
        return None;
    }
    let mut one_seen = false;
    let mut rest = ExprId::ZERO;
    for &c in arena.children_of(arg) {
        if util::is_numeric_one(arena, c) {
            one_seen = true;
        } else {
            rest = c;
        }
    }
    if !one_seen {
        return None;
    }
    let mut coeff = (1i128, 1i128);
    let mut power: Option<(i128, i128)> = None;
    let factors: Vec<ExprId> = if arena.op(rest) == Op::Mul {
        arena.children_of(rest).to_vec()
    } else {
        vec![rest]
    };
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    for f in factors {
        if util::free_of(arena, f, var) {
            coeff = util::rat_mul_pair(coeff, util::rational(arena, f)?)?;
            continue;
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2 && ch[0] == var_expr {
                let e = util::rational(arena, ch[1])?;
                if e.0 < 0 && power.is_none() {
                    power = Some((-e.0, e.1));
                    continue;
                }
            }
        }
        return None;
    }
    let k = power?;
    if coeff.0 == 0 {
        return None;
    }
    Some((coeff, k))
}

struct LogMono {
    coeff: (i128, i128),
    x: (i128, i128),
    lx: (i128, i128),
    /// `(c, k, d)` for `log(1 + c x^-k)^d`.
    deltas: Vec<((i128, i128), (i128, i128), (i128, i128))>,
}

fn parse_log_mono(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<LogMono> {
    let k = RegionKind::Base;
    let var_expr = arena.intern_sym(k, var);
    let mut mono = LogMono {
        coeff: (1, 1),
        x: (0, 1),
        lx: (0, 1),
        deltas: Vec::new(),
    };
    let factors: Vec<ExprId> = if arena.op(expr) == Op::Mul {
        arena.children_of(expr).to_vec()
    } else {
        vec![expr]
    };
    for f in factors {
        if util::free_of(arena, f, var) {
            mono.coeff = util::rat_mul_pair(mono.coeff, util::rational(arena, f)?)?;
            continue;
        }
        if f == var_expr {
            mono.x = util::rat_add_pair(mono.x, (1, 1))?;
            continue;
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() != 2 {
                return None;
            }
            let e = util::rational(arena, ch[1])?;
            if ch[0] == var_expr {
                mono.x = util::rat_add_pair(mono.x, e)?;
                continue;
            }
            if let Some(c) = util::rational(arena, ch[0]) {
                mono.coeff = util::rat_mul_pair(mono.coeff, util::rat_pow_pair(c, e)?)?;
                continue;
            }
            if arena.fun_kind(ch[0]) == Some(FunKind::Log) {
                let inner = arena.children_of(ch[0]);
                if inner.len() != 1 {
                    return None;
                }
                if inner[0] == var_expr {
                    mono.lx = util::rat_add_pair(mono.lx, e)?;
                } else {
                    let (c, kk) = parse_delta_arg(arena, inner[0], var)?;
                    mono.deltas.push((c, kk, e));
                }
                continue;
            }
            return None;
        }
        if arena.fun_kind(f) == Some(FunKind::Log) {
            let inner = arena.children_of(f);
            if inner.len() != 1 {
                return None;
            }
            if inner[0] == var_expr {
                mono.lx = util::rat_add_pair(mono.lx, (1, 1))?;
            } else {
                let (c, kk) = parse_delta_arg(arena, inner[0], var)?;
                mono.deltas.push((c, kk, (1, 1)));
            }
            continue;
        }
        return None;
    }
    Some(mono)
}

/// Leading growth of a sum of monomials in `x`, `log(x)` and
/// `log(1 + c x^-k)`. Each delta contributes its leading `c x^-k`, so the
/// classification is exact whenever the net power of `x` is non-zero, or when
/// the only remaining growth is a power of `log(x)`.
fn log_monomial_limit(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let terms: Vec<ExprId> = if arena.op(expr) == Op::Add {
        arena.children_of(expr).to_vec()
    } else {
        vec![expr]
    };
    let mut finite = Coeff8::ZERO;
    let mut inf_sign: Option<i8> = None;
    for term in terms {
        let mono = parse_log_mono(arena, term, var)?;
        let mut xexp = mono.x;
        let mut pref = mono.coeff;
        for &(c, kk, d) in &mono.deltas {
            let cd = util::rat_pow_pair(c, d)?;
            pref = util::rat_mul_pair(pref, cd)?;
            let kd = util::rat_mul_pair(kk, d)?;
            xexp = util::rat_add_pair(xexp, (-kd.0, kd.1))?;
        }
        match rat_sign(xexp)? {
            -1 => continue,
            1 => {
                let s = rat_sign(pref)?;
                if s == 0 {
                    continue;
                }
                match inf_sign {
                    None => inf_sign = Some(s),
                    Some(prev) if prev == s => {}
                    _ => return None,
                }
            }
            _ => match rat_sign(mono.lx)? {
                -1 => continue,
                1 => {
                    let s = rat_sign(pref)?;
                    if s == 0 {
                        continue;
                    }
                    match inf_sign {
                        None => inf_sign = Some(s),
                        Some(prev) if prev == s => {}
                        _ => return None,
                    }
                }
                _ => {
                    let c = util::coeff_from_rat(big, pref.0, pref.1)?;
                    finite = finite.add(c, big);
                }
            },
        }
    }
    Some(match inf_sign {
        Some(s) => inf(arena, s),
        None => arena.intern_int(k, finite),
    })
}

fn limit_at_infinity(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    pval: Val,
    depth: usize,
) -> Option<ExprId> {
    // Structural rational fast path: one DAG scan for the certified leading
    // term, no MPoly expansion and no `s -> 1/x` rewrite.
    let point = match pval {
        Val::PosInf => Some(inf(arena, 1)),
        Val::NegInf => Some(inf(arena, -1)),
        _ => None,
    };
    if let Some(point) = point {
        if let Some(value) = rational_leading_limit(arena, expr, var, point, 1) {
            return Some(value);
        }
    }
    // Rational functions at infinity: compare the degrees in the variable and
    // return the leading-coefficient ratio directly. This covers the common
    // transfer-function limits (for example an op-amp gain `A -> oo`) without
    // entering the series or Gruntz machinery.
    if let Some(value) = rational_limit_at_infinity(arena, expr, var, pval) {
        return Some(value);
    }
    // Bounded oscillation times a vanishing factor: `sin(x)/x -> 0` without
    // any series or Gruntz expansion.
    let at = match pval {
        Val::PosInf => inf(arena, 1),
        Val::NegInf => inf(arena, -1),
        _ => return None,
    };
    if let Some(value) = bounded_times_zero(arena, expr, var, at, depth) {
        return Some(value);
    }
    if pval == Val::PosInf {
        // `log(A + b exp(u)) = u + log(A exp(-u) + b)` with `u -> +oo`, so a
        // canceling `x - log(1 + exp(x))` reduces to `-log(1 + exp(-x))`.
        let rewritten = rewrite_log_exp_dominant(arena, expr, var, depth);
        if rewritten != expr {
            return limit_local(arena, rewritten, var, at, Direction::Right, depth + 1);
        }
        // Push polynomial logarithms to `log(x)` plus a vanishing correction,
        // which exposes the leading powers of `x` and `log(x)`.
        let rewritten = rewrite_log_shift(arena, expr, var);
        if rewritten != expr {
            return limit_local(arena, rewritten, var, at, Direction::Right, depth + 1);
        }
    }
    // Variable powers through `exp(g*log f)`; the dominant exponential term
    // of a sum inside the logarithm is factored out by the same rewrite used
    // for finite points (`(2^x + 3^x)^(1/x) -> 3`).
    if pval == Val::PosInf {
        let p = inf(arena, 1);
        if let Some(value) = pow_via_log(arena, expr, var, p, 1, depth) {
            return Some(value);
        }
    }
    // Direct extended-real evaluation.
    let direct = fold_val(arena, expr, var, pval, 1);
    if let Some(v) = direct.into_expr(arena) {
        return Some(v);
    }
    // Distributing products over sums exposes independent extended limits
    // (`(x + e^-x)/x = 1 + e^-x/x`) and never changes semantics. Keep the
    // rewrite only when it stays small.
    let expanded = zym_rules::expand(arena, expr);
    let expr = if expanded != expr && arena.count_ops(expanded) <= 4096 {
        let direct = fold_val(arena, expanded, var, pval, 1);
        if let Some(v) = direct.into_expr(arena) {
            return Some(v);
        }
        expanded
    } else {
        expr
    };
    if pval == Val::PosInf {
        if let Some(v) = log_monomial_limit(arena, expr, var) {
            return Some(v);
        }
    }
    // Negative infinity maps to positive infinity by `x -> -x`.
    if pval == Val::NegInf {
        let var_expr = arena.intern_sym(RegionKind::Base, var);
        let neg = arena.neg(RegionKind::Base, var_expr);
        let flipped = util::subs_symbol(arena, RegionKind::Base, expr, var, neg);
        let p = arena.const_in_region(RegionKind::Base, ConstId::Infinity);
        return limit_local(arena, flipped, var, p, Direction::Right, depth + 1);
    }
    // Non-integer / symbolic powers become exponentials so the mrv machinery
    // and the series engine see a pure exp-log tower.
    let rewritten = util::rewrite_variable_powers(arena, RegionKind::Base, expr, var);
    if rewritten != expr {
        // Re-enter the dispatcher so the continuous `exp`/`log` fast path sees
        // the rewired tower (e.g. `(1 + 1/x)^x = exp(x log(1 + 1/x))`).
        return limit_local(
            arena,
            rewritten,
            var,
            arena.const_in_region(RegionKind::Base, ConstId::Infinity),
            Direction::Right,
            depth + 1,
        );
    }
    let point = arena.const_in_region(RegionKind::Base, ConstId::Infinity);
    for order in [4u32, 8, 12, 20, 32, 48, 64] {
        let _t = zym_core::stage::timer("calc_limit_series_inf");
        let res = series::series_raw(arena, rewritten, var, point, order, 1);
        if let Err(e) = &res {
            if terminal_series_error(e) {
                break;
            }
        }
        let Ok((terms, _, log_sym)) = res else {
            continue;
        };
        let mut chosen: Option<(Coeff8, ExprId)> = None;
        for &(e, c) in &terms {
            let c = util::fold_exact_values(arena, c);
            if util::is_numeric_zero(arena, c) {
                continue;
            }
            chosen = Some((e, c));
            break;
        }
        let Some((e, c)) = chosen else {
            return Some(ExprId::ZERO);
        };
        return apply_leading_term(arena, var, c, e, log_sym, true, depth);
    }
    mrv_limit(arena, rewritten, var, depth)
}

/// Splits `expr` into `(numerator, denominator)` without expanding, or
/// returns `None` when the expression contains a non-rational construct that
/// depends on `var`.
fn rational_parts(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    depth: usize,
) -> Option<(ExprId, ExprId)> {
    if depth > 64 {
        return None;
    }
    if util::free_of(arena, expr, var) {
        return Some((expr, ExprId::ONE));
    }
    match arena.op(expr) {
        Op::Zero | Op::Int | Op::Rat => Some((expr, ExprId::ONE)),
        Op::Sym => Some((expr, ExprId::ONE)),
        Op::Add => {
            let children = arena.children_of(expr);
            let mut num = ExprId::ZERO;
            let mut den = ExprId::ONE;
            for &child in children {
                let (n, d) = rational_parts(arena, child, var, depth + 1)?;
                let left = arena.mul(RegionKind::Base, &[num, d]);
                let right = arena.mul(RegionKind::Base, &[n, den]);
                num = arena.add(RegionKind::Base, &[left, right]);
                den = arena.mul(RegionKind::Base, &[den, d]);
            }
            Some((num, den))
        }
        Op::Mul => {
            let mut num = ExprId::ONE;
            let mut den = ExprId::ONE;
            for &child in arena.children_of(expr) {
                let (n, d) = rational_parts(arena, child, var, depth + 1)?;
                num = arena.mul(RegionKind::Base, &[num, n]);
                den = arena.mul(RegionKind::Base, &[den, d]);
            }
            Some((num, den))
        }
        Op::Pow => {
            let children = arena.children_of(expr);
            if children.len() != 2 {
                return None;
            }
            let (n, d) = rational_parts(arena, children[0], var, depth + 1)?;
            let (exp, exp_den) = util::rational(arena, children[1])?;
            if exp_den != 1 {
                return None;
            }
            let (base, exponent) = if exp >= 0 { (n, exp) } else { (d, -exp) };
            let exponent = i64::try_from(exponent).ok()?;
            let power = arena.pow(
                RegionKind::Base,
                base,
                arena.int(RegionKind::Base, exponent),
            );
            let (other, other_exp) = if exp >= 0 { (d, exp) } else { (n, -exp) };
            let other_exp = i64::try_from(other_exp).ok()?;
            let other = arena.pow(
                RegionKind::Base,
                other,
                arena.int(RegionKind::Base, other_exp),
            );
            // `power` is always the numerator (`d^{-e}` for a negative
            // exponent) and `other` the denominator.
            Some((power, other))
        }
        Op::Fun | Op::Ext => None,
    }
}

/// Leading coefficient and degree of `p` in the variable at `var_index`.
fn leading_in_var(p: &MPoly, var_index: usize, arena: &Arena) -> (u64, MPoly) {
    let ctx = p.ctx.clone();
    let mut vars = vec![0u64; ctx.nvars];
    let mut degree = 0u64;
    for i in 0..p.len() {
        ctx.unpack(p.exps_of(i), &mut vars);
        degree = degree.max(vars[var_index]);
    }
    let mut out = MPoly::new(ctx.clone());
    for i in 0..p.len() {
        ctx.unpack(p.exps_of(i), &mut vars);
        if vars[var_index] != degree {
            continue;
        }
        vars[var_index] = 0;
        out.push_term(&ctx.pack(&vars), p.coeffs[i]);
    }
    out.normalize(arena);
    (degree, out)
}

/// Collects the distinct symbols of `roots`, deterministically ordered.
fn collect_unique_symbols(arena: &Arena, roots: &[ExprId]) -> Vec<ExprId> {
    let mut seen = std::collections::BTreeSet::new();
    for &root in roots {
        for item in arena.post_order(root) {
            let Ok((id, _)) = item else { continue };
            if arena.op(id) == Op::Sym {
                seen.insert(arena.node(id).payload);
            }
        }
    }
    seen.into_iter()
        .map(|sym| arena.intern_sym(RegionKind::Base, SymbolId(sym)))
        .collect()
}

fn rational_limit_at_infinity(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    pval: Val,
) -> Option<ExprId> {
    if arena.count_ops(expr) > 4096 {
        return None;
    }
    let (num, den) = rational_parts(arena, expr, var, 0)?;
    if num == ExprId::ZERO || den == ExprId::ZERO {
        return None;
    }
    let mut gens = collect_unique_symbols(arena, &[num, den]);
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let var_index = gens.iter().position(|&g| g == var_expr)?;
    if gens.is_empty() {
        gens.push(var_expr);
    }
    let order = zym_poly::Ordering::Lex;
    let pnum = MPoly::from_dag(arena, num, &gens, order).ok()?;
    let pden = MPoly::from_dag(arena, den, &gens, order).ok()?;
    if pden.is_empty() {
        return None;
    }
    let (deg_num, lc_num) = leading_in_var(&pnum, var_index, arena);
    let (deg_den, lc_den) = leading_in_var(&pden, var_index, arena);
    let lc_num_expr = lc_num.to_dag(arena, RegionKind::Base, &gens);
    let lc_den_expr = lc_den.to_dag(arena, RegionKind::Base, &gens);
    if deg_num < deg_den {
        return Some(ExprId::ZERO);
    }
    let inv = arena.pow(
        RegionKind::Base,
        lc_den_expr,
        arena.int(RegionKind::Base, -1),
    );
    let ratio = zym_rules::cancel(arena, arena.mul(RegionKind::Base, &[lc_num_expr, inv]));
    if deg_num == deg_den {
        return Some(ratio);
    }
    let degree_gap = deg_num - deg_den;
    let mut sign = sign_of(arena, ratio)?;
    if pval == Val::NegInf && degree_gap % 2 == 1 {
        sign = -sign;
    }
    Some(inf(arena, sign))
}

/// Gruntz mrv limit for `x -> +oo`.
fn mrv_limit(arena: &Arena, expr: ExprId, var: SymbolId, depth: usize) -> Option<ExprId> {
    let _stage = zym_core::stage::timer("calc_limit_gruntz");
    if depth > MAX_DEPTH {
        return None;
    }
    let atoms = util::exp_atoms(arena, expr);
    if atoms.is_empty() {
        return None;
    }
    // Growth of each atom's exponent at +oo.
    let mut candidates: Vec<(ExprId, ExprId)> = Vec::new(); // (atom, exponent g)
    for atom in atoms {
        let ch = arena.children_of(atom).to_vec();
        if ch.len() != 1 {
            return None;
        }
        let g = ch[0];
        match fold_val(arena, g, var, Val::PosInf, 1) {
            Val::PosInf => candidates.push((atom, g)),
            Val::NegInf | Val::Fin(_) => {}
            Val::Indet => return None,
        }
    }
    if candidates.is_empty() {
        return None;
    }
    // Growth comparisons are memoised for the duration of this mrv pass, so
    // subexpressions repeated in an exp-log tower are compared only once.
    let mut growth: FxHashMap<(ExprId, ExprId), (RatOrder, ExprId)> = FxHashMap::default();
    // Pick the fastest-growing exponent.
    let mut best = 0usize;
    for i in 1..candidates.len() {
        let (order, _) = growth_compare(
            arena,
            candidates[i].1,
            candidates[best].1,
            var,
            depth,
            &mut growth,
        )?;
        if order == RatOrder::Faster {
            best = i;
        }
    }
    let _cmp = zym_core::stage::timer("mrv_compare");
    // Membership in the fastest-growing comparability class.
    let mut class: Vec<usize> = Vec::new();
    for i in 0..candidates.len() {
        let (order, _) = growth_compare(
            arena,
            candidates[i].1,
            candidates[best].1,
            var,
            depth,
            &mut growth,
        )?;
        match order {
            RatOrder::Same => class.push(i),
            RatOrder::Slower => {}
            RatOrder::Faster => return None,
        }
    }
    drop(_cmp);
    // Gruntz's representative must be the *smallest* exponent in the class:
    // `exp(-g)` then contains every class member (`exp(x + e^-x)` is
    // `exp(x)*exp(w)` with `g = x`). Prefer the simplest exponent.
    let rep = class
        .iter()
        .copied()
        .min_by_key(|&i| arena.count_ops(candidates[i].1))
        .unwrap_or(best);
    let g = candidates[rep].1;
    // Class membership and rewrite exponents.
    let mut replacements: Vec<(ExprId, ExprId, Coeff8)> = Vec::new();
    for &i in &class {
        let (atom, v) = candidates[i];
        let (order, value) = growth_compare(arena, v, g, var, depth, &mut growth)?;
        match order {
            RatOrder::Same => {}
            RatOrder::Slower => continue,
            RatOrder::Faster => return None,
        }
        let (n, d) = util::rational(arena, value)?;
        let e = Coeff8::from_rat_i128(n, d, &arena.base_big)?;
        if e.is_zero(&arena.base_big) {
            continue;
        }
        let e_expr = arena.intern_int(RegionKind::Base, e);
        let scaled = arena.mul(RegionKind::Base, &[e_expr, g]);
        // The residual must be collected before the series substitution: an
        // uncollected `x - (x + exp(-x))` keeps `x` inside the w-series and
        // becomes an opaque symbolic coefficient.
        let residual = zym_rules::expand(arena, arena.sub(RegionKind::Base, v, scaled));
        let residual = zym_rules::simplify_fast(arena, residual);
        let c = zym_rules::simplify_fast(
            arena,
            arena.fun(RegionKind::Base, FunKind::Exp, &[residual]),
        );
        replacements.push((atom, c, e));
    }
    if replacements.is_empty() {
        return None;
    }
    let _subst = zym_core::stage::timer("mrv_subst");
    // Fresh series variable w = exp(-g).
    let w_sym = util::fresh_symbol(arena, "__zym_w", &[expr]);
    let w_expr = arena.intern_sym(RegionKind::Base, w_sym);
    let mut subst: Vec<(ExprId, ExprId)> = Vec::new();
    for (atom, c, e) in replacements {
        let neg_e = arena.intern_int(RegionKind::Base, e.neg(&arena.base_big));
        let wpow = util::build_pow(arena, RegionKind::Base, w_expr, neg_e);
        let repl = arena.mul(RegionKind::Base, &[c, wpow]);
        subst.push((atom, repl));
    }
    let rewritten = util::subs_nodes(arena, RegionKind::Base, expr, &subst);
    // Remaining slower exponentials (e.g. `exp(-x)` when `g = x`) are still
    // expressible through the same variable: `exp(u) = exp(u - e*g) * w^{-e}`
    // for the rational class exponent `e = limit(u/g)`. Without this pass a
    // residual like `exp(-exp(-x))` keeps `x` inside the w-series.
    let mut rewritten = rewritten;
    let _inner = zym_core::stage::timer("mrv_inner");
    for _ in 0..8 {
        // Rewrite the innermost exponentials first: after `exp(-x) -> w` the
        // enclosing `exp(exp(-x))` becomes `exp(w)`, whose class exponent is
        // zero, so the next pass leaves it alone.
        let mut exp_nodes: Vec<ExprId> = Vec::new();
        let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
        let mut stack = vec![rewritten];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if arena.fun_kind(id) == Some(FunKind::Exp) {
                exp_nodes.push(id);
            }
            stack.extend_from_slice(arena.children_of(id));
        }
        let mut extra: Vec<(ExprId, ExprId)> = Vec::new();
        for atom in exp_nodes {
            if atom == w_expr {
                continue;
            }
            let ch = arena.children_of(atom);
            if ch.len() != 1 {
                continue;
            }
            let u = ch[0];
            if !util::exp_atoms(arena, u).is_empty() {
                continue;
            }
            let Some((order, value)) = growth_compare(arena, u, g, var, depth, &mut growth) else {
                continue;
            };
            if order != RatOrder::Same {
                continue;
            }
            let Some((n, d)) = util::rational(arena, value) else {
                continue;
            };
            let Some(e) = Coeff8::from_rat_i128(n, d, &arena.base_big) else {
                continue;
            };
            if e.is_zero(&arena.base_big) {
                continue;
            }
            let e_expr = arena.intern_int(RegionKind::Base, e);
            let scaled = arena.mul(RegionKind::Base, &[e_expr, g]);
            let residual = zym_rules::expand(arena, arena.sub(RegionKind::Base, u, scaled));
            let residual = zym_rules::simplify_fast(arena, residual);
            let c = zym_rules::simplify_fast(
                arena,
                arena.fun(RegionKind::Base, FunKind::Exp, &[residual]),
            );
            let neg_e = arena.intern_int(RegionKind::Base, e.neg(&arena.base_big));
            let wpow = util::build_pow(arena, RegionKind::Base, w_expr, neg_e);
            let repl = arena.mul(RegionKind::Base, &[c, wpow]);
            extra.push((atom, repl));
        }
        if extra.is_empty() {
            break;
        }
        rewritten = util::subs_nodes(arena, RegionKind::Base, rewritten, &extra);
    }
    // Series in w -> 0+.
    let _ser = zym_core::stage::timer("mrv_series");
    for order in [4u32, 8, 12, 20, 32, 48, 64] {
        let res = series::series_raw(arena, rewritten, w_sym, ExprId::ZERO, order, 1);
        let Ok((terms, _, log_sym)) = res else {
            continue;
        };
        let Some(&(e, c)) = terms.first() else {
            return Some(ExprId::ZERO);
        };
        return apply_leading_term(arena, var, c, e, log_sym, true, depth);
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RatOrder {
    Faster,
    Slower,
    Same,
}

/// Growth comparison of two positive growing exponents at `+oo`.
///
/// Returns the comparison class and the limit value of `numerator/denominator`
/// (used to recover the exact rational class exponent).
fn ratio_limit(
    arena: &Arena,
    numerator: ExprId,
    denominator: ExprId,
    var: SymbolId,
    depth: usize,
) -> Option<(RatOrder, ExprId)> {
    let inv = util::build_pow(
        arena,
        RegionKind::Base,
        denominator,
        arena.int(RegionKind::Base, -1),
    );
    let ratio = arena.mul(RegionKind::Base, &[numerator, inv]);
    // `(a + b) * c` hides independent extended limits (`x/x + e^-x/x`).
    // Distributing is a pure algebraic rewrite and keeps the direct
    // extended-real evaluator applicable to the decaying terms.
    let expanded = zym_rules::expand(arena, ratio);
    let p = arena.const_in_region(RegionKind::Base, ConstId::Infinity);
    let value = limit_local(arena, expanded, var, p, Direction::Right, depth + 1)?;
    if value == p {
        return Some((RatOrder::Faster, value));
    }
    if util::infinity_sign(arena, value) == Some(-1) {
        return Some((RatOrder::Slower, value));
    }
    match util::rational(arena, value) {
        Some((0, _)) => Some((RatOrder::Slower, value)),
        Some(_) => Some((RatOrder::Same, value)),
        None => None,
    }
}

/// Growth comparison in either direction, memoised for one mrv pass.
///
/// `ratio_limit` distributes products but cannot always evaluate a ratio whose
/// denominator is a sum with a decaying exponential (`x/(x+e^-x)`); the
/// reciprocal direction (`(x+e^-x)/x`) is directly evaluable, so a failed
/// comparison is retried inverted.
fn growth_compare(
    arena: &Arena,
    numerator: ExprId,
    denominator: ExprId,
    var: SymbolId,
    depth: usize,
    memo: &mut FxHashMap<(ExprId, ExprId), (RatOrder, ExprId)>,
) -> Option<(RatOrder, ExprId)> {
    if let Some(&hit) = memo.get(&(numerator, denominator)) {
        return Some(hit);
    }
    let invert = |order: RatOrder, value: ExprId| {
        let flipped = match order {
            RatOrder::Faster => RatOrder::Slower,
            RatOrder::Slower => RatOrder::Faster,
            RatOrder::Same => RatOrder::Same,
        };
        let inv = util::build_pow(
            arena,
            RegionKind::Base,
            value,
            arena.int(RegionKind::Base, -1),
        );
        (flipped, zym_rules::simplify_fast(arena, inv))
    };
    // Prefer the simpler expression as the denominator: `(x + e^-x)/x` is a
    // direct extended-real evaluation, while `x/(x + e^-x)` needs mrv.
    let out = if arena.count_ops(denominator) > arena.count_ops(numerator) {
        let (order, value) = ratio_limit(arena, denominator, numerator, var, depth)?;
        invert(order, value)
    } else if let Some(hit) = ratio_limit(arena, numerator, denominator, var, depth) {
        hit
    } else {
        let (order, value) = ratio_limit(arena, denominator, numerator, var, depth)?;
        invert(order, value)
    };
    memo.insert((numerator, denominator), out);
    Some(out)
}

// ----------------------------------------------------------------------
// Leading-term rules
// ----------------------------------------------------------------------

fn apply_leading_term(
    arena: &Arena,
    var: SymbolId,
    coeff: ExprId,
    exp: Coeff8,
    log_sym: SymbolId,
    at_infinity: bool,
    depth: usize,
) -> Option<ExprId> {
    let big = &arena.base_big;
    let (m, q) = series::log_decompose(arena, coeff, log_sym)?;
    let sign_of_exp = exp.cmp_content(Coeff8::ZERO, big);
    if sign_of_exp == std::cmp::Ordering::Greater {
        return Some(ExprId::ZERO);
    }
    if sign_of_exp == std::cmp::Ordering::Less {
        let s = sign_any(arena, var, q, at_infinity, depth)?;
        return Some(inf(arena, if m % 2 == 0 { s } else { -s }));
    }
    // exp == 0
    if m == 0 {
        if at_infinity {
            let p = arena.const_in_region(RegionKind::Base, ConstId::Infinity);
            return limit_local(arena, q, var, p, Direction::Right, depth + 1);
        }
        return Some(util::fold_exact_values(arena, q));
    }
    if m < 0 {
        return Some(ExprId::ZERO);
    }
    let s = sign_any(arena, var, q, at_infinity, depth)?;
    Some(inf(arena, if m % 2 == 0 { s } else { -s }))
}

fn sign_any(
    arena: &Arena,
    var: SymbolId,
    expr: ExprId,
    at_infinity: bool,
    depth: usize,
) -> Option<i8> {
    if at_infinity {
        return sign_at_infinity(arena, var, expr, depth);
    }
    sign_of(arena, expr)
}

/// Sign of a value expression (no variable dependence).
fn sign_of(arena: &Arena, expr: ExprId) -> Option<i8> {
    if let Some((n, _)) = util::rational(arena, expr) {
        return Some(if n > 0 {
            1
        } else if n < 0 {
            -1
        } else {
            0
        });
    }
    if let Some(s) = util::infinity_sign(arena, expr) {
        return Some(s);
    }
    match arena.const_id(expr) {
        Some(ConstId::E) | Some(ConstId::Pi) => return Some(1),
        _ => {}
    }
    match arena.fun_kind(expr) {
        Some(FunKind::Exp) | Some(FunKind::Cosh) => return Some(1),
        Some(FunKind::Sqrt) => {
            let ch = arena.children_of(expr);
            if ch.len() == 1 {
                return match sign_of(arena, ch[0])? {
                    1 => Some(1),
                    0 => Some(0),
                    _ => None,
                };
            }
        }
        _ => {}
    }
    if arena.op(expr) == Op::Mul {
        let mut sign = 1i8;
        for &f in arena.children_of(expr) {
            let s = sign_of(arena, f)?;
            if s == 0 {
                return Some(0);
            }
            sign *= s;
        }
        return Some(sign);
    }
    if arena.op(expr) == Op::Pow {
        let ch = arena.children_of(expr);
        if ch.len() == 2 {
            if let (Some(base), Some((n, d))) =
                (sign_of(arena, ch[0]), util::rational(arena, ch[1]))
            {
                if base > 0 {
                    return Some(1);
                }
                if d == 1 {
                    return Some(if n % 2 == 0 { 1 } else { base });
                }
            }
        }
    }
    if arena.ask(expr, zym_core::Predicate::Positive).is_true() {
        return Some(1);
    }
    if arena.ask(expr, zym_core::Predicate::Negative).is_true() {
        return Some(-1);
    }
    None
}

/// Sign of `expr` for large positive `var`.
fn sign_at_infinity(arena: &Arena, var: SymbolId, expr: ExprId, depth: usize) -> Option<i8> {
    if depth > MAX_DEPTH {
        return None;
    }
    if util::free_of(arena, expr, var) {
        return sign_of(arena, expr);
    }
    match arena.op(expr) {
        Op::Sym => Some(1),
        Op::Mul => {
            let mut sign = 1i8;
            for &f in arena.children_of(expr) {
                let s = sign_at_infinity(arena, var, f, depth + 1)?;
                if s == 0 {
                    return None;
                }
                sign *= s;
            }
            Some(sign)
        }
        Op::Pow => {
            let ch = arena.children_of(expr);
            if ch.len() != 2 {
                return None;
            }
            let base_sign = sign_at_infinity(arena, var, ch[0], depth + 1)?;
            let (n, d) = util::rational(arena, ch[1])?;
            if d == 1 {
                if base_sign >= 0 {
                    Some(1)
                } else {
                    Some(if (n & 1) != 0 { -1 } else { 1 })
                }
            } else if base_sign > 0 {
                Some(1)
            } else {
                None
            }
        }
        Op::Fun => match arena.fun_kind(expr) {
            Some(FunKind::Exp) => Some(1),
            Some(FunKind::Abs) => Some(1),
            Some(FunKind::Sqrt) => Some(1),
            Some(FunKind::Cosh) => Some(1),
            Some(FunKind::Atan) => {
                sign_at_infinity(arena, var, arena.children_of(expr)[0], depth + 1)
            }
            Some(FunKind::Sinh | FunKind::Tanh) => {
                sign_at_infinity(arena, var, arena.children_of(expr)[0], depth + 1)
            }
            _ => limit_sign(arena, var, expr, depth),
        },
        Op::Add => {
            let mut sign: Option<i8> = None;
            for &c in arena.children_of(expr) {
                let s = sign_at_infinity(arena, var, c, depth + 1)?;
                if s == 0 {
                    return None;
                }
                match sign {
                    None => sign = Some(s),
                    Some(prev) if prev == s => {}
                    Some(_) => return limit_sign(arena, var, expr, depth),
                }
            }
            sign
        }
        _ => limit_sign(arena, var, expr, depth),
    }
}

fn limit_sign(arena: &Arena, var: SymbolId, expr: ExprId, depth: usize) -> Option<i8> {
    let p = arena.const_in_region(RegionKind::Base, ConstId::Infinity);
    let v = limit_local(arena, expr, var, p, Direction::Right, depth + 1)?;
    if let Some(s) = util::infinity_sign(arena, v) {
        return Some(s);
    }
    sign_of(arena, v).filter(|&s| s != 0)
}

// ----------------------------------------------------------------------
// Extended-real evaluator
// ----------------------------------------------------------------------

/// Evaluates `expr` with `var` replaced by the extended value `point`.
fn fold_val(arena: &Arena, expr: ExprId, var: SymbolId, point: Val, side: i8) -> Val {
    if let Some(s) = util::infinity_sign(arena, expr) {
        return if s > 0 { Val::PosInf } else { Val::NegInf };
    }
    if util::is_nan(arena, expr) {
        return Val::Indet;
    }
    let mut memo: FxHashMap<ExprId, Val> = FxHashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    let mut children_vals: Vec<Val> = Vec::new();
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let val = if let Some(s) = util::infinity_sign(arena, id) {
            if s > 0 {
                Val::PosInf
            } else {
                Val::NegInf
            }
        } else if util::is_nan(arena, id) {
            Val::Indet
        } else {
            match node.op() {
                Op::Zero | Op::Int | Op::Rat => Val::Fin(id),
                Op::Sym => {
                    if node.payload == var.0 {
                        point
                    } else {
                        Val::Fin(id)
                    }
                }
                Op::Add | Op::Mul | Op::Pow | Op::Fun | Op::Ext => {
                    children_vals.clear();
                    let mut any_extended = false;
                    for &c in children {
                        let v = memo.get(&c).copied().unwrap_or(Val::Fin(c));
                        if !matches!(v, Val::Fin(_)) {
                            any_extended = true;
                        }
                        children_vals.push(v);
                    }
                    if node.op() == Op::Ext && !any_extended {
                        Val::Fin(id)
                    } else if !any_extended && node.op() != Op::Pow && node.op() != Op::Fun {
                        let folded_children: Vec<ExprId> = children_vals
                            .iter()
                            .map(|v| match v {
                                Val::Fin(e) => *e,
                                _ => ExprId::ZERO,
                            })
                            .collect();
                        let rebuilt =
                            zym_rules::rebuild_node(arena, RegionKind::Base, id, &folded_children);
                        let folded = zym_rules::simplify_fast(arena, rebuilt);
                        if util::is_nan(arena, folded) {
                            Val::Indet
                        } else {
                            Val::Fin(folded)
                        }
                    } else {
                        // Powers must go through the extended rules: the
                        // canonical rebuild refuses `0^non-positive`, and a
                        // refused rebuild would leak the variable into a
                        // supposedly finite value.
                        apply_extended(arena, node.op(), id, &children_vals, side)
                    }
                }
            }
        };
        // At infinity, `Val::Fin(expr)` is only a value if the variable was
        // eliminated. A custom function or opaque extension folds to itself,
        // which would leak `x` into a supposedly finite limit.
        let val = match val {
            Val::Fin(e)
                if matches!(point, Val::PosInf | Val::NegInf)
                    && zym_rules::depends_on(arena, e, var) =>
            {
                Val::Indet
            }
            other => other,
        };
        memo.insert(id, val);
    }
    memo.get(&expr).copied().unwrap_or(Val::Indet)
}

fn apply_extended(arena: &Arena, op: Op, id: ExprId, vals: &[Val], side: i8) -> Val {
    match op {
        Op::Add => {
            let mut pos = false;
            let mut neg = false;
            let mut finite: Vec<ExprId> = Vec::new();
            for v in vals {
                match v {
                    Val::Fin(e) => finite.push(*e),
                    Val::PosInf => pos = true,
                    Val::NegInf => neg = true,
                    Val::Indet => return Val::Indet,
                }
            }
            if pos && neg {
                return Val::Indet;
            }
            if pos {
                return Val::PosInf;
            }
            if neg {
                return Val::NegInf;
            }
            Val::Fin(arena.add(RegionKind::Base, &finite))
        }
        Op::Mul => {
            let mut inf_sign = 1i8;
            let mut inf_count = 0usize;
            let mut finite: Vec<ExprId> = Vec::new();
            let mut zero = false;
            for v in vals {
                match v {
                    Val::Fin(e) => {
                        if util::is_numeric_zero(arena, *e) {
                            zero = true;
                        }
                        finite.push(*e);
                    }
                    Val::PosInf => inf_count += 1,
                    Val::NegInf => {
                        inf_count += 1;
                        inf_sign = -inf_sign;
                    }
                    Val::Indet => return Val::Indet,
                }
            }
            if inf_count == 0 {
                return Val::Fin(arena.mul(RegionKind::Base, &finite));
            }
            if zero {
                return Val::Indet;
            }
            for &f in &finite {
                match sign_of(arena, f) {
                    Some(0) => return Val::Indet,
                    Some(s) => inf_sign *= s,
                    None => return Val::Indet,
                }
            }
            if inf_sign >= 0 {
                Val::PosInf
            } else {
                Val::NegInf
            }
        }
        Op::Pow => {
            if vals.len() != 2 {
                return Val::Indet;
            }
            let (base, expv) = (vals[0], vals[1]);
            match (base, expv) {
                (Val::Indet, _) | (_, Val::Indet) => Val::Indet,
                (Val::Fin(b), Val::Fin(e)) => {
                    if util::is_numeric_zero(arena, b) {
                        if let Some((n, d)) = util::rational(arena, e) {
                            if n == 0 {
                                return Val::Indet;
                            }
                            if n < 0 {
                                if d != 1 {
                                    return Val::Indet;
                                }
                                let odd = (n & 1) != 0;
                                return if side >= 0 || !odd {
                                    Val::PosInf
                                } else {
                                    Val::NegInf
                                };
                            }
                        }
                    }
                    let out = util::build_pow(arena, RegionKind::Base, b, e);
                    if util::is_nan(arena, out) {
                        Val::Indet
                    } else {
                        Val::Fin(zym_rules::simplify_fast(arena, out))
                    }
                }
                (Val::Fin(b), Val::PosInf) => match util::rational(arena, b) {
                    Some((1, 1)) => Val::Indet,
                    Some((n, d)) if n > 0 && d > 0 && n > d => Val::PosInf,
                    Some((n, d)) if n > 0 && d > 0 && n < d => Val::Fin(ExprId::ZERO),
                    // `(-1/2)^k` decays in magnitude, including a negative
                    // real base with |b| < 1.
                    Some((n, d)) if n < 0 && d > 0 && -n < d => Val::Fin(ExprId::ZERO),
                    Some((n, _)) if n == 0 => Val::Fin(ExprId::ZERO),
                    _ => Val::Indet,
                },
                (Val::Fin(b), Val::NegInf) => match util::rational(arena, b) {
                    Some((1, 1)) => Val::Indet,
                    Some((n, d)) if n > 0 && d > 0 && n > d => Val::Fin(ExprId::ZERO),
                    Some((n, d)) if n > 0 && d > 0 && n < d => Val::PosInf,
                    Some((n, _)) if n == 0 => Val::Indet,
                    _ => Val::Indet,
                },
                (Val::PosInf, Val::Fin(e)) => match util::rational(arena, e) {
                    Some((n, _)) => {
                        if n > 0 {
                            Val::PosInf
                        } else if n < 0 {
                            Val::Fin(ExprId::ZERO)
                        } else {
                            Val::Indet
                        }
                    }
                    None => match arena.ask(e, zym_core::Predicate::Positive) {
                        zym_core::Tri::True => Val::PosInf,
                        zym_core::Tri::False => Val::Fin(ExprId::ZERO),
                        zym_core::Tri::Unknown => Val::Indet,
                    },
                },
                (Val::NegInf, Val::Fin(e)) => match util::rational(arena, e) {
                    Some((n, d)) => {
                        if n > 0 {
                            if d == 1 && (n & 1) != 0 {
                                Val::NegInf
                            } else {
                                Val::PosInf
                            }
                        } else if n < 0 {
                            Val::Fin(ExprId::ZERO)
                        } else {
                            Val::Indet
                        }
                    }
                    None => Val::Indet,
                },
                (Val::PosInf, Val::PosInf) => Val::PosInf,
                (Val::PosInf, Val::NegInf) => Val::Fin(ExprId::ZERO),
                (Val::NegInf, Val::PosInf) => Val::PosInf,
                (Val::NegInf, Val::NegInf) => Val::Fin(ExprId::ZERO),
            }
        }
        Op::Fun => {
            let Some(kind) = arena.fun_kind(id) else {
                return Val::Fin(id);
            };
            if vals.len() != 1 {
                return Val::Fin(id);
            }
            let arg = vals[0];
            match (kind, arg) {
                (_, Val::Indet) => Val::Indet,
                (FunKind::Exp, Val::PosInf) => Val::PosInf,
                (FunKind::Exp, Val::NegInf) => Val::Fin(ExprId::ZERO),
                (FunKind::Log, Val::PosInf) => Val::PosInf,
                (FunKind::Log, Val::NegInf) => Val::Indet,
                (FunKind::Log, Val::Fin(e)) => {
                    if util::is_numeric_zero(arena, e) {
                        if side >= 0 {
                            Val::NegInf
                        } else {
                            Val::Indet
                        }
                    } else {
                        match sign_of(arena, e) {
                            Some(1) => {
                                let l = arena.fun(RegionKind::Base, FunKind::Log, &[e]);
                                Val::Fin(zym_rules::simplify_fast(arena, l))
                            }
                            _ => Val::Indet,
                        }
                    }
                }
                (FunKind::Sqrt, Val::PosInf) => Val::PosInf,
                (FunKind::Sqrt, Val::NegInf) => Val::Indet,
                (FunKind::Sqrt, Val::Fin(e)) => match sign_of(arena, e) {
                    Some(1) => {
                        let l = arena.fun(RegionKind::Base, FunKind::Sqrt, &[e]);
                        Val::Fin(zym_rules::simplify_fast(arena, l))
                    }
                    Some(0) => Val::Fin(ExprId::ZERO),
                    _ => Val::Indet,
                },
                (FunKind::Abs, Val::PosInf) | (FunKind::Abs, Val::NegInf) => Val::PosInf,
                (FunKind::Abs, Val::Fin(e)) => {
                    let l = arena.fun(RegionKind::Base, FunKind::Abs, &[e]);
                    Val::Fin(zym_rules::simplify_fast(arena, l))
                }
                (FunKind::Atan, Val::PosInf) => {
                    let half = arena.rat(RegionKind::Base, 1, 2);
                    Val::Fin(arena.mul(RegionKind::Base, &[half, arena.pi()]))
                }
                (FunKind::Atan, Val::NegInf) => {
                    let half = arena.rat(RegionKind::Base, 1, 2);
                    Val::Fin(arena.neg(
                        RegionKind::Base,
                        arena.mul(RegionKind::Base, &[half, arena.pi()]),
                    ))
                }
                (FunKind::Atan, Val::Fin(e)) => {
                    let l = arena.fun(RegionKind::Base, FunKind::Atan, &[e]);
                    Val::Fin(zym_rules::simplify_fast(arena, l))
                }
                (FunKind::Sinh, Val::PosInf) => Val::PosInf,
                (FunKind::Sinh, Val::NegInf) => Val::NegInf,
                (FunKind::Cosh, Val::PosInf) | (FunKind::Cosh, Val::NegInf) => Val::PosInf,
                (FunKind::Tanh, Val::PosInf) => Val::Fin(ExprId::ONE),
                (FunKind::Tanh, Val::NegInf) => Val::Fin(arena.int(RegionKind::Base, -1)),
                (FunKind::Sin | FunKind::Cos, Val::PosInf | Val::NegInf) => Val::Indet,
                (FunKind::Tan | FunKind::Sec, Val::PosInf | Val::NegInf) => Val::Indet,
                (FunKind::Cot | FunKind::Csc, Val::PosInf | Val::NegInf) => Val::Indet,
                (FunKind::Asin, Val::PosInf | Val::NegInf) => Val::Indet,
                (kind, Val::Fin(e)) => {
                    // Reject points where the function has a pole.
                    let pole_probe = match kind {
                        FunKind::Tan | FunKind::Sec => Some(FunKind::Cos),
                        FunKind::Cot | FunKind::Csc => Some(FunKind::Sin),
                        _ => None,
                    };
                    if let Some(probe) = pole_probe {
                        let pv = arena.fun(RegionKind::Base, probe, &[e]);
                        let pv = zym_rules::simplify_fast(arena, pv);
                        if util::is_numeric_zero(arena, pv) {
                            return Val::Indet;
                        }
                    }
                    let l = arena.fun(RegionKind::Base, kind, &[e]);
                    let folded = zym_rules::simplify_fast(arena, l);
                    if util::is_nan(arena, folded) {
                        Val::Indet
                    } else {
                        Val::Fin(folded)
                    }
                }
            }
        }
        Op::Ext => {
            if arena.ext_of(id).map(|e| e.kind) == Some(ExtKind::Order) {
                return Val::Indet;
            }
            Val::Fin(id)
        }
        _ => Val::Fin(id),
    }
}

// ----------------------------------------------------------------------
// L'Hôpital
// ----------------------------------------------------------------------

fn lhopital(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    side: i8,
    depth: usize,
) -> Option<ExprId> {
    if depth > MAX_DEPTH {
        return None;
    }
    let (_num0, den0) = util::split_fraction(arena, expr);
    if util::is_numeric_one(arena, den0) {
        return None;
    }
    let mut current = expr;
    for _ in 0..MAX_LHOPITAL {
        let (num, den) = util::split_fraction(arena, current);
        let nv = limit_finite(arena, num, var, point, side, depth + 1)?;
        let dv = limit_finite(arena, den, var, point, side, depth + 1)?;
        let n_zero = util::is_numeric_zero(arena, nv);
        let d_zero = util::is_numeric_zero(arena, dv);
        let n_inf = util::infinity_sign(arena, nv).is_some();
        let d_inf = util::infinity_sign(arena, dv).is_some();
        if !((n_zero && d_zero) || (n_inf && d_inf)) {
            if d_zero {
                return None;
            }
            let inv = util::build_pow(arena, RegionKind::Base, dv, arena.int(RegionKind::Base, -1));
            let out = arena.mul(RegionKind::Base, &[nv, inv]);
            return Some(zym_rules::simplify_fast(arena, out));
        }
        let dn = zym_rules::diff(arena, num, var);
        let dd = zym_rules::diff(arena, den, var);
        if dd == den && dn == num {
            return None;
        }
        current = arena.mul(
            RegionKind::Base,
            &[
                dn,
                util::build_pow(arena, RegionKind::Base, dd, arena.int(RegionKind::Base, -1)),
            ],
        );
        if let Some(v) = limit_finite(arena, current, var, point, side, depth + 1) {
            return Some(v);
        }
    }
    None
}

/// Public-in-crate: evaluates a finite one-sided limit inside the private
/// arena (no extra copy round-trip).
pub(crate) fn limit_value(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
) -> Option<ExprId> {
    let _budget = WorkBudget::enter();
    limit_local(arena, expr, var, point, dir, 0)
}

/// Exact value of `expr` at a finite point, when it is determinate and
/// finite.
pub(crate) fn eval_at_point(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
) -> Option<ExprId> {
    let v = fold_val(arena, expr, var, Val::Fin(point), 1).into_expr(arena)?;
    if util::infinity_sign(arena, v).is_some() || util::is_nan(arena, v) {
        return None;
    }
    Some(v)
}
