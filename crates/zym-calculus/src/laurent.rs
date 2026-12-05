//! Structural Laurent expansion of rational functions.
//!
//! A rational function `N / D` whose numerator and denominator are Laurent
//! polynomials in the expansion variable has an exact Laurent expansion at
//! zero and at infinity. This module extracts that expansion from the
//! hash-consed DAG directly:
//!
//! * a single `contains_var` post-order scan makes every constant subtree an
//!   `O(1)` stop;
//! * a structural `(min_exp, max_exp)` pass bounds the exponents without
//!   expanding anything;
//! * only the exponent window that the requested order can observe is
//!   collected, one `arena.add` per surviving exponent;
//! * leading coefficients are certified with
//!   [`zym_rules::is_zero_algebraic_probe`], so a hidden cancellation advances
//!   to the next exponent instead of producing a false valuation.
//!
//! Everything is built in the caller's scratch region; the public callers
//! promote only the surviving coefficients to the base region.

use zym_core::{Arena, Coeff8, ExprId, FeatFlags, Op, RegionKind, SymbolId};
use zym_rules::fxhash::FxHashMap;

use crate::util;

/// Above this many repeated squarings a non-monomial power is left to the
/// general series engine.
const MAX_POWER: u32 = 64;
/// Exponents collected per leading-term attempt. One bucket keeps a hidden
/// zero cheap to step over without materialising the whole lower window.
const LEADING_GUARD: i64 = 1;
/// A cross-multiplied numerator/denominator pair larger than this is left to
/// the general engine rather than risking an expansion blow-up.
const MAX_QUOTIENT_OPS: u32 = 200_000;
/// Largest flat-term buffer kept in the thread-local pool.
const FLAT_TERM_CAP: usize = 1 << 16;
/// Largest bounds map kept in the thread-local pool.
const BOUND_MAP_CAP: usize = 1 << 17;
/// Largest fused-bound traversal stack kept in the thread-local pool.
const BOUND_STACK_CAP: usize = 1 << 17;

/// Env-gated stage trace (`ZYM_LAURENT_TRACE=1`).
///
/// Disabled tracing costs one `Instant::now` pair per stage, which is
/// negligible next to a DAG scan and keeps the release binary free of
/// formatting work unless the variable is set.
pub(crate) struct StageTrace {
    what: &'static str,
    start: Option<std::time::Instant>,
}

impl StageTrace {
    #[inline]
    pub(crate) fn new(what: &'static str, enabled: bool) -> Self {
        Self {
            what,
            start: enabled.then(std::time::Instant::now),
        }
    }
}

impl Drop for StageTrace {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            eprintln!(
                "[laurent] {:<22} {:>9.1} us",
                self.what,
                start.elapsed().as_secs_f64() * 1e6
            );
        }
    }
}

thread_local! {
    static TRACE_ENABLED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether stage tracing is on. The environment is read once per thread; a
/// per-series-call lookup would cost more than some of the stages themselves.
#[inline]
pub(crate) fn trace_enabled() -> bool {
    TRACE_ENABLED.with(|cell| match cell.get() {
        Some(value) => value,
        None => {
            let value = std::env::var_os("ZYM_LAURENT_TRACE").is_some();
            cell.set(Some(value));
            value
        }
    })
}

/// Structural facts about one subtree: whether it mentions the expansion
/// variable and, when it is an integer Laurent polynomial, its exponent
/// bounds.
#[derive(Clone, Copy)]
pub(crate) struct NodeBound {
    /// `None` when the subtree is not an integer Laurent polynomial.
    pub(crate) exp: Option<(i64, i64)>,
    pub(crate) has_var: bool,
}

/// Per-call memo for [`fused_bounds`].
///
/// Leaf nodes are deliberately not stored: `Int`, `Rat`, `Zero` and `Sym`
/// bounds are computed inline in a couple of instructions, so the map only
/// holds compound nodes (`Add`, `Mul`, `Pow`, `Fun`, `Ext`).
pub(crate) struct BoundMemo {
    map: FxHashMap<ExprId, NodeBound>,
    var: SymbolId,
}

thread_local! {
    static BOUNDS_POOL: std::cell::RefCell<Option<FxHashMap<ExprId, NodeBound>>> =
        const { std::cell::RefCell::new(None) };
}

impl Drop for BoundMemo {
    fn drop(&mut self) {
        let mut map = std::mem::take(&mut self.map);
        map.clear();
        if map.capacity() <= BOUND_MAP_CAP {
            BOUNDS_POOL.with(|cell| *cell.borrow_mut() = Some(map));
        }
    }
}

impl BoundMemo {
    #[inline]
    pub(crate) fn contains(&self, arena: &Arena, id: ExprId) -> bool {
        match self.map.get(&id) {
            Some(bound) => bound.has_var,
            None => inline_leaf_bound(arena, id, self.var).is_some_and(|bound| bound.has_var),
        }
    }

    #[inline]
    pub(crate) fn exp_bounds(&self, arena: &Arena, id: ExprId) -> Option<(i64, i64)> {
        match self.map.get(&id) {
            Some(bound) => bound.exp,
            None => inline_leaf_bound(arena, id, self.var).and_then(|bound| bound.exp),
        }
    }
}

/// Bound of a leaf node, computed without touching the memo.
///
/// `Pow(Sym, int)` is part of this set: `x^3` and `R1^2` never enter the
/// bound map, their exponent bounds fall out of the base symbol and the
/// integer literal in a couple of instructions.
#[inline]
fn inline_leaf_bound(arena: &Arena, id: ExprId, var: SymbolId) -> Option<NodeBound> {
    match arena.op(id) {
        Op::Zero | Op::Int | Op::Rat => Some(NodeBound {
            exp: Some((0, 0)),
            has_var: false,
        }),
        Op::Sym => {
            let is_var = arena.node(id).payload == var.0;
            Some(NodeBound {
                exp: Some(if is_var { (1, 1) } else { (0, 0) }),
                has_var: is_var,
            })
        }
        Op::Pow => {
            let children = arena.children_of(id);
            if children.len() != 2 || arena.op(children[0]) != Op::Sym {
                return None;
            }
            let exponent = int_leaf(arena, children[1])?;
            let is_var = arena.node(children[0]).payload == var.0;
            Some(NodeBound {
                exp: Some(if is_var { (exponent, exponent) } else { (0, 0) }),
                has_var: is_var,
            })
        }
        _ => None,
    }
}

/// One frame of the fused-bound post-order walk.
#[derive(Clone, Copy)]
enum BoundFrame {
    Visit(ExprId),
    Finish(ExprId),
}

thread_local! {
    static BOUND_STACK: std::cell::RefCell<Vec<BoundFrame>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Reusable traversal stack for [`fused_bounds`].
struct BoundStack(Vec<BoundFrame>);

impl BoundStack {
    fn take() -> Self {
        Self(BOUND_STACK.with(|cell| std::mem::take(&mut *cell.borrow_mut())))
    }
}

impl std::ops::Deref for BoundStack {
    type Target = Vec<BoundFrame>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for BoundStack {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for BoundStack {
    fn drop(&mut self) {
        let stack = std::mem::take(&mut self.0);
        if stack.capacity() <= BOUND_STACK_CAP {
            BOUND_STACK.with(|cell| *cell.borrow_mut() = stack);
        }
    }
}

/// One explicit-stack post-order pass producing both the `has_var` flags and
/// the `(min_exp, max_exp)` bounds.
///
/// `has_var` and the bounds used to be two separate DAG walks; fusing them
/// halves the traversal cost of the generic (non-flat) path.
pub(crate) fn fused_bounds(arena: &Arena, root: ExprId, var: SymbolId) -> BoundMemo {
    let mut map = BOUNDS_POOL
        .with(|cell| cell.borrow_mut().take())
        .unwrap_or_default();
    map.clear();
    let mut stack = BoundStack::take();
    stack.clear();
    stack.push(BoundFrame::Visit(root));
    while let Some(frame) = stack.pop() {
        match frame {
            BoundFrame::Visit(id) => {
                if map.contains_key(&id) || inline_leaf_bound(arena, id, var).is_some() {
                    continue;
                }
                stack.push(BoundFrame::Finish(id));
                for &child in arena.children_of(id).iter().rev() {
                    if !map.contains_key(&child) && inline_leaf_bound(arena, child, var).is_none() {
                        stack.push(BoundFrame::Visit(child));
                    }
                }
            }
            BoundFrame::Finish(id) => {
                if map.contains_key(&id) {
                    continue;
                }
                if let Some(bound) = bound_of_node(arena, id, var, &map) {
                    map.insert(id, bound);
                }
            }
        }
    }
    BoundMemo { map, var }
}

fn child_bound(
    arena: &Arena,
    id: ExprId,
    var: SymbolId,
    map: &FxHashMap<ExprId, NodeBound>,
) -> Option<NodeBound> {
    map.get(&id)
        .copied()
        .or_else(|| inline_leaf_bound(arena, id, var))
}

fn bound_of_node(
    arena: &Arena,
    id: ExprId,
    var: SymbolId,
    map: &FxHashMap<ExprId, NodeBound>,
) -> Option<NodeBound> {
    let children = arena.children_of(id);
    let mut has_var = false;
    for &child in children {
        has_var |= child_bound(arena, child, var, map)?.has_var;
    }
    if children.is_empty() {
        return inline_leaf_bound(arena, id, var);
    }
    if !has_var {
        return Some(NodeBound {
            exp: Some((0, 0)),
            has_var: false,
        });
    }
    let op = arena.op(id);
    let exp = match op {
        Op::Add => {
            let mut min = i64::MAX;
            let mut max = i64::MIN;
            for &child in children {
                let (lo, hi) = child_bound(arena, child, var, map)?.exp?;
                min = min.min(lo);
                max = max.max(hi);
            }
            if min > max {
                Some((0, 0))
            } else {
                Some((min, max))
            }
        }
        Op::Mul => {
            let mut min = 0i64;
            let mut max = 0i64;
            for &child in children {
                let (lo, hi) = child_bound(arena, child, var, map)?.exp?;
                min = min.checked_add(lo)?;
                max = max.checked_add(hi)?;
            }
            Some((min, max))
        }
        Op::Pow => {
            if children.len() != 2 {
                return Some(NodeBound { exp: None, has_var });
            }
            let base = child_bound(arena, children[0], var, map)?;
            let exponent = util::rational(arena, children[1])?;
            if exponent.1 != 1 {
                return Some(NodeBound { exp: None, has_var });
            }
            let exponent = i64::try_from(exponent.0).ok()?;
            let (lo, hi) = match base.exp {
                Some(bounds) => bounds,
                None => return Some(NodeBound { exp: None, has_var }),
            };
            if exponent >= 0 {
                Some((lo.checked_mul(exponent)?, hi.checked_mul(exponent)?))
            } else if lo == hi {
                Some((lo.checked_mul(exponent)?, hi.checked_mul(exponent)?))
            } else {
                None
            }
        }
        _ => None,
    };
    Some(NodeBound { exp, has_var })
}

// ----------------------------------------------------------------------
// Single-pass flat-Add monomial streaming
// ----------------------------------------------------------------------
//
// An expanded denominator is a canonical `Add` whose terms are plain products
// of symbols, numbers and one power of the expansion variable. Classifying
// those terms directly (one pass, no hash maps) replaces the generic
// `fused_bounds` + `collect` machinery for exactly the shape the circuit
// solver produces.

/// One additive term classified as a Laurent monomial in the expansion
/// variable.
#[derive(Clone, Copy)]
struct FlatTerm {
    term: ExprId,
    /// Exponent of `var` in the term (never sign-adjusted).
    exp: i64,
    /// `-2`: constant in `var`; `-1`: the whole term is `var^k`; `>= 0`:
    /// index of the `var`/`var^k` factor inside the canonical `Mul`.
    var_idx: i32,
}

/// Reusable flat-term buffer: an expanded denominator has thousands of
/// terms, and the allocation would otherwise repeat on every call.
struct FlatTermBuf(Vec<FlatTerm>);

impl FlatTermBuf {
    fn take() -> Self {
        Self(
            FLAT_TERMS
                .with(|cell| cell.borrow_mut().pop())
                .unwrap_or_default(),
        )
    }
}

impl std::ops::Deref for FlatTermBuf {
    type Target = Vec<FlatTerm>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for FlatTermBuf {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for FlatTermBuf {
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.0);
        // Do not pin an unusually large buffer forever.
        if buffer.capacity() <= FLAT_TERM_CAP {
            FLAT_TERMS.with(|cell| {
                let mut pool = cell.borrow_mut();
                if pool.len() < FLAT_TERM_POOL_MAX {
                    pool.push(buffer);
                }
            });
        }
    }
}

thread_local! {
    static FLAT_TERMS: std::cell::RefCell<Vec<Vec<FlatTerm>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Maximum number of flat-term buffers kept in the thread-local pool.
const FLAT_TERM_POOL_MAX: usize = 4;

/// A polynomial (or Laurent polynomial) whose terms are all flat monomials.
struct FlatPoly {
    terms: FlatTermBuf,
    min: i64,
    max: i64,
}

/// An integer leaf's value, when the node is one.
fn int_leaf(arena: &Arena, id: ExprId) -> Option<i64> {
    if arena.op(id) != Op::Int {
        return None;
    }
    let coefficient = arena.coeff_of(id)?;
    coefficient.to_i64(arena.big_of_coeff(coefficient))
}

thread_local! {
    static EXPR_VECS: std::cell::RefCell<Vec<Vec<ExprId>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Largest temporary `ExprId` vector retained by the thread-local pool.
const EXPR_VEC_CAP: usize = 1 << 16;
/// Maximum number of temporary vectors retained.
const EXPR_VEC_POOL_MAX: usize = 12;

/// A pooled scratch vector of expression ids.
struct ExprVec(Vec<ExprId>);

impl ExprVec {
    fn take() -> Self {
        Self(
            EXPR_VECS
                .with(|cell| cell.borrow_mut().pop())
                .unwrap_or_default(),
        )
    }
}

impl std::ops::Deref for ExprVec {
    type Target = Vec<ExprId>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for ExprVec {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Drop for ExprVec {
    fn drop(&mut self) {
        let buffer = std::mem::take(&mut self.0);
        if buffer.capacity() <= EXPR_VEC_CAP {
            EXPR_VECS.with(|cell| {
                let mut pool = cell.borrow_mut();
                if pool.len() < EXPR_VEC_POOL_MAX {
                    pool.push(buffer);
                }
            });
        }
    }
}

#[inline]
fn is_non_var_leaf(arena: &Arena, id: ExprId, var: SymbolId) -> bool {
    match arena.op(id) {
        Op::Int | Op::Rat => true,
        Op::Sym => arena.node(id).payload != var.0,
        _ => false,
    }
}

/// Classifies one additive term, allocation-free and hash-free.
///
/// Returns `None` for a term with a compound `var`-dependent factor (a nested
/// `Add`, a function, a fractional power, ...), which is the signal to fall
/// back to the generic engine.
fn classify_flat_term(
    arena: &Arena,
    term: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<FlatTerm> {
    if arena.meta(term).feat_mask & FeatFlags::HAS_SYM == 0 {
        return Some(FlatTerm {
            term,
            exp: 0,
            var_idx: -2,
        });
    }
    match arena.op(term) {
        Op::Sym => Some(FlatTerm {
            term,
            exp: i64::from(arena.node(term).payload == var.0),
            var_idx: if arena.node(term).payload == var.0 {
                -1
            } else {
                -2
            },
        }),
        Op::Pow => {
            let children = arena.children_of(term);
            if children.len() != 2 {
                return None;
            }
            let base = children[0];
            if base == var_expr {
                let exponent = int_leaf(arena, children[1])?;
                return Some(FlatTerm {
                    term,
                    exp: exponent,
                    var_idx: -1,
                });
            }
            if is_non_var_leaf(arena, base, var) && int_leaf(arena, children[1]).is_some() {
                return Some(FlatTerm {
                    term,
                    exp: 0,
                    var_idx: -2,
                });
            }
            None
        }
        Op::Mul => {
            let mut exp = 0i64;
            let mut var_idx: i32 = -2;
            for (index, &child) in arena.children_of(term).iter().enumerate() {
                let child_exponent = if child == var_expr {
                    Some(1)
                } else {
                    match arena.op(child) {
                        Op::Sym => {
                            if arena.node(child).payload == var.0 {
                                Some(1)
                            } else {
                                None
                            }
                        }
                        Op::Pow => {
                            let factor_children = arena.children_of(child);
                            if factor_children.len() == 2 && factor_children[0] == var_expr {
                                Some(int_leaf(arena, factor_children[1])?)
                            } else if factor_children.len() == 2
                                && is_non_var_leaf(arena, factor_children[0], var)
                                && int_leaf(arena, factor_children[1]).is_some()
                            {
                                None
                            } else {
                                return None;
                            }
                        }
                        Op::Int | Op::Rat => None,
                        _ => return None,
                    }
                };
                let Some(power) = child_exponent else {
                    continue;
                };
                exp = exp.checked_add(power)?;
                if var_idx != -2 {
                    // A canonical product never repeats the variable; be safe.
                    return None;
                }
                var_idx = i32::try_from(index).ok()?;
            }
            Some(FlatTerm { term, exp, var_idx })
        }
        _ => None,
    }
}

/// Collects every term of a flat polynomial, with its exponent bounds.
fn flat_poly(arena: &Arena, expr: ExprId, var: SymbolId, var_expr: ExprId) -> Option<FlatPoly> {
    if arena.op(expr) == Op::Add {
        let children = arena.children_of(expr);
        let mut terms = FlatTermBuf::take();
        terms.clear();
        terms.reserve(children.len());
        let mut min = i64::MAX;
        let mut max = i64::MIN;
        for &child in children {
            let term = classify_flat_term(arena, child, var, var_expr)?;
            min = min.min(term.exp);
            max = max.max(term.exp);
            terms.push(term);
        }
        if terms.is_empty() {
            return None;
        }
        Some(FlatPoly { terms, min, max })
    } else {
        let term = classify_flat_term(arena, expr, var, var_expr)?;
        let mut terms = FlatTermBuf::take();
        terms.clear();
        terms.push(term);
        Some(FlatPoly {
            terms,
            min: term.exp,
            max: term.exp,
        })
    }
}

// Thread-local peel buffer: removing one factor from a canonical `Mul` keeps
// the remaining children sorted, so no re-sorting is needed.
thread_local! {
    static PEEL_BUF: std::cell::RefCell<Vec<ExprId>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The coefficient of a flat term after removing its `var` factor.
fn peel_term(arena: &Arena, term: ExprId, var_idx: i32) -> ExprId {
    match var_idx {
        -2 => term,
        -1 => ExprId::ONE,
        index => {
            let children = arena.children_of(term);
            let index = index as usize;
            if children.len() == 2 {
                return children[1 - index];
            }
            PEEL_BUF.with(|cell| {
                let mut buffer = cell.borrow_mut();
                buffer.clear();
                buffer.extend(
                    children
                        .iter()
                        .enumerate()
                        .filter(|(position, _)| *position != index)
                        .map(|(_, &child)| child),
                );
                arena.mul_precano_in(RegionKind::Scratch, &buffer)
            })
        }
    }
}

/// Coefficient at one `t` exponent, built with a single canonical addition.
fn flat_coefficient(arena: &Arena, terms: &[FlatTerm], exponent: i64, sign: i64) -> Option<ExprId> {
    let mut summands = ExprVec::take();
    summands.clear();
    for term in terms {
        if term.exp * sign != exponent {
            continue;
        }
        summands.push(peel_term(arena, term.term, term.var_idx));
    }
    let coefficient = match summands.len() {
        0 => ExprId::ZERO,
        1 => summands[0],
        _ => arena.add(RegionKind::Scratch, &summands),
    };
    Some(coefficient)
}

/// The first exponent (in the `t` variable, ascending) with a certified
/// non-zero coefficient.
///
/// `sign` is `1` at the origin and `-1` at infinity, so `term.exp * sign`
/// maps the original exponent onto the `t` exponent. Hidden cancellations are
/// probed one exponent at a time; a `None` probe (transcendental coefficient)
/// reports failure and the caller keeps the generic engine.
fn flat_leading(arena: &Arena, poly: &FlatPoly, sign: i64) -> Option<Option<(i64, ExprId)>> {
    let first = if sign > 0 { poly.min } else { -poly.max };
    let mut cursor = first;
    loop {
        let coefficient = flat_coefficient(arena, &poly.terms, cursor, sign)?;
        if coefficient != ExprId::ZERO {
            match coefficient_is_zero(arena, coefficient) {
                Some(false) => return Some(Some((cursor, coefficient))),
                Some(true) => {}
                None => return None,
            }
        }
        // Move to the next exponent present in the polynomial.
        let mut next = None;
        for term in poly.terms.iter() {
            let e = term.exp * sign;
            if e > cursor && next.map_or(true, |n| e < n) {
                next = Some(e);
            }
        }
        match next {
            Some(e) => cursor = e,
            None => return Some(None),
        }
    }
}

/// Splits an expression into flat numerator/denominator Laurent polynomials.
///
/// Only the shapes a canonical quotient takes are handled (`N / D`,
/// `Pow(D, -1)`, and a flat polynomial itself); anything else returns `None`
/// and the generic engine takes over.
fn flat_quotient(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<(FlatPoly, FlatPoly)> {
    match arena.op(expr) {
        Op::Pow => {
            let children = arena.children_of(expr);
            if children.len() != 2 {
                return None;
            }
            if int_leaf(arena, children[1])? != -1 {
                return None;
            }
            let denominator = flat_poly(arena, children[0], var, var_expr)?;
            let numerator = flat_poly(arena, ExprId::ONE, var, var_expr)?;
            Some((numerator, denominator))
        }
        Op::Mul => {
            let children = arena.children_of(expr);
            let mut denominator: Option<ExprId> = None;
            let mut numerator_terms = ExprVec::take();
            numerator_terms.clear();
            for &child in children {
                if arena.op(child) == Op::Pow {
                    let factor_children = arena.children_of(child);
                    if factor_children.len() == 2
                        && int_leaf(arena, factor_children[1]) == Some(-1)
                        && flat_poly(arena, factor_children[0], var, var_expr).is_some()
                    {
                        if denominator.is_some() {
                            return None;
                        }
                        denominator = Some(factor_children[0]);
                        continue;
                    }
                }
                flat_poly(arena, child, var, var_expr)?;
                numerator_terms.push(child);
            }
            let denominator_expr = denominator?;
            let numerator_expr = match numerator_terms.len() {
                0 => ExprId::ONE,
                1 => numerator_terms[0],
                _ => arena.mul(RegionKind::Scratch, &numerator_terms),
            };
            let numerator = flat_poly(arena, numerator_expr, var, var_expr)?;
            let denominator_poly = flat_poly(arena, denominator_expr, var, var_expr)?;
            Some((numerator, denominator_poly))
        }
        _ => {
            let numerator = flat_poly(arena, expr, var, var_expr)?;
            let denominator = flat_poly(arena, ExprId::ONE, var, var_expr)?;
            Some((numerator, denominator))
        }
    }
}

/// Outcome of the flat fast path.
pub(crate) enum FastOutcome<T> {
    Done(T),
    Fallback,
}

/// Flat fast path for the leading term of a rational function.
pub(crate) fn fast_rational_leading(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    direction: i8,
) -> FastOutcome<Option<(i64, ExprId)>> {
    // The flat classifier rejects any function factor, so a transcendental
    // subtree can only fall back; skip the setup work entirely.
    if arena.meta(expr).feat_mask & FeatFlags::HAS_FUN != 0 {
        return FastOutcome::Fallback;
    }
    let trace = trace_enabled();
    let _classify = StageTrace::new("flat.classify", trace);
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let infinite = util::infinity_sign(arena, point).unwrap_or(0);
    let sign = if infinite != 0 {
        -1
    } else if arena.op(point) == Op::Zero {
        1
    } else {
        return FastOutcome::Fallback;
    };
    let (numerator, denominator) = match flat_quotient(arena, expr, var, var_expr) {
        Some(parts) => parts,
        None => return FastOutcome::Fallback,
    };
    let numerator_leading = match flat_leading(arena, &numerator, sign) {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let denominator_leading = match flat_leading(arena, &denominator, sign) {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let (numerator_exp, numerator_coeff) = match numerator_leading {
        Some(leading) => leading,
        None => return FastOutcome::Done(Some((0, ExprId::ZERO))),
    };
    let (denominator_exp, denominator_coeff) = match denominator_leading {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let exponent = match numerator_exp.checked_sub(denominator_exp) {
        Some(exponent) => exponent,
        None => return FastOutcome::Fallback,
    };
    let coefficient = arena.mul(
        RegionKind::Scratch,
        &[
            numerator_coeff,
            arena.pow(
                RegionKind::Scratch,
                denominator_coeff,
                arena.int(RegionKind::Scratch, -1),
            ),
        ],
    );
    let coefficient = if (infinite < 0 || (infinite == 0 && direction < 0)) && exponent % 2 != 0 {
        arena.neg(RegionKind::Scratch, coefficient)
    } else {
        coefficient
    };
    FastOutcome::Done(Some((exponent, coefficient)))
}

/// Flat fast path for the truncated Laurent expansion of a rational
/// function.
pub(crate) fn fast_rational_series(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
) -> FastOutcome<Vec<(Coeff8, ExprId)>> {
    if arena.meta(expr).feat_mask & FeatFlags::HAS_FUN != 0 {
        return FastOutcome::Fallback;
    }
    let trace = trace_enabled();
    let _classify = StageTrace::new("flat.classify", trace);
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let infinite = util::infinity_sign(arena, point).unwrap_or(0);
    let sign = if infinite != 0 {
        -1
    } else if arena.op(point) == Op::Zero {
        1
    } else {
        return FastOutcome::Fallback;
    };
    let (numerator, denominator) = match flat_quotient(arena, expr, var, var_expr) {
        Some(parts) => parts,
        None => return FastOutcome::Fallback,
    };
    let numerator_leading = match flat_leading(arena, &numerator, sign) {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let denominator_leading = match flat_leading(arena, &denominator, sign) {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let (num_exp, _) = match numerator_leading {
        Some(leading) => leading,
        None => return FastOutcome::Done(Vec::new()),
    };
    let (den_exp, _) = match denominator_leading {
        Some(leading) => leading,
        None => return FastOutcome::Fallback,
    };
    let valuation = match num_exp.checked_sub(den_exp) {
        Some(value) => value,
        None => return FastOutcome::Fallback,
    };
    let order_i = i64::from(order);
    if valuation >= order_i {
        return FastOutcome::Done(Vec::new());
    }
    let need = match usize::try_from(order_i - valuation) {
        Ok(need) => need,
        Err(_) => return FastOutcome::Fallback,
    };
    let num_end = match num_exp.checked_add(i64::try_from(need).unwrap_or(i64::MAX)) {
        Some(end) => end,
        None => return FastOutcome::Fallback,
    };
    let den_end = match den_exp.checked_add(i64::try_from(need).unwrap_or(i64::MAX)) {
        Some(end) => end,
        None => return FastOutcome::Fallback,
    };
    drop(_classify);
    let _window = StageTrace::new("flat.window", trace);
    let mut num_window = WindowBuf::take();
    if build_window(&mut num_window, arena, &numerator, sign, num_exp, num_end).is_none() {
        return FastOutcome::Fallback;
    }
    let mut den_window = WindowBuf::take();
    if build_window(&mut den_window, arena, &denominator, sign, den_exp, den_end).is_none() {
        return FastOutcome::Fallback;
    }
    drop(_window);
    let _divide = StageTrace::new("flat.divide", trace);
    let d0 = window_coefficient(arena, &den_window, 0);
    if d0 == ExprId::ZERO {
        return FastOutcome::Fallback;
    }
    let d0_is_one = d0 == ExprId::ONE;
    let d0_is_neg_one = arena.op(d0) == Op::Int && int_leaf(arena, d0) == Some(-1);
    let d0_inv = if d0_is_one || d0_is_neg_one {
        d0
    } else {
        arena.pow(RegionKind::Scratch, d0, arena.int(RegionKind::Scratch, -1))
    };
    let mut q_numerators = ExprVec::take();
    q_numerators.clear();
    let mut d0_powers = ExprVec::take();
    d0_powers.clear();
    d0_powers.push(ExprId::ONE);
    let mut inv_powers = ExprVec::take();
    inv_powers.clear();
    inv_powers.push(d0_inv);
    let mut acc = ExprVec::take();
    let mut factors = ExprVec::take();
    let mut out = Vec::with_capacity(need);
    for k in 0..need {
        let nk = window_coefficient(arena, &num_window, k);
        let scaled = if nk == ExprId::ZERO || d0_powers[k] == ExprId::ONE {
            nk
        } else {
            arena.mul(RegionKind::Scratch, &[nk, d0_powers[k]])
        };
        acc.clear();
        acc.push(scaled);
        for j in 1..=k {
            let dj = window_coefficient(arena, &den_window, j);
            if dj == ExprId::ZERO {
                continue;
            }
            let q_num = q_numerators[k - j];
            if q_num == ExprId::ZERO {
                continue;
            }
            factors.clear();
            factors.push(dj);
            factors.push(q_num);
            if j > 1 && d0_powers[j - 1] != ExprId::ONE {
                factors.push(d0_powers[j - 1]);
            }
            acc.push(arena.neg(
                RegionKind::Scratch,
                arena.mul(RegionKind::Scratch, &factors),
            ));
        }
        let q_num = match acc.len() {
            1 => acc[0],
            _ => arena.add(RegionKind::Scratch, &acc),
        };
        match coefficient_is_zero(arena, q_num) {
            Some(true) => {
                q_numerators.push(ExprId::ZERO);
            }
            Some(false) => {
                q_numerators.push(q_num);
                let exponent = valuation + k as i64;
                let coeff = if d0_is_one {
                    q_num
                } else if d0_is_neg_one {
                    if (k + 1) % 2 == 0 {
                        q_num
                    } else {
                        arena.neg(RegionKind::Scratch, q_num)
                    }
                } else {
                    arena.mul(RegionKind::Scratch, &[q_num, inv_powers[k]])
                };
                let coeff = if infinite < 0 && exponent % 2 != 0 {
                    zym_rules::simplify_fast(arena, arena.neg(RegionKind::Scratch, coeff))
                } else {
                    coeff
                };
                out.push((
                    Coeff8::from_i128(exponent as i128, &arena.base_big),
                    arena.promote_to_base(coeff),
                ));
            }
            None => return FastOutcome::Fallback,
        }
        if k + 1 < need {
            if d0_is_one {
                d0_powers.push(ExprId::ONE);
                inv_powers.push(ExprId::ONE);
            } else {
                let next = arena.mul(RegionKind::Scratch, &[d0_powers[k], d0]);
                let next_inv = arena.mul(RegionKind::Scratch, &[inv_powers[k], d0_inv]);
                d0_powers.push(next);
                inv_powers.push(next_inv);
            }
        }
    }
    drop(_divide);
    FastOutcome::Done(out)
}

/// Densley indexed window buckets: `offsets[i]..` slices `terms` for the
/// `i`-th exponent of a consecutive window `[start, start + n)`.
#[derive(Default)]
struct WindowBuf {
    /// `offsets[i + 1]` is the start of bucket `i` after the reverse fill;
    /// the end of bucket `i` is the start of bucket `i + 1` (or the term
    /// count for the last bucket).
    offsets: Vec<usize>,
    terms: Vec<ExprId>,
}

thread_local! {
    static WINDOW_POOL: std::cell::RefCell<Vec<(Vec<usize>, Vec<ExprId>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Largest window buffer retained by the thread-local pool.
const WINDOW_CAP: usize = 1 << 20;
/// Maximum number of window buffers retained.
const WINDOW_POOL_MAX: usize = 6;

impl WindowBuf {
    fn take() -> Self {
        let (offsets, terms) = WINDOW_POOL
            .with(|cell| cell.borrow_mut().pop())
            .unwrap_or_default();
        Self { offsets, terms }
    }
}

impl Drop for WindowBuf {
    fn drop(&mut self) {
        let mut offsets = std::mem::take(&mut self.offsets);
        let mut terms = std::mem::take(&mut self.terms);
        if offsets.capacity() > WINDOW_CAP || terms.capacity() > WINDOW_CAP {
            return;
        }
        offsets.clear();
        terms.clear();
        // Return the raw vectors, never a `WindowBuf`: dropping a pooled
        // `WindowBuf` from inside its own `Drop` would recurse.
        let mut pair = Some((offsets, terms));
        WINDOW_POOL.with(|cell| {
            let mut pool = cell.borrow_mut();
            if pool.len() < WINDOW_POOL_MAX {
                if let Some(pair) = pair.take() {
                    pool.push(pair);
                }
            }
        });
    }
}

/// Fills `buf` with the coefficients of the window `[start, end)`.
///
/// One counting pass, one prefix sum, and one reverse fill place every term
/// with no per-bucket allocation.
fn build_window(
    buf: &mut WindowBuf,
    arena: &Arena,
    poly: &FlatPoly,
    sign: i64,
    start: i64,
    end: i64,
) -> Option<()> {
    let n = usize::try_from(end.checked_sub(start)?).ok()?;
    if n == 0 {
        return None;
    }
    buf.offsets.clear();
    buf.offsets.resize(n + 1, 0);
    for term in poly.terms.iter() {
        let exponent = term.exp.checked_mul(sign)?;
        if exponent < start || exponent >= end {
            continue;
        }
        buf.offsets[(exponent - start) as usize + 1] += 1;
    }
    for i in 0..n {
        buf.offsets[i + 1] += buf.offsets[i];
    }
    let total = buf.offsets[n];
    buf.terms.clear();
    buf.terms.resize(total, ExprId::ZERO);
    for term in poly.terms.iter().rev() {
        let exponent = term.exp.checked_mul(sign)?;
        if exponent < start || exponent >= end {
            continue;
        }
        let bucket = (exponent - start) as usize;
        let slot = &mut buf.offsets[bucket + 1];
        *slot -= 1;
        let position = *slot;
        buf.terms[position] = peel_term(arena, term.term, term.var_idx);
    }
    Some(())
}

/// Coefficient of exponent `start + index` in a filled window.
fn window_coefficient(arena: &Arena, buf: &WindowBuf, index: usize) -> ExprId {
    let n = buf.offsets.len().saturating_sub(1);
    if index >= n {
        return ExprId::ZERO;
    }
    let begin = buf.offsets[index + 1];
    let end = if index + 1 < n {
        buf.offsets[index + 2]
    } else {
        buf.terms.len()
    };
    match end.saturating_sub(begin) {
        0 => ExprId::ZERO,
        1 => buf.terms[begin],
        _ => arena.add(RegionKind::Scratch, &buf.terms[begin..end]),
    }
}

/// A single Laurent monomial `c * var^e`.
fn monomial(
    arena: &Arena,
    id: ExprId,
    memo: &BoundMemo,
    depth: usize,
    factor: i64,
) -> Option<(i64, ExprId)> {
    if depth > 64 {
        return None;
    }
    if !memo.contains(arena, id) {
        return Some((0, id));
    }
    match arena.op(id) {
        Op::Zero | Op::Int | Op::Rat => Some((0, id)),
        Op::Sym => Some((factor, ExprId::ONE)),
        Op::Mul => {
            let mut exponent = 0i64;
            let mut coefficients = Vec::new();
            for &child in arena.children_of(id) {
                let (e, c) = monomial(arena, child, memo, depth + 1, factor)?;
                exponent = exponent.checked_add(e)?;
                if c != ExprId::ONE {
                    coefficients.push(c);
                }
            }
            let coefficient = match coefficients.len() {
                0 => ExprId::ONE,
                1 => coefficients[0],
                _ => arena.mul(RegionKind::Scratch, &coefficients),
            };
            Some((exponent, coefficient))
        }
        Op::Pow => {
            let children = arena.children_of(id);
            if children.len() != 2 {
                return None;
            }
            let (base_exp, base_coeff) = monomial(arena, children[0], memo, depth + 1, factor)?;
            let exponent = util::rational(arena, children[1])?;
            if exponent.1 != 1 {
                return None;
            }
            let exponent = i64::try_from(exponent.0).ok()?;
            let new_exp = base_exp.checked_mul(exponent)?;
            let coefficient = if exponent == 1 {
                base_coeff
            } else if base_coeff == ExprId::ONE {
                ExprId::ONE
            } else {
                arena.pow(
                    RegionKind::Scratch,
                    base_coeff,
                    arena.int(RegionKind::Scratch, exponent),
                )
            };
            Some((new_exp, coefficient))
        }
        Op::Add | Op::Fun | Op::Ext => None,
    }
}

/// Buckets `exponent -> coefficient factors` for a window `[start, end)`.
type Buckets = FxHashMap<i64, Vec<ExprId>>;

fn push(buckets: &mut Buckets, exponent: i64, coefficient: ExprId, start: i64, end: i64) {
    if exponent < start || exponent >= end || coefficient == ExprId::ZERO {
        return;
    }
    buckets.entry(exponent).or_default().push(coefficient);
}

fn merge(into: &mut Buckets, from: Buckets, start: i64, end: i64) {
    for (exponent, terms) in from {
        if exponent < start || exponent >= end {
            continue;
        }
        into.entry(exponent).or_default().extend(terms);
    }
}

fn convolve(
    arena: &Arena,
    left: &Buckets,
    right: &Buckets,
    start: i64,
    end: i64,
) -> Option<Buckets> {
    let mut out: Buckets = FxHashMap::default();
    for (&e1, ts1) in left {
        for (&e2, ts2) in right {
            let exponent = e1.checked_add(e2)?;
            if exponent < start || exponent >= end {
                continue;
            }
            let bucket = out.entry(exponent).or_default();
            for &c1 in ts1 {
                for &c2 in ts2 {
                    bucket.push(if c1 == ExprId::ONE {
                        c2
                    } else if c2 == ExprId::ONE {
                        c1
                    } else {
                        arena.mul(RegionKind::Scratch, &[c1, c2])
                    });
                }
            }
        }
    }
    // Collapse every bucket immediately. Without this, squaring a shared DAG
    // (`p_{k+1} = p_k * p_k + x`) keeps one list entry per expansion path and
    // grows combinatorially even though the canonical polynomial has only a
    // handful of terms per exponent.
    for bucket in out.values_mut() {
        if bucket.len() > 1 {
            let sum = arena.add(RegionKind::Scratch, bucket);
            *bucket = vec![sum];
        }
        bucket.retain(|&term| term != ExprId::ZERO);
    }
    Some(out)
}

/// Collects the coefficient factors of every exponent in `[start, end)`.
/// Collects the coefficient factors of every exponent in `[start, end)`.
///
/// Flat monomials are peeled before recursion, which is the common shape of a
/// solved MNA denominator: every term contributes exactly one bucket entry
/// without touching the rest of the sum.
fn collect(
    arena: &Arena,
    id: ExprId,
    memo: &BoundMemo,
    start: i64,
    end: i64,
    depth: usize,
    factor: i64,
) -> Option<Buckets> {
    if depth > 64 {
        return None;
    }
    if !memo.contains(arena, id) {
        let mut out = Buckets::default();
        push(&mut out, 0, id, start, end);
        return Some(out);
    }
    // A monomial term (including `R1*C1*s^2`) is one bucket entry.
    if let Some((exponent, coefficient)) = monomial(arena, id, memo, depth, factor) {
        let mut out = Buckets::default();
        push(&mut out, exponent, coefficient, start, end);
        return Some(out);
    }
    match arena.op(id) {
        Op::Add => {
            let mut out = Buckets::default();
            for &child in arena.children_of(id) {
                // A term whose exponent range misses the window cannot
                // contribute; skip the whole subtree instead of walking it.
                if let Some((lo, hi)) = memo.exp_bounds(arena, child) {
                    let (lo, hi) = if factor < 0 { (-hi, -lo) } else { (lo, hi) };
                    if hi < start || lo >= end {
                        continue;
                    }
                }
                let child_buckets = collect(arena, child, memo, start, end, depth + 1, factor)?;
                merge(&mut out, child_buckets, start, end);
            }
            Some(out)
        }
        Op::Mul => {
            let mut acc: Buckets = FxHashMap::default();
            acc.insert(0, vec![ExprId::ONE]);
            for &child in arena.children_of(id) {
                let child_buckets = collect(arena, child, memo, start, end, depth + 1, factor)?;
                acc = convolve(arena, &acc, &child_buckets, start, end)?;
            }
            Some(acc)
        }
        Op::Pow => {
            let children = arena.children_of(id);
            if children.len() != 2 {
                return None;
            }
            let exponent = util::rational(arena, children[1])?;
            if exponent.1 != 1 {
                return None;
            }
            let exponent = i64::try_from(exponent.0).ok()?;
            if exponent < 0 {
                // A negative power of a non-monomial is a rational factor; the
                // quotient split is responsible for moving it to a denominator.
                return None;
            }
            if exponent > i64::from(MAX_POWER) {
                return None;
            }
            let base = collect(arena, children[0], memo, start, end, depth + 1, factor)?;
            let mut acc: Buckets = FxHashMap::default();
            acc.insert(0, vec![ExprId::ONE]);
            for _ in 0..exponent {
                acc = convolve(arena, &acc, &base, start, end)?;
            }
            Some(acc)
        }
        // A function or extension of the variable is not a Laurent polynomial.
        _ => None,
    }
}

/// Builds the canonical coefficient of one bucket with a single addition.
fn bucket_coefficient(arena: &Arena, terms: &[ExprId]) -> ExprId {
    match terms {
        [] => ExprId::ZERO,
        [one] => *one,
        _ => arena.add(RegionKind::Scratch, terms),
    }
}

/// The three-way zero probe used by the general series engine.
pub(crate) fn series_coefficient_zero_probe(arena: &Arena, coefficient: ExprId) -> Option<bool> {
    coefficient_is_zero(arena, coefficient)
}

/// Exact zero test for one coefficient bucket.
///
/// The algebraic probe decides pure polynomial coefficients in microseconds.
/// A transcendental identity (`sin(a)^2 + cos(a)^2 - 1`) reaches the trig
/// simplifier, which is exact; if neither engine decides, the caller falls
/// back to the general series engine rather than guessing.
fn coefficient_is_zero(arena: &Arena, coefficient: ExprId) -> Option<bool> {
    if coefficient == ExprId::ZERO {
        return Some(true);
    }
    if let Some(answer) = zym_rules::is_zero_algebraic_probe(arena, coefficient) {
        return Some(answer);
    }
    let trig = zym_rules::trigsimp(arena, coefficient);
    if trig == ExprId::ZERO {
        return Some(true);
    }
    if let Some(answer) = zym_rules::is_zero_algebraic_probe(arena, trig) {
        return Some(answer);
    }
    let fast = zym_rules::simplify_fast(arena, trig);
    if fast == ExprId::ZERO {
        Some(true)
    } else {
        zym_rules::is_zero_algebraic_probe(arena, fast)
    }
}

/// The first non-zero coefficient at or after `start`, advancing one exponent
/// at a time across hidden cancellations and structural gaps.
fn first_nonzero(
    arena: &Arena,
    expr: ExprId,
    memo: &BoundMemo,
    start: i64,
    limit: i64,
    factor: i64,
) -> Option<(i64, ExprId)> {
    let mut cursor = start;
    while cursor <= limit {
        let end = cursor
            .saturating_add(LEADING_GUARD)
            .min(limit.saturating_add(1));
        if end <= cursor {
            return None;
        }
        let buckets = collect(arena, expr, memo, cursor, end, 0, factor)?;
        for exponent in cursor..end {
            let Some(terms) = buckets.get(&exponent) else {
                continue;
            };
            let coefficient = bucket_coefficient(arena, terms);
            if coefficient == ExprId::ZERO {
                continue;
            }
            match coefficient_is_zero(arena, coefficient) {
                Some(false) => return Some((exponent, coefficient)),
                Some(true) => continue,
                None => return None,
            }
        }
        cursor = end;
    }
    None
}

/// Splits `expr` into `(numerator, denominator)` Laurent polynomials in `var`.
///
/// This mirrors the shape a canonical quotient has: a power with a negative
/// exponent becomes a denominator, a product multiplies the two sides, and a
/// sum with a common denominator is combined. The result is built in the
/// scratch region and is never simplified; the collector only needs the DAG
/// structure.
fn rational_parts(
    arena: &Arena,
    expr: ExprId,
    memo: &BoundMemo,
    depth: usize,
) -> Option<(ExprId, ExprId)> {
    if depth > 64 {
        return None;
    }
    if !memo.contains(arena, expr) {
        return Some((expr, ExprId::ONE));
    }
    // A Laurent polynomial needs no quotient split at all: its negative
    // powers are monomials the collector understands.
    if memo.exp_bounds(arena, expr).is_some() {
        return Some((expr, ExprId::ONE));
    }
    match arena.op(expr) {
        Op::Zero | Op::Int | Op::Rat => Some((expr, ExprId::ONE)),
        Op::Sym => Some((expr, ExprId::ONE)),
        Op::Add => {
            let mut nums = Vec::new();
            let mut dens = Vec::new();
            for &child in arena.children_of(expr) {
                let (n, d) = rational_parts(arena, child, memo, depth + 1)?;
                nums.push(n);
                dens.push(d);
            }
            if dens.iter().all(|&d| d == ExprId::ONE) {
                // The original sum is already a canonical polynomial; do not
                // rebuild it (for a 10k-term denominator that rebuild alone
                // would dominate the whole expansion).
                return Some((expr, ExprId::ONE));
            }
            let mut terms = Vec::with_capacity(nums.len());
            for (i, &num) in nums.iter().enumerate() {
                let mut factors = Vec::with_capacity(dens.len());
                factors.push(num);
                for (j, &den) in dens.iter().enumerate() {
                    if i != j {
                        factors.push(den);
                    }
                }
                terms.push(arena.mul(RegionKind::Scratch, &factors));
            }
            let num = arena.add(RegionKind::Scratch, &terms);
            let den = arena.mul(RegionKind::Scratch, &dens);
            Some((num, den))
        }
        Op::Mul => {
            let mut num = Vec::new();
            let mut den = Vec::new();
            for &child in arena.children_of(expr) {
                let (n, d) = rational_parts(arena, child, memo, depth + 1)?;
                num.push(n);
                den.push(d);
            }
            if den.iter().all(|&d| d == ExprId::ONE) {
                return Some((expr, ExprId::ONE));
            }
            Some((
                arena.mul(RegionKind::Scratch, &num),
                arena.mul(RegionKind::Scratch, &den),
            ))
        }
        Op::Pow => {
            let children = arena.children_of(expr);
            if children.len() != 2 {
                return None;
            }
            let exponent = util::rational(arena, children[1])?;
            if exponent.1 != 1 {
                return None;
            }
            let exponent = i64::try_from(exponent.0).ok()?;
            let (n, d) = rational_parts(arena, children[0], memo, depth + 1)?;
            // `(n/d)^e`: a negative exponent swaps the two sides, but the
            // resulting powers are always non-negative. Leaving a negative
            // power in a denominator would hide a rational factor from the
            // structural bounds.
            let power = exponent.unsigned_abs();
            let (num_base, den_base) = if exponent >= 0 { (n, d) } else { (d, n) };
            let power_expr = if power == 1 {
                num_base
            } else {
                arena.pow(
                    RegionKind::Scratch,
                    num_base,
                    arena.int(RegionKind::Scratch, i64::try_from(power).ok()?),
                )
            };
            let den_expr = if power == 1 || den_base == ExprId::ONE {
                den_base
            } else {
                arena.pow(
                    RegionKind::Scratch,
                    den_base,
                    arena.int(RegionKind::Scratch, i64::try_from(power).ok()?),
                )
            };
            Some((power_expr, den_expr))
        }
        Op::Fun | Op::Ext => None,
    }
}

/// The leading term of a rational function at zero or at infinity, as a
/// `(t-exponent, coefficient)` pair.
///
/// At zero `t = var`; at `+oo` `t = 1/var`; at `-oo` `t = -1/var` and the
/// coefficient carries the parity of the original exponent.
pub(crate) fn rational_leading(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    direction: i8,
) -> Option<(i64, ExprId)> {
    match fast_rational_leading(arena, expr, var, point, direction) {
        FastOutcome::Done(leading) => return leading,
        FastOutcome::Fallback => {}
    }
    let memo = fused_bounds(arena, expr, var);
    let (num, den) = rational_parts(arena, expr, &memo, 0)?;
    if num == ExprId::ZERO {
        return Some((0, ExprId::ZERO));
    }
    if den == ExprId::ZERO {
        return None;
    }
    // The quotient split builds new nodes; their own memo is required.
    let num_memo = fused_bounds(arena, num, var);
    let den_memo = fused_bounds(arena, den, var);
    let infinite = util::infinity_sign(arena, point).unwrap_or(0);
    let nb = num_memo.exp_bounds(arena, num)?;
    let db = den_memo.exp_bounds(arena, den)?;
    let (num_start, den_start, num_limit, den_limit) = if infinite != 0 {
        (-nb.1, -db.1, -nb.0, -db.0)
    } else if arena.op(point) == Op::Zero {
        (nb.0, db.0, nb.1, db.1)
    } else {
        return None;
    };
    let factor = if infinite != 0 { -1 } else { 1 };
    let (num_exp, num_coeff) = first_nonzero(arena, num, &num_memo, num_start, num_limit, factor)?;
    let (den_exp, den_coeff) = first_nonzero(arena, den, &den_memo, den_start, den_limit, factor)?;
    let exponent = num_exp.checked_sub(den_exp)?;
    let coeff = arena.mul(
        RegionKind::Scratch,
        &[
            num_coeff,
            arena.pow(
                RegionKind::Scratch,
                den_coeff,
                arena.int(RegionKind::Scratch, -1),
            ),
        ],
    );
    let coeff = if (infinite < 0 || (infinite == 0 && direction < 0)) && exponent % 2 != 0 {
        arena.neg(RegionKind::Scratch, coeff)
    } else {
        coeff
    };
    Some((exponent, coeff))
}

/// Exact truncated Laurent expansion of a rational function at zero or at
/// infinity. Returns the terms in the `t` variable used by [`crate::series`]
/// (`t = var` at zero, `t = 1/var` at `+oo`, `t = -1/var` at `-oo`).
pub(crate) fn rational_series(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
) -> Option<Vec<(Coeff8, ExprId)>> {
    let trace = trace_enabled();
    let _split = StageTrace::new("series.split", trace);
    // Single-pass flat-Add streamer: the shape of an expanded transfer
    // function denominator never needs the generic DAG memos.
    match fast_rational_series(arena, expr, var, point, order) {
        FastOutcome::Done(terms) => return Some(terms),
        FastOutcome::Fallback => {}
    }
    let memo = fused_bounds(arena, expr, var);
    let (num, den) = rational_parts(arena, expr, &memo, 0)?;
    if den == ExprId::ZERO {
        return None;
    }
    if num == ExprId::ZERO {
        return Some(Vec::new());
    }
    if arena.count_ops(num) > MAX_QUOTIENT_OPS || arena.count_ops(den) > MAX_QUOTIENT_OPS {
        return None;
    }
    let _memo = StageTrace::new("series.split_memo", trace);
    let num_memo = fused_bounds(arena, num, var);
    let den_memo = fused_bounds(arena, den, var);
    drop(_memo);
    let infinite = util::infinity_sign(arena, point).unwrap_or(0);
    let nb = num_memo.exp_bounds(arena, num)?;
    let db = den_memo.exp_bounds(arena, den)?;
    let (num_start, den_start, num_limit, den_limit) = if infinite != 0 {
        (-nb.1, -db.1, -nb.0, -db.0)
    } else if arena.op(point) == Op::Zero {
        (nb.0, db.0, nb.1, db.1)
    } else {
        return None;
    };
    let factor = if infinite != 0 { -1 } else { 1 };
    let _lead = StageTrace::new("series.leading", trace);
    let (num_exp, _num_coeff) = first_nonzero(arena, num, &num_memo, num_start, num_limit, factor)?;
    let (den_exp, _den_coeff) = first_nonzero(arena, den, &den_memo, den_start, den_limit, factor)?;
    drop(_lead);
    let valuation = num_exp.checked_sub(den_exp)?;
    let order_i = i64::from(order);
    if valuation >= order_i {
        return Some(Vec::new());
    }
    let need = usize::try_from(order_i - valuation).ok()?;
    let num_end = num_exp.checked_add(i64::try_from(need).ok()?)?;
    let den_end = den_exp.checked_add(i64::try_from(need).ok()?)?;
    let _collect = StageTrace::new("series.collect", trace);
    let num_buckets = collect(arena, num, &num_memo, num_exp, num_end, 0, factor)?;
    let den_buckets = collect(arena, den, &den_memo, den_exp, den_end, 0, factor)?;
    drop(_collect);
    let _div = StageTrace::new("series.divide", trace);
    // The leading buckets were certified non-zero by `first_nonzero`; the
    // window collector re-creates the same DAG nodes, so probe once more to be
    // sure the truncated quotient is well-defined.
    if !bucket_is_nonzero(arena, &den_buckets, den_exp) {
        return None;
    }
    let d0 = bucket_coefficient(
        arena,
        den_buckets.get(&den_exp).map(Vec::as_slice).unwrap_or(&[]),
    );
    // A monic (or sign-flipped monic) denominator needs no inverse and no
    // power chain at all: this is the common normalised transfer function.
    let d0_is_one = d0 == ExprId::ONE;
    let d0_is_neg_one = arena.op(d0) == Op::Int && int_leaf(arena, d0) == Some(-1);
    let d0_inv = if d0_is_one || d0_is_neg_one {
        d0
    } else {
        arena.pow(RegionKind::Scratch, d0, arena.int(RegionKind::Scratch, -1))
    };
    // Work with Q_k = q_k * d0^(k+1). The recurrence below touches only
    // polynomials, so the non-zero certificate never has to flatten a nested
    // rational expression.
    let mut q_numerators = ExprVec::take();
    q_numerators.clear();
    let mut d0_powers = ExprVec::take();
    d0_powers.clear();
    d0_powers.push(ExprId::ONE);
    let mut inv_powers = ExprVec::take();
    inv_powers.clear();
    inv_powers.push(d0_inv);
    let mut acc = ExprVec::take();
    let mut factors = ExprVec::take();
    let mut out = Vec::with_capacity(need);
    let trace_div = trace_enabled();
    for k in 0..need {
        let _q = StageTrace::new("divide.q", trace_div);
        let nk = bucket_coefficient(
            arena,
            num_buckets
                .get(&(num_exp + k as i64))
                .map(Vec::as_slice)
                .unwrap_or(&[]),
        );
        let scaled = if nk == ExprId::ZERO || d0_powers[k] == ExprId::ONE {
            nk
        } else {
            arena.mul(RegionKind::Scratch, &[nk, d0_powers[k]])
        };
        acc.clear();
        acc.push(scaled);
        for j in 1..=k {
            let dj = bucket_coefficient(
                arena,
                den_buckets
                    .get(&(den_exp + j as i64))
                    .map(Vec::as_slice)
                    .unwrap_or(&[]),
            );
            if dj == ExprId::ZERO {
                continue;
            }
            let q_num = q_numerators[k - j];
            if q_num == ExprId::ZERO {
                continue;
            }
            factors.clear();
            factors.push(dj);
            factors.push(q_num);
            if j > 1 {
                factors.push(d0_powers[j - 1]);
            }
            acc.push(arena.neg(
                RegionKind::Scratch,
                arena.mul(RegionKind::Scratch, &factors),
            ));
        }
        let q_num = if acc.len() == 1 {
            acc[0]
        } else {
            arena.add(RegionKind::Scratch, &acc)
        };
        // A non-zero polynomial numerator divided by the certified non-zero
        // d0 power is non-zero. This is the only zero test on the hot path.
        let _probe = StageTrace::new("divide.probe", trace_div);
        let probe = coefficient_is_zero(arena, q_num);
        drop(_probe);
        match probe {
            Some(true) => q_numerators.push(ExprId::ZERO),
            Some(false) => {
                q_numerators.push(q_num);
                let _prom = StageTrace::new("divide.promote", trace_div);
                let coeff = if d0_is_one {
                    q_num
                } else if d0_is_neg_one {
                    if (k + 1) % 2 == 0 {
                        q_num
                    } else {
                        arena.neg(RegionKind::Scratch, q_num)
                    }
                } else {
                    arena.mul(RegionKind::Scratch, &[q_num, inv_powers[k]])
                };
                let exponent = valuation + k as i64;
                if infinite < 0 && exponent % 2 != 0 {
                    let negated = arena.neg(RegionKind::Scratch, coeff);
                    let grounded = zym_rules::simplify_fast(arena, negated);
                    out.push((
                        Coeff8::from_i128(exponent as i128, &arena.base_big),
                        arena.promote_to_base(grounded),
                    ));
                } else {
                    out.push((
                        Coeff8::from_i128(exponent as i128, &arena.base_big),
                        arena.promote_to_base(coeff),
                    ));
                }
                drop(_prom);
            }
            None => return None,
        }
        if k + 1 < need {
            if d0_is_one {
                d0_powers.push(ExprId::ONE);
                inv_powers.push(ExprId::ONE);
            } else {
                let next = arena.mul(RegionKind::Scratch, &[d0_powers[k], d0]);
                let next_inv = arena.mul(RegionKind::Scratch, &[inv_powers[k], d0_inv]);
                d0_powers.push(next);
                inv_powers.push(next_inv);
            }
        }
    }
    drop(_div);
    Some(out)
}

fn bucket_is_nonzero(arena: &Arena, buckets: &Buckets, exponent: i64) -> bool {
    let Some(terms) = buckets.get(&exponent) else {
        return false;
    };
    let coefficient = bucket_coefficient(arena, terms);
    coefficient != ExprId::ZERO && matches!(coefficient_is_zero(arena, coefficient), Some(false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symbol(arena: &Arena, name: &str) -> (SymbolId, ExprId) {
        let sym = arena.symbol(name);
        (sym, arena.intern_sym(RegionKind::Base, sym))
    }

    #[test]
    fn small_rational_series() {
        let arena = Arena::new(4);
        let (s, se) = symbol(&arena, "s");
        let one = arena.int(RegionKind::Base, 1);
        let d = arena.add(RegionKind::Base, &[one, se]);
        let h = arena.pow(RegionKind::Base, d, arena.int(RegionKind::Base, -1));
        let zero = arena.int(RegionKind::Base, 0);
        let _scope = zym_core::ScratchScope::enter(&arena);
        let memo = fused_bounds(&arena, h, s);
        let (_num, _den) = rational_parts(&arena, h, &memo, 0).expect("parts");
        let _terms = rational_series(&arena, h, s, zero, 3).expect("series");
    }

    #[test]
    fn pow_of_symbol_is_inlined_not_memoized() {
        let arena = Arena::new(4);
        let (s, se) = symbol(&arena, "s");
        let (_, a) = symbol(&arena, "a");
        let three = arena.int(RegionKind::Base, 3);
        let power = arena.pow(RegionKind::Base, se, three);
        let non_var_power = arena.pow(RegionKind::Base, a, arena.int(RegionKind::Base, 2));
        let sum = arena.add(RegionKind::Base, &[power, non_var_power]);
        let memo = fused_bounds(&arena, sum, s);
        assert!(
            !memo.map.contains_key(&power),
            "Pow(var, int) must be computed inline, not memoized"
        );
        assert!(
            !memo.map.contains_key(&non_var_power),
            "Pow(non-var symbol, int) must be computed inline, not memoized"
        );
        assert_eq!(memo.exp_bounds(&arena, power), Some((3, 3)));
        assert!(memo.contains(&arena, power));
        assert_eq!(memo.exp_bounds(&arena, non_var_power), Some((0, 0)));
        assert!(!memo.contains(&arena, non_var_power));
        // The additive root is a compound node and stays memoized.
        assert!(memo.map.contains_key(&sum));
    }
}
