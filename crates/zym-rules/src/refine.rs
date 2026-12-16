//! Assumption-aware `refine`: strictly sound conditional identities.
//!
//! Every rewrite in this pass is applied only when [`Arena::ask`] returns
//! [`Tri::True`]; `Unknown` never licenses a rewrite. The pass runs bottom-up
//! with an explicit heap stack inside a [`ScratchScope`] and promotes the final
//! result to the base region.

use std::collections::HashMap;

use zym_core::{
    Arena, Assumptions, ExprId, FunKind, Op, Predicate, RegionKind, ScratchScope, SymbolId,
};

use crate::engine::{expr_rational, rebuild_node};

/// Applies assumption-aware refinements to `expr`.
pub fn refine(arena: &Arena, expr: ExprId) -> ExprId {
    let _scratch = ScratchScope::enter(arena);
    let out = refine_in_region_impl(arena, RegionKind::Scratch, expr, None);
    arena.promote_to_base(out)
}

/// Applies assumption-aware refinements to `expr` with per-symbol overrides.
pub fn refine_with(
    arena: &Arena,
    expr: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> ExprId {
    let _scratch = ScratchScope::enter(arena);
    let out = refine_in_region_impl(arena, RegionKind::Scratch, expr, Some(overrides));
    arena.promote_to_base(out)
}

/// Applies refinement in an explicit region (used by tests to inspect
/// scratch-region reclamation).
pub fn refine_in_region(arena: &Arena, region: RegionKind, expr: ExprId) -> ExprId {
    refine_in_region_impl(arena, region, expr, None)
}

/// Applies refinement in an explicit region with per-symbol overrides.
pub fn refine_in_region_with(
    arena: &Arena,
    region: RegionKind,
    expr: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> ExprId {
    refine_in_region_impl(arena, region, expr, Some(overrides))
}

fn refine_in_region_impl(
    arena: &Arena,
    region: RegionKind,
    expr: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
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
        let mut changed = false;
        let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
        for &c in children {
            let nc = memo.get(&c).copied().unwrap_or(c);
            if nc != c {
                changed = true;
            }
            new_children.push(nc);
        }
        let rebuilt = if changed {
            if arena.node(id).is_leaf() {
                id
            } else {
                rebuild_node(arena, region, id, &new_children)
            }
        } else {
            id
        };
        let out = refine_node(arena, region, rebuilt, overrides);
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

fn is_true(
    arena: &Arena,
    id: ExprId,
    pred: Predicate,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> bool {
    let tri = match overrides {
        Some(ov) => arena.ask_with(id, pred, ov),
        None => arena.ask(id, pred),
    };
    tri.is_true()
}

fn refine_node(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    match arena.op(id) {
        Op::Fun => refine_fun(arena, region, id, overrides),
        Op::Pow => refine_pow(arena, region, id, overrides),
        _ => id,
    }
}

fn refine_fun(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let Some(kind) = arena.fun_kind(id) else {
        return id;
    };
    let children = arena.children_of(id);
    if children.len() != 1 {
        return id;
    }
    let arg = children[0];
    match kind {
        FunKind::Sqrt => {
            // sqrt(x^2) -> x / -x / |x| under a known sign or realness.
            if arena.op(arg) != Op::Pow {
                return id;
            }
            let pc = arena.children_of(arg);
            if pc.len() != 2 || expr_rational(arena, pc[1]) != Some((2, 1)) {
                return id;
            }
            let base = pc[0];
            if is_true(arena, base, Predicate::NonNegative, overrides) {
                return base;
            }
            if is_true(arena, base, Predicate::NonPositive, overrides) {
                return arena.neg(region, base);
            }
            if is_true(arena, base, Predicate::Real, overrides) {
                return arena.intern_fun(region, FunKind::Abs, &[base]);
            }
            id
        }
        FunKind::Abs => {
            if is_true(arena, arg, Predicate::NonNegative, overrides) {
                return arg;
            }
            if is_true(arena, arg, Predicate::NonPositive, overrides) {
                return arena.neg(region, arg);
            }
            id
        }
        FunKind::Log => {
            // log(exp(x)) -> x for real x (principal branch).
            if arena.fun_kind(arg) == Some(FunKind::Exp) {
                let inner = arena.children_of(arg)[0];
                if is_true(arena, inner, Predicate::Real, overrides) {
                    return inner;
                }
            }
            id
        }
        FunKind::Exp => {
            // exp(log(x)) -> x for every nonzero complex x.
            if arena.fun_kind(arg) == Some(FunKind::Log) {
                let inner = arena.children_of(arg)[0];
                if is_true(arena, inner, Predicate::NonZero, overrides) {
                    return inner;
                }
            }
            id
        }
        _ => id,
    }
}

fn refine_pow(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let children = arena.children_of(id);
    if children.len() != 2 {
        return id;
    }
    let (base, outer) = (children[0], children[1]);
    if arena.op(base) != Op::Pow {
        return id;
    }
    let inner = arena.children_of(base);
    if inner.len() != 2 {
        return id;
    }
    let (x, a) = (inner[0], inner[1]);
    let positive = is_true(arena, x, Predicate::Positive, overrides);
    let real_exponents = is_true(arena, a, Predicate::Real, overrides)
        && is_true(arena, outer, Predicate::Real, overrides);
    let outer_integer = is_true(arena, outer, Predicate::Integer, overrides);
    let nonzero = is_true(arena, x, Predicate::NonZero, overrides);
    let outer_positive = is_true(arena, outer, Predicate::Positive, overrides);
    let sound =
        (positive && real_exponents) || (outer_integer && (nonzero || positive || outer_positive));
    if !sound {
        return id;
    }
    let product = arena.mul(region, &[a, outer]);
    arena.pow(region, x, product)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zym_core::Assumptions;

    #[test]
    fn sqrt_square_under_assumptions() {
        let arena = Arena::new(4);
        let b = RegionKind::Base;
        let x = arena.symbol_with_assumptions("x", Assumptions::POSITIVE);
        let xs = arena.intern_sym(b, x);
        let sq = arena.pow(b, xs, arena.int(b, 2));
        let root = arena.intern_fun(b, FunKind::Sqrt, &[sq]);
        assert_eq!(refine(&arena, root), xs);
        assert_eq!(arena.scratch_ext_count(), 0);
    }
}
