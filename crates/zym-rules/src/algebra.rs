//! Bridge between arena DAGs and the polynomial/factorization engines.
//!
//! * [`expand`] distributes `Mul` over `Add` and expands non-negative integer
//!   powers, using the canonical constructors for like-term collection.
//! * [`cancel`] writes an expression as `P/Q`, converts both sides to
//!   [`MPoly`], divides out `zym_factor::gcd(P, Q)` and rebuilds the DAG.
//! * [`factor_squarefree_expr`] runs Yun's square-free factorization via
//!   `zym-factor` and rebuilds the factored expression.
//!
//! All traversals use explicit heap stacks.

use crate::fxhash::{FxHashMap as HashMap, FxHashSet as HashSet};
use malachite_nz::integer::Integer;
use zym_core::{Arena, BigVal, Coeff8, ExprId, FeatFlags, Op, RegionKind, SymbolId};
use zym_poly::mpoly::MPoly;
use zym_poly::{add_polys, mul_johnson, Ordering};

mod hidden_zero;

pub use hidden_zero::{is_zero_algebraic_probe, is_zero_symbolic};

/// Maximum exponent expanded by [`expand`] (guards against blowup).
pub const MAX_EXPAND_EXPONENT: u64 = 32;

fn region_of(id: ExprId) -> RegionKind {
    if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

fn collect_symbols_inner(arena: &Arena, roots: &[ExprId], out: &mut HashSet<u32>) {
    let mut stack: Vec<ExprId> = roots.to_vec();
    while let Some(id) = stack.pop() {
        let node = arena.node(id);
        if node.op() == Op::Sym {
            out.insert(node.payload);
        }
        if !node.is_leaf() {
            for &c in arena.children_of(id) {
                stack.push(c);
            }
        }
    }
}

/// Deterministically ordered symbols occurring in `roots`.
pub fn collect_symbols(arena: &Arena, roots: &[ExprId]) -> Vec<SymbolId> {
    let mut seen = HashSet::default();
    collect_symbols_inner(arena, roots, &mut seen);
    let mut ids: Vec<SymbolId> = seen.into_iter().map(SymbolId).collect();
    ids.zym_stable_by(|a, b| arena.symbols.name(*a).cmp(arena.symbols.name(*b)));
    ids
}

/// Interns the symbol list as generator expressions in `region`.
pub fn symbol_generators(arena: &Arena, syms: &[SymbolId], region: RegionKind) -> Vec<ExprId> {
    syms.iter().map(|&s| arena.intern_sym(region, s)).collect()
}

/// Distributes one `Mul` node over already-expanded children.
fn expand_mul(arena: &Arena, region: RegionKind, children: &[ExprId]) -> ExprId {
    let mut acc = ExprId::ONE;
    for &factor in children {
        let terms: &[ExprId] = if arena.op(factor) == Op::Add {
            arena.children_of(factor)
        } else {
            std::slice::from_ref(&factor)
        };
        let acc_terms: &[ExprId] = if arena.op(acc) == Op::Add {
            arena.children_of(acc)
        } else {
            std::slice::from_ref(&acc)
        };
        let mut products = Vec::with_capacity(acc_terms.len().saturating_mul(terms.len()));
        for &a in acc_terms {
            for &b in terms {
                products.push(arena.mul(region, &[a, b]));
            }
        }
        acc = arena.add(region, &products);
    }
    acc
}

fn rat_pow(arena: &Arena, region: RegionKind, num: i128, den: i128, k: u32) -> Option<ExprId> {
    if num == 0 || den == 0 || k > 64 {
        return None;
    }
    let n = num.checked_pow(k)?;
    let d = den.checked_pow(k)?;
    if n > i64::MAX as i128 || d > i64::MAX as i128 {
        return None;
    }
    Some(arena.rat(region, n as i64, d as i64))
}

fn expand_pow(arena: &Arena, region: RegionKind, base: ExprId, exp: ExprId) -> ExprId {
    let Some(c) = arena.coeff_of(exp) else {
        return arena.pow(region, base, exp);
    };
    let Some(n) = arena.coeff_to_i64(region_of(exp), c) else {
        return arena.pow(region, base, exp);
    };
    if n < 0 {
        // Distribute integer reciprocals so `(2 cos x)^-1` can cancel against
        // `2 sin x cos x` the way SymPy's automatic `Pow(Mul)` handling does.
        if let Some((num, den)) = crate::engine::expr_rational(arena, base) {
            if let Some(inv) = rat_pow(arena, region, den, num, (-n) as u32) {
                return inv;
            }
            return arena.pow(region, base, exp);
        }
        if arena.op(base) == Op::Mul {
            let inv: Vec<ExprId> = arena
                .children_of(base)
                .iter()
                .map(|&f| expand_pow(arena, region, f, exp))
                .collect();
            return arena.mul(region, &inv);
        }
        return arena.pow(region, base, exp);
    }
    if n as u64 > MAX_EXPAND_EXPONENT {
        return arena.pow(region, base, exp);
    }
    let base = if arena.op(base) == Op::Mul {
        expand_mul(arena, region, arena.children_of(base))
    } else {
        base
    };
    let mut acc = ExprId::ONE;
    for _ in 0..n {
        acc = expand_mul(arena, region, &[acc, base]);
    }
    acc
}

/// Returns the region of a whole-expression polynomial, or `None` when the
/// expression is not a pure `Add`/`Mul`/`Pow` tree over numbers and symbols
/// with small non-negative integer exponents.
///
/// This is the gate for the `MPoly` fast path: it needs one region-consistent
/// tree so the generator symbol nodes can be matched by id, and it refuses
/// fun atoms and negative/symbolic exponents, which fall back to the generic
/// distribution pass.
fn pure_poly_region(arena: &Arena, root: ExprId) -> Option<RegionKind> {
    let mut region: Option<RegionKind> = None;
    for item in arena.post_order(root) {
        let (id, _) = item.ok()?;
        let this = region_of(id);
        match region {
            None => region = Some(this),
            Some(r) if r == this => {}
            _ => return None,
        }
        match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat | Op::Sym => {}
            Op::Add | Op::Mul => {}
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    return None;
                }
                let c = arena.coeff_of(ch[1])?;
                let e = arena.coeff_to_i64(region_of(ch[1]), c)?;
                if e < 0 || e as u64 > MAX_EXPAND_EXPONENT {
                    return None;
                }
            }
            _ => return None,
        }
    }
    region
}

// ----------------------------------------------------------------------
// Opaque atoms and structural fast paths
// ----------------------------------------------------------------------

/// Small exponent of a `Pow`/coefficient leaf, resolved from its own region.
#[inline]
fn int_exp(arena: &Arena, id: ExprId) -> Option<i64> {
    let coeff = arena.coeff_of(id)?;
    arena.coeff_to_i64(region_of(id), coeff)
}

/// A maximal non-polynomial node that participates as an independent
/// indeterminate: any function/extension application, a power with a
/// non-integer exponent, or a non-numeric extension leaf.
#[inline]
fn is_opaque_atom(arena: &Arena, id: ExprId) -> bool {
    match arena.op(id) {
        Op::Fun | Op::Ext => true,
        Op::Pow => {
            let ch = arena.children_of(id);
            ch.len() != 2 || int_exp(arena, ch[1]).is_none()
        }
        _ => false,
    }
}

/// Visited-set with a stack-resident fast path; upgrades to a hash set only
/// for expressions that exceed the inline capacity.
enum Seen {
    Small(smallvec::SmallVec<[ExprId; 32]>),
    Large(HashSet<ExprId>),
}

impl Seen {
    #[inline]
    fn new() -> Self {
        Seen::Small(smallvec::SmallVec::new())
    }

    /// Returns `true` when `id` was not present before.
    #[inline]
    fn insert(&mut self, id: ExprId) -> bool {
        match self {
            Seen::Small(ids) => {
                if ids.contains(&id) {
                    return false;
                }
                if ids.len() == 32 {
                    let mut set = HashSet::with_capacity_and_hasher(64, Default::default());
                    set.extend(ids.iter().copied());
                    set.insert(id);
                    *self = Seen::Large(set);
                    return true;
                }
                ids.push(id);
                true
            }
            Seen::Large(set) => set.insert(id),
        }
    }
}

/// The generators of the native rational engine: every real symbol (sorted by
/// name) followed by every maximal opaque atom (sorted by `ExprId`).
///
/// Atoms are mapped directly to `MPoly` variable indices. No temporary symbol
/// is ever interned and no `xreplace` pass runs.
struct AtomGens {
    gens: Vec<ExprId>,
    atom_count: usize,
}

impl AtomGens {
    #[inline]
    fn convert(
        &self,
        arena: &Arena,
        region: RegionKind,
        expr: ExprId,
        ord: Ordering,
    ) -> Result<MPoly, zym_poly::mpoly::PolyError> {
        if self.atom_count == 0 {
            MPoly::from_dag_in_region(arena, region, expr, &self.gens, ord)
        } else {
            MPoly::from_dag_atoms_in_region(arena, region, expr, &self.gens, ord)
        }
    }
}

/// Collects the symbols and maximal opaque atoms reachable from `roots`.
fn atom_generators(arena: &Arena, roots: &[ExprId], region: RegionKind) -> AtomGens {
    let mut syms: Vec<SymbolId> = Vec::new();
    let mut atoms: Vec<ExprId> = Vec::new();
    let mut seen = Seen::new();
    let mut stack: Vec<ExprId> = roots.to_vec();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if is_opaque_atom(arena, id) {
            atoms.push(id);
            continue;
        }
        match arena.op(id) {
            Op::Sym => {
                let payload = arena.node(id).payload;
                if !syms.iter().any(|s| s.0 == payload) {
                    syms.push(SymbolId(payload));
                }
            }
            Op::Zero | Op::Int | Op::Rat => {}
            _ => stack.extend(arena.children_of(id).iter().copied()),
        }
    }
    syms.zym_stable_by(|a, b| arena.symbols.name(*a).cmp(arena.symbols.name(*b)));
    atoms.zym_stable_by_key(|a| a.0);
    let atom_count = atoms.len();
    let mut gens: Vec<ExprId> = syms.iter().map(|&s| arena.intern_sym(region, s)).collect();
    gens.extend(atoms);
    AtomGens { gens, atom_count }
}

/// Node budget for the shape scans behind the no-op fast paths.
///
/// The scans are deliberately allocation-free. Hash-consed expressions may
/// share subtrees, so the budget bounds the work on pathological DAGs; each
/// scan falls back to the conservative answer (do the real work / not flat)
/// when exceeded.
const SHAPE_SCAN_BUDGET: usize = 512;

/// `true` when the expression contains a negative integer power outside any
/// opaque atom, i.e. a denominator that `together` / `cancel` may handle.
fn contains_negative_power(arena: &Arena, root: ExprId) -> bool {
    let mut stack: smallvec::SmallVec<[ExprId; 16]> = smallvec::smallvec![root];
    let mut budget = SHAPE_SCAN_BUDGET;
    while let Some(id) = stack.pop() {
        budget = budget.saturating_sub(1);
        if budget == 0 {
            // Unknown shape: run the exact pathway rather than miss work.
            return true;
        }
        if is_opaque_atom(arena, id) {
            continue;
        }
        match arena.op(id) {
            Op::Pow => {
                let ch = arena.children_of(id);
                if let Some(e) = ch.get(1).and_then(|&e| int_exp(arena, e)) {
                    if e < 0 {
                        return true;
                    }
                    stack.push(ch[0]);
                }
            }
            Op::Add | Op::Mul => stack.extend(arena.children_of(id).iter().copied()),
            _ => {}
        }
    }
    false
}

/// One-pass summary of the shape facts the no-op fast paths need.
#[derive(Clone, Copy)]
struct Shape {
    /// Already an expanded polynomial tree (no distribution needed).
    flat: bool,
    /// A rational coefficient leaf occurs outside an opaque atom.
    has_rat: bool,
    /// A negative integer power occurs outside an opaque atom.
    has_neg_pow: bool,
}

/// Computes [`Shape`] in a single budgeted traversal.
fn poly_shape(arena: &Arena, root: ExprId) -> Shape {
    let mut shape = Shape {
        flat: true,
        has_rat: false,
        has_neg_pow: false,
    };
    let mut stack: smallvec::SmallVec<[ExprId; 16]> = smallvec::smallvec![root];
    let mut budget = SHAPE_SCAN_BUDGET;
    while let Some(id) = stack.pop() {
        budget = budget.saturating_sub(1);
        if budget == 0 {
            // Unknown shape: conservatively run the full pathway.
            return Shape {
                flat: false,
                has_rat: true,
                has_neg_pow: true,
            };
        }
        match arena.op(id) {
            Op::Zero | Op::Int | Op::Sym => {}
            Op::Rat => shape.has_rat = true,
            Op::Fun | Op::Ext | Op::Add => {
                stack.extend(arena.children_of(id).iter().copied());
            }
            Op::Mul => {
                for &c in arena.children_of(id) {
                    match arena.op(c) {
                        Op::Add | Op::Mul => shape.flat = false,
                        Op::Pow => {
                            let ch = arena.children_of(c);
                            if ch.len() != 2 {
                                shape.flat = false;
                            } else {
                                match int_exp(arena, ch[1]) {
                                    Some(e) if e > 0 => {
                                        if matches!(arena.op(ch[0]), Op::Add | Op::Mul | Op::Pow) {
                                            shape.flat = false;
                                        }
                                    }
                                    Some(_) => shape.flat = false,
                                    None => {}
                                }
                            }
                        }
                        _ => {}
                    }
                    stack.push(c);
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    shape.flat = false;
                } else {
                    match int_exp(arena, ch[1]) {
                        Some(e) if e > 0 => {
                            if !matches!(arena.op(ch[0]), Op::Sym | Op::Fun | Op::Ext) {
                                // A positive power of a sum or product needs
                                // the distribution pass.
                                shape.flat = false;
                            }
                            stack.push(ch[0]);
                        }
                        Some(e) => {
                            shape.flat = false;
                            if e < 0 {
                                shape.has_neg_pow = true;
                                // Nothing else matters once a denominator is
                                // present: both callers take their working
                                // path.
                                return shape;
                            }
                        }
                        None => stack.push(ch[0]),
                    }
                }
            }
        }
    }
    shape
}

/// `true` when the expression is already an expanded polynomial tree.
fn poly_is_flat(arena: &Arena, root: ExprId) -> bool {
    poly_shape(arena, root).flat
}

/// A single multiplicative factor that `together` can keep without expanding.
fn is_flat_factor(arena: &Arena, id: ExprId) -> bool {
    match arena.op(id) {
        Op::Zero | Op::Int | Op::Rat | Op::Sym | Op::Fun | Op::Ext => true,
        Op::Add => poly_is_flat(arena, id),
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return false;
            }
            match int_exp(arena, ch[1]) {
                Some(e) if e > 0 => matches!(arena.op(ch[0]), Op::Sym | Op::Fun | Op::Ext),
                Some(_) => false,
                None => true,
            }
        }
        Op::Mul => false,
    }
}

/// Splits a flat quotient into `(numerator, denominator)` without the
/// memoised recursive `rat_parts` traversal. `None` for shapes with nested
/// fractions, which need the full pass.
fn flat_quotient_parts(
    arena: &Arena,
    region: RegionKind,
    root: ExprId,
) -> Option<(ExprId, ExprId)> {
    match arena.op(root) {
        Op::Mul => {
            let mut nums: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
            let mut dens: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
            for &c in arena.children_of(root) {
                if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    if ch.len() == 2 {
                        if let Some(e) = int_exp(arena, ch[1]).filter(|&e| e < 0) {
                            if contains_negative_power(arena, ch[0]) {
                                return None;
                            }
                            let k = e.checked_neg()?;
                            dens.push(if k == 1 {
                                ch[0]
                            } else {
                                arena.pow(region, ch[0], arena.int(region, k))
                            });
                            continue;
                        }
                    }
                }
                // A factor with neither rationals nor non-positive powers has
                // no internal denominator, so it is already a numerator in
                // O(1); flatness only matters for expansion, which the caller
                // (hidden-zero engine / cancel_flat_pair) handles.
                let fraction_bits =
                    arena.meta(c).feat_mask & (FeatFlags::HAS_RAT | FeatFlags::HAS_NON_POS_INT_POW);
                if fraction_bits != 0 && !is_flat_factor(arena, c) {
                    return None;
                }
                nums.push(c);
            }
            Some((arena.mul(region, &nums), arena.mul(region, &dens)))
        }
        Op::Pow => {
            let ch = arena.children_of(root);
            if ch.len() != 2 {
                return None;
            }
            let e = int_exp(arena, ch[1]).filter(|&e| e < 0)?;
            if contains_negative_power(arena, ch[0]) {
                return None;
            }
            let k = e.checked_neg()?;
            let den = if k == 1 {
                ch[0]
            } else {
                arena.pow(region, ch[0], arena.int(region, k))
            };
            Some((ExprId::ONE, den))
        }
        _ => None,
    }
}

/// `num * den^-1` with exactly one clean numerator factor and one
/// single-power denominator. Returns existing ids, so the caller can probe
/// without entering a scratch scope.
fn simple_quotient(arena: &Arena, expr: ExprId) -> Option<(ExprId, ExprId)> {
    if arena.op(expr) != Op::Mul {
        return None;
    }
    let mut numerator: Option<ExprId> = None;
    let mut numerator_count = 0usize;
    let mut denominator: Option<ExprId> = None;
    for &child in arena.children_of(expr) {
        if arena.op(child) == Op::Pow {
            let children = arena.children_of(child);
            if children.len() == 2 {
                if let Some(exp) = int_exp(arena, children[1]) {
                    if exp == -1 {
                        if denominator.is_some() {
                            return None;
                        }
                        if arena.meta(children[0]).feat_mask & FeatFlags::HAS_NON_POS_INT_POW != 0 {
                            // Nested denominator such as `1/(1/x)`.
                            return None;
                        }
                        denominator = Some(children[0]);
                        continue;
                    }
                }
            }
        }
        if arena.meta(child).feat_mask & (FeatFlags::HAS_RAT | FeatFlags::HAS_NON_POS_INT_POW) != 0
        {
            return None;
        }
        numerator = Some(child);
        numerator_count += 1;
    }
    if numerator_count == 1 {
        Some((numerator?, denominator?))
    } else {
        None
    }
}

/// Top-level multiplicative split without any shape checks. Used by the
/// pre-scratch `cancel` pass, whose consumers treat an `Add` factor as opaqueand never descend into it.
fn quotient_parts_structural(
    arena: &Arena,
    region: RegionKind,
    root: ExprId,
) -> Option<(ExprId, ExprId)> {
    match arena.op(root) {
        Op::Mul => {
            let mut nums: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
            let mut dens: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
            for &c in arena.children_of(root) {
                if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    if ch.len() == 2 {
                        if let Some(e) = int_exp(arena, ch[1]).filter(|&e| e < 0) {
                            let k = e.checked_neg()?;
                            dens.push(if k == 1 {
                                ch[0]
                            } else {
                                arena.pow(region, ch[0], arena.int(region, k))
                            });
                            continue;
                        }
                    }
                }
                nums.push(c);
            }
            Some((arena.mul(region, &nums), arena.mul(region, &dens)))
        }
        Op::Pow => {
            let ch = arena.children_of(root);
            if ch.len() != 2 {
                return None;
            }
            let e = int_exp(arena, ch[1]).filter(|&e| e < 0)?;
            let k = e.checked_neg()?;
            let den = if k == 1 {
                ch[0]
            } else {
                arena.pow(region, ch[0], arena.int(region, k))
            };
            Some((ExprId::ONE, den))
        }
        _ => None,
    }
}

/// A quotient already in `together` normal form: fractions only occur as
/// top-level reciprocal factors, and no rational base hides a nested fraction.
fn is_flat_quotient(arena: &Arena, root: ExprId) -> bool {
    match arena.op(root) {
        Op::Mul => {
            for &c in arena.children_of(root) {
                let is_negative_pow = if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    ch.len() == 2 && matches!(int_exp(arena, ch[1]), Some(e) if e < 0)
                } else {
                    false
                };
                if is_negative_pow {
                    let ch = arena.children_of(c);
                    if contains_negative_power(arena, ch[0]) {
                        return false;
                    }
                } else if !is_flat_factor(arena, c) {
                    return false;
                }
            }
            true
        }
        Op::Pow => {
            let ch = arena.children_of(root);
            ch.len() == 2
                && matches!(int_exp(arena, ch[1]), Some(e) if e < 0)
                && !contains_negative_power(arena, ch[0])
        }
        _ => false,
    }
}

// ----------------------------------------------------------------------
// Factored denominators
// ----------------------------------------------------------------------

/// Inline capacity for a factored denominator (Kerr/RN rarely exceed four
/// distinct factors; `SmallVec` keeps the hot path allocation-free).
const DEN_INLINE: usize = 8;
type FactorVec = smallvec::SmallVec<[(ExprId, u32); DEN_INLINE]>;

#[inline]
fn factor_bump(out: &mut FactorVec, key: ExprId, e: u32) -> Option<()> {
    if let Some(entry) = out.iter_mut().find(|(k, _)| *k == key) {
        entry.1 = entry.1.checked_add(e)?;
    } else {
        out.push((key, e));
    }
    Some(())
}

#[inline]
fn factor_max(out: &mut FactorVec, key: ExprId, e: u32) -> Option<()> {
    if let Some(entry) = out.iter_mut().find(|(k, _)| *k == key) {
        entry.1 = entry.1.max(e);
    } else {
        out.push((key, e));
    }
    Some(())
}

#[inline]
fn factor_get(factors: &[(ExprId, u32)], key: ExprId) -> u32 {
    factors
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, e)| *e)
        .unwrap_or(0)
}

/// Cheap deterministic negative-leading test used to normalise `1 - x` and
/// `x - 1` to the same structural factor key.
fn term_is_negative(arena: &Arena, id: ExprId) -> bool {
    match arena.op(id) {
        Op::Int | Op::Rat => arena
            .coeff_of(id)
            .map(|c| arena.coeff_is_negative(region_of(id), c))
            .unwrap_or(false),
        Op::Mul => match arena.children_of(id).first() {
            Some(&c) if matches!(arena.op(c), Op::Int | Op::Rat) => term_is_negative(arena, c),
            _ => false,
        },
        Op::Pow => {
            let ch = arena.children_of(id);
            match ch.get(1).and_then(|&e| int_exp(arena, e)) {
                Some(e) if e.rem_euclid(2) == 1 => term_is_negative(arena, ch[0]),
                _ => false,
            }
        }
        _ => false,
    }
}

/// `true` when `id` is best represented with a negated key (`1 - x` -> sign
/// `-1`, key `x - 1`). The result is always exact: a caller that flips the key
/// also multiplies the numerator by the same sign.
fn is_negative_leading(arena: &Arena, id: ExprId) -> bool {
    if arena.op(id) != Op::Add {
        return term_is_negative(arena, id);
    }
    let mut has_nonconstant = false;
    let mut all_nonconstant_negative = true;
    let mut all_constant_negative = true;
    for &c in arena.children_of(id) {
        let constant = matches!(arena.op(c), Op::Int | Op::Rat);
        let negative = term_is_negative(arena, c);
        if constant {
            if !negative {
                all_constant_negative = false;
            }
        } else {
            has_nonconstant = true;
            if !negative {
                all_nonconstant_negative = false;
            }
        }
    }
    if has_nonconstant {
        all_nonconstant_negative
    } else {
        all_constant_negative
    }
}

/// Exact structural negation that stays in canonical form: negation is
/// distributed over a sum so `-(1 - x)` becomes `x - 1` (not `-1*(1 - x)`).
fn negate_normalized(arena: &Arena, region: RegionKind, id: ExprId) -> ExprId {
    match arena.op(id) {
        Op::Int | Op::Rat => arena.neg(region, id),
        Op::Add => {
            let terms: Vec<ExprId> = arena
                .children_of(id)
                .iter()
                .map(|&c| negate_normalized(arena, region, c))
                .collect();
            arena.add(region, &terms)
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return arena.neg(region, id);
            }
            match int_exp(arena, ch[1]) {
                Some(e) if e.rem_euclid(2) == 0 => id,
                Some(_) => arena.neg(region, arena.pow(region, ch[0], ch[1])),
                None => arena.neg(region, id),
            }
        }
        _ => arena.neg(region, id),
    }
}

/// `sqrt(id)` when `id` is a visible perfect square (`x^2`, `4*x^2`, `1`).
fn visible_sqrt(arena: &Arena, region: RegionKind, id: ExprId) -> Option<ExprId> {
    match arena.op(id) {
        Op::Int => {
            let v = int_exp(arena, id)?;
            if v < 0 {
                return None;
            }
            let r = (v as f64).sqrt() as i64;
            if r * r == v {
                Some(arena.int(region, r))
            } else {
                None
            }
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() == 2 && int_exp(arena, ch[1]) == Some(2) {
                Some(ch[0])
            } else {
                None
            }
        }
        Op::Mul => {
            let mut coeff = 1i64;
            let mut rest: Vec<ExprId> = Vec::new();
            for &c in arena.children_of(id) {
                match arena.op(c) {
                    Op::Int => {
                        let v = int_exp(arena, c)?;
                        if v < 0 {
                            return None;
                        }
                        coeff = coeff.checked_mul(v)?;
                    }
                    Op::Pow => {
                        let ch = arena.children_of(c);
                        if ch.len() == 2 && int_exp(arena, ch[1]) == Some(2) {
                            rest.push(ch[0]);
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            let r = (coeff as f64).sqrt() as i64;
            if r * r != coeff {
                return None;
            }
            rest.push(arena.int(region, r));
            Some(arena.mul(region, &rest))
        }
        _ => None,
    }
}

/// Factors a two-term difference of squares `a^2 - b^2` into `(a-b)(a+b)`.
///
/// This is the one factorization `together` performs structurally: it is
/// cheap, exact, and covers `x^2 - 1`, `r^2 - a^2`, ... without ever invoking
/// the multivariate factorizer on an expanded denominator.
fn split_difference_of_squares(
    arena: &Arena,
    region: RegionKind,
    add: ExprId,
) -> Option<(ExprId, ExprId)> {
    let terms = arena.children_of(add);
    if terms.len() != 2 {
        return None;
    }
    let (mut pos, mut neg) = (terms[0], terms[1]);
    if term_is_negative(arena, pos) {
        std::mem::swap(&mut pos, &mut neg);
    }
    if !term_is_negative(arena, neg) {
        return None;
    }
    let neg_abs = negate_normalized(arena, region, neg);
    let a = visible_sqrt(arena, region, pos)?;
    let b = visible_sqrt(arena, region, neg_abs)?;
    if a == b || a == ExprId::ZERO || b == ExprId::ZERO {
        return None;
    }
    let diff = arena.sub(region, a, b);
    let sum = arena.add(region, &[a, b]);
    Some((diff, sum))
}

/// Accumulates a factored denominator.
struct DenSplit {
    factors: FactorVec,
    coeff: i128,
    negative: bool,
}

impl DenSplit {
    fn new() -> Self {
        Self {
            factors: FactorVec::new(),
            coeff: 1,
            negative: false,
        }
    }

    fn push_factor(
        &mut self,
        arena: &Arena,
        region: RegionKind,
        base: ExprId,
        mult: u32,
        normalize_sign: bool,
        factor_squares: bool,
    ) -> Option<()> {
        let (key, flip) = if normalize_sign && is_negative_leading(arena, base) {
            (negate_normalized(arena, region, base), true)
        } else {
            (base, false)
        };
        if flip && mult % 2 == 1 {
            self.negative = !self.negative;
        }
        if factor_squares && arena.op(key) == Op::Add {
            if let Some((f1, f2)) = split_difference_of_squares(arena, region, key) {
                factor_bump(&mut self.factors, f1, mult)?;
                factor_bump(&mut self.factors, f2, mult)?;
                return Some(());
            }
        }
        factor_bump(&mut self.factors, key, mult)
    }

    fn add_numeric(&mut self, value: i64, mult: u32) -> Option<()> {
        if value == 0 {
            return None;
        }
        if value < 0 && mult % 2 == 1 {
            self.negative = !self.negative;
        }
        let v = (value.unsigned_abs() as i128).checked_pow(mult)?;
        self.coeff = self.coeff.checked_mul(v)?;
        Some(())
    }

    /// Splits `den` into prime structural factors. Returns `false` for shapes
    /// that need the generic path (e.g. a rational leaf inside the
    /// denominator).
    fn consume(
        &mut self,
        arena: &Arena,
        region: RegionKind,
        den: ExprId,
        normalize_sign: bool,
        factor_squares: bool,
    ) -> bool {
        let mut stack: smallvec::SmallVec<[(ExprId, u32); 16]> = smallvec::smallvec![(den, 1)];
        while let Some((id, mult)) = stack.pop() {
            match arena.op(id) {
                Op::Zero => return false,
                Op::Int => {
                    let Some(v) = int_exp(arena, id) else {
                        return false;
                    };
                    if self.add_numeric(v, mult).is_none() {
                        return false;
                    }
                }
                Op::Rat => return false,
                Op::Mul => {
                    for &c in arena.children_of(id) {
                        stack.push((c, mult));
                    }
                }
                Op::Pow => {
                    let ch = arena.children_of(id);
                    if ch.len() != 2 {
                        return false;
                    }
                    let Some(e) = int_exp(arena, ch[1]) else {
                        return false;
                    };
                    if e <= 0 {
                        return false;
                    }
                    let Some(m) = (e as u32).checked_mul(mult) else {
                        return false;
                    };
                    if arena.op(ch[0]) == Op::Mul {
                        for &c in arena.children_of(ch[0]) {
                            stack.push((c, m));
                        }
                    } else if matches!(arena.op(ch[0]), Op::Int | Op::Rat) {
                        // A numeric power on its own: fold it.
                        let Some(v) = int_exp(arena, ch[0]) else {
                            return false;
                        };
                        if self.add_numeric(v, m).is_none() {
                            return false;
                        }
                    } else if self
                        .push_factor(arena, region, ch[0], m, normalize_sign, factor_squares)
                        .is_none()
                    {
                        return false;
                    }
                }
                _ => {
                    if self
                        .push_factor(arena, region, id, mult, normalize_sign, factor_squares)
                        .is_none()
                    {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn coeff_from_i128(arena: &Arena, region: RegionKind, v: i128) -> Coeff8 {
    Coeff8::from_i128(v, arena.big_for(region))
}

fn coeff_lcm(a: Coeff8, b: Coeff8, big: &BigArena) -> Option<Coeff8> {
    let g = a.gcd(b, big)?;
    let q = a.div_exact(g, big)?;
    Some(q.mul(b, big))
}

/// Flattens one numerator term into a monomial factor map over the same
/// `ExprId` keys the denominator split uses. Non-multiplicative nodes (sums,
/// functions, symbolic powers) are opaque factors.
fn term_monomial(
    arena: &Arena,
    term: ExprId,
    out: &mut smallvec::SmallVec<[(ExprId, u32); 8]>,
) -> bool {
    let mut stack: smallvec::SmallVec<[(ExprId, u32); 16]> = smallvec::smallvec![(term, 1)];
    while let Some((id, mult)) = stack.pop() {
        match arena.op(id) {
            Op::Zero => return false,
            Op::Int | Op::Rat | Op::Sym | Op::Fun | Op::Ext | Op::Add => {
                if factor_bump(out, id, mult).is_none() {
                    return false;
                }
            }
            Op::Mul => {
                for &c in arena.children_of(id) {
                    stack.push((c, mult));
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    return false;
                }
                match int_exp(arena, ch[1]) {
                    Some(e) if e > 0 => {
                        let Some(m) = (e as u32).checked_mul(mult) else {
                            return false;
                        };
                        if arena.op(ch[0]) == Op::Mul {
                            for &c in arena.children_of(ch[0]) {
                                stack.push((c, m));
                            }
                        } else if factor_bump(out, ch[0], m).is_none() {
                            return false;
                        }
                    }
                    Some(_) => return false,
                    None => {
                        if factor_bump(out, id, mult).is_none() {
                            return false;
                        }
                    }
                }
            }
        }
    }
    true
}

/// Cancels a denominator that is a pure monomial over symbols / opaque atoms
/// directly against every numerator term.
///
/// Returns `Some` exactly when the denominator has this shape; the returned
/// pair is then fully reduced with respect to it (a zero minimum exponent means
/// the monomial is coprime and no polynomial GCD can find anything). This is
/// the `a(t)^2 * r^2 * sin(theta)^2` fast path: no `MPoly` conversion, no
/// `zym_factor::gcd`, no expansion.
fn try_monomial_cancel(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
) -> Option<(ExprId, ExprId, bool)> {
    if num == ExprId::ZERO {
        return Some((ExprId::ZERO, ExprId::ONE, true));
    }
    // An unexpanded term (an Add behind a Mul/Pow factor) can be a hidden
    // zero or carry a hidden monomial factor; the structural term-wise scan
    // below would misclassify it as coprime. Let the exact GCD path decide.
    if hidden_zero::has_unexpanded_terms(arena, num) {
        return None;
    }
    let mut split = DenSplit::new();
    if !split.consume(arena, region, den, false, false) {
        return None;
    }
    // A numeric scale is handled by the polynomial route; sums are not
    // monomials and must keep their factored/GCD treatment.
    if split.coeff != 1 || split.negative {
        return None;
    }
    if split
        .factors
        .iter()
        .any(|&(b, _)| matches!(arena.op(b), Op::Add | Op::Mul))
    {
        return None;
    }
    if split.factors.is_empty() {
        return Some((num, ExprId::ONE, true));
    }
    let terms: smallvec::SmallVec<[ExprId; 16]> = if arena.op(num) == Op::Add {
        arena.children_of(num).iter().copied().collect()
    } else {
        smallvec::smallvec![num]
    };
    let mut monos: Vec<smallvec::SmallVec<[(ExprId, u32); 8]>> = Vec::with_capacity(terms.len());
    for &t in &terms {
        let mut m = smallvec::SmallVec::new();
        if !term_monomial(arena, t, &mut m) {
            return None;
        }
        monos.push(m);
    }
    let mut mins: smallvec::SmallVec<[u32; 8]> = smallvec::smallvec![u32::MAX; split.factors.len()];
    for m in &monos {
        for (i, &(key, _)) in split.factors.iter().enumerate() {
            mins[i] = mins[i].min(factor_get(m, key));
        }
    }
    if mins.iter().all(|&m| m == 0) {
        // No factor divides every term: the denominator is coprime.
        return Some((num, den, false));
    }
    let mut new_terms: Vec<ExprId> = Vec::with_capacity(terms.len());
    let mut rebuilt: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
    for m in monos.iter() {
        rebuilt.clear();
        for &(key, e) in m.iter() {
            let reduce = split
                .factors
                .iter()
                .position(|&(k, _)| k == key)
                .map(|i| mins[i])
                .unwrap_or(0);
            let left = e.saturating_sub(reduce);
            if left == 0 {
                continue;
            }
            rebuilt.push(if left == 1 {
                key
            } else {
                arena.pow(region, key, arena.int(region, left as i64))
            });
        }
        new_terms.push(if rebuilt.is_empty() {
            ExprId::ONE
        } else {
            arena.mul(region, &rebuilt)
        });
    }
    let new_num = arena.add(region, &new_terms);
    let mut den_factors: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
    for (i, &(key, e)) in split.factors.iter().enumerate() {
        let left = e.saturating_sub(mins[i]);
        if left > 0 {
            den_factors.push(if left == 1 {
                key
            } else {
                arena.pow(region, key, arena.int(region, left as i64))
            });
        }
    }
    let new_den = arena.mul(region, &den_factors);
    Some((new_num, new_den, true))
}

/// A term's numerator plus its factored denominator.
struct TermParts {
    num: ExprId,
    coeff_den: Coeff8,
    den: FactorVec,
    negative: bool,
}

/// Splits one expanded term into numerator and factored denominator.
fn term_parts(arena: &Arena, region: RegionKind, term: ExprId) -> Option<TermParts> {
    let (num, den) = num_den(arena, region, term);
    let mut split = DenSplit::new();
    if !split.consume(arena, region, den, true, true) {
        return None;
    }
    let coeff_den = coeff_from_i128(arena, region, split.coeff);
    if coeff_den.is_zero(arena.big_for(region)) {
        return None;
    }
    Some(TermParts {
        num,
        coeff_den,
        den: split.factors,
        negative: split.negative,
    })
}

/// Builds a scaled numerator term. The product is deliberately left
/// unexpanded, matching the historical `together` DAG and keeping the
/// numerator cheap to assemble; `cancel` / `expand` distribute on demand.
fn scaled_term(arena: &Arena, region: RegionKind, factors: &[ExprId]) -> ExprId {
    arena.mul(region, factors)
}

/// Structural common-denominator combination: factor-wise LCM over
/// hash-consed denominator factors, never expanding the denominator product.
fn together_factored(arena: &Arena, expanded: ExprId) -> Option<ExprId> {
    let region = base_region();
    if arena.op(expanded) != Op::Add {
        return Some(expanded);
    }
    let terms = arena.children_of(expanded);
    let big = arena.big_for(region);
    let mut parts: Vec<TermParts> = Vec::with_capacity(terms.len());
    let mut lcm: FactorVec = FactorVec::new();
    let mut lcm_coeff = Coeff8::ONE;
    for &t in terms {
        let p = term_parts(arena, region, t)?;
        lcm_coeff = coeff_lcm(lcm_coeff, p.coeff_den, big)?;
        for &(k, e) in &p.den {
            factor_max(&mut lcm, k, e)?;
        }
        parts.push(p);
    }
    // Build the factored common denominator once. `base_nodes[j]` is the
    // factor and `pow_nodes[j]` its `max`-th power, reused for the terms that
    // are missing the whole power.
    let mut base_nodes: Vec<ExprId> = Vec::with_capacity(lcm.len());
    let mut pow_nodes: Vec<ExprId> = Vec::with_capacity(lcm.len());
    for &(key, max) in &lcm {
        base_nodes.push(key);
        pow_nodes.push(if max == 1 {
            key
        } else {
            arena.pow(region, key, arena.int(region, max as i64))
        });
    }
    let mut den_factors: Vec<ExprId> = pow_nodes.clone();
    if !lcm_coeff.is_one(big) {
        den_factors.push(arena.intern_int(region, lcm_coeff));
    }
    let d_expr = arena.mul(region, &den_factors);

    let mut nums: Vec<ExprId> = Vec::with_capacity(parts.len());
    let mut factors: smallvec::SmallVec<[ExprId; 8]> = smallvec::SmallVec::new();
    for p in &parts {
        factors.clear();
        factors.push(p.num);
        if p.negative {
            factors.push(arena.int(region, -1));
        }
        for (j, &(key, max)) in lcm.iter().enumerate() {
            let have = factor_get(&p.den, key);
            if max > have {
                let e = max - have;
                factors.push(if e == max {
                    pow_nodes[j]
                } else if e == 1 {
                    base_nodes[j]
                } else {
                    arena.pow(region, key, arena.int(region, e as i64))
                });
            }
        }
        if p.coeff_den != lcm_coeff {
            let scale = lcm_coeff.div_exact(p.coeff_den, big)?;
            if !scale.is_one(big) {
                factors.push(arena.intern_int(region, scale));
            }
        }
        nums.push(scaled_term(arena, region, &factors));
    }
    let n_expr = arena.add(region, &nums);
    Some(mul_inv(arena, n_expr, d_expr))
}

/// Expanded traversal with a memo, used instead of allocating a `Rewriter`
/// and a rule database per call. Fun/Ext children are still expanded (their
/// arguments are ordinary expressions); only the distribution rules are
/// specialised.
fn expand_bottom_up(arena: &Arena, region: RegionKind, root: ExprId) -> ExprId {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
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
        let out = match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat | Op::Sym => id,
            Op::Add => {
                let mut changed = false;
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                for &c in children {
                    let nc = memo.get(&c).copied().unwrap_or(c);
                    changed |= nc != c;
                    new_children.push(nc);
                }
                if changed {
                    arena.add(region, &new_children)
                } else {
                    id
                }
            }
            Op::Mul => {
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                for &c in children {
                    new_children.push(memo.get(&c).copied().unwrap_or(c));
                }
                expand_mul(arena, region, &new_children)
            }
            Op::Pow => {
                if children.len() != 2 {
                    id
                } else {
                    let base = memo.get(&children[0]).copied().unwrap_or(children[0]);
                    let exp = memo.get(&children[1]).copied().unwrap_or(children[1]);
                    // `0^negative` is undefined; leave it alone instead of
                    // materializing an invalid reciprocal.
                    let undefined = arena.op(base) == Op::Zero
                        && crate::engine::expr_rational(arena, exp)
                            .map(|(n, _)| n <= 0)
                            .unwrap_or(false);
                    if undefined {
                        id
                    } else {
                        expand_pow(arena, region, base, exp)
                    }
                }
            }
            Op::Fun | Op::Ext => {
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                let mut changed = false;
                for &c in children {
                    let nc = memo.get(&c).copied().unwrap_or(c);
                    changed |= nc != c;
                    new_children.push(nc);
                }
                if changed {
                    crate::engine::rebuild_node(arena, region, id, &new_children)
                } else {
                    id
                }
            }
        };
        memo.insert(id, out);
    }
    memo.get(&root).copied().unwrap_or(root)
}

/// Expansion for `together`: the numerator distributes normally, but the base
/// of a negative power is a **denominator factor** and keeps its shape.
///
/// Expanding `(Σ² Δ)^-1` into `Σ_expanded^-2 * Δ^-1` is exactly the exponential
/// blow-up the factored LCM avoids: `Σ = r² + a²cos²θ` squared is already a
/// six-term polynomial, and its square a much larger one. Inside a reciprocal
/// the traversal therefore rebuilds products and powers verbatim (only
/// expanding nested fraction structure), so `together` sees `Σ²` and `Δ` as
/// the factors the author wrote.
fn expand_for_together(arena: &Arena, region: RegionKind, root: ExprId) -> ExprId {
    let mut memo: HashMap<(ExprId, bool), ExprId> = HashMap::default();
    let mut stack: Vec<(ExprId, usize, bool)> = vec![(root, 0, false)];
    while let Some(&(id, next, in_den)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            // A reciprocal's base is a denominator product; the exponent is an
            // ordinary numerator. Function arguments are ordinary expressions.
            let child_den = if in_den {
                arena.op(id) != Op::Fun && arena.op(id) != Op::Ext
            } else if arena.op(id) == Op::Pow && children.len() == 2 {
                if next == 0 {
                    int_exp(arena, children[1]).map(|e| e < 0).unwrap_or(false)
                } else {
                    false
                }
            } else {
                false
            };
            if c != id && !memo.contains_key(&(c, child_den)) {
                stack.push((c, 0, child_den));
            }
            continue;
        }
        stack.pop();
        let out = match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat | Op::Sym => id,
            Op::Fun | Op::Ext => {
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                let mut changed = false;
                for &c in children {
                    let nc = memo.get(&(c, false)).copied().unwrap_or(c);
                    changed |= nc != c;
                    new_children.push(nc);
                }
                if changed {
                    crate::engine::rebuild_node(arena, region, id, &new_children)
                } else {
                    id
                }
            }
            Op::Add => {
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                let mut changed = false;
                for &c in children {
                    let nc = memo.get(&(c, in_den)).copied().unwrap_or(c);
                    changed |= nc != c;
                    new_children.push(nc);
                }
                if changed {
                    arena.add(region, &new_children)
                } else {
                    id
                }
            }
            Op::Mul => {
                let mut new_children: Vec<ExprId> = Vec::with_capacity(children.len());
                let mut changed = false;
                for &c in children {
                    let nc = memo.get(&(c, in_den)).copied().unwrap_or(c);
                    changed |= nc != c;
                    new_children.push(nc);
                }
                if in_den {
                    // Keep the denominator product factored: no distribution
                    // over sums.
                    if changed {
                        arena.mul(region, &new_children)
                    } else {
                        id
                    }
                } else {
                    expand_mul(arena, region, &new_children)
                }
            }
            Op::Pow => {
                if children.len() != 2 {
                    id
                } else {
                    let exp_id = children[1];
                    let negative = int_exp(arena, exp_id).map(|e| e < 0).unwrap_or(false);
                    let base_mode = in_den || negative;
                    let base = memo
                        .get(&(children[0], base_mode))
                        .copied()
                        .unwrap_or(children[0]);
                    let exp = memo.get(&(exp_id, false)).copied().unwrap_or(exp_id);
                    if in_den {
                        // A factor (including `Σ²`) stays a factor.
                        if base == children[0] && exp == exp_id {
                            id
                        } else {
                            arena.pow(region, base, exp)
                        }
                    } else {
                        let undefined = arena.op(base) == Op::Zero
                            && crate::engine::expr_rational(arena, exp)
                                .map(|(n, _)| n <= 0)
                                .unwrap_or(false);
                        if undefined {
                            id
                        } else {
                            expand_pow(arena, region, base, exp)
                        }
                    }
                }
            }
        };
        memo.insert((id, in_den), out);
    }
    memo.get(&(root, false)).copied().unwrap_or(root)
}

/// Exact expansion: distributes `Mul` over `Add`, expands non-negative
/// integer powers (up to [`MAX_EXPAND_EXPONENT`]) and reassociates through the
/// canonical constructors. The result is promoted to the base region.
///
/// A whole-expression pure polynomial is expanded through [`MPoly`] (binary
/// exponentiation + the Johnson multiplier) and materialized once, which
/// avoids re-interning every intermediate monomial in the generic DAG pass.
pub fn expand(arena: &Arena, expr: ExprId) -> ExprId {
    let _stage = zym_core::timer("r1.expand");
    // An already-flat polynomial needs no distribution: return it unchanged
    // (promoting a scratch expression as usual).
    if poly_is_flat(arena, expr) {
        return if expr.is_scratch() {
            arena.promote_to_base(expr)
        } else {
            expr
        };
    }
    // A pathological expansion can exhaust the chunked arena; returning the
    // input unchanged is value-preserving and keeps the caller alive.
    if !arena.has_headroom(64) {
        return expr;
    }
    let _scratch = zym_core::ScratchScope::enter(arena);
    if let Some(poly_region) = pure_poly_region(arena, expr) {
        let syms = collect_symbols(arena, &[expr]);
        // `MPolyCtx` requires at least one generator; constant-only
        // expressions are already canonical and need no distribution.
        if !syms.is_empty() {
            let gens = symbol_generators(arena, &syms, poly_region);
            // DegRevLex carries the total degree, so the multiplication
            // router can use the degree-sliced exact array kernel. `to_dag`
            // canonicalises through one `add`, so the term order here does
            // not affect the returned DAG.
            if let Ok(poly) =
                MPoly::from_dag_in_region(arena, poly_region, expr, &gens, Ordering::DegRevLex)
            {
                // A base-region input can be expanded straight into Base,
                // skipping a full scratch-to-base promotion of every term.
                if poly_region == RegionKind::Base {
                    return poly.to_dag(arena, RegionKind::Base, &gens);
                }
                let out = poly.to_dag(arena, RegionKind::Scratch, &gens);
                return arena.promote_to_base(out);
            }
        }
    }
    // One memoised bottom-up pass expands every child before its parent, so a
    // power that produces products of sums is fully distributed by
    // `expand_pow`. (The old generic path re-ran a full rewriter up to five
    // times and allocated a `RuleDb` per call.)
    //
    // Reconstruction happens in Scratch, exactly like the old `Rewriter`
    // default: intermediate big coefficients are then reclaimed by
    // `reset_scratch` instead of accumulating in `base_big`, and promotion
    // content-dedupes the final values.
    let out = expand_bottom_up(arena, RegionKind::Scratch, expr);
    arena.promote_to_base(out)
}

/// Splits an expression into `(numerator, denominator)` without expanding.
pub(crate) fn num_den(arena: &Arena, region: RegionKind, root: ExprId) -> (ExprId, ExprId) {
    let mut memo: HashMap<ExprId, (ExprId, ExprId)> = HashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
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
        let pair = match node.op() {
            Op::Zero => (ExprId::ZERO, ExprId::ONE),
            Op::Int => (id, ExprId::ONE),
            Op::Rat => {
                let text = arena.coeff_to_string(arena.coeff_of(id).expect("rat"));
                let big = arena.big_for(region);
                let make = |part: &str| -> Option<ExprId> {
                    let value: Integer = part.trim().parse().ok()?;
                    let coeff = BigVal::from_parts(value, Integer::from(1u32))?;
                    Some(arena.intern_int(region, Coeff8::demote(coeff, big)))
                };
                match text.split_once('/') {
                    // Arbitrary-precision parts must not be truncated through
                    // `i64`: a 1/10^27 coefficient previously became 1/1 and
                    // silently dropped its denominator.
                    Some((n, d)) => match (make(n), make(d)) {
                        (Some(n), Some(d)) => (n, d),
                        _ => (id, ExprId::ONE),
                    },
                    None => (id, ExprId::ONE),
                }
            }
            Op::Sym | Op::Fun | Op::Ext => (id, ExprId::ONE),
            Op::Add => {
                let terms = arena.children_of(id);
                let mut nums = Vec::with_capacity(terms.len());
                let mut dens = Vec::with_capacity(terms.len());
                let mut trivial = true;
                for &t in terms {
                    let (n, d) = memo.get(&t).copied().unwrap_or((t, ExprId::ONE));
                    trivial &= d == ExprId::ONE;
                    nums.push(n);
                    dens.push(d);
                }
                if trivial {
                    // No term carries a denominator, so the sum is already
                    // `N/1`: skip the `k` cross-multiplications wholesale.
                    (arena.add(region, &nums), ExprId::ONE)
                } else {
                    // N = sum_i n_i * prod_{j != i} d_j ; D = prod_j d_j
                    let mut num_terms = Vec::with_capacity(terms.len());
                    for i in 0..terms.len() {
                        let mut factors = vec![nums[i]];
                        for (j, &dj) in dens.iter().enumerate() {
                            if i != j {
                                factors.push(dj);
                            }
                        }
                        num_terms.push(arena.mul(region, &factors));
                    }
                    (arena.add(region, &num_terms), arena.mul(region, &dens))
                }
            }
            Op::Mul => {
                let mut nums = Vec::new();
                let mut dens = Vec::new();
                let mut trivial = true;
                for &c in arena.children_of(id) {
                    let (n, d) = memo.get(&c).copied().unwrap_or((c, ExprId::ONE));
                    trivial &= d == ExprId::ONE;
                    nums.push(n);
                    dens.push(d);
                }
                if trivial {
                    // Every factor is `n_i/1`, so only the numerator product
                    // has to be rebuilt.
                    (arena.mul(region, &nums), ExprId::ONE)
                } else {
                    (arena.mul(region, &nums), arena.mul(region, &dens))
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    (id, ExprId::ONE)
                } else if let Some(c) = arena.coeff_of(ch[1]) {
                    match arena.coeff_to_i64(region_of(ch[1]), c) {
                        Some(k) if k < 0 => {
                            let pos = arena.pow(region, ch[0], arena.int(region, -k));
                            (ExprId::ONE, pos)
                        }
                        Some(_) => (id, ExprId::ONE),
                        None => (id, ExprId::ONE),
                    }
                } else {
                    (id, ExprId::ONE)
                }
            }
        };
        memo.insert(id, pair);
    }
    memo.get(&root).copied().unwrap_or((root, ExprId::ONE))
}

fn poly_is_constant(p: &MPoly) -> bool {
    p.len() == 0 || (p.len() == 1 && p.exps_of(0).iter().all(|&e| e == 0))
}

/// Splits an expression into `(numerator, denominator)` with repeated
/// denominators collected once.
///
/// [`num_den`] multiplies every term by the *products* of the other
/// denominators, so a denominator shared by `k` terms enters as `d^k`. The
/// terms of each distinct denominator are summed first, which keeps the result
/// at `d^1` for `1/(x-1) + x/(x-1) + 1/(x+1)` without factoring anything.
fn num_den_combined(arena: &Arena, region: RegionKind, expr: ExprId) -> (ExprId, ExprId) {
    if arena.op(expr) != Op::Add {
        return num_den(arena, region, expr);
    }
    let mut dens: Vec<ExprId> = Vec::new();
    let mut nums: Vec<Vec<ExprId>> = Vec::new();
    for &t in arena.children_of(expr) {
        let (n, d) = num_den(arena, region, t);
        match dens.iter().position(|&e| e == d) {
            Some(i) => nums[i].push(n),
            None => {
                dens.push(d);
                nums.push(vec![n]);
            }
        }
    }
    let mut parts = Vec::with_capacity(dens.len());
    for (&d, ns) in dens.iter().zip(nums.iter()) {
        let n = arena.add(region, ns);
        if d == ExprId::ONE {
            parts.push(n);
        } else {
            let inv = arena.pow(region, d, arena.int(region, -1));
            parts.push(arena.mul(region, &[n, inv]));
        }
    }
    num_den(arena, region, arena.add(region, &parts))
}

/// Cancels equal bases between the positive- and negative-exponent factors of
/// a top-level product, returning `(numerator, denominator)`.
///
/// `P·G·(Q·G)^-1` reduces to `(P, Q)` without expanding either side: factors
/// are grouped by their hash-consed `ExprId` base, exponents are added, and a
/// base that occurs with both signs is rewritten with the leftover exponent.
/// `Pow` of a product is distributed over its children first so `(Q·G)^-1`
/// exposes `G^-1`. Returns `None` when no exponent actually cancels, so the
/// caller keeps its existing behaviour for inputs that are not products.
pub(crate) fn cancel_common_factors(
    arena: &Arena,
    region: RegionKind,
    expr: ExprId,
) -> Option<(ExprId, ExprId)> {
    let mut bases: Vec<ExprId> = Vec::new();
    let mut exps: Vec<i128> = Vec::new();
    let mut has_pos: Vec<bool> = Vec::new();
    let mut has_neg: Vec<bool> = Vec::new();
    let mut index: HashMap<ExprId, usize> = HashMap::default();
    let mut stack: Vec<(ExprId, i128)> = vec![(expr, 1)];
    while let Some((id, scale)) = stack.pop() {
        if scale == 0 {
            continue;
        }
        let node = arena.node(id);
        match node.op() {
            Op::Mul => {
                for &c in arena.children_of(id) {
                    stack.push((c, scale));
                }
                continue;
            }
            Op::Pow if !node.is_leaf() => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    if let Some(e) = arena
                        .coeff_of(ch[1])
                        .and_then(|c| arena.coeff_to_i64(region_of(ch[1]), c))
                    {
                        let e = scale.checked_mul(e as i128)?;
                        if arena.op(ch[0]) == Op::Mul {
                            // `(a·b)^k = a^k·b^k` for integer `k`.
                            for &c in arena.children_of(ch[0]) {
                                stack.push((c, e));
                            }
                            continue;
                        }
                    }
                }
            }
            _ => {}
        }
        let slot = match index.get(&id) {
            Some(&slot) => slot,
            None => {
                index.insert(id, bases.len());
                bases.push(id);
                exps.push(0);
                has_pos.push(false);
                has_neg.push(false);
                bases.len() - 1
            }
        };
        exps[slot] = exps[slot].checked_add(scale)?;
        if scale > 0 {
            has_pos[slot] = true;
        } else {
            has_neg[slot] = true;
        }
    }
    if !(0..bases.len()).any(|i| has_pos[i] && has_neg[i]) {
        return None;
    }
    let mut num_parts: Vec<ExprId> = Vec::new();
    let mut den_parts: Vec<ExprId> = Vec::new();
    for (i, &base) in bases.iter().enumerate() {
        let e = exps[i];
        if e == 0 {
            continue;
        }
        let k = e.unsigned_abs();
        let part = if k == 1 {
            base
        } else {
            arena.pow(region, base, arena.int(region, i64::try_from(k).ok()?))
        };
        if e > 0 {
            num_parts.push(part);
        } else {
            den_parts.push(part);
        }
    }
    let num = if num_parts.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(region, &num_parts)
    };
    let den = if den_parts.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(region, &den_parts)
    };
    Some((num, den))
}

/// Observable outcome of the guarded [`cancel_with_status`] path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelStatus {
    /// The exact cancellation pipeline ran (whether or not a factor cancelled).
    Exact,
    /// A large pair was screened at sample points and left structurally intact.
    CoprimeScreened,
    /// The input exceeds [`CANCEL_MAX_OPS`]; nothing was cancelled.
    SkippedOpsLimit,
    /// The polynomial pair exceeds [`CANCEL_MAX_TERMS`]; nothing was cancelled.
    SkippedTermsLimit,
}

/// Maximum `count_ops` accepted by the guarded cancellation path.
pub const CANCEL_MAX_OPS: usize = 4096;
/// Maximum combined term count accepted by the guarded GCD path.
pub const CANCEL_MAX_TERMS: usize = 400;

/// Cancels common polynomial factors of a rational expression.
///
/// `(x^2 - y^2) / (x - y)` becomes `x + y`; the result is promoted to the
/// base region. If a side is not polynomial the input is returned expanded
/// but otherwise untouched.
///
/// Factors that cancel by hash-consed base identity (`P·G·(Q·G)^-1`) are
/// removed structurally first, so the polynomial GCD only sees the uncancelled
/// remainder. The numerator/denominator split otherwise runs on the
/// *unexpanded* input on purpose. Expanding `(P·G)/(Q·G)` first turns it into
/// a sum of fractions and makes the common-denominator reconstruction raise
/// `P·G`/`Q·G` to a power equal to the number of terms, which is exponentially
/// worse for the polynomial GCD. `MPoly::from_dag` expands the sides it
/// actually needs.
#[inline]
pub fn cancel(arena: &Arena, expr: ExprId) -> ExprId {
    cancel_with_status(arena, expr).0
}

/// [`cancel`] with an observable [`CancelStatus`].
///
/// The guard thresholds are unchanged from the historical `cancel` behaviour,
/// so this entry point has no extra hot-path cost: it is the same code path
/// plus a `Copy` status value.
#[inline]
pub fn cancel_with_status(arena: &Arena, expr: ExprId) -> (ExprId, CancelStatus) {
    cancel_impl(arena, expr, false)
}

/// Exact cancellation that bypasses the [`CANCEL_MAX_OPS`] /
/// [`CANCEL_MAX_TERMS`] guards.
///
/// Intended for callers that explicitly need a normal form on very large
/// rational expressions and accept the runtime cost.
pub fn cancel_exact(arena: &Arena, expr: ExprId) -> ExprId {
    cancel_impl(arena, expr, true).0
}

fn cancel_impl(arena: &Arena, expr: ExprId, exact: bool) -> (ExprId, CancelStatus) {
    let _stage = zym_core::timer("r1.cancel");
    // Very large inputs (thousands of DAG nodes, e.g. the adjugate-like
    // numerators a 16x16 symbolic solve produces) cost seconds in the exact
    // multivariate GCD while the value cannot change: cancellation only
    // rewrites the expression. Returning the input unchanged keeps the hot
    // circuit paths bounded. `cancel` remains exact and canonical for the
    // small and medium expressions that make up the public API surface.
    if !exact && arena.count_ops(expr) > CANCEL_MAX_OPS as u32 {
        return (expr, CancelStatus::SkippedOpsLimit);
    }
    // Zero-cost polynomial exit: there is no denominator anywhere outside an
    // opaque atom, so no MPoly conversion or scratch scope is needed. An
    // already-flat polynomial is also already collected; an unexpanded one is
    // distributed once (this keeps the historical like-term collection).
    let shape = poly_shape(arena, expr);
    if !shape.has_neg_pow {
        let out = if shape.flat {
            lift_base(arena, expr)
        } else {
            let _scratch = zym_core::ScratchScope::enter(arena);
            expand(arena, expr)
        };
        return (out, CancelStatus::Exact);
    }
    // Pre-scratch exact pass in the input's own region: monomial
    // denominators and difference-of-squares ratios need neither a scratch
    // scope nor an `MPoly` conversion.
    let mut content_reduced: Option<(ExprId, ExprId)> = None;
    {
        let home = region_of(expr);
        if let Some((pnum, pden)) = quotient_parts_structural(arena, home, expr) {
            if pden != ExprId::ONE {
                // Layer 1: pull the exact numeric content (and a negative
                // denominator sign) out of the structural pair before the
                // monomial / difference-of-squares stages, so they see the
                // reduced pair. A coprime pair is rejected after one term.
                let (pnum, pden) = match cancel_numeric_content_dag(arena, home, pnum, pden) {
                    Some((reduced_num, reduced_den)) => {
                        content_reduced = Some((reduced_num, reduced_den));
                        (reduced_num, reduced_den)
                    }
                    None => (pnum, pden),
                };
                if pden == ExprId::ONE {
                    return (lift_base(arena, pnum), CancelStatus::Exact);
                }
                if let Some((rn, rd, changed)) = try_monomial_cancel(arena, home, pnum, pden) {
                    if !changed && content_reduced.is_none() {
                        return (lift_base(arena, expr), CancelStatus::Exact);
                    }
                    let out = build_fraction(arena, home, rn, rd);
                    return (lift_base(arena, out), CancelStatus::Exact);
                }
                if let Some(out) = cancel_difference_of_squares(arena, pnum, pden) {
                    return (lift_base(arena, out), CancelStatus::Exact);
                }
            }
        }
    }
    let _scratch = zym_core::ScratchScope::enter(arena);
    let region = RegionKind::Scratch;
    let (num, den) = match content_reduced {
        Some(parts) => parts,
        None => {
            let reduced = {
                let _t = zym_core::timer("r1.cancel.common");
                cancel_common_factors(arena, region, expr)
            };
            match reduced {
                Some(parts) => parts,
                None => {
                    let _t = zym_core::timer("r1.cancel.num_den");
                    match flat_quotient_parts(arena, region, expr) {
                        Some(parts) => parts,
                        None => num_den(arena, region, expr),
                    }
                }
            }
        }
    };
    // Layer 1 again: the split above can expose a content the structural pair
    // did not have (`1/(2x) + 1/(4x)` collects into `(3x)/(8x^2)`). A pair
    // that Layer 1 already reduced passes through here as a no-op.
    let (num, den) = match cancel_numeric_content_dag(arena, region, num, den) {
        Some((reduced_num, reduced_den)) => (reduced_num, reduced_den),
        None => (num, den),
    };
    if den == ExprId::ONE {
        return (arena.promote_to_base(num), CancelStatus::Exact);
    }
    // Pure monomial denominator (symbols / opaque atoms): cancel term-wise in
    // one linear scan, with zero MPoly conversions and zero GCD calls.
    if let Some((rn, rd, changed)) = try_monomial_cancel(arena, region, num, den) {
        if !changed {
            // Already reduced with respect to the monomial: the input itself
            // is the cheapest canonical answer.
            return (lift_base(arena, expr), CancelStatus::Exact);
        }
        let out = build_fraction(arena, region, rn, rd);
        return (arena.promote_to_base(out), CancelStatus::Exact);
    }
    // A two-term difference-of-squares numerator against a matching sum
    // denominator: `(sin(t)^2 - 1)/(sin(t) - 1)` is factored structurally and
    // cancels with zero polynomial arithmetic.
    if let Some(out) = cancel_difference_of_squares(arena, num, den) {
        return (arena.promote_to_base(out), CancelStatus::Exact);
    }
    // A single-term numerator whose expansion cannot fit the polynomial term
    // budget cannot reach the polynomial GCD anyway (`size > CANCEL_MAX_TERMS`
    // skips it), and materialising it first is exactly the blowup the rational
    // path exists to avoid: `(a+b+c+d+e)^12` is 1 820 terms and turns a 12-op
    // fraction into a 13 679-op sum. A single term cannot hide a zero, so
    // nothing is lost; sums keep the expansion, which is what collapses a
    // hidden cancellation.
    if term_count(arena, num) == 1
        && hidden_zero::has_unexpanded_terms(arena, num)
        && expansion_terms_bounded(arena, num, CANCEL_MAX_TERMS as u64).is_none()
    {
        return (
            lift_base(arena, build_fraction(arena, region, num, den)),
            CancelStatus::Exact,
        );
    }
    // A single small sum denominator: exact trial division before the
    // polynomial GCD, so `(x^2-1)/(x-1)` and `(sin(t)^2-1)/(sin(t)-1)`
    // reduce in one exact division. Large numerators keep the historical
    // guard semantics and fall through.
    if arena.op(den) == Op::Add && arena.children_of(den).len() <= 32 {
        let gens = atom_generators(arena, &[num, den], RegionKind::Base);
        if !gens.gens.is_empty() {
            if let (Ok(mut pnum), Ok(pden)) = (
                gens.convert(arena, region, num, Ordering::Lex),
                gens.convert(arena, region, den, Ordering::Lex),
            ) {
                if pnum.len() <= 128 && !pden.is_empty() {
                    let big = arena.big_for(region);
                    let mut canceled = 0u32;
                    while canceled < 64 {
                        match pnum.divides(&pden, big) {
                            Some(q) => {
                                pnum = q;
                                canceled += 1;
                            }
                            None => break,
                        }
                    }
                    if canceled > 0 {
                        let n_expr = pnum.to_dag(arena, region, &gens.gens);
                        let left = canceled - 1;
                        let out = if left == 0 {
                            n_expr
                        } else {
                            // `pnum` was divided by `den` one extra time, so the
                            // remaining power of the denominator belongs in the
                            // *numerator*: `P/den = (P/den^k) * den^(k-1)`.
                            let d = if left == 1 {
                                den
                            } else {
                                arena.pow(region, den, arena.int(region, left as i64))
                            };
                            arena.mul(region, &[n_expr, d])
                        };
                        return (arena.promote_to_base(out), CancelStatus::Exact);
                    }
                }
            }
        }
    }
    let fallback = |arena: &Arena| {
        // SymPy's ``cancel`` returns a canonical numerator/denominator pair even
        // when the two share no factor. Distributing the numerator over the
        // denominator (``expand``) would lose that rational form.
        //
        // Only the numerator is expanded: a factored denominator must stay a
        // product. Expanding `Σ^3 Δ^3` is exactly the exponential blowup this
        // path exists to avoid, and `N * (D1*D2)^-1` is the same value.
        let _t = zym_core::timer("r1.cancel.fallback");
        let numerator = expand(arena, num);
        let inv = arena.pow(region, den, arena.int(region, -1));
        arena.promote_to_base(arena.mul(region, &[numerator, inv]))
    };
    // The old exact path expects a whole expression. Preserve the guard
    // semantics for a denominator that is a single unfactored sum (`x^2-1`,
    // `x^2-2x+1`, a 210-term polynomial): only a structurally factored
    // denominator gets the cheap trial-division route.
    let den_is_sum = arena.op(den) == Op::Add;
    let mut split = DenSplit::new();
    if !den_is_sum && split.consume(arena, region, den, false, true) && !split.factors.is_empty() {
        if let Some(out) = try_factored_cancel(arena, region, num, den, &split, exact) {
            return (arena.promote_to_base(out), CancelStatus::Exact);
        }
    }
    let gens = atom_generators(arena, &[num, den], RegionKind::Base);
    if gens.gens.is_empty() {
        // Constant-only rational expression: there is no polynomial variable
        // to convert over, and the numeric fallback is exact.
        return (fallback(arena), CancelStatus::Exact);
    }
    let _mpoly = zym_core::timer("r1.cancel.mpoly");
    let (Ok(pnum), Ok(pden)) = (
        gens.convert(arena, region, num, Ordering::Lex),
        gens.convert(arena, region, den, Ordering::Lex),
    ) else {
        return (fallback(arena), CancelStatus::Exact);
    };
    drop(_mpoly);
    if poly_is_constant(&pden) {
        // A constant denominator is just a numeric scale: distributing the
        // numerator is exact and collapses like terms (e.g. a residual such as
        // `(A*(t+1) - A*t - A)/10^27` becomes `0`, as in SymPy).
        return (expand(arena, expr), CancelStatus::Exact);
    }
    // Large multivariate polynomials: a sample-point screen proves the GCD is
    // a unit far more cheaply than the exact Brown/Zippel call. Skipping the
    // cancellation then leaves an equivalent fraction, never a wrong result.
    let size = pnum.len() + pden.len();
    if !exact && size > CANCEL_MAX_TERMS {
        // Exact cancellation of a thousand-term multivariate pair costs far
        // more than every other stage combined. Returning the input unchanged
        // is value-preserving; callers that need a normal form still get one
        // for small and medium expressions.
        return (expr, CancelStatus::SkippedTermsLimit);
    }
    if !exact && size > 128 && zym_factor::zpoly::coprime_at_sample_points(&pnum, &pden, arena) {
        return (fallback(arena), CancelStatus::CoprimeScreened);
    }
    let g = {
        let _t = zym_core::timer("r1.cancel.gcd");
        zym_factor::gcd(&pnum, &pden, arena)
    };
    let big = arena.big_for(region);
    let (mut qnum, mut qden) = if poly_is_constant(&g) {
        // No symbolic factor cancels, but the pair can still share an exact
        // numeric content (`(6x + 9)/(3y + 6)`), which Layer 1 handles without
        // expanding; reaching this point means the content lives behind an
        // expansion, and the cofactors `pnum`/`pden` are already the exact
        // expanded pair.
        (pnum, pden)
    } else {
        let (Some(qn), Some(qd)) = (pnum.divides(&g, big), pden.divides(&g, big)) else {
            return (fallback(arena), CancelStatus::Exact);
        };
        (qn, qd)
    };
    // Layer 2: numeric content and denominator clearing on the exact
    // cofactors, in one `O(terms)` pass. A pair that already is content-free
    // and positively signed keeps the caller's own DAG — zero rebuilds.
    let scaled = scale_pair_content(&mut qnum, &mut qden, big).is_some();
    if poly_is_constant(&g) && !scaled {
        return (fallback(arena), CancelStatus::Exact);
    }
    let n_expr = qnum.to_dag(arena, region, &gens.gens);
    let d_expr = qden.to_dag(arena, region, &gens.gens);
    let out = if d_expr == ExprId::ONE {
        n_expr
    } else {
        let inv = arena.pow(region, d_expr, arena.int(region, -1));
        arena.mul(region, &[n_expr, inv])
    };
    (arena.promote_to_base(out), CancelStatus::Exact)
}

/// Builds `num/den` in `region`, folding a unit denominator.
fn build_fraction(arena: &Arena, region: RegionKind, num: ExprId, den: ExprId) -> ExprId {
    if den == ExprId::ONE {
        num
    } else {
        let inv = arena.pow(region, den, arena.int(region, -1));
        arena.mul(region, &[num, inv])
    }
}

/// Structural `(a^2 - b^2) / (a - b)` cancellation, in the denominator's own
/// region so hash-consed nodes match.
fn cancel_difference_of_squares(arena: &Arena, num: ExprId, den: ExprId) -> Option<ExprId> {
    if arena.op(den) != Op::Add {
        return None;
    }
    let region = region_of(den);
    let (f1, f2) = split_difference_of_squares(arena, region, num)?;
    let (den_key, flipped) = if is_negative_leading(arena, den) {
        (negate_normalized(arena, region, den), true)
    } else {
        (den, false)
    };
    let quotient = if f1 == den_key {
        f2
    } else if f2 == den_key {
        f1
    } else {
        return None;
    };
    Some(if flipped {
        arena.neg(region, quotient)
    } else {
        quotient
    })
}

/// Trial-divides a polynomial numerator by each distinct denominator factor.
///
/// Returns `None` when the caller should fall back to the exact-GCD route
/// (typically a small pair where a shared factor is not a whole denominator
/// factor). Returns `Some` with the rebuilt quotient when at least one factor
/// cancelled.
fn try_factored_cancel(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
    split: &DenSplit,
    exact: bool,
) -> Option<ExprId> {
    let big = arena.big_for(region);
    let gens = atom_generators(arena, &[num, den], RegionKind::Base);
    let mut pnum = gens.convert(arena, region, num, Ordering::Lex).ok()?;
    if pnum.is_empty() {
        return Some(ExprId::ZERO);
    }
    let mut remaining: FactorVec = FactorVec::new();
    let mut changed = false;
    let mut expanded_den_terms = 0usize;
    for &(base, exp) in &split.factors {
        let Ok(pbase) = gens.convert(arena, region, base, Ordering::Lex) else {
            return None;
        };
        // A large factor makes trial division itself expensive; keep the
        // historical term guard for that pair (Kerr/RN factors are tiny sums).
        if !exact && pbase.len() > 32 {
            return None;
        }
        expanded_den_terms =
            expanded_den_terms.saturating_add(pbase.len().saturating_mul(exp as usize));
        let mut e = exp;
        while e > 0 {
            match pnum.divides(&pbase, big) {
                Some(q) => {
                    pnum = q;
                    e -= 1;
                    changed = true;
                }
                None => break,
            }
        }
        if e > 0 {
            remaining.push((base, e));
        }
    }
    if !changed && (exact || pnum.len().saturating_add(expanded_den_terms) <= 128) {
        // A small pair may still share a factor that is not itself a
        // denominator factor (`(x^2-1)/(x^2-2x+1)`): the exact-GCD path
        // handles that. A large pair instead keeps its factored denominator,
        // which is the whole point of this route.
        return None;
    }
    let n_expr = pnum.to_dag(arena, region, &gens.gens);
    let mut den_factors: Vec<ExprId> = Vec::with_capacity(remaining.len() + 1);
    for &(base, e) in &remaining {
        den_factors.push(if e == 1 {
            base
        } else {
            arena.pow(region, base, arena.int(region, e as i64))
        });
    }
    let coeff = coeff_from_i128(arena, region, split.coeff);
    if !coeff.is_one(big) {
        den_factors.push(arena.intern_int(region, coeff));
    }
    let d_expr = arena.mul(region, &den_factors);
    let numerator = if split.negative {
        arena.neg(region, n_expr)
    } else {
        n_expr
    };
    if d_expr == ExprId::ONE {
        Some(numerator)
    } else {
        // Build in `region`: a helper that targets Base would leave a Base
        // root wrapping a scratch denominator, and `promote_to_base` returns
        // Base roots untouched.
        let inv = arena.pow(region, d_expr, arena.int(region, -1));
        Some(arena.mul(region, &[numerator, inv]))
    }
}

// ----------------------------------------------------------------------
// Rational normal form
// ----------------------------------------------------------------------

/// Recursively flattens `expr` into a single quotient `(N, D)`.
///
/// Nested fractions are folded in one pass: `(a/eps)/(b/eps + c)` becomes
/// `(a, b + c*eps)` instead of requiring two `cancel` calls. Leaves that are
/// not explicitly quotients (`Sym`, functions, extension nodes) act as atoms.
fn rat_parts(arena: &Arena, region: RegionKind, root: ExprId) -> (ExprId, ExprId) {
    let mut memo: HashMap<ExprId, (ExprId, ExprId)> = HashMap::default();
    let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty").1 += 1;
            if c != id && !memo.contains_key(&c) {
                // Child-level O(1) bypass: a subtree without rationals or
                // non-positive powers contributes `(c, 1)`; do not descend.
                let fraction_bits =
                    arena.meta(c).feat_mask & (FeatFlags::HAS_RAT | FeatFlags::HAS_NON_POS_INT_POW);
                if fraction_bits == 0 {
                    memo.insert(c, (c, ExprId::ONE));
                } else {
                    stack.push((c, 0));
                }
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let pair = match node.op() {
            Op::Zero => (ExprId::ZERO, ExprId::ONE),
            Op::Int => (id, ExprId::ONE),
            Op::Rat => {
                let text = arena.coeff_to_string(arena.coeff_of(id).expect("rat"));
                let big = arena.big_for(region);
                let make = |part: &str| -> Option<ExprId> {
                    let value: Integer = part.trim().parse().ok()?;
                    let coeff = BigVal::from_parts(value, Integer::from(1u32))?;
                    Some(arena.intern_int(region, Coeff8::demote(coeff, big)))
                };
                match text.split_once('/') {
                    Some((n, d)) => match (make(n), make(d)) {
                        (Some(n), Some(d)) => (n, d),
                        _ => (id, ExprId::ONE),
                    },
                    None => (id, ExprId::ONE),
                }
            }
            Op::Sym | Op::Fun | Op::Ext => (id, ExprId::ONE),
            Op::Add => {
                let terms = arena.children_of(id);
                let mut nums = Vec::with_capacity(terms.len());
                let mut dens = Vec::with_capacity(terms.len());
                let mut trivial = true;
                for &t in terms {
                    let (n, d) = memo.get(&t).copied().unwrap_or((t, ExprId::ONE));
                    trivial &= d == ExprId::ONE;
                    nums.push(n);
                    dens.push(d);
                }
                if trivial {
                    (arena.add(region, &nums), ExprId::ONE)
                } else {
                    let mut num_terms = Vec::with_capacity(terms.len());
                    for i in 0..terms.len() {
                        let mut factors = vec![nums[i]];
                        for (j, &dj) in dens.iter().enumerate() {
                            if i != j {
                                factors.push(dj);
                            }
                        }
                        num_terms.push(arena.mul(region, &factors));
                    }
                    (arena.add(region, &num_terms), arena.mul(region, &dens))
                }
            }
            Op::Mul => {
                let mut nums = Vec::new();
                let mut dens = Vec::new();
                let mut trivial = true;
                for &c in arena.children_of(id) {
                    let (n, d) = memo.get(&c).copied().unwrap_or((c, ExprId::ONE));
                    trivial &= d == ExprId::ONE;
                    nums.push(n);
                    dens.push(d);
                }
                if trivial {
                    (arena.mul(region, &nums), ExprId::ONE)
                } else {
                    (arena.mul(region, &nums), arena.mul(region, &dens))
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    (id, ExprId::ONE)
                } else if let Some(k) = arena.coeff_of(ch[1]).and_then(|c| {
                    arena.coeff_to_i64(
                        if ch[1].is_scratch() {
                            RegionKind::Scratch
                        } else {
                            RegionKind::Base
                        },
                        c,
                    )
                }) {
                    if k == 0 {
                        (ExprId::ONE, ExprId::ONE)
                    } else {
                        let (bn, bd) = memo.get(&ch[0]).copied().unwrap_or((ch[0], ExprId::ONE));
                        let pow = |base: ExprId, e: i64| -> ExprId {
                            if base == ExprId::ONE {
                                ExprId::ONE
                            } else {
                                arena.pow(region, base, arena.int(region, e))
                            }
                        };
                        if k > 0 {
                            // A rational inside the base only needs peeling
                            // when it actually has a denominator; otherwise
                            // keep the original power node verbatim.
                            if bd == ExprId::ONE {
                                (id, ExprId::ONE)
                            } else {
                                (pow(bn, k), pow(bd, k))
                            }
                        } else {
                            (pow(bd, -k), pow(bn, -k))
                        }
                    }
                } else {
                    (id, ExprId::ONE)
                }
            }
        };
        memo.insert(id, pair);
    }
    memo.get(&root).copied().unwrap_or((root, ExprId::ONE))
}

/// Numeric coefficient of one top-level term, read in `O(1)`.
///
/// Canonical `Mul` keeps a numeric factor strictly at `children[0]` and marks
/// it with `NodeFlags::HAS_COEFF`, so a term whose head is any other node
/// (`Sym`, `Fun`, `Pow`, `Ext`, a coefficient-free product) contributes `1`
/// after a single op check — no descent, no allocation.
#[inline]
fn term_numeric_coeff(arena: &Arena, term: ExprId) -> Coeff8 {
    match arena.op(term) {
        Op::Int | Op::Rat => arena.coeff_of(term).unwrap_or(Coeff8::ONE),
        Op::Mul if arena.node(term).flags & zym_core::NodeFlags::HAS_COEFF != 0 => arena
            .children_of(term)
            .first()
            .and_then(|&c| arena.coeff_of(c))
            .unwrap_or(Coeff8::ONE),
        _ => Coeff8::ONE,
    }
}

/// Re-bases a coefficient into the scratch `BigArena`.
///
/// A big coefficient carries an arena tag, and `Coeff8` arithmetic requires
/// both operands to live in the arena it is given. The content pass therefore
/// works in the scratch arena, which the enclosing `ScratchScope` reclaims, so
/// a pass over a *base*-region pair never appends a temporary `BigVal` to
/// `base_big`. Inline coefficients — every case but a literal beyond 62 bits —
/// are returned untouched, and `Arena::intern_int` maps the results back with
/// content deduplication.
#[inline]
fn scratch_coeff(arena: &Arena, c: Coeff8) -> Coeff8 {
    if c.is_big() {
        arena.coeff_for(RegionKind::Scratch, c)
    } else {
        c
    }
}

/// Folds the numeric content over the top-level terms of `id`.
///
/// Returns `Some(content)` when the content is not a unit (there is something
/// to cancel) and `None` otherwise. A side without rational coefficients folds
/// a `u64` binary GCD and aborts the instant it reaches one, so a primitive
/// integer side — the 95% case — exits after a single term; only a big
/// coefficient or an actual rational coefficient falls back to the exact
/// `Coeff8` rational GCD.
fn dag_numeric_content(arena: &Arena, id: ExprId) -> Option<Coeff8> {
    let big = arena.big_for(RegionKind::Scratch);
    if arena.meta(id).feat_mask & FeatFlags::HAS_RAT == 0 {
        // `HAS_RAT == 0` proves that no coefficient of this subtree has a
        // denominator, which is what makes `1` the minimum content: no later
        // term can divide it further.
        if let Some(g) = int_content_u64(arena, id) {
            return if g <= 1 {
                None
            } else {
                Some(Coeff8::from_i128(g as i128, big))
            };
        }
        // A big coefficient: the exact rational fold below covers it.
    }
    let content = rational_content(arena, id);
    if content.is_one(big) {
        None
    } else {
        Some(content)
    }
}

/// `u64` content of a side whose coefficients all fit inline; `Some(1)` is
/// returned as soon as the running GCD reaches one, and `None` when a big
/// coefficient needs the rational path.
fn int_content_u64(arena: &Arena, id: ExprId) -> Option<u64> {
    let additive = arena.op(id) == Op::Add;
    let count = if additive {
        arena.children_of(id).len()
    } else {
        1
    };
    let mut g: u64 = 0;
    for i in 0..count {
        let term = if additive {
            arena.children_of(id)[i]
        } else {
            id
        };
        let v = term_numeric_coeff(arena, term)
            .as_small_int()?
            .unsigned_abs();
        g = zym_core::coeff::gcd_u64(g, v);
        if g == 1 {
            return Some(1);
        }
    }
    Some(g)
}

/// Rational content of a side: the greatest exact divisor of every top-level
/// coefficient (`gcd` of the numerators over the `lcm` of the denominators).
fn rational_content(arena: &Arena, id: ExprId) -> Coeff8 {
    let big = arena.big_for(RegionKind::Scratch);
    let additive = arena.op(id) == Op::Add;
    let count = if additive {
        arena.children_of(id).len()
    } else {
        1
    };
    let mut content = Coeff8::ZERO;
    for i in 0..count {
        let term = if additive {
            arena.children_of(id)[i]
        } else {
            id
        };
        content = content.content_gcd(scratch_coeff(arena, term_numeric_coeff(arena, term)), big);
    }
    content
}

/// Number of top-level additive terms (`1` for anything that is not an `Add`).
#[inline]
fn term_count(arena: &Arena, id: ExprId) -> usize {
    if arena.op(id) == Op::Add {
        arena.children_of(id).len()
    } else {
        1
    }
}

/// Multiplies one top-level term by the exact rational `scale`.
#[inline]
fn scale_term(arena: &Arena, region: RegionKind, term: ExprId, scale: Coeff8) -> ExprId {
    let big = arena.big_for(RegionKind::Scratch);
    match arena.op(term) {
        Op::Int | Op::Rat => {
            let coeff = scratch_coeff(arena, arena.coeff_of(term).unwrap_or(Coeff8::ONE));
            arena.intern_int(region, coeff.mul(scale, big))
        }
        Op::Mul if arena.node(term).flags & zym_core::NodeFlags::HAS_COEFF != 0 => {
            let children = arena.children_of(term);
            let coeff_node = children[0];
            let coeff = scratch_coeff(arena, arena.coeff_of(coeff_node).unwrap_or(Coeff8::ONE))
                .mul(scale, big);
            let rest = &children[1..];
            if coeff.is_one(big) {
                match rest {
                    [] => ExprId::ONE,
                    [only] => *only,
                    _ => arena.mul_precano_in(region, rest),
                }
            } else {
                let coeff_id = arena.intern_int(region, coeff);
                let mut factors: smallvec::SmallVec<[ExprId; 8]> =
                    smallvec::SmallVec::with_capacity(rest.len() + 1);
                factors.push(coeff_id);
                factors.extend_from_slice(rest);
                arena.mul_precano_in(region, &factors)
            }
        }
        _ => {
            let coeff_id = arena.intern_int(region, scale);
            arena.mul(region, &[coeff_id, term])
        }
    }
}

/// Multiplies every top-level term of `id` by the exact rational `scale`.
fn scale_side(arena: &Arena, region: RegionKind, id: ExprId, scale: Coeff8) -> ExprId {
    match arena.op(id) {
        Op::Add => {
            let mut terms: Vec<ExprId> = Vec::with_capacity(arena.children_of(id).len());
            for &t in arena.children_of(id) {
                terms.push(scale_term(arena, region, t, scale));
            }
            arena.add(region, &terms)
        }
        _ => scale_term(arena, region, id, scale),
    }
}

/// Cancels the exact numeric content of a `(num, den)` pair at the DAG level.
///
/// Works on the *unexpanded* shapes, so `(6*(a+b+c+d+e)^12)/(9*f*g*h)` reduces
/// to `(2*(a+b+c+d+e)^12)/(3*f*g*h)` without expanding the power, and
/// transcendental summations such as `(2*sin(x) + 4*cos(x))/(6*sin(x) + 2)`
/// reduce term-wise. Over Q it also clears rational coefficient denominators
/// (`(x/2 + 1/2)/(x/3 + 1/3)` becomes `(3x + 3)/(2x + 2)`) and normalizes a
/// negative denominator sign, folding all three into one scaling pass.
///
/// Returns `None` — after at most one term of the smaller side — whenever the
/// content is a unit, which is the pairwise-coprime case this path must never
/// slow down. No node is interned, no `ScratchScope` is entered and no
/// allocation is made before that decision; the denominator's sign is only
/// normalized as part of a scaling pass that has content to remove anyway.
fn cancel_numeric_content_dag(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
) -> Option<(ExprId, ExprId)> {
    // A zero numerator or an empty side has no content to pull out.
    if num == ExprId::ZERO || den == ExprId::ONE {
        return None;
    }
    // Nodes are interned in `region` (the caller's build region), while
    // coefficient *arithmetic* always runs in the scratch arena, so a temporary
    // `BigVal` is reclaimed with the scratch scope instead of landing in
    // `base_big`. A pair assembled from single factors keeps the children's own
    // region, so the sides — and the build region — can disagree; every
    // coefficient is re-based by `scratch_coeff` and re-interned through
    // `Arena::intern_int`, which makes the mixed case safe.
    let big = arena.big_for(RegionKind::Scratch);
    // Both sides integral: a unit content is minimal (`gcd(1, n) == 1`), so the
    // harder side is never even scanned. The moment a rational coefficient is
    // anywhere in the pair, `1/2` divides `1` and the fold has to visit both
    // sides.
    let integer_pair =
        (arena.meta(num).feat_mask | arena.meta(den).feat_mask) & FeatFlags::HAS_RAT == 0;
    let content = if integer_pair {
        // Scan the side with fewer top-level terms first: a product-shaped side
        // (`9*f*g*h`) is decided by its own coefficient alone.
        let (first, second) = if term_count(arena, num) <= term_count(arena, den) {
            (num, den)
        } else {
            (den, num)
        };
        match int_content_pair(arena, first, second) {
            // The content is a unit: `gcd(1, n) == 1` is already the answer, so
            // the pair is left alone. A sign-only normalisation is *not* done
            // here — the polynomial stage normalises the denominator leading
            // coefficient, and rewriting a pair that needs no scaling would
            // wrap already-canonical terms for no gain.
            Some(g) if g <= 1 => return None,
            Some(g) => Coeff8::from_i128(g as i128, big),
            // A big coefficient after the inline fold: the exact rational GCD
            // covers every representation.
            None => rational_content(arena, num).content_gcd(rational_content(arena, den), big),
        }
    } else {
        rational_content(arena, num).content_gcd(rational_content(arena, den), big)
    };
    let has_content = !content.is_one(big);
    if !has_content || content.is_zero(big) {
        // Nothing to cancel (zero content means every coefficient is zero).
        return None;
    }
    // One combined scale: `1/content` clears the content, and the same pass
    // flips both sides when the denominator's leading coefficient is negative,
    // so the sign normalisation costs no extra traversal.
    let mut scale = content.recip(big)?;
    // The leading denominator sign uses the same structural verdict as
    // `cancel_difference_of_squares`: a numeric leaf, a term with a negative
    // coefficient, a negative odd power, or a sum whose terms are all negative.
    if is_negative_leading(arena, den) {
        scale = scale.neg(big);
    }
    Some((
        scale_side(arena, region, num, scale),
        scale_side(arena, region, den, scale),
    ))
}

/// Integer content over both sides of a pair, aborting the instant it reaches
/// one; `None` when a coefficient needs the exact rational GCD.
fn int_content_pair(arena: &Arena, first: ExprId, second: ExprId) -> Option<u64> {
    let g = int_content_u64(arena, first)?;
    if g <= 1 {
        return Some(1);
    }
    let d = int_content_u64(arena, second)?;
    Some(zym_core::coeff::gcd_u64(g, d))
}

/// Cancels the exact numeric content of a quotient and nothing else.
///
/// This is the transcendental-safe subset of [`cancel`]: it splits `expr` into
/// a `(num, den)` pair structurally, runs [`cancel_numeric_content_dag`] and
/// rebuilds the fraction, with no polynomial conversion, no GCD and no
/// expansion. `(2*sin(x) + 4*cos(x))/(6*sin(x) + 2)` therefore reduces to
/// `(sin(x) + 2*cos(x))/(3*sin(x) + 1)` — a shape [`cancel`] cannot reach,
/// because a trigonometric quotient never becomes a polynomial over Q.
///
/// Returns `expr` unchanged (in `O(1)` for a denominator-free input) when there
/// is no content to cancel.
pub fn cancel_numeric_content(arena: &Arena, expr: ExprId) -> ExprId {
    if arena.meta(expr).feat_mask & FeatFlags::HAS_NON_POS_INT_POW == 0 {
        return expr;
    }
    let home = region_of(expr);
    let Some((num, den)) = flat_quotient_parts(arena, home, expr) else {
        return expr;
    };
    if den == ExprId::ONE {
        return expr;
    }
    match cancel_numeric_content_dag(arena, home, num, den) {
        Some((reduced_num, reduced_den)) => {
            lift_base(arena, build_fraction(arena, home, reduced_num, reduced_den))
        }
        None => expr,
    }
}

/// `true` when the canonical leading coefficient of `den` is negative.
///
/// The leading term is selected under lexicographic order with symbols sorted
/// by name, which is deterministic and independent of interning order.
fn denominator_is_negative(arena: &Arena, region: RegionKind, den: ExprId) -> bool {
    if let Some(coeff) = arena.coeff_of(den) {
        return arena.coeff_is_negative(region_of(den), coeff);
    }
    // Cheap exact shapes first: a leaf/atom is positive, a product follows its
    // numeric coefficient, a power follows its base parity. Only a sum needs
    // the canonical lexicographic leading term below.
    if arena.op(den) != Op::Add {
        return term_is_negative(arena, den);
    }
    let gens = atom_generators(arena, &[den], region);
    if gens.gens.is_empty() {
        return false;
    }
    let Ok(poly) = gens.convert(arena, region, den, Ordering::Lex) else {
        return false;
    };
    if poly.is_empty() {
        return false;
    }
    // Unpack to per-variable exponents and compare vectors lexicographically
    // (variable 0 most significant); comparing packed words would order the
    // low-order variable first.
    let nvars = poly.ctx.nvars;
    let mut best = 0usize;
    let mut best_exp = vec![0u64; nvars];
    poly.ctx.unpack(poly.exps_of(0), &mut best_exp);
    let mut exp = vec![0u64; nvars];
    for i in 1..poly.len() {
        poly.ctx.unpack(poly.exps_of(i), &mut exp);
        if exp > best_exp {
            best = i;
            best_exp.clone_from(&exp);
        }
    }
    poly.coeff_of(best).is_negative(arena.big_for(region))
}

/// Divides the joint numeric content out of a polynomial pair and clears any
/// remaining rational coefficient denominators, in one `O(terms)` pass.
///
/// `zym_factor::gcd` is primitive by design — Brown/Zippel interpolation and
/// the factorization kernels need primitive operands — so the numeric content
/// always survives the symbolic division: the GCD of `6x + 9` and `3y + 6` is a
/// unit even though both sides carry `3`, and the cofactors of
/// `(4x^2 - 4)/(6x - 6)` after dividing by `x - 1` are `4x + 4` over `6`. This
/// pass removes that content, and normalizes a negative leading denominator
/// coefficient in the same scaling, which is what makes `(-2x - 2)/(-2y - 2)`
/// print as `(x + 1)/(y + 1)`.
///
/// Returns the applied rational scale, or `None` when the pair already was
/// content-free, integral and positively signed — in which case the caller
/// keeps its own (possibly unexpanded) DAG instead of rebuilding one from the
/// polynomial pair.
fn scale_pair_content(
    qnum: &mut MPoly,
    qden: &mut MPoly,
    big: &zym_core::BigArena,
) -> Option<Coeff8> {
    // One `O(terms)` scan per side, with an early exit as soon as the content
    // reaches one: a primitive integer pair never touches the arena.
    let (cn, ln) = qnum.int_content_and_clear_denoms(big);
    let (cd, ld) = qden.int_content_and_clear_denoms(big);
    let content = if ln.is_one(big) && ld.is_one(big) && cn.is_one(big) && cd.is_one(big) {
        Coeff8::ONE
    } else {
        cd.content_gcd(cn, big)
    };
    if content.is_one(big) {
        // Nothing to divide out. A sign-only flip is left to the caller's own
        // DAG: rebuilding a pair that needs no scaling would replace an
        // unexpanded numerator with its expansion for no gain.
        return None;
    }
    let mut scale = content.recip(big)?;
    // A negative leading denominator coefficient flips both sides, folded into
    // the same scaling pass.
    if let Some(&lead) = qden.coeffs.first() {
        if lead.is_negative(big) {
            scale = scale.neg(big);
        }
    }
    for c in qnum.coeffs.iter_mut() {
        *c = c.mul(scale, big);
    }
    for c in qden.coeffs.iter_mut() {
        *c = c.mul(scale, big);
    }
    Some(scale)
}

/// Cancels a flattened polynomial pair over Q (structural strip + factored
/// trial division + exact GCD for small unfactored denominators).
fn cancel_flat_pair(
    arena: &Arena,
    region: RegionKind,
    num: ExprId,
    den: ExprId,
) -> (ExprId, ExprId) {
    if arena.op(num) == Op::Zero {
        return (ExprId::ZERO, ExprId::ONE);
    }
    let den_is_one = arena
        .coeff_of(den)
        .map(|coeff| arena.coeff_is_one(region, coeff))
        .unwrap_or(false);
    if den_is_one {
        // A polynomial "quotient" still needs like-term collection:
        // `(x + 1)^2 - x^2 - 2*x - 1` normalises to the canonical zero node.
        return (expand(arena, num), ExprId::ONE);
    }
    // A nonzero numeric numerator is a unit over Q, so the pair is already
    // coprime; `1 / D` and `c / D` skip the whole factor/GCD pipeline.
    if arena.coeff_of(num).is_some() {
        return (num, den);
    }
    // Layer 1: exact numeric content and the denominator sign are visible
    // without expanding either side, so they are folded in before any probe,
    // factor scan or polynomial conversion. A coprime flat pair — the shape
    // this path exists for — is rejected after one term of the smaller side.
    let (num, den) = match cancel_numeric_content_dag(arena, region, num, den) {
        Some((reduced_num, reduced_den)) => (reduced_num, reduced_den),
        None => (num, den),
    };
    if den == ExprId::ONE {
        // The content scaling removed the whole denominator. A numerator that
        // still hides products keeps the historical distribution so a hidden
        // zero collapses; an already-flat one is its own result.
        return if arena.meta(num).feat_mask & FeatFlags::HAS_UNEXPANDED != 0 {
            (expand(arena, num), ExprId::ONE)
        } else {
            (num, ExprId::ONE)
        };
    }
    // An unexpanded numerator can hide a zero or a monomial factor behind a
    // `Mul`/`Pow` (the symmetric stamp subtraction `a + b - (a + b)` is the
    // canonical example). Probe first: a non-zero F_p image is an exact proof,
    // while a zero image only gates the exact certification stages. The probe
    // performs no arena writes, so flat inputs and coprime rationals stay on
    // the zero-allocation path.
    //
    // Large flat numerators take the probe as well: with the TLS subgraph cache
    // a 500-term coprime sum is proven in O(terms) cache hits, far cheaper
    // than the term-wise monomial scan below. Small flat inputs keep the old
    // path so the no-op fast cases do not pay for a probe.
    const LARGE_FLAT_PROBE_OPS: u16 = 64;
    let (mut num, mut den) = (num, den);
    if hidden_zero::has_unexpanded_terms(arena, num)
        || arena.meta(num).n_ops >= LARGE_FLAT_PROBE_OPS
    {
        match hidden_zero::resolve_pair(arena, region, num, den) {
            hidden_zero::HiddenZero::Zero => return (ExprId::ZERO, ExprId::ONE),
            // Coprime as polynomials, yet the unexpanded numerator may hide a
            // content that the denominator's content can cancel:
            // `((x+2)^2 - (x-2)^2)/(16y + 8)` is `8x/(16y + 8)`. Only a
            // denominator with a non-unit content is worth one bounded
            // expansion; everything else keeps the zero-work answer.
            hidden_zero::HiddenZero::Coprime => {
                let hidden = den_has_content(arena, den) || coefficient_hides_content(arena, num);
                if !hidden || !expandable_within(arena, num) {
                    return (num, den);
                }
            }
            hidden_zero::HiddenZero::Reduced {
                num: reduced_num,
                den: reduced_den,
            } => {
                num = reduced_num;
                den = reduced_den;
            }
            hidden_zero::HiddenZero::Unknown => {}
        }
    }
    // 1. Structural monomial strip: `a*eps / (eps*(b + c*eps))`.
    let quotient = arena.mul(
        region,
        &[num, arena.pow(region, den, arena.int(region, -1))],
    );
    let (num, den) = match cancel_common_factors(arena, region, quotient) {
        Some(parts) => parts,
        None => (num, den),
    };
    if den == ExprId::ONE {
        return (num, ExprId::ONE);
    }
    // 2. Pure monomial denominator: exact term-wise structural cancellation.
    if let Some((rn, rd, _changed)) = try_monomial_cancel(arena, region, num, den) {
        return (rn, rd);
    }
    // 3. Factored denominator: test each distinct factor individually. This
    // keeps `Σ^3 Δ^2` factored and turns a multivariate GCD into microsecond
    // trial divisions.
    let den_is_sum = arena.op(den) == Op::Add;
    if !den_is_sum {
        let mut split = DenSplit::new();
        if split.consume(arena, region, den, false, true) && !split.factors.is_empty() {
            let gens = atom_generators(arena, &[num, den], region);
            if let Ok(mut pnum) = gens.convert(arena, region, num, Ordering::Lex) {
                let big = arena.big_for(region);
                let mut remaining: FactorVec = FactorVec::new();
                let mut changed = false;
                let mut overlap = false;
                let mut failed = false;
                for &(base, exp) in &split.factors {
                    let Ok(pbase) = gens.convert(arena, region, base, Ordering::Lex) else {
                        failed = true;
                        break;
                    };
                    let pmax = pnum.max_per_var_small();
                    let bmax = pbase.max_per_var_small();
                    if bmax.iter().zip(pmax.iter()).any(|(b, p)| *b > 0 && *p > 0) {
                        overlap = true;
                    }
                    let mut e = exp;
                    while e > 0 {
                        match pnum.divides(&pbase, big) {
                            Some(q) => {
                                pnum = q;
                                e -= 1;
                                changed = true;
                            }
                            None => break,
                        }
                    }
                    if e > 0 {
                        remaining.push((base, e));
                    }
                }
                if !failed {
                    if pnum.is_empty() {
                        return (ExprId::ZERO, ExprId::ONE);
                    }
                    if changed || !overlap {
                        let n_expr = pnum.to_dag(arena, region, &gens.gens);
                        let n_expr = if split.negative {
                            arena.neg(region, n_expr)
                        } else {
                            n_expr
                        };
                        let mut den_factors: Vec<ExprId> = Vec::with_capacity(remaining.len() + 1);
                        for &(base, e) in &remaining {
                            den_factors.push(if e == 1 {
                                base
                            } else {
                                arena.pow(region, base, arena.int(region, e as i64))
                            });
                        }
                        let coeff = coeff_from_i128(arena, region, split.coeff);
                        if !coeff.is_one(big) {
                            den_factors.push(arena.intern_int(region, coeff));
                        }
                        let d_expr = arena.mul(region, &den_factors);
                        return finish_pair(arena, region, n_expr, d_expr);
                    }
                }
            }
        }
    }
    // 3. Exact polynomial GCD for a small pair (atom-aware).
    let gens = atom_generators(arena, &[num, den], region);
    if gens.gens.is_empty() {
        return (num, den);
    }
    let (Ok(pnum), Ok(pden)) = (
        gens.convert(arena, region, num, Ordering::Lex),
        gens.convert(arena, region, den, Ordering::Lex),
    ) else {
        return (num, den);
    };
    if pnum.is_empty() {
        // The numerator is identically zero over Q[symbols].
        return (ExprId::ZERO, ExprId::ONE);
    }
    if poly_is_constant(&pden) {
        return (num, den);
    }
    let g = zym_factor::gcd(&pnum, &pden, arena);
    let big = arena.big_for(region);
    let symbolic = !poly_is_constant(&g);
    let (mut qnum, mut qden) = if symbolic {
        let (Some(qn), Some(qd)) = (pnum.divides(&g, big), pden.divides(&g, big)) else {
            return (num, den);
        };
        (qn, qd)
    } else {
        // A unit symbolic GCD; only the numeric content can still cancel.
        (pnum, pden)
    };
    // Layer 2: content + denominator clearing over the exact cofactors. A pair
    // with nothing to scale keeps the caller's own (possibly unexpanded) DAG.
    let scaled = scale_pair_content(&mut qnum, &mut qden, big).is_some();
    if !symbolic && !scaled {
        return (num, den);
    }
    finish_pair(
        arena,
        region,
        qnum.to_dag(arena, region, &gens.gens),
        qden.to_dag(arena, region, &gens.gens),
    )
}

/// Final Layer-1 pass on a rebuilt pair.
///
/// A stage that expands the numerator (the factored trial division, or the
/// polynomial GCD with a unit result) can expose a numeric content the input
/// hid, so every rebuilt pair passes through the same exact content scan before
/// it leaves. A pair that is already content-free returns unchanged, in one
/// term of the smaller side.
fn finish_pair(arena: &Arena, region: RegionKind, num: ExprId, den: ExprId) -> (ExprId, ExprId) {
    match cancel_numeric_content_dag(arena, region, num, den) {
        Some((reduced_num, reduced_den)) => (reduced_num, reduced_den),
        None => (num, den),
    }
}

/// `true` when `den`'s top-level terms share a non-unit numeric content.
///
/// This is the cheap gate for the bounded "hidden content" retry: a laurent or
/// plain denominator without content cannot start cancelling anything, so the
/// coprime verdict is final for it.
fn den_has_content(arena: &Arena, den: ExprId) -> bool {
    dag_numeric_content(arena, den).is_some()
}

/// `true` when a product's numeric coefficient sits on top of a sum, so the
/// top-level coefficient is not the side's content.
///
/// `2*(x/2 + y/4)` has leading coefficient `2` but content `1`: the rational
/// coefficients are inside the sum, and only distributing the product exposes
/// them. Such a side must not settle for the coprime verdict of the structural
/// probe, which cannot see through the unexpanded product.
fn coefficient_hides_content(arena: &Arena, id: ExprId) -> bool {
    if arena.op(id) != Op::Mul || arena.node(id).flags & zym_core::NodeFlags::HAS_COEFF == 0 {
        return false;
    }
    let children = arena.children_of(id);
    children[1..].iter().any(|&c| arena.op(c) == Op::Add)
}

/// `true` when expanding `id` stays inside [`CONTENT_RETRY_TERMS`] monomials.
///
/// The retry that pulls a hidden content out from behind an unexpanded
/// numerator costs one expansion, so it is only taken when the numerator cannot
/// blow up: `(x + 2)^2 - (x - 2)^2` qualifies (six monomials) while
/// `(a + b + c + d + e)^12` is rejected on its first factor.
fn expandable_within(arena: &Arena, id: ExprId) -> bool {
    expansion_terms_bounded(arena, id, CONTENT_RETRY_TERMS).is_some()
}

/// Maximum monomial count the hidden-content retry is allowed to expand.
const CONTENT_RETRY_TERMS: u64 = 256;

/// Upper bound on the number of monomials `root` expands to, or `None` when the
/// bound exceeds `limit`.
///
/// `Add` sums, `Mul` multiplies and `Pow(base, k)` is bounded by the number of
/// `k`-element multisets of the base's monomials, `C(n + k - 1, k)` — which is
/// exact for a sum of `n` distinct monomials and far tighter than `n^k`
/// (`(x + 1)^20` is 21, not a million). The bound ignores like-term collection
/// on purpose: it must never under-estimate the expansion.
fn expansion_terms_bounded(arena: &Arena, root: ExprId, limit: u64) -> Option<u64> {
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    let mut sizes: HashMap<ExprId, u64> = HashMap::default();
    while let Some((id, expanded)) = stack.pop() {
        if sizes.contains_key(&id) {
            continue;
        }
        let children = arena.children_of(id);
        if !expanded && !children.is_empty() {
            stack.push((id, true));
            for &c in children {
                if c != id && !sizes.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let size = match arena.op(id) {
            Op::Add => {
                let mut total: u64 = 0;
                for &c in children {
                    total = total.saturating_add(*sizes.get(&c)?);
                    if total > limit {
                        return None;
                    }
                }
                total
            }
            Op::Mul => {
                let mut total: u64 = 1;
                for &c in children {
                    total = total.saturating_mul(*sizes.get(&c)?);
                    if total > limit {
                        return None;
                    }
                }
                total
            }
            Op::Pow => {
                let base = *sizes.get(children.first()?)?;
                match children.get(1).and_then(|&e| int_exp(arena, e)) {
                    // A power `expand` actually distributes: bounded by the
                    // number of monomial multisets of the base.
                    Some(e) if e >= 0 => multiset_power_bounded(base, e as u64, limit)?,
                    // A negative, fractional or symbolic exponent is left alone
                    // by `expand`, so it stays a single term.
                    _ => 1,
                }
            }
            _ => 1,
        };
        if size > limit {
            return None;
        }
        sizes.insert(id, size);
    }
    sizes.get(&root).copied()
}

/// `C(n + k - 1, k)`, the number of `k`-element multisets of `n` monomials,
/// saturated to `None` above `limit`.
fn multiset_power_bounded(n: u64, k: u64, limit: u64) -> Option<u64> {
    if k == 0 || n <= 1 {
        return Some(1);
    }
    let top = n as u128 + k as u128 - 1;
    let steps = (k as u128).min(top - k as u128);
    let mut acc: u128 = 1;
    for i in 1..=steps {
        acc = acc * (top - steps + i) / i;
        if acc > limit as u128 {
            return None;
        }
    }
    Some(acc as u64)
}

/// Flattens `expr` into `(numerator, denominator)` with a positive leading
/// denominator coefficient and exact polynomial cancellation.
pub fn as_numer_denom_flat(arena: &Arena, expr: ExprId) -> (ExprId, ExprId) {
    let _stage = zym_core::timer("r1.andf");
    let mask = arena.meta(expr).feat_mask;
    if mask & FeatFlags::HAS_NON_POS_INT_POW == 0 {
        // No denominator at any depth. A fully distributed subtree is its own
        // numerator in O(1); an unexpanded one still needs the single
        // distribution pass that collapses hidden zeros.
        if mask & FeatFlags::HAS_UNEXPANDED == 0 {
            return (lift_base(arena, expr), ExprId::ONE);
        }
        return (expand(arena, expr), ExprId::ONE);
    }
    // A non-positive power exists, so `poly_shape(expr).has_neg_pow` is
    // necessarily true (the bit propagates bottom-up through every composite).
    // Skip the full shape scan and split directly.
    // The overwhelmingly common `num * den^-1` shape can be resolved by the
    // read-only probe without a scratch scope: a non-zero image is an exact
    // coprime proof and a zero image gates the exact zero stages. A product
    // whose coefficient hides an inner sum (`2*(x/2 + y/4)`) is the exception:
    // its structural coefficient is not its content, so the flattening below
    // has to run before the pair is final.
    if let Some((num, den)) = simple_quotient(arena, expr) {
        if !coefficient_hides_content(arena, num) {
            match hidden_zero::probe_pair_readonly(arena, num, den) {
                hidden_zero::HiddenZero::Coprime => return (num, den),
                hidden_zero::HiddenZero::Zero => return (ExprId::ZERO, ExprId::ONE),
                _ => {}
            }
        }
    }
    let _scratch = zym_core::ScratchScope::enter(arena);
    let region = RegionKind::Scratch;
    let (mut num, mut den) = {
        let _t = zym_core::timer("r1.andf.rat_parts");
        match flat_quotient_parts(arena, region, expr) {
            Some(parts) => parts,
            None => rat_parts(arena, region, expr),
        }
    };
    // Layer 1: fold the exact numeric content (and a negative denominator
    // sign) into one scaling pass before any structural or polynomial stage.
    // The coprime case exits on the first term of the smaller side.
    if let Some((reduced_num, reduced_den)) = cancel_numeric_content_dag(arena, region, num, den) {
        num = reduced_num;
        den = reduced_den;
    }
    if denominator_is_negative(arena, region, den) {
        num = arena.neg(region, num);
        den = arena.neg(region, den);
        // Negation produces `-1 * Add(...)`; distribute it so the sign
        // normalisation is observable (`-(-C*R*s - 1)` -> `C*R*s + 1`).
        num = expand(arena, num);
        den = expand(arena, den);
    }
    let (num, den) = {
        let _t = zym_core::timer("r1.andf.cancel_flat");
        cancel_flat_pair(arena, region, num, den)
    };
    (arena.promote_to_base(num), arena.promote_to_base(den))
}

/// Idempotent rational normal form: a single flattened quotient with a
/// positive leading denominator and every exact common factor cancelled.
///
/// `rat_normal(rat_normal(e)) == rat_normal(e)` holds because the second pass
/// reconstructs the same `(N, D)` pair and the exact GCD finds it coprime.
pub fn rat_normal(arena: &Arena, expr: ExprId) -> ExprId {
    let _stage = zym_core::timer("r1.rat_normal");
    let (num, den) = as_numer_denom_flat(arena, expr);
    if den == ExprId::ONE {
        return num;
    }
    // A numeric denominator folds cleanly into the numerator coefficient
    // (`(3x + 2)/6` prints as `x/2 + 1/3`-style canonical Mul).
    if let Some(coeff) = arena.coeff_of(den) {
        let big = arena.big_for(RegionKind::Base);
        if let Some(inv) = Coeff8::ONE.div(coeff, big) {
            let inv_id = arena.intern_int(RegionKind::Base, inv);
            return arena.mul(RegionKind::Base, &[num, inv_id]);
        }
    }
    let inv = arena.pow(RegionKind::Base, den, arena.int(RegionKind::Base, -1));
    arena.mul(RegionKind::Base, &[num, inv])
}

/// Square-free factorization of a polynomial expression:
/// `f = content * prod_i f_i^i`. Non-polynomial inputs are returned unchanged.
pub fn factor_squarefree_expr(arena: &Arena, expr: ExprId) -> ExprId {
    let expanded = expand(arena, expr);
    let syms = collect_symbols(arena, &[expanded]);
    if syms.is_empty() {
        return expanded;
    }
    let gens = symbol_generators(arena, &syms, RegionKind::Base);
    let Ok(poly) = MPoly::from_dag(arena, expanded, &gens, Ordering::Lex) else {
        return expanded;
    };
    let factored = zym_factor::factor_squarefree(&poly, arena);
    if factored.factors.is_empty() {
        return expanded;
    }
    let region = RegionKind::Scratch;
    let mut factors = vec![arena.intern_int(region, factored.content)];
    for (f, mult) in &factored.factors {
        let base = f.to_dag(arena, region, &gens);
        if *mult == 1 {
            factors.push(base);
        } else {
            let e = arena.int(region, *mult as i64);
            factors.push(arena.pow(region, base, e));
        }
    }
    let out = arena.mul(region, &factors);
    arena.promote_to_base(out)
}

/// Multiplies two expanded polynomials (used by tests and the solver).
pub fn mul_polys_expanded(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    mul_johnson(a, b, arena)
}

/// Adds two polynomials (re-exported for the solver).
pub fn add_polys_expanded(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    add_polys(a, b, arena)
}

// ======================================================================
// High-level algebra: factor_expr / collect / together / apart
// ======================================================================

use zym_core::BigArena;
use zym_factor::{factor_univariate_z, FactorExt};
use zym_poly::roots::dense_coeffs_in;

fn base_region() -> RegionKind {
    RegionKind::Base
}

/// Public rational entry points always return base-region nodes. A fast exit
/// that returns its input must still promote a scratch expression: callers may
/// keep the result across subsequent scratch scopes.
#[inline]
fn lift_base(arena: &Arena, id: ExprId) -> ExprId {
    if id.is_scratch() {
        arena.promote_to_base(id)
    } else {
        id
    }
}

/// Rebuilds `unit * prod factor^mult` from a factorization.
fn factorization_to_expr(
    arena: &Arena,
    unit: Coeff8,
    factors: &[(MPoly, u32)],
    gens: &[ExprId],
) -> ExprId {
    let region = base_region();
    let mut parts: Vec<ExprId> = Vec::new();
    if !unit.is_one(&arena.base_big) {
        parts.push(arena.intern_int(region, unit));
    }
    for (f, m) in factors {
        let base = f.to_dag(arena, region, gens);
        if *m == 1 {
            parts.push(base);
        } else {
            parts.push(arena.pow(region, base, arena.int(region, *m as i64)));
        }
    }
    arena.mul(region, &parts)
}

/// Factors a polynomial expression into canonical irreducible factors.
///
/// Maximal non-polynomial subexpressions (`sin(x)`, `pi`, `RootOf(...)`, ...)
/// are treated as auxiliary generators, so `sin(x)^2 - 1` factors as
/// `(sin(x) - 1)(sin(x) + 1)`. Non-polynomial inputs are returned expanded.
///
/// The expression is read **directly from the caller's arena**:
/// [`MPoly::from_dag`] performs the polynomial expansion of `Add`/`Mul`/`Pow`
/// itself, so neither a private-arena copy round-trip nor a separate DAG-level
/// `expand` pass is needed. The factorization still runs inside
/// `factor_multivariate_z`'s private arena, so intermediate coefficients never
/// reach the caller's `base_big`; the factored result is emitted straight into
/// the caller's arena.
pub fn factor_expr(arena: &Arena, expr: ExprId) -> ExprId {
    let _stage = zym_core::timer("factor_expr");
    factor_expr_impl(arena, expr)
}

fn factor_expr_impl(arena: &Arena, expr: ExprId) -> ExprId {
    let _stage = zym_core::timer("fe.impl");
    // Factoring distributes over products and positive integer powers: the
    // irreducible factors of `u * v` are those of `u` and `v`, and of `u^n`
    // those of `u` with multiplicities scaled by `n`. The canonical `Mul`
    // node built below flattens the child products and re-merges equal bases
    // into powers, so this produces the same canonical form as factoring the
    // expanded product, without the expansion.
    let region = base_region();
    match arena.op(expr) {
        Op::Mul => {
            let children = arena.children_of(expr);
            if children.len() >= 2 {
                let mut parts: Vec<ExprId> = Vec::with_capacity(children.len());
                for &c in children {
                    parts.push(factor_expr_impl(arena, c));
                }
                return arena.mul(region, &parts);
            }
        }
        Op::Pow => {
            let children = arena.children_of(expr);
            if children.len() == 2 {
                if let Some(c) = arena.coeff_of(children[1]) {
                    if let Some(n) = arena.coeff_to_i64(region, c) {
                        if n >= 1 {
                            let base = factor_expr_impl(arena, children[0]);
                            return if n == 1 {
                                base
                            } else {
                                arena.pow(region, base, arena.int(region, n))
                            };
                        }
                    }
                }
            }
        }
        _ => {}
    }
    // Symbols and maximal opaque atoms become variables of one polynomial:
    // no temporary symbols and no `xreplace` pass.
    let atom_gens = atom_generators(arena, &[expr], region);
    if atom_gens.gens.is_empty() {
        return expr;
    }
    let gens = atom_gens.gens.clone();
    let Ok(poly) = ({
        let _t = zym_core::timer("fe.from_dag");
        atom_gens.convert(arena, region, expr, Ordering::DegRevLex)
    }) else {
        // Not a polynomial in the generators: the documented behaviour is to
        // return the expanded expression.
        return expand(arena, expr);
    };
    let fac = {
        let _t = zym_core::timer("fe.factor");
        poly.factor(arena)
    };
    let _emit = zym_core::timer("fe.emit");
    factorization_to_expr(arena, fac.unit, &fac.factors, &gens)
}

fn term_var_power(arena: &Arena, term: ExprId, var: SymbolId) -> Option<(u32, ExprId)> {
    let region = base_region();
    let is_var = |id: ExprId| {
        let n = arena.node(id);
        n.op() == Op::Sym && n.payload == var.0
    };
    let is_int_exp = |id: ExprId| -> Option<u32> {
        let c = arena.coeff_of(id)?;
        let k = arena.coeff_to_i64(region_of(id), c)?;
        if k >= 0 && k <= u32::MAX as i64 {
            Some(k as u32)
        } else {
            None
        }
    };
    match arena.op(term) {
        Op::Sym if is_var(term) => Some((1, ExprId::ONE)),
        Op::Pow => {
            let ch = arena.children_of(term);
            if ch.len() == 2 && is_var(ch[0]) {
                is_int_exp(ch[1]).map(|k| (k, ExprId::ONE))
            } else {
                None
            }
        }
        Op::Mul => {
            let mut degree = 0u32;
            let mut coeffs: Vec<ExprId> = Vec::new();
            for &c in arena.children_of(term) {
                if is_var(c) {
                    degree += 1;
                } else if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    if ch.len() == 2 && is_var(ch[0]) {
                        degree += is_int_exp(ch[1])?;
                    } else {
                        coeffs.push(c);
                    }
                } else {
                    coeffs.push(c);
                }
            }
            let coeff = if coeffs.is_empty() {
                ExprId::ONE
            } else {
                arena.mul(region, &coeffs)
            };
            Some((degree, coeff))
        }
        _ => None,
    }
}

/// Collects terms by powers of `var`.
///
/// `a*x^2 + b*x^2 + c*x + d -> (a + b)*x^2 + c*x + d`. Terms where `var`
/// appears through a non-polynomial subexpression (e.g. `sin(x)`) are treated
/// as degree-zero coefficients.
pub fn collect(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let region = base_region();
    let expanded = expand(arena, expr);
    let terms: Vec<ExprId> = if arena.op(expanded) == Op::Add {
        arena.children_of(expanded).to_vec()
    } else {
        vec![expanded]
    };
    let mut groups: Vec<(u32, Vec<ExprId>)> = Vec::new();
    for term in terms {
        let (degree, coeff) = match term_var_power(arena, term, var) {
            Some(v) => v,
            None => (0, term),
        };
        match groups.iter_mut().find(|(d, _)| *d == degree) {
            Some((_, list)) => list.push(coeff),
            None => groups.push((degree, vec![coeff])),
        }
    }
    groups.zym_stable_by_key(|(d, _)| *d);
    let var_expr = arena.intern_sym(region, var);
    let mut parts = Vec::with_capacity(groups.len());
    for (degree, coeffs) in groups {
        let coeff = arena.add(region, &coeffs);
        if degree == 0 {
            parts.push(coeff);
        } else if degree == 1 {
            parts.push(arena.mul(region, &[coeff, var_expr]));
        } else {
            parts.push(arena.mul(
                region,
                &[
                    coeff,
                    arena.pow(region, var_expr, arena.int(region, degree as i64)),
                ],
            ));
        }
    }
    arena.add(region, &parts)
}

fn mul_inv(arena: &Arena, num: ExprId, den: ExprId) -> ExprId {
    if den == ExprId::ONE {
        num
    } else {
        arena.mul(
            base_region(),
            &[
                num,
                arena.pow(base_region(), den, arena.int(base_region(), -1)),
            ],
        )
    }
}

/// True when `p` is primitive with a positive leading coefficient.
fn mpoly_is_primitive(p: &MPoly, big: &BigArena) -> bool {
    let mut g = Coeff8::ZERO;
    for &c in &p.coeffs {
        if c.is_zero(big) {
            continue;
        }
        match g.gcd(c, big) {
            Some(v) => g = v,
            None => return false,
        }
    }
    g.is_one(big)
}

/// A primitive polynomial of total degree one is irreducible, so `factor`
/// Content equality for two polynomials in the same context (big coefficient
/// identities are value-based, not arena-index-based).
fn same_poly_content(a: &MPoly, b: &MPoly, arena: &Arena) -> bool {
    if a.ctx != b.ctx || a.exps != b.exps || a.coeffs.len() != b.coeffs.len() {
        return false;
    }
    let big = arena.big_for(a.ctx.region);
    a.coeffs
        .iter()
        .zip(&b.coeffs)
        .all(|(&x, &y)| x.content_eq(y, big))
}

/// would only hand it back with multiplicity one. Recognising it avoids a full
/// factorization for the common `1/(x-1) + 1/(x+1) + ...` sum.
fn linear_factor(p: &MPoly, big: &BigArena) -> bool {
    if p.is_empty() || !mpoly_is_primitive(p, big) {
        return false;
    }
    let maxes = p.max_per_var();
    if maxes.iter().sum::<u64>() != 1 {
        return false;
    }
    // Its single variable term is the leading term; `Factorization` wants that
    // coefficient positive (a negative one becomes the unit's sign).
    let mut vars = vec![0u64; p.ctx.nvars];
    for i in 0..p.len() {
        p.ctx.unpack(p.exps_of(i), &mut vars);
        if vars.iter().any(|&e| e != 0) {
            return p.coeffs[i].is_positive(big);
        }
    }
    false
}

/// Combines a sum of fractions over a common denominator.
///
/// The common denominator is the **structural LCM of the factor maps** of the
/// terms: each denominator is split into hash-consed factor bases with
/// multiplicities, a factor present in two denominators is multiplied only by
/// the missing power, and identical denominators are merged with a single
/// `u32` comparison. The denominator is never expanded, and no multivariate
/// factorization or GCD runs on the hot path, so Kerr/RN denominators such as
/// `Σ^2 Δ` and `Σ Δ^2` combine to `Σ^2 Δ^2` in microseconds.
///
/// Function applications, roots and extension leaves are lifted natively as
/// `MPoly` atom generators (no temporary symbols, no `xreplace`). The only
/// structural factorization performed is `a^2 - b^2 = (a-b)(a+b)`, which keeps
/// the historical `1/(x-1) + 1/(x^2-1)` LCM exact without invoking the
/// factorizer.
pub fn together(arena: &Arena, expr: ExprId) -> ExprId {
    let _stage = zym_core::timer("r1.together");
    let is_add = arena.op(expr) == Op::Add;
    // Fast exit 1: no denominator outside opaque atoms (and no rational
    // coefficient that needs a numeric LCM for a sum).
    let shape = poly_shape(arena, expr);
    if !shape.has_neg_pow && (!is_add || !shape.has_rat) {
        return if shape.flat {
            lift_base(arena, expr)
        } else {
            expand(arena, expr)
        };
    }
    // Fast exit 2: already a single quotient `N / D` with flat sides.
    if is_flat_quotient(arena, expr) {
        return lift_base(arena, expr);
    }
    let expanded = {
        let _t = zym_core::timer("r1.together.expand");
        expand_for_together(arena, base_region(), expr)
    };
    if !contains_negative_power(arena, expanded) {
        return expanded;
    }
    if let Some(out) = together_factored(arena, expanded) {
        return out;
    }
    together_legacy(arena, expanded)
}

/// Historical polynomial-factorization LCM, kept as a correctness fallback for
/// denominator shapes the structural splitter rejects.
fn together_legacy(arena: &Arena, expanded: ExprId) -> ExprId {
    let region = base_region();
    let terms: Vec<ExprId> = if arena.op(expanded) == Op::Add {
        arena.children_of(expanded).to_vec()
    } else {
        vec![expanded]
    };
    let mut pairs: Vec<(ExprId, ExprId)> = Vec::with_capacity(terms.len());
    {
        let _t = zym_core::timer("r1.together.num_den");
        for t in terms {
            pairs.push(num_den(arena, region, t));
        }
    }
    if pairs.iter().all(|(_, d)| *d == ExprId::ONE) {
        return expanded;
    }
    let all_roots: Vec<ExprId> = pairs.iter().flat_map(|&(n, d)| [n, d]).collect();
    let atom_gens = atom_generators(arena, &all_roots, region);
    let gens = atom_gens.gens.clone();
    // One conversion and one factorization per distinct denominator: equal
    // denominators are the same hash-consed `ExprId`, and different ones that
    // expand to the same polynomial reuse the earlier factorization.
    let mut unique: Vec<(MPoly, zym_factor::Factorization)> = Vec::new();
    let mut slot_of: Vec<usize> = vec![usize::MAX; pairs.len()];
    let mut polynomial_dens = !gens.is_empty();
    if polynomial_dens {
        let _t = zym_core::timer("r1.together.mpoly_factor");
        for (i, &(_, d)) in pairs.iter().enumerate() {
            if d == ExprId::ONE {
                continue;
            }
            let Ok(p) = atom_gens.convert(arena, region, d, Ordering::Lex) else {
                polynomial_dens = false;
                break;
            };
            let slot = match unique
                .iter()
                .position(|(q, _)| same_poly_content(q, &p, arena))
            {
                Some(slot) => slot,
                None => {
                    let mut fac = if linear_factor(&p, &arena.base_big) {
                        zym_factor::Factorization {
                            unit: Coeff8::ONE,
                            factors: vec![(p.clone(), 1)],
                        }
                    } else {
                        p.factor(arena)
                    };
                    // Guard the LCM against a factorizer unit bug: only use
                    // the factored form when `unit * prod f^m` reconstructs
                    // the denominator exactly. Otherwise fall back to the
                    // plain product denominator (unit one, no factor
                    // sharing), which is always correct.
                    if !same_poly_content(&fac.reconstruct(arena), &p, arena) {
                        fac = zym_factor::Factorization {
                            unit: Coeff8::ONE,
                            factors: vec![(p.clone(), 1)],
                        };
                    }
                    unique.push((p, fac));
                    unique.len() - 1
                }
            };
            slot_of[i] = slot;
        }
    }
    if polynomial_dens {
        let mut lcm_factors: Vec<(MPoly, u32)> = Vec::new();
        for (_, fac) in &unique {
            for (f, m) in &fac.factors {
                if let Some(entry) = lcm_factors.iter_mut().find(|(g, _)| g == f) {
                    entry.1 = entry.1.max(*m);
                } else {
                    lcm_factors.push((f.clone(), *m));
                }
            }
        }
        let mut base_nodes: Vec<ExprId> = Vec::with_capacity(lcm_factors.len());
        let mut pow_nodes: Vec<ExprId> = Vec::with_capacity(lcm_factors.len());
        for (f, m) in &lcm_factors {
            let base = f.to_dag(arena, region, &gens);
            pow_nodes.push(if *m == 1 {
                base
            } else {
                arena.pow(region, base, arena.int(region, *m as i64))
            });
            base_nodes.push(base);
        }
        let d_expr = if pow_nodes.is_empty() {
            ExprId::ONE
        } else {
            arena.mul(region, &pow_nodes)
        };
        // `d = unit * prod f^m`, so `L / d = prod f^(lcm_m - m) / unit`.
        // The `f^lcm_m` nodes of `d_expr` are reused for the factors each
        // denominator already carries.
        let mut missing: Vec<ExprId> = Vec::with_capacity(unique.len());
        for (_, fac) in &unique {
            let mut parts = Vec::new();
            for (j, (f, m)) in lcm_factors.iter().enumerate() {
                let have = fac
                    .factors
                    .iter()
                    .find(|(g, _)| g == f)
                    .map(|(_, k)| *k)
                    .unwrap_or(0);
                if *m > have {
                    let e = *m - have;
                    parts.push(if e == *m {
                        pow_nodes[j]
                    } else if e == 1 {
                        base_nodes[j]
                    } else {
                        arena.pow(region, base_nodes[j], arena.int(region, e as i64))
                    });
                }
            }
            if !fac.unit.is_one(&arena.base_big) {
                match Coeff8::ONE.div(fac.unit, &arena.base_big) {
                    Some(inv) => parts.push(arena.intern_int(region, inv)),
                    None => {
                        polynomial_dens = false;
                        break;
                    }
                }
            }
            missing.push(if parts.is_empty() {
                ExprId::ONE
            } else {
                arena.mul(region, &parts)
            });
        }
        if polynomial_dens {
            let mut num_terms = Vec::with_capacity(pairs.len());
            for (i, &(n, d)) in pairs.iter().enumerate() {
                let miss = if d == ExprId::ONE {
                    d_expr
                } else {
                    missing[slot_of[i]]
                };
                if n == ExprId::ONE {
                    num_terms.push(miss);
                } else {
                    num_terms.push(arena.mul(region, &[n, miss]));
                }
            }
            let n_expr = arena.add(region, &num_terms);
            return mul_inv(arena, n_expr, d_expr);
        }
    }
    // Fallback: product of all denominators.
    let mut d_expr = ExprId::ONE;
    for &(_, d) in &pairs {
        d_expr = arena.mul(region, &[d_expr, d]);
    }
    let mut num_terms = Vec::with_capacity(pairs.len());
    for i in 0..pairs.len() {
        let (n, _) = pairs[i];
        let mut factors = vec![n];
        for (j, &(_, d)) in pairs.iter().enumerate() {
            if i != j {
                factors.push(d);
            }
        }
        num_terms.push(arena.mul(region, &factors));
    }
    let n_expr = arena.add(region, &num_terms);
    mul_inv(arena, n_expr, d_expr)
}

// ----------------------------------------------------------------------
// Dense univariate arithmetic for `apart`
// ----------------------------------------------------------------------

fn dtrim(mut v: Vec<Coeff8>, big: &BigArena) -> Vec<Coeff8> {
    while v.last().map(|c| c.is_zero(big)).unwrap_or(false) {
        v.pop();
    }
    v
}

fn dsub(a: &[Coeff8], b: &[Coeff8], big: &BigArena) -> Vec<Coeff8> {
    let n = a.len().max(b.len());
    let mut out = vec![Coeff8::ZERO; n];
    for i in 0..n {
        out[i] = a
            .get(i)
            .copied()
            .unwrap_or(Coeff8::ZERO)
            .sub(b.get(i).copied().unwrap_or(Coeff8::ZERO), big);
    }
    dtrim(out, big)
}

fn dmul(a: &[Coeff8], b: &[Coeff8], big: &BigArena) -> Vec<Coeff8> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![Coeff8::ZERO; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        if x.is_zero(big) {
            continue;
        }
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = out[i + j].add(x.mul(y, big), big);
        }
    }
    dtrim(out, big)
}

fn ddivrem(a: &[Coeff8], b: &[Coeff8], big: &BigArena) -> Option<(Vec<Coeff8>, Vec<Coeff8>)> {
    let b = dtrim(b.to_vec(), big);
    if b.is_empty() {
        return None;
    }
    let mut rem = dtrim(a.to_vec(), big);
    let db = b.len() - 1;
    if rem.len() <= db {
        return Some((Vec::new(), rem));
    }
    let lead = b[db];
    let mut quot = vec![Coeff8::ZERO; rem.len() - db];
    while rem.len() > db {
        let shift = rem.len() - 1 - db;
        // Exact integer quotients are the common case (monic divisors, exact
        // factor division); taking them with `div_exact` keeps the whole
        // elimination integral instead of materializing a rational per step.
        let f = match rem[rem.len() - 1].div_exact(lead, big) {
            Some(q) => q,
            None => rem[rem.len() - 1].div(lead, big)?,
        };
        quot[shift] = f;
        for (i, &c) in b.iter().enumerate() {
            rem[i + shift] = rem[i + shift].sub(f.mul(c, big), big);
        }
        rem = dtrim(rem, big);
    }
    Some((quot, rem))
}

/// Integer content (gcd of the coefficients) of a dense polynomial.
fn dcontent(a: &[Coeff8], big: &BigArena) -> Option<Coeff8> {
    let mut g = Coeff8::ZERO;
    for &c in a {
        if c.is_zero(big) {
            continue;
        }
        g = g.gcd(c, big)?;
    }
    Some(g)
}

/// Divides a dense polynomial by its integer content and makes the leading
/// coefficient positive. `None` when a coefficient is not an integer.
fn dprimitive(a: &[Coeff8], big: &BigArena) -> Option<Vec<Coeff8>> {
    let a = dtrim(a.to_vec(), big);
    if a.is_empty() {
        return Some(a);
    }
    let g = dcontent(&a, big)?;
    let mut out = if g.is_one(big) {
        a
    } else {
        a.iter()
            .map(|&c| c.div_exact(g, big))
            .collect::<Option<Vec<_>>>()?
    };
    if out.last().map(|c| c.is_negative(big)).unwrap_or(false) {
        for c in out.iter_mut() {
            *c = c.neg(big);
        }
    }
    Some(out)
}

/// Pseudo-remainder `lc(b)^k * a mod b`: Euclidean elimination that multiplies
/// by `lc(b)` instead of dividing by it, so integral inputs never produce
/// rational coefficients.
fn dprem(a: &[Coeff8], b: &[Coeff8], big: &BigArena) -> Option<Vec<Coeff8>> {
    let b = dtrim(b.to_vec(), big);
    if b.is_empty() {
        return None;
    }
    let mut r = dtrim(a.to_vec(), big);
    let db = b.len() - 1;
    let lead = b[db];
    while r.len() > db {
        // `r <- lc(b)·r - lc(r)·x^(deg r - deg b)·b`: the leading term is
        // cancelled by construction, so the degree drops every step.
        let shift = r.len() - 1 - db;
        let f = r[r.len() - 1];
        r = dscale(&r, lead, big);
        for (i, &c) in b.iter().enumerate() {
            r[i + shift] = r[i + shift].sub(f.mul(c, big), big);
        }
        r = dtrim(r, big);
    }
    Some(r)
}

/// Primitive polynomial remainder sequence: `lc(b)^k * a mod b` followed by
/// content removal at each step.
fn dgcd_primitive(mut r0: Vec<Coeff8>, mut r1: Vec<Coeff8>, big: &BigArena) -> Option<Vec<Coeff8>> {
    if r0.is_empty() || r1.is_empty() {
        return Some(if r0.is_empty() { r1 } else { r0 });
    }
    loop {
        let r = dprem(&r0, &r1, big)?;
        if r.is_empty() {
            return Some(r1);
        }
        r0 = r1;
        r1 = dprimitive(&r, big)?;
    }
}

/// GCD of two dense polynomials with a positive leading coefficient.
///
/// With integer coefficients the fraction-free primitive PRS is used, so no
/// intermediate rational ever appears; the result is primitive, which is
/// enough for `apart`, where the gcd is divided out exactly.
fn dgcd(a: &[Coeff8], b: &[Coeff8], big: &BigArena) -> Vec<Coeff8> {
    if let (Some(r0), Some(r1)) = (dprimitive(a, big), dprimitive(b, big)) {
        if let Some(g) = dgcd_primitive(r0, r1, big) {
            return g;
        }
    }
    let mut r0 = dtrim(a.to_vec(), big);
    let mut r1 = dtrim(b.to_vec(), big);
    while !r1.is_empty() {
        let (_, r) = ddivrem(&r0, &r1, big).unwrap_or((Vec::new(), Vec::new()));
        r0 = r1;
        r1 = r;
    }
    let r0 = dtrim(r0, big);
    match r0.last() {
        Some(&lead) if !lead.is_zero(big) && !lead.is_one(big) => {
            match Coeff8::ONE.div(lead, big) {
                Some(inv) => r0.iter().map(|&c| c.mul(inv, big)).collect(),
                None => r0,
            }
        }
        _ => r0,
    }
}

fn dpow(a: &[Coeff8], k: u32, big: &BigArena) -> Vec<Coeff8> {
    let mut acc = vec![Coeff8::ONE];
    for _ in 0..k {
        acc = dmul(&acc, a, big);
    }
    acc
}

fn dscale(a: &[Coeff8], s: Coeff8, big: &BigArena) -> Vec<Coeff8> {
    dtrim(a.iter().map(|&c| c.mul(s, big)).collect(), big)
}

fn dense_to_expr(arena: &Arena, d: &[Coeff8], var: ExprId) -> ExprId {
    let region = base_region();
    let mut terms = Vec::new();
    for (e, &c) in d.iter().enumerate() {
        if c.is_zero(&arena.base_big) {
            continue;
        }
        let ce = arena.intern_int(region, c);
        if e == 0 {
            terms.push(ce);
        } else if e == 1 {
            terms.push(arena.mul(region, &[ce, var]));
        } else {
            terms.push(arena.mul(
                region,
                &[ce, arena.pow(region, var, arena.int(region, e as i64))],
            ));
        }
    }
    arena.add(region, &terms)
}

fn egcd_dense(
    a: &[Coeff8],
    b: &[Coeff8],
    big: &BigArena,
) -> (Vec<Coeff8>, Vec<Coeff8>, Vec<Coeff8>) {
    let mut r0 = dtrim(a.to_vec(), big);
    let mut r1 = dtrim(b.to_vec(), big);
    let mut s0 = vec![Coeff8::ONE];
    let mut s1 = Vec::new();
    let mut t0 = Vec::new();
    let mut t1 = vec![Coeff8::ONE];
    while !r1.is_empty() {
        let (q, r) = ddivrem(&r0, &r1, big).unwrap_or((Vec::new(), Vec::new()));
        r0 = r1;
        r1 = r;
        let s2 = dsub(&s0, &dmul(&q, &s1, big), big);
        s0 = s1;
        s1 = s2;
        let t2 = dsub(&t0, &dmul(&q, &t1, big), big);
        t0 = t1;
        t1 = t2;
    }
    (r0, s0, t0)
}

// ----------------------------------------------------------------------
// Symbolic-coefficient partial fractions
// ----------------------------------------------------------------------

/// Dense polynomial in the `apart` variable whose coefficients are opaque
/// `ExprId`s. Symbolic parameters live inside the coefficients, so the exact
/// rational-function field operations below never expand them into the
/// polynomial ring.
#[derive(Clone, Debug, Default)]
struct SymDense {
    c: Vec<ExprId>,
}

impl SymDense {
    fn constant(x: ExprId) -> Self {
        if x == ExprId::ZERO {
            Self::default()
        } else {
            Self { c: vec![x] }
        }
    }

    fn is_zero(&self) -> bool {
        self.c.iter().all(|&x| x == ExprId::ZERO)
    }

    fn degree(&self) -> Option<usize> {
        self.c.iter().rposition(|&x| x != ExprId::ZERO)
    }

    fn trim(mut self) -> Self {
        while matches!(self.c.last(), Some(&ExprId::ZERO)) {
            self.c.pop();
        }
        self
    }

    fn coeff(&self, degree: usize) -> ExprId {
        self.c.get(degree).copied().unwrap_or(ExprId::ZERO)
    }
}

fn sym_dense_add(arena: &Arena, region: RegionKind, a: &SymDense, b: &SymDense) -> SymDense {
    let len = a.c.len().max(b.c.len());
    let mut c = Vec::with_capacity(len);
    for i in 0..len {
        c.push(arena.add(region, &[a.coeff(i), b.coeff(i)]));
    }
    SymDense { c }.trim()
}

fn sym_dense_mul(arena: &Arena, region: RegionKind, a: &SymDense, b: &SymDense) -> SymDense {
    if a.is_zero() || b.is_zero() {
        return SymDense::default();
    }
    let mut c = vec![ExprId::ZERO; a.c.len() + b.c.len() - 1];
    for (i, &x) in a.c.iter().enumerate() {
        if x == ExprId::ZERO {
            continue;
        }
        for (j, &y) in b.c.iter().enumerate() {
            if y == ExprId::ZERO {
                continue;
            }
            let prod = arena.mul(region, &[x, y]);
            c[i + j] = arena.add(region, &[c[i + j], prod]);
        }
    }
    SymDense { c }.trim()
}

fn sym_dense_pow(arena: &Arena, region: RegionKind, base: &SymDense, mut exp: u32) -> SymDense {
    let mut acc = SymDense::constant(ExprId::ONE);
    let mut cur = base.clone();
    while exp > 0 {
        if exp & 1 == 1 {
            acc = sym_dense_mul(arena, region, &acc, &cur);
        }
        exp >>= 1;
        if exp > 0 {
            cur = sym_dense_mul(arena, region, &cur, &cur);
        }
    }
    acc
}

/// Exact integer exponent of a canonical `Int` leaf, if it fits in `i64`.
fn sym_int_exp(arena: &Arena, id: ExprId) -> Option<i64> {
    let c = arena.coeff_of(id)?;
    arena.coeff_to_i64(region_of(id), c)
}

/// Whether `sym` occurs anywhere in `root` (with an O(1) feature-mask exit).
fn expr_contains_symbol(arena: &Arena, root: ExprId, sym: SymbolId) -> bool {
    if arena.meta(root).feat_mask & FeatFlags::HAS_SYM == 0 {
        return false;
    }
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        let node = arena.node(id);
        if node.op() == Op::Sym {
            if node.payload == sym.0 {
                return true;
            }
            continue;
        }
        if !node.is_leaf() {
            for &c in arena.children_of(id) {
                stack.push(c);
            }
        }
    }
    false
}

/// Converts one DAG subtree to a dense polynomial in `var`, treating every
/// `var`-free subexpression as an opaque coefficient.
fn sym_dense_from_expr(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    var: SymbolId,
    depth: u32,
) -> Option<SymDense> {
    if depth > 256 {
        return None;
    }
    match arena.op(id) {
        Op::Zero | Op::Int | Op::Rat => Some(SymDense::constant(id)),
        Op::Sym => {
            if arena.node(id).payload == var.0 {
                Some(SymDense {
                    c: vec![ExprId::ZERO, ExprId::ONE],
                })
            } else {
                Some(SymDense::constant(id))
            }
        }
        Op::Add => {
            let mut acc = SymDense::default();
            for &c in arena.children_of(id) {
                let p = sym_dense_from_expr(arena, region, c, var, depth + 1)?;
                acc = sym_dense_add(arena, region, &acc, &p);
            }
            Some(acc)
        }
        Op::Mul => {
            let mut acc = SymDense::constant(ExprId::ONE);
            for &c in arena.children_of(id) {
                let p = sym_dense_from_expr(arena, region, c, var, depth + 1)?;
                acc = sym_dense_mul(arena, region, &acc, &p);
            }
            Some(acc)
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let exp = sym_int_exp(arena, ch[1])?;
            if !(0..=64).contains(&exp) {
                return None;
            }
            let base = sym_dense_from_expr(arena, region, ch[0], var, depth + 1)?;
            Some(sym_dense_pow(arena, region, &base, exp as u32))
        }
        _ => {
            if expr_contains_symbol(arena, id, var) {
                None
            } else {
                Some(SymDense::constant(id))
            }
        }
    }
}

/// Horner evaluation of a symbolic-coefficient polynomial at `x`.
fn sym_dense_eval(arena: &Arena, region: RegionKind, p: &SymDense, x: ExprId) -> Option<ExprId> {
    let mut acc = ExprId::ZERO;
    for &c in p.c.iter().rev() {
        acc = arena.add(region, &[arena.mul(region, &[acc, x]), c]);
        if arena.meta(acc).n_ops > 8192 {
            return None;
        }
    }
    Some(rat_normal(arena, acc))
}

fn sym_dense_derivative(arena: &Arena, region: RegionKind, p: &SymDense) -> SymDense {
    if p.c.len() <= 1 {
        return SymDense::default();
    }
    let mut c = Vec::with_capacity(p.c.len() - 1);
    for (k, &coeff) in p.c.iter().enumerate().skip(1) {
        if coeff == ExprId::ZERO {
            c.push(ExprId::ZERO);
            continue;
        }
        let k_expr = arena.int(region, k as i64);
        c.push(arena.mul(region, &[k_expr, coeff]));
    }
    SymDense { c }.trim()
}

/// Exact field division in the coefficient field of rational functions.
fn sym_dense_div(arena: &Arena, region: RegionKind, num: ExprId, den: ExprId) -> Option<ExprId> {
    if den == ExprId::ZERO {
        return None;
    }
    if num == ExprId::ZERO {
        return Some(ExprId::ZERO);
    }
    if den == ExprId::ONE {
        return Some(num);
    }
    let inv = arena.pow(region, den, arena.int(region, -1));
    Some(rat_normal(arena, arena.mul(region, &[num, inv])))
}

/// Exact dense division `n = q*d + r` over the symbolic coefficient field.
fn sym_dense_divrem(
    arena: &Arena,
    region: RegionKind,
    n: &SymDense,
    d: &SymDense,
) -> Option<(SymDense, SymDense)> {
    let d_deg = d.degree()?;
    let lead = d.c[d_deg];
    if lead == ExprId::ZERO {
        return None;
    }
    let mut r = n.clone();
    let mut q = vec![ExprId::ZERO; n.degree().map(|v| v.saturating_sub(d_deg) + 1).unwrap_or(0)];
    while let Some(r_deg) = r.degree() {
        if r_deg < d_deg {
            break;
        }
        let shift = r_deg - d_deg;
        let coeff = sym_dense_div(arena, region, r.c[r_deg], lead)?;
        q[shift] = coeff;
        for k in 0..=d_deg {
            if d.c[k] == ExprId::ZERO {
                continue;
            }
            let prod = arena.mul(region, &[coeff, d.c[k]]);
            let next = arena.add(
                region,
                &[
                    r.c.get(shift + k).copied().unwrap_or(ExprId::ZERO),
                    arena.neg(region, prod),
                ],
            );
            if shift + k >= r.c.len() {
                r.c.resize(shift + k + 1, ExprId::ZERO);
            }
            r.c[shift + k] = rat_normal(arena, next);
        }
        r = r.trim();
        if r.degree() == Some(r_deg) {
            return None;
        }
        if r.c.iter().any(|&c| arena.meta(c).n_ops > 8192) {
            return None;
        }
    }
    Some((SymDense { c: q }.trim(), r))
}

/// Extracts `scale * prod_i (linear_i)^(mult_i)` from a denominator, where
/// every non-linear, `var`-free factor is absorbed into the scalar `scale`.
fn sym_linear_factors(
    arena: &Arena,
    region: RegionKind,
    den: ExprId,
    var: SymbolId,
) -> Option<(ExprId, Vec<(ExprId, u32)>)> {
    let mut scale = ExprId::ONE;
    let mut factors: Vec<(ExprId, u32)> = Vec::new();
    collect_sym_linear_factors(arena, region, den, var, 1, &mut scale, &mut factors)?;
    let total: u32 = factors.iter().map(|(_, m)| *m).sum();
    if total > 12 {
        return None;
    }
    Some((scale, factors))
}

fn collect_sym_linear_factors(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    var: SymbolId,
    mult: u32,
    scale: &mut ExprId,
    factors: &mut Vec<(ExprId, u32)>,
) -> Option<()> {
    if mult == 0 {
        return Some(());
    }
    match arena.op(id) {
        Op::Mul => {
            for &c in arena.children_of(id) {
                collect_sym_linear_factors(arena, region, c, var, mult, scale, factors)?;
            }
            Some(())
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() != 2 {
                return None;
            }
            let exp = sym_int_exp(arena, ch[1])?;
            if exp <= 0 {
                return None;
            }
            let total = mult.checked_mul(exp as u32)?;
            collect_sym_linear_factors(arena, region, ch[0], var, total, scale, factors)
        }
        _ => {
            if !expr_contains_symbol(arena, id, var) {
                let powered = if mult == 1 {
                    id
                } else {
                    arena.pow(region, id, arena.int(region, mult as i64))
                };
                *scale = arena.mul(region, &[*scale, powered]);
                return Some(());
            }
            let p = sym_dense_from_expr(arena, region, id, var, 0)?;
            if p.degree() == Some(1) {
                factors.push((id, mult));
                Some(())
            } else {
                None
            }
        }
    }
}

/// Exact Gaussian elimination over the rational-function coefficient field.
fn sym_solve_linear(
    arena: &Arena,
    region: RegionKind,
    mat: &mut [Vec<ExprId>],
    rhs: &mut [ExprId],
) -> Option<Vec<ExprId>> {
    let n = rhs.len();
    for col in 0..n {
        let pivot = (col..n).find(|&r| mat[r][col] != ExprId::ZERO)?;
        if pivot != col {
            mat.swap(col, pivot);
            rhs.swap(col, pivot);
        }
        let p = mat[col][col];
        mat[col][col] = ExprId::ONE;
        for k in (col + 1)..n {
            mat[col][k] = sym_dense_div(arena, region, mat[col][k], p)?;
        }
        rhs[col] = sym_dense_div(arena, region, rhs[col], p)?;
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = mat[r][col];
            if factor == ExprId::ZERO {
                continue;
            }
            mat[r][col] = ExprId::ZERO;
            for k in (col + 1)..n {
                let prod = arena.mul(region, &[factor, mat[col][k]]);
                mat[r][k] = rat_normal(arena, arena.sub(region, mat[r][k], prod));
                if arena.meta(mat[r][k]).n_ops > 8192 {
                    return None;
                }
            }
            let prod = arena.mul(region, &[factor, rhs[col]]);
            rhs[r] = rat_normal(arena, arena.sub(region, rhs[r], prod));
            if arena.meta(rhs[r]).n_ops > 8192 {
                return None;
            }
        }
    }
    Some(rhs.to_vec())
}

fn sym_piece(arena: &Arena, region: RegionKind, coeff: ExprId, base: ExprId, power: u32) -> ExprId {
    let denom = if power == 1 {
        base
    } else {
        arena.pow(region, base, arena.int(region, power as i64))
    };
    let inv = arena.pow(region, denom, arena.int(region, -1));
    if coeff == ExprId::ONE {
        inv
    } else {
        arena.mul(region, &[coeff, inv])
    }
}

fn sym_dense_to_expr(arena: &Arena, region: RegionKind, p: &SymDense, var_expr: ExprId) -> ExprId {
    let mut terms = Vec::new();
    for (e, &c) in p.c.iter().enumerate() {
        if c == ExprId::ZERO {
            continue;
        }
        if e == 0 {
            terms.push(c);
        } else if e == 1 {
            terms.push(arena.mul(region, &[c, var_expr]));
        } else {
            terms.push(arena.mul(
                region,
                &[c, arena.pow(region, var_expr, arena.int(region, e as i64))],
            ));
        }
    }
    arena.add(region, &terms)
}

fn sym_dense_eq(a: &SymDense, b: &SymDense) -> bool {
    let len = a.c.len().max(b.c.len());
    (0..len).all(|i| a.coeff(i) == b.coeff(i))
}

/// Symbolic-coefficient partial fractions: Heaviside cover-up for distinct
/// linear factors and a small exact linear solve for repeated factors.
///
/// Returns `None` whenever the denominator is not a product of linear factors
/// in `var` or the result cannot be verified exactly; callers then fall back
/// to `together`.
fn apart_symbolic(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    region: RegionKind,
) -> Option<ExprId> {
    let (num, den) = num_den_combined(arena, region, expr);
    if den == ExprId::ONE {
        return None;
    }
    if arena.meta(num).n_ops > 4096 || arena.meta(den).n_ops > 4096 {
        return None;
    }
    let (scale, factors) = sym_linear_factors(arena, region, den, var)?;
    if factors.is_empty() {
        return None;
    }
    let total: u32 = factors.iter().map(|(_, m)| *m).sum();
    if total == 0 || total > 12 {
        return None;
    }
    let var_expr = arena.intern_sym(region, var);
    let numerator = sym_dense_from_expr(arena, region, num, var, 0)?;
    let mut den_poly = SymDense::constant(scale);
    let mut factor_polys: Vec<SymDense> = Vec::with_capacity(factors.len());
    for &(base, mult) in &factors {
        let p = sym_dense_from_expr(arena, region, base, var, 0)?;
        if p.degree() != Some(1) {
            return None;
        }
        den_poly = sym_dense_mul(
            arena,
            region,
            &den_poly,
            &sym_dense_pow(arena, region, &p, mult),
        );
        factor_polys.push(p);
    }
    // The extracted factors must reproduce the original denominator exactly.
    let den_direct = sym_dense_from_expr(arena, region, den, var, 0)?;
    if !sym_dense_eq(&den_poly, &den_direct) {
        return None;
    }
    if den_poly.degree() != Some(total as usize) {
        return None;
    }
    let (quot, rem) = sym_dense_divrem(arena, region, &numerator, &den_poly)?;
    let mut pieces: Vec<ExprId> = Vec::new();
    if !quot.is_zero() {
        pieces.push(sym_dense_to_expr(arena, region, &quot, var_expr));
    }
    if rem.is_zero() {
        return Some(arena.add(region, &pieces));
    }

    if factors.iter().all(|&(_, m)| m == 1) {
        // Heaviside cover-up: R/D = sum B_i / (a_i x + b_i), with
        // B_i = a_i * R(r_i) / D'(r_i) and r_i = -b_i / a_i.
        let derivative = sym_dense_derivative(arena, region, &den_poly);
        for (i, &(base, _)) in factors.iter().enumerate() {
            let p = &factor_polys[i];
            let a1 = p.coeff(1);
            let b0 = p.coeff(0);
            let r = sym_dense_div(arena, region, arena.neg(region, b0), a1)?;
            let rv = sym_dense_eval(arena, region, &rem, r)?;
            let dv = sym_dense_eval(arena, region, &derivative, r)?;
            let residue = sym_dense_div(arena, region, arena.mul(region, &[a1, rv]), dv)?;
            if residue == ExprId::ZERO {
                continue;
            }
            pieces.push(sym_piece(arena, region, residue, base, 1));
        }
    } else {
        // Repeated factors: equate coefficients of
        // R = sum_{i,j} c_{i,j} * D / (a_i x + b_i)^j.
        let mut unknowns: Vec<(usize, u32)> = Vec::new();
        for (i, &(_, mult)) in factors.iter().enumerate() {
            for j in 1..=mult {
                unknowns.push((i, j));
            }
        }
        let dim = unknowns.len();
        if dim != total as usize {
            return None;
        }
        let mut mat = vec![vec![ExprId::ZERO; dim]; dim];
        for (u, &(i, j)) in unknowns.iter().enumerate() {
            let mut basis = SymDense::constant(scale);
            for (k, &(_, mult)) in factors.iter().enumerate() {
                let exp = if k == i { mult - j } else { mult };
                if exp > 0 {
                    basis = sym_dense_mul(
                        arena,
                        region,
                        &basis,
                        &sym_dense_pow(arena, region, &factor_polys[k], exp),
                    );
                }
            }
            for degree in 0..dim {
                mat[degree][u] = basis.coeff(degree);
            }
        }
        let mut rhs: Vec<ExprId> = (0..dim).map(|k| rem.coeff(k)).collect();
        let solution = sym_solve_linear(arena, region, &mut mat, &mut rhs)?;
        for (u, &(i, j)) in unknowns.iter().enumerate() {
            let coeff = solution[u];
            if coeff == ExprId::ZERO {
                continue;
            }
            pieces.push(sym_piece(arena, region, coeff, factors[i].0, j));
        }
    }
    let result = arena.add(region, &pieces);
    // Exact verification: together(result - original) must cancel to zero.
    let diff = arena.sub(region, result, expr);
    let collected = together(arena, diff);
    if cancel(arena, collected) == ExprId::ZERO {
        Some(result)
    } else {
        None
    }
}

/// Partial fraction decomposition of a univariate rational expression.
///
/// Rational-coefficient input uses the dense integer path; a rational
/// function with symbolic parameters in the numerator and distinct linear
/// factors in the denominator uses the Heaviside cover-up path, and repeated
/// linear factors use an exact symbolic linear solve.
///
/// Like [`factor_expr`], the decomposition is computed in a private arena and
/// only the final expression is copied back into the caller's arena.
pub fn apart(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let local = zym_core::private_arena();
    let name = arena.symbols.name(var).to_string();
    let Some(local_expr) = local.copy_expr_from(arena, expr, base_region()) else {
        return apart_impl(arena, expr, var);
    };
    let local_var = local.symbols.intern(&name);
    let out = apart_impl(&local, local_expr, local_var);
    arena
        .copy_expr_from(&local, out, base_region())
        .unwrap_or_else(|| apart_impl(arena, expr, var))
}

fn apart_impl(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let big = &arena.base_big;
    let region = base_region();
    // One `(numerator, denominator)` split is all this needs: a single
    // rational is already `n·d^-1`, so routing it through `together` first
    // would expand its denominator, invert it and square it (degree 14 over
    // degree 16 for `(2x^2+3x+4)/((x-1)^2(x^2+1))`). A sum of fractions is
    // still collected over its distinct denominators. The denominator is
    // factored exactly once, below.
    let (num, den) = num_den_combined(arena, region, expr);
    let fallback = |arena: &Arena| together(arena, expr);
    if den == ExprId::ONE {
        return expand(arena, expr);
    }
    let var_expr = arena.intern_sym(region, var);
    let gens = [var_expr];
    let (Ok(pnum), Ok(pden)) = (
        MPoly::from_dag(arena, num, &gens, Ordering::Lex),
        MPoly::from_dag(arena, den, &gens, Ordering::Lex),
    ) else {
        // Symbolic coefficients in the numerator (or symbolic linear factors
        // in the denominator) cannot enter the integer dense representation.
        return apart_symbolic(arena, expr, var, region).unwrap_or_else(|| fallback(arena));
    };
    let (Some(mut n), Some(mut d)) = (
        dense_coeffs_in(&pnum, 0, arena),
        dense_coeffs_in(&pden, 0, arena),
    ) else {
        return apart_symbolic(arena, expr, var, region).unwrap_or_else(|| fallback(arena));
    };
    if d.len() <= 1 {
        return fallback(arena);
    }
    // Cancel the polynomial gcd.
    let g = dgcd(&n, &d, big);
    if g.len() > 1 {
        if let (Some((qn, rn)), Some((qd, rd))) = (ddivrem(&n, &g, big), ddivrem(&d, &g, big)) {
            if rn.is_empty() && rd.is_empty() {
                n = dtrim(qn, big);
                d = dtrim(qd, big);
            }
        }
    }
    if d.len() <= 1 {
        return dense_to_expr(arena, &n, var_expr);
    }
    // Monic denominator.
    let lead = d[d.len() - 1];
    if let Some(inv) = Coeff8::ONE.div(lead, big) {
        n = dscale(&n, inv, big);
        d = dscale(&d, inv, big);
    }
    // Polynomial part.
    let (quot, rem) = ddivrem(&n, &d, big).unwrap_or((Vec::new(), n.clone()));
    if rem.is_empty() {
        return dense_to_expr(arena, &quot, var_expr);
    }
    let d_mp = {
        let ctx = zym_poly::ctx::MPolyCtx::new(1, Ordering::Lex);
        let mut p = MPoly::with_capacity(ctx.clone(), d.len());
        for (e, &c) in d.iter().enumerate() {
            if c.is_zero(big) {
                continue;
            }
            p.push_term(&ctx.pack(&[e as u64]), c);
        }
        p.normalize(arena);
        p
    };
    let fac = factor_univariate_z(&d_mp, 0, arena);
    let mut pieces: Vec<ExprId> = Vec::new();
    if !quot.is_empty() {
        pieces.push(dense_to_expr(arena, &quot, var_expr));
    }
    let r = rem;
    for (f, mult) in &fac.factors {
        if *mult == 0 {
            continue;
        }
        let Some(fp) = dense_coeffs_in(f, 0, arena) else {
            return fallback(arena);
        };
        let p_pow = dpow(&fp, *mult, big);
        let Some((d_i, d_r)) = ddivrem(&d, &p_pow, big) else {
            return fallback(arena);
        };
        if !d_r.is_empty() {
            return fallback(arena);
        }
        let (gcd, s, _t) = egcd_dense(&d_i, &p_pow, big);
        if gcd.len() != 1 {
            return fallback(arena);
        }
        let g0 = gcd[0];
        let Some(inv_g) = Coeff8::ONE.div(g0, big) else {
            return fallback(arena);
        };
        let s = dscale(&s, inv_g, big);
        let a_i = ddivrem(&dmul(&r, &s, big), &p_pow, big)
            .map(|(_, rem)| rem)
            .unwrap_or_default();
        // A_i / p^m = sum_j r_j / p^j.
        let mut cur = a_i;
        let mut power = *mult;
        while power >= 1 && !cur.is_empty() {
            let (q, rr) = ddivrem(&cur, &fp, big).unwrap_or((Vec::new(), Vec::new()));
            if !rr.is_empty() {
                let r_expr = dense_to_expr(arena, &rr, var_expr);
                let p_expr = dense_to_expr(arena, &fp, var_expr);
                let term = if power == 1 {
                    mul_inv(arena, r_expr, p_expr)
                } else {
                    mul_inv(
                        arena,
                        r_expr,
                        arena.pow(region, p_expr, arena.int(region, power as i64)),
                    )
                };
                pieces.push(term);
            }
            cur = q;
            power -= 1;
        }
    }
    arena.add(region, &pieces)
}

use zym_core::sort::ZymSort;
