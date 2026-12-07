//! Shared engine helpers used by every facade (Rust, Python, Wasm).
//!
//! Keeping these in `zym-rules` means the exact same implementation backs the
//! native `zym` API, the PyO3 bindings and the WebAssembly bundle.

use std::collections::HashMap;

use zym_core::{Arena, ExprId, RegionKind, SymbolId};
use zym_poly::{MPoly, Ordering, PolyError};

use crate::algebra::{collect_symbols, expand};

/// Exact structural simultaneous replacement on an explicit stack.
///
/// Every mapping key is replaced exactly once, bottom-up, without algebraic
/// re-solving; unlike `subs`, the keys may be arbitrary subexpressions.
pub fn xreplace(
    arena: &Arena,
    region: RegionKind,
    root: ExprId,
    pairs: &[(ExprId, ExprId)],
) -> ExprId {
    let mut map: HashMap<ExprId, ExprId> = HashMap::with_capacity(pairs.len());
    for &(from, to) in pairs {
        map.insert(from, to);
    }
    if map.is_empty() {
        return root;
    }
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(root, 0)];
    while let Some(&(id, next)) = stack.last() {
        if let Some(&replacement) = map.get(&id) {
            memo.insert(id, replacement);
            stack.pop();
            continue;
        }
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
        if arena.node(id).is_leaf() {
            memo.insert(id, id);
            continue;
        }
        let mut changed = false;
        let mut updated = Vec::with_capacity(children.len());
        for &child in children {
            let replacement = memo.get(&child).copied().unwrap_or(child);
            changed |= replacement != child;
            updated.push(replacement);
        }
        let out = if changed {
            crate::engine::rebuild_node(arena, region, id, &updated)
        } else {
            id
        };
        memo.insert(id, out);
    }
    memo.get(&root).copied().unwrap_or(root)
}

/// Descending coefficients of `expr` as a polynomial in `var`.
///
/// Coefficients may themselves be symbolic (`a*x^2 + b*x + c`). The result is
/// highest degree first, mirroring SymPy's `Poly.all_coeffs()`.
pub fn poly_coeffs(arena: &Arena, expr: ExprId, var: SymbolId) -> Result<Vec<ExprId>, PolyError> {
    let expanded = expand(arena, expr);
    if expanded == ExprId::ZERO {
        return Ok(Vec::new());
    }
    let mut symbols = collect_symbols(arena, &[expanded]);
    if !symbols.contains(&var) {
        // Degree 0 in `var`; still require a polynomial in the other symbols.
        if !symbols.is_empty() {
            let gens: Vec<ExprId> = symbols
                .iter()
                .map(|&sym| arena.intern_sym(RegionKind::Base, sym))
                .collect();
            MPoly::from_dag(arena, expanded, &gens, Ordering::Lex)?;
        }
        return Ok(vec![expanded]);
    }
    symbols.retain(|&sym| sym != var);
    symbols.sort_by_key(|sym| sym.0);
    let mut gens: Vec<ExprId> = Vec::with_capacity(symbols.len() + 1);
    gens.push(arena.intern_sym(RegionKind::Base, var));
    for sym in symbols {
        gens.push(arena.intern_sym(RegionKind::Base, sym));
    }
    let poly = MPoly::from_dag(arena, expanded, &gens, Ordering::Lex)?;
    if poly.is_empty() {
        return Ok(Vec::new());
    }
    let mut max_exp = 0usize;
    let mut vars = vec![0u64; poly.ctx.nvars];
    for i in 0..poly.len() {
        poly.ctx.unpack(poly.exps_of(i), &mut vars);
        max_exp = max_exp.max(vars[0] as usize);
    }
    if max_exp > 512 {
        return Err(PolyError::ExponentTooLarge);
    }
    let mut coeffs = vec![ExprId::ZERO; max_exp + 1];
    for i in 0..poly.len() {
        poly.ctx.unpack(poly.exps_of(i), &mut vars);
        let exp = vars[0] as usize;
        let mut factors: Vec<ExprId> = Vec::new();
        factors.push(arena.intern_int(RegionKind::Base, poly.coeff_of(i)));
        for (index, &power) in vars.iter().enumerate().skip(1) {
            if power == 0 {
                continue;
            }
            let exponent = arena.int(RegionKind::Base, power as i64);
            factors.push(arena.pow(RegionKind::Base, gens[index], exponent));
        }
        let term = arena.mul(RegionKind::Base, &factors);
        coeffs[exp] = arena.add(RegionKind::Base, &[coeffs[exp], term]);
    }
    coeffs.reverse();
    Ok(coeffs)
}

/// Exact irreducible factorization `(unit, [(factor, multiplicity), ...])`.
///
/// Non-polynomial inputs are returned unchanged with no factors.
pub fn factor_list(arena: &Arena, expr: ExprId) -> (ExprId, Vec<(ExprId, u32)>) {
    try_factor_list(arena, expr).unwrap_or((expr, Vec::new()))
}

/// Fallible [`factor_list`] for callers that report non-polynomial inputs.
pub fn try_factor_list(
    arena: &Arena,
    expr: ExprId,
) -> Result<(ExprId, Vec<(ExprId, u32)>), PolyError> {
    let expanded = expand(arena, expr);
    let symbols = collect_symbols(arena, &[expanded]);
    if symbols.is_empty() {
        return Ok((expanded, Vec::new()));
    }
    let gens: Vec<ExprId> = symbols
        .iter()
        .map(|&sym| arena.intern_sym(RegionKind::Base, sym))
        .collect();
    let poly = MPoly::from_dag(arena, expanded, &gens, Ordering::Lex)?;
    if poly.is_empty() {
        return Ok((ExprId::ZERO, Vec::new()));
    }
    let factored = zym_factor::factor_multivariate_z(&poly, arena);
    let unit = arena.intern_int(RegionKind::Base, factored.unit);
    let factors = factored
        .factors
        .iter()
        .filter(|(_, multiplicity)| *multiplicity > 0)
        .map(|(factor, multiplicity)| {
            (factor.to_dag(arena, RegionKind::Base, &gens), *multiplicity)
        })
        .collect();
    Ok((unit, factors))
}

/// All roots of `expr = 0` in `var`, aggregated with multiplicity.
///
/// The expression is factored first; every irreducible factor is solved in
/// closed form up to degree 4 and emits canonical `RootOf` nodes from degree 5
/// on. Roots that coincide across factors have their multiplicities summed.
pub fn roots_with_multiplicity(arena: &Arena, expr: ExprId, var: SymbolId) -> Vec<(ExprId, u32)> {
    let (_, factors) = factor_list(arena, expr);
    let mut out: Vec<(ExprId, u32)> = Vec::new();
    let mut saw_dependent = false;
    for (factor, multiplicity) in factors {
        if !crate::diff::depends_on(arena, factor, var) {
            continue;
        }
        saw_dependent = true;
        for root in crate::solve::solve_expr(arena, factor, var) {
            if let Some(slot) = out.iter_mut().find(|(seen, _)| *seen == root) {
                slot.1 += multiplicity;
            } else {
                out.push((root, multiplicity));
            }
        }
    }
    // `factor_list` only sees a polynomial with rational coefficients in
    // `var`; algebraic shells `(x + sqrt(2))^3 - 7`, complex quartics and
    // radical equations fall through it. Solve those directly with
    // multiplicity one instead of returning an empty root list.
    if !saw_dependent {
        for root in crate::solve::solve_expr(arena, expr, var) {
            out.push((root, 1));
        }
    }
    out
}
