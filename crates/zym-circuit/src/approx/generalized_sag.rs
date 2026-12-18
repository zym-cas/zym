//! Generalized flat-`f64` SAG pruning, zero-compile expression evaluation, and
//! zero-allocation 3-jet truncated Taylor differentiation (`[f, f', f''/2, f'''/6]`).

use std::collections::HashMap;

use zym_core::{Arena, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, SymbolId};

use super::report::{DropStage, DroppedTerm};
use crate::CircuitError;

// ----------------------------------------------------------------------
// Zero-compile iterative DAG evaluator (real & complex)
// ----------------------------------------------------------------------

/// Evaluates `root` at `bindings` without compiling a `FlatProgram`.
///
/// Supports `Zero`, `Int`, `Rat`, `Sym`, `Add`, `Mul`, `Pow` (integer & real),
/// `Fun` (`Sqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Tan`, `Tanh`, `Sinh`, `Cosh`,
/// `Abs`, `Atan`, `Asin`), and `Ext` (`Float`, `Const`, `Parallel`).
#[cfg(test)]
pub(crate) fn eval_expr_f64(
    arena: &Arena,
    root: ExprId,
    bindings: &HashMap<String, f64>,
) -> Result<f64, CircuitError> {
    let mut memo: HashMap<ExprId, f64> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = Vec::new();
    let sym_map = build_sym_bindings(arena, bindings);
    eval_expr_f64_cached(arena, root, &sym_map, &mut memo, &mut stack)
}

pub(crate) fn build_sym_bindings(
    arena: &Arena,
    bindings: &HashMap<String, f64>,
) -> HashMap<SymbolId, f64> {
    let mut sym_map = HashMap::with_capacity(bindings.len());
    for (name, &val) in bindings {
        if let Some(id) = arena.symbols.lookup(name) {
            sym_map.insert(id, val);
        }
    }
    sym_map
}

pub(crate) fn eval_expr_f64_cached(
    arena: &Arena,
    root: ExprId,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
) -> Result<f64, CircuitError> {
    if let Some(&hit) = memo.get(&root) {
        return Ok(hit);
    }
    stack.clear();
    stack.push((root, false));
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            for &c in arena.children_of(id) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let val = match arena.op(id) {
            Op::Zero => 0.0,
            Op::Int | Op::Rat => {
                let coeff = arena.coeff_of(id).ok_or(CircuitError::NonNumericValue)?;
                zym_jit::coeff_to_f64(arena, coeff)
            }
            Op::Sym => {
                let sym = SymbolId(arena.node(id).payload);
                match sym_map.get(&sym) {
                    Some(&v) => v,
                    None => {
                        let name = arena.symbols.name(sym);
                        return Err(CircuitError::Unsupported(format!(
                            "missing binding for symbol '{name}'"
                        )));
                    }
                }
            }
            Op::Add => {
                let mut acc = 0.0;
                for &c in arena.children_of(id) {
                    acc += memo.get(&c).copied().unwrap_or(0.0);
                }
                acc
            }
            Op::Mul => {
                let mut acc = 1.0;
                for &c in arena.children_of(id) {
                    acc *= memo.get(&c).copied().unwrap_or(1.0);
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    return Err(CircuitError::Unsupported("invalid Pow arity".into()));
                }
                let base = memo.get(&ch[0]).copied().unwrap_or(1.0);
                let exp = memo.get(&ch[1]).copied().unwrap_or(0.0);
                if exp.fract() == 0.0 && exp.abs() <= 1024.0 {
                    base.powi(exp as i32)
                } else {
                    base.powf(exp)
                }
            }
            Op::Fun => {
                let fk = arena
                    .fun_kind(id)
                    .ok_or_else(|| CircuitError::Unsupported("custom function in eval".into()))?;
                let ch = arena.children_of(id);
                if ch.is_empty() {
                    return Err(CircuitError::Unsupported("0-ary function".into()));
                }
                let x = memo.get(&ch[0]).copied().unwrap_or(0.0);
                match fk {
                    FunKind::Sqrt => x.sqrt(),
                    FunKind::Exp => x.exp(),
                    FunKind::Log => x.ln(),
                    FunKind::Sin => x.sin(),
                    FunKind::Cos => x.cos(),
                    FunKind::Tan => x.tan(),
                    FunKind::Tanh => x.tanh(),
                    FunKind::Sinh => x.sinh(),
                    FunKind::Cosh => x.cosh(),
                    FunKind::Abs => x.abs(),
                    FunKind::Atan => x.atan(),
                    FunKind::Asin => x.asin(),
                    _ => {
                        return Err(CircuitError::Unsupported(format!(
                            "unsupported function {fk:?} in evaluator"
                        )))
                    }
                }
            }
            Op::Ext => {
                let ext = arena
                    .ext_of(id)
                    .ok_or_else(|| CircuitError::Unsupported("missing ExtNode".into()))?;
                match ext.kind {
                    ExtKind::Float => f64::from_bits(ext.aux_u64()),
                    ExtKind::Const => ConstId::from_u16(ext.sub)
                        .map(ConstId::to_f64)
                        .ok_or_else(|| CircuitError::Unsupported("unknown ConstId".into()))?,
                    ExtKind::Parallel => {
                        let ch = arena.children_of(id);
                        if ch.is_empty() {
                            f64::INFINITY
                        } else {
                            let mut inv_sum = 0.0;
                            for &c in ch {
                                let z = memo.get(&c).copied().unwrap_or(0.0);
                                if z == 0.0 {
                                    inv_sum = f64::INFINITY;
                                    break;
                                }
                                inv_sum += 1.0 / z;
                            }
                            if inv_sum.is_infinite() {
                                0.0
                            } else {
                                1.0 / inv_sum
                            }
                        }
                    }
                    _ => {
                        return Err(CircuitError::Unsupported(format!(
                            "unsupported ExtKind {:?} in evaluator",
                            ext.kind
                        )))
                    }
                }
            }
        };
        memo.insert(id, val);
    }
    Ok(memo.get(&root).copied().unwrap_or(0.0))
}

/// Stack-allocated product monomial `(sign * prod factors[..len])` with its
/// pre-evaluated nominal `f64` value. Avoids `Arena` interning during DAG expansion.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FlatMonomial {
    pub factors: [ExprId; 8],
    pub len: u8,
    pub neg: bool,
    pub val: f64,
}

impl FlatMonomial {
    #[inline]
    pub const fn one() -> Self {
        Self {
            factors: [ExprId::ZERO; 8],
            len: 0,
            neg: false,
            val: 1.0,
        }
    }

    #[inline]
    pub const fn neg_one() -> Self {
        Self {
            factors: [ExprId::ZERO; 8],
            len: 0,
            neg: true,
            val: -1.0,
        }
    }

    #[inline]
    pub const fn single(id: ExprId, val: f64) -> Self {
        let mut factors = [ExprId::ZERO; 8];
        factors[0] = id;
        Self {
            factors,
            len: 1,
            neg: false,
            val,
        }
    }
}

#[inline]
pub(crate) fn materialize_monomial(arena: &Arena, m: &FlatMonomial) -> ExprId {
    let n = m.len as usize;
    if n == 0 {
        return if m.neg {
            arena.int(RegionKind::Base, -1)
        } else {
            ExprId::ONE
        };
    }
    if n == 1 {
        return if m.neg {
            arena.neg(RegionKind::Base, m.factors[0])
        } else {
            m.factors[0]
        };
    }
    if !m.neg {
        return arena.mul(RegionKind::Base, &m.factors[..n]);
    }
    let mut buf = [ExprId::ZERO; 9];
    buf[0] = arena.int(RegionKind::Base, -1);
    buf[1..=n].copy_from_slice(&m.factors[..n]);
    arena.mul(RegionKind::Base, &buf[..=n])
}

#[inline]
fn mul_flat_monomial(arena: &Arena, a: &FlatMonomial, b: &FlatMonomial) -> FlatMonomial {
    let neg = a.neg ^ b.neg;
    let val = a.val * b.val;
    let na = a.len as usize;
    let nb = b.len as usize;
    if na + nb <= 8 {
        let mut factors = [ExprId::ZERO; 8];
        factors[..na].copy_from_slice(&a.factors[..na]);
        factors[na..na + nb].copy_from_slice(&b.factors[..nb]);
        return FlatMonomial {
            factors,
            len: (na + nb) as u8,
            neg,
            val,
        };
    }
    // Rare overflow fallback (> 8 atomic factors): compact into a single `ExprId`.
    let ea = arena.mul(RegionKind::Base, &a.factors[..na]);
    let mut factors = [ExprId::ZERO; 8];
    factors[0] = ea;
    if 1 + nb <= 8 {
        factors[1..1 + nb].copy_from_slice(&b.factors[..nb]);
        FlatMonomial {
            factors,
            len: (1 + nb) as u8,
            neg,
            val,
        }
    } else {
        factors[1] = arena.mul(RegionKind::Base, &b.factors[..nb]);
        FlatMonomial {
            factors,
            len: 2,
            neg,
            val,
        }
    }
}

fn prune_mons(terms: &mut Vec<FlatMonomial>, rel_floor: f64) {
    if terms.len() <= 4 || rel_floor <= 0.0 {
        return;
    }
    let mut max_abs = 0.0f64;
    let mut best_idx = 0usize;
    for (i, m) in terms.iter().enumerate() {
        let av = m.val.abs();
        if av > max_abs {
            max_abs = av;
            best_idx = i;
        }
    }
    if max_abs == 0.0 {
        terms.truncate(1);
        return;
    }
    let thresh = rel_floor * max_abs;
    let best = terms[best_idx];
    terms.retain(|m| m.val.abs() >= thresh);
    if terms.is_empty() {
        terms.push(best);
    }
}

#[inline]
fn max_abs_mon(terms: &[FlatMonomial]) -> f64 {
    terms.iter().fold(0.0f64, |acc, m| acc.max(m.val.abs()))
}

fn mul_mon_lists(
    arena: &Arena,
    acc: &[FlatMonomial],
    sub: &[FlatMonomial],
    rel_floor: f64,
    max_terms: usize,
) -> Option<Vec<FlatMonomial>> {
    let thresh = if rel_floor > 0.0 {
        rel_floor * max_abs_mon(acc) * max_abs_mon(sub)
    } else {
        0.0
    };
    let mut next = Vec::with_capacity((acc.len() * sub.len()).min(max_terms + 1));
    for a in acc {
        for b in sub {
            let prod = a.val * b.val;
            if prod.abs() >= thresh || (thresh == 0.0 && prod == 0.0) {
                next.push(mul_flat_monomial(arena, a, b));
                if next.len() > max_terms * 2 {
                    prune_mons(&mut next, rel_floor);
                    if next.len() > max_terms * 2 {
                        return None;
                    }
                }
            }
        }
    }
    if next.is_empty() && !acc.is_empty() && !sub.is_empty() {
        let ba = acc
            .iter()
            .max_by(|x, y| x.val.abs().total_cmp(&y.val.abs()))?;
        let bb = sub
            .iter()
            .max_by(|x, y| x.val.abs().total_cmp(&y.val.abs()))?;
        next.push(mul_flat_monomial(arena, ba, bb));
    }
    prune_mons(&mut next, rel_floor);
    if next.len() > max_terms {
        return None;
    }
    Some(next)
}

/// Distributes products over sums up to `max_terms` in stack-only [`FlatMonomial`] form,
/// dropping sub-terms smaller than `rel_floor * max(|val|)` BEFORE touching the `Arena`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn distribute_flat_monomials(
    arena: &Arena,
    expr: ExprId,
    max_terms: usize,
    sym_map: &HashMap<SymbolId, f64>,
    val_memo: &mut HashMap<ExprId, f64>,
    val_stack: &mut Vec<(ExprId, bool)>,
    rel_floor: f64,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
) -> Option<Vec<FlatMonomial>> {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        arena: &Arena,
        id: ExprId,
        max_terms: usize,
        sym_map: &HashMap<SymbolId, f64>,
        val_memo: &mut HashMap<ExprId, f64>,
        val_stack: &mut Vec<(ExprId, bool)>,
        rel_floor: f64,
        memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    ) -> Option<Vec<FlatMonomial>> {
        if let Some(hit) = memo.get(&id) {
            return Some(hit.clone());
        }
        let mut res = match arena.op(id) {
            Op::Zero => Vec::new(),
            Op::Int => {
                let kind = if id.is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if let Some(c) = arena
                    .coeff_of(id)
                    .and_then(|cf| arena.coeff_to_i64(kind, cf))
                {
                    if c == -1 {
                        vec![FlatMonomial::neg_one()]
                    } else if c == 1 {
                        vec![FlatMonomial::one()]
                    } else {
                        vec![FlatMonomial::single(id, c as f64)]
                    }
                } else {
                    let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                    vec![FlatMonomial::single(id, v)]
                }
            }
            Op::Add => {
                let mut acc = Vec::new();
                for &c in arena.children_of(id) {
                    let sub = walk(
                        arena, c, max_terms, sym_map, val_memo, val_stack, rel_floor, memo,
                    )?;
                    if acc.len() + sub.len() > max_terms {
                        prune_mons(&mut acc, rel_floor);
                        if acc.len() + sub.len() > max_terms {
                            return None;
                        }
                    }
                    acc.extend(sub);
                }
                prune_mons(&mut acc, rel_floor);
                acc
            }
            Op::Mul => {
                let ch = arena.children_of(id);
                let mut acc = vec![FlatMonomial::one()];
                for &c in ch {
                    let mut sub = walk(
                        arena, c, max_terms, sym_map, val_memo, val_stack, rel_floor, memo,
                    )?;
                    if sub.is_empty() {
                        acc.clear();
                        break;
                    }
                    if acc.len().saturating_mul(sub.len()) > max_terms {
                        prune_mons(&mut acc, rel_floor);
                        prune_mons(&mut sub, rel_floor);
                    }
                    acc = mul_mon_lists(arena, &acc, &sub, rel_floor, max_terms)?;
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    let kind = if ch[1].is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    if arena.op(ch[0]) == Op::Add || arena.op(ch[0]) == Op::Mul {
                        if let Some(k) = arena
                            .coeff_of(ch[1])
                            .and_then(|c| arena.coeff_to_i64(kind, c))
                        {
                            if (0..=4).contains(&k) {
                                let base = walk(
                                    arena, ch[0], max_terms, sym_map, val_memo, val_stack,
                                    rel_floor, memo,
                                )?;
                                let mut acc = vec![FlatMonomial::one()];
                                for _ in 0..k {
                                    acc = mul_mon_lists(arena, &acc, &base, rel_floor, max_terms)?;
                                }
                                memo.insert(id, acc.clone());
                                return Some(acc);
                            }
                        }
                    }
                }
                let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                vec![FlatMonomial::single(id, v)]
            }
            _ => {
                let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                vec![FlatMonomial::single(id, v)]
            }
        };
        prune_mons(&mut res, rel_floor);
        if res.len() > max_terms {
            return None;
        }
        memo.insert(id, res.clone());
        Some(res)
    }

    walk(
        arena, expr, max_terms, sym_map, val_memo, val_stack, rel_floor, dist_memo,
    )
}

#[inline]
fn c_add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn c_div(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    if d == 0.0 {
        [f64::NAN, f64::NAN]
    } else {
        [
            (a[0] * b[0] + a[1] * b[1]) / d,
            (a[1] * b[0] - a[0] * b[1]) / d,
        ]
    }
}

#[inline]
fn c_powi(mut base: [f64; 2], exp: i32) -> [f64; 2] {
    if exp == 0 {
        return [1.0, 0.0];
    }
    if exp < 0 {
        let pos = c_powi(base, -exp);
        return c_div([1.0, 0.0], pos);
    }
    let mut res = [1.0, 0.0];
    let mut e = exp as u32;
    while e > 0 {
        if e & 1 == 1 {
            res = c_mul(res, base);
        }
        e >>= 1;
        if e > 0 {
            base = c_mul(base, base);
        }
    }
    res
}

fn node_idx_postorder(arena: &Arena, root: ExprId) -> (Vec<ExprId>, HashMap<ExprId, usize>) {
    let mut order = Vec::new();
    let mut idx_map: HashMap<ExprId, usize> = HashMap::new();
    let mut stack = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if idx_map.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            if !arena.node(id).is_leaf() {
                for &c in arena.children_of(id) {
                    if !idx_map.contains_key(&c) {
                        stack.push((c, false));
                    }
                }
            }
        } else {
            let idx = order.len();
            idx_map.insert(id, idx);
            order.push(id);
        }
    }
    (order, idx_map)
}

/// Evaluates `root` at complex points `pts` for `var_name`, choosing the
/// zero-compile single-pass DAG evaluator for `<= 64` points and `zym_jit::FlatProgram`
/// above 64 points.
pub(crate) fn eval_expr_complex_pts(
    arena: &Arena,
    root: ExprId,
    bindings: &HashMap<String, f64>,
    var_name: &str,
    pts: &[[f64; 2]],
) -> Result<Vec<[f64; 2]>, CircuitError> {
    if pts.is_empty() {
        return Ok(Vec::new());
    }
    if pts.len() <= 64 {
        let m = pts.len();
        let s_sym = arena.symbols.lookup(var_name);
        let sym_map = build_sym_bindings(arena, bindings);
        let (order, idx_map) = node_idx_postorder(arena, root);
        let n_nodes = order.len();
        let mut is_dyn = vec![false; n_nodes];
        let mut static_vals = vec![[0.0f64; 2]; n_nodes];
        let mut dyn_nodes: Vec<usize> = Vec::new();

        for (i, &id) in order.iter().enumerate() {
            match arena.op(id) {
                Op::Zero => {}
                Op::Int | Op::Rat => {
                    let coeff = arena.coeff_of(id).ok_or(CircuitError::NonNumericValue)?;
                    static_vals[i] = [zym_jit::coeff_to_f64(arena, coeff), 0.0];
                }
                Op::Sym => {
                    let sym = SymbolId(arena.node(id).payload);
                    if Some(sym) == s_sym {
                        is_dyn[i] = true;
                        dyn_nodes.push(i);
                    } else {
                        let v = *sym_map.get(&sym).ok_or_else(|| {
                            let name = arena.symbols.name(sym);
                            CircuitError::Unsupported(format!(
                                "missing binding for symbol '{name}'"
                            ))
                        })?;
                        static_vals[i] = [v, 0.0];
                    }
                }
                Op::Add => {
                    let ch = arena.children_of(id);
                    if ch.iter().any(|c| is_dyn[idx_map[c]]) {
                        is_dyn[i] = true;
                        dyn_nodes.push(i);
                    } else {
                        let mut acc = [0.0, 0.0];
                        for &c in ch {
                            acc = c_add(acc, static_vals[idx_map[&c]]);
                        }
                        static_vals[i] = acc;
                    }
                }
                Op::Mul => {
                    let ch = arena.children_of(id);
                    if ch.iter().any(|c| is_dyn[idx_map[c]]) {
                        is_dyn[i] = true;
                        dyn_nodes.push(i);
                    } else {
                        let mut acc = [1.0, 0.0];
                        for &c in ch {
                            acc = c_mul(acc, static_vals[idx_map[&c]]);
                        }
                        static_vals[i] = acc;
                    }
                }
                Op::Pow => {
                    let ch = arena.children_of(id);
                    if ch.len() != 2 {
                        return Err(CircuitError::Unsupported("invalid Pow arity".into()));
                    }
                    let ci0 = idx_map[&ch[0]];
                    let ci1 = idx_map[&ch[1]];
                    if is_dyn[ci0] || is_dyn[ci1] {
                        is_dyn[i] = true;
                        dyn_nodes.push(i);
                    } else {
                        let exp = static_vals[ci1];
                        if exp[1] == 0.0 && exp[0].fract() == 0.0 && exp[0].abs() <= 1024.0 {
                            static_vals[i] = c_powi(static_vals[ci0], exp[0] as i32);
                        } else {
                            return Err(CircuitError::Unsupported(
                                "non-integer exponent in complex evaluator".into(),
                            ));
                        }
                    }
                }
                Op::Ext => {
                    let ext = arena
                        .ext_of(id)
                        .ok_or_else(|| CircuitError::Unsupported("missing ExtNode".into()))?;
                    match ext.kind {
                        ExtKind::Float => static_vals[i] = [f64::from_bits(ext.aux_u64()), 0.0],
                        ExtKind::Const => {
                            static_vals[i] = [
                                ConstId::from_u16(ext.sub).map(ConstId::to_f64).ok_or_else(
                                    || CircuitError::Unsupported("unknown ConstId".into()),
                                )?,
                                0.0,
                            ];
                        }
                        ExtKind::Parallel => {
                            let ch = arena.children_of(id);
                            if ch.iter().any(|c| is_dyn[idx_map[c]]) {
                                is_dyn[i] = true;
                                dyn_nodes.push(i);
                            } else if ch.is_empty() {
                                static_vals[i] = [f64::INFINITY, 0.0];
                            } else {
                                let mut inv_sum = [0.0, 0.0];
                                for &c in ch {
                                    inv_sum =
                                        c_add(inv_sum, c_div([1.0, 0.0], static_vals[idx_map[&c]]));
                                }
                                static_vals[i] = c_div([1.0, 0.0], inv_sum);
                            }
                        }
                        _ => {
                            return Err(CircuitError::Unsupported(format!(
                                "unsupported ExtKind {:?} in complex evaluator",
                                ext.kind
                            )))
                        }
                    }
                }
                Op::Fun => {
                    return Err(CircuitError::Unsupported(
                        "function call in complex transfer evaluator".into(),
                    ))
                }
            }
        }

        let root_idx = n_nodes - 1;
        if !is_dyn[root_idx] {
            return Ok(vec![static_vals[root_idx]; m]);
        }

        let mut dyn_pos = vec![usize::MAX; n_nodes];
        for (dp, &ni) in dyn_nodes.iter().enumerate() {
            dyn_pos[ni] = dp;
        }
        let mut dyn_grid = vec![[0.0f64; 2]; dyn_nodes.len() * m];
        let get_val =
            |ci: usize, k: usize, sv: &[[f64; 2]], dp: &[usize], dg: &[[f64; 2]]| -> [f64; 2] {
                if is_dyn[ci] {
                    dg[dp[ci] * m + k]
                } else {
                    sv[ci]
                }
            };

        for (dp, &ni) in dyn_nodes.iter().enumerate() {
            let id = order[ni];
            match arena.op(id) {
                Op::Sym => {
                    dyn_grid[dp * m..(dp + 1) * m].copy_from_slice(pts);
                }
                Op::Add => {
                    let ch = arena.children_of(id);
                    for k in 0..m {
                        let mut acc = [0.0, 0.0];
                        for &c in ch {
                            acc = c_add(
                                acc,
                                get_val(idx_map[&c], k, &static_vals, &dyn_pos, &dyn_grid),
                            );
                        }
                        dyn_grid[dp * m + k] = acc;
                    }
                }
                Op::Mul => {
                    let ch = arena.children_of(id);
                    for k in 0..m {
                        let mut acc = [1.0, 0.0];
                        for &c in ch {
                            acc = c_mul(
                                acc,
                                get_val(idx_map[&c], k, &static_vals, &dyn_pos, &dyn_grid),
                            );
                        }
                        dyn_grid[dp * m + k] = acc;
                    }
                }
                Op::Pow => {
                    let ch = arena.children_of(id);
                    let ci0 = idx_map[&ch[0]];
                    let ci1 = idx_map[&ch[1]];
                    if is_dyn[ci1] {
                        return Err(CircuitError::Unsupported(
                            "s-dependent exponent in complex evaluator".into(),
                        ));
                    }
                    let exp = static_vals[ci1];
                    if exp[1] != 0.0 || exp[0].fract() != 0.0 || exp[0].abs() > 1024.0 {
                        return Err(CircuitError::Unsupported(
                            "non-integer exponent in complex evaluator".into(),
                        ));
                    }
                    let ei = exp[0] as i32;
                    for k in 0..m {
                        let b = get_val(ci0, k, &static_vals, &dyn_pos, &dyn_grid);
                        dyn_grid[dp * m + k] = c_powi(b, ei);
                    }
                }
                Op::Ext => {
                    let ch = arena.children_of(id);
                    for k in 0..m {
                        if ch.is_empty() {
                            dyn_grid[dp * m + k] = [f64::INFINITY, 0.0];
                        } else {
                            let mut inv_sum = [0.0, 0.0];
                            for &c in ch {
                                let z = get_val(idx_map[&c], k, &static_vals, &dyn_pos, &dyn_grid);
                                inv_sum = c_add(inv_sum, c_div([1.0, 0.0], z));
                            }
                            dyn_grid[dp * m + k] = c_div([1.0, 0.0], inv_sum);
                        }
                    }
                }
                _ => {}
            }
        }

        let rdp = dyn_pos[root_idx];
        return Ok(dyn_grid[rdp * m..(rdp + 1) * m].to_vec());
    }
    let expanded = if arena.meta(root).feat_mask & zym_core::FeatFlags::HAS_PARALLEL != 0 {
        zym_rules::expand_parallel(arena, root)
    } else {
        root
    };
    let s_sym = arena.symbol(var_name);
    let syms = zym_rules::collect_symbols(arena, &[expanded]);
    let mut params = Vec::new();
    let mut param_vals = Vec::new();
    for sym in syms {
        if sym == s_sym {
            continue;
        }
        let name = arena.symbols.name(sym);
        let val = *bindings.get(name).ok_or_else(|| {
            CircuitError::Unsupported(format!("missing binding for symbol '{name}'"))
        })?;
        params.push(sym);
        param_vals.push(val);
    }
    let prog = zym_jit::compile_multi(arena, &[expanded], &[s_sym], &params)?;
    let mut out = vec![[0.0, 0.0]; pts.len()];
    prog.eval_multi_complex_aos_into(&[pts], &param_vals, &mut [&mut out])?;
    Ok(out)
}

/// Evaluates `root` over an angular-frequency grid `omegas`, choosing the
/// zero-compile single-pass DAG evaluator for `<= 64` points and `zym_jit::FlatProgram`
/// above 64 points.
pub(crate) fn eval_expr_complex_grid(
    arena: &Arena,
    root: ExprId,
    bindings: &HashMap<String, f64>,
    s_name: &str,
    omegas: &[f64],
) -> Result<Vec<[f64; 2]>, CircuitError> {
    if omegas.is_empty() {
        return Ok(Vec::new());
    }
    let pts: Vec<[f64; 2]> = omegas.iter().map(|&w| [0.0, w]).collect();
    eval_expr_complex_pts(arena, root, bindings, s_name, &pts)
}

// ----------------------------------------------------------------------
// Zero-allocation 3-Jet Truncated Taylor evaluator ([f, f', f''/2, f'''/6])
// ----------------------------------------------------------------------

/// Forward-mode 3rd-order truncated Taylor polynomial `[c0, c1, c2, c3]`
/// representing `c0 + c1*dt + c2*dt^2 + c3*dt^3` (`[f, f', f''/2, f'''/6]`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Taylor3(pub [f64; 4]);

impl Taylor3 {
    #[inline]
    pub const fn constant(c: f64) -> Self {
        Self([c, 0.0, 0.0, 0.0])
    }

    #[inline]
    pub const fn var(x0: f64) -> Self {
        Self([x0, 1.0, 0.0, 0.0])
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        let (a, b) = (self.0, rhs.0);
        Self([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        let (a, b) = (self.0, rhs.0);
        Self([
            a[0] * b[0],
            a[0] * b[1] + a[1] * b[0],
            a[0] * b[2] + a[1] * b[1] + a[2] * b[0],
            a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0],
        ])
    }

    #[inline]
    fn compose(self, g0: f64, g1: f64, g2: f64, g3: f64) -> Self {
        let u = self.0;
        Self([
            g0,
            g1 * u[1],
            g1 * u[2] + g2 * u[1] * u[1],
            g1 * u[3] + 2.0 * g2 * u[1] * u[2] + g3 * u[1] * u[1] * u[1],
        ])
    }

    #[inline]
    pub fn powi(self, n: i32) -> Self {
        if n == 0 {
            return Self::constant(1.0);
        }
        if n == 1 {
            return self;
        }
        let u0 = self.0[0];
        let g0 = u0.powi(n);
        let nf = n as f64;
        let g1 = nf * u0.powi(n - 1);
        let g2 = 0.5 * nf * (nf - 1.0) * if n >= 2 || n < 0 { u0.powi(n - 2) } else { 0.0 };
        let g3 = (nf * (nf - 1.0) * (nf - 2.0) / 6.0)
            * if n >= 3 || n < 0 { u0.powi(n - 3) } else { 0.0 };
        self.compose(g0, g1, g2, g3)
    }

    #[inline]
    pub fn sqrt(self) -> Self {
        let u0 = self.0[0];
        let r = u0.sqrt();
        let inv_r = 1.0 / r;
        let inv_r3 = inv_r / u0;
        let inv_r5 = inv_r3 / u0;
        self.compose(r, 0.5 * inv_r, -0.125 * inv_r3, 0.0625 * inv_r5)
    }

    #[inline]
    pub fn exp(self) -> Self {
        let e = self.0[0].exp();
        self.compose(e, e, 0.5 * e, e / 6.0)
    }

    #[inline]
    pub fn log(self) -> Self {
        let u0 = self.0[0];
        let inv = 1.0 / u0;
        let inv2 = inv * inv;
        self.compose(u0.ln(), inv, -0.5 * inv2, (inv2 * inv) / 3.0)
    }

    #[inline]
    pub fn tanh(self) -> Self {
        let t = self.0[0].tanh();
        let s = 1.0 - t * t;
        self.compose(t, s, -t * s, s * (3.0 * t * t - 1.0) / 3.0)
    }

    #[inline]
    pub fn sin(self) -> Self {
        let (s, c) = self.0[0].sin_cos();
        self.compose(s, c, -0.5 * s, -c / 6.0)
    }

    #[inline]
    pub fn cos(self) -> Self {
        let (s, c) = self.0[0].sin_cos();
        self.compose(c, -s, -0.5 * c, s / 6.0)
    }

    #[inline]
    pub fn sinh(self) -> Self {
        let (s, c) = (self.0[0].sinh(), self.0[0].cosh());
        self.compose(s, c, 0.5 * s, c / 6.0)
    }

    #[inline]
    pub fn cosh(self) -> Self {
        let (s, c) = (self.0[0].sinh(), self.0[0].cosh());
        self.compose(c, s, 0.5 * c, s / 6.0)
    }
}

/// Evaluates `expr` at `sym_slice` (`[(SymbolId, Taylor3)]`) using stack-friendly
/// zero-Arena-allocation 3-jet Taylor arithmetic (`< 1 us` for typical device models).
pub(crate) fn eval_device_taylor3_slice(
    arena: &Arena,
    root: ExprId,
    sym_values: &[(SymbolId, Taylor3)],
) -> Result<Taylor3, CircuitError> {
    #[inline]
    fn get_memo(memo: &[(ExprId, Taylor3)], id: ExprId) -> Option<Taylor3> {
        memo.iter().rev().find(|&&(k, _)| k == id).map(|&(_, v)| v)
    }
    #[inline]
    fn has_memo(memo: &[(ExprId, Taylor3)], id: ExprId) -> bool {
        memo.iter().rev().any(|&(k, _)| k == id)
    }
    let mut memo: Vec<(ExprId, Taylor3)> = Vec::with_capacity(48);
    let mut stack: Vec<(ExprId, bool)> = Vec::with_capacity(32);
    stack.push((root, false));
    while let Some((id, ready)) = stack.pop() {
        if has_memo(&memo, id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            for &c in arena.children_of(id) {
                if !has_memo(&memo, c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let val = match arena.op(id) {
            Op::Zero => Taylor3::constant(0.0),
            Op::Int | Op::Rat => {
                let coeff = arena.coeff_of(id).ok_or(CircuitError::NonNumericValue)?;
                Taylor3::constant(zym_jit::coeff_to_f64(arena, coeff))
            }
            Op::Sym => {
                let sym = SymbolId(arena.node(id).payload);
                sym_values
                    .iter()
                    .find(|&&(s, _)| s == sym)
                    .map(|&(_, v)| v)
                    .ok_or_else(|| {
                        CircuitError::Unsupported(format!(
                            "missing symbol '{}' in Taylor3 evaluator",
                            arena.symbols.name(sym)
                        ))
                    })?
            }
            Op::Add => {
                let mut acc = Taylor3::constant(0.0);
                for &c in arena.children_of(id) {
                    acc = acc.add(get_memo(&memo, c).unwrap_or(Taylor3::constant(0.0)));
                }
                acc
            }
            Op::Mul => {
                let mut acc = Taylor3::constant(1.0);
                for &c in arena.children_of(id) {
                    acc = acc.mul(get_memo(&memo, c).unwrap_or(Taylor3::constant(1.0)));
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    return Err(CircuitError::Unsupported("invalid Pow arity".into()));
                }
                let base = get_memo(&memo, ch[0]).unwrap_or(Taylor3::constant(1.0));
                let exp = get_memo(&memo, ch[1]).unwrap_or(Taylor3::constant(0.0));
                if exp.0[1] == 0.0 && exp.0[2] == 0.0 && exp.0[3] == 0.0 {
                    let e = exp.0[0];
                    if e.fract() == 0.0 && e.abs() <= 1024.0 {
                        base.powi(e as i32)
                    } else {
                        let u0 = base.0[0];
                        let g0 = u0.powf(e);
                        let g1 = e * u0.powf(e - 1.0);
                        let g2 = 0.5 * e * (e - 1.0) * u0.powf(e - 2.0);
                        let g3 = (e * (e - 1.0) * (e - 2.0) / 6.0) * u0.powf(e - 3.0);
                        base.compose(g0, g1, g2, g3)
                    }
                } else {
                    base.log().mul(exp).exp()
                }
            }
            Op::Fun => {
                let fk = arena
                    .fun_kind(id)
                    .ok_or_else(|| CircuitError::Unsupported("custom fun in Taylor3".into()))?;
                let ch = arena.children_of(id);
                if ch.is_empty() {
                    return Err(CircuitError::Unsupported(
                        "0-ary function in Taylor3".into(),
                    ));
                }
                let u = get_memo(&memo, ch[0]).unwrap_or(Taylor3::constant(0.0));
                match fk {
                    FunKind::Sqrt => u.sqrt(),
                    FunKind::Exp => u.exp(),
                    FunKind::Log => u.log(),
                    FunKind::Tanh => u.tanh(),
                    FunKind::Sin => u.sin(),
                    FunKind::Cos => u.cos(),
                    FunKind::Sinh => u.sinh(),
                    FunKind::Cosh => u.cosh(),
                    FunKind::Abs => {
                        if u.0[0] >= 0.0 {
                            u
                        } else {
                            Taylor3([-u.0[0], -u.0[1], -u.0[2], -u.0[3]])
                        }
                    }
                    _ => {
                        return Err(CircuitError::Unsupported(format!(
                            "unsupported function {fk:?} in Taylor3"
                        )))
                    }
                }
            }
            Op::Ext => {
                let ext = arena
                    .ext_of(id)
                    .ok_or_else(|| CircuitError::Unsupported("missing ExtNode".into()))?;
                match ext.kind {
                    ExtKind::Float => Taylor3::constant(f64::from_bits(ext.aux_u64())),
                    ExtKind::Const => Taylor3::constant(
                        ConstId::from_u16(ext.sub)
                            .map(ConstId::to_f64)
                            .ok_or_else(|| CircuitError::Unsupported("unknown ConstId".into()))?,
                    ),
                    _ => {
                        return Err(CircuitError::Unsupported(format!(
                            "unsupported ExtKind {:?} in Taylor3",
                            ext.kind
                        )))
                    }
                }
            }
        };
        memo.push((id, val));
    }
    Ok(get_memo(&memo, root).unwrap_or(Taylor3::constant(0.0)))
}

/// Evaluates `expr` at `sym_values` using zero-Arena-allocation 3-jet Taylor arithmetic.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn eval_device_taylor3(
    arena: &Arena,
    root: ExprId,
    sym_values: &HashMap<SymbolId, Taylor3>,
) -> Result<Taylor3, CircuitError> {
    let pairs: Vec<(SymbolId, Taylor3)> = sym_values.iter().map(|(&k, &v)| (k, v)).collect();
    eval_device_taylor3_slice(arena, root, &pairs)
}

// ----------------------------------------------------------------------
// Generalized flat-f64 SAG pruning engine (real sums & rational ratios)
// ----------------------------------------------------------------------

/// Flat-`f64` error checker for generalized additive sums `sum_t term_t(x_g)`
/// evaluated across a grid `g in 0..n_grid`.
pub(crate) struct RealExprErrorChecker<'a> {
    pub ref_vals: &'a [f64],
    pub max_rel_error: f64,
    pub max_err_db: Option<f64>,
    pub power_db: bool,
}

impl<'a> RealExprErrorChecker<'a> {
    #[inline]
    pub fn ok(&self, candidate: &[f64]) -> bool {
        let scale_db = if self.power_db { 10.0 } else { 20.0 };
        for (&cand, &ref_v) in candidate.iter().zip(self.ref_vals.iter()) {
            if !cand.is_finite() {
                return false;
            }
            let denom = ref_v.abs().max(1e-300);
            let rel = (cand - ref_v).abs() / denom;
            if rel > self.max_rel_error {
                return false;
            }
            if let Some(max_db) = self.max_err_db {
                let db = scale_db * (cand.abs().max(1e-300) / denom).log10().abs();
                if !db.is_finite() || db > max_db {
                    return false;
                }
            }
        }
        true
    }
}

/// Flattens top-level additive monomials of `expr` inside `work_arena` and
/// prunes low-impact terms against `oracle_grid` using zero-Arena flat-`f64`
/// binary-prefix + greedy trials.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_real_terms<F>(
    work_arena: &Arena,
    terms: &[ExprId],
    term_descs: &[String],
    max_rel_error: f64,
    max_err_db: Option<f64>,
    power_db: bool,
    n_grid: usize,
    mut eval_term_at_grid: F,
) -> Result<(ExprId, Vec<DroppedTerm>), CircuitError>
where
    F: FnMut(usize, usize) -> Result<f64, CircuitError>,
{
    if terms.is_empty() {
        return Ok((ExprId::ZERO, Vec::new()));
    }
    if terms.len() == 1 {
        return Ok((terms[0], Vec::new()));
    }
    let m = terms.len();
    let ng = n_grid.max(1);
    let mut term_grid = vec![0.0f64; m * ng];
    let mut ref_vals = vec![0.0f64; ng];
    for t in 0..m {
        for g in 0..ng {
            let v = eval_term_at_grid(t, g)?;
            term_grid[t * ng + g] = v;
            ref_vals[g] += v;
        }
    }
    let mut scores = vec![0.0f64; m];
    for t in 0..m {
        let mut s = 0.0f64;
        for g in 0..ng {
            let rv = ref_vals[g].abs().max(1e-300);
            s = s.max(term_grid[t * ng + g].abs() / rv);
        }
        scores[t] = s;
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let checker = RealExprErrorChecker {
        ref_vals: &ref_vals,
        max_rel_error,
        max_err_db,
        power_db,
    };

    let mut current = ref_vals.clone();
    let mut cand = vec![0.0f64; ng];
    let mut dropped = vec![false; m];

    // Binary search longest droppable prefix (never dropping the last surviving term).
    let max_drop = m.saturating_sub(1);
    let mut lo = 0usize;
    let mut hi = max_drop;
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        cand.copy_from_slice(&current);
        for &idx in &order[..mid] {
            for g in 0..ng {
                cand[g] -= term_grid[idx * ng + g];
            }
        }
        if checker.ok(&cand) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut kept_count = m;
    if lo > 0 {
        for &idx in &order[..lo] {
            for g in 0..ng {
                current[g] -= term_grid[idx * ng + g];
            }
            dropped[idx] = true;
            kept_count -= 1;
        }
    }
    // Single greedy sweep over remaining low-score terms (< 0.5).
    for &idx in &order[lo..] {
        if kept_count <= 1 || scores[idx] >= 0.5 {
            continue;
        }
        cand.copy_from_slice(&current);
        for g in 0..ng {
            cand[g] -= term_grid[idx * ng + g];
        }
        if checker.ok(&cand) {
            current.copy_from_slice(&cand);
            dropped[idx] = true;
            kept_count -= 1;
        }
    }

    let mut kept_exprs = Vec::with_capacity(kept_count);
    let mut dropped_terms = Vec::new();
    for t in 0..m {
        if dropped[t] {
            dropped_terms.push(DroppedTerm {
                description: term_descs
                    .get(t)
                    .cloned()
                    .unwrap_or_else(|| format!("term_{t}")),
                stage: DropStage::SagTerm,
                estimated_impact: scores[t],
            });
        } else {
            kept_exprs.push(terms[t]);
        }
    }
    let expr = if kept_exprs.is_empty() {
        ExprId::ZERO
    } else if kept_exprs.len() == 1 {
        kept_exprs[0]
    } else {
        work_arena.add(RegionKind::Base, &kept_exprs)
    };
    Ok((expr, dropped_terms))
}

/// Splits `expr` into additive terms at the top level (expanding `Add` only).
pub(crate) fn top_add_terms(arena: &Arena, expr: ExprId) -> Vec<ExprId> {
    if expr == ExprId::ZERO {
        return Vec::new();
    }
    if arena.op(expr) == Op::Add {
        arena
            .children_of(expr)
            .iter()
            .copied()
            .filter(|&c| c != ExprId::ZERO)
            .collect()
    } else {
        vec![expr]
    }
}

/// Prunes additive monomials inside a real scalar ratio `num / den` against a
/// target `oracle_value` using flat-`f64` binary-prefix + greedy search.
pub(crate) fn sag_prune_real_ratio(
    work_arena: &Arena,
    expr: ExprId,
    bindings: &HashMap<String, f64>,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
) -> Result<(ExprId, Vec<DroppedTerm>), CircuitError> {
    let expanded = zym_rules::expand(work_arena, expr);
    let (num, den) = zym_rules::as_numer_denom_flat(work_arena, expanded);
    if den == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    let num_terms = top_add_terms(work_arena, num);
    let den_terms = top_add_terms(work_arena, den);
    if num_terms.is_empty() {
        return Ok((ExprId::ZERO, Vec::new()));
    }
    if num_terms.len() + den_terms.len() > max_terms
        || (num_terms.len() <= 1 && den_terms.len() <= 1)
    {
        return Ok((expr, Vec::new()));
    }

    let n_num = num_terms.len();
    let n_den = den_terms.len();
    let total = n_num + n_den;
    let mut vals = Vec::with_capacity(total);
    let mut sum_num = 0.0f64;
    let mut sum_den = 0.0f64;
    let sym_map = build_sym_bindings(work_arena, bindings);
    let mut memo: HashMap<ExprId, f64> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = Vec::new();
    for &t in &num_terms {
        let v = eval_expr_f64_cached(work_arena, t, &sym_map, &mut memo, &mut stack)?;
        vals.push(v);
        sum_num += v;
    }
    for &t in &den_terms {
        let v = eval_expr_f64_cached(work_arena, t, &sym_map, &mut memo, &mut stack)?;
        vals.push(v);
        sum_den += v;
    }
    if sum_den == 0.0 || !sum_den.is_finite() {
        return Ok((expr, Vec::new()));
    }

    let mut scores = Vec::with_capacity(total);
    for (i, &v) in vals.iter().enumerate() {
        let base = if i < n_num {
            sum_num.abs()
        } else {
            sum_den.abs()
        };
        scores.push(v.abs() / base.max(1e-300));
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let ok_ratio = |sn: f64, sd: f64| -> bool {
        if sd == 0.0 || !sn.is_finite() || !sd.is_finite() {
            return false;
        }
        let ratio = sn / sd;
        if !ratio.is_finite() {
            return false;
        }
        let denom = oracle_value.abs().max(1e-300);
        let rel = (ratio - oracle_value).abs() / denom;
        if rel > max_rel_error {
            return false;
        }
        if let Some(db_lim) = max_err_db {
            let db = 20.0 * (ratio.abs().max(1e-300) / denom).log10().abs();
            if !db.is_finite() || db > db_lim {
                return false;
            }
        }
        true
    };

    if !ok_ratio(sum_num, sum_den) {
        return Ok((expr, Vec::new()));
    }

    let mut dropped = vec![false; total];
    let mut cur_n = sum_num;
    let mut cur_d = sum_den;
    let mut num_left = n_num;
    let mut den_left = n_den;

    // Greedy sweep in ascending impact order (fast since total <= 512 and scalar check is 10 ns).
    for &idx in &order {
        if scores[idx] >= 0.5 {
            continue;
        }
        let (nn, nd) = if idx < n_num {
            if num_left <= 1 {
                continue;
            }
            (cur_n - vals[idx], cur_d)
        } else {
            if den_left <= 1 {
                continue;
            }
            (cur_n, cur_d - vals[idx])
        };
        if ok_ratio(nn, nd) {
            cur_n = nn;
            cur_d = nd;
            dropped[idx] = true;
            if idx < n_num {
                num_left -= 1;
            } else {
                den_left -= 1;
            }
        }
    }

    let mut kept_num = Vec::with_capacity(num_left);
    let mut kept_den = Vec::with_capacity(den_left);
    let mut dropped_terms = Vec::new();
    for i in 0..total {
        if dropped[i] {
            let tid = if i < n_num {
                num_terms[i]
            } else {
                den_terms[i - n_num]
            };
            let desc = zym_syntax::format_infix(work_arena, tid);
            dropped_terms.push(DroppedTerm {
                description: desc,
                stage: DropStage::SagTerm,
                estimated_impact: scores[i],
            });
        } else if i < n_num {
            kept_num.push(num_terms[i]);
        } else {
            kept_den.push(den_terms[i - n_num]);
        }
    }
    let out_n = if kept_num.len() == 1 {
        kept_num[0]
    } else {
        work_arena.add(RegionKind::Base, &kept_num)
    };
    let out_d = if kept_den.len() == 1 {
        kept_den[0]
    } else {
        work_arena.add(RegionKind::Base, &kept_den)
    };
    let res = if out_d == ExprId::ONE {
        out_n
    } else {
        let inv = work_arena.pow(
            RegionKind::Base,
            out_d,
            work_arena.int(RegionKind::Base, -1),
        );
        work_arena.mul(RegionKind::Base, &[out_n, inv])
    };
    Ok((res, dropped_terms))
}

/// Fast shared-cache pruning when denominator [`FlatMonomial`]s, evaluation memo,
/// and distribution memo are already hoisted across a loop of candidate numerators.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_ratio_with_cached_den(
    work_arena: &Arena,
    num: ExprId,
    den: ExprId,
    den_mons: &[FlatMonomial],
    sym_map: &HashMap<SymbolId, f64>,
    eval_memo: &mut HashMap<ExprId, f64>,
    eval_stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    max_recorded_drops: usize,
) -> Result<(ExprId, f64, Vec<DroppedTerm>), CircuitError> {
    if den == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    let rel_floor = (max_rel_error * 0.05).clamp(5e-4, 2e-3);
    let Some(num_mons) = distribute_flat_monomials(
        work_arena, num, max_terms, sym_map, eval_memo, eval_stack, rel_floor, dist_memo,
    ) else {
        let num_terms = top_add_terms(work_arena, num);
        let den_terms: Vec<ExprId> = den_mons
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect();
        let (expr, drops) = sag_prune_ratio_from_flat_terms(
            work_arena,
            &num_terms,
            &den_terms,
            num,
            den,
            sym_map,
            eval_memo,
            eval_stack,
            oracle_value,
            max_rel_error,
            max_err_db,
            max_terms,
            max_recorded_drops,
        )?;
        let val = eval_expr_f64_cached(work_arena, expr, sym_map, eval_memo, eval_stack)
            .unwrap_or(oracle_value);
        return Ok((expr, val, drops));
    };
    sag_prune_ratio_from_monomials_val(
        work_arena,
        &num_mons,
        den_mons,
        num,
        den,
        oracle_value,
        max_rel_error,
        max_err_db,
        max_terms,
        max_recorded_drops,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_ratio_parts_with_sym_map(
    work_arena: &Arena,
    num: ExprId,
    den: ExprId,
    pre_den_terms: Option<&[ExprId]>,
    sym_map: &HashMap<SymbolId, f64>,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    max_recorded_drops: usize,
) -> Result<(ExprId, Vec<DroppedTerm>), CircuitError> {
    if den == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    let mut memo: HashMap<ExprId, f64> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = Vec::new();
    let mut dist_memo = HashMap::new();
    let num_mons = distribute_flat_monomials(
        work_arena,
        num,
        max_terms,
        sym_map,
        &mut memo,
        &mut stack,
        1e-4,
        &mut dist_memo,
    );
    let den_mons = if pre_den_terms.is_some() {
        None
    } else {
        distribute_flat_monomials(
            work_arena,
            den,
            max_terms,
            sym_map,
            &mut memo,
            &mut stack,
            1e-4,
            &mut dist_memo,
        )
    };
    if let (Some(nm), Some(pre)) = (&num_mons, pre_den_terms) {
        let mut dm = Vec::with_capacity(pre.len());
        for &t in pre {
            let v = eval_expr_f64_cached(work_arena, t, sym_map, &mut memo, &mut stack)?;
            dm.push(FlatMonomial::single(t, v));
        }
        return sag_prune_ratio_from_monomials(
            work_arena,
            nm,
            &dm,
            num,
            den,
            oracle_value,
            max_rel_error,
            max_err_db,
            max_terms,
            max_recorded_drops,
        );
    }
    if let (Some(nm), Some(dm)) = (&num_mons, &den_mons) {
        return sag_prune_ratio_from_monomials(
            work_arena,
            nm,
            dm,
            num,
            den,
            oracle_value,
            max_rel_error,
            max_err_db,
            max_terms,
            max_recorded_drops,
        );
    }
    let owned_num: Vec<ExprId> = match num_mons {
        Some(nm) => nm
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect(),
        None => top_add_terms(work_arena, num),
    };
    let owned_den: Vec<ExprId>;
    let den_terms: &[ExprId] = if let Some(pre) = pre_den_terms {
        pre
    } else if let Some(dm) = den_mons {
        owned_den = dm
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect();
        &owned_den
    } else {
        owned_den = top_add_terms(work_arena, den);
        &owned_den
    };
    sag_prune_ratio_from_flat_terms(
        work_arena,
        &owned_num,
        den_terms,
        num,
        den,
        sym_map,
        &mut memo,
        &mut stack,
        oracle_value,
        max_rel_error,
        max_err_db,
        max_terms,
        max_recorded_drops,
    )
}

#[allow(clippy::too_many_arguments)]
fn sag_prune_ratio_from_monomials(
    work_arena: &Arena,
    num_mons: &[FlatMonomial],
    den_mons: &[FlatMonomial],
    fallback_num: ExprId,
    fallback_den: ExprId,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    max_recorded_drops: usize,
) -> Result<(ExprId, Vec<DroppedTerm>), CircuitError> {
    let (expr, _val, drops) = sag_prune_ratio_from_monomials_val(
        work_arena,
        num_mons,
        den_mons,
        fallback_num,
        fallback_den,
        oracle_value,
        max_rel_error,
        max_err_db,
        max_terms,
        max_recorded_drops,
    )?;
    Ok((expr, drops))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_ratio_from_monomials_val(
    work_arena: &Arena,
    num_mons: &[FlatMonomial],
    den_mons: &[FlatMonomial],
    fallback_num: ExprId,
    fallback_den: ExprId,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    max_recorded_drops: usize,
) -> Result<(ExprId, f64, Vec<DroppedTerm>), CircuitError> {
    if num_mons.is_empty() {
        return Ok((ExprId::ZERO, 0.0, Vec::new()));
    }
    let build_ratio = |n: ExprId, d: ExprId| -> ExprId {
        if d == ExprId::ONE {
            n
        } else {
            let inv = work_arena.pow(RegionKind::Base, d, work_arena.int(RegionKind::Base, -1));
            work_arena.mul(RegionKind::Base, &[n, inv])
        }
    };
    let mut sum_num = 0.0f64;
    let mut sum_den = 0.0f64;
    for m in num_mons {
        sum_num += m.val;
    }
    for m in den_mons {
        sum_den += m.val;
    }
    let full_ratio = if sum_den != 0.0 && sum_den.is_finite() {
        sum_num / sum_den
    } else {
        oracle_value
    };
    if num_mons.len() + den_mons.len() > max_terms {
        return Ok((
            build_ratio(fallback_num, fallback_den),
            full_ratio,
            Vec::new(),
        ));
    }
    if num_mons.len() <= 1 && den_mons.len() <= 1 {
        let nt = [materialize_monomial(work_arena, &num_mons[0])];
        let dt_owned: Vec<ExprId> = den_mons
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect();
        let (cn, cd) = cancel_common_monomial_factors(work_arena, &nt, &dt_owned);
        let val = if den_mons.is_empty() {
            sum_num
        } else {
            full_ratio
        };
        return Ok((build_ratio(cn, cd), val, Vec::new()));
    }
    let n_num = num_mons.len();
    let n_den = den_mons.len();
    let total = n_num + n_den;
    if sum_den == 0.0 || !sum_den.is_finite() {
        return Ok((
            build_ratio(fallback_num, fallback_den),
            oracle_value,
            Vec::new(),
        ));
    }
    let mut scores = Vec::with_capacity(total);
    for (i, m) in num_mons.iter().chain(den_mons.iter()).enumerate() {
        let base = if i < n_num {
            sum_num.abs()
        } else {
            sum_den.abs()
        };
        scores.push(m.val.abs() / base.max(1e-300));
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let rel_ratio = |sn: f64, sd: f64| -> f64 {
        if sd == 0.0 || !sn.is_finite() || !sd.is_finite() {
            return f64::INFINITY;
        }
        let ratio = sn / sd;
        if !ratio.is_finite() {
            return f64::INFINITY;
        }
        (ratio - oracle_value).abs() / oracle_value.abs().max(1e-300)
    };
    let ok_ratio = |sn: f64, sd: f64| -> bool {
        let rel = rel_ratio(sn, sd);
        if !rel.is_finite() || rel > max_rel_error {
            return false;
        }
        if let Some(db_lim) = max_err_db {
            let ratio = sn / sd;
            let denom = oracle_value.abs().max(1e-300);
            let db = 20.0 * (ratio.abs().max(1e-300) / denom).log10().abs();
            if !db.is_finite() || db > db_lim {
                return false;
            }
        }
        true
    };
    let val_of = |i: usize| -> f64 {
        if i < n_num {
            num_mons[i].val
        } else {
            den_mons[i - n_num].val
        }
    };
    let init_rel = rel_ratio(sum_num, sum_den);
    if !init_rel.is_finite() || init_rel > max_rel_error.max(0.25) {
        let nt: Vec<ExprId> = num_mons
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect();
        let dt: Vec<ExprId> = den_mons
            .iter()
            .map(|m| materialize_monomial(work_arena, m))
            .collect();
        let (cn, cd) = cancel_common_monomial_factors(work_arena, &nt, &dt);
        return Ok((build_ratio(cn, cd), full_ratio, Vec::new()));
    }
    let mut dropped = vec![false; total];
    let mut cur_n = sum_num;
    let mut cur_d = sum_den;
    let mut num_left = n_num;
    let mut den_left = n_den;
    for &idx in &order {
        if scores[idx] >= 0.5 {
            continue;
        }
        let v = val_of(idx);
        let (nn, nd) = if idx < n_num {
            if num_left <= 1 {
                continue;
            }
            (cur_n - v, cur_d)
        } else {
            if den_left <= 1 {
                continue;
            }
            (cur_n, cur_d - v)
        };
        let cur_rel = rel_ratio(cur_n, cur_d);
        let new_rel = rel_ratio(nn, nd);
        if ok_ratio(nn, nd) || (cur_rel > max_rel_error && new_rel < cur_rel) {
            cur_n = nn;
            cur_d = nd;
            dropped[idx] = true;
            if idx < n_num {
                num_left -= 1;
            } else {
                den_left -= 1;
            }
        }
    }
    let (out_n, out_d) = if n_num > 0 || n_den > 0 {
        let mut kept_num_mons = Vec::with_capacity(num_left);
        let mut kept_den_mons = Vec::with_capacity(den_left);
        let mut dropped_indices = Vec::new();
        for i in 0..total {
            if dropped[i] {
                if max_recorded_drops > 0 {
                    dropped_indices.push(i);
                }
            } else if i < n_num {
                kept_num_mons.push((num_mons[i], 0u16));
            } else {
                kept_den_mons.push((den_mons[i - n_num], 0u16));
            }
        }
        let mut dropped_terms = Vec::new();
        if max_recorded_drops > 0 && !dropped_indices.is_empty() {
            dropped_indices.sort_by(|&a, &b| {
                scores[b]
                    .partial_cmp(&scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let total_drops = dropped_indices.len();
            let show = total_drops.min(max_recorded_drops);
            for &i in &dropped_indices[..show] {
                let tid = if i < n_num {
                    materialize_monomial(work_arena, &num_mons[i])
                } else {
                    materialize_monomial(work_arena, &den_mons[i - n_num])
                };
                dropped_terms.push(DroppedTerm {
                    description: zym_syntax::format_infix(work_arena, tid),
                    stage: DropStage::SagTerm,
                    estimated_impact: scores[i],
                });
            }
            if total_drops > show {
                dropped_terms.push(DroppedTerm {
                    description: format!("... and {} smaller SAG terms", total_drops - show),
                    stage: DropStage::SagTerm,
                    estimated_impact: scores[dropped_indices[show]],
                });
            }
        }
        let (cn, cd) =
            cancel_common_flat_monomials(work_arena, ExprId::ONE, &kept_num_mons, &kept_den_mons);
        let out_val = if cur_d != 0.0 && cur_d.is_finite() {
            cur_n / cur_d
        } else {
            full_ratio
        };
        return Ok((build_ratio(cn, cd), out_val, dropped_terms));
    } else {
        (ExprId::ZERO, ExprId::ONE)
    };
    Ok((build_ratio(out_n, out_d), full_ratio, Vec::new()))
}

/// Fast path when flat `num_terms` and `den_terms` monomial slices are already extracted.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_ratio_from_flat_terms(
    work_arena: &Arena,
    num_terms: &[ExprId],
    den_terms: &[ExprId],
    fallback_num: ExprId,
    fallback_den: ExprId,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    oracle_value: f64,
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    max_recorded_drops: usize,
) -> Result<(ExprId, Vec<DroppedTerm>), CircuitError> {
    if num_terms.is_empty() {
        return Ok((ExprId::ZERO, Vec::new()));
    }
    let build_ratio = |n: ExprId, d: ExprId| -> ExprId {
        if d == ExprId::ONE {
            n
        } else {
            let inv = work_arena.pow(RegionKind::Base, d, work_arena.int(RegionKind::Base, -1));
            work_arena.mul(RegionKind::Base, &[n, inv])
        }
    };
    if num_terms.len() + den_terms.len() > max_terms {
        return Ok((build_ratio(fallback_num, fallback_den), Vec::new()));
    }
    if num_terms.len() <= 1 && den_terms.len() <= 1 {
        let (cn, cd) = cancel_common_monomial_factors(work_arena, num_terms, den_terms);
        return Ok((build_ratio(cn, cd), Vec::new()));
    }

    let n_num = num_terms.len();
    let n_den = den_terms.len();
    let total = n_num + n_den;
    let mut vals = Vec::with_capacity(total);
    let mut sum_num = 0.0f64;
    let mut sum_den = 0.0f64;
    for &t in num_terms {
        let v = eval_expr_f64_cached(work_arena, t, sym_map, memo, stack)?;
        vals.push(v);
        sum_num += v;
    }
    for &t in den_terms {
        let v = eval_expr_f64_cached(work_arena, t, sym_map, memo, stack)?;
        vals.push(v);
        sum_den += v;
    }
    if sum_den == 0.0 || !sum_den.is_finite() {
        return Ok((build_ratio(fallback_num, fallback_den), Vec::new()));
    }

    let mut scores = Vec::with_capacity(total);
    for (i, &v) in vals.iter().enumerate() {
        let base = if i < n_num {
            sum_num.abs()
        } else {
            sum_den.abs()
        };
        scores.push(v.abs() / base.max(1e-300));
    }
    let mut order: Vec<usize> = (0..total).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let rel_ratio = |sn: f64, sd: f64| -> f64 {
        if sd == 0.0 || !sn.is_finite() || !sd.is_finite() {
            return f64::INFINITY;
        }
        let ratio = sn / sd;
        if !ratio.is_finite() {
            return f64::INFINITY;
        }
        (ratio - oracle_value).abs() / oracle_value.abs().max(1e-300)
    };
    let ok_ratio = |sn: f64, sd: f64| -> bool {
        let rel = rel_ratio(sn, sd);
        if !rel.is_finite() || rel > max_rel_error {
            return false;
        }
        if let Some(db_lim) = max_err_db {
            let ratio = sn / sd;
            let denom = oracle_value.abs().max(1e-300);
            let db = 20.0 * (ratio.abs().max(1e-300) / denom).log10().abs();
            if !db.is_finite() || db > db_lim {
                return false;
            }
        }
        true
    };

    // Only skip pruning if initial ratio is wildly wrong (> 25% off, e.g. wrong sign / zero denom).
    let init_rel = rel_ratio(sum_num, sum_den);
    if !init_rel.is_finite() || init_rel > max_rel_error.max(0.25) {
        let (cn, cd) = cancel_common_monomial_factors(work_arena, num_terms, den_terms);
        return Ok((build_ratio(cn, cd), Vec::new()));
    }

    let mut dropped = vec![false; total];
    let mut cur_n = sum_num;
    let mut cur_d = sum_den;
    let mut num_left = n_num;
    let mut den_left = n_den;

    for &idx in &order {
        if scores[idx] >= 0.5 {
            continue;
        }
        let (nn, nd) = if idx < n_num {
            if num_left <= 1 {
                continue;
            }
            (cur_n - vals[idx], cur_d)
        } else {
            if den_left <= 1 {
                continue;
            }
            (cur_n, cur_d - vals[idx])
        };
        let cur_rel = rel_ratio(cur_n, cur_d);
        let new_rel = rel_ratio(nn, nd);
        if ok_ratio(nn, nd) || (cur_rel > max_rel_error && new_rel < cur_rel) {
            cur_n = nn;
            cur_d = nd;
            dropped[idx] = true;
            if idx < n_num {
                num_left -= 1;
            } else {
                den_left -= 1;
            }
        }
    }

    let mut kept_num = Vec::with_capacity(num_left);
    let mut kept_den = Vec::with_capacity(den_left);
    let mut dropped_indices = Vec::new();
    for i in 0..total {
        if dropped[i] {
            if max_recorded_drops > 0 {
                dropped_indices.push(i);
            }
        } else if i < n_num {
            kept_num.push(num_terms[i]);
        } else {
            kept_den.push(den_terms[i - n_num]);
        }
    }
    let mut dropped_terms = Vec::new();
    if max_recorded_drops > 0 && !dropped_indices.is_empty() {
        dropped_indices.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let total_drops = dropped_indices.len();
        let show = total_drops.min(max_recorded_drops);
        for &i in &dropped_indices[..show] {
            let tid = if i < n_num {
                num_terms[i]
            } else {
                den_terms[i - n_num]
            };
            dropped_terms.push(DroppedTerm {
                description: zym_syntax::format_infix(work_arena, tid),
                stage: DropStage::SagTerm,
                estimated_impact: scores[i],
            });
        }
        if total_drops > show {
            dropped_terms.push(DroppedTerm {
                description: format!("... and {} smaller SAG terms", total_drops - show),
                stage: DropStage::SagTerm,
                estimated_impact: scores[dropped_indices[show]],
            });
        }
    }
    let (out_n, out_d) = cancel_common_monomial_factors(work_arena, &kept_num, &kept_den);
    Ok((build_ratio(out_n, out_d), dropped_terms))
}

fn bump_factor(factors: &mut Vec<(ExprId, i64)>, key: ExprId, delta: i64) {
    if let Some((_, e)) = factors.iter_mut().find(|(k, _)| *k == key) {
        *e += delta;
    } else {
        factors.push((key, delta));
    }
}

fn decompose_monomial_factors(arena: &Arena, term: ExprId) -> (i64, Vec<(ExprId, i64)>) {
    let mut sign = 1i64;
    let mut factors: Vec<(ExprId, i64)> = Vec::with_capacity(8);
    let mut stack = Vec::with_capacity(16);
    stack.push(term);
    while let Some(id) = stack.pop() {
        match arena.op(id) {
            Op::Mul => {
                for &c in arena.children_of(id) {
                    stack.push(c);
                }
            }
            Op::Int => {
                let kind = if id.is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if let Some(v) = arena.coeff_of(id).and_then(|c| arena.coeff_to_i64(kind, c)) {
                    if v == -1 {
                        sign = -sign;
                    } else if v != 1 {
                        if v < 0 {
                            sign = -sign;
                            let pos = arena.int(RegionKind::Base, -v);
                            bump_factor(&mut factors, pos, 1);
                        } else {
                            bump_factor(&mut factors, id, 1);
                        }
                    }
                } else {
                    bump_factor(&mut factors, id, 1);
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                let kind = if ch[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if ch.len() == 2 {
                    if let Some(exp) = arena
                        .coeff_of(ch[1])
                        .and_then(|c| arena.coeff_to_i64(kind, c))
                    {
                        bump_factor(&mut factors, ch[0], exp);
                        continue;
                    }
                }
                bump_factor(&mut factors, id, 1);
            }
            _ => {
                bump_factor(&mut factors, id, 1);
            }
        }
    }
    factors.retain(|&(_, e)| e != 0);
    factors.sort_by_key(|&(id, _)| id);
    (sign, factors)
}

fn rebuild_monomial_without(
    arena: &Arena,
    sign: i64,
    factors: &[(ExprId, i64)],
    common: &[(ExprId, i64)],
) -> ExprId {
    let mut parts: Vec<ExprId> = Vec::with_capacity(factors.len() + common.len());
    for &(base, exp) in factors {
        let sub = common
            .iter()
            .find(|&&(b, _)| b == base)
            .map(|&(_, s)| s)
            .unwrap_or(0);
        let rem = exp - sub;
        if rem == 0 {
            continue;
        }
        if rem == 1 {
            parts.push(base);
        } else {
            let e_id = arena.int(RegionKind::Base, rem);
            parts.push(arena.pow(RegionKind::Base, base, e_id));
        }
    }
    let mut extra: Vec<(ExprId, i64)> = common
        .iter()
        .filter(|&&(base, sub)| sub != 0 && !factors.iter().any(|&(b, _)| b == base))
        .map(|&(base, sub)| (base, -sub))
        .collect();
    extra.sort_by_key(|&(b, _)| b);
    for (base, rem) in extra {
        if rem == 1 {
            parts.push(base);
        } else {
            let e_id = arena.int(RegionKind::Base, rem);
            parts.push(arena.pow(RegionKind::Base, base, e_id));
        }
    }
    let mag = match parts.len() {
        0 => ExprId::ONE,
        1 => parts[0],
        _ => arena.mul(RegionKind::Base, &parts),
    };
    if sign < 0 {
        arena.neg(RegionKind::Base, mag)
    } else {
        mag
    }
}

fn cancel_common_monomial_factors(
    arena: &Arena,
    num_terms: &[ExprId],
    den_terms: &[ExprId],
) -> (ExprId, ExprId) {
    let num_dec: Vec<(i64, Vec<(ExprId, i64)>)> = num_terms
        .iter()
        .map(|&t| decompose_monomial_factors(arena, t))
        .collect();
    let den_dec: Vec<(i64, Vec<(ExprId, i64)>)> = den_terms
        .iter()
        .map(|&t| decompose_monomial_factors(arena, t))
        .collect();

    let mut common: Vec<(ExprId, i64)> = Vec::new();
    if let Some((_, first)) = num_dec.first() {
        for &(base, exp) in first {
            if exp == 0 {
                continue;
            }
            if exp > 0 {
                let mut min_e = exp;
                let mut ok = true;
                for (_, fs) in num_dec.iter().chain(den_dec.iter()) {
                    if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                        if e <= 0 {
                            ok = false;
                            break;
                        }
                        min_e = min_e.min(e);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && min_e > 0 {
                    common.push((base, min_e));
                }
            } else {
                // Common negative exponent across all terms (e.g. `ro^{-1}` in both num & den).
                let mut max_neg = exp; // closest to zero among negatives
                let mut ok = true;
                for (_, fs) in num_dec.iter().chain(den_dec.iter()) {
                    if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                        if e >= 0 {
                            ok = false;
                            break;
                        }
                        max_neg = max_neg.max(e);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && max_neg < 0 {
                    common.push((base, max_neg));
                }
            }
        }
    }

    // Lift purely negative-exponent factors from denominator into numerator when every
    // denominator term carries a negative power of `base` (e.g. `1 / (g * ro^{-1})` -> `ro / g`).
    if let Some((_, first_d)) = den_dec.first() {
        for &(base, exp) in first_d {
            if exp >= 0 || common.iter().any(|&(b, _)| b == base) {
                continue;
            }
            let mut min_e = exp;
            let mut ok = true;
            for (_, fs) in &den_dec {
                if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                    if e >= 0 {
                        ok = false;
                        break;
                    }
                    min_e = min_e.min(e);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && min_e < 0 {
                common.push((base, min_e));
            }
        }
    }

    // Cancel overall `-1` if all denominator terms carry `-1`.
    let den_all_neg = !den_dec.is_empty() && den_dec.iter().all(|&(s, _)| s < 0);
    let flip_sign = if den_all_neg { -1 } else { 1 };

    let mut new_n = Vec::with_capacity(num_dec.len());
    for (s, fs) in &num_dec {
        new_n.push(rebuild_monomial_without(arena, s * flip_sign, fs, &common));
    }
    let mut new_d = Vec::with_capacity(den_dec.len());
    for (s, fs) in &den_dec {
        new_d.push(rebuild_monomial_without(arena, s * flip_sign, fs, &common));
    }
    let out_n = if new_n.len() == 1 {
        new_n[0]
    } else {
        arena.add(RegionKind::Base, &new_n)
    };
    let out_d = if new_d.len() == 1 {
        new_d[0]
    } else {
        arena.add(RegionKind::Base, &new_d)
    };
    (out_n, out_d)
}

#[inline]
fn decompose_flat_monomial(
    arena: &Arena,
    mon: &FlatMonomial,
    s_expr: ExprId,
    s_pow: u16,
) -> (i64, Vec<(ExprId, i64)>) {
    let mut sign = if mon.neg { -1i64 } else { 1i64 };
    let mut factors: Vec<(ExprId, i64)> =
        Vec::with_capacity(mon.len as usize + usize::from(s_pow > 0));
    let mut push_factor = |id: ExprId| match arena.op(id) {
        Op::Mul => {
            for &c in arena.children_of(id) {
                if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    let kind = if ch[1].is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    if ch.len() == 2 {
                        if let Some(exp) = arena
                            .coeff_of(ch[1])
                            .and_then(|cf| arena.coeff_to_i64(kind, cf))
                        {
                            bump_factor(&mut factors, ch[0], exp);
                            continue;
                        }
                    }
                }
                bump_factor(&mut factors, c, 1);
            }
        }
        Op::Int => {
            let kind = if id.is_scratch() {
                RegionKind::Scratch
            } else {
                RegionKind::Base
            };
            if let Some(v) = arena.coeff_of(id).and_then(|c| arena.coeff_to_i64(kind, c)) {
                if v == -1 {
                    sign = -sign;
                } else if v != 1 {
                    if v < 0 {
                        sign = -sign;
                        let pos = arena.int(RegionKind::Base, -v);
                        bump_factor(&mut factors, pos, 1);
                    } else {
                        bump_factor(&mut factors, id, 1);
                    }
                }
            } else {
                bump_factor(&mut factors, id, 1);
            }
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            let kind = if ch[1].is_scratch() {
                RegionKind::Scratch
            } else {
                RegionKind::Base
            };
            if ch.len() == 2 {
                if let Some(exp) = arena
                    .coeff_of(ch[1])
                    .and_then(|c| arena.coeff_to_i64(kind, c))
                {
                    bump_factor(&mut factors, ch[0], exp);
                    return;
                }
            }
            bump_factor(&mut factors, id, 1);
        }
        _ => bump_factor(&mut factors, id, 1),
    };
    for &id in &mon.factors[..mon.len as usize] {
        push_factor(id);
    }
    if s_pow > 0 && s_expr != ExprId::ONE {
        bump_factor(&mut factors, s_expr, s_pow as i64);
    }
    factors.retain(|&(_, e)| e != 0);
    factors.sort_by_key(|&(id, _)| id);
    (sign, factors)
}

fn cancel_common_flat_monomials(
    arena: &Arena,
    s_expr: ExprId,
    num_terms: &[(FlatMonomial, u16)],
    den_terms: &[(FlatMonomial, u16)],
) -> (ExprId, ExprId) {
    if num_terms.is_empty() {
        return (ExprId::ZERO, ExprId::ONE);
    }
    if den_terms.is_empty() {
        let mut out = Vec::with_capacity(num_terms.len());
        for &(m, sp) in num_terms {
            let e = materialize_monomial(arena, &m);
            if sp == 0 {
                out.push(e);
            } else if sp == 1 {
                out.push(arena.mul(RegionKind::Base, &[e, s_expr]));
            } else {
                let sk = arena.pow(
                    RegionKind::Base,
                    s_expr,
                    arena.int(RegionKind::Base, sp as i64),
                );
                out.push(arena.mul(RegionKind::Base, &[e, sk]));
            }
        }
        let n = if out.len() == 1 {
            out[0]
        } else {
            arena.add(RegionKind::Base, &out)
        };
        return (n, ExprId::ONE);
    }
    let num_dec: Vec<(i64, Vec<(ExprId, i64)>)> = num_terms
        .iter()
        .map(|&(m, sp)| decompose_flat_monomial(arena, &m, s_expr, sp))
        .collect();
    let den_dec: Vec<(i64, Vec<(ExprId, i64)>)> = den_terms
        .iter()
        .map(|&(m, sp)| decompose_flat_monomial(arena, &m, s_expr, sp))
        .collect();

    let mut common: Vec<(ExprId, i64)> = Vec::new();
    if let Some((_, first)) = num_dec.first() {
        for &(base, exp) in first {
            if exp == 0 {
                continue;
            }
            if exp > 0 {
                let mut min_e = exp;
                let mut ok = true;
                for (_, fs) in num_dec.iter().chain(den_dec.iter()) {
                    if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                        if e <= 0 {
                            ok = false;
                            break;
                        }
                        min_e = min_e.min(e);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && min_e > 0 {
                    common.push((base, min_e));
                }
            } else {
                let mut max_neg = exp;
                let mut ok = true;
                for (_, fs) in num_dec.iter().chain(den_dec.iter()) {
                    if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                        if e >= 0 {
                            ok = false;
                            break;
                        }
                        max_neg = max_neg.max(e);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok && max_neg < 0 {
                    common.push((base, max_neg));
                }
            }
        }
    }
    if let Some((_, first_d)) = den_dec.first() {
        for &(base, exp) in first_d {
            if exp >= 0 || common.iter().any(|&(b, _)| b == base) {
                continue;
            }
            let mut min_e = exp;
            let mut ok = true;
            for (_, fs) in &den_dec {
                if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                    if e >= 0 {
                        ok = false;
                        break;
                    }
                    min_e = min_e.min(e);
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && min_e < 0 {
                common.push((base, min_e));
            }
        }
    }
    let den_all_neg = !den_dec.is_empty() && den_dec.iter().all(|&(s, _)| s < 0);
    let flip_sign = if den_all_neg { -1 } else { 1 };
    let mut new_n = Vec::with_capacity(num_dec.len());
    for (s, fs) in &num_dec {
        new_n.push(rebuild_monomial_without(arena, s * flip_sign, fs, &common));
    }
    let mut new_d = Vec::with_capacity(den_dec.len());
    for (s, fs) in &den_dec {
        new_d.push(rebuild_monomial_without(arena, s * flip_sign, fs, &common));
    }
    let out_n = if new_n.len() == 1 {
        new_n[0]
    } else {
        arena.add(RegionKind::Base, &new_n)
    };
    let out_d = if new_d.len() == 1 {
        new_d[0]
    } else {
        arena.add(RegionKind::Base, &new_d)
    };
    (out_n, out_d)
}

/// Fast AST polynomial collector in `s_sym` over arbitrary expressions containing
/// negative exponents (e.g. `ro^{-1}`) or `ExtKind::Parallel` (`||`) without
/// invoking `zym_rules::poly_coeffs` or `MPoly`.
fn collect_poly_in_s_with_memos(
    arena: &Arena,
    root: ExprId,
    s_sym: SymbolId,
    has_s_memo: &mut HashMap<ExprId, bool>,
    poly_memo: &mut HashMap<ExprId, Vec<ExprId>>,
) -> Option<Vec<ExprId>> {
    fn contains_s(
        arena: &Arena,
        id: ExprId,
        s_sym: SymbolId,
        memo: &mut HashMap<ExprId, bool>,
    ) -> bool {
        if let Some(&v) = memo.get(&id) {
            return v;
        }
        let res = match arena.op(id) {
            Op::Sym => SymbolId(arena.node(id).payload) == s_sym,
            _ if arena.node(id).is_leaf() => false,
            _ => arena
                .children_of(id)
                .iter()
                .any(|&c| contains_s(arena, c, s_sym, memo)),
        };
        memo.insert(id, res);
        res
    }

    fn poly_add(arena: &Arena, a: &[ExprId], b: &[ExprId]) -> Vec<ExprId> {
        let len = a.len().max(b.len());
        let mut out = Vec::with_capacity(len);
        for k in 0..len {
            let ca = a.get(k).copied().unwrap_or(ExprId::ZERO);
            let cb = b.get(k).copied().unwrap_or(ExprId::ZERO);
            let sum = if ca == ExprId::ZERO {
                cb
            } else if cb == ExprId::ZERO {
                ca
            } else {
                arena.add(RegionKind::Base, &[ca, cb])
            };
            out.push(sum);
        }
        while out.len() > 1 && out.last() == Some(&ExprId::ZERO) {
            out.pop();
        }
        out
    }

    fn poly_mul(arena: &Arena, a: &[ExprId], b: &[ExprId]) -> Vec<ExprId> {
        if a.is_empty() || b.is_empty() || a == [ExprId::ZERO] || b == [ExprId::ZERO] {
            return vec![ExprId::ZERO];
        }
        let mut out = vec![ExprId::ZERO; a.len() + b.len() - 1];
        for (i, &ca) in a.iter().enumerate() {
            if ca == ExprId::ZERO {
                continue;
            }
            for (j, &cb) in b.iter().enumerate() {
                if cb == ExprId::ZERO {
                    continue;
                }
                let prod = if ca == ExprId::ONE {
                    cb
                } else if cb == ExprId::ONE {
                    ca
                } else {
                    arena.mul(RegionKind::Base, &[ca, cb])
                };
                out[i + j] = if out[i + j] == ExprId::ZERO {
                    prod
                } else {
                    arena.add(RegionKind::Base, &[out[i + j], prod])
                };
            }
        }
        while out.len() > 1 && out.last() == Some(&ExprId::ZERO) {
            out.pop();
        }
        out
    }

    fn walk(
        arena: &Arena,
        id: ExprId,
        s_sym: SymbolId,
        has_s_memo: &mut HashMap<ExprId, bool>,
        poly_memo: &mut HashMap<ExprId, Vec<ExprId>>,
    ) -> Option<Vec<ExprId>> {
        if let Some(cached) = poly_memo.get(&id) {
            return Some(cached.clone());
        }
        if !contains_s(arena, id, s_sym, has_s_memo) {
            let res = vec![id];
            poly_memo.insert(id, res.clone());
            return Some(res);
        }
        let res = match arena.op(id) {
            Op::Sym => vec![ExprId::ZERO, ExprId::ONE],
            Op::Add => {
                let mut acc = vec![ExprId::ZERO];
                for &c in arena.children_of(id) {
                    let p = walk(arena, c, s_sym, has_s_memo, poly_memo)?;
                    acc = poly_add(arena, &acc, &p);
                }
                acc
            }
            Op::Mul => {
                let mut acc = vec![ExprId::ONE];
                for &c in arena.children_of(id) {
                    let p = walk(arena, c, s_sym, has_s_memo, poly_memo)?;
                    acc = poly_mul(arena, &acc, &p);
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 || contains_s(arena, ch[1], s_sym, has_s_memo) {
                    return None;
                }
                let kind = if ch[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                let exp = arena
                    .coeff_of(ch[1])
                    .and_then(|c| arena.coeff_to_i64(kind, c))?;
                if !(0..=16).contains(&exp) {
                    return None;
                }
                let base = walk(arena, ch[0], s_sym, has_s_memo, poly_memo)?;
                let mut acc = vec![ExprId::ONE];
                for _ in 0..exp {
                    acc = poly_mul(arena, &acc, &base);
                }
                acc
            }
            _ => return None,
        };
        poly_memo.insert(id, res.clone());
        Some(res)
    }

    let mut res = walk(arena, root, s_sym, has_s_memo, poly_memo)?;
    while res.len() > 1 && res.last() == Some(&ExprId::ZERO) {
        res.pop();
    }
    Some(res)
}

#[allow(dead_code)]
fn collect_poly_in_s(arena: &Arena, root: ExprId, s_sym: SymbolId) -> Option<Vec<ExprId>> {
    let mut has_s_memo = HashMap::new();
    let mut poly_memo = HashMap::new();
    collect_poly_in_s_with_memos(arena, root, s_sym, &mut has_s_memo, &mut poly_memo)
}

/// Copy handle to a polynomial-in-`s` slice inside a bump buffer `(k, FlatMonomial)`.
#[derive(Clone, Copy, Debug)]
struct FlatPolyRef {
    off: u32,
    len: u32,
    deg_p1: u16,
}

impl FlatPolyRef {
    const ZERO: Self = Self {
        off: 0,
        len: 0,
        deg_p1: 0,
    };
}

/// Directly expands `root` into a flat bump buffer of `(s_pow, FlatMonomial)` pairs
/// with ZERO nested `Vec<Vec<_>>` allocations or `clone()`s on DAG cache hits.
#[allow(clippy::too_many_arguments)]
fn collect_flat_poly_in_s_bump(
    arena: &Arena,
    root: ExprId,
    s_sym: SymbolId,
    max_terms: usize,
    sym_map: &HashMap<SymbolId, f64>,
    val_memo: &mut HashMap<ExprId, f64>,
    val_stack: &mut Vec<(ExprId, bool)>,
    rel_floor: f64,
    bump: &mut Vec<(u16, FlatMonomial)>,
    poly_memo: &mut HashMap<ExprId, FlatPolyRef>,
) -> Option<FlatPolyRef> {
    fn prune_deg_runs(
        slice: &mut Vec<(u16, FlatMonomial)>,
        start: usize,
        rel_floor: f64,
        max_terms: usize,
    ) -> Option<u16> {
        if slice.len() <= start {
            return Some(0);
        }
        if slice.len() - start > 1 {
            slice[start..].sort_by_key(|&(k, _)| k);
        }
        let mut write = start;
        let mut i = start;
        let mut max_deg = 0u16;
        while i < slice.len() {
            let k = slice[i].0;
            let mut j = i + 1;
            let mut max_abs = slice[i].1.val.abs();
            let mut best = i;
            while j < slice.len() && slice[j].0 == k {
                let av = slice[j].1.val.abs();
                if av > max_abs {
                    max_abs = av;
                    best = j;
                }
                j += 1;
            }
            let count = j - i;
            if count <= 4 || rel_floor <= 0.0 {
                for r in i..j {
                    slice[write] = slice[r];
                    write += 1;
                }
            } else if max_abs == 0.0 {
                slice[write] = slice[best];
                write += 1;
            } else {
                let thresh = rel_floor * max_abs;
                let mut kept = 0usize;
                for r in i..j {
                    if slice[r].1.val.abs() >= thresh {
                        slice[write] = slice[r];
                        write += 1;
                        kept += 1;
                    }
                }
                if kept == 0 {
                    slice[write] = slice[best];
                    write += 1;
                }
            }
            max_deg = max_deg.max(k + 1);
            if write - start > max_terms {
                slice.truncate(start);
                return None;
            }
            i = j;
        }
        slice.truncate(write);
        Some(max_deg)
    }

    fn poly_mul_refs(
        arena: &Arena,
        a: FlatPolyRef,
        b: FlatPolyRef,
        rel_floor: f64,
        max_terms: usize,
        bump: &mut Vec<(u16, FlatMonomial)>,
    ) -> Option<FlatPolyRef> {
        if a.len == 0 || b.len == 0 {
            return Some(FlatPolyRef::ZERO);
        }
        let start = bump.len();
        let a_off = a.off as usize;
        let a_end = a_off + a.len as usize;
        let b_off = b.off as usize;
        let b_end = b_off + b.len as usize;
        let mut max_deg_a = [0.0f64; 16];
        let mut max_deg_b = [0.0f64; 16];
        for idx in a_off..a_end {
            let (k, m) = bump[idx];
            if (k as usize) < 16 {
                max_deg_a[k as usize] = max_deg_a[k as usize].max(m.val.abs());
            }
        }
        for idx in b_off..b_end {
            let (k, m) = bump[idx];
            if (k as usize) < 16 {
                max_deg_b[k as usize] = max_deg_b[k as usize].max(m.val.abs());
            }
        }
        for ia in a_off..a_end {
            let (ka, ma) = bump[ia];
            let ma_max = max_deg_a.get(ka as usize).copied().unwrap_or(0.0);
            for ib in b_off..b_end {
                let (kb, mb) = bump[ib];
                let mb_max = max_deg_b.get(kb as usize).copied().unwrap_or(0.0);
                let thresh = if rel_floor > 0.0 && ma_max > 0.0 && mb_max > 0.0 {
                    rel_floor * 0.25 * ma_max * mb_max
                } else {
                    0.0
                };
                let prod = ma.val * mb.val;
                if prod.abs() >= thresh || thresh == 0.0 {
                    bump.push((ka + kb, mul_flat_monomial(arena, &ma, &mb)));
                    if bump.len() - start > max_terms * 4 {
                        prune_deg_runs(bump, start, rel_floor, max_terms)?;
                    }
                }
            }
        }
        if bump.len() == start {
            // Fallback keep strongest product
            let mut ba_idx = a_off;
            for idx in a_off..a_end {
                if bump[idx].1.val.abs() > bump[ba_idx].1.val.abs() {
                    ba_idx = idx;
                }
            }
            let mut bb_idx = b_off;
            for idx in b_off..b_end {
                if bump[idx].1.val.abs() > bump[bb_idx].1.val.abs() {
                    bb_idx = idx;
                }
            }
            let (ka, ma) = bump[ba_idx];
            let (kb, mb) = bump[bb_idx];
            bump.push((ka + kb, mul_flat_monomial(arena, &ma, &mb)));
        }
        let deg_p1 = prune_deg_runs(bump, start, rel_floor, max_terms)?;
        Some(FlatPolyRef {
            off: start as u32,
            len: (bump.len() - start) as u32,
            deg_p1,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn walk(
        arena: &Arena,
        id: ExprId,
        s_sym: SymbolId,
        max_terms: usize,
        sym_map: &HashMap<SymbolId, f64>,
        val_memo: &mut HashMap<ExprId, f64>,
        val_stack: &mut Vec<(ExprId, bool)>,
        rel_floor: f64,
        bump: &mut Vec<(u16, FlatMonomial)>,
        memo: &mut HashMap<ExprId, FlatPolyRef>,
    ) -> Option<FlatPolyRef> {
        if let Some(&hit) = memo.get(&id) {
            return Some(hit);
        }
        let pref = match arena.op(id) {
            Op::Zero => FlatPolyRef::ZERO,
            Op::Int => {
                let kind = if id.is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if let Some(c) = arena
                    .coeff_of(id)
                    .and_then(|cf| arena.coeff_to_i64(kind, cf))
                {
                    if c == 0 {
                        FlatPolyRef::ZERO
                    } else {
                        let off = bump.len() as u32;
                        let mon = if c == -1 {
                            FlatMonomial::neg_one()
                        } else if c == 1 {
                            FlatMonomial::one()
                        } else {
                            FlatMonomial::single(id, c as f64)
                        };
                        bump.push((0, mon));
                        FlatPolyRef {
                            off,
                            len: 1,
                            deg_p1: 1,
                        }
                    }
                } else {
                    let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                    let off = bump.len() as u32;
                    bump.push((0, FlatMonomial::single(id, v)));
                    FlatPolyRef {
                        off,
                        len: 1,
                        deg_p1: 1,
                    }
                }
            }
            Op::Sym => {
                let sym = SymbolId(arena.node(id).payload);
                let off = bump.len() as u32;
                if sym == s_sym {
                    bump.push((1, FlatMonomial::one()));
                    FlatPolyRef {
                        off,
                        len: 1,
                        deg_p1: 2,
                    }
                } else {
                    let v = *sym_map.get(&sym)?;
                    bump.push((0, FlatMonomial::single(id, v)));
                    FlatPolyRef {
                        off,
                        len: 1,
                        deg_p1: 1,
                    }
                }
            }
            Op::Add => {
                let ch = arena.children_of(id);
                let mut child_refs = [FlatPolyRef::ZERO; 16];
                let mut child_vec = Vec::new();
                let refs: &[FlatPolyRef] = if ch.len() <= 16 {
                    for (i, &c) in ch.iter().enumerate() {
                        child_refs[i] = walk(
                            arena, c, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor,
                            bump, memo,
                        )?;
                    }
                    &child_refs[..ch.len()]
                } else {
                    child_vec.reserve(ch.len());
                    for &c in ch {
                        child_vec.push(walk(
                            arena, c, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor,
                            bump, memo,
                        )?);
                    }
                    &child_vec
                };
                let start = bump.len();
                for &r in refs {
                    if r.len == 0 {
                        continue;
                    }
                    let rs = r.off as usize;
                    let re = rs + r.len as usize;
                    bump.extend_from_within(rs..re);
                    if bump.len() - start > max_terms * 2 {
                        prune_deg_runs(bump, start, rel_floor, max_terms)?;
                    }
                }
                let deg_p1 = prune_deg_runs(bump, start, rel_floor, max_terms)?;
                FlatPolyRef {
                    off: start as u32,
                    len: (bump.len() - start) as u32,
                    deg_p1,
                }
            }
            Op::Mul => {
                let ch = arena.children_of(id);
                let mut child_refs = [FlatPolyRef::ZERO; 8];
                let mut child_vec = Vec::new();
                let refs: &[FlatPolyRef] = if ch.len() <= 8 {
                    for (i, &c) in ch.iter().enumerate() {
                        let r = walk(
                            arena, c, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor,
                            bump, memo,
                        )?;
                        if r.len == 0 {
                            memo.insert(id, FlatPolyRef::ZERO);
                            return Some(FlatPolyRef::ZERO);
                        }
                        child_refs[i] = r;
                    }
                    &child_refs[..ch.len()]
                } else {
                    child_vec.reserve(ch.len());
                    for &c in ch {
                        let r = walk(
                            arena, c, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor,
                            bump, memo,
                        )?;
                        if r.len == 0 {
                            memo.insert(id, FlatPolyRef::ZERO);
                            return Some(FlatPolyRef::ZERO);
                        }
                        child_vec.push(r);
                    }
                    &child_vec
                };
                let mut acc = refs[0];
                for &r in &refs[1..] {
                    acc = poly_mul_refs(arena, acc, r, rel_floor, max_terms, bump)?;
                    if acc.len == 0 {
                        break;
                    }
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() != 2 {
                    return None;
                }
                let base_ref = walk(
                    arena, ch[0], s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor, bump,
                    memo,
                )?;
                let kind = if ch[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                let exp = arena
                    .coeff_of(ch[1])
                    .and_then(|c| arena.coeff_to_i64(kind, c));
                if base_ref.deg_p1 > 1 {
                    let k = exp?;
                    if !(0..=16).contains(&k) {
                        return None;
                    }
                    if k == 0 {
                        let off = bump.len() as u32;
                        bump.push((0, FlatMonomial::one()));
                        FlatPolyRef {
                            off,
                            len: 1,
                            deg_p1: 1,
                        }
                    } else {
                        let mut acc = base_ref;
                        for _ in 1..k {
                            acc = poly_mul_refs(arena, acc, base_ref, rel_floor, max_terms, bump)?;
                        }
                        acc
                    }
                } else if (arena.op(ch[0]) == Op::Add || arena.op(ch[0]) == Op::Mul)
                    && matches!(exp, Some(k) if (0..=4).contains(&k))
                {
                    let k = exp.expect("checked Some");
                    if k == 0 {
                        let off = bump.len() as u32;
                        bump.push((0, FlatMonomial::one()));
                        FlatPolyRef {
                            off,
                            len: 1,
                            deg_p1: 1,
                        }
                    } else {
                        let mut acc = base_ref;
                        for _ in 1..k {
                            acc = poly_mul_refs(arena, acc, base_ref, rel_floor, max_terms, bump)?;
                        }
                        acc
                    }
                } else {
                    let exp_ref = walk(
                        arena, ch[1], s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor,
                        bump, memo,
                    )?;
                    if exp_ref.deg_p1 > 1 {
                        return None;
                    }
                    let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                    let off = bump.len() as u32;
                    bump.push((0, FlatMonomial::single(id, v)));
                    FlatPolyRef {
                        off,
                        len: 1,
                        deg_p1: 1,
                    }
                }
            }
            _ => {
                for &c in arena.children_of(id) {
                    let sub = walk(
                        arena, c, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor, bump,
                        memo,
                    )?;
                    if sub.deg_p1 > 1 {
                        return None;
                    }
                }
                let v = eval_expr_f64_cached(arena, id, sym_map, val_memo, val_stack).ok()?;
                let off = bump.len() as u32;
                bump.push((0, FlatMonomial::single(id, v)));
                FlatPolyRef {
                    off,
                    len: 1,
                    deg_p1: 1,
                }
            }
        };
        memo.insert(id, pref);
        Some(pref)
    }

    walk(
        arena, root, s_sym, max_terms, sym_map, val_memo, val_stack, rel_floor, bump, poly_memo,
    )
}

/// Output of [`sag_prune_transfer_fast`], carrying pruned `s^k` coefficient
/// vectors in ascending degree so DC gain and pole/zero splitting need zero re-expansion.
#[derive(Clone, Debug)]
pub(crate) struct TransferSagResult {
    pub expr: ExprId,
    pub num_coeffs_asc: Vec<ExprId>,
    pub den_coeffs_asc: Vec<ExprId>,
    pub num_buckets: Vec<Vec<ExprId>>,
    pub den_buckets: Vec<Vec<ExprId>>,
    pub num_mon_buckets: Vec<Vec<FlatMonomial>>,
    pub den_mon_buckets: Vec<Vec<FlatMonomial>>,
    pub eval_grid: Vec<[f64; 2]>,
    pub drops: Vec<DroppedTerm>,
}

/// Zero-compile flat-`f64` transfer-function SAG pruning over `(num_raw, den_raw)`.
///
/// Extracts `s^k` coefficients from `num_raw` and `den_raw` without invoking `MPoly`
/// GCD on the unpruned ratio, evaluates additive monomials once, prunes via binary-prefix
/// + greedy complex Horner checks against `oracle_h`, and rebuilds once.
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn sag_prune_transfer_fast(
    work_arena: &Arena,
    num_raw: ExprId,
    den_raw: ExprId,
    s_sym: SymbolId,
    bindings: &HashMap<String, f64>,
    omegas: &[f64],
    oracle_h: &[[f64; 2]],
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
) -> Result<TransferSagResult, CircuitError> {
    let sym_map = build_sym_bindings(work_arena, bindings);
    let mut memo: HashMap<ExprId, f64> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = Vec::new();
    let mut dist_memo: HashMap<ExprId, Vec<FlatMonomial>> = HashMap::new();
    sag_prune_transfer_fast_with_state(
        work_arena,
        num_raw,
        den_raw,
        s_sym,
        &sym_map,
        &mut memo,
        &mut stack,
        &mut dist_memo,
        omegas,
        oracle_h,
        max_rel_error,
        max_err_db,
        max_terms,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_transfer_fast_with_state(
    work_arena: &Arena,
    num_raw: ExprId,
    den_raw: ExprId,
    s_sym: SymbolId,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    omegas: &[f64],
    oracle_h: &[[f64; 2]],
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
) -> Result<TransferSagResult, CircuitError> {
    let rel_floor = (max_rel_error * 0.05).clamp(5e-4, 2e-3);
    sag_prune_transfer_fast_impl(
        work_arena,
        num_raw,
        den_raw,
        s_sym,
        sym_map,
        memo,
        stack,
        dist_memo,
        omegas,
        oracle_h,
        max_rel_error,
        max_err_db,
        max_terms,
        rel_floor,
        rel_floor,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn sag_prune_transfer_fast_with_den_floor(
    work_arena: &Arena,
    num_raw: ExprId,
    den_raw: ExprId,
    s_sym: SymbolId,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    omegas: &[f64],
    oracle_h: &[[f64; 2]],
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    den_rel_floor: f64,
) -> Result<TransferSagResult, CircuitError> {
    let num_rel_floor = (max_rel_error * 0.05).clamp(5e-4, 2e-3);
    sag_prune_transfer_fast_impl(
        work_arena,
        num_raw,
        den_raw,
        s_sym,
        sym_map,
        memo,
        stack,
        dist_memo,
        omegas,
        oracle_h,
        max_rel_error,
        max_err_db,
        max_terms,
        num_rel_floor,
        den_rel_floor,
    )
}

#[allow(clippy::too_many_arguments)]
fn sag_prune_transfer_fast_impl(
    work_arena: &Arena,
    num_raw: ExprId,
    den_raw: ExprId,
    s_sym: SymbolId,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    omegas: &[f64],
    oracle_h: &[[f64; 2]],
    max_rel_error: f64,
    max_err_db: Option<f64>,
    max_terms: usize,
    num_rel_floor: f64,
    den_rel_floor: f64,
) -> Result<TransferSagResult, CircuitError> {
    let num_exp = num_raw;
    let den_exp = den_raw;

    #[derive(Clone, Copy)]
    struct TTerm {
        side: u8,
        k: usize,
        mon: FlatMonomial,
    }
    let mut terms: Vec<TTerm> = Vec::with_capacity(64);
    let mut hit_cap = false;
    let mut bump: Vec<(u16, FlatMonomial)> = Vec::with_capacity(256);
    let mut flat_poly_memo: HashMap<ExprId, FlatPolyRef> = HashMap::with_capacity(64);

    let n_ref_opt = collect_flat_poly_in_s_bump(
        work_arena,
        num_exp,
        s_sym,
        max_terms,
        sym_map,
        memo,
        stack,
        num_rel_floor,
        &mut bump,
        &mut flat_poly_memo,
    );
    if (den_rel_floor - num_rel_floor).abs() > 1e-15 {
        flat_poly_memo.clear();
    }
    let d_ref_opt = collect_flat_poly_in_s_bump(
        work_arena,
        den_exp,
        s_sym,
        max_terms,
        sym_map,
        memo,
        stack,
        den_rel_floor,
        &mut bump,
        &mut flat_poly_memo,
    );
    let (n_num_powers, n_den_powers, ncoef, dcoef): (usize, usize, Vec<ExprId>, Vec<ExprId>) =
        if let (Some(n_ref), Some(d_ref)) = (n_ref_opt, d_ref_opt) {
            if d_ref.len == 0 {
                return Err(CircuitError::Singular);
            }
            let n_deg = n_ref.deg_p1 as usize;
            let d_deg = d_ref.deg_p1 as usize;
            for (side, pref) in [(0u8, n_ref), (1u8, d_ref)] {
                let s = pref.off as usize;
                let e = s + pref.len as usize;
                for &(k, mon) in &bump[s..e] {
                    terms.push(TTerm {
                        side,
                        k: k as usize,
                        mon,
                    });
                    if terms.len() > max_terms {
                        hit_cap = true;
                        break;
                    }
                }
                if hit_cap {
                    break;
                }
            }
            if hit_cap {
                let mut has_s_memo = HashMap::new();
                let mut poly_memo = HashMap::new();
                let ncoef = collect_poly_in_s_with_memos(
                    work_arena,
                    num_exp,
                    s_sym,
                    &mut has_s_memo,
                    &mut poly_memo,
                )
                .unwrap_or_else(|| vec![num_exp]);
                let dcoef = collect_poly_in_s_with_memos(
                    work_arena,
                    den_exp,
                    s_sym,
                    &mut has_s_memo,
                    &mut poly_memo,
                )
                .unwrap_or_else(|| vec![den_exp]);
                (ncoef.len(), dcoef.len(), ncoef, dcoef)
            } else {
                (n_deg, d_deg, Vec::new(), Vec::new())
            }
        } else {
            let mut has_s_memo = HashMap::new();
            let mut poly_memo = HashMap::new();
            let ncoef = collect_poly_in_s_with_memos(
                work_arena,
                num_exp,
                s_sym,
                &mut has_s_memo,
                &mut poly_memo,
            )
            .ok_or_else(|| CircuitError::Unsupported("transfer not polynomial in s".into()))?;
            let dcoef = collect_poly_in_s_with_memos(
                work_arena,
                den_exp,
                s_sym,
                &mut has_s_memo,
                &mut poly_memo,
            )
            .ok_or_else(|| {
                CircuitError::Unsupported("transfer denominator not polynomial in s".into())
            })?;
            if dcoef.is_empty() {
                return Err(CircuitError::Singular);
            }
            'collect: for (side, coeffs) in [(0u8, &ncoef), (1u8, &dcoef)] {
                if side == 1 && (den_rel_floor - num_rel_floor).abs() > 1e-15 {
                    dist_memo.clear();
                }
                let side_floor = if side == 0 {
                    num_rel_floor
                } else {
                    den_rel_floor
                };
                for (k, &c) in coeffs.iter().enumerate() {
                    if c == ExprId::ZERO {
                        continue;
                    }
                    let Some(flat) = distribute_flat_monomials(
                        work_arena,
                        c,
                        max_terms.saturating_sub(terms.len()) + 1,
                        sym_map,
                        memo,
                        stack,
                        side_floor,
                        dist_memo,
                    ) else {
                        hit_cap = true;
                        break 'collect;
                    };
                    for mon in flat {
                        terms.push(TTerm { side, k, mon });
                        if terms.len() > max_terms {
                            hit_cap = true;
                            break 'collect;
                        }
                    }
                }
            }
            (ncoef.len(), dcoef.len(), ncoef, dcoef)
        };
    let n_powers = n_num_powers.max(n_den_powers);
    if hit_cap {
        let inv = work_arena.pow(
            RegionKind::Base,
            den_exp,
            work_arena.int(RegionKind::Base, -1),
        );
        return Ok(TransferSagResult {
            expr: work_arena.mul(RegionKind::Base, &[num_exp, inv]),
            num_coeffs_asc: ncoef,
            den_coeffs_asc: dcoef,
            num_buckets: Vec::new(),
            den_buckets: Vec::new(),
            num_mon_buckets: Vec::new(),
            den_mon_buckets: Vec::new(),
            eval_grid: Vec::new(),
            drops: Vec::new(),
        });
    }
    let n_terms = terms.len();
    if n_terms <= 1 {
        let mut has_s_memo = HashMap::new();
        let mut poly_memo = HashMap::new();
        let nc = if ncoef.is_empty() {
            collect_poly_in_s_with_memos(
                work_arena,
                num_exp,
                s_sym,
                &mut has_s_memo,
                &mut poly_memo,
            )
            .unwrap_or_else(|| vec![num_exp])
        } else {
            ncoef
        };
        let dc = if dcoef.is_empty() {
            collect_poly_in_s_with_memos(
                work_arena,
                den_exp,
                s_sym,
                &mut has_s_memo,
                &mut poly_memo,
            )
            .unwrap_or_else(|| vec![den_exp])
        } else {
            dcoef
        };
        let inv = work_arena.pow(
            RegionKind::Base,
            den_exp,
            work_arena.int(RegionKind::Base, -1),
        );
        return Ok(TransferSagResult {
            expr: work_arena.mul(RegionKind::Base, &[num_exp, inv]),
            num_coeffs_asc: nc,
            den_coeffs_asc: dc,
            num_buckets: Vec::new(),
            den_buckets: Vec::new(),
            num_mon_buckets: Vec::new(),
            den_mon_buckets: Vec::new(),
            eval_grid: Vec::new(),
            drops: Vec::new(),
        });
    }

    let mut term_val = Vec::with_capacity(n_terms);
    let mut coeff_sum = vec![0.0f64; 2 * n_powers];
    for t in &terms {
        let v = t.mon.val;
        term_val.push(v);
        coeff_sum[(t.side as usize) * n_powers + t.k] += v;
    }

    let eval_jw = |coeffs: &[f64], w: f64| -> [f64; 2] {
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let mut wpow = 1.0f64;
        for (k, &c) in coeffs.iter().enumerate() {
            match k & 3 {
                0 => re += c * wpow,
                1 => im += c * wpow,
                2 => re -= c * wpow,
                3 => im -= c * wpow,
                _ => unreachable!(),
            }
            wpow *= w;
        }
        [re, im]
    };

    // Score each term by its max contribution across omegas relative to N(jw) / D(jw).
    let m = omegas.len();
    let mut wpow = vec![1.0f64; n_powers * m];
    for (j, &w) in omegas.iter().enumerate() {
        let mut cur = 1.0f64;
        for k in 0..n_powers {
            wpow[k * m + j] = cur;
            cur *= w;
        }
    }
    let mut ref_n_abs = vec![0.0f64; m];
    let mut ref_d_abs = vec![0.0f64; m];
    let mut ref_dc_abs = [0.0f64; 2];
    for (j, &w) in omegas.iter().enumerate() {
        let nv = eval_jw(&coeff_sum[..n_powers], w);
        let dv = eval_jw(&coeff_sum[n_powers..], w);
        ref_n_abs[j] = nv[0].hypot(nv[1]);
        ref_d_abs[j] = dv[0].hypot(dv[1]);
    }
    ref_dc_abs[0] = coeff_sum[0].abs();
    ref_dc_abs[1] = coeff_sum[n_powers].abs();

    let mut scores = vec![0.0f64; n_terms];
    for (i, t) in terms.iter().enumerate() {
        let tv = term_val[i].abs();
        if tv == 0.0 {
            continue;
        }
        let mut s = 0.0f64;
        if t.k == 0 {
            let p = ref_dc_abs[t.side as usize];
            if p > 0.0 {
                s = s.max(tv / p);
            } else {
                s = f64::INFINITY;
            }
        }
        let wp_row = &wpow[t.k * m..(t.k + 1) * m];
        for j in 0..m {
            let p = if t.side == 0 {
                ref_n_abs[j]
            } else {
                ref_d_abs[j]
            };
            if p <= 0.0 {
                s = f64::INFINITY;
                break;
            }
            s = s.max(tv * wp_row[j] / p);
        }
        scores[i] = s;
    }

    let mut order: Vec<usize> = (0..n_terms).collect();
    order.sort_by(|&a, &b| {
        scores[a]
            .partial_cmp(&scores[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let ref_dc = if coeff_sum[n_powers] != 0.0 {
        coeff_sum[0] / coeff_sum[n_powers]
    } else {
        0.0
    };
    let dc_tol = ref_dc.abs().max(1e-300) * max_rel_error;
    let (db_lo, db_hi) = match max_err_db {
        Some(db_lim) => (10.0f64.powf(-db_lim * 0.05), 10.0f64.powf(db_lim * 0.05)),
        None => (0.0, f64::INFINITY),
    };
    let lo_ratio = (1.0 - max_rel_error).max(0.0).max(db_lo);
    let hi_ratio = (1.0 + max_rel_error).min(db_hi);
    let mut lo_sq = Vec::with_capacity(m);
    let mut hi_sq = Vec::with_capacity(m);
    for j in 0..m {
        let omag = oracle_h[j][0].hypot(oracle_h[j][1]).max(1e-300);
        let lo = lo_ratio * omag;
        let hi = hi_ratio * omag;
        lo_sq.push(lo * lo);
        hi_sq.push(hi * hi);
    }
    let ok_coeffs = |cs: &[f64]| -> bool {
        if cs[n_powers] == 0.0 || !cs[0].is_finite() || !cs[n_powers].is_finite() {
            return false;
        }
        let dc = cs[0] / cs[n_powers];
        if !dc.is_finite() || (dc - ref_dc).abs() > dc_tol {
            return false;
        }
        for (j, &w) in omegas.iter().enumerate() {
            let nv = eval_jw(&cs[..n_powers], w);
            let dv = eval_jw(&cs[n_powers..], w);
            let n2 = nv[0] * nv[0] + nv[1] * nv[1];
            let d2 = dv[0] * dv[0] + dv[1] * dv[1];
            if d2 <= 0.0 || !d2.is_finite() || !n2.is_finite() {
                return false;
            }
            if n2 < lo_sq[j] * d2 || n2 > hi_sq[j] * d2 {
                return false;
            }
        }
        true
    };

    let mut current = coeff_sum.clone();
    let mut cand = vec![0.0f64; 2 * n_powers];
    let mut dropped = vec![false; n_terms];
    let n_num_terms = terms.iter().filter(|t| t.side == 0).count();
    let n_den_terms = n_terms - n_num_terms;

    if ok_coeffs(&current) {
        let mut lo = 0usize;
        let mut hi = n_terms.saturating_sub(2);
        while lo < hi {
            let mid = (lo + hi + 1) / 2;
            cand.copy_from_slice(&current);
            for &idx in &order[..mid] {
                let t = &terms[idx];
                cand[(t.side as usize) * n_powers + t.k] -= term_val[idx];
            }
            if ok_coeffs(&cand) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        let mut num_left = n_num_terms;
        let mut den_left = n_den_terms;
        if lo > 0 {
            let mut n_drop = 0usize;
            let mut d_drop = 0usize;
            for &idx in &order[..lo] {
                if terms[idx].side == 0 {
                    n_drop += 1;
                } else {
                    d_drop += 1;
                }
            }
            if n_drop < num_left && d_drop < den_left {
                for &idx in &order[..lo] {
                    let t = &terms[idx];
                    current[(t.side as usize) * n_powers + t.k] -= term_val[idx];
                    dropped[idx] = true;
                }
                num_left -= n_drop;
                den_left -= d_drop;
            } else {
                lo = 0;
            }
        }
        for &idx in &order[lo..] {
            if scores[idx] >= 0.5 {
                continue;
            }
            let t = &terms[idx];
            if (t.side == 0 && num_left <= 1) || (t.side == 1 && den_left <= 1) {
                continue;
            }
            cand.copy_from_slice(&current);
            cand[(t.side as usize) * n_powers + t.k] -= term_val[idx];
            if ok_coeffs(&cand) {
                current.copy_from_slice(&cand);
                dropped[idx] = true;
                if t.side == 0 {
                    num_left -= 1;
                } else {
                    den_left -= 1;
                }
            }
        }
    }

    let s_expr = work_arena.intern_sym(RegionKind::Base, s_sym);
    let mut num_parts_flat: Vec<(FlatMonomial, u16)> = Vec::with_capacity(n_num_terms);
    let mut den_parts_flat: Vec<(FlatMonomial, u16)> = Vec::with_capacity(n_den_terms);
    let mut num_mon_buckets: Vec<Vec<FlatMonomial>> = vec![Vec::new(); n_num_powers];
    let mut den_mon_buckets: Vec<Vec<FlatMonomial>> = vec![Vec::new(); n_den_powers];
    let mut dropped_indices = Vec::new();
    for (i, t) in terms.iter().enumerate() {
        if dropped[i] {
            dropped_indices.push(i);
        } else {
            if t.side == 0 {
                num_mon_buckets[t.k].push(t.mon);
                num_parts_flat.push((t.mon, t.k as u16));
            } else {
                den_mon_buckets[t.k].push(t.mon);
                den_parts_flat.push((t.mon, t.k as u16));
            }
        }
    }
    let mut drops = Vec::new();
    if !dropped_indices.is_empty() {
        dropped_indices.sort_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let show = dropped_indices.len().min(4);
        for &i in &dropped_indices[..show] {
            let d_expr = materialize_monomial(work_arena, &terms[i].mon);
            drops.push(DroppedTerm {
                description: zym_syntax::format_infix(work_arena, d_expr),
                stage: DropStage::SagTerm,
                estimated_impact: scores[i],
            });
        }
        if dropped_indices.len() > show {
            drops.push(DroppedTerm {
                description: format!("... and {} smaller SAG terms", dropped_indices.len() - show),
                stage: DropStage::SagTerm,
                estimated_impact: scores[dropped_indices[show]],
            });
        }
    }
    while num_mon_buckets.len() > 1 && num_mon_buckets.last().is_some_and(Vec::is_empty) {
        num_mon_buckets.pop();
    }
    while den_mon_buckets.len() > 1 && den_mon_buckets.last().is_some_and(Vec::is_empty) {
        den_mon_buckets.pop();
    }
    let (out_n, out_d) =
        cancel_common_flat_monomials(work_arena, s_expr, &num_parts_flat, &den_parts_flat);
    let res = if out_d == ExprId::ONE {
        out_n
    } else {
        let inv = work_arena.pow(
            RegionKind::Base,
            out_d,
            work_arena.int(RegionKind::Base, -1),
        );
        work_arena.mul(RegionKind::Base, &[out_n, inv])
    };
    let mut eval_grid = Vec::with_capacity(m);
    for &w in omegas {
        let nv = eval_jw(&current[..n_powers], w);
        let dv = eval_jw(&current[n_powers..], w);
        eval_grid.push(c_div(nv, dv));
    }
    Ok(TransferSagResult {
        expr: res,
        num_coeffs_asc: Vec::new(),
        den_coeffs_asc: Vec::new(),
        num_buckets: Vec::new(),
        den_buckets: Vec::new(),
        num_mon_buckets,
        den_mon_buckets,
        eval_grid,
        drops,
    })
}
