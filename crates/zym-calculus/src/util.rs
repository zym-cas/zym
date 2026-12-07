//! Shared expression helpers: region resolution, exact value extraction,
//! fresh internal symbols and single-symbol / single-node substitution.
//!
//! Every traversal uses an explicit heap stack and a flat memo; the DAG is
//! never walked recursively.

use hashbrown::HashMap;
use zym_core::{Arena, BigArena, Coeff8, ConstId, ExprId, Op, RegionKind, SymbolId};

/// Region that owns `id`.
#[inline(always)]
pub(crate) fn region_of(id: ExprId) -> RegionKind {
    if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

/// Big-value arena that owns the coefficients of `id`.
#[inline(always)]
pub(crate) fn big_of<'a>(arena: &'a Arena, id: ExprId) -> &'a BigArena {
    arena.big_for(region_of(id))
}

/// Exact numeric leaf value as `(numerator, denominator)`.
#[inline]
pub(crate) fn rational(arena: &Arena, id: ExprId) -> Option<(i128, i128)> {
    zym_rules::engine::expr_rational(arena, id)
}

/// Integer leaf value when it fits `i64`.
pub(crate) fn int_value(arena: &Arena, id: ExprId) -> Option<i64> {
    let (n, d) = rational(arena, id)?;
    if d == 1 {
        i64::try_from(n).ok()
    } else {
        None
    }
}

/// Cheap structural zero test (no rewriting).
#[inline]
pub(crate) fn is_numeric_zero(arena: &Arena, id: ExprId) -> bool {
    if id == ExprId::ZERO || arena.op(id) == Op::Zero {
        return true;
    }
    match arena.coeff_of(id) {
        Some(c) => c.is_zero(big_of(arena, id)),
        None => false,
    }
}

/// Numeric one test.
#[inline]
pub(crate) fn is_numeric_one(arena: &Arena, id: ExprId) -> bool {
    if id == ExprId::ONE {
        return true;
    }
    match arena.coeff_of(id) {
        Some(c) => c.is_one(big_of(arena, id)),
        None => false,
    }
}

/// Zero test that also runs the fast simplifier, so a coefficient whose terms
/// cancel symbolically (`sin(1) - sin(1)`, `exp(1)/exp(1) - 1`) is recognised.
pub(crate) fn is_zero(arena: &Arena, id: ExprId) -> bool {
    if is_numeric_zero(arena, id) {
        return true;
    }
    zym_rules::simplify_fast(arena, id) == ExprId::ZERO
}

/// One test that also runs the fast simplifier.
pub(crate) fn is_one(arena: &Arena, id: ExprId) -> bool {
    if is_numeric_one(arena, id) {
        return true;
    }
    zym_rules::simplify_fast(arena, id) == ExprId::ONE
}

/// `NaN` sentinel (the canonical result of an indeterminate numeric fold).
pub(crate) fn is_nan(arena: &Arena, id: ExprId) -> bool {
    arena.const_id(id) == Some(ConstId::NaN)
}

/// `+1` for `+oo`, `-1` for `-oo`.
pub(crate) fn infinity_sign(arena: &Arena, id: ExprId) -> Option<i8> {
    match arena.const_id(id)? {
        ConstId::Infinity => Some(1),
        ConstId::NegInfinity => Some(-1),
        _ => None,
    }
}

/// True when `expr` contains no occurrence of `var`.
pub(crate) fn free_of(arena: &Arena, expr: ExprId, var: SymbolId) -> bool {
    !zym_rules::depends_on(arena, expr, var)
}

/// Number of deterministic helper names probed per stem.
///
/// A handful is enough for nested rewriting: an expression only forces the
/// next index when it already contains the candidate symbol.
const SYMBOL_POOL: u32 = 64;

/// Returns a helper symbol derived from `stem` that does **not** occur free in
/// any of `avoid`.
///
/// The names come from a small fixed pool (`{stem}_0`, `{stem}_1`, ...), so
/// repeated `limit` / `series` calls on the same expression reuse the exact
/// same `SymbolId` instead of appending a new row to the (never reclaimed)
/// symbol table. Callers pass the expression they are about to rewrite; the
/// pool grows to the next index only when the candidate is already present,
/// which keeps nested rewrites capture-free.
pub(crate) fn fresh_symbol(arena: &Arena, stem: &str, avoid: &[ExprId]) -> SymbolId {
    for i in 0..SYMBOL_POOL {
        let name = format!("{stem}_{i}");
        match arena.symbols.lookup(&name) {
            Some(id) => {
                if avoid.iter().all(|&e| free_of(arena, e, id)) {
                    return id;
                }
            }
            // A name absent from the table cannot occur in any expression
            // owned by this arena, so the candidate is safe to intern.
            None => return arena.symbol(&name),
        }
    }
    // Pathological input that mentions every pooled name. Derive the fallback
    // from the expression content so repeated calls still share one symbol.
    let hash = avoid.iter().fold(0u64, |acc, &e| {
        acc.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ arena.meta(e).hash64
    });
    arena.symbol(&format!("{stem}#{hash:016x}"))
}

/// Real-domain radical normalisation used inside the integrator.
///
/// * `sqrt(1/u)` -> `1/sqrt(u)`;
/// * `sqrt(N/D)` -> `sqrt(N)/sqrt(D)`;
/// * `sqrt(q)^n` -> `q^((n-1)/2) * sqrt(q)` (or `q^(n/2)` for even `n`).
///
/// These identities hold on the real domain where the original radical is
/// defined. They are deliberately local to integration/verification: the
/// global simplifier keeps its conservative branch-cut behaviour.
pub(crate) fn normalize_radicals(arena: &Arena, expr: ExprId) -> ExprId {
    let k = RegionKind::Base;
    let mut out = expr;
    for _ in 0..3 {
        let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
        let mut stack: Vec<(ExprId, usize)> = vec![(out, 0)];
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
            let next_node = normalize_radical_node(arena, node, &kids);
            memo.insert(id, next_node);
        }
        let next = memo.get(&out).copied().unwrap_or(out);
        if next == out {
            break;
        }
        out = next;
    }
    out
}

/// Combines `q^n * sqrt(q)^m` into `sqrt(q)^(2n+m)` inside a product.
fn normalize_radical_product(arena: &Arena, factors: &[ExprId]) -> ExprId {
    let k = RegionKind::Base;
    // Roots present in the product, keyed by their radicand expression.
    let mut roots: Vec<(ExprId, ExprId)> = Vec::new();
    for &f in factors {
        if arena.fun_kind(f) == Some(zym_core::FunKind::Sqrt) {
            let ch = arena.children_of(f);
            if ch.len() == 1 && !roots.iter().any(|&(_, r)| r == ch[0]) {
                roots.push((f, ch[0]));
            }
        } else if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2 && arena.fun_kind(ch[0]) == Some(zym_core::FunKind::Sqrt) {
                let inner = arena.children_of(ch[0]);
                if inner.len() == 1 && !roots.iter().any(|&(_, r)| r == inner[0]) {
                    roots.push((ch[0], inner[0]));
                }
            }
        }
    }
    if roots.is_empty() {
        return arena.mul(k, factors);
    }
    let mut exponents = vec![0i64; roots.len()];
    let mut rest: Vec<ExprId> = Vec::new();
    for &f in factors {
        let mut consumed = false;
        for (idx, &(root, q)) in roots.iter().enumerate() {
            if f == root {
                exponents[idx] += 1;
                consumed = true;
                break;
            }
            if arena.op(f) == Op::Pow {
                let ch = arena.children_of(f);
                if ch.len() == 2 {
                    if let Some(n) = int_value(arena, ch[1]) {
                        if ch[0] == q {
                            exponents[idx] += 2 * n;
                            consumed = true;
                            break;
                        }
                        if ch[0] == root {
                            exponents[idx] += n;
                            consumed = true;
                            break;
                        }
                    }
                }
            }
        }
        if !consumed {
            rest.push(f);
        }
    }
    for (idx, &(root, _)) in roots.iter().enumerate() {
        if exponents[idx] != 0 {
            let power = arena.pow(k, root, arena.int(k, exponents[idx]));
            rest.push(power);
        }
    }
    arena.mul(k, &rest)
}
fn normalize_radical_node(arena: &Arena, node: ExprId, kids: &[ExprId]) -> ExprId {
    let k = RegionKind::Base;
    if arena.op(node) == Op::Mul {
        return normalize_radical_product(arena, kids);
    }
    if arena.fun_kind(node) == Some(zym_core::FunKind::Sqrt) && kids.len() == 1 {
        let arg = kids[0];
        if let Some((num, den)) = split_fraction_structural(arena, arg) {
            if den != ExprId::ONE {
                let sn = arena.fun(k, zym_core::FunKind::Sqrt, &[num]);
                let sd = arena.fun(k, zym_core::FunKind::Sqrt, &[den]);
                let inv = build_pow(arena, k, sd, arena.int(k, -1));
                return arena.mul(k, &[sn, inv]);
            }
        }
        return node;
    }
    if arena.op(node) == Op::Pow && kids.len() == 2 {
        let (base, exp) = (kids[0], kids[1]);
        // `q^(n/2)` -> `sqrt(q)^n` for every half-integer exponent.
        if arena.fun_kind(base) != Some(zym_core::FunKind::Sqrt) {
            if let Some((n, d)) = rational(arena, exp) {
                if d == 2 {
                    let root = arena.fun(k, zym_core::FunKind::Sqrt, &[base]);
                    let powered = arena.pow(k, root, arena.int(k, n as i64));
                    return normalize_radical_node(arena, powered, &[root, arena.int(k, n as i64)]);
                }
            }
        }
        if arena.fun_kind(base) == Some(zym_core::FunKind::Sqrt) {
            let args = arena.children_of(base);
            if args.len() == 1 {
                if let Some(n) = int_value(arena, exp) {
                    let q = args[0];
                    if n == 1 {
                        return base;
                    }
                    if n % 2 == 0 {
                        return arena.pow(k, q, arena.int(k, n / 2));
                    }
                    // Odd powers stay as `sqrt(q)^n`: the product
                    // normaliser combines them with rational powers of `q`.
                    return node;
                }
            }
        }
        if arena.op(base) == Op::Pow {
            let inner = arena.children_of(base);
            if inner.len() == 2 && rational(arena, inner[1]) == Some((1, 2)) {
                if let Some(n) = int_value(arena, exp) {
                    let q = inner[0];
                    let root = arena.fun(k, zym_core::FunKind::Sqrt, &[q]);
                    return normalize_radical_node(
                        arena,
                        arena.pow(k, root, arena.int(k, n)),
                        &[root, arena.int(k, n)],
                    );
                }
            }
        }
    }
    node
}
/// Canonical `base^exp` in `kind`, refusing the undefined `0^non-positive`.
pub(crate) fn build_pow(arena: &Arena, kind: RegionKind, base: ExprId, exp: ExprId) -> ExprId {
    if arena.op(base) == Op::Zero {
        if let Some((n, _)) = rational(arena, exp) {
            if n <= 0 {
                return arena.const_in_region(kind, ConstId::NaN);
            }
        }
    }
    arena.pow(kind, base, exp)
}

/// Simultaneous substitution of one symbol, rebuilding changed nodes in
/// `kind`.
pub(crate) fn subs_symbol(
    arena: &Arena,
    kind: RegionKind,
    expr: ExprId,
    var: SymbolId,
    repl: ExprId,
) -> ExprId {
    if free_of(arena, expr, var) {
        return expr;
    }
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty stack").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let out = if node.op() == Op::Sym && node.payload == var.0 {
            repl
        } else if node.is_leaf() {
            id
        } else {
            let mut children_out: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut changed = false;
            for &c in children {
                let nc = memo.get(&c).copied().unwrap_or(c);
                if nc != c {
                    changed = true;
                }
                children_out.push(nc);
            }
            if changed {
                zym_rules::rebuild_node(arena, kind, id, &children_out)
            } else {
                id
            }
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Simultaneous substitution of a set of nodes (maximal subexpressions).
///
/// Replacements are built by the caller and are **not** re-scanned, which is
/// exactly the Gruntz `rewrite` contract for the mrv class.
pub(crate) fn subs_nodes(
    arena: &Arena,
    kind: RegionKind,
    expr: ExprId,
    replacements: &[(ExprId, ExprId)],
) -> ExprId {
    if replacements.is_empty() {
        return expr;
    }
    let map: HashMap<ExprId, ExprId> = replacements.iter().copied().collect();
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        if next == 0 {
            if let Some(&repl) = map.get(&id) {
                stack.pop();
                memo.insert(id, repl);
                continue;
            }
        }
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty stack").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let out = if node.is_leaf() {
            id
        } else {
            let mut children_out: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut changed = false;
            for &c in children {
                let nc = memo.get(&c).copied().unwrap_or(c);
                if nc != c {
                    changed = true;
                }
                children_out.push(nc);
            }
            if changed {
                zym_rules::rebuild_node(arena, kind, id, &children_out)
            } else {
                id
            }
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Collects the distinct maximal `exp(...)` subexpressions of `expr`.
pub(crate) fn exp_atoms(arena: &Arena, expr: ExprId) -> Vec<ExprId> {
    let mut out = Vec::new();
    let mut seen: HashMap<ExprId, ()> = HashMap::new();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        if arena.fun_kind(id) == Some(zym_core::FunKind::Exp) {
            out.push(id);
            // Do not descend into the argument: `exp(exp(x))` contributes the
            // outer atom; the inner one is a different tower level and is
            // handled by the recursive limit of the exponent.
            continue;
        }
        for &c in arena.children_of(id) {
            stack.push(c);
        }
    }
    out
}

/// Rewrites every variable power `a^b` with a non-constant exponent to
/// `exp(b*log(a))`, bottom-up. Integer exponents keep their power form.
pub(crate) fn rewrite_variable_powers(
    arena: &Arena,
    kind: RegionKind,
    expr: ExprId,
    var: SymbolId,
) -> ExprId {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
    let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
    while let Some(&(id, next)) = stack.last() {
        let children = arena.children_of(id);
        if next < children.len() {
            let c = children[next];
            stack.last_mut().expect("non-empty stack").1 += 1;
            if c != id && !memo.contains_key(&c) {
                stack.push((c, 0));
            }
            continue;
        }
        stack.pop();
        let node = arena.node(id);
        let mut children_out: Vec<ExprId> = Vec::with_capacity(children.len());
        let mut changed = false;
        for &c in children {
            let nc = memo.get(&c).copied().unwrap_or(c);
            if nc != c {
                changed = true;
            }
            children_out.push(nc);
        }
        let out = if node.op() == Op::Pow && children_out.len() == 2 {
            let base = children_out[0];
            let exp = children_out[1];
            let integer_exp = rational(arena, exp).map(|(_, d)| d == 1).unwrap_or(false);
            let relevant = !free_of(arena, base, var) || !free_of(arena, exp, var);
            if !integer_exp && relevant {
                let log = arena.fun(kind, zym_core::FunKind::Log, &[base]);
                let prod = arena.mul(kind, &[exp, log]);
                arena.fun(kind, zym_core::FunKind::Exp, &[prod])
            } else if changed {
                zym_rules::rebuild_node(arena, kind, id, &children_out)
            } else {
                id
            }
        } else if changed {
            zym_rules::rebuild_node(arena, kind, id, &children_out)
        } else {
            id
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Builds the canonical `num/den` rational leaf in `kind`.
pub(crate) fn build_rat(arena: &Arena, kind: RegionKind, num: i128, den: i128) -> ExprId {
    let c = if den == 1 && num >= i64::MIN as i128 && num <= i64::MAX as i128 {
        Coeff8::from_small_int_const(num as i64)
    } else {
        Coeff8::from_rat_i128(num, den, arena.big_for(kind)).expect("non-zero denominator")
    };
    arena.intern_int(kind, c)
}

/// Exact rational content of a coefficient owned by `big`.
pub(crate) fn coeff_rat(big: &BigArena, c: Coeff8) -> Option<(i128, i128)> {
    if let Some(v) = c.as_small_int() {
        return Some((v as i128, 1));
    }
    if let Some((n, d)) = c.as_small_rat() {
        return Some((n as i128, d as i128));
    }
    let v = c.to_bigval(big);
    let num = i128::try_from(&v.num).ok()?;
    let den = i128::try_from(&v.den).ok()?;
    Some((num, den))
}

/// Coefficient value of `num/den` owned by `big`.
pub(crate) fn coeff_from_rat(big: &BigArena, num: i128, den: i128) -> Option<Coeff8> {
    Coeff8::from_rat_i128(num, den, big)
}

/// Splits a rational expression into `(numerator, denominator)` without
/// expanding the denominator.
pub(crate) fn split_fraction(arena: &Arena, expr: ExprId) -> (ExprId, ExprId) {
    let combined = zym_rules::together(arena, expr);
    let mut nums: Vec<ExprId> = Vec::new();
    let mut dens: Vec<ExprId> = Vec::new();
    match arena.op(combined) {
        Op::Mul => {
            for &f in arena.children_of(combined) {
                split_factor(arena, f, &mut nums, &mut dens);
            }
        }
        _ => split_factor(arena, combined, &mut nums, &mut dens),
    }
    let num = arena.mul(RegionKind::Base, &nums);
    let den = arena.mul(RegionKind::Base, &dens);
    (num, den)
}

/// Structural `(numerator, denominator)` split for an expression that is
/// already a product of factors. Returns `None` for a top-level sum, where
/// `together` is genuinely needed.
pub(crate) fn split_fraction_structural(arena: &Arena, expr: ExprId) -> Option<(ExprId, ExprId)> {
    if arena.op(expr) == Op::Add {
        return None;
    }
    let mut nums: Vec<ExprId> = Vec::new();
    let mut dens: Vec<ExprId> = Vec::new();
    if arena.op(expr) == Op::Mul {
        for &f in arena.children_of(expr) {
            split_factor(arena, f, &mut nums, &mut dens);
        }
    } else {
        split_factor(arena, expr, &mut nums, &mut dens);
    }
    Some((
        arena.mul(RegionKind::Base, &nums),
        arena.mul(RegionKind::Base, &dens),
    ))
}

fn split_factor(arena: &Arena, f: ExprId, nums: &mut Vec<ExprId>, dens: &mut Vec<ExprId>) {
    if arena.op(f) == Op::Pow {
        let ch = arena.children_of(f);
        if ch.len() == 2 {
            if let Some(n) = int_value(arena, ch[1]) {
                if n < 0 {
                    let pos = arena.int(RegionKind::Base, -n);
                    dens.push(arena.pow(RegionKind::Base, ch[0], pos));
                    return;
                }
            }
        }
    }
    nums.push(f);
}

/// Expression-level division `a / b`.
pub(crate) fn div(arena: &Arena, kind: RegionKind, a: ExprId, b: ExprId) -> ExprId {
    let inv = build_pow(arena, kind, b, arena.int(kind, -1));
    arena.mul(kind, &[a, inv])
}

/// Normalises every product of exponentials into a single `exp(sum)`.
///
/// `exp(u) * exp(v)^-1` becomes `exp(u - v)`, so a shift ratio such as
/// `2^(k+1)/2^k` folds to the constant `2`. The rewrite is bottom-up, so
/// products nested inside sums are normalised too.
pub(crate) fn normalize_exponential_products(
    arena: &Arena,
    kind: RegionKind,
    expr: ExprId,
) -> ExprId {
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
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
        let out = if node.is_leaf() {
            id
        } else {
            let kids: Vec<ExprId> = children
                .iter()
                .map(|&c| memo.get(&c).copied().unwrap_or(c))
                .collect();
            let rebuilt = if kids == children {
                id
            } else {
                zym_rules::rebuild_node(arena, kind, id, &kids)
            };
            if arena.op(rebuilt) == Op::Mul {
                normalize_one_product(arena, kind, rebuilt)
            } else {
                rebuilt
            }
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

fn normalize_one_product(arena: &Arena, kind: RegionKind, product: ExprId) -> ExprId {
    // Flatten nested products and reciprocal products so every exponential is
    // visible as a top-level factor.
    let mut work: Vec<ExprId> = arena.children_of(product).to_vec();
    let mut flat: Vec<ExprId> = Vec::new();
    while let Some(f) = work.pop() {
        if arena.op(f) == Op::Mul {
            for &c in arena.children_of(f) {
                work.push(c);
            }
            continue;
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2
                && rational(arena, ch[1]) == Some((-1, 1))
                && arena.op(ch[0]) == Op::Mul
            {
                for &c in arena.children_of(ch[0]) {
                    work.push(arena.pow(kind, c, arena.int(kind, -1)));
                }
                continue;
            }
        }
        flat.push(f);
    }
    let mut exponents: Vec<ExprId> = Vec::new();
    let mut rest: Vec<ExprId> = Vec::new();
    for f in flat {
        if arena.fun_kind(f) == Some(zym_core::FunKind::Exp) {
            let ch = arena.children_of(f);
            if ch.len() == 1 {
                exponents.push(ch[0]);
                continue;
            }
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2
                && arena.fun_kind(ch[0]) == Some(zym_core::FunKind::Exp)
                && rational(arena, ch[1]) == Some((-1, 1))
            {
                let inner = arena.children_of(ch[0]);
                if inner.len() == 1 {
                    exponents.push(arena.neg(kind, inner[0]));
                    continue;
                }
            }
        }
        rest.push(f);
    }
    if exponents.len() < 2 {
        return product;
    }
    // Distribute negated sums (`-1*(a+b)`) so like terms in the exponent
    // cancel under the canonical `Add`.
    let total = zym_rules::expand(arena, arena.add(kind, &exponents));
    if !is_numeric_zero(arena, total) {
        if let Some(v) = exp_rational_power(arena, kind, total) {
            rest.push(v);
        } else {
            rest.push(arena.fun(kind, zym_core::FunKind::Exp, &[total]));
        }
    }
    arena.mul(kind, &rest)
}

fn integer_nth_root(x: i128, q: u32) -> Option<i128> {
    if x < 0 || q == 0 {
        return None;
    }
    if q == 1 || x < 2 {
        return Some(x);
    }
    let mut hi = 1i128;
    while hi.checked_pow(q).is_some_and(|v| v <= x) {
        hi = hi.checked_mul(2)?;
        if hi > (1i128 << 62) {
            break;
        }
    }
    let mut lo = 0i128;
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        match mid.checked_pow(q) {
            Some(v) if v <= x => lo = mid,
            _ => hi = mid,
        }
    }
    if lo.checked_pow(q) == Some(x) {
        Some(lo)
    } else if hi.checked_pow(q) == Some(x) {
        Some(hi)
    } else {
        None
    }
}

/// Folds `exp(q log r)` for rational `q` and positive rational `r` into the
/// exact power `r^q` (at least when that power is rational again). Shift
/// ratios such as `2^(k+1)/2^k = 2` cross Gosper's `(a, b, c)` reduction as
/// numeric constants only after this rewrite.
fn exp_rational_power(arena: &Arena, kind: RegionKind, total: ExprId) -> Option<ExprId> {
    let mut q = (0i128, 1i128);
    let mut base: Option<ExprId> = None;
    let terms: Vec<ExprId> = if arena.op(total) == Op::Add {
        arena.children_of(total).to_vec()
    } else {
        vec![total]
    };
    for term in terms {
        let mut coef = (1i128, 1i128);
        let mut log_arg: Option<ExprId> = None;
        let factors: Vec<ExprId> = if arena.op(term) == Op::Mul {
            arena.children_of(term).to_vec()
        } else {
            vec![term]
        };
        for f in factors {
            if arena.fun_kind(f) == Some(zym_core::FunKind::Log) {
                let ch = arena.children_of(f);
                if ch.len() != 1 || log_arg.is_some() {
                    return None;
                }
                log_arg = Some(ch[0]);
                continue;
            }
            let r = rational(arena, f)?;
            coef.0 = coef.0.checked_mul(r.0)?;
            coef.1 = coef.1.checked_mul(r.1)?;
        }
        let arg = log_arg?;
        let (rn, rd) = rational(arena, arg)?;
        if rn <= 0 || rd <= 0 {
            return None;
        }
        match base {
            None => base = Some(arg),
            Some(existing) if existing == arg => {}
            _ => return None,
        }
        q.0 =
            q.0.checked_mul(coef.1)?
                .checked_add(coef.0.checked_mul(q.1)?)?;
        q.1 = q.1.checked_mul(coef.1)?;
    }
    let base = base?;
    if q.1 == 0 {
        return None;
    }
    if q.0 == 0 {
        return Some(ExprId::ONE);
    }
    let (rn, rd) = rational(arena, base)?;
    if rn <= 0 || rd <= 0 {
        return None;
    }
    rational_power_expr(arena, kind, (rn, rd), q)
}

/// Rational product of two `(num, den)` pairs.
pub(crate) fn rat_mul_pair(x: (i128, i128), y: (i128, i128)) -> Option<(i128, i128)> {
    let n = x.0.checked_mul(y.0)?;
    let d = x.1.checked_mul(y.1)?;
    if d == 0 {
        return None;
    }
    Some(if d < 0 { (-n, -d) } else { (n, d) })
}

/// Rational sum of two `(num, den)` pairs.
pub(crate) fn rat_add_pair(x: (i128, i128), y: (i128, i128)) -> Option<(i128, i128)> {
    if x.1 == 0 || y.1 == 0 {
        return None;
    }
    let n = x.0.checked_mul(y.1)?.checked_add(y.0.checked_mul(x.1)?)?;
    let d = x.1.checked_mul(y.1)?;
    Some(if d < 0 { (-n, -d) } else { (n, d) })
}

/// Exact rational power of two `(num, den)` pairs.
pub(crate) fn rat_pow_pair(base: (i128, i128), exp: (i128, i128)) -> Option<(i128, i128)> {
    let (bn, bd) = base;
    let (pn, pd) = exp;
    if bd <= 0 || pd <= 0 {
        return None;
    }
    if pn % pd == 0 {
        let e = pn / pd;
        let p = u32::try_from(e.unsigned_abs()).ok()?;
        let n = bn.checked_pow(p)?;
        let d = bd.checked_pow(p)?;
        if d == 0 || (e < 0 && n == 0) {
            return None;
        }
        return Some(if e < 0 { (d, n) } else { (n, d) });
    }
    let q = u32::try_from(pd).ok()?;
    let root_n = integer_nth_root(bn, q)?;
    let root_d = integer_nth_root(bd, q)?;
    if root_n.checked_pow(q)? != bn || root_d.checked_pow(q)? != bd {
        return None;
    }
    if pn >= 0 {
        let p = u32::try_from(pn).ok()?;
        Some((root_n.checked_pow(p)?, root_d.checked_pow(p)?))
    } else {
        let p = u32::try_from(-pn).ok()?;
        let n = root_d.checked_pow(p)?;
        let d = root_n.checked_pow(p)?;
        if d == 0 {
            return None;
        }
        Some((n, d))
    }
}

/// Exact `base^exp` in `Q` when the rational power is rational again.
pub(crate) fn rational_power_expr(
    arena: &Arena,
    kind: RegionKind,
    base: (i128, i128),
    exp: (i128, i128),
) -> Option<ExprId> {
    let (bn, bd) = base;
    let (pn, pd) = exp;
    if bd <= 0 || pd <= 0 {
        return None;
    }
    if pn % pd == 0 {
        let e = pn / pd;
        let p = u32::try_from(e.unsigned_abs()).ok()?;
        let n = bn.checked_pow(p)?;
        let d = bd.checked_pow(p)?;
        if d == 0 || (e < 0 && n == 0) {
            return None;
        }
        return Some(if e < 0 {
            build_rat(arena, kind, d, n)
        } else {
            build_rat(arena, kind, n, d)
        });
    }
    let q = u32::try_from(pd).ok()?;
    let root_n = integer_nth_root(bn, q)?;
    let root_d = integer_nth_root(bd, q)?;
    if root_n.checked_pow(q)? != bn || root_d.checked_pow(q)? != bd {
        return None;
    }
    if pn >= 0 {
        let p = u32::try_from(pn).ok()?;
        let n = root_n.checked_pow(p)?;
        let d = root_d.checked_pow(p)?;
        Some(build_rat(arena, kind, n, d))
    } else {
        let p = u32::try_from(-pn).ok()?;
        let n = root_d.checked_pow(p)?;
        let d = root_n.checked_pow(p)?;
        if d == 0 {
            return None;
        }
        Some(build_rat(arena, kind, n, d))
    }
}

/// Bottom-up combination of equal-base powers with rational exponents, so
/// `x^(7/3)/x` becomes `x^(4/3)` before an exact zero test. This is the
/// standard principal-branch identity; it is applied only to non-numeric
/// bases, leaving rational-coefficient folding to the canonical builder.
pub(crate) fn combine_powers(arena: &Arena, expr: ExprId) -> ExprId {
    let kind = RegionKind::Base;
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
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
            zym_rules::rebuild_node(arena, kind, id, &kids)
        } else {
            id
        };
        let out = if arena.op(node) == Op::Mul {
            combine_product_powers(arena, kind, &kids)
        } else if arena.op(node) == Op::Pow && kids.len() == 2 && arena.op(kids[0]) == Op::Pow {
            let inner = arena.children_of(kids[0]);
            if inner.len() == 2 {
                if let (Some(a), Some(b)) = (rational(arena, inner[1]), rational(arena, kids[1])) {
                    let prod = rat_mul_pair(a, b);
                    if let Some(e) = prod {
                        if (e.0, e.1) != a && (e.0, e.1) != b {
                            let exp = build_rat(arena, kind, e.0, e.1);
                            Some(arena.pow(kind, inner[0], exp))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        memo.insert(id, out.unwrap_or(node));
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

fn combine_product_powers(arena: &Arena, kind: RegionKind, factors: &[ExprId]) -> Option<ExprId> {
    // Flatten nested products.
    let mut flat: Vec<ExprId> = Vec::new();
    let mut work: Vec<ExprId> = factors.to_vec();
    while let Some(f) = work.pop() {
        if arena.op(f) == Op::Mul {
            work.extend_from_slice(arena.children_of(f));
        } else {
            flat.push(f);
        }
    }
    let mut groups: Vec<(ExprId, (i128, i128), usize)> = Vec::new();
    for f in flat {
        let (base, exp, count) = if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2 && rational(arena, ch[0]).is_none() {
                match rational(arena, ch[1]) {
                    Some(e) => (ch[0], e, 1),
                    None => (f, (1, 1), 0),
                }
            } else {
                (f, (1, 1), 0)
            }
        } else {
            (f, (1, 1), 0)
        };
        if rational(arena, base).is_none() {
            if let Some(slot) = groups.iter_mut().find(|(b, _, _)| *b == base) {
                slot.1 = rat_add_pair(slot.1, exp)?;
                slot.2 += count.max(1);
                continue;
            }
        }
        groups.push((base, exp, count));
    }
    if !groups.iter().any(|(_, _, count)| *count > 1) {
        return None;
    }
    let mut out: Vec<ExprId> = Vec::with_capacity(groups.len());
    for (base, exp, _) in groups {
        if exp.0 == 0 {
            continue;
        }
        if exp == (1, 1) {
            out.push(base);
        } else {
            out.push(arena.pow(kind, base, build_rat(arena, kind, exp.0, exp.1)));
        }
    }
    Some(arena.mul(kind, &out))
}

fn pi_over(arena: &Arena, kind: RegionKind, den: i128) -> ExprId {
    let pi = arena.const_in_region(kind, zym_core::ConstId::Pi);
    let inv = build_rat(arena, kind, 1, den);
    arena.mul(kind, &[pi, inv])
}

/// Bottom-up exact folding of constant leaves that the generic canonicalizer
/// keeps symbolic: `exp(1) -> e`, `log(1) -> 0`, `sqrt(4) -> 2`,
/// `4^(1/2) -> 2`, `asin(1) -> pi/2`, and the zero/one values of the
/// elementary functions. `O(|DAG|)`, no rewriting beyond the node itself.
pub(crate) fn fold_exact_values(arena: &Arena, expr: ExprId) -> ExprId {
    let kind = RegionKind::Base;
    let mut memo: HashMap<ExprId, ExprId> = HashMap::new();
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
            zym_rules::rebuild_node(arena, kind, id, &kids)
        } else {
            id
        };
        let out = fold_exact_node(arena, kind, node, &kids).unwrap_or(node);
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Splits `q*pi` (or plain `pi`) into the rational `q`.
fn pi_multiple(arena: &Arena, arg: ExprId) -> Option<(i128, i128)> {
    if arena.const_id(arg) == Some(zym_core::ConstId::Pi) {
        return Some((1, 1));
    }
    if arena.op(arg) != Op::Mul {
        return None;
    }
    let mut q: Option<(i128, i128)> = None;
    let mut pi_seen = false;
    for &f in arena.children_of(arg) {
        if arena.const_id(f) == Some(zym_core::ConstId::Pi) {
            if pi_seen {
                return None;
            }
            pi_seen = true;
            continue;
        }
        let r = rational(arena, f)?;
        q = Some(match q {
            None => r,
            Some(prev) => rat_mul_pair(prev, r)?,
        });
    }
    if !pi_seen {
        return None;
    }
    q.or(Some((1, 1)))
}

fn trig_special_angle(
    arena: &Arena,
    kind: RegionKind,
    fk: zym_core::FunKind,
    q: (i128, i128),
) -> Option<ExprId> {
    // Reduce modulo 2 pi into [0, 2).
    let two = (2i128.checked_mul(q.1)?, q.1);
    let mut num = q.0 % two.0;
    if num < 0 {
        num += two.0;
    }
    if num < 0 || num >= two.0 {
        return None;
    }
    // sin on [0, 2): use symmetry around pi/2 and pi.
    let sin_small = |num: i128, den: i128| -> Option<ExprId> {
        let half = den / 2;
        if num == 0 {
            return Some(ExprId::ZERO);
        }
        if num == half {
            return Some(ExprId::ONE);
        }
        let (mirror, sign) = if num > half {
            (den - num, 1i8)
        } else {
            (num, 1i8)
        };
        let val = if mirror * 6 == den {
            build_rat(arena, kind, 1, 2)
        } else if mirror * 4 == den {
            let s = arena.fun(kind, zym_core::FunKind::Sqrt, &[arena.int(kind, 2)]);
            arena.mul(kind, &[s, build_rat(arena, kind, 1, 2)])
        } else if mirror * 3 == den {
            let s = arena.fun(kind, zym_core::FunKind::Sqrt, &[arena.int(kind, 3)]);
            arena.mul(kind, &[s, build_rat(arena, kind, 1, 2)])
        } else if mirror == 0 {
            ExprId::ZERO
        } else {
            return None;
        };
        Some(if sign < 0 { arena.neg(kind, val) } else { val })
    };
    // sin(q) for q in [0,2).
    let sin_q = |num: i128, den: i128| -> Option<ExprId> {
        if num <= den {
            sin_small(num, den)
        } else {
            let v = sin_small(num - den, den)?;
            Some(arena.neg(kind, v))
        }
    };
    match fk {
        zym_core::FunKind::Sin => sin_q(num, q.1),
        zym_core::FunKind::Cos => {
            // cos(q) = sin(q + 1/2), with an exact common denominator.
            let d2 = q.1.checked_mul(2)?;
            let n2 = num.checked_mul(2)?.checked_add(q.1)? % (2 * d2);
            sin_q(n2, d2)
        }
        zym_core::FunKind::Tan => {
            let s = sin_q(num, q.1)?;
            let d2 = q.1.checked_mul(2)?;
            let n2 = num.checked_mul(2)?.checked_add(q.1)? % (2 * d2);
            let c = sin_q(n2, d2)?;
            if is_numeric_zero(arena, c) {
                return None;
            }
            Some(div(arena, kind, s, c))
        }
        _ => None,
    }
}

fn fold_exact_node(
    arena: &Arena,
    kind: RegionKind,
    node: ExprId,
    kids: &[ExprId],
) -> Option<ExprId> {
    if arena.op(node) == Op::Pow && kids.len() == 2 {
        let base = rational(arena, kids[0])?;
        let exp = rational(arena, kids[1])?;
        return rational_power_expr(arena, kind, base, exp);
    }
    let fk = arena.fun_kind(node)?;
    let arg = kids.first().copied();
    let zero_arg = arg.is_some_and(|a| is_numeric_zero(arena, a));
    let one_arg = arg.is_some_and(|a| is_numeric_one(arena, a));
    match fk {
        zym_core::FunKind::Exp => {
            if zero_arg {
                Some(ExprId::ONE)
            } else if one_arg {
                Some(arena.const_in_region(kind, zym_core::ConstId::E))
            } else {
                None
            }
        }
        zym_core::FunKind::Log => {
            if one_arg {
                Some(ExprId::ZERO)
            } else if arg.is_some_and(|a| arena.const_id(a) == Some(zym_core::ConstId::E)) {
                Some(ExprId::ONE)
            } else {
                None
            }
        }
        zym_core::FunKind::Sqrt => {
            let r = rational(arena, arg?)?;
            if r.0 < 0 {
                return None;
            }
            rational_power_expr(arena, kind, r, (1, 2))
        }
        zym_core::FunKind::Sin
        | zym_core::FunKind::Cos
        | zym_core::FunKind::Tan
        | zym_core::FunKind::Sinh
        | zym_core::FunKind::Tanh
        | zym_core::FunKind::Asin
        | zym_core::FunKind::Atan => {
            if zero_arg {
                return Some(match fk {
                    zym_core::FunKind::Cos | zym_core::FunKind::Cosh => ExprId::ONE,
                    _ => ExprId::ZERO,
                });
            }
            if matches!(
                fk,
                zym_core::FunKind::Sin | zym_core::FunKind::Cos | zym_core::FunKind::Tan
            ) {
                if let Some(q) = pi_multiple(arena, arg?) {
                    if let Some(v) = trig_special_angle(arena, kind, fk, q) {
                        return Some(v);
                    }
                }
                return None;
            }
            let r = rational(arena, arg?)?;
            match fk {
                zym_core::FunKind::Asin => {
                    if r == (1, 1) {
                        Some(pi_over(arena, kind, 2))
                    } else if r == (-1, 1) {
                        Some(arena.neg(kind, pi_over(arena, kind, 2)))
                    } else {
                        None
                    }
                }
                zym_core::FunKind::Atan => {
                    if r == (1, 1) {
                        Some(pi_over(arena, kind, 4))
                    } else if r == (-1, 1) {
                        Some(arena.neg(kind, pi_over(arena, kind, 4)))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        zym_core::FunKind::Cosh => {
            if zero_arg {
                Some(ExprId::ONE)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Dense coefficients in `var` when `expr` is a polynomial whose coefficients
/// are free of `var` (they may contain other symbols).
pub(crate) fn poly_coeffs(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<Vec<ExprId>> {
    // Reject non-polynomial shapes before the expensive expansion: a rational
    // function or a transcendental integrand should fall through to the
    // rational/parts engines immediately.
    if !poly_shape(arena, expr, var) {
        return None;
    }
    let expanded = zym_rules::expand(arena, expr);
    let terms: Vec<ExprId> = if arena.op(expanded) == Op::Add {
        arena.children_of(expanded).to_vec()
    } else {
        vec![expanded]
    };
    let mut coeffs: Vec<ExprId> = Vec::new();
    for term in terms {
        let (deg, coeff) = term_degree(arena, term, var, var_expr)?;
        if coeffs.len() <= deg {
            coeffs.resize(deg + 1, ExprId::ZERO);
        }
        coeffs[deg] = arena.add(RegionKind::Base, &[coeffs[deg], coeff]);
    }
    while coeffs.len() > 1 && is_zero(arena, *coeffs.last().expect("non-empty")) {
        coeffs.pop();
    }
    if coeffs.is_empty() || (coeffs.len() == 1 && is_zero(arena, coeffs[0])) {
        return Some(Vec::new());
    }
    Some(coeffs)
}

/// Cheap structural test: can `expr` be a polynomial in `var` after
/// expansion? Free-of-`var` subtrees are coefficient leaves; negative or
/// non-integer exponents and variable-dependent functions are rejected.
fn poly_shape(arena: &Arena, expr: ExprId, var: SymbolId) -> bool {
    if free_of(arena, expr, var) {
        return true;
    }
    match arena.op(expr) {
        Op::Sym => true,
        Op::Add | Op::Mul => arena
            .children_of(expr)
            .iter()
            .all(|&c| poly_shape(arena, c, var)),
        Op::Pow => {
            let ch = arena.children_of(expr);
            ch.len() == 2
                && free_of(arena, ch[1], var)
                && int_value(arena, ch[1]).is_some_and(|n| n >= 0)
                && poly_shape(arena, ch[0], var)
        }
        _ => false,
    }
}

fn term_degree(
    arena: &Arena,
    term: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<(usize, ExprId)> {
    if free_of(arena, term, var) {
        return Some((0, term));
    }
    match arena.op(term) {
        Op::Sym if term == var_expr => Some((1, ExprId::ONE)),
        Op::Pow => {
            let ch = arena.children_of(term);
            if ch.len() == 2 && ch[0] == var_expr {
                let n = int_value(arena, ch[1])?;
                if (0..=4096).contains(&n) {
                    Some((n as usize, ExprId::ONE))
                } else {
                    None
                }
            } else {
                None
            }
        }
        Op::Mul => {
            let mut deg = 0usize;
            let mut coeffs: Vec<ExprId> = Vec::new();
            for &f in arena.children_of(term) {
                let (d, c) = term_degree(arena, f, var, var_expr)?;
                deg = deg.checked_add(d)?;
                if !is_numeric_one(arena, c) {
                    coeffs.push(c);
                }
            }
            Some((deg, arena.mul(RegionKind::Base, &coeffs)))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_symbols_reuse_a_stable_pool() {
        let arena = Arena::new(1);
        let var = arena.symbol("x");
        let x = arena.intern_sym(RegionKind::Base, var);

        let first = fresh_symbol(&arena, "__zym_t", &[x]);
        let before = arena.symbols.len();
        for _ in 0..1000 {
            assert_eq!(fresh_symbol(&arena, "__zym_t", &[x]), first);
        }
        assert_eq!(arena.symbols.len(), before, "pool must not grow");

        // A candidate already present in the expression forces the next index,
        // so a nested rewrite cannot capture the outer helper.
        let t0 = arena.intern_sym(RegionKind::Base, first);
        let second = fresh_symbol(&arena, "__zym_t", &[t0]);
        assert_ne!(second, first);
        assert_eq!(fresh_symbol(&arena, "__zym_t", &[x]), first);
    }
}
