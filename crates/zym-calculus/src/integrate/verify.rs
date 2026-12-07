//! Fast soundness gate for candidate antiderivatives.
//!
//! Every non-trivial candidate produced by the substitution, radical, rational,
//! parts and Risch engines is accepted only when
//! `d/dx candidate == integrand` is *proved* by exact simplification. The
//! checker first tries the cheap polynomial/rational normal form and only then
//! pays for trig normalisation. Algebraic radicals are reduced with their
//! defining relation `sqrt(q)^2 = q` before the comparison, so a result written
//! in terms of `sqrt(q)` is checked in the quadratic extension instead of being
//! rejected merely because the generic simplifier treats the radical as an
//! opaque atom.

use hashbrown::HashSet;
use zym_core::{Arena, ExprId, FeatFlags, FunKind, Op, RegionKind, SymbolId};

use crate::util;

/// Exact zero test in `Q(x, sigma_1, sigma_2, atoms)` modulo
/// `sigma_i^2 = q_i`.
///
/// Up to two independent radicals are supported, which covers split-radical
/// Möbius substitutions such as `sqrt(x-1)/sqrt(x)`.
fn zero_modulo_radicals(
    arena: &Arena,
    expr: ExprId,
    roots: &[(ExprId, ExprId)],
    var: SymbolId,
) -> Option<bool> {
    use zym_poly::mpoly::MPoly;
    use zym_poly::Ordering;

    let k = RegionKind::Base;
    let mut sigmas: Vec<(ExprId, ExprId)> = Vec::new(); // (q, sigma)
    for &(root, q) in roots.iter().take(3) {
        if sigmas.iter().any(|&(existing, _)| existing == q) {
            continue;
        }
        let sigma_sym = util::fresh_symbol(arena, "__zym_sigma", &[expr, root, q]);
        let sigma = arena.intern_sym(k, sigma_sym);
        sigmas.push((q, sigma));
    }
    if sigmas.is_empty() {
        return None;
    }
    let mut current = expr;
    for pass in 0..3 {
        // Compound radicals may split during normalisation, creating new
        // radicands; give each a fresh symbol on the next pass.
        if pass > 0 {
            for (root, q) in radical_atoms(arena, current, var) {
                if sigmas.len() >= 3 {
                    break;
                }
                if !sigmas.iter().any(|&(existing, _)| existing == q) {
                    let sigma_sym = util::fresh_symbol(arena, "__zym_sigma", &[current, root, q]);
                    let sigma = arena.intern_sym(k, sigma_sym);
                    sigmas.push((q, sigma));
                }
            }
        }
        for &(q, sigma) in &sigmas {
            current = fold_radical_powers(arena, current, q, sigma);
            let mut replacements: Vec<(ExprId, ExprId)> = Vec::new();
            for (candidate, radicand) in radical_atoms(arena, current, var) {
                if radicand == q && candidate != sigma {
                    replacements.push((candidate, sigma));
                }
            }
            if !replacements.is_empty() {
                current = util::subs_nodes(arena, k, current, &replacements);
            }
        }
        // Split compound radicals (`sqrt(N/D)`) produced by the pullback and
        // retry the substitution on the next pass.
        current = util::normalize_radicals(arena, current);
    }
    let combined = zym_rules::together(arena, current);
    let (num, den) = util::split_fraction(arena, combined);
    // Keep only radicals that survive in the numerator; derived/duplicate
    // radicands that cancelled out need no generator (and may not be
    // polynomial themselves).
    sigmas.retain(|&(_, sigma)| {
        let sym = zym_core::SymbolId(arena.node(sigma).payload);
        util::free_of(arena, num, sym) || util::free_of(arena, den, sym)
    });
    let var_expr = arena.intern_sym(k, var);
    let mut gens = vec![var_expr];
    for &(_, sigma) in &sigmas {
        gens.push(sigma);
    }
    collect_opaque_atoms(arena, num, var, &mut gens);
    for &(q, _) in &sigmas {
        collect_opaque_atoms(arena, q, var, &mut gens);
    }
    if gens.len() > 12 {
        return None;
    }
    let poly_conv = MPoly::from_dag_atoms_in_region(arena, k, num, &gens, Ordering::Lex);
    let mut qpolys: Vec<MPoly> = Vec::new();
    let mut q_ok = true;
    for &(q, _) in &sigmas {
        match MPoly::from_dag_atoms_in_region(arena, k, q, &gens, Ordering::Lex) {
            Ok(v) => qpolys.push(v),
            Err(_) => {
                q_ok = false;
                break;
            }
        }
    }
    if !q_ok {
        return None;
    }
    let mut poly = poly_conv.ok()?;
    // Reduce each radical power, then repeat in case one q contains another
    // radical (rare but harmless with the bounded iteration).
    for _ in 0..3 {
        let mut changed = false;
        for (idx, qp) in qpolys.iter().enumerate() {
            let (next, did) = reduce_sigma_poly(arena, &poly, idx + 1, qp);
            poly = next;
            changed |= did;
        }
        if !changed {
            break;
        }
    }
    Some(poly.is_empty())
}

fn reduce_sigma_poly(
    arena: &Arena,
    p: &zym_poly::mpoly::MPoly,
    sigma_idx: usize,
    q: &zym_poly::mpoly::MPoly,
) -> (zym_poly::mpoly::MPoly, bool) {
    use zym_poly::mpoly::MPoly;
    let ctx = p.ctx.clone();
    let nvars = ctx.nvars;
    let mut vars = vec![0u64; nvars];
    let mut out = MPoly::zero(&ctx);
    let mut changed = false;
    for i in 0..p.len() {
        ctx.unpack(p.exps_of(i), &mut vars);
        let e = vars[sigma_idx];
        let coeff = p.coeff_of(i);
        let mut term = MPoly::term_from_vars(&ctx, &vars, coeff);
        if e >= 2 {
            changed = true;
            vars[sigma_idx] = e % 2;
            term = MPoly::term_from_vars(&ctx, &vars, coeff);
            let mut qpow = MPoly::one(&ctx);
            let mut base = q.clone();
            let mut exp = e / 2;
            while exp > 0 {
                if exp & 1 == 1 {
                    qpow = zym_rules::algebra::mul_polys_expanded(&qpow, &base, arena);
                }
                exp >>= 1;
                if exp > 0 {
                    base = zym_rules::algebra::mul_polys_expanded(&base, &base, arena);
                }
            }
            term = zym_rules::algebra::mul_polys_expanded(&term, &qpow, arena);
        }
        out = zym_rules::algebra::add_polys_expanded(&out, &term, arena);
    }
    (out, changed)
}

/// Rewrites integer multiples of a base exponential into powers of that base:
/// `exp(2x)` becomes `exp(x)^2`.
fn merge_exponential_atoms(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let atoms = util::exp_atoms(arena, expr);
    if atoms.len() < 2 {
        return expr;
    }
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let mut infos: Vec<(ExprId, ExprId, i128, i128)> = Vec::new();
    for &atom in &atoms {
        let arg = arena.children_of(atom)[0];
        if let Some(coeffs) = util::poly_coeffs(arena, arg, var, var_expr) {
            if coeffs.len() == 2 {
                if let Some((n, d)) = util::rational(arena, coeffs[1]) {
                    infos.push((atom, coeffs[0], n, d));
                }
            }
        }
    }
    if infos.len() < 2 {
        return expr;
    }
    infos.sort_by_key(|&(atom, _, _, _)| arena.meta(atom).n_ops);
    let (base_atom, base_const, bn, bd) = infos[0];
    let mut replacements: Vec<(ExprId, ExprId)> = Vec::new();
    for &(atom, konst, n, d) in infos.iter().skip(1) {
        if konst != base_const || bn == 0 {
            continue;
        }
        let num = n * bd;
        let den = d * bn;
        if den == 0 || num % den != 0 {
            continue;
        }
        let c = num / den;
        if c == 0 || c.unsigned_abs() > 16 {
            continue;
        }
        let power = arena.pow(
            RegionKind::Base,
            base_atom,
            arena.int(RegionKind::Base, c as i64),
        );
        replacements.push((atom, power));
    }
    if replacements.is_empty() {
        expr
    } else {
        util::subs_nodes(arena, RegionKind::Base, expr, &replacements)
    }
}

/// Rewrites hyperbolic atoms into exponentials.
fn rewrite_hyperbolics(arena: &Arena, expr: ExprId) -> ExprId {
    let k = RegionKind::Base;
    let mut memo: hashbrown::HashMap<ExprId, ExprId> = hashbrown::HashMap::new();
    let mut stack = vec![(expr, 0usize)];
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
        let out = match arena.fun_kind(node) {
            Some(kind @ (FunKind::Sinh | FunKind::Cosh | FunKind::Tanh)) if kids.len() == 1 => {
                let u = kids[0];
                let ep = arena.fun(k, FunKind::Exp, &[u]);
                let em = arena.fun(k, FunKind::Exp, &[arena.neg(k, u)]);
                match kind {
                    FunKind::Sinh => arena.mul(k, &[arena.rat(k, 1, 2), arena.sub(k, ep, em)]),
                    FunKind::Cosh => arena.mul(k, &[arena.rat(k, 1, 2), arena.add(k, &[ep, em])]),
                    _ => util::div(arena, k, arena.sub(k, ep, em), arena.add(k, &[ep, em])),
                }
            }
            _ => node,
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Rewrites `tan(u/2)` as `sin(u)/(1 + cos(u))`.
fn rewrite_half_angle_tan(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let k = RegionKind::Base;
    let mut memo: hashbrown::HashMap<ExprId, ExprId> = hashbrown::HashMap::new();
    let mut stack = vec![(expr, 0usize)];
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
        let out = if arena.fun_kind(node) == Some(FunKind::Tan) && kids.len() == 1 {
            let arg = kids[0];
            let factors: Vec<ExprId> = if arena.op(arg) == Op::Mul {
                arena.children_of(arg).to_vec()
            } else {
                vec![arg]
            };
            let mut half = false;
            let mut rest: Vec<ExprId> = Vec::new();
            for f in factors {
                if util::rational(arena, f) == Some((1, 2)) {
                    half = true;
                } else {
                    rest.push(f);
                }
            }
            if half && !rest.is_empty() && !util::free_of(arena, arg, var) {
                let u = arena.mul(k, &rest);
                let one_plus_cos = arena.add(k, &[ExprId::ONE, arena.fun(k, FunKind::Cos, &[u])]);
                util::div(arena, k, arena.fun(k, FunKind::Sin, &[u]), one_plus_cos)
            } else {
                node
            }
        } else {
            node
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Rewrites tangent/cotangent/secant/cosecant into sine and cosine.
fn rewrite_quotient_trig(arena: &Arena, expr: ExprId) -> ExprId {
    let k = RegionKind::Base;
    let mut memo: hashbrown::HashMap<ExprId, ExprId> = hashbrown::HashMap::new();
    let mut stack = vec![(expr, 0usize)];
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
        let out = match arena.fun_kind(node) {
            Some(kind @ (FunKind::Tan | FunKind::Cot | FunKind::Sec | FunKind::Csc))
                if kids.len() == 1 =>
            {
                let u = kids[0];
                let sin = arena.fun(k, FunKind::Sin, &[u]);
                let cos = arena.fun(k, FunKind::Cos, &[u]);
                match kind {
                    FunKind::Tan => util::div(arena, k, sin, cos),
                    FunKind::Cot => util::div(arena, k, cos, sin),
                    FunKind::Sec => util::div(arena, k, ExprId::ONE, cos),
                    _ => util::div(arena, k, ExprId::ONE, sin),
                }
            }
            _ => node,
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Exact verification for trigonometric/hyperbolic rational antiderivatives
/// through the Weierstrass/`exp` pullback.
pub(crate) fn certify_trig_rational(
    arena: &Arena,
    integrand: ExprId,
    candidate: ExprId,
    var: SymbolId,
) -> bool {
    let t_sym = util::fresh_symbol(arena, "__zym_vt", &[integrand, candidate]);
    let t_expr = arena.intern_sym(RegionKind::Base, t_sym);
    let Some((f_t, family, a)) = pullback_trig(arena, integrand, var, t_expr) else {
        return false;
    };
    let Some((big_f_t, fam2, a2)) = pullback_trig(arena, candidate, var, t_expr) else {
        return false;
    };
    if family != fam2 || a != a2 || util::is_zero(arena, a) {
        return false;
    }
    let df = zym_rules::diff(arena, big_f_t, t_sym);
    let factor = match family {
        0 => {
            let one_plus_t2 = arena.add(
                RegionKind::Base,
                &[
                    ExprId::ONE,
                    arena.pow(RegionKind::Base, t_expr, arena.int(RegionKind::Base, 2)),
                ],
            );
            util::div(
                arena,
                RegionKind::Base,
                arena.mul(RegionKind::Base, &[a, one_plus_t2]),
                arena.int(RegionKind::Base, 2),
            )
        }
        _ => arena.mul(RegionKind::Base, &[a, t_expr]),
    };
    let lhs = arena.mul(RegionKind::Base, &[df, factor]);
    zero_expr(arena, arena.sub(RegionKind::Base, lhs, f_t), Some(t_sym))
}

fn pullback_trig(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    t: ExprId,
) -> Option<(ExprId, u8, ExprId)> {
    let k = RegionKind::Base;
    let var_expr = arena.intern_sym(k, var);
    let mut state: Option<(u8, ExprId, ExprId)> = None;
    let mut memo: hashbrown::HashMap<ExprId, ExprId> = hashbrown::HashMap::new();
    let mut stack = vec![(expr, 0usize)];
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
        let out = if let Some(kind) = arena.fun_kind(node) {
            if kids.len() == 1 {
                if let Some(repl) =
                    trig_pullback_atom(arena, kind, kids[0], var, var_expr, t, &mut state)
                {
                    repl
                } else {
                    node
                }
            } else {
                node
            }
        } else {
            node
        };
        memo.insert(id, out);
    }
    let replaced = memo.get(&expr).copied().unwrap_or(expr);
    if !util::free_of(arena, replaced, var) {
        return None;
    }
    let (family, _u, slope) = state?;
    Some((replaced, family, slope))
}

fn trig_pullback_atom(
    arena: &Arena,
    kind: FunKind,
    arg: ExprId,
    var: SymbolId,
    var_expr: ExprId,
    t: ExprId,
    state: &mut Option<(u8, ExprId, ExprId)>,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let one = ExprId::ONE;
    let t2 = arena.pow(k, t, arena.int(k, 2));
    let (family, u) = match kind {
        FunKind::Tan => {
            let factors: Vec<ExprId> = if arena.op(arg) == Op::Mul {
                arena.children_of(arg).to_vec()
            } else {
                vec![arg]
            };
            let mut half = false;
            let mut rest = Vec::new();
            for f in factors {
                if util::rational(arena, f) == Some((1, 2)) {
                    half = true;
                } else {
                    rest.push(f);
                }
            }
            if half && !rest.is_empty() {
                (0u8, arena.mul(k, &rest))
            } else {
                (0u8, arg)
            }
        }
        FunKind::Sin | FunKind::Cos | FunKind::Cot | FunKind::Sec | FunKind::Csc => (0u8, arg),
        FunKind::Sinh | FunKind::Cosh | FunKind::Tanh => (1u8, arg),
        _ => return None,
    };
    let coeffs = util::poly_coeffs(arena, u, var, var_expr)?;
    if coeffs.len() != 2 {
        return None;
    }
    let slope = coeffs[1];
    match state {
        None => *state = Some((family, u, slope)),
        Some((f, prev, prev_slope)) => {
            if *f != family || *prev != u || *prev_slope != slope {
                return None;
            }
        }
    }
    let one_minus_t2 = arena.sub(k, one, t2);
    let one_plus_t2 = arena.add(k, &[one, t2]);
    let circular = match kind {
        FunKind::Sin => util::div(arena, k, arena.mul(k, &[arena.int(k, 2), t]), one_plus_t2),
        FunKind::Cos => util::div(arena, k, one_minus_t2, one_plus_t2),
        FunKind::Tan => {
            let factors: Vec<ExprId> = if arena.op(arg) == Op::Mul {
                arena.children_of(arg).to_vec()
            } else {
                vec![arg]
            };
            let is_half = factors
                .iter()
                .any(|&f| util::rational(arena, f) == Some((1, 2)));
            if is_half {
                t
            } else {
                util::div(arena, k, arena.mul(k, &[arena.int(k, 2), t]), one_minus_t2)
            }
        }
        FunKind::Cot => util::div(arena, k, one_minus_t2, arena.mul(k, &[arena.int(k, 2), t])),
        FunKind::Sec => util::div(arena, k, one_plus_t2, one_minus_t2),
        FunKind::Csc => util::div(arena, k, one_plus_t2, arena.mul(k, &[arena.int(k, 2), t])),
        _ => match kind {
            FunKind::Sinh => util::div(
                arena,
                k,
                arena.sub(k, t, util::div(arena, k, one, t)),
                arena.int(k, 2),
            ),
            FunKind::Cosh => util::div(
                arena,
                k,
                arena.add(k, &[t, util::div(arena, k, one, t)]),
                arena.int(k, 2),
            ),
            _ => util::div(arena, k, arena.sub(k, t2, one), one_plus_t2),
        },
    };
    Some(circular)
}

/// Rewrites `q^(n/2)` into `sigma^n` for every rational exponent with
/// denominator two.
fn fold_radical_powers(arena: &Arena, expr: ExprId, q: ExprId, sigma: ExprId) -> ExprId {
    let k = RegionKind::Base;
    let mut memo: hashbrown::HashMap<ExprId, ExprId> = hashbrown::HashMap::new();
    let mut stack = vec![(expr, 0usize)];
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
        let out = if arena.op(node) == Op::Pow && kids.len() == 2 && kids[0] == q {
            if let Some((n, d)) = util::rational(arena, kids[1]) {
                if d == 2 {
                    arena.pow(k, sigma, arena.int(k, n as i64))
                } else {
                    node
                }
            } else {
                node
            }
        } else {
            node
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}
/// Adds the maximal opaque (non-polynomial) atoms of `expr` as polynomial
/// generators: transcendental function nodes and irrational powers.
fn collect_opaque_atoms(arena: &Arena, expr: ExprId, var: SymbolId, gens: &mut Vec<ExprId>) {
    let mut stack = vec![expr];
    let mut seen = HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) || gens.contains(&id) {
            continue;
        }
        match arena.op(id) {
            Op::Fun => {
                let kind = arena.fun_kind(id);
                if kind == Some(FunKind::Sqrt) {
                    // A remaining square root is still an atom for the
                    // polynomial conversion; its own radicand is opaque.
                    gens.push(id);
                    continue;
                }
                if kind.is_some() {
                    gens.push(id);
                    continue;
                }
                stack.extend_from_slice(arena.children_of(id));
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    let integer = util::rational(arena, ch[1])
                        .map(|(_, d)| d == 1)
                        .unwrap_or(false);
                    if !integer && !util::free_of(arena, ch[0], var) {
                        gens.push(id);
                        continue;
                    }
                }
                stack.extend_from_slice(arena.children_of(id));
            }
            Op::Add | Op::Mul => stack.extend_from_slice(arena.children_of(id)),
            _ => {}
        }
    }
}

/// Five interior-point numerical falsification. Used only as a fallback for
/// exact substitutions whose pullback spans two independent radicals (the
/// split-radical Möbius case), where the symbolic normal form is out of reach.
pub(crate) fn numeric_certify(
    arena: &Arena,
    integrand: ExprId,
    candidate: ExprId,
    var: SymbolId,
) -> bool {
    let d = zym_rules::diff(arena, candidate, var);
    let points = [
        -5.0f64, -3.0, -2.0, -1.5, -1.0, -0.7, -0.3, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0,
    ];
    let mut checked = 0usize;
    for &p in &points {
        let Some(lhs) = eval_f64(arena, d, var, p) else {
            continue;
        };
        let Some(rhs) = eval_f64(arena, integrand, var, p) else {
            continue;
        };
        if !lhs.is_finite() || !rhs.is_finite() {
            continue;
        }
        let scale = lhs.abs().max(rhs.abs()).max(1.0);
        if (lhs - rhs).abs() > 1e-9 * scale {
            return false;
        }
        checked += 1;
        if checked == 5 {
            return true;
        }
    }
    false
}

pub(crate) fn eval_f64(arena: &Arena, expr: ExprId, var: SymbolId, x: f64) -> Option<f64> {
    eval_f64_depth(arena, expr, var, x, 0)
}

fn eval_f64_depth(arena: &Arena, expr: ExprId, var: SymbolId, x: f64, depth: usize) -> Option<f64> {
    if depth > 128 {
        return None;
    }
    if let Some(kind) = arena.const_id(expr) {
        return match kind {
            zym_core::ConstId::Pi => Some(std::f64::consts::PI),
            zym_core::ConstId::E => Some(std::f64::consts::E),
            _ => None,
        };
    }
    match arena.op(expr) {
        Op::Zero => Some(0.0),
        Op::Int | Op::Rat => {
            let (n, d) = util::rational(arena, expr)?;
            Some(n as f64 / d as f64)
        }
        Op::Sym => {
            if zym_core::SymbolId(arena.node(expr).payload) == var {
                Some(x)
            } else {
                None
            }
        }
        Op::Add => {
            let mut sum = 0.0;
            for &c in arena.children_of(expr) {
                sum += eval_f64_depth(arena, c, var, x, depth + 1)?;
            }
            Some(sum)
        }
        Op::Mul => {
            let mut prod = 1.0;
            for &c in arena.children_of(expr) {
                prod *= eval_f64_depth(arena, c, var, x, depth + 1)?;
            }
            Some(prod)
        }
        Op::Pow => {
            let ch = arena.children_of(expr);
            if ch.len() != 2 {
                return None;
            }
            let base = eval_f64_depth(arena, ch[0], var, x, depth + 1)?;
            let exp = eval_f64_depth(arena, ch[1], var, x, depth + 1)?;
            if base < 0.0 && exp.fract() != 0.0 {
                return None;
            }
            if base == 0.0 && exp < 0.0 {
                return None;
            }
            Some(base.powf(exp))
        }
        Op::Fun => {
            let ch = arena.children_of(expr);
            if ch.len() != 1 {
                return None;
            }
            let u = eval_f64_depth(arena, ch[0], var, x, depth + 1)?;
            let v = match arena.fun_kind(expr)? {
                FunKind::Sin => u.sin(),
                FunKind::Cos => u.cos(),
                FunKind::Tan => u.tan(),
                FunKind::Cot => 1.0 / u.tan(),
                FunKind::Sec => 1.0 / u.cos(),
                FunKind::Csc => 1.0 / u.sin(),
                FunKind::Exp => u.exp(),
                FunKind::Log => {
                    if u <= 0.0 {
                        return None;
                    }
                    u.ln()
                }
                FunKind::Sqrt => {
                    if u < 0.0 {
                        return None;
                    }
                    u.sqrt()
                }
                FunKind::Abs => u.abs(),
                FunKind::Sinh => u.sinh(),
                FunKind::Cosh => u.cosh(),
                FunKind::Tanh => u.tanh(),
                FunKind::Asin => {
                    if !(-1.0..=1.0).contains(&u) {
                        return None;
                    }
                    u.asin()
                }
                FunKind::Atan => u.atan(),
            };
            Some(v)
        }
        _ => None,
    }
}

/// True when `diff(candidate, var) - integrand` is provably zero.
pub(crate) fn certify(arena: &Arena, integrand: ExprId, candidate: ExprId, var: SymbolId) -> bool {
    let d = zym_rules::diff(arena, candidate, var);
    let mut e = arena.sub(RegionKind::Base, d, integrand);
    // Canonicalise real-domain radical products before any comparison.
    e = util::normalize_radicals(arena, e);
    if zero_expr(arena, e, Some(var)) {
        return true;
    }
    // Hyperbolic and half-angle normalisation before the generic simplifier.
    {
        let h = rewrite_hyperbolics(arena, e);
        let h = rewrite_half_angle_tan(arena, h, var);
        let h = rewrite_quotient_trig(arena, h);
        let h = merge_exponential_atoms(arena, h, var);
        if h != e && zero_expr(arena, h, Some(var)) {
            return true;
        }
    }
    // Radical rationalisation: `radsimp`/`powdenest` often closes the gap in
    // microseconds before the exact multivariate normal form is built.
    {
        let r = zym_rules::radsimp(arena, e);
        if r != e && zero_expr(arena, r, Some(var)) {
            return true;
        }
        let p = zym_rules::powdenest(arena, e, zym_core::Assumptions::NONE, false);
        if p != e && zero_expr(arena, p, Some(var)) {
            return true;
        }
    }
    // Radical identities: try the exact multivariate normal form first.
    let roots = radical_atoms(arena, e, var);
    if !roots.is_empty() {
        if let Some(ok) = zero_modulo_radicals(arena, e, &roots, var) {
            if ok {
                return true;
            }
        }
    }
    if !roots.is_empty() {
        let mut reduced = e;
        let mut pairs: Vec<(SymbolId, ExprId)> = Vec::new();
        for (idx, (root, radicand)) in roots.into_iter().enumerate() {
            if idx >= 2 {
                break;
            }
            let sym = util::fresh_symbol(arena, "__zym_sigma", &[reduced]);
            let sigma = arena.intern_sym(RegionKind::Base, sym);
            let sub = util::subs_nodes(arena, RegionKind::Base, reduced, &[(root, sigma)]);
            reduced = reduce_sigma_powers(arena, sub, sym, sigma, radicand);
            pairs.push((sym, radicand));
        }
        let ok = zero_by_sigma_parts(arena, reduced, &pairs, var);
        if ok {
            return true;
        }
    }
    false
}

/// Cheap normalisation for returned antiderivatives: fold fractions and drop
/// obviously vanishing additive terms, without changing the mathematical form.
pub(crate) fn tidy(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let mut out = zym_rules::simplify_fast(arena, expr);
    out = zym_rules::expand(arena, out);
    out = zym_rules::simplify_fast(arena, out);
    if arena.meta(out).feat_mask & FeatFlags::HAS_ANY_TRIG != 0 {
        out = zym_rules::trigsimp(arena, out);
        out = zym_rules::fu(arena, out);
        out = zym_rules::simplify_fast(arena, out);
    }
    if out == ExprId::ZERO {
        return out;
    }
    let _ = var;
    out
}

/// Exact zero test used across the integration engines.
pub(crate) fn zero_expr(arena: &Arena, expr: ExprId, var: Option<SymbolId>) -> bool {
    if expr == ExprId::ZERO {
        return true;
    }
    let mut e = util::combine_powers(arena, expr);
    e = zym_rules::simplify_fast(arena, e);
    if e == ExprId::ZERO {
        return true;
    }
    e = zym_rules::expand(arena, e);
    e = zym_rules::simplify_fast(arena, e);
    if e == ExprId::ZERO {
        return true;
    }
    e = zym_rules::together(arena, e);
    e = zym_rules::rat_normal(arena, e);
    e = zym_rules::simplify_fast(arena, e);
    if e == ExprId::ZERO {
        return true;
    }
    if arena.meta(e).feat_mask & FeatFlags::HAS_ANY_TRIG != 0 {
        e = zym_rules::trigsimp(arena, e);
        e = zym_rules::fu(arena, e);
        e = zym_rules::simplify_fast(arena, e);
        if e == ExprId::ZERO {
            return true;
        }
    }
    e = zym_rules::cancel(arena, e);
    e = zym_rules::simplify_fast(arena, e);
    if e == ExprId::ZERO {
        return true;
    }
    if let Some(v) = var {
        let a = zym_rules::apart(arena, e, v);
        if a == ExprId::ZERO || zym_rules::simplify_fast(arena, a) == ExprId::ZERO {
            return true;
        }
    }
    false
}

/// Collects distinct radical atoms `(sqrt(q), q)` that occur in `expr`.
fn radical_atoms(arena: &Arena, expr: ExprId, var: SymbolId) -> Vec<(ExprId, ExprId)> {
    let mut out = Vec::new();
    let mut seen: HashSet<ExprId> = HashSet::new();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if let Some((root, radicand)) = radical_atom(arena, id) {
            if !util::free_of(arena, radicand, var) || arena.fun_kind(radicand).is_none() {
                out.push((root, radicand));
            }
            // Keep walking: nested radicals matter, and the root's own
            // children may contain a second independent atom.
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    out
}

/// `sqrt(q)` node and its radicand, for both `Sqrt(q)` and `q^(1/2)`.
pub(crate) fn radical_atom(arena: &Arena, id: ExprId) -> Option<(ExprId, ExprId)> {
    if arena.fun_kind(id) == Some(FunKind::Sqrt) {
        let ch = arena.children_of(id);
        if ch.len() == 1 {
            return Some((id, ch[0]));
        }
        return None;
    }
    if arena.op(id) == Op::Pow {
        let ch = arena.children_of(id);
        if ch.len() == 2 && util::rational(arena, ch[1]) == Some((1, 2)) {
            return Some((id, ch[0]));
        }
    }
    None
}

/// Bottom-up reduction of `sigma^k` for `k >= 2` using `sigma^2 = radicand`.
fn reduce_sigma_powers(
    arena: &Arena,
    expr: ExprId,
    sym: SymbolId,
    sigma: ExprId,
    radicand: ExprId,
) -> ExprId {
    let k = RegionKind::Base;
    let mut out = expr;
    for _ in 0..3 {
        let expanded = zym_rules::expand(arena, out);
        let mut memo = hashbrown::HashMap::new();
        let mut stack = vec![(expanded, 0usize)];
        let mut changed = false;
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
            let mut child_changed = false;
            for &c in children {
                let (nc, ch) = memo.get(&c).copied().unwrap_or((c, false));
                child_changed |= ch;
                kids.push(nc);
            }
            let mut node = if child_changed {
                zym_rules::rebuild_node(arena, k, id, &kids)
            } else {
                id
            };
            if arena.op(node) == Op::Pow && kids.len() == 2 && kids[0] == sigma {
                if let Some(n) = util::int_value(arena, kids[1]) {
                    if n >= 2 || n <= -1 {
                        let m = n.unsigned_abs();
                        let half = (m / 2) as i64;
                        let rem = m % 2;
                        let q = arena.pow(k, radicand, arena.int(k, half));
                        let positive = if rem == 1 {
                            arena.mul(k, &[q, sigma])
                        } else {
                            q
                        };
                        node = if n > 0 {
                            positive
                        } else {
                            util::div(arena, k, ExprId::ONE, positive)
                        };
                        child_changed = true;
                    }
                }
            }
            if child_changed {
                changed = true;
            }
            memo.insert(id, (node, child_changed));
        }
        out = memo.get(&expanded).copied().unwrap_or((expanded, false)).0;
        if !changed {
            break;
        }
    }
    let _ = sym;
    out
}

/// Checks `A = 0` and `B = 0` for a reduced expression `A + B*sigma_1 + ...`.
fn zero_by_sigma_parts(
    arena: &Arena,
    expr: ExprId,
    pairs: &[(SymbolId, ExprId)],
    var: SymbolId,
) -> bool {
    let mut rest = expr;
    for (sym, _) in pairs {
        let sigma = arena.intern_sym(RegionKind::Base, *sym);
        let at_zero = util::subs_symbol(arena, RegionKind::Base, rest, *sym, ExprId::ZERO);
        let a_ok = zero_expr(arena, at_zero, Some(var));
        if !a_ok {
            return false;
        }
        // B = (rest - A) / sigma; A is zero as a function, so rest/sigma.
        let inv = util::build_pow(
            arena,
            RegionKind::Base,
            sigma,
            arena.int(RegionKind::Base, -1),
        );
        let b = zym_rules::simplify_fast(arena, arena.mul(RegionKind::Base, &[rest, inv]));
        let b_ok = zero_expr(arena, b, Some(var));
        if !b_ok {
            return false;
        }
        rest = at_zero;
    }
    true
}
