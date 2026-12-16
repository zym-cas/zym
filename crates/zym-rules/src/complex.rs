//! Symbolic complex decomposition.
//!
//! [`as_real_imag`] rewrites an expression into a `(re, im)` pair without
//! introducing binary64 approximations: real factors are factored out of
//! products, integer powers use complex binary exponentiation, and parallel
//! impedances are expanded through admittances. Opaque subexpressions fall back
//! to symbolic `re(z)` / `im(z)` nodes, which the assumption engine knows are
//! real and finite when `z` is finite.

use std::collections::HashMap;

use zym_core::{
    Arena, Assumptions, ConstId, ExprId, ExtKind, FunKind, Op, Predicate, RegionKind, SymbolId, Tri,
};

fn ask_pred(
    arena: &Arena,
    id: ExprId,
    pred: Predicate,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> Tri {
    match overrides {
        Some(ov) => arena.ask_with(id, pred, ov),
        None => arena.ask(id, pred),
    }
}

const MAX_DECOMP_DEPTH: usize = 128;
const MAX_POW_EXP: u64 = 64;

type Memo = HashMap<ExprId, Option<(ExprId, ExprId)>>;

fn zero(arena: &Arena, region: RegionKind) -> ExprId {
    arena.intern_int(region, zym_core::Coeff8::ZERO)
}

fn one(arena: &Arena, region: RegionKind) -> ExprId {
    arena.intern_int(region, zym_core::Coeff8::ONE)
}

fn is_zero(arena: &Arena, id: ExprId) -> bool {
    arena.op(id) == Op::Zero
}

fn custom(arena: &Arena, region: RegionKind, name: &str, id: ExprId) -> ExprId {
    let sym = arena.symbol(name);
    arena.fun_custom(region, sym, &[id])
}

fn cadd(
    arena: &Arena,
    region: RegionKind,
    a: (ExprId, ExprId),
    b: (ExprId, ExprId),
) -> (ExprId, ExprId) {
    (
        arena.add(region, &[a.0, b.0]),
        arena.add(region, &[a.1, b.1]),
    )
}

fn cmul(
    arena: &Arena,
    region: RegionKind,
    a: (ExprId, ExprId),
    b: (ExprId, ExprId),
) -> (ExprId, ExprId) {
    let ac = arena.mul(region, &[a.0, b.0]);
    let bd = arena.mul(region, &[a.1, b.1]);
    let ad = arena.mul(region, &[a.0, b.1]);
    let bc = arena.mul(region, &[a.1, b.0]);
    (arena.sub(region, ac, bd), arena.add(region, &[ad, bc]))
}

fn cpow_int(
    arena: &Arena,
    region: RegionKind,
    base: (ExprId, ExprId),
    exponent: i64,
) -> Option<(ExprId, ExprId)> {
    if exponent.unsigned_abs() > MAX_POW_EXP {
        return None;
    }
    if exponent == 0 {
        return Some((one(arena, region), zero(arena, region)));
    }
    let mut n = exponent.unsigned_abs();
    let mut result = (one(arena, region), zero(arena, region));
    let mut power = base;
    while n > 0 {
        if n & 1 == 1 {
            result = cmul(arena, region, result, power);
        }
        n >>= 1;
        if n > 0 {
            power = cmul(arena, region, power, power);
        }
    }
    if exponent < 0 {
        let norm = arena.add(
            region,
            &[
                arena.mul(region, &[result.0, result.0]),
                arena.mul(region, &[result.1, result.1]),
            ],
        );
        if is_zero(arena, norm) {
            return None;
        }
        let inv = arena.pow(region, norm, arena.int(region, -1));
        result = (
            arena.mul(region, &[result.0, inv]),
            arena.neg(region, arena.mul(region, &[result.1, inv])),
        );
    }
    Some(result)
}

fn invert(arena: &Arena, region: RegionKind, z: (ExprId, ExprId)) -> Option<(ExprId, ExprId)> {
    let norm = arena.add(
        region,
        &[
            arena.mul(region, &[z.0, z.0]),
            arena.mul(region, &[z.1, z.1]),
        ],
    );
    if is_zero(arena, norm) {
        return None;
    }
    let inv = arena.pow(region, norm, arena.int(region, -1));
    Some((
        arena.mul(region, &[z.0, inv]),
        arena.neg(region, arena.mul(region, &[z.1, inv])),
    ))
}

fn decompose(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    memo: &mut Memo,
    depth: usize,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> Option<(ExprId, ExprId)> {
    if let Some(hit) = memo.get(&id) {
        return *hit;
    }
    if depth > MAX_DECOMP_DEPTH {
        return None;
    }
    let result = decompose_uncached(arena, region, id, memo, depth, overrides);
    memo.insert(id, result);
    result
}

fn decompose_uncached(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    memo: &mut Memo,
    depth: usize,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> Option<(ExprId, ExprId)> {
    if ask_pred(arena, id, Predicate::Real, overrides) == Tri::True {
        return Some((id, zero(arena, region)));
    }
    if arena.const_id(id) == Some(ConstId::I) {
        return Some((zero(arena, region), one(arena, region)));
    }
    match arena.op(id) {
        Op::Add => {
            let mut total = (zero(arena, region), zero(arena, region));
            for &child in arena.children_of(id) {
                let parts = decompose(arena, region, child, memo, depth + 1, overrides)?;
                total = cadd(arena, region, total, parts);
            }
            Some(total)
        }
        Op::Mul => {
            // Pull every real factor outside the complex product once.
            let mut scalar = one(arena, region);
            let mut complex = (one(arena, region), zero(arena, region));
            let mut saw_complex = false;
            for &child in arena.children_of(id) {
                if ask_pred(arena, child, Predicate::Real, overrides) == Tri::True {
                    scalar = arena.mul(region, &[scalar, child]);
                } else {
                    let parts = decompose(arena, region, child, memo, depth + 1, overrides)?;
                    complex = cmul(arena, region, complex, parts);
                    saw_complex = true;
                }
            }
            if !saw_complex {
                return Some((id, zero(arena, region)));
            }
            if is_zero(arena, scalar) {
                return Some((zero(arena, region), zero(arena, region)));
            }
            Some((
                arena.mul(region, &[scalar, complex.0]),
                arena.mul(region, &[scalar, complex.1]),
            ))
        }
        Op::Pow => {
            let children = arena.children_of(id);
            if children.len() != 2 {
                return None;
            }
            let exponent = arena.coeff_of(children[1]).and_then(|c| {
                let kind = if children[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                arena.coeff_to_i64(kind, c)
            })?;
            let base = decompose(arena, region, children[0], memo, depth + 1, overrides)?;
            cpow_int(arena, region, base, exponent)
        }
        Op::Ext => {
            let ext = arena.ext_of(id)?;
            match ext.kind {
                ExtKind::Complex => {
                    let children = arena.children_of(id);
                    if children.len() != 2 {
                        return None;
                    }
                    Some((children[0], children[1]))
                }
                ExtKind::Parallel => {
                    // 1 / sum(1/z_k); invert exactly once at the end.
                    let mut admittance = (zero(arena, region), zero(arena, region));
                    for &branch in arena.children_of(id) {
                        let parts = decompose(arena, region, branch, memo, depth + 1, overrides)?;
                        let inv = invert(arena, region, parts)?;
                        admittance = cadd(arena, region, admittance, inv);
                    }
                    invert(arena, region, admittance)
                }
                _ => None,
            }
        }
        Op::Fun => {
            if let Some(f) = arena.fun_kind(id) {
                match f {
                    FunKind::Exp => {
                        let children = arena.children_of(id);
                        if children.len() != 1 {
                            return None;
                        }
                        let (a, b) =
                            decompose(arena, region, children[0], memo, depth + 1, overrides)?;
                        if is_zero(arena, b) {
                            return Some((id, zero(arena, region)));
                        }
                        let e = if is_zero(arena, a) {
                            one(arena, region)
                        } else {
                            arena.fun(region, FunKind::Exp, &[a])
                        };
                        Some((
                            arena.mul(region, &[e, arena.fun(region, FunKind::Cos, &[b])]),
                            arena.mul(region, &[e, arena.fun(region, FunKind::Sin, &[b])]),
                        ))
                    }
                    _ => None,
                }
            } else {
                let sym = arena.fun_custom_symbol(id)?;
                let name = arena.symbols.name(sym);
                if (name == "conjugate" || name == "conj") && arena.children_of(id).len() == 1 {
                    let (re, im) = decompose(
                        arena,
                        region,
                        arena.children_of(id)[0],
                        memo,
                        depth + 1,
                        overrides,
                    )?;
                    Some((re, arena.neg(region, im)))
                } else {
                    None
                }
            }
        }
        _ => None,
    }
}

/// Splits `id` into `(real part, imaginary part)`.
///
/// Opaque subexpressions become symbolic `re(z)` / `im(z)` nodes.
pub fn as_real_imag(arena: &Arena, region: RegionKind, id: ExprId) -> (ExprId, ExprId) {
    as_real_imag_impl(arena, region, id, None)
}

/// Splits `id` into `(real part, imaginary part)` with per-symbol overrides.
pub fn as_real_imag_with(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> (ExprId, ExprId) {
    as_real_imag_impl(arena, region, id, Some(overrides))
}

fn as_real_imag_impl(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> (ExprId, ExprId) {
    let mut memo = Memo::new();
    match decompose(arena, region, id, &mut memo, 0, overrides) {
        Some(parts) => parts,
        None => (
            custom(arena, region, "re", id),
            custom(arena, region, "im", id),
        ),
    }
}

/// Real part, simplified when the input decomposes.
pub fn re_expr(arena: &Arena, region: RegionKind, id: ExprId) -> ExprId {
    re_expr_impl(arena, region, id, None)
}

/// Real part with per-symbol assumption overrides.
pub fn re_expr_with(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> ExprId {
    re_expr_impl(arena, region, id, Some(overrides))
}

fn re_expr_impl(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let mut memo = Memo::new();
    match decompose(arena, region, id, &mut memo, 0, overrides) {
        Some((re, _)) => re,
        None => custom(arena, region, "re", id),
    }
}

/// Imaginary part, simplified when the input decomposes.
pub fn im_expr(arena: &Arena, region: RegionKind, id: ExprId) -> ExprId {
    im_expr_impl(arena, region, id, None)
}

/// Imaginary part with per-symbol assumption overrides.
pub fn im_expr_with(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> ExprId {
    im_expr_impl(arena, region, id, Some(overrides))
}

fn im_expr_impl(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let mut memo = Memo::new();
    match decompose(arena, region, id, &mut memo, 0, overrides) {
        Some((_, im)) => im,
        None => custom(arena, region, "im", id),
    }
}

/// Complex conjugate, simplified when the input decomposes.
pub fn conjugate_expr(arena: &Arena, region: RegionKind, id: ExprId) -> ExprId {
    conjugate_expr_impl(arena, region, id, None)
}

/// Complex conjugate with per-symbol assumption overrides.
pub fn conjugate_expr_with(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: &HashMap<SymbolId, Assumptions>,
) -> ExprId {
    conjugate_expr_impl(arena, region, id, Some(overrides))
}

fn conjugate_expr_impl(
    arena: &Arena,
    region: RegionKind,
    id: ExprId,
    overrides: Option<&HashMap<SymbolId, Assumptions>>,
) -> ExprId {
    let mut memo = Memo::new();
    match decompose(arena, region, id, &mut memo, 0, overrides) {
        Some((re, im)) => {
            if is_zero(arena, im) {
                re
            } else {
                let i = arena.const_in_region(region, ConstId::I);
                let imag = arena.mul(region, &[i, im]);
                arena.sub(region, re, imag)
            }
        }
        None => custom(arena, region, "conjugate", id),
    }
}

/// Argument, exact on obviously signed real values and otherwise symbolic.
pub fn arg_expr(arena: &Arena, region: RegionKind, id: ExprId) -> ExprId {
    let mut memo = Memo::new();
    if let Some((re, im)) = decompose(arena, region, id, &mut memo, 0, None) {
        if is_zero(arena, im) {
            if is_zero(arena, re) {
                return zero(arena, region);
            }
            if arena.ask(re, Predicate::Positive) == Tri::True {
                return zero(arena, region);
            }
            if arena.ask(re, Predicate::Negative) == Tri::True {
                return arena.const_in_region(region, ConstId::Pi);
            }
        }
    }
    custom(arena, region, "arg", id)
}
