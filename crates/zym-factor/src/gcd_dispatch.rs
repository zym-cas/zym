//! The six-stage fast-path filter that precedes the modular GCC algorithms,
//! mirroring FLINT's `_fmpz_mpoly_gcd_algo_small` decision order:
//!
//! 1. zero / constant operands;
//! 2. monomial inputs (`len == 1`);
//! 3. monomial cofactor check (equal essential-variable shape);
//! 4. disjoint variable supports (trivial gcd);
//! 5. univariate after deflation;
//! 6. a variable missing from one operand (take the coefficient content gcd).
//!
//! Only when none of these fires does the dispatcher hand the primitive parts
//! to Brown or Zippel.

use zym_core::{Arena, Coeff8};
use zym_poly::mpoly::{MPoly, NmodMPoly};

use crate::brown;
use crate::gcd_info::{deflate_mpoly, inflate_mpoly, GcdInfo};
use crate::zippel;
use crate::zpoly;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GcdAlgorithm {
    ZeroConstant,
    Monomial,
    MonomialCofactor,
    DisjointVariables,
    Univariate,
    MissingVariable,
    Heuristic,
    DenseBivariate,
    Brown,
    Zippel,
}

#[derive(Clone, Debug)]
pub struct GcdOutcome {
    pub gcd: MPoly,
    pub algorithm: GcdAlgorithm,
    pub info: Option<GcdInfo>,
}

/// GCD over `Q`; the result is primitive with a positive leading coefficient.
///
/// Primitive is the contract, not an implementation detail: stage 0 strips the
/// numeric content (`zpoly::primitive_positive`) before Brown/Zippel see the
/// operands, and their interpolation and trial divisions rely on primitive
/// inputs. Callers that need the *numeric* content as well — `cancel` and
/// `rat_normal` do, since `6x + 9` and `3y + 6` have a unit GCD but the content
/// `3` — must compute it separately (`MPoly::int_content_and_clear_denoms`).
pub fn gcd(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    gcd_with_info(a, b, arena).gcd
}

/// GCD over `Q`, reporting which fast path or modular algorithm produced it.
pub fn gcd_with_info(a: &MPoly, b: &MPoly, arena: &Arena) -> GcdOutcome {
    gcd_impl(a, b, arena, None)
}

/// Forces Brown's dense modular algorithm after the cheap filters.
pub fn gcd_brown(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    gcd_impl(a, b, arena, Some(GcdAlgorithm::Brown)).gcd
}

/// Forces Zippel's sparse interpolation (with a Brown fallback).
pub fn gcd_zippel(a: &MPoly, b: &MPoly, arena: &Arena) -> MPoly {
    gcd_impl(a, b, arena, Some(GcdAlgorithm::Zippel)).gcd
}

fn gcd_impl(a: &MPoly, b: &MPoly, arena: &Arena, forced: Option<GcdAlgorithm>) -> GcdOutcome {
    assert_eq!(
        a.ctx.region, b.ctx.region,
        "gcd: coefficient regions must match"
    );
    let big = &arena.big_for(a.ctx.region);
    // Stage 0: zero and constant operands.
    if a.is_empty() && b.is_empty() {
        return GcdOutcome {
            gcd: MPoly::zero(&a.ctx),
            algorithm: GcdAlgorithm::ZeroConstant,
            info: None,
        };
    }
    if a.is_empty() {
        return GcdOutcome {
            gcd: zpoly::primitive_positive(b, arena),
            algorithm: GcdAlgorithm::ZeroConstant,
            info: None,
        };
    }
    if b.is_empty() {
        return GcdOutcome {
            gcd: zpoly::primitive_positive(a, arena),
            algorithm: GcdAlgorithm::ZeroConstant,
            info: None,
        };
    }
    let ap = zpoly::primitive_positive(
        &zpoly::clear_denominators(a, big).unwrap_or_else(|| a.clone()),
        arena,
    );
    let bp = zpoly::primitive_positive(
        &zpoly::clear_denominators(b, big).unwrap_or_else(|| b.clone()),
        arena,
    );
    if zpoly::is_constant(&ap) || zpoly::is_constant(&bp) {
        return GcdOutcome {
            gcd: MPoly::constant(&a.ctx, Coeff8::ONE),
            algorithm: GcdAlgorithm::ZeroConstant,
            info: None,
        };
    }

    // Stage 0.5: a single active variable across both operands. The dense
    // rational Euclidean algorithm is exact, avoids the modular recursion, and
    // covers the very common "content in one variable" leaf.
    let support_a0 = support_vars(&ap);
    let support_b0 = support_vars(&bp);
    let mut union = support_a0.clone();
    for v in support_b0 {
        if !union.contains(&v) {
            union.push(v);
        }
    }
    if union.len() == 1 {
        return GcdOutcome {
            gcd: univariate_gcd_z(&ap, &bp, union[0], arena),
            algorithm: GcdAlgorithm::Univariate,
            info: None,
        };
    }

    // Stage 1: both monomials.
    if ap.len() == 1 && bp.len() == 1 {
        let (ma, _) = monomial_exps(&ap);
        let (mb, _) = monomial_exps(&bp);
        let min: Vec<u64> = ma.iter().zip(mb.iter()).map(|(&x, &y)| x.min(y)).collect();
        let mut out = MPoly::new(ap.ctx.clone());
        out.push_term(&ap.ctx.pack(&min), Coeff8::ONE);
        return GcdOutcome {
            gcd: out,
            algorithm: GcdAlgorithm::Monomial,
            info: None,
        };
    }

    // A polynomial dividing the other immediately wins (up to content):
    // `x.divides(y)` means `y` divides `x`.
    if bp.divides(&ap, big).is_some() {
        return GcdOutcome {
            gcd: ap,
            algorithm: GcdAlgorithm::MonomialCofactor,
            info: None,
        };
    }
    if ap.divides(&bp, big).is_some() {
        return GcdOutcome {
            gcd: bp,
            algorithm: GcdAlgorithm::MonomialCofactor,
            info: None,
        };
    }

    // Stage 2: monomial cofactor check. It applies when both operands have
    // the same essential-variable shape (`ess(A) == ess(B)`); the quotients
    // after removing the joint monomial gcd are then tested for being scalar
    // multiples.
    let ess_a = essential_vars(&ap);
    let ess_b = essential_vars(&bp);
    let joint = joint_monomial(&ap, &bp);
    let qa = divide_monomial(&ap, &joint);
    let qb = divide_monomial(&bp, &joint);
    if ess_a.len() == ess_b.len() && zpoly::scalar_multiple(&qa, &qb, big).is_some() {
        let g_q = zpoly::primitive_positive(&qa, arena);
        let g = monomial_mul_poly(&ap.ctx, &joint, &g_q);
        return GcdOutcome {
            gcd: g,
            algorithm: GcdAlgorithm::MonomialCofactor,
            info: None,
        };
    }

    // Stage 3: disjoint variable supports.
    let support_a = support_vars(&ap);
    let support_b = support_vars(&bp);
    if support_a.iter().all(|v| !support_b.contains(v)) {
        return GcdOutcome {
            gcd: MPoly::constant(&a.ctx, Coeff8::ONE),
            algorithm: GcdAlgorithm::DisjointVariables,
            info: None,
        };
    }

    // Stage 4: univariate after deflation. Both operands must deflate by the
    // same strides and shifts for inflation to preserve the gcd relation.
    let (da, def_a) = deflate_mpoly(&ap, arena);
    let (db, def_b) = deflate_mpoly(&bp, arena);
    if def_a == def_b {
        let sa = support_vars(&da);
        let sb = support_vars(&db);
        if sa.len() == 1 && sb.len() == 1 && sa[0] == sb[0] {
            let g = brown::gcd_brown_z(&da, &db, arena);
            let g = inflate_mpoly(&g, &def_a, arena);
            if ap.divides(&g, big).is_some() && bp.divides(&g, big).is_some() {
                return GcdOutcome {
                    gcd: zpoly::primitive_positive(&g, arena),
                    algorithm: GcdAlgorithm::Univariate,
                    info: None,
                };
            }
        }
    }

    // Stage 5: a variable that appears in only one operand.
    if let Some(j) = support_a.iter().find(|v| !support_b.contains(v)) {
        let c = zpoly::content_var(&ap, *j, arena);
        if !c.is_empty() && !zpoly::is_constant(&c) {
            let mut res = gcd_with_info(&c, &bp, arena);
            res.algorithm = GcdAlgorithm::MissingVariable;
            return res;
        }
    }
    if let Some(j) = support_b.iter().find(|v| !support_a.contains(v)) {
        let c = zpoly::content_var(&bp, *j, arena);
        if !c.is_empty() && !zpoly::is_constant(&c) {
            let mut res = gcd_with_info(&c, &ap, arena);
            res.algorithm = GcdAlgorithm::MissingVariable;
            return res;
        }
    }

    // Stage 6: certified dense bivariate gcd. Exactly two active variables is
    // the regime of coefficient GCDs inside `content_var` and of the squarefree
    // step; the dense path is certified by exact division of both operands, so
    // a success is the full gcd.
    if forced.is_none() {
        if let Some(g) = crate::bgcd::try_bivariate_gcd(&ap, &bp, arena) {
            return GcdOutcome {
                gcd: g,
                algorithm: GcdAlgorithm::DenseBivariate,
                info: None,
            };
        }
    }
    // Stage 7: integer heuristic (Char–Geddes–Gonnet) fast path, then the
    // modular algorithms. A forced Brown/Zippel call skips the heuristic.
    if forced.is_none() {
        if let Some(g) = crate::heuristic::gcd_heuristic_z(&ap, &bp, arena) {
            return GcdOutcome {
                gcd: g,
                algorithm: GcdAlgorithm::Heuristic,
                info: None,
            };
        }
    }
    let info = GcdInfo::new(&ap, &bp, arena);
    let algorithm = match forced {
        Some(GcdAlgorithm::Brown) => GcdAlgorithm::Brown,
        Some(GcdAlgorithm::Zippel) => GcdAlgorithm::Zippel,
        _ => {
            if info.prefer_zippel() {
                GcdAlgorithm::Zippel
            } else {
                GcdAlgorithm::Brown
            }
        }
    };
    let g = match algorithm {
        GcdAlgorithm::Zippel => {
            let g = zippel::gcd_zippel_z(&ap, &bp, arena);
            if ap.divides(&g, big).is_some() && bp.divides(&g, big).is_some() {
                g
            } else {
                brown::gcd_brown_z(&ap, &bp, arena)
            }
        }
        _ => brown::gcd_brown_z(&ap, &bp, arena),
    };
    GcdOutcome {
        gcd: zpoly::primitive_positive(&g, arena),
        algorithm,
        info: Some(info),
    }
}

// ----------------------------------------------------------------------
// Z_p entry points
// ----------------------------------------------------------------------

/// GCD over `Z_p`, normalised to monic.
pub fn gcd_nmod(a: &NmodMPoly, b: &NmodMPoly) -> NmodMPoly {
    if a.is_empty() {
        return if b.is_empty() {
            NmodMPoly::zero(&a.ctx, a.mod_ctx)
        } else {
            crate::nmod_ops::monic(b)
        };
    }
    if b.is_empty() {
        return crate::nmod_ops::monic(a);
    }
    let sparse = {
        let ma = a.max_per_var();
        let mb = b.max_per_var();
        let vol: f64 = ma
            .iter()
            .zip(mb.iter())
            .map(|(&x, &y)| (1 + x.max(y)) as f64)
            .product();
        let density = (a.len() + b.len()) as f64 / (2.0 * vol.max(1.0));
        a.ctx.nvars >= 2 && density < 0.25
    };
    if sparse {
        let g = zippel::gcd_zippel_nmod(a, b);
        if a.divides(&g).is_some() && b.divides(&g).is_some() {
            return g;
        }
    }
    brown::gcd_brown_nmod(a, b)
}

/// Forces Brown's `Z_p` gcd.
pub fn gcd_brown_nmod(a: &NmodMPoly, b: &NmodMPoly) -> NmodMPoly {
    brown::gcd_brown_nmod(a, b)
}

/// Forces Zippel's `Z_p` gcd (with Brown fallback).
pub fn gcd_zippel_nmod(a: &NmodMPoly, b: &NmodMPoly) -> NmodMPoly {
    zippel::gcd_zippel_nmod(a, b)
}

/// Exact univariate GCD over `Q` (the result is primitive with positive lc).
pub(crate) fn univariate_gcd_z_public(a: &MPoly, b: &MPoly, var: usize, arena: &Arena) -> MPoly {
    univariate_gcd_z(a, b, var, arena)
}

pub(crate) fn univariate_gcd_z(a: &MPoly, b: &MPoly, var: usize, arena: &Arena) -> MPoly {
    let big = &arena.big_for(a.ctx.region);
    let Some(mut r0) = zym_poly::roots::dense_coeffs_in(a, var, arena) else {
        return MPoly::constant(&a.ctx, Coeff8::ONE);
    };
    let Some(mut r1) = zym_poly::roots::dense_coeffs_in(b, var, arena) else {
        return MPoly::constant(&a.ctx, Coeff8::ONE);
    };
    while !r1.is_empty() {
        let (_, r) = dense_divrem(&r0, &r1, big).unwrap_or((Vec::new(), Vec::new()));
        r0 = r1;
        r1 = r;
    }
    if r0.is_empty() {
        return MPoly::constant(&a.ctx, Coeff8::ONE);
    }
    // Monic normalisation, then rebuild.
    if let Some(&lead) = r0.last() {
        if !lead.is_one(big) {
            if let Some(inv) = Coeff8::ONE.div(lead, big) {
                for c in r0.iter_mut() {
                    *c = c.mul(inv, big);
                }
            }
        }
    }
    let mut out = MPoly::with_capacity(a.ctx.clone(), r0.len());
    let mut vars = vec![0u64; a.ctx.nvars];
    for (e, &c) in r0.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        vars[var] = e as u64;
        out.push_term(&a.ctx.pack(&vars), c);
        vars[var] = 0;
    }
    out.normalize(arena);
    zpoly::primitive_positive(&out, arena)
}

fn dense_divrem(
    a: &[Coeff8],
    b: &[Coeff8],
    big: &zym_core::BigArena,
) -> Option<(Vec<Coeff8>, Vec<Coeff8>)> {
    let mut rem: Vec<Coeff8> = a.to_vec();
    while rem.last().map(|c| c.is_zero(big)).unwrap_or(false) {
        rem.pop();
    }
    let mut divisor: Vec<Coeff8> = b.to_vec();
    while divisor.last().map(|c| c.is_zero(big)).unwrap_or(false) {
        divisor.pop();
    }
    if divisor.is_empty() {
        return None;
    }
    let db = divisor.len() - 1;
    if rem.len() <= db {
        return Some((Vec::new(), rem));
    }
    let lead = divisor[db];
    let mut quot = vec![Coeff8::ZERO; rem.len() - db];
    while rem.len() > db {
        let shift = rem.len() - 1 - db;
        let f = rem[rem.len() - 1].div(lead, big)?;
        quot[shift] = f;
        for (i, &c) in divisor.iter().enumerate() {
            rem[i + shift] = rem[i + shift].sub(f.mul(c, big), big);
        }
        while rem.last().map(|c| c.is_zero(big)).unwrap_or(false) {
            rem.pop();
        }
    }
    Some((quot, rem))
}

// ----------------------------------------------------------------------
// Monomial helpers
// ----------------------------------------------------------------------

fn monomial_exps(p: &MPoly) -> (Vec<u64>, Coeff8) {
    let mut vars = vec![0u64; p.ctx.nvars];
    p.ctx.unpack(p.exps_of(0), &mut vars);
    (vars, p.coeffs[0])
}

fn essential_vars(p: &MPoly) -> Vec<usize> {
    let n = p.ctx.nvars;
    let mut mins = vec![u64::MAX; n];
    let mut vars = vec![0u64; n];
    for i in 0..p.len() {
        p.ctx.unpack(p.exps_of(i), &mut vars);
        for j in 0..n {
            mins[j] = mins[j].min(vars[j]);
        }
    }
    mins.iter()
        .enumerate()
        .filter(|(_, &m)| m > 0 && m != u64::MAX)
        .map(|(j, _)| j)
        .collect()
}

fn support_vars(p: &MPoly) -> Vec<usize> {
    let max = p.max_per_var();
    max.iter()
        .enumerate()
        .filter(|(_, &d)| d > 0)
        .map(|(j, _)| j)
        .collect()
}

/// Per-variable minimum over *all* terms of `a` and `b` jointly.
fn joint_monomial(a: &MPoly, b: &MPoly) -> Vec<u64> {
    let n = a.ctx.nvars;
    let mut mins = vec![u64::MAX; n];
    let mut vars = vec![0u64; n];
    for p in [a, b] {
        for i in 0..p.len() {
            p.ctx.unpack(p.exps_of(i), &mut vars);
            for j in 0..n {
                mins[j] = mins[j].min(vars[j]);
            }
        }
    }
    mins.into_iter()
        .map(|m| if m == u64::MAX { 0 } else { m })
        .collect()
}

fn divide_monomial(p: &MPoly, mon: &[u64]) -> MPoly {
    let mut out = MPoly::with_capacity(p.ctx.clone(), p.len());
    let n = p.ctx.nvars;
    let mut vars = vec![0u64; n];
    for i in 0..p.len() {
        p.ctx.unpack(p.exps_of(i), &mut vars);
        for j in 0..n {
            vars[j] -= mon[j];
        }
        out.push_term(&p.ctx.pack(&vars), p.coeffs[i]);
    }
    out
}

fn monomial_mul_poly(ctx: &zym_poly::ctx::MPolyCtx, mon: &[u64], p: &MPoly) -> MPoly {
    let n = ctx.nvars;
    let mut out = MPoly::with_capacity(ctx.clone(), p.len());
    let mut vars = vec![0u64; n];
    for i in 0..p.len() {
        p.ctx.unpack(p.exps_of(i), &mut vars);
        for j in 0..n {
            vars[j] += mon[j];
        }
        out.push_term(&ctx.pack(&vars), p.coeffs[i]);
    }
    out
}
