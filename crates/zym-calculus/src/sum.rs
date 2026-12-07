//! Polynomial (Faulhaber), geometric, p-series/Dirichlet and Gosper
//! hypergeometric summation.
//!
//! * Polynomial terms are summed with exact Bernoulli power sums.
//! * `P(k) r^k` is summed by the `S_m(r) = r d/dr S_{m-1}(r)` operator
//!   recursion with exact rational coefficients (finite and infinite upper
//!   bounds); no `diff`, no generic hypergeometric search.
//! * Even zeta values come from a static Bernoulli table, odd ones become the
//!   canonical `zeta` special node (evaluated by the Euler-Maclaurin kernel in
//!   `evalf_mp`); alternating series reduce to `log(2)`, `pi` and `eta(2m)`.
//! * Hypergeometric terms go through Gosper's algorithm: the shift ratio is
//!   reduced to the normal form `(a, b, c)` with `gcd(a(k), b(k+h)) = 1` for
//!   every `h >= 0`, the polynomial solution of
//!   `a(k) x(k+1) - b(k-1) x(k) = c(k)` is found by an exact linear solve, and
//!   the antidifference is `b(k-1) x(k) / c(k) * t_k`.
//!
//! No closed form means an inert `ExtKind::Sum` node.

use zym_core::{Arena, BigArena, Coeff8, ExprId, Op, RegionKind, SymbolId};
use zym_linalg::DenseMatrix;
use zym_poly::ctx::MPolyCtx;
use zym_poly::mpoly::MPoly;
use zym_poly::Ordering;

use crate::dpoly::{self, Dense};
use crate::util;

const MAX_POLY_DEGREE: usize = 32;
const MAX_GOSPER_DEGREE: usize = 24;
/// Fallback shift bound when the dispersion resultant is degenerate.
const MAX_DISPERSION_SCAN: usize = 64;

// ----------------------------------------------------------------------
// Public entry points
// ----------------------------------------------------------------------

/// `sum_{var=lo}^{hi} expr`.
///
/// Returns the exact closed form or the canonical inert `ExtKind::Sum` node.
pub fn summation(arena: &Arena, expr: ExprId, var: SymbolId, lo: ExprId, hi: ExprId) -> ExprId {
    let _stage = zym_core::stage::timer("calc_sum");
    let local = zym_core::private_arena();
    let (Some(local_expr), Some(local_lo), Some(local_hi)) = (
        local.copy_expr_from(arena, expr, RegionKind::Base),
        local.copy_expr_from(arena, lo, RegionKind::Base),
        local.copy_expr_from(arena, hi, RegionKind::Base),
    ) else {
        return crate::inert::inert_sum(arena, RegionKind::Base, expr, var, lo, hi);
    };
    let local_var = local.symbols.intern(arena.symbols.name(var));
    match summation_local(&local, local_expr, local_var, local_lo, local_hi) {
        Some(v) => arena
            .copy_expr_from(&local, v, RegionKind::Base)
            .unwrap_or_else(|| crate::inert::inert_sum(arena, RegionKind::Base, expr, var, lo, hi)),
        None => crate::inert::inert_sum(arena, RegionKind::Base, expr, var, lo, hi),
    }
}

/// Hypergeometric antidifference `S` with `S(k+1) - S(k) = term`.
pub fn gosper_sum(arena: &Arena, term: ExprId, var: SymbolId) -> Option<ExprId> {
    let local = zym_core::private_arena();
    let local_term = local.copy_expr_from(arena, term, RegionKind::Base)?;
    let local_var = local.symbols.intern(arena.symbols.name(var));
    let out = gosper_local(&local, local_term, local_var)?;
    arena.copy_expr_from(&local, out, RegionKind::Base)
}

// ----------------------------------------------------------------------
// Dispatch
// ----------------------------------------------------------------------

fn summation_local(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if !util::free_of(arena, lo, var) || !util::free_of(arena, hi, var) {
        return None;
    }
    if util::free_of(arena, expr, var) {
        let count = arena.add(k, &[arena.sub(k, hi, lo), ExprId::ONE]);
        return Some(zym_rules::simplify_fast(
            arena,
            arena.mul(k, &[expr, count]),
        ));
    }
    if arena.op(expr) == Op::Add {
        let children = arena.children_of(expr).to_vec();
        let mut parts = Vec::with_capacity(children.len());
        for c in children {
            parts.push(summation_local(arena, c, var, lo, hi)?);
        }
        return Some(zym_rules::simplify_fast(arena, arena.add(k, &parts)));
    }
    if let Some(v) = sum_polynomial(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Polynomial times geometric: `sum P(k) r^k` by the operator recursion on
    // `S_m(r) = r d/dr S_{m-1}(r)`, exact rational coefficients throughout.
    if let Some(v) = sum_poly_geometric(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Even zeta values from the static Bernoulli table and alternating
    // Dirichlet series (eta/Leibniz) reduced to log(2), pi and zeta.
    if let Some(v) = try_zeta_even(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    if let Some(v) = try_alternating(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Factorial Taylor series: `sum u^k/k! = exp(u)`, the even/odd
    // `u^(2k+b)/(2k+b)!` families (cosh/sinh) and their alternating variants
    // (cos/sin). Gosper has no polynomial antidifference for `1/k!`.
    if let Some(v) = try_factorial_series(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Proper rational functions with a fully split linear denominator sum to
    // an exact rational by telescoping; evaluate the finite prefix directly
    // instead of asking Gosper (and then `limit`) to cross an `oo/oo`.
    if let Some(v) = sum_rational_telescoping(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    if let Some(v) = gosper_local(arena, expr, var) {
        let upper = if crate::util::infinity_sign(arena, hi) == Some(1) {
            // The antidifference is hypergeometric; its value at `+oo` is the
            // limit, never a direct substitution (`(-1/2)^oo` has no meaning).
            crate::limit::limit_value(
                arena,
                v,
                var,
                arena.const_in_region(k, zym_core::ConstId::Infinity),
                crate::Direction::Right,
            )?
        } else {
            let hi1 = arena.add(k, &[hi, ExprId::ONE]);
            util::subs_symbol(arena, k, v, var, hi1)
        };
        let lower = util::subs_symbol(arena, k, v, var, lo);
        return Some(zym_rules::simplify_fast(arena, arena.sub(k, upper, lower)));
    }
    // Last resort: an exact term-by-term evaluation of a bounded integer range.
    if let Some(v) = sum_finite_exact(arena, expr, var, lo, hi) {
        return Some(v);
    }
    None
}

// ----------------------------------------------------------------------
// Faulhaber power sums
// ----------------------------------------------------------------------

fn int_coeff(v: i128, big: &BigArena) -> Coeff8 {
    Coeff8::from_i128(v, big)
}

fn binom_coeff(n: usize, k: usize, big: &BigArena) -> Coeff8 {
    let mut acc: i128 = 1;
    for i in 0..k {
        acc = acc * (n - i) as i128 / (i + 1) as i128;
    }
    int_coeff(acc, big)
}

/// Bernoulli numbers `B_0 .. B_n`.
fn bernoulli_upto(n: usize, big: &BigArena) -> Option<Vec<Coeff8>> {
    let mut b: Vec<Coeff8> = Vec::with_capacity(n + 1);
    b.push(Coeff8::ONE);
    for m in 1..=n {
        let mut acc = Coeff8::ZERO;
        for (k, &bk) in b.iter().enumerate().take(m) {
            let c = binom_coeff(m + 1, k, big);
            acc = acc.add(c.mul(bk, big), big);
        }
        let bm = Coeff8::ZERO
            .sub(acc, big)
            .div(int_coeff((m + 1) as i128, big), big)?;
        b.push(bm);
    }
    Some(b)
}

/// `S_i(n) = sum_{j=0}^{n} j^i` as a dense polynomial in `n`.
fn power_sum_poly(i: usize, big: &BigArena) -> Option<Dense> {
    if i > MAX_POLY_DEGREE {
        return None;
    }
    let bern = bernoulli_upto(i + 1, big)?;
    let mut out: Dense = vec![Coeff8::ZERO; i + 2];
    for j in 0..=i {
        let c = binom_coeff(i + 1, j, big).mul(bern[j], big);
        let m = i + 1 - j;
        for t in 0..=m {
            let term = c.mul(binom_coeff(m, t, big), big);
            out[t] = out[t].add(term, big);
        }
    }
    let inv = Coeff8::ONE.div(int_coeff((i + 1) as i128, big), big)?;
    let out = out.iter().map(|&c| c.mul(inv, big)).collect::<Vec<_>>();
    Some(dpoly::trim_vec(out, big))
}

fn sum_polynomial(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let var_expr = arena.intern_sym(k, var);
    let coeffs = util::poly_coeffs(arena, expr, var, var_expr)?;
    if coeffs.is_empty() {
        return Some(ExprId::ZERO);
    }
    let n_sym = util::fresh_symbol(arena, "__zym_n", &[expr, lo, hi]);
    let n_expr = arena.intern_sym(k, n_sym);
    let lo_minus_1 = arena.sub(k, lo, ExprId::ONE);
    let mut pieces: Vec<ExprId> = Vec::with_capacity(coeffs.len());
    for (i, &c) in coeffs.iter().enumerate() {
        if util::is_zero(arena, c) {
            continue;
        }
        let poly = power_sum_poly(i, &arena.base_big)?;
        let poly_expr = dpoly::dense_to_expr(arena, k, &poly, n_expr);
        let upper = util::subs_symbol(arena, k, poly_expr, n_sym, hi);
        let lower = util::subs_symbol(arena, k, poly_expr, n_sym, lo_minus_1);
        let delta = arena.sub(k, upper, lower);
        pieces.push(arena.mul(k, &[c, delta]));
    }
    Some(arena.add(k, &pieces))
}

// ----------------------------------------------------------------------
// Polynomial times geometric: sum_{k=lo}^{hi} P(k) r^k
// ----------------------------------------------------------------------

/// Largest polynomial degree handled by the geometric operator recursion.
const MAX_GEOMETRIC_DEGREE: usize = 16;
/// Largest finite span evaluated term by term when no closed form applies.
const MAX_EXACT_SPAN: i128 = 4096;

/// Exact `q`-th root of a non-negative `i128`.
fn int_root_i128(x: i128, q: u32) -> Option<i128> {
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

fn rat_mul(x: (i128, i128), y: (i128, i128)) -> Option<(i128, i128)> {
    let n = x.0.checked_mul(y.0)?;
    let d = x.1.checked_mul(y.1)?;
    if d == 0 {
        return None;
    }
    Some(if d < 0 { (-n, -d) } else { (n, d) })
}

/// Exact rational power `base^exp`; `None` when the result leaves `Q`.
fn rational_pow(base: (i128, i128), exp: (i128, i128)) -> Option<(i128, i128)> {
    let (bn, bd) = base;
    let (pn, pd) = exp;
    if bd <= 0 || pd <= 0 {
        return None;
    }
    let q = u32::try_from(pd).ok()?;
    let rn = int_root_i128(bn, q)?;
    let rd = int_root_i128(bd, q)?;
    if rn.checked_pow(q)? != bn || rd.checked_pow(q)? != bd {
        return None;
    }
    if pn >= 0 {
        let p = u32::try_from(pn).ok()?;
        Some((rn.checked_pow(p)?, rd.checked_pow(p)?))
    } else {
        let p = u32::try_from(-pn).ok()?;
        let n = rd.checked_pow(p)?;
        let d = rn.checked_pow(p)?;
        if d == 0 {
            return None;
        }
        Some((n, d))
    }
}

fn mul_by_x(p: &Dense) -> Dense {
    if p.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(p.len() + 1);
    out.push(Coeff8::ZERO);
    out.extend_from_slice(p);
    out
}

/// `S_m(r) = sum_{j>=0} j^m r^j` as `p_m(r)/(1-r)^(m+1)`.
fn geometric_poly(m: usize, big: &BigArena) -> Option<Dense> {
    let mut p: Dense = vec![Coeff8::ONE];
    for step in 1..=m {
        let dp = dpoly::derivative(&p, big);
        // r (1-r) p'
        let q = if dp.is_empty() {
            Vec::new()
        } else {
            let shifted = mul_by_x(&dp);
            let one_minus = dpoly::sub(&dp, &shifted, big);
            mul_by_x(&one_minus)
        };
        // step * r * p
        let scaled = dpoly::scale(&p, Coeff8::from_i128(step as i128, big), big);
        let scaled = mul_by_x(&scaled);
        p = dpoly::add(&q, &scaled, big);
    }
    Some(p)
}

fn mul_one_minus_r(mut p: Dense, times: usize, big: &BigArena) -> Dense {
    for _ in 0..times {
        let shifted = mul_by_x(&p);
        p = dpoly::sub(&p, &shifted, big);
    }
    p
}

fn rat_pow_coeff(base: (i128, i128), k: i128, big: &BigArena) -> Option<Coeff8> {
    let exp = i32::try_from(k).ok()?;
    let n = base.0.checked_pow(exp.unsigned_abs())?;
    let d = base.1.checked_pow(exp.unsigned_abs())?;
    if d == 0 {
        return None;
    }
    if exp < 0 {
        if n == 0 {
            return None;
        }
        util::coeff_from_rat(big, d, n)
    } else {
        util::coeff_from_rat(big, n, d)
    }
}

/// `P(lo + j)` as a dense polynomial in `j`, for rational `lo`.
fn shift_poly_by_rat(
    poly: &[(i128, i128)],
    lo: (i128, i128),
    big: &BigArena,
) -> Option<Vec<Coeff8>> {
    let mut out = vec![Coeff8::ZERO; poly.len()];
    for (i, &(pn, pd)) in poly.iter().enumerate() {
        let ci = util::coeff_from_rat(big, pn, pd)?;
        for m in 0..=i {
            let binom = Coeff8::from_i128(binom_i128(i as i128, m as i128), big);
            let tp = rat_pow_coeff(lo, (i - m) as i128, big)?;
            let term = ci.mul(binom, big).mul(tp, big);
            out[m] = out[m].add(term, big);
        }
    }
    Some(out)
}

struct GeoTerm {
    coeff: (i128, i128),
    r: (i128, i128),
    poly: Vec<(i128, i128)>,
}

/// Splits `expr = c * P(k) * b^(s k + t)` with `P` rational-coefficient.
fn extract_geometric(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<GeoTerm> {
    let k = RegionKind::Base;
    let var_expr = arena.intern_sym(k, var);
    let factors: Vec<ExprId> = if arena.op(expr) == Op::Mul {
        arena.children_of(expr).to_vec()
    } else {
        vec![expr]
    };
    let mut coeff = (1i128, 1i128);
    let mut poly_parts: Vec<ExprId> = Vec::new();
    let mut exp_info: Option<((i128, i128), (i128, i128), (i128, i128))> = None;
    for f in factors {
        if util::free_of(arena, f, var) {
            let r = util::rational(arena, f)?;
            coeff = rat_mul(coeff, r)?;
            continue;
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2 {
                // `(b^(s k + t))^v` with rational `b, v` folds to `b^(v(s k + t))`.
                if arena.op(ch[0]) == Op::Pow {
                    let inner = arena.children_of(ch[0]);
                    if inner.len() == 2
                        && util::rational(arena, inner[0]).is_some_and(|b| b.0 > 0 && b.1 > 0)
                    {
                        if let (Some(base), Some(v)) = (
                            util::rational(arena, inner[0]),
                            util::rational(arena, ch[1]),
                        ) {
                            let ec = util::poly_coeffs(arena, inner[1], var, var_expr)?;
                            if ec.len() <= 2 && exp_info.is_none() {
                                let slope = if ec.len() == 2 {
                                    util::rational(arena, ec[1])?
                                } else {
                                    (0, 1)
                                };
                                let intercept = if ec.is_empty() {
                                    (0, 1)
                                } else {
                                    util::rational(arena, ec[0])?
                                };
                                let slope = rat_mul(slope, v)?;
                                let intercept = rat_mul(intercept, v)?;
                                if slope.0 != 0 {
                                    exp_info = Some((base, slope, intercept));
                                    continue;
                                }
                            }
                        }
                    }
                }
                if let Some(base) = util::rational(arena, ch[0]) {
                    if base.0 <= 0 || base.1 <= 0 {
                        return None;
                    }
                    let ec = util::poly_coeffs(arena, ch[1], var, var_expr)?;
                    if ec.len() <= 2 {
                        let slope = if ec.len() == 2 {
                            util::rational(arena, ec[1])?
                        } else {
                            (0, 1)
                        };
                        let intercept = if ec.is_empty() {
                            (0, 1)
                        } else {
                            util::rational(arena, ec[0])?
                        };
                        if slope.0 != 0 && exp_info.is_none() {
                            exp_info = Some((base, slope, intercept));
                            continue;
                        }
                    }
                }
            }
        }
        poly_parts.push(f);
    }
    let (base, slope, intercept) = exp_info?;
    let r = rational_pow(base, slope)?;
    let bpow = rational_pow(base, intercept)?;
    coeff = rat_mul(coeff, bpow)?;
    let poly_expr = if poly_parts.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(k, &poly_parts)
    };
    let pcs = util::poly_coeffs(arena, poly_expr, var, var_expr)?;
    let mut poly: Vec<(i128, i128)> = Vec::with_capacity(pcs.len());
    for c in pcs {
        poly.push(util::rational(arena, c)?);
    }
    while poly.last().is_some_and(|c| c.0 == 0) {
        poly.pop();
    }
    if poly.len() > MAX_GEOMETRIC_DEGREE + 1 {
        return None;
    }
    Some(GeoTerm { coeff, r, poly })
}

/// Contribution of `j^m` to `r^lo * sum_{j=0}^{N} j^m r^j`.
///
/// The tail is written with `r^(lo+N+1) = r^(hi+1)` directly, so a symbolic
/// upper bound keeps the natural `r^(n+1)` power instead of an unsimplified
/// `r^lo * r^(N+1)` product.
fn finite_geometric_term(
    arena: &Arena,
    m: usize,
    r_expr: ExprId,
    one_minus_r: ExprId,
    rlo: ExprId,
    rhi: Option<ExprId>,
    n1_pows: &[ExprId],
    big: &BigArena,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let pm = geometric_poly(m, big)?;
    let a_expr = dpoly::dense_to_expr(arena, k, &pm, r_expr);
    let denom = arena.pow(k, one_minus_r, arena.int(k, (m + 1) as i64));
    let mut numer = arena.mul(k, &[rlo, a_expr]);
    if let Some(rhi) = rhi {
        // sum_{t=0}^m C(m,t) (N+1)^(m-t) S_t(r)
        let mut tail = ExprId::ZERO;
        for t in 0..=m {
            let pt = mul_one_minus_r(geometric_poly(t, big)?, m - t, big);
            let scale = n1_pows[m - t];
            let binom = Coeff8::from_i128(binom_i128(m as i128, t as i128), big);
            for (j, &pj) in pt.iter().enumerate() {
                if pj.is_zero(big) {
                    continue;
                }
                let cexp = arena.intern_int(k, pj.mul(binom, big));
                let term = if j == 0 {
                    arena.mul(k, &[cexp, scale])
                } else {
                    let rj = arena.pow(k, r_expr, arena.int(k, j as i64));
                    arena.mul(k, &[cexp, scale, rj])
                };
                tail = arena.add(k, &[tail, term]);
            }
        }
        let tail = arena.mul(k, &[rhi, tail]);
        numer = arena.sub(k, numer, tail);
    }
    Some(util::div(arena, k, numer, denom))
}

fn sum_poly_geometric(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let term = extract_geometric(arena, expr, var)?;
    let lo_r = util::rational(arena, lo)?;
    if lo_r.1 <= 0 || !(-MAX_EXACT_SPAN..=MAX_EXACT_SPAN).contains(&lo_r.0) {
        // A huge numeric lower bound would force an equally huge exact `r^lo`
        // leaf; let the general Gosper path decline instead.
        return None;
    }
    let infinite = util::infinity_sign(arena, hi) == Some(1);
    let (rn, rd) = term.r;
    if rn <= 0 || rd <= 0 || rn == rd {
        return None;
    }
    if infinite && rn >= rd {
        return None;
    }
    if !infinite {
        if let Some((hn, hd)) = util::rational(arena, hi) {
            if hd != 1 || !(-MAX_EXACT_SPAN..=MAX_EXACT_SPAN).contains(&hn) {
                return None;
            }
        }
    }
    let shifted = shift_poly_by_rat(&term.poly, lo_r, big)?;
    if shifted.is_empty() {
        return None;
    }
    let r_expr = util::build_rat(arena, k, rn, rd);
    let one_minus_r = arena.sub(k, ExprId::ONE, r_expr);
    let deg = shifted.len() - 1;
    let (n1_pows, rhi) = if infinite {
        (vec![ExprId::ONE; deg + 1], None)
    } else {
        // Coefficients use N+1 = hi-lo+1; the tail exponent is hi+1.
        let n1 =
            zym_rules::simplify_fast(arena, arena.add(k, &[arena.sub(k, hi, lo), ExprId::ONE]));
        let mut pows = Vec::with_capacity(deg + 2);
        pows.push(ExprId::ONE);
        for i in 1..=deg.max(1) {
            pows.push(arena.mul(k, &[pows[i - 1], n1]));
        }
        let hi1 = zym_rules::simplify_fast(arena, arena.add(k, &[hi, ExprId::ONE]));
        let rhi = zym_rules::simplify_fast(arena, arena.pow(k, r_expr, hi1));
        (pows, Some(rhi))
    };
    let rlo = rational_pow(term.r, lo_r)?;
    let rlo_expr = util::build_rat(arena, k, rlo.0, rlo.1);
    let mut total = ExprId::ZERO;
    for (m, &cm) in shifted.iter().enumerate() {
        if cm.is_zero(big) {
            continue;
        }
        let g = finite_geometric_term(arena, m, r_expr, one_minus_r, rlo_expr, rhi, &n1_pows, big)?;
        total = arena.add(k, &[total, arena.mul(k, &[arena.intern_int(k, cm), g])]);
    }
    let coeff = util::build_rat(arena, k, term.coeff.0, term.coeff.1);
    Some(simplify_mul(arena, &[coeff, total]))
}

fn simplify_mul(arena: &Arena, factors: &[ExprId]) -> ExprId {
    zym_rules::simplify_fast(arena, arena.mul(RegionKind::Base, factors))
}

// ----------------------------------------------------------------------
// Even zeta values and alternating (eta/beta) series
// ----------------------------------------------------------------------

/// Exact `B_2 .. B_20`; index `m-1` holds `B_{2m}`.
const BERNOULLI_EVEN: [(i128, i128); 10] = [
    (1, 6),
    (-1, 30),
    (1, 42),
    (-1, 30),
    (5, 66),
    (-691, 2730),
    (7, 6),
    (-3617, 510),
    (43867, 798),
    (-174611, 330),
];

/// `zeta(2m) = (-1)^(m+1) B_{2m} (2 pi)^(2m) / (2 (2m)!)`.
fn zeta_even_expr(arena: &Arena, m: usize) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    if !(1..=BERNOULLI_EVEN.len()).contains(&m) {
        return None;
    }
    let (bn, bd) = BERNOULLI_EVEN[m - 1];
    let mut fact: i128 = 1;
    for j in 1..=2 * m {
        fact = fact.checked_mul(j as i128)?;
    }
    // (2 pi)^(2m) = 2^(2m) pi^(2m); one factor 2 cancels the denominator 2.
    let two_pow = 1i128.checked_shl((2 * m - 1) as u32)?;
    let sign = if m % 2 == 1 { 1i128 } else { -1 };
    let num = sign.checked_mul(bn)?.checked_mul(two_pow)?;
    let den = bd.checked_mul(fact)?;
    let coeff = util::coeff_from_rat(big, num, den)?;
    let pi = arena.const_in_region(k, zym_core::ConstId::Pi);
    let pip = arena.pow(k, pi, arena.int(k, (2 * m) as i64));
    Some(arena.mul(k, &[arena.intern_int(k, coeff), pip]))
}

struct RatPowerTerm {
    coeff: (i128, i128),
    /// Denominator `a*k + b` with `a > 0`.
    a: i128,
    b: i128,
    s: usize,
    /// `a*k + b = (a_i k + b_i)/l`.
    l: i128,
}

fn zeta_node(arena: &Arena, s: i64) -> ExprId {
    let k = RegionKind::Base;
    let arg = arena.int(k, s);
    arena.intern_ext(
        k,
        zym_core::ExtNode::new(
            zym_core::ExtKind::Special,
            zym_core::SpecialId::Zeta as u16,
            0,
            0,
        ),
        &[arg],
    )
}

/// Detects `den = (a k + b)^s` and returns integer `(a, b, s, l)` with
/// `a k + b = (a_i k + b_i)/l`.
fn linear_power(d: &Dense, big: &BigArena) -> Option<(i128, i128, usize, i128)> {
    if d.is_empty() || d.len() > 21 {
        return None;
    }
    for s in 1..=d.len() - 1 {
        // Leading and constant coefficients must be perfect s-th powers.
        let (ln, ld) = util::coeff_rat(big, d[s])?;
        let (cn, cd) = util::coeff_rat(big, d[0])?;
        if ld <= 0 || cd <= 0 {
            return None;
        }
        let q = u32::try_from(s).ok()?;
        let root = |num: i128, den: i128| -> Option<(i128, i128)> {
            let rn = if num < 0 {
                if s % 2 == 0 {
                    return None;
                }
                -int_root_i128(-num, q)?
            } else {
                int_root_i128(num, q)?
            };
            let rd = int_root_i128(den, q)?;
            Some((rn, rd))
        };
        let (an, ad) = root(ln, ld)?;
        let (bn, bd) = root(cn, cd)?;
        let a = Coeff8::from_rat_i128(an, ad, big)?;
        let b = Coeff8::from_rat_i128(bn, bd, big)?;
        let cand = dpoly::pow(&vec![b, a], s as u32, big);
        let same = cand.len() == d.len()
            && cand
                .iter()
                .zip(d.iter())
                .all(|(&x, &y)| x.content_eq(y, big));
        if !same || a.is_zero(big) {
            continue;
        }
        // Clear denominators so `(a k + b) = (a_i k + b_i)/l`.
        let l = ad.checked_mul(bd)?;
        let mut a_i = an.checked_mul(bd)?;
        let mut b_i = bn.checked_mul(ad)?;
        if a_i < 0 {
            a_i = -a_i;
            b_i = -b_i;
        }
        if a_i == 0 {
            return None;
        }
        return Some((a_i, b_i, s, l));
    }
    None
}

/// Splits a rational constant times `(a k + b)^(-s)`.
fn extract_rat_power(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<RatPowerTerm> {
    let big = &arena.base_big;
    let (num, den) = util::split_fraction(arena, expr);
    let coeff = util::rational(arena, num)?;
    let d = dpoly::expr_to_dense(arena, den, var)?;
    let (a_i, b_i, s, l) = linear_power(&d, big)?;
    Some(RatPowerTerm {
        coeff,
        a: a_i,
        b: b_i,
        s,
        l,
    })
}

/// `sum 1/(n+c)^s` for integral `c`: Bernoulli for even `s`, the canonical
/// zeta special node for odd `s`, with the exact finite prefix removed.
fn try_zeta_even(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if util::infinity_sign(arena, hi) != Some(1) {
        return None;
    }
    let term = extract_rat_power(arena, expr, var)?;
    if term.s < 2 {
        return None;
    }
    let (lo_n, lo_d) = util::rational(arena, lo)?;
    if lo_d != 1 || lo_n < 0 {
        return None;
    }
    // The shift b/a must be a non-negative integer.
    if term.b % term.a != 0 || term.b < 0 {
        return None;
    }
    let start = term.b / term.a + lo_n;
    if !(1..=MAX_EXACT_SPAN).contains(&start) {
        // The shifted series would start at n = 0, which diverges, or the
        // exact prefix would be needlessly large.
        return None;
    }
    let zeta = if term.s % 2 == 0 {
        zeta_even_expr(arena, term.s / 2)?
    } else {
        // Non-elementary odd zeta: the well-known special value, evaluated
        // numerically by the Euler-Maclaurin kernel in `evalf_mp`.
        zeta_node(arena, term.s as i64)
    };
    // Prefix sum_{j=1}^{start-1} j^(-s).
    let mut prefix = ExprId::ZERO;
    for j in 1..start {
        let j = i64::try_from(j).ok()?;
        let p = arena.pow(k, arena.int(k, j), arena.int(k, -(term.s as i64)));
        prefix = arena.add(k, &[prefix, p]);
    }
    let series = arena.sub(k, zeta, prefix);
    // (a k + b)^(-s) = (l/a)^s (k + b/a)^(-s).
    let lpow = term.l.checked_pow(term.s as u32)?;
    let apow = term.a.checked_pow(term.s as u32)?;
    let scale = util::build_rat(arena, k, lpow, apow);
    let coeff = util::build_rat(arena, k, term.coeff.0, term.coeff.1);
    Some(simplify_mul(arena, &[coeff, scale, series]))
}

/// Alternating `sum (-1)^k c (a k + b)^(-s)` for integral/half-integral
/// shifts and `s = 1`, and for even `s` with an integral shift (Dirichlet
/// eta reduced to the Bernoulli zeta values).
fn try_alternating(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if util::infinity_sign(arena, hi) != Some(1) {
        return None;
    }
    let (num, den) = util::split_fraction(arena, expr);
    // Numerator: a rational constant, optionally with a single (-1)^(k+b).
    let mut sign_shift: i128 = 0;
    let mut coeff = (1i128, 1i128);
    let factors: Vec<ExprId> = if arena.op(num) == Op::Mul {
        arena.children_of(num).to_vec()
    } else {
        vec![num]
    };
    for f in factors {
        if util::free_of(arena, f, var) {
            coeff = rat_mul(coeff, util::rational(arena, f)?)?;
            continue;
        }
        if arena.op(f) == Op::Pow {
            let ch = arena.children_of(f);
            if ch.len() == 2 && util::rational(arena, ch[0]) == Some((-1, 1)) {
                let ec = util::poly_coeffs(arena, ch[1], var, arena.intern_sym(k, var))?;
                if ec.len() == 2 && util::rational(arena, ec[1]) == Some((1, 1)) {
                    let (bn, bd) = util::rational(arena, ec[0])?;
                    if bd == 1 {
                        sign_shift = bn;
                        continue;
                    }
                }
            }
        }
        return None;
    }
    if sign_shift % 2 != 0 {
        coeff = (-coeff.0, coeff.1);
    }
    let (ln, ld) = util::rational(arena, lo)?;
    if ld != 1 || !(0..=MAX_EXACT_SPAN).contains(&ln) {
        return None;
    }
    let d = dpoly::expr_to_dense(arena, den, var)?;
    let big = &arena.base_big;
    let (a_i, b_i, s, l) = linear_power(&d, big)?;
    // (a k + b)^(-s) = (l/a)^s (k + b/a)^(-s).
    let lpow = l.checked_pow(s as u32)?;
    let apow = a_i.checked_pow(s as u32)?;
    let ascale = util::build_rat(arena, k, lpow, apow);
    // c0 = b/a. An integral shift reduces s = 1 to log(2) and even s to
    // Dirichlet eta; a half-integral shift with s = 1 reduces to pi/2.
    let mut a0 = if b_i == 0 {
        // The k = 0 term is singular; start at k = 1. B_1 = -eta(s) (or
        // -log(2) for s = 1), and the prefix loop below starts at 1 too.
        if s == 1 {
            arena.neg(k, arena.fun(k, zym_core::FunKind::Log, &[arena.int(k, 2)]))
        } else if s % 2 == 0 {
            let zeta = zeta_even_expr(arena, s / 2)?;
            let pow2 = util::build_rat(arena, k, 1, 1i128.checked_shl((s - 1) as u32)?);
            let eta = arena.mul(k, &[arena.sub(k, ExprId::ONE, pow2), zeta]);
            arena.neg(k, eta)
        } else {
            return None;
        }
    } else if b_i % a_i == 0 {
        let c0 = b_i / a_i;
        if !(1..=MAX_EXACT_SPAN).contains(&c0) {
            return None;
        }
        if s == 1 {
            let ln2 = arena.fun(k, zym_core::FunKind::Log, &[arena.int(k, 2)]);
            let mut h = ExprId::ZERO;
            for j in 1..c0 {
                let t = util::div(arena, k, ExprId::ONE, arena.int(k, i64::try_from(j).ok()?));
                h = if j % 2 == 1 {
                    arena.add(k, &[h, t])
                } else {
                    arena.sub(k, h, t)
                };
            }
            let inner = arena.sub(k, ln2, h);
            if (c0 - 1) % 2 == 1 {
                arena.neg(k, inner)
            } else {
                inner
            }
        } else if s % 2 == 0 {
            // eta(s) = (1 - 2^(1-s)) zeta(s).
            let zeta = zeta_even_expr(arena, s / 2)?;
            let pow2 = util::build_rat(arena, k, 1, 1i128.checked_shl((s - 1) as u32)?);
            let eta = arena.mul(k, &[arena.sub(k, ExprId::ONE, pow2), zeta]);
            let mut pref = ExprId::ZERO;
            for j in 1..c0 {
                let p = arena.pow(
                    k,
                    arena.int(k, i64::try_from(j).ok()?),
                    arena.int(k, -(s as i64)),
                );
                pref = if j % 2 == 1 {
                    arena.add(k, &[pref, p])
                } else {
                    arena.sub(k, pref, p)
                };
            }
            let inner = arena.sub(k, eta, pref);
            if (c0 - 1) % 2 == 1 {
                arena.neg(k, inner)
            } else {
                inner
            }
        } else {
            return None;
        }
    } else if s == 1 && (2 * b_i) % a_i == 0 && ((2 * b_i) / a_i) % 2 == 1 {
        let two_c0 = (2 * b_i) / a_i;
        let d_half = (two_c0 - 1) / 2;
        if !(0..=MAX_EXACT_SPAN).contains(&d_half) {
            return None;
        }
        let pi = arena.const_in_region(k, zym_core::ConstId::Pi);
        let mut pref = ExprId::ZERO;
        for j in 0..d_half {
            let odd = 2 * j + 1;
            let t = util::div(
                arena,
                k,
                arena.int(k, 2),
                arena.int(k, i64::try_from(odd).ok()?),
            );
            pref = if j % 2 == 0 {
                arena.add(k, &[pref, t])
            } else {
                arena.sub(k, pref, t)
            };
        }
        let base = arena.sub(k, util::div(arena, k, pi, arena.int(k, 2)), pref);
        if d_half % 2 == 1 {
            arena.neg(k, base)
        } else {
            base
        }
    } else {
        return None;
    };
    a0 = arena.mul(k, &[ascale, a0]);
    // Subtract the finite prefix; k = 0 is skipped when the denominator
    // vanishes there.
    let prefix_start = if b_i == 0 { 1 } else { 0 };
    for j in prefix_start..ln {
        let lin = arena.add(
            k,
            &[
                arena.mul(
                    k,
                    &[util::build_rat(arena, k, a_i, 1), arena.int(k, j as i64)],
                ),
                util::build_rat(arena, k, b_i, 1),
            ],
        );
        let power = arena.pow(k, lin, arena.int(k, -(s as i64)));
        a0 = if j % 2 == 0 {
            arena.sub(k, a0, power)
        } else {
            arena.add(k, &[a0, power])
        };
    }
    let coeff_expr = util::build_rat(arena, k, coeff.0, coeff.1);
    Some(simplify_mul(arena, &[coeff_expr, a0]))
}

/// `factorial(a*k + b)` custom function -> `(a, b)` with integer `a > 0`.
fn factorial_arg(arena: &Arena, e: ExprId, var: SymbolId) -> Option<(i64, i64)> {
    if arena.op(e) != Op::Fun {
        return None;
    }
    let sym = arena.fun_custom_symbol(e)?;
    let name = arena.symbols.name(sym);
    if !(name.eq_ignore_ascii_case("factorial") || name.eq_ignore_ascii_case("fact")) {
        return None;
    }
    let ch = arena.children_of(e);
    if ch.len() != 1 {
        return None;
    }
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let coeffs = util::poly_coeffs(arena, ch[0], var, var_expr)?;
    if coeffs.len() > 2 {
        return None;
    }
    let b = if coeffs.is_empty() {
        0
    } else {
        util::int_value(arena, coeffs[0])?
    };
    let a = if coeffs.len() == 2 {
        util::int_value(arena, coeffs[1])?
    } else {
        0
    };
    if a <= 0 {
        return None;
    }
    Some((a, b))
}

fn factorial_small(n: i64) -> Option<i128> {
    if !(0..=33).contains(&n) {
        return None;
    }
    let mut out: i128 = 1;
    for i in 2..=n {
        out = out.checked_mul(i as i128)?;
    }
    Some(out)
}

/// Direct recognition of the factorial Taylor families:
///
/// * `sum c (-1)^k u^k/k!       = c exp(-u)`
/// * `sum c u^(2k)/(2k)!       = c cosh(u)` / `c cos(u)`
/// * `sum c u^(2k+1)/(2k+1)!   = c sinh(u)` / `c sin(u)`
///
/// A finite lower bound subtracts the exact prefix terms.
fn try_factorial_series(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if util::infinity_sign(arena, hi) != Some(1) {
        return None;
    }
    let (ln, ld) = util::rational(arena, lo)?;
    if ld != 1 || !(0..=MAX_EXACT_SPAN).contains(&ln) {
        return None;
    }
    let var_expr = arena.intern_sym(k, var);
    let (num, den) = util::split_fraction(arena, expr);
    let (fa, fb) = factorial_arg(arena, den, var)?;
    if !matches!((fa, fb), (1, 0) | (2, 0) | (2, 1)) {
        return None;
    }
    let factors: Vec<ExprId> = if arena.op(num) == Op::Mul {
        arena.children_of(num).to_vec()
    } else {
        vec![num]
    };
    let mut coeff_parts: Vec<ExprId> = Vec::new();
    let mut u: Option<ExprId> = None;
    let mut exp_id: Option<ExprId> = None;
    let mut a_exp = 0i64;
    let mut b_exp = 0i64;
    let mut alt = false;
    let mut sign_neg = false;
    for f in factors {
        if util::free_of(arena, f, var) {
            coeff_parts.push(f);
            continue;
        }
        if arena.op(f) != Op::Pow {
            return None;
        }
        let ch = arena.children_of(f);
        if ch.len() != 2 {
            return None;
        }
        // `(-1)^(k+c)` = (-1)^c (-1)^k: absorb the constant parity.
        if util::rational(arena, ch[0]) == Some((-1, 1)) {
            let ec = util::poly_coeffs(arena, ch[1], var, var_expr)?;
            if ec.len() > 2 {
                return None;
            }
            let slope = if ec.len() == 2 {
                util::int_value(arena, ec[1])?
            } else {
                0
            };
            if slope.abs() != 1 {
                return None;
            }
            let intercept = if ec.is_empty() {
                0
            } else {
                util::int_value(arena, ec[0])?
            };
            if intercept % 2 != 0 {
                sign_neg = !sign_neg;
            }
            alt = !alt;
            continue;
        }
        if !util::free_of(arena, ch[0], var) {
            return None;
        }
        let ec = util::poly_coeffs(arena, ch[1], var, var_expr)?;
        if ec.len() > 2 {
            return None;
        }
        let aa = if ec.len() == 2 {
            util::int_value(arena, ec[1])?
        } else {
            0
        };
        let bb = if ec.is_empty() {
            0
        } else {
            util::int_value(arena, ec[0])?
        };
        match exp_id {
            None => {
                exp_id = Some(ch[1]);
                a_exp = aa;
                b_exp = bb;
                u = Some(ch[0]);
            }
            Some(prev) if prev == ch[1] => {
                // `a^k b^k = (a b)^k` for the same exponent.
                u = Some(arena.mul(k, &[u?, ch[0]]));
            }
            _ => return None,
        }
    }
    let u_expr = u.unwrap_or(ExprId::ONE);
    if u.is_some() && (a_exp != fa || b_exp != fb) {
        return None;
    }
    let series = match (fa, fb) {
        (1, 0) => {
            let arg = if alt { arena.neg(k, u_expr) } else { u_expr };
            arena.fun(k, zym_core::FunKind::Exp, &[arg])
        }
        (2, 0) => {
            let kind = if alt {
                zym_core::FunKind::Cos
            } else {
                zym_core::FunKind::Cosh
            };
            arena.fun(k, kind, &[u_expr])
        }
        (2, 1) => {
            let kind = if alt {
                zym_core::FunKind::Sin
            } else {
                zym_core::FunKind::Sinh
            };
            arena.fun(k, kind, &[u_expr])
        }
        _ => return None,
    };
    let mut coeff_expr = if coeff_parts.is_empty() {
        ExprId::ONE
    } else {
        arena.mul(k, &coeff_parts)
    };
    if sign_neg {
        coeff_expr = arena.neg(k, coeff_expr);
    }
    let mut out = arena.mul(k, &[coeff_expr, series]);
    if ln > 0 {
        let mut prefix = ExprId::ZERO;
        for j in 0..ln {
            let j = i64::try_from(j).ok()?;
            let n = fa.checked_mul(j)?.checked_add(fb)?;
            let fact = factorial_small(n)?;
            let upow = if u_expr == ExprId::ONE {
                ExprId::ONE
            } else {
                arena.pow(k, u_expr, arena.int(k, n))
            };
            let mut term = arena.mul(k, &[upow, util::build_rat(arena, k, 1, fact)]);
            if alt && j % 2 == 1 {
                term = arena.neg(k, term);
            }
            prefix = arena.add(k, &[prefix, term]);
        }
        out = arena.sub(k, out, arena.mul(k, &[coeff_expr, prefix]));
    }
    Some(out)
}

/// Exact term-by-term evaluation for a finite integer range.
fn sum_finite_exact(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let (ln, ld) = util::rational(arena, lo)?;
    let (hn, hd) = util::rational(arena, hi)?;
    if ld != 1 || hd != 1 {
        return None;
    }
    let (l, h) = (ln, hn);
    if h < l {
        return Some(ExprId::ZERO);
    }
    if h - l > MAX_EXACT_SPAN {
        return None;
    }
    let mut acc = ExprId::ZERO;
    for i in l..=h {
        let term = util::subs_symbol(arena, k, expr, var, arena.int(k, i64::try_from(i).ok()?));
        acc = arena.add(k, &[acc, term]);
    }
    Some(zym_rules::simplify_fast(arena, acc))
}

// ----------------------------------------------------------------------
// Rational telescoping for an infinite upper limit
// ----------------------------------------------------------------------

/// Largest span of consecutive shifts a telescoping group may cover.
const MAX_TELESCOPE_SPAN: i64 = 64;

/// Evaluates `sum_{k=lo}^{oo} P(k)/Q(k)` for a proper rational function whose
/// denominator splits into distinct linear factors over `Q`.
///
/// The partial fraction `sum_j c_j/(a_j k + b_j)` is grouped by the fractional
/// shift `b_j/a_j mod 1`; a group whose coefficients cancel is a telescoping
/// difference, so only a finite prefix window at `k = lo` is evaluated. This
/// is `O(deg Q)` and never constructs `oo/oo`.
fn sum_rational_telescoping(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    if util::infinity_sign(arena, hi) != Some(1) || !util::free_of(arena, lo, var) {
        return None;
    }
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let (num_expr, den_expr) = util::split_fraction(arena, expr);
    let num = dpoly::expr_to_dense(arena, num_expr, var)?;
    let den = dpoly::expr_to_dense(arena, den_expr, var)?;
    if num.is_empty() || den.len() < 2 {
        return None;
    }
    let num_deg = dpoly::degree(&num)?;
    let den_deg = dpoly::degree(&den)?;
    if num_deg >= den_deg {
        return None;
    }
    let linear = linear_factors(arena, &den)?;
    if linear.len() != den_deg {
        return None;
    }
    // Residue of `N/L_j` at the root r_j: N(r_j) / (D/L_j)(r_j). Using the
    // cofactor (rather than D') keeps non-monic linear factors (`2k-1`) exact.
    let mut terms: Vec<(i64, i64, Coeff8)> = Vec::with_capacity(linear.len()); // (a, b, c)
    for &(a, b) in &linear {
        let factor: Dense = vec![
            Coeff8::from_i128(b as i128, big),
            Coeff8::from_i128(a as i128, big),
        ];
        let rest = dpoly::div_exact(&den, &factor, big)?;
        let rn = -b;
        let rd = a;
        let n = eval_at_rational(&num, rn, rd, big)?;
        let d = eval_at_rational(&rest, rn, rd, big)?;
        if d.is_zero(big) {
            return None;
        }
        let c = n.div(d, big)?;
        terms.push((a, b, c));
    }
    // Verify the decomposition exactly: sum_j c_j * (D / L_j) == N.
    let mut recon: Dense = vec![Coeff8::ZERO; den_deg];
    for &(a, b, c) in &terms {
        let factor: Dense = vec![
            Coeff8::from_i128(b as i128, big),
            Coeff8::from_i128(a as i128, big),
        ];
        let rest = dpoly::div_exact(&den, &factor, big)?;
        let scaled = dpoly::scale(&rest, c, big);
        recon = dpoly::add(&recon, &scaled, big);
    }
    let check = dpoly::sub(&recon, &num, big);
    if !check.iter().all(|c| c.is_zero(big)) {
        return None;
    }
    // Group by (a, b mod a): same fractional shift, integer offsets differ.
    let mut groups: Vec<((i64, i64), Vec<(i64, Coeff8)>)> = Vec::new();
    for &(a, b, c) in &terms {
        let (a, b, c) = if a < 0 {
            (-a, -b, c.neg(big))
        } else {
            (a, b, c)
        };
        let rem = b.rem_euclid(a);
        let m = (b - rem) / a;
        // 1/(a k + b) = (1/a) / (k + rem/a + m).
        let c = c.div(Coeff8::from_i128(a as i128, big), big)?;
        let key = (a, rem);
        match groups.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => v.push((m, c)),
            None => groups.push((key, vec![(m, c)])),
        }
    }
    let mut total = ExprId::ZERO;
    for ((a, rem), mut items) in groups {
        items.sort_by_key(|&(m, _)| m);
        let m_max = items.last()?.0;
        let m_min = items.first()?.0;
        if m_max - m_min >= MAX_TELESCOPE_SPAN {
            return None;
        }
        // A_m = A_{m-1} + C_m; the group telescopes exactly when A_m_max = 0.
        // Gaps between non-zero shifts have C = 0 but still contribute their
        // (constant) prefix value to G(lo), so walk every integer in the span.
        let mut prefix = Coeff8::ZERO;
        let mut a_vals: Vec<(i64, Coeff8)> = Vec::with_capacity((m_max - m_min + 1) as usize);
        let mut next = 0usize;
        for m in m_min..=m_max {
            let c = if next < items.len() && items[next].0 == m {
                let c = items[next].1;
                next += 1;
                c
            } else {
                Coeff8::ZERO
            };
            prefix = prefix.add(c, big);
            a_vals.push((m, prefix));
        }
        if !prefix.is_zero(big) {
            return None;
        }
        let t0 = arena.rat(k, rem, a);
        for &(m, am) in &a_vals {
            if am.is_zero(big) {
                continue;
            }
            let shift = arena.add(k, &[t0, arena.int(k, m)]);
            let point = arena.add(k, &[lo, shift]);
            let am_expr = arena.intern_int(k, am);
            let denom_inv = arena.pow(k, point, arena.int(k, -1));
            total = arena.add(k, &[total, arena.mul(k, &[am_expr, denom_inv])]);
        }
    }
    Some(total)
}

/// Factors a dense polynomial into distinct linear factors over `Q`.
fn linear_factors(arena: &Arena, den: &Dense) -> Option<Vec<(i64, i64)>> {
    let big = &arena.base_big;
    let ctx = MPolyCtx::new(1, Ordering::Lex);
    let mut poly = MPoly::new(ctx.clone());
    for (i, &c) in den.iter().enumerate() {
        if !c.is_zero(big) {
            poly.push_term(&ctx.pack(&[i as u64]), c);
        }
    }
    poly.normalize(arena);
    if poly.is_empty() {
        return None;
    }
    let fac = zym_factor::factor_univariate_z(&poly, 0, arena);
    if fac.unit.is_zero(big) {
        return None;
    }
    let mut out = Vec::with_capacity(fac.factors.len());
    for (f, mult) in &fac.factors {
        if *mult != 1 {
            return None;
        }
        let dense = zym_poly::roots::dense_coeffs_in(f, 0, arena)?;
        if dense.len() != 2 {
            return None;
        }
        let b = dense[0].to_i64(big)?;
        let mut a = dense[1].to_i64(big)?;
        let mut b = b;
        if a < 0 {
            a = -a;
            b = -b;
        }
        if a == 0 {
            return None;
        }
        out.push((a, b));
    }
    Some(out)
}

/// Evaluates a dense rational-coefficient polynomial at `rn/rd`.
fn eval_at_rational(p: &Dense, rn: i64, rd: i64, big: &BigArena) -> Option<Coeff8> {
    if rd == 0 {
        return None;
    }
    let rn_c = Coeff8::from_i128(rn as i128, big);
    let rd_c = Coeff8::from_i128(rd as i128, big);
    let mut acc = Coeff8::ZERO;
    for &c in p.iter().rev() {
        acc = acc
            .mul(rn_c, big)
            .add(c.mul(rd_c, big), big)
            .div(rd_c, big)?;
    }
    Some(acc)
}

// ----------------------------------------------------------------------
// Gosper's algorithm
// ----------------------------------------------------------------------

fn gosper_local(arena: &Arena, term: ExprId, var: SymbolId) -> Option<ExprId> {
    let _stage = zym_core::stage::timer("calc_sum_gosper");
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let var_expr = arena.intern_sym(k, var);
    // Shift ratio r(k) = t(k+1)/t(k) as a rational function of k.
    let next = arena.add(k, &[var_expr, ExprId::ONE]);
    let t1 = util::subs_symbol(arena, k, term, var, next);
    let inv = util::build_pow(arena, k, term, arena.int(k, -1));
    let prod = arena.mul(k, &[t1, inv]);
    let prod = util::rewrite_variable_powers(arena, k, prod, var);
    let prod = util::normalize_exponential_products(arena, k, prod);
    let prod = zym_rules::simplify_fast(arena, prod);
    let prod = zym_rules::cancel(arena, prod);
    let (num, den) = util::split_fraction(arena, prod);
    let f = dpoly::expr_to_dense(arena, num, var)?;
    let g = dpoly::expr_to_dense(arena, den, var)?;
    if f.is_empty() || g.is_empty() {
        return None;
    }
    let (a, b, c) = gosper_normal(&f, &g, arena)?;
    let x = solve_gosper(&a, &b, &c, big)?;
    // S(k) = b(k-1) x(k) / c(k) * t(k).
    let b_shift = dpoly::shift(&b, -1, big);
    let scale = dpoly::mul(&b_shift, &x, big);
    let scale_expr = dpoly::dense_to_expr(arena, k, &scale, var_expr);
    let c_expr = dpoly::dense_to_expr(arena, k, &c, var_expr);
    Some(arena.mul(k, &[util::div(arena, k, scale_expr, c_expr), term]))
}

/// Gosper normal form: `f/g = a(k)/b(k) * c(k+1)/c(k)` with
/// `gcd(a(k), b(k+h)) = 1` for every `h >= 0`.
fn gosper_normal(f: &Dense, g: &Dense, arena: &Arena) -> Option<(Dense, Dense, Dense)> {
    let big = &arena.base_big;
    let mut a = f.clone();
    let mut b = g.clone();
    let mut c: Dense = vec![Coeff8::ONE];
    let mut guard = 0usize;
    loop {
        guard += 1;
        if guard > 256 {
            return None;
        }
        // Dispersion roots of `res_k(a(k), b(k+h))`: the only non-negative
        // integers `h` where `gcd(a(k), b(k+h))` can be non-constant.
        let max_h = match dispersion_max_root(&a, &b, arena) {
            Some(h) => h,
            None => dpoly::degree(&a)
                .unwrap_or(0)
                .saturating_add(dpoly::degree(&b).unwrap_or(0))
                .saturating_add(2)
                .min(MAX_DISPERSION_SCAN),
        };
        let mut updated = false;
        for h in 0..=max_h {
            let bh = dpoly::shift(&b, h as i128, big);
            let p = dpoly::gcd(&a, &bh, big);
            if !dpoly::degree(&p).map(|d| d > 0).unwrap_or(false) {
                continue;
            }
            a = dpoly::div_exact(&a, &p, big)?;
            let p_back = dpoly::shift(&p, -(h as i128), big);
            b = dpoly::div_exact(&b, &p_back, big)?;
            if h > 0 {
                let mut prod: Dense = vec![Coeff8::ONE];
                for j in 1..=h {
                    let pj = dpoly::shift(&p, -(j as i128), big);
                    prod = dpoly::mul(&prod, &pj, big);
                }
                c = dpoly::mul(&c, &prod, big);
            }
            updated = true;
            break;
        }
        if !updated {
            break;
        }
    }
    Some((a, b, c))
}

/// Largest non-negative integer root of the dispersion resultant
/// `res_k(a(k), b(k+h))`, or `None` when the resultant has no such root (or
/// is degenerate and the caller should fall back to a degree bound).
fn dispersion_max_root(a: &Dense, b: &Dense, arena: &Arena) -> Option<usize> {
    let big = &arena.base_big;
    let ctx = MPolyCtx::new(2, Ordering::Lex);
    let mut ap = MPoly::new(ctx.clone());
    for (i, &c) in a.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        ap.push_term(&ctx.pack(&[i as u64, 0]), c);
    }
    ap.normalize(arena);
    // b(k + h) = sum_i b_i (k + h)^i, expanded with the binomial theorem.
    let mut bp = MPoly::new(ctx.clone());
    for (i, &c) in b.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        for j in 0..=i {
            let binom = binom_i128(i as i128, j as i128);
            let coeff = c.mul(Coeff8::from_i128(binom, big), big);
            bp.push_term(&ctx.pack(&[j as u64, (i - j) as u64]), coeff);
        }
    }
    bp.normalize(arena);
    if ap.is_empty() || bp.is_empty() {
        return None;
    }
    let res = zym_poly::resultant(&ap, &bp, 0, arena);
    if res.is_empty() {
        return None;
    }
    let coeffs = zym_poly::roots::dense_coeffs_in(&res, 1, arena)?;
    if coeffs.len() <= 1 {
        return None;
    }
    let ctx1 = MPolyCtx::new(1, Ordering::Lex);
    let mut poly = MPoly::new(ctx1.clone());
    for (i, &c) in coeffs.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        poly.push_term(&ctx1.pack(&[i as u64]), c);
    }
    poly.normalize(arena);
    let fac = zym_factor::factor_univariate_z(&poly, 0, arena);
    let mut best: Option<usize> = None;
    for (f, mult) in &fac.factors {
        if *mult != 1 {
            continue;
        }
        let fd = zym_poly::roots::dense_coeffs_in(f, 0, arena)?;
        if fd.len() != 2 {
            continue;
        }
        let lead = fd[1];
        if lead.is_zero(big) {
            continue;
        }
        let root = fd[0].neg(big).div(lead, big)?;
        if !root.is_integer(big) || root.is_negative(big) {
            continue;
        }
        if let Some(v) = root.to_i64(big) {
            let v = v as usize;
            best = Some(best.map_or(v, |prev: usize| prev.max(v)));
        }
    }
    best
}

fn binom_i128(n: i128, k: i128) -> i128 {
    if k < 0 || k > n {
        return 0;
    }
    let mut acc = 1i128;
    let mut i = 0i128;
    while i < k {
        acc = acc * (n - i) / (i + 1);
        i += 1;
    }
    acc
}

/// Solves `a(k) x(k+1) - b(k-1) x(k) = c(k)` for a polynomial `x`.
fn solve_gosper(a: &Dense, b: &Dense, c: &Dense, big: &BigArena) -> Option<Dense> {
    let b_shift = dpoly::shift(b, -1, big);
    let max_degree = dpoly::degree(c)
        .unwrap_or(0)
        .saturating_add(dpoly::degree(a).unwrap_or(0))
        .saturating_add(dpoly::degree(b).unwrap_or(0))
        .saturating_add(2)
        .min(MAX_GOSPER_DEGREE);
    for d in 0..=max_degree {
        // Columns: coefficients of x_0 .. x_d.
        let mut columns: Vec<Dense> = Vec::with_capacity(d + 1);
        for i in 0..=d {
            let shifted_pow = dpoly::pow(&vec![Coeff8::ONE, Coeff8::ONE], i as u32, big);
            let left = dpoly::mul(a, &shifted_pow, big);
            let k_pow = dpoly::pow(&vec![Coeff8::ZERO, Coeff8::ONE], i as u32, big);
            let right = dpoly::mul(&b_shift, &k_pow, big);
            columns.push(dpoly::sub(&left, &right, big));
        }
        let rows = columns
            .iter()
            .map(|col| col.len())
            .max()
            .unwrap_or(0)
            .max(c.len());
        let cols = d + 1;
        if rows < cols {
            continue;
        }
        // Try every square window of equations; a genuine solution satisfies
        // all of them, so the first consistent window is enough.
        for offset in 0..=(rows - cols) {
            let mut m = DenseMatrix::zeros(cols, cols);
            let mut rhs = DenseMatrix::zeros(cols, 1);
            for r in 0..cols {
                let degree = offset + r;
                for col in 0..cols {
                    let v = columns[col].get(degree).copied().unwrap_or(Coeff8::ZERO);
                    m.set(r, col, v);
                }
                let v = c.get(degree).copied().unwrap_or(Coeff8::ZERO);
                rhs.set(r, 0, v);
            }
            let Some((sol, den)) = zym_linalg::solve(&m, &rhs, big) else {
                continue;
            };
            if den.is_zero(big) {
                continue;
            }
            // Verify every equation of the full system: M x == den * c.
            let mut ok = true;
            for degree in 0..rows {
                let mut acc = Coeff8::ZERO;
                for col in 0..cols {
                    let v = columns[col].get(degree).copied().unwrap_or(Coeff8::ZERO);
                    acc = acc.add(v.mul(sol.get(col, 0), big), big);
                }
                let expected = c.get(degree).copied().unwrap_or(Coeff8::ZERO).mul(den, big);
                if !acc.content_eq(expected, big) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut x: Dense = Vec::with_capacity(cols);
            for col in 0..cols {
                x.push(sol.get(col, 0).div(den, big)?);
            }
            return Some(dpoly::trim_vec(x, big));
        }
    }
    None
}
