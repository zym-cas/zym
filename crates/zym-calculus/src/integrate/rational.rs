//! Complete real rational integration.
//!
//! Pipeline: exact division, square-free factorisation, Hermite reduction,
//! real quadratic forms and Rothstein–Trager residues. Irreducible quartic
//! denominators with no real root are factored over a real quadratic field
//! (`x^4 + 1 = (x^2 + sqrt(2)x + 1)(x^2 - sqrt(2)x + 1)`), and palindromic
//! quartics are split over `Q(sqrt(B^2 - 4C + 8))` via `u = x + 1/x`, so the
//! closed form uses only real `log`/`atan` terms.

use zym_core::{Arena, BigArena, Coeff8, ExprId, FunKind, RegionKind, SymbolId};

use zym_poly::ctx::MPolyCtx;
use zym_poly::mpoly::MPoly;
use zym_poly::Ordering;

use crate::dpoly::{self, Dense};
use crate::util;

use super::table::integrate_dense;
use super::verify;

// ----------------------------------------------------------------------
// Rational integration
// ----------------------------------------------------------------------

pub(crate) fn integrate_rational(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let (num, den) = util::split_fraction_structural(arena, expr)
        .unwrap_or_else(|| util::split_fraction(arena, expr));
    if util::is_numeric_one(arena, den) {
        return None;
    }
    // Dense-first cancellation: the generic `cancel` factors polynomials,
    // which is much heavier than a dense GCD on the coefficients this engine
    // is about to use anyway. Symbolic coefficients fall back to `cancel`.
    let direct = {
        let _t = zym_core::stage::timer("int_rat_cancel");
        dpoly::expr_to_dense(arena, num, var).zip(dpoly::expr_to_dense(arena, den, var))
    };
    let (pnum, pden) = if let Some((mut pn, mut pd)) = direct {
        let g = dpoly::gcd(&pn, &pd, big);
        if dpoly::degree(&g).is_some_and(|d| d > 0) {
            pn = dpoly::div_exact(&pn, &g, big)?;
            pd = dpoly::div_exact(&pd, &g, big)?;
        }
        (pn, pd)
    } else {
        let num = {
            let _t = zym_core::stage::timer("int_rat_cancel");
            zym_rules::cancel(arena, num)
        };
        let den = {
            let _t = zym_core::stage::timer("int_rat_cancel");
            zym_rules::cancel(arena, den)
        };
        (
            dpoly::expr_to_dense(arena, num, var)?,
            dpoly::expr_to_dense(arena, den, var)?,
        )
    };
    if pden.is_empty() || dpoly::degree(&pden) == Some(0) {
        return None;
    }
    let (quot, rem) = dpoly::divrem(&pnum, &pden, big)?;
    let mut pieces: Vec<ExprId> = Vec::new();
    if !quot.is_empty() {
        pieces.push(integrate_dense(arena, &quot, var_expr));
    }
    if rem.is_empty() {
        return Some(arena.add(k, &pieces));
    }
    // Square-free factorization, then the CRT partial-fraction decomposition
    // followed by Hermite reduction of every repeated denominator.
    let (unit, factors) = {
        let _t = zym_core::stage::timer("int_rat_squarefree");
        dpoly::squarefree(&pden, big)?
    };
    let d0 = dpoly::scale_div(&pden, unit, big)?;
    let a = dpoly::scale_div(&rem, unit, big)?;
    let mut terms: Vec<(Dense, Dense, usize)> = Vec::new();
    let _decomp = zym_core::stage::timer("int_rat_decompose");
    for (q, m) in &factors {
        let g = dpoly::pow(q, *m as u32, big);
        let h = dpoly::div_exact(&d0, &g, big)?;
        let inv = dpoly::inv_mod(&h, &g, big)?;
        let r = dpoly::rem(&dpoly::mul(&a, &inv, big), &g, big)?;
        let mut temp = r;
        for j in (1..=*m).rev() {
            let (quotient, pj) = dpoly::divrem(&temp, q, big)?;
            if !pj.is_empty() {
                terms.push((pj, q.clone(), j));
            }
            temp = quotient;
        }
    }
    drop(_decomp);
    for (p, q, j) in terms {
        let _t = zym_core::stage::timer("int_rat_partial_term");
        pieces.push(integrate_partial_term(arena, &p, &q, j, var_expr)?);
    }
    Some(arena.add(k, &pieces))
}

/// Integrates one partial fraction `p / q^j` with `q` square-free and
/// `deg p < deg q`.
fn integrate_partial_term(
    arena: &Arena,
    p: &Dense,
    q: &Dense,
    j: usize,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    if j == 1 {
        let _t = zym_core::stage::timer("int_rat_squarefree_term");
        return integrate_squarefree(arena, p, q, var_expr);
    }
    // Hermite step: p/q^j = (s/q^(j-1))' + t/q^(j-1).
    let q_prime = dpoly::derivative(q, big);
    let jm1 = Coeff8::from_i128((j - 1) as i128, big);
    let scaled = dpoly::scale(&q_prime, jm1, big);
    let inv = dpoly::inv_mod(&scaled, q, big)?;
    let mut s = dpoly::mul(p, &inv, big);
    s = dpoly::scale(&s, Coeff8::ONE.neg(big), big);
    s = dpoly::rem(&s, q, big)?;
    let s_prime = dpoly::derivative(&s, big);
    let term_sq = dpoly::mul(&s_prime, q, big);
    let term_mid = dpoly::mul(&s, &q_prime, big);
    let term_mid = dpoly::scale(&term_mid, jm1, big);
    let mut numerator = dpoly::sub(p, &term_sq, big);
    numerator = dpoly::add(&numerator, &term_mid, big);
    let t = dpoly::div_exact(&numerator, q, big)?;
    let s_expr = dpoly::dense_to_expr(arena, k, &s, var_expr);
    let q_expr = dpoly::dense_to_expr(arena, k, q, var_expr);
    let denom = arena.pow(k, q_expr, arena.int(k, (j - 1) as i64));
    let mut pieces = vec![util::div(arena, k, s_expr, denom)];
    if !t.is_empty() {
        pieces.push(integrate_partial_term(arena, &t, q, j - 1, var_expr)?);
    }
    Some(arena.add(k, &pieces))
}

/// Integrates `A/D` where `D` is square-free (and possibly reducible).
fn integrate_squarefree(arena: &Arena, a: &Dense, d: &Dense, var_expr: ExprId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    // Degree 1 and 2 denominators have closed forms in `integrate_prime_power`
    // (the degree-2 log-ratio form is valid whether or not the quadratic
    // splits), so the factorisation pass is unnecessary.
    if let Some(deg) = dpoly::degree(d) {
        if deg <= 2 {
            let a_mod = dpoly::rem(a, d, big)?;
            if a_mod.is_empty() {
                return None;
            }
            return integrate_prime_power(arena, &a_mod, d, var_expr);
        }
    }
    if dpoly::degree(d) == Some(4) {
        if let Some(v) = integrate_biquadratic(arena, a, d, var_expr) {
            let var = zym_core::SymbolId(arena.node(var_expr).payload);
            let target = util::div(
                arena,
                RegionKind::Base,
                dpoly::dense_to_expr(arena, RegionKind::Base, a, var_expr),
                dpoly::dense_to_expr(arena, RegionKind::Base, d, var_expr),
            );
            if verify::numeric_certify(arena, target, v, var)
                || verify::certify(arena, target, v, var)
            {
                return Some(v);
            }
        }
    }
    let mp = dense_to_mpoly(arena, d, 1, 0);
    let fac = zym_factor::factor_univariate_z(&mp, 0, arena);
    let mut pieces: Vec<ExprId> = Vec::new();
    for (f, mult) in &fac.factors {
        if *mult != 1 {
            return None;
        }
        let fp = zym_poly::roots::dense_coeffs_in(f, 0, arena)?;
        if fp.is_empty() {
            continue;
        }
        let d_i = dpoly::div_exact(d, &fp, big)?;
        let inv = dpoly::inv_mod(&d_i, &fp, big)?;
        let a_i = dpoly::rem(&dpoly::mul(a, &inv, big), &fp, big)?;
        if a_i.is_empty() {
            continue;
        }
        pieces.push(integrate_prime_power(arena, &a_i, &fp, var_expr)?);
    }
    if pieces.is_empty() {
        return None;
    }
    Some(arena.add(k, &pieces))
}

/// Integrates `A/p` for a square-free irreducible `p` and `deg A < deg p`.
fn integrate_prime_power(arena: &Arena, a: &Dense, p: &Dense, var_expr: ExprId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let p_expr = dpoly::dense_to_expr(arena, k, p, var_expr);
    match dpoly::degree(p)? {
        1 => {
            let c = a.first().copied().unwrap_or(Coeff8::ZERO);
            let c_expr = arena.intern_int(k, c);
            let lead = arena.intern_int(k, *p.last()?);
            let log = arena.fun(k, FunKind::Log, &[p_expr]);
            Some(util::div(arena, k, arena.mul(k, &[c_expr, log]), lead))
        }
        2 => {
            let a2 = *p.get(2)?;
            let a1 = *p.get(1)?;
            let a0 = *p.get(0)?;
            let a2e = arena.intern_int(k, a2);
            let a1e = arena.intern_int(k, a1);
            let a0e = arena.intern_int(k, a0);
            let two_a = arena.mul(k, &[arena.int(k, 2), a2e]);
            // A = (n1/(2 a2))(2 a2 x + a1) + beta.
            let n1 = arena.intern_int(k, a.get(1).copied().unwrap_or(Coeff8::ZERO));
            let n0 = arena.intern_int(k, a.first().copied().unwrap_or(Coeff8::ZERO));
            let disc = arena.sub(
                k,
                arena.pow(k, a1e, arena.int(k, 2)),
                arena.mul(k, &[arena.int(k, 4), a2e, a0e]),
            );
            let disc = zym_rules::simplify_fast(arena, disc);
            let disc_sign = match util::rational(arena, disc) {
                Some((n, _)) => {
                    if n > 0 {
                        1
                    } else if n < 0 {
                        -1
                    } else {
                        0
                    }
                }
                None => {
                    if arena.ask(disc, zym_core::Predicate::Positive).is_true() {
                        1
                    } else if arena.ask(disc, zym_core::Predicate::Negative).is_true() {
                        -1
                    } else {
                        return None;
                    }
                }
            };
            if disc_sign == 0 {
                return None;
            }
            let alpha = util::div(arena, k, n1, two_a);
            let beta = arena.sub(k, n0, util::div(arena, k, arena.mul(k, &[n1, a1e]), two_a));
            let two_ax_b = arena.add(k, &[arena.mul(k, &[two_a, var_expr]), a1e]);
            let log = arena.fun(k, FunKind::Log, &[p_expr]);
            let log_term = arena.mul(k, &[alpha, log]);
            if disc_sign < 0 {
                let abs_disc = zym_rules::simplify_fast(arena, arena.neg(k, disc));
                let root = arena.fun(k, FunKind::Sqrt, &[abs_disc]);
                let arg = util::div(arena, k, two_ax_b, root);
                let at = arena.fun(k, FunKind::Atan, &[arg]);
                let coef = util::div(arena, k, arena.mul(k, &[arena.int(k, 2), beta]), root);
                Some(arena.add(k, &[log_term, arena.mul(k, &[coef, at])]))
            } else {
                let root = arena.fun(k, FunKind::Sqrt, &[disc]);
                let num = arena.sub(k, two_ax_b, root);
                let den = arena.add(k, &[two_ax_b, root]);
                let l2 = arena.fun(k, FunKind::Log, &[util::div(arena, k, num, den)]);
                let coef = util::div(arena, k, beta, root);
                Some(arena.add(k, &[log_term, arena.mul(k, &[coef, l2])]))
            }
        }
        _ => {
            if let Some(v) = integrate_palindromic_quartic(arena, a, p, var_expr) {
                let var = zym_core::SymbolId(arena.node(var_expr).payload);
                let target = util::div(
                    arena,
                    RegionKind::Base,
                    dpoly::dense_to_expr(arena, RegionKind::Base, a, var_expr),
                    dpoly::dense_to_expr(arena, RegionKind::Base, p, var_expr),
                );
                if verify::numeric_certify(arena, target, v, var) {
                    return Some(v);
                }
            }
            rothstein_trager(arena, a, p, var_expr)
        }
    }
}

/// Rothstein–Trager residues: `R(t) = res_x(D, A - t D')`, then
/// `sum t_i log(gcd(D, A - t_i D'))` for rational roots of `R`.
fn rothstein_trager(arena: &Arena, a: &Dense, d: &Dense, var_expr: ExprId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    let ctx = MPolyCtx::new(2, Ordering::Lex);
    let mut dp = MPoly::new(ctx.clone());
    for (i, &c) in d.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        dp.push_term(&ctx.pack(&[i as u64, 0]), c);
    }
    dp.normalize(arena);
    let d_prime = dpoly::derivative(d, big);
    let mut ap = MPoly::new(ctx.clone());
    for (i, &c) in a.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        ap.push_term(&ctx.pack(&[i as u64, 0]), c);
    }
    for (i, &c) in d_prime.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        ap.push_term(&ctx.pack(&[i as u64, 1]), c.neg(big));
    }
    ap.normalize(arena);
    let res = zym_poly::resultant(&dp, &ap, 0, arena);
    if res.is_empty() {
        return None;
    }
    let rt_coeffs = zym_poly::roots::dense_coeffs_in(&res, 1, arena)?;
    if rt_coeffs.len() <= 1 {
        return None;
    }
    let ctx1 = MPolyCtx::new(1, Ordering::Lex);
    let mut rt = MPoly::new(ctx1.clone());
    for (i, &c) in rt_coeffs.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        rt.push_term(&ctx1.pack(&[i as u64]), c);
    }
    rt.normalize(arena);
    let rfac = zym_factor::factor_univariate_z(&rt, 0, arena);
    let mut pieces: Vec<ExprId> = Vec::new();
    for (f, mult) in &rfac.factors {
        if *mult != 1 {
            return None;
        }
        let fd = zym_poly::roots::dense_coeffs_in(f, 0, arena)?;
        match fd.len() {
            2 => {
                let t_val = Coeff8::ONE.div(fd[1], big)?.mul(fd[0].neg(big), big);
                let cand = dpoly::sub(a, &dpoly::scale(&d_prime, t_val, big), big);
                let g = dpoly::gcd(d, &cand, big);
                if dpoly::degree(&g).map(|x| x >= 1).unwrap_or(false) {
                    let g_expr = dpoly::dense_to_expr(arena, k, &g, var_expr);
                    let log = arena.fun(k, FunKind::Log, &[g_expr]);
                    pieces.push(arena.mul(k, &[arena.intern_int(k, t_val), log]));
                }
            }
            3 => pieces.push(rt_conjugate_pair(arena, a, d, &fd, var_expr)?),
            _ => return None,
        }
    }
    if pieces.is_empty() {
        return None;
    }
    Some(arena.add(k, &pieces))
}

pub(crate) fn dense_to_mpoly(arena: &Arena, poly: &Dense, nvars: usize, var: usize) -> MPoly {
    let big = &arena.base_big;
    let n = nvars.max(1);
    let ctx = MPolyCtx::new(n, Ordering::Lex);
    let mut p = MPoly::new(ctx.clone());
    let mut vars = vec![0u64; n];
    for (i, &c) in poly.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        vars.fill(0);
        vars[var] = i as u64;
        p.push_term(&ctx.pack(&vars), c);
    }
    p.normalize(arena);
    p
}

// ----------------------------------------------------------------------
// Real biquadratic quartics over Q(sqrt(d))
// ----------------------------------------------------------------------

fn isqrt_i128(x: i128) -> Option<i128> {
    if x < 0 {
        return None;
    }
    if x < 2 {
        return Some(x);
    }
    let mut r = (x as f64).sqrt() as i128;
    while (r + 1).checked_mul(r + 1).is_some_and(|v| v <= x) {
        r += 1;
    }
    while r.checked_mul(r).is_some_and(|v| v > x) {
        r -= 1;
    }
    if r.checked_mul(r) == Some(x) {
        Some(r)
    } else {
        None
    }
}

/// Exact rational square root.
fn rational_sqrt(c: Coeff8, big: &BigArena) -> Option<Coeff8> {
    let (n, d) = util::coeff_rat(big, c)?;
    if n < 0 || d <= 0 {
        return None;
    }
    Some(Coeff8::from_rat_i128(isqrt_i128(n)?, isqrt_i128(d)?, big)?)
}

fn qf_from_expr(arena: &Arena, k: RegionKind, q: Qf, sqrt_d: ExprId, var_expr: ExprId) -> ExprId {
    let a = arena.intern_int(k, q.a);
    let b = arena.intern_int(k, q.b);
    let _ = var_expr;
    arena.add(k, &[a, arena.mul(k, &[b, sqrt_d])])
}

/// Integrates `A / (x^4 + p x^2 + q)` with `q` a rational square and no real
/// roots, using the real factorisation
/// `(x^2 + s x + t)(x^2 - s x + t)` over `Q(sqrt(2t - p))`.
fn integrate_biquadratic(
    arena: &Arena,
    a_poly: &Dense,
    d_poly: &Dense,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    if d_poly.len() != 5 || a_poly.len() > 4 {
        return None;
    }
    if !d_poly[3].is_zero(big) || !d_poly[1].is_zero(big) {
        return None;
    }
    let a4 = d_poly[4];
    let a0 = d_poly[0];
    if a4.is_zero(big) || a0.is_zero(big) {
        return None;
    }
    let inv4 = Coeff8::ONE.div(a4, big)?;
    let p = d_poly[2].mul(inv4, big);
    let q = a0.mul(inv4, big);
    let disc = p
        .mul(p, big)
        .sub(Coeff8::from_i128(4, big).mul(q, big), big);
    if !disc.is_negative(big) {
        // Real roots or a rational split: the generic factor path handles it.
        return None;
    }
    let t = rational_sqrt(q, big)?; // phi^2 = q, t = phi
    let s2 = Coeff8::from_i128(2, big).mul(t, big).sub(p, big);
    if !s2.is_positive(big) || rational_sqrt(s2, big).is_some() {
        return None;
    }
    let sqrt_d = arena.fun(k, FunKind::Sqrt, &[arena.intern_int(k, s2)]);
    let ctx = QfCtx { big, d: s2 };
    let half = Coeff8::ONE.div(Coeff8::from_i128(2, big), big)?;
    let s_qf = Qf {
        a: Coeff8::ZERO,
        b: Coeff8::ONE,
    };
    let a3 = a_poly.get(3).copied().unwrap_or(Coeff8::ZERO);
    let a2 = a_poly.get(2).copied().unwrap_or(Coeff8::ZERO);
    let a1 = a_poly.get(1).copied().unwrap_or(Coeff8::ZERO);
    let a0n = a_poly.first().copied().unwrap_or(Coeff8::ZERO);
    // P1 = (a + b sqrt(d)) x + (c + e sqrt(d)).
    let ca = half.mul(a3, big);
    let cc = a0n.mul(half, big).div(t, big)?;
    let cb = cc.sub(half.mul(a2, big), big).div(s2, big)?;
    let ce = ca.mul(t, big).sub(half.mul(a1, big), big).div(s2, big)?;
    let alpha = Qf { a: ca, b: cb };
    let beta = Qf { a: cc, b: ce };
    // k = t - s^2/4 must have a square root in Q(sqrt(d)).
    let quarter = Coeff8::ONE.div(Coeff8::from_i128(4, big), big)?;
    let k_val = t.sub(s2.mul(quarter, big), big);
    if !k_val.is_positive(big) {
        return None;
    }
    let sqrt_k = if let Some(u) = rational_sqrt(k_val, big) {
        Qf {
            a: u,
            b: Coeff8::ZERO,
        }
    } else if let Some(v) = rational_sqrt(k_val.div(s2, big)?, big) {
        Qf {
            a: Coeff8::ZERO,
            b: v,
        }
    } else {
        return None;
    };
    let half_alpha_s = ctx.mul(alpha, s_qf);
    let half_alpha_s = Qf {
        a: half_alpha_s.a.mul(half, big),
        b: half_alpha_s.b.mul(half, big),
    };
    let atan_num = ctx.sub(beta, half_alpha_s);
    let atan_coef = ctx.div(atan_num, sqrt_k)?;
    let alpha_conj = Qf {
        a: alpha.a,
        b: alpha.b.neg(big),
    };
    let half_alpha_conj_s = ctx.mul(alpha_conj, s_qf);
    let half_alpha_conj_s = Qf {
        a: half_alpha_conj_s.a.mul(half, big),
        b: half_alpha_conj_s.b.mul(half, big),
    };
    let atan_num2 = ctx.add(beta, half_alpha_conj_s);
    let atan_coef2 = ctx.div(atan_num2, sqrt_k)?;
    let log_coef = Qf {
        a: alpha.a.mul(half, big),
        b: alpha.b.mul(half, big),
    };
    let log_coef_conj = Qf {
        a: log_coef.a,
        b: log_coef.b.neg(big),
    };

    let t_expr = arena.intern_int(k, t);
    let x2 = arena.pow(k, var_expr, arena.int(k, 2));
    let sx = arena.mul(k, &[sqrt_d, var_expr]);
    let f1 = arena.add(k, &[x2, sx, t_expr]);
    let f2 = arena.sub(k, arena.add(k, &[x2, t_expr]), sx);
    let half_s = arena.mul(k, &[arena.rat(k, 1, 2), sqrt_d]);
    let arg1 = util::div(
        arena,
        k,
        arena.add(k, &[var_expr, half_s]),
        qf_from_expr(arena, k, sqrt_k, sqrt_d, var_expr),
    );
    let arg2 = util::div(
        arena,
        k,
        arena.sub(k, var_expr, half_s),
        qf_from_expr(arena, k, sqrt_k, sqrt_d, var_expr),
    );
    let ln1 = arena.fun(k, FunKind::Log, &[f1]);
    let ln2 = arena.fun(k, FunKind::Log, &[f2]);
    let at1 = arena.fun(k, FunKind::Atan, &[arg1]);
    let at2 = arena.fun(k, FunKind::Atan, &[arg2]);
    let ca1 = qf_from_expr(arena, k, atan_coef, sqrt_d, var_expr);
    let ca2 = qf_from_expr(arena, k, atan_coef2, sqrt_d, var_expr);
    let log_expr = if log_coef.a.is_zero(big) {
        // `b sqrt(d) (ln F1 - ln F2)`; the ratio keeps the limit finite at
        // infinity (the separate logarithms diverge).
        let ratio = util::div(arena, k, f1, f2);
        let ln_ratio = arena.fun(k, FunKind::Log, &[ratio]);
        let coeff = qf_from_expr(
            arena,
            k,
            Qf {
                a: Coeff8::ZERO,
                b: log_coef.b,
            },
            sqrt_d,
            var_expr,
        );
        arena.mul(k, &[coeff, ln_ratio])
    } else {
        let cl1 = qf_from_expr(arena, k, log_coef, sqrt_d, var_expr);
        let cl2 = qf_from_expr(arena, k, log_coef_conj, sqrt_d, var_expr);
        arena.add(k, &[arena.mul(k, &[cl1, ln1]), arena.mul(k, &[cl2, ln2])])
    };
    let _ = (ln1, ln2);
    Some(arena.add(
        k,
        &[
            log_expr,
            arena.mul(k, &[ca1, at1]),
            arena.mul(k, &[ca2, at2]),
        ],
    ))
}

// ----------------------------------------------------------------------
// Rothstein–Trager conjugate pairs over Q(sqrt(d))
// ----------------------------------------------------------------------

/// Element `a + b*sqrt(d)` of a quadratic field.
#[derive(Clone, Copy)]
struct Qf {
    a: Coeff8,
    b: Coeff8,
}

struct QfCtx<'a> {
    big: &'a BigArena,
    d: Coeff8,
}

impl QfCtx<'_> {
    fn add(&self, x: Qf, y: Qf) -> Qf {
        Qf {
            a: x.a.add(y.a, self.big),
            b: x.b.add(y.b, self.big),
        }
    }

    fn sub(&self, x: Qf, y: Qf) -> Qf {
        Qf {
            a: x.a.sub(y.a, self.big),
            b: x.b.sub(y.b, self.big),
        }
    }

    fn mul(&self, x: Qf, y: Qf) -> Qf {
        // (a + b r)(c + e r) = (ac + d be) + (ae + bc) r
        let ac = x.a.mul(y.a, self.big);
        let be = x.b.mul(y.b, self.big);
        let ae = x.a.mul(y.b, self.big);
        let bc = x.b.mul(y.a, self.big);
        Qf {
            a: ac.add(self.d.mul(be, self.big), self.big),
            b: ae.add(bc, self.big),
        }
    }

    fn inv(&self, x: Qf) -> Option<Qf> {
        // 1/(a + b r) = (a - b r) / (a^2 - d b^2)
        let a2 = x.a.mul(x.a, self.big);
        let b2 = x.b.mul(x.b, self.big);
        let norm = a2.sub(self.d.mul(b2, self.big), self.big);
        if norm.is_zero(self.big) {
            return None;
        }
        Some(Qf {
            a: x.a.div(norm, self.big)?,
            b: x.b.neg(self.big).div(norm, self.big)?,
        })
    }

    fn div(&self, x: Qf, y: Qf) -> Option<Qf> {
        let inv = self.inv(y)?;
        Some(self.mul(x, inv))
    }

    fn is_zero(&self, x: Qf) -> bool {
        x.a.is_zero(self.big) && x.b.is_zero(self.big)
    }
}

fn qf_trim(mut p: Vec<Qf>, ctx: &QfCtx<'_>) -> Vec<Qf> {
    while p.last().map(|e| ctx.is_zero(*e)).unwrap_or(false) {
        p.pop();
    }
    p
}

fn qf_degree(p: &[Qf]) -> Option<usize> {
    if p.is_empty() {
        None
    } else {
        Some(p.len() - 1)
    }
}

fn qf_divrem(a: &[Qf], b: &[Qf], ctx: &QfCtx<'_>) -> Option<(Vec<Qf>, Vec<Qf>)> {
    if b.is_empty() {
        return None;
    }
    let db = b.len() - 1;
    let mut r = a.to_vec();
    if r.len() <= db {
        return Some((Vec::new(), qf_trim(r, ctx)));
    }
    let mut q = vec![
        Qf {
            a: Coeff8::ZERO,
            b: Coeff8::ZERO
        };
        r.len() - db
    ];
    let lead = b[db];
    while r.len() > db {
        let dr = r.len() - 1;
        let factor = ctx.div(r[dr], lead)?;
        q[dr - db] = factor;
        let offset = dr - db;
        for i in 0..=db {
            let sub = ctx.mul(factor, b[i]);
            r[offset + i] = ctx.sub(r[offset + i], sub);
        }
        r = qf_trim(r, ctx);
    }
    Some((qf_trim(q, ctx), qf_trim(r, ctx)))
}

fn qf_monic(a: &[Qf], ctx: &QfCtx<'_>) -> Option<Vec<Qf>> {
    let lead = *a.last()?;
    let inv = ctx.inv(lead)?;
    Some(qf_trim(
        a.iter().map(|&c| ctx.mul(c, inv)).collect::<Vec<_>>(),
        ctx,
    ))
}

fn qf_gcd(a: &[Qf], b: &[Qf], ctx: &QfCtx<'_>) -> Option<Vec<Qf>> {
    let mut r0 = qf_trim(a.to_vec(), ctx);
    let mut r1 = qf_trim(b.to_vec(), ctx);
    while !r1.is_empty() {
        let (_, r) = qf_divrem(&r0, &r1, ctx)?;
        r0 = r1;
        r1 = r;
    }
    if r0.is_empty() {
        Some(Vec::new())
    } else {
        qf_monic(&r0, ctx)
    }
}

fn dense_to_qf(poly: &Dense) -> Vec<Qf> {
    poly.iter()
        .map(|&c| Qf {
            a: c,
            b: Coeff8::ZERO,
        })
        .collect()
}

fn qf_poly_mul(a: &[Qf], b: &[Qf], ctx: &QfCtx<'_>) -> Vec<Qf> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let mut out = vec![
        Qf {
            a: Coeff8::ZERO,
            b: Coeff8::ZERO
        };
        a.len() + b.len() - 1
    ];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] = ctx.add(out[i + j], ctx.mul(x, y));
        }
    }
    qf_trim(out, ctx)
}

fn qf_to_expr(arena: &Arena, v: Qf, sqrt_d: ExprId) -> ExprId {
    let k = RegionKind::Base;
    let a = arena.intern_int(k, v.a);
    if v.b.is_zero(&arena.base_big) {
        return a;
    }
    let b = arena.intern_int(k, v.b);
    arena.add(k, &[a, arena.mul(k, &[b, sqrt_d])])
}

fn qf_to_f64(v: Qf, field: Coeff8, big: &BigArena) -> Option<f64> {
    let (an, ad) = util::coeff_rat(big, v.a)?;
    let (bn, bd) = util::coeff_rat(big, v.b)?;
    let (dn, dd) = util::coeff_rat(big, field)?;
    let root = (dn as f64 / dd as f64).sqrt();
    Some(an as f64 / ad as f64 + (bn as f64 / bd as f64) * root)
}

/// Integrates `(u x + v)/(x^2 + p x + q)` over `Q(sqrt(field))`, returning
/// the real log/atan form.
fn integrate_qf_quadratic(
    arena: &Arena,
    p: &[Qf],
    q: &[Qf],
    ctx: &QfCtx<'_>,
    sqrt_field: ExprId,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    if q.len() != 3 || p.len() > 2 {
        return None;
    }
    let big = ctx.big;
    let zero = Qf {
        a: Coeff8::ZERO,
        b: Coeff8::ZERO,
    };
    let u = p.get(1).copied().unwrap_or(zero);
    let v = p.first().copied().unwrap_or(zero);
    let pcoef = q[1];
    let q0 = q[0];
    let four = Qf {
        a: Coeff8::from_i128(4, big),
        b: Coeff8::ZERO,
    };
    let delta = ctx.sub(ctx.mul(pcoef, pcoef), ctx.mul(four, q0));
    if ctx.is_zero(delta) {
        return None;
    }
    // Real quadratic factor: sign from the high-precision coefficient values.
    let delta_f = qf_to_f64(delta, ctx.d, big)?;
    if delta_f.abs() < 1e-12 {
        return None;
    }
    let p_expr = qf_to_expr(arena, pcoef, sqrt_field);
    let q0_expr = qf_to_expr(arena, q0, sqrt_field);
    let x2 = arena.pow(k, var_expr, arena.int(k, 2));
    let quad = arena.add(k, &[x2, arena.mul(k, &[p_expr, var_expr]), q0_expr]);
    let log_coeff = ctx.mul(
        u,
        Qf {
            a: Coeff8::ONE.div(Coeff8::from_i128(2, big), big)?,
            b: Coeff8::ZERO,
        },
    );
    let log_term = arena.mul(
        k,
        &[
            qf_to_expr(arena, log_coeff, sqrt_field),
            arena.fun(k, FunKind::Log, &[quad]),
        ],
    );
    let two_x = arena.mul(k, &[arena.int(k, 2), var_expr]);
    let lin = arena.add(k, &[two_x, p_expr]);
    let rest = ctx.sub(
        v,
        ctx.mul(
            ctx.mul(u, pcoef),
            Qf {
                a: Coeff8::ONE.div(Coeff8::from_i128(2, big), big)?,
                b: Coeff8::ZERO,
            },
        ),
    );
    let res = if delta_f < 0.0 {
        let neg_delta = qf_to_expr(arena, ctx.sub(zero, delta), sqrt_field);
        let root = arena.fun(k, FunKind::Sqrt, &[neg_delta]);
        let arg = util::div(arena, k, lin, root);
        let at = arena.fun(k, FunKind::Atan, &[arg]);
        let coef = util::div(
            arena,
            k,
            arena.mul(k, &[arena.int(k, 2), qf_to_expr(arena, rest, sqrt_field)]),
            root,
        );
        arena.mul(k, &[coef, at])
    } else {
        let delta_expr = qf_to_expr(arena, delta, sqrt_field);
        let root = arena.fun(k, FunKind::Sqrt, &[delta_expr]);
        let num = arena.sub(k, lin, root);
        let den = arena.add(k, &[lin, root]);
        let ratio = util::div(arena, k, num, den);
        let lg = arena.fun(k, FunKind::Log, &[ratio]);
        util::div(
            arena,
            k,
            arena.mul(k, &[qf_to_expr(arena, rest, sqrt_field), lg]),
            root,
        )
    };
    Some(arena.add(k, &[log_term, res]))
}

/// Real integration of a palindromic quartic
/// `x^4 + B x^3 + C x^2 + B x + 1` via `u = x + 1/x`:
/// `(x^2 - u1 x + 1)(x^2 - u2 x + 1)` with
/// `u1,u2 = (-B +/- sqrt(B^2 - 4C + 8))/2`, then CRT partial fractions over
/// `Q(sqrt(B^2 - 4C + 8))`.
fn integrate_palindromic_quartic(
    arena: &Arena,
    a_poly: &Dense,
    d_poly: &Dense,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    if d_poly.len() != 5 || a_poly.len() > 5 {
        return None;
    }
    let a4 = d_poly[4];
    let inv4 = Coeff8::ONE.div(a4, big)?;
    let b = d_poly[3].mul(inv4, big);
    let c2 = d_poly[2].mul(inv4, big);
    let b1 = d_poly[1].mul(inv4, big);
    let c0 = d_poly[0].mul(inv4, big);
    if !b.content_eq(b1, big) || !c0.content_eq(Coeff8::ONE, big) {
        return None;
    }
    // disc = B^2 - 4(C-2)
    let disc = b.mul(b, big).sub(
        Coeff8::from_i128(4, big).mul(c2.sub(Coeff8::from_i128(2, big), big), big),
        big,
    );
    if disc.is_zero(big) {
        return None;
    }
    let (dn, _dd) = util::coeff_rat(big, disc)?;
    if dn <= 0 {
        return None;
    }
    let sqrt_field = arena.fun(k, FunKind::Sqrt, &[arena.intern_int(k, disc)]);
    let ctx = QfCtx { big, d: disc };
    let half = Coeff8::ONE.div(Coeff8::from_i128(2, big), big)?;
    let neg_half_b = Qf {
        a: b.neg(big).mul(half, big),
        b: Coeff8::ZERO,
    };
    let u1 = Qf {
        a: neg_half_b.a,
        b: half,
    };
    let u2 = Qf {
        a: neg_half_b.a,
        b: half.neg(big),
    };
    let one = Qf {
        a: Coeff8::ONE,
        b: Coeff8::ZERO,
    };
    let q1 = vec![
        one,
        ctx.sub(
            Qf {
                a: Coeff8::ZERO,
                b: Coeff8::ZERO,
            },
            u1,
        ),
        one,
    ];
    let q2 = vec![
        one,
        ctx.sub(
            Qf {
                a: Coeff8::ZERO,
                b: Coeff8::ZERO,
            },
            u2,
        ),
        one,
    ];
    // Numerical sanity: q1*q2 must reproduce the monic quartic.
    let prod = qf_poly_mul(&q1, &q2, &ctx);
    let target = [Coeff8::ONE, b, c2, b, Coeff8::ONE];
    if prod.len() != 5 {
        return None;
    }
    for (idx, &want) in target.iter().enumerate() {
        let d = ctx.sub(
            prod[idx],
            Qf {
                a: want,
                b: Coeff8::ZERO,
            },
        );
        if !ctx.is_zero(d) {
            return None;
        }
    }
    let a_qf = dense_to_qf(a_poly);
    // Exact 4x4 solve for A = P1 q2 + P2 q1 over Q(sqrt(disc)).
    // Columns are (a1, b1, a2, b2) for P1 = a1 x + b1, P2 = a2 x + b2.
    let zero = Qf {
        a: Coeff8::ZERO,
        b: Coeff8::ZERO,
    };
    let xq2 = [zero, q2[0], q2[1], q2[2]];
    let q2c = [q2[0], q2[1], q2[2], zero];
    let xq1 = [zero, q1[0], q1[1], q1[2]];
    let q1c = [q1[0], q1[1], q1[2], zero];
    let columns = [xq2, q2c, xq1, q1c];
    let mut m = [[zero; 4]; 4];
    for row in 0..4 {
        for col in 0..4 {
            m[row][col] = columns[col][row];
        }
    }
    let mut rhs = [zero; 4];
    for (row, slot) in rhs.iter_mut().enumerate() {
        *slot = a_qf.get(row).copied().unwrap_or(zero);
    }
    for col in 0..4 {
        let Some(pivot) = (col..4).find(|&r| !ctx.is_zero(m[r][col])) else {
            return None;
        };
        if pivot != col {
            m.swap(pivot, col);
            rhs.swap(pivot, col);
        }
        let inv = ctx.inv(m[col][col])?;
        for j in col..4 {
            m[col][j] = ctx.mul(m[col][j], inv);
        }
        rhs[col] = ctx.mul(rhs[col], inv);
        for r in 0..4 {
            if r == col || ctx.is_zero(m[r][col]) {
                continue;
            }
            let factor = m[r][col];
            for j in col..4 {
                let sub = ctx.mul(factor, m[col][j]);
                m[r][j] = ctx.sub(m[r][j], sub);
            }
            let sub = ctx.mul(factor, rhs[col]);
            rhs[r] = ctx.sub(rhs[r], sub);
        }
    }
    // Verify the solution on every coefficient of the quartic.
    for row in 0..4 {
        let mut acc = zero;
        for col in 0..4 {
            acc = ctx.add(acc, ctx.mul(columns[col][row], rhs[col]));
        }
        if !ctx.is_zero(ctx.sub(acc, a_qf.get(row).copied().unwrap_or(zero))) {
            return None;
        }
    }
    let p1 = qf_trim(vec![rhs[1], rhs[0]], &ctx);
    let p2 = qf_trim(vec![rhs[3], rhs[2]], &ctx);
    let first = integrate_qf_quadratic(arena, &p1, &q1, &ctx, sqrt_field, var_expr);
    let second = integrate_qf_quadratic(arena, &p2, &q2, &ctx, sqrt_field, var_expr);
    let first = first?;
    let second = second?;
    Some(arena.add(k, &[first, second]))
}

/// Conjugate-pair contribution of a quadratic Rothstein–Trager factor.
///
/// For `t^2 + p t + q` with `d = p^2 - 4q < 0`, the two complex roots give
/// `t+ log(v+) + t- log(v-)`, whose real form is
/// `-(p/2) log(u^2 + delta w^2) - sqrt(delta) atan(sqrt(delta) w / u)`, where
/// `v+ = u + i sqrt(delta) w` is the gcd over `Q(sqrt(d))`.
fn rt_conjugate_pair(
    arena: &Arena,
    a: &Dense,
    d_poly: &Dense,
    fd: &Dense,
    var_expr: ExprId,
) -> Option<ExprId> {
    let k = RegionKind::Base;
    let big = &arena.base_big;
    if fd.len() != 3 {
        return None;
    }
    let lead = fd[2];
    let p = fd[1].div(lead, big)?;
    let q = fd[0].div(lead, big)?;
    let disc = p
        .mul(p, big)
        .sub(Coeff8::from_i128(4, big).mul(q, big), big);
    // Only a negative discriminant gives a complex-conjugate pair.
    if !disc.is_negative(big) {
        return None;
    }
    let ctx = QfCtx { big, d: disc };
    let half = Coeff8::ONE.div(Coeff8::from_i128(2, big), big)?;
    let t_plus = Qf {
        a: p.div(Coeff8::from_i128(-2, big), big)?,
        b: half,
    };
    let d_prime = dpoly::derivative(d_poly, big);
    let mut cand: Vec<Qf> = a
        .iter()
        .map(|&c| Qf {
            a: c,
            b: Coeff8::ZERO,
        })
        .collect();
    if cand.len() < d_prime.len() {
        cand.resize(
            d_prime.len(),
            Qf {
                a: Coeff8::ZERO,
                b: Coeff8::ZERO,
            },
        );
    }
    for (i, &c) in d_prime.iter().enumerate() {
        let scaled = Qf {
            a: c.mul(t_plus.a, big),
            b: c.mul(t_plus.b, big),
        };
        cand[i] = ctx.sub(cand[i], scaled);
    }
    let d_qf = dense_to_qf(d_poly);
    let g = qf_gcd(&d_qf, &cand, &ctx)?;
    if !qf_degree(&g).map(|x| x >= 1).unwrap_or(false) {
        return None;
    }
    let u: Dense = g.iter().map(|e| e.a).collect();
    let w: Dense = g.iter().map(|e| e.b).collect();
    if u.is_empty() || dpoly::degree(&u) == Some(0) && u[0].is_zero(big) {
        return None;
    }
    let u_expr = dpoly::dense_to_expr(arena, k, &u, var_expr);
    let w_expr = dpoly::dense_to_expr(arena, k, &w, var_expr);
    let delta = disc.neg(big);
    let delta_expr = arena.intern_int(k, delta);
    let sqrt_delta = arena.fun(k, FunKind::Sqrt, &[delta_expr]);
    // log(u^2 + delta w^2)
    let u2 = arena.pow(k, u_expr, arena.int(k, 2));
    let w2 = arena.pow(k, w_expr, arena.int(k, 2));
    let log_arg = arena.add(k, &[u2, arena.mul(k, &[delta_expr, w2])]);
    let log_term = arena.fun(k, FunKind::Log, &[log_arg]);
    let p_expr = arena.intern_int(k, p);
    let log_coef = arena.neg(k, util::div(arena, k, p_expr, arena.int(k, 2)));
    // atan(sqrt(delta) w / u)
    let arg = util::div(arena, k, arena.mul(k, &[sqrt_delta, w_expr]), u_expr);
    let at = arena.fun(k, FunKind::Atan, &[arg]);
    Some(arena.add(
        k,
        &[
            arena.mul(k, &[log_coef, log_term]),
            arena.neg(k, arena.mul(k, &[sqrt_delta, at])),
        ],
    ))
}

#[cfg(test)]
mod rt_tests {
    use super::*;
    use zym_core::{Arena, Coeff8};

    /// Synthetic conjugate-pair check.
    ///
    /// `D = x^2 + 1`, `A = -2`, `f(t) = t^2 + 1` (roots `+i`, `-i`). The gcd of
    /// `D` and `A - i D'` over `Q(i)` is `x - i`, whose pair contribution has
    /// derivative `-2/(x^2+1)`; the returned real form must match it exactly.
    #[test]
    fn conjugate_pair_matches_pair_derivative() {
        let arena = Arena::new(1);
        let big = &arena.base_big;
        let x = arena.symbol("x");
        let xe = arena.intern_sym(RegionKind::Base, x);
        let int = |v: i64| arena.int(RegionKind::Base, v);
        let d: Dense = vec![
            Coeff8::from_i128(1, big),
            Coeff8::ZERO,
            Coeff8::from_i128(1, big),
        ];
        let a: Dense = vec![Coeff8::from_i128(-2, big)];
        let f: Dense = vec![
            Coeff8::from_i128(1, big),
            Coeff8::ZERO,
            Coeff8::from_i128(1, big),
        ];
        let out = rt_conjugate_pair(&arena, &a, &d, &f, xe).expect("pair contribution");
        let deriv = zym_rules::diff(&arena, out, x);
        let expected = arena.mul(
            RegionKind::Base,
            &[
                int(-2),
                arena.pow(
                    RegionKind::Base,
                    arena.add(
                        RegionKind::Base,
                        &[arena.pow(RegionKind::Base, xe, int(2)), int(1)],
                    ),
                    int(-1),
                ),
            ],
        );
        let diff = arena.sub(RegionKind::Base, deriv, expected);
        let diff = zym_rules::simplify_fast(&arena, zym_rules::expand(&arena, diff));
        let diff = zym_rules::together(&arena, diff);
        let diff = zym_rules::cancel(&arena, diff);
        let diff = zym_rules::apart(&arena, diff, x);
        let diff = zym_rules::simplify_fast(&arena, diff);
        assert_eq!(diff, ExprId::ZERO, "pair derivative mismatch");
    }
}
