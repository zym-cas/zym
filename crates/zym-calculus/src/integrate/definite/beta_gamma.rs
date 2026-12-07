//! Engine 2: Euler Beta/Gamma kernels and parametric differentiation.

use zym_core::{Arena, Coeff8, ExprId, FunKind, Op, RegionKind, SymbolId};

use crate::util;

use super::special_values as sv;
use super::{base_exp, factors_of, is_pos_inf, is_zero_expr, log_power};

// ----------------------------------------------------------------------
// Log-derivative polynomials
// ----------------------------------------------------------------------

/// A polynomial in `psi^(m)(argument)` atoms. `side` selects the argument.
#[derive(Clone)]
struct LogPoly {
    terms: Vec<(Coeff8, Vec<(u8, u32)>)>,
}

impl LogPoly {
    fn one(_big: &zym_core::BigArena) -> Self {
        Self {
            terms: vec![(Coeff8::ONE, Vec::new())],
        }
    }

    fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    fn mul(&self, other: &Self, big: &zym_core::BigArena) -> Self {
        let mut terms: Vec<(Coeff8, Vec<(u8, u32)>)> = Vec::new();
        for (ca, ma) in &self.terms {
            for (cb, mb) in &other.terms {
                let mut mono = ma.clone();
                mono.extend_from_slice(mb);
                mono.sort_unstable();
                let coeff = ca.mul(*cb, big);
                if let Some(entry) = terms.iter_mut().find(|(_, m)| *m == mono) {
                    entry.0 = entry.0.add(coeff, big);
                } else {
                    terms.push((coeff, mono));
                }
            }
        }
        terms.retain(|(c, _)| !c.is_zero(big));
        Self { terms }
    }

    fn add(&mut self, other: &Self, big: &zym_core::BigArena) {
        for (c, m) in &other.terms {
            if let Some(entry) = self.terms.iter_mut().find(|(_, mm)| mm == m) {
                entry.0 = entry.0.add(*c, big);
            } else {
                self.terms.push((*c, m.clone()));
            }
        }
        self.terms.retain(|(c, _)| !c.is_zero(big));
    }
}

fn psi_atom(arena: &Arena, side: u8, order: u32, args: &[ExprId; 3]) -> ExprId {
    sv::polygamma(arena, order, args[side as usize])
}

fn lp_expr(arena: &Arena, p: &LogPoly, args: &[ExprId; 3]) -> ExprId {
    let mut terms = Vec::new();
    for (coeff, mono) in &p.terms {
        if coeff.is_zero(&arena.base_big) {
            continue;
        }
        let ce = arena.intern_int(RegionKind::Base, *coeff);
        let mut factors = vec![ce];
        for &(side, order) in mono {
            factors.push(psi_atom(arena, side, order, args));
        }
        terms.push(arena.mul(RegionKind::Base, &factors));
    }
    arena.add(RegionKind::Base, &terms)
}

// Forward derivative of a polynomial in psi atoms.
fn deriv_p(arena: &Arena, p: &LogPoly) -> LogPoly {
    let big = &arena.base_big;
    let mut out = LogPoly::zero();
    for (c, mono) in &p.terms {
        for (which, _order) in mono {
            if *which == 0 || *which == 2 {
                let mut m = mono.clone();
                if let Some(slot) = m.iter_mut().find(|(s, _)| s == which) {
                    slot.1 += 1;
                }
                out.add(
                    &LogPoly {
                        terms: vec![(*c, m)],
                    },
                    big,
                );
            }
        }
    }
    out
}

fn deriv_q(arena: &Arena, p: &LogPoly) -> LogPoly {
    let big = &arena.base_big;
    let mut out = LogPoly::zero();
    for (c, mono) in &p.terms {
        for (which, _order) in mono {
            if *which == 1 || *which == 2 {
                let mut m = mono.clone();
                if let Some(slot) = m.iter_mut().find(|(s, _)| s == which) {
                    slot.1 += 1;
                }
                out.add(
                    &LogPoly {
                        terms: vec![(*c, m)],
                    },
                    big,
                );
            }
        }
    }
    out
}

fn deriv_s(arena: &Arena, p: &LogPoly) -> LogPoly {
    // d/ds psi^(m)(s) = psi^(m+1)(s); d/ds psi^(m)(q-s) = -psi^(m+1)(q-s).
    let big = &arena.base_big;
    let mut out = LogPoly::zero();
    for (c, mono) in &p.terms {
        for (which, _order) in mono {
            let mut m = mono.clone();
            if let Some(slot) = m.iter_mut().find(|(s, _)| s == which) {
                slot.1 += 1;
            }
            let coeff = if *which == 1 { c.neg(big) } else { *c };
            out.add(
                &LogPoly {
                    terms: vec![(coeff, m)],
                },
                big,
            );
        }
    }
    out
}

fn psi0_expr(arena: &Arena, args: &[ExprId; 3]) -> (LogPoly, LogPoly, LogPoly) {
    let big = &arena.base_big;
    // F_p = psi(p) - psi(p+q), F_q = psi(q) - psi(p+q)
    let p_atom = LogPoly {
        terms: vec![(Coeff8::ONE, vec![(0u8, 0u32)])],
    };
    let q_atom = LogPoly {
        terms: vec![(Coeff8::ONE, vec![(1u8, 0u32)])],
    };
    let pq_atom = LogPoly {
        terms: vec![(Coeff8::ONE, vec![(2u8, 0u32)])],
    };
    let mut fp = p_atom.clone();
    fp.add(
        &LogPoly {
            terms: vec![(Coeff8::ONE.neg(big), vec![(2u8, 0u32)])],
        },
        big,
    );
    let mut fq = q_atom;
    fq.add(
        &LogPoly {
            terms: vec![(Coeff8::ONE.neg(big), vec![(2u8, 0u32)])],
        },
        big,
    );
    let _ = args;
    (fp, fq, pq_atom)
}

fn beta_derivative(arena: &Arena, p: ExprId, q: ExprId, j: u32, k: u32) -> ExprId {
    let big = &arena.base_big;
    let args = [p, q, arena.add(RegionKind::Base, &[p, q])];
    let (fp, fq, _) = psi0_expr(arena, &args);
    let mut poly = LogPoly::one(big);
    for _ in 0..j {
        let deriv = deriv_p(arena, &poly);
        let prod = poly.mul(&fp, big);
        poly = deriv;
        poly.add(&prod, big);
    }
    for _ in 0..k {
        let deriv = deriv_q(arena, &poly);
        let prod = poly.mul(&fq, big);
        poly = deriv;
        poly.add(&prod, big);
    }
    let pexpr = lp_expr(arena, &poly, &args);
    let b = beta_expr(arena, p, q);
    sv::mul(arena, &[b, pexpr])
}

fn gamma_derivative(arena: &Arena, s: ExprId, j: u32) -> ExprId {
    let big = &arena.base_big;
    let args = [s, s, s];
    let mut poly = LogPoly::one(big);
    for _ in 0..j {
        let deriv = deriv_p(arena, &poly);
        let prod = poly.mul(
            &LogPoly {
                terms: vec![(Coeff8::ONE, vec![(0u8, 0u32)])],
            },
            big,
        );
        poly = deriv;
        poly.add(&prod, big);
    }
    let pexpr = lp_expr(arena, &poly, &args);
    sv::mul(arena, &[sv::gamma(arena, s), pexpr])
}

fn beta_expr(arena: &Arena, p: ExprId, q: ExprId) -> ExprId {
    if let (Some((pn, pd)), Some((qn, qd))) = (util::rational(arena, p), util::rational(arena, q)) {
        // B(p, 1-p) = pi / sin(pi p)
        if pn * qd + qn * pd == pd * qd && pn > 0 && pn < pd {
            let ppi = sv::mul(arena, &[sv::pi(arena), p]);
            let s = arena.fun(RegionKind::Base, FunKind::Sin, &[ppi]);
            return sv::div(arena, sv::pi(arena), s);
        }
    }
    let g = sv::gamma(arena, arena.add(RegionKind::Base, &[p, q]));
    let gp = sv::gamma(arena, p);
    let gq = sv::gamma(arena, q);
    sv::div(arena, sv::mul(arena, &[gp, gq]), g)
}

/// Splits a term into `(coefficient, x^b)` where the coefficient is free of
/// the variable.
fn var_term(arena: &Arena, term: ExprId, var: SymbolId) -> Option<(ExprId, i64)> {
    let mut coeff = ExprId::ONE;
    let mut b: Option<i64> = None;
    for f in factors_of(arena, term) {
        let (base, exp) = base_exp(arena, f);
        if super::is_sym(arena, base, var) {
            if b.is_some() {
                return None;
            }
            b = Some(util::int_value(arena, exp)?);
            continue;
        }
        if !util::free_of(arena, f, var) {
            return None;
        }
        coeff = arena.mul(RegionKind::Base, &[coeff, f]);
    }
    Some((coeff, b?))
}
// ----------------------------------------------------------------------
// Engine entry
// ----------------------------------------------------------------------

/// `1 - x^c`, returning `c`.
fn one_minus_power(arena: &Arena, e: ExprId, var: SymbolId) -> Option<i64> {
    if arena.op(e) != Op::Add {
        return None;
    }
    let mut c = None;
    let mut constant = false;
    for &f in arena.children_of(e) {
        if super::is_one_expr(arena, f) {
            constant = true;
            continue;
        }
        let (coeff, power) = var_term(arena, f, var)?;
        let (n, d) = util::rational(arena, coeff)?;
        if n == -1 && d == 1 && c.is_none() {
            c = Some(power);
        } else {
            return None;
        }
    }
    if constant {
        c
    } else {
        None
    }
}

/// `int_0^1 x^(p-1)(1-x^c)^(q-1)(ln x)^j(ln(1-x^c))^k`.
fn type1_beta(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let mut p: Option<i64> = None;
    let mut q: Option<i64> = None;
    let mut c: Option<i64> = None;
    let mut j = 0u32;
    let mut kk = 0u32;
    let mut coeff = (1i128, 1i128);
    for f in factors_of(arena, expr) {
        if let Some((arg, power)) = log_power(arena, f) {
            if super::is_sym(arena, arg, var) {
                j += power as u32;
                continue;
            }
            if one_minus_power(arena, arg, var).is_some() {
                kk += power as u32;
                continue;
            }
            return None;
        }
        let (base, exp) = base_exp(arena, f);
        if super::is_sym(arena, base, var) {
            if p.is_some() {
                return None;
            }
            p = Some(util::int_value(arena, exp)? + 1);
            continue;
        }
        if let Some(cv) = one_minus_power(arena, base, var) {
            if q.is_some() {
                return None;
            }
            c = Some(cv);
            q = Some(util::int_value(arena, exp)? + 1);
            continue;
        }
        let r = util::rational(arena, f)?;
        coeff.0 = coeff.0.checked_mul(r.0)?;
        coeff.1 = coeff.1.checked_mul(r.1)?;
    }
    if j > 4 || kk > 4 {
        return None;
    }
    let p = p.unwrap_or(1);
    let q = q.unwrap_or(1);
    let c = c.unwrap_or(1);
    if p <= 0 || q <= 0 || c <= 0 {
        return None;
    }
    if q == 1 && c != 1 && p == 1 {
        // still fine: 1/(1-x^c)
    }
    let alpha = sv::rat(arena, p as i128, c as i128);
    let beta = sv::rat(arena, q as i128, 1);
    let deriv = beta_derivative(arena, alpha, beta, j, kk);
    let scale = sv::rat(arena, coeff.0, coeff.1);
    // The extra c^j from (ln x)^j and the Jacobian c are both powers of c.
    let cpow = sv::pow(arena, sv::rat(arena, c as i128, 1), (j + 1) as i64);
    Some(sv::div(arena, sv::mul(arena, &[scale, deriv]), cpow))
}

/// `1 - x^c` with rational `c > 0`.
fn one_minus_power_rat(arena: &Arena, e: ExprId, var: SymbolId) -> Option<(i128, i128)> {
    if arena.op(e) != Op::Add {
        return None;
    }
    let mut c = None;
    let mut constant = false;
    for &f in arena.children_of(e) {
        if super::is_one_expr(arena, f) {
            constant = true;
            continue;
        }
        let (coeff, power) = var_term_rat(arena, f, var)?;
        let (n, d) = util::rational(arena, coeff)?;
        if n == -1 && d == 1 && c.is_none() {
            c = Some(power);
        } else {
            return None;
        }
    }
    if constant {
        c
    } else {
        None
    }
}

/// Splits a term into `(coefficient, x^b)` with rational `b`.
fn var_term_rat(arena: &Arena, term: ExprId, var: SymbolId) -> Option<(ExprId, (i128, i128))> {
    let mut coeff = ExprId::ONE;
    let mut b: Option<(i128, i128)> = None;
    for f in factors_of(arena, term) {
        let (base, exp) = base_exp(arena, f);
        if super::is_sym(arena, base, var) {
            if b.is_some() {
                return None;
            }
            b = Some(util::rational(arena, exp)?);
            continue;
        }
        if !util::free_of(arena, f, var) {
            return None;
        }
        coeff = arena.mul(RegionKind::Base, &[coeff, f]);
    }
    Some((coeff, b?))
}

/// `int_0^1 x^a (1 - x^b)^c dx = (1/b) B((a+1)/b, c+1)` with rational
/// `a > -1`, `c > -1`, `b > 0` (Euler Beta; no logarithm factors).
fn type1_beta_rational(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let k = RegionKind::Base;
    let mut p = (1i128, 1i128); // a + 1
    let mut q = (1i128, 1i128); // c + 1
    let mut b: Option<(i128, i128)> = None;
    let mut coeff = (1i128, 1i128);
    let mut p_seen = false;
    let mut q_seen = false;
    for f in factors_of(arena, expr) {
        if let Some((_, _)) = log_power(arena, f) {
            return None;
        }
        let (base, exp0) = base_exp(arena, f);
        // `(sqrt(w))^e = w^(e/2)` on the positive real integration range.
        let (base, exp) = if arena.fun_kind(base) == Some(FunKind::Sqrt) {
            let ch = arena.children_of(base);
            if ch.len() != 1 {
                return None;
            }
            let e = util::rat_mul_pair(util::rational(arena, exp0)?, (1, 2))?;
            (ch[0], util::build_rat(arena, k, e.0, e.1))
        } else {
            (base, exp0)
        };
        if super::is_sym(arena, base, var) {
            if p_seen {
                return None;
            }
            p_seen = true;
            p = util::rat_add_pair(p, util::rational(arena, exp)?)?;
            continue;
        }
        if let Some(br) = one_minus_power_rat(arena, base, var) {
            if q_seen {
                return None;
            }
            q_seen = true;
            b = Some(br);
            q = util::rat_add_pair(q, util::rational(arena, exp)?)?;
            continue;
        }
        coeff = util::rat_mul_pair(coeff, util::rational(arena, f)?)?;
    }
    let b = b?;
    if b.0 <= 0 || b.1 <= 0 {
        return None;
    }
    if p.0 <= 0 || q.0 <= 0 || p.1 <= 0 || q.1 <= 0 {
        return None;
    }
    let alpha = util::div(
        arena,
        k,
        util::build_rat(arena, k, p.0, p.1),
        util::build_rat(arena, k, b.0, b.1),
    );
    let beta = util::build_rat(arena, k, q.0, q.1);
    let value = beta_expr(arena, alpha, beta);
    let scale = util::div(
        arena,
        k,
        util::build_rat(arena, k, coeff.0, coeff.1),
        util::build_rat(arena, k, b.0, b.1),
    );
    Some(sv::mul(arena, &[scale, value]))
}

pub(crate) fn try_beta_gamma(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
    depth: usize,
) -> Option<ExprId> {
    let _ = depth;
    if !is_zero_expr(arena, lo) {
        return None;
    }
    if super::is_pi_over(arena, hi, 1, 2) {
        return trig_beta(arena, expr, var);
    }
    if super::is_one_expr(arena, hi) {
        if let Some(v) = type1_beta(arena, expr, var) {
            return Some(v);
        }
        return type1_beta_rational(arena, expr, var);
    }
    if is_pos_inf(arena, hi) {
        if let Some(v) = gamma_kernel(arena, expr, var) {
            return Some(v);
        }
        if let Some(v) = type2_beta(arena, expr, var) {
            return Some(v);
        }
    }
    None
}

/// `int_0^(pi/2) sin^a cos^b (ln sin)^j (ln cos)^k`.
fn trig_beta(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let mut a: Option<(i128, i128)> = None;
    let mut b: Option<(i128, i128)> = None;
    let mut j = 0u32;
    let mut k = 0u32;
    let mut coeff = (1i128, 1i128);
    for f in factors_of(arena, expr) {
        if let Some((arg, power)) = log_power(arena, f) {
            let ch = arena.children_of(arg);
            if ch.len() == 1
                && arena.fun_kind(arg) == Some(FunKind::Sin)
                && super::is_sym(arena, ch[0], var)
            {
                j += power as u32;
                continue;
            }
            if ch.len() == 1
                && arena.fun_kind(arg) == Some(FunKind::Cos)
                && super::is_sym(arena, ch[0], var)
            {
                k += power as u32;
                continue;
            }
            return None;
        }
        if let Some(kind) = arena.fun_kind(f) {
            if matches!(kind, FunKind::Sin | FunKind::Cos) {
                let ch = arena.children_of(f);
                if ch.len() != 1 || !super::is_sym(arena, ch[0], var) {
                    return None;
                }
                if kind == FunKind::Sin {
                    if a.is_some() {
                        return None;
                    }
                    a = Some((1, 1));
                } else {
                    if b.is_some() {
                        return None;
                    }
                    b = Some((1, 1));
                }
                continue;
            }
            return None;
        }
        let (base, exp) = base_exp(arena, f);
        if arena.fun_kind(base) == Some(FunKind::Sin) {
            let ch = arena.children_of(base);
            if ch.len() != 1 || !super::is_sym(arena, ch[0], var) || a.is_some() {
                return None;
            }
            a = util::rational(arena, exp);
            continue;
        }
        if arena.fun_kind(base) == Some(FunKind::Cos) {
            let ch = arena.children_of(base);
            if ch.len() != 1 || !super::is_sym(arena, ch[0], var) || b.is_some() {
                return None;
            }
            b = util::rational(arena, exp);
            continue;
        }
        let r = util::rational(arena, f)?;
        coeff.0 = coeff.0.checked_mul(r.0)?;
        coeff.1 = coeff.1.checked_mul(r.1)?;
    }
    let (an, ad) = a.unwrap_or((0, 1));
    let (bn, bd) = b.unwrap_or((0, 1));
    // convergence: a > -1, b > -1
    if an <= -ad || bn <= -bd {
        return None;
    }
    if j > 3 || k > 3 {
        return None;
    }
    // p = (a+1)/2, q=(b+1)/2
    let p = sv::rat(arena, an + ad, 2 * ad);
    let q = sv::rat(arena, bn + bd, 2 * bd);
    let deriv = beta_derivative(arena, p, q, j, k);
    let scale = sv::rat(arena, 1, 1i128 << (j + k + 1));
    let c = sv::rat(arena, coeff.0, coeff.1);
    Some(sv::mul(arena, &[c, scale, deriv]))
}

/// `int_0^oo x^(p-1) e^(-a x^b) (ln x)^k`.
fn gamma_kernel(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let mut m: Option<i64> = None;
    let mut k = 0u32;
    let mut exp_arg: Option<ExprId> = None;
    let mut coeff = (1i128, 1i128);
    for f in factors_of(arena, expr) {
        if let Some((arg, power)) = log_power(arena, f) {
            if super::is_sym(arena, arg, var) {
                k += power as u32;
                continue;
            }
            return None;
        }
        if arena.fun_kind(f) == Some(FunKind::Exp) {
            if exp_arg.is_some() {
                return None;
            }
            exp_arg = Some(arena.children_of(f)[0]);
            continue;
        }
        let (base, exp) = base_exp(arena, f);
        if super::is_sym(arena, base, var) {
            m = Some(util::int_value(arena, exp)?);
            continue;
        }
        let r = util::rational(arena, f)?;
        coeff.0 = coeff.0.checked_mul(r.0)?;
        coeff.1 = coeff.1.checked_mul(r.1)?;
    }
    if k > 4 {
        return None;
    }
    let m = m.unwrap_or(0);
    if m < 0 {
        return None;
    }
    let arg = exp_arg?;
    // arg = -a * x^b
    let (a_coeff, b) = if arena.op(arg) == Op::Add {
        return None;
    } else {
        var_term(arena, arg, var)?
    };
    let a_expr = a_coeff;
    if b <= 0 {
        return None;
    }
    // a = -coefficient
    let a = sv::neg(arena, a_expr);
    if !super::is_positive(arena, a)? {
        return None;
    }
    let p = m + 1;
    let s = sv::rat(arena, p as i128, b as i128);
    let mut terms = Vec::new();
    for d in 0..=k {
        let binom = binomial(k, d);
        let gd = gamma_derivative(arena, s, d);
        let mut factors = vec![sv::rat(arena, binom as i128, 1), gd];
        if d < k {
            let la = sv::log_expr(arena, a);
            factors.push(sv::pow(arena, la, (k - d) as i64));
            factors.push(sv::rat(arena, -1, 1));
        }
        terms.push(sv::mul(arena, &factors));
    }
    let mut body = sv::add(arena, &terms);
    if !super::is_one_expr(arena, a) {
        // a^(-s), s = p/b
        body = sv::mul(arena, &[body, sv::pow_rat(arena, a, -(p as i64), b)]);
    }
    let bpow = sv::pow(arena, sv::rat(arena, b as i128, 1), (k + 1) as i64);
    let c = sv::rat(arena, coeff.0, coeff.1);
    Some(sv::div(arena, sv::mul(arena, &[c, body]), bpow))
}

/// `int_0^oo x^(p-1)(ln x)^k / (1 + a x^b)^q`.
fn type2_beta(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<ExprId> {
    let (num, den) = util::split_fraction(arena, expr);
    let (base_den, q, cden) = parse_den_power(arena, den, var)?;
    // base = 1 + a x^b
    let mut a_raw: Option<ExprId> = None;
    let mut b: Option<i64> = None;
    let mut c0 = ExprId::ONE;
    let base_terms: Vec<ExprId> = if arena.op(base_den) == Op::Add {
        arena.children_of(base_den).to_vec()
    } else {
        factors_of(arena, base_den)
    };
    for f in base_terms {
        if util::free_of(arena, f, var) {
            c0 = arena.mul(RegionKind::Base, &[c0, f]);
            continue;
        }
        let (coeff, power) = var_term(arena, f, var)?;
        if a_raw.is_some() || b.is_some() {
            return None;
        }
        a_raw = Some(coeff);
        b = Some(power);
    }
    let a_raw = a_raw.unwrap_or(ExprId::ONE);
    let a = util::div(arena, RegionKind::Base, a_raw, c0);
    if !super::is_positive(arena, a)? {
        return None;
    }
    let b = b?;
    if b <= 0 || q <= 0 {
        return None;
    }
    // numerator x^(p-1)(ln x)^k
    let mut p: Option<i64> = None;
    let mut k = 0u32;
    let mut coeff = (1i128, 1i128);
    for f in factors_of(arena, num) {
        if let Some((arg, power)) = log_power(arena, f) {
            if super::is_sym(arena, arg, var) {
                k += power as u32;
                continue;
            }
            return None;
        }
        let (base, exp) = base_exp(arena, f);
        if super::is_sym(arena, base, var) {
            p = Some(util::int_value(arena, exp)? + 1);
            continue;
        }
        let r = util::rational(arena, f)?;
        coeff.0 = coeff.0.checked_mul(r.0)?;
        coeff.1 = coeff.1.checked_mul(r.1)?;
    }
    if k > 4 || q > 8 {
        return None;
    }
    let p = p.unwrap_or(1);
    if p <= 0 || (b * q as i64) <= p {
        return None;
    }
    let s = sv::rat(arena, p as i128, b as i128);
    let qm = sv::rat(arena, q as i128, 1);
    let qs = sv::sub_expr(arena, qm, s);
    let big = &arena.base_big;
    let args = [s, qs, qm];
    let fp = LogPoly {
        terms: vec![
            (Coeff8::ONE, vec![(0u8, 0u32)]),
            (Coeff8::ONE.neg(big), vec![(1u8, 0u32)]),
        ],
    };
    let bnode = beta_expr(arena, s, qs);
    let mut poly = LogPoly::one(big);
    let mut terms: Vec<ExprId> = Vec::new();
    let log_a_scale = if super::is_one_expr(arena, a) {
        None
    } else {
        Some(sv::mul(
            arena,
            &[sv::rat(arena, -1, b as i128), sv::log_expr(arena, a)],
        ))
    };
    for j in 0..=k {
        if j > 0 {
            let deriv = deriv_s(arena, &poly);
            let prod = poly.mul(&fp, big);
            poly = deriv;
            poly.add(&prod, big);
        }
        let pexpr = lp_expr(arena, &poly, &args);
        let db = sv::mul(arena, &[bnode, pexpr]);
        let binom = sv::rat(arena, binomial(k, j) as i128, 1);
        // `d^k/dp^k` of `a^(-p/b) B(s, q-s)` with `s = p/b` carries one `1/b`
        // per derivative: the j-th term's scale is `1/b^(j+1)`.
        let scale = (b as i128).checked_pow(j + 1)?;
        let mut factors = vec![binom, db, sv::rat(arena, 1, scale)];
        if j < k {
            // `(ln t - ln a)^k` expands with `(-ln a)^(k-j)`; when `a == 1`
            // that factor is zero, so every j < k term vanishes.
            let Some(la) = log_a_scale else {
                continue;
            };
            factors.push(sv::pow(arena, la, (k - j) as i64));
        }
        terms.push(sv::mul(arena, &factors));
    }
    let mut body = sv::add(arena, &terms);
    if !super::is_one_expr(arena, a) {
        body = sv::mul(arena, &[body, sv::pow_rat(arena, a, -(p as i64), b)]);
    }
    let c = sv::rat(arena, coeff.0, coeff.1);
    let mut denom = ExprId::ONE;
    if !super::is_one_expr(arena, cden) {
        denom = sv::mul(arena, &[denom, cden]);
    }
    if !super::is_one_expr(arena, c0) {
        denom = sv::mul(arena, &[denom, sv::pow(arena, c0, q)]);
    }
    let out = sv::mul(arena, &[c, body]);
    if super::is_one_expr(arena, denom) {
        Some(out)
    } else {
        Some(sv::div(arena, out, denom))
    }
}

fn parse_den_power(arena: &Arena, den: ExprId, var: SymbolId) -> Option<(ExprId, i64, ExprId)> {
    let _ = var;
    if arena.op(den) == Op::Pow {
        let ch = arena.children_of(den);
        if ch.len() == 2 {
            let q = util::int_value(arena, ch[1])?;
            if q > 0 {
                return Some((ch[0], q, ExprId::ONE));
            }
        }
    }
    // denominator may be `c * (1 + a x^b)^q`
    let factors = factors_of(arena, den);
    if factors.len() == 1 {
        return Some((den, 1, ExprId::ONE));
    }
    let mut base = None;
    let mut q = 1i64;
    let mut c = ExprId::ONE;
    for f in factors {
        let (b, e) = super::base_exp(arena, f);
        if super::is_sym(arena, b, var) {
            if let Some(n) = util::int_value(arena, e) {
                if base.is_some() {
                    return None;
                }
                q = n;
                base = Some(b);
                continue;
            }
        }
        c = arena.mul(RegionKind::Base, &[c, f]);
    }
    Some((base?, q, c))
}

fn binomial(n: u32, k: u32) -> i128 {
    if k > n {
        return 0;
    }
    let mut out: i128 = 1;
    for i in 0..k {
        out = out * (n - i) as i128 / (i + 1) as i128;
    }
    out
}
