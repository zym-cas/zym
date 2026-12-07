//! Polynomial (Faulhaber) and Gosper hypergeometric summation.
//!
//! * Polynomial terms are summed with exact Bernoulli power sums.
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
    // Proper rational functions with a fully split linear denominator sum to
    // an exact rational by telescoping; evaluate the finite prefix directly
    // instead of asking Gosper (and then `limit`) to cross an `oo/oo`.
    if let Some(v) = sum_rational_telescoping(arena, expr, var, lo, hi) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    let s = gosper_local(arena, expr, var)?;
    let upper = if crate::util::infinity_sign(arena, hi) == Some(1) {
        // The antidifference is hypergeometric; its value at `+oo` is the
        // limit, never a direct substitution (`(-1/2)^oo` has no meaning).
        crate::limit::limit_value(
            arena,
            s,
            var,
            arena.const_in_region(k, zym_core::ConstId::Infinity),
            crate::Direction::Right,
        )?
    } else {
        let hi1 = arena.add(k, &[hi, ExprId::ONE]);
        util::subs_symbol(arena, k, s, var, hi1)
    };
    let lower = util::subs_symbol(arena, k, s, var, lo);
    Some(zym_rules::simplify_fast(arena, arena.sub(k, upper, lower)))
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
