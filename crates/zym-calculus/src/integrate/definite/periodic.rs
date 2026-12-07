//! Periodic rational-trigonometric definite integrals.
//!
//! `∫_0^{m*pi/k} R(cos(k x)) dx` has two cheap exact routes:
//!
//! * a first-order denominator `(p + q cos u)/(a + b cos u)` decomposes into a
//!   constant plus `1/(a + b cos u)`, whose half-period integral is
//!   `pi/(k*sqrt(a^2-b^2))`;
//! * a higher-degree denominator is integrated over whole periods with the
//!   unit-circle substitution `z = exp(i k x)` and a residue sum. The `dz/z`
//!   factor contributes the pole at `z = 0` as well.
//!
//! Both paths are algebraic and O(degree), never entering the general
//! Weierstrass/Risch machinery.

use zym_core::{Arena, BigArena, Coeff8, ExprId, FunKind, Op, RegionKind, SymbolId};

use crate::dpoly::{self, Dense};
use crate::util;

use super::{is_zero_expr, pi_multiple};

/// Largest period multiple accepted by the closed forms.
const MAX_PERIODS: i64 = 64;

pub(crate) fn try_periodic(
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
    let (k, cos_atoms) = cos_arguments(arena, expr, var)?;
    // hi = m*pi/k with an integer m.
    let (pn, pd) = pi_multiple(arena, hi)?;
    if pn <= 0 || pd <= 0 {
        return None;
    }
    let m = pn.checked_mul(k as i128)?;
    if m % pd != 0 {
        return None;
    }
    let m = i64::try_from(m / pd).ok()?;
    if !(1..=MAX_PERIODS).contains(&m) {
        return None;
    }
    let u_sym = util::fresh_symbol(arena, "__zym_u", &[expr]);
    let u_expr = arena.intern_sym(RegionKind::Base, u_sym);
    let replacements: Vec<(ExprId, ExprId)> = cos_atoms.into_iter().map(|a| (a, u_expr)).collect();
    let substituted = util::subs_nodes(arena, RegionKind::Base, expr, &replacements);
    let (num_expr, den_expr) = util::split_fraction(arena, substituted);
    let num = dpoly::expr_to_dense(arena, num_expr, u_sym)?;
    let den = dpoly::expr_to_dense(arena, den_expr, u_sym)?;
    if den.is_empty() || num.is_empty() {
        return None;
    }
    // First-order closed form.
    if let Some(v) = first_order(arena, &num, &den, k, m) {
        return Some(v);
    }
    // Higher degree: whole periods only, via residues.
    if m % 2 != 0 {
        return None;
    }
    unit_circle(arena, &num, &den, k, m / 2)
}

/// Every trig atom must be `cos(k*x)` with the same positive integer `k`.
fn cos_arguments(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<(i64, Vec<ExprId>)> {
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    let mut k: Option<i64> = None;
    let mut atoms: Vec<ExprId> = Vec::new();
    let mut stack = vec![expr];
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.op(id) == Op::Fun {
            let kind = arena.fun_kind(id)?;
            if kind != FunKind::Cos {
                return None;
            }
            let arg = arena.children_of(id).first().copied()?;
            let coeffs = util::poly_coeffs(arena, arg, var, var_expr)?;
            if coeffs.len() != 2 || !util::is_zero(arena, coeffs[0]) {
                return None;
            }
            let (n, d) = util::rational(arena, coeffs[1])?;
            if d != 1 || n <= 0 || n > i64::MAX as i128 {
                return None;
            }
            let n = n as i64;
            match k {
                None => k = Some(n),
                Some(prev) if prev == n => {}
                _ => return None,
            }
            atoms.push(id);
            continue;
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    Some((k?, atoms))
}

fn dense_coeff(d: &Dense, i: usize) -> Coeff8 {
    d.get(i).copied().unwrap_or(Coeff8::ZERO)
}

/// `(p + q*u)/(a + b*u)` over `[0, m*pi/k]`.
fn first_order(arena: &Arena, num: &Dense, den: &Dense, k: i64, m: i64) -> Option<ExprId> {
    if num.len() > 2 || den.len() != 2 {
        return None;
    }
    let big = &arena.base_big;
    let p = dense_coeff(num, 0);
    let q = dense_coeff(num, 1);
    let a = dense_coeff(den, 0);
    let b = dense_coeff(den, 1);
    if a.is_zero(big) || b.is_zero(big) {
        return None;
    }
    let (an, ad) = util::coeff_rat(big, a)?;
    let (bn, bd) = util::coeff_rat(big, b)?;
    // |a| > |b| keeps the denominator pole-free on the real line.
    let lhs = an.checked_abs()?.checked_mul(bd)?;
    let rhs = bn.checked_abs()?.checked_mul(ad)?;
    if lhs <= rhs {
        return None;
    }
    // (p + q u) = (q/b)(a + b u) + (p - q a/b).
    let q_div_b = q.div(b, big)?;
    let rest = p.sub(q_div_b.mul(a, big), big);
    let disc = a.mul(a, big).sub(b.mul(b, big), big);
    if disc.is_zero(big) || disc.is_negative(big) {
        return None;
    }
    // One full period contributes 2*pi/k; a half period contributes half, so
    // the common factor is m*pi/k.
    let sqrt_disc = arena.fun(
        RegionKind::Base,
        FunKind::Sqrt,
        &[arena.intern_int(RegionKind::Base, disc)],
    );
    let inv_sqrt = arena.pow(RegionKind::Base, sqrt_disc, arena.int(RegionKind::Base, -1));
    let rest_expr = arena.intern_int(RegionKind::Base, rest);
    let rest_term = arena.mul(RegionKind::Base, &[rest_expr, inv_sqrt]);
    let q_expr = arena.intern_int(RegionKind::Base, q_div_b);
    let coeff_expr = arena.add(RegionKind::Base, &[q_expr, rest_term]);
    let pi = arena.const_in_region(RegionKind::Base, zym_core::ConstId::Pi);
    let m_expr = arena.int(RegionKind::Base, m);
    let k_inv = arena.rat(RegionKind::Base, 1, k);
    let out = arena.mul(RegionKind::Base, &[coeff_expr, m_expr, pi, k_inv]);
    Some(zym_rules::simplify_fast(arena, out))
}

/// Unit-circle residue sum over `periods` full periods.
fn unit_circle(arena: &Arena, num: &Dense, den: &Dense, k: i64, periods: i64) -> Option<ExprId> {
    let big = &arena.base_big;
    let d = dpoly::degree(num)?.max(dpoly::degree(den)?);
    let zp = homogenise(num, d, big)?;
    let zq = homogenise(den, d, big)?;
    if zq.is_empty() || zp.is_empty() {
        return None;
    }
    let q0 = dense_coeff(&zq, 0);
    // A pole at the origin would need a higher-order residue expansion.
    if q0.is_zero(big) && !dense_coeff(&zp, 0).is_zero(big) {
        return None;
    }
    let dzq = dpoly::derivative(&zq, big);
    let factors = factor_poly(arena, &zq)?;
    let mut total = ExprId::ZERO;
    // Pole at z = 0 from dz/z.
    if !q0.is_zero(big) {
        let r0 = dense_coeff(&zp, 0).div(q0, big)?;
        total = arena.add(
            RegionKind::Base,
            &[total, arena.intern_int(RegionKind::Base, r0)],
        );
    }
    for factor in factors {
        let a = dense_coeff(&factor, 2);
        let b = dense_coeff(&factor, 1);
        let c = dense_coeff(&factor, 0);
        if a.is_zero(big) {
            // Linear a1*z + a0.
            if b.is_zero(big) {
                return None;
            }
            let r = c.neg(big).div(b, big)?;
            let (rn, rd) = util::coeff_rat(big, r)?;
            let rf = rn as f64 / rd as f64;
            if (rf.abs() - 1.0).abs() < 1e-12 {
                // A pole on the contour makes the integral divergent; do not
                // pretend the residue sum is finite.
                return None;
            }
            if !rat_abs_lt_one(big, r) {
                continue;
            }
            let field = Field::new(big, Coeff8::ZERO);
            let zr = field.rat(r);
            let res = residue_at(&field, &zp, &dzq, zr)?;
            total = arena.add(RegionKind::Base, &[total, field.to_expr(arena, res)]);
            continue;
        }
        let disc = b
            .mul(b, big)
            .sub(a.mul(c, big).mul(Coeff8::from_i128(4, big), big), big);
        if disc.is_negative(big) {
            // Conjugate pair: |z|^2 = c/a.
            let modulus2 = c.div(a, big)?;
            let (mn, md) = util::coeff_rat(big, modulus2)?;
            let v = mn as f64 / md as f64;
            if (v - 1.0).abs() < 1e-12 {
                return None;
            }
            if !(v > 0.0 && v < 1.0) {
                continue;
            }
        }
        let two_a = a.mul(Coeff8::from_i128(2, big), big);
        let center = b.neg(big).div(two_a, big)?;
        let field = Field::new(big, disc);
        for sign in [1i64, -1] {
            let inv2a = Coeff8::from_i128(sign as i128, big).div(two_a, big)?;
            let root = FieldVal {
                a: center,
                b: inv2a,
            };
            if !root_inside_field(&field, root, disc, big)? {
                continue;
            }
            let res = residue_at(&field, &zp, &dzq, root)?;
            total = arena.add(RegionKind::Base, &[total, field.to_expr(arena, res)]);
        }
    }
    let scale = arena.intern_int(
        RegionKind::Base,
        Coeff8::from_i128((2 * periods) as i128, big),
    );
    let pi = arena.const_in_region(RegionKind::Base, zym_core::ConstId::Pi);
    let k_inv = arena.rat(RegionKind::Base, 1, k);
    let out = arena.mul(RegionKind::Base, &[scale, pi, k_inv, total]);
    Some(zym_rules::simplify_fast(arena, out))
}

fn residue_at(field: &Field<'_>, zp: &Dense, dzq: &Dense, root: FieldVal) -> Option<FieldVal> {
    let p = field.eval(zp, root)?;
    let dp = field.eval(dzq, root)?;
    let denom = field.mul(dp, root);
    let inv = field.inv(denom)?;
    Some(field.mul(p, inv))
}

/// `P(u) -> P((z+z^-1)/2) * z^d`, a polynomial in `z` with rational
/// coefficients.
fn homogenise(p: &Dense, d: usize, big: &BigArena) -> Option<Dense> {
    let mut out: Dense = Vec::new();
    for (i, &c) in p.iter().enumerate() {
        if c.is_zero(big) {
            continue;
        }
        if i > d {
            return None;
        }
        let mut term = dpoly::pow(&vec![Coeff8::ONE, Coeff8::ZERO, Coeff8::ONE], i as u32, big);
        let mut scale = c;
        for _ in 0..i {
            scale = scale.div(Coeff8::from_i128(2, big), big)?;
        }
        term = dpoly::scale(&term, scale, big);
        let shift = d - i;
        if shift > 0 {
            let mut shifted = vec![Coeff8::ZERO; shift];
            shifted.extend(term);
            term = shifted;
        }
        out = dpoly::add(&out, &term, big);
    }
    Some(dpoly::trim_vec(out, big))
}

/// Returns distinct linear/quadratic factors (ascending dense coefficients).
fn factor_poly(arena: &Arena, p: &Dense) -> Option<Vec<Dense>> {
    let big = &arena.base_big;
    let ctx = zym_poly::ctx::MPolyCtx::new(1, zym_poly::Ordering::Lex);
    let mut poly = zym_poly::mpoly::MPoly::new(ctx.clone());
    for (i, &c) in p.iter().enumerate() {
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
        if !(2..=3).contains(&dense.len()) {
            return None;
        }
        out.push(dense);
    }
    Some(out)
}

fn rat_abs_lt_one(big: &BigArena, r: Coeff8) -> bool {
    let Some((n, d)) = util::coeff_rat(big, r) else {
        return false;
    };
    (n as f64 / d as f64).abs() < 1.0
}

/// Element `a + b*sqrt(d)`.
#[derive(Clone, Copy)]
struct FieldVal {
    a: Coeff8,
    b: Coeff8,
}

struct Field<'a> {
    big: &'a BigArena,
    d: Coeff8,
}

impl<'a> Field<'a> {
    fn new(big: &'a BigArena, d: Coeff8) -> Self {
        Self { big, d }
    }

    fn rat(&self, a: Coeff8) -> FieldVal {
        FieldVal { a, b: Coeff8::ZERO }
    }

    fn add(&self, x: FieldVal, y: FieldVal) -> FieldVal {
        FieldVal {
            a: x.a.add(y.a, self.big),
            b: x.b.add(y.b, self.big),
        }
    }

    fn mul(&self, x: FieldVal, y: FieldVal) -> FieldVal {
        let aa = x.a.mul(y.a, self.big);
        let bb = x.b.mul(y.b, self.big);
        let ab = x.a.mul(y.b, self.big);
        let ba = x.b.mul(y.a, self.big);
        FieldVal {
            a: aa.add(self.d.mul(bb, self.big), self.big),
            b: ab.add(ba, self.big),
        }
    }

    fn inv(&self, x: FieldVal) -> Option<FieldVal> {
        let a2 = x.a.mul(x.a, self.big);
        let b2 = x.b.mul(x.b, self.big);
        let norm = a2.sub(self.d.mul(b2, self.big), self.big);
        if norm.is_zero(self.big) {
            return None;
        }
        Some(FieldVal {
            a: x.a.div(norm, self.big)?,
            b: x.b.neg(self.big).div(norm, self.big)?,
        })
    }

    fn eval(&self, p: &Dense, x: FieldVal) -> Option<FieldVal> {
        let mut acc = self.rat(Coeff8::ZERO);
        for &c in p.iter().rev() {
            acc = self.add(self.mul(acc, x), self.rat(c));
        }
        Some(acc)
    }

    fn to_expr(&self, arena: &Arena, x: FieldVal) -> ExprId {
        if x.b.is_zero(self.big) {
            return arena.intern_int(RegionKind::Base, x.a);
        }
        let root = arena.fun(
            RegionKind::Base,
            FunKind::Sqrt,
            &[arena.intern_int(RegionKind::Base, self.d)],
        );
        let a_expr = arena.intern_int(RegionKind::Base, x.a);
        let b_expr = arena.intern_int(RegionKind::Base, x.b);
        let term = arena.mul(RegionKind::Base, &[b_expr, root]);
        arena.add(RegionKind::Base, &[a_expr, term])
    }
}

fn root_inside_field(
    _field: &Field<'_>,
    root: FieldVal,
    disc: Coeff8,
    big: &BigArena,
) -> Option<bool> {
    let (dn, dd) = util::coeff_rat(big, disc)?;
    let sqrt_d = (dn as f64 / dd as f64).sqrt();
    let (an, ad) = util::coeff_rat(big, root.a)?;
    let (bn, bd) = util::coeff_rat(big, root.b)?;
    let value = an as f64 / ad as f64 + (bn as f64 / bd as f64) * sqrt_d;
    if (value.abs() - 1.0).abs() < 1e-12 {
        return None;
    }
    Some(value.abs() < 1.0)
}
