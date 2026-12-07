//! Arena-free exact series kernel with rational and polynomial coefficients.
//!
//! This module is the fast path behind [`crate::series`]. One `O(nodes)` scan
//! ([`fast_expand`]) classifies the input:
//!
//! * **QFast** — every leaf is an exact rational (or the expansion variable):
//!   the whole Taylor/Laurent expansion runs on reduced `i128`
//!   numerator/denominator pairs with an arbitrary-precision [`BigVal`]
//!   fallback on overflow.
//! * **PolyQ** — free-of-variable leaves may also be symbols, so coefficients
//!   are sparse polynomials in those parameters with `QFast` coefficients
//!   (`series(exp(a*x)*sin(b*x), x, 0, 8)`).
//!
//! Both coefficient rings implement [`Scalar`]; the series arithmetic is
//! written once. All recurrences are textbook `O(n^2)` ODE updates:
//!
//! ```text
//! inv:   c_k = -(1/g_0) sum_{j=1}^k g_j c_{k-j}
//! exp:   h_k = (1/k) sum_{j=1}^k j g_j h_{k-j}
//! log:   h_k = g_k - (1/k) sum_{j=1}^{k-1} (k-j) g_j h_{k-j}
//! sin/cos: s_k = (1/k) sum j g_j c_{k-j},  c_k = -(1/k) sum j g_j s_{k-j}
//! pow:   h_k = (1/k) sum_{j=1}^k (p j - (k-j)) g_j h_{k-j}     (Miller)
//! ```
//!
//! Nothing touches an arena until the final coefficients are emitted, so a
//! series expansion performs no intermediate interning, simplification or
//! `BigArena` traffic. Integer exponents (Taylor/Laurent) are supported;
//! fractional exponents, transcendental constant terms and unsupported
//! operations return `None` so the symbolic engine in `series.rs` handles
//! them (Puiseux series, `log(t)` coefficients, functions of parameters).

use malachite_nz::integer::Integer;
use zym_core::{Arena, BigVal, Coeff8, ExprId, Op, RegionKind, SymbolId};

use crate::util;

// ----------------------------------------------------------------------
// QFast: reduced rational with arbitrary-precision overflow fallback
// ----------------------------------------------------------------------

/// Reduced rational used by the series kernel.
#[derive(Clone, Debug)]
pub(crate) enum QFast {
    /// `(numerator, denominator)`, denominator positive, `gcd == 1`.
    Small(i128, i128),
    /// Overflow fallback; still arena-free.
    Big(Box<BigVal>),
}

const QZERO: QFast = QFast::Small(0, 1);
const QONE: QFast = QFast::Small(1, 1);

fn gcd_i128(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn small_norm(n: i128, d: i128) -> (i128, i128) {
    let (mut n, mut d) = if d < 0 { (-n, -d) } else { (n, d) };
    let g = gcd_i128(n, d);
    if g > 1 {
        n /= g;
        d /= g;
    }
    (n, d)
}

impl QFast {
    pub(crate) fn from_i128(v: i128) -> Self {
        QFast::Small(v, 1)
    }

    pub(crate) fn from_rat(n: i128, d: i128) -> Option<Self> {
        if d == 0 {
            return None;
        }
        let (n, d) = small_norm(n, d);
        Some(QFast::Small(n, d))
    }

    pub(crate) fn is_zero(&self) -> bool {
        match self {
            QFast::Small(n, _) => *n == 0,
            QFast::Big(b) => b.is_zero(),
        }
    }

    pub(crate) fn is_one(&self) -> bool {
        match self {
            QFast::Small(n, d) => *n == 1 && *d == 1,
            QFast::Big(b) => b.is_one(),
        }
    }

    fn to_big(&self) -> BigVal {
        match self {
            QFast::Small(n, d) => BigVal::from_parts(Integer::from(*n), Integer::from(*d))
                .expect("non-zero denominator"),
            QFast::Big(b) => (**b).clone(),
        }
    }

    fn from_big(b: BigVal) -> Self {
        if let (Ok(n), Ok(d)) = (i128::try_from(&b.num), i128::try_from(&b.den)) {
            QFast::Small(n, d)
        } else {
            QFast::Big(Box::new(b))
        }
    }

    pub(crate) fn add(&self, other: &Self) -> Self {
        if let (QFast::Small(an, ad), QFast::Small(bn, bd)) = (self, other) {
            // Fast path: cross-multiply directly. The denominator product can
            // overflow for large orders; the lcm form below then keeps the
            // intermediate values smaller.
            let direct = an
                .checked_mul(*bd)
                .and_then(|lhs| bn.checked_mul(*ad).and_then(|rhs| lhs.checked_add(rhs)))
                .and_then(|n| ad.checked_mul(*bd).map(|d| (n, d)));
            if let Some((n, d)) = direct {
                let (n, d) = small_norm(n, d);
                return QFast::Small(n, d);
            }
            let g = gcd_i128(*ad, *bd);
            if let Some(l) = (*ad / g).checked_mul(*bd) {
                let lhs = an.checked_mul(*bd / g);
                let rhs = bn.checked_mul(*ad / g);
                if let (Some(lhs), Some(rhs)) = (lhs, rhs) {
                    if let Some(n) = lhs.checked_add(rhs) {
                        let (n, d) = small_norm(n, l);
                        return QFast::Small(n, d);
                    }
                }
            }
        }
        QFast::from_big(self.to_big().add_borrowed(&other.to_big()))
    }

    pub(crate) fn sub(&self, other: &Self) -> Self {
        self.add(&other.neg())
    }

    pub(crate) fn neg(&self) -> Self {
        match self {
            QFast::Small(n, d) => QFast::Small(-n, *d),
            QFast::Big(b) => QFast::from_big(b.neg()),
        }
    }

    pub(crate) fn mul(&self, other: &Self) -> Self {
        if let (QFast::Small(an, ad), QFast::Small(bn, bd)) = (self, other) {
            // Plain product first: at the orders this kernel is used for the
            // operands are far below the i128 limit, so the two gcds of the
            // cross-reduced form are wasted work. Overflow retries with the
            // cross-reduced form before falling back to arbitrary precision.
            if let (Some(n), Some(d)) = ((*an).checked_mul(*bn), (*ad).checked_mul(*bd)) {
                let (n, d) = small_norm(n, d);
                return QFast::Small(n, d);
            }
            let g1 = gcd_i128(*an, *bd);
            let g2 = gcd_i128(*bn, *ad);
            let (an, bd) = (*an / g1, *bd / g1);
            let (bn, ad) = (*bn / g2, *ad / g2);
            if let (Some(n), Some(d)) = (an.checked_mul(bn), ad.checked_mul(bd)) {
                let (n, d) = small_norm(n, d);
                return QFast::Small(n, d);
            }
        }
        QFast::from_big(self.to_big().mul_borrowed(&other.to_big()))
    }

    pub(crate) fn div(&self, other: &Self) -> Option<Self> {
        if other.is_zero() {
            return None;
        }
        if let (QFast::Small(an, ad), QFast::Small(bn, bd)) = (self, other) {
            let g1 = gcd_i128(*an, *bn);
            let g2 = gcd_i128(*bd, *ad);
            let (an, bn) = (*an / g1, *bn / g1);
            let (bd, ad) = (*bd / g2, *ad / g2);
            if let (Some(n), Some(d)) = (an.checked_mul(bd), ad.checked_mul(bn)) {
                let (n, d) = small_norm(n, d);
                return Some(QFast::Small(n, d));
            }
        }
        let big = self.to_big().div(&other.to_big())?;
        Some(QFast::from_big(big))
    }

    fn to_expr(&self, arena: &Arena) -> Option<ExprId> {
        match self {
            QFast::Small(n, d) => {
                let exp = if *d == 1 {
                    Coeff8::from_i128(*n, &arena.base_big)
                } else {
                    util::coeff_from_rat(&arena.base_big, *n, *d)?
                };
                Some(arena.intern_int(RegionKind::Base, exp))
            }
            QFast::Big(b) => {
                let id = arena.base_big.push((**b).clone());
                let coeff = if b.is_integer() {
                    arena.base_big.tag_int(id)
                } else {
                    arena.base_big.tag_rat(id)
                };
                Some(arena.intern_int(RegionKind::Base, coeff))
            }
        }
    }
}

// ----------------------------------------------------------------------
// PolyQ: sparse polynomial in free parameters over QFast
// ----------------------------------------------------------------------

/// Sorted exponent list of one monomial: `[(SymbolId, exponent)]`.
type Monomial = Vec<(u32, u32)>;

fn mono_mul(a: &Monomial, b: &Monomial) -> Monomial {
    let mut out: Monomial = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() || j < b.len() {
        if j == b.len() || (i < a.len() && a[i].0 < b[j].0) {
            out.push(a[i]);
            i += 1;
        } else if i == a.len() || b[j].0 < a[i].0 {
            out.push(b[j]);
            j += 1;
        } else {
            let e = a[i].1 + b[j].1;
            if e != 0 {
                out.push((a[i].0, e));
            }
            i += 1;
            j += 1;
        }
    }
    out
}

/// Sparse polynomial with rational coefficients, used when series coefficients
/// are symbolic (for example `a` and `b` in `exp(a*x)*sin(b*x)`).
#[derive(Clone, Debug, Default)]
pub(crate) struct PolyQ {
    /// Sorted by monomial, no zero coefficients.
    terms: Vec<(Monomial, QFast)>,
}

impl PolyQ {
    fn symbol(sym: SymbolId) -> Self {
        Self {
            terms: vec![(vec![(sym.0, 1)], QONE)],
        }
    }

    fn constant(q: QFast) -> Self {
        if q.is_zero() {
            Self::default()
        } else {
            Self {
                terms: vec![(Vec::new(), q)],
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    fn is_one(&self) -> bool {
        self.terms.len() == 1 && self.terms[0].0.is_empty() && self.terms[0].1.is_one()
    }

    fn add(&self, other: &Self) -> Self {
        if self.is_zero() {
            return other.clone();
        }
        if other.is_zero() {
            return self.clone();
        }
        let mut out: Vec<(Monomial, QFast)> =
            Vec::with_capacity(self.terms.len() + other.terms.len());
        let (mut i, mut j) = (0, 0);
        while i < self.terms.len() || j < other.terms.len() {
            if j == other.terms.len()
                || (i < self.terms.len() && self.terms[i].0 < other.terms[j].0)
            {
                out.push(self.terms[i].clone());
                i += 1;
            } else if i == self.terms.len() || other.terms[j].0 < self.terms[i].0 {
                out.push(other.terms[j].clone());
                j += 1;
            } else {
                let q = self.terms[i].1.add(&other.terms[j].1);
                if !q.is_zero() {
                    out.push((self.terms[i].0.clone(), q));
                }
                i += 1;
                j += 1;
            }
        }
        Self { terms: out }
    }

    fn neg(&self) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|(m, q)| (m.clone(), q.neg()))
                .collect(),
        }
    }

    fn mul(&self, other: &Self) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::default();
        }
        let mut out = Self::default();
        for (ma, qa) in &self.terms {
            for (mb, qb) in &other.terms {
                out = out.add(&Self {
                    terms: vec![(mono_mul(ma, mb), qa.mul(qb))],
                });
            }
        }
        out
    }

    fn mul_rat(&self, q: &QFast) -> Self {
        if q.is_zero() {
            return Self::default();
        }
        if q.is_one() {
            return self.clone();
        }
        Self {
            terms: self
                .terms
                .iter()
                .map(|(m, c)| (m.clone(), c.mul(q)))
                .collect(),
        }
    }

    fn div_rat(&self, q: &QFast) -> Option<Self> {
        if q.is_zero() {
            return None;
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for (m, c) in &self.terms {
            let d = c.div(q)?;
            if !d.is_zero() {
                terms.push((m.clone(), d));
            }
        }
        Some(Self { terms })
    }

    fn to_expr(&self, arena: &Arena) -> Option<ExprId> {
        if self.is_zero() {
            return Some(ExprId::ZERO);
        }
        let kind = RegionKind::Base;
        let mut terms = Vec::with_capacity(self.terms.len());
        for (mono, q) in &self.terms {
            let mut factors: Vec<ExprId> = Vec::with_capacity(mono.len() + 1);
            if !q.is_one() || mono.is_empty() {
                factors.push(q.to_expr(arena)?);
            }
            for &(sid, e) in mono {
                let sym = arena.intern_sym(kind, SymbolId(sid));
                if e == 1 {
                    factors.push(sym);
                } else {
                    factors.push(arena.pow(kind, sym, arena.int(kind, e as i64)));
                }
            }
            terms.push(arena.mul(kind, &factors));
        }
        Some(arena.add(kind, &terms))
    }
}

// ----------------------------------------------------------------------
// Scalar trait
// ----------------------------------------------------------------------

/// Coefficient ring used by [`RatSeries`].
pub(crate) trait Scalar: Clone + std::fmt::Debug {
    fn zero() -> Self;
    fn one() -> Self;
    fn is_zero(&self) -> bool;
    fn is_one(&self) -> bool;
    fn add(&self, other: &Self) -> Self;
    fn neg(&self) -> Self;
    fn mul(&self, other: &Self) -> Self;
    /// Multiplies every rational factor by `q`.
    fn mul_rat(&self, q: &QFast) -> Self;
    /// Divides every rational factor by the integer `k`.
    fn div_int(&self, k: i64) -> Option<Self>;
    /// Full ring division; only available for the rational ring.
    fn try_div(&self, other: &Self) -> Option<Self>;
    fn from_qfast(q: QFast) -> Self;
    fn from_symbol(sym: SymbolId) -> Option<Self>;
    fn to_expr(&self, arena: &Arena) -> Option<ExprId>;
}

impl Scalar for QFast {
    fn zero() -> Self {
        QZERO
    }

    fn one() -> Self {
        QONE
    }

    fn is_zero(&self) -> bool {
        QFast::is_zero(self)
    }

    fn is_one(&self) -> bool {
        QFast::is_one(self)
    }

    fn add(&self, other: &Self) -> Self {
        QFast::add(self, other)
    }

    fn neg(&self) -> Self {
        QFast::neg(self)
    }

    fn mul(&self, other: &Self) -> Self {
        QFast::mul(self, other)
    }

    fn mul_rat(&self, q: &QFast) -> Self {
        self.mul(q)
    }

    fn div_int(&self, k: i64) -> Option<Self> {
        self.div(&QFast::from_i128(k as i128))
    }

    fn try_div(&self, other: &Self) -> Option<Self> {
        self.div(other)
    }

    fn from_qfast(q: QFast) -> Self {
        q
    }

    fn from_symbol(_sym: SymbolId) -> Option<Self> {
        None
    }

    fn to_expr(&self, arena: &Arena) -> Option<ExprId> {
        QFast::to_expr(self, arena)
    }
}

impl Scalar for PolyQ {
    fn zero() -> Self {
        Self::default()
    }

    fn one() -> Self {
        Self::constant(QONE)
    }

    fn is_zero(&self) -> bool {
        PolyQ::is_zero(self)
    }

    fn is_one(&self) -> bool {
        PolyQ::is_one(self)
    }

    fn add(&self, other: &Self) -> Self {
        PolyQ::add(self, other)
    }

    fn neg(&self) -> Self {
        PolyQ::neg(self)
    }

    fn mul(&self, other: &Self) -> Self {
        PolyQ::mul(self, other)
    }

    fn mul_rat(&self, q: &QFast) -> Self {
        PolyQ::mul_rat(self, q)
    }

    fn div_int(&self, k: i64) -> Option<Self> {
        self.div_rat(&QFast::from_i128(k as i128))
    }

    fn try_div(&self, other: &Self) -> Option<Self> {
        // Only a numeric constant is invertible inside the polynomial ring.
        if other.terms.len() == 1 && other.terms[0].0.is_empty() {
            self.div_rat(&other.terms[0].1)
        } else {
            None
        }
    }

    fn from_qfast(q: QFast) -> Self {
        Self::constant(q)
    }

    fn from_symbol(sym: SymbolId) -> Option<Self> {
        Some(Self::symbol(sym))
    }

    fn to_expr(&self, arena: &Arena) -> Option<ExprId> {
        PolyQ::to_expr(self, arena)
    }
}

// ----------------------------------------------------------------------
// Dense integer-exponent series
// ----------------------------------------------------------------------

/// Dense integer-exponent series: `c[i]` is the coefficient of `t^(val + i)`.
#[derive(Clone, Debug)]
pub(crate) struct RatSeries<S: Scalar> {
    pub(crate) c: Vec<S>,
    pub(crate) val: i64,
}

impl<S: Scalar> RatSeries<S> {
    pub(crate) fn zero() -> Self {
        Self {
            c: Vec::new(),
            val: 0,
        }
    }

    pub(crate) fn one() -> Self {
        Self {
            c: vec![S::one()],
            val: 0,
        }
    }

    pub(crate) fn constant(q: S) -> Self {
        if q.is_zero() {
            Self::zero()
        } else {
            Self { c: vec![q], val: 0 }
        }
    }

    pub(crate) fn var() -> Self {
        Self {
            c: vec![S::one()],
            val: 1,
        }
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.c.is_empty()
    }

    fn add(&self, other: &Self, n: i64) -> Self {
        if self.is_zero() {
            return other.clone().trunc(n);
        }
        if other.is_zero() {
            return self.clone().trunc(n);
        }
        let val = self.val.min(other.val);
        if val >= n {
            return Self::zero();
        }
        let len = (n - val) as usize;
        let mut c: Vec<S> = vec![S::zero(); len];
        for (s, off) in [(self, self.val - val), (other, other.val - val)] {
            for (i, q) in s.c.iter().enumerate() {
                let idx = off as usize + i;
                if idx >= len {
                    break;
                }
                c[idx] = c[idx].add(q);
            }
        }
        Self::trimmed(c, val)
    }

    fn neg(&self) -> Self {
        Self {
            c: self.c.iter().map(S::neg).collect(),
            val: self.val,
        }
    }

    fn sub(&self, other: &Self, n: i64) -> Self {
        self.add(&other.neg(), n)
    }

    fn scale(&self, q: &QFast) -> Self {
        if q.is_zero() {
            return Self::zero();
        }
        Self {
            c: self.c.iter().map(|c| c.mul_rat(q)).collect(),
            val: self.val,
        }
    }

    fn mul(&self, other: &Self, n: i64) -> Self {
        if self.is_zero() || other.is_zero() {
            return Self::zero();
        }
        let val = self.val + other.val;
        if val >= n {
            return Self::zero();
        }
        let len = ((n - val) as usize).min(self.c.len() + other.c.len() - 1);
        let mut c: Vec<S> = vec![S::zero(); len];
        for (i, a) in self.c.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            let max_j = len.saturating_sub(i);
            for (j, b) in other.c.iter().take(max_j).enumerate() {
                if b.is_zero() {
                    continue;
                }
                let idx = i + j;
                c[idx] = c[idx].add(&a.mul(b));
            }
        }
        Self::trimmed(c, val)
    }

    /// Drops leading/trailing zeros and fixes the valuation.
    fn trimmed(mut c: Vec<S>, val: i64) -> Self {
        let Some(first) = c.iter().position(|q| !q.is_zero()) else {
            return Self::zero();
        };
        if first > 0 {
            c.drain(..first);
        }
        while c.last().is_some_and(|q| q.is_zero()) {
            c.pop();
        }
        Self {
            c,
            val: val + first as i64,
        }
    }

    /// Truncates to exponents strictly below `n`.
    pub(crate) fn trunc(self, n: i64) -> Self {
        if self.is_zero() || self.val >= n {
            return Self::zero();
        }
        let len = (n - self.val) as usize;
        if self.c.len() > len {
            let mut c = self.c;
            c.truncate(len);
            Self { c, val: self.val }
        } else {
            self
        }
    }

    /// Dense coefficients from exponent 0 to `n-1`, when `val >= 0`.
    fn dense_from_zero(&self, n: usize) -> Option<Vec<S>> {
        if self.is_zero() {
            return Some(Vec::new());
        }
        if self.val < 0 {
            return None;
        }
        let mut out: Vec<S> = vec![S::zero(); n];
        for (i, q) in self.c.iter().enumerate() {
            let e = self.val + i as i64;
            if e >= n as i64 {
                break;
            }
            out[e as usize] = q.clone();
        }
        Some(out)
    }

    /// `1 / self`, exact through exponent `n-1`.
    fn inv(&self, n: i64) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        let a0 = &self.c[0];
        let inv0 = S::one().try_div(a0)?;
        let val = -self.val;
        if val >= n {
            return Some(Self::zero());
        }
        let len = (n - val) as usize;
        let mut h: Vec<S> = vec![S::zero(); len];
        h[0] = inv0.clone();
        for k in 1..len {
            let jmax = k.min(self.c.len().saturating_sub(1));
            let mut acc = S::zero();
            for j in 1..=jmax {
                let aj = &self.c[j];
                if aj.is_zero() {
                    continue;
                }
                acc = acc.add(&aj.mul(&h[k - j]));
            }
            h[k] = acc.neg().mul(&inv0);
        }
        Some(Self::trimmed(h, val))
    }

    /// `exp(self)` for a series with `val >= 1` (zero constant term).
    fn exp_unit(&self, n: i64) -> Option<Self> {
        if n <= 0 {
            return Some(Self::zero());
        }
        let g = self.dense_from_zero(n as usize)?;
        let len = n as usize;
        let mut h: Vec<S> = vec![S::zero(); len];
        h[0] = S::one();
        for k in 1..len {
            let mut acc = S::zero();
            for j in 1..=k {
                let gj = &g[j];
                if gj.is_zero() {
                    continue;
                }
                let scaled = gj.mul_rat(&QFast::from_i128(j as i128));
                acc = acc.add(&scaled.mul(&h[k - j]));
            }
            h[k] = acc.div_int(k as i64)?;
        }
        Some(Self::trimmed(h, 0))
    }

    /// `log(self)` for `self = 1 + O(t)`.
    fn log_unit(&self, n: i64) -> Option<Self> {
        if self.is_zero() || self.val != 0 || !self.c[0].is_one() {
            return None;
        }
        let g = self.dense_from_zero(n as usize)?;
        let len = n as usize;
        let mut h: Vec<S> = vec![S::zero(); len];
        for k in 1..len {
            let mut acc = S::zero();
            for j in 1..k {
                let gj = &g[j];
                if gj.is_zero() {
                    continue;
                }
                let scaled = gj.mul_rat(&QFast::from_i128((k - j) as i128));
                acc = acc.add(&scaled.mul(&h[k - j]));
            }
            let term = g[k].add(&acc.div_int(k as i64)?.neg());
            h[k] = term;
        }
        Some(Self::trimmed(h, 0))
    }

    /// Coupled `sin`/`cos` recurrences for `val >= 1`.
    fn sin_cos(&self, n: i64) -> Option<(Self, Self)> {
        let g = self.dense_from_zero(n as usize)?;
        let len = n as usize;
        let mut s: Vec<S> = vec![S::zero(); len];
        let mut c: Vec<S> = vec![S::zero(); len];
        if len > 0 {
            c[0] = S::one();
        }
        for k in 1..len {
            let mut sa = S::zero();
            let mut ca = S::zero();
            for j in 1..=k {
                let gj = &g[j];
                if gj.is_zero() {
                    continue;
                }
                let scaled = gj.mul_rat(&QFast::from_i128(j as i128));
                sa = sa.add(&scaled.mul(&c[k - j]));
                ca = ca.add(&scaled.mul(&s[k - j]));
            }
            s[k] = sa.div_int(k as i64)?;
            c[k] = ca.neg().div_int(k as i64)?;
        }
        Some((Self::trimmed(s, 0), Self::trimmed(c, 0)))
    }

    /// `self^p` for `self = 1 + O(t)` via Miller's recurrence.
    fn pow_unit(&self, p: &QFast, n: i64) -> Option<Self> {
        if self.is_zero() || self.val != 0 || !self.c[0].is_one() {
            return None;
        }
        let g = self.dense_from_zero(n as usize)?;
        let len = n as usize;
        let mut h: Vec<S> = vec![S::zero(); len];
        if len == 0 {
            return Some(Self::zero());
        }
        h[0] = S::one();
        for k in 1..len {
            let mut acc = S::zero();
            for j in 1..=k {
                let gj = &g[j];
                if gj.is_zero() {
                    continue;
                }
                let factor = p
                    .mul(&QFast::from_i128(j as i128))
                    .sub(&QFast::from_i128((k - j) as i128));
                if factor.is_zero() {
                    continue;
                }
                acc = acc.add(&gj.mul_rat(&factor).mul(&h[k - j]));
            }
            h[k] = acc.div_int(k as i64)?;
        }
        Some(Self::trimmed(h, 0))
    }

    /// `self^p` for an integer `p`, factoring the leading coefficient out.
    fn pow_int(&self, p: i64, n: i64) -> Option<Self> {
        if p == 0 {
            return Some(Self::one().trunc(n));
        }
        if self.is_zero() {
            return if p > 0 { Some(Self::zero()) } else { None };
        }
        if p < 0 {
            return self.inv(n)?.pow_int(-p, n);
        }
        let mut acc = Self::one().trunc(n);
        let mut base = self.clone().trunc(n);
        let mut k = p as u64;
        loop {
            if k & 1 == 1 {
                acc = acc.mul(&base, n);
            }
            k >>= 1;
            if k == 0 {
                break;
            }
            base = base.mul(&base, n);
        }
        Some(acc)
    }

    /// `self^p`: integer exponents use exact exponentiation by squaring;
    /// fractional powers require a unit series with constant term one.
    fn pow(&self, p: &QFast, n: i64) -> Option<Self> {
        let p_int = match p {
            QFast::Small(pn, pd)
                if *pd == 1 && *pn >= i64::MIN as i128 && *pn <= i64::MAX as i128 =>
            {
                Some(*pn as i64)
            }
            _ => None,
        };
        if let Some(k) = p_int {
            return self.pow_int(k, n);
        }
        if self.is_zero() || self.val != 0 || !self.c[0].is_one() {
            return None;
        }
        self.pow_unit(p, n)
    }

    /// Termwise integral; `None` when a `t^-1` term would produce `log(t)`.
    fn integrate(&self, n: i64) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::zero());
        }
        let mut c = Vec::with_capacity(self.c.len());
        for (i, q) in self.c.iter().enumerate() {
            let e = self.val + i as i64;
            let ep = e + 1;
            if ep == 0 {
                return None;
            }
            if ep >= n {
                break;
            }
            c.push(q.div_int(ep)?);
        }
        if c.is_empty() {
            return Some(Self::zero());
        }
        Some(Self::trimmed(c, self.val + 1))
    }

    /// Termwise derivative; the constant term (if any) drops out.
    fn deriv(&self, n: i64) -> Option<Self> {
        if self.is_zero() {
            return Some(Self::zero());
        }
        let mut c: Vec<S> = Vec::with_capacity(self.c.len());
        for (i, q) in self.c.iter().enumerate() {
            let e = self.val + i as i64;
            if e == 0 {
                c.push(S::zero());
                continue;
            }
            if e - 1 >= n {
                break;
            }
            let scale = QFast::from_i128(e as i128);
            c.push(q.mul_rat(&scale));
        }
        Some(Self::trimmed(c, self.val - 1))
    }

    /// Emits `(exponent, coefficient)` terms below `order` into `arena`.
    pub(crate) fn emit(&self, arena: &Arena, order: i64) -> Option<Vec<(Coeff8, ExprId)>> {
        if self.is_zero() {
            return Some(Vec::new());
        }
        let mut out = Vec::with_capacity(self.c.len());
        for (i, q) in self.c.iter().enumerate() {
            let e = self.val + i as i64;
            if e >= order {
                break;
            }
            if q.is_zero() {
                continue;
            }
            let cexpr = q.to_expr(arena)?;
            let exp = Coeff8::from_i128(e as i128, &arena.base_big);
            out.push((exp, cexpr));
        }
        Some(out)
    }
}

// ----------------------------------------------------------------------
// Expansion
// ----------------------------------------------------------------------

/// Expands `expr` (already written in `t`) into a series below `order`, using
/// the arena-free kernel. `None` means "use the symbolic engine".
pub(crate) fn fast_expand(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    order: u32,
) -> Option<Vec<(Coeff8, ExprId)>> {
    let (extra, _vlo, has_symbols) = analyze(arena, expr, var)?;
    let n = order.saturating_add(extra);
    if has_symbols {
        let s = rat_expand::<PolyQ>(arena, expr, var, n)?;
        s.emit(arena, order as i64)
    } else {
        let s = rat_expand::<QFast>(arena, expr, var, n)?;
        s.emit(arena, order as i64)
    }
}

fn scalar_leaf<S: Scalar>(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<S> {
    match arena.op(expr) {
        Op::Zero => Some(S::zero()),
        Op::Int | Op::Rat => {
            let (n, d) = util::rational(arena, expr)?;
            Some(S::from_qfast(QFast::from_rat(n, d)?))
        }
        Op::Sym => {
            let sym = SymbolId(arena.node(expr).payload as u32);
            if sym == var {
                None
            } else {
                S::from_symbol(sym)
            }
        }
        _ => None,
    }
}

fn rat_expand<S: Scalar>(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    order: u32,
) -> Option<RatSeries<S>> {
    let mut ex = RatExpand::<S> {
        arena,
        var,
        n: order as i64,
        _marker: std::marker::PhantomData,
    };
    ex.expand(expr)
}

struct RatExpand<'a, S: Scalar> {
    arena: &'a Arena,
    var: SymbolId,
    n: i64,
    _marker: std::marker::PhantomData<S>,
}

impl<S: Scalar> RatExpand<'_, S> {
    fn expand(&mut self, expr: ExprId) -> Option<RatSeries<S>> {
        if util::free_of(self.arena, expr, self.var) {
            return scalar_leaf::<S>(self.arena, expr, self.var).map(RatSeries::constant);
        }
        match self.arena.op(expr) {
            Op::Zero => Some(RatSeries::zero()),
            Op::Int | Op::Rat => {
                scalar_leaf::<S>(self.arena, expr, self.var).map(RatSeries::constant)
            }
            Op::Sym => {
                let sym = SymbolId(self.arena.node(expr).payload as u32);
                if sym == self.var {
                    Some(RatSeries::var())
                } else {
                    S::from_symbol(sym).map(RatSeries::constant)
                }
            }
            Op::Add => {
                let children = self.arena.children_of(expr).to_vec();
                let mut acc = RatSeries::zero();
                for c in children {
                    let t = self.expand(c)?;
                    acc = acc.add(&t, self.n);
                }
                Some(acc)
            }
            Op::Mul => {
                let children = self.arena.children_of(expr).to_vec();
                let mut acc = RatSeries::one();
                for c in children {
                    let t = self.expand(c)?;
                    acc = acc.mul(&t, self.n);
                }
                Some(acc)
            }
            Op::Pow => {
                let children = self.arena.children_of(expr).to_vec();
                if children.len() != 2 {
                    return None;
                }
                let base = self.expand(children[0])?;
                if !util::free_of(self.arena, children[1], self.var) {
                    return None;
                }
                let (pn, pd) = util::rational(self.arena, children[1])?;
                let p = QFast::from_rat(pn, pd)?;
                base.pow(&p, self.n)
            }
            Op::Fun => {
                let kind = self.arena.fun_kind(expr)?;
                let args = self.arena.children_of(expr);
                if args.len() != 1 {
                    return None;
                }
                let arg = self.expand(args[0])?;
                self.apply(kind, &arg)
            }
            Op::Ext => None,
        }
    }

    fn apply(&self, kind: zym_core::FunKind, arg: &RatSeries<S>) -> Option<RatSeries<S>> {
        use zym_core::FunKind;
        let n = self.n;
        if arg.is_zero() {
            return match kind {
                FunKind::Exp => Some(RatSeries::one().trunc(n)),
                FunKind::Sin
                | FunKind::Sinh
                | FunKind::Tan
                | FunKind::Tanh
                | FunKind::Asin
                | FunKind::Atan => Some(RatSeries::zero()),
                FunKind::Cos | FunKind::Cosh => Some(RatSeries::one().trunc(n)),
                _ => None,
            };
        }
        match kind {
            FunKind::Exp => {
                if arg.val < 1 {
                    return None;
                }
                arg.exp_unit(n)
            }
            FunKind::Log => {
                if arg.val != 0 || !arg.c[0].is_one() {
                    return None;
                }
                arg.log_unit(n)
            }
            FunKind::Sqrt => arg.pow(&QFast::from_rat(1, 2)?, n),
            FunKind::Sin | FunKind::Cos => {
                if arg.val < 1 {
                    return None;
                }
                let (s, c) = arg.sin_cos(n)?;
                Some(if kind == FunKind::Sin { s } else { c })
            }
            FunKind::Tan => {
                if arg.val < 1 {
                    return None;
                }
                let (s, c) = arg.sin_cos(n)?;
                let inv = c.inv(n)?;
                Some(s.mul(&inv, n))
            }
            FunKind::Cot => {
                if arg.val < 1 {
                    return None;
                }
                let (s, c) = arg.sin_cos(n)?;
                let inv = s.inv(n)?;
                Some(c.mul(&inv, n))
            }
            FunKind::Sec => {
                if arg.val < 1 {
                    return None;
                }
                let (_, c) = arg.sin_cos(n)?;
                c.inv(n)
            }
            FunKind::Csc => {
                if arg.val < 1 {
                    return None;
                }
                let (s, _) = arg.sin_cos(n)?;
                s.inv(n)
            }
            FunKind::Sinh | FunKind::Cosh | FunKind::Tanh => {
                if arg.val < 1 {
                    return None;
                }
                let plus = arg.exp_unit(n)?;
                let minus = arg.neg().exp_unit(n)?;
                let half = QFast::from_rat(1, 2)?;
                let sinh = plus.sub(&minus, n).scale(&half).trunc(n);
                let cosh = plus.add(&minus, n).scale(&half).trunc(n);
                match kind {
                    FunKind::Sinh => Some(sinh),
                    FunKind::Cosh => Some(cosh),
                    _ => {
                        let inv = cosh.inv(n)?;
                        Some(sinh.mul(&inv, n))
                    }
                }
            }
            FunKind::Asin | FunKind::Atan => {
                if arg.val < 1 {
                    return None;
                }
                let sq = arg.mul(arg, n);
                let one = RatSeries::one().trunc(n);
                let (h, p) = if kind == FunKind::Atan {
                    (one.add(&sq, n), QFast::from_i128(-1))
                } else {
                    (one.sub(&sq, n), QFast::from_rat(-1, 2)?)
                };
                let inv = h.pow(&p, n)?;
                // Chain rule: atan'(g) = g'/(1+g^2).
                let integrand = arg.deriv(n)?.mul(&inv, n);
                integrand.integrate(n)
            }
            FunKind::Abs => None,
        }
    }
}

// ----------------------------------------------------------------------
// Guard-band analysis
// ----------------------------------------------------------------------

const VLO_ZERO_SERIES: i64 = i64::MAX / 4;

fn sat_extra(v: i64) -> u32 {
    v.clamp(0, 4096) as u32
}

fn mul_vlo(a: i64, b: i64) -> i64 {
    a.saturating_add(b).min(VLO_ZERO_SERIES)
}

/// One `O(nodes)` scan that rejects unsupported expressions, records whether
/// symbolic parameters appear, and computes the guard band: a division of a
/// series with valuation `v` needs `2v` extra input terms, a power `a^p` with
/// `val(a) = v < 0` needs `(p-1)(-v)`, and a product with a negative-valuation
/// factor needs that valuation in extra terms.
pub(crate) fn analyze(arena: &Arena, expr: ExprId, var: SymbolId) -> Option<(u32, i64, bool)> {
    let mut memo = hashbrown::HashMap::new();
    analyze_node(arena, expr, var, &mut memo)
}

/// True when some `exp(g)` has an argument with strictly negative valuation
/// at the expansion point (`exp(1/t)`, `exp(-1/t)`): no Laurent/Puiseux
/// truncation can represent it, so the series engine can reject immediately
/// instead of failing once per candidate order.
pub(crate) fn has_essential_singularity(arena: &Arena, expr: ExprId, var: SymbolId) -> bool {
    let mut memo = hashbrown::HashMap::new();
    let mut seen: hashbrown::HashSet<ExprId> = hashbrown::HashSet::new();
    let mut stack = vec![expr];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        if arena.fun_kind(id) == Some(zym_core::FunKind::Exp) {
            let ch = arena.children_of(id);
            if ch.len() == 1 {
                if let Some((_, vlo, _)) = analyze_node(arena, ch[0], var, &mut memo) {
                    if vlo < 0 {
                        return true;
                    }
                }
            }
        }
        stack.extend_from_slice(arena.children_of(id));
    }
    false
}

fn analyze_node(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    memo: &mut hashbrown::HashMap<ExprId, (u32, i64, bool)>,
) -> Option<(u32, i64, bool)> {
    if let Some(&v) = memo.get(&expr) {
        return Some(v);
    }
    let out = match arena.op(expr) {
        Op::Zero => (0, VLO_ZERO_SERIES, false),
        Op::Int | Op::Rat => (0, 0, false),
        Op::Sym => {
            let sym = SymbolId(arena.node(expr).payload as u32);
            if sym == var {
                (0, 1, false)
            } else {
                (0, 0, true)
            }
        }
        Op::Add => {
            let children = arena.children_of(expr);
            let mut extra = 0u32;
            let mut vlo = VLO_ZERO_SERIES;
            let mut syms = false;
            for &c in children {
                let (e, v, s) = analyze_node(arena, c, var, memo)?;
                extra = extra.max(e);
                vlo = vlo.min(v);
                syms |= s;
            }
            (extra, vlo, syms)
        }
        Op::Mul => {
            let children = arena.children_of(expr);
            let mut stats = Vec::with_capacity(children.len());
            for &c in children {
                stats.push(analyze_node(arena, c, var, memo)?);
            }
            let mut extra = 0u32;
            let mut vlo = 0i64;
            let mut syms = false;
            for (i, &(ei, vi, si)) in stats.iter().enumerate() {
                let mut other: i64 = 0;
                for (j, &(_, vj, _)) in stats.iter().enumerate() {
                    if i != j {
                        other = other.saturating_add(vj.min(0));
                    }
                }
                extra = extra.max(ei.saturating_add(sat_extra(-other)));
                vlo = mul_vlo(vlo, vi);
                syms |= si;
            }
            (extra, vlo, syms)
        }
        Op::Pow => {
            let ch = arena.children_of(expr);
            if ch.len() != 2 {
                return None;
            }
            if !util::free_of(arena, ch[1], var) {
                return None;
            }
            let (pn, pd) = util::rational(arena, ch[1])?;
            let (be, bv, bs) = analyze_node(arena, ch[0], var, memo)?;
            let es = analyze_node(arena, ch[1], var, memo)?;
            let syms = bs || es.2;
            if pd != 1 {
                if bv > 0 {
                    return None;
                }
                (be, 0, syms)
            } else {
                if pn < i64::MIN as i128 || pn > i64::MAX as i128 {
                    return None;
                }
                let p = pn as i64;
                let vlo = bv.saturating_mul(p).min(VLO_ZERO_SERIES);
                let extra = if p > 0 {
                    be.saturating_add(sat_extra((p - 1).saturating_mul((-bv).max(0))))
                } else if p < 0 {
                    be.saturating_add(sat_extra(
                        (2 * bv).max(0) + ((-p) - 1).saturating_mul(bv.max(0)),
                    ))
                } else {
                    0
                };
                (extra.min(4096), vlo, syms)
            }
        }
        Op::Fun => {
            let kind = arena.fun_kind(expr)?;
            let ch = arena.children_of(expr);
            if ch.len() != 1 {
                return None;
            }
            let (arg_extra, arg_vlo, arg_syms) = analyze_node(arena, ch[0], var, memo)?;
            use zym_core::FunKind;
            let odd_val = |v: i64| if v >= 1 { v } else { 0 };
            match kind {
                FunKind::Exp | FunKind::Log | FunKind::Sqrt => (arg_extra, 0, arg_syms),
                FunKind::Sin
                | FunKind::Tan
                | FunKind::Sinh
                | FunKind::Tanh
                | FunKind::Asin
                | FunKind::Atan => (arg_extra, odd_val(arg_vlo), arg_syms),
                FunKind::Cos | FunKind::Cosh | FunKind::Sec => (arg_extra, 0, arg_syms),
                FunKind::Cot | FunKind::Csc => {
                    let own_vlo = -odd_val(arg_vlo);
                    let delta = if arg_vlo > 0 { 2 * arg_vlo } else { 0 };
                    (
                        arg_extra.saturating_add(sat_extra(delta)).min(4096),
                        own_vlo,
                        arg_syms,
                    )
                }
                FunKind::Abs => return None,
            }
        }
        Op::Ext => return None,
    };
    memo.insert(expr, out);
    Some(out)
}

#[cfg(test)]
mod differential {
    use super::*;
    use zym_core::{FunKind, RegionKind};

    type Builder = fn(&Arena, SymbolId, ExprId) -> ExprId;

    fn b() -> RegionKind {
        RegionKind::Base
    }

    fn fun(arena: &Arena, f: FunKind, x: ExprId) -> ExprId {
        arena.fun(b(), f, &[x])
    }

    fn rat_of(arena: &Arena, c: ExprId) -> Option<(i128, i128)> {
        let coeff = arena.coeff_of(c)?;
        let s = coeff.to_string_value(&arena.base_big);
        match s.split_once('/') {
            Some((n, d)) => Some((n.parse().ok()?, d.parse().ok()?)),
            None => Some((s.parse().ok()?, 1)),
        }
    }

    fn check_cases(cases: &[(&str, Builder, u32)]) {
        for &(name, build, order) in cases {
            let arena = Arena::new(64);
            let xs = arena.symbol("x");
            let x = arena.intern_sym(b(), xs);
            let e = build(&arena, xs, x);
            let fast = fast_expand(&arena, e, xs, order)
                .unwrap_or_else(|| panic!("{name}: fast path declined"));
            let slow = crate::series::series_symbolic_terms(&arena, e, xs, order)
                .unwrap_or_else(|err| panic!("{name}: symbolic path failed: {err:?}"));
            assert_eq!(fast.len(), slow.len(), "{name}: term count");
            for (i, (&(fe, fc), &(se, sc))) in fast.iter().zip(slow.iter()).enumerate() {
                assert_eq!(
                    fe.to_string_value(&arena.base_big),
                    se.to_string_value(&arena.base_big),
                    "{name}: exponent {i}"
                );
                let a = rat_of(&arena, fc)
                    .unwrap_or_else(|| panic!("{name}: fast coefficient {i} is not rational"));
                let b = rat_of(&arena, sc)
                    .unwrap_or_else(|| panic!("{name}: symbolic coefficient {i} is not rational"));
                assert_eq!(a, b, "{name}: coefficient at term {i}");
            }
        }
    }

    #[test]
    fn rat_series_matches_symbolic_all_functions() {
        let cases: &[(&str, Builder, u32)] = &[
            ("exp", |a, _, x| fun(a, FunKind::Exp, x), 12),
            (
                "log1p",
                |a, _, x| fun(a, FunKind::Log, a.add(b(), &[a.int(b(), 1), x])),
                12,
            ),
            (
                "sqrt1p",
                |a, _, x| fun(a, FunKind::Sqrt, a.add(b(), &[a.int(b(), 1), x])),
                12,
            ),
            ("sin", |a, _, x| fun(a, FunKind::Sin, x), 12),
            ("cos", |a, _, x| fun(a, FunKind::Cos, x), 12),
            ("tan", |a, _, x| fun(a, FunKind::Tan, x), 14),
            ("cot", |a, _, x| fun(a, FunKind::Cot, x), 12),
            ("sec", |a, _, x| fun(a, FunKind::Sec, x), 12),
            ("csc", |a, _, x| fun(a, FunKind::Csc, x), 12),
            ("sinh", |a, _, x| fun(a, FunKind::Sinh, x), 12),
            ("cosh", |a, _, x| fun(a, FunKind::Cosh, x), 12),
            ("tanh", |a, _, x| fun(a, FunKind::Tanh, x), 12),
            ("asin", |a, _, x| fun(a, FunKind::Asin, x), 12),
            ("atan", |a, _, x| fun(a, FunKind::Atan, x), 12),
        ];
        check_cases(cases);
    }

    #[test]
    fn rat_series_matches_symbolic_compositions() {
        let cases: &[(&str, Builder, u32)] = &[
            (
                "exp_sin_20",
                |a, _, x| fun(a, FunKind::Exp, fun(a, FunKind::Sin, x)),
                20,
            ),
            ("tan_20", |a, _, x| fun(a, FunKind::Tan, x), 20),
            (
                "csc_16",
                |a, _, x| {
                    let s = fun(a, FunKind::Sin, x);
                    a.pow(b(), s, a.int(b(), -1))
                },
                16,
            ),
            (
                "sqrt1p_sin_14",
                |a, _, x| {
                    let s = fun(a, FunKind::Sin, x);
                    fun(a, FunKind::Sqrt, a.add(b(), &[a.int(b(), 1), s]))
                },
                14,
            ),
        ];
        check_cases(cases);
    }

    #[test]
    fn rat_series_matches_symbolic_negative_exponents() {
        let cases: &[(&str, Builder, u32)] = &[
            ("inv_x3", |a, _, x| a.pow(b(), x, a.int(b(), -3)), 8),
            (
                "inv_1px2",
                |a, _, x| {
                    let base = a.add(b(), &[a.int(b(), 1), x]);
                    a.pow(b(), base, a.int(b(), -2))
                },
                10,
            ),
            (
                "x2_exp",
                |a, _, x| {
                    let x2 = a.pow(b(), x, a.int(b(), 2));
                    a.mul(b(), &[x2, fun(a, FunKind::Exp, x)])
                },
                10,
            ),
        ];
        check_cases(cases);
    }

    #[test]
    fn fractional_powers_fall_back_to_puiseux() {
        let arena = Arena::new(32);
        let xs = arena.symbol("x");
        let x = arena.intern_sym(b(), xs);
        for (name, half) in [("sqrt_x", (1i128, 2i128)), ("x_3_2", (3, 2))] {
            let e = arena.pow(b(), x, arena.rat(b(), half.0 as i64, half.1 as i64));
            assert!(
                fast_expand(&arena, e, xs, 8).is_none(),
                "{name}: fractional valuation must decline the integer-exponent kernel"
            );
            let terms = crate::series::series_symbolic_terms(&arena, e, xs, 8)
                .unwrap_or_else(|err| panic!("{name}: symbolic puiseux failed: {err:?}"));
            assert_eq!(terms.len(), 1, "{name}: single Puiseux term");
            assert_eq!(
                terms[0].0.to_string_value(&arena.base_big),
                format!("{}/{}", half.0, half.1),
                "{name}: fractional exponent"
            );
        }
    }

    #[test]
    fn qfast_overflow_falls_back_and_demotes() {
        // (i128::MAX / 2 + 1) * 4 = 2^128, which overflows i128.
        let half = QFast::Small(i128::MAX / 2 + 1, 1);
        let four = QFast::from_i128(4);
        let big = half.mul(&four);
        assert!(matches!(big, QFast::Big(_)), "expected the Big fallback");
        let expected = BigVal::from_parts(Integer::from(1u32) << 128u32, Integer::from(1u32))
            .expect("non-zero denominator");
        assert_eq!(big.to_big(), expected);
        // A big value that reduces to one demotes back to the inline form.
        let one = big.div(&big).expect("division");
        assert!(matches!(one, QFast::Small(1, 1)));
    }

    #[test]
    fn abs_is_assumption_gated_symbolic() {
        // The 15th FunKind: `Abs` has no rational-series recurrence, so the
        // kernel must decline and the symbolic engine answers under the sign
        // that is actually provable (`|1 + x| = 1 + x` near 0).
        let arena = Arena::new(32);
        let xs = arena.symbol("x");
        let x = arena.intern_sym(b(), xs);
        let e = fun(
            &arena,
            FunKind::Abs,
            arena.add(b(), &[arena.int(b(), 1), x]),
        );
        assert!(fast_expand(&arena, e, xs, 8).is_none());
        let terms =
            crate::series::series_symbolic_terms(&arena, e, xs, 8).expect("symbolic abs series");
        assert_eq!(terms.len(), 2);
        assert_eq!(terms[0].0.to_string_value(&arena.base_big), "0");
        assert_eq!(terms[0].1, ExprId::ONE);
        assert_eq!(terms[1].0.to_string_value(&arena.base_big), "1");
        assert_eq!(terms[1].1, ExprId::ONE);
    }

    #[test]
    fn symbolic_parameter_series_uses_polynomial_ring() {
        // exp(a*x) * sin(b*x): the fast path must be taken with PolyQ
        // coefficients and match a direct expansion of the known series
        // b*x + a*b*x^2 + (a^2 b/2 - b^3/6) x^3 + ...
        let arena = Arena::new(64);
        let xs = arena.symbol("x");
        let x = arena.intern_sym(b(), xs);
        let a_sym = arena.symbol("a");
        let b_sym = arena.symbol("b");
        let ae = arena.intern_sym(b(), a_sym);
        let be = arena.intern_sym(b(), b_sym);
        let e = arena.mul(
            b(),
            &[
                fun(&arena, FunKind::Exp, arena.mul(b(), &[ae, x])),
                fun(&arena, FunKind::Sin, arena.mul(b(), &[be, x])),
            ],
        );
        let terms = fast_expand(&arena, e, xs, 8).expect("PolyQ fast path");
        assert_eq!(terms.len(), 7);
        let exps: Vec<String> = terms
            .iter()
            .map(|(c, _)| c.to_string_value(&arena.base_big))
            .collect();
        assert_eq!(exps, ["1", "2", "3", "4", "5", "6", "7"]);
        // Every coefficient is a polynomial in a and b (no remaining x).
        for &(_, c) in &terms {
            assert!(util::free_of(&arena, c, xs), "coefficient depends on x");
        }
    }
}
