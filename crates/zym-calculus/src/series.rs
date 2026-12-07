//! Truncated formal power series: Taylor, Laurent and Puiseux.
//!
//! A [`Series`] is a list of `(exponent, coefficient)` terms in strictly
//! ascending exact rational exponent order; every coefficient is free of the
//! expansion variable. Exponents may be negative (Laurent) or fractional
//! (Puiseux).
//!
//! Logarithmic behaviour stays exact: at a finite point the engine works with
//! `t = x - x0` and represents `log(t)` by a fresh internal symbol. That keeps
//! `log(x)` at `0+`, `x*log(x)` at `0+` and similar limits exact without ever
//! truncating a logarithm.
//!
//! All heavy work runs in the thread-local private arena; only canonical
//! coefficients are copied back into the caller's base region.

use zym_core::{
    Arena, BigArena, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, SymbolId,
};
use zym_rules::fxhash::FxHashMap;

use crate::error::CalculusError;
use crate::inert::order_term;
use crate::ratq;
use crate::util;
use crate::Direction;

/// Series flavour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesKind {
    /// No negative or fractional exponents.
    Taylor,
    /// Some negative integer exponent.
    Laurent,
    /// Some fractional exponent.
    Puiseux,
}

/// Truncated series of one variable around one point.
#[derive(Clone, Debug)]
pub struct Series {
    /// Expansion variable symbol (in the caller's arena).
    pub var: SymbolId,
    /// Finite expansion point, or the `+oo` / `-oo` constant.
    pub point: ExprId,
    /// Exclusive truncation order `N` (`O(t^N)`).
    pub order: Coeff8,
    /// `(exponent, coefficient)` in strictly ascending exponent order.
    pub terms: Vec<(Coeff8, ExprId)>,
    pub kind: SeriesKind,
}

const MAX_DEPTH: usize = 48;
const MAX_BINOMIAL_INDEX: u32 = 160;
/// Extra internal order so that dividing by a negative power or composing
/// with a vanishing factor still fills the requested range completely.
const ORDER_GUARD: u32 = 8;

/// Ascending term list.
type Terms = Vec<(Coeff8, ExprId)>;

/// Working context bound to one arena, one expansion variable and one
/// truncation order.
struct Ctx<'a> {
    arena: &'a Arena,
    region: RegionKind,
    var: SymbolId,
    order: Coeff8,
    /// Symbol standing for `log(t)` inside coefficient expressions.
    log: SymbolId,
    depth: usize,
    /// Per-call DAG memo: a shared subexpression is expanded once.
    memo: FxHashMap<ExprId, Terms>,
}

fn kind_of_terms(terms: &Terms, big: &BigArena) -> SeriesKind {
    let mut kind = SeriesKind::Taylor;
    for &(e, _) in terms {
        if e.is_integer(big) {
            if e.is_negative(big) {
                kind = SeriesKind::Laurent;
            }
        } else {
            return SeriesKind::Puiseux;
        }
    }
    kind
}

impl<'a> Ctx<'a> {
    fn new(
        arena: &'a Arena,
        region: RegionKind,
        var: SymbolId,
        order: Coeff8,
        log: SymbolId,
    ) -> Self {
        // Normalise the truncation order into this context's big arena.
        let order = arena.coeff_for(region, order);
        Self {
            arena,
            region,
            var,
            order,
            log,
            depth: 0,
            memo: FxHashMap::default(),
        }
    }

    #[inline]
    fn big(&self) -> &'a BigArena {
        self.arena.big_for(self.region)
    }

    // -- coefficient construction -------------------------------------

    #[inline]
    fn e_add(&self, a: ExprId, b: ExprId) -> ExprId {
        self.arena.add(self.region, &[a, b])
    }

    #[inline]
    fn e_mul(&self, a: ExprId, b: ExprId) -> ExprId {
        self.arena.mul(self.region, &[a, b])
    }

    #[inline]
    fn e_neg(&self, a: ExprId) -> ExprId {
        self.arena.neg(self.region, a)
    }

    #[inline]
    fn e_rat(&self, num: i128, den: i128) -> ExprId {
        util::build_rat(self.arena, self.region, num, den)
    }

    #[inline]
    fn e_one(&self) -> ExprId {
        ExprId::ONE
    }

    fn e_div(&self, a: ExprId, b: ExprId) -> ExprId {
        let inv = util::build_pow(self.arena, self.region, b, self.e_rat(-1, 1));
        self.e_mul(a, inv)
    }

    fn e_coeff(&self, c: Coeff8) -> ExprId {
        self.arena.intern_int(self.region, c)
    }

    fn c_zero(&self, e: ExprId) -> bool {
        util::is_numeric_zero(self.arena, e) || util::is_zero(self.arena, e)
    }

    fn c_one(&self, e: ExprId) -> bool {
        util::is_numeric_one(self.arena, e) || util::is_one(self.arena, e)
    }

    /// Ground folding used for function values at the constant term.
    fn e_fold(&self, e: ExprId) -> ExprId {
        zym_rules::simplify_fast(self.arena, e)
    }

    fn c_add(&self, a: Coeff8, b: Coeff8) -> Coeff8 {
        a.add(b, self.big())
    }

    fn c_neg(&self, a: Coeff8) -> Coeff8 {
        a.neg(self.big())
    }

    fn c_mul(&self, a: Coeff8, b: Coeff8) -> Coeff8 {
        a.mul(b, self.big())
    }

    fn c_div(&self, a: Coeff8, b: Coeff8) -> Option<Coeff8> {
        a.div(b, self.big())
    }

    fn c_int(&self, v: i128) -> Coeff8 {
        Coeff8::from_i128(v, self.big())
    }

    fn c_is_zero(&self, c: Coeff8) -> bool {
        c.is_zero(self.big())
    }

    fn c_is_one(&self, c: Coeff8) -> bool {
        c.is_one(self.big())
    }

    fn c_cmp(&self, a: Coeff8, b: Coeff8) -> std::cmp::Ordering {
        a.cmp_content(b, self.big())
    }

    fn c_lt(&self, a: Coeff8, b: Coeff8) -> bool {
        self.c_cmp(a, b) == std::cmp::Ordering::Less
    }

    fn c_add_i(&self, a: Coeff8, v: i128) -> Coeff8 {
        a.add(self.c_int(v), self.big())
    }

    /// Imports exponents into this context's big arena so all arithmetic
    /// compares values owned by the same `BigArena`.
    fn import(&self, terms: &Terms) -> Terms {
        terms
            .iter()
            .map(|&(e, c)| (self.arena.coeff_for(self.region, e), c))
            .collect()
    }

    // -- term list normalisation --------------------------------------

    fn norm(&self, mut terms: Terms) -> Terms {
        terms.zym_stable_by(|a, b| self.c_cmp(a.0, b.0));
        let mut out: Terms = Vec::with_capacity(terms.len());
        for (e, c) in terms {
            if let Some(last) = out.last_mut() {
                if last.0.content_eq(e, self.big()) {
                    last.1 = self.e_add(last.1, c);
                    continue;
                }
            }
            out.push((e, c));
        }
        out.retain_mut(|(_, c)| {
            match zym_rules::is_zero_algebraic_probe(self.arena, *c) {
                Some(true) => false,
                Some(false) => true,
                // Transcendental coefficients keep the historical
                // simplification fallback so log/power handling sees a
                // normalised leading term.
                None => {
                    let folded = self.e_fold(*c);
                    *c = folded;
                    match crate::laurent::series_coefficient_zero_probe(self.arena, folded) {
                        Some(true) => false,
                        Some(false) | None => !self.c_zero(folded),
                    }
                }
            }
        });
        out
    }

    fn one_series(&self) -> Terms {
        vec![(Coeff8::ZERO, self.e_one())]
    }

    fn zero_series(&self) -> Terms {
        Vec::new()
    }

    fn add(&self, a: &Terms, b: &Terms) -> Terms {
        let mut all = Vec::with_capacity(a.len() + b.len());
        all.extend_from_slice(a);
        all.extend_from_slice(b);
        self.norm(all)
    }

    fn neg(&self, a: &Terms) -> Terms {
        a.iter().map(|&(e, c)| (e, self.e_neg(c))).collect()
    }

    fn sub(&self, a: &Terms, b: &Terms) -> Terms {
        self.add(a, &self.neg(b))
    }

    fn scale(&self, a: &Terms, c: ExprId) -> Terms {
        if self.c_zero(c) {
            return self.zero_series();
        }
        self.norm(
            a.iter()
                .map(|&(e, ci)| (e, self.e_mul(ci, c)))
                .collect::<Vec<_>>(),
        )
    }

    fn mul(&self, a: &Terms, b: &Terms) -> Terms {
        let mut out = Vec::new();
        for &(e1, c1) in a {
            for &(e2, c2) in b {
                let e = self.c_add(e1, e2);
                if self.c_lt(e, self.order) {
                    out.push((e, self.e_mul(c1, c2)));
                }
            }
        }
        self.norm(out)
    }

    /// Constant term, if the series has an explicit `t^0` term.
    fn const_term(&self, a: &Terms) -> Option<ExprId> {
        match a.first() {
            Some(&(e, c)) if self.c_is_zero(e) => Some(c),
            _ => None,
        }
    }

    /// Series minus its constant term (strictly positive valuation).
    fn without_const(&self, a: &Terms) -> Terms {
        let mut out = a.to_vec();
        if let Some(&(e, _)) = out.first() {
            if self.c_is_zero(e) {
                out.remove(0);
            }
        }
        out
    }

    fn valuation(&self, a: &Terms) -> Option<Coeff8> {
        a.first().map(|&(e, _)| e)
    }

    // -- series arithmetic --------------------------------------------

    /// Coefficient at an integer exponent; zero when absent.
    fn coef_at(&self, terms: &Terms, e: i64) -> ExprId {
        let big = self.big();
        for &(ee, c) in terms {
            match ee.to_i64(big) {
                Some(v) if v == e => return c,
                Some(v) if v > e => break,
                _ => {}
            }
        }
        ExprId::ZERO
    }

    /// One canonical addition per coefficient (the inner-cleanup rule).
    fn e_sum(&self, terms: &[ExprId]) -> ExprId {
        if terms.is_empty() {
            ExprId::ZERO
        } else {
            self.arena.add(self.region, terms)
        }
    }

    /// Integer truncation order, when the context order is an integer.
    fn order_n(&self) -> Option<i64> {
        self.order.to_i64(self.big())
    }

    /// True when every exponent is an integer (so coefficient arrays are
    /// dense). Fractional-exponent series keep the binomial slow paths.
    fn has_integer_exponents(&self, terms: &Terms) -> bool {
        terms.iter().all(|&(e, _)| e.is_integer(self.big()))
    }

    fn terms_from_vec(&self, h: &[ExprId]) -> Terms {
        let mut out = Vec::with_capacity(h.len());
        for (k, &c) in h.iter().enumerate() {
            if c == ExprId::ZERO {
                continue;
            }
            match zym_rules::is_zero_algebraic_probe(self.arena, c) {
                Some(true) => {}
                Some(false) => out.push((self.c_int(k as i128), c)),
                None => {
                    let folded = self.e_fold(c);
                    match crate::laurent::series_coefficient_zero_probe(self.arena, folded) {
                        Some(true) => {}
                        Some(false) | None => {
                            if !self.c_zero(folded) {
                                out.push((self.c_int(k as i128), folded));
                            }
                        }
                    }
                }
            }
        }
        out
    }

    /// `a^p` for an exponent expression `p` free of the expansion variable.
    ///
    /// The unit part is expanded with Miller's `O(n^2)` recurrence
    /// `h_k = (1/k) sum_j (p*j - (k-j)) u_j h_{k-j}`; non-integer exponents
    /// fall back to the binomial product loop.
    fn pow_series(&self, a: &Terms, p: ExprId) -> Result<Terms, CalculusError> {
        let p_num = self.p_num(p);
        let Some(v) = self.valuation(a) else {
            return self.pow_series_binomial(a, p);
        };
        if !v.is_integer(self.big()) || !self.has_integer_exponents(a) {
            return self.pow_series_binomial(a, p);
        }
        let Some(order_n) = self.order_n() else {
            return self.pow_series_binomial(a, p);
        };
        let c0 = a[0].1;
        let new_v = match p_num {
            Some(c) => self.c_mul(v, c),
            None => {
                if !self.c_is_zero(v) {
                    return Err(CalculusError::Unsupported(
                        "symbolic exponent on a vanishing leading term",
                    ));
                }
                Coeff8::ZERO
            }
        };
        let inv_c0 = self.e_div(self.e_one(), c0);
        let mut unit: Terms = Vec::with_capacity(a.len());
        for &(e, c) in a {
            unit.push((self.c_add(e, self.c_neg(v)), self.e_mul(c, inv_c0)));
        }
        let mut rest = unit;
        rest.remove(0); // the constant 1
        let Some(vi) = v.to_i64(self.big()) else {
            return self.pow_series_binomial(a, p);
        };
        // `rest` starts at exponent 1 in the shifted variable.
        let mut h: Vec<ExprId> = vec![ExprId::ZERO; order_n.max(0) as usize];
        if h.is_empty() {
            return Ok(self.zero_series());
        }
        h[0] = ExprId::ONE;
        for k in 1..order_n as usize {
            let mut acc: Vec<ExprId> = Vec::new();
            for j in 1..=k {
                let uj = self.coef_at(&rest, j as i64);
                if uj == ExprId::ZERO {
                    continue;
                }
                let hk = h[k - j];
                if hk == ExprId::ZERO {
                    continue;
                }
                let factor = match p_num {
                    Some(pc) => {
                        let f = pc
                            .mul(self.c_int(j as i128), self.big())
                            .sub(self.c_int((k - j) as i128), self.big());
                        if self.c_is_zero(f) {
                            continue;
                        }
                        self.e_coeff(f)
                    }
                    None => self.e_add(
                        self.e_mul(p, self.e_rat(j as i128, 1)),
                        self.e_rat(-((k - j) as i128), 1),
                    ),
                };
                acc.push(self.e_mul(self.e_mul(uj, hk), factor));
            }
            let sum = self.e_sum(&acc);
            h[k] = self.e_div(sum, self.e_rat(k as i128, 1));
        }
        let lead = util::build_pow(self.arena, self.region, c0, p);
        let mut out: Terms = Vec::with_capacity(h.len());
        for (k, &c) in h.iter().enumerate() {
            if c == ExprId::ZERO {
                continue;
            }
            let shifted = self.c_add_i(new_v, k as i128);
            if self.c_lt(shifted, self.order) {
                out.push((shifted, self.e_mul(c, lead)));
            }
        }
        let _ = vi;
        Ok(self.norm(out))
    }

    /// Binomial product fallback (fractional exponents only).
    fn pow_series_binomial(&self, a: &Terms, p: ExprId) -> Result<Terms, CalculusError> {
        let p_num = self.p_num(p);
        let Some(v) = self.valuation(a) else {
            return match p_num {
                Some(c) => {
                    if self.c_is_zero(c) {
                        Ok(self.one_series())
                    } else if c.is_positive(self.big()) {
                        Ok(self.zero_series())
                    } else {
                        Err(CalculusError::Unsupported("zero to a negative power"))
                    }
                }
                None => Err(CalculusError::Unsupported("symbolic power of zero")),
            };
        };
        let c0 = a[0].1;
        let new_v = match p_num {
            Some(c) => self.c_mul(v, c),
            None => {
                if !self.c_is_zero(v) {
                    return Err(CalculusError::Unsupported(
                        "symbolic exponent on a vanishing leading term",
                    ));
                }
                Coeff8::ZERO
            }
        };
        let inv_c0 = self.e_div(self.e_one(), c0);
        let mut unit: Terms = Vec::with_capacity(a.len());
        for &(e, c) in a {
            unit.push((self.c_add(e, self.c_neg(v)), self.e_mul(c, inv_c0)));
        }
        let mut rest = unit;
        rest.remove(0); // the constant 1
        let mut acc = self.zero_series();
        let mut power = self.one_series();
        for n in 0..MAX_BINOMIAL_INDEX {
            if n > 0 {
                power = self.mul(&power, &rest);
                if power.is_empty() {
                    break;
                }
            }
            let Some(binom) = self.binomial(p_num, p, n) else {
                break;
            };
            acc = self.add(&acc, &self.scale(&power, binom));
            if let Some(vmin) = self.valuation(&power) {
                if !self.c_lt(vmin, self.order) {
                    break;
                }
            }
        }
        let lead = util::build_pow(self.arena, self.region, c0, p);
        let mut out: Terms = Vec::with_capacity(acc.len());
        for (e, c) in acc {
            let shifted = self.c_add(e, new_v);
            if self.c_lt(shifted, self.order) && !self.c_zero(c) {
                out.push((shifted, self.e_mul(c, lead)));
            }
        }
        Ok(self.norm(out))
    }

    /// Numeric value of an exponent expression, when it is a rational leaf.
    fn p_num(&self, p: ExprId) -> Option<Coeff8> {
        if self.arena.op(p) == Op::Zero {
            return Some(Coeff8::ZERO);
        }
        self.arena.coeff_of(p)
    }

    /// Binomial coefficient `C(p, n)`.
    fn binomial(&self, p_num: Option<Coeff8>, p: ExprId, n: u32) -> Option<ExprId> {
        if let Some(pc) = p_num {
            let mut acc = Coeff8::ONE;
            for i in 0..n {
                let factor = pc.sub(self.c_int(i as i128), self.big());
                acc = self.c_mul(acc, factor);
            }
            let mut fact = Coeff8::ONE;
            for i in 1..=n {
                fact = self.c_mul(fact, self.c_int(i as i128));
            }
            let binom = self.c_div(acc, fact)?;
            return Some(self.e_coeff(binom));
        }
        let mut num = ExprId::ONE;
        for i in 0..n {
            let f = self.e_add(p, self.e_rat(-(i as i128), 1));
            num = self.e_mul(num, f);
        }
        for i in 1..=n {
            num = self.e_div(num, self.e_rat(i as i128, 1));
        }
        Some(num)
    }

    /// Term-wise derivative of a series in the expansion variable.
    fn derivative_terms(&self, a: &Terms) -> Terms {
        let mut out = Vec::with_capacity(a.len());
        for &(e, c) in a {
            if self.c_is_zero(e) {
                continue;
            }
            let e1 = self.c_add_i(e, -1);
            let scale = self.e_coeff(e);
            let coef = self.e_mul(c, scale);
            out.push((e1, coef));
        }
        self.norm(out)
    }

    fn integrate_terms(&self, a: &Terms) -> Result<Terms, CalculusError> {
        let mut out = Vec::with_capacity(a.len());
        for &(e, c) in a {
            let e1 = self.c_add_i(e, 1);
            if self.c_is_zero(e1) {
                return Err(CalculusError::Unsupported("logarithmic term in integral"));
            }
            if !self.c_lt(e1, self.order) {
                continue;
            }
            let inv = self.e_div(self.e_one(), self.e_coeff(e1));
            out.push((e1, self.e_mul(c, inv)));
        }
        Ok(self.norm(out))
    }

    /// `exp(u)` for a series `u` with strictly positive valuation.
    ///
    /// `h_0 = 1`, `h_k = (1/k) sum_{j=1}^k j u_j h_{k-j}` in `O(n^2)`.
    fn exp_of_rest(&self, u: &Terms) -> Terms {
        let Some(order_n) = self.order_n() else {
            return self.exp_of_rest_slow(u);
        };
        if order_n <= 0 || !self.has_integer_exponents(u) {
            return self.exp_of_rest_slow(u);
        }
        let n = order_n as usize;
        let mut h: Vec<ExprId> = vec![ExprId::ZERO; n];
        h[0] = ExprId::ONE;
        for k in 1..n {
            let mut acc: Vec<ExprId> = Vec::new();
            for j in 1..=k {
                let uj = self.coef_at(u, j as i64);
                if uj == ExprId::ZERO {
                    continue;
                }
                let hk = h[k - j];
                if hk == ExprId::ZERO {
                    continue;
                }
                let prod = self.e_mul(uj, hk);
                acc.push(self.e_mul(prod, self.e_rat(j as i128, 1)));
            }
            let sum = self.e_sum(&acc);
            h[k] = self.e_div(sum, self.e_rat(k as i128, 1));
        }
        self.terms_from_vec(&h)
    }

    fn exp_of_rest_slow(&self, u: &Terms) -> Terms {
        let mut acc = self.one_series();
        let mut power = self.one_series();
        let mut fact = Coeff8::ONE;
        for n in 1..=MAX_BINOMIAL_INDEX {
            power = self.mul(&power, u);
            if power.is_empty() {
                break;
            }
            fact = self.c_mul(fact, self.c_int(n as i128));
            let Some(inv) = self.c_div(Coeff8::ONE, fact) else {
                break;
            };
            acc = self.add(&acc, &self.scale(&power, self.e_coeff(inv)));
            if let Some(vmin) = self.valuation(&power) {
                if !self.c_lt(vmin, self.order) {
                    break;
                }
            }
        }
        acc
    }

    /// `log(1 + u)` for a series `u` with strictly positive valuation:
    /// `h_k = u_k - (1/k) sum_{j=1}^{k-1} (k-j) u_j h_{k-j}`.
    fn log1p_series(&self, u: &Terms) -> Terms {
        let Some(order_n) = self.order_n() else {
            return self.log1p_series_slow(u);
        };
        if order_n <= 0 || !self.has_integer_exponents(u) {
            return self.log1p_series_slow(u);
        }
        let n = order_n as usize;
        let mut h: Vec<ExprId> = vec![ExprId::ZERO; n];
        for k in 1..n {
            let mut acc: Vec<ExprId> = Vec::new();
            for j in 1..k {
                let uj = self.coef_at(u, j as i64);
                if uj == ExprId::ZERO {
                    continue;
                }
                let hk = h[k - j];
                if hk == ExprId::ZERO {
                    continue;
                }
                let prod = self.e_mul(uj, hk);
                acc.push(self.e_mul(prod, self.e_rat((k - j) as i128, 1)));
            }
            let scaled = self.e_div(self.e_sum(&acc), self.e_rat(k as i128, 1));
            let uk = self.coef_at(u, k as i64);
            h[k] = self.e_add(uk, self.e_neg(scaled));
        }
        self.terms_from_vec(&h)
    }

    fn log1p_series_slow(&self, u: &Terms) -> Terms {
        let mut acc = self.zero_series();
        let mut power = self.one_series();
        for n in 1..=MAX_BINOMIAL_INDEX {
            power = self.mul(&power, u);
            if power.is_empty() {
                break;
            }
            let mut coeff = self.e_div(self.e_one(), self.e_rat(n as i128, 1));
            if n % 2 == 0 {
                coeff = self.e_neg(coeff);
            }
            acc = self.add(&acc, &self.scale(&power, coeff));
            if let Some(vmin) = self.valuation(&power) {
                if !self.c_lt(vmin, self.order) {
                    break;
                }
            }
        }
        acc
    }

    /// Coupled `sin`/`cos` recurrences, `O(n^2)`:
    /// `s_k = (1/k) sum j u_j c_{k-j}`, `c_k = -(1/k) sum j u_j s_{k-j}`.
    fn sin_cos_series(&self, u: &Terms) -> (Terms, Terms) {
        let Some(order_n) = self.order_n() else {
            return self.sin_cos_series_slow(u);
        };
        if order_n <= 0 || !self.has_integer_exponents(u) {
            return self.sin_cos_series_slow(u);
        }
        let n = order_n as usize;
        let mut s: Vec<ExprId> = vec![ExprId::ZERO; n];
        let mut c: Vec<ExprId> = vec![ExprId::ZERO; n];
        c[0] = ExprId::ONE;
        for k in 1..n {
            let mut sa: Vec<ExprId> = Vec::new();
            let mut ca: Vec<ExprId> = Vec::new();
            for j in 1..=k {
                let uj = self.coef_at(u, j as i64);
                if uj == ExprId::ZERO {
                    continue;
                }
                let ck = c[k - j];
                if ck != ExprId::ZERO {
                    sa.push(self.e_mul(self.e_mul(uj, ck), self.e_rat(j as i128, 1)));
                }
                let sk = s[k - j];
                if sk != ExprId::ZERO {
                    ca.push(self.e_mul(self.e_mul(uj, sk), self.e_rat(j as i128, 1)));
                }
            }
            s[k] = self.e_div(self.e_sum(&sa), self.e_rat(k as i128, 1));
            c[k] = self.e_div(self.e_neg(self.e_sum(&ca)), self.e_rat(k as i128, 1));
        }
        (self.terms_from_vec(&s), self.terms_from_vec(&c))
    }

    fn sin_cos_series_slow(&self, u: &Terms) -> (Terms, Terms) {
        let mut sin_acc = self.zero_series();
        let mut cos_acc = self.one_series();
        let mut power = self.one_series();
        let mut fact = Coeff8::ONE;
        for n in 1..=MAX_BINOMIAL_INDEX {
            power = self.mul(&power, u);
            if power.is_empty() {
                break;
            }
            fact = self.c_mul(fact, self.c_int(n as i128));
            let Some(inv) = self.c_div(Coeff8::ONE, fact) else {
                break;
            };
            let mut c = inv;
            if (n / 2) % 2 == 1 {
                c = self.c_neg(c);
            }
            if n % 2 == 1 {
                sin_acc = self.add(&sin_acc, &self.scale(&power, self.e_coeff(c)));
            } else {
                cos_acc = self.add(&cos_acc, &self.scale(&power, self.e_coeff(c)));
            }
            if let Some(vmin) = self.valuation(&power) {
                if !self.c_lt(vmin, self.order) {
                    break;
                }
            }
        }
        (sin_acc, cos_acc)
    }

    fn e_fold_fun(&self, f: FunKind, c0: Option<ExprId>) -> ExprId {
        match (f, c0) {
            (FunKind::Sin, Some(c)) => self.e_fold(self.arena.fun(self.region, FunKind::Sin, &[c])),
            (FunKind::Cos, Some(c)) => self.e_fold(self.arena.fun(self.region, FunKind::Cos, &[c])),
            (FunKind::Sin, None) => ExprId::ZERO,
            (FunKind::Cos, None) => ExprId::ONE,
            _ => ExprId::ZERO,
        }
    }

    /// `sin(g)` and `cos(g)` for a general series `g`.
    fn sin_cos_of(&self, arg: &Terms) -> (Terms, Terms) {
        let c0 = self.const_term(arg);
        let rest = self.without_const(arg);
        let (s, c) = self.sin_cos_series(&rest);
        let sc = self.e_fold_fun(FunKind::Sin, c0);
        let cc = self.e_fold_fun(FunKind::Cos, c0);
        let sin_g = self.add(&self.scale(&c, sc), &self.scale(&s, cc));
        let cos_g = self.add(&self.scale(&c, cc), &self.scale(&s, self.e_neg(sc)));
        (sin_g, cos_g)
    }

    fn apply_fun(&self, f: FunKind, arg: &Terms) -> Result<Terms, CalculusError> {
        if arg.iter().any(|&(_, c)| self.contains_log(c)) {
            return Err(CalculusError::Unsupported("function of a logarithm"));
        }
        let c0 = self.const_term(arg);
        let rest = self.without_const(arg);
        let negative_val = self
            .valuation(arg)
            .map(|v| v.is_negative(self.big()))
            .unwrap_or(false);
        match f {
            FunKind::Exp => {
                if negative_val {
                    return Err(CalculusError::Unsupported("essential singularity"));
                }
                let lead = match c0 {
                    Some(c) => self.e_fold(self.arena.fun(self.region, f, &[c])),
                    None => self.e_one(),
                };
                Ok(self.scale(&self.exp_of_rest(&rest), lead))
            }
            FunKind::Log => {
                let Some(&(v, c0)) = arg.first() else {
                    return Err(CalculusError::Unsupported("logarithm of zero"));
                };
                if self.c_is_zero(v) {
                    if self.c_one(c0) {
                        return Ok(self.log1p_series(&rest));
                    }
                    if !self.arena.ask(c0, zym_core::Predicate::Positive).is_true() {
                        return Err(CalculusError::Unsupported("log of a non-positive value"));
                    }
                    let lc = self.arena.fun(self.region, FunKind::Log, &[c0]);
                    let inv = self.e_div(self.e_one(), c0);
                    let mut out = self.log1p_series(&self.scale(&rest, inv));
                    out.push((Coeff8::ZERO, lc));
                    return Ok(self.norm(out));
                }
                if !self.arena.ask(c0, zym_core::Predicate::Positive).is_true() {
                    return Err(CalculusError::Unsupported("log of a non-positive value"));
                }
                let lc = self.arena.fun(self.region, FunKind::Log, &[c0]);
                let log_t = self.arena.intern_sym(self.region, self.log);
                let vl = self.e_mul(self.e_coeff(v), log_t);
                let inv = self.e_div(self.e_one(), c0);
                let mut r: Terms = Vec::with_capacity(arg.len());
                for &(e, c) in arg {
                    r.push((self.c_add(e, self.c_neg(v)), self.e_mul(c, inv)));
                }
                r.remove(0);
                let mut out = self.log1p_series(&r);
                out.push((Coeff8::ZERO, lc));
                out.push((Coeff8::ZERO, vl));
                Ok(self.norm(out))
            }
            FunKind::Sqrt => {
                if let Some(c) = c0 {
                    if !self.c_zero(c)
                        && !self.arena.ask(c, zym_core::Predicate::Positive).is_true()
                    {
                        return Err(CalculusError::Unsupported("sqrt of a non-positive value"));
                    }
                }
                self.pow_series(arg, self.e_rat(1, 2))
            }
            FunKind::Sin | FunKind::Cos => {
                if negative_val {
                    return Err(CalculusError::Unsupported("oscillation at a pole"));
                }
                let (s, c) = self.sin_cos_of(arg);
                if f == FunKind::Sin {
                    Ok(s)
                } else {
                    Ok(c)
                }
            }
            FunKind::Tan | FunKind::Cot | FunKind::Sec | FunKind::Csc => {
                if negative_val {
                    return Err(CalculusError::Unsupported("oscillation at a pole"));
                }
                let (s, c) = self.sin_cos_of(arg);
                let minus_one = self.e_rat(-1, 1);
                match f {
                    FunKind::Tan => {
                        let inv = self.pow_series(&c, minus_one)?;
                        Ok(self.mul(&s, &inv))
                    }
                    FunKind::Cot => {
                        let inv = self.pow_series(&s, minus_one)?;
                        Ok(self.mul(&c, &inv))
                    }
                    FunKind::Sec => self.pow_series(&c, minus_one),
                    _ => self.pow_series(&s, minus_one),
                }
            }
            FunKind::Sinh | FunKind::Cosh | FunKind::Tanh => {
                if negative_val {
                    return Err(CalculusError::Unsupported("essential singularity"));
                }
                let plus = self.apply_fun(FunKind::Exp, arg)?;
                let minus = self.apply_fun(FunKind::Exp, &self.neg(arg))?;
                let sinh = self.scale(&self.sub(&plus, &minus), self.e_rat(1, 2));
                let cosh = self.scale(&self.add(&plus, &minus), self.e_rat(1, 2));
                match f {
                    FunKind::Sinh => Ok(sinh),
                    FunKind::Cosh => Ok(cosh),
                    _ => {
                        let inv = self.pow_series(&cosh, self.e_rat(-1, 1))?;
                        Ok(self.mul(&sinh, &inv))
                    }
                }
            }
            FunKind::Asin | FunKind::Atan => {
                // `atan(g)` at a pole (`v < 0`, i.e. `t -> 0` and `g -> ±oo`):
                // use the reflection `atan(g) = s*pi/2 - atan(1/g)`, where
                // `s = sign(lc(g))`. The reflected argument has positive
                // valuation, so the existing Taylor recursion applies without
                // building any extra DAG nodes.
                if f == FunKind::Atan && negative_val {
                    let Some(&(_, lc)) = arg.first() else {
                        return Err(CalculusError::Unsupported("atan of a vanishing series"));
                    };
                    let sign = if self.arena.ask(lc, zym_core::Predicate::Positive).is_true() {
                        1
                    } else if self.arena.ask(lc, zym_core::Predicate::Negative).is_true() {
                        -1
                    } else {
                        return Err(CalculusError::Unsupported("unknown atan pole sign"));
                    };
                    let inv = self.pow_series(arg, self.e_rat(-1, 1))?;
                    let reflected = self.apply_fun(FunKind::Atan, &inv)?;
                    let mut out = self.neg(&reflected);
                    let pi = self
                        .arena
                        .const_in_region(self.region, zym_core::ConstId::Pi);
                    let half_pi = self.e_mul(pi, self.e_rat(sign, 2));
                    out.push((Coeff8::ZERO, half_pi));
                    return Ok(self.norm(out));
                }
                let c0e = c0.unwrap_or(ExprId::ZERO);
                let s2 = self.mul(arg, arg);
                let mut h = self.one_series();
                let p;
                if f == FunKind::Atan {
                    h = self.add(&h, &s2);
                    p = self.e_rat(-1, 1);
                } else {
                    h = self.sub(&h, &s2);
                    p = self.e_rat(-1, 2);
                }
                let inv = self.pow_series(&h, p)?;
                // Chain rule: d/dt atan(g) = g'/(1+g^2) (and the asin
                // analogue). Integrating `inv` alone silently forced g' = 1,
                // which is only true for the unit-slope monomial `g = t`.
                let deriv = self.derivative_terms(arg);
                let integrand = self.mul(&deriv, &inv);
                let integ = self.integrate_terms(&integrand)?;
                let lead = self.e_fold(self.arena.fun(self.region, f, &[c0e]));
                let mut out = integ;
                if !self.c_zero(lead) {
                    out.push((Coeff8::ZERO, lead));
                }
                Ok(self.norm(out))
            }
            FunKind::Abs => {
                let Some(c) = c0 else {
                    return Err(CalculusError::Unsupported("abs of a vanishing series"));
                };
                if self.c_zero(c) {
                    return Err(CalculusError::Unsupported("abs of a vanishing series"));
                }
                if self.arena.ask(c, zym_core::Predicate::Positive).is_true() {
                    Ok(arg.clone())
                } else if self.arena.ask(c, zym_core::Predicate::Negative).is_true() {
                    Ok(self.neg(arg))
                } else {
                    Err(CalculusError::Unsupported("unknown abs sign"))
                }
            }
        }
    }

    fn contains_log(&self, e: ExprId) -> bool {
        zym_rules::depends_on(self.arena, e, self.log)
    }

    // -- expansion ----------------------------------------------------

    fn expand(&mut self, expr: ExprId) -> Result<Terms, CalculusError> {
        if let Some(terms) = self.memo.get(&expr) {
            return Ok(terms.clone());
        }
        if self.depth >= MAX_DEPTH {
            return Err(CalculusError::DepthExceeded);
        }
        self.depth += 1;
        let out = self.expand_inner(expr);
        self.depth -= 1;
        if let Ok(terms) = &out {
            self.memo.insert(expr, terms.clone());
        }
        out
    }

    fn expand_inner(&mut self, expr: ExprId) -> Result<Terms, CalculusError> {
        if util::free_of(self.arena, expr, self.var) {
            if util::is_numeric_zero(self.arena, expr) {
                return Ok(self.zero_series());
            }
            return Ok(vec![(Coeff8::ZERO, expr)]);
        }
        match self.arena.op(expr) {
            Op::Zero => Ok(self.zero_series()),
            Op::Int | Op::Rat => Ok(vec![(Coeff8::ZERO, expr)]),
            Op::Sym => {
                if self.arena.node(expr).payload == self.var.0 {
                    Ok(vec![(Coeff8::ONE, self.e_one())])
                } else {
                    Ok(vec![(Coeff8::ZERO, expr)])
                }
            }
            Op::Add => {
                let children = self.arena.children_of(expr).to_vec();
                let mut all = Vec::new();
                for c in children {
                    all.extend(self.expand(c)?);
                }
                // One canonical merge for the whole sum instead of rebuilding
                // the accumulator once per term.
                Ok(self.norm(all))
            }
            Op::Mul => {
                let children = self.arena.children_of(expr).to_vec();
                let mut acc = self.one_series();
                for c in children {
                    let t = self.expand(c)?;
                    acc = self.mul(&acc, &t);
                }
                Ok(acc)
            }
            Op::Pow => {
                let children = self.arena.children_of(expr).to_vec();
                if children.len() != 2 {
                    return Err(CalculusError::Unsupported("malformed power"));
                }
                let base = self.expand(children[0])?;
                if util::free_of(self.arena, children[1], self.var) {
                    self.pow_series(&base, children[1])
                } else {
                    let log = self.arena.fun(self.region, FunKind::Log, &[children[0]]);
                    let prod = self.arena.mul(self.region, &[children[1], log]);
                    let rewritten = self.arena.fun(self.region, FunKind::Exp, &[prod]);
                    self.expand(rewritten)
                }
            }
            Op::Fun => {
                let Some(kind) = self.arena.fun_kind(expr) else {
                    return Err(CalculusError::Unsupported("user function"));
                };
                let args = self.arena.children_of(expr).to_vec();
                if args.len() != 1 {
                    return Err(CalculusError::Unsupported("multi-argument function"));
                }
                let arg = self.expand(args[0])?;
                self.apply_fun(kind, &arg)
            }
            Op::Ext => {
                if let Some(cid) = self.arena.const_id(expr) {
                    if matches!(cid, ConstId::Infinity | ConstId::NegInfinity | ConstId::NaN) {
                        return Err(CalculusError::Unsupported("infinite coefficient"));
                    }
                    return Ok(vec![(Coeff8::ZERO, expr)]);
                }
                if self.arena.ext_of(expr).map(|e| e.kind) == Some(ExtKind::Order) {
                    return Err(CalculusError::Unsupported("nested order term"));
                }
                Err(CalculusError::Unsupported("extension atom"))
            }
        }
    }

    /// Composes `f(g)`; `g` must have strictly positive valuation.
    fn compose(&self, f: &Terms, g: &Terms) -> Result<Terms, CalculusError> {
        let Some(vg) = self.valuation(g) else {
            return Err(CalculusError::Unsupported("composition with zero series"));
        };
        if !vg.is_positive(self.big()) {
            return Err(CalculusError::Unsupported("composition needs val(g) > 0"));
        }
        let mut acc = self.zero_series();
        for &(e, c) in f {
            if !self.c_lt(e, self.order) {
                continue;
            }
            let ge = self.pow_series(g, self.e_coeff(e))?;
            acc = self.add(&acc, &self.scale(&ge, c));
        }
        Ok(acc)
    }

    /// Series reversion (Lagrange inversion) for integer exponents and
    /// valuation one.
    fn revert(&self, f: &Terms) -> Result<Terms, CalculusError> {
        let Some(v) = self.valuation(f) else {
            return Err(CalculusError::Unsupported("reversion of zero"));
        };
        if !self.c_is_one(v) {
            return Err(CalculusError::Unsupported("reversion needs valuation one"));
        }
        if self.c_zero(f[0].1) {
            return Err(CalculusError::Unsupported(
                "reversion needs a non-zero slope",
            ));
        }
        for &(e, _) in f {
            if !e.is_integer(self.big()) || e.is_negative(self.big()) {
                return Err(CalculusError::Unsupported("Puiseux reversion"));
            }
        }
        let Some(max_n) = self.order.to_i64(self.big()) else {
            return Err(CalculusError::DepthExceeded);
        };
        if max_n <= 0 {
            return Err(CalculusError::DepthExceeded);
        }
        let inv = self.pow_series(f, self.e_rat(-1, 1))?;
        let t_series: Terms = vec![(Coeff8::ONE, self.e_one())];
        let ratio = self.mul(&t_series, &inv);
        let mut out: Terms = Vec::new();
        let mut power = self.one_series();
        for n in 1..=max_n {
            power = self.mul(&power, &ratio);
            let target = self.c_int((n - 1) as i128);
            let coeff = power
                .iter()
                .find(|&&(e, _)| e.content_eq(target, self.big()))
                .map(|&(_, c)| c);
            let Some(c) = coeff else { continue };
            let scaled = self.e_div(c, self.e_rat(n as i128, 1));
            out.push((self.c_int(n as i128), scaled));
        }
        Ok(self.norm(out))
    }
}

// ----------------------------------------------------------------------
// Public entry points
// ----------------------------------------------------------------------

/// Attempts the arena-free exact-rational kernel on an expression that is
/// already written in the expansion variable `t`.
fn ratq_fast(
    local: &Arena,
    expr: ExprId,
    var: SymbolId,
    order: u32,
) -> Option<Vec<(Coeff8, ExprId)>> {
    let _t = zym_core::stage::timer("calc_series_rat");
    // One O(nodes) scan rejects unsupported expressions, picks the rational
    // or symbolic-polynomial coefficient ring and computes the exact guard
    // band for divisions and negative powers. Only terms below `order` are
    // returned.
    ratq::fast_expand(local, expr, var, order)
}

/// Truncated series of `expr` in `var` around `point`.
///
/// `point` is a finite expression free of `var`, or the `+oo` / `-oo`
/// constant. An infinite point expands in `t = 1/x` (`+oo`) or `t = -1/x`
/// (`-oo`), and the returned exponents refer to those `t` powers.

/// Exact rational/Laurent fast path at zero or infinity.
///
/// The structural engine handles only integer exponents; anything else (a
/// function of the variable, a fractional power, a negative power of a
/// non-monomial) returns `None` and the general series engine takes over.
fn laurent_fast(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
) -> Option<Series> {
    if !util::free_of(arena, point, var) {
        return None;
    }
    let at_zero = arena.op(point) == Op::Zero;
    if !at_zero && util::infinity_sign(arena, point).is_none() {
        return None;
    }
    let _scope = zym_core::ScratchScope::enter(arena);
    let terms = crate::laurent::rational_series(arena, expr, var, point, order)?;
    let order_c = Coeff8::from_i128(i128::from(order), &arena.base_big);
    let kind = kind_of_terms(&terms, &arena.base_big);
    Some(Series {
        var,
        point,
        order: order_c,
        terms,
        kind,
    })
}

pub fn series_struct(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
) -> Result<Series, CalculusError> {
    let _stage = zym_core::stage::timer("calc_series");
    if let Some(fast) = laurent_fast(arena, expr, var, point, order) {
        return Ok(fast);
    }
    // Origin fast path: no private arena, no input/output copying — the
    // arena-free kernel emits the canonical coefficients straight into the
    // caller's base region.
    if arena.op(point) == Op::Zero && util::free_of(arena, point, var) {
        if let Some(terms) = ratq_fast(arena, expr, var, order) {
            let order_c = Coeff8::from_i128(order as i128, &arena.base_big);
            let kind = kind_of_terms(&terms, &arena.base_big);
            return Ok(Series {
                var,
                point,
                order: order_c,
                terms,
                kind,
            });
        }
    }
    let local = zym_core::private_arena();
    let _copy = zym_core::stage::timer("calc_series_copy");
    let local_expr = local
        .copy_expr_from(arena, expr, RegionKind::Base)
        .ok_or(CalculusError::CopyFailed)?;
    let local_point = local
        .copy_expr_from(arena, point, RegionKind::Base)
        .ok_or(CalculusError::CopyFailed)?;
    let local_var = local.symbols.intern(arena.symbols.name(var));
    drop(_copy);
    let _local = zym_core::stage::timer("calc_series_local");
    let (terms, order_c, log_sym) =
        series_local(&local, local_expr, local_var, local_point, order, 1)?;
    drop(_local);
    let local_big = &local.base_big;
    let _emit = zym_core::stage::timer("calc_series_emit");
    let mut out_terms = Vec::with_capacity(terms.len());
    for (e, c) in terms {
        let (n, d) = util::coeff_rat(local_big, e).ok_or(CalculusError::Unsupported("exponent"))?;
        // Express `log(t)` coefficients in the caller's terms before copying.
        let c = substitute_log(&local, c, log_sym, local_var, local_point, 1);
        let cexpr = arena
            .copy_expr_from(&local, c, RegionKind::Base)
            .ok_or(CalculusError::CopyFailed)?;
        let coeff = util::coeff_from_rat(&arena.base_big, n, d)
            .ok_or(CalculusError::Unsupported("exponent"))?;
        out_terms.push((coeff, cexpr));
    }
    let (n, d) = util::coeff_rat(local_big, order_c).ok_or(CalculusError::Unsupported("order"))?;
    let order_out =
        util::coeff_from_rat(&arena.base_big, n, d).ok_or(CalculusError::Unsupported("order"))?;
    let kind = kind_of_terms(&out_terms, &arena.base_big);
    Ok(Series {
        var,
        point,
        order: order_out,
        terms: out_terms,
        kind,
    })
}

/// Internal result: `(terms, effective order, log(t) symbol)`.
type RawSeries = (Terms, Coeff8, SymbolId);

/// Expands in the private arena and returns the raw term list together with
/// the symbol that stands for `log(t)` inside its coefficients.
pub(crate) fn series_raw(
    local: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
    direction: i8,
) -> Result<RawSeries, CalculusError> {
    series_local(local, expr, var, point, order, direction)
}

/// Splits `c = q * L^m` for the internal logarithm symbol `L`.
///
/// Returns `None` when `c` depends on `L` in any other way (a sum, a
/// non-integer power, ...), which the leading-term rule treats as unknown.
pub(crate) fn log_decompose(arena: &Arena, c: ExprId, log: SymbolId) -> Option<(i64, ExprId)> {
    if !zym_rules::depends_on(arena, c, log) {
        return Some((0, c));
    }
    let log_expr = arena.intern_sym(RegionKind::Base, log);
    match arena.op(c) {
        Op::Sym => {
            if c == log_expr {
                Some((1, ExprId::ONE))
            } else {
                None
            }
        }
        Op::Pow => {
            let ch = arena.children_of(c);
            if ch.len() == 2 && ch[0] == log_expr {
                let (n, d) = util::rational(arena, ch[1])?;
                if d == 1 {
                    Some((i64::try_from(n).ok()?, ExprId::ONE))
                } else {
                    None
                }
            } else {
                None
            }
        }
        Op::Mul => {
            let mut m: i64 = 0;
            let mut rest: Vec<ExprId> = Vec::new();
            for &f in arena.children_of(c) {
                if f == log_expr {
                    m += 1;
                    continue;
                }
                if arena.op(f) == Op::Pow {
                    let ch = arena.children_of(f);
                    if ch.len() == 2 && ch[0] == log_expr {
                        let (n, d) = util::rational(arena, ch[1])?;
                        if d == 1 {
                            m += i64::try_from(n).ok()?;
                            continue;
                        }
                        return None;
                    }
                }
                if zym_rules::depends_on(arena, f, log) {
                    return None;
                }
                rest.push(f);
            }
            Some((m, arena.mul(RegionKind::Base, &rest)))
        }
        _ => None,
    }
}

/// Expands in the private arena and returns the raw term list.
fn series_local(
    local: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
    direction: i8,
) -> Result<RawSeries, CalculusError> {
    series_local_impl(local, expr, var, point, order, direction, true)
}

/// Symbolic-only reference used by the differential tests: identical to the
/// production path with the arena-free kernel disabled.
use zym_core::sort::ZymSort;
#[cfg(test)]
pub(crate) fn series_symbolic_terms(
    local: &Arena,
    expr: ExprId,
    var: SymbolId,
    order: u32,
) -> Result<Terms, CalculusError> {
    series_local_impl(local, expr, var, ExprId::ZERO, order, 1, false).map(|(terms, _, _)| terms)
}

fn series_local_impl(
    local: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    order: u32,
    direction: i8,
    allow_fast: bool,
) -> Result<RawSeries, CalculusError> {
    let big = &local.base_big;
    let order_c = Coeff8::from_i128(order as i128, big);
    let internal_order = Coeff8::from_i128(order.saturating_add(ORDER_GUARD) as i128, big);
    if !util::free_of(local, point, var) {
        return Err(CalculusError::Unsupported(
            "expansion point contains the variable",
        ));
    }
    if let Some(sign) = util::infinity_sign(local, point) {
        // t = sign/x, so x = sign/t.
        let t_sym = util::fresh_symbol(local, "__zym_t", &[expr, point]);
        let t_expr = local.intern_sym(RegionKind::Base, t_sym);
        let t_inv = local.pow(RegionKind::Base, t_expr, local.int(RegionKind::Base, -1));
        let repl = if sign > 0 {
            t_inv
        } else {
            local.neg(RegionKind::Base, t_inv)
        };
        let substituted = util::subs_symbol(local, RegionKind::Base, expr, var, repl);
        let log_sym = util::fresh_symbol(local, "__zym_log", &[substituted]);
        if ratq::has_essential_singularity(local, substituted, t_sym) {
            return Err(CalculusError::Unsupported("essential singularity"));
        }
        if allow_fast {
            if let Some(terms) = ratq_fast(local, substituted, t_sym, order) {
                return Ok((terms, order_c, log_sym));
            }
        }
        let mut ctx = Ctx::new(local, RegionKind::Base, t_sym, internal_order, log_sym);
        let terms = {
            let _t = zym_core::stage::timer("calc_series_expand");
            ctx.expand(substituted)?
        };
        let terms = terms
            .into_iter()
            .filter(|&(e, _)| e.cmp_content(order_c, big) == std::cmp::Ordering::Less)
            .collect();
        return Ok((terms, order_c, log_sym));
    }
    if util::is_nan(local, point) {
        return Err(CalculusError::Unsupported("NaN expansion point"));
    }
    // Expanding at the origin from the right needs no rewrite: `t` is the
    // variable itself. The left approach still maps `x -> -t`.
    let at_origin = direction > 0 && local.op(point) == Op::Zero;
    let (t_sym, substituted) = if at_origin {
        (var, expr)
    } else {
        let t_sym = util::fresh_symbol(local, "__zym_t", &[expr, point]);
        let t_expr = local.intern_sym(RegionKind::Base, t_sym);
        let offset = if direction < 0 {
            local.sub(RegionKind::Base, point, t_expr)
        } else {
            local.add(RegionKind::Base, &[point, t_expr])
        };
        (
            t_sym,
            util::subs_symbol(local, RegionKind::Base, expr, var, offset),
        )
    };
    let log_sym = util::fresh_symbol(local, "__zym_log", &[substituted]);
    if allow_fast {
        if let Some(terms) = ratq_fast(local, substituted, t_sym, order) {
            return Ok((terms, order_c, log_sym));
        }
    }
    let mut ctx = Ctx::new(local, RegionKind::Base, t_sym, internal_order, log_sym);
    let terms = {
        let _t = zym_core::stage::timer("calc_series_expand");
        ctx.expand(substituted)?
    };
    let terms = terms
        .into_iter()
        .filter(|&(e, _)| e.cmp_content(order_c, big) == std::cmp::Ordering::Less)
        .collect();
    Ok((terms, order_c, log_sym))
}

/// Series expression: canonical sum of the terms plus an `Order((x-x0)^N)`
/// term.
///
/// Returns `expr` unchanged when no exact series could be computed.
pub fn series(arena: &Arena, expr: ExprId, var: SymbolId, point: ExprId, order: u32) -> ExprId {
    match series_struct(arena, expr, var, point, order) {
        Ok(s) => s.to_expr(arena),
        Err(_) => expr,
    }
}

/// Taylor/Laurent expansion through the `(var - point)^degree` term, with the
/// trailing `O(...)` stripped.
///
/// Unlike [`series`], `degree` is inclusive: `degree = 0` returns the clean
/// constant term (`series_terms(exp(x), x, 0, 0) == 1`). Returns `expr`
/// unchanged when no exact series could be computed.
pub fn series_terms(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    degree: u32,
) -> ExprId {
    let order = degree.saturating_add(1);
    match series_struct(arena, expr, var, point, order) {
        Ok(s) => remove_o(arena, s.to_expr(arena)),
        Err(_) => expr,
    }
}

impl Series {
    /// Canonical expression for the series, including an order term.
    pub fn to_expr(&self, arena: &Arena) -> ExprId {
        let kind = RegionKind::Base;
        let big = &arena.base_big;
        let var_expr = arena.intern_sym(kind, self.var);
        let infinity = util::infinity_sign(arena, self.point);
        let delta = match infinity {
            Some(_) => None,
            None => Some(arena.sub(kind, var_expr, self.point)),
        };
        let base = match infinity {
            Some(sign) if sign < 0 => arena.neg(kind, var_expr),
            Some(_) => var_expr,
            None => var_expr,
        };
        let power_of = |e: Coeff8| -> ExprId {
            match delta {
                Some(d) => arena.pow(kind, d, arena.intern_int(kind, e)),
                None => util::build_pow(arena, kind, base, arena.intern_int(kind, e.neg(big))),
            }
        };
        let mut terms: Vec<ExprId> = Vec::with_capacity(self.terms.len() + 1);
        for &(e, c) in &self.terms {
            if e.is_zero(big) {
                terms.push(c);
            } else {
                terms.push(arena.mul(kind, &[c, power_of(e)]));
            }
        }
        // An integer-power `O(t^N)` is only meaningful for a Taylor series.
        // At a pole or branch point (`1/(x-1)` at 1, `sqrt(x)` at 0) the
        // expansion is Laurent/Puiseux and SymPy deliberately omits the order
        // term; attaching `+ O(t^N)` there would state a false remainder.
        if self.kind == SeriesKind::Taylor {
            terms.push(order_term(arena, kind, power_of(self.order)));
        }
        arena.add(kind, &terms)
    }

    /// Lowest-order non-zero term.
    pub fn leading(&self) -> Option<(Coeff8, ExprId)> {
        self.terms.first().map(|&(e, c)| (e, c))
    }
}

fn is_order_node(arena: &Arena, id: ExprId) -> bool {
    arena
        .ext_of(id)
        .map(|e| e.kind == ExtKind::Order)
        .unwrap_or(false)
}

/// Strips `Order(...)` terms from an expression.
pub fn remove_o(arena: &Arena, expr: ExprId) -> ExprId {
    let kind = RegionKind::Base;
    if is_order_node(arena, expr) {
        return ExprId::ZERO;
    }
    let mut memo: FxHashMap<ExprId, ExprId> = FxHashMap::default();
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
            let mut children_out: Vec<ExprId> = Vec::with_capacity(children.len());
            let mut changed = false;
            for &c in children {
                let nc = memo.get(&c).copied().unwrap_or(c);
                // Never drop an argument: `sin(O(x))` must become `sin(0)`
                // (and then fold to 0), not the malformed zero-arity `sin()`.
                // A zero argument is an identity for Add/Mul, so this also
                // cleans up sums and products.
                let nc = if is_order_node(arena, nc) {
                    changed = true;
                    ExprId::ZERO
                } else {
                    if nc != c {
                        changed = true;
                    }
                    nc
                };
                children_out.push(nc);
            }
            if !changed {
                id
            } else {
                match node.op() {
                    Op::Add => arena.add(kind, &children_out),
                    Op::Mul => arena.mul(kind, &children_out),
                    _ => zym_rules::rebuild_node(arena, kind, id, &children_out),
                }
            }
        };
        memo.insert(id, out);
    }
    memo.get(&expr).copied().unwrap_or(expr)
}

/// Replaces the internal `log(t)` symbol by the concrete logarithm of the
/// expansion offset inside `local`'s arena.
fn substitute_log(
    local: &Arena,
    c: ExprId,
    log: SymbolId,
    var: SymbolId,
    point: ExprId,
    direction: i8,
) -> ExprId {
    if !zym_rules::depends_on(local, c, log) {
        return c;
    }
    let var_expr = local.intern_sym(RegionKind::Base, var);
    let t_expr = if let Some(sign) = util::infinity_sign(local, point) {
        let inv = local.pow(RegionKind::Base, var_expr, local.int(RegionKind::Base, -1));
        if sign > 0 {
            inv
        } else {
            local.neg(RegionKind::Base, inv)
        }
    } else if direction < 0 {
        local.sub(RegionKind::Base, point, var_expr)
    } else {
        local.sub(RegionKind::Base, var_expr, point)
    };
    let log_t = local.fun(RegionKind::Base, FunKind::Log, &[t_expr]);
    util::subs_symbol(local, RegionKind::Base, c, log, log_t)
}

/// Lowest-order non-zero term of `expr` in `var` around `point`, approaching
/// from `dir`.
///
/// The truncation order is bumped when all computed terms cancel, so
/// `sin(x) - x` reports `-1/6 * t^3` rather than nothing.
pub fn leading_term(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    point: ExprId,
    dir: Direction,
) -> Option<(ExprId, Coeff8)> {
    let direction = if dir == Direction::Left { -1i8 } else { 1i8 };
    let fast = {
        let _scope = zym_core::ScratchScope::enter(arena);
        crate::laurent::rational_leading(arena, expr, var, point, direction).map(
            |(exponent, coefficient)| {
                let coefficient = arena.promote_to_base(coefficient);
                let exponent = Coeff8::from_i128(exponent as i128, &arena.base_big);
                (coefficient, exponent)
            },
        )
    };
    if let Some(leading) = fast {
        return Some(leading);
    }
    let local = zym_core::private_arena();
    let local_expr = local.copy_expr_from(arena, expr, RegionKind::Base)?;
    let local_point = local.copy_expr_from(arena, point, RegionKind::Base)?;
    let local_var = local.symbols.intern(arena.symbols.name(var));
    let infinite = util::infinity_sign(&local, local_point).is_some();
    let direction = if infinite { 1 } else { direction };
    for order in [12u32, 20, 32, 48, 64] {
        let Ok((terms, _, log_sym)) =
            series_local(&local, local_expr, local_var, local_point, order, direction)
        else {
            continue;
        };
        if let Some(&(e, c)) = terms.first() {
            let cexpr = substitute_log(&local, c, log_sym, local_var, local_point, direction);
            let cexpr = arena.copy_expr_from(&local, cexpr, RegionKind::Base)?;
            let (n, d) = util::coeff_rat(&local.base_big, e)?;
            let coeff = util::coeff_from_rat(&arena.base_big, n, d)?;
            return Some((cexpr, coeff));
        }
    }
    None
}

// ----------------------------------------------------------------------
// Public ring operations
// ----------------------------------------------------------------------

impl Series {
    /// `self + rhs`.
    pub fn add(&self, arena: &Arena, rhs: &Series) -> Result<Series, CalculusError> {
        self.binary(arena, rhs, |ctx, a, b| Ok(ctx.add(a, b)))
    }

    /// `self - rhs`.
    pub fn sub(&self, arena: &Arena, rhs: &Series) -> Result<Series, CalculusError> {
        self.binary(arena, rhs, |ctx, a, b| Ok(ctx.sub(a, b)))
    }

    /// `-self`.
    pub fn neg(&self, arena: &Arena) -> Result<Series, CalculusError> {
        let _scope = zym_core::ScratchScope::enter(arena);
        let ctx = self.ctx(arena);
        let terms = ctx.neg(&ctx.import(&self.terms));
        Ok(self.emit(arena, terms))
    }

    /// `c * self` for a constant `c` free of the variable.
    pub fn scale(&self, arena: &Arena, c: ExprId) -> Result<Series, CalculusError> {
        if !util::free_of(arena, c, self.var) {
            return Err(CalculusError::Unsupported("non-constant scale factor"));
        }
        let _scope = zym_core::ScratchScope::enter(arena);
        let ctx = self.ctx(arena);
        let terms = ctx.scale(&ctx.import(&self.terms), c);
        Ok(self.emit(arena, terms))
    }

    /// Truncated Cauchy product.
    pub fn mul(&self, arena: &Arena, rhs: &Series) -> Result<Series, CalculusError> {
        self.binary(arena, rhs, |ctx, a, b| Ok(ctx.mul(a, b)))
    }

    /// Multiplicative inverse.
    pub fn inv(&self, arena: &Arena) -> Result<Series, CalculusError> {
        self.pow(arena, arena.int(RegionKind::Base, -1))
    }

    /// `self / rhs`.
    pub fn div(&self, arena: &Arena, rhs: &Series) -> Result<Series, CalculusError> {
        let inv = rhs.inv(arena)?;
        self.mul(arena, &inv)
    }

    /// `self^p` for a constant exponent expression `p`.
    pub fn pow(&self, arena: &Arena, p: ExprId) -> Result<Series, CalculusError> {
        if !util::free_of(arena, p, self.var) {
            return Err(CalculusError::Unsupported(
                "series power with a variable exponent",
            ));
        }
        let _scope = zym_core::ScratchScope::enter(arena);
        let ctx = self.ctx(arena);
        let terms = ctx.pow_series(&ctx.import(&self.terms), p)?;
        Ok(self.emit(arena, terms))
    }

    /// `f(g)` where `self` is `f` and `g` has positive valuation.
    pub fn compose(&self, arena: &Arena, g: &Series) -> Result<Series, CalculusError> {
        let _scope = zym_core::ScratchScope::enter(arena);
        let ctx = self.ctx(arena);
        let f = ctx.import(&self.terms);
        let g = ctx.import(&g.terms);
        let terms = ctx.compose(&f, &g)?;
        Ok(self.emit(arena, terms))
    }

    /// Reversion: returns `g` with `self(g(t)) = t`.
    pub fn revert(&self, arena: &Arena) -> Result<Series, CalculusError> {
        let _scope = zym_core::ScratchScope::enter(arena);
        let ctx = self.ctx(arena);
        let terms = ctx.revert(&ctx.import(&self.terms))?;
        Ok(self.emit(arena, terms))
    }

    fn ctx<'b>(&'b self, arena: &'b Arena) -> Ctx<'b> {
        // Avoid reintroducing a symbol that already occurs in a coefficient
        // (possible for a caller-built `Series`, whose fields are public).
        let coeffs: Vec<ExprId> = self.terms.iter().map(|&(_, c)| c).collect();
        let log = util::fresh_symbol(arena, "__zym_log", &coeffs);
        Ctx::new(arena, RegionKind::Scratch, self.var, self.order, log)
    }

    fn emit(&self, arena: &Arena, terms: Terms) -> Series {
        let mut out: Terms = Vec::with_capacity(terms.len());
        for (e, c) in terms {
            let base_c = arena.promote_to_base(c);
            out.push((arena.coeff_for(RegionKind::Base, e), base_c));
        }
        let kind = kind_of_terms(&out, &arena.base_big);
        Series {
            var: self.var,
            point: self.point,
            order: arena.coeff_for(RegionKind::Base, self.order),
            kind,
            terms: out,
        }
    }

    fn binary(
        &self,
        arena: &Arena,
        rhs: &Series,
        f: impl FnOnce(&Ctx<'_>, &Terms, &Terms) -> Result<Terms, CalculusError>,
    ) -> Result<Series, CalculusError> {
        if self.var != rhs.var {
            return Err(CalculusError::Unsupported("series of different variables"));
        }
        let order =
            if self.order.cmp_content(rhs.order, &arena.base_big) == std::cmp::Ordering::Less {
                self.order
            } else {
                rhs.order
            };
        let _scope = zym_core::ScratchScope::enter(arena);
        let coeffs: Vec<ExprId> = self
            .terms
            .iter()
            .chain(rhs.terms.iter())
            .map(|&(_, c)| c)
            .collect();
        let mut ctx = Ctx::new(arena, RegionKind::Scratch, self.var, order, {
            util::fresh_symbol(arena, "__zym_log", &coeffs)
        });
        ctx.depth = 0;
        let a = ctx.import(&self.terms);
        let b = ctx.import(&rhs.terms);
        let terms = f(&ctx, &a, &b)?;
        Ok(self.emit(arena, terms))
    }
}
