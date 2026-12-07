//! High-precision constants and real elementary functions.
//!
//! Every routine works at `prec + guard` bits internally and rounds once at
//! the end, so results are accurate to a small number of ULPs. Constants are
//! cached at a high-water precision behind an `RwLock`; requesting a precision
//! at or below the cached one is a single rounding.

use std::cmp::Ordering;
use std::sync::{OnceLock, RwLock};

use malachite_nz::integer::Integer;
use malachite_nz::natural::Natural;

use super::float::{BigFloat, BigFloatVal};

static LN2_CACHE: OnceLock<RwLock<Option<BigFloat>>> = OnceLock::new();
static PI_CACHE: OnceLock<RwLock<Option<BigFloat>>> = OnceLock::new();
static E_CACHE: OnceLock<RwLock<Option<BigFloat>>> = OnceLock::new();

fn cache_lock(
    slot: &'static OnceLock<RwLock<Option<BigFloat>>>,
) -> &'static RwLock<Option<BigFloat>> {
    slot.get_or_init(|| RwLock::new(None))
}

fn cached_constant(
    slot: &'static OnceLock<RwLock<Option<BigFloat>>>,
    prec: u32,
    compute: impl Fn(u32) -> BigFloat,
) -> BigFloat {
    let prec = prec.max(53);
    {
        let guard = cache_lock(slot).read().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = guard.as_ref() {
            if cached.prec >= prec {
                return cached.round(prec);
            }
        }
    }
    let mut guard = cache_lock(slot).write().unwrap_or_else(|e| e.into_inner());
    if let Some(cached) = guard.as_ref() {
        if cached.prec >= prec {
            return cached.round(prec);
        }
    }
    let old = guard.as_ref().map(|v| v.prec).unwrap_or(53);
    let work = prec.saturating_add(64).max(old.saturating_add(32));
    let value = compute(work);
    let out = value.round(prec);
    *guard = Some(value);
    out
}

fn fixed_to_float(value: &Integer, scale_bits: u32, prec: u32) -> BigFloat {
    let neg = *value < Integer::from(0u32);
    let man = value.unsigned_abs_ref().clone();
    BigFloat::from_natural(man, neg, -(scale_bits as i64), prec)
}

/// `atan(1/x)` scaled by `2^w`, for `x >= 2`.
fn atan_inv_fixed(x: u64, w: u32) -> Integer {
    let scale = Natural::from(1u32) << (w as u64);
    let x_nat = Natural::from(x);
    let x2 = &x_nat * &x_nat;
    let mut power = x_nat;
    let mut k: u64 = 0;
    let mut sum = Integer::from(0u32);
    loop {
        let denom = &power * Natural::from(2 * k + 1);
        let term = &scale / denom;
        if term == Natural::from(0u32) {
            break;
        }
        if k & 1 == 0 {
            sum += Integer::from(term);
        } else {
            sum -= Integer::from(term);
        }
        power *= &x2;
        k += 1;
        if k > 10_000_000 {
            break;
        }
    }
    sum
}

/// `atanh(1/x)` scaled by `2^w`.
fn atanh_inv_fixed(x: u64, w: u32) -> Integer {
    let scale = Natural::from(1u32) << (w as u64);
    let x_nat = Natural::from(x);
    let x2 = &x_nat * &x_nat;
    let mut power = x_nat;
    let mut k: u64 = 0;
    let mut sum = Integer::from(0u32);
    loop {
        let denom = &power * Natural::from(2 * k + 1);
        let term = &scale / denom;
        if term == Natural::from(0u32) {
            break;
        }
        sum += Integer::from(term);
        power *= &x2;
        k += 1;
        if k > 10_000_000 {
            break;
        }
    }
    sum
}

fn pi_fixed(w: u32) -> Integer {
    // Machin: pi = 16 atan(1/5) - 4 atan(1/239).
    let a = atan_inv_fixed(5, w);
    let b = atan_inv_fixed(239, w);
    a * Integer::from(16u32) - b * Integer::from(4u32)
}

fn ln2_fixed(w: u32) -> Integer {
    // 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749).
    let a = atanh_inv_fixed(26, w);
    let b = atanh_inv_fixed(4801, w);
    let c = atanh_inv_fixed(8749, w);
    a * Integer::from(18u32) - b * Integer::from(2u32) + c * Integer::from(8u32)
}

fn e_fixed(w: u32) -> Integer {
    let scale = Natural::from(1u32) << (w as u64);
    let mut term = scale.clone();
    let mut sum = scale;
    let mut k: u64 = 1;
    loop {
        term = &term / Natural::from(k);
        if term == Natural::from(0u32) {
            break;
        }
        sum += &term;
        k += 1;
        if k > 10_000_000 {
            break;
        }
    }
    Integer::from(sum)
}

/// `pi` rounded to `prec` bits.
pub fn pi(prec: u32) -> BigFloat {
    cached_constant(&PI_CACHE, prec, |work| {
        let w = work.saturating_add(32);
        fixed_to_float(&pi_fixed(w), w, work)
    })
}

/// `ln 2` rounded to `prec` bits.
pub fn ln2(prec: u32) -> BigFloat {
    cached_constant(&LN2_CACHE, prec, |work| {
        let w = work.saturating_add(32);
        fixed_to_float(&ln2_fixed(w), w, work)
    })
}

/// Euler's number `e` rounded to `prec` bits.
pub fn euler_e(prec: u32) -> BigFloat {
    cached_constant(&E_CACHE, prec, |work| {
        let w = work.saturating_add(32);
        fixed_to_float(&e_fixed(w), w, work)
    })
}

/// Whether `term` is negligible relative to `acc` at `work` bits.
#[inline]
fn negligible(term: &BigFloat, acc: &BigFloat, work: u32) -> bool {
    match (term.msb_exp(), acc.msb_exp()) {
        (None, _) => true,
        (Some(_), None) => false,
        (Some(t), Some(a)) => t < a - work as i64 - 8,
    }
}

/// `exp(x)` rounded to `prec` bits.
pub fn exp(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_infinite() {
        return if x.is_negative() {
            BigFloat::zero(prec)
        } else {
            BigFloat::infinity(prec)
        };
    }
    if x.is_zero() {
        return BigFloat::one(prec);
    }
    let work = prec.saturating_add(48);
    let ln2w = ln2(work.saturating_add(16));
    let k_bf = x.div(&ln2w, work).round_to_int(work);
    let Some(k) = k_bf.to_i64() else {
        return if x.is_negative() {
            BigFloat::zero(prec)
        } else {
            BigFloat::infinity(prec)
        };
    };
    let k_f = BigFloat::from_i64(k, work);
    let mut r = x.sub(&k_f.mul(&ln2w, work), work);
    // Halve until |r| <= 2^-10, then square back.
    let mut halvings = 0u32;
    while r
        .abs()
        .cmp(&BigFloat::from_i64(1, work).div(&BigFloat::from_i64(1024, work), work))
        == Ordering::Greater
        && halvings < 64
    {
        r = r.div(&BigFloat::from_i64(2, work), work);
        halvings += 1;
    }
    let mut acc = BigFloat::one(work);
    let mut term = BigFloat::one(work);
    let mut n: u64 = 1;
    while n < 1_000_000 {
        term = term
            .mul(&r, work)
            .div(&BigFloat::from_i64(n as i64, work), work);
        if negligible(&term, &acc, work) {
            break;
        }
        acc = acc.add(&term, work);
        n += 1;
    }
    for _ in 0..halvings {
        acc = acc.mul(&acc, work);
    }
    // Multiply by 2^k exactly, then round.
    match &acc.val {
        BigFloatVal::Finite { neg, man, exp } => {
            BigFloat::from_natural(man.clone(), *neg, exp.saturating_add(k), prec)
        }
        _ => acc.round(prec),
    }
}

/// Natural logarithm of a positive value, rounded to `prec` bits.
pub fn ln(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_zero() {
        return BigFloat::neg_infinity(prec);
    }
    if x.is_negative() {
        return BigFloat::nan(prec);
    }
    if x.is_infinite() {
        return BigFloat::infinity(prec);
    }
    let work = prec.saturating_add(48);
    let xw = x.round(work);
    let mut k = xw.msb_exp().unwrap_or(0);
    // m in [1, 2), shifted to [1/sqrt(2), sqrt(2)] when needed.
    let mut m = match &xw.val {
        BigFloatVal::Finite { neg, man, exp } => {
            BigFloat::from_natural(man.clone(), *neg, exp.saturating_sub(k), work)
        }
        _ => BigFloat::one(work),
    };
    let sqrt2 = BigFloat::from_i64(2, work).sqrt(work);
    if m.cmp(&sqrt2) == Ordering::Greater {
        m = m.div(&BigFloat::from_i64(2, work), work);
        k = k.saturating_add(1);
    }
    let one = BigFloat::one(work);
    let z = m.sub(&one, work).div(&m.add(&one, work), work);
    let z2 = z.mul(&z, work);
    let mut term = z.clone();
    let mut sum = z;
    let mut n: u64 = 1;
    while n < 1_000_000 {
        term = term.mul(&z2, work);
        let part = term.div(&BigFloat::from_i64(2 * n as i64 + 1, work), work);
        if negligible(&part, &sum, work) {
            break;
        }
        sum = sum.add(&part, work);
        n += 1;
    }
    let ln_m = sum.mul(&BigFloat::from_i64(2, work), work);
    let k_ln2 = BigFloat::from_i64(k, work).mul(&ln2(work), work);
    k_ln2.add(&ln_m, prec)
}

/// `(sin x, cos x)` rounded to `prec` bits.
pub fn sin_cos(x: &BigFloat, prec: u32) -> (BigFloat, BigFloat) {
    let prec = prec.max(53);
    if x.is_nan() || x.is_infinite() {
        return (BigFloat::nan(prec), BigFloat::nan(prec));
    }
    if x.is_zero() {
        return (BigFloat::zero(prec), BigFloat::one(prec));
    }
    let work = prec.saturating_add(48);
    let msb = x.msb_exp().unwrap_or(0);
    let q_bits = (msb + 1).max(0) as u32;
    let pi_prec = work.saturating_add(q_bits).saturating_add(32);
    let half_pi = pi(pi_prec).div(&BigFloat::from_i64(2, pi_prec), pi_prec);
    let q = x.div(&half_pi, pi_prec).round_to_int(pi_prec);
    let mut qm4 = mod_small(&q, 4).unwrap_or(0);
    let mut r = x.sub(&q.mul(&half_pi, pi_prec), pi_prec);
    // Keep |r| <= pi/4 in exact arithmetic; if reduction overshot, fold one
    // more quadrant (defensive for borderline rounding).
    let quarter = half_pi.div(&BigFloat::from_i64(2, pi_prec), pi_prec);
    if r.abs().cmp(&quarter) == Ordering::Greater {
        if r.is_negative() {
            r = r.add(&half_pi, pi_prec);
            qm4 = (qm4 + 1) % 4;
        } else {
            r = r.sub(&half_pi, pi_prec);
            qm4 = (qm4 + 3) % 4;
        }
    }
    let r2 = r.mul(&r, pi_prec);
    let mut term = r.clone();
    let mut sin_acc = r.clone();
    let mut sin_n: u64 = 1;
    while sin_n < 1_000_000 {
        term = term.mul(&r2, pi_prec).div(
            &BigFloat::from_i64((2 * sin_n * (2 * sin_n + 1)) as i64, pi_prec),
            pi_prec,
        );
        term = term.neg();
        if negligible(&term, &sin_acc, pi_prec) {
            break;
        }
        sin_acc = sin_acc.add(&term, pi_prec);
        sin_n += 1;
    }
    let mut term = BigFloat::one(pi_prec);
    let mut cos_acc = BigFloat::one(pi_prec);
    let mut cos_n: u64 = 1;
    while cos_n < 1_000_000 {
        term = term.mul(&r2, pi_prec).div(
            &BigFloat::from_i64(((2 * cos_n - 1) * (2 * cos_n)) as i64, pi_prec),
            pi_prec,
        );
        term = term.neg();
        if negligible(&term, &cos_acc, pi_prec) {
            break;
        }
        cos_acc = cos_acc.add(&term, pi_prec);
        cos_n += 1;
    }
    let (s, c) = match qm4.rem_euclid(4) {
        0 => (sin_acc, cos_acc),
        1 => (cos_acc, sin_acc.neg()),
        2 => (sin_acc.neg(), cos_acc.neg()),
        _ => (cos_acc.neg(), sin_acc),
    };
    (s.round(prec), c.round(prec))
}

/// Non-negative remainder of an integer-valued `BigFloat` modulo a small
/// integer.
fn mod_small(x: &BigFloat, m: u32) -> Option<u32> {
    let BigFloatVal::Finite { neg, man, exp } = &x.val else {
        return None;
    };
    if *exp < 0 {
        return None;
    }
    let m_nat = Natural::from(m);
    let r = if *exp >= 32 {
        Natural::from(0u32)
    } else {
        (man << (*exp as u64)) % m_nat
    };
    let mut v = u32::try_from(&r).ok()?;
    if *neg && v != 0 {
        v = m - v;
    }
    Some(v)
}

pub fn sin(x: &BigFloat, prec: u32) -> BigFloat {
    sin_cos(x, prec).0
}

pub fn cos(x: &BigFloat, prec: u32) -> BigFloat {
    sin_cos(x, prec).1
}

pub fn tan(x: &BigFloat, prec: u32) -> BigFloat {
    let work = prec.max(53).saturating_add(16);
    let (s, c) = sin_cos(x, work);
    s.div(&c, prec)
}

pub fn cot(x: &BigFloat, prec: u32) -> BigFloat {
    let work = prec.max(53).saturating_add(16);
    let (s, c) = sin_cos(x, work);
    c.div(&s, prec)
}

pub fn sec(x: &BigFloat, prec: u32) -> BigFloat {
    let work = prec.max(53).saturating_add(16);
    let (_, c) = sin_cos(x, work);
    BigFloat::one(work).div(&c, prec)
}

pub fn csc(x: &BigFloat, prec: u32) -> BigFloat {
    let work = prec.max(53).saturating_add(16);
    let (s, _) = sin_cos(x, work);
    BigFloat::one(work).div(&s, prec)
}

pub fn sinh(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_infinite() {
        return x.clone();
    }
    if x.is_zero() {
        return BigFloat::zero(prec);
    }
    let work = prec.saturating_add(32);
    let abs = x.abs();
    if abs.cmp(&BigFloat::from_i64(1, work).div(&BigFloat::from_i64(2, work), work))
        == Ordering::Less
    {
        let x2 = x.mul(x, work);
        let mut term = x.clone();
        let mut sum = x.clone();
        let mut n: u64 = 1;
        while n < 1_000_000 {
            term = term.mul(&x2, work).div(
                &BigFloat::from_i64(((2 * n) * (2 * n + 1)) as i64, work),
                work,
            );
            if negligible(&term, &sum, work) {
                break;
            }
            sum = sum.add(&term, work);
            n += 1;
        }
        return sum.round(prec);
    }
    let e = exp(x, work);
    let em = exp(&x.neg(), work);
    e.sub(&em, work).div(&BigFloat::from_i64(2, work), prec)
}

pub fn cosh(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_infinite() {
        return BigFloat::infinity(prec);
    }
    let work = prec.saturating_add(32);
    let abs = x.abs();
    if abs.cmp(&BigFloat::from_i64(1, work).div(&BigFloat::from_i64(2, work), work))
        == Ordering::Less
    {
        let x2 = x.mul(x, work);
        let mut term = BigFloat::one(work);
        let mut sum = BigFloat::one(work);
        let mut n: u64 = 1;
        while n < 1_000_000 {
            term = term.mul(&x2, work).div(
                &BigFloat::from_i64(((2 * n - 1) * (2 * n)) as i64, work),
                work,
            );
            if negligible(&term, &sum, work) {
                break;
            }
            sum = sum.add(&term, work);
            n += 1;
        }
        return sum.round(prec);
    }
    let e = exp(x, work);
    let em = exp(&x.neg(), work);
    e.add(&em, work).div(&BigFloat::from_i64(2, work), prec)
}

pub fn tanh(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_infinite() {
        return BigFloat::from_i64(if x.is_negative() { -1 } else { 1 }, prec);
    }
    if x.is_zero() {
        return BigFloat::zero(prec);
    }
    let work = prec.saturating_add(32);
    let abs = x.abs();
    if abs.cmp(&BigFloat::from_i64(1, work).div(&BigFloat::from_i64(2, work), work))
        == Ordering::Less
    {
        let sh = sinh(x, work);
        let ch = cosh(x, work);
        return sh.div(&ch, prec);
    }
    let e = exp(&x.abs(), work);
    let em = exp(&x.abs().neg(), work);
    // tanh = (e - 1/e) / (e + 1/e), sign carried by x.
    let num = e.sub(&em, work);
    let den = e.add(&em, work);
    let mut out = num.div(&den, prec);
    if x.is_negative() {
        out = out.neg();
    }
    out
}

/// `atan(x)` rounded to `prec` bits.
pub fn atan(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    if x.is_zero() {
        return BigFloat::zero(prec);
    }
    if x.is_infinite() {
        let half_pi =
            pi(prec.saturating_add(16)).div(&BigFloat::from_i64(2, prec.saturating_add(16)), prec);
        return if x.is_negative() {
            half_pi.neg()
        } else {
            half_pi
        };
    }
    let work = prec.saturating_add(48);
    let neg = x.is_negative();
    let mut u = x.abs();
    let mut recover_pi = false;
    if u.cmp(&BigFloat::one(work)) == Ordering::Greater {
        u = BigFloat::one(work).div(&u, work);
        recover_pi = true;
    }
    let mut halves = 0u32;
    let threshold = BigFloat::one(work).div(&BigFloat::from_i64(256, work), work);
    while u.cmp(&threshold) == Ordering::Greater && halves < 64 {
        let s = BigFloat::one(work).add(&u.mul(&u, work), work).sqrt(work);
        u = u.div(&BigFloat::one(work).add(&s, work), work);
        halves += 1;
    }
    let u2 = u.mul(&u, work);
    let mut term = u.clone();
    let mut sum = u.clone();
    let mut n: u64 = 1;
    while n < 1_000_000 {
        term = term.mul(&u2, work);
        let part = term.div(&BigFloat::from_i64(2 * n as i64 + 1, work), work);
        if negligible(&part, &sum, work) {
            break;
        }
        if n & 1 == 0 {
            sum = sum.add(&part, work);
        } else {
            sum = sum.sub(&part, work);
        }
        n += 1;
    }
    let mut acc = sum;
    for _ in 0..halves {
        acc = acc.mul(&BigFloat::from_i64(2, work), work);
    }
    if recover_pi {
        let half_pi = pi(work).div(&BigFloat::from_i64(2, work), work);
        acc = half_pi.sub(&acc, work);
    }
    if neg {
        acc = acc.neg();
    }
    acc.round(prec)
}

/// Four-quadrant `atan2(y, x)`.
pub fn atan2(y: &BigFloat, x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() || y.is_nan() {
        return BigFloat::nan(prec);
    }
    let work = prec.saturating_add(16);
    let pi_w = pi(work);
    if x.is_zero() {
        if y.is_zero() {
            return BigFloat::zero(prec);
        }
        let half = pi_w.div(&BigFloat::from_i64(2, work), work);
        return if y.is_negative() { half.neg() } else { half }.round(prec);
    }
    if x.is_infinite() || y.is_infinite() {
        if x.is_infinite() && y.is_infinite() {
            let q = if x.is_negative() { 3 } else { 1 };
            let base = pi_w.div(&BigFloat::from_i64(4, work), work);
            let v = base.mul(&BigFloat::from_i64(q, work), work);
            return if y.is_negative() { v.neg() } else { v }.round(prec);
        }
        if y.is_infinite() {
            let half = pi_w.div(&BigFloat::from_i64(2, work), work);
            return if y.is_negative() { half.neg() } else { half }.round(prec);
        }
        if x.is_positive() {
            return BigFloat::zero(prec);
        }
        return if y.is_negative() {
            pi_w.neg().round(prec)
        } else {
            pi_w.round(prec)
        };
    }
    let ratio = y.div(x, work);
    let mut a = atan(&ratio, work);
    if x.is_negative() {
        if y.is_negative() {
            a = a.sub(&pi_w, work);
        } else {
            a = a.add(&pi_w, work);
        }
    }
    a.round(prec)
}

/// Real `asin(x)` (NaN outside `[-1, 1]`).
pub fn asin(x: &BigFloat, prec: u32) -> BigFloat {
    let prec = prec.max(53);
    if x.is_nan() {
        return BigFloat::nan(prec);
    }
    let work = prec.saturating_add(32);
    let one = BigFloat::one(work);
    if x.abs().cmp(&one) == Ordering::Greater {
        return BigFloat::nan(prec);
    }
    let x2 = x.mul(x, work);
    let s = one.sub(&x2, work).sqrt(work);
    atan2(x, &s, prec)
}

// ----------------------------------------------------------------------
// Special functions (real positive arguments)
// ----------------------------------------------------------------------

fn from_i128(v: i128, prec: u32) -> BigFloat {
    let neg = v < 0;
    let mag = v.unsigned_abs() as i64;
    let f = BigFloat::from_i64(mag, prec);
    if neg {
        f.neg()
    } else {
        f
    }
}

fn powf_real(base: &BigFloat, exponent: &BigFloat, prec: u32) -> BigFloat {
    exp(&exponent.mul(&ln(base, prec), prec), prec)
}

/// Bernoulli numbers, computed by the standard recurrence at the working
/// precision. The list is short (n <= 32) and only used by `zeta`/`polygamma`.
fn bernoulli_numbers(n: usize, work: u32) -> Vec<BigFloat> {
    let mut b = Vec::with_capacity(n + 1);
    b.push(BigFloat::one(work));
    for m in 1..=n {
        let mut sum = BigFloat::zero(work);
        let mut binom: i128 = 1;
        for k in 0..m {
            let bk = from_i128(binom, work).mul(&b[k], work);
            sum = sum.add(&bk, work);
            binom = binom * (m as i128 + 1 - k as i128) / (k as i128 + 1);
        }
        let bm = sum.neg().div(&BigFloat::from_i64(m as i64 + 1, work), work);
        b.push(bm);
    }
    b
}

fn stirling_ln_gamma(z: &BigFloat, work: u32, bern: &[BigFloat]) -> BigFloat {
    let one = BigFloat::one(work);
    let two = BigFloat::from_i64(2, work);
    let half = one.div(&two, work);
    let ln_z = ln(z, work);
    let mut out = z.sub(&half, work).mul(&ln_z, work).sub(z, work);
    // 1/2 ln(2 pi)
    let two_pi = two.mul(&pi(work), work);
    out = out.add(&half.mul(&ln(&two_pi, work), work), work);
    let mut zpow = z.clone(); // z^(2n-1), starts z^1
    let z2 = z.mul(z, work);
    let mut term_idx = 0usize;
    for n in 1..=30usize {
        if n >= bern.len() || 2 * n >= bern.len() {
            break;
        }
        let b = &bern[2 * n];
        let denom = BigFloat::from_i64((2 * n * (2 * n - 1)) as i64, work);
        let term = b.div(&denom, work).div(&zpow, work);
        if term.is_zero() || (!term.is_nan() && term.abs().to_f64() < 1e-80) {
            break;
        }
        out = out.add(&term, work);
        zpow = zpow.mul(&z2, work);
        term_idx += 1;
        if term_idx > 64 {
            break;
        }
    }
    out
}

/// Exact even Bernoulli numbers `B_2 .. B_62` as `(numerator, denominator)`.
/// Parsing these at the working precision is much cheaper than rebuilding the
/// O(n^2) recurrence on every gamma evaluation; the recurrence remains as a
/// fallback if a literal ever fails to parse.
const BERNOULLI_EVEN_STR: [(&str, &str); 31] = [
    ("1", "6"),
    ("-1", "30"),
    ("1", "42"),
    ("-1", "30"),
    ("5", "66"),
    ("-691", "2730"),
    ("7", "6"),
    ("-3617", "510"),
    ("43867", "798"),
    ("-174611", "330"),
    ("854513", "138"),
    ("-236364091", "2730"),
    ("8553103", "6"),
    ("-23749461029", "870"),
    ("8615841276005", "14322"),
    ("-7709321041217", "510"),
    ("2577687858367", "6"),
    ("-26315271553053477373", "1919190"),
    ("2929993913841559", "6"),
    ("-261082718496449122051", "13530"),
    ("1520097643918070802691", "1806"),
    ("-27833269579301024235023", "690"),
    ("596451111593912163277961", "282"),
    ("-5609403368997817686249127547", "46410"),
    ("495057205241079648212477525", "66"),
    ("-801165718135489957347924991853", "1590"),
    ("29149963634884862421418123812691", "798"),
    ("-2479392929313226753685415739663229", "870"),
    ("84483613348880041862046775994036021", "354"),
    ("-1215233140483755572040304994079820246041491", "56786730"),
    ("12300585434086858541953039857403386151", "6"),
];

thread_local! {
    /// Bernoulli table cache keyed by the working precision. The 64-row table
    /// is the O(n^2) part of a gamma evaluation; the Stirling shift dominates
    /// the rest, so both are tuned together.
    static BERNOULLI_CACHE: std::cell::RefCell<Vec<(u32, std::rc::Rc<Vec<BigFloat>>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn bernoulli_cached(work: u32) -> std::rc::Rc<Vec<BigFloat>> {
    BERNOULLI_CACHE.with(|cache| {
        let mut entries = cache.borrow_mut();
        if let Some((_, table)) = entries.iter().find(|(p, _)| *p == work) {
            return table.clone();
        }
        let mut table = vec![BigFloat::zero(work); 64];
        let mut ok = true;
        for (idx, (num, den)) in BERNOULLI_EVEN_STR.iter().enumerate() {
            let (Ok(n), Ok(d)) = (
                BigFloat::parse_decimal(num, work),
                BigFloat::parse_decimal(den, work),
            ) else {
                ok = false;
                break;
            };
            table[2 * (idx + 1)] = n.div(&d, work);
        }
        let table = std::rc::Rc::new(if ok {
            table
        } else {
            bernoulli_numbers(64, work)
        });
        if entries.len() >= 4 {
            entries.remove(0);
        }
        entries.push((work, table.clone()));
        table
    })
}

/// `Gamma(x)` for real `x > 0`.
///
/// Stirling + parameter shift with a 64-entry Bernoulli table. The shift
/// threshold is chosen so the first omitted asymptotic term is below the
/// working precision: `z ~ prec * ln(2) / (2 pi)`.
pub fn gamma_positive(x: &BigFloat, prec: u32) -> Option<BigFloat> {
    if !x.is_finite() || !x.is_positive() {
        return None;
    }
    let work = prec.saturating_add(64);
    let bern = bernoulli_cached(work);
    let mut z = x.clone();
    // 64 Bernoulli numbers make the 31-term Stirling sum accurate down to
    // z ~ 16 for 40 dps. Add two units of margin for higher precisions.
    let need =
        ((prec as f64) * std::f64::consts::LN_2 / (2.0 * std::f64::consts::PI)).ceil() as i64 + 2;
    let threshold = BigFloat::from_i64(need.max(16), work);
    // Gamma(z+n)/Gamma(z) = z (z+1) ... (z+n-1): one product + one ln is much
    // cheaper than one ln per shift step, and the accumulated rounding is far
    // below the working precision for the bounded shift count.
    let mut shift = BigFloat::one(work);
    let mut shifted = false;
    while z.cmp(&threshold) == Ordering::Less {
        shift = shift.mul(&z, work);
        z = z.add(&BigFloat::one(work), work);
        shifted = true;
    }
    let correction = if shifted {
        ln(&shift, work)
    } else {
        BigFloat::zero(work)
    };
    let lg = stirling_ln_gamma(&z, work, &bern);
    Some(exp(&lg.sub(&correction, work), prec))
}

/// Riemann zeta for real `s > 1` via Euler–Maclaurin.
pub fn zeta_real(s: &BigFloat, prec: u32) -> Option<BigFloat> {
    if !s.is_finite() || !s.is_positive() || s.cmp(&BigFloat::one(prec)) != Ordering::Greater {
        return None;
    }
    let work = prec.saturating_add(64);
    let one = BigFloat::one(work);
    let two = BigFloat::from_i64(2, work);
    let n: i64 = 64;
    let mut sum = BigFloat::zero(work);
    for k in 1..n {
        let b = BigFloat::from_i64(k, work);
        let p = powf_real(&b, s, work);
        sum = sum.add(&one.div(&p, work), work);
    }
    let nf = BigFloat::from_i64(n, work);
    let n_inv_s = one.div(&powf_real(&nf, s, work), work); // N^-s
                                                           // N^(1-s)/(s-1)
    let n1ms = nf.mul(&n_inv_s, work);
    sum = sum.add(&n1ms.div(&s.sub(&one, work), work), work);
    sum = sum.add(
        &BigFloat::from_i64(2, work).recip(work).mul(&n_inv_s, work),
        work,
    );
    let bern = bernoulli_numbers(32, work);
    let mut rising = s.clone();
    let mut n_pow = n_inv_s.div(&nf, work); // N^(-s-1) for the k=1 term
                                            // term k=1 uses rising = s, N^(-s-1)
    for k in 1..=20usize {
        if 2 * k + 1 >= bern.len() {
            break;
        }
        let b = &bern[2 * k];
        // (2k)! denominator
        let mut fact = BigFloat::one(work);
        for j in 1..=(2 * k) {
            fact = fact.mul(&BigFloat::from_i64(j as i64, work), work);
        }
        let term = b.mul(&rising, work).div(&fact, work).mul(&n_pow, work);
        sum = sum.add(&term, work);
        // advance rising by (s+2k-1)(s+2k) and N exponent by N^-2
        rising = rising
            .mul(
                &s.add(&BigFloat::from_i64((2 * k - 1) as i64, work), work),
                work,
            )
            .mul(
                &s.add(&BigFloat::from_i64((2 * k) as i64, work), work),
                work,
            );
        n_pow = n_pow.div(&nf.mul(&nf, work), work);
    }
    let _ = two;
    Some(sum.round(prec))
}

/// Digamma `psi(x)` for real `x > 0`.
pub fn digamma_positive(x: &BigFloat, prec: u32) -> Option<BigFloat> {
    if !x.is_finite() || !x.is_positive() {
        return None;
    }
    let work = prec.saturating_add(64);
    let one = BigFloat::one(work);
    let two = BigFloat::from_i64(2, work);
    let bern = bernoulli_numbers(32, work);
    let threshold = BigFloat::from_i64(60, work);
    let mut z = x.clone();
    let mut correction = BigFloat::zero(work);
    while z.cmp(&threshold) == Ordering::Less {
        correction = correction.add(&one.div(&z, work), work);
        z = z.add(&one, work);
    }
    let mut out = ln(&z, work).sub(&one.div(&two.mul(&z, work), work), work);
    let z2 = z.mul(&z, work);
    let mut zpow = z2.clone();
    for k in 1..=20usize {
        if 2 * k >= bern.len() {
            break;
        }
        let denom = BigFloat::from_i64((2 * k) as i64, work);
        let term = bern[2 * k].div(&denom, work).div(&zpow, work);
        out = out.sub(&term, work);
        zpow = zpow.mul(&z2, work);
    }
    Some(out.sub(&correction, work).round(prec))
}

/// Polygamma `psi^(m)(x)`, `m >= 0`, real `x > 0`.
pub fn polygamma_positive(m: u32, x: &BigFloat, prec: u32) -> Option<BigFloat> {
    if m == 0 {
        return digamma_positive(x, prec);
    }
    if !x.is_finite() || !x.is_positive() {
        return None;
    }
    let work = prec.saturating_add(64);
    let one = BigFloat::one(work);
    let bern = bernoulli_numbers(32, work);
    let threshold = BigFloat::from_i64(60, work);
    let mut z = x.clone();
    // (-1)^m m!
    let mut fact = BigFloat::one(work);
    for j in 1..=m {
        fact = fact.mul(&BigFloat::from_i64(j as i64, work), work);
    }
    let sign = if m % 2 == 0 { one.clone() } else { one.neg() };
    let coef = sign.mul(&fact, work);
    let mut correction = BigFloat::zero(work);
    while z.cmp(&threshold) == Ordering::Less {
        let denom = powi_real(&z, m + 1, work);
        correction = correction.add(&coef.div(&denom, work), work);
        z = z.add(&one, work);
    }
    // asymptotic
    let mut out = BigFloat::zero(work);
    let inv_z = one.div(&z, work);
    let inv_z2 = inv_z.mul(&inv_z, work);
    // (m-1)!/z^m + m!/(2 z^(m+1))
    let mut fact_m1 = BigFloat::one(work);
    for j in 1..m {
        fact_m1 = fact_m1.mul(&BigFloat::from_i64(j as i64, work), work);
    }
    let fact_m = fact_m1.mul(&BigFloat::from_i64(m as i64, work), work);
    let base = fact_m1.mul(&inv_z.powi(m as i64, work), work).add(
        &fact_m
            .div(&BigFloat::from_i64(2, work), work)
            .mul(&inv_z.powi(m as i64 + 1, work), work),
        work,
    );
    out = out.add(&base, work);
    let rising = fact_m.clone(); // will hold (2k+m-1)!/(2k)!
                                 // compute term factor for k: product_{j=1}^{m-1} (2k+j)
    let mut pow_inv = inv_z.powi(m as i64, work); // z^-(m)
    for k in 1..=20usize {
        if 2 * k >= bern.len() {
            break;
        }
        let mut factor = BigFloat::one(work);
        for j in 1..m {
            factor = factor.mul(&BigFloat::from_i64((2 * k) as i64 + j as i64, work), work);
        }
        let _ = &rising;
        pow_inv = pow_inv.mul(&inv_z2, work); // z^-(m+2k)
        let term = bern[2 * k].mul(&factor, work).mul(&pow_inv, work);
        out = out.add(&term, work);
    }
    if m % 2 == 0 {
        out = out.neg();
    }
    Some(out.sub(&correction, work).round(prec))
}

fn powi_real(x: &BigFloat, mut e: u32, prec: u32) -> BigFloat {
    let mut base = x.clone();
    let mut out = BigFloat::one(prec);
    while e > 0 {
        if e & 1 == 1 {
            out = out.mul(&base, prec);
        }
        e >>= 1;
        if e > 0 {
            base = base.mul(&base, prec);
        }
    }
    out
}

/// Euler–Mascheroni constant, computed as `-psi(1)`.
pub fn euler_gamma(prec: u32) -> BigFloat {
    let work = prec.saturating_add(64);
    let one = BigFloat::one(work);
    digamma_positive(&one, prec)
        .map(|v| v.neg())
        .unwrap_or_else(|| BigFloat::nan(prec))
}

/// Catalan's constant `G = (psi^(1)(1/4) - pi^2)/8`.
pub fn catalan(prec: u32) -> BigFloat {
    let work = prec.saturating_add(64);
    let quarter = BigFloat::parse_decimal("0.25", work).expect("0.25");
    let pg = polygamma_positive(1, &quarter, prec);
    let pi_v = pi(prec);
    let pi2 = pi_v.mul(&pi_v, prec);
    match pg {
        Some(v) => v.sub(&pi2, prec).div(&BigFloat::from_i64(8, prec), prec),
        None => BigFloat::nan(prec),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_identities() {
        let p = 170u32;
        let tol = BigFloat::parse_decimal("1e-45", p).unwrap();
        let close = |a: &BigFloat, b: &BigFloat, label: &str| {
            let d = a.sub(b, p).abs();
            assert!(
                d.cmp(&tol) == Ordering::Less,
                "{}: {}",
                label,
                d.to_decimal_string(10)
            );
        };
        let x = BigFloat::parse_decimal("1.23456789", p).unwrap();
        let (s, c) = sin_cos(&x, p);
        let one = BigFloat::one(p);
        close(&s.mul(&s, p).add(&c.mul(&c, p), p), &one, "sin2+cos2");
        let two = BigFloat::from_i64(2, p);
        close(&exp(&ln(&two, p), p), &two, "exp ln 2");
        close(&tan(&atan(&x, p), p), &x, "tan atan");
        let y = BigFloat::parse_decimal("0.7", p).unwrap();
        close(&sin(&asin(&y, p), p), &y, "sin asin");
        close(
            &sinh(&x, p).mul(&sinh(&x, p), p),
            &cosh(&x, p).mul(&cosh(&x, p), p).sub(&one, p),
            "cosh2-sinh2",
        );
        let pi_v = pi(p);
        let ei = super::super::complex::BigComplex::new(BigFloat::zero(p), pi_v.clone());
        let q = ei.exp(p).add(&super::super::complex::BigComplex::one(p), p);
        assert!(q.re.abs().cmp(&tol) == Ordering::Less);
        assert!(q.im.abs().cmp(&tol) == Ordering::Less);
    }

    #[test]
    fn pi_digits() {
        let p = pi(170);
        assert_eq!(
            p.to_decimal_string(50),
            "3.1415926535897932384626433832795028841971693993751"
        );
        // At 170 bits ln2 lies just below the 50-digit rounding boundary; the
        // 49-digit prefix is unambiguous.
        let l = ln2(170);
        assert_eq!(
            l.to_decimal_string(49),
            "0.6931471805599453094172321214581765680755001343603"
        );
        let e = euler_e(170);
        assert_eq!(
            e.to_decimal_string(50),
            "2.7182818284590452353602874713526624977572470937"
        );
    }
}
