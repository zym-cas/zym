//! 8-byte tagged coefficients.
//!
//! Tag layout (top two bits, following FLINT's `fmpz` but with the unused `10`
//! space repurposed):
//!
//! ```text
//! 00 -> non-negative small integer in [0, 2^62 - 1]
//! 11 -> negative small integer in [-(2^62 - 1), -1] (two's complement)
//! 01 -> inline small rational: signed 30-bit numerator in bits 61..32,
//!       unsigned 32-bit denominator (> 1) in bits 31..0
//! 10 -> big side-table reference: subtype in bits 61..60 (0 = BigInt,
//!       1 = BigRat), `BigId` in bits 31..0
//! ```

use bytemuck::{Pod, Zeroable};
use malachite_base::num::arithmetic::traits::{Gcd, UnsignedAbs};
use malachite_nz::integer::Integer;
use malachite_nz::natural::Natural;

pub mod bigint;
pub mod fp30;
pub mod nmod;
pub mod sd_ntt;

pub use bigint::{BigArena, BigId, BigVal};
pub use fp30::{FourierPrime, Fp30, FOURIER_PRIMES};
pub use nmod::{Nmod, Red3Acc};
pub use sd_ntt::{SdPrime, BIGINT_NTT_MIN_BITS, SD_PRIMES};

/// 8-byte tagged coefficient value.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default, Pod, Zeroable)]
pub struct Coeff8(pub u64);

const _: () = assert!(std::mem::size_of::<Coeff8>() == 8);
const _: () = assert!(std::mem::align_of::<Coeff8>() == 8);

/// Applies a borrow-based `BigVal` operation to two coefficients. Big operands
/// are borrowed from the arena under one read lock; only an inline operand is
/// materialised (a cheap stack value, never a deep clone of arena data).
fn big_binop<R>(a: Coeff8, b: Coeff8, big: &BigArena, f: impl FnOnce(&BigVal, &BigVal) -> R) -> R {
    match (a.big_id(), b.big_id()) {
        (Some(x), Some(y)) => big.with2(x, y, f),
        (Some(x), None) => {
            let rb = b.to_bigval(big);
            big.with(x, |va| f(va, &rb))
        }
        (None, Some(y)) => {
            let ra = a.to_bigval(big);
            big.with(y, |vb| f(&ra, vb))
        }
        (None, None) => {
            let ra = a.to_bigval(big);
            let rb = b.to_bigval(big);
            f(&ra, &rb)
        }
    }
}

impl Coeff8 {
    pub const SMALL_BITS: u32 = 62;
    pub const COEFF_MAX: i64 = (1i64 << Self::SMALL_BITS) - 1;
    pub const COEFF_MIN: i64 = -Self::COEFF_MAX;

    pub const TAG_SMALL_RAT: u64 = 0b01 << 62;
    pub const TAG_BIG_REF: u64 = 0b10 << 62;
    pub const TAG_MASK: u64 = 0b11 << 62;

    pub const BIG_SUBTYPE_SHIFT: u32 = 60;
    pub const BIG_SUBTYPE_MASK: u64 = 0b11 << Self::BIG_SUBTYPE_SHIFT;
    pub const BIG_INT_SUBTYPE: u64 = 0;
    pub const BIG_RAT_SUBTYPE: u64 = 1 << Self::BIG_SUBTYPE_SHIFT;
    pub const BIG_ID_MASK: u64 = 0xFFFF_FFFF;
    /// Bit 59 of a big reference selects the scratch `BigArena` instead of the
    /// base one.
    pub const BIG_REGION_BIT: u64 = 1 << 59;

    /// Numerator range for inline small rationals: signed 30-bit.
    pub const RAT_NUM_MAX: i64 = (1 << 29) - 1;
    pub const RAT_NUM_MIN: i64 = -(1 << 29);

    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self(1);

    #[inline(always)]
    pub const fn tag(self) -> u64 {
        self.0 >> 62
    }

    #[inline(always)]
    pub const fn is_small_int(self) -> bool {
        let t = self.tag();
        t == 0 || t == 3
    }

    #[inline(always)]
    pub const fn as_small_int(self) -> Option<i64> {
        if self.is_small_int() {
            Some(self.0 as i64)
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn from_small_int(v: i64) -> Option<Self> {
        if v >= Self::COEFF_MIN && v <= Self::COEFF_MAX {
            Some(Self(v as u64))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn from_small_int_const(v: i64) -> Self {
        if v >= Self::COEFF_MIN && v <= Self::COEFF_MAX {
            Self(v as u64)
        } else {
            panic!("integer does not fit in a 62-bit inline coefficient")
        }
    }

    #[inline(always)]
    pub const fn is_small_rat(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_SMALL_RAT
    }

    /// Constructs an inline small rational. The caller must pass a canonical
    /// fraction (`den > 1`, `gcd(|num|, den) == 1`, `num != 0`).
    #[inline(always)]
    pub const fn from_small_rat(num: i32, den: u32) -> Option<Self> {
        if (num as i64) >= Self::RAT_NUM_MIN
            && (num as i64) <= Self::RAT_NUM_MAX
            && den > 1
            && num != 0
        {
            let num_bits = ((num as u32) & 0x3FFF_FFFF) as u64;
            Some(Self(Self::TAG_SMALL_RAT | (num_bits << 32) | (den as u64)))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn as_small_rat(self) -> Option<(i32, u32)> {
        if self.is_small_rat() {
            let raw = ((self.0 >> 32) & 0x3FFF_FFFF) as u32;
            let num = ((raw << 2) as i32) >> 2;
            let den = (self.0 & 0xFFFF_FFFF) as u32;
            Some((num, den))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn is_big(self) -> bool {
        (self.0 & Self::TAG_MASK) == Self::TAG_BIG_REF
    }

    /// Builds a big-integer reference. Module-private: every construction path
    /// must go through `demote`/`from_i128` so an inlineable value can never
    /// exist in a `BigArena` (otherwise hash-consing would split on the two
    /// representations of the same number). The only callers are the
    /// `BigArena::tag_*` helpers in the sibling `bigint` module.
    #[inline(always)]
    const fn from_big_int_id(id: BigId) -> Self {
        Self(Self::TAG_BIG_REF | Self::BIG_INT_SUBTYPE | (id.0 as u64))
    }

    /// Builds a big-rational reference; see [`Self::from_big_int_id`].
    #[inline(always)]
    const fn from_big_rat_id(id: BigId) -> Self {
        Self(Self::TAG_BIG_REF | Self::BIG_RAT_SUBTYPE | (id.0 as u64))
    }

    #[inline(always)]
    const fn from_scratch_big_int_id(id: BigId) -> Self {
        Self(Self::TAG_BIG_REF | Self::BIG_INT_SUBTYPE | Self::BIG_REGION_BIT | (id.0 as u64))
    }

    #[inline(always)]
    const fn from_scratch_big_rat_id(id: BigId) -> Self {
        Self(Self::TAG_BIG_REF | Self::BIG_RAT_SUBTYPE | Self::BIG_REGION_BIT | (id.0 as u64))
    }

    #[inline(always)]
    pub const fn is_scratch_big(self) -> bool {
        self.is_big() && (self.0 & Self::BIG_REGION_BIT) != 0
    }

    #[inline(always)]
    pub const fn big_id(self) -> Option<BigId> {
        if self.is_big() {
            Some(BigId((self.0 & Self::BIG_ID_MASK) as u32))
        } else {
            None
        }
    }

    #[inline(always)]
    pub const fn is_big_rat(self) -> bool {
        self.is_big() && (self.0 & Self::BIG_SUBTYPE_MASK) == Self::BIG_RAT_SUBTYPE
    }

    // ------------------------------------------------------------------
    // Construction helpers with promotion / demotion
    // ------------------------------------------------------------------

    /// Builds a coefficient from a wide integer, promoting to `BigArena` only
    /// when it does not fit the 62-bit inline range.
    pub fn from_i128(v: i128, big: &BigArena) -> Self {
        if v >= Self::COEFF_MIN as i128 && v <= Self::COEFF_MAX as i128 {
            Self(v as i64 as u64)
        } else {
            big.tag_int(big.push(BigVal::from_i128(v)))
        }
    }

    /// Builds a canonical rational, reducing via binary GCD and demoting to an
    /// inline `SmallInt` / `SmallRat` whenever possible.
    pub fn from_rat_i128(mut num: i128, mut den: i128, big: &BigArena) -> Option<Self> {
        if den == 0 {
            return None;
        }
        // `-i128::MIN` overflows; route those (astronomically rare) inputs
        // through the big-integer path instead.
        if num == i128::MIN || den == i128::MIN {
            let v = BigVal::from_parts(Integer::from(num), Integer::from(den))?;
            return Some(Self::demote(v, big));
        }
        if den < 0 {
            num = -num;
            den = -den;
        }
        if num == 0 {
            return Some(Self::ZERO);
        }
        if den == 1 {
            // The lift converts integral coefficients through this path; skip
            // the gcd when the denominator is already one.
            return Some(Self::from_i128(num, big));
        }
        let g = gcd_u128(num.unsigned_abs(), den as u128);
        if g > 1 {
            num /= g as i128;
            den /= g as i128;
        }
        if den == 1 {
            return Some(Self::from_i128(num, big));
        }
        if num >= Self::RAT_NUM_MIN as i128
            && num <= Self::RAT_NUM_MAX as i128
            && den <= u32::MAX as i128
        {
            return Self::from_small_rat(num as i32, den as u32);
        }
        let v = BigVal::from_i128_parts(num, den)?;
        Some(big.tag_rat(big.push(v)))
    }

    /// Demotes a canonical big value back to an inline representation when it
    /// fits; otherwise pushes it into the arena.
    pub fn demote(v: BigVal, big: &BigArena) -> Self {
        if v.den == 1 {
            if let Some(i) = v.to_i64_checked() {
                if i >= Self::COEFF_MIN && i <= Self::COEFF_MAX {
                    return Self(i as u64);
                }
            }
            return big.tag_int(big.push(v));
        }
        // Rational: try the inline 30-bit numerator / 32-bit denominator form.
        if let (Some(n), Some(d)) = (v.num_i32_checked(), v.den_u32_checked()) {
            if (n as i64) >= Self::RAT_NUM_MIN && (n as i64) <= Self::RAT_NUM_MAX && d > 1 && n != 0
            {
                if let Some(c) = Self::from_small_rat(n, d) {
                    return c;
                }
            }
        }
        big.tag_rat(big.push(v))
    }

    /// Materializes the value as a `BigVal` (used on the slow path).
    pub fn to_bigval(self, big: &BigArena) -> BigVal {
        match self.as_small_int() {
            Some(v) => BigVal::from_i64(v),
            None => match self.as_small_rat() {
                Some((n, d)) => {
                    BigVal::from_i128_parts(n as i128, d as i128).expect("canonical small rational")
                }
                None => big
                    .get(self.big_id().expect("big coefficient"))
                    .as_ref()
                    .clone(),
            },
        }
    }

    // ------------------------------------------------------------------
    // Predicates
    // ------------------------------------------------------------------

    #[inline]
    pub fn is_zero(self, big: &BigArena) -> bool {
        match self.as_small_int() {
            Some(v) => v == 0,
            None => {
                if self.is_small_rat() {
                    false
                } else {
                    big.with(self.big_id().unwrap(), |v| v.is_zero())
                }
            }
        }
    }

    #[inline]
    pub fn is_one(self, big: &BigArena) -> bool {
        match self.as_small_int() {
            Some(v) => v == 1,
            None => {
                if self.is_small_rat() {
                    false
                } else {
                    big.with(self.big_id().unwrap(), |v| v.is_one())
                }
            }
        }
    }

    #[inline]
    pub fn is_integer(self, big: &BigArena) -> bool {
        match self.as_small_int() {
            Some(_) => true,
            None => {
                if self.is_small_rat() {
                    false
                } else {
                    big.with(self.big_id().unwrap(), |v| v.is_integer())
                }
            }
        }
    }

    #[inline]
    pub fn is_negative(self, big: &BigArena) -> bool {
        match self.as_small_int() {
            Some(v) => v < 0,
            None => match self.as_small_rat() {
                Some((n, _)) => n < 0,
                None => big.with(self.big_id().unwrap(), |v| v.is_negative()),
            },
        }
    }

    #[inline]
    pub fn is_positive(self, big: &BigArena) -> bool {
        match self.as_small_int() {
            Some(v) => v > 0,
            None => match self.as_small_rat() {
                Some((n, _)) => n > 0,
                None => big.with(self.big_id().unwrap(), |v| !v.is_zero() && !v.is_negative()),
            },
        }
    }

    /// Returns the value as `i64` when it is an integer that fits.
    pub fn to_i64(&self, big: &BigArena) -> Option<i64> {
        match self.as_small_int() {
            Some(v) => Some(v),
            None => {
                if self.is_small_rat() {
                    None
                } else {
                    big.with(self.big_id().unwrap(), |v| v.to_i64_checked())
                }
            }
        }
    }

    // ------------------------------------------------------------------
    // Arithmetic
    // ------------------------------------------------------------------

    pub fn neg(self, big: &BigArena) -> Self {
        match self.as_small_int() {
            Some(v) => Self::from_i128(-(v as i128), big),
            None => match self.as_small_rat() {
                Some((n, d)) => Self::from_rat_i128(-(n as i128), d as i128, big).unwrap(),
                None => {
                    let v = big.get(self.big_id().unwrap());
                    Self::demote(v.neg(), big)
                }
            },
        }
    }

    pub fn add(self, rhs: Self, big: &BigArena) -> Self {
        match (self.as_small_int(), rhs.as_small_int()) {
            // |a|,|b| <= 2^62-1 so the i64 sum lies in [-(2^63-2), 2^63-2].
            (Some(a), Some(b)) => Self::from_i128((a + b) as i128, big),
            _ => {
                if !self.is_big() && !rhs.is_big() {
                    let (n1, d1) = self.rational_parts();
                    let (n2, d2) = rhs.rational_parts();
                    let num = n1 * d2 + n2 * d1;
                    let den = d1 * d2;
                    Self::from_rat_i128(num, den, big).expect("denominators are non-zero")
                } else {
                    Self::demote(big_binop(self, rhs, big, |a, b| a.add_borrowed(b)), big)
                }
            }
        }
    }

    pub fn sub(self, rhs: Self, big: &BigArena) -> Self {
        match (self.as_small_int(), rhs.as_small_int()) {
            // Same range argument as `add`: the i64 difference cannot overflow.
            (Some(a), Some(b)) => Self::from_i128((a - b) as i128, big),
            _ => {
                if !self.is_big() && !rhs.is_big() {
                    let (n1, d1) = self.rational_parts();
                    let (n2, d2) = rhs.rational_parts();
                    let num = n1 * d2 - n2 * d1;
                    let den = d1 * d2;
                    Self::from_rat_i128(num, den, big).expect("denominators are non-zero")
                } else {
                    Self::demote(big_binop(self, rhs, big, |a, b| a.sub_borrowed(b)), big)
                }
            }
        }
    }

    pub fn mul(self, rhs: Self, big: &BigArena) -> Self {
        match (self.as_small_int(), rhs.as_small_int()) {
            (Some(a), Some(b)) => Self::from_i128(a as i128 * b as i128, big),
            _ => {
                if !self.is_big() && !rhs.is_big() {
                    let (n1, d1) = self.rational_parts();
                    let (n2, d2) = rhs.rational_parts();
                    Self::from_rat_i128(n1 * n2, d1 * d2, big).expect("denominators are non-zero")
                } else {
                    Self::demote(big_binop(self, rhs, big, |a, b| a.mul_borrowed(b)), big)
                }
            }
        }
    }

    /// Exact division; returns `None` on division by zero.
    pub fn div(self, rhs: Self, big: &BigArena) -> Option<Self> {
        if rhs.is_zero(big) {
            return None;
        }
        match (self.as_small_int(), rhs.as_small_int()) {
            (Some(a), Some(b)) => Self::from_rat_i128(a as i128, b as i128, big),
            _ => {
                if !self.is_big() && !rhs.is_big() {
                    let (n1, d1) = self.rational_parts();
                    let (n2, d2) = rhs.rational_parts();
                    Self::from_rat_i128(n1 * d2, d1 * n2, big)
                } else {
                    Some(Self::demote(
                        big_binop(self, rhs, big, |a, b| a.div(b))?,
                        big,
                    ))
                }
            }
        }
    }

    /// Exact division; `Some` only when the quotient is an integer. This is
    /// the operation fraction-free elimination needs, and it avoids the
    /// rational GCD path entirely for integer operands.
    pub fn div_exact(self, rhs: Self, big: &BigArena) -> Option<Self> {
        if rhs.is_zero(big) {
            return None;
        }
        if let (Some(a), Some(b)) = (self.as_small_int(), rhs.as_small_int()) {
            return if a % b == 0 {
                Some(Self::from_i128((a / b) as i128, big))
            } else {
                None
            };
        }
        let q = big_binop(self, rhs, big, |a, b| a.div_exact_borrowed(b))?;
        Some(Self::demote(q, big))
    }

    /// Greatest common divisor of two integers; `None` if either is not an
    /// integer.
    pub fn gcd(self, rhs: Self, big: &BigArena) -> Option<Self> {
        let a = self.to_integer(big)?;
        let b = rhs.to_integer(big)?;
        let g: Natural = a.unsigned_abs().gcd(b.unsigned_abs());
        let gi = Integer::from(g);
        Some(Self::demote(BigVal::from_integer(gi), big))
    }

    /// Greatest common divisor of two *rational* values,
    /// `gcd(n1, n2) / lcm(d1, d2)`.
    ///
    /// This is the divisor a rational coeffient vector's content is built
    /// from: `gcd(1, 1/2) == 1/2`, so `x + y/2` has content `1/2` and scales
    /// by `2` to clear its denominators while keeping the integer content.
    /// Always defined (both operands are finite), never divides by zero.
    #[inline]
    pub fn content_gcd(self, rhs: Self, big: &BigArena) -> Self {
        if let (Some(a), Some(b)) = (self.as_small_int(), rhs.as_small_int()) {
            // 62-bit operands: |a| and |b| are exact in u64.
            let g = gcd_u64(a.unsigned_abs(), b.unsigned_abs());
            return Self::from_i128(g as i128, big);
        }
        if !self.is_big() && !rhs.is_big() {
            let (n1, d1) = self.rational_parts();
            let (n2, d2) = rhs.rational_parts();
            // Small rationals: `d1 * d2` fits i128, so the lcm never overflows
            // before `from_rat_i128` reduces it.
            let gn = gcd_u128(n1.unsigned_abs(), n2.unsigned_abs());
            let gd = gcd_u128(d1 as u128, d2 as u128);
            let lcm = (d1 / gd as i128) * d2;
            return Self::from_rat_i128(gn as i128, lcm, big).unwrap_or(Self::ONE);
        }
        let BigVal { num: an, den: ad } = self.to_bigval(big);
        let BigVal { num: bn, den: bd } = rhs.to_bigval(big);
        let gn: Integer = Integer::from(an.unsigned_abs_ref().gcd(bn.unsigned_abs_ref()));
        let gd: Integer = Integer::from(ad.unsigned_abs_ref().gcd(bd.unsigned_abs_ref()));
        let lcm = (ad / gd) * bd;
        match BigVal::from_parts(gn, lcm) {
            Some(v) => Self::demote(v, big),
            None => Self::ONE,
        }
    }

    /// Exact reciprocal `1 / self`; `None` only for zero.
    #[inline]
    pub fn recip(self, big: &BigArena) -> Option<Self> {
        Self::ONE.div(self, big)
    }

    pub fn to_integer(self, big: &BigArena) -> Option<Integer> {
        match self.as_small_int() {
            Some(v) => Some(Integer::from(v)),
            None => match self.as_small_rat() {
                Some(_) => None,
                None => {
                    let v = big.get(self.big_id().unwrap());
                    if v.den == 1 {
                        Some(v.num.clone())
                    } else {
                        None
                    }
                }
            },
        }
    }

    /// Returns `(numerator, denominator)` for non-big values.
    #[inline]
    fn rational_parts(self) -> (i128, i128) {
        match self.as_small_int() {
            Some(v) => (v as i128, 1),
            None => {
                let (n, d) = self.as_small_rat().expect("non-big value");
                (n as i128, d as i128)
            }
        }
    }

    // ------------------------------------------------------------------
    // Content-based hashing, equality and ordering
    // ------------------------------------------------------------------

    /// Deterministic 64-bit content hash. Big values hash their decimal digits,
    /// never their arena index, so equal values hash equally across arenas.
    pub fn hash_content(self, big: &BigArena) -> u64 {
        match self.as_small_int() {
            Some(v) => mix64(0x1000_0000_0000_0000 ^ (v as u64)),
            None => match self.as_small_rat() {
                Some((n, d)) => mix64(
                    0x2000_0000_0000_0000
                        ^ (n as u32 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        ^ ((d as u64) << 32),
                ),
                None => {
                    let s = big.with(self.big_id().unwrap(), |v| v.to_string_value());
                    fnv1a64(s.as_bytes()) ^ 0x3000_0000_0000_0000
                }
            },
        }
    }

    pub fn content_eq(self, rhs: Self, big: &BigArena) -> bool {
        if self.0 == rhs.0 {
            return true;
        }
        if self.is_small_int() && rhs.is_small_int() {
            return false;
        }
        if self.is_small_rat() && rhs.is_small_rat() {
            return false;
        }
        // Mixed inline / big or two distinct big ids: compare values.
        if self.is_big() || rhs.is_big() || (self.is_small_rat() != rhs.is_small_rat()) {
            let a = self.to_bigval(big);
            let b = rhs.to_bigval(big);
            a == b
        } else {
            false
        }
    }

    pub fn cmp_content(self, rhs: Self, big: &BigArena) -> std::cmp::Ordering {
        if self.is_big() || rhs.is_big() {
            return self.to_bigval(big).cmp_val(&rhs.to_bigval(big));
        }
        match (self.as_small_int(), rhs.as_small_int()) {
            (Some(a), Some(b)) => a.cmp(&b),
            (Some(a), None) => {
                // Compare a/1 against n2/d2 by cross-multiplication.
                let (n2, d2) = rhs.rational_parts();
                (a as i128 * d2).cmp(&n2)
            }
            (None, Some(b)) => {
                let (n1, d1) = self.rational_parts();
                n1.cmp(&(b as i128 * d1))
            }
            (None, None) => {
                let (n1, d1) = self.rational_parts();
                let (n2, d2) = rhs.rational_parts();
                (n1 * d2).cmp(&(n2 * d1))
            }
        }
    }

    /// Cross-arena content comparison. Each side carries a region tag, so the
    /// corresponding arena is supplied explicitly.
    pub fn content_eq_with(self, self_big: &BigArena, rhs: Self, rhs_big: &BigArena) -> bool {
        if self.0 == rhs.0 {
            return true;
        }
        if self.is_small_int() && rhs.is_small_int() {
            return false;
        }
        if self.is_small_rat() && rhs.is_small_rat() {
            return false;
        }
        let a = self.to_bigval(self_big);
        let b = rhs.to_bigval(rhs_big);
        a == b
    }

    pub fn cmp_content_with(
        self,
        self_big: &BigArena,
        rhs: Self,
        rhs_big: &BigArena,
    ) -> std::cmp::Ordering {
        if !self.is_big() && !rhs.is_big() {
            return self.cmp_content(rhs, self_big);
        }
        let a = self.to_bigval(self_big);
        let b = rhs.to_bigval(rhs_big);
        a.cmp_val(&b)
    }

    pub fn to_string_value(self, big: &BigArena) -> String {
        match self.as_small_int() {
            Some(v) => v.to_string(),
            None => match self.as_small_rat() {
                Some((n, d)) => format!("{}/{}", n, d),
                None => big.with(self.big_id().unwrap(), |v| v.to_string_value()),
            },
        }
    }
}

/// Reduces a signed 64-bit integer modulo an arbitrary 64-bit modulus.
///
/// Unlike `v.rem_euclid(m as i64)`, this is correct when `m > i64::MAX`
/// (e.g. FLINT-style 64-bit moduli with the top bit set).
#[inline]
pub fn reduce_i64_mod(v: i64, m: u64) -> u64 {
    let r = (v.unsigned_abs() as u128) % (m as u128);
    if v < 0 && r != 0 {
        (m as u128 - r) as u64
    } else {
        r as u64
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

/// Stein binary GCD of two `u64` magnitudes (`gcd(0, b) == b`).
///
/// This is the tightest form of the content scan: no division, no allocation.
/// Callers fold it over a coefficient vector and abort as soon as it reaches
/// one, which is the coprime case.
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    loop {
        b >>= b.trailing_zeros();
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        b -= a;
        if b == 0 {
            return a << shift;
        }
    }
}

#[inline(always)]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}
