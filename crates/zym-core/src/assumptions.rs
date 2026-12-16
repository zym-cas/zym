//! Mathematical assumptions and a conservative three-valued query engine.
//!
//! * [`Assumptions`] packs `REAL`/`COMPLEX`/`INTEGER`/... bits into a `u32`.
//!   The bits are stored in the upper part of [`SymbolData`](crate::SymbolData)
//!   attributes (see `SymbolAttributes::ASSUMPTION_SHIFT`), which keeps the
//!   five existing symmetry bits untouched.
//! * [`Arena::ask`] answers a [`Predicate`] with [`Tri::True`], [`Tri::False`]
//!   or [`Tri::Unknown`]. The propagation is deliberately conservative:
//!   `Unknown` is never conflated with `True`.
//! * All traversals use an explicit heap stack.

use std::collections::HashMap;

use crate::arena::{Arena, RegionKind};
use crate::coeff::Coeff8;
use crate::node::{ConstId, ExprId, ExtKind, FunKind, Op};
use crate::symbol::SymbolId;

/// Mathematical assumptions recorded on a symbol.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Assumptions(pub u32);

impl Assumptions {
    pub const NONE: Self = Self(0);
    pub const REAL: Self = Self(1 << 0);
    pub const COMPLEX: Self = Self(1 << 1);
    pub const INTEGER: Self = Self(1 << 2);
    pub const RATIONAL: Self = Self(1 << 3);
    pub const POSITIVE: Self = Self(1 << 4);
    pub const NONNEGATIVE: Self = Self(1 << 5);
    pub const NEGATIVE: Self = Self(1 << 6);
    pub const NONPOSITIVE: Self = Self(1 << 7);
    pub const NONZERO: Self = Self(1 << 8);
    pub const FINITE: Self = Self(1 << 9);
    pub const EVEN: Self = Self(1 << 10);
    pub const ODD: Self = Self(1 << 11);
    /// Explicit `zero=True` (SymPy distinguishes it from merely `nonnegative`
    /// and `nonpositive`).
    pub const ZERO: Self = Self(1 << 12);

    /// Union of every representable assumption bit.
    pub const ALL: Self = Self((1 << 13) - 1);

    #[inline(always)]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[inline(always)]
    pub const fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }

    /// Implication closure plus contradiction detection.
    ///
    /// Returns the closed set, or an [`AssumptionError`] when the request is
    /// contradictory (for example `POSITIVE | NEGATIVE` or `EVEN | ODD`).
    pub fn closed(self) -> Result<Self, AssumptionError> {
        let raw = Self(self.0 & Self::ALL.0);
        let mut a = raw.0;
        // Implications are iterated to a fixed point; the longest chain
        // (ODD -> INTEGER -> RATIONAL -> REAL -> COMPLEX) is four steps.
        loop {
            let before = a;
            if a & Self::POSITIVE.0 != 0 {
                a |= Self::NONNEGATIVE.0 | Self::NONZERO.0 | Self::REAL.0 | Self::FINITE.0;
            }
            if a & Self::NEGATIVE.0 != 0 {
                a |= Self::NONPOSITIVE.0 | Self::NONZERO.0 | Self::REAL.0 | Self::FINITE.0;
            }
            if a & Self::ZERO.0 != 0 {
                a |= Self::NONNEGATIVE.0
                    | Self::NONPOSITIVE.0
                    | Self::INTEGER.0
                    | Self::RATIONAL.0
                    | Self::REAL.0
                    | Self::FINITE.0
                    | Self::EVEN.0;
            }
            if a & (Self::EVEN.0 | Self::ODD.0) != 0 {
                a |= Self::INTEGER.0;
            }
            if a & Self::INTEGER.0 != 0 {
                a |= Self::RATIONAL.0 | Self::REAL.0 | Self::FINITE.0;
            }
            if a & Self::RATIONAL.0 != 0 {
                a |= Self::REAL.0 | Self::FINITE.0;
            }
            if a & (Self::REAL.0 | Self::NONNEGATIVE.0 | Self::NONPOSITIVE.0) != 0 {
                a |= Self::COMPLEX.0 | Self::FINITE.0;
            }
            if a == before {
                break;
            }
        }
        let closed = Self(a);

        let positive = closed.contains(Self::POSITIVE);
        let negative = closed.contains(Self::NEGATIVE);
        let nonneg = closed.contains(Self::NONNEGATIVE);
        let nonpos = closed.contains(Self::NONPOSITIVE);
        let nonzero = closed.contains(Self::NONZERO);
        if positive && negative {
            return Err(AssumptionError::PositiveAndNegative);
        }
        if positive && nonpos {
            return Err(AssumptionError::PositiveAndNonPositive);
        }
        if negative && nonneg {
            return Err(AssumptionError::NegativeAndNonNegative);
        }
        if closed.contains(Self::ZERO) && nonzero {
            return Err(AssumptionError::ZeroAndNonZero);
        }
        if nonzero && nonneg && nonpos {
            return Err(AssumptionError::NonZeroAndBothNonSigns);
        }
        if closed.contains(Self::EVEN) && closed.contains(Self::ODD) {
            return Err(AssumptionError::EvenAndOdd);
        }
        Ok(closed)
    }
}

impl std::ops::BitOr for Assumptions {
    type Output = Self;
    #[inline(always)]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for Assumptions {
    #[inline(always)]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl std::fmt::Debug for Assumptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const NAMES: [(&str, u32); 13] = [
            ("real", Assumptions::REAL.0),
            ("complex", Assumptions::COMPLEX.0),
            ("integer", Assumptions::INTEGER.0),
            ("rational", Assumptions::RATIONAL.0),
            ("positive", Assumptions::POSITIVE.0),
            ("nonnegative", Assumptions::NONNEGATIVE.0),
            ("negative", Assumptions::NEGATIVE.0),
            ("nonpositive", Assumptions::NONPOSITIVE.0),
            ("nonzero", Assumptions::NONZERO.0),
            ("finite", Assumptions::FINITE.0),
            ("even", Assumptions::EVEN.0),
            ("odd", Assumptions::ODD.0),
            ("zero", Assumptions::ZERO.0),
        ];
        let mut first = true;
        for (name, bit) in NAMES {
            if self.0 & bit != 0 {
                if !first {
                    f.write_str(" | ")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// Contradiction detected while closing an assumption set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssumptionError {
    PositiveAndNegative,
    PositiveAndNonPositive,
    NegativeAndNonNegative,
    NonZeroAndBothNonSigns,
    EvenAndOdd,
    ZeroAndNonZero,
}

impl std::fmt::Display for AssumptionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            Self::PositiveAndNegative => "positive and negative are contradictory",
            Self::PositiveAndNonPositive => "positive and nonpositive are contradictory",
            Self::NegativeAndNonNegative => "negative and nonnegative are contradictory",
            Self::NonZeroAndBothNonSigns => {
                "nonzero with both nonnegative and nonpositive implies zero"
            }
            Self::EvenAndOdd => "even and odd are contradictory",
            Self::ZeroAndNonZero => "zero and nonzero are contradictory",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for AssumptionError {}

/// Predicate accepted by [`Arena::ask`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Predicate {
    Real = 0,
    Complex = 1,
    Integer = 2,
    Rational = 3,
    Positive = 4,
    NonNegative = 5,
    Negative = 6,
    NonPositive = 7,
    NonZero = 8,
    Finite = 9,
    Even = 10,
    Odd = 11,
    Zero = 12,
}

impl Predicate {
    pub const ALL: [Predicate; 13] = [
        Self::Real,
        Self::Complex,
        Self::Integer,
        Self::Rational,
        Self::Positive,
        Self::NonNegative,
        Self::Negative,
        Self::NonPositive,
        Self::NonZero,
        Self::Finite,
        Self::Even,
        Self::Odd,
        Self::Zero,
    ];

    #[inline(always)]
    pub const fn bit(self) -> u16 {
        1 << (self as u16)
    }

    #[inline(always)]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Complex => "complex",
            Self::Integer => "integer",
            Self::Rational => "rational",
            Self::Positive => "positive",
            Self::NonNegative => "nonnegative",
            Self::Negative => "negative",
            Self::NonPositive => "nonpositive",
            Self::NonZero => "nonzero",
            Self::Finite => "finite",
            Self::Even => "even",
            Self::Odd => "odd",
            Self::Zero => "zero",
        }
    }
}

/// Three-valued truth value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tri {
    True,
    False,
    Unknown,
}

impl Tri {
    #[inline(always)]
    pub const fn is_true(self) -> bool {
        matches!(self, Self::True)
    }

    #[inline(always)]
    pub const fn is_false(self) -> bool {
        matches!(self, Self::False)
    }

    #[inline(always)]
    pub const fn is_unknown(self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// SymPy-style `not`: `Unknown` stays `Unknown`.
    #[inline(always)]
    pub const fn not(self) -> Self {
        match self {
            Self::True => Self::False,
            Self::False => Self::True,
            Self::Unknown => Self::Unknown,
        }
    }

    #[inline(always)]
    pub const fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::False, _) | (_, Self::False) => Self::False,
            (Self::True, Self::True) => Self::True,
            _ => Self::Unknown,
        }
    }

    #[inline(always)]
    pub const fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::True, _) | (_, Self::True) => Self::True,
            (Self::False, Self::False) => Self::False,
            _ => Self::Unknown,
        }
    }
}

/// Known-true and known-false predicate masks for one node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Facts {
    pub(crate) yes: u16,
    pub(crate) no: u16,
}

impl Facts {
    #[inline(always)]
    fn set_true(&mut self, p: Predicate) {
        self.yes |= p.bit();
        self.no &= !p.bit();
    }

    #[inline(always)]
    fn set_false(&mut self, p: Predicate) {
        self.no |= p.bit();
        self.yes &= !p.bit();
    }

    #[inline(always)]
    fn is_true(&self, p: Predicate) -> bool {
        self.yes & p.bit() != 0
    }

    #[inline(always)]
    fn is_false(&self, p: Predicate) -> bool {
        self.no & p.bit() != 0
    }

    /// A number atom: real, complex and finite.
    fn number_atom() -> Self {
        let mut f = Self::default();
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
        f.set_true(Predicate::Finite);
        f
    }

    fn from_assumptions(a: Assumptions) -> Self {
        // Assumption and predicate bits share the same numbering (including
        // the new `ZERO` bit).
        let mut f = Self {
            yes: (a.0 & Assumptions::ALL.0) as u16,
            no: 0,
        };
        if a.contains(Assumptions::ZERO) {
            f.set_false(Predicate::NonZero);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::Odd);
        }
        // SymPy exposes the complementary negations directly on assumptions
        // (`Symbol("x", positive=True).is_negative is False`), so record them.
        if a.contains(Assumptions::POSITIVE) {
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonPositive);
            f.set_false(Predicate::Zero);
        }
        if a.contains(Assumptions::NEGATIVE) {
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::NonNegative);
            f.set_false(Predicate::Zero);
        }
        if a.contains(Assumptions::NONNEGATIVE) {
            f.set_false(Predicate::Negative);
        }
        if a.contains(Assumptions::NONPOSITIVE) {
            f.set_false(Predicate::Positive);
        }
        if a.contains(Assumptions::NONZERO) {
            f.set_false(Predicate::Zero);
        }
        if a.contains(Assumptions::EVEN) {
            f.set_false(Predicate::Odd);
        }
        if a.contains(Assumptions::ODD) {
            f.set_false(Predicate::Even);
        }
        f
    }
}

fn facts_zero() -> Facts {
    let mut f = Facts::number_atom();
    f.set_true(Predicate::Zero);
    f.set_true(Predicate::Integer);
    f.set_true(Predicate::Rational);
    f.set_true(Predicate::NonNegative);
    f.set_true(Predicate::NonPositive);
    f.set_true(Predicate::Even);
    f.set_false(Predicate::NonZero);
    f.set_false(Predicate::Positive);
    f.set_false(Predicate::Negative);
    f.set_false(Predicate::Odd);
    f
}

fn facts_one() -> Facts {
    let mut f = Facts::number_atom();
    f.set_true(Predicate::Integer);
    f.set_true(Predicate::Rational);
    f.set_true(Predicate::Positive);
    f.set_true(Predicate::NonNegative);
    f.set_true(Predicate::NonZero);
    f.set_true(Predicate::Odd);
    f.set_false(Predicate::Negative);
    f.set_false(Predicate::NonPositive);
    f.set_false(Predicate::Even);
    f
}

/// Facts of an exact integer coefficient.
fn facts_int(arena: &Arena, c: Coeff8) -> Facts {
    let mut f = Facts::number_atom();
    f.set_true(Predicate::Integer);
    f.set_true(Predicate::Rational);
    let (positive, negative, is_zero) = match c.as_small_int() {
        Some(v) => (v > 0, v < 0, v == 0),
        None => {
            let big = arena.big_of_coeff(c);
            (c.is_positive(big), c.is_negative(big), false)
        }
    };
    if is_zero {
        return facts_zero();
    }
    if positive {
        f.set_true(Predicate::Positive);
        f.set_true(Predicate::NonNegative);
        f.set_true(Predicate::NonZero);
        f.set_false(Predicate::Negative);
        f.set_false(Predicate::NonPositive);
    } else if negative {
        f.set_true(Predicate::Negative);
        f.set_true(Predicate::NonPositive);
        f.set_true(Predicate::NonZero);
        f.set_false(Predicate::Positive);
        f.set_false(Predicate::NonNegative);
    } else {
        // A big integer with an unknown sign cannot happen (coefficients are
        // always signed), but stay conservative if it does.
        f.set_true(Predicate::NonZero);
    }
    if let Some(v) = c.as_small_int() {
        if v % 2 == 0 {
            f.set_true(Predicate::Even);
            f.set_false(Predicate::Odd);
        } else {
            f.set_true(Predicate::Odd);
            f.set_false(Predicate::Even);
        }
    }
    f
}

/// Facts of an exact rational coefficient (`Rat` leaves are non-integers).
fn facts_rat(arena: &Arena, c: Coeff8) -> Facts {
    let mut f = Facts::number_atom();
    f.set_true(Predicate::Rational);
    f.set_true(Predicate::NonZero);
    f.set_false(Predicate::Integer);
    f.set_false(Predicate::Even);
    f.set_false(Predicate::Odd);
    let big = arena.big_of_coeff(c);
    if c.is_positive(big) {
        f.set_true(Predicate::Positive);
        f.set_true(Predicate::NonNegative);
        f.set_false(Predicate::Negative);
        f.set_false(Predicate::NonPositive);
    } else if c.is_negative(big) {
        f.set_true(Predicate::Negative);
        f.set_true(Predicate::NonPositive);
        f.set_false(Predicate::Positive);
        f.set_false(Predicate::NonNegative);
    }
    f
}

fn facts_const(id: ConstId) -> Facts {
    match id {
        ConstId::Pi
        | ConstId::E
        | ConstId::EulerGamma
        | ConstId::Catalan
        | ConstId::GoldenRatio => {
            let mut f = Facts::number_atom();
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_true(Predicate::NonZero);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonPositive);
            // SymPy: `pi.is_integer is False and pi.is_rational is False`.
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_false(Predicate::Even);
            f.set_false(Predicate::Odd);
            f
        }
        ConstId::I => {
            let mut f = Facts::default();
            f.set_true(Predicate::Complex);
            f.set_true(Predicate::Finite);
            f.set_true(Predicate::NonZero);
            f.set_false(Predicate::Real);
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonNegative);
            f.set_false(Predicate::NonPositive);
            f.set_false(Predicate::Even);
            f.set_false(Predicate::Odd);
            f
        }
        ConstId::Infinity => {
            let mut f = Facts::default();
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_true(Predicate::NonZero);
            f.set_false(Predicate::Finite);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonPositive);
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_false(Predicate::Even);
            f.set_false(Predicate::Odd);
            f
        }
        ConstId::NegInfinity => {
            let mut f = Facts::default();
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
            f.set_true(Predicate::NonZero);
            f.set_false(Predicate::Finite);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::NonNegative);
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_false(Predicate::Even);
            f.set_false(Predicate::Odd);
            f
        }
        ConstId::NaN => {
            let mut f = Facts::default();
            f.set_false(Predicate::Finite);
            f
        }
        ConstId::Zoo => {
            let mut f = Facts::default();
            f.set_false(Predicate::Finite);
            f.set_false(Predicate::Real);
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_true(Predicate::NonZero);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonNegative);
            f.set_false(Predicate::NonPositive);
            f
        }
    }
}

fn facts_float(v: f64) -> Facts {
    // A float literal is a real value, but whether it happens to equal an
    // integer/rational is representation dependent (Float(2.0) is integral),
    // so those predicates stay Unknown.
    let mut f = Facts::number_atom();
    if v.is_nan() {
        let mut f = Facts::default();
        f.set_false(Predicate::Finite);
        return f;
    }
    if !v.is_finite() {
        f.set_false(Predicate::Finite);
        f.set_true(Predicate::NonZero);
        if v == f64::INFINITY {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
        } else {
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
        }
        return f;
    }
    if v == 0.0 {
        f.set_true(Predicate::NonNegative);
        f.set_true(Predicate::NonPositive);
        f.set_false(Predicate::NonZero);
        f.set_false(Predicate::Positive);
        f.set_false(Predicate::Negative);
        // SymPy: `Float(0.0).is_integer is True`.
        f.set_true(Predicate::Integer);
        f.set_true(Predicate::Rational);
        f.set_true(Predicate::Even);
        f.set_false(Predicate::Odd);
    } else {
        f.set_true(Predicate::NonZero);
        if v > 0.0 {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonPositive);
        } else {
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::NonNegative);
        }
        // SymPy: `Float(1.5).is_integer is False`, while an integral
        // non-zero float (`Float(3.0)`) is deliberately Unknown because the
        // binary representation is not an exact integer statement.
        if v.fract() != 0.0 {
            f.set_false(Predicate::Integer);
            f.set_false(Predicate::Rational);
            f.set_false(Predicate::Even);
            f.set_false(Predicate::Odd);
        }
    }
    f
}

fn facts_bigfloat(bf: &crate::mp::BigFloat) -> Facts {
    use crate::mp::BigFloatVal;
    let mut f = Facts::number_atom();
    match &bf.val {
        BigFloatVal::Zero => {
            f.set_true(Predicate::NonNegative);
            f.set_true(Predicate::NonPositive);
            f.set_false(Predicate::NonZero);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::Negative);
            // SymPy: `Float(0, 50).is_integer is True`.
            f.set_true(Predicate::Integer);
            f.set_true(Predicate::Rational);
            f.set_true(Predicate::Even);
            f.set_false(Predicate::Odd);
        }
        BigFloatVal::Finite { neg: false, .. } => {
            if bf.is_integer() {
                // SymPy leaves integral non-zero floats Unknown.
            } else {
                f.set_false(Predicate::Integer);
                f.set_false(Predicate::Rational);
                f.set_false(Predicate::Even);
                f.set_false(Predicate::Odd);
            }
            f.set_true(Predicate::NonZero);
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_false(Predicate::Negative);
            f.set_false(Predicate::NonPositive);
        }
        BigFloatVal::Finite { neg: true, .. } => {
            if bf.is_integer() {
                // SymPy leaves integral non-zero floats Unknown.
            } else {
                f.set_false(Predicate::Integer);
                f.set_false(Predicate::Rational);
                f.set_false(Predicate::Even);
                f.set_false(Predicate::Odd);
            }
            f.set_true(Predicate::NonZero);
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
            f.set_false(Predicate::Positive);
            f.set_false(Predicate::NonNegative);
        }
        BigFloatVal::Inf => {
            f.set_false(Predicate::Finite);
            f.set_true(Predicate::NonZero);
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
        }
        BigFloatVal::NegInf => {
            f.set_false(Predicate::Finite);
            f.set_true(Predicate::NonZero);
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
        }
        BigFloatVal::NaN => return Facts::default(),
    }
    f
}

fn facts_add(children: &[Facts]) -> Facts {
    if children.is_empty() {
        return facts_zero();
    }
    let mut f = Facts::default();
    let all = |p: Predicate| children.iter().all(|c| c.is_true(p));
    let any = |p: Predicate| children.iter().any(|c| c.is_true(p));
    let any_false = |p: Predicate| children.iter().any(|c| c.is_false(p));

    if all(Predicate::Real) {
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
    } else if any_false(Predicate::Complex) {
        f.set_false(Predicate::Real);
        f.set_false(Predicate::Complex);
    }
    if all(Predicate::Integer) {
        f.set_true(Predicate::Integer);
        f.set_true(Predicate::Rational);
    } else if any_false(Predicate::Integer) && all(Predicate::Real) {
        // A non-real term makes integrality merely unknown in SymPy
        // (`R1 + I*w`), while a sum of real non-integers is non-integral.
        f.set_false(Predicate::Integer);
    }
    if all(Predicate::Rational) {
        f.set_true(Predicate::Rational);
    } else if any_false(Predicate::Rational) && all(Predicate::Real) {
        f.set_false(Predicate::Rational);
    }
    if all(Predicate::Finite) {
        f.set_true(Predicate::Finite);
    } else if any_false(Predicate::Finite) {
        f.set_false(Predicate::Finite);
    }
    if all(Predicate::NonNegative) {
        f.set_true(Predicate::NonNegative);
        f.set_false(Predicate::Negative);
        if any(Predicate::Positive) {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonZero);
        }
    }
    if all(Predicate::NonPositive) {
        f.set_true(Predicate::NonPositive);
        f.set_false(Predicate::Positive);
        if any(Predicate::Negative) {
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonZero);
        }
    }
    if all(Predicate::Integer) {
        let mut known = true;
        let mut odd = 0usize;
        for c in children {
            if c.is_true(Predicate::Even) {
                // contributes 0 mod 2
            } else if c.is_true(Predicate::Odd) {
                odd += 1;
            } else {
                known = false;
                break;
            }
        }
        if known {
            if odd % 2 == 0 {
                f.set_true(Predicate::Even);
                f.set_false(Predicate::Odd);
            } else {
                f.set_true(Predicate::Odd);
                f.set_false(Predicate::Even);
            }
        }
    }
    f
}

fn facts_mul(children: &[Facts]) -> Facts {
    if children.is_empty() {
        return facts_one();
    }
    let mut f = Facts::default();
    let all = |p: Predicate| children.iter().all(|c| c.is_true(p));
    let any = |p: Predicate| children.iter().any(|c| c.is_true(p));
    let any_false = |p: Predicate| children.iter().any(|c| c.is_false(p));

    if all(Predicate::Complex) {
        f.set_true(Predicate::Complex);
    } else if any_false(Predicate::Complex) {
        f.set_false(Predicate::Complex);
    }
    if all(Predicate::Real) {
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
    } else if all(Predicate::Complex) {
        // A single non-real factor times real factors stays non-real.
        let nonreal: Vec<&Facts> = children
            .iter()
            .filter(|c| c.is_false(Predicate::Real))
            .collect();
        if nonreal.len() == 1
            && children
                .iter()
                .filter(|c| !std::ptr::eq(*c, nonreal[0]))
                .all(|c| c.is_true(Predicate::Real))
        {
            f.set_false(Predicate::Real);
        }
    }
    if all(Predicate::Integer) {
        f.set_true(Predicate::Integer);
        f.set_true(Predicate::Rational);
    } else if any_false(Predicate::Integer) && all(Predicate::Real) {
        f.set_false(Predicate::Integer);
    }
    if all(Predicate::Rational) {
        f.set_true(Predicate::Rational);
    }
    if all(Predicate::Finite) {
        f.set_true(Predicate::Finite);
    } else if any_false(Predicate::Finite) {
        f.set_false(Predicate::Finite);
    }
    if all(Predicate::NonZero) {
        f.set_true(Predicate::NonZero);
    }
    if any_false(Predicate::NonZero) {
        f.set_false(Predicate::NonZero);
        f.set_false(Predicate::Positive);
        f.set_false(Predicate::Negative);
        return f;
    }

    let n = children.len();
    let pos = children
        .iter()
        .filter(|c| c.is_true(Predicate::Positive))
        .count();
    let neg = children
        .iter()
        .filter(|c| c.is_true(Predicate::Negative))
        .count();
    let nonneg = children
        .iter()
        .filter(|c| c.is_true(Predicate::NonNegative))
        .count();
    let nonpos = children
        .iter()
        .filter(|c| c.is_true(Predicate::NonPositive))
        .count();

    if pos == n {
        f.set_true(Predicate::Positive);
        f.set_true(Predicate::NonNegative);
        f.set_true(Predicate::NonZero);
    } else if pos + neg == n {
        if neg % 2 == 0 {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_true(Predicate::NonZero);
        } else {
            f.set_true(Predicate::Negative);
            f.set_true(Predicate::NonPositive);
            f.set_true(Predicate::NonZero);
        }
    } else if nonneg == n {
        f.set_true(Predicate::NonNegative);
        if any(Predicate::Positive) && all(Predicate::NonZero) {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonZero);
        }
    } else if nonpos == n {
        if neg % 2 == 0 {
            f.set_true(Predicate::NonNegative);
        } else {
            f.set_true(Predicate::NonPositive);
            if pos + neg == n {
                f.set_true(Predicate::Negative);
            }
        }
    } else {
        // Mixed definite signs with a nonnegative/nonpositive rest. The
        // canonical case is `-x^2` with real `x`: one negative factor times a
        // nonnegative one is nonpositive (never positive), even though it is
        // not provably negative because `x^2` may be zero.
        let known_nonneg =
            |c: &Facts| c.is_true(Predicate::NonNegative) || c.is_true(Predicate::Negative);
        let known_nonpos =
            |c: &Facts| c.is_true(Predicate::NonPositive) || c.is_true(Predicate::Positive);
        let sign = if neg > 0 && children.iter().all(known_nonneg) {
            Some(neg % 2 == 0)
        } else if pos > 0 && children.iter().all(known_nonpos) {
            Some(pos % 2 == 0)
        } else {
            None
        };
        match sign {
            // Even number of definite negatives (or positives) over a
            // nonnegative (nonpositive) rest: the product is nonnegative.
            Some(true) => {
                f.set_true(Predicate::NonNegative);
                f.set_false(Predicate::Negative);
                if all(Predicate::NonZero) {
                    f.set_true(Predicate::Positive);
                    f.set_true(Predicate::NonZero);
                    f.set_false(Predicate::NonPositive);
                }
            }
            // Odd count: the product is nonpositive, and `Positive` is
            // definitely false (it may still be zero).
            Some(false) => {
                f.set_true(Predicate::NonPositive);
                f.set_false(Predicate::Positive);
                if all(Predicate::NonZero) {
                    f.set_true(Predicate::Negative);
                    f.set_true(Predicate::NonZero);
                    f.set_false(Predicate::NonNegative);
                }
            }
            None => {}
        }
    }

    if all(Predicate::Odd) {
        f.set_true(Predicate::Odd);
        f.set_false(Predicate::Even);
    } else if all(Predicate::Integer) && any(Predicate::Even) {
        f.set_true(Predicate::Even);
        f.set_false(Predicate::Odd);
    }
    f
}

/// Whether `id` is definitely `I` times a non-zero real expression.
fn is_pure_imaginary(arena: &Arena, id: ExprId, memo: &HashMap<ExprId, Facts>) -> bool {
    if arena.const_id(id) == Some(ConstId::I) {
        return true;
    }
    if arena.op(id) != Op::Mul {
        return false;
    }
    let children = arena.children_of(id);
    let Some(i_pos) = children
        .iter()
        .position(|&c| arena.const_id(c) == Some(ConstId::I))
    else {
        return false;
    };
    let mut has_real = false;
    for (index, &c) in children.iter().enumerate() {
        if index == i_pos {
            continue;
        }
        let Some(facts) = memo.get(&c) else {
            return false;
        };
        if !facts.is_true(Predicate::Real) {
            return false;
        }
        has_real = true;
    }
    has_real
        && memo
            .get(&id)
            .map(|f| f.is_true(Predicate::NonZero))
            .unwrap_or(false)
}

/// A sum `real + I*imag` with a definitely non-zero imaginary part is
/// definitely non-real and non-zero.
fn add_definite_complex(arena: &Arena, id: ExprId, memo: &HashMap<ExprId, Facts>, f: &mut Facts) {
    let mut saw_imag = false;
    for &child in arena.children_of(id) {
        let Some(facts) = memo.get(&child) else {
            return;
        };
        if facts.is_true(Predicate::Real) {
            continue;
        }
        if is_pure_imaginary(arena, child, memo) {
            saw_imag = true;
            continue;
        }
        return;
    }
    if !saw_imag {
        return;
    }
    let all_finite = arena.children_of(id).iter().all(|c| {
        memo.get(c)
            .map(|x| x.is_true(Predicate::Finite))
            .unwrap_or(false)
    });
    f.set_true(Predicate::Complex);
    f.set_false(Predicate::Real);
    f.set_true(Predicate::NonZero);
    if all_finite {
        f.set_true(Predicate::Finite);
    }
}

/// Facts for a circuit-parallel node from its branch facts.
fn facts_parallel(arena: &Arena, id: ExprId, memo: &HashMap<ExprId, Facts>) -> Facts {
    let mut f = Facts::default();
    let children = arena.children_of(id);
    if children.is_empty() {
        return f;
    }
    let facts: Vec<Facts> = children
        .iter()
        .filter_map(|c| memo.get(c).copied())
        .collect();
    if facts.len() != children.len() {
        return f;
    }
    let all = |p: Predicate| facts.iter().all(|c| c.is_true(p));
    let finite = all(Predicate::Finite);
    if finite && all(Predicate::Positive) {
        f.set_true(Predicate::Positive);
        f.set_true(Predicate::NonNegative);
        f.set_true(Predicate::NonZero);
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
        f.set_true(Predicate::Finite);
    } else if finite && all(Predicate::Negative) {
        f.set_true(Predicate::Negative);
        f.set_true(Predicate::NonPositive);
        f.set_true(Predicate::NonZero);
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
        f.set_true(Predicate::Finite);
    }
    f
}

/// Facts for user-defined functions `re`, `im`, `arg`, `conjugate`.
fn facts_custom(arena: &Arena, id: ExprId, arg: Facts) -> Facts {
    let Some(sym) = arena.fun_custom_symbol(id) else {
        return Facts::default();
    };
    let name = arena.symbols.name(sym);
    let mut f = Facts::default();
    match name {
        "re" | "im" | "arg" => {
            // Real/complex parts and the argument are always real (possibly
            // an extended real); finiteness needs a finite input.
            f.set_true(Predicate::Real);
            f.set_true(Predicate::Complex);
            if arg.is_true(Predicate::Finite) {
                f.set_true(Predicate::Finite);
            }
        }
        "conjugate" | "conj" => {
            if arg.is_true(Predicate::Complex) {
                f.set_true(Predicate::Complex);
            }
            if arg.is_true(Predicate::Real) {
                f.set_true(Predicate::Real);
            }
            if arg.is_true(Predicate::Finite) {
                f.set_true(Predicate::Finite);
            }
        }
        _ => {}
    }
    f
}

/// Integer value of a `Zero`/`Int` leaf, if it fits in `i128`.
fn int_leaf(arena: &Arena, id: ExprId) -> Option<i128> {
    match arena.op(id) {
        Op::Zero => Some(0),
        Op::Int => {
            let c = arena.coeff_of(id)?;
            if let Some(v) = c.as_small_int() {
                Some(v as i128)
            } else {
                let big = arena.big_of_coeff(c);
                c.to_i64(big).map(|v| v as i128)
            }
        }
        _ => None,
    }
}

fn facts_pow(arena: &Arena, exp: ExprId, bf: Facts, ef: Facts) -> Facts {
    let mut f = Facts::default();
    let exponent = int_leaf(arena, exp);

    if exponent == Some(0) {
        return facts_one();
    }

    if bf.is_true(Predicate::Complex) {
        f.set_true(Predicate::Complex);
    } else if bf.is_false(Predicate::Complex) {
        f.set_false(Predicate::Complex);
    }
    if bf.is_true(Predicate::Real) && ef.is_true(Predicate::Integer) {
        f.set_true(Predicate::Real);
    }
    let exponent_nonneg =
        ef.is_true(Predicate::NonNegative) || exponent.map(|k| k >= 0).unwrap_or(false);
    // A nonzero value stays nonzero under a nonnegative exponent; a negative
    // exponent is only safe when the base is finite (`1/oo = 0`).
    if bf.is_true(Predicate::NonZero)
        && (exponent_nonneg || (bf.is_true(Predicate::Finite) && ef.is_true(Predicate::Finite)))
    {
        f.set_true(Predicate::NonZero);
    }
    if bf.is_true(Predicate::Positive) && ef.is_true(Predicate::Real) {
        // `oo^(-1) = 0`, so positivity of the result needs either a finite
        // base or a nonnegative exponent.
        if bf.is_true(Predicate::Finite) || exponent_nonneg {
            f.set_true(Predicate::Positive);
            f.set_true(Predicate::NonNegative);
            f.set_true(Predicate::NonZero);
        }
        f.set_true(Predicate::Real);
        f.set_true(Predicate::Complex);
        if bf.is_true(Predicate::Finite) && ef.is_true(Predicate::Finite) {
            f.set_true(Predicate::Finite);
        }
    }
    if bf.is_true(Predicate::Finite) && ef.is_true(Predicate::Integer) {
        let safe_positive = exponent.map(|k| k > 0).unwrap_or(true);
        if safe_positive || bf.is_true(Predicate::NonZero) {
            f.set_true(Predicate::Finite);
        }
    }

    match exponent {
        Some(k) if k > 0 => {
            if bf.is_true(Predicate::Integer) {
                f.set_true(Predicate::Integer);
                f.set_true(Predicate::Rational);
            } else if bf.is_true(Predicate::Rational) {
                f.set_true(Predicate::Rational);
            }
            if k % 2 == 0 {
                if bf.is_true(Predicate::Real) {
                    f.set_true(Predicate::NonNegative);
                    f.set_true(Predicate::Real);
                    // An even power of a real value can never be negative,
                    // even when the base may be complex-adjacent (`-x^2`).
                    f.set_false(Predicate::Negative);
                    if bf.is_true(Predicate::NonZero) {
                        f.set_true(Predicate::Positive);
                        f.set_false(Predicate::NonPositive);
                    }
                }
            } else if bf.is_true(Predicate::Negative) {
                f.set_true(Predicate::Negative);
            }
            if bf.is_true(Predicate::Even) {
                f.set_true(Predicate::Even);
                f.set_false(Predicate::Odd);
            } else if bf.is_true(Predicate::Odd) && k % 2 == 1 {
                f.set_true(Predicate::Odd);
                f.set_false(Predicate::Even);
            }
        }
        Some(k) if k < 0 => {
            if bf.is_true(Predicate::Rational) {
                f.set_true(Predicate::Rational);
            }
            if k % 2 == 0 && bf.is_true(Predicate::Real) && bf.is_true(Predicate::NonZero) {
                f.set_true(Predicate::Positive);
            }
            if k % 2 != 0 && bf.is_true(Predicate::Negative) {
                f.set_true(Predicate::Negative);
            }
        }
        _ => {
            // Symbolic exponent.
            if ef.is_true(Predicate::Integer) {
                if bf.is_true(Predicate::Integer) && ef.is_true(Predicate::NonNegative) {
                    f.set_true(Predicate::Integer);
                    f.set_true(Predicate::Rational);
                } else if bf.is_true(Predicate::Rational) {
                    f.set_true(Predicate::Rational);
                }
            }
            if ef.is_true(Predicate::Even) && bf.is_true(Predicate::Real) {
                f.set_true(Predicate::NonNegative);
                if bf.is_true(Predicate::NonZero) {
                    f.set_true(Predicate::Positive);
                }
            }
            if ef.is_true(Predicate::Odd) {
                if bf.is_true(Predicate::Positive) {
                    f.set_true(Predicate::Positive);
                } else if bf.is_true(Predicate::Negative) {
                    f.set_true(Predicate::Negative);
                }
            }
            if ef.is_true(Predicate::NonNegative) && bf.is_true(Predicate::NonNegative) {
                f.set_true(Predicate::NonNegative);
            }
        }
    }
    f
}

fn facts_fun(arena: &Arena, id: ExprId, arg: Facts) -> Facts {
    let Some(kind) = arena.fun_kind(id) else {
        return Facts::default();
    };
    let mut f = Facts::default();
    let real_arg = arg.is_true(Predicate::Real);
    let finite_arg = arg.is_true(Predicate::Finite);
    match kind {
        FunKind::Sin | FunKind::Cos => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            }
        }
        FunKind::Tan | FunKind::Cot | FunKind::Sec | FunKind::Csc => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
            }
        }
        FunKind::Sinh | FunKind::Tanh => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            }
        }
        FunKind::Cosh => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                f.set_true(Predicate::Positive);
                f.set_true(Predicate::NonNegative);
                f.set_true(Predicate::NonZero);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            }
        }
        FunKind::Exp => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Positive);
                f.set_true(Predicate::NonNegative);
                f.set_true(Predicate::NonZero);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            } else if arg.is_true(Predicate::Complex) {
                f.set_true(Predicate::Complex);
                f.set_true(Predicate::NonZero);
            }
        }
        FunKind::Log => {
            if arg.is_true(Predicate::Positive) {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            } else if arg.is_true(Predicate::Complex) {
                f.set_true(Predicate::Complex);
            }
        }
        FunKind::Sqrt => {
            if arg.is_true(Predicate::NonNegative) {
                f.set_true(Predicate::NonNegative);
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
                if arg.is_true(Predicate::Positive) {
                    f.set_true(Predicate::Positive);
                }
            } else if arg.is_true(Predicate::Negative) {
                f.set_true(Predicate::Complex);
                f.set_false(Predicate::Real);
            } else if arg.is_true(Predicate::Complex) {
                f.set_true(Predicate::Complex);
            }
        }
        FunKind::Abs => {
            f.set_true(Predicate::Real);
            f.set_true(Predicate::Complex);
            f.set_true(Predicate::NonNegative);
            f.set_false(Predicate::Negative);
            if arg.is_true(Predicate::NonZero) {
                f.set_true(Predicate::Positive);
            }
            if finite_arg {
                f.set_true(Predicate::Finite);
            }
        }
        FunKind::Asin => {
            if real_arg {
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            }
        }
        FunKind::Atan => {
            if real_arg {
                f.set_true(Predicate::Real);
                f.set_true(Predicate::Complex);
                if finite_arg {
                    f.set_true(Predicate::Finite);
                }
            }
        }
    }
    f
}

fn facts_ext(
    arena: &Arena,
    id: ExprId,
    ext: crate::node::ExtNode,
    memo: &HashMap<ExprId, Facts>,
) -> Facts {
    match ext.kind {
        ExtKind::Const => match ConstId::from_u16(ext.sub) {
            Some(c) => facts_const(c),
            None => Facts::default(),
        },
        ExtKind::Float => facts_float(f64::from_bits(ext.aux_u64())),
        ExtKind::BigFloat => match arena.bigfloat_of(id) {
            Some(bf) => facts_bigfloat(bf),
            None => Facts::default(),
        },
        ExtKind::Complex => {
            let mut f = Facts::default();
            f.set_true(Predicate::Complex);
            let children = arena.children_of(id);
            if children.len() >= 2 {
                let re_finite = memo
                    .get(&children[0])
                    .map(|c| c.is_true(Predicate::Finite))
                    .unwrap_or(false);
                let im_finite = memo
                    .get(&children[1])
                    .map(|c| c.is_true(Predicate::Finite))
                    .unwrap_or(false);
                if re_finite && im_finite {
                    f.set_true(Predicate::Finite);
                }
                let im = children[1];
                let im_zero = if let Some(v) = arena.float_value(im) {
                    v == 0.0
                } else if let Some(c) = arena.coeff_of(im) {
                    let region = if im.is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    arena.coeff_is_zero(region, c)
                } else {
                    false
                };
                if im_zero {
                    f.set_true(Predicate::Real);
                } else {
                    f.set_false(Predicate::Real);
                }
            }
            f
        }
        ExtKind::Parallel => facts_parallel(arena, id, memo),
        ExtKind::Relation | ExtKind::Set | ExtKind::Logic | ExtKind::Order => {
            let mut f = Facts::default();
            for p in Predicate::ALL {
                f.set_false(p);
            }
            f
        }
        ExtKind::Special => {
            let mut f = Facts::default();
            f.set_true(Predicate::Complex);
            f
        }
        _ => Facts::default(),
    }
}

impl Arena {
    /// Registers a symbol with implication-closed mathematical assumptions.
    ///
    /// Panics when the requested set is contradictory; attributes are
    /// immutable after first registration.
    pub fn symbol_with_assumptions(&self, name: &str, assumptions: Assumptions) -> SymbolId {
        self.symbols.intern_with_assumptions(name, assumptions)
    }

    /// Assumptions recorded for a symbol (already implication-closed).
    #[inline]
    pub fn symbol_assumptions(&self, id: SymbolId) -> Assumptions {
        self.symbols.assumptions(id)
    }

    /// Conservative three-valued query.
    ///
    /// The subtree is traversed once with an explicit post-order stack; every
    /// node computes a pair of known-true/known-false predicate masks.
    pub fn ask(&self, expr: ExprId, pred: Predicate) -> Tri {
        let facts = self.facts_of_with(expr, None);
        if facts.is_true(pred) {
            Tri::True
        } else if facts.is_false(pred) {
            Tri::False
        } else {
            Tri::Unknown
        }
    }

    /// Conservative three-valued query with per-symbol assumption overrides.
    ///
    /// Overrides are merged with any assumptions already recorded on the
    /// symbol (falling back to the override alone if contradictory).
    pub fn ask_with(
        &self,
        expr: ExprId,
        pred: Predicate,
        overrides: &HashMap<SymbolId, Assumptions>,
    ) -> Tri {
        let facts = self.facts_of_with(expr, Some(overrides));
        if facts.is_true(pred) {
            Tri::True
        } else if facts.is_false(pred) {
            Tri::False
        } else {
            Tri::Unknown
        }
    }

    /// Full fact cache for a subtree.
    fn facts_of_with(
        &self,
        expr: ExprId,
        overrides: Option<&HashMap<SymbolId, Assumptions>>,
    ) -> Facts {
        let mut memo: HashMap<ExprId, Facts> = HashMap::new();
        let mut stack: Vec<(ExprId, usize)> = vec![(expr, 0)];
        while let Some(&(id, next)) = stack.last() {
            let children = self.children_of(id);
            if next < children.len() {
                stack.last_mut().expect("non-empty").1 += 1;
                let c = children[next];
                if c != id && !memo.contains_key(&c) {
                    stack.push((c, 0));
                }
                continue;
            }
            stack.pop();
            let facts = self.compute_facts(id, &memo, overrides);
            memo.insert(id, facts);
        }
        memo.get(&expr).copied().unwrap_or_default()
    }

    fn compute_facts(
        &self,
        id: ExprId,
        memo: &HashMap<ExprId, Facts>,
        overrides: Option<&HashMap<SymbolId, Assumptions>>,
    ) -> Facts {
        let node = self.node(id);
        match node.op() {
            Op::Zero => facts_zero(),
            Op::Int => {
                let c = self.coeff_of(id).expect("integer leaf");
                facts_int(self, c)
            }
            Op::Rat => {
                let c = self.coeff_of(id).expect("rational leaf");
                facts_rat(self, c)
            }
            Op::Sym => {
                let sym = SymbolId(node.payload);
                let base = self.symbols.assumptions(sym);
                let eff = match overrides.and_then(|m| m.get(&sym)) {
                    Some(&extra) => Assumptions(base.0 | extra.0).closed().unwrap_or(extra),
                    None => base,
                };
                Facts::from_assumptions(eff)
            }
            Op::Add => {
                let facts: Vec<Facts> = self
                    .children_of(id)
                    .iter()
                    .map(|c| memo.get(c).copied().unwrap_or_default())
                    .collect();
                let mut out = facts_add(&facts);
                add_definite_complex(self, id, memo, &mut out);
                out
            }
            Op::Mul => {
                let facts: Vec<Facts> = self
                    .children_of(id)
                    .iter()
                    .map(|c| memo.get(c).copied().unwrap_or_default())
                    .collect();
                facts_mul(&facts)
            }
            Op::Pow => {
                let ch = self.children_of(id);
                if ch.len() != 2 {
                    return Facts::default();
                }
                let bf = memo.get(&ch[0]).copied().unwrap_or_default();
                let ef = memo.get(&ch[1]).copied().unwrap_or_default();
                facts_pow(self, ch[1], bf, ef)
            }
            Op::Fun => {
                let ch = self.children_of(id);
                let arg = ch
                    .first()
                    .and_then(|c| memo.get(c).copied())
                    .unwrap_or_default();
                if self.fun_kind(id).is_some() {
                    facts_fun(self, id, arg)
                } else {
                    facts_custom(self, id, arg)
                }
            }
            Op::Ext => match self.ext_of(id) {
                Some(ext) => facts_ext(self, id, ext, memo),
                None => Facts::default(),
            },
        }
    }
}
