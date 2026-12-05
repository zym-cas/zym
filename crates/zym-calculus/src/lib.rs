//! Zym calculus: truncated formal power series, Gruntz limits, tiered
//! symbolic integration and Gosper hypergeometric summation.
//!
//! All four engines are honest by construction: when a result cannot be
//! established exactly, the public entry points return the canonical inert
//! [`zym_core::ExtKind`] node (`Limit`, `Integral`, `Sum`) instead of a
//! guessed closed form.
//!
//! Memory discipline: heavy symbolic work runs either in the caller's scratch
//! region under a [`zym_core::ScratchScope`] or in the thread-local private
//! arena pool; only canonical results are copied back into the caller's base
//! region. Every entry point therefore leaves `base_big`, `scratch_node_count`
//! and `scratch_ext_count` unchanged.

pub mod error;
pub mod integrate;
pub mod limit;
pub mod series;
pub mod sum;

mod dpoly;
mod inert;
mod laurent;
mod ratq;
mod util;

pub use error::CalculusError;
pub use integrate::{definite_integrate, integrate};
pub use limit::limit;
pub use series::{leading_term, remove_o, series, series_struct, series_terms, Series, SeriesKind};
pub use sum::{gosper_sum, summation};

/// Direction from which a limit approaches its point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    /// `x -> point+`
    Right,
    /// `x -> point-`
    Left,
    /// Two-sided: answered only when both one-sided limits agree.
    Both,
}

impl Direction {
    /// Encoding stored in an inert `ExtKind::Limit` node's `sub` field.
    #[inline]
    pub(crate) const fn code(self) -> u16 {
        match self {
            Self::Both => 0,
            Self::Right => 1,
            Self::Left => 2,
        }
    }
}
