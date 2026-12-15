//! Domain-agnostic, templated & differentiable implicit Index-1 DAE engine.
//!
//! Models semi-explicit affine-linear + templated-nonlinear DAEs:
//!
//! ```text
//! d/dt (M_lin(p) x + q_nl(x, p)) + G_lin(p) x + f_nl(x, u(t), p, t) - b_lin(u(t), p, t) = 0
//! y(t) = g(x(t), u(t), p, t)
//! ```
//!
//! across steady-state, linearized frequency-domain, implicit transient, and
//! exact discrete adjoint workflows with zero hot-loop heap allocations.

use std::fmt;

use zym_jit::JitError;

pub mod adjoint;
pub mod compile;
pub mod freq;
mod lu_simd;
pub mod steady;
pub mod system;
pub mod transient;

pub use adjoint::{AdjointResult, AdjointStorage, DiscreteAdjointPlan};
pub use compile::{DaeCompiledModel, DaeWorkspace};
pub use freq::LinearizedFreqPlan;
pub use steady::{SteadyConfig, SteadyPlan, SteadyResult};
pub use system::{
    ControlId, DaeBuilder, DaeSystem, KernelInstance, KernelTemplateDef, LinearCoeff, ObservableId,
    ParamBinding, ParamId, StateDecl, StateId, StateKind, TIME_SYMBOL_NAME,
};
pub use transient::{
    ControlSchedule, InitialCondition, TimeStepper, TransientConfig, TransientPlan, TransientStats,
};
pub use zym_core::SimdMode;

/// Errors returned by [`DaeSystem::compile`] and DAE execution plans.
#[derive(Clone, Debug, PartialEq)]
pub enum DaeError {
    ArenaMismatch,
    EmptySystem,
    NonSquareSystem {
        n_states: usize,
        n_rows: usize,
    },
    StructurallySingular,
    SingularJacobian(&'static str),
    InvalidTemplate(&'static str),
    InvalidIndex(&'static str),
    InvalidConfig(&'static str),
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    TransientDidNotConverge {
        step: usize,
    },
    Jit(JitError),
}

impl fmt::Display for DaeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DaeError::ArenaMismatch => {
                write!(f, "DaeSystem was built on a different Arena")
            }
            DaeError::EmptySystem => write!(f, "DAE system has zero states or rows"),
            DaeError::NonSquareSystem { n_states, n_rows } => {
                write!(
                    f,
                    "DAE system must be square: {n_states} states vs {n_rows} rows"
                )
            }
            DaeError::StructurallySingular => {
                write!(f, "DAE Jacobian sparsity pattern is structurally singular")
            }
            DaeError::SingularJacobian(ctx) => write!(f, "singular Jacobian in {ctx}"),
            DaeError::InvalidTemplate(msg) => write!(f, "invalid kernel template: {msg}"),
            DaeError::InvalidIndex(msg) => write!(f, "invalid DAE index: {msg}"),
            DaeError::InvalidConfig(msg) => write!(f, "invalid DAE config: {msg}"),
            DaeError::LengthMismatch {
                what,
                expected,
                got,
            } => {
                write!(f, "{what} length mismatch: expected {expected}, got {got}")
            }
            DaeError::TransientDidNotConverge { step } => {
                write!(f, "transient Newton failed to converge at step {step}")
            }
            DaeError::Jit(e) => write!(f, "JIT error: {e}"),
        }
    }
}

impl std::error::Error for DaeError {}

impl From<JitError> for DaeError {
    fn from(e: JitError) -> Self {
        DaeError::Jit(e)
    }
}
