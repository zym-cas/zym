//! Zym circuit engine: compact netlists, three performance-tiered exact /
//! compiled MNA solvers, and first-class batch primitives.
//!
//! * [`netlist`] — integer-node netlists, the full linear/small-signal element
//!   set, reusable subcircuit templates and direct flattening.
//! * [`stamp`] — Arena-free symbolic / `SPoly` / numeric MNA stamping.
//! * [`symbolic`] — Tier 1 full-symbolic solve, guarded branches and fused
//!   sensitivity compilation.
//! * [`semi_symbolic`] — Tier 2 exact `H(s)` for 50–200+ nodes with a cached
//!   topology plan.
//! * [`ac_plan`] — Tier 3 compiled `Complex64` sparse AC sweeps and corner
//!   reuse for 1,000+ devices.
//! * [`batch`] — parallel batch solving/compilation and multi-corner ×
//!   multi-frequency parameter grids.
//! * [`dc_nonlinear`] — compiled lockstep nonlinear DC / PVT Newton and
//!   DC → AC linearization.
//! * [`transient`] — compiled lockstep nonlinear transient simulation
//!   (BDF-1 / Trapezoidal / variable-step BDF-2) with adaptive LTE.
//! * [`sag`] — error-bounded simplification after generation with Phase 7B
//!   Micro-JIT certification.
//! * [`asymptotic`] — exact weighted dominant-order truncation.
//!
//! The crate never constructs Arena nodes on the semi-symbolic or compiled AC
//! paths: numeric values stay in `SPoly` / `f64` form from stamping through
//! solving.

pub mod ac_plan;
mod ac_simd;
mod adjoint;
mod adjoint_kernels;
pub mod approx;
pub mod asymptotic;
pub mod batch;
mod charge_kernels;
pub mod dc_ac_adjoint;
pub mod dc_nonlinear;
mod dc_simd;
pub mod device_template;
pub mod ekv;
mod freq_contract;
pub mod hb;
pub mod hb2;
pub mod hb2_fft;
pub mod hb_auto;
pub mod hb_auto_pnoise;
pub mod hb_fft;
mod hb_kernels;
pub mod hb_pac;
pub mod hb_pnoise;
pub mod netlist;
pub mod noise;
pub mod sag;
pub mod semi_symbolic;
pub mod shooting_pss;
pub mod spice;
pub mod stamp;
pub mod symbolic;
pub mod transient;

use zym_linalg::LinalgError;

/// Every failure mode of the circuit engine.
#[derive(Clone, Debug, PartialEq)]
pub enum CircuitError {
    /// The netlist has no unknowns or no excitation.
    Empty,
    /// A node / port mapping or matrix shape is invalid.
    Shape(String),
    /// An exact solver needs a rational/symbolic value but got a parameter
    /// form it cannot represent.
    NonNumericValue,
    /// A numeric-only tier encountered `Sym` / `Expr` element values.
    SymbolicValue,
    /// The MNA system is singular (structural or numerically zero pivot).
    Singular,
    /// A compiled AC sweep hit a zero pivot at this frequency index.
    SingularAtFreq(usize),
    /// A capacity / term / degree budget would be exceeded.
    CapacityExceeded,
    /// The requested feature is outside this tier's support.
    Unsupported(String),
    /// Linear algebra failure from `zym-linalg`.
    Linalg(LinalgError),
    /// JIT lowering/evaluation failure.
    Jit(zym_jit::JitError),
    /// A value could not be converted to the exact rational form required by
    /// the semi-symbolic tier.
    NonRationalValue,
}

impl std::fmt::Display for CircuitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "circuit has no unknowns or no excitation"),
            Self::Shape(msg) => write!(f, "circuit shape error: {msg}"),
            Self::NonNumericValue => write!(f, "element value is not exact rational"),
            Self::SymbolicValue => write!(f, "numeric tier cannot solve symbolic element values"),
            Self::Singular => write!(f, "MNA system is singular"),
            Self::SingularAtFreq(i) => write!(f, "AC sweep hit a zero pivot at frequency {i}"),
            Self::CapacityExceeded => write!(f, "circuit solver budget exceeded"),
            Self::Unsupported(msg) => write!(f, "unsupported circuit request: {msg}"),
            Self::Linalg(e) => write!(f, "linear algebra error: {e:?}"),
            Self::Jit(e) => write!(f, "JIT error: {e}"),
            Self::NonRationalValue => write!(f, "element value could not be represented exactly"),
        }
    }
}

impl std::error::Error for CircuitError {}

impl From<LinalgError> for CircuitError {
    fn from(e: LinalgError) -> Self {
        Self::Linalg(e)
    }
}

impl From<zym_linalg::MnaError> for CircuitError {
    fn from(e: zym_linalg::MnaError) -> Self {
        match e {
            zym_linalg::MnaError::StructurallySingular
            | zym_linalg::MnaError::SingularAllPoints => Self::Singular,
            zym_linalg::MnaError::NotSquare | zym_linalg::MnaError::RhsLength => {
                Self::Shape(format!("MNA {e:?}"))
            }
            zym_linalg::MnaError::PatternMismatch => {
                Self::Shape("cached MNA plan pattern mismatch".into())
            }
            zym_linalg::MnaError::DegreeTooLarge(_)
            | zym_linalg::MnaError::NoUsablePrime
            | zym_linalg::MnaError::VerificationFailed => Self::Unsupported(format!("MNA {e:?}")),
        }
    }
}

impl From<zym_jit::JitError> for CircuitError {
    fn from(e: zym_jit::JitError) -> Self {
        Self::Jit(e)
    }
}

pub use ac_plan::{AcPlanConfig, AcSensitivitySweep, AcSweepError, ElemDerivStamp, SparseAcPlan};
pub use asymptotic::asymptotic_dominant;
pub use batch::{
    compile_batch, compile_batch_parallel, solve_mna_batch, solve_semi_symbolic_batch,
    sweep_param_grid_complex_soa, sweep_param_grid_real, BatchCompileStats,
};
pub use dc_ac_adjoint::{BodeLossKind, CoupledDcAcAdjointPlan};
pub use dc_nonlinear::{
    DcAcCornersResult, DcBatchResult, DcSolveConfig, NoiseSourceSpec, NonlinearAcTemplate,
    NonlinearCharge, NonlinearCurrent, NonlinearDcPlan, NonlinearNetlist,
};
pub use ekv::{
    exact_softplus, softplus_f64, EkvMosParams, EkvMosValues, MosDeviceRecord, MosKind, MosOpPoint,
    MosPolarity, MosRegion, EKV_DEFAULT_N, EKV_DEFAULT_PHI, EKV_DEFAULT_TOX, EKV_DEFAULT_UT,
    EKV_LEVEL, EPS_OX,
};
pub use hb::{
    harmonic_dbm, harmonic_mag_phase, thd, HarmonicBalancePlan, HbBatchResult, HbConfig,
    HbLinearSolver,
};
pub use hb2::{
    default_two_tone_samples, minimal_two_tone_samples, Imd3Report, ToneSlot, TwoToneBatchResult,
    TwoToneHbConfig, TwoToneHbPlan, TwoToneSource, TwoToneTruncation,
};
pub use hb2_fft::RealFft2DPlan;
pub use hb_auto::{
    AutoStartup, AutonomousHbConfig, AutonomousHbPlan, AutonomousHbResult, AutonomousHbSummary,
};
pub use hb_auto_pnoise::{
    AutonomousPnoiseConfig, AutonomousPnoisePlan, AutonomousPnoiseResult, AutonomousPnoiseSummary,
};
pub use hb_fft::{default_samples, minimal_samples, RealFftPlan};
pub use hb_pac::{conversion_gain, HbPacConfig, HbPacPlan};
pub use hb_pnoise::{HbPnoiseConfig, HbPnoisePlan, HbPnoiseResult};
pub use netlist::{
    BranchId, ElemValue, Element, MutualInductance, Netlist, NodeId, Subcircuit, GND,
};
pub use noise::{NoiseConfig, NoiseError, NoisePlan, NoisePoint};
pub use sag::{sag_simplify, SagConfig, SagReport, SagResult};
pub use semi_symbolic::{solve_semi_symbolic, SemiSymbolicPlan, SemiSymbolicTransfer};
pub use shooting_pss::{
    ShootingBatchResult, ShootingLinearSolver, ShootingPowerMetrics, ShootingPssConfig,
    ShootingPssPlan, ShootingPssResult,
};
pub use stamp::ResistorStamp;
pub use symbolic::{
    compile_transfer_with_sensitivities, solve_symbolic, solve_symbolic_branched,
    solve_symbolic_guarded, transfer_function, transfer_function_with_source, CompiledSensitivity,
    GuardedTransfer, SymbolicSolveConfig,
};
pub use transient::{
    AdaptiveBatchResult, AdaptiveTransientResult, CornerScale, InitialCondition,
    NonlinearTransientPlan, TransientBatchResult, TransientConfig, TransientMethod, Waveform,
};
pub use zym_core::SimdMode;
