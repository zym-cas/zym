//! # zym — the unified Zym facade
//!
//! `zym` is the idiomatic, zero-boilerplate entry point to the nine Zym engine
//! crates: a hash-consed symbolic [`Context`], an ergonomic [`Expr`] handle with
//! fully overloaded arithmetic, dense symbolic [`Matrix`] / exact [`IntMatrix`]
//! algebra, and lock-free numerical [`CompiledProgram`] evaluation with
//! zero-allocation sweep sessions.
//!
//! Everything here is pure Rust with no C/C++ FFI, and the default feature set
//! compiles for `wasm32-unknown-unknown` without pulling `wgpu` in.
//!
//! ## Quick start
//!
//! ```rust
//! use zym::prelude::*;
//!
//! let ctx = Context::new();
//! let (s, r, c) = (ctx.symbol("s"), ctx.symbol("R"), ctx.symbol("C"));
//!
//! // A one-pole RC low-pass in circuit syntax (`||` is a parallel node).
//! let h = ctx.parse_circuit("R || (1/(s*C))").unwrap();
//! let h = h.fold_parallel();
//! assert!(h.is_parallel());
//!
//! // Symbolic sensitivity and a compiled Bode sweep.
//! let dh = h.diff(&r).simplify();
//! let program = ctx.compile(&[h, dh], &[s], &[r, c]).unwrap();
//! let mut sweep = program.create_complex_session(3);
//! for (k, w) in [1.0, 100.0, 10_000.0].iter().enumerate() {
//!     sweep.var_mut(0)[k] = [0.0, *w];
//! }
//! sweep.run_params(&[1e3, 1e-9]).unwrap();
//! // |H| is R at DC and rolls off above 1/(2*pi*R*C) ~ 159 kHz.
//! assert!((sweep.out(0)[0][0] - 1e3).abs() < 1e-6);
//! ```
//!
//! ## Layout
//!
//! * [`Context`] — an isolated arena plus assumption scopes, parsing, Gröbner
//!   bases, batches and compilation.
//! * [`Expr`] — operators, simplifiers, circuit folding, calculus,
//!   introspection and `evalf`.
//! * [`Matrix`] / [`IntMatrix`] — symbolic linear algebra (including
//!   [`Matrix::eigenvals`]) and exact integer normal forms.
//! * [`CompiledProgram`] — fused multi-output kernels plus
//!   [`RealSweepSession`], [`ComplexSweepSession`] and
//!   [`ComplexSoaSweepSession`].
//! * [`prelude`] — one `use` for the whole ergonomic surface.
//!
//! Integer scalars follow the same rules as the rest of the arithmetic:
//! `expr + 2`, `2 * expr` and `expr / 3` all work with bare literals, the
//! expression side accepts any integer type convertible to `i64` (`i32`,
//! `i64`, ...), and a scalar on the left is an `i64` (bare literals resolve
//! through that single impl, which is what keeps `2 * &x` unambiguous).
//! * [`raw`] — the underlying engine crates for anything the facade does not
//!   wrap.
//!
//! ```rust
//! # use zym::prelude::*;
//! let ctx = Context::new();
//! let x = ctx.symbol("x");
//! // Raw arena access when the facade is not enough.
//! let y = ctx.with_arena_mut(|arena| ctx.wrap_raw(arena.fun(
//!     zym::raw::zym_core::RegionKind::Base,
//!     zym::raw::zym_core::FunKind::Sin,
//!     &[x.raw_id()],
//! )));
//! assert_eq!(y, x.sin());
//! ```

#![forbid(unsafe_code)]

pub mod approx;
pub mod compiled;
pub mod context;
pub mod error;
pub mod expr;
pub mod matrix;

/// Pure-Rust arbitrary precision: floats, complex values, `evalf_mp` and the
/// high-precision polynomial root finder.
pub mod mp {
    pub use zym_core::mp::*;
    pub use zym_poly::{
        evalf_mp_full, numerical_roots_mp, numerical_roots_mp_coeffs, root_approx, RootOfError,
    };
}

use std::borrow::Borrow;
use std::sync::OnceLock;

pub use compiled::{
    CompiledProgram, ComplexSoaSweepSession, ComplexSweepSession, RealSweepSession, WgslPrecision,
};
pub use context::{AssumptionGuard, Context, ContextStats, ParametricBranch};
pub use error::ZymError;
pub use expr::Expr;
pub use matrix::{BranchConfig, BranchOutcome, GuardedSolution, IntMatrix, Matrix, SolveBranch};
/// Direct sparse circuit engine (netlists, three solver tiers, batch primitives)
/// and numerical-guided symbolic approximation (`circuit::approx`).
pub mod circuit {
    pub use zym_circuit::*;

    /// Context-wired numerical-guided textbook symbolic approximation engine.
    pub mod approx {
        pub use crate::approx::*;
    }
}
/// Domain-agnostic, templated & differentiable implicit Index-1 DAE engine.
///
/// ```rust
/// use std::sync::Arc;
/// use zym::dae::{
///     AdjointStorage, ControlSchedule, DaeBuilder, DiscreteAdjointPlan, LinearCoeff,
///     TimeStepper, TransientConfig,
/// };
/// use zym::raw::zym_core::{Arena, RegionKind};
///
/// // Exponential decay d/dt(x) + k * x = 0 from x(0) = 2.0
/// let arena = Arena::new(4);
/// let mut b = DaeBuilder::new(&arena);
/// let sx = arena.symbol("x");
/// let sk = arena.symbol("k");
/// let ix = b.add_differential_state(sx);
/// let _pk = b.add_param(sk);
/// b.add_linear_m(0, ix, LinearCoeff::Const(1.0));
/// let ek = arena.intern_sym(RegionKind::Base, sk);
/// let ex = arena.intern_sym(RegionKind::Base, sx);
/// b.add_f_nl(0, arena.mul(RegionKind::Base, &[ek, ex]));
/// let model = Arc::new(b.compile().unwrap());
/// let mut wk = model.new_workspace();
/// let adj = DiscreteAdjointPlan::new(model.clone());
/// let cfg = TransientConfig {
///     method: TimeStepper::Bdf1,
///     dt: 0.05,
///     n_steps: 20,
///     ..Default::default()
/// };
/// let mut dloss = vec![0.0; 21];
/// dloss[20] = 1.0;
/// let mut gx0 = [0.0];
/// let mut gp = [0.0];
/// let res = adj.solve_adjoint_into(
///     &[0.5], &[2.0], ControlSchedule::Zero, &cfg, AdjointStorage::Auto,
///     &dloss, &mut gx0, &mut gp, &mut [], &mut wk,
/// ).unwrap();
/// assert!(res.forward_stats.converged);
/// // Discrete BDF-1 sensitivity: x_N = 2 / (1 + k*dt)^N -> d/dk = -N * dt * x_N / (1 + k*dt)
/// let ratio: f64 = 1.0 + 0.5 * 0.05;
/// let x_end = 2.0 / ratio.powi(20);
/// assert!((gp[0] - (-20.0 * 0.05 * x_end / ratio)).abs() < 1e-12);
/// ```
pub mod dae {
    pub use zym_dae::*;
}
pub use zym_circuit::noise::{BOLTZMANN, DEFAULT_TEMP_K, ELEMENTARY_CHARGE};
/// Zero-dependency SPICE `.cir` frontend.
pub use zym_circuit::spice::{
    parse_spice, SpiceAnalysis, SpiceCircuit, SpiceError, SpiceParseConfig, SpiceSweep,
};
pub use zym_circuit::MutualInductance;
/// Unified SIMD backend selection shared by the AC/DC/transient/MNA engines.
pub use zym_circuit::SimdMode;
/// Compiled lockstep harmonic balance (periodic steady state), HB-PAC frequency
/// conversion, Autonomous Oscillator PSS, cyclostationary HB-PNOISE, and PPV phase noise
/// with exact adjoints.
pub use zym_circuit::{
    conversion_gain, default_samples, default_two_tone_samples, harmonic_dbm, harmonic_mag_phase,
    minimal_samples, minimal_two_tone_samples, thd, AutoStartup, AutonomousHbConfig,
    AutonomousHbPlan, AutonomousHbResult, AutonomousHbSummary, AutonomousPnoiseConfig,
    AutonomousPnoisePlan, AutonomousPnoiseResult, AutonomousPnoiseSummary, HarmonicBalancePlan,
    HbBatchResult, HbConfig, HbLinearSolver, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan,
    HbPnoiseResult, Imd3Report, RealFft2DPlan, RealFftPlan, ShootingBatchResult,
    ShootingLinearSolver, ShootingPowerMetrics, ShootingPssConfig, ShootingPssPlan,
    ShootingPssResult, ToneSlot, TwoToneBatchResult, TwoToneHbConfig, TwoToneHbPlan, TwoToneSource,
    TwoToneTruncation,
};
/// Tier 3 compiled sparse AC plan and its exact adjoint sensitivity API.
pub use zym_circuit::{
    AcPlanConfig, AcSensitivitySweep, AcSweepError, ElemDerivStamp, Netlist, NodeId, SparseAcPlan,
    GND,
};
/// Compiled lockstep nonlinear transient simulation.
pub use zym_circuit::{
    AdaptiveBatchResult, AdaptiveTransientResult, CornerScale, InitialCondition,
    NonlinearTransientPlan, TransientBatchResult, TransientConfig, TransientMethod, Waveform,
};
/// Compiled O(1) coupled DC→AC total-derivative adjoint (bias + bandwidth).
pub use zym_circuit::{BodeLossKind, CoupledDcAcAdjointPlan};
/// Compiled nonlinear DC / PVT Newton engine and DC -> AC linearization.
pub use zym_circuit::{
    DcAcCornersResult, DcBatchResult, DcSolveConfig, NoiseSourceSpec, NonlinearAcTemplate,
    NonlinearCharge, NonlinearCurrent, NonlinearDcPlan, NonlinearNetlist,
};
/// Compiled `.noise` analysis and the O(1) coupled DC→noise adjoint.
pub use zym_circuit::{NoiseConfig, NoiseError, NoisePlan, NoisePoint};

/// Exact arbitrary-precision integer used by [`IntMatrix`].
pub use malachite_nz::integer::Integer as BigInt;
/// Limit direction (`x -> point+`, `x -> point-`, or two-sided).
pub use zym_calculus::Direction as LimitDir;
/// Ternary assumption bits used by [`Context::assume`].
pub use zym_core::Assumptions;
/// Monomial order for Gröbner bases.
pub use zym_groebner::MonomialOrder;
/// Display order for the infix/LaTeX printers.
pub use zym_syntax::DisplayOrder;
/// Infix/LaTeX printer configuration.
pub use zym_syntax::FormatConfig;
/// LaTeX parser configuration.
pub use zym_syntax::LatexConfig as LatexParseConfig;
/// Infix parser configuration.
pub use zym_syntax::ParseConfig;

/// The process-wide convenience context behind the module-level constructors.
///
/// Library code that wants an isolated universe should call [`Context::new`]
/// instead; this default exists so `zym::symbol("x")` works without a context
/// parameter.
pub fn default_context() -> &'static Context {
    static DEFAULT: OnceLock<Context> = OnceLock::new();
    DEFAULT.get_or_init(Context::new)
}

/// `symbol("x")` in the default context.
pub fn symbol(name: &str) -> Expr {
    default_context().symbol(name)
}

/// `symbols("x y, z")` in the default context.
pub fn symbols(names: &str) -> Vec<Expr> {
    default_context().symbols(names)
}

/// `parse("x^2 + 1")` in the default context.
pub fn parse(text: &str) -> Result<Expr, ZymError> {
    default_context().parse(text)
}

/// `parse_circuit("R_1 || R_2")` in the default context.
pub fn parse_circuit(text: &str) -> Result<Expr, ZymError> {
    default_context().parse_circuit(text)
}

/// The exact integer `v` in the default context.
pub fn int(v: i64) -> Expr {
    default_context().int(v)
}

/// The `f64` leaf `v` in the default context.
pub fn float(v: f64) -> Expr {
    default_context().float(v)
}

/// Exact zero in the default context.
pub fn zero() -> Expr {
    default_context().zero()
}

/// Exact one in the default context.
pub fn one() -> Expr {
    default_context().one()
}

/// `pi` in the default context.
pub fn pi() -> Expr {
    default_context().pi()
}

/// Euler's number in the default context.
pub fn e() -> Expr {
    default_context().e()
}

/// The imaginary unit in the default context.
pub fn i() -> Expr {
    default_context().i()
}

/// Positive infinity in the default context.
pub fn oo() -> Expr {
    default_context().oo()
}

/// Negative infinity in the default context.
pub fn neg_oo() -> Expr {
    default_context().neg_oo()
}

/// Not-a-number in the default context.
pub fn nan() -> Expr {
    default_context().nan()
}

macro_rules! unary_fn {
    ($($name:ident),* $(,)?) => {
        $(
            #[doc = concat!("`", stringify!($name), "(x)` — see [`Expr::", stringify!($name), "`].")]
            pub fn $name(x: impl Borrow<Expr>) -> Expr {
                x.borrow().$name()
            }
        )*
    };
}

unary_fn!(sin, cos, tan, cot, sec, csc, exp, log, ln, sqrt, abs, sinh, cosh, tanh, asin, atan);

/// `base ^ exp` — see [`Expr::pow`].
pub fn pow(base: impl Borrow<Expr>, exp: impl Borrow<Expr>) -> Expr {
    base.borrow().pow(exp.borrow())
}

/// The ergonomic surface: one `use zym::prelude::*;` for everything.
pub mod prelude {
    pub use crate::compiled::{
        CompiledProgram, ComplexSoaSweepSession, ComplexSweepSession, RealSweepSession,
        WgslPrecision,
    };
    pub use crate::context::{AssumptionGuard, Context, ContextStats};
    pub use crate::error::ZymError;
    pub use crate::expr::Expr;
    pub use crate::matrix::{IntMatrix, Matrix};
    pub use crate::{
        abs, asin, atan, cos, cosh, cot, csc, exp, ln, log, pow, sec, sin, sinh, sqrt, tan, tanh,
    };
    pub use crate::{
        AcPlanConfig, Assumptions, BigInt, DisplayOrder, FormatConfig, LatexParseConfig, LimitDir,
        MonomialOrder, ParseConfig, SimdMode, SparseAcPlan,
    };
}

// Every public handle is thread-safe. `CompiledProgram` and the sweep
// sessions are checked at their definitions; these are the symbolic types.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Context>();
    assert_send_sync::<Expr>();
    assert_send_sync::<Matrix>();
    assert_send_sync::<IntMatrix>();
    assert_send_sync::<ZymError>();
};

/// The underlying engine crates, for anything the facade does not wrap.
pub mod raw {
    pub use zym_calculus;
    pub use zym_circuit;
    pub use zym_core;
    pub use zym_dae;
    pub use zym_factor;
    pub use zym_groebner;
    pub use zym_jit;
    pub use zym_linalg;
    pub use zym_poly;
    pub use zym_rules;
    pub use zym_syntax;
}
