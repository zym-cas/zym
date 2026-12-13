//! Compiled lockstep nonlinear transient simulation.
//!
//! The [`NonlinearTransientPlan`] extends the C5 compiled DC/PVT engine with
//! time. It merges the static linear MNA pattern with capacitor companion
//! conductances, inductor branch diagonals and every nonlinear device Jacobian
//! entry, orders/factors that pattern **once**, and compiles all nonlinear
//! currents, all Jacobian partials and every symbolic
//! [`Waveform::Expr`] source into **one** fused `zym-jit` [`FlatProgram`].
//!
//! Two execution engines sit on top of that plan:
//!
//! * [`NonlinearTransientPlan::solve_fixed_step_into`] runs `n_corners` PVT
//!   cases in lockstep over `W = 8` (AVX-512) / `W = 4` (AVX2) / scalar lanes.
//!   Each time step stamps the invariant linear + reactive matrix once and only
//!   adds nonlinear Jacobian deltas inside Newton, with a linear predictor
//!   warm start. The hot loop performs zero heap allocations.
//! * [`NonlinearTransientPlan::solve_adaptive`] is a scalar variable-step
//!   integrator with predictor-corrector LTE control that hits every waveform
//!   breakpoint exactly.
//!
//! Three integrators are available through [`TransientMethod`]: L-stable
//! Backward Euler (BDF-1), A-stable Trapezoidal, and variable-step BDF-2 (which
//! bootstraps its first step with BDF-1). Companion models never change the
//! topology: a capacitor becomes `alpha_0 C` plus a history current and an
//! inductor becomes `-alpha_0 L` on its branch diagonal plus a history voltage.

#![allow(clippy::too_many_arguments)]

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use zym_core::{ExprId, SimdMode, SymbolId};
use zym_jit::FlatProgram;
use zym_linalg::{compile_with_ordering, markowitz_order, SparseLuPlan};

use crate::ac_simd::AlignedBuf;
use crate::dc_nonlinear::{
    compile_linear_stamps, dc_adaptive_kernel, LinValue, LinearStamp, ReactiveStamps, RhsStamp,
    RhsValue, ScaleKind,
};
use crate::dc_simd::{self, CurrentStamp, JacStamp, RealKernel, RealSched};
use crate::netlist::{Element, NodeId, GND};
use crate::CircuitError;

/// Canonical name of the transient time symbol.
pub const TIME_SYMBOL_NAME: &str = "t";

/// Interns (or looks up) the canonical transient time symbol in `arena`.
pub fn time_symbol(arena: &zym_core::Arena) -> SymbolId {
    arena.symbol(TIME_SYMBOL_NAME)
}

// ----------------------------------------------------------------------
// Time-varying sources
// ----------------------------------------------------------------------

/// A compact time-varying independent source waveform.
#[derive(Clone, Debug, PartialEq)]
pub enum Waveform {
    /// A constant DC value.
    Dc(f64),
    /// SPICE `PULSE(v1, v2, t_delay, t_rise, t_fall, t_width, period)`.
    Pulse {
        v1: f64,
        v2: f64,
        t_delay: f64,
        t_rise: f64,
        t_fall: f64,
        t_width: f64,
        /// `0.0` = single non-repeating pulse.
        period: f64,
    },
    /// SPICE `SIN(v_offset, v_amp, freq_hz, t_delay, damping, phase_deg)`.
    Sine {
        v_offset: f64,
        v_amp: f64,
        freq_hz: f64,
        t_delay: f64,
        damping: f64,
        phase_deg: f64,
    },
    /// Piecewise-linear sorted `(time, value)` pairs, clamped outside the ends.
    Pwl(Vec<(f64, f64)>),
    /// Arbitrary symbolic expression of time `t` and circuit parameters.
    ///
    /// The expression is compiled into the fused transient programme and must
    /// depend only on `time_sym` and per-corner parameters (not on node
    /// voltages). [`Waveform::eval`] returns `0.0` for this variant because the
    /// value is only available at plan-evaluation time.
    Expr { expr: ExprId, time_sym: SymbolId },
}

impl Waveform {
    /// Value at time `t` (seconds).
    pub fn eval(&self, t: f64) -> f64 {
        match self {
            Waveform::Dc(v) => *v,
            Waveform::Pulse {
                v1,
                v2,
                t_delay,
                t_rise,
                t_fall,
                t_width,
                period,
            } => {
                if t < *t_delay {
                    return *v1;
                }
                let tau = t - t_delay;
                let phase = if *period > 0.0 && tau.is_finite() {
                    let k = (tau / *period).floor();
                    (tau - k * *period).clamp(0.0, *period)
                } else {
                    tau
                };
                let rise = t_rise.max(0.0);
                let width = t_width.max(0.0);
                let fall = t_fall.max(0.0);
                if rise > 0.0 && phase < rise {
                    *v1 + (*v2 - *v1) * (phase / rise)
                } else if phase < rise + width {
                    *v2
                } else if fall > 0.0 && phase < rise + width + fall {
                    let u = (phase - rise - width) / fall;
                    *v2 + (*v1 - *v2) * u
                } else {
                    *v1
                }
            }
            Waveform::Sine {
                v_offset,
                v_amp,
                freq_hz,
                t_delay,
                damping,
                phase_deg,
            } => {
                let phase = phase_deg * std::f64::consts::PI / 180.0;
                // SPICE holds `VO + VA sin(PHASE)` before the delay (not just
                // `VO`); ngspice's SINE branch uses the same `t <= TD` clamp.
                if t < *t_delay {
                    return *v_offset + *v_amp * phase.sin();
                }
                let tau = t - t_delay;
                let env = (-damping * tau).exp();
                *v_offset
                    + *v_amp * env * (2.0 * std::f64::consts::PI * freq_hz * tau + phase).sin()
            }
            Waveform::Pwl(points) => {
                if points.is_empty() {
                    return 0.0;
                }
                if t <= points[0].0 {
                    return points[0].1;
                }
                if t >= points[points.len() - 1].0 {
                    return points[points.len() - 1].1;
                }
                // Points are sorted at construction; pick the bracketing pair.
                let mut lo = 0usize;
                let mut hi = points.len() - 1;
                while hi - lo > 1 {
                    let mid = (lo + hi) / 2;
                    if points[mid].0 <= t {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let (t0, v0) = points[lo];
                let (t1, v1) = points[hi];
                if t1 == t0 {
                    v1
                } else {
                    v0 + (v1 - v0) * ((t - t0) / (t1 - t0))
                }
            }
            Waveform::Expr { .. } => 0.0,
        }
    }

    /// Appends every exact corner time of this waveform inside
    /// `(t_start, t_stop]` to `out`.
    pub fn breakpoints(&self, t_start: f64, t_stop: f64, out: &mut Vec<f64>) {
        match self {
            Waveform::Pulse {
                t_delay,
                t_rise,
                t_fall,
                t_width,
                period,
                ..
            } => {
                let rise = t_rise.max(0.0);
                let width = t_width.max(0.0);
                let fall = t_fall.max(0.0);
                let mut push = |time: f64| {
                    if time > t_start && time <= t_stop && out.len() < 1_000_000 {
                        out.push(time);
                    }
                };
                if *period > 0.0 && t_stop.is_finite() {
                    let cycles = (((t_stop - t_delay) / *period).ceil() as usize).min(250_000);
                    for k in 0..=cycles {
                        let base = t_delay + k as f64 * *period;
                        if base > t_stop {
                            break;
                        }
                        push(base);
                        push(base + rise);
                        push(base + rise + width);
                        push(base + rise + width + fall);
                    }
                } else {
                    push(*t_delay);
                    push(*t_delay + rise);
                    push(*t_delay + rise + width);
                    push(*t_delay + rise + width + fall);
                }
            }
            Waveform::Pwl(points) => {
                for &(time, _) in points {
                    if time > t_start && time <= t_stop {
                        out.push(time);
                    }
                }
            }
            Waveform::Sine {
                freq_hz, t_delay, ..
            } => {
                // Zero crossings every half period keep the adaptive integrator
                // from stepping over a full excitation cycle.
                if *freq_hz > 0.0 && t_stop.is_finite() && *t_delay <= t_stop {
                    let half = 0.5 / *freq_hz;
                    let first = ((t_start - t_delay) / half).floor().max(0.0) as usize + 1;
                    let last =
                        (((t_stop - t_delay) / half).floor().max(0.0) as usize).min(2_000_000);
                    for k in first..=last {
                        let time = t_delay + k as f64 * half;
                        if time > t_start && time <= t_stop && out.len() < 2_000_000 {
                            out.push(time);
                        }
                    }
                }
            }
            Waveform::Dc(_) | Waveform::Expr { .. } => {}
        }
    }

    /// Convenience allocating [`Waveform::breakpoints`].
    pub fn breakpoints_vec(&self, t_start: f64, t_stop: f64) -> Vec<f64> {
        let mut out = Vec::new();
        self.breakpoints(t_start, t_stop, &mut out);
        out
    }
}

impl crate::NonlinearNetlist {
    /// Adds an independent voltage source driven by `waveform`. At DC the
    /// element holds the exact `t = 0` value so C5 [`crate::NonlinearDcPlan`]
    /// keeps working on the same netlist.
    pub fn add_vsrc_waveform(&mut self, p: NodeId, n: NodeId, waveform: Waveform) -> usize {
        let v0 = waveform.eval(0.0);
        let index = self.add_vsrc(p, n, v0);
        self.push_waveform(index, waveform);
        index
    }

    /// Adds an independent current source driven by `waveform`.
    pub fn add_isrc_waveform(&mut self, p: NodeId, n: NodeId, waveform: Waveform) -> usize {
        let i0 = waveform.eval(0.0);
        let index = self.add_isrc(p, n, i0);
        self.push_waveform(index, waveform);
        index
    }

    /// Adds an independent voltage source driven by `waveform` that holds
    /// `v0` at DC instead of the waveform's `t = 0` sample, which a compiled
    /// [`Waveform::Expr`] cannot evaluate statically.
    pub(crate) fn add_vsrc_waveform_with_dc(
        &mut self,
        p: NodeId,
        n: NodeId,
        waveform: Waveform,
        v0: impl Into<crate::netlist::ElemValue>,
    ) -> usize {
        let index = self.add_vsrc(p, n, v0);
        self.push_waveform(index, waveform);
        index
    }

    /// Current-source counterpart of
    /// [`NonlinearNetlist::add_vsrc_waveform_with_dc`].
    pub(crate) fn add_isrc_waveform_with_dc(
        &mut self,
        p: NodeId,
        n: NodeId,
        waveform: Waveform,
        i0: impl Into<crate::netlist::ElemValue>,
    ) -> usize {
        let index = self.add_isrc(p, n, i0);
        self.push_waveform(index, waveform);
        index
    }

    /// Builds a SPICE PULSE voltage source.
    #[allow(clippy::too_many_arguments)]
    pub fn add_vsrc_pulse(
        &mut self,
        p: NodeId,
        n: NodeId,
        v1: f64,
        v2: f64,
        t_delay: f64,
        t_rise: f64,
        t_fall: f64,
        t_width: f64,
        period: f64,
    ) -> usize {
        self.add_vsrc_waveform(
            p,
            n,
            Waveform::Pulse {
                v1,
                v2,
                t_delay,
                t_rise,
                t_fall,
                t_width,
                period,
            },
        )
    }

    /// Builds a SPICE SIN voltage source.
    #[allow(clippy::too_many_arguments)]
    pub fn add_vsrc_sine(
        &mut self,
        p: NodeId,
        n: NodeId,
        v_offset: f64,
        v_amp: f64,
        freq_hz: f64,
        t_delay: f64,
        damping: f64,
        phase_deg: f64,
    ) -> usize {
        self.add_vsrc_waveform(
            p,
            n,
            Waveform::Sine {
                v_offset,
                v_amp,
                freq_hz,
                t_delay,
                damping,
                phase_deg,
            },
        )
    }
}

// ----------------------------------------------------------------------
// Configuration
// ----------------------------------------------------------------------

/// Numerical integration method.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransientMethod {
    /// 1st-order L-stable Backward Euler (BDF-1).
    BackwardEuler,
    /// 2nd-order A-stable Trapezoidal rule.
    Trapezoidal,
    /// 2nd-order L-stable variable-step Gear / BDF-2 (BDF-1 bootstrap).
    #[default]
    Bdf2,
}

impl TransientMethod {
    fn target_order(self) -> usize {
        match self {
            TransientMethod::BackwardEuler => 1,
            TransientMethod::Trapezoidal | TransientMethod::Bdf2 => 2,
        }
    }
}

/// Initial state of a transient run.
#[derive(Clone, Debug, PartialEq)]
pub enum InitialCondition {
    /// Start from all zeros (`x(0) = 0`).
    Zero,
    /// Solve the exact nonlinear DC operating point at `t = 0`.
    DcOp,
    /// User-supplied state vector `[n_unknowns]` (broadcast across corners) or
    /// `[n_corners * n_unknowns]`.
    Explicit(Vec<f64>),
}

impl Default for InitialCondition {
    fn default() -> Self {
        Self::DcOp
    }
}

/// SPICE-grade transient controls.
#[derive(Clone, Debug)]
pub struct TransientConfig {
    pub method: TransientMethod,
    pub ic: InitialCondition,
    pub max_newton_iters: usize,
    pub abs_tol_v: f64,
    pub rel_tol_v: f64,
    pub abs_tol_i: f64,
    pub max_step_v: f64,
    pub gmin: f64,
    pub lte_rel_tol: f64,
    pub lte_abs_tol: f64,
    pub h_init: f64,
    pub h_min: f64,
    pub h_max: f64,
    pub max_steps: usize,
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            method: TransientMethod::Bdf2,
            ic: InitialCondition::DcOp,
            max_newton_iters: 30,
            abs_tol_v: 1e-8,
            rel_tol_v: 1e-5,
            abs_tol_i: 1e-10,
            max_step_v: 2.0,
            gmin: 1e-12,
            lte_rel_tol: 1e-3,
            lte_abs_tol: 1e-6,
            h_init: 0.0,
            h_min: 1e-15,
            h_max: 0.0,
            max_steps: 100_000,
        }
    }
}

/// Per-corner numeric `R` / `C` / `L` scaling applied on top of symbolic
/// parameters. `scale_r` divides every resistor value, `scale_c` multiplies
/// every capacitor and `scale_l` multiplies every inductor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CornerScale {
    pub r: f64,
    pub c: f64,
    pub l: f64,
}

impl Default for CornerScale {
    fn default() -> Self {
        Self {
            r: 1.0,
            c: 1.0,
            l: 1.0,
        }
    }
}

impl CornerScale {
    pub fn new(r: f64, c: f64, l: f64) -> Self {
        Self { r, c, l }
    }
}

// ----------------------------------------------------------------------
// Results
// ----------------------------------------------------------------------

/// Aggregate status of one fixed-step batch transient solve.
///
/// This type is `Copy` on purpose: [`NonlinearTransientPlan::solve_fixed_step_into`]
/// can then run the whole hot loop without allocating even for its return value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TransientBatchResult {
    pub corners: usize,
    pub steps: usize,
    pub blocks: usize,
    pub converged: usize,
    pub failed: usize,
    pub fallback_steps: usize,
    pub nan_count: usize,
    pub total_newton_iters: u64,
    pub avg_newton_iters: f64,
    pub max_residual: f64,
}

impl TransientBatchResult {
    pub fn all_converged(&self) -> bool {
        self.failed == 0
    }
}

/// Result of a single-corner adaptive transient run.
#[derive(Clone, Debug, Default)]
pub struct AdaptiveTransientResult {
    pub times: Vec<f64>,
    /// `probes[p][k]` is probe `p` at `times[k]`.
    pub probes: Vec<Vec<f64>>,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub total_newton_iters: u64,
}

/// Aggregate status of a multi-corner adaptive transient sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AdaptiveBatchResult {
    pub corners: usize,
    pub out_times: usize,
    pub accepted_steps: usize,
    pub rejected_steps: usize,
    pub total_newton_iters: u64,
    pub min_steps: usize,
    pub max_steps: usize,
}

// ----------------------------------------------------------------------
// Zero-cost reverse-pass stage tracing (`ZYM_ADJOINT_TRACE=1`)
// ----------------------------------------------------------------------

/// Stage breakdown of the reverse discrete-adjoint pass.
///
/// This is a diagnostic surface used by `benches/adjoint_dc_transient.rs`.
/// Timers are only read when `ZYM_ADJOINT_TRACE` is set, so the default path
/// pays a single predictable `Option` branch per stage.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default)]
pub struct AdjointStageTrace {
    pub fwd_traj_ns: u64,
    /// Forward time inside the fused programme evaluations (all Newton
    /// iterations).
    pub fwd_prog_ns: u64,
    /// Forward time inside the charge companion kernels.
    pub fwd_charge_ns: u64,
    /// Forward time in `fill_reactive` (reactive companion assembly).
    pub fwd_react_ns: u64,
    /// Forward Jacobian stamping + residual + RHS permutation + sparse LU
    /// solve + state update (everything in a Newton step except the fused
    /// programme and the charge companion kernels).
    pub fwd_stamp_lu_ns: u64,
    /// Forward probe recording, state extrapolation, history advance and
    /// rescue bookkeeping.
    pub fwd_other_ns: u64,
    pub rev_prog_ns: u64,
    pub rev_stamp_factor_ns: u64,
    pub rev_rhs_ns: u64,
    pub rev_transpose_ns: u64,
    pub rev_accum_ns: u64,
    /// Reverse nonlinear-charge kernels (`Q_x^T w`, `charge_bias`, `eta`,
    /// `Q_p` accumulation, `eta_0`).
    pub rev_charge_ns: u64,
    pub static_contract_ns: u64,
    pub dcop_ns: u64,
    pub blocks: u64,
}

static TRACE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static TRACE_FWD_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_PROG_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_STAMP_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_RHS_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_TRANSPOSE_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_ACCUM_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_STATIC_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_DCOP_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_BLOCKS: AtomicU64 = AtomicU64::new(0);
static TRACE_FWD_PROG_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_FWD_CHARGE_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_FWD_REACT_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_FWD_STAMP_LU_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_REV_CHARGE_NS: AtomicU64 = AtomicU64::new(0);
static TRACE_FWD_OTHER_NS: AtomicU64 = AtomicU64::new(0);

#[inline]
pub(crate) fn adjoint_trace_on() -> bool {
    *TRACE_ON.get_or_init(|| std::env::var_os("ZYM_ADJOINT_TRACE").is_some())
}

#[inline]
fn trace_add(slot: &AtomicU64, start: std::time::Instant) {
    slot.fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Clears the stage-trace counters. No-op unless tracing is enabled.
#[doc(hidden)]
pub fn adjoint_trace_reset() {
    for slot in [
        &TRACE_FWD_NS,
        &TRACE_PROG_NS,
        &TRACE_STAMP_NS,
        &TRACE_RHS_NS,
        &TRACE_TRANSPOSE_NS,
        &TRACE_ACCUM_NS,
        &TRACE_STATIC_NS,
        &TRACE_DCOP_NS,
        &TRACE_BLOCKS,
        &TRACE_FWD_PROG_NS,
        &TRACE_FWD_CHARGE_NS,
        &TRACE_FWD_REACT_NS,
        &TRACE_FWD_STAMP_LU_NS,
        &TRACE_REV_CHARGE_NS,
        &TRACE_FWD_OTHER_NS,
    ] {
        slot.store(0, Ordering::Relaxed);
    }
}

/// Snapshot of the accumulated stage times (sum over every worker block).
#[doc(hidden)]
pub fn adjoint_trace_snapshot() -> AdjointStageTrace {
    AdjointStageTrace {
        fwd_traj_ns: TRACE_FWD_NS.load(Ordering::Relaxed),
        fwd_prog_ns: TRACE_FWD_PROG_NS.load(Ordering::Relaxed),
        fwd_charge_ns: TRACE_FWD_CHARGE_NS.load(Ordering::Relaxed),
        fwd_react_ns: TRACE_FWD_REACT_NS.load(Ordering::Relaxed),
        fwd_stamp_lu_ns: TRACE_FWD_STAMP_LU_NS.load(Ordering::Relaxed),
        rev_charge_ns: TRACE_REV_CHARGE_NS.load(Ordering::Relaxed),
        fwd_other_ns: TRACE_FWD_OTHER_NS.load(Ordering::Relaxed),
        rev_prog_ns: TRACE_PROG_NS.load(Ordering::Relaxed),
        rev_stamp_factor_ns: TRACE_STAMP_NS.load(Ordering::Relaxed),
        rev_rhs_ns: TRACE_RHS_NS.load(Ordering::Relaxed),
        rev_transpose_ns: TRACE_TRANSPOSE_NS.load(Ordering::Relaxed),
        rev_accum_ns: TRACE_ACCUM_NS.load(Ordering::Relaxed),
        static_contract_ns: TRACE_STATIC_NS.load(Ordering::Relaxed),
        dcop_ns: TRACE_DCOP_NS.load(Ordering::Relaxed),
        blocks: TRACE_BLOCKS.load(Ordering::Relaxed),
    }
}

// ----------------------------------------------------------------------
// Plan internals
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum TInputRef {
    Node(u32),
    Param(u32),
    Time(u32),
}

#[derive(Clone, Copy, Debug)]
struct CapacitorPlan {
    p_unk: Option<u32>,
    n_unk: Option<u32>,
    terms: [(u32, f64, u32); 4],
    n_terms: u8,
    history: [(u32, f64); 2],
    n_history: u8,
    value: LinValue,
}

#[derive(Clone, Copy, Debug)]
struct InductorPlan {
    value: LinValue,
    diag_slot: u32,
    coeff: u32,
    history_row: u32,
    branch: u32,
}

/// One mutual-inductance companion pair (`M = k*sqrt(L_a*L_b)`).
#[derive(Clone, Copy, Debug)]
struct MutualPlan {
    k: LinValue,
    la: LinValue,
    lb: LinValue,
    /// Branch row/column of winding `a`.
    row_a: u32,
    /// Branch row/column of winding `b`.
    row_b: u32,
    /// Matrix slot of `(row_a, row_b)` and `(row_b, row_a)`.
    slot_ab: u32,
    slot_ba: u32,
    /// Coefficient-column indices of the two off-diagonal entries.
    coeff_ab: u32,
    coeff_ba: u32,
    /// Positions of the two windings in `inductors`.
    ind_a: u32,
    ind_b: u32,
}

#[derive(Clone, Copy, Debug)]
struct MutualGradPlan {
    kernel_index: u32,
    k: LinValue,
    la: LinValue,
    lb: LinValue,
}

#[derive(Clone, Copy, Debug)]
enum WaveValue {
    /// Index into the plan's waveform snapshot, evaluated on the host.
    Host(u32),
    /// Output index of the fused programme.
    Expr(u32),
}

#[derive(Clone, Debug)]
struct WaveSource {
    value: WaveValue,
    rows: [(u32, f64); 2],
    n_rows: u8,
}

/// One step of an integration formula.
#[derive(Clone, Copy, Debug, Default)]
struct Coeffs {
    /// Coefficient of the present value in the companion model.
    a0: f64,
    /// Coefficient of the previous value in the history term.
    a1: f64,
    /// Coefficient of the value two steps back in the history term.
    a2: f64,
    /// Whether the trapezoidal previous-current/voltage term is active.
    trap: bool,
}

impl Coeffs {
    fn bdf1(h: f64) -> Self {
        Self {
            a0: 1.0 / h,
            a1: -1.0 / h,
            a2: 0.0,
            trap: false,
        }
    }

    fn trapezoidal(h: f64) -> Self {
        Self {
            a0: 2.0 / h,
            a1: -2.0 / h,
            a2: 0.0,
            trap: true,
        }
    }

    fn bdf2(h: f64, h_prev: f64) -> Self {
        let r = h / h_prev;
        Self {
            a0: (1.0 + 2.0 * r) / (h * (1.0 + r)),
            a1: -(1.0 + r) / h,
            a2: r * r / (h * (1.0 + r)),
            trap: false,
        }
    }

    fn for_step(method: TransientMethod, order: usize, h: f64, h_prev: f64) -> Self {
        if order <= 1 {
            // Every method bootstraps its first step with L-stable BDF-1; this
            // keeps the trapezoidal rule second-order on a discontinuous source
            // instead of inheriting an O(h) initial condition error.
            Self::bdf1(h)
        } else {
            match method {
                TransientMethod::BackwardEuler => Self::bdf1(h),
                TransientMethod::Trapezoidal => Self::trapezoidal(h),
                TransientMethod::Bdf2 => Self::bdf2(h, h_prev),
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.a0 == 0.0 && self.a1 == 0.0 && self.a2 == 0.0
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct NewtonStats {
    converged: u32,
    iters: [usize; 8],
    residuals: [f64; 8],
}

/// Per-call avalanche of time-dependent state, kept lane-strided.
#[derive(Default)]
struct StepBufs {
    vals: AlignedBuf,
    r: AlignedBuf,
    rhs: AlignedBuf,
    x_perm: AlignedBuf,
    inv: AlignedBuf,
    x: AlignedBuf,
    coeff: AlignedBuf,
    lin_base: AlignedBuf,
    lin_static: AlignedBuf,
    src: AlignedBuf,
    src_base: AlignedBuf,
    vars: AlignedBuf,
    outs: AlignedBuf,
    adj_outs: AlignedBuf,
    params_pad: AlignedBuf,
    x_prev: AlignedBuf,
    x_prev2: AlignedBuf,
    x_prev3: AlignedBuf,
    pred: AlignedBuf,
    cap_val: AlignedBuf,
    cap_hist: AlignedBuf,
    cap_i: AlignedBuf,
    ind_val: AlignedBuf,
    ind_hist: AlignedBuf,
    /// Coupled history voltages: `[2*mutual + 0/1][lane]`.
    mut_hist: AlignedBuf,
    /// Per-mutual `M` at the current step, lane-strided.
    mut_val: AlignedBuf,
    ind_v: AlignedBuf,
    /// `Q(x_n)` of every nonlinear charge, lane-strided.
    q_val: AlignedBuf,
    /// `Q(x_{n-1})`.
    q_prev: AlignedBuf,
    /// `Q(x_{n-2})`.
    q_prev2: AlignedBuf,
    /// Trapezoidal previous charge current `i_{Q,n-1}`.
    iq_prev: AlignedBuf,
    /// `a1 Q_{n-1} + a2 Q_{n-2} - [trap] i_{Q,n-1}`.
    q_hist: AlignedBuf,
    /// `i_{Q,n} = a0 Q(x_n) + q_hist`.
    q_i: AlignedBuf,
    /// Coeff of the present charge in the companion model (`a0`).
    charge_a0: f64,
    t: [f64; 8],
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
    adj_out_ptrs: Vec<*mut f64>,
    /// Pointer table for the device-row forward programme (which is narrower
    /// than `n_outs` when the charge block is split out).
    fwd_dev_ptrs: Vec<*mut f64>,
    /// Pointer table for the split-out charge programme.
    fwd_q_ptrs: Vec<*mut f64>,
    /// Staging buffer for the inline forward remainder's dense scatter.
    fwd_inline_scratch: Vec<f64>,
    /// Pointer table for the `reverse_base` half of the reverse block.
    rev_base_ptrs: Vec<*mut f64>,
    /// Pointer table for the parameter-partial half.
    rev_part_ptrs: Vec<*mut f64>,
}

impl StepBufs {
    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        slots: usize,
        n: usize,
        n_coeff: usize,
        n_inputs: usize,
        n_outs: usize,
        n_adj_outs: usize,
        n_params: usize,
        n_caps: usize,
        n_inds: usize,
        n_charges: usize,
        w: usize,
    ) {
        self.vals.ensure(slots * w);
        self.r.ensure((n + 1) * w);
        self.rhs.ensure(n * w);
        self.x_perm.ensure((n + 1) * w);
        self.inv.ensure(n * w);
        self.x.ensure((n + 1) * w);
        self.coeff.ensure(n_coeff.max(1) * w);
        self.lin_base.ensure(slots * w);
        self.lin_static.ensure(slots * w);
        self.src.ensure(n * w);
        self.src_base.ensure(n * w);
        self.vars.ensure(n_inputs.max(1) * w);
        self.outs.ensure(n_outs.max(1) * w);
        self.adj_outs.ensure(n_adj_outs.max(1) * w);
        self.params_pad.ensure(n_params.max(1) * w);
        self.x_prev.ensure((n + 1) * w);
        self.x_prev2.ensure((n + 1) * w);
        self.x_prev3.ensure(n * w);
        self.pred.ensure(n * w);
        self.cap_val.ensure(n_caps.max(1) * w);
        self.cap_hist.ensure(n_caps.max(1) * w);
        self.cap_i.ensure(n_caps.max(1) * w);
        self.ind_val.ensure(n_inds.max(1) * w);
        self.ind_hist.ensure(n_inds.max(1) * w);
        self.mut_hist.ensure(128);
        self.mut_val.ensure(64);
        self.ind_v.ensure(n_inds.max(1) * w);
        if n_charges > 0 {
            self.q_val.ensure(n_charges * w);
            self.q_prev.ensure(n_charges * w);
            self.q_prev2.ensure(n_charges * w);
            self.iq_prev.ensure(n_charges * w);
            self.q_hist.ensure(n_charges * w);
            self.q_i.ensure(n_charges * w);
        }
        let bits = self.vars.as_mut_slice().as_ptr();
        self.var_ptrs.clear();
        self.var_ptrs.reserve(n_inputs);
        for i in 0..n_inputs {
            // SAFETY: `i < n_inputs` and the buffer is `n_inputs * w` long.
            self.var_ptrs.push(unsafe { bits.add(i * w) });
        }
        let obits = self.outs.as_mut_slice().as_ptr();
        self.out_ptrs.clear();
        self.out_ptrs.reserve(n_outs);
        for i in 0..n_outs {
            // SAFETY: `i < n_outs` and the buffer is `n_outs * w` long.
            self.out_ptrs.push(unsafe { obits.add(i * w) as *mut f64 });
        }
        let abits = self.adj_outs.as_mut_slice().as_ptr();
        self.adj_out_ptrs.clear();
        self.adj_out_ptrs.reserve(n_adj_outs);
        for i in 0..n_adj_outs {
            // SAFETY: `i < n_adj_outs` and the buffer is `n_adj_outs * w` long.
            self.adj_out_ptrs
                .push(unsafe { abits.add(i * w) as *mut f64 });
        }
    }

    /// Sizes the fused reverse-program output buffer for the VJP pass only.
    fn ensure_adjoint(&mut self, n_adj_outs: usize, w: usize) {
        self.adj_outs.ensure(n_adj_outs.max(1) * w);
        let bits = self.adj_outs.as_mut_slice().as_ptr();
        self.adj_out_ptrs.clear();
        self.adj_out_ptrs.reserve(n_adj_outs);
        for i in 0..n_adj_outs {
            // SAFETY: `i < n_adj_outs` and the buffer is `n_adj_outs * w` long.
            self.adj_out_ptrs
                .push(unsafe { bits.add(i * w) as *mut f64 });
        }
    }
}

/// Reusable reverse-pass storage: the full state trajectory plus the two
/// lagged adjoint / reactive co-state vectors.
#[derive(Default)]
struct AdjointScratch {
    hist: AlignedBuf,
    lam_cur: AlignedBuf,
    lam_next: AlignedBuf,
    lam_next2: AlignedBuf,
    mu_cur: AlignedBuf,
    mu_next: AlignedBuf,
    base_common: AlignedBuf,
    base_step1: AlignedBuf,
    coefs: AlignedBuf,
    a_lin: AlignedBuf,
    a_reac: AlignedBuf,
    a_rhs: AlignedBuf,
    grad_vec: AlignedBuf,
    dloss: AlignedBuf,
    /// Charge co-state buffers, grouped so the reverse pass can borrow them
    /// independently of the per-step loss cotangent.
    q: ChargeState,
}

/// Charge adjoint co-state buffers (all lane-strided per charge).
#[derive(Default)]
struct ChargeState {
    /// `s_{Q,n+1}` / `s_{Q,n+2}` branch co-states.
    s_next: AlignedBuf,
    s_next2: AlignedBuf,
    s_cur: AlignedBuf,
    /// Trapezoidal charge co-state `mu_{Q,n}` / `mu_{Q,n+1}`.
    mu_next: AlignedBuf,
    mu_cur: AlignedBuf,
    /// Per-step `Q_x^T` scatter coefficient (charge-major).
    coef: AlignedBuf,
    /// Effective parameter weight `eta_n` / `eta_0`.
    eta: AlignedBuf,
    eta0: AlignedBuf,
}

struct TransientWorkerScratch {
    block: StepBufs,
    scalar: StepBufs,
    adj: AdjointScratch,
}

impl Default for TransientWorkerScratch {
    fn default() -> Self {
        Self {
            block: StepBufs::default(),
            scalar: StepBufs::default(),
            adj: AdjointScratch::default(),
        }
    }
}

thread_local! {
    /// Scratch for the shape-templated forward rows.
    static TPL_FWD_EVAL: std::cell::RefCell<crate::device_template::ForwardEvalScratch> =
        const { std::cell::RefCell::new(crate::device_template::ForwardEvalScratch::new()) };
    static TRAN_WORKER: RefCell<TransientWorkerScratch> = RefCell::new(TransientWorkerScratch::default());
}

fn with_worker<R>(f: impl FnOnce(&mut TransientWorkerScratch) -> R) -> R {
    TRAN_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

/// Diagnostic backend override: `ZYM_TRANSIENT_SIMD` with the shared
/// `off|scalar|avx2|avx512|auto` grammar.
fn transient_mode(mode: SimdMode) -> SimdMode {
    if mode != SimdMode::Auto {
        return mode;
    }
    static ENV: std::sync::OnceLock<SimdMode> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| SimdMode::from_env("ZYM_TRANSIENT_SIMD"))
}

// ----------------------------------------------------------------------
// The compiled plan
// ----------------------------------------------------------------------

/// A compiled nonlinear transient plan.
pub struct NonlinearTransientPlan {
    n: usize,
    n_nodes: usize,
    slots: usize,
    fill: usize,
    config: TransientConfig,
    plan: SparseLuPlan,
    u_off: Vec<u32>,
    u_col: Vec<u32>,
    u_slot: Vec<u32>,
    l_off: Vec<u32>,
    l_op: Vec<u32>,
    linear: Vec<LinearStamp>,
    rhs_stamps: Vec<RhsStamp>,
    diag_slots: Vec<usize>,
    matrix: Vec<(u32, u32, u32)>,
    n_coeff: usize,
    caps: Vec<CapacitorPlan>,
    inductors: Vec<InductorPlan>,
    mutuals: Vec<MutualPlan>,
    waves: Vec<WaveSource>,
    waveform_snapshot: Vec<Waveform>,
    program: FlatProgram,
    inputs: Vec<TInputRef>,
    n_outs: usize,
    current_stamps: Vec<CurrentStamp>,
    jac_stamps: Vec<JacStamp>,
    reverse_jac_stamps: Vec<JacStamp>,
    n_params: usize,
    param_names: Vec<String>,
    param_symbols: Vec<SymbolId>,
    /// Shape-templated forward rows (Batch C12h §1.5).
    templated_forward: Option<crate::device_template::TemplatedForward>,
    /// Dense output index of each inline forward row (empty = identity).
    fwd_inline_map: Vec<u32>,
    /// `node -> MNA unknown`, for the shape-body port gather.
    fwd_node_unknown: Vec<u32>,
    /// `[dense forward output] -> [reverse programme column]`, for the
    /// placeholder overwrite. `reverse_base` is *not* the identity prefix of
    /// `outputs`: the charge partials are appended after the device rows, so a
    /// contiguous copy would misalign every row past the device block.
    rev_dense_to_col: Vec<u32>,
    /// Forward programme over the charge block (`Q` and `dQ/dv_j`). The device
    /// rows live in `program`; splitting keeps each inside the SSA space.
    charge_program: FlatProgram,
    /// Dense output index of `charge_program`'s first row.
    charge_program_base: u32,
    /// Reverse programme over `reverse_base` only (the `dI/dv` rows).
    ///
    /// Split from [`Self::rev_partial_program`] because the two halves are each
    /// well inside `zym_jit`'s 16-bit SSA space while their *sum* is not: at 50
    /// devices they are 416 and 256 outputs, and a single fused programme
    /// exceeds `65,536` operations.
    adjoint_program: crate::adjoint::AdjointProgram,
    /// Number of `reverse_base` outputs (the offset of the first partial).
    rev_base_outs: usize,
    /// Total reverse output columns: `rev_base_outs + partials`.
    rev_total_outs: usize,
    /// Reverse programme over the parameter partials (`dI/dp`, `dQ/dp`), writing
    /// into the columns after the base outputs.
    rev_partial_program: crate::adjoint::AdjointProgram,
    n_devices: usize,
    adj_lin_plans: Vec<crate::adjoint::LinearBranchPlan>,
    adj_reac_plans: Vec<crate::adjoint::ReactiveBranchPlan>,
    adj_lin_kernels: Vec<crate::adjoint_kernels::LinKernel>,
    adj_reac_kernels: Vec<crate::adjoint_kernels::ReacKernel>,
    mutual_grad_plans: Vec<MutualGradPlan>,
    adj_mut_mt_kernels: Vec<crate::adjoint_kernels::MtKernel>,
    adj_rhs_meta: Vec<(u32, f64)>,
    adj_rhs_kernels: Vec<crate::adjoint_kernels::RhsKernel>,
    adj_nl_kernels: Vec<crate::adjoint_kernels::NlKernel>,
    adj_mt_kernels: Vec<crate::adjoint_kernels::MtKernel>,
    adj_mu_kernels: Vec<crate::adjoint_kernels::MuKernel>,
    /// Fused-programme output index of `Q(x_n)` per charge.
    charge_outs: Vec<u32>,
    /// KCL rows the charge current is injected into.
    charge_rows: Vec<crate::charge_kernels::ChargeRow>,
    /// Forward `alpha_0 * dQ/dv` Jacobian stamps.
    charge_jac: Vec<crate::charge_kernels::ChargeJacStamp>,
    /// Reverse `dQ/dv` Jacobian stamps (indices into the reverse programme).
    rev_charge_jac: Vec<crate::charge_kernels::ChargeJacStamp>,
    /// `s_q = lambda[out_p] - lambda[out_n]` row pairs.
    charge_biases: Vec<crate::charge_kernels::ChargeBias>,
    /// `Q_x^T` scatter entries for the reverse RHS.
    rev_qx_rhs: Vec<crate::charge_kernels::QxKernel>,
    /// `Q_p` parameter-partial contraction entries.
    rev_qp: Vec<crate::charge_kernels::QpKernel>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx2: Option<std::sync::Arc<zym_jit::NativeKernel>>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx512: Option<std::sync::Arc<zym_jit::NativeKernel>>,
}

impl std::fmt::Debug for NonlinearTransientPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NonlinearTransientPlan")
            .field("unknowns", &self.n)
            .field("slots", &self.slots)
            .field("fill", &self.fill)
            .field("outputs", &self.n_outs)
            .field("params", &self.n_params)
            .field("caps", &self.caps.len())
            .field("inductors", &self.inductors.len())
            .field("waveforms", &self.waves.len())
            .finish()
    }
}

impl NonlinearTransientPlan {
    /// Compiles the merged topology, reactive companion stamps, fused symbolic
    /// Jacobian and symbolic waveforms once.
    pub fn compile(
        netlist: &crate::NonlinearNetlist,
        config: TransientConfig,
    ) -> Result<Self, CircuitError> {
        let n = netlist.net().unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        let n_nodes = netlist.net().nodes() as usize - 1;
        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        for i in 0..n_nodes {
            pattern[i].insert(i);
        }

        // Waveform sources replace their element's static RHS value.
        let n_elements = netlist.net().elements().len();
        let mut skip_rhs = vec![false; n_elements];
        for &(element, _) in netlist.waveforms() {
            if element >= n_elements {
                return Err(CircuitError::Shape(format!(
                    "waveform attached to missing element {element}"
                )));
            }
            skip_rhs[element] = true;
        }

        let mut linear: Vec<LinearStamp> = Vec::new();
        let mut rhs_stamps: Vec<RhsStamp> = Vec::new();
        let mut reactive_stamps = ReactiveStamps::default();
        {
            let mut add_pattern = |row: usize, col: usize| {
                if row < n && col < n {
                    pattern[row].insert(col);
                }
            };
            compile_linear_stamps(
                netlist,
                &mut linear,
                &mut rhs_stamps,
                Some(&mut reactive_stamps),
                &skip_rhs,
                &mut add_pattern,
            )?;
        }

        // ------------------------------------------------------------------
        // Symbolic Jacobian + waveform fusion
        // ------------------------------------------------------------------
        let arena = netlist.arena();
        let mut outputs: Vec<ExprId> = Vec::new();
        let mut current_stamps: Vec<CurrentStamp> = Vec::new();
        let mut jac_positions: Vec<(u32, u32, u32, bool)> = Vec::new();
        let mut used_nodes: BTreeSet<u32> = BTreeSet::new();
        // Devices whose `I_d` / `dI/dv_j` rows the shape template supplies. The
        // helper only marks a device when **every** one of its ports has a body
        // row, so the inline placeholder can never leave a real row unfilled.
        // Devices whose rows the shape bodies supply. Switched on together with
        // `templated_forward` below: a placeholder row only becomes valid once
        // the body fills it.
        let skip_inline_devices: Vec<bool> = if crate::dc_ac_adjoint::template_instancing_enabled()
        {
            crate::device_template::templated_forward_devices(netlist)
        } else {
            vec![false; netlist.devices().len()]
        };
        // `(device, Some(port))` for `dI/dv_j`, `(device, None)` for `I_d`.
        let mut fwd_owner: Vec<(u32, Option<u32>)> =
            Vec::with_capacity(netlist.devices().len() * 4);
        for (dev_index, device) in netlist.devices().iter().enumerate() {
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(device.ports.len());
            for &(cp, cn) in &device.ports {
                let expr = if cp == cn {
                    ExprId::ZERO
                } else {
                    let vp = netlist.node_expr(cp);
                    let vn = netlist.node_expr(cn);
                    netlist.sub(vp, vn)
                };
                if cp != GND {
                    used_nodes.insert(cp.0);
                }
                if cn != GND {
                    used_nodes.insert(cn.0);
                }
                pairs.push((netlist.port_symbol(pairs.len()), expr));
            }
            let templated_this = skip_inline_devices.get(dev_index).copied().unwrap_or(false);
            let current = if templated_this {
                ExprId::ZERO
            } else {
                zym_rules::simplify_fast(arena, zym_rules::subs(arena, device.current, &pairs))
            };
            let current_idx = outputs.len() as u32;
            outputs.push(current);
            fwd_owner.push((dev_index as u32, None));
            let out_p = netlist.net().node_unknown(device.out_p).map(|u| u as u32);
            let out_n = netlist.net().node_unknown(device.out_n).map(|u| u as u32);
            if let Some(row) = out_p {
                current_stamps.push(CurrentStamp {
                    row,
                    out_idx: current_idx,
                    negate: false,
                });
            }
            if let Some(row) = out_n {
                current_stamps.push(CurrentStamp {
                    row,
                    out_idx: current_idx,
                    negate: true,
                });
            }
            for (j, &(cp, cn)) in device.ports.iter().enumerate() {
                let deriv = if templated_this {
                    ExprId::ZERO
                } else {
                    let raw = zym_rules::diff(arena, device.current, netlist.port_symbol(j));
                    let raw = zym_rules::simplify_fast(arena, raw);
                    zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs))
                };
                let out_idx = outputs.len() as u32;
                outputs.push(deriv);
                fwd_owner.push((dev_index as u32, Some(j as u32)));
                let mut push = |node: Option<u32>, col: NodeId, negate: bool| {
                    if let (Some(row), Some(col_unk)) =
                        (node, netlist.net().node_unknown(col).map(|u| u as u32))
                    {
                        jac_positions.push((out_idx, row, col_unk, negate));
                    }
                };
                push(out_p, cp, false);
                push(out_p, cn, true);
                push(out_n, cp, true);
                push(out_n, cn, false);
            }
        }
        for &(_, row, col, _) in &jac_positions {
            pattern[row as usize].insert(col as usize);
        }

        // ------------------------------------------------------------------
        // Charge-conserving nonlinear capacitors
        // ------------------------------------------------------------------
        // `Q(x_n)` and every `dQ/dv_j` are fused into the *same* forward
        // programme as the device currents, so a diode's `exp(Vd/nVt)` is
        // shared between its current, its junction charge and its diffusion
        // charge. With no charges registered this whole block is empty and
        // the forward/adjoint loops below take their original path.
        let mut charge_outs: Vec<u32> = Vec::new();
        let mut charge_rows: Vec<crate::charge_kernels::ChargeRow> = Vec::new();
        let mut charge_jac_pos: Vec<(u32, u32, u32, f64)> = Vec::new();
        let mut charge_deriv_outs: Vec<u32> = Vec::new();
        let mut charge_biases: Vec<crate::charge_kernels::ChargeBias> = Vec::new();
        let charge_zero_slot = n as u32;
        for (qi, charge) in netlist.charges().iter().enumerate() {
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(charge.ports.len());
            for &(cp, cn) in &charge.ports {
                let expr = if cp == cn {
                    ExprId::ZERO
                } else {
                    let vp = netlist.node_expr(cp);
                    let vn = netlist.node_expr(cn);
                    netlist.sub(vp, vn)
                };
                if cp != GND {
                    used_nodes.insert(cp.0);
                }
                if cn != GND {
                    used_nodes.insert(cn.0);
                }
                pairs.push((netlist.port_symbol(pairs.len()), expr));
            }
            let q = zym_rules::simplify_fast(arena, zym_rules::subs(arena, charge.charge, &pairs));
            let q_out = outputs.len() as u32;
            outputs.push(q);
            fwd_owner.push((u32::MAX, None));
            charge_outs.push(q_out);
            let out_p = netlist.net().node_unknown(charge.out_p).map(|u| u as u32);
            let out_n = netlist.net().node_unknown(charge.out_n).map(|u| u as u32);
            if let Some(row) = out_p {
                charge_rows.push(crate::charge_kernels::ChargeRow {
                    charge: qi as u32,
                    row,
                    sign: 1.0,
                });
            }
            if let Some(row) = out_n {
                charge_rows.push(crate::charge_kernels::ChargeRow {
                    charge: qi as u32,
                    row,
                    sign: -1.0,
                });
            }
            charge_biases.push(crate::charge_kernels::ChargeBias {
                la: out_p.unwrap_or(charge_zero_slot),
                lb: out_n.unwrap_or(charge_zero_slot),
            });
            for (j, &(cp, cn)) in charge.ports.iter().enumerate() {
                let raw = zym_rules::diff(arena, charge.charge, netlist.port_symbol(j));
                let raw = zym_rules::simplify_fast(arena, raw);
                let deriv = zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs));
                let out_idx = outputs.len() as u32;
                outputs.push(deriv);
                fwd_owner.push((u32::MAX, None));
                charge_deriv_outs.push(out_idx);
                for &(row_node, rs) in &[(charge.out_p, 1.0f64), (charge.out_n, -1.0f64)] {
                    let Some(row) = netlist.net().node_unknown(row_node).map(|u| u as u32) else {
                        continue;
                    };
                    for &(col_node, cs) in &[(cp, 1.0f64), (cn, -1.0f64)] {
                        let Some(col) = netlist.net().node_unknown(col_node).map(|u| u as u32)
                        else {
                            continue;
                        };
                        pattern[row as usize].insert(col as usize);
                        charge_jac_pos.push((out_idx, row, col, rs * cs));
                    }
                }
            }
        }

        // Waveform sources: host-evaluated or fused symbolic outputs.
        let mut waves: Vec<WaveSource> = Vec::new();
        let mut waveform_snapshot: Vec<Waveform> = Vec::new();
        let mut time_syms: Vec<SymbolId> = Vec::new();
        for &(element_index, ref waveform) in netlist.waveforms() {
            let element = &netlist.net().elements()[element_index];
            let value = match waveform {
                Waveform::Expr { expr, time_sym } => {
                    if !time_syms.contains(time_sym) {
                        time_syms.push(*time_sym);
                    }
                    let out_idx = outputs.len() as u32;
                    outputs.push(*expr);
                    fwd_owner.push((u32::MAX, None));
                    WaveValue::Expr(out_idx)
                }
                other => {
                    let index = waveform_snapshot.len() as u32;
                    waveform_snapshot.push(other.clone());
                    WaveValue::Host(index)
                }
            };
            let mut rows = [(0u32, 0.0f64); 2];
            let mut n_rows = 0u8;
            match element {
                Element::Vsrc { branch, .. } => {
                    rows[0] = (netlist.net().branch_unknown(*branch) as u32, 1.0);
                    n_rows = 1;
                }
                Element::Isrc { p, n: q, .. } => {
                    if let Some(i) = netlist.net().node_unknown(*p) {
                        rows[n_rows as usize] = (i as u32, -1.0);
                        n_rows += 1;
                    }
                    if let Some(i) = netlist.net().node_unknown(*q) {
                        rows[n_rows as usize] = (i as u32, 1.0);
                        n_rows += 1;
                    }
                }
                _ => {
                    return Err(CircuitError::Unsupported(
                        "waveforms are only supported on Vsrc / Isrc elements".into(),
                    ))
                }
            }
            waves.push(WaveSource {
                value,
                rows,
                n_rows,
            });
        }

        // ------------------------------------------------------------------
        // Input layout: node voltages, parameters, then time symbols.
        // ------------------------------------------------------------------
        let mut input_symbols: Vec<SymbolId> = Vec::new();
        let mut inputs: Vec<TInputRef> = Vec::new();
        let mut seen_syms: HashSet<u32> = HashSet::new();
        let mut param_names = netlist.param_names().to_vec();
        let mut param_symbols = netlist.param_symbols().to_vec();
        let node_sym_prefix = "__zym_dc_v";
        for &node in &used_nodes {
            let sym = netlist.node_symbol(NodeId(node));
            input_symbols.push(sym);
            seen_syms.insert(sym.0);
            if let Some(unknown) = netlist.net().node_unknown(NodeId(node)) {
                inputs.push(TInputRef::Node(unknown as u32));
            }
        }
        // Templated devices leave `ExprId::ZERO` placeholders in `outputs`, but
        // `adjoint::device_partials` differentiates the *card* expression, so
        // every parameter it references must still be in the fused layout.
        // Seed the walk from each device current with its port symbols
        // substituted — walking the raw card would treat the port placeholders
        // as parameters and inflate the corner layout.
        let mut layout_roots: Vec<ExprId> = outputs.clone();
        for device in netlist.devices() {
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(device.ports.len());
            for &(cp, cn) in &device.ports {
                let expr = if cp == cn {
                    ExprId::ZERO
                } else {
                    netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
                };
                pairs.push((netlist.port_symbol(pairs.len()), expr));
            }
            layout_roots.push(zym_rules::simplify_fast(
                arena,
                zym_rules::subs(arena, device.current, &pairs),
            ));
        }
        for out in &layout_roots {
            for sym in zym_rules::free_symbols(arena, *out) {
                if seen_syms.contains(&sym.0) {
                    continue;
                }
                let name = arena.symbols.name(sym);
                if let Some(node) = name
                    .strip_prefix(node_sym_prefix)
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    if let Some(unknown) = netlist.net().node_unknown(NodeId(node)) {
                        input_symbols.push(sym);
                        seen_syms.insert(sym.0);
                        inputs.push(TInputRef::Node(unknown as u32));
                    }
                    continue;
                }
                if let Some(k) = time_syms.iter().position(|&t| t.0 == sym.0) {
                    input_symbols.push(sym);
                    seen_syms.insert(sym.0);
                    inputs.push(TInputRef::Time(k as u32));
                    continue;
                }
                let index = match netlist.param_lookup(sym) {
                    Some(index) => index,
                    None => {
                        let index = param_names.len();
                        let name = arena.symbols.name(sym).to_string();
                        param_names.push(name);
                        param_symbols.push(sym);
                        index
                    }
                };
                input_symbols.push(sym);
                seen_syms.insert(sym.0);
                inputs.push(TInputRef::Param(index as u32));
            }
        }

        // Shape-templated forward rows (§1.5): one body per equation shape,
        // lane-packed over instances, replacing the per-device `I_d` /
        // `dI/dv_j` trees entirely when every device of the shape is covered.
        let tpl_fwd = if crate::dc_ac_adjoint::template_instancing_enabled() {
            crate::device_template::build_templated_forward(netlist, &fwd_owner)
        } else {
            None
        };
        // §1.5: the shape bodies replace each templated device's dense
        // `I_d` / `dI/dv_j` rows. Those dense slots stay in the layout as
        // `ExprId::ZERO` placeholders so every downstream index keeps its
        // meaning; the forward pass fills them from the bodies and the reverse
        // pass scatters them through `rev_dense_to_col` into the reverse block
        // before each step's Jacobian rebuild. The reverse loop has to
        // re-evaluate the forward rows for the *current* history point first —
        // otherwise every reverse step linearises about the final forward
        // iterate, which cost a systematic 2.1e-3 VJP error.
        let templated_forward: Option<crate::device_template::TemplatedForward> = tpl_fwd;
        let covered: Vec<bool> = match &templated_forward {
            Some(t) => {
                let mut c = vec![false; outputs.len()];
                for &(_, _, _, out) in &t.rows {
                    if let Some(slot) = c.get_mut(out as usize) {
                        *slot = true;
                    }
                }
                c
            }
            None => vec![false; outputs.len()],
        };
        let fwd_inline_map: Vec<u32> = covered
            .iter()
            .enumerate()
            .filter(|(_, c)| !**c)
            .map(|(i, _)| i as u32)
            .collect();
        // `node -> fused input column`, not `node -> unknown`: the shape bodies
        // gather from the fused block, which `fill_program_vars` has already
        // populated at the point the forward programme runs. Reading `b.x`
        // instead sees an all-zero state on the first evaluation, before
        // `prepare_block` seeds it.
        let fwd_node_unknown: Vec<u32> = {
            let mut v = vec![u32::MAX; netlist.net().nodes() as usize];
            for (col, input) in inputs.iter().enumerate() {
                if let TInputRef::Node(u) = *input {
                    for node in 0..netlist.net().nodes() {
                        if netlist.net().node_unknown(NodeId(node)) == Some(u as usize) {
                            if let Some(slot) = v.get_mut(node as usize) {
                                *slot = col as u32;
                            }
                        }
                    }
                }
            }
            v
        };

        // The fused forward programme is split at the charge block: at 50
        // devices the device rows and the charge rows are each inside
        // `zym_jit`'s 16-bit SSA space while their sum is not.
        let charge_split = charge_outs.first().copied().unwrap_or(outputs.len() as u32) as usize;
        let compile_part = |slice: &[ExprId]| -> Result<FlatProgram, CircuitError> {
            if slice.is_empty() {
                return Ok(FlatProgram::default());
            }
            let compiler = zym_jit::Compiler::new(zym_jit::CompileConfig::default());
            let p = compiler
                .compile_multi(arena, slice, &input_symbols, &[])
                .map_err(CircuitError::Jit)?;
            if p.n_inputs != inputs.len() || p.n_outputs() != slice.len() {
                return Err(CircuitError::Shape(
                    "fused transient programme input/output mismatch".into(),
                ));
            }
            Ok(p)
        };
        // The device programme carries only the rows the shape bodies do not,
        // and `fwd_inline_map` scatters them back into the dense layout.
        let device_inline: Vec<ExprId> = if templated_forward.is_some() {
            // Device rows the shape bodies do not serve (a fourth port, or a
            // non-templatable device); the charge block stays in its own
            // programme below.
            fwd_inline_map
                .iter()
                .filter(|&&i| (i as usize) < charge_split)
                .map(|&i| outputs[i as usize])
                .collect()
        } else {
            outputs[..charge_split].to_vec()
        };
        let device_inline_map: Vec<u32> = if templated_forward.is_some() {
            fwd_inline_map
                .iter()
                .copied()
                .filter(|&i| (i as usize) < charge_split)
                .collect()
        } else {
            Vec::new()
        };
        let program = compile_part(&device_inline)?;
        let charge_program = compile_part(&outputs[charge_split..])?;
        let charge_program_base = charge_split as u32;

        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        let (native_avx2, native_avx512) = if outputs.is_empty() {
            (None, None)
        } else {
            let avx2 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx2,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(std::sync::Arc::new);
            let avx512 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx512,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(std::sync::Arc::new);
            (avx2, avx512)
        };

        // ------------------------------------------------------------------
        // Exact parameter partials (adjoint engine).
        // ------------------------------------------------------------------
        // Rebuild the Jacobian in the reverse pass from the port-derivative
        // outputs only; the current outputs are residual-only.
        let mut reverse_index: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        let mut reverse_base: Vec<ExprId> = Vec::new();
        // `[dense output] -> [reverse column]` for the device rows, so the
        // placeholder overwrite scatters into the right columns.
        let mut rev_dense_to_col_seed: Vec<u32> = Vec::new();
        for &(out_idx, _, _, _) in &jac_positions {
            if !reverse_index.contains_key(&out_idx) {
                reverse_index.insert(out_idx, reverse_base.len() as u32);
                rev_dense_to_col_seed.push(out_idx);
                reverse_base.push(outputs[out_idx as usize]);
            }
        }
        // Nonlinear charges: every `dQ/dv_j` is a reverse-programme base
        // output (the summation-by-parts pass evaluates it exactly once per
        // step, at `x_n` only).
        let mut charge_rev_index: Vec<u32> = Vec::with_capacity(charge_deriv_outs.len());
        let mut charge_out_to_rev: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        #[allow(unused_mut)]
        let mut charge_of_out: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        for (q, &out_idx) in charge_deriv_outs.iter().enumerate() {
            let rev = reverse_base.len() as u32;
            charge_rev_index.push(rev);
            charge_out_to_rev.insert(out_idx, rev);
            // Charge rows also live in `reverse_base`, so the placeholder
            // overwrite needs their dense index too.
            rev_dense_to_col_seed.push(out_idx);
            reverse_base.push(outputs[out_idx as usize]);
            let _ = q;
        }
        {
            // `charge_deriv_outs` is port-major per charge: recover the charge
            // index for each compiled derivative output.
            let mut cursor = 0usize;
            for (qi, charge) in netlist.charges().iter().enumerate() {
                for _ in 0..charge.ports.len() {
                    charge_of_out.insert(charge_deriv_outs[cursor], qi as u32);
                    cursor += 1;
                }
            }
        }
        let (mut adjoint_outputs, mut adjoint_stamps) =
            crate::adjoint::device_partials(netlist, &param_symbols);
        for wave in &waves {
            if let WaveValue::Expr(out_idx) = wave.value {
                let base = adjoint_outputs.len() as u32;
                let (outputs, stamps) = crate::adjoint::waveform_partials(
                    arena,
                    outputs[out_idx as usize],
                    &wave.rows[..wave.n_rows as usize],
                    &param_symbols,
                    base,
                );
                adjoint_outputs.extend(outputs);
                adjoint_stamps.extend(stamps);
            }
        }
        // Charge parameter partials `Q_p = dQ/dp`: their contraction weight is
        // the effective charge co-state `eta`, not a node adjoint, so they are
        // accumulated by `charge_kernels::accum_qp` instead of `accum_nl`.
        let mut charge_qp_stamps: Vec<crate::adjoint::QpStamp> = Vec::new();
        if !netlist.charges().is_empty() {
            let base = adjoint_outputs.len() as u32;
            let (outputs, stamps) = crate::adjoint::charge_partials(netlist, &param_symbols);
            adjoint_outputs.extend(outputs);
            charge_qp_stamps = stamps
                .into_iter()
                .map(|mut st| {
                    st.out_idx += base;
                    st
                })
                .collect();
        }
        let adjoint_base = reverse_base.len() as u32;
        for stamp in &mut adjoint_stamps {
            stamp.out_idx += adjoint_base;
        }
        let mut charge_qp_kernels: Vec<crate::charge_kernels::QpKernel> =
            Vec::with_capacity(charge_qp_stamps.len());
        for st in &charge_qp_stamps {
            charge_qp_kernels.push(crate::charge_kernels::QpKernel {
                charge: st.charge,
                param: st.param,
                out_idx: st.out_idx + adjoint_base,
            });
        }
        // Two programmes, not one. Each half fits the 16-bit SSA space on its
        // own; their sum does not at 50 devices (416 + 256 outputs).
        let adjoint_program = crate::adjoint::AdjointProgram::compile(
            arena,
            &reverse_base,
            &[],
            &input_symbols,
            !reverse_base.is_empty(),
        )
        .map_err(|e| e)?;
        let rev_partial_program = crate::adjoint::AdjointProgram::compile(
            arena,
            &[],
            &crate::adjoint::untag(&adjoint_outputs),
            &input_symbols,
            false,
        )
        .map_err(|e| e)?;
        let rev_base_outs = adjoint_program.output_count();
        let n_devices = netlist.devices().len();
        let adjoint_rhs = crate::adjoint::rhs_param_derivs(&rhs_stamps);
        // ------------------------------------------------------------------
        // One ordering + one static factorisation schedule for all corners.
        // ------------------------------------------------------------------
        if pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = markowitz_order(&pattern, n);
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let plan = compile_with_ordering(&pattern, &ordering).ok_or(CircuitError::Singular)?;
        let slot_of: std::collections::HashMap<(usize, usize), usize> = plan
            .input_map
            .iter()
            .map(|&(r, c, slot)| ((r, c), slot))
            .collect();
        let slot = |r: u32, c: u32| -> Result<u32, CircuitError> {
            slot_of
                .get(&(r as usize, c as usize))
                .copied()
                .map(|s| s as u32)
                .ok_or_else(|| {
                    CircuitError::Shape(format!(
                        "transient stamp ({r}, {c}) outside compiled pattern"
                    ))
                })
        };
        for stamp in &mut linear {
            stamp.slot = slot(stamp.row, stamp.col)?;
        }
        let mut linear_entries = Vec::with_capacity(linear.len());
        for (index, stamp) in linear.iter().enumerate() {
            linear_entries.push((stamp.row, stamp.col, index as u32));
        }
        let jac_stamps: Vec<JacStamp> = jac_positions
            .iter()
            .map(|&(out_idx, row, col, negate)| {
                Ok(JacStamp {
                    out_idx,
                    slot: slot(row, col)?,
                    negate,
                })
            })
            .collect::<Result<_, CircuitError>>()?;
        let reverse_jac_stamps: Vec<JacStamp> = jac_positions
            .iter()
            .map(|&(out_idx, row, col, negate)| {
                Ok(JacStamp {
                    out_idx: reverse_index[&out_idx],
                    slot: slot(row, col)?,
                    negate,
                })
            })
            .collect::<Result<_, CircuitError>>()?;
        let diag_slots: Vec<usize> = (0..n_nodes)
            .filter_map(|i| slot_of.get(&(i, i)).copied())
            .collect();
        if diag_slots.len() != n_nodes {
            return Err(CircuitError::Singular);
        }
        // Forward / reverse `alpha_0 dQ/dv` stamps, plus the reverse-pass
        // `Q_x^T s` scatter descriptors.
        let mut charge_jac: Vec<crate::charge_kernels::ChargeJacStamp> =
            Vec::with_capacity(charge_jac_pos.len());
        for &(out_idx, row, col, sign) in &charge_jac_pos {
            charge_jac.push(crate::charge_kernels::ChargeJacStamp {
                out_idx,
                slot: slot(row, col)?,
                sign,
            });
        }
        let mut rev_charge_jac: Vec<crate::charge_kernels::ChargeJacStamp> =
            Vec::with_capacity(charge_jac_pos.len());
        let mut rev_qx_rhs: Vec<crate::charge_kernels::QxKernel> =
            Vec::with_capacity(charge_jac_pos.len());
        for &(out_idx, row, col, sign) in &charge_jac_pos {
            let rev = charge_out_to_rev[&out_idx];
            rev_charge_jac.push(crate::charge_kernels::ChargeJacStamp {
                out_idx: rev,
                slot: slot(row, col)?,
                sign,
            });
        }
        // Reverse-pass history scatter `Q_x^T s`. The cotangent of
        // `a_k Q(x_{n-k})` is the *gradient* of `Q` times the charge
        // co-state, so each port derivative is scattered to the row of its
        // own terminal (`+` at `cp`, `-` at `cn`). Using the Jacobian rows
        // (`out_p`/`out_n`) instead would fold every port into the output
        // rows and cancel multi-terminal (transcapacitance) contributions.
        {
            let mut cursor = 0usize;
            for (qi, charge) in netlist.charges().iter().enumerate() {
                for &(cp, cn) in charge.ports.iter() {
                    let out_idx = charge_deriv_outs[cursor];
                    cursor += 1;
                    let rev = charge_out_to_rev[&out_idx];
                    for &(node, sign) in &[(cp, 1.0f64), (cn, -1.0f64)] {
                        let Some(row) = netlist.net().node_unknown(node).map(|u| u as u32) else {
                            continue;
                        };
                        rev_qx_rhs.push(crate::charge_kernels::QxKernel {
                            charge: qi as u32,
                            row,
                            out_idx: rev,
                            sign,
                        });
                    }
                }
            }
        }

        // ------------------------------------------------------------------
        // Coefficient table: static linear stamps first, then reactive ones.
        // ------------------------------------------------------------------
        let mut matrix: Vec<(u32, u32, u32)> = linear_entries.clone();
        let mut n_coeff = linear.len();

        let mut caps: Vec<CapacitorPlan> = Vec::with_capacity(reactive_stamps.caps.len());
        for cap in &reactive_stamps.caps {
            let mut terms = [(0u32, 0.0f64, 0u32); 4];
            for t in 0..cap.n_terms as usize {
                let (row, col, sign) = cap.terms[t];
                let coeff = n_coeff as u32;
                n_coeff += 1;
                let s = slot(row, col)?;
                terms[t] = (s, sign, coeff);
                matrix.push((row, col, coeff));
            }
            caps.push(CapacitorPlan {
                p_unk: cap.p_unk,
                n_unk: cap.n_unk,
                terms,
                n_terms: cap.n_terms,
                history: cap.history,
                n_history: cap.n_history,
                value: cap.value,
            });
        }

        let mut inductors: Vec<InductorPlan> = Vec::with_capacity(reactive_stamps.inductors.len());
        for ind in &reactive_stamps.inductors {
            let coeff = n_coeff as u32;
            n_coeff += 1;
            let diag_slot = slot(ind.diag_row, ind.diag_row)?;
            matrix.push((ind.diag_row, ind.diag_row, coeff));
            inductors.push(InductorPlan {
                value: ind.value,
                diag_slot,
                coeff,
                history_row: ind.history_row,
                branch: ind.diag_row,
            });
        }

        let mut mutuals: Vec<MutualPlan> = Vec::with_capacity(reactive_stamps.mutuals.len());
        for mutual in &reactive_stamps.mutuals {
            let coeff_ab = n_coeff as u32;
            n_coeff += 1;
            let coeff_ba = n_coeff as u32;
            n_coeff += 1;
            let slot_ab = slot(mutual.branch_a, mutual.branch_b)?;
            let slot_ba = slot(mutual.branch_b, mutual.branch_a)?;
            matrix.push((mutual.branch_a, mutual.branch_b, coeff_ab));
            matrix.push((mutual.branch_b, mutual.branch_a, coeff_ba));
            let ind_a = inductors
                .iter()
                .position(|ind| ind.branch == mutual.branch_a)
                .ok_or_else(|| {
                    CircuitError::Shape("mutual winding is not in the reactive plan".into())
                })? as u32;
            let ind_b = inductors
                .iter()
                .position(|ind| ind.branch == mutual.branch_b)
                .ok_or_else(|| {
                    CircuitError::Shape("mutual winding is not in the reactive plan".into())
                })? as u32;
            mutuals.push(MutualPlan {
                k: mutual.k,
                la: mutual.la,
                lb: mutual.lb,
                row_a: mutual.branch_a,
                row_b: mutual.branch_b,
                slot_ab,
                slot_ba,
                coeff_ab,
                coeff_ba,
                ind_a,
                ind_b,
            });
        }

        let mut adjoint_reactive = Vec::new();
        for (index, cap) in caps.iter().enumerate() {
            match cap.value {
                // `Scaled` is folded into a plain `Param` with the coefficient in
                // the stamp's `sign` by `compile_linear_stamps`.
                LinValue::Scaled { .. } => {}
                LinValue::Param {
                    index: param,
                    inverse,
                } => {
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Capacitor,
                        inverse,
                        other: u32::MAX,
                    });
                }
                LinValue::Pair { a, b, inverse } => {
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param: a,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Capacitor,
                        inverse,
                        other: b,
                    });
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param: b,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Capacitor,
                        inverse,
                        other: a,
                    });
                }
                LinValue::Static(_) => {}
            }
        }
        for (index, ind) in inductors.iter().enumerate() {
            match ind.value {
                LinValue::Scaled { .. } => {}
                LinValue::Param {
                    index: param,
                    inverse,
                } => {
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Inductor,
                        inverse,
                        other: u32::MAX,
                    });
                }
                LinValue::Pair { a, b, inverse } => {
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param: a,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Inductor,
                        inverse,
                        other: b,
                    });
                    adjoint_reactive.push(crate::adjoint::ReactiveParamDeriv {
                        param: b,
                        index: index as u32,
                        kind: crate::adjoint::ReactiveKind::Inductor,
                        inverse,
                        other: a,
                    });
                }
                LinValue::Static(_) => {}
            }
        }

        let zero_slot = n as u32;
        let adj_lin_plans = crate::adjoint::linear_branch_plans(&linear, n);
        let mut adj_reac_plans: Vec<crate::adjoint::ReactiveBranchPlan> = Vec::new();
        for deriv in &adjoint_reactive {
            let existing = adj_reac_plans.iter().position(|plan| match plan.kernel {
                crate::adjoint_kernels::ReacKernel { la, lb, .. } => match deriv.kind {
                    crate::adjoint::ReactiveKind::Capacitor => {
                        la == caps[deriv.index as usize].p_unk.unwrap_or(zero_slot)
                            && lb == caps[deriv.index as usize].n_unk.unwrap_or(zero_slot)
                    }
                    crate::adjoint::ReactiveKind::Inductor => {
                        la == inductors[deriv.index as usize].branch && lb == zero_slot
                    }
                },
            });
            let pderiv = crate::adjoint::ParamDeriv {
                param: deriv.param,
                inverse: deriv.inverse,
                other: deriv.other,
            };
            if let Some(pos) = existing {
                adj_reac_plans[pos].derivs.push(pderiv);
            } else {
                let kernel = match deriv.kind {
                    crate::adjoint::ReactiveKind::Capacitor => {
                        let cap = &caps[deriv.index as usize];
                        let p = cap.p_unk.unwrap_or(zero_slot);
                        let q = cap.n_unk.unwrap_or(zero_slot);
                        crate::adjoint_kernels::ReacKernel {
                            la: p,
                            lb: q,
                            va: p,
                            vb: q,
                            bdf_sign: 1.0,
                            mu_idx: u32::MAX,
                            trap_lambda: false,
                        }
                    }
                    crate::adjoint::ReactiveKind::Inductor => {
                        let ind = &inductors[deriv.index as usize];
                        crate::adjoint_kernels::ReacKernel {
                            la: ind.branch,
                            lb: zero_slot,
                            va: ind.branch,
                            vb: zero_slot,
                            bdf_sign: -1.0,
                            mu_idx: u32::MAX,
                            trap_lambda: false,
                        }
                    }
                };
                adj_reac_plans.push(crate::adjoint::ReactiveBranchPlan {
                    kernel,
                    derivs: vec![pderiv],
                });
            }
        }
        let adj_lin_kernels: Vec<crate::adjoint_kernels::LinKernel> =
            adj_lin_plans.iter().map(|plan| plan.kernel).collect();
        let mut mutual_grad_plans: Vec<MutualGradPlan> = Vec::new();
        for mutual in &mutuals {
            for (la, va, mi) in [
                (mutual.row_a, mutual.row_b, mutual.ind_a),
                (mutual.row_b, mutual.row_a, mutual.ind_b),
            ] {
                let kernel_index = adj_reac_plans.len() as u32;
                adj_reac_plans.push(crate::adjoint::ReactiveBranchPlan {
                    kernel: crate::adjoint_kernels::ReacKernel {
                        la,
                        lb: zero_slot,
                        va,
                        vb: zero_slot,
                        bdf_sign: -1.0,
                        mu_idx: (caps.len() + mi as usize) as u32,
                        trap_lambda: false,
                    },
                    derivs: Vec::new(),
                });
                mutual_grad_plans.push(MutualGradPlan {
                    kernel_index,
                    k: mutual.k,
                    la: mutual.la,
                    lb: mutual.lb,
                });
            }
        }
        let adj_reac_kernels: Vec<crate::adjoint_kernels::ReacKernel> =
            adj_reac_plans.iter().map(|plan| plan.kernel).collect();
        let adj_rhs_meta: Vec<(u32, f64)> = adjoint_rhs.iter().map(|d| (d.param, d.sign)).collect();
        let adj_rhs_kernels: Vec<crate::adjoint_kernels::RhsKernel> = adjoint_rhs
            .iter()
            .map(|d| crate::adjoint_kernels::RhsKernel { row: d.row })
            .collect();
        let adj_nl_kernels: Vec<crate::adjoint_kernels::NlKernel> = adjoint_stamps
            .iter()
            .map(|st| crate::adjoint_kernels::NlKernel {
                row: st.row,
                out_idx: st.out_idx,
                param: st.param,
                f_sign: st.f_sign,
            })
            .collect();
        let mut adj_mt_kernels: Vec<crate::adjoint_kernels::MtKernel> =
            Vec::with_capacity(caps.len() + inductors.len());
        let mut adj_mu_kernels: Vec<crate::adjoint_kernels::MuKernel> =
            Vec::with_capacity(caps.len() + inductors.len());
        for cap in &caps {
            let p = cap.p_unk.unwrap_or(zero_slot);
            let q = cap.n_unk.unwrap_or(zero_slot);
            adj_mt_kernels.push(crate::adjoint_kernels::MtKernel {
                la: p,
                lb: q,
                row_a: p,
                row_b: q,
                coef_sign: 1.0,
                coef_idx: u32::MAX,
                mu_idx: u32::MAX,
            });
            adj_mu_kernels.push(crate::adjoint_kernels::MuKernel {
                la: p,
                lb: q,
                mu_sign: -1.0,
            });
        }
        for ind in &inductors {
            let b = ind.branch;
            adj_mt_kernels.push(crate::adjoint_kernels::MtKernel {
                la: b,
                lb: zero_slot,
                row_a: b,
                row_b: zero_slot,
                coef_sign: -1.0,
                coef_idx: u32::MAX,
                mu_idx: u32::MAX,
            });
            adj_mu_kernels.push(crate::adjoint_kernels::MuKernel {
                la: b,
                lb: zero_slot,
                mu_sign: 1.0,
            });
        }
        let mut adj_mut_mt_kernels: Vec<crate::adjoint_kernels::MtKernel> =
            Vec::with_capacity(mutuals.len() * 2);
        for (mi, mutual) in mutuals.iter().enumerate() {
            let coef_idx = (caps.len() + inductors.len() + mi) as u32;
            adj_mut_mt_kernels.push(crate::adjoint_kernels::MtKernel {
                la: mutual.row_a,
                lb: zero_slot,
                row_a: mutual.row_b,
                row_b: zero_slot,
                coef_sign: -1.0,
                coef_idx,
                mu_idx: (caps.len() + mutual.ind_a as usize) as u32,
            });
            adj_mut_mt_kernels.push(crate::adjoint_kernels::MtKernel {
                la: mutual.row_b,
                lb: zero_slot,
                row_a: mutual.row_a,
                row_b: zero_slot,
                coef_sign: -1.0,
                coef_idx,
                mu_idx: (caps.len() + mutual.ind_b as usize) as u32,
            });
        }

        let (u_off, u_col, u_slot) = plan.build_u_csr();
        let (l_off, l_op) = plan.build_l_groups();

        Ok(Self {
            templated_forward,
            fwd_inline_map: device_inline_map,
            fwd_node_unknown: fwd_node_unknown.clone(),
            rev_dense_to_col: rev_dense_to_col_seed,
            charge_program,
            charge_program_base,
            n,
            n_nodes,
            slots: plan.n_slots,
            fill: plan.fill,
            config,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
            plan,
            linear,
            rhs_stamps,
            diag_slots,
            matrix,
            n_coeff,
            caps,
            inductors,
            mutuals,
            waves,
            waveform_snapshot,
            program,
            inputs,
            n_outs: outputs.len(),
            current_stamps,
            jac_stamps,
            reverse_jac_stamps,
            n_params: param_names.len(),
            param_names,
            param_symbols,
            adjoint_program,
            rev_base_outs,
            rev_total_outs: rev_base_outs + rev_partial_program.output_count(),
            rev_partial_program,
            n_devices,
            adj_lin_plans,
            adj_reac_plans,
            adj_lin_kernels,
            adj_reac_kernels,
            mutual_grad_plans,
            adj_mut_mt_kernels,
            adj_rhs_meta,
            adj_rhs_kernels,
            adj_nl_kernels,
            adj_mt_kernels,
            adj_mu_kernels,
            charge_outs,
            charge_rows,
            charge_jac,
            rev_charge_jac,
            charge_biases,
            rev_qx_rhs,
            rev_qp: charge_qp_kernels,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx2,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx512,
        })
    }

    // ------------------------------------------------------------------
    // Accessors
    // ------------------------------------------------------------------

    pub fn unknowns(&self) -> usize {
        self.n
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn fill(&self) -> usize {
        self.fill
    }

    pub fn param_count(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.param_symbols
    }

    pub fn config(&self) -> &TransientConfig {
        &self.config
    }

    pub fn capacitor_count(&self) -> usize {
        self.caps.len()
    }

    pub fn inductor_count(&self) -> usize {
        self.inductors.len()
    }

    pub fn waveform_count(&self) -> usize {
        self.waves.len()
    }

    /// Number of compiled nonlinear devices.
    pub fn device_count(&self) -> usize {
        self.n_devices
    }

    /// Instruction counts of the forward programme, fused reverse programme,
    /// `exp` instructions in the reverse programme, and reverse outputs.
    #[doc(hidden)]
    pub fn adjoint_program_stats(&self) -> (usize, usize, usize, usize) {
        let fwd = self.program.instrs.len();
        let rev_prog = self.adjoint_program.program();
        let rev = rev_prog.instrs.len();
        let exps = rev_prog
            .instrs
            .iter()
            .filter(|ins| ins.op_kind() == Some(zym_jit::Opcode::Exp))
            .count();
        (fwd, rev, exps, self.adjoint_program.output_count())
    }

    /// Number of `(linear, reactive, static-RHS)` branch rows hoisted out of
    /// the time loop.
    #[doc(hidden)]
    pub fn param_static_stats(&self) -> (usize, usize, usize) {
        (
            self.adj_lin_kernels.len(),
            self.adj_reac_kernels.len(),
            self.adj_rhs_kernels.len(),
        )
    }

    /// Whether the fused reverse programme has native AVX2 / AVX-512 kernels.
    #[doc(hidden)]
    pub fn adjoint_native_kernels(&self) -> (bool, bool) {
        self.adjoint_program.native_available()
    }

    pub fn program(&self) -> &FlatProgram {
        &self.program
    }

    /// The fused reverse (adjoint) programme, for IR diagnostics / A-B.
    #[doc(hidden)]
    pub fn adjoint_flat_program(&self) -> &FlatProgram {
        self.adjoint_program.program()
    }

    /// Whether the forward fused programme has an AVX2 / AVX-512 native kernel.
    #[doc(hidden)]
    pub fn forward_native_kernels(&self) -> (bool, bool) {
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        {
            (self.native_avx2.is_some(), self.native_avx512.is_some())
        }
        #[cfg(not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        )))]
        {
            (false, false)
        }
    }

    pub fn sparse_plan(&self) -> &SparseLuPlan {
        &self.plan
    }

    /// Sorted exact waveform corner times inside `(t_start, t_stop]`.
    pub fn breakpoints(&self, t_start: f64, t_stop: f64) -> Vec<f64> {
        let mut out = Vec::new();
        for wave in &self.waveform_snapshot {
            wave.breakpoints(t_start, t_stop, &mut out);
        }
        out.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        out.dedup_by(|a, b| (*a - *b).abs() <= 1e-15 * a.abs().max(1.0));
        out
    }
}

// ----------------------------------------------------------------------
// Evaluation helpers
// ----------------------------------------------------------------------

impl NonlinearTransientPlan {
    fn sched(&self) -> RealSched<'_> {
        RealSched {
            n: self.n,
            pivot_slots: &self.plan.pivot_slots,
            pivot_ops: &self.plan.pivot_ops,
            ops: &self.plan.ops,
            src_slots: &self.plan.src_slots,
            dst_slots: &self.plan.dst_slots,
            u_off: &self.u_off,
            u_col: &self.u_col,
            u_slot: &self.u_slot,
            l_off: &self.l_off,
            l_op: &self.l_op,
            row_perm: &self.plan.row_perm,
            col_perm: &self.plan.col_perm,
        }
    }

    fn run_jit(&self, kernel: RealKernel, w: usize, b: &mut StepBufs) -> Result<(), CircuitError> {
        #[cfg(not(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        )))]
        let _ = kernel;
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        {
            let native = match kernel {
                RealKernel::Avx2 => self.native_avx2.as_deref(),
                RealKernel::Avx512 => self.native_avx512.as_deref(),
                RealKernel::Scalar => None,
            };
            if let Some(native) = native {
                // The native kernel was compiled for `self.program`, which is
                // narrower than the block once the charge rows are split out.
                let n = self.program.n_outputs();
                let block = b.outs.as_mut_slice().as_mut_ptr();
                b.fwd_dev_ptrs.clear();
                for k in 0..n {
                    // SAFETY: `k < n <= n_outs`, the block width.
                    b.fwd_dev_ptrs.push(unsafe { block.add(k * w) });
                }
                // SAFETY: the pointer tables point at exactly `w` f64 columns
                // per input/output, and this call owns them.
                let dev_ptrs = std::mem::take(&mut b.fwd_dev_ptrs);
                unsafe {
                    native.run_real(&b.var_ptrs, &dev_ptrs, std::ptr::null(), 1);
                }
                b.fwd_dev_ptrs = dev_ptrs;
                // The charge block still has to run.
                if self.charge_program.n_outputs() > 0 {
                    let m = self.charge_program.n_outputs();
                    b.fwd_q_ptrs.clear();
                    for k in 0..m {
                        let off = (self.charge_program_base as usize + k) * w;
                        b.fwd_q_ptrs.push(unsafe { block.add(off) });
                    }
                    let q_ptrs = std::mem::take(&mut b.fwd_q_ptrs);
                    let r = zym_jit::eval_multi_real_ptrs_into(
                        &self.charge_program,
                        &b.var_ptrs,
                        &[],
                        &q_ptrs,
                        w,
                    );
                    b.fwd_q_ptrs = q_ptrs;
                    r.map_err(CircuitError::Jit)?;
                }
                if self.templated_forward.is_some() {
                    self.eval_templated_forward(w, b)?;
                }
                return Ok(());
            }
        }
        if self.program.n_outputs() > 0 {
            // `b.out_ptrs` spans all `n_outs` columns; the device programme only
            // writes its own leading ones.
            let n = self.program.n_outputs();
            let block = b.outs.as_mut_slice().as_mut_ptr();
            b.fwd_dev_ptrs.clear();
            for k in 0..n {
                // SAFETY: `k < n <= n_outs`, the block width.
                b.fwd_dev_ptrs.push(unsafe { block.add(k * w) });
            }
            let ptrs = std::mem::take(&mut b.fwd_dev_ptrs);
            let r = zym_jit::eval_multi_real_ptrs_into(&self.program, &b.var_ptrs, &[], &ptrs, w);
            b.fwd_dev_ptrs = ptrs;
            r.map_err(CircuitError::Jit)?;
            // Scatter the inline remainder back into its dense slots.
            if !self.fwd_inline_map.is_empty() {
                let src = b.outs.as_mut_slice();
                let n = self.program.n_outputs();
                let mut moved = std::mem::take(&mut b.fwd_inline_scratch);
                if moved.len() < n * w {
                    moved.resize(n * w, 0.0);
                }
                moved[..n * w].copy_from_slice(&src[..n * w]);
                for (k, &slot) in self.fwd_inline_map.iter().enumerate() {
                    let d = slot as usize * w;
                    if d + w <= src.len() {
                        src[d..d + w].copy_from_slice(&moved[k * w..k * w + w]);
                    }
                }
                b.fwd_inline_scratch = moved;
            }
        }
        if self.charge_program.n_outputs() > 0 {
            // The charge block occupies the columns after `charge_program_base`,
            // so this programme needs a pointer table offset into `b.outs`.
            let n = self.charge_program.n_outputs();
            let block = b.outs.as_mut_slice().as_mut_ptr();
            b.fwd_q_ptrs.clear();
            for k in 0..n {
                let off = (self.charge_program_base as usize + k) * w;
                // SAFETY: `charge_program_base + n == n_outs`, the block width.
                b.fwd_q_ptrs.push(unsafe { block.add(off) });
            }
            let ptrs = std::mem::take(&mut b.fwd_q_ptrs);
            let r = zym_jit::eval_multi_real_ptrs_into(
                &self.charge_program,
                &b.var_ptrs,
                &[],
                &ptrs,
                w,
            );
            b.fwd_q_ptrs = ptrs;
            r.map_err(CircuitError::Jit)?;
        }
        if self.templated_forward.is_some() {
            self.eval_templated_forward(w, b)?;
        }
        Ok(())
    }

    /// Evaluates the shape bodies and scatter their rows into `b.outs`.
    fn eval_templated_forward(&self, w: usize, b: &mut StepBufs) -> Result<(), CircuitError> {
        let Some(tpl) = &self.templated_forward else {
            return Ok(());
        };
        let x = b.vars.as_slice();
        let params = b.params_pad.as_slice();
        let dst = b.outs.as_mut_slice();
        TPL_FWD_EVAL.with(|cell| {
            let mut scratch = cell.borrow_mut();
            crate::device_template::eval_forward_rows(
                tpl,
                &self.fwd_node_unknown,
                x,
                params,
                self.n_params,
                w,
                &mut scratch,
                dst,
            )
        })
    }

    fn fill_program_vars(&self, w: usize, b: &mut StepBufs) {
        {
            let x = b.x.as_mut_slice();
            let vars = b.vars.as_mut_slice();
            let params = b.params_pad.as_mut_slice();
            let t = b.t;
            for (index, input) in self.inputs.iter().enumerate() {
                match *input {
                    TInputRef::Node(u) => {
                        let src = &x[u as usize * w..u as usize * w + w];
                        vars[index * w..index * w + w].copy_from_slice(src);
                    }
                    TInputRef::Param(p) => {
                        for lane in 0..w {
                            vars[index * w + lane] = params[lane * self.n_params + p as usize];
                        }
                    }
                    TInputRef::Time(k) => {
                        for lane in 0..w {
                            vars[index * w + lane] = t[k as usize];
                        }
                    }
                }
            }
        }
    }

    fn eval_program_x(
        &self,
        kernel: RealKernel,
        w: usize,
        b: &mut StepBufs,
    ) -> Result<(), CircuitError> {
        if self.n_outs == 0 {
            return Ok(());
        }
        self.fill_program_vars(w, b);
        self.run_jit(kernel, w, b)
    }

    fn eval_adjoint_x(
        &self,
        kernel: RealKernel,
        w: usize,
        b: &mut StepBufs,
    ) -> Result<(), CircuitError> {
        if self.rev_total_outs == 0 {
            return Ok(());
        }
        self.fill_program_vars(w, b);
        if self.adjoint_program.output_count() > 0 {
            // `b.adj_out_ptrs` spans the whole reverse block; this programme
            // only writes its own leading columns.
            let n = self.adjoint_program.output_count();
            let block = b.adj_outs.as_mut_slice().as_mut_ptr();
            b.rev_base_ptrs.clear();
            for k in 0..n {
                // SAFETY: `k < n <= rev_total_outs`, the block width.
                b.rev_base_ptrs.push(unsafe { block.add(k * w) });
            }
            let ptrs = std::mem::take(&mut b.rev_base_ptrs);
            let r = self.adjoint_program.run_real(kernel, &b.var_ptrs, &ptrs, w);
            b.rev_base_ptrs = ptrs;
            r?;
            // With shape templating the `reverse_base` source expressions are
            // placeholders. The live `dI/dv_j` values exist only in the forward
            // block, so overwrite the reverse programme's leading columns with
            // them before the Jacobian rebuild reads them.
            if self.templated_forward.is_some() {
                // `reverse_base` is not a positional prefix of `outputs`: the
                // charge partials are appended after the device rows, so a
                // contiguous copy misaligns every row past the device block.
                // Scatter through the recorded map instead.
                let outs = b.outs.as_slice();
                let adj = b.adj_outs.as_mut_slice();
                for (col, &dense) in self.rev_dense_to_col.iter().enumerate() {
                    let src = dense as usize * w;
                    let dst = col * w;
                    if src + w <= outs.len() && dst + w <= adj.len() {
                        adj[dst..dst + w].copy_from_slice(&outs[src..src + w]);
                    }
                }
            }
        }
        if self.rev_partial_program.output_count() > 0 {
            // The partials occupy the columns after `rev_base_outs`, so give the
            // programme a pointer table offset into the same block.
            let n = self.rev_partial_program.output_count();
            let block = b.adj_outs.as_mut_slice().as_mut_ptr();
            b.rev_part_ptrs.clear();
            for k in 0..n {
                let off = (self.rev_base_outs + k) * w;
                // SAFETY: `rev_base_outs + n == rev_total_outs`, the block width.
                b.rev_part_ptrs.push(unsafe { block.add(off) });
            }
            let ptrs = std::mem::take(&mut b.rev_part_ptrs);
            let r = self
                .rev_partial_program
                .run_real(kernel, &b.var_ptrs, &ptrs, w);
            b.rev_part_ptrs = ptrs;
            r?;
        }
        Ok(())
    }

    fn resolve(&self, value: LinValue, lane_params: &[f64]) -> f64 {
        match value {
            LinValue::Static(v) => v,
            LinValue::Scaled { coefficient, index } => coefficient * lane_params[index as usize],
            LinValue::Param { index, inverse } => {
                let v = lane_params[index as usize];
                if inverse {
                    1.0 / v
                } else {
                    v
                }
            }
            LinValue::Pair { a, b, inverse } => {
                let v = lane_params[a as usize] * lane_params[b as usize];
                if inverse {
                    1.0 / v
                } else {
                    v
                }
            }
        }
    }

    /// Stamps the per-corner static matrix, RHS sources and coefficients.
    fn fill_static(
        &self,
        params: &[f64],
        real_lanes: usize,
        w: usize,
        scales: &[CornerScale; 8],
        gmin: f64,
        b: &mut StepBufs,
    ) {
        // Parameter rows, padded to all lanes.
        {
            let pad = b.params_pad.as_mut_slice();
            for lane in 0..w {
                let source = lane.min(real_lanes.saturating_sub(1));
                for p in 0..self.n_params {
                    pad[lane * self.n_params + p] = params[source * self.n_params + p];
                }
            }
        }
        let pad = b.params_pad.as_mut_slice();
        {
            let coeff = b.coeff.as_mut_slice();
            for (index, stamp) in self.linear.iter().enumerate() {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let value = self.resolve(stamp.value, row);
                    let scale = match stamp.scale {
                        ScaleKind::None => 1.0,
                        ScaleKind::Resistor => 1.0 / scales[lane].r,
                    };
                    coeff[index * w + lane] = stamp.sign * value * scale;
                }
            }
        }
        {
            let lin_static = b.lin_static.as_mut_slice();
            lin_static[..self.slots * w].fill(0.0);
            let coeff = b.coeff.as_mut_slice();
            for (index, stamp) in self.linear.iter().enumerate() {
                let base = stamp.slot as usize * w;
                for lane in 0..w {
                    lin_static[base + lane] += coeff[index * w + lane];
                }
            }
            for &slot in &self.diag_slots {
                let base = slot * w;
                for lane in 0..w {
                    lin_static[base + lane] += gmin;
                }
            }
        }
        {
            let src_base = b.src_base.as_mut_slice();
            src_base[..self.n * w].fill(0.0);
            for stamp in &self.rhs_stamps {
                for lane in 0..w {
                    let value = match stamp.value {
                        RhsValue::Static(v) => v,
                        RhsValue::Param(index) => pad[lane * self.n_params + index as usize],
                    };
                    let row = stamp.row as usize * w;
                    src_base[row + lane] += stamp.sign * value;
                }
            }
        }
    }

    /// Rebuilds the per-step matrix (`lin_static` + reactive terms) and the
    /// reactive coefficient columns.
    fn fill_reactive(
        &self,
        a: &Coeffs,
        kernel: RealKernel,
        w: usize,
        scales: &[CornerScale; 8],
        b: &mut StepBufs,
    ) {
        {
            let lin_base = b.lin_base.as_mut_slice();
            let lin_static = b.lin_static.as_mut_slice();
            lin_base[..self.slots * w].copy_from_slice(&lin_static[..self.slots * w]);
        }
        // Charge companion-model terms: `i_Q = a0 Q(x_n) + a1 Q_{n-1}
        // + a2 Q_{n-2} - [trap] i_{Q,n-1}`. The history part is independent of
        // the Newton iterate and is refreshed once per step.
        b.charge_a0 = a.a0;
        let n_charges = self.charge_outs.len();
        if n_charges > 0 {
            let q_prev = b.q_prev.as_mut_slice();
            let q_prev2 = b.q_prev2.as_mut_slice();
            let iq_prev = b.iq_prev.as_mut_slice();
            let hist = b.q_hist.as_mut_slice();
            crate::charge_kernels::charge_history(
                kernel, w, n_charges, a.a1, a.a2, a.trap, q_prev, q_prev2, iq_prev, hist,
            );
        }
        if a.is_zero() {
            // DC operating point: capacitors are open, inductors are shorts.
            let cap_hist = b.cap_hist.as_mut_slice();
            cap_hist[..self.caps.len().max(1) * w].fill(0.0);
            let ind_hist = b.ind_hist.as_mut_slice();
            ind_hist[..self.inductors.len().max(1) * w].fill(0.0);
            let mut_hist = b.mut_hist.as_mut_slice();
            mut_hist[..self.mutuals.len().max(1) * 2 * w].fill(0.0);
            let mut_val = b.mut_val.as_mut_slice();
            mut_val[..self.mutuals.len().max(1) * w].fill(0.0);
            let coeff = b.coeff.as_mut_slice();
            for cap in &self.caps {
                for t in 0..cap.n_terms as usize {
                    let (_, _, idx) = cap.terms[t];
                    for lane in 0..w {
                        coeff[idx as usize * w + lane] = 0.0;
                    }
                }
            }
            for ind in &self.inductors {
                for lane in 0..w {
                    coeff[ind.coeff as usize * w + lane] = 0.0;
                }
            }
            for mutual in &self.mutuals {
                for lane in 0..w {
                    coeff[mutual.coeff_ab as usize * w + lane] = 0.0;
                    coeff[mutual.coeff_ba as usize * w + lane] = 0.0;
                }
            }
            return;
        }
        {
            let x_prev = b.x_prev.as_mut_slice();
            let x_prev2 = b.x_prev2.as_mut_slice();
            let coeff = b.coeff.as_mut_slice();
            let cap_val = b.cap_val.as_mut_slice();
            let cap_hist = b.cap_hist.as_mut_slice();
            let cap_i = b.cap_i.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for (ci, cap) in self.caps.iter().enumerate() {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let c = self.resolve(cap.value, row) * scales[lane].c;
                    let v_prev = cap.p_unk.map_or(0.0, |u| x_prev[u as usize * w + lane])
                        - cap.n_unk.map_or(0.0, |u| x_prev[u as usize * w + lane]);
                    let v_prev2 = if a.a2 == 0.0 {
                        0.0
                    } else {
                        cap.p_unk.map_or(0.0, |u| x_prev2[u as usize * w + lane])
                            - cap.n_unk.map_or(0.0, |u| x_prev2[u as usize * w + lane])
                    };
                    let mut hist = c * (a.a1 * v_prev + a.a2 * v_prev2);
                    if a.trap {
                        hist -= cap_i[ci * w + lane];
                    }
                    cap_val[ci * w + lane] = c;
                    cap_hist[ci * w + lane] = hist;
                    let g = a.a0 * c;
                    for t in 0..cap.n_terms as usize {
                        let (slot, sign, idx) = cap.terms[t];
                        let value = sign * g;
                        coeff[idx as usize * w + lane] = value;
                        b.lin_base.as_mut_slice()[slot as usize * w + lane] += value;
                    }
                }
            }
        }
        {
            let x_prev = b.x_prev.as_mut_slice();
            let x_prev2 = b.x_prev2.as_mut_slice();
            let coeff = b.coeff.as_mut_slice();
            let ind_val = b.ind_val.as_mut_slice();
            let ind_hist = b.ind_hist.as_mut_slice();
            let ind_v = b.ind_v.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for (ii, ind) in self.inductors.iter().enumerate() {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let l = self.resolve(ind.value, row) * scales[lane].l;
                    let i_prev = x_prev[ind.branch as usize * w + lane];
                    let i_prev2 = if a.a2 == 0.0 {
                        0.0
                    } else {
                        x_prev2[ind.branch as usize * w + lane]
                    };
                    let mut hist = l * (a.a1 * i_prev + a.a2 * i_prev2);
                    if a.trap {
                        hist -= ind_v[ii * w + lane];
                    }
                    ind_val[ii * w + lane] = l;
                    ind_hist[ii * w + lane] = hist;
                    let value = -a.a0 * l;
                    coeff[ind.coeff as usize * w + lane] = value;
                    b.lin_base.as_mut_slice()[ind.diag_slot as usize * w + lane] += value;
                }
            }
        }
        {
            // Coupled windings: `-a0*M` at both off-diagonal branch entries and
            // the coupled history voltage on each branch row.
            let x_prev = b.x_prev.as_mut_slice();
            let x_prev2 = b.x_prev2.as_mut_slice();
            let coeff = b.coeff.as_mut_slice();
            let mut_hist = b.mut_hist.as_mut_slice();
            let mut_val = b.mut_val.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for (mi, mutual) in self.mutuals.iter().enumerate() {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let k = self.resolve(mutual.k, row);
                    let la = self.resolve(mutual.la, row) * scales[lane].l;
                    let lb = self.resolve(mutual.lb, row) * scales[lane].l;
                    let m = k * (la * lb).max(0.0).sqrt();
                    let i_a_prev = x_prev[mutual.row_a as usize * w + lane];
                    let i_b_prev = x_prev[mutual.row_b as usize * w + lane];
                    let i_a_prev2 = if a.a2 == 0.0 {
                        0.0
                    } else {
                        x_prev2[mutual.row_a as usize * w + lane]
                    };
                    let i_b_prev2 = if a.a2 == 0.0 {
                        0.0
                    } else {
                        x_prev2[mutual.row_b as usize * w + lane]
                    };
                    // The vector trapezoidal companion is
                    // `v_n + v_prev = a0 * L_mat * (i_n - i_prev)`, so row a
                    // only carries its own previous voltage (already in the
                    // self inductor history); the coupled history is the
                    // current term alone.
                    let hist_a = m * (a.a1 * i_b_prev + a.a2 * i_b_prev2);
                    let hist_b = m * (a.a1 * i_a_prev + a.a2 * i_a_prev2);
                    mut_hist[(2 * mi) * w + lane] = hist_a;
                    mut_hist[(2 * mi + 1) * w + lane] = hist_b;
                    mut_val[mi * w + lane] = m;
                    let value = -a.a0 * m;
                    coeff[mutual.coeff_ab as usize * w + lane] = value;
                    coeff[mutual.coeff_ba as usize * w + lane] = value;
                    b.lin_base.as_mut_slice()[mutual.slot_ab as usize * w + lane] += value;
                    b.lin_base.as_mut_slice()[mutual.slot_ba as usize * w + lane] += value;
                }
            }
        }
    }

    /// Builds only the per-step matrix (`lin_static` + reactive `alpha_0`
    /// terms) and its coefficient columns, without any history/aux state.
    ///
    /// The reverse pass uses this once per block to pre-stamp the constant
    /// `Y_lin + alpha_0 M` template.
    fn fill_reactive_matrix(
        &self,
        a: &Coeffs,
        w: usize,
        scales: &[CornerScale; 8],
        b: &mut StepBufs,
    ) {
        {
            let lin_base = b.lin_base.as_mut_slice();
            let lin_static = b.lin_static.as_mut_slice();
            lin_base[..self.slots * w].copy_from_slice(&lin_static[..self.slots * w]);
        }
        if a.is_zero() {
            let coeff = b.coeff.as_mut_slice();
            for cap in &self.caps {
                for t in 0..cap.n_terms as usize {
                    let (_, _, idx) = cap.terms[t];
                    for lane in 0..w {
                        coeff[idx as usize * w + lane] = 0.0;
                    }
                }
            }
            for ind in &self.inductors {
                for lane in 0..w {
                    coeff[ind.coeff as usize * w + lane] = 0.0;
                }
            }
            for mutual in &self.mutuals {
                for lane in 0..w {
                    coeff[mutual.coeff_ab as usize * w + lane] = 0.0;
                    coeff[mutual.coeff_ba as usize * w + lane] = 0.0;
                }
            }
            return;
        }
        {
            let coeff = b.coeff.as_mut_slice();
            let lin_base = b.lin_base.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for cap in &self.caps {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let c = self.resolve(cap.value, row) * scales[lane].c;
                    let g = a.a0 * c;
                    for t in 0..cap.n_terms as usize {
                        let (slot, sign, idx) = cap.terms[t];
                        let value = sign * g;
                        coeff[idx as usize * w + lane] = value;
                        lin_base[slot as usize * w + lane] += value;
                    }
                }
            }
        }
        {
            let coeff = b.coeff.as_mut_slice();
            let lin_base = b.lin_base.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for ind in &self.inductors {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let l = self.resolve(ind.value, row) * scales[lane].l;
                    let value = -a.a0 * l;
                    coeff[ind.coeff as usize * w + lane] = value;
                    lin_base[ind.diag_slot as usize * w + lane] += value;
                }
            }
        }
        {
            let coeff = b.coeff.as_mut_slice();
            let lin_base = b.lin_base.as_mut_slice();
            let pad = b.params_pad.as_mut_slice();
            for mutual in &self.mutuals {
                for lane in 0..w {
                    let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let k = self.resolve(mutual.k, row);
                    let la = self.resolve(mutual.la, row) * scales[lane].l;
                    let lb = self.resolve(mutual.lb, row) * scales[lane].l;
                    let m = k * (la * lb).max(0.0).sqrt();
                    let value = -a.a0 * m;
                    coeff[mutual.coeff_ab as usize * w + lane] = value;
                    coeff[mutual.coeff_ba as usize * w + lane] = value;
                    lin_base[mutual.slot_ab as usize * w + lane] += value;
                    lin_base[mutual.slot_ba as usize * w + lane] += value;
                }
            }
        }
    }

    /// Fills `src` from the static sources, reactive history and waveforms.
    ///
    /// `outs` must already hold the fused programme evaluation for the current
    /// iterate (symbolic waveform sources are read from there).
    fn fill_src(&self, t: f64, w: usize, b: &mut StepBufs) {
        {
            let src = b.src.as_mut_slice();
            let src_base = b.src_base.as_mut_slice();
            src[..self.n * w].copy_from_slice(&src_base[..self.n * w]);
        }
        {
            let src = b.src.as_mut_slice();
            let cap_hist = b.cap_hist.as_mut_slice();
            for (ci, cap) in self.caps.iter().enumerate() {
                for hi in 0..cap.n_history as usize {
                    let (row, sign) = cap.history[hi];
                    for lane in 0..w {
                        src[row as usize * w + lane] += sign * cap_hist[ci * w + lane];
                    }
                }
            }
            let ind_hist = b.ind_hist.as_mut_slice();
            for (ii, ind) in self.inductors.iter().enumerate() {
                for lane in 0..w {
                    src[ind.history_row as usize * w + lane] += ind_hist[ii * w + lane];
                }
            }
            let mut_hist = b.mut_hist.as_slice();
            for (mi, mutual) in self.mutuals.iter().enumerate() {
                for lane in 0..w {
                    src[mutual.row_a as usize * w + lane] += mut_hist[(2 * mi) * w + lane];
                    src[mutual.row_b as usize * w + lane] += mut_hist[(2 * mi + 1) * w + lane];
                }
            }
        }
        for wave in &self.waves {
            match wave.value {
                WaveValue::Host(index) => {
                    let value = self.waveform_snapshot[index as usize].eval(t);
                    if value != 0.0 {
                        let src = b.src.as_mut_slice();
                        for ri in 0..wave.n_rows as usize {
                            let (row, sign) = wave.rows[ri];
                            for lane in 0..w {
                                src[row as usize * w + lane] += sign * value;
                            }
                        }
                    }
                }
                WaveValue::Expr(out_idx) => {
                    let outs = b.outs.as_mut_slice();
                    let src = b.src.as_mut_slice();
                    for ri in 0..wave.n_rows as usize {
                        let (row, sign) = wave.rows[ri];
                        for lane in 0..w {
                            src[row as usize * w + lane] +=
                                sign * outs[out_idx as usize * w + lane];
                        }
                    }
                }
            }
        }
    }

    /// Runs the lockstep Newton loop on the current `lin_base` / `src`.
    fn newton(
        &self,
        kernel: RealKernel,
        w: usize,
        real_lanes: usize,
        cfg: &TransientConfig,
        gmin: f64,
        reuse_first: bool,
        trace_fwd: bool,
        b: &mut StepBufs,
    ) -> Result<NewtonStats, CircuitError> {
        let mut outcome = NewtonStats {
            converged: 0,
            iters: [0; 8],
            residuals: [f64::INFINITY; 8],
        };
        if real_lanes == 0 {
            return Ok(outcome);
        }
        let mut active: u32 = ((1u32 << real_lanes) - 1) & 0xFF;
        let mut iter = 0usize;
        let mut bad: u32 = 0;
        let tol_v = cfg.abs_tol_v;
        let rel_v = cfg.rel_tol_v;
        let tol_i = cfg.abs_tol_i;
        let step_cap = cfg.max_step_v;
        let trace = trace_fwd;
        while iter < cfg.max_newton_iters && active != 0 {
            iter += 1;
            if !(iter == 1 && reuse_first) {
                let start = trace.then(std::time::Instant::now);
                self.eval_program_x(kernel, w, b)?;
                if let Some(start) = start {
                    trace_add(&TRACE_FWD_PROG_NS, start);
                }
            }
            {
                let vals = b.vals.as_mut_slice();
                let lin_base = b.lin_base.as_mut_slice();
                vals[..self.slots * w].copy_from_slice(&lin_base[..self.slots * w]);
            }
            {
                let outs = b.outs.as_mut_slice();
                let vals = b.vals.as_mut_slice();
                dc_simd::stamp_jacobian(kernel, &self.jac_stamps, outs, vals, w);
            }
            if !self.charge_outs.is_empty() {
                let start = trace.then(std::time::Instant::now);
                // i_Q and its `alpha_0 dQ/dv` Jacobian at the current iterate.
                let a0 = b.charge_a0;
                let outs = b.outs.as_mut_slice();
                let hist = b.q_hist.as_mut_slice();
                let q_val = b.q_val.as_mut_slice();
                let q_i = b.q_i.as_mut_slice();
                crate::charge_kernels::charge_current(
                    kernel,
                    w,
                    &self.charge_outs,
                    a0,
                    outs,
                    hist,
                    q_val,
                    q_i,
                );
                let vals = b.vals.as_mut_slice();
                crate::charge_kernels::stamp_qx(kernel, w, &self.charge_jac, a0, outs, vals);
                if let Some(start) = start {
                    trace_add(&TRACE_FWD_CHARGE_NS, start);
                }
            }
            let t_stamp = trace.then(std::time::Instant::now);
            let mut lane_res = [0.0f64; 8];
            {
                let r = b.r.as_mut_slice();
                r[..self.n * w].fill(0.0);
                let x = b.x.as_mut_slice();
                let coeff = b.coeff.as_mut_slice();
                let outs = b.outs.as_mut_slice();
                dc_simd::residual(
                    kernel,
                    &self.matrix,
                    coeff,
                    x,
                    r,
                    &self.current_stamps,
                    outs,
                    gmin,
                    self.n_nodes,
                    w,
                );
                if !self.charge_outs.is_empty() {
                    let q_i = b.q_i.as_mut_slice();
                    crate::charge_kernels::charge_residual(kernel, w, &self.charge_rows, q_i, r);
                }
                let src = b.src.as_mut_slice();
                for row in 0..self.n {
                    for lane in 0..w {
                        r[row * w + lane] -= src[row * w + lane];
                    }
                }
                for lane in 0..real_lanes {
                    let mut max = 0.0f64;
                    for row in 0..self.n {
                        max = max.max(r[row * w + lane].abs());
                    }
                    lane_res[lane] = max;
                }
            }
            {
                let r = b.r.as_mut_slice();
                let rhs = b.rhs.as_mut_slice();
                dc_simd::permute_rhs(kernel, &self.plan.row_perm, r, rhs, w);
            }
            {
                let vals = b.vals.as_mut_slice();
                let rhs = b.rhs.as_mut_slice();
                let x_perm = b.x_perm.as_mut_slice();
                let inv = b.inv.as_mut_slice();
                let bad_mask = dc_simd::solve_block(kernel, &self.sched(), vals, rhs, x_perm, inv);
                if bad_mask != 0 {
                    let newly_bad = bad_mask & active;
                    bad |= newly_bad;
                    active &= !newly_bad;
                }
            }
            {
                let dx = b.r.as_mut_slice();
                let x_perm = b.x_perm.as_mut_slice();
                for (k, &col) in self.plan.col_perm.iter().enumerate() {
                    for lane in 0..w {
                        dx[col * w + lane] = x_perm[k * w + lane];
                    }
                }
                let x = b.x.as_mut_slice();
                for lane in 0..real_lanes {
                    let bit = 1u32 << lane;
                    if active & bit == 0 {
                        continue;
                    }
                    let mut xmax = 0.0f64;
                    let mut step = 0.0f64;
                    for node in 0..self.n_nodes {
                        xmax = xmax.max(x[node * w + lane].abs());
                        step = step.max(dx[node * w + lane].abs());
                    }
                    let converged = step <= tol_v + rel_v * xmax && lane_res[lane] <= tol_i;
                    if converged {
                        outcome.converged |= bit;
                        outcome.iters[lane] = iter;
                        outcome.residuals[lane] = lane_res[lane];
                        active &= !bit;
                    } else if !step.is_finite() {
                        active &= !bit;
                        outcome.iters[lane] = iter;
                        outcome.residuals[lane] = f64::INFINITY;
                        bad |= bit;
                    } else {
                        for node in 0..self.n_nodes {
                            let d = dx[node * w + lane].clamp(-step_cap, step_cap);
                            x[node * w + lane] += d;
                        }
                        for i in self.n_nodes..self.n {
                            x[i * w + lane] += dx[i * w + lane];
                        }
                    }
                }
            }
            if let Some(start) = t_stamp {
                trace_add(&TRACE_FWD_STAMP_LU_NS, start);
            }
        }
        for lane in 0..real_lanes {
            let bit = 1u32 << lane;
            if outcome.residuals[lane].is_infinite() {
                outcome.residuals[lane] = f64::NAN;
            }
            if active & bit != 0 {
                outcome.iters[lane] = iter.max(1);
            }
            if bad & bit != 0 {
                outcome.converged &= !bit;
            }
        }
        Ok(outcome)
    }

    /// Updates the trapezoidal previous capacitor-current / inductor-voltage
    /// state after a converged step.
    fn update_aux(&self, a: &Coeffs, kernel: RealKernel, w: usize, lanes: u32, b: &mut StepBufs) {
        if a.is_zero() {
            return;
        }
        let x = b.x.as_mut_slice();
        let cap_val = b.cap_val.as_mut_slice();
        let cap_hist = b.cap_hist.as_mut_slice();
        let cap_i = b.cap_i.as_mut_slice();
        for (ci, cap) in self.caps.iter().enumerate() {
            for lane in 0..8 {
                if lanes & (1 << lane) == 0 {
                    continue;
                }
                let v = cap.p_unk.map_or(0.0, |u| x[u as usize * w + lane])
                    - cap.n_unk.map_or(0.0, |u| x[u as usize * w + lane]);
                cap_i[ci * w + lane] = a.a0 * cap_val[ci * w + lane] * v + cap_hist[ci * w + lane];
            }
        }
        let ind_val = b.ind_val.as_mut_slice();
        let ind_hist = b.ind_hist.as_mut_slice();
        let ind_v = b.ind_v.as_mut_slice();
        for (ii, ind) in self.inductors.iter().enumerate() {
            for lane in 0..8 {
                if lanes & (1 << lane) == 0 {
                    continue;
                }
                let i = x[ind.branch as usize * w + lane];
                ind_v[ii * w + lane] = a.a0 * ind_val[ii * w + lane] * i + ind_hist[ii * w + lane];
            }
        }
        // The coupled `a0*M*i_other` term completes the winding voltage, which
        // the trapezoidal history needs.
        let mut_val = b.mut_val.as_slice();
        let mut_hist = b.mut_hist.as_slice();
        for (mi, mutual) in self.mutuals.iter().enumerate() {
            for lane in 0..8 {
                if lanes & (1 << lane) == 0 {
                    continue;
                }
                let i_a = x[mutual.row_a as usize * w + lane];
                let i_b = x[mutual.row_b as usize * w + lane];
                let m = mut_val[mi * w + lane];
                ind_v[mutual.ind_a as usize * w + lane] +=
                    a.a0 * m * i_b + mut_hist[(2 * mi) * w + lane];
                ind_v[mutual.ind_b as usize * w + lane] +=
                    a.a0 * m * i_a + mut_hist[(2 * mi + 1) * w + lane];
            }
        }
        let n_charges = self.charge_outs.len();
        if n_charges > 0 {
            let q_val = b.q_val.as_mut_slice();
            let q_prev = b.q_prev.as_mut_slice();
            let q_prev2 = b.q_prev2.as_mut_slice();
            let iq_prev = b.iq_prev.as_mut_slice();
            let q_i = b.q_i.as_mut_slice();
            crate::charge_kernels::charge_advance(
                kernel, w, n_charges, lanes, q_val, q_prev, q_prev2, iq_prev, q_i,
            );
        }
    }
}

// ----------------------------------------------------------------------
// Fixed-step lockstep batch engine
// ----------------------------------------------------------------------

impl NonlinearTransientPlan {
    fn ensure_bufs(&self, w: usize, b: &mut StepBufs) {
        b.ensure(
            self.slots,
            self.n,
            self.n_coeff,
            self.inputs.len(),
            self.n_outs,
            0,
            self.n_params,
            self.caps.len(),
            self.inductors.len(),
            self.charge_outs.len(),
            w,
        );
        let z = self.n * w;
        b.r.as_mut_slice()[z..z + w].fill(0.0);
        b.x.as_mut_slice()[z..z + w].fill(0.0);
        b.x_perm.as_mut_slice()[z..z + w].fill(0.0);
        b.x_prev.as_mut_slice()[z..z + w].fill(0.0);
        b.x_prev2.as_mut_slice()[z..z + w].fill(0.0);
    }

    fn zero_state(&self, w: usize, b: &mut StepBufs) {
        b.x.as_mut_slice()[..(self.n + 1) * w].fill(0.0);
        b.x_prev.as_mut_slice()[..(self.n + 1) * w].fill(0.0);
        b.x_prev2.as_mut_slice()[..(self.n + 1) * w].fill(0.0);
        b.x_prev3.as_mut_slice()[..self.n * w].fill(0.0);
        b.cap_i.as_mut_slice()[..self.caps.len().max(1) * w].fill(0.0);
        b.ind_v.as_mut_slice()[..self.inductors.len().max(1) * w].fill(0.0);
    }

    /// Solves the `t = 0` operating point with the reactive elements removed.
    fn dc_initial(
        &self,
        kernel: RealKernel,
        w: usize,
        real_lanes: usize,
        params: &[f64],
        scales: &[CornerScale; 8],
        cfg: &TransientConfig,
        b: &mut StepBufs,
    ) -> Result<NewtonStats, CircuitError> {
        self.fill_static(params, real_lanes, w, scales, cfg.gmin, b);
        b.x.as_mut_slice()[..self.n * w].fill(0.0);
        self.zero_state(w, b);
        b.t = [0.0; 8];
        let a = Coeffs::default();
        self.fill_reactive(&a, kernel, w, scales, b);
        self.eval_program_x(kernel, w, b)?;
        self.fill_src(0.0, w, b);
        self.newton(kernel, w, real_lanes, cfg, cfg.gmin, true, false, b)
    }

    /// Scalar `gmin` continuation rescue for one failed DC initial lane.
    fn dc_init_lane(
        &self,
        params: &[f64],
        scale: CornerScale,
        cfg: &TransientConfig,
        sc: &mut StepBufs,
    ) -> Result<(bool, usize, f64), CircuitError> {
        self.ensure_bufs(1, sc);
        let scales = [scale; 8];
        sc.x.as_mut_slice()[..self.n].fill(0.0);
        self.zero_state(1, sc);
        let mut iters = 0usize;
        let mut residual = f64::INFINITY;
        let mut ok = false;
        for &g in &[1e-3, 1e-6, 1e-9, cfg.gmin.max(1e-15)] {
            self.fill_static(params, 1, 1, &scales, g, sc);
            let a = Coeffs::default();
            self.fill_reactive(&a, RealKernel::Scalar, 1, &scales, sc);
            sc.t = [0.0; 8];
            self.eval_program_x(RealKernel::Scalar, 1, sc)?;
            self.fill_src(0.0, 1, sc);
            let stats = self.newton(RealKernel::Scalar, 1, 1, cfg, g, true, false, sc)?;
            iters += stats.iters[0];
            residual = stats.residuals[0];
            ok = stats.converged & 1 != 0;
        }
        Ok((ok, iters, residual))
    }

    /// Re-integrates one failed lane with `4` substeps of `h / 4`.
    ///
    /// The lane's persistent state is gathered into the scalar scratch block,
    /// advanced, and scattered back. Returns the Newton iteration count on
    /// success and `None` when even the sub-stepped solve fails to converge.
    #[allow(clippy::too_many_arguments)]
    fn rescue_lane(
        &self,
        params: &[f64],
        scale: CornerScale,
        t: f64,
        h: f64,
        first_order: usize,
        cfg: &TransientConfig,
        lane: usize,
        w: usize,
        b: &mut StepBufs,
        sc: &mut StepBufs,
    ) -> Result<Option<usize>, CircuitError> {
        self.ensure_bufs(1, sc);
        for i in 0..self.n {
            sc.x_prev.as_mut_slice()[i] = b.x_prev.as_mut_slice()[i * w + lane];
            sc.x_prev2.as_mut_slice()[i] = b.x_prev2.as_mut_slice()[i * w + lane];
        }
        for ci in 0..self.caps.len() {
            sc.cap_i.as_mut_slice()[ci] = b.cap_i.as_mut_slice()[ci * w + lane];
        }
        for ii in 0..self.inductors.len() {
            sc.ind_v.as_mut_slice()[ii] = b.ind_v.as_mut_slice()[ii * w + lane];
        }
        for q in 0..self.charge_outs.len() {
            sc.q_prev.as_mut_slice()[q] = b.q_prev.as_mut_slice()[q * w + lane];
            sc.q_prev2.as_mut_slice()[q] = b.q_prev2.as_mut_slice()[q * w + lane];
            sc.iq_prev.as_mut_slice()[q] = b.iq_prev.as_mut_slice()[q * w + lane];
        }
        let scales = [scale; 8];
        self.fill_static(params, 1, 1, &scales, cfg.gmin, sc);

        const SUBSTEPS: usize = 4;
        let h_sub = h / SUBSTEPS as f64;
        let mut total_iters = 0usize;
        for sub in 0..SUBSTEPS {
            let order = if sub == 0 {
                first_order
            } else {
                cfg.method.target_order()
            };
            let h_prev = if sub == 0 { h } else { h_sub };
            let a = Coeffs::for_step(cfg.method, order, h_sub, h_prev);
            {
                let x_prev = sc.x_prev.as_mut_slice();
                let x_prev2 = sc.x_prev2.as_mut_slice();
                let x = sc.x.as_mut_slice();
                if sub == 0 {
                    x[..self.n].copy_from_slice(&x_prev[..self.n]);
                } else {
                    for i in 0..self.n {
                        x[i] = 2.0 * x_prev[i] - x_prev2[i];
                    }
                }
            }
            let t_sub = t - h + (sub + 1) as f64 * h_sub;
            sc.t = [t_sub; 8];
            self.fill_reactive(&a, RealKernel::Scalar, 1, &scales, sc);
            self.eval_program_x(RealKernel::Scalar, 1, sc)?;
            self.fill_src(t_sub, 1, sc);
            let stats = self.newton(RealKernel::Scalar, 1, 1, cfg, cfg.gmin, true, false, sc)?;
            total_iters += stats.iters[0];
            if stats.converged & 1 == 0 {
                return Ok(None);
            }
            self.update_aux(&a, RealKernel::Scalar, 1, 1, sc);
            {
                let x_prev = sc.x_prev.as_mut_slice();
                let x_prev2 = sc.x_prev2.as_mut_slice();
                let x = sc.x.as_mut_slice();
                for i in 0..self.n {
                    x_prev2[i] = x_prev[i];
                    x_prev[i] = x[i];
                }
            }
        }
        let x_prev = sc.x_prev.as_mut_slice();
        let x_prev2 = sc.x_prev2.as_mut_slice();
        let x = sc.x.as_mut_slice();
        let cap_i = sc.cap_i.as_mut_slice();
        let ind_v = sc.ind_v.as_mut_slice();
        for i in 0..self.n {
            b.x.as_mut_slice()[i * w + lane] = x[i];
            b.x_prev.as_mut_slice()[i * w + lane] = x_prev[i];
            b.x_prev2.as_mut_slice()[i * w + lane] = x_prev2[i];
        }
        for ci in 0..self.caps.len() {
            b.cap_i.as_mut_slice()[ci * w + lane] = cap_i[ci];
        }
        for ii in 0..self.inductors.len() {
            b.ind_v.as_mut_slice()[ii * w + lane] = ind_v[ii];
        }
        for q in 0..self.charge_outs.len() {
            b.q_prev.as_mut_slice()[q * w + lane] = sc.q_prev.as_mut_slice()[q];
            b.q_prev2.as_mut_slice()[q * w + lane] = sc.q_prev2.as_mut_slice()[q];
            b.iq_prev.as_mut_slice()[q * w + lane] = sc.iq_prev.as_mut_slice()[q];
        }
        Ok(Some(total_iters))
    }

    /// Evaluates `Q(x_0, p)` once and seeds the charge history.
    ///
    /// Every integrator bootstraps with `q_prev = q_prev2 = Q(x_0)` and
    /// `iq_prev = 0`, so the discrete charge current of step 1 is exactly
    /// `(Q(x_1) - Q(x_0))/h` and a closed voltage trajectory integrates to
    /// `Q(v_N) - Q(v_0)`.
    fn init_charge_state(
        &self,
        kernel: RealKernel,
        w: usize,
        b: &mut StepBufs,
    ) -> Result<(), CircuitError> {
        let n_charges = self.charge_outs.len();
        if n_charges == 0 {
            return Ok(());
        }
        let len = n_charges * w;
        {
            let n = self.n;
            let x = b.x.as_mut_slice();
            let x_prev = b.x_prev.as_mut_slice();
            x[..n * w].copy_from_slice(&x_prev[..n * w]);
        }
        b.t = [0.0; 8];
        b.charge_a0 = 0.0;
        {
            let hist = b.q_hist.as_mut_slice();
            hist[..len].fill(0.0);
        }
        self.eval_program_x(kernel, w, b)?;
        {
            let outs = b.outs.as_mut_slice();
            let hist = b.q_hist.as_mut_slice();
            let q_val = b.q_val.as_mut_slice();
            let q_i = b.q_i.as_mut_slice();
            crate::charge_kernels::charge_current(
                kernel,
                w,
                &self.charge_outs,
                0.0,
                outs,
                hist,
                q_val,
                q_i,
            );
        }
        {
            let q_val = b.q_val.as_mut_slice();
            let q_prev = b.q_prev.as_mut_slice();
            let q_prev2 = b.q_prev2.as_mut_slice();
            q_prev[..len].copy_from_slice(&q_val[..len]);
            q_prev2[..len].copy_from_slice(&q_val[..len]);
        }
        b.iq_prev.as_mut_slice()[..len].fill(0.0);
        Ok(())
    }

    /// Runs one `w`-corner block of the fixed-step batch integrator.
    #[allow(clippy::too_many_arguments)]
    fn run_fixed_block(
        &self,
        kernel: RealKernel,
        w: usize,
        params: &[f64],
        real: usize,
        scales: &[CornerScale; 8],
        case0: usize,
        ic: FixedIc<'_>,
        h: f64,
        n_steps: usize,
        probes: &[usize],
        out: &mut [f64],
        stats: &BlockOut,
    ) -> Result<(), CircuitError> {
        let cfg = &self.config;
        let stride = n_steps + 1;
        with_worker(|tw| {
            let TransientWorkerScratch { block, scalar, .. } = tw;
            self.ensure_bufs(w, block);
            self.fill_static(params, real, w, scales, cfg.gmin, block);

            let all_lanes: u32 = (1u32 << real) - 1;
            let mut lane_ok: u32 = all_lanes;
            let mut fallbacks = 0usize;

            match ic {
                FixedIc::Zero => self.zero_state(w, block),
                FixedIc::ExplicitCommon(_) | FixedIc::ExplicitCorners(_) => {
                    self.zero_state(w, block);
                    for lane in 0..real {
                        for i in 0..self.n {
                            let value = match ic {
                                FixedIc::ExplicitCommon(v) => v[i],
                                FixedIc::ExplicitCorners(v) => v[(case0 + lane) * self.n + i],
                                _ => 0.0,
                            };
                            block.x_prev.as_mut_slice()[i * w + lane] = value;
                            block.x_prev2.as_mut_slice()[i * w + lane] = value;
                        }
                    }
                }
                FixedIc::DcOp => {
                    let init = self.dc_initial(kernel, w, real, params, scales, cfg, block)?;
                    let mut failed = (!init.converged) & all_lanes;
                    if failed != 0 {
                        for lane in 0..real {
                            let bit = 1u32 << lane;
                            if failed & bit == 0 {
                                continue;
                            }
                            let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
                            let (ok, iters, _) =
                                self.dc_init_lane(row, scales[lane], cfg, scalar)?;
                            stats.total_iters.fetch_add(iters as u64, Ordering::Relaxed);
                            if ok {
                                failed &= !bit;
                                fallbacks += 1;
                                for i in 0..self.n {
                                    block.x.as_mut_slice()[i * w + lane] =
                                        scalar.x.as_mut_slice()[i];
                                }
                            }
                        }
                    }
                    if failed != 0 {
                        lane_ok &= !failed;
                    }
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    for lane in 0..real {
                        for i in 0..self.n {
                            x_prev[i * w + lane] = x[i * w + lane];
                            x_prev2[i * w + lane] = x[i * w + lane];
                        }
                    }
                }
            }

            let mut total_iters = 0u64;
            let mut max_res = 0.0f64;
            let target = cfg.method.target_order();

            self.init_charge_state(kernel, w, block)?;
            record_probes(out, 0, probes, stride, 0, block, w, real);
            for step in 1..=n_steps {
                let order = if step == 1 { 1 } else { target };
                let a = Coeffs::for_step(cfg.method, order, h, h);
                let t = step as f64 * h;
                {
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    if step == 1 {
                        x[..self.n * w].copy_from_slice(&x_prev[..self.n * w]);
                    } else {
                        for i in 0..self.n * w {
                            x[i] = 2.0 * x_prev[i] - x_prev2[i];
                        }
                    }
                }
                block.t = [t; 8];
                self.fill_reactive(&a, kernel, w, scales, block);
                self.eval_program_x(kernel, w, block)?;
                self.fill_src(t, w, block);
                let result = self.newton(kernel, w, real, cfg, cfg.gmin, true, false, block)?;
                total_iters += result.iters[..real].iter().sum::<usize>() as u64;
                for lane in 0..real {
                    let residual = result.residuals[lane];
                    if residual.is_finite() {
                        max_res = max_res.max(residual);
                    }
                }

                let mut failed = (!result.converged) & all_lanes;
                let mut rescued = 0u32;
                if failed != 0 {
                    for lane in 0..real {
                        let bit = 1u32 << lane;
                        if failed & bit == 0 {
                            continue;
                        }
                        let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
                        match self.rescue_lane(
                            row,
                            scales[lane],
                            t,
                            h,
                            order,
                            cfg,
                            lane,
                            w,
                            block,
                            scalar,
                        )? {
                            Some(iters) => {
                                total_iters += iters as u64;
                                rescued |= bit;
                                fallbacks += 1;
                                failed &= !bit;
                            }
                            None => {
                                // Freeze at the last accepted state; the corner
                                // is reported as failed but never emits NaN.
                                for i in 0..self.n {
                                    block.x.as_mut_slice()[i * w + lane] =
                                        block.x_prev.as_mut_slice()[i * w + lane];
                                }
                                lane_ok &= !bit;
                            }
                        }
                    }
                }
                self.update_aux(&a, kernel, w, all_lanes & !rescued, block);
                {
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    for lane in 0..real {
                        if rescued & (1u32 << lane) != 0 {
                            continue;
                        }
                        for i in 0..self.n {
                            x_prev2[i * w + lane] = x_prev[i * w + lane];
                            x_prev[i * w + lane] = x[i * w + lane];
                        }
                    }
                }
                record_probes(out, 0, probes, stride, step, block, w, real);
            }

            stats.total_iters.fetch_add(total_iters, Ordering::Relaxed);
            stats.fallback_steps.fetch_add(fallbacks, Ordering::Relaxed);
            stats
                .max_residual_bits
                .fetch_max(max_res.to_bits(), Ordering::Relaxed);
            stats
                .converged
                .fetch_add(lane_ok.count_ones() as usize, Ordering::Relaxed);
            stats.failed.fetch_add(
                (all_lanes & !lane_ok).count_ones() as usize,
                Ordering::Relaxed,
            );
            stats.nan_count.fetch_add(
                out.iter().filter(|v| !v.is_finite()).count(),
                Ordering::Relaxed,
            );
            Ok(())
        })
    }

    /// Exact discrete-adjoint VJP for one `w`-corner fixed-step block.
    #[allow(clippy::too_many_arguments)]
    fn run_fixed_block_vjp(
        &self,
        kernel: RealKernel,
        w: usize,
        params: &[f64],
        real: usize,
        scales: &[CornerScale; 8],
        case0: usize,
        ic: FixedIc<'_>,
        h: f64,
        n_steps: usize,
        probes: &[usize],
        out_probes: &mut [f64],
        d_loss: &[f64],
        mse_target: Option<&[f64]>,
        mut out_loss: Option<&mut [f64]>,
        out_grads: &mut [f64],
        config: &TransientConfig,
        stats: &BlockOut,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        let n_probes = probes.len();
        let stride = n_steps + 1;
        with_worker(|tw| {
            let TransientWorkerScratch { block, scalar, adj } = tw;
            self.ensure_bufs(w, block);
            block.ensure_adjoint(self.rev_total_outs, w);
            self.fill_static(params, real, w, scales, config.gmin, block);
            adj.hist.ensure((n_steps + 1) * n * w);
            adj.lam_cur.ensure((n + 1) * w);
            adj.lam_next.ensure((n + 1) * w);
            adj.lam_next2.ensure((n + 1) * w);
            adj.lam_cur.as_mut_slice()[n * w..(n + 1) * w].fill(0.0);
            adj.lam_next.as_mut_slice()[n * w..(n + 1) * w].fill(0.0);
            adj.lam_next2.as_mut_slice()[n * w..(n + 1) * w].fill(0.0);
            adj.mu_cur
                .ensure((self.caps.len() + self.inductors.len()).max(1) * w);
            adj.mu_next
                .ensure((self.caps.len() + self.inductors.len()).max(1) * w);
            let n_charges = self.charge_outs.len();
            if n_charges > 0 {
                let len = n_charges * w;
                adj.q.s_next.ensure(len);
                adj.q.s_next2.ensure(len);
                adj.q.s_cur.ensure(len);
                adj.q.mu_next.ensure(len);
                adj.q.mu_cur.ensure(len);
                adj.q.coef.ensure(len);
                adj.q.eta.ensure(len);
                adj.q.eta0.ensure(len);
            }
            adj.base_common.ensure(self.slots * w);
            adj.base_step1.ensure(self.slots * w);
            adj.coefs
                .ensure((self.caps.len() + self.inductors.len() + self.mutuals.len()).max(1) * w);
            adj.a_lin.ensure(self.adj_lin_kernels.len().max(1) * w);
            adj.a_reac.ensure(self.adj_reac_kernels.len().max(1) * w);
            adj.a_rhs.ensure(self.adj_rhs_kernels.len().max(1) * w);
            adj.grad_vec.ensure(self.n_params.max(1) * w);
            adj.dloss.ensure((real * n_probes * stride).max(1));
            // Per-block static coefficients: C/L values (and corner scales).
            {
                let coefs = adj.coefs.as_mut_slice();
                let pad = block.params_pad.as_mut_slice();
                for lane in 0..w {
                    let lane_params = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                    let mut e = 0usize;
                    for cap in &self.caps {
                        coefs[e * w + lane] = self.resolve(cap.value, lane_params) * scales[lane].c;
                        e += 1;
                    }
                    for ind in &self.inductors {
                        coefs[e * w + lane] = self.resolve(ind.value, lane_params) * scales[lane].l;
                        e += 1;
                    }
                    for mutual in &self.mutuals {
                        let k = self.resolve(mutual.k, lane_params);
                        let la = self.resolve(mutual.la, lane_params) * scales[lane].l;
                        let lb = self.resolve(mutual.lb, lane_params) * scales[lane].l;
                        coefs[e * w + lane] = k * (la * lb).max(0.0).sqrt();
                        e += 1;
                    }
                }
            }
            // Constant Y_lin + alpha_0 M templates (common step and BDF-1
            // bootstrap). The reverse loop copies these into `vals`.
            {
                let common = Coeffs::for_step(config.method, config.method.target_order(), h, h);
                self.fill_reactive_matrix(&common, w, scales, block);
                adj.base_common.as_mut_slice()[..self.slots * w]
                    .copy_from_slice(&block.lin_base.as_mut_slice()[..self.slots * w]);
                let step1 = Coeffs::bdf1(h);
                self.fill_reactive_matrix(&step1, w, scales, block);
                adj.base_step1.as_mut_slice()[..self.slots * w]
                    .copy_from_slice(&block.lin_base.as_mut_slice()[..self.slots * w]);
            }
            let trace = adjoint_trace_on();
            let t_fwd = trace.then(std::time::Instant::now);

            let all_lanes: u32 = (1u32 << real) - 1;
            let mut lane_ok: u32 = all_lanes;
            let mut substepped: u32 = 0;
            let mut fallbacks = 0usize;

            match ic {
                FixedIc::Zero => self.zero_state(w, block),
                FixedIc::ExplicitCommon(_) | FixedIc::ExplicitCorners(_) => {
                    self.zero_state(w, block);
                    for lane in 0..real {
                        for i in 0..n {
                            let value = match ic {
                                FixedIc::ExplicitCommon(v) => v[i],
                                FixedIc::ExplicitCorners(v) => v[(case0 + lane) * n + i],
                                _ => 0.0,
                            };
                            block.x_prev.as_mut_slice()[i * w + lane] = value;
                            block.x_prev2.as_mut_slice()[i * w + lane] = value;
                            block.x.as_mut_slice()[i * w + lane] = value;
                        }
                    }
                }
                FixedIc::DcOp => {
                    let init = self.dc_initial(kernel, w, real, params, scales, config, block)?;
                    let mut failed = (!init.converged) & all_lanes;
                    if failed != 0 {
                        for lane in 0..real {
                            let bit = 1u32 << lane;
                            if failed & bit == 0 {
                                continue;
                            }
                            let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
                            let (ok, iters, _) =
                                self.dc_init_lane(row, scales[lane], config, scalar)?;
                            stats.total_iters.fetch_add(iters as u64, Ordering::Relaxed);
                            if ok {
                                failed &= !bit;
                                fallbacks += 1;
                                for i in 0..n {
                                    block.x.as_mut_slice()[i * w + lane] =
                                        scalar.x.as_mut_slice()[i];
                                }
                            }
                        }
                    }
                    if failed != 0 {
                        lane_ok &= !failed;
                    }
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    for lane in 0..real {
                        for i in 0..n {
                            x_prev[i * w + lane] = x[i * w + lane];
                            x_prev2[i * w + lane] = x[i * w + lane];
                        }
                    }
                }
            }

            // x_0 is the state used by the first step's history term.
            let t_init = trace.then(std::time::Instant::now);
            self.init_charge_state(kernel, w, block)?;
            if let Some(start) = t_init {
                trace_add(&TRACE_FWD_PROG_NS, start);
            }
            {
                let hist = adj.hist.as_mut_slice();
                let x_prev = block.x_prev.as_mut_slice();
                for lane in 0..real {
                    for i in 0..n {
                        hist[(i) * w + lane] = x_prev[i * w + lane];
                    }
                }
                for lane in real..w {
                    let source = lane.min(real.saturating_sub(1));
                    for i in 0..n {
                        hist[i * w + lane] = hist[i * w + source];
                    }
                }
            }
            record_probes(out_probes, 0, probes, stride, 0, block, w, real);

            let mut total_iters = 0u64;
            let mut max_res = 0.0f64;
            let target = config.method.target_order();
            for step in 1..=n_steps {
                let order = if step == 1 { 1 } else { target };
                let a = Coeffs::for_step(config.method, order, h, h);
                let t = step as f64 * h;
                let t_other = trace.then(std::time::Instant::now);
                {
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    if step == 1 {
                        x[..n * w].copy_from_slice(&x_prev[..n * w]);
                    } else {
                        for i in 0..n * w {
                            x[i] = 2.0 * x_prev[i] - x_prev2[i];
                        }
                    }
                }
                if let Some(start) = t_other {
                    trace_add(&TRACE_FWD_OTHER_NS, start);
                }
                block.t = [t; 8];
                let t_react = trace.then(std::time::Instant::now);
                self.fill_reactive(&a, kernel, w, scales, block);
                if let Some(start) = t_react {
                    trace_add(&TRACE_FWD_REACT_NS, start);
                }
                let t_prog = trace.then(std::time::Instant::now);
                self.eval_program_x(kernel, w, block)?;
                if let Some(start) = t_prog {
                    trace_add(&TRACE_FWD_PROG_NS, start);
                }
                let t_src = trace.then(std::time::Instant::now);
                self.fill_src(t, w, block);
                if let Some(start) = t_src {
                    trace_add(&TRACE_FWD_STAMP_LU_NS, start);
                }
                let result =
                    self.newton(kernel, w, real, config, config.gmin, true, trace, block)?;
                total_iters += result.iters[..real].iter().sum::<usize>() as u64;
                for lane in 0..real {
                    let residual = result.residuals[lane];
                    if residual.is_finite() {
                        max_res = max_res.max(residual);
                    }
                }
                let mut failed = (!result.converged) & all_lanes;
                let mut rescued = 0u32;
                if failed != 0 {
                    for lane in 0..real {
                        let bit = 1u32 << lane;
                        if failed & bit == 0 {
                            continue;
                        }
                        let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
                        match self.rescue_lane(
                            row,
                            scales[lane],
                            t,
                            h,
                            order,
                            config,
                            lane,
                            w,
                            block,
                            scalar,
                        )? {
                            Some(iters) => {
                                total_iters += iters as u64;
                                rescued |= bit;
                                substepped |= bit;
                                fallbacks += 1;
                                failed &= !bit;
                            }
                            None => {
                                for i in 0..n {
                                    block.x.as_mut_slice()[i * w + lane] =
                                        block.x_prev.as_mut_slice()[i * w + lane];
                                }
                                lane_ok &= !bit;
                            }
                        }
                    }
                }
                let t_other = trace.then(std::time::Instant::now);
                self.update_aux(&a, kernel, w, all_lanes & !rescued, block);
                {
                    let x = block.x.as_mut_slice();
                    let x_prev = block.x_prev.as_mut_slice();
                    let x_prev2 = block.x_prev2.as_mut_slice();
                    for lane in 0..real {
                        if rescued & (1u32 << lane) != 0 {
                            continue;
                        }
                        for i in 0..n {
                            x_prev2[i * w + lane] = x_prev[i * w + lane];
                            x_prev[i * w + lane] = x[i * w + lane];
                        }
                    }
                }
                if let Some(start) = t_other {
                    trace_add(&TRACE_FWD_OTHER_NS, start);
                }
                {
                    let hist = adj.hist.as_mut_slice();
                    let x = block.x.as_mut_slice();
                    for lane in 0..real {
                        for i in 0..n {
                            hist[(step * n + i) * w + lane] = x[i * w + lane];
                        }
                    }
                    for lane in real..w {
                        let source = lane.min(real.saturating_sub(1));
                        for i in 0..n {
                            hist[(step * n + i) * w + lane] = hist[(step * n + i) * w + source];
                        }
                    }
                }
                record_probes(out_probes, 0, probes, stride, step, block, w, real);
            }

            if let Some(t) = t_fwd {
                trace_add(&TRACE_FWD_NS, t);
            }
            let d_loss = if let Some(mse_target) = mse_target {
                let dloss = adj.dloss.as_mut_slice();
                let total = (n_probes * stride) as f64;
                if total > 0.0 {
                    for lane in 0..real {
                        let mut loss = 0.0;
                        for p in 0..n_probes {
                            for step in 0..=n_steps {
                                let idx = (lane * n_probes + p) * stride + step;
                                let diff = out_probes[idx] - mse_target[idx];
                                loss += diff * diff;
                                dloss[idx] = 2.0 * diff / total;
                            }
                        }
                        if let Some(out) = out_loss.as_deref_mut() {
                            out[lane] = loss / total;
                        }
                    }
                } else if let Some(out) = out_loss.as_deref_mut() {
                    out[..real].fill(0.0);
                }
                &adj.dloss.as_mut_slice()[..real * n_probes * stride]
            } else {
                d_loss
            };

            // ----------------------------------------------------------
            // Reverse pass
            // ----------------------------------------------------------
            adj.lam_next.as_mut_slice()[..(n + 1) * w].fill(0.0);
            adj.lam_next2.as_mut_slice()[..(n + 1) * w].fill(0.0);
            let n_react = self.caps.len() + self.inductors.len();
            adj.mu_next.as_mut_slice()[..(n_react.max(1)) * w].fill(0.0);
            if n_charges > 0 {
                let len = n_charges * w;
                adj.q.s_next.as_mut_slice()[..len].fill(0.0);
                adj.q.s_next2.as_mut_slice()[..len].fill(0.0);
                adj.q.mu_next.as_mut_slice()[..len].fill(0.0);
                adj.q.s_cur.as_mut_slice()[..len].fill(0.0);
                adj.q.mu_cur.as_mut_slice()[..len].fill(0.0);
            }
            let mut bad_lanes: u32 = (substepped | (!lane_ok & all_lanes)) & all_lanes;
            adj.a_lin.as_mut_slice()[..self.adj_lin_kernels.len() * w].fill(0.0);
            adj.a_reac.as_mut_slice()[..self.adj_reac_kernels.len() * w].fill(0.0);
            adj.a_rhs.as_mut_slice()[..self.adj_rhs_kernels.len() * w].fill(0.0);
            adj.grad_vec.as_mut_slice()[..self.n_params * w].fill(0.0);

            if real > 0 {
                for step in (1..=n_steps).rev() {
                    let order = if step == 1 { 1 } else { target };
                    let a = Coeffs::for_step(config.method, order, h, h);
                    {
                        let hist = adj.hist.as_mut_slice();
                        let x = block.x.as_mut_slice();
                        let x_prev = block.x_prev.as_mut_slice();
                        let x_prev2 = block.x_prev2.as_mut_slice();
                        for lane in 0..w {
                            let source = lane.min(real - 1);
                            for i in 0..n {
                                x[i * w + lane] = hist[(step * n + i) * w + source];
                                x_prev[i * w + lane] = hist[((step - 1) * n + i) * w + source];
                                x_prev2[i * w + lane] = if step >= 2 {
                                    hist[((step - 2) * n + i) * w + source]
                                } else {
                                    x_prev[i * w + lane]
                                };
                            }
                        }
                        block.cap_i.as_mut_slice()[..self.caps.len().max(1) * w].fill(0.0);
                        block.ind_v.as_mut_slice()[..self.inductors.len().max(1) * w].fill(0.0);
                    }
                    block.t = [step as f64 * h; 8];
                    let t_stamp = trace.then(std::time::Instant::now);
                    {
                        let vals = block.vals.as_mut_slice();
                        let base = if step == 1 {
                            adj.base_step1.as_mut_slice()
                        } else {
                            adj.base_common.as_mut_slice()
                        };
                        vals[..self.slots * w].copy_from_slice(&base[..self.slots * w]);
                    }
                    if let Some(t) = t_stamp {
                        trace_add(&TRACE_STAMP_NS, t);
                    }
                    let t_prog = trace.then(std::time::Instant::now);
                    let combined = self.rev_total_outs > 0;
                    if combined {
                        // The shape-templated rows are re-evaluated from the
                        // *current* step's history, so `b.outs` must be
                        // refreshed before the placeholder overwrite reads it;
                        // otherwise every reverse step linearises about the
                        // final forward iterate and the VJP is systematically
                        // low (~2e-3).
                        if self.templated_forward.is_some() {
                            self.eval_program_x(kernel, w, block)?;
                        }
                        self.eval_adjoint_x(kernel, w, block)?;
                    } else {
                        self.eval_program_x(kernel, w, block)?;
                    }
                    if let Some(t) = t_prog {
                        trace_add(&TRACE_PROG_NS, t);
                    }
                    let t_stamp = trace.then(std::time::Instant::now);
                    {
                        let vals = block.vals.as_mut_slice();
                        if combined {
                            // The reverse programme's leading columns are the
                            // `reverse_base` rows, which are placeholders when a
                            // device is shape-templated. Overwrite them with the
                            // live forward values, exactly as
                            // `NonlinearDcPlan::eval_adjoint_x` does.
                            if self.templated_forward.is_some() {
                                // Scatter through the dense->reverse-column map;
                                // a positional copy misaligns the charge rows.
                                let outs = block.outs.as_slice();
                                let adj = block.adj_outs.as_mut_slice();
                                for (col, &dense) in self.rev_dense_to_col.iter().enumerate() {
                                    let src = dense as usize * w;
                                    let dst = col * w;
                                    if src + w <= outs.len() && dst + w <= adj.len() {
                                        adj[dst..dst + w].copy_from_slice(&outs[src..src + w]);
                                    }
                                }
                            }
                            let adj = block.adj_outs.as_mut_slice();
                            dc_simd::stamp_jacobian(
                                kernel,
                                &self.reverse_jac_stamps,
                                &adj[..self.adjoint_program.base_output_count() * w],
                                vals,
                                w,
                            );
                        } else {
                            let outs = block.outs.as_mut_slice();
                            dc_simd::stamp_jacobian(kernel, &self.jac_stamps, outs, vals, w);
                        }
                    }
                    if !self.charge_outs.is_empty() {
                        let base = self.adjoint_program.base_output_count() * w;
                        let adj_outs = block.adj_outs.as_mut_slice();
                        let vals = block.vals.as_mut_slice();
                        let t_chg = trace.then(std::time::Instant::now);
                        self.charge_rev_jac(kernel, w, a.a0, &mut adj_outs[..base], vals);
                        if let Some(start) = t_chg {
                            trace_add(&TRACE_REV_CHARGE_NS, start);
                        }
                    }
                    let bad = dc_simd::factor_block(
                        kernel,
                        &self.sched(),
                        block.vals.as_mut_slice(),
                        block.inv.as_mut_slice(),
                    );
                    bad_lanes |= bad & all_lanes;
                    if let Some(t) = t_stamp {
                        trace_add(&TRACE_STAMP_NS, t);
                    }

                    let t_rhs = trace.then(std::time::Instant::now);
                    {
                        let rhs = block.r.as_mut_slice();
                        rhs[..(n + 1) * w].fill(0.0);
                        for lane in 0..real {
                            for (j, &probe) in probes.iter().enumerate() {
                                rhs[probe * w + lane] +=
                                    d_loss[(lane * n_probes + j) * stride + step];
                            }
                        }
                        if config.method == TransientMethod::Trapezoidal {
                            let coupling = if step == 1 { 3.0 / h } else { 4.0 / h };
                            crate::adjoint_kernels::accum_bt(
                                kernel,
                                w,
                                &self.adj_mt_kernels,
                                adj.coefs.as_mut_slice(),
                                adj.mu_next.as_mut_slice(),
                                -coupling,
                                rhs,
                            );
                            if !self.adj_mut_mt_kernels.is_empty() {
                                crate::adjoint_kernels::accum_bt(
                                    kernel,
                                    w,
                                    &self.adj_mut_mt_kernels,
                                    adj.coefs.as_mut_slice(),
                                    adj.mu_next.as_mut_slice(),
                                    -coupling,
                                    rhs,
                                );
                            }
                        } else {
                            // Step 1 is a BDF-1 bootstrap, but F_2 and F_3 still
                            // depend on x_1 through the BDF-2 coefficients.
                            let mut coupling = a;
                            if self.config.method == TransientMethod::Bdf2 && step == 1 {
                                coupling = Coeffs::bdf2(h, h);
                            }
                            if coupling.a2 != 0.0 {
                                crate::adjoint_kernels::accum_mt2(
                                    kernel,
                                    w,
                                    &self.adj_mt_kernels,
                                    adj.coefs.as_mut_slice(),
                                    adj.lam_next.as_mut_slice(),
                                    -coupling.a1,
                                    adj.lam_next2.as_mut_slice(),
                                    -coupling.a2,
                                    rhs,
                                );
                                if !self.adj_mut_mt_kernels.is_empty() {
                                    crate::adjoint_kernels::accum_mt2(
                                        kernel,
                                        w,
                                        &self.adj_mut_mt_kernels,
                                        adj.coefs.as_mut_slice(),
                                        adj.lam_next.as_mut_slice(),
                                        -coupling.a1,
                                        adj.lam_next2.as_mut_slice(),
                                        -coupling.a2,
                                        rhs,
                                    );
                                }
                            } else {
                                crate::adjoint_kernels::accum_mt(
                                    kernel,
                                    w,
                                    &self.adj_mt_kernels,
                                    adj.coefs.as_mut_slice(),
                                    adj.lam_next.as_mut_slice(),
                                    -coupling.a1,
                                    rhs,
                                );
                                if !self.adj_mut_mt_kernels.is_empty() {
                                    crate::adjoint_kernels::accum_mt(
                                        kernel,
                                        w,
                                        &self.adj_mut_mt_kernels,
                                        adj.coefs.as_mut_slice(),
                                        adj.lam_next.as_mut_slice(),
                                        -coupling.a1,
                                        rhs,
                                    );
                                }
                            }
                        }
                        if !self.charge_outs.is_empty() {
                            let base = self.adjoint_program.base_output_count() * w;
                            let adj_outs = block.adj_outs.as_mut_slice();
                            let t_chg = trace.then(std::time::Instant::now);
                            self.charge_rev_rhs(
                                kernel,
                                w,
                                h,
                                step,
                                config,
                                a,
                                &mut adj.q,
                                &mut adj_outs[..base],
                                rhs,
                            );
                            if let Some(start) = t_chg {
                                trace_add(&TRACE_REV_CHARGE_NS, start);
                            }
                        }
                        if let Some(t) = t_rhs {
                            trace_add(&TRACE_RHS_NS, t);
                        }
                        let t_tr = trace.then(std::time::Instant::now);
                        let sched = self.sched();
                        let lam_cur = block.x_perm.as_mut_slice();
                        let tmp = block.src.as_mut_slice();
                        dc_simd::lu_solve_transpose_block(
                            kernel,
                            &sched,
                            block.vals.as_mut_slice(),
                            block.inv.as_mut_slice(),
                            rhs,
                            lam_cur,
                            tmp,
                            w,
                        );
                        if let Some(t) = t_tr {
                            trace_add(&TRACE_TRANSPOSE_NS, t);
                        }
                    }

                    let t_acc = trace.then(std::time::Instant::now);
                    if config.method == TransientMethod::Trapezoidal {
                        crate::adjoint_kernels::accum_mu(
                            kernel,
                            w,
                            &self.adj_mu_kernels,
                            block.x_perm.as_mut_slice(),
                            adj.mu_cur.as_mut_slice(),
                            adj.mu_next.as_mut_slice(),
                        );
                    }
                    if !self.charge_outs.is_empty() {
                        let lam = block.x_perm.as_mut_slice();
                        let adj_outs = block.adj_outs.as_mut_slice();
                        let grad = adj.grad_vec.as_mut_slice();
                        self.charge_rev_eta(
                            kernel, w, h, step, config, a, lam, adj_outs, &mut adj.q, grad,
                        );
                    }
                    {
                        let lam = block.x_perm.as_mut_slice();
                        let x = block.x.as_mut_slice();
                        let x_prev = block.x_prev.as_mut_slice();
                        let x_prev2 = block.x_prev2.as_mut_slice();
                        let adj_outs = block.adj_outs.as_mut_slice();
                        let trap = config.method == TransientMethod::Trapezoidal;
                        crate::adjoint_kernels::accum_all(
                            kernel,
                            w,
                            &self.adj_lin_kernels,
                            lam,
                            x,
                            adj.a_lin.as_mut_slice(),
                            &self.adj_reac_kernels,
                            if trap { adj.mu_cur.as_mut_slice() } else { &[] },
                            x_prev,
                            x_prev2,
                            a.a0,
                            a.a1,
                            a.a2,
                            trap,
                            adj.a_reac.as_mut_slice(),
                            &self.adj_rhs_kernels,
                            adj.a_rhs.as_mut_slice(),
                            &self.adj_nl_kernels,
                            adj_outs,
                            adj.grad_vec.as_mut_slice(),
                        );
                    }
                    if config.method == TransientMethod::Trapezoidal {
                        let mu_cur = adj.mu_cur.as_mut_slice();
                        let mu_next = adj.mu_next.as_mut_slice();
                        mu_next[..n_react.max(1) * w]
                            .copy_from_slice(&mu_cur[..n_react.max(1) * w]);
                    } else {
                        let lam = block.x_perm.as_mut_slice();
                        adj.lam_next2.as_mut_slice()[..(n + 1) * w]
                            .copy_from_slice(&adj.lam_next.as_mut_slice()[..(n + 1) * w]);
                        adj.lam_next.as_mut_slice()[..(n + 1) * w]
                            .copy_from_slice(&lam[..(n + 1) * w]);
                    }
                    if let Some(t) = t_acc {
                        trace_add(&TRACE_ACCUM_NS, t);
                    }
                }

                if !self.charge_outs.is_empty() {
                    let t_chg = trace.then(std::time::Instant::now);
                    self.charge_eta0(w, h, config, &mut adj.q);
                    if let Some(start) = t_chg {
                        trace_add(&TRACE_REV_CHARGE_NS, start);
                    }
                }

                // ------------------------------------------------------
                // Exact InitialCondition::DcOp backpropagation
                // ------------------------------------------------------
                if matches!(config.ic, InitialCondition::DcOp) {
                    let t_dcop = trace.then(std::time::Instant::now);
                    {
                        let hist = adj.hist.as_mut_slice();
                        let x = block.x.as_mut_slice();
                        let x_prev = block.x_prev.as_mut_slice();
                        let x_prev2 = block.x_prev2.as_mut_slice();
                        for lane in 0..w {
                            let source = lane.min(real - 1);
                            for i in 0..n {
                                let value = hist[i * w + source];
                                x[i * w + lane] = value;
                                x_prev[i * w + lane] = value;
                                x_prev2[i * w + lane] = value;
                            }
                        }
                    }
                    self.fill_static(params, real, w, scales, config.gmin, block);
                    block.t = [0.0; 8];
                    let combined = self.rev_total_outs > 0;
                    if combined {
                        // The shape-templated rows are re-evaluated from the
                        // *current* step's history, so `b.outs` must be
                        // refreshed before the placeholder overwrite reads it;
                        // otherwise every reverse step linearises about the
                        // final forward iterate and the VJP is systematically
                        // low (~2e-3).
                        if self.templated_forward.is_some() {
                            self.eval_program_x(kernel, w, block)?;
                        }
                        self.eval_adjoint_x(kernel, w, block)?;
                    } else {
                        self.eval_program_x(kernel, w, block)?;
                    }
                    {
                        let vals = block.vals.as_mut_slice();
                        let lin_static = block.lin_static.as_mut_slice();
                        vals[..self.slots * w].copy_from_slice(&lin_static[..self.slots * w]);
                    }
                    {
                        let vals = block.vals.as_mut_slice();
                        if combined {
                            let adj = block.adj_outs.as_mut_slice();
                            dc_simd::stamp_jacobian(
                                kernel,
                                &self.reverse_jac_stamps,
                                &adj[..self.adjoint_program.base_output_count() * w],
                                vals,
                                w,
                            );
                        } else {
                            let outs = block.outs.as_mut_slice();
                            dc_simd::stamp_jacobian(kernel, &self.jac_stamps, outs, vals, w);
                        }
                    }
                    let bad = dc_simd::factor_block(
                        kernel,
                        &self.sched(),
                        block.vals.as_mut_slice(),
                        block.inv.as_mut_slice(),
                    );
                    bad_lanes |= bad & all_lanes;
                    {
                        let rhs = block.r.as_mut_slice();
                        rhs[..(n + 1) * w].fill(0.0);
                        for lane in 0..real {
                            for (j, &probe) in probes.iter().enumerate() {
                                rhs[probe * w + lane] += d_loss[(lane * n_probes + j) * stride];
                            }
                        }
                        if config.method == TransientMethod::Trapezoidal && n_steps >= 1 {
                            crate::adjoint_kernels::accum_bt(
                                kernel,
                                w,
                                &self.adj_mt_kernels,
                                adj.coefs.as_mut_slice(),
                                adj.mu_next.as_mut_slice(),
                                -1.0 / h,
                                rhs,
                            );
                        } else {
                            if self.config.method == TransientMethod::Bdf2 && n_steps >= 2 {
                                let alpha2 = Coeffs::bdf2(h, h).a2;
                                crate::adjoint_kernels::accum_mt2(
                                    kernel,
                                    w,
                                    &self.adj_mt_kernels,
                                    adj.coefs.as_mut_slice(),
                                    adj.lam_next.as_mut_slice(),
                                    1.0 / h,
                                    adj.lam_next2.as_mut_slice(),
                                    -alpha2,
                                    rhs,
                                );
                            } else {
                                crate::adjoint_kernels::accum_mt(
                                    kernel,
                                    w,
                                    &self.adj_mt_kernels,
                                    adj.coefs.as_mut_slice(),
                                    adj.lam_next.as_mut_slice(),
                                    1.0 / h,
                                    rhs,
                                );
                            }
                        }
                        if !self.charge_outs.is_empty() {
                            let base = self.adjoint_program.base_output_count() * w;
                            let adj_outs = block.adj_outs.as_mut_slice();
                            let t_chg = trace.then(std::time::Instant::now);
                            self.charge_eta0_rhs(kernel, w, &mut adj.q, &adj_outs[..base], rhs);
                            if let Some(start) = t_chg {
                                trace_add(&TRACE_REV_CHARGE_NS, start);
                            }
                        }
                        let sched = self.sched();
                        let lam_cur = block.x_perm.as_mut_slice();
                        let tmp = block.src.as_mut_slice();
                        dc_simd::lu_solve_transpose_block(
                            kernel,
                            &sched,
                            block.vals.as_mut_slice(),
                            block.inv.as_mut_slice(),
                            rhs,
                            lam_cur,
                            tmp,
                            w,
                        );
                    }
                    {
                        let lam = block.x_perm.as_mut_slice();
                        let x = block.x.as_mut_slice();
                        let adj_outs = block.adj_outs.as_mut_slice();
                        crate::adjoint_kernels::accum_lin(
                            kernel,
                            w,
                            &self.adj_lin_kernels,
                            lam,
                            x,
                            adj.a_lin.as_mut_slice(),
                        );
                        crate::adjoint_kernels::accum_rhs(
                            kernel,
                            w,
                            &self.adj_rhs_kernels,
                            lam,
                            adj.a_rhs.as_mut_slice(),
                        );
                        crate::adjoint_kernels::accum_nl(
                            kernel,
                            w,
                            &self.adj_nl_kernels,
                            lam,
                            adj_outs,
                            adj.grad_vec.as_mut_slice(),
                        );
                        if !self.charge_outs.is_empty() {
                            let adj_outs = block.adj_outs.as_mut_slice();
                            let grad = adj.grad_vec.as_mut_slice();
                            let t_chg = trace.then(std::time::Instant::now);
                            self.charge_eta0_qp(kernel, w, adj_outs, &adj.q, grad);
                            if let Some(start) = t_chg {
                                trace_add(&TRACE_REV_CHARGE_NS, start);
                            }
                        }
                    }
                    if let Some(t) = t_dcop {
                        trace_add(&TRACE_DCOP_NS, t);
                    }
                } else if !self.charge_outs.is_empty() {
                    let hist = adj.hist.as_mut_slice();
                    let grad = adj.grad_vec.as_mut_slice();
                    let t_chg = trace.then(std::time::Instant::now);
                    self.charge_x0_qp(kernel, w, real, block, hist, &adj.q, grad)?;
                    if let Some(start) = t_chg {
                        trace_add(&TRACE_REV_CHARGE_NS, start);
                    }
                }

                // Once per block: contract the hoisted linear/reactive/RHS
                // branch accumulators into the parameter gradient vector.
                let t_static = trace.then(std::time::Instant::now);
                crate::adjoint::contract_linear(
                    &self.adj_lin_plans,
                    adj.a_lin.as_mut_slice(),
                    w,
                    real,
                    params,
                    self.n_params,
                    adj.grad_vec.as_mut_slice(),
                );
                crate::adjoint::contract_reactive(
                    &self.adj_reac_plans,
                    adj.a_reac.as_mut_slice(),
                    w,
                    real,
                    params,
                    self.n_params,
                    adj.grad_vec.as_mut_slice(),
                );
                if !self.mutual_grad_plans.is_empty() {
                    self.contract_mutual_grads(
                        adj.a_reac.as_mut_slice(),
                        w,
                        real,
                        params,
                        adj.grad_vec.as_mut_slice(),
                    );
                }
                {
                    let grad = adj.grad_vec.as_mut_slice();
                    let a_rhs = adj.a_rhs.as_mut_slice();
                    for (e, (param, sign)) in self.adj_rhs_meta.iter().enumerate() {
                        for lane in 0..real {
                            grad[*param as usize * w + lane] += a_rhs[e * w + lane] * sign;
                        }
                    }
                    for lane in 0..real {
                        for p in 0..self.n_params {
                            out_grads[lane * self.n_params + p] = grad[p * w + lane];
                        }
                    }
                }
                if let Some(t) = t_static {
                    trace_add(&TRACE_STATIC_NS, t);
                }
            }

            if bad_lanes != 0 {
                for lane in 0..real {
                    if bad_lanes & (1u32 << lane) != 0 {
                        let start = lane * self.n_params;
                        out_grads[start..start + self.n_params].fill(f64::NAN);
                    }
                }
                lane_ok &= !bad_lanes;
            }

            stats.total_iters.fetch_add(total_iters, Ordering::Relaxed);
            stats.fallback_steps.fetch_add(fallbacks, Ordering::Relaxed);
            stats
                .max_residual_bits
                .fetch_max(max_res.to_bits(), Ordering::Relaxed);
            stats
                .converged
                .fetch_add(lane_ok.count_ones() as usize, Ordering::Relaxed);
            stats.failed.fetch_add(
                (all_lanes & !lane_ok).count_ones() as usize,
                Ordering::Relaxed,
            );
            stats.nan_count.fetch_add(
                out_probes.iter().filter(|v| !v.is_finite()).count(),
                Ordering::Relaxed,
            );
            if trace {
                TRACE_BLOCKS.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })
    }

    fn contract_mutual_grads(
        &self,
        acc: &[f64],
        w: usize,
        real: usize,
        params: &[f64],
        grad: &mut [f64],
    ) {
        use crate::adjoint::{param_deriv_factor, ParamDeriv};
        fn apply(
            value: LinValue,
            weight: f64,
            params: &[f64],
            lane: usize,
            n_params: usize,
            grad: &mut [f64],
            w: usize,
        ) {
            let mut one = |deriv: ParamDeriv| {
                grad[deriv.param as usize * w + lane] -=
                    weight * param_deriv_factor(&deriv, params, lane, n_params);
            };
            match value {
                LinValue::Static(_) => {}
                LinValue::Scaled { .. } => {}
                LinValue::Param { index, inverse } => one(ParamDeriv {
                    param: index,
                    inverse,
                    other: u32::MAX,
                }),
                LinValue::Pair { a, b, inverse } => {
                    one(ParamDeriv {
                        param: a,
                        inverse,
                        other: b,
                    });
                    one(ParamDeriv {
                        param: b,
                        inverse,
                        other: a,
                    });
                }
            }
        }
        for plan in &self.mutual_grad_plans {
            let e = plan.kernel_index as usize;
            for lane in 0..real {
                let row = &params[lane * self.n_params..(lane + 1) * self.n_params];
                let k = self.resolve(plan.k, row);
                let la = self.resolve(plan.la, row);
                let lb = self.resolve(plan.lb, row);
                let dmdk = (la * lb).max(0.0).sqrt();
                let dmdla = 0.5 * k * (lb / la).max(0.0).sqrt();
                let dmdb = 0.5 * k * (la / lb).max(0.0).sqrt();
                let a = acc[e * w + lane];
                apply(plan.k, a * dmdk, params, lane, self.n_params, grad, w);
                apply(plan.la, a * dmdla, params, lane, self.n_params, grad, w);
                apply(plan.lb, a * dmdb, params, lane, self.n_params, grad, w);
            }
        }
    }

    /// Lockstep fixed-step multi-corner integration into a caller-owned flat
    /// waveform buffer.
    ///
    /// The output layout is
    /// `out[corner * n_probes * (n_steps + 1) + probe * (n_steps + 1) + step]`
    /// with `step = 0` holding the initial condition. This entry point performs
    /// **no heap allocation** after the thread-local scratch has been warmed up.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        scales: Option<&[CornerScale]>,
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        out: &mut [f64],
        mode: SimdMode,
    ) -> Result<TransientBatchResult, CircuitError> {
        let cfg = &self.config;
        if corners.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} corner parameter values, got {}",
                n_corners * self.n_params,
                corners.len()
            )));
        }
        if let Some(scales) = scales {
            if scales.len() < n_corners {
                return Err(CircuitError::Shape("corner scale list is too short".into()));
            }
        }
        if !(t_stop.is_finite() && t_stop > 0.0) || n_steps == 0 {
            return Err(CircuitError::Shape(
                "transient stop time and step count must be positive".into(),
            ));
        }
        for &probe in probe_unknowns {
            if probe >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe unknown {probe} out of range ({} unknowns)",
                    self.n
                )));
            }
        }
        let n_probes = probe_unknowns.len();
        let stride = n_steps + 1;
        let needed = n_corners * n_probes * stride;
        if out.len() < needed {
            return Err(CircuitError::Shape(format!(
                "transient output buffer needs {needed} values, got {}",
                out.len()
            )));
        }

        let ic = match &cfg.ic {
            InitialCondition::Zero => FixedIc::Zero,
            InitialCondition::DcOp => FixedIc::DcOp,
            InitialCondition::Explicit(values) => {
                if values.len() == self.n {
                    FixedIc::ExplicitCommon(values)
                } else if values.len() == n_corners * self.n {
                    FixedIc::ExplicitCorners(values)
                } else {
                    return Err(CircuitError::Shape(format!(
                        "explicit initial condition needs {} or {} values, got {}",
                        self.n,
                        n_corners * self.n,
                        values.len()
                    )));
                }
            }
        };

        let mode = transient_mode(mode);
        let kernel = dc_adaptive_kernel(mode, n_corners);
        let w = kernel.width();
        let h = t_stop / n_steps as f64;
        let n_blocks = n_corners.div_ceil(w);
        let stats = BlockOut::new();
        let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");

        if parallel {
            let out_ptr = SendPtr(out.as_mut_ptr());
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let this = self;
            let scales_ref = scales;
            let probes_ref = probe_unknowns;
            let stats_ref = &stats;
            let corners_ref = corners;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let mut scale_lanes = [CornerScale::default(); 8];
                for lane in 0..w {
                    scale_lanes[lane] = match scales_ref {
                        Some(list) => list[(case0 + lane).min(n_corners - 1)],
                        None => CornerScale::default(),
                    };
                }
                let params = &corners_ref[case0 * this.n_params..(case0 + real) * this.n_params];
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.offset(case0 * n_probes * stride),
                        real * n_probes * stride,
                    )
                };
                if let Err(error) = this.run_fixed_block(
                    kernel,
                    w,
                    params,
                    real,
                    &scale_lanes,
                    case0,
                    ic,
                    h,
                    n_steps,
                    probes_ref,
                    out_slice,
                    stats_ref,
                ) {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
        } else {
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let mut scale_lanes = [CornerScale::default(); 8];
                for lane in 0..w {
                    scale_lanes[lane] = match scales {
                        Some(list) => list[(case0 + lane).min(n_corners - 1)],
                        None => CornerScale::default(),
                    };
                }
                let params = &corners[case0 * self.n_params..(case0 + real) * self.n_params];
                let offset = case0 * n_probes * stride;
                self.run_fixed_block(
                    kernel,
                    w,
                    params,
                    real,
                    &scale_lanes,
                    case0,
                    ic,
                    h,
                    n_steps,
                    probe_unknowns,
                    &mut out[offset..offset + real * n_probes * stride],
                    &stats,
                )?;
            }
        }

        let converged = stats.converged.load(Ordering::Relaxed);
        let failed = stats.failed.load(Ordering::Relaxed);
        let total = stats.total_iters.load(Ordering::Relaxed);
        let denom = (n_corners * n_steps).max(1) as f64;
        Ok(TransientBatchResult {
            corners: n_corners,
            steps: n_steps,
            blocks: n_blocks,
            converged,
            failed,
            fallback_steps: stats.fallback_steps.load(Ordering::Relaxed),
            nan_count: stats.nan_count.load(Ordering::Relaxed),
            total_newton_iters: total,
            avg_newton_iters: total as f64 / denom,
            max_residual: f64::from_bits(stats.max_residual_bits.load(Ordering::Relaxed)),
        })
    }

    /// Allocating fixed-step batch solve returning the full waveform buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step(
        &self,
        corners: &[f64],
        n_corners: usize,
        scales: Option<&[CornerScale]>,
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        mode: SimdMode,
    ) -> Result<(Vec<f64>, TransientBatchResult), CircuitError> {
        let mut out = vec![0.0f64; n_corners * probe_unknowns.len() * (n_steps + 1)];
        let stats = self.solve_fixed_step_into(
            corners,
            n_corners,
            scales,
            t_stop,
            n_steps,
            probe_unknowns,
            &mut out,
            mode,
        )?;
        Ok((out, stats))
    }

    /// Single-corner fixed-step solve starting from an explicit state vector `ic_vec`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_fixed_step_explicit(
        &self,
        params: &[f64],
        ic_vec: &[f64],
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
    ) -> Result<(Vec<f64>, TransientBatchResult), CircuitError> {
        if params.len() < self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.n_params,
                params.len()
            )));
        }
        if ic_vec.len() != self.n {
            return Err(CircuitError::Shape(format!(
                "explicit IC needs {} values, got {}",
                self.n,
                ic_vec.len()
            )));
        }
        if !(t_stop.is_finite() && t_stop > 0.0) || n_steps == 0 {
            return Err(CircuitError::Shape(
                "transient stop time and step count must be positive".into(),
            ));
        }
        let stride = n_steps + 1;
        let mut out = vec![0.0f64; probe_unknowns.len() * stride];
        let stats = BlockOut::new();
        let scales = [CornerScale::default(); 8];
        self.run_fixed_block(
            RealKernel::Scalar,
            1,
            &params[..self.n_params],
            1,
            &scales,
            0,
            FixedIc::ExplicitCommon(ic_vec),
            t_stop / n_steps as f64,
            n_steps,
            probe_unknowns,
            &mut out,
            &stats,
        )?;
        let converged = stats.converged.load(Ordering::Relaxed);
        let failed = stats.failed.load(Ordering::Relaxed);
        let total = stats.total_iters.load(Ordering::Relaxed);
        Ok((
            out,
            TransientBatchResult {
                corners: 1,
                steps: n_steps,
                blocks: 1,
                converged,
                failed,
                fallback_steps: stats.fallback_steps.load(Ordering::Relaxed),
                nan_count: stats.nan_count.load(Ordering::Relaxed),
                total_newton_iters: total,
                avg_newton_iters: total as f64 / n_steps.max(1) as f64,
                max_residual: f64::from_bits(stats.max_residual_bits.load(Ordering::Relaxed)),
            },
        ))
    }

    /// Exact discrete-adjoint VJP for a fixed-step transient batch.
    ///
    /// `d_loss_d_probes` and `out_probes` use the same layout as
    /// [`Self::solve_fixed_step_into`]: `[corner][probe][step]` with
    /// `step = 0 ..= n_steps`. `out_param_grads` is `[corner][param]`.
    ///
    /// Performs no heap allocation after the thread-local trajectory/scratch
    /// buffers have been warmed up.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn solve_fixed_step_vjp_impl(
        &self,
        corners: &[f64],
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        d_loss_d_probes: &[f64],
        mse_target: Option<&[f64]>,
        out_loss: Option<&mut [f64]>,
        out_probes: &mut [f64],
        out_param_grads: &mut [f64],
        config: &TransientConfig,
        mode: SimdMode,
    ) -> Result<TransientBatchResult, CircuitError> {
        if !(t_stop.is_finite() && t_stop > 0.0) || n_steps == 0 {
            return Err(CircuitError::Shape(
                "transient stop time and step count must be positive".into(),
            ));
        }
        for &probe in probe_unknowns {
            if probe >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe unknown {probe} out of range ({} unknowns)",
                    self.n
                )));
            }
        }
        let n_probes = probe_unknowns.len();
        let stride = n_steps + 1;
        let n_corners = if self.n_params > 0 {
            if corners.len() % self.n_params != 0 {
                return Err(CircuitError::Shape(format!(
                    "corner buffer length {} is not a multiple of {} parameters",
                    corners.len(),
                    self.n_params
                )));
            }
            corners.len() / self.n_params
        } else if n_probes > 0 {
            let per_corner = n_probes * stride;
            if per_corner == 0 || out_probes.len() % per_corner != 0 {
                return Err(CircuitError::Shape(
                    "cannot infer the corner count for a parameter-free VJP".into(),
                ));
            }
            out_probes.len() / per_corner
        } else {
            0
        };
        let needed = n_corners * n_probes * stride;
        if let Some(target) = mse_target {
            if target.len() < needed {
                return Err(CircuitError::Shape(format!(
                    "transient MSE target buffer needs {needed} values, got {}",
                    target.len()
                )));
            }
            if let Some(loss) = out_loss.as_ref() {
                if loss.len() < n_corners {
                    return Err(CircuitError::Shape(
                        "transient MSE loss buffer is too short".into(),
                    ));
                }
            }
        } else if d_loss_d_probes.len() < needed {
            return Err(CircuitError::Shape(format!(
                "transient VJP cotangent buffer needs {needed} values, got {}",
                d_loss_d_probes.len()
            )));
        }
        if out_probes.len() < needed {
            return Err(CircuitError::Shape(format!(
                "transient VJP probe buffer needs {needed} values, got {}",
                out_probes.len()
            )));
        }
        if out_param_grads.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape(
                "transient VJP gradient buffer is too short".into(),
            ));
        }
        let ic = match &config.ic {
            InitialCondition::Zero => FixedIc::Zero,
            InitialCondition::DcOp => FixedIc::DcOp,
            InitialCondition::Explicit(values) => {
                if values.len() == self.n {
                    FixedIc::ExplicitCommon(values)
                } else if values.len() == n_corners * self.n {
                    FixedIc::ExplicitCorners(values)
                } else {
                    return Err(CircuitError::Shape(format!(
                        "explicit initial condition needs {} or {} values, got {}",
                        self.n,
                        n_corners * self.n,
                        values.len()
                    )));
                }
            }
        };
        let mode = transient_mode(mode);
        let kernel = dc_adaptive_kernel(mode, n_corners);
        let w = kernel.width();
        let h = t_stop / n_steps as f64;
        let n_blocks = n_corners.div_ceil(w);
        let stats = BlockOut::new();
        let loss_ptr = out_loss.as_deref().map(|s| SendPtr(s.as_ptr() as *mut f64));
        let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");

        if parallel {
            let out_ptr = SendPtr(out_probes.as_mut_ptr());
            let grads_ptr = SendPtr(out_param_grads.as_mut_ptr());
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let this = self;
            let probes_ref = probe_unknowns;
            let stats_ref = &stats;
            let corners_ref = corners;
            let loss_ref = d_loss_d_probes;
            let cfg_ref = config;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let scale_lanes = [CornerScale::default(); 8];
                let params = &corners_ref[case0 * this.n_params..(case0 + real) * this.n_params];
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.offset(case0 * n_probes * stride),
                        real * n_probes * stride,
                    )
                };
                let grads_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        grads_ptr.offset(case0 * this.n_params),
                        real * this.n_params,
                    )
                };
                let dl = if mse_target.is_some() {
                    loss_ref
                } else {
                    &loss_ref[case0 * n_probes * stride..(case0 + real) * n_probes * stride]
                };
                if let Err(error) = this.run_fixed_block_vjp(
                    kernel,
                    w,
                    params,
                    real,
                    &scale_lanes,
                    case0,
                    ic,
                    h,
                    n_steps,
                    probes_ref,
                    out_slice,
                    dl,
                    mse_target
                        .map(|t| &t[case0 * n_probes * stride..(case0 + real) * n_probes * stride]),
                    loss_ptr.as_ref().map(|ptr| unsafe {
                        std::slice::from_raw_parts_mut(ptr.offset(case0), real)
                    }),
                    grads_slice,
                    cfg_ref,
                    stats_ref,
                ) {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
        } else {
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let scale_lanes = [CornerScale::default(); 8];
                let params = &corners[case0 * self.n_params..(case0 + real) * self.n_params];
                let offset = case0 * n_probes * stride;
                let gbase = case0 * self.n_params;
                self.run_fixed_block_vjp(
                    kernel,
                    w,
                    params,
                    real,
                    &scale_lanes,
                    case0,
                    ic,
                    h,
                    n_steps,
                    probe_unknowns,
                    &mut out_probes[offset..offset + real * n_probes * stride],
                    if mse_target.is_some() {
                        d_loss_d_probes
                    } else {
                        &d_loss_d_probes[offset..offset + real * n_probes * stride]
                    },
                    mse_target.map(|t| &t[offset..offset + real * n_probes * stride]),
                    loss_ptr.as_ref().map(|ptr| unsafe {
                        std::slice::from_raw_parts_mut(ptr.offset(case0), real)
                    }),
                    &mut out_param_grads[gbase..gbase + real * self.n_params],
                    config,
                    &stats,
                )?;
            }
        }

        let converged = stats.converged.load(Ordering::Relaxed);
        let failed = stats.failed.load(Ordering::Relaxed);
        let total = stats.total_iters.load(Ordering::Relaxed);
        let denom = (n_corners * n_steps).max(1) as f64;
        Ok(TransientBatchResult {
            corners: n_corners,
            steps: n_steps,
            blocks: n_blocks,
            converged,
            failed,
            fallback_steps: stats.fallback_steps.load(Ordering::Relaxed),
            nan_count: stats.nan_count.load(Ordering::Relaxed),
            total_newton_iters: total,
            avg_newton_iters: total as f64 / denom,
            max_residual: f64::from_bits(stats.max_residual_bits.load(Ordering::Relaxed)),
        })
    }

    /// Exact discrete-adjoint VJP for a fixed-step transient batch.
    ///
    /// `d_loss_d_probes` and `out_probes` use the same layout as
    /// [`Self::solve_fixed_step_into`]: `[corner][probe][step]` with
    /// `step = 0 ..= n_steps`. `out_param_grads` is `[corner][param]`.
    ///
    /// Performs no heap allocation after the thread-local trajectory/scratch
    /// buffers have been warmed up.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step_vjp_into(
        &self,
        corners: &[f64],
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        d_loss_d_probes: &[f64],
        out_probes: &mut [f64],
        out_param_grads: &mut [f64],
        config: &TransientConfig,
        mode: SimdMode,
    ) -> Result<TransientBatchResult, CircuitError> {
        self.solve_fixed_step_vjp_impl(
            corners,
            t_stop,
            n_steps,
            probe_unknowns,
            d_loss_d_probes,
            None,
            None,
            out_probes,
            out_param_grads,
            config,
            mode,
        )
    }

    /// Exact mean-squared-error transient VJP.
    ///
    /// One forward pass computes `loss[c] = mean((probe - target)^2)` over
    /// `n_probes * (n_steps + 1)` samples per corner and immediately feeds the
    /// exact cotangent into the discrete adjoint, so a differentiable sizing
    /// loop pays for one forward and one backward pass per iteration.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step_mse_vjp_into(
        &self,
        corners: &[f64],
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        target: &[f64],
        out_loss: &mut [f64],
        out_probes: &mut [f64],
        out_param_grads: &mut [f64],
        config: &TransientConfig,
        mode: SimdMode,
    ) -> Result<TransientBatchResult, CircuitError> {
        self.solve_fixed_step_vjp_impl(
            corners,
            t_stop,
            n_steps,
            probe_unknowns,
            &[],
            Some(target),
            Some(out_loss),
            out_probes,
            out_param_grads,
            config,
            mode,
        )
    }

    /// Allocating [`Self::solve_fixed_step_vjp_into`] wrapper. Returns
    /// `(probes, param_grads, stats)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step_vjp(
        &self,
        corners: &[f64],
        t_stop: f64,
        n_steps: usize,
        probe_unknowns: &[usize],
        d_loss_d_probes: &[f64],
        config: &TransientConfig,
        mode: SimdMode,
    ) -> Result<(Vec<f64>, Vec<f64>, TransientBatchResult), CircuitError> {
        let n_probes = probe_unknowns.len();
        let stride = n_steps + 1;
        let n_corners = if self.n_params > 0 {
            corners.len() / self.n_params
        } else if n_probes > 0 {
            d_loss_d_probes.len() / (n_probes * stride)
        } else {
            0
        };
        let mut out_probes = vec![0.0; n_corners * n_probes * stride];
        let mut grads = vec![0.0; n_corners * self.n_params];
        let stats = self.solve_fixed_step_vjp_into(
            corners,
            t_stop,
            n_steps,
            probe_unknowns,
            d_loss_d_probes,
            &mut out_probes,
            &mut grads,
            config,
            mode,
        )?;
        Ok((out_probes, grads, stats))
    }
    // ------------------------------------------------------------------
    // Charge-adjoint helpers
    // ------------------------------------------------------------------
    //
    // Kept out of line so the charge-free reverse pass keeps its original
    // register allocation and instruction schedule (the `is_empty()` guard is
    // the only cost a non-charge circuit pays).

    #[inline(never)]
    fn charge_rev_jac(
        &self,
        kernel: RealKernel,
        w: usize,
        a0: f64,
        adj_outs: &mut [f64],
        vals: &mut [f64],
    ) {
        crate::charge_kernels::stamp_qx(kernel, w, &self.rev_charge_jac, a0, adj_outs, vals);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn charge_rev_rhs(
        &self,
        kernel: RealKernel,
        w: usize,
        h: f64,
        step: usize,
        config: &TransientConfig,
        a: Coeffs,
        q: &mut ChargeState,
        adj_outs: &mut [f64],
        rhs: &mut [f64],
    ) {
        let len = self.charge_outs.len() * w;
        let coef = q.coef.as_mut_slice();
        if config.method == TransientMethod::Trapezoidal {
            let mu_next = q.mu_next.as_mut_slice();
            let c = if step == 1 { 3.0 / h } else { 4.0 / h };
            for k in 0..len {
                coef[k] = -c * mu_next[k];
            }
        } else {
            let s_next = q.s_next.as_mut_slice();
            let s_next2 = q.s_next2.as_mut_slice();
            let mut coupling = a;
            if self.config.method == TransientMethod::Bdf2 && step == 1 {
                coupling = Coeffs::bdf2(h, h);
            }
            for k in 0..len {
                coef[k] = -(coupling.a1 * s_next[k] + coupling.a2 * s_next2[k]);
            }
        }
        crate::charge_kernels::accum_qx(kernel, w, &self.rev_qx_rhs, coef, adj_outs, rhs);
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn charge_rev_eta(
        &self,
        kernel: RealKernel,
        w: usize,
        h: f64,
        step: usize,
        config: &TransientConfig,
        a: Coeffs,
        lam: &mut [f64],
        adj_outs: &mut [f64],
        q: &mut ChargeState,
        grad: &mut [f64],
    ) {
        let len = self.charge_outs.len() * w;
        crate::charge_kernels::charge_bias(
            kernel,
            w,
            &self.charge_biases,
            lam,
            q.s_cur.as_mut_slice(),
        );
        {
            let s_cur = q.s_cur.as_mut_slice();
            let s_next = q.s_next.as_mut_slice();
            let s_next2 = q.s_next2.as_mut_slice();
            let eta = q.eta.as_mut_slice();
            if config.method == TransientMethod::Trapezoidal {
                let mu_cur = q.mu_cur.as_mut_slice();
                let mu_next = q.mu_next.as_mut_slice();
                for k in 0..len {
                    mu_cur[k] = -s_cur[k] - mu_next[k];
                }
                if step == 1 {
                    let c0 = 1.0 / h;
                    let c1 = 2.0 / h;
                    for k in 0..len {
                        eta[k] = -c0 * mu_cur[k] + c1 * mu_next[k];
                    }
                } else {
                    let c = 2.0 / h;
                    for k in 0..len {
                        eta[k] = -c * (mu_cur[k] - mu_next[k]);
                    }
                }
            } else {
                let mut coupling = a;
                if self.config.method == TransientMethod::Bdf2 && step == 1 {
                    coupling = Coeffs::bdf2(h, h);
                }
                let c = if step >= 2 { a.a0 } else { 1.0 / h };
                for k in 0..len {
                    eta[k] = c * s_cur[k] + coupling.a1 * s_next[k] + coupling.a2 * s_next2[k];
                }
            }
        }
        crate::charge_kernels::accum_qp(
            kernel,
            w,
            &self.rev_qp,
            q.eta.as_mut_slice(),
            adj_outs,
            grad,
        );
        if config.method == TransientMethod::Trapezoidal {
            q.mu_next.as_mut_slice()[..len].copy_from_slice(&q.mu_cur.as_mut_slice()[..len]);
        } else {
            q.s_next2.as_mut_slice()[..len].copy_from_slice(&q.s_next.as_mut_slice()[..len]);
            q.s_next.as_mut_slice()[..len].copy_from_slice(&q.s_cur.as_mut_slice()[..len]);
        }
    }

    #[inline(never)]
    fn charge_eta0(&self, w: usize, h: f64, config: &TransientConfig, q: &mut ChargeState) {
        let len = self.charge_outs.len() * w;
        let eta0 = q.eta0.as_mut_slice();
        if config.method == TransientMethod::Trapezoidal {
            let mu_next = q.mu_next.as_mut_slice();
            for k in 0..len {
                eta0[k] = mu_next[k] / h;
            }
        } else {
            let s_next = q.s_next.as_mut_slice();
            let s_next2 = q.s_next2.as_mut_slice();
            let alpha2 = if self.config.method == TransientMethod::Bdf2 {
                Coeffs::bdf2(h, h).a2
            } else {
                0.0
            };
            for k in 0..len {
                eta0[k] = -s_next[k] / h + alpha2 * s_next2[k];
            }
        }
    }

    #[inline(never)]
    fn charge_eta0_rhs(
        &self,
        kernel: RealKernel,
        w: usize,
        q: &mut ChargeState,
        adj_outs: &[f64],
        rhs: &mut [f64],
    ) {
        let len = self.charge_outs.len() * w;
        let eta0 = q.eta0.as_mut_slice();
        let coef = q.coef.as_mut_slice();
        for k in 0..len {
            coef[k] = -eta0[k];
        }
        crate::charge_kernels::accum_qx(kernel, w, &self.rev_qx_rhs, coef, adj_outs, rhs);
    }

    #[inline(never)]
    fn charge_eta0_qp(
        &self,
        kernel: RealKernel,
        w: usize,
        adj_outs: &mut [f64],
        q: &ChargeState,
        grad: &mut [f64],
    ) {
        crate::charge_kernels::accum_qp(kernel, w, &self.rev_qp, q.eta0.as_slice(), adj_outs, grad);
    }

    #[inline(never)]
    fn charge_x0_qp(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        block: &mut StepBufs,
        hist: &mut [f64],
        q: &ChargeState,
        grad: &mut [f64],
    ) -> Result<(), CircuitError> {
        let n = self.n;
        {
            let x = block.x.as_mut_slice();
            let x_prev = block.x_prev.as_mut_slice();
            let x_prev2 = block.x_prev2.as_mut_slice();
            for lane in 0..w {
                let source = lane.min(real - 1);
                for i in 0..n {
                    let value = hist[i * w + source];
                    x[i * w + lane] = value;
                    x_prev[i * w + lane] = value;
                    x_prev2[i * w + lane] = value;
                }
            }
        }
        block.t = [0.0; 8];
        self.eval_adjoint_x(kernel, w, block)?;
        let adj_outs = block.adj_outs.as_mut_slice();
        crate::charge_kernels::accum_qp(kernel, w, &self.rev_qp, q.eta0.as_slice(), adj_outs, grad);
        Ok(())
    }
}

// ----------------------------------------------------------------------
// Adaptive LTE engine
// ----------------------------------------------------------------------

impl NonlinearTransientPlan {
    #[allow(clippy::too_many_arguments)]
    fn predict(
        &self,
        h: f64,
        t_now: f64,
        t_prev: f64,
        t_prev2: f64,
        accepted: usize,
        b: &mut StepBufs,
    ) {
        let n = self.n;
        let x_prev = b.x_prev.as_mut_slice();
        let x_prev2 = b.x_prev2.as_mut_slice();
        let x_prev3 = b.x_prev3.as_mut_slice();
        b.pred.as_mut_slice()[..n].copy_from_slice(&x_prev[..n]);
        if accepted == 0 {
            b.x.as_mut_slice()[..n].copy_from_slice(&x_prev[..n]);
            return;
        }
        let h1 = (t_now - t_prev).max(1e-300);
        let h2 = if accepted >= 2 {
            (t_prev - t_prev2).max(1e-300)
        } else {
            h1
        };
        let pred = b.pred.as_mut_slice();
        for i in 0..n {
            let f1 = (x_prev[i] - x_prev2[i]) / h1;
            if accepted >= 2 {
                let f2 = (x_prev2[i] - x_prev3[i]) / h2;
                let f12 = (f1 - f2) / (h1 + h2);
                pred[i] = x_prev[i] + h * f1 + h * (h + h1) * f12;
            } else {
                pred[i] = x_prev[i] + h * f1;
            }
        }
        b.x.as_mut_slice()[..n].copy_from_slice(&pred[..n]);
    }

    /// Scale-invariant LTE measure over the *energy-storage* variables only.
    ///
    /// Restricting the check to capacitor voltages and inductor currents is
    /// what SPICE does: node voltages pinned by ideal sources and algebraic
    /// branch currents carry no integration error, and counting them would
    /// reject every step whose source jumps at a discontinuity.
    fn scaled_lte(
        &self,
        method: TransientMethod,
        order: usize,
        h: f64,
        h_prev: f64,
        h_prev2: f64,
        cfg: &TransientConfig,
        b: &mut StepBufs,
    ) -> f64 {
        let x = b.x.as_mut_slice();
        let x_prev = b.x_prev.as_mut_slice();
        let pred = b.pred.as_mut_slice();
        let mut worst = 0.0f64;
        let lte_factor = if order <= 1 {
            0.5
        } else if method == TransientMethod::Trapezoidal {
            1.0 / 12.0
        } else {
            let denom = (h + h_prev) * (h + h_prev + h_prev2);
            if denom > 0.0 {
                h * h / denom
            } else {
                0.5
            }
        };
        let mut consider = |value: f64, previous: f64, predicted: f64| {
            let diff = (value - predicted).abs();
            let scale = cfg.lte_abs_tol + cfg.lte_rel_tol * value.abs().max(previous.abs());
            let error = lte_factor * diff / scale.max(1e-300);
            if error > worst {
                worst = error;
            }
        };
        for cap in &self.caps {
            let value =
                cap.p_unk.map_or(0.0, |u| x[u as usize]) - cap.n_unk.map_or(0.0, |u| x[u as usize]);
            let previous = cap.p_unk.map_or(0.0, |u| x_prev[u as usize])
                - cap.n_unk.map_or(0.0, |u| x_prev[u as usize]);
            let predicted = cap.p_unk.map_or(0.0, |u| pred[u as usize])
                - cap.n_unk.map_or(0.0, |u| pred[u as usize]);
            consider(value, previous, predicted);
        }
        for ind in &self.inductors {
            let branch = ind.branch as usize;
            consider(x[branch], x_prev[branch], pred[branch]);
        }
        drop(consider);
        worst
    }

    /// Runs one scalar variable-step integration and returns the accepted
    /// trajectory.
    fn integrate_adaptive(
        &self,
        params: &[f64],
        scale: CornerScale,
        t_stop: f64,
        probes: &[usize],
    ) -> Result<AdaptiveTransientResult, CircuitError> {
        let cfg = self.config.clone();
        let n = self.n;
        let bp = self.breakpoints(0.0, t_stop);
        let mut h_max = if cfg.h_max > 0.0 {
            cfg.h_max
        } else {
            t_stop / 50.0
        };
        // Resolve the fastest excitation with at least 20 steps per period so
        // the LTE controller cannot alias a smooth state over a fast forcing.
        for wave in &self.waveform_snapshot {
            if let Waveform::Sine { freq_hz, .. } = wave {
                if *freq_hz > 0.0 {
                    h_max = h_max.min(0.05 / *freq_hz);
                }
            }
        }
        let h_max = h_max.max(cfg.h_min.max(f64::MIN_POSITIVE));
        let h_min = cfg.h_min.max(f64::MIN_POSITIVE);

        let (times, probe_values, accepted, rejected, total_iters) = with_worker(|tw| {
            let b = &mut tw.scalar;
            self.ensure_bufs(1, b);
            let scales = [scale; 8];
            self.fill_static(params, 1, 1, &scales, cfg.gmin, b);

            match &cfg.ic {
                InitialCondition::Zero => {
                    b.x.as_mut_slice()[..n].fill(0.0);
                    self.zero_state(1, b);
                }
                InitialCondition::Explicit(values) => {
                    if values.len() < n {
                        return Err(CircuitError::Shape(format!(
                            "explicit initial condition needs {n} values, got {}",
                            values.len()
                        )));
                    }
                    self.zero_state(1, b);
                    b.x.as_mut_slice()[..n].copy_from_slice(&values[..n]);
                    b.x_prev.as_mut_slice()[..n].copy_from_slice(&values[..n]);
                    b.x_prev2.as_mut_slice()[..n].copy_from_slice(&values[..n]);
                    b.x_prev3.as_mut_slice()[..n].copy_from_slice(&values[..n]);
                }
                InitialCondition::DcOp => {
                    let init =
                        self.dc_initial(RealKernel::Scalar, 1, 1, params, &scales, &cfg, b)?;
                    if init.converged & 1 == 0 {
                        let (ok, _, _) = self.dc_init_lane(params, scale, &cfg, b)?;
                        if !ok {
                            return Err(CircuitError::Unsupported(
                                "transient DC operating point did not converge".into(),
                            ));
                        }
                    }
                    let x = b.x.as_mut_slice();
                    let x_prev = b.x_prev.as_mut_slice();
                    let x_prev2 = b.x_prev2.as_mut_slice();
                    let x_prev3 = b.x_prev3.as_mut_slice();
                    x_prev[..n].copy_from_slice(&x[..n]);
                    x_prev2[..n].copy_from_slice(&x[..n]);
                    x_prev3[..n].copy_from_slice(&x[..n]);
                }
            }
            self.init_charge_state(RealKernel::Scalar, 1, b)?;

            let mut times: Vec<f64> = Vec::new();
            let mut probe_values: Vec<Vec<f64>> = vec![Vec::new(); probes.len()];
            times.push(0.0);
            for (pi, &probe) in probes.iter().enumerate() {
                probe_values[pi].push(b.x_prev.as_mut_slice()[probe]);
            }

            let mut t = 0.0f64;
            let mut t_prev = 0.0f64;
            let mut t_prev2 = 0.0f64;
            let mut h = if cfg.h_init > 0.0 {
                cfg.h_init
            } else {
                t_stop / 1000.0
            };
            let mut h_prev = h;
            let mut h_prev2 = h;
            let mut accepted = 0usize;
            let mut rejected = 0usize;
            let mut total_iters = 0u64;
            let mut bp_idx = 0usize;
            let target = cfg.method.target_order();

            let max_attempts = cfg.max_steps.saturating_mul(4).saturating_add(10_000);
            let mut attempts = 0usize;
            while t < t_stop {
                attempts += 1;
                if attempts > max_attempts {
                    return Err(CircuitError::CapacityExceeded);
                }
                while bp_idx < bp.len() && bp[bp_idx] <= t + h_min {
                    bp_idx += 1;
                }
                let mut h_try = h.min(h_max).min(t_stop - t);
                if bp_idx < bp.len() {
                    let gap = bp[bp_idx] - t;
                    // Snapping to a corner closer than `h_min` is equivalent
                    // to skipping it; never hand the stepper a sub-h_min step.
                    if gap >= h_min && gap < h_try {
                        h_try = gap;
                    }
                }
                if h_try <= 0.0 {
                    break;
                }
                if h_try < h_min && t_stop - t > h_min {
                    return Err(CircuitError::Unsupported(format!(
                        "transient step size {h_try:e} fell below h_min {h_min:e}"
                    )));
                }
                let order = if accepted == 0 { 1 } else { target };
                let a = Coeffs::for_step(cfg.method, order, h_try, h_prev);
                self.predict(h_try, t, t_prev, t_prev2, accepted, b);
                b.t = [t + h_try; 8];
                self.fill_reactive(&a, RealKernel::Scalar, 1, &scales, b);
                self.eval_program_x(RealKernel::Scalar, 1, b)?;
                self.fill_src(t + h_try, 1, b);
                let stats =
                    self.newton(RealKernel::Scalar, 1, 1, &cfg, cfg.gmin, true, false, b)?;
                total_iters += stats.iters[0] as u64;
                if stats.converged & 1 == 0 {
                    rejected += 1;
                    h = h_try * 0.5;
                    if h < h_min && t_stop - t > h_min {
                        return Err(CircuitError::Unsupported(
                            "adaptive transient Newton failed at h_min".into(),
                        ));
                    }
                    continue;
                }
                let h_prev2_eff = if accepted >= 2 { h_prev2 } else { h_prev };
                let error = self.scaled_lte(cfg.method, order, h_try, h_prev, h_prev2_eff, &cfg, b);
                // A step that has already reached `h_min` cannot be shrunk
                // further; accept it even if the estimate is above tolerance
                // (standard forced-accept behaviour) so a steep initial edge
                // can never deadlock the integrator.
                let at_min = h_try <= h_min * (1.0 + 1e-9);
                if error > 1.0 && !at_min {
                    rejected += 1;
                    let factor = (0.85 * error.powf(-1.0 / 3.0)).max(0.25);
                    h = (h_try * factor).max(h_min);
                    continue;
                }
                // Accept.
                self.update_aux(&a, RealKernel::Scalar, 1, 1, b);
                {
                    let x = b.x.as_mut_slice();
                    let x_prev = b.x_prev.as_mut_slice();
                    let x_prev2 = b.x_prev2.as_mut_slice();
                    let x_prev3 = b.x_prev3.as_mut_slice();
                    for i in 0..n {
                        x_prev3[i] = x_prev2[i];
                        x_prev2[i] = x_prev[i];
                        x_prev[i] = x[i];
                    }
                }
                t_prev2 = t_prev;
                t_prev = t;
                t += h_try;
                h_prev2 = h_prev;
                h_prev = h_try;
                accepted += 1;
                times.push(t);
                let x = b.x.as_mut_slice();
                for (pi, &probe) in probes.iter().enumerate() {
                    probe_values[pi].push(x[probe]);
                }
                if accepted > cfg.max_steps {
                    return Err(CircuitError::CapacityExceeded);
                }
                let factor = (0.9 * error.powf(-1.0 / 3.0)).clamp(0.5, 2.0);
                h = (h_try * factor).min(h_max).max(h_min);
            }
            Ok((times, probe_values, accepted, rejected, total_iters))
        })?;

        Ok(AdaptiveTransientResult {
            times,
            probes: probe_values,
            accepted_steps: accepted,
            rejected_steps: rejected,
            total_newton_iters: total_iters,
        })
    }

    /// Variable-step adaptive integration of one corner.
    pub fn solve_adaptive(
        &self,
        params: &[f64],
        t_stop: f64,
        probe_unknowns: &[usize],
    ) -> Result<AdaptiveTransientResult, CircuitError> {
        self.solve_adaptive_scaled(params, CornerScale::default(), t_stop, probe_unknowns)
    }

    /// Variable-step adaptive integration of one corner with numeric scaling.
    pub fn solve_adaptive_scaled(
        &self,
        params: &[f64],
        scale: CornerScale,
        t_stop: f64,
        probe_unknowns: &[usize],
    ) -> Result<AdaptiveTransientResult, CircuitError> {
        if params.len() < self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameters, got {}",
                self.n_params,
                params.len()
            )));
        }
        if !(t_stop.is_finite() && t_stop > 0.0) {
            return Err(CircuitError::Shape(
                "transient stop time must be positive".into(),
            ));
        }
        for &probe in probe_unknowns {
            if probe >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe unknown {probe} out of range ({} unknowns)",
                    self.n
                )));
            }
        }
        self.integrate_adaptive(params, scale, t_stop, probe_unknowns)
    }

    /// Runs the adaptive integrator for every corner in parallel and linearly
    /// interpolates each accepted trajectory onto `out_times`.
    ///
    /// The output layout is
    /// `out[corner * n_probes * out_times.len() + probe * out_times.len() + k]`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_adaptive_corners_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        scales: Option<&[CornerScale]>,
        out_times: &[f64],
        probe_unknowns: &[usize],
        out: &mut [f64],
        mode: SimdMode,
    ) -> Result<AdaptiveBatchResult, CircuitError> {
        let _ = mode;
        if corners.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} corner parameter values, got {}",
                n_corners * self.n_params,
                corners.len()
            )));
        }
        if let Some(scales) = scales {
            if scales.len() < n_corners {
                return Err(CircuitError::Shape("corner scale list is too short".into()));
            }
        }
        let n_probes = probe_unknowns.len();
        let n_out = out_times.len();
        if out.len() < n_corners * n_probes * n_out {
            return Err(CircuitError::Shape(format!(
                "adaptive transient output buffer needs {} values, got {}",
                n_corners * n_probes * n_out,
                out.len()
            )));
        }
        if n_corners == 0 || n_out == 0 {
            return Ok(AdaptiveBatchResult::default());
        }
        let t_stop = *out_times.last().unwrap_or(&0.0);
        if !(t_stop.is_finite() && t_stop > 0.0) {
            return Err(CircuitError::Shape(
                "adaptive output grid must end at a positive time".into(),
            ));
        }

        let accepted = AtomicUsize::new(0);
        let rejected = AtomicUsize::new(0);
        let iters = AtomicU64::new(0);
        let min_steps = AtomicUsize::new(usize::MAX);
        let max_steps = AtomicUsize::new(0);
        let out_ptr = SendPtr(out.as_mut_ptr());
        let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
        let this = self;
        let parallel = n_corners > 1 && !cfg!(target_arch = "wasm32");
        let run_corner = |corner: usize| -> Result<(), CircuitError> {
            let params = &corners[corner * this.n_params..(corner + 1) * this.n_params];
            let scale = scales.map(|s| s[corner]).unwrap_or_default();
            let trajectory = this.integrate_adaptive(params, scale, t_stop, probe_unknowns)?;
            accepted.fetch_add(trajectory.accepted_steps, Ordering::Relaxed);
            rejected.fetch_add(trajectory.rejected_steps, Ordering::Relaxed);
            iters.fetch_add(trajectory.total_newton_iters, Ordering::Relaxed);
            min_steps.fetch_min(trajectory.accepted_steps, Ordering::Relaxed);
            max_steps.fetch_max(trajectory.accepted_steps, Ordering::Relaxed);
            let base = corner * n_probes * n_out;
            for (pi, values) in trajectory.probes.iter().enumerate() {
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(out_ptr.offset(base + pi * n_out), n_out)
                };
                interpolate_onto(&trajectory.times, values, out_times, dst);
            }
            Ok(())
        };
        if parallel {
            zym_core::for_each(n_corners, |corner| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                if let Err(error) = run_corner(corner) {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
        } else {
            for corner in 0..n_corners {
                run_corner(corner)?;
            }
        }
        Ok(AdaptiveBatchResult {
            corners: n_corners,
            out_times: n_out,
            accepted_steps: accepted.load(Ordering::Relaxed),
            rejected_steps: rejected.load(Ordering::Relaxed),
            total_newton_iters: iters.load(Ordering::Relaxed),
            min_steps: if min_steps.load(Ordering::Relaxed) == usize::MAX {
                0
            } else {
                min_steps.load(Ordering::Relaxed)
            },
            max_steps: max_steps.load(Ordering::Relaxed),
        })
    }
}

// ----------------------------------------------------------------------
// Shared helpers
// ----------------------------------------------------------------------

#[derive(Clone, Copy)]
enum FixedIc<'a> {
    Zero,
    DcOp,
    ExplicitCommon(&'a [f64]),
    ExplicitCorners(&'a [f64]),
}

#[allow(clippy::too_many_arguments)]
fn record_probes(
    out: &mut [f64],
    corner_base: usize,
    probes: &[usize],
    stride: usize,
    step: usize,
    b: &mut StepBufs,
    w: usize,
    real: usize,
) {
    let x = b.x_prev.as_mut_slice();
    let n_probes = probes.len();
    for lane in 0..real {
        let base = (corner_base + lane) * n_probes * stride;
        for (pi, &probe) in probes.iter().enumerate() {
            out[base + pi * stride + step] = x[probe * w + lane];
        }
    }
}

/// Linearly interpolates `values` (sampled at `times`) onto `out_times`.
fn interpolate_onto(times: &[f64], values: &[f64], out_times: &[f64], dst: &mut [f64]) {
    if times.is_empty() || values.is_empty() {
        dst.fill(0.0);
        return;
    }
    let last = times.len() - 1;
    for (k, &t) in out_times.iter().enumerate() {
        if t <= times[0] {
            dst[k] = values[0];
        } else if t >= times[last] {
            dst[k] = values[last];
        } else {
            // Binary search for the last sample `<= t`.
            let mut lo = 0usize;
            let mut hi = last;
            while hi - lo > 1 {
                let mid = (lo + hi) / 2;
                if times[mid] <= t {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let dt = times[hi] - times[lo];
            dst[k] = if dt > 0.0 {
                values[lo] + (values[hi] - values[lo]) * ((t - times[lo]) / dt)
            } else {
                values[hi]
            };
        }
    }
}

struct BlockOut {
    converged: AtomicUsize,
    failed: AtomicUsize,
    fallback_steps: AtomicUsize,
    nan_count: AtomicUsize,
    total_iters: AtomicU64,
    max_residual_bits: AtomicU64,
}

impl BlockOut {
    fn new() -> Self {
        Self {
            converged: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            fallback_steps: AtomicUsize::new(0),
            nan_count: AtomicUsize::new(0),
            total_iters: AtomicU64::new(0),
            max_residual_bits: AtomicU64::new(0.0f64.to_bits()),
        }
    }
}

struct SendPtr<T>(*mut T);
// SAFETY: every task writes a disjoint corner range.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// # Safety
    /// `offset` must stay inside the allocation and tasks must be disjoint.
    #[inline]
    unsafe fn offset(&self, offset: usize) -> *mut T {
        self.0.add(offset)
    }
}
