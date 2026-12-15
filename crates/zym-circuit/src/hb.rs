//! Compiled Harmonic Balance (HB / periodic steady state) — the RF sibling of
//! the DC ([`crate::dc_nonlinear`]) and transient ([`crate::transient`]) engines.
//!
//! The unknown vector is the real Fourier spectrum of every MNA unknown,
//! `K = 2H + 1` coefficients per unknown packed as `[c_0, c_1, s_1, ..., c_H,
//! s_H]`, in the dense layout `x[(u * K + j) * W + lane]`. With
//! `omega_k = 2 pi k f0` the discrete Harmonic Balance residual is
//!
//! ```text
//! R(X; p) = (Y_lin + Omega M) X + I_nl(X) + Omega Q_nl(X) - b(p) = 0
//! ```
//!
//! where `Omega` differentiates `(c_k, s_k)` into `(omega_k s_k, -omega_k c_k)`
//! (so the phasor `V = c_k - j s_k` satisfies `dV/dt = j omega_k V`, exactly the
//! [`crate::SparseAcPlan`] convention), `I_nl` / `Q_nl` are the DFTs of the
//! nonlinear currents / charges evaluated on `M` uniform time samples, and `b`
//! is the DFT of the periodic sources. Every operator is the *exact* discrete
//! matrix implemented by [`crate::hb_fft`], so the residual, the Jacobian and
//! the adjoint are discrete derivatives of one another to rounding error.
//!
//! The Jacobian is assembled two ways from one compiled symbolic core:
//!
//! * `DirectSparse` — one Markowitz `SparseLuPlan` over the `N * K` spectrum
//!   unknowns. Linear entries stay block-diagonal across harmonics, each
//!   nonlinear port stamps a dense `K x K` **Toeplitz + Hankel** block, and the
//!   ordering eliminates the purely linear nodes first with zero cross-harmonic
//!   fill.
//! * `Gmres` — matrix-free restarted GMRES(30) on the exact Jacobian-vector
//!   product, right-preconditioned by the harmonic-block-diagonal part of the
//!   same matrix (the DC averages of the nonlinear derivatives, no FFTs). The
//!   preconditioner is written in real `(c_k, s_k)` form and replayed on the
//!   C5 lockstep real LU, so one factorisation serves both the forward and the
//!   transpose (adjoint) GMRES.
//!
//! The fused forward programme (`[I_nl, dI_nl/dv, Q_nl, dQ_nl/dv]`), its
//! parameter-partial programme and the symbolic source programme are compiled
//! once with native AVX-512 / AVX2 inline kernels. Newton runs in lockstep over
//! `W` corners; the fused programme is batched over the `M` time samples of one
//! corner per call, so a single corner still fills the vector lanes.
//!
//! The frequency-domain adjoint solves `J(X*)^T lambda = dL/dX` once per
//! cotangent (a transpose solve on the converged factorisation, or transpose
//! GMRES) and contracts `lambda` against the exact parameter partials in the
//! time domain through `D^T`. All hot loops allocate nothing after warm-up.

use std::collections::{BTreeSet, HashMap};

#[cfg(all(
    target_arch = "x86_64",
    any(target_os = "linux", target_os = "macos", target_os = "windows")
))]
use std::sync::Arc;

use zym_core::{ExprId, RegionKind, SimdMode, SymbolId};
use zym_jit::FlatProgram;
use zym_linalg::{compile_with_ordering, markowitz_order, SparseLuPlan};

use crate::ac_simd::AlignedBuf;
use crate::adjoint::ParamDeriv;
use crate::dc_nonlinear::{
    compile_linear_stamps, LinValue, LinearStamp, NonlinearDcPlan, NonlinearNetlist,
    ReactiveStamps, RhsStamp, RhsValue,
};
use crate::dc_simd::{self, RealKernel, RealSched};
use crate::hb_fft::RealFftPlan;
use crate::hb_kernels::{
    hb_axpy_lane, hb_contract_samples, hb_dot_lane, hb_linear_residual, hb_mac_samples,
    hb_rotate_transpose, hb_scale_lane, hb_solve_factored, hb_stamp_conversion, HbLinStamp,
    HbNlBlock, HbNlDeriv,
};
use crate::netlist::Element;
use crate::transient::Waveform;
use crate::{CircuitError, DcSolveConfig, NodeId, GND};

/// GMRES restart length (`GMRES(30)`).
const GMRES_RESTART: usize = 30;
/// RF-drive source-stepping ladder of the cold rescue path.
const RESCUE_STEPS: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 1.0];
/// Bisection refinements a cold rescue may insert into the drive ladder.
const RESCUE_REFINEMENTS: usize = 16;
/// `Auto` keeps the direct solver while the nonlinear spectrum unknowns fit
/// one small block system.
const AUTO_DIRECT_LIMIT: usize = 320;

const NODE_SYM_PREFIX: &str = "__zym_dc_v";

// ----------------------------------------------------------------------
// Optional stage / convergence trace (`ZYM_HB_TRACE=1`)
// ----------------------------------------------------------------------
//
// Off by default: every hook reads one `OnceLock<bool>` and returns without
// touching a clock when the variable is unset. The counters are plain relaxed
// atomics so the parallel block dispatch can add to them without a lock and
// without allocating, which keeps `hb_zero_alloc.rs` valid whether or not the
// trace is armed.

thread_local! {
    /// Scratch for the §1.5 shape-body evaluation in the HB residual loop,
    /// reused across steps so the hot path stays allocation-free.
    pub(crate) static HB_TPL_FWD: std::cell::RefCell<crate::device_template::ForwardEvalScratch> =
        std::cell::RefCell::new(crate::device_template::ForwardEvalScratch::new());
}

/// Declares one relaxed `AtomicU64` counter per trace field.
macro_rules! hb_trace_counters {
    ($($counter:ident => $field:ident),* $(,)?) => {
        $(
            static $counter: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0);
        )*

        /// One snapshot of the trace counters.
        #[derive(Clone, Copy, Default)]
        struct HbTrace {
            $($field: u64,)*
        }

        impl HbTrace {
            fn load() -> Self {
                Self {
                    $($field: $counter.load(std::sync::atomic::Ordering::Relaxed),)*
                }
            }

            fn ms(value: u64) -> f64 {
                value as f64 / 1e6
            }
        }
    };
}

hb_trace_counters! {
    TR_DC => dc_ns,
    TR_FFT => fft_ns,
    TR_PROG => prog_ns,
    TR_STAMP => stamp_ns,
    TR_LU => lu_ns,
    TR_LIN => lin_ns,
    TR_RESCUE => rescue_ns,
    TR_BLOCKS => blocks,
    TR_MAXITER => maxiter_blocks,
    TR_LANES => lanes,
    TR_ITERS => iters,
    TR_RESCUED => rescued,
}

impl HbTrace {
    fn delta(self, previous: Self) -> Self {
        Self {
            dc_ns: self.dc_ns.saturating_sub(previous.dc_ns),
            fft_ns: self.fft_ns.saturating_sub(previous.fft_ns),
            prog_ns: self.prog_ns.saturating_sub(previous.prog_ns),
            stamp_ns: self.stamp_ns.saturating_sub(previous.stamp_ns),
            lu_ns: self.lu_ns.saturating_sub(previous.lu_ns),
            lin_ns: self.lin_ns.saturating_sub(previous.lin_ns),
            rescue_ns: self.rescue_ns.saturating_sub(previous.rescue_ns),
            blocks: self.blocks.saturating_sub(previous.blocks),
            maxiter_blocks: self.maxiter_blocks.saturating_sub(previous.maxiter_blocks),
            lanes: self.lanes.saturating_sub(previous.lanes),
            iters: self.iters.saturating_sub(previous.iters),
            rescued: self.rescued.saturating_sub(previous.rescued),
        }
    }

    fn report(&self, tag: &str) {
        let avg_iters = if self.lanes == 0 {
            0.0
        } else {
            self.iters as f64 / self.lanes as f64
        };
        println!(
            "  [hb-trace {tag}] blocks {} (hit max_iters {}) | lanes {} (rescued {}) | \
             avg_fast_iters {avg_iters:.2} | dc {:.3} ms | fast_newton: idft_dft {:.3}, \
             fwd_prog {:.3}, conv_stamp {:.3}, lu_factor_solve {:.3}, lin_res {:.3} | \
             rescue {:.3} ms",
            self.blocks,
            self.maxiter_blocks,
            self.lanes,
            self.rescued,
            Self::ms(self.dc_ns),
            Self::ms(self.fft_ns),
            Self::ms(self.prog_ns),
            Self::ms(self.stamp_ns),
            Self::ms(self.lu_ns),
            Self::ms(self.lin_ns),
            Self::ms(self.rescue_ns),
        );
    }
}

/// `ZYM_HB_TRACE=1` arms the stage / convergence report.
#[inline]
fn hb_trace_on() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("ZYM_HB_TRACE").is_some())
}

#[inline]
fn hb_trace_start() -> Option<std::time::Instant> {
    if hb_trace_on() {
        Some(std::time::Instant::now())
    } else {
        None
    }
}

#[inline]
fn hb_trace_add(counter: &std::sync::atomic::AtomicU64, start: Option<std::time::Instant>) {
    if let Some(start) = start {
        counter.fetch_add(
            start.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

#[inline]
fn hb_trace_bump(counter: &std::sync::atomic::AtomicU64, count: u64) {
    if hb_trace_on() {
        counter.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Arms a per-call trace report on the public entry points.
#[inline]
fn hb_trace_entry() -> Option<HbTrace> {
    if hb_trace_on() {
        Some(HbTrace::load())
    } else {
        None
    }
}

#[inline]
fn hb_trace_exit(tag: &str, entry: Option<HbTrace>) {
    if let Some(entry) = entry {
        HbTrace::load().delta(entry).report(tag);
    }
}

// ----------------------------------------------------------------------
// Configuration and results
// ----------------------------------------------------------------------

/// Linear solver used for the Harmonic Balance Newton steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbLinearSolver {
    /// `DirectSparse` when `n_nl_unknowns * K <= 320`, else `Gmres`.
    Auto,
    /// Exact block-sparse HB `SparseLuPlan` (Markowitz eliminates the purely
    /// linear nodes first, with zero cross-harmonic fill).
    DirectSparse,
    /// Matrix-free restarted GMRES(30) with a harmonic-block-diagonal
    /// preconditioner.
    Gmres,
}

/// Configuration of one [`HarmonicBalancePlan`].
#[derive(Clone, Debug)]
pub struct HbConfig {
    /// Fundamental frequency in Hz (`> 0`).
    pub f0: f64,
    /// Number of retained harmonics `H >= 1` (`K = 2H + 1` real coefficients
    /// per unknown).
    pub harmonics: usize,
    /// `None` -> alias-free `(4 * H + 2).next_power_of_two().max(8)`. An
    /// explicit value must be a power of two of at least
    /// `(2 * H + 2).next_power_of_two().max(8)`.
    pub n_samples: Option<usize>,
    pub linear_solver: HbLinearSolver,
    pub max_iters: usize,
    pub abs_tol_v: f64,
    pub rel_tol_v: f64,
    /// Harmonic KCL residual `||R||_inf` convergence threshold.
    pub abs_tol_i: f64,
    pub max_step_v: f64,
    pub gmin: f64,
    /// Initialize harmonic `k = 0` from the exact DC operating point.
    pub dc_warm_start: bool,
    /// Cold RF-drive source-stepping rescue for corners that fail to converge.
    pub enable_continuation: bool,
    /// Forcing tolerance (relative) of Newton-GMRES.
    pub gmres_tol: f64,
    pub gmres_max_iters: usize,
    pub simd: SimdMode,
}

impl HbConfig {
    /// Builds a configuration for `harmonics` harmonics of `f0`.
    pub fn new(f0: f64, harmonics: usize) -> Self {
        Self {
            f0,
            harmonics,
            ..Self::default()
        }
    }

    /// Overrides the linear solver.
    pub fn with_linear_solver(mut self, solver: HbLinearSolver) -> Self {
        self.linear_solver = solver;
        self
    }

    /// Overrides the SIMD backend.
    pub fn with_simd(mut self, simd: SimdMode) -> Self {
        self.simd = simd;
        self
    }
}

impl Default for HbConfig {
    fn default() -> Self {
        Self {
            f0: 1.0e6,
            harmonics: 7,
            n_samples: None,
            linear_solver: HbLinearSolver::Auto,
            max_iters: 50,
            abs_tol_v: 1e-9,
            rel_tol_v: 1e-6,
            abs_tol_i: 1e-11,
            max_step_v: 2.0,
            gmin: 1e-12,
            dc_warm_start: true,
            enable_continuation: true,
            gmres_tol: 1e-9,
            gmres_max_iters: 120,
            simd: SimdMode::Auto,
        }
    }
}

/// Aggregate and per-corner status of one batch solve.
#[derive(Clone, Debug, Default)]
pub struct HbBatchResult {
    pub cases: usize,
    pub converged: usize,
    pub failed: usize,
    /// Corners that needed the cold RF-drive source-stepping rescue.
    pub fallback_cases: usize,
    /// Lockstep blocks the batch was split into.
    pub blocks: usize,
    /// Newton iterations per corner. Empty on the zero-allocation entry points;
    /// use [`HarmonicBalancePlan::solve_batch_into_with_status`] or
    /// [`HarmonicBalancePlan::solve_batch`] for the per-corner arrays.
    pub iterations: Vec<usize>,
    /// Final `||R||_inf` per corner.
    pub residuals: Vec<f64>,
    pub converged_mask: Vec<bool>,
    pub max_residual: f64,
    pub avg_iterations: f64,
}

impl HbBatchResult {
    /// Whether every corner converged.
    pub fn all_converged(&self) -> bool {
        self.failed == 0
    }

    /// Builds the full status of one batch from per-corner Newton arrays.
    ///
    /// With `with_vectors` the three arrays are copied into
    /// [`HbBatchResult::iterations`], [`HbBatchResult::residuals`] and
    /// [`HbBatchResult::converged_mask`]; otherwise only the aggregate counts
    /// are kept.
    #[allow(clippy::too_many_arguments)]
    pub fn aggregate(
        cases: usize,
        fallback_cases: usize,
        blocks: usize,
        iterations: &[usize],
        residuals: &[f64],
        converged: &[bool],
        with_vectors: bool,
    ) -> Self {
        let mut result = Self {
            cases,
            fallback_cases,
            blocks,
            ..Self::default()
        };
        if with_vectors {
            result.iterations = iterations[..cases].to_vec();
            result.residuals = residuals[..cases].to_vec();
            result.converged_mask = converged[..cases].to_vec();
        }
        let mut total = 0.0f64;
        for &it in &iterations[..cases] {
            total += it as f64;
        }
        for &ok in &converged[..cases] {
            if ok {
                result.converged += 1;
            }
        }
        result.failed = cases - result.converged;
        let mut max_residual = 0.0f64;
        for &res in &residuals[..cases] {
            if res.is_finite() {
                max_residual = max_residual.max(res);
            } else {
                max_residual = f64::INFINITY;
            }
        }
        result.avg_iterations = if cases == 0 {
            0.0
        } else {
            total / cases as f64
        };
        result.max_residual = max_residual;
        result
    }
}

// ----------------------------------------------------------------------
// Compiled-plan building blocks
// ----------------------------------------------------------------------

/// One input of a compiled time-domain programme.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HbInput {
    /// Time-domain voltage row of an MNA unknown (index into `vt`).
    Node(u32),
    Param(u32),
    Time,
}

/// One controlling port of a nonlinear device / charge.
#[derive(Clone, Debug)]
pub(crate) struct NlPort {
    /// Index into `derivs`.
    pub(crate) deriv: u32,
    /// Time-domain voltage row of the positive / negative terminal.
    pub(crate) cp_row: Option<u32>,
    pub(crate) cn_row: Option<u32>,
    /// MNA unknown of the positive / negative terminal.
    pub(crate) cp_unk: Option<u32>,
    pub(crate) cn_unk: Option<u32>,
}

/// One nonlinear current source or charge stamped into the residual.
#[derive(Clone, Debug)]
pub(crate) struct NlSpec {
    /// Fused-programme output of the current / charge value.
    pub(crate) value_out: u32,
    /// `(MNA row, sign)` residual injections.
    pub(crate) rows: Vec<(u32, f64)>,
    pub(crate) ports: Vec<NlPort>,
    /// `true` for a charge: the spectrum is rotated by `Omega`.
    pub(crate) reactive: bool,
}

/// One linear slot of the per-Newton Jacobian template, in spectrum index space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BaseEntry {
    pub(crate) r: usize,
    pub(crate) c: usize,
    pub(crate) coeff_idx: u32,
    /// `1.0` for `Y_lin` entries, `+-omega_k` for the rotated `M` entries.
    pub(crate) factor: f64,
}

/// One linear slot resolved to a compiled LU slot.
#[derive(Clone, Copy, Debug)]
pub(crate) struct BaseSlot {
    pub(crate) slot: u32,
    pub(crate) coeff_idx: u32,
    pub(crate) factor: f64,
}

/// `d(value)/dp` bookkeeping of one parametric linear stamp.
#[derive(Clone, Debug)]
pub(crate) struct ParamLin {
    pub(crate) row: u32,
    pub(crate) col: u32,
    pub(crate) reactive: bool,
    pub(crate) sign: f64,
    pub(crate) derivs: Vec<ParamDeriv>,
}

/// One mutual-inductance pair hoisted out of the HB solve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HbMutual {
    pub(crate) k: LinValue,
    pub(crate) la: LinValue,
    pub(crate) lb: LinValue,
    /// Coefficient indices of `(a,b)` and `(b,a)` in the forward stamp table.
    pub(crate) coeff_ab: u32,
    pub(crate) coeff_ba: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct StaticSource {
    pub(crate) row: u32,
    pub(crate) value: RhsValue,
    pub(crate) sign: f64,
}

#[derive(Clone, Debug)]
struct HostWave {
    waveform: Waveform,
    rows: Vec<(u32, f64)>,
}

#[derive(Clone, Debug)]
struct ExprWave {
    /// `src_prog` output of the waveform value.
    value_out: u32,
    rows: Vec<(u32, f64)>,
}

#[derive(Clone, Copy, Debug)]
struct SrcPartial {
    param: u32,
    /// `src_prog` output of `db/dp`.
    out_idx: u32,
    wave: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CurPartial {
    pub(crate) param: u32,
    pub(crate) out_idx: u32,
    /// Index into `nl_specs`.
    pub(crate) spec: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct QPartial {
    pub(crate) param: u32,
    pub(crate) out_idx: u32,
    pub(crate) spec: u32,
}

/// A compiled multi-output programme with its native kernels.
#[derive(Clone)]
pub(crate) struct HbProgram {
    pub(crate) program: FlatProgram,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx2: Option<Arc<zym_jit::NativeKernel>>,
    #[cfg(all(
        target_arch = "x86_64",
        any(target_os = "linux", target_os = "macos", target_os = "windows")
    ))]
    native_avx512: Option<Arc<zym_jit::NativeKernel>>,
}

impl HbProgram {
    pub(crate) fn empty() -> Self {
        Self {
            program: FlatProgram::default(),
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx2: None,
            #[cfg(all(
                target_arch = "x86_64",
                any(target_os = "linux", target_os = "macos", target_os = "windows")
            ))]
            native_avx512: None,
        }
    }

    pub(crate) fn compile(
        arena: &zym_core::Arena,
        outputs: &[ExprId],
        input_symbols: &[SymbolId],
        what: &str,
    ) -> Result<Self, CircuitError> {
        if outputs.is_empty() {
            return Ok(Self::empty());
        }
        let compiler = zym_jit::Compiler::new(zym_jit::CompileConfig::default());
        let program = compiler
            .compile_multi(arena, outputs, input_symbols, &[])
            .map_err(CircuitError::Jit)?;
        if program.n_inputs != input_symbols.len() || program.n_outputs() != outputs.len() {
            return Err(CircuitError::Shape(format!(
                "harmonic balance {what} programme input/output mismatch"
            )));
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        let (native_avx2, native_avx512) = {
            let avx2 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx2,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(Arc::new);
            let avx512 = zym_jit::NativeKernel::compile_with_isa(
                &program,
                zym_jit::NativeIsa::Avx512,
                zym_jit::NativeMode::Real,
            )
            .ok()
            .flatten()
            .map(Arc::new);
            (avx2, avx512)
        };
        Ok(Self {
            program,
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

    pub(crate) fn n_outs(&self) -> usize {
        self.program.n_outputs()
    }

    pub(crate) fn op_count(&self) -> usize {
        self.program.instrs.len()
    }

    pub(crate) fn run(
        &self,
        kernel: RealKernel,
        var_ptrs: &[*const f64],
        out_ptrs: &[*mut f64],
        w: usize,
    ) -> Result<(), CircuitError> {
        // Only the x86-64 native kernels dispatch on the lane width.
        let _ = kernel;
        if self.program.n_outputs() == 0 {
            return Ok(());
        }
        #[cfg(all(
            target_arch = "x86_64",
            any(target_os = "linux", target_os = "macos", target_os = "windows")
        ))]
        {
            let native = match kernel {
                RealKernel::Avx2 => self.native_avx2.as_ref(),
                RealKernel::Avx512 => self.native_avx512.as_ref(),
                RealKernel::Scalar => None,
            };
            if let Some(native) = native {
                // SAFETY: the pointer tables address `n_inputs` / `n_outputs`
                // columns of `w` values each, and `w` equals the lane width of
                // the compiled kernel.
                unsafe {
                    native.run_real(var_ptrs, out_ptrs, std::ptr::null(), 1);
                }
                return Ok(());
            }
        }
        zym_jit::eval_multi_real_ptrs_into(&self.program, var_ptrs, &[], out_ptrs, w)
            .map_err(CircuitError::Jit)
    }
}

/// One compiled sparse LU with its flattened replay tables.
#[derive(Clone)]
pub(crate) struct LuTables {
    pub(crate) plan: SparseLuPlan,
    pub(crate) u_off: Vec<u32>,
    pub(crate) u_col: Vec<u32>,
    pub(crate) u_slot: Vec<u32>,
    pub(crate) l_off: Vec<u32>,
    pub(crate) l_op: Vec<u32>,
}

impl LuTables {
    pub(crate) fn compile(pattern: &[BTreeSet<usize>]) -> Result<Self, CircuitError> {
        let n = pattern.len();
        if pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = markowitz_order(pattern, n);
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let plan = compile_with_ordering(pattern, &ordering).ok_or(CircuitError::Singular)?;
        let (u_off, u_col, u_slot) = plan.build_u_csr();
        let (l_off, l_op) = plan.build_l_groups();
        Ok(Self {
            plan,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
        })
    }

    pub(crate) fn slot_of(&self) -> HashMap<(usize, usize), usize> {
        self.plan
            .input_map
            .iter()
            .map(|&(r, c, slot)| ((r, c), slot))
            .collect()
    }

    pub(crate) fn sched(&self) -> RealSched<'_> {
        RealSched {
            n: self.plan.n,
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
}

/// The harmonic-block-diagonal GMRES preconditioner.
#[derive(Clone)]
struct Preconditioner {
    tables: LuTables,
    base_slots: Vec<BaseSlot>,
}

/// Compiled Harmonic Balance plan for one netlist and [`HbConfig`].
#[derive(Clone)]
pub struct HarmonicBalancePlan {
    cfg: HbConfig,
    solver: HbLinearSolver,
    n: usize,
    n_nodes: usize,
    h: usize,
    k: usize,
    m: usize,
    n_hb: usize,
    n_nl_unknowns: usize,
    omega: Vec<f64>,
    kernel: RealKernel,
    w: usize,
    fft: RealFftPlan,
    fft_scalar: RealFftPlan,
    /// `W = 4` plan, present when AVX2 is usable, so `Auto` can pick the lane
    /// width per batch without recompiling.
    fft_avx2: Option<RealFftPlan>,
    /// `W = 8` plan, present when AVX-512 is usable.
    fft_avx512: Option<RealFftPlan>,
    /// Native kernel the time-sample-batched JIT programme runs at. It stays
    /// at the widest width even when the linear algebra runs narrower (a
    /// single corner runs `W = 1` stamps and LU over `W = 8` JIT batches).
    jit_kernel: RealKernel,
    // -- linear -----------------------------------------------------------
    lin_stamps: Vec<HbLinStamp>,
    lin_stamps_t: Vec<HbLinStamp>,
    /// `(value, sign)` per linear stamp.
    lin_values: Vec<(LinValue, f64)>,
    n_lin: usize,
    base_slots: Vec<BaseSlot>,
    param_lin: Vec<ParamLin>,
    /// Mutual-inductance couplings resolved per corner (`M = k sqrt(La Lb)`).
    mutual_lin: Vec<HbMutual>,
    // -- nonlinear --------------------------------------------------------
    /// MNA unknowns with a time-domain voltage row (row index = position).
    nl_nodes: Vec<u32>,
    inputs: Vec<HbInput>,
    nl_prog: HbProgram,
    /// Charge half of the split nonlinear programme. Its rows land at
    /// `nl_charge_offset` in the `tout` block, so `tout`'s indexing by
    /// `nl.value_out` (a global row index) stays valid.
    nl_charge_prog: HbProgram,
    /// Global row offset of `nl_charge_prog`'s first output.
    nl_charge_offset: usize,
    /// Total nonlinear output rows across both halves.
    nl_n_outs: usize,
    nl_specs: Vec<NlSpec>,
    /// §1.5 shape bodies for the nonlinear device rows. `None` when every
    /// device stays inline (or nothing is templatable).
    templated_forward: Option<crate::device_template::TemplatedForward>,
    /// Shape bodies for the intrinsic EKV charge rows (`Q_g, Q_d, Q_s` and
    /// their `dQ/dv_j`), keeping junction-cap complements inline.
    templated_charge: Option<crate::device_template::HbTemplatedCharge>,
    /// Shape bodies for `dI/dp` and intrinsic `dQ/dp` parameter partials.
    templated_partials: Option<crate::device_template::TemplatedHbPartials>,
    /// `[node id] -> row in `vt``, for the sampled evaluator.
    node_row: Vec<u32>,
    /// Parameters of the templated shape bodies, in the shape slot order.
    tpl_n_params: usize,
    blocks: Vec<HbNlBlock>,
    derivs: Vec<HbNlDeriv>,
    // -- sources ----------------------------------------------------------
    static_sources: Vec<StaticSource>,
    host_waves: Vec<HostWave>,
    expr_waves: Vec<ExprWave>,
    src_inputs: Vec<HbInput>,
    src_prog: HbProgram,
    src_n_values: usize,
    src_partials: Vec<SrcPartial>,
    // -- adjoint ----------------------------------------------------------
    n_params: usize,
    param_names: Vec<String>,
    param_symbols: Vec<SymbolId>,
    pt_prog: HbProgram,
    cur_partials: Vec<CurPartial>,
    q_partials: Vec<QPartial>,
    // -- linear algebra ---------------------------------------------------
    lu: Option<LuTables>,
    pre: Option<Preconditioner>,
    dc: Option<NonlinearDcPlan>,
    /// HB parameter index of every DC-plan parameter, so the warm start sees
    /// exactly the HB corner vector whatever order the DC plan discovered
    /// its parameters in.
    dc_param_map: Vec<u32>,
}

impl std::fmt::Debug for HarmonicBalancePlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HarmonicBalancePlan")
            .field("f0", &self.cfg.f0)
            .field("harmonics", &self.h)
            .field("n_samples", &self.m)
            .field("unknowns", &self.n)
            .field("spectrum_unknowns", &self.n_hb)
            .field("solver", &self.solver)
            .field("kernel", &self.kernel)
            .field("lanes", &self.w)
            .field("nonlinear_devices", &self.device_count())
            .field("nonlinear_charges", &self.charge_count())
            .field("params", &self.n_params)
            .field("slots", &self.lu.as_ref().map_or(0, |t| t.plan.n_slots))
            .field("fill", &self.lu.as_ref().map_or(0, |t| t.plan.fill))
            .finish()
    }
}

// ----------------------------------------------------------------------
// Small free helpers
// ----------------------------------------------------------------------

pub(crate) fn hb_env_mode() -> SimdMode {
    static ENV: std::sync::OnceLock<SimdMode> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| SimdMode::from_env("ZYM_HB_SIMD"))
}

pub(crate) fn hb_kernel(mode: SimdMode) -> RealKernel {
    let requested = if mode == SimdMode::Auto {
        hb_env_mode()
    } else {
        mode
    };
    let kernel = match requested {
        SimdMode::Off => RealKernel::Scalar,
        SimdMode::Auto => dc_simd::auto_kernel(),
        SimdMode::Avx2 => RealKernel::Avx2,
        SimdMode::Avx512 => RealKernel::Avx512,
    };
    if dc_simd::available(kernel) {
        kernel
    } else {
        RealKernel::Scalar
    }
}

#[inline]
pub(crate) fn lane_mask(real: usize) -> u32 {
    if real >= 32 {
        u32::MAX
    } else {
        (1u32 << real) - 1
    }
}

#[inline]
pub(crate) fn inf_norm(w: usize, n: usize, v: &[f64]) -> [f64; 8] {
    let mut out = [0.0f64; 8];
    for i in 0..n {
        let base = i * w;
        for lane in 0..w {
            out[lane] = out[lane].max(v[base + lane].abs());
        }
    }
    out
}

#[inline]
pub(crate) fn lane_sqrt(v: [f64; 8]) -> [f64; 8] {
    let mut out = [0.0f64; 8];
    for lane in 0..8 {
        out[lane] = v[lane].sqrt();
    }
    out
}

/// Parameter slots of a mutual coupling: `kind` 0 = `k`, 1 = `L_a`, 2 = `L_b`.
pub(crate) fn mutual_param_slots(mutual: &HbMutual, out: &mut [(u32, u8); 6]) -> usize {
    let mut n = 0usize;
    let mut push = |value: LinValue, kind: u8| match value {
        LinValue::Param { index, .. } => {
            out[n] = (index, kind);
            n += 1;
        }
        LinValue::Pair { a, b, .. } => {
            out[n] = (a, kind);
            n += 1;
            out[n] = (b, kind);
            n += 1;
        }
        LinValue::Scaled { index, .. } => {
            out[n] = (index, kind);
            n += 1;
        }
        LinValue::Static(_) => {}
    };
    push(mutual.k, 0);
    push(mutual.la, 1);
    push(mutual.lb, 2);
    n
}

#[inline]
pub(crate) fn resolve_lin(value: LinValue, params: &[f64]) -> f64 {
    match value {
        LinValue::Static(v) => v,
        LinValue::Param { index, inverse } => {
            let v = params[index as usize];
            if inverse {
                1.0 / v
            } else {
                v
            }
        }
        LinValue::Scaled { coefficient, index } => coefficient * params[index as usize],
        LinValue::Pair { a, b, inverse } => {
            let v = params[a as usize] * params[b as usize];
            if inverse {
                1.0 / v
            } else {
                v
            }
        }
    }
}

/// `d(value)/dp` of a hoisted linear stamp, exactly as the DC adjoint
/// evaluates it (`p`, `1/p`, `p q` or `1/(p q)`).
#[inline]
pub(crate) fn param_deriv_factor(deriv: &ParamDeriv, params: &[f64]) -> f64 {
    let p = params[deriv.param as usize];
    let v = if deriv.other == u32::MAX {
        if deriv.inverse {
            1.0 / p
        } else {
            p
        }
    } else {
        let product = p * params[deriv.other as usize];
        if deriv.inverse {
            1.0 / product
        } else {
            product
        }
    };
    if deriv.inverse {
        -v / p
    } else {
        v / p
    }
}

pub(crate) fn param_derivs(value: LinValue) -> Vec<ParamDeriv> {
    match value {
        LinValue::Static(_) => Vec::new(),
        LinValue::Param { index, inverse } => vec![ParamDeriv {
            param: index,
            inverse,
            other: u32::MAX,
        }],
        LinValue::Scaled { .. } => Vec::new(),
        LinValue::Pair { a, b, inverse } => vec![
            ParamDeriv {
                param: a,
                inverse,
                other: b,
            },
            ParamDeriv {
                param: b,
                inverse,
                other: a,
            },
        ],
    }
}

pub(crate) fn port_voltage(netlist: &NonlinearNetlist, cp: NodeId, cn: NodeId) -> ExprId {
    if cp == cn {
        ExprId::ZERO
    } else {
        netlist.sub(netlist.node_expr(cp), netlist.node_expr(cn))
    }
}

pub(crate) fn output_rows(netlist: &NonlinearNetlist, out_p: NodeId, out_n: NodeId) -> Vec<(u32, f64)> {
    let mut rows = Vec::new();
    if let Some(row) = netlist.net().node_unknown(out_p) {
        rows.push((row as u32, 1.0));
    }
    if let Some(row) = netlist.net().node_unknown(out_n) {
        rows.push((row as u32, -1.0));
    }
    rows
}

pub(crate) fn unknown_of(netlist: &NonlinearNetlist, node: NodeId) -> Option<u32> {
    netlist.net().node_unknown(node).map(|u| u as u32)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn register_param(
    sym: SymbolId,
    arena: &zym_core::Arena,
    lookup: &mut HashMap<u32, u32>,
    names: &mut Vec<String>,
    symbols: &mut Vec<SymbolId>,
) {
    if lookup.contains_key(&sym.0) {
        return;
    }
    let index = names.len() as u32;
    names.push(arena.symbols.name(sym).to_string());
    symbols.push(sym);
    lookup.insert(sym.0, index);
}

/// Checks that a host-evaluated waveform is periodic with the HB period.
fn validate_waveform(wave: &Waveform, f0: f64, period: f64) -> Result<(), CircuitError> {
    let near_integer = |ratio: f64| {
        ratio.is_finite() && ratio > 0.0 && (ratio - ratio.round()).abs() <= 1e-9 * ratio
    };
    match wave {
        Waveform::Dc(_) => {}
        Waveform::Sine {
            freq_hz,
            t_delay,
            damping,
            ..
        } => {
            if !freq_hz.is_finite() || *freq_hz <= 0.0 {
                return Err(CircuitError::Shape(
                    "harmonic balance SINE frequency must be finite and positive".into(),
                ));
            }
            if *t_delay != 0.0 || *damping != 0.0 {
                return Err(CircuitError::Unsupported(
                    "periodic steady state needs an undamped SINE without delay; use a \
                     Waveform::Expr source for t_delay / damping"
                        .into(),
                ));
            }
            if !near_integer(freq_hz / f0) {
                return Err(CircuitError::Unsupported(format!(
                    "SINE frequency {freq_hz} Hz is not a harmonic of the HB fundamental \
                     {f0} Hz"
                )));
            }
        }
        Waveform::Pulse {
            t_delay,
            period: pulse_period,
            ..
        } => {
            if *t_delay != 0.0 {
                return Err(CircuitError::Unsupported(
                    "periodic steady state needs a PULSE without delay".into(),
                ));
            }
            if !near_integer(period / pulse_period) {
                return Err(CircuitError::Unsupported(
                    "PULSE period must be finite, positive and divide the HB period".into(),
                ));
            }
        }
        Waveform::Pwl(points) => {
            if points.is_empty() {
                return Err(CircuitError::Unsupported(
                    "harmonic balance needs a non-empty PWL source".into(),
                ));
            }
            if points[points.len() - 1].0 < period * (1.0 - 1e-9) {
                return Err(CircuitError::Unsupported(
                    "PWL source must span one HB period".into(),
                ));
            }
        }
        Waveform::Expr { .. } => {}
    }
    Ok(())
}

/// Expands the linear stamps into spectrum-index slot entries.
fn base_entries(lin_stamps: &[HbLinStamp], k: usize, h: usize, omega: &[f64]) -> Vec<BaseEntry> {
    let mut out = Vec::new();
    for stamp in lin_stamps {
        let (r, c) = (stamp.row as usize, stamp.col as usize);
        if !stamp.reactive {
            for j in 0..k {
                out.push(BaseEntry {
                    r: r * k + j,
                    c: c * k + j,
                    coeff_idx: stamp.coeff_idx,
                    factor: 1.0,
                });
            }
        } else {
            for kk in 1..=h {
                out.push(BaseEntry {
                    r: r * k + 2 * kk - 1,
                    c: c * k + 2 * kk,
                    coeff_idx: stamp.coeff_idx,
                    factor: omega[kk],
                });
                out.push(BaseEntry {
                    r: r * k + 2 * kk,
                    c: c * k + 2 * kk - 1,
                    coeff_idx: stamp.coeff_idx,
                    factor: -omega[kk],
                });
            }
        }
    }
    out
}

fn resolve_base_slots(
    entries: &[BaseEntry],
    slot_of: &HashMap<(usize, usize), usize>,
    what: &str,
) -> Result<Vec<BaseSlot>, CircuitError> {
    entries
        .iter()
        .map(|entry| {
            let slot = slot_of.get(&(entry.r, entry.c)).copied().ok_or_else(|| {
                CircuitError::Shape(format!(
                    "harmonic balance {what} stamp ({}, {}) outside compiled pattern",
                    entry.r, entry.c
                ))
            })?;
            Ok(BaseSlot {
                slot: slot as u32,
                coeff_idx: entry.coeff_idx,
                factor: entry.factor,
            })
        })
        .collect()
}

/// `R[row] += sign * (spectrum, or `Omega * spectrum` for reactive rows)`.
#[allow(clippy::too_many_arguments)]
fn stamp_spectrum(
    k: usize,
    w: usize,
    omega: &[f64],
    r: &mut [f64],
    rows: &[(u32, f64)],
    spec: &[f64],
    reactive: bool,
) {
    for &(row, sign) in rows {
        let base = row as usize * k * w;
        if !reactive {
            for i in 0..k * w {
                r[base + i] += sign * spec[i];
            }
        } else {
            for kk in 1..=(k - 1) / 2 {
                let wk = omega[kk];
                let c = base + (2 * kk - 1) * w;
                let s = base + 2 * kk * w;
                for lane in 0..w {
                    r[c + lane] += sign * wk * spec[2 * kk * w + lane];
                    r[s + lane] -= sign * wk * spec[(2 * kk - 1) * w + lane];
                }
            }
        }
    }
}

/// Evaluates one time-domain programme over all `M` samples of `real` corners.
///
/// The programme is batched over the time samples: every call evaluates `w`
/// consecutive samples of one corner, so `n_pts` always fills the vector lanes
/// regardless of the corner count. `tout` receives `[output][sample][W]`.
#[allow(clippy::too_many_arguments)]
/// Evaluates one programme over the `M` time samples of every lane.
///
/// `w` is the lane stride of the SoA buffers; `vw` is the number of samples
/// packed into one native JIT call. They differ for a single corner, where the
/// spectrum layout is `W = 1` but the JIT still fills the full vector with
/// `vw` time samples.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_time_prog(
    prog: &HbProgram,
    kernel: RealKernel,
    w: usize,
    vw: usize,
    m: usize,
    dt: f64,
    inputs: &[HbInput],
    vt: &[f64],
    n_params: usize,
    params_pad: &[f64],
    real: usize,
    vars: &mut [f64],
    outs: &mut [f64],
    var_ptrs: &[*const f64],
    out_ptrs: &[*mut f64],
    tout: &mut [f64],
) -> Result<(), CircuitError> {
    let n_outs = prog.n_outs();
    if n_outs == 0 {
        return Ok(());
    }
    let vw = vw.max(1);
    for lane in 0..real {
        let mut g = 0usize;
        while g < m {
            let pts = vw.min(m - g);
            for (i, input) in inputs.iter().enumerate() {
                let base = i * vw;
                match *input {
                    HbInput::Node(row) => {
                        let src = row as usize * m * w;
                        for q in 0..pts {
                            vars[base + q] = vt[src + (g + q) * w + lane];
                        }
                    }
                    HbInput::Param(p) => {
                        let v = params_pad[lane * n_params + p as usize];
                        for q in 0..pts {
                            vars[base + q] = v;
                        }
                    }
                    HbInput::Time => {
                        for q in 0..pts {
                            vars[base + q] = (g + q) as f64 * dt;
                        }
                    }
                }
            }
            prog.run(kernel, var_ptrs, out_ptrs, pts)?;
            for o in 0..n_outs {
                let dst = o * m * w;
                let src = o * vw;
                for q in 0..pts {
                    tout[dst + (g + q) * w + lane] = outs[src + q];
                }
            }
            g += pts;
        }
    }
    Ok(())
}

/// Rebuilds a JIT pointer table (`count` columns of stride `w`).
pub(crate) fn set_ptrs(ptrs: &mut Vec<*const f64>, base: *const f64, count: usize, w: usize) {
    ptrs.clear();
    ptrs.reserve(count);
    for i in 0..count {
        // SAFETY: the caller sized the backing buffer to `count * w` values.
        ptrs.push(unsafe { base.add(i * w) });
    }
}

/// Rebuilds a JIT output pointer table (`count` columns of stride `w`).
pub(crate) fn set_out_ptrs(ptrs: &mut Vec<*mut f64>, base: *mut f64, count: usize, w: usize) {
    ptrs.clear();
    ptrs.reserve(count);
    for i in 0..count {
        // SAFETY: the caller sized the backing buffer to `count * w` values.
        ptrs.push(unsafe { base.add(i * w) });
    }
}

#[inline]
pub(crate) fn givens(a: f64, b: f64) -> (f64, f64) {
    if b == 0.0 {
        (1.0, 0.0)
    } else if a.abs() > b.abs() {
        let t = b / a;
        let c = 1.0 / (1.0 + t * t).sqrt();
        (c, c * t)
    } else {
        let t = a / b;
        let s = 1.0 / (1.0 + t * t).sqrt();
        (s * t, s)
    }
}

// ----------------------------------------------------------------------
// Per-thread scratch
// ----------------------------------------------------------------------

/// Reusable per-thread scratch. Grown once per shape, then reused forever.
#[derive(Default)]
struct HbWorker {
    x: AlignedBuf,
    x_save: AlignedBuf,
    x_prev: AlignedBuf,
    /// Backtracking copy of the current spectrum inside one Newton step. It is
    /// separate from `x_save`, which the rescue keeps the block solution in.
    x_bak: AlignedBuf,
    r: AlignedBuf,
    dx: AlignedBuf,
    lambda: AlignedBuf,
    rhs_t: AlignedBuf,
    grad: AlignedBuf,
    vals: AlignedBuf,
    rhs: AlignedBuf,
    x_perm: AlignedBuf,
    inv: AlignedBuf,
    tmp: AlignedBuf,
    template: AlignedBuf,
    pre_vals: AlignedBuf,
    pre_rhs: AlignedBuf,
    pre_xperm: AlignedBuf,
    pre_inv: AlignedBuf,
    pre_template: AlignedBuf,
    b_hat: AlignedBuf,
    b_dc: AlignedBuf,
    b_ac: AlignedBuf,
    lin_coeff: AlignedBuf,
    params_pad: AlignedBuf,
    corner_rows: AlignedBuf,
    x_dc: AlignedBuf,
    vt: AlignedBuf,
    dvt: AlignedBuf,
    tout: AlignedBuf,
    ptout: AlignedBuf,
    stout: AlignedBuf,
    zero: AlignedBuf,
    sample: AlignedBuf,
    sample2: AlignedBuf,
    spec: AlignedBuf,
    spec2: AlignedBuf,
    g0: AlignedBuf,
    gc: AlignedBuf,
    gs: AlignedBuf,
    w_nl: AlignedBuf,
    jit_vars: AlignedBuf,
    jit_outs: AlignedBuf,
    src_vars: AlignedBuf,
    src_outs: AlignedBuf,
    pt_vars: AlignedBuf,
    pt_outs: AlignedBuf,
    var_ptrs: Vec<*const f64>,
    out_ptrs: Vec<*mut f64>,
    /// Pointer table over the device half's own `jit_outs` columns.
    dev_out_ptrs: Vec<*mut f64>,
    /// Pointer table over the charge half's own `jit_outs` columns (both halves
    /// are separate programmes, so both start at column 0).
    q_out_ptrs: Vec<*mut f64>,
    src_var_ptrs: Vec<*const f64>,
    src_out_ptrs: Vec<*mut f64>,
    pt_var_ptrs: Vec<*const f64>,
    pt_out_ptrs: Vec<*mut f64>,
    // -- GMRES ------------------------------------------------------------
    gm_v: AlignedBuf,
    gm_h: AlignedBuf,
    gm_cs: AlignedBuf,
    gm_sn: AlignedBuf,
    gm_g: AlignedBuf,
    gm_y: AlignedBuf,
    gm_z: AlignedBuf,
    gm_w: AlignedBuf,
    gm_r: AlignedBuf,
    gm_u: AlignedBuf,
    // -- lane scratch -----------------------------------------------------
    la: AlignedBuf,
    lb: AlignedBuf,
    /// Time-domain samples of the damped Newton step of every nonlinear
    /// control node (`[node][sample][W]`).
    dstep: AlignedBuf,
    dc_iters: Vec<usize>,
    dc_res: Vec<f64>,
    dc_conv: Vec<bool>,
}

/// Thread-local overflow scratch for a sweep whose corner-parameter count
/// exceeds the stack buffer (`8 * 64` values).
#[derive(Default)]
struct SweepBufs {
    rows: Vec<f64>,
}

#[derive(Default)]
pub(crate) struct StatusBufs {
    pub(crate) iterations: Vec<usize>,
    pub(crate) residuals: Vec<f64>,
    pub(crate) converged: Vec<bool>,
}

thread_local! {
    static HB_WORKER: std::cell::RefCell<HbWorker> =
        std::cell::RefCell::new(HbWorker::default());
    /// Corner rows of one packed continuation rescue. Grows once, then reused.
    static HB_PACK: std::cell::RefCell<Vec<f64>> = const { std::cell::RefCell::new(Vec::new()) };
    static HB_STATUS: std::cell::RefCell<StatusBufs> =
        std::cell::RefCell::new(StatusBufs::default());
    static HB_SWEEP: std::cell::RefCell<SweepBufs> =
        std::cell::RefCell::new(SweepBufs::default());
}

fn with_worker<R>(f: impl FnOnce(&mut HbWorker) -> R) -> R {
    HB_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

/// Raw pointer that may be shared with the worker pool (each block owns a
/// disjoint range of the target arrays).
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// `self` advanced by `offset` elements.
    pub(crate) fn offset(self, offset: usize) -> Self {
        // SAFETY: callers only ever offset into the disjoint range they own.
        unsafe { Self(self.0.add(offset)) }
    }
}
// SAFETY: every task writes a disjoint corner range.
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

struct NewtonOutcome {
    iterations: [usize; 8],
    residuals: [f64; 8],
    converged: u32,
    bad: u32,
}

/// Per-lane result of one batched continuation rescue.
struct ContinuationOutcome {
    iterations: [usize; 8],
    residuals: [f64; 8],
    converged: u32,
}

/// How the Newton iteration of one block is initialized.
#[derive(Clone, Copy, PartialEq, Eq)]
enum HbStart {
    Zero,
    DcOp,
    Warm,
}

/// Buffers touched by the matrix-free Jacobian products.
struct TimeCtx<'a> {
    dvt: &'a mut AlignedBuf,
    sample: &'a mut AlignedBuf,
    sample2: &'a mut AlignedBuf,
    spec: &'a mut AlignedBuf,
    spec2: &'a mut AlignedBuf,
    w_nl: &'a mut AlignedBuf,
    tout: &'a AlignedBuf,
    zero: &'a AlignedBuf,
}

// ----------------------------------------------------------------------
// Compilation
// ----------------------------------------------------------------------

/// Registers `(row, col)` as a dense nonlinear port block and returns its index.
#[allow(clippy::too_many_arguments)]
fn register_block(
    row: u32,
    col: u32,
    k: usize,
    blocks: &mut Vec<HbNlBlock>,
    block_of: &mut HashMap<(u32, u32), usize>,
    pattern: &mut [BTreeSet<usize>],
    unknowns: &mut BTreeSet<u32>,
) -> usize {
    unknowns.insert(row);
    unknowns.insert(col);
    if let Some(&index) = block_of.get(&(row, col)) {
        return index;
    }
    for i in 0..k {
        for j in 0..k {
            pattern[row as usize * k + i].insert(col as usize * k + j);
        }
    }
    let index = blocks.len();
    block_of.insert((row, col), index);
    blocks.push(HbNlBlock {
        row,
        col,
        slots: Vec::new(),
        pre_diag: Vec::new(),
        pre_cs: Vec::new(),
        pre_sc: Vec::new(),
        cur_targets: Vec::new(),
        q_targets: Vec::new(),
    });
    index
}

/// Interns a float (exactly rational when representable, else a `Float` leaf).
fn number_expr(arena: &zym_core::Arena, value: f64) -> ExprId {
    if value.is_finite() {
        if let Some((num, den)) = crate::netlist::rationalize_f64(value) {
            if num.abs() <= i64::MAX as i128 && den > 0 && den <= i64::MAX as i128 {
                let approx = num as f64 / den as f64;
                if (approx - value).abs() <= value.abs().max(1e-300) * 1e-15 {
                    return arena.rat(RegionKind::Base, num as i64, den as i64);
                }
            }
        }
    }
    arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, value.to_bits()),
        &[],
    )
}

impl HarmonicBalancePlan {
    /// Compiles the plan for `netlist`.
    pub fn compile(netlist: &NonlinearNetlist, config: &HbConfig) -> Result<Self, CircuitError> {
        let n = netlist.unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        if !config.f0.is_finite() || config.f0 <= 0.0 {
            return Err(CircuitError::Shape(
                "harmonic balance fundamental frequency must be finite and positive".into(),
            ));
        }
        if config.harmonics == 0 {
            return Err(CircuitError::Shape(
                "harmonic balance needs at least one harmonic".into(),
            ));
        }
        if config.max_iters == 0 || config.gmres_max_iters == 0 {
            return Err(CircuitError::Shape(
                "harmonic balance iteration limits must be positive".into(),
            ));
        }
        if !(config.abs_tol_i >= 0.0)
            || !(config.gmres_tol > 0.0)
            || !(config.max_step_v > 0.0)
            || !(config.gmin >= 0.0)
        {
            return Err(CircuitError::Shape(
                "harmonic balance tolerances are invalid".into(),
            ));
        }
        let h = config.harmonics;
        let k = 2 * h + 1;
        let n_hb = n * k;
        let n_nodes = netlist.nodes() as usize - 1;
        let kernel = hb_kernel(config.simd);
        let w = kernel.width();
        // Build the transform for the *resolved* kernel, so the lane count the
        // RFFT assumes always equals the lane count of the linear algebra (a
        // `ZYM_HB_SIMD` override narrows the kernel without touching the
        // requested mode).
        let fft_mode = match kernel {
            RealKernel::Scalar => SimdMode::Off,
            RealKernel::Avx2 => SimdMode::Avx2,
            RealKernel::Avx512 => SimdMode::Avx512,
        };
        let fft = RealFftPlan::new(h, config.n_samples, fft_mode)?;
        let m = fft.num_samples();
        let fft_scalar = RealFftPlan::new(h, Some(m), SimdMode::Off)?;
        let fft_avx2 = if SimdMode::Avx2.is_available() {
            Some(RealFftPlan::new(h, Some(m), SimdMode::Avx2)?)
        } else {
            None
        };
        let fft_avx512 = if SimdMode::Avx512.is_available() {
            Some(RealFftPlan::new(h, Some(m), SimdMode::Avx512)?)
        } else {
            None
        };
        let omega: Vec<f64> = (0..=h)
            .map(|kk| std::f64::consts::TAU * kk as f64 * config.f0)
            .collect();
        let period = 1.0 / config.f0;

        // -- linear stamps --------------------------------------------------
        // Every linear slot is expanded into spectrum space below, so the
        // stamp passes run with a no-op pattern closure. That keeps a
        // structurally zero diagonal (an open capacitor at DC, an inductor's
        // `s L` branch entry) out of the LU pattern.
        let elements = netlist.net().elements();
        let mut skip_rhs = vec![false; elements.len()];
        for &(element_index, _) in netlist.waveforms() {
            if element_index < skip_rhs.len() {
                skip_rhs[element_index] = true;
            }
        }
        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_hb];
        let mut linear: Vec<LinearStamp> = Vec::new();
        let mut rhs_stamps: Vec<RhsStamp> = Vec::new();
        let mut reactive = ReactiveStamps::default();
        {
            let mut no_pattern = |_row: usize, _col: usize| {};
            compile_linear_stamps(
                netlist,
                &mut linear,
                &mut rhs_stamps,
                None,
                &skip_rhs,
                &mut no_pattern,
            )?;
            compile_linear_stamps(
                netlist,
                &mut Vec::new(),
                &mut Vec::new(),
                Some(&mut reactive),
                &skip_rhs,
                &mut no_pattern,
            )?;
        }
        let mut lin_stamps: Vec<HbLinStamp> = Vec::new();
        let mut lin_values: Vec<(LinValue, f64)> = Vec::new();
        let mut mutual_lin: Vec<HbMutual> = Vec::new();
        {
            let mut push_lin =
                |row: u32, col: u32, value: LinValue, sign: f64, reactive: bool| -> u32 {
                    let index = lin_values.len() as u32;
                    lin_stamps.push(HbLinStamp {
                        row,
                        col,
                        coeff_idx: index,
                        reactive,
                    });
                    lin_values.push((value, sign));
                    index
                };
            for stamp in &linear {
                push_lin(stamp.row, stamp.col, stamp.value, stamp.sign, false);
            }
            for cap in &reactive.caps {
                for term in cap.terms.iter().take(cap.n_terms as usize) {
                    let (row, col, sign) = *term;
                    if (row as usize) < n && (col as usize) < n {
                        push_lin(row, col, cap.value, sign, true);
                    }
                }
            }
            for ind in &reactive.inductors {
                // Branch equation `V_p - V_n - L di/dt = 0`: `M(b, b) = -L`.
                if (ind.diag_row as usize) < n {
                    push_lin(ind.diag_row, ind.diag_row, ind.value, -1.0, true);
                }
            }
            // Mutual inductances: two off-diagonal `-M` reactive entries. The
            // values are placeholders resolved per corner in `prepare_block`.
            for record in netlist.net().mutual_inductances() {
                let branch_a = netlist.net().inductor_branch(record.ind_a).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let branch_b = netlist.net().inductor_branch(record.ind_b).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let ba = netlist.net().branch_unknown(branch_a) as u32;
                let bb = netlist.net().branch_unknown(branch_b) as u32;
                let k = crate::dc_nonlinear::elem_lin_value(netlist, record.coupling)?;
                let la = crate::dc_nonlinear::elem_lin_value(
                    netlist,
                    netlist.net().elements()[record.ind_a].value(),
                )?;
                let lb = crate::dc_nonlinear::elem_lin_value(
                    netlist,
                    netlist.net().elements()[record.ind_b].value(),
                )?;
                let coeff_ab = push_lin(ba, bb, LinValue::Static(0.0), -1.0, true);
                let coeff_ba = push_lin(bb, ba, LinValue::Static(0.0), -1.0, true);
                mutual_lin.push(HbMutual {
                    k,
                    la,
                    lb,
                    coeff_ab,
                    coeff_ba,
                });
            }
            // A zero `gmin` stays out of the pattern altogether: a
            // structurally present but numerically zero diagonal could be
            // picked as a pivot by the symbolic ordering.
            if config.gmin > 0.0 {
                for u in 0..n_nodes {
                    push_lin(
                        u as u32,
                        u as u32,
                        LinValue::Static(config.gmin),
                        1.0,
                        false,
                    );
                }
            }
        }
        let n_lin = lin_values.len();
        let lin_stamps_t: Vec<HbLinStamp> = lin_stamps
            .iter()
            .map(|stamp| HbLinStamp {
                row: stamp.col,
                col: stamp.row,
                coeff_idx: stamp.coeff_idx + n_lin as u32,
                reactive: stamp.reactive,
            })
            .collect();
        let param_lin: Vec<ParamLin> = lin_stamps
            .iter()
            .zip(lin_values.iter())
            .filter_map(|(stamp, &(value, sign))| {
                let derivs = param_derivs(value);
                if derivs.is_empty() {
                    None
                } else {
                    Some(ParamLin {
                        row: stamp.row,
                        col: stamp.col,
                        reactive: stamp.reactive,
                        sign,
                        derivs,
                    })
                }
            })
            .collect();
        let entries = base_entries(&lin_stamps, k, h, &omega);
        for entry in &entries {
            pattern[entry.r].insert(entry.c);
        }

        // -- nonlinear ports and time-domain node rows ----------------------
        let arena = netlist.arena();
        let raw_sources: Vec<(ExprId, &[(NodeId, NodeId)], NodeId, NodeId, bool)> = netlist
            .devices()
            .iter()
            .map(|d| (d.current, d.ports.as_slice(), d.out_p, d.out_n, false))
            .chain(
                netlist
                    .charges()
                    .iter()
                    .map(|q| (q.charge, q.ports.as_slice(), q.out_p, q.out_n, true)),
            )
            .collect();
        let mut node_ids: BTreeSet<u32> = BTreeSet::new();
        for &(source, ports, ..) in &raw_sources {
            for &(cp, cn) in ports {
                if cp != GND {
                    node_ids.insert(cp.0);
                }
                if cn != GND {
                    node_ids.insert(cn.0);
                }
            }
            for sym in zym_rules::free_symbols(arena, source) {
                if let Some(node) = arena
                    .symbols
                    .name(sym)
                    .strip_prefix(NODE_SYM_PREFIX)
                    .and_then(|s| s.parse::<u32>().ok())
                {
                    if netlist.net().node_unknown(NodeId(node)).is_some() {
                        node_ids.insert(node);
                    }
                }
            }
        }
        let node_ids: Vec<u32> = node_ids
            .into_iter()
            .filter(|&id| netlist.net().node_unknown(NodeId(id)).is_some())
            .collect();
        let mut node_row = vec![u32::MAX; netlist.nodes() as usize];
        let mut nl_nodes: Vec<u32> = Vec::with_capacity(node_ids.len());
        let mut input_symbols: Vec<SymbolId> = Vec::new();
        let mut inputs: Vec<HbInput> = Vec::new();
        for (row, &id) in node_ids.iter().enumerate() {
            node_row[id as usize] = row as u32;
            nl_nodes.push(netlist.net().node_unknown(NodeId(id)).unwrap() as u32);
            input_symbols.push(netlist.node_symbol(NodeId(id)));
            inputs.push(HbInput::Node(row as u32));
        }

        // -- parameters (netlist order first, then first use in the outputs,
        //    exactly like the DC plan so its corner layout stays a prefix) --
        let mut param_names = netlist.param_names().to_vec();
        let mut param_symbols = netlist.param_symbols().to_vec();
        let mut param_lookup: HashMap<u32, u32> = param_symbols
            .iter()
            .enumerate()
            .map(|(index, &sym)| (sym.0, index as u32))
            .collect();

        // -- fused nonlinear programme --------------------------------------
        let mut outputs: Vec<ExprId> = Vec::new();
        let mut nl_specs: Vec<NlSpec> = Vec::new();
        let mut derivs: Vec<HbNlDeriv> = Vec::new();
        let mut blocks: Vec<HbNlBlock> = Vec::new();
        let mut block_of: HashMap<(u32, u32), usize> = HashMap::new();
        let mut nl_unknowns: BTreeSet<u32> = BTreeSet::new();
        // §1.5: the shape bodies supply each templated device's `I_d` and
        // `dI/dv_j` rows, so those dense slots become placeholders and the
        // fused programme shrinks to the charge rows (plus any device the
        // template cannot serve) — which is what keeps HB inside the 16-bit
        // SSA space past ~100 transistors.
        let skip_inline: Vec<bool> = if crate::dc_ac_adjoint::template_instancing_enabled() {
            crate::device_template::templated_forward_devices(netlist)
        } else {
            vec![false; netlist.devices().len()]
        };
        let skip_charge: Vec<bool> = if crate::dc_ac_adjoint::template_instancing_enabled() {
            crate::device_template::templated_charge_flags(netlist, &skip_inline)
        } else {
            vec![false; netlist.charges().len()]
        };
        let n_devs = netlist.devices().len();
        // `raw_sources` is devices-then-charges, so `0..n_devs` index
        // `skip_inline` and `n_devs..` index `skip_charge`.
        for (si, &(source, ports, out_p, out_n, reactive)) in raw_sources.iter().enumerate() {
            let templated_this = if !reactive {
                skip_inline.get(si).copied().unwrap_or(false)
            } else {
                skip_charge.get(si - n_devs).copied().unwrap_or(false)
            };
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(ports.len());
            for &(cp, cn) in ports {
                pairs.push((
                    netlist.port_symbol(pairs.len()),
                    port_voltage(netlist, cp, cn),
                ));
            }
            let value = if templated_this {
                ExprId::ZERO
            } else {
                zym_rules::simplify_fast(arena, zym_rules::subs(arena, source, &pairs))
            };
            let value_out = outputs.len() as u32;
            outputs.push(value);
            let rows = output_rows(netlist, out_p, out_n);
            let mut spec_ports: Vec<NlPort> = Vec::new();
            for (j, &(cp, cn)) in ports.iter().enumerate() {
                let deriv = if templated_this {
                    ExprId::ZERO
                } else {
                    let raw = zym_rules::diff(arena, source, netlist.port_symbol(j));
                    let raw = zym_rules::simplify_fast(arena, raw);
                    zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs))
                };
                let out_idx = outputs.len() as u32;
                outputs.push(deriv);
                let mut targets: Vec<(u32, f64)> = Vec::new();
                let rows_of = [
                    (unknown_of(netlist, out_p), 1.0),
                    (unknown_of(netlist, out_n), -1.0),
                ];
                let cols_of = [
                    (unknown_of(netlist, cp), 1.0),
                    (unknown_of(netlist, cn), -1.0),
                ];
                for (row, row_sign) in rows_of {
                    let Some(row) = row else { continue };
                    for (col, col_sign) in cols_of {
                        let Some(col) = col else { continue };
                        let index = register_block(
                            row,
                            col,
                            k,
                            &mut blocks,
                            &mut block_of,
                            &mut pattern,
                            &mut nl_unknowns,
                        );
                        let sign = row_sign * col_sign;
                        targets.push((index as u32, sign));
                        let tag = (derivs.len() as u32, sign);
                        if reactive {
                            blocks[index].q_targets.push(tag);
                        } else {
                            blocks[index].cur_targets.push(tag);
                        }
                    }
                }
                let deriv_index = derivs.len() as u32;
                derivs.push(HbNlDeriv {
                    out_idx,
                    targets,
                    reactive,
                });
                let row_of = |node: NodeId| -> Option<u32> {
                    let row = node_row[node.0 as usize];
                    (row != u32::MAX).then_some(row)
                };
                spec_ports.push(NlPort {
                    deriv: deriv_index,
                    cp_row: row_of(cp),
                    cn_row: row_of(cn),
                    cp_unk: unknown_of(netlist, cp),
                    cn_unk: unknown_of(netlist, cn),
                });
            }
            nl_specs.push(NlSpec {
                value_out,
                rows,
                ports: spec_ports,
                reactive,
            });
        }
        for out in &outputs {
            for sym in zym_rules::free_symbols(arena, *out) {
                if arena.symbols.name(sym).starts_with(NODE_SYM_PREFIX) {
                    continue;
                }
                register_param(
                    sym,
                    arena,
                    &mut param_lookup,
                    &mut param_names,
                    &mut param_symbols,
                );
            }
        }

        // -- sources ---------------------------------------------------------
        let static_sources: Vec<StaticSource> = rhs_stamps
            .iter()
            .map(|stamp| StaticSource {
                row: stamp.row,
                value: stamp.value,
                sign: stamp.sign,
            })
            .collect();
        let mut host_waves: Vec<HostWave> = Vec::new();
        let mut expr_waves: Vec<ExprWave> = Vec::new();
        let mut src_outputs: Vec<ExprId> = Vec::new();
        let mut time_syms: Vec<SymbolId> = Vec::new();
        for &(element_index, ref waveform) in netlist.waveforms() {
            let Some(element) = elements.get(element_index) else {
                return Err(CircuitError::Shape(format!(
                    "waveform attached to missing element {element_index}"
                )));
            };
            let rows = match element {
                Element::Vsrc { branch, .. } => {
                    vec![(netlist.net().branch_unknown(*branch) as u32, 1.0)]
                }
                Element::Isrc { p, n: neg, .. } => {
                    let mut rows = Vec::new();
                    if let Some(i) = netlist.net().node_unknown(*p) {
                        rows.push((i as u32, -1.0));
                    }
                    if let Some(i) = netlist.net().node_unknown(*neg) {
                        rows.push((i as u32, 1.0));
                    }
                    rows
                }
                _ => {
                    return Err(CircuitError::Unsupported(
                        "waveforms are only supported on Vsrc / Isrc elements".into(),
                    ))
                }
            };
            match waveform {
                Waveform::Expr { expr, time_sym } => {
                    if !time_syms.contains(time_sym) {
                        time_syms.push(*time_sym);
                    }
                    for sym in zym_rules::free_symbols(arena, *expr) {
                        if time_syms.contains(&sym) {
                            continue;
                        }
                        register_param(
                            sym,
                            arena,
                            &mut param_lookup,
                            &mut param_names,
                            &mut param_symbols,
                        );
                    }
                    let value_out = src_outputs.len() as u32;
                    src_outputs.push(*expr);
                    expr_waves.push(ExprWave { value_out, rows });
                }
                other => {
                    validate_waveform(other, config.f0, period)?;
                    host_waves.push(HostWave {
                        waveform: other.clone(),
                        rows,
                    });
                }
            }
        }

        // -- programmes ------------------------------------------------------
        let n_params = param_symbols.len();
        for (index, &sym) in param_symbols.iter().enumerate() {
            input_symbols.push(sym);
            inputs.push(HbInput::Param(index as u32));
        }
        // Split the fused programme at the charge boundary. At 50 devices the
        // device rows and the charge rows are each inside `zym_jit`'s 16-bit
        // SSA space while their sum (1000 outputs) is not.
        //
        // Row layout per source: one value row then one `dI/dv_j` per port;
        // `raw_sources` is devices followed by charges.
        let mut charge_first_row = 0usize;
        for spec in nl_specs.iter().take_while(|s| !s.reactive) {
            charge_first_row = charge_first_row.max(spec.value_out as usize + 1 + spec.ports.len());
        }
        let device_outputs: Vec<ExprId> = outputs[..charge_first_row].to_vec();
        let charge_outputs: Vec<ExprId> = outputs[charge_first_row..].to_vec();
        // Owner map for the shape bodies: `(device, Some(port))` for each
        // `dI/dv_j` row and `(device, None)` for the current row, in the same
        // order as `outputs`.
        // `raw_sources` enumerates devices first, so the owner list is one
        // current row then one row per port, per device.
        let templated_forward = {
            let mut owner: Vec<(u32, Option<u32>)> = Vec::new();
            for (di, device) in netlist.devices().iter().enumerate() {
                owner.push((di as u32, None));
                for j in 0..device.ports.len() {
                    owner.push((di as u32, Some(j as u32)));
                }
            }
            crate::device_template::build_templated_forward(netlist, &owner)
        };
        let templated_charge = if skip_charge.iter().any(|&b| b) {
            let mut charge_value_outs = vec![0u32; netlist.charges().len()];
            let mut charge_owner = vec![(u32::MAX, u32::MAX); charge_outputs.len()];
            for (qi, spec) in nl_specs.iter().skip(n_devs).enumerate() {
                charge_value_outs[qi] = spec.value_out;
                for (j, port) in spec.ports.iter().enumerate() {
                    let global_out = derivs[port.deriv as usize].out_idx as usize;
                    if let Some(local_out) = global_out.checked_sub(charge_first_row) {
                        if local_out < charge_owner.len() {
                            charge_owner[local_out] = (qi as u32, j as u32);
                        }
                    }
                }
            }
            crate::device_template::build_hb_templated_charge(
                netlist,
                &skip_inline,
                &charge_owner,
                charge_first_row,
                &charge_value_outs,
            )
        } else {
            None
        };
        let nl_prog = HbProgram::compile(arena, &device_outputs, &input_symbols, "nonlinear")?;
        let nl_charge_prog =
            HbProgram::compile(arena, &charge_outputs, &input_symbols, "nonlinear charge")?;
        let nl_n_outs = device_outputs.len() + charge_outputs.len();

        let src_n_values = src_outputs.len();
        let value_exprs: Vec<ExprId> = src_outputs.clone();
        let mut src_partials: Vec<SrcPartial> = Vec::new();
        for (wi, &expr) in value_exprs.iter().enumerate() {
            for (param, raw) in crate::adjoint::param_partials(arena, expr, &param_symbols) {
                let out_idx = src_outputs.len() as u32;
                src_outputs.push(raw);
                src_partials.push(SrcPartial {
                    param,
                    out_idx,
                    wave: wi as u32,
                });
            }
        }
        let mut src_input_symbols: Vec<SymbolId> = param_symbols.clone();
        let mut src_inputs: Vec<HbInput> = (0..n_params as u32).map(HbInput::Param).collect();
        for &time in &time_syms {
            src_input_symbols.push(time);
            src_inputs.push(HbInput::Time);
        }
        let src_prog = HbProgram::compile(arena, &src_outputs, &src_input_symbols, "source")?;

        let templated_partials = if skip_inline.iter().any(|&b| b) || skip_charge.iter().any(|&b| b)
        {
            crate::device_template::build_templated_hb_partials(
                netlist,
                &skip_inline,
                &skip_charge,
            )
        } else {
            None
        };
        let mut partial_outputs: Vec<ExprId> = Vec::new();
        let mut cur_partials: Vec<CurPartial> = Vec::new();
        let mut q_partials: Vec<QPartial> = Vec::new();
        for (si, &(source, ports, .., reactive)) in raw_sources.iter().enumerate() {
            if templated_partials
                .as_ref()
                .is_some_and(|tp| tp.covered_sources.get(si).copied().unwrap_or(false))
            {
                continue;
            }
            let mut pairs: Vec<(SymbolId, ExprId)> = Vec::with_capacity(ports.len());
            for &(cp, cn) in ports {
                pairs.push((
                    netlist.port_symbol(pairs.len()),
                    port_voltage(netlist, cp, cn),
                ));
            }
            for (param, raw) in crate::adjoint::param_partials(arena, source, &param_symbols) {
                let substituted =
                    zym_rules::simplify_fast(arena, zym_rules::subs(arena, raw, &pairs));
                if substituted == ExprId::ZERO {
                    continue;
                }
                let out_idx = partial_outputs.len() as u32;
                partial_outputs.push(substituted);
                if reactive {
                    q_partials.push(QPartial {
                        param,
                        out_idx,
                        spec: si as u32,
                    });
                } else {
                    cur_partials.push(CurPartial {
                        param,
                        out_idx,
                        spec: si as u32,
                    });
                }
            }
        }
        let pt_prog =
            HbProgram::compile(arena, &partial_outputs, &input_symbols, "parameter partial")?;

        // -- linear algebra --------------------------------------------------
        let solver = match config.linear_solver {
            HbLinearSolver::Auto => {
                if nl_unknowns.len() * k <= AUTO_DIRECT_LIMIT {
                    HbLinearSolver::DirectSparse
                } else {
                    HbLinearSolver::Gmres
                }
            }
            other => other,
        };
        let (lu, pre, base_slots) = match solver {
            HbLinearSolver::DirectSparse => {
                let tables = LuTables::compile(&pattern)?;
                let slot_of = tables.slot_of();
                let base_slots = resolve_base_slots(&entries, &slot_of, "Jacobian")?;
                for block in &mut blocks {
                    let (row, col) = (block.row as usize * k, block.col as usize * k);
                    let mut slots = Vec::with_capacity(k * k);
                    for i in 0..k {
                        for j in 0..k {
                            let slot =
                                slot_of.get(&(row + i, col + j)).copied().ok_or_else(|| {
                                    CircuitError::Shape(
                                        "harmonic balance nonlinear block outside compiled pattern"
                                            .into(),
                                    )
                                })?;
                            slots.push(slot as u32);
                        }
                    }
                    block.slots = slots;
                }
                (Some(tables), None, base_slots)
            }
            HbLinearSolver::Gmres => {
                let mut pre_pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_hb];
                for entry in &entries {
                    pre_pattern[entry.r].insert(entry.c);
                }
                for block in &blocks {
                    let (row, col) = (block.row as usize * k, block.col as usize * k);
                    for j in 0..k {
                        pre_pattern[row + j].insert(col + j);
                    }
                    for kk in 1..=h {
                        pre_pattern[row + 2 * kk - 1].insert(col + 2 * kk);
                        pre_pattern[row + 2 * kk].insert(col + 2 * kk - 1);
                    }
                }
                let tables = LuTables::compile(&pre_pattern)?;
                let slot_of = tables.slot_of();
                let base_slots = resolve_base_slots(&entries, &slot_of, "preconditioner")?;
                for block in &mut blocks {
                    let (row, col) = (block.row as usize * k, block.col as usize * k);
                    let pick = |r: usize, c: usize| -> Result<u32, CircuitError> {
                        slot_of
                            .get(&(r, c))
                            .copied()
                            .map(|slot| slot as u32)
                            .ok_or_else(|| {
                                CircuitError::Shape(
                                    "harmonic balance preconditioner block outside compiled \
                                     pattern"
                                        .into(),
                                )
                            })
                    };
                    block.pre_diag = (0..k)
                        .map(|j| pick(row + j, col + j))
                        .collect::<Result<_, _>>()?;
                    block.pre_cs = (1..=h)
                        .map(|kk| pick(row + 2 * kk - 1, col + 2 * kk))
                        .collect::<Result<_, _>>()?;
                    block.pre_sc = (1..=h)
                        .map(|kk| pick(row + 2 * kk, col + 2 * kk - 1))
                        .collect::<Result<_, _>>()?;
                }
                (
                    None,
                    Some(Preconditioner { tables, base_slots }),
                    Vec::new(),
                )
            }
            HbLinearSolver::Auto => unreachable!("resolved above"),
        };

        let (dc, dc_param_map) = if config.dc_warm_start {
            match NonlinearDcPlan::compile(netlist) {
                Ok(dc) => {
                    let map: Option<Vec<u32>> = dc
                        .param_symbols()
                        .iter()
                        .map(|sym| param_lookup.get(&sym.0).copied())
                        .collect();
                    match map {
                        Some(map) => (Some(dc), map),
                        None => (None, Vec::new()),
                    }
                }
                Err(_) => (None, Vec::new()),
            }
        } else {
            (None, Vec::new())
        };

        Ok(Self {
            cfg: config.clone(),
            solver,
            n,
            n_nodes,
            h,
            k,
            m,
            n_hb,
            n_nl_unknowns: nl_unknowns.len(),
            omega,
            kernel,
            w,
            fft,
            fft_scalar,
            fft_avx2,
            fft_avx512,
            jit_kernel: kernel,
            lin_stamps,
            lin_stamps_t,
            lin_values,
            n_lin,
            base_slots,
            param_lin,
            mutual_lin,
            nl_nodes,
            inputs,
            nl_prog,
            nl_charge_prog,
            nl_charge_offset: charge_first_row,
            nl_n_outs,
            nl_specs,
            templated_forward,
            templated_charge,
            templated_partials,
            node_row,
            tpl_n_params: n_params,
            blocks,
            derivs,
            static_sources,
            host_waves,
            expr_waves,
            src_inputs,
            src_prog,
            src_n_values,
            src_partials,
            n_params,
            param_names,
            param_symbols,
            pt_prog,
            cur_partials,
            q_partials,
            lu,
            pre,
            dc,
            dc_param_map,
        })
    }
}

// ----------------------------------------------------------------------
// Introspection and RF metrics
// ----------------------------------------------------------------------

/// `(cos, sin)` coefficients of one harmonic of one probe in a dense spectrum.
///
/// Layout: `spectrum[(probe_idx * spectrum_len) + j]`, `j = 0` the DC value and
/// `j = 2k - 1 / 2k` the cosine / sine coefficients of harmonic `k`.
#[inline]
fn harmonic_coeffs(
    spectrum: &[f64],
    spectrum_len: usize,
    probe_idx: usize,
    harmonic: usize,
) -> (f64, f64) {
    assert!(
        spectrum_len >= 1 && spectrum_len % 2 == 1,
        "spectrum length must be 2H + 1"
    );
    assert!(
        harmonic * 2 < spectrum_len,
        "harmonic {harmonic} exceeds the {} retained harmonics",
        (spectrum_len - 1) / 2
    );
    assert!(
        (probe_idx + 1) * spectrum_len <= spectrum.len(),
        "probe {probe_idx} is outside the {}-value spectrum",
        spectrum.len()
    );
    let base = probe_idx * spectrum_len;
    if harmonic == 0 {
        (spectrum[base], 0.0)
    } else {
        (
            spectrum[base + 2 * harmonic - 1],
            spectrum[base + 2 * harmonic],
        )
    }
}

/// Magnitude and phase (radians) of harmonic `harmonic` of probe `probe_idx`.
///
/// The phasor is `V = c_k - j s_k` (the [`crate::SparseAcPlan`] convention), so
/// the phase is `atan2(-s_k, c_k)`; the DC level is reported with phase `0`.
pub fn harmonic_mag_phase(
    spectrum: &[f64],
    spectrum_len: usize,
    probe_idx: usize,
    harmonic: usize,
) -> (f64, f64) {
    let (c, s) = harmonic_coeffs(spectrum, spectrum_len, probe_idx, harmonic);
    if harmonic == 0 {
        return (c.abs(), 0.0);
    }
    (c.hypot(s), (-s).atan2(c))
}

/// Harmonic magnitude in dBm across `r_load` ohms (`P = |V|^2 / (2 R)`).
pub fn harmonic_dbm(
    spectrum: &[f64],
    spectrum_len: usize,
    probe_idx: usize,
    harmonic: usize,
    r_load: f64,
) -> f64 {
    let (magnitude, _) = harmonic_mag_phase(spectrum, spectrum_len, probe_idx, harmonic);
    10.0 * (magnitude * magnitude / (2.0 * r_load) / 1e-3).log10()
}

/// Total harmonic distortion `sqrt(sum_{k>=2} |V_k|^2) / |V_1|` of one probe.
pub fn thd(spectrum: &[f64], spectrum_len: usize, probe_idx: usize) -> f64 {
    let (c, s) = harmonic_coeffs(spectrum, spectrum_len, probe_idx, 1);
    let fundamental = c.hypot(s);
    let mut power = 0.0;
    for harmonic in 2..=(spectrum_len - 1) / 2 {
        let (c, s) = harmonic_coeffs(spectrum, spectrum_len, probe_idx, harmonic);
        power += c * c + s * s;
    }
    if fundamental == 0.0 {
        return f64::NAN;
    }
    power.sqrt() / fundamental
}

impl HarmonicBalancePlan {
    /// The configuration this plan was compiled with.
    pub fn config(&self) -> &HbConfig {
        &self.cfg
    }

    /// Number of MNA unknowns `N` (the DC / transient unknown count).
    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Real coefficients per unknown, `K = 2H + 1`.
    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    /// Retained harmonics `H`.
    pub fn num_harmonics(&self) -> usize {
        self.h
    }

    /// Time samples per period `M`.
    pub fn num_samples(&self) -> usize {
        self.m
    }

    /// Fundamental frequency in Hz.
    pub fn fundamental(&self) -> f64 {
        self.cfg.f0
    }

    /// Values per corner in a solution: `N * K`.
    pub fn solution_len(&self) -> usize {
        self.n_hb
    }

    /// MNA unknowns touched by a nonlinear port.
    pub fn nonlinear_unknowns(&self) -> usize {
        self.n_nl_unknowns
    }

    pub fn param_count(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_name(&self, index: usize) -> Option<&str> {
        self.param_names.get(index).map(String::as_str)
    }

    /// Symbol of parameter `index`.
    pub fn param_symbol(&self, index: usize) -> Option<SymbolId> {
        self.param_symbols.get(index).copied()
    }

    /// Every parameter symbol, in corner order.
    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.param_symbols
    }

    /// The resolved linear solver (`Auto` is decided at compile time).
    pub fn linear_solver(&self) -> HbLinearSolver {
        self.solver
    }

    /// Lockstep lane width `W` of the compiled backend.
    pub fn lanes(&self) -> usize {
        self.w
    }

    /// True when Newton runs the matrix-free solver.
    pub fn is_matrix_free(&self) -> bool {
        self.lu.is_none()
    }

    /// Values per corner: `spectrum_len() * unknowns()`.
    pub fn values_per_corner(&self) -> usize {
        self.n_hb
    }

    pub fn slots(&self) -> usize {
        self.lu.as_ref().map_or(0, |t| t.plan.n_slots)
    }

    pub fn fill(&self) -> usize {
        self.lu.as_ref().map_or(0, |t| t.plan.fill)
    }

    /// The compiled Jacobian `SparseLuPlan` (`DirectSparse` only).
    pub fn sparse_plan(&self) -> Option<&SparseLuPlan> {
        self.lu.as_ref().map(|t| &t.plan)
    }

    /// The compiled harmonic-block-diagonal preconditioner plan (`Gmres` only).
    pub fn preconditioner_plan(&self) -> Option<&SparseLuPlan> {
        self.pre.as_ref().map(|p| &p.tables.plan)
    }

    /// The device half of the fused forward programme.
    ///
    /// The full `[I_nl, dI_nl/dv, Q_nl, dQ_nl/dv]` layout is split across this
    /// and [`Self::charge_program`] so each fits `zym_jit`'s 16-bit SSA space;
    /// [`Self::output_count`] is their sum.
    pub fn program(&self) -> &FlatProgram {
        &self.nl_prog.program
    }

    /// The fused parameter-partial programme (`[dI_nl/dp, dQ_nl/dp]`).
    pub fn partial_program(&self) -> &FlatProgram {
        &self.pt_prog.program
    }

    /// The symbolic source programme (`[b(t), db/dp(t)]`).
    pub fn source_program(&self) -> &FlatProgram {
        &self.src_prog.program
    }

    pub fn device_count(&self) -> usize {
        self.nl_specs.iter().filter(|spec| !spec.reactive).count()
    }

    pub fn charge_count(&self) -> usize {
        self.nl_specs.iter().filter(|spec| spec.reactive).count()
    }

    /// Fused forward programme outputs (both halves).
    ///
    /// The programme is split at the charge boundary so each half fits the
    /// SSA space; `program()` is the device half and `charge_program()` the rest.
    pub fn output_count(&self) -> usize {
        self.nl_n_outs
    }

    /// Whether the nonlinear **device** rows are served by the §1.5 shape
    /// bodies instead of the fused per-device programme.
    pub fn has_templated_forward(&self) -> bool {
        self.templated_forward.is_some()
    }

    /// Whether the charge half (`Q_g/Q_d/Q_s` and `dQ/dv_j`) uses equation-signature templates.
    pub fn has_templated_charge(&self) -> bool {
        self.templated_charge.is_some()
    }

    /// `(device programme, charge programme)` instruction counts.
    #[doc(hidden)]
    pub fn forward_program_ssa(&self) -> (usize, usize) {
        (
            self.nl_prog.program.instrs.len(),
            self.nl_charge_prog.program.instrs.len(),
        )
    }

    /// The charge half of the split forward programme.
    pub fn charge_program(&self) -> &FlatProgram {
        &self.nl_charge_prog.program
    }

    /// Global row offset of [`Self::charge_program`].
    pub fn charge_program_offset(&self) -> usize {
        self.nl_charge_offset
    }

    pub fn waveform_count(&self) -> usize {
        self.host_waves.len() + self.expr_waves.len()
    }

    /// Dense nonlinear `K x K` port blocks of the Jacobian.
    pub fn nonlinear_block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Sample spacing `1 / (M f0)` in seconds.
    pub fn time_step(&self) -> f64 {
        1.0 / (self.m as f64 * self.cfg.f0)
    }

    /// Writes the `M` sample times `m / (M f0)` of one period into `out`.
    pub fn sample_times_into(&self, out: &mut [f64]) {
        let dt = self.time_step();
        for (s, slot) in out.iter_mut().enumerate().take(self.m) {
            *slot = s as f64 * dt;
        }
    }

    /// Magnitude and phase (radians) of harmonic `harmonic` of probe `probe_idx`.
    pub fn harmonic_mag_phase(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        harmonic: usize,
    ) -> (f64, f64) {
        harmonic_mag_phase(spectrum, self.k, probe_idx, harmonic)
    }

    /// Harmonic magnitude in dBm across `r_load` ohms.
    pub fn harmonic_dbm(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        harmonic: usize,
        r_load: f64,
    ) -> f64 {
        harmonic_dbm(spectrum, self.k, probe_idx, harmonic, r_load)
    }

    /// Total harmonic distortion of probe `probe_idx`.
    pub fn thd(&self, spectrum: &[f64], probe_idx: usize) -> f64 {
        thd(spectrum, self.k, probe_idx)
    }

    /// Reconstructs one period of probe `probe_idx` into `out_time` (`M` values).
    pub fn reconstruct_waveform_into(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        out_time: &mut [f64],
    ) {
        assert!(
            (probe_idx + 1) * self.k <= spectrum.len(),
            "probe {probe_idx} is outside the spectrum"
        );
        assert!(out_time.len() >= self.m, "waveform buffer is too short");
        let src = &spectrum[probe_idx * self.k..][..self.k];
        self.fft_scalar.idft_to_time(src, &mut out_time[..self.m]);
    }

    /// Writes the discrete Harmonic Balance residual `R(X; p)` of one spectrum
    /// into `out` (`N * K` values), evaluated on the exact scalar path.
    pub fn residual_into(
        &self,
        spectrum: &[f64],
        params: &[f64],
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        if spectrum.len() < self.n_hb {
            return Err(CircuitError::Shape(
                "HB spectrum buffer is too short".into(),
            ));
        }
        if params.len() < self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.n_params,
                params.len()
            )));
        }
        if out.len() < self.n_hb {
            return Err(CircuitError::Shape(
                "HB residual buffer is too short".into(),
            ));
        }
        let corner_rows = &params[..self.n_params];
        with_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            self.prepare_block(&self.fft_scalar, RealKernel::Scalar, 1, 1, corner_rows, wk)?;
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&spectrum[..self.n_hb]);
            self.residual(&self.fft_scalar, RealKernel::Scalar, 1, 1, wk)?;
            out[..self.n_hb].copy_from_slice(&wk.r.as_slice()[..self.n_hb]);
            Ok(())
        })
    }

    /// `||R(X; p)||_inf` of one spectrum.
    pub fn residual_inf_norm(&self, spectrum: &[f64], params: &[f64]) -> Result<f64, CircuitError> {
        let mut out = vec![0.0f64; self.n_hb];
        self.residual_into(spectrum, params, &mut out)?;
        Ok(out.iter().fold(0.0f64, |acc, v| acc.max(v.abs())))
    }
}

// ----------------------------------------------------------------------
// Internal accessors & zero-alloc single-corner bridges for HB-PAC / Autonomous PSS
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    #[inline]
    pub(crate) fn lin_stamps(&self) -> &[HbLinStamp] {
        &self.lin_stamps
    }

    #[inline]
    pub(crate) fn n_lin(&self) -> usize {
        self.n_lin
    }

    #[inline]
    pub(crate) fn param_lin(&self) -> &[ParamLin] {
        &self.param_lin
    }

    #[inline]
    pub(crate) fn mutual_lin(&self) -> &[HbMutual] {
        &self.mutual_lin
    }

    #[inline]
    pub(crate) fn nl_nodes(&self) -> &[u32] {
        &self.nl_nodes
    }

    #[inline]
    pub(crate) fn nl_specs(&self) -> &[NlSpec] {
        &self.nl_specs
    }

    #[inline]
    pub(crate) fn blocks(&self) -> &[HbNlBlock] {
        &self.blocks
    }

    #[inline]
    pub(crate) fn derivs(&self) -> &[HbNlDeriv] {
        &self.derivs
    }

    #[inline]
    pub(crate) fn node_row(&self) -> &[u32] {
        &self.node_row
    }

    /// Fills the per-unknown DC right-hand side (`b_dc[..self.n]`) for a single corner.
    pub(crate) fn fill_static_dc_b_into(&self, params: &[f64], b_dc: &mut [f64]) {
        b_dc[..self.n].fill(0.0);
        for source in &self.static_sources {
            let v = match source.value {
                RhsValue::Static(v) => v,
                RhsValue::Param(index) => params[index as usize],
            };
            b_dc[source.row as usize] += source.sign * v;
        }
        for wave in &self.host_waves {
            if let Waveform::Dc(v) = &wave.waveform {
                for &(row, sign) in &wave.rows {
                    b_dc[row as usize] += sign * v;
                }
            }
        }
    }

    #[inline]
    pub(crate) fn fft_scalar(&self) -> &RealFftPlan {
        &self.fft_scalar
    }

    #[inline]
    pub(crate) fn nl_n_outs(&self) -> usize {
        self.nl_n_outs
    }

    #[inline]
    pub(crate) fn has_time_varying_waveforms(&self) -> bool {
        self.host_waves
            .iter()
            .any(|w| !matches!(w.waveform, Waveform::Dc(_)))
            || !self.expr_waves.is_empty()
    }

    /// Resolves linear coefficients (`2 * n_lin`) for a single corner (`w = 1`).
    pub(crate) fn fill_lin_coeff_single(&self, params: &[f64], coeff: &mut [f64]) {
        for (i, &(value, sign)) in self.lin_values.iter().enumerate() {
            let reactive = self.lin_stamps[i].reactive;
            let v = sign * resolve_lin(value, params);
            coeff[i] = v;
            coeff[self.n_lin + i] = if reactive { -v } else { v };
        }
        for mutual in &self.mutual_lin {
            let k = resolve_lin(mutual.k, params);
            let la = resolve_lin(mutual.la, params);
            let lb = resolve_lin(mutual.lb, params);
            let m = k * (la * lb).max(0.0).sqrt();
            coeff[mutual.coeff_ab as usize] = -m;
            coeff[mutual.coeff_ba as usize] = -m;
            coeff[self.n_lin + mutual.coeff_ab as usize] = m;
            coeff[self.n_lin + mutual.coeff_ba as usize] = m;
        }
    }

    /// Evaluates DC warm start into `out_x` (`n_hb` slots, DC harmonic filled)
    /// for a single corner (`w = 1`). Returns `true` if DC converged.
    pub(crate) fn eval_dc_warm_start_single(&self, params: &[f64], out_x: &mut [f64]) -> bool {
        if self.dc.is_none() {
            return false;
        }
        with_worker(|wk| {
            self.ensure_worker(wk, 1);
            if self.n_params > 0 {
                wk.params_pad.as_mut_slice()[..self.n_params]
                    .copy_from_slice(&params[..self.n_params]);
            }
            if !self.dc_warm_start(1, wk) {
                return false;
            }
            out_x[..self.n_hb].fill(0.0);
            let x_dc = wk.x_dc.as_slice();
            for u in 0..self.n {
                out_x[u * self.k] = x_dc[u];
            }
            true
        })
    }

    /// Evaluates time-domain `vt` (`nl_nodes.len() * m`) and `tout`
    /// (`nl_n_outs * m`) at spectrum `x_spec` (`n_hb`) and `params` (`n_params`),
    /// using `w = 1` scalar layout. Zero heap allocations once warm.
    pub(crate) fn eval_time_state_with_x_into(
        &self,
        params: &[f64],
        x_spec: &[f64],
        out_vt: &mut [f64],
        out_tout: &mut [f64],
    ) -> Result<(), CircuitError> {
        let vt_len = self.nl_nodes.len() * self.m;
        let tout_len = self.nl_n_outs * self.m;
        with_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            if self.n_params > 0 {
                wk.params_pad.as_mut_slice()[..self.n_params]
                    .copy_from_slice(&params[..self.n_params]);
            }
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x_spec[..self.n_hb]);
            self.eval_time_state(&self.fft_scalar, RealKernel::Scalar, 1, 1, wk)?;
            if vt_len > 0 {
                out_vt[..vt_len].copy_from_slice(&wk.vt.as_slice()[..vt_len]);
            }
            if tout_len > 0 {
                out_tout[..tout_len].copy_from_slice(&wk.tout.as_slice()[..tout_len]);
            }
            Ok(())
        })
    }

    /// Solves one driven HB corner (`W = 1`) and captures converged `X*`,
    /// `vt`, `tout`, and `lin_coeff` for HB-PAC linearization. Zero heap
    /// allocations once thread-local scratch is warm.
    pub(crate) fn solve_single_and_capture_state(
        &self,
        params: &[f64],
        out_x: &mut [f64],
        out_vt: &mut [f64],
        out_tout: &mut [f64],
        out_lin_coeff: &mut [f64],
    ) -> Result<bool, CircuitError> {
        self.check_corners(params, 1)?;
        let vt_len = self.nl_nodes.len() * self.m;
        let tout_len = self.nl_n_outs * self.m;
        let lin_len = 2 * self.n_lin;
        with_worker(|wk| -> Result<bool, CircuitError> {
            self.ensure_worker(wk, 1);
            let (outcome, _fallbacks) = self.forward_block(
                RealKernel::Scalar,
                1,
                1,
                params,
                HbStart::DcOp,
                wk,
            )?;
            if outcome.converged & 1 == 0 {
                return Ok(false);
            }
            self.eval_time_state(&self.fft_scalar, RealKernel::Scalar, 1, 1, wk)?;
            out_x[..self.n_hb].copy_from_slice(&wk.x.as_slice()[..self.n_hb]);
            if vt_len > 0 {
                out_vt[..vt_len].copy_from_slice(&wk.vt.as_slice()[..vt_len]);
            }
            if tout_len > 0 {
                out_tout[..tout_len].copy_from_slice(&wk.tout.as_slice()[..tout_len]);
            }
            if lin_len > 0 {
                out_lin_coeff[..lin_len].copy_from_slice(&wk.lin_coeff.as_slice()[..lin_len]);
            }
            Ok(true)
        })
    }

    /// Executes 1 HB transpose solve `J_HB(X*)^T lambda = x_bar` and **adds**
    /// `-lambda^T dR_HB/dp` into `out_grad[..n_params]`. Zero heap allocations
    /// once warm.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hb_transpose_pullback_into(
        &self,
        params: &[f64],
        x_star: &[f64],
        vt: &[f64],
        tout: &[f64],
        lin_coeff: &[f64],
        x_bar: &[f64],
        out_grad: &mut [f64],
    ) -> Result<(), CircuitError> {
        if self.n_params == 0 {
            return Ok(());
        }
        let vt_len = self.nl_nodes.len() * self.m;
        let tout_len = self.nl_n_outs * self.m;
        let lin_len = 2 * self.n_lin;
        with_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            self.prepare_block(&self.fft_scalar, RealKernel::Scalar, 1, 1, params, wk)?;
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x_star[..self.n_hb]);
            if vt_len > 0 {
                wk.vt.as_mut_slice()[..vt_len].copy_from_slice(&vt[..vt_len]);
            }
            if tout_len > 0 {
                wk.tout.as_mut_slice()[..tout_len].copy_from_slice(&tout[..tout_len]);
            }
            if lin_len > 0 {
                wk.lin_coeff.as_mut_slice()[..lin_len].copy_from_slice(&lin_coeff[..lin_len]);
            }
            let mut bad = 0u32;
            if let Some(lu) = &self.lu {
                self.assemble_jacobian(&self.fft_scalar, RealKernel::Scalar, 1, wk);
                bad |= dc_simd::factor_block(
                    RealKernel::Scalar,
                    &lu.sched(),
                    &mut wk.vals.as_mut_slice()[..lu.plan.n_slots],
                    &mut wk.inv.as_mut_slice()[..self.n_hb],
                );
            } else {
                self.build_preconditioner(RealKernel::Scalar, 1, wk);
            }
            if bad != 0 {
                return Err(CircuitError::Singular);
            }
            if self.pt_prog.n_outs() > 0 {
                eval_time_prog(
                    &self.pt_prog,
                    self.jit_kernel,
                    1,
                    self.jit_kernel.width().max(1),
                    self.m,
                    self.dt(),
                    &self.inputs,
                    wk.vt.as_slice(),
                    self.n_params,
                    wk.params_pad.as_slice(),
                    1,
                    wk.pt_vars.as_mut_slice(),
                    wk.pt_outs.as_mut_slice(),
                    &wk.pt_var_ptrs,
                    &wk.pt_out_ptrs,
                    wk.ptout.as_mut_slice(),
                )?;
            }
            wk.rhs_t.as_mut_slice()[..self.n_hb].copy_from_slice(&x_bar[..self.n_hb]);
            let ok = self.solve_lambda(&self.fft_scalar, RealKernel::Scalar, 1, 1, 0, wk);
            if ok & 1 == 0 {
                return Err(CircuitError::Singular);
            }
            self.gradient_with_omega(&self.fft_scalar, RealKernel::Scalar, 1, 1, &self.omega, wk)?;
            let grad = wk.grad.as_slice();
            for p in 0..self.n_params {
                out_grad[p] += grad[p];
            }
            Ok(())
        })
    }

    /// Evaluates `-lambda^T dR_HB/dp` at an arbitrary converged `(X*, omega*)`
    /// and `lambda` (used by Autonomous PSS), writing into `out_grad[..n_params]`.
    /// Zero heap allocations once warm.
    pub(crate) fn eval_param_grad_from_lambda_into(
        &self,
        params: &[f64],
        omega: &[f64],
        x_star: &[f64],
        vt: &[f64],
        lambda: &[f64],
        out_grad: &mut [f64],
    ) -> Result<(), CircuitError> {
        if self.n_params == 0 {
            return Ok(());
        }
        let vt_len = self.nl_nodes.len() * self.m;
        with_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            wk.params_pad.as_mut_slice()[..self.n_params].copy_from_slice(&params[..self.n_params]);
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x_star[..self.n_hb]);
            if vt_len > 0 {
                wk.vt.as_mut_slice()[..vt_len].copy_from_slice(&vt[..vt_len]);
            }
            wk.lambda.as_mut_slice()[..self.n_hb].copy_from_slice(&lambda[..self.n_hb]);
            if self.pt_prog.n_outs() > 0 {
                eval_time_prog(
                    &self.pt_prog,
                    self.jit_kernel,
                    1,
                    self.jit_kernel.width().max(1),
                    self.m,
                    self.dt(),
                    &self.inputs,
                    wk.vt.as_slice(),
                    self.n_params,
                    wk.params_pad.as_slice(),
                    1,
                    wk.pt_vars.as_mut_slice(),
                    wk.pt_outs.as_mut_slice(),
                    &wk.pt_var_ptrs,
                    &wk.pt_out_ptrs,
                    wk.ptout.as_mut_slice(),
                )?;
            }
            self.gradient_with_omega(&self.fft_scalar, RealKernel::Scalar, 1, 1, omega, wk)?;
            out_grad[..self.n_params].copy_from_slice(&wk.grad.as_slice()[..self.n_params]);
            Ok(())
        })
    }

    /// Accumulates (`+=`) `+\bar{J}_\omega^T dJ_\omega/dp` for reactive parameters
    /// and nonlinear charges at converged `(X*, vt)` with `omega_unit = [0, 1, ..., H]`
    /// into `out_grad[..n_params]`. Zero heap allocations once warm.
    pub(crate) fn eval_reactive_param_grad_from_lambda_into(
        &self,
        params: &[f64],
        omega_unit: &[f64],
        x_star: &[f64],
        vt: &[f64],
        j_omega_bar: &[f64],
        out_grad: &mut [f64],
    ) -> Result<(), CircuitError> {
        if self.n_params == 0 {
            return Ok(());
        }
        let vt_len = self.nl_nodes.len() * self.m;
        with_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            wk.params_pad.as_mut_slice()[..self.n_params].copy_from_slice(&params[..self.n_params]);
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x_star[..self.n_hb]);
            if vt_len > 0 {
                wk.vt.as_mut_slice()[..vt_len].copy_from_slice(&vt[..vt_len]);
            }
            let lam = wk.lambda.as_mut_slice();
            for i in 0..self.n_hb {
                lam[i] = -j_omega_bar[i];
            }
            if self.pt_prog.n_outs() > 0 {
                eval_time_prog(
                    &self.pt_prog,
                    self.jit_kernel,
                    1,
                    self.jit_kernel.width().max(1),
                    self.m,
                    self.dt(),
                    &self.inputs,
                    wk.vt.as_slice(),
                    self.n_params,
                    wk.params_pad.as_slice(),
                    1,
                    wk.pt_vars.as_mut_slice(),
                    wk.pt_outs.as_mut_slice(),
                    &wk.pt_var_ptrs,
                    &wk.pt_out_ptrs,
                    wk.ptout.as_mut_slice(),
                )?;
            }
            self.gradient_with_omega_kind(
                &self.fft_scalar,
                RealKernel::Scalar,
                1,
                1,
                omega_unit,
                true,
                wk,
            )?;
            let grad = wk.grad.as_slice();
            for p in 0..self.n_params {
                out_grad[p] += grad[p];
            }
            Ok(())
        })
    }
}

// ----------------------------------------------------------------------
// Block runtime: preparation, residual, Jacobian, Jacobian-vector products
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    #[inline]
    fn dt(&self) -> f64 {
        1.0 / (self.m as f64 * self.cfg.f0)
    }

    #[inline]
    fn direct(&self) -> bool {
        self.lu.is_some()
    }

    /// Real FFT plan of a `w`-lane block.
    #[inline]
    fn plan_fft(&self, w: usize) -> &RealFftPlan {
        if w == self.w {
            return &self.fft;
        }
        match w {
            8 => self.fft_avx512.as_ref().unwrap_or(&self.fft),
            4 => self.fft_avx2.as_ref().unwrap_or(&self.fft),
            _ => &self.fft_scalar,
        }
    }

    /// Backend of one batch: `(kernel, fft, lanes)`.
    ///
    /// `Auto` applies the same core-utilisation rule as the C7+ DC dispatcher:
    /// a batch whose `W = 8` blocks would leave cores idle runs `W = 4`
    /// instead (64 corners is eight AVX-512 blocks for sixteen threads) while
    /// a batch that fills every core runs the widest width (1,000 corners is
    /// 125 blocks). A single corner would idle every other lane, so its linear
    /// algebra runs compact `W = 1` — the RFFT, the Toeplitz+Hankel stamps and
    /// the Markowitz LU all see one lane — while the fused JIT programme still
    /// fills the full native vector with time samples of that one corner.
    fn resolve_width(&self, n_corners: usize) -> (RealKernel, &RealFftPlan, usize) {
        if n_corners <= 1 && self.w > 1 {
            return (RealKernel::Scalar, &self.fft_scalar, 1);
        }
        // `ZYM_HB_SIMD` is a diagnostic override: keep the forced width.
        if self.cfg.simd != SimdMode::Auto || hb_env_mode() != SimdMode::Auto {
            return (self.kernel, &self.fft, self.w);
        }
        if let Some(avx2) = self.fft_avx2.as_ref() {
            let threads = zym_core::configured_num_threads().max(1);
            let idle_at_eight = n_corners.div_ceil(8) < threads;
            if n_corners < 4 || (n_corners >= 4 && idle_at_eight) {
                return (RealKernel::Avx2, avx2, 4);
            }
        }
        (self.kernel, &self.fft, self.w)
    }

    /// Sizes every scratch buffer for `w` lanes and rebuilds the JIT pointer
    /// tables. Only grows; never allocates once warm.
    fn ensure_worker(&self, wk: &mut HbWorker, w: usize) {
        let n = self.n_hb;
        let m = self.m * w;
        // The JIT programme is batched over time samples of one corner, so it
        // always runs at the native width whatever the linear-algebra width is.
        let vw = self.jit_kernel.width().max(1);
        let n_slots = self.lu.as_ref().map_or(1, |t| t.plan.n_slots);
        let pre_slots = self.pre.as_ref().map_or(1, |p| p.tables.plan.n_slots);
        let restart = GMRES_RESTART;
        let n_nl_outs = self.nl_n_outs.max(1);
        let n_pt_outs = self.pt_prog.n_outs().max(1);
        let n_src_outs = (self.src_n_values + self.src_partials.len()).max(1);
        let n_specs = self.nl_specs.len().max(1);
        let n_params = self.n_params.max(1);
        let n_inputs = self.inputs.len().max(1);
        let n_src_inputs = self.src_inputs.len().max(1);
        wk.x.ensure(n * w);
        wk.x_save.ensure(n * w);
        wk.x_prev.ensure(n * w);
        wk.x_bak.ensure(n * w);
        wk.r.ensure(n * w);
        wk.dx.ensure(n * w);
        wk.lambda.ensure(n * w);
        wk.rhs_t.ensure(n * w);
        wk.grad.ensure(n_params * w);
        wk.vals.ensure(n_slots * w);
        wk.rhs.ensure(n * w);
        wk.x_perm.ensure(n * w);
        wk.inv.ensure(n * w);
        wk.tmp.ensure(n * w);
        wk.template.ensure(n_slots * w);
        wk.pre_vals.ensure(pre_slots * w);
        wk.pre_rhs.ensure(n * w);
        wk.pre_xperm.ensure(n * w);
        wk.pre_inv.ensure(n * w);
        wk.pre_template.ensure(pre_slots * w);
        wk.b_hat.ensure(n * w);
        wk.b_dc.ensure(n * w);
        wk.b_ac.ensure(n * w);
        wk.lin_coeff.ensure(2 * self.n_lin.max(1) * w);
        wk.params_pad.ensure(n_params * w);
        wk.corner_rows.ensure(n_params * w);
        wk.x_dc.ensure(n * w);
        wk.vt.ensure(self.nl_nodes.len().max(1) * m);
        wk.dvt.ensure(self.nl_nodes.len().max(1) * m);
        wk.tout.ensure(n_nl_outs * m);
        wk.ptout.ensure(n_pt_outs * m);
        wk.stout.ensure(n_src_outs * m);
        wk.zero.ensure(m);
        wk.sample.ensure(m);
        wk.sample2.ensure(m);
        wk.spec.ensure(self.k * w);
        wk.spec2.ensure(self.k * w);
        wk.g0.ensure(w);
        wk.gc.ensure((2 * self.h + 1) * w);
        wk.gs.ensure((2 * self.h + 1) * w);
        wk.w_nl.ensure(n_specs * m);
        wk.jit_vars.ensure(n_inputs * vw);
        wk.jit_outs.ensure(n_nl_outs * vw);
        wk.src_vars.ensure(n_src_inputs * vw);
        wk.src_outs.ensure(n_src_outs * vw);
        wk.pt_vars.ensure(n_inputs * vw);
        wk.pt_outs.ensure(n_pt_outs * vw);
        wk.gm_v.ensure((restart + 1) * n * w);
        wk.gm_h.ensure((restart + 1) * restart * w);
        wk.gm_cs.ensure(restart * w);
        wk.gm_sn.ensure(restart * w);
        wk.gm_g.ensure((restart + 1) * w);
        wk.gm_y.ensure(restart * w);
        wk.gm_z.ensure(n * w);
        wk.gm_w.ensure(n * w);
        wk.gm_r.ensure(n * w);
        wk.gm_u.ensure(n * w);
        wk.la.ensure(16);
        wk.lb.ensure(16);
        wk.dstep.ensure(self.nl_nodes.len().max(1) * m);
        let lanes = w.max(8);
        wk.dc_iters.resize(lanes, 0);
        wk.dc_res.resize(lanes, 0.0);
        wk.dc_conv.resize(lanes, false);
        let base = wk.jit_vars.as_mut_slice().as_ptr();
        set_ptrs(&mut wk.var_ptrs, base, n_inputs, vw);
        let base = wk.jit_outs.as_mut_slice().as_mut_ptr();
        set_out_ptrs(&mut wk.out_ptrs, base, n_nl_outs, vw);
        set_out_ptrs(&mut wk.dev_out_ptrs, base, self.nl_prog.n_outs(), vw);
        set_out_ptrs(&mut wk.q_out_ptrs, base, self.nl_charge_prog.n_outs(), vw);
        let base = wk.src_vars.as_mut_slice().as_ptr();
        set_ptrs(&mut wk.src_var_ptrs, base, n_src_inputs, vw);
        let base = wk.src_outs.as_mut_slice().as_mut_ptr();
        set_out_ptrs(&mut wk.src_out_ptrs, base, n_src_outs, vw);
        let base = wk.pt_vars.as_mut_slice().as_ptr();
        set_ptrs(&mut wk.pt_var_ptrs, base, n_inputs, vw);
        let base = wk.pt_outs.as_mut_slice().as_mut_ptr();
        set_out_ptrs(&mut wk.pt_out_ptrs, base, n_pt_outs, vw);
    }

    /// `template = sum factor * lin_coeff[coeff_idx]` over the base slots.
    fn fill_template(
        coeff: &[f64],
        slots: &[BaseSlot],
        template: &mut [f64],
        len: usize,
        w: usize,
    ) {
        template[..len].fill(0.0);
        for slot in slots {
            let src = slot.coeff_idx as usize * w;
            let dst = slot.slot as usize * w;
            for lane in 0..w {
                template[dst + lane] += slot.factor * coeff[src + lane];
            }
        }
    }

    /// Per-corner parameters, linear coefficients, Jacobian templates and the
    /// periodic source spectrum of one block. Runs once per block.
    fn prepare_block(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        let n_params = self.n_params;
        {
            let pad = wk.params_pad.as_mut_slice();
            for lane in 0..w {
                let src = lane.min(real - 1) * n_params;
                let dst = lane * n_params;
                pad[dst..dst + n_params].copy_from_slice(&corner_rows[src..src + n_params]);
            }
        }
        {
            let coeff = wk.lin_coeff.as_mut_slice();
            let pad = wk.params_pad.as_slice();
            for (i, &(value, sign)) in self.lin_values.iter().enumerate() {
                let reactive = self.lin_stamps[i].reactive;
                for lane in 0..w {
                    let row = &pad[lane * n_params..(lane + 1) * n_params];
                    let v = sign * resolve_lin(value, row);
                    coeff[i * w + lane] = v;
                    coeff[(self.n_lin + i) * w + lane] = if reactive { -v } else { v };
                }
            }
            for mutual in &self.mutual_lin {
                for lane in 0..w {
                    let row = &pad[lane * n_params..(lane + 1) * n_params];
                    let k = resolve_lin(mutual.k, row);
                    let la = resolve_lin(mutual.la, row);
                    let lb = resolve_lin(mutual.lb, row);
                    let m = k * (la * lb).max(0.0).sqrt();
                    // Forward entry `-j omega M`, transposed entry `+j omega M`
                    // in the same even/odd convention as the self inductor.
                    coeff[mutual.coeff_ab as usize * w + lane] = -m;
                    coeff[mutual.coeff_ba as usize * w + lane] = -m;
                    coeff[(self.n_lin + mutual.coeff_ab as usize) * w + lane] = m;
                    coeff[(self.n_lin + mutual.coeff_ba as usize) * w + lane] = m;
                }
            }
        }
        if let Some(lu) = &self.lu {
            Self::fill_template(
                wk.lin_coeff.as_slice(),
                &self.base_slots,
                &mut wk.template.as_mut_slice()[..lu.plan.n_slots * w],
                lu.plan.n_slots * w,
                w,
            );
        }
        if let Some(pre) = &self.pre {
            Self::fill_template(
                wk.lin_coeff.as_slice(),
                &pre.base_slots,
                &mut wk.pre_template.as_mut_slice()[..pre.tables.plan.n_slots * w],
                pre.tables.plan.n_slots * w,
                w,
            );
        }
        self.build_source_spectrum(fft, kernel, w, real, wk)
    }

    /// Samples every source on the `M` time grid and transforms it into `b_hat`.
    fn build_source_spectrum(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        let (k, m, n_params) = (self.k, self.m, self.n_params);
        let dt = self.dt();
        {
            let b = wk.b_hat.as_mut_slice();
            b[..self.n_hb * w].fill(0.0);
            let pad = wk.params_pad.as_slice();
            for source in &self.static_sources {
                let base = source.row as usize * k * w;
                for lane in 0..w {
                    let v = match source.value {
                        RhsValue::Static(v) => v,
                        RhsValue::Param(index) => pad[lane * n_params + index as usize],
                    };
                    b[base + lane] += source.sign * v;
                }
            }
        }
        for wave in &self.host_waves {
            if let Waveform::Dc(v) = &wave.waveform {
                // A pure DC source stamps directly into harmonic 0 (0 FFTs).
                let b = wk.b_hat.as_mut_slice();
                for &(row, sign) in &wave.rows {
                    let base = row as usize * k * w;
                    for lane in 0..w {
                        b[base + lane] += sign * v;
                    }
                }
                continue;
            }
            {
                let time = wk.sample.as_mut_slice();
                for s in 0..m {
                    let value = wave.waveform.eval(s as f64 * dt);
                    for lane in 0..w {
                        time[s * w + lane] = value;
                    }
                }
                let spec = wk.spec.as_mut_slice();
                fft.dft_from_time(&time[..m * w], &mut spec[..k * w]);
            }
            let b = wk.b_hat.as_mut_slice();
            let spec = wk.spec.as_slice();
            for &(row, sign) in &wave.rows {
                let base = row as usize * k * w;
                for i in 0..k * w {
                    b[base + i] += sign * spec[i];
                }
            }
        }
        if self.expr_waves.is_empty() {
            return Ok(());
        }
        self.eval_sources(kernel, w, real, wk)?;
        for wave in &self.expr_waves {
            {
                let stout = wk.stout.as_slice();
                let src = &stout[wave.value_out as usize * m * w..][..m * w];
                let spec = wk.spec.as_mut_slice();
                fft.dft_from_time(src, &mut spec[..k * w]);
            }
            let b = wk.b_hat.as_mut_slice();
            let spec = wk.spec.as_slice();
            for &(row, sign) in &wave.rows {
                let base = row as usize * k * w;
                for i in 0..k * w {
                    b[base + i] += sign * spec[i];
                }
            }
        }
        Ok(())
    }

    /// Evaluates the symbolic source programme over one period per corner into
    /// `stout = [value / partial][sample][W]`.
    fn eval_sources(
        &self,
        _kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        eval_time_prog(
            &self.src_prog,
            self.jit_kernel,
            w,
            self.jit_kernel.width().max(1),
            self.m,
            self.dt(),
            &self.src_inputs,
            &[],
            self.n_params,
            &wk.params_pad.as_slice(),
            real,
            &mut wk.src_vars.as_mut_slice()[..],
            &mut wk.src_outs.as_mut_slice()[..],
            &wk.src_var_ptrs,
            &wk.src_out_ptrs,
            &mut wk.stout.as_mut_slice()[..],
        )
    }

    /// Solves the DC operating point of every lane for the warm start.
    fn dc_warm_start(&self, real: usize, wk: &mut HbWorker) -> bool {
        let Some(dc) = &self.dc else {
            return false;
        };
        let ndc = self.dc_param_map.len();
        debug_assert_eq!(ndc, dc.param_count());
        let n_params = self.n_params;
        {
            let rows = wk.corner_rows.as_mut_slice();
            let pad = wk.params_pad.as_slice();
            for lane in 0..real {
                for (p, &q) in self.dc_param_map.iter().enumerate() {
                    rows[lane * ndc + p] = pad[lane * n_params + q as usize];
                }
            }
        }
        wk.dc_conv[..real].fill(false);
        let n = self.n;
        let trace = hb_trace_start();
        // Serial on purpose: this runs inside a lockstep block task, and the
        // worker pool is not reentrant.
        let ok = dc.solve_batch_into_with_status_serial(
            &wk.corner_rows.as_slice()[..real * ndc],
            real,
            None,
            &mut wk.x_dc.as_mut_slice()[..real * n],
            &mut wk.dc_iters[..real],
            &mut wk.dc_res[..real],
            &mut wk.dc_conv[..real],
            &DcSolveConfig::default(),
            self.cfg.simd,
        );
        hb_trace_add(&TR_DC, trace);
        match ok {
            Ok(_) => wk.dc_conv[..real].iter().all(|&c| c),
            Err(_) => false,
        }
    }

    /// Initializes the block spectrum from `start` and pads the unused lanes.
    fn init_x(&self, real: usize, w: usize, start: HbStart, wk: &mut HbWorker) {
        let (k, n) = (self.k, self.n);
        if start != HbStart::Warm {
            let x = wk.x.as_mut_slice();
            x[..self.n_hb * w].fill(0.0);
            if start == HbStart::DcOp {
                let xdc = wk.x_dc.as_slice();
                for lane in 0..real {
                    if !wk.dc_conv[lane] {
                        continue;
                    }
                    for u in 0..n {
                        x[u * k * w + lane] = xdc[lane * n + u];
                    }
                }
            }
        }
        let x = wk.x.as_mut_slice();
        for i in 0..self.n_hb {
            let src = i * w + real - 1;
            for lane in real..w {
                x[i * w + lane] = x[src];
            }
        }
    }

    /// Time-domain voltages of the nonlinear control nodes and the fused
    /// programme outputs at the current spectrum.
    fn eval_time_state(
        &self,
        fft: &RealFftPlan,
        _kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        {
            let x = wk.x.as_slice();
            let trace = hb_trace_start();
            for (i, &unknown) in self.nl_nodes.iter().enumerate() {
                let src = &x[unknown as usize * self.k * w..][..self.k * w];
                let dst = &mut wk.vt.as_mut_slice()[i * self.m * w..][..self.m * w];
                fft.idft_to_time(src, dst);
            }
            hb_trace_add(&TR_FFT, trace);
        }
        let trace = hb_trace_start();
        // Device half: writes `tout[0 .. dev_outs*m*w]`.
        let dev_outs = self.nl_prog.n_outs();
        let result = eval_time_prog(
            &self.nl_prog,
            self.jit_kernel,
            w,
            self.jit_kernel.width().max(1),
            self.m,
            self.dt(),
            &self.inputs,
            &wk.vt.as_slice(),
            self.n_params,
            &wk.params_pad.as_slice(),
            real,
            &mut wk.jit_vars.as_mut_slice()[..],
            &mut wk.jit_outs.as_mut_slice()[..],
            &wk.var_ptrs,
            &wk.dev_out_ptrs,
            &mut wk.tout.as_mut_slice()[..],
        );
        // Charge half: reads/writes the *low* `jit_outs` columns (it is its own
        // programme) and scatters into `tout` starting at its global row
        // offset, which is what keeps `nl.value_out` indexing valid.
        let result = result.and_then(|()| {
            if self.nl_charge_prog.n_outs() == 0 {
                return Ok(());
            }
            let shift = self.nl_charge_offset * self.m * w;
            let tout = wk.tout.as_mut_slice();
            if shift >= tout.len() {
                return Ok(());
            }
            eval_time_prog(
                &self.nl_charge_prog,
                self.jit_kernel,
                w,
                self.jit_kernel.width().max(1),
                self.m,
                self.dt(),
                &self.inputs,
                &wk.vt.as_slice(),
                self.n_params,
                &wk.params_pad.as_slice(),
                real,
                &mut wk.jit_vars.as_mut_slice()[..],
                &mut wk.jit_outs.as_mut_slice()[..],
                &wk.var_ptrs,
                &wk.q_out_ptrs,
                &mut wk.tout.as_mut_slice()[shift..],
            )
        });
        let _ = dev_outs;
        let result = result.and_then(|()| {
            if self.templated_forward.is_none() && self.templated_charge.is_none() {
                return Ok(());
            }
            // The shape bodies write the templated devices' `I_d` / `dI/dv_j`
            // and intrinsic `Q` / `dQ/dv_j` rows, whose dense slots are
            // placeholders in `nl_prog` and `nl_charge_prog`.
            HB_TPL_FWD.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let tout = wk.tout.as_mut_slice();
                if let Some(tpl) = &self.templated_forward {
                    for lane in 0..real {
                        crate::device_template::eval_forward_rows_sampled(
                            tpl,
                            &self.node_row,
                            wk.vt.as_slice(),
                            self.m,
                            w,
                            lane,
                            wk.params_pad.as_slice(),
                            self.tpl_n_params,
                            &mut scratch,
                            tout,
                        )?;
                    }
                }
                if let Some(tpl_q) = &self.templated_charge {
                    for lane in 0..real {
                        crate::device_template::eval_hb_charge_rows_sampled(
                            tpl_q,
                            &self.node_row,
                            wk.vt.as_slice(),
                            self.m,
                            w,
                            lane,
                            wk.params_pad.as_slice(),
                            self.tpl_n_params,
                            &mut scratch,
                            tout,
                        )?;
                    }
                }
                Ok::<(), CircuitError>(())
            })
        });
        hb_trace_add(&TR_PROG, trace);
        result
    }

    /// Discrete Harmonic Balance residual `R(X; p)` of the current spectrum.
    fn residual(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        let (k, m) = (self.k, self.m);
        {
            let r = wk.r.as_mut_slice();
            let x = wk.x.as_slice();
            let coeff = wk.lin_coeff.as_slice();
            r[..self.n_hb * w].fill(0.0);
            let trace = hb_trace_start();
            hb_linear_residual(kernel, w, k, &self.lin_stamps, coeff, &self.omega, x, r);
            hb_trace_add(&TR_LIN, trace);
        }
        if !self.nl_specs.is_empty() {
            self.eval_time_state(fft, kernel, w, real, wk)?;
            for nl in &self.nl_specs {
                {
                    let tout = wk.tout.as_slice();
                    let src = &tout[nl.value_out as usize * m * w..][..m * w];
                    let spec = wk.spec.as_mut_slice();
                    let trace = hb_trace_start();
                    fft.dft_from_time(src, &mut spec[..k * w]);
                    hb_trace_add(&TR_FFT, trace);
                }
                stamp_spectrum(
                    k,
                    w,
                    &self.omega,
                    &mut wk.r.as_mut_slice()[..self.n_hb * w],
                    &nl.rows,
                    &wk.spec.as_slice()[..k * w],
                    nl.reactive,
                );
            }
        }
        {
            let r = wk.r.as_mut_slice();
            let b = wk.b_hat.as_slice();
            for i in 0..self.n_hb * w {
                r[i] -= b[i];
            }
        }
        Ok(())
    }

    /// Stamps the exact Harmonic Balance Jacobian into the compiled LU slots:
    /// the linear template plus one Toeplitz + Hankel block per nonlinear
    /// derivative (one real FFT per derivative).
    fn assemble_jacobian(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        wk: &mut HbWorker,
    ) {
        let Some(lu) = &self.lu else {
            return;
        };
        let n_slots = lu.plan.n_slots * w;
        {
            let vals = wk.vals.as_mut_slice();
            let template = wk.template.as_slice();
            vals[..n_slots].copy_from_slice(&template[..n_slots]);
        }
        let m = self.m;
        let spectrum = (2 * self.h + 1) * w;
        for deriv in &self.derivs {
            let trace = hb_trace_start();
            {
                let tout = wk.tout.as_slice();
                let src = &tout[deriv.out_idx as usize * m * w..][..m * w];
                let g0 = &mut wk.g0.as_mut_slice()[..w];
                let gc = &mut wk.gc.as_mut_slice()[..spectrum];
                let gs = &mut wk.gs.as_mut_slice()[..spectrum];
                fft.dft_for_conversion(src, g0, gc, gs);
            }
            hb_trace_add(&TR_FFT, trace);
            let trace = hb_trace_start();
            hb_stamp_conversion(
                kernel,
                w,
                self.h,
                &wk.g0.as_slice()[..w],
                &wk.gc.as_slice()[..spectrum],
                &wk.gs.as_slice()[..spectrum],
                &self.omega,
                &self.blocks,
                &deriv.targets,
                deriv.reactive,
                &mut wk.vals.as_mut_slice()[..n_slots],
            );
            hb_trace_add(&TR_STAMP, trace);
        }
    }

    /// `acc[lane] += sign * mean(g)` over the time samples.
    fn accum_mean(acc: &mut [f64], values: &[f64], sign: f64, m: usize, w: usize) {
        let mut sum = [0.0f64; 8];
        for s in 0..m {
            for lane in 0..w {
                sum[lane] += values[s * w + lane];
            }
        }
        let inv = sign / m as f64;
        for lane in 0..w {
            acc[lane] += inv * sum[lane];
        }
    }

    /// Factors the harmonic-block-diagonal preconditioner from the DC averages
    /// of the current nonlinear derivatives (no FFTs).
    fn build_preconditioner(&self, kernel: RealKernel, w: usize, wk: &mut HbWorker) -> u32 {
        let Some(pre) = &self.pre else {
            return 0;
        };
        let n_slots = pre.tables.plan.n_slots * w;
        {
            let vals = wk.pre_vals.as_mut_slice();
            let template = wk.pre_template.as_slice();
            vals[..n_slots].copy_from_slice(&template[..n_slots]);
        }
        let m = self.m;
        {
            let (la, lb) = (
                &mut wk.la.as_mut_slice()[..16],
                &mut wk.lb.as_mut_slice()[..16],
            );
            for block in &self.blocks {
                la.fill(0.0);
                lb.fill(0.0);
                let tout = wk.tout.as_slice();
                for &(di, sign) in &block.cur_targets {
                    let out = self.derivs[di as usize].out_idx as usize * m * w;
                    Self::accum_mean(la, &tout[out..out + m * w], sign, m, w);
                }
                for &(di, sign) in &block.q_targets {
                    let out = self.derivs[di as usize].out_idx as usize * m * w;
                    Self::accum_mean(lb, &tout[out..out + m * w], sign, m, w);
                }
                let vals = wk.pre_vals.as_mut_slice();
                for &slot in &block.pre_diag {
                    let base = slot as usize * w;
                    for lane in 0..w {
                        vals[base + lane] += la[lane];
                    }
                }
                for kk in 1..=self.h {
                    let wk_ = self.omega[kk];
                    let cs = block.pre_cs[kk - 1] as usize * w;
                    let sc = block.pre_sc[kk - 1] as usize * w;
                    for lane in 0..w {
                        vals[cs + lane] += wk_ * lb[lane];
                        vals[sc + lane] -= wk_ * lb[lane];
                    }
                }
            }
        }
        dc_simd::factor_block(
            kernel,
            &pre.tables.sched(),
            &mut wk.pre_vals.as_mut_slice()[..n_slots],
            &mut wk.pre_inv.as_mut_slice()[..self.n_hb * w],
        )
    }

    /// Applies the preconditioner (or its transpose) on the current factorisation.
    #[allow(clippy::too_many_arguments)]
    fn pre_apply(
        &self,
        kernel: RealKernel,
        w: usize,
        transpose: bool,
        y: &[f64],
        x: &mut [f64],
        vals: &[f64],
        inv: &[f64],
        rhs: &mut [f64],
        x_perm: &mut [f64],
    ) {
        let pre = self.pre.as_ref().expect("harmonic balance preconditioner");
        let sched = pre.tables.sched();
        let n = self.n_hb * w;
        // `vals` is slot-major and holds every factor slot; only the vectors
        // are `n` long.
        let n_vals = pre.tables.plan.n_slots * w;
        if transpose {
            dc_simd::lu_solve_transpose_block(
                kernel,
                &sched,
                &vals[..n_vals],
                &inv[..n],
                &y[..n],
                &mut x[..n],
                &mut rhs[..n],
                w,
            );
            return;
        }
        for (i, &row) in pre.tables.plan.row_perm.iter().enumerate() {
            for lane in 0..w {
                rhs[i * w + lane] = y[row * w + lane];
            }
        }
        hb_solve_factored(
            kernel,
            &sched,
            &vals[..n_vals],
            &inv[..n],
            &mut rhs[..n],
            &mut x_perm[..n],
            w,
        );
        for (i, &col) in pre.tables.plan.col_perm.iter().enumerate() {
            for lane in 0..w {
                x[col * w + lane] = x_perm[i * w + lane];
            }
        }
    }

    /// Time-domain adjoint weights `w = D^T (Omega^T lambda_row)` of every
    /// nonlinear current / charge output, written to `w_nl[spec][sample][W]`.
    fn adjoint_time_weights(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        omega: &[f64],
        lambda: &[f64],
        time: &mut TimeCtx<'_>,
    ) {
        let (k, m) = (self.k, self.m);
        for (si, nl) in self.nl_specs.iter().enumerate() {
            {
                let spec2 = time.spec2.as_mut_slice();
                spec2[..k * w].fill(0.0);
                for &(row, sign) in &nl.rows {
                    let base = row as usize * k * w;
                    for i in 0..k * w {
                        spec2[i] += sign * lambda[base + i];
                    }
                }
            }
            if nl.reactive {
                // `Omega^T = -Omega`.
                hb_rotate_transpose(
                    kernel,
                    w,
                    self.h,
                    omega,
                    &time.spec2.as_slice()[..k * w],
                    &mut time.spec.as_mut_slice()[..k * w],
                );
            } else {
                time.spec.as_mut_slice()[..k * w].copy_from_slice(&time.spec2.as_slice()[..k * w]);
            }
            let dst = &mut time.w_nl.as_mut_slice()[si * m * w..][..m * w];
            fft.dft_transpose_to_time(&time.spec.as_slice()[..k * w], dst);
        }
    }

    /// Exact Jacobian-vector product `y = J x` (or `y = J^T x`) on the dense
    /// spectrum layout. The nonlinear derivative cache `tout` must belong to
    /// the linearisation point.
    #[allow(clippy::too_many_arguments)]
    fn jvp(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        transpose: bool,
        x: &[f64],
        y: &mut [f64],
        time: &mut TimeCtx<'_>,
        lin_coeff: &[f64],
    ) {
        let (k, m) = (self.k, self.m);
        y[..self.n_hb * w].fill(0.0);
        // The transposed stamps already index the second half of `lin_coeff`.
        if transpose {
            hb_linear_residual(
                kernel,
                w,
                k,
                &self.lin_stamps_t,
                lin_coeff,
                &self.omega,
                x,
                y,
            );
        } else {
            hb_linear_residual(
                kernel,
                w,
                k,
                &self.lin_stamps,
                &lin_coeff[..self.n_lin * w],
                &self.omega,
                x,
                y,
            );
        }
        if self.nl_specs.is_empty() {
            return;
        }
        if !transpose {
            {
                let dvt = time.dvt.as_mut_slice();
                for (i, &unknown) in self.nl_nodes.iter().enumerate() {
                    let src = &x[unknown as usize * k * w..][..k * w];
                    let dst = &mut dvt[i * m * w..][..m * w];
                    fft.idft_to_time(src, dst);
                }
            }
            for nl in &self.nl_specs {
                {
                    let sample = time.sample.as_mut_slice();
                    sample[..m * w].fill(0.0);
                }
                let dvt = time.dvt.as_slice();
                for port in &nl.ports {
                    let out = self.derivs[port.deriv as usize].out_idx as usize * m * w;
                    let g = &time.tout.as_slice()[out..out + m * w];
                    let va = port.cp_row.map_or(&time.zero.as_slice()[..m * w], |r| {
                        &dvt[r as usize * m * w..][..m * w]
                    });
                    match port.cn_row {
                        Some(r) => hb_mac_samples(
                            kernel,
                            w,
                            m,
                            time.sample.as_mut_slice(),
                            g,
                            va,
                            Some(&dvt[r as usize * m * w..][..m * w]),
                        ),
                        None => {
                            hb_mac_samples(kernel, w, m, time.sample.as_mut_slice(), g, va, None)
                        }
                    }
                }
                {
                    let sample = time.sample.as_slice();
                    let spec = time.spec.as_mut_slice();
                    fft.dft_from_time(&sample[..m * w], &mut spec[..k * w]);
                }
                stamp_spectrum(
                    k,
                    w,
                    &self.omega,
                    y,
                    &nl.rows,
                    &time.spec.as_slice()[..k * w],
                    nl.reactive,
                );
            }
        } else {
            self.adjoint_time_weights(fft, kernel, w, &self.omega, x, time);
            for (si, nl) in self.nl_specs.iter().enumerate() {
                for port in &nl.ports {
                    let out = self.derivs[port.deriv as usize].out_idx as usize * m * w;
                    {
                        let g = &time.tout.as_slice()[out..out + m * w];
                        let weights = &time.w_nl.as_slice()[si * m * w..][..m * w];
                        let product = &mut time.sample2.as_mut_slice()[..m * w];
                        for i in 0..m * w {
                            product[i] = g[i] * weights[i];
                        }
                    }
                    {
                        let product = time.sample2.as_slice();
                        let spec = time.spec.as_mut_slice();
                        fft.dft_from_time(&product[..m * w], &mut spec[..k * w]);
                        // The column map is `E^T diag(g) D^T`, and
                        // `E^T = D diag(M, M/2, ..., M/2)`: drop the analysis
                        // weights (exact: `M` is a power of two).
                        let half = m / 2;
                        for lane in 0..w {
                            spec[lane] *= m as f64;
                        }
                        for i in w..k * w {
                            spec[i] *= half as f64;
                        }
                    }
                    let spec = &time.spec.as_slice()[..k * w];
                    for (unknown, sign) in [(port.cp_unk, 1.0), (port.cn_unk, -1.0)] {
                        let Some(unknown) = unknown else {
                            continue;
                        };
                        let base = unknown as usize * k * w;
                        for i in 0..k * w {
                            y[base + i] += sign * spec[i];
                        }
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------
// Newton iteration: GMRES, lockstep Newton, continuation
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    /// Restarted right-preconditioned GMRES on the exact Jacobian (or its
    /// transpose). `gm_r` holds the right-hand side on entry and `gm_u`
    /// receives the solution. Returns the lane mask that reached `gmres_tol`.
    ///
    /// All `W` lanes run their own Krylov space in lockstep. A lane that
    /// reaches the tolerance is frozen by turning its later Arnoldi columns
    /// into identity columns, which leaves its least-squares solution and its
    /// (zero) estimated residual unchanged. Zero heap allocation.
    fn gmres(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        transpose: bool,
        wk: &mut HbWorker,
    ) -> u32 {
        let n = self.n_hb;
        let restart = GMRES_RESTART;
        let tol = self.cfg.gmres_tol;
        let max_iters = self.cfg.gmres_max_iters;
        let full = lane_mask(real);
        let HbWorker {
            lin_coeff,
            gm_v,
            gm_h,
            gm_cs,
            gm_sn,
            gm_g,
            gm_y,
            gm_z,
            gm_w,
            gm_r,
            gm_u,
            la,
            lb,
            dvt,
            tout,
            sample,
            sample2,
            spec,
            spec2,
            w_nl,
            zero,
            pre_vals,
            pre_inv,
            pre_rhs,
            pre_xperm,
            ..
        } = wk;
        let nv = n * w;
        let x = gm_u.as_mut_slice();
        let r = gm_r.as_mut_slice();
        let mut time = TimeCtx {
            dvt,
            sample,
            sample2,
            spec,
            spec2,
            w_nl,
            tout,
            zero,
        };
        let coeff = lin_coeff.as_slice();
        let la = la.as_mut_slice();
        let lb = lb.as_mut_slice();
        x[..nv].fill(0.0);
        let bnorm = lane_sqrt(hb_dot_lane(kernel, w, n, &r[..nv], &r[..nv]));
        let mut converged: u32 = 0;
        for lane in 0..real {
            if bnorm[lane] == 0.0 {
                converged |= 1 << lane;
            }
        }
        if converged & full == full {
            return full;
        }
        let mut total = 0usize;
        loop {
            let beta = lane_sqrt(hb_dot_lane(kernel, w, n, &r[..nv], &r[..nv]));
            for lane in 0..w {
                la[lane] = if beta[lane] > 0.0 {
                    1.0 / beta[lane]
                } else {
                    0.0
                };
            }
            let v = gm_v.as_mut_slice();
            hb_scale_lane(kernel, w, n, &la[..w], &r[..nv], &mut v[..nv]);
            let g = gm_g.as_mut_slice();
            g[..(restart + 1) * w].fill(0.0);
            for lane in 0..w {
                g[lane] = beta[lane];
            }
            let h = gm_h.as_mut_slice();
            let cs = gm_cs.as_mut_slice();
            let sn = gm_sn.as_mut_slice();
            let mut inner = converged;
            let mut cols = restart;
            for j in 0..restart {
                cols = j + 1;
                total += 1;
                // z = P^-1 v_j
                self.pre_apply(
                    kernel,
                    w,
                    transpose,
                    &v[j * nv..(j + 1) * nv],
                    gm_z.as_mut_slice(),
                    pre_vals.as_slice(),
                    pre_inv.as_slice(),
                    pre_rhs.as_mut_slice(),
                    pre_xperm.as_mut_slice(),
                );
                // w = A z
                let wtmp = gm_w.as_mut_slice();
                self.jvp(
                    fft,
                    kernel,
                    w,
                    transpose,
                    &gm_z.as_slice()[..nv],
                    &mut wtmp[..nv],
                    &mut time,
                    coeff,
                );
                // Modified Gram-Schmidt against the basis.
                for i in 0..=j {
                    let hij = hb_dot_lane(kernel, w, n, &wtmp[..nv], &v[i * nv..(i + 1) * nv]);
                    la[..w].copy_from_slice(&hij[..w]);
                    h[(i * restart + j) * w..(i * restart + j) * w + w].copy_from_slice(&hij[..w]);
                    hb_axpy_lane(
                        kernel,
                        w,
                        n,
                        &la[..w],
                        &v[i * nv..(i + 1) * nv],
                        &mut wtmp[..nv],
                    );
                }
                let mut hip = lane_sqrt(hb_dot_lane(kernel, w, n, &wtmp[..nv], &wtmp[..nv]));
                // Frozen lanes: identity column, zero next basis vector.
                for lane in 0..w {
                    if inner & (1 << lane) != 0 {
                        for i in 0..j {
                            h[(i * restart + j) * w + lane] = 0.0;
                        }
                        h[(j * restart + j) * w + lane] = 1.0;
                        hip[lane] = 0.0;
                    }
                }
                h[((j + 1) * restart + j) * w..((j + 1) * restart + j) * w + w]
                    .copy_from_slice(&hip[..w]);
                for lane in 0..w {
                    la[lane] = if hip[lane] > 0.0 {
                        1.0 / hip[lane]
                    } else {
                        0.0
                    };
                }
                hb_scale_lane(
                    kernel,
                    w,
                    n,
                    &la[..w],
                    &wtmp[..nv],
                    &mut v[(j + 1) * nv..(j + 2) * nv],
                );
                // Givens rotations and the residual estimate, per lane.
                for lane in 0..w {
                    let bit = 1u32 << lane;
                    if inner & bit != 0 {
                        cs[j * w + lane] = 1.0;
                        sn[j * w + lane] = 0.0;
                        g[(j + 1) * w + lane] = 0.0;
                        continue;
                    }
                    for i in 0..j {
                        let hi = (i * restart + j) * w + lane;
                        let hi1 = ((i + 1) * restart + j) * w + lane;
                        let temp = cs[i * w + lane] * h[hi] + sn[i * w + lane] * h[hi1];
                        h[hi1] = -sn[i * w + lane] * h[hi] + cs[i * w + lane] * h[hi1];
                        h[hi] = temp;
                    }
                    let hj = (j * restart + j) * w + lane;
                    let hj1 = ((j + 1) * restart + j) * w + lane;
                    let (c, s) = givens(h[hj], h[hj1]);
                    h[hj] = c * h[hj] + s * h[hj1];
                    h[hj1] = 0.0;
                    cs[j * w + lane] = c;
                    sn[j * w + lane] = s;
                    g[(j + 1) * w + lane] = -s * g[j * w + lane];
                    g[j * w + lane] = c * g[j * w + lane];
                    if g[(j + 1) * w + lane].abs() <= tol * bnorm[lane] {
                        inner |= bit;
                    }
                }
                if inner & full == full || total >= max_iters {
                    break;
                }
            }
            // y = H^-1 g, then x += P^-1 (V y).
            let y = gm_y.as_mut_slice();
            for lane in 0..w {
                for i in (0..cols).rev() {
                    let mut sum = g[i * w + lane];
                    for l in i + 1..cols {
                        sum -= h[(i * restart + l) * w + lane] * y[l * w + lane];
                    }
                    y[i * w + lane] = sum / h[(i * restart + i) * w + lane];
                }
            }
            let wtmp = gm_w.as_mut_slice();
            wtmp[..nv].fill(0.0);
            for j in 0..cols {
                for lane in 0..w {
                    lb[lane] = -y[j * w + lane];
                }
                hb_axpy_lane(
                    kernel,
                    w,
                    n,
                    &lb[..w],
                    &v[j * nv..(j + 1) * nv],
                    &mut wtmp[..nv],
                );
            }
            self.pre_apply(
                kernel,
                w,
                transpose,
                &wtmp[..nv],
                gm_z.as_mut_slice(),
                pre_vals.as_slice(),
                pre_inv.as_slice(),
                pre_rhs.as_mut_slice(),
                pre_xperm.as_mut_slice(),
            );
            {
                let z = gm_z.as_slice();
                for i in 0..nv {
                    x[i] += z[i];
                }
            }
            // True residual: r -= A (x_new - x_old).
            let wtmp = gm_w.as_mut_slice();
            self.jvp(
                fft,
                kernel,
                w,
                transpose,
                &gm_z.as_slice()[..nv],
                &mut wtmp[..nv],
                &mut time,
                coeff,
            );
            for i in 0..nv {
                r[i] -= wtmp[i];
            }
            let resn = lane_sqrt(hb_dot_lane(kernel, w, n, &r[..nv], &r[..nv]));
            for lane in 0..real {
                if converged & (1 << lane) == 0 && resn[lane] <= tol * bnorm[lane] {
                    converged |= 1 << lane;
                }
            }
            if converged & full == full || total >= max_iters {
                break;
            }
        }
        converged & full
    }

    /// Lockstep damped Newton on the exact Harmonic Balance residual.
    ///
    /// The step is damped per lane by one scalar applied to the whole Newton
    /// vector, `s_l = min(1, cap_l / max_t |dX_l(t)|)`, which preserves the
    /// Newton direction. Component-wise clipping (the C9 behaviour) destroys
    /// the direction and makes an exponential junction oscillate between its
    /// two sides, so it never converges on a hard-driven clipper.
    ///
    /// `cap_l` is a per-lane trust radius adapted from the residual trend: it
    /// doubles while the residual is more than halving, shrinks when a step
    /// overshoots, and a lane that stops improving (or goes non-finite) is
    /// frozen out of the block. The remaining lanes then finish in their own
    /// iteration count instead of paying for the worst lane, and the frozen
    /// corners are handled by the vectorised continuation in
    /// [`Self::rescue_lanes`].
    fn newton_block(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<NewtonOutcome, CircuitError> {
        let limit = self.cfg.max_iters;
        self.newton_block_masked(fft, kernel, w, real, lane_mask(real), limit, wk)
    }

    /// [`Self::newton_block`] restricted to the lanes in `active0` and to
    /// `limit` iterations (a continuation stage abandons a stage early so the
    /// walk can retreat instead of burning the full budget).
    fn newton_block_masked(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        active0: u32,
        limit: usize,
        wk: &mut HbWorker,
    ) -> Result<NewtonOutcome, CircuitError> {
        let (k, n_hb) = (self.k, self.n_hb);
        let cfg = &self.cfg;
        let full = lane_mask(real);
        let direct = self.direct();
        let mut active = full & active0;
        // Lanes that met the convergence test. A stall-frozen lane leaves
        // `active` without converging, so the two masks cannot be conflated.
        let mut done: u32 = 0;
        let mut bad: u32 = 0;
        // A warm start that is already at a steady state converges with a zero
        // step, so the first iteration is not forced.
        let mut step = [0.0f64; 8];
        let mut iterations = [0usize; 8];
        let mut residuals = [f64::NAN; 8];
        // Per-lane trust radius on the time-domain node step and the residual
        // trend that drives it.
        let mut cap = [cfg.max_step_v; 8];
        let mut best = [f64::INFINITY; 8];
        let mut stall = [0u32; 8];
        let mut gross = [0u32; 8];
        let mut dmax;
        if active == 0 {
            return Ok(NewtonOutcome {
                iterations,
                residuals,
                converged: done & !bad,
                bad,
            });
        }
        self.residual(fft, kernel, w, real, wk)?;
        let mut res = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
        let limit = limit.max(1);
        let mut iter = 0usize;
        while iter < limit && active != 0 {
            // (a) Residual trend: trust radius, stall detection, early bailout.
            // The relative step test only matters for a lane that is already at
            // the residual tolerance, so the spectrum magnitude is scanned only
            // when the residual says a convergence declaration is possible.
            let mut xmax = [0.0f64; 8];
            if res[..real].iter().any(|&r| r <= cfg.abs_tol_i) {
                let x = wk.x.as_slice();
                for u in 0..self.n_nodes {
                    for j in 0..k {
                        let base = (u * k + j) * w;
                        for lane in 0..real {
                            xmax[lane] = xmax[lane].max(x[base + lane].abs());
                        }
                    }
                }
            }
            let mut frozen = 0u32;
            for lane in 0..real {
                let bit = 1u32 << lane;
                if active & bit == 0 {
                    continue;
                }
                if !res[lane].is_finite() {
                    // An overflowed exponential: hand the corner to the
                    // continuation rescue instead of spinning.
                    active &= !bit;
                    bad |= bit;
                    frozen |= bit;
                    continue;
                }
                if !best[lane].is_finite() {
                    best[lane] = res[lane];
                    stall[lane] = 0;
                } else if res[lane] <= best[lane] {
                    if res[lane] <= 0.5 * best[lane] {
                        cap[lane] = (cap[lane] * 2.0).min(cfg.max_step_v);
                    } else if res[lane] < 0.95 * best[lane] {
                        cap[lane] = (cap[lane] * 1.25).min(cfg.max_step_v);
                    }
                    best[lane] = res[lane];
                    stall[lane] = 0;
                    gross[lane] = 0;
                } else {
                    stall[lane] += 1;
                    if res[lane] > 1.0e4 * best[lane] {
                        gross[lane] += 1;
                        cap[lane] = (cap[lane] * 0.25).max(1e-9);
                    } else if res[lane] > 4.0 * best[lane] {
                        cap[lane] = (cap[lane] * 0.5).max(1e-9);
                    }
                }
                // Early stall / divergence bailout.
                if (stall[lane] >= 6 && res[lane] > 1e-4)
                    || gross[lane] >= 2
                    || (iter >= 20 && res[lane] > 0.1 * best[lane])
                {
                    active &= !bit;
                    frozen |= bit;
                    continue;
                }
                if step[lane] <= cfg.abs_tol_v + cfg.rel_tol_v * xmax[lane]
                    && res[lane] <= cfg.abs_tol_i
                {
                    active &= !bit;
                    done |= bit;
                    iterations[lane] = iter;
                    residuals[lane] = res[lane];
                }
            }
            if frozen != 0 {
                // A frozen lane must not poison the block's Jacobian or the
                // adjoint: park it at a finite zero spectrum. The rescue
                // overwrites it when it succeeds.
                let x = wk.x.as_mut_slice();
                for lane in 0..real {
                    if frozen & (1 << lane) != 0 {
                        for i in 0..n_hb {
                            x[i * w + lane] = 0.0;
                        }
                    }
                }
            }
            if active == 0 || iter >= limit {
                break;
            }
            // (b) Exact Newton direction on the current linearisation. The
            // residual pass above already refreshed `tout` at this spectrum.
            if direct {
                let lu = self.lu.as_ref().expect("direct Harmonic Balance solver");
                self.assemble_jacobian(fft, kernel, w, wk);
                let trace = hb_trace_start();
                dc_simd::permute_rhs(
                    kernel,
                    &lu.plan.row_perm,
                    &wk.r.as_slice()[..n_hb * w],
                    &mut wk.rhs.as_mut_slice()[..n_hb * w],
                    w,
                );
                let bad_mask = dc_simd::solve_block(
                    kernel,
                    &lu.sched(),
                    &mut wk.vals.as_mut_slice()[..lu.plan.n_slots * w],
                    &mut wk.rhs.as_mut_slice()[..n_hb * w],
                    &mut wk.x_perm.as_mut_slice()[..n_hb * w],
                    &mut wk.inv.as_mut_slice()[..n_hb * w],
                );
                hb_trace_add(&TR_LU, trace);
                if bad_mask != 0 {
                    // Only lanes that are still solving can become newly bad.
                    let newly_bad = bad_mask & active;
                    bad |= newly_bad;
                    active &= !newly_bad;
                }
                if active == 0 {
                    break;
                }
                let x_perm = wk.x_perm.as_slice();
                let dx = wk.dx.as_mut_slice();
                for (i, &col) in lu.plan.col_perm.iter().enumerate() {
                    for lane in 0..w {
                        dx[col * w + lane] = x_perm[i * w + lane];
                    }
                }
            } else {
                self.build_preconditioner(kernel, w, wk);
                {
                    let r = wk.r.as_slice();
                    let gm = wk.gm_r.as_mut_slice();
                    for i in 0..n_hb * w {
                        gm[i] = -r[i];
                    }
                }
                let trace = hb_trace_start();
                self.gmres(fft, kernel, w, real, false, wk);
                hb_trace_add(&TR_LU, trace);
                let u = wk.gm_u.as_slice();
                let dx = wk.dx.as_mut_slice();
                dx[..n_hb * w].copy_from_slice(&u[..n_hb * w]);
            }
            // (c) Direction-preserving per-lane scaling. The sum of the
            // harmonic magnitudes bounds the time-domain peak, so only the
            // lanes that could actually be clamped pay for the exact transform.
            let mut scale = [1.0f64; 8];
            {
                let dx = wk.dx.as_slice();
                let mut bound = [0.0f64; 8];
                for &unknown in &self.nl_nodes {
                    let base = unknown as usize * k * w;
                    for j in 0..k {
                        let row = base + j * w;
                        for lane in 0..real {
                            bound[lane] += dx[row + lane].abs();
                        }
                    }
                }
                dmax = bound;
                let mut exact = 0u32;
                for lane in 0..real {
                    let bit = 1u32 << lane;
                    if active & bit != 0 && !(bound[lane] <= cap[lane]) {
                        exact |= bit;
                    }
                }
                if exact != 0 && !self.nl_nodes.is_empty() {
                    for (i, &unknown) in self.nl_nodes.iter().enumerate() {
                        let src = &dx[unknown as usize * k * w..][..k * w];
                        let dst = &mut wk.dstep.as_mut_slice()[i * self.m * w..][..self.m * w];
                        fft.idft_to_time(src, dst);
                    }
                    dmax = [0.0f64; 8];
                    for i in 0..self.nl_nodes.len() {
                        let dst = &wk.dstep.as_slice()[i * self.m * w..][..self.m * w];
                        for sample in 0..self.m {
                            let row = sample * w;
                            for lane in 0..real {
                                dmax[lane] = dmax[lane].max(dst[row + lane].abs());
                            }
                        }
                    }
                }
                for lane in 0..real {
                    let bit = 1u32 << lane;
                    if active & bit == 0 {
                        continue;
                    }
                    if !dmax[lane].is_finite() {
                        active &= !bit;
                        bad |= bit;
                        continue;
                    }
                    if dmax[lane] > 0.0 {
                        scale[lane] = (cap[lane] / dmax[lane]).min(1.0);
                    } else {
                        scale[lane] = 1.0;
                    }
                    step[lane] = scale[lane] * dmax[lane];
                }
            }
            if active == 0 {
                break;
            }
            // (d) Apply, then evaluate the trial residual. A lane that
            // overshoots is retried with half the step (direction kept); the
            // whole block re-evaluates because the residual is block-wide.
            {
                let x = wk.x.as_mut_slice();
                let saved = wk.x_bak.as_mut_slice();
                let dx = wk.dx.as_slice();
                for i in 0..n_hb {
                    let row = i * w;
                    for lane in 0..real {
                        if active & (1 << lane) == 0 {
                            continue;
                        }
                        saved[row + lane] = x[row + lane];
                        x[row + lane] += scale[lane] * dx[row + lane];
                    }
                }
            }
            self.residual(fft, kernel, w, real, wk)?;
            let mut res_new = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
            let mut trials = 0usize;
            while trials < 3 {
                let mut retry = 0u32;
                for lane in 0..real {
                    let bit = 1u32 << lane;
                    if active & bit == 0 || scale[lane] == 0.0 {
                        continue;
                    }
                    let ok = res_new[lane].is_finite()
                        && res_new[lane] <= 2.0 * res[lane].max(f64::MIN_POSITIVE);
                    if !ok && scale[lane] > 1e-6 {
                        retry |= bit;
                    }
                }
                if retry == 0 {
                    break;
                }
                trials += 1;
                {
                    let x = wk.x.as_mut_slice();
                    let saved = wk.x_bak.as_slice();
                    let dx = wk.dx.as_slice();
                    for lane in 0..real {
                        let bit = 1u32 << lane;
                        if retry & bit == 0 {
                            continue;
                        }
                        scale[lane] *= 0.5;
                        cap[lane] = (cap[lane] * 0.5).max(1e-9);
                        step[lane] = scale[lane] * dmax[lane];
                        for i in 0..n_hb {
                            let row = i * w;
                            x[row + lane] = saved[row + lane] + scale[lane] * dx[row + lane];
                        }
                    }
                }
                self.residual(fft, kernel, w, real, wk)?;
                res_new = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
            }
            res = res_new;
            iter += 1;
        }
        if active != 0 && iter >= limit {
            hb_trace_bump(&TR_MAXITER, 1);
        }
        for lane in 0..real {
            if active & (1 << lane) != 0 {
                iterations[lane] = limit;
                residuals[lane] = res[lane];
            }
        }
        for lane in 0..real {
            if bad & (1 << lane) != 0 {
                residuals[lane] = f64::NAN;
            }
        }
        Ok(NewtonOutcome {
            iterations,
            residuals,
            converged: done & !bad,
            bad,
        })
    }

    /// Cold scalar rescue of one corner: RF-drive source stepping over the
    /// ladder `alpha in {0.1, 0.25, 0.5, 0.75, 1.0}`, ramping the harmonics
    /// `k >= 1` while keeping the DC bias intact. Every stage warm-starts from
    /// the converged spectrum of the previous one.
    ///
    /// Plain Newton on an exponential junction walks the overdrive down by
    /// only about `n Vt` per iteration, so a stage can exhaust the iteration
    /// budget. A failed stage is therefore refined by bisection against the
    /// last converged drive (up to [`RESCUE_REFINEMENTS`] times), restarting
    /// from that converged spectrum. Returns the total iterations and the
    /// final residual, or `None` when the drive could not be ramped to `1.0`.
    #[cold]
    fn rescue_lane(
        &self,
        corner_row: &[f64],
        wk: &mut HbWorker,
    ) -> Result<Option<(usize, f64)>, CircuitError> {
        let fft = &self.fft_scalar;
        let kernel = RealKernel::Scalar;
        let w = 1usize;
        let n_hb = self.n_hb;
        self.ensure_worker(wk, w);
        self.prepare_block(fft, kernel, w, 1, corner_row, wk)?;
        let dc_ok = self.cfg.dc_warm_start && self.dc_warm_start(1, wk);
        {
            let b = wk.b_hat.as_slice();
            let b_dc = wk.b_dc.as_mut_slice();
            let b_ac = wk.b_ac.as_mut_slice();
            b_dc[..n_hb].fill(0.0);
            for u in 0..self.n {
                b_dc[u * self.k] = b[u * self.k];
            }
            for i in 0..n_hb {
                b_ac[i] = b[i] - b_dc[i];
            }
        }
        // The ladder lives on the stack: the fixed stages plus room for the
        // bisection refinements (zero heap allocation).
        let mut ladder = [0.0f64; RESCUE_STEPS.len() + RESCUE_REFINEMENTS];
        ladder[..RESCUE_STEPS.len()].copy_from_slice(&RESCUE_STEPS);
        let mut stages = RESCUE_STEPS.len();
        let mut stage = 0usize;
        let mut alpha_prev = 0.0f64;
        let mut refinements = 0usize;
        let mut total_iters = 0usize;
        let mut last_residual = f64::NAN;
        let cold_start = if dc_ok { HbStart::DcOp } else { HbStart::Zero };
        let mut start = cold_start;
        while stage < stages {
            let alpha = ladder[stage];
            {
                let b = wk.b_hat.as_mut_slice();
                let b_dc = wk.b_dc.as_slice();
                let b_ac = wk.b_ac.as_slice();
                for i in 0..n_hb {
                    b[i] = b_dc[i] + alpha * b_ac[i];
                }
            }
            self.init_x(1, w, start, wk);
            let outcome = self.newton_block(fft, kernel, w, 1, wk)?;
            total_iters += outcome.iterations[0];
            if outcome.converged & 1 != 0 {
                last_residual = outcome.residuals[0];
                alpha_prev = alpha;
                let x_prev = wk.x_prev.as_mut_slice();
                let x = wk.x.as_slice();
                x_prev[..n_hb].copy_from_slice(&x[..n_hb]);
                stage += 1;
                start = HbStart::Warm;
                continue;
            }
            // Bisect the drive between the last converged point and the
            // failed stage, then restart from that converged spectrum.
            if refinements == RESCUE_REFINEMENTS {
                return Ok(None);
            }
            let mid = 0.5 * (alpha_prev + alpha);
            if !(mid > alpha_prev && mid < alpha) {
                return Ok(None);
            }
            ladder.copy_within(stage..stages, stage + 1);
            ladder[stage] = mid;
            stages += 1;
            refinements += 1;
            if alpha_prev > 0.0 {
                let x = wk.x.as_mut_slice();
                let x_prev = wk.x_prev.as_slice();
                x[..n_hb].copy_from_slice(&x_prev[..n_hb]);
                start = HbStart::Warm;
            } else {
                start = cold_start;
            }
        }
        Ok(Some((total_iters, last_residual)))
    }

    /// Lockstep `W`-wide RF source-stepping continuation.
    ///
    /// The AC harmonics of every lane ramp from `0` to `1` while the DC bias
    /// stays fixed, exactly like the scalar cold rescue, but the whole packed
    /// block advances together: all lanes share one Newton loop, and the
    /// linear algebra, the RFFT and the fused programme run at full width.
    ///
    /// Each lane owns its step size. A stage that converges in at most five
    /// iterations grows `d_alpha` by 1.8x, a slower one by 1.3x, and a stage
    /// that fails halves it and retreats to the last converged spectrum down
    /// to a floor, below which the lane is reported back to the scalar rescue
    /// for a guaranteed fallback. The seed of the next stage is the linear
    /// tangent `X_pred = X_cur + (d_alpha / d_alpha_prev) (X_cur - X_prev)`,
    /// which keeps a converged walk at two to four Newton iterations per
    /// stage. Zero heap allocation: every buffer is thread-local scratch.
    fn continuation_block(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        rows: &[f64],
        wk: &mut HbWorker,
    ) -> Result<ContinuationOutcome, CircuitError> {
        const ALPHA0: f64 = 0.25;
        const D_FLOOR: f64 = 1.0e-3;
        // Generous ceiling: a lane that has to retreat to the step floor still
        // gets 64 suggestions before the scalar ladder takes over.
        const MAX_STAGES: usize = 64;
        const STAGE_ITERS: usize = 18;
        let fft = self.plan_fft(w);
        let (k, n_hb) = (self.k, self.n_hb);
        self.ensure_worker(wk, w);
        self.prepare_block(fft, kernel, w, real, rows, wk)?;
        {
            // Split the periodic source into its DC bias and the AC harmonics.
            // The layout is `[(unknown * K + harmonic) * W + lane]`, so the
            // split must stride by `w`; assuming `w == 1` here silently fed a
            // wide block a nearly zero drive.
            let b = wk.b_hat.as_slice();
            let b_dc = wk.b_dc.as_mut_slice();
            let b_ac = wk.b_ac.as_mut_slice();
            b_dc[..n_hb * w].fill(0.0);
            for lane in 0..real {
                for u in 0..self.n {
                    let i = u * k * w + lane;
                    b_dc[i] = b[i];
                }
            }
            for i in 0..n_hb * w {
                b_ac[i] = b[i] - b_dc[i];
            }
        }
        let mut out = ContinuationOutcome {
            converged: 0,
            iterations: [0usize; 8],
            residuals: [f64::NAN; 8],
        };
        let full = lane_mask(real);
        let cold = if self.cfg.dc_warm_start && self.dc_warm_start(real, wk) {
            HbStart::DcOp
        } else {
            HbStart::Zero
        };
        self.init_x(real, w, cold, wk);
        {
            let x = wk.x.as_slice();
            let prev = wk.x_prev.as_mut_slice();
            prev[..n_hb * w].copy_from_slice(&x[..n_hb * w]);
        }
        let mut alpha = [ALPHA0; 8];
        let mut d_alpha = [ALPHA0; 8];
        let mut alpha_prev = [0.0f64; 8];
        let mut done = 0u32;
        let mut failed = 0u32;
        let apply_alpha = |wk: &mut HbWorker, alphas: &[f64; 8]| {
            let b = wk.b_hat.as_mut_slice();
            let b_dc = wk.b_dc.as_slice();
            let b_ac = wk.b_ac.as_slice();
            for lane in 0..real {
                let a = alphas[lane];
                for i in 0..n_hb {
                    b[i * w + lane] = b_dc[i * w + lane] + a * b_ac[i * w + lane];
                }
            }
        };
        apply_alpha(wk, &alpha);
        for _stage in 0..MAX_STAGES {
            let active = full & !done & !failed;
            if active == 0 {
                break;
            }
            let outcome =
                self.newton_block_masked(fft, kernel, w, real, active, STAGE_ITERS, wk)?;
            let mut next = alpha;
            for lane in 0..real {
                let bit = 1u32 << lane;
                if active & bit == 0 {
                    continue;
                }
                out.iterations[lane] += outcome.iterations[lane];
                if outcome.converged & bit != 0 {
                    out.residuals[lane] = outcome.residuals[lane];
                    if alpha[lane] >= 1.0 {
                        done |= bit;
                        continue;
                    }
                    // Accept: save X_cur and seed the next stage with the
                    // linear tangent through the last two converged spectra.
                    let d = d_alpha[lane].min(1.0 - alpha[lane]).max(D_FLOOR * 0.5);
                    let previous = alpha[lane] - alpha_prev[lane];
                    let ratio = if previous > 0.0 { d / previous } else { 0.0 };
                    {
                        let x = wk.x.as_mut_slice();
                        let prev = wk.x_prev.as_mut_slice();
                        for i in 0..n_hb {
                            let row = i * w + lane;
                            let xk = x[row];
                            let tangent = (xk - prev[row]) * ratio;
                            x[row] = xk + tangent;
                            prev[row] = xk;
                        }
                    }
                    alpha_prev[lane] = alpha[lane];
                    let grow = if outcome.iterations[lane] <= 5 {
                        1.8
                    } else {
                        1.3
                    };
                    d_alpha[lane] = (d_alpha[lane] * grow).min(1.0);
                    // The drive never overshoots: a stage always sits at
                    // `alpha <= 1`, so the converged spectrum is the full-drive
                    // one.
                    next[lane] = (alpha[lane] + d).min(1.0);
                } else {
                    // Retreat: restore the last converged spectrum and halve
                    // the drive step.
                    d_alpha[lane] *= 0.5;
                    if d_alpha[lane] < D_FLOOR {
                        failed |= bit;
                        continue;
                    }
                    let d = d_alpha[lane].min(1.0 - alpha_prev[lane]).max(D_FLOOR);
                    {
                        let x = wk.x.as_mut_slice();
                        let prev = wk.x_prev.as_slice();
                        for i in 0..n_hb {
                            let row = i * w + lane;
                            x[row] = prev[row];
                        }
                    }
                    next[lane] = (alpha_prev[lane] + d).min(1.0);
                }
            }
            if next == alpha && full & !done & !failed == 0 {
                break;
            }
            alpha = next;
            apply_alpha(wk, &alpha);
        }
        out.converged = done;
        Ok(out)
    }

    /// Runs the batched continuation for every lane that failed to converge,
    /// then the scalar cold rescue for anything still left, and restores the
    /// block state afterwards.
    fn rescue_lanes(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        outcome: &mut NewtonOutcome,
        wk: &mut HbWorker,
    ) -> Result<usize, CircuitError> {
        let full = lane_mask(real);
        if outcome.converged & full == full || !self.cfg.enable_continuation {
            return Ok(0);
        }
        let n_hb = self.n_hb;
        let n_params = self.n_params;
        {
            let saved = wk.x_save.as_mut_slice();
            let x = wk.x.as_slice();
            saved[..n_hb * w].copy_from_slice(&x[..n_hb * w]);
        }
        // Level 1: pack the failed corners of this block into contiguous
        // lanes and ramp them together. A block that fails at all usually
        // fails on several lanes, so this is the common path.
        let mut lane_of = [0usize; 8];
        let mut count = 0usize;
        for lane in 0..real {
            if outcome.converged & (1u32 << lane) == 0 {
                lane_of[count] = lane;
                count += 1;
            }
        }
        if count > 0 && w > 1 {
            let cont = HB_PACK.with(|cell| {
                let mut packed = cell.borrow_mut();
                packed.clear();
                packed.resize(count * n_params, 0.0);
                for i in 0..count {
                    let src = lane_of[i] * n_params;
                    packed[i * n_params..(i + 1) * n_params]
                        .copy_from_slice(&corner_rows[src..src + n_params]);
                }
                self.continuation_block(kernel, w, count, &packed[..], wk)
            })?;
            {
                let x = wk.x.as_slice();
                let saved = wk.x_save.as_mut_slice();
                for i in 0..count {
                    let bit = 1u32 << i;
                    if cont.converged & bit == 0 {
                        continue;
                    }
                    let lane = lane_of[i];
                    for j in 0..n_hb {
                        saved[j * w + lane] = x[j * w + i];
                    }
                    outcome.converged |= 1u32 << lane;
                    outcome.bad &= !(1u32 << lane);
                    outcome.iterations[lane] += cont.iterations[i];
                    outcome.residuals[lane] = cont.residuals[i];
                }
            }
        }
        // Level 2: a pathological corner that even the lockstep walk cannot
        // reach gets the scalar ladder with bisection refinement.
        let mut fallbacks = 0usize;
        for lane in 0..real {
            let bit = 1u32 << lane;
            if outcome.converged & bit != 0 {
                continue;
            }
            fallbacks += 1;
            let row = &corner_rows[lane * n_params..(lane + 1) * n_params];
            let rescued = self.rescue_lane(row, wk)?;
            // The rescue ran with one lane; restore the block's view before
            // touching the wide buffers again (the data itself is untouched).
            self.ensure_worker(wk, w);
            if let Some((iters, residual)) = rescued {
                let saved = wk.x_save.as_mut_slice();
                let x = wk.x.as_slice();
                for i in 0..n_hb {
                    saved[i * w + lane] = x[i];
                }
                outcome.converged |= bit;
                outcome.bad &= !bit;
                outcome.iterations[lane] += iters;
                outcome.residuals[lane] = residual;
            }
        }
        self.ensure_worker(wk, w);
        self.prepare_block(self.plan_fft(w), kernel, w, real, corner_rows, wk)?;
        {
            let x = wk.x.as_mut_slice();
            let saved = wk.x_save.as_slice();
            x[..n_hb * w].copy_from_slice(&saved[..n_hb * w]);
        }
        Ok(fallbacks)
    }

    /// Forward solve of one block: preparation, warm start, Newton, rescue.
    fn forward_block(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        start: HbStart,
        wk: &mut HbWorker,
    ) -> Result<(NewtonOutcome, usize), CircuitError> {
        let fft = self.plan_fft(w);
        self.prepare_block(fft, kernel, w, real, corner_rows, wk)?;
        let dc_ok =
            start == HbStart::DcOp && self.cfg.dc_warm_start && self.dc_warm_start(real, wk);
        let first = if dc_ok {
            HbStart::DcOp
        } else if start == HbStart::Warm {
            HbStart::Warm
        } else {
            HbStart::Zero
        };
        self.init_x(real, w, first, wk);
        let mut outcome = self.newton_block(fft, kernel, w, real, wk)?;
        let trace = hb_trace_start();
        let fallbacks = self.rescue_lanes(kernel, w, real, corner_rows, &mut outcome, wk)?;
        hb_trace_add(&TR_RESCUE, trace);
        if hb_trace_on() {
            hb_trace_bump(&TR_BLOCKS, 1);
            hb_trace_bump(&TR_LANES, real as u64);
            hb_trace_bump(
                &TR_ITERS,
                outcome.iterations[..real].iter().sum::<usize>() as u64,
            );
            hb_trace_bump(&TR_RESCUED, fallbacks as u64);
        }
        Ok((outcome, fallbacks))
    }

    /// Copies the block solution into the caller's row-major buffers.
    #[allow(clippy::too_many_arguments)]
    fn extract(
        &self,
        real: usize,
        w: usize,
        outcome: &NewtonOutcome,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
        wk: &mut HbWorker,
    ) {
        let x = wk.x.as_slice();
        for lane in 0..real {
            for i in 0..self.n_hb {
                out[lane * self.n_hb + i] = x[i * w + lane];
            }
            let bit = 1u32 << lane;
            let ok = outcome.converged & bit != 0;
            iterations[lane] = outcome.iterations[lane];
            residuals[lane] = if outcome.bad & bit != 0 {
                f64::NAN
            } else {
                outcome.residuals[lane]
            };
            converged[lane] = ok;
        }
    }

    /// Forward solve of one block into caller buffers. `warm` (lane-strided
    /// `N * K * W`) seeds every lane before a [`HbStart::Warm`] solve.
    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        start: HbStart,
        warm: Option<&[f64]>,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
        wk: &mut HbWorker,
    ) -> Result<usize, CircuitError> {
        self.ensure_worker(wk, w);
        if let Some(warm) = warm {
            let n = self.n_hb * w;
            wk.x.as_mut_slice()[..n].copy_from_slice(&warm[..n]);
        }
        let (outcome, fallbacks) = self.forward_block(kernel, w, real, corner_rows, start, wk)?;
        self.extract(real, w, &outcome, out, iterations, residuals, converged, wk);
        Ok(fallbacks)
    }
}

// ----------------------------------------------------------------------
// Frequency-domain adjoint
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    /// Solves `J^T lambda = rhs_t` on the factorisation at the converged
    /// spectrum. Returns the lane mask with a usable solution.
    fn solve_lambda(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        bad: u32,
        wk: &mut HbWorker,
    ) -> u32 {
        let n = self.n_hb * w;
        if let Some(lu) = &self.lu {
            dc_simd::lu_solve_transpose_block(
                kernel,
                &lu.sched(),
                &wk.vals.as_slice()[..lu.plan.n_slots * w],
                &wk.inv.as_slice()[..n],
                &wk.rhs_t.as_slice()[..n],
                &mut wk.lambda.as_mut_slice()[..n],
                &mut wk.tmp.as_mut_slice()[..n],
                w,
            );
            return lane_mask(real) & !bad;
        }
        {
            let rhs = wk.rhs_t.as_slice();
            let gm = wk.gm_r.as_mut_slice();
            gm[..n].copy_from_slice(&rhs[..n]);
        }
        let mask = self.gmres(fft, kernel, w, real, true, wk);
        {
            let u = wk.gm_u.as_slice();
            let lambda = wk.lambda.as_mut_slice();
            lambda[..n].copy_from_slice(&u[..n]);
        }
        mask & !bad
    }

    /// Accumulates `grad = -lambda^T dR/dp`: the hoisted linear / reactive
    /// stamps, the time-domain nonlinear partials and the source partials.
    fn gradient(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        self.gradient_with_omega(fft, kernel, w, real, &self.omega, wk)
    }

    fn gradient_with_omega(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        omega: &[f64],
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        self.gradient_with_omega_kind(fft, kernel, w, real, omega, false, wk)
    }

    #[allow(clippy::too_many_arguments)]
    fn gradient_with_omega_kind(
        &self,
        fft: &RealFftPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        omega: &[f64],
        reactive_only: bool,
        wk: &mut HbWorker,
    ) -> Result<(), CircuitError> {
        let (k, m, h) = (self.k, self.m, self.h);
        wk.grad.as_mut_slice()[..self.n_params.max(1) * w].fill(0.0);
        if self.n_params == 0 {
            return Ok(());
        }
        // (a) linear and reactive parameters.
        {
            let lambda = wk.lambda.as_slice();
            let x = wk.x.as_slice();
            let pad = wk.params_pad.as_slice();
            let grad = wk.grad.as_mut_slice();
            for pl in &self.param_lin {
                if reactive_only && !pl.reactive {
                    continue;
                }
                let mut acc = [0.0f64; 8];
                let rb = pl.row as usize * k * w;
                let cb = pl.col as usize * k * w;
                if !pl.reactive {
                    for j in 0..k {
                        let rj = rb + j * w;
                        let cj = cb + j * w;
                        for lane in 0..w {
                            acc[lane] += lambda[rj + lane] * x[cj + lane];
                        }
                    }
                } else {
                    for kk in 1..=h {
                        let wk_ = omega[kk];
                        let c = rb + (2 * kk - 1) * w;
                        let s = rb + 2 * kk * w;
                        let xc = cb + (2 * kk - 1) * w;
                        let xs = cb + 2 * kk * w;
                        for lane in 0..w {
                            acc[lane] += wk_
                                * (lambda[c + lane] * x[xs + lane]
                                    - lambda[s + lane] * x[xc + lane]);
                        }
                    }
                }
                for deriv in &pl.derivs {
                    for lane in 0..w {
                        let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                        let dval = param_deriv_factor(deriv, row);
                        grad[deriv.param as usize * w + lane] -= pl.sign * acc[lane] * dval;
                    }
                }
            }
            // Mutual-inductance chain rule: both off-diagonal reactive stamps
            // contribute, scaled by dM/dk, dM/dLa and dM/dLb.
            for mutual in &self.mutual_lin {
                let mut slots = [(0u32, 0u8); 6];
                let n_slots = mutual_param_slots(mutual, &mut slots);
                if n_slots == 0 {
                    continue;
                }
                for &coeff_idx in &[mutual.coeff_ab, mutual.coeff_ba] {
                    let stamp = &self.lin_stamps[coeff_idx as usize];
                    let rb = stamp.row as usize * k * w;
                    let cb = stamp.col as usize * k * w;
                    let mut acc = [0.0f64; 8];
                    for kk in 1..=h {
                        let wk_ = omega[kk];
                        let c = rb + (2 * kk - 1) * w;
                        let s = rb + 2 * kk * w;
                        let xc = cb + (2 * kk - 1) * w;
                        let xs = cb + 2 * kk * w;
                        for lane in 0..w {
                            acc[lane] += wk_
                                * (lambda[c + lane] * x[xs + lane]
                                    - lambda[s + lane] * x[xc + lane]);
                        }
                    }
                    for lane in 0..w {
                        let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                        let kk = resolve_lin(mutual.k, row);
                        let la = resolve_lin(mutual.la, row);
                        let lb = resolve_lin(mutual.lb, row);
                        for &(param, kind) in &slots[..n_slots] {
                            let factor = match kind {
                                0 => (la * lb).max(0.0).sqrt(),
                                1 => 0.5 * kk * (lb / la).max(0.0).sqrt(),
                                _ => 0.5 * kk * (la / lb).max(0.0).sqrt(),
                            };
                            // The stamp sign is -1: `grad -= (-1)*acc*dM/dp`.
                            grad[param as usize * w + lane] += acc[lane] * factor;
                        }
                    }
                }
            }
        }
        // (b) nonlinear current and charge parameters.
        if !self.nl_specs.is_empty()
            && (self.pt_prog.n_outs() > 0 || self.templated_partials.is_some())
        {
            {
                let lambda = wk.lambda.as_slice();
                let mut time = TimeCtx {
                    dvt: &mut wk.dvt,
                    sample: &mut wk.sample,
                    sample2: &mut wk.sample2,
                    spec: &mut wk.spec,
                    spec2: &mut wk.spec2,
                    w_nl: &mut wk.w_nl,
                    tout: &wk.tout,
                    zero: &wk.zero,
                };
                self.adjoint_time_weights(fft, kernel, w, omega, lambda, &mut time);
            }
            if reactive_only {
                let wn = wk.w_nl.as_mut_slice();
                for (si, nl) in self.nl_specs.iter().enumerate() {
                    if !nl.reactive {
                        wn[si * m * w..(si + 1) * m * w].fill(0.0);
                    }
                }
            }
            let w_nl = wk.w_nl.as_slice();
            let ptout = wk.ptout.as_slice();
            if !reactive_only {
                for cp in &self.cur_partials {
                    let weights = &w_nl[cp.spec as usize * m * w..][..m * w];
                    let values = &ptout[cp.out_idx as usize * m * w..][..m * w];
                    hb_contract_samples(
                        kernel,
                        w,
                        m,
                        cp.param,
                        -1.0,
                        weights,
                        values,
                        wk.grad.as_mut_slice(),
                    );
                }
            }
            for qp in &self.q_partials {
                let weights = &w_nl[qp.spec as usize * m * w..][..m * w];
                let values = &ptout[qp.out_idx as usize * m * w..][..m * w];
                hb_contract_samples(
                    kernel,
                    w,
                    m,
                    qp.param,
                    -1.0,
                    weights,
                    values,
                    wk.grad.as_mut_slice(),
                );
            }
            if let Some(tpl_p) = &self.templated_partials {
                let vt = wk.vt.as_slice();
                let pad = wk.params_pad.as_slice();
                let grad = wk.grad.as_mut_slice();
                HB_TPL_FWD.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    for lane in 0..real {
                        crate::device_template::eval_hb_partials_sampled_into(
                            tpl_p,
                            &self.node_row,
                            vt,
                            m,
                            w,
                            lane,
                            pad,
                            self.tpl_n_params,
                            w_nl,
                            &mut scratch,
                            grad,
                        )?;
                    }
                    Ok::<(), CircuitError>(())
                })?;
            }
        }
        if reactive_only {
            return Ok(());
        }
        // (c) sources: `R = ... - b`, so the partial enters with `+lambda`.
        {
            let lambda = wk.lambda.as_slice();
            let grad = wk.grad.as_mut_slice();
            for source in &self.static_sources {
                if let RhsValue::Param(index) = source.value {
                    let base = source.row as usize * k * w;
                    for lane in 0..w {
                        grad[index as usize * w + lane] += lambda[base + lane] * source.sign;
                    }
                }
            }
        }
        for (wi, wave) in self.expr_waves.iter().enumerate() {
            if !self
                .src_partials
                .iter()
                .any(|partial| partial.wave as usize == wi)
            {
                continue;
            }
            {
                let lambda = wk.lambda.as_slice();
                let spec2 = wk.spec2.as_mut_slice();
                spec2[..k * w].fill(0.0);
                for &(row, sign) in &wave.rows {
                    let base = row as usize * k * w;
                    for i in 0..k * w {
                        spec2[i] += sign * lambda[base + i];
                    }
                }
                let sample = wk.sample.as_mut_slice();
                fft.dft_transpose_to_time(&wk.spec2.as_slice()[..k * w], &mut sample[..m * w]);
            }
            let sample = wk.sample.as_slice();
            let stout = wk.stout.as_slice();
            for partial in self
                .src_partials
                .iter()
                .filter(|partial| partial.wave as usize == wi)
            {
                let values = &stout[partial.out_idx as usize * m * w..][..m * w];
                hb_contract_samples(
                    kernel,
                    w,
                    m,
                    partial.param,
                    1.0,
                    &sample[..m * w],
                    values,
                    wk.grad.as_mut_slice(),
                );
            }
        }
        Ok(())
    }

    /// Forward solve plus the frequency-domain adjoint of one block.
    ///
    /// With `d_loss` the VJP runs one cotangent per lane; without it the full
    /// probe Jacobian `[lane][probe * K][param]` is produced, one transpose
    /// solve per probe harmonic on a single factorisation. Returns the number
    /// of converged lanes, the number of rescued lanes and the largest finite
    /// residual.
    #[allow(clippy::too_many_arguments)]
    fn adjoint_block(
        &self,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        probes: &[usize],
        d_loss: Option<&[f64]>,
        out_probes: &mut [f64],
        mut out_grads: Option<&mut [f64]>,
        mut out_sens: Option<&mut [f64]>,
        wk: &mut HbWorker,
    ) -> Result<(usize, usize, f64), CircuitError> {
        let (k, n_params) = (self.k, self.n_params);
        let n_probek = probes.len() * k;
        let fft = self.plan_fft(w);
        self.ensure_worker(wk, w);
        let (outcome, fallbacks) =
            self.forward_block(kernel, w, real, corner_rows, HbStart::DcOp, wk)?;
        let summary = |converged: u32, fallbacks: usize| {
            let count = converged.count_ones() as usize;
            let mut max_res = 0.0f64;
            for lane in 0..real {
                if converged & (1 << lane) != 0 {
                    max_res = max_res.max(outcome.residuals[lane]);
                }
            }
            (count, fallbacks, max_res)
        };
        let full = lane_mask(real);
        let converged = outcome.converged & full;
        {
            let x = wk.x.as_slice();
            for lane in 0..real {
                // A corner that did not converge has no steady state to
                // report: its probes are NaN like its gradients.
                if converged & (1 << lane) == 0 {
                    out_probes[lane * n_probek..(lane + 1) * n_probek].fill(f64::NAN);
                    continue;
                }
                for i in 0..n_probek {
                    let (probe, harmonic) = (i / k, i % k);
                    out_probes[lane * n_probek + i] = x[(probes[probe] * k + harmonic) * w + lane];
                }
            }
        }
        // Anything the adjoint does not overwrite stays NaN.
        if let Some(out_grads) = out_grads.as_deref_mut() {
            out_grads[..real * n_params].fill(f64::NAN);
        }
        if let Some(out_sens) = out_sens.as_deref_mut() {
            out_sens[..real * n_probek * n_params].fill(f64::NAN);
        }
        if converged == 0 || n_params == 0 {
            return Ok(summary(converged, fallbacks));
        }
        self.eval_time_state(fft, kernel, w, real, wk)?;
        let mut bad = full & !converged;
        if let Some(lu) = &self.lu {
            self.assemble_jacobian(fft, kernel, w, wk);
            let mask = dc_simd::factor_block(
                kernel,
                &lu.sched(),
                &mut wk.vals.as_mut_slice()[..lu.plan.n_slots * w],
                &mut wk.inv.as_mut_slice()[..self.n_hb * w],
            );
            bad |= mask;
        } else {
            self.build_preconditioner(kernel, w, wk);
        }
        if self.pt_prog.n_outs() > 0 {
            eval_time_prog(
                &self.pt_prog,
                self.jit_kernel,
                w,
                self.jit_kernel.width().max(1),
                self.m,
                self.dt(),
                &self.inputs,
                &wk.vt.as_slice(),
                n_params,
                &wk.params_pad.as_slice(),
                real,
                &mut wk.pt_vars.as_mut_slice()[..],
                &mut wk.pt_outs.as_mut_slice()[..],
                &wk.pt_var_ptrs,
                &wk.pt_out_ptrs,
                &mut wk.ptout.as_mut_slice()[..],
            )?;
        }
        let vjp = d_loss.is_some();
        let n_cotangents = if vjp { 1 } else { n_probek };
        for c in 0..n_cotangents {
            {
                let rhs = wk.rhs_t.as_mut_slice();
                rhs[..self.n_hb * w].fill(0.0);
                if let Some(d_loss) = d_loss {
                    for lane in 0..real {
                        for i in 0..n_probek {
                            let (probe, harmonic) = (i / k, i % k);
                            rhs[(probes[probe] * k + harmonic) * w + lane] =
                                d_loss[lane * n_probek + i];
                        }
                    }
                } else {
                    let (probe, harmonic) = (c / k, c % k);
                    for lane in 0..w {
                        rhs[(probes[probe] * k + harmonic) * w + lane] = 1.0;
                    }
                }
            }
            let ok = self.solve_lambda(fft, kernel, w, real, bad, wk);
            self.gradient(fft, kernel, w, real, wk)?;
            let grad = wk.grad.as_slice();
            for lane in 0..real {
                let valid = ok & (1 << lane) != 0;
                if let Some(out_grads) = out_grads.as_deref_mut() {
                    for q in 0..n_params {
                        out_grads[lane * n_params + q] =
                            if valid { grad[q * w + lane] } else { f64::NAN };
                    }
                }
                if let Some(out_sens) = out_sens.as_deref_mut() {
                    let base = (lane * n_probek + c) * n_params;
                    for q in 0..n_params {
                        out_sens[base + q] = if valid { grad[q * w + lane] } else { f64::NAN };
                    }
                }
            }
        }
        Ok(summary(converged, fallbacks))
    }
}

// ----------------------------------------------------------------------
// Public solve entry points
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    fn check_corners(&self, corners: &[f64], n_corners: usize) -> Result<(), CircuitError> {
        if corners.len() != n_corners * self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                n_corners * self.n_params,
                corners.len()
            )));
        }
        Ok(())
    }

    fn check_probes(&self, probes: &[usize]) -> Result<(), CircuitError> {
        for &probe in probes {
            if probe >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe {probe} is outside the {} MNA unknowns",
                    self.n
                )));
            }
        }
        Ok(())
    }

    fn infer_corners(
        &self,
        corners: &[f64],
        aux_len: usize,
        aux_unit: usize,
    ) -> Result<usize, CircuitError> {
        if self.n_params > 0 {
            if corners.len() % self.n_params != 0 {
                return Err(CircuitError::Shape(format!(
                    "expected a whole number of {}-value corner rows, got {}",
                    self.n_params,
                    corners.len()
                )));
            }
            Ok(corners.len() / self.n_params)
        } else {
            if aux_unit == 0 || aux_len % aux_unit != 0 {
                return Err(CircuitError::Shape(
                    "cannot infer the corner count from the cotangent length".into(),
                ));
            }
            Ok(aux_len / aux_unit)
        }
    }

    /// Zero-allocation batch solve into caller-owned status buffers.
    ///
    /// `corners` is row-major (`n_corners * param_count()`), `out` receives
    /// the row-major spectra (`n_corners * N * K`, unknown-major with `K`
    /// harmonics per unknown). Returns the number of corners that needed the
    /// cold RF-drive source-stepping rescue.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_into_with_status(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        if n_corners == 0 {
            return Ok(0);
        }
        self.check_corners(corners, n_corners)?;
        if out.len() < n_corners * self.n_hb {
            return Err(CircuitError::Shape("HB output buffer is too short".into()));
        }
        if iterations.len() < n_corners
            || residuals.len() < n_corners
            || converged.len() < n_corners
        {
            return Err(CircuitError::Shape("HB status buffer is too short".into()));
        }
        let (kernel, _, w) = self.resolve_width(n_corners);
        let n_blocks = n_corners.div_ceil(w);
        let trace_entry = hb_trace_entry();
        iterations[..n_corners].fill(0);
        residuals[..n_corners].fill(f64::INFINITY);
        converged[..n_corners].fill(false);
        let mut fallback_cases = 0usize;
        let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");
        if !parallel {
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let rows = &corners[case0 * self.n_params..(case0 + real) * self.n_params];
                fallback_cases += with_worker(|wk| {
                    self.run_block(
                        kernel,
                        w,
                        real,
                        rows,
                        HbStart::DcOp,
                        None,
                        &mut out[case0 * self.n_hb..(case0 + real) * self.n_hb],
                        &mut iterations[case0..case0 + real],
                        &mut residuals[case0..case0 + real],
                        &mut converged[case0..case0 + real],
                        wk,
                    )
                })?;
            }
        } else {
            let out_ptr = SendPtr(out.as_mut_ptr());
            let it_ptr = SendPtr(iterations.as_mut_ptr());
            let res_ptr = SendPtr(residuals.as_mut_ptr());
            let conv_ptr = SendPtr(converged.as_mut_ptr());
            let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            let fallback_total = std::sync::atomic::AtomicUsize::new(0);
            let this = self;
            zym_core::for_each(n_blocks, |block| {
                if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                    return;
                }
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let rows = &corners[case0 * this.n_params..(case0 + real) * this.n_params];
                // SAFETY: every block owns a disjoint corner range of every
                // output array.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(
                        out_ptr.offset(case0 * this.n_hb).0,
                        real * this.n_hb,
                    )
                };
                let it_slice =
                    unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(case0).0, real) };
                let res_slice =
                    unsafe { std::slice::from_raw_parts_mut(res_ptr.offset(case0).0, real) };
                let conv_slice =
                    unsafe { std::slice::from_raw_parts_mut(conv_ptr.offset(case0).0, real) };
                let run = with_worker(|wk| {
                    this.run_block(
                        kernel,
                        w,
                        real,
                        rows,
                        HbStart::DcOp,
                        None,
                        out_slice,
                        it_slice,
                        res_slice,
                        conv_slice,
                        wk,
                    )
                });
                match run {
                    Ok(count) => {
                        fallback_total.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
                    }
                    Err(error) => {
                        if let Ok(mut slot) = failure.lock() {
                            slot.get_or_insert(error);
                        }
                    }
                }
            });
            if let Some(error) = failure.into_inner().unwrap_or(None) {
                return Err(error);
            }
            fallback_cases = fallback_total.load(std::sync::atomic::Ordering::Relaxed);
        }
        hb_trace_exit("batch", trace_entry);
        Ok(fallback_cases)
    }

    /// Zero-allocation batch solve. `out` receives `n_corners * N * K` values.
    ///
    /// The per-corner status arrays of the result are empty on this entry
    /// point; use [`HarmonicBalancePlan::solve_batch_into_with_status`] or
    /// [`HarmonicBalancePlan::solve_batch`] for those.
    pub fn solve_batch_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
    ) -> Result<HbBatchResult, CircuitError> {
        let n_blocks = n_corners.div_ceil(self.resolve_width(n_corners).2);
        let fallback_cases = HB_STATUS.with(|cell| {
            let mut status = cell.borrow_mut();
            let status = &mut *status;
            status.iterations.resize(n_corners.max(1), 0);
            status.residuals.resize(n_corners.max(1), f64::INFINITY);
            status.converged.resize(n_corners.max(1), false);
            self.solve_batch_into_with_status(
                corners,
                n_corners,
                out,
                &mut status.iterations,
                &mut status.residuals,
                &mut status.converged,
            )
        })?;
        let result = HB_STATUS.with(|cell| {
            let status = cell.borrow();
            HbBatchResult::aggregate(
                n_corners,
                fallback_cases,
                n_blocks,
                &status.iterations,
                &status.residuals,
                &status.converged,
                false,
            )
        });
        Ok(result)
    }
}

// ----------------------------------------------------------------------
// Adjoint entry points
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    /// Shared driver of both adjoint entry points.
    ///
    /// `out_probes` receives `[corner][probe * K]`; either `out_grads`
    /// (`[corner][param]`, one cotangent per corner) or `out_sens`
    /// (`[corner][probe * K][param]`, the full probe Jacobian) is filled.
    #[allow(clippy::too_many_arguments)]
    fn solve_adjoint_batch(
        &self,
        corners: &[f64],
        n_corners: usize,
        probes: &[usize],
        d_loss: Option<&[f64]>,
        out_probes: &mut [f64],
        out_grads: Option<&mut [f64]>,
        out_sens: Option<&mut [f64]>,
    ) -> Result<HbBatchResult, CircuitError> {
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
        let (n_params, n_probek) = (self.n_params, probes.len() * self.k);
        self.check_corners(corners, n_corners)?;
        self.check_probes(probes)?;
        if out_probes.len() < n_corners * n_probek {
            return Err(CircuitError::Shape(
                "HB probe output buffer is too short".into(),
            ));
        }
        if let Some(dl) = d_loss {
            if dl.len() < n_corners * n_probek {
                return Err(CircuitError::Shape(
                    "HB cotangent buffer is too short".into(),
                ));
            }
        }
        if let Some(grads) = out_grads.as_ref() {
            if grads.len() < n_corners * n_params {
                return Err(CircuitError::Shape(
                    "HB gradient output buffer is too short".into(),
                ));
            }
        }
        if let Some(sens) = out_sens.as_ref() {
            if sens.len() < n_corners * n_probek * n_params {
                return Err(CircuitError::Shape(
                    "HB sensitivity output buffer is too short".into(),
                ));
            }
        }
        let (kernel, _, w) = self.resolve_width(n_corners);
        let n_blocks = n_corners.div_ceil(w);
        if n_corners == 0 {
            return Ok(HbBatchResult {
                cases: 0,
                blocks: 0,
                ..HbBatchResult::default()
            });
        }
        let trace_entry = hb_trace_entry();
        let t_vjp = d_loss.is_some();
        let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");
        let out_ptr = SendPtr(out_probes.as_mut_ptr());
        let grads_ptr = out_grads.as_ref().map(|g| SendPtr(g.as_ptr() as *mut f64));
        let sens_ptr = out_sens.as_ref().map(|s| SendPtr(s.as_ptr() as *mut f64));
        let fallback_total = AtomicUsize::new(0);
        let converged_total = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
        let this = self;
        let run = |block: usize| {
            if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                return;
            }
            let case0 = block * w;
            let real = (n_corners - case0).min(w);
            let rows = &corners[case0 * n_params..(case0 + real) * n_params];
            let dl = d_loss.map(|dl| &dl[case0 * n_probek..(case0 + real) * n_probek]);
            // SAFETY: every block owns a disjoint corner range of every output
            // array.
            let probes_out = unsafe {
                std::slice::from_raw_parts_mut(out_ptr.offset(case0 * n_probek).0, real * n_probek)
            };
            let grads = grads_ptr.map(|ptr| unsafe {
                std::slice::from_raw_parts_mut(ptr.0.add(case0 * n_params), real * n_params)
            });
            let sens = sens_ptr.map(|ptr| unsafe {
                std::slice::from_raw_parts_mut(
                    ptr.0.add(case0 * n_probek * n_params),
                    real * n_probek * n_params,
                )
            });
            let run = with_worker(|wk| {
                this.adjoint_block(
                    kernel, w, real, rows, probes, dl, probes_out, grads, sens, wk,
                )
            });
            match run {
                Ok((converged, fallbacks, max_res)) => {
                    fallback_total.fetch_add(fallbacks, Relaxed);
                    converged_total.fetch_add(converged, Relaxed);
                    max_res_bits.fetch_max(max_res.to_bits(), Relaxed);
                }
                Err(error) => {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            }
        };
        if parallel {
            zym_core::for_each(n_blocks, run);
        } else {
            for block in 0..n_blocks {
                run(block);
            }
        }
        if let Some(error) = failure.into_inner().unwrap_or(None) {
            return Err(error);
        }
        let converged = converged_total.load(Relaxed);
        hb_trace_exit(if t_vjp { "vjp" } else { "sens" }, trace_entry);
        Ok(HbBatchResult {
            cases: n_corners,
            converged,
            failed: n_corners - converged,
            fallback_cases: fallback_total.load(Relaxed),
            blocks: n_blocks,
            iterations: Vec::new(),
            residuals: Vec::new(),
            converged_mask: Vec::new(),
            max_residual: f64::from_bits(max_res_bits.load(Relaxed)),
            avg_iterations: 0.0,
        })
    }

    /// Exact adjoint VJP of the converged periodic steady state.
    ///
    /// `corners` is `n_corners * param_count`, `probes` lists MNA unknowns,
    /// `d_loss` is `n_corners * (probes.len() * K)` cotangents in the packed
    /// `[c_0, c_1, s_1, ..., c_H, s_H]` order, `out_probes` receives the probe
    /// spectra (`n_corners * probes.len() * K`) and `out_grads` the parameter
    /// gradients (`n_corners * param_count`). The corner count is inferred
    /// from the buffer lengths. One transpose solve per corner; no heap
    /// allocation once the thread-local scratch is warm.
    ///
    /// The returned status carries `cases`, `converged` and `failed` only
    /// (the per-corner arrays stay empty); a corner whose forward solve did
    /// not converge writes NaN into its probe and gradient rows.
    pub fn solve_batch_vjp_into(
        &self,
        corners: &[f64],
        probes: &[usize],
        d_loss: &[f64],
        out_probes: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<HbBatchResult, CircuitError> {
        let n_corners = self.infer_corners(corners, d_loss.len(), probes.len() * self.k)?;
        self.solve_adjoint_batch(
            corners,
            n_corners,
            probes,
            Some(d_loss),
            out_probes,
            Some(out_grads),
            None,
        )
    }

    /// Exact full probe Jacobian `dX_probe / dp` of the periodic steady state.
    ///
    /// The output layout is `[corner][probe * K][param]`. `J(X*)` is factored
    /// once per block and reused by one transpose solve per probe harmonic, so
    /// the cost is `O(probes * K)` transpose solves and independent of the
    /// parameter count.
    pub fn solve_batch_sensitivities_into(
        &self,
        corners: &[f64],
        probes: &[usize],
        out_probes: &mut [f64],
        out_sensitivities: &mut [f64],
    ) -> Result<HbBatchResult, CircuitError> {
        let n_corners = self.infer_corners(corners, out_probes.len(), probes.len() * self.k)?;
        self.solve_adjoint_batch(
            corners,
            n_corners,
            probes,
            None,
            out_probes,
            None,
            Some(out_sensitivities),
        )
    }

    /// Allocating [`Self::solve_batch_vjp_into`] wrapper.
    pub fn solve_batch_vjp(
        &self,
        corners: &[f64],
        probes: &[usize],
        d_loss: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, HbBatchResult), CircuitError> {
        let n_probek = probes.len() * self.k;
        let n_corners = self.infer_corners(corners, d_loss.len(), n_probek)?;
        let mut out_probes = vec![0.0; n_corners * n_probek];
        let mut grads = vec![0.0; n_corners * self.n_params];
        let result =
            self.solve_batch_vjp_into(corners, probes, d_loss, &mut out_probes, &mut grads)?;
        Ok((out_probes, grads, result))
    }

    /// Allocating [`Self::solve_batch_sensitivities_into`] wrapper.
    pub fn solve_batch_sensitivities(
        &self,
        corners: &[f64],
        probes: &[usize],
    ) -> Result<(Vec<f64>, Vec<f64>, HbBatchResult), CircuitError> {
        let n_probek = probes.len() * self.k;
        let n_corners = self.infer_corners(corners, 0, n_probek)?;
        let mut out_probes = vec![0.0; n_corners * n_probek];
        let mut sens = vec![0.0; n_corners * n_probek * self.n_params];
        let result =
            self.solve_batch_sensitivities_into(corners, probes, &mut out_probes, &mut sens)?;
        Ok((out_probes, sens, result))
    }
}

// ----------------------------------------------------------------------
// Allocating wrappers and the warm-started RF sweep
// ----------------------------------------------------------------------

impl HarmonicBalancePlan {
    /// Allocating batch solve: the dense spectra (`n_corners * N * K`) plus
    /// the per-corner Newton status.
    pub fn solve_batch(
        &self,
        corners: &[f64],
        n_corners: usize,
    ) -> Result<(Vec<f64>, HbBatchResult), CircuitError> {
        let mut out = vec![0.0; n_corners * self.n_hb];
        let mut iterations = vec![0usize; n_corners];
        let mut residuals = vec![f64::INFINITY; n_corners];
        let mut converged = vec![false; n_corners];
        let fallback_cases = self.solve_batch_into_with_status(
            corners,
            n_corners,
            &mut out,
            &mut iterations,
            &mut residuals,
            &mut converged,
        )?;
        let result = HbBatchResult::aggregate(
            n_corners,
            fallback_cases,
            n_corners.div_ceil(self.resolve_width(n_corners).2),
            &iterations,
            &residuals,
            &converged,
            true,
        );
        Ok((out, result))
    }

    /// Solves one periodic steady state and returns its dense spectrum.
    pub fn solve_single(&self, params: &[f64]) -> Result<Vec<f64>, CircuitError> {
        let mut out = vec![0.0; self.n_hb];
        self.solve_single_into(params, &mut out)?;
        Ok(out)
    }

    /// Solves one periodic steady state into a caller buffer (`N * K` values).
    pub fn solve_single_into(
        &self,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<HbBatchResult, CircuitError> {
        if params.len() != self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.n_params,
                params.len()
            )));
        }
        self.solve_batch_into(params, 1, out)
    }

    /// One parallel chunk of a warm-started RF sweep.
    ///
    /// Every lane of a block is seeded with the converged spectrum of *its own*
    /// predecessor point `b W + l - 1`, extrapolated with the linear tangent
    /// `2 X(p) - X(p - 1)` when the last two points are close (the cheap
    /// sanity guard stands in for a residual test). Consecutive sweep points
    /// then converge in three to five iterations instead of restarting from
    /// the DC operating point.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn sweep_chunk(
        &self,
        kernel: RealKernel,
        w: usize,
        first_block: usize,
        end_block: usize,
        n_cases: usize,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        // Corner rows of one block live on the stack for any realistic
        // parameter count; the thread-local vector is only a fallback for a
        // pathological netlist with more than 64 corner parameters.
        let mut stack_rows = [0.0f64; 8 * 64];
        let len = w * self.n_params;
        if len <= stack_rows.len() {
            return self.sweep_blocks(
                kernel,
                w,
                first_block,
                end_block,
                n_cases,
                param_index,
                sweep_values,
                base_params,
                &mut stack_rows[..len],
                out,
                iterations,
                residuals,
                converged,
            );
        }
        HB_SWEEP.with(|cell| {
            let mut buffers = cell.borrow_mut();
            buffers.rows.clear();
            buffers.rows.resize(len, 0.0);
            self.sweep_blocks(
                kernel,
                w,
                first_block,
                end_block,
                n_cases,
                param_index,
                sweep_values,
                base_params,
                &mut buffers.rows[..],
                out,
                iterations,
                residuals,
                converged,
            )
        })
    }

    /// Marches one chunk of the sweep, block by block.
    #[allow(clippy::too_many_arguments)]
    fn sweep_blocks(
        &self,
        kernel: RealKernel,
        w: usize,
        first_block: usize,
        end_block: usize,
        n_cases: usize,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        rows: &mut [f64],
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        let (n_params, n_hb) = (self.n_params, self.n_hb);
        let case0 = first_block * w;
        with_worker(|wk| {
            let mut fallbacks = 0usize;
            for block in first_block..end_block {
                let block_case0 = block * w;
                let real = (n_cases - block_case0).min(w);
                for lane in 0..real {
                    let row = lane * n_params;
                    rows[row..row + n_params].copy_from_slice(base_params);
                    rows[row + param_index] = sweep_values[block_case0 + lane];
                }
                self.ensure_worker(wk, w);
                let offset = (block_case0 - case0) * n_hb;
                let first = block == first_block;
                if first {
                    let (outcome, count) = self.forward_block(
                        kernel,
                        w,
                        real,
                        &rows[..real * n_params],
                        HbStart::DcOp,
                        wk,
                    )?;
                    fallbacks += count;
                    self.extract(
                        real,
                        w,
                        &outcome,
                        &mut out[offset..offset + real * n_hb],
                        &mut iterations[block_case0 - case0..block_case0 - case0 + real],
                        &mut residuals[block_case0 - case0..block_case0 - case0 + real],
                        &mut converged[block_case0 - case0..block_case0 - case0 + real],
                        wk,
                    );
                    continue;
                }
                // Per-lane predecessor seed, written straight into the worker's
                // spectrum (no scratch buffer): lane `l` starts from the
                // converged spectrum of the point one stride back,
                // `pred = b W + l - W`, extrapolated with the linear tangent
                // `2 X(pred) - X(pred - W)` when the last two strides are
                // close. Only points before this block are solved, so the
                // stride is the distance to the lane's own previous value (the
                // immediately preceding point is still being solved by the
                // previous lane in this very block).
                {
                    let x = wk.x.as_mut_slice();
                    x[..n_hb * w].fill(0.0);
                    for lane in 0..real {
                        let pred = (block_case0 + lane).saturating_sub(w).max(case0);
                        let base = (pred - case0) * n_hb;
                        let prev = (pred >= case0 + w).then(|| (pred - w - case0) * n_hb);
                        let mut max_abs = 0.0f64;
                        let mut max_jump = 0.0f64;
                        if let Some(prev) = prev {
                            for i in 0..n_hb {
                                let value = out[base + i];
                                max_abs = max_abs.max(value.abs());
                                max_jump = max_jump.max((value - out[prev + i]).abs());
                            }
                        }
                        let tangent =
                            prev.is_some() && max_jump <= 0.5 * max_abs.max(f64::MIN_POSITIVE);
                        for i in 0..n_hb {
                            let value = out[base + i];
                            let seed = if tangent {
                                value + (value - out[prev.expect("guarded tangent") + i])
                            } else {
                                value
                            };
                            x[i * w + lane] = if seed.is_finite() { seed } else { value };
                        }
                    }
                }
                let (outcome, count) = self.forward_block(
                    kernel,
                    w,
                    real,
                    &rows[..real * n_params],
                    HbStart::Warm,
                    wk,
                )?;
                fallbacks += count;
                self.extract(
                    real,
                    w,
                    &outcome,
                    &mut out[offset..offset + real * n_hb],
                    &mut iterations[block_case0 - case0..block_case0 - case0 + real],
                    &mut residuals[block_case0 - case0..block_case0 - case0 + real],
                    &mut converged[block_case0 - case0..block_case0 - case0 + real],
                    wk,
                );
            }
            Ok(fallbacks)
        })
    }

    fn check_sweep_args(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &[f64],
    ) -> Result<(), CircuitError> {
        if param_index >= self.n_params {
            return Err(CircuitError::Shape(format!(
                "sweep parameter {param_index} out of range ({} parameters)",
                self.n_params
            )));
        }
        if base_params.len() != self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} base parameters, got {}",
                self.n_params,
                base_params.len()
            )));
        }
        if out.len() < sweep_values.len() * self.n_hb {
            return Err(CircuitError::Shape(
                "HB sweep output buffer is too short".into(),
            ));
        }
        Ok(())
    }

    /// Drives one sweep into explicit status buffers.
    #[allow(clippy::too_many_arguments)]
    fn sweep_driver(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        let n_cases = sweep_values.len();
        let (kernel, _, w) = self.resolve_width(n_cases);
        let n_blocks = n_cases.div_ceil(w);
        let n_hb = self.n_hb;
        iterations[..n_cases].fill(0);
        residuals[..n_cases].fill(f64::INFINITY);
        converged[..n_cases].fill(false);
        if n_cases == 0 {
            return Ok(0);
        }
        let n_chunks = if n_blocks <= 1 || cfg!(target_arch = "wasm32") {
            1
        } else {
            crate::dc_nonlinear::chunk_count(n_blocks)
        };
        let blocks_per_chunk = n_blocks.div_ceil(n_chunks);
        if n_chunks <= 1 {
            return self.sweep_chunk(
                kernel,
                w,
                0,
                n_blocks,
                n_cases,
                param_index,
                sweep_values,
                base_params,
                out,
                iterations,
                residuals,
                converged,
            );
        }
        let out_ptr = SendPtr(out.as_mut_ptr());
        let it_ptr = SendPtr(iterations.as_mut_ptr());
        let res_ptr = SendPtr(residuals.as_mut_ptr());
        let conv_ptr = SendPtr(converged.as_mut_ptr());
        let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
        let fallback_total = std::sync::atomic::AtomicUsize::new(0);
        let this = self;
        zym_core::for_each(n_chunks, |chunk| {
            if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                return;
            }
            let first = chunk * blocks_per_chunk;
            let end = ((chunk + 1) * blocks_per_chunk).min(n_blocks);
            if first >= end {
                return;
            }
            let case0 = first * w;
            let real_end = (end * w).min(n_cases);
            // SAFETY: every chunk owns a disjoint case range.
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    out_ptr.offset(case0 * n_hb).0,
                    (real_end - case0) * n_hb,
                )
            };
            let it_slice =
                unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(case0).0, real_end - case0) };
            let res_slice = unsafe {
                std::slice::from_raw_parts_mut(res_ptr.offset(case0).0, real_end - case0)
            };
            let conv_slice = unsafe {
                std::slice::from_raw_parts_mut(conv_ptr.offset(case0).0, real_end - case0)
            };
            match this.sweep_chunk(
                kernel,
                w,
                first,
                end,
                n_cases,
                param_index,
                sweep_values,
                base_params,
                out_slice,
                it_slice,
                res_slice,
                conv_slice,
            ) {
                Ok(count) => {
                    fallback_total.fetch_add(count, std::sync::atomic::Ordering::Relaxed);
                }
                Err(error) => {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(error);
                    }
                }
            }
        });
        if let Some(error) = failure.into_inner().unwrap_or(None) {
            return Err(error);
        }
        Ok(fallback_total.load(std::sync::atomic::Ordering::Relaxed))
    }

    /// Warm-started 1-D RF sweep: `sweep_values[i]` replaces parameter
    /// `param_index` while all other parameters stay at `base_params`.
    ///
    /// The ordered sweep is split into as many contiguous chunks as there are
    /// workers. Inside a chunk every point warm-starts from its own predecessor
    /// (plus a guarded linear tangent), so a dense power sweep converges in
    /// three to five iterations per point with no cold restart. `out` receives
    /// the dense spectra (`n_cases * N * K`); this entry point allocates
    /// nothing once each worker's thread-local scratch is warm and, like
    /// [`Self::solve_batch_into`], leaves the per-corner status arrays of the
    /// result empty — use [`Self::solve_sweep_into_with_status`] or
    /// [`Self::solve_sweep`] for those.
    pub fn solve_sweep_into(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
    ) -> Result<HbBatchResult, CircuitError> {
        self.check_sweep_args(param_index, sweep_values, base_params, out)?;
        let n_cases = sweep_values.len();
        let trace_entry = hb_trace_entry();
        let result = HB_STATUS.with(|cell| {
            let mut status = cell.borrow_mut();
            let status = &mut *status;
            status.iterations.resize(n_cases.max(1), 0);
            status.residuals.resize(n_cases.max(1), f64::INFINITY);
            status.converged.resize(n_cases.max(1), false);
            let fallbacks = self.sweep_driver(
                param_index,
                sweep_values,
                base_params,
                out,
                &mut status.iterations,
                &mut status.residuals,
                &mut status.converged,
            )?;
            let (_, _, w) = self.resolve_width(n_cases);
            Ok::<HbBatchResult, CircuitError>(HbBatchResult::aggregate(
                n_cases,
                fallbacks,
                n_cases.div_ceil(w),
                &status.iterations[..n_cases],
                &status.residuals[..n_cases],
                &status.converged[..n_cases],
                false,
            ))
        })?;
        hb_trace_exit("sweep", trace_entry);
        Ok(result)
    }

    /// [`Self::solve_sweep_into`] with caller-owned per-corner status buffers
    /// and a result that carries them.
    pub fn solve_sweep_into_with_status(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<HbBatchResult, CircuitError> {
        self.check_sweep_args(param_index, sweep_values, base_params, out)?;
        let n_cases = sweep_values.len();
        if iterations.len() < n_cases || residuals.len() < n_cases || converged.len() < n_cases {
            return Err(CircuitError::Shape(
                "HB sweep status buffer is too short".into(),
            ));
        }
        let trace_entry = hb_trace_entry();
        let fallback_cases = self.sweep_driver(
            param_index,
            sweep_values,
            base_params,
            out,
            iterations,
            residuals,
            converged,
        )?;
        hb_trace_exit("sweep", trace_entry);
        let (_, _, w) = self.resolve_width(n_cases);
        Ok(HbBatchResult::aggregate(
            n_cases,
            fallback_cases,
            n_cases.div_ceil(w),
            &iterations[..n_cases],
            &residuals[..n_cases],
            &converged[..n_cases],
            true,
        ))
    }

    /// Allocating [`Self::solve_sweep_into`] wrapper that keeps the per-corner
    /// Newton status in the result.
    pub fn solve_sweep(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
    ) -> Result<(Vec<f64>, HbBatchResult), CircuitError> {
        let n_cases = sweep_values.len();
        self.check_sweep_args(
            param_index,
            sweep_values,
            base_params,
            &vec![0.0; n_cases * self.n_hb],
        )?;
        let mut out = vec![0.0; n_cases * self.n_hb];
        let mut iterations = vec![0usize; n_cases];
        let mut residuals = vec![f64::INFINITY; n_cases];
        let mut converged = vec![false; n_cases];
        let result = self.solve_sweep_into_with_status(
            param_index,
            sweep_values,
            base_params,
            &mut out,
            &mut iterations,
            &mut residuals,
            &mut converged,
        )?;
        Ok((out, result))
    }
}

// ----------------------------------------------------------------------
// Netlist entry points
// ----------------------------------------------------------------------

/// Builds the symbolic SPICE SIN `v_offset + v_amp * sin(2 pi f t)` as a
/// [`Waveform::Expr`] over the netlist time symbol.
fn sine_wave_expr(
    netlist: &NonlinearNetlist,
    v_offset: ExprId,
    v_amp: ExprId,
    freq_hz: f64,
) -> Waveform {
    let arena = netlist.arena();
    let rk = RegionKind::Base;
    let time = netlist.time_symbol();
    let time_expr = arena.intern_sym(rk, time);
    let rate = number_expr(arena, std::f64::consts::TAU * freq_hz);
    let angle = arena.mul(rk, &[time_expr, rate]);
    let sine = arena.intern_fun(rk, zym_core::FunKind::Sin, &[angle]);
    let value = arena.add(rk, &[v_offset, arena.mul(rk, &[v_amp, sine])]);
    Waveform::Expr {
        expr: value,
        time_sym: time,
    }
}

/// DC value of a symbolic sine offset: zero, a bare parameter symbol or a
/// constant reach the DC plan exactly; a compound expression holds `0`
/// because the DC plan takes `Sym` or a number.
fn sine_offset_dc(netlist: &NonlinearNetlist, v_offset: ExprId) -> crate::netlist::ElemValue {
    let arena = netlist.arena();
    let node = arena.node(v_offset);
    if node.op() == zym_core::Op::Sym {
        return crate::netlist::ElemValue::Sym(SymbolId(node.payload));
    }
    match zym_jit::eval_f64(arena, v_offset) {
        Ok(value) if value.is_finite() => crate::netlist::ElemValue::Numeric(value),
        _ => crate::netlist::ElemValue::Numeric(0.0),
    }
}

impl NonlinearNetlist {
    /// Compiles a Harmonic Balance plan for `harmonics` harmonics of `f0`
    /// (default [`HbConfig`]).
    pub fn compile_hb_plan(
        &self,
        f0: f64,
        harmonics: usize,
    ) -> Result<HarmonicBalancePlan, CircuitError> {
        HarmonicBalancePlan::compile(self, &HbConfig::new(f0, harmonics))
    }

    /// Compiles a Harmonic Balance plan from a full configuration.
    pub fn compile_hb_plan_with_config(
        &self,
        config: &HbConfig,
    ) -> Result<HarmonicBalancePlan, CircuitError> {
        HarmonicBalancePlan::compile(self, config)
    }

    /// Adds a SPICE SIN voltage source `v_offset + v_amp * sin(2 pi f t)` with
    /// symbolic offset / amplitude expressions (per-corner parameters).
    ///
    /// The source has no closed-form waveform, so it is driven through one
    /// compiled [`Waveform::Expr`] whose parameter partials feed the adjoint.
    /// At DC the element holds `v_offset` (zero, a bare parameter symbol or a
    /// constant exactly; a compound expression holds `0`), so the DC plan and
    /// the HB warm start see the right bias.
    pub fn add_vsrc_sine_expr(
        &mut self,
        p: NodeId,
        n: NodeId,
        v_offset: ExprId,
        v_amp: ExprId,
        freq_hz: f64,
    ) -> usize {
        let dc = sine_offset_dc(self, v_offset);
        let index = self.add_vsrc(p, n, dc);
        self.push_waveform(index, sine_wave_expr(self, v_offset, v_amp, freq_hz));
        index
    }

    /// Adds a SPICE SIN current source `i_offset + i_amp * sin(2 pi f t)` with
    /// symbolic offset / amplitude expressions; the DC value follows the same
    /// rule as [`NonlinearNetlist::add_vsrc_sine_expr`].
    pub fn add_isrc_sine_expr(
        &mut self,
        p: NodeId,
        n: NodeId,
        i_offset: ExprId,
        i_amp: ExprId,
        freq_hz: f64,
    ) -> usize {
        let dc = sine_offset_dc(self, i_offset);
        let index = self.add_isrc(p, n, dc);
        self.push_waveform(index, sine_wave_expr(self, i_offset, i_amp, freq_hz));
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parametric diode detector (symbolic drive, diode current + charge).
    fn detector() -> (NonlinearNetlist, [f64; 3]) {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let out = net.node("out");
        let amp = net.param("amp");
        let is = net.param("is");
        let tt = net.param("tt");
        let expr =
            |net: &NonlinearNetlist, sym: SymbolId| net.arena().intern_sym(RegionKind::Base, sym);
        net.add_vsrc_sine_expr(vin, GND, ExprId::ZERO, expr(&net, amp), 1.0e6);
        net.add_resistor(vin, out, 1.0e3);
        net.add_diode_with_cap(
            out,
            GND,
            expr(&net, is),
            2.0 * 0.025_852,
            2.0e-12,
            0.7,
            0.35,
            0.5,
            expr(&net, tt),
        )
        .expect("diode");
        net.add_capacitor(out, GND, 47e-12);
        (net, [0.6, 1.0e-14, 0.5e-9])
    }

    fn noise(seed: u64) -> f64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// `J` and `J^T` column by column on the scalar kernel: every entry of the
    /// transposed product is the mirrored entry of the forward product,
    /// including the DC row / column weights (`E^T` is not `D`).
    #[test]
    fn dense_jacobian_and_transpose_agree() {
        let (net, params) = detector();
        let config = HbConfig::new(1.0e6, 3)
            .with_linear_solver(HbLinearSolver::Gmres)
            .with_simd(SimdMode::Off);
        let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
        let (kernel, w) = (plan.kernel, plan.w);
        let (x0, status) = plan.solve_batch(&params, 1).expect("solve");
        assert_eq!(status.converged, 1);
        let n = plan.n_hb;
        with_worker(|wk| {
            plan.ensure_worker(wk, w);
            plan.prepare_block(&plan.fft, kernel, w, 1, &params, wk)
                .expect("prepare");
            {
                let x = wk.x.as_mut_slice();
                x[..n].copy_from_slice(&x0);
            }
            plan.eval_time_state(&plan.fft, kernel, w, 1, wk)
                .expect("time state");
            let mut j = vec![vec![0.0; n]; n];
            let mut jt = vec![vec![0.0; n]; n];
            for c in 0..n {
                let mut e = vec![0.0; n];
                e[c] = 1.0;
                let mut col = vec![0.0; n];
                let mut row = vec![0.0; n];
                let HbWorker {
                    dvt,
                    sample,
                    sample2,
                    spec,
                    spec2,
                    w_nl,
                    tout,
                    zero,
                    lin_coeff,
                    ..
                } = wk;
                let mut time = TimeCtx {
                    dvt,
                    sample,
                    sample2,
                    spec,
                    spec2,
                    w_nl,
                    tout,
                    zero,
                };
                plan.jvp(
                    &plan.fft,
                    kernel,
                    w,
                    false,
                    &e,
                    &mut col,
                    &mut time,
                    lin_coeff.as_slice(),
                );
                plan.jvp(
                    &plan.fft,
                    kernel,
                    w,
                    true,
                    &e,
                    &mut row,
                    &mut time,
                    lin_coeff.as_slice(),
                );
                for r in 0..n {
                    j[r][c] = col[r];
                    jt[r][c] = row[r];
                }
            }
            // Scale-free: compare against the largest entry of the block.
            let top = j
                .iter()
                .flatten()
                .chain(jt.iter().flatten())
                .map(|v| v.abs())
                .fold(0.0f64, f64::max);
            let mut worst = 0.0f64;
            for r in 0..n {
                for c in 0..n {
                    worst = worst.max((j[r][c] - jt[c][r]).abs());
                }
            }
            assert!(worst < 1e-13 * top, "asymmetry {worst:e} (scale {top:e})");
        });
    }

    /// `<u, J v> == <v, J^T u>` for the matrix-free products, and the direct
    /// solver's assembled Jacobian is the same operator `J`.
    #[test]
    fn transpose_jvp_is_the_adjoint_of_the_jvp_and_of_the_assembled_jacobian() {
        let (net, params) = detector();
        for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
            for mode in [SimdMode::Off, SimdMode::Avx2, SimdMode::Avx512] {
                let config = HbConfig::new(1.0e6, 5)
                    .with_linear_solver(solver)
                    .with_simd(mode);
                let plan = HarmonicBalancePlan::compile(&net, &config).expect("plan");
                let (kernel, w) = (plan.kernel, plan.w);
                if !dc_simd::available(kernel) || plan.fft.lanes() != w {
                    continue;
                }
                let (x0, status) = plan.solve_batch(&params, 1).expect("solve");
                assert_eq!(status.converged, 1);
                let n = plan.n_hb * w;
                with_worker(|wk| {
                    plan.ensure_worker(wk, w);
                    plan.prepare_block(&plan.fft, kernel, w, 1, &params, wk)
                        .expect("prepare");
                    {
                        let x = wk.x.as_mut_slice();
                        for i in 0..plan.n_hb {
                            for lane in 0..w {
                                x[i * w + lane] = x0[i];
                            }
                        }
                    }
                    plan.eval_time_state(&plan.fft, kernel, w, 1, wk)
                        .expect("time state");
                    let v: Vec<f64> = (0..n).map(|i| noise(i as u64 + 3)).collect();
                    let u: Vec<f64> = (0..n).map(|i| noise(i as u64 + 77)).collect();
                    let (mut jv, mut jtu) = (vec![0.0; n], vec![0.0; n]);
                    let dot = |a: &[f64], b: &[f64]| -> f64 {
                        hb_dot_lane(kernel, w, plan.n_hb, a, b)[0]
                    };
                    {
                        let HbWorker {
                            dvt,
                            sample,
                            sample2,
                            spec,
                            spec2,
                            w_nl,
                            tout,
                            zero,
                            lin_coeff,
                            ..
                        } = wk;
                        let mut time = TimeCtx {
                            dvt,
                            sample,
                            sample2,
                            spec,
                            spec2,
                            w_nl,
                            tout,
                            zero,
                        };
                        plan.jvp(
                            &plan.fft,
                            kernel,
                            w,
                            false,
                            &v,
                            &mut jv,
                            &mut time,
                            lin_coeff.as_slice(),
                        );
                        plan.jvp(
                            &plan.fft,
                            kernel,
                            w,
                            true,
                            &u,
                            &mut jtu,
                            &mut time,
                            lin_coeff.as_slice(),
                        );
                    }
                    let (lhs, rhs) = (dot(&u, &jv), dot(&v, &jtu));
                    assert!(
                        (lhs - rhs).abs() <= 1e-13 * (lhs.abs() + rhs.abs()),
                        "{solver:?} {mode:?}: duality {lhs:e} vs {rhs:e}"
                    );
                    if let Some(lu) = &plan.lu {
                        plan.assemble_jacobian(&plan.fft, kernel, w, wk);
                        let vals = wk.vals.as_slice();
                        let mut assembled = vec![0.0; plan.n_hb * w];
                        for &(r, c, slot) in &lu.plan.input_map {
                            for lane in 0..w {
                                assembled[r * w + lane] += vals[slot * w + lane] * v[c * w + lane];
                            }
                        }
                        let scale: f64 = jv.iter().map(|x| x.abs()).fold(0.0, f64::max);
                        let mut worst = 0.0f64;
                        for i in 0..plan.n_hb * w {
                            worst = worst.max((assembled[i] - jv[i]).abs());
                        }
                        assert!(
                            worst < 1e-11 * scale,
                            "{solver:?} {mode:?}: assembled Jacobian differs by {worst:e} \
                             (scale {scale:e})"
                        );
                    }
                });
            }
        }
    }
}
