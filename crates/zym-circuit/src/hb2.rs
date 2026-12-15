//! Compiled Two-Tone Harmonic Balance (`TwoToneHbPlan`) — RF intermodulation,
//! mixer conversion, and exact $O(1)$ adjoints over the 2D frequency torus.
//!
//! Represents every MNA unknown on the 2-torus `(theta_1, theta_2)` in the
//! canonical real half-spectrum basis [`crate::hb2_fft::RealFft2DPlan`] with
//! `K = 1 + 2 |S^+|` real coefficients per unknown (`[c_{0,0}, c_0, s_0, ...]`).
//! Supports both [`TwoToneTruncation::Diamond`] (`|k1| + |k2| <= H`) for PA/LNA
//! `IMD3 / OIP3 / IIP3 / P1dB` and [`TwoToneTruncation::Box`] (`|k1| <= H1,
//! |k2| <= H2`) for strong-LO + moderate-RF mixers.
//!
//! Architecture:
//! * **Matrix-free restarted GMRES** over the exact discrete 2D residual
//!   `R(X; p) = (Y_lin + Omega_2 M) X + I_nl(X) + Omega_2 Q_nl(X) - b(p)`
//!   with active-node 2D FFT grouping (`O(active nodes)` FFTs per JVP);
//! * **Zero-FFT block-diagonal 2D preconditioner** using `zym-linalg` real &
//!   complex `SparseLuPlan` on the $N \times N$ MNA sparsity pattern;
//! * **Dual-axis SIMD + C12h/C13 device templating**: single corners pack
//!   all `M_1 * M_2` torus samples across native AVX-512 (`W=8`) / AVX2 (`W=4`)
//!   JIT lanes while keeping `W=1` 2D FFT/GMRES; multi-corner batches run `W`-wide
//!   lockstep across corners + persistent pool parallelism;
//! * **Exact $O(1)$ adjoint** via matrix-free transpose GMRES (`J(X*)^T lambda =
//!   dL/dX*`) reusing the converged preconditioner via `solve_transpose_into` /
//!   `solve_transpose_complex_perm_csr_into`, exact discrete dual `D_2^T`, and
//!   sample-vectorized parameter partials.
//!
//! Hot loops (`solve_batch_into`, `solve_sweep_into`, `solve_batch_vjp_into`,
//! `solve_vjp_from_spectrum_into`) perform **zero heap allocations** once warm.

use std::collections::{BTreeSet, HashMap};

use zym_core::{ExprId, SimdMode, SymbolId};
use zym_linalg::{compile_with_ordering, markowitz_order, safe_pivot_order};

use crate::ac_simd::AlignedBuf;
use crate::adjoint::ParamDeriv;
use crate::dc_nonlinear::{
    compile_linear_stamps, elem_lin_value, LinValue, LinearStamp, NonlinearDcPlan,
    NonlinearNetlist, ReactiveStamps, RhsStamp, RhsValue,
};
use crate::dc_simd::RealKernel;
use crate::hb::{
    eval_time_prog, givens, hb_env_mode, hb_kernel, inf_norm, lane_mask, lane_sqrt,
    mutual_param_slots, output_rows, param_deriv_factor, param_derivs, port_voltage,
    register_param, resolve_lin, set_out_ptrs, set_ptrs, unknown_of, CurPartial, HbInput, HbMutual,
    HbProgram, LuTables, NlPort, NlSpec, QPartial, SendPtr, StaticSource, StatusBufs, HB_TPL_FWD,
};
use crate::hb2_fft::RealFft2DPlan;
pub use crate::hb2_fft::{
    default_two_tone_samples, minimal_two_tone_samples, ToneSlot, TwoToneTruncation,
};
use crate::hb_kernels::{
    hb_axpy_lane, hb_contract_samples, hb_dot_lane, hb_linear_residual, hb_mac_samples,
    hb_rotate_transpose, hb_scale_lane, HbLinStamp, HbNlDeriv,
};
use crate::netlist::{ElemValue, Element};
use crate::transient::Waveform;
use crate::{CircuitError, DcSolveConfig, NodeId, GND};

const RESCUE_STEPS: [f64; 5] = [0.1, 0.25, 0.5, 0.75, 1.0];
const RESCUE_REFINEMENTS: usize = 16;
const NODE_SYM_PREFIX: &str = "__zym_dc_v";

// ----------------------------------------------------------------------
// Public Configuration, Excitation, Result & Linearity Report Types
// ----------------------------------------------------------------------

/// Explicit multi-tone excitation attached to an independent `Vsrc` or `Isrc`
/// at harmonic pair `(k1, k2)` (`f = k1 * f1 + k2 * f2`).
///
/// Represents `cos_amp * cos(2*pi*(k1*f1 + k2*f2)*t) + sin_amp * sin(...)`.
/// Both `cos_amp` and `sin_amp` support numeric constants or symbolic
/// parameters / expressions for exact VJP differentiation (e.g. `d(OIP3)/d(V_rf1)`).
/// Static DC biases stay on the netlist's `Vsrc` / `Isrc` elements.
#[derive(Clone, Debug)]
pub struct TwoToneSource {
    /// Element index of the independent `Vsrc` or `Isrc` in [`NonlinearNetlist`].
    pub source_idx: usize,
    /// Integer harmonic of `f1`.
    pub k1: isize,
    /// Integer harmonic of `f2`.
    pub k2: isize,
    /// Cosine amplitude (`Numeric`, `Rational`, `Sym`, or `Expr`).
    pub cos_amp: ElemValue,
    /// Sine amplitude (`Numeric`, `Rational`, `Sym`, or `Expr`).
    pub sin_amp: ElemValue,
}

impl TwoToneSource {
    /// Creates a two-tone source term at `(k1, k2)` with explicit cosine and sine amplitudes.
    pub fn new(
        source_idx: usize,
        k1: isize,
        k2: isize,
        cos_amp: impl Into<ElemValue>,
        sin_amp: impl Into<ElemValue>,
    ) -> Self {
        Self {
            source_idx,
            k1,
            k2,
            cos_amp: cos_amp.into(),
            sin_amp: sin_amp.into(),
        }
    }

    /// Creates a pure cosine tone `cos_amp * cos(2*pi*(k1*f1 + k2*f2)*t)`.
    pub fn cos(source_idx: usize, k1: isize, k2: isize, cos_amp: impl Into<ElemValue>) -> Self {
        Self::new(source_idx, k1, k2, cos_amp, 0.0)
    }

    /// Creates a pure sine tone `sin_amp * sin(2*pi*(k1*f1 + k2*f2)*t)`.
    pub fn sin(source_idx: usize, k1: isize, k2: isize, sin_amp: impl Into<ElemValue>) -> Self {
        Self::new(source_idx, k1, k2, 0.0, sin_amp)
    }
}

/// Configuration of one [`TwoToneHbPlan`].
#[derive(Clone, Debug)]
pub struct TwoToneHbConfig {
    /// First fundamental frequency in Hz (`> 0`).
    pub f1: f64,
    /// Second fundamental frequency in Hz (`> 0`).
    pub f2: f64,
    /// 2D spectrum truncation geometry (`Diamond` or `Box`).
    pub truncation: TwoToneTruncation,
    /// Explicit multi-tone excitations (`Vsrc` / `Isrc`). Any `Waveform::Sine`
    /// or `Waveform::Dc` already attached to the netlist is also imported
    /// automatically when its frequency matches a retained `(k1, k2)` pair.
    pub tone_sources: Vec<TwoToneSource>,
    /// Optional power-of-two sample count along axis 1 (`None` -> alias-free default).
    pub n_samples_1: Option<usize>,
    /// Optional power-of-two sample count along axis 2 (`None` -> alias-free default).
    pub n_samples_2: Option<usize>,
    pub max_iters: usize,
    pub abs_tol_v: f64,
    pub rel_tol_v: f64,
    pub abs_tol_i: f64,
    pub max_step_v: f64,
    pub gmin: f64,
    pub dc_warm_start: bool,
    pub enable_continuation: bool,
    pub gmres_restart: usize,
    pub gmres_tol: f64,
    pub gmres_max_iters: usize,
    pub simd: SimdMode,
}

impl Default for TwoToneHbConfig {
    fn default() -> Self {
        Self {
            f1: 2.400e9,
            f2: 2.401e9,
            truncation: TwoToneTruncation::Diamond { order: 5 },
            tone_sources: Vec::new(),
            n_samples_1: None,
            n_samples_2: None,
            max_iters: 50,
            abs_tol_v: 1e-9,
            rel_tol_v: 1e-6,
            abs_tol_i: 1e-11,
            max_step_v: 2.0,
            gmin: 1e-12,
            dc_warm_start: true,
            enable_continuation: true,
            gmres_restart: 30,
            gmres_tol: 1e-9,
            gmres_max_iters: 150,
            simd: SimdMode::Auto,
        }
    }
}

impl TwoToneHbConfig {
    /// Builds a configuration for fundamentals `(f1, f2)` in Hz and `truncation`.
    pub fn new(f1: f64, f2: f64, truncation: TwoToneTruncation) -> Self {
        Self {
            f1,
            f2,
            truncation,
            ..Self::default()
        }
    }

    /// Sets explicit [`TwoToneSource`] drives.
    pub fn with_tone_sources(mut self, tone_sources: Vec<TwoToneSource>) -> Self {
        self.tone_sources = tone_sources;
        self
    }

    /// Overrides the SIMD backend.
    pub fn with_simd(mut self, simd: SimdMode) -> Self {
        self.simd = simd;
        self
    }

    /// Overrides torus sample dimensions `(M_1, M_2)`.
    pub fn with_n_samples(mut self, n1: usize, n2: usize) -> Self {
        self.n_samples_1 = Some(n1);
        self.n_samples_2 = Some(n2);
        self
    }

    /// Overrides GMRES parameters `(restart, tol, max_iters)`.
    pub fn with_gmres(mut self, restart: usize, tol: f64, max_iters: usize) -> Self {
        self.gmres_restart = restart;
        self.gmres_tol = tol;
        self.gmres_max_iters = max_iters;
        self
    }
}

/// Aggregate and per-corner status of one Two-Tone HB batch solve.
#[derive(Clone, Debug, Default)]
pub struct TwoToneBatchResult {
    pub cases: usize,
    pub converged: usize,
    pub failed: usize,
    /// Corners that needed single-lane tone-ramping continuation rescue.
    pub fallback_cases: usize,
    /// Lockstep blocks the batch was split into.
    pub blocks: usize,
    pub iterations: Vec<usize>,
    pub residuals: Vec<f64>,
    pub converged_mask: Vec<bool>,
    pub max_residual: f64,
    pub avg_iterations: f64,
}

impl TwoToneBatchResult {
    /// Whether every corner converged.
    pub fn all_converged(&self) -> bool {
        self.failed == 0
    }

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
            }
        }
        result.max_residual = max_residual;
        result.avg_iterations = if cases == 0 {
            0.0
        } else {
            total / cases as f64
        };
        result
    }
}

/// Two-tone RF linearity metrics extracted from `(1, 0)`, `(0, 1)`, `(2, -1)`, `(-1, 2)`.
///
/// Uses standard RF conventions:
/// * `im3_dbc = P_im3_avg - P_fund_avg` (negative dBc, e.g. `-60.0`);
/// * `oip3_dbm = P_fund_avg + 0.5 * (P_fund_avg - P_im3_avg) = P_fund_avg - 0.5 * im3_dbc`;
/// * `iip3_dbm = pin_dbm + 0.5 * (P_fund_avg - P_im3_avg) = pin_dbm - 0.5 * im3_dbc`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Imd3Report {
    pub p_fund1_dbm: f64,
    pub p_fund2_dbm: f64,
    pub p_im3_low_dbm: f64,
    pub p_im3_high_dbm: f64,
    pub im3_dbc: f64,
    pub oip3_dbm: f64,
    pub iip3_dbm: f64,
}

// ----------------------------------------------------------------------
// Internal Compiled Structures
// ----------------------------------------------------------------------

#[derive(Clone, Debug)]
enum ToneAmp {
    Const(f64),
    Param(u32),
    Expr(u32),
}

#[derive(Clone, Debug)]
struct TonePartial {
    param: u32,
    out_idx: u32,
}

#[derive(Clone, Debug)]
struct CompiledTone {
    rows: Vec<(u32, f64)>,
    cos_idx: usize,
    sin_idx: Option<usize>,
    sin_sign: f64,
    cos_amp: ToneAmp,
    sin_amp: ToneAmp,
    cos_partials: Vec<TonePartial>,
    sin_partials: Vec<TonePartial>,
}

#[derive(Clone, Debug)]
struct ParamLin2 {
    row: u32,
    col: u32,
    reactive: bool,
    sign: f64,
    derivs: Vec<ParamDeriv>,
    scaled: Option<(u32, f64)>,
}

/// Grouped nonlinear output contributions for one unique `(MNA row, reactive)` pair.
/// Ensures forward residual, forward JVP, and transpose JVP run at most one 2D FFT
/// per active output row rather than per device instance.
#[derive(Clone, Debug)]
struct ActiveOutRow {
    row: u32,
    /// `(nl_spec_idx, row_sign)` pairs writing to this MNA row.
    specs: Vec<(u32, f64)>,
}

/// Grouped nonlinear derivative pullback contributions onto one unique `nl_nodes[node_pos]`.
#[derive(Clone, Debug)]
struct NodePullbackTerm {
    /// Index into `derivs`.
    deriv_idx: u32,
    /// Index into `active_cur_rows` or `active_chg_rows`.
    active_row_idx: u32,
    /// `true` if `active_chg_rows`, `false` if `active_cur_rows`.
    reactive: bool,
    /// Combined `row_sign * port_sign`.
    sign: f64,
}

/// Preconditioner slot descriptor for the $N \times N$ MNA matrix.
#[derive(Clone, Copy, Debug)]
struct PreLinSlot {
    slot: u32,
    coeff_idx: u32,
    reactive: bool,
}

#[derive(Clone, Debug)]
struct PreNlBlockSlot {
    slot: u32,
    cur_targets: Vec<(u32, f64)>,
    q_targets: Vec<(u32, f64)>,
}

#[derive(Clone)]
struct Preconditioner2D {
    tables: LuTables,
    lin_slots: Vec<PreLinSlot>,
    gmin_diag_slots: Vec<u32>,
    nl_slots: Vec<PreNlBlockSlot>,
}

/// Compiled Two-Tone Harmonic Balance plan.
#[derive(Clone)]
pub struct TwoToneHbPlan {
    cfg: TwoToneHbConfig,
    n: usize,
    p_count: usize,
    k: usize,
    m1: usize,
    m2: usize,
    m: usize,
    n_hb: usize,
    /// `[0.0, omega_p0, omega_p1, ...]` of length `p_count + 1` (signed `2*pi*(k1*f1 + k2*f2)`).
    omega: Vec<f64>,
    kernel: RealKernel,
    w: usize,
    jit_kernel: RealKernel,
    fft: RealFft2DPlan,
    fft_scalar: RealFft2DPlan,
    fft_avx2: Option<RealFft2DPlan>,

    // Linear + reactive + mutual stamps
    lin_stamps: Vec<HbLinStamp>,
    lin_stamps_t: Vec<HbLinStamp>,
    lin_values: Vec<(LinValue, f64)>,
    n_lin: usize,
    param_lin: Vec<ParamLin2>,
    mutual_lin: Vec<HbMutual>,

    // Nonlinear evaluation (inline + C12h/C13 templated)
    nl_nodes: Vec<u32>,
    inputs: Vec<HbInput>,
    nl_prog: HbProgram,
    nl_charge_prog: HbProgram,
    nl_charge_offset: usize,
    nl_n_outs: usize,
    nl_specs: Vec<NlSpec>,
    derivs: Vec<HbNlDeriv>,
    templated_forward: Option<crate::device_template::TemplatedForward>,
    templated_charge: Option<crate::device_template::HbTemplatedCharge>,
    templated_partials: Option<crate::device_template::TemplatedHbPartials>,
    node_row: Vec<u32>,
    tpl_n_params: usize,

    // Active row/node grouping for O(active nodes) 2D FFTs in JVP & residual
    active_cur_rows: Vec<ActiveOutRow>,
    active_chg_rows: Vec<ActiveOutRow>,
    node_pullback: Vec<Vec<NodePullbackTerm>>,
    spec_to_cur_row: Vec<Vec<(u32, f64)>>,
    spec_to_chg_row: Vec<Vec<(u32, f64)>>,

    // Block-diagonal 2D harmonic preconditioner
    pre: Preconditioner2D,

    // Sources
    static_sources: Vec<StaticSource>,
    compiled_tones: Vec<CompiledTone>,
    tone_prog: HbProgram,
    tone_inputs: Vec<HbInput>,

    // Parameter partials (inline fallback for non-templated devices)
    pt_prog: HbProgram,
    cur_partials: Vec<CurPartial>,
    q_partials: Vec<QPartial>,

    // Parameters & DC warm start
    param_names: Vec<String>,
    param_symbols: Vec<SymbolId>,
    n_params: usize,
    dc: Option<NonlinearDcPlan>,
    dc_param_map: Vec<u32>,
}

impl std::fmt::Debug for TwoToneHbPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoToneHbPlan")
            .field("unknowns", &self.n)
            .field("truncation", &self.cfg.truncation)
            .field("spectrum_len", &self.k)
            .field("sample_shape", &(self.m1, self.m2))
            .field("params", &self.n_params)
            .field("precond_slots", &self.pre.tables.plan.n_slots)
            .finish()
    }
}

// ----------------------------------------------------------------------
// Per-Thread Scratch Buffers (Zero Allocations After Warm-Up)
// ----------------------------------------------------------------------

#[derive(Default)]
struct Hb2Worker {
    x: AlignedBuf,
    x_save: AlignedBuf,
    x_prev: AlignedBuf,
    x_bak: AlignedBuf,
    vjp_x_aos: AlignedBuf,
    r: AlignedBuf,
    dx: AlignedBuf,
    dstep: AlignedBuf,
    b_hat: AlignedBuf,
    b_dc: AlignedBuf,
    b_ac: AlignedBuf,
    vt: AlignedBuf,
    dvt: AlignedBuf,
    tout: AlignedBuf,
    ptout: AlignedBuf,
    tone_out: AlignedBuf,
    w_cur_row: AlignedBuf,
    w_chg_row: AlignedBuf,
    w_nl: AlignedBuf,
    sample: AlignedBuf,
    sample2: AlignedBuf,
    zero: AlignedBuf,
    spec: AlignedBuf,
    spec2: AlignedBuf,
    params_pad: AlignedBuf,
    lin_coeff: AlignedBuf,
    grad: AlignedBuf,
    lambda: AlignedBuf,
    la: AlignedBuf,
    lb: AlignedBuf,
    jit_vars: AlignedBuf,
    jit_outs: AlignedBuf,
    pt_vars: AlignedBuf,
    pt_outs: AlignedBuf,
    tone_vars: AlignedBuf,
    tone_outs: AlignedBuf,
    var_ptrs: Vec<*const f64>,
    dev_out_ptrs: Vec<*mut f64>,
    q_out_ptrs: Vec<*mut f64>,
    pt_var_ptrs: Vec<*const f64>,
    pt_out_ptrs: Vec<*mut f64>,
    tone_var_ptrs: Vec<*const f64>,
    tone_out_ptrs: Vec<*mut f64>,
    // DC warm-start scratch
    corner_rows: AlignedBuf,
    x_dc: AlignedBuf,
    dc_iters: Vec<usize>,
    dc_res: Vec<f64>,
    dc_conv: Vec<bool>,
    // Preconditioner storage
    pre_re_tpl: Vec<f64>,
    pre_im_tpl: Vec<f64>,
    pre_re_cur: Vec<f64>,
    pre_im_cur: Vec<f64>,
    pre_dc_vals: Vec<f64>,
    pre_dc_inv: Vec<f64>,
    pre_dc_tmp: Vec<f64>,
    pre_dc_rhs: Vec<f64>,
    pre_dc_x: Vec<f64>,
    pre_c_vals: Vec<[f64; 2]>,
    pre_c_inv: Vec<[f64; 2]>,
    pre_c_rhs_perm: Vec<[f64; 2]>,
    pre_c_x_perm: Vec<[f64; 2]>,
    // GMRES scratch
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
    // Sweep scratch per worker
    sweep_x1: AlignedBuf,
    sweep_x2: AlignedBuf,
}

#[derive(Default)]
struct Hb2SweepBufs {
    rows: Vec<f64>,
}

thread_local! {
    static HB2_WORKER: std::cell::RefCell<Hb2Worker> =
        std::cell::RefCell::new(Hb2Worker::default());
    static HB2_PACK: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static HB2_STATUS: std::cell::RefCell<StatusBufs> =
        std::cell::RefCell::new(StatusBufs::default());
    static HB2_SWEEP: std::cell::RefCell<Hb2SweepBufs> =
        std::cell::RefCell::new(Hb2SweepBufs::default());
}

fn with_worker2<R>(f: impl FnOnce(&mut Hb2Worker) -> R) -> R {
    HB2_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

#[derive(Clone, Copy)]
enum Hb2Start {
    Zero,
    DcOp,
    Warm,
}

// ----------------------------------------------------------------------
// Compilation Helpers
// ----------------------------------------------------------------------

fn source_rows(
    netlist: &NonlinearNetlist,
    source_idx: usize,
) -> Result<Vec<(u32, f64)>, CircuitError> {
    let elements = netlist.net().elements();
    let Some(elem) = elements.get(source_idx) else {
        return Err(CircuitError::Shape(format!(
            "two-tone source index {source_idx} out of bounds ({} elements)",
            elements.len()
        )));
    };
    match elem {
        Element::Vsrc { branch, .. } => {
            Ok(vec![(netlist.net().branch_unknown(*branch) as u32, 1.0)])
        }
        Element::Isrc { p, n, .. } => {
            let mut rows = Vec::new();
            if let Some(i) = netlist.net().node_unknown(*p) {
                rows.push((i as u32, -1.0));
            }
            if let Some(i) = netlist.net().node_unknown(*n) {
                rows.push((i as u32, 1.0));
            }
            Ok(rows)
        }
        _ => Err(CircuitError::Unsupported(
            "two-tone sources are only supported on Vsrc / Isrc elements".into(),
        )),
    }
}

fn match_frequency_pair(
    fft: &RealFft2DPlan,
    f1: f64,
    f2: f64,
    freq_hz: f64,
) -> Option<(isize, isize, f64)> {
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.max(1.0);
    // Prefer exact fundamentals (1, 0) / (0, 1) first, then other pairs in S^+.
    if near(f1, freq_hz) {
        return Some((1, 0, 1.0));
    }
    if near(f2, freq_hz) {
        return Some((0, 1, 1.0));
    }
    for &(k1, k2) in fft.pairs() {
        let f = k1 as f64 * f1 + k2 as f64 * f2;
        if near(f.abs(), freq_hz) {
            return Some((k1, k2, if f >= 0.0 { 1.0 } else { -1.0 }));
        }
    }
    None
}

fn compile_tone_amp(
    netlist: &NonlinearNetlist,
    val: &ElemValue,
    param_lookup: &mut HashMap<u32, u32>,
    param_names: &mut Vec<String>,
    param_symbols: &mut Vec<SymbolId>,
    tone_exprs: &mut Vec<ExprId>,
    tone_partials: &mut Vec<TonePartial>,
) -> Result<ToneAmp, CircuitError> {
    let arena = netlist.arena();
    match *val {
        ElemValue::Numeric(v) => {
            if !v.is_finite() {
                return Err(CircuitError::Shape(
                    "two-tone amplitude must be finite".into(),
                ));
            }
            Ok(ToneAmp::Const(v))
        }
        ElemValue::Rational(num, den) => {
            if den == 0 {
                return Err(CircuitError::Shape(
                    "two-tone rational denominator is zero".into(),
                ));
            }
            Ok(ToneAmp::Const(num as f64 / den as f64))
        }
        ElemValue::Sym(sym) => {
            register_param(sym, arena, param_lookup, param_names, param_symbols);
            let idx = param_lookup[&sym.0];
            Ok(ToneAmp::Param(idx))
        }
        ElemValue::Expr(expr) => {
            if let Some(v) = netlist.const_expr(expr) {
                return Ok(ToneAmp::Const(v));
            }
            for sym in zym_rules::free_symbols(arena, expr) {
                register_param(sym, arena, param_lookup, param_names, param_symbols);
            }
            let val_out = tone_exprs.len() as u32;
            tone_exprs.push(expr);
            for (param, raw) in crate::adjoint::param_partials(arena, expr, param_symbols) {
                let simp = zym_rules::simplify_fast(arena, raw);
                if simp == ExprId::ZERO {
                    continue;
                }
                let out_idx = tone_exprs.len() as u32;
                tone_exprs.push(simp);
                tone_partials.push(TonePartial { param, out_idx });
            }
            Ok(ToneAmp::Expr(val_out))
        }
    }
}

impl TwoToneHbPlan {
    /// Compiles a Two-Tone Harmonic Balance plan for `netlist` and `config`.
    pub fn compile(
        netlist: &NonlinearNetlist,
        config: &TwoToneHbConfig,
    ) -> Result<Self, CircuitError> {
        let n = netlist.net().unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        if !config.f1.is_finite() || config.f1 <= 0.0 || !config.f2.is_finite() || config.f2 <= 0.0
        {
            return Err(CircuitError::Shape(
                "two-tone HB fundamental frequencies f1 and f2 must be finite and positive".into(),
            ));
        }
        config.truncation.validate()?;
        if config.max_iters == 0 || config.gmres_max_iters == 0 || config.gmres_restart == 0 {
            return Err(CircuitError::Shape(
                "two-tone HB iteration and GMRES limits must be positive".into(),
            ));
        }
        if !(config.abs_tol_i >= 0.0)
            || !(config.gmres_tol > 0.0)
            || !(config.max_step_v > 0.0)
            || !(config.gmin >= 0.0)
        {
            return Err(CircuitError::Shape(
                "two-tone HB tolerances are invalid".into(),
            ));
        }

        let kernel = hb_kernel(config.simd);
        let w = kernel.width();
        let fft_mode = match kernel {
            RealKernel::Scalar => SimdMode::Off,
            RealKernel::Avx2 => SimdMode::Avx2,
            RealKernel::Avx512 => SimdMode::Avx512,
        };
        let fft = RealFft2DPlan::new(
            config.truncation,
            config.n_samples_1,
            config.n_samples_2,
            fft_mode,
        )?;
        let (m1, m2) = fft.sample_shape();
        let m = fft.num_samples();
        let k = fft.spectrum_len();
        let p_count = fft.pairs().len();
        let n_hb = n * k;
        let n_nodes = netlist.nodes() as usize - 1;

        let fft_scalar = RealFft2DPlan::new(config.truncation, Some(m1), Some(m2), SimdMode::Off)?;
        let fft_avx2 = if SimdMode::Avx2.is_available() {
            Some(RealFft2DPlan::new(
                config.truncation,
                Some(m1),
                Some(m2),
                SimdMode::Avx2,
            )?)
        } else {
            None
        };

        let mut omega = Vec::with_capacity(p_count + 1);
        omega.push(0.0);
        for &(k1, k2) in fft.pairs() {
            omega.push(std::f64::consts::TAU * (k1 as f64 * config.f1 + k2 as f64 * config.f2));
        }

        // -- linear + reactive stamps ---------------------------------------
        let elements = netlist.net().elements();
        let mut skip_rhs = vec![false; elements.len()];
        for &(element_index, _) in netlist.waveforms() {
            if element_index < skip_rhs.len() {
                skip_rhs[element_index] = true;
            }
        }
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
                |row: u32, col: u32, value: LinValue, sign: f64, is_reactive: bool| -> u32 {
                    let index = lin_values.len() as u32;
                    lin_stamps.push(HbLinStamp {
                        row,
                        col,
                        coeff_idx: index,
                        reactive: is_reactive,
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
                if (ind.diag_row as usize) < n {
                    push_lin(ind.diag_row, ind.diag_row, ind.value, -1.0, true);
                }
            }
            for record in netlist.net().mutual_inductances() {
                let branch_a = netlist.net().inductor_branch(record.ind_a).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let branch_b = netlist.net().inductor_branch(record.ind_b).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let ba = netlist.net().branch_unknown(branch_a) as u32;
                let bb = netlist.net().branch_unknown(branch_b) as u32;
                let k_val = elem_lin_value(netlist, record.coupling)?;
                let la = elem_lin_value(netlist, netlist.net().elements()[record.ind_a].value())?;
                let lb = elem_lin_value(netlist, netlist.net().elements()[record.ind_b].value())?;
                let coeff_ab = push_lin(ba, bb, LinValue::Static(0.0), -1.0, true);
                let coeff_ba = push_lin(bb, ba, LinValue::Static(0.0), -1.0, true);
                mutual_lin.push(HbMutual {
                    k: k_val,
                    la,
                    lb,
                    coeff_ab,
                    coeff_ba,
                });
            }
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
        let param_lin: Vec<ParamLin2> = lin_stamps
            .iter()
            .zip(lin_values.iter())
            .filter_map(|(stamp, &(value, sign))| {
                let derivs = param_derivs(value);
                let scaled = match value {
                    LinValue::Scaled { coefficient, index } => Some((index, coefficient)),
                    _ => None,
                };
                if derivs.is_empty() && scaled.is_none() {
                    None
                } else {
                    Some(ParamLin2 {
                        row: stamp.row,
                        col: stamp.col,
                        reactive: stamp.reactive,
                        sign,
                        derivs,
                        scaled,
                    })
                }
            })
            .collect();

        // -- nonlinear nodes & inputs ---------------------------------------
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

        // -- parameters: keep netlist.params() as exact prefix! -------------
        let mut param_names = netlist.param_names().to_vec();
        let mut param_symbols = netlist.param_symbols().to_vec();
        let mut param_lookup: HashMap<u32, u32> = param_symbols
            .iter()
            .enumerate()
            .map(|(index, &sym)| (sym.0, index as u32))
            .collect();

        // -- fused nonlinear programme (C12h/C13 templated when eligible) ---
        let mut outputs: Vec<ExprId> = Vec::new();
        let mut nl_specs: Vec<NlSpec> = Vec::new();
        let mut derivs: Vec<HbNlDeriv> = Vec::new();
        let mut block_map: HashMap<(u32, u32), (Vec<(u32, f64)>, Vec<(u32, f64)>)> = HashMap::new();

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
        for (si, &(source, ports, out_p, out_n, is_reactive)) in raw_sources.iter().enumerate() {
            let templated_this = if !is_reactive {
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
                let rows_of = [
                    (unknown_of(netlist, out_p), 1.0),
                    (unknown_of(netlist, out_n), -1.0),
                ];
                let cols_of = [
                    (unknown_of(netlist, cp), 1.0),
                    (unknown_of(netlist, cn), -1.0),
                ];
                let deriv_index = derivs.len() as u32;
                for (row, row_sign) in rows_of {
                    let Some(row) = row else { continue };
                    for (col, col_sign) in cols_of {
                        let Some(col) = col else { continue };
                        let entry = block_map.entry((row, col)).or_default();
                        let tag = (deriv_index, row_sign * col_sign);
                        if is_reactive {
                            entry.1.push(tag);
                        } else {
                            entry.0.push(tag);
                        }
                    }
                }
                derivs.push(HbNlDeriv {
                    out_idx,
                    targets: Vec::new(),
                    reactive: is_reactive,
                });
                let row_of = |node: NodeId| -> Option<u32> {
                    let r = node_row[node.0 as usize];
                    (r != u32::MAX).then_some(r)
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
                reactive: is_reactive,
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

        // -- active row & node pullback tables ------------------------------
        let mut cur_row_map: HashMap<u32, usize> = HashMap::new();
        let mut chg_row_map: HashMap<u32, usize> = HashMap::new();
        let mut active_cur_rows: Vec<ActiveOutRow> = Vec::new();
        let mut active_chg_rows: Vec<ActiveOutRow> = Vec::new();
        let mut spec_to_cur_row: Vec<Vec<(u32, f64)>> = vec![Vec::new(); nl_specs.len()];
        let mut spec_to_chg_row: Vec<Vec<(u32, f64)>> = vec![Vec::new(); nl_specs.len()];
        let mut node_pullback: Vec<Vec<NodePullbackTerm>> = vec![Vec::new(); nl_nodes.len()];

        for (si, spec) in nl_specs.iter().enumerate() {
            for &(row, row_sign) in &spec.rows {
                let active_idx = if spec.reactive {
                    let idx = *chg_row_map.entry(row).or_insert_with(|| {
                        let idx = active_chg_rows.len();
                        active_chg_rows.push(ActiveOutRow {
                            row,
                            specs: Vec::new(),
                        });
                        idx
                    });
                    active_chg_rows[idx].specs.push((si as u32, row_sign));
                    spec_to_chg_row[si].push((idx as u32, row_sign));
                    idx as u32
                } else {
                    let idx = *cur_row_map.entry(row).or_insert_with(|| {
                        let idx = active_cur_rows.len();
                        active_cur_rows.push(ActiveOutRow {
                            row,
                            specs: Vec::new(),
                        });
                        idx
                    });
                    active_cur_rows[idx].specs.push((si as u32, row_sign));
                    spec_to_cur_row[si].push((idx as u32, row_sign));
                    idx as u32
                };
                for port in &spec.ports {
                    if let Some(cp_row) = port.cp_row {
                        node_pullback[cp_row as usize].push(NodePullbackTerm {
                            deriv_idx: port.deriv,
                            active_row_idx: active_idx,
                            reactive: spec.reactive,
                            sign: row_sign,
                        });
                    }
                    if let Some(cn_row) = port.cn_row {
                        node_pullback[cn_row as usize].push(NodePullbackTerm {
                            deriv_idx: port.deriv,
                            active_row_idx: active_idx,
                            reactive: spec.reactive,
                            sign: -row_sign,
                        });
                    }
                }
            }
        }

        // -- two-tone sources + netlist waveforms ---------------------------
        let static_sources: Vec<StaticSource> = rhs_stamps
            .iter()
            .map(|stamp| StaticSource {
                row: stamp.row,
                value: stamp.value,
                sign: stamp.sign,
            })
            .collect();
        let mut compiled_tones: Vec<CompiledTone> = Vec::new();
        let mut tone_exprs: Vec<ExprId> = Vec::new();

        for src in &config.tone_sources {
            let slot = fft.tone_slot(src.k1, src.k2).ok_or_else(|| {
                CircuitError::Shape(format!(
                    "two-tone source harmonic ({}, {}) is outside truncation {:?}",
                    src.k1, src.k2, config.truncation
                ))
            })?;
            let rows = source_rows(netlist, src.source_idx)?;
            let mut cos_partials = Vec::new();
            let mut sin_partials = Vec::new();
            let cos_amp = compile_tone_amp(
                netlist,
                &src.cos_amp,
                &mut param_lookup,
                &mut param_names,
                &mut param_symbols,
                &mut tone_exprs,
                &mut cos_partials,
            )?;
            let sin_amp = compile_tone_amp(
                netlist,
                &src.sin_amp,
                &mut param_lookup,
                &mut param_names,
                &mut param_symbols,
                &mut tone_exprs,
                &mut sin_partials,
            )?;
            compiled_tones.push(CompiledTone {
                rows,
                cos_idx: slot.cos_idx,
                sin_idx: slot.sin_idx,
                sin_sign: slot.sin_sign,
                cos_amp,
                sin_amp,
                cos_partials,
                sin_partials,
            });
        }

        // Auto-import Waveform::Sine / Waveform::Dc from netlist.waveforms().
        for &(element_index, ref waveform) in netlist.waveforms() {
            let rows = source_rows(netlist, element_index)?;
            match waveform {
                Waveform::Dc(v) => {
                    if *v != 0.0 {
                        compiled_tones.push(CompiledTone {
                            rows,
                            cos_idx: 0,
                            sin_idx: None,
                            sin_sign: 0.0,
                            cos_amp: ToneAmp::Const(*v),
                            sin_amp: ToneAmp::Const(0.0),
                            cos_partials: Vec::new(),
                            sin_partials: Vec::new(),
                        });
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
                    if *t_delay != 0.0 || *damping != 0.0 {
                        return Err(CircuitError::Unsupported(
                            "two-tone HB requires undamped SINE without delay".into(),
                        ));
                    }
                    if *v_offset != 0.0 {
                        compiled_tones.push(CompiledTone {
                            rows: rows.clone(),
                            cos_idx: 0,
                            sin_idx: None,
                            sin_sign: 0.0,
                            cos_amp: ToneAmp::Const(*v_offset),
                            sin_amp: ToneAmp::Const(0.0),
                            cos_partials: Vec::new(),
                            sin_partials: Vec::new(),
                        });
                    }
                    if *v_amp != 0.0 {
                        let Some((k1, k2, freq_sign)) =
                            match_frequency_pair(&fft, config.f1, config.f2, *freq_hz)
                        else {
                            return Err(CircuitError::Shape(format!(
                                "SINE frequency {freq_hz} Hz does not match any retained tone of \
                                 (f1={}, f2={})",
                                config.f1, config.f2
                            )));
                        };
                        let slot = fft.tone_slot(k1, k2).expect("matched pair in S+");
                        let phase = phase_deg.to_radians();
                        let (s, c) = phase.sin_cos();
                        // v_amp * sin(w*t + phase) = (v_amp*sin(phase))*cos(w*t) + (v_amp*cos(phase))*sin(w*t)
                        compiled_tones.push(CompiledTone {
                            rows,
                            cos_idx: slot.cos_idx,
                            sin_idx: slot.sin_idx,
                            sin_sign: slot.sin_sign,
                            cos_amp: ToneAmp::Const(*v_amp * s),
                            sin_amp: ToneAmp::Const(*v_amp * c * freq_sign),
                            cos_partials: Vec::new(),
                            sin_partials: Vec::new(),
                        });
                    }
                }
                other => {
                    return Err(CircuitError::Unsupported(format!(
                        "two-tone HB only supports DC/SINE netlist waveforms or explicit TwoToneSource, got {other:?}"
                    )));
                }
            }
        }

        // -- compile programmes ---------------------------------------------
        let n_params = param_symbols.len();
        for (index, &sym) in param_symbols.iter().enumerate() {
            input_symbols.push(sym);
            inputs.push(HbInput::Param(index as u32));
        }

        let mut charge_first_row = 0usize;
        for spec in nl_specs.iter().take_while(|s| !s.reactive) {
            charge_first_row = charge_first_row.max(spec.value_out as usize + 1 + spec.ports.len());
        }
        let device_outputs: Vec<ExprId> = outputs[..charge_first_row].to_vec();
        let charge_outputs: Vec<ExprId> = outputs[charge_first_row..].to_vec();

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

        let nl_prog = HbProgram::compile(arena, &device_outputs, &input_symbols, "two-tone nl")?;
        let nl_charge_prog =
            HbProgram::compile(arena, &charge_outputs, &input_symbols, "two-tone charge")?;
        let nl_n_outs = device_outputs.len() + charge_outputs.len();

        let tone_inputs: Vec<HbInput> = (0..n_params as u32).map(HbInput::Param).collect();
        let tone_prog = HbProgram::compile(arena, &tone_exprs, &param_symbols, "two-tone source")?;

        let templated_partials = if skip_inline.iter().any(|&b| b) || skip_charge.iter().any(|&b| b)
        {
            crate::device_template::build_templated_hb_partials(netlist, &skip_inline, &skip_charge)
        } else {
            None
        };
        let mut partial_outputs: Vec<ExprId> = Vec::new();
        let mut cur_partials: Vec<CurPartial> = Vec::new();
        let mut q_partials: Vec<QPartial> = Vec::new();
        for (si, &(source, ports, .., is_reactive)) in raw_sources.iter().enumerate() {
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
                if is_reactive {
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
            HbProgram::compile(arena, &partial_outputs, &input_symbols, "two-tone partial")?;

        // -- shared N x N block-diagonal LU preconditioner ------------------
        let mut pre_pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        let mut safe_pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        for stamp in &lin_stamps {
            let (r, c) = (stamp.row as usize, stamp.col as usize);
            pre_pattern[r].insert(c);
            if !stamp.reactive {
                safe_pattern[r].insert(c);
            }
        }
        for u in 0..n_nodes {
            pre_pattern[u].insert(u);
            safe_pattern[u].insert(u);
        }
        for (&(r, c), (cur_t, q_t)) in &block_map {
            pre_pattern[r as usize].insert(c as usize);
            if !cur_t.is_empty() {
                safe_pattern[r as usize].insert(c as usize);
            }
            let _ = q_t;
        }
        if pre_pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = safe_pivot_order(&pre_pattern, n, &safe_pattern)
            .unwrap_or_else(|| markowitz_order(&pre_pattern, n));
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let pre_lu =
            compile_with_ordering(&pre_pattern, &ordering).ok_or(CircuitError::Singular)?;
        let (u_off, u_col, u_slot) = pre_lu.build_u_csr();
        let (l_off, l_op) = pre_lu.build_l_groups();
        let pre_tables = LuTables {
            plan: pre_lu,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
        };
        let slot_of = pre_tables.slot_of();
        let lin_slots: Vec<PreLinSlot> = lin_stamps
            .iter()
            .map(|stamp| {
                let slot = slot_of[&(stamp.row as usize, stamp.col as usize)] as u32;
                PreLinSlot {
                    slot,
                    coeff_idx: stamp.coeff_idx,
                    reactive: stamp.reactive,
                }
            })
            .collect();
        let gmin_diag_slots: Vec<u32> = (0..n_nodes).map(|u| slot_of[&(u, u)] as u32).collect();
        let nl_slots: Vec<PreNlBlockSlot> = block_map
            .into_iter()
            .map(|((r, c), (cur_targets, q_targets))| PreNlBlockSlot {
                slot: slot_of[&(r as usize, c as usize)] as u32,
                cur_targets,
                q_targets,
            })
            .collect();
        let pre = Preconditioner2D {
            tables: pre_tables,
            lin_slots,
            gmin_diag_slots,
            nl_slots,
        };

        // -- optional DC operating-point warm start -------------------------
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
            n,
            p_count,
            k,
            m1,
            m2,
            m,
            n_hb,
            omega,
            kernel,
            w,
            jit_kernel: kernel,
            fft,
            fft_scalar,
            fft_avx2,
            lin_stamps,
            lin_stamps_t,
            lin_values,
            n_lin,
            param_lin,
            mutual_lin,
            nl_nodes,
            inputs,
            nl_prog,
            nl_charge_prog,
            nl_charge_offset: charge_first_row,
            nl_n_outs,
            nl_specs,
            derivs,
            templated_forward,
            templated_charge,
            templated_partials,
            node_row,
            tpl_n_params: n_params,
            active_cur_rows,
            active_chg_rows,
            node_pullback,
            spec_to_cur_row,
            spec_to_chg_row,
            pre,
            static_sources,
            compiled_tones,
            tone_prog,
            tone_inputs,
            pt_prog,
            cur_partials,
            q_partials,
            param_names,
            param_symbols,
            n_params,
            dc,
            dc_param_map,
        })
    }
}

// ----------------------------------------------------------------------
// Public Accessors & RF Linearity Helpers
// ----------------------------------------------------------------------

impl TwoToneHbPlan {
    /// Configuration this plan was compiled with.
    pub fn config(&self) -> &TwoToneHbConfig {
        &self.cfg
    }

    /// Number of MNA unknowns `N`.
    #[inline]
    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Number of real coefficients per unknown `K = 1 + 2 |S^+|`.
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    /// Total dense spectrum length `N * K`.
    #[inline]
    pub fn total_unknowns(&self) -> usize {
        self.n_hb
    }

    /// Number of retained tones including DC (`1 + |S^+|`).
    #[inline]
    pub fn num_tones(&self) -> usize {
        1 + self.p_count
    }

    /// 2D torus sample grid shape `(M_1, M_2)`.
    #[inline]
    pub fn sample_shape(&self) -> (usize, usize) {
        (self.m1, self.m2)
    }

    /// Total torus samples `M = M_1 * M_2`.
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.m
    }

    /// Parameter names in corner-row order.
    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    /// Parameter count.
    #[inline]
    pub fn param_count(&self) -> usize {
        self.n_params
    }

    /// Parameter symbols in corner-row order.
    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.param_symbols
    }

    /// Resolved SIMD lockstep lane count `W` for multi-corner batches.
    #[inline]
    pub fn lanes(&self) -> usize {
        self.w
    }

    /// Positive half-plane harmonic pairs `S^+`.
    pub fn tone_pairs(&self) -> &[(isize, isize)] {
        self.fft_scalar.pairs()
    }

    /// Exact O(1) lookup of `(k1, k2)` in the packed real spectrum.
    #[inline]
    pub fn tone_slot(&self, k1: isize, k2: isize) -> Option<ToneSlot> {
        self.fft_scalar.tone_slot(k1, k2)
    }

    /// JIT SSA instruction counts `(inline_dev_ops, inline_charge_ops, partial_ops)`
    /// for diagnostic/benchmark reporting.
    pub fn jit_op_counts(&self) -> (usize, usize, usize) {
        (
            self.nl_prog.op_count(),
            self.nl_charge_prog.op_count(),
            self.pt_prog.op_count(),
        )
    }

    /// Extracts `(magnitude, phase_rad)` of harmonic `(k1, k2)` at `probe_idx`.
    ///
    /// Uses the `V = c - j s` phasor convention (phase `atan2(-sin_sign * s, c)`).
    pub fn tone_mag_phase(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        k1: isize,
        k2: isize,
    ) -> Result<(f64, f64), CircuitError> {
        if (probe_idx + 1) * self.k > spectrum.len() {
            return Err(CircuitError::Shape(format!(
                "probe_idx {probe_idx} out of range for spectrum len {}",
                spectrum.len()
            )));
        }
        let slot = self.tone_slot(k1, k2).ok_or_else(|| {
            CircuitError::Shape(format!(
                "tone ({k1}, {k2}) is not in truncation {:?}",
                self.cfg.truncation
            ))
        })?;
        let base = probe_idx * self.k;
        let c = spectrum[base + slot.cos_idx];
        match slot.sin_idx {
            None => Ok((c.abs(), 0.0)),
            Some(si) => {
                let s = slot.sin_sign * spectrum[base + si];
                Ok((c.hypot(s), (-s).atan2(c)))
            }
        }
    }

    /// Extracts tone power in dBm across `r_load` ohms: `10 * log10(|V|^2 / (2 * r_load) / 1e-3)`.
    pub fn tone_power_dbm(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        k1: isize,
        k2: isize,
        r_load: f64,
    ) -> Result<f64, CircuitError> {
        if !r_load.is_finite() || r_load <= 0.0 {
            return Err(CircuitError::Shape(
                "r_load must be finite and positive".into(),
            ));
        }
        let (mag, _) = self.tone_mag_phase(spectrum, probe_idx, k1, k2)?;
        Ok(10.0 * ((mag * mag / (2.0 * r_load)) / 1e-3).log10())
    }

    /// Computes two-tone RF linearity metrics (`IMD3`, `OIP3`, `IIP3`) at `probe_idx`.
    ///
    /// Reads `(1, 0)`, `(0, 1)`, `(2, -1)`, and `(-1, 2)` automatically.
    pub fn imd3_metrics(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        r_load: f64,
        pin_dbm: f64,
    ) -> Result<Imd3Report, CircuitError> {
        let p_fund1_dbm = self.tone_power_dbm(spectrum, probe_idx, 1, 0, r_load)?;
        let p_fund2_dbm = self.tone_power_dbm(spectrum, probe_idx, 0, 1, r_load)?;
        let p_im3_low_dbm = self.tone_power_dbm(spectrum, probe_idx, 2, -1, r_load)?;
        let p_im3_high_dbm = self.tone_power_dbm(spectrum, probe_idx, -1, 2, r_load)?;
        let p_fund = 0.5 * (p_fund1_dbm + p_fund2_dbm);
        let p_im3 = 0.5 * (p_im3_low_dbm + p_im3_high_dbm);
        let im3_dbc = p_im3 - p_fund;
        let delta = 0.5 * (p_fund - p_im3);
        Ok(Imd3Report {
            p_fund1_dbm,
            p_fund2_dbm,
            p_im3_low_dbm,
            p_im3_high_dbm,
            im3_dbc,
            oip3_dbm: p_fund + delta,
            iip3_dbm: pin_dbm + delta,
        })
    }

    fn write_weighted_tones_cotangent(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        cotangent: &mut [f64],
        w_fund: f64,
        w_im3: f64,
    ) -> Result<(), CircuitError> {
        let base = probe_idx * self.k;
        if base + self.k > spectrum.len() || cotangent.len() < base + self.k {
            return Err(CircuitError::Shape(
                "spectrum or cotangent buffer too short for probe_idx".into(),
            ));
        }
        cotangent.fill(0.0);
        let factor = 10.0 / std::f64::consts::LN_10;
        let tones = [
            ((1isize, 0isize), w_fund),
            ((0, 1), w_fund),
            ((2, -1), w_im3),
            ((-1, 2), w_im3),
        ];
        for &((k1, k2), weight) in &tones {
            let slot = self.tone_slot(k1, k2).ok_or_else(|| {
                CircuitError::Shape(format!(
                    "tone ({k1}, {k2}) missing from truncation {:?}",
                    self.cfg.truncation
                ))
            })?;
            let c_idx = base + slot.cos_idx;
            let s_idx = base + slot.sin_idx.expect("AC tone has sine slot");
            let c = spectrum[c_idx];
            let s = spectrum[s_idx];
            let e = c * c + s * s;
            if e > 0.0 {
                let scale = weight * factor * (2.0 / e);
                cotangent[c_idx] += scale * c;
                cotangent[s_idx] += scale * s;
            }
        }
        Ok(())
    }

    /// Writes the exact analytical cotangent `d(IM3_dBc) / dX` into `cotangent`
    /// (length `>= (probe_idx + 1) * K`, typically `N * K` or `probes.len() * K`).
    ///
    /// Note: `IM3_dBc` is a power ratio, so its explicit dependence on `r_load` cancels.
    pub fn imd3_cotangent_into(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.write_weighted_tones_cotangent(spectrum, probe_idx, cotangent, -0.5, 0.5)
    }

    /// Writes the exact analytical cotangent `d(OIP3_dBm) / dX` into `cotangent`
    /// at fixed `r_load`.
    ///
    /// Note: if `r_load` itself is a differentiated parameter in `params`, add the
    /// explicit term `-10.0 / (LN_10 * r_load)` to `grad[r_load_idx]`.
    pub fn oip3_cotangent_into(
        &self,
        spectrum: &[f64],
        probe_idx: usize,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.write_weighted_tones_cotangent(spectrum, probe_idx, cotangent, 0.75, -0.25)
    }
}

// ----------------------------------------------------------------------
// Internal Worker Sizing & Stamp Preparation
// ----------------------------------------------------------------------

impl TwoToneHbPlan {
    fn resolve_width(&self, n_corners: usize) -> (RealKernel, &RealFft2DPlan, usize) {
        if n_corners <= 1 && self.w > 1 {
            return (RealKernel::Scalar, &self.fft_scalar, 1);
        }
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

    fn ensure_worker(&self, wk: &mut Hb2Worker, w: usize) {
        let n = self.n;
        let n_hb = self.n_hb;
        let m = self.m;
        let k = self.k;
        let vw = self.jit_kernel.width().max(1);
        let n_slots = self.pre.tables.plan.n_slots;
        let restart = self.cfg.gmres_restart.max(1);
        let n_nl_outs = self.nl_n_outs.max(1);
        let n_pt_outs = self.pt_prog.n_outs().max(1);
        let n_tone_outs = self.tone_prog.n_outs().max(1);
        let n_specs = self.nl_specs.len().max(1);
        let n_cur_rows = self.active_cur_rows.len().max(1);
        let n_chg_rows = self.active_chg_rows.len().max(1);
        let n_params = self.n_params.max(1);
        let n_inputs = self.inputs.len().max(1);

        wk.x.ensure(n_hb * w);
        wk.x_save.ensure(n_hb * w);
        wk.x_prev.ensure(n_hb * w);
        wk.x_bak.ensure(n_hb * w);
        wk.r.ensure(n_hb * w);
        wk.dx.ensure(n_hb * w);
        wk.dstep.ensure(self.nl_nodes.len().max(1) * m * w);
        wk.b_hat.ensure(n_hb * w);
        wk.b_dc.ensure(n_hb * w);
        wk.b_ac.ensure(n_hb * w);
        wk.vt.ensure(self.nl_nodes.len().max(1) * m * w);
        wk.dvt.ensure(self.nl_nodes.len().max(1) * m * w);
        wk.tout.ensure(n_nl_outs * m * w);
        wk.ptout.ensure(n_pt_outs * m * w);
        wk.tone_out.ensure(n_tone_outs * w);
        wk.w_cur_row.ensure(n_cur_rows * m * w);
        wk.w_chg_row.ensure(n_chg_rows * m * w);
        wk.w_nl.ensure(n_specs * m * w);
        wk.sample.ensure(m * w);
        wk.sample2.ensure(m * w);
        wk.zero.ensure(m * w);
        wk.zero.as_mut_slice()[..m * w].fill(0.0);
        wk.spec.ensure(k * w);
        wk.spec2.ensure(k * w);
        wk.params_pad.ensure(n_params * w);
        wk.lin_coeff.ensure(2 * self.n_lin.max(1) * w);
        wk.grad.ensure(n_params * w);
        wk.lambda.ensure(n_hb * w);
        wk.la.ensure(16);
        wk.lb.ensure(16);

        wk.jit_vars.ensure(n_inputs * vw);
        let dev_outs = self.nl_prog.n_outs().max(1);
        let q_outs = self.nl_charge_prog.n_outs().max(1);
        wk.jit_outs.ensure(dev_outs.max(q_outs) * vw);
        set_ptrs(
            &mut wk.var_ptrs,
            wk.jit_vars.as_slice().as_ptr(),
            n_inputs,
            vw,
        );
        set_out_ptrs(
            &mut wk.dev_out_ptrs,
            wk.jit_outs.as_mut_slice().as_mut_ptr(),
            dev_outs,
            vw,
        );
        set_out_ptrs(
            &mut wk.q_out_ptrs,
            wk.jit_outs.as_mut_slice().as_mut_ptr(),
            q_outs,
            vw,
        );

        wk.pt_vars.ensure(n_inputs * vw);
        wk.pt_outs.ensure(n_pt_outs * vw);
        set_ptrs(
            &mut wk.pt_var_ptrs,
            wk.pt_vars.as_slice().as_ptr(),
            n_inputs,
            vw,
        );
        set_out_ptrs(
            &mut wk.pt_out_ptrs,
            wk.pt_outs.as_mut_slice().as_mut_ptr(),
            n_pt_outs,
            vw,
        );

        wk.tone_vars.ensure(n_params * w);
        wk.tone_outs.ensure(n_tone_outs * w);
        set_ptrs(
            &mut wk.tone_var_ptrs,
            wk.tone_vars.as_slice().as_ptr(),
            n_params,
            w,
        );
        set_out_ptrs(
            &mut wk.tone_out_ptrs,
            wk.tone_outs.as_mut_slice().as_mut_ptr(),
            n_tone_outs,
            w,
        );

        wk.corner_rows.ensure(n_params * w);
        wk.x_dc.ensure(n * w);
        if wk.dc_iters.len() < w {
            wk.dc_iters.resize(w, 0);
            wk.dc_res.resize(w, 0.0);
            wk.dc_conv.resize(w, false);
        }

        if wk.pre_re_tpl.len() < n_slots * w {
            wk.pre_re_tpl.resize(n_slots * w, 0.0);
            wk.pre_im_tpl.resize(n_slots * w, 0.0);
            wk.pre_re_cur.resize(n_slots * w, 0.0);
            wk.pre_im_cur.resize(n_slots * w, 0.0);
        }
        if wk.pre_dc_vals.len() < w * n_slots {
            wk.pre_dc_vals.resize(w * n_slots, 0.0);
        }
        if wk.pre_dc_inv.len() < w * n {
            wk.pre_dc_inv.resize(w * n, 0.0);
        }
        if wk.pre_dc_tmp.len() < n {
            wk.pre_dc_tmp.resize(n, 0.0);
            wk.pre_dc_rhs.resize(n, 0.0);
            wk.pre_dc_x.resize(n, 0.0);
        }
        let need_c_vals = w * self.p_count.max(1) * n_slots;
        let need_c_inv = w * self.p_count.max(1) * n;
        if wk.pre_c_vals.len() < need_c_vals {
            wk.pre_c_vals.resize(need_c_vals, [0.0, 0.0]);
        }
        if wk.pre_c_inv.len() < need_c_inv {
            wk.pre_c_inv.resize(need_c_inv, [0.0, 0.0]);
        }
        if wk.pre_c_rhs_perm.len() < n {
            wk.pre_c_rhs_perm.resize(n, [0.0, 0.0]);
            wk.pre_c_x_perm.resize(n, [0.0, 0.0]);
        }

        wk.gm_v.ensure((restart + 1) * n_hb * w);
        wk.gm_h.ensure((restart + 1) * restart * w);
        wk.gm_cs.ensure(restart * w);
        wk.gm_sn.ensure(restart * w);
        wk.gm_g.ensure((restart + 1) * w);
        wk.gm_y.ensure(restart * w);
        wk.gm_z.ensure(n_hb * w);
        wk.gm_w.ensure(n_hb * w);
        wk.gm_r.ensure(n_hb * w);
        wk.gm_u.ensure(n_hb * w);

        wk.sweep_x1.ensure(n_hb);
        wk.sweep_x2.ensure(n_hb);
    }

    fn load_params(&self, w: usize, real: usize, corner_rows: &[f64], wk: &mut Hb2Worker) {
        let pad = wk.params_pad.as_mut_slice();
        if self.n_params == 0 {
            return;
        }
        let copy = real * self.n_params;
        pad[..copy].copy_from_slice(&corner_rows[..copy]);
        let last = (real - 1) * self.n_params;
        for lane in real..w {
            let dst = lane * self.n_params;
            pad.copy_within(last..last + self.n_params, dst);
        }
    }

    fn prepare_block(
        &self,
        _kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        wk: &mut Hb2Worker,
    ) -> Result<(), CircuitError> {
        self.load_params(w, real, corner_rows, wk);
        let pad = wk.params_pad.as_slice();
        let coeff = wk.lin_coeff.as_mut_slice();
        for (i, &(value, sign)) in self.lin_values.iter().enumerate() {
            let dst = i * w;
            let dst_t = (self.n_lin + i) * w;
            let reactive = self.lin_stamps[i].reactive;
            for lane in 0..w {
                let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                let v = sign * resolve_lin(value, row);
                coeff[dst + lane] = v;
                coeff[dst_t + lane] = if reactive { -v } else { v };
            }
        }
        for mutual in &self.mutual_lin {
            let dst_ab = mutual.coeff_ab as usize * w;
            let dst_ba = mutual.coeff_ba as usize * w;
            let dst_ab_t = (self.n_lin + mutual.coeff_ab as usize) * w;
            let dst_ba_t = (self.n_lin + mutual.coeff_ba as usize) * w;
            for lane in 0..w {
                let row = &pad[lane * self.n_params..(lane + 1) * self.n_params];
                let kk = resolve_lin(mutual.k, row);
                let la = resolve_lin(mutual.la, row);
                let lb = resolve_lin(mutual.lb, row);
                let m_val = -(kk * (la * lb).max(0.0).sqrt());
                coeff[dst_ab + lane] = m_val;
                coeff[dst_ba + lane] = m_val;
                coeff[dst_ab_t + lane] = -m_val;
                coeff[dst_ba_t + lane] = -m_val;
            }
        }

        // Build linear/gmin preconditioner template slots (`n_slots * w`).
        let n_slots = self.pre.tables.plan.n_slots;
        wk.pre_re_tpl[..n_slots * w].fill(0.0);
        wk.pre_im_tpl[..n_slots * w].fill(0.0);
        for ls in &self.pre.lin_slots {
            let src = ls.coeff_idx as usize * w;
            let dst = ls.slot as usize * w;
            if ls.reactive {
                for lane in 0..w {
                    wk.pre_im_tpl[dst + lane] += coeff[src + lane];
                }
            } else {
                for lane in 0..w {
                    wk.pre_re_tpl[dst + lane] += coeff[src + lane];
                }
            }
        }
        if self.cfg.gmin == 0.0 {
            for &slot in &self.pre.gmin_diag_slots {
                let dst = slot as usize * w;
                for lane in 0..w {
                    wk.pre_re_tpl[dst + lane] += 1e-12;
                }
            }
        }

        self.build_source_spectrum(w, real, wk)
    }

    fn eval_tone_exprs(&self, w: usize, wk: &mut Hb2Worker) -> Result<(), CircuitError> {
        let n_outs = self.tone_prog.n_outs();
        if n_outs == 0 {
            return Ok(());
        }
        let pad = wk.params_pad.as_slice();
        let vars = wk.tone_vars.as_mut_slice();
        for (i, input) in self.tone_inputs.iter().enumerate() {
            if let HbInput::Param(p) = *input {
                let base = i * w;
                for lane in 0..w {
                    vars[base + lane] = pad[lane * self.n_params + p as usize];
                }
            }
        }
        self.tone_prog
            .run(self.kernel, &wk.tone_var_ptrs, &wk.tone_out_ptrs, w)?;
        let outs = wk.tone_outs.as_slice();
        wk.tone_out.as_mut_slice()[..n_outs * w].copy_from_slice(&outs[..n_outs * w]);
        Ok(())
    }

    fn build_source_spectrum(
        &self,
        w: usize,
        _real: usize,
        wk: &mut Hb2Worker,
    ) -> Result<(), CircuitError> {
        self.eval_tone_exprs(w, wk)?;
        let k = self.k;
        let b = wk.b_hat.as_mut_slice();
        b[..self.n_hb * w].fill(0.0);
        let pad = wk.params_pad.as_slice();
        for source in &self.static_sources {
            let base = source.row as usize * k * w;
            for lane in 0..w {
                let v = match source.value {
                    RhsValue::Static(v) => v,
                    RhsValue::Param(index) => pad[lane * self.n_params + index as usize],
                };
                b[base + lane] += source.sign * v;
            }
        }
        let tone_out = wk.tone_out.as_slice();
        let eval_amp = |amp: &ToneAmp, lane: usize| -> f64 {
            match *amp {
                ToneAmp::Const(v) => v,
                ToneAmp::Param(idx) => pad[lane * self.n_params + idx as usize],
                ToneAmp::Expr(out_idx) => tone_out[out_idx as usize * w + lane],
            }
        };
        for tone in &self.compiled_tones {
            for &(row, row_sign) in &tone.rows {
                let rbase = row as usize * k * w;
                let c_dst = rbase + tone.cos_idx * w;
                for lane in 0..w {
                    b[c_dst + lane] += row_sign * eval_amp(&tone.cos_amp, lane);
                }
                if let Some(si) = tone.sin_idx {
                    let s_dst = rbase + si * w;
                    for lane in 0..w {
                        b[s_dst + lane] += row_sign * tone.sin_sign * eval_amp(&tone.sin_amp, lane);
                    }
                }
            }
        }
        Ok(())
    }

    fn dc_warm_start(&self, real: usize, wk: &mut Hb2Worker) -> bool {
        let Some(dc) = &self.dc else {
            return false;
        };
        let ndc = self.dc_param_map.len();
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
        ok.is_ok()
    }

    fn init_x(&self, real: usize, w: usize, start: Hb2Start, wk: &mut Hb2Worker) {
        let x = wk.x.as_mut_slice();
        match start {
            Hb2Start::Zero => {
                x[..self.n_hb * w].fill(0.0);
            }
            Hb2Start::DcOp => {
                x[..self.n_hb * w].fill(0.0);
                let x_dc = wk.x_dc.as_slice();
                for lane in 0..w {
                    let src_lane = lane.min(real - 1);
                    for u in 0..self.n {
                        x[u * self.k * w + lane] = x_dc[src_lane * self.n + u];
                    }
                }
            }
            Hb2Start::Warm => {}
        }
    }
}

// ----------------------------------------------------------------------
// Residual, Time Evaluation, Preconditioner, JVP & GMRES
// ----------------------------------------------------------------------

impl TwoToneHbPlan {
    fn eval_time_state(
        &self,
        fft: &RealFft2DPlan,
        w: usize,
        real: usize,
        wk: &mut Hb2Worker,
    ) -> Result<(), CircuitError> {
        let (k, m) = (self.k, self.m);
        {
            let x = wk.x.as_slice();
            let vt = wk.vt.as_mut_slice();
            for (row, &unknown) in self.nl_nodes.iter().enumerate() {
                let src = &x[unknown as usize * k * w..][..k * w];
                let dst = &mut vt[row * m * w..][..m * w];
                fft.idft2_to_time(src, dst);
            }
        }
        let dev_outs = self.nl_prog.n_outs();
        if dev_outs > 0 {
            eval_time_prog(
                &self.nl_prog,
                self.jit_kernel,
                w,
                self.jit_kernel.width().max(1),
                self.m,
                0.0,
                &self.inputs,
                wk.vt.as_slice(),
                self.n_params,
                wk.params_pad.as_slice(),
                real,
                wk.jit_vars.as_mut_slice(),
                wk.jit_outs.as_mut_slice(),
                &wk.var_ptrs,
                &wk.dev_out_ptrs,
                wk.tout.as_mut_slice(),
            )?;
        }
        if self.nl_charge_prog.n_outs() > 0 {
            let shift = self.nl_charge_offset * self.m * w;
            if shift < wk.tout.as_slice().len() {
                eval_time_prog(
                    &self.nl_charge_prog,
                    self.jit_kernel,
                    w,
                    self.jit_kernel.width().max(1),
                    self.m,
                    0.0,
                    &self.inputs,
                    wk.vt.as_slice(),
                    self.n_params,
                    wk.params_pad.as_slice(),
                    real,
                    wk.jit_vars.as_mut_slice(),
                    wk.jit_outs.as_mut_slice(),
                    &wk.var_ptrs,
                    &wk.q_out_ptrs,
                    &mut wk.tout.as_mut_slice()[shift..],
                )?;
            }
        }
        if self.templated_forward.is_some() || self.templated_charge.is_some() {
            HB_TPL_FWD.with(|cell| {
                let mut scratch = cell.borrow_mut();
                let tout = wk.tout.as_mut_slice();
                if let Some(tpl) = &self.templated_forward {
                    for lane in 0..real {
                        crate::device_template::eval_forward_rows_sampled_simd(
                            tpl,
                            self.jit_kernel,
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
                        crate::device_template::eval_hb_charge_rows_sampled_simd(
                            tpl_q,
                            self.jit_kernel,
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
            })?;
        }
        Ok(())
    }

    fn residual(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut Hb2Worker,
    ) -> Result<(), CircuitError> {
        let (k, m) = (self.k, self.m);
        {
            let r = wk.r.as_mut_slice();
            r[..self.n_hb * w].fill(0.0);
            hb_linear_residual(
                kernel,
                w,
                k,
                &self.lin_stamps,
                wk.lin_coeff.as_slice(),
                &self.omega,
                wk.x.as_slice(),
                r,
            );
        }
        if !self.nl_specs.is_empty() {
            self.eval_time_state(fft, w, real, wk)?;
            for active in &self.active_cur_rows {
                let sample = &mut wk.sample.as_mut_slice()[..m * w];
                sample.fill(0.0);
                let tout = wk.tout.as_slice();
                for &(si, sign) in &active.specs {
                    let src =
                        &tout[self.nl_specs[si as usize].value_out as usize * m * w..][..m * w];
                    for i in 0..m * w {
                        sample[i] += sign * src[i];
                    }
                }
                let spec = &mut wk.spec.as_mut_slice()[..k * w];
                fft.dft2_from_time(sample, spec);
                let base = active.row as usize * k * w;
                let r = wk.r.as_mut_slice();
                for i in 0..k * w {
                    r[base + i] += spec[i];
                }
            }
            for active in &self.active_chg_rows {
                let sample = &mut wk.sample.as_mut_slice()[..m * w];
                sample.fill(0.0);
                let tout = wk.tout.as_slice();
                for &(si, sign) in &active.specs {
                    let src =
                        &tout[self.nl_specs[si as usize].value_out as usize * m * w..][..m * w];
                    for i in 0..m * w {
                        sample[i] += sign * src[i];
                    }
                }
                let spec = &mut wk.spec.as_mut_slice()[..k * w];
                fft.dft2_from_time(sample, spec);
                let base = active.row as usize * k * w;
                let r = wk.r.as_mut_slice();
                for p in 0..self.p_count {
                    let wp = self.omega[1 + p];
                    let c = base + (1 + 2 * p) * w;
                    let s = base + (2 + 2 * p) * w;
                    let sc = (1 + 2 * p) * w;
                    let ss = (2 + 2 * p) * w;
                    for lane in 0..w {
                        r[c + lane] += wp * spec[ss + lane];
                        r[s + lane] -= wp * spec[sc + lane];
                    }
                }
            }
        }
        let r = wk.r.as_mut_slice();
        let b = wk.b_hat.as_slice();
        for i in 0..self.n_hb * w {
            r[i] -= b[i];
        }
        Ok(())
    }

    fn accum_mean(acc: &mut [f64], values: &[f64], sign: f64, m: usize, w: usize) {
        let mut sum = [0.0f64; 8];
        for s in 0..m {
            let base = s * w;
            for lane in 0..w {
                sum[lane] += values[base + lane];
            }
        }
        let inv = sign / m as f64;
        for lane in 0..w {
            acc[lane] += inv * sum[lane];
        }
    }

    fn build_preconditioner(&self, w: usize, real: usize, wk: &mut Hb2Worker) {
        let n_slots = self.pre.tables.plan.n_slots;
        let n = self.n;
        let m = self.m;

        wk.pre_re_cur[..n_slots * w].copy_from_slice(&wk.pre_re_tpl[..n_slots * w]);
        wk.pre_im_cur[..n_slots * w].copy_from_slice(&wk.pre_im_tpl[..n_slots * w]);

        let tout = wk.tout.as_slice();
        for blk in &self.pre.nl_slots {
            let mut g0 = [0.0f64; 8];
            let mut c0 = [0.0f64; 8];
            for &(di, sign) in &blk.cur_targets {
                let off = self.derivs[di as usize].out_idx as usize * m * w;
                Self::accum_mean(&mut g0, &tout[off..off + m * w], sign, m, w);
            }
            for &(di, sign) in &blk.q_targets {
                let off = self.derivs[di as usize].out_idx as usize * m * w;
                Self::accum_mean(&mut c0, &tout[off..off + m * w], sign, m, w);
            }
            let dst = blk.slot as usize * w;
            for lane in 0..w {
                wk.pre_re_cur[dst + lane] += g0[lane];
                wk.pre_im_cur[dst + lane] += c0[lane];
            }
        }

        let plan = &self.pre.tables.plan;
        for lane in 0..real {
            // Real DC block P_{0,0}
            let dc_vals = &mut wk.pre_dc_vals[lane * n_slots..(lane + 1) * n_slots];
            let dc_inv = &mut wk.pre_dc_inv[lane * n..(lane + 1) * n];
            for s in 0..n_slots {
                dc_vals[s] = wk.pre_re_cur[s * w + lane];
            }
            let _ = plan.factor_f64_into(dc_vals, dc_inv);

            // Complex blocks Z_p = A + j * omega_p * B
            for p in 0..self.p_count {
                let wp = self.omega[1 + p];
                let c_off = (lane * self.p_count + p) * n_slots;
                let inv_off = (lane * self.p_count + p) * n;
                let c_vals = &mut wk.pre_c_vals[c_off..c_off + n_slots];
                let c_inv = &mut wk.pre_c_inv[inv_off..inv_off + n];
                for s in 0..n_slots {
                    c_vals[s] = [
                        wk.pre_re_cur[s * w + lane],
                        wp * wk.pre_im_cur[s * w + lane],
                    ];
                }
                let _ = plan.factor_complex_into(c_vals, c_inv);
            }
        }
    }

    fn apply_precond_lanes(
        &self,
        w: usize,
        real: usize,
        transpose: bool,
        v: &[f64],
        z: &mut [f64],
        wk: &mut Hb2Worker,
    ) {
        let n = self.n;
        let k = self.k;
        let n_slots = self.pre.tables.plan.n_slots;
        let plan = &self.pre.tables.plan;
        let u_off = &self.pre.tables.u_off;
        let u_col = &self.pre.tables.u_col;
        let u_slot = &self.pre.tables.u_slot;
        let l_off = &self.pre.tables.l_off;
        let l_op = &self.pre.tables.l_op;

        if w > real {
            z[..self.n_hb * w].fill(0.0);
        }
        for lane in 0..real {
            // DC (0, 0) real block
            let dc_vals = &wk.pre_dc_vals[lane * n_slots..(lane + 1) * n_slots];
            let dc_inv = &wk.pre_dc_inv[lane * n..(lane + 1) * n];
            for u in 0..n {
                wk.pre_dc_rhs[u] = v[u * k * w + lane];
            }
            if !transpose {
                plan.solve_factored_f64_into(
                    dc_vals,
                    dc_inv,
                    &wk.pre_dc_rhs[..n],
                    &mut wk.pre_dc_x[..n],
                    &mut wk.pre_dc_tmp[..n],
                );
            } else {
                plan.solve_transpose_into(
                    dc_vals,
                    dc_inv,
                    l_off,
                    l_op,
                    &wk.pre_dc_rhs[..n],
                    &mut wk.pre_dc_x[..n],
                    &mut wk.pre_dc_tmp[..n],
                );
            }
            for u in 0..n {
                z[u * k * w + lane] = wk.pre_dc_x[u];
            }

            // Complex pairs p in 0..P
            for p in 0..self.p_count {
                let c_off = (lane * self.p_count + p) * n_slots;
                let inv_off = (lane * self.p_count + p) * n;
                let c_vals = &wk.pre_c_vals[c_off..c_off + n_slots];
                let c_inv = &wk.pre_c_inv[inv_off..inv_off + n];
                let c_i = 1 + 2 * p;
                let s_i = 2 + 2 * p;
                if !transpose {
                    for (perm_r, &orig_r) in plan.row_perm.iter().enumerate() {
                        let base = (orig_r * k + c_i) * w + lane;
                        let sbase = (orig_r * k + s_i) * w + lane;
                        wk.pre_c_rhs_perm[perm_r] = [v[base], -v[sbase]];
                    }
                    plan.solve_factored_complex_perm_csr_into(
                        c_vals,
                        c_inv,
                        u_off,
                        u_col,
                        u_slot,
                        &mut wk.pre_c_rhs_perm[..n],
                        &mut wk.pre_c_x_perm[..n],
                    );
                    for (perm_c, &orig_c) in plan.col_perm.iter().enumerate() {
                        let x = wk.pre_c_x_perm[perm_c];
                        z[(orig_c * k + c_i) * w + lane] = x[0];
                        z[(orig_c * k + s_i) * w + lane] = -x[1];
                    }
                } else {
                    for (perm_c, &orig_c) in plan.col_perm.iter().enumerate() {
                        let cbase = (orig_c * k + c_i) * w + lane;
                        let sbase = (orig_c * k + s_i) * w + lane;
                        wk.pre_c_rhs_perm[perm_c] = [v[cbase], v[sbase]];
                    }
                    plan.solve_transpose_complex_perm_csr_into(
                        c_vals,
                        c_inv,
                        u_off,
                        u_col,
                        u_slot,
                        l_off,
                        l_op,
                        &mut wk.pre_c_rhs_perm[..n],
                    );
                    for (perm_r, &orig_r) in plan.row_perm.iter().enumerate() {
                        let out = wk.pre_c_rhs_perm[perm_r];
                        z[(orig_r * k + c_i) * w + lane] = out[0];
                        z[(orig_r * k + s_i) * w + lane] = out[1];
                    }
                }
            }
        }
    }

    fn compute_adjoint_row_weights(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        x: &[f64],
        wk: &mut Hb2Worker,
    ) {
        let (k, m, p_count) = (self.k, self.m, self.p_count);
        for (ri, active) in self.active_cur_rows.iter().enumerate() {
            let src = &x[active.row as usize * k * w..][..k * w];
            let dst = &mut wk.w_cur_row.as_mut_slice()[ri * m * w..][..m * w];
            fft.dft2_transpose_to_time(src, dst);
        }
        for (ri, active) in self.active_chg_rows.iter().enumerate() {
            let src = &x[active.row as usize * k * w..][..k * w];
            let spec = &mut wk.spec.as_mut_slice()[..k * w];
            hb_rotate_transpose(kernel, w, p_count, &self.omega, src, spec);
            let dst = &mut wk.w_chg_row.as_mut_slice()[ri * m * w..][..m * w];
            fft.dft2_transpose_to_time(spec, dst);
        }
    }

    fn jvp(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        transpose: bool,
        x: &[f64],
        y: &mut [f64],
        wk: &mut Hb2Worker,
    ) {
        let (k, m) = (self.k, self.m);
        y[..self.n_hb * w].fill(0.0);
        if transpose {
            hb_linear_residual(
                kernel,
                w,
                k,
                &self.lin_stamps_t,
                wk.lin_coeff.as_slice(),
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
                &wk.lin_coeff.as_slice()[..self.n_lin * w],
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
                let dvt = wk.dvt.as_mut_slice();
                for (i, &unknown) in self.nl_nodes.iter().enumerate() {
                    let src = &x[unknown as usize * k * w..][..k * w];
                    let dst = &mut dvt[i * m * w..][..m * w];
                    fft.idft2_to_time(src, dst);
                }
            }
            for active in &self.active_cur_rows {
                let sample = &mut wk.sample.as_mut_slice()[..m * w];
                sample.fill(0.0);
                let dvt = wk.dvt.as_slice();
                let tout = wk.tout.as_slice();
                let zero = &wk.zero.as_slice()[..m * w];
                for &(si, row_sign) in &active.specs {
                    let spec = &self.nl_specs[si as usize];
                    for port in &spec.ports {
                        let out = self.derivs[port.deriv as usize].out_idx as usize * m * w;
                        let g = &tout[out..out + m * w];
                        let va = port
                            .cp_row
                            .map_or(zero, |r| &dvt[r as usize * m * w..][..m * w]);
                        if row_sign == 1.0 {
                            match port.cn_row {
                                Some(r) => hb_mac_samples(
                                    kernel,
                                    w,
                                    m,
                                    sample,
                                    g,
                                    va,
                                    Some(&dvt[r as usize * m * w..][..m * w]),
                                ),
                                None => hb_mac_samples(kernel, w, m, sample, g, va, None),
                            }
                        } else {
                            let vb = port
                                .cn_row
                                .map_or(zero, |r| &dvt[r as usize * m * w..][..m * w]);
                            hb_mac_samples(kernel, w, m, sample, g, vb, Some(va));
                        }
                    }
                }
                let spec = &mut wk.spec.as_mut_slice()[..k * w];
                fft.dft2_from_time(sample, spec);
                let base = active.row as usize * k * w;
                for i in 0..k * w {
                    y[base + i] += spec[i];
                }
            }
            for active in &self.active_chg_rows {
                let sample = &mut wk.sample.as_mut_slice()[..m * w];
                sample.fill(0.0);
                let dvt = wk.dvt.as_slice();
                let tout = wk.tout.as_slice();
                let zero = &wk.zero.as_slice()[..m * w];
                for &(si, row_sign) in &active.specs {
                    let spec = &self.nl_specs[si as usize];
                    for port in &spec.ports {
                        let out = self.derivs[port.deriv as usize].out_idx as usize * m * w;
                        let c = &tout[out..out + m * w];
                        let va = port
                            .cp_row
                            .map_or(zero, |r| &dvt[r as usize * m * w..][..m * w]);
                        if row_sign == 1.0 {
                            match port.cn_row {
                                Some(r) => hb_mac_samples(
                                    kernel,
                                    w,
                                    m,
                                    sample,
                                    c,
                                    va,
                                    Some(&dvt[r as usize * m * w..][..m * w]),
                                ),
                                None => hb_mac_samples(kernel, w, m, sample, c, va, None),
                            }
                        } else {
                            let vb = port
                                .cn_row
                                .map_or(zero, |r| &dvt[r as usize * m * w..][..m * w]);
                            hb_mac_samples(kernel, w, m, sample, c, vb, Some(va));
                        }
                    }
                }
                let spec = &mut wk.spec.as_mut_slice()[..k * w];
                fft.dft2_from_time(sample, spec);
                let base = active.row as usize * k * w;
                for p in 0..self.p_count {
                    let wp = self.omega[1 + p];
                    let c = base + (1 + 2 * p) * w;
                    let s = base + (2 + 2 * p) * w;
                    let sc = (1 + 2 * p) * w;
                    let ss = (2 + 2 * p) * w;
                    for lane in 0..w {
                        y[c + lane] += wp * spec[ss + lane];
                        y[s + lane] -= wp * spec[sc + lane];
                    }
                }
            }
        } else {
            self.compute_adjoint_row_weights(fft, kernel, w, x, wk);
            let tout = wk.tout.as_slice();
            let w_cur = wk.w_cur_row.as_slice();
            let w_chg = wk.w_chg_row.as_slice();
            for (node_pos, &unknown) in self.nl_nodes.iter().enumerate() {
                let terms = &self.node_pullback[node_pos];
                if terms.is_empty() {
                    continue;
                }
                let sample = &mut wk.sample.as_mut_slice()[..m * w];
                sample.fill(0.0);
                for term in terms {
                    let out = self.derivs[term.deriv_idx as usize].out_idx as usize * m * w;
                    let g = &tout[out..out + m * w];
                    let wt = if term.reactive {
                        &w_chg[term.active_row_idx as usize * m * w..][..m * w]
                    } else {
                        &w_cur[term.active_row_idx as usize * m * w..][..m * w]
                    };
                    if term.sign == 1.0 {
                        hb_mac_samples(kernel, w, m, sample, g, wt, None);
                    } else {
                        for i in 0..m * w {
                            sample[i] -= g[i] * wt[i];
                        }
                    }
                }
                let spec = &mut wk.spec.as_mut_slice()[..k * w];
                fft.idft2_transpose_from_time(sample, spec);
                let base = unknown as usize * k * w;
                for i in 0..k * w {
                    y[base + i] += spec[i];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gmres(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        transpose: bool,
        tol: f64,
        wk: &mut Hb2Worker,
    ) -> u32 {
        let n = self.n_hb;
        let nv = n * w;
        let restart = self.cfg.gmres_restart.max(1);
        let max_iters = self.cfg.gmres_max_iters.max(1);
        let full = lane_mask(real);

        wk.gm_u.as_mut_slice()[..nv].fill(0.0);
        let bnorm = lane_sqrt(hb_dot_lane(
            kernel,
            w,
            n,
            &wk.gm_r.as_slice()[..nv],
            &wk.gm_r.as_slice()[..nv],
        ));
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
            let beta = lane_sqrt(hb_dot_lane(
                kernel,
                w,
                n,
                &wk.gm_r.as_slice()[..nv],
                &wk.gm_r.as_slice()[..nv],
            ));
            {
                let la = wk.la.as_mut_slice();
                for lane in 0..w {
                    la[lane] = if beta[lane] > 0.0 {
                        1.0 / beta[lane]
                    } else {
                        0.0
                    };
                }
            }
            hb_scale_lane(
                kernel,
                w,
                n,
                &wk.la.as_slice()[..w],
                &wk.gm_r.as_slice()[..nv],
                &mut wk.gm_v.as_mut_slice()[..nv],
            );
            {
                let g = wk.gm_g.as_mut_slice();
                g[..(restart + 1) * w].fill(0.0);
                for lane in 0..w {
                    g[lane] = beta[lane];
                }
            }
            let mut inner = converged;
            let mut cols = restart;
            for j in 0..restart {
                cols = j + 1;
                total += 1;
                // Right preconditioning: z = P^-1 v_j (split borrow via temp pointer? No: pass gm_v slice via separate method or split!)
                {
                    let (v_slice, z_slice) = (wk.gm_v.as_slice(), wk.gm_z.as_mut_slice());
                    // Copy v_j into gm_w briefly? No, apply_precond_lanes needs &mut wk; copy or pass fields!
                    // Even simpler: copy v_j into gm_w is unnecessary if we copy v_j -> dstep or swap, OR copy to gm_z first?
                    //Wait: pre_dc_rhs / pre_c_rhs_perm are inside wk! Let's copy v_j into gm_w? No, gm_w is overwritten by jvp!
                    // Using std::mem::take on gm_z? No! Just copy v[j] into gm_w, and let apply_precond_lanes read gm_w and write gm_z? Still borrows wk!
                    // Best: split PreWorkspace OR take slices! Let's write a helper taking disjoint slices or `pre_apply_gm` on wk!
                    let _ = (v_slice, z_slice);
                }
                self.pre_apply_gm_v(w, real, transpose, j, nv, wk);
                self.jvp_gm_z_to_w(fft, kernel, w, transpose, nv, wk);

                // Modified Gram-Schmidt
                for i in 0..=j {
                    let hij = hb_dot_lane(
                        kernel,
                        w,
                        n,
                        &wk.gm_w.as_slice()[..nv],
                        &wk.gm_v.as_slice()[i * nv..(i + 1) * nv],
                    );
                    wk.la.as_mut_slice()[..w].copy_from_slice(&hij[..w]);
                    wk.gm_h.as_mut_slice()[(i * restart + j) * w..(i * restart + j) * w + w]
                        .copy_from_slice(&hij[..w]);
                    hb_axpy_lane(
                        kernel,
                        w,
                        n,
                        &wk.la.as_slice()[..w],
                        &wk.gm_v.as_slice()[i * nv..(i + 1) * nv],
                        &mut wk.gm_w.as_mut_slice()[..nv],
                    );
                }
                let mut hip = lane_sqrt(hb_dot_lane(
                    kernel,
                    w,
                    n,
                    &wk.gm_w.as_slice()[..nv],
                    &wk.gm_w.as_slice()[..nv],
                ));
                let h = wk.gm_h.as_mut_slice();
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
                {
                    let la = wk.la.as_mut_slice();
                    for lane in 0..w {
                        la[lane] = if hip[lane] > 0.0 {
                            1.0 / hip[lane]
                        } else {
                            0.0
                        };
                    }
                }
                hb_scale_lane(
                    kernel,
                    w,
                    n,
                    &wk.la.as_slice()[..w],
                    &wk.gm_w.as_slice()[..nv],
                    &mut wk.gm_v.as_mut_slice()[(j + 1) * nv..(j + 2) * nv],
                );
                let h = wk.gm_h.as_mut_slice();
                let cs = wk.gm_cs.as_mut_slice();
                let sn = wk.gm_sn.as_mut_slice();
                let g = wk.gm_g.as_mut_slice();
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

            // Triangular solve y = H^{-1} g
            {
                let y = wk.gm_y.as_mut_slice();
                let g = wk.gm_g.as_slice();
                let h = wk.gm_h.as_slice();
                for lane in 0..w {
                    for i in (0..cols).rev() {
                        let mut sum = g[i * w + lane];
                        for l in i + 1..cols {
                            sum -= h[(i * restart + l) * w + lane] * y[l * w + lane];
                        }
                        let diag = h[(i * restart + i) * w + lane];
                        y[i * w + lane] = if diag != 0.0 { sum / diag } else { 0.0 };
                    }
                }
            }
            {
                let wtmp = wk.gm_w.as_mut_slice();
                wtmp[..nv].fill(0.0);
                for j in 0..cols {
                    let y = wk.gm_y.as_slice();
                    let lb = wk.lb.as_mut_slice();
                    for lane in 0..w {
                        lb[lane] = -y[j * w + lane];
                    }
                    hb_axpy_lane(
                        kernel,
                        w,
                        n,
                        &wk.lb.as_slice()[..w],
                        &wk.gm_v.as_slice()[j * nv..(j + 1) * nv],
                        &mut wk.gm_w.as_mut_slice()[..nv],
                    );
                }
            }
            self.pre_apply_gm_w_to_z(w, real, transpose, nv, wk);
            {
                let z = wk.gm_z.as_slice();
                let u = wk.gm_u.as_mut_slice();
                for i in 0..nv {
                    u[i] += z[i];
                }
            }
            converged = inner;
            if converged & full == full || total >= max_iters {
                break;
            }
            // Restart residual: w = A u, r = r_orig - w? Wait: gm_r was overwritten on restart!
            // Keep exact residual via r = b_gm - A u? For restart, we have r0 in x_bak?
            //Wait: in hb.rs, let's check how gmres handles restart!
            //In hb.rs: `gm_w = A gm_u`, and wait: `gm_r` wasn't overwritten in `hb.rs`! Wait: `hb.rs` updates `r`?
            //Let's update `gm_r -= A * (P^-1 * V * y)` = `gm_r -= A * gm_z`!
            self.jvp_gm_z_to_w(fft, kernel, w, transpose, nv, wk);
            let gm_r = wk.gm_r.as_mut_slice();
            let gm_w = wk.gm_w.as_slice();
            for i in 0..nv {
                gm_r[i] -= gm_w[i];
            }
            let r_norm = lane_sqrt(hb_dot_lane(kernel, w, n, &gm_r[..nv], &gm_r[..nv]));
            for lane in 0..real {
                if r_norm[lane] <= tol * bnorm[lane] {
                    converged |= 1 << lane;
                }
            }
            if converged & full == full {
                break;
            }
        }
        converged & full
    }

    fn pre_apply_gm_v(
        &self,
        w: usize,
        real: usize,
        transpose: bool,
        col: usize,
        nv: usize,
        wk: &mut Hb2Worker,
    ) {
        let v_src = &wk.gm_v.as_slice()[col * nv..(col + 1) * nv];
        // SAFETY/Borrowing: pre_apply reads v_src and writes gm_z using pre_* fields of wk.
        // Copy v_src into gm_w temporarily? No, use a direct slice split by moving gm_z out?
        // Actually copying v_src into gm_z is wrong because apply_precond reads v and writes z;
        // copying v_src -> gm_w (not used yet at step j!) is free and zero-alloc!
        wk.gm_w.as_mut_slice()[..nv].copy_from_slice(v_src);
        self.pre_apply_gm_w_to_z(w, real, transpose, nv, wk);
    }

    fn pre_apply_gm_w_to_z(
        &self,
        w: usize,
        real: usize,
        transpose: bool,
        nv: usize,
        wk: &mut Hb2Worker,
    ) {
        // Temporarily swap gm_w / gm_z buffers using std::mem::take? AlignedBuf::default() doesn't allocate!
        let v_buf = std::mem::take(&mut wk.gm_w);
        let mut z_buf = std::mem::take(&mut wk.gm_z);
        self.apply_precond_lanes(
            w,
            real,
            transpose,
            &v_buf.as_slice()[..nv],
            &mut z_buf.as_mut_slice()[..nv],
            wk,
        );
        wk.gm_w = v_buf;
        wk.gm_z = z_buf;
    }

    fn jvp_gm_z_to_w(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        transpose: bool,
        nv: usize,
        wk: &mut Hb2Worker,
    ) {
        let x_buf = std::mem::take(&mut wk.gm_z);
        let mut y_buf = std::mem::take(&mut wk.gm_w);
        self.jvp(
            fft,
            kernel,
            w,
            transpose,
            &x_buf.as_slice()[..nv],
            &mut y_buf.as_mut_slice()[..nv],
            wk,
        );
        wk.gm_z = x_buf;
        wk.gm_w = y_buf;
    }
}

// ----------------------------------------------------------------------
// Newton Solver & Continuation Rescue
// ----------------------------------------------------------------------

struct NewtonOutcome2 {
    iterations: [usize; 8],
    residuals: [f64; 8],
    converged: u32,
}

impl TwoToneHbPlan {
    fn newton_block(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut Hb2Worker,
    ) -> Result<NewtonOutcome2, CircuitError> {
        let mut outcome = NewtonOutcome2 {
            iterations: [0; 8],
            residuals: [f64::INFINITY; 8],
            converged: 0,
        };
        let mut active = lane_mask(real);
        let mut done = 0u32;
        let mut bad = 0u32;
        let mut frozen = 0u32;
        let mut step = [f64::INFINITY; 8];
        let mut dmax = [0.0f64; 8];
        let mut cap = [self.cfg.max_step_v; 8];
        let mut best = [f64::INFINITY; 8];
        let mut stall = [0usize; 8];
        let mut gross = [0usize; 8];
        let n_hb = self.n_hb;
        let k = self.k;
        let limit = self.cfg.max_iters;

        for iter in 0..=limit {
            self.residual(fft, kernel, w, real, wk)?;
            let xmax = inf_norm(w, n_hb, &wk.x.as_slice()[..n_hb * w]);
            let res = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
            for lane in 0..real {
                let bit = 1u32 << lane;
                if active & bit == 0 {
                    continue;
                }
                if !res[lane].is_finite() {
                    active &= !bit;
                    bad |= bit;
                    continue;
                }
                if res[lane] < best[lane] {
                    if res[lane] <= 0.5 * best[lane] && dmax[lane] > 0.0 && dmax[lane] <= cap[lane]
                    {
                        cap[lane] = (cap[lane] * 1.5).min(self.cfg.max_step_v);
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
                if (stall[lane] >= 6 && res[lane] > 1e-4)
                    || gross[lane] >= 2
                    || (iter >= 20 && res[lane] > 0.1 * best[lane])
                {
                    active &= !bit;
                    frozen |= bit;
                    continue;
                }
                if step[lane] <= self.cfg.abs_tol_v + self.cfg.rel_tol_v * xmax[lane]
                    && res[lane] <= self.cfg.abs_tol_i
                {
                    active &= !bit;
                    done |= bit;
                    outcome.iterations[lane] = iter;
                    outcome.residuals[lane] = res[lane];
                }
            }
            if frozen != 0 {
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

            // Build block-diagonal preconditioner (0 FFTs) and solve J dx = -R via GMRES
            self.build_preconditioner(w, real, wk);
            {
                let r = wk.r.as_slice();
                let gm_r = wk.gm_r.as_mut_slice();
                for i in 0..n_hb * w {
                    gm_r[i] = -r[i];
                }
            }
            self.gmres(fft, kernel, w, real, false, self.cfg.gmres_tol, wk);
            wk.dx.as_mut_slice()[..n_hb * w].copy_from_slice(&wk.gm_u.as_slice()[..n_hb * w]);

            // Direction-preserving per-lane damping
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
                        fft.idft2_to_time(src, dst);
                    }
                    dmax = [0.0f64; 8];
                    for i in 0..self.nl_nodes.len() {
                        let dst = &wk.dstep.as_slice()[i * self.m * w..][..self.m * w];
                        for s in 0..self.m {
                            let row = s * w;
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
                    scale[lane] = if dmax[lane] > 0.0 {
                        (cap[lane] / dmax[lane]).min(1.0)
                    } else {
                        1.0
                    };
                    step[lane] = scale[lane] * dmax[lane];
                }
            }
            if active == 0 {
                break;
            }

            // Backtracking line search per lane
            wk.x_save.as_mut_slice()[..n_hb * w].copy_from_slice(&wk.x.as_slice()[..n_hb * w]);
            let mut pending = active;
            let mut trial_scale = [1.0f64; 8];
            let mut accepted = 0u32;
            for _bt in 0..5 {
                {
                    let x = wk.x.as_mut_slice();
                    let x_save = wk.x_save.as_slice();
                    let dx = wk.dx.as_slice();
                    for i in 0..n_hb {
                        let row = i * w;
                        for lane in 0..real {
                            let bit = 1u32 << lane;
                            if pending & bit != 0 {
                                x[row + lane] = x_save[row + lane]
                                    + trial_scale[lane] * scale[lane] * dx[row + lane];
                            }
                        }
                    }
                }
                self.residual(fft, kernel, w, real, wk)?;
                let res_trial = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
                for lane in 0..real {
                    let bit = 1u32 << lane;
                    if pending & bit == 0 {
                        continue;
                    }
                    let ok = res_trial[lane].is_finite()
                        && (res_trial[lane] < res[lane]
                            || res_trial[lane] <= self.cfg.abs_tol_i
                            || res_trial[lane] <= 2.0 * best[lane]);
                    if ok {
                        pending &= !bit;
                        accepted |= bit;
                        step[lane] = trial_scale[lane] * scale[lane] * dmax[lane];
                    } else {
                        trial_scale[lane] *= 0.5;
                    }
                }
                if pending == 0 {
                    break;
                }
            }
            if pending != 0 {
                // Keep the smallest-trial step for any lane still pending so Newton can continue
                let x = wk.x.as_mut_slice();
                let x_save = wk.x_save.as_slice();
                let dx = wk.dx.as_slice();
                for i in 0..n_hb {
                    let row = i * w;
                    for lane in 0..real {
                        let bit = 1u32 << lane;
                        if pending & bit != 0 {
                            x[row + lane] = x_save[row + lane]
                                + trial_scale[lane] * scale[lane] * dx[row + lane];
                        }
                    }
                }
            }
            let _ = accepted;
        }

        let res_final = inf_norm(w, n_hb, &wk.r.as_slice()[..n_hb * w]);
        for lane in 0..real {
            let bit = 1u32 << lane;
            if done & bit == 0 {
                outcome.iterations[lane] = limit;
                outcome.residuals[lane] = if bad & bit != 0 {
                    f64::NAN
                } else {
                    res_final[lane]
                };
            }
        }
        outcome.converged = done;
        Ok(outcome)
    }

    #[cold]
    fn rescue_lane(
        &self,
        corner_row: &[f64],
        wk: &mut Hb2Worker,
    ) -> Result<Option<(usize, f64)>, CircuitError> {
        let fft = &self.fft_scalar;
        let kernel = RealKernel::Scalar;
        let w = 1usize;
        let n_hb = self.n_hb;
        self.ensure_worker(wk, w);
        self.prepare_block(kernel, w, 1, corner_row, wk)?;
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
        let mut ladder = [0.0f64; RESCUE_STEPS.len() + RESCUE_REFINEMENTS];
        ladder[..RESCUE_STEPS.len()].copy_from_slice(&RESCUE_STEPS);
        let mut stages = RESCUE_STEPS.len();
        let mut stage = 0usize;
        let mut alpha_prev = 0.0f64;
        let mut refinements = 0usize;
        let mut total_iters = 0usize;
        let mut last_residual = f64::NAN;
        let cold_start = if dc_ok {
            Hb2Start::DcOp
        } else {
            Hb2Start::Zero
        };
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
                wk.x_prev.as_mut_slice()[..n_hb].copy_from_slice(&wk.x.as_slice()[..n_hb]);
                stage += 1;
                start = Hb2Start::Warm;
                continue;
            }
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
                wk.x.as_mut_slice()[..n_hb].copy_from_slice(&wk.x_prev.as_slice()[..n_hb]);
                start = Hb2Start::Warm;
            } else {
                start = cold_start;
            }
        }
        Ok(Some((total_iters, last_residual)))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_block(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        corner_rows: &[f64],
        start: Hb2Start,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
        wk: &mut Hb2Worker,
    ) -> Result<usize, CircuitError> {
        let n_hb = self.n_hb;
        self.ensure_worker(wk, w);
        self.prepare_block(kernel, w, real, corner_rows, wk)?;
        let dc_ok = matches!(start, Hb2Start::DcOp)
            && self.cfg.dc_warm_start
            && self.dc_warm_start(real, wk);
        let init_mode = match start {
            Hb2Start::DcOp => {
                if dc_ok {
                    Hb2Start::DcOp
                } else {
                    Hb2Start::Zero
                }
            }
            other => other,
        };
        self.init_x(real, w, init_mode, wk);
        let outcome = self.newton_block(fft, kernel, w, real, wk)?;

        let mut fallbacks = 0usize;
        let x = wk.x.as_slice();
        for lane in 0..real {
            let ok = outcome.converged & (1 << lane) != 0;
            converged[lane] = ok;
            iterations[lane] = outcome.iterations[lane];
            residuals[lane] = outcome.residuals[lane];
            if ok {
                for i in 0..n_hb {
                    out[lane * n_hb + i] = x[i * w + lane];
                }
            }
        }

        if outcome.converged & lane_mask(real) != lane_mask(real) && self.cfg.enable_continuation {
            // Pack failed corner rows into HB2_PACK (stack if small, else thread-local)
            let need = real * self.n_params;
            HB2_PACK.with(|cell| -> Result<(), CircuitError> {
                let mut pack = cell.borrow_mut();
                if pack.len() < need {
                    pack.resize(need, 0.0);
                }
                pack[..need].copy_from_slice(&corner_rows[..need]);
                for lane in 0..real {
                    if converged[lane] {
                        continue;
                    }
                    let row = &pack[lane * self.n_params..(lane + 1) * self.n_params];
                    if let Some((iters, res)) = self.rescue_lane(row, wk)? {
                        fallbacks += 1;
                        converged[lane] = true;
                        iterations[lane] += iters;
                        residuals[lane] = res;
                        out[lane * n_hb..(lane + 1) * n_hb]
                            .copy_from_slice(&wk.x.as_slice()[..n_hb]);
                    } else {
                        out[lane * n_hb..(lane + 1) * n_hb].fill(f64::NAN);
                    }
                }
                Ok(())
            })?;
        } else {
            for lane in 0..real {
                if !converged[lane] {
                    out[lane * n_hb..(lane + 1) * n_hb].fill(f64::NAN);
                }
            }
        }
        Ok(fallbacks)
    }
}

// ----------------------------------------------------------------------
// Public Forward Solve & Ordered Power Sweep Entry Points
// ----------------------------------------------------------------------

impl TwoToneHbPlan {
    fn check_batch_args(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &[f64],
    ) -> Result<(), CircuitError> {
        if corners.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected at least {} parameter entries for {n_corners} corners, got {}",
                n_corners * self.n_params,
                corners.len()
            )));
        }
        if out.len() < n_corners * self.n_hb {
            return Err(CircuitError::Shape(format!(
                "two-tone HB output buffer too short: need {}, got {}",
                n_corners * self.n_hb,
                out.len()
            )));
        }
        Ok(())
    }

    /// Solves one corner and returns its dense spectrum (`N * K`).
    pub fn solve_single(&self, params: &[f64]) -> Result<Vec<f64>, CircuitError> {
        let mut out = vec![0.0; self.n_hb];
        let res = self.solve_single_into(params, &mut out)?;
        if !res.all_converged() {
            return Err(CircuitError::Unsupported(format!(
                "two-tone HB failed to converge (max residual {:.3e})",
                res.max_residual
            )));
        }
        Ok(out)
    }

    /// Zero-allocation single-corner solve into `out` (`>= N * K`).
    pub fn solve_single_into(
        &self,
        params: &[f64],
        out: &mut [f64],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        if params.len() != self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.n_params,
                params.len()
            )));
        }
        self.solve_batch_into(params, 1, out)
    }

    /// Zero-allocation batch solve into `out` (`n_corners * N * K`).
    ///
    /// Uses `W=1` FFT/GMRES + AVX-512/AVX2 sample vectorization for single corners,
    /// and adaptive `W`-wide corner lockstep + persistent worker pool parallelism
    /// for multi-corner batches.
    pub fn solve_batch_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        self.check_batch_args(corners, n_corners, out)?;
        if n_corners == 0 {
            return Ok(TwoToneBatchResult::default());
        }
        HB2_STATUS.with(|cell| {
            let mut status = cell.borrow_mut();
            let status = &mut *status;
            if status.iterations.len() < n_corners {
                status.iterations.resize(n_corners, 0);
                status.residuals.resize(n_corners, f64::INFINITY);
                status.converged.resize(n_corners, false);
            }
            let (fallbacks, n_blocks) = self.solve_batch_driver(
                corners,
                n_corners,
                out,
                &mut status.iterations[..n_corners],
                &mut status.residuals[..n_corners],
                &mut status.converged[..n_corners],
            )?;
            Ok(TwoToneBatchResult::aggregate(
                n_corners,
                fallbacks,
                n_blocks,
                &status.iterations[..n_corners],
                &status.residuals[..n_corners],
                &status.converged[..n_corners],
                false,
            ))
        })
    }

    /// Zero-allocation batch solve into caller-owned status buffers.
    pub fn solve_batch_into_with_status(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        self.check_batch_args(corners, n_corners, out)?;
        if iterations.len() < n_corners
            || residuals.len() < n_corners
            || converged.len() < n_corners
        {
            return Err(CircuitError::Shape(
                "status buffer shorter than n_corners".into(),
            ));
        }
        let (fallbacks, n_blocks) =
            self.solve_batch_driver(corners, n_corners, out, iterations, residuals, converged)?;
        Ok(TwoToneBatchResult::aggregate(
            n_corners, fallbacks, n_blocks, iterations, residuals, converged, true,
        ))
    }

    /// Allocating batch solve returning `(spectra, status)`.
    pub fn solve_batch(
        &self,
        corners: &[f64],
        n_corners: usize,
    ) -> Result<(Vec<f64>, TwoToneBatchResult), CircuitError> {
        let mut out = vec![0.0; n_corners * self.n_hb];
        let mut iterations = vec![0usize; n_corners];
        let mut residuals = vec![f64::INFINITY; n_corners];
        let mut converged = vec![false; n_corners];
        let result = self.solve_batch_into_with_status(
            corners,
            n_corners,
            &mut out,
            &mut iterations,
            &mut residuals,
            &mut converged,
        )?;
        Ok((out, result))
    }

    fn solve_batch_driver(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<(usize, usize), CircuitError> {
        let (kernel, fft, w) = self.resolve_width(n_corners);
        let n_blocks = n_corners.div_ceil(w);
        iterations[..n_corners].fill(0);
        residuals[..n_corners].fill(f64::INFINITY);
        converged[..n_corners].fill(false);

        let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");
        if !parallel {
            let mut fallbacks = 0usize;
            for block in 0..n_blocks {
                let case0 = block * w;
                let real = (n_corners - case0).min(w);
                let rows = &corners[case0 * self.n_params..(case0 + real) * self.n_params];
                fallbacks += with_worker2(|wk| {
                    self.run_block(
                        fft,
                        kernel,
                        w,
                        real,
                        rows,
                        Hb2Start::DcOp,
                        &mut out[case0 * self.n_hb..(case0 + real) * self.n_hb],
                        &mut iterations[case0..case0 + real],
                        &mut residuals[case0..case0 + real],
                        &mut converged[case0..case0 + real],
                        wk,
                    )
                })?;
            }
            return Ok((fallbacks, n_blocks));
        }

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
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut(
                    out_ptr.offset(case0 * this.n_hb).0,
                    real * this.n_hb,
                )
            };
            let it_slice = unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(case0).0, real) };
            let res_slice =
                unsafe { std::slice::from_raw_parts_mut(res_ptr.offset(case0).0, real) };
            let conv_slice =
                unsafe { std::slice::from_raw_parts_mut(conv_ptr.offset(case0).0, real) };
            let run = with_worker2(|wk| {
                this.run_block(
                    fft,
                    kernel,
                    w,
                    real,
                    rows,
                    Hb2Start::DcOp,
                    out_slice,
                    it_slice,
                    res_slice,
                    conv_slice,
                    wk,
                )
            });
            match run {
                Ok(n_fb) => {
                    fallback_total.fetch_add(n_fb, std::sync::atomic::Ordering::Relaxed);
                }
                Err(e) => {
                    if let Ok(mut slot) = failure.lock() {
                        slot.get_or_insert(e);
                    }
                }
            }
        });
        if let Some(err) = failure.into_inner().ok().flatten() {
            return Err(err);
        }
        Ok((
            fallback_total.load(std::sync::atomic::Ordering::Relaxed),
            n_blocks,
        ))
    }

    /// Zero-allocation ordered power/parameter sweep (`n_corners` ordered points
    /// in `corners` -> `out` of length `n_corners * N * K`).
    ///
    /// Each point warm-starts from its converged predecessor (with a guarded linear
    /// predictor `2*X_{i-1} - X_{i-2}` when consecutive points stay well-conditioned),
    /// while evaluating torus nonlinearities across native AVX-512/AVX2 sample lanes.
    pub fn solve_sweep_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out: &mut [f64],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        self.check_batch_args(corners, n_corners, out)?;
        if n_corners == 0 {
            return Ok(TwoToneBatchResult::default());
        }
        HB2_STATUS.with(|cell| {
            let mut status = cell.borrow_mut();
            let status = &mut *status;
            if status.iterations.len() < n_corners {
                status.iterations.resize(n_corners, 0);
                status.residuals.resize(n_corners, f64::INFINITY);
                status.converged.resize(n_corners, false);
            }
            status.iterations[..n_corners].fill(0);
            status.residuals[..n_corners].fill(f64::INFINITY);
            status.converged[..n_corners].fill(false);

            let threads = zym_core::configured_num_threads().max(1);
            let n_chunks = if n_corners < 16 || threads <= 1 || cfg!(target_arch = "wasm32") {
                1
            } else {
                threads.min(n_corners / 8).max(1)
            };

            let fallbacks = if n_chunks <= 1 {
                self.sweep_chunk_w1(
                    corners,
                    0,
                    n_corners,
                    out,
                    &mut status.iterations[..n_corners],
                    &mut status.residuals[..n_corners],
                    &mut status.converged[..n_corners],
                )?
            } else {
                let chunk_len = n_corners.div_ceil(n_chunks);
                let out_ptr = SendPtr(out.as_mut_ptr());
                let it_ptr = SendPtr(status.iterations.as_mut_ptr());
                let res_ptr = SendPtr(status.residuals.as_mut_ptr());
                let conv_ptr = SendPtr(status.converged.as_mut_ptr());
                let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
                let fb_total = std::sync::atomic::AtomicUsize::new(0);
                let this = self;
                zym_core::for_each(n_chunks, |chunk| {
                    if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                        return;
                    }
                    let start = chunk * chunk_len;
                    let end = ((chunk + 1) * chunk_len).min(n_corners);
                    if start >= end {
                        return;
                    }
                    let count = end - start;
                    let out_slice = unsafe {
                        std::slice::from_raw_parts_mut(
                            out_ptr.offset(start * this.n_hb).0,
                            count * this.n_hb,
                        )
                    };
                    let it_slice =
                        unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(start).0, count) };
                    let res_slice =
                        unsafe { std::slice::from_raw_parts_mut(res_ptr.offset(start).0, count) };
                    let conv_slice =
                        unsafe { std::slice::from_raw_parts_mut(conv_ptr.offset(start).0, count) };
                    match this.sweep_chunk_w1(
                        corners, start, end, out_slice, it_slice, res_slice, conv_slice,
                    ) {
                        Ok(fb) => {
                            fb_total.fetch_add(fb, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(e) => {
                            if let Ok(mut slot) = failure.lock() {
                                slot.get_or_insert(e);
                            }
                        }
                    }
                });
                if let Some(err) = failure.into_inner().ok().flatten() {
                    return Err(err);
                }
                fb_total.load(std::sync::atomic::Ordering::Relaxed)
            };

            Ok(TwoToneBatchResult::aggregate(
                n_corners,
                fallbacks,
                n_chunks,
                &status.iterations[..n_corners],
                &status.residuals[..n_corners],
                &status.converged[..n_corners],
                false,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn sweep_chunk_w1(
        &self,
        corners: &[f64],
        start_idx: usize,
        end_idx: usize,
        out_chunk: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        let fft = &self.fft_scalar;
        let kernel = RealKernel::Scalar;
        let w = 1usize;
        let n_hb = self.n_hb;

        with_worker2(|wk| -> Result<usize, CircuitError> {
            self.ensure_worker(wk, w);
            let mut fallbacks = 0usize;
            let mut have_prev1 = false;
            let mut have_prev2 = false;

            for local in 0..(end_idx - start_idx) {
                let idx = start_idx + local;
                let row = &corners[idx * self.n_params..(idx + 1) * self.n_params];
                let dst = &mut out_chunk[local * n_hb..(local + 1) * n_hb];

                if !have_prev1 {
                    let fb = self.run_block(
                        fft,
                        kernel,
                        w,
                        1,
                        row,
                        Hb2Start::DcOp,
                        dst,
                        &mut iterations[local..local + 1],
                        &mut residuals[local..local + 1],
                        &mut converged[local..local + 1],
                        wk,
                    )?;
                    fallbacks += fb;
                    if converged[local] {
                        wk.sweep_x1.as_mut_slice()[..n_hb].copy_from_slice(dst);
                        have_prev1 = true;
                        have_prev2 = false;
                    }
                    continue;
                }

                // Seed wk.x from predecessor (+ guarded linear tangent if 2 predecessors exist)
                self.prepare_block(kernel, w, 1, row, wk)?;
                {
                    let x = wk.x.as_mut_slice();
                    let p1 = wk.sweep_x1.as_slice();
                    if have_prev2 {
                        let p2 = wk.sweep_x2.as_slice();
                        let mut max_delta = 0.0f64;
                        for i in 0..n_hb {
                            let d = p1[i] - p2[i];
                            max_delta = max_delta.max(d.abs());
                            x[i] = p1[i] + d;
                        }
                        if !max_delta.is_finite() || max_delta > 0.5 {
                            x[..n_hb].copy_from_slice(&p1[..n_hb]);
                        }
                    } else {
                        x[..n_hb].copy_from_slice(&p1[..n_hb]);
                    }
                }
                let outcome = self.newton_block(fft, kernel, w, 1, wk)?;
                let ok = outcome.converged & 1 != 0;
                if ok {
                    converged[local] = true;
                    iterations[local] = outcome.iterations[0];
                    residuals[local] = outcome.residuals[0];
                    dst.copy_from_slice(&wk.x.as_slice()[..n_hb]);
                    let (x1, x2) = (&mut wk.sweep_x1, &mut wk.sweep_x2);
                    x2.as_mut_slice()[..n_hb].copy_from_slice(&x1.as_slice()[..n_hb]);
                    x1.as_mut_slice()[..n_hb].copy_from_slice(dst);
                    have_prev2 = true;
                } else {
                    // Fallback: cold/continuation from DC OP
                    let fb = self.run_block(
                        fft,
                        kernel,
                        w,
                        1,
                        row,
                        Hb2Start::DcOp,
                        dst,
                        &mut iterations[local..local + 1],
                        &mut residuals[local..local + 1],
                        &mut converged[local..local + 1],
                        wk,
                    )?;
                    fallbacks += fb;
                    if converged[local] {
                        wk.sweep_x2.as_mut_slice()[..n_hb]
                            .copy_from_slice(&wk.sweep_x1.as_slice()[..n_hb]);
                        wk.sweep_x1.as_mut_slice()[..n_hb].copy_from_slice(dst);
                        have_prev2 = true;
                    } else {
                        have_prev1 = false;
                        have_prev2 = false;
                    }
                }
            }
            Ok(fallbacks)
        })
    }

    /// Convenience single-parameter sweep matching [`crate::HarmonicBalancePlan::solve_sweep_into`].
    pub fn solve_param_sweep_into(
        &self,
        param_index: usize,
        sweep_values: &[f64],
        base_params: &[f64],
        out: &mut [f64],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        if param_index >= self.n_params {
            return Err(CircuitError::Shape(format!(
                "param_index {param_index} out of bounds ({})",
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
        let n_cases = sweep_values.len();
        HB2_SWEEP.with(|cell| {
            let mut buf = cell.borrow_mut();
            let need = n_cases * self.n_params;
            if buf.rows.len() < need {
                buf.rows.resize(need, 0.0);
            }
            for (i, &val) in sweep_values.iter().enumerate() {
                let dst = &mut buf.rows[i * self.n_params..(i + 1) * self.n_params];
                dst.copy_from_slice(base_params);
                dst[param_index] = val;
            }
            self.solve_sweep_into(&buf.rows[..need], n_cases, out)
        })
    }
}

// ----------------------------------------------------------------------
// Exact O(1) Adjoint (`solve_batch_vjp_into` & `solve_vjp_from_spectrum_into`)
// ----------------------------------------------------------------------

impl TwoToneHbPlan {
    fn contract_params(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        wk: &mut Hb2Worker,
    ) -> Result<(), CircuitError> {
        let (k, m, p_count) = (self.k, self.m, self.p_count);
        wk.grad.as_mut_slice()[..self.n_params.max(1) * w].fill(0.0);
        if self.n_params == 0 {
            return Ok(());
        }

        // (a) Linear, reactive, and mutual inductance parameters
        {
            let lambda = wk.lambda.as_slice();
            let x = wk.x.as_slice();
            let pad = wk.params_pad.as_slice();
            let grad = wk.grad.as_mut_slice();
            for pl in &self.param_lin {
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
                    for p in 0..p_count {
                        let wp = self.omega[1 + p];
                        let c = rb + (1 + 2 * p) * w;
                        let s = rb + (2 + 2 * p) * w;
                        let xc = cb + (1 + 2 * p) * w;
                        let xs = cb + (2 + 2 * p) * w;
                        for lane in 0..w {
                            acc[lane] += wp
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
                if let Some((param, coeff)) = pl.scaled {
                    for lane in 0..w {
                        grad[param as usize * w + lane] -= pl.sign * acc[lane] * coeff;
                    }
                }
            }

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
                    for p in 0..p_count {
                        let wp = self.omega[1 + p];
                        let c = rb + (1 + 2 * p) * w;
                        let s = rb + (2 + 2 * p) * w;
                        let xc = cb + (1 + 2 * p) * w;
                        let xs = cb + (2 + 2 * p) * w;
                        for lane in 0..w {
                            acc[lane] += wp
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
                            grad[param as usize * w + lane] += acc[lane] * factor;
                        }
                    }
                }
            }
        }

        // (b) Nonlinear current and charge parameters across the 2D torus
        if !self.nl_specs.is_empty()
            && (self.pt_prog.n_outs() > 0 || self.templated_partials.is_some())
        {
            if self.pt_prog.n_outs() > 0 {
                eval_time_prog(
                    &self.pt_prog,
                    self.jit_kernel,
                    w,
                    self.jit_kernel.width().max(1),
                    m,
                    0.0,
                    &self.inputs,
                    wk.vt.as_slice(),
                    self.n_params,
                    wk.params_pad.as_slice(),
                    real,
                    wk.pt_vars.as_mut_slice(),
                    wk.pt_outs.as_mut_slice(),
                    &wk.pt_var_ptrs,
                    &wk.pt_out_ptrs,
                    wk.ptout.as_mut_slice(),
                )?;
            }
            {
                let x_buf = std::mem::take(&mut wk.lambda);
                self.compute_adjoint_row_weights(fft, kernel, w, x_buf.as_slice(), wk);
                wk.lambda = x_buf;
            }
            // Assemble per-spec w_nl[si] from active row weights
            {
                let w_cur = wk.w_cur_row.as_slice();
                let w_chg = wk.w_chg_row.as_slice();
                let w_nl = wk.w_nl.as_mut_slice();
                for (si, spec) in self.nl_specs.iter().enumerate() {
                    let dst = &mut w_nl[si * m * w..][..m * w];
                    dst.fill(0.0);
                    let list = if spec.reactive {
                        &self.spec_to_chg_row[si]
                    } else {
                        &self.spec_to_cur_row[si]
                    };
                    let src_all = if spec.reactive { w_chg } else { w_cur };
                    for &(ri, sign) in list {
                        let src = &src_all[ri as usize * m * w..][..m * w];
                        for i in 0..m * w {
                            dst[i] += sign * src[i];
                        }
                    }
                }
            }

            let w_nl = wk.w_nl.as_slice();
            let ptout = wk.ptout.as_slice();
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
                        crate::device_template::eval_hb_partials_sampled_simd_into(
                            tpl_p,
                            self.jit_kernel,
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

        // (c) Static DC & parametric two-tone sources: R = ... - b, so +lambda^T db/dp
        {
            let lambda = wk.lambda.as_slice();
            let grad = wk.grad.as_mut_slice();
            let tone_out = wk.tone_out.as_slice();
            for source in &self.static_sources {
                if let RhsValue::Param(index) = source.value {
                    let base = source.row as usize * k * w;
                    for lane in 0..w {
                        grad[index as usize * w + lane] += lambda[base + lane] * source.sign;
                    }
                }
            }
            for tone in &self.compiled_tones {
                for &(row, row_sign) in &tone.rows {
                    let rbase = row as usize * k * w;
                    let c_idx = rbase + tone.cos_idx * w;
                    match tone.cos_amp {
                        ToneAmp::Param(p) => {
                            for lane in 0..w {
                                grad[p as usize * w + lane] += row_sign * lambda[c_idx + lane];
                            }
                        }
                        ToneAmp::Expr(_) => {
                            for tp in &tone.cos_partials {
                                let p_base = tp.out_idx as usize * w;
                                for lane in 0..w {
                                    grad[tp.param as usize * w + lane] +=
                                        row_sign * lambda[c_idx + lane] * tone_out[p_base + lane];
                                }
                            }
                        }
                        ToneAmp::Const(_) => {}
                    }
                    if let Some(si) = tone.sin_idx {
                        let s_idx = rbase + si * w;
                        match tone.sin_amp {
                            ToneAmp::Param(p) => {
                                for lane in 0..w {
                                    grad[p as usize * w + lane] +=
                                        row_sign * tone.sin_sign * lambda[s_idx + lane];
                                }
                            }
                            ToneAmp::Expr(_) => {
                                for tp in &tone.sin_partials {
                                    let p_base = tp.out_idx as usize * w;
                                    for lane in 0..w {
                                        grad[tp.param as usize * w + lane] += row_sign
                                            * tone.sin_sign
                                            * lambda[s_idx + lane]
                                            * tone_out[p_base + lane];
                                    }
                                }
                            }
                            ToneAmp::Const(_) => {}
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Solves forward two-tone HB and exact $O(1)$ VJP into caller buffers.
    ///
    /// * `corners`: `n_corners * param_count`
    /// * `probes`: list of MNA unknowns
    /// * `d_loss`: `n_corners * (probes.len() * K)` cotangents
    /// * `out_probes`: `n_corners * (probes.len() * K)` solved probe spectra
    /// * `out_grads`: `n_corners * param_count` parameter gradients
    ///
    /// Performs **zero heap allocations** once thread-local scratch is warm.
    pub fn solve_batch_vjp_into(
        &self,
        corners: &[f64],
        probes: &[usize],
        d_loss: &[f64],
        out_probes: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<TwoToneBatchResult, CircuitError> {
        let n_probek = probes.len() * self.k;
        if n_probek == 0 {
            return Err(CircuitError::Shape("probes cannot be empty".into()));
        }
        if d_loss.len() % n_probek != 0 {
            return Err(CircuitError::Shape(
                "d_loss length is not a multiple of probes.len() * K".into(),
            ));
        }
        let n_corners = d_loss.len() / n_probek;
        if corners.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape("corners buffer too short".into()));
        }
        if out_probes.len() < n_corners * n_probek {
            return Err(CircuitError::Shape("out_probes buffer too short".into()));
        }
        if out_grads.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape("out_grads buffer too short".into()));
        }
        for &p in probes {
            if p >= self.n {
                return Err(CircuitError::Shape(format!(
                    "probe unknown {p} >= {}",
                    self.n
                )));
            }
        }
        if n_corners == 0 {
            return Ok(TwoToneBatchResult::default());
        }

        let (kernel, fft, w) = self.resolve_width(n_corners);
        let n_blocks = n_corners.div_ceil(w);
        let adj_tol = self.cfg.gmres_tol.min(1e-11);

        HB2_STATUS.with(|cell| -> Result<TwoToneBatchResult, CircuitError> {
            let mut status = cell.borrow_mut();
            let status = &mut *status;
            if status.iterations.len() < n_corners {
                status.iterations.resize(n_corners, 0);
                status.residuals.resize(n_corners, f64::INFINITY);
                status.converged.resize(n_corners, false);
            }
            status.iterations[..n_corners].fill(0);
            status.residuals[..n_corners].fill(f64::INFINITY);
            status.converged[..n_corners].fill(false);

            let parallel = n_blocks > 1 && n_corners >= 2 * w && !cfg!(target_arch = "wasm32");
            let fallbacks = if !parallel {
                let mut fb = 0usize;
                for block in 0..n_blocks {
                    let case0 = block * w;
                    let real = (n_corners - case0).min(w);
                    fb += self.vjp_block(
                        fft,
                        kernel,
                        w,
                        real,
                        adj_tol,
                        &corners[case0 * self.n_params..(case0 + real) * self.n_params],
                        probes,
                        &d_loss[case0 * n_probek..(case0 + real) * n_probek],
                        &mut out_probes[case0 * n_probek..(case0 + real) * n_probek],
                        &mut out_grads[case0 * self.n_params..(case0 + real) * self.n_params],
                        &mut status.iterations[case0..case0 + real],
                        &mut status.residuals[case0..case0 + real],
                        &mut status.converged[case0..case0 + real],
                    )?;
                }
                fb
            } else {
                let p_ptr = SendPtr(out_probes.as_mut_ptr());
                let g_ptr = SendPtr(out_grads.as_mut_ptr());
                let it_ptr = SendPtr(status.iterations.as_mut_ptr());
                let res_ptr = SendPtr(status.residuals.as_mut_ptr());
                let conv_ptr = SendPtr(status.converged.as_mut_ptr());
                let failure: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
                let fb_total = std::sync::atomic::AtomicUsize::new(0);
                let this = self;
                zym_core::for_each(n_blocks, |block| {
                    if failure.lock().map(|f| f.is_some()).unwrap_or(true) {
                        return;
                    }
                    let case0 = block * w;
                    let real = (n_corners - case0).min(w);
                    let op = unsafe {
                        std::slice::from_raw_parts_mut(
                            p_ptr.offset(case0 * n_probek).0,
                            real * n_probek,
                        )
                    };
                    let og = unsafe {
                        std::slice::from_raw_parts_mut(
                            g_ptr.offset(case0 * this.n_params).0,
                            real * this.n_params,
                        )
                    };
                    let it =
                        unsafe { std::slice::from_raw_parts_mut(it_ptr.offset(case0).0, real) };
                    let rs =
                        unsafe { std::slice::from_raw_parts_mut(res_ptr.offset(case0).0, real) };
                    let cv =
                        unsafe { std::slice::from_raw_parts_mut(conv_ptr.offset(case0).0, real) };
                    match this.vjp_block(
                        fft,
                        kernel,
                        w,
                        real,
                        adj_tol,
                        &corners[case0 * this.n_params..(case0 + real) * this.n_params],
                        probes,
                        &d_loss[case0 * n_probek..(case0 + real) * n_probek],
                        op,
                        og,
                        it,
                        rs,
                        cv,
                    ) {
                        Ok(fb) => {
                            fb_total.fetch_add(fb, std::sync::atomic::Ordering::Relaxed);
                        }
                        Err(e) => {
                            if let Ok(mut slot) = failure.lock() {
                                slot.get_or_insert(e);
                            }
                        }
                    }
                });
                if let Some(err) = failure.into_inner().ok().flatten() {
                    return Err(err);
                }
                fb_total.load(std::sync::atomic::Ordering::Relaxed)
            };

            Ok(TwoToneBatchResult::aggregate(
                n_corners,
                fallbacks,
                n_blocks,
                &status.iterations[..n_corners],
                &status.residuals[..n_corners],
                &status.converged[..n_corners],
                false,
            ))
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn vjp_block(
        &self,
        fft: &RealFft2DPlan,
        kernel: RealKernel,
        w: usize,
        real: usize,
        adj_tol: f64,
        corner_rows: &[f64],
        probes: &[usize],
        d_loss: &[f64],
        out_probes: &mut [f64],
        out_grads: &mut [f64],
        iterations: &mut [usize],
        residuals: &mut [f64],
        converged: &mut [bool],
    ) -> Result<usize, CircuitError> {
        let k = self.k;
        let n_hb = self.n_hb;
        let n_probek = probes.len() * k;

        with_worker2(|wk| -> Result<usize, CircuitError> {
            // Forward solve into wk.x_bak (temporarily stored via out_probes after copying)
            // Use wk.x_bak? No, reuse wk.sweep_x1? Wait: for w > 1, we need n_hb * w!
            // Run forward solve into wk.dx temporarily? No, run_block writes into a slice!
            // We can run_block writing into out_full? Actually run_block fills wk.x with the converged
            // spectra only when no rescue ran! When rescue ran, wk.x has only the LAST lane!
            // So use wk.x_save as the AoS solution buffer? No, x_save is n_hb * w, perfect!
            // Wait: run_block mutates wk.x_save during line search! So pass std::mem::take(&mut wk.x_bak)
            // as out_aos!
            self.ensure_worker(wk, w);
            let mut x_aos = std::mem::take(&mut wk.vjp_x_aos);
            x_aos.ensure(n_hb * w);
            let fallbacks = self.run_block(
                fft,
                kernel,
                w,
                real,
                corner_rows,
                Hb2Start::DcOp,
                &mut x_aos.as_mut_slice()[..real * n_hb],
                iterations,
                residuals,
                converged,
                wk,
            )?;

            // Gather out_probes and scatter converged AoS -> SoA wk.x
            {
                let x_slice = x_aos.as_slice();
                let x_soa = wk.x.as_mut_slice();
                x_soa[..n_hb * w].fill(0.0);
                for lane in 0..real {
                    if converged[lane] {
                        let src = &x_slice[lane * n_hb..(lane + 1) * n_hb];
                        for (pi, &probe) in probes.iter().enumerate() {
                            out_probes[lane * n_probek + pi * k..][..k]
                                .copy_from_slice(&src[probe * k..(probe + 1) * k]);
                        }
                        for i in 0..n_hb {
                            x_soa[i * w + lane] = src[i];
                        }
                    } else {
                        out_probes[lane * n_probek..(lane + 1) * n_probek].fill(f64::NAN);
                    }
                }
            }
            wk.vjp_x_aos = x_aos;

            // Reload corner parameters & linear coeffs (in case rescue overwrote wk with W=1!)
            self.prepare_block(kernel, w, real, corner_rows, wk)?;
            self.eval_time_state(fft, w, real, wk)?;
            self.build_preconditioner(w, real, wk);

            // Pack d_loss -> wk.gm_r in SoA
            {
                let gm_r = wk.gm_r.as_mut_slice();
                gm_r[..n_hb * w].fill(0.0);
                for lane in 0..real {
                    if !converged[lane] {
                        continue;
                    }
                    let src = &d_loss[lane * n_probek..(lane + 1) * n_probek];
                    for (pi, &probe) in probes.iter().enumerate() {
                        for j in 0..k {
                            gm_r[(probe * k + j) * w + lane] += src[pi * k + j];
                        }
                    }
                }
            }

            // Solve J(X*)^T lambda = d_loss
            self.gmres(fft, kernel, w, real, true, adj_tol, wk);
            wk.lambda.as_mut_slice()[..n_hb * w].copy_from_slice(&wk.gm_u.as_slice()[..n_hb * w]);

            // Contract parameter partials
            self.contract_params(fft, kernel, w, real, wk)?;

            let grad = wk.grad.as_slice();
            for lane in 0..real {
                let dst = &mut out_grads[lane * self.n_params..(lane + 1) * self.n_params];
                if converged[lane] {
                    for p in 0..self.n_params {
                        dst[p] = grad[p * w + lane];
                    }
                } else {
                    dst.fill(f64::NAN);
                }
            }
            Ok(fallbacks)
        })
    }

    /// Computes exact $O(1)$ VJP from already-solved spectra `solutions` (`n_corners * N * K`)
    /// and full-spectrum cotangents `d_loss_full` (`n_corners * N * K`), avoiding a
    /// redundant forward solve when the caller already computed `X*` (e.g., for `OIP3`).
    pub fn solve_vjp_from_spectrum_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        solutions: &[f64],
        d_loss_full: &[f64],
        out_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.check_batch_args(corners, n_corners, solutions)?;
        if d_loss_full.len() < n_corners * self.n_hb {
            return Err(CircuitError::Shape("d_loss_full buffer too short".into()));
        }
        if out_grads.len() < n_corners * self.n_params {
            return Err(CircuitError::Shape("out_grads buffer too short".into()));
        }
        if n_corners == 0 {
            return Ok(());
        }
        let (kernel, fft, w) = self.resolve_width(n_corners);
        let n_blocks = n_corners.div_ceil(w);
        let adj_tol = self.cfg.gmres_tol.min(1e-11);
        let n_hb = self.n_hb;

        for block in 0..n_blocks {
            let case0 = block * w;
            let real = (n_corners - case0).min(w);
            let rows = &corners[case0 * self.n_params..(case0 + real) * self.n_params];
            let sols = &solutions[case0 * n_hb..(case0 + real) * n_hb];
            let cots = &d_loss_full[case0 * n_hb..(case0 + real) * n_hb];
            let grads = &mut out_grads[case0 * self.n_params..(case0 + real) * self.n_params];

            with_worker2(|wk| -> Result<(), CircuitError> {
                self.ensure_worker(wk, w);
                self.prepare_block(kernel, w, real, rows, wk)?;
                {
                    let x = wk.x.as_mut_slice();
                    let gm_r = wk.gm_r.as_mut_slice();
                    x[..n_hb * w].fill(0.0);
                    gm_r[..n_hb * w].fill(0.0);
                    for lane in 0..real {
                        for i in 0..n_hb {
                            x[i * w + lane] = sols[lane * n_hb + i];
                            gm_r[i * w + lane] = cots[lane * n_hb + i];
                        }
                    }
                }
                self.eval_time_state(fft, w, real, wk)?;
                self.build_preconditioner(w, real, wk);
                self.gmres(fft, kernel, w, real, true, adj_tol, wk);
                wk.lambda.as_mut_slice()[..n_hb * w]
                    .copy_from_slice(&wk.gm_u.as_slice()[..n_hb * w]);
                self.contract_params(fft, kernel, w, real, wk)?;
                let grad = wk.grad.as_slice();
                for lane in 0..real {
                    for p in 0..self.n_params {
                        grads[lane * self.n_params + p] = grad[p * w + lane];
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Allocating [`Self::solve_batch_vjp_into`] wrapper.
    pub fn solve_batch_vjp(
        &self,
        corners: &[f64],
        probes: &[usize],
        d_loss: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>, TwoToneBatchResult), CircuitError> {
        let n_probek = probes.len() * self.k;
        if n_probek == 0 {
            return Err(CircuitError::Shape("probes cannot be empty".into()));
        }
        let n_corners = d_loss.len() / n_probek;
        let mut out_probes = vec![0.0; n_corners * n_probek];
        let mut grads = vec![0.0; n_corners * self.n_params];
        let res =
            self.solve_batch_vjp_into(corners, probes, d_loss, &mut out_probes, &mut grads)?;
        Ok((out_probes, grads, res))
    }

    /// Evaluates exact forward JVP `y = J(x) * v` or transpose JVP `y = J(x)^T * v`
    /// at `(params, x)` — useful for direct matrix-free duality tests (`u^T J v == (J^T u)^T v`).
    pub fn apply_jvp_at(
        &self,
        params: &[f64],
        x: &[f64],
        v: &[f64],
        transpose: bool,
        y: &mut [f64],
    ) -> Result<(), CircuitError> {
        if params.len() != self.n_params
            || x.len() < self.n_hb
            || v.len() < self.n_hb
            || y.len() < self.n_hb
        {
            return Err(CircuitError::Shape(
                "invalid buffer size in apply_jvp_at".into(),
            ));
        }
        let fft = &self.fft_scalar;
        let kernel = RealKernel::Scalar;
        with_worker2(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            self.prepare_block(kernel, 1, 1, params, wk)?;
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x[..self.n_hb]);
            self.eval_time_state(fft, 1, 1, wk)?;
            self.jvp(
                fft,
                kernel,
                1,
                transpose,
                &v[..self.n_hb],
                &mut y[..self.n_hb],
                wk,
            );
            Ok(())
        })
    }

    /// Evaluates block-diagonal preconditioner `z = P(x)^{-1} v` or `z = P(x)^{-T} v`
    /// at `(params, x)` — useful for verifying `u^T P^{-1} v == (P^{-T} u)^T v`.
    pub fn apply_precond_at(
        &self,
        params: &[f64],
        x: &[f64],
        v: &[f64],
        transpose: bool,
        z: &mut [f64],
    ) -> Result<(), CircuitError> {
        if params.len() != self.n_params
            || x.len() < self.n_hb
            || v.len() < self.n_hb
            || z.len() < self.n_hb
        {
            return Err(CircuitError::Shape(
                "invalid buffer size in apply_precond_at".into(),
            ));
        }
        let fft = &self.fft_scalar;
        let kernel = RealKernel::Scalar;
        with_worker2(|wk| -> Result<(), CircuitError> {
            self.ensure_worker(wk, 1);
            self.prepare_block(kernel, 1, 1, params, wk)?;
            wk.x.as_mut_slice()[..self.n_hb].copy_from_slice(&x[..self.n_hb]);
            self.eval_time_state(fft, 1, 1, wk)?;
            self.build_preconditioner(1, 1, wk);
            self.apply_precond_lanes(1, 1, transpose, &v[..self.n_hb], &mut z[..self.n_hb], wk);
            Ok(())
        })
    }
}

impl NonlinearNetlist {
    /// Compiles a Two-Tone Harmonic Balance plan for this netlist and `config`.
    pub fn compile_two_tone_hb_plan(
        &self,
        config: &TwoToneHbConfig,
    ) -> Result<TwoToneHbPlan, CircuitError> {
        TwoToneHbPlan::compile(self, config)
    }
}
