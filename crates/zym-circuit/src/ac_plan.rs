//! Tier 3: compiled sparse complex AC sweeps for large netlists.
//!
//! The Markowitz ordering and the static L/U slot schedule are compiled once
//! per topology from the structural sparsity pattern. Every frequency and every
//! corner then reuses the same [`SparseLuPlan`] with a compact per-slot
//! `(a0, a1)` coefficient table (`Z(s) = a0 + a1*s`), so no ordering, symbolic
//! factorization or heap allocation happens in the inner loop.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};

use zym_core::SimdMode;
use zym_jit::interp::Complex64;
use zym_linalg::{compile_with_ordering, markowitz_order, SparseLuPlan};

#[cfg(not(target_arch = "wasm32"))]
use crate::ac_simd::transpose_sens;
use crate::ac_simd::{
    auto_kernel, complex_inv_host, isa_available, solve_block, solve_block_adjoint, ComplexSched,
    Kernel, KernelScratch,
};
use crate::netlist::{Element, Netlist, NodeId, GND};
use crate::CircuitError;

pub use crate::ac_simd::ElemDerivStamp;

/// Options for compiling an AC plan.
#[derive(Clone, Copy, Debug)]
pub struct AcPlanConfig {
    pub out_p: NodeId,
    pub out_n: NodeId,
    /// Element index used as the unit excitation. `None` selects the first
    /// independent source; all other sources are zeroed for the transfer.
    pub excitation: Option<usize>,
    /// Optional tiny diagonal conductance for ill-conditioned DC points.
    pub gmin: f64,
}

impl AcPlanConfig {
    pub fn new(out_p: NodeId, out_n: NodeId) -> Self {
        Self {
            out_p,
            out_n,
            excitation: None,
            gmin: 0.0,
        }
    }
}

/// Reads the `ZYM_AC_SIMD` diagnostic override.
fn ac_simd_env() -> SimdMode {
    SimdMode::from_env("ZYM_AC_SIMD")
}

/// Complex SIMD tile width used by the noise engine.
pub(crate) fn noise_width(mode: SimdMode) -> usize {
    resolve_mode(mode).width()
}

/// Resolves one AC sweep's concrete kernel.
pub(crate) fn resolve_mode(mode: SimdMode) -> Kernel {
    match mode {
        SimdMode::Off => Kernel::Scalar,
        SimdMode::Auto => auto_kernel(),
        SimdMode::Avx2 => {
            if isa_available(Kernel::Avx2) {
                Kernel::Avx2
            } else {
                Kernel::Scalar
            }
        }
        SimdMode::Avx512 => {
            if isa_available(Kernel::Avx512) {
                Kernel::Avx512
            } else {
                Kernel::Scalar
            }
        }
    }
}

/// Result of a primal + graded-adjoint AC sweep.
#[derive(Clone, Debug)]
pub struct AcSensitivitySweep {
    /// `H(j*omega)` for every requested frequency.
    pub values: Vec<Complex64>,
    /// Element indices selected by the caller (all elements for an empty
    /// selection).
    pub elements: Vec<usize>,
    /// Complex sensitivities in element-major order:
    /// `sens[k * n_freq + i] = dH(j*omega_i)/d p_{elements[k]}`.
    pub sens: Vec<Complex64>,
}

/// Failure modes of a compiled AC sweep.
#[derive(Clone, Debug, PartialEq)]
pub enum AcSweepError {
    /// A zero pivot at this frequency index (never silent NaN).
    SingularAtFreq(usize),
    /// A single-point solve hit a zero pivot outside a sweep.
    Singular,
    /// Stamping/layout failure.
    Circuit(CircuitError),
}

impl std::fmt::Display for AcSweepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SingularAtFreq(i) => write!(f, "AC sweep singular at frequency {i}"),
            Self::Singular => write!(f, "AC solve singular"),
            Self::Circuit(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for AcSweepError {}

impl From<CircuitError> for AcSweepError {
    fn from(e: CircuitError) -> Self {
        Self::Circuit(e)
    }
}

/// Reusable thread-local (per-worker) complex LU scratch.
#[derive(Clone, Debug, Default)]
pub struct AcScratch {
    vals: Vec<Complex64>,
    rhs: Vec<Complex64>,
    x_perm: Vec<Complex64>,
    x: Vec<Complex64>,
    adj: Vec<Complex64>,
    piv_inv: Vec<Complex64>,
    a0: Vec<f64>,
    a1: Vec<f64>,
    rhs_const: Vec<f64>,
    z_buf: Vec<Complex64>,
    b_buf: Vec<Complex64>,
    simd: KernelScratch,
}

impl AcScratch {
    fn ensure(&mut self, n_slots: usize, n: usize) {
        if self.vals.len() < n_slots {
            self.vals.resize(n_slots, [0.0, 0.0]);
            self.a0.resize(n_slots, 0.0);
            self.a1.resize(n_slots, 0.0);
        }
        if self.rhs.len() < n {
            self.rhs.resize(n, [0.0, 0.0]);
            self.piv_inv.resize(n, [0.0, 0.0]);
            self.rhs_const.resize(n, 0.0);
        }
        if self.x_perm.len() < n + 1 {
            // The extra padding row is the zero row used by single-ended /
            // ground derivative stamps.
            self.x_perm.resize(n + 1, [0.0, 0.0]);
            self.adj.resize(n + 1, [0.0, 0.0]);
        }
        if self.x.len() < n {
            self.x.resize(n, [0.0, 0.0]);
        }
        if self.z_buf.len() < n {
            self.z_buf.resize(n, [0.0, 0.0]);
            self.b_buf.resize(n, [0.0, 0.0]);
        }
    }

    /// Copy cached L/U factors into the kernel scratch.
    pub(crate) fn set_simd_factors(
        &mut self,
        vals_re: &[f64],
        vals_im: &[f64],
        inv_re: &[f64],
        inv_im: &[f64],
    ) {
        self.simd.set_factors(vals_re, vals_im, inv_re, inv_im);
    }

    /// Immutable L/U factor views, for caching a paired VJP.
    pub(crate) fn simd_factor_slices(&self) -> (&[f64], &[f64], &[f64], &[f64]) {
        self.simd.factor_slices()
    }
}

struct TileGuard {
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Drop for TileGuard {
    fn drop(&mut self) {
        let re = std::mem::take(&mut self.re);
        let im = std::mem::take(&mut self.im);
        RUN_TILE.with(|cell| {
            let mut bufs = cell.borrow_mut();
            bufs.0 = re;
            bufs.1 = im;
        });
    }
}

thread_local! {
    /// Reusable tile buffers for the SIMD sensitivity sweep (zero allocation
    /// after the first warm-up call).
    static RUN_TILE: RefCell<(Vec<f64>, Vec<f64>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
    /// Frequency-local scratch for the coupled DC→AC adjoint (zero allocation
    /// after the first warm-up call).
    static COUPLED_AC_SCRATCH: RefCell<AcScratch> = RefCell::new(AcScratch::default());
    static COUPLED_SEL: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn csub(a: Complex64, b: Complex64) -> Complex64 {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn cmul(a: Complex64, b: Complex64) -> Complex64 {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// Principal complex square root (diagnostic complex-value solver only).
#[inline]
fn csqrt(z: Complex64) -> Complex64 {
    let r = (z[0] * z[0] + z[1] * z[1]).sqrt();
    if r == 0.0 {
        return [0.0, 0.0];
    }
    let re = ((r + z[0]) * 0.5).sqrt();
    let im = ((r - z[0]) * 0.5).sqrt();
    [re, if z[1] < 0.0 { -im } else { im }]
}

/// Visits every structural / numeric AC stamp.
///
/// `unit` mode ignores element values and uses `1.0` for every scalar, which
/// produces the topology pattern. Otherwise the scalar is the element value
/// (with the excitation normalized to `1.0` and every other independent source
/// zeroed when `excitation` is set).
fn visit_stamps(
    netlist: &Netlist,
    values: Option<&[f64]>,
    excitation: Option<usize>,
    unit: bool,
    add: &mut impl FnMut(usize, usize, f64, f64),
    add_rhs: &mut impl FnMut(usize, f64),
) -> Result<(), CircuitError> {
    fn node(id: NodeId) -> Option<usize> {
        if id == GND {
            None
        } else {
            Some(id.0 as usize - 1)
        }
    }
    fn pair(add: &mut impl FnMut(usize, usize, f64, f64), p: NodeId, q: NodeId, a0: f64, a1: f64) {
        if let Some(i) = node(p) {
            add(i, i, a0, a1);
        }
        if let Some(i) = node(q) {
            add(i, i, a0, a1);
        }
        if let (Some(i), Some(j)) = (node(p), node(q)) {
            add(i, j, -a0, -a1);
            add(j, i, -a0, -a1);
        }
    }
    for (index, element) in netlist.elements().iter().enumerate() {
        let mut scalar = if unit {
            1.0
        } else if let Some(vals) = values {
            vals.get(index)
                .copied()
                .ok_or_else(|| CircuitError::Shape("corner value vector is too short".into()))?
        } else {
            element
                .value()
                .to_f64()
                .ok_or(CircuitError::SymbolicValue)?
        };
        if !unit {
            if !scalar.is_finite() {
                return Err(CircuitError::NonRationalValue);
            }
            if let Some(ex) = excitation {
                if element.is_excitation() {
                    scalar = if index == ex { 1.0 } else { 0.0 };
                }
            }
        }
        match element {
            Element::Resistor { p, n: q, .. } => {
                if scalar == 0.0 {
                    return Err(CircuitError::NonRationalValue);
                }
                pair(add, *p, *q, 1.0 / scalar, 0.0);
            }
            Element::Conductance { p, n: q, .. } => pair(add, *p, *q, scalar, 0.0),
            Element::Capacitor { p, n: q, .. } => pair(add, *p, *q, 0.0, scalar),
            Element::Inductor {
                p, n: q, branch, ..
            } => {
                let b = netlist.branch_unknown(*branch);
                if let Some(i) = node(*p) {
                    add(b, i, 1.0, 0.0);
                    add(i, b, 1.0, 0.0);
                }
                if let Some(i) = node(*q) {
                    add(b, i, -1.0, 0.0);
                    add(i, b, -1.0, 0.0);
                }
                add(b, b, 0.0, -scalar);
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                ..
            } => {
                let (op, on, cp, cn) = (node(*out_p), node(*out_n), node(*ctrl_p), node(*ctrl_n));
                if let (Some(r), Some(c)) = (op, cp) {
                    add(r, c, scalar, 0.0);
                }
                if let (Some(r), Some(c)) = (op, cn) {
                    add(r, c, -scalar, 0.0);
                }
                if let (Some(r), Some(c)) = (on, cp) {
                    add(r, c, -scalar, 0.0);
                }
                if let (Some(r), Some(c)) = (on, cn) {
                    add(r, c, scalar, 0.0);
                }
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                branch,
                ..
            } => {
                let b = netlist.branch_unknown(*branch);
                if let Some(i) = node(*out_p) {
                    add(b, i, 1.0, 0.0);
                    add(i, b, 1.0, 0.0);
                }
                if let Some(i) = node(*out_n) {
                    add(b, i, -1.0, 0.0);
                    add(i, b, -1.0, 0.0);
                }
                if let Some(i) = node(*ctrl_p) {
                    add(b, i, -scalar, 0.0);
                }
                if let Some(i) = node(*ctrl_n) {
                    add(b, i, scalar, 0.0);
                }
            }
            Element::Cccs {
                out_p,
                out_n,
                sense,
                ..
            } => {
                let col = netlist.branch_unknown(*sense);
                if let Some(i) = node(*out_p) {
                    add(i, col, scalar, 0.0);
                }
                if let Some(i) = node(*out_n) {
                    add(i, col, -scalar, 0.0);
                }
            }
            Element::Ccvs {
                out_p,
                out_n,
                sense,
                branch,
                ..
            } => {
                let b = netlist.branch_unknown(*branch);
                let col = netlist.branch_unknown(*sense);
                if let Some(i) = node(*out_p) {
                    add(b, i, 1.0, 0.0);
                    add(i, b, 1.0, 0.0);
                }
                if let Some(i) = node(*out_n) {
                    add(b, i, -1.0, 0.0);
                    add(i, b, -1.0, 0.0);
                }
                add(b, col, -scalar, 0.0);
            }
            Element::IdealOpAmp {
                in_p,
                in_n,
                out,
                branch,
            } => {
                let b = netlist.branch_unknown(*branch);
                if let Some(i) = node(*in_p) {
                    add(b, i, 1.0, 0.0);
                }
                if let Some(i) = node(*in_n) {
                    add(b, i, -1.0, 0.0);
                }
                if let Some(i) = node(*out) {
                    add(i, b, 1.0, 0.0);
                }
            }
            Element::Vsrc {
                p, n: q, branch, ..
            } => {
                let b = netlist.branch_unknown(*branch);
                if let Some(i) = node(*p) {
                    add(b, i, 1.0, 0.0);
                    add(i, b, 1.0, 0.0);
                }
                if let Some(i) = node(*q) {
                    add(b, i, -1.0, 0.0);
                    add(i, b, -1.0, 0.0);
                }
                add_rhs(b, scalar);
            }
            Element::Isrc { p, n: q, .. } => {
                // SPICE drives positive current from N+ to N- *inside* the
                // source, so the injected node current is -I at N+ and +I at
                // N- (the opposite of a naive RHS stamp).
                if let Some(i) = node(*p) {
                    add_rhs(i, -scalar);
                }
                if let Some(i) = node(*q) {
                    add_rhs(i, scalar);
                }
            }
        }
    }
    // Mutual inductances: `-j*omega*M` at both off-diagonal branch entries,
    // exactly mirroring the self `-j*omega*L` diagonal.
    let n_elements = netlist.elements().len();
    for (m, record) in netlist.mutual_inductances().iter().enumerate() {
        let value_at = |index: usize| -> Result<f64, CircuitError> {
            if let Some(vals) = values {
                vals.get(index)
                    .copied()
                    .ok_or_else(|| CircuitError::Shape("corner value vector is too short".into()))
            } else {
                netlist.elements()[index]
                    .value()
                    .to_f64()
                    .ok_or(CircuitError::SymbolicValue)
            }
        };
        let (la, lb) = if unit {
            (1.0, 1.0)
        } else {
            (value_at(record.ind_a)?, value_at(record.ind_b)?)
        };
        let k = if unit {
            1.0
        } else if let Some(vals) = values {
            vals.get(n_elements + m)
                .copied()
                .unwrap_or_else(|| record.coupling.to_f64().unwrap_or(f64::NAN))
        } else {
            record
                .coupling
                .to_f64()
                .ok_or(CircuitError::SymbolicValue)?
        };
        if !(la.is_finite() && lb.is_finite() && k.is_finite()) {
            return Err(CircuitError::NonRationalValue);
        }
        let m_value = k * (la * lb).sqrt();
        let branch_a = netlist.inductor_branch(record.ind_a).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let branch_b = netlist.inductor_branch(record.ind_b).ok_or_else(|| {
            CircuitError::Shape("mutual inductance references a non-inductor".into())
        })?;
        let ba = netlist.branch_unknown(branch_a);
        let bb = netlist.branch_unknown(branch_b);
        add(ba, bb, 0.0, -m_value);
        add(bb, ba, 0.0, -m_value);
    }
    Ok(())
}

/// Precompiles the exact `dY/dp` / `dJ/dp` stamp of every element in the
/// factorisation's permuted coordinate system.
///
/// Independent sources use their raw right-hand-side stamp (`+1` on the source
/// branch/node), which differentiates the physical MNA system with respect to
/// the source amplitude at the analysed operating point.
fn compile_derivs(
    netlist: &Netlist,
    inv_row: &[usize],
    inv_col: &[usize],
    n: usize,
) -> (Vec<ElemDerivStamp>, Vec<MutualDerivStamp>, Option<usize>) {
    let pad = n as u32;
    let nrow = |id: NodeId| -> u32 {
        netlist
            .node_unknown(id)
            .map(|i| inv_row[i] as u32)
            .unwrap_or(pad)
    };
    let ncol = |id: NodeId| -> u32 {
        netlist
            .node_unknown(id)
            .map(|i| inv_col[i] as u32)
            .unwrap_or(pad)
    };
    let brow = |b| -> u32 { inv_row[netlist.branch_unknown(b)] as u32 };
    let bcol = |b| -> u32 { inv_col[netlist.branch_unknown(b)] as u32 };
    let n_elements = netlist.elements().len();
    let mut out = Vec::with_capacity(n_elements + netlist.mutual_inductances().len());
    let mut mutual_derivs = Vec::new();
    let mut missing = None;
    for (index, element) in netlist.elements().iter().enumerate() {
        let mut d = ElemDerivStamp {
            row_a: pad,
            row_b: pad,
            col_a: pad,
            col_b: pad,
            a0: 0.0,
            a1: 0.0,
            rhs_a: pad,
            rhs_b: pad,
            rhs: 0.0,
        };
        match element {
            Element::Resistor { p, n: q, val } => {
                match val.to_f64() {
                    Some(r) if r != 0.0 => d.a0 = -1.0 / (r * r),
                    _ => {
                        missing.get_or_insert(index);
                    }
                }
                d.row_a = nrow(*p);
                d.row_b = nrow(*q);
                d.col_a = ncol(*p);
                d.col_b = ncol(*q);
            }
            Element::Conductance { p, n: q, .. } => {
                d.a0 = 1.0;
                d.row_a = nrow(*p);
                d.row_b = nrow(*q);
                d.col_a = ncol(*p);
                d.col_b = ncol(*q);
            }
            Element::Capacitor { p, n: q, .. } => {
                d.a1 = 1.0;
                d.row_a = nrow(*p);
                d.row_b = nrow(*q);
                d.col_a = ncol(*p);
                d.col_b = ncol(*q);
            }
            Element::Inductor { branch, .. } => {
                d.a1 = -1.0;
                d.row_a = brow(*branch);
                d.col_a = bcol(*branch);
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                ..
            } => {
                d.a0 = 1.0;
                d.row_a = nrow(*out_p);
                d.row_b = nrow(*out_n);
                d.col_a = ncol(*ctrl_p);
                d.col_b = ncol(*ctrl_n);
            }
            Element::Vcvs {
                ctrl_p,
                ctrl_n,
                branch,
                ..
            } => {
                d.a0 = 1.0;
                d.row_a = brow(*branch);
                d.col_a = ncol(*ctrl_n);
                d.col_b = ncol(*ctrl_p);
            }
            Element::Cccs {
                out_p,
                out_n,
                sense,
                ..
            } => {
                d.a0 = 1.0;
                d.row_a = nrow(*out_p);
                d.row_b = nrow(*out_n);
                d.col_a = bcol(*sense);
            }
            Element::Ccvs { sense, branch, .. } => {
                d.a0 = -1.0;
                d.row_a = brow(*branch);
                d.col_a = bcol(*sense);
            }
            Element::IdealOpAmp { .. } => {}
            Element::Vsrc { branch, .. } => {
                d.rhs = 1.0;
                d.rhs_a = brow(*branch);
            }
            Element::Isrc { p, n: q, .. } => {
                d.rhs = -1.0;
                d.rhs_a = nrow(*p);
                d.rhs_b = nrow(*q);
            }
        }
        out.push(d);
    }
    for (m, record) in netlist.mutual_inductances().iter().enumerate() {
        // Inactive primary stamp: the mutual record's own sensitivity output is
        // built entirely from the extra entries below.
        out.push(ElemDerivStamp {
            row_a: pad,
            row_b: pad,
            col_a: pad,
            col_b: pad,
            a0: 0.0,
            a1: 0.0,
            rhs_a: pad,
            rhs_b: pad,
            rhs: 0.0,
        });
        let la = netlist.elements()[record.ind_a].value().to_f64();
        let lb = netlist.elements()[record.ind_b].value().to_f64();
        let k = record.coupling.to_f64();
        let (Some(la), Some(lb), Some(k)) = (la, lb, k) else {
            missing.get_or_insert(n_elements + m);
            continue;
        };
        if !(la.is_finite() && lb.is_finite() && k.is_finite()) || la <= 0.0 || lb <= 0.0 {
            missing.get_or_insert(n_elements + m);
            continue;
        }
        let branch_a = netlist.inductor_branch(record.ind_a);
        let branch_b = netlist.inductor_branch(record.ind_b);
        let (Some(branch_a), Some(branch_b)) = (branch_a, branch_b) else {
            missing.get_or_insert(n_elements + m);
            continue;
        };
        let (ba_row, ba_col) = (brow(branch_a), bcol(branch_a));
        let (bb_row, bb_col) = (brow(branch_b), bcol(branch_b));
        let mut extra = |target: usize, a1: f64| {
            if a1 != 0.0 {
                mutual_derivs.push(MutualDerivStamp {
                    target: target as u32,
                    row: ba_row,
                    col: bb_col,
                    a1,
                });
                mutual_derivs.push(MutualDerivStamp {
                    target: target as u32,
                    row: bb_row,
                    col: ba_col,
                    a1,
                });
            }
        };
        // dM/dk = sqrt(La*Lb)
        extra(n_elements + m, -(la * lb).sqrt());
        // dM/dLa = k*sqrt(Lb/La)/2, dM/dLb = k*sqrt(La/Lb)/2.
        extra(record.ind_a, -0.5 * k * (lb / la).sqrt());
        extra(record.ind_b, -0.5 * k * (la / lb).sqrt());
    }
    (out, mutual_derivs, missing)
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct TileBufs {
    sens_re: Vec<f64>,
    sens_im: Vec<f64>,
}

#[cfg(not(target_arch = "wasm32"))]
impl TileBufs {
    fn ensure(&mut self, len: usize) {
        if self.sens_re.len() < len {
            self.sens_re.resize(len, 0.0);
            self.sens_im.resize(len, 0.0);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
thread_local! {
    static TILE_BUFS: RefCell<TileBufs> = RefCell::new(TileBufs::default());
}

/// One off-diagonal branch-entry derivative of a mutual inductance.
///
/// The chain rule for `M = k*sqrt(L_a*L_b)` is exact:
/// `dM/dk = sqrt(L_a L_b)`, `dM/dL_a = M/(2 L_a)` and `dM/dL_b = M/(2 L_b)`.
/// Each record stamps `a1[row][col] += a1` at one branch-matrix position.
#[derive(Clone, Copy, Debug)]
struct MutualDerivStamp {
    target: u32,
    row: u32,
    col: u32,
    a1: f64,
}

/// One out-of-netlist reactive stamp (nonlinear charge linearization).
/// `a1[row][col] += value[index]` with the value supplied per corner after the
/// element values, so a symbolic `dQ/dv_j` at the converged operating point
/// lands in the imaginary (`j omega C`) part of the AC matrix.
#[derive(Clone, Copy, Debug)]
struct ExtraReact {
    row: usize,
    col: usize,
    index: usize,
}

/// A compiled sparse complex AC plan.
#[derive(Clone, Debug)]
pub struct SparseAcPlan {
    n: usize,
    n_slots: usize,
    plan: SparseLuPlan,
    slot_of: HashMap<(usize, usize), usize>,
    diag_slots: Vec<usize>,
    netlist: Netlist,
    out_p: Option<usize>,
    out_n: Option<usize>,
    excitation: Option<usize>,
    gmin: f64,
    fill: usize,
    /// `Q^T c` for the output functional.
    adj_rhs: Vec<f64>,
    out_p_perm: Option<usize>,
    out_n_perm: Option<usize>,
    /// CSR view of `U` for the primal back-substitution and `U^T` forward solve.
    u_off: Vec<u32>,
    u_col: Vec<u32>,
    u_slot: Vec<u32>,
    /// CSR view of elimination ops grouped by destination row (L^T solve).
    l_off: Vec<u32>,
    l_op: Vec<u32>,
    l_piv: Vec<u32>,
    /// Compiled per-element derivative stamps (indexed by element).
    derivs: Vec<ElemDerivStamp>,
    /// Extra off-diagonal branch-entry derivatives for mutual inductances.
    /// `target` selects the sensitivity output: an inductor element index for
    /// `dM/dL_i`, or `n_elements + m` for `dM/dk_m`.
    mutual_derivs: Vec<MutualDerivStamp>,
    /// First element with a non-numeric value that a derivative needs.
    deriv_missing: Option<usize>,
    /// Reactive stamps contributed by nonlinear charge linearization.
    extra_react: Vec<ExtraReact>,
    /// Default values for the extra stamps (baked-numeric path).
    extra_values: Vec<f64>,
}

impl SparseAcPlan {
    /// Compiles the topology plan (ordering + static slot schedule).
    pub fn compile(netlist: &Netlist, options: AcPlanConfig) -> Result<Self, CircuitError> {
        Self::compile_with_extra(netlist, options, &[], &[])
    }

    /// Compiles the topology plan plus `extra` out-of-netlist reactive entries.
    ///
    /// Each entry is a `(row, col)` position that receives
    /// `a1[row][col] += values[element_count + k]` (the imaginary `j omega C`
    /// part). `extra_values` supplies the baked-numeric defaults used when a
    /// caller solves without an explicit value vector. The pattern (and
    /// therefore the ordering and factorisation schedule) still compiles once.
    pub(crate) fn compile_with_extra(
        netlist: &Netlist,
        options: AcPlanConfig,
        extra: &[(usize, usize)],
        extra_values: &[f64],
    ) -> Result<Self, CircuitError> {
        let n = netlist.unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        visit_stamps(
            netlist,
            None,
            None,
            true,
            &mut |r, c, a0, a1| {
                if r < n && c < n && (a0 != 0.0 || a1 != 0.0) {
                    pattern[r].insert(c);
                }
            },
            &mut |_, _| {},
        )?;
        for &(r, c) in extra {
            if r < n && c < n {
                pattern[r].insert(c);
            }
        }
        if pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = markowitz_order(&pattern, n);
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let plan = compile_with_ordering(&pattern, &ordering).ok_or(CircuitError::Singular)?;
        let slot_of: HashMap<(usize, usize), usize> = plan
            .input_map
            .iter()
            .map(|&(r, c, slot)| ((r, c), slot))
            .collect();
        let diag_slots: Vec<usize> = (0..n)
            .filter_map(|i| slot_of.get(&(i, i)).copied())
            .collect();
        let excitation = options
            .excitation
            .or_else(|| netlist.elements().iter().position(Element::is_excitation));
        let out_p = netlist.node_unknown(options.out_p);
        let out_n = netlist.node_unknown(options.out_n);
        let mut inv_row = vec![0usize; n];
        for (k, &r) in plan.row_perm.iter().enumerate() {
            inv_row[r] = k;
        }
        let mut inv_col = vec![0usize; n];
        for (k, &c) in plan.col_perm.iter().enumerate() {
            inv_col[c] = k;
        }
        // `w1 = Q^T c`: the output control vector in permuted coordinates.
        let mut adj_rhs = vec![0.0; n];
        for (k, &c) in plan.col_perm.iter().enumerate() {
            if Some(c) == out_p {
                adj_rhs[k] += 1.0;
            }
            if Some(c) == out_n {
                adj_rhs[k] -= 1.0;
            }
        }
        let out_p_perm = out_p.map(|i| inv_col[i]);
        let out_n_perm = out_n.map(|i| inv_col[i]);
        let mut u_off = Vec::with_capacity(n + 1);
        let mut u_col = Vec::new();
        let mut u_slot = Vec::new();
        for row in &plan.u_rows {
            u_off.push(u_col.len() as u32);
            for &(c, slot) in row {
                u_col.push(c as u32);
                u_slot.push(slot as u32);
            }
        }
        u_off.push(u_col.len() as u32);
        let mut l_off = Vec::with_capacity(n + 1);
        let mut l_op = Vec::with_capacity(plan.ops.len());
        let l_piv: Vec<u32> = plan.ops.iter().map(|op| op.pivot_row as u32).collect();
        let mut by_dst: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (index, op) in plan.ops.iter().enumerate() {
            by_dst[op.dst_row].push(index as u32);
        }
        for row in &by_dst {
            l_off.push(l_op.len() as u32);
            l_op.extend_from_slice(row);
        }
        l_off.push(l_op.len() as u32);
        let (derivs, mutual_derivs, deriv_missing) = compile_derivs(netlist, &inv_row, &inv_col, n);
        Ok(Self {
            n,
            n_slots: plan.n_slots,
            fill: ordering.fill,
            plan,
            slot_of,
            diag_slots,
            netlist: netlist.clone(),
            out_p,
            out_n,
            excitation,
            gmin: options.gmin,
            adj_rhs,
            out_p_perm,
            out_n_perm,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
            l_piv,
            derivs,
            mutual_derivs,
            deriv_missing,
            extra_react: extra
                .iter()
                .enumerate()
                .map(|(index, &(row, col))| ExtraReact { row, col, index })
                .collect(),
            extra_values: extra_values.to_vec(),
        })
    }

    /// Number of MNA unknowns.
    pub fn unknowns(&self) -> usize {
        self.n
    }

    /// Static elimination slots (plan size).
    pub fn slots(&self) -> usize {
        self.n_slots
    }

    /// Fill-in count of the compiled ordering.
    pub fn fill(&self) -> usize {
        self.fill
    }

    /// Number of element values expected per corner.
    pub fn value_count(&self) -> usize {
        self.netlist.elements().len()
            + self.netlist.mutual_inductances().len()
            + self.extra_react.len()
    }

    /// Number of mutual-inductance coupling values appended after the element
    /// values (and before the extra reactive stamps).
    pub fn mutual_count(&self) -> usize {
        self.netlist.mutual_inductances().len()
    }

    /// Number of nonlinear-charge reactive stamps appended after the element
    /// values.
    pub fn extra_reactive_count(&self) -> usize {
        self.extra_react.len()
    }

    /// The compiled static plan (diagnostics / reuse proof).
    pub fn sparse_plan(&self) -> &SparseLuPlan {
        &self.plan
    }

    pub(crate) fn stamp_into(
        &self,
        values: Option<&[f64]>,
        excitation: Option<usize>,
        scratch: &mut AcScratch,
    ) -> Result<(), CircuitError> {
        scratch.ensure(self.n_slots, self.n);
        for slot in 0..self.n_slots {
            scratch.a0[slot] = 0.0;
            scratch.a1[slot] = 0.0;
        }
        for v in scratch.rhs_const.iter_mut() {
            *v = 0.0;
        }
        let slot_of = &self.slot_of;
        let mut failure = None;
        visit_stamps(
            &self.netlist,
            values,
            excitation.or(self.excitation),
            false,
            &mut |r, c, a0, a1| {
                let Some(&slot) = slot_of.get(&(r, c)) else {
                    failure = Some(CircuitError::Shape(format!(
                        "AC stamp ({r}, {c}) is outside the compiled pattern"
                    )));
                    return;
                };
                scratch.a0[slot] += a0;
                scratch.a1[slot] += a1;
            },
            &mut |i, v| {
                scratch.rhs_const[i] += v;
            },
        )?;
        if let Some(e) = failure {
            return Err(e);
        }
        if !self.extra_react.is_empty() {
            let n_elements =
                self.netlist.elements().len() + self.netlist.mutual_inductances().len();
            for entry in &self.extra_react {
                let Some(&slot) = slot_of.get(&(entry.row, entry.col)) else {
                    return Err(CircuitError::Shape(format!(
                        "AC charge stamp ({}, {}) is outside the compiled pattern",
                        entry.row, entry.col
                    )));
                };
                let value = match values {
                    Some(vals) if vals.len() > n_elements + entry.index => {
                        vals[n_elements + entry.index]
                    }
                    _ => self.extra_values.get(entry.index).copied().unwrap_or(0.0),
                };
                scratch.a1[slot] += value;
            }
        }
        Ok(())
    }

    fn solve_stamped(
        &self,
        s: Complex64,
        scratch: &mut AcScratch,
        freq_index: usize,
    ) -> Result<Complex64, AcSweepError> {
        self.solve_stamped_impl(s, scratch, freq_index, &[], false, &mut [], &mut [], 0)
    }

    /// Runtime part of a scalar solve: `vals` and the permuted `rhs` must
    /// already be filled.
    fn solve_pre_stamped(
        &self,
        scratch: &mut AcScratch,
        freq_index: usize,
    ) -> Result<Complex64, AcSweepError> {
        self.factor_pre_stamped(scratch, freq_index)?;
        Ok(self.forward_pre_factored(scratch))
    }

    /// Fills `a0 + a1*s` at `s` for an already-stamped matrix, then factors.
    pub(crate) fn factor_pre_stamped_at(
        &self,
        s: Complex64,
        scratch: &mut AcScratch,
        freq_index: usize,
    ) -> Result<(), AcSweepError> {
        let vals = &mut scratch.vals;
        for slot in 0..self.n_slots {
            let a1 = scratch.a1[slot];
            vals[slot] = [scratch.a0[slot] + a1 * s[0], a1 * s[1]];
        }
        if self.gmin != 0.0 {
            for &slot in &self.diag_slots {
                vals[slot][0] += self.gmin;
            }
        }
        self.factor_pre_stamped(scratch, freq_index)
    }

    /// LU-eliminates the already-stamped matrix, storing the pivot
    /// reciprocals and L factors in `scratch.vals`. The factorization is
    /// reusable for any number of forward/transpose solves at the same `s`.
    fn factor_pre_stamped(
        &self,
        scratch: &mut AcScratch,
        freq_index: usize,
    ) -> Result<(), AcSweepError> {
        let plan = &self.plan;
        let vals = &mut scratch.vals;
        for (group_index, group) in plan.pivot_ops.iter().enumerate() {
            let pivot = vals[plan.pivot_slots[group_index]];
            let (inv_re, inv_im) = complex_inv_host(pivot[0], pivot[1])
                .ok_or(AcSweepError::SingularAtFreq(freq_index))?;
            scratch.piv_inv[group_index] = [inv_re, inv_im];
            // One reciprocal per pivot row, reused by every elimination op.
            for op in &plan.ops[group.clone()] {
                let f = vals[op.factor_slot];
                let factor = cmul(f, [inv_re, inv_im]);
                vals[op.factor_slot] = factor;
                for (src, dst) in op.src_row_slots.clone().zip(op.dst_row_slots.clone()) {
                    let value = cmul(factor, vals[plan.src_slots[src]]);
                    vals[plan.dst_slots[dst]] = csub(vals[plan.dst_slots[dst]], value);
                }
            }
        }
        Ok(())
    }

    /// Forward solve using the factors from [`Self::factor_pre_stamped`].
    /// `scratch.rhs` must hold the RHS in permuted row order.
    fn forward_pre_factored(&self, scratch: &mut AcScratch) -> Complex64 {
        let plan = &self.plan;
        {
            let vals = &scratch.vals;
            let rhs = &mut scratch.rhs;
            for group in plan.pivot_ops.iter() {
                for op in &plan.ops[group.clone()] {
                    let factor = vals[op.factor_slot];
                    let value = cmul(factor, rhs[op.pivot_row]);
                    rhs[op.dst_row] = csub(rhs[op.dst_row], value);
                }
            }
        }
        {
            let x_perm = &mut scratch.x_perm;
            for i in (0..self.n).rev() {
                let mut acc = scratch.rhs[i];
                let lo = self.u_off[i] as usize;
                let hi = self.u_off[i + 1] as usize;
                for idx in lo..hi {
                    let c = self.u_col[idx] as usize;
                    let slot = self.u_slot[idx] as usize;
                    acc = csub(acc, cmul(scratch.vals[slot], x_perm[c]));
                }
                x_perm[i] = cmul(acc, scratch.piv_inv[i]);
            }
        }
        let x = &mut scratch.x;
        for (k, &c) in plan.col_perm.iter().enumerate() {
            x[c] = scratch.x_perm[k];
        }
        let out_p = self.out_p.map(|i| x[i]).unwrap_or([0.0, 0.0]);
        let out_n = self.out_n.map(|i| x[i]).unwrap_or([0.0, 0.0]);
        csub(out_p, out_n)
    }

    /// Unconjugated transpose solve `A^T z = c` with the existing factors.
    ///
    /// `scratch.adj[..n]` must hold `c` in permuted **column** coordinates on
    /// entry (see [`Self::adjoint_rhs_perm`]); `out` receives `z` in original
    /// MNA order. The solve is in place: each forward/back substitution step
    /// only reads indices it has not overwritten yet.
    fn transpose_pre_factored(&self, scratch: &mut AcScratch, out: &mut [Complex64]) {
        let plan = &self.plan;
        let n = self.n;
        for k in 0..n {
            let w = cmul(scratch.adj[k], scratch.piv_inv[k]);
            scratch.adj[k] = w;
            let lo = self.u_off[k] as usize;
            let hi = self.u_off[k + 1] as usize;
            for idx in lo..hi {
                let c = self.u_col[idx] as usize;
                let slot = self.u_slot[idx] as usize;
                scratch.adj[c] = csub(scratch.adj[c], cmul(scratch.vals[slot], w));
            }
        }
        for i in (0..n).rev() {
            let v = scratch.adj[i];
            let lo = self.l_off[i] as usize;
            let hi = self.l_off[i + 1] as usize;
            for idx in lo..hi {
                let op = &plan.ops[self.l_op[idx] as usize];
                scratch.adj[op.pivot_row] = csub(
                    scratch.adj[op.pivot_row],
                    cmul(scratch.vals[op.factor_slot], v),
                );
            }
        }
        for (k, &r) in plan.row_perm.iter().enumerate() {
            out[r] = scratch.adj[k];
        }
    }

    /// Number of static complex matrix slots in the compiled factorization.
    pub(crate) fn slot_count(&self) -> usize {
        self.n_slots
    }

    /// Row permutation of the factorization's coordinate system.
    pub(crate) fn row_perm(&self) -> &[usize] {
        &self.plan.row_perm
    }

    /// Column permutation of the factorization's coordinate system.
    pub(crate) fn col_perm(&self) -> &[usize] {
        &self.plan.col_perm
    }

    /// Permutes an original-order vector into the factorization's row order.
    pub(crate) fn permute_rows_into(&self, src: &[Complex64], dst: &mut [Complex64]) {
        for (k, &r) in self.plan.row_perm.iter().enumerate() {
            dst[k] = src[r];
        }
    }

    /// Permutes an original-order vector into the factorization's column order.
    pub(crate) fn permute_cols_into(&self, src: &[Complex64], dst: &mut [Complex64]) {
        for (k, &c) in self.plan.col_perm.iter().enumerate() {
            dst[k] = src[c];
        }
    }

    /// Stamps `values`, evaluates `a0 + a1*s`, applies `gmin` and factors the
    /// resulting matrix. The factorization is reusable for forward and
    /// transpose solves at this frequency.
    pub(crate) fn factor_values_at(
        &self,
        values: Option<&[f64]>,
        s: Complex64,
        scratch: &mut AcScratch,
        freq_index: usize,
    ) -> Result<(), AcSweepError> {
        self.stamp_into(values, None, scratch)?;
        let vals = &mut scratch.vals;
        for slot in 0..self.n_slots {
            let a1 = scratch.a1[slot];
            vals[slot] = [scratch.a0[slot] + a1 * s[0], a1 * s[1]];
        }
        if self.gmin != 0.0 {
            for &slot in &self.diag_slots {
                vals[slot][0] += self.gmin;
            }
        }
        self.factor_pre_stamped(scratch, freq_index)
    }

    /// Solves `A x = b` and returns the full solution in original MNA order.
    pub(crate) fn solve_rhs_full_at(
        &self,
        scratch: &mut AcScratch,
        rhs_original: &[Complex64],
        out: &mut [Complex64],
    ) {
        let plan = &self.plan;
        for i in 0..self.n {
            scratch.rhs[i] = rhs_original[plan.row_perm[i]];
        }
        self.forward_pre_factored(scratch);
        out[..self.n].copy_from_slice(&scratch.x[..self.n]);
    }

    /// Solves `A^T z = c_out` for the compiled output probe.
    pub(crate) fn transpose_output_at(&self, scratch: &mut AcScratch, out: &mut [Complex64]) {
        for k in 0..self.n {
            scratch.adj[k] = [self.adj_rhs[k], 0.0];
        }
        self.transpose_pre_factored(scratch, out);
    }

    /// Diagnostic exact solver with complex element values.
    ///
    /// Used by the complex-step verification of the adjoint sensitivities: it
    /// stamps `Y(s)`, `J` directly from `values` (no excitation normalisation)
    /// and replays the same compiled [`SparseLuPlan`].
    #[doc(hidden)]
    pub fn solve_values_at(
        &self,
        values: &[Complex64],
        s: Complex64,
    ) -> Result<Complex64, AcSweepError> {
        let n_values = self.value_count();
        if values.len() < n_values {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "need {n_values} values, got {}",
                values.len()
            ))));
        }
        let mut scratch = AcScratch::default();
        scratch.ensure(self.n_slots, self.n);
        for v in scratch.vals.iter_mut() {
            *v = [0.0, 0.0];
        }
        let mut rhs = vec![[0.0, 0.0]; self.n];
        let net = &self.netlist;
        let slot_of = &self.slot_of;
        let mut failure = None;
        let mut vals = std::mem::take(&mut scratch.vals);
        {
            let pad = |id: NodeId| net.node_unknown(id);
            let mut add = |r: usize, c: usize, value: Complex64| match slot_of.get(&(r, c)) {
                Some(&slot) => {
                    vals[slot][0] += value[0];
                    vals[slot][1] += value[1];
                }
                None => {
                    failure = Some(CircuitError::Shape(format!(
                        "AC stamp ({r}, {c}) is outside the compiled pattern"
                    )));
                }
            };
            macro_rules! pair {
                ($p:expr, $q:expr, $value:expr) => {{
                    let value: Complex64 = $value;
                    if let Some(i) = pad($p) {
                        add(i, i, value);
                    }
                    if let Some(i) = pad($q) {
                        add(i, i, value);
                    }
                    if let (Some(i), Some(j)) = (pad($p), pad($q)) {
                        let neg = [-value[0], -value[1]];
                        add(i, j, neg);
                        add(j, i, neg);
                    }
                }};
            }
            for (index, element) in net.elements().iter().enumerate() {
                let v = values[index];
                match element {
                    Element::Resistor { p, n: q, .. } => {
                        let Some((re, im)) = complex_inv_host(v[0], v[1]) else {
                            return Err(AcSweepError::Circuit(CircuitError::NonRationalValue));
                        };
                        pair!(*p, *q, [re, im]);
                    }
                    Element::Conductance { p, n: q, .. } => pair!(*p, *q, v),
                    Element::Capacitor { p, n: q, .. } => pair!(*p, *q, cmul(v, s)),
                    Element::Inductor {
                        p, n: q, branch, ..
                    } => {
                        let b = net.branch_unknown(*branch);
                        let one = if let Some(i) = pad(*p) {
                            add(b, i, [1.0, 0.0]);
                            add(i, b, [1.0, 0.0]);
                            true
                        } else {
                            false
                        };
                        if let Some(i) = pad(*q) {
                            add(b, i, [-1.0, 0.0]);
                            add(i, b, [-1.0, 0.0]);
                        }
                        let _ = one;
                        let sl = cmul(v, s);
                        add(b, b, [-sl[0], -sl[1]]);
                    }
                    Element::Vccs {
                        out_p,
                        out_n,
                        ctrl_p,
                        ctrl_n,
                        ..
                    } => {
                        let (op, on, cp, cn) =
                            (pad(*out_p), pad(*out_n), pad(*ctrl_p), pad(*ctrl_n));
                        if let (Some(r), Some(c)) = (op, cp) {
                            add(r, c, v);
                        }
                        if let (Some(r), Some(c)) = (op, cn) {
                            add(r, c, [-v[0], -v[1]]);
                        }
                        if let (Some(r), Some(c)) = (on, cp) {
                            add(r, c, [-v[0], -v[1]]);
                        }
                        if let (Some(r), Some(c)) = (on, cn) {
                            add(r, c, v);
                        }
                    }
                    Element::Vcvs {
                        out_p,
                        out_n,
                        ctrl_p,
                        ctrl_n,
                        branch,
                        ..
                    } => {
                        let b = net.branch_unknown(*branch);
                        if let Some(i) = pad(*out_p) {
                            add(b, i, [1.0, 0.0]);
                            add(i, b, [1.0, 0.0]);
                        }
                        if let Some(i) = pad(*out_n) {
                            add(b, i, [-1.0, 0.0]);
                            add(i, b, [-1.0, 0.0]);
                        }
                        if let Some(i) = pad(*ctrl_p) {
                            add(b, i, [-v[0], -v[1]]);
                        }
                        if let Some(i) = pad(*ctrl_n) {
                            add(b, i, v);
                        }
                    }
                    Element::Cccs {
                        out_p,
                        out_n,
                        sense,
                        ..
                    } => {
                        let col = net.branch_unknown(*sense);
                        if let Some(i) = pad(*out_p) {
                            add(i, col, v);
                        }
                        if let Some(i) = pad(*out_n) {
                            add(i, col, [-v[0], -v[1]]);
                        }
                    }
                    Element::Ccvs {
                        out_p,
                        out_n,
                        sense,
                        branch,
                        ..
                    } => {
                        let b = net.branch_unknown(*branch);
                        let col = net.branch_unknown(*sense);
                        if let Some(i) = pad(*out_p) {
                            add(b, i, [1.0, 0.0]);
                            add(i, b, [1.0, 0.0]);
                        }
                        if let Some(i) = pad(*out_n) {
                            add(b, i, [-1.0, 0.0]);
                            add(i, b, [-1.0, 0.0]);
                        }
                        add(b, col, [-v[0], -v[1]]);
                    }
                    Element::IdealOpAmp {
                        in_p,
                        in_n,
                        out,
                        branch,
                    } => {
                        let b = net.branch_unknown(*branch);
                        if let Some(i) = pad(*in_p) {
                            add(b, i, [1.0, 0.0]);
                        }
                        if let Some(i) = pad(*in_n) {
                            add(b, i, [-1.0, 0.0]);
                        }
                        if let Some(i) = pad(*out) {
                            add(i, b, [1.0, 0.0]);
                        }
                    }
                    Element::Vsrc {
                        p, n: q, branch, ..
                    } => {
                        let b = net.branch_unknown(*branch);
                        if let Some(i) = pad(*p) {
                            add(b, i, [1.0, 0.0]);
                            add(i, b, [1.0, 0.0]);
                        }
                        if let Some(i) = pad(*q) {
                            add(b, i, [-1.0, 0.0]);
                            add(i, b, [-1.0, 0.0]);
                        }
                        rhs[b][0] += v[0];
                        rhs[b][1] += v[1];
                    }
                    Element::Isrc { p, n: q, .. } => {
                        if let Some(i) = pad(*p) {
                            rhs[i][0] -= v[0];
                            rhs[i][1] -= v[1];
                        }
                        if let Some(i) = pad(*q) {
                            rhs[i][0] += v[0];
                            rhs[i][1] += v[1];
                        }
                    }
                }
            }
            // Mutual inductances: `-s*M` at both off-diagonal branch entries.
            let n_elements = net.elements().len();
            for (m, record) in net.mutual_inductances().iter().enumerate() {
                let la = values[record.ind_a];
                let lb = values[record.ind_b];
                let k = values[n_elements + m];
                let m_value = cmul(k, csqrt(cmul(la, lb)));
                let branch_a = net.inductor_branch(record.ind_a).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let branch_b = net.inductor_branch(record.ind_b).ok_or_else(|| {
                    CircuitError::Shape("mutual inductance references a non-inductor".into())
                })?;
                let ba = net.branch_unknown(branch_a);
                let bb = net.branch_unknown(branch_b);
                let sm = cmul(m_value, s);
                add(ba, bb, [-sm[0], -sm[1]]);
                add(bb, ba, [-sm[0], -sm[1]]);
            }
        }
        if let Some(e) = failure {
            return Err(AcSweepError::Circuit(e));
        }
        if self.gmin != 0.0 {
            for &slot in &self.diag_slots {
                vals[slot][0] += self.gmin;
            }
        }
        for i in 0..self.n {
            scratch.rhs[i] = rhs[self.plan.row_perm[i]];
        }
        scratch.vals = vals;
        self.solve_pre_stamped(&mut scratch, 0)
    }

    /// Solves one general complex frequency `s`.
    pub fn solve_at(&self, s: Complex64) -> Result<Complex64, AcSweepError> {
        let mut scratch = AcScratch::default();
        self.stamp_into(None, None, &mut scratch)?;
        self.solve_stamped(s, &mut scratch, 0)
    }

    /// Solves one real angular frequency `s = j*omega`.
    pub fn solve_omega(&self, omega: f64) -> Result<Complex64, AcSweepError> {
        self.solve_at([0.0, omega])
    }

    /// Scalar solve with optional fused transpose-adjoint replay.
    #[allow(clippy::too_many_arguments)]
    fn solve_stamped_impl(
        &self,
        s: Complex64,
        scratch: &mut AcScratch,
        freq_index: usize,
        sel: &[u32],
        write_sens: bool,
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        stride: usize,
    ) -> Result<Complex64, AcSweepError> {
        self.solve_stamped_impl_with(
            s,
            scratch,
            freq_index,
            sel,
            write_sens,
            sens_re,
            sens_im,
            stride,
            &self.derivs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_stamped_impl_with(
        &self,
        s: Complex64,
        scratch: &mut AcScratch,
        freq_index: usize,
        sel: &[u32],
        write_sens: bool,
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        stride: usize,
        derivs: &[ElemDerivStamp],
    ) -> Result<Complex64, AcSweepError> {
        {
            let vals = &mut scratch.vals;
            for slot in 0..self.n_slots {
                let a1 = scratch.a1[slot];
                vals[slot] = [scratch.a0[slot] + a1 * s[0], a1 * s[1]];
            }
            if self.gmin != 0.0 {
                for &slot in &self.diag_slots {
                    vals[slot][0] += self.gmin;
                }
            }
            let plan = &self.plan;
            let rhs = &mut scratch.rhs;
            // The elimination schedule works in permuted row order.
            for i in 0..self.n {
                rhs[i] = [scratch.rhs_const[plan.row_perm[i]], 0.0];
            }
        }
        let output = self.solve_pre_stamped(scratch, freq_index)?;

        if write_sens {
            let plan = &self.plan;
            let vals = &scratch.vals;
            // The padding row is the zero row for ground/single-ended stamps.
            scratch.x_perm[self.n] = [0.0, 0.0];
            scratch.adj[self.n] = [0.0, 0.0];
            // Unconjugated transpose adjoint: `Y^T lambda = c`, reusing the
            // already-computed L/U factors.
            let adj = &mut scratch.adj;
            for k in 0..self.n {
                adj[k] = [self.adj_rhs[k], 0.0];
            }
            for k in 0..self.n {
                let w = cmul(adj[k], scratch.piv_inv[k]);
                adj[k] = w;
                let lo = self.u_off[k] as usize;
                let hi = self.u_off[k + 1] as usize;
                for idx in lo..hi {
                    let c = self.u_col[idx] as usize;
                    let slot = self.u_slot[idx] as usize;
                    adj[c] = csub(adj[c], cmul(vals[slot], w));
                }
            }
            for i in (0..self.n).rev() {
                let v = adj[i];
                let lo = self.l_off[i] as usize;
                let hi = self.l_off[i + 1] as usize;
                for idx in lo..hi {
                    let op = &plan.ops[self.l_op[idx] as usize];
                    adj[op.pivot_row] = csub(adj[op.pivot_row], cmul(vals[op.factor_slot], v));
                }
            }
            let x_perm = &scratch.x_perm;
            for (k, &elem) in sel.iter().enumerate() {
                let d = &derivs[elem as usize];
                let mut acc = [0.0, 0.0];
                if d.a0 != 0.0 || d.a1 != 0.0 {
                    let dv = [d.a0 + d.a1 * s[0], d.a1 * s[1]];
                    let lr = csub(adj[d.row_a as usize], adj[d.row_b as usize]);
                    let xr = csub(x_perm[d.col_a as usize], x_perm[d.col_b as usize]);
                    let term = cmul(dv, cmul(lr, xr));
                    acc = [-term[0], -term[1]];
                }
                if d.rhs != 0.0 {
                    let lr = csub(adj[d.rhs_a as usize], adj[d.rhs_b as usize]);
                    acc[0] += d.rhs * lr[0];
                    acc[1] += d.rhs * lr[1];
                }
                // Mutual-inductance chain-rule entries (`dM/dk`, `dM/dL_i`)
                // contribute to the same selected element/record output.
                for md in &self.mutual_derivs {
                    if md.target == elem {
                        let dv = [md.a1 * s[0], md.a1 * s[1]];
                        let term = cmul(dv, cmul(adj[md.row as usize], x_perm[md.col as usize]));
                        acc[0] -= term[0];
                        acc[1] -= term[1];
                    }
                }
                sens_re[k * stride + freq_index] = acc[0];
                sens_im[k * stride + freq_index] = acc[1];
            }
        }

        Ok(output)
    }

    fn schedule(&self) -> ComplexSched<'_> {
        self.schedule_with(&self.derivs)
    }

    fn schedule_with<'a>(&'a self, derivs: &'a [ElemDerivStamp]) -> ComplexSched<'a> {
        ComplexSched {
            n: self.n,
            n_slots: self.n_slots,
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
            l_piv: &self.l_piv,
            row_perm: &self.plan.row_perm,
            diag_slots: &self.diag_slots,
            gmin: self.gmin,
            adj_rhs: &self.adj_rhs,
            out_p_perm: self.out_p_perm,
            out_n_perm: self.out_n_perm,
            derivs,
        }
    }

    /// Runs the selected backend over `n_freq` points. Full SIMD blocks use the
    /// W-wide kernel; the tail falls back to the scalar solve.
    #[allow(clippy::too_many_arguments)]
    fn run_points<F>(
        &self,
        kernel: Kernel,
        n_freq: usize,
        get: &F,
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut AcScratch,
        sel: &[u32],
        write_sens: bool,
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        sens_stride: usize,
        derivs: &[ElemDerivStamp],
    ) -> Result<(), AcSweepError>
    where
        F: Fn(usize) -> (f64, f64) + Sync,
    {
        let w = kernel.width();
        if kernel == Kernel::Scalar || n_freq < w {
            for i in 0..n_freq {
                let (sr, si) = get(i);
                let value = self.solve_stamped_impl_with(
                    [sr, si],
                    scratch,
                    i,
                    sel,
                    write_sens,
                    sens_re,
                    sens_im,
                    sens_stride,
                    derivs,
                )?;
                out_re[i] = value[0];
                out_im[i] = value[1];
            }
            return Ok(());
        }
        let sched = self.schedule_with(derivs);
        let n_sel = sel.len();
        // Sensitivity output is element-major, so writing one 64-byte SIMD
        // row per element per block touches n_sel distant pages. Accumulate
        // eight blocks in a compact tile (64 frequencies) and copy each row
        // out as one contiguous run instead.
        const TILE_BLOCKS: usize = 16;
        let tile_freq = TILE_BLOCKS * w;
        let mut guard = RUN_TILE.with(|cell| {
            let mut bufs = cell.borrow_mut();
            TileGuard {
                re: std::mem::take(&mut bufs.0),
                im: std::mem::take(&mut bufs.1),
            }
        });
        if write_sens && guard.re.len() < n_sel * tile_freq {
            guard.re.resize(n_sel * tile_freq, 0.0);
            guard.im.resize(n_sel * tile_freq, 0.0);
        }
        let TileGuard {
            re: tile_re,
            im: tile_im,
        } = &mut guard;
        let mut tile_start = 0usize;
        let mut block = 0usize;
        while block + w <= n_freq {
            let mut s_re = [0.0f64; 8];
            let mut s_im = [0.0f64; 8];
            for lane in 0..w {
                let (sr, si) = get(block + lane);
                s_re[lane] = sr;
                s_im[lane] = si;
            }
            let mut outr = [0.0f64; 8];
            let mut outi = [0.0f64; 8];
            let local = (block / w - tile_start) * w;
            let (sre, sim) = if write_sens {
                (&mut tile_re[local..], &mut tile_im[local..])
            } else {
                (&mut [][..], &mut [][..])
            };
            let result = solve_block(
                kernel,
                &sched,
                &s_re[..w],
                &s_im[..w],
                &scratch.a0,
                &scratch.a1,
                &scratch.rhs_const,
                &mut scratch.simd,
                &mut outr[..w],
                &mut outi[..w],
            );
            if let Err(lane) = result {
                return Err(AcSweepError::SingularAtFreq(block + lane));
            }
            if write_sens {
                solve_block_adjoint(
                    kernel,
                    &sched,
                    &s_re[..w],
                    &s_im[..w],
                    &mut scratch.simd,
                    sel,
                    tile_freq,
                    sre,
                    sim,
                );
            }
            for lane in 0..w {
                out_re[block + lane] = outr[lane];
                out_im[block + lane] = outi[lane];
            }
            block += w;
            if write_sens && (block / w - tile_start == TILE_BLOCKS || block + w > n_freq) {
                let cols = (block / w - tile_start) * w;
                let freq_start = tile_start * w;
                for k in 0..n_sel {
                    let src = k * tile_freq;
                    let dst = k * sens_stride + freq_start;
                    sens_re[dst..dst + cols].copy_from_slice(&tile_re[src..src + cols]);
                    sens_im[dst..dst + cols].copy_from_slice(&tile_im[src..src + cols]);
                }
                tile_start = block / w;
            }
        }
        for i in block..n_freq {
            let (sr, si) = get(i);
            let value = self.solve_stamped_impl_with(
                [sr, si],
                scratch,
                i,
                sel,
                write_sens,
                sens_re,
                sens_im,
                sens_stride,
                derivs,
            )?;
            out_re[i] = value[0];
            out_im[i] = value[1];
        }
        Ok(())
    }

    /// Serial frequency sweep for an already-stamped plan.
    #[allow(clippy::too_many_arguments)]
    fn sweep_points_serial<F>(
        &self,
        kernel: Kernel,
        n_freq: usize,
        get: &F,
        out_re: &mut [f64],
        out_im: &mut [f64],
        scratch: &mut AcScratch,
        sel: &[u32],
        write_sens: bool,
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        sens_stride: usize,
    ) -> Result<(), AcSweepError>
    where
        F: Fn(usize) -> (f64, f64) + Sync,
    {
        self.stamp_into(None, None, scratch)?;
        self.run_points(
            kernel,
            n_freq,
            get,
            out_re,
            out_im,
            scratch,
            sel,
            write_sens,
            sens_re,
            sens_im,
            sens_stride,
            &self.derivs,
        )
    }

    /// Parallel frequency sweep over contiguous SIMD blocks.
    #[cfg(not(target_arch = "wasm32"))]
    fn sweep_points_parallel<F>(
        &self,
        kernel: Kernel,
        n_freq: usize,
        get: &F,
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), AcSweepError>
    where
        F: Fn(usize) -> (f64, f64) + Sync,
    {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let w = kernel.width();
            let blocks = n_freq / w;
            let workers = worker_count(blocks);
            if workers <= 1 {
                let mut scratch = AcScratch::default();
                return self.sweep_points_serial(
                    kernel,
                    n_freq,
                    get,
                    out_re,
                    out_im,
                    &mut scratch,
                    &[],
                    false,
                    &mut [],
                    &mut [],
                    n_freq,
                );
            }
            let per = blocks.div_ceil(workers) * w;
            let this = &self;
            std::thread::scope(|scope| -> Result<(), AcSweepError> {
                let mut handles = Vec::new();
                for (chunk_index, (re_chunk, im_chunk)) in out_re
                    .chunks_mut(per)
                    .zip(out_im.chunks_mut(per))
                    .enumerate()
                {
                    let first = chunk_index * per;
                    let count = re_chunk.len();
                    let get = get;
                    handles.push(scope.spawn(move || -> Result<(), AcSweepError> {
                        let mut scratch = AcScratch::default();
                        this.stamp_into(None, None, &mut scratch)?;
                        this.run_points(
                            kernel,
                            count,
                            &|i| get(first + i),
                            re_chunk,
                            im_chunk,
                            &mut scratch,
                            &[],
                            false,
                            &mut [],
                            &mut [],
                            n_freq,
                            &self.derivs,
                        )
                    }));
                }
                for handle in handles {
                    handle.join().map_err(|_| {
                        AcSweepError::Circuit(CircuitError::Shape("AC worker panicked".into()))
                    })??;
                }
                Ok(())
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut scratch = AcScratch::default();
            self.sweep_points_serial(
                kernel,
                n_freq,
                get,
                out_re,
                out_im,
                &mut scratch,
                &[],
                false,
                &mut [],
                &mut [],
                n_freq,
            )
        }
    }

    /// Sweeps `H(j*omega_i)` for every frequency.
    pub fn sweep(&self, omegas: &[f64]) -> Result<Vec<Complex64>, AcSweepError> {
        let n_freq = omegas.len();
        let mut re = vec![0.0; n_freq];
        let mut im = vec![0.0; n_freq];
        self.sweep_into(omegas, &mut re, &mut im)?;
        Ok((0..n_freq).map(|i| [re[i], im[i]]).collect())
    }

    /// Sweeps general complex `s` values into a caller buffer.
    pub fn sweep_complex_into(
        &self,
        points: &[Complex64],
        out: &mut [Complex64],
    ) -> Result<(), AcSweepError> {
        if out.len() < points.len() {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "output buffer is shorter than the frequency list".into(),
            )));
        }
        let n_freq = points.len();
        let mut re = vec![0.0; n_freq];
        let mut im = vec![0.0; n_freq];
        self.sweep_complex_soa_into(points, &mut re, &mut im, ac_simd_env())?;
        for (i, value) in out.iter_mut().enumerate().take(n_freq) {
            *value = [re[i], im[i]];
        }
        Ok(())
    }

    fn sweep_complex_soa_into(
        &self,
        points: &[Complex64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let n_freq = points.len();
        if out_re.len() < n_freq || out_im.len() < n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "output buffers are shorter than the frequency list".into(),
            )));
        }
        if n_freq == 0 {
            return Ok(());
        }
        let kernel = resolve_mode(mode);
        let get = |i: usize| (points[i][0], points[i][1]);
        #[cfg(not(target_arch = "wasm32"))]
        if kernel != Kernel::Scalar && n_freq >= 64 {
            return self.sweep_points_parallel(kernel, n_freq, &get, out_re, out_im);
        }
        let mut scratch = AcScratch::default();
        self.sweep_points_serial(
            kernel,
            n_freq,
            &get,
            out_re,
            out_im,
            &mut scratch,
            &[],
            false,
            &mut [],
            &mut [],
            n_freq,
        )
    }

    /// Sweeps `H(j*omega)` into SoA `re`/`im` buffers.
    pub fn sweep_into(
        &self,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), AcSweepError> {
        self.sweep_into_with_mode(omegas, out_re, out_im, ac_simd_env())
    }

    /// Sweeps with an explicit diagnostic backend (used by A/B tests).
    pub fn sweep_into_with_mode(
        &self,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let n_freq = omegas.len();
        if out_re.len() < n_freq || out_im.len() < n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "output buffers are shorter than the frequency list".into(),
            )));
        }
        if n_freq == 0 {
            return Ok(());
        }
        let kernel = resolve_mode(mode);
        let get = |i: usize| (0.0, omegas[i]);
        #[cfg(not(target_arch = "wasm32"))]
        if kernel != Kernel::Scalar && n_freq >= 64 {
            return self.sweep_points_parallel(kernel, n_freq, &get, out_re, out_im);
        }
        let mut scratch = AcScratch::default();
        self.sweep_points_serial(
            kernel,
            n_freq,
            &get,
            out_re,
            out_im,
            &mut scratch,
            &[],
            false,
            &mut [],
            &mut [],
            n_freq,
        )
    }

    /// Corner sweep: `corners` is `n_corners * value_count()` row-major
    /// component values. Returns corner-major `n_corners * n_freq` results.
    pub fn sweep_corners(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
    ) -> Result<Vec<Complex64>, AcSweepError> {
        let n_freq = omegas.len();
        let mut out = vec![[0.0, 0.0]; n_corners * n_freq];
        let mut re = vec![0.0; n_corners * n_freq];
        let mut im = vec![0.0; n_corners * n_freq];
        self.sweep_corners_into(corners, n_corners, omegas, &mut re, &mut im)?;
        for (i, value) in out.iter_mut().enumerate() {
            *value = [re[i], im[i]];
        }
        Ok(out)
    }

    /// Corner sweep with general complex `s` points into a corner-major buffer.
    pub fn sweep_complex_corners_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        points: &[Complex64],
        out: &mut [Complex64],
    ) -> Result<(), AcSweepError> {
        let n_freq = points.len();
        if out.len() < n_corners * n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "corner output buffer is too short".into(),
            )));
        }
        let mut re = vec![0.0; n_corners * n_freq];
        let mut im = vec![0.0; n_corners * n_freq];
        self.sweep_corners_points_into(
            corners,
            n_corners,
            points,
            &mut re,
            &mut im,
            ac_simd_env(),
        )?;
        for (i, value) in out.iter_mut().enumerate().take(n_corners * n_freq) {
            *value = [re[i], im[i]];
        }
        Ok(())
    }

    fn sweep_corners_points_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        points: &[Complex64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let n_values = self.value_count();
        if corners.len() != n_corners * n_values {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "corners need {} values, got {}",
                n_corners * n_values,
                corners.len()
            ))));
        }
        let n_freq = points.len();
        if n_freq == 0 || n_corners == 0 {
            return Ok(());
        }
        if out_re.len() < n_corners * n_freq || out_im.len() < n_corners * n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "corner output buffer is too short".into(),
            )));
        }
        let kernel = resolve_mode(mode);
        let get = |i: usize| (points[i][0], points[i][1]);
        let body = |first: usize, count: usize, re: &mut [f64], im: &mut [f64]| {
            let mut scratch = AcScratch::default();
            for local in 0..count {
                let corner = first + local;
                let values = &corners[corner * n_values..(corner + 1) * n_values];
                scratch.ensure(self.n_slots, self.n);
                self.stamp_into(Some(values), None, &mut scratch)?;
                self.run_points(
                    kernel,
                    n_freq,
                    &get,
                    &mut re[local * n_freq..],
                    &mut im[local * n_freq..],
                    &mut scratch,
                    &[],
                    false,
                    &mut [],
                    &mut [],
                    n_freq,
                    &self.derivs,
                )?;
            }
            Ok(())
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = corner_worker_count(self.n, n_corners, n_freq);
            if workers <= 1 {
                return body(0, n_corners, out_re, out_im);
            }
            let per = n_corners.div_ceil(workers);
            std::thread::scope(|scope| -> Result<(), AcSweepError> {
                let mut handles = Vec::new();
                for (chunk_index, (re_chunk, im_chunk)) in out_re
                    .chunks_mut(per * n_freq)
                    .zip(out_im.chunks_mut(per * n_freq))
                    .enumerate()
                {
                    let first = chunk_index * per;
                    let count = re_chunk.len() / n_freq;
                    let this = &self;
                    handles.push(scope.spawn(move || -> Result<(), AcSweepError> {
                        let mut scratch = AcScratch::default();
                        for local in 0..count {
                            let corner = first + local;
                            let values = &corners[corner * n_values..(corner + 1) * n_values];
                            this.stamp_into(Some(values), None, &mut scratch)?;
                            this.run_points(
                                kernel,
                                n_freq,
                                &get,
                                &mut re_chunk[local * n_freq..],
                                &mut im_chunk[local * n_freq..],
                                &mut scratch,
                                &[],
                                false,
                                &mut [],
                                &mut [],
                                n_freq,
                                &self.derivs,
                            )?;
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle.join().map_err(|_| {
                        AcSweepError::Circuit(CircuitError::Shape("AC worker panicked".into()))
                    })??;
                }
                Ok(())
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            body(0, n_corners, out_re, out_im)
        }
    }

    /// Corner sweep writing SoA `re`/`im` buffers (corner-major).
    pub fn sweep_corners_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
    ) -> Result<(), AcSweepError> {
        self.sweep_corners_omega_into(corners, n_corners, omegas, out_re, out_im, ac_simd_env())
    }

    /// Corner sweep with an explicit diagnostic backend.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_corners_into_with_mode(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.sweep_corners_omega_into(corners, n_corners, omegas, out_re, out_im, mode)
    }

    fn sweep_corners_omega_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let n_values = self.value_count();
        if corners.len() != n_corners * n_values {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "corners need {} values, got {}",
                n_corners * n_values,
                corners.len()
            ))));
        }
        let n_freq = omegas.len();
        if n_freq == 0 || n_corners == 0 {
            return Ok(());
        }
        if out_re.len() < n_corners * n_freq || out_im.len() < n_corners * n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "corner output buffer is too short".into(),
            )));
        }
        let kernel = resolve_mode(mode);
        let get = |i: usize| (0.0, omegas[i]);
        let body = |first: usize, count: usize, re: &mut [f64], im: &mut [f64]| {
            let mut scratch = AcScratch::default();
            for local in 0..count {
                let corner = first + local;
                let values = &corners[corner * n_values..(corner + 1) * n_values];
                self.stamp_into(Some(values), None, &mut scratch)?;
                self.run_points(
                    kernel,
                    n_freq,
                    &get,
                    &mut re[local * n_freq..],
                    &mut im[local * n_freq..],
                    &mut scratch,
                    &[],
                    false,
                    &mut [],
                    &mut [],
                    n_freq,
                    &self.derivs,
                )?;
            }
            Ok(())
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let workers = corner_worker_count(self.n, n_corners, n_freq);
            if workers <= 1 {
                return body(0, n_corners, out_re, out_im);
            }
            let per = n_corners.div_ceil(workers);
            std::thread::scope(|scope| -> Result<(), AcSweepError> {
                let mut handles = Vec::new();
                for (chunk_index, (re_chunk, im_chunk)) in out_re
                    .chunks_mut(per * n_freq)
                    .zip(out_im.chunks_mut(per * n_freq))
                    .enumerate()
                {
                    let first = chunk_index * per;
                    let count = re_chunk.len() / n_freq;
                    let this = &self;
                    handles.push(scope.spawn(move || -> Result<(), AcSweepError> {
                        let mut scratch = AcScratch::default();
                        for local in 0..count {
                            let corner = first + local;
                            let values = &corners[corner * n_values..(corner + 1) * n_values];
                            this.stamp_into(Some(values), None, &mut scratch)?;
                            this.run_points(
                                kernel,
                                n_freq,
                                &get,
                                &mut re_chunk[local * n_freq..],
                                &mut im_chunk[local * n_freq..],
                                &mut scratch,
                                &[],
                                false,
                                &mut [],
                                &mut [],
                                n_freq,
                                &self.derivs,
                            )?;
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle.join().map_err(|_| {
                        AcSweepError::Circuit(CircuitError::Shape("AC worker panicked".into()))
                    })??;
                }
                Ok(())
            })
        }
        #[cfg(target_arch = "wasm32")]
        {
            body(0, n_corners, out_re, out_im)
        }
    }

    /// Forward solve on the factors left by the immediately preceding noise
    /// tile call. `rhs_*` / `out_*` are planar (`[row * w + lane]`) and `out`
    /// is returned in original MNA order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn noise_forward_tile_from_factors(
        &self,
        rhs_re: &[f64],
        rhs_im: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        w: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) {
        let n = self.n;
        let kernel = resolve_mode(mode);
        if w <= 1 || kernel == Kernel::Scalar {
            for lane in 0..w {
                let mut b = vec![[0.0f64; 2]; n];
                for j in 0..n {
                    b[j] = [rhs_re[j * w + lane], rhs_im[j * w + lane]];
                }
                let mut x = vec![[0.0f64; 2]; n];
                self.solve_rhs_full_at(scratch, &b, &mut x);
                for j in 0..n {
                    out_re[j * w + lane] = x[j][0];
                    out_im[j * w + lane] = x[j][1];
                }
            }
            return;
        }
        let sched = self.schedule();
        crate::ac_simd::solve_forward_block(
            kernel,
            &sched,
            &mut scratch.simd,
            &rhs_re[..n * w],
            &rhs_im[..n * w],
            out_re,
            out_im,
            &self.plan.col_perm,
        );
    }

    /// `W`-wide complex frequency tile used by [`crate::noise::NoisePlan`].
    ///
    /// Fills the transpose solution `z` (`A^T z = c_out`) for every frequency,
    /// in original MNA order, with `out[lane * stride + row]`. Full tiles use
    /// the `W`-wide complex LU; the `< W` tail uses the scalar path.
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn noise_tile_into(
        &self,
        values: &[f64],
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        stride: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.noise_tile_impl(
            values, omegas, None, out_re, out_im, None, None, stride, scratch, mode, true, true,
        )
    }

    /// [`Self::noise_tile_into`] for a matrix already stamped by
    /// `SparseAcPlan::stamp_into` at this corner's values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn noise_tile_from_stamps(
        &self,
        omegas: &[f64],
        out_re: &mut [f64],
        out_im: &mut [f64],
        stride: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.noise_tile_impl(
            &[],
            omegas,
            None,
            out_re,
            out_im,
            None,
            None,
            stride,
            scratch,
            mode,
            false,
            true,
        )
    }

    /// [`Self::noise_tile_into`] plus the optional forward solve
    /// `A_k w_k = rhs_k` on the same factors (`rhs`/`out_w` are
    /// `[lane * stride + row]`).
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    #[allow(dead_code)] // tile-form VJP entry point kept next to `noise_tile_into`
    pub(crate) fn noise_vjp_tile_into(
        &self,
        values: &[f64],
        omegas: &[f64],
        rhs: Option<(&[f64], &[f64])>,
        out_z_re: &mut [f64],
        out_z_im: &mut [f64],
        out_w_re: Option<&mut [f64]>,
        out_w_im: Option<&mut [f64]>,
        stride: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.noise_tile_impl(
            values, omegas, rhs, out_z_re, out_z_im, out_w_re, out_w_im, stride, scratch, mode,
            true, true,
        )
    }

    /// [`Self::noise_vjp_tile_into`] for a matrix already stamped at this
    /// corner's values.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn noise_vjp_tile_from_stamps(
        &self,
        omegas: &[f64],
        rhs: Option<(&[f64], &[f64])>,
        out_z_re: &mut [f64],
        out_z_im: &mut [f64],
        out_w_re: Option<&mut [f64]>,
        out_w_im: Option<&mut [f64]>,
        stride: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.noise_tile_impl(
            &[],
            omegas,
            rhs,
            out_z_re,
            out_z_im,
            out_w_re,
            out_w_im,
            stride,
            scratch,
            mode,
            false,
            true,
        )
    }

    /// Factors one tile without solving the transpose probe.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn noise_factor_tile_from_stamps(
        &self,
        omegas: &[f64],
        scratch: &mut AcScratch,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.noise_tile_impl(
            &[],
            omegas,
            None,
            &mut [],
            &mut [],
            None,
            None,
            self.n,
            scratch,
            mode,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn noise_tile_impl(
        &self,
        values: &[f64],
        omegas: &[f64],
        rhs: Option<(&[f64], &[f64])>,
        out_z_re: &mut [f64],
        out_z_im: &mut [f64],
        mut out_w_re: Option<&mut [f64]>,
        mut out_w_im: Option<&mut [f64]>,
        stride: usize,
        scratch: &mut AcScratch,
        mode: SimdMode,
        stamp: bool,
        transpose: bool,
    ) -> Result<(), AcSweepError> {
        let n_freq = omegas.len();
        if n_freq == 0 {
            return Ok(());
        }
        let n = self.n;
        if stride < n {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "noise tile stride is shorter than the unknown count".into(),
            )));
        }
        if stamp {
            self.stamp_into(Some(values), None, scratch)?;
        }
        let kernel = resolve_mode(mode);
        let w = kernel.width();
        let trace = crate::noise::trace::enabled();
        if n_freq < w || kernel == Kernel::Scalar {
            for (i, &omega) in omegas.iter().enumerate() {
                let t = crate::noise::trace::start(trace);
                if stamp {
                    self.factor_values_at(Some(values), [0.0, omega], scratch, i)?;
                } else {
                    self.factor_pre_stamped_at([0.0, omega], scratch, i)?;
                }
                crate::noise::trace::add(&crate::noise::trace::FACTOR, t);
                if !transpose {
                    continue;
                }
                let mut z = std::mem::take(&mut scratch.z_buf);
                let mut b = std::mem::take(&mut scratch.b_buf);
                if z.len() < n {
                    z.resize(n, [0.0f64, 0.0]);
                    b.resize(n, [0.0f64, 0.0]);
                }
                let t = crate::noise::trace::start(trace);
                self.transpose_output_at(scratch, &mut z[..n]);
                crate::noise::trace::add(&crate::noise::trace::TRANSPOSE, t);
                for j in 0..n {
                    out_z_re[i * stride + j] = z[j][0];
                    out_z_im[i * stride + j] = z[j][1];
                }
                if let (Some((rr, ri)), Some(wr), Some(wi)) =
                    (rhs, out_w_re.as_deref_mut(), out_w_im.as_deref_mut())
                {
                    for j in 0..n {
                        b[j] = [rr[i * stride + j], ri[i * stride + j]];
                    }
                    let t = crate::noise::trace::start(trace);
                    self.solve_rhs_full_at(scratch, &b[..n], &mut z[..n]);
                    crate::noise::trace::add(&crate::noise::trace::FORWARD, t);
                    for j in 0..n {
                        wr[i * stride + j] = z[j][0];
                        wi[i * stride + j] = z[j][1];
                    }
                }
                scratch.z_buf = z;
                scratch.b_buf = b;
            }
            return Ok(());
        }
        let sched = self.schedule();
        let mut block = 0usize;
        while block + w <= n_freq {
            let mut s_re = [0.0f64; 8];
            let mut s_im = [0.0f64; 8];
            for lane in 0..w {
                s_re[lane] = 0.0;
                s_im[lane] = omegas[block + lane];
            }
            let mut outr = [0.0f64; 8];
            let mut outi = [0.0f64; 8];
            let t = crate::noise::trace::start(trace);
            let solved = solve_block(
                kernel,
                &sched,
                &s_re[..w],
                &s_im[..w],
                &scratch.a0,
                &scratch.a1,
                &scratch.rhs_const,
                &mut scratch.simd,
                &mut outr[..w],
                &mut outi[..w],
            );
            crate::noise::trace::add(&crate::noise::trace::FACTOR, t);
            if let Err(lane) = solved {
                return Err(AcSweepError::SingularAtFreq(block + lane));
            }
            if transpose {
                let t = crate::noise::trace::start(trace);
                solve_block_adjoint(
                    kernel,
                    &sched,
                    &s_re[..w],
                    &s_im[..w],
                    &mut scratch.simd,
                    &[],
                    1,
                    &mut [],
                    &mut [],
                );
                crate::noise::trace::add(&crate::noise::trace::TRANSPOSE, t);
                let (adj_re, adj_im) = scratch.simd.adj_slices();
                for lane in 0..w {
                    for k in 0..n {
                        let row = self.plan.row_perm[k];
                        out_z_re[(block + lane) * stride + row] = adj_re[k * w + lane];
                        out_z_im[(block + lane) * stride + row] = adj_im[k * w + lane];
                    }
                }
            }
            if let (Some((rr, ri)), Some(wr), Some(wi)) =
                (rhs, out_w_re.as_deref_mut(), out_w_im.as_deref_mut())
            {
                let t = crate::noise::trace::start(trace);
                let (vals_re, vals_im) = scratch.simd.vals_slices();
                let (inv_re, inv_im) = scratch.simd.inv_slices();
                for lane in 0..w {
                    for i in 0..n {
                        scratch.rhs[i] = [
                            rr[(block + lane) * stride + self.plan.row_perm[i]],
                            ri[(block + lane) * stride + self.plan.row_perm[i]],
                        ];
                    }
                    for (group_index, group) in self.plan.pivot_ops.iter().enumerate() {
                        let _ = group_index;
                        for op in &self.plan.ops[group.clone()] {
                            let factor = [
                                vals_re[op.factor_slot * w + lane],
                                vals_im[op.factor_slot * w + lane],
                            ];
                            let value = cmul(factor, scratch.rhs[op.pivot_row]);
                            scratch.rhs[op.dst_row] = csub(scratch.rhs[op.dst_row], value);
                        }
                    }
                    for i in (0..n).rev() {
                        let mut acc = scratch.rhs[i];
                        let lo = self.u_off[i] as usize;
                        let hi = self.u_off[i + 1] as usize;
                        for idx in lo..hi {
                            let c = self.u_col[idx] as usize;
                            let slot = self.u_slot[idx] as usize;
                            let v = [vals_re[slot * w + lane], vals_im[slot * w + lane]];
                            acc = csub(acc, cmul(v, scratch.x_perm[c]));
                        }
                        scratch.x_perm[i] = cmul(acc, [inv_re[i * w + lane], inv_im[i * w + lane]]);
                    }
                    for k in 0..n {
                        let col = self.plan.col_perm[k];
                        wr[(block + lane) * stride + col] = scratch.x_perm[k][0];
                        wi[(block + lane) * stride + col] = scratch.x_perm[k][1];
                    }
                }
                crate::noise::trace::add(&crate::noise::trace::FORWARD, t);
            }
            block += w;
        }
        for i in block..n_freq {
            let t = crate::noise::trace::start(trace);
            if stamp {
                self.factor_values_at(Some(values), [0.0, omegas[i]], scratch, i)?;
            } else {
                self.factor_pre_stamped_at([0.0, omegas[i]], scratch, i)?;
            }
            crate::noise::trace::add(&crate::noise::trace::FACTOR, t);
            if !transpose {
                continue;
            }
            let mut z = std::mem::take(&mut scratch.z_buf);
            let mut b = std::mem::take(&mut scratch.b_buf);
            if z.len() < n {
                z.resize(n, [0.0f64, 0.0]);
                b.resize(n, [0.0f64, 0.0]);
            }
            let t = crate::noise::trace::start(trace);
            self.transpose_output_at(scratch, &mut z[..n]);
            crate::noise::trace::add(&crate::noise::trace::TRANSPOSE, t);
            for j in 0..n {
                out_z_re[i * stride + j] = z[j][0];
                out_z_im[i * stride + j] = z[j][1];
            }
            if let (Some((rr, ri)), Some(wr), Some(wi)) =
                (rhs, out_w_re.as_deref_mut(), out_w_im.as_deref_mut())
            {
                for j in 0..n {
                    b[j] = [rr[i * stride + j], ri[i * stride + j]];
                }
                let t = crate::noise::trace::start(trace);
                self.solve_rhs_full_at(scratch, &b[..n], &mut z[..n]);
                crate::noise::trace::add(&crate::noise::trace::FORWARD, t);
                for j in 0..n {
                    wr[i * stride + j] = z[j][0];
                    wi[i * stride + j] = z[j][1];
                }
            }
            scratch.z_buf = z;
            scratch.b_buf = b;
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Exact adjoint sensitivities
    // ------------------------------------------------------------------

    /// Sweeps `H(j*omega)` and the exact complex sensitivity of every selected
    /// element with one factorization + one transpose back-substitution per
    /// frequency.
    ///
    /// An empty `elem_indices` selects every element. Sensitivities are
    /// `d V_out / d p_k` for the compiled MNA system, where independent sources
    /// contribute their raw RHS stamp.
    pub fn sweep_sensitivities(
        &self,
        omegas: &[f64],
        elem_indices: &[usize],
    ) -> Result<AcSensitivitySweep, AcSweepError> {
        let elements = self.resolve_elements(elem_indices)?;
        let n_freq = omegas.len();
        let mut values = vec![[0.0, 0.0]; n_freq];
        let mut sens = vec![[0.0, 0.0]; elements.len() * n_freq];
        let mut out_re = vec![0.0; n_freq];
        let mut out_im = vec![0.0; n_freq];
        let mut sens_re = vec![0.0; elements.len() * n_freq];
        let mut sens_im = vec![0.0; elements.len() * n_freq];
        self.sweep_sensitivities_into(
            omegas,
            elem_indices,
            &mut out_re,
            &mut out_im,
            &mut sens_re,
            &mut sens_im,
        )?;
        for i in 0..n_freq {
            values[i] = [out_re[i], out_im[i]];
        }
        for k in 0..elements.len() {
            let base = k * n_freq;
            for i in 0..n_freq {
                sens[base + i] = [sens_re[base + i], sens_im[base + i]];
            }
        }
        Ok(AcSensitivitySweep {
            values,
            elements,
            sens,
        })
    }

    /// Zero-allocation flat-SoA variant of
    /// [`SparseAcPlan::sweep_sensitivities`].
    ///
    /// `out_re`/`out_im` need `omegas.len()` entries; `sens_re`/`sens_im` need
    /// `n_elems * omegas.len()` entries in element-major order.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_sensitivities_into(
        &self,
        omegas: &[f64],
        elem_indices: &[usize],
        out_re: &mut [f64],
        out_im: &mut [f64],
        sens_re: &mut [f64],
        sens_im: &mut [f64],
    ) -> Result<(), AcSweepError> {
        self.sweep_sensitivities_into_with_mode(
            omegas,
            elem_indices,
            out_re,
            out_im,
            sens_re,
            sens_im,
            ac_simd_env(),
        )
    }

    /// Explicit-backend variant for A/B tests.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_sensitivities_into_with_mode(
        &self,
        omegas: &[f64],
        elem_indices: &[usize],
        out_re: &mut [f64],
        out_im: &mut [f64],
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let elements = self.resolve_elements(elem_indices)?;
        let n_freq = omegas.len();
        if out_re.len() < n_freq || out_im.len() < n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "output buffers are shorter than the frequency list".into(),
            )));
        }
        let n_sel = elements.len();
        if sens_re.len() < n_sel * n_freq || sens_im.len() < n_sel * n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "sensitivity buffers are too short".into(),
            )));
        }
        if let Some(elem) = self.deriv_missing {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "element {elem} has a symbolic value; sensitivities need numeric values"
            ))));
        }
        if n_freq == 0 {
            return Ok(());
        }
        let sel: Vec<u32> = elements.iter().map(|&e| e as u32).collect();
        let kernel = resolve_mode(mode);
        let get = |i: usize| (0.0, omegas[i]);
        #[cfg(not(target_arch = "wasm32"))]
        if kernel != Kernel::Scalar
            && n_freq >= 64
            && self.mutual_derivs.is_empty()
            && worker_count(n_freq / kernel.width()) > 1
        {
            return self.sweep_sensitivities_tiled_parallel(
                kernel, n_freq, omegas, &sel, out_re, out_im, sens_re, sens_im,
            );
        }
        let mut scratch = AcScratch::default();
        self.stamp_into(None, None, &mut scratch)?;
        self.run_points(
            kernel,
            n_freq,
            &get,
            out_re,
            out_im,
            &mut scratch,
            &sel,
            true,
            sens_re,
            sens_im,
            n_freq,
            &self.derivs,
        )
    }

    /// Clone of this plan with a different output node pair (the compiled
    /// topology, ordering and factorisation schedule are reused verbatim).
    pub(crate) fn with_output(&self, out_p: NodeId, out_n: NodeId) -> Self {
        let mut plan = self.clone();
        plan.out_p = plan.netlist.node_unknown(out_p);
        plan.out_n = plan.netlist.node_unknown(out_n);
        let mut adj_rhs = vec![0.0f64; plan.n];
        let mut inv_col = vec![0usize; plan.n];
        for (k, &c) in plan.plan.col_perm.iter().enumerate() {
            inv_col[c] = k;
        }
        for (k, &c) in plan.plan.col_perm.iter().enumerate() {
            if Some(c) == plan.out_p {
                adj_rhs[k] += 1.0;
            }
            if Some(c) == plan.out_n {
                adj_rhs[k] -= 1.0;
            }
        }
        plan.out_p_perm = plan.out_p.map(|i| inv_col[i]);
        plan.out_n_perm = plan.out_n.map(|i| inv_col[i]);
        plan.adj_rhs = adj_rhs;
        plan
    }

    /// One compiled element derivative stamp (already in permuted coordinates).
    pub(crate) fn element_stamp(&self, index: usize) -> ElemDerivStamp {
        self.derivs[index]
    }

    /// Maps an original `(row, col)` MNA position to a contraction stamp in the
    /// factorisation's permuted coordinates.
    pub(crate) fn map_stamp(&self, row: usize, col: usize, a0: f64, a1: f64) -> ElemDerivStamp {
        let pad = self.n as u32;
        let mut inv_row = vec![0usize; self.n];
        let mut inv_col = vec![0usize; self.n];
        for (k, &r) in self.plan.row_perm.iter().enumerate() {
            inv_row[r] = k;
        }
        for (k, &c) in self.plan.col_perm.iter().enumerate() {
            inv_col[c] = k;
        }
        ElemDerivStamp {
            row_a: if row < self.n {
                inv_row[row] as u32
            } else {
                pad
            },
            row_b: pad,
            col_a: if col < self.n {
                inv_col[col] as u32
            } else {
                pad
            },
            col_b: pad,
            a0,
            a1,
            rhs_a: pad,
            rhs_b: pad,
            rhs: 0.0,
        }
    }

    /// Builds a rank-one contraction stamp from original MNA coordinates.
    pub(crate) fn map_rank_one(
        &self,
        r0: usize,
        r1: Option<usize>,
        c0: usize,
        c1: Option<usize>,
        a0: f64,
        a1: f64,
    ) -> ElemDerivStamp {
        let pad = self.n as u32;
        let mut inv_row = vec![0usize; self.n];
        let mut inv_col = vec![0usize; self.n];
        for (k, &r) in self.plan.row_perm.iter().enumerate() {
            inv_row[r] = k;
        }
        for (k, &c) in self.plan.col_perm.iter().enumerate() {
            inv_col[c] = k;
        }
        ElemDerivStamp {
            row_a: if r0 < self.n { inv_row[r0] as u32 } else { pad },
            row_b: r1.map(|r| inv_row[r] as u32).unwrap_or(pad),
            col_a: if c0 < self.n { inv_col[c0] as u32 } else { pad },
            col_b: c1.map(|c| inv_col[c] as u32).unwrap_or(pad),
            a0,
            a1,
            rhs_a: pad,
            rhs_b: pad,
            rhs: 0.0,
        }
    }

    /// The out-of-netlist reactive stamps `(row, col, value_index)` in original
    /// MNA coordinates.
    pub(crate) fn extra_reactive_entries(
        &self,
    ) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.extra_react
            .iter()
            .map(|entry| (entry.row, entry.col, entry.index))
    }

    /// One frequency sweep that returns the forward response **and** the
    /// per-frequency unit-adjoint contraction of every supplied stamp.
    ///
    /// `stamp_re[e * n_freq + k]` / `stamp_im[...]` equal
    /// `-Re/ -Im( mu_k^T dA_e z_k )` with `A_k^T mu_k = c` for the plan's
    /// compiled output functional `c`. A caller with a complex cotangent
    /// `alpha_k = u_k - j v_k` contracts
    /// `W_e = sum_k (u_k * stamp_re + v_k * stamp_im)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn coupled_sweep_into(
        &self,
        values: &[f64],
        omegas: &[f64],
        stamps: &[ElemDerivStamp],
        out_re: &mut [f64],
        out_im: &mut [f64],
        stamp_re: &mut [f64],
        stamp_im: &mut [f64],
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        self.coupled_local_sweep_into(
            values,
            omegas,
            stamps,
            out_re,
            out_im,
            stamp_re,
            stamp_im,
            omegas.len(),
            mode,
        )
    }

    /// [`Self::coupled_sweep_into`] restricted to `local_omegas`, writing
    /// `out_re/im` from index 0 and stamp contractions with an explicit
    /// element-major stride. Disjoint frequency chunks can therefore run in
    /// parallel with their own local output buffers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn coupled_local_sweep_into(
        &self,
        values: &[f64],
        local_omegas: &[f64],
        stamps: &[ElemDerivStamp],
        out_re: &mut [f64],
        out_im: &mut [f64],
        stamp_re: &mut [f64],
        stamp_im: &mut [f64],
        stamp_stride: usize,
        mode: SimdMode,
    ) -> Result<(), AcSweepError> {
        let n_values = self.value_count();
        if values.len() < n_values {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "need {n_values} AC values, got {}",
                values.len()
            ))));
        }
        let n_freq = local_omegas.len();
        if out_re.len() < n_freq || out_im.len() < n_freq {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "forward output buffer is shorter than the frequency list".into(),
            )));
        }
        if stamp_stride < n_freq
            || stamp_re.len() < stamps.len() * stamp_stride
            || stamp_im.len() < stamps.len() * stamp_stride
        {
            return Err(AcSweepError::Circuit(CircuitError::Shape(
                "stamp contraction buffer is too short".into(),
            )));
        }
        if n_freq == 0 {
            return Ok(());
        }
        if stamps.is_empty() {
            // Still produce the forward response for an empty stamp list.
            let mut scratch = AcScratch::default();
            self.stamp_into(Some(values), None, &mut scratch)?;
            for (k, &omega) in local_omegas.iter().enumerate() {
                let value = self.solve_stamped_impl(
                    [0.0, omega],
                    &mut scratch,
                    k,
                    &[],
                    false,
                    &mut [],
                    &mut [],
                    0,
                )?;
                out_re[k] = value[0];
                out_im[k] = value[1];
            }
            return Ok(());
        }
        let kernel = resolve_mode(mode);
        let get = |i: usize| (0.0, local_omegas[i]);
        COUPLED_SEL.with(|cell| {
            let mut sel = cell.borrow_mut();
            sel.clear();
            sel.extend(0..stamps.len() as u32);
            COUPLED_AC_SCRATCH.with(|scratch_cell| {
                let mut scratch = scratch_cell.borrow_mut();
                self.stamp_into(Some(values), None, &mut scratch)?;
                self.run_points(
                    kernel,
                    n_freq,
                    &get,
                    out_re,
                    out_im,
                    &mut scratch,
                    &sel,
                    true,
                    stamp_re,
                    stamp_im,
                    stamp_stride,
                    stamps,
                )
            })
        })
    }

    /// Exact direct-method derivative `Y dx = dJ - dY x` for verification.
    ///
    /// This is deliberately independent of the transpose adjoint: it builds
    /// the right-hand side directly from [`ElemDerivStamp`] and runs one
    /// forward/backward substitution on the already-computed L/U factors.
    #[doc(hidden)]
    pub fn direct_sensitivities_at(
        &self,
        s: Complex64,
        elem_indices: &[usize],
    ) -> Result<Vec<Complex64>, AcSweepError> {
        let elements = self.resolve_elements(elem_indices)?;
        if let Some(elem) = self.deriv_missing {
            return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                "element {elem} has a symbolic value; sensitivities need numeric values"
            ))));
        }
        let mut scratch = AcScratch::default();
        self.stamp_into(None, None, &mut scratch)?;
        {
            let vals = &mut scratch.vals;
            for slot in 0..self.n_slots {
                let a1 = scratch.a1[slot];
                vals[slot] = [scratch.a0[slot] + a1 * s[0], a1 * s[1]];
            }
            if self.gmin != 0.0 {
                for &slot in &self.diag_slots {
                    vals[slot][0] += self.gmin;
                }
            }
            let plan = &self.plan;
            let rhs = &mut scratch.rhs;
            for i in 0..self.n {
                rhs[i] = [scratch.rhs_const[plan.row_perm[i]], 0.0];
            }
        }
        self.solve_pre_stamped(&mut scratch, 0)?;
        let plan = &self.plan;
        let n = self.n;
        let x_perm = scratch.x_perm.clone();
        let vals = &scratch.vals;
        let piv_inv = &scratch.piv_inv;
        let mut out = Vec::with_capacity(elements.len());
        let mut rhs = vec![[0.0, 0.0]; n];
        for &elem in &elements {
            rhs.fill([0.0, 0.0]);
            let d = &self.derivs[elem];
            if d.rhs != 0.0 {
                if (d.rhs_a as usize) < n {
                    rhs[d.rhs_a as usize][0] += d.rhs;
                }
                if (d.rhs_b as usize) < n {
                    rhs[d.rhs_b as usize][0] -= d.rhs;
                }
            }
            if d.a0 != 0.0 || d.a1 != 0.0 {
                let dv = [d.a0 + d.a1 * s[0], d.a1 * s[1]];
                let mut xd = [0.0, 0.0];
                if (d.col_a as usize) < n {
                    xd[0] += x_perm[d.col_a as usize][0];
                    xd[1] += x_perm[d.col_a as usize][1];
                }
                if (d.col_b as usize) < n {
                    xd[0] -= x_perm[d.col_b as usize][0];
                    xd[1] -= x_perm[d.col_b as usize][1];
                }
                let y = cmul(dv, xd);
                if (d.row_a as usize) < n {
                    rhs[d.row_a as usize] = csub(rhs[d.row_a as usize], y);
                }
                if (d.row_b as usize) < n {
                    rhs[d.row_b as usize] = [
                        rhs[d.row_b as usize][0] + y[0],
                        rhs[d.row_b as usize][1] + y[1],
                    ];
                }
            }
            // L y = rhs (factors already stored in `vals`).
            for (g, group) in plan.pivot_ops.iter().enumerate() {
                let _ = g;
                for op in &plan.ops[group.clone()] {
                    let factor = vals[op.factor_slot];
                    let value = cmul(factor, rhs[op.pivot_row]);
                    rhs[op.dst_row] = csub(rhs[op.dst_row], value);
                }
            }
            // U z = y.
            for i in (0..n).rev() {
                let mut acc = rhs[i];
                for &(c, slot) in &plan.u_rows[i] {
                    acc = csub(acc, cmul(vals[slot], rhs[c]));
                }
                rhs[i] = cmul(acc, piv_inv[i]);
            }
            let p = self.out_p_perm.map(|i| rhs[i]).unwrap_or([0.0, 0.0]);
            let q = self.out_n_perm.map(|i| rhs[i]).unwrap_or([0.0, 0.0]);
            out.push(csub(p, q));
        }
        Ok(out)
    }

    /// Parallel sensitivity path: workers replay blocks into a lambda/x tile,
    /// then a second parallel phase computes element-major dots into disjoint
    /// output rows. This keeps the 16 MB result write contiguous per element.
    /// Parallel sensitivity path: workers solve blocks and write block-major
    /// sensitivities contiguously, then a second parallel phase transposes
    /// them into the caller's element-major output.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn sweep_sensitivities_tiled_parallel(
        &self,
        kernel: Kernel,
        n_freq: usize,
        omegas: &[f64],
        sel: &[u32],
        out_re: &mut [f64],
        out_im: &mut [f64],
        sens_re: &mut [f64],
        sens_im: &mut [f64],
    ) -> Result<(), AcSweepError> {
        let w = kernel.width();
        let blocks = n_freq / w;
        let len = blocks * sel.len() * w;
        TILE_BUFS.with(|cell| {
            let mut bufs = cell.borrow_mut();
            bufs.ensure(len);
            self.sweep_sensitivities_tiled_inner(
                kernel, n_freq, omegas, sel, out_re, out_im, sens_re, sens_im, &mut bufs,
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    fn sweep_sensitivities_tiled_inner(
        &self,
        kernel: Kernel,
        n_freq: usize,
        omegas: &[f64],
        sel: &[u32],
        out_re: &mut [f64],
        out_im: &mut [f64],
        sens_re: &mut [f64],
        sens_im: &mut [f64],
        bufs: &mut TileBufs,
    ) -> Result<(), AcSweepError> {
        let w = kernel.width();
        let blocks = n_freq / w;
        let n_sel = sel.len();
        let block_len = n_sel * w;

        let mut stamp = AcScratch::default();
        self.stamp_into(None, None, &mut stamp)?;
        let stamp_a0: &[f64] = &stamp.a0;
        let stamp_a1: &[f64] = &stamp.a1;
        let stamp_rhs: &[f64] = &stamp.rhs_const;

        // Phase A: solve every block, writing the block's sensitivities into a
        // contiguous block-major buffer (element-major inside the block).
        let sens_addr = bufs.sens_re.as_mut_ptr() as usize;
        let sens_im_addr = bufs.sens_im.as_mut_ptr() as usize;
        let out_re_addr = out_re.as_mut_ptr() as usize;
        let out_im_addr = out_im.as_mut_ptr() as usize;
        let sched = self.schedule();
        let workers = worker_count(blocks);
        let per_worker = blocks.div_ceil(workers);
        let this = &self;
        std::thread::scope(|scope| -> Result<(), AcSweepError> {
            let mut handles = Vec::new();
            for chunk_start in (0..blocks).step_by(per_worker) {
                let chunk_end = (chunk_start + per_worker).min(blocks);
                let sched = &sched;
                handles.push(scope.spawn(move || -> Result<(), AcSweepError> {
                    let mut scratch = AcScratch::default();
                    scratch.ensure(this.n_slots, this.n);
                    scratch.a0.copy_from_slice(stamp_a0);
                    scratch.a1.copy_from_slice(stamp_a1);
                    scratch.rhs_const.copy_from_slice(stamp_rhs);
                    let mut outr = [0.0f64; 8];
                    let mut outi = [0.0f64; 8];
                    let mut s_re = [0.0f64; 8];
                    let mut s_im = [0.0f64; 8];
                    for block in chunk_start..chunk_end {
                        let base = block * w;
                        for lane in 0..w {
                            s_re[lane] = 0.0;
                            s_im[lane] = omegas[base + lane];
                        }
                        if let Err(lane) = solve_block(
                            kernel,
                            sched,
                            &s_re[..w],
                            &s_im[..w],
                            &scratch.a0,
                            &scratch.a1,
                            &scratch.rhs_const,
                            &mut scratch.simd,
                            &mut outr[..w],
                            &mut outi[..w],
                        ) {
                            return Err(AcSweepError::SingularAtFreq(base + lane));
                        }
                        unsafe {
                            for lane in 0..w {
                                *(out_re_addr as *mut f64).add(base + lane) = outr[lane];
                                *(out_im_addr as *mut f64).add(base + lane) = outi[lane];
                            }
                        }
                        let off = block * block_len;
                        // SAFETY: each block owns its `block_len` slice and
                        // worker ranges are disjoint.
                        let dst_re = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sens_addr as *mut f64).add(off),
                                block_len,
                            )
                        };
                        let dst_im = unsafe {
                            std::slice::from_raw_parts_mut(
                                (sens_im_addr as *mut f64).add(off),
                                block_len,
                            )
                        };
                        solve_block_adjoint(
                            kernel,
                            sched,
                            &s_re[..w],
                            &s_im[..w],
                            &mut scratch.simd,
                            sel,
                            w,
                            dst_re,
                            dst_im,
                        );
                    }
                    Ok(())
                }));
            }
            for handle in handles {
                handle.join().map_err(|_| {
                    AcSweepError::Circuit(CircuitError::Shape("AC worker panicked".into()))
                })??;
            }
            Ok(())
        })?;

        // Phase B: transpose block-major sensitivities into element-major
        // output rows. Workers own disjoint element ranges.
        let src_re = bufs.sens_re.as_slice();
        let src_im = bufs.sens_im.as_slice();
        let rows_per_worker = n_sel.div_ceil(worker_count(n_sel));
        std::thread::scope(|scope| -> Result<(), AcSweepError> {
            let mut handles = Vec::new();
            for (sel_chunk, (re_chunk, im_chunk)) in sel.chunks(rows_per_worker).zip(
                sens_re[..n_sel * n_freq]
                    .chunks_mut(rows_per_worker * n_freq)
                    .zip(sens_im[..n_sel * n_freq].chunks_mut(rows_per_worker * n_freq)),
            ) {
                let src_re = src_re;
                let src_im = src_im;
                handles.push(scope.spawn(move || {
                    transpose_sens(
                        kernel,
                        src_re,
                        src_im,
                        n_sel,
                        blocks,
                        sel_chunk.len(),
                        re_chunk,
                        im_chunk,
                        n_freq,
                    );
                }));
            }
            for handle in handles {
                handle.join().map_err(|_| {
                    AcSweepError::Circuit(CircuitError::Shape("AC dot worker panicked".into()))
                })?;
            }
            Ok(())
        })?;

        // Frequencies beyond the last full SIMD block.
        let tail_start = blocks * w;
        if tail_start < n_freq {
            let mut scratch = AcScratch::default();
            self.stamp_into(None, None, &mut scratch)?;
            for i in tail_start..n_freq {
                let value = self.solve_stamped_impl(
                    [0.0, omegas[i]],
                    &mut scratch,
                    i,
                    sel,
                    true,
                    sens_re,
                    sens_im,
                    n_freq,
                )?;
                out_re[i] = value[0];
                out_im[i] = value[1];
            }
        }
        Ok(())
    }

    fn resolve_elements(&self, elem_indices: &[usize]) -> Result<Vec<usize>, AcSweepError> {
        let n = self.netlist.elements().len() + self.netlist.mutual_inductances().len();
        if elem_indices.is_empty() {
            return Ok((0..n).collect());
        }
        for &e in elem_indices {
            if e >= n {
                return Err(AcSweepError::Circuit(CircuitError::Shape(format!(
                    "element index {e} is out of range (value count {n})"
                ))));
            }
        }
        Ok(elem_indices.to_vec())
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn worker_count(work: usize) -> usize {
    zym_core::configured_num_threads().clamp(1, work.max(1))
}

/// Worker count for a corner sweep, with a small-batch serial cut-off.
///
/// Below 65,536 total Bode points on a small circuit, waking the scoped
/// threads costs more than the sweep: the 256-corner x 256-frequency diode
/// amplifier stays at its single-threaded optimum instead of regressing when
/// the caller sets `RAYON_NUM_THREADS=16`.
#[cfg(not(target_arch = "wasm32"))]
fn corner_worker_count(unknowns: usize, n_corners: usize, n_freq: usize) -> usize {
    const SMALL_BATCH_POINTS: usize = 1 << 16;
    if unknowns <= 64 && n_corners.saturating_mul(n_freq) <= SMALL_BATCH_POINTS {
        return 1;
    }
    worker_count(n_corners)
}

#[cfg(test)]
mod batch_c12_tests {
    use super::*;
    use crate::netlist::{ElemValue, Netlist};

    #[test]
    fn transpose_output_matches_forward_reciprocity() {
        let mut net = Netlist::new();
        let vin = net.node("vin");
        let out = net.node("out");
        net.add_vsrc(vin, GND, 0i64);
        net.add_resistor(vin, out, 1000i64);
        net.add_capacitor(out, GND, ElemValue::Numeric(1e-6));
        let plan = SparseAcPlan::compile(&net, AcPlanConfig::new(out, GND)).unwrap();
        let n = plan.unknowns();
        let mut scratch = AcScratch::default();
        let omega = std::f64::consts::TAU * 1000.0;
        plan.factor_values_at(None, [0.0, omega], &mut scratch, 0)
            .unwrap();
        let mut z = vec![[0.0f64, 0.0]; n];
        plan.transpose_output_at(&mut scratch, &mut z);
        let mut b = vec![[0.0f64, 0.0]; n];
        b[n - 1] = [1.0, 0.0];
        let mut h = [0.0f64, 0.0];
        for i in 0..n {
            h[0] += z[i][0] * b[i][0] - z[i][1] * b[i][1];
            h[1] += z[i][0] * b[i][1] + z[i][1] * b[i][0];
        }
        let direct = plan.solve_omega(omega).unwrap();
        assert!((h[0] - direct[0]).abs() < 1e-10 && (h[1] - direct[1]).abs() < 1e-10);
    }
}

#[cfg(test)]
mod noise_tile_tests {
    use super::*;
    use crate::netlist::Netlist;

    #[test]
    fn noise_tile_matches_scalar_transpose() {
        let mut net = Netlist::new();
        let vin = net.node("vin");
        let out = net.node("out");
        net.add_vsrc(vin, GND, 0i64);
        net.add_resistor(vin, out, 1000i64);
        net.add_capacitor(out, GND, 1e-6);
        let plan = SparseAcPlan::compile(&net, AcPlanConfig::new(out, GND)).unwrap();
        let n = plan.unknowns();
        let omegas = [1.0, 100.0, 1000.0, 1e4, 1e5, 1e6, 1e7, 1e8];
        let mut zr = vec![0.0; n * 8];
        let mut zi = vec![0.0; n * 8];
        let mut scratch = AcScratch::default();
        let values: Vec<f64> = net
            .elements()
            .iter()
            .map(|e| e.value().to_f64().unwrap())
            .collect();
        plan.noise_tile_into(
            &values,
            &omegas,
            &mut zr,
            &mut zi,
            n,
            &mut scratch,
            SimdMode::Avx512,
        )
        .unwrap();
        let mut scratch2 = AcScratch::default();
        for (k, &omega) in omegas.iter().enumerate() {
            plan.factor_values_at(Some(&values), [0.0, omega], &mut scratch2, k)
                .unwrap();
            let mut z = vec![[0.0; 2]; n];
            plan.transpose_output_at(&mut scratch2, &mut z);
            for i in 0..n {
                assert!(
                    (zr[k * n + i] - z[i][0]).abs() < 1e-12,
                    "f{omega} i{i}: {} vs {}",
                    zr[k * n + i],
                    z[i][0]
                );
                assert!(
                    (zi[k * n + i] - z[i][1]).abs() < 1e-12,
                    "f{omega} i{i} im: {} vs {}",
                    zi[k * n + i],
                    z[i][1]
                );
            }
        }
        // Forward solves on the same tile factors.
        let mut rhs_re = vec![0.0; n * 8];
        let mut rhs_im = vec![0.0; n * 8];
        for lane in 0..8 {
            for i in 0..n {
                rhs_re[lane * n + i] = 0.5 + i as f64;
                rhs_im[lane * n + i] = -0.25 * lane as f64;
            }
        }
        let mut wr = vec![0.0; n * 8];
        let mut wi = vec![0.0; n * 8];
        let mut scratch3 = AcScratch::default();
        plan.noise_vjp_tile_into(
            &values,
            &omegas,
            Some((&rhs_re, &rhs_im)),
            &mut zr,
            &mut zi,
            Some(&mut wr),
            Some(&mut wi),
            n,
            &mut scratch3,
            SimdMode::Avx512,
        )
        .unwrap();
        let mut scratch4 = AcScratch::default();
        for (k, &omega) in omegas.iter().enumerate() {
            plan.factor_values_at(Some(&values), [0.0, omega], &mut scratch4, k)
                .unwrap();
            let b: Vec<[f64; 2]> = (0..n)
                .map(|i| [rhs_re[k * n + i], rhs_im[k * n + i]])
                .collect();
            let mut x = vec![[0.0; 2]; n];
            plan.solve_rhs_full_at(&mut scratch4, &b, &mut x);
            for i in 0..n {
                assert!((wr[k * n + i] - x[i][0]).abs() < 1e-12, "rhs f{omega} i{i}");
                assert!(
                    (wi[k * n + i] - x[i][1]).abs() < 1e-12,
                    "rhs im f{omega} i{i}"
                );
            }
        }
    }
}
