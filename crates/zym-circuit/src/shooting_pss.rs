//! Batch C15 — Time-Domain Breakpoint-Aligned Shooting Periodic Steady State (`ShootingPssPlan`),
//! Floquet Multipliers, and Exact `O(1)` Periodic Discrete Adjoint for Hard-Switching Power Electronics.
//!
//! Solves the periodic boundary-value problem over one switching period `T`:
//!   `H(x0; p) = Phi_T(x0; p) - x0 = 0`
//! on a deterministic breakpoint-aligned grid with per-breakpoint Rannacher BDF-1 startup
//! followed by `Trapezoidal` or variable-step `Bdf2` integration.
//!
//! Highlights:
//! - Deterministic segment & edge resolution extracted from `Waveform::Pulse` / `Pwl` / `extra_breakpoints`;
//! - Zero-extra-factorization exact tangent propagation `Psi_T v = (d Phi_T / d x0) v` reusing
//!   cached per-step sparse LU factors;
//! - Dual Newton-Shooting linear solver: `DirectMonodromy` (with real Francis QR Floquet
//!   stability multipliers) and matrix-free restarted `Gmres`;
//! - Exact `O(1)` discrete periodic adjoint (`solve_vjp_into` / `solve_vjp_from_traj_into`) using
//!   two reverse sweeps + one `(Psi_T^T - I)` boundary solve, supporting templated EKV MOSFETs,
//!   mutual inductance `K`, smooth switch `S`, and parametric `Waveform::Expr` duty cycles;
//! - Strictly zero heap allocations after warm-up across `solve_single_into`, `solve_batch_into`,
//!   `solve_sweep_into`, and `solve_vjp_into`.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use zym_core::{ExprId, SimdMode, SymbolId};
use zym_linalg::{compile_with_ordering, markowitz_order};

use crate::ac_simd::AlignedBuf;
use crate::adjoint::ParamDeriv;
use crate::dc_nonlinear::{
    compile_linear_stamps, elem_lin_value, DcSolveConfig, LinValue, LinearStamp, NonlinearDcPlan,
    NonlinearNetlist, ReactiveStamps, RhsStamp, RhsValue,
};
use crate::dc_simd::RealKernel;
use crate::hb::{
    givens, hb_kernel, output_rows, param_deriv_factor, param_derivs, port_voltage, register_param,
    resolve_lin, unknown_of, CurPartial, HbInput, HbMutual, HbProgram, LuTables, NlPort, NlSpec,
    QPartial, SendPtr, StaticSource, HB_TPL_FWD,
};
use crate::netlist::{Element, NodeId, GND};
use crate::transient::{TransientMethod, Waveform};
use crate::CircuitError;

const NODE_SYM_PREFIX: &str = "__zym_dc_v";
static NEXT_SHOOTING_PLAN_ID: AtomicU64 = AtomicU64::new(1);

// ----------------------------------------------------------------------
// Public Configuration & Result Types
// ----------------------------------------------------------------------

/// Linear solver selection for the outer Shooting Newton system `(Psi_T - I) dx0 = -(Phi_T(x0) - x0)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShootingLinearSolver {
    /// Selects `DirectMonodromy` for `unknowns <= 24`, matrix-free `Gmres` for `unknowns > 24`.
    #[default]
    Auto,
    /// Forms the exact `N x N` monodromy matrix `Psi_T = dPhi_T/dx0` (computing dynamic columns only)
    /// and factors `(Psi_T - I)` with dense partial pivoting; exposes Floquet stability multipliers.
    DirectMonodromy,
    /// Matrix-free restarted GMRES(m) on `(I - Psi_T) dx0 = Phi_T(x0) - x0`.
    Gmres,
}

/// Configuration for [`ShootingPssPlan`].
#[derive(Clone, Debug)]
pub struct ShootingPssConfig {
    /// Switching / excitation period `T` in seconds.
    pub period: f64,
    /// Target total time steps per period (distributed across breakpoint segments). Default `128`.
    pub steps_per_period: usize,
    /// Minimum time steps allocated to short rise/fall edge segments. Default `4`.
    pub min_edge_steps: usize,
    /// Optional additional normalized breakpoints in `(0.0, 1.0)` (or physical times in `(0, T)`).
    pub extra_breakpoints: Vec<f64>,
    /// Interior time integration method after Rannacher startup (`Trapezoidal` or `Bdf2` or `BackwardEuler`).
    pub method: TransientMethod,
    /// Number of BDF-1 Rannacher startup steps at `t = 0` and immediately after every breakpoint. Default `2`.
    pub rannacher_steps: usize,
    /// Brief open-loop transient cycles executed from DC OP before Newton shooting. Default `1`.
    pub pre_shoot_cycles: usize,
    /// Maximum outer Newton-Shooting iterations. Default `30`.
    pub max_shooting_iters: usize,
    /// Outer periodic boundary absolute tolerance (`max_i |Phi_T(x0)_i - x0_i|`). Default `1e-9`.
    pub abs_tol_v: f64,
    /// Outer periodic boundary relative tolerance. Default `1e-6`.
    pub rel_tol_v: f64,
    /// Inner per-time-step Newton iteration limit. Default `160`.
    pub step_max_newton_iters: usize,
    /// Inner per-time-step KCL residual absolute tolerance. Default `1e-11`.
    pub step_abs_tol_i: f64,
    /// Shunt `gmin` conductance stamped on node diagonals. Default `1e-12`.
    pub gmin: f64,
    /// Outer Shooting Newton linear solver (`Auto`, `DirectMonodromy`, or `Gmres`).
    pub linear_solver: ShootingLinearSolver,
    /// Krylov subspace restart size for `Gmres` mode. Default `30`.
    pub gmres_restart: usize,
    /// Relative GMRES tolerance. Default `1e-9`.
    pub gmres_tol: f64,
    /// Maximum matrix-vector products per GMRES call. Default `120`.
    pub gmres_max_iters: usize,
    /// Whether to warm-start cold solves from nonlinear DC operating point. Default `true`.
    pub dc_warm_start: bool,
    /// SIMD mode for batched trajectory / VJP / partial evaluations. Default `SimdMode::Auto`.
    pub simd: SimdMode,
}

impl ShootingPssConfig {
    /// Creates a Shooting PSS configuration with switching `period` in seconds.
    pub fn new(period: f64) -> Self {
        Self {
            period,
            steps_per_period: 128,
            min_edge_steps: 4,
            extra_breakpoints: Vec::new(),
            method: TransientMethod::Trapezoidal,
            rannacher_steps: 2,
            pre_shoot_cycles: 1,
            max_shooting_iters: 30,
            abs_tol_v: 1e-9,
            rel_tol_v: 1e-6,
            step_max_newton_iters: 200,
            step_abs_tol_i: 1e-11,
            gmin: 1e-12,
            linear_solver: ShootingLinearSolver::Auto,
            gmres_restart: 30,
            gmres_tol: 1e-9,
            gmres_max_iters: 120,
            dc_warm_start: true,
            simd: SimdMode::Auto,
        }
    }

    pub fn with_steps_per_period(mut self, steps: usize) -> Self {
        self.steps_per_period = steps;
        self
    }

    pub fn with_min_edge_steps(mut self, steps: usize) -> Self {
        self.min_edge_steps = steps;
        self
    }

    pub fn with_extra_breakpoints(mut self, breakpoints: Vec<f64>) -> Self {
        self.extra_breakpoints = breakpoints;
        self
    }

    pub fn with_method(mut self, method: TransientMethod) -> Self {
        self.method = method;
        self
    }

    pub fn with_rannacher_steps(mut self, steps: usize) -> Self {
        self.rannacher_steps = steps;
        self
    }

    pub fn with_pre_shoot_cycles(mut self, cycles: usize) -> Self {
        self.pre_shoot_cycles = cycles;
        self
    }

    pub fn with_linear_solver(mut self, solver: ShootingLinearSolver) -> Self {
        self.linear_solver = solver;
        self
    }

    pub fn with_simd(mut self, simd: SimdMode) -> Self {
        self.simd = simd;
        self
    }
}

/// Telemetry returned by single-corner [`ShootingPssPlan::solve_single_into`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShootingPssResult {
    pub converged: bool,
    pub shooting_iters: usize,
    pub residual_inf: f64,
    pub gmres_iters: usize,
    pub floquet_spectral_radius: Option<f64>,
}

/// Aggregate telemetry returned by multi-corner [`ShootingPssPlan::solve_batch_into`] and sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShootingBatchResult {
    pub corners: usize,
    pub converged: usize,
    pub failed: usize,
    pub max_residual_inf: f64,
    pub total_shooting_iters: usize,
}

/// Time-weighted steady-state power converter waveform metrics over one period `[0, T]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShootingPowerMetrics {
    pub mean: f64,
    pub rms: f64,
    pub min: f64,
    pub max: f64,
    pub ripple_pp: f64,
}

// ----------------------------------------------------------------------
// Internal Grid & Discretization Metadata
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StepKind {
    Bdf1,
    Trap,
    Bdf2,
}

#[derive(Clone, Copy, Debug)]
struct StepSpec {
    h: f64,
    kind: StepKind,
    a0: f64,
    a1: f64,
    a2: f64,
}

#[derive(Clone, Debug)]
struct ParamLinEntry {
    row: u32,
    col: u32,
    reactive: bool,
    sign: f64,
    derivs: Vec<ParamDeriv>,
    scaled: Option<(u32, f64)>,
}

#[derive(Clone, Debug)]
struct MutualParamDeriv {
    branch_a: u32,
    branch_b: u32,
    k: LinValue,
    la: LinValue,
    lb: LinValue,
}

#[derive(Clone, Debug)]
struct WavePartialSpec {
    param: u32,
    out_idx: u32,
    rows: Vec<(u32, f64)>,
}

#[derive(Clone, Debug)]
struct ExprWaveSpec {
    out_idx: u32,
    rows: Vec<(u32, f64)>,
}

#[derive(Clone, Copy, Debug)]
struct SparseEntry {
    row: u32,
    col: u32,
    slot: u32,
}

/// Linear matrix mapping slot onto sparse CSR-LU values.
#[derive(Clone, Copy, Debug)]
struct ShootingLinSlot {
    slot: u32,
    coeff_idx: u32,
    reactive: bool,
}

#[derive(Clone, Debug)]
struct ShootingNlSlot {
    slot: u32,
    cur_targets: Vec<(u32, f64)>,
    q_targets: Vec<(u32, f64)>,
}

/// Dense or GMRES outer shooting solver mode resolved from config + system size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedShootingSolver {
    DirectMonodromy,
    Gmres,
}

// ----------------------------------------------------------------------
// Breakpoint Grid Builder
// ----------------------------------------------------------------------

fn wrap_mod_period(time: f64, period: f64, out: &mut Vec<(f64, bool)>, is_edge: bool) {
    if !time.is_finite() {
        return;
    }
    let rem = time.rem_euclid(period);
    let tol = 1e-12 * period;
    if rem > tol && rem < period - tol {
        out.push((rem, is_edge));
    }
}

fn build_breakpoint_grid(
    netlist: &NonlinearNetlist,
    config: &ShootingPssConfig,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<StepSpec>), CircuitError> {
    let period = config.period;
    if !period.is_finite() || period <= 0.0 {
        return Err(CircuitError::Shape(
            "shooting PSS period must be finite and positive".into(),
        ));
    }
    if config.steps_per_period == 0 {
        return Err(CircuitError::Shape(
            "shooting PSS steps_per_period must be positive".into(),
        ));
    }
    if config.min_edge_steps == 0 {
        return Err(CircuitError::Shape(
            "shooting PSS min_edge_steps must be positive".into(),
        ));
    }

    let mut raw: Vec<(f64, bool)> = Vec::new();
    for (_, wf) in netlist.waveforms() {
        match wf {
            Waveform::Pulse {
                t_delay,
                t_rise,
                t_fall,
                t_width,
                period: wp,
                ..
            } => {
                let tr = t_rise.max(0.0);
                let pw = t_width.max(0.0);
                let tf = t_fall.max(0.0);
                let sub_p = if *wp > 0.0 && wp.is_finite() {
                    *wp
                } else {
                    period
                };
                let max_k = ((period / sub_p).ceil() as usize).clamp(1, 256);
                for k in 0..max_k {
                    let base = *t_delay + k as f64 * sub_p;
                    wrap_mod_period(base, period, &mut raw, false);
                    if tr > 0.0 {
                        wrap_mod_period(base + tr, period, &mut raw, true);
                    }
                    wrap_mod_period(base + tr + pw, period, &mut raw, false);
                    if tf > 0.0 {
                        wrap_mod_period(base + tr + pw + tf, period, &mut raw, true);
                    }
                }
            }
            Waveform::Pwl(pts) => {
                for &(t, _) in pts {
                    wrap_mod_period(t, period, &mut raw, false);
                }
            }
            Waveform::Dc(_) | Waveform::Sine { .. } | Waveform::Expr { .. } => {}
        }
    }
    for &bp in &config.extra_breakpoints {
        if bp.is_finite() && bp > 0.0 {
            let t = if bp < 1.0 { bp * period } else { bp };
            wrap_mod_period(t, period, &mut raw, false);
        }
    }

    raw.sort_by(|a, b| a.0.total_cmp(&b.0));
    let tol = 1e-11 * period;
    let mut bps: Vec<f64> = vec![0.0];
    let mut seg_is_edge: Vec<bool> = Vec::new();
    for (t, edge_end) in raw {
        if t - *bps.last().unwrap() <= tol {
            if edge_end && !seg_is_edge.is_empty() {
                let last = seg_is_edge.len() - 1;
                seg_is_edge[last] = true;
            }
            continue;
        }
        if period - t <= tol {
            continue;
        }
        bps.push(t);
        seg_is_edge.push(edge_end);
    }
    bps.push(period);
    // Final segment `[bps[n-1], T]` is edge if a very short wrap landed near T; normally false.
    seg_is_edge.push(false);
    while seg_is_edge.len() + 1 > bps.len() {
        seg_is_edge.pop();
    }
    let n_seg = bps.len() - 1;

    // Determine step counts per segment.
    let r = if config.method == TransientMethod::BackwardEuler {
        1
    } else {
        config.rannacher_steps.max(1)
    };
    let mut seg_steps: Vec<usize> = Vec::with_capacity(n_seg);
    for b in 0..n_seg {
        let min_s = if seg_is_edge[b] {
            config.min_edge_steps.max(r)
        } else {
            (r + 1).max(2)
        };
        seg_steps.push(min_s);
    }
    let sum_min: usize = seg_steps.iter().sum();
    if config.steps_per_period > sum_min {
        let extra = config.steps_per_period - sum_min;
        let mut remain = extra;
        // Allocate proportionally to non-edge duration first so edge steps stay tight
        // and smooth plateaus receive the requested resolution, falling back to all segments.
        let smooth_dur: f64 = (0..n_seg)
            .filter(|&b| !seg_is_edge[b])
            .map(|b| bps[b + 1] - bps[b])
            .sum();
        let total_dur = if smooth_dur > 0.0 { smooth_dur } else { period };
        for b in 0..n_seg {
            if smooth_dur > 0.0 && seg_is_edge[b] {
                continue;
            }
            let w_b = ((bps[b + 1] - bps[b]) / total_dur) * extra as f64;
            let add = (w_b.floor() as usize).min(remain);
            seg_steps[b] += add;
            remain -= add;
        }
        // Distribute any rounding remainder to longest segments.
        while remain > 0 {
            let best = (0..n_seg)
                .max_by(|&a, &b| {
                    let da = (bps[a + 1] - bps[a]) / seg_steps[a] as f64;
                    let db = (bps[b + 1] - bps[b]) / seg_steps[b] as f64;
                    da.total_cmp(&db)
                })
                .unwrap_or(0);
            seg_steps[best] += 1;
            remain -= 1;
        }
    }

    let total_steps: usize = seg_steps.iter().sum();
    let mut time_grid = Vec::with_capacity(total_steps + 1);
    let mut steps = Vec::with_capacity(total_steps);
    time_grid.push(0.0);

    for b in 0..n_seg {
        let t0 = bps[b];
        let t1 = bps[b + 1];
        let n_s = seg_steps[b];
        let h = (t1 - t0) / n_s as f64;
        let mut h_prev = h;
        for local in 1..=n_s {
            let t = if local == n_s {
                t1
            } else {
                t0 + local as f64 * h
            };
            let h_actual = t - *time_grid.last().unwrap();
            time_grid.push(t);
            let use_bdf1 = config.method == TransientMethod::BackwardEuler
                || local <= config.rannacher_steps
                || (config.method == TransientMethod::Bdf2 && local == 1);
            let spec = if use_bdf1 {
                StepSpec {
                    h: h_actual,
                    kind: StepKind::Bdf1,
                    a0: 1.0 / h_actual,
                    a1: -1.0 / h_actual,
                    a2: 0.0,
                }
            } else {
                match config.method {
                    TransientMethod::BackwardEuler => unreachable!(),
                    TransientMethod::Trapezoidal => StepSpec {
                        h: h_actual,
                        kind: StepKind::Trap,
                        a0: 2.0 / h_actual,
                        a1: -2.0 / h_actual,
                        a2: 0.0,
                    },
                    TransientMethod::Bdf2 => {
                        let denom = h_actual * h_prev * (h_actual + h_prev);
                        let a0 = (2.0 * h_actual * h_prev + h_prev * h_prev) / denom;
                        let a1 = -(h_actual + h_prev) * (h_actual + h_prev) / denom;
                        let a2 = (h_actual * h_actual) / denom;
                        StepSpec {
                            h: h_actual,
                            kind: StepKind::Bdf2,
                            a0,
                            a1,
                            a2,
                        }
                    }
                }
            };
            h_prev = h_actual;
            steps.push(spec);
        }
    }

    // Trapezoidal quadrature weights normalized by period T.
    let m_pts = time_grid.len();
    let mut quad_weights = vec![0.0; m_pts];
    for s in 0..total_steps {
        let half = 0.5 * steps[s].h / period;
        quad_weights[s] += half;
        quad_weights[s + 1] += half;
    }

    Ok((bps, time_grid, quad_weights, steps))
}

// ----------------------------------------------------------------------
// Dense Linear Algebra & Real Francis Double-Shift QR for Floquet
// ----------------------------------------------------------------------

/// In-place row-pivoted dense LU factorization of row-major `a` (`n x n`).
fn dense_lu_factor(n: usize, a: &mut [f64], piv: &mut [usize]) -> bool {
    for i in 0..n {
        piv[i] = i;
    }
    for k in 0..n {
        let mut best_row = k;
        let mut best_val = a[k * n + k].abs();
        for i in (k + 1)..n {
            let v = a[i * n + k].abs();
            if v > best_val {
                best_val = v;
                best_row = i;
            }
        }
        if !best_val.is_finite() || best_val < 1e-300 {
            return false;
        }
        if best_row != k {
            piv.swap(k, best_row);
            for j in 0..n {
                a.swap(k * n + j, best_row * n + j);
            }
        }
        let inv_diag = 1.0 / a[k * n + k];
        for i in (k + 1)..n {
            let factor = a[i * n + k] * inv_diag;
            a[i * n + k] = factor;
            for j in (k + 1)..n {
                let u_kj = a[k * n + j];
                a[i * n + j] -= factor * u_kj;
            }
        }
    }
    true
}

/// Solves `P A x = P rhs` using factored `lu` + `piv` (forward & backward).
fn dense_lu_solve_into(n: usize, lu: &[f64], piv: &[usize], rhs: &[f64], x: &mut [f64]) {
    for i in 0..n {
        x[i] = rhs[piv[i]];
    }
    for i in 0..n {
        let mut s = x[i];
        for j in 0..i {
            s -= lu[i * n + j] * x[j];
        }
        x[i] = s;
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for j in (i + 1)..n {
            s -= lu[i * n + j] * x[j];
        }
        x[i] = s / lu[i * n + i];
    }
}

/// Solves `A^T x = rhs` where `P A = L U` (i.e. `A^T = U^T L^T P`).
fn dense_lu_solve_transpose_into(
    n: usize,
    lu: &[f64],
    piv: &[usize],
    rhs: &[f64],
    x: &mut [f64],
    tmp: &mut [f64],
) {
    tmp[..n].copy_from_slice(&rhs[..n]);
    // Solve U^T y = rhs
    for i in 0..n {
        let mut s = tmp[i];
        for j in 0..i {
            s -= lu[j * n + i] * tmp[j];
        }
        tmp[i] = s / lu[i * n + i];
    }
    // Solve L^T z = y
    for i in (0..n).rev() {
        let mut s = tmp[i];
        for j in (i + 1)..n {
            s -= lu[j * n + i] * tmp[j];
        }
        tmp[i] = s;
    }
    // Apply P^T: out[piv[i]] = z[i]
    for i in 0..n {
        x[piv[i]] = tmp[i];
    }
}

/// Zero-allocation Householder Hessenberg + Francis double-shift real QR eigenvalue computation
/// on small row-major `h` (`m x m`, overwritten in place). Writes complex eigenvalues into `eigs_out`.
fn dense_real_eigenvalues(m: usize, h: &mut [f64], hv: &mut [f64], eigs_out: &mut Vec<(f64, f64)>) {
    eigs_out.clear();
    if m == 0 {
        return;
    }
    if m == 1 {
        eigs_out.push((h[0], 0.0));
        return;
    }

    // 1. Reduce to upper Hessenberg via Householder reflections
    for k in 0..m.saturating_sub(2) {
        let mut scale = 0.0f64;
        for i in (k + 1)..m {
            scale = scale.max(h[i * m + k].abs());
        }
        if scale == 0.0 {
            continue;
        }
        let mut norm_sq = 0.0;
        for i in (k + 1)..m {
            let v = h[i * m + k] / scale;
            hv[i] = v;
            norm_sq += v * v;
        }
        let mut norm = norm_sq.sqrt();
        if hv[k + 1] > 0.0 {
            norm = -norm;
        }
        hv[k + 1] -= norm;
        let beta = -1.0 / (norm * hv[k + 1]);
        // Apply left reflection: H := (I - beta u u^T) H
        for j in k..m {
            let mut dot = 0.0;
            for i in (k + 1)..m {
                dot += hv[i] * h[i * m + j];
            }
            let s = beta * dot;
            for i in (k + 1)..m {
                h[i * m + j] -= s * hv[i];
            }
        }
        // Apply right reflection: H := H (I - beta u u^T)
        for i in 0..m {
            let mut dot = 0.0;
            for j in (k + 1)..m {
                dot += h[i * m + j] * hv[j];
            }
            let s = beta * dot;
            for j in (k + 1)..m {
                h[i * m + j] -= s * hv[j];
            }
        }
    }

    // Zero strictly below first subdiagonal cleanly
    for j in 0..m.saturating_sub(2) {
        for i in (j + 2)..m {
            h[i * m + j] = 0.0;
        }
    }

    // 2. Francis double-shift QR iterations
    let eps = f64::EPSILON;
    let mut n_cur = m;
    let mut iter = 0usize;
    let mut shift_ex = 0.0f64;

    while n_cur > 0 {
        if n_cur == 1 {
            eigs_out.push((h[0], 0.0));
            break;
        }
        // Scan for subdiagonal deflation from bottom up
        let mut l = n_cur - 1;
        while l > 0 {
            let tst = h[(l - 1) * m + (l - 1)].abs() + h[l * m + l].abs();
            let tst = if tst == 0.0 { 1.0 } else { tst };
            if h[l * m + (l - 1)].abs() <= eps * tst {
                h[l * m + (l - 1)] = 0.0;
                break;
            }
            l -= 1;
        }

        if l == n_cur - 1 {
            // 1x1 block converged
            eigs_out.push((h[(n_cur - 1) * m + (n_cur - 1)], 0.0));
            n_cur -= 1;
            iter = 0;
            continue;
        }
        if l == n_cur - 2 {
            // 2x2 block converged
            let a = h[(n_cur - 2) * m + (n_cur - 2)];
            let b = h[(n_cur - 2) * m + (n_cur - 1)];
            let c = h[(n_cur - 1) * m + (n_cur - 2)];
            let d = h[(n_cur - 1) * m + (n_cur - 1)];
            let p = 0.5 * (a - d);
            let q = p * p + b * c;
            let mid = 0.5 * (a + d);
            if q >= 0.0 {
                let r = q.sqrt();
                if p >= 0.0 {
                    eigs_out.push((d + p + r, 0.0));
                    let other = if (d + p + r).abs() > 0.0 {
                        (a * d - b * c) / (d + p + r)
                    } else {
                        d + p - r
                    };
                    eigs_out.push((other, 0.0));
                } else {
                    eigs_out.push((d + p - r, 0.0));
                    let other = if (d + p - r).abs() > 0.0 {
                        (a * d - b * c) / (d + p - r)
                    } else {
                        d + p + r
                    };
                    eigs_out.push((other, 0.0));
                }
            } else {
                let im = (-q).sqrt();
                eigs_out.push((mid, im));
                eigs_out.push((mid, -im));
            }
            n_cur -= 2;
            iter = 0;
            continue;
        }

        iter += 1;
        if iter > 80 * m {
            // Deflate defensively so QR can never spin endlessly
            let eig = h[(n_cur - 1) * m + (n_cur - 1)];
            eigs_out.push((eig, 0.0));
            n_cur -= 1;
            iter = 0;
            continue;
        }

        // Compute Wilkinson double shift from bottom-right 2x2
        let (s, t) = if iter % 15 == 10 {
            shift_ex += h[(n_cur - 1) * m + (n_cur - 1)].abs();
            let a = h[(n_cur - 1) * m + (n_cur - 2)].abs() + h[(n_cur - 2) * m + (n_cur - 3)].abs();
            let _ = shift_ex;
            (1.5 * a, a * a)
        } else {
            let a = h[(n_cur - 2) * m + (n_cur - 2)];
            let b = h[(n_cur - 2) * m + (n_cur - 1)];
            let c = h[(n_cur - 1) * m + (n_cur - 2)];
            let d = h[(n_cur - 1) * m + (n_cur - 1)];
            (a + d, a * d - b * c)
        };

        // Locate starting index k in [l .. n_cur - 2] with small bulge
        let mut k = n_cur - 3;
        let mut x0 = 0.0;
        let mut y0 = 0.0;
        let mut z0 = 0.0;
        while k >= l {
            let hkk = h[k * m + k];
            let hk1 = h[(k + 1) * m + (k + 1)];
            let r = h[k * m + (k + 1)];
            let q = h[(k + 1) * m + k];
            x0 = hkk * (hkk - s) + t + r * q;
            y0 = q * (hkk + hk1 - s);
            z0 = if k + 2 < n_cur {
                q * h[(k + 2) * m + (k + 1)]
            } else {
                0.0
            };
            if k == l {
                break;
            }
            let prev = h[k * m + (k - 1)].abs();
            let lhs = prev * (y0.abs() + z0.abs());
            let rhs = x0.abs() * (h[(k - 1) * m + (k - 1)].abs() + hkk.abs() + hk1.abs());
            if lhs <= eps * rhs {
                break;
            }
            k -= 1;
        }

        // Bulge chasing from k to n_cur - 2
        for i in k..(n_cur - 1) {
            let nr = (n_cur - i).min(3);
            let (mut x, mut y, mut z) = if i == k {
                (x0, y0, z0)
            } else {
                (
                    h[i * m + (i - 1)],
                    h[(i + 1) * m + (i - 1)],
                    if nr == 3 {
                        h[(i + 2) * m + (i - 1)]
                    } else {
                        0.0
                    },
                )
            };
            let sc = x.abs() + y.abs() + z.abs();
            if sc == 0.0 {
                continue;
            }
            x /= sc;
            y /= sc;
            z /= sc;
            let mut sig = (x * x + y * y + z * z).sqrt();
            if x < 0.0 {
                sig = -sig;
            }
            let p = x + sig;
            let q = y / p;
            let r = z / p;
            let tau = 2.0 / (1.0 + q * q + r * r);
            if i > k {
                h[i * m + (i - 1)] = -sig * sc;
                h[(i + 1) * m + (i - 1)] = 0.0;
                if nr == 3 {
                    h[(i + 2) * m + (i - 1)] = 0.0;
                }
            }
            // Left Householder update on columns i .. m
            for j in i..m {
                let mut dot = h[i * m + j] + q * h[(i + 1) * m + j];
                if nr == 3 {
                    dot += r * h[(i + 2) * m + j];
                }
                dot *= tau;
                h[i * m + j] -= dot;
                h[(i + 1) * m + j] -= dot * q;
                if nr == 3 {
                    h[(i + 2) * m + j] -= dot * r;
                }
            }
            // Right Householder update on rows 0 .. min(i + 4, n_cur)
            let row_end = (i + 4).min(n_cur);
            for row in 0..row_end {
                let mut dot = h[row * m + i] + q * h[row * m + (i + 1)];
                if nr == 3 {
                    dot += r * h[row * m + (i + 2)];
                }
                dot *= tau;
                h[row * m + i] -= dot;
                h[row * m + (i + 1)] -= dot * q;
                if nr == 3 {
                    h[row * m + (i + 2)] -= dot * r;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------
// Worker Buffers (64-Byte Aligned, Zero Hot-Loop Allocations)
// ----------------------------------------------------------------------

#[derive(Default)]
struct ShootingWorker {
    // Per-step static values `[n_lin + n_lin]` and current/charge NL values
    lin_vals: Vec<f64>,
    static_rhs: Vec<f64>,
    // Resolved per-step dense LU values `[ (M + 1) * n_slots ]` and `[ (M + 1) * n ]`
    step_lu_vals: Vec<f64>,
    step_lu_inv: Vec<f64>,
    step_c_vals: Vec<f64>,
    step_g_vals: Vec<f64>,
    // Forward working arrays
    x_cur: Vec<f64>,
    x_cand: Vec<f64>,
    x0_cur: Vec<f64>,
    x0_cand: Vec<f64>,
    dx0: Vec<f64>,
    res_per: Vec<f64>,
    res_cand: Vec<f64>,
    step_rhs: Vec<f64>,
    step_dx: Vec<f64>,
    lu_tmp: Vec<f64>,
    q_cur: Vec<f64>,
    q_prev: Vec<f64>,
    q_prev2: Vec<f64>,
    q_cand: Vec<f64>,
    g_prev: Vec<f64>,
    g_cur: Vec<f64>,
    g_cand: Vec<f64>,
    step_b_rhs: Vec<f64>,
    step_b_prev: Vec<f64>,
    // Stored period trajectory `(M + 1) * n` + per-step charge vectors `(M + 1) * n`
    x_traj: Vec<f64>,
    x_traj_cand: Vec<f64>,
    q_traj: Vec<f64>,
    g_traj: Vec<f64>,
    // Point-evaluation JIT buffers (`w = 1` for single step, batched `M + 1` for VJP)
    vt: AlignedBuf,
    tout: AlignedBuf,
    jit_vars: AlignedBuf,
    jit_outs: AlignedBuf,
    var_ptrs: Vec<*const f64>,
    dev_out_ptrs: Vec<*mut f64>,
    q_out_ptrs: Vec<*mut f64>,
    // Expression waveforms (time + params)
    wave_vars: Vec<f64>,
    wave_outs: Vec<f64>,
    wave_var_ptrs: Vec<*const f64>,
    wave_out_ptrs: Vec<*mut f64>,
    wave_b_table: Vec<f64>, // `(M + 1) * n` per-step contribution from Expr waveforms
    wave_pt_vars: AlignedBuf,
    wave_pt_outs: AlignedBuf,
    wave_pt_var_ptrs: Vec<*const f64>,
    wave_pt_out_ptrs: Vec<*mut f64>,
    // Tangent & Reverse sweep scratch
    tan_dx_prev: Vec<f64>,
    tan_dx_prev2: Vec<f64>,
    tan_dx_cur: Vec<f64>,
    tan_rhs: Vec<f64>,
    tan_out: Vec<f64>,
    rev_lam_cur: Vec<f64>,
    rev_lam_next: Vec<f64>,
    rev_lam_next2: Vec<f64>,
    rev_rhs: Vec<f64>,
    rev_mask_lam: Vec<f64>,
    rev_beta: Vec<f64>,
    rev_gamma: Vec<f64>,
    // All-(M+1)-step adjoint contraction weights (`beta_traj`, `gamma_traj`, `w_nl`)
    beta_traj: Vec<f64>,
    gamma_traj: Vec<f64>,
    w_nl: Vec<f64>,
    pt_vars: AlignedBuf,
    pt_outs: AlignedBuf,
    pt_var_ptrs: Vec<*const f64>,
    pt_out_ptrs: Vec<*mut f64>,
    grad_open: Vec<f64>,
    grad_total: Vec<f64>,
    g_x0_open: Vec<f64>,
    lam_per: Vec<f64>,
    // Dense Monodromy & Floquet buffers (`n x n`)
    psi_t: Vec<f64>,
    mono_lu: Vec<f64>,
    mono_piv: Vec<usize>,
    mono_col: Vec<f64>,
    mono_tmp: Vec<f64>,
    floquet_mat: Vec<f64>,
    floquet_hv: Vec<f64>,
    floquet_eigs: Vec<(f64, f64)>,
    // GMRES scratch (`restart + 1`)
    gm_v: Vec<f64>,
    gm_h: Vec<f64>,
    gm_cs: Vec<f64>,
    gm_sn: Vec<f64>,
    gm_g: Vec<f64>,
    gm_y: Vec<f64>,
    gm_w: Vec<f64>,
    gm_r: Vec<f64>,
    gm_e1: Vec<f64>,
    // DC warm start scratch
    dc_corner: Vec<f64>,
    dc_x: Vec<f64>,
    dc_iters: [usize; 1],
    dc_res: [f64; 1],
    dc_conv: [bool; 1],
    // Sweep / batch scratch
    params_pad: AlignedBuf,
    sweep_x0: Vec<f64>,
    zero_traj: Vec<f64>,
    // Cached state metadata so consecutive `solve_single -> solve_vjp_from_traj_into` reuses step LUs!
    cached_plan_id: u64,
    cached_valid: bool,
    cached_has_mono_lu: bool,
    cached_params: Vec<f64>,
    cached_x0: Vec<f64>,
}

thread_local! {
    static SHOOTING_WORKER: std::cell::RefCell<ShootingWorker> =
        std::cell::RefCell::new(ShootingWorker::default());
}

fn with_shooting_worker<R>(f: impl FnOnce(&mut ShootingWorker) -> R) -> R {
    SHOOTING_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

// ----------------------------------------------------------------------
// Plan Struct & Compilation
// ----------------------------------------------------------------------

/// Compiled zero-allocation Shooting Periodic Steady State (`ShootingPssPlan`) solver.
#[derive(Clone)]
pub struct ShootingPssPlan {
    plan_id: u64,
    cfg: ShootingPssConfig,
    solver: ResolvedShootingSolver,
    n: usize,
    n_nodes: usize,
    n_steps: usize,
    m_pts: usize,
    breakpoints: Vec<f64>,
    time_grid: Vec<f64>,
    quad_weights: Vec<f64>,
    steps: Vec<StepSpec>,
    has_q: Vec<bool>,
    dyn_cols: Vec<usize>,

    // Sparse LU tables & precomputed slot mappings
    tables: LuTables,
    n_slots: usize,
    lin_slots: Vec<ShootingLinSlot>,
    nl_slots: Vec<ShootingNlSlot>,
    c_entries: Vec<SparseEntry>,
    g_entries: Vec<SparseEntry>,

    // Linear, reactive & mutual inductance coefficients & sensitivities
    lin_values: Vec<(LinValue, f64)>,
    n_lin: usize,
    param_lin: Vec<ParamLinEntry>,
    mutual_lin: Vec<HbMutual>,
    mutual_params: Vec<MutualParamDeriv>,

    // Nonlinear inline + templated C12h/C13 evaluation
    nl_nodes: Vec<u32>,
    inputs: Vec<HbInput>,
    nl_prog: HbProgram,
    nl_charge_prog: HbProgram,
    nl_charge_offset: usize,
    nl_n_outs: usize,
    nl_specs: Vec<NlSpec>,
    templated_forward: Option<crate::device_template::TemplatedForward>,
    templated_charge: Option<crate::device_template::HbTemplatedCharge>,
    templated_partials: Option<crate::device_template::TemplatedHbPartials>,
    node_row: Vec<u32>,
    tpl_n_params: usize,
    pt_prog: HbProgram,
    cur_partials: Vec<CurPartial>,
    q_partials: Vec<QPartial>,

    // Static + host waveform + symbolic expression waveform sources
    static_sources: Vec<StaticSource>,
    host_wave_table: Vec<f64>, // `[m_pts * n]` pre-evaluated Dc/Pulse/Sine/Pwl RHS vector
    expr_waves: Vec<ExprWaveSpec>,
    wave_prog: HbProgram,
    wave_in_symbols_len: usize,
    wave_partials: Vec<WavePartialSpec>,
    wave_partial_prog: HbProgram,

    // Parameters & DC OP warm start
    param_names: Vec<String>,
    param_symbols: Vec<SymbolId>,
    n_params: usize,
    dc: Option<NonlinearDcPlan>,
    dc_param_map: Vec<u32>,
    jit_kernel: RealKernel,
    w: usize,
}

impl std::fmt::Debug for ShootingPssPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShootingPssPlan")
            .field("unknowns", &self.n)
            .field("period", &self.cfg.period)
            .field("steps", &self.n_steps)
            .field("breakpoints", &self.breakpoints.len())
            .field("solver", &self.solver)
            .field("params", &self.n_params)
            .finish()
    }
}

fn waveform_rows(
    netlist: &NonlinearNetlist,
    element_index: usize,
) -> Result<Vec<(u32, f64)>, CircuitError> {
    let elements = netlist.net().elements();
    let Some(elem) = elements.get(element_index) else {
        return Err(CircuitError::Shape(format!(
            "waveform attached to missing element {element_index}"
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
            "waveforms are only supported on Vsrc / Isrc elements".into(),
        )),
    }
}

impl ShootingPssPlan {
    /// Compiles a Shooting Periodic Steady State plan for `netlist` and `config`.
    pub fn compile(
        netlist: &NonlinearNetlist,
        config: &ShootingPssConfig,
    ) -> Result<Self, CircuitError> {
        let n = netlist.net().unknowns();
        if n == 0 {
            return Err(CircuitError::Empty);
        }
        if config.max_shooting_iters == 0
            || config.step_max_newton_iters == 0
            || config.gmres_restart == 0
            || config.gmres_max_iters == 0
        {
            return Err(CircuitError::Shape(
                "shooting PSS iteration and GMRES limits must be positive".into(),
            ));
        }
        if !(config.abs_tol_v > 0.0)
            || !(config.rel_tol_v >= 0.0)
            || !(config.step_abs_tol_i > 0.0)
            || !(config.gmres_tol > 0.0)
            || !(config.gmin >= 0.0)
        {
            return Err(CircuitError::Shape(
                "shooting PSS tolerances are invalid".into(),
            ));
        }

        let (breakpoints, time_grid, quad_weights, steps) = build_breakpoint_grid(netlist, config)?;
        let n_steps = steps.len();
        let m_pts = time_grid.len();
        let n_nodes = netlist.nodes() as usize - 1;

        let kernel = hb_kernel(config.simd);
        let w = kernel.width();

        let solver = match config.linear_solver {
            ShootingLinearSolver::Auto => {
                if n <= 24 {
                    ResolvedShootingSolver::DirectMonodromy
                } else {
                    ResolvedShootingSolver::Gmres
                }
            }
            ShootingLinearSolver::DirectMonodromy => ResolvedShootingSolver::DirectMonodromy,
            ShootingLinearSolver::Gmres => ResolvedShootingSolver::Gmres,
        };

        // -- linear + reactive + mutual stamps ------------------------------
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
            let mut no_pattern = |_r: usize, _c: usize| {};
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

        #[derive(Clone, Copy)]
        struct RawLin {
            row: u32,
            col: u32,
            coeff_idx: u32,
            reactive: bool,
        }
        let mut raw_lin: Vec<RawLin> = Vec::new();
        let mut lin_values: Vec<(LinValue, f64)> = Vec::new();
        let mut mutual_lin: Vec<HbMutual> = Vec::new();
        let mut mutual_params: Vec<MutualParamDeriv> = Vec::new();
        let mut has_q = vec![false; n];
        let mut is_dyn_col = vec![false; n];

        let mut push_lin =
            |row: u32, col: u32, value: LinValue, sign: f64, is_reactive: bool| -> u32 {
                let index = lin_values.len() as u32;
                raw_lin.push(RawLin {
                    row,
                    col,
                    coeff_idx: index,
                    reactive: is_reactive,
                });
                lin_values.push((value, sign));
                if is_reactive && (row as usize) < n && (col as usize) < n {
                    has_q[row as usize] = true;
                    is_dyn_col[col as usize] = true;
                }
                index
            };

        for stamp in &linear {
            push_lin(stamp.row, stamp.col, stamp.value, stamp.sign, false);
        }
        for cap in &reactive.caps {
            for &(row, col, sign) in cap.terms.iter().take(cap.n_terms as usize) {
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
            mutual_params.push(MutualParamDeriv {
                branch_a: ba,
                branch_b: bb,
                k: k_val,
                la,
                lb,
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

        let n_lin = lin_values.len();
        let param_lin: Vec<ParamLinEntry> = raw_lin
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
                    Some(ParamLinEntry {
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

        // -- parameters: keep netlist.params() as exact prefix --------------
        let mut param_names = netlist.param_names().to_vec();
        let mut param_symbols = netlist.param_symbols().to_vec();
        let mut param_lookup: HashMap<u32, u32> = param_symbols
            .iter()
            .enumerate()
            .map(|(i, &s)| (s.0, i as u32))
            .collect();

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

        let mut outputs: Vec<ExprId> = Vec::new();
        let mut nl_specs: Vec<NlSpec> = Vec::new();
        let mut deriv_out_idxs: Vec<u32> = Vec::new();
        let mut block_map: HashMap<(u32, u32), (Vec<(u32, f64)>, Vec<(u32, f64)>)> = HashMap::new();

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
            if is_reactive {
                for &(r, _) in &rows {
                    if (r as usize) < n {
                        has_q[r as usize] = true;
                    }
                }
            }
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
                let deriv_index = deriv_out_idxs.len() as u32;
                deriv_out_idxs.push(out_idx);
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
                        let entry = block_map.entry((row, col)).or_default();
                        let tag = (out_idx, row_sign * col_sign);
                        if is_reactive {
                            has_q[row as usize] = true;
                            is_dyn_col[col as usize] = true;
                            entry.1.push(tag);
                        } else {
                            entry.0.push(tag);
                        }
                    }
                }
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

        // -- waveforms: pre-evaluate Host & compile Expr + partials ----------
        let mut host_wave_table = vec![0.0; m_pts * n];
        let mut expr_waves: Vec<ExprWaveSpec> = Vec::new();
        let mut expr_wave_raw: Vec<(ExprId, SymbolId, Vec<(u32, f64)>)> = Vec::new();
        let mut wave_time_sym: Option<SymbolId> = None;

        for &(elem_idx, ref wf) in netlist.waveforms() {
            let rows = waveform_rows(netlist, elem_idx)?;
            match wf {
                Waveform::Expr { expr, time_sym } => {
                    if let Some(prev) = wave_time_sym {
                        if prev != *time_sym {
                            return Err(CircuitError::Unsupported(
                                "shooting PSS supports one shared time symbol across Waveform::Expr sources".into(),
                            ));
                        }
                    } else {
                        wave_time_sym = Some(*time_sym);
                    }
                    for sym in zym_rules::free_symbols(arena, *expr) {
                        if sym == *time_sym {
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
                    expr_wave_raw.push((*expr, *time_sym, rows));
                }
                other => {
                    for (m_idx, &t) in time_grid.iter().enumerate() {
                        let val = other.eval(t);
                        for &(row, sign) in &rows {
                            if (row as usize) < n {
                                host_wave_table[m_idx * n + row as usize] += sign * val;
                            }
                        }
                    }
                }
            }
        }

        // Compile `wave_prog` & `wave_partial_prog` over inputs `[time_sym, param_0 .. param_{P-1}]`
        let mut wave_exprs: Vec<ExprId> = Vec::with_capacity(expr_wave_raw.len());
        let mut wave_part_exprs: Vec<ExprId> = Vec::new();
        let mut wave_partials: Vec<WavePartialSpec> = Vec::new();
        for (expr, _ts, rows) in &expr_wave_raw {
            let out_idx = wave_exprs.len() as u32;
            wave_exprs.push(*expr);
            expr_waves.push(ExprWaveSpec {
                out_idx,
                rows: rows.clone(),
            });
            for (param, raw) in crate::adjoint::param_partials(arena, *expr, &param_symbols) {
                let simp = zym_rules::simplify_fast(arena, raw);
                if simp == ExprId::ZERO {
                    continue;
                }
                let p_out_idx = wave_part_exprs.len() as u32;
                wave_part_exprs.push(simp);
                wave_partials.push(WavePartialSpec {
                    param,
                    out_idx: p_out_idx,
                    rows: rows.clone(),
                });
            }
        }
        let mut wave_in_syms: Vec<SymbolId> = Vec::with_capacity(1 + param_symbols.len());
        if let Some(ts) = wave_time_sym {
            wave_in_syms.push(ts);
        }
        wave_in_syms.extend_from_slice(&param_symbols);
        let wave_in_symbols_len = wave_in_syms.len();
        let wave_prog = if wave_exprs.is_empty() {
            HbProgram::empty()
        } else {
            HbProgram::compile(arena, &wave_exprs, &wave_in_syms, "shooting wave")?
        };
        let wave_partial_prog = if wave_part_exprs.is_empty() {
            HbProgram::empty()
        } else {
            HbProgram::compile(
                arena,
                &wave_part_exprs,
                &wave_in_syms,
                "shooting wave partial",
            )?
        };

        // -- compile nonlinear + charge + partial programmes ----------------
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
                    let global_out = deriv_out_idxs[port.deriv as usize] as usize;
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

        let nl_prog = HbProgram::compile(arena, &device_outputs, &input_symbols, "shooting nl")?;
        let nl_charge_prog =
            HbProgram::compile(arena, &charge_outputs, &input_symbols, "shooting charge")?;
        let nl_n_outs = device_outputs.len() + charge_outputs.len();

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
            HbProgram::compile(arena, &partial_outputs, &input_symbols, "shooting partial")?;

        // -- merged sparse LU pattern (Markowitz ordering handles Vsrc + L + C + K) --
        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
        for stamp in &raw_lin {
            let (r, c) = (stamp.row as usize, stamp.col as usize);
            if r < n && c < n {
                pattern[r].insert(c);
            }
        }
        for u in 0..n_nodes {
            pattern[u].insert(u);
        }
        for &(r, c) in block_map.keys() {
            if (r as usize) < n && (c as usize) < n {
                pattern[r as usize].insert(c as usize);
            }
        }
        if pattern.iter().any(|row| row.is_empty()) {
            return Err(CircuitError::Singular);
        }
        let ordering = markowitz_order(&pattern, n);
        if ordering.row_perm.len() != n || ordering.col_perm.len() != n {
            return Err(CircuitError::Singular);
        }
        let lu_plan = compile_with_ordering(&pattern, &ordering).ok_or(CircuitError::Singular)?;
        let (u_off, u_col, u_slot) = lu_plan.build_u_csr();
        let (l_off, l_op) = lu_plan.build_l_groups();
        let n_slots = lu_plan.n_slots;
        let tables = LuTables {
            plan: lu_plan,
            u_off,
            u_col,
            u_slot,
            l_off,
            l_op,
        };
        let slot_of = tables.slot_of();

        let lin_slots: Vec<ShootingLinSlot> = raw_lin
            .iter()
            .filter_map(|stamp| {
                slot_of
                    .get(&(stamp.row as usize, stamp.col as usize))
                    .map(|&slot| ShootingLinSlot {
                        slot: slot as u32,
                        coeff_idx: stamp.coeff_idx,
                        reactive: stamp.reactive,
                    })
            })
            .collect();
        let gmin_diag_slots: Vec<u32> = (0..n_nodes).map(|u| slot_of[&(u, u)] as u32).collect();

        // Record merged sparse nonzero entries `(r, c, slot)` for C_m and G_m
        let mut c_entry_set: BTreeSet<(u32, u32, u32)> = BTreeSet::new();
        let mut g_entry_set: BTreeSet<(u32, u32, u32)> = BTreeSet::new();
        for ls in &lin_slots {
            let (r, c) = raw_lin
                .iter()
                .find(|s| s.coeff_idx == ls.coeff_idx)
                .map(|s| (s.row, s.col))
                .unwrap();
            if ls.reactive {
                c_entry_set.insert((r, c, ls.slot));
            } else {
                g_entry_set.insert((r, c, ls.slot));
            }
        }
        for u in 0..n_nodes {
            g_entry_set.insert((u as u32, u as u32, gmin_diag_slots[u]));
        }
        let mut nl_slots: Vec<ShootingNlSlot> = Vec::with_capacity(block_map.len());
        for ((r, c), (cur_t, q_t)) in block_map {
            let Some(&slot) = slot_of.get(&(r as usize, c as usize)) else {
                continue;
            };
            if !cur_t.is_empty() {
                g_entry_set.insert((r, c, slot as u32));
            }
            if !q_t.is_empty() {
                c_entry_set.insert((r, c, slot as u32));
            }
            nl_slots.push(ShootingNlSlot {
                slot: slot as u32,
                cur_targets: cur_t,
                q_targets: q_t,
            });
        }
        let c_entries: Vec<SparseEntry> = c_entry_set
            .into_iter()
            .map(|(row, col, slot)| SparseEntry { row, col, slot })
            .collect();
        let g_entries: Vec<SparseEntry> = g_entry_set
            .into_iter()
            .map(|(row, col, slot)| SparseEntry { row, col, slot })
            .collect();

        let dyn_cols: Vec<usize> = (0..n).filter(|&j| is_dyn_col[j]).collect();

        let static_sources: Vec<StaticSource> = rhs_stamps
            .iter()
            .map(|stamp| StaticSource {
                row: stamp.row,
                value: stamp.value,
                sign: stamp.sign,
            })
            .collect();

        // -- optional DC OP warm start ---------------------------------------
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
            plan_id: NEXT_SHOOTING_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            cfg: config.clone(),
            solver,
            n,
            n_nodes,
            n_steps,
            m_pts,
            breakpoints,
            time_grid,
            quad_weights,
            steps,
            has_q,
            dyn_cols,
            tables,
            n_slots,
            lin_slots,
            nl_slots,
            c_entries,
            g_entries,
            lin_values,
            n_lin,
            param_lin,
            mutual_lin,
            mutual_params,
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
            tpl_n_params: netlist.param_count(),
            pt_prog,
            cur_partials,
            q_partials,
            static_sources,
            host_wave_table,
            expr_waves,
            wave_prog,
            wave_in_symbols_len,
            wave_partials,
            wave_partial_prog,
            param_names,
            param_symbols,
            n_params,
            dc,
            dc_param_map,
            jit_kernel: kernel,
            w,
        })
    }

    pub fn unknowns(&self) -> usize {
        self.n
    }

    pub fn num_steps(&self) -> usize {
        self.n_steps
    }

    pub fn num_points(&self) -> usize {
        self.m_pts
    }

    pub fn traj_len(&self) -> usize {
        self.m_pts * self.n
    }

    pub fn period(&self) -> f64 {
        self.cfg.period
    }

    pub fn num_params(&self) -> usize {
        self.n_params
    }

    pub fn param_names(&self) -> &[String] {
        &self.param_names
    }

    pub fn param_symbols(&self) -> &[SymbolId] {
        &self.param_symbols
    }

    pub fn breakpoints(&self) -> &[f64] {
        &self.breakpoints
    }

    pub fn time_grid(&self) -> &[f64] {
        &self.time_grid
    }

    pub fn quad_weights(&self) -> &[f64] {
        &self.quad_weights
    }

    pub fn is_matrix_free(&self) -> bool {
        self.solver == ResolvedShootingSolver::Gmres
    }

    pub fn config(&self) -> &ShootingPssConfig {
        &self.cfg
    }

    /// Compiled JIT operation counts `(cur_ssa, chg_ssa, partial_ssa)` (plus templated check).
    pub fn jit_op_counts(&self) -> (usize, usize, usize) {
        (
            self.nl_prog.op_count(),
            self.nl_charge_prog.op_count(),
            self.pt_prog.op_count(),
        )
    }
}

// ----------------------------------------------------------------------
// Worker Buffer Ensuring & Step Evaluation Helpers
// ----------------------------------------------------------------------

impl ShootingPssPlan {
    fn ensure_worker(&self, wk: &mut ShootingWorker) {
        let n = self.n;
        let m_pts = self.m_pts;
        let s = self.n_slots;
        let w = self.w;
        let traj = m_pts * n;

        let zero_fill = |v: &mut Vec<f64>, len: usize| {
            if v.len() < len {
                v.resize(len, 0.0);
            }
        };

        zero_fill(&mut wk.lin_vals, self.n_lin);
        zero_fill(&mut wk.static_rhs, n);
        zero_fill(&mut wk.step_lu_vals, m_pts * s);
        zero_fill(&mut wk.step_lu_inv, m_pts * n);
        zero_fill(&mut wk.step_c_vals, m_pts * s);
        zero_fill(&mut wk.step_g_vals, m_pts * s);

        zero_fill(&mut wk.x_cur, n);
        zero_fill(&mut wk.x_cand, n);
        zero_fill(&mut wk.x0_cur, n);
        zero_fill(&mut wk.x0_cand, n);
        zero_fill(&mut wk.dx0, n);
        zero_fill(&mut wk.res_per, n);
        zero_fill(&mut wk.res_cand, n);
        zero_fill(&mut wk.step_rhs, n);
        zero_fill(&mut wk.step_dx, n);
        zero_fill(&mut wk.lu_tmp, n);
        zero_fill(&mut wk.q_cur, n);
        zero_fill(&mut wk.q_prev, n);
        zero_fill(&mut wk.q_prev2, n);
        zero_fill(&mut wk.q_cand, n);
        zero_fill(&mut wk.g_prev, n);
        zero_fill(&mut wk.g_cur, n);
        zero_fill(&mut wk.g_cand, n);
        zero_fill(&mut wk.step_b_rhs, n);
        zero_fill(&mut wk.step_b_prev, n);

        zero_fill(&mut wk.x_traj, traj);
        zero_fill(&mut wk.x_traj_cand, traj);
        zero_fill(&mut wk.q_traj, traj);
        zero_fill(&mut wk.g_traj, traj);

        // Allocate `AlignedBuf` large enough for both single-step `m=1, w=1` and
        // batched `m_pts` contraction (`w = self.w`)!
        let max_vw = m_pts.max(w);
        wk.vt.ensure(self.nl_nodes.len().max(1) * max_vw);
        wk.tout.ensure(self.nl_n_outs.max(1) * max_vw);
        wk.jit_vars.ensure(self.inputs.len().max(1) * max_vw);
        wk.jit_outs.ensure(self.nl_n_outs.max(1) * max_vw);
        wk.params_pad.ensure(self.n_params.max(1) * w);

        wk.var_ptrs.resize(self.inputs.len(), std::ptr::null());
        wk.dev_out_ptrs
            .resize(self.nl_prog.n_outs(), std::ptr::null_mut());
        wk.q_out_ptrs
            .resize(self.nl_charge_prog.n_outs(), std::ptr::null_mut());

        // Waveforms
        let w_in = self.wave_in_symbols_len.max(1);
        zero_fill(&mut wk.wave_vars, w_in);
        zero_fill(&mut wk.wave_outs, self.wave_prog.n_outs().max(1));
        wk.wave_var_ptrs
            .resize(self.wave_in_symbols_len, std::ptr::null());
        wk.wave_out_ptrs
            .resize(self.wave_prog.n_outs(), std::ptr::null_mut());
        zero_fill(&mut wk.wave_b_table, traj);
        wk.wave_pt_vars.ensure(w_in * max_vw);
        wk.wave_pt_outs
            .ensure(self.wave_partial_prog.n_outs().max(1) * max_vw);
        wk.wave_pt_var_ptrs
            .resize(self.wave_in_symbols_len, std::ptr::null());
        wk.wave_pt_out_ptrs
            .resize(self.wave_partial_prog.n_outs(), std::ptr::null_mut());

        // Tangent / reverse / adjoint
        zero_fill(&mut wk.tan_dx_prev, n);
        zero_fill(&mut wk.tan_dx_prev2, n);
        zero_fill(&mut wk.tan_dx_cur, n);
        zero_fill(&mut wk.tan_rhs, n);
        zero_fill(&mut wk.tan_out, n);
        zero_fill(&mut wk.rev_lam_cur, n);
        zero_fill(&mut wk.rev_lam_next, n);
        zero_fill(&mut wk.rev_lam_next2, n);
        zero_fill(&mut wk.rev_rhs, n);
        zero_fill(&mut wk.rev_mask_lam, n);
        zero_fill(&mut wk.rev_beta, n);
        zero_fill(&mut wk.rev_gamma, n);
        zero_fill(&mut wk.beta_traj, traj);
        zero_fill(&mut wk.gamma_traj, traj);
        zero_fill(&mut wk.w_nl, self.nl_specs.len().max(1) * m_pts);

        wk.pt_vars.ensure(self.inputs.len().max(1) * max_vw);
        wk.pt_outs.ensure(self.pt_prog.n_outs().max(1) * max_vw);
        wk.pt_var_ptrs.resize(self.inputs.len(), std::ptr::null());
        wk.pt_out_ptrs
            .resize(self.pt_prog.n_outs(), std::ptr::null_mut());

        zero_fill(&mut wk.grad_open, self.n_params.max(1));
        zero_fill(&mut wk.grad_total, self.n_params.max(1));
        zero_fill(&mut wk.g_x0_open, n);
        zero_fill(&mut wk.lam_per, n);

        // Monodromy + Floquet
        zero_fill(&mut wk.psi_t, n * n);
        zero_fill(&mut wk.mono_lu, n * n);
        if wk.mono_piv.len() < n {
            wk.mono_piv.resize(n, 0);
        }
        zero_fill(&mut wk.mono_col, n);
        zero_fill(&mut wk.mono_tmp, n);
        let d = self.dyn_cols.len().max(1);
        zero_fill(&mut wk.floquet_mat, d * d);
        zero_fill(&mut wk.floquet_hv, d);

        // GMRES
        let restart = self.cfg.gmres_restart.max(1);
        zero_fill(&mut wk.gm_v, (restart + 1) * n);
        zero_fill(&mut wk.gm_h, (restart + 1) * restart);
        zero_fill(&mut wk.gm_cs, restart);
        zero_fill(&mut wk.gm_sn, restart);
        zero_fill(&mut wk.gm_g, restart + 1);
        zero_fill(&mut wk.gm_y, restart);
        zero_fill(&mut wk.gm_w, n);
        zero_fill(&mut wk.gm_r, n);
        zero_fill(&mut wk.gm_e1, n);

        // DC + sweep scratch
        if let Some(dc) = &self.dc {
            zero_fill(&mut wk.dc_corner, dc.param_symbols().len().max(1));
            zero_fill(&mut wk.dc_x, n);
        }
        zero_fill(&mut wk.sweep_x0, n);
        zero_fill(&mut wk.zero_traj, traj);
        zero_fill(&mut wk.cached_params, self.n_params.max(1));
        zero_fill(&mut wk.cached_x0, n);
    }

    fn resolve_corner_static(&self, params: &[f64], wk: &mut ShootingWorker) {
        for (i, &(val, sign)) in self.lin_values.iter().enumerate() {
            wk.lin_vals[i] = sign * resolve_lin(val, params);
        }
        for m in &self.mutual_lin {
            let kv = resolve_lin(m.k, params);
            let lav = resolve_lin(m.la, params).max(0.0);
            let lbv = resolve_lin(m.lb, params).max(0.0);
            let mv = kv * (lav * lbv).sqrt();
            wk.lin_vals[m.coeff_ab as usize] = -mv;
            wk.lin_vals[m.coeff_ba as usize] = -mv;
        }
        wk.static_rhs[..self.n].fill(0.0);
        for s in &self.static_sources {
            let v = match s.value {
                RhsValue::Static(v) => v,
                RhsValue::Param(idx) => params[idx as usize],
            };
            if (s.row as usize) < self.n {
                wk.static_rhs[s.row as usize] += s.sign * v;
            }
        }
        // Populate `params_pad` for single-corner (`lane = 0`) and SIMD VJP contraction.
        let pad = wk.params_pad.as_mut_slice();
        if self.n_params > 0 {
            for lane in 0..self.w {
                pad[lane * self.n_params..][..self.n_params]
                    .copy_from_slice(&params[..self.n_params]);
            }
        }
        // Pre-evaluate Expression waveforms over `0..=n_steps` for this corner once!
        if !self.expr_waves.is_empty() {
            let wb = &mut wk.wave_b_table[..self.m_pts * self.n];
            wb.fill(0.0);
            for (i, &val) in params[..self.n_params].iter().enumerate() {
                wk.wave_vars[1 + i] = val;
            }
            for i in 0..self.wave_in_symbols_len {
                wk.wave_var_ptrs[i] = unsafe { wk.wave_vars.as_ptr().add(i) };
            }
            for o in 0..self.wave_prog.n_outs() {
                wk.wave_out_ptrs[o] = unsafe { wk.wave_outs.as_mut_ptr().add(o) };
            }
            for (step_idx, &t) in self.time_grid.iter().enumerate() {
                wk.wave_vars[0] = t;
                let _ =
                    self.wave_prog
                        .run(RealKernel::Scalar, &wk.wave_var_ptrs, &wk.wave_out_ptrs, 1);
                for ew in &self.expr_waves {
                    let v = wk.wave_outs[ew.out_idx as usize];
                    for &(row, sign) in &ew.rows {
                        if (row as usize) < self.n {
                            wb[step_idx * self.n + row as usize] += sign * v;
                        }
                    }
                }
            }
        }
    }

    fn eval_single_point(
        &self,
        params: &[f64],
        x: &[f64],
        step_idx: usize,
        g_out: &mut [f64],
        q_out: &mut [f64],
        c_vals_out: &mut [f64],
        g_vals_out: &mut [f64],
        tout_buf: &mut [f64],
        vt_buf: &mut [f64],
        jit_vars: &mut [f64],
        jit_outs: &mut [f64],
        var_ptrs: &mut [*const f64],
        dev_out_ptrs: &mut [*mut f64],
        q_out_ptrs: &mut [*mut f64],
        lin_vals: &[f64],
        static_rhs: &[f64],
        wave_b_table: &[f64],
        gmin: f64,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        g_out[..n].fill(0.0);
        q_out[..n].fill(0.0);
        c_vals_out[..self.n_slots].fill(0.0);
        g_vals_out[..self.n_slots].fill(0.0);

        // 1. Linear & reactive matrix-vector + slot values
        for entry in &self.lin_slots {
            let v = lin_vals[entry.coeff_idx as usize];
            if entry.reactive {
                c_vals_out[entry.slot as usize] += v;
            } else {
                g_vals_out[entry.slot as usize] += v;
            }
        }
        // Accumulate M_lin * x into q_out and G_lin * x into g_out
        for ce in &self.c_entries {
            let v = c_vals_out[ce.slot as usize];
            if v != 0.0 {
                q_out[ce.row as usize] += v * x[ce.col as usize];
            }
        }
        for ge in &self.g_entries {
            let v = g_vals_out[ge.slot as usize];
            if v != 0.0 {
                g_out[ge.row as usize] += v * x[ge.col as usize];
            }
        }
        let _ = gmin;

        // Subtract RHS sources `b(t_m) = static_rhs + host_wave_table[step_idx] + expr_wave[step_idx]`
        let base = step_idx * n;
        for i in 0..n {
            let mut b = static_rhs[i] + self.host_wave_table[base + i];
            if !self.expr_waves.is_empty() {
                b += wave_b_table[base + i];
            }
            g_out[i] -= b;
        }

        // 2. Nonlinear inline & templated device current / charge / Jacobians
        if self.nl_n_outs > 0 {
            for (r, &unk) in self.nl_nodes.iter().enumerate() {
                vt_buf[r] = x[unk as usize];
            }
            for (i, inp) in self.inputs.iter().enumerate() {
                jit_vars[i] = match *inp {
                    HbInput::Node(r) => vt_buf[r as usize],
                    HbInput::Param(p) => params[p as usize],
                    HbInput::Time => 0.0,
                };
                var_ptrs[i] = unsafe { jit_vars.as_ptr().add(i) };
            }
            if self.nl_prog.n_outs() > 0 {
                for k in 0..self.nl_prog.n_outs() {
                    dev_out_ptrs[k] = unsafe { tout_buf.as_mut_ptr().add(k) };
                }
                let _ = jit_outs;
                self.nl_prog
                    .run(RealKernel::Scalar, var_ptrs, dev_out_ptrs, 1)?;
            }
            if self.nl_charge_prog.n_outs() > 0 {
                let off = self.nl_charge_offset;
                for k in 0..self.nl_charge_prog.n_outs() {
                    q_out_ptrs[k] = unsafe { tout_buf.as_mut_ptr().add(off + k) };
                }
                self.nl_charge_prog
                    .run(RealKernel::Scalar, var_ptrs, q_out_ptrs, 1)?;
            }
            if self.templated_forward.is_some() || self.templated_charge.is_some() {
                HB_TPL_FWD.with(|cell| -> Result<(), CircuitError> {
                    let mut scratch = cell.borrow_mut();
                    let tout_s = &mut tout_buf[..self.nl_n_outs];
                    if let Some(tpl) = &self.templated_forward {
                        crate::device_template::eval_forward_rows_sampled_simd(
                            tpl,
                            self.jit_kernel,
                            &self.node_row,
                            &vt_buf[..self.nl_nodes.len()],
                            1,
                            1,
                            0,
                            &params[..self.tpl_n_params],
                            self.tpl_n_params,
                            &mut scratch,
                            tout_s,
                        )?;
                    }
                    if let Some(tpl_q) = &self.templated_charge {
                        crate::device_template::eval_hb_charge_rows_sampled_simd(
                            tpl_q,
                            self.jit_kernel,
                            &self.node_row,
                            &vt_buf[..self.nl_nodes.len()],
                            1,
                            1,
                            0,
                            &params[..self.tpl_n_params],
                            self.tpl_n_params,
                            &mut scratch,
                            tout_s,
                        )?;
                    }
                    Ok(())
                })?;
            }

            // Scatter i_nl / q_nl into g_out / q_out and dI/dx / dQ/dx into g_vals_out / c_vals_out
            for spec in &self.nl_specs {
                let val = tout_buf[spec.value_out as usize];
                let dst = if spec.reactive {
                    &mut *q_out
                } else {
                    &mut *g_out
                };
                for &(row, sign) in &spec.rows {
                    if (row as usize) < n {
                        dst[row as usize] += sign * val;
                    }
                }
            }
            for nl in &self.nl_slots {
                let slot = nl.slot as usize;
                let mut gs = 0.0;
                for &(out_idx, sign) in &nl.cur_targets {
                    gs += sign * tout_buf[out_idx as usize];
                }
                if gs != 0.0 {
                    g_vals_out[slot] += gs;
                }
                let mut cs = 0.0;
                for &(out_idx, sign) in &nl.q_targets {
                    cs += sign * tout_buf[out_idx as usize];
                }
                if cs != 0.0 {
                    c_vals_out[slot] += cs;
                }
            }
        }
        Ok(())
    }

    /// Evaluates one point using worker scratch buffers (`x_src`: `0 => x_traj[..n]`, `1 => x_cur[..n]`, `2 => x_cand[..n]`).
    fn eval_step_state(
        &self,
        params: &[f64],
        x_src: u8,
        step_idx: usize,
        g_out_mode: u8, // 0 => g_cur, 1 => g_cand, 2 => g_prev
        q_out_mode: u8, // 0 => q_cur, 1 => q_cand, 2 => q_prev
        store_matrices_at_step: bool,
        wk: &mut ShootingWorker,
    ) -> Result<(), CircuitError> {
        let s = self.n_slots;
        let n = self.n;
        let x_slice: &[f64] = match x_src {
            0 => &wk.x_traj[..n],
            1 => &wk.x_cur[..n],
            _ => &wk.x_cand[..n],
        };
        let g_slice: &mut [f64] = match g_out_mode {
            0 => &mut wk.g_cur[..n],
            1 => &mut wk.g_cand[..n],
            _ => &mut wk.g_prev[..n],
        };
        let q_slice: &mut [f64] = match q_out_mode {
            0 => &mut wk.q_cur[..n],
            1 => &mut wk.q_cand[..n],
            _ => &mut wk.q_prev[..n],
        };
        let (c_slice, gs_slice): (&mut [f64], &mut [f64]) = if store_matrices_at_step {
            (
                &mut wk.step_c_vals[step_idx * s..(step_idx + 1) * s],
                &mut wk.step_g_vals[step_idx * s..(step_idx + 1) * s],
            )
        } else {
            (&mut wk.step_c_vals[..s], &mut wk.step_g_vals[..s])
        };
        self.eval_single_point(
            params,
            x_slice,
            step_idx,
            g_slice,
            q_slice,
            c_slice,
            gs_slice,
            wk.tout.as_mut_slice(),
            wk.vt.as_mut_slice(),
            wk.jit_vars.as_mut_slice(),
            wk.jit_outs.as_mut_slice(),
            &mut wk.var_ptrs,
            &mut wk.dev_out_ptrs,
            &mut wk.q_out_ptrs,
            &wk.lin_vals,
            &wk.static_rhs,
            &wk.wave_b_table,
            self.cfg.gmin,
        )
    }
}

// Re-export helpers for sparse matvecs on `C_m` and `G_m`
impl ShootingPssPlan {
    #[inline]
    fn spmv_add(entries: &[SparseEntry], mat: &[f64], alpha: f64, x: &[f64], y: &mut [f64]) {
        for e in entries {
            let v = mat[e.slot as usize];
            if v != 0.0 {
                y[e.row as usize] += alpha * v * x[e.col as usize];
            }
        }
    }

    #[inline]
    fn spmv_transpose_add(
        entries: &[SparseEntry],
        mat: &[f64],
        alpha: f64,
        x: &[f64],
        y: &mut [f64],
    ) {
        for e in entries {
            let v = mat[e.slot as usize];
            if v != 0.0 {
                y[e.col as usize] += alpha * v * x[e.row as usize];
            }
        }
    }

    /// Computes initial warm-start state `x0` into `wk.x0_cur` via DC OP (if enabled) + `pre_shoot_cycles`.
    fn initialize_x0(
        &self,
        params: &[f64],
        pre_cycles: usize,
        wk: &mut ShootingWorker,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        wk.x0_cur[..n].fill(0.0);
        if let Some(dc) = &self.dc {
            for (i, &src_idx) in self.dc_param_map.iter().enumerate() {
                wk.dc_corner[i] = params[src_idx as usize];
            }
            wk.dc_conv[0] = false;
            let dc_cfg = DcSolveConfig {
                max_iters: 100,
                dv_max_v: 5.0,
                enable_continuation: false,
                ..DcSolveConfig::default()
            };
            if dc
                .solve_batch_into_with_status_serial(
                    &wk.dc_corner[..dc.param_symbols().len()],
                    1,
                    None,
                    &mut wk.dc_x[..n],
                    &mut wk.dc_iters,
                    &mut wk.dc_res,
                    &mut wk.dc_conv,
                    &dc_cfg,
                    SimdMode::Off,
                )
                .is_ok()
                && wk.dc_conv[0]
                && wk.dc_x[..n].iter().all(|v| v.is_finite())
            {
                wk.x0_cur[..n].copy_from_slice(&wk.dc_x[..n]);
            }
        }
        // Run brief pre-shoot transient cycles cleanly into `wk.x0_cur`
        for _ in 0..pre_cycles {
            wk.x_cur[..n].copy_from_slice(&wk.x0_cur[..n]);
            let ok = self.integrate_period(params, false, wk)?;
            if !ok {
                break;
            }
            wk.x0_cur[..n].copy_from_slice(&wk.x_traj[self.n_steps * n..self.m_pts * n]);
        }
        Ok(())
    }

    /// Integrates one full period `[0, T]` starting from `wk.x_cur[..n]` (`= x0`),
    /// writing trajectory `wk.x_traj` (`0..=M`).
    ///
    /// When `cache_step_lu` is true, caches converged step LU factors (`step_lu_vals[1..=M]`,
    /// `step_lu_inv[1..=M]`) and `C_m, G_m` (`0..=M`) for exact zero-factorization tangent & adjoint sweeps!
    fn integrate_period(
        &self,
        params: &[f64],
        cache_step_lu: bool,
        wk: &mut ShootingWorker,
    ) -> Result<bool, CircuitError> {
        let n = self.n;
        let s = self.n_slots;

        // Record `x_0` and evaluate `(g_0, q_0, C_0, G_0)` directly into slot 0!
        wk.x_traj[..n].copy_from_slice(&wk.x_cur[..n]);
        self.eval_step_state(params, 0, 0, 2, 2, cache_step_lu, wk)?;
        wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
        if cache_step_lu {
            wk.q_traj[..n].copy_from_slice(&wk.q_prev[..n]);
            wk.g_traj[..n].copy_from_slice(&wk.g_prev[..n]);
        }

        // Notice during `integrate_period(..., cache_step_lu = false)`, slot `0` in `step_c_vals`/`step_g_vals`
        // is overwritten by `eval_step_state(..., false)` inside Newton iterations!
        // When `cache_step_lu = true`, each step `m = 1..=M` uses its OWN slot `m * s` during Newton
        // and finalizes converged `(LU_m, C_m, G_m)` cleanly into `step_lu_vals[m]`, `step_c_vals[m]`, `step_g_vals[m]`!
        let max_it = self.cfg.step_max_newton_iters;
        let step_tol_i = self.cfg.step_abs_tol_i;
        let base_tol_v = (self.cfg.abs_tol_v * 0.1).max(1e-13);
        let base_rel_v = (self.cfg.rel_tol_v * 0.1).max(1e-13);

        for m in 1..=self.n_steps {
            let st = self.steps[m - 1];
            let slot_idx = if cache_step_lu { m } else { 0 };

            // Assemble history contribution independent of `x_m` into `step_b_rhs`:
            //   `hist_const = D*(a1*q_{m-1} + a2*q_{m-2} + trap ? g_{m-1} : 0)`
            for i in 0..n {
                if self.has_q[i] {
                    let mut h = st.a1 * wk.q_prev[i] + st.a2 * wk.q_prev2[i];
                    if st.kind == StepKind::Trap {
                        h += wk.g_prev[i];
                    }
                    wk.step_b_rhs[i] = h;
                } else {
                    wk.step_b_rhs[i] = 0.0;
                }
            }

            // Inner Newton starting from `x_{m-1}` (currently in `wk.x_cur`)
            let mut converged = false;
            let mut eval_needed = true;
            for iter in 0..max_it {
                if eval_needed {
                    self.eval_step_state(
                        params,
                        1,
                        m,
                        0, // -> g_cur
                        0, // -> q_cur
                        cache_step_lu,
                        wk,
                    )?;
                }
                let mut max_i = 0.0f64;
                let mut res_norm2 = 0.0f64;
                for i in 0..n {
                    let r = if self.has_q[i] {
                        st.a0 * wk.q_cur[i] + wk.step_b_rhs[i] + wk.g_cur[i]
                    } else {
                        wk.g_cur[i]
                    };
                    if !r.is_finite() {
                        return Ok(false);
                    }
                    max_i = max_i.max(r.abs());
                    res_norm2 += r * r;
                    wk.step_rhs[i] = -r;
                }
                if iter > 0 && max_i <= step_tol_i {
                    converged = true;
                    break;
                }

                // Assemble `J_m = a0 * D * C_cur + G_cur` and factor in `step_lu_vals[slot_idx]`
                let c_slice = &wk.step_c_vals[slot_idx * s..(slot_idx + 1) * s];
                let g_slice = &wk.step_g_vals[slot_idx * s..(slot_idx + 1) * s];
                let lu_slice = &mut wk.step_lu_vals[slot_idx * s..(slot_idx + 1) * s];
                for i in 0..s {
                    lu_slice[i] = g_slice[i];
                }
                // Only dynamic rows (`has_q[row]`) carry `a0 * C_cur`!
                for ce in &self.c_entries {
                    if self.has_q[ce.row as usize] {
                        lu_slice[ce.slot as usize] += st.a0 * c_slice[ce.slot as usize];
                    }
                }
                let inv_slice = &mut wk.step_lu_inv[slot_idx * n..(slot_idx + 1) * n];
                if !self.tables.plan.factor_f64_into(lu_slice, inv_slice) {
                    return Ok(false);
                }
                self.tables.plan.solve_factored_f64_into(
                    lu_slice,
                    inv_slice,
                    &wk.step_rhs[..n],
                    &mut wk.step_dx[..n],
                    &mut wk.lu_tmp[..n],
                );
                let mut max_dx_node = 0.0f64;
                let mut max_dx_all = 0.0f64;
                for i in 0..self.n_nodes {
                    let v = wk.step_dx[i];
                    if !v.is_finite() {
                        return Ok(false);
                    }
                    max_dx_node = max_dx_node.max(v.abs());
                    max_dx_all = max_dx_all.max(v.abs());
                }
                for i in self.n_nodes..n {
                    let v = wk.step_dx[i];
                    if !v.is_finite() {
                        return Ok(false);
                    }
                    max_dx_all = max_dx_all.max(v.abs());
                }
                let x_scale = wk.x_cur[..n].iter().map(|v| v.abs()).fold(1.0f64, f64::max);
                let step_tol_v = base_tol_v + base_rel_v * x_scale;

                let mut alpha = if max_dx_node > 8.0 {
                    8.0 / max_dx_node
                } else {
                    1.0
                };

                // Backtracking line search guarding exponential diode / MOS transitions
                let mut accepted = false;
                for _ls in 0..16 {
                    for i in 0..n {
                        wk.x_cand[i] = wk.x_cur[i] + alpha * wk.step_dx[i];
                    }
                    self.eval_step_state(
                        params,
                        2,
                        m,
                        1, // -> g_cand
                        1, // -> q_cand
                        cache_step_lu,
                        wk,
                    )?;
                    let mut cand_norm2 = 0.0f64;
                    let mut cand_max_i = 0.0f64;
                    let mut all_fin = true;
                    for i in 0..n {
                        let r = if self.has_q[i] {
                            st.a0 * wk.q_cand[i] + wk.step_b_rhs[i] + wk.g_cand[i]
                        } else {
                            wk.g_cand[i]
                        };
                        if !r.is_finite() {
                            all_fin = false;
                            break;
                        }
                        cand_max_i = cand_max_i.max(r.abs());
                        cand_norm2 += r * r;
                    }
                    if all_fin
                        && cand_max_i < 1.0e15
                        && cand_norm2.is_finite()
                        && (cand_norm2 <= res_norm2 * (1.0 - 1e-6 * alpha)
                            || cand_max_i <= step_tol_i
                            || alpha <= 0.0625)
                    {
                        wk.x_cur[..n].copy_from_slice(&wk.x_cand[..n]);
                        wk.g_cur[..n].copy_from_slice(&wk.g_cand[..n]);
                        wk.q_cur[..n].copy_from_slice(&wk.q_cand[..n]);
                        accepted = true;
                        eval_needed = false; // matrix/state for x_cand already evaluated into slot_idx!
                        if cand_max_i <= step_tol_i && alpha * max_dx_all <= step_tol_v {
                            converged = true;
                        }
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    return Ok(false);
                }
                if converged {
                    break;
                }
                if max_dx_all <= step_tol_v && max_i <= step_tol_i * 100.0 {
                    converged = true;
                    break;
                }
            }
            if !converged {
                return Ok(false);
            }

            // Re-evaluate & factor cleanly at the final converged `x_m` when caching for tangent/adjoint
            if cache_step_lu {
                self.eval_step_state(params, 1, m, 0, 0, true, wk)?;
                let c_slice = &wk.step_c_vals[m * s..(m + 1) * s];
                let g_slice = &wk.step_g_vals[m * s..(m + 1) * s];
                let lu_slice = &mut wk.step_lu_vals[m * s..(m + 1) * s];
                for i in 0..s {
                    lu_slice[i] = g_slice[i];
                }
                for ce in &self.c_entries {
                    if self.has_q[ce.row as usize] {
                        lu_slice[ce.slot as usize] += st.a0 * c_slice[ce.slot as usize];
                    }
                }
                let inv_slice = &mut wk.step_lu_inv[m * n..(m + 1) * n];
                if !self.tables.plan.factor_f64_into(lu_slice, inv_slice) {
                    return Ok(false);
                }
                wk.q_traj[m * n..(m + 1) * n].copy_from_slice(&wk.q_cur[..n]);
                wk.g_traj[m * n..(m + 1) * n].copy_from_slice(&wk.g_cur[..n]);
            }

            // Store converged `x_m` and shift `(q_prev2 <- q_prev <- q_cur, g_prev <- g_cur)`
            wk.x_traj[m * n..(m + 1) * n].copy_from_slice(&wk.x_cur[..n]);
            wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
            wk.q_prev[..n].copy_from_slice(&wk.q_cur[..n]);
            wk.g_prev[..n].copy_from_slice(&wk.g_cur[..n]);
        }

        Ok(true)
    }

    /// Zero-extra-factorization exact tangent propagation `out = Psi_T * v` reusing cached
    /// per-step LU factors `wk.step_lu_vals` and `wk.step_c_vals`, `wk.step_g_vals`.
    fn propagate_tangent(&self, v: &[f64], out: &mut [f64], wk: &mut ShootingWorker) {
        let n = self.n;
        let s = self.n_slots;
        wk.tan_dx_prev2[..n].fill(0.0);
        wk.tan_dx_prev[..n].copy_from_slice(&v[..n]);

        for m in 1..=self.n_steps {
            let st = self.steps[m - 1];
            wk.tan_rhs[..n].fill(0.0);
            let c_prev = &wk.step_c_vals[(m - 1) * s..m * s];
            Self::spmv_add(
                &self.c_entries,
                c_prev,
                -st.a1,
                &wk.tan_dx_prev[..n],
                &mut wk.tan_rhs[..n],
            );
            if st.a2 != 0.0 && m >= 2 {
                let c_prev2 = &wk.step_c_vals[(m - 2) * s..(m - 1) * s];
                Self::spmv_add(
                    &self.c_entries,
                    c_prev2,
                    -st.a2,
                    &wk.tan_dx_prev2[..n],
                    &mut wk.tan_rhs[..n],
                );
            }
            if st.kind == StepKind::Trap {
                let g_prev = &wk.step_g_vals[(m - 1) * s..m * s];
                Self::spmv_add(
                    &self.g_entries,
                    g_prev,
                    -1.0,
                    &wk.tan_dx_prev[..n],
                    &mut wk.tan_rhs[..n],
                );
            }
            // Enforce row mask `D`: non-dynamic rows (`!has_q[i]`) have zero dependence on previous steps!
            for i in 0..n {
                if !self.has_q[i] {
                    wk.tan_rhs[i] = 0.0;
                }
            }

            let lu = &wk.step_lu_vals[m * s..(m + 1) * s];
            let inv = &wk.step_lu_inv[m * n..(m + 1) * n];
            self.tables.plan.solve_factored_f64_into(
                lu,
                inv,
                &wk.tan_rhs[..n],
                &mut wk.tan_dx_cur[..n],
                &mut wk.lu_tmp[..n],
            );
            wk.tan_dx_prev2[..n].copy_from_slice(&wk.tan_dx_prev[..n]);
            wk.tan_dx_prev[..n].copy_from_slice(&wk.tan_dx_cur[..n]);
        }

        out[..n].copy_from_slice(&wk.tan_dx_prev[..n]);
    }

    /// Assembles exact `Psi_T` (exploiting zero algebraic columns when `steps[0].kind != Trap`),
    /// forms `A = Psi_T - I`, and dense-LU factors `A` into `wk.mono_lu`, `wk.mono_piv`.
    fn assemble_and_factor_monodromy(&self, wk: &mut ShootingWorker) -> bool {
        let n = self.n;
        wk.psi_t[..n * n].fill(0.0);

        let all_cols = self.steps[0].kind == StepKind::Trap;
        if all_cols {
            for j in 0..n {
                wk.mono_col[..n].fill(0.0);
                wk.mono_col[j] = 1.0;
                let col_buf = std::mem::take(&mut wk.mono_col);
                let mut out_buf = std::mem::take(&mut wk.tan_out);
                self.propagate_tangent(&col_buf[..n], &mut out_buf[..n], wk);
                wk.mono_col = col_buf;
                wk.tan_out = out_buf;
                for i in 0..n {
                    wk.psi_t[i * n + j] = wk.tan_out[i];
                }
            }
        } else {
            for idx in 0..self.dyn_cols.len() {
                let j = self.dyn_cols[idx];
                wk.mono_col[..n].fill(0.0);
                wk.mono_col[j] = 1.0;
                let col_buf = std::mem::take(&mut wk.mono_col);
                let mut out_buf = std::mem::take(&mut wk.tan_out);
                self.propagate_tangent(&col_buf[..n], &mut out_buf[..n], wk);
                wk.mono_col = col_buf;
                wk.tan_out = out_buf;
                for i in 0..n {
                    wk.psi_t[i * n + j] = wk.tan_out[i];
                }
            }
        }

        wk.mono_lu[..n * n].copy_from_slice(&wk.psi_t[..n * n]);
        for i in 0..n {
            wk.mono_lu[i * n + i] -= 1.0;
        }
        let ok = dense_lu_factor(n, &mut wk.mono_lu[..n * n], &mut wk.mono_piv[..n]);
        wk.cached_has_mono_lu = ok;
        ok
    }

    fn compute_floquet_spectral_radius_cached(&self, wk: &mut ShootingWorker) -> f64 {
        let d = self.dyn_cols.len();
        if d == 0 {
            return 0.0;
        }
        let n = self.n;
        for (ri, &r) in self.dyn_cols.iter().enumerate() {
            for (ci, &c) in self.dyn_cols.iter().enumerate() {
                wk.floquet_mat[ri * d + ci] = wk.psi_t[r * n + c];
            }
        }
        dense_real_eigenvalues(
            d,
            &mut wk.floquet_mat[..d * d],
            &mut wk.floquet_hv[..d],
            &mut wk.floquet_eigs,
        );
        wk.floquet_eigs
            .iter()
            .map(|&(re, im)| re.hypot(im))
            .fold(0.0f64, f64::max)
    }

    /// Matrix-free restarted GMRES(m) for either:
    /// - `transpose == false`: `(I - Psi_T) x = b` (forward Shooting Newton), or
    /// - `transpose == true`: `(I - Psi_T^T) x = b` (periodic boundary multiplier).
    fn gmres_solve(
        &self,
        rhs: &[f64],
        x_out: &mut [f64],
        transpose: bool,
        wk: &mut ShootingWorker,
    ) -> (bool, usize) {
        let n = self.n;
        let restart = self.cfg.gmres_restart.max(1);
        let max_iters = self.cfg.gmres_max_iters.max(1);
        let tol = self.cfg.gmres_tol;

        x_out[..n].fill(0.0);
        let b_norm: f64 = rhs[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
        if !b_norm.is_finite() {
            return (false, 0);
        }
        if b_norm == 0.0 {
            return (true, 0);
        }

        let mut total_matvecs = 0usize;
        let abs_target = tol * b_norm;

        while total_matvecs < max_iters {
            // Compute initial residual `r = b - A x`
            if x_out[..n].iter().all(|&v| v == 0.0) {
                wk.gm_r[..n].copy_from_slice(&rhs[..n]);
            } else {
                if transpose {
                    let zt = std::mem::take(&mut wk.zero_traj);
                    self.reverse_sweep(&zt, x_out, false, wk);
                    wk.zero_traj = zt;
                    for i in 0..n {
                        wk.gm_r[i] = rhs[i] - (x_out[i] - wk.g_x0_open[i]);
                    }
                } else {
                    let mut out_buf = std::mem::take(&mut wk.tan_out);
                    self.propagate_tangent(x_out, &mut out_buf[..n], wk);
                    wk.tan_out = out_buf;
                    for i in 0..n {
                        wk.gm_r[i] = rhs[i] - (x_out[i] - wk.tan_out[i]);
                    }
                }
            }
            let beta: f64 = wk.gm_r[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
            if beta <= abs_target {
                return (true, total_matvecs);
            }
            let inv_beta = 1.0 / beta;
            for i in 0..n {
                wk.gm_v[i] = wk.gm_r[i] * inv_beta;
            }
            wk.gm_g[..restart + 1].fill(0.0);
            wk.gm_g[0] = beta;

            let m_inner = restart.min(max_iters - total_matvecs);
            let mut k_done = 0usize;
            for j in 0..m_inner {
                total_matvecs += 1;
                if transpose {
                    let vj = &wk.gm_v[j * n..(j + 1) * n];
                    wk.mono_col[..n].copy_from_slice(vj);
                    let seed = std::mem::take(&mut wk.mono_col);
                    let zt = std::mem::take(&mut wk.zero_traj);
                    self.reverse_sweep(&zt, &seed[..n], false, wk);
                    wk.zero_traj = zt;
                    wk.mono_col = seed;
                    for i in 0..n {
                        wk.gm_w[i] = wk.mono_col[i] - wk.g_x0_open[i];
                    }
                } else {
                    let vj = &wk.gm_v[j * n..(j + 1) * n];
                    wk.mono_col[..n].copy_from_slice(vj);
                    let vbuf = std::mem::take(&mut wk.mono_col);
                    let mut out_buf = std::mem::take(&mut wk.tan_out);
                    self.propagate_tangent(&vbuf[..n], &mut out_buf[..n], wk);
                    wk.tan_out = out_buf;
                    wk.mono_col = vbuf;
                    for i in 0..n {
                        wk.gm_w[i] = wk.mono_col[i] - wk.tan_out[i];
                    }
                }

                // Modified Gram-Schmidt
                for i in 0..=j {
                    let vi = &wk.gm_v[i * n..(i + 1) * n];
                    let h_ij: f64 = vi.iter().zip(&wk.gm_w[..n]).map(|(a, b)| a * b).sum();
                    wk.gm_h[i * restart + j] = h_ij;
                    for r_idx in 0..n {
                        wk.gm_w[r_idx] -= h_ij * vi[r_idx];
                    }
                }
                let h_next: f64 = wk.gm_w[..n].iter().map(|v| v * v).sum::<f64>().sqrt();
                wk.gm_h[(j + 1) * restart + j] = h_next;
                if h_next > 0.0 && h_next.is_finite() {
                    let inv_h = 1.0 / h_next;
                    let v_next = &mut wk.gm_v[(j + 1) * n..(j + 2) * n];
                    for r_idx in 0..n {
                        v_next[r_idx] = wk.gm_w[r_idx] * inv_h;
                    }
                }

                // Apply previous Givens rotations to column `j`
                for i in 0..j {
                    let c = wk.gm_cs[i];
                    let s = wk.gm_sn[i];
                    let a = wk.gm_h[i * restart + j];
                    let b = wk.gm_h[(i + 1) * restart + j];
                    wk.gm_h[i * restart + j] = c * a + s * b;
                    wk.gm_h[(i + 1) * restart + j] = -s * a + c * b;
                }
                let a = wk.gm_h[j * restart + j];
                let b = wk.gm_h[(j + 1) * restart + j];
                let (c, s) = givens(a, b);
                let r_diag = c * a + s * b;
                wk.gm_cs[j] = c;
                wk.gm_sn[j] = s;
                wk.gm_h[j * restart + j] = r_diag;
                wk.gm_h[(j + 1) * restart + j] = 0.0;

                let gj = wk.gm_g[j];
                wk.gm_g[j] = c * gj;
                wk.gm_g[j + 1] = -s * gj;

                k_done = j + 1;
                if wk.gm_g[j + 1].abs() <= abs_target {
                    break;
                }
            }

            // Back-substitute upper triangular `H[0..k_done, 0..k_done] * y = g[0..k_done]`
            for i in (0..k_done).rev() {
                let mut sum = wk.gm_g[i];
                for col in (i + 1)..k_done {
                    sum -= wk.gm_h[i * restart + col] * wk.gm_y[col];
                }
                let diag = wk.gm_h[i * restart + i];
                wk.gm_y[i] = if diag.abs() > 1e-300 { sum / diag } else { 0.0 };
            }
            for col in 0..k_done {
                let y = wk.gm_y[col];
                let v = &wk.gm_v[col * n..(col + 1) * n];
                for r_idx in 0..n {
                    x_out[r_idx] += y * v[r_idx];
                }
            }

            if wk.gm_g[k_done].abs() <= abs_target {
                return (true, total_matvecs);
            }
        }

        (false, total_matvecs)
    }

    /// Core Newton-Shooting loop for a single corner. Starts from `wk.x0_cur[..n]`
    /// (unless `pre_init_dc` is true, in which case calls `initialize_x0` first).
    fn shoot_corner_worker(
        &self,
        params: &[f64],
        pre_init_dc: bool,
        wk: &mut ShootingWorker,
    ) -> Result<ShootingPssResult, CircuitError> {
        let n = self.n;
        self.resolve_corner_static(params, wk);

        if pre_init_dc {
            self.initialize_x0(params, self.cfg.pre_shoot_cycles, wk)?;
        }

        let mut shooting_iters = 0usize;
        let mut gmres_iters = 0usize;
        let mut converged = false;

        // Initial period integration at `wk.x0_cur`
        wk.x_cur[..n].copy_from_slice(&wk.x0_cur[..n]);
        if !self.integrate_period(params, true, wk)? {
            return Ok(ShootingPssResult {
                converged: false,
                shooting_iters: 0,
                residual_inf: f64::NAN,
                gmres_iters: 0,
                floquet_spectral_radius: None,
            });
        }

        let end_off = self.n_steps * n;
        let mut res_norm2 = 0.0f64;
        let mut max_abs_x = 1.0f64;
        let mut res_inf = 0.0f64;
        for i in 0..n {
            let r = wk.x_traj[end_off + i] - wk.x0_cur[i];
            wk.res_per[i] = r;
            res_inf = res_inf.max(r.abs());
            res_norm2 += r * r;
            max_abs_x = max_abs_x
                .max(wk.x0_cur[i].abs())
                .max(wk.x_traj[end_off + i].abs());
        }

        if res_inf <= self.cfg.abs_tol_v + self.cfg.rel_tol_v * max_abs_x {
            converged = true;
        }

        for _outer in 0..self.cfg.max_shooting_iters {
            if converged {
                break;
            }
            shooting_iters += 1;

            // Solve `(Psi_T - I) dx0 = -res_per`  <=>  `(I - Psi_T) dx0 = res_per`
            match self.solver {
                ResolvedShootingSolver::DirectMonodromy => {
                    if !self.assemble_and_factor_monodromy(wk) {
                        break;
                    }
                    for i in 0..n {
                        wk.step_rhs[i] = -wk.res_per[i];
                    }
                    dense_lu_solve_into(
                        n,
                        &wk.mono_lu[..n * n],
                        &wk.mono_piv[..n],
                        &wk.step_rhs[..n],
                        &mut wk.dx0[..n],
                    );
                }
                ResolvedShootingSolver::Gmres => {
                    let rhs_buf = std::mem::take(&mut wk.res_per);
                    let mut dx_buf = std::mem::take(&mut wk.dx0);
                    let (g_ok, g_its) =
                        self.gmres_solve(&rhs_buf[..n], &mut dx_buf[..n], false, wk);
                    wk.res_per = rhs_buf;
                    wk.dx0 = dx_buf;
                    gmres_iters += g_its;
                    if !g_ok && g_its == 0 {
                        break;
                    }
                }
            }

            // Clamp huge node voltage jumps, then backtrack line search on `||H(x0)||_2`
            let mut max_dx_node = 0.0f64;
            let mut max_dx_all = 0.0f64;
            for i in 0..self.n_nodes {
                let d = wk.dx0[i];
                if !d.is_finite() {
                    return Ok(ShootingPssResult {
                        converged: false,
                        shooting_iters,
                        residual_inf: res_inf,
                        gmres_iters,
                        floquet_spectral_radius: None,
                    });
                }
                max_dx_node = max_dx_node.max(d.abs());
                max_dx_all = max_dx_all.max(d.abs());
            }
            for i in self.n_nodes..n {
                let d = wk.dx0[i];
                if !d.is_finite() {
                    return Ok(ShootingPssResult {
                        converged: false,
                        shooting_iters,
                        residual_inf: res_inf,
                        gmres_iters,
                        floquet_spectral_radius: None,
                    });
                }
                max_dx_all = max_dx_all.max(d.abs());
            }
            let mut alpha = if max_dx_node > 5.0 {
                5.0 / max_dx_node
            } else {
                1.0
            };

            let mut step_accepted = false;
            for _ls in 0..7 {
                for i in 0..n {
                    wk.x0_cand[i] = wk.x0_cur[i] + alpha * wk.dx0[i];
                }
                wk.x_cur[..n].copy_from_slice(&wk.x0_cand[..n]);
                if !self.integrate_period(params, true, wk)? {
                    alpha *= 0.5;
                    continue;
                }
                let mut cand_norm2 = 0.0f64;
                let mut cand_inf = 0.0f64;
                let mut cand_x = 1.0f64;
                for i in 0..n {
                    let r = wk.x_traj[end_off + i] - wk.x0_cand[i];
                    wk.res_cand[i] = r;
                    cand_inf = cand_inf.max(r.abs());
                    cand_norm2 += r * r;
                    cand_x = cand_x
                        .max(wk.x0_cand[i].abs())
                        .max(wk.x_traj[end_off + i].abs());
                }
                let tol_here = self.cfg.abs_tol_v + self.cfg.rel_tol_v * cand_x;
                let _ = max_abs_x;
                if cand_norm2 < res_norm2 || cand_inf <= tol_here {
                    wk.x0_cur[..n].copy_from_slice(&wk.x0_cand[..n]);
                    wk.res_per[..n].copy_from_slice(&wk.res_cand[..n]);
                    res_norm2 = cand_norm2;
                    res_inf = cand_inf;
                    let _ = cand_x;
                    step_accepted = true;
                    if res_inf <= tol_here
                        && (alpha * max_dx_all <= tol_here || res_inf <= self.cfg.abs_tol_v)
                    {
                        converged = true;
                    }
                    break;
                }
                alpha *= 0.5;
            }
            if !step_accepted {
                // Zero-alloc Picard manifold-projection fallback: `x0_cand = Phi_T(x0_cur)`
                for i in 0..n {
                    wk.x0_cand[i] = wk.x0_cur[i] + wk.res_per[i];
                }
                wk.x_cur[..n].copy_from_slice(&wk.x0_cand[..n]);
                if self.integrate_period(params, true, wk)? {
                    let mut cand_norm2 = 0.0f64;
                    let mut cand_inf = 0.0f64;
                    let mut cand_x = 1.0f64;
                    let mut all_fin = true;
                    for i in 0..n {
                        let r = wk.x_traj[end_off + i] - wk.x0_cand[i];
                        if !r.is_finite() {
                            all_fin = false;
                            break;
                        }
                        wk.res_cand[i] = r;
                        cand_inf = cand_inf.max(r.abs());
                        cand_norm2 += r * r;
                        cand_x = cand_x
                            .max(wk.x0_cand[i].abs())
                            .max(wk.x_traj[end_off + i].abs());
                    }
                    if all_fin && cand_norm2.is_finite() {
                        let tol_here = self.cfg.abs_tol_v + self.cfg.rel_tol_v * cand_x;
                        wk.x0_cur[..n].copy_from_slice(&wk.x0_cand[..n]);
                        wk.res_per[..n].copy_from_slice(&wk.res_cand[..n]);
                        res_norm2 = cand_norm2;
                        res_inf = cand_inf;
                        step_accepted = true;
                        if res_inf <= tol_here {
                            converged = true;
                        }
                    }
                }
            }
            if !step_accepted {
                // Re-integrate `x0_cur` if a rejected candidate overwrote `step_lu`!
                wk.x_cur[..n].copy_from_slice(&wk.x0_cur[..n]);
                let _ = self.integrate_period(params, true, wk);
                break;
            }
        }

        // Cache converged state & factorized Monodromy + Floquet spectral radius if DirectMonodromy!
        let floquet_spectral_radius =
            if converged && self.solver == ResolvedShootingSolver::DirectMonodromy {
                if self.assemble_and_factor_monodromy(wk) {
                    Some(self.compute_floquet_spectral_radius_cached(wk))
                } else {
                    None
                }
            } else {
                wk.cached_has_mono_lu = false;
                None
            };

        if converged {
            wk.cached_plan_id = self.plan_id;
            wk.cached_valid = true;
            wk.cached_params[..self.n_params].copy_from_slice(&params[..self.n_params]);
            wk.cached_x0[..n].copy_from_slice(&wk.x0_cur[..n]);
        } else {
            wk.cached_valid = false;
            wk.cached_has_mono_lu = false;
        }

        Ok(ShootingPssResult {
            converged,
            shooting_iters,
            residual_inf: res_inf,
            gmres_iters,
            floquet_spectral_radius,
        })
    }

    /// Ensures `wk` contains exact `step_lu_vals`, `step_c_vals`, `step_g_vals`, `x_traj`, `q_traj`, `g_traj`
    /// integrated from `x0` at `params`. Reuses cached buffers when matching `(plan_id, params, x0)`.
    fn ensure_forward_cached(
        &self,
        params: &[f64],
        x0: &[f64],
        need_mono_lu: bool,
        wk: &mut ShootingWorker,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        let hit = wk.cached_valid
            && wk.cached_plan_id == self.plan_id
            && wk.cached_params[..self.n_params] == params[..self.n_params]
            && wk.cached_x0[..n] == x0[..n];

        if !hit {
            self.resolve_corner_static(params, wk);
            wk.x_cur[..n].copy_from_slice(&x0[..n]);
            wk.cached_has_mono_lu = false;
            if !self.integrate_period(params, true, wk)? {
                wk.cached_valid = false;
                return Err(CircuitError::Shape(
                    "shooting PSS forward integration failed while populating VJP/tangent cache"
                        .into(),
                ));
            }
            wk.cached_plan_id = self.plan_id;
            wk.cached_valid = true;
            wk.cached_params[..self.n_params].copy_from_slice(&params[..self.n_params]);
            wk.cached_x0[..n].copy_from_slice(&x0[..n]);
        }
        if need_mono_lu && !wk.cached_has_mono_lu {
            if !self.assemble_and_factor_monodromy(wk) {
                return Err(CircuitError::Singular);
            }
        }
        Ok(())
    }

    /// Exact open-loop reverse discrete sweep over `m = M .. 1` matching `integrate_period`.
    ///
    /// - Computes `wk.g_x0_open` (`= dL_open / dx0`).
    /// - If `accum_params` is true, records `wk.beta_traj` and `wk.gamma_traj` at `0..=M`,
    ///   then contracts all linear/reactive/mutual/static/wave_expr/nonlinear/templated
    ///   parameter sensitivities into `wk.grad_open` (ADDITIVE into `wk.grad_open`!).
    fn reverse_sweep(
        &self,
        d_loss_traj: &[f64],
        term_seed: &[f64],
        accum_params: bool,
        wk: &mut ShootingWorker,
    ) {
        let n = self.n;
        let s = self.n_slots;
        let m_steps = self.n_steps;

        wk.rev_lam_next[..n].fill(0.0);
        wk.rev_lam_next2[..n].fill(0.0);

        for m in (1..=m_steps).rev() {
            let st_m = self.steps[m - 1];
            for i in 0..n {
                wk.rev_rhs[i] =
                    d_loss_traj[m * n + i] + if m == m_steps { term_seed[i] } else { 0.0 };
            }
            if m < m_steps {
                let st_p1 = self.steps[m]; // step `m + 1`
                let c_m = &wk.step_c_vals[m * s..(m + 1) * s];
                // Notice `C_m^T` only has nonzero entries where `has_q[row] == true`!
                Self::spmv_transpose_add(
                    &self.c_entries,
                    c_m,
                    -st_p1.a1,
                    &wk.rev_lam_next[..n],
                    &mut wk.rev_rhs[..n],
                );
                if st_p1.kind == StepKind::Trap {
                    for i in 0..n {
                        wk.rev_mask_lam[i] = if self.has_q[i] {
                            wk.rev_lam_next[i]
                        } else {
                            0.0
                        };
                    }
                    let g_m = &wk.step_g_vals[m * s..(m + 1) * s];
                    Self::spmv_transpose_add(
                        &self.g_entries,
                        g_m,
                        -1.0,
                        &wk.rev_mask_lam[..n],
                        &mut wk.rev_rhs[..n],
                    );
                }
            }
            if m + 2 <= m_steps {
                let st_p2 = self.steps[m + 1]; // step `m + 2`
                if st_p2.a2 != 0.0 {
                    let c_m = &wk.step_c_vals[m * s..(m + 1) * s];
                    Self::spmv_transpose_add(
                        &self.c_entries,
                        c_m,
                        -st_p2.a2,
                        &wk.rev_lam_next2[..n],
                        &mut wk.rev_rhs[..n],
                    );
                }
            }

            let lu = &wk.step_lu_vals[m * s..(m + 1) * s];
            let inv = &wk.step_lu_inv[m * n..(m + 1) * n];
            self.tables.plan.solve_transpose_into(
                lu,
                inv,
                &self.tables.l_off,
                &self.tables.l_op,
                &wk.rev_rhs[..n],
                &mut wk.rev_lam_cur[..n],
                &mut wk.lu_tmp[..n],
            );

            if accum_params {
                let b_dst = &mut wk.beta_traj[m * n..(m + 1) * n];
                let g_dst = &mut wk.gamma_traj[m * n..(m + 1) * n];
                for i in 0..n {
                    let mut b = st_m.a0 * wk.rev_lam_cur[i];
                    let mut g = wk.rev_lam_cur[i];
                    if m < m_steps {
                        let st_p1 = self.steps[m];
                        b += st_p1.a1 * wk.rev_lam_next[i];
                        if st_p1.kind == StepKind::Trap && self.has_q[i] {
                            g += wk.rev_lam_next[i];
                        }
                    }
                    if m + 2 <= m_steps {
                        let st_p2 = self.steps[m + 1];
                        if st_p2.a2 != 0.0 {
                            b += st_p2.a2 * wk.rev_lam_next2[i];
                        }
                    }
                    b_dst[i] = if self.has_q[i] { b } else { 0.0 };
                    g_dst[i] = g;
                }
            }

            wk.rev_lam_next2[..n].copy_from_slice(&wk.rev_lam_next[..n]);
            wk.rev_lam_next[..n].copy_from_slice(&wk.rev_lam_cur[..n]);
        }

        // Step `m = 0` pullback -> `g_x0_open` and (`beta_0`, `gamma_0`)!
        let st_1 = self.steps[0];
        for i in 0..n {
            wk.g_x0_open[i] = d_loss_traj[i];
        }
        Self::spmv_transpose_add(
            &self.c_entries,
            &wk.step_c_vals[..s],
            -st_1.a1,
            &wk.rev_lam_next[..n],
            &mut wk.g_x0_open[..n],
        );
        if st_1.kind == StepKind::Trap {
            for i in 0..n {
                wk.rev_mask_lam[i] = if self.has_q[i] {
                    wk.rev_lam_next[i]
                } else {
                    0.0
                };
            }
            Self::spmv_transpose_add(
                &self.g_entries,
                &wk.step_g_vals[..s],
                -1.0,
                &wk.rev_mask_lam[..n],
                &mut wk.g_x0_open[..n],
            );
        }
        if m_steps >= 2 && self.steps[1].a2 != 0.0 {
            Self::spmv_transpose_add(
                &self.c_entries,
                &wk.step_c_vals[..s],
                -self.steps[1].a2,
                &wk.rev_lam_next2[..n],
                &mut wk.g_x0_open[..n],
            );
        }
        if accum_params {
            let b0 = &mut wk.beta_traj[..n];
            let g0 = &mut wk.gamma_traj[..n];
            for i in 0..n {
                let mut b = st_1.a1 * wk.rev_lam_next[i];
                if m_steps >= 2 && self.steps[1].a2 != 0.0 {
                    b += self.steps[1].a2 * wk.rev_lam_next2[i];
                }
                b0[i] = if self.has_q[i] { b } else { 0.0 };
                g0[i] = if st_1.kind == StepKind::Trap && self.has_q[i] {
                    wk.rev_lam_next[i]
                } else {
                    0.0
                };
            }
        }
    }

    /// Accumulates all parameter sensitivities across `m = 0..=M` for cached `x_traj`, `beta_traj`, `gamma_traj`
    /// into `grad_out[..n_params]` (ADDITIVE). Zero heap allocations!
    fn contract_params_traj(
        &self,
        params: &[f64],
        grad_out: &mut [f64],
        wk: &mut ShootingWorker,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        let m_pts = self.m_pts;

        // 1. Linear & reactive element derivatives
        for pl in &self.param_lin {
            let r = pl.row as usize;
            let c = pl.col as usize;
            let mut sum = 0.0;
            if pl.reactive {
                for m in 0..m_pts {
                    sum += wk.beta_traj[m * n + r] * wk.x_traj[m * n + c];
                }
            } else {
                for m in 0..m_pts {
                    sum += wk.gamma_traj[m * n + r] * wk.x_traj[m * n + c];
                }
            }
            for d in &pl.derivs {
                let f = param_deriv_factor(d, params);
                grad_out[d.param as usize] -= pl.sign * f * sum;
            }
            if let Some((p_idx, coef)) = pl.scaled {
                grad_out[p_idx as usize] -= pl.sign * coef * sum;
            }
        }

        // 2. Mutual inductance (`k`, `la`, `lb`) derivatives on `-M*(beta_a i_b + beta_b i_a)`
        if !self.mutual_params.is_empty() {
            let add_lin_deriv = |val: LinValue, scale: f64, grad: &mut [f64]| {
                for d in param_derivs(val) {
                    let f = param_deriv_factor(&d, params);
                    grad[d.param as usize] += scale * f;
                }
                if let LinValue::Scaled { coefficient, index } = val {
                    grad[index as usize] += scale * coefficient;
                }
            };
            for mp in &self.mutual_params {
                let ba = mp.branch_a as usize;
                let bb = mp.branch_b as usize;
                let kv = resolve_lin(mp.k, params);
                let lav = resolve_lin(mp.la, params).max(1e-30);
                let lbv = resolve_lin(mp.lb, params).max(1e-30);
                let sq = (lav * lbv).sqrt();
                let mut sum_ab = 0.0;
                for m in 0..m_pts {
                    sum_ab += wk.beta_traj[m * n + ba] * wk.x_traj[m * n + bb]
                        + wk.beta_traj[m * n + bb] * wk.x_traj[m * n + ba];
                }
                // F includes `-M = -k * sqrt(La * Lb)` -> `-sum_ab * d(-M)/dp = +sum_ab * dM/dp`
                add_lin_deriv(mp.k, sum_ab * sq, grad_out);
                add_lin_deriv(mp.la, sum_ab * 0.5 * kv * (lbv / lav).sqrt(), grad_out);
                add_lin_deriv(mp.lb, sum_ab * 0.5 * kv * (lav / lbv).sqrt(), grad_out);
            }
        }

        // 3. Static RHS sources (`+gamma^T * db/dp`)
        for s in &self.static_sources {
            if (s.row as usize) >= n {
                continue;
            }
            let r = s.row as usize;
            let mut sum_gamma = 0.0;
            for m in 0..m_pts {
                sum_gamma += wk.gamma_traj[m * n + r];
            }
            match s.value {
                RhsValue::Static(_) => {}
                RhsValue::Param(idx) => {
                    grad_out[idx as usize] += s.sign * sum_gamma;
                }
            }
        }

        // 4. Parametric `Waveform::Expr` sources (`+gamma_m^T * rows * dw/dp`)
        if self.wave_partial_prog.n_outs() > 0 {
            let vw = self.w;
            let vars = wk.wave_pt_vars.as_mut_slice();
            let outs = wk.wave_pt_outs.as_mut_slice();
            let n_wout = self.wave_partial_prog.n_outs();
            for p_idx in 0..self.n_params {
                let base = (1 + p_idx) * vw;
                for l in 0..vw {
                    vars[base + l] = params[p_idx];
                }
            }
            for i in 0..self.wave_in_symbols_len {
                wk.wave_pt_var_ptrs[i] = unsafe { vars.as_ptr().add(i * vw) };
            }
            for o in 0..n_wout {
                wk.wave_pt_out_ptrs[o] = unsafe { outs.as_mut_ptr().add(o * vw) };
            }
            let mut q = 0usize;
            while q < m_pts {
                let take = (m_pts - q).min(vw);
                for l in 0..take {
                    vars[l] = self.time_grid[q + l];
                }
                let k_eval = if take == vw {
                    self.jit_kernel
                } else {
                    RealKernel::Scalar
                };
                let run_w = if k_eval == RealKernel::Scalar { 1 } else { vw };
                if k_eval == RealKernel::Scalar {
                    for l in 0..take {
                        vars[0] = self.time_grid[q + l];
                        for p_idx in 0..self.n_params {
                            vars[1 + p_idx] = params[p_idx];
                        }
                        for i in 0..self.wave_in_symbols_len {
                            wk.wave_pt_var_ptrs[i] = unsafe { vars.as_ptr().add(i) };
                        }
                        for o in 0..n_wout {
                            wk.wave_pt_out_ptrs[o] = unsafe { outs.as_mut_ptr().add(o) };
                        }
                        self.wave_partial_prog.run(
                            RealKernel::Scalar,
                            &wk.wave_pt_var_ptrs,
                            &wk.wave_pt_out_ptrs,
                            1,
                        )?;
                        let step_idx = q + l;
                        for wp in &self.wave_partials {
                            let dw = outs[wp.out_idx as usize];
                            for &(row, sign) in &wp.rows {
                                if (row as usize) < n {
                                    grad_out[wp.param as usize] +=
                                        sign * wk.gamma_traj[step_idx * n + row as usize] * dw;
                                }
                            }
                        }
                    }
                } else {
                    for l in take..vw {
                        vars[l] = self.time_grid[m_pts - 1];
                    }
                    self.wave_partial_prog.run(
                        k_eval,
                        &wk.wave_pt_var_ptrs,
                        &wk.wave_pt_out_ptrs,
                        run_w,
                    )?;
                    for l in 0..take {
                        let step_idx = q + l;
                        for wp in &self.wave_partials {
                            let dw = outs[wp.out_idx as usize * vw + l];
                            for &(row, sign) in &wp.rows {
                                if (row as usize) < n {
                                    grad_out[wp.param as usize] +=
                                        sign * wk.gamma_traj[step_idx * n + row as usize] * dw;
                                }
                            }
                        }
                    }
                }
                q += take;
            }
        }

        // 5. Nonlinear inline (`pt_prog`) & templated EKV (`templated_partials`) across `m = 0..=M`
        let need_inline_pt = self.pt_prog.n_outs() > 0;
        let need_tpl_pt = self.templated_partials.is_some();
        if need_inline_pt || need_tpl_pt {
            // Pack `vt` in exact HB layout `[node_row][m_pts]` so `eval_hb_partials_sampled_simd_into`
            // reads every step sample at native SIMD width (`w = 1, lane = 0`)!
            let vt = wk.vt.as_mut_slice();
            for (r, &unk) in self.nl_nodes.iter().enumerate() {
                let u = unk as usize;
                for m in 0..m_pts {
                    vt[r * m_pts + m] = wk.x_traj[m * n + u];
                }
            }
            // Populate per-spec weights `w_nl[si * m_pts + m]`
            let w_nl = &mut wk.w_nl[..self.nl_specs.len() * m_pts];
            for (si, spec) in self.nl_specs.iter().enumerate() {
                let dst = &mut w_nl[si * m_pts..(si + 1) * m_pts];
                dst.fill(0.0);
                let src_traj = if spec.reactive {
                    &wk.beta_traj
                } else {
                    &wk.gamma_traj
                };
                for &(row, sign) in &spec.rows {
                    if (row as usize) < n {
                        let r = row as usize;
                        for m in 0..m_pts {
                            dst[m] += sign * src_traj[m * n + r];
                        }
                    }
                }
            }

            if need_inline_pt {
                let n_pout = self.pt_prog.n_outs();
                let vars = wk.pt_vars.as_mut_slice();
                let outs = wk.pt_outs.as_mut_slice();
                let vw = self.w;
                if vw > 1 && m_pts >= vw {
                    // Populate constant param columns once for SIMD width `vw`
                    for (i, inp) in self.inputs.iter().enumerate() {
                        if let HbInput::Param(p) = *inp {
                            let val = params[p as usize];
                            for l in 0..vw {
                                vars[i * vw + l] = val;
                            }
                        }
                        wk.pt_var_ptrs[i] = unsafe { vars.as_ptr().add(i * vw) };
                    }
                    for o in 0..n_pout {
                        wk.pt_out_ptrs[o] = unsafe { outs.as_mut_ptr().add(o * vw) };
                    }
                    let mut q = 0usize;
                    while q + vw <= m_pts {
                        for (i, inp) in self.inputs.iter().enumerate() {
                            if let HbInput::Node(r) = *inp {
                                let src = &vt[r as usize * m_pts + q..][..vw];
                                vars[i * vw..][..vw].copy_from_slice(src);
                            }
                        }
                        self.pt_prog
                            .run(self.jit_kernel, &wk.pt_var_ptrs, &wk.pt_out_ptrs, vw)?;
                        for cp in &self.cur_partials {
                            let w_s = &w_nl[cp.spec as usize * m_pts + q..][..vw];
                            let v_s = &outs[cp.out_idx as usize * vw..][..vw];
                            let mut acc = 0.0;
                            for l in 0..vw {
                                acc += w_s[l] * v_s[l];
                            }
                            grad_out[cp.param as usize] -= acc;
                        }
                        for qp in &self.q_partials {
                            let w_s = &w_nl[qp.spec as usize * m_pts + q..][..vw];
                            let v_s = &outs[qp.out_idx as usize * vw..][..vw];
                            let mut acc = 0.0;
                            for l in 0..vw {
                                acc += w_s[l] * v_s[l];
                            }
                            grad_out[qp.param as usize] -= acc;
                        }
                        q += vw;
                    }
                    // Tail scalar samples
                    for i in 0..self.inputs.len() {
                        if let HbInput::Param(p) = self.inputs[i] {
                            vars[i] = params[p as usize];
                        }
                        wk.pt_var_ptrs[i] = unsafe { vars.as_ptr().add(i) };
                    }
                    for o in 0..n_pout {
                        wk.pt_out_ptrs[o] = unsafe { outs.as_mut_ptr().add(o) };
                    }
                    for step in q..m_pts {
                        for (i, inp) in self.inputs.iter().enumerate() {
                            if let HbInput::Node(r) = *inp {
                                vars[i] = vt[r as usize * m_pts + step];
                            }
                        }
                        self.pt_prog.run(
                            RealKernel::Scalar,
                            &wk.pt_var_ptrs,
                            &wk.pt_out_ptrs,
                            1,
                        )?;
                        for cp in &self.cur_partials {
                            grad_out[cp.param as usize] -=
                                w_nl[cp.spec as usize * m_pts + step] * outs[cp.out_idx as usize];
                        }
                        for qp in &self.q_partials {
                            grad_out[qp.param as usize] -=
                                w_nl[qp.spec as usize * m_pts + step] * outs[qp.out_idx as usize];
                        }
                    }
                } else {
                    for (i, inp) in self.inputs.iter().enumerate() {
                        if let HbInput::Param(p) = *inp {
                            vars[i] = params[p as usize];
                        }
                        wk.pt_var_ptrs[i] = unsafe { vars.as_ptr().add(i) };
                    }
                    for o in 0..n_pout {
                        wk.pt_out_ptrs[o] = unsafe { outs.as_mut_ptr().add(o) };
                    }
                    for step in 0..m_pts {
                        for (i, inp) in self.inputs.iter().enumerate() {
                            if let HbInput::Node(r) = *inp {
                                vars[i] = vt[r as usize * m_pts + step];
                            }
                        }
                        self.pt_prog.run(
                            RealKernel::Scalar,
                            &wk.pt_var_ptrs,
                            &wk.pt_out_ptrs,
                            1,
                        )?;
                        for cp in &self.cur_partials {
                            grad_out[cp.param as usize] -=
                                w_nl[cp.spec as usize * m_pts + step] * outs[cp.out_idx as usize];
                        }
                        for qp in &self.q_partials {
                            grad_out[qp.param as usize] -=
                                w_nl[qp.spec as usize * m_pts + step] * outs[qp.out_idx as usize];
                        }
                    }
                }
            }

            if let Some(tpl_p) = &self.templated_partials {
                HB_TPL_FWD.with(|cell| -> Result<(), CircuitError> {
                    let mut scratch = cell.borrow_mut();
                    crate::device_template::eval_hb_partials_sampled_simd_into(
                        tpl_p,
                        self.jit_kernel,
                        &self.node_row,
                        &vt[..self.nl_nodes.len() * m_pts],
                        m_pts,
                        1,
                        0,
                        &params[..self.tpl_n_params],
                        self.tpl_n_params,
                        w_nl,
                        &mut scratch,
                        &mut grad_out[..self.tpl_n_params],
                    )
                })?;
            }
        }
        Ok(())
    }

    fn vjp_from_traj_worker(
        &self,
        params: &[f64],
        x_traj: &[f64],
        d_loss_traj: &[f64],
        grad_out: &mut [f64],
        wk: &mut ShootingWorker,
    ) -> Result<(), CircuitError> {
        let n = self.n;
        let need_mono = self.solver == ResolvedShootingSolver::DirectMonodromy;
        self.ensure_forward_cached(params, &x_traj[..n], need_mono, wk)?;

        // Pass 1: open-loop reverse sweep (from d_loss_traj, zero terminal boundary seed)
        wk.grad_open[..self.n_params].fill(0.0);
        wk.lam_per[..n].fill(0.0);
        let zbuf = std::mem::take(&mut wk.lam_per);
        self.reverse_sweep(d_loss_traj, &zbuf[..n], true, wk);
        wk.lam_per = zbuf;

        let mut grad_tmp = std::mem::take(&mut wk.grad_open);
        self.contract_params_traj(params, &mut grad_tmp[..self.n_params], wk)?;
        wk.grad_open = grad_tmp;

        // Pass 2: solve `(I - Psi_T^T) lam_per = g_x0_open`  <=>  `(Psi_T - I)^T lam_per = -g_x0_open`
        match self.solver {
            ResolvedShootingSolver::DirectMonodromy => {
                for i in 0..n {
                    wk.step_rhs[i] = -wk.g_x0_open[i];
                }
                dense_lu_solve_transpose_into(
                    n,
                    &wk.mono_lu[..n * n],
                    &wk.mono_piv[..n],
                    &wk.step_rhs[..n],
                    &mut wk.lam_per[..n],
                    &mut wk.mono_tmp[..n],
                );
            }
            ResolvedShootingSolver::Gmres => {
                wk.gm_e1[..n].copy_from_slice(&wk.g_x0_open[..n]);
                let rhs = std::mem::take(&mut wk.gm_e1);
                let mut lper = std::mem::take(&mut wk.lam_per);
                let (ok, _) = self.gmres_solve(&rhs[..n], &mut lper[..n], true, wk);
                wk.gm_e1 = rhs;
                wk.lam_per = lper;
                if !ok {
                    return Err(CircuitError::Shape(
                        "shooting PSS transpose GMRES did not converge for periodic adjoint".into(),
                    ));
                }
            }
        }

        // Pass 3: periodic terminal seed `lam_per` with zero trajectory cotangent -> `+lam_per^T dPhi_T/dp`
        let lper = std::mem::take(&mut wk.lam_per);
        let zt = std::mem::take(&mut wk.zero_traj);
        self.reverse_sweep(&zt, &lper[..n], true, wk);
        wk.zero_traj = zt;
        wk.lam_per = lper;

        let mut grad_tmp2 = std::mem::take(&mut wk.grad_open);
        self.contract_params_traj(params, &mut grad_tmp2[..self.n_params], wk)?;
        wk.grad_open = grad_tmp2;

        grad_out[..self.n_params].copy_from_slice(&wk.grad_open[..self.n_params]);
        Ok(())
    }
}

// ----------------------------------------------------------------------
// Public Solve, VJP, Power Metrics & Diagnostics API
// ----------------------------------------------------------------------

impl ShootingPssPlan {
    fn validate_params_len(&self, params: &[f64]) -> Result<(), CircuitError> {
        if params.len() != self.n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} parameter values, got {}",
                self.n_params,
                params.len()
            )));
        }
        Ok(())
    }

    /// Solves one periodic steady-state trajectory `[m_pts * n]` into `out_traj`.
    pub fn solve_single_into(
        &self,
        params: &[f64],
        out_traj: &mut [f64],
    ) -> Result<ShootingPssResult, CircuitError> {
        self.validate_params_len(params)?;
        if out_traj.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape(format!(
                "output trajectory buffer needs {} values, got {}",
                self.m_pts * self.n,
                out_traj.len()
            )));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            let res = self.shoot_corner_worker(params, true, wk)?;
            out_traj[..self.m_pts * self.n].copy_from_slice(&wk.x_traj[..self.m_pts * self.n]);
            Ok(res)
        })
    }

    /// Solves one periodic steady-state starting from explicit initial seed `x_init` (`len >= n`) into `out_traj`.
    pub fn solve_single_warm_into(
        &self,
        params: &[f64],
        x_init: &[f64],
        out_traj: &mut [f64],
    ) -> Result<ShootingPssResult, CircuitError> {
        self.validate_params_len(params)?;
        if x_init.len() < self.n {
            return Err(CircuitError::Shape(format!(
                "x_init needs {} values, got {}",
                self.n,
                x_init.len()
            )));
        }
        if out_traj.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape(format!(
                "output trajectory buffer needs {} values, got {}",
                self.m_pts * self.n,
                out_traj.len()
            )));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            wk.x0_cur[..self.n].copy_from_slice(&x_init[..self.n]);
            let res = self.shoot_corner_worker(params, false, wk)?;
            out_traj[..self.m_pts * self.n].copy_from_slice(&wk.x_traj[..self.m_pts * self.n]);
            Ok(res)
        })
    }

    /// Allocating single-corner solve returning `(trajectory, result)`.
    pub fn solve_single(
        &self,
        params: &[f64],
    ) -> Result<(Vec<f64>, ShootingPssResult), CircuitError> {
        let mut out = vec![0.0; self.m_pts * self.n];
        let res = self.solve_single_into(params, &mut out)?;
        Ok((out, res))
    }

    /// Solves `n_corners` independent parameter corners in parallel into `out_trajs` (`n_corners * m_pts * n`).
    pub fn solve_batch_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out_trajs: &mut [f64],
    ) -> Result<ShootingBatchResult, CircuitError> {
        let needed_p = n_corners * self.n_params;
        if corners.len() < needed_p {
            return Err(CircuitError::Shape(format!(
                "corners buffer needs {needed_p} values, got {}",
                corners.len()
            )));
        }
        let stride = self.m_pts * self.n;
        let needed_o = n_corners * stride;
        if out_trajs.len() < needed_o {
            return Err(CircuitError::Shape(format!(
                "out_trajs buffer needs {needed_o} values, got {}",
                out_trajs.len()
            )));
        }
        if n_corners == 0 {
            return Ok(ShootingBatchResult {
                corners: 0,
                converged: 0,
                failed: 0,
                max_residual_inf: 0.0,
                total_shooting_iters: 0,
            });
        }

        let conv_count = AtomicUsize::new(0);
        let fail_count = AtomicUsize::new(0);
        let iter_count = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let out_ptr = SendPtr(out_trajs.as_mut_ptr());
        let parallel = n_corners > 1
            && zym_core::configured_num_threads() > 1
            && !cfg!(target_arch = "wasm32");

        let run_one = |c: usize| -> Result<(), CircuitError> {
            let p_slice = &corners[c * self.n_params..(c + 1) * self.n_params];
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.offset(c * stride).0, stride) };
            let r = self.solve_single_into(p_slice, dst)?;
            iter_count.fetch_add(r.shooting_iters, Ordering::Relaxed);
            if r.residual_inf.is_finite() {
                max_res_bits.fetch_max(r.residual_inf.to_bits(), Ordering::Relaxed);
            }
            if r.converged {
                conv_count.fetch_add(1, Ordering::Relaxed);
            } else {
                fail_count.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        };

        if parallel {
            let err: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            zym_core::for_each(n_corners, |c| {
                if err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    return;
                }
                if let Err(e) = run_one(c) {
                    if let Ok(mut g) = err.lock() {
                        g.get_or_insert(e);
                    }
                }
            });
            if let Some(e) = err.into_inner().unwrap_or(None) {
                return Err(e);
            }
        } else {
            for c in 0..n_corners {
                run_one(c)?;
            }
        }

        Ok(ShootingBatchResult {
            corners: n_corners,
            converged: conv_count.load(Ordering::Relaxed),
            failed: fail_count.load(Ordering::Relaxed),
            max_residual_inf: f64::from_bits(max_res_bits.load(Ordering::Relaxed)),
            total_shooting_iters: iter_count.load(Ordering::Relaxed),
        })
    }

    /// Sequentially solves `n_corners` ordered parameter points (`load` / `duty` sweep),
    /// warm-starting each step from the preceding converged periodic state `x0`.
    pub fn solve_sweep_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out_trajs: &mut [f64],
    ) -> Result<ShootingBatchResult, CircuitError> {
        let needed_p = n_corners * self.n_params;
        if corners.len() < needed_p {
            return Err(CircuitError::Shape(format!(
                "corners buffer needs {needed_p} values, got {}",
                corners.len()
            )));
        }
        let stride = self.m_pts * self.n;
        let needed_o = n_corners * stride;
        if out_trajs.len() < needed_o {
            return Err(CircuitError::Shape(format!(
                "out_trajs buffer needs {needed_o} values, got {}",
                out_trajs.len()
            )));
        }
        if n_corners == 0 {
            return Ok(ShootingBatchResult {
                corners: 0,
                converged: 0,
                failed: 0,
                max_residual_inf: 0.0,
                total_shooting_iters: 0,
            });
        }

        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            let mut converged = 0usize;
            let mut failed = 0usize;
            let mut max_residual_inf = 0.0f64;
            let mut total_shooting_iters = 0usize;
            let mut has_prev = false;

            for c in 0..n_corners {
                let p_slice = &corners[c * self.n_params..(c + 1) * self.n_params];
                if has_prev {
                    wk.x0_cur[..self.n].copy_from_slice(&wk.sweep_x0[..self.n]);
                }
                let mut res = self.shoot_corner_worker(p_slice, !has_prev, wk)?;
                if !res.converged && has_prev {
                    // Fallback to full cold + pre-shoot initialization if warm guess strayed
                    res = self.shoot_corner_worker(p_slice, true, wk)?;
                }
                out_trajs[c * stride..(c + 1) * stride].copy_from_slice(&wk.x_traj[..stride]);
                total_shooting_iters += res.shooting_iters;
                if res.residual_inf.is_finite() {
                    max_residual_inf = max_residual_inf.max(res.residual_inf);
                }
                if res.converged {
                    converged += 1;
                    wk.sweep_x0[..self.n].copy_from_slice(&wk.x0_cur[..self.n]);
                    has_prev = true;
                } else {
                    failed += 1;
                }
            }
            Ok(ShootingBatchResult {
                corners: n_corners,
                converged,
                failed,
                max_residual_inf,
                total_shooting_iters,
            })
        })
    }

    /// Exact `O(1)` discrete periodic adjoint VJP for `n_corners`: solves forward Shooting PSS
    /// and accumulates parameter gradients given trajectory cotangent `d_loss_traj` (`[n_corners][m_pts][n]`).
    pub fn solve_vjp_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        d_loss_traj: &[f64],
        out_trajs: &mut [f64],
        out_param_grads: &mut [f64],
    ) -> Result<ShootingBatchResult, CircuitError> {
        let stride = self.m_pts * self.n;
        if corners.len() < n_corners * self.n_params
            || d_loss_traj.len() < n_corners * stride
            || out_trajs.len() < n_corners * stride
            || out_param_grads.len() < n_corners * self.n_params
        {
            return Err(CircuitError::Shape(
                "shooting VJP buffer length mismatch".into(),
            ));
        }
        if n_corners == 0 {
            return Ok(ShootingBatchResult {
                corners: 0,
                converged: 0,
                failed: 0,
                max_residual_inf: 0.0,
                total_shooting_iters: 0,
            });
        }

        let conv_count = AtomicUsize::new(0);
        let fail_count = AtomicUsize::new(0);
        let iter_count = AtomicUsize::new(0);
        let max_res_bits = AtomicU64::new(0);
        let out_ptr = SendPtr(out_trajs.as_mut_ptr());
        let grad_ptr = SendPtr(out_param_grads.as_mut_ptr());
        let parallel = n_corners > 1
            && zym_core::configured_num_threads() > 1
            && !cfg!(target_arch = "wasm32");

        let run_one = |c: usize| -> Result<(), CircuitError> {
            let p_slice = &corners[c * self.n_params..(c + 1) * self.n_params];
            let dl_slice = &d_loss_traj[c * stride..(c + 1) * stride];
            let traj_dst =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.offset(c * stride).0, stride) };
            let grad_dst = unsafe {
                std::slice::from_raw_parts_mut(grad_ptr.offset(c * self.n_params).0, self.n_params)
            };
            with_shooting_worker(|wk| {
                self.ensure_worker(wk);
                let res = self.shoot_corner_worker(p_slice, true, wk)?;
                traj_dst.copy_from_slice(&wk.x_traj[..stride]);
                iter_count.fetch_add(res.shooting_iters, Ordering::Relaxed);
                if res.residual_inf.is_finite() {
                    max_res_bits.fetch_max(res.residual_inf.to_bits(), Ordering::Relaxed);
                }
                if res.converged {
                    conv_count.fetch_add(1, Ordering::Relaxed);
                    self.vjp_from_traj_worker(p_slice, traj_dst, dl_slice, grad_dst, wk)?;
                } else {
                    fail_count.fetch_add(1, Ordering::Relaxed);
                    grad_dst.fill(0.0);
                }
                Ok(())
            })
        };

        if parallel {
            let err: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            zym_core::for_each(n_corners, |c| {
                if err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    return;
                }
                if let Err(e) = run_one(c) {
                    if let Ok(mut g) = err.lock() {
                        g.get_or_insert(e);
                    }
                }
            });
            if let Some(e) = err.into_inner().unwrap_or(None) {
                return Err(e);
            }
        } else {
            for c in 0..n_corners {
                run_one(c)?;
            }
        }

        Ok(ShootingBatchResult {
            corners: n_corners,
            converged: conv_count.load(Ordering::Relaxed),
            failed: fail_count.load(Ordering::Relaxed),
            max_residual_inf: f64::from_bits(max_res_bits.load(Ordering::Relaxed)),
            total_shooting_iters: iter_count.load(Ordering::Relaxed),
        })
    }

    /// Exact `O(1)` discrete periodic VJP starting from an already-solved periodic trajectory `trajs`.
    /// When invoked right after `solve_single_into` on the same thread, reuses the cached forward
    /// step LUs with **0 extra LU factorizations** and **0 heap allocations**!
    pub fn solve_vjp_from_traj_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        trajs: &[f64],
        d_loss_traj: &[f64],
        out_param_grads: &mut [f64],
    ) -> Result<(), CircuitError> {
        let stride = self.m_pts * self.n;
        if corners.len() < n_corners * self.n_params
            || trajs.len() < n_corners * stride
            || d_loss_traj.len() < n_corners * stride
            || out_param_grads.len() < n_corners * self.n_params
        {
            return Err(CircuitError::Shape(
                "shooting VJP_from_traj buffer length mismatch".into(),
            ));
        }
        let grad_ptr = SendPtr(out_param_grads.as_mut_ptr());
        let parallel = n_corners > 1
            && zym_core::configured_num_threads() > 1
            && !cfg!(target_arch = "wasm32");

        let run_one = |c: usize| -> Result<(), CircuitError> {
            let p_slice = &corners[c * self.n_params..(c + 1) * self.n_params];
            let traj_slice = &trajs[c * stride..(c + 1) * stride];
            let dl_slice = &d_loss_traj[c * stride..(c + 1) * stride];
            let grad_dst = unsafe {
                std::slice::from_raw_parts_mut(grad_ptr.offset(c * self.n_params).0, self.n_params)
            };
            with_shooting_worker(|wk| {
                self.ensure_worker(wk);
                self.vjp_from_traj_worker(p_slice, traj_slice, dl_slice, grad_dst, wk)
            })
        };

        if parallel {
            let err: std::sync::Mutex<Option<CircuitError>> = std::sync::Mutex::new(None);
            zym_core::for_each(n_corners, |c| {
                if err.lock().map(|g| g.is_some()).unwrap_or(true) {
                    return;
                }
                if let Err(e) = run_one(c) {
                    if let Ok(mut g) = err.lock() {
                        g.get_or_insert(e);
                    }
                }
            });
            if let Some(e) = err.into_inner().unwrap_or(None) {
                return Err(e);
            }
        } else {
            for c in 0..n_corners {
                run_one(c)?;
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------
    // Diagnostics: Exact Tangent, Transpose Duality & Floquet Multipliers
    // ------------------------------------------------------------------

    /// Evaluates one period integration `out_traj = Phi_{0..T}(x0)` starting from arbitrary `x0`.
    pub fn evaluate_period_map_at(
        &self,
        params: &[f64],
        x0: &[f64],
        out_traj: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.validate_params_len(params)?;
        if x0.len() < self.n || out_traj.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape(
                "period map buffer length mismatch".into(),
            ));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            self.ensure_forward_cached(params, x0, false, wk)?;
            out_traj[..self.m_pts * self.n].copy_from_slice(&wk.x_traj[..self.m_pts * self.n]);
            Ok(())
        })
    }

    /// Applies the exact discrete monodromy tangent `out = Psi_T * v` at `(params, x0)`.
    pub fn apply_tangent_at(
        &self,
        params: &[f64],
        x0: &[f64],
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.validate_params_len(params)?;
        if x0.len() < self.n || v.len() < self.n || out.len() < self.n {
            return Err(CircuitError::Shape("tangent vector length mismatch".into()));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            self.ensure_forward_cached(params, x0, false, wk)?;
            self.propagate_tangent(v, out, wk);
            Ok(())
        })
    }

    /// Applies the exact discrete adjoint transpose `out = Psi_T^T * u` at `(params, x0)`.
    pub fn apply_tangent_transpose_at(
        &self,
        params: &[f64],
        x0: &[f64],
        u: &[f64],
        out: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.validate_params_len(params)?;
        if x0.len() < self.n || u.len() < self.n || out.len() < self.n {
            return Err(CircuitError::Shape(
                "transpose vector length mismatch".into(),
            ));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            self.ensure_forward_cached(params, x0, false, wk)?;
            let zt = std::mem::take(&mut wk.zero_traj);
            self.reverse_sweep(&zt, u, false, wk);
            wk.zero_traj = zt;
            out[..self.n].copy_from_slice(&wk.g_x0_open[..self.n]);
            Ok(())
        })
    }

    /// Computes all dynamic-state Floquet stability multipliers `(re, im)` of `Psi_T` at `(params, x0)`.
    pub fn floquet_multipliers(
        &self,
        params: &[f64],
        x0: &[f64],
    ) -> Result<Vec<(f64, f64)>, CircuitError> {
        self.validate_params_len(params)?;
        if x0.len() < self.n {
            return Err(CircuitError::Shape("x0 vector length mismatch".into()));
        }
        with_shooting_worker(|wk| {
            self.ensure_worker(wk);
            self.ensure_forward_cached(params, x0, true, wk)?;
            let _rho = self.compute_floquet_spectral_radius_cached(wk);
            Ok(wk.floquet_eigs.clone())
        })
    }

    // ------------------------------------------------------------------
    // First-Class Power Electronics Waveform Metrics & Cotangents
    // ------------------------------------------------------------------

    fn check_probe(&self, traj: &[f64], probe_idx: usize) -> Result<(), CircuitError> {
        if probe_idx >= self.n {
            return Err(CircuitError::Shape(format!(
                "probe unknown {probe_idx} out of range (unknowns={})",
                self.n
            )));
        }
        if traj.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape(format!(
                "trajectory buffer too short ({} < {})",
                traj.len(),
                self.m_pts * self.n
            )));
        }
        Ok(())
    }

    /// Time-weighted trapezoidal period average of `probe_idx` over `[0, T]`.
    pub fn period_mean(&self, traj: &[f64], probe_idx: usize) -> Result<f64, CircuitError> {
        self.check_probe(traj, probe_idx)?;
        let mut sum = 0.0;
        for (m, &w) in self.quad_weights.iter().enumerate() {
            sum += w * traj[m * self.n + probe_idx];
        }
        Ok(sum)
    }

    /// Time-weighted trapezoidal period RMS of `probe_idx` over `[0, T]`.
    pub fn period_rms(&self, traj: &[f64], probe_idx: usize) -> Result<f64, CircuitError> {
        self.check_probe(traj, probe_idx)?;
        let mut sum2 = 0.0;
        for (m, &w) in self.quad_weights.iter().enumerate() {
            let v = traj[m * self.n + probe_idx];
            sum2 += w * v * v;
        }
        Ok(sum2.sqrt())
    }

    /// Exact discrete peak-to-peak ripple `max - min` of `probe_idx` over `[0, T]`.
    pub fn period_ripple_pp(&self, traj: &[f64], probe_idx: usize) -> Result<f64, CircuitError> {
        self.check_probe(traj, probe_idx)?;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        Ok(vmax - vmin)
    }

    /// Smooth differentiable LogSumExp peak-to-peak ripple `(1/beta)*log(sum exp(beta*v)) + (1/beta)*log(sum exp(-beta*v))`.
    pub fn smooth_ripple_pp(
        &self,
        traj: &[f64],
        probe_idx: usize,
        beta: f64,
    ) -> Result<f64, CircuitError> {
        self.check_probe(traj, probe_idx)?;
        if !beta.is_finite() || beta <= 0.0 {
            return Err(CircuitError::Shape(
                "smooth_ripple_pp beta must be positive".into(),
            ));
        }
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let mut sum_hi = 0.0;
        let mut sum_lo = 0.0;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            sum_hi += (beta * (v - vmax)).exp();
            sum_lo += (beta * (vmin - v)).exp();
        }
        let smax = vmax + sum_hi.ln() / beta;
        let smin = vmin - sum_lo.ln() / beta;
        Ok(smax - smin)
    }

    /// Returns `ShootingPowerMetrics { mean, rms, min, max, ripple_pp }` for `probe_idx`.
    pub fn period_metrics(
        &self,
        traj: &[f64],
        probe_idx: usize,
    ) -> Result<ShootingPowerMetrics, CircuitError> {
        self.check_probe(traj, probe_idx)?;
        let mut mean = 0.0;
        let mut mean2 = 0.0;
        let mut min = f64::INFINITY;
        let mut max = f64::NEG_INFINITY;
        for (m, &w) in self.quad_weights.iter().enumerate() {
            let v = traj[m * self.n + probe_idx];
            mean += w * v;
            mean2 += w * v * v;
            min = min.min(v);
            max = max.max(v);
        }
        Ok(ShootingPowerMetrics {
            mean,
            rms: mean2.sqrt(),
            min,
            max,
            ripple_pp: max - min,
        })
    }

    /// Accumulates (`+= weight * d(period_mean)/d_traj`) into `cotangent` (`len >= m_pts * n`).
    pub fn add_period_mean_cotangent_into(
        &self,
        probe_idx: usize,
        weight: f64,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        if probe_idx >= self.n || cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape(
                "cotangent buffer shape mismatch".into(),
            ));
        }
        for (m, &w) in self.quad_weights.iter().enumerate() {
            cotangent[m * self.n + probe_idx] += weight * w;
        }
        Ok(())
    }

    /// Zeroes `cotangent` and writes `d(period_mean)/d_traj` into `cotangent`.
    pub fn period_mean_cotangent_into(
        &self,
        probe_idx: usize,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        if cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape("cotangent buffer too short".into()));
        }
        cotangent[..self.m_pts * self.n].fill(0.0);
        self.add_period_mean_cotangent_into(probe_idx, 1.0, cotangent)
    }

    /// Accumulates `+= weight * d(period_rms)/d_traj` into `cotangent`.
    pub fn add_period_rms_cotangent_into(
        &self,
        traj: &[f64],
        probe_idx: usize,
        weight: f64,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.check_probe(traj, probe_idx)?;
        if cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape("cotangent buffer too short".into()));
        }
        let rms = self.period_rms(traj, probe_idx)?;
        if rms <= 0.0 {
            return Ok(());
        }
        let scale = weight / rms;
        for (m, &w) in self.quad_weights.iter().enumerate() {
            cotangent[m * self.n + probe_idx] += scale * w * traj[m * self.n + probe_idx];
        }
        Ok(())
    }

    /// Zeroes `cotangent` and writes `d(period_rms)/d_traj` into `cotangent`.
    pub fn period_rms_cotangent_into(
        &self,
        traj: &[f64],
        probe_idx: usize,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        if cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape("cotangent buffer too short".into()));
        }
        cotangent[..self.m_pts * self.n].fill(0.0);
        self.add_period_rms_cotangent_into(traj, probe_idx, 1.0, cotangent)
    }

    /// Accumulates `+= weight * d(smooth_ripple_pp)/d_traj` into `cotangent`.
    pub fn add_smooth_ripple_cotangent_into(
        &self,
        traj: &[f64],
        probe_idx: usize,
        beta: f64,
        weight: f64,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        self.check_probe(traj, probe_idx)?;
        if cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape("cotangent buffer too short".into()));
        }
        if !beta.is_finite() || beta <= 0.0 {
            return Err(CircuitError::Shape(
                "smooth_ripple_pp beta must be positive".into(),
            ));
        }
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        let mut sum_hi = 0.0;
        let mut sum_lo = 0.0;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            sum_hi += (beta * (v - vmax)).exp();
            sum_lo += (beta * (vmin - v)).exp();
        }
        let inv_hi = 1.0 / sum_hi;
        let inv_lo = 1.0 / sum_lo;
        for m in 0..self.m_pts {
            let v = traj[m * self.n + probe_idx];
            let p_hi = (beta * (v - vmax)).exp() * inv_hi;
            let p_lo = (beta * (vmin - v)).exp() * inv_lo;
            cotangent[m * self.n + probe_idx] += weight * (p_hi - p_lo);
        }
        Ok(())
    }

    /// Zeroes `cotangent` and writes `d(smooth_ripple_pp)/d_traj` into `cotangent`.
    pub fn smooth_ripple_cotangent_into(
        &self,
        traj: &[f64],
        probe_idx: usize,
        beta: f64,
        cotangent: &mut [f64],
    ) -> Result<(), CircuitError> {
        if cotangent.len() < self.m_pts * self.n {
            return Err(CircuitError::Shape("cotangent buffer too short".into()));
        }
        cotangent[..self.m_pts * self.n].fill(0.0);
        self.add_smooth_ripple_cotangent_into(traj, probe_idx, beta, 1.0, cotangent)
    }
}

impl NonlinearNetlist {
    /// Compiles a Shooting Periodic Steady State plan for this netlist.
    pub fn compile_shooting_pss_plan(
        &self,
        config: &ShootingPssConfig,
    ) -> Result<ShootingPssPlan, CircuitError> {
        ShootingPssPlan::compile(self, config)
    }

    /// Adds an explicit symbolic `Waveform::Expr` voltage source sharing `time_sym` (`transient::time_symbol`)
    /// so smooth parameterized PWM duty-cycle sources differentiate cleanly in [`ShootingPssPlan`].
    pub fn add_vsrc_expr(
        &mut self,
        p: NodeId,
        n: NodeId,
        expr: ExprId,
        time_sym: SymbolId,
    ) -> usize {
        self.add_vsrc_waveform(p, n, Waveform::Expr { expr, time_sym })
    }

    /// Exposes the canonical arena symbol `t` used by `Waveform::Expr`.
    pub fn time_symbol_id(&mut self) -> SymbolId {
        crate::transient::time_symbol(self.arena())
    }

    /// Ensures a node voltage or expression helper builds smoothly without boilerplate.
    pub fn real_expr(&mut self, value: f64) -> Result<ExprId, CircuitError> {
        if !value.is_finite() {
            return Err(CircuitError::Shape(
                "expression value must be finite".into(),
            ));
        }
        self.f64_expr(value)
    }
}
