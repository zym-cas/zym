//! Autonomous oscillator Harmonic Balance (PSS) and exact $O(1)$ frequency/amplitude adjoints.
//!
//! Solves free-running oscillators without external periodic drives:
//! $$R(X, \omega_0; \mathbf{p}) = 0, \qquad e_{\text{ph}}^T X = X_{u_{\text{ref}}, s_1} = 0 \quad (X_{u_{\text{ref}}, c_1} > 0)$$
//! using a nonsingular diagonal phase-anchor bordered factorization
//! $A = J_X + \beta\, e_{\text{ph}} e_{\text{ph}}^T$ modifying only one existing diagonal slot of
//! [`SparseLuPlan`](zym_linalg::SparseLuPlan).
//!
//! Subsequent sensitivity calls [`AutonomousHbPlan::solve_freq_grad_into`] (1 transpose solve)
//! and [`AutonomousHbPlan::solve_vjp_into`] ($\le 2$ transpose solves) reuse the converged
//! factored matrix $A$ with zero extra LU factorizations and zero heap allocations once warm.

use std::cell::RefCell;
use std::collections::BTreeSet;
use std::f64::consts::TAU;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::dc_nonlinear::NonlinearNetlist;
use crate::dc_simd::RealKernel;
use crate::hb::{HarmonicBalancePlan, HbConfig, HbLinearSolver, LuTables};
use crate::hb_fft::default_samples;
use crate::hb_kernels::{hb_stamp_conversion, HbNlBlock};
use crate::transient::{
    InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod,
};
use crate::CircuitError;

static NEXT_AUTO_PLAN_ID: AtomicU64 = AtomicU64::new(1);

/// Warm-start / startup strategy for autonomous oscillator PSS.
#[derive(Clone, Debug, PartialEq)]
pub enum AutoStartup {
    /// Run a short fixed-step trapezoidal transient from DC + small asymmetry kick,
    /// detect the steady oscillation period from rising threshold crossings in the
    /// final cycles, extract the `H`-harmonic spectrum via DFT, and phase-align it.
    TransientFft {
        /// Transient stop time in seconds (`None` defaults to `32.0 / f0_hint_hz`).
        t_stop: Option<f64>,
        /// Number of uniform fixed steps (`>= 64`).
        n_steps: usize,
        /// Optional MNA unknown index to kick by `kick_v` at `t = 0`.
        kick_node: Option<u32>,
        /// Initial kick amplitude in Volts (`0.0` disables explicit kick).
        kick_v: f64,
    },
    /// User-supplied initial frequency `f0_hz` and harmonic spectrum `x_init` (`n_unknowns * (2H + 1)`).
    Guess {
        /// Initial oscillation frequency guess in Hz (`> 0`).
        f0_hz: f64,
        /// Initial harmonic spectrum `[u * K + j]`.
        x_init: Vec<f64>,
    },
}

impl AutoStartup {
    /// Default automatic transient-FFT startup (`32` nominal cycles, `4096` steps, `5 mV` kick).
    pub fn default_transient() -> Self {
        Self::TransientFft {
            t_stop: None,
            n_steps: 4096,
            kick_node: None,
            kick_v: 5.0e-3,
        }
    }
}

impl Default for AutoStartup {
    fn default() -> Self {
        Self::default_transient()
    }
}

/// Configuration for [`AutonomousHbPlan`].
#[derive(Clone, Debug)]
pub struct AutonomousHbConfig {
    /// Retained harmonic order `H >= 1` (`K = 2H + 1`).
    pub harmonics: usize,
    /// Nominal oscillation frequency hint in Hz (sets default transient window and fallback scale).
    pub f0_hint_hz: f64,
    /// Optional explicit phase-anchor MNA unknown (`None` picks the node with largest swing).
    pub phase_unknown: Option<u32>,
    /// Startup / anti-DC-collapse strategy.
    pub startup: AutoStartup,
    /// Maximum Newton-Raphson iterations per solve.
    pub max_iters: usize,
    /// Residual KCL infinity-norm convergence tolerance.
    pub abs_tol_i: f64,
    /// Phase-pinning / step absolute tolerance.
    pub abs_tol_v: f64,
    /// Relative step tolerance.
    pub rel_tol_v: f64,
    /// Minimum fundamental amplitude on `phase_unknown` guarded against DC collapse.
    pub min_amplitude: f64,
    /// Underlying Harmonic Balance compilation configuration.
    pub hb: HbConfig,
}

impl Default for AutonomousHbConfig {
    fn default() -> Self {
        Self::new(1.0e9, 7)
    }
}

impl AutonomousHbConfig {
    /// Creates an autonomous PSS configuration with nominal frequency `f0_hint_hz` and `harmonics`.
    pub fn new(f0_hint_hz: f64, harmonics: usize) -> Self {
        let mut hb = HbConfig::new(f0_hint_hz.max(1.0), harmonics);
        hb.linear_solver = HbLinearSolver::DirectSparse;
        hb.abs_tol_i = 1e-12;
        hb.abs_tol_v = 1e-11;
        hb.rel_tol_v = 1e-11;
        Self {
            harmonics,
            f0_hint_hz,
            phase_unknown: None,
            startup: AutoStartup::default_transient(),
            max_iters: 60,
            abs_tol_i: 1e-12,
            abs_tol_v: 1e-11,
            rel_tol_v: 1e-11,
            min_amplitude: 1e-4,
            hb,
        }
    }

    pub fn with_phase_unknown(mut self, unknown: u32) -> Self {
        self.phase_unknown = Some(unknown);
        self
    }

    pub fn with_startup(mut self, startup: AutoStartup) -> Self {
        self.startup = startup;
        self
    }

    pub fn with_max_iters(mut self, max_iters: usize) -> Self {
        self.max_iters = max_iters;
        self
    }

    pub fn with_min_amplitude(mut self, min_amplitude: f64) -> Self {
        self.min_amplitude = min_amplitude;
        self
    }
}

/// Scalar summary returned by zero-allocation autonomous PSS methods.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutonomousHbSummary {
    pub f_osc_hz: f64,
    pub omega0: f64,
    pub phase_unknown: u32,
    pub iterations: usize,
    pub residual_inf: f64,
    pub converged: bool,
}

/// Full result returned by [`AutonomousHbPlan::solve_single`].
#[derive(Clone, Debug)]
pub struct AutonomousHbResult {
    pub f_osc_hz: f64,
    pub omega0: f64,
    pub spectrum: Vec<f64>,
    pub phase_unknown: u32,
    pub iterations: usize,
    pub residual_inf: f64,
    pub converged: bool,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LinAutoSlot {
    pub(crate) coeff: u32,
    pub(crate) slot: u32,
    pub(crate) mult: f64,
}

pub(crate) struct AutoWorker {
    pub(crate) cached_plan_id: u64,
    pub(crate) cached_valid: bool,
    pub(crate) cached_params: Vec<f64>,
    pub(crate) cached_omega0: f64,
    pub(crate) cached_phase_u: usize,
    pub(crate) cached_beta: f64,
    pub(crate) cached_iters: usize,
    pub(crate) cached_res_inf: f64,
    ic_vec: Vec<f64>,
    all_probes: Vec<usize>,
    omega_buf: Vec<f64>,
    pub(crate) lin_coeff: Vec<f64>,
    b_dc: Vec<f64>,
    pub(crate) x: Vec<f64>,
    x_trial: Vec<f64>,
    pub(crate) x_bar_local: Vec<f64>,
    pub(crate) vt: Vec<f64>,
    pub(crate) tout: Vec<f64>,
    r: Vec<f64>,
    r_trial: Vec<f64>,
    pub(crate) j_omega: Vec<f64>,
    j_omega_trial: Vec<f64>,
    pub(crate) vals: Vec<f64>,
    pub(crate) vals_orig: Vec<f64>,
    pub(crate) inv: Vec<f64>,
    rhs: Vec<f64>,
    y1: Vec<f64>,
    y2: Vec<f64>,
    z1: Vec<f64>,
    pub(crate) z2: Vec<f64>,
    dx: Vec<f64>,
    pub(crate) tmp: Vec<f64>,
    spec: Vec<f64>,
    g0: Vec<f64>,
    gc: Vec<f64>,
    gs: Vec<f64>,
    lambda: Vec<f64>,
}

impl AutoWorker {
    pub(crate) fn new() -> Self {
        Self {
            cached_plan_id: 0,
            cached_valid: false,
            cached_params: Vec::new(),
            cached_omega0: 0.0,
            cached_phase_u: 0,
            cached_beta: 1.0,
            cached_iters: 0,
            cached_res_inf: 0.0,
            ic_vec: Vec::new(),
            all_probes: Vec::new(),
            omega_buf: Vec::new(),
            lin_coeff: Vec::new(),
            b_dc: Vec::new(),
            x: Vec::new(),
            x_trial: Vec::new(),
            x_bar_local: Vec::new(),
            vt: Vec::new(),
            tout: Vec::new(),
            r: Vec::new(),
            r_trial: Vec::new(),
            j_omega: Vec::new(),
            j_omega_trial: Vec::new(),
            vals: Vec::new(),
            vals_orig: Vec::new(),
            inv: Vec::new(),
            rhs: Vec::new(),
            y1: Vec::new(),
            y2: Vec::new(),
            z1: Vec::new(),
            z2: Vec::new(),
            dx: Vec::new(),
            tmp: Vec::new(),
            spec: Vec::new(),
            g0: Vec::new(),
            gc: Vec::new(),
            gs: Vec::new(),
            lambda: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure(
        &mut self,
        n: usize,
        n_hb: usize,
        h: usize,
        k: usize,
        n_slots: usize,
        vt_len: usize,
        tout_len: usize,
        lin_len: usize,
        n_params: usize,
    ) {
        let spec_conv = 2 * h + 1;
        let grow = |v: &mut Vec<f64>, len: usize| {
            if v.len() < len {
                v.resize(len, 0.0);
            }
        };
        if self.all_probes.len() < n {
            self.all_probes.resize(n, 0);
        }
        grow(&mut self.ic_vec, n);
        grow(&mut self.omega_buf, h + 1);
        grow(&mut self.lin_coeff, lin_len.max(1));
        grow(&mut self.b_dc, n);
        grow(&mut self.x, n_hb);
        grow(&mut self.x_trial, n_hb);
        grow(&mut self.x_bar_local, n_hb);
        grow(&mut self.vt, vt_len.max(1));
        grow(&mut self.tout, tout_len.max(1));
        grow(&mut self.r, n_hb);
        grow(&mut self.r_trial, n_hb);
        grow(&mut self.j_omega, n_hb);
        grow(&mut self.j_omega_trial, n_hb);
        grow(&mut self.vals, n_slots.max(1));
        grow(&mut self.vals_orig, n_slots.max(1));
        grow(&mut self.inv, n_hb);
        grow(&mut self.rhs, n_hb);
        grow(&mut self.y1, n_hb);
        grow(&mut self.y2, n_hb);
        grow(&mut self.z1, n_hb);
        grow(&mut self.z2, n_hb);
        grow(&mut self.dx, n_hb);
        grow(&mut self.tmp, n_hb);
        grow(&mut self.spec, k);
        grow(&mut self.g0, 1);
        grow(&mut self.gc, spec_conv);
        grow(&mut self.gs, spec_conv);
        grow(&mut self.lambda, n_hb);
        grow(&mut self.cached_params, n_params);
    }

    #[inline]
    pub(crate) fn matches_cache(&self, plan_id: u64, params: &[f64]) -> bool {
        self.cached_valid
            && self.cached_plan_id == plan_id
            && self.cached_params.len() >= params.len()
            && self.cached_params[..params.len()] == *params
    }
}

thread_local! {
    static AUTO_WORKER: RefCell<AutoWorker> = RefCell::new(AutoWorker::new());
}

fn with_auto_worker<T>(f: impl FnOnce(&mut AutoWorker) -> T) -> T {
    AUTO_WORKER.with(|cell| f(&mut cell.borrow_mut()))
}

/// Compiled Autonomous Oscillator Periodic Steady-State (PSS) plan.
#[derive(Clone)]
pub struct AutonomousHbPlan {
    plan_id: u64,
    hb: HarmonicBalancePlan,
    cfg: AutonomousHbConfig,
    n: usize,
    n_node_unknowns: usize,
    h: usize,
    k: usize,
    m: usize,
    n_hb: usize,
    default_kick_u: u32,
    auto_lu: LuTables,
    s1_diag_slot: Vec<Option<usize>>,
    diag_slots: Vec<u32>,
    auto_blocks: Vec<HbNlBlock>,
    lin_slots: Vec<LinAutoSlot>,
    reac_slots: Vec<LinAutoSlot>,
    tran_plan: Option<Arc<NonlinearTransientPlan>>,
}

impl AutonomousHbPlan {
    /// Compiles an autonomous oscillator HB PSS plan from `netlist` and `config`.
    pub fn compile(
        netlist: &NonlinearNetlist,
        config: &AutonomousHbConfig,
    ) -> Result<Self, CircuitError> {
        if !(config.f0_hint_hz.is_finite() && config.f0_hint_hz > 0.0) {
            return Err(CircuitError::Shape(
                "autonomous HB frequency hint must be finite and positive".into(),
            ));
        }
        if config.harmonics == 0 {
            return Err(CircuitError::Shape(
                "autonomous HB requires at least 1 harmonic".into(),
            ));
        }
        let mut hb_cfg = config.hb.clone();
        hb_cfg.f0 = config.f0_hint_hz;
        hb_cfg.harmonics = config.harmonics;
        hb_cfg.linear_solver = HbLinearSolver::DirectSparse;
        hb_cfg.abs_tol_i = config.abs_tol_i;
        hb_cfg.abs_tol_v = config.abs_tol_v;
        hb_cfg.rel_tol_v = config.rel_tol_v;
        if hb_cfg.n_samples.is_none() {
            hb_cfg.n_samples = Some(default_samples(config.harmonics));
        }

        let hb = HarmonicBalancePlan::compile(netlist, &hb_cfg)?;
        if hb.has_time_varying_waveforms() {
            return Err(CircuitError::Unsupported(
                "autonomous PSS forbids time-varying external waveforms; use HarmonicBalancePlan"
                    .into(),
            ));
        }

        let n = hb.unknowns();
        let h = hb.num_harmonics();
        let k = hb.spectrum_len();
        let m = hb.num_samples();
        let n_hb = n * k;
        let n_node_unknowns = (netlist.net().nodes() as usize).saturating_sub(1).min(n);

        if let Some(u) = config.phase_unknown {
            if u as usize >= n {
                return Err(CircuitError::Shape(format!(
                    "phase_unknown {u} out of range ({n} unknowns)"
                )));
            }
        }
        if let AutoStartup::Guess { f0_hz, ref x_init } = config.startup {
            if !(f0_hz.is_finite() && f0_hz > 0.0) {
                return Err(CircuitError::Shape(
                    "AutoStartup::Guess f0_hz must be finite and positive".into(),
                ));
            }
            if x_init.len() != n_hb {
                return Err(CircuitError::Shape(format!(
                    "AutoStartup::Guess x_init length {} does not match n_hb = {n_hb}",
                    x_init.len()
                )));
            }
        }

        let mut pattern: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n_hb];
        for stamp in hb.lin_stamps() {
            let rb = stamp.row as usize * k;
            let cb = stamp.col as usize * k;
            if !stamp.reactive {
                for j in 0..k {
                    pattern[rb + j].insert(cb + j);
                }
            } else {
                for kk in 1..=h {
                    pattern[rb + 2 * kk - 1].insert(cb + 2 * kk);
                    pattern[rb + 2 * kk].insert(cb + 2 * kk - 1);
                }
            }
        }
        for block in hb.blocks() {
            let rb = block.row as usize * k;
            let cb = block.col as usize * k;
            for i in 0..k {
                for j in 0..k {
                    pattern[rb + i].insert(cb + j);
                }
            }
        }
        if let Some(pu) = config.phase_unknown {
            // Ensure `(pu * k + 2, pu * k + 2)` (fundamental sine diagonal) exists
            // only for the designated phase anchor (never add zero diagonals to branch rows).
            pattern[pu as usize * k + 2].insert(pu as usize * k + 2);
        } else {
            for u in 0..n_node_unknowns {
                pattern[u * k + 2].insert(u * k + 2);
            }
        }
        for row in &mut pattern {
            // Guard isolated rows if any; avoid touching branch rows that already have off-diagonals.
            if row.is_empty() {
                return Err(CircuitError::Singular);
            }
        }

        let auto_lu = LuTables::compile(&pattern)?;
        let slot_of = auto_lu.slot_of();

        let mut s1_diag_slot = Vec::with_capacity(n);
        for u in 0..n {
            s1_diag_slot.push(slot_of.get(&(u * k + 2, u * k + 2)).copied());
        }

        let mut diag_slots = Vec::new();
        for row in 0..n_hb {
            if let Some(&slot) = slot_of.get(&(row, row)) {
                diag_slots.push(slot as u32);
            }
        }

        let mut auto_blocks = Vec::with_capacity(hb.blocks().len());
        for block in hb.blocks() {
            let rb = block.row as usize * k;
            let cb = block.col as usize * k;
            let mut slots = Vec::with_capacity(k * k);
            for i in 0..k {
                for j in 0..k {
                    let slot = slot_of.get(&(rb + i, cb + j)).copied().ok_or_else(|| {
                        CircuitError::Shape("missing nonlinear block LU slot".into())
                    })?;
                    slots.push(slot as u32);
                }
            }
            let mut cloned = block.clone();
            cloned.slots = slots;
            cloned.pre_diag.clear();
            cloned.pre_cs.clear();
            cloned.pre_sc.clear();
            auto_blocks.push(cloned);
        }

        let mut lin_slots = Vec::new();
        let mut reac_slots = Vec::new();
        for stamp in hb.lin_stamps() {
            let rb = stamp.row as usize * k;
            let cb = stamp.col as usize * k;
            if !stamp.reactive {
                for j in 0..k {
                    if let Some(&slot) = slot_of.get(&(rb + j, cb + j)) {
                        lin_slots.push(LinAutoSlot {
                            coeff: stamp.coeff_idx,
                            slot: slot as u32,
                            mult: 1.0,
                        });
                    }
                }
            } else {
                for kk in 1..=h {
                    let kf = kk as f64;
                    if let Some(&slot_cs) = slot_of.get(&(rb + 2 * kk - 1, cb + 2 * kk)) {
                        reac_slots.push(LinAutoSlot {
                            coeff: stamp.coeff_idx,
                            slot: slot_cs as u32,
                            mult: kf,
                        });
                    }
                    if let Some(&slot_sc) = slot_of.get(&(rb + 2 * kk, cb + 2 * kk - 1)) {
                        reac_slots.push(LinAutoSlot {
                            coeff: stamp.coeff_idx,
                            slot: slot_sc as u32,
                            mult: -kf,
                        });
                    }
                }
            }
        }

        let t_cfg = TransientConfig {
            method: TransientMethod::Trapezoidal,
            ic: InitialCondition::DcOp,
            abs_tol_v: 1e-8,
            rel_tol_v: 1e-5,
            abs_tol_i: 1e-10,
            ..TransientConfig::default()
        };
        let tran_plan = NonlinearTransientPlan::compile(netlist, t_cfg)
            .ok()
            .map(Arc::new);

        let default_kick_u = hb
            .nl_nodes()
            .iter()
            .copied()
            .find(|&u| (u as usize) < n_node_unknowns)
            .unwrap_or(0);

        Ok(Self {
            plan_id: NEXT_AUTO_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            hb,
            cfg: config.clone(),
            n,
            n_node_unknowns,
            h,
            k,
            m,
            n_hb,
            default_kick_u,
            auto_lu,
            s1_diag_slot,
            diag_slots,
            auto_blocks,
            lin_slots,
            reac_slots,
            tran_plan,
        })
    }

    #[inline]
    pub fn unknowns(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn harmonics(&self) -> usize {
        self.h
    }

    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    #[inline]
    pub fn total_unknowns(&self) -> usize {
        self.n_hb
    }

    #[inline]
    pub fn n_params(&self) -> usize {
        self.hb.param_names().len()
    }

    pub fn param_names(&self) -> &[String] {
        self.hb.param_names()
    }

    #[inline]
    pub(crate) fn hb_plan(&self) -> &HarmonicBalancePlan {
        &self.hb
    }

    #[inline]
    pub(crate) fn auto_lu(&self) -> &LuTables {
        &self.auto_lu
    }

    #[inline]
    pub(crate) fn plan_id(&self) -> u64 {
        self.plan_id
    }

    #[inline]
    pub fn node_unknowns(&self) -> usize {
        self.n_node_unknowns
    }

    /// Evaluates `R(x, omega0)` and exact frequency derivative `J_omega = dR/d(omega0)`
    /// into caller-provided buffers with zero extra FFTs and zero allocations.
    #[allow(clippy::too_many_arguments)]
    fn eval_residual_and_jomega(
        &self,
        params: &[f64],
        lin_coeff: &[f64],
        b_dc: &[f64],
        x: &[f64],
        omega0: f64,
        omega_buf: &mut [f64],
        vt: &mut [f64],
        tout: &mut [f64],
        spec: &mut [f64],
        r: &mut [f64],
        j_omega: &mut [f64],
    ) -> Result<(), CircuitError> {
        let (k, h, m) = (self.k, self.h, self.m);
        omega_buf[0] = 0.0;
        for kk in 1..=h {
            omega_buf[kk] = kk as f64 * omega0;
        }
        r[..self.n_hb].fill(0.0);
        j_omega[..self.n_hb].fill(0.0);

        for stamp in self.hb.lin_stamps() {
            let rb = stamp.row as usize * k;
            let cb = stamp.col as usize * k;
            let c = lin_coeff[stamp.coeff_idx as usize];
            if !stamp.reactive {
                for j in 0..k {
                    r[rb + j] += c * x[cb + j];
                }
            } else {
                for kk in 1..=h {
                    let kf = kk as f64;
                    let wk = kf * omega0;
                    let xc = x[cb + 2 * kk - 1];
                    let xs = x[cb + 2 * kk];
                    r[rb + 2 * kk - 1] += wk * c * xs;
                    r[rb + 2 * kk] -= wk * c * xc;
                    j_omega[rb + 2 * kk - 1] += kf * c * xs;
                    j_omega[rb + 2 * kk] -= kf * c * xc;
                }
            }
        }

        if !self.hb.nl_specs().is_empty() {
            self.hb.eval_time_state_with_x_into(params, x, vt, tout)?;
            let fft = self.hb.fft_scalar();
            for nl in self.hb.nl_specs() {
                fft.dft_from_time(&tout[nl.value_out as usize * m..][..m], &mut spec[..k]);
                if !nl.reactive {
                    for &(row, sign) in &nl.rows {
                        let rb = row as usize * k;
                        for i in 0..k {
                            r[rb + i] += sign * spec[i];
                        }
                    }
                } else {
                    for &(row, sign) in &nl.rows {
                        let rb = row as usize * k;
                        for kk in 1..=h {
                            let kf = kk as f64;
                            let wk = kf * omega0;
                            let qc = spec[2 * kk - 1];
                            let qs = spec[2 * kk];
                            r[rb + 2 * kk - 1] += sign * wk * qs;
                            r[rb + 2 * kk] -= sign * wk * qc;
                            j_omega[rb + 2 * kk - 1] += sign * kf * qs;
                            j_omega[rb + 2 * kk] -= sign * kf * qc;
                        }
                    }
                }
            }
        }

        for u in 0..self.n {
            r[u * k] -= b_dc[u];
        }
        Ok(())
    }

    /// Assembles the bordered phase-anchored Jacobian `A = J_X + beta e_ph e_ph^T`
    /// into `wk.vals`, saves a copy in `wk.vals_orig`, and returns `beta`.
    fn assemble_bordered_jacobian(&self, omega0: f64, phase_u: usize, wk: &mut AutoWorker) -> f64 {
        let n_slots = self.auto_lu.plan.n_slots;
        let vals = &mut wk.vals[..n_slots];
        vals.fill(0.0);
        for s in &self.lin_slots {
            vals[s.slot as usize] += s.mult * wk.lin_coeff[s.coeff as usize];
        }
        for s in &self.reac_slots {
            vals[s.slot as usize] += omega0 * s.mult * wk.lin_coeff[s.coeff as usize];
        }
        let m = self.m;
        let spec_conv = 2 * self.h + 1;
        let fft = self.hb.fft_scalar();
        for deriv in self.hb.derivs() {
            let src = &wk.tout[deriv.out_idx as usize * m..][..m];
            fft.dft_for_conversion(
                src,
                &mut wk.g0[..1],
                &mut wk.gc[..spec_conv],
                &mut wk.gs[..spec_conv],
            );
            hb_stamp_conversion(
                RealKernel::Scalar,
                1,
                self.h,
                &wk.g0[..1],
                &wk.gc[..spec_conv],
                &wk.gs[..spec_conv],
                &wk.omega_buf[..=self.h],
                &self.auto_blocks,
                &deriv.targets,
                deriv.reactive,
                vals,
            );
        }
        let mut max_diag = 0.0f64;
        for &slot in &self.diag_slots {
            let v = vals[slot as usize].abs();
            if v > max_diag {
                max_diag = v;
            }
        }
        let beta = max_diag.max(1.0);
        let ph_slot =
            self.s1_diag_slot[phase_u].expect("phase_unknown must have an s1 diagonal slot");
        vals[ph_slot] += beta;
        wk.vals_orig[..n_slots].copy_from_slice(vals);
        beta
    }

    /// Rotates every unknown's spectrum `x` in time so `x[phase_u, s_1] == 0` and
    /// `x[phase_u, c_1] >= 0`.
    fn rotate_phase_align(&self, phase_u: usize, x: &mut [f64]) {
        let k = self.k;
        let c1 = x[phase_u * k + 1];
        let s1 = x[phase_u * k + 2];
        let r1 = c1.hypot(s1);
        if r1 == 0.0 {
            return;
        }
        let theta = s1.atan2(c1);
        for u in 0..self.n {
            let base = u * k;
            for kk in 1..=self.h {
                let ang = kk as f64 * theta;
                let (sa, ca) = ang.sin_cos();
                let ck = x[base + 2 * kk - 1];
                let sk = x[base + 2 * kk];
                x[base + 2 * kk - 1] = ck * ca + sk * sa;
                x[base + 2 * kk] = -ck * sa + sk * ca;
            }
        }
        x[phase_u * k + 2] = 0.0;
    }

    /// Computes initial `(omega0, phase_u, x)` using `AutoStartup::TransientFft`.
    fn startup_transient_fft(
        &self,
        params: &[f64],
        t_stop: Option<f64>,
        n_steps: usize,
        kick_node: Option<u32>,
        kick_v: f64,
        wk: &mut AutoWorker,
    ) -> Result<(f64, usize), CircuitError> {
        let tran = self.tran_plan.as_ref().ok_or_else(|| {
            CircuitError::Unsupported(
                "AutoStartup::TransientFft unavailable because transient compilation failed".into(),
            )
        })?;
        let n = self.n;
        if let Some(kn) = kick_node {
            if kn as usize >= n {
                return Err(CircuitError::Shape(format!(
                    "kick_node {kn} out of range ({n} unknowns)"
                )));
            }
        }
        let steps = n_steps.max(64);
        let t_end = t_stop.unwrap_or_else(|| 32.0 / self.cfg.f0_hint_hz.max(1.0));
        if !(t_end.is_finite() && t_end > 0.0) {
            return Err(CircuitError::Shape(
                "transient t_stop must be positive".into(),
            ));
        }

        // Compute DC operating point and apply small asymmetry kick.
        if !self
            .hb
            .eval_dc_warm_start_single(params, &mut wk.x[..self.n_hb])
        {
            wk.x[..self.n_hb].fill(0.0);
        }
        for u in 0..n {
            wk.ic_vec[u] = wk.x[u * self.k];
        }
        let kick_u = kick_node.unwrap_or(self.default_kick_u) as usize;
        wk.ic_vec[kick_u] += kick_v;

        for u in 0..n {
            wk.all_probes[u] = u;
        }
        let (values, stats) = tran.solve_fixed_step_explicit(
            params,
            &wk.ic_vec[..n],
            t_end,
            steps,
            &wk.all_probes[..n],
        )?;
        if stats.failed != 0 || stats.nan_count != 0 {
            return Err(CircuitError::Unsupported(
                "TransientFft startup failed during transient integration".into(),
            ));
        }

        let stride = steps + 1;
        let tail_start = (steps * 3) / 5;
        let phase_u = match self.cfg.phase_unknown {
            Some(u) => u as usize,
            None => {
                let search_n = self.n_node_unknowns.max(1);
                let mut best_u = 0usize;
                let mut best_pp = -1.0f64;
                for u in 0..search_n {
                    let tr = &values[u * stride..(u + 1) * stride];
                    let mut lo = f64::INFINITY;
                    let mut hi = f64::NEG_INFINITY;
                    for &v in &tr[tail_start..] {
                        lo = lo.min(v);
                        hi = hi.max(v);
                    }
                    let pp = hi - lo;
                    if pp > best_pp {
                        best_pp = pp;
                        best_u = u;
                    }
                }
                best_u
            }
        };

        let ref_tr = &values[phase_u * stride..(phase_u + 1) * stride];
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &ref_tr[tail_start..] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        let pp = hi - lo;
        if !(pp.is_finite() && pp > 1e-6) {
            return Err(CircuitError::Unsupported(format!(
                "TransientFft startup saw no sustained oscillation on unknown {phase_u} (Vpp={pp:.3e})"
            )));
        }
        let mid = 0.5 * (lo + hi);
        let half_start = steps / 2;
        let mut prev_t: Option<f64> = None;
        let mut last_pair: Option<(f64, f64)> = None;
        let dt = t_end / steps as f64;
        for s in half_start..steps {
            let v0 = ref_tr[s] - mid;
            let v1 = ref_tr[s + 1] - mid;
            if v0 <= 0.0 && v1 > 0.0 {
                let frac = -v0 / (v1 - v0);
                let t_cross = (s as f64 + frac) * dt;
                if let Some(ta) = prev_t {
                    last_pair = Some((ta, t_cross));
                }
                prev_t = Some(t_cross);
            }
        }
        let (t_a, t_b) = last_pair.ok_or_else(|| {
            CircuitError::Unsupported(
                "TransientFft startup did not observe two full oscillation cycles in second half"
                    .into(),
            )
        })?;
        let period = t_b - t_a;
        if !(period.is_finite() && period > 0.0) {
            return Err(CircuitError::Unsupported(
                "TransientFft startup measured non-positive period".into(),
            ));
        }

        // Resample [t_a, t_b) uniformly onto `m` HB samples and transform to H harmonics.
        let m = self.m;
        let k = self.k;
        let fft = self.hb.fft_scalar();
        for u in 0..n {
            let tr = &values[u * stride..(u + 1) * stride];
            let mut time_m = &mut wk.tmp[..0];
            let _ = &mut time_m;
            for q in 0..m {
                let tq = t_a + (q as f64) * period / (m as f64);
                let fidx = (tq / dt).clamp(0.0, (steps - 1) as f64);
                let i0 = fidx.floor() as usize;
                let alpha = fidx - i0 as f64;
                wk.rhs[q] = tr[i0] * (1.0 - alpha) + tr[i0 + 1] * alpha;
            }
            fft.dft_from_time(&wk.rhs[..m], &mut wk.x[u * k..(u + 1) * k]);
        }
        self.rotate_phase_align(phase_u, &mut wk.x[..self.n_hb]);

        Ok((TAU / period, phase_u))
    }

    /// Core zero-alloc autonomous Newton solver operating inside `wk`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_core(
        &self,
        params: &[f64],
        init_omega0: f64,
        phase_u: usize,
        wk: &mut AutoWorker,
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let n_params = self.hb.param_names().len();
        let n_hb = self.n_hb;
        let n_slots = self.auto_lu.plan.n_slots;
        let k = self.k;
        let ph_s1 = phase_u * k + 2;
        let ph_c1 = phase_u * k + 1;

        self.hb
            .fill_lin_coeff_single(params, &mut wk.lin_coeff[..2 * self.hb.n_lin()]);
        self.hb
            .fill_static_dc_b_into(params, &mut wk.b_dc[..self.n]);

        let mut omega0 = init_omega0;
        self.rotate_phase_align(phase_u, &mut wk.x[..n_hb]);
        let amp0 = wk.x[ph_c1].abs();
        if amp0 < self.cfg.min_amplitude * 0.1 {
            return Err(CircuitError::Unsupported(format!(
                "initial oscillation amplitude {amp0:.3e} below floor (DC equilibrium?)"
            )));
        }

        let mut iters = 0usize;
        let mut converged = false;
        let mut res_inf;

        loop {
            self.eval_residual_and_jomega(
                params,
                &wk.lin_coeff,
                &wk.b_dc,
                &wk.x[..n_hb],
                omega0,
                &mut wk.omega_buf,
                &mut wk.vt,
                &mut wk.tout,
                &mut wk.spec,
                &mut wk.r[..n_hb],
                &mut wk.j_omega[..n_hb],
            )?;

            res_inf = wk.r[..n_hb].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let c_ph = -wk.x[ph_s1];
            if !res_inf.is_finite() {
                return Err(CircuitError::Singular);
            }
            if res_inf < self.cfg.abs_tol_i && c_ph.abs() < self.cfg.abs_tol_v {
                converged = true;
                break;
            }
            if iters >= self.cfg.max_iters {
                break;
            }

            let beta = self.assemble_bordered_jacobian(omega0, phase_u, wk);
            if !self
                .auto_lu
                .plan
                .factor_f64_into(&mut wk.vals[..n_slots], &mut wk.inv[..n_hb])
            {
                return Err(CircuitError::Singular);
            }

            // Solve A y_1 = -R + beta c_ph e_ph  and  A y_2 = J_omega.
            for i in 0..n_hb {
                wk.rhs[i] = -wk.r[i];
            }
            wk.rhs[ph_s1] += beta * c_ph;
            self.auto_lu.plan.solve_factored_f64_into(
                &wk.vals[..n_slots],
                &wk.inv[..n_hb],
                &wk.rhs[..n_hb],
                &mut wk.y1[..n_hb],
                &mut wk.tmp[..n_hb],
            );
            self.auto_lu.plan.solve_factored_f64_into(
                &wk.vals[..n_slots],
                &wk.inv[..n_hb],
                &wk.j_omega[..n_hb],
                &mut wk.y2[..n_hb],
                &mut wk.tmp[..n_hb],
            );

            let y2_ph = wk.y2[ph_s1];
            if !y2_ph.is_finite() || y2_ph.abs() < 1e-300 {
                return Err(CircuitError::Singular);
            }
            let mut d_omega = (wk.y1[ph_s1] - c_ph) / y2_ph;
            for i in 0..n_hb {
                wk.dx[i] = wk.y1[i] - d_omega * wk.y2[i];
            }

            // 1-step iterative refinement if bordered linear residual exceeds 1e-11.
            {
                wk.rhs[..n_hb].copy_from_slice(&wk.r[..n_hb]);
                for i in 0..n_hb {
                    wk.rhs[i] = -wk.rhs[i] - wk.j_omega[i] * d_omega;
                }
                for &(r, c, slot) in &self.auto_lu.plan.input_map {
                    let mut entry = wk.vals_orig[slot];
                    if r == ph_s1 && c == ph_s1 {
                        entry -= beta;
                    }
                    wk.rhs[r] -= entry * wk.dx[c];
                }
                let r_lin_inf = wk.rhs[..n_hb]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                let r_ph = c_ph - wk.dx[ph_s1];
                if r_lin_inf > 1e-11 * res_inf.max(1.0) || r_ph.abs() > 1e-12 {
                    wk.rhs[ph_s1] += beta * r_ph;
                    self.auto_lu.plan.solve_factored_f64_into(
                        &wk.vals[..n_slots],
                        &wk.inv[..n_hb],
                        &wk.rhs[..n_hb],
                        &mut wk.y1[..n_hb],
                        &mut wk.tmp[..n_hb],
                    );
                    let dd_omega = (wk.y1[ph_s1] - r_ph) / y2_ph;
                    if dd_omega.is_finite() {
                        d_omega += dd_omega;
                        for i in 0..n_hb {
                            wk.dx[i] += wk.y1[i] - dd_omega * wk.y2[i];
                        }
                    }
                }
            }

            // Damping with anti-DC-collapse amplitude + positive frequency guards.
            let amp_cur = wk.x[ph_c1];
            let merit_cur = res_inf + c_ph.abs();
            let mut alpha = 1.0f64;
            let mut accepted = false;
            let mut omega_next = omega0;
            let mut dx_inf = 0.0f64;
            let mut x_inf = 0.0f64;

            for _ls in 0..12 {
                let w_try = omega0 + alpha * d_omega;
                if !(w_try.is_finite() && w_try > 0.25 * omega0) {
                    alpha *= 0.5;
                    continue;
                }
                let amp_try = wk.x[ph_c1] + alpha * wk.dx[ph_c1];
                if !amp_try.is_finite()
                    || amp_try < 0.5 * amp_cur
                    || amp_try < self.cfg.min_amplitude
                {
                    alpha *= 0.5;
                    continue;
                }
                for i in 0..n_hb {
                    wk.x_trial[i] = wk.x[i] + alpha * wk.dx[i];
                }
                self.eval_residual_and_jomega(
                    params,
                    &wk.lin_coeff,
                    &wk.b_dc,
                    &wk.x_trial[..n_hb],
                    w_try,
                    &mut wk.omega_buf,
                    &mut wk.vt,
                    &mut wk.tout,
                    &mut wk.spec,
                    &mut wk.r_trial[..n_hb],
                    &mut wk.j_omega_trial[..n_hb],
                )?;
                let res_try = wk.r_trial[..n_hb]
                    .iter()
                    .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                let ph_try = wk.x_trial[ph_s1].abs();
                let merit_try = res_try + ph_try;
                if merit_try.is_finite()
                    && (merit_try < merit_cur * (1.0 - 1e-4 * alpha) || merit_try < 1e-10)
                {
                    dx_inf = wk.dx[..n_hb]
                        .iter()
                        .fold(0.0f64, |acc, &v| acc.max((alpha * v).abs()));
                    x_inf = wk.x_trial[..n_hb]
                        .iter()
                        .fold(0.0f64, |acc, &v| acc.max(v.abs()));
                    wk.x[..n_hb].copy_from_slice(&wk.x_trial[..n_hb]);
                    omega_next = w_try;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }

            if !accepted {
                // Accept smallest non-collapsing step if residual was not reduced in 12 halvings
                //? Only if well-posed, otherwise exit unconverged cleanly.
                let w_try = omega0 + alpha * d_omega;
                let amp_try = wk.x[ph_c1] + alpha * wk.dx[ph_c1];
                if w_try.is_finite()
                    && w_try > 0.25 * omega0
                    && amp_try >= 0.5 * amp_cur
                    && amp_try >= self.cfg.min_amplitude
                {
                    for i in 0..n_hb {
                        wk.x[i] += alpha * wk.dx[i];
                    }
                    omega_next = w_try;
                } else {
                    break;
                }
            }

            omega0 = omega_next;
            iters += 1;

            // Step-based exit check once residual is already close to tolerance.
            if dx_inf > 0.0
                && dx_inf < self.cfg.abs_tol_v + self.cfg.rel_tol_v * x_inf
                && (alpha * d_omega).abs() <= self.cfg.rel_tol_v * omega0
                && res_inf < self.cfg.abs_tol_i * 100.0
            {
                // Verify exact converged residual at the updated point on next loop check.
                continue;
            }
        }

        // Always leave exact converged state `(X*, omega0*)` and its factored bordered matrix `A`
        // cached inside `AutoWorker` so subsequent adjoint calls require 0 extra LU factorizations.
        let mut beta = 1.0;
        if converged {
            self.eval_residual_and_jomega(
                params,
                &wk.lin_coeff,
                &wk.b_dc,
                &wk.x[..n_hb],
                omega0,
                &mut wk.omega_buf,
                &mut wk.vt,
                &mut wk.tout,
                &mut wk.spec,
                &mut wk.r[..n_hb],
                &mut wk.j_omega[..n_hb],
            )?;
            res_inf = wk.r[..n_hb].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            beta = self.assemble_bordered_jacobian(omega0, phase_u, wk);
            if !self
                .auto_lu
                .plan
                .factor_f64_into(&mut wk.vals[..n_slots], &mut wk.inv[..n_hb])
            {
                return Err(CircuitError::Singular);
            }
        }

        wk.cached_plan_id = self.plan_id;
        wk.cached_valid = converged;
        if n_params > 0 {
            wk.cached_params[..n_params].copy_from_slice(&params[..n_params]);
        }
        wk.cached_omega0 = omega0;
        wk.cached_phase_u = phase_u;
        wk.cached_beta = beta;
        wk.cached_iters = iters;
        wk.cached_res_inf = res_inf;

        Ok(AutonomousHbSummary {
            f_osc_hz: omega0 / TAU,
            omega0,
            phase_unknown: phase_u as u32,
            iterations: iters,
            residual_inf: res_inf,
            converged,
        })
    }

    pub(crate) fn ensure_worker_buffers(&self, wk: &mut AutoWorker) {
        wk.ensure(
            self.n,
            self.n_hb,
            self.h,
            self.k,
            self.auto_lu.plan.n_slots,
            self.hb.nl_nodes().len() * self.m,
            self.hb.nl_n_outs() * self.m,
            2 * self.hb.n_lin(),
            self.hb.param_names().len(),
        );
    }

    /// Runs the configured startup + Newton solve (zero allocations for `AutoStartup::Guess`).
    pub fn solve_into(
        &self,
        params: &[f64],
        out_spectrum: &mut [f64],
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let n_params = self.hb.param_names().len();
        if params.len() < n_params {
            return Err(CircuitError::Shape(format!(
                "expected {n_params} parameter values, got {}",
                params.len()
            )));
        }
        if out_spectrum.len() < self.n_hb {
            return Err(CircuitError::Shape(format!(
                "out_spectrum length {} < n_hb = {}",
                out_spectrum.len(),
                self.n_hb
            )));
        }
        let params = &params[..n_params];
        with_auto_worker(|wk| {
            self.ensure_worker_buffers(wk);
            let (init_omega0, phase_u) = match &self.cfg.startup {
                AutoStartup::TransientFft {
                    t_stop,
                    n_steps,
                    kick_node,
                    kick_v,
                } => {
                    self.startup_transient_fft(params, *t_stop, *n_steps, *kick_node, *kick_v, wk)?
                }
                AutoStartup::Guess { f0_hz, x_init } => {
                    wk.x[..self.n_hb].copy_from_slice(x_init);
                    let phase_u = match self.cfg.phase_unknown {
                        Some(u) => u as usize,
                        None => self.pick_dominant_node(&wk.x[..self.n_hb]),
                    };
                    (TAU * *f0_hz, phase_u)
                }
            };
            let summary = self.solve_core(params, init_omega0, phase_u, wk)?;
            out_spectrum[..self.n_hb].copy_from_slice(&wk.x[..self.n_hb]);
            Ok(summary)
        })
    }

    /// Runs autonomous PSS from an explicit caller-provided guess without heap allocations.
    pub fn solve_with_guess_into(
        &self,
        params: &[f64],
        f0_guess_hz: f64,
        x_init: &[f64],
        phase_unknown: Option<u32>,
        out_spectrum: &mut [f64],
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let n_params = self.hb.param_names().len();
        if params.len() < n_params {
            return Err(CircuitError::Shape(format!(
                "expected {n_params} parameter values, got {}",
                params.len()
            )));
        }
        if x_init.len() != self.n_hb || out_spectrum.len() < self.n_hb {
            return Err(CircuitError::Shape(format!(
                "spectrum slices must match n_hb = {}",
                self.n_hb
            )));
        }
        if !(f0_guess_hz.is_finite() && f0_guess_hz > 0.0) {
            return Err(CircuitError::Shape("f0_guess_hz must be positive".into()));
        }
        let params = &params[..n_params];
        with_auto_worker(|wk| {
            self.ensure_worker_buffers(wk);
            wk.x[..self.n_hb].copy_from_slice(x_init);
            let phase_u = match phase_unknown.or(self.cfg.phase_unknown) {
                Some(u) => {
                    let uu = u as usize;
                    if uu >= self.n {
                        return Err(CircuitError::Shape("phase_unknown out of range".into()));
                    }
                    uu
                }
                None => self.pick_dominant_node(&wk.x[..self.n_hb]),
            };
            let summary = self.solve_core(params, TAU * f0_guess_hz, phase_u, wk)?;
            out_spectrum[..self.n_hb].copy_from_slice(&wk.x[..self.n_hb]);
            Ok(summary)
        })
    }

    /// Allocating convenience wrapper returning [`AutonomousHbResult`].
    pub fn solve_single(&self, params: &[f64]) -> Result<AutonomousHbResult, CircuitError> {
        let mut spectrum = vec![0.0; self.n_hb];
        let summary = self.solve_into(params, &mut spectrum)?;
        Ok(AutonomousHbResult {
            f_osc_hz: summary.f_osc_hz,
            omega0: summary.omega0,
            spectrum,
            phase_unknown: summary.phase_unknown,
            iterations: summary.iterations,
            residual_inf: summary.residual_inf,
            converged: summary.converged,
        })
    }

    /// Sequential parameter tuning sweep (`V_tune -> f_osc(V_tune)`), warm-starting each
    /// point from the preceding converged limit cycle. Returns the number of converged points.
    pub fn solve_sweep_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out_f_osc_hz: &mut [f64],
        mut out_spectra: Option<&mut [f64]>,
        mut out_converged: Option<&mut [bool]>,
    ) -> Result<usize, CircuitError> {
        let n_params = self.hb.param_names().len();
        if corners.len() < n_corners * n_params {
            return Err(CircuitError::Shape(format!(
                "expected {} corner parameter values, got {}",
                n_corners * n_params,
                corners.len()
            )));
        }
        if out_f_osc_hz.len() < n_corners {
            return Err(CircuitError::Shape("out_f_osc_hz too short".into()));
        }
        if let Some(ref sp) = out_spectra {
            if sp.len() < n_corners * self.n_hb {
                return Err(CircuitError::Shape("out_spectra too short".into()));
            }
        }
        if let Some(ref cv) = out_converged {
            if cv.len() < n_corners {
                return Err(CircuitError::Shape("out_converged too short".into()));
            }
        }

        let mut converged_count = 0usize;
        let mut prev_summary: Option<AutonomousHbSummary> = None;
        with_auto_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker_buffers(wk);
            for ci in 0..n_corners {
                let row = &corners[ci * n_params..(ci + 1) * n_params];
                let summary = match prev_summary {
                    Some(prev) if prev.converged => {
                        self.solve_core(row, prev.omega0, prev.phase_unknown as usize, wk)?
                    }
                    _ => {
                        let (init_w, ph) = match &self.cfg.startup {
                            AutoStartup::TransientFft {
                                t_stop,
                                n_steps,
                                kick_node,
                                kick_v,
                            } => self.startup_transient_fft(
                                row, *t_stop, *n_steps, *kick_node, *kick_v, wk,
                            )?,
                            AutoStartup::Guess { f0_hz, x_init } => {
                                wk.x[..self.n_hb].copy_from_slice(x_init);
                                let ph = match self.cfg.phase_unknown {
                                    Some(u) => u as usize,
                                    None => self.pick_dominant_node(&wk.x[..self.n_hb]),
                                };
                                (TAU * *f0_hz, ph)
                            }
                        };
                        self.solve_core(row, init_w, ph, wk)?
                    }
                };
                out_f_osc_hz[ci] = summary.f_osc_hz;
                if let Some(ref mut sp) = out_spectra {
                    sp[ci * self.n_hb..(ci + 1) * self.n_hb].copy_from_slice(&wk.x[..self.n_hb]);
                }
                if let Some(ref mut cv) = out_converged {
                    cv[ci] = summary.converged;
                }
                if summary.converged {
                    converged_count += 1;
                }
                prev_summary = Some(summary);
            }
            Ok(())
        })?;
        Ok(converged_count)
    }

    /// Exact $O(1)$ frequency gradient $\nabla_{\mathbf{p}} f_{\text{osc}}$ using **only
    /// one transpose triangular solve** $A^T z_2 = e_{\text{ph}}$ on the already-factored
    /// bordered matrix $A$.
    ///
    /// If the preceding `solve_into` / `solve_with_guess_into` already converged at the exact
    /// same `params`, zero extra Newton iterations and zero extra LU factorizations occur;
    /// otherwise `solve_into` runs first.
    /// Zero heap allocations once warm.
    pub fn solve_freq_grad_into(
        &self,
        params: &[f64],
        out_spectrum: &mut [f64],
        out_grad: &mut [f64],
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let n_params = self.hb.param_names().len();
        if params.len() < n_params {
            return Err(CircuitError::Shape("params slice too short".into()));
        }
        if out_spectrum.len() < self.n_hb || out_grad.len() < n_params {
            return Err(CircuitError::Shape("output buffer too short".into()));
        }
        let params = &params[..n_params];
        let summary = self.ensure_solved_for(params, out_spectrum)?;
        if !summary.converged {
            out_grad[..n_params].fill(0.0);
            return Ok(summary);
        }
        with_auto_worker(|wk| {
            self.compute_vjp_from_cached(params, None, 1.0, out_grad, wk)?;
            Ok(summary)
        })
    }

    /// Exact $O(1)$ total VJP for arbitrary scalar loss $L(X^*, f_{\text{osc}})$ given upstream
    /// cotangents `(x_bar, f_osc_bar)`. Reuses the converged factored `A` ($\le 2$ transpose
    /// triangular solves, zero extra LU factorizations, zero heap allocations once warm).
    pub fn solve_vjp_into(
        &self,
        params: &[f64],
        x_bar: &[f64],
        f_osc_bar: f64,
        out_spectrum: &mut [f64],
        out_grad: &mut [f64],
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let n_params = self.hb.param_names().len();
        if params.len() < n_params {
            return Err(CircuitError::Shape("params slice too short".into()));
        }
        if x_bar.len() != self.n_hb || out_spectrum.len() < self.n_hb || out_grad.len() < n_params {
            return Err(CircuitError::Shape("VJP buffer length mismatch".into()));
        }
        let params = &params[..n_params];
        let summary = self.ensure_solved_for(params, out_spectrum)?;
        if !summary.converged {
            out_grad[..n_params].fill(0.0);
            return Ok(summary);
        }
        with_auto_worker(|wk| {
            let x_nonzero = x_bar.iter().any(|&v| v != 0.0);
            if x_nonzero {
                wk.x_bar_local[..self.n_hb].copy_from_slice(x_bar);
                self.compute_vjp_from_cached(params, Some(true), f_osc_bar, out_grad, wk)?;
            } else {
                self.compute_vjp_from_cached(params, None, f_osc_bar, out_grad, wk)?;
            }
            Ok(summary)
        })
    }

    /// Sequential warm-started parameter tuning sweep returning both `f_osc(p)` and
    /// $\nabla_{\mathbf{p}} f_{\text{osc}}$ at each corner (`out_grads[ci * n_params ..]`).
    pub fn solve_sweep_freq_grad_into(
        &self,
        corners: &[f64],
        n_corners: usize,
        out_f_osc_hz: &mut [f64],
        out_grads: &mut [f64],
    ) -> Result<usize, CircuitError> {
        let n_params = self.hb.param_names().len();
        if corners.len() < n_corners * n_params
            || out_f_osc_hz.len() < n_corners
            || out_grads.len() < n_corners * n_params
        {
            return Err(CircuitError::Shape(
                "sweep freq-grad buffer mismatch".into(),
            ));
        }
        let mut converged_count = 0usize;
        let mut prev: Option<(f64, usize)> = None;
        with_auto_worker(|wk| -> Result<(), CircuitError> {
            self.ensure_worker_buffers(wk);
            for ci in 0..n_corners {
                let row = &corners[ci * n_params..(ci + 1) * n_params];
                let summary = match prev {
                    Some((prev_w, prev_ph)) => self.solve_core(row, prev_w, prev_ph, wk)?,
                    None => {
                        let (init_w, ph) = match &self.cfg.startup {
                            AutoStartup::TransientFft {
                                t_stop,
                                n_steps,
                                kick_node,
                                kick_v,
                            } => self.startup_transient_fft(
                                row, *t_stop, *n_steps, *kick_node, *kick_v, wk,
                            )?,
                            AutoStartup::Guess { f0_hz, x_init } => {
                                wk.x[..self.n_hb].copy_from_slice(x_init);
                                let ph = match self.cfg.phase_unknown {
                                    Some(u) => u as usize,
                                    None => self.pick_dominant_node(&wk.x[..self.n_hb]),
                                };
                                (TAU * *f0_hz, ph)
                            }
                        };
                        self.solve_core(row, init_w, ph, wk)?
                    }
                };
                out_f_osc_hz[ci] = summary.f_osc_hz;
                let g_dst = &mut out_grads[ci * n_params..(ci + 1) * n_params];
                if summary.converged {
                    converged_count += 1;
                    prev = Some((summary.omega0, summary.phase_unknown as usize));
                    self.compute_vjp_from_cached(row, None, 1.0, g_dst, wk)?;
                } else {
                    g_dst.fill(0.0);
                    prev = None;
                }
            }
            Ok(())
        })?;
        Ok(converged_count)
    }

    fn ensure_solved_for(
        &self,
        params: &[f64],
        out_spectrum: &mut [f64],
    ) -> Result<AutonomousHbSummary, CircuitError> {
        let hit = with_auto_worker(|wk| {
            self.ensure_worker_buffers(wk);
            if wk.matches_cache(self.plan_id, params) {
                out_spectrum[..self.n_hb].copy_from_slice(&wk.x[..self.n_hb]);
                Some(AutonomousHbSummary {
                    f_osc_hz: wk.cached_omega0 / TAU,
                    omega0: wk.cached_omega0,
                    phase_unknown: wk.cached_phase_u as u32,
                    iterations: wk.cached_iters,
                    residual_inf: wk.cached_res_inf,
                    converged: true,
                })
            } else {
                None
            }
        });
        match hit {
            Some(summary) => Ok(summary),
            None => self.solve_into(params, out_spectrum),
        }
    }

    /// Solves into `wk` reusing either the exact cache or optionally warm-starting from `wk.cached_omega0`.
    pub(crate) fn solve_into_worker(
        &self,
        params: &[f64],
        warm_from_cache: bool,
        wk: &mut AutoWorker,
    ) -> Result<AutonomousHbSummary, CircuitError> {
        self.ensure_worker_buffers(wk);
        if wk.matches_cache(self.plan_id, params) {
            return Ok(AutonomousHbSummary {
                f_osc_hz: wk.cached_omega0 / TAU,
                omega0: wk.cached_omega0,
                phase_unknown: wk.cached_phase_u as u32,
                iterations: wk.cached_iters,
                residual_inf: wk.cached_res_inf,
                converged: true,
            });
        }
        if warm_from_cache && wk.cached_valid && wk.cached_plan_id == self.plan_id {
            if let Ok(summary) = self.solve_core(params, wk.cached_omega0, wk.cached_phase_u, wk) {
                if summary.converged {
                    return Ok(summary);
                }
            }
        }
        let (init_omega0, phase_u) = match &self.cfg.startup {
            AutoStartup::TransientFft {
                t_stop,
                n_steps,
                kick_node,
                kick_v,
            } => self.startup_transient_fft(params, *t_stop, *n_steps, *kick_node, *kick_v, wk)?,
            AutoStartup::Guess { f0_hz, x_init } => {
                wk.x[..self.n_hb].copy_from_slice(x_init);
                let phase_u = match self.cfg.phase_unknown {
                    Some(u) => u as usize,
                    None => self.pick_dominant_node(&wk.x[..self.n_hb]),
                };
                (TAU * *f0_hz, phase_u)
            }
        };
        self.solve_core(params, init_omega0, phase_u, wk)
    }

    pub(crate) fn solve_with_guess_into_worker(
        &self,
        params: &[f64],
        f0_guess_hz: f64,
        x_init: &[f64],
        phase_unknown: Option<u32>,
        wk: &mut AutoWorker,
    ) -> Result<AutonomousHbSummary, CircuitError> {
        self.ensure_worker_buffers(wk);
        wk.x[..self.n_hb].copy_from_slice(x_init);
        let phase_u = match phase_unknown.or(self.cfg.phase_unknown) {
            Some(u) => {
                let uu = u as usize;
                if uu >= self.n {
                    return Err(CircuitError::Shape("phase_unknown out of range".into()));
                }
                uu
            }
            None => self.pick_dominant_node(&wk.x[..self.n_hb]),
        };
        self.solve_core(params, TAU * f0_guess_hz, phase_u, wk)
    }

    pub(crate) fn compute_vjp_from_cached(
        &self,
        params: &[f64],
        use_x_bar_local: Option<bool>,
        f_osc_bar: f64,
        out_grad: &mut [f64],
        wk: &mut AutoWorker,
    ) -> Result<(), CircuitError> {
        let n_params = self.hb.param_names().len();
        if n_params == 0 {
            return Ok(());
        }
        let n_hb = self.n_hb;
        let n_slots = self.auto_lu.plan.n_slots;
        let ph_s1 = wk.cached_phase_u * self.k + 2;
        let omega_bar = f_osc_bar / TAU;

        // 1 transpose solve: A^T z_2 = e_ph.
        wk.rhs[..n_hb].fill(0.0);
        wk.rhs[ph_s1] = 1.0;
        self.auto_lu.plan.solve_transpose_into(
            &wk.vals[..n_slots],
            &wk.inv[..n_hb],
            &self.auto_lu.l_off,
            &self.auto_lu.l_op,
            &wk.rhs[..n_hb],
            &mut wk.z2[..n_hb],
            &mut wk.tmp[..n_hb],
        );
        let denom = dot(&wk.j_omega[..n_hb], &wk.z2[..n_hb]);
        if !denom.is_finite() || denom.abs() < 1e-300 {
            return Err(CircuitError::Singular);
        }

        if use_x_bar_local.unwrap_or(false) {
            self.auto_lu.plan.solve_transpose_into(
                &wk.vals[..n_slots],
                &wk.inv[..n_hb],
                &self.auto_lu.l_off,
                &self.auto_lu.l_op,
                &wk.x_bar_local[..n_hb],
                &mut wk.z1[..n_hb],
                &mut wk.tmp[..n_hb],
            );
            let num = dot(&wk.j_omega[..n_hb], &wk.z1[..n_hb]) - omega_bar;
            let mu = num / denom;
            for i in 0..n_hb {
                wk.lambda[i] = wk.z1[i] - mu * wk.z2[i];
            }
        } else {
            let scale = omega_bar / denom;
            for i in 0..n_hb {
                wk.lambda[i] = scale * wk.z2[i];
            }
        }

        wk.omega_buf[0] = 0.0;
        for kk in 1..=self.h {
            wk.omega_buf[kk] = kk as f64 * wk.cached_omega0;
        }
        self.hb.eval_param_grad_from_lambda_into(
            params,
            &wk.omega_buf[..=self.h],
            &wk.x[..n_hb],
            &wk.vt,
            &wk.lambda[..n_hb],
            out_grad,
        )
    }

    fn pick_dominant_node(&self, x: &[f64]) -> usize {
        let search_n = self.n_node_unknowns.max(1);
        let mut best_u = 0usize;
        let mut best_amp = -1.0f64;
        for u in 0..search_n {
            let amp = x[u * self.k + 1].hypot(x[u * self.k + 2]);
            if amp > best_amp {
                best_amp = amp;
                best_u = u;
            }
        }
        best_u
    }
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}
