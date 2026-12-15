//! Implicit time-stepping (`Bdf1`, `Trapezoidal`, variable-step `Bdf2` +
//! `rannacher_steps`) with pure-linear 1–2 LU fast path, adaptive LTE step
//! control, and multi-corner lockstep SIMD.

use std::sync::Arc;

use zym_core::SimdMode;
use zym_jit::eval_multi_real_ptrs_into;

use crate::compile::{eval_lin_coeff, DaeCompiledModel, DaeWorkspace};
use crate::lu_simd::{self, RealKernel};
use crate::steady::{SteadyConfig, SteadyPlan};
use crate::DaeError;

/// Implicit DAE time integration method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeStepper {
    /// First-order L-stable Backward Euler.
    Bdf1,
    /// Second-order A-stable Trapezoidal (Crank-Nicolson).
    Trapezoidal,
    /// Second-order L-stable variable-step BDF-2 (bootstraps step 1 with BDF-1).
    Bdf2,
}

/// Internal per-step method tag stored for exact discrete adjoint replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum StepMethod {
    Bdf1 = 0,
    Trap = 1,
    Bdf2 = 2,
}

impl StepMethod {
    #[inline]
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Bdf1,
            1 => Self::Trap,
            _ => Self::Bdf2,
        }
    }
}

/// Initial state specification at `t_start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InitialCondition {
    /// Use the caller-provided `x0` directly.
    Fixed,
    /// Solve the steady-state equilibrium `G_lin x0 + f_nl(x0, u0, p, t0) - b_lin = 0` at `t_start`.
    Steady,
}

/// Zero-copy control input trajectory `u(t)` for transient and adjoint runs.
#[derive(Clone, Copy, Debug)]
pub enum ControlSchedule<'a> {
    /// Zero control input `u(t) = 0`.
    Zero,
    /// Constant control input `u(t) = slice[..n_controls]`.
    Constant(&'a [f64]),
    /// Piecewise-constant control sequence laid out as `[slice * n_controls + u_idx]`.
    ///
    /// Supports both `N_steps` slices (step `0` uses `0`, step `k >= 1` uses `k - 1`)
    /// and `N_steps + 1` knot slices (step `k` uses `k`).
    PiecewiseConstant { data: &'a [f64], n_controls: usize },
    /// Piecewise-linear interpolation across sorted `(times, data)` knots.
    PiecewiseLinear {
        times: &'a [f64],
        data: &'a [f64],
        n_controls: usize,
    },
}

impl<'a> ControlSchedule<'a> {
    pub fn validate(&self, n_controls: usize) -> Result<(), DaeError> {
        match *self {
            ControlSchedule::Zero => Ok(()),
            ControlSchedule::Constant(s) => {
                if s.len() != n_controls {
                    Err(DaeError::LengthMismatch {
                        what: "constant control",
                        expected: n_controls,
                        got: s.len(),
                    })
                } else {
                    Ok(())
                }
            }
            ControlSchedule::PiecewiseConstant {
                data,
                n_controls: nc,
            } => {
                if nc != n_controls
                    || (nc > 0 && !data.len().is_multiple_of(nc))
                    || (nc == 0 && !data.is_empty())
                {
                    Err(DaeError::LengthMismatch {
                        what: "piecewise-constant control data",
                        expected: n_controls,
                        got: data.len(),
                    })
                } else {
                    Ok(())
                }
            }
            ControlSchedule::PiecewiseLinear {
                times,
                data,
                n_controls: nc,
            } => {
                if nc != n_controls || times.is_empty() || data.len() != times.len() * nc {
                    Err(DaeError::LengthMismatch {
                        what: "piecewise-linear control data",
                        expected: times.len() * n_controls,
                        got: data.len(),
                    })
                } else {
                    Ok(())
                }
            }
        }
    }

    #[inline]
    pub(crate) fn eval_at(&self, step: usize, n_steps: usize, t: f64, nu: usize, out: &mut [f64]) {
        if nu == 0 {
            return;
        }
        match *self {
            ControlSchedule::Zero => out[..nu].fill(0.0),
            ControlSchedule::Constant(s) => out[..nu].copy_from_slice(&s[..nu]),
            ControlSchedule::PiecewiseConstant { data, .. } => {
                let n_slices = data.len() / nu;
                if n_slices == 0 {
                    out[..nu].fill(0.0);
                    return;
                }
                let idx = pwc_slice_index(step, n_steps, n_slices);
                out[..nu].copy_from_slice(&data[idx * nu..(idx + 1) * nu]);
            }
            ControlSchedule::PiecewiseLinear { times, data, .. } => {
                let (i0, i1, alpha) = pwl_segment(times, t);
                let s0 = &data[i0 * nu..(i0 + 1) * nu];
                let s1 = &data[i1 * nu..(i1 + 1) * nu];
                for c in 0..nu {
                    out[c] = (1.0 - alpha) * s0[c] + alpha * s1[c];
                }
            }
        }
    }

    #[inline]
    pub(crate) fn accum_grad(
        &self,
        step: usize,
        n_steps: usize,
        t: f64,
        nu: usize,
        step_grad: &[f64],
        grad_u_out: &mut [f64],
    ) {
        if nu == 0 || grad_u_out.is_empty() {
            return;
        }
        match *self {
            ControlSchedule::Zero => {}
            ControlSchedule::Constant(_) => {
                for c in 0..nu.min(grad_u_out.len()) {
                    grad_u_out[c] += step_grad[c];
                }
            }
            ControlSchedule::PiecewiseConstant { data, .. } => {
                let n_slices = data.len() / nu;
                if n_slices == 0 {
                    return;
                }
                let idx = pwc_slice_index(step, n_steps, n_slices);
                let base = idx * nu;
                if base + nu <= grad_u_out.len() {
                    for c in 0..nu {
                        grad_u_out[base + c] += step_grad[c];
                    }
                }
            }
            ControlSchedule::PiecewiseLinear { times, .. } => {
                let (i0, i1, alpha) = pwl_segment(times, t);
                let b0 = i0 * nu;
                let b1 = i1 * nu;
                if b0 + nu <= grad_u_out.len() && b1 + nu <= grad_u_out.len() {
                    for c in 0..nu {
                        grad_u_out[b0 + c] += (1.0 - alpha) * step_grad[c];
                        grad_u_out[b1 + c] += alpha * step_grad[c];
                    }
                }
            }
        }
    }
}

#[inline(always)]
fn pwc_slice_index(step: usize, n_steps: usize, n_slices: usize) -> usize {
    if n_slices > n_steps {
        step.min(n_slices - 1)
    } else if step == 0 {
        0
    } else {
        (step - 1).min(n_slices - 1)
    }
}

#[inline]
fn pwl_segment(times: &[f64], t: f64) -> (usize, usize, f64) {
    let m = times.len();
    if m <= 1 || t <= times[0] {
        return (0, 0, 0.0);
    }
    if t >= times[m - 1] {
        return (m - 1, m - 1, 0.0);
    }
    let idx = times.partition_point(|&tk| tk <= t);
    let i0 = idx.saturating_sub(1);
    let i1 = (i0 + 1).min(m - 1);
    let span = times[i1] - times[i0];
    let alpha = if span > 0.0 {
        ((t - times[i0]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (i0, i1, alpha)
}

/// Configuration for [`TransientPlan`].
#[derive(Clone, Debug)]
pub struct TransientConfig {
    pub method: TimeStepper,
    /// Number of initial Backward Euler steps (Rannacher damping) before
    /// switching to `method`.
    pub rannacher_steps: usize,
    pub ic: InitialCondition,
    pub t_start: f64,
    pub dt: f64,
    pub n_steps: usize,
    pub abs_tol: f64,
    pub rel_tol: f64,
    pub max_newton_iters: usize,
    pub simd_mode: SimdMode,
    /// Force the nonlinear Newton path even when the Jacobian is LTI (useful for benchmarking).
    pub force_nonlinear: bool,
    pub steady_cfg: SteadyConfig,

    // Adaptive-step parameters
    pub t_end: f64,
    pub dt_min: f64,
    pub dt_max: f64,
    pub lte_abs_tol: f64,
    pub lte_rel_tol: f64,
    pub max_steps: usize,
}

impl Default for TransientConfig {
    fn default() -> Self {
        Self {
            method: TimeStepper::Bdf2,
            rannacher_steps: 0,
            ic: InitialCondition::Fixed,
            t_start: 0.0,
            dt: 1e-3,
            n_steps: 100,
            abs_tol: 1e-11,
            rel_tol: 1e-11,
            max_newton_iters: 30,
            simd_mode: SimdMode::Auto,
            force_nonlinear: false,
            steady_cfg: SteadyConfig::default(),
            t_end: 0.1,
            dt_min: 1e-9,
            dt_max: 1e-1,
            lte_abs_tol: 1e-6,
            lte_rel_tol: 1e-4,
            max_steps: 100_000,
        }
    }
}

/// Execution telemetry returned by [`TransientPlan`] solves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransientStats {
    pub steps: usize,
    pub newton_iters: usize,
    pub lu_factorizations: usize,
    pub used_linear_fast_path: bool,
    pub converged: bool,
}

/// Computes `(StepMethod, alpha0, alpha1, alpha2)` for step `step >= 1`.
#[inline]
pub(crate) fn step_discretization(
    cfg: &TransientConfig,
    step: usize,
    hk: f64,
    h_prev: f64,
) -> (StepMethod, f64, f64, f64) {
    if step <= cfg.rannacher_steps || cfg.method == TimeStepper::Bdf1 {
        return (StepMethod::Bdf1, 1.0 / hk, -1.0 / hk, 0.0);
    }
    match cfg.method {
        TimeStepper::Bdf1 => (StepMethod::Bdf1, 1.0 / hk, -1.0 / hk, 0.0),
        TimeStepper::Trapezoidal => (StepMethod::Trap, 2.0 / hk, -2.0 / hk, 0.0),
        TimeStepper::Bdf2 => {
            if step == 1 {
                (StepMethod::Bdf1, 1.0 / hk, -1.0 / hk, 0.0)
            } else {
                let denom = hk * h_prev * (hk + h_prev);
                let a0 = (2.0 * hk * h_prev + h_prev * h_prev) / denom;
                let a1 = -(hk + h_prev) * (hk + h_prev) / denom;
                let a2 = (hk * hk) / denom;
                (StepMethod::Bdf2, a0, a1, a2)
            }
        }
    }
}

/// Immutable, `Send + Sync` implicit DAE transient solver.
#[derive(Clone, Debug)]
pub struct TransientPlan {
    model: Arc<DaeCompiledModel>,
}

impl TransientPlan {
    pub fn new(model: Arc<DaeCompiledModel>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &DaeCompiledModel {
        &self.model
    }

    /// Fixed-step transient integration writing `(n_steps + 1) * n_states` values
    /// into `x_traj_out`.
    ///
    /// Performs **zero heap allocations** when `wk` was created for `model`.
    pub fn solve_fixed_step_into(
        &self,
        params: &[f64],
        x0: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        x_traj_out: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<TransientStats, DaeError> {
        self.solve_fixed_step_impl(params, x0, controls, cfg, x_traj_out, false, false, wk)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_fixed_step_impl(
        &self,
        params: &[f64],
        x0: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        x_traj_out: &mut [f64],
        record_meta: bool,
        cache_lu: bool,
        wk: &mut DaeWorkspace,
    ) -> Result<TransientStats, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let n_steps = cfg.n_steps;

        if params.len() != m.n_params || x0.len() != n {
            return Err(DaeError::LengthMismatch {
                what: "params/x0",
                expected: n,
                got: x0.len(),
            });
        }
        controls.validate(nu)?;
        let expected_traj = (n_steps + 1) * n;
        if x_traj_out.len() != expected_traj {
            return Err(DaeError::LengthMismatch {
                what: "x_traj_out",
                expected: expected_traj,
                got: x_traj_out.len(),
            });
        }
        if cfg.dt <= 0.0 || !cfg.dt.is_finite() {
            return Err(DaeError::InvalidConfig("transient dt must be positive"));
        }

        wk.adj_has_linear_factors = false;
        wk.lin_lu_bdf1_valid = false;
        wk.lin_lu_main_valid = false;

        // Step 0 initial condition
        controls.eval_at(0, n_steps, cfg.t_start, nu, &mut wk.u_buf[..nu]);
        x_traj_out[..n].copy_from_slice(x0);
        if cfg.ic == InitialCondition::Steady {
            let mut steady_cfg = cfg.steady_cfg.clone();
            steady_cfg.t0 = cfg.t_start;
            let steady = SteadyPlan::new(self.model.clone());
            let mut u0_copy = [0.0f64; 0];
            let _ = &mut u0_copy;
            // Borrow u_buf cleanly via anchor/x_save? Wait: solve_checked_into reads u0 slice.
            // Copy u0 into x_save temporarily only if nu <= n, or even simpler: use a small stack array for <= 64 controls, or take u_buf!
            let u_owned = std::mem::take(&mut wk.u_buf);
            let res = steady.solve_checked_into(
                params,
                &u_owned[..nu],
                &mut x_traj_out[..n],
                &steady_cfg,
                wk,
            )?;
            wk.u_buf = u_owned;
            if !res.converged {
                return Ok(TransientStats {
                    steps: 0,
                    newton_iters: res.iters,
                    lu_factorizations: 0,
                    used_linear_fast_path: false,
                    converged: false,
                });
            }
        }

        if record_meta {
            wk.adj_times[0] = cfg.t_start;
            wk.adj_dts[0] = 0.0;
            wk.adj_methods[0] = 0;
        }

        if n_steps == 0 {
            return Ok(TransientStats {
                steps: 0,
                newton_iters: 0,
                lu_factorizations: 0,
                used_linear_fast_path: m.is_lti_jacobian && !cfg.force_nonlinear,
                converged: true,
            });
        }

        if m.is_lti_jacobian && !cfg.force_nonlinear {
            return self.solve_fixed_step_linear_fast_path(
                params,
                controls,
                cfg,
                x_traj_out,
                record_meta,
                wk,
            );
        }

        self.solve_fixed_step_nonlinear(
            params,
            controls,
            cfg,
            x_traj_out,
            record_meta,
            cache_lu,
            wk,
        )
    }

    fn solve_fixed_step_linear_fast_path(
        &self,
        params: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        x_traj_out: &mut [f64],
        record_meta: bool,
        wk: &mut DaeWorkspace,
    ) -> Result<TransientStats, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let s = m.lu_plan.n_slots;
        let h = cfg.dt;
        let n_steps = cfg.n_steps;

        // 1. Evaluate constant M(p), G(p), and (if independent of u,t) q_0, f_0 ONCE.
        let u0 = std::mem::take(&mut wk.u_buf);
        m.eval_linear_matrices(params, &u0[..nu], cfg.t_start, wk)?;
        wk.x_tmp[..n].fill(0.0);
        let zeros = std::mem::take(&mut wk.x_tmp);
        m.eval_nonlinear_point(params, &u0[..nu], cfg.t_start, &zeros, cfg.simd_mode, wk)?;
        wk.x_tmp = zeros;
        wk.u_buf = u0;

        // Cache q_0 in `wk.x_pred` and f_0 in `wk.entry_x`
        wk.x_pred[..n].copy_from_slice(&wk.q_val[..n]);
        wk.entry_x[..n].copy_from_slice(&wk.f_val[..n]);

        // Compute initial q(x_0) into `wk.q_prev`
        wk.q_prev[..n].copy_from_slice(&wk.x_pred[..n]);
        for &(r, c, slot) in &m.m_lin_nz {
            wk.q_prev[r] += wk.m_slots[slot] * x_traj_out[c];
        }
        for &(r, c, slot) in &m.jq_nz {
            wk.q_prev[r] += wk.jq_slots[slot] * x_traj_out[c];
        }
        wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);

        // Compute F_0 into `wk.q_dot_prev` if step 1 could be Trapezoidal
        if cfg.method == TimeStepper::Trapezoidal && cfg.rannacher_steps == 0 {
            let u0 = std::mem::take(&mut wk.u_buf);
            m.eval_linear_rhs(params, &u0[..nu], cfg.t_start, wk)?;
            wk.u_buf = u0;
            wk.q_dot_prev[..n].copy_from_slice(&wk.entry_x[..n]);
            for i in 0..n {
                wk.q_dot_prev[i] -= wk.b_val[i];
            }
            for &(r, c, slot) in &m.g_lin_nz {
                wk.q_dot_prev[r] += wk.g_slots[slot] * x_traj_out[c];
            }
            for &(r, c, slot) in &m.jf_nz {
                wk.q_dot_prev[r] += wk.jf_slots[slot] * x_traj_out[c];
            }
        }

        let mut lu_count = 0usize;
        let mut can_use_sparse = true;

        for step in 1..=n_steps {
            let t_k = cfg.t_start + (step as f64) * h;
            let (sm, a0, a1, a2) = step_discretization(cfg, step, h, h);
            if record_meta {
                wk.adj_times[step] = t_k;
                wk.adj_dts[step] = h;
                wk.adj_methods[step] = sm as u8;
            }

            controls.eval_at(step, n_steps, t_k, nu, &mut wk.u_buf[..nu]);
            {
                let u_k = std::mem::take(&mut wk.u_buf);
                m.eval_linear_rhs(params, &u_k[..nu], t_k, wk)?;
                if m.lti_rhs_uses_nl {
                    let zeros = vec![0.0; 0];
                    let _ = zeros;
                    wk.x_tmp[..n].fill(0.0);
                    let z = std::mem::take(&mut wk.x_tmp);
                    m.eval_nonlinear_point(params, &u_k[..nu], t_k, &z, cfg.simd_mode, wk)?;
                    wk.x_tmp = z;
                    wk.x_pred[..n].copy_from_slice(&wk.q_val[..n]);
                    wk.entry_x[..n].copy_from_slice(&wk.f_val[..n]);
                }
                wk.u_buf = u_k;
            }

            let need_f_prev = sm == StepMethod::Trap;
            for i in 0..n {
                let mut hist = a0 * wk.x_pred[i] + a1 * wk.q_prev[i] + a2 * wk.q_prev2[i];
                if !m.has_q[i] {
                    hist = 0.0;
                }
                let mut r = hist + wk.entry_x[i] - wk.b_val[i];
                if need_f_prev && m.has_q[i] {
                    r += wk.q_dot_prev[i];
                }
                wk.rhs[i] = -r;
            }

            // Select or build factor for `sm`
            let is_bdf1_slot = sm == StepMethod::Bdf1;
            let need_factor = if is_bdf1_slot {
                !wk.lin_lu_bdf1_valid
            } else {
                !wk.lin_lu_main_valid || (wk.lin_lu_main_alpha0 - a0).abs() > 1e-14 * a0.abs()
            };

            if need_factor {
                for i in 0..s {
                    wk.lu_vals[i] =
                        a0 * (wk.m_slots[i] + wk.jq_slots[i]) + wk.g_slots[i] + wk.jf_slots[i];
                }
                if m.lu_plan.factor_f64_into(&mut wk.lu_vals, &mut wk.lu_inv) {
                    lu_count += 1;
                    if is_bdf1_slot {
                        wk.lin_lu_bdf1_vals[..s].copy_from_slice(&wk.lu_vals[..s]);
                        wk.lin_lu_bdf1_inv[..n].copy_from_slice(&wk.lu_inv[..n]);
                        wk.lin_lu_bdf1_valid = true;
                    } else {
                        wk.lin_lu_main_vals[..s].copy_from_slice(&wk.lu_vals[..s]);
                        wk.lin_lu_main_inv[..n].copy_from_slice(&wk.lu_inv[..n]);
                        wk.lin_lu_main_valid = true;
                        wk.lin_lu_main_alpha0 = a0;
                    }
                } else {
                    can_use_sparse = false;
                }
            }

            let x_out = &mut x_traj_out[step * n..(step + 1) * n];
            if can_use_sparse {
                let (f_vals, f_inv) = if is_bdf1_slot {
                    (&wk.lin_lu_bdf1_vals[..s], &wk.lin_lu_bdf1_inv[..n])
                } else {
                    (&wk.lin_lu_main_vals[..s], &wk.lin_lu_main_inv[..n])
                };
                m.lu_plan
                    .solve_factored_f64_into(f_vals, f_inv, &wk.rhs, x_out, &mut wk.lu_tmp);
            } else {
                lu_count += 1;
                let rhs = std::mem::take(&mut wk.rhs);
                let ok = m.solve_companion_system(a0, 0.0, 0.0, &rhs, x_out, false, wk);
                wk.rhs = rhs;
                if !ok {
                    return Ok(TransientStats {
                        steps: step - 1,
                        newton_iters: 0,
                        lu_factorizations: lu_count,
                        used_linear_fast_path: true,
                        converged: false,
                    });
                }
            }

            // Update q_cur = q_0 + (M_lin + J_q) * x_k
            wk.q_cur[..n].copy_from_slice(&wk.x_pred[..n]);
            for &(r, c, slot) in &m.m_lin_nz {
                wk.q_cur[r] += wk.m_slots[slot] * x_out[c];
            }
            for &(r, c, slot) in &m.jq_nz {
                wk.q_cur[r] += wk.jq_slots[slot] * x_out[c];
            }
            wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
            wk.q_prev[..n].copy_from_slice(&wk.q_cur[..n]);

            // If next step will be Trapezoidal, store F_k = f_0 - b_k + (G_lin + J_f) * x_k
            if step < n_steps {
                let (next_sm, _, _, _) = step_discretization(cfg, step + 1, h, h);
                if next_sm == StepMethod::Trap {
                    wk.q_dot_prev[..n].copy_from_slice(&wk.entry_x[..n]);
                    for i in 0..n {
                        wk.q_dot_prev[i] -= wk.b_val[i];
                    }
                    for &(r, c, slot) in &m.g_lin_nz {
                        wk.q_dot_prev[r] += wk.g_slots[slot] * x_out[c];
                    }
                    for &(r, c, slot) in &m.jf_nz {
                        wk.q_dot_prev[r] += wk.jf_slots[slot] * x_out[c];
                    }
                }
            }
        }

        wk.adj_has_linear_factors = can_use_sparse;
        Ok(TransientStats {
            steps: n_steps,
            newton_iters: 0,
            lu_factorizations: lu_count,
            used_linear_fast_path: true,
            converged: true,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_fixed_step_nonlinear(
        &self,
        params: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        x_traj_out: &mut [f64],
        record_meta: bool,
        cache_lu: bool,
        wk: &mut DaeWorkspace,
    ) -> Result<TransientStats, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let s = m.lu_plan.n_slots;
        let h = cfg.dt;
        let n_steps = cfg.n_steps;

        // Evaluate linear matrices & step-0 q(x_0), F(x_0)
        {
            let u0 = std::mem::take(&mut wk.u_buf);
            m.eval_linear_matrices(params, &u0[..nu], cfg.t_start, wk)?;
            m.eval_linear_rhs(params, &u0[..nu], cfg.t_start, wk)?;
            m.eval_nonlinear_point(
                params,
                &u0[..nu],
                cfg.t_start,
                &x_traj_out[..n],
                cfg.simd_mode,
                wk,
            )?;
            wk.u_buf = u0;
        }

        // q_0 = M_lin * x_0 + q_nl(x_0)
        wk.q_prev[..n].copy_from_slice(&wk.q_val[..n]);
        m.add_mul_m_lin(&x_traj_out[..n], &wk.m_slots, &mut wk.q_prev);
        wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);

        // F_0 stored in q_dot_prev
        wk.q_dot_prev[..n].fill(0.0);
        m.add_mul_g_lin(&x_traj_out[..n], &wk.g_slots, &mut wk.q_dot_prev);
        for i in 0..n {
            wk.q_dot_prev[i] += wk.f_val[i] - wk.b_val[i];
        }

        let mut total_newton = 0usize;
        let mut total_lu = 0usize;

        for step in 1..=n_steps {
            let t_k = cfg.t_start + (step as f64) * h;
            let (sm, a0, a1, a2) = step_discretization(cfg, step, h, h);
            if record_meta {
                wk.adj_times[step] = t_k;
                wk.adj_dts[step] = h;
                wk.adj_methods[step] = sm as u8;
            }

            controls.eval_at(step, n_steps, t_k, nu, &mut wk.u_buf[..nu]);
            {
                let u_k = std::mem::take(&mut wk.u_buf);
                m.eval_linear_matrices(params, &u_k[..nu], t_k, wk)?;
                m.eval_linear_rhs(params, &u_k[..nu], t_k, wk)?;
                wk.u_buf = u_k;
            }

            // Linear predictor warm start
            {
                let prev = &x_traj_out[(step - 1) * n..step * n];
                if step >= 2 {
                    let prev2 = &x_traj_out[(step - 2) * n..(step - 1) * n];
                    for i in 0..n {
                        wk.x_pred[i] = 2.0 * prev[i] - prev2[i];
                    }
                } else {
                    wk.x_pred[..n].copy_from_slice(prev);
                }
            }

            let need_f_prev = sm == StepMethod::Trap;
            let mut step_conv = false;

            for _iter in 0..cfg.max_newton_iters {
                {
                    let u_k = std::mem::take(&mut wk.u_buf);
                    let x_cur = std::mem::take(&mut wk.x_pred);
                    m.eval_nonlinear_point(params, &u_k[..nu], t_k, &x_cur, cfg.simd_mode, wk)?;
                    wk.u_buf = u_k;
                    wk.x_pred = x_cur;
                }

                // q_cur = M_lin * x + q_nl
                wk.q_cur[..n].copy_from_slice(&wk.q_val[..n]);
                m.add_mul_m_lin(&wk.x_pred, &wk.m_slots, &mut wk.q_cur);

                // F_cur = G_lin * x + f_nl - b_lin
                wk.x_tmp[..n].fill(0.0);
                m.add_mul_g_lin(&wk.x_pred, &wk.g_slots, &mut wk.x_tmp);
                let mut res_max = 0.0f64;
                let mut x_scale = 1.0f64;
                for i in 0..n {
                    x_scale = x_scale.max(wk.x_pred[i].abs());
                    let f_i = wk.x_tmp[i] + wk.f_val[i] - wk.b_val[i];
                    let mut r = f_i;
                    if m.has_q[i] {
                        r += a0 * wk.q_cur[i] + a1 * wk.q_prev[i] + a2 * wk.q_prev2[i];
                        if need_f_prev {
                            r += wk.q_dot_prev[i];
                        }
                    }
                    if !r.is_finite() {
                        return Ok(TransientStats {
                            steps: step - 1,
                            newton_iters: total_newton,
                            lu_factorizations: total_lu,
                            used_linear_fast_path: false,
                            converged: false,
                        });
                    }
                    wk.rhs[i] = -r;
                    res_max = res_max.max(r.abs());
                }

                let tol = cfg.abs_tol + cfg.rel_tol * x_scale;
                if res_max <= tol {
                    step_conv = true;
                    break;
                }

                total_newton += 1;
                total_lu += 1;
                if !m.solve_companion_rhs_dx(a0, 0.0, 0.0, wk) {
                    return Ok(TransientStats {
                        steps: step - 1,
                        newton_iters: total_newton,
                        lu_factorizations: total_lu,
                        used_linear_fast_path: false,
                        converged: false,
                    });
                }

                let mut dx_max = 0.0f64;
                for i in 0..n {
                    let d = wk.dx[i];
                    if !d.is_finite() {
                        return Ok(TransientStats {
                            steps: step - 1,
                            newton_iters: total_newton,
                            lu_factorizations: total_lu,
                            used_linear_fast_path: false,
                            converged: false,
                        });
                    }
                    wk.x_pred[i] += d;
                    dx_max = dx_max.max(d.abs());
                }
                if dx_max <= cfg.abs_tol * 0.1 && res_max <= tol * 100.0 {
                    // Final residual verification at updated state
                    {
                        let u_k = std::mem::take(&mut wk.u_buf);
                        let x_cur = std::mem::take(&mut wk.x_pred);
                        m.eval_nonlinear_point(params, &u_k[..nu], t_k, &x_cur, cfg.simd_mode, wk)?;
                        wk.u_buf = u_k;
                        wk.x_pred = x_cur;
                    }
                    wk.q_cur[..n].copy_from_slice(&wk.q_val[..n]);
                    m.add_mul_m_lin(&wk.x_pred, &wk.m_slots, &mut wk.q_cur);
                    wk.x_tmp[..n].fill(0.0);
                    m.add_mul_g_lin(&wk.x_pred, &wk.g_slots, &mut wk.x_tmp);
                    let mut final_res = 0.0f64;
                    for i in 0..n {
                        let f_i = wk.x_tmp[i] + wk.f_val[i] - wk.b_val[i];
                        let mut r = f_i;
                        if m.has_q[i] {
                            r += a0 * wk.q_cur[i] + a1 * wk.q_prev[i] + a2 * wk.q_prev2[i];
                            if need_f_prev {
                                r += wk.q_dot_prev[i];
                            }
                        }
                        final_res = final_res.max(r.abs());
                    }
                    if final_res <= tol {
                        step_conv = true;
                        break;
                    }
                }
            }

            if !step_conv {
                return Ok(TransientStats {
                    steps: step - 1,
                    newton_iters: total_newton,
                    lu_factorizations: total_lu,
                    used_linear_fast_path: false,
                    converged: false,
                });
            }

            // Store converged solution and update history
            x_traj_out[step * n..(step + 1) * n].copy_from_slice(&wk.x_pred[..n]);
            wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
            wk.q_prev[..n].copy_from_slice(&wk.q_cur[..n]);

            // F_k is already in `wk.x_tmp + wk.f_val - wk.b_val` at `wk.x_pred`!
            for i in 0..n {
                wk.q_dot_prev[i] = wk.x_tmp[i] + wk.f_val[i] - wk.b_val[i];
            }

            if cache_lu {
                // Factor exact Jacobian at converged `x_k` into `adj_cached_vals/inv`
                for i in 0..s {
                    wk.lu_vals[i] =
                        a0 * (wk.m_slots[i] + wk.jq_slots[i]) + wk.g_slots[i] + wk.jf_slots[i];
                }
                if m.lu_plan.factor_f64_into(&mut wk.lu_vals, &mut wk.lu_inv) {
                    wk.adj_cached_vals[step * s..(step + 1) * s].copy_from_slice(&wk.lu_vals[..s]);
                    wk.adj_cached_inv[step * n..(step + 1) * n].copy_from_slice(&wk.lu_inv[..n]);
                } else {
                    // Mark invalid pivot slot with NaN so adjoint uses dense fallback
                    wk.adj_cached_inv[step * n] = f64::NAN;
                }
            }
        }

        Ok(TransientStats {
            steps: n_steps,
            newton_iters: total_newton,
            lu_factorizations: total_lu,
            used_linear_fast_path: false,
            converged: true,
        })
    }

    /// Multi-corner lockstep SIMD fixed-step transient integration (`W = 8` AVX-512 /
    /// `W = 4` AVX2 / `W = 1` Scalar).
    ///
    /// `x_traj_batch_out` has layout `[corner * (n_steps + 1) * n_states + step * n_states + state]`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_fixed_step_batch_into(
        &self,
        n_corners: usize,
        params_batch: &[f64],
        x0_batch: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        x_traj_batch_out: &mut [f64],
        converged_out: &mut [bool],
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;
        let n_steps = cfg.n_steps;
        let stride_corner = (n_steps + 1) * n;

        if params_batch.len() != n_corners * np
            || x0_batch.len() != n_corners * n
            || x_traj_batch_out.len() != n_corners * stride_corner
            || converged_out.len() != n_corners
        {
            return Err(DaeError::LengthMismatch {
                what: "transient batch slices",
                expected: n_corners * stride_corner,
                got: x_traj_batch_out.len(),
            });
        }
        controls.validate(nu)?;
        if n_corners == 0 {
            return Ok(());
        }

        let kernel = RealKernel::from_mode(cfg.simd_mode);
        let max_w = kernel.width();
        wk.ensure_batch(max_w);

        if max_w == 1
            || n_corners == 1
            || (matches!(cfg.simd_mode, SimdMode::Auto) && n_corners <= 2)
            || cfg.ic == InitialCondition::Steady
        {
            for c in 0..n_corners {
                let p = &params_batch[c * np..(c + 1) * np];
                let x0 = &x0_batch[c * n..(c + 1) * n];
                let traj = &mut x_traj_batch_out[c * stride_corner..(c + 1) * stride_corner];
                let st = self.solve_fixed_step_into(p, x0, controls, cfg, traj, wk)?;
                converged_out[c] = st.converged;
            }
            return Ok(());
        }

        let s = m.lu_plan.n_slots;
        let h = cfg.dt;
        let mut offset = 0usize;
        while offset < n_corners {
            let real_lanes = (n_corners - offset).min(max_w);
            let w = max_w;

            // Load x0 into step-0 of x_traj_batch_out and SoA `b_x_prev`, `b_x_prev2`
            {
                let bx = wk.b_x.as_mut_slice();
                let bx_p = wk.b_x_prev.as_mut_slice();
                let bx_p2 = wk.b_x_prev2.as_mut_slice();
                for lane in 0..w {
                    let c = offset + lane.min(real_lanes - 1);
                    let x0 = &x0_batch[c * n..(c + 1) * n];
                    if lane < real_lanes {
                        x_traj_batch_out[c * stride_corner..c * stride_corner + n]
                            .copy_from_slice(x0);
                    }
                    for i in 0..n {
                        bx[i * w + lane] = x0[i];
                        bx_p[i * w + lane] = x0[i];
                        bx_p2[i * w + lane] = x0[i];
                    }
                }
            }

            // Pre-pack custom_fwd_prog pointer table (states direct from `b_x` zero-copy) and chunk params
            if let Some(prog) = &m.custom_fwd_prog {
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                let bx_ptr = wk.b_x.as_slice().as_ptr();
                for i in 0..n {
                    wk.b_custom_in_ptrs[i] = unsafe { bx_ptr.add(i * w) };
                }
                for c in n..nin {
                    wk.b_custom_in_ptrs[c] = unsafe { wk.b_custom_in.as_ptr().add(c * w) };
                }
                for o in 0..nout {
                    wk.b_custom_out_ptrs[o] = unsafe { wk.b_custom_out.as_mut_ptr().add(o * w) };
                }
                for lane in 0..w {
                    let c = offset + lane.min(real_lanes - 1);
                    let p = &params_batch[c * np..(c + 1) * np];
                    for pi in 0..np {
                        wk.b_custom_in[(n + nu + pi) * w + lane] = p[pi];
                    }
                }
            }

            // Initialize b_q_prev, b_q_prev2, b_q_dot_prev at t_start
            controls.eval_at(0, n_steps, cfg.t_start, nu, &mut wk.u_buf[..nu]);
            if m.custom_fwd_prog.is_some() {
                for ci in 0..nu {
                    let uv = wk.u_buf[ci];
                    let base = (n + ci) * w;
                    wk.b_custom_in[base..base + w].fill(uv);
                }
                let base_t = (n + nu + np) * w;
                wk.b_custom_in[base_t..base_t + w].fill(cfg.t_start);
            }
            wk.b_q_prev.as_mut_slice()[..n * w].fill(0.0);
            wk.b_q_dot_prev.as_mut_slice()[..n * w].fill(0.0);
            let u0 = std::mem::take(&mut wk.u_buf);
            self.eval_batch_step_terms(
                offset,
                real_lanes,
                w,
                params_batch,
                cfg.t_start,
                0.0,
                &u0[..nu],
                true,
                wk,
            )?;
            wk.u_buf = u0;
            {
                let bq = wk.b_q_prev.as_mut_slice();
                let bq2 = wk.b_q_prev2.as_mut_slice();
                let bqd = wk.b_q_dot_prev.as_mut_slice();
                let q_eval = wk.b_dx.as_slice();
                let f_eval = wk.b_res.as_slice();
                bq[..n * w].copy_from_slice(&q_eval[..n * w]);
                bq2[..n * w].copy_from_slice(&q_eval[..n * w]);
                bqd[..n * w].copy_from_slice(&f_eval[..n * w]);
            }

            let mut chunk_failed_mask = 0u32;

            for step in 1..=n_steps {
                let t_k = cfg.t_start + (step as f64) * h;
                let (sm, a0, a1, a2) = step_discretization(cfg, step, h, h);
                let need_f_prev = sm == StepMethod::Trap;
                controls.eval_at(step, n_steps, t_k, nu, &mut wk.u_buf[..nu]);
                if m.custom_fwd_prog.is_some() {
                    for ci in 0..nu {
                        let uv = wk.u_buf[ci];
                        let base = (n + ci) * w;
                        wk.b_custom_in[base..base + w].fill(uv);
                    }
                    let base_t = (n + nu + np) * w;
                    wk.b_custom_in[base_t..base_t + w].fill(t_k);
                }

                // Predictor warm start in `b_x`
                {
                    let bx = wk.b_x.as_mut_slice();
                    let bx_p = wk.b_x_prev.as_slice();
                    let bx_p2 = wk.b_x_prev2.as_slice();
                    if step >= 2 {
                        for idx in 0..n * w {
                            bx[idx] = 2.0 * bx_p[idx] - bx_p2[idx];
                        }
                    } else {
                        bx[..n * w].copy_from_slice(&bx_p[..n * w]);
                    }
                }

                let mut active_mask = ((1u32 << real_lanes) - 1) & !chunk_failed_mask;
                for _iter in 0..cfg.max_newton_iters {
                    if active_mask == 0 {
                        break;
                    }
                    let u_k = std::mem::take(&mut wk.u_buf);
                    self.eval_batch_qf_and_jac(
                        offset,
                        real_lanes,
                        w,
                        params_batch,
                        t_k,
                        a0,
                        &u_k[..nu],
                        wk,
                    )?;
                    wk.u_buf = u_k;

                    // Assemble permuted negated residual directly into `b_rhs` without
                    // clobbering `b_res = F(x_k)` (or `b_dx = q(x_k)`), and check convergence
                    {
                        let bf = wk.b_res.as_slice();
                        let bq = wk.b_dx.as_slice();
                        let bqp = wk.b_q_prev.as_slice();
                        let bqp2 = wk.b_q_prev2.as_slice();
                        let bqd = wk.b_q_dot_prev.as_slice();
                        let brhs = wk.b_rhs.as_mut_slice();
                        let bx = wk.b_x.as_slice();

                        for k in 0..n {
                            let r_orig = m.lu_plan.row_perm[k];
                            let bk = k * w;
                            let br = r_orig * w;
                            if m.has_q[r_orig] {
                                if need_f_prev {
                                    for lane in 0..w {
                                        brhs[bk + lane] = -(bf[br + lane]
                                            + a0 * bq[br + lane]
                                            + a1 * bqp[br + lane]
                                            + a2 * bqp2[br + lane]
                                            + bqd[br + lane]);
                                    }
                                } else {
                                    for lane in 0..w {
                                        brhs[bk + lane] = -(bf[br + lane]
                                            + a0 * bq[br + lane]
                                            + a1 * bqp[br + lane]
                                            + a2 * bqp2[br + lane]);
                                    }
                                }
                            } else {
                                for lane in 0..w {
                                    brhs[bk + lane] = -bf[br + lane];
                                }
                            }
                        }

                        for lane in 0..real_lanes {
                            if active_mask & (1 << lane) == 0 {
                                continue;
                            }
                            let mut rmax = 0.0f64;
                            let mut xscale = 1.0f64;
                            for i in 0..n {
                                xscale = xscale.max(bx[i * w + lane].abs());
                                let v = brhs[i * w + lane].abs();
                                if !v.is_finite() {
                                    rmax = f64::INFINITY;
                                    break;
                                }
                                rmax = rmax.max(v);
                            }
                            let tol = cfg.abs_tol + cfg.rel_tol * xscale;
                            if rmax <= tol {
                                active_mask &= !(1 << lane);
                            } else if !rmax.is_finite() {
                                active_mask &= !(1 << lane);
                                chunk_failed_mask |= 1 << lane;
                            }
                        }
                    }

                    if active_mask == 0 {
                        break;
                    }

                    let bad_mask = {
                        let sched = m.sched();
                        lu_simd::solve_block(
                            kernel,
                            &sched,
                            wk.b_vals.as_mut_slice(),
                            wk.b_rhs.as_mut_slice(),
                            wk.b_x_perm.as_mut_slice(),
                            wk.b_inv.as_mut_slice(),
                            w,
                        )
                    };
                    let active_bad = bad_mask & active_mask;
                    if active_bad != 0 {
                        chunk_failed_mask |= active_bad;
                        active_mask &= !active_bad;
                    }

                    // Update active lanes only
                    {
                        let bx = wk.b_x.as_mut_slice();
                        let bx_perm = wk.b_x_perm.as_slice();
                        for lane in 0..real_lanes {
                            if active_mask & (1 << lane) == 0 {
                                continue;
                            }
                            for (k, &c_orig) in m.lu_plan.col_perm.iter().enumerate() {
                                let d = bx_perm[k * w + lane];
                                if !d.is_finite() {
                                    active_mask &= !(1 << lane);
                                    chunk_failed_mask |= 1 << lane;
                                    break;
                                }
                                bx[c_orig * w + lane] += d;
                            }
                        }
                    }
                }

                chunk_failed_mask |= active_mask;

                {
                    // `b_dx` and `b_res` already hold q(x_k) and F(x_k) at the converged `b_x`!
                    let bx = wk.b_x.as_slice();
                    let bx_p = wk.b_x_prev.as_mut_slice();
                    let bx_p2 = wk.b_x_prev2.as_mut_slice();
                    bx_p2[..n * w].copy_from_slice(&bx_p[..n * w]);
                    bx_p[..n * w].copy_from_slice(&bx[..n * w]);

                    let bq = wk.b_dx.as_slice();
                    let bf = wk.b_res.as_slice();
                    let bqp = wk.b_q_prev.as_mut_slice();
                    let bqp2 = wk.b_q_prev2.as_mut_slice();
                    let bqd = wk.b_q_dot_prev.as_mut_slice();
                    bqp2[..n * w].copy_from_slice(&bqp[..n * w]);
                    bqp[..n * w].copy_from_slice(&bq[..n * w]);
                    bqd[..n * w].copy_from_slice(&bf[..n * w]);

                    for lane in 0..real_lanes {
                        if chunk_failed_mask & (1 << lane) == 0 {
                            let c = offset + lane;
                            let dst = &mut x_traj_batch_out
                                [c * stride_corner + step * n..c * stride_corner + (step + 1) * n];
                            for i in 0..n {
                                dst[i] = bx[i * w + lane];
                            }
                        }
                    }
                }
            }

            // Any lane that hit a bad pivot or failed Newton falls back cleanly to scalar
            for lane in 0..real_lanes {
                let c = offset + lane;
                if chunk_failed_mask & (1 << lane) == 0 {
                    converged_out[c] = true;
                } else {
                    let p = &params_batch[c * np..(c + 1) * np];
                    let x0 = &x0_batch[c * n..(c + 1) * n];
                    let traj = &mut x_traj_batch_out[c * stride_corner..(c + 1) * stride_corner];
                    let st = self.solve_fixed_step_into(p, x0, controls, cfg, traj, wk)?;
                    converged_out[c] = st.converged;
                }
            }

            offset += real_lanes;
            let _ = s;
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_batch_step_terms(
        &self,
        offset: usize,
        real_lanes: usize,
        w: usize,
        params_batch: &[f64],
        t: f64,
        _alpha0: f64,
        u: &[f64],
        _init: bool,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;

        wk.b_dx.as_mut_slice()[..n * w].fill(0.0);
        wk.b_res.as_mut_slice()[..n * w].fill(0.0);

        for lane in 0..w {
            let c = offset + lane.min(real_lanes - 1);
            let p = &params_batch[c * np..(c + 1) * np];
            if let Some(prog) = &m.lin_prog {
                wk.jit_in[..nu].copy_from_slice(u);
                wk.jit_in[nu..nu + np].copy_from_slice(p);
                wk.jit_in[nu + np] = t;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                zym_jit::eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
            }
            let bq = wk.b_dx.as_mut_slice();
            let bf = wk.b_res.as_mut_slice();
            let bx = wk.b_x.as_slice();
            for e in &m.m_lin {
                let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                bq[e.row * w + lane] += v * bx[e.col * w + lane];
            }
            for e in &m.g_lin {
                let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                bf[e.row * w + lane] += v * bx[e.col * w + lane];
            }
            if let Some(prog) = &m.rhs_prog {
                wk.jit_in[..nu].copy_from_slice(u);
                wk.jit_in[nu..nu + np].copy_from_slice(p);
                wk.jit_in[nu + np] = t;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                zym_jit::eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
            }
            for e in &m.b_lin {
                bf[e.row * w + lane] -= eval_lin_coeff(e.kind, p, &wk.jit_out);
            }
        }

        if let Some(prog) = &m.custom_fwd_prog {
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_multi_real_ptrs_into(
                prog,
                &wk.b_custom_in_ptrs[..nin],
                &[],
                &wk.b_custom_out_ptrs[..nout],
                w,
            )?;
            let bq = wk.b_dx.as_mut_slice();
            let bf = wk.b_res.as_mut_slice();
            for &(r, out_idx) in &m.custom_q_outs {
                let row = r * w;
                let src = out_idx * w;
                for lane in 0..w {
                    bq[row + lane] += wk.b_custom_out[src + lane];
                }
            }
            for &(r, out_idx) in &m.custom_f_outs {
                let row = r * w;
                let src = out_idx * w;
                for lane in 0..w {
                    bf[row + lane] += wk.b_custom_out[src + lane];
                }
            }
        }

        for tpl in &m.templates {
            let nin = tpl.n_fwd_inputs;
            let nout = tpl.fwd_prog.n_outputs();
            for inst in &tpl.instances {
                for lane in 0..w {
                    let c = offset + lane.min(real_lanes - 1);
                    let p = &params_batch[c * np..(c + 1) * np];
                    let bx = wk.b_x.as_slice();
                    let mut col = 0usize;
                    for &sp in &inst.state_ports {
                        wk.tpl_in[col * w + lane] = bx[sp * w + lane];
                        col += 1;
                    }
                    for &cp in &inst.control_ports {
                        wk.tpl_in[col * w + lane] = u[cp];
                        col += 1;
                    }
                    for b in &inst.param_bindings {
                        wk.tpl_in[col * w + lane] = b.resolve(p);
                        col += 1;
                    }
                    if tpl.has_time {
                        wk.tpl_in[col * w + lane] = t;
                    }
                }
                for c in 0..nin {
                    wk.tpl_in_ptrs[c] = unsafe { wk.tpl_in.as_ptr().add(c * w) };
                }
                for o in 0..nout {
                    wk.tpl_out_ptrs[o] = unsafe { wk.tpl_out.as_mut_ptr().add(o * w) };
                }
                eval_multi_real_ptrs_into(
                    &tpl.fwd_prog,
                    &wk.tpl_in_ptrs[..nin],
                    &[],
                    &wk.tpl_out_ptrs[..nout],
                    w,
                )?;
                let bq = wk.b_dx.as_mut_slice();
                let bf = wk.b_res.as_mut_slice();
                for lane in 0..w {
                    for &(lr, out_idx) in &tpl.q_outs {
                        bq[inst.target_rows[lr] * w + lane] += wk.tpl_out[out_idx * w + lane];
                    }
                    for &(lr, out_idx) in &tpl.f_outs {
                        bf[inst.target_rows[lr] * w + lane] += wk.tpl_out[out_idx * w + lane];
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_batch_qf_and_jac(
        &self,
        offset: usize,
        real_lanes: usize,
        w: usize,
        params_batch: &[f64],
        t: f64,
        alpha0: f64,
        u: &[f64],
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;
        let s = m.lu_plan.n_slots;

        wk.b_vals.as_mut_slice()[..s * w].fill(0.0);
        wk.b_dx.as_mut_slice()[..n * w].fill(0.0);
        wk.b_res.as_mut_slice()[..n * w].fill(0.0);

        for lane in 0..w {
            let c = offset + lane.min(real_lanes - 1);
            let p = &params_batch[c * np..(c + 1) * np];
            if let Some(prog) = &m.lin_prog {
                wk.jit_in[..nu].copy_from_slice(u);
                wk.jit_in[nu..nu + np].copy_from_slice(p);
                wk.jit_in[nu + np] = t;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                zym_jit::eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
            }
            let bvals = wk.b_vals.as_mut_slice();
            let bq = wk.b_dx.as_mut_slice();
            let bf = wk.b_res.as_mut_slice();
            let bx = wk.b_x.as_slice();
            for e in &m.m_lin {
                let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                bvals[e.slot * w + lane] += alpha0 * v;
                bq[e.row * w + lane] += v * bx[e.col * w + lane];
            }
            for e in &m.g_lin {
                let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                bvals[e.slot * w + lane] += v;
                bf[e.row * w + lane] += v * bx[e.col * w + lane];
            }
            if let Some(prog) = &m.rhs_prog {
                wk.jit_in[..nu].copy_from_slice(u);
                wk.jit_in[nu..nu + np].copy_from_slice(p);
                wk.jit_in[nu + np] = t;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                zym_jit::eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
            }
            for e in &m.b_lin {
                bf[e.row * w + lane] -= eval_lin_coeff(e.kind, p, &wk.jit_out);
            }
        }

        if let Some(prog) = &m.custom_fwd_prog {
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_multi_real_ptrs_into(
                prog,
                &wk.b_custom_in_ptrs[..nin],
                &[],
                &wk.b_custom_out_ptrs[..nout],
                w,
            )?;
            let bvals = wk.b_vals.as_mut_slice();
            let bq = wk.b_dx.as_mut_slice();
            let bf = wk.b_res.as_mut_slice();
            for &(r, out_idx) in &m.custom_q_outs {
                let row = r * w;
                let src = out_idx * w;
                for lane in 0..w {
                    bq[row + lane] += wk.b_custom_out[src + lane];
                }
            }
            for &(r, out_idx) in &m.custom_f_outs {
                let row = r * w;
                let src = out_idx * w;
                for lane in 0..w {
                    bf[row + lane] += wk.b_custom_out[src + lane];
                }
            }
            for e in &m.custom_jq {
                let dst = e.slot * w;
                let src = e.out_idx * w;
                for lane in 0..w {
                    bvals[dst + lane] += alpha0 * wk.b_custom_out[src + lane];
                }
            }
            for e in &m.custom_jf {
                let dst = e.slot * w;
                let src = e.out_idx * w;
                for lane in 0..w {
                    bvals[dst + lane] += wk.b_custom_out[src + lane];
                }
            }
        }

        for tpl in &m.templates {
            let nin = tpl.n_fwd_inputs;
            let nout = tpl.fwd_prog.n_outputs();
            for inst in &tpl.instances {
                for lane in 0..w {
                    let c = offset + lane.min(real_lanes - 1);
                    let p = &params_batch[c * np..(c + 1) * np];
                    let bx = wk.b_x.as_slice();
                    let mut col = 0usize;
                    for &sp in &inst.state_ports {
                        wk.tpl_in[col * w + lane] = bx[sp * w + lane];
                        col += 1;
                    }
                    for &cp in &inst.control_ports {
                        wk.tpl_in[col * w + lane] = u[cp];
                        col += 1;
                    }
                    for b in &inst.param_bindings {
                        wk.tpl_in[col * w + lane] = b.resolve(p);
                        col += 1;
                    }
                    if tpl.has_time {
                        wk.tpl_in[col * w + lane] = t;
                    }
                }
                for c in 0..nin {
                    wk.tpl_in_ptrs[c] = unsafe { wk.tpl_in.as_ptr().add(c * w) };
                }
                for o in 0..nout {
                    wk.tpl_out_ptrs[o] = unsafe { wk.tpl_out.as_mut_ptr().add(o * w) };
                }
                eval_multi_real_ptrs_into(
                    &tpl.fwd_prog,
                    &wk.tpl_in_ptrs[..nin],
                    &[],
                    &wk.tpl_out_ptrs[..nout],
                    w,
                )?;
                let bvals = wk.b_vals.as_mut_slice();
                let bq = wk.b_dx.as_mut_slice();
                let bf = wk.b_res.as_mut_slice();
                for lane in 0..w {
                    for &(lr, out_idx) in &tpl.q_outs {
                        bq[inst.target_rows[lr] * w + lane] += wk.tpl_out[out_idx * w + lane];
                    }
                    for &(lr, out_idx) in &tpl.f_outs {
                        bf[inst.target_rows[lr] * w + lane] += wk.tpl_out[out_idx * w + lane];
                    }
                    for (k, e) in tpl.dq_dx.iter().enumerate() {
                        bvals[inst.jq_slots[k] * w + lane] +=
                            alpha0 * wk.tpl_out[e.out_idx * w + lane];
                    }
                    for (k, e) in tpl.df_dx.iter().enumerate() {
                        bvals[inst.jf_slots[k] * w + lane] += wk.tpl_out[e.out_idx * w + lane];
                    }
                }
            }
        }
        Ok(())
    }

    /// Adaptive variable-step transient integration from `cfg.t_start` to `cfg.t_end`.
    ///
    /// Accepted `(times, states)` are stored inside `wk` and accessible via
    /// [`DaeWorkspace::adaptive_trajectory`]. Zero heap allocations once `wk.ensure_adaptive`
    /// has been called.
    pub fn solve_adaptive_into(
        &self,
        params: &[f64],
        x0: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        wk: &mut DaeWorkspace,
    ) -> Result<TransientStats, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;

        if params.len() != m.n_params || x0.len() != n {
            return Err(DaeError::LengthMismatch {
                what: "params/x0",
                expected: n,
                got: x0.len(),
            });
        }
        controls.validate(nu)?;
        if cfg.t_end <= cfg.t_start {
            return Err(DaeError::InvalidConfig("t_end must exceed t_start"));
        }

        wk.ensure_adaptive(cfg.max_steps);
        wk.adap_times[0] = cfg.t_start;
        wk.adap_states[..n].copy_from_slice(x0);

        controls.eval_at(0, 1, cfg.t_start, nu, &mut wk.u_buf[..nu]);
        if cfg.ic == InitialCondition::Steady {
            let mut steady_cfg = cfg.steady_cfg.clone();
            steady_cfg.t0 = cfg.t_start;
            let steady = SteadyPlan::new(self.model.clone());
            let u_owned = std::mem::take(&mut wk.u_buf);
            let mut x_init = std::mem::take(&mut wk.x_save);
            x_init[..n].copy_from_slice(&wk.adap_states[..n]);
            let res = steady.solve_checked_into(
                params,
                &u_owned[..nu],
                &mut x_init[..n],
                &steady_cfg,
                wk,
            )?;
            wk.adap_states[..n].copy_from_slice(&x_init[..n]);
            wk.x_save = x_init;
            wk.u_buf = u_owned;
            if !res.converged {
                return Ok(TransientStats {
                    steps: 0,
                    newton_iters: res.iters,
                    lu_factorizations: 0,
                    used_linear_fast_path: false,
                    converged: false,
                });
            }
        }

        {
            let u0 = std::mem::take(&mut wk.u_buf);
            let adap_x0 = std::mem::take(&mut wk.adap_states);
            m.eval_linear_matrices(params, &u0[..nu], cfg.t_start, wk)?;
            m.eval_linear_rhs(params, &u0[..nu], cfg.t_start, wk)?;
            m.eval_nonlinear_point(
                params,
                &u0[..nu],
                cfg.t_start,
                &adap_x0[..n],
                cfg.simd_mode,
                wk,
            )?;
            wk.adap_states = adap_x0;
            wk.u_buf = u0;
        }
        wk.q_prev[..n].copy_from_slice(&wk.q_val[..n]);
        m.add_mul_m_lin(&wk.adap_states[..n], &wk.m_slots, &mut wk.q_prev);
        wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
        wk.q_dot_prev[..n].fill(0.0);
        m.add_mul_g_lin(&wk.adap_states[..n], &wk.g_slots, &mut wk.q_dot_prev);
        for i in 0..n {
            wk.q_dot_prev[i] += wk.f_val[i] - wk.b_val[i];
        }

        let mut t = cfg.t_start;
        let mut hk = cfg.dt.clamp(cfg.dt_min, cfg.dt_max).min(cfg.t_end - t);
        let mut h_prev = hk;
        let mut step = 0usize;
        let mut total_newton = 0usize;
        let mut total_lu = 0usize;

        while t < cfg.t_end - 1e-15 * (cfg.t_end - cfg.t_start).max(1.0) && step < cfg.max_steps {
            let next_step = step + 1;
            let rem = cfg.t_end - t;
            if hk > rem {
                hk = rem;
            }
            let t_k = t + hk;
            let (sm, a0, a1, a2) = step_discretization(cfg, next_step, hk, h_prev);
            let need_f_prev = sm == StepMethod::Trap;

            controls.eval_at(next_step, next_step + 1, t_k, nu, &mut wk.u_buf[..nu]);
            {
                let u_k = std::mem::take(&mut wk.u_buf);
                m.eval_linear_matrices(params, &u_k[..nu], t_k, wk)?;
                m.eval_linear_rhs(params, &u_k[..nu], t_k, wk)?;
                wk.u_buf = u_k;
            }

            // Predictor
            if step >= 1 && h_prev > 0.0 {
                let ratio = hk / h_prev;
                let prev = &wk.adap_states[step * n..(step + 1) * n];
                let prev2 = &wk.adap_states[(step - 1) * n..step * n];
                for i in 0..n {
                    wk.x_pred[i] = prev[i] + ratio * (prev[i] - prev2[i]);
                }
            } else {
                wk.x_pred[..n].copy_from_slice(&wk.adap_states[step * n..(step + 1) * n]);
            }
            wk.x_save[..n].copy_from_slice(&wk.x_pred[..n]);

            let mut step_conv = false;
            for _iter in 0..cfg.max_newton_iters {
                {
                    let u_k = std::mem::take(&mut wk.u_buf);
                    let x_cur = std::mem::take(&mut wk.x_pred);
                    m.eval_nonlinear_point(params, &u_k[..nu], t_k, &x_cur, cfg.simd_mode, wk)?;
                    wk.u_buf = u_k;
                    wk.x_pred = x_cur;
                }
                wk.q_cur[..n].copy_from_slice(&wk.q_val[..n]);
                m.add_mul_m_lin(&wk.x_pred, &wk.m_slots, &mut wk.q_cur);
                wk.x_tmp[..n].fill(0.0);
                m.add_mul_g_lin(&wk.x_pred, &wk.g_slots, &mut wk.x_tmp);

                let mut res_max = 0.0f64;
                let mut x_scale = 1.0f64;
                for i in 0..n {
                    x_scale = x_scale.max(wk.x_pred[i].abs());
                    let f_i = wk.x_tmp[i] + wk.f_val[i] - wk.b_val[i];
                    let mut r = f_i;
                    if m.has_q[i] {
                        r += a0 * wk.q_cur[i] + a1 * wk.q_prev[i] + a2 * wk.q_prev2[i];
                        if need_f_prev {
                            r += wk.q_dot_prev[i];
                        }
                    }
                    if !r.is_finite() {
                        res_max = f64::INFINITY;
                        break;
                    }
                    wk.rhs[i] = -r;
                    res_max = res_max.max(r.abs());
                }
                let tol = cfg.abs_tol + cfg.rel_tol * x_scale;
                if res_max <= tol {
                    step_conv = true;
                    break;
                }
                if !res_max.is_finite() {
                    break;
                }
                total_newton += 1;
                total_lu += 1;
                if !m.solve_companion_rhs_dx(a0, 0.0, 0.0, wk) {
                    break;
                }
                let mut ok_dx = true;
                for i in 0..n {
                    if !wk.dx[i].is_finite() {
                        ok_dx = false;
                        break;
                    }
                    wk.x_pred[i] += wk.dx[i];
                }
                if !ok_dx {
                    break;
                }
            }

            if !step_conv {
                if hk <= cfg.dt_min * 1.01 {
                    return Ok(TransientStats {
                        steps: step,
                        newton_iters: total_newton,
                        lu_factorizations: total_lu,
                        used_linear_fast_path: false,
                        converged: false,
                    });
                }
                hk = (hk * 0.5).max(cfg.dt_min);
                continue;
            }

            // Predictor-corrector LTE estimate on differential variables
            let mut lte_err = 0.0f64;
            let c_lte = if sm == StepMethod::Bdf1 {
                0.5
            } else {
                1.0 / 6.0
            };
            for i in 0..n {
                if m.is_differential[i] {
                    let diff_x = (wk.x_pred[i] - wk.x_save[i]).abs() * c_lte;
                    let scale = cfg.lte_abs_tol + cfg.lte_rel_tol * wk.x_pred[i].abs();
                    lte_err = lte_err.max(diff_x / scale);
                }
            }

            if step >= 1 && lte_err > 1.0 && hk > cfg.dt_min * 1.01 {
                let factor = (0.8 * lte_err.powf(-0.33)).clamp(0.2, 0.5);
                hk = (hk * factor).max(cfg.dt_min);
                continue;
            }

            // Accept step
            step += 1;
            t = t_k;
            h_prev = hk;
            wk.adap_times[step] = t;
            wk.adap_states[step * n..(step + 1) * n].copy_from_slice(&wk.x_pred[..n]);
            wk.q_prev2[..n].copy_from_slice(&wk.q_prev[..n]);
            wk.q_prev[..n].copy_from_slice(&wk.q_cur[..n]);
            for i in 0..n {
                wk.q_dot_prev[i] = wk.x_tmp[i] + wk.f_val[i] - wk.b_val[i];
            }

            if lte_err > 0.0 {
                let order_exp = if sm == StepMethod::Bdf1 { -0.5 } else { -0.33 };
                let grow = (0.9 * lte_err.powf(order_exp)).clamp(0.5, 2.0);
                hk = (hk * grow).clamp(cfg.dt_min, cfg.dt_max);
            } else {
                hk = (hk * 2.0).clamp(cfg.dt_min, cfg.dt_max);
            }
        }

        Ok(TransientStats {
            steps: step,
            newton_iters: total_newton,
            lu_factorizations: total_lu,
            used_linear_fast_path: false,
            converged: t >= cfg.t_end - 1e-12 * (cfg.t_end - cfg.t_start).max(1.0),
        })
    }
}
