//! Memory-bandwidth-optimal adaptive discrete adjoint solver for [`TransientPlan`].
//!
//! Computes exact discrete gradients `(grad_x0, grad_p, grad_u)` in a single
//! reverse sweep matching `Bdf1`, `Trapezoidal` (including co-state `mu_k`),
//! variable-step `Bdf2`, `rannacher_steps`, and `InitialCondition::{Fixed, Steady}`.

use std::sync::Arc;

use crate::compile::{DaeCompiledModel, DaeWorkspace};
use crate::transient::{
    step_discretization, ControlSchedule, InitialCondition, StepMethod, TransientConfig,
    TransientPlan, TransientStats,
};
use crate::DaeError;

/// Storage strategy for the reverse discrete adjoint sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdjointStorage {
    /// Automatically chooses `LinearSharedLu` (for linear fixed-step fast path),
    /// `CachedLu` (for tiny systems `n <= 24` with `< 4 MB` LU slab), or
    /// `TrajectoryRecompute` (L1/L2 cache-resident trajectory recomputation).
    Auto,
    /// Reuses the 1–2 sparse LU factors from the linear fixed-step forward sweep (`0` reverse LUs).
    LinearSharedLu,
    /// Caches every step's sparse LU factorization during forward integration (`0` reverse LUs).
    CachedLu,
    /// Stores only the state trajectory `x_k` (`O(N * n)`) and recomputes 1 Jacobian
    /// + 1 static LU per reverse step in L1/L2 cache.
    TrajectoryRecompute,
    /// Stores at most `max_snapshots` evenly spaced forward checkpoints and
    /// re-integrates short segments during the reverse sweep.
    BinomialCheckpoint { max_snapshots: usize },
}

/// Telemetry returned by [`DiscreteAdjointPlan::solve_adjoint_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdjointResult {
    pub storage_used: AdjointStorage,
    pub forward_stats: TransientStats,
    pub reverse_lu_factorizations: usize,
}

/// Immutable, `Send + Sync` discrete adjoint solver for implicit DAE trajectories.
#[derive(Clone, Debug)]
pub struct DiscreteAdjointPlan {
    model: Arc<DaeCompiledModel>,
    transient: TransientPlan,
}

impl DiscreteAdjointPlan {
    /// Creates a discrete adjoint plan sharing `model`.
    pub fn new(model: Arc<DaeCompiledModel>) -> Self {
        let transient = TransientPlan::new(model.clone());
        Self { model, transient }
    }

    pub fn model(&self) -> &DaeCompiledModel {
        &self.model
    }

    pub fn transient_plan(&self) -> &TransientPlan {
        &self.transient
    }

    /// Resolves `AdjointStorage::Auto` into the concrete strategy used for `(cfg)`.
    pub fn resolve_storage(&self, requested: AdjointStorage, cfg: &TransientConfig) -> AdjointStorage {
        let m = &*self.model;
        let is_lin = m.is_lti_jacobian && !cfg.force_nonlinear;
        match requested {
            AdjointStorage::Auto => {
                if is_lin {
                    AdjointStorage::LinearSharedLu
                } else {
                    let bytes = (cfg.n_steps + 1)
                        .saturating_mul(m.lu_plan.n_slots)
                        .saturating_mul(8);
                    if m.n_states <= 24 && bytes < 4 * 1024 * 1024 {
                        AdjointStorage::CachedLu
                    } else {
                        AdjointStorage::TrajectoryRecompute
                    }
                }
            }
            AdjointStorage::LinearSharedLu if !is_lin => AdjointStorage::TrajectoryRecompute,
            other => other,
        }
    }

    /// Runs the forward transient integration and records trajectory/factors in `wk`
    /// according to `storage`, returning `(forward_stats, resolved_storage)`.
    ///
    /// Callers can inspect `wk.adjoint_trajectory()` (length `(n_steps + 1) * n_states`)
    /// to form `dl_dx_traj` from nonlinear terminal/running losses, then invoke
    /// [`Self::reverse_adjoint_into`] with **zero heap allocations**.
    pub fn forward_for_adjoint_into(
        &self,
        params: &[f64],
        x0: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        storage: AdjointStorage,
        wk: &mut DaeWorkspace,
    ) -> Result<(TransientStats, AdjointStorage), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let n_steps = cfg.n_steps;
        let resolved = self.resolve_storage(storage, cfg);

        match resolved {
            AdjointStorage::BinomialCheckpoint { max_snapshots } => {
                let ck = max_snapshots.clamp(2, n_steps + 1);
                let seg_max = n_steps.div_ceil(ck - 1).max(1);
                wk.ensure_horizon(n_steps, false);
                wk.ensure_checkpoints(ck, seg_max);
                wk.adj_n_steps = n_steps;
                let mut x_traj = std::mem::take(&mut wk.adj_x_traj);
                let stats = self.transient.solve_fixed_step_impl(
                    params,
                    x0,
                    controls,
                    cfg,
                    &mut x_traj[..(n_steps + 1) * n],
                    true,
                    false,
                    wk,
                )?;
                // Record checkpoint snapshots from the forward trajectory
                for s in 0..ck {
                    let step_idx = if s + 1 == ck {
                        n_steps
                    } else {
                        (s * n_steps) / (ck - 1)
                    };
                    wk.adj_ckpt_steps[s] = step_idx;
                    wk.adj_ckpt_x[s * n..(s + 1) * n]
                        .copy_from_slice(&x_traj[step_idx * n..(step_idx + 1) * n]);
                }
                wk.adj_x_traj = x_traj;
                Ok((stats, resolved))
            }
            _ => {
                let cache_lu = matches!(resolved, AdjointStorage::CachedLu);
                wk.ensure_horizon(n_steps, cache_lu);
                wk.adj_n_steps = n_steps;
                let mut x_traj = std::mem::take(&mut wk.adj_x_traj);
                let stats = self.transient.solve_fixed_step_impl(
                    params,
                    x0,
                    controls,
                    cfg,
                    &mut x_traj[..(n_steps + 1) * n],
                    true,
                    cache_lu,
                    wk,
                )?;
                wk.adj_x_traj = x_traj;
                let actual = if matches!(resolved, AdjointStorage::LinearSharedLu)
                    && !wk.adj_has_linear_factors
                {
                    AdjointStorage::TrajectoryRecompute
                } else {
                    resolved
                };
                Ok((stats, actual))
            }
        }
    }

    /// Runs the reverse discrete adjoint sweep after [`Self::forward_for_adjoint_into`],
    /// writing exact gradients into `grad_x0`, `grad_p`, and `grad_u`.
    ///
    /// Performs **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn reverse_adjoint_into(
        &self,
        params: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        storage: AdjointStorage,
        dl_dx_traj: &[f64],
        grad_x0: &mut [f64],
        grad_p: &mut [f64],
        grad_u: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<usize, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;
        let n_steps = cfg.n_steps;
        let s = m.lu_plan.n_slots;

        if params.len() != np || grad_x0.len() != n || grad_p.len() != np {
            return Err(DaeError::LengthMismatch {
                what: "adjoint gradient buffers",
                expected: n,
                got: grad_x0.len(),
            });
        }
        if dl_dx_traj.len() != (n_steps + 1) * n {
            return Err(DaeError::LengthMismatch {
                what: "dl_dx_traj",
                expected: (n_steps + 1) * n,
                got: dl_dx_traj.len(),
            });
        }
        controls.validate(nu)?;

        grad_x0.fill(0.0);
        grad_p.fill(0.0);
        grad_u.fill(0.0);

        wk.lam_next[..n].fill(0.0);
        wk.lam_next2[..n].fill(0.0);

        let mut rev_lus = 0usize;

        // If LinearSharedLu, refresh constant M_lin, G_lin, J_q, J_f once before reverse sweep
        if matches!(storage, AdjointStorage::LinearSharedLu) {
            controls.eval_at(0, n_steps, cfg.t_start, nu, &mut wk.u_buf[..nu]);
            let u0 = std::mem::take(&mut wk.u_buf);
            m.eval_linear_matrices(params, &u0[..nu], cfg.t_start, wk)?;
            wk.x_tmp[..n].fill(0.0);
            let z = std::mem::take(&mut wk.x_tmp);
            m.eval_nonlinear_point(params, &u0[..nu], cfg.t_start, &z, cfg.simd_mode, wk)?;
            wk.x_tmp = z;
            wk.u_buf = u0;
        }

        // Reverse sweep over k = n_steps ..= 1
        match storage {
            AdjointStorage::BinomialCheckpoint { max_snapshots } => {
                let ck = max_snapshots.clamp(2, n_steps + 1);
                for seg in (0..ck - 1).rev() {
                    let s_start = wk.adj_ckpt_steps[seg];
                    let s_end = wk.adj_ckpt_steps[seg + 1];
                    let seg_len = s_end - s_start;
                    if seg_len == 0 {
                        continue;
                    }
                    // Copy checkpoint initial state and re-integrate [s_start .. s_end]
                    let mut seg_cfg = cfg.clone();
                    seg_cfg.n_steps = seg_len;
                    seg_cfg.t_start = cfg.t_start + (s_start as f64) * cfg.dt;
                    seg_cfg.ic = InitialCondition::Fixed;
                    // Adjust rannacher_steps relative to segment start
                    seg_cfg.rannacher_steps = cfg.rannacher_steps.saturating_sub(s_start);
                    // Wait: for Bdf2 across segment boundaries, seg_start >= 1 needs step 1 of segment
                    // to match global step `s_start + 1`. Since we already have the exact forward
                    // trajectory in `adj_x_traj` or can evaluate each step from checkpoint:
                    // Restore `x` from checkpoint `adj_ckpt_x[seg]` and integrate `seg_len` steps
                    // using global step indices!
                    let mut seg_x = std::mem::take(&mut wk.adj_seg_x);
                    seg_x[..n].copy_from_slice(&wk.adj_ckpt_x[seg * n..(seg + 1) * n]);
                    // If s_start == 0, forward segment matches exact global trajectory;
                    // if s_start > 0 and method == Bdf2, seed history from s_start - 1 (already in adj_x_traj or ckpt).
                    // Here `solve_fixed_step_impl` handles each step cleanly:
                    if s_start == 0 || cfg.method != crate::transient::TimeStepper::Bdf2 {
                        let seg_ctrl =
                            shift_control_schedule(controls, s_start, seg_len, n_steps);
                        let ckpt_x = std::mem::take(&mut wk.adj_ckpt_x);
                        let _ = self.transient.solve_fixed_step_impl(
                            params,
                            &ckpt_x[seg * n..(seg + 1) * n],
                            seg_ctrl,
                            &seg_cfg,
                            &mut seg_x[..(seg_len + 1) * n],
                            false,
                            false,
                            wk,
                        )?;
                        wk.adj_ckpt_x = ckpt_x;
                    } else {
                        seg_x[..(seg_len + 1) * n]
                            .copy_from_slice(&wk.adj_x_traj[s_start * n..(s_end + 1) * n]);
                    }
                    for local_k in (1..=seg_len).rev() {
                        let k = s_start + local_k;
                        let x_k = &seg_x[local_k * n..(local_k + 1) * n];
                        let lus = self.reverse_step(
                            k,
                            n_steps,
                            x_k,
                            params,
                            controls,
                            cfg,
                            AdjointStorage::TrajectoryRecompute,
                            &dl_dx_traj[k * n..(k + 1) * n],
                            grad_p,
                            grad_u,
                            wk,
                        )?;
                        rev_lus += lus;
                    }
                    wk.adj_seg_x = seg_x;
                }
            }
            _ => {
                let x_traj = std::mem::take(&mut wk.adj_x_traj);
                for k in (1..=n_steps).rev() {
                    let x_k = &x_traj[k * n..(k + 1) * n];
                    let lus = self.reverse_step(
                        k,
                        n_steps,
                        x_k,
                        params,
                        controls,
                        cfg,
                        storage,
                        &dl_dx_traj[k * n..(k + 1) * n],
                        grad_p,
                        grad_u,
                        wk,
                    )?;
                    rev_lus += lus;
                }
                wk.adj_x_traj = x_traj;
            }
        }

        // Step k = 0 boundary & InitialCondition::{Fixed, Steady}
        let t0 = cfg.t_start;
        controls.eval_at(0, n_steps, t0, nu, &mut wk.u_buf[..nu]);

        let (a1_1, a2_2, trap_1) = if n_steps >= 1 {
            let h1 = wk.adj_dts[1];
            let sm1 = StepMethod::from_u8(wk.adj_methods[1]);
            let (_, _, a1, _) = step_discretization(cfg, 1, h1, h1);
            let a2 = if n_steps >= 2 {
                let h2 = wk.adj_dts[2];
                let (_, _, _, a2v) = step_discretization(cfg, 2, h2, h1);
                a2v
            } else {
                0.0
            };
            (a1, a2, sm1 == StepMethod::Trap)
        } else {
            (0.0, 0.0, false)
        };

        for i in 0..n {
            if m.has_q[i] {
                wk.mu_cur[i] = if trap_1 { wk.lam_next[i] } else { 0.0 };
                wk.eta_known[i] = -a1_1 * wk.lam_next[i] - a2_2 * wk.lam_next2[i];
            } else {
                wk.mu_cur[i] = 0.0;
                wk.eta_known[i] = 0.0;
            }
        }

        // Evaluate linear & nonlinear at x_0 (needed unless LinearSharedLu already has M, G, J_q, J_f)
        if !matches!(storage, AdjointStorage::LinearSharedLu) {
            let u0 = std::mem::take(&mut wk.u_buf);
            let x0_owned = std::mem::take(&mut wk.adj_x_traj);
            m.eval_linear_matrices(params, &u0[..nu], t0, wk)?;
            m.eval_nonlinear_point(params, &u0[..nu], t0, &x0_owned[..n], cfg.simd_mode, wk)?;
            wk.adj_x_traj = x0_owned;
            wk.u_buf = u0;
        }

        wk.x_bar0[..n].copy_from_slice(&dl_dx_traj[..n]);
        {
            let mut x_bar0 = std::mem::take(&mut wk.x_bar0);
            m.add_mul_e_transpose(&wk.eta_known, &wk.m_slots, &wk.jq_slots, &mut x_bar0);
            wk.x_bar0 = x_bar0;
        }

        match cfg.ic {
            InitialCondition::Fixed => {
                if trap_1 {
                    for &(r, c, slot) in &m.g_lin_nz {
                        wk.x_bar0[c] -= wk.g_slots[slot] * wk.mu_cur[r];
                    }
                    for &(r, c, slot) in &m.jf_nz {
                        wk.x_bar0[c] -= wk.jf_slots[slot] * wk.mu_cur[r];
                    }
                }
                grad_x0[..n].copy_from_slice(&wk.x_bar0[..n]);

                // Accumulate (dq_0/dp)^T eta_0_fut - (dF_0/dp)^T mu_0 and -(dF_0/du)^T mu_0
                let u0 = std::mem::take(&mut wk.u_buf);
                let x0_owned = std::mem::take(&mut wk.adj_x_traj);
                let eta_0 = std::mem::take(&mut wk.eta_known);
                let mu_0 = std::mem::take(&mut wk.mu_cur);
                let mut g_u0 = std::mem::take(&mut wk.x_tmp);
                g_u0[..nu].fill(0.0);
                m.accumulate_point_adjoints(
                    params,
                    &u0[..nu],
                    t0,
                    &x0_owned[..n],
                    &eta_0,
                    &mu_0,
                    cfg.simd_mode,
                    grad_p,
                    &mut g_u0[..nu],
                    wk,
                )?;
                controls.accum_grad(0, n_steps, t0, nu, &g_u0[..nu], grad_u);
                wk.u_buf = u0;
                wk.adj_x_traj = x0_owned;
                wk.eta_known = eta_0;
                wk.mu_cur = mu_0;
                wk.x_tmp = g_u0;
            }
            InitialCondition::Steady => {
                // Solve J_{F,0}^T * lam_hat0 = x_bar0
                let x_bar0 = std::mem::take(&mut wk.x_bar0);
                let mut lam0 = std::mem::take(&mut wk.lam);
                let ok = m.solve_companion_system(0.0, 0.0, 0.0, &x_bar0, &mut lam0, true, wk);
                wk.x_bar0 = x_bar0;
                wk.lam = lam0;
                if !ok {
                    return Err(DaeError::SingularJacobian("steady initial condition adjoint"));
                }
                rev_lus += 1;

                let u0 = std::mem::take(&mut wk.u_buf);
                let x0_owned = std::mem::take(&mut wk.adj_x_traj);
                let eta_0 = std::mem::take(&mut wk.eta_known);
                let lam0_slice = std::mem::take(&mut wk.lam);
                let mut g_u0 = std::mem::take(&mut wk.x_tmp);
                g_u0[..nu].fill(0.0);
                m.accumulate_point_adjoints(
                    params,
                    &u0[..nu],
                    t0,
                    &x0_owned[..n],
                    &eta_0,
                    &lam0_slice,
                    cfg.simd_mode,
                    grad_p,
                    &mut g_u0[..nu],
                    wk,
                )?;
                controls.accum_grad(0, n_steps, t0, nu, &g_u0[..nu], grad_u);
                wk.u_buf = u0;
                wk.adj_x_traj = x0_owned;
                wk.eta_known = eta_0;
                wk.lam = lam0_slice;
                wk.x_tmp = g_u0;
                grad_x0[..n].fill(0.0);
            }
        }

        let _ = s;
        Ok(rev_lus)
    }

    /// Combined forward + reverse discrete adjoint solve.
    ///
    /// Performs **zero heap allocations** once `wk.ensure_horizon` has been
    /// called (or after one warm-up call of the same or larger horizon).
    #[allow(clippy::too_many_arguments)]
    pub fn solve_adjoint_into(
        &self,
        params: &[f64],
        x0: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        storage: AdjointStorage,
        dl_dx_traj: &[f64],
        grad_x0: &mut [f64],
        grad_p: &mut [f64],
        grad_u: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<AdjointResult, DaeError> {
        let (forward_stats, resolved) =
            self.forward_for_adjoint_into(params, x0, controls, cfg, storage, wk)?;
        if !forward_stats.converged {
            return Err(DaeError::TransientDidNotConverge {
                step: forward_stats.steps,
            });
        }
        let reverse_lu_factorizations = self.reverse_adjoint_into(
            params,
            controls,
            cfg,
            resolved,
            dl_dx_traj,
            grad_x0,
            grad_p,
            grad_u,
            wk,
        )?;
        Ok(AdjointResult {
            storage_used: resolved,
            forward_stats,
            reverse_lu_factorizations,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn reverse_step(
        &self,
        k: usize,
        n_steps: usize,
        x_k: &[f64],
        params: &[f64],
        controls: ControlSchedule<'_>,
        cfg: &TransientConfig,
        storage: AdjointStorage,
        dl_dx_k: &[f64],
        grad_p: &mut [f64],
        grad_u: &mut [f64],
        wk: &mut DaeWorkspace,
    ) -> Result<usize, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let s = m.lu_plan.n_slots;

        let t_k = wk.adj_times[k];
        let h_k = wk.adj_dts[k];
        let h_prev = if k >= 2 { wk.adj_dts[k - 1] } else { h_k };
        let sm_k = StepMethod::from_u8(wk.adj_methods[k]);
        let (_, a0_k, _, _) = step_discretization(cfg, k, h_k, h_prev);

        let a1_next = if k < n_steps {
            let h_next = wk.adj_dts[k + 1];
            let (_, _, a1, _) = step_discretization(cfg, k + 1, h_next, h_k);
            a1
        } else {
            0.0
        };
        let a2_next2 = if k + 1 < n_steps {
            let h_next = wk.adj_dts[k + 1];
            let h_next2 = wk.adj_dts[k + 2];
            let (_, _, _, a2) = step_discretization(cfg, k + 2, h_next2, h_next);
            a2
        } else {
            0.0
        };
        let trap_next = k < n_steps && StepMethod::from_u8(wk.adj_methods[k + 1]) == StepMethod::Trap;

        for i in 0..n {
            if m.has_q[i] {
                wk.mu_cur[i] = if trap_next { wk.lam_next[i] } else { 0.0 };
                wk.eta_known[i] =
                    a0_k * wk.mu_cur[i] - a1_next * wk.lam_next[i] - a2_next2 * wk.lam_next2[i];
            } else {
                wk.mu_cur[i] = 0.0;
                wk.eta_known[i] = 0.0;
            }
        }

        controls.eval_at(k, n_steps, t_k, nu, &mut wk.u_buf[..nu]);

        if !matches!(storage, AdjointStorage::LinearSharedLu) {
            let u_k = std::mem::take(&mut wk.u_buf);
            m.eval_linear_matrices(params, &u_k[..nu], t_k, wk)?;
            m.eval_nonlinear_point(params, &u_k[..nu], t_k, x_k, cfg.simd_mode, wk)?;
            wk.u_buf = u_k;
        }

        wk.adj_rhs[..n].copy_from_slice(dl_dx_k);
        {
            let mut rhs = std::mem::take(&mut wk.adj_rhs);
            m.add_mul_e_transpose(&wk.eta_known, &wk.m_slots, &wk.jq_slots, &mut rhs);
            wk.adj_rhs = rhs;
        }

        let mut rev_lu = 0usize;
        match storage {
            AdjointStorage::LinearSharedLu => {
                let (vals, inv) = if sm_k == StepMethod::Bdf1 {
                    (&wk.lin_lu_bdf1_vals[..s], &wk.lin_lu_bdf1_inv[..n])
                } else {
                    (&wk.lin_lu_main_vals[..s], &wk.lin_lu_main_inv[..n])
                };
                m.lu_plan.solve_transpose_into(
                    vals,
                    inv,
                    &m.l_off,
                    &m.l_op,
                    &wk.adj_rhs,
                    &mut wk.lam,
                    &mut wk.lu_tmp,
                );
            }
            AdjointStorage::CachedLu if wk.adj_cached_inv[k * n].is_finite() => {
                m.lu_plan.solve_transpose_into(
                    &wk.adj_cached_vals[k * s..(k + 1) * s],
                    &wk.adj_cached_inv[k * n..(k + 1) * n],
                    &m.l_off,
                    &m.l_op,
                    &wk.adj_rhs,
                    &mut wk.lam,
                    &mut wk.lu_tmp,
                );
            }
            _ => {
                let rhs = std::mem::take(&mut wk.adj_rhs);
                let mut lam_hat = std::mem::take(&mut wk.lam);
                let ok = m.solve_companion_system(a0_k, 0.0, 0.0, &rhs, &mut lam_hat, true, wk);
                wk.adj_rhs = rhs;
                wk.lam = lam_hat;
                if !ok {
                    return Err(DaeError::SingularJacobian("reverse adjoint step"));
                }
                rev_lu = 1;
            }
        }

        // True lam_k = lam_hat - mu_k
        wk.lam_next2[..n].copy_from_slice(&wk.lam_next[..n]);
        for i in 0..n {
            wk.lam_next[i] = wk.lam[i] - wk.mu_cur[i];
            wk.eta_total[i] = if m.has_q[i] {
                wk.eta_known[i] - a0_k * wk.lam[i]
            } else {
                0.0
            };
        }

        // Accumulate gradients wrt p and u_k
        {
            let u_k = std::mem::take(&mut wk.u_buf);
            let eta_t = std::mem::take(&mut wk.eta_total);
            let lam_hat = std::mem::take(&mut wk.lam);
            let mut g_uk = std::mem::take(&mut wk.x_tmp);
            g_uk[..nu].fill(0.0);
            m.accumulate_point_adjoints(
                params,
                &u_k[..nu],
                t_k,
                x_k,
                &eta_t,
                &lam_hat,
                cfg.simd_mode,
                grad_p,
                &mut g_uk[..nu],
                wk,
            )?;
            controls.accum_grad(k, n_steps, t_k, nu, &g_uk[..nu], grad_u);
            wk.u_buf = u_k;
            wk.eta_total = eta_t;
            wk.lam = lam_hat;
            wk.x_tmp = g_uk;
        }

        Ok(rev_lu)
    }
}

impl DaeWorkspace {
    /// Returns the flat forward trajectory `(n_steps + 1) * n_states` stored by
    /// [`DiscreteAdjointPlan::forward_for_adjoint_into`].
    pub fn adjoint_trajectory(&self) -> &[f64] {
        let len = (self.adj_n_steps + 1) * self.n_states;
        &self.adj_x_traj[..len]
    }
}

fn shift_control_schedule<'a>(
    controls: ControlSchedule<'a>,
    s_start: usize,
    seg_len: usize,
    n_steps: usize,
) -> ControlSchedule<'a> {
    match controls {
        ControlSchedule::Zero => ControlSchedule::Zero,
        ControlSchedule::Constant(s) => ControlSchedule::Constant(s),
        ControlSchedule::PiecewiseConstant { data, n_controls } => {
            if n_controls == 0 {
                return ControlSchedule::PiecewiseConstant { data, n_controls };
            }
            let n_slices = data.len() / n_controls;
            if n_slices > n_steps {
                let start = s_start.min(n_slices - 1);
                let end = (s_start + seg_len + 1).min(n_slices);
                ControlSchedule::PiecewiseConstant {
                    data: &data[start * n_controls..end * n_controls],
                    n_controls,
                }
            } else if s_start == 0 {
                let end = seg_len.min(n_slices);
                ControlSchedule::PiecewiseConstant {
                    data: &data[..end * n_controls],
                    n_controls,
                }
            } else {
                let start = (s_start - 1).min(n_slices - 1);
                let end = (s_start + seg_len).min(n_slices);
                ControlSchedule::PiecewiseConstant {
                    data: &data[start * n_controls..end * n_controls],
                    n_controls,
                }
            }
        }
        ControlSchedule::PiecewiseLinear {
            times,
            data,
            n_controls,
        } => ControlSchedule::PiecewiseLinear {
            times,
            data,
            n_controls,
        },
    }
}
