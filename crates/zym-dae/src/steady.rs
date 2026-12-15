//! Compiled steady-state nonlinear solver (Newton + C12i Safe-Pivot PTC +
//! source stepping) and $O(1)$ implicit-function VJP adjoint.

use std::sync::Arc;

use zym_core::SimdMode;
use zym_jit::eval_multi_real_ptrs_into;

use crate::compile::{eval_lin_coeff, DaeCompiledModel, DaeWorkspace};
use crate::lu_simd::{self, RealKernel};
use crate::DaeError;

/// Configuration for [`SteadyPlan`].
#[derive(Clone, Debug)]
pub struct SteadyConfig {
    pub abs_tol: f64,
    pub rel_tol: f64,
    pub step_tol: f64,
    pub max_iters: usize,
    pub max_step: f64,
    pub gmin: f64,
    pub enable_ptc: bool,
    pub enable_source_stepping: bool,
    pub simd_mode: SimdMode,
    pub t0: f64,
}

impl Default for SteadyConfig {
    fn default() -> Self {
        Self {
            abs_tol: 1e-11,
            rel_tol: 1e-11,
            step_tol: 1e-11,
            max_iters: 50,
            max_step: f64::INFINITY,
            gmin: 0.0,
            enable_ptc: true,
            enable_source_stepping: true,
            simd_mode: SimdMode::Auto,
            t0: 0.0,
        }
    }
}

/// Outcome of a single-point [`SteadyPlan::solve_checked_into`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SteadyResult {
    pub converged: bool,
    pub iters: usize,
    pub residual: f64,
    pub used_ptc: bool,
}

/// Immutable, `Send + Sync` steady-state solver and implicit-function adjoint.
#[derive(Clone, Debug)]
pub struct SteadyPlan {
    model: Arc<DaeCompiledModel>,
}

impl SteadyPlan {
    /// Creates a steady-state plan sharing `model`.
    pub fn new(model: Arc<DaeCompiledModel>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &DaeCompiledModel {
        &self.model
    }

    /// Evaluates the steady-state residual `R_ss(x) = G_lin(p) x + f_nl(x, u0, p, t0) - b_lin(u0, p, t0)`.
    pub fn eval_residual_into(
        &self,
        params: &[f64],
        u0: &[f64],
        x: &[f64],
        t0: f64,
        res_out: &mut [f64],
        simd_mode: SimdMode,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        validate_steady_slices(m, params, u0, x, res_out)?;
        m.eval_linear_matrices(params, u0, t0, wk)?;
        m.eval_linear_rhs(params, u0, t0, wk)?;
        m.eval_nonlinear_point(params, u0, t0, x, simd_mode, wk)?;

        res_out[..n].fill(0.0);
        m.add_mul_g_lin(x, &wk.g_slots, res_out);
        for i in 0..n {
            res_out[i] += wk.f_val[i] - wk.b_val[i];
        }
        Ok(())
    }

    /// Solves the steady-state system `G_lin(p) x* + f_nl(x*, u0, p, t0) - b_lin(u0, p, t0) = 0`.
    ///
    /// Performs **zero heap allocations** when `wk` was created for `model`.
    pub fn solve_checked_into(
        &self,
        params: &[f64],
        u0: &[f64],
        x_io: &mut [f64],
        cfg: &SteadyConfig,
        wk: &mut DaeWorkspace,
    ) -> Result<SteadyResult, DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        validate_steady_slices(m, params, u0, x_io, x_io)?;

        m.eval_linear_matrices(params, u0, cfg.t0, wk)?;
        m.eval_linear_rhs(params, u0, cfg.t0, wk)?;

        // Fast linear steady solve: 0 Newton iterations.
        if m.is_linear_in_x {
            m.eval_nonlinear_point(params, u0, cfg.t0, x_io, cfg.simd_mode, wk)?;
            wk.rhs[..n].fill(0.0);
            m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.rhs);
            for i in 0..n {
                wk.rhs[i] = -(wk.rhs[i] + wk.f_val[i] - wk.b_val[i]);
            }
            let ok = m.solve_companion_rhs_dx(0.0, 0.0, 0.0, wk);
            if ok {
                for i in 0..n {
                    x_io[i] += wk.dx[i];
                }
                m.eval_nonlinear_point(params, u0, cfg.t0, x_io, cfg.simd_mode, wk)?;
                wk.rhs[..n].fill(0.0);
                m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.rhs);
                let mut res = 0.0f64;
                for i in 0..n {
                    let r = wk.rhs[i] + wk.f_val[i] - wk.b_val[i];
                    res = res.max(r.abs());
                }
                if res.is_finite() && res <= cfg.abs_tol.max(1e-10) {
                    return Ok(SteadyResult {
                        converged: true,
                        iters: 0,
                        residual: res,
                        used_ptc: false,
                    });
                }
            }
        }

        // Attempt 0: direct Newton
        let mut total_iters = 0usize;
        let (conv, iters, mut last_res) = self.newton_scalar(
            params,
            u0,
            cfg.t0,
            x_io,
            1.0,
            cfg.gmin,
            0.0,
            None,
            cfg.max_iters,
            cfg.max_step,
            cfg.abs_tol,
            cfg.step_tol,
            cfg.simd_mode,
            wk,
        )?;
        total_iters += iters;
        if conv && cfg.gmin == 0.0 {
            return Ok(SteadyResult {
                converged: true,
                iters: total_iters,
                residual: last_res,
                used_ptc: false,
            });
        }
        if conv && cfg.gmin > 0.0 {
            let (p_conv, p_iters, p_res) = self.newton_scalar(
                params,
                u0,
                cfg.t0,
                x_io,
                1.0,
                0.0,
                0.0,
                None,
                cfg.max_iters,
                f64::INFINITY,
                cfg.abs_tol,
                cfg.step_tol,
                cfg.simd_mode,
                wk,
            )?;
            total_iters += p_iters;
            if p_conv {
                return Ok(SteadyResult {
                    converged: true,
                    iters: total_iters,
                    residual: p_res,
                    used_ptc: false,
                });
            }
        }

        wk.entry_x[..n].copy_from_slice(x_io);

        // Phase 1: C12i Delayed-Polish Pseudo-Transient Continuation (PTC)
        if cfg.enable_ptc {
            let mut g = 1e-2f64;
            wk.anchor[..n].copy_from_slice(x_io);
            let mut total_ptc = 0usize;
            for _ in 0..120 {
                let (ptc_ok, ptc_iters, _ptc_res) = self.newton_scalar(
                    params,
                    u0,
                    cfg.t0,
                    x_io,
                    1.0,
                    cfg.gmin,
                    g,
                    Some(true),
                    15,
                    f64::INFINITY,
                    cfg.abs_tol,
                    cfg.step_tol,
                    cfg.simd_mode,
                    wk,
                )?;
                total_ptc += ptc_iters;
                if ptc_ok && x_io.iter().all(|v| v.is_finite()) {
                    wk.anchor[..n].copy_from_slice(x_io);
                    if g <= 1e-6 {
                        let (pol_ok, pol_iters, pol_res) = self.newton_scalar(
                            params,
                            u0,
                            cfg.t0,
                            x_io,
                            1.0,
                            0.0,
                            0.0,
                            None,
                            cfg.max_iters,
                            f64::INFINITY,
                            cfg.abs_tol,
                            cfg.step_tol,
                            cfg.simd_mode,
                            wk,
                        )?;
                        total_ptc += pol_iters;
                        if pol_ok
                            && x_io.iter().all(|v| v.is_finite())
                            && pol_res <= cfg.abs_tol.max(1e-11)
                        {
                            return Ok(SteadyResult {
                                converged: true,
                                iters: total_iters + total_ptc,
                                residual: pol_res,
                                used_ptc: true,
                            });
                        }
                        // Mandatory anchor restore on failed polish
                        x_io.copy_from_slice(&wk.anchor[..n]);
                    }
                    g = (g * 0.35).max(1e-12);
                } else {
                    x_io.copy_from_slice(&wk.anchor[..n]);
                    g *= 4.0;
                    if g > 1e3 {
                        break;
                    }
                }
            }
            total_iters += total_ptc;
            x_io.copy_from_slice(&wk.entry_x[..n]);
        }

        // Phase 2: Source stepping with gmin retirement
        if cfg.enable_source_stepping {
            let mut alpha = 0.0f64;
            let mut share = 1.0f64 / 16.0;
            let mut last_good_valid = false;
            let step_clamp = if cfg.max_step.is_finite() {
                cfg.max_step.min(1.0)
            } else {
                1.0
            };

            for _ in 0..1024 {
                if alpha >= 1.0 {
                    break;
                }
                let target = (alpha + (1.0 - alpha) * share).min(1.0);
                let mut ok = false;
                for &g_floor in &[1e-3, 1e-6, 1e-9, cfg.gmin] {
                    let (s_ok, s_iters, s_res) = self.newton_scalar(
                        params,
                        u0,
                        cfg.t0,
                        x_io,
                        target,
                        g_floor,
                        0.0,
                        None,
                        cfg.max_iters,
                        step_clamp,
                        cfg.abs_tol,
                        cfg.step_tol,
                        cfg.simd_mode,
                        wk,
                    )?;
                    total_iters += s_iters;
                    last_res = s_res;
                    if s_ok {
                        ok = true;
                        break;
                    }
                }
                if ok {
                    wk.anchor[..n].copy_from_slice(x_io);
                    last_good_valid = true;
                    alpha = target;
                    share = (share * 1.5).min(0.5);
                } else {
                    if last_good_valid {
                        x_io.copy_from_slice(&wk.anchor[..n]);
                    } else {
                        x_io.copy_from_slice(&wk.entry_x[..n]);
                    }
                    share *= 0.5;
                    if share < 1e-6 {
                        break;
                    }
                }
            }

            if (alpha - 1.0).abs() < 1e-12 {
                let (pol_ok, pol_iters, pol_res) = self.newton_scalar(
                    params,
                    u0,
                    cfg.t0,
                    x_io,
                    1.0,
                    0.0,
                    0.0,
                    None,
                    cfg.max_iters,
                    f64::INFINITY,
                    cfg.abs_tol,
                    cfg.step_tol,
                    cfg.simd_mode,
                    wk,
                )?;
                total_iters += pol_iters;
                last_res = pol_res;
                if pol_ok && x_io.iter().all(|v| v.is_finite()) {
                    return Ok(SteadyResult {
                        converged: true,
                        iters: total_iters,
                        residual: pol_res,
                        used_ptc: false,
                    });
                }
            }
        }

        Ok(SteadyResult {
            converged: false,
            iters: total_iters,
            residual: last_res,
            used_ptc: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn newton_scalar(
        &self,
        params: &[f64],
        u0: &[f64],
        t0: f64,
        x_io: &mut [f64],
        alpha_src: f64,
        gmin: f64,
        ptc_g: f64,
        use_anchor: Option<bool>,
        max_iters: usize,
        max_step: f64,
        abs_tol: f64,
        step_tol: f64,
        simd_mode: SimdMode,
        wk: &mut DaeWorkspace,
    ) -> Result<(bool, usize, f64), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let mut last_res;
        let mut iters = 0usize;
        let in_ptc = ptc_g > 0.0;

        for iter in 0..max_iters {
            m.eval_nonlinear_point(params, u0, t0, x_io, simd_mode, wk)?;
            wk.rhs[..n].fill(0.0);
            m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.rhs);

            let mut res_max = 0.0f64;
            for i in 0..n {
                let mut r = wk.rhs[i] + wk.f_val[i] - alpha_src * wk.b_val[i];
                if m.regularizable[i] {
                    if ptc_g != 0.0 && use_anchor.unwrap_or(false) {
                        r += ptc_g * (x_io[i] - wk.anchor[i]);
                    }
                    if gmin != 0.0 {
                        r += gmin * x_io[i];
                    }
                }
                if !r.is_finite() {
                    return Ok((false, iters, f64::INFINITY));
                }
                wk.rhs[i] = -r;
                res_max = res_max.max(r.abs());
            }
            last_res = res_max;
            if res_max <= abs_tol {
                return Ok((true, iters, res_max));
            }

            iters = iter + 1;
            let solved = m.solve_companion_rhs_dx(0.0, ptc_g, gmin, wk);
            if !solved {
                return Ok((false, iters, last_res));
            }

            let mut dx_max = 0.0f64;
            for i in 0..n {
                let d = wk.dx[i];
                if !d.is_finite() {
                    return Ok((false, iters, last_res));
                }
                dx_max = dx_max.max(d.abs());
            }

            let mut scale = if max_step.is_finite() && dx_max > max_step {
                max_step / dx_max
            } else {
                1.0
            };

            // Mild Armijo-like safeguard for direct Newton (disabled inside PTC so
            // exact backward-Euler step size controlled by `ptc_g` is preserved).
            if !in_ptc && scale == 1.0 && res_max > 1.0 {
                wk.x_save[..n].copy_from_slice(x_io);
                for _bt in 0..4 {
                    for i in 0..n {
                        x_io[i] = wk.x_save[i] + scale * wk.dx[i];
                    }
                    m.eval_nonlinear_point(params, u0, t0, x_io, simd_mode, wk)?;
                    wk.x_tmp[..n].fill(0.0);
                    m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.x_tmp);
                    let mut cand_res = 0.0f64;
                    let mut finite = true;
                    for i in 0..n {
                        let mut r = wk.x_tmp[i] + wk.f_val[i] - alpha_src * wk.b_val[i];
                        if m.regularizable[i] && gmin != 0.0 {
                            r += gmin * x_io[i];
                        }
                        if !r.is_finite() {
                            finite = false;
                            break;
                        }
                        cand_res = cand_res.max(r.abs());
                    }
                    if finite && cand_res <= res_max * 10.0 + 1.0 {
                        break;
                    }
                    scale *= 0.5;
                }
            } else {
                for i in 0..n {
                    x_io[i] += scale * wk.dx[i];
                }
            }

            if scale * dx_max <= step_tol && res_max <= abs_tol * 1e3 {
                // Re-evaluate final residual before declaring convergence
                m.eval_nonlinear_point(params, u0, t0, x_io, simd_mode, wk)?;
                wk.x_tmp[..n].fill(0.0);
                m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.x_tmp);
                let mut final_res = 0.0f64;
                for i in 0..n {
                    let mut r = wk.x_tmp[i] + wk.f_val[i] - alpha_src * wk.b_val[i];
                    if m.regularizable[i] {
                        if ptc_g != 0.0 && use_anchor.unwrap_or(false) {
                            r += ptc_g * (x_io[i] - wk.anchor[i]);
                        }
                        if gmin != 0.0 {
                            r += gmin * x_io[i];
                        }
                    }
                    final_res = final_res.max(r.abs());
                }
                if final_res.is_finite() && final_res <= abs_tol {
                    return Ok((true, iters, final_res));
                }
            }
        }

        // Final residual check after `max_iters` updates
        m.eval_nonlinear_point(params, u0, t0, x_io, simd_mode, wk)?;
        wk.rhs[..n].fill(0.0);
        m.add_mul_g_lin(x_io, &wk.g_slots, &mut wk.rhs);
        let mut final_res = 0.0f64;
        for i in 0..n {
            let mut r = wk.rhs[i] + wk.f_val[i] - alpha_src * wk.b_val[i];
            if m.regularizable[i] {
                if ptc_g != 0.0 && use_anchor.unwrap_or(false) {
                    r += ptc_g * (x_io[i] - wk.anchor[i]);
                }
                if gmin != 0.0 {
                    r += gmin * x_io[i];
                }
            }
            if !r.is_finite() {
                return Ok((false, iters, f64::INFINITY));
            }
            final_res = final_res.max(r.abs());
        }
        Ok((final_res <= abs_tol, iters, final_res))
    }

    /// Solves `n_corners` steady-state problems in lockstep SIMD (`W = 8` AVX-512 /
    /// `W = 4` AVX2 / `W = 1` Scalar) with per-lane convergence mask freezing and
    /// automatic scalar PTC fallback for any lane that fails lockstep Newton.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_batch_into(
        &self,
        n_corners: usize,
        params_batch: &[f64],
        u0_batch: Option<&[f64]>,
        x_io_batch: &mut [f64],
        converged_out: &mut [bool],
        iters_out: &mut [usize],
        residuals_out: &mut [f64],
        cfg: &SteadyConfig,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let np = m.n_params;
        let nu = m.n_controls;

        if params_batch.len() != n_corners * np {
            return Err(DaeError::LengthMismatch {
                what: "params_batch",
                expected: n_corners * np,
                got: params_batch.len(),
            });
        }
        if let Some(ub) = u0_batch {
            if ub.len() != n_corners * nu {
                return Err(DaeError::LengthMismatch {
                    what: "u0_batch",
                    expected: n_corners * nu,
                    got: ub.len(),
                });
            }
        }
        if x_io_batch.len() != n_corners * n
            || converged_out.len() != n_corners
            || iters_out.len() != n_corners
            || residuals_out.len() != n_corners
        {
            return Err(DaeError::LengthMismatch {
                what: "batch output slices",
                expected: n_corners,
                got: converged_out.len(),
            });
        }
        if n_corners == 0 {
            return Ok(());
        }

        let kernel = RealKernel::from_mode(cfg.simd_mode);
        let max_w = kernel.width();
        wk.ensure_batch(max_w);

        if max_w == 1
            || n_corners == 1
            || (matches!(cfg.simd_mode, SimdMode::Auto) && n_corners <= 2)
        {
            for c in 0..n_corners {
                let p = &params_batch[c * np..(c + 1) * np];
                let x = &mut x_io_batch[c * n..(c + 1) * n];
                let res = if let Some(ub) = u0_batch {
                    let u = &ub[c * nu..(c + 1) * nu];
                    self.solve_checked_into(p, u, x, cfg, wk)?
                } else {
                    wk.u_buf[..nu].fill(0.0);
                    let u_owned = std::mem::take(&mut wk.u_buf);
                    let r = self.solve_checked_into(p, &u_owned[..nu], x, cfg, wk)?;
                    wk.u_buf = u_owned;
                    r
                };
                converged_out[c] = res.converged;
                iters_out[c] = res.iters;
                residuals_out[c] = res.residual;
            }
            return Ok(());
        }

        let s = m.lu_plan.n_slots;
        let mut offset = 0usize;
        while offset < n_corners {
            let real_lanes = (n_corners - offset).min(max_w);
            let w = max_w;

            // Load initial states into SoA `b_x` (padding inactive lanes with lane 0)
            {
                let bx = wk.b_x.as_mut_slice();
                for lane in 0..w {
                    let src_c = offset + lane.min(real_lanes - 1);
                    let src_x = &x_io_batch[src_c * n..(src_c + 1) * n];
                    for i in 0..n {
                        bx[i * w + lane] = src_x[i];
                    }
                }
            }

            // Pre-pack custom_fwd_prog pointer table (states direct from `b_x`) & chunk params/controls/time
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
                    let u = match u0_batch {
                        Some(ub) => &ub[c * nu..(c + 1) * nu],
                        None => &[][..],
                    };
                    for ci in 0..nu {
                        wk.b_custom_in[(n + ci) * w + lane] = u.get(ci).copied().unwrap_or(0.0);
                    }
                    for pi in 0..np {
                        wk.b_custom_in[(n + nu + pi) * w + lane] = p[pi];
                    }
                    wk.b_custom_in[(n + nu + np) * w + lane] = cfg.t0;
                }
            }

            let mut active_mask = (1u32 << real_lanes) - 1;
            let mut lane_iters = [0usize; 8];
            let mut lane_res = [f64::INFINITY; 8];
            let mut need_fallback_mask = 0u32;

            for iter in 0..cfg.max_iters {
                if active_mask == 0 {
                    break;
                }

                // Clear SoA slots and residuals for `w` lanes
                wk.b_vals.as_mut_slice()[..s * w].fill(0.0);
                wk.b_res.as_mut_slice()[..n * w].fill(0.0);

                // Linear stamps across `w` lanes (scalar per lane into SoA)
                for lane in 0..w {
                    let c = offset + lane.min(real_lanes - 1);
                    let p = &params_batch[c * np..(c + 1) * np];
                    let u = match u0_batch {
                        Some(ub) => &ub[c * nu..(c + 1) * nu],
                        None => &[][..],
                    };
                    if m.lin_prog.is_some() {
                        // Reuse scalar helper for `lin_prog`
                        let prog = m.lin_prog.as_ref().unwrap();
                        if !u.is_empty() {
                            wk.jit_in[..nu].copy_from_slice(u);
                        }
                        wk.jit_in[nu..nu + np].copy_from_slice(p);
                        wk.jit_in[nu + np] = cfg.t0;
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
                    let bres = wk.b_res.as_mut_slice();
                    let bx = wk.b_x.as_slice();
                    for e in &m.g_lin {
                        let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                        bvals[e.slot * w + lane] += v;
                        bres[e.row * w + lane] += v * bx[e.col * w + lane];
                    }
                    if m.rhs_prog.is_some() {
                        let prog = m.rhs_prog.as_ref().unwrap();
                        if !u.is_empty() {
                            wk.jit_in[..nu].copy_from_slice(u);
                        }
                        wk.jit_in[nu..nu + np].copy_from_slice(p);
                        wk.jit_in[nu + np] = cfg.t0;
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
                        let v = eval_lin_coeff(e.kind, p, &wk.jit_out);
                        bres[e.row * w + lane] -= v;
                    }
                }

                // Custom nonlinear in lockstep SIMD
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
                    let bres = wk.b_res.as_mut_slice();
                    for &(r, out_idx) in &m.custom_f_outs {
                        let row = r * w;
                        let src = out_idx * w;
                        for lane in 0..w {
                            bres[row + lane] += wk.b_custom_out[src + lane];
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

                // Templated nonlinear in lockstep SIMD across `w` corners
                for tpl in &m.templates {
                    let nin = tpl.n_fwd_inputs;
                    let nout = tpl.fwd_prog.n_outputs();
                    for inst in &tpl.instances {
                        for lane in 0..w {
                            let c = offset + lane.min(real_lanes - 1);
                            let p = &params_batch[c * np..(c + 1) * np];
                            let u = match u0_batch {
                                Some(ub) => &ub[c * nu..(c + 1) * nu],
                                None => &[][..],
                            };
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
                                wk.tpl_in[col * w + lane] = cfg.t0;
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
                        let bres = wk.b_res.as_mut_slice();
                        for lane in 0..w {
                            for &(lr, out_idx) in &tpl.f_outs {
                                bres[inst.target_rows[lr] * w + lane] +=
                                    wk.tpl_out[out_idx * w + lane];
                            }
                            for (k, e) in tpl.df_dx.iter().enumerate() {
                                bvals[inst.jf_slots[k] * w + lane] +=
                                    wk.tpl_out[e.out_idx * w + lane];
                            }
                        }
                    }
                }

                if cfg.gmin != 0.0 {
                    let bvals = wk.b_vals.as_mut_slice();
                    let bres = wk.b_res.as_mut_slice();
                    let bx = wk.b_x.as_slice();
                    for &(state_idx, slot) in &m.reg_diag_slots {
                        for lane in 0..w {
                            bvals[slot * w + lane] += cfg.gmin;
                            bres[state_idx * w + lane] += cfg.gmin * bx[state_idx * w + lane];
                        }
                    }
                }

                // Check per-lane convergence and freeze converged lanes
                {
                    let bres = wk.b_res.as_slice();
                    for lane in 0..real_lanes {
                        if active_mask & (1 << lane) == 0 {
                            continue;
                        }
                        let mut rmax = 0.0f64;
                        for i in 0..n {
                            let v = bres[i * w + lane].abs();
                            if !v.is_finite() {
                                rmax = f64::INFINITY;
                                break;
                            }
                            rmax = rmax.max(v);
                        }
                        lane_res[lane] = rmax;
                        if rmax <= cfg.abs_tol {
                            active_mask &= !(1 << lane);
                        } else if !rmax.is_finite() {
                            active_mask &= !(1 << lane);
                            need_fallback_mask |= 1 << lane;
                        } else {
                            lane_iters[lane] = iter + 1;
                        }
                    }
                }

                if active_mask == 0 {
                    break;
                }

                // Permute RHS = -res into `b_rhs`
                {
                    let brhs = wk.b_rhs.as_mut_slice();
                    let bres = wk.b_res.as_slice();
                    for k in 0..n {
                        let r_orig = m.lu_plan.row_perm[k];
                        for lane in 0..w {
                            brhs[k * w + lane] = -bres[r_orig * w + lane];
                        }
                    }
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

                // Check for bad pivots on active lanes
                let active_bad = bad_mask & active_mask;
                if active_bad != 0 {
                    need_fallback_mask |= active_bad;
                    active_mask &= !active_bad;
                }

                // Unpermute `b_x_perm` and update active lanes only (mask freezing!)
                {
                    let bx = wk.b_x.as_mut_slice();
                    let bx_perm = wk.b_x_perm.as_slice();
                    for lane in 0..real_lanes {
                        if active_mask & (1 << lane) == 0 {
                            continue;
                        }
                        let mut dx_max = 0.0f64;
                        for k in 0..n {
                            let d = bx_perm[k * w + lane];
                            if !d.is_finite() {
                                dx_max = f64::INFINITY;
                                break;
                            }
                            dx_max = dx_max.max(d.abs());
                        }
                        if !dx_max.is_finite() {
                            active_mask &= !(1 << lane);
                            need_fallback_mask |= 1 << lane;
                            continue;
                        }
                        let scale = if cfg.max_step.is_finite() && dx_max > cfg.max_step {
                            cfg.max_step / dx_max
                        } else {
                            1.0
                        };
                        for (k, &c_orig) in m.lu_plan.col_perm.iter().enumerate() {
                            bx[c_orig * w + lane] += scale * bx_perm[k * w + lane];
                        }
                    }
                }
            }

            // Copy converged lockstep results back and run scalar fallback on remaining lanes
            for lane in 0..real_lanes {
                let c = offset + lane;
                if active_mask & (1 << lane) != 0 {
                    // Did not hit abs_tol within max_iters -> check fallback
                    need_fallback_mask |= 1 << lane;
                }
                if need_fallback_mask & (1 << lane) == 0 && cfg.gmin == 0.0 {
                    let bx = wk.b_x.as_slice();
                    let dst = &mut x_io_batch[c * n..(c + 1) * n];
                    for i in 0..n {
                        dst[i] = bx[i * w + lane];
                    }
                    converged_out[c] = true;
                    iters_out[c] = lane_iters[lane];
                    residuals_out[c] = lane_res[lane];
                } else {
                    let p = &params_batch[c * np..(c + 1) * np];
                    let dst = &mut x_io_batch[c * n..(c + 1) * n];
                    let res = if let Some(ub) = u0_batch {
                        let u = &ub[c * nu..(c + 1) * nu];
                        self.solve_checked_into(p, u, dst, cfg, wk)?
                    } else {
                        wk.u_buf[..nu].fill(0.0);
                        let u_owned = std::mem::take(&mut wk.u_buf);
                        let r = self.solve_checked_into(p, &u_owned[..nu], dst, cfg, wk)?;
                        wk.u_buf = u_owned;
                        r
                    };
                    converged_out[c] = res.converged;
                    iters_out[c] = res.iters;
                    residuals_out[c] = res.residual;
                }
            }

            offset += real_lanes;
        }

        Ok(())
    }

    /// Computes exact steady-state VJP gradients `grad_p` and `grad_u0` via
    /// **1 sparse transpose solve** `J_ss(x*)^T lambda = dL_dx`.
    ///
    /// Overwrites `grad_p` and `grad_u0` with the resulting derivatives.
    /// Performs **zero heap allocations**.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_vjp_into(
        &self,
        params: &[f64],
        u0: &[f64],
        x_star: &[f64],
        dl_dx: &[f64],
        grad_p: &mut [f64],
        grad_u0: &mut [f64],
        cfg: &SteadyConfig,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let _n = m.n_states;
        validate_steady_slices(m, params, u0, x_star, dl_dx)?;
        if grad_p.len() != m.n_params {
            return Err(DaeError::LengthMismatch {
                what: "grad_p",
                expected: m.n_params,
                got: grad_p.len(),
            });
        }
        if grad_u0.len() != m.n_controls {
            return Err(DaeError::LengthMismatch {
                what: "grad_u0",
                expected: m.n_controls,
                got: grad_u0.len(),
            });
        }
        grad_p.fill(0.0);
        grad_u0.fill(0.0);

        m.eval_linear_matrices(params, u0, cfg.t0, wk)?;
        m.eval_nonlinear_point(params, u0, cfg.t0, x_star, cfg.simd_mode, wk)?;

        let mut lam = std::mem::take(&mut wk.lam);
        let ok = m.solve_companion_system(0.0, 0.0, 0.0, dl_dx, &mut lam, true, wk);
        wk.lam = lam;
        if !ok {
            return Err(DaeError::SingularJacobian("steady VJP"));
        }

        // eta_q = 0 for steady equilibrium
        wk.eta_q_zero();
        let lam_slice = std::mem::take(&mut wk.lam);
        let eta_zero = std::mem::take(&mut wk.eta_known);
        let res = m.accumulate_point_adjoints(
            params,
            u0,
            cfg.t0,
            x_star,
            &eta_zero,
            &lam_slice,
            cfg.simd_mode,
            grad_p,
            grad_u0,
            wk,
        );
        wk.lam = lam_slice;
        wk.eta_known = eta_zero;
        res
    }
}

impl DaeWorkspace {
    #[inline]
    pub(crate) fn eta_q_zero(&mut self) {
        self.eta_known[..self.n_states].fill(0.0);
    }
}

fn validate_steady_slices(
    m: &DaeCompiledModel,
    params: &[f64],
    u0: &[f64],
    x: &[f64],
    rhs: &[f64],
) -> Result<(), DaeError> {
    if params.len() != m.n_params {
        return Err(DaeError::LengthMismatch {
            what: "params",
            expected: m.n_params,
            got: params.len(),
        });
    }
    if u0.len() != m.n_controls {
        return Err(DaeError::LengthMismatch {
            what: "u0",
            expected: m.n_controls,
            got: u0.len(),
        });
    }
    if x.len() != m.n_states || rhs.len() != m.n_states {
        return Err(DaeError::LengthMismatch {
            what: "state",
            expected: m.n_states,
            got: x.len(),
        });
    }
    Ok(())
}
