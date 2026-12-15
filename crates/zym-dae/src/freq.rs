//! Linearized small-signal frequency sweep `(s E - A)^{-1} B` and coupled
//! equilibrium-to-frequency adjoint VJP using templated second-order partials.

use std::sync::Arc;

use zym_core::SimdMode;
use zym_jit::eval_scalar_with_params;

use crate::compile::{accum_lin_coeff_param_deriv, DaeCompiledModel, DaeWorkspace};
use crate::DaeError;

/// Immutable, `Send + Sync` linearized frequency-response and coupled VJP plan.
#[derive(Clone, Debug)]
pub struct LinearizedFreqPlan {
    model: Arc<DaeCompiledModel>,
}

impl LinearizedFreqPlan {
    /// Creates a linearized frequency plan sharing `model`.
    pub fn new(model: Arc<DaeCompiledModel>) -> Self {
        Self { model }
    }

    pub fn model(&self) -> &DaeCompiledModel {
        &self.model
    }

    /// Evaluates `(E, J_ss = -A, B, C, D)` at operating point `(x_star, u0, params, t0)`
    /// into workspace buffers `m_slots + jq_slots`, `g_slots + jf_slots`, `b_mat`, `c_mat`, `d_mat`.
    fn eval_state_space(
        &self,
        params: &[f64],
        u0: &[f64],
        x_star: &[f64],
        t0: f64,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;
        let ny = m.n_obs;
        let s = m.lu_plan.n_slots;

        m.eval_linear_matrices(params, u0, t0, wk)?;
        m.eval_nonlinear_point(params, u0, t0, x_star, SimdMode::Off, wk)?;

        for i in 0..s {
            wk.c_m_slots[i] = [wk.m_slots[i] + wk.jq_slots[i], 0.0];
            wk.c_j_slots[i] = [wk.g_slots[i] + wk.jf_slots[i], 0.0];
        }

        // B = d(b_lin)/du - d(f_nl)/du (row-major n x nu)
        wk.b_mat.fill(0.0);
        if nu > 0 {
            if let Some(prog) = &m.rhs_deriv_prog {
                wk.jit_in[..nu].copy_from_slice(&u0[..nu]);
                wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
                wk.jit_in[nu + np] = t0;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
                for e in &m.b_lin {
                    for &(ci, out_idx) in &e.ctrl_derivs {
                        wk.b_mat[e.row * nu + ci] += wk.jit_out[out_idx];
                    }
                }
            }
            if let Some(prog) = &m.custom_adj_prog {
                wk.jit_in[..n].copy_from_slice(&x_star[..n]);
                wk.jit_in[n..n + nu].copy_from_slice(&u0[..nu]);
                wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
                wk.jit_in[n + nu + np] = t0;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
                for e in &m.custom_df_du {
                    wk.b_mat[e.row * nu + e.ctrl] -= wk.jit_out[e.out_idx];
                }
            }
            for tpl in &m.templates {
                let Some(prog) = &tpl.adj_prog else {
                    continue;
                };
                if tpl.df_du.is_empty() {
                    continue;
                }
                let nin = tpl.n_fwd_inputs;
                let nout = prog.n_outputs();
                for inst in &tpl.instances {
                    let mut col = 0usize;
                    for &sp in &inst.state_ports {
                        wk.jit_in[col] = x_star[sp];
                        col += 1;
                    }
                    for &cp in &inst.control_ports {
                        wk.jit_in[col] = u0[cp];
                        col += 1;
                    }
                    for b in &inst.param_bindings {
                        wk.jit_in[col] = b.resolve(params);
                        col += 1;
                    }
                    if tpl.has_time {
                        wk.jit_in[col] = t0;
                    }
                    eval_scalar_with_params(
                        prog,
                        &wk.jit_in[..nin],
                        &[],
                        &mut wk.jit_out[..nout],
                        &mut wk.jit_scratch,
                    )?;
                    for e in &tpl.df_du {
                        let r = inst.target_rows[e.local_row];
                        let c = inst.control_ports[e.local_ctrl];
                        wk.b_mat[r * nu + c] -= wk.jit_out[e.out_idx];
                    }
                }
            }
        }

        // C = dg/dx (ny x n), D = dg/du (ny x nu)
        wk.c_mat.fill(0.0);
        wk.d_mat.fill(0.0);
        if ny > 0 {
            if let Some(prog) = &m.observables.prog {
                wk.jit_in[..n].copy_from_slice(&x_star[..n]);
                wk.jit_in[n..n + nu].copy_from_slice(&u0[..nu]);
                wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
                wk.jit_in[n + nu + np] = t0;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
                for &(oi, j, out_idx) in &m.observables.dg_dx {
                    wk.c_mat[oi * n + j] = wk.jit_out[out_idx];
                }
                for &(oi, ci, out_idx) in &m.observables.dg_du {
                    wk.d_mat[oi * nu + ci] = wk.jit_out[out_idx];
                }
            }
        }

        Ok(())
    }

    /// Evaluates the complex frequency sweep `(s_k E + J_ss) X_k = B U_k`,
    /// `Y_k = C X_k + D U_k` for each complex Laplace variable `s_k = freqs_s[k]`.
    ///
    /// Performs **zero heap allocations** after `wk.ensure_freq_points` (or any
    /// prior call with `>= freqs_s.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn sweep_into(
        &self,
        params: &[f64],
        u0: &[f64],
        x_star: &[f64],
        freqs_s: &[[f64; 2]],
        u_in: &[[f64; 2]],
        x_out: &mut [[f64; 2]],
        y_out: &mut [[f64; 2]],
        t0: f64,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let ny = m.n_obs;
        let k_len = freqs_s.len();
        validate_freq_slices(m, params, u0, x_star, k_len, u_in, x_out, y_out)?;

        self.eval_state_space(params, u0, x_star, t0, wk)?;

        let s = m.lu_plan.n_slots;
        for (k, &sk) in freqs_s.iter().enumerate() {
            for i in 0..s {
                let e = wk.c_m_slots[i];
                let j = wk.c_j_slots[i];
                wk.c_vals[i] = [
                    sk[0] * e[0] - sk[1] * e[1] + j[0],
                    sk[0] * e[1] + sk[1] * e[0] + j[1],
                ];
            }
            let uk = if nu > 0 {
                &u_in[k * nu..(k + 1) * nu]
            } else {
                &[][..]
            };
            for r in 0..n {
                let mut br = [0.0, 0.0];
                for c in 0..nu {
                    let brc = wk.b_mat[r * nu + c];
                    br[0] += brc * uk[c][0];
                    br[1] += brc * uk[c][1];
                }
                wk.c_rhs[r] = br;
            }
            if !m.lu_plan.factor_complex_into(&mut wk.c_vals, &mut wk.c_inv) {
                return Err(DaeError::SingularJacobian("frequency sweep"));
            }
            let xk = &mut x_out[k * n..(k + 1) * n];
            m.lu_plan.solve_factored_complex_into(
                &wk.c_vals,
                &wk.c_inv,
                &wk.c_rhs,
                xk,
                &mut wk.c_tmp,
            );

            if ny > 0 {
                let yk = &mut y_out[k * ny..(k + 1) * ny];
                for o in 0..ny {
                    let mut sum = [0.0, 0.0];
                    for j in 0..n {
                        let coj = wk.c_mat[o * n + j];
                        sum[0] += coj * xk[j][0];
                        sum[1] += coj * xk[j][1];
                    }
                    for c in 0..nu {
                        let doc = wk.d_mat[o * nu + c];
                        sum[0] += doc * uk[c][0];
                        sum[1] += doc * uk[c][1];
                    }
                    yk[o] = sum;
                }
            }
        }
        Ok(())
    }

    /// Computes exact coupled equilibrium-to-frequency gradients `grad_p` and
    /// `grad_u0` for a real scalar loss `L(X, Y, p, u0)`.
    ///
    /// `dl_dx` and `dl_dy` provide the real-component gradients
    /// `[dL/d(Re), dL/d(Im)]` at each frequency `k`.
    /// Includes both the direct frequency sensitivity and the operating-point
    /// drift `(dL/dx*)^T dx*/d(p, u0)` via templated second-order mixed partials
    /// and **1 real steady transpose solve**.
    ///
    /// Performs **zero heap allocations** after `wk.ensure_freq_points(freqs_s.len())`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_vjp_into(
        &self,
        params: &[f64],
        u0: &[f64],
        x_star: &[f64],
        freqs_s: &[[f64; 2]],
        u_in: &[[f64; 2]],
        dl_dx: Option<&[[f64; 2]]>,
        dl_dy: Option<&[[f64; 2]]>,
        grad_p: &mut [f64],
        grad_u0: &mut [f64],
        t0: f64,
        wk: &mut DaeWorkspace,
    ) -> Result<(), DaeError> {
        let m = &*self.model;
        let n = m.n_states;
        let nu = m.n_controls;
        let np = m.n_params;
        let ny = m.n_obs;
        let s = m.lu_plan.n_slots;
        let k_len = freqs_s.len();

        if params.len() != np || u0.len() != nu || x_star.len() != n {
            return Err(DaeError::LengthMismatch {
                what: "operating point",
                expected: n,
                got: x_star.len(),
            });
        }
        if u_in.len() != k_len * nu {
            return Err(DaeError::LengthMismatch {
                what: "u_in",
                expected: k_len * nu,
                got: u_in.len(),
            });
        }
        if let Some(gx) = dl_dx {
            if gx.len() != k_len * n {
                return Err(DaeError::LengthMismatch {
                    what: "dl_dx",
                    expected: k_len * n,
                    got: gx.len(),
                });
            }
        }
        if let Some(gy) = dl_dy {
            if gy.len() != k_len * ny {
                return Err(DaeError::LengthMismatch {
                    what: "dl_dy",
                    expected: k_len * ny,
                    got: gy.len(),
                });
            }
        }
        if grad_p.len() != np || grad_u0.len() != nu {
            return Err(DaeError::LengthMismatch {
                what: "grad_p/grad_u0",
                expected: np,
                got: grad_p.len(),
            });
        }

        grad_p.fill(0.0);
        grad_u0.fill(0.0);
        wk.w_f[..s].fill(0.0);
        wk.w_q[..s].fill(0.0);
        wk.w_b.fill(0.0);
        wk.w_c.fill(0.0);
        wk.w_d.fill(0.0);
        wk.g_x_star[..n].fill(0.0);

        self.eval_state_space(params, u0, x_star, t0, wk)?;

        // 1. Frequency loop: 1 complex LU per frequency shared by primal & transpose solve
        for (k, &sk) in freqs_s.iter().enumerate() {
            for i in 0..s {
                let e = wk.c_m_slots[i];
                let j = wk.c_j_slots[i];
                wk.c_vals[i] = [
                    sk[0] * e[0] - sk[1] * e[1] + j[0],
                    sk[0] * e[1] + sk[1] * e[0] + j[1],
                ];
            }
            let uk = if nu > 0 {
                &u_in[k * nu..(k + 1) * nu]
            } else {
                &[][..]
            };
            for r in 0..n {
                let mut br = [0.0, 0.0];
                for c in 0..nu {
                    let brc = wk.b_mat[r * nu + c];
                    br[0] += brc * uk[c][0];
                    br[1] += brc * uk[c][1];
                }
                wk.c_rhs[r] = br;
            }
            if !m.lu_plan.factor_complex_into(&mut wk.c_vals, &mut wk.c_inv) {
                return Err(DaeError::SingularJacobian("frequency VJP"));
            }
            m.lu_plan.solve_factored_complex_into(
                &wk.c_vals,
                &wk.c_inv,
                &wk.c_rhs,
                &mut wk.c_sol,
                &mut wk.c_tmp,
            );

            // Conjugate Euclidean gradient [dL/dRe, dL/dIm] -> [dL/dRe, -dL/dIm]
            wk.c_rhs.fill([0.0, 0.0]);
            if let Some(gx) = dl_dx {
                let gxk = &gx[k * n..(k + 1) * n];
                for r in 0..n {
                    wk.c_rhs[r][0] += gxk[r][0];
                    wk.c_rhs[r][1] -= gxk[r][1];
                }
            }
            if let Some(gy) = dl_dy {
                let gyk = &gy[k * ny..(k + 1) * ny];
                for o in 0..ny {
                    let g_tilde = [gyk[o][0], -gyk[o][1]];
                    for j in 0..n {
                        let coj = wk.c_mat[o * n + j];
                        wk.c_rhs[j][0] += coj * g_tilde[0];
                        wk.c_rhs[j][1] += coj * g_tilde[1];
                        wk.w_c[o * n + j] +=
                            g_tilde[0] * wk.c_sol[j][0] - g_tilde[1] * wk.c_sol[j][1];
                    }
                    for c in 0..nu {
                        wk.w_d[o * nu + c] += g_tilde[0] * uk[c][0] - g_tilde[1] * uk[c][1];
                    }
                }
            }

            m.lu_plan.solve_transpose_complex_into(
                &wk.c_vals,
                &wk.c_inv,
                &m.l_off,
                &m.l_op,
                &wk.c_rhs,
                &mut wk.c_lam,
                &mut wk.c_tmp,
            );

            // Accumulate frequency contractions in O(nnz)
            for &(r, j, slot) in &m.lu_plan.input_map {
                let lr = wk.c_lam[r];
                let xj = wk.c_sol[j];
                let lx_re = lr[0] * xj[0] - lr[1] * xj[1];
                let lx_im = lr[0] * xj[1] + lr[1] * xj[0];
                wk.w_f[slot] -= lx_re;
                wk.w_q[slot] -= sk[0] * lx_re - sk[1] * lx_im;
            }
            for r in 0..n {
                let lr = wk.c_lam[r];
                for c in 0..nu {
                    wk.w_b[r * nu + c] += lr[0] * uk[c][0] - lr[1] * uk[c][1];
                }
            }
        }

        // 2. Contract W_q, W_f, W_b, W_c, W_d with parameter derivatives & second-order partials
        // 2a. Linear M_lin, G_lin, b_lin
        if let Some(prog) = &m.lin_deriv_prog {
            wk.jit_in[..nu].copy_from_slice(&u0[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t0;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
        }
        for e in &m.m_lin {
            let w = wk.w_q[e.slot];
            if w != 0.0 {
                accum_lin_coeff_param_deriv(e.kind, &e.param_derivs, w, &wk.jit_out, grad_p);
            }
        }
        for e in &m.g_lin {
            let w = wk.w_f[e.slot];
            if w != 0.0 {
                accum_lin_coeff_param_deriv(e.kind, &e.param_derivs, w, &wk.jit_out, grad_p);
            }
        }
        if let Some(prog) = &m.rhs_hess_prog {
            wk.jit_in[..nu].copy_from_slice(&u0[..nu]);
            wk.jit_in[nu..nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[nu + np] = t0;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
            for e in &m.d2b_dudp {
                grad_p[e.param] += wk.w_b[e.row * nu + e.ctrl] * wk.jit_out[e.out_idx];
            }
        }

        // 2b. Custom nonlinear second-order partials
        if let Some(prog) = &m.custom_hess_prog {
            wk.jit_in[..n].copy_from_slice(&x_star[..n]);
            wk.jit_in[n..n + nu].copy_from_slice(&u0[..nu]);
            wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
            wk.jit_in[n + nu + np] = t0;
            let nin = prog.n_inputs;
            let nout = prog.n_outputs();
            eval_scalar_with_params(
                prog,
                &wk.jit_in[..nin],
                &[],
                &mut wk.jit_out[..nout],
                &mut wk.jit_scratch,
            )?;
            for e in &m.custom_d2q_dxdx {
                let v = wk.jit_out[e.out_idx];
                let sj = m.slot_map[&(e.row, e.col_j)];
                wk.g_x_star[e.col_l] += wk.w_q[sj] * v;
                if e.col_j != e.col_l {
                    let sl = m.slot_map[&(e.row, e.col_l)];
                    wk.g_x_star[e.col_j] += wk.w_q[sl] * v;
                }
            }
            for e in &m.custom_d2f_dxdx {
                let v = wk.jit_out[e.out_idx];
                let sj = m.slot_map[&(e.row, e.col_j)];
                wk.g_x_star[e.col_l] += wk.w_f[sj] * v;
                if e.col_j != e.col_l {
                    let sl = m.slot_map[&(e.row, e.col_l)];
                    wk.g_x_star[e.col_j] += wk.w_f[sl] * v;
                }
            }
            for e in &m.custom_d2q_dxdp {
                let s_rj = m.slot_map[&(e.row, e.col_j)];
                grad_p[e.param] += wk.w_q[s_rj] * wk.jit_out[e.out_idx];
            }
            for e in &m.custom_d2f_dxdp {
                let s_rj = m.slot_map[&(e.row, e.col_j)];
                grad_p[e.param] += wk.w_f[s_rj] * wk.jit_out[e.out_idx];
            }
            for e in &m.custom_d2f_dudx {
                let v = wk.jit_out[e.out_idx];
                // B_rc = -df_r/du_c => dB_rc/dx_l = -d2f_r/(du_c dx_l)
                wk.g_x_star[e.col_l] -= wk.w_b[e.row * nu + e.ctrl] * v;
                // Also d(J_ss[r, col_l])/du_c = d2f_r/(dx_l du_c)
                if let Some(&s_rl) = m.slot_map.get(&(e.row, e.col_l)) {
                    grad_u0[e.ctrl] += wk.w_f[s_rl] * v;
                }
            }
            for e in &m.custom_d2f_dudp {
                grad_p[e.param] -= wk.w_b[e.row * nu + e.ctrl] * wk.jit_out[e.out_idx];
            }
        }

        // 2c. Templated second-order partials (evaluated once per shape per instance)
        for tpl in &m.templates {
            let Some(prog) = &tpl.hess_prog else {
                continue;
            };
            let nin = tpl.n_fwd_inputs;
            let nout = prog.n_outputs();
            for inst in &tpl.instances {
                let mut col = 0usize;
                for &sp in &inst.state_ports {
                    wk.jit_in[col] = x_star[sp];
                    col += 1;
                }
                for &cp in &inst.control_ports {
                    wk.jit_in[col] = u0[cp];
                    col += 1;
                }
                for b in &inst.param_bindings {
                    wk.jit_in[col] = b.resolve(params);
                    col += 1;
                }
                if tpl.has_time {
                    wk.jit_in[col] = t0;
                }
                eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;

                for e in &tpl.d2q_dxdx {
                    let v = wk.jit_out[e.out_idx];
                    let r = inst.target_rows[e.local_row];
                    let jg = inst.state_ports[e.col_j];
                    let lg = inst.state_ports[e.col_l];
                    let sj = m.slot_map[&(r, jg)];
                    wk.g_x_star[lg] += wk.w_q[sj] * v;
                    if e.col_j != e.col_l {
                        let sl = m.slot_map[&(r, lg)];
                        wk.g_x_star[jg] += wk.w_q[sl] * v;
                    }
                }
                for e in &tpl.d2f_dxdx {
                    let v = wk.jit_out[e.out_idx];
                    let r = inst.target_rows[e.local_row];
                    let jg = inst.state_ports[e.col_j];
                    let lg = inst.state_ports[e.col_l];
                    let sj = m.slot_map[&(r, jg)];
                    wk.g_x_star[lg] += wk.w_f[sj] * v;
                    if e.col_j != e.col_l {
                        let sl = m.slot_map[&(r, lg)];
                        wk.g_x_star[jg] += wk.w_f[sl] * v;
                    }
                }
                if !inst.active_slot_derivs.is_empty() {
                    for e in &tpl.d2q_dxds {
                        let r = inst.target_rows[e.local_row];
                        let jg = inst.state_ports[e.col_j];
                        let sj = m.slot_map[&(r, jg)];
                        let w = wk.w_q[sj] * wk.jit_out[e.out_idx];
                        if w != 0.0 {
                            for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                if slot_idx == e.slot_idx {
                                    grad_p[gp] += w * scale;
                                }
                            }
                        }
                    }
                    for e in &tpl.d2f_dxds {
                        let r = inst.target_rows[e.local_row];
                        let jg = inst.state_ports[e.col_j];
                        let sj = m.slot_map[&(r, jg)];
                        let w = wk.w_f[sj] * wk.jit_out[e.out_idx];
                        if w != 0.0 {
                            for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                if slot_idx == e.slot_idx {
                                    grad_p[gp] += w * scale;
                                }
                            }
                        }
                    }
                    for e in &tpl.d2f_duds {
                        let r = inst.target_rows[e.local_row];
                        let cg = inst.control_ports[e.local_ctrl];
                        let w = -wk.w_b[r * nu + cg] * wk.jit_out[e.out_idx];
                        if w != 0.0 {
                            for &(slot_idx, gp, scale) in &inst.active_slot_derivs {
                                if slot_idx == e.slot_idx {
                                    grad_p[gp] += w * scale;
                                }
                            }
                        }
                    }
                }
                for e in &tpl.d2f_dudx {
                    let v = wk.jit_out[e.out_idx];
                    let r = inst.target_rows[e.local_row];
                    let cg = inst.control_ports[e.local_ctrl];
                    let lg = inst.state_ports[e.col_l];
                    wk.g_x_star[lg] -= wk.w_b[r * nu + cg] * v;
                    if let Some(&s_rl) = m.slot_map.get(&(r, lg)) {
                        grad_u0[cg] += wk.w_f[s_rl] * v;
                    }
                }
            }
        }

        // 2d. Observables C, D second-order partials
        if ny > 0 {
            if let Some(prog) = &m.observables.hess_prog {
                wk.jit_in[..n].copy_from_slice(&x_star[..n]);
                wk.jit_in[n..n + nu].copy_from_slice(&u0[..nu]);
                wk.jit_in[n + nu..n + nu + np].copy_from_slice(&params[..np]);
                wk.jit_in[n + nu + np] = t0;
                let nin = prog.n_inputs;
                let nout = prog.n_outputs();
                eval_scalar_with_params(
                    prog,
                    &wk.jit_in[..nin],
                    &[],
                    &mut wk.jit_out[..nout],
                    &mut wk.jit_scratch,
                )?;
                for &(oi, col_j, col_l, out_idx) in &m.observables.d2g_dxdx {
                    let v = wk.jit_out[out_idx];
                    wk.g_x_star[col_l] += wk.w_c[oi * n + col_j] * v;
                    if col_j != col_l {
                        wk.g_x_star[col_j] += wk.w_c[oi * n + col_l] * v;
                    }
                }
                for &(oi, col_j, pi, out_idx) in &m.observables.d2g_dxdp {
                    grad_p[pi] += wk.w_c[oi * n + col_j] * wk.jit_out[out_idx];
                }
                for &(oi, ci, col_l, out_idx) in &m.observables.d2g_dudx {
                    let v = wk.jit_out[out_idx];
                    wk.g_x_star[col_l] += wk.w_d[oi * nu + ci] * v;
                    grad_u0[ci] += wk.w_c[oi * n + col_l] * v;
                }
                for &(oi, ci, pi, out_idx) in &m.observables.d2g_dudp {
                    grad_p[pi] += wk.w_d[oi * nu + ci] * wk.jit_out[out_idx];
                }
            }
        }

        // 3. Operating-point equilibrium drift: 1 real steady transpose solve
        // J_ss(x*)^T * mu = g_x_star, then grad += -(dF_ss/d(p,u0))^T * mu
        if wk.g_x_star[..n].iter().any(|&v| v != 0.0) {
            let g_rhs = std::mem::take(&mut wk.g_x_star);
            let mut mu = std::mem::take(&mut wk.lam);
            let ok = m.solve_companion_system(0.0, 0.0, 0.0, &g_rhs, &mut mu, true, wk);
            wk.g_x_star = g_rhs;
            wk.lam = mu;
            if !ok {
                return Err(DaeError::SingularJacobian("frequency equilibrium VJP"));
            }

            wk.eta_q_zero();
            let mu_slice = std::mem::take(&mut wk.lam);
            let eta_zero = std::mem::take(&mut wk.eta_known);
            let res = m.accumulate_point_adjoints(
                params,
                u0,
                t0,
                x_star,
                &eta_zero,
                &mu_slice,
                SimdMode::Off,
                grad_p,
                grad_u0,
                wk,
            );
            wk.lam = mu_slice;
            wk.eta_known = eta_zero;
            res?;
        }

        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_freq_slices(
    m: &DaeCompiledModel,
    params: &[f64],
    u0: &[f64],
    x_star: &[f64],
    k_len: usize,
    u_in: &[[f64; 2]],
    x_out: &[[f64; 2]],
    y_out: &[[f64; 2]],
) -> Result<(), DaeError> {
    if params.len() != m.n_params || u0.len() != m.n_controls || x_star.len() != m.n_states {
        return Err(DaeError::LengthMismatch {
            what: "freq operating point",
            expected: m.n_states,
            got: x_star.len(),
        });
    }
    if u_in.len() != k_len * m.n_controls {
        return Err(DaeError::LengthMismatch {
            what: "u_in",
            expected: k_len * m.n_controls,
            got: u_in.len(),
        });
    }
    if x_out.len() != k_len * m.n_states {
        return Err(DaeError::LengthMismatch {
            what: "x_out",
            expected: k_len * m.n_states,
            got: x_out.len(),
        });
    }
    if y_out.len() != k_len * m.n_obs {
        return Err(DaeError::LengthMismatch {
            what: "y_out",
            expected: k_len * m.n_obs,
            got: y_out.len(),
        });
    }
    Ok(())
}
