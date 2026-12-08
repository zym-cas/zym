//! `W`-wide SIMD kernels for the compiled Harmonic Balance engine.
//!
//! Three families of kernel live here, all operating on the same
//! `[unknown][K][W]` structure-of-arrays layout used by [`crate::hb`]:
//!
//! * [`hb_linear_residual`] — the block-diagonal `Y_lin + Omega M` product,
//!   which needs **no FFT at all**;
//! * [`hb_stamp_conversion`] — the exact Toeplitz + Hankel stamp of one
//!   nonlinear derivative `g(t) = dI/dv_j` (or, rotated by `Omega`, one
//!   `c(t) = dQ/dv_j`) into the compiled `SparseLuPlan` slots;
//! * [`hb_apply_omega`] / [`hb_rotate_transpose`] — the `Omega` operator and its
//!   exact transpose `-Omega`.
//!
//! Every kernel is lane-wise straight-line FMA code: AVX-512 packs `W = 8`,
//! AVX2 packs `W = 4`, and everything else uses the portable scalar replay.
//! None of them allocates.

use crate::dc_simd::RealKernel;

/// One `Y_lin` or `M` entry of the block-diagonal frequency-domain operator.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HbLinStamp {
    pub row: u32,
    pub col: u32,
    /// Index into the per-lane coefficient vector.
    pub coeff_idx: u32,
    /// `true` for the reactive `M` matrix (stamps the off-diagonal `2 x 2`
    /// `+-omega_k` slots); `false` for the real `Y_lin` matrix.
    pub reactive: bool,
}

/// One structurally dense `K x K` nonlinear port block of the HB Jacobian.
#[derive(Clone, Debug)]
pub(crate) struct HbNlBlock {
    /// MNA row / column of the block (base-circuit unknown indices).
    pub row: u32,
    pub col: u32,
    /// `slots[i * K + j]` is the `SparseLuPlan` slot of block entry `(i, j)`.
    pub slots: Vec<u32>,
    /// Harmonic-block-diagonal preconditioner slots: the `K` diagonal entries
    /// `(j, j)` carrying the DC-average conductance ...
    pub pre_diag: Vec<u32>,
    /// ... the `H` entries `(c_k, s_k)` and ...
    pub pre_cs: Vec<u32>,
    /// ... the `H` entries `(s_k, c_k)` carrying the `Omega`-rotated averages.
    pub pre_sc: Vec<u32>,
    /// `(derivative index, sign)` pairs of current-type derivatives.
    pub cur_targets: Vec<(u32, f64)>,
    /// `(derivative index, sign)` pairs of charge-type derivatives.
    pub q_targets: Vec<(u32, f64)>,
}

/// One nonlinear derivative and the port blocks it stamps into.
#[derive(Clone, Debug)]
pub(crate) struct HbNlDeriv {
    /// Index into the fused forward programme outputs.
    pub out_idx: u32,
    /// `(block index, sign)` pairs.
    pub targets: Vec<(u32, f64)>,
    /// `true` for a charge derivative: the block is rotated by `Omega`.
    pub reactive: bool,
}

/// `R += (Y_lin + Omega M) X` for every harmonic block.
///
/// `x` and `r` are `[N][K][W]`; `coeff` is `[stamp][W]`; `omega` has `H + 1`
/// entries with `omega[0] == 0`. Zero heap allocation.
pub(crate) fn hb_linear_residual(
    kernel: RealKernel,
    w: usize,
    k: usize,
    stamps: &[HbLinStamp],
    coeff: &[f64],
    omega: &[f64],
    x: &[f64],
    r: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => unsafe { x86::lin_res_avx2(k, stamps, coeff, omega, x, r) },
            RealKernel::Avx512 => unsafe { x86::lin_res_avx512(k, stamps, coeff, omega, x, r) },
            RealKernel::Scalar => lin_res_scalar(w, k, stamps, coeff, omega, x, r),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        lin_res_scalar(w, k, stamps, coeff, omega, x, r)
    }
}

fn lin_res_scalar(
    w: usize,
    k: usize,
    stamps: &[HbLinStamp],
    coeff: &[f64],
    omega: &[f64],
    x: &[f64],
    r: &mut [f64],
) {
    let h = (k - 1) / 2;
    for stamp in stamps {
        let rb = stamp.row as usize * k;
        let cb = stamp.col as usize * k;
        let cc = stamp.coeff_idx as usize * w;
        if !stamp.reactive {
            for j in 0..k {
                let rj = (rb + j) * w;
                let xj = (cb + j) * w;
                for lane in 0..w {
                    r[rj + lane] += coeff[cc + lane] * x[xj + lane];
                }
            }
        } else {
            for kk in 1..=h {
                let wk = omega[kk];
                let rc = (rb + 2 * kk - 1) * w;
                let rs = (rb + 2 * kk) * w;
                let xc = (cb + 2 * kk - 1) * w;
                let xs = (cb + 2 * kk) * w;
                for lane in 0..w {
                    let m = coeff[cc + lane];
                    r[rc + lane] += wk * m * x[xs + lane];
                    r[rs + lane] -= wk * m * x[xc + lane];
                }
            }
        }
    }
}

/// Stamps the exact `K x K` Toeplitz + Hankel matrix of one nonlinear
/// derivative into the compiled LU slots.
///
/// `g0` is `[W]`, `gc` / `gs` are `[(2H + 1)][W]` (with `gc[0] = g0` and
/// `gs[0] = 0`), `omega` has `H + 1` entries. When `reactive` is set the block
/// is rotated by `Omega`: row `c_k` becomes `+omega_k` times the plain `s_k`
/// row and row `s_k` becomes `-omega_k` times the plain `c_k` row. The rotation
/// is folded into the per-entry formula, so several derivatives may accumulate
/// into the same block independently.
#[allow(clippy::too_many_arguments)]
pub(crate) fn hb_stamp_conversion(
    kernel: RealKernel,
    w: usize,
    h: usize,
    g0: &[f64],
    gc: &[f64],
    gs: &[f64],
    omega: &[f64],
    blocks: &[HbNlBlock],
    targets: &[(u32, f64)],
    reactive: bool,
    vals: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => unsafe {
                x86::stamp_conv_avx2(h, g0, gc, gs, omega, blocks, targets, reactive, vals)
            },
            RealKernel::Avx512 => unsafe {
                x86::stamp_conv_avx512(h, g0, gc, gs, omega, blocks, targets, reactive, vals)
            },
            RealKernel::Scalar => {
                stamp_conv_scalar(w, h, g0, gc, gs, omega, blocks, targets, reactive, vals)
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        stamp_conv_scalar(w, h, g0, gc, gs, omega, blocks, targets, reactive, vals)
    }
}

#[allow(clippy::too_many_arguments)]
fn stamp_conv_scalar(
    w: usize,
    h: usize,
    g0: &[f64],
    gc: &[f64],
    gs: &[f64],
    omega: &[f64],
    blocks: &[HbNlBlock],
    targets: &[(u32, f64)],
    reactive: bool,
    vals: &mut [f64],
) {
    if w == 1 {
        stamp_conv_one(h, g0, gc, gs, omega, blocks, targets, reactive, vals);
        return;
    }
    let k = 2 * h + 1;
    for &(block_index, sign) in targets {
        let slots = &blocks[block_index as usize].slots;
        for i in 0..k {
            for j in 0..k {
                let Some(coeff) = conv_entry(w, i, j, g0, gc, gs, omega, reactive) else {
                    continue;
                };
                let slot = slots[i * k + j] as usize * w;
                for lane in 0..w {
                    vals[slot + lane] += sign * coeff[lane];
                }
            }
        }
    }
}

/// Single-lane Toeplitz + Hankel stamp (`W = 1`).
///
/// The `W`-lane path materialises a full `[f64; 8]` coefficient per `(i, j)`
/// even when only one lane is live, which costs `8 K^2` needless stores per
/// derivative. The compact path folds the coefficient straight into `vals`.
#[allow(clippy::too_many_arguments)]
fn stamp_conv_one(
    h: usize,
    g0: &[f64],
    gc: &[f64],
    gs: &[f64],
    omega: &[f64],
    blocks: &[HbNlBlock],
    targets: &[(u32, f64)],
    reactive: bool,
    vals: &mut [f64],
) {
    let k = 2 * h + 1;
    for &(block_index, sign) in targets {
        let slots = &blocks[block_index as usize].slots;
        for i in 0..k {
            // `Omega` rotation: row `c_k` reads the plain `s_k` row with
            // `+omega_k`, row `s_k` reads the plain `c_k` row with `-omega_k`,
            // and the DC row vanishes because `omega_0 = 0`.
            let (row, scale) = if reactive {
                if i == 0 {
                    continue;
                }
                let kk = (i + 1) / 2;
                let swapped = if i % 2 == 1 { i + 1 } else { i - 1 };
                let sgn = if i % 2 == 1 { 1.0 } else { -1.0 };
                (swapped, sgn * omega[kk])
            } else {
                (i, 1.0)
            };
            let row_slots = &slots[i * k..i * k + k];
            let k1 = (row + 1) / 2;
            let row_cos = row % 2 == 1;
            for j in 0..k {
                let coeff = if row == 0 {
                    if j == 0 {
                        scale * g0[0]
                    } else {
                        let kk = (j + 1) / 2;
                        let src = if j % 2 == 1 { gc } else { gs };
                        scale * 0.5 * src[kk]
                    }
                } else if j == 0 {
                    let kk = (row + 1) / 2;
                    let src = if row_cos { gc } else { gs };
                    scale * src[kk]
                } else {
                    let k2 = (j + 1) / 2;
                    let col_cos = j % 2 == 1;
                    let adiff = k1.abs_diff(k2);
                    let sum = k1 + k2;
                    let a = if adiff == 0 { g0[0] } else { 0.5 * gc[adiff] };
                    if row_cos && col_cos {
                        scale * (a + 0.5 * gc[sum])
                    } else if !row_cos && !col_cos {
                        scale * (a - 0.5 * gc[sum])
                    } else {
                        let s_index = (k1 as isize - k2 as isize).unsigned_abs();
                        let s_sign = if k1 >= k2 { 1.0 } else { -1.0 };
                        let s_weight = if row_cos { -1.0 } else { 1.0 };
                        let hs = 0.5 * gs[sum];
                        let s = if s_index == 0 {
                            0.0
                        } else {
                            s_sign * 0.5 * gs[s_index]
                        };
                        scale * (hs + s_weight * s)
                    }
                };
                vals[row_slots[j] as usize] += sign * coeff;
            }
        }
    }
}

/// `conv_entry(i, j)` as a `W`-lane coefficient (`W <= 8`), or `None` when the
/// entry is structurally zero.
///
/// Plain entries are the Toeplitz + Hankel matrix of `D diag(g) E`:
///
/// ```text
/// T[0][0]         = g0
/// T[0][2k-1]      = gc[k] / 2          T[0][2k]      = gs[k] / 2
/// T[2k-1][0]      = gc[k]              T[2k][0]      = gs[k]
/// T[2k1-1][2k2-1] = A + B              T[2k1][2k2]   = A - B
/// T[2k1-1][2k2]   = Hs - S             T[2k1][2k2-1] = Hs + S
/// ```
///
/// with `A = gc[|k1-k2|]/2` (`g0` when `k1 == k2`), `B = gc[k1+k2]/2`,
/// `Hs = gs[k1+k2]/2` and `S = gs[k1-k2]/2` (antisymmetric).
#[inline]
#[allow(clippy::too_many_arguments)]
fn conv_entry(
    w: usize,
    i: usize,
    j: usize,
    g0: &[f64],
    gc: &[f64],
    gs: &[f64],
    omega: &[f64],
    reactive: bool,
) -> Option<[f64; 8]> {
    // `Omega` rotation: row `c_k` reads the plain `s_k` row with `+omega_k`,
    // row `s_k` reads the plain `c_k` row with `-omega_k`, and the DC row
    // vanishes because `omega_0 = 0`.
    let (row, scale) = if reactive {
        if i == 0 {
            return None;
        }
        let kk = (i + 1) / 2;
        let swapped = if i % 2 == 1 { i + 1 } else { i - 1 };
        let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
        (swapped, sign * omega[kk])
    } else {
        (i, 1.0)
    };
    let mut out = [0.0f64; 8];
    if row == 0 && j == 0 {
        for lane in 0..w {
            out[lane] = scale * g0[lane];
        }
        return Some(out);
    }
    if row == 0 {
        let kk = (j + 1) / 2;
        let src = if j % 2 == 1 { gc } else { gs };
        for lane in 0..w {
            out[lane] = scale * 0.5 * src[kk * w + lane];
        }
        return Some(out);
    }
    if j == 0 {
        let kk = (row + 1) / 2;
        let src = if row % 2 == 1 { gc } else { gs };
        for lane in 0..w {
            out[lane] = scale * src[kk * w + lane];
        }
        return Some(out);
    }
    let k1 = (row + 1) / 2;
    let k2 = (j + 1) / 2;
    let row_cos = row % 2 == 1;
    let col_cos = j % 2 == 1;
    let adiff = k1.abs_diff(k2);
    let sum = k1 + k2;
    let diff_signed = k1 as isize - k2 as isize;
    if row_cos && col_cos {
        for lane in 0..w {
            let a = if adiff == 0 {
                g0[lane]
            } else {
                0.5 * gc[adiff * w + lane]
            };
            out[lane] = scale * (a + 0.5 * gc[sum * w + lane]);
        }
    } else if !row_cos && !col_cos {
        for lane in 0..w {
            let a = if adiff == 0 {
                g0[lane]
            } else {
                0.5 * gc[adiff * w + lane]
            };
            out[lane] = scale * (a - 0.5 * gc[sum * w + lane]);
        }
    } else {
        let s_index = diff_signed.unsigned_abs();
        let s_sign = if diff_signed < 0 { -1.0 } else { 1.0 };
        let s_weight = if row_cos { -1.0 } else { 1.0 };
        for lane in 0..w {
            let hs = 0.5 * gs[sum * w + lane];
            let s = if s_index == 0 {
                0.0
            } else {
                s_sign * 0.5 * gs[s_index * w + lane]
            };
            out[lane] = scale * (hs + s_weight * s);
        }
    }
    Some(out)
}

/// `y = Omega^T x = -Omega x` on a `[K][W]` spectrum.
pub(crate) fn hb_rotate_transpose(
    kernel: RealKernel,
    w: usize,
    h: usize,
    omega: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    let _ = kernel;
    for lane in 0..w {
        y[lane] = 0.0;
    }
    for kk in 1..=h {
        let wk = omega[kk];
        let xc = (2 * kk - 1) * w;
        let xs = (2 * kk) * w;
        for lane in 0..w {
            y[xc + lane] = -wk * x[xs + lane];
            y[xs + lane] = wk * x[xc + lane];
        }
    }
}

/// `grad[p] += weight * sum_m a[m] * b[m]` over the `M` time samples, in
/// `[sample][W]` layout (`grad` is `[param][W]`).
pub(crate) fn hb_contract_samples(
    kernel: RealKernel,
    w: usize,
    n_samples: usize,
    param: u32,
    weight: f64,
    a: &[f64],
    b: &[f64],
    grad: &mut [f64],
) {
    let sum = hb_dot_lane(kernel, w, n_samples, a, b);
    let base = param as usize * w;
    for lane in 0..w {
        grad[base + lane] += weight * sum[lane];
    }
}

/// `dst[m] += g[m] * (va[m] - vb[m])` over the `M` time samples (`vb` optional),
/// all in `[sample][W]` layout.
pub(crate) fn hb_mac_samples(
    kernel: RealKernel,
    w: usize,
    n_samples: usize,
    dst: &mut [f64],
    g: &[f64],
    va: &[f64],
    vb: Option<&[f64]>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        let vb_ptr = vb.map_or(std::ptr::null(), |s| s.as_ptr());
        match kernel {
            RealKernel::Avx2 => unsafe { x86::mac_samples_avx2(n_samples, dst, g, va, vb_ptr) },
            RealKernel::Avx512 => unsafe { x86::mac_samples_avx512(n_samples, dst, g, va, vb_ptr) },
            RealKernel::Scalar => mac_samples_scalar(w, n_samples, dst, g, va, vb),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        mac_samples_scalar(w, n_samples, dst, g, va, vb);
    }
}

fn mac_samples_scalar(
    w: usize,
    n_samples: usize,
    dst: &mut [f64],
    g: &[f64],
    va: &[f64],
    vb: Option<&[f64]>,
) {
    for s in 0..n_samples {
        let b = s * w;
        for lane in 0..w {
            let mut v = va[b + lane];
            if let Some(vb) = vb {
                v -= vb[b + lane];
            }
            dst[b + lane] += g[b + lane] * v;
        }
    }
}

/// Per-lane dot product `sum_i a[i][lane] * b[i][lane]` over `n` rows.
pub(crate) fn hb_dot_lane(
    kernel: RealKernel,
    w: usize,
    n: usize,
    a: &[f64],
    b: &[f64],
) -> [f64; 8] {
    let mut out = [0.0f64; 8];
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => return unsafe { x86::dot_avx2(n, a, b) },
            RealKernel::Avx512 => return unsafe { x86::dot_avx512(n, a, b) },
            RealKernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    for i in 0..n {
        let base = i * w;
        for lane in 0..w {
            out[lane] += a[base + lane] * b[base + lane];
        }
    }
    out
}

/// `y -= alpha[lane] * x` over `n` rows.
pub(crate) fn hb_axpy_lane(
    kernel: RealKernel,
    w: usize,
    n: usize,
    alpha: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => return unsafe { x86::axpy_avx2(n, alpha, x, y) },
            RealKernel::Avx512 => return unsafe { x86::axpy_avx512(n, alpha, x, y) },
            RealKernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    for i in 0..n {
        let base = i * w;
        for lane in 0..w {
            y[base + lane] -= alpha[lane] * x[base + lane];
        }
    }
}

/// `y = alpha[lane] * x` over `n` rows.
pub(crate) fn hb_scale_lane(
    kernel: RealKernel,
    w: usize,
    n: usize,
    alpha: &[f64],
    x: &[f64],
    y: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => return unsafe { x86::scale_avx2(n, alpha, x, y) },
            RealKernel::Avx512 => return unsafe { x86::scale_avx512(n, alpha, x, y) },
            RealKernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    for i in 0..n {
        let base = i * w;
        for lane in 0..w {
            y[base + lane] = alpha[lane] * x[base + lane];
        }
    }
}

/// Forward solve on an existing [`crate::dc_simd`] factorisation.
///
/// `vals` / `inv` hold the `L` multipliers, `U` and pivot reciprocals left by
/// `factor_block`; `rhs` must already be in pivot-row order and is overwritten;
/// `x_perm` receives the solution in pivot-column order (scatter with
/// `col_perm`). Zero heap allocation.
pub(crate) fn hb_solve_factored(
    kernel: RealKernel,
    sched: &crate::dc_simd::RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    w: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => {
                return unsafe { x86::solve_factored_avx2(sched, vals, inv, rhs, x_perm) }
            }
            RealKernel::Avx512 => {
                return unsafe { x86::solve_factored_avx512(sched, vals, inv, rhs, x_perm) }
            }
            RealKernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    for group in sched.pivot_ops.iter() {
        for opidx in group.clone() {
            let op = &sched.ops[opidx];
            let factor = &vals[op.factor_slot * w..];
            let pivot = op.pivot_row * w;
            let dst = op.dst_row * w;
            for lane in 0..w {
                rhs[dst + lane] -= factor[lane] * rhs[pivot + lane];
            }
        }
    }
    for i in (0..sched.n).rev() {
        for lane in 0..w {
            let mut acc = rhs[i * w + lane];
            for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                acc -= vals[sched.u_slot[idx] as usize * w + lane]
                    * x_perm[sched.u_col[idx] as usize * w + lane];
            }
            x_perm[i * w + lane] = acc * inv[i * w + lane];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{HbLinStamp, HbNlBlock};
    use std::arch::x86_64::*;

    /// `R += (Y_lin + Omega M) X`, AVX2 (`W = 4`).
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn lin_res_avx2(
        k: usize,
        stamps: &[HbLinStamp],
        coeff: &[f64],
        omega: &[f64],
        x: &[f64],
        r: &mut [f64],
    ) {
        const W: usize = 4;
        let h = (k - 1) / 2;
        for stamp in stamps {
            let rb = stamp.row as usize * k;
            let cb = stamp.col as usize * k;
            let m = _mm256_loadu_pd(coeff.as_ptr().add(stamp.coeff_idx as usize * W));
            if !stamp.reactive {
                for j in 0..k {
                    let rj = (rb + j) * W;
                    let xj = (cb + j) * W;
                    let xv = _mm256_loadu_pd(x.as_ptr().add(xj));
                    let rv = _mm256_loadu_pd(r.as_ptr().add(rj));
                    _mm256_storeu_pd(r.as_mut_ptr().add(rj), _mm256_fmadd_pd(m, xv, rv));
                }
            } else {
                for kk in 1..=h {
                    let wm = _mm256_mul_pd(_mm256_set1_pd(omega[kk]), m);
                    let rc = (rb + 2 * kk - 1) * W;
                    let rs = (rb + 2 * kk) * W;
                    let xc = (cb + 2 * kk - 1) * W;
                    let xs = (cb + 2 * kk) * W;
                    let xcv = _mm256_loadu_pd(x.as_ptr().add(xc));
                    let xsv = _mm256_loadu_pd(x.as_ptr().add(xs));
                    let rcv = _mm256_loadu_pd(r.as_ptr().add(rc));
                    let rsv = _mm256_loadu_pd(r.as_ptr().add(rs));
                    _mm256_storeu_pd(r.as_mut_ptr().add(rc), _mm256_fmadd_pd(wm, xsv, rcv));
                    _mm256_storeu_pd(r.as_mut_ptr().add(rs), _mm256_fnmadd_pd(wm, xcv, rsv));
                }
            }
        }
    }

    /// `R += (Y_lin + Omega M) X`, AVX-512 (`W = 8`).
    #[target_feature(enable = "avx512f,avx512dq,fma")]
    pub(super) unsafe fn lin_res_avx512(
        k: usize,
        stamps: &[HbLinStamp],
        coeff: &[f64],
        omega: &[f64],
        x: &[f64],
        r: &mut [f64],
    ) {
        const W: usize = 8;
        let h = (k - 1) / 2;
        for stamp in stamps {
            let rb = stamp.row as usize * k;
            let cb = stamp.col as usize * k;
            let m = _mm512_loadu_pd(coeff.as_ptr().add(stamp.coeff_idx as usize * W));
            if !stamp.reactive {
                for j in 0..k {
                    let rj = (rb + j) * W;
                    let xj = (cb + j) * W;
                    let xv = _mm512_loadu_pd(x.as_ptr().add(xj));
                    let rv = _mm512_loadu_pd(r.as_ptr().add(rj));
                    _mm512_storeu_pd(r.as_mut_ptr().add(rj), _mm512_fmadd_pd(m, xv, rv));
                }
            } else {
                for kk in 1..=h {
                    let wm = _mm512_mul_pd(_mm512_set1_pd(omega[kk]), m);
                    let rc = (rb + 2 * kk - 1) * W;
                    let rs = (rb + 2 * kk) * W;
                    let xc = (cb + 2 * kk - 1) * W;
                    let xs = (cb + 2 * kk) * W;
                    let xcv = _mm512_loadu_pd(x.as_ptr().add(xc));
                    let xsv = _mm512_loadu_pd(x.as_ptr().add(xs));
                    let rcv = _mm512_loadu_pd(r.as_ptr().add(rc));
                    let rsv = _mm512_loadu_pd(r.as_ptr().add(rs));
                    _mm512_storeu_pd(r.as_mut_ptr().add(rc), _mm512_fmadd_pd(wm, xsv, rcv));
                    _mm512_storeu_pd(r.as_mut_ptr().add(rs), _mm512_fnmadd_pd(wm, xcv, rsv));
                }
            }
        }
    }

    /// Toeplitz + Hankel conversion stamp, AVX2 (`W = 4`).
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn stamp_conv_avx2(
        h: usize,
        g0: &[f64],
        gc: &[f64],
        gs: &[f64],
        omega: &[f64],
        blocks: &[HbNlBlock],
        targets: &[(u32, f64)],
        reactive: bool,
        vals: &mut [f64],
    ) {
        const W: usize = 4;
        let k = 2 * h + 1;
        let half = _mm256_set1_pd(0.5);
        let g0v = _mm256_loadu_pd(g0.as_ptr());
        for &(block_index, sign) in targets {
            let slots = &blocks[block_index as usize].slots;
            let sv = _mm256_set1_pd(sign);
            for i in 0..k {
                for j in 0..k {
                    let Some(entry) = conv_v4(i, j, g0v, half, gc, gs, omega, reactive) else {
                        continue;
                    };
                    let slot = slots[i * k + j] as usize * W;
                    let cur = _mm256_loadu_pd(vals.as_ptr().add(slot));
                    _mm256_storeu_pd(vals.as_mut_ptr().add(slot), _mm256_fmadd_pd(sv, entry, cur));
                }
            }
        }
    }

    /// Toeplitz + Hankel conversion stamp, AVX-512 (`W = 8`).
    #[target_feature(enable = "avx512f,avx512dq,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn stamp_conv_avx512(
        h: usize,
        g0: &[f64],
        gc: &[f64],
        gs: &[f64],
        omega: &[f64],
        blocks: &[HbNlBlock],
        targets: &[(u32, f64)],
        reactive: bool,
        vals: &mut [f64],
    ) {
        const W: usize = 8;
        let k = 2 * h + 1;
        let half = _mm512_set1_pd(0.5);
        let g0v = _mm512_loadu_pd(g0.as_ptr());
        for &(block_index, sign) in targets {
            let slots = &blocks[block_index as usize].slots;
            let sv = _mm512_set1_pd(sign);
            for i in 0..k {
                for j in 0..k {
                    let Some(entry) = conv_v8(i, j, g0v, half, gc, gs, omega, reactive) else {
                        continue;
                    };
                    let slot = slots[i * k + j] as usize * W;
                    let cur = _mm512_loadu_pd(vals.as_ptr().add(slot));
                    _mm512_storeu_pd(vals.as_mut_ptr().add(slot), _mm512_fmadd_pd(sv, entry, cur));
                }
            }
        }
    }

    /// `conv_entry` for `W = 4`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn conv_v4(
        i: usize,
        j: usize,
        g0: __m256d,
        half: __m256d,
        gc: &[f64],
        gs: &[f64],
        omega: &[f64],
        reactive: bool,
    ) -> Option<__m256d> {
        const W: usize = 4;
        let (row, scale) = rot4(i, omega, reactive)?;
        if row == 0 && j == 0 {
            return Some(_mm256_mul_pd(scale, g0));
        }
        if row == 0 {
            let kk = (j + 1) / 2;
            let src = if j % 2 == 1 { gc } else { gs };
            return Some(_mm256_mul_pd(
                scale,
                _mm256_mul_pd(half, _mm256_loadu_pd(src.as_ptr().add(kk * W))),
            ));
        }
        if j == 0 {
            let kk = (row + 1) / 2;
            let src = if row % 2 == 1 { gc } else { gs };
            return Some(_mm256_mul_pd(
                scale,
                _mm256_loadu_pd(src.as_ptr().add(kk * W)),
            ));
        }
        let (plain, _k1, _k2) = plain4(row, j, g0, half, gc, gs);
        Some(_mm256_mul_pd(scale, plain))
    }

    /// `conv_entry` for `W = 8`.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn conv_v8(
        i: usize,
        j: usize,
        g0: __m512d,
        half: __m512d,
        gc: &[f64],
        gs: &[f64],
        omega: &[f64],
        reactive: bool,
    ) -> Option<__m512d> {
        const W: usize = 8;
        let (row, scale) = rot8(i, omega, reactive)?;
        if row == 0 && j == 0 {
            return Some(_mm512_mul_pd(scale, g0));
        }
        if row == 0 {
            let kk = (j + 1) / 2;
            let src = if j % 2 == 1 { gc } else { gs };
            return Some(_mm512_mul_pd(
                scale,
                _mm512_mul_pd(half, _mm512_loadu_pd(src.as_ptr().add(kk * W))),
            ));
        }
        if j == 0 {
            let kk = (row + 1) / 2;
            let src = if row % 2 == 1 { gc } else { gs };
            return Some(_mm512_mul_pd(
                scale,
                _mm512_loadu_pd(src.as_ptr().add(kk * W)),
            ));
        }
        let plain = plain8(row, j, g0, half, gc, gs);
        Some(_mm512_mul_pd(scale, plain))
    }

    /// Row remap + scale for the `Omega` rotation (`W = 4`).
    #[inline]
    unsafe fn rot4(i: usize, omega: &[f64], reactive: bool) -> Option<(usize, __m256d)> {
        if !reactive {
            return Some((i, _mm256_set1_pd(1.0)));
        }
        if i == 0 {
            return None;
        }
        let kk = (i + 1) / 2;
        let swapped = if i % 2 == 1 { i + 1 } else { i - 1 };
        let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
        Some((swapped, _mm256_set1_pd(sign * omega[kk])))
    }

    /// Row remap + scale for the `Omega` rotation (`W = 8`).
    #[inline]
    unsafe fn rot8(i: usize, omega: &[f64], reactive: bool) -> Option<(usize, __m512d)> {
        if !reactive {
            return Some((i, _mm512_set1_pd(1.0)));
        }
        if i == 0 {
            return None;
        }
        let kk = (i + 1) / 2;
        let swapped = if i % 2 == 1 { i + 1 } else { i - 1 };
        let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
        Some((swapped, _mm512_set1_pd(sign * omega[kk])))
    }

    /// Plain (unrotated) `conv_entry(row, j)` for `row >= 1, j >= 1`, `W = 4`.
    #[inline]
    unsafe fn plain4(
        row: usize,
        j: usize,
        g0: __m256d,
        half: __m256d,
        gc: &[f64],
        gs: &[f64],
    ) -> (__m256d, usize, usize) {
        const W: usize = 4;
        let k1 = (row + 1) / 2;
        let k2 = (j + 1) / 2;
        let row_cos = row % 2 == 1;
        let col_cos = j % 2 == 1;
        let adiff = k1.abs_diff(k2);
        let sum = k1 + k2;
        let diff_signed = k1 as isize - k2 as isize;
        let a = if adiff == 0 {
            g0
        } else {
            _mm256_mul_pd(half, _mm256_loadu_pd(gc.as_ptr().add(adiff * W)))
        };
        let b = _mm256_mul_pd(half, _mm256_loadu_pd(gc.as_ptr().add(sum * W)));
        let v = if row_cos && col_cos {
            _mm256_add_pd(a, b)
        } else if !row_cos && !col_cos {
            _mm256_sub_pd(a, b)
        } else {
            let hs = _mm256_mul_pd(half, _mm256_loadu_pd(gs.as_ptr().add(sum * W)));
            let s_index = diff_signed.unsigned_abs();
            let s = if s_index == 0 {
                _mm256_setzero_pd()
            } else {
                let sign = if diff_signed < 0 { -1.0 } else { 1.0 };
                _mm256_mul_pd(
                    _mm256_set1_pd(sign),
                    _mm256_mul_pd(half, _mm256_loadu_pd(gs.as_ptr().add(s_index * W))),
                )
            };
            let s_weight = if row_cos { -1.0 } else { 1.0 };
            _mm256_fmadd_pd(_mm256_set1_pd(s_weight), s, hs)
        };
        (v, k1, k2)
    }

    /// Plain (unrotated) `conv_entry(row, j)` for `row >= 1, j >= 1`, `W = 8`.
    #[inline]
    unsafe fn plain8(
        row: usize,
        j: usize,
        g0: __m512d,
        half: __m512d,
        gc: &[f64],
        gs: &[f64],
    ) -> __m512d {
        const W: usize = 8;
        let k1 = (row + 1) / 2;
        let k2 = (j + 1) / 2;
        let row_cos = row % 2 == 1;
        let col_cos = j % 2 == 1;
        let adiff = k1.abs_diff(k2);
        let sum = k1 + k2;
        let diff_signed = k1 as isize - k2 as isize;
        let a = if adiff == 0 {
            g0
        } else {
            _mm512_mul_pd(half, _mm512_loadu_pd(gc.as_ptr().add(adiff * W)))
        };
        let b = _mm512_mul_pd(half, _mm512_loadu_pd(gc.as_ptr().add(sum * W)));
        if row_cos && col_cos {
            return _mm512_add_pd(a, b);
        }
        if !row_cos && !col_cos {
            return _mm512_sub_pd(a, b);
        }
        let hs = _mm512_mul_pd(half, _mm512_loadu_pd(gs.as_ptr().add(sum * W)));
        let s_index = diff_signed.unsigned_abs();
        let s = if s_index == 0 {
            _mm512_setzero_pd()
        } else {
            let sign = if diff_signed < 0 { -1.0 } else { 1.0 };
            _mm512_mul_pd(
                _mm512_set1_pd(sign),
                _mm512_mul_pd(half, _mm512_loadu_pd(gs.as_ptr().add(s_index * W))),
            )
        };
        let s_weight = if row_cos { -1.0 } else { 1.0 };
        _mm512_fmadd_pd(_mm512_set1_pd(s_weight), s, hs)
    }

    macro_rules! lane_kernels {
        (
            $dot:ident, $axpy:ident, $scale:ident, $solve:ident, $mac:ident,
            $feat:literal, $w:expr, $loadu:ident, $storeu:ident, $zero:ident,
            $fmadd:ident, $fnmadd:ident, $mul:ident, $sub:ident
        ) => {
            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $dot(n: usize, a: &[f64], b: &[f64]) -> [f64; 8] {
                let mut acc = $zero();
                for i in 0..n {
                    acc = $fmadd(
                        $loadu(a.as_ptr().add(i * $w)),
                        $loadu(b.as_ptr().add(i * $w)),
                        acc,
                    );
                }
                let mut out = [0.0f64; 8];
                $storeu(out.as_mut_ptr(), acc);
                out
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $axpy(n: usize, alpha: &[f64], x: &[f64], y: &mut [f64]) {
                let av = $loadu(alpha.as_ptr());
                for i in 0..n {
                    let xi = $loadu(x.as_ptr().add(i * $w));
                    let yi = $loadu(y.as_ptr().add(i * $w));
                    $storeu(y.as_mut_ptr().add(i * $w), $fnmadd(av, xi, yi));
                }
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $scale(n: usize, alpha: &[f64], x: &[f64], y: &mut [f64]) {
                let av = $loadu(alpha.as_ptr());
                for i in 0..n {
                    $storeu(
                        y.as_mut_ptr().add(i * $w),
                        $mul(av, $loadu(x.as_ptr().add(i * $w))),
                    );
                }
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $solve(
                sched: &crate::dc_simd::RealSched<'_>,
                vals: &[f64],
                inv: &[f64],
                rhs: &mut [f64],
                x_perm: &mut [f64],
            ) {
                for group in sched.pivot_ops.iter() {
                    for opidx in group.clone() {
                        let op = &sched.ops[opidx];
                        let factor = $loadu(vals.as_ptr().add(op.factor_slot * $w));
                        let pr = $loadu(rhs.as_ptr().add(op.pivot_row * $w));
                        let d = $loadu(rhs.as_ptr().add(op.dst_row * $w));
                        $storeu(
                            rhs.as_mut_ptr().add(op.dst_row * $w),
                            $fnmadd(factor, pr, d),
                        );
                    }
                }
                for i in (0..sched.n).rev() {
                    let mut acc = $loadu(rhs.as_ptr().add(i * $w));
                    for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                        acc = $fnmadd(
                            $loadu(vals.as_ptr().add(sched.u_slot[idx] as usize * $w)),
                            $loadu(x_perm.as_ptr().add(sched.u_col[idx] as usize * $w)),
                            acc,
                        );
                    }
                    $storeu(
                        x_perm.as_mut_ptr().add(i * $w),
                        $mul(acc, $loadu(inv.as_ptr().add(i * $w))),
                    );
                }
            }

            #[target_feature(enable = $feat)]
            pub(super) unsafe fn $mac(
                n_samples: usize,
                dst: &mut [f64],
                g: &[f64],
                va: &[f64],
                vb: *const f64,
            ) {
                for s in 0..n_samples {
                    let mut v = $loadu(va.as_ptr().add(s * $w));
                    if !vb.is_null() {
                        v = $sub(v, $loadu(vb.add(s * $w)));
                    }
                    let d = $loadu(dst.as_ptr().add(s * $w));
                    $storeu(
                        dst.as_mut_ptr().add(s * $w),
                        $fmadd($loadu(g.as_ptr().add(s * $w)), v, d),
                    );
                }
            }
        };
    }

    lane_kernels!(
        dot_avx2,
        axpy_avx2,
        scale_avx2,
        solve_factored_avx2,
        mac_samples_avx2,
        "avx2,fma",
        4,
        _mm256_loadu_pd,
        _mm256_storeu_pd,
        _mm256_setzero_pd,
        _mm256_fmadd_pd,
        _mm256_fnmadd_pd,
        _mm256_mul_pd,
        _mm256_sub_pd
    );
    lane_kernels!(
        dot_avx512,
        axpy_avx512,
        scale_avx512,
        solve_factored_avx512,
        mac_samples_avx512,
        "avx512f,avx512dq,fma",
        8,
        _mm512_loadu_pd,
        _mm512_storeu_pd,
        _mm512_setzero_pd,
        _mm512_fmadd_pd,
        _mm512_fnmadd_pd,
        _mm512_mul_pd,
        _mm512_sub_pd
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dc_simd::RealKernel;

    fn noise(seed: u64) -> f64 {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    /// Brute-force `D diag(g) E` (and its `Omega`-rotated form) for one lane.
    fn reference(
        w: usize,
        h: usize,
        m: usize,
        g: &[f64],
        omega: &[f64],
        reactive: bool,
    ) -> Vec<f64> {
        let k = 2 * h + 1;
        let e = |j: usize, s: usize| -> f64 {
            if j == 0 {
                1.0
            } else if j % 2 == 1 {
                (std::f64::consts::TAU * ((j + 1) / 2) as f64 * s as f64 / m as f64).cos()
            } else {
                (std::f64::consts::TAU * (j / 2) as f64 * s as f64 / m as f64).sin()
            }
        };
        let d = |j: usize, s: usize| -> f64 {
            let scale = if j == 0 { 1.0 } else { 2.0 } / m as f64;
            scale * e(j, s)
        };
        let mut t = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut acc = 0.0;
                for s in 0..m {
                    acc += d(i, s) * g[s] * e(j, s);
                }
                t[i * k + j] = acc;
            }
        }
        if reactive {
            let mut out = vec![0.0f64; k * k];
            for i in 0..k {
                if i == 0 {
                    continue;
                }
                let kk = (i + 1) / 2;
                let swapped = if i % 2 == 1 { i + 1 } else { i - 1 };
                let sign = if i % 2 == 1 { 1.0 } else { -1.0 };
                for j in 0..k {
                    out[i * k + j] = sign * omega[kk] * t[swapped * k + j];
                }
            }
            return out;
        }
        let _ = w;
        t
    }

    #[test]
    fn stamp_matches_brute_force_conversion_matrix() {
        for &(kernel, w) in &[
            (RealKernel::Scalar, 1usize),
            (RealKernel::Avx2, 4usize),
            (RealKernel::Avx512, 8usize),
        ] {
            if !crate::dc_simd::available(kernel) {
                continue;
            }
            for h in [1usize, 2, 3, 5, 7] {
                let m = (4 * h + 2).next_power_of_two().max(8);
                let k = 2 * h + 1;
                let omega: Vec<f64> = (0..=h)
                    .map(|kk| std::f64::consts::TAU * 1e6 * kk as f64)
                    .collect();
                // The FFT plan must carry the same lane count as the kernel
                // under test, otherwise only lane 0 of the spectrum is filled.
                let fft_mode = match kernel {
                    RealKernel::Scalar => zym_core::SimdMode::Off,
                    RealKernel::Avx2 => zym_core::SimdMode::Avx2,
                    RealKernel::Avx512 => zym_core::SimdMode::Avx512,
                };
                let plan = crate::hb_fft::RealFftPlan::new(h, Some(m), fft_mode).expect("fft plan");
                assert_eq!(plan.lanes(), w, "fft lane count must match the kernel");
                // Build one lane worth of time samples, replicated across lanes
                // with a per-lane scale so every lane is genuinely exercised.
                let mut g = vec![0.0f64; m * w];
                for lane in 0..w {
                    for s in 0..m {
                        g[s * w + lane] =
                            (1.0 + 0.1 * lane as f64) * noise(s as u64 + 31 * h as u64);
                    }
                }
                let mut g0 = vec![0.0f64; w];
                let mut gc = vec![0.0f64; (2 * h + 1) * w];
                let mut gs = vec![0.0f64; (2 * h + 1) * w];
                plan.dft_for_conversion(&g, &mut g0, &mut gc, &mut gs);

                for reactive in [false, true] {
                    // Slot table is the identity map so `vals` is the matrix.
                    let block = HbNlBlock {
                        row: 0,
                        col: 0,
                        slots: (0..(k * k) as u32).collect(),
                        pre_diag: Vec::new(),
                        pre_cs: Vec::new(),
                        pre_sc: Vec::new(),
                        cur_targets: Vec::new(),
                        q_targets: Vec::new(),
                    };
                    let mut vals = vec![0.0f64; k * k * w];
                    hb_stamp_conversion(
                        kernel,
                        w,
                        h,
                        &g0,
                        &gc,
                        &gs,
                        &omega,
                        &[block],
                        &[(0, 1.0)],
                        reactive,
                        &mut vals,
                    );
                    for lane in 0..w {
                        let g_lane: Vec<f64> = (0..m).map(|s| g[s * w + lane]).collect();
                        let want = reference(w, h, m, &g_lane, &omega, reactive);
                        // Relative bound: the reactive entries are scaled by
                        // `omega_k ~ 2 pi * 1e6 * k`, so an absolute 1e-13 would
                        // sit below double-precision resolution there.
                        let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs())).max(1.0);
                        let mut worst = 0.0f64;
                        for idx in 0..k * k {
                            worst = worst.max((want[idx] - vals[idx * w + lane]).abs());
                        }
                        assert!(
                            worst < 1e-14 * scale,
                            "{kernel:?} h={h} reactive={reactive} lane={lane} \
                             worst={worst:e} scale={scale:e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn omega_and_its_transpose_are_exact_negatives() {
        for &(kernel, w) in &[
            (RealKernel::Scalar, 1usize),
            (RealKernel::Avx2, 4usize),
            (RealKernel::Avx512, 8usize),
        ] {
            if !crate::dc_simd::available(kernel) {
                continue;
            }
            let h = 5usize;
            let k = 2 * h + 1;
            let omega: Vec<f64> = (0..=h).map(|kk| 1.5 * kk as f64).collect();
            let mut x = vec![0.0f64; k * w];
            for (i, v) in x.iter_mut().enumerate() {
                *v = noise(i as u64);
            }
            // Reference `-Omega x`: `y[0] = 0`, `y[c_k] = -omega_k x[s_k]`,
            // `y[s_k] = +omega_k x[c_k]`.
            let mut y = vec![0.0f64; k * w];
            for kk in 1..=h {
                let wk = omega[kk];
                for lane in 0..w {
                    y[(2 * kk - 1) * w + lane] = -wk * x[2 * kk * w + lane];
                    y[2 * kk * w + lane] = wk * x[(2 * kk - 1) * w + lane];
                }
            }
            let mut z = vec![0.0f64; k * w];
            hb_rotate_transpose(kernel, w, h, &omega, &x, &mut z);
            for i in 0..k * w {
                assert!((y[i] - z[i]).abs() < 1e-15, "Omega^T != -Omega at {i}");
            }
        }
    }
}
