//! `W`-wide SIMD kernels for charge-conserving nonlinear capacitors.
//!
//! Every kernel is lane-strided `[element][W]` and branch-free, so the same
//! straight-line FMA body serves the Scalar, AVX2 (`W = 4`) and AVX-512
//! (`W = 8`) backends. The forward Newton loop, the discrete-adjoint reverse
//! pass and the AC linearization path all replay these kernels, which keeps
//! `i_Q = dQ/dt` exactly charge conserving on every backend: the current is
//! always the *same* linear combination of stored `Q` values that the
//! trapezoidal / BDF history uses, so a closed voltage trajectory integrates
//! to `Q(v_N) - Q(v_0)` to machine precision.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use crate::dc_simd::RealKernel;

/// `vals[slot] += coef * sign * outs[out_idx]`.
///
/// Used for both the forward charge Jacobian (`coef = alpha_0`) and the
/// reverse rebuild of the same matrix, so the two are bit-identical.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChargeJacStamp {
    pub out_idx: u32,
    pub slot: u32,
    pub sign: f64,
}

/// One KCL row of a charge current: `r[row] += sign * i_Q`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChargeRow {
    pub charge: u32,
    pub row: u32,
    pub sign: f64,
}

/// One scatter of `Q_x(x_n)`: `rhs[row] += coeff[charge] * sign * Q_x`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QxKernel {
    pub charge: u32,
    pub row: u32,
    pub out_idx: u32,
    pub sign: f64,
}

/// One parameter partial of a charge: `grad[param] -= eta[charge] * Q_p`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QpKernel {
    pub charge: u32,
    pub param: u32,
    pub out_idx: u32,
}

/// `s[charge] = lambda[out_p] - lambda[out_n]` (the charge's branch co-state).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ChargeBias {
    pub la: u32,
    pub lb: u32,
}

// ----------------------------------------------------------------------
// Scalar reference
// ----------------------------------------------------------------------

fn charge_current_scalar(
    w: usize,
    q_outs: &[u32],
    a0: f64,
    outs: &[f64],
    hist: &[f64],
    q_val: &mut [f64],
    q_i: &mut [f64],
) {
    for (q, &idx) in q_outs.iter().enumerate() {
        let ob = idx as usize * w;
        let qb = q * w;
        for lane in 0..w {
            let value = outs[ob + lane];
            q_val[qb + lane] = value;
            q_i[qb + lane] = a0 * value + hist[qb + lane];
        }
    }
}

fn stamp_qx_scalar(w: usize, stamps: &[ChargeJacStamp], coef: f64, outs: &[f64], vals: &mut [f64]) {
    for st in stamps {
        let ob = st.out_idx as usize * w;
        let sb = st.slot as usize * w;
        let k = coef * st.sign;
        for lane in 0..w {
            vals[sb + lane] += k * outs[ob + lane];
        }
    }
}

fn charge_residual_scalar(w: usize, rows: &[ChargeRow], q_i: &[f64], r: &mut [f64]) {
    for row in rows {
        let qb = row.charge as usize * w;
        let rb = row.row as usize * w;
        for lane in 0..w {
            r[rb + lane] += row.sign * q_i[qb + lane];
        }
    }
}

fn charge_history_scalar(
    w: usize,
    n: usize,
    a1: f64,
    a2: f64,
    trap: bool,
    prev: &[f64],
    prev2: &[f64],
    iq_prev: &[f64],
    hist: &mut [f64],
) {
    let len = n * w;
    for k in 0..len {
        let mut h = a1 * prev[k] + a2 * prev2[k];
        if trap {
            h -= iq_prev[k];
        }
        hist[k] = h;
    }
}

fn charge_advance_scalar(
    w: usize,
    n: usize,
    lanes: u32,
    q_val: &[f64],
    q_prev: &mut [f64],
    q_prev2: &mut [f64],
    iq_prev: &mut [f64],
    q_i: &[f64],
) {
    for q in 0..n {
        for lane in 0..w {
            if lanes & (1 << lane) == 0 {
                continue;
            }
            let k = q * w + lane;
            iq_prev[k] = q_i[k];
            q_prev2[k] = q_prev[k];
            q_prev[k] = q_val[k];
        }
    }
}

fn charge_bias_scalar(w: usize, biases: &[ChargeBias], lambda: &[f64], s: &mut [f64]) {
    for (q, b) in biases.iter().enumerate() {
        let la = b.la as usize * w;
        let lb = b.lb as usize * w;
        for lane in 0..w {
            s[q * w + lane] = lambda[la + lane] - lambda[lb + lane];
        }
    }
}

fn accum_qx_scalar(w: usize, kernels: &[QxKernel], coeff: &[f64], outs: &[f64], rhs: &mut [f64]) {
    for k in kernels {
        let cb = k.charge as usize * w;
        let ob = k.out_idx as usize * w;
        let rb = k.row as usize * w;
        for lane in 0..w {
            rhs[rb + lane] += coeff[cb + lane] * k.sign * outs[ob + lane];
        }
    }
}

fn accum_qp_scalar(w: usize, kernels: &[QpKernel], eta: &[f64], outs: &[f64], grad: &mut [f64]) {
    for k in kernels {
        let eb = k.charge as usize * w;
        let ob = k.out_idx as usize * w;
        let gb = k.param as usize * w;
        for lane in 0..w {
            grad[gb + lane] -= eta[eb + lane] * outs[ob + lane];
        }
    }
}

// ----------------------------------------------------------------------
// x86_64 FMA kernels
// ----------------------------------------------------------------------

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_lane_mask(lanes: u32) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::_mm256_set_pd;
    _mm256_set_pd(
        if lanes & 8 != 0 { -1.0 } else { 0.0 },
        if lanes & 4 != 0 { -1.0 } else { 0.0 },
        if lanes & 2 != 0 { -1.0 } else { 0.0 },
        if lanes & 1 != 0 { -1.0 } else { 0.0 },
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_blend(
    mask: std::arch::x86_64::__m256d,
    a: std::arch::x86_64::__m256d,
    b: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    std::arch::x86_64::_mm256_blendv_pd(a, b, mask)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn avx512_lane_mask(lanes: u32) -> std::arch::x86_64::__mmask8 {
    (lanes & 0xFF) as std::arch::x86_64::__mmask8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn avx512_blend(
    mask: std::arch::x86_64::__mmask8,
    a: std::arch::x86_64::__m512d,
    b: std::arch::x86_64::__m512d,
) -> std::arch::x86_64::__m512d {
    std::arch::x86_64::_mm512_mask_blend_pd(mask, a, b)
}

#[cfg(target_arch = "x86_64")]
macro_rules! define_isa {
    ($mod_name:ident, $feat:literal, $w:expr, $load:ident, $store:ident, $splat:ident,
     $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident,
     $vec_ty:ty, $mask_ty:ty, $lane_mask_impl:ident, $blend_impl:ident) => {
        mod $mod_name {
            use super::*;
            use std::arch::x86_64::*;

            const W: usize = $w;

            /// Blend mask for a `u32` lane bit set.
            #[inline]
            fn lane_mask(lanes: u32) -> $mask_ty {
                // SAFETY: called only from `#[target_feature]` functions of
                // the same ISA.
                unsafe { super::$lane_mask_impl(lanes) }
            }

            #[inline]
            fn blend(mask: $mask_ty, a: $vec_ty, b: $vec_ty) -> $vec_ty {
                // SAFETY: same target-feature context as the caller.
                unsafe { super::$blend_impl(mask, a, b) }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn charge_current(
                q_outs: &[u32],
                a0: f64,
                outs: &[f64],
                hist: &[f64],
                q_val: &mut [f64],
                q_i: &mut [f64],
            ) {
                let a = $splat(a0);
                for (q, &idx) in q_outs.iter().enumerate() {
                    let ob = idx as usize * W;
                    let qb = q * W;
                    let value = $load(outs.as_ptr().add(ob));
                    let h = $load(hist.as_ptr().add(qb));
                    $store(q_val.as_mut_ptr().add(qb), value);
                    $store(q_i.as_mut_ptr().add(qb), $fmadd(a, value, h));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn stamp_qx(
                stamps: &[ChargeJacStamp],
                coef: f64,
                outs: &[f64],
                vals: &mut [f64],
            ) {
                for st in stamps {
                    let ob = st.out_idx as usize * W;
                    let sb = st.slot as usize * W;
                    let k = $splat(coef * st.sign);
                    let cur = $load(vals.as_ptr().add(sb));
                    let x = $load(outs.as_ptr().add(ob));
                    $store(vals.as_mut_ptr().add(sb), $fmadd(k, x, cur));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn charge_residual(rows: &[ChargeRow], q_i: &[f64], r: &mut [f64]) {
                for row in rows {
                    let qb = row.charge as usize * W;
                    let rb = row.row as usize * W;
                    let cur = $load(r.as_ptr().add(rb));
                    let i = $load(q_i.as_ptr().add(qb));
                    $store(r.as_mut_ptr().add(rb), $fmadd($splat(row.sign), i, cur));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn charge_history(
                n: usize,
                a1: f64,
                a2: f64,
                trap: bool,
                prev: &[f64],
                prev2: &[f64],
                iq_prev: &[f64],
                hist: &mut [f64],
            ) {
                let v1 = $splat(a1);
                let v2 = $splat(a2);
                for q in 0..n {
                    let base = q * W;
                    let p1 = $load(prev.as_ptr().add(base));
                    let p2 = $load(prev2.as_ptr().add(base));
                    let mut h = $fmadd(v2, p2, $mul(v1, p1));
                    if trap {
                        h = $sub(h, $load(iq_prev.as_ptr().add(base)));
                    }
                    $store(hist.as_mut_ptr().add(base), h);
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn charge_advance(
                n: usize,
                lanes: u32,
                q_val: &[f64],
                q_prev: &mut [f64],
                q_prev2: &mut [f64],
                iq_prev: &mut [f64],
                q_i: &[f64],
            ) {
                let full = (1u32 << W) - 1;
                if lanes & full == 0 {
                    return;
                }
                if lanes & full == full {
                    for q in 0..n {
                        let base = q * W;
                        let val = $load(q_val.as_ptr().add(base));
                        let prev = $load(q_prev.as_ptr().add(base));
                        $store(
                            iq_prev.as_mut_ptr().add(base),
                            $load(q_i.as_ptr().add(base)),
                        );
                        $store(q_prev2.as_mut_ptr().add(base), prev);
                        $store(q_prev.as_mut_ptr().add(base), val);
                    }
                    return;
                }
                // Partial block: blend on the active lanes.
                for q in 0..n {
                    let base = q * W;
                    let mask = lane_mask(lanes);
                    let iq = blend(
                        mask,
                        $load(iq_prev.as_ptr().add(base)),
                        $load(q_i.as_ptr().add(base)),
                    );
                    let p2 = blend(
                        mask,
                        $load(q_prev2.as_ptr().add(base)),
                        $load(q_prev.as_ptr().add(base)),
                    );
                    let p1 = blend(
                        mask,
                        $load(q_prev.as_ptr().add(base)),
                        $load(q_val.as_ptr().add(base)),
                    );
                    $store(iq_prev.as_mut_ptr().add(base), iq);
                    $store(q_prev2.as_mut_ptr().add(base), p2);
                    $store(q_prev.as_mut_ptr().add(base), p1);
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn charge_bias(biases: &[ChargeBias], lambda: &[f64], s: &mut [f64]) {
                for (q, b) in biases.iter().enumerate() {
                    let la = b.la as usize * W;
                    let lb = b.lb as usize * W;
                    let value = $sub(
                        $load(lambda.as_ptr().add(la)),
                        $load(lambda.as_ptr().add(lb)),
                    );
                    $store(s.as_mut_ptr().add(q * W), value);
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_qx(
                kernels: &[QxKernel],
                coeff: &[f64],
                outs: &[f64],
                rhs: &mut [f64],
            ) {
                for k in kernels {
                    let cb = k.charge as usize * W;
                    let ob = k.out_idx as usize * W;
                    let rb = k.row as usize * W;
                    let c = $load(coeff.as_ptr().add(cb));
                    let x = $load(outs.as_ptr().add(ob));
                    let term = $mul($mul(c, $splat(k.sign)), x);
                    let cur = $load(rhs.as_ptr().add(rb));
                    $store(rhs.as_mut_ptr().add(rb), $add(cur, term));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_qp(
                kernels: &[QpKernel],
                eta: &[f64],
                outs: &[f64],
                grad: &mut [f64],
            ) {
                for k in kernels {
                    let eb = k.charge as usize * W;
                    let ob = k.out_idx as usize * W;
                    let gb = k.param as usize * W;
                    let e = $load(eta.as_ptr().add(eb));
                    let x = $load(outs.as_ptr().add(ob));
                    let cur = $load(grad.as_ptr().add(gb));
                    $store(grad.as_mut_ptr().add(gb), $fnmadd(e, x, cur));
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
define_isa!(
    avx2,
    "avx2,fma",
    4,
    _mm256_load_pd,
    _mm256_store_pd,
    _mm256_set1_pd,
    _mm256_add_pd,
    _mm256_sub_pd,
    _mm256_mul_pd,
    _mm256_fmadd_pd,
    _mm256_fnmadd_pd,
    __m256d,
    __m256d,
    avx2_lane_mask,
    avx2_blend
);

#[cfg(target_arch = "x86_64")]
define_isa!(
    avx512,
    "avx512f,avx512dq,fma",
    8,
    _mm512_load_pd,
    _mm512_store_pd,
    _mm512_set1_pd,
    _mm512_add_pd,
    _mm512_sub_pd,
    _mm512_mul_pd,
    _mm512_fmadd_pd,
    _mm512_fnmadd_pd,
    __m512d,
    __mmask8,
    avx512_lane_mask,
    avx512_blend
);

// ----------------------------------------------------------------------
// Dispatch
// ----------------------------------------------------------------------

#[inline]
pub(crate) fn charge_current(
    kernel: RealKernel,
    w: usize,
    q_outs: &[u32],
    a0: f64,
    outs: &[f64],
    hist: &[f64],
    q_val: &mut [f64],
    q_i: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => charge_current_scalar(w, q_outs, a0, outs, hist, q_val, q_i),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::charge_current(q_outs, a0, outs, hist, q_val, q_i) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::charge_current(q_outs, a0, outs, hist, q_val, q_i) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn stamp_qx(
    kernel: RealKernel,
    w: usize,
    stamps: &[ChargeJacStamp],
    coef: f64,
    outs: &[f64],
    vals: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => stamp_qx_scalar(w, stamps, coef, outs, vals),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::stamp_qx(stamps, coef, outs, vals) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::stamp_qx(stamps, coef, outs, vals) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn charge_residual(
    kernel: RealKernel,
    w: usize,
    rows: &[ChargeRow],
    q_i: &[f64],
    r: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => charge_residual_scalar(w, rows, q_i, r),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::charge_residual(rows, q_i, r) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::charge_residual(rows, q_i, r) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn charge_history(
    kernel: RealKernel,
    w: usize,
    n: usize,
    a1: f64,
    a2: f64,
    trap: bool,
    prev: &[f64],
    prev2: &[f64],
    iq_prev: &[f64],
    hist: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => charge_history_scalar(w, n, a1, a2, trap, prev, prev2, iq_prev, hist),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe {
            avx2::charge_history(n, a1, a2, trap, prev, prev2, iq_prev, hist)
        },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe {
            avx512::charge_history(n, a1, a2, trap, prev, prev2, iq_prev, hist)
        },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn charge_advance(
    kernel: RealKernel,
    w: usize,
    n: usize,
    lanes: u32,
    q_val: &[f64],
    q_prev: &mut [f64],
    q_prev2: &mut [f64],
    iq_prev: &mut [f64],
    q_i: &[f64],
) {
    match kernel {
        RealKernel::Scalar => {
            charge_advance_scalar(w, n, lanes, q_val, q_prev, q_prev2, iq_prev, q_i)
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe {
            avx2::charge_advance(n, lanes, q_val, q_prev, q_prev2, iq_prev, q_i)
        },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe {
            avx512::charge_advance(n, lanes, q_val, q_prev, q_prev2, iq_prev, q_i)
        },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn charge_bias(
    kernel: RealKernel,
    w: usize,
    biases: &[ChargeBias],
    lambda: &[f64],
    s: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => charge_bias_scalar(w, biases, lambda, s),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::charge_bias(biases, lambda, s) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::charge_bias(biases, lambda, s) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn accum_qx(
    kernel: RealKernel,
    w: usize,
    kernels: &[QxKernel],
    coeff: &[f64],
    outs: &[f64],
    rhs: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_qx_scalar(w, kernels, coeff, outs, rhs),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_qx(kernels, coeff, outs, rhs) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_qx(kernels, coeff, outs, rhs) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[inline]
pub(crate) fn accum_qp(
    kernel: RealKernel,
    w: usize,
    kernels: &[QpKernel],
    eta: &[f64],
    outs: &[f64],
    grad: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_qp_scalar(w, kernels, eta, outs, grad),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_qp(kernels, eta, outs, grad) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_qp(kernels, eta, outs, grad) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}
