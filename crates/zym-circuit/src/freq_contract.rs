//! Vectorised frequency contraction for the coupled DC→AC adjoint.
//!
//! The adjoint sweep produces, for every derivative stamp `e` and frequency
//! `k`, the unit contraction `stamp_re[e, k] + j stamp_im[e, k]`. A user
//! cotangent `alpha_k = u_k - j v_k` collapses that to one real weight per
//! stamp:
//!
//! ```text
//! W_e = sum_k (u_k * stamp_re[e, k] + v_k * stamp_im[e, k])
//! ```
//!
//! which is exactly the `W^lin`, `W^reac`, `W^G` and `W^C` accumulation. The
//! loops below are `#[target_feature]` AVX2/AVX-512 kernels dispatched from
//! [`RealKernel`]; the scalar tail never runs more than `W - 1` iterations.

use crate::dc_simd::RealKernel;

/// Contiguous cotangent layout: `cot[k]` for `k in 0..n_freq`.
///
/// Computes `out[e]` for every stamp. Zero heap allocation.
pub(crate) fn contract_stamps(
    n_freq: usize,
    n_stamps: usize,
    cot_re: &[f64],
    cot_im: &[f64],
    stamp_re: &[f64],
    stamp_im: &[f64],
    kernel: RealKernel,
    out: &mut [f64],
) {
    debug_assert!(cot_re.len() >= n_freq && cot_im.len() >= n_freq);
    debug_assert!(stamp_re.len() >= n_stamps * n_freq);
    debug_assert!(stamp_im.len() >= n_stamps * n_freq);
    debug_assert!(out.len() >= n_stamps);
    if n_freq == 0 || n_stamps == 0 {
        out[..n_stamps].fill(0.0);
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => unsafe {
                contract_avx2(n_freq, n_stamps, cot_re, cot_im, stamp_re, stamp_im, out);
                return;
            },
            RealKernel::Avx512 => unsafe {
                contract_avx512(n_freq, n_stamps, cot_re, cot_im, stamp_re, stamp_im, out);
                return;
            },
            RealKernel::Scalar => {}
        }
    }
    contract_scalar(n_freq, n_stamps, cot_re, cot_im, stamp_re, stamp_im, out);
}

/// Strided cotangents (`cot[k * stride + probe]`): gathers one probe into the
/// caller-provided scratch, then runs the contiguous SIMD kernel.
///
/// `scratch_re`/`scratch_im` must hold at least `n_freq` values.
#[allow(clippy::too_many_arguments)]
pub(crate) fn contract_stamps_strided(
    n_freq: usize,
    n_stamps: usize,
    cot_re: &[f64],
    cot_im: &[f64],
    stride: usize,
    probe: usize,
    stamp_re: &[f64],
    stamp_im: &[f64],
    kernel: RealKernel,
    scratch_re: &mut [f64],
    scratch_im: &mut [f64],
    out: &mut [f64],
) {
    debug_assert!(stride > probe);
    debug_assert!(cot_re.len() >= (n_freq - 1) * stride + probe + 1 || n_freq == 0);
    debug_assert!(scratch_re.len() >= n_freq && scratch_im.len() >= n_freq);
    if n_freq == 0 || n_stamps == 0 {
        out[..n_stamps].fill(0.0);
        return;
    }
    if stride == 1 {
        contract_stamps(
            n_freq,
            n_stamps,
            &cot_re[probe..probe + n_freq],
            &cot_im[probe..probe + n_freq],
            stamp_re,
            stamp_im,
            kernel,
            out,
        );
        return;
    }
    for k in 0..n_freq {
        scratch_re[k] = cot_re[k * stride + probe];
        scratch_im[k] = cot_im[k * stride + probe];
    }
    contract_stamps(
        n_freq,
        n_stamps,
        &scratch_re[..n_freq],
        &scratch_im[..n_freq],
        stamp_re,
        stamp_im,
        kernel,
        out,
    );
}

fn contract_scalar(
    n_freq: usize,
    n_stamps: usize,
    cot_re: &[f64],
    cot_im: &[f64],
    stamp_re: &[f64],
    stamp_im: &[f64],
    out: &mut [f64],
) {
    for (e, slot) in out.iter_mut().enumerate().take(n_stamps) {
        let (sr, si) = (
            &stamp_re[e * n_freq..(e + 1) * n_freq],
            &stamp_im[e * n_freq..(e + 1) * n_freq],
        );
        let mut acc = 0.0;
        for k in 0..n_freq {
            acc += cot_re[k] * sr[k] + cot_im[k] * si[k];
        }
        *slot = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn contract_avx2(
    n_freq: usize,
    n_stamps: usize,
    cot_re: &[f64],
    cot_im: &[f64],
    stamp_re: &[f64],
    stamp_im: &[f64],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    const W: usize = 4;
    let blocks = n_freq / W;
    let tail = blocks * W;
    for (e, slot) in out.iter_mut().enumerate().take(n_stamps) {
        let sr = stamp_re.as_ptr().add(e * n_freq);
        let si = stamp_im.as_ptr().add(e * n_freq);
        let mut acc = _mm256_setzero_pd();
        for b in 0..blocks {
            let k = b * W;
            let cr = _mm256_loadu_pd(cot_re.as_ptr().add(k));
            let ci = _mm256_loadu_pd(cot_im.as_ptr().add(k));
            acc = _mm256_fmadd_pd(cr, _mm256_loadu_pd(sr.add(k)), acc);
            acc = _mm256_fmadd_pd(ci, _mm256_loadu_pd(si.add(k)), acc);
        }
        // Fold the four lanes without a memory round-trip.
        let lo = _mm256_castpd256_pd128(acc);
        let hi = _mm256_extractf128_pd(acc, 1);
        let sum2 = _mm_add_pd(lo, hi);
        let sum = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
        let mut acc = sum;
        for k in tail..n_freq {
            acc += cot_re[k] * *sr.add(k) + cot_im[k] * *si.add(k);
        }
        *slot = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,fma")]
unsafe fn contract_avx512(
    n_freq: usize,
    n_stamps: usize,
    cot_re: &[f64],
    cot_im: &[f64],
    stamp_re: &[f64],
    stamp_im: &[f64],
    out: &mut [f64],
) {
    use std::arch::x86_64::*;
    const W: usize = 8;
    let blocks = n_freq / W;
    let tail = blocks * W;
    for (e, slot) in out.iter_mut().enumerate().take(n_stamps) {
        let sr = stamp_re.as_ptr().add(e * n_freq);
        let si = stamp_im.as_ptr().add(e * n_freq);
        let mut acc = _mm512_setzero_pd();
        for b in 0..blocks {
            let k = b * W;
            let cr = _mm512_loadu_pd(cot_re.as_ptr().add(k));
            let ci = _mm512_loadu_pd(cot_im.as_ptr().add(k));
            acc = _mm512_fmadd_pd(cr, _mm512_loadu_pd(sr.add(k)), acc);
            acc = _mm512_fmadd_pd(ci, _mm512_loadu_pd(si.add(k)), acc);
        }
        let mut acc = _mm512_reduce_add_pd(acc);
        for k in tail..n_freq {
            acc += cot_re[k] * *sr.add(k) + cot_im[k] * *si.add(k);
        }
        *slot = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> Vec<f64> {
        // Deterministic non-trivial values.
        (0..n)
            .map(|i| ((i as f64) * 0.37).sin() + 0.1 * (i % 7) as f64)
            .collect()
    }

    #[test]
    fn simd_matches_scalar_for_all_lengths() {
        for &n_freq in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 64, 65, 127] {
            let n_stamps = 5;
            let cot_re = sample(n_freq);
            let cot_im = sample(n_freq + 3)[3..].to_vec();
            let stamp_re = sample(n_stamps * n_freq);
            let stamp_im = sample(n_stamps * n_freq + 1)[1..].to_vec();
            let mut want = vec![0.0; n_stamps];
            contract_scalar(
                n_freq, n_stamps, &cot_re, &cot_im, &stamp_re, &stamp_im, &mut want,
            );
            for kernel in [RealKernel::Avx2, RealKernel::Avx512, RealKernel::Scalar] {
                if kernel != RealKernel::Scalar && !crate::dc_simd::available(kernel) {
                    continue;
                }
                let mut got = vec![0.0; n_stamps];
                contract_stamps(
                    n_freq, n_stamps, &cot_re, &cot_im, &stamp_re, &stamp_im, kernel, &mut got,
                );
                for e in 0..n_stamps {
                    let scale = want[e].abs().max(1e-300);
                    assert!(
                        (got[e] - want[e]).abs() <= 1e-12 * scale,
                        "{kernel:?} n_freq={n_freq} e={e}: {} vs {}",
                        got[e],
                        want[e]
                    );
                }
            }
        }
    }

    #[test]
    fn strided_gather_matches_contiguous() {
        let n_freq = 37;
        let n_stamps = 3;
        let stride = 4;
        let probe = 2;
        let mut cot_re = vec![0.0; n_freq * stride];
        let mut cot_im = vec![0.0; n_freq * stride];
        for k in 0..n_freq {
            for p in 0..stride {
                cot_re[k * stride + p] = (k as f64 * 0.21 + p as f64).cos();
                cot_im[k * stride + p] = (k as f64 * 0.13 - p as f64).sin();
            }
        }
        let stamp_re = sample(n_stamps * n_freq);
        let stamp_im = sample(n_stamps * n_freq + 1)[1..].to_vec();
        let mut gathered_re = vec![0.0; n_freq];
        let mut gathered_im = vec![0.0; n_freq];
        let mut out = vec![0.0; n_stamps];
        contract_stamps_strided(
            n_freq,
            n_stamps,
            &cot_re,
            &cot_im,
            stride,
            probe,
            &stamp_re,
            &stamp_im,
            RealKernel::Scalar,
            &mut gathered_re,
            &mut gathered_im,
            &mut out,
        );
        let mut want = vec![0.0; n_stamps];
        for e in 0..n_stamps {
            let mut acc = 0.0;
            for k in 0..n_freq {
                acc += cot_re[k * stride + probe] * stamp_re[e * n_freq + k]
                    + cot_im[k * stride + probe] * stamp_im[e * n_freq + k];
            }
            want[e] = acc;
        }
        for e in 0..n_stamps {
            assert!((out[e] - want[e]).abs() <= 1e-13 * want[e].abs().max(1e-300));
        }
    }
}
