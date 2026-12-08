//! `W`-wide SIMD kernels for the reverse transient-adjoint pass.
//!
//! Every branch accumulator is lane-strided `[branch][W]`; the kernels below
//! update them with straight-line FMA loops and no scalar `for lane in 0..W`
//! code on the AVX2 / AVX-512 paths. All scratch lives in 64-byte-aligned TLS
//! buffers, so the aligned loads are safe and allocation-free.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use crate::dc_simd::RealKernel;

/// One parametric linear element, normalized to
/// `k * (lambda[r0] - lambda[r1]) * (x[c0] - x[c1])`.
///
/// A missing second row/column is stored as the plan's zero slot (index `n`),
/// so the same branchless formula covers two-terminal elements, VCCS, VCVS,
/// CCCS and CCVS.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LinKernel {
    pub r0: u32,
    pub r1: u32,
    pub c0: u32,
    pub c1: u32,
    pub k: f64,
}

/// One parametric reactive element: value is `x[va] - x[vb]`, adjoint pair is
/// `lambda[la] - lambda[lb]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReacKernel {
    pub la: u32,
    pub lb: u32,
    pub va: u32,
    pub vb: u32,
    /// Sign of the BDF branch sum in `grad -= A * dvalue/dp`.
    /// Capacitors are `+1`, inductors `-1` (the inductor branch equation
    /// carries `-L * di/dt`).
    pub bdf_sign: f64,
    /// Trapezoidal co-state slot. `u32::MAX` means "this kernel's own slot";
    /// mutual-inductance kernels point at the winding's self slot.
    pub mu_idx: u32,
    /// Mutual-inductance trapezoidal terms have no voltage history, so they
    /// contract with the node adjoint `lambda` instead of the `mu` co-state.
    pub trap_lambda: bool,
}

/// One static RHS parameter stamp: `acc += lambda[row]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RhsKernel {
    pub row: u32,
}

/// One nonlinear parameter partial: `grad[param] -= lambda[row] * f_sign * out`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NlKernel {
    pub row: u32,
    pub out_idx: u32,
    pub param: u32,
    pub f_sign: f64,
}

/// `M^T lambda` / `B^T D_M mu` scatter descriptor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MtKernel {
    pub la: u32,
    pub lb: u32,
    pub row_a: u32,
    pub row_b: u32,
    pub coef_sign: f64,
    /// Coefficient slot (`u32::MAX` = this kernel's own slot).
    pub coef_idx: u32,
    /// Trapezoidal co-state slot (`u32::MAX` = this kernel's own slot).
    pub mu_idx: u32,
}

/// Trapezoidal reactive co-state update descriptor.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MuKernel {
    pub la: u32,
    pub lb: u32,
    pub mu_sign: f64,
}

fn accum_lin_scalar(w: usize, branches: &[LinKernel], lambda: &[f64], x: &[f64], acc: &mut [f64]) {
    for (e, br) in branches.iter().enumerate() {
        let ebase = e * w;
        for lane in 0..w {
            let l = lambda[br.r0 as usize * w + lane] - lambda[br.r1 as usize * w + lane];
            let v = x[br.c0 as usize * w + lane] - x[br.c1 as usize * w + lane];
            acc[ebase + lane] += br.k * l * v;
        }
    }
}

fn accum_reac_bdf_scalar(
    w: usize,
    branches: &[ReacKernel],
    lambda: &[f64],
    x: &[f64],
    x_prev: &[f64],
    x_prev2: &[f64],
    a0: f64,
    a1: f64,
    a2: f64,
    acc: &mut [f64],
) {
    for (e, br) in branches.iter().enumerate() {
        let ebase = e * w;
        for lane in 0..w {
            let vn = x[br.va as usize * w + lane] - x[br.vb as usize * w + lane];
            let vp = x_prev[br.va as usize * w + lane] - x_prev[br.vb as usize * w + lane];
            let vp2 = x_prev2[br.va as usize * w + lane] - x_prev2[br.vb as usize * w + lane];
            let comb = a0 * vn + a1 * vp + a2 * vp2;
            let l = lambda[br.la as usize * w + lane] - lambda[br.lb as usize * w + lane];
            acc[ebase + lane] += br.bdf_sign * l * comb;
        }
    }
}

fn accum_reac_trap_scalar(
    w: usize,
    branches: &[ReacKernel],
    lambda: &[f64],
    mu: &[f64],
    x: &[f64],
    x_prev: &[f64],
    a0: f64,
    acc: &mut [f64],
) {
    for (e, br) in branches.iter().enumerate() {
        let ebase = e * w;
        for lane in 0..w {
            let d = (x[br.va as usize * w + lane] - x[br.vb as usize * w + lane])
                - (x_prev[br.va as usize * w + lane] - x_prev[br.vb as usize * w + lane]);
            if br.trap_lambda {
                let l = lambda[br.la as usize * w + lane] - lambda[br.lb as usize * w + lane];
                acc[ebase + lane] -= l * a0 * d;
            } else {
                let mi = if br.mu_idx == u32::MAX {
                    e
                } else {
                    br.mu_idx as usize
                };
                acc[ebase + lane] -= mu[mi * w + lane] * a0 * d;
            }
        }
    }
}

fn accum_rhs_scalar(w: usize, kernels: &[RhsKernel], lambda: &[f64], acc: &mut [f64]) {
    for (e, k) in kernels.iter().enumerate() {
        for lane in 0..w {
            acc[e * w + lane] += lambda[k.row as usize * w + lane];
        }
    }
}

fn accum_nl_scalar(w: usize, kernels: &[NlKernel], lambda: &[f64], outs: &[f64], grad: &mut [f64]) {
    for k in kernels {
        for lane in 0..w {
            grad[k.param as usize * w + lane] -=
                lambda[k.row as usize * w + lane] * k.f_sign * outs[k.out_idx as usize * w + lane];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accum_mt2_scalar(
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    lambda_a: &[f64],
    scale_a: f64,
    lambda_b: &[f64],
    scale_b: f64,
    rhs: &mut [f64],
) {
    for (e, k) in kernels.iter().enumerate() {
        for lane in 0..w {
            let l1 = lambda_a[k.la as usize * w + lane] - lambda_a[k.lb as usize * w + lane];
            let l2 = lambda_b[k.la as usize * w + lane] - lambda_b[k.lb as usize * w + lane];
            let ci = if k.coef_idx == u32::MAX {
                e
            } else {
                k.coef_idx as usize
            };
            let y = k.coef_sign * coefs[ci * w + lane] * (scale_a * l1 + scale_b * l2);
            rhs[k.row_a as usize * w + lane] += y;
            rhs[k.row_b as usize * w + lane] -= y;
        }
    }
}

fn accum_mt_scalar(
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    lambda: &[f64],
    scale: f64,
    rhs: &mut [f64],
) {
    for (e, k) in kernels.iter().enumerate() {
        for lane in 0..w {
            let l = lambda[k.la as usize * w + lane] - lambda[k.lb as usize * w + lane];
            let ci = if k.coef_idx == u32::MAX {
                e
            } else {
                k.coef_idx as usize
            };
            let y = scale * k.coef_sign * coefs[ci * w + lane] * l;
            rhs[k.row_a as usize * w + lane] += y;
            rhs[k.row_b as usize * w + lane] -= y;
        }
    }
}

fn accum_bt_scalar(
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    mu: &[f64],
    scale: f64,
    rhs: &mut [f64],
) {
    for (e, k) in kernels.iter().enumerate() {
        for lane in 0..w {
            let ci = if k.coef_idx == u32::MAX {
                e
            } else {
                k.coef_idx as usize
            };
            let mi = if k.mu_idx == u32::MAX {
                e
            } else {
                k.mu_idx as usize
            };
            let y = scale * coefs[ci * w + lane] * mu[mi * w + lane];
            rhs[k.row_a as usize * w + lane] += y;
            rhs[k.row_b as usize * w + lane] -= y;
        }
    }
}

fn accum_mu_scalar(
    w: usize,
    kernels: &[MuKernel],
    lambda: &[f64],
    mu_cur: &mut [f64],
    mu_next: &[f64],
) {
    for (e, k) in kernels.iter().enumerate() {
        let ebase = e * w;
        for lane in 0..w {
            let l = lambda[k.la as usize * w + lane] - lambda[k.lb as usize * w + lane];
            mu_cur[ebase + lane] = k.mu_sign * l - mu_next[ebase + lane];
        }
    }
}

// rustc rejects `#[inline(always)]` on `#[target_feature]` functions, so the
// individual kernels use `#[inline]`. `accum_all` calls them from the same
// target-feature context, so the four gradient reductions stay inside one
// vectorized body with no cross-target-feature call boundary.
#[cfg(target_arch = "x86_64")]
macro_rules! define_isa {
    ($mod_name:ident, $feat:literal, $w:expr, $load:ident, $store:ident, $splat:ident,
     $add:ident, $sub:ident, $mul:ident, $fmadd:ident, $fnmadd:ident) => {
        mod $mod_name {
            use super::*;
            use std::arch::x86_64::*;

            const W: usize = $w;

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_lin(
                branches: &[LinKernel],
                lambda: &[f64],
                x: &[f64],
                acc: &mut [f64],
            ) {
                for (e, br) in branches.iter().enumerate() {
                    let l = $sub(
                        $load(lambda.as_ptr().add(br.r0 as usize * W)),
                        $load(lambda.as_ptr().add(br.r1 as usize * W)),
                    );
                    let v = $sub(
                        $load(x.as_ptr().add(br.c0 as usize * W)),
                        $load(x.as_ptr().add(br.c1 as usize * W)),
                    );
                    let a = $load(acc.as_ptr().add(e * W));
                    let p = $mul(l, v);
                    let p = if br.k == 1.0 {
                        p
                    } else {
                        $mul(p, $splat(br.k))
                    };
                    $store(acc.as_mut_ptr().add(e * W), $fmadd($splat(1.0), p, a));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_reac_bdf(
                branches: &[ReacKernel],
                lambda: &[f64],
                x: &[f64],
                x_prev: &[f64],
                x_prev2: &[f64],
                a0: f64,
                a1: f64,
                a2: f64,
                acc: &mut [f64],
            ) {
                let v0 = $splat(a0);
                let v1 = $splat(a1);
                let v2 = $splat(a2);
                for (e, br) in branches.iter().enumerate() {
                    let va = br.va as usize * W;
                    let vb = br.vb as usize * W;
                    let vn = $sub($load(x.as_ptr().add(va)), $load(x.as_ptr().add(vb)));
                    let vp = $sub(
                        $load(x_prev.as_ptr().add(va)),
                        $load(x_prev.as_ptr().add(vb)),
                    );
                    let vp2 = $sub(
                        $load(x_prev2.as_ptr().add(va)),
                        $load(x_prev2.as_ptr().add(vb)),
                    );
                    let comb = $fmadd(v2, vp2, $fmadd(v1, vp, $mul(v0, vn)));
                    let l = $sub(
                        $load(lambda.as_ptr().add(br.la as usize * W)),
                        $load(lambda.as_ptr().add(br.lb as usize * W)),
                    );
                    let p = $mul(l, comb);
                    let p = if br.bdf_sign == 1.0 {
                        p
                    } else {
                        $mul(p, $splat(br.bdf_sign))
                    };
                    let a = $load(acc.as_ptr().add(e * W));
                    $store(acc.as_mut_ptr().add(e * W), $add(a, p));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_reac_trap(
                branches: &[ReacKernel],
                lambda: &[f64],
                mu: &[f64],
                x: &[f64],
                x_prev: &[f64],
                a0: f64,
                acc: &mut [f64],
            ) {
                let _ = lambda;
                let v0 = $splat(a0);
                for (e, br) in branches.iter().enumerate() {
                    let va = br.va as usize * W;
                    let vb = br.vb as usize * W;
                    let vn = $sub($load(x.as_ptr().add(va)), $load(x.as_ptr().add(vb)));
                    let vp = $sub(
                        $load(x_prev.as_ptr().add(va)),
                        $load(x_prev.as_ptr().add(vb)),
                    );
                    let d = $sub(vn, vp);
                    let a = $load(acc.as_ptr().add(e * W));
                    if br.trap_lambda {
                        let l = $sub(
                            $load(lambda.as_ptr().add(br.la as usize * W)),
                            $load(lambda.as_ptr().add(br.lb as usize * W)),
                        );
                        $store(acc.as_mut_ptr().add(e * W), $fnmadd(v0, $mul(l, d), a));
                    } else {
                        let mi = if br.mu_idx == u32::MAX {
                            e
                        } else {
                            br.mu_idx as usize
                        };
                        let m = $load(mu.as_ptr().add(mi * W));
                        $store(acc.as_mut_ptr().add(e * W), $fnmadd(v0, $mul(m, d), a));
                    }
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_rhs(kernels: &[RhsKernel], lambda: &[f64], acc: &mut [f64]) {
                for (e, k) in kernels.iter().enumerate() {
                    let a = $load(acc.as_ptr().add(e * W));
                    let l = $load(lambda.as_ptr().add(k.row as usize * W));
                    $store(acc.as_mut_ptr().add(e * W), $add(a, l));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_nl(
                kernels: &[NlKernel],
                lambda: &[f64],
                outs: &[f64],
                grad: &mut [f64],
            ) {
                for k in kernels {
                    let prod = $mul(
                        $load(outs.as_ptr().add(k.out_idx as usize * W)),
                        $splat(k.f_sign),
                    );
                    let g = $load(grad.as_ptr().add(k.param as usize * W));
                    let l = $load(lambda.as_ptr().add(k.row as usize * W));
                    $store(
                        grad.as_mut_ptr().add(k.param as usize * W),
                        $fnmadd(l, prod, g),
                    );
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_mt(
                kernels: &[MtKernel],
                coefs: &[f64],
                lambda: &[f64],
                scale: f64,
                rhs: &mut [f64],
            ) {
                let s = $splat(scale);
                for (e, k) in kernels.iter().enumerate() {
                    let l = $sub(
                        $load(lambda.as_ptr().add(k.la as usize * W)),
                        $load(lambda.as_ptr().add(k.lb as usize * W)),
                    );
                    let ci = if k.coef_idx == u32::MAX {
                        e
                    } else {
                        k.coef_idx as usize
                    };
                    let c = $load(coefs.as_ptr().add(ci * W));
                    let y = $mul($mul(c, l), $mul(s, $splat(k.coef_sign)));
                    let a = $load(rhs.as_ptr().add(k.row_a as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_a as usize * W), $add(a, y));
                    let b = $load(rhs.as_ptr().add(k.row_b as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_b as usize * W), $sub(b, y));
                }
            }

            /// Fused BDF-2 two-lagrange `M^T (scale_a*lam_a + scale_b*lam_b)`.
            #[allow(clippy::too_many_arguments)]
            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_mt2(
                kernels: &[MtKernel],
                coefs: &[f64],
                lambda_a: &[f64],
                scale_a: f64,
                lambda_b: &[f64],
                scale_b: f64,
                rhs: &mut [f64],
            ) {
                let sa = $splat(scale_a);
                let sb = $splat(scale_b);
                for (e, k) in kernels.iter().enumerate() {
                    let la = k.la as usize * W;
                    let lb = k.lb as usize * W;
                    let l1 = $sub(
                        $load(lambda_a.as_ptr().add(la)),
                        $load(lambda_a.as_ptr().add(lb)),
                    );
                    let l2 = $sub(
                        $load(lambda_b.as_ptr().add(la)),
                        $load(lambda_b.as_ptr().add(lb)),
                    );
                    let ci = if k.coef_idx == u32::MAX {
                        e
                    } else {
                        k.coef_idx as usize
                    };
                    let c = $load(coefs.as_ptr().add(ci * W));
                    let comb = $add($mul(l1, sa), $mul(l2, sb));
                    let y = $mul($mul(c, comb), $splat(k.coef_sign));
                    let a = $load(rhs.as_ptr().add(k.row_a as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_a as usize * W), $add(a, y));
                    let b = $load(rhs.as_ptr().add(k.row_b as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_b as usize * W), $sub(b, y));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_bt(
                kernels: &[MtKernel],
                coefs: &[f64],
                mu: &[f64],
                scale: f64,
                rhs: &mut [f64],
            ) {
                let s = $splat(scale);
                for (e, k) in kernels.iter().enumerate() {
                    let ci = if k.coef_idx == u32::MAX {
                        e
                    } else {
                        k.coef_idx as usize
                    };
                    let mi = if k.mu_idx == u32::MAX {
                        e
                    } else {
                        k.mu_idx as usize
                    };
                    let c = $load(coefs.as_ptr().add(ci * W));
                    let m = $load(mu.as_ptr().add(mi * W));
                    let y = $mul($mul(c, m), s);
                    let a = $load(rhs.as_ptr().add(k.row_a as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_a as usize * W), $add(a, y));
                    let b = $load(rhs.as_ptr().add(k.row_b as usize * W));
                    $store(rhs.as_mut_ptr().add(k.row_b as usize * W), $sub(b, y));
                }
            }

            #[inline]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_mu(
                kernels: &[MuKernel],
                lambda: &[f64],
                mu_cur: &mut [f64],
                mu_next: &[f64],
            ) {
                for (e, k) in kernels.iter().enumerate() {
                    let l = $sub(
                        $load(lambda.as_ptr().add(k.la as usize * W)),
                        $load(lambda.as_ptr().add(k.lb as usize * W)),
                    );
                    let m = $load(mu_next.as_ptr().add(e * W));
                    let cur = $sub($mul($splat(k.mu_sign), l), m);
                    $store(mu_cur.as_mut_ptr().add(e * W), cur);
                }
            }

            /// One fused per-step call for all four gradient accumulators.
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn accum_all(
                lin: &[LinKernel],
                lambda: &[f64],
                x: &[f64],
                lin_acc: &mut [f64],
                reac: &[ReacKernel],
                mu: &[f64],
                x_prev: &[f64],
                x_prev2: &[f64],
                a0: f64,
                a1: f64,
                a2: f64,
                trap: bool,
                reac_acc: &mut [f64],
                rhs: &[RhsKernel],
                rhs_acc: &mut [f64],
                nl: &[NlKernel],
                adj_outs: &[f64],
                grad: &mut [f64],
            ) {
                if trap {
                    accum_reac_trap(reac, lambda, mu, x, x_prev, a0, reac_acc);
                } else {
                    accum_reac_bdf(reac, lambda, x, x_prev, x_prev2, a0, a1, a2, reac_acc);
                }
                accum_lin(lin, lambda, x, lin_acc);
                accum_rhs(rhs, lambda, rhs_acc);
                accum_nl(nl, lambda, adj_outs, grad);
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
    _mm256_fnmadd_pd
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
    _mm512_fnmadd_pd
);

pub(crate) fn accum_lin(
    kernel: RealKernel,
    w: usize,
    branches: &[LinKernel],
    lambda: &[f64],
    x: &[f64],
    acc: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_lin_scalar(w, branches, lambda, x, acc),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_lin(branches, lambda, x, acc) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_lin(branches, lambda, x, acc) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

pub(crate) fn accum_rhs(
    kernel: RealKernel,
    w: usize,
    kernels: &[RhsKernel],
    lambda: &[f64],
    acc: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_rhs_scalar(w, kernels, lambda, acc),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_rhs(kernels, lambda, acc) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_rhs(kernels, lambda, acc) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

pub(crate) fn accum_nl(
    kernel: RealKernel,
    w: usize,
    kernels: &[NlKernel],
    lambda: &[f64],
    outs: &[f64],
    grad: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_nl_scalar(w, kernels, lambda, outs, grad),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_nl(kernels, lambda, outs, grad) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_nl(kernels, lambda, outs, grad) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

pub(crate) fn accum_mt(
    kernel: RealKernel,
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    lambda: &[f64],
    scale: f64,
    rhs: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_mt_scalar(w, kernels, coefs, lambda, scale, rhs),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_mt(kernels, coefs, lambda, scale, rhs) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_mt(kernels, coefs, lambda, scale, rhs) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_mt2(
    kernel: RealKernel,
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    lambda_a: &[f64],
    scale_a: f64,
    lambda_b: &[f64],
    scale_b: f64,
    rhs: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => {
            accum_mt2_scalar(w, kernels, coefs, lambda_a, scale_a, lambda_b, scale_b, rhs)
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe {
            avx2::accum_mt2(kernels, coefs, lambda_a, scale_a, lambda_b, scale_b, rhs)
        },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe {
            avx512::accum_mt2(kernels, coefs, lambda_a, scale_a, lambda_b, scale_b, rhs)
        },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

pub(crate) fn accum_bt(
    kernel: RealKernel,
    w: usize,
    kernels: &[MtKernel],
    coefs: &[f64],
    mu: &[f64],
    scale: f64,
    rhs: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => accum_bt_scalar(w, kernels, coefs, mu, scale, rhs),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_bt(kernels, coefs, mu, scale, rhs) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_bt(kernels, coefs, mu, scale, rhs) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

pub(crate) fn accum_mu(
    kernel: RealKernel,
    w: usize,
    kernels: &[MuKernel],
    lambda: &[f64],
    mu_cur: &mut [f64],
    mu_next: &[f64],
) {
    match kernel {
        RealKernel::Scalar => accum_mu_scalar(w, kernels, lambda, mu_cur, mu_next),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { avx2::accum_mu(kernels, lambda, mu_cur, mu_next) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { avx512::accum_mu(kernels, lambda, mu_cur, mu_next) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}

/// One fused per-step accumulation call (scalar/SIMD dispatch).
#[allow(clippy::too_many_arguments)]
pub(crate) fn accum_all(
    kernel: RealKernel,
    w: usize,
    lin: &[LinKernel],
    lambda: &[f64],
    x: &[f64],
    lin_acc: &mut [f64],
    reac: &[ReacKernel],
    mu: &[f64],
    x_prev: &[f64],
    x_prev2: &[f64],
    a0: f64,
    a1: f64,
    a2: f64,
    trap: bool,
    reac_acc: &mut [f64],
    rhs: &[RhsKernel],
    rhs_acc: &mut [f64],
    nl: &[NlKernel],
    adj_outs: &[f64],
    grad: &mut [f64],
) {
    match kernel {
        RealKernel::Scalar => {
            if trap {
                accum_reac_trap_scalar(w, reac, lambda, mu, x, x_prev, a0, reac_acc);
            } else {
                accum_reac_bdf_scalar(w, reac, lambda, x, x_prev, x_prev2, a0, a1, a2, reac_acc);
            }
            accum_lin_scalar(w, lin, lambda, x, lin_acc);
            accum_rhs_scalar(w, rhs, lambda, rhs_acc);
            accum_nl_scalar(w, nl, lambda, adj_outs, grad);
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe {
            avx2::accum_all(
                lin, lambda, x, lin_acc, reac, mu, x_prev, x_prev2, a0, a1, a2, trap, reac_acc,
                rhs, rhs_acc, nl, adj_outs, grad,
            )
        },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe {
            avx512::accum_all(
                lin, lambda, x, lin_acc, reac, mu, x_prev, x_prev2, a0, a1, a2, trap, reac_acc,
                rhs, rhs_acc, nl, adj_outs, grad,
            )
        },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD only on x86_64"),
    }
}
