//! Lockstep real `f64` sparse-LU kernels (Scalar / AVX2 / AVX-512) and
//! zero-allocation dense partial-pivoting fallback for `zym-dae`.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::ops::Range;

use zym_core::SimdMode;
use zym_linalg::{SparseElimOp, SparseLuPlan};

/// 64-byte aligned `f64` scratch buffer that never reallocates once grown.
#[derive(Clone, Debug, Default)]
pub(crate) struct AlignedBuf {
    data: Vec<f64>,
    offset: usize,
    len: usize,
}

impl AlignedBuf {
    pub(crate) fn ensure(&mut self, len: usize) {
        if self.data.len() < len + 8 {
            self.data.resize(len + 8, 0.0);
        }
        let base = self.data.as_ptr() as usize;
        let misalign = base & 63;
        self.offset = if misalign == 0 {
            0
        } else {
            (64 - misalign) / 8
        };
        self.len = len;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f64] {
        &self.data[self.offset..self.offset + self.len]
    }

    #[inline]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data[self.offset..self.offset + self.len]
    }
}

/// Resolved real sparse-LU kernel backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealKernel {
    Scalar,
    Avx2,
    Avx512,
}

impl RealKernel {
    #[inline]
    pub(crate) fn from_mode(mode: SimdMode) -> Self {
        match mode {
            SimdMode::Off => Self::Scalar,
            SimdMode::Avx2 => {
                if SimdMode::Avx2.is_available() {
                    Self::Avx2
                } else {
                    Self::Scalar
                }
            }
            SimdMode::Avx512 => {
                if SimdMode::Avx512.is_available() {
                    Self::Avx512
                } else if SimdMode::Avx2.is_available() {
                    Self::Avx2
                } else {
                    Self::Scalar
                }
            }
            SimdMode::Auto => {
                if SimdMode::Avx512.is_available() {
                    Self::Avx512
                } else if SimdMode::Avx2.is_available() {
                    Self::Avx2
                } else {
                    Self::Scalar
                }
            }
        }
    }

    #[inline]
    pub(crate) fn width(self) -> usize {
        match self {
            RealKernel::Scalar => 1,
            RealKernel::Avx2 | RealKernel::Avx512 => 8,
        }
    }
}

/// Flat borrowed view of a compiled [`SparseLuPlan`] schedule.
pub(crate) struct RealSched<'a> {
    pub n: usize,
    pub pivot_slots: &'a [usize],
    pub pivot_ops: &'a [Range<usize>],
    pub ops: &'a [SparseElimOp],
    pub src_slots: &'a [usize],
    pub dst_slots: &'a [usize],
    pub u_off: &'a [u32],
    pub u_col: &'a [u32],
    pub u_slot: &'a [u32],
}

impl<'a> RealSched<'a> {
    pub(crate) fn new(
        plan: &'a SparseLuPlan,
        u_off: &'a [u32],
        u_col: &'a [u32],
        u_slot: &'a [u32],
        _l_off: &'a [u32],
        _l_op: &'a [u32],
    ) -> Self {
        Self {
            n: plan.n,
            pivot_slots: &plan.pivot_slots,
            pivot_ops: &plan.pivot_ops,
            ops: &plan.ops,
            src_slots: &plan.src_slots,
            dst_slots: &plan.dst_slots,
            u_off,
            u_col,
            u_slot,
        }
    }
}

/// Portable scalar factor + solve on `W = 1` (or per-lane `W` strided) data.
/// Returns a bitmask of lanes whose pivot vanished (`bad_mask`).
fn solve_scalar_strided(
    sched: &RealSched<'_>,
    vals: &mut [f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    inv: &mut [f64],
    w: usize,
) -> u32 {
    let n = sched.n;
    let mut bad = 0u32;
    for lane in 0..w {
        for (g, group) in sched.pivot_ops.iter().enumerate() {
            let ps = sched.pivot_slots[g];
            let piv = vals[ps * w + lane];
            let safe = if piv.is_finite() && piv.abs() >= 1e-300 {
                piv
            } else {
                bad |= 1u32 << lane;
                1.0
            };
            let r = 1.0 / safe;
            inv[g * w + lane] = r;
            for opidx in group.clone() {
                let op = &sched.ops[opidx];
                let fs = op.factor_slot;
                let factor = vals[fs * w + lane] * r;
                vals[fs * w + lane] = factor;
                for j in op.src_row_slots.start..op.src_row_slots.end {
                    let src = sched.src_slots[j];
                    let dst = sched.dst_slots[j];
                    vals[dst * w + lane] -= factor * vals[src * w + lane];
                }
                rhs[op.dst_row * w + lane] -= factor * rhs[op.pivot_row * w + lane];
            }
        }
        for i in (0..n).rev() {
            let mut acc = rhs[i * w + lane];
            for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                let c = sched.u_col[idx] as usize;
                let slot = sched.u_slot[idx] as usize;
                acc -= vals[slot * w + lane] * x_perm[c * w + lane];
            }
            x_perm[i * w + lane] = acc * inv[i * w + lane];
        }
    }
    bad
}

#[allow(dead_code)]
fn factor_scalar_strided(
    sched: &RealSched<'_>,
    vals: &mut [f64],
    inv: &mut [f64],
    w: usize,
) -> u32 {
    let mut bad = 0u32;
    for lane in 0..w {
        for (g, group) in sched.pivot_ops.iter().enumerate() {
            let ps = sched.pivot_slots[g];
            let piv = vals[ps * w + lane];
            let safe = if piv.is_finite() && piv.abs() >= 1e-300 {
                piv
            } else {
                bad |= 1u32 << lane;
                1.0
            };
            let r = 1.0 / safe;
            inv[g * w + lane] = r;
            for opidx in group.clone() {
                let op = &sched.ops[opidx];
                let fs = op.factor_slot;
                let factor = vals[fs * w + lane] * r;
                vals[fs * w + lane] = factor;
                for j in op.src_row_slots.start..op.src_row_slots.end {
                    let src = sched.src_slots[j];
                    let dst = sched.dst_slots[j];
                    vals[dst * w + lane] -= factor * vals[src * w + lane];
                }
            }
        }
    }
    bad
}

fn solve_factored_scalar_strided(
    sched: &RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    w: usize,
) {
    let n = sched.n;
    for lane in 0..w {
        for op in sched.ops {
            let factor = vals[op.factor_slot * w + lane];
            rhs[op.dst_row * w + lane] -= factor * rhs[op.pivot_row * w + lane];
        }
        for i in (0..n).rev() {
            let mut acc = rhs[i * w + lane];
            for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                let c = sched.u_col[idx] as usize;
                let slot = sched.u_slot[idx] as usize;
                acc -= vals[slot * w + lane] * x_perm[c * w + lane];
            }
            x_perm[i * w + lane] = acc * inv[i * w + lane];
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod simd_x86 {
    use super::RealSched;
    use std::arch::x86_64::*;

    trait SimdF64 {
        const W: usize;
        type Reg: Copy;
        unsafe fn splat(v: f64) -> Self::Reg;
        unsafe fn load(p: *const f64) -> Self::Reg;
        unsafe fn loadu(p: *const f64) -> Self::Reg;
        unsafe fn store(p: *mut f64, v: Self::Reg);
        unsafe fn storeu(p: *mut f64, v: Self::Reg);
        unsafe fn mul(a: Self::Reg, b: Self::Reg) -> Self::Reg;
        unsafe fn div(a: Self::Reg, b: Self::Reg) -> Self::Reg;
        unsafe fn fnmadd(a: Self::Reg, b: Self::Reg, c: Self::Reg) -> Self::Reg;
        unsafe fn abs(a: Self::Reg) -> Self::Reg;
        unsafe fn lt_bits(a: Self::Reg, b: Self::Reg) -> u32;
    }

    struct Avx2;
    impl SimdF64 for Avx2 {
        const W: usize = 8;
        type Reg = (__m256d, __m256d);
        #[inline(always)]
        unsafe fn splat(v: f64) -> Self::Reg {
            let x = _mm256_set1_pd(v);
            (x, x)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> Self::Reg {
            (_mm256_load_pd(p), _mm256_load_pd(p.add(4)))
        }
        #[inline(always)]
        unsafe fn loadu(p: *const f64) -> Self::Reg {
            (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)))
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: Self::Reg) {
            _mm256_store_pd(p, v.0);
            _mm256_store_pd(p.add(4), v.1);
        }
        #[inline(always)]
        unsafe fn storeu(p: *mut f64, v: Self::Reg) {
            _mm256_storeu_pd(p, v.0);
            _mm256_storeu_pd(p.add(4), v.1);
        }
        #[inline(always)]
        unsafe fn mul(a: Self::Reg, b: Self::Reg) -> Self::Reg {
            (_mm256_mul_pd(a.0, b.0), _mm256_mul_pd(a.1, b.1))
        }
        #[inline(always)]
        unsafe fn div(a: Self::Reg, b: Self::Reg) -> Self::Reg {
            (_mm256_div_pd(a.0, b.0), _mm256_div_pd(a.1, b.1))
        }
        #[inline(always)]
        unsafe fn fnmadd(a: Self::Reg, b: Self::Reg, c: Self::Reg) -> Self::Reg {
            (
                _mm256_fnmadd_pd(a.0, b.0, c.0),
                _mm256_fnmadd_pd(a.1, b.1, c.1),
            )
        }
        #[inline(always)]
        unsafe fn abs(a: Self::Reg) -> Self::Reg {
            let sign = _mm256_set1_pd(-0.0);
            (_mm256_andnot_pd(sign, a.0), _mm256_andnot_pd(sign, a.1))
        }
        #[inline(always)]
        unsafe fn lt_bits(a: Self::Reg, b: Self::Reg) -> u32 {
            // Invert `ge` so NaNs also register as bad.
            let ge0 = _mm256_cmp_pd(a.0, b.0, _CMP_GE_OQ);
            let ge1 = _mm256_cmp_pd(a.1, b.1, _CMP_GE_OQ);
            let m0 = _mm256_movemask_pd(ge0) as u32;
            let m1 = _mm256_movemask_pd(ge1) as u32;
            ((!m0) & 0xF) | (((!m1) & 0xF) << 4)
        }
    }

    struct Avx512;
    impl SimdF64 for Avx512 {
        const W: usize = 8;
        type Reg = __m512d;
        #[inline(always)]
        unsafe fn splat(v: f64) -> __m512d {
            _mm512_set1_pd(v)
        }
        #[inline(always)]
        unsafe fn load(p: *const f64) -> __m512d {
            _mm512_load_pd(p)
        }
        #[inline(always)]
        unsafe fn loadu(p: *const f64) -> __m512d {
            _mm512_loadu_pd(p)
        }
        #[inline(always)]
        unsafe fn store(p: *mut f64, v: __m512d) {
            _mm512_store_pd(p, v)
        }
        #[inline(always)]
        unsafe fn storeu(p: *mut f64, v: __m512d) {
            _mm512_storeu_pd(p, v)
        }
        #[inline(always)]
        unsafe fn mul(a: __m512d, b: __m512d) -> __m512d {
            _mm512_mul_pd(a, b)
        }
        #[inline(always)]
        unsafe fn div(a: __m512d, b: __m512d) -> __m512d {
            _mm512_div_pd(a, b)
        }
        #[inline(always)]
        unsafe fn fnmadd(a: __m512d, b: __m512d, c: __m512d) -> __m512d {
            _mm512_fnmadd_pd(a, b, c)
        }
        #[inline(always)]
        unsafe fn abs(a: __m512d) -> __m512d {
            let sign = _mm512_set1_pd(-0.0);
            _mm512_andnot_pd(sign, a)
        }
        #[inline(always)]
        unsafe fn lt_bits(a: __m512d, b: __m512d) -> u32 {
            let ge = _mm512_cmp_pd_mask(a, b, _CMP_GE_OQ) as u32;
            (!ge) & 0xFF
        }
    }

    macro_rules! define_solve {
        ($name:ident, $k:ty, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &RealSched<'_>,
                vals: &mut [f64],
                rhs: &mut [f64],
                x_perm: &mut [f64],
                inv: &mut [f64],
            ) -> u32 {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                let eps = <K>::splat(1e-300);
                let one = <K>::splat(1.0);
                let mut bad = 0u32;
                for (g, group) in sched.pivot_ops.iter().enumerate() {
                    let ps = sched.pivot_slots[g];
                    let mut piv = <K>::load(vals.as_ptr().add(ps * W));
                    let bits = <K>::lt_bits(<K>::abs(piv), eps) & ((1u32 << W) - 1);
                    if bits != 0 {
                        bad |= bits;
                        let mut lanes = [0.0f64; 8];
                        <K>::storeu(lanes.as_mut_ptr(), piv);
                        for (lane, value) in lanes.iter_mut().enumerate().take(W) {
                            if bits & (1 << lane) != 0 || !value.is_finite() {
                                *value = 1.0;
                            }
                        }
                        piv = <K>::loadu(lanes.as_ptr());
                    }
                    let recip = <K>::div(one, piv);
                    <K>::store(inv.as_mut_ptr().add(g * W), recip);
                    for opidx in group.clone() {
                        let op = &sched.ops[opidx];
                        let fs = op.factor_slot;
                        let factor = <K>::mul(<K>::load(vals.as_ptr().add(fs * W)), recip);
                        <K>::store(vals.as_mut_ptr().add(fs * W), factor);
                        for j in op.src_row_slots.start..op.src_row_slots.end {
                            let src = sched.src_slots[j];
                            let dst = sched.dst_slots[j];
                            let d = <K>::load(vals.as_ptr().add(dst * W));
                            <K>::store(
                                vals.as_mut_ptr().add(dst * W),
                                <K>::fnmadd(factor, <K>::load(vals.as_ptr().add(src * W)), d),
                            );
                        }
                        let pr = <K>::load(rhs.as_ptr().add(op.pivot_row * W));
                        let d = <K>::load(rhs.as_ptr().add(op.dst_row * W));
                        <K>::store(
                            rhs.as_mut_ptr().add(op.dst_row * W),
                            <K>::fnmadd(factor, pr, d),
                        );
                    }
                }
                for i in (0..n).rev() {
                    let mut acc = <K>::load(rhs.as_ptr().add(i * W));
                    for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        acc = <K>::fnmadd(
                            <K>::load(vals.as_ptr().add(slot * W)),
                            <K>::load(x_perm.as_ptr().add(c * W)),
                            acc,
                        );
                    }
                    let x = <K>::mul(acc, <K>::load(inv.as_ptr().add(i * W)));
                    <K>::store(x_perm.as_mut_ptr().add(i * W), x);
                }
                bad
            }
        };
    }

    define_solve!(solve_avx2, Avx2, "avx2,fma");
    define_solve!(solve_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_solve_factored {
        ($name:ident, $k:ty, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &RealSched<'_>,
                vals: &[f64],
                inv: &[f64],
                rhs: &mut [f64],
                x_perm: &mut [f64],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                for op in sched.ops {
                    let factor = <K>::load(vals.as_ptr().add(op.factor_slot * W));
                    let pr = <K>::load(rhs.as_ptr().add(op.pivot_row * W));
                    let d = <K>::load(rhs.as_ptr().add(op.dst_row * W));
                    <K>::store(
                        rhs.as_mut_ptr().add(op.dst_row * W),
                        <K>::fnmadd(factor, pr, d),
                    );
                }
                for i in (0..n).rev() {
                    let mut acc = <K>::load(rhs.as_ptr().add(i * W));
                    for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        acc = <K>::fnmadd(
                            <K>::load(vals.as_ptr().add(slot * W)),
                            <K>::load(x_perm.as_ptr().add(c * W)),
                            acc,
                        );
                    }
                    let x = <K>::mul(acc, <K>::load(inv.as_ptr().add(i * W)));
                    <K>::store(x_perm.as_mut_ptr().add(i * W), x);
                }
            }
        };
    }

    define_solve_factored!(solve_factored_avx2, Avx2, "avx2,fma");
    define_solve_factored!(solve_factored_avx512, Avx512, "avx512f,avx512dq,fma");
}

/// Lockstep factor + solve across `w` lanes (`w <= kernel.width()`).
/// Returns the bitmask of lanes whose pivot vanished.
pub(crate) fn solve_block(
    kernel: RealKernel,
    sched: &RealSched<'_>,
    vals: &mut [f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    inv: &mut [f64],
    w: usize,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    match kernel {
        RealKernel::Avx512 if w == 8 => unsafe {
            simd_x86::solve_avx512(sched, vals, rhs, x_perm, inv)
        },
        RealKernel::Avx2 if w == 8 => unsafe {
            simd_x86::solve_avx2(sched, vals, rhs, x_perm, inv)
        },
        _ => solve_scalar_strided(sched, vals, rhs, x_perm, inv, w),
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        solve_scalar_strided(sched, vals, rhs, x_perm, inv, w)
    }
}

/// Lockstep forward solve reusing an existing LU factorization.
#[allow(dead_code)]
pub(crate) fn solve_factored_block(
    kernel: RealKernel,
    sched: &RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    w: usize,
) {
    #[cfg(target_arch = "x86_64")]
    match kernel {
        RealKernel::Avx512 if w == 8 => unsafe {
            simd_x86::solve_factored_avx512(sched, vals, inv, rhs, x_perm);
            return;
        },
        RealKernel::Avx2 if w == 8 => unsafe {
            simd_x86::solve_factored_avx2(sched, vals, inv, rhs, x_perm);
            return;
        },
        _ => {}
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    solve_factored_scalar_strided(sched, vals, inv, rhs, x_perm, w);
}

// ---------------------------------------------------------------------------
// Zero-allocation scalar dense partial-pivoting LU fallback
// ---------------------------------------------------------------------------

/// Factors an `n x n` row-major dense matrix in-place with partial pivoting.
/// `ipiv` must have length `>= n`. Returns `false` if any pivot is zero.
pub(crate) fn dense_lu_factor(n: usize, mat: &mut [f64], ipiv: &mut [usize]) -> bool {
    for k in 0..n {
        let mut best_row = k;
        let mut best_val = mat[k * n + k].abs();
        for i in (k + 1)..n {
            let v = mat[i * n + k].abs();
            if v > best_val {
                best_val = v;
                best_row = i;
            }
        }
        if !best_val.is_finite() || best_val < 1e-300 {
            return false;
        }
        ipiv[k] = best_row;
        if best_row != k {
            for c in 0..n {
                mat.swap(k * n + c, best_row * n + c);
            }
        }
        let inv_piv = 1.0 / mat[k * n + k];
        for i in (k + 1)..n {
            let factor = mat[i * n + k] * inv_piv;
            mat[i * n + k] = factor;
            for c in (k + 1)..n {
                mat[i * n + c] -= factor * mat[k * n + c];
            }
        }
    }
    true
}

/// Solves `A x = b` using the dense factors from [`dense_lu_factor`].
/// `x` is initialized from `b` on entry and overwritten with the solution.
pub(crate) fn dense_lu_solve(n: usize, lu: &[f64], ipiv: &[usize], b: &[f64], x: &mut [f64]) {
    x[..n].copy_from_slice(&b[..n]);
    for k in 0..n {
        let p = ipiv[k];
        if p != k {
            x.swap(k, p);
        }
    }
    for i in 0..n {
        let mut sum = x[i];
        for j in 0..i {
            sum -= lu[i * n + j] * x[j];
        }
        x[i] = sum;
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= lu[i * n + j] * x[j];
        }
        x[i] = sum / lu[i * n + i];
    }
}

/// Solves `A^T x = b` using the dense factors from [`dense_lu_factor`].
pub(crate) fn dense_lu_solve_transpose(
    n: usize,
    lu: &[f64],
    ipiv: &[usize],
    b: &[f64],
    x: &mut [f64],
) {
    // A = P^T L U => A^T = U^T L^T P => U^T y = b, L^T z = y, x = P^T z
    x[..n].copy_from_slice(&b[..n]);
    for i in 0..n {
        let mut sum = x[i];
        for j in 0..i {
            sum -= lu[j * n + i] * x[j];
        }
        x[i] = sum / lu[i * n + i];
    }
    for i in (0..n).rev() {
        let mut sum = x[i];
        for j in (i + 1)..n {
            sum -= lu[j * n + i] * x[j];
        }
        x[i] = sum;
    }
    for k in (0..n).rev() {
        let p = ipiv[k];
        if p != k {
            x.swap(k, p);
        }
    }
}
