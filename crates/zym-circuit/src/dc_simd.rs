//! Real `f64` lockstep sparse-LU kernels for the compiled nonlinear DC engine.
//!
//! The static [`crate::SparseLuPlan`](zym_linalg::SparseLuPlan) schedule is
//! replayed on `W` independent DC cases at once in structure-of-arrays form:
//! AVX-512 packs `W = 8`, AVX2 packs `W = 4`, and every other target uses the
//! portable scalar path in `dc_nonlinear.rs`.
//!
//! Compared with the complex AC kernel this one is leaner: values are plain
//! `[f64; W]` (1x memory instead of 2x), each elimination multiply-add is one
//! FMA, and the pivot reciprocal is hoisted once per pivot row and reused by
//! every elimination op and by back-substitution.
//!
//! A cold zero-pivot guard replaces a dangerous pivot with `1.0` for the
//! affected lane and reports it through a bit mask; the caller reruns exactly
//! those lanes through the scalar continuation fallback.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::ops::Range;

/// Static view of the compiled real DC elimination schedule.
pub(crate) struct RealSched<'a> {
    pub n: usize,
    pub pivot_slots: &'a [usize],
    pub pivot_ops: &'a [Range<usize>],
    pub ops: &'a [zym_linalg::SparseElimOp],
    pub src_slots: &'a [usize],
    pub dst_slots: &'a [usize],
    pub u_off: &'a [u32],
    pub u_col: &'a [u32],
    pub u_slot: &'a [u32],
    /// Elimination ops grouped by destination row, for the `L^T` transpose
    /// substitution (`l_op[l_off[i]..l_off[i + 1]]` all have `dst_row == i`).
    pub l_off: &'a [u32],
    pub l_op: &'a [u32],
    pub row_perm: &'a [usize],
    pub col_perm: &'a [usize],
}

/// Groups the elimination ops by destination row (CSV). The resulting arrays
/// drive the `L^T` half of [`lu_solve_transpose_block`].
pub(crate) fn build_l_groups(plan: &zym_linalg::SparseLuPlan) -> (Vec<u32>, Vec<u32>) {
    let n = plan.n;
    let mut off = vec![0u32; n + 1];
    for op in &plan.ops {
        off[op.dst_row + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut cursor = off.clone();
    let mut l_op = vec![0u32; plan.ops.len()];
    for (index, op) in plan.ops.iter().enumerate() {
        let position = cursor[op.dst_row] as usize;
        l_op[position] = index as u32;
        cursor[op.dst_row] += 1;
    }
    (off, l_op)
}

/// Resolved real-LU backend for one batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RealKernel {
    Scalar,
    Avx2,
    Avx512,
}

impl RealKernel {
    #[inline]
    pub(crate) fn width(self) -> usize {
        match self {
            RealKernel::Scalar => 1,
            RealKernel::Avx2 => 4,
            RealKernel::Avx512 => 8,
        }
    }
}

/// One fused Jacobian stamp: `vals[slot] += (-1)^negate * outs[out_idx]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JacStamp {
    pub out_idx: u32,
    pub slot: u32,
    pub negate: bool,
}

/// One nonlinear current injection: `r[row] += (-1)^negate * outs[out_idx]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CurrentStamp {
    pub row: u32,
    pub out_idx: u32,
    pub negate: bool,
}

/// Portable scalar replay. `vals` is slot-major (`slot * 1`), `rhs` and
/// `x_perm` are `n` long. Returns `false` when a pivot is numerically zero.
pub(crate) fn solve_scalar(
    sched: &RealSched<'_>,
    vals: &mut [f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    inv: &mut [f64],
) -> bool {
    let n = sched.n;
    let mut ok = true;
    for (g, group) in sched.pivot_ops.iter().enumerate() {
        let ps = sched.pivot_slots[g];
        let piv = vals[ps];
        let safe = if piv.is_finite() && piv.abs() >= 1e-300 {
            piv
        } else {
            ok = false;
            1.0
        };
        inv[g] = 1.0 / safe;
        for opidx in group.clone() {
            let op = &sched.ops[opidx];
            let factor = vals[op.factor_slot] * inv[g];
            vals[op.factor_slot] = factor;
            for j in op.src_row_slots.start..op.src_row_slots.end {
                let src = sched.src_slots[j];
                let dst = sched.dst_slots[j];
                vals[dst] -= factor * vals[src];
            }
            rhs[op.dst_row] -= factor * rhs[op.pivot_row];
        }
    }
    for i in (0..n).rev() {
        let mut acc = rhs[i];
        for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
            let c = sched.u_col[idx] as usize;
            let slot = sched.u_slot[idx] as usize;
            acc -= vals[slot] * x_perm[c];
        }
        x_perm[i] = acc * inv[i];
    }
    ok
}

/// Portable scalar factorisation-only replay (no right-hand side).
///
/// Leaves `L` factors in the elimination slots, `U` in the original upper
/// slots and the pivot reciprocals in `inv`, exactly like the full solve.
/// Returns `false` when a pivot is numerically zero.
pub(crate) fn factor_scalar(sched: &RealSched<'_>, vals: &mut [f64], inv: &mut [f64]) -> bool {
    let mut ok = true;
    for (g, group) in sched.pivot_ops.iter().enumerate() {
        let piv = vals[sched.pivot_slots[g]];
        let safe = if piv.is_finite() && piv.abs() >= 1e-300 {
            piv
        } else {
            ok = false;
            1.0
        };
        inv[g] = 1.0 / safe;
        for opidx in group.clone() {
            let op = &sched.ops[opidx];
            let factor = vals[op.factor_slot] * inv[g];
            vals[op.factor_slot] = factor;
            for j in op.src_row_slots.start..op.src_row_slots.end {
                let src = sched.src_slots[j];
                let dst = sched.dst_slots[j];
                vals[dst] -= factor * vals[src];
            }
        }
    }
    ok
}

/// Portable scalar `J^T lambda = rhs` on an existing factorisation.
///
/// `rhs` is in the original row order; `out` receives `lambda` in the original
/// row order. `tmp` is `w`-strided working storage of at least `n * w` values.
/// `w` is normally `1` for the scalar kernel.
///
/// Derivation: with `A_perm = P A Q = L U`, `A^T lambda = rhs` becomes
/// `A_perm^T (P lambda) = Q^T rhs`; a forward substitution on `U^T`, a backward
/// substitution on `L^T`, then `lambda[row_perm[k]] = y[k]` recovers the answer.
pub(crate) fn lu_solve_transpose_scalar(
    sched: &RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    tmp: &mut [f64],
    w: usize,
) {
    let n = sched.n;
    for k in 0..n {
        let src = sched.col_perm[k] * w;
        let dst = k * w;
        tmp[dst..dst + w].copy_from_slice(&rhs[src..src + w]);
    }
    transpose_core_scalar(sched, vals, inv, tmp, w);
    for k in 0..n {
        let src = k * w;
        let dst = sched.row_perm[k] * w;
        out[dst..dst + w].copy_from_slice(&tmp[src..src + w]);
    }
}

fn transpose_core_scalar(
    sched: &RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    tmp: &mut [f64],
    w: usize,
) {
    let n = sched.n;
    // Forward substitution on U^T.
    for k in 0..n {
        let base = k * w;
        for lane in 0..w {
            let z = tmp[base + lane] * inv[k * w + lane];
            tmp[base + lane] = z;
            for idx in sched.u_off[k] as usize..sched.u_off[k + 1] as usize {
                let c = sched.u_col[idx] as usize;
                let slot = sched.u_slot[idx] as usize;
                tmp[c * w + lane] -= vals[slot * w + lane] * z;
            }
        }
    }
    // Backward substitution on L^T.
    for i in (0..n).rev() {
        let base = i * w;
        for lane in 0..w {
            let y = tmp[base + lane];
            for idx in sched.l_off[i] as usize..sched.l_off[i + 1] as usize {
                let op = &sched.ops[sched.l_op[idx] as usize];
                let slot = op.factor_slot;
                tmp[op.pivot_row * w + lane] -= vals[slot * w + lane] * y;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    trait RealVec: Copy {
        const W: usize;
        type V: Copy;
        unsafe fn load(p: *const f64) -> Self::V;
        unsafe fn loadu(p: *const f64) -> Self::V;
        unsafe fn store(p: *mut f64, v: Self::V);
        unsafe fn splat(x: f64) -> Self::V;
        unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn fmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
        unsafe fn fnmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn abs(a: Self::V) -> Self::V;
        /// Bit mask of lanes where `a < b`.
        unsafe fn lt_bits(a: Self::V, b: Self::V) -> u32;
        unsafe fn storeu(p: *mut f64, v: Self::V);
    }

    #[derive(Clone, Copy)]
    struct Avx2;
    impl RealVec for Avx2 {
        const W: usize = 4;
        type V = __m256d;

        #[target_feature(enable = "avx2,fma")]
        unsafe fn load(p: *const f64) -> Self::V {
            _mm256_load_pd(p)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn loadu(p: *const f64) -> Self::V {
            _mm256_loadu_pd(p)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn store(p: *mut f64, v: Self::V) {
            _mm256_store_pd(p, v)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn splat(x: f64) -> Self::V {
            _mm256_set1_pd(x)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
            _mm256_add_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
            _mm256_sub_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
            _mm256_mul_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm256_fmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn fnmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm256_fnmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V {
            _mm256_div_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn abs(a: Self::V) -> Self::V {
            _mm256_andnot_pd(_mm256_set1_pd(-0.0), a)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn lt_bits(a: Self::V, b: Self::V) -> u32 {
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(a, b)) as u32
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn storeu(p: *mut f64, v: Self::V) {
            _mm256_storeu_pd(p, v)
        }
    }

    #[derive(Clone, Copy)]
    struct Avx512;
    impl RealVec for Avx512 {
        const W: usize = 8;
        type V = __m512d;

        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn load(p: *const f64) -> Self::V {
            _mm512_load_pd(p)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn loadu(p: *const f64) -> Self::V {
            _mm512_loadu_pd(p)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn store(p: *mut f64, v: Self::V) {
            _mm512_store_pd(p, v)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn splat(x: f64) -> Self::V {
            _mm512_set1_pd(x)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn add(a: Self::V, b: Self::V) -> Self::V {
            _mm512_add_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn sub(a: Self::V, b: Self::V) -> Self::V {
            _mm512_sub_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn mul(a: Self::V, b: Self::V) -> Self::V {
            _mm512_mul_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn fmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm512_fmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn fnmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm512_fnmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V {
            _mm512_div_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn abs(a: Self::V) -> Self::V {
            _mm512_andnot_pd(_mm512_set1_pd(-0.0), a)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn lt_bits(a: Self::V, b: Self::V) -> u32 {
            _mm512_cmp_pd_mask::<_CMP_LT_OQ>(a, b) as u32
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn storeu(p: *mut f64, v: Self::V) {
            _mm512_storeu_pd(p, v)
        }
    }

    macro_rules! define_real_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Solves `W` cases in lockstep and returns the lane mask whose
            /// pivot was numerically zero (the caller reruns those lanes).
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
                let mut bad: u32 = 0;

                for (g, group) in sched.pivot_ops.iter().enumerate() {
                    let ps = sched.pivot_slots[g];
                    let mut piv = <K>::load(vals.as_ptr().add(ps * W));
                    let bits = <K>::lt_bits(<K>::abs(piv), eps) & ((1u32 << W) - 1);
                    if bits != 0 {
                        bad |= bits;
                        // Cold lane repair: neutralize dangerous pivots. The
                        // lane is reported and recomputed by the fallback.
                        let mut lanes = [0.0f64; 8];
                        <K>::storeu(lanes.as_mut_ptr(), piv);
                        for (lane, value) in lanes.iter_mut().enumerate().take(W) {
                            if bits & (1 << lane) != 0 {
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

    define_real_kernel!(solve_avx2, Avx2, "avx2,fma");
    define_real_kernel!(solve_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_factor_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Factorisation-only replay of `W` cases (no right-hand side).
            /// Returns the lane mask whose pivot was numerically zero.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &RealSched<'_>,
                vals: &mut [f64],
                inv: &mut [f64],
            ) -> u32 {
                type K = $k;
                const W: usize = <$k>::W;
                let eps = <K>::splat(1e-300);
                let one = <K>::splat(1.0);
                let mut bad: u32 = 0;
                for (g, group) in sched.pivot_ops.iter().enumerate() {
                    let ps = sched.pivot_slots[g];
                    let mut piv = <K>::load(vals.as_ptr().add(ps * W));
                    let bits = <K>::lt_bits(<K>::abs(piv), eps) & ((1u32 << W) - 1);
                    if bits != 0 {
                        bad |= bits;
                        let mut lanes = [0.0f64; 8];
                        <K>::storeu(lanes.as_mut_ptr(), piv);
                        for (lane, value) in lanes.iter_mut().enumerate().take(W) {
                            if bits & (1 << lane) != 0 {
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
                    }
                }
                bad
            }
        };
    }

    define_factor_kernel!(factor_avx2, Avx2, "avx2,fma");
    define_factor_kernel!(factor_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_transpose_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// `W`-wide lockstep `J^T lambda = rhs` on an existing
            /// factorisation. `rhs` and `out` are in the original row order;
            /// `tmp` must hold at least `n * W` values.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &RealSched<'_>,
                vals: &[f64],
                inv: &[f64],
                rhs: &[f64],
                out: &mut [f64],
                tmp: &mut [f64],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                for k in 0..n {
                    let src = sched.col_perm[k] * W;
                    let dst = k * W;
                    let v = <K>::load(rhs.as_ptr().add(src));
                    <K>::store(tmp.as_mut_ptr().add(dst), v);
                }
                // Forward substitution on U^T.
                for k in 0..n {
                    let base = k * W;
                    let a = <K>::load(tmp.as_ptr().add(base));
                    let ir = <K>::load(inv.as_ptr().add(base));
                    let z = <K>::mul(a, ir);
                    <K>::store(tmp.as_mut_ptr().add(base), z);
                    for idx in sched.u_off[k] as usize..sched.u_off[k + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        let u = <K>::load(vals.as_ptr().add(slot * W));
                        let d = <K>::load(tmp.as_ptr().add(c * W));
                        <K>::store(tmp.as_mut_ptr().add(c * W), <K>::fnmadd(u, z, d));
                    }
                }
                // Backward substitution on L^T.
                for i in (0..n).rev() {
                    let base = i * W;
                    let y = <K>::load(tmp.as_ptr().add(base));
                    for idx in sched.l_off[i] as usize..sched.l_off[i + 1] as usize {
                        let op = &sched.ops[sched.l_op[idx] as usize];
                        let l = <K>::load(vals.as_ptr().add(op.factor_slot * W));
                        let value = <K>::mul(l, y);
                        let d = <K>::load(tmp.as_ptr().add(op.pivot_row * W));
                        <K>::store(tmp.as_mut_ptr().add(op.pivot_row * W), <K>::sub(d, value));
                    }
                }
                for k in 0..n {
                    let src = k * W;
                    let dst = sched.row_perm[k] * W;
                    let v = <K>::load(tmp.as_ptr().add(src));
                    <K>::store(out.as_mut_ptr().add(dst), v);
                }
            }
        };
    }

    define_transpose_kernel!(transpose_avx2, Avx2, "avx2,fma");
    define_transpose_kernel!(transpose_avx512, Avx512, "avx512f,avx512dq,fma");

    // ------------------------------------------------------------------
    // Vector assembly helpers (Jacobian + residual + RHS permutation)
    // ------------------------------------------------------------------

    trait VecOps: RealVec {
        unsafe fn axpy(dst: &mut [f64], src: &[f64], scale: f64);
    }

    macro_rules! impl_vec_ops {
        ($k:ty, $feat:literal) => {
            impl VecOps for $k {
                #[target_feature(enable = $feat)]
                unsafe fn axpy(dst: &mut [f64], src: &[f64], scale: f64) {
                    const W: usize = <$k>::W;
                    let s = <$k>::splat(scale);
                    let mut i = 0;
                    while i + W <= dst.len() && i + W <= src.len() {
                        let d = <$k>::load(dst.as_ptr().add(i));
                        let v = <$k>::fmadd(<$k>::load(src.as_ptr().add(i)), s, d);
                        <$k>::store(dst.as_mut_ptr().add(i), v);
                        i += W;
                    }
                    while i < dst.len() && i < src.len() {
                        dst[i] += src[i] * scale;
                        i += 1;
                    }
                }
            }
        };
    }

    impl_vec_ops!(Avx2, "avx2,fma");
    impl_vec_ops!(Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_assembly {
        ($stamp:ident, $residual:ident, $permute:ident, $k:ty, $feat:literal) => {
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $stamp(
                stamps: &[JacStamp],
                outs: &[f64],
                vals: &mut [f64],
                w: usize,
            ) {
                const W: usize = <$k>::W;
                for st in stamps {
                    let o = st.out_idx as usize * W;
                    let s = st.slot as usize * W;
                    let g = &outs[o..o + W];
                    let v = &mut vals[s..s + W];
                    if st.negate {
                        <$k>::axpy(v, g, -1.0);
                    } else {
                        <$k>::axpy(v, g, 1.0);
                    }
                }
                let _ = w;
            }

            /// `r[row] += coeff * x[col]` for every linear stamp, followed by
            /// the nonlinear current and `gmin` contributions.
            #[allow(clippy::too_many_arguments)]
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $residual(
                linear: &[(u32, u32, u32)], // row, col, coefficient offset
                coeff: &[f64],
                x: &[f64],
                r: &mut [f64],
                currents: &[CurrentStamp],
                outs: &[f64],
                gmin: f64,
                gmin_nodes: usize,
            ) {
                const W: usize = <$k>::W;
                for &(row, col, off) in linear {
                    let cb = off as usize * W;
                    let xb = col as usize * W;
                    let rb = row as usize * W;
                    let d = <$k>::load(r.as_ptr().add(rb));
                    let v = <$k>::mul(
                        <$k>::load(coeff.as_ptr().add(cb)),
                        <$k>::load(x.as_ptr().add(xb)),
                    );
                    <$k>::store(r.as_mut_ptr().add(rb), <$k>::add(d, v));
                }
                for st in currents {
                    let ob = st.out_idx as usize * W;
                    let rb = st.row as usize * W;
                    let d = <$k>::load(r.as_ptr().add(rb));
                    let g = <$k>::load(outs.as_ptr().add(ob));
                    let v = if st.negate {
                        <$k>::sub(d, g)
                    } else {
                        <$k>::add(d, g)
                    };
                    <$k>::store(r.as_mut_ptr().add(rb), v);
                }
                let g = <$k>::splat(gmin);
                for i in 0..gmin_nodes {
                    let b = i * W;
                    let d = <$k>::load(r.as_ptr().add(b));
                    let v = <$k>::mul(<$k>::load(x.as_ptr().add(b)), g);
                    <$k>::store(r.as_mut_ptr().add(b), <$k>::add(d, v));
                }
            }

            /// `rhs[k] = -r[row_perm[k]]` (pivot-order right-hand side).
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $permute(row_perm: &[usize], r: &[f64], rhs: &mut [f64]) {
                const W: usize = <$k>::W;
                for (k, &row) in row_perm.iter().enumerate() {
                    let s = row * W;
                    let d = k * W;
                    let v = <$k>::load(r.as_ptr().add(s));
                    <$k>::store(rhs.as_mut_ptr().add(d), <$k>::sub(<$k>::splat(0.0), v));
                }
            }
        };
    }

    define_assembly!(
        stamp_jac_avx2,
        residual_avx2,
        permute_rhs_avx2,
        Avx2,
        "avx2,fma"
    );
    define_assembly!(
        stamp_jac_avx512,
        residual_avx512,
        permute_rhs_avx512,
        Avx512,
        "avx512f,avx512dq,fma"
    );

    pub(crate) fn avx2_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    pub(crate) fn avx512_available() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma")
    }
}

/// Solves one `W`-wide block. Returns the lane mask of dangerous pivots.
pub(crate) fn solve_block(
    kernel: RealKernel,
    sched: &RealSched<'_>,
    vals: &mut [f64],
    rhs: &mut [f64],
    x_perm: &mut [f64],
    inv: &mut [f64],
) -> u32 {
    match kernel {
        RealKernel::Scalar => {
            if solve_scalar(sched, vals, rhs, x_perm, inv) {
                0
            } else {
                1
            }
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { x86::solve_avx2(sched, vals, rhs, x_perm, inv) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { x86::solve_avx512(sched, vals, rhs, x_perm, inv) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD kernels are x86_64-only"),
    }
}

/// Factorises one `W`-wide block in place, writing pivot reciprocals to `inv`.
/// Returns the lane mask of dangerous pivots.
pub(crate) fn factor_block(
    kernel: RealKernel,
    sched: &RealSched<'_>,
    vals: &mut [f64],
    inv: &mut [f64],
) -> u32 {
    match kernel {
        RealKernel::Scalar => {
            if factor_scalar(sched, vals, inv) {
                0
            } else {
                1
            }
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => unsafe { x86::factor_avx2(sched, vals, inv) },
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => unsafe { x86::factor_avx512(sched, vals, inv) },
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD kernels are x86_64-only"),
    }
}

/// Solves `J^T lambda = rhs` on the factorisation already in `vals` / `inv`.
///
/// `rhs` and `out` are `n * w` values in the original row order; `tmp` is
/// `n * w` scratch. Zero heap allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn lu_solve_transpose_block(
    kernel: RealKernel,
    sched: &RealSched<'_>,
    vals: &[f64],
    inv: &[f64],
    rhs: &[f64],
    out: &mut [f64],
    tmp: &mut [f64],
    w: usize,
) {
    match kernel {
        RealKernel::Scalar => lu_solve_transpose_scalar(sched, vals, inv, rhs, out, tmp, w),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => {
            let _ = w;
            unsafe { x86::transpose_avx2(sched, vals, inv, rhs, out, tmp) }
        }
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => {
            let _ = w;
            unsafe { x86::transpose_avx512(sched, vals, inv, rhs, out, tmp) }
        }
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => unreachable!("SIMD kernels are x86_64-only"),
    }
}

/// Vector Jacobian stamp (no-op scalar fallback).
pub(crate) fn stamp_jacobian(
    kernel: RealKernel,
    stamps: &[JacStamp],
    outs: &[f64],
    vals: &mut [f64],
    w: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => unsafe { x86::stamp_jac_avx2(stamps, outs, vals, w) },
            RealKernel::Avx512 => unsafe { x86::stamp_jac_avx512(stamps, outs, vals, w) },
            RealKernel::Scalar => stamp_jacobian_scalar(stamps, outs, vals, w),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        stamp_jacobian_scalar(stamps, outs, vals, w);
    }
}

fn stamp_jacobian_scalar(stamps: &[JacStamp], outs: &[f64], vals: &mut [f64], w: usize) {
    for st in stamps {
        let o = st.out_idx as usize * w;
        let s = st.slot as usize * w;
        for lane in 0..w {
            let g = outs[o + lane];
            if st.negate {
                vals[s + lane] -= g;
            } else {
                vals[s + lane] += g;
            }
        }
    }
}

/// Residual assembly (linear stamps + nonlinear currents + gmin).
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual(
    kernel: RealKernel,
    linear: &[(u32, u32, u32)],
    coeff: &[f64],
    x: &[f64],
    r: &mut [f64],
    currents: &[CurrentStamp],
    outs: &[f64],
    gmin: f64,
    gmin_nodes: usize,
    w: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => unsafe {
                x86::residual_avx2(linear, coeff, x, r, currents, outs, gmin, gmin_nodes)
            },
            RealKernel::Avx512 => unsafe {
                x86::residual_avx512(linear, coeff, x, r, currents, outs, gmin, gmin_nodes)
            },
            RealKernel::Scalar => {
                residual_scalar(linear, coeff, x, r, currents, outs, gmin, gmin_nodes, w)
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = kernel;
        residual_scalar(linear, coeff, x, r, currents, outs, gmin, gmin_nodes, w);
    }
}

#[allow(clippy::too_many_arguments)]
fn residual_scalar(
    linear: &[(u32, u32, u32)],
    coeff: &[f64],
    x: &[f64],
    r: &mut [f64],
    currents: &[CurrentStamp],
    outs: &[f64],
    gmin: f64,
    gmin_nodes: usize,
    w: usize,
) {
    for &(row, col, off) in linear {
        let cb = off as usize * w;
        let xb = col as usize * w;
        let rb = row as usize * w;
        for lane in 0..w {
            r[rb + lane] += coeff[cb + lane] * x[xb + lane];
        }
    }
    for st in currents {
        let ob = st.out_idx as usize * w;
        let rb = st.row as usize * w;
        for lane in 0..w {
            if st.negate {
                r[rb + lane] -= outs[ob + lane];
            } else {
                r[rb + lane] += outs[ob + lane];
            }
        }
    }
    for i in 0..gmin_nodes {
        let b = i * w;
        for lane in 0..w {
            r[b + lane] += gmin * x[b + lane];
        }
    }
}

/// Pivot-order RHS from `-r`.
pub(crate) fn permute_rhs(
    kernel: RealKernel,
    row_perm: &[usize],
    r: &[f64],
    rhs: &mut [f64],
    w: usize,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            RealKernel::Avx2 => {
                let _ = w;
                unsafe { x86::permute_rhs_avx2(row_perm, r, rhs) };
                return;
            }
            RealKernel::Avx512 => {
                let _ = w;
                unsafe { x86::permute_rhs_avx512(row_perm, r, rhs) };
                return;
            }
            RealKernel::Scalar => {}
        }
    }
    for (k, &row) in row_perm.iter().enumerate() {
        for lane in 0..w {
            rhs[k * w + lane] = -r[row * w + lane];
        }
    }
}

/// Runtime ISA detection.
pub(crate) fn available(kernel: RealKernel) -> bool {
    match kernel {
        RealKernel::Scalar => true,
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx2 => x86::avx2_available(),
        #[cfg(target_arch = "x86_64")]
        RealKernel::Avx512 => x86::avx512_available(),
        #[cfg(not(target_arch = "x86_64"))]
        RealKernel::Avx2 | RealKernel::Avx512 => false,
    }
}

/// Preferred backend for `Auto`.
pub(crate) fn auto_kernel() -> RealKernel {
    #[cfg(target_arch = "x86_64")]
    {
        if x86::avx512_available() {
            return RealKernel::Avx512;
        }
        if x86::avx2_available() {
            return RealKernel::Avx2;
        }
    }
    RealKernel::Scalar
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ac_simd::AlignedBuf;
    use std::collections::BTreeSet;

    /// Solves `A^T x = b` with dense Gaussian elimination (test oracle).
    fn dense_solve_transpose(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
        let n = a.len();
        let mut m: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                let mut row: Vec<f64> = (0..n).map(|j| a[j][i]).collect();
                row.push(b[i]);
                row
            })
            .collect();
        for col in 0..n {
            let mut pivot = col;
            for r in col + 1..n {
                if m[r][col].abs() > m[pivot][col].abs() {
                    pivot = r;
                }
            }
            m.swap(col, pivot);
            let inv = 1.0 / m[col][col];
            for j in col..=n {
                m[col][j] *= inv;
            }
            for r in 0..n {
                if r != col {
                    let f = m[r][col];
                    if f != 0.0 {
                        for j in col..=n {
                            m[r][j] -= f * m[col][j];
                        }
                    }
                }
            }
        }
        m.iter().map(|row| row[n]).collect()
    }

    fn run_kernel(kernel: RealKernel) {
        if !available(kernel) {
            return;
        }
        let n = 6usize;
        let w = kernel.width();
        let pat: Vec<BTreeSet<usize>> = (0..n).map(|_| (0..n).collect()).collect();
        let row_perm: Vec<usize> = vec![3, 0, 5, 2, 4, 1];
        let col_perm: Vec<usize> = (0..n).rev().collect();
        let plan = zym_linalg::compile_sparse_lu(&pat, &row_perm, &col_perm).expect("plan");
        let (l_off, l_op) = build_l_groups(&plan);
        let mut u_off = Vec::with_capacity(n + 1);
        let mut u_col = Vec::new();
        let mut u_slot = Vec::new();
        for row in &plan.u_rows {
            u_off.push(u_col.len() as u32);
            for &(c, slot) in row {
                u_col.push(c as u32);
                u_slot.push(slot as u32);
            }
        }
        u_off.push(u_col.len() as u32);
        let sched = RealSched {
            n,
            pivot_slots: &plan.pivot_slots,
            pivot_ops: &plan.pivot_ops,
            ops: &plan.ops,
            src_slots: &plan.src_slots,
            dst_slots: &plan.dst_slots,
            u_off: &u_off,
            u_col: &u_col,
            u_slot: &u_slot,
            l_off: &l_off,
            l_op: &l_op,
            row_perm: &plan.row_perm,
            col_perm: &plan.col_perm,
        };

        // Diagonally dominant, non-symmetric matrices (different per lane).
        let mut matrices: Vec<Vec<Vec<f64>>> = Vec::new();
        for lane in 0..w {
            let mut a = vec![vec![0.0f64; n]; n];
            for i in 0..n {
                for j in 0..n {
                    let mut state = (i as u64 * 7919 + j as u64 * 104_729 + lane as u64 * 1543)
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    state ^= state >> 33;
                    let v = ((state % 1000) as f64 / 1000.0 - 0.5) * 0.2;
                    a[i][j] = v;
                }
                a[i][i] += 1000.0 + lane as f64;
            }
            matrices.push(a);
        }

        let mut vals_buf = AlignedBuf::default();
        vals_buf.ensure(plan.n_slots * w);
        let mut inv_buf = AlignedBuf::default();
        inv_buf.ensure(n * w);
        let mut rhs_buf = AlignedBuf::default();
        rhs_buf.ensure(n * w);
        let mut out_buf = AlignedBuf::default();
        out_buf.ensure(n * w);
        let mut tmp_buf = AlignedBuf::default();
        tmp_buf.ensure(n * w);

        {
            let vals = vals_buf.as_mut_slice();
            for (r, c, slot) in &plan.input_map {
                for lane in 0..w {
                    vals[slot * w + lane] = matrices[lane][*r][*c];
                }
            }
        }
        let bad = factor_block(
            kernel,
            &sched,
            vals_buf.as_mut_slice(),
            inv_buf.as_mut_slice(),
        );
        assert_eq!(bad, 0, "{kernel:?} factorisation reported a zero pivot");

        let mut expect: Vec<Vec<f64>> = Vec::new();
        {
            let rhs = rhs_buf.as_mut_slice();
            for lane in 0..w {
                let b: Vec<f64> = (0..n)
                    .map(|i| ((i * 5 + lane) as f64 - 3.0) * 0.5)
                    .collect();
                for i in 0..n {
                    rhs[i * w + lane] = b[i];
                }
                expect.push(dense_solve_transpose(&matrices[lane], &b));
            }
        }
        lu_solve_transpose_block(
            kernel,
            &sched,
            vals_buf.as_mut_slice(),
            inv_buf.as_mut_slice(),
            rhs_buf.as_mut_slice(),
            out_buf.as_mut_slice(),
            tmp_buf.as_mut_slice(),
            w,
        );
        {
            let out = out_buf.as_mut_slice();
            for lane in 0..w {
                for i in 0..n {
                    let got = out[i * w + lane];
                    let want = expect[lane][i];
                    let err = (got - want).abs();
                    assert!(
                        err < 1e-12,
                        "{kernel:?} lane {lane} row {i}: got {got}, want {want}, err {err}"
                    );
                }
            }
        }
    }

    #[test]
    fn transpose_solve_matches_dense_inverse() {
        run_kernel(RealKernel::Scalar);
        run_kernel(RealKernel::Avx2);
        run_kernel(RealKernel::Avx512);
    }
}
