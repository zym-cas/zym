//! Lockstep complex AC kernels used by [`crate::SparseAcPlan`].
//!
//! The compiled [`crate::SparseLuPlan`] schedule is 100% static, so a whole
//! pivot-elimination / back-substitution / transpose-adjoint replay can run on
//! `W` independent frequencies at once in Structure-of-Arrays form. AVX2 packs
//! `W = 4` and AVX-512 packs `W = 8` complex solves; every other target uses
//! the portable scalar path in `ac_plan.rs`.
//!
//! All scratch buffers are allocated once per worker (thread) and reused for
//! every block, so the frequency/corner hot loop performs zero heap
//! allocations. Pivot reciprocals are computed once per pivot row and reused by
//! every elimination op in that row and by back-substitution. The fast path is
//! branchless; a `#[cold]` per-lane Smith fallback handles extreme `1e±150`
//! scale changes and exact singularity reporting.

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

use std::ops::Range;

/// One compiled derivative stamp: `dY/dp` is a rank-one stamp
/// `(row_a - row_b) x (col_a - col_b)` with coefficient `a0 + a1*s`, and
/// `dJ/dp` is `rhs * (row_a - row_b)` on the right-hand side.
///
/// Rows and columns are stored in the factorisation's permuted basis so the
/// adjoint dot products can run directly on the solved `w3` / `x_perm` slot
/// vectors. Index `n` is a padding row/column whose value is always zero
/// (ground / single-ended stamps).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElemDerivStamp {
    pub(crate) row_a: u32,
    pub(crate) row_b: u32,
    pub(crate) col_a: u32,
    pub(crate) col_b: u32,
    pub(crate) a0: f64,
    pub(crate) a1: f64,
    pub(crate) rhs_a: u32,
    pub(crate) rhs_b: u32,
    pub(crate) rhs: f64,
}

impl ElemDerivStamp {
    /// Whether this element's value influences the compiled system at all.
    pub fn is_active(&self) -> bool {
        self.a0 != 0.0 || self.a1 != 0.0 || self.rhs != 0.0
    }
}

/// A 64-byte-aligned `f64` scratch view with no per-block allocation.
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
    pub(crate) fn as_mut_slice(&mut self) -> &mut [f64] {
        let offset = self.offset;
        let len = self.len;
        &mut self.data[offset..offset + len]
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[f64] {
        let offset = self.offset;
        let len = self.len;
        &self.data[offset..offset + len]
    }
}

/// Reusable per-worker SIMD scratch.
#[derive(Clone, Debug, Default)]
pub(crate) struct KernelScratch {
    vals_re: AlignedBuf,
    vals_im: AlignedBuf,
    rhs_re: AlignedBuf,
    rhs_im: AlignedBuf,
    x_re: AlignedBuf,
    x_im: AlignedBuf,
    adj_re: AlignedBuf,
    adj_im: AlignedBuf,
    inv_re: AlignedBuf,
    inv_im: AlignedBuf,
}

pub(crate) struct KernelParts<'a> {
    pub vals_re: &'a mut [f64],
    pub vals_im: &'a mut [f64],
    pub rhs_re: &'a mut [f64],
    pub rhs_im: &'a mut [f64],
    pub x_re: &'a mut [f64],
    pub x_im: &'a mut [f64],
    pub adj_re: &'a mut [f64],
    pub adj_im: &'a mut [f64],
    pub inv_re: &'a mut [f64],
    pub inv_im: &'a mut [f64],
}

impl KernelScratch {
    fn parts(&mut self, n_slots: usize, n: usize, w: usize) -> KernelParts<'_> {
        self.vals_re.ensure(n_slots * w);
        self.vals_im.ensure(n_slots * w);
        self.rhs_re.ensure(n * w);
        self.rhs_im.ensure(n * w);
        self.x_re.ensure((n + 1) * w);
        self.x_im.ensure((n + 1) * w);
        self.adj_re.ensure((n + 1) * w);
        self.adj_im.ensure((n + 1) * w);
        self.inv_re.ensure(n * w);
        self.inv_im.ensure(n * w);
        KernelParts {
            vals_re: self.vals_re.as_mut_slice(),
            vals_im: self.vals_im.as_mut_slice(),
            rhs_re: self.rhs_re.as_mut_slice(),
            rhs_im: self.rhs_im.as_mut_slice(),
            x_re: self.x_re.as_mut_slice(),
            x_im: self.x_im.as_mut_slice(),
            adj_re: self.adj_re.as_mut_slice(),
            adj_im: self.adj_im.as_mut_slice(),
            inv_re: self.inv_re.as_mut_slice(),
            inv_im: self.inv_im.as_mut_slice(),
        }
    }
}

/// Portable Smith-scaled complex reciprocal with explicit singularity.
///
/// Fast path matches the vector kernel: `max(|br|,|bi|)` inside
/// `[1e-150, 1e150]` and `den >= 1e-300`. Everything else (dangerous overflow,
/// catastrophic underflow, NaN) takes the scaled Smith branch.
#[inline]
pub(crate) fn complex_inv_host(br: f64, bi: f64) -> Option<(f64, f64)> {
    if !br.is_finite() || !bi.is_finite() {
        return None;
    }
    let amax = br.abs().max(bi.abs());
    if amax == 0.0 {
        return None;
    }
    if (1e-150..=1e150).contains(&amax) {
        let den = br * br + bi * bi;
        if den >= 1e-300 {
            let inv = 1.0 / den;
            return Some((br * inv, -bi * inv));
        }
    }
    let (re, im) = if br.abs() >= bi.abs() {
        let r = bi / br;
        let d = br + bi * r;
        if d == 0.0 {
            return None;
        }
        (1.0 / d, -r / d)
    } else {
        let r = br / bi;
        let d = bi + br * r;
        if d == 0.0 {
            return None;
        }
        (r / d, -1.0 / d)
    };
    if re.is_finite() && im.is_finite() {
        Some((re, im))
    } else {
        None
    }
}

/// Static view of the compiled AC schedule consumed by the vector kernels.
pub(crate) struct ComplexSched<'a> {
    pub n: usize,
    pub n_slots: usize,
    pub pivot_slots: &'a [usize],
    pub pivot_ops: &'a [Range<usize>],
    pub ops: &'a [zym_linalg::SparseElimOp],
    pub src_slots: &'a [usize],
    pub dst_slots: &'a [usize],
    pub u_off: &'a [u32],
    pub u_col: &'a [u32],
    pub u_slot: &'a [u32],
    /// CSV of elimination ops grouped by destination row, used by the
    /// transpose `L^T` solve.
    pub l_off: &'a [u32],
    pub l_op: &'a [u32],
    pub l_piv: &'a [u32],
    pub row_perm: &'a [usize],
    pub diag_slots: &'a [usize],
    pub gmin: f64,
    /// Permuted output control vector `Q^T c`.
    pub adj_rhs: &'a [f64],
    pub out_p_perm: Option<usize>,
    pub out_n_perm: Option<usize>,
    pub derivs: &'a [ElemDerivStamp],
}

/// Cold lane-by-lane Smith fallback. Kept out of line and `#[cold]` so the
/// branchless fast reciprocal stays in the kernel's hot path.
#[cold]
#[inline(never)]
fn cold_lane_reciprocals(br: &[f64], bi: &[f64], ir: &mut [f64], ii: &mut [f64], bad: &mut u32) {
    for lane in 0..br.len() {
        if *bad & (1 << lane) != 0 {
            continue;
        }
        if let Some((re, im)) = complex_inv_host(br[lane], bi[lane]) {
            ir[lane] = re;
            ii[lane] = im;
        } else {
            *bad |= 1 << lane;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// Textual complex arithmetic helpers. These macros are expanded inside a
    /// `#[target_feature]` kernel, so every intrinsic call is inlined in place.
    macro_rules! cmul {
        ($k:ty, $ar:expr, $ai:expr, $br:expr, $bi:expr) => {{
            let (ar, ai, br, bi) = ($ar, $ai, $br, $bi);
            (
                <$k>::fnma(ai, bi, <$k>::mul(ar, br)),
                <$k>::fmadd(ar, bi, <$k>::mul(ai, br)),
            )
        }};
    }

    trait ComplexVec: Copy {
        const W: usize;
        type V: Copy;
        unsafe fn load(p: *const f64) -> Self::V;
        unsafe fn loadu(p: *const f64) -> Self::V;
        unsafe fn store(p: *mut f64, v: Self::V);
        unsafe fn storeu(p: *mut f64, v: Self::V);
        unsafe fn splat(x: f64) -> Self::V;
        unsafe fn add(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn sub(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn mul(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn fmadd(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
        unsafe fn fnma(a: Self::V, b: Self::V, c: Self::V) -> Self::V;
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn neg(a: Self::V) -> Self::V;
        unsafe fn abs(a: Self::V) -> Self::V;
        unsafe fn max(a: Self::V, b: Self::V) -> Self::V;
        unsafe fn all_ge(a: Self::V, b: Self::V) -> bool;
        unsafe fn all_le(a: Self::V, b: Self::V) -> bool;
    }

    #[derive(Clone, Copy)]
    struct Avx2;
    impl ComplexVec for Avx2 {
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
        unsafe fn storeu(p: *mut f64, v: Self::V) {
            _mm256_storeu_pd(p, v)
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
        unsafe fn fnma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm256_fnmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V {
            _mm256_div_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn neg(a: Self::V) -> Self::V {
            _mm256_xor_pd(a, _mm256_set1_pd(-0.0))
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn abs(a: Self::V) -> Self::V {
            _mm256_andnot_pd(_mm256_set1_pd(-0.0), a)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
            _mm256_max_pd(a, b)
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn all_ge(a: Self::V, b: Self::V) -> bool {
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(a, b)) == 0xF
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn all_le(a: Self::V, b: Self::V) -> bool {
            _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(a, b)) == 0xF
        }
    }

    #[derive(Clone, Copy)]
    struct Avx512;
    impl ComplexVec for Avx512 {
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
        unsafe fn storeu(p: *mut f64, v: Self::V) {
            _mm512_storeu_pd(p, v)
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
        unsafe fn fnma(a: Self::V, b: Self::V, c: Self::V) -> Self::V {
            _mm512_fnmadd_pd(a, b, c)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn div(a: Self::V, b: Self::V) -> Self::V {
            _mm512_div_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn neg(a: Self::V) -> Self::V {
            _mm512_xor_pd(a, _mm512_set1_pd(-0.0))
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn abs(a: Self::V) -> Self::V {
            _mm512_andnot_pd(_mm512_set1_pd(-0.0), a)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn max(a: Self::V, b: Self::V) -> Self::V {
            _mm512_max_pd(a, b)
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn all_ge(a: Self::V, b: Self::V) -> bool {
            _mm512_cmp_pd_mask::<_CMP_GE_OQ>(a, b) == 0xFF
        }
        #[target_feature(enable = "avx512f,avx512dq,fma")]
        unsafe fn all_le(a: Self::V, b: Self::V) -> bool {
            _mm512_cmp_pd_mask::<_CMP_LE_OQ>(a, b) == 0xFF
        }
    }

    macro_rules! define_complex_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Solves `W` frequency points in lockstep. Returns the lowest
            /// failing lane index when any lane hits a singular pivot.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &ComplexSched<'_>,
                s_re: &[f64],
                s_im: &[f64],
                a0: &[f64],
                a1: &[f64],
                rhs_const: &[f64],
                scratch: &mut KernelScratch,
                out_re: &mut [f64],
                out_im: &mut [f64],
            ) -> Result<(), usize> {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                let ns = sched.n_slots;
                let parts = scratch.parts(ns, n, W);
                let zero = <K>::splat(0.0);
                let sr = <K>::loadu(s_re.as_ptr());
                let si = <K>::loadu(s_im.as_ptr());

                // Materialise every slot's complex value for all W points.
                for slot in 0..ns {
                    let c0 = <K>::splat(a0[slot]);
                    let c1 = <K>::splat(a1[slot]);
                    let re = <K>::fmadd(c1, sr, c0);
                    let im = <K>::mul(c1, si);
                    <K>::store(parts.vals_re.as_mut_ptr().add(slot * W), re);
                    <K>::store(parts.vals_im.as_mut_ptr().add(slot * W), im);
                }
                if sched.gmin != 0.0 {
                    let g = <K>::splat(sched.gmin);
                    for &slot in sched.diag_slots {
                        let p = parts.vals_re.as_mut_ptr().add(slot * W);
                        <K>::store(p, <K>::add(<K>::load(p), g));
                    }
                }
                for i in 0..n {
                    let v = <K>::splat(rhs_const[sched.row_perm[i]]);
                    <K>::store(parts.rhs_re.as_mut_ptr().add(i * W), v);
                    <K>::store(parts.rhs_im.as_mut_ptr().add(i * W), zero);
                }
                <K>::store(parts.x_re.as_mut_ptr().add(n * W), zero);
                <K>::store(parts.x_im.as_mut_ptr().add(n * W), zero);

                let lo = <K>::splat(1e-150);
                let hi = <K>::splat(1e150);
                let eps = <K>::splat(1e-300);
                let one = <K>::splat(1.0);
                let mut bad: u32 = 0;

                // Forward elimination. One reciprocal per pivot row feeds every
                // elimination op in that row.
                for (g, group) in sched.pivot_ops.iter().enumerate() {
                    let ps = sched.pivot_slots[g];
                    let br = <K>::load(parts.vals_re.as_ptr().add(ps * W));
                    let bi = <K>::load(parts.vals_im.as_ptr().add(ps * W));
                    let den = <K>::fmadd(br, br, <K>::mul(bi, bi));
                    let amax = <K>::max(<K>::abs(br), <K>::abs(bi));
                    let fast =
                        <K>::all_ge(amax, lo) && <K>::all_le(amax, hi) && <K>::all_ge(den, eps);
                    let (invr, invi);
                    if fast {
                        let invden = <K>::div(one, den);
                        invr = <K>::mul(br, invden);
                        invi = <K>::neg(<K>::mul(bi, invden));
                    } else {
                        // Cold lane-by-lane Smith fallback. Undefined lanes are
                        // pinned to zero and stay masked; the block reports the
                        // lowest failing frequency exactly like the scalar path.
                        let mut brs = [0.0f64; 16];
                        let mut bis = [0.0f64; 16];
                        let mut irs = [0.0f64; 16];
                        let mut iis = [0.0f64; 16];
                        <K>::storeu(brs.as_mut_ptr(), br);
                        <K>::storeu(bis.as_mut_ptr(), bi);
                        cold_lane_reciprocals(
                            &brs[..W],
                            &bis[..W],
                            &mut irs[..W],
                            &mut iis[..W],
                            &mut bad,
                        );
                        invr = <K>::loadu(irs.as_ptr());
                        invi = <K>::loadu(iis.as_ptr());
                    }
                    <K>::store(parts.inv_re.as_mut_ptr().add(g * W), invr);
                    <K>::store(parts.inv_im.as_mut_ptr().add(g * W), invi);

                    for opidx in group.clone() {
                        let op = &sched.ops[opidx];
                        let fs = op.factor_slot;
                        let fr = <K>::load(parts.vals_re.as_ptr().add(fs * W));
                        let fi = <K>::load(parts.vals_im.as_ptr().add(fs * W));
                        let (lr, li) = cmul!(K, fr, fi, invr, invi);
                        <K>::store(parts.vals_re.as_mut_ptr().add(fs * W), lr);
                        <K>::store(parts.vals_im.as_mut_ptr().add(fs * W), li);
                        let len = op.src_row_slots.end - op.src_row_slots.start;
                        for j in 0..len {
                            let src = sched.src_slots[op.src_row_slots.start + j];
                            let dst = sched.dst_slots[op.dst_row_slots.start + j];
                            let vr = <K>::load(parts.vals_re.as_ptr().add(src * W));
                            let vi = <K>::load(parts.vals_im.as_ptr().add(src * W));
                            let (pr, pi) = cmul!(K, lr, li, vr, vi);
                            let dr = <K>::load(parts.vals_re.as_ptr().add(dst * W));
                            let di = <K>::load(parts.vals_im.as_ptr().add(dst * W));
                            <K>::store(parts.vals_re.as_mut_ptr().add(dst * W), <K>::sub(dr, pr));
                            <K>::store(parts.vals_im.as_mut_ptr().add(dst * W), <K>::sub(di, pi));
                        }
                        let rr = <K>::load(parts.rhs_re.as_ptr().add(op.pivot_row * W));
                        let ri = <K>::load(parts.rhs_im.as_ptr().add(op.pivot_row * W));
                        let (pr, pi) = cmul!(K, lr, li, rr, ri);
                        let dr = <K>::load(parts.rhs_re.as_ptr().add(op.dst_row * W));
                        let di = <K>::load(parts.rhs_im.as_ptr().add(op.dst_row * W));
                        <K>::store(
                            parts.rhs_re.as_mut_ptr().add(op.dst_row * W),
                            <K>::sub(dr, pr),
                        );
                        <K>::store(
                            parts.rhs_im.as_mut_ptr().add(op.dst_row * W),
                            <K>::sub(di, pi),
                        );
                    }
                }

                // Primal back-substitution, reusing the hoisted pivot inverses.
                for i in (0..n).rev() {
                    let mut ar = <K>::load(parts.rhs_re.as_ptr().add(i * W));
                    let mut ai = <K>::load(parts.rhs_im.as_ptr().add(i * W));
                    for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        let vr = <K>::load(parts.vals_re.as_ptr().add(slot * W));
                        let vi = <K>::load(parts.vals_im.as_ptr().add(slot * W));
                        let xr = <K>::load(parts.x_re.as_ptr().add(c * W));
                        let xi = <K>::load(parts.x_im.as_ptr().add(c * W));
                        let (pr, pi) = cmul!(K, vr, vi, xr, xi);
                        ar = <K>::sub(ar, pr);
                        ai = <K>::sub(ai, pi);
                    }
                    let ir = <K>::load(parts.inv_re.as_ptr().add(i * W));
                    let ii = <K>::load(parts.inv_im.as_ptr().add(i * W));
                    let (xr, xi) = cmul!(K, ar, ai, ir, ii);
                    <K>::store(parts.x_re.as_mut_ptr().add(i * W), xr);
                    <K>::store(parts.x_im.as_mut_ptr().add(i * W), xi);
                }

                let mut outr = zero;
                let mut outi = zero;
                if let Some(p) = sched.out_p_perm {
                    outr = <K>::load(parts.x_re.as_ptr().add(p * W));
                    outi = <K>::load(parts.x_im.as_ptr().add(p * W));
                }
                if let Some(q) = sched.out_n_perm {
                    outr = <K>::sub(outr, <K>::load(parts.x_re.as_ptr().add(q * W)));
                    outi = <K>::sub(outi, <K>::load(parts.x_im.as_ptr().add(q * W)));
                }
                <K>::storeu(out_re.as_mut_ptr(), outr);
                <K>::storeu(out_im.as_mut_ptr(), outi);
                if bad != 0 {
                    Err(bad.trailing_zeros() as usize)
                } else {
                    Ok(())
                }
            }
        };
    }

    define_complex_kernel!(solve_avx2, Avx2, "avx2,fma");
    define_complex_kernel!(solve_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_adjoint_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Transpose-adjoint replay on the L/U factors and primal `x`
            /// already sitting in `scratch`. Writes exact sensitivities for
            /// every selected element.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &ComplexSched<'_>,
                s_re: &[f64],
                s_im: &[f64],
                scratch: &mut KernelScratch,
                sens_elems: &[u32],
                sens_stride: usize,
                sens_re: &mut [f64],
                sens_im: &mut [f64],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                let ns = sched.n_slots;
                let parts = scratch.parts(ns, n, W);
                let zero = <K>::splat(0.0);
                let sr = <K>::loadu(s_re.as_ptr());
                let si = <K>::loadu(s_im.as_ptr());

                // Y^T = Q U^T L^T P. `adj` starts as Q^T c, then a forward
                // substitution on U^T and a backward substitution on L^T.
                for i in 0..n {
                    let v = <K>::splat(sched.adj_rhs[i]);
                    <K>::store(parts.adj_re.as_mut_ptr().add(i * W), v);
                    <K>::store(parts.adj_im.as_mut_ptr().add(i * W), zero);
                }
                <K>::store(parts.adj_re.as_mut_ptr().add(n * W), zero);
                <K>::store(parts.adj_im.as_mut_ptr().add(n * W), zero);
                for k in 0..n {
                    let ar = <K>::load(parts.adj_re.as_ptr().add(k * W));
                    let ai = <K>::load(parts.adj_im.as_ptr().add(k * W));
                    let ir = <K>::load(parts.inv_re.as_ptr().add(k * W));
                    let ii = <K>::load(parts.inv_im.as_ptr().add(k * W));
                    let (wr, wi) = cmul!(K, ar, ai, ir, ii);
                    <K>::store(parts.adj_re.as_mut_ptr().add(k * W), wr);
                    <K>::store(parts.adj_im.as_mut_ptr().add(k * W), wi);
                    for idx in sched.u_off[k] as usize..sched.u_off[k + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        let ur = <K>::load(parts.vals_re.as_ptr().add(slot * W));
                        let ui = <K>::load(parts.vals_im.as_ptr().add(slot * W));
                        let (pr, pi) = cmul!(K, ur, ui, wr, wi);
                        let cr = <K>::load(parts.adj_re.as_ptr().add(c * W));
                        let ci = <K>::load(parts.adj_im.as_ptr().add(c * W));
                        <K>::store(parts.adj_re.as_mut_ptr().add(c * W), <K>::sub(cr, pr));
                        <K>::store(parts.adj_im.as_mut_ptr().add(c * W), <K>::sub(ci, pi));
                    }
                }
                for i in (0..n).rev() {
                    let vr = <K>::load(parts.adj_re.as_ptr().add(i * W));
                    let vi = <K>::load(parts.adj_im.as_ptr().add(i * W));
                    // Row i of L^T has L[i][j] in column j < i; subtract
                    // L[i][j] * w3[i] from w3[j] for every elimination op
                    // whose destination row is i.
                    for idx in sched.l_off[i] as usize..sched.l_off[i + 1] as usize {
                        let opidx = sched.l_op[idx] as usize;
                        let dst = sched.l_piv[opidx] as usize;
                        let slot = sched.ops[opidx].factor_slot;
                        let fr = <K>::load(parts.vals_re.as_ptr().add(slot * W));
                        let fi = <K>::load(parts.vals_im.as_ptr().add(slot * W));
                        let (pr, pi) = cmul!(K, fr, fi, vr, vi);
                        let dr = <K>::load(parts.adj_re.as_ptr().add(dst * W));
                        let di = <K>::load(parts.adj_im.as_ptr().add(dst * W));
                        <K>::store(parts.adj_re.as_mut_ptr().add(dst * W), <K>::sub(dr, pr));
                        <K>::store(parts.adj_im.as_mut_ptr().add(dst * W), <K>::sub(di, pi));
                    }
                }

                // Exact adjoint derivatives: one rank-one `lambda^T dY x`
                // dot product (plus an optional RHS term) per element.
                for (sel, &elem) in sens_elems.iter().enumerate() {
                    let d = &sched.derivs[elem as usize];
                    let mut accr = zero;
                    let mut acci = zero;
                    if d.a0 != 0.0 || d.a1 != 0.0 {
                        let lr = <K>::sub(
                            <K>::load(parts.adj_re.as_ptr().add(d.row_a as usize * W)),
                            <K>::load(parts.adj_re.as_ptr().add(d.row_b as usize * W)),
                        );
                        let li = <K>::sub(
                            <K>::load(parts.adj_im.as_ptr().add(d.row_a as usize * W)),
                            <K>::load(parts.adj_im.as_ptr().add(d.row_b as usize * W)),
                        );
                        let xr = <K>::sub(
                            <K>::load(parts.x_re.as_ptr().add(d.col_a as usize * W)),
                            <K>::load(parts.x_re.as_ptr().add(d.col_b as usize * W)),
                        );
                        let xi = <K>::sub(
                            <K>::load(parts.x_im.as_ptr().add(d.col_a as usize * W)),
                            <K>::load(parts.x_im.as_ptr().add(d.col_b as usize * W)),
                        );
                        let (pr, pi) = cmul!(K, lr, li, xr, xi);
                        let (tr, ti) = if d.a1 == 0.0 {
                            let c = <K>::splat(d.a0);
                            (<K>::mul(pr, c), <K>::mul(pi, c))
                        } else if d.a0 == 0.0 {
                            // d = a1*s: the frequency vector is shared by
                            // every element in the block.
                            let (srp, sip) = cmul!(K, sr, si, pr, pi);
                            let c = <K>::splat(d.a1);
                            (<K>::mul(srp, c), <K>::mul(sip, c))
                        } else {
                            let dr = <K>::fmadd(<K>::splat(d.a1), sr, <K>::splat(d.a0));
                            let di = <K>::mul(<K>::splat(d.a1), si);
                            cmul!(K, dr, di, pr, pi)
                        };
                        accr = <K>::neg(tr);
                        acci = <K>::neg(ti);
                    }
                    if d.rhs != 0.0 {
                        let rr = <K>::sub(
                            <K>::load(parts.adj_re.as_ptr().add(d.rhs_a as usize * W)),
                            <K>::load(parts.adj_re.as_ptr().add(d.rhs_b as usize * W)),
                        );
                        let ri = <K>::sub(
                            <K>::load(parts.adj_im.as_ptr().add(d.rhs_a as usize * W)),
                            <K>::load(parts.adj_im.as_ptr().add(d.rhs_b as usize * W)),
                        );
                        accr = <K>::add(accr, <K>::mul(<K>::splat(d.rhs), rr));
                        acci = <K>::add(acci, <K>::mul(<K>::splat(d.rhs), ri));
                    }
                    <K>::storeu(sens_re.as_mut_ptr().add(sel * sens_stride), accr);
                    <K>::storeu(sens_im.as_mut_ptr().add(sel * sens_stride), acci);
                }
            }
        };
    }

    define_adjoint_kernel!(adjoint_avx2, Avx2, "avx2,fma");
    define_adjoint_kernel!(adjoint_avx512, Avx512, "avx512f,avx512dq,fma");

    #[target_feature(enable = "avx2,fma")]
    pub(crate) unsafe fn transpose_sens_avx2(
        src_re: &[f64],
        src_im: &[f64],
        n_sel: usize,
        blocks: usize,
        rows: usize,
        out_re: &mut [f64],
        out_im: &mut [f64],
        out_stride: usize,
    ) {
        use std::arch::x86_64::*;
        for local in 0..rows {
            let dst_row = local * out_stride;
            for block in 0..blocks {
                let src = (block * n_sel + local) * 4;
                let dst = dst_row + block * 4;
                _mm256_storeu_pd(
                    out_re.as_mut_ptr().add(dst),
                    _mm256_loadu_pd(src_re.as_ptr().add(src)),
                );
                _mm256_storeu_pd(
                    out_im.as_mut_ptr().add(dst),
                    _mm256_loadu_pd(src_im.as_ptr().add(src)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,fma")]
    pub(crate) unsafe fn transpose_sens_avx512(
        src_re: &[f64],
        src_im: &[f64],
        n_sel: usize,
        blocks: usize,
        rows: usize,
        out_re: &mut [f64],
        out_im: &mut [f64],
        out_stride: usize,
    ) {
        use std::arch::x86_64::*;
        for local in 0..rows {
            let dst_row = local * out_stride;
            for block in 0..blocks {
                let src = (block * n_sel + local) * 8;
                let dst = dst_row + block * 8;
                _mm512_storeu_pd(
                    out_re.as_mut_ptr().add(dst),
                    _mm512_loadu_pd(src_re.as_ptr().add(src)),
                );
                _mm512_storeu_pd(
                    out_im.as_mut_ptr().add(dst),
                    _mm512_loadu_pd(src_im.as_ptr().add(src)),
                );
            }
        }
    }

    pub(crate) fn avx2_available() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    pub(crate) fn avx512_available() -> bool {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma")
    }
}

/// Resolved backend used for one sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Scalar,
    Avx2,
    Avx512,
}

impl Kernel {
    pub(crate) fn width(self) -> usize {
        match self {
            Kernel::Scalar => 1,
            Kernel::Avx2 => 4,
            Kernel::Avx512 => 8,
        }
    }
}

/// Solves one `W`-wide primal block, dispatching to the selected ISA kernel.
/// Returns the lowest failing lane index on singularity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_block(
    kernel: Kernel,
    sched: &ComplexSched<'_>,
    s_re: &[f64],
    s_im: &[f64],
    a0: &[f64],
    a1: &[f64],
    rhs_const: &[f64],
    scratch: &mut KernelScratch,
    out_re: &mut [f64],
    out_im: &mut [f64],
) -> Result<(), usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::solve_avx2(
                    sched, s_re, s_im, a0, a1, rhs_const, scratch, out_re, out_im,
                )
            },
            Kernel::Avx512 => unsafe {
                x86::solve_avx512(
                    sched, s_re, s_im, a0, a1, rhs_const, scratch, out_re, out_im,
                )
            },
            Kernel::Scalar => unreachable!("scalar sweeps use the portable path"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            kernel, sched, s_re, s_im, a0, a1, rhs_const, scratch, out_re, out_im,
        );
        unreachable!("SIMD kernels are x86_64-only")
    }
}

/// Replays the transpose adjoint on the L/U factors already in `scratch`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_block_adjoint(
    kernel: Kernel,
    sched: &ComplexSched<'_>,
    s_re: &[f64],
    s_im: &[f64],
    scratch: &mut KernelScratch,
    sens_elems: &[u32],
    sens_stride: usize,
    sens_re: &mut [f64],
    sens_im: &mut [f64],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::adjoint_avx2(
                    sched,
                    s_re,
                    s_im,
                    scratch,
                    sens_elems,
                    sens_stride,
                    sens_re,
                    sens_im,
                )
            },
            Kernel::Avx512 => unsafe {
                x86::adjoint_avx512(
                    sched,
                    s_re,
                    s_im,
                    scratch,
                    sens_elems,
                    sens_stride,
                    sens_re,
                    sens_im,
                )
            },
            Kernel::Scalar => unreachable!("scalar sweeps use the portable path"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            kernel,
            sched,
            s_re,
            s_im,
            scratch,
            sens_elems,
            sens_stride,
            sens_re,
            sens_im,
        );
        unreachable!("SIMD kernels are x86_64-only")
    }
}

/// Transposes block-major sensitivities into element-major rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn transpose_sens(
    kernel: Kernel,
    src_re: &[f64],
    src_im: &[f64],
    n_sel: usize,
    blocks: usize,
    rows: usize,
    out_re: &mut [f64],
    out_im: &mut [f64],
    out_stride: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::transpose_sens_avx2(
                    src_re, src_im, n_sel, blocks, rows, out_re, out_im, out_stride,
                )
            },
            Kernel::Avx512 => unsafe {
                x86::transpose_sens_avx512(
                    src_re, src_im, n_sel, blocks, rows, out_re, out_im, out_stride,
                )
            },
            Kernel::Scalar => unreachable!("scalar sweeps use the portable path"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            kernel, src_re, src_im, n_sel, blocks, rows, out_re, out_im, out_stride,
        );
        unreachable!("SIMD kernels are x86_64-only")
    }
}

/// Runtime ISA detection for the diagnostic `ZYM_AC_SIMD` override.
pub(crate) fn isa_available(kernel: Kernel) -> bool {
    match kernel {
        Kernel::Scalar => true,
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx2 => x86::avx2_available(),
        #[cfg(target_arch = "x86_64")]
        Kernel::Avx512 => x86::avx512_available(),
        #[cfg(not(target_arch = "x86_64"))]
        Kernel::Avx2 | Kernel::Avx512 => false,
    }
}

/// Preferred kernel when the caller asks for `auto`.
pub(crate) fn auto_kernel() -> Kernel {
    #[cfg(target_arch = "x86_64")]
    {
        if x86::avx512_available() {
            return Kernel::Avx512;
        }
        if x86::avx2_available() {
            return Kernel::Avx2;
        }
    }
    Kernel::Scalar
}
