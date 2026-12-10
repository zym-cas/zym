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

/// One compiled noise source for the tile-parallel PSD kernel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NoisePsdSource {
    /// Original source index (selects the `d2`/`1/f^ef` output row).
    pub index: u32,
    /// Positive/negative unknown rows, or `n` for the zero padding row.
    pub pos: u32,
    pub neg: u32,
    pub white: f64,
    pub flicker: f64,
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
    /// Factorized L/U values, lane-strided (`slot * W + lane`).
    pub(crate) fn vals_slices(&self) -> (&[f64], &[f64]) {
        (self.vals_re.as_slice(), self.vals_im.as_slice())
    }

    /// Pivot reciprocals, lane-strided (`pivot * W + lane`).
    pub(crate) fn inv_slices(&self) -> (&[f64], &[f64]) {
        (self.inv_re.as_slice(), self.inv_im.as_slice())
    }

    /// Transpose solution `z`, lane-strided in permuted row order.
    pub(crate) fn adj_slices(&self) -> (&[f64], &[f64]) {
        (self.adj_re.as_slice(), self.adj_im.as_slice())
    }

    /// Copy caller-owned factor arrays into the kernel scratch (paired
    /// forward/VJP factor reuse).
    pub(crate) fn set_factors(
        &mut self,
        vals_re: &[f64],
        vals_im: &[f64],
        inv_re: &[f64],
        inv_im: &[f64],
    ) {
        self.vals_re.ensure(vals_re.len());
        self.vals_im.ensure(vals_im.len());
        self.inv_re.ensure(inv_re.len());
        self.inv_im.ensure(inv_im.len());
        self.vals_re.as_mut_slice()[..vals_re.len()].copy_from_slice(vals_re);
        self.vals_im.as_mut_slice()[..vals_im.len()].copy_from_slice(vals_im);
        self.inv_re.as_mut_slice()[..inv_re.len()].copy_from_slice(inv_re);
        self.inv_im.as_mut_slice()[..inv_im.len()].copy_from_slice(inv_im);
    }

    /// Immutable L/U factor views for the paired-VJP cache.
    pub(crate) fn factor_slices(&self) -> (&[f64], &[f64], &[f64], &[f64]) {
        (
            self.vals_re.as_slice(),
            self.vals_im.as_slice(),
            self.inv_re.as_slice(),
            self.inv_im.as_slice(),
        )
    }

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
        unsafe fn sqrt(a: Self::V) -> Self::V;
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
        unsafe fn sqrt(a: Self::V) -> Self::V {
            _mm256_sqrt_pd(a)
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
        unsafe fn sqrt(a: Self::V) -> Self::V {
            _mm512_sqrt_pd(a)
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

    macro_rules! define_forward_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// `W`-wide primal forward solve `A x = b` on the L/U factors
            /// already in `scratch`. `rhs_*` / `out_*` use planar lane-major
            /// layout `[row * W + lane]`.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                sched: &ComplexSched<'_>,
                scratch: &mut KernelScratch,
                rhs_re: &[f64],
                rhs_im: &[f64],
                out_re: &mut [f64],
                out_im: &mut [f64],
                col_perm: &[usize],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let n = sched.n;
                let ns = sched.n_slots;
                let parts = scratch.parts(ns, n, W);
                for i in 0..n {
                    let row = sched.row_perm[i];
                    let vr = <K>::loadu(rhs_re.as_ptr().add(row * W));
                    let vi = <K>::loadu(rhs_im.as_ptr().add(row * W));
                    <K>::store(parts.rhs_re.as_mut_ptr().add(i * W), vr);
                    <K>::store(parts.rhs_im.as_mut_ptr().add(i * W), vi);
                }
                for group in sched.pivot_ops.iter() {
                    for op in &sched.ops[group.clone()] {
                        let fr = <K>::load(parts.vals_re.as_ptr().add(op.factor_slot * W));
                        let fi = <K>::load(parts.vals_im.as_ptr().add(op.factor_slot * W));
                        let pr = <K>::load(parts.rhs_re.as_ptr().add(op.pivot_row * W));
                        let pi = <K>::load(parts.rhs_im.as_ptr().add(op.pivot_row * W));
                        let (qr, qi) = cmul!(K, fr, fi, pr, pi);
                        let dr = <K>::load(parts.rhs_re.as_ptr().add(op.dst_row * W));
                        let di = <K>::load(parts.rhs_im.as_ptr().add(op.dst_row * W));
                        <K>::store(
                            parts.rhs_re.as_mut_ptr().add(op.dst_row * W),
                            <K>::sub(dr, qr),
                        );
                        <K>::store(
                            parts.rhs_im.as_mut_ptr().add(op.dst_row * W),
                            <K>::sub(di, qi),
                        );
                    }
                }
                for i in (0..n).rev() {
                    let mut ar = <K>::load(parts.rhs_re.as_ptr().add(i * W));
                    let mut ai = <K>::load(parts.rhs_im.as_ptr().add(i * W));
                    for idx in sched.u_off[i] as usize..sched.u_off[i + 1] as usize {
                        let c = sched.u_col[idx] as usize;
                        let slot = sched.u_slot[idx] as usize;
                        let ur = <K>::load(parts.vals_re.as_ptr().add(slot * W));
                        let ui = <K>::load(parts.vals_im.as_ptr().add(slot * W));
                        let xr = <K>::load(parts.x_re.as_ptr().add(c * W));
                        let xi = <K>::load(parts.x_im.as_ptr().add(c * W));
                        let (pr, pi) = cmul!(K, ur, ui, xr, xi);
                        ar = <K>::sub(ar, pr);
                        ai = <K>::sub(ai, pi);
                    }
                    let ir = <K>::load(parts.inv_re.as_ptr().add(i * W));
                    let ii = <K>::load(parts.inv_im.as_ptr().add(i * W));
                    let (xr, xi) = cmul!(K, ar, ai, ir, ii);
                    <K>::store(parts.x_re.as_mut_ptr().add(i * W), xr);
                    <K>::store(parts.x_im.as_mut_ptr().add(i * W), xi);
                }
                for k in 0..n {
                    let col = col_perm[k];
                    let xr = <K>::load(parts.x_re.as_ptr().add(k * W));
                    let xi = <K>::load(parts.x_im.as_ptr().add(k * W));
                    <K>::storeu(out_re.as_mut_ptr().add(col * W), xr);
                    <K>::storeu(out_im.as_mut_ptr().add(col * W), xi);
                }
            }
        };
    }

    define_forward_kernel!(forward_avx2, Avx2, "avx2,fma");
    define_forward_kernel!(forward_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_noise_psd_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Lockstep PSD / `H` / `q` assembly for one full frequency tile.
            #[target_feature(enable = $feat)]
            #[allow(clippy::too_many_arguments)]
            pub(crate) unsafe fn $name(
                sources: &[NoisePsdSource],
                white_len: usize,
                invf_len: usize,
                z_re: &[f64],
                z_im: &[f64],
                b_ac: &[[f64; 2]],
                invf: &[f64],
                gen_invf: &[f64],
                q_re: &mut [f64],
                q_im: &mut [f64],
                h_re: &mut [f64],
                h_im: &mut [f64],
                onoise: &mut [f64],
                d2_out: &mut [f64],
                invf_out: &mut [f64],
                dev_weights: &[f64],
                dev_out: &mut [f64],
                cot_on: &[f64],
                cot_in: &[f64],
                cot_gain: &[f64],
                stilde_out: &mut [f64],
                cc_out: &mut [f64],
                w_white: &mut [f64],
                w_flicker: &mut [f64],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let zero = <K>::splat(0.0);
                let mut hr = zero;
                let mut hi = zero;
                for (i, b) in b_ac.iter().enumerate() {
                    let base = i * W;
                    let zr = <K>::loadu(z_re.as_ptr().add(base));
                    let zi = <K>::loadu(z_im.as_ptr().add(base));
                    hr = <K>::fmadd(zr, <K>::splat(b[0]), hr);
                    hr = <K>::fnma(zi, <K>::splat(b[1]), hr);
                    hi = <K>::fmadd(zr, <K>::splat(b[1]), hi);
                    hi = <K>::fmadd(zi, <K>::splat(b[0]), hi);
                }
                <K>::storeu(h_re.as_mut_ptr(), hr);
                <K>::storeu(h_im.as_mut_ptr(), hi);
                let invf_v = <K>::loadu(invf.as_ptr());
                let mut on = zero;
                let end_white = white_len;
                let end_invf = white_len + invf_len;
                for src in &sources[..end_white] {
                    let pos = src.pos as usize * W;
                    let neg = src.neg as usize * W;
                    let dr = <K>::sub(
                        <K>::loadu(z_re.as_ptr().add(pos)),
                        <K>::loadu(z_re.as_ptr().add(neg)),
                    );
                    let di = <K>::sub(
                        <K>::loadu(z_im.as_ptr().add(pos)),
                        <K>::loadu(z_im.as_ptr().add(neg)),
                    );
                    let d2 = <K>::fmadd(dr, dr, <K>::mul(di, di));
                    let psd = <K>::splat(src.white);
                    on = <K>::fmadd(d2, psd, on);
                    if !dev_weights.is_empty() {
                        let pv = <K>::mul(d2, psd);
                        let av = <K>::fmadd(pv, <K>::loadu(dev_weights.as_ptr()), zero);
                        let mut buf = [0.0f64; 8];
                        <K>::storeu(buf.as_mut_ptr(), av);
                        let mut sum = 0.0;
                        for lane in 0..W {
                            sum += buf[lane];
                        }
                        dev_out[src.index as usize] += sum;
                    }
                    let qr = <K>::mul(psd, dr);
                    let qi = <K>::neg(<K>::mul(psd, di));
                    let p = <K>::add(<K>::loadu(q_re.as_ptr().add(pos)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(pos), p);
                    let p = <K>::add(<K>::loadu(q_im.as_ptr().add(pos)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(pos), p);
                    let p = <K>::sub(<K>::loadu(q_re.as_ptr().add(neg)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(neg), p);
                    let p = <K>::sub(<K>::loadu(q_im.as_ptr().add(neg)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(neg), p);
                    let out = src.index as usize * W;
                    <K>::storeu(d2_out.as_mut_ptr().add(out), d2);
                    <K>::storeu(invf_out.as_mut_ptr().add(out), zero);
                }
                for src in &sources[end_white..end_invf] {
                    let pos = src.pos as usize * W;
                    let neg = src.neg as usize * W;
                    let dr = <K>::sub(
                        <K>::loadu(z_re.as_ptr().add(pos)),
                        <K>::loadu(z_re.as_ptr().add(neg)),
                    );
                    let di = <K>::sub(
                        <K>::loadu(z_im.as_ptr().add(pos)),
                        <K>::loadu(z_im.as_ptr().add(neg)),
                    );
                    let d2 = <K>::fmadd(dr, dr, <K>::mul(di, di));
                    let psd = <K>::fmadd(<K>::splat(src.flicker), invf_v, <K>::splat(src.white));
                    on = <K>::fmadd(d2, psd, on);
                    if !dev_weights.is_empty() {
                        let pv = <K>::mul(d2, psd);
                        let av = <K>::fmadd(pv, <K>::loadu(dev_weights.as_ptr()), zero);
                        let mut buf = [0.0f64; 8];
                        <K>::storeu(buf.as_mut_ptr(), av);
                        let mut sum = 0.0;
                        for lane in 0..W {
                            sum += buf[lane];
                        }
                        dev_out[src.index as usize] += sum;
                    }
                    let qr = <K>::mul(psd, dr);
                    let qi = <K>::neg(<K>::mul(psd, di));
                    let p = <K>::add(<K>::loadu(q_re.as_ptr().add(pos)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(pos), p);
                    let p = <K>::add(<K>::loadu(q_im.as_ptr().add(pos)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(pos), p);
                    let p = <K>::sub(<K>::loadu(q_re.as_ptr().add(neg)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(neg), p);
                    let p = <K>::sub(<K>::loadu(q_im.as_ptr().add(neg)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(neg), p);
                    let out = src.index as usize * W;
                    <K>::storeu(d2_out.as_mut_ptr().add(out), d2);
                    <K>::storeu(invf_out.as_mut_ptr().add(out), invf_v);
                }
                for (slot, src) in sources[end_invf..].iter().enumerate() {
                    let pos = src.pos as usize * W;
                    let neg = src.neg as usize * W;
                    let dr = <K>::sub(
                        <K>::loadu(z_re.as_ptr().add(pos)),
                        <K>::loadu(z_re.as_ptr().add(neg)),
                    );
                    let di = <K>::sub(
                        <K>::loadu(z_im.as_ptr().add(pos)),
                        <K>::loadu(z_im.as_ptr().add(neg)),
                    );
                    let d2 = <K>::fmadd(dr, dr, <K>::mul(di, di));
                    let g = <K>::loadu(gen_invf.as_ptr().add(slot * W));
                    let psd = <K>::fmadd(<K>::splat(src.flicker), g, <K>::splat(src.white));
                    on = <K>::fmadd(d2, psd, on);
                    if !dev_weights.is_empty() {
                        let pv = <K>::mul(d2, psd);
                        let av = <K>::fmadd(pv, <K>::loadu(dev_weights.as_ptr()), zero);
                        let mut buf = [0.0f64; 8];
                        <K>::storeu(buf.as_mut_ptr(), av);
                        let mut sum = 0.0;
                        for lane in 0..W {
                            sum += buf[lane];
                        }
                        dev_out[src.index as usize] += sum;
                    }
                    let qr = <K>::mul(psd, dr);
                    let qi = <K>::neg(<K>::mul(psd, di));
                    let p = <K>::add(<K>::loadu(q_re.as_ptr().add(pos)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(pos), p);
                    let p = <K>::add(<K>::loadu(q_im.as_ptr().add(pos)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(pos), p);
                    let p = <K>::sub(<K>::loadu(q_re.as_ptr().add(neg)), qr);
                    <K>::storeu(q_re.as_mut_ptr().add(neg), p);
                    let p = <K>::sub(<K>::loadu(q_im.as_ptr().add(neg)), qi);
                    <K>::storeu(q_im.as_mut_ptr().add(neg), p);
                    let out = src.index as usize * W;
                    <K>::storeu(d2_out.as_mut_ptr().add(out), d2);
                    <K>::storeu(invf_out.as_mut_ptr().add(out), g);
                }
                <K>::storeu(onoise.as_mut_ptr(), on);
                if !cot_on.is_empty() {
                    let h2 = <K>::fmadd(hr, hr, <K>::mul(hi, hi));
                    let tiny = <K>::splat(1.0e-280);
                    let inv_h2 = <K>::div(<K>::splat(1.0), <K>::max(h2, tiny));
                    let h_abs = <K>::sqrt(h2);
                    let inv_h = <K>::div(<K>::splat(1.0), <K>::max(h_abs, tiny));
                    let st = <K>::fmadd(
                        <K>::loadu(cot_in.as_ptr()),
                        inv_h2,
                        <K>::loadu(cot_on.as_ptr()),
                    );
                    let cc = <K>::sub(
                        <K>::mul(
                            <K>::mul(<K>::loadu(cot_in.as_ptr()), on),
                            <K>::mul(inv_h2, inv_h2),
                        ),
                        <K>::mul(
                            <K>::splat(0.5),
                            <K>::mul(<K>::loadu(cot_gain.as_ptr()), inv_h),
                        ),
                    );
                    <K>::storeu(stilde_out.as_mut_ptr(), st);
                    <K>::storeu(cc_out.as_mut_ptr(), cc);
                    for src in sources {
                        let out = src.index as usize * W;
                        let d2 = <K>::loadu(d2_out.as_ptr().add(out));
                        let inv = <K>::loadu(invf_out.as_ptr().add(out));
                        let prod = <K>::mul(d2, st);
                        let flick = <K>::mul(prod, inv);
                        let mut b0 = [0.0f64; 8];
                        let mut b1 = [0.0f64; 8];
                        <K>::storeu(b0.as_mut_ptr(), prod);
                        <K>::storeu(b1.as_mut_ptr(), flick);
                        let mut s0 = 0.0;
                        let mut s1 = 0.0;
                        for lane in 0..W {
                            s0 += b0[lane];
                            s1 += b1[lane];
                        }
                        w_white[src.index as usize] += s0;
                        w_flicker[src.index as usize] += s1;
                    }
                }
            }
        };
    }

    define_noise_psd_kernel!(noise_psd_avx2, Avx2, "avx2,fma");
    define_noise_psd_kernel!(noise_psd_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_noise_output_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// W-wide `onoise`, `inoise = onoise / |H|^2` and `|H|`.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                onoise: &[f64],
                h_re: &[f64],
                h_im: &[f64],
                out_onoise: &mut [f64],
                out_inoise: &mut [f64],
                out_gain: &mut [f64],
            ) {
                type K = $k;
                let on = <K>::loadu(onoise.as_ptr());
                let hr = <K>::loadu(h_re.as_ptr());
                let hi = <K>::loadu(h_im.as_ptr());
                let h2 = <K>::fmadd(hr, hr, <K>::mul(hi, hi));
                let habs = <K>::sqrt(h2);
                let inv = <K>::div(<K>::splat(1.0), h2);
                let inoise = <K>::mul(on, inv);
                <K>::storeu(out_onoise.as_mut_ptr(), on);
                <K>::storeu(out_inoise.as_mut_ptr(), inoise);
                <K>::storeu(out_gain.as_mut_ptr(), habs);
            }
        };
    }

    define_noise_output_kernel!(noise_output_avx2, Avx2, "avx2,fma");
    define_noise_output_kernel!(noise_output_avx512, Avx512, "avx512f,avx512dq,fma");

    macro_rules! define_noise_contract_kernel {
        ($name:ident, $k:ty, $feat:literal) => {
            /// Lane-parallel noise VJP contraction for one full frequency tile.
            #[target_feature(enable = $feat)]
            pub(crate) unsafe fn $name(
                stamps: &[crate::ac_plan::ElemDerivStamp],
                z_re: &[f64],
                z_im: &[f64],
                v_re: &[f64],
                v_im: &[f64],
                omega: &[f64],
                out: &mut [f64],
            ) {
                type K = $k;
                const W: usize = <$k>::W;
                let om = <K>::loadu(omega.as_ptr());
                for (e, stamp) in stamps.iter().enumerate() {
                    if stamp.a0 == 0.0 && stamp.a1 == 0.0 {
                        out[e] = 0.0;
                        continue;
                    }
                    let ra = stamp.row_a as usize * W;
                    let rb = stamp.row_b as usize * W;
                    let ca = stamp.col_a as usize * W;
                    let cb = stamp.col_b as usize * W;
                    let lr = <K>::sub(
                        <K>::loadu(z_re.as_ptr().add(ra)),
                        <K>::loadu(z_re.as_ptr().add(rb)),
                    );
                    let li = <K>::sub(
                        <K>::loadu(z_im.as_ptr().add(ra)),
                        <K>::loadu(z_im.as_ptr().add(rb)),
                    );
                    let vr = <K>::sub(
                        <K>::loadu(v_re.as_ptr().add(ca)),
                        <K>::loadu(v_re.as_ptr().add(cb)),
                    );
                    let vi = <K>::sub(
                        <K>::loadu(v_im.as_ptr().add(ca)),
                        <K>::loadu(v_im.as_ptr().add(cb)),
                    );
                    let pr = <K>::fnma(li, vi, <K>::mul(lr, vr));
                    let pi = <K>::fmadd(lr, vi, <K>::mul(li, vr));
                    let acc = if stamp.a1 == 0.0 {
                        <K>::mul(pr, <K>::splat(-stamp.a0))
                    } else if stamp.a0 == 0.0 {
                        <K>::mul(<K>::mul(<K>::splat(stamp.a1), om), pi)
                    } else {
                        let dr = <K>::splat(stamp.a0);
                        let di = <K>::mul(<K>::splat(stamp.a1), om);
                        <K>::neg(<K>::fnma(di, pi, <K>::mul(dr, pr)))
                    };
                    let mut buf = [0.0f64; 8];
                    <K>::storeu(buf.as_mut_ptr(), acc);
                    let mut sum = 0.0;
                    for lane in 0..W {
                        sum += buf[lane];
                    }
                    out[e] = sum;
                }
            }
        };
    }

    define_noise_contract_kernel!(noise_contract_avx2, Avx2, "avx2,fma");
    define_noise_contract_kernel!(noise_contract_avx512, Avx512, "avx512f,avx512dq,fma");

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

/// Primal `W`-wide forward solve on the L/U factors already in the kernel
/// scratch (`rhs_*` / `out_*` planar, `[row * W + lane]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_forward_block(
    kernel: Kernel,
    sched: &ComplexSched<'_>,
    scratch: &mut KernelScratch,
    rhs_re: &[f64],
    rhs_im: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
    col_perm: &[usize],
) {
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::forward_avx2(sched, scratch, rhs_re, rhs_im, out_re, out_im, col_perm)
            },
            Kernel::Avx512 => unsafe {
                x86::forward_avx512(sched, scratch, rhs_re, rhs_im, out_re, out_im, col_perm)
            },
            Kernel::Scalar => unreachable!("scalar sweeps use the portable path"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (
            kernel, sched, scratch, rhs_re, rhs_im, out_re, out_im, col_perm,
        );
        unreachable!("SIMD kernels are x86_64-only")
    }
}

/// W-wide `onoise` / `inoise` / `|H|` output kernel.
pub(crate) fn noise_output_block(
    mut kernel: Kernel,
    onoise: &[f64],
    h_re: &[f64],
    h_im: &[f64],
    out_onoise: &mut [f64],
    out_inoise: &mut [f64],
    out_gain: &mut [f64],
) {
    // A *tail* tile (fewer frequencies left than lanes) cannot use the ISA
    // kernels: they are `W`-wide, they load and store a whole register per
    // row, and they reduce over every lane. With `cols < W` the 8-wide
    // `storeu` writes past the caller's `cols`-wide slice and the dead lanes
    // are folded in. Demote to the portable path.
    if kernel.width() != out_onoise.len() {
        kernel = Kernel::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::noise_output_avx2(onoise, h_re, h_im, out_onoise, out_inoise, out_gain);
                return;
            },
            Kernel::Avx512 => unsafe {
                x86::noise_output_avx512(onoise, h_re, h_im, out_onoise, out_inoise, out_gain);
                return;
            },
            Kernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    // The `h`/`onoise` staging arrays are always `W` long (a fixed-size tile
    // buffer), but the outputs are `cols` long: size the loop from the output
    // so a partial tile cannot index past its slice.
    let w = out_onoise.len().min(onoise.len());
    for lane in 0..w {
        let h2 = h_re[lane] * h_re[lane] + h_im[lane] * h_im[lane];
        out_onoise[lane] = onoise[lane];
        out_inoise[lane] = if h2 > 0.0 { onoise[lane] / h2 } else { 0.0 };
        out_gain[lane] = h2.sqrt();
    }
}

/// Lane-parallel noise PSD / `H` / `q` assembly, dispatching to the selected
/// ISA kernel. `sources` is ordered white-only, `1/f`, then general `1/f^Ef`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn noise_psd_block(
    kernel: Kernel,
    sources: &[NoisePsdSource],
    white_len: usize,
    invf_len: usize,
    z_re: &[f64],
    z_im: &[f64],
    b_ac: &[[f64; 2]],
    invf: &[f64],
    gen_invf: &[f64],
    q_re: &mut [f64],
    q_im: &mut [f64],
    h_re: &mut [f64],
    h_im: &mut [f64],
    onoise: &mut [f64],
    d2_out: &mut [f64],
    invf_out: &mut [f64],
    dev_weights: &[f64],
    dev_out: &mut [f64],
    cot_on: &[f64],
    cot_in: &[f64],
    cot_gain: &[f64],
    stilde_out: &mut [f64],
    cc_out: &mut [f64],
    w_white: &mut [f64],
    w_flicker: &mut [f64],
) {
    // Full tiles only (see `noise_output_block`): the kernel indexes the
    // planar buffers with the kernel width `W`, so a short tail mis-strides
    // `invf`/`gen_invf` and folds dead lanes into `w_white`/`w_flicker`.
    let mut kernel = kernel;
    if kernel.width() != invf.len() {
        kernel = Kernel::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::noise_psd_avx2(
                    sources,
                    white_len,
                    invf_len,
                    z_re,
                    z_im,
                    b_ac,
                    invf,
                    gen_invf,
                    q_re,
                    q_im,
                    h_re,
                    h_im,
                    onoise,
                    d2_out,
                    invf_out,
                    dev_weights,
                    dev_out,
                    cot_on,
                    cot_in,
                    cot_gain,
                    stilde_out,
                    cc_out,
                    w_white,
                    w_flicker,
                );
                return;
            },
            Kernel::Avx512 => unsafe {
                x86::noise_psd_avx512(
                    sources,
                    white_len,
                    invf_len,
                    z_re,
                    z_im,
                    b_ac,
                    invf,
                    gen_invf,
                    q_re,
                    q_im,
                    h_re,
                    h_im,
                    onoise,
                    d2_out,
                    invf_out,
                    dev_weights,
                    dev_out,
                    cot_on,
                    cot_in,
                    cot_gain,
                    stilde_out,
                    cc_out,
                    w_white,
                    w_flicker,
                );
                return;
            },
            Kernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    let w = invf.len();
    for lane in 0..w {
        h_re[lane] = 0.0;
        h_im[lane] = 0.0;
    }
    for (i, b) in b_ac.iter().enumerate() {
        let base = i * w;
        for lane in 0..w {
            let zr = z_re[base + lane];
            let zi = z_im[base + lane];
            h_re[lane] += zr * b[0] - zi * b[1];
            h_im[lane] += zr * b[1] + zi * b[0];
        }
    }
    onoise[..w].fill(0.0);
    let end_invf = white_len + invf_len;
    for (slot, src) in sources.iter().enumerate() {
        let pos = src.pos as usize * w;
        let neg = src.neg as usize * w;
        let out = src.index as usize * w;
        for lane in 0..w {
            let dr = z_re[pos + lane] - z_re[neg + lane];
            let di = z_im[pos + lane] - z_im[neg + lane];
            let d2 = dr * dr + di * di;
            let (psd, inv) = if slot < white_len {
                (src.white, 0.0)
            } else if slot < end_invf {
                (src.white + src.flicker * invf[lane], invf[lane])
            } else {
                let g = gen_invf[(slot - end_invf) * w + lane];
                (src.white + src.flicker * g, g)
            };
            onoise[lane] += d2 * psd;
            if !dev_weights.is_empty() {
                dev_out[src.index as usize] += dev_weights[lane] * d2 * psd;
            }
            d2_out[out + lane] = d2;
            invf_out[out + lane] = inv;
            let qr = psd * dr;
            let qi = -psd * di;
            q_re[pos + lane] += qr;
            q_im[pos + lane] += qi;
            q_re[neg + lane] -= qr;
            q_im[neg + lane] -= qi;
        }
    }
    if !cot_on.is_empty() {
        for lane in 0..w {
            let h2 = h_re[lane] * h_re[lane] + h_im[lane] * h_im[lane];
            let inv_h2 = if h2 > 1e-280 { 1.0 / h2 } else { 0.0 };
            let h_abs = h2.sqrt();
            let inv_h = if h2 > 1e-280 { h_abs.recip() } else { 0.0 };
            let st = cot_on[lane] + cot_in[lane] * inv_h2;
            stilde_out[lane] = st;
            cc_out[lane] =
                cot_in[lane] * onoise[lane] * inv_h2 * inv_h2 - 0.5 * cot_gain[lane] * inv_h;
        }
        for src in sources {
            let base = src.index as usize * w;
            let mut s0 = 0.0;
            let mut s1 = 0.0;
            for lane in 0..w {
                let d2 = d2_out[base + lane];
                let st = stilde_out[lane];
                s0 += st * d2;
                s1 += st * d2 * invf_out[base + lane];
            }
            w_white[src.index as usize] += s0;
            w_flicker[src.index as usize] += s1;
        }
    }
}

/// Lane-parallel noise contraction, dispatching to the selected ISA kernel.
pub(crate) fn noise_contract_block(
    mut kernel: Kernel,
    stamps: &[crate::ac_plan::ElemDerivStamp],
    z_re: &[f64],
    z_im: &[f64],
    v_re: &[f64],
    v_im: &[f64],
    omega: &[f64],
    out: &mut [f64],
) {
    // Full tiles only (see `noise_output_block`): the kernel strides the
    // planar buffers by `W` and sums all `W` lanes, so a short tail produced a
    // wrong contraction -- which surfaced as wrong charge/geometry gradients
    // (`d inoise / d W`, `d inoise / d C_ox`) on partial frequency tiles.
    if kernel.width() != omega.len() {
        kernel = Kernel::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match kernel {
            Kernel::Avx2 => unsafe {
                x86::noise_contract_avx2(stamps, z_re, z_im, v_re, v_im, omega, out)
            },
            Kernel::Avx512 => unsafe {
                x86::noise_contract_avx512(stamps, z_re, z_im, v_re, v_im, omega, out)
            },
            Kernel::Scalar => {}
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (kernel, stamps, z_re, z_im, v_re, v_im, omega);
    }
    #[cfg(target_arch = "x86_64")]
    if kernel != Kernel::Scalar {
        return;
    }
    let w = omega.len();
    for (e, stamp) in stamps.iter().enumerate() {
        if stamp.a0 == 0.0 && stamp.a1 == 0.0 {
            out[e] = 0.0;
            continue;
        }
        let ra = stamp.row_a as usize * w;
        let rb = stamp.row_b as usize * w;
        let ca = stamp.col_a as usize * w;
        let cb = stamp.col_b as usize * w;
        let mut acc = 0.0;
        for lane in 0..w {
            let lr = z_re[ra + lane] - z_re[rb + lane];
            let li = z_im[ra + lane] - z_im[rb + lane];
            let vr = v_re[ca + lane] - v_re[cb + lane];
            let vi = v_im[ca + lane] - v_im[cb + lane];
            let pr = lr * vr - li * vi;
            let pi = lr * vi + li * vr;
            if stamp.a1 == 0.0 {
                acc -= stamp.a0 * pr;
            } else if stamp.a0 == 0.0 {
                acc += stamp.a1 * omega[lane] * pi;
            } else {
                acc -= stamp.a0 * pr - stamp.a1 * omega[lane] * pi;
            }
        }
        out[e] = acc;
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
