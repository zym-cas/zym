//! Zero-allocation lockstep real FFT engine for the compiled Harmonic Balance
//! solver.
//!
//! The Harmonic Balance unknown vector uses the *real* Fourier basis with
//! `K = 2H + 1` coefficients per node, packed as `[c_0, c_1, s_1, ..., c_H, s_H]`:
//!
//! ```text
//! x(t_m) = c_0 + sum_{k=1..H} ( c_k cos(2 pi k m / M) + s_k sin(2 pi k m / M) )
//! ```
//!
//! Three exact discrete operators are provided on `W`-lane structure-of-arrays
//! buffers (`[M][W]` time samples, `[K][W]` spectrum rows):
//!
//! * [`RealFftPlan::idft_to_time`] — the synthesis operator `E`;
//! * [`RealFftPlan::dft_from_time`] — the analysis operator `D`, with `D E = I_K`;
//! * [`RealFftPlan::dft_transpose_to_time`] — the *exact* matrix transpose `D^T`,
//!   which is what the frequency-domain adjoint needs.
//!
//! [`RealFftPlan::dft_for_conversion`] additionally returns the full real
//! spectrum up to harmonic `2H` (with modular wrap-around folded in when
//! `M < 4H + 2`) so the Toeplitz + Hankel conversion matrix `D diag(g) E` can be
//! stamped without any further transform.
//!
//! Every transform is an in-place `M/2`-point complex Cooley–Tukey FFT plus an
//! `O(M)` real split/merge pass — the classic half-size packing trick, which
//! halves the FFT FLOP count. The butterflies are straight-line `__m512d` /
//! `__m256d` FMA code with **no cross-lane shuffles**, and all working storage
//! lives in a thread-local scratch block that is grown once and then reused, so
//! the hot loop performs **zero heap allocations**.

use crate::ac_simd::AlignedBuf;
use crate::CircuitError;
use zym_core::SimdMode;

/// Resolved FFT backend for one plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FftKernel {
    Scalar,
    Avx2,
    Avx512,
}

impl FftKernel {
    #[inline]
    pub fn width(self) -> usize {
        match self {
            FftKernel::Scalar => 1,
            FftKernel::Avx2 => 4,
            FftKernel::Avx512 => 8,
        }
    }
}

/// Thread-local working storage for the real split/merge and the `M/2`-point
/// complex transform. Grown once per thread, then reused forever.
#[derive(Clone, Debug, Default)]
struct FftScratch {
    zre: AlignedBuf,
    zim: AlignedBuf,
    xre: AlignedBuf,
    xim: AlignedBuf,
}

/// Disjoint mutable views of the four scratch blocks.
struct FftParts<'a> {
    zre: &'a mut [f64],
    zim: &'a mut [f64],
    xre: &'a mut [f64],
    xim: &'a mut [f64],
}

impl FftScratch {
    fn parts(&mut self, half: usize, w: usize) -> FftParts<'_> {
        self.zre.ensure(half * w);
        self.zim.ensure(half * w);
        self.xre.ensure((half + 1) * w);
        self.xim.ensure((half + 1) * w);
        FftParts {
            zre: self.zre.as_mut_slice(),
            zim: self.zim.as_mut_slice(),
            xre: self.xre.as_mut_slice(),
            xim: self.xim.as_mut_slice(),
        }
    }
}

thread_local! {
    static FFT_SCRATCH: std::cell::RefCell<FftScratch> =
        std::cell::RefCell::new(FftScratch::default());
    /// Scaled-spectrum staging for `D^T`. Kept in its own thread-local so
    /// `dft_transpose_to_time` can hold it across the nested `FFT_SCRATCH`
    /// borrow taken by `idft_to_time`.
    static FFT_SCALED: std::cell::RefCell<AlignedBuf> =
        std::cell::RefCell::new(AlignedBuf::default());
}

/// Precomputed-twiddle real-to-half-spectrum FFT plan for one `(M, H, W)` shape.
///
/// `M` is a power of two `>= 8`; `H >= 1` is the retained harmonic count and
/// `K = 2H + 1` the per-node spectrum length. All public methods operate on
/// `W`-lane SoA buffers and allocate nothing after the first (warm-up) call.
#[derive(Clone, Debug)]
pub struct RealFftPlan {
    m: usize,
    half: usize,
    h: usize,
    k: usize,
    w: usize,
    kernel: FftKernel,
    /// Bit-reversal permutation for the `M/2`-point complex transform.
    bitrev: Vec<u32>,
    /// `cos(2 pi t / (M/2))`, `W`-strided.
    tw_cos: Vec<f64>,
    /// `sin(2 pi t / (M/2))`, `W`-strided.
    tw_sin: Vec<f64>,
    /// `cos(2 pi k / M)` for `k = 0..=M/2`, `W`-strided.
    split_cos: Vec<f64>,
    /// `sin(2 pi k / M)` for `k = 0..=M/2`, `W`-strided.
    split_sin: Vec<f64>,
}

/// Default alias-free sample count for `H` retained harmonics.
///
/// `4H + 2` keeps every one of the `2H` Jacobian-conversion harmonics below
/// Nyquist, so `D diag(g) E` is a pure Toeplitz + Hankel matrix with no
/// wrap-around at all.
#[inline]
pub fn default_samples(harmonics: usize) -> usize {
    (4 * harmonics + 2).next_power_of_two().max(8)
}

/// Smallest admissible sample count for `H` retained harmonics.
///
/// At this size the conversion harmonics above Nyquist fold back through
/// `k -> M - k`; [`RealFftPlan::dft_for_conversion`] handles that exactly.
#[inline]
pub fn minimal_samples(harmonics: usize) -> usize {
    (2 * harmonics + 2).next_power_of_two().max(8)
}

impl RealFftPlan {
    /// Builds a plan for `harmonics` retained harmonics.
    ///
    /// `n_samples` defaults to the alias-free [`default_samples`]; an explicit
    /// value must be a power of two of at least [`minimal_samples`].
    pub fn new(
        harmonics: usize,
        n_samples: Option<usize>,
        mode: SimdMode,
    ) -> Result<Self, CircuitError> {
        if harmonics == 0 {
            return Err(CircuitError::Shape(
                "harmonic balance needs at least one harmonic".into(),
            ));
        }
        let minimal = minimal_samples(harmonics);
        let m = match n_samples {
            None => default_samples(harmonics),
            Some(m) => {
                if !m.is_power_of_two() {
                    return Err(CircuitError::Shape(format!(
                        "harmonic balance sample count {m} is not a power of two"
                    )));
                }
                if m < minimal {
                    return Err(CircuitError::Shape(format!(
                        "harmonic balance sample count {m} is below the minimum {minimal} \
                         for {harmonics} harmonics"
                    )));
                }
                m
            }
        };
        let kernel = resolve_kernel(mode);
        let w = kernel.width();
        let half = m / 2;
        let k = 2 * harmonics + 1;

        // Bit reversal over `half` points.
        let bits = half.trailing_zeros();
        let mut bitrev = vec![0u32; half];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = (i as u32).reverse_bits() >> (u32::BITS - bits);
        }

        let two_pi = std::f64::consts::TAU;
        let mut tw_cos = vec![0.0f64; half * w];
        let mut tw_sin = vec![0.0f64; half * w];
        for t in 0..half {
            let angle = two_pi * t as f64 / half as f64;
            let (s, c) = angle.sin_cos();
            for lane in 0..w {
                tw_cos[t * w + lane] = c;
                tw_sin[t * w + lane] = s;
            }
        }

        let mut split_cos = vec![0.0f64; (half + 1) * w];
        let mut split_sin = vec![0.0f64; (half + 1) * w];
        for kk in 0..=half {
            let angle = two_pi * kk as f64 / m as f64;
            let (s, c) = angle.sin_cos();
            for lane in 0..w {
                split_cos[kk * w + lane] = c;
                split_sin[kk * w + lane] = s;
            }
        }

        Ok(Self {
            m,
            half,
            h: harmonics,
            k,
            w,
            kernel,
            bitrev,
            tw_cos,
            tw_sin,
            split_cos,
            split_sin,
        })
    }

    /// Number of time samples `M`.
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.m
    }

    /// Number of retained harmonics `H`.
    #[inline]
    pub fn num_harmonics(&self) -> usize {
        self.h
    }

    /// Real spectrum length per node, `K = 2H + 1`.
    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    /// Lockstep lane count `W`.
    #[inline]
    pub fn lanes(&self) -> usize {
        self.w
    }

    /// Resolved backend.
    #[inline]
    pub fn kernel(&self) -> FftKernel {
        self.kernel
    }

    /// Synthesis operator `E`: half-spectrum `[K][W]` to time samples `[M][W]`.
    ///
    /// `spec` must hold at least `K * W` values and `time` at least `M * W`.
    pub fn idft_to_time(&self, spec: &[f64], time: &mut [f64]) {
        debug_assert!(spec.len() >= self.k * self.w);
        debug_assert!(time.len() >= self.m * self.w);
        let (m, half, h, w) = (self.m, self.half, self.h, self.w);
        FFT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let FftParts { zre, zim, xre, xim } = scratch.parts(half, w);

            // X[0] = M c_0, X[k] = (M/2)(c_k - i s_k) for 1 <= k <= H, else 0.
            for lane in 0..w {
                xre[lane] = m as f64 * spec[lane];
                xim[lane] = 0.0;
            }
            for kk in 1..=h {
                let base = kk * w;
                for lane in 0..w {
                    xre[base + lane] = 0.5 * m as f64 * spec[(2 * kk - 1) * w + lane];
                    xim[base + lane] = -0.5 * m as f64 * spec[(2 * kk) * w + lane];
                }
            }
            for kk in (h + 1)..=half {
                let base = kk * w;
                for lane in 0..w {
                    xre[base + lane] = 0.0;
                    xim[base + lane] = 0.0;
                }
            }

            self.merge_to_z(xre, xim, zre, zim);
            self.fft_complex(zre, zim, true);

            let scale = 2.0 / m as f64;
            for n in 0..half {
                let src = n * w;
                let even = 2 * n * w;
                let odd = (2 * n + 1) * w;
                for lane in 0..w {
                    time[even + lane] = scale * zre[src + lane];
                    time[odd + lane] = scale * zim[src + lane];
                }
            }
        });
    }

    /// Scales a half-spectrum by the `D^T` weights into `scaled` (`K * W`).
    fn scale_transpose(&self, spec: &[f64], scaled: &mut [f64]) {
        let (m, h, w) = (self.m, self.h, self.w);
        let inv_m = 1.0 / m as f64;
        let two_inv_m = 2.0 / m as f64;
        for lane in 0..w {
            scaled[lane] = spec[lane] * inv_m;
        }
        for kk in 1..=h {
            for lane in 0..w {
                scaled[(2 * kk - 1) * w + lane] = spec[(2 * kk - 1) * w + lane] * two_inv_m;
                scaled[(2 * kk) * w + lane] = spec[(2 * kk) * w + lane] * two_inv_m;
            }
        }
    }

    /// Analysis operator `D`: time samples `[M][W]` to half-spectrum `[K][W]`.
    ///
    /// Satisfies `D E = I_K` to rounding error. `time` must hold at least
    /// `M * W` values and `spec` at least `K * W`.
    pub fn dft_from_time(&self, time: &[f64], spec: &mut [f64]) {
        debug_assert!(time.len() >= self.m * self.w);
        debug_assert!(spec.len() >= self.k * self.w);
        let (m, half, h, w) = (self.m, self.half, self.h, self.w);
        FFT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let FftParts { zre, zim, xre, xim } = scratch.parts(half, w);

            self.interleave_to_z(time, zre, zim);
            self.fft_complex(zre, zim, false);
            self.split_from_z(zre, zim, xre, xim, h);

            let inv_m = 1.0 / m as f64;
            let two_inv_m = 2.0 / m as f64;
            for lane in 0..w {
                spec[lane] = xre[lane] * inv_m;
            }
            for kk in 1..=h {
                let base = kk * w;
                for lane in 0..w {
                    spec[(2 * kk - 1) * w + lane] = xre[base + lane] * two_inv_m;
                    spec[(2 * kk) * w + lane] = -xim[base + lane] * two_inv_m;
                }
            }
        });
    }

    /// Exact matrix transpose `D^T` of [`RealFftPlan::dft_from_time`].
    ///
    /// Scales `c_0` by `1/M` and every `(c_k, s_k)` by `2/M`, then applies the
    /// synthesis operator, so `lambda^T (D f) == (D^T lambda)^T f` holds to
    /// rounding error for every `lambda` and `f`.
    pub fn dft_transpose_to_time(&self, spec: &[f64], time: &mut [f64]) {
        debug_assert!(spec.len() >= self.k * self.w);
        debug_assert!(time.len() >= self.m * self.w);
        let w = self.w;
        // A dedicated thread-local keeps the scaled spectrum alive across the
        // nested `FFT_SCRATCH` borrow inside `idft_to_time`.
        FFT_SCALED.with(|cell| {
            let mut scaled = cell.borrow_mut();
            scaled.ensure(self.k * w);
            self.scale_transpose(spec, scaled.as_mut_slice());
            self.idft_to_time(scaled.as_slice(), time);
        });
    }

    /// Full real spectrum of `g` up to harmonic `2H`, for the exact
    /// Toeplitz + Hankel conversion matrix `D diag(g) E`.
    ///
    /// `g0` receives the DC average `(1/M) sum g`, and `gc` / `gs` receive
    /// `(2/M) sum_m g_m cos(2 pi n m / M)` and `(2/M) sum_m g_m sin(2 pi n m / M)`
    /// for `n = 1..=2H`, with modular wrap-around `n -> M - n` already folded in
    /// so the result is exact for **any** admissible `M`. Index `0` of `gc` is
    /// set to `g0` and index `0` of `gs` to zero, which makes the stamp kernels
    /// branch-free.
    ///
    /// `time` must hold at least `M * W` values; `g0` at least `W`; `gc` and
    /// `gs` at least `(2H + 1) * W`.
    pub fn dft_for_conversion(&self, time: &[f64], g0: &mut [f64], gc: &mut [f64], gs: &mut [f64]) {
        debug_assert!(time.len() >= self.m * self.w);
        debug_assert!(g0.len() >= self.w);
        debug_assert!(gc.len() >= (2 * self.h + 1) * self.w);
        debug_assert!(gs.len() >= (2 * self.h + 1) * self.w);
        let (m, half, h, w) = (self.m, self.half, self.h, self.w);
        let kmax = (2 * h).min(half);
        FFT_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let FftParts { zre, zim, xre, xim } = scratch.parts(half, w);

            self.interleave_to_z(time, zre, zim);
            self.fft_complex(zre, zim, false);
            self.split_from_z(zre, zim, xre, xim, kmax);

            let inv_m = 1.0 / m as f64;
            let two_inv_m = 2.0 / m as f64;
            for lane in 0..w {
                let dc = xre[lane] * inv_m;
                g0[lane] = dc;
                gc[lane] = dc;
                gs[lane] = 0.0;
            }
            for n in 1..=2 * h {
                let dst = n * w;
                if n <= half {
                    let src = n * w;
                    for lane in 0..w {
                        gc[dst + lane] = xre[src + lane] * two_inv_m;
                        gs[dst + lane] = -xim[src + lane] * two_inv_m;
                    }
                } else {
                    // Wrap-around: G_c(n) = G_c(M - n), G_s(n) = -G_s(M - n).
                    let src = (m - n) * w;
                    for lane in 0..w {
                        gc[dst + lane] = xre[src + lane] * two_inv_m;
                        gs[dst + lane] = xim[src + lane] * two_inv_m;
                    }
                }
            }
        });
    }

    /// `z[n] = x[2n] + i x[2n+1]`.
    fn interleave_to_z(&self, time: &[f64], zre: &mut [f64], zim: &mut [f64]) {
        let (half, w) = (self.half, self.w);
        for n in 0..half {
            let even = 2 * n * w;
            let odd = (2 * n + 1) * w;
            let dst = n * w;
            for lane in 0..w {
                zre[dst + lane] = time[even + lane];
                zim[dst + lane] = time[odd + lane];
            }
        }
    }

    /// Forward split: `X[k] = E[k] + W_M^k O[k]` for `k = 0..=kmax`.
    fn split_from_z(
        &self,
        zre: &[f64],
        zim: &[f64],
        xre: &mut [f64],
        xim: &mut [f64],
        kmax: usize,
    ) {
        let (half, w) = (self.half, self.w);
        let half_f = 0.5;
        for k in 0..=kmax {
            let kk = k % half;
            let kc = (half - k) % half;
            let zk = kk * w;
            let zc = kc * w;
            let sc = self.split_cos[k * w];
            let ss = self.split_sin[k * w];
            let dst = k * w;
            for lane in 0..w {
                let (ar, ai) = (zre[zk + lane], zim[zk + lane]);
                let (br, bi) = (zre[zc + lane], -zim[zc + lane]);
                // E = (Zk + conj(Zc)) / 2
                let er = half_f * (ar + br);
                let ei = half_f * (ai + bi);
                // O = -i (Zk - conj(Zc)) / 2  ->  (di, -dr) / 2
                let dr = ar - br;
                let di = ai - bi;
                let or = half_f * di;
                let oi = -half_f * dr;
                // X = E + W^k O, W^k = (cos, -sin)
                xre[dst + lane] = er + (sc * or + ss * oi);
                xim[dst + lane] = ei + (sc * oi - ss * or);
            }
        }
    }

    /// Inverse merge: `Z[k] = E[k] + i O[k]` from the half-spectrum.
    fn merge_to_z(&self, xre: &[f64], xim: &[f64], zre: &mut [f64], zim: &mut [f64]) {
        let (half, w) = (self.half, self.w);
        let half_f = 0.5;
        for k in 0..half {
            let kc = half - k;
            let xk = k * w;
            let xc = kc * w;
            let sc = self.split_cos[k * w];
            let ss = self.split_sin[k * w];
            let dst = k * w;
            for lane in 0..w {
                let (ar, ai) = (xre[xk + lane], xim[xk + lane]);
                let (br, bi) = (xre[xc + lane], -xim[xc + lane]);
                // E = (Xk + conj(X[half-k])) / 2
                let er = half_f * (ar + br);
                let ei = half_f * (ai + bi);
                // O = W^{-k} (Xk - conj(X[half-k])) / 2, W^{-k} = (cos, +sin)
                let dr = half_f * (ar - br);
                let di = half_f * (ai - bi);
                let or = sc * dr - ss * di;
                let oi = sc * di + ss * dr;
                // Z = E + i O
                zre[dst + lane] = er - oi;
                zim[dst + lane] = ei + or;
            }
        }
    }

    /// In-place `M/2`-point radix-2 Cooley–Tukey transform over `W` lanes.
    fn fft_complex(&self, zre: &mut [f64], zim: &mut [f64], inverse: bool) {
        fft_complex_raw(
            self.kernel,
            self.w,
            self.half,
            &self.bitrev,
            &self.tw_cos,
            &self.tw_sin,
            zre,
            zim,
            inverse,
        );
    }

    /// `z[n] = x[2n] + i x[2n+1]`.
    pub(crate) fn interleave_to_z_slice(
        half: usize,
        w: usize,
        time: &[f64],
        zre: &mut [f64],
        zim: &mut [f64],
    ) {
        for n in 0..half {
            let even = 2 * n * w;
            let odd = (2 * n + 1) * w;
            let dst = n * w;
            for lane in 0..w {
                zre[dst + lane] = time[even + lane];
                zim[dst + lane] = time[odd + lane];
            }
        }
    }

    /// Forward split: `X[k] = E[k] + W_M^k O[k]` for `k = 0..=kmax`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn split_from_z_slice(
        half: usize,
        w: usize,
        split_cos: &[f64],
        split_sin: &[f64],
        zre: &[f64],
        zim: &[f64],
        xre: &mut [f64],
        xim: &mut [f64],
        kmax: usize,
    ) {
        let half_f = 0.5;
        for k in 0..=kmax {
            let kk = k % half;
            let kc = (half - k) % half;
            let zk = kk * w;
            let zc = kc * w;
            let sc = split_cos[k * w];
            let ss = split_sin[k * w];
            let dst = k * w;
            for lane in 0..w {
                let (ar, ai) = (zre[zk + lane], zim[zk + lane]);
                let (br, bi) = (zre[zc + lane], -zim[zc + lane]);
                let er = half_f * (ar + br);
                let ei = half_f * (ai + bi);
                let dr = ar - br;
                let di = ai - bi;
                let or = half_f * di;
                let oi = -half_f * dr;
                xre[dst + lane] = er + (sc * or + ss * oi);
                xim[dst + lane] = ei + (sc * oi - ss * or);
            }
        }
    }

    /// Inverse merge: `Z[k] = E[k] + i O[k]` from the half-spectrum.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn merge_to_z_slice(
        half: usize,
        w: usize,
        split_cos: &[f64],
        split_sin: &[f64],
        xre: &[f64],
        xim: &[f64],
        zre: &mut [f64],
        zim: &mut [f64],
    ) {
        let half_f = 0.5;
        for k in 0..half {
            let kc = half - k;
            let xk = k * w;
            let xc = kc * w;
            let sc = split_cos[k * w];
            let ss = split_sin[k * w];
            let dst = k * w;
            for lane in 0..w {
                let (ar, ai) = (xre[xk + lane], xim[xk + lane]);
                let (br, bi) = (xre[xc + lane], -xim[xc + lane]);
                let er = half_f * (ar + br);
                let ei = half_f * (ai + bi);
                let dr = half_f * (ar - br);
                let di = half_f * (ai - bi);
                let or = sc * dr - ss * di;
                let oi = sc * di + ss * dr;
                zre[dst + lane] = er - oi;
                zim[dst + lane] = ei + or;
            }
        }
    }
}

/// In-place `n`-point radix-2 Cooley–Tukey complex FFT over `w` SoA lanes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fft_complex_raw(
    kernel: FftKernel,
    w: usize,
    n: usize,
    bitrev: &[u32],
    tw_cos: &[f64],
    tw_sin: &[f64],
    zre: &mut [f64],
    zim: &mut [f64],
    inverse: bool,
) {
    for i in 0..n {
        let j = bitrev[i] as usize;
        if i < j {
            let (a, b) = (i * w, j * w);
            for lane in 0..w {
                zre.swap(a + lane, b + lane);
                zim.swap(a + lane, b + lane);
            }
        }
    }
    match kernel {
        FftKernel::Scalar => {
            fft_scalar(tw_cos, tw_sin, zre, zim, n, w, inverse);
        }
        #[cfg(target_arch = "x86_64")]
        FftKernel::Avx2 => unsafe {
            x86::fft_avx2(tw_cos, tw_sin, zre, zim, n, w, inverse);
        },
        #[cfg(target_arch = "x86_64")]
        FftKernel::Avx512 => unsafe {
            x86::fft_avx512(tw_cos, tw_sin, zre, zim, n, w, inverse);
        },
        #[cfg(not(target_arch = "x86_64"))]
        FftKernel::Avx2 | FftKernel::Avx512 => {
            fft_scalar(tw_cos, tw_sin, zre, zim, n, w, inverse);
        }
    }
}

/// Portable butterfly replay over `W` lanes.
fn fft_scalar(
    tw_cos: &[f64],
    tw_sin: &[f64],
    zre: &mut [f64],
    zim: &mut [f64],
    half: usize,
    w: usize,
    inverse: bool,
) {
    let mut len = 2usize;
    while len <= half {
        let half_len = len / 2;
        let step = half / len;
        let mut base = 0usize;
        while base < half {
            for j in 0..half_len {
                let tw = j * step;
                let (wr, wi) = (tw_cos[tw * w], tw_sin[tw * w]);
                let a = (base + j) * w;
                let b = a + half_len * w;
                for lane in 0..w {
                    let (zrb, zib) = (zre[b + lane], zim[b + lane]);
                    let (tre, tim) = if inverse {
                        (wr * zrb - wi * zib, wr * zib + wi * zrb)
                    } else {
                        (wr * zrb + wi * zib, wr * zib - wi * zrb)
                    };
                    let (zra, zia) = (zre[a + lane], zim[a + lane]);
                    zre[a + lane] = zra + tre;
                    zim[a + lane] = zia + tim;
                    zre[b + lane] = zra - tre;
                    zim[b + lane] = zia - tim;
                }
            }
            base += len;
        }
        len *= 2;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// AVX2 (`W = 4`) lockstep butterflies. Every operation is a straight-line
    /// lane-wise FMA — no cross-lane shuffles.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn fft_avx2(
        tw_cos: &[f64],
        tw_sin: &[f64],
        zre: &mut [f64],
        zim: &mut [f64],
        half: usize,
        w: usize,
        inverse: bool,
    ) {
        debug_assert_eq!(w, 4);
        let zrp = zre.as_mut_ptr();
        let zip = zim.as_mut_ptr();
        let mut len = 2usize;
        while len <= half {
            let half_len = len / 2;
            let step = half / len;
            let mut base = 0usize;
            while base < half {
                for j in 0..half_len {
                    let tw = j * step * w;
                    let wr = _mm256_loadu_pd(tw_cos.as_ptr().add(tw));
                    let wi = _mm256_loadu_pd(tw_sin.as_ptr().add(tw));
                    let a = (base + j) * w;
                    let b = a + half_len * w;
                    let zrb = _mm256_loadu_pd(zrp.add(b));
                    let zib = _mm256_loadu_pd(zip.add(b));
                    let (tre, tim) = if inverse {
                        (
                            _mm256_fnmadd_pd(wi, zib, _mm256_mul_pd(wr, zrb)),
                            _mm256_fmadd_pd(wi, zrb, _mm256_mul_pd(wr, zib)),
                        )
                    } else {
                        (
                            _mm256_fmadd_pd(wi, zib, _mm256_mul_pd(wr, zrb)),
                            _mm256_fnmadd_pd(wi, zrb, _mm256_mul_pd(wr, zib)),
                        )
                    };
                    let zra = _mm256_loadu_pd(zrp.add(a));
                    let zia = _mm256_loadu_pd(zip.add(a));
                    _mm256_storeu_pd(zrp.add(a), _mm256_add_pd(zra, tre));
                    _mm256_storeu_pd(zip.add(a), _mm256_add_pd(zia, tim));
                    _mm256_storeu_pd(zrp.add(b), _mm256_sub_pd(zra, tre));
                    _mm256_storeu_pd(zip.add(b), _mm256_sub_pd(zia, tim));
                }
                base += len;
            }
            len *= 2;
        }
    }

    /// AVX-512 (`W = 8`) lockstep butterflies. Every operation is a
    /// straight-line lane-wise FMA — no cross-lane shuffles.
    #[target_feature(enable = "avx512f,avx512dq,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn fft_avx512(
        tw_cos: &[f64],
        tw_sin: &[f64],
        zre: &mut [f64],
        zim: &mut [f64],
        half: usize,
        w: usize,
        inverse: bool,
    ) {
        debug_assert_eq!(w, 8);
        let zrp = zre.as_mut_ptr();
        let zip = zim.as_mut_ptr();
        let mut len = 2usize;
        while len <= half {
            let half_len = len / 2;
            let step = half / len;
            let mut base = 0usize;
            while base < half {
                for j in 0..half_len {
                    let tw = j * step * w;
                    let wr = _mm512_loadu_pd(tw_cos.as_ptr().add(tw));
                    let wi = _mm512_loadu_pd(tw_sin.as_ptr().add(tw));
                    let a = (base + j) * w;
                    let b = a + half_len * w;
                    let zrb = _mm512_loadu_pd(zrp.add(b));
                    let zib = _mm512_loadu_pd(zip.add(b));
                    let (tre, tim) = if inverse {
                        (
                            _mm512_fnmadd_pd(wi, zib, _mm512_mul_pd(wr, zrb)),
                            _mm512_fmadd_pd(wi, zrb, _mm512_mul_pd(wr, zib)),
                        )
                    } else {
                        (
                            _mm512_fmadd_pd(wi, zib, _mm512_mul_pd(wr, zrb)),
                            _mm512_fnmadd_pd(wi, zrb, _mm512_mul_pd(wr, zib)),
                        )
                    };
                    let zra = _mm512_loadu_pd(zrp.add(a));
                    let zia = _mm512_loadu_pd(zip.add(a));
                    _mm512_storeu_pd(zrp.add(a), _mm512_add_pd(zra, tre));
                    _mm512_storeu_pd(zip.add(a), _mm512_add_pd(zia, tim));
                    _mm512_storeu_pd(zrp.add(b), _mm512_sub_pd(zra, tre));
                    _mm512_storeu_pd(zip.add(b), _mm512_sub_pd(zia, tim));
                }
                base += len;
            }
            len *= 2;
        }
    }
}

/// Resolves a [`SimdMode`] request against the running CPU.
pub(crate) fn resolve_kernel(mode: SimdMode) -> FftKernel {
    #[cfg(target_arch = "x86_64")]
    {
        let avx2 = std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma");
        let avx512 = std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma");
        return match mode {
            SimdMode::Off => FftKernel::Scalar,
            SimdMode::Avx2 => {
                if avx2 {
                    FftKernel::Avx2
                } else {
                    FftKernel::Scalar
                }
            }
            SimdMode::Avx512 => {
                if avx512 {
                    FftKernel::Avx512
                } else if avx2 {
                    FftKernel::Avx2
                } else {
                    FftKernel::Scalar
                }
            }
            SimdMode::Auto => {
                if avx512 {
                    FftKernel::Avx512
                } else if avx2 {
                    FftKernel::Avx2
                } else {
                    FftKernel::Scalar
                }
            }
        };
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = mode;
        FftKernel::Scalar
    }
}
