//! Zero-allocation lockstep 2D real-to-half-spectrum FFT engine for Two-Tone
//! Harmonic Balance ([`crate::hb2`]).
//!
//! Represents signals on the 2-torus `(theta_1, theta_2) in [0, 2*pi)^2` using
//! a canonical positive half-plane truncation `S^+`:
//!
//! ```text
//! S^+ = { (k1, k2) in trunc : (k1 > 0) or (k1 == 0 and k2 > 0) }
//! ```
//!
//! Each node's real spectrum `X in R^K` (`K = 1 + 2 |S^+|`) is packed as
//! `[c_{0,0}, c_0, s_0, c_1, s_1, ...]` representing:
//!
//! ```text
//! x(theta_1, theta_2) = c_{0,0}
//!   + sum_{p in S^+} ( c_p cos(k1_p theta_1 + k2_p theta_2)
//!                   + s_p sin(k1_p theta_1 + k2_p theta_2) )
//! ```
//!
//! Both [`TwoToneTruncation::Diamond`] (`|k1| + |k2| <= H`) and
//! [`TwoToneTruncation::Box`] (`|k1| <= H1, |k2| <= H2`) are supported.
//!
//! The separable 2D transform runs a 1D real half-spectrum FFT along axis 2
//! (`M_2` points, reusing [`crate::hb_fft`]'s half-size complex packing) and
//! a 1D complex FFT along axis 1 (`M_1` points) for `u2 in 0..=H_{2,max}`.
//! All operations execute in lockstep across `W` Structure-of-Arrays lanes
//! (`Scalar` `W=1`, `Avx2` `W=4`, `Avx512` `W=8`) using 64-byte-aligned
//! thread-local scratch buffers grown once per shape — **zero heap allocations**
//! in the hot loop.

use crate::ac_simd::AlignedBuf;
use crate::hb_fft::{fft_complex_raw, resolve_kernel, FftKernel, RealFftPlan};
use crate::CircuitError;
use zym_core::SimdMode;

/// 2D frequency-domain truncation geometry for Two-Tone Harmonic Balance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoToneTruncation {
    /// Diamond truncation: `|k1| + |k2| <= order`.
    /// Ideal for closely spaced two-tone PA/LNA intermodulation (`IMD3` / `IMD5`).
    Diamond { order: usize },
    /// Rectangular box truncation: `|k1| <= h1` and `|k2| <= h2`.
    /// Ideal for strong-LO (`f1`) + moderate-RF (`f2`) mixers.
    Box { h1: usize, h2: usize },
}

impl TwoToneTruncation {
    /// Maximum harmonic index along axis 1 (`|k1| <= h1_max`).
    #[inline]
    pub fn h1_max(self) -> usize {
        match self {
            Self::Diamond { order } => order,
            Self::Box { h1, .. } => h1,
        }
    }

    /// Maximum harmonic index along axis 2 (`|k2| <= h2_max`).
    #[inline]
    pub fn h2_max(self) -> usize {
        match self {
            Self::Diamond { order } => order,
            Self::Box { h2, .. } => h2,
        }
    }

    /// Validates that the truncation has at least one positive harmonic on each axis.
    pub fn validate(self) -> Result<(), CircuitError> {
        match self {
            Self::Diamond { order } if order == 0 => Err(CircuitError::Shape(
                "two-tone Diamond truncation order must be at least 1".into(),
            )),
            Self::Box { h1, h2 } if h1 == 0 || h2 == 0 => Err(CircuitError::Shape(
                "two-tone Box truncation h1 and h2 must both be at least 1".into(),
            )),
            _ => Ok(()),
        }
    }

    /// Number of positive half-plane frequency pairs `|S^+|`.
    #[inline]
    pub fn num_pairs(self) -> usize {
        match self {
            Self::Diamond { order } => order * order + order,
            Self::Box { h1, h2 } => h2 + h1 * (2 * h2 + 1),
        }
    }

    /// Real spectrum length per unknown, `K = 1 + 2 |S^+|`.
    #[inline]
    pub fn spectrum_len(self) -> usize {
        1 + 2 * self.num_pairs()
    }
}

/// Spectrum slot descriptor returned by [`RealFft2DPlan::tone_slot`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToneSlot {
    /// Index of the cosine (or DC) coefficient inside a node's `[K]` spectrum.
    pub cos_idx: usize,
    /// Index of the sine coefficient, or `None` for DC `(0, 0)`.
    pub sin_idx: Option<usize>,
    /// `+1.0` when `(k1, k2) in S^+`, `-1.0` when `(-k1, -k2) in S^+` (conjugate),
    /// `0.0` for DC.
    pub sin_sign: f64,
}

/// Default alias-free torus sample counts `(M_1, M_2)` for `trunc`.
#[inline]
pub fn default_two_tone_samples(trunc: TwoToneTruncation) -> (usize, usize) {
    (
        (4 * trunc.h1_max() + 2).next_power_of_two().max(8),
        (4 * trunc.h2_max() + 2).next_power_of_two().max(8),
    )
}

/// Smallest admissible torus sample counts `(M_1, M_2)` for `trunc`.
#[inline]
pub fn minimal_two_tone_samples(trunc: TwoToneTruncation) -> (usize, usize) {
    (
        (2 * trunc.h1_max() + 2).next_power_of_two().max(8),
        (2 * trunc.h2_max() + 2).next_power_of_two().max(8),
    )
}

/// Thread-local 64-byte aligned working storage for [`RealFft2DPlan`].
#[derive(Clone, Debug, Default)]
struct Fft2Scratch {
    zre: AlignedBuf,
    zim: AlignedBuf,
    xre: AlignedBuf,
    xim: AlignedBuf,
    fre: AlignedBuf,
    fim: AlignedBuf,
}

struct Fft2Parts<'a> {
    zre: &'a mut [f64],
    zim: &'a mut [f64],
    xre: &'a mut [f64],
    xim: &'a mut [f64],
    fre: &'a mut [f64],
    fim: &'a mut [f64],
}

impl Fft2Scratch {
    fn parts(&mut self, m1: usize, half2: usize, h2_max: usize, w: usize) -> Fft2Parts<'_> {
        let len_m1 = m1 * w;
        let len_half2 = half2 * w;
        let len_z = len_m1.max(len_half2);
        let len_x = (half2 + 1) * w;
        let len_f = (h2_max + 1) * m1 * w;
        self.zre.ensure(len_z);
        self.zim.ensure(len_z);
        self.xre.ensure(len_x);
        self.xim.ensure(len_x);
        self.fre.ensure(len_f);
        self.fim.ensure(len_f);
        Fft2Parts {
            zre: self.zre.as_mut_slice(),
            zim: self.zim.as_mut_slice(),
            xre: self.xre.as_mut_slice(),
            xim: self.xim.as_mut_slice(),
            fre: self.fre.as_mut_slice(),
            fim: self.fim.as_mut_slice(),
        }
    }
}

thread_local! {
    static FFT2_SCRATCH: std::cell::RefCell<Fft2Scratch> =
        std::cell::RefCell::new(Fft2Scratch::default());
    static FFT2_SCALED: std::cell::RefCell<AlignedBuf> =
        std::cell::RefCell::new(AlignedBuf::default());
}

/// Precomputed-twiddle 2D real-to-half-spectrum FFT plan on the `(M_1, M_2)` torus.
///
/// All public transform methods operate on `W`-lane Structure-of-Arrays buffers
/// (`spec`: `[K][W]`, `time`: `[M_1 * M_2][W]` with `q = m_1 * M_2 + m_2`) and
/// allocate nothing after the first warm-up call.
#[derive(Clone, Debug)]
pub struct RealFft2DPlan {
    trunc: TwoToneTruncation,
    m1: usize,
    m2: usize,
    half2: usize,
    h1_max: usize,
    h2_max: usize,
    k: usize,
    w: usize,
    kernel: FftKernel,
    /// Canonical positive half-plane pairs `S^+`, length `(K - 1) / 2`.
    pairs: Vec<(isize, isize)>,
    /// Dense O(1) lookup table indexed by `(k1 + h1_max) * (2*h2_max + 1) + (k2 + h2_max)`.
    /// Values: `i32::MIN` = out of truncation, `0` = DC, `+(p+1)` = `S^+` pair `p`,
    /// `-(p+1)` = conjugate pair `(-k1, -k2)` in `S^+`.
    slot_table: Vec<i32>,
    // Axis-1 (`M_1`-point complex FFT) tables
    bitrev1: Vec<u32>,
    tw1_cos: Vec<f64>,
    tw1_sin: Vec<f64>,
    // Axis-2 (`M_2 / 2`-point complex FFT + real split/merge) tables
    bitrev2: Vec<u32>,
    tw2_cos: Vec<f64>,
    tw2_sin: Vec<f64>,
    split2_cos: Vec<f64>,
    split2_sin: Vec<f64>,
}

fn validate_axis_samples(
    axis: usize,
    n_samples: Option<usize>,
    h_max: usize,
) -> Result<usize, CircuitError> {
    let minimal = (2 * h_max + 2).next_power_of_two().max(8);
    let default = (4 * h_max + 2).next_power_of_two().max(8);
    match n_samples {
        None => Ok(default),
        Some(m) => {
            if !m.is_power_of_two() {
                return Err(CircuitError::Shape(format!(
                    "two-tone HB axis-{axis} sample count {m} is not a power of two"
                )));
            }
            if m < minimal {
                return Err(CircuitError::Shape(format!(
                    "two-tone HB axis-{axis} sample count {m} is below minimum {minimal} for harmonic max {h_max}"
                )));
            }
            Ok(m)
        }
    }
}

fn build_complex_tables(n: usize, w: usize) -> (Vec<u32>, Vec<f64>, Vec<f64>) {
    let bits = n.trailing_zeros();
    let mut bitrev = vec![0u32; n];
    for (i, slot) in bitrev.iter_mut().enumerate() {
        *slot = (i as u32).reverse_bits() >> (u32::BITS - bits);
    }
    let mut tw_cos = vec![0.0f64; n * w];
    let mut tw_sin = vec![0.0f64; n * w];
    let tau = std::f64::consts::TAU;
    for t in 0..n {
        let angle = tau * t as f64 / n as f64;
        let (s, c) = angle.sin_cos();
        for lane in 0..w {
            tw_cos[t * w + lane] = c;
            tw_sin[t * w + lane] = s;
        }
    }
    (bitrev, tw_cos, tw_sin)
}

impl RealFft2DPlan {
    /// Builds a 2D real FFT plan for `trunc` and optional `(n_samples_1, n_samples_2)`.
    pub fn new(
        trunc: TwoToneTruncation,
        n_samples_1: Option<usize>,
        n_samples_2: Option<usize>,
        mode: SimdMode,
    ) -> Result<Self, CircuitError> {
        trunc.validate()?;
        let h1_max = trunc.h1_max();
        let h2_max = trunc.h2_max();
        let m1 = validate_axis_samples(1, n_samples_1, h1_max)?;
        let m2 = validate_axis_samples(2, n_samples_2, h2_max)?;
        let half2 = m2 / 2;

        let kernel = resolve_kernel(mode);
        let w = kernel.width();

        // Canonical positive half-plane S^+: (0, 1..=h2_max), then k1=1..=h1_max.
        let mut pairs = Vec::with_capacity(trunc.num_pairs());
        for k2 in 1..=(h2_max as isize) {
            pairs.push((0, k2));
        }
        for k1 in 1..=(h1_max as isize) {
            let k2_lim = match trunc {
                TwoToneTruncation::Diamond { order } => (order as isize) - k1,
                TwoToneTruncation::Box { h2, .. } => h2 as isize,
            };
            for k2 in -k2_lim..=k2_lim {
                pairs.push((k1, k2));
            }
        }
        debug_assert_eq!(pairs.len(), trunc.num_pairs());
        let k = 1 + 2 * pairs.len();

        let stride2 = 2 * h2_max + 1;
        let stride1 = 2 * h1_max + 1;
        let mut slot_table = vec![i32::MIN; stride1 * stride2];
        let table_idx = |k1: isize, k2: isize| -> usize {
            (k1 + h1_max as isize) as usize * stride2 + (k2 + h2_max as isize) as usize
        };
        slot_table[table_idx(0, 0)] = 0;
        for (p, &(k1, k2)) in pairs.iter().enumerate() {
            let code = (p as i32) + 1;
            slot_table[table_idx(k1, k2)] = code;
            slot_table[table_idx(-k1, -k2)] = -code;
        }

        let (bitrev1, tw1_cos, tw1_sin) = build_complex_tables(m1, w);
        let (bitrev2, tw2_cos, tw2_sin) = build_complex_tables(half2, w);

        let mut split2_cos = vec![0.0f64; (half2 + 1) * w];
        let mut split2_sin = vec![0.0f64; (half2 + 1) * w];
        let tau = std::f64::consts::TAU;
        for kk in 0..=half2 {
            let angle = tau * kk as f64 / m2 as f64;
            let (s, c) = angle.sin_cos();
            for lane in 0..w {
                split2_cos[kk * w + lane] = c;
                split2_sin[kk * w + lane] = s;
            }
        }

        Ok(Self {
            trunc,
            m1,
            m2,
            half2,
            h1_max,
            h2_max,
            k,
            w,
            kernel,
            pairs,
            slot_table,
            bitrev1,
            tw1_cos,
            tw1_sin,
            bitrev2,
            tw2_cos,
            tw2_sin,
            split2_cos,
            split2_sin,
        })
    }

    #[inline]
    pub fn truncation(&self) -> TwoToneTruncation {
        self.trunc
    }

    #[inline]
    pub fn sample_shape(&self) -> (usize, usize) {
        (self.m1, self.m2)
    }

    #[inline]
    pub fn num_samples(&self) -> usize {
        self.m1 * self.m2
    }

    #[inline]
    pub fn spectrum_len(&self) -> usize {
        self.k
    }

    /// Number of retained tones including DC: `1 + |S^+|`.
    #[inline]
    pub fn num_tones(&self) -> usize {
        1 + self.pairs.len()
    }

    #[inline]
    pub fn pairs(&self) -> &[(isize, isize)] {
        &self.pairs
    }

    #[inline]
    pub fn lanes(&self) -> usize {
        self.w
    }

    #[inline]
    pub fn kernel(&self) -> FftKernel {
        self.kernel
    }

    /// Exact O(1) lookup of `(k1, k2)` in the packed real spectrum.
    /// Handles conjugate pairs `(-k1, -k2) in S^+` by returning `sin_sign = -1.0`.
    #[inline]
    pub fn tone_slot(&self, k1: isize, k2: isize) -> Option<ToneSlot> {
        let h1 = self.h1_max as isize;
        let h2 = self.h2_max as isize;
        if k1 < -h1 || k1 > h1 || k2 < -h2 || k2 > h2 {
            return None;
        }
        let stride2 = 2 * self.h2_max + 1;
        let idx = (k1 + h1) as usize * stride2 + (k2 + h2) as usize;
        let code = self.slot_table[idx];
        if code == i32::MIN {
            None
        } else if code == 0 {
            Some(ToneSlot {
                cos_idx: 0,
                sin_idx: None,
                sin_sign: 0.0,
            })
        } else if code > 0 {
            let p = (code - 1) as usize;
            Some(ToneSlot {
                cos_idx: 1 + 2 * p,
                sin_idx: Some(2 + 2 * p),
                sin_sign: 1.0,
            })
        } else {
            let p = (-code - 1) as usize;
            Some(ToneSlot {
                cos_idx: 1 + 2 * p,
                sin_idx: Some(2 + 2 * p),
                sin_sign: -1.0,
            })
        }
    }

    /// 2D synthesis operator `E_2`: half-spectrum `[K][W]` -> torus samples `[M_1 * M_2][W]`.
    ///
    /// Sample `(m1, m2)` is stored at index `(m1 * M_2 + m2) * W + lane`.
    pub fn idft2_to_time(&self, spec: &[f64], time: &mut [f64]) {
        debug_assert!(spec.len() >= self.k * self.w);
        debug_assert!(time.len() >= self.m1 * self.m2 * self.w);
        let (m1, m2, half2, h2_max, w) = (self.m1, self.m2, self.half2, self.h2_max, self.w);

        FFT2_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let Fft2Parts {
                zre,
                zim,
                xre,
                xim,
                fre,
                fim,
            } = scratch.parts(m1, half2, h2_max, w);

            let col_len = m1 * w;
            fre[..(h2_max + 1) * col_len].fill(0.0);
            fim[..(h2_max + 1) * col_len].fill(0.0);

            // Pack 2D Fourier coefficients into columns u2 in 0..=h2_max (unscaled by M1*M2,
            // since the inverse axis-1 FFT is unscaled and axis-2 merges without 1/M2).
            for lane in 0..w {
                fre[lane] = spec[lane];
            }
            for (p, &(k1, k2)) in self.pairs.iter().enumerate() {
                let c_base = (1 + 2 * p) * w;
                let s_base = (2 + 2 * p) * w;
                if k2 > 0 {
                    let u1 = k1 as usize;
                    let u2 = k2 as usize;
                    let dst = (u2 * m1 + u1) * w;
                    for lane in 0..w {
                        fre[dst + lane] = 0.5 * spec[c_base + lane];
                        fim[dst + lane] = -0.5 * spec[s_base + lane];
                    }
                } else if k2 == 0 {
                    let u1 = k1 as usize;
                    let u1_c = m1 - u1;
                    let dst1 = u1 * w;
                    let dst2 = u1_c * w;
                    for lane in 0..w {
                        let c = 0.5 * spec[c_base + lane];
                        let s = 0.5 * spec[s_base + lane];
                        fre[dst1 + lane] = c;
                        fim[dst1 + lane] = -s;
                        fre[dst2 + lane] = c;
                        fim[dst2 + lane] = s;
                    }
                } else {
                    // k2 < 0, k1 > 0: conjugate (-k1, -k2) lies at (m1 - k1, -k2).
                    let u1 = m1 - k1 as usize;
                    let u2 = (-k2) as usize;
                    let dst = (u2 * m1 + u1) * w;
                    for lane in 0..w {
                        fre[dst + lane] = 0.5 * spec[c_base + lane];
                        fim[dst + lane] = 0.5 * spec[s_base + lane];
                    }
                }
            }

            // Step 1: Inverse M_1-point complex FFT along axis 1 for each u2 in 0..=h2_max.
            for u2 in 0..=h2_max {
                let col = u2 * col_len;
                fft_complex_raw(
                    self.kernel,
                    w,
                    m1,
                    &self.bitrev1,
                    &self.tw1_cos,
                    &self.tw1_sin,
                    &mut fre[col..col + col_len],
                    &mut fim[col..col + col_len],
                    true,
                );
            }

            // Step 2: For each m1_i, merge and run inverse M_2/2-point complex FFT.
            let x_full = (half2 + 1) * w;
            let z_full = half2 * w;
            for m1_i in 0..m1 {
                xre[..x_full].fill(0.0);
                xim[..x_full].fill(0.0);
                for u2 in 0..=h2_max {
                    let src = (u2 * m1 + m1_i) * w;
                    let dst = u2 * w;
                    for lane in 0..w {
                        xre[dst + lane] = fre[src + lane];
                        xim[dst + lane] = fim[src + lane];
                    }
                }
                RealFftPlan::merge_to_z_slice(
                    half2,
                    w,
                    &self.split2_cos,
                    &self.split2_sin,
                    xre,
                    xim,
                    zre,
                    zim,
                );
                fft_complex_raw(
                    self.kernel,
                    w,
                    half2,
                    &self.bitrev2,
                    &self.tw2_cos,
                    &self.tw2_sin,
                    &mut zre[..z_full],
                    &mut zim[..z_full],
                    true,
                );
                let row_base = m1_i * m2 * w;
                for n in 0..half2 {
                    let src = n * w;
                    let even = row_base + 2 * n * w;
                    let odd = row_base + (2 * n + 1) * w;
                    for lane in 0..w {
                        time[even + lane] = 2.0 * zre[src + lane];
                        time[odd + lane] = 2.0 * zim[src + lane];
                    }
                }
            }
        });
    }

    /// 2D analysis operator `D_2`: torus samples `[M_1 * M_2][W]` -> half-spectrum `[K][W]`.
    ///
    /// Satisfies `D_2 E_2 = I_K` to rounding error (`< 1e-14`).
    pub fn dft2_from_time(&self, time: &[f64], spec: &mut [f64]) {
        debug_assert!(time.len() >= self.m1 * self.m2 * self.w);
        debug_assert!(spec.len() >= self.k * self.w);
        let (m1, m2, half2, h2_max, w) = (self.m1, self.m2, self.half2, self.h2_max, self.w);

        FFT2_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let Fft2Parts {
                zre,
                zim,
                xre,
                xim,
                fre,
                fim,
            } = scratch.parts(m1, half2, h2_max, w);

            let z_full = half2 * w;
            // Step 1: Forward M_2-point real FFT (up to h2_max) for each m1_i.
            for m1_i in 0..m1 {
                let row_base = m1_i * m2 * w;
                RealFftPlan::interleave_to_z_slice(half2, w, &time[row_base..], zre, zim);
                fft_complex_raw(
                    self.kernel,
                    w,
                    half2,
                    &self.bitrev2,
                    &self.tw2_cos,
                    &self.tw2_sin,
                    &mut zre[..z_full],
                    &mut zim[..z_full],
                    false,
                );
                RealFftPlan::split_from_z_slice(
                    half2,
                    w,
                    &self.split2_cos,
                    &self.split2_sin,
                    zre,
                    zim,
                    xre,
                    xim,
                    h2_max,
                );
                for u2 in 0..=h2_max {
                    let src = u2 * w;
                    let dst = (u2 * m1 + m1_i) * w;
                    for lane in 0..w {
                        fre[dst + lane] = xre[src + lane];
                        fim[dst + lane] = xim[src + lane];
                    }
                }
            }

            // Step 2: Forward M_1-point complex FFT along axis 1 for each u2 in 0..=h2_max.
            let col_len = m1 * w;
            for u2 in 0..=h2_max {
                let col = u2 * col_len;
                fft_complex_raw(
                    self.kernel,
                    w,
                    m1,
                    &self.bitrev1,
                    &self.tw1_cos,
                    &self.tw1_sin,
                    &mut fre[col..col + col_len],
                    &mut fim[col..col + col_len],
                    false,
                );
            }

            // Step 3: Extract canonical real half-spectrum S^+.
            let inv_m = 1.0 / (m1 * m2) as f64;
            let two_inv_m = 2.0 * inv_m;
            for lane in 0..w {
                spec[lane] = fre[lane] * inv_m;
            }
            for (p, &(k1, k2)) in self.pairs.iter().enumerate() {
                let c_base = (1 + 2 * p) * w;
                let s_base = (2 + 2 * p) * w;
                if k2 >= 0 {
                    let u1 = k1 as usize;
                    let u2 = k2 as usize;
                    let src = (u2 * m1 + u1) * w;
                    for lane in 0..w {
                        spec[c_base + lane] = fre[src + lane] * two_inv_m;
                        spec[s_base + lane] = -fim[src + lane] * two_inv_m;
                    }
                } else {
                    let u1 = m1 - k1 as usize;
                    let u2 = (-k2) as usize;
                    let src = (u2 * m1 + u1) * w;
                    for lane in 0..w {
                        spec[c_base + lane] = fre[src + lane] * two_inv_m;
                        spec[s_base + lane] = fim[src + lane] * two_inv_m;
                    }
                }
            }
        });
    }

    /// Exact matrix transpose `D_2^T` of [`Self::dft2_from_time`].
    ///
    /// Scales DC by `1 / (M_1 M_2)` and every positive half-plane pair by `2 / (M_1 M_2)`,
    /// then runs [`Self::idft2_to_time`], guaranteeing `lambda^T (D_2 f) == (D_2^T lambda)^T f`
    /// to rounding error (`< 1e-15`).
    pub fn dft2_transpose_to_time(&self, spec: &[f64], time: &mut [f64]) {
        debug_assert!(spec.len() >= self.k * self.w);
        debug_assert!(time.len() >= self.m1 * self.m2 * self.w);
        let (k, w) = (self.k, self.w);
        let inv_m = 1.0 / (self.m1 * self.m2) as f64;
        let two_inv_m = 2.0 * inv_m;
        FFT2_SCALED.with(|cell| {
            let mut scaled = cell.borrow_mut();
            scaled.ensure(k * w);
            let s = scaled.as_mut_slice();
            for lane in 0..w {
                s[lane] = spec[lane] * inv_m;
            }
            for i in w..k * w {
                s[i] = spec[i] * two_inv_m;
            }
            self.idft2_to_time(&s[..k * w], time);
        });
    }

    /// Exact matrix transpose `E_2^T` of [`Self::idft2_to_time`].
    ///
    /// Runs [`Self::dft2_from_time`] and scales DC by `M_1 M_2` and each pair by
    /// `M_1 M_2 / 2`, guaranteeing `u^T (E_2 v) == (E_2^T u)^T v` to rounding error.
    pub fn idft2_transpose_from_time(&self, time: &[f64], spec: &mut [f64]) {
        self.dft2_from_time(time, spec);
        let (k, w) = (self.k, self.w);
        let m_tot = (self.m1 * self.m2) as f64;
        let half_m = 0.5 * m_tot;
        for lane in 0..w {
            spec[lane] *= m_tot;
        }
        for val in &mut spec[w..k * w] {
            *val *= half_m;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_modes() -> Vec<SimdMode> {
        let mut modes = vec![SimdMode::Off];
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                modes.push(SimdMode::Avx2);
            }
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("fma")
            {
                modes.push(SimdMode::Avx512);
            }
        }
        modes
    }

    #[test]
    fn truncation_counts_and_slots() {
        assert_eq!(TwoToneTruncation::Diamond { order: 5 }.spectrum_len(), 61);
        assert_eq!(
            TwoToneTruncation::Box { h1: 7, h2: 3 }.spectrum_len(),
            105
        );
        let plan = RealFft2DPlan::new(
            TwoToneTruncation::Diamond { order: 3 },
            None,
            None,
            SimdMode::Off,
        )
        .unwrap();
        assert_eq!(plan.spectrum_len(), 25);
        assert_eq!(plan.num_tones(), 13);
        let dc = plan.tone_slot(0, 0).unwrap();
        assert_eq!(dc.cos_idx, 0);
        assert_eq!(dc.sin_idx, None);

        let im3_pos = plan.tone_slot(2, -1).unwrap();
        let im3_neg = plan.tone_slot(-2, 1).unwrap();
        assert_eq!(im3_pos.cos_idx, im3_neg.cos_idx);
        assert_eq!(im3_pos.sin_idx, im3_neg.sin_idx);
        assert_eq!(im3_pos.sin_sign, 1.0);
        assert_eq!(im3_neg.sin_sign, -1.0);

        let im3_hi = plan.tone_slot(-1, 2).unwrap();
        let im3_hi_conj = plan.tone_slot(1, -2).unwrap();
        assert_eq!(im3_hi.cos_idx, im3_hi_conj.cos_idx);
        assert_eq!(im3_hi.sin_sign, -1.0);
        assert_eq!(im3_hi_conj.sin_sign, 1.0);
        assert!(plan.tone_slot(3, 1).is_none());
    }

    #[test]
    fn exact_2d_fft_and_transpose_duality() {
        let truncs = [
            TwoToneTruncation::Diamond { order: 3 },
            TwoToneTruncation::Diamond { order: 5 },
            TwoToneTruncation::Box { h1: 7, h2: 3 },
        ];
        for trunc in truncs {
            for mode in test_modes() {
                let plan = RealFft2DPlan::new(trunc, None, None, mode).unwrap();
                let k = plan.spectrum_len();
                let m = plan.num_samples();
                let w = plan.lanes();

                let mut spec_in = vec![0.0; k * w];
                let mut time_buf = vec![0.0; m * w];
                let mut spec_out = vec![0.0; k * w];
                for i in 0..k * w {
                    spec_in[i] = ((i as f64 * 1.37 + 0.41).sin()) * 0.8 + ((i % 7) as f64) * 0.1;
                }
                plan.idft2_to_time(&spec_in, &mut time_buf);
                plan.dft2_from_time(&time_buf, &mut spec_out);

                let max_err = spec_in
                    .iter()
                    .zip(spec_out.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(
                    max_err < 1e-14,
                    "D2 * E2 != I_K for {trunc:?} {mode:?}: {max_err:e}"
                );

                // Check D_2^T and E_2^T duality per lane.
                let mut f = vec![0.0; m * w];
                let mut lambda = vec![0.0; k * w];
                for i in 0..m * w {
                    f[i] = ((i as f64 * 0.73 + 0.19).cos()) * 1.1;
                }
                for i in 0..k * w {
                    lambda[i] = ((i as f64 * 1.13 - 0.52).sin()) * 0.9;
                }
                let mut df = vec![0.0; k * w];
                let mut dt_lam = vec![0.0; m * w];
                plan.dft2_from_time(&f, &mut df);
                plan.dft2_transpose_to_time(&lambda, &mut dt_lam);

                let mut e_lam = vec![0.0; m * w];
                let mut et_f = vec![0.0; k * w];
                plan.idft2_to_time(&lambda, &mut e_lam);
                plan.idft2_transpose_from_time(&f, &mut et_f);

                for lane in 0..w {
                    let lhs_d: f64 = (0..k)
                        .map(|j| lambda[j * w + lane] * df[j * w + lane])
                        .sum();
                    let rhs_d: f64 = (0..m)
                        .map(|q| dt_lam[q * w + lane] * f[q * w + lane])
                        .sum();
                    assert!(
                        (lhs_d - rhs_d).abs() < 1e-13,
                        "D2^T duality mismatch: lhs={lhs_d} rhs={rhs_d}"
                    );

                    let lhs_e: f64 = (0..m)
                        .map(|q| f[q * w + lane] * e_lam[q * w + lane])
                        .sum();
                    let rhs_e: f64 = (0..k)
                        .map(|j| et_f[j * w + lane] * lambda[j * w + lane])
                        .sum();
                    assert!(
                        (lhs_e - rhs_e).abs() < 1e-12,
                        "E2^T duality mismatch: lhs={lhs_e} rhs={rhs_e}"
                    );
                }
            }
        }
    }
}
