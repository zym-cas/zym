//! Exactness of the real Fourier operators used by Harmonic Balance.
//!
//! Three algebraic identities must hold to rounding error for every admissible
//! `(H, M)` and every SIMD backend:
//!
//! 1. `D * E = I_K` — analysis after synthesis is the identity on the retained
//!    real spectrum;
//! 2. `lambda^T (D f) == (D^T lambda)^T f` — the adjoint operator really is the
//!    matrix transpose of the analysis operator;
//! 3. `D diag(g) E == toeplitz_hankel(dft(g))` — the conversion matrix the
//!    Jacobian stamps is *exactly* the product it claims to represent, for both
//!    the alias-free default `M` and the minimal `M` (where the harmonics above
//!    Nyquist wrap around through `k -> M - k`).

use zym_circuit::hb_fft::{default_samples, minimal_samples, RealFftPlan};
use zym_circuit::SimdMode;

const MODES: [SimdMode; 4] = [
    SimdMode::Off,
    SimdMode::Avx2,
    SimdMode::Avx512,
    SimdMode::Auto,
];
const HARMONICS: [usize; 8] = [1, 2, 3, 5, 7, 11, 15, 31];

/// Deterministic pseudo-random value in `[-1, 1]`.
fn noise(seed: u64) -> f64 {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Builds the dense `K x K` product `D diag(g) E` by brute force.
fn dense_conversion(plan: &RealFftPlan, g: &[f64]) -> Vec<Vec<f64>> {
    let m = plan.num_samples();
    let k = plan.spectrum_len();
    let mut out = vec![vec![0.0f64; k]; k];
    // `e` is the synthesis basis (column `sample` of `E`); `d` is the analysis
    // row, which is `e` scaled by `1/M` (DC) or `2/M` (every other row).
    let e = |j: usize, sample: usize| -> f64 {
        if j == 0 {
            1.0
        } else if j % 2 == 1 {
            let h = (j + 1) / 2;
            (std::f64::consts::TAU * h as f64 * sample as f64 / m as f64).cos()
        } else {
            let h = j / 2;
            (std::f64::consts::TAU * h as f64 * sample as f64 / m as f64).sin()
        }
    };
    let d = |j: usize, sample: usize| -> f64 {
        let w = if j == 0 { 1.0 } else { 2.0 } / m as f64;
        w * e(j, sample)
    };
    for i in 0..k {
        for j in 0..k {
            let mut acc = 0.0;
            for sample in 0..m {
                acc += d(i, sample) * g[sample] * e(j, sample);
            }
            out[i][j] = acc;
        }
    }
    out
}

/// Rebuilds the Toeplitz + Hankel matrix from the conversion spectrum exactly
/// the way the Jacobian stamp kernels do.
fn toeplitz_hankel(h: usize, g0: f64, gc: &[f64], gs: &[f64]) -> Vec<Vec<f64>> {
    let k = 2 * h + 1;
    let mut t = vec![vec![0.0f64; k]; k];
    let gc_at = |n: usize| gc[n];
    let gs_signed = |n: isize| -> f64 {
        // gs[-n] = -gs[n]; gs[0] = 0.
        if n >= 0 {
            gs[n as usize]
        } else {
            -gs[(-n) as usize]
        }
    };
    t[0][0] = g0;
    for kk in 1..=h {
        t[0][2 * kk - 1] = 0.5 * gc_at(kk);
        t[0][2 * kk] = 0.5 * gs_at(gs, kk);
        t[2 * kk - 1][0] = gc_at(kk);
        t[2 * kk][0] = gs_at(gs, kk);
    }
    for k1 in 1..=h {
        for k2 in 1..=h {
            let diff = (k1 as isize) - (k2 as isize);
            let adiff = diff.unsigned_abs();
            let sum = k1 + k2;
            let a = if adiff == 0 { g0 } else { 0.5 * gc_at(adiff) };
            let b = 0.5 * gc_at(sum);
            t[2 * k1 - 1][2 * k2 - 1] = a + b;
            t[2 * k1][2 * k2] = a - b;
            t[2 * k1 - 1][2 * k2] = 0.5 * gs_at(gs, sum) - 0.5 * gs_signed(diff);
            t[2 * k1][2 * k2 - 1] = 0.5 * gs_at(gs, sum) + 0.5 * gs_signed(diff);
        }
    }
    t
}

fn gs_at(gs: &[f64], n: usize) -> f64 {
    gs[n]
}

#[test]
fn analysis_after_synthesis_is_identity() {
    for &mode in &MODES {
        for &h in &HARMONICS {
            for m in [default_samples(h), minimal_samples(h)] {
                let plan = RealFftPlan::new(h, Some(m), mode).expect("plan");
                let (k, w) = (plan.spectrum_len(), plan.lanes());
                // One independent spectrum per lane.
                let mut spec = vec![0.0f64; k * w];
                for (i, v) in spec.iter_mut().enumerate() {
                    *v = noise(i as u64 + 17 * h as u64 + m as u64);
                }
                let mut time = vec![0.0f64; m * w];
                plan.idft_to_time(&spec, &mut time);
                let mut back = vec![0.0f64; k * w];
                plan.dft_from_time(&time, &mut back);
                let mut worst = 0.0f64;
                for i in 0..k * w {
                    worst = worst.max((back[i] - spec[i]).abs());
                }
                assert!(
                    worst < 1e-14,
                    "D*E != I: H={h} M={m} {mode:?} w={w} worst={worst:e}"
                );
            }
        }
    }
}

#[test]
fn transpose_is_the_exact_adjoint_of_analysis() {
    for &mode in &MODES {
        for &h in &HARMONICS {
            for m in [default_samples(h), minimal_samples(h)] {
                let plan = RealFftPlan::new(h, Some(m), mode).expect("plan");
                let (k, w) = (plan.spectrum_len(), plan.lanes());
                // Normalise so the absolute dot products stay O(1) and the
                // 1e-15 budget measures rounding, not conditioning.
                let scale_f = 1.0 / (m as f64).sqrt();
                let scale_l = 1.0 / (k as f64).sqrt();
                let mut f = vec![0.0f64; m * w];
                for (i, v) in f.iter_mut().enumerate() {
                    *v = scale_f * noise(i as u64 + 101 * h as u64 + m as u64);
                }
                let mut lambda = vec![0.0f64; k * w];
                for (i, v) in lambda.iter_mut().enumerate() {
                    *v = scale_l * noise(i as u64 + 733 * h as u64 + m as u64);
                }
                let mut df = vec![0.0f64; k * w];
                plan.dft_from_time(&f, &mut df);
                let mut dt_lambda = vec![0.0f64; m * w];
                plan.dft_transpose_to_time(&lambda, &mut dt_lambda);

                for lane in 0..w {
                    let mut lhs = 0.0f64;
                    for j in 0..k {
                        lhs += lambda[j * w + lane] * df[j * w + lane];
                    }
                    let mut rhs = 0.0f64;
                    for sample in 0..m {
                        rhs += dt_lambda[sample * w + lane] * f[sample * w + lane];
                    }
                    assert!(
                        (lhs - rhs).abs() < 1e-15,
                        "duality broken: H={h} M={m} {mode:?} lane={lane} \
                         lhs={lhs:.17e} rhs={rhs:.17e} diff={:e}",
                        (lhs - rhs).abs()
                    );
                }
            }
        }
    }
}

#[test]
fn conversion_matrix_equals_d_diag_g_e() {
    for &mode in &MODES {
        for &h in &HARMONICS {
            for m in [default_samples(h), minimal_samples(h)] {
                let plan = RealFftPlan::new(h, Some(m), mode).expect("plan");
                let w = plan.lanes();
                let mut g = vec![0.0f64; m * w];
                for (i, v) in g.iter_mut().enumerate() {
                    *v = noise(i as u64 + 5 * h as u64 + m as u64);
                }
                let mut g0 = vec![0.0f64; w];
                let mut gc = vec![0.0f64; (2 * h + 1) * w];
                let mut gs = vec![0.0f64; (2 * h + 1) * w];
                plan.dft_for_conversion(&g, &mut g0, &mut gc, &mut gs);

                for lane in 0..w {
                    let g_lane: Vec<f64> = (0..m).map(|s| g[s * w + lane]).collect();
                    let gc_lane: Vec<f64> = (0..=2 * h).map(|n| gc[n * w + lane]).collect();
                    let gs_lane: Vec<f64> = (0..=2 * h).map(|n| gs[n * w + lane]).collect();
                    let want = dense_conversion(&plan, &g_lane);
                    let got = toeplitz_hankel(h, g0[lane], &gc_lane, &gs_lane);
                    let mut worst = 0.0f64;
                    for i in 0..want.len() {
                        for j in 0..want[i].len() {
                            worst = worst.max((want[i][j] - got[i][j]).abs());
                        }
                    }
                    assert!(
                        worst < 1e-14,
                        "conversion matrix mismatch: H={h} M={m} {mode:?} lane={lane} \
                         worst={worst:e}"
                    );
                }
            }
        }
    }
}

#[test]
fn rejects_invalid_shapes() {
    assert!(RealFftPlan::new(0, None, SimdMode::Off).is_err());
    // Not a power of two.
    assert!(RealFftPlan::new(3, Some(24), SimdMode::Off).is_err());
    // Below the minimum for 15 harmonics (2H + 2 = 32).
    assert!(RealFftPlan::new(15, Some(16), SimdMode::Off).is_err());
    assert!(RealFftPlan::new(15, Some(32), SimdMode::Off).is_ok());
    assert_eq!(default_samples(15), 64);
    assert_eq!(minimal_samples(15), 32);
}
