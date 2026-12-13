# Batch C13+ Performance & Verification Report — HB-PNOISE & Autonomous PPV Phase Noise (2026-12)

## Summary

Batch C13+ adds Zym's RF periodic noise and autonomous oscillator phase-noise engines on top of the committed C12/C12e/C12h device noise models, D2 zero-allocation complex sparse LU, and C13 `HbPacPlan` / `AutonomousHbPlan`:

- **Driven Cyclostationary HB-PNOISE (`HbPnoisePlan`, `crates/zym-circuit/src/hb_pnoise.rs`)**:
  - 1 PXF complex transpose solve per output modulation frequency + $O(M \log M)$ Parseval time-domain folding for white and modulated $1/f^{E_f}$ flicker noise, plus free reciprocal conversion gain and IEEE/Spectre SSB/DSB Noise Figure (`nf_ssb_db`, `nf_dsb_db`) and per-device noise contributor breakdown.
  - Coupled HB $\rightarrow$ HB-PNOISE $O(1)$ VJP (`solve_pnoise_vjp_into`) reusing the factored complex LU for 1 forward solve + $O(M \log M)$ sideband contraction + templated EKV noise partials (`TemplatedNoiseValues` / `TemplatedNoisePartials`) + 1 HB transpose solve for full LO operating-point shift sensitivity.
- **Autonomous Oscillator PPV Phase Noise (`AutonomousPnoisePlan`, `crates/zym-circuit/src/hb_auto_pnoise.rs`)**:
  - Demir–Mehrotra–Roychowdhury Perturbation Projection Vector via 1 real transpose solve $A^T z_2 = e_{\text{ph}}$ reusing the already-factored bordered Jacobian $A = J_X + \beta e_{\text{ph}} e_{\text{ph}}^T$ (**0 extra LU factorizations**).
  - Exact Lorentzian white noise, modulated $1/f^{E_f}$ flicker $\mathcal{L}(\Delta f)$, $1/f^3$ corner frequency `f_corner_1f3_hz`, $P_{\text{DC}}$, and oscillator FoM.
  - $O(1)$ PPV phase-noise adjoint (`solve_pnoise_vjp_into`) reusing converged $A$ via 1 forward solve $A w_2 = \bar{z}_2$ and 1 bordered transpose solve $A^T z_1 = \bar{X}_{\text{tot}}$.
- **3-Surface Parity & SPICE**: Exposed across `zym::circuit`, `crates/zym-py` (`HbPnoisePlan`, `AutonomousPnoisePlan` + `.pyi` stubs), `crates/zym-wasm` (`circuit-lite` keeping `zym-groebner == 0`, `zym-calculus == 0`, `zym-dae == 0`, `rayon == 0`), and `.pnoise` SPICE directives in `crates/zym-circuit/src/spice.rs`.

---

## 1. Benchmark Throughput & $O(1)$ Adjoint Overhead (`cargo +1.100.1 bench --bench c13_pac_pss`)

### 1.1 Driven RF Mixer HB-PNOISE (64 Frequencies, 8 Symbolic Parameters)

Parameters differentiated simultaneously: `r_s, c_if, l_rf, w, v_lo, v_bias, kf, ntnoi` (`5-pt FD` baseline = `32 x fwd`).

| Harmonic Order | Forward 64-pt (ms) | Coupled HB->PNOISE VJP (ms) | VJP / Fwd Ratio | 5-pt FD Est (ms) | Speedup vs 5-pt FD |
| --- | ---: | ---: | ---: | ---: | ---: |
| `H = 7` (`K = 15, M = 32`) | `1.804` | `3.439` | `1.91x` | `57.7` | **`16.8x`** |
| `H = 15` (`K = 31, M = 64`) | `9.297` | `18.204` | `1.96x` | `297.5` | **`16.3x`** |

### 1.2 Autonomous Oscillator PPV Phase Noise (32 Offset Frequencies, White + Modulated $1/f^{E_f}$)

| Circuit (`H = 7`) | Params | Warm Fwd `solve_into` (ms) | Warm `solve_pnoise_vjp_into` (ms) | VJP / Fwd Ratio | Cached-LU VJP Only (ms) | 64-pt `V_tune` Sweep (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cross-Coupled EKV LC VCO | 8 | `1.555` | `2.127` | `1.37x` | `0.864` | `101.82` |
| 5-Stage CMOS EKV Ring (`f_osc = 987.47 MHz`) | 4 | `5.827` | `9.649` | `1.66x` | `3.769` | — |

### 1.3 C13 Baseline Benchmarks (Re-verified in Same Run)

| Benchmark | Measured Result |
| --- | --- |
| `[C13.1]` 120-FET 6-flavor EKV HB compile (`H=3`, templated charge, `dev_ssa=1, chg_ssa=1`) | `43.36 ms` |
| `[C13.2]` RF Mixer HB-PAC (`H=7`, 64 freqs, 8 params) | `fwd=1.504 ms`, `vjp=2.095 ms` (`1.39x`, `23.0x` vs FD5) |
| `[C13.2]` RF Mixer HB-PAC (`H=15`, 64 freqs, 8 params) | `fwd=8.524 ms`, `vjp=9.935 ms` (`1.17x`, `27.5x` vs FD5) |
| `[C13.3]` LC VCO Autonomous PSS (`H=7`) | `cold=51.70 ms`, `warm=1.297 ms`, `warm+grad=1.348 ms`, `cachedLU=0.047 ms`, `64-pt=87.92 ms` |
| `[C13.4]` 5-Stage CMOS EKV Ring (`H=9`, `1893.97 MHz`) | `cold=490.94 ms`, `warm=5.541 ms` |

---

## 2. Python SciPy `L-BFGS-B` (`jac=True`) VCO Phase-Noise Sizing

From `pytest -s crates/zym-py/tests/test_hb_pnoise.py` (`test_scipy_lbfgsb_vco_phase_noise_and_frequency_sizing`):

- **Circuit**: 4-parameter tail-biased differential EKV LC VCO `(l_val, cjo, w_core, w_tail)` with $1/f$ flicker + thermal noise.
- **Target**: Minimize $\mathcal{L}(1\text{ MHz})$ while locking $f_{\text{osc}} \to 2.40\text{ GHz}$ and enforcing tank fundamental swing $\ge 1.0\text{ V}$.
- **Observed Result**: Converged in **`44` iterations (`303.94 ms` total wall time)**:
  - $f_{\text{osc}} = 2.399986\text{ GHz}$ (**`5.76e-06`** relative frequency error);
  - $\mathcal{L}(1\text{ MHz})$: **`-98.97 dBc/Hz` $\to$ `-108.72 dBc/Hz` (`-9.76 dB` phase-noise reduction)**;
  - Fundamental tank swing: `1.411 V`.

---

## 3. Analytical & `ngspice-47` Parity Verification

### 3.1 `benchmarks/compare/circuit_parity/run_parity.py` (Suites 1–8: **223 / 223 PASS**)

| Suite 8 Check (New C13+) | Metric | Observed Error vs Reference | Gate |
| --- | --- | --- | --- |
| `s8_lti_hb_pnoise.cir` (`HB-PNOISE LTI` vs `ngspice-47 .noise`) | Output PSD (`V^2/Hz`) | `rel = 5.752e-09` | `1.0e-08` |
| `s8_switching_mixer` (vs closed-form Fourier noise folding) | Folded PSD (`V^2/Hz`) | `rel = 4.250e-11` | `1.0e-10` |
| `s8_switching_mixer` (vs analytical SSB NF) | $\text{NF}_{\text{SSB}}$ (dB) | `rel = 7.982e-12` | `1.0e-09` |
| `s8_switching_mixer` (vs analytical DSB NF) | $\text{NF}_{\text{DSB}}$ (dB) | `rel = 9.264e-12` | `1.0e-09` |
| `s8_leeson_vdp` (`AutonomousPnoisePlan` vs closed-form Leeson) | $\mathcal{L}(\Delta f)$ ($\text{rad}^2/\text{Hz}$) | `rel = 3.750e-08` | `1.0e-03` |

### 3.2 Rust Correctness & Zero-Allocation Gates (`--release`)

- **`hb_pnoise` (`6/6 PASS`)**:
  - LTI limit ($V_{\text{LO}} = 0$, $E_f \in \{1.0, 1.35\}$) vs `NoisePlan`: `< 1e-13` rel.
  - Parseval $O(M \log M)$ folding vs explicit dense $(2H+1)\times(2H+1)$ sideband correlation matrix: `< 1e-13` rel.
  - Passive switching mixer SSB/DSB NF vs closed-form integral: `< 1e-10` rel PSD / `< 1e-9` dB.
  - Coupled HB $\rightarrow$ HB-PNOISE VJP (`DirectSparse` & `Gmres`, 8 params + symbolic `r_source`): `< 1e-8` rel vs 5-pt central FD.
  - 60-FET multi-flavor templated EKV HB-PNOISE compile & GMRES solve: PASS.
- **`autonomous_pnoise` (`4/4 PASS`)**:
  - Exact Leeson Law (`ppv_null_residual < 1e-10`, `biortho_error < 1e-12`, `< 1e-3` rel across 3 decades).
  - Hajimiri–Lee cosine vs quadrature symmetry (`Case B` `41.03 dBc/Hz` vs `Case A` `-21.42 dBc/Hz` at `1 Hz`; `< 2e-3` rel vs closed form for $E_f \in \{1.0, 1.25\}$).
  - Cross-coupled EKV LC VCO (`H=7`, 8 params, `ppv_null_residual = 2.501e-7`, `biortho_error = 2.220e-16`): `< 1e-8` rel vs 5-pt FD.
  - 5-Stage CMOS EKV Ring (`H=7`, 4 params, `ppv_null_residual = 1.260e-7`, `biortho_error = 4.441e-16`): `< 1e-8` rel vs 5-pt FD.
- **`c13_zero_alloc` (`4/4 PASS`)**: **0 heap allocations** after warm-up across `HbPacPlan`, `AutonomousHbPlan`, `HbPnoisePlan`, and `AutonomousPnoisePlan` forward + VJP paths.
- **Core Regression Gates**:
  - `circuit_bode`: **`0.124 ms`** (gate `< 0.25 ms`).
  - `SweepSession.run_params`: **`0.086 ms`** (gate `< 0.40 ms`).
