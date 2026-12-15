# Batch C14 — Two-Tone Harmonic Balance Performance & Parity Report (`2026-12`)

**Scope**: Compiled zero-allocation Two-Tone Harmonic Balance (`TwoToneHbPlan`), separable lockstep 2D Real FFT (`RealFft2DPlan`), Diamond & Box RF truncation, matrix-free GMRES with block-diagonal 2D harmonic preconditioner, dual-axis SIMD (`Scalar / AVX2 / AVX-512 / Auto`), exact $O(1)$ two-tone adjoints (`solve_batch_vjp_into` / `solve_vjp_from_spectrum_into` / `oip3_cotangent_into` / `imd3_cotangent_into`), 3-surface exposure (`zym`, `zym-py`, `zym-wasm`), and `ngspice-47` Suite 9 cross-engine parity.

**Methodology & Environment**:
- Toolchain: `cargo +1.100.1` (`bench` / `release` profiles, `x86_64` with AVX2+FMA and AVX-512F/DQ+FMA).
- Thread counts: 1-thread (`ZYM_NUM_THREADS=1 RAYON_NUM_THREADS=1`) and 16-thread (`ZYM_NUM_THREADS=16 RAYON_NUM_THREADS=16`), plus default 32-thread host run.
- Source benchmark binary: [`benches/c14_two_tone_hb.rs`](../../benches/c14_two_tone_hb.rs).

---

## 1. Closely Spaced `2.400 / 2.401 GHz` EKV CMOS LNA/PA (`Diamond { order: 5 }`, `K = 61`, 8 Parameters)

Closely spaced RF intermodulation (beat period $1\ \mu\text{s} \implies 2400$ RF cycles per beat) evaluated on an 8-parameter templated EKV common-source tuned tank amplifier (`v_bias, v_rf1, v_rf2, r_load, l_tank, c_tank, w_fet, c_j0`):

### 1.1 Single-Corner Forward vs Exact $O(1)$ OIP3 Adjoint (`1t` & `16t`)

When `n_corners == 1`, Zym's dual-axis SIMD keeps 2D FFT / GMRES compact (`W = 1`) and batches all $M_1 \cdot M_2$ torus time samples natively across `W = 4` (AVX2) / `W = 8` (AVX-512) device evaluation lanes.

| Threads | SIMD Mode | 1c Forward (ms) | 1c Fwd + VJP (ms) | VJP Only (ms) | 5-pt FD Speedup (`32 * fwd / (fwd+VJP)`) |
|---:|:---|---:|---:|---:|---:|
| `1t` | `Scalar` | `19.240` | `23.860` | `4.620` | `25.8x` |
| `1t` | `AVX2` | `2.683` | `3.542` | `0.858` | `24.2x` |
| `1t` | `AVX-512` | `2.236` | `3.030` | `0.794` | `23.6x` |
| `1t` | `Auto` | `2.235` | `3.019` | `0.784` | `23.7x` (`8.61x` vs Scalar fwd) |
| `16t` | `Scalar` | `19.805` | `25.009` | `5.204` | `25.3x` |
| `16t` | `AVX2` | `2.655` | `3.540` | `0.885` | `24.0x` |
| `16t` | `AVX-512` | `2.269` | `3.032` | `0.763` | `23.9x` |
| `16t` | `Auto` | `2.251` | `3.127` | `0.876` | `23.0x` (`8.80x` vs Scalar fwd) |

### 1.2 64-Point $P_{\text{in}}$ Compression & OIP3/P1dB Sweep (`solve_sweep_into` vs `solve_batch_into`)

64-point ordered input amplitude sweep (`10 mV .. 1.01 V`, past P1dB gain compression):

| Threads | SIMD Mode | `solve_sweep_into` 64-pt (ms) | `solve_batch_into` 64-pt (ms) | Batch / Corner (ms) | Sweep Speedup vs Batch |
|---:|:---|---:|---:|---:|---:|
| `1t` | `Scalar` | `1118.46` | `1599.07` | `24.99` | `1.43x` (continuation cuts Newton iters) |
| `1t` | `AVX2` | `222.45` | `136.78` | `2.14` | `0.61x` |
| `1t` | `AVX-512` | `202.06` | `105.59` | `1.65` | `0.52x` |
| `1t` | `Auto` | `200.73` | `103.91` | `1.62` | `0.52x` (`15.39x` batch speedup vs Scalar) |
| `16t` | `Scalar` | `235.23` | `155.87` | `2.44` | `0.66x` |
| `16t` | `AVX2` | `72.96` | `22.68` | `0.35` | `0.31x` |
| `16t` | `AVX-512` | `71.74` | `31.71` | `0.50` | `0.44x` |
| `16t` | `Auto` | `72.04` | `19.42` | `0.30` | `0.27x` (parallel SIMD across corners) |

---

## 2. Strong-LO + RF Mixer (`Box { h1: 7, h2: 3 }`, `K = 105`, 5 Parameters)

Strong-LO ($1.0\text{ GHz}$) + moderate-RF ($10\text{ MHz}$) diode switching mixer with capacitive junction & IF filter (`v_lo, v_rf, r_lo, r_if, c_if`):

| Threads | SIMD Mode | 1c Fwd (ms) | 1c Fwd + VJP (ms) | 1c Overhead | 64c Batch Fwd (ms) | 64c Batch + VJP (ms) | 64c Overhead |
|---:|:---|---:|---:|---:|---:|---:|---:|
| `1t` | `Scalar` | `20.767` | `22.606` | `1.09x` | `1547.78` | `1671.39` | `1.08x` |
| `1t` | `AVX2` | `18.196` | `19.889` | `1.09x` | `250.90` | `270.31` | `1.08x` |
| `1t` | `AVX-512` | `18.206` | `19.900` | `1.09x` | `185.22` | `198.70` | `1.07x` |
| `1t` | `Auto` | `18.329` | `20.011` | `1.09x` | `185.65` | `199.21` | `1.07x` |
| `16t` | `Scalar` | `20.911` | `22.720` | `1.09x` | `146.86` | `158.85` | `1.08x` |
| `16t` | `AVX2` | `18.269` | `20.007` | `1.10x` | `33.74` | `37.50` | `1.11x` |
| `16t` | `AVX-512` | `18.208` | `19.865` | `1.09x` | `49.33` | `48.56` | `0.98x` |
| `16t` | `Auto` | `18.275` | `19.966` | `1.09x` | `35.89` | `35.20` | `0.98x` |

---

## 3. 60-FET 6-Flavor Templated EKV Two-Tone HB Compilation

- **Circuit**: 30 CMOS stages (60 EKV transistors, 6 geometry/`Vto`/polarity flavors), `Diamond { order: 3 }`, `34` MNA unknowns, `K = 25` coefficients per node ($850$ total unknowns).
- **Compile wall time**: **`30.99 ms`** (`1t`) / **`31.70 ms`** (`16t`) — well below the `< 0.5 s` target.
- **SSA instruction counts**: `cur_ssa = 1`, `chg_ssa = 1`, `src_ssa = 0` (`u16` SSA invariant cleanly preserved via C12h/C13 `device_template.rs` templated evaluation).

---

## 4. Python SciPy `L-BFGS-B` (`jac=True`) Differentiable LNA/PA OIP3 Optimization

Test [`test_scipy_lbfgsb_lna_oip3_linearity_optimization`](../../crates/zym-py/tests/test_two_tone_hb.py) optimizes `(W, V_bias, R_load, L_deg)` of an inductively-degenerated EKV CMOS LNA/PA at `2.400 / 2.401 GHz` (`Diamond H=5`) using exact combined `OIP3 + Gain + DC Power` cotangents via one `solve_vjp_from_spectrum_into` call per evaluation:

- **Convergence**: **17 iterations** (**28 function/gradient evals**) in **`232.13 ms`** total wall time
- **OIP3_dBm**: **`14.76 dBm -> 22.24 dBm`** (**`+7.48 dB`** improvement)
- **Voltage Gain**: `1.009 -> 3.447`
- **DC Power**: `4.48 mW -> 5.18 mW` (target satisfied)

---

## 5. `ngspice-47` Suite 9 Two-Tone Parity & Speedup

Suite 9 in [`benchmarks/compare/circuit_parity/run_parity.py`](../compare/circuit_parity/run_parity.py) compares `TwoToneHbPlan` (`Diamond H=5`) against `ngspice-47` settled two-tone transient FFT ($f_1 = 100\text{ MHz}$, $f_2 = 110\text{ MHz}$, beat period $T_{\text{beat}} = 100\text{ ns}$, 12 beat cycles, 2048 FFT points) plus analytical cubic OIP3 reference:

| Circuit / Reference | `IM3_dBc` Zym vs ngspice | `OIP3_dBm` Zym vs ngspice | Fund `|V|` rel err | Zym Time | `ngspice-47` Time | Speedup |
|:---|---:|---:|---:|---:|---:|---:|
| `s9_two_tone_rf_diode.cir` | `-63.79` vs `-63.80 dBc` | `9.788` vs `9.793 dBm` (`4.62e-3` abs) | `5.76e-6` | `0.954 ms` | `413.2 ms` | **`433x`** |
| `s9_two_tone_mos_amp.cir` | `-64.43` vs `-64.43 dBc` | `17.039` vs `17.044 dBm` (`4.95e-3` abs) | `5.53e-6` | `0.947 ms` | `456.7 ms` | **`483x`** |
| `s9_cubic_oip3_ref` (analytical) | — | `2.312e-9 dBm` abs (`1.133e-9` rel) | — | — | — | Exact |

*(Note: For realistic incommensurate closely-spaced RF tones such as `2.400 / 2.401 GHz` where $T_{\text{beat}} = 1000\text{ ns} = 2400$ RF cycles, settled transient requires $\sim 100\times$ more cycles than $100/110\text{ MHz}$, amplifying `TwoToneHbPlan`'s advantage to $> 10^4\times$.)*

All Suites 1–9 passed (**`242 / 242` checks**).

---

## 6. Zero-Allocation & Regression Summary

- **Zero-allocation gates (`release`)**: `c14_zero_alloc` (Scalar / AVX2 / AVX-512 / Auto across `solve_batch_into`, `solve_sweep_into`, `solve_batch_vjp_into`, `solve_vjp_from_spectrum_into`), `c13_zero_alloc`, `ekv_zero_alloc`, `hb_zero_alloc`, `dae_zero_alloc`, and `arena_dir_alloc` — all **0 heap allocations** after warm-up.
- **Hot-loop & existing engine regression gates**:
  - `100k-pt fused 3-output complex Bode`: `eval_complex_into = 0.074 ms` (`< 0.25 ms` gate), `SweepSession.run_params = 0.073 ms` (`< 0.40 ms` gate).
  - `harmonic_balance`: varactor tank `Auto = 0.112 ms` (`1077.1x` vs transient), RF diode clipper/mixer 1000 corners `Auto = 3.746 ms` (fwd) / `4.147 ms` (fwd+VJP).
  - `c13_pac_pss`: 120-FET EKV HB compile `44.51 ms`, RF Mixer HB-PAC H=7 64-freq `fwd = 1.712 ms` / `vjp = 2.309 ms`.
  - `ekv_mos`: 2-stage RF amp H=15 256 corners `21.83 ms` (fwd) / `28.57 ms` (fwd+VJP).
  - `noise_and_k`: RC10 active 256x64 `Auto fwd = 0.59 ms` / `vjp = 0.59 ms`; BJT 1x256 `Auto fwd = 0.011 ms`.
- **Workspace invariants**: `0` `#[deprecated]` items, `0` compiler warnings workspace-wide and across all `zym-wasm` feature sets, `zym-wasm` `circuit-lite` (`--no-default-features`) verified free of `zym-groebner`, `zym-calculus`, `zym-dae`, and `rayon`, `Cargo.lock` untouched (`git diff Cargo.lock` empty), and `0` PDK files (`work/`) tracked.
