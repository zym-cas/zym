# Batch A1 — Numerical-Guided Textbook Symbolic Approximation Engine (`2026-12`)

**Scope**: Zym's four-stage **Numerical-Guided Textbook Symbolic Approximation Engine** (`crates/zym-circuit/src/approx/`), zero-compile `Node8` / `Taylor3` 3-jet evaluators (`generalized_sag.rs`), `O(1)` adjoint/connectivity-guarded SBG & degree-1/2 graph pre-elimination (`sbg.rs`), three first-wave domain templates (**① Analog IC Noise, Mismatch & Dominant Poles/Zeros**, **② Hard-Switching Power Electronics SSA, RHP Zero & Ripple**, **③ Oscillator Leeson Phase Noise & RF 3rd-Order Weak-Nonlinearity IIP3**), strict external `out_arena` / `ScratchScope` memory hygiene (`approx_zero_leak.rs`), and full 3-surface parity (`crates/zym`, `crates/zym-py`, `crates/zym-wasm`).

**Methodology & Environment**:
- Toolchain: `cargo +1.100.1` (`bench` / `release` profiles, `x86_64`).
- Source benchmark binary: [`benches/a1_symbolic_approx.rs`](../../benches/a1_symbolic_approx.rs).
- Borrowed-state fast paths reuse already-compiled/converged `NonlinearDcPlan`, `NoisePlan`, `ShootingPssPlan`, `AutonomousPnoisePlan`, and `TwoToneHbPlan` solves (`40` median iterations per showcase, `20` on 32-FET CMOS op-amp).

---

## 1. End-to-End Borrowed-Plan Benchmark Results & Oracle Certification

| Showcase Circuit | Template | Borrowed Wall Time (ms) | Target | Active Regime | Rel Error | Err (dB) | Certified |
|:---|:---|---:|---:|:---|---:|---:|:---:|
| 2-stage Miller op-amp (8 FET, `dc_gain + p1/z1 + inoise + Vos2`) | ① `analog_ic` | `0.434` | `< 0.50 ms` | `mos:moderate:sat=true` | `1.90e-2` | `0.3528` | `true` |
| 32-FET CMOS op-amp (57 dev, SBG + `dc_gain + p1 + inoise + Vos2`) | ① `analog_ic` | `0.830` | `< 2.00 ms` | `mos:strong_sat:sat=false` | `2.03e-2` | `0.3651` | `true` |
| Buck CCM (`500 kHz`, `M(D) + ripple`) | ② `power_ssa` | `0.028` | `< 0.50 ms` | `power_ccm` | `1.16e-2` | `0.1012` | `true` |
| Boost CCM (`M(D) + RHP zero + ripple`) | ② `power_ssa` | `0.072` | `< 0.50 ms` | `power_ccm` | `9.49e-3` | `0.0234` | `true` |
| Boost DCM (`Sun–Mitchell charge balance + ripple`) | ② `power_ssa` | `0.021` | `< 0.50 ms` | `power_dcm` | `4.68e-3` | `0.0407` | `true` |
| Flyback CCM (`K = 0.998`, magnetizing reduction) | ② `power_ssa` | `0.056` | `< 0.50 ms` | `power_ccm` | `2.26e-2` | `0.0647` | `true` |
| EKV Cross-Coupled LC VCO (`Leeson L(df)`) | ③A `rf_osc` | `0.025` | `< 0.80 ms` | `osc_harmonic_lc` | `3.55e-2` | `0.1572` | `true` |
| Degenerated LNA (`Pass-2 g2^2 + IIP3`) | ③B `rf_osc` | `0.055` | `< 0.80 ms` | `rf_weak_cubic` | `1.70e-2` | `0.1488` | `true` |

---

## 2. Micro-Kernels: 3-Jet Taylor Extraction & `sag.rs:1230` `powi` → `wpow` Fix

- **Zero-Allocation 3-Jet Truncated Taylor (`extract_device_taylor3_at_dc`)**:
  - BJT Ebers-Moll (`g1, g2, g3`): **`1.075 us`** per evaluation (zero symbolic `diff`, zero Arena allocations).
  - EKV MOSFET (`g1, g2, g3` over softplus): **`2.332 us`** per evaluation (zero symbolic `diff`, zero Arena allocations).
- **`crates/zym-circuit/src/sag.rs` (`wpow` Lookup Replacement)**:
  - Replacing `grid[j].powi(term.k as i32)` inside the triple scoring loop (`n_terms = 256, n_corners = 4, m = 32, deg = 7`) with `wpow[term.k * m + j]` reduced inner scoring latency from **`71.43 us`** to **`25.92 us`** (**`2.76x` speedup**).

---

## 3. Generated Certified LaTeX Showcase Formulas

- **Buck CCM ($M(D)$, $\Delta I_L$)**:
  $$M = D,\qquad \Delta I_L = \frac{D (-D + 1) V_{in}}{L f_s}$$
- **Boost CCM ($M(D)$, $\omega_{z,\text{RHP}}$, $\Delta I_L$)**:
  $$M = -\frac{1}{D - 1},\qquad \omega_z = \frac{(-D + 1)^2 R - R_{on}}{L},\qquad \Delta I_L = \frac{D V_{in}}{L f_s}$$
- **Boost DCM ($M(D, K_e)$, $\Delta I_L$)**:
  $$M = \frac{\sqrt{\frac{2 D^2}{\frac{L f_s}{R}} + 1} + 1}{2},\qquad \Delta I_L = \frac{D V_{in}}{L f_s}$$
- **Flyback CCM (`K = 0.998`, magnetizing state $(L_m, n)$)**:
  $$M = -\frac{D n}{D - 1},\qquad \omega_z = \frac{(-D + 1)^2 R}{D} \frac{1}{L_m} \frac{1}{n^2},\qquad \Delta I_L = \frac{D V_{in}}{L_m f_s}$$
- **Degenerated LNA (Pass-2 $g_2^2$ feedback active, symbolic degeneration)**:
  $$A_{\text{IIP3}} = \sqrt{\left|\frac{4 (R_4 \mathit{g1} + 1)^3 \mathit{g1}}{3 \left(\mathit{g3} - \frac{2 \mathit{g2}^2}{\mathit{g1} + \frac{1}{R_4}}\right)}\right|}$$
- **EKV Cross-Coupled LC VCO ($\mathcal{L}(\Delta f)$)**:
  $$\mathcal{L}(\Delta f) = \frac{2 \left(\left(\frac{\Delta_{f_1f3}}{\Delta_f}\right)^{1.15} + 1\right) \left(\frac{1}{4 (C_{tank} + C_{var}) \Delta_f R_p \pi}\right)^2 (F_{m0} + F_{m1} + 1) T k_B}{P_{sig}}$$
- **2-Stage Miller Op-Amp ($z_1$ RHP zero, certified with $A_0$, $p_1$, `inoise_psd`, `offset_variance`)**:
  - `z_1`: $\frac{\mathit{gm}_{m6}}{C_{20}} > 0$ (exact polynomial GCD cancellation of $-gm_{m3}(gm_{m4}+gm_{m5})$).

---

## 4. Arena Hygiene, Regressions & Workspace Verification Gates

- **Memory Hygiene (`crates/zym-circuit/tests/approx_zero_leak.rs`)**: Across 200 mixed calls (`50` rounds × 4 borrowed template entry points) after 1 warm-up call into external `out_arena`, **`scratch_node_count() == 0` and `scratch_ext_count() == 0` on every call**, and **`base_big_delta == 0`**.
- **7 Zero-Allocation Gates (`--release`, 0 allocations after warm-up)**:
  - `c13_zero_alloc` (`4/4` PASS), `c14_zero_alloc` (`1/1` PASS), `c15_zero_alloc` (`1/1` PASS), `ekv_zero_alloc` (`3/3` PASS), `hb_zero_alloc` (`4/4` PASS), `dae_zero_alloc` (`1/1` PASS), `arena_intern` (`4/4` `Success`).
- **Key Baseline Latencies (0% Regression)**:
  - `circuit_bode` (100k × 3 complex outputs): **`0.097 ms`** (best-of-5, `3084.5 M point-outputs/s`, gate `< 0.25 ms`).
  - Python `SweepSession.run_params` (100k × 3): **`0.090 ms`** (`eval_complex = 0.232 ms`, `eval_complex_into = 0.614 ms`, NumPy = `0.281 ms`, gate `< 0.40 ms`).
- **3-Surface Parity, Dependencies & Cross-Engine Parity**:
  - **`zym-wasm` (`circuit-lite`)**: `cargo +1.100.1 tree -p zym-wasm --no-default-features --target wasm32-unknown-unknown --edges normal` verified **0** hits for `zym-groebner`, `zym-calculus`, `zym-dae`, `rayon`, and `wgpu`; all 6 feature/target checks (`--no-default-features`, `--features dae`, `--features calculus`, `--features groebner`, `--all-features`, `--all-targets`) passed with **0 warnings**, and native parity tests (`18/18`) passed.
  - **`zym` doc-tests**: **`11/11` PASS**.
  - **`zym-py`**: **`231/231` PASS** (`6.50 s`, including `test_approx.py`, with 0 `sympy`/`mpmath` imports at module load/execution).
  - **`ngspice-47` Parity**: **`253/253` checks PASS** across Suites 1–10.
  - **Cleanliness**: `0` `#[deprecated]` attributes across `crates/`; `Cargo.lock` diff contains **only** the single internal workspace edge `zym-circuit -> zym-syntax` (0 external crates added/modified); `0` untracked or modified files in `work/`.
