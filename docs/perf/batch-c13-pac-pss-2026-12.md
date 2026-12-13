# Batch C13 Performance & Cross-Engine Parity Report (2026-12)

Batch C13 delivers three tightly integrated upgrades across `zym-circuit`, `zym`, `zym-py`, and `zym-wasm`:

1. **HB Charge-Half & Partial Templating Closure** (`crates/zym-circuit/src/hb.rs`, `device_template.rs`)
2. **HB-PAC: Periodic Small-Signal Frequency Conversion & Coupled HB→PAC $O(1)$ Adjoint** (`crates/zym-circuit/src/hb_pac.rs`)
3. **Autonomous Oscillator PSS & Exact $\nabla_{\mathbf{p}} f_{\text{osc}}$ / Amplitude Adjoint** (`crates/zym-circuit/src/hb_auto.rs`)

---

## 1. 120-FET HB Charge-Half Templating Closure (`benches/c13_pac_pss.rs`)

Routing intrinsic EKV charge rows (`Q_g`, `Q_d`, `Q_s`, port partials) and depletion junction charges (`CBD` / `CBS`) through `TemplateBody` eliminates the `65,536`-op `u16` SSA overflow on 120-transistor multi-flavor EKV circuits:

| Metric | Before C13 (inline `nl_charge_prog`) | After C13 (templated charge) |
| :--- | :--- | :--- |
| `nl_charge_prog` SSA ops (120-FET 6-flavor EKV) | Overflow (`> 65,536`) | **`chg_ssa = 1` (`dev_ssa = 1`)**, `has_templated_charge() == true` |
| Release `HarmonicBalancePlan::compile` (`H = 3`, GMRES) | Blocked on SSA overflow | **42.61 ms** (`benches/c13_pac_pss.rs`; `0.045 s` test) |
| Zero-alloc + 50-FET 6-flavor VJP parity | Pass (current only) | **0 heap allocs**, machine-exact (`27/27 device_template`, `23/23 harmonic_balance`) |

---

## 2. RF Mixer HB-PAC Sweep & Coupled HB→PAC VJP (`benches/c13_pac_pss.rs`)

Circuit: switching EKV MOSFET (`W, V_bias, V_LO`) + diode (`IS, C_j0`) + `RLC` (`R_s, C_if, L_rf`) mixer, **64 modulation frequencies**, **8 symbolic parameters**.
Reuses `zym-linalg`'s zero-allocation `SparseLuPlan` complex sparse LU + converged HB time-domain derivatives (`0` extra device evaluations in forward sweep) and $O(M \log M)$ time-domain sideband contraction + single HB transpose pullback for operating-point shift sensitivity.

| Harmonics ($H$) | Forward (64 freqs) | Coupled HB→PAC VJP (all 8 params) | VJP / Forward Ratio | Overhead | 5-pt FD Est. (32 solves) | Speedup vs 5-pt FD |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `H = 7` ($K = 15$) | **1.560 ms** | **2.182 ms** | **1.40×** | `0.622 ms` | `49.9 ms` | **22.9×** |
| `H = 15` ($K = 31$) | **8.518 ms** | **10.074 ms** | **1.18×** | `1.556 ms` | `272.6 ms` | **27.1×** |

- Coupled HB→HB-PAC VJP parity against 5-point central FD across all 8 parameter classes (`r_s, c_if, l_rf, is, cjo, w, v_lo, v_bias`): **`7.20e-12` to `6.11e-10`** relative error (`crates/zym-circuit/tests/hb_pac.rs`).
- LTI limit (`V_LO = 0`) vs `SparseAcPlan`: **`< 1e-13`**.
- Zero heap allocations after warm-up for both `DirectSparse` and `Gmres` forward, PXF, and VJP (`crates/zym-circuit/tests/c13_zero_alloc.rs`).

---

## 3. Autonomous Oscillator PSS & $O(1)$ Frequency/Amplitude Adjoints

Uses diagonal phase-anchor bordered LU factorization $A = J_X + \beta e_{\text{ph}} e_{\text{ph}}^T$ (modifying one existing diagonal slot) with anti-DC-collapse amplitude guards, `AutoStartup::TransientFft` startup, and single-transpose-solve frequency adjoints $\nabla_{\mathbf{p}} f_{\text{osc}}$ reusing the converged factored matrix $A$.

| Oscillator | `TransientFft` Cold Start | Warm-Start Solve | Warm + Exact $\nabla_{\mathbf{p}} f_{\text{osc}}$ | Cached-LU Grad Only | 64-pt $f_{\text{osc}}(V_{\text{tune}}) + K_{\text{VCO}}$ Sweep |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Cross-Coupled LC VCO (nonlinear varactor, `H = 7`, `967.14 MHz`) | **52.95 ms** | **1.474 ms** | **1.520 ms** | **0.051 ms** (`3.4%` overhead) | **98.35 ms** (`1.54 ms/corner`) |
| 5-Stage CMOS EKV Ring Osc (`H = 9`, `1893.97 MHz`) | **514.56 ms** | **6.176 ms** | — | — | — |

- Python SciPy `L-BFGS-B` (`jac=True`) VCO sizing (`test_scipy_lbfgsb_vco_frequency_and_swing_sizing` in `crates/zym-py/tests/test_hb_pac_pss.py`): optimizes `(l_val, cjo, w_val)` to exact target `f_osc = 1.150000 GHz` and `1.44 V` swing in **12 iterations / 24.86 ms** (`6.01e-14` relative frequency error).
- Adjoint parity vs 5-point central FD (`crates/zym-circuit/tests/autonomous_pss.rs`):
  - LC VCO $\partial f_{\text{osc}} / \partial \mathbf{p}$ (including $K_{\text{VCO}} = -117.05\text{ MHz/V}$): **`6.74e-13` to `2.45e-11`**;
  - LC VCO $\partial |V_1|^2 / \partial \mathbf{p}$: **`4.47e-13` to `2.31e-10`**;
  - 3-stage & 5-stage CMOS EKV Ring Oscillators $\partial f_{\text{osc}} / \partial (V_{DD}, W_n, C_{\text{load}})$: **`4.36e-13` to `3.77e-10`**.
- Residual infinity norm: `||R||_∞ = 3.39e-14 < 1e-11`, phase pin `|X_ref,s1| < 1e-14`.

---

## 4. `ngspice-47` Suite 8 Cross-Engine Parity & Speedup

Full parity run (`benchmarks/compare/circuit_parity/run_parity.py`): **218 / 218 checks PASS** across Suites 1–8.

| Deck (`Suite 8`) | Quantity | Relative Diff vs `ngspice-47` | Zym Time | `ngspice-47` Transient Time | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `s8_diode_mixer.cir` | HB-PAC downconversion $\|H_{-1}\|$ (vs 2-tone tran FFT) | **`1.949e-04`** | **0.132 ms** | `760.67 ms` | **5,768×** |
| `s8_diode_mixer.cir` | HB-PAC upconversion $\|H_{+1}\|$ (vs 2-tone tran FFT) | **`1.982e-05`** | (same solve) | (same run) | **5,768×** |
| `s8_lc_vco.cir` | Autonomous PSS $f_{\text{osc}}$ + $K_{\text{VCO}}$ (vs 3-pt tran FD) | `2.019e-04` ($f_{\text{osc}}$), `1.746e-03` ($K_{\text{VCO}}$) | **9.04 ms** (`TransientFft`) | `305.11 ms` (3 tran runs) | **33.8×** |
| `s8_ring_osc3.cir` | Autonomous PSS $f_{\text{osc}}$ (3-stage CMOS ring) | **`5.321e-05`** | **14.55 ms** | `61.70 ms` | **4.2×** |

---

## 5. Regression Gates Verified

- **`circuit_bode` (`eval_complex_into`, 100k points)**: **`0.099 ms`** (gate `< 0.25 ms`)
- **`SweepSession.run_params` (100k points)**: **`0.096 ms`** (gate `< 0.40 ms`)
- **Python runtime**: `216 / 216` pytest pass; zero `sympy`/`mpmath` runtime imports.
- **`zym-wasm --no-default-features` (`wasm32-unknown-unknown`)**: `0` occurrences of `zym-groebner`, `zym-calculus`, `zym-dae`, `rayon`.
- **`Cargo.lock`**: untouched; `0` `#[deprecated]` attributes; `0` PDK files under `work/`.
