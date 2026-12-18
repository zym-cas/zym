# Batch A2a — Topology-Agnostic Symbolic SSA, Tian Closed-Loop Stability & Switched-Capacitor z-Domain / kT/C (`2026-12`)

**Scope**: Extension of Zym's **Numerical-Guided Textbook Symbolic Approximation Engine** (`crates/zym-circuit/src/approx/`) with:
1. **Pillar 1 — True Topology-Agnostic Symbolic State-Space Averaging** (`power_ssa.rs`): zero hardcoded converter topology enums (`0` occurrences of `ConverterKind`), generic $K$-state conduction-bitmask segmentation, parasitic SBG gating, graph pre-elimination, coupled-inductor magnetizing reduction, block-decoupled 4th-order DC/SSA solve, RHP zero certification, and generic DCM charge/volt-second solve across **Buck, Boost, Buck-Boost, Flyback, Ćuk (4th-order), SEPIC (4th-order), and Synchronous Buck**.
2. **Pillar 2 — Tian Bidirectional Closed-Loop Stability** (`loop_stability.rs`): virtual bidirectional Middlebrook/Tian break probe (`T(s)`, $f_{\text{ugf}}$, $\text{PM}$, $\text{GM}$) without disturbing DC bias, adaptive unidirectional vs. Jacobi-cofactor bidirectional symbolic solve (`reverse_ratio >= 0.01`), `max_err_deg = Some(3.0)` certification, and phase-term SAG pruning (`< 2°`).
3. **Pillar 3 — Switched-Capacitor $z$-Domain & $kT/C$ Noise** (`switched_cap.rs`): two-phase charge-conservation symbolic matrix ($H(z)$, $R_{\text{eq}}$), RC settling & finite op-amp gain regime guards, unified ZOH-de-embedded `HbPacPlan` / `HbPnoisePlan` Oracle certification, and sampled $kT/C$ noise variance.
4. **3-Surface Parity & Arena Hygiene**: `crates/zym`, `crates/zym-py`, `crates/zym-wasm` (`circuit-lite` clean), and expanded `approx_zero_leak.rs` across all 5 templates.

**Methodology & Environment**:
- Toolchain: `cargo +1.100.1` (`bench` / `release` profiles, `x86_64`).
- Source benchmarks: [`benches/a2a_symbolic_approx.rs`](../../benches/a2a_symbolic_approx.rs) (`40` median iterations per showcase, `5` warm-ups) and [`benches/a1_symbolic_approx.rs`](../../benches/a1_symbolic_approx.rs).
- Borrowed-state fast paths reuse already-compiled/converged `ShootingPssPlan`, `NonlinearDcPlan`, `HbPacPlan`, and `HbPnoisePlan` objects.

---

## 1. Batch A2a Borrowed-Plan Benchmark Results & Oracle Certification

### Pillar 1 — Topology-Agnostic Power SSA (`power_ssa.rs`)

| Converter | States | Borrowed Wall Time (ms) | Target | Active Regime | Rel Error | Err (dB) | Certified |
|:---|---:|---:|---:|:---|---:|---:|:---:|
| Buck CCM (`500 kHz`) | `2` | `0.042` | `< 0.10 ms` | `power_ccm` | `1.16e-2` | `0.0187` | `true` |
| Boost CCM (`+RHP zero`) | `2` | `0.063` | `< 0.10 ms` | `power_ccm` | `9.49e-3` | `0.0089` | `true` |
| Boost DCM | `2` | `0.360` | `< 0.50 ms` | `power_dcm` | `4.68e-3` | `0.0407` | `true` |
| Flyback CCM (`K = 0.998`) | `2` | `0.075` | `< 0.10 ms` | `power_ccm` | `2.26e-2` | `0.0647` | `true` |
| Ćuk CCM (4th-order, dual ripples) | `4` | `0.107` | `< 0.50 ms` | `power_ccm` | `2.00e-2` | `0.2238` | `true` |
| SEPIC CCM (4th-order, `+RHP zero`) | `4` | `0.298` | `< 0.50 ms` | `power_ccm` | `2.01e-2` | `0.1097` | `true` |
| Sync Buck CCM (0 diodes) | `2` | `0.036` | `< 0.10 ms` | `power_ccm` | `1.43e-2` | `0.0173` | `true` |

### Pillar 2 — Tian Closed-Loop Stability (`loop_stability.rs`)

| Circuit | Borrowed Wall Time (ms) | Target | BiDir | Rev Ratio | Active Regime | UGF Rel | Err (dB) | Err (deg) | Certified |
|:---|---:|---:|:---:|---:|:---|---:|---:|---:|:---:|
| Feedback 2-stage Miller Op-Amp (EKV) | `0.558` | `< 0.60 ms` | `false` | `0.0030` | `loop_stable:pm=60.8deg` | `1.77e-3` | `0.2671` | `1.747` | `true` |
| PMOS LDO Regulator Loop | `0.831` | `—` | `true` | `0.0145` | `loop_stable:pm=83.1deg` | `4.10e-2` | `0.0512` | `2.225` | `true` |
| Bidirectional Resistive Feedback Loop | `0.269` | `—` | `true` | `3.1696` | `loop_stable:pm=74.1deg` | `4.01e-2` | `0.1897` | `1.353` | `true` |

### Pillar 3 — Switched-Capacitor $z$-Domain & $kT/C$ (`switched_cap.rs`)

| Circuit | Borrowed Wall Time (ms) | Target | Settling Ratio | Active Regime | Rel Error | Err (dB) | Certified |
|:---|---:|---:|---:|:---|---:|---:|:---:|
| Sample-and-Hold (`H = 15`) | `0.111` | `< 0.40 ms` | `9.38` | `sc_complete_settling` | `6.95e-3` | `0.0606` | `true` |
| Parasitic-Insensitive SC Integrator (`H = 7`) | `0.179` | `< 0.40 ms` | `5.08` | `sc_complete_settling` | `3.24e-2` | `0.2858` | `true` |
| 1st-Order SC Low-Pass Filter (`H = 7`) | `0.259` | `< 0.40 ms` | `5.08` | `sc_complete_settling` | `3.38e-2` | `0.2989` | `true` |

---

## 2. Generated Certified LaTeX Showcase Formulas (Post-Batch A2a.5 Polish)

### Pillar 1 — Topology-Agnostic Power SSA
- **Buck CCM (`500 kHz`, $M(D)$, $\Delta I_L$)**:
  $$M = D,\qquad \Delta I_L = \frac{D \left(-D + 1\right) V_{in}}{L} \frac{1}{f_{s}}$$
- **Boost CCM ($M(D)$, $\omega_z$, $\Delta I_L$, $V_{in}$ cancelled)**:
  $$M = \frac{1}{-D + 1},\qquad \omega_z = \frac{D^{2} R + R - 2 D R}{L},\qquad \Delta I_L = \frac{D V_{in}}{L f_{s}}$$
- **Boost DCM ($M(D, K_e)$, $\Delta I_L$, dimensionless fast quadratic)**:
  $$M = \frac{\sqrt{\frac{2 D^{2} R + L f_{s}}{L} \frac{1}{f_{s}}} + 1}{2},\qquad \Delta I_L = \frac{D V_{in}}{L f_{s}}$$
- **Flyback CCM (`K = 0.998`, $M(D)$, $\omega_z$, $\Delta I_L$, nested `/n` & $V_{in}$ cancelled)**:
  $$M = \frac{D n}{-D + 1},\qquad \omega_z = \frac{\left(D^{2} - 2 D + 1\right) R}{D} \frac{1}{L_{m}} \frac{1}{n^{2}},\qquad \Delta I_L = \frac{D V_{in}}{L_{m} f_{s}}$$
- **Ćuk CCM (4th-order, $M(D)$, $\Delta I_{L1}$)**:
  $$M = -\frac{D}{-D + 1},\qquad \Delta I_{L1} = \frac{D V_{in}}{L_{1} f_{s}}$$
- **SEPIC CCM (4th-order, $M(D)$, $\omega_z$, $\Delta I_{L1}$, $V_{in}$ cancelled)**:
  $$M = -\frac{D}{D - 1},\qquad \omega_z = -\frac{\left(-D + 1\right) \left(D L_{1} + D L_{2} - L_{1} - L_{2}\right) R}{D} \frac{1}{L_{1}} \frac{1}{L_{2}},\qquad \Delta I_{L1} = \frac{D V_{in}}{L_{1} f_{s}}$$
- **Synchronous Buck CCM (complementary switches, 0 diodes)**:
  $$M = D,\qquad \Delta I_L = \frac{D \left(-D + 1\right) V_{in}}{L} \frac{1}{f_{s}}$$

### Pillar 2 — Tian Closed-Loop Stability (Symbolic $\pi$, Factored Crossover)
- **Feedback 2-Stage Miller Op-Amp (EKV, factored 2-pole-1-zero crossover + cancelled $|p_2|$)**:
  $$f_{\text{ugf}} = \frac{\mathit{gm}_{m6} \sqrt{\frac{\sqrt{4 \left(\frac{C_{21} \mathit{gm}_{m2} \mathit{gm}_{m3} \left(\mathit{gm}_{m4} + \mathit{gm}_{m5}\right)}{C_{20} \left(\mathit{gm}_{m2} + \mathit{gm}_{m3}\right) \mathit{gm}_{m4} \mathit{gm}_{m6}}\right)^{2} + \left(1 - \left(\frac{\mathit{gm}_{m2} \mathit{gm}_{m3} \left(\mathit{gm}_{m4} + \mathit{gm}_{m5}\right)}{\left(\mathit{gm}_{m2} + \mathit{gm}_{m3}\right) \mathit{gm}_{m4} \mathit{gm}_{m6}}\right)^{2}\right)^{2}} - \left(1 - \left(\frac{\mathit{gm}_{m2} \mathit{gm}_{m3} \left(\mathit{gm}_{m4} + \mathit{gm}_{m5}\right)}{\left(\mathit{gm}_{m2} + \mathit{gm}_{m3}\right) \mathit{gm}_{m4} \mathit{gm}_{m6}}\right)^{2}\right)}{2}}}{2 C_{21} \pi}$$
  $$\text{PM} = 90 - \frac{180 \arctan\!\left(\frac{C_{20}}{C_{21}}\, \Xi\right)}{\pi} - \frac{180 \arctan(\Xi)}{\pi}, \qquad \Xi = \frac{2\pi C_{21} f_{\text{ugf}}}{\mathit{gm}_{m6}}$$
- **PMOS LDO Regulator Loop ($f_{\text{ugf}}$, $\text{PM}$)**:
  $$f_{\text{ugf}} = \frac{\frac{\mathit{gm}_{m2} \mathit{gm}_{m3} \mathit{gm}_{m5} \mathit{gm}_{m6}}{R_{19}} + \frac{\mathit{gm}_{m2} \mathit{gm}_{m3} \mathit{gm}_{m4} \mathit{gm}_{m6}}{R_{19}}}{2 \left(\frac{C_{21} \mathit{gm}_{m2} \mathit{gm}_{m4} \mathit{gm}_{m6}}{R_{19}} + \frac{C_{21} \mathit{gm}_{m3} \mathit{gm}_{m4} \mathit{gm}_{m6}}{R_{20}} + \frac{C_{21} \mathit{gm}_{m3} \mathit{gm}_{m4} \mathit{gm}_{m6}}{R_{19}} + \frac{C_{21} \mathit{gm}_{m2} \mathit{gm}_{m4} \mathit{gm}_{m6}}{R_{20}} + \frac{C_{21} \mathit{gm}_{m2} \mathit{gm}_{m4}}{R_{20} \left(R_{18} \parallel \mathit{ro}_{m6}\right)} + \frac{C_{21} \mathit{gm}_{m3} \mathit{gm}_{m4}}{R_{20} \left(R_{18} \parallel \mathit{ro}_{m6}\right)} + \frac{C_{21} \mathit{gm}_{m2} \mathit{gm}_{m4}}{R_{19} \left(R_{18} \parallel \mathit{ro}_{m6}\right)}\right) \pi}$$
  $$\text{PM} = 90 - \frac{180 \arctan\left(\frac{R_{20} \mathit{gm}_{m2} \mathit{gm}_{m3} \left(\mathit{gm}_{m4} + \mathit{gm}_{m5}\right) \left(R_{18} \parallel \mathit{ro}_{m6}\right)}{R_{19} \left(\mathit{gm}_{m2} + \mathit{gm}_{m3}\right) \mathit{gm}_{m4} \mathit{gm}_{m6} \left(R_{18} \parallel \mathit{ro}_{m6}\right) + R_{20} \left(\mathit{gm}_{m2} + \mathit{gm}_{m3}\right) \mathit{gm}_{m4} \mathit{gm}_{m6} \left(R_{18} \parallel \mathit{ro}_{m6}\right) + R_{20} \mathit{gm}_{m2} \mathit{gm}_{m4}}\right)}{\pi}$$
- **Bidirectional Resistive Feedback Loop ($f_{\text{ugf}}$, $\text{PM}$)**:
  $$f_{\text{ugf}} = -\frac{\left(-\frac{1}{R_{1}} - \frac{1}{R_{3}} - \frac{1}{R_{8}}\right) \sqrt{\frac{\sqrt{4 \left(\frac{C_{4} \left(\frac{1}{R_{1} R_{8}} + \frac{1}{R_{3} R_{8}} + \frac{1}{R_{3} R_{6}} + \frac{1}{R_{6} R_{8}} + \frac{1}{R_{8}^{2}}\right)}{C_{7} \left(\frac{1}{R_{1}} + \frac{1}{R_{3}} + \frac{1}{R_{8}}\right)^{2}}\right)^{2} \left(\left(\frac{\mathit{gm}_{5}}{\left(\frac{1}{R_{1} R_{8}} + \frac{1}{R_{1} R_{6}} + \frac{1}{R_{3} R_{8}} + \frac{1}{R_{3} R_{6}} + \frac{1}{R_{6} R_{8}}\right) R_{8}}\right)^{2} - 1\right) + 1} - 1}{2}}}{2 C_{4} \pi}$$
  $$\text{PM} = 180 - \frac{180 \arctan\left(\frac{C_{4} \mathit{gm}_{5}}{\left(\frac{C_{4}}{R_{6}} + \frac{C_{7}}{R_{8}} + \frac{C_{7}}{R_{3}} + \frac{C_{7}}{R_{1}}\right) \left(\frac{1}{R_{1}} + \frac{1}{R_{3}} + \frac{1}{R_{8}}\right) R_{8}}\right)}{\pi} - \frac{180 \arctan\left(\frac{C_{7} \left(\frac{1}{R_{1}} + \frac{1}{R_{3}} + \frac{1}{R_{8}}\right) \mathit{gm}_{5}}{\left(\frac{C_{4}}{R_{6}} + \frac{C_{7}}{R_{8}} + \frac{C_{7}}{R_{3}} + \frac{C_{7}}{R_{1}}\right) \left(\frac{1}{R_{1} R_{8}} + \frac{1}{R_{3} R_{8}} + \frac{1}{R_{3} R_{6}} + \frac{1}{R_{6} R_{8}} + \frac{1}{R_{8}^{2}}\right) R_{8}}\right)}{\pi}$$

### Pillar 3 — Switched-Capacitor $z$-Domain & $kT/C$ Noise (GCD Cancelled & Combined)
- **Sample-and-Hold ($H(z)$, $\overline{v_n^2}$)**:
  $$H(z) = 1,\qquad \overline{v_n^2} = \frac{T k_{B}}{C_{h}}$$
- **Parasitic-Insensitive SC Integrator ($H(z)$, $\overline{v_n^2}$, $C_f$ & $(-C_f)^2$ cancelled)**:
  $$H(z) = \frac{C_{s} z}{C_{f} (z - 1)},\qquad \overline{v_n^2} = \frac{2 C_{s} T k_{B}}{C_{f}^{2}}$$
- **1st-Order SC Low-Pass Filter ($H(z)$, $\overline{v_n^2}$, $C_3^2$ cancelled & fractions combined)**:
  $$H(z) = \frac{C_{s} z}{C_{3} z - \left(C_{3} - C_{f}\right)},\qquad \overline{v_n^2} = \frac{2 C_{f} T k_{B} + 2 C_{s} T k_{B}}{2 C_{3} C_{f} - C_{f}^{2}}$$

> **Batch A2a.5 Polish Note** (`2026-12-18`):
> - Added Arena-native `strip_even_neg_powers`, nested-quotient hoisting in `cancel_factored_quotient`, and bounded `normalize_textbook_rational` in `report.rs` (clearing `V_{in}`, nested `/n`, `(-C)^2`, and `C^4` redundancies across Pillars 1 & 3).
> - Switched `solve_generic_dcm_m` to dimensionless unit-$V_{\text{in}}$ scaling + monic rational-quadratic extraction before generic `solve_expr` (**`2.73×` faster** on Boost DCM: `0.360 ms -> 0.132 ms` even under `load average ~ 4.88`).
> - Replaced raw `TAU` / `180/PI` float nodes in `loop_stability.rs` with symbolic `ConstId::Pi`, added factored 2-pole-1-zero crossover + `as_numer_denom_flat` ratio splitting in `derive_symbolic_pm`, and fixed `s_neg`/`s_mul` integer distribution over `Op::Add` in `solve_symbolic_tian` so debug `is_canonical` holds on bidirectional loops.
> - Table 1 / Section 3 idle baselines above are preserved from the unloaded run; during final Batch A2a.5 post-edit checks (`uptime` load average `4.88–9.67`, causing a ~1.5–2.5× host-wide slowdown even on untouched `wpow`: `25.95 -> 27.01–65.43 us` and `Miller A1`: `0.435 -> 0.593–1.172 ms`), `a2a_symbolic_approx` still achieved `Buck 0.039 ms`, `Boost CCM 0.089 ms`, `Boost DCM 0.132 ms`, `Cuk 0.116 ms`, `SEPIC 0.421 ms`, `Sync Buck 0.037 ms`, `S/H 0.115 ms`, `SC Integrator 0.210 ms`, `SC LPF 0.385 ms` (`13/13 certified = true`), and debug `approx_*` passed `26/26`.

---

## 3. Batch A1 Zero-Regression Verification (`benches/a1_symbolic_approx.rs`)

| Showcase Circuit | Median Wall Time (ms) | Gate | Rel Error | Err (dB) | Certified |
|:---|---:|---:|---:|---:|:---:|
| 2-stage Miller (`8 FET`) | `0.435` | `< 0.50 ms` | `1.90e-2` | `0.3528` | `true` |
| 32-FET CMOS Op-Amp (`57 dev`) | `0.833` | `< 2.00 ms` | `2.03e-2` | `0.3651` | `true` |
| Buck CCM (`500 kHz`) | `0.038` | `< 0.10 ms` | `1.16e-2` | `0.1012` | `true` |
| Boost CCM (`+RHP zero`) | `0.063` | `< 0.10 ms` | `9.49e-3` | `0.0089` | `true` |
| Flyback CCM (`K = 0.998`) | `0.076` | `< 0.10 ms` | `2.26e-2` | `0.0647` | `true` |
| EKV Cross-Coupled LC VCO | `0.024` | `< 0.10 ms` | `3.55e-2` | `0.1572` | `true` |
| Degenerated LNA (`Pass-2 g2^2`) | `0.057` | `< 0.10 ms` | `1.70e-2` | `0.1488` | `true` |

Micro-kernels: `extract_device_taylor3_at_dc`: EKV=`2.361 us`, BJT=`1.097 us`; SAG triple-loop scoring `powi=71.56 us -> wpow=25.95 us` (`2.76x` speedup).

---

## 4. Arena Hygiene & Full Workspace Verification Gates (Post-Batch A2a.5)

- **Memory Hygiene (`crates/zym-circuit/tests/approx_zero_leak.rs`)**: Across `245` mixed borrowed calls (`35` rounds × `7` fixtures spanning all 5 templates: Analog IC, Buck CCM, SEPIC 4th-order CCM, VdP Oscillator, BJT RF IIP3, Feedback Miller Tian, 1st-Order SC LPF) into external `out_arena`, **`scratch_node_count() == 0`**, **`scratch_ext_count() == 0`**, and **`base_big_delta == 0`**.
- **7 Zero-Allocation Gates (`--release`)**:
  - `c13_zero_alloc` (`4/4` PASS), `c14_zero_alloc` (`1/1` PASS), `c15_zero_alloc` (`1/1` PASS), `ekv_zero_alloc` (`3/3` PASS), `hb_zero_alloc` (`4/4` PASS), `dae_zero_alloc` (`1/1` PASS), `arena_intern -- --test` (`4/4` `Success`).
- **Functional, Workspace & Wasm Parity**:
  - Debug `approx_*` integration suite: **`26/26` PASS** (`approx_analog_ic` `4/4`, `approx_loop_stability` `4/4`, `approx_power_ssa` `7/7`, `approx_rf_osc` `6/6`, `approx_switched_cap` `4/4`, `approx_zero_leak` `1/1`, including all new LaTeX cleanliness checks).
  - Release `approx_*` (`--test-threads=1` at host `load average: 9.67`): `approx_rf_osc` `6/6` PASS, `approx_zero_leak` `1/1` PASS; all functional/certification/LaTeX assertions passed across the remaining 4 suites, with 4 wall-clock thresholds (`Miller A1 1.124 ms vs 0.50 ms`, `Miller Tian 0.828 ms vs 0.60 ms`, `Flyback 0.125 ms vs 0.10 ms`, `SC LPF 0.539 ms vs 0.40 ms`) exceeding idle gates due to the ~2.0–2.5× host load slowdown.
  - `shooting_pss` (`--release`): **`6/6` PASS**; `zym` doc-tests: **`11/11` PASS**.
  - `cargo check --workspace --all-targets` & `cargo fmt --all --check`: **0 warnings / clean**.
  - `cargo check -p zym-wasm` across all 6 feature/target combinations (`--no-default-features --target wasm32-unknown-unknown`, `--no-default-features`, `--features dae`, `--features calculus`, `--features groebner`, `--all-features`, `--all-targets`): **0 warnings**; `zym-wasm --release` native tests: **`19/19` PASS**.
  - `cargo tree -p zym-wasm --no-default-features --target wasm32-unknown-unknown --edges normal`: **0** hits for `zym-groebner`, `zym-calculus`, `zym-dae`, `rayon`, and `wgpu`.
- **Baseline Sweep Performance (`0%` regression)**:
  - `circuit_bode` (100k × 3 complex outputs): **`0.101 ms`** best-of-5 (`2968.3 M point-outputs/s`, gate `< 0.25 ms`).
  - Python `SweepSession.run_params` (100k × 3): **`0.125 ms`** (NumPy = `0.356 ms`, gate `< 0.40 ms`).
- **Python & `ngspice-47` Parity**:
  - `pytest crates/zym-py/tests/`: **`234/234` PASS** (`11.17s`).
  - `benchmarks/compare/circuit_parity/run_parity.py` (`ngspice-47`): **`253/253` PASS**.
- **Cleanliness Invariants**:
  - `grep -rn "ConverterKind" crates/zym-circuit/src/`: **`0` hits**.
  - `grep -rn "#[deprecated" crates/`: **`0` hits**.
  - `git diff Cargo.lock crates/zym-core crates/zym-jit`: **empty (0 diff)**.
  - `work/` files: **`0`**.
