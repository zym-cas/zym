# Batch A2b Performance & Symbolic-to-Sizing Reverse Synthesis Report (`2026-12`)

Closed-loop Forward ↔ Reverse circuit synthesis engine (`crates/zym-circuit/src/approx/{lbfgsb.rs, sizing.rs}` + `zym` / `zym-py` / `zym-wasm`):
1. **Stage 1 (`private_arena()`)**: Batch A1/A2a symbolic `ApproxReport` generation → triangular equation peeling & symbolic inversion (`zym_rules::solve::{invert, solve_expr}` with symbolic `<metric>_target` nodes) → EKV $g_m / I_D$ physical inverse mapping (`invert_ekv_w_for_gm_id`, `invert_ekv_id_for_gm_w`).
2. **Stage 2 (Pure-Rust Box-Constrained L-BFGS-B)**: Zero-dependency, `wasm32`-compatible projected L-BFGS-B (`Linear` / `Log` / `Logit` scaling, zero-allocation reusable `LbfgsbWorkspace`) driven by exact $O(1)$ adjoint gradients (`CoupledDcAcAdjointPlan`, `NoisePlan`, `ShootingPssPlan`, `AutonomousPnoisePlan`, `TwoToneHbPlan`).
3. **Stage 3 (`out_arena`)**: Post-sizing symbolic re-certification attaching verified `ApproxReport` formulas at `opt_params`.

---

## 1. Benchmark Results: Warm-Start vs. Cold-Start (`cargo bench --bench a2b_symbolic_sizing`, median 15 runs, release, post-A2b.5)

| Showcase Circuit | Mode | Wall (ms) | Gate | Warm (ms) | Opt (ms) | Recert (ms) | Iters | Evals | Specs Met | Certified | Iter Ratio (Cold/Warm) |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|
| **2-Stage EKV Miller Op-Amp** | Warm (`Sym inv + L-BFGS-B`) | **`3.560`** | `< 30.0 ms` | **`1.359`** | `1.358` | `0.532` | **`2`** | `3` | `true` | `true` | **`3.50×`** |
| **2-Stage EKV Miller Op-Amp** | Cold (`Box mid + L-BFGS-B`) | `4.327` | `< 30.0 ms` | `0.000` | `4.074` | `0.000` | `7` | `8` | `true` | `—` | — |
| **Boost Converter (CCM)** | Warm (`Sym inv + L-BFGS-B`) | `19.847` | `< 40.0 ms` | `2.136` | `16.266` | `0.444` | `11` | `16` | `true` | `true` | `1.55×` |
| **Boost Converter (CCM)** | Cold (`Box mid + L-BFGS-B`) | `21.368` | `< 40.0 ms` | `0.000` | `19.494` | `0.000` | `17` | `19` | `true` | `—` | — |
| **4th-Order SEPIC (CCM)** | Warm (`Sym inv + L-BFGS-B`) | **`16.767`** | `< 60.0 ms` | `2.332` | `12.102` | `1.105` | **`8`** | `14` | `true` | `true` | **`4.25×`** |
| **4th-Order SEPIC (CCM)** | Cold (`Box mid + L-BFGS-B`) | `40.664` | `< 60.0 ms` | `0.000` | `38.972` | `0.000` | `34` | `41` | `true` | `—` | — |
| **LC VCO (`2.0 GHz`, PN)** | Warm (`Sym inv + L-BFGS-B`) | `0.357` | `< 50.0 ms` | `0.247` | `0.057` | `0.019` | **`1`** | `4` | `true` | `true` | **`5.00×`** |
| **LC VCO (`2.0 GHz`, PN)** | Cold (`Box mid + L-BFGS-B`) | `0.138` | `< 50.0 ms` | `0.000` | `0.119` | `0.000` | `5` | `7` | `true` | `—` | — |
| **Degenerated EKV LNA (IIP3)** | Warm (`Sym inv + L-BFGS-B`) | `16.615` | `< 50.0 ms` | `5.527` | `6.861` | `2.151` | `1` | `2` | `true` | `true` | `1.00×` |
| **Degenerated EKV LNA (IIP3)** | Cold (`Box mid + L-BFGS-B`) | `8.902` | `< 50.0 ms` | `0.000` | `6.864` | `0.000` | `1` | `2` | `true` | `—` | — |

> **Observations (post-A2b.5)**:
> - All 5 showcase circuits meet their wall-clock targets (`3.560 < 30 ms`, `19.847 < 40 ms`, `16.767 < 60 ms`, `0.357 < 50 ms`, `16.615 < 50 ms`), satisfy all target specs (`all_specs_met == true`), and produce `100%` certified Stage-3 symbolic `ApproxReport`s (`certified == true`).
> - On **2-Stage EKV Miller Op-Amp**, prioritizing `inoise_v_rt_hz` with favorable-sensitivity peeling + EKV $g_m/I_D$ inverse mapping cuts L-BFGS-B iterations from `7` (Cold) / `6` (pre-A2b.5 Warm) down to **`2`** (**`3.50×`** reduction, total wall time `3.560 ms` **faster than Cold** `4.327 ms`, `warm_start_ms = 1.359 ms < 1.5 ms`).
> - On **4th-Order SEPIC CCM** and **LC VCO**, Stage-1 symbolic inversion reduces L-BFGS-B iterations by **`4.25×`** (`8` vs `34`, **`2.43×`** faster total wall time) and **`5.00×`** (`1` vs `5`), and **Power Cold mode** now strictly reports `warm_start_ms = 0.000 ms` with redundant baseline shooting solves eliminated via 1-entry trajectory caching.
> - On **Degenerated EKV LNA**, pairing `iip3_dbm -> R_deg` before `gain_db -> W_lna` (with `g1` aliased to EKV `gm_m0`) populates both Stage-1 trace entries (`R_deg = 145.6 Ω`, `W_lna = 79.9 µm`) and converges to an optimum certified at `err_db = 0.383 dB < 0.50 dB` (`certified == true`).

---

## 2. Stage-1 Symbolic Inversion Trace & Optimization Summary

| Circuit | Metric → Var | Initial Symbolic Equation | Inverted Design Expression | Warm-Start Value | Final Optimum (`opt_params`) |
|:---|:---|:---|:---|---:|:---|
| **2-Stage Miller** | `inoise_v_rt_hz -> W_in` | 7-term input-referred noise PSD | $\text{num\_inv}(gm_{m1} = 1.4388\text{ mS}) \xrightarrow{\text{EKV } g_m/I_D} W_{\text{in}}$ | `1.0131e-4` (`101.3 u`) | `W_in=178.1u, W_2=256.8u, C_c=13.78 pF, I_bias=81.6u` |
| **Boost CCM** | `v_out -> D` | $M = \frac{1}{-D+1}$ | $D = \frac{v_{\text{out\_target}} - 1}{v_{\text{out\_target}}}$ | `0.5000` | `D=0.5128, L=63.25 uH, C=63.25 uF` |
| **4th-Order SEPIC** | `v_out -> D` | $M = -\frac{D}{D - 1}$ | $D = \frac{v_{\text{out\_target}}}{v_{\text{out\_target}} + 1}$ | `0.6000` | `D=0.6047, L_1=109.55 uH, C_o=89.12 uF` |
| **LC VCO** | `f_osc -> L_tank` | $\frac{1}{2\pi\sqrt{C_{eff} L_{eff}}}$ | $\frac{1}{4 C_{eff} f_{\text{osc\_target}}^2 \pi^2}$ | `1.8281e-9` (`1.83 nH`) | `L_tank=1.8280 nH, C_tank=3.4640 pF, g_neg=2.145 mS` |
| **Degenerated LNA** | `iip3_dbm -> R_deg`, `gain_db -> W_lna` | $A_{\text{IIP3}}$ & $-R_3 (gm_{m0} \parallel 1/R_4)$ | $\text{num\_inv}(R_4 = 145.6\,\Omega)$, $\text{num\_inv}(gm_{m0} = 12.79\text{ mS}) \xrightarrow{\text{EKV}} W_{\text{lna}}$ | `R_deg=145.6 Ohm, V_b=0.90 V, W_lna=79.9u` | `R_deg=103.2 Ohm, V_bias=1.05 V, W_lna=80.0u` |

### Spec Trajectory (`init_value -> final_value`)
- **Miller Op-Amp**: `dc_gain_db >= 50`: `88.56 -> 88.30 dB` | `f_ugf >= 18 MHz`: `19.82 -> 18.58 MHz` | `pm_deg >= 60°`: `55.41 -> 76.06°` | `inoise <= 30 nV/rtHz`: `32.77 -> 26.07 nV/rtHz`.
- **Boost CCM**: `v_out == 24 V`: `23.33 -> 24.00 V` | `delta_il <= 0.80 A`: `0.460 -> 0.472 A` | `delta_vo <= 0.08 V`: `0.0606 -> 0.0643 V`.
- **SEPIC CCM**: `v_out == 18 V`: `17.47 -> 18.00 V` | `delta_il <= 0.70 A`: `0.320 -> 0.323 A` | `delta_vo <= 0.06 V`: `0.0572 -> 0.0506 V`.
- **LC VCO**: `f_osc == 2.0 GHz`: `1.9999 -> 2.0000 GHz` | `phase_noise_dbc <= -122 dBc/Hz`: `-125.43 -> -125.43 dBc/Hz`.
- **Degenerated LNA**: `gain_db >= 3.0 dB`: `0.91 -> 3.68 dB` | `iip3_dbm >= 10.0 dBm`: `9.29 -> 11.72 dBm`.

---

## 3. Stage-3 Post-Sizing Certified Symbolic Formulas

- **Miller Op-Amp (`mos:moderate:sat=true`)**:
  - $A_0$ (`rel=2.05e-3`, `0.0178 dB`, `certified=true`): $\frac{-gm_{m1} gm_{m2} gm_{m4} gm_{m6} (ro_{m6} \parallel ro_{m7}) - gm_{m1} gm_{m2} gm_{m3} gm_{m6} (ro_{m6} \parallel ro_{m7})}{\frac{gm_{m1} gm_{m3}}{ro_{m4}} + \frac{gm_{m1} gm_{m4}}{ro_{m2}} + \frac{gm_{m1} gm_{m3}}{ro_{m2}} + \frac{gm_{m2} gm_{m3}}{ro_{m4}}}$
  - $p_1$ (`rel=1.47e-2`, `0.1283 dB`, `certified=true`), $H(s)$ (`rel=4.34e-2`, `0.3851 dB`, `certified=true`), $S_{v,\text{in}}$ (`rel=8.59e-3`, `0.0374 dB`, `certified=true`).
- **Boost CCM (`power_ccm`)**:
  - $M(D)$ (`rel=1.85e-2`, `0.1626 dB`, `certified=true`): $\frac{(-D+1) R}{(-D+1)^2 R + D R_{on}}$
  - $\Delta I_L$ (`rel=2.90e-2`, `0.2558 dB`, `certified=true`): $\frac{D V_{in}}{L f_s}$
  - $\omega_{z,\text{RHP}}$ (`rel=8.90e-4`, `0.0077 dB`, `certified=true`): $\frac{D^2 R + R - 2 D R}{L}$
- **4th-Order SEPIC CCM (`power_ccm`)**:
  - $M(D)$ (`rel=1.80e-2`, `0.1577 dB`, `certified=true`): $\frac{D (-D+1) R}{(-D+1)^2 R + D R_{on}}$
  - $\Delta I_{L1}$ (`rel=2.54e-2`, `0.2235 dB`, `certified=true`): $\frac{D V_{in}}{L_1 f_s}$
- **LC VCO (`osc_harmonic_lc`)**:
  - $f_{\text{osc}}$ (`rel=4.32e-5`, `certified=true`): $\frac{1}{2\pi\sqrt{C_{eff} L_{eff}}}$
  - $\mathcal{L}(\Delta f)$ (`rel=1.62e-4`, `0.0007 dB`, `certified=true`): $\frac{2 \left(\frac{1}{4 \pi C_{eff} \Delta_f R_p}\right)^2 T k_B}{P_{sig}}$
- **Degenerated EKV LNA (`rf_weak_cubic`)**:
  - $A_{\text{IIP3}}$ (`rel=4.32e-2`, `0.3831 dB`, `certified=true`): $\sqrt{\left|\frac{4 (R_4 g_1 + 1)^3 g_1}{3 \left(g_3 - \frac{2 g_2^2}{g_1 + 1/R_4}\right)}\right|}$
  - $\text{IIP3}_{\text{dBm}}$ (`rel=3.27e-2`, `0.3831 dB`, `certified=true`).

---

## 4. Batch A1 & A2a Zero-Regression Verification (Release)

### `benches/a1_symbolic_approx.rs`
| Showcase Circuit | Wall Time (ms) | Rel Error | Err (dB) | Certified |
|:---|---:|---:|---:|:---:|
| 2-stage Miller (`8 FET`) | `0.437` | `1.90e-2` | `0.3528` | `true` |
| 32-FET CMOS Op-Amp (`57 dev`) | `0.834` | `2.03e-2` | `0.3651` | `true` |
| Buck CCM (`500 kHz`) | `0.037` | `1.16e-2` | `0.1012` | `true` |
| Boost CCM (`+RHP zero`) | `0.086` | `9.49e-3` | `0.0089` | `true` |
| Boost DCM | `0.124` | `4.68e-3` | `0.0407` | `true` |
| Flyback CCM (`K=0.998`) | `0.102` | `2.26e-2` | `0.0647` | `true` |
| EKV Cross-Coupled LC VCO | `0.025` | `3.55e-2` | `0.1572` | `true` |
| Degenerated LNA (`Pass-2 g2^2`) | `0.057` | `1.70e-2` | `0.1488` | `true` |

Micro-kernels: `extract_device_taylor3_at_dc`: EKV=`2.635 us`, BJT=`1.099 us`; SAG triple-loop scoring `powi=71.84 us -> wpow=26.06 us` (`2.76x` speedup).

### `benches/a2a_symbolic_approx.rs`
- **Power SSA**: Buck CCM `0.044 ms`, Boost CCM `0.084 ms`, Boost DCM `0.119 ms`, Flyback CCM `0.101 ms`, Cuk CCM `0.108 ms`, SEPIC CCM `0.339 ms`, Sync Buck CCM `0.036 ms` (`7/7 certified`).
- **Tian Loop Stability**: 2-stage Miller `0.583 ms` (`Err(deg)=1.180`), PMOS LDO `1.054 ms` (`Err(deg)=2.225`), Bidirectional Resistive Loop `0.378 ms` (`Err(deg)=1.924`) (`3/3 certified`).
- **Switched-Cap**: S/H `0.114 ms`, SC Integrator `0.196 ms`, 1st-Order SC LPF `0.354 ms` (`3/3 certified`).

---

## 5. Section 6.3 Workspace Gates & Hygiene Summary

- **Invariant Diffs**: `git diff --stat crates/zym-core crates/zym-jit Cargo.lock` -> empty; `grep -rn "#[deprecated" crates/` -> `0` hits; `work/` tracked/untracked -> `0` files.
- **Formatting & Static Checks**: `cargo fmt --all --check` -> clean; `cargo check --workspace --all-targets` -> `0` warnings; all 6 `zym-wasm` check combos (`--no-default-features --target wasm32-unknown-unknown`, `--no-default-features`, `--features dae`, `--features calculus`, `--features groebner`, `--all-features --all-targets`) -> `0` warnings; `cargo tree -p zym-wasm --no-default-features --target wasm32-unknown-unknown --edges normal` -> `0` hits for `zym-groebner`, `zym-calculus`, `zym-dae`, `rayon`, `wgpu`.
- **Zero-Alloc & Arena Hygiene (`--release`)**: `approx_zero_leak` `2/2` (`scratch_node_count == 0`, `scratch_ext_count == 0`, `base_big_delta == 0` across forward & sizing stress loops), `c13_zero_alloc` `4/4`, `c14_zero_alloc` `1/1`, `c15_zero_alloc` `1/1`, `ekv_zero_alloc` `3/3`, `hb_zero_alloc` `4/4`, `dae_zero_alloc` `1/1`, `arena_intern -- --test` `4/4`.
- **Hot Paths & External Parity**:
  - `circuit_bode` example (`100k x 3`): `0.093 ms` (`< 0.25 ms`, max rel err `6.63e-16` / `1.21e-15` / `1.27e-15`).
  - `zym-py`: `238/238 PASS` (`7.18s`, including `test_sizing.py`, `test_approx.py`, and zero `scipy`/`sympy`/`mpmath` startup/sizing imports).
  - `zym-wasm` (`--release`): `20/20 PASS`; `zym` doc-tests: `11/11 PASS`.
  - `ngspice-47` parity (`run_parity.py`): **`253/253 PASS`**.
  - Debug `sizing_*` + `approx_zero_leak` (`zym-circuit`): **`11/11 PASS`**; Release `sizing_*` + `approx_zero_leak`: **`11/11 PASS`** (including new EKV $g_m/I_D$ roundtrip, `NoisePlan` VJP, IFT `f_ugf`/`pm_deg` central-FD checks, Power `warm_start_ms == 0.0` + clean SEPIC LaTeX assertions, and LNA non-empty `symbolic_trace` assertion).
  - Note: in one earlier parallel release run, `sizing_lbfgsb::lbfgsb_workspace_zero_allocations_on_reuse` saw `4` global-allocator counts from concurrent test threads; standalone re-run passed `3/3` with `0` allocations.
