# Batch O1: 32-Transistor Sky130 `01v8` SVT-Only Op-Amp Global Optimization & BSIM4 Space-Mapping Sign-Off

## Executive Summary

Zym executed an end-to-end 16-variable global optimization and `ngspice-47` Sky130 BSIM4 Output Space-Mapping sign-off on a **32-transistor, 48-parameter** dual-CMFB two-stage folded-cascode operational amplifier (`sky130_fd_pr__nfet_01v8` / `sky130_fd_pr__pfet_01v8`, all drawn at $L = 0.5\ \mu\text{m}$ in $5\ \mu\text{m} \times m$ NMOS and $7\ \mu\text{m} \times m$ PMOS analog bins) simultaneously across `TT`, `FF`, and `SS` at $V_{DD} = 1.80\text{ V}$ and $C_L = 5\text{ pF}$/side:

- **Compiler & Solver Foundations (C12h + C12i + Batch O1 Engine Fix `92d7b30`)**: All 7 compiled plans (`dc_48p`, `ac_dm_48p`, `ac_dm_16p`, `ac_cm1_16p`, `ac_cm2_16p`, `noise_16p`, `noise_48p`) compile in **`83.2–174.3 ms`** with exactly **2 unique EKV templates** (NMOS + PMOS), converge cold at **`29/30 (96.7%)`** on random $\pm 40\%$ 16D perturbations (`1,020/1,024 = 99.6%` in Stage-1 batched Sobol AVX-512 search), and match central finite differences to **`3.25e-8 .. 6.21e-7`** relative error across all 8 metrics plus **`5.57e-7`** on the 1-pass 32-FET Pelgrom $dV_{\text{out}}/ddv_{t,i}$ VJP.
- **Global Search + Output Space-Mapping vs Nominal & Local-Only**:
  - **Nominal**: $P_{DDQ} = 1.756\text{ mW}$ (`TT` BSIM4) — **fails** BSIM4 `SS` GBW ($48.48\text{ MHz} < 50\text{ MHz}$), DM phase margin ($56.3^\circ / 51.0^\circ < 60^\circ$), and Pelgrom $3\sigma_{V_{os}}$ ($4.59\text{–}4.65\text{ mV} > 3.0\text{ mV}$).
  - **Local-Only EKV Baseline**: reaches $P_{DDQ} = 0.907\text{ mW}$ in EKV, but snaps to an **infeasible** BSIM4 design ($P_{DDQ} = 0.931\text{ mW}$, `FF` DM PM $= 47.1^\circ$, `TT` DM PM $= 53.0^\circ$, `SS` GBW $= 46.71\text{ MHz}$).
  - **Final BSIM4-Signed-Off Winner (`OSM iter 4`)**: achieves **100% simultaneous pass across all 8 specs on `TT`, `FF`, and `SS` in raw `ngspice-47` Sky130 BSIM4** at **`P_DDQ = 1.198 mW`** (`TT`, **$-31.8\%$** power vs nominal), with worst-case transistor saturation margin **`+118.8 mV`** (`SS`, all 32 FETs $\ge 80\text{ mV}$), worst-case `1%` closed-loop unity-gain step settling of **`57.8 ns`** (`31.6 ns` at `TT`), and steady-state error **`-0.004 to -0.006 mV`**.

### One-Command Reproduction

```bash
.env-work/venv/bin/python benchmarks/compare/opamp_global_opt/run_all.py
```

Key implementation modules:
- [opamp_32t.py](file:///home/todd/Code/zym/benchmarks/compare/opamp_global_opt/opamp_32t.py) — Single clean 32-FET schematic, EKV `CornerEngine`, batched weighted adjoints, and `--verify` audit
- [bsim.py](file:///home/todd/Code/zym/benchmarks/compare/opamp_global_opt/bsim.py) — `ngspice-47` Sky130 BSIM4 oracle (`5u` NMOS / `7u` PMOS bins, full AC+Noise+OP, direct 14-FET differential Pelgrom sweep, closed-loop step)
- [optimize_opamp.py](file:///home/todd/Code/zym/benchmarks/compare/opamp_global_opt/optimize_opamp.py) — 3-stage pipeline (1,024 Sobol $\to$ 24-basin + Top-6 PVT + Local-Only $\to$ 4-iter Output Space-Mapping)
- [run_all.py](file:///home/todd/Code/zym/benchmarks/compare/opamp_global_opt/run_all.py) — End-to-end verification and sign-off driver

---

## 1. Pre-Optimization Verification Gate (`--verify`)

### 1.1 Compilation Speed & C12h 2-Template Proof

| Compiled Plan | Parameters | Compile Time | Unique EKV Templates | Budget (`< 300 ms`) |
| --- | :---: | :---: | :---: | :---: |
| `NonlinearDcPlan` (`dc_48p`) | 48 | `83.2 ms` | 2 (NMOS + PMOS) | Pass |
| `CoupledDcAcAdjointPlan` (`ac_dm_48p`) | 48 | `113.9 ms` | 2 (NMOS + PMOS) | Pass |
| `CoupledDcAcAdjointPlan` (`ac_dm_16p`) | 16 | `95.3 ms` | 2 (NMOS + PMOS) | Pass |
| `CoupledDcAcAdjointPlan` (`ac_cm1_16p`) | 16 | `95.3 ms` | 2 (NMOS + PMOS) | Pass |
| `CoupledDcAcAdjointPlan` (`ac_cm2_16p`) | 16 | `95.1 ms` | 2 (NMOS + PMOS) | Pass |
| `NoisePlan` (`noise_16p`) | 16 | `140.3 ms` | 2 (NMOS + PMOS) | Pass |
| `NoisePlan` (`noise_48p`) | 48 | `174.3 ms` | 2 (NMOS + PMOS) | Pass |

### 1.2 Cold Convergence & Nominal Zym EKV vs `ngspice-47` BSIM4 Parity

- **30 Random $\pm 40\%$ 16D Perturbations (Cold PTC)**: **`29/30 (96.7%)`** converged (`dc_plan.solve_single_checked(..., tol=1e-14)`).
- **Stage-1 Sobol Global Batch (`1,024` samples across `[LB, UB]` in 16D log-space)**: **`1,020/1,024 (99.6%)`** cold-converged in `3.77 s`.
- **Nominal Sizing `TT/FF/SS` Parity** (`w_cm1=w_cm2=60u`, symmetric Miller $R_{\text{cm}}=3\text{ k}\Omega$ + $0.5\,C_{\text{cm}}$ CMFB pole-splitting compensation):

| Corner | Engine | $o_1$ (V) | $V_{\text{outp}}$ (V) | $I_{DDQ}$ ($\mu$A) | Worst Margin (FET) | Gain (dB) | GBW (MHz) | DM PM ($^\circ$) | CMFB1 PM ($^\circ$) | CMFB2 PM ($^\circ$) | Noise ($\mu\text{V}_{\text{rms}}$) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TT` | Zym EKV | `0.8505` | `0.8986` | `922.6` | `+112.7 mV` (`M19`) | `107.34` | `55.65` | `55.7` | `73.3` | `71.7` | `22.16` |
| `TT` | BSIM4 | `0.8509` | `0.8988` | `975.7` | `+180.0 mV` (`M19`) | `107.26` | `53.81` | `56.3` | `72.8` | `74.7` | `29.14` |
| `FF` | Zym EKV | `0.8504` | `0.8988` | `1093.5` | `+132.6 mV` (`M19`) | `112.81` | `60.93` | `59.1` | `72.5` | `72.9` | `26.06` |
| `FF` | BSIM4 | `0.8509` | `0.8983` | `1177.1` | `+202.9 mV` (`M19`) | `105.20` | `59.17` | `61.1` | `74.2` | `78.5` | `28.35` |
| `SS` | Zym EKV | `0.8504` | `0.8992` | `787.8` | `+88.2 mV` (`M19`) | `113.41` | `51.74` | `52.1` | `79.2` | `75.3` | `20.85` |
| `SS` | BSIM4 | `0.8508` | `0.8993` | `806.7` | `+157.1 mV` (`M19`) | `108.84` | `48.48` | `51.0` | `72.0` | `70.8` | `29.97` |

### 1.3 Central-FD Adjoint Gradcheck (`< 1e-6` Relative Gate)

Following commit `92d7b30` (including extrinsic `cbd`/`cbs` junction charges in `TemplatedHess` + `HessProgram::compile_with_templated` and tightening internal VJP DC tolerances), every metric clears `< 1e-6` relative error across all active probe parameters (`norm_sens >= 5e-4`):

| Metric | Max Rel Error vs Central FD | Worst Parameter | Active Params Checked | Gate (`< 1e-6`) |
| --- | :---: | :---: | :---: | :---: |
| DM DC Gain (dB) | `6.21e-07` | `w_in` | 4 | Pass |
| DM GBW (Hz) | `5.41e-08` | `w_tail` | 8 | Pass |
| DM Phase Margin ($^\circ$) | `2.79e-08` | `w_tail` | 8 | Pass |
| CMFB1 Phase Margin ($^\circ$) | `1.24e-07` | `w_in` | 8 | Pass |
| CMFB2 Phase Margin ($^\circ$) | `2.44e-07` | `w_cm1` | 8 | Pass |
| Integrated Input Noise ($1\text{ Hz}\text{..}1\text{ MHz}$) | `3.25e-08` | `i_ref` | 3 | Pass |
| Pelgrom $3\sigma_{V_{os}}$ | `3.75e-08` | `i_ref` | 3 | Pass |
| Quiescent Current $I_{DDQ}$ | `3.83e-07` | `w_in` | 4 | Pass |
| 1-Pass 32-FET $dV_{\text{out}}/ddv_{t,i}$ (`gmin=0`) | `5.57e-07` | — (CM leak `9.97e-18`) | 14 diff + 18 CM FETs | Pass |

---

## 2. Three-Stage Pipeline Performance & BSIM4 Speedup

### 2.1 Stage-by-Stage Wall-Clock Breakdown

| Pipeline Phase | Workload | Wall Time (s) | Notes |
| --- | --- | :---: | --- |
| **Stage 1: Sobol Global Seeding** | 1,024 Sobol samples on `TT` | **`16.68 s`** | DC `3.77 s` (`1,020/1,024`), Noise `3.48 s`, 32-FET VJP `3.62 s`, AC+margins `5.18 s`; 24 basins (`min u-dist = 0.863`) |
| **Stage 2a: 24-Basin TT Adjoint** | 24 basins $\times$ $\le 60$ L-BFGS-B iters (`2,862` evals) | **`198.09 s`** | 6 workers; `22/24` hard-feasible, `12/24` headroom-feasible; best `TT P_DDQ = 1.240 mW` |
| **Stage 2b: Top-6 PVT SmoothMax** | 6 basins $\times$ $\le 40$ L-BFGS-B iters on `TT/FF/SS` (`629` PVT evals) | **`159.37 s`** | 6 workers; winner Basin #8 (`TT P_DDQ = 0.881 mW` EKV) |
| *Local-Only Baseline* | Nominal $\to$ 60 `TT` + 40 `TT/FF/SS` PVT iters | *`192.32 s`* | *Comparison baseline (`0.907 mW` EKV, fails BSIM4)* |
| **Stage 3: 4-Iter Output Space-Mapping** | 6 full `TT/FF/SS` BSIM4 checks + `273` EKV TR evals + 3-corner step | **`328.34 s`** | BSIM4 OSM+signoff `67.19 s`, EKV TR re-opt `254.45 s`, step transient `6.69 s` |
| **Total End-to-End `run_all.py`** | Audit + Nominal + Global + Local + OSM + Sign-Off | **`~985 s`** | `run_pipeline()` alone: `928.7 s` (`374.1 s` for Stage 1+2 Global Search) |

### 2.2 Output Space-Mapping Convergence Trajectory (`ngspice-47` Sky130 BSIM4)

| OSM Iter | Trust Radius ($\Delta u$) | BSIM4 `TT` $P_{DDQ}$ (mW) | Worst Spec Violation (`max_v`, Corner) | BSIM4 `SS` GBW (MHz) | BSIM4 `FF` DM PM ($^\circ$) | BSIM4 `SS` $3\sigma_{V_{os}}$ (mV) | BSIM4 Status |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (Snapped S2 Winner) | `0.22` | `0.883` | `+1.228` (`ff`) | `45.57` | `47.7` | `2.54` | Infeasible |
| `1` | `0.14` | `1.317` | `-0.160` (`ss`) | `69.50` | `62.1` | `2.92` | **Feasible** |
| `2` | `0.08` | `0.996` | `+0.515` (`ss`) | `44.85` | `64.6` | `2.54` | Infeasible (rejected) |
| `3` | `0.05` | `1.256` | `-0.271` (`ff`) | `61.16` | `62.7` | `2.79` | **Feasible** |
| **`4` (Final Winner)** | — | **`1.198`** | **`-0.029`** (`ff`) | **`62.74`** | **`60.3`** | **`2.87`** | **Feasible (Signed-Off)** |

### 2.3 Fair Speedup vs BSIM4-Only Global Optimization

Measured average single-corner `ngspice-47` Sky130 BSIM4 full evaluation (`eval_bsim_full`: `.op` + DM AC + Noise + CMFB1 AC + CMFB2 AC) is **`6.622 s`** (excluding the extra `~6.3 s` direct BSIM4 Pelgrom sweep). Performing the exact same Stage 1 + Stage 2 global search (`1,024` Sobol points at $1\times$ plus `2,862` TT L-BFGS-B evals and `3 * 629 = 1,887` PVT corner evals at $17\times$ for 16D forward finite-difference gradients) in BSIM4 alone would require:

$$\text{Equivalent BSIM4 Evals} = 1{,}024 + 17 \times (2{,}862 + 1{,}887) = 81{,}757\ \text{evals}$$

- **Equivalent Sequential BSIM4-Only Time**: $81{,}757 \times 6.622\text{ s} = \mathbf{541{,}397\text{ s}}$ (**`150.4 hours`** / **`6.27 days`**; or **`25.1 hours`** even if scaled linearly across 6 parallel processes, with worse noise/FD step sensitivity).
- **Zym Stage 1 + 2 Global Search Wall Time**: **`374.1 s`** (**`6.24 min`**), giving a **`1,447x` total compute speedup** (**`~241x` wall-clock speedup on 6 cores**) — and **`583x` total speedup** even against the entire `928.7 s` end-to-end pipeline including `ngspice-47` sign-off and transient step verification.

---

## 3. Spec Scorecard: Nominal vs Local-Only vs Global-Search vs BSIM4 Sign-Off

Hard targets across `TT / FF / SS`: Gain $\ge 80\text{ dB}$, GBW $\ge 50\text{ MHz}$, DM/CMFB1/CMFB2 PM $\ge 60^\circ$, Noise $\le 50\ \mu\text{V}_{\text{rms}}$, $3\sigma_{V_{os}} \le 3.0\text{ mV}$, All-32-FET Margin $\ge 80\text{ mV}$, minimize $P_{DDQ}$.

| Design Stage (Engine) | Corner | $P_{DDQ}$ (mW) | Gain (dB) | GBW (MHz) | DM PM ($^\circ$) | CMFB1 PM ($^\circ$) | CMFB2 PM ($^\circ$) | Noise ($\mu\text{V}_{\text{rms}}$) | $3\sigma_{V_{os}}$ (mV) | Min Margin (mV) | Pass All 8? |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal** (BSIM4) | `TT` | `1.756` | `107.26` | `53.81` | **`56.3`** | `72.8` | `74.7` | `29.14` | **`4.59`** | `+180.0` | No |
| **Nominal** (BSIM4) | `FF` | `2.119` | `105.20` | `59.17` | `61.1` | `74.2` | `78.5` | `28.35` | **`4.60`** | `+202.9` | No |
| **Nominal** (BSIM4) | `SS` | `1.452` | `108.84` | **`48.48`** | **`51.0`** | `72.0` | `70.8` | `29.97` | **`4.65`** | `+157.1` | No |
| **Local-Only** (Zym EKV) | `TT` | `0.907` | `111.15` | `62.69` | `71.6` | `104.6` | `101.7` | `20.44` | `2.37` | `+131.2` | Yes (EKV) |
| **Local-Only** (Zym EKV) | `FF` | `1.039` | `116.28` | `75.33` | `65.6` | `105.2` | `104.1` | `24.26` | `2.34` | `+144.5` | Yes (EKV) |
| **Local-Only** (Zym EKV) | `SS` | `0.806` | `118.88` | `54.08` | `77.0` | `105.5` | `100.6` | `18.86` | `2.37` | `+106.6` | Yes (EKV) |
| **Local-Only** (BSIM4) | `TT` | `0.931` | `111.20` | `57.12` | **`53.0`** | `97.5` | `101.3` | `18.30` | `2.42` | `+192.4` | No |
| **Local-Only** (BSIM4) | `FF` | `1.078` | `108.86` | `67.93` | **`47.1`** | `98.2` | `104.5` | `17.78` | `2.41` | `+214.6` | No |
| **Local-Only** (BSIM4) | `SS` | `0.807` | `113.14` | **`46.71`** | **`59.7`** | `97.7` | `98.0` | `18.88` | `2.48` | `+170.1` | No |
| **Global PVT Winner** (Zym EKV) | `TT` | `0.881` | `111.69` | `62.50` | `68.2` | `96.4` | `85.8` | `17.54` | `2.35` | `+119.3` | Yes (EKV) |
| **Global PVT Winner** (Zym EKV) | `FF` | `1.020` | `117.18` | `74.54` | `63.3` | `96.9` | `88.1` | `20.69` | `2.31` | `+137.3` | Yes (EKV) |
| **Global PVT Winner** (Zym EKV) | `SS` | `0.774` | `118.79` | `54.05` | `72.9` | `97.9` | `86.6` | `16.19` | `2.36` | `+94.6` | Yes (EKV) |
| **OSM Signed-Off** (**BSIM4**) | **`TT`** | **`1.198`** | **`110.98`** | **`78.51`** | **`66.2`** | **`94.0`** | **`94.5`** | **`18.83`** | **`2.79`** | **`+141.3`** | **YES** |
| **OSM Signed-Off** (**BSIM4**) | **`FF`** | **`1.416`** | **`108.78`** | **`95.15`** | **`60.3`** | **`94.8`** | **`97.3`** | **`18.29`** | **`2.78`** | **`+163.8`** | **YES** |
| **OSM Signed-Off** (**BSIM4**) | **`SS`** | **`1.015`** | **`112.76`** | **`62.74`** | **`72.8`** | **`94.0`** | **`91.3`** | **`19.43`** | **`2.87`** | **`+118.8`** | **YES** |

### 3.1 Closed-Loop Unity-Gain BSIM4 Transient Step Settling ($\pm 100\text{ mV}$, $C_L = 5\text{ pF}$/side)

| Corner | DC $V_{\text{outp}} / V_{\text{outn}}$ (V) | DC $o_1$ (V) | Worst 1% Settling Time (ns) | Worst 0.1% Settling Time (ns) | Worst Overshoot (%) | +100 mV Final Err (mV) | -100 mV Final Err (mV) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TT` | `0.8963` | `0.8501` | `31.61` | `102.21` | `8.99` | `+0.0056` | `-0.0057` |
| `FF` | `0.8960` | `0.8501` | `35.41` | `90.01` | `7.64` | `+0.0042` | `-0.0044` |
| `SS` | `0.8970` | `0.8501` | `57.81` | `109.01` | `10.62` | `+0.0054` | `-0.0051` |

---

## 4. Final BSIM4-Signed-Off 32-FET Device & Passive Table

### 4.1 Passive & Bias Values

- $I_{\text{ref}} = 20.179\ \mu\text{A}$
- $R_{cn} = 24.780\text{ k}\Omega$, $R_{cp} = 18.703\text{ k}\Omega$
- $C_c = 3.653\text{ pF}$, $R_c = 5.398\text{ k}\Omega$
- $C_{cm} = 9.865\text{ pF}$ ($0.5\,C_{cm} = 4.932\text{ pF}$ per differential branch, $R_{cm} = 3.000\text{ k}\Omega$)
- $C_L = 5.000\text{ pF}$/side, $V_{DD} = 1.80\text{ V}$, $V_{\text{cm}} = V_{\text{ref2}} = 0.90\text{ V}$, $V_{\text{ref1}} = 0.85\text{ V}$

### 4.2 Complete 32-Transistor Sky130 `01v8` Sizing & PVT Margin Table

All 32 devices use $L = 0.50\ \mu\text{m}$ in exact integer parallel multiplicities $m$ of Sky130 analog bins ($W_{\text{bin}} = 5\ \mu\text{m}$ for `nfet_01v8`, $W_{\text{bin}} = 7\ \mu\text{m}$ for `pfet_01v8`):

| Inst | Block | Device | Nodes (`D / G / S / B`) | Bin ($W_{\text{bin}} \times m$) | Total $W$ ($\mu$m) | BSIM4 `TT` $|I_D|$ ($\mu$A) | `TT` Margin (mV) | `FF` Margin (mV) | `SS` Margin (mV) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1` | A: Input Pair | `nfet_01v8` | `foldp / inp / tail / gnd` | `5u x 72` | `360` | `47.2` | `+1172.2` | `+1146.0` | `+1197.4` |
| `M2` | A: Input Pair | `nfet_01v8` | `foldn / inn / tail / gnd` | `5u x 72` | `360` | `47.2` | `+1172.2` | `+1146.0` | `+1197.4` |
| `M3` | A: Tail | `nfet_01v8` | `tail / vbn / gnd / gnd` | `5u x 80` | `400` | `94.5` | `+240.1` | `+262.5` | `+217.8` |
| `M4` | B: Folded PMOS | `pfet_01v8` | `foldp / vcmfb1 / vdd / vdd` | `7u x 23` | `161` | `59.4` | `+199.9` | `+206.4` | `+194.0` |
| `M5` | B: Folded PMOS | `pfet_01v8` | `foldn / vcmfb1 / vdd / vdd` | `7u x 23` | `161` | `59.4` | `+199.9` | `+206.4` | `+194.0` |
| `M6` | B: PMOS Casc | `pfet_01v8` | `o1 / vcascp / foldp / vdd` | `7u x 4` | `28` | `12.1` | `+568.5` | `+566.9` | `+569.4` |
| `M7` | B: PMOS Casc | `pfet_01v8` | `o2 / vcascp / foldn / vdd` | `7u x 4` | `28` | `12.1` | `+568.5` | `+566.9` | `+569.4` |
| `M8` | B: NMOS Casc | `nfet_01v8` | `o1 / vcascn / n1 / gnd` | `5u x 5` | `25` | `12.1` | `+397.9` | `+395.8` | `+399.9` |
| `M9` | B: NMOS Casc | `nfet_01v8` | `o2 / vcascn / n2 / gnd` | `5u x 5` | `25` | `12.1` | `+397.9` | `+395.8` | `+399.9` |
| `M10` | B: NMOS Sink | `nfet_01v8` | `n1 / vbn / gnd / gnd` | `5u x 10` | `50` | `12.1` | `+338.8` | `+342.2` | `+335.3` |
| `M11` | B: NMOS Sink | `nfet_01v8` | `n2 / vbn / gnd / gnd` | `5u x 10` | `50` | `12.1` | `+338.8` | `+342.2` | `+335.3` |
| `M12` | C: Stage-2 CS | `nfet_01v8` | `outp / o1 / gnd / gnd` | `5u x 3` | `15` | `211.0` | `+704.2` | `+690.8` | `+718.1` |
| `M13` | C: Stage-2 CS | `nfet_01v8` | `outn / o2 / gnd / gnd` | `5u x 3` | `15` | `211.0` | `+704.2` | `+690.8` | `+718.1` |
| `M14` | C: Stage-2 Load | `pfet_01v8` | `outp / vcmfb2 / vdd / vdd` | `7u x 5` | `35` | `211.0` | `+634.0` | `+614.0` | `+655.5` |
| `M15` | C: Stage-2 Load | `pfet_01v8` | `outn / vcmfb2 / vdd / vdd` | `7u x 5` | `35` | `211.0` | `+634.0` | `+614.0` | `+655.5` |
| `M16` | D1: CMFB1 Sense | `nfet_01v8` | `cm1_d / o1 / tail_cm1 / gnd` | `5u x 3` | `15` | `8.0` | `+531.0` | `+536.8` | `+520.7` |
| `M17` | D1: CMFB1 Sense | `nfet_01v8` | `cm1_d / o2 / tail_cm1 / gnd` | `5u x 3` | `15` | `8.0` | `+531.0` | `+536.8` | `+520.7` |
| `M18` | D1: CMFB1 Ref | `nfet_01v8` | `vcmfb1 / vref1 / tail_cm1 / gnd` | `5u x 6` | `30` | `16.0` | `+538.8` | `+544.4` | `+528.1` |
| `M19` | D1: CMFB1 Tail | `nfet_01v8` | `tail_cm1 / vbn / gnd / gnd` | `5u x 28` | `140` | `32.0` | **`+141.3`** | **`+163.8`** | **`+118.8`** |
| `M20` | D1: CMFB1 Diode | `pfet_01v8` | `cm1_d / cm1_d / vdd / vdd` | `7u x 5` | `35` | `16.0` | `+921.1` | `+896.4` | `+949.9` |
| `M21` | D1: CMFB1 Mir | `pfet_01v8` | `vcmfb1 / cm1_d / vdd / vdd` | `7u x 5` | `35` | `16.0` | `+913.3` | `+888.9` | `+942.5` |
| `M22` | D2: CMFB2 Sense | `nfet_01v8` | `cm2_d / outp / tail_cm2 / gnd` | `5u x 2` | `10` | `8.0` | `+502.2` | `+508.7` | `+491.3` |
| `M23` | D2: CMFB2 Sense | `nfet_01v8` | `cm2_d / outn / tail_cm2 / gnd` | `5u x 2` | `10` | `8.0` | `+502.2` | `+508.7` | `+491.3` |
| `M24` | D2: CMFB2 Ref | `nfet_01v8` | `vcmfb2 / vref2 / tail_cm2 / gnd` | `5u x 4` | `20` | `16.3` | `+253.2` | `+228.6` | `+278.0` |
| `M25` | D2: CMFB2 Tail | `nfet_01v8` | `tail_cm2 / vbn / gnd / gnd` | `5u x 28` | `140` | `32.3` | `+163.2` | `+185.7` | `+140.7` |
| `M26` | D2: CMFB2 Diode | `pfet_01v8` | `cm2_d / cm2_d / vdd / vdd` | `7u x 5` | `35` | `15.9` | `+921.0` | `+896.2` | `+949.9` |
| `M27` | D2: CMFB2 Mir | `pfet_01v8` | `vcmfb2 / cm2_d / vdd / vdd` | `7u x 5` | `35` | `16.3` | `+1168.3` | `+1174.3` | `+1161.8` |
| `M28` | E: Bias Diode | `nfet_01v8` | `vbn / vbn / gnd / gnd` | `5u x 16` | `80` | `20.2` | `+530.0` | `+506.2` | `+553.9` |
| `M29` | E: Bias Mirror | `nfet_01v8` | `vbp / vbn / gnd / gnd` | `5u x 16` | `80` | `21.0` | `+738.3` | `+765.4` | `+706.6` |
| `M30` | E: PMOS Diode | `pfet_01v8` | `vbp / vbp / vdd / vdd` | `7u x 7` | `49` | `21.0` | `+918.9` | `+894.3` | `+947.9` |
| `M31` | E: PMOS Aux | `pfet_01v8` | `vbp_aux / vbp_aux / vdd / vdd` | `7u x 7` | `49` | `19.5` | `+916.6` | `+891.8` | `+945.9` |
| `M32` | E: Casc Mirror | `nfet_01v8` | `vcascp / vbn / gnd / gnd` | `5u x 16` | `80` | `19.5` | `+377.3` | `+401.5` | `+348.4` |
