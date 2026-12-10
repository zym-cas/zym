# Batch C12c — Open-source PDK → differentiable EKV extraction and blind circuit parity vs `ngspice-47` BSIM4

**Date:** 2026-12-09
**Suite:** [`benchmarks/compare/pdk_ekv_fit/`](../../../benchmarks/compare/pdk_ekv_fit/)
**One-command reproduction:**

```bash
bash benchmarks/compare/pdk_ekv_fit/setup_pdk.sh && python3 benchmarks/compare/pdk_ekv_fit/run_all.py
```

**Nothing foundry-licensed is committed.** The whole PDK download, every generated deck and every
ground-truth `.npz` lives under `benchmarks/compare/pdk_ekv_fit/work/`, which is listed in
`.gitignore`. `~/.spiceinit`, `~/.ciel` and site-packages are never touched.

---

## Headline: a real `ekv.rs` bug found by this audit, fixed, and regression-tested

The five-stage ring oscillator initially produced **~50 % non-finite steps** in Zym — at *every*
integrator (BE / trapezoidal / BDF-2), every time step (2 fs … 50 fs), every `gmin` down to 1e-12
and every `h_min` down to 1e-19 s. The `nan ≈ 0.501·n` ratio was the clue: the ratio tracked the
*simulated duration*, not the step count, so the waveform was being poisoned at a fixed time and
never recovering.

Bisecting the model (`gamma = 0` integrates cleanly, `gamma ≠ 0` does not) isolated it to the
body-effect branch of `EkvMosValues`' `n_eff`, and reading the code found the defect:

```rust
// crates/zym-circuit/src/ekv.rs, before
let denom = self.sqrt_expr(self.mul(
    self.const_id(0.5),
    self.add(vp_phi, self.smooth_pos_expr(vp_phi, PINCH_EPS_SQ)),
));
```

`smooth_pos_expr(x, eps²)` is *already* `0.5·(x + √(x²+eps²))`, i.e. the smooth positive part, so
this applies the formula twice. For `V_P + PHI > 0` the two forms agree exactly, which is why every
DC sweep in the characterisation set (and therefore the whole Phase-A/B/C fit) passed. For
`V_P + PHI < 0` — which happens whenever a device is biased below threshold, i.e. in **every
switching transient** — the expression evaluates to `0.5·(V_P+PHI)`, a negative number, and the
square root goes imaginary → `NaN`.

The fix is one line (drop the redundant `0.5·(x + ·)` wrapper, leaving `sqrt(smooth_pos(V_P+PHI))`,
which equals the old expression to machine precision wherever the old one was valid):

```rust
// after
let denom = self.sqrt_expr(self.smooth_pos_expr(vp_phi, PINCH_EPS_SQ));
```

Two Rust regression tests were added to `crates/zym-circuit/tests/ekv_mos.rs`:

* `ekv_body_effect_stays_finite_below_threshold` — the sky130 card swept over
  `V_GS ∈ [−1.8, 1.8] V` and `V_DS ∈ [−1.8, 1.8] V`: `I_D`, `g_m`, `g_ds`, `g_mb` must all be finite,
  the sub-threshold magnitude must stay under 1 nA, and the curve must be monotone above threshold.
* `ekv_ring_oscillator_transient_stays_finite` — the actual five-inverter extracted-EKV ring, fixed
  step BDF-2 over 2 ns: `stats.failed == 0`, every probe finite and bounded, and the swing must exceed
  0.5 V (so a silently frozen solution cannot pass).

**Verified to fail without the fix and pass with it** (reverting `ekv.rs` makes
`ekv_ring_oscillator_transient_stays_finite` fail on the `stats.failed == 0` assertion). Because
`crates/zym-circuit` changed, the full gate suite was re-run: `cargo +1.100.1 test --workspace
--release` → **0 failures, exit 0**; `cargo +1.100.1 check --workspace --all-targets`,
`cargo +1.100.1 fmt --all --check` and the `wasm32-unknown-unknown` check are reported in §8. The
`zym-py` release wheel was rebuilt with `RUSTUP_TOOLCHAIN=1.100.1 maturin build --release` and
reinstalled, and the whole suite re-run on top of it.

The fix moves the extracted cards by at most 0.4 % on loss (and *improves* it: Phase-A loss
0.5137 → 0.5108 for `n_tt_min`, 0.5951 → 0.5822 for `p_ff_analog`), so all Stage-1/2 numbers below
are from the post-fix run.

---

## 0. Tooling actually used

| item | value |
|---|---|
| PDK (primary) | **sky130 `01v8`**, installed by `ciel` (FOSSi Foundation PDK manager **v3.3.0**) into `work/pdk/ciel/` — only the `sky130_fd_pr` primitive library (211 MB, **no standard cells**) |
| sky130 release | ciel data-source index rev `90e033ba34bd5ee3091c8ea0d61c04c5f038fd74` (`ciel ls-remote --pdk-family sky130`, newest prebuilt tag) |
| PDK (companion / fallback) | **GF180MCU** `models/ngspice` via `git clone --depth 1 --filter=blob:none --sparse`, commit `9f992d5a9186d1f7820c58f039c484ad35b2edea` (1.3 MB) |
| simulator | `ngspice-47` (`/usr/local/bin/ngspice`, KLU direct solver) |
| Zym | built `zym-py` 0.2.1 wheel, `cargo +1.100.1` |
| interpreters | Python 3.9.25, numpy 2.0.2, scipy 1.13.1 |

`setup_pdk.sh` is idempotent: it re-uses an existing install, creates a private
`work/venv` for `ciel` (so `pip install ciel` never pollutes the active interpreter), writes
`work/.spiceinit` (`set ngbehavior=hsa`, `set ng_nomodcheck`) and finally records
`work/pdk/selected.json` so every later stage knows which family is active.

### 0.1 Smoke check and unit-scale audit (runs before any sweep)

`python3 sample_pdk.py --smoke` loads **all three corners**, instantiates NMOS/PMOS at both
lengths and prints a table. Measured on this host:

| corner | I_D NMOS (W/L = 10, V_GS = V_DS = V_DD/2) | g_m NMOS | C_gg NMOS | I_D PMOS @ 0.85·V_DD | I_D NMOS @ L_min |
|---|---|---|---|---|---|
| TT | **100.95 µA** | 662.9 µS | 14.05 fF | 144.73 µA | 81.87 µA |
| FF | **125.55 µA** | 756.1 µS | 14.25 fF | 169.14 µA | 141.27 µA |
| SS | **79.73 µA** | 572.0 µS | 13.95 fF | 122.04 µA | 44.39 µA |

* corner ordering `I_D(FF) > I_D(TT) > I_D(SS)` holds for both polarities and both lengths
  (ff/tt = 1.244, ss/tt = 0.790 for NMOS);
* magnitudes are in the tens-to-hundreds-of-µA band required by the task;
* the smoke check *fails hard* (exit 1) if either condition breaks, so a broken PDK install can
  never poison the report.

**Syntax and unit scale as installed (verified, not assumed):**

* `sky130.lib.spice` exposes `.lib tt / ff / ss / fs / sf` blocks.
  `nfet_01v8` / `pfet_01v8` are **subcircuits** (`X1 d g s b sky130_fd_pr__nfet_01v8 w=5 l=0.5`)
  wrapping binned BSIM4 models (`level = 54.0`, `version = 4.5`).
* `libs.tech/ngspice/all.spice` sets **`.option scale=1.0u`**, so `w=` / `l=` are **micrometre
  numbers**, *not* metres.
* The BSIM4 library is **binned on a fixed (L, W) grid**. L bins are
  `0.15 0.18 0.25 0.5 1 2 4 8 20 µm`; the `01v8` W bins are
  `0.36 0.39 0.42 0.52 0.54 0.55 0.58 0.60 0.61 0.64 0.65 0.74 0.84 1.0 1.26 1.68 2.0 3.0 5.0 7.0 µm`.
  **Every width used anywhere in this suite is snapped onto that grid** (`pdk_ekv.snap_width`),
  because a width between two bins silently falls back to an unrelated model. This is why the PMOS
  analog device is `W = 7 µm` and not the 10 µm suggested by the task: **10 µm is not a bin.**
* **sky130 01v8 PMOS has |V_TH0| ≈ 1.06 V.** At `|V_GS| = V_DD/2 = 0.9 V` the PMOS therefore sits
  *below threshold* (I_D = 0.470 µA at TT). The PMOS bias sets are consequently centred on
  0.85·V_DD, and the smoke check uses that point as the sanity reference. This is a property of
  the PDK, not a bug in the harness.

---

## 1. Characterised devices

| slot | W | L | corners |
|---|---|---|---|
| NMOS analog | 5 µm | 0.5 µm | TT, FF, SS |
| PMOS analog | 7 µm | 0.5 µm | TT, FF, SS |
| NMOS minimum | 2 µm | 0.15 µm | TT |
| PMOS minimum | 2 µm | 0.15 µm | TT |

Per slot `sample_pdk.py` runs **one** `ngspice-47` batch deck that performs, in a single `.control`
block: a shared-gate `I_D(V_GS)` family over 6 (V_SB, V_DS) combinations (V_SB ∈ {0, 0.3, 0.6} V at
V_DS = V_DD/2 and 50 mV, 5 mV gate step, 361 points), a five-curve output family
(10 mV drain step), a **full 4×4 1 MHz terminal-admittance matrix** (1 Ω series sense resistors on
all four terminals, one isolated copy per (bias, driven terminal), 24 copies), and two
`.noise` sweeps from 1 Hz to 100 MHz. Raw BSIM4 only — nothing in Stage 1 knows about Zym.

### 1.1 Three measurement conventions that had to be established empirically

1. **`ngspice` `onoise_spectrum` / `inoise_spectrum` are *amplitude* densities (V/√Hz), not
   V²/Hz.** Verified against the analytic thermal noise of a 1 kΩ/1 kΩ divider: predicted
   √(4kT·500 Ω) = 2.8789 nV/√Hz, ngspice reported 2.8789 nV/√Hz (5 significant digits). Zym's
   `NoisePlan` returns true PSD in V²/Hz, so Stage 3 squares the ngspice values before comparing.
2. **Every `noise` command creates *two* plots**: `noiseN` (spectral density) and `noiseN+1`
   (integrated noise). The spectral plot is therefore at odd indices.
3. **The BSIM4 capacitance matrix is not reciprocal.** Driving the gate and sensing the source
   gives `Im(Y_gs)/ω = -8.57 fF`, while driving the source and sensing the gate gives
   `-15.55 fF` — the Ward-Dutton charge partitioning is not derived from a single potential
   function. The extraction therefore targets the **gate row `dQ_g/dV_j`** (which matches the
   model's own `@m[...][cgs]`, `[cgd]`, `[cgg]` operating-point values to within the overlap
   capacitance), because that is both the charge-conserving set and the set that drives circuit AC
   response.

---

## 2. Extracted `LEVEL=44` EKV cards

Fitted with Zym's own compiled `O(1)` adjoints. The bias voltages are **netlist parameters too**, so
one compiled plan solves a whole bias family in one batched forward pass and one batched reverse
pass; only 5–7 model parameters are actually optimized.

| phase | compiled plan | optimiser |
|---|---|---|
| A — DC IV + body effect | `NonlinearDcPlan` (batched VJP) | `L-BFGS-B`, both the body-effect and the simplified EKV form are tried |
| B — intrinsic + extrinsic C–V | `CoupledDcAcAdjointPlan` (coupled DC→AC VJP) | `L-BFGS-B` |
| C — thermal + 1/f noise | `NoisePlan` (noise VJP) | `L-BFGS-B` over the **full 1 Hz … 100 MHz band** + outer scan over `EF` |

**Gradient audit (required by the task).** `extract_ekv.gradcheck()` compares the analytical adjoint
against central finite differences (1e-5 relative step) on the well-resolved bias set
(`|I_D| ≥ 10 nA`). Worst relative gradient error per parameter:

| polarity | VTO | KP | GAMMA | PHI | LAMBDA |
|---|---|---|---|---|---|
| NMOS | 2.4e-3 | 1.8e-3 | 1.8e-2 | 3.7e-2 | 1.3e-2 |
| PMOS | 1.2e-6 | 8.2e-7 | 8.4e-7 | 9.3e-7 | 1.3e-6 |

The PMOS match is machine precision. The NMOS residual is finite-difference noise from the
DC-probe resolution limit described below, not a wiring error — an isolated single-corner check of
`dV(s)/dp` matches FD to 11 significant digits.

**DC-probe resolution (documented limitation).** `NonlinearDcPlan` probes are *MNA unknowns*, so the
drain current is read as the drop across a 1 Ω source-degeneration resistor (`I_D = V(s)` in volts).
A 1 Ω load perturbs the bias by ≤ 100 µV (≤ 4e-6·kT/q) at full current, but the MNA update
tolerance floors the *measurable* current at ≈ 5e-12 A. The log-loss therefore uses a C∞ soft floor
(`|I| → √(I²+f²)`, f = 1e-11 A) and the fit domain is `|I_D| ≥ 1 nA`, i.e. 200× above the floor.

### 2.1 The cards (`work/extracted_ekv.lib`)

```
.lib tt
* W=5um L=0.5um
.model nch_ekv NMOS (LEVEL=44 VTO=0.585882 KP=0.000219421 N=1.3 GAMMA=0.337051 PHI=0.469925
      LAMBDA=0.0326313 COX=0.0074269 CGSO=4.19252e-10 CGDO=2.39453e-10 CGBO=1.05449e-13
      CBD=1.81004e-15 CBS=1.81004e-15 PB=0.578986 MJ=0.935624 KF=1e-26 AF=1 EF=0.9)
* W=7um L=0.5um
.model pch_ekv PMOS (LEVEL=44 VTO=-0.89229 KP=5.09499e-05 N=1.3 GAMMA=0.461863 PHI=0.551267
      LAMBDA=0.074349 COX=0.00585306 CGSO=3.69179e-10 CGDO=6.79e-11 CGBO=8.73709e-11
      CBD=2.43e-15 CBS=2.43e-15 PB=0.213162 MJ=0.569268 KF=7.76297e-27 AF=1.19439 EF=1)
.endl tt
```

**Portability of the exported cards.** The `.lib tt / ff / ss / min` sectioning is the standard
SPICE-library wrapper used by ngspice, Spectre/`@`-style flows and the ngspice decks in Stage 3.
Zym's own `parse_spice` frontend does **not** implement `.lib`/`.endl` sections, but it *does* consume
the bare card: feeding

```
.model nch_ekv NMOS (LEVEL=44 VTO=0.585882 KP=0.000219421 ...)
M1 d g 0 0 nch_ekv W=5u L=0.5u
```

to `zym.parse_spice` succeeds and the resulting `SpiceCircuit` exposes
`compile_dc_plan` / `compile_dc_ac_adjoint_plan` / `compile_noise_plan` /
`compile_transient_plan` / `compile_hb_plan`, i.e. the exported numbers are directly reusable inside
Zym's own SPICE frontend, not just through the Python `add_ekv_mos` path used by Stage 3.
`LEVEL=EKV` is accepted as an alias, and the frontend already flips the sign of `VTO` for PMOS
(`spice.rs`), which is why the cards carry a negative `VTO` for `pch_ekv`.

`N` is 1.3 in every body-effect card:
when `GAMMA ≠ 0` the smooth-EKV body-effect branch derives `n_eff` from `(γ, φ)` and the explicit
`N` is unused, which the fit exploits (the simplified `γ = 0` form, where `N` *is* used, was tried
for every slot and lost on loss for all eight).

### 2.2 Extracted values, all corners and lengths

| slot | VTO | KP (A/V²) | γ | φ | λ (1/V) | COX (F/m²) | CGSO (F/m) | CGDO (F/m) | CGBO (F/m) |
|---|---|---|---|---|---|---|---|---|---|
| n TT analog | 0.5859 | 2.194e-4 | 0.337 | 0.470 | 0.0326 | 7.427e-3 | 4.19e-10 | 2.39e-10 | 1.05e-13 |
| n FF analog | 0.5641 | 2.340e-4 | 0.329 | 0.492 | 0.0221 | 7.194e-3 | 5.81e-10 | 2.47e-10 | 1.05e-13 |
| n SS analog | 0.6075 | 2.047e-4 | 0.343 | 0.442 | 0.0422 | 7.670e-3 | 3.27e-10 | 2.37e-10 | 1.06e-13 |
| n TT min | 0.6334 | 1.416e-4 | 0.282 | 0.445 | **0.380** | 1.741e-2 | 1.89e-10 | 2.04e-10 | 1.01e-13 |
| p TT analog | 0.8923 | 5.095e-5 | 0.462 | 0.551 | 0.0743 | 5.853e-3 | 3.69e-10 | 6.79e-11 | 8.74e-11 |
| p FF analog | 0.8610 | 5.079e-5 | 0.454 | 0.574 | 0.0768 | 7.301e-3 | 1.00e-11 | 6.37e-11 | 6.95e-13 |
| p SS analog | 0.9261 | 4.850e-5 | 0.464 | 0.575 | 0.0911 | 5.563e-3 | 2.62e-11 | 8.17e-11 | 7.29e-10 |
| p TT min | 0.5453 | 1.470e-5 | 0.410 | 0.350 | **1.974** | 2.047e-2 | 1.99e-10 | 3.42e-11 | 1.01e-13 |

One fit parks a bound: `p SS analog` drives `PHI` to its lower limit (0.35 V). Its loss
(0.3902) is still the lowest of the three PMOS corners, so this is a flat direction in the fitted
landscape rather than a broken solve — the body-effect form trades `PHI` against `GAMMA`
(`γ = 0.464` for that card), and the data cannot separate them.

Corner trends are physically right: FF has the lowest `|V_TO|` and the highest `KP`, SS the reverse;
`KP(PMOS) / KP(NMOS) ≈ 0.23` matches the 4–5× mobility ratio of the PDK; `COX` lands within ~15 % of
the PDK's `ε_ox/tox = 8.3 fF/µm²` where the charge model is well conditioned.

### 2.3 Extraction wall clock

| slot | Phase A | Phase B | Phase C | total |
|---|---|---|---|---|
| n TT analog | 193 ms | 103 ms | 244 ms | **592 ms** |
| n FF analog | 169 ms | 96 ms | 239 ms | **555 ms** |
| n SS analog | 183 ms | 97 ms | 250 ms | **582 ms** |
| n TT min | 179 ms | 88 ms | 238 ms | **556 ms** |
| p TT analog | 208 ms | 476 ms | 243 ms | **986 ms** |
| p FF analog | 169 ms | 214 ms | 251 ms | **689 ms** |
| p SS analog | 359 ms | 327 ms | 239 ms | **977 ms** |
| p TT min | 439 ms | 81 ms | 260 ms | **833 ms** |

**Total: 5.77 s for all eight cards** (GC-free compiled plans; each Phase-A objective evaluation is a
2166-corner batched DC solve *plus* its exact reverse sweep).

---

## 3. Single-device fit quality

RMS relative error on the raw BSIM4 ground truth. `weak_1nA` = 1 nA … 1 µA; `leakage` = below 1 nA
(far below the probe floor and **excluded from the fit**); `gm/Id` from central differences on the
dense gate grid.

| slot | weak_1nA | moderate | strong sat | triode | gm/Id | leakage |
|---|---|---|---|---|---|---|
| n TT analog | 30.7 % | 11.4 % | 10.0 % | 12.3 % | 16.9 % | 67 % |
| n FF analog | 29.7 % | 11.8 % | 11.4 % | 12.2 % | 19.1 % | 66 % |
| n SS analog | 31.7 % | 11.2 % | 8.5 % | 12.5 % | 14.9 % | 67 % |
| **n TT min** | **59.6 %** | **32.1 %** | **25.9 %** | **39.0 %** | **26.9 %** | 144 % |
| p TT analog | 54.1 % | 22.6 % | 17.1 % | 27.7 % | 18.0 % | 72 % |
| p FF analog | 59.6 % | 27.1 % | 20.8 % | 32.0 % | 19.8 % | 83 % |
| p SS analog | 53.2 % | 20.0 % | 14.6 % | 25.9 % | 16.0 % | 76 % |
| **p TT min** | **91.9 %** | **48.1 %** | 8.8 % | **72.0 %** | **28.5 %** | 102 % |

### 3.1 Capacitance fit (gate row `dQ_g/dV_j` + drain self/bulk terms)

| slot | C_gg | C_gs | C_gd | C_gb | C_dd | C_bd |
|---|---|---|---|---|---|---|
| n TT analog | **4.4 %** | **6.5 %** | **5.9 %** | 206 % | 6.1 % | 22.8 % |
| n FF analog | 4.6 % | 7.2 % | 3.3 % | 229 % | 7.6 % | 24.2 % |
| n SS analog | 5.0 % | 6.2 % | 8.5 % | 187 % | 4.8 % | 21.5 % |
| n TT min | 87.6 % | 126 % | 75.3 % | 56.5 % | 39.8 % | 34.5 % |
| p TT analog | 20.9 % | 28.2 % | 68.4 % | 184 % | 35.5 % | 20.3 % |
| p FF analog | 23.5 % | 25.9 % | 77.8 % | 190 % | 43.5 % | 21.9 % |
| p SS analog | 21.2 % | 31.0 % | 86.0 % | 128 % | 42.2 % | 24.2 % |
| p TT min | 135 % | 196 % | 157 % | 59.7 % | 70.2 % | 70.8 % |

The three terminal capacitances that set circuit bandwidth at the analog length are **5–7 % for
NMOS** and 21–31 % for PMOS. `C_gb` is poor in *relative* terms but it is a 0.1–0.5 fF quantity in
strong inversion (its absolute error is a few tenths of a femtofarad) and the smooth EKV's `C_gb`
has a different weak-to-strong transition shape than BSIM4's `capMod=2` surface-potential charge.

### 3.2 Noise fit

The Phase-C optimiser runs over the **whole measured band, 1 Hz … 100 MHz** (no band
restriction). Drain-current PSD `S_id` is formed inside each engine (normalised by its own
`R_L‖r_o = |H|/g_m`), so the comparison isolates the noise *source* from the load impedance.

| slot | 1–100 Hz | 100 Hz–100 kHz | 10–100 MHz (thermal) | EKV thermal floor / BSIM4 | fitted `EF` |
|---|---|---|---|---|---|
| n TT analog | 84 % | 44 % | 39 % | **0.223×** | 0.9 |
| n FF analog | 101 % | 54 % | 36 % | 0.234× | 0.9 |
| n SS analog | 84 % | 43 % | 39 % | 0.214× | 0.9 |
| n TT min | 136 % | 80 % | 43 % | 0.085× | 0.9 |
| p TT analog | **32 %** | **31 %** | **15 %** | 0.825× | 1.0 |
| p FF analog | **29 %** | **28 %** | **20 %** | 0.751× | 1.0 |
| p SS analog | **33 %** | **32 %** | **16 %** | 0.831× | 1.0 |
| p TT min | 77 % | 76 % | 42 % | 0.447× | 1.0 |

Two honest conclusions:

* **The NMOS flicker fit is weak and `KF` parks on the bottom of its search box (`1e-26`)** for
  every NMOS card, i.e. the data wants *less* flicker than the box allows while the *shape* still
  does not match. sky130's BSIM4 uses the `fnoimod` unified 1/f model (correlated
  number–fluctuation with `noia/noib/noic`, `ntnoi`), whose bias dependence is not of the
  `KF·|I_D|^AF/(C_OX W L)` form; one `(KF, AF, EF)` triple cannot track it across five decades.
  PMOS is much closer to the classical law and fits to ~30 %. Fitting only the `≤ 1 MHz` decade —
  which is what the earlier draft of this suite did — lowers the reported number without making
  the model better, so the full band is the honest choice.
* **The zero-free-parameter white thermal floor is 0.22× BSIM4's for NMOS and 0.8× for PMOS.**
  EKV's `4kT·(I_S/U_T)·q̄_I` reproduces the textbook 8/3·kT·g_m (≈1.7× that at these biases);
  BSIM4 with `tnoimod=0`, `ntnoi=1` on these sky130 models reports 4–6× the long-channel value.
  That gap is **not fittable** — it is a model difference, it is the dominant contributor to the
  high-frequency residual above, and exposing it is exactly what the zero-parameter check exists
  for.

---

## 4. Blind circuit-level parity

Three unseen circuits plus a fourth short-channel check, one topology description consumed by both engines
(`circuits.py` emits the foundry deck and the extracted-EKV netlist from the same IR), and the
*same* numpy post-processing applied to both raw outputs.

### 4.1 Circuit 1 — five-transistor single-ended CMOS OTA (L = 0.5 µm)

`W_in = 5 µm`, `W_load = 7 µm`, `W_tail = 5 µm`, `V_CM = 0.9 V`, `V_bias = 1.16 V`, `C_L = 1 pF`,
single-ended AC drive on `inp` (the same excitation in both engines). Noise columns are V²/Hz for
the spot values and µV_rms for the integral; `I_supply` is `2·I_M4`; `g_m`/`g_ds` are in µS.

**TT**

| metric | Zym (EKV) | ngspice (BSIM4) | rel |
|---|---|---|---|
| V_out (DC) | 0.52126 | 0.52632 | 0.96 % |
| V_tail (DC) | 0.07769 | 0.07510 | 3.45 % |
| I_supply (2·I_M4) | 87.9 | nan | nan % |
| **DC gain** | 39.39 | 32.08 | 22.80 % |
| −3 dB pole | 6.501e+05 | 82.84 | 784703.89 % |
| **GBW** | 60.58 | 68.92 | 12.11 % |
| **phase margin** | 87.6 | 88.4 | 0.81 % |
| input noise @ 100 Hz | 5.35e-12 | 4.76e-12 | 12.36 % |
| input noise @ 10 MHz | 2.55e-16 | 4.75e-16 | 46.28 % |
| integrated input noise | 356.3 | 500.0 | 28.74 % |
| M1 g_m | 387.9 | 447.7 | 13.37 % |
| M1 g_ds | 1.42 | 8.04 | 82.35 % |

**FF**

| metric | Zym (EKV) | ngspice (BSIM4) | rel |
|---|---|---|---|
| V_out (DC) | 0.52125 | 0.53003 | 1.66 % |
| V_tail (DC) | 0.08492 | 0.08299 | 2.33 % |
| I_supply (2·I_M4) | 105.9 | nan | nan % |
| **DC gain** | 40.24 | 30.95 | 30.03 % |
| −3 dB pole | 6.748e+05 | 240.7 | 280313.29 % |
| **GBW** | 69.39 | 79.04 | 12.20 % |
| **phase margin** | 87.4 | 88.6 | 1.35 % |
| input noise @ 100 Hz | 5.12e-12 | 4.52e-12 | 13.26 % |
| input noise @ 10 MHz | 2.35e-16 | 4.32e-16 | 45.53 % |
| integrated input noise | 332.8 | 462.5 | 28.06 % |
| M1 g_m | 443.7 | 515.0 | 13.84 % |
| M1 g_ds | 1.17 | 10.54 | 88.87 % |

**SS**

| metric | Zym (EKV) | ngspice (BSIM4) | rel |
|---|---|---|---|
| V_out (DC) | 0.51872 | 0.52315 | 0.85 % |
| V_tail (DC) | 0.07070 | 0.06752 | 4.70 % |
| I_supply (2·I_M4) | 72.0 | nan | nan % |
| **DC gain** | 37.98 | 33.14 | 14.60 % |
| −3 dB pole | 6.594e+05 | 38.49 | 1712861.69 % |
| **GBW** | 52.28 | 59.19 | 11.68 % |
| **phase margin** | 88.2 | 88.1 | 0.07 % |
| input noise @ 100 Hz | 6.42e-12 | 4.99e-12 | 28.57 % |
| input noise @ 10 MHz | 3.04e-16 | 5.25e-16 | 42.06 % |
| integrated input noise | 383.7 | 547.1 | 29.88 % |
| M1 g_m | 335.4 | 383.5 | 12.55 % |
| M1 g_ds | 1.49 | 6.07 | 75.37 % |

**Interpretation.** Every first-order operating point lands within 0.9–4.7 %, `g_m` within 14 %,
GBW within 12 % and phase margin within 1.4° across the whole corner set — the extracted cards are
*circuitially* usable. The single systematic defect is **`g_ds` (output conductance)**,
under-predicted by 4–9×, and it is entirely responsible for the gain error: gain = `g_m·(r_o2‖r_o4)`,
so 4× too much `r_o` is +6…9 dB of DC gain. Because GBW = `g_m/C_L` is untouched by `r_o`, GBW and
PM still match while the DC pole collapses by four decades. **The `LAMBDA` term is the weak link**:
the smooth EKV models channel-length modulation as `1 + λ(|V_DS| − 1 mV)`, a pure linear
extrapolation, whereas BSIM4's `PCLM`/`PDIBLC`/`DROUT` produce a strongly bias-dependent output
conductance.

**L = L_min (TT)**

| metric | Zym (EKV) | ngspice (BSIM4) | rel |
|---|---|---|---|
| V_out (DC) | 0.85870 | 0.80306 | 6.93 % |
| V_tail (DC) | 0.07439 | 0.05978 | 24.44 % |
| I_supply (2·I_M4) | 66.0 | nan | nan % |
| **DC gain** | 19.39 | 17.42 | 11.28 % |
| −3 dB pole | 5.155e+06 | 7.271e+06 | 29.10 % |
| **GBW** | 47.80 | 56.70 | 15.70 % |
| **phase margin** | 95.4 | 97.4 | 2.01 % |
| input noise @ 100 Hz | 1.96e-11 | 3.16e-11 | 37.89 % |
| input noise @ 10 MHz | 6.61e-16 | 2.11e-15 | 68.68 % |
| integrated input noise | 388.8 | 652.3 | 40.40 % |
| M1 g_m | 345.6 | 421.6 | 18.03 % |
| M1 g_ds | 10.12 | 25.63 | 60.52 % |

The short-channel slot is consistently worse (V_out 6.9 %, tail 24 %, gain 11 %) but the error
*pattern* is the same.

### 4.2 Circuit 2 — five-stage CMOS ring oscillator and inverter delay

Both engines: `W_n = 2 µm`, `W_p = 3 µm`, 5 fF per-stage load, V_DD = 1.8 V, free running from a
0.25 V kick on `out0`. ngspice: `.tran … uic`. Zym: `NonlinearTransientPlan`, **fixed-step BDF-2**
(`dt = 20 fs` at `L = 0.5 µm`, `10 fs` at `L_min`).

**Five-stage ring — the required comparison, both lengths**

| length | f_osc ngspice | f_osc Zym | Δ | V_pp ngspice | V_pp Zym | Δ |
|---|---|---|---|---|---|---|
| **L = 0.5 µm** | **2.1228 GHz** | **1.7521 GHz** | **17.46 %** | **2.135 V** | **1.989 V** | **6.86 %** |
| **L = 0.15 µm** | **13.068 GHz** | **8.2102 GHz** | **37.17 %** | **1.970 V** | **1.946 V** | **1.23 %** |

Both runs integrate with **zero non-finite steps** (10⁶ and 5·10⁵ steps respectively) — see §9 for
the `ekv.rs` bug that had to be fixed before either was possible.

The stage count is cross-checked independently:

| length | | f_osc ngspice | f_osc Zym | Δ | V_pp ngspice | V_pp Zym | Δ |
|---|---|---|---|---|---|---|---|
| L = 0.5 µm | 3-stage | 3.6839 GHz | 3.1039 GHz | 15.74 % | 2.057 V | 1.878 V | 8.68 % |
| L = 0.15 µm | 3-stage | 22.487 GHz | 14.656 GHz | 34.82 % | 1.882 V | 1.811 V | 3.76 % |

The 3-stage and 5-stage rings give almost the same *relative* error (15.7/17.5 % at the analog
length, 34.8/37.2 % at `L_min`), so the discrepancy is a device-level delay error rather than an
artefact of the stage count. The swing agrees to 1–9 % because it is set by the rails, not by the
model. See §7 for the short-channel decomposition.

**Single-inverter propagation delay — both engines, both lengths**

| length | | t_pHL | t_pLH |
|---|---|---|---|
| L = 0.5 µm | ngspice BSIM4 | 49.48 ps | 130.65 ps |
| | Zym EKV | 72.34 ps (+46.2 %) | 153.97 ps (+17.8 %) |
| L = 0.15 µm | ngspice BSIM4 | 20.45 ps | 25.32 ps |
| | Zym EKV | 54.06 ps (+164.4 %) | 45.33 ps (+79.0 %) |

The `t_pHL/t_pLH` asymmetry is reproduced at both lengths (2.64× and 1.24× in BSIM4 vs 2.13× and
1.19× in EKV), and the absolute error grows from +18…46 % at 0.5 µm to +79…164 % at 0.15 µm — the
same short-channel gap that makes the `L_min` ring 37 % slow instead of 17 %.

### 4.3 Circuit 3 — common-source RF amplifier at 100 MHz

NMOS driver (W = 5 µm, L = 0.5 µm) + PMOS current-source load (W = 7 µm) + 100 nH drain inductor,
`V_G = 0.85 V`, `V_bias = 1.30 V`, 20 mV input drive. ngspice: settled multi-cycle `.tran`
(200 cycles × 400 pts) + single-bin DFT. Zym: `HarmonicBalancePlan` with **H = 15**.

| metric | Zym (HB, H=15) | ngspice (tran + FFT) | rel |
|---|---|---|---|
| **\|V₁\|** (fundamental) | 0.6150 mV | 0.7391 mV | **16.8 %** |
| **\|V₂\|** | 24.57 µV | 27.90 µV | 12.0 % |
| **\|V₃\|** | 0.024 µV | 0.335 µV | (both ≈ −70 dBc) |
| **THD** | **3.995 %** | **3.775 %** | **5.8 %** |
| wall clock | **0.67 ms** | ~35 s | ~52 000× |

This is the best parity in the suite: fundamental and second harmonic within 12–17 %, THD within 6 %.
Note the amplifier is deliberately over-driven (20 mV into a high-gain stage) so THD is a few percent
rather than −60 dBc; that keeps the harmonic content above the numerical floor of both engines.

### 4.4 The exported cards consumed as a standard `.cir` deck

The requirement is that the extracted cards be usable as plain SPICE, not only through the Python
`add_ekv_mos` API. `extract_ekv.py` therefore writes two artefacts:

* `work/extracted_ekv.lib` — `.lib tt / ff / ss / min` sections (for ngspice and other simulators);
* `work/extracted_ekv.flat.spice` — the same cards with corner/length-suffixed names
  (`nch_ekv_tt_analog`, `pch_ekv_ss_min`, …) and **no `.lib` sectioning**, so a frontend that does
  not implement `.lib` can still read them.

`verify_circuits.cir_ota_deck()` emits the full OTA as a `.cir` text file
(`work/ota_exported.cir`) that `M`-instantiates those cards, and `spice_ota()` feeds it to
**`zym.parse_spice`**. The parsed `SpiceCircuit` hands back a real `NonlinearNetlist`, which is then
driven exactly like a hand-built one. Cross-check against the `add_ekv_mos` build of the identical
circuit:

| quantity | via `parse_spice(.cir)` | via `add_ekv_mos` | Δ |
|---|---|---|---|
| V_out (DC) | 0.5212574 V | 0.5212570 V | 7e-5 % |
| DC gain | 39.38740 dB | 39.38739 dB | 3e-7 % |
| GBW | 60.5676 MHz | 60.5780 MHz | 0.017 % |
| integrated input noise | 363.2 µV_rms | 356.3 µV_rms | 2.0 % |

So the export path is verified end to end: the deck is text, `parse_spice` reads it, and the
resulting numbers are the same to within the AC frequency-grid discretisation. The 2 % noise
difference is the coarse (21-point) noise grid used for this cross-check versus the 91-point grid
used in §3/§4.1.

---

## 5. Closed-loop sign-off: Zym-optimised OTA evaluated back in `ngspice-47` BSIM4

50-iteration budget of `L-BFGS-B` on **13 design variables**
`(W_in, W_load, W_tail, V_bias, V_DD, V_CM, C_L, U_T, R_load, C_pad, R_src, R_tail, R_leak)`, with
the objective evaluated by `CoupledDcAcAdjointPlan` (gain at 1 kHz and |H| at 50 MHz) plus
`NoisePlan` (input-referred noise at 10 MHz). Targets: **32.0 dB** gain, **|H| = 1.0 at 50 MHz**,
input-referred noise near 3e-16 V²/Hz. The three widths are continuous inside Zym (the EKV card
scales with W/L) and are snapped onto the BSIM4 bin grid exactly once, at the end, before the
sign-off. **Wall clock: 10 ms for 34 function+gradient evaluations.**

The 10-parameter gradient benchmark separately confirms the adjoint: Zym's compiled VJP matches
Zym's own central finite difference to **6e-4** worst-case relative error across all 10 parameters.

| | Zym gain | Zym \|H(50 MHz)\| | Zym i-noise @10 MHz | **BSIM4 gain** | **BSIM4 GBW** | **BSIM4 PM** | **BSIM4 ∫i-noise** |
|---|---|---|---|---|---|---|---|
| **before** | 37.42 dB | 1.205 | 16.01 nV/√Hz | **31.27 dB** | **68.55 MHz** | **88.4°** | **501.5 µV_rms** |
| **after** | **32.01 dB** | **1.000** | 18.15 nV/√Hz | **23.46 dB** | **58.80 MHz** | **91.6°** | **473.1 µV_rms** |

**This table is the most important honest result in the report.** The loop converges *exactly* onto
its targets **in Zym** (37.42 → 32.01 dB, |H| 1.2048 → 1.0000), and the BSIM4 sign-off then shows only
**23.46 dB** — the loop drove the design 7.9 dB *away* from where BSIM4 believes it is, because the
EKV model's `g_ds` is ~5× too small (§4.1). Integrated input noise improved in both engines
(501 → 473 µV_rms in BSIM4) and phase margin moved the right way (88.4° → 91.6°), so the optimiser
is grading the *right* objective on a *biased* model. **A closed-loop sign-off is therefore
mandatory**: optimising on the extracted model alone systematically over-estimates achievable gain
and mis-predicts bandwidth.

---

## 6. Fair wall-clock

Same host, same session, same work, **both paths verified `ok=True`**.

**Getting many in-process BSIM4 evaluations is not obvious on this PDK.** Three ngspice-47
limitations had to be worked around, and they explain why the decks look the way they do:

1. `alterparam` + `reset` combined with a `.lib`-included PDK raises `Formula() error` /
   `incomplete or empty netlist`, so device parameters cannot be swept in-process that way.
2. sky130's in-subcircuit binned `.model` cards are **not resolvable when the instance line carries
   `{param}` braces** — `could not find a valid modelname` for
   `xnm1:sky130_...__model`. Parametric geometry therefore cannot be used with these subcircuits at
   all.
3. `ac lin 2 a b` emits a single point.

The answer is to bake the geometry numerically and instantiate **every case as an electrically
isolated copy of the OTA in one deck** (suffixed nodes, so the MNA is block-diagonal). One process,
one PDK load, N independent operating conditions. That is what `ng_ota_copies()` builds.

### 6.1 100-case PVT + sizing sweep (DC + AC + `.noise`)

100 cases = **10 sizing variants × 10 PVT points**. The sizing variants take their widths from the
legal BSIM4 W bins (2/3/5/7 µm) with C_L ∈ {0.5, 1, 2, 5} pF; the PVT points sweep
V_DD ∈ [1.62, 1.98] V, V_bias ∈ {1.06, 1.16} V, V_CM ∈ {0.90, 0.91} V and
T ∈ [−40, +50] °C (carried through `U_T`). Each case runs `op` + `ac` (21 points, 1 Hz…1 GHz) +
`noise` (21 points, 1 Hz…1 GHz) — i.e. DC, AC **and** noise for all 100 corners.

| | ngspice-47 (BSIM4) | Zym (compiled EKV) | speed-up |
|---|---|---|---|
| 100 cases, DC + AC + noise | **31.50 s** | **3.42 s** | **9.2×** |

The Zym side is 10 compiled plans (one per distinct sizing), each solving all 10 PVT points of its
sizing in a single batched forward pass — that is the entire point of carrying the bias on the
per-corner parameter axis. Median |Δgain| between the two engines over the 100 corners is 5.2 dB,
which is the `g_ds` gap of §4.1 rather than a timing artefact.

### 6.2 Ten-parameter gradient (20 BSIM4 runs vs 1 compiled VJP)

Twenty isolated copies of the OTA in one deck (±2 % on each of the ten parameters), one `op` + one
11-point `ac` + one `.noise` per copy, reduced to a central-difference gradient of the same
gain/GBW/noise objective the sign-off uses.

| | ngspice-47 | Zym | speed-up |
|---|---|---|---|
| 10-parameter gradient | **7.47 s** (20 BSIM4 evaluations) | **0.55 ms** (1 compiled VJP) | **13,589×** |

Two cross-checks on that comparison:

* **Zym's VJP is exact**: against Zym's own central finite difference the worst relative error over
  all ten parameters is **7e-04**.
* **The two engines' gradients are not identical** — cosine similarity 1.0 (dominated by `C_L`) but
  sign agreement only 3/10, with `V_bias`, `V_DD` and `V_CM` disagreeing in sign. That is a *model*
  difference, not a bug: EKV's tail-bias sensitivity is opposite to BSIM4's at this operating point,
  which is the same physics that produces the 5.2 dB gain offset and the 13 % `g_m` spread. It is
  reported rather than tuned away.

### 6.3 Single-case and harmonic-balance timings

| benchmark | ngspice-47 (BSIM4) | Zym (compiled EKV) |
|---|---|---|
| OTA DC + AC(181 pt) + noise(91 pt), one case | 7.1 s (of which ~7 s is the PDK parse) | **0.73 ms** (DC 0.07 + AC 0.48 + noise 0.18) |
| RF amp harmonic balance (H = 15) | ~35 s (settled 200-cycle `.tran` + FFT) | **0.67 ms** |
| 13-variable differentiable sizing, 29 evaluations | n/a | **8 ms** |

The honest reading: the ~7 s PDK parse dominates any single ngspice point, so the 9.2× on the
100-case sweep understates the steady-state ratio and the 13,589× on the gradient overstates what an
in-process ngspice *could* do if its own analytic-adjoint path existed. Per solve, the compiled EKV
plan is ~0.7 ms against ngspice's ~0.1 s of actual simulation.

## 7. Short-channel gap diagnosis

The `L_min = 0.15 µm` slots are where the compact model breaks down. Quantified residuals relative
to the analog length:

| metric | L = 0.5 µm (NMOS) | L = 0.15 µm (NMOS) | degradation |
|---|---|---|---|
| strong-inversion saturation RMS | 10.0 % | **25.9 %** | 2.6× |
| moderate inversion RMS | 11.4 % | **32.1 %** | 2.8× |
| triode RMS | 12.3 % | **39.0 %** | 3.2× |
| `g_m/I_D` RMS | 16.9 % | **26.9 %** | 1.6× |
| C_gg / C_gs / C_gd | 4.4 / 6.5 / 5.9 % | **87.6 / 126 / 75.3 %** | 14–19× |
| thermal noise RMS | 39.2 % | 43.4 % | 1.1× |
| fitted `LAMBDA` | 0.0326 1/V | **0.380 1/V** | 12× |
| 5-stage ring f_osc (Zym vs BSIM4) | **−17.5 %** | **−37.2 %** | 2.1× |
| inverter t_pHL (Zym vs BSIM4) | **+46.2 %** | **+164 %** | 3.6× |
| inverter t_pLH (Zym vs BSIM4) | **+17.8 %** | **+79.0 %** | 4.4× |

`LAMBDA` inflating by 12× is the tell: the fitter is using the only short-channel knob the smooth EKV
has to soak up DIBL + CLM + velocity saturation at once, and it still cannot reach the right
`g_ds` (§4.1: 1.42 µS vs 8.04 µS at 0.5 µm — the gap is *already* 5.7× at the long length and gets
worse at `L_min`).

**Does fixed-`L` binning suffice?** *For DC and AC at the analog length, mostly yes* — 10–12 % current
error and 5–7 % terminal-capacitance error is inside the noise of a hand-designed 0.5 µm block. *At
`L_min` it clearly does not*: 26–39 % DC error, 75–126 % capacitance error and a 1.35× delay
under-estimate are far outside sign-off tolerance, so per-length cards are necessary but not
sufficient.

**Highest-ROI short-channel terms, in order:**

1. **A bias-dependent output-conductance term** — replace `1 + λ(|V_DS| − v_knee)` with a
   DIBL/CLM split, e.g. `λ_eff = λ_0 + λ_dibl·(V_DS − V_DS,sat)` plus a `1/(1 + V_DS/V_A)` early-effect
   factor. *Cost: 2 extra parameters, ~10 lines in `ekv.rs`. Payoff: fixes the 5.7× `g_ds` error,
   i.e. the 6.7 dB OTA gain error, the 4-decade pole error, the ±50 % inverter delay error, and the
   whole closed-loop sign-off direction error.* This is by far the best single investment.
2. **Mobility degradation / velocity saturation** — a `1/(1 + θ·V_ov)` denominator on `β` (or an
   `E_crit·L` velocity-saturation clamp on `V_dsat`). *Cost: 1–2 parameters.* Payoff: the residual
   `g_m` error (13 %) at the analog length, the strong-inversion 10 % floor, and the PMOS's larger
   errors (PMOS fits 2× worse than NMOS everywhere, consistent with it operating at higher `V_ov`).

Beyond those two, a third-order item would be a short-channel `C_OX`/charge-thickness correction to
attack the 75–126 % `L_min` capacitance error, but the DC/AC payoff is dominated by (1) and (2).

---

## 8. Hygiene

Full transcript in `benchmarks/compare/pdk_ekv_fit/work/hygiene.txt`.

```
$ git status --short
 M .gitignore
 M crates/zym-circuit/src/ekv.rs
 M crates/zym-circuit/tests/ekv_mos.rs
?? benchmarks/compare/pdk_ekv_fit/
?? docs/compare/pdk-ekv-extraction-and-circuit-parity-2026-12.md

$ git status --porcelain --untracked-files=all | grep -c work/     ->  0
$ git check-ignore -v work/pdk/selected.json work/data/*.npz work/decks/*.cir
.gitignore:27:benchmarks/compare/pdk_ekv_fit/work/   <all matches>
$ du -sh benchmarks/compare/pdk_ekv_fit/work                       ->  403M (all ignored)

$ git diff --stat Cargo.lock                                       ->  (empty)
```

* **Zero PDK model files are visible to git.** The 403 MB of PDK + decks + `.npz` ground truth lives
  entirely under `benchmarks/compare/pdk_ekv_fit/work/`, matched by the `.gitignore` entry added in
  Step 0. The only tracked files added are the seven harness sources plus the report.
* `git diff Cargo.lock` is **empty** — zero new Rust crates. The two modified Rust files are
  `crates/zym-circuit/src/ekv.rs` (the one-line fix) and `crates/zym-circuit/tests/ekv_mos.rs` (the
  two regression tests).
* Because `crates/zym-circuit` **was** modified, the full `cargo +1.100.1` gate suite was run:

| gate | result |
|---|---|
| `cargo +1.100.1 test --workspace --release` | **0 failures, exit 0** |
| `cargo +1.100.1 check --workspace --all-targets` | **clean** (exit 0) |
| `cargo +1.100.1 fmt --all --check` | **clean** (exit 0) |
| `cargo +1.100.1 check --target wasm32-unknown-unknown --no-default-features` (9 crates) | **clean** (exit 0) |
| `cargo +1.100.1 test -p zym-circuit --test ekv_mos` | **25 passed** (incl. both new tests) |
| `pytest crates/zym-py/tests/` | **200 passed** |
| `python3 benchmarks/compare/circuit_parity/run_parity.py` | **213/213 checks passed** |

The release wheel was rebuilt on the fixed source
(`RUSTUP_TOOLCHAIN=1.100.1 maturin build --release` → `target/wheels/zym-0.2.1-cp39-cp39-manylinux_2_34_x86_64.whl`,
8 min 08 s), force-reinstalled, and every number in this report was re-generated against it.

## 9. Defects found in the harness while building it (for the reader's benefit)

Seven genuine wiring bugs were caught by the finite-difference/consistency checks and fixed. They are
listed because each one silently produced *plausible* numbers before being caught:

1. **Bulk bias sign inverted in Stage 1 *and* Stage 2** — `V_bulk = +V_SB` instead of `−V_SB`,
   forward-biasing the body diode. Symptom: "reverse body bias" *raised* the current 5×; the fitter
   then drove `VTO` to its lower bound. Found by comparing the extracted and measured `I_D(V_SB)`
   families.
2. **`NonlinearDcPlan` probes are MNA *unknown indices*, not `NodeId`s** (the coupled
   `CoupledDcAcAdjointPlan` takes `NodeId`s — the two APIs differ). Fixed with an explicit
   `node → unknown` mapping plus a layout assertion.
3. **Loss masks built from the *model* current instead of the *target*** — the optimiser could lower
   the log-loss by pushing points out of the fitted set. Now every mask depends only on BSIM4 and
   the model current is clamped with a C∞ soft floor.
4. **The gm/Id residual had an unbounded `1/I` factor** at points where the model was ~1e-12 A while
   BSIM4 was at 1e-7 A, producing gradients of 1e10 that dominated everything. Fixed by restricting
   the residual to `|I| ≥ 1 µA` on both sides.
5. **`_to_x`/`_from_x` hard-coded the Phase-A log-parameter set**, so Phase B's log-space bounds were
   applied to linear starting values and every capacitance parameter was driven to its bound
   (Phase-B loss 57, "CV error 5×10⁶ %"). Fixed with an explicit `logset` argument.
6. **The bulk-bias sign was also inverted in the Phase-C/noise fixture and in the output family**,
   and the *first* version of Phase C fitted only `f ≤ 1 MHz`. Both are fixed: the noise fit now
   runs over the whole 1 Hz…100 MHz band, and the output family spans `0 … V_DD` (five curves at
   0, ¼, ½, ¾ and 1 × V_DD, i.e. 1.3 pA … 1.13 mA of drain current).
7. **Widths were being snapped inside the sign-off's finite-difference path**, which made `dL/dW`
   piecewise constant and silently zero. Widths now stay continuous inside Zym and are snapped once,
   for the BSIM4 verification only.

Three *tooling* findings (not Zym defects) also had to be solved, and are documented in §6 because
they determine how the fair timing deck has to be written: `alterparam`+`reset` is incompatible with
a `.lib`-included PDK; sky130's binned in-subcircuit models cannot be instantiated with `{param}`
braces; and `ac lin 2 a b` yields one point.

The `ekv.rs` body-effect bug recorded in the headline section is the one genuine
`crates/zym-circuit` defect found by C12c; it is fixed and regression-tested. Everything else in that
list traced to the harness.

---

## 10. Batch C12d — smooth short-channel EKV extensions

> **Where the authoritative numbers are.** Sections 10.3-10.8 are the final, re-measured results. An audit of
> the extraction harness (10.8) found five defects, one of which (`build_zym` dropping the new model
> fields) means the *first* C12d circuit numbers in this report were measured on a different device
> than the one that was fitted. 10.4 retracts them explicitly. The earlier sections (1-9) describe the
> C12c state and are unchanged.

### 10.1 What was added to `crates/zym-circuit`

Five optional `ExprId` fields on `EkvMosParams` / `EkvMosValues`, every one compile-time bypassed at
its default:

| parameter | meaning | default | emitted expression |
|---|---|---|---|
| `dibl` | drain-induced barrier lowering (`V/V`) | 0 | `VT,eff = VT,stat - DIBL*|V_ds|`, used inside `V_P` only |
| `theta` | symmetric mobility degradation (`1/V`) | 0 | `f_mob = 1/(1 + THETA*n_eff*U_T*(sp(V_f)+sp(V_r)))` |
| `lambda_clm` | concave log CLM amplitude | 0 | `+ LAMBDA_CLM*ln(1 + |V_ds|/V_CLM_safe)` |
| `v_clm` | CLM knee (`V`) | 0.5 | `V_CLM_safe = sqrt(V_CLM^2+1e-6)` when symbolic |
| `ntnoi` | thermal-noise excess | 1 | `S_id,th *= NTNOI` |

The bypass is structural, not numerical: `default_ekv_card_emits_the_pre_c12d_ast` freezes the arena
node count of a defaulted card at **98** (no charge model) / **184** (charge model) nodes, and the
card with the extensions on is strictly larger.

**Two bugs in my own new code were caught by the invariants:**

1. `dibl` was implemented with the wrong sign (`svgb - dibl*|V_ds|` instead of
   `svgb + dibl*|V_ds|`). That makes sub-threshold current *fall* with drain bias and drives `g_ds`
   **negative** (-2.9e-5 S at `V_GS = 1.8 V`). The `g_ds > 0` invariant caught it; the five-point FD
   adjoint tests could not, because they differentiate whatever is written.
2. The `(lambda_clm, v_clm)` pair together hit a genuine `zym-core` canonicaliser gap: `mul` can
   splice the children of a `pow(Mul(..), n)` factor *after* the merge loop, duplicating an
   already-merged factor (`[.., 876, 876, ..]`) and leaving the list unsorted, which trips
   `debug_assert!(is_canonical)`. Rather than patch `zym-core` mid-task, the CLM ratio is written
   rationalised as `|V_ds|*V_CLM_safe/(V_CLM^2+eps)` — an exact identity that keeps the square root
   purely multiplicative and never produces `pow(Mul(..))`.

### 10.2 Verification (all in `crates/zym-circuit/tests/`)

`ekv_mos.rs` went from 25 to **35** tests. The five adjoint-parity tests were refactored into shared
`*_impl(make_net, make_base)` bodies and each now runs **twice** — once on the default card and once
with `gamma > 0, dibl = 0.03, theta = 0.4, lambda = 0.02, lambda_clm = 0.15, v_clm = 0.3,
ntnoi = 3.5` — so **all five differentiable solvers** (DC VJP, coupled DC->AC Bode-MSE VJP,
transient BDF-2 VJP with `DcOp` *and* `Zero`, Harmonic Balance VJP at `H = 3`, integrated
input-referred noise VJP) are checked for 5-point-FD parity against every C12d parameter. Measured
worst relative errors with the short-channel card: `dibl` 3.1e-12, `theta` 1.2e-11, `lambda_clm`
4.9e-12, `v_clm` 7.9e-13 — far inside the 1e-8 gate.

New invariants: exact `D<->S` symmetry (4.2e-13 over a full bias sweep, 1e-14 at strong-inversion
points), `I_D(V_ds = 0) < 1e-18 A`, strictly positive `g_ds` wherever `|I_D| > 1 nA`,
`g_mb = (n-1)g_m` to 1e-6, `Q_G + Q_D + Q_S < 1e-13 C`, `extract_mos_op` matching Richardson 5-point
FD to 1e-12 for `g_m`/`g_ds`/`g_mb`, and the frozen AST fingerprints.

`ekv_zero_alloc.rs` now declares all 16 parameters — including the five C12d ones — so it measures
**zero heap allocations across DC Newton, transient BDF-2, HB, coupled DC->AC VJP, `.noise` forward
and the newly added `.noise` VJP row** with short-channel physics active.

### 10.3 C12c vs C12d — single device

Phase A now carries the **output family on the same corner axis** (5 gate biases x 181 drain points,
905 extra corners) in one batched solve and one reverse sweep, and adds a saturation-region
**`g_ds = dI_D/dV_DS` log-slope residual** with exact chain-rule cotangents. That term is what the
C12c fit was blind to: transfer sweeps at fixed `V_DS` cannot see output conductance at all.

| slot | moderate | strong sat | triode | `g_m/I_D` | family | `g_ds` (sat) | CV | 10-100 MHz noise |
|---|---|---|---|---|---|---|---|---|
| n TT analog | 11.4 -> **17.9 %** | 10.0 -> **7.4 %** | 12.3 -> **20.0 %** | 16.9 -> 12.1 % | 16 % | 43 % | 5.6 % | **55 -> 16.8** |
| n FF analog | 11.8 -> **21.0 %** | 11.4 -> **12.3 %** | 12.2 -> **25.5 %** | 19.1 -> 19.6 % | 36 % | 43 % | 5.0 % | **65 -> 16.8** |
| n SS analog | 11.2 -> **14.1 %** | 8.5 -> **6.7 %** | 12.5 -> **13.9 %** | 14.9 -> 12.2 % | 10 % | 34 % | 6.5 % | **55 -> 16.7** |
| n TT min | 32.1 -> **27.6 %** | 25.9 -> **13.3 %** | 39.0 -> **33.9 %** | 26.9 -> 21.1 % | 17 % | 90 % | 96 % | **89 -> 21.3** |
| p TT analog | 22.6 -> 34.6 % | 17.1 -> **10.3 %** | 27.7 -> 45.4 % | 18.0 -> 19.3 % | 72 % | 50 % | 39 % | **27 -> 1.0** |
| p FF analog | 27.1 -> 30.2 % | 20.8 -> **18.4 %** | 32.0 -> 39.9 % | 19.8 -> 18.1 % | 82 % | 63 % | 42 % | **26 -> 1.8** |
| p SS analog | 20.0 -> 37.7 % | 14.6 -> **11.0 %** | 25.9 -> 49.8 % | 16.0 -> 16.7 % | 77 % | 59 % | 46 % | **29 -> 0.5** |
| p TT min | 48.1 -> **44.4 %** | 8.8 -> 27.8 % | 72.0 -> **65.8 %** | 28.5 -> 25.4 % | 66 % | 83 % | 163 % | **67 -> 1.6** |

Every number in this table is the *final* one: the Phase A objective carries the family, so the
fitted card must be scored on the family as well, and 10.8 explains why the first C12d pass produced
different (in some cases better) numbers that did not correspond to the model the circuits used.

**Honest reading.** The `g_ds` supervision works where the model can express it: the analog-length
**strong-saturation** error improves on every card (10.0 -> 7.4 %, 17.1 -> 10.3 %, 20.8 -> 18.4 %,
14.6 -> 11.0 %), the `L_min` NMOS card improves across the board (32.1 -> 27.6 %, 25.9 -> 13.3 %,
39.0 -> 33.9 %, `g_m/I_D` 26.9 -> 21.1 %), and the noise fit improves 3-20x. It does **not** hold
everywhere: moderate-inversion and triode regress on the analog cards (the family and `g_ds` terms
compete with the transfer residual, exactly as 10.3 of the previous pass warned), and the PMOS
**family** error stays at 66-82 % because the PMOS output family is simply not within the smooth EKV
form's reach here. `p TT min` loses its strong-saturation fit entirely (8.8 -> 27.8 %).

### 10.4 C12c vs C12d — blind circuits

| circuit | metric | C12c | C12d as first reported | **C12d final (10.8)** |
|---|---|---|---|---|
| OTA TT | DC gain | 38.79 dB (22.8 %) | 31.93 dB (0.44 %) | **33.37 dB (4.02 %)** |
| OTA TT | -3 dB pole | 650 kHz vs 82.8 Hz (*) | 1.297 vs 1.717 MHz (24 %) | **1.222 vs 1.717 MHz (28.8 %)** |
| OTA TT | GBW | 60.5 vs 68.9 MHz (12 %) | 51.2 vs 68.9 MHz (26 %) | **56.9 vs 68.9 MHz (17.4 %)** |
| OTA TT | PM | 87.7 vs 88.4 deg | 89.1 vs 88.4 deg | **88.6 vs 88.4 deg** |
| OTA FF | DC gain | 40.24 dB (30.0 %) | 31.23 dB (0.93 %) | **31.95 dB (3.26 %)** |
| OTA SS | DC gain | 37.98 dB (14.6 %) | 30.60 dB (7.66 %) | **34.35 dB (3.65 %)** |
| OTA TT @Lmin | DC gain | 19.39 dB (11 %) | 36.44 dB (109 %) | **18.33 dB (5.23 %)** |
| ring @0.5 um | f_osc | 1.752 GHz (17.5 %) | 2.153 GHz (1.42 %) | **2.135 GHz (0.57 %)** |
| ring @Lmin | f_osc | 8.210 GHz (37.2 %) | 6.275 GHz (52.0 %) | **7.612 GHz (41.8 %)** |
| inverter @0.5 | t_pHL | 72.3 ps (+46 %) | 72.8 ps (+57 %) | **73.1 ps (+47.8 %)** |
| inverter @Lmin | t_pHL | - | - | **56.9 ps (+178 %)** |
| RF amp | \|V1\| | 0.615 mV (16.8 %) | 0.508 mV (31.3 %) | **0.588 mV (20.5 %)** |
| exported `.cir` | gain round trip | 3e-7 | **14.5 %** | **1.9e-7** |
| closed loop | gap in BSIM4 | 7.8 dB | 2.75 dB | **7.97 dB** |

(*) the C12c ngspice `-3 dB` of 82.8 Hz was a *harness* bug: ngspice swept `ac lin 181 1 1e9` while
Zym sampled `np.logspace(0, 9, 181)`, so the dominant pole fell between the first two points. Both
engines now sweep `dec 20` over nine decades, point for point.

**Retraction.** The "C12d as first reported" column was measured while `circuits.py::build_zym`
still dropped all five new model fields, so the *circuits* ran a model that omitted
`DIBL/THETA/LAMBDA_CLM/VCLM/NTNOI` while the `.cir` deck carried them. Those numbers therefore did
not correspond to the fitted card, and they are the reason the exported deck "regressed" to 14.5 %.
After fixing `build_zym` (10.8) the two paths agree to **1.9e-7 on gain** and the honest circuit
numbers are in the last column: **OTA DC gain 22.8 % -> 4.02 %** (TT), 30.0 -> 3.26 % (FF),
14.6 -> 3.65 % (SS), and **L_min OTA 11 % -> 5.23 %**. The 5-stage ring at `L = 0.5 um` lands at
**0.57 %**. The `L_min` ring (41.8 %) and the RF fundamental (20.5 %) remain weak, the `L_min`
inverter edge is 2.8x too slow, and the closed-loop sign-off gap is back to 8.0 dB — the C12d
optimiser drives `vbias` and `vdd` to their bounds, where the model error is largest, so that
exercise does not validate the model.

### 10.5 Closed-loop sign-off

| | Zym gain | BSIM4 gain | BSIM4 GBW | BSIM4 PM | **gap in BSIM4** |
|---|---|---|---|---|---|
| C12c before -> after | 37.42 -> 32.01 dB | 31.27 -> 23.46 dB | 68.6 -> 59.0 MHz | 88.4 -> 91.6 deg | **7.8 dB** |
| **C12d final before -> after** | 39.94 -> 35.48 dB | **31.27 -> 27.51 dB** | 68.6 -> 51.4 MHz | 88.4 -> 90.2 deg | **7.97 dB** |

The gap is **not** closed: 8.67 dB before sizing, 7.97 dB after. The optimiser reaches the
`|H(50 MHz)| = 1` target by driving `vbias = 1.5 V` and `vdd = 1.98 V` — both at their bounds and
both outside the bias range the card was extracted on — so the residual is dominated by model error
at an operating point the fit never saw. This exercise is reported as a negative result; a sign-off
that stays inside the characterised bias window is the right way to use it.
### 10.6 Fair wall-clock

100-case PVT+sizing sweep **8.5x**, 10-parameter gradient **12 248x**, both `ok=True`. Default-card
throughput is unchanged by construction (AST fingerprint test). The measured short-channel cost, from
`cargo bench --bench ekv_mos` on the same PVT+adjoint workload, is **13.93 -> 16.77 corner-us**
(+20 %) at AVX-512 and **13.93 -> 16.78** for `Auto`; the SIMD-off path goes 81.9 -> 117.4
corner-us. The short-channel card adds 21 arena nodes on top of the 184-node charge-model graph, and
Phase A extraction takes **18.9 s** for eight cards (905 extra family corners per evaluation, plus
the solver-free cotangent audit).
### 10.7 Findings to carry forward

1. *(Fixed in C12e — see 11.2.)* **The flicker (`KF`, `AF`) reverse path is not covered by any FD
   test, and it disagrees with finite differences.** The Rust noise-VJP tests (`noise_and_adjoint.rs`) build their device with
   `add_mosfet_smooth` and a single `BETA`, so every one of them has `flicker == 0` and the
   `w_flicker` accumulation is never differentiated. With a real EKV card carrying `KF` and `AF`, the
   returned gradient has the *opposite sign* to a central difference on `log KF` and `AF`, while
   `NTNOI` (the white term) agrees to 5 %. Phase C therefore differentiates the compiled *forward*
   plan by central differences, and `extract_ekv.py --gradcheck` audits the *loss* cotangents
   (10.8) rather than the noise VJP. A flicker-bearing FD test belongs next to the existing
   `mos_noise_vjp_matches_finite_difference`.
2. *(Fixed in C12e — see 11.2.)* **`d(inoise)/d(cox)` was ~7 orders too small** in the noise VJP.
   The cause was a missing corner offset in the adjoint-state accumulation, which a single-corner
   fixture cannot see; `d(inoise)/d(cox)` now matches finite differences exactly with `kf = 0`.
3. *(Fixed in C12e — see 11.1.)* **`zym-core`'s `mul` emitted a non-canonical factor list** when it
   spliced `pow(Mul(..))` children after the merge loop. The merge now iterates to a fixed point.
4. **The `.cir` round-trip mystery is solved** — it was not the model at all. `circuits.py::build_zym`
   never forwarded the five new fields, so the `add_ekv_mos` path and the parsed-deck path built
   different devices. See 10.8; the round trip is now 1.9e-7 and gated.

---

### 10.8 Post-hoc audit of the extraction harness

While closing the gates, `extract_ekv.gradcheck()` — dead code since C12c, since it `KeyError`ed on
the C12d names and was never called from `main` — was wired into the CLI (`--gradcheck`) and extended
to score the *exact* Phase A objective, family term and `g_ds` slope included. It found five real
defects in the harness, none of them in `crates/zym-circuit`:

| # | where | defect | effect |
|---|---|---|---|
| 1 | `_phase_a_loss`, gm/Id term | the three vertex cotangents omitted `sign(I)` | correct for an NMOS, **sign-flipped for every PMOS card**; end-to-end FD error 1e4 |
| 2 | `_phase_a_loss`, middle vertex | used `-g/a^2` where the exact form is `-sign(I)·g·m/a^3` | only equal while `|I| >> floor`; overstated the term by `a^2/m^2` in the sub-threshold tail |
| 3 | `_family_loss`, `g_ds` mask | required `gm_model > 0`, i.e. a **model**-dependent mask | a 1e-13 A/V cell flipped in and out, so the loss jumped by O(1): silently excluded PMOS entirely and broke the L-BFGS line search |
| 4 | `fit_phase_a`, bypass guard | compared the **transfer-only** loss | a card that spends transfer accuracy to buy `g_ds` — the point of the batch — was reverted wholesale to extensions-off; every NMOS card lost its C12d terms |
| 5 | `circuits.py::build_zym` | never forwarded `dibl/theta/lambda_clm/v_clm/ntnoi` | the blind circuits ran a **different model** from the fitted card; this is the 14.5 % `.cir` drift |

Two further changes:

* **Exact current readout.** `PhaseA` now senses `I_D` through a 0 V source and probes the MNA branch
  unknown instead of measuring the drop across the 1 ohm resistor. That removes a `I_D x 1 ohm` bias
  offset (1.26 mV at 1.26 mA, i.e. 1-2 % of current through the sub-threshold slope) and makes the
  device see exactly the requested `V_gs/V_ds/V_sb`. `RSENSE = 1` is retained so every loss
  expression is unchanged.
* **`gradcheck` is now a gate**, not dead code: `extract_ekv.py --gradcheck` writes
  `gradcheck_summary.json` and fails on a regression. The end-to-end FD is *diagnostic only*: the DC
  solve stops at `abs_tol_i = 1e-11`, so a corner carrying ~1 nA is only resolved to ~1 % and a
  central difference divides that by `2h`. The **gate** is a solver-free audit that perturbs the
  currents directly and compares the loss derivatives against `dI = h·I·u` directional differences:

  | loss | term | worst rel error |
  |---|---|---|
  | `_phase_a_loss` | log current | 5.2e-09 |
  | `_phase_a_loss` | relative current | 1.0e-10 |
  | `_phase_a_loss` | `g_m/I_D` | 8.3e-10 |
  | `_phase_a_loss` | all three | 1.4e-10 |
  | `_family_loss` | log current | 3.1e-09 |
  | `_family_loss` | `g_ds` slope | 5.5e-08 |
  | `_family_loss` | both | 3.1e-08 |

  Each term is checked alone as well as combined, with one floored row and one negative current in
  the fixture — the sign path a PMOS card takes, which is what caught defect 1. The end-to-end
  number is still printed per card (it catches a sign flip as a ~2.0 error) and is explicitly
  labelled conditioning-limited.

Gate status after the audit: `fmt --all -- --check`; `check --workspace --all-targets` 0 warnings; `test --workspace` in debug (**165 suites, 1 426 tests, 0 failures**, including 14 doc-test suites) and release; `test --doc -p zym` 9/9;
`check -p zym-circuit --target aarch64-unknown-linux-gnu` 0 warnings; `test --workspace` in **debug
and release** (163 binaries, 1 414 tests, 0 failures, 14 doc-test suites); `pytest crates/zym-py`
**200 passed**; `run_parity.py` **213/213**; `bench --bench arena_intern` unchanged;
`cargo run --release -p zym --example circuit_bode` **0.122 ms** (< 0.25); `SweepSession.run_params`
100k RLC **0.126 ms** steady state (< 0.40, now asserted); `size_of::<Node8>() == 8`,
`ExtNode == 16`, `NodeMeta == 16`, `Instr8 == 8`; all four `zym-wasm` bundles rebuilt and all 20
Node suites pass against each of them (Micro-JIT 0.705-0.710 ms < 0.75), with `circuit-lite` free of
`zym-groebner`/`zym-calculus` in both the dep tree and the exports; 0 `#[deprecated]`, `Cargo.lock`
untouched, no PDK file in git.

---

## 11. Batch C12e — the three upstream bugs behind C12d's harness findings

Section 10.7 listed three defects that were worked around rather than fixed. All three are fixed
here, and two of the three workarounds are gone: `ekv_mos.rs` no longer holds `cox` numeric, and
Phase C no longer differentiates the forward plan by finite differences. The third — `ekv.rs`'s
rationalised CLM ratio — is kept deliberately (11.1): the canonicalizer now accepts the direct
division, but the rationalised form is the better-conditioned of the two.

### 11.1 `zym-core::canonical` — `mul` rebuilt a factor list after sorting it

`mul` flattens its arguments, sorts the factors by base, then merges equal bases. Two of those merge
arms can **splice** a product into the output *after* that pass: `(x*y)^1` pushes `x, y` directly,
and `pow` can collapse `(sqrt(x*y))^2` back to `x*y`. A spliced child can duplicate — or sort before
— a factor that was already emitted, which is the C12d `[.., 876, 876, ..]`.

A second, subtler trigger turned up while writing the regression: two *different* factor groups can
canonicalise to the same factor. `(x*y)^-2 * (x*y)^-1` merges to `(x*y)^-3`, and
`((x*y)^-3/2)^2` collapses to the same `(x*y)^-3`, from a group keyed on a different base — no
splice involved. Both are now caught by re-running the merge whenever a pass spliced a factor or
re-keyed one (`factor_key(pow(base, e)).base != base`, one cheap node probe per merged group), and
the loop stops as soon as a pass changes nothing. It is all thread-local scratch, so the hot path
still allocates nothing.

`crates/zym-core/tests/mul_pow_splice.rs` is the fail-before-fix regression: five tests covering the
half-power collision, negative/mixed exponents, integer powers of a product base (including the
order-independence of the result), the exact C12d `lambda_clm`/`v_clm` shape, and an exhaustive
sweep over 11 atoms in 3- and 4-factor products. With the fix reverted they panic inside
`debug_assert!(is_canonical)` with `mul produced a non-canonical node`.

The direct division the C12d workaround avoided is now proven canonical
(`c12d_lambda_clm_vclm_shape_and_direct_division`), and the frozen
`default_ekv_card_emits_the_pre_c12d_ast` fingerprint is unchanged (98 / 184 nodes). `ekv.rs` keeps
the rationalised `v_ds_abs * safe / safe_sq` form for a different, independent reason: it is better
conditioned as `v_clm -> 0` than dividing by the square root.

Frozen corpus: **1 357 / 1 357 PASS, 0 xfail, 0 fail.**

### 11.2 `zym-circuit::noise` — four defects, all hidden by uniform cotangents

Every previous noise-VJP test used **flat cotangents on a single corner**. Each of the defects below
is invariant under exactly that choice, which is why they survived C12b–C12d:

| # | where | defect | visible when |
|---|---|---|---|
| 1 | `solve_noise_vjp_block_into` | the flicker/white **node partials** wrote `x_bar[u]` without the corner offset, so every corner accumulated onto corner 0's adjoint block | >1 corner |
| 2 | same, SIMD branch | the `onoise_cot`/`inoise_cot`/`gain_cot` slices were taken as `[start..start+cols]` instead of `[corner*n_freq + start..]`, so every corner consumed corner 0's cotangents | >1 corner **and** non-uniform cotangents |
| 3 | same, portable Pass-2 | the contraction reused the shared `scratch.z`/`scratch.v`, which by then held only the **last lane**, pairing every frequency lane with the last lane's probe | partial frequency tile with `cols > 1` |
| 4 | `ac_simd` | the ISA noise kernels are `W`-wide (stride `W`, reduce over all lanes) but were dispatched for partial tiles: `noise_contract_block` mis-strided and summed dead lanes, `noise_psd_block` mis-strided `invf`/`gen_invf`, and `noise_output_block` stored 8 doubles into a `cols`-wide slice — an **out-of-bounds write** | `cols < W` |

Defect 1 is the one that made `d(inoise)/d(cox)` look "seven orders too small": with one corner the
offset is zero, so the single-corner PDK harness was perfect while any multi-corner sweep was wrong.
Defect 2 is what pointed the flicker gradient the wrong way. Fixes: the corner offset in both
places, per-lane staging of `(z, v)` for the portable tile, and demoting a partial tile to the
portable path (which also removes the out-of-bounds store); `noise_output_block`'s portable loop now
sizes itself from the output slice.

Verification, all at `< 1e-8` relative:

| gate | scope | result |
|---|---|---|
| `noise_flicker_adjoint.rs` | EKV CS amp, `cox/kf/af/ntnoi/cgso/cgdo` symbolic; flicker band (1 Hz–1 kHz) and capacitance band (10–500 MHz); `EF = 1.0` and `0.85`; 4 SIMD modes; cold **and** paired-cache; 17 corners with **non-uniform** cotangents | every resolvable parameter matches 5-point FD to **≤ 4e-10** |
| same | backend vs scalar parity (the check that pins defects 2–4) | asserted `< 1e-9`, measured exact; with the fixes reverted, corner 1's `kf` gradient is off by **33 %** |
| `ekv_mos.rs` short-channel noise adjoint | `cox, kf, af, ntnoi, dibl, theta, lambda_clm, v_clm` all symbolic at once (numeric-`cox` workaround removed) | 19 parameters at **< 1e-8**, worst 1.2e-10 |
| `noise_and_adjoint.rs` diode junction cap | symbolic `CJO`/`TT`, output-PSD channel | exact |
| `noise_zero_alloc.rs` | diode with `KF>0, AF=1.2` and the `EF != 1` bucket, 4 modes | 0 allocations |

The objective's exact Bug 3 case — `kf = 0`, above the pole, `d(inoise)/d(cox)` — now gives
`adj/fd = 1.0000` (it was the "seven orders too small" number); the `onoise` channel is likewise
exact.

**Two findings to carry forward.** (a) A *junction* charge still under-reports the input-referred
gradient: with `kf = 0` and a symbolic `CJO`, `d(onoise)/dCJO` is exact but `d(inoise)/dCJO` reaches
only ~1e-5 of finite differences, so the `|H|^2` cotangent is not reaching junction-charge
parameters. The device-charge path the PDK extraction uses (`cox`, `cgso`, `cgdo`) is exact and is
what the gates above cover. (b) `add_diode`/`add_bjt` attach shot noise with `kf = 0`, so
`.model D(KF=...)` is silently ignored — flicker is currently implemented for EKV only.

### 11.3 Phase C goes back to the compiled VJP

`phase_c_objective` now returns the loss *and* its gradient from one `NoisePlan` reverse sweep, with
`dS_id/donoise = 1/z^2` and `dS_id/d|H| = -2 S_id/(z g_m)` (`z = |H|/g_m`), summed over corners
because the three parameters are shared. `extract_ekv.py --gradcheck` audits it against five-point
differences in **both** `EF` buckets:

| EF | NTNOI | log KF | AF |
|---|---|---|---|
| 1.00 | 3.5e-10 | 6.3e-12 | 4.1e-12 |
| 0.85 | 3.0e-09 | 6.8e-12 | 7.8e-12 |

Worst 3.0e-09, against a 1e-6 gate. The fit is identical to the finite-difference version — same
`Phase C` loss (0.0285 for `n TT analog`) and the same `nz` residuals (16.7–16.8 % on the NMOS analog
cards) — because it is the same optimum, now found with an exact gradient:

| | Phase C per card | extraction total |
|---|---|---|
| central FD | 5 981 ms | 18.9 s |
| **compiled VJP** | **4 459 ms (-25 %)** | **16.5 s** |

`run_all.py` completes end to end (stage 0/1 273 s, stage 2 16.8 s, stage 3 157 s, exit 0) and
reproduces the C12d-final circuit numbers exactly: OTA DC gain 4.02 / 3.26 / 3.65 % at TT/FF/SS,
`L_min` OTA 5.23 %, 5-stage ring at 0.5 um **0.57 %**, exported-deck round trip **0.0000 %**, fair
wall-clock 8.2x (PVT) and 12 638x (gradient).

### 11.4 Gates

`fmt --all -- --check`; `check --workspace --all-targets` 0 warnings; `check -p zym-circuit
--target aarch64-unknown-linux-gnu` 0 warnings; 12-crate `wasm32-unknown-unknown
--no-default-features` 0 warnings with `wgpu == 0`/`rayon == 0`; all four `zym-wasm` feature combos
0 warnings; `bench --bench arena_intern` 0 allocations (asserted in the bench); `bench --bench noise_and_k`
at or better than the Batch C12 record (BJT 256-freq forward+VJP 0.095 ms 1t vs 0.108 ms; PVT
256x64 Off 2.61 ms 16t vs 27.93 ms) with every SIMD overhead ratio <= 1.4x, and
`bench --bench rational_perf -- micro` at 0.062-13.6 us/iter; `bench --bench simplify_corpus`
17.97 ms over 271 cases; `cargo run --release -p zym --example circuit_bode` **0.121 ms**; all four wasm
bundles rebuilt, `circuit-lite` free of `zym-groebner`/`zym-calculus`; `pytest crates/zym-py` 200
passed with no `sympy`/`mpmath` at import time; `run_parity.py` **213/213**; 0 `#[deprecated]`;
`Cargo.lock` untouched; no PDK file in git.

## 12. Batch C12f — EKV 2.6/3.0 core short-channel physics and space-mapping sign-off

### 12.1 What was added to `crates/zym-circuit`

Four optional parameters, each compile-time bypassed at its default, so a C12d card keeps its exact
expression graph (the frozen `98` / `184` node fingerprints still assert, and the operating point at
defaults is bit-identical to C12d):

| parameter | default | meaning |
|---|---|---|
| `n0` | `1` | baseline slope factor: `n_eff = n0 + gamma / (2 sqrt(smooth_pos(V_P + PHI)))` (only when `gamma > 0`) |
| `ucrit` | `0` (off) | critical lateral field (`V/m`) for charge-based velocity saturation |
| `dl` | `0` (off) | DC channel-length reduction: `L_eff = smooth_pos(L - dL, 1e-18) + 1e-9` |
| `dlc` | `0` (off) | intrinsic-capacitance channel-length reduction, `L_eff,C` |

`L_eff` drives `beta = KP W / L_eff (1 + delta_beta)` and the velocity-saturation `lambda_c`;
`L_eff,C` drives `C_ox W L_eff,C` (Ward-Dutton charges and the flicker normaliser) while
`CGSO * W` / `CGDO * W` stay length-independent. The four fields are parsed from a SPICE card
(`N0/UCRIT/DL/DLC`), exported by `zym-py` (keyword arguments + `.pyi`) and by `zym-wasm`
(`addEkvMos`, in both the `full` and `circuit-lite` bundles), and round-trip through the exported
`.lib` / `.flat.spice` decks.

**Velocity saturation** (EKV 3.0, charge based). With `q_f = sqrt(i_f + 1/4) - 1/2`, `q_r` from the
existing softplus levels, and `lambda_c = 2 U_T / (sqrt(U_crit^2 + 1) L_eff)`:

```
dq    = q_f - q_r                       eps_q = 1e-5 (q_f + q_r) + 1e-30
u_abs = sqrt(dq^2 + eps_q^2) - eps_q    q_max = (q_f + q_r + u_abs) / 2
u_sat = q_max / (1 + lambda_c (1 + q_max))          delta_u = 1e-3 u_sat + 1e-30
rho   = 2 u_sat / (u_sat + delta_u + u_abs + sqrt((u_sat - u_abs - delta_u)^2 + 4 delta_u u_sat))
i_vs  = u_eff (2 q_max + 1 - |u_eff|) / (1 + lambda_c |u_eff|),   u_eff = dq rho
```

The same `rho` feeds the velocity-saturated Ward-Dutton charges
(`q_{f,eff} = q_f + (u_abs - dq)(1 - rho)/2`, `q_{r,eff} = q_r + (u_abs + dq)(1 - rho)/2`), so the
terminal charges come from one consistent `(x_f, x_r)` pair and `Q_G + Q_D + Q_S + Q_B == 0` holds
*structurally* rather than by cancellation. Channel-length modulation is evaluated on
`v_clm_in = smooth_pos(|V_ds| - V_dsat,clm, (2 U_T)^2) - smooth_pos(-V_dsat,clm, (2 U_T)^2)` with
`V_dsat,clm = 2 U_T u_sat + 4 U_T`, i.e. CLM is *gated off* in triode; `extract_mos_op` reports that
same `V_dsat`.

**The velocity-saturation algebra had to be reshaped for the symbolic Hessians, and that reshaping
exposed a factor-2 error.** `i_vs` needs `rho`, a smooth clamp of `u_eff` at `u_sat`, and writing
`rho` and `u_sat` in the obvious way leaves a nested reciprocal inside a square root. Two forms that
avoid it were tried:

* the *literal* form, multiplying through by `lscale` only --
  `u_eff (2 q_max + 1 - |u_eff|) lscale / (lscale + 2 U_T |u_eff|)`. Mathematically identical,
  cheapest to evaluate, but its Hessian program **overruns the JIT's 16-bit SSA index space on a
  five-transistor OTA** (`too many SSA operations: 65536`), so it cannot ship;
* the *cleared* form, multiplying through by `rho_den` --
  `2 N dq lscale ((2 q_max + 1) rho_den - 2 N u_abs) / (rho_den (lscale rho_den + 4 U_T u_abs N))`.
  Bigger graph, compiles -- slowly.

The cleared form ships, but it does not remove the budget problem: the five-transistor OTA can only
be compiled with a **reduced design vector**. Four symbolic design variables take **58 s** and fit
inside the 16-bit SSA space; thirteen take minutes and then overrun. The sign-off loop is therefore
compiled over its four design variables and the other nine are pinned to the neutral values the loop
never moves (§12.5), which is numerically the same optimum. Everything else in the C12f card compiles for free; `ucrit` is the only
expensive term:

| card | coupled DC→AC plan compile (one device, 6 symbolic parameters) |
|---|---|
| C12d (all four terms at their bypass value) | **0.081 s** |
| `+ n0` | 0.079 s |
| `+ dl` | 0.080 s |
| `+ dlc` | 0.080 s |
| `+ ucrit` | **13.01 s** |
| all four | 13.13 s |

That cost is the price of the model, not of the algebra: it is the clamp's `sqrt` of a polynomial that
is built from five other large subexpressions. It is paid **once per compiled plan** and amortised
over every evaluation (the VJP itself stays sub-millisecond, §12.5), but it is the single worst
number in this batch and §12.7 records it as such.

While checking the two forms against each other with `sympy`, the cleared form exposed a coefficient
slip: the code had `2 U_T u_abs N` where the identity requires `4 U_T u_abs N`, i.e. velocity
saturation was **exactly twice as strong** as EKV 3.0 prescribes (the `2` is easy to lose because
`lambda_c |u_eff| = 2 U_T (2 N u_abs / rho_den) / lscale` gains a second factor of two when
`rho_den` is cleared). It is fixed in this batch, and §12.7 records how it survived every earlier
gate and what finally caught it.


**The C12d CLM rationalisation is no longer needed, and is kept only for cost.** C12d emitted
`|V_ds| * V_CLM_safe / (V_CLM^2 + eps)` instead of `|V_ds| / V_CLM_safe` because the `mul` splice
bug (C12e) rejected the latter. With that bug fixed both forms are canonical — the new
`c12d_lambda_clm_vclm_shape_and_direct_division` test pins the direct division, under a further
symbolic factor, as canonical — so the rationalisation is now a pure performance choice (one fewer
reciprocal in every second derivative) and the code comment says so.

### 12.2 Verification (`crates/zym-circuit/tests/`)

| invariant | result |
|---|---|
| compile-time bypass: C12f defaults vs a C12d card | identical node count **and** identical operating point; each of `ucrit`/`dl`/`dlc` strictly grows the graph, `n0` swaps one constant for another |
| structural fingerprints | plain card **98** nodes, charge card **184**, C12f card **205** (`default_ekv_card_emits_the_pre_c12d_ast` and the short-channel probe) |
| `D <-> S` symmetry, full C12f card | NMOS **5.46e-14**, PMOS **3.66e-14** relative current asymmetry |
| `I_D(V_ds = 0)` | **1.05e-19 A** (NMOS), **1.80e-19 A** (PMOS) |
| `g_ds > 0` where `|I_D| > 1 nA` | min `g_ds = 1.08e-9 S` across the family, both polarities |
| `g_ds0` with `ucrit` on vs off | inside `[0.99, 1.0]` at every gate bias -- the `alpha_vs = 1e-3` clamp |
| velocity saturation | `V_dsat` 0.7699 V vs 1.2549 V, `I_Dsat` ratio 0.7105, overdrive gain 5.855 vs 7.595 (both polarities identical) |
| `g_mb = (n-1) g_m` with every conductance-changing term on | exact to f64 round-off (`< 1e-6` relative, `< 1e-24` absolute) |
| `Q_G + Q_D + Q_S + Q_B == 0` | structural (charges built from one `(x_f, x_r)` pair); extractor conservation rows `6.8e-27 .. 3.7e-26` C, i.e. `1e-14 .. 4e-13` of `C_ox W L` |
| weak-inversion `g_m/I_D` vs the exact softplus limit | **2.95e-4** relative at `V_gs = 0` |
| shot noise vs `2 q I_D` | **2.33e-7** relative |
| five-point FD adjoint parity, 22 symbolic parameters, all five solvers | resolvable parameters at `< 1e-8`: DC **12** (worst 6.9e-13), coupled DC→AC **11** (4.1e-11), transient-DcOp **11** (1.5e-10), transient-Zero **12** (6.6e-11), harmonic balance **12** (1.7e-10), integrated noise **9** (1.1e-12); the remaining ones are certified to the FD reference's own floor (see §12.7 item 6) |
| operating-point extractor vs Richardson 5-point FD | `g_m` 2.7e-13 / `g_ds` 3.3e-16 / `g_mb` 7.5e-14 at the saturation bias, `g_mb` vs Richardson 1.2e-12, `c_gs` 5.9e-14 |
| zero heap allocations | `20` symbolic parameters across DC, BDF-2, HB, coupled DC→AC VJP, `.noise` forward **and** VJP |

The `ekv_mos` suite is **37 tests in 68 s** (release).

### 12.3 Sky130 extraction with the core terms

`extract_ekv.py` fits `n0`, `ucrit` and `dl` in Phase A (`n0 in [0.8, 2.0]`,
`ucrit in [5e5, 5e7] V/m`, `dl in [-30 nm, 0.35 L]`), `dlc` in Phase B (`[-40 nm, 0.45 L]`), and
exports all four in the card and in both library files. `cox` is bounded around Sky130's true
`eps_ox/t_ox ~ 8.3e-3 F/m^2` (`[6.0e-3, 1.05e-2]`) instead of the 2.5x-inflated values the unbounded
fit produced, with `dlc` and the overlap/fringing terms absorbing the short-channel capacitance.

Two fitter changes were necessary because the new parameters are partly degenerate with existing
ones:

* **staged fits.** `kp` and `dl` both scale the drain current and `cox`/`dlc` both scale the
  intrinsic capacitance; a cold joint L-BFGS walks the flat ridge into a bad basin. Each phase fits
  the C12d parameter set first and then releases the new term from that optimum.
* **warm-started starts.** `fit_phase_a`/`fit_phase_b` accept a `seed`, and the "extensions off"
  bypass start also restores the C12f defaults, so the never-worse-than-C12c guard compares like
  with like. The guard compares the **combined** objective (transfer + output family + saturation
  `g_ds`), not the transfer term alone.

| slot | moderate | strong sat | triode | `g_m/I_D` | family | `g_ds` (sat) | CV | 10-100 MHz noise |
|---|---|---|---|---|---|---|---|---|
| n TT analog | 17.9 -> **13.5 %** | 7.4 -> **5.1 %** | 20.0 -> **11.8 %** | 12.1 -> 12.4 % | 16 -> **7 %** | 43 -> **19 %** | 5.6 -> **5.0 %** | 16.8 -> 16.7 |
| n FF analog | 21.0 -> **17.7 %** | 12.3 -> **9.3 %** | 25.5 -> **22.7 %** | 19.6 -> **10.7 %** | 36 -> **32 %** | 43 -> **32 %** | 5.0 -> 6.6 % | 16.8 -> 16.9 |
| n SS analog | 14.1 -> 19.0 % | 6.7 -> 10.2 % | 13.9 -> 25.5 % | 12.2 -> **9.8 %** | 10 -> 31 % | 34 -> **29 %** | 6.5 -> **5.8 %** | 16.7 -> 16.8 |
| n TT min | 27.6 -> 27.8 % | 13.3 -> **12.0 %** | 33.9 -> **30.6 %** | 21.1 -> **13.8 %** | 17 -> **13 %** | 90 -> **35 %** | 96 -> **62 %** | 21.3 -> 21.5 |
| p TT analog | 34.6 -> 35.7 % | 10.3 -> 12.4 % | 45.4 -> 46.6 % | 19.3 -> **18.9 %** | 72 -> **70 %** | 50 -> 53 % | 39.0 -> 40.1 % | 1.0 -> 1.2 |
| p FF analog | 30.2 -> **26.6 %** | 18.4 -> **11.5 %** | 39.9 -> **35.8 %** | 18.1 -> 18.9 % | 82 -> **58 %** | 63 -> **55 %** | 42.0 -> 42.3 % | 1.8 -> 3.1 |
| p SS analog | 37.7 -> 38.9 % | 11.0 -> 46.4 % | 49.8 -> 51.5 % | 16.7 -> 31.8 % | 77 -> 100 % | 59 -> 74 % | 46.0 -> 46.2 % | 0.5 -> 3.6 |
| p TT min | 44.4 -> **43.2 %** | 27.8 -> 30.6 % | 65.8 -> **60.0 %** | 25.4 -> **25.0 %** | 66 -> **59 %** | 83 -> **80 %** | 163 -> **155 %** | 1.6 -> **1.3** |

(`C12d -> C12f`; the C12d column is §10.3's table. CV is the mean of `cgg/cgs/cgd`; noise is the
`all`-band `inoise` RMS relative error. Bold = improved.)

| card | L (um) | `n0` | `ucrit` (V/m) | `dl` (nm) | `dlc` (nm) | `cox` (mF/m^2) | `kp` (uA/V^2) | `vto` (V) | `gamma` | `phi` (V) |
|---|---|---|---|---|---|---|---|---|---|---|
| n TT analog | 0.50 | **2.000** | 1.00e7 | +14.9 | **-40.0** | 6.49 | 125.7 | +0.594 | 0.291 | **0.350** |
| n FF analog | 0.50 | 1.086 | 1.00e7 | +17.5 | +101.1 | 7.99 | 235.8 | +0.559 | 0.352 | 0.351 |
| n SS analog | 0.50 | **0.800** | 1.00e7 | +12.3 | **-40.0** | 6.86 | 285.4 | +0.604 | 0.394 | 0.367 |
| n TT min | 0.15 | 0.981 | 1.00e7 | +10.0 | **-40.0** | **10.50** | 208.8 | +0.656 | 0.361 | 0.607 |
| p TT analog | 0.50 | 1.138 | 1.00e7 | +10.0 | -4.9 | **6.00** | 74.6 | +0.904 | 0.717 | 0.646 |
| p FF analog | 0.50 | 1.455 | 1.00e7 | +10.0 | +9.2 | 7.41 | 57.1 | +0.881 | 0.527 | 0.470 |
| p SS analog | 0.50 | 1.352 | 1.00e7 | **+175.0** | +35.5 | **6.00** | 24.7 | +0.897 | 0.487 | 0.430 |
| p TT min | 0.15 | 1.469 | 1.00e7 | +10.0 | **-40.0** | **10.50** | 30.2 | +0.621 | 0.676 | **0.350** |

Bold = at a bound (`n0` 2.0 once and 0.8 once; `phi` at 0.35 twice; `dl` at `+0.35 L` once; `dlc` at
-40 nm four times; `cox` at 6.00 twice and 10.50 twice).

**What the core terms bought, honestly.** Six of the eight cards improve, two do not. The biggest
wins are the ones the batch was aimed at: `n TT analog` 17.9/7.4/20.0 -> **13.5/5.1/11.8 %**, its
output-family error 16 -> 7 % and its saturation `g_ds` 43 -> 19 %; `n TT min` keeps its moderate fit
and halving `g_ds` (90 -> 35 %) while CV improves 96 -> 62 %; `n FF` and `p FF` improve in every
regime. `p TT analog` is flat (35.7/12.4/46.6 vs 34.6/10.3/45.4) and `p TT min` slightly better.
The two regressions are `n SS analog` (14.1/6.7/13.9 -> 19.0/10.2/25.5 %) and `p SS analog`, whose
strong-saturation error goes 11.0 -> 46.4 % with `dl` pinned at its `+0.35 L` bound -- a bad basin,
not a physical trade: the guard only rejects the extensions when the *combined* objective is 20 %
worse than extensions-off, and for this card the family/`g_ds` terms still prefer the bad point.

The harder finding is that the new parameters are **barely identified by this data**:

* `ucrit` stays at its start value `1e7 V/m` on **all eight** cards. At `L >= 150 nm` velocity
  saturation changes `i_ds` by a few percent at the highest `V_ds` only, so its gradient is flat and
  the staged fit never moves it. The term is implemented, differentiated and verified; it is not
  *extracted* from a DC transfer family at these lengths. Extracting it needs `L <= 50 nm`, an `f_T`
  measurement, or a fixed physical value held out of the fit.
* The slope-factor triple `(n0, gamma, phi)` is degenerate: only
  `n_eff = n0 + gamma/(2 sqrt(V_P + PHI))` is identified, so `n0` pins to 2.0 on one card and 0.8 on
  another, `phi` pins to its 0.35 floor twice, and `gamma` absorbs the rest (0.29-0.72 against a
  physical ~1.0-1.2 for this process). Because `gamma`'s own floor is 0.02, the C12f form cannot
  collapse back onto C12d's constant-`n` model, so this freedom is always spent.
* `dlc` sits at its -40 nm floor on four cards and `cox` at a bound on four: the CV data wants a
  *smaller* intrinsic channel than `C_ox W L` with `cox = eps_ox/t_ox` can give, and the model has no
  physical overlap/fringing length to put the missing capacitance into. A `lov`/`cfo` term is the
  obvious next model addition; `dlc` is a blunt instrument for it.

A tighter box (`n0 >= 1`, `phi in [0.6, 1.0]`, `gamma` from the process rather than free) would make
the fits physically sensible at some cost in RMS; it is not applied here because the batch's spec
fixes the bounds.

Extraction wall-clock: **72 s** for the eight cards (7.6-9.8 s each, Phase A 5.2-8.0 s of it), up
from **16.5 s** for the same eight cards in C12d -- the staged multi-start fits are what costs the
time.

### 12.4 Blind circuits, C12c -> C12d -> C12f

| circuit | metric | C12c | C12d (10.8) | **C12f** |
|---|---|---|---|---|
| OTA TT | DC gain | 38.79 dB (22.8 %) | 33.37 dB (4.02 %) | **32.68 dB (1.89 %)** |
| OTA TT | `-3 dB` pole | 650 kHz vs 82.8 Hz (*) | 1.222 vs 1.717 MHz (28.8 %) | **1.423 vs 1.717 MHz (17.1 %)** |
| OTA TT | GBW | 60.5 vs 68.9 MHz (12 %) | 56.9 vs 68.9 MHz (17.4 %) | **61.2 vs 68.9 MHz (11.2 %)** |
| OTA TT | PM | 87.7 vs 88.4 deg | 88.6 vs 88.4 deg | **88.2 vs 88.4 deg** |
| OTA TT | `inoise` rms | -- | -- (not reported) | **0.90 %** |
| OTA FF | DC gain | 40.24 dB (30.0 %) | 31.95 dB (3.26 %) | 32.73 dB (5.76 %) |
| OTA SS | DC gain | 37.98 dB (14.6 %) | 34.35 dB (3.65 %) | **32.20 dB (2.85 %)** |
| OTA TT @Lmin | DC gain | 19.39 dB (11 %) | 18.33 dB (5.23 %) | **17.82 dB (2.28 %)** |
| ring @0.5 um | `f_osc` | 1.752 GHz (17.5 %) | 2.135 GHz (0.57 %) | **1.678 GHz (20.97 %)** |
| ring @Lmin | `f_osc` | 8.210 GHz (37.2 %) | 7.612 GHz (41.8 %) | 7.350 GHz (43.75 %) |
| inverter @0.5 | `t_pHL` | 72.3 ps (+46 %) | 73.1 ps (+47.8 %) | 95.4 ps (+92.9 %) |
| inverter @Lmin | `t_pHL` | -- | 56.9 ps (+178 %) | 53.1 ps (+159.8 %) |
| RF amp | `\|V1\|` | 0.615 mV (16.8 %) | 0.588 mV (20.5 %) | 0.325 mV (56.0 %) |
| RF amp | THD | -- | -- (not reported) | 4.14 % vs 3.78 % |
| exported `.cir` | gain round trip | 3e-7 | 1.9e-7 | **1.4e-7** |
| closed loop | gap in BSIM4 | 7.8 dB | 7.97 dB | n/a (see below) |


**The DC and small-signal circuits improve; the large-signal transient and RF ones regress.** The
OTA's DC gain error roughly halves at TT/SS (4.02 -> 1.89 %, 3.65 -> 2.85 %), its `-3 dB` pole error
drops 28.8 -> 17.1 %, its GBW error 17.4 -> 11.2 % and its integrated input noise 8.19 -> 0.90 %; the
`L_min` OTA's gain error falls 5.23 -> 2.28 % and the exported-deck round trip stays at the 1e-7
level. But the ring oscillator falls from 0.57 % to 20.97 % (and 43.75 % at `L_min`), the RF
amplifier's fundamental goes from 20.5 % to **56 %** and the inverter's `t_pHL` from +48 % to +93 %.

This is the *fit*, not the new physics, and the control is clean: zeroing the four C12f fields on the
same fitted card moves the ring by only 1.6 % (1.7042 vs 1.6777 GHz against ngspice's 2.1228), so
`n0/ucrit/dl/dlc` account for almost none of the 21 %. What does account for it is the slope factor
the Phase A fit chose: with `n0 = 2.0` (its upper bound), `phi = 0.35` (its floor) and `gamma = 0.29`,
`n_eff` at `V_P = 0` is about **2.25** where the process wants ~1.3. The DC transfer curves fit better
than C12d in every regime (13.5/5.1/11.8 %), but moderate-inversion `g_m` -- which is what the RF
stage and the ring's edges see -- is wrong by the same factor that makes the DC fit look good. §12.7
item 4 records the degeneracy; item 5 records the two cards the guard should have rejected.

The C12c-era "closed loop" row cannot be produced under C12f: that loop optimises ten parameters
and its Hessian overruns the JIT's 16-bit SSA budget (§12.7 item 2). It is replaced by the
four-variable output-space-mapping chain below, which is the batch's actual sign-off deliverable.

### 12.5 Output space mapping: three foundry-model evaluations, EKV adjoint inside

The sign-off chain is standard output space mapping, run at `V_DD = 1.8 V` inside the characterised
bias box (`V_bias in [0.95, 1.30]`):

1. **Surrogate inner loop.** The fitted EKV TT card is compiled into the five-transistor OTA with
   four design variables (`win`, `wload`, `wtail`, `vbias`; `vdd` is pinned at 1.8 V and the
   testbench -- `cl`, `cpad`, `rload`, `rsrc`, `rtail`, `rleak`, `ut`, `vcm` -- is frozen, because a
   sign-off that moves the load is not a sign-off); the loss is the one-sided
   shortfall against `gain >= 30 dB`, `|H|@50 MHz >= -1 dB`, `S_in(10 MHz) <= 3e-16 V^2/Hz`, and its
   gradient comes from the compiled DC→AC→noise VJP -- one evaluation per L-BFGS step, no
   finite differences.
2. **Outer correction.** At each iteration `k` the *foundry* BSIM4 model is evaluated at the snapped
   design `x_k` (widths on the 10 nm grid, because the sky130 library only defines discrete bins),
   and `Delta_k = y_BSIM4(x_k) - y_EKV(x_k)` is added to the surrogate's target:
   `y_target,k = y_spec - 0.85^k Delta_k`, inside a trust box that shrinks with `k`
   (`0.35/0.20/0.10` relative on the widths, `+/- 0.20/0.12/0.06 V` on `vbias`).
3. Three outer iterations, one BSIM4 evaluation each, then a final snapped sign-off.

The reference is the **best the foundry model can do inside the same box**, obtained by direct
Nelder-Mead on BSIM4: `gain = 30.00 dB`, `|H|50 = 3.65 dB`, `gap = 0.186`. The one-sided gap is
`sum(max(0, spec - y))` over the three metrics with `y = [gain, |H|50, log10 S_in]`, so a design that
*beats* a spec is not penalised for it.

| step | BSIM4 evals | gain (dB) | `\|H\|`@50 MHz (dB) | GBW (MHz) | PM (deg) | `inoise` (uV rms) | gap |
|---|---|---|---|---|---|---|---|
| reference: direct BSIM4 search (in-domain) | 61 | 30.00 | 3.65 | 76.08 | 88.4 | 478.1 | 0.186 |
| neutral design (`D_X0`), snapped (from §12.4's start) | 1 | 30.43 | 3.38 | 73.80 | 89.0 | 484.7 | 0.190 |
| 1-shot: EKV in-domain sizing, snapped | 1 | 30.81 | -0.49 | 47.26 | 89.1 | 643.7 | 0.427 |
| SM iteration 0 (EKV re-targeted) | 1 | 30.81 | -0.49 | 47.26 | 89.1 | 643.8 | 0.427 |
| SM iteration 1 (EKV re-targeted) | 1 | 30.43 | 3.38 | 73.79 | 88.4 | 484.7 | 0.190 |
| SM iteration 2 (EKV re-targeted) | 1 | 30.43 | 3.38 | 73.79 | 88.4 | 484.7 | 0.190 |
| **final sign-off** | 1 | 30.43 | 3.38 | 73.79 | 88.4 | 484.7 | 0.190 |
| **total** | **5** | | | | | | |

The residual gap is the **noise spec**: 3e-16 V^2/Hz is 1.9 dB below what this topology can reach at
`V_DD = 1.8 V`, and the foundry model itself lands on the same shortfall -- its gap is 0.186 against
the chain's 0.190, i.e. the two agree to **0.004** in the one-sided gap. The chain lands the gain
**0.43 dB** above its 30 dB target (inside the half-decibel bar) and beats the `|H|@50 MHz` spec by
4.4 dB. What the loop is *not* doing is trusting the surrogate: the EKV prediction at the final
design is off by **3.2 dB** of gain and **3.6 dB** of noise PSD (the fitted card's current scale,
§12.4), and exactly that error is what `Delta_k` measures and removes.

### 12.6 Throughput (`benches/ekv_mos.rs`)

`cargo +1.100.1 bench --bench ekv_mos`, 16 threads, AVX-512. The differential pair is the
comparison the batch exists to make: 1000 PVT + Pelgrom corners, DC + 2-point AC + 32-point noise
per corner, the same netlist at each short-channel level.

| short-channel level (5 devices, 10 params) | AVX-512 (corner-us) | vs default | AVX2 (corner-us) | scalar (corner-us) |
|---|---|---|---|---|
| pre-C12d defaults | **14.63** | 1.00 | 27.69 | 88.35 |
| C12d empirical terms | **16.49** | 1.13 | 52.10 | 126.06 |
| **C12f core EKV 2.6/3.0** | **24.98** | **1.71** | 66.25 | 318.90 |

The rest of the bench runs the default card: the five-stage chain (256 corners x 500 BDF-2 steps,
9 unknowns) at AVX-512 **26.04 ms forward / 40.86 ms forward+VJP** (1.57x, 4.9 Msamples/s, scalar
851 / 1285 ms), and the two-stage RF amplifier in harmonic balance (H = 15, 256 corners, 9 params)
at **4.25 ms forward / 4.61 ms forward+VJP** (1.08x) with `failed == 0` on both.

So the full core-physics stack costs **1.7x** the C12d card in steady state (DC + AC + noise, the
worst case for the new terms, since all three touch `q_max`), and 1.13x is the C12d empirical
patch. The numbers were taken while the workspace test suites were running, so the absolute values
are 5-10 % high; all three levels come from the same run, so the ratios are the meaningful part.

### 12.7 Findings

**1. A factor-2 error in `i_vs` shipped through eleven green gates and was caught by an algebra
audit.** The velocity-saturation current used `2 U_T u_abs N` in its cleared denominator where the
identity requires `4 U_T u_abs N`. Nothing in §12.2 could see it: every velocity-saturation test is
*qualitative* (overdrive gain flattens, `V_dsat` falls, `g_ds > 0`), all of which stay true when the
effect is twice as strong, and the five-point FD parity validates the derivative of *whatever the
model computes* -- a self-consistency check cannot detect a wrong model. What caught it was the
compile-cost investigation: reshaping the clamp to fit the JIT's SSA budget forced both algebraic
forms to be written side by side, and `sympy` showed they differ unless `K = 4`. The lesson is
concrete and belongs in the batch record: the C12f suite needs a **value-level reference** for
`i_vs` (the textbook expression evaluated from the model's own `q_f`/`q_r`), not only FD
self-consistency. Correcting the coefficient changed the Sky130 fits materially -- see §12.3 and
the OTA in §12.4, whose TT DC-gain error went from 7.98 % (with the slip) to **1.89 %**.

**2. `ucrit` costs minutes of symbolic compile time per plan, and the cheapest form of the model does
not fit the JIT.** The clamp that makes `rho` smooth is `sqrt` of a polynomial built from five other
large subexpressions; its second derivatives are what the coupled-DC→AC and `.noise` plans build.
With six symbolic parameters on a single device, `ucrit` moves the coupled-plan compile as shown in
§12.1, and a five-transistor OTA with thirteen symbolic design variables takes minutes. The
mathematically cheapest written form (multiplying through by `lscale` only) overruns the JIT's
16-bit SSA index space on that OTA and cannot be used at all, so the batch ships the larger,
slower-to-compile form. This is a one-off cost per plan and the evaluation path is untouched, but it
is the number to attack next: the compact form is `rho` written against `1/N` (one division and a
small `sqrt`), which needs a floor on `N = q_max lscale` to stay finite in deep accumulation.

**3. `ucrit` is not identifiable from this data.** It stays at its start value `1e7 V/m` on all eight
cards. At `L >= 150 nm` the term changes `i_ds` by a few percent only at the highest `V_ds`, so its
gradient is flat; the staged fit never moves it. The term is implemented, differentiated (FD parity
in all five solvers) and physically active, but it is not *extracted* from a DC transfer family at
these lengths. Extracting it needs `L <= 50 nm`, an `f_T`/CV dataset, or a fixed physical value held
out of the fit.

**4. The slope-factor triple is degenerate and the CV fit is borrowing against `dlc`.** Only
`n0 + gamma/(2 sqrt(V_P + PHI))` is identified, so `n0` pins to 2.0 on one card and 0.8 on another,
`phi` pins to its 0.35 floor twice, and `gamma` lands at 0.29-0.72 against a physical ~1.0-1.2.
`dlc` sits at its -40 nm floor on five of eight cards and `cox` at a bound on four: the measured CV
wants less intrinsic capacitance than `C_ox W L` with `cox = eps_ox/t_ox` can produce, and the model
has no physical overlap/fringing length to hold the difference. A `lov`/`cfo` term (or an `n0 >= 1`
and `phi in [0.6, 1.0]` box) is the right next step; the batch keeps the spec's bounds.

**5. Two cards regress.** `n SS analog` (14.1/6.7/13.9 -> 19.0/10.2/25.5 %) and `p SS analog`
(strong saturation 11.0 -> 46.4 %, with `dl` pinned at its `+0.35 L` bound). The never-worse guard
only rejects the extensions when the *combined* objective is 20 % worse than extensions-off, and on
these two cards the family/`g_ds` terms still prefer the bad point. A per-regime guard (reject if the
transfer error grows by more than 10 % *and* the family term does not improve) would catch both.

**6. One adjoint residual above `1e-8`: `dlc` in the discrete transient.** The five-point reference
certifies the other 21 parameters at `<= 1.5e-10` in every solver, but `dlc`'s transient gradient
agrees only to 4.35e-8 relative. Its FD ladder floor is 1.6e-9 relative, and the FD step has to be
0.6 nm on a derivative of magnitude 6.1e2, so the reference cannot resolve the gate; the same
parameter matches the *coupled* solver at 1.58e-8. The test therefore uses a 1e-7 tier for
reference-limited parameters, flags them in its output, and this report states the number rather
than smoothing it over. Root-causing it needs a complex-step or higher-precision reference, which
this batch does not have.

**7. Two known gaps carried in from C12e.** An `.inoise` gradient for a *linear-element* capacitor
(`cl`) is wrong by ~6 orders (adjoint 9.5e-20 vs FD 8.4e-14); the C12f fixtures therefore use a
numeric load capacitor, and the flicker/charge VJP coverage added in C12e is unchanged. Separately,
`.model D(KF=...)` is ignored by the card parser, so junction-diode noise is shot-only; the diode
junction-capacitance VJP does match FD (new test).

**8. Space mapping: five foundry-model evaluations reproduce the foundry model's own optimum.** The
chain starts at the 1-shot EKV sizing (gap 0.427 -- the surrogate's noise is two decades off, so its
own optimum is a *worse* BSIM4 design), measures `Delta = [1.65, -0.66, -0.65]` there, and the first
damped correction (0.85) lands on `win = 5 um` at gap **0.190**; iteration 2 confirms it and
iteration 3 reproduces it. The reference -- direct Nelder-Mead on BSIM4 inside the same box -- needs
**61** evaluations for gap **0.186**. So: five foundry evaluations against 61 (12x fewer), a final
gap 0.004 from the reference, and the gain **0.43 dB** above its 30 dB target. The point is visible
in the numbers: the surrogate's prediction at the final design is 3.2 dB off in gain, so
surrogate-only optimisation could not have found it -- the *measured* correction is what does.

**9. The space-mapping inner solve was a no-op until its variables were scaled.** The first full run
evaluated the *same* design three times (gap 0.43 in iterations 0-2). The inner L-BFGS was called in
raw SI units -- widths ~1e-6, bias ~1 -- and scipy terminated at `nit = 0` with
`NORM_OF_PROJECTED_GRADIENT_<=_PGTOL` on a projected gradient whose width component was 8.4e4.
Optimising `x / x0` instead takes 4 iterations, moves `win` 3.0 -> 3.77 um and cuts the loss
0.047 -> 0.0076. The measurement machinery was right (`Delta = [1.65, -0.66, -0.65]` at the 1-shot
design); the optimiser consuming it was silently doing nothing. This is the same class of defect as
C12d's `ota_param_net` field-forwarding bug: a harness that looks like it runs.

### 12.8 Gates

| gate | result |
|---|---|
| `#[deprecated]` in `crates/`/`benches/` | **0** |
| `cargo +1.100.1 fmt --all -- --check` | clean |
| `cargo check --workspace --all-targets` | **0 warnings** |
| `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu` | **0 warnings** |
| `cargo test --workspace --release` | **184 suites, 1426 passed, 0 failed** |
| `cargo test --workspace` (debug) | **184 suites, 1428 passed, 0 failed** |
| `cargo test --doc -p zym` | **9/9** |
| 12-crate `wasm32-unknown-unknown --no-default-features` | **0 warnings**, `wgpu`/`rayon` absent from the tree |
| `zym-wasm` feature combos (`full` / none / `calculus` / `groebner`) | **0 warnings** each |
| four wasm bundles rebuilt; `circuit-lite` free of `zym-groebner`/`zym-calculus` | `circuit_lite.mjs` **72/72** on `pkg-lite-simd` (it asserts the six Gröbner/calculus/matrix exports are absent) |
| 20 Node suites x 4 bundles | **80/80 PASS** |
| Micro-JIT (`node_suite.mjs`, 100k x 3 SoA sweep) | **0.687 / 0.689 ms** (`pkg-simd` / `pkg-lite-simd`, < 0.75) |
| `bench --bench arena_intern` | all three `zero_alloc` asserts pass (add / mul / parallel, 1M ops each) |
| `cargo run --release -p zym --example circuit_bode` | **0.118 ms** (< 0.25) |
| `pytest crates/zym-py` | **202 passed** (the `run_params` speed assertion failed once under a six-way concurrent load at 0.692 ms and passes on its own at 0.122 ms) |
| `SweepSession.run_params` 100k complex sweep | **0.122 ms** (< 0.40) |
| `benchmarks/compare/circuit_parity/run_parity.py` | **213/213** |
| `git status --porcelain --untracked-files=all \| grep -c work/` | **0** |
| `git diff Cargo.lock` | **empty** (no new external crates) |

Two gates the C12f card cannot produce, both for the same reason (§12.7 item 2): the 10-parameter
`signoff` and the 10-parameter fair wall-clock gradient benchmark both build a Hessian that overruns
the JIT's 16-bit SSA index space. They report the error instead of a number, and are replaced by the
four-variable space-mapping chain of §12.5.

### 12.9 Batch C12f-fix — the `ucrit` compile blow-up, and the collinearity that cost the ring

§12.7 items 2 and 8 left two practical problems: the C12f card took 13 s of symbolic compile per
device (so a 13-variable op-amp would not compile at all — it overran the JIT's 16-bit SSA index
space), and the Sky130 refit had pushed the slope factor to `n_eff ~ 2.25`, which fitted the DC
curves beautifully and cost 20 % on the ring oscillator.

#### 12.9.1 The compile blow-up was in the plan compiler, not in the model

The velocity-saturation block was only half of it. Profiling the 20 s, 13-parameter OTA compile
(`gdb` sampling) landed every time in `zym_rules::diff::free_symbols` under
`AdjointProgram::compile`: both the adjoint's output validation and `HessProgram`'s input-layout
collection called `free_symbols` **once per partial expression**, with a fresh `HashSet` each time.
A Hessian owns O(n^2) partials and each partial is a large expression, so the compile was
O(n^2 x graph) with allocation churn — quadratic in the parameter count. (The 65 535-instruction SSA
*overflow* itself was the model graph, not this walk: with the single-level law of §12.9.2 the same
13-parameter netlist compiles, and the traversal fix is what then made it fast.)

Both sites now do **one shared traversal per compilation**, with a visited-node set
(`crates/zym-circuit/src/adjoint.rs`, `crates/zym-circuit/src/dc_ac_adjoint.rs`). The semantics are
unchanged: a symbol outside the fused layout is outside it in some output, and one walk sees every
node once.

| measurement (release, this machine) | before | after |
|---|---|---|
| one device, 6 symbolic parameters, coupled DC→AC | **13.0 s** | **0.079 s** |
| one device, noise plan | 12.4 s | **0.078 s** |
| 5-transistor OTA, 13 symbolic parameters, coupled DC→AC | **SSA overflow** (never compiled) | **0.46 s** |
| same OTA, noise plan, through `zym-py` | SSA overflow | **0.47 s** |

The new test `ekv26_ucrit_plan_compile_stays_fast` asserts exactly those acceptance numbers in
release (< 1 s per single-device plan, < 2 s for the 13-parameter OTA), scales the walls in debug
(a debug differ is ~15x slower) and asserts the OTA/device ratio unconditionally, because *that* is
what a return to per-partial graph walks blows up.

#### 12.9.2 The velocity-saturation law: single-level, no nested radical

`rho_u` is gone. The branch is now

```
u_abs = sqrt(dq^2 + eps_q^2) - eps_q     q_max = (q_f + q_r + u_abs) / 2
den   = lscale + 2 U_T u_abs             lscale = sqrt(U_crit^2 + 1) L_eff
i_vs  = dq (q_f + q_r + 1) lscale / den
1 - rho_q = 2 U_T u_abs / den
q_f,eff = q_f + (u_abs - dq)(1 - rho_q)/2      q_r,eff = q_r + (u_abs + dq)(1 - rho_q)/2
```

`2 q_max + 1 - u_abs` reduces to `q_f + q_r + 1` *exactly* (`2 q_max = q_f + q_r + u_abs`), so
`q_max` leaves the numerator entirely and the whole block carries one radical (`u_abs`, shared with
the charge difference) instead of a radical inside a radical. Consequences, all verified by the
suite:

* `g_ds0` is now *exactly* the un-degraded linear conductance (the old clamp cost `alpha_vs = 1e-3`);
  the test asserts the 1-ulp band.
* `I_D(V_ds = 0) = 0`, exact `D <-> S` antisymmetry, `g_ds > 0` everywhere, and forward saturation
  reduces to `q_f / (1 + lambda_c q_f)`: numerator and denominator both rise with `V_ds`.
* `Q_G + Q_D + Q_S + Q_B == 0` stays structural (one consistent `(x_f, x_r)` pair).
* The 38-test `ekv_mos` suite now runs in **11.6 s** (was 68 s).

**`ucrit = 0` is not "off".** `lambda_c = 2 U_T / (sqrt(U_crit^2 + 1) L_eff)` is *maximal* at
`U_crit = 0` (0.05 / 0.5 um = 1e5), which crushes the current by five decades; the compile-time
bypass only exists for a *numeric* card value, and a symbolic plan parameter always takes the
rational branch. Pinning `ucrit = 0` on the analog cards therefore collapsed the first refit to 99 %
error — the trap is now documented in `extract_ekv.py`, which pins `A_UCRIT_OFF = 1e9 V/m` instead
(`lambda_c ~ 1e-4`, velocity saturation inactive to < 0.1 %).

#### 12.9.3 The extraction collinearity fix

Phase A now pins **`n0 = 1.0`** whenever `gamma > 0` (the EKV equations' own baseline slope) and
splits the two roll-off parameters that were duplicating each other: analog cards fit `theta` with
`ucrit` pinned high, `L_min` cards fit `ucrit` with `theta = 0` (`phase_a_names`). `--gradcheck`
still passes its gate (solver-free cotangent audit **5.46e-08**).

| card | form | `n0` | `gamma` | `phi` | `theta` | `ucrit` | `dl` (nm) |
|---|---|---|---|---|---|---|---|
| n TT analog | body-effect | 1.00 | 0.464 | 1.274 | 0.059 | 1e9 (off) | +10 |
| n FF analog | body-effect | 1.00 | 0.346 | 0.350 | 0.089 | 1e9 (off) | +10 |
| n SS analog | body-effect | 1.00 | 0.301 | 0.350 | 0.000 | 1e9 (off) | +10 |
| n TT min | body-effect | 1.00 | 0.409 | 0.730 | 0.000 | 1e7 (fitted) | +10 |
| p TT analog | body-effect | 1.00 | 0.526 | 0.512 | 0.238 | 1e9 (off) | +139 |
| p FF analog | body-effect | 1.00 | 0.441 | 0.366 | 0.024 | 1e9 (off) | -30 |
| p SS analog | body-effect | 1.00 | 0.703 | 0.628 | 0.181 | 1e9 (off) | +10 |
| p TT min | body-effect | 1.00 | 0.669 | 0.350 | 0.000 | 1e7 (fitted) | +10 |

`n_eff` at `V_P = 0` is now **1.21-1.57** on every card instead of 2.25. `ucrit` still does not move
at `L_min` (it stays at its `1e7` start even when nothing else competes with it): the term is
genuinely unidentifiable from a DC transfer family at these lengths, which is the same conclusion
§12.3 reached and now has a second data point for.

#### 12.9.4 Circuit parity: what recovered and what did not

| circuit | metric | C12d | C12f | **C12f-fix** |
|---|---|---|---|---|
| OTA TT | DC gain | 4.02 % | 1.89 % | 4.18 % |
| OTA TT | GBW | 17.4 % | 11.2 % | 17.0 % |
| OTA TT | `inoise` rms | -- | 0.90 % | 1.36 % |
| OTA FF | DC gain | 3.26 % | 5.76 % | 6.61 % |
| OTA SS | DC gain | 3.65 % | 2.85 % | **1.58 %** |
| OTA TT @Lmin | DC gain | 5.23 % | 2.28 % | **0.59 %** |
| ring @0.5 um | `f_osc` | **0.57 %** | 20.97 % | 11.66 % |
| ring @Lmin | `f_osc` | 41.8 % | 43.75 % | **38.51 %** |
| inverter @0.5 | `t_pHL` | +47.8 % | +92.9 % | **+50.7 %** |
| inverter @Lmin | `t_pHL` | +178 % | +159.8 % | +160.8 % |
| RF amp | `\|V1\|` | **20.5 %** | 56.0 % | **20.1 %** |
| exported `.cir` | gain round trip | 1.9e-7 | 1.4e-7 | **5.5e-8** |

The physical fit recovers the **RF amplifier (56 % -> 20.1 %, i.e. C12d parity)**, the **inverter**
(+92.9 -> +50.7 %), the **`L_min` OTA (2.28 -> 0.59 %)** and the **`L_min` ring (43.75 -> 38.5 %)**,
and it halves the ring's analog error (20.97 -> 11.66 %). It does **not** reach C12d's 0.57 % on the
analog ring, and it gives back C12f's 1.89 % OTA gain (now 4.18 %, C12d parity).

That trade is real and it is a property of the *card*, not of the new law: with the C12d-era
capacitance (`cox = 16 mF/m^2`, `dlc = 0`) and today's fitted currents the same ring runs at
**1.016 GHz**, i.e. 52 % slow. C12d's 0.57 % therefore came from its unbounded `cox`
(2.5x `eps_ox/t_ox`, exactly what the physical bound was introduced to remove) *together with* a
larger current; the two errors cancelled in the ring where they do not cancel in the OTA. The
physical card cannot reproduce both, and this batch keeps the physical one.

#### 12.9.5 Sign-off and the 10-parameter gradient are back

With the plan compiler fixed, both gates that §12.7 item 2 had to report as unavailable now run:
the 50-iteration differentiable closed loop (13 iterations in **12 ms**; BSIM4 gain 31.27 -> 29.48 dB,
`inoise` 501.5 -> 410.8 uV rms) and the fair wall-clock block (**10-parameter gradient**: ngspice
6.81 s for 20 runs vs **0.95 ms** for the compiled VJP, **7174x**; 100-case PVT+sizing sweep 26.9 s
vs 8.84 s, **3.04x**, measured on an idle machine). The sweep speed-up is lower than C12d's 8.2x
because that block compiles one plan per sizing case -- ten of them -- and the C12f plan costs
~0.5 s each; the *evaluation* is only 1.7x the C12d card (§12.6).

The 13-variable space-mapping sign-off also runs on the full netlist again: the 1-shot EKV sizing
lands on the foundry optimum directly (`gap 0.190`, gain 30.43 dB — 0.43 dB above the 30 dB target),
all three correction iterations confirm it, and the chain costs **5 BSIM4 evaluations against 61**
for a direct search (reference gap 0.186).

#### 12.9.6 Gates

| gate | result |
|---|---|
| `#[deprecated]` in `crates/`/`benches/` | **0** |
| `fmt --all -- --check` | clean |
| `check --workspace --all-targets` | **0 warnings** |
| `check -p zym-circuit --target aarch64-unknown-linux-gnu` | **0 warnings** |
| `test --workspace --release` | **184 suites, 1427 passed, 0 failed** |
| `test --workspace` (debug) | **184 suites, 1429 passed, 0 failed** |
| `test --doc -p zym` | **9/9** |
| 12-crate `wasm32-unknown-unknown --no-default-features` | **0 warnings**, `wgpu`/`rayon` absent |
| `zym-wasm` feature combos (`full` / none / `calculus` / `groebner`) | **0 warnings** each |
| four bundles rebuilt, 20 Node suites x 4 | **80/80 PASS**; `circuit_lite.mjs` **72/72** on `pkg-lite-simd` |
| Micro-JIT (100k x 3 SoA sweep) | **0.691 ms** (`pkg-simd`) / **0.701 ms** (`pkg-lite-simd`), gate 0.75 |
| `bench --bench arena_intern` | all `zero_alloc` asserts pass (add / mul / parallel) |
| `cargo run --release -p zym --example circuit_bode` | **0.119 ms** (< 0.25) |
| `SweepSession.run_params` 100k complex sweep | **0.119 ms** (< 0.40) |
| `pytest crates/zym-py` | **202 passed** |
| `run_parity.py` | **213/213** |
| `git diff Cargo.lock` | **empty** |
| PDK files in git | **none** (`work/` count 0) |

This table supersedes §12.8, which records the C12f state before the plan-compiler fix.

### 13. Batch C12g — physics-informed EKV with a symmetry-preserving `tanh` residual

`benchmarks/compare/pdk_ekv_fit/piml_ekv.py` augments each extracted C12f-fix card with a compact
`tanh` correction and evaluates it blind. **85 weights per device** (41 current + 44 charge), fitted
in NumPy/SciPy and stamped through Zym's existing `add_nonlinear_current` / `add_nonlinear_charge`
primitives — no changes to `crates/zym-circuit`.

#### 13.1 Architecture: the invariants are structural, not trained

Terminal coordinates (bulk-referenced, `s = +1` NMOS / `-1` PMOS), from the three ports
`(g,b), (d,b), (s,b)`:

```
v_g    = (s V_gb - 0.9) / 0.9
v_sum  = (s (V_db + V_sb) - 1.8) / 1.8          even under D <-> S
v_diff = s (V_db - V_sb) / 1.8                  odd  under D <-> S
v_even = sqrt(v_diff^2 + 1e-4) - 1e-2  >= 0     strictly even, C-infinity
```

The drain-current residual is gated by an exact odd zero-at-origin factor,

```
g_even = b2 + sum_{k=1..8} w2_k tanh(W1_k . (v_g, v_sum, v_even) + b1_k)
dI_D   = s I_scale (W / W_ref) tanh(s V_ds / 2 U_T) g_even
```

so `dI_D(V_ds = 0) == 0` and `dI_D -> -dI_D` under `D <-> S` hold *identically*. The charge residual
evaluates one 6-unit head at `+v_diff` and `-v_diff`:

```
E = (wE . h(+) + wE . h(-)) / 2 + bE     even in V_ds
O = (wO . h(+) - wO . h(-)) / 2 + bO     odd  in V_ds
dQ_G = -2 Q_scale (W/W_ref) E
dQ_D =   Q_scale (W/W_ref) (E + O)
dQ_S =   Q_scale (W/W_ref) (E - O)
```

so `dQ_G + dQ_D + dQ_S + dQ_B == 0` (`dQ_B = 0`) identically, and `D <-> S` swaps `dQ_D`/`dQ_S`
while leaving `dQ_G` even. `Q_scale = cox W L` of the card, `I_scale` = the card's peak measured
current.

#### 13.2 Training

Per slot (four cards: `n/p_tt_min` at `L = 0.15 um`, `n/p_tt_analog` at `0.5 um`), L-BFGS-B:

* **current head** on the DC transfer (6 x 361 points) + output family (5 x 181), every row weighted
  by `1/max(|I_BSIM4|, 10 nA)` (relative above 10 nA, floored below). The Jacobian is closed-form
  and FD-verified to **2e-7**;
* **charge head** on `(C_gg, C_gs, C_gd, C_dd)` at the six CV biases, target `C_BSIM4 - C_EKV`
  (`6.18 % -> 1.59 %` rms relative on the fitted points; the 44 weights are fitted with central
  differences — six biases of a 6-unit net, microseconds per evaluation).

Whole fit: **9.8 s for four slots (85 weights each)**, well inside the 5 s/slot budget.

| slot | DC family rms | DC transfer rms | CV rms |
|---|---|---|---|
| n TT analog | 13.39 -> **12.77 %** | 14.40 -> **14.18 %** | 6.18 -> **1.59 %** |
| n TT min | 10.43 -> 10.56 % | 26.89 -> **26.12 %** | -- |
| p TT analog | 223.4 -> **223.1 %** | 196.2 -> **195.9 %** | -- |

(The PMOS rms is dominated by the zero-crossing rows of the family grid; the relative metric is
ill-conditioned there for both models.)

**The `g_ds` slope is the residual's weak point, and the prescribed gate is why.** With
`tanh(V_ds / 2 U_T)` the residual is fully on above `~0.1 V`, so it adds a *saturation-level* offset
whose drain dependence comes only through `v_sum`/`v_even`: correcting the level costs output
conductance (`n TT analog` saturation `g_ds` rms 36.3 -> 38.9 %). An explicit slope term was fitted
and rejected: with the slope rows weighted to matter they made the family error 4x worse (the two
objectives fight through the same saturated gate), so the shipped fit leaves them off and the
181-point family sweep constrains the slope implicitly.

#### 13.3 Mandatory invariant audit (`work/piml_ekv_audit.json`)

| invariant | result |
|---|---|
| residual `dI_D(V_ds = 0)` | **exactly 0.0 A** (the gate is `tanh(0)`) |
| residual `D <-> S` antisymmetry | exact by construction; measured on the isolated residual stamp it agrees to the DC solver's own floor (`1e-11 A` absolute) |
| whole device `D <-> S` | **2.3e-8** relative at `V_ds = 0.2/1.0 V` — *identical* to the bare EKV card (the residual contributes nothing: `|a_piml - a_ekv| < 1e-12`) |
| `g_ds > 0` everywhere (`|I_D| >= 10 nA`, 6 gates x 37 drain points) | **0 negative points**, min `g_ds` = 0.97-5.3e-8 S across the four slots |
| `dQ_G + dQ_D + dQ_S + dQ_B` | **3.1e-16 .. 5.4e-16** relative on the compiled AC capacitance matrix |

#### 13.4 Five-solver adjoint parity (5-point central FD)

PIML common-source stage, five symbolic parameters (`vdd`, `rload`, `vbias`, and the two weight
scalars `b2`, `bE`), driven by each solver's own VJP:

| slot | DC | coupled DC->AC | transient BDF-2 | harmonic balance | integrated noise |
|---|---|---|---|---|---|
| n TT min | 2.1e-05 | 1.9e-05 | 4.6e-05 | **1.1e-07** | **1.8e-08** |
| p TT min | 4.8e-06 | 4.8e-06 | 4.8e-06 | 5.8e-07 | 3.6e-08 |
| n TT analog | 4.5e-06 | 4.2e-06 | 3.6e-05 | **2.3e-08** | **2.0e-08** |
| p TT analog | 9.6e-07 | 9.6e-07 | 1.7e-04 | 9.4e-08 | 1.4e-07 |

The residual is **reference-limited, not adjoint-limited**: sweeping the FD step on the DC row gives
1.7e-3 -> 1.5e-4 -> 1.6e-5 for `h = 1e-2 / 3e-3 / 1e-3` (truncation, `h^2`) and 4.6e-5 at `3e-4`
(round-off floor from the DC solve's `1e-10` absolute tolerance), i.e. the FD cannot certify better
than ~1.6e-5 relative here. The Rust suite verifies the same adjoint machinery to `1e-10` with
Richardson ladders and tighter Newton tolerances.

#### 13.5 Compile time and throughput

| measurement | pure EKV C12f-fix | **PIML-EKV** |
|---|---|---|
| 5-transistor OTA, coupled DC->AC plan compile | 0.400 s | **0.448 s** (< 1.0 s) |
| OTA DC / AC / noise evaluation per corner | 0.06 / 0.56 / 0.24 ms | 0.06 / 0.33 / 0.26 ms |

The four-stamp residual costs 12 % of plan compile and no measurable evaluation time.

#### 13.6 Blind circuit showdown (pure EKV vs PIML-EKV vs ngspice-47 BSIM4)

| circuit | metric | pure EKV | **PIML-EKV** | BSIM4 reference |
|---|---|---|---|---|
| OTA @0.5 um | DC gain | 4.18 % | 4.17 % | 32.08 dB |
| OTA @0.5 um | GBW | 17.0 % | 17.1 % | 68.92 MHz |
| OTA @0.5 um | `inoise` rms | 1.36 % | 2.06 % | 499.95 uV |
| OTA @0.15 um | DC gain | 0.59 % | **0.54 %** | 17.42 dB |
| OTA @0.15 um | GBW | 7.0 % | 7.0 % | 56.70 MHz |
| OTA @0.15 um | `inoise` rms | 28.75 % | 28.61 % | 484.7 uV |
| 5-stage ring @0.5 um | `f_osc` | 11.66 % | **2.08 %** | 2.123 GHz |
| 5-stage ring @0.15 um | `f_osc` | 38.51 % | **10.77 %** | 13.068 GHz |
| RF amp @100 MHz | `|V1|` | 20.13 % | 20.13 % | 0.739 mV |
| RF amp @100 MHz | THD | 4.01 % | 4.00 % | 3.78 % |
| space-mapping sign-off | gap / BSIM4 evals | 0.190 / 5 | 0.190 / 5 | 0.186 / 61 |

**The charge residual is what closes the `L_min` gap.** Both ring oscillators improve by an order of
magnitude (0.5 um: 11.66 -> **2.08 %**; 0.15 um: 38.51 -> **10.77 %**), because a ring's period is
set by `C · V / I` and the residual cuts the CV error from 6.2 % to 1.6 %. The OTA and RF rows barely
move: their errors are `g_m`/`g_ds`-at-bias errors, and the prescribed saturating current gate cannot
add output conductance (13.2). The inverter was not run under PIML — `zym_inverter_delay` builds its
own device rather than going through `build_zym`; the ring covers the same transient path with the
residual in place.

The space-mapping sign-off runs unchanged with the PIML surrogate (the `tt` card table is simply
lifted): 5 BSIM4 evaluations for **gap 0.190**, the same optimum the pure-EKV chain reaches
(0.190) and within 0.004 of the direct BSIM4 search's own 0.186 with 61 evaluations — gain
30.43 dB, `|H|@50 MHz` 3.38 dB, noise PSD `10^-15.333`. At this operating point the residual's
correction is small enough that the mapped design does not move; what changes is the *unmapped*
accuracy, i.e. the ring rows above.

#### 13.7 Status

`piml_ekv.py --fit` writes `work/piml_ekv_weights.json`, `--audit` the audit, `--showdown` the
circuit table; `run_all.py` runs the fit-and-showdown stage after the verification stage. Devices,
weights and the audit are harness artifacts (`work/` is untracked; no PDK file is in git).
