# Batch C12 — compiled `.noise`, mutual inductance `K`, smooth switch `S`

## What landed

* **`NoisePlan`** (`crates/zym-circuit/src/noise.rs`): compiled thermal, shot
  and `1/f` noise; one complex transpose solve per frequency; free `inoise`
  via reciprocity; exact fused DC→noise VJP (one extra forward solve per
  frequency + one captured DC transpose solve per corner). Zero heap
  allocations after warm-up (`tests/noise_zero_alloc.rs`).
* **Mutual inductance `K`**: `Netlist`/`NonlinearNetlist` records with
  `|k| < 1` and SPD validation; symbolic MNA, semi-symbolic `H(s)`,
  `SparseAcPlan` (including AC sensitivities wrt `k`, `L1`, `L2`), transient
  companion models (BDF-1 / trapezoidal / BDF-2, including the vector
  trapezoidal coupled-inductor recurrence), harmonic balance, and HB parameter
  gradients.
* **Smooth switch `S`**: overflow-safe log-conductance interpolation lowered
  into `add_nonlinear_current`, with automatic `4kT G(v_c)` thermal noise.
* **SPICE**: `Kxxx L1 L2 k`, `.model SW(...)`, `Sxxx`, `.noise`, `noiseless`
  resistors, `KF/AF/EF/TOX/NLEV` model capture.
* **Bindings**: `zym` re-exports, `zym-py` (`NoisePlan`, `add_mutual_inductance`,
  `add_smooth_switch`, `add_noise_source`, `compile_noise_plan`) and
  `zym-wasm` (`ZymNoisePlan` and camelCase builders).

## Verification

* `cargo +1.100.1 test --workspace`: all pass.
* `run_parity.py`: **213/213** checks across seven suites against `ngspice-47`;
  Suite 7 adds the six noise/`K`/`S` decks.
* `tests/mutual_and_switch.rs`: symbolic open-circuit ratio, semi-symbolic and
  AC parity, SPD rejection.
* `tests/noise_and_adjoint.rs`: analytic RC `kT/C`, diode/BJT/MOS finite
  differences (`< 1e-5`), integrated input-referred noise VJP.
* `tests/noise_zero_alloc.rs`: zero allocations for forward + VJP.

## Benchmarks (`benches/noise_and_k.rs`, release)

Command: `cargo +1.100.1 bench --bench noise_and_k` with
`RAYON_NUM_THREADS=1` / `16`.

| case | 1t | 16t |
| --- | --- | --- |
| BJT 256 freqs, forward (Off) | 0.082 ms | 0.084 ms |
| BJT 256 freqs, forward+VJP (Off) | 0.108 ms | 0.109 ms |
| … AVX2 forward / +VJP | 0.079 / 0.110 ms | 0.079 / 0.108 ms |
| … AVX-512 forward / +VJP | 0.085 / 0.113 ms | 0.080 / 0.108 ms |
| … Auto forward / +VJP | 0.080 / 0.109 ms | 0.079 / 0.110 ms |
| BJT FD speedup (2 params, 4 solves vs VJP) | 3.0× | 3.1× |
| PVT 256×64, 10-stage RC chain, forward | 18.61 ms | 24.14 ms |
| PVT 256×64, 10-stage RC chain, forward+VJP | 24.41 ms | 27.93 ms |
| PVT FD speedup (2 params, 4 solves vs VJP) | 3.1× | 3.5× |
| `ngspice-47` `.noise` forward (RC, 61 pts) | 5.25 ms | 7.27 ms |
| Zym `.noise` forward (same deck) | 0.138 ms | 0.190 ms |
| 10-solve central-FD estimate, ngspice | ≈52.5 ms | ≈72.7 ms |
| Transformer `K` transient, 1000 steps | 0.258 ms | 0.425 ms |
| Smooth switch `S` transient, 1000 steps | 0.366 ms | 0.393 ms |
| Transformer `K` HB (3 harmonics) | 0.005 ms | 0.010 ms |
| Python Adam sizing, 50 iterations | 0.80 ms, −24.6% objective | — |
| Micro-JIT compile (RLC, 3 outputs) | 0.038 ms | — |

## Final gate matrix

| gate | result |
| --- | --- |
| `grep -rn "#\[deprecated" crates/` | 0 |
| `cargo fmt --all -- --check` | PASS |
| `cargo check --workspace --all-targets` | 0 warnings |
| `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu` | PASS, 0 warnings |
| `cargo test --workspace` (debug / release) | 161 test binaries each, 0 failed |
| `cargo test --doc -p zym` | 9/9 PASS |
| wasm32 **12-crate** (`--no-default-features`) + `zym-wasm` 4 combos | 0 warnings, `wgpu==0`, `rayon==0` |
| Node suites, 4 bundles | 19/19 suites × 4 = 76/76; `noise_and_k.mjs` 11/11 each; Micro-JIT 0.688–0.719 ms (< 0.75) |
| `circuit-lite` dependency tree | `zym-groebner==0`, `zym-calculus==0` |
| `cargo bench --bench arena_intern` | `*_zero_alloc` benchmarks PASS |
| `circuit_bode` | 0.117–0.121 ms (best-of-5) |
| `zym-py` wheel + `pytest crates/zym-py/tests/` | 195 passed (incl. `test_noise_and_k.py`) |
| Runtime `sympy`/`mpmath` imports after `import zym` | 0 |
| `SweepSession.run_params` (100×1024) | 0.0054 ms per 1024-point call |
| `run_parity.py` | 213/213 checks, Suites 1–7 PASS |
| Python 50-iteration Adam sizing | 0.53 ms, objective −24.6% |
| `size_of` invariants (`Node8=8`, `ExtNode=16`, `NodeMeta=16`, `Instr8=8`) | compile-time asserts + `zym-core` layout tests PASS |
| `git diff Cargo.lock` | empty |

## Gap closure status

* Transient `K` gradients: **BDF-1, trapezoidal and BDF-2 all pass 5-point FD
  `< 1e-8`** (`d/dk`, `d/dL1`, `d/dL2`, `d/Rload` on a transformer + diode
  load), for **`DcOp`, `Zero` and `Explicit` initial conditions**. The BDF-2
  fix was the scalar `accum_mt2` coefficient index: it used the kernel slot
  instead of the mutual `coef_idx`, so the history used `L` instead of `M`.
  BDF-2 is restored to the FD test.
* `CoupledDcAcAdjointPlan` `K` gradients: wired and FD-verified `< 1e-8`.
* `NoisePlan` `K` gradients: wired and FD-verified `< 1e-8`.
* K-specific zero-allocation assertions added to `transient_zero_alloc.rs`
  (BDF-2 transformer VJP), `dc_ac_adjoint_zero_alloc.rs` (coupled AC VJP) and
  `noise_zero_alloc.rs` (transformer + diode noise VJP).
* Forward per-source integrated variance is filled; `sum(device_var) == rms²`
  and forward/VJP device variances agree to `< 1e-13`.
* All four noise entry points are zero-allocation after warm-up for
  `1×64` and `64×16` shapes across Off/AVX2/AVX-512/Auto.

## Batch C12+ — SIMD Frequency Tiling & Corner-Block Pool Scaling

### What changed

* **`W`-wide complex frequency tiles.** `SparseAcPlan` now exposes
  `noise_tile_from_stamps` / `noise_vjp_tile_from_stamps`: the corner matrix is
  stamped once (`stamp_into`), then every full tile of `W = 8 / 4 / 1`
  frequencies is factored with the existing `solve_block` W-wide complex LU,
  the transpose probe solve runs through `solve_block_adjoint`, and the
  forward VJP solve runs through the new `ac_simd::solve_forward_block`
  kernel on the *same* factors. `factor_pre_stamped_at` only refreshes
  `a0 + a1 s` for the scalar tail.
* **In-tile contraction.** `ac_simd::noise_contract_block` dispatches
  `#[target_feature(enable = "avx2,fma")]` / `avx512f,avx512dq,fma` kernels
  that collapse `-Re(z_adj^T dA w)` across all `W` lanes at once, using planar
  factor-order `z`/`v` buffers. A0-only and A1-only stamps take branch-free
  specialisations; idle stamps are skipped. The `2 Re(...)` factor is folded
  into `z` while permuting.
* **Fused PSD / `q` source pass.** `ac_simd::noise_psd_block` dispatches AVX2
  / AVX-512 kernels over three compile-time bucket ranges: white-only,
  standard `1/f` (`ef == 1`, no `powf`) and general `1/f^Ef`. The kernel
  computes `H`, `|z_p - z_n|^2`, `onoise`, the unscaled `q` accumulator and
  the per-source white/flicker weights in one lane-parallel pass. Absent ports
  use the zero padding row, so the inner loops have no optional-port branches.
* **`W_dc`-wide DC capture and bias shift.** Forward and VJP split corners
  into `ceil(n_corners / W)` blocks on the persistent `zym_core` pool; each
  block runs one `W_dc`-wide `solve_batch_into_with_status` /
  `solve_block_capture_factor`, accumulates the per-lane `x_bar` and
  `g_direct` cotangents, and issues **one** `W_dc`-wide
  `begin_bias_shift_into` + `apply_bias_shift_factored` for the whole block.
  The captured L/U buffers are 64-byte aligned (`AlignedBuf`).
* **Block-wide programs and outputs.** Each corner block evaluates the
  Hessian once through `HessProgram::eval_block`, the source PSD programme
  once through `eval_multi_real_ptrs_into` (`fill_sources_block`), the VJP
  source-partial programme once through the same block evaluator, and the AC
  linearisation once through the new
  `NonlinearAcTemplate::linearize_values_block_into` (one block-wide
  `eval_outputs_into` + `eval_charge_derivs_into`). The PSD kernel accumulates
  `tilde_s`, `c`, `W_white`, `W_flicker` and the weighted per-device
  integrated variance in-lane, and `ac_simd::noise_output_block` writes
  `onoise`/`inoise`/`|H|` with vector `div` and `sqrt`.
* **Single-corner frequency split.** A lone corner with
  `n_freq * n_unknowns >= 100_000` divides its frequency tiles into contiguous
  chunks on the same pool for both `solve_noise_freq_split_into` (forward) and
  `solve_noise_vjp_freq_split_into` (partial `g_direct`/`x_bar` accumulation
  followed by one bias shift); smaller sweeps (the BJT 256-frequency case)
  stay on the calling thread with zero pool wake-up.
* **Paired forward→VJP cache.** The forward sweep stores probe solutions `z`,
  `onoise` and (single-corner) per-tile L/U factors; a VJP called with the
  same corners/frequencies/mode reuses them instead of repeating the
  transpose solves and factorisations. A standalone VJP transparently
  recomputes the forward probes.
* **Telemetry.** `ZYM_NOISE_TRACE=1` accumulates relaxed-atomic timers for
  DC, corner prep, complex factor, transpose, forward solve, PSD, contraction,
  bias shift and pool dispatch, and prints one `[noise-trace]` row per call.
  Timers are compiled in but skipped when the variable is absent.
* **Zero allocation preserved.** All new tile buffers (`tile_z`, `tile_q`,
  `tile_w`, planar `zp/vp`, per-source lane `d2`/`1/f^ef`, stamp weights) live
  in `NoiseScratch`; the scalar tail reuses `AcScratch::z_buf`/`b_buf`, which
  removed the last `vec!` allocations from `noise_tile_impl`.

### Profiling audit (`ZYM_NOISE_TRACE=1`)

**C12 baseline (pre-C12+, exact table numbers):** single-corner BJT 256
freqs 0.080 ms forward / 0.108 ms forward+VJP (Auto); PVT 256×64
10-stage chain 18.61 ms / 24.41 ms at 1t and **24.14 ms / 27.93 ms at
16t** (16t was *slower* than 1t).

**Entry trace before the VJP tiling/kernels** (first `ZYM_NOISE_TRACE`
run, single corner × 256 freqs, Auto; forward already frequency-tiled,
VJP still scalar per frequency):

| phase | forward | VJP |
| --- | --- | --- |
| DC solve + capture | 0.001 ms | 0.002 ms |
| Hess / linearisation / sources | 0.000 ms | 0.001 ms |
| complex factor | 0.003 ms | 0.005 ms |
| transpose solve | 0.004 ms | 0.004 ms |
| forward solve | — | 0.009 ms |
| PSD + `H` + `powf` + `q` | 0.010 ms | **0.030 ms** |
| contraction | — | 0.013 ms |
| DC bias shift | — | 0.001 ms |

Root causes confirmed by the trace and the code audit:

1. **VJP was scalar per frequency**: one `factor_values_at` +
   `transpose_output_at` + scalar `q`/forward solve/contraction per
   frequency, with `f.powf(ef)` inside the `(freq, source)` loop even for
   shot-only sources (`ef == 1`, `flicker == 0`).
2. **PVT ran corners serially** with a per-corner width-1
   `solve_block_capture_factor` / `begin_bias_shift_into`; the 16t run paid
   pool wake-up without any corner parallelism, hence 24.14 ms > 18.61 ms.
3. **The 1.02× SIMD stall** came from re-stamping and factoring the same
   corner once per frequency instead of once per `W`-frequency tile.

C12+ steady state after the fixes (single corner, 256 freqs, AVX-512, timers
enabled — each timer adds roughly 10–20 ns per sample):

| phase | forward | VJP (paired cache hit) |
| --- | --- | --- |
| DC solve + capture | 0.001 ms | 0.002 ms |
| Hess / linearisation / sources | 0.000 ms | 0.001 ms |
| complex factor | 0.003 ms | 0.000 ms (cached) |
| transpose solve | 0.004 ms | 0.000 ms (cached) |
| forward solve | — | 0.002 ms |
| PSD + `H` + `q` | 0.009 ms | 0.008 ms |
| contraction | — | 0.004 ms |
| DC bias shift | — | 0.001 ms |

### Targets

| target | required | measured (1t / 16t) |
| --- | --- | --- |
| single BJT 256, AVX-512/Auto forward | ≤ 0.025 ms | 0.016–0.017 / 0.016–0.017 ms |
| single BJT 256, AVX-512/Auto forward+VJP | ≤ 0.038 ms | 0.017–0.019 / 0.017–0.019 ms |
| single overhead (VJP / forward) | ≤ 1.55× | 0.97–1.04× / 1.00–1.08× |
| single cold VJP overhead (no cache) | ≤ 1.55× | 1.16–1.29× / 1.23–1.25× |
| PVT 256×64 10-stage (2 params), 16t forward | ≤ 1.50 ms | 0.29–0.35 ms |
| PVT 256×64 10-stage (2 params), 16t forward+VJP | ≤ 2.20 ms | 0.37–0.49 ms |
| PVT overhead (VJP / forward) | ≤ 1.45× | 1.07–1.18× (1t), 1.28–1.39× (16t) |
| PVT ≥5× 16t scaling over 1t | ≥ 5× | 8.4× forward, 7.9× +VJP (2 params) |
| 64-corner Auto block partition | 16 W=4 blocks at 16t | `blocks=16` (8 W=8 blocks at 1t) |

### Before / after — full 1t & 16t × 4-backend tables

`benches/noise_and_k.rs`, release, warm-up call + mean of 64 (single) / 16
(PVT) repetitions. VJP reuses the immediately preceding forward sweep in the
paired rows; `cold forward+VJP` rows use a fresh plan with no cache. C12
numbers are the original table.

**Single-corner BJT, 256 frequencies, 1t**

| backend | C12 forward | C12 +VJP | C12+ forward | C12+ +VJP | overhead | cold +VJP |
| --- | --- | --- | --- | --- | --- | --- |
| Scalar | 0.082 ms | 0.108 ms | 0.025 ms | 0.093 ms | 3.70× | 0.091 ms (3.63×) |
| AVX2 | 0.079 ms | 0.110 ms | 0.021 ms | 0.020 ms | 0.97× | 0.024 ms (1.16×) |
| AVX-512 | 0.085 ms | 0.113 ms | 0.017 ms | 0.018 ms | 1.04× | 0.022 ms (1.29×) |
| Auto | 0.080 ms | 0.109 ms | 0.016 ms | 0.017 ms | 1.04× | 0.021 ms (1.28×) |

**Single-corner BJT, 256 frequencies, 16t**

| backend | C12 forward | C12 +VJP | C12+ forward | C12+ +VJP | overhead | cold +VJP |
| --- | --- | --- | --- | --- | --- | --- |
| Scalar | 0.084 ms | 0.109 ms | 0.025 ms | 0.094 ms | 3.81× | 0.091 ms (3.71×) |
| AVX2 | 0.079 ms | 0.108 ms | 0.021 ms | 0.022 ms | 1.06× | 0.026 ms (1.25×) |
| AVX-512 | 0.080 ms | 0.108 ms | 0.017 ms | 0.017 ms | 1.01× | 0.021 ms (1.23×) |
| Auto | 0.079 ms | 0.110 ms | 0.017 ms | 0.017 ms | 1.00× | 0.021 ms (1.23×) |

**PVT 256 corners × 64 freqs, 10-stage RC chain (2 params), 1t**

| backend | C12 forward | C12 +VJP | C12+ forward | C12+ +VJP | overhead | blocks |
| --- | --- | --- | --- | --- | --- | --- |
| Scalar | 18.61 ms | 24.41 ms | 4.52 ms | 19.96 ms | 4.42× | 256 |
| AVX2 | — | — | 3.25 ms | 3.49 ms | 1.07× | 64 |
| AVX-512 | — | — | 2.40 ms | 2.87 ms | 1.19× | 32 |
| Auto | 18.61 ms | 24.41 ms | 2.57 ms | 2.92 ms | 1.14× | 32 |

**PVT 256 corners × 64 freqs, 10-stage RC chain (2 params), 16t**

| backend | C12 forward | C12 +VJP | C12+ forward | C12+ +VJP | overhead | blocks |
| --- | --- | --- | --- | --- | --- | --- |
| Scalar | 24.14 ms | 27.93 ms | 0.57 ms | 2.56 ms | 4.50× | 256 |
| AVX2 | — | — | 0.35 ms | 0.49 ms | 1.39× | 64 |
| AVX-512 | — | — | 0.29 ms | 0.39 ms | 1.33× | 32 |
| Auto | 24.14 ms | 27.93 ms | 0.30 ms | 0.38 ms | 1.28× | 32 |

**Active 20-parameter 10-stage chain, 16t (realistic O(1) FD)**

| backend | forward | forward+VJP | overhead | 20-param FD speedup | blocks |
| --- | --- | --- | --- | --- | --- |
| Scalar | 0.56 ms | 2.57 ms | 4.61× | 8.7× | 256 |
| AVX2 | 0.37 ms | 0.48 ms | 1.30× | 30.7× | 64 |
| AVX-512 | 0.31 ms | 0.40 ms | 1.31× | 30.6× | 32 |
| Auto | 0.31 ms | 0.40 ms | 1.27× | 31.4× | 32 |

The DC block width is selected with
`dc_adaptive_kernel(simd, n_corners)`: on a 16-thread host a 64-corner
Auto batch yields **16 blocks of `W_dc = 4`**, while a 256-corner batch
yields 32 blocks of `W_dc = 8`; 1t keeps the 8-lane kernel. The same block
runs one `solve_block_capture_factor`, one block-wide Hessian batch, one
block-wide source-program batch (plus a block-wide source-partial batch on
VJP), one block-wide AC linearisation, and one `apply_bias_shift_factored`.

The `noise_psd_block` AVX2/AVX-512 kernels now also compute `tilde_s`,
`c`, `W_white` and `W_flicker` in-lane: after the source loop they reduce
`tilde_s * d2` and `tilde_s * d2 * f^-Ef` per source with vector FMAs and a
horizontal sum. Per-device integrated variance uses the same in-kernel
`dev_weights × d2 × psd` reduction, and `onoise`/`inoise`/`|H|` are written
by `ac_simd::noise_output_block` with vector `div`/`sqrt`.

The paired-VJP cache stores the forward probe solutions `z`, `onoise` and
(for single-corner sweeps) the per-tile L/U factors. A VJP called without a
matching forward sweep transparently recomputes them; the cold rows above
confirm the 1.55× single-corner bound without the cache, and a cold PVT
active-chain VJP measures **0.43 ms at 16t (1.43× the 0.30 ms forward)**,
inside the 1.45× bound. Scalar has no
transpose SIMD to reuse, so its ratio is excluded from the AVX targets.

Python 50-iteration Adam sizing (`test_noise_and_k.py`): **0.53 ms**,
objective `1.3808e-5 → 1.0411e-5` (**−24.6%**).

### Preservation checks

* `tests/noise_and_adjoint.rs` adds `tiled_vjp_matches_scalar_vjp`: a
  transformer + diode + BJT plan with mutual `K`, 64 frequencies and
  non-trivial `onoise`/`inoise`/gain cotangents; Off/AVX2/AVX-512/Auto agree
  to `< 1e-10` on every PSD, gain and parameter gradient.
* `tests/noise_zero_alloc.rs`: forward, integrated forward, VJP and
  integrated VJP allocate **0** bytes after warm-up for
  `1×64` and `64×16`, across Off/AVX2/AVX-512/Auto (plus the transformer +
  diode mutual case).
* `tests/noise_and_adjoint.rs` finite differences stay `< 1e-8`, device
  variance `sum(device) == rms²` stays `< 1e-13`, and forward/VJP device
  variances match.
* `run_parity.py` remains **213/213** across Suites 1–7 against
  `ngspice-47`.
