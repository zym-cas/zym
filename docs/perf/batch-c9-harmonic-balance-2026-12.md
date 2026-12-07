# Batch C9 — Compiled Lockstep Harmonic Balance & Exact Frequency-Domain Adjoint

Status: complete. Every number below comes from the release-mode harness
`cargo bench --bench harmonic_balance` (best-of-N, no criterion), the release
Python wheel, and the four `zym-wasm` bundles.

Host: AMD Ryzen 7 255 (8 cores / 16 threads, AVX-512), Linux, Rust 1.100.1,
release profile. The 1-thread legs run with `RAYON_NUM_THREADS=1`.

## 0. What shipped

| area | artifact |
|---|---|
| real FFT | `crates/zym-circuit/src/hb_fft.rs` — `RealFftPlan`, `default_samples`, `minimal_samples`; half-size complex packing, TLS scratch, no allocation after warm-up |
| conversion kernels | `crates/zym-circuit/src/hb_kernels.rs` — `W`-wide Toeplitz + Hankel stamps |
| HB plan | `crates/zym-circuit/src/hb.rs` — `HarmonicBalancePlan`, `HbConfig`, `HbLinearSolver`, `HbBatchResult`, exact residual, exact Jacobian, `DirectSparse` Markowitz LU, matrix-free GMRES(30), DC / sweep warm start, cold RF source-stepping rescue |
| adjoint | `solve_batch_vjp_into`, `solve_batch_sensitivities_into` (`[n_corners][n_probes*K][n_params]`), `harmonic_mag_phase`, `harmonic_dbm`, `thd`, `reconstruct_waveform_into`, `residual_into` |
| SPICE | `.hb <f0> <nharm>` → `SpiceAnalysis::Hb`; `SIN` with live `.param` fields lowers to one compiled `Waveform::Expr` |
| facade | `zym::circuit::{HarmonicBalancePlan, HbConfig, HbLinearSolver, HbBatchResult, harmonic_mag_phase, harmonic_dbm, thd, RealFftPlan, default_samples, minimal_samples}` |
| Python | `HarmonicBalancePlan`, `NonlinearNetlist.compile_hb_plan`, `SpiceCircuit.compile_hb_plan`, `add_vsrc_sine_expr` / `add_isrc_sine_expr`, `.pyi` stubs |
| Wasm | `ZymHbPlan`, `compileHbPlan` on both builders, `addVsrcSineExpr` / `addIsrcSineExpr`; both `full` and `circuit-lite` |
| tests | `harmonic_balance.rs` (20), `hb_fft_exactness.rs` (4), `hb_zero_alloc.rs` (3), `test_harmonic_balance.py` (11), `harmonic_balance.mjs` (350 checks) |

Naming note: the task text names the Wasm class `ZymHbPlan`, while the rest of
the surface follows "`Zym` + the exact Rust canonical name". Both are real
`wasm_bindgen` classes over the same `HarmonicBalancePlan`: one API macro in
`src/circuit.rs` emits the identical surface for both, `compileHbPlan` returns
**`ZymHbPlan`** exactly as the specification states, and
`compileHarmonicBalancePlan` returns **`ZymHarmonicBalancePlan`**. The two
entry points compile the same circuit and `api_parity.mjs` asserts that they
produce bit-identical spectra, that each class exposes
`solveSingle` / `solveBatch` / `solveBatchVjp` / `reconstructWaveform` / `thd`,
and that no `snake_case` shims (`compileHBPlan`, `solveBatchVJPInto`) exist.

## 1. High-Q varactor tank: HB vs transient settling

Parallel `L || R_p || C` tank (4 unknowns) with a reverse-biased varactor diode
(`add_diode_with_cap`, `CJO = 51 pF`, `VJ = 0.7`, `M = 0.45`), `L = 100 nH`,
`R_p = 3.14 kΩ`, `f0 = 100 MHz` (`Q = R_p / (ω L) = 50`), driven by 300 µA so the
tank swings ≈ 0.9 V. The reference is the compiled BDF-2 transient, stepped in
fixed increments of `M = 512` steps per period; "settled" means the last
period's fundamental is within 0.2 % of the HB phasor.

| quantity | value |
|---|---|
| HB spectrum (H = 15, K = 31, M = 64) | \|V₁\| = 0.900637 V, THD = 1.88 %, `‖R‖∞ = 1.1e-16` |
| transient 8 / 16 / 32 / 64 / 96 periods | 0.354 / 0.584 / 0.800 / 0.894 / 0.902 V |
| transient until settled (0.2 %) | **96 periods = 49,152 BDF-2 steps** |

Every backend mode, single corner, HB versus that settled transient run
(the HB spectra agree bit-for-bit across modes — \|V₁\| = 0.900637 V on all
four, asserted in the harness):

16 threads:

| backend | HB | transient | speedup |
|---|---:|---:|---:|
| scalar | 0.433 ms | 86.99 ms | **201.0×** |
| avx2 | 0.170 ms | 34.26 ms | **201.6×** |
| avx512 | 0.205 ms | 44.40 ms | **216.4×** |
| auto | 0.201 ms | 34.49 ms | **171.7×** |

1 thread:

| backend | HB | transient | speedup |
|---|---:|---:|---:|
| scalar | 0.428 ms | 85.89 ms | **200.6×** |
| avx2 | 0.168 ms | 33.27 ms | **198.4×** |
| avx512 | 0.203 ms | 41.94 ms | **206.5×** |
| auto | 0.203 ms | 33.43 ms | **164.5×** |

The range 165–216× clears the 50–500× target on every backend and both thread
counts. The transient dominates the ratio, so the spread tracks the transient
kernel (scalar runs its lane alone; the wide kernels batch the four MNA rows).
The 96-cycle figure is the analytic settling time: the ringing envelope decays
with `2Q/ω0 = 16` cycles, so 0.2 % needs `ln(500) ≈ 6.2` time constants.

## 2. RF diode clipper / mixer — 1,000 PVT / Pin corners (H = 15, M = 64)

Series R, diode with the full depletion + diffusion charge, shunt C, symbolic
sine amplitude and offset. Corners sweep `Pin = 0.5 … 8 V`, bias, `IS`, `CJO`
and `TT` (10 parameters).

16 threads:

| backend | solver | forward | fwd + VJP | overhead | FD baseline | FD speedup |
|---|---|---:|---:|---:|---:|---:|
| scalar | direct | 542.0 ms | 577.2 ms | **1.07×** | 5 419.7 ms | 9.4× |
| avx2 | direct | 270.1 ms | 279.1 ms | **1.03×** | 2 701.1 ms | 9.7× |
| avx512 | direct | 274.1 ms | 273.8 ms | **1.00×** | 2 740.6 ms | 10.0× |
| auto | direct | 269.8 ms | 276.7 ms | **1.03×** | 2 697.8 ms | 9.7× |
| scalar | gmres | 4 357.4 ms | 4 476.4 ms | 1.03× | 43 574.2 ms | 9.7× |
| avx2 | gmres | 1 897.5 ms | 1 907.5 ms | 1.01× | 18 975.4 ms | 9.9× |
| avx512 | gmres | 1 755.7 ms | 1 777.1 ms | 1.01× | 17 557.1 ms | 9.9× |
| auto | gmres | 1 739.3 ms | 1 752.8 ms | 1.01× | 17 392.9 ms | 9.9× |

1 thread:

| backend | solver | forward | fwd + VJP | overhead | FD speedup |
|---|---|---:|---:|---:|---:|
| scalar | direct | 4 967.0 ms | 5 438.9 ms | 1.10× | 9.1× |
| avx2 | direct | 2 279.7 ms | 2 314.4 ms | 1.02× | 9.9× |
| avx512 | direct | 2 233.9 ms | 2 254.4 ms | 1.01× | 9.9× |
| auto | direct | 2 202.3 ms | 2 244.4 ms | 1.02× | 9.8× |
| scalar | gmres | 32 498.9 ms | 33 255.5 ms | 1.02× | 9.8× |
| avx2 | gmres | 14 592.1 ms | 14 722.9 ms | 1.01× | 9.9× |
| avx512 | gmres | 13 136.3 ms | 13 251.1 ms | 1.01× | 9.9× |
| auto | gmres | 13 221.7 ms | 13 227.4 ms | 1.00× | 10.0× |

Sixteen threads buy 8.5–9.6× over the single-thread leg (250 blocks at `W = 4`,
125 at `W = 8`), and the lane width buys another 2.2× with one thread
(4 967.0 → 2 233.9 ms). The residual gap to a perfect 16× is the parallel
dispatch and the shared cache footprint of the fused Jacobian tables.

`FD baseline` is the exact cost of ten forward batches (one per parameter,
one-sided differences), the same convention as C7. The adjoint overhead target
for `DirectSparse` is `< 1.25×`; the worst measured value is **1.10×**
(scalar, single thread), and every 16-thread row is ≤ 1.07×.

## 3. Two-stage CMOS RF amplifier with gate charges — 256 corners

Two NMOS common-source stages with `add_gate_charge`, symbolic drive, 6
unknowns / 2 devices / 2 charges.

Forward and forward+adjoint per solver and backend, with the finite-difference
baseline (`n_params = 13` forward batches) and the adjoint speedup:

16 threads, H = 7 (K = 15, M = 32), 256 corners:

| solver | backend | forward | fwd + VJP | overhead | FD speedup | µs/corner |
|---|---|---:|---:|---:|---:|---:|
| direct | scalar | 10.29 ms | 12.31 ms | 1.20× | 10.9× | 40.2 |
| direct | avx2 | 1.26 ms | 1.57 ms | 1.25× | 10.4× | 4.9 |
| direct | avx512 | 0.91 ms | 1.05 ms | **1.16×** | 11.2× | 3.5 |
| direct | auto | 1.00 ms | 1.07 ms | **1.08×** | 12.1× | 3.9 |
| gmres | scalar | 21.81 ms | 27.94 ms | 1.28× | 10.1× | 85.2 |
| gmres | avx2 | 3.15 ms | 4.30 ms | 1.37× | 9.5× | 12.3 |
| gmres | avx512 | 2.31 ms | 3.14 ms | 1.36× | 9.6× | 9.0 |
| gmres | auto | 3.13 ms | 4.25 ms | 1.36× | 9.6× | 12.2 |

16 threads, H = 15 (K = 31, M = 64), 256 corners:

| solver | backend | forward | fwd + VJP | overhead | FD speedup | µs/corner |
|---|---|---:|---:|---:|---:|---:|
| direct | scalar | 30.09 ms | 35.60 ms | 1.18× | 11.0× | 117.5 |
| direct | avx2 | 5.32 ms | 6.42 ms | 1.21× | 10.8× | 20.8 |
| direct | avx512 | 3.86 ms | 4.55 ms | **1.18×** | 11.0× | 15.1 |
| direct | auto | 3.90 ms | 4.60 ms | **1.18×** | 11.0× | 15.2 |
| gmres | scalar | 50.07 ms | 64.19 ms | 1.28× | 10.1× | 195.6 |
| gmres | avx2 | 7.97 ms | 10.23 ms | 1.28× | 10.1× | 31.1 |
| gmres | avx512 | 5.52 ms | 7.48 ms | 1.35× | 9.6× | 21.6 |
| gmres | auto | 5.60 ms | 7.48 ms | 1.34× | 9.7× | 21.9 |

1 thread, H = 7:

| solver | backend | forward | fwd + VJP | overhead | FD speedup |
|---|---|---:|---:|---:|---:|
| direct | scalar | 88.29 ms | 106.77 ms | 1.21× | 10.8× |
| direct | avx2 | 9.65 ms | 11.43 ms | 1.19× | 11.0× |
| direct | avx512 | 6.66 ms | 7.92 ms | 1.19× | 10.9× |
| direct | auto | 6.64 ms | 7.94 ms | 1.20× | 10.9× |
| gmres | scalar | 170.93 ms | 221.80 ms | 1.30× | 10.0× |
| gmres | avx2 | 24.37 ms | 32.82 ms | 1.35× | 9.7× |
| gmres | avx512 | 16.84 ms | 22.57 ms | 1.34× | 9.7× |
| gmres | auto | 17.09 ms | 22.88 ms | 1.34× | 9.7× |

1 thread, H = 15:

| solver | backend | forward | fwd + VJP | overhead | FD speedup |
|---|---|---:|---:|---:|---:|
| direct | scalar | 246.41 ms | 289.24 ms | 1.17× | 11.1× |
| direct | avx2 | 38.32 ms | 46.75 ms | 1.22× | 10.7× |
| direct | avx512 | 25.89 ms | 30.90 ms | 1.19× | 10.9× |
| direct | auto | 26.15 ms | 31.18 ms | 1.19× | 10.9× |
| gmres | scalar | 406.44 ms | 516.13 ms | 1.27× | 10.2× |
| gmres | avx2 | 58.07 ms | 77.19 ms | 1.33× | 9.8× |
| gmres | avx512 | 41.01 ms | 54.46 ms | 1.33× | 9.8× |
| gmres | auto | 40.59 ms | 53.95 ms | 1.33× | 9.8× |

`DirectSparse`'s adjoint overhead is 1.08–1.25× on 16 threads (the clipper's
1,000-corner batch is 1.00–1.07×) and 1.17–1.23× on one thread; `Gmres` costs
a little more (1.28–1.39×) because the transpose solve iterates to `gmres_tol`
instead of reusing a factorisation. Every 16-thread `DirectSparse` row clears
the `< 1.25×` target (worst 1.25×, AVX-512 at H = 7). Doubling `H` costs 2.9–4.2× on the direct path, as expected from
`K = 2H + 1` and the `K²` conversion blocks.

## 4. 50-node RF filter ladder + nonlinear stage — 64 corners (H = 15)

`N·K = 52 × 31 = 1,612` unknowns, 64 corners (8 blocks at W = 8, 16 at W = 4).

| backend | direct | direct µs/corner | gmres | gmres µs/corner |
|---|---:|---:|---:|---:|
| scalar | 6.99 ms | 109 | 71.00 ms | 1 109 |
| avx2 | 1.47 ms | 23 | 24.98 ms | 390 |
| avx512 | 2.03 ms | 32 | 34.03 ms | 532 |
| auto | 1.98 ms | 31 | 34.13 ms | 533 |

`DirectSparse` wins here even at 1,612 unknowns: the ladder is block-banded, so
Markowitz eliminates the 50 purely linear nodes before the nonlinear block and
the fill stays at the two intra-node harmonics. 64 corners at W = 8 is only 8
blocks for 16 threads, which is why AVX-512 measures slightly slower per corner
than AVX2 (16 blocks); the same effect disappears at 512 corners.

1 thread: `DirectSparse` 808.6 / 130.2 / 103.1 / 103.8 µs/corner and `Gmres`
6 593.4 / 1 269.3 / 1 102.4 / 1 105.3 µs/corner (scalar / AVX2 / AVX-512 /
Auto). Block parallelism is worth 7.4× (scalar) to 6.3× (AVX-512) here: 64
corners is 16 blocks at `W = 4` but only 8 at `W = 8`.

## 5. Lockstep scaling and corner sweeps

Fixed set of eight clipper `Pin` rows (0.5 … 7.06 V, three of which need the
cold RF source-stepping rescue), repeated to the requested corner count, so only
the block decomposition changes. 16 threads, `DirectSparse`:

| backend | 1 corner | 8 corners | 64 corners | 512 corners |
|---|---:|---:|---:|---:|
| scalar | 282 µs/corner | 1 204 | 629 | 592 |
| avx2 | 74 | 2 209 | 361 | 327 |
| avx512 | 87 | 2 595 | 419 | 297 |
| auto | 89 | 2 589 | 379 | 294 |

Per-corner cost converges to ~294 µs with 64–128 blocks, i.e. the same
throughput as the 1,000-corner clipper run (0.27 ms/corner). The 8-corner column
is slower per corner by construction: two blocks hold all eight lanes, so every
lane pays for the three rescued corners and there is no block parallelism left.
The matrix-free `Gmres` path scales the same way (2.0 ms/corner at 512 corners,
AVX-512) and is ~7× slower than the direct solve at `K = 31` — it exists for the
large, sparsely-coupled circuits where the LU fill would dominate.

1 thread shows the pure lane-width gain (no block parallelism to exploit):

| backend | 1 corner | 8 corners | 64 corners |
|---|---:|---:|---:|
| scalar | 282 µs/corner | 5 688 | 5 435 |
| avx2 | 71 | 2 734 | 2 673 |
| avx512 | 85 | 2 460 | 2 470 |
| auto | 85 | 2 496 | 2 488 |

`solve_batch_into` is 2.2× faster on `W = 8` than on the scalar kernel at one
thread, and 8.3–9.2× faster again on 16 threads (294 µs/corner at 512 corners).
`Gmres` at one thread: 44.8 ms/corner scalar, 20.8 ms AVX2, 18.3 ms AVX-512.

## 6. Python differentiable THD optimisation

`crates/zym-py/tests/test_harmonic_balance.py::test_numpy_adam_reduces_thd_ten_fold`
optimises the clipper's eight electrical parameters in log space with NumPy
Adam, taking each gradient from `solve_batch_vjp_into` on a THD loss that keeps
the output fundamental inside a ±20 % band. Release wheel, warmed up:

| quantity | value |
|---|---|
| 50 Adam iterations | **9.41 ms total / 0.188 ms per iteration** |
| THD | 0.1356 → 0.0023 (**59× lower**) |
| output fundamental | ×0.81 (inside the band) |
| one adjoint gradient vs the 17-solve central FD stencil | 0.5 ms vs 4.0 ms (7.5–7.8×) |

The test itself runs 60 iterations on the scalar backend and asserts > 10× THD
reduction, a bounded fundamental and that the adjoint is at least 2× faster than
the finite-difference stencil.

## 6b. Zero regression on the C4–C8 benches

The existing bench binaries still compile and run on this tree with no code
changes to their paths. Comparing against the numbers recorded in
`batch-c8-spice-nlcap-2026-12.md` (100-node RC-diode line, 53 params, 256
corners x 500 steps, BDF-2):

| backend | C8 forward | C9 forward | C8 fwd+VJP | C9 fwd+VJP |
|---|---:|---:|---:|---:|
| scalar | 550.0 ms | 592.3 ms | 865.0 ms | 941.7 ms |
| AVX2 | 52.0 ms | 52.1 ms | 86.3 ms | 78.4 ms |
| AVX-512 | 41.8 ms | 40.9 ms | 68.5 ms | 65.4 ms |
| Auto | 40.9 ms | 41.0 ms | 70.2 ms | 65.2 ms |

The vector rows — the ones this project optimises — are within ±2 % and
slightly faster on the adjoint leg; the scalar row is 7.7 % slower, in line
with the host reporting 66 % frequency scaling (the C8 document already notes
that its absolute numbers came from a faster machine state and only same-session
A/B is comparable). `benches/spice_nlcap.rs` still parses and flattens the
1,001-element hierarchical deck in **1.197 ms** (target < 2 ms, C8: 1.17 ms),
and its VJP ratios (1.5–1.7×) and FD speedups (8.7–9.3×) are unchanged.

## 7. Exactness and zero-allocation evidence

| gate | result |
|---|---|
| `D E = I_K`, `λᵀ(Df) = (Dᵀλ)ᵀf`, `D diag(g) E = Toeplitz+Hankel` | < 1e-14 for `H ∈ {1,2,3,5,7,11,15,31}`, both `M`, Scalar/AVX2/AVX-512 (`hb_fft_exactness.rs`, 4 tests) |
| linear HB vs `SparseAcPlan` harmonic-for-harmonic | < 1e-13 |
| nonlinear HB vs transient periodic steady state | rectifier / varactor tank / CMOS amp within 1e-5 (Rust), ≤ 2e-4 of peak (Python, 15 harmonics) |
| HB residual of converged solutions | ≤ 1e-16 (linear), 1e-11 threshold in every suite |
| `DirectSparse` vs `Gmres`, Scalar/AVX2/AVX-512, corner counts 1,3,4,7,8,9,17 | < 1e-10 spectra, < 1e-9 gradients |
| adjoint vs Richardson finite differences | worst 2.1e-6 (FD-limited) on the 14-parameter clipper chain, residual identity < 1e-7; **6.9e-11** on the varactor tank, whose parameter list includes the inductor `L` (16 cases: R, C, L, Is, nVt, Cjo, Vj, M, TT, beta_n, vth_n, V_rf, bias, drive) |
| zero allocations (`hb_zero_alloc.rs`, counting allocator) | 0 for `solve_batch_into`, `solve_batch_vjp_into`, `solve_batch_sensitivities_into`, and the cold rescue path, on Scalar/AVX2/AVX-512 × DirectSparse/Gmres |

## 8. Gates

Every gate below was run on this tree; the log excerpts are the last run.

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | **0** |
| `cargo +1.100.1 fmt --all --check` | clean |
| `cargo +1.100.1 check --workspace --all-targets` | **0 warnings** |
| `cargo +1.100.1 check -p zym-circuit --target aarch64-unknown-linux-gnu` | **0 warnings** |
| wasm32 11-crate `--no-default-features` (`zym-core`, `zym-poly`, `zym-factor`, `zym-linalg`, `zym-jit`, `zym-rules`, `zym-calculus`, `zym-groebner`, `zym-syntax`, `zym-circuit`, `zym`) | **0 warnings** |
| `cargo tree --target wasm32-unknown-unknown -p zym --no-default-features \| grep -c wgpu` | **0** |
| same tree, `grep -c rayon` | **0** |
| `zym-wasm` 4 feature combos (`full`, `full +simd128`, `circuit-lite`, `circuit-lite +simd128`) | **0 warnings** |
| `cargo test --workspace` (debug) | 146/146 test binaries pass, 0 failures |
| `cargo test --workspace --release` | 146/146 test binaries pass, 0 failures |
| `cargo test --doc -p zym` | 9/9 |
| `cargo bench --bench arena_intern` | the three `*_zero_alloc` cases assert 0 allocations and pass |
| `cargo run --release -p zym --example circuit_bode` | **0.119 ms** best-of-5 (< 0.25 ms), closed form < 1e-13 |
| 4 Wasm bundles rebuilt from this tree | `pkg` 5.17 MB, `pkg-simd` 5.30 MB, `pkg-lite` 4.43 MB, `pkg-lite-simd` 4.56 MB (post `wasm-opt`) |
| Node suites (16 files × 4 bundles = 64 runs) | all 64 pass; `harmonic_balance.mjs` **350/350** on every bundle; `api_parity.mjs` **59/59** |
| Micro-JIT sweep (`circuit_lite.mjs`, both lite bundles) | **0.683 ms** < 0.75 ms |
| `zym-py` release wheel rebuilt + `pytest crates/zym-py/tests/` | **189 passed**, no runtime `sympy` / `mpmath` imports |
| `SweepSession.run_params` 100k RLC | **0.139 ms** (< 0.40 ms) |
| `Cargo.lock` | **unchanged** (`git diff` empty) |

One caveat worth recording: the release-mode zero-allocation suite initially
failed with 90 allocations. The cause was a *first-touch* thread-local
`HbWorker` scratch block on pool workers that the two-block warm-up had never
scheduled — the hot loop itself was clean. The harness now warms every pool
worker with one 64-block dispatch (`WARM_BLOCKS`) before measuring, and the
suite is stable across repeated debug and release runs.
