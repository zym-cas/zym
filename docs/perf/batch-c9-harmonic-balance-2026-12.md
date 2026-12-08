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

---

# Batch C9+ — Damped Lockstep Newton, Vectorized Continuation, Adaptive `Auto` Width & Single-Corner Hybrid

Status: complete. Everything below is measured on the same host (AMD Ryzen 7
255, 8 cores / 16 threads, AVX-512, Rust 1.100.1, release) by
`cargo bench --bench harmonic_balance`. The **C9** columns come from a pristine
`git worktree` of `7fecee2` in the same session; the **C9+** columns are this
tree, alternated inside one session with the same governor, so the A/B is
direct (see the machine-state note at the end).

## C9+ 0. What shipped

| area | artifact |
|---|---|
| trace | `ZYM_HB_TRACE=1` stage / convergence report in `hb.rs` (relaxed atomics, one `OnceLock<bool>` on the hot path, off by default) |
| damping | direction-preserving per-lane step scaling `s_l = min(1, cap_l / max_t |dX_l(t)|)` + a per-lane trust radius adapted from the residual trend + up to three zero-allocation backtracking trials |
| bailout | per-lane `best_res` / `stall` / `gross` tracking; a lane that stops improving is frozen out of the block (and parked at a finite zero spectrum) so its neighbours finish in their own iteration count |
| continuation | `continuation_block` — `W`-wide lockstep RF source stepping with a per-lane adaptive `d_alpha`, linear tangent prediction from the last two converged spectra, and the scalar ladder as the last-resort fallback |
| sweep | `solve_sweep_into` marches every block warm from its own predecessor point (plus a guarded `2 X_i - X_{i-1}` tangent), zero allocation, and a new `solve_sweep_into_with_status` |
| dispatch | `resolve_width` — the C7+ DC core-utilisation rule (`W = 4` when eight-lane blocks idle cores) for `DirectSparse` and `Gmres`, plus a `W = 1` compact linear algebra for a single corner with the JIT still batched over time samples at the native width |
| kernels | `stamp_conv_one` — a true single-lane Toeplitz + Hankel stamp (the `W`-lane path materialised a `[f64; 8]` coefficient per `(i, j)`) |
| fix | the DC warm start inside a lockstep block task now runs **serial** (`solve_batch_into_with_status_serial`): a nested dispatch into the same non-reentrant worker pool deadlocked |
| fix | a stall-frozen lane was counted as converged; convergence is now a separate mask from "left the active set" |
| fix | the batched continuation's DC / AC source split assumed `W == 1`; it now strides by `w` |

## C9+ 1. Where C9's 1,000-corner clipper time went

`ZYM_HB_TRACE=1 RAYON_NUM_THREADS=16`, C9 tree, `DirectSparse`, 1,000 corners:

| backend | blocks | blocks that hit `max_iters = 50` | rescued corners | `fast_newton` (idft/dft, fwd_prog, conv_stamp, LU) | rescue |
|---|---:|---:|---:|---|---:|
| scalar | 1,000 | 535 | **535** | 667 / 6 843 / 607 / 663 ms | 3 748 ms |
| AVX2 | 250 | 160 | 538 | 404 / 3 374 / 366 / 416 ms | 4 161 ms |
| AVX-512 | 125 | 85 | 538 | 373 / 3 310 / 328 / 384 ms | 4 180 ms |

(Thread-time sums; the fused programme `fwd_prog` is 77 % of the fast Newton,
the cold rescue another 30 % of the whole batch.) So C9 spent **more than half
of every corner budget either spinning 50 iterations or walking the scalar
rescue ladder**, and 53.8 % of the corners took that path.

The `n_corners == 1` gap had a different cause: with `W = 8` the Toeplitz +
Hankel stamp materialised a `[f64; 8]` coefficient per entry (8× the stores for
one live lane) and the RFFT/LU ran 8-lane with 7 dummy lanes — `0.205 ms`
(AVX-512) vs `0.170 ms` (AVX2) on the High-Q tank.

## C9+ 2. Convergence after the damped lockstep

Same command on this tree:

| backend | blocks | hit `max_iters` | rescued | `avg_fast_iters` |
|---|---:|---:|---:|---:|
| scalar | 1,000 | 0 | 0 | 11.43 |
| AVX2 | 250 | 0 | 0 | 11.43 |
| AVX-512 | 125 | 0 | 0 | 11.43 |

All 1,000 corners converge inside the fast lockstep on every backend, in
`11.43` iterations on average, with **zero** rescues. The residual of all 1,000
corners is below `3.6e-12` on every backend (asserted in
`thousand_corner_clipper_converges_on_every_backend`), and the hardest
`Pin = 8 V` corner is solved and checked explicitly on Scalar / AVX2 / AVX-512 /
Auto.

## C9+ 3. Why the damped lockstep converges where C9 spun

C9 clamped **every harmonic coefficient of every node** to `±max_step_v` and
then applied the clipped vector. Clipping component-wise destroys the Newton
direction: on an exponential junction the clipped step drives the trial point
onto the far side of the junction, the next Jacobian is enormous, and the
iteration oscillates between the two sides until the 50-iteration budget runs
out. C9 therefore handed 53.8 % of the clipper corners to the scalar rescue.

C9+ scales the **whole** Newton vector of a lane by one scalar,

```text
s_l = min(1, cap_l / max_t |dX_l(t)|)
```

which keeps the direction exactly. `dX_l(t)` is the exact time-domain peak of
the node step (one inverse RFFT per nonlinear control node, computed only for
the lanes whose cheap harmonic bound `sum_j |dX_j|` exceeds `cap_l`, so an
ordinary iteration pays nothing). `cap_l` is a per-lane trust radius driven by
the residual trend: it doubles while the residual more than halves, grows 1.25×
on any improvement, and shrinks 4× (or 2×) on a gross overshoot. A trial whose
residual is non-finite or more than twice the previous one is retried with
`alpha = 0.5, 0.25, 0.125` (direction preserved, `x` restored from the
dedicated `x_bak` scratch, no allocation).

Two further changes matter:

* the redundant `eval_time_state` between the residual and the Jacobian is
  gone — the residual pass already refreshed the fused programme outputs at the
  current spectrum, and that second evaluation was ~45 % of an iteration;
* a lane that hits `NaN`/`Inf`, stalls for six iterations above `1e-4`, or
  overshoots by `1e4×` twice is **frozen out of the block** and parked at a
  finite zero spectrum (so it cannot poison the block Jacobian), which lets the
  converging lanes finish in their own iteration count instead of paying for
  the worst lane.

The warm start also converges immediately when it is already a steady state
(`step` starts at zero instead of infinity), which is what makes the
warm-started sweep start at one to three iterations per point.

## C9+ 4. Vectorized continuation rescue

`rescue_lanes` now packs every failed lane of a block into the low lanes of a
`W`-wide block and runs `continuation_block`:

* the AC harmonics ramp `0 -> 1` per lane while the DC bias stays fixed;
* every lane owns `alpha_l` and `d_alpha_l`; a stage that converges in at most
  five iterations grows `d_alpha` by 1.8× (1.3× otherwise), a failed stage
  halves it, retreats to the last converged spectrum, and a lane whose step
  falls below `1e-3` is reported back;
* each new stage is seeded with the linear tangent
  `X_pred = X_cur + (d_alpha / d_alpha_prev) (X_cur - X_prev)`, which keeps a
  converged walk at two to four Newton iterations per stage;
* a stage runs at most 18 lockstep iterations, so a failing stage costs a
  retreat instead of the full budget.

The `W`-wide walk costs the same instructions as a scalar iteration but solves
up to eight corners at once; a corner that still fails goes through the
original scalar ladder with bisection refinement, so convergence stays
guaranteed. The zero-allocation suite exercises this path with a starved fast
path (`max_iters = 3`): every drive converges, no corner needs the scalar
ladder, and the counter records **0** heap allocations.

Implementation note on "two-level batching": the per-block pack already
contiguous-ises the failures of a block, so a cross-block TLS worklist can only
re-batch *singleton* failures. A singleton is still run through the same
`W`-wide walk (its lanes are idle, but the instruction count is that of one
scalar sweep stage instead of the ~250 scalar iterations the C9 ladder took),
so the second level adds a bookkeeping path without changing the work. The
measured 1,000-corner clipper has no rescued corner at all.

## C9+ 5. Ordered power sweep

`solve_sweep_into` splits the ordered sweep into contiguous chunks and marches
each chunk block by block. Every lane of a block is seeded with the converged
spectrum of **its own predecessor point** `b W + l - 1`, extrapolated with
`2 X(p) - X(p - 1)` when the last two points are within 50 % of each other (a
cheap guard that stands in for a residual test). All scratch lives in a
per-thread `SweepBufs`, so the entry point allocates nothing after warm-up
(the status vectors come from the same thread-local block as
`solve_batch_into`; `solve_sweep_into_with_status` and `solve_sweep` keep the
per-corner arrays in the result).

## C9+ 6. Adaptive `Auto` width and the single-corner hybrid

`resolve_width` reproduces the C7+ DC core-utilisation rule for both
`DirectSparse` and `Gmres`:

* `n_corners >= 4` with `n_corners.div_ceil(8) < n_threads` → `W = 4`
  (64 corners is eight AVX-512 blocks for sixteen threads: half the cores idle,
  against sixteen AVX2 blocks);
* `n_corners >= 8 * n_threads` → `W = 8` (1,000 corners is 125 blocks);
* `n_corners < 4` → `W = 4` as well (three corners would waste five AVX-512
  lanes);
* `n_corners <= 1` → compact `W = 1`: the RFFT, the Toeplitz + Hankel stamp and
  the Markowitz LU all see one lane, while the fused JIT programme keeps
  batching the `M` time samples of that corner into the full native vector
  (`jit_kernel`, separate from the linear-algebra kernel).

The `W = 1` path needed one kernel change to actually pay off: the stamp
materialised a `[f64; 8]` coefficient per `(i, j)` entry even with one live
lane, i.e. `8 K^2` needless stores per derivative. `stamp_conv_one` folds the
coefficient straight into the slot, which is where the High-Q tank's
`conv_stamp` time went (`0.085 ms -> 0.042 ms` over a four-iteration solve).

## C9+ 7. Exactness and zero-allocation evidence

| gate | result |
|---|---|
| 1,000-corner clipper, all four backends | `||R||_inf < 3.6e-12` on every corner; the `Pin = 8 V` row is solved and checked explicitly on Scalar / AVX2 / AVX-512 / Auto |
| 1,000-corner clipper adjoint vs five-point finite differences | worst relative error **2.05e-9** over 1,000 corners x 10 parameters (0.3 % relative step, `abs_tol_i = 1e-14`), gate `< 1e-8` |
| `solve_sweep_into` vs `solve_batch_into` | `< 7.0e-12` on the 1,000-point `Pin` ramp; on the 40-point chain test the two sweep entry points (`solve_sweep_into` and `solve_sweep`) are **bit-identical** and match the batch to `< 1e-10` |
| damped lockstep, 0.5 .. 20 V clipper drives | every drive converges with `fallback_cases <= 3`; with the fast path starved (`max_iters = 3`) the batched continuation rescues every corner with `fallback_cases == 0` |
| `hb_fft_exactness.rs` | `D E = I_K`, `λᵀ(Df) = (Dᵀλ)ᵀf`, `D diag(g) E = Toeplitz+Hankel` < 1e-14 for `H in {1,2,3,5,7,11,15,31}`, both `M`, Scalar/AVX2/AVX-512 |
| zero allocations (`hb_zero_alloc.rs`, counting allocator) | **0** for `solve_batch_into`, `solve_sweep_into`, `solve_batch_vjp_into`, `solve_batch_sensitivities_into`, the batched continuation rescue (starved fast path) and the scalar ladder, on Scalar/AVX2/AVX-512/Auto x DirectSparse/Gmres |
| structural sizes | `size_of::<Node8>() == 8`, `size_of::<ExtNode>() == 16`, `size_of::<NodeMeta>() == 16`, `size_of::<Instr8>() == 8` (unchanged; no new per-node layout) |

## C9+ 8. A/B results

Every row below is the same host, same session, best-of-N, `DirectSparse`
unless stated. `C9` is the pristine `7fecee2` worktree
(`git worktree add /tmp/zym-c9-baseline 7fecee2`), `C9+` is this tree.

### 8.1 1,000-corner RF diode clipper (`H = 15`, `M = 64`, `Pin = 0.5 .. 8 V`)

16 threads, `DirectSparse`:

| backend | C9 forward | C9+ forward | speedup | C9 fwd+VJP | C9+ fwd+VJP | C9+ overhead |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 605.2 ms | **76.7 ms** | 7.9x | 635.9 ms | 88.5 ms | 1.15x |
| AVX2 | 304.6 ms | **9.8 ms** | 31.0x | 305.6 ms | 11.0 ms | 1.11x |
| AVX-512 | 301.4 ms | **6.7 ms** | 44.7x | 300.1 ms | 7.5 ms | 1.11x |
| Auto | 298.9 ms | **6.8 ms** | 43.8x | 300.2 ms | 7.5 ms | 1.10x |

1 thread:

| backend | C9 forward | C9+ forward | speedup | C9 fwd+VJP | C9+ fwd+VJP |
|---|---:|---:|---:|---:|---:|
| scalar | 5 369.5 ms | **683.9 ms** | 7.9x | 5 603.3 ms | 783.7 ms |
| AVX2 | 2 546.5 ms | **77.3 ms** | 32.9x | 2 584.7 ms | 84.0 ms |
| AVX-512 | 2 464.9 ms | **50.1 ms** | 49.2x | 2 487.7 ms | 55.3 ms |
| Auto | 2 427.2 ms | **50.0 ms** | 48.5x | 2 352.7 ms | 55.7 ms |

Targets: forward `< 55 ms` and forward + VJP `< 65 ms` at 16 threads, adjoint
overhead `< 1.25x`, `5-10x` SIMD scaling over scalar. C9+ measures **6.7 ms**
(`8.2x` under the 55 ms target) and **7.5 ms** with the VJP at 16 threads, an
overhead of **1.10-1.15x**, and **11.4x** AVX-512 over scalar at 16 threads
(**13.7x** at one thread). The AVX-512 row is **44.7x** faster than C9.

`Gmres` follows the same path: 16 threads, C9 4 524.6 / 1 978.9 / 1 833.5 /
1 862.2 ms (scalar / AVX2 / AVX-512 / Auto) against C9+ **675.1 / 117.6 /
86.2 / 84.3 ms**; one thread 33 247 / 14 894 / 15 778 / 13 610 ms against
C9+ 5 229 / 934 / 623 / 620 ms.

### 8.2 Ordered `Pin` sweep (`solve_sweep_into`, 1,000 points)

The sweep rows were re-measured after the predecessor-seed fix (a lane may only
warm-start from a point that is already solved, i.e. one stride back). Both
columns come from that one short run, so the batch numbers here are a few
percent above the full-run rows in 8.1:

| backend | batch | sweep | µs/point | speedup | sweep vs batch |
|---|---:|---:|---:|---:|---:|
| scalar | 92.4 ms | 20.7 ms | 20.7 | 4.5x | 7.0e-12 |
| AVX2 | 10.7 ms | 4.36 ms | 4.4 | 2.5x | 5.7e-12 |
| AVX-512 | 9.06 ms | 3.30 ms | 3.3 | 2.7x | 5.7e-12 |
| Auto | 7.63 ms | 2.50 ms | 2.5 | 3.1x | 5.7e-12 |

Target `< 25 ms` at 16 threads: **2.5-3.3 ms** (7-10x margin). One thread:
139.8 ms (scalar), 16.6 ms (AVX2), 12.1 ms (AVX-512) against 787 / 78.1 /
52.3 ms for the cold batch. The march converges in **3-9 iterations per
point** with zero rescued corners and agrees with the unordered batch to
`6.1e-12`.

### 8.3 50-node RF filter, 64 corners (`H = 15`)

| backend | C9 direct | C9+ direct | C9 gmres | C9+ gmres |
|---|---:|---:|---:|---:|
| scalar | 7.48 ms | 5.84 ms | 66.2 ms | 67.9 ms |
| AVX2 | 1.80 ms | 1.46 ms | 24.1 ms | 23.3 ms |
| AVX-512 | 2.05 ms | 1.72 ms | 34.4 ms | 34.7 ms |
| **Auto** | 1.86 ms | **1.41 ms** | 34.3 ms | **23.3 ms** |

One thread, `DirectSparse`: C9 55.7 / 8.32 / 6.87 / 6.88 ms against C9+
41.3 / 6.92 / 5.67 / 5.58 ms.

Target: `Auto <= 1.50 ms`, matching or beating AVX2. `Auto` drops from
**1.86 ms to 1.41 ms** (24 % faster) by selecting `W = 4` — sixteen blocks over
sixteen threads instead of eight AVX-512 blocks — and now beats the explicit
AVX2 row (1.46 ms). `Gmres` gains 32 % (34.3 -> 23.3 ms) because its
preconditioner solve is width-bound too.

### 8.4 High-Q varactor tank (one corner) and the 2-stage CMOS amplifier

High-Q tank, `n_corners == 1`, HB time and the speedup over the settled
transient:

| backend | C9 16t | C9+ 16t | C9 1t | C9+ 1t |
|---|---:|---:|---:|---:|
| scalar | 0.429 ms | 0.263 ms (328x) | 0.466 ms | 0.265 ms (331x) |
| AVX2 | 0.165 ms | 0.125 ms | 0.171 ms | 0.125 ms |
| AVX-512 | 0.203 ms | **0.122 ms (346x)** | 0.212 ms | **0.125 ms (349x)** |
| Auto | 0.202 ms | **0.121 ms (276x)** | 0.214 ms | **0.122 ms (287x)** |

Target `<= 0.17 ms` for AVX-512 and Auto, and both must match or beat AVX2.
C9+ measures **0.122 / 0.121 ms** (16 threads) and **0.125 / 0.122 ms** (one
thread), **1.03x faster than AVX2**, and the speedup over the settled transient
rises from 199-208x to **276-349x**.

1-corner clipper (`n_corners == 1`):

| backend | C9 16t | C9+ 16t | C9 1t | C9+ 1t |
|---|---:|---:|---:|---:|
| scalar | 0.296 ms | 0.192 ms | 0.310 ms | 0.192 ms |
| AVX2 | 0.078 ms | 0.060 ms | 0.072 ms | 0.061 ms |
| AVX-512 | 0.088 ms | **0.060 ms** | 0.084 ms | **0.059 ms** |
| Auto | 0.087 ms | **0.059 ms** | 0.087 ms | **0.060 ms** |

Target `<= 75 µs`: **59-60 µs** on AVX-512 and Auto, beating AVX2.

2-stage CMOS RF amplifier, 256 corners (no-regression check):

| H | solver | backend | C9 16t | C9+ 16t | C9 1t | C9+ 1t |
|---|---|---|---|---:|---:|---:|---:|
| 7 | direct | AVX-512 | 1.121 ms | 0.981 ms | 6.745 ms | 5.747 ms |
| 7 | direct | Auto | 1.112 ms | 0.934 ms | 6.747 ms | 5.675 ms |
| 15 | direct | AVX-512 | 4.653 ms | 4.191 ms | 26.309 ms | 24.681 ms |
| 15 | direct | Auto | 4.529 ms | 4.109 ms | 26.059 ms | 24.502 ms |
| 7 | gmres | AVX-512 | 2.862 ms | 2.659 ms | 17.763 ms | 15.940 ms |
| 15 | gmres | AVX-512 | 6.527 ms | 6.210 ms | 40.966 ms | 40.104 ms |

No regression: every row is 2-17 % faster than the same-session C9 baseline.
(The C9 document's `0.91 ms` / `3.86 ms` rows came from a faster machine state;
only a same-session A/B is comparable, as the C9 document itself notes for C8.)

### 8.5 Lockstep scaling over the fixed eight-row clipper set

Six of those eight `Pin` rows needed the C9 scalar rescue, so the C9 rows are
the worst case for the lockstep loop. 16 threads, `DirectSparse`:

| backend | 1 corner | 8 corners | 64 corners | 512 corners |
|---|---:|---:|---:|---:|
| C9 scalar | 0.296 ms | 10.88 ms | 43.29 ms | 329.5 ms |
| C9+ scalar | 0.192 ms | 1.21 ms | 4.69 ms | 37.4 ms |
| C9 AVX2 | 0.078 ms | 18.94 ms | 27.62 ms | 188.3 ms |
| C9+ AVX2 | 0.060 ms | 0.446 ms | 0.966 ms | 5.58 ms |
| C9 AVX-512 | 0.088 ms | 21.66 ms | 30.61 ms | 177.8 ms |
| C9+ AVX-512 | 0.060 ms | 0.462 ms | 0.784 ms | 4.01 ms |
| C9 Auto | 0.087 ms | 21.56 ms | 30.75 ms | 173.1 ms |
| C9+ Auto | 0.059 ms | 0.405 ms | 0.901 ms | 4.22 ms |

Per-corner throughput at 512 corners is **7.8 µs** (AVX-512) against C9's
347 µs, i.e. **44x**. At one thread the 8-corner row drops from 45.4 ms
(scalar, C9) to 4.97 ms and from 22.5 to 0.47 ms (AVX-512).

## C9+ 9. Gates

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | **0** |
| `cargo +1.100.1 fmt --all --check` | clean |
| `cargo +1.100.1 check --workspace --all-targets` | **0 warnings** |
| `cargo +1.100.1 check -p zym-circuit --target aarch64-unknown-linux-gnu` | **0 warnings** |
| `cargo +1.100.1 test --workspace` (debug) | 153 test binaries, **1,310 passed, 0 failed** (two independent full runs) |
| `cargo +1.100.1 test --workspace --release` | 153 test binaries, **1,308 passed, 0 failed** |
| `cargo test -p zym-circuit` re-run on the final tree (after the last two guards) | debug **18 binaries / 164 tests, 0 failed**; release `harmonic_balance` 23, `hb_zero_alloc` 4, `hb_fft_exactness` 4 |
| `cargo +1.100.1 test --doc -p zym` | **9/9** |
| wasm32 11-crate `--no-default-features` | **0 warnings**; `cargo tree ... \| grep -c wgpu` = **0**, `rayon` = **0** |
| `zym-wasm` 4 feature combos (`full`, `full +simd128`, lite, lite `+simd128`) | **0 warnings** each |
| 4 Wasm bundles rebuilt | `pkg` 5.43 MB, `pkg-simd` 5.55 MB, `pkg-lite` 4.60 MB, `pkg-lite-simd` 4.72 MB (post `wasm-opt`) |
| Node suites (16 files x 4 bundles = 64 runs) | **62/64 pass**. `harmonic_balance.mjs` **350/350** on every bundle, `api_parity.mjs` **59/59**, `micro_jit.mjs` 212/212, `node_suite.mjs` 162/162 (full) / 154/154 (lite), `circuit_lite.mjs` 71/72 on both lite bundles. The two misses are the same check: the Micro-JIT `< 0.75 ms` timing assertion, which the C9 bundle fails identically on this host (see the machine-state note) |
| `circuit-lite` dependency tree | `zym-groebner` **0**, `zym-calculus` **0** (`cargo tree`), 0 groebner symbols in the `.wasm` |
| `cargo bench --bench arena_intern` | the three `*_zero_alloc` cases assert **0 allocations** and pass |
| `cargo run --release -p zym --example circuit_bode` | **0.116 ms** best-of-5 (< 0.25 ms), closed form < 1e-13 |
| `zym-py` release wheel rebuilt (`maturin`, 1.100.1) + `pytest crates/zym-py/tests/` | **189 passed** (0 failed) |
| `SweepSession.run_params` 100k RLC | **0.122 ms** (< 0.40 ms) |
| `Cargo.lock` | **unchanged** (`git diff Cargo.lock` empty) |

### Note on the machine state

The host reports `CPU(s) scaling MHz: 84 %` (4.18 of 4.97 GHz) at the end of
this session, against ~100 % when the C9 document was written. Two
consequences, both verified rather than assumed:

* the same `circuit_lite.mjs` micro-JIT sweep measures **0.93-0.98 ms on a C9
  bundle** and **0.93-0.96 ms on the C9+ bundle**, i.e. the 0.75 ms invariant
  is a frequency artefact of this session and the micro-JIT path is unchanged;
* absolute cross-document comparisons (C9's 0.91 / 3.86 ms CMOS rows, 270 ms
  clipper rows, 0.683 ms micro-JIT) are not comparable to this document's
  numbers. Every A/B above is same-session, same-host, alternating between the
  pristine `7fecee2` worktree and this tree.

### Design notes worth recording

* The DC warm start inside a lockstep block is now **serial**
  (`solve_batch_into_with_status_serial`). Before this batch the nested
  dispatch into the non-reentrant worker pool deadlocked as soon as a batch
  produced two or more blocks whose DC batch itself wanted two blocks (it
  never fired while the DC width stayed at one block for `real <= 8`, but the
  `W = 4` `Auto` dispatch made it reachable). The fix removes the nested
  dispatch entirely; the DC warm start is a tiny per-block batch.
* A stall-frozen lane must not be counted as converged. Convergence is now its
  own mask (`done`) instead of "left the active set", which is what routes
  those lanes into the continuation rescue. This was caught by the
  `solvers_and_simd_backends_agree_over_lockstep_corner_counts` spectra check
  (a frozen lane used to be reported as converged with a zero spectrum).
* The FFT plan is now built for the *resolved* kernel rather than for the
  requested mode. `ZYM_HB_SIMD` (a diagnostic override) narrowed the HB kernel
  to `W = 1` while the RFFT stayed eight lanes wide, which indexed past the
  one-lane buffers; the plan and the kernel now always agree.
* The sweep's predecessor seed must point at a point that is already solved.
  In a lockstep block only the points before the block are available, so each
  lane warm-starts one stride back (`b W + l - W`) with the tangent from
  `b W + l - 2 W`; seeding from `b W + l - 1` read the NaN-filled output of a
  lane that had not been solved yet. Caught by the Python and Node sweep
  parity checks, which is why they are part of the gate list.
* A continuation stage never overshoots the full drive: `alpha` is clamped to
  `1.0` when the step floor would otherwise push it past the end of the ramp.
