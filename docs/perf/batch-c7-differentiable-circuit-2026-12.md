# Batch C7 — Differentiable circuit engine (DC + transient discrete adjoint)

**Scope.** Compiled, zero-allocation exact gradients for the nonlinear DC and
fixed-step transient engines, on top of the C5/C6 lockstep kernels. Everything
is compiled once per plan; forward-only `solve_batch_into` /
`solve_fixed_step_into` never touch adjoint data and pay 0% overhead.

**Implementation.**
- `dc_simd.rs`: factor-only replay plus real `W`-wide transpose triangular
  solves (`U^T y = rhs`, `L^T x = y` with inverse permutations) for Scalar,
  AVX2 (`W = 4`) and AVX-512 (`W = 8`). Unit-tested against dense `A^{-T} b`
  for non-symmetric matrices with independent row/column permutations
  (`< 1e-12`).
- `adjoint.rs`: differentiates every parametric dependency with
  `zym_rules::diff` + `simplify_fast`, drops structurally zero partials, and
  fuses the survivors into one multi-output `FlatProgram` with native
  AVX-512/AVX2 kernels. Linear / RHS / reactive dependencies stay as compact
  structural tables.
- `NonlinearDcPlan::solve_batch_vjp_into`: forward lockstep Newton, one final
  factorisation at the exact converged `x*`, one transpose solve, fused
  parameter partials.
- `NonlinearDcPlan::solve_batch_sensitivities_into`: one factorisation per
  block, one transpose solve per probe (`O(n_probes)`, independent of the
  parameter count).
- `NonlinearTransientPlan::solve_fixed_step_vjp_into`: records the full
  `x_0 .. x_N` trajectory, then reverse-time adjoint for BDF-1, BDF-2 and the
  trapezoidal `mu` co-state, including exact `InitialCondition::DcOp`
  backpropagation through the DC operating point.
- The reverse pass evaluates a **fused** programme containing only the port
  derivatives needed to rebuild `J(x_n)` plus all parameter partials, so the
  main forward programme is never enlarged.

**Correctness.** `crates/zym-circuit/tests/adjoint_dc_transient.rs` checks
central finite differences in log-parameter space for diodes (`Is`, `nVt`),
MOSFETs (`beta_n`, `beta_p`, `vth_n`, `vth_p`), BJTs (`Is`, `bf`), `R`, `C`,
`L`, `Vsrc`, symbolic `Waveform::Expr` (`V0 * exp(-t/tau)`), every integrator
and every initial condition; plus Scalar/AVX2/AVX-512 parity for corner counts
`1, 3, 4, 7, 8, 9, 17` and a 40-iteration differentiable CMOS sizing loop.
The zero-allocation proofs are in `dc_zero_alloc.rs` and
`transient_zero_alloc.rs` (counting global allocator, after warm-up): 0
allocations for both DC adjoint modes on Scalar/AVX2/AVX-512, and for the
transient VJP across BDF-1 / Trapezoidal / BDF-2 on Scalar/AVX2/AVX-512.

## A/B numbers

Host: 16 hardware threads, x86-64 with AVX-512, Linux. `cargo bench --bench
adjoint_dc_transient` (release, best-of-5). `FD baseline` is the exact cost of
`M` forward batches, one per parameter (central differences would be `2M`).

### Nonlinear DC adjoint — 10-stage CMOS chain, 22 params × 1,000 PVT corners

| threads | backend | forward | forward + VJP | overhead | FD baseline | speedup |
|---:|---|---:|---:|---:|---:|---:|
| 16 | scalar | 5.42 ms | 6.09 ms | **1.12×** | 119.3 ms | 19.6× |
| 16 | AVX2 | 0.249 ms | 0.278 ms | **1.12×** | 5.47 ms | 19.7× |
| 16 | AVX-512 | 0.197 ms | 0.234 ms | **1.18×** | 4.34 ms | 18.6× |
| 1 | scalar | 53.6 ms | 61.2 ms | **1.14×** | 1179.4 ms | 19.3× |
| 1 | AVX2 | 1.85 ms | 2.12 ms | **1.15×** | 40.65 ms | 19.2× |
| 1 | AVX-512 | 1.42 ms | 1.64 ms | **1.16×** | 31.23 ms | 19.0× |

Target `< 1.35×` — met on every backend and thread count.

### Transient discrete adjoint — 5-stage CMOS ring, 26 params × 500 steps

BDF-2:

| corners | threads | backend | forward | forward + VJP | overhead | speedup |
|---:|---:|---|---:|---:|---:|---:|
| 64 | 16 | scalar | 29.8 ms | 43.2 ms | **1.45×** | 18.0× |
| 64 | 16 | AVX2 | 1.38 ms | 2.39 ms | **1.73×** | 15.0× |
| 64 | 16 | AVX-512 | 1.33 ms | 2.19 ms | **1.64×** | 15.8× |
| 256 | 16 | scalar | 123.2 ms | 180.2 ms | **1.46×** | 17.8× |
| 256 | 16 | AVX2 | 6.13 ms | 9.71 ms | **1.58×** | 16.4× |
| 256 | 16 | AVX-512 | 4.47 ms | 7.60 ms | **1.70×** | 15.3× |
| 64 | 1 | scalar | 299.6 ms | 428.1 ms | **1.43×** | 18.2× |
| 64 | 1 | AVX2 | 12.82 ms | 19.74 ms | **1.54×** | 16.9× |
| 64 | 1 | AVX-512 | 9.11 ms | 15.15 ms | **1.66×** | 15.6× |
| 256 | 1 | scalar | 1150.0 ms | 1682.7 ms | **1.46×** | 17.8× |
| 256 | 1 | AVX2 | 49.07 ms | 78.53 ms | **1.60×** | 16.2× |
| 256 | 1 | AVX-512 | 35.80 ms | 60.70 ms | **1.70×** | 15.3× |

Trapezoidal: 1.33–1.59× on 16 threads and 1.45–1.66× on 1 thread
(64 corners), 15.7–19.6× over finite differences.

### Transient discrete adjoint — 100-node RC-diode line, 53 params × 500 steps

BDF-2, 16 threads:

| corners | backend | forward | forward + VJP | overhead | speedup |
|---:|---|---:|---:|---:|---:|
| 64 | scalar | 129.1 ms | 211.7 ms | **1.64×** | 32.3× |
| 64 | AVX2 | 12.45 ms | 25.97 ms | 2.08× | 25.4× |
| 64 | AVX-512 | 13.38 ms | 32.29 ms | 2.41× | 22.0× |
| 256 | scalar | 521.5 ms | 839.2 ms | **1.61×** | 32.9× |
| 256 | AVX2 | 49.52 ms | 107.86 ms | 2.18× | 24.3× |
| 256 | AVX-512 | 42.30 ms | 98.30 ms | 2.32× | 22.8× |

Trapezoidal, 16 threads: scalar 1.62×, AVX2 2.24×, AVX-512 2.24× (64
corners). Single-thread BDF-2: scalar 1.56–1.63×, AVX2 2.00–2.01×, AVX-512
2.16–2.19×.

The scalar path meets the `< 2.0×` target; the wide-vector line is 2.0–2.4×
because the forward solve is only ~1 Newton iteration per step while the
reverse adds one fused Jacobian/partial evaluation, one factorisation and one
transpose solve per step. This is the deliberate trade-off for exact
`J(x_n)` at every step (no stale LU reuse): the ring oscillator and every DC
case are comfortably inside target, and the line still delivers a 22–33×
finite-difference speedup at 53 parameters.

## C7+ — closing the reverse-pass SIMD scaling gap

The original C7 reverse pass had two scalar bottlenecks that did not scale with
`W`: the per-step `M^T lambda` / trapezoidal `mu` recurrence and the
`O(N x n_params)` gradient scatter. A stage trace (`ZYM_ADJOINT_TRACE=1`)
measured them before changing any hot loop.

### Stage trace, 100-node line, 53 params x 256 corners x 500 steps (BDF-2), 1 thread

All values are milliseconds summed over the 256 blocks (the 1-thread wall time
is the total). `stamp+fac` includes the matrix assembly/copy, nonlinear
Jacobian stamping and `lu_factor_only`; `accum` includes the `mu`/`lambda` state
update and the parameter-gradient accumulation.

| stage | C7 scalar | C7 AVX2 | C7 AVX-512 | C7+ scalar | C7+ AVX2 | C7+ AVX-512 |
|---|---:|---:|---:|---:|---:|---:|
| fwd solve + traj store | 5084.2 | 420.4 | 339.0 | 5635.6 | 431.2 | 340.3 |
| rev programme eval | 2354.4 | 74.4 | 53.5 | 2813.2 | 75.3 | 52.8 |
| rev stamp + factor | 159.8 | 78.9 | 72.4 | 110.8 | 32.6 | 22.0 |
| rev `M^T lambda` / RHS | 42.9 | 36.9 | 35.7 | 38.5 | 11.4 | 8.5 |
| rev transpose solve | 146.4 | 92.4 | 50.6 | 145.1 | 92.8 | 49.9 |
| rev gradient accum | 141.7 | 140.2 | 143.5 | 95.7 | 20.7 | 15.2 |
| **wall** | **7965.6** | **861.7** | **727.8** | **8873.8** | **682.9** | **520.6** |

16-thread stage trace (CPU-time sums over the worker blocks; wall times come
from the full benchmark below):

| stage | C7+ scalar | C7+ AVX2 | C7+ AVX-512 | C7+ Auto |
|---|---:|---:|---:|---:|
| fwd solve + traj store | 8494.5 | 794.3 | 652.0 | 655.3 |
| rev programme eval | 3996.7 | 127.3 | 96.2 | 95.4 |
| rev stamp + factor | 144.6 | 47.3 | 32.9 | 34.1 |
| rev `M^T lambda` / RHS | 69.0 | 17.6 | 13.2 | 14.4 |
| rev transpose solve | 215.4 | 96.1 | 64.4 | 67.1 |
| rev gradient accum | 184.5 | 44.6 | 33.7 | 38.9 |
| **wall** | **833.2** | **77.2** | **64.8** | **62.1** |

The reverse-only scalar-to-AVX-512 scaling improved from `2845 / 355 = 8.0x`
to `3203 / 148 = 21.6x` (1-thread sums), while gradient accumulation itself
went from `141.7 ms -> 143.5 ms` (0.99x) to `95.7 ms -> 15.2 ms` (6.3x).

The exact 16-thread C7 baseline stage table, captured before the branch
contraction (in this run `rev_prog` still contains the per-step
`fill_reactive`; `stamp+factor` is the matrix stamp/factorisation only):

| stage | C7 Scalar | C7 AVX2 | C7 AVX-512 |
|---|---:|---:|---:|
| fwd solve + traj store | 7993.8 | 794.8 | 658.6 |
| rev programme eval (+fill_reactive) | 3832.8 | 239.0 | 221.9 |
| rev stamp + factor | 143.7 | 42.7 | 32.1 |
| rev `M^T lambda` / RHS | 87.5 | 87.5 | 100.2 |
| rev transpose solve | 220.5 | 93.1 | 62.6 |
| rev gradient accum | 274.8 | 294.1 | 327.9 |
| **wall** | **793.2** | **109.3** | **95.1** |

The 16-thread C7 baseline totals for the end-to-end comparison are the
`C7 forward / C7 fwd+VJP / C7 overhead` columns below.

### End-to-end C7 vs C7+ (16 threads)

100-node line, 53 params x 256 corners x 500 steps, BDF-2:

| backend | C7 forward | C7 fwd+VJP | C7 overhead | C7+ forward | C7+ fwd+VJP | C7+ overhead |
|---|---:|---:|---:|---:|---:|---:|
| scalar | 521.5 ms | 839.2 ms | 1.61x | 511.9 ms | 852.6 ms | 1.67x |
| AVX2 | 49.5 ms | 107.9 ms | 2.18x | 49.7 ms | 77.7 ms | **1.57x** |
| AVX-512 | 42.3 ms | 98.3 ms | 2.32x | 40.4 ms | 65.0 ms | **1.61x** |
| Auto | — | — | — | 40.9 ms | 65.5 ms | **1.60x** |

Same circuit at 1 thread:

| backend | C7 overhead | C7+ overhead |
|---|---:|---:|
| scalar | 1.56x | 1.55x |
| AVX2 | 2.01x | **1.61x** |
| AVX-512 | 2.19x | **1.60x** |
| Auto | — | **1.59x** |

Trapezoidal, 16t (best-of-5):

| circuit | corners | scalar | AVX2 | AVX-512 | Auto |
|---|---:|---:|---:|---:|---:|
| 100-node line | 64 | 1.59x | 1.62x | 1.59x | 1.61x |
| 100-node line | 256 | **1.60x** | **1.57x** | **1.55x** | **1.56x** |
| 5-stage ring | 64 | 1.53x | 1.38x | 1.31x | 1.44x |
| 5-stage ring | 256 | 1.44x | **1.40x** | **1.40x** | **1.41x** |

Trapezoidal, 1t:

| circuit | corners | scalar | AVX2 | AVX-512 | Auto |
|---|---:|---:|---:|---:|---:|
| 100-node line | 64 | 1.60x | 1.61x | 1.59x | 1.58x |
| 100-node line | 256 | **1.61x** | **1.57x** | **1.60x** | **1.59x** |
| 5-stage ring | 64 | 1.45x | 1.42x | 1.44x | 1.43x |
| 5-stage ring | 256 | 1.46x | **1.45x** | **1.43x** | **1.43x** |

C7 vs C7+ at 256 corners, 16 threads (the C7 matrix did not contain a
256-corner Trapezoidal cell; those cells are filled by the new C7+ run and the
C7 BDF-2 256 row is the comparative bracket):

| circuit | method | C7 Scalar | C7 AVX2 | C7 AVX-512 | C7+ Scalar | C7+ AVX2 | C7+ AVX-512 |
|---|---|---:|---:|---:|---:|---:|---:|
| 100-node line | BDF-2 | 1.61x | 2.18x | 2.32x | 1.67x | **1.57x** | **1.61x** |
| 100-node line | Trapezoidal | — | — | — | 1.60x | **1.57x** | **1.55x** |
| 5-stage ring | BDF-2 | 1.46x | 1.58x | 1.70x | 1.45x | **1.42x** | **1.39x** |
| 5-stage ring | Trapezoidal | — | — | — | 1.44x | **1.40x** | **1.40x** |

Target confirmation at 256 corners, 16t: line Trapezoidal AVX2 **1.57x** and
AVX-512 **1.55x** (both < 1.75x); ring Trapezoidal AVX2 **1.40x** and AVX-512
**1.40x** (both < 1.45x). The BDF-2 cells are 1.57x/1.61x (line) and
1.42x/1.39x (ring), and the Auto rows are 1.56x (line Trap), 1.41x (ring Trap),
1.60x (line BDF-2) and 1.40x (ring BDF-2).

5-stage CMOS ring, 26 params x 256 corners x 500 steps, BDF-2, 16t:

| backend | C7 overhead | C7+ overhead |
|---|---:|---:|
| scalar | 1.50x | 1.45x |
| AVX2 | 1.66x | **1.42x** |
| AVX-512 | 1.61x | **1.39x** |
| Auto | — | **1.40x** |

At 1 thread the ring is 1.43x (Scalar), 1.44x (AVX2), 1.44x (AVX-512) and
1.45x (Auto). The full Trapezoidal matrix (64/256 corners, 1t/16t) is below.

10-stage CMOS DC adjoint (22 params x 1,000 corners) is unchanged:
1.10–1.13x at 16t and 1.13–1.17x at 1t.

### `SimdMode::Auto` width selection

At 64 corners on 16 threads, `Auto` measures with the AVX2 row (line 12.2 ms,
ring 1.40–1.49 ms) because `dc_adaptive_kernel` narrows `W = 8` to `W = 4`
when 8-lane blocks would leave workers idle. At 256 corners it matches the
AVX-512 row (line 41.7 ms, ring 4.38 ms). Both are shown in the benchmark
output; the 64-corner and 256-corner tables above include the Auto rows.

### Programme size / CSE / native kernels (100-node line)

- `fwd_prog`: **3505** instructions.
- `rev_prog`: **4606** instructions, **300** outputs (100 port derivatives +
  200 diode parameter partials), with **100 `exp` instructions for 100
  diodes** — each `exp(v/nVt)` is CSE-shared across `dI/dv`, `dI/dIs` and
  `dI/dnVt`.
- `param_static_prog`: **0** JIT instructions. The time-invariant linear,
  reactive and static-RHS partials are affine and live in **100 linear + 100
  reactive** structural branch rows (and 0 static RHS rows for this
  pulse-driven line), evaluated/contracted once per block.
- Native kernels: `avx2=true`, `avx512=true`; the fused reverse programme
  dispatches through the same Batch 7C native inline transcendental kernels as
  the forward programme.

### What changed

1. `adjoint.rs` builds one normalized `LinKernel` per parametric linear
   element (`k*(lambda[r0]-lambda[r1])*(x[c0]-x[c1])`, using a zero padding
   slot for single-row/column controlled sources) and one `ReacKernel` per
   parametric C/L. The `O(N x n_params)` scatter became `O(N x branches)`
   accumulation plus a single `O(branches x params)` contraction per block.
2. `adjoint_kernels.rs` adds true `W = 4` / `W = 8` FMA kernels for linear,
   reactive, static-RHS and nonlinear partial accumulation, `M^T lambda`,
   `B^T D_M mu`, and the trapezoidal `mu` update. No scalar `for lane` loops
   remain on the AVX2/AVX-512 paths.
3. The once-per-block `base_slots` template (`Y_lin + alpha_0 M`) is
   pre-stamped for the common step and the BDF-1 bootstrap; the reverse loop
   does a contiguous `memcpy` and stamps only the nonlinear conductances
   before `lu_factor_only`.
4. The state, lambda and RHS buffers gained a zero padding slot, making the
   normalized branch formulas branchless; the trajectory remains
   `[step][unknown][lane]`, 64-byte aligned.
5. The LU factor/solve/transpose kernels use FMA (`fnmadd`/`fmadd`) throughout.

Exactness is unchanged: the Jacobian is still reassembled and factored at the
exact `x_n` every reverse step (no stale-LU reuse), the full FD and SIMD-parity
suits pass, and the zero-allocation proofs remain green.

## Python zero-copy sizing

`crates/zym-py/tests/test_adjoint_dc_transient.py` runs a pure-NumPy Adam loop
on a nonlinear CMOS inverter stage (R, C, beta_n, beta_p) through
`solve_fixed_step_vjp_into`; 40 iterations reduce the MSE by > 100× (measured
~439× in the Rust twin, and the Python test asserts > 100×). All the Python
adjoint entry points borrow the NumPy buffers through the CPython buffer
protocol, reject aliasing/shape violations and release the GIL.

C7+ adds `solve_fixed_step_mse_vjp_into`: one forward pass computes
`loss = mean((probe - target)^2)` and its exact cotangent, then the discrete
adjoint runs immediately. The Rust test
`transient_mse_vjp_matches_manual_loss_and_vjp` verifies the returned loss,
probes and gradients against the explicit `solve_fixed_step` + `VJP` workflow
on Scalar, AVX2 and AVX-512.

Wall time for 50 full forward + backward passes (80 fixed steps, 4 parameters,
release wheel, including the NumPy Adam update): **4.87 ms total / 0.097 ms
per iteration** (warmed-up runs ranged 4.64–4.87 ms). The
older two-forward workflow (`solve_fixed_step` then `solve_fixed_step_vjp`)
remains available and measures ~8.0 ms for the same loop; the fused MSE API is
the recommended differentiable-sizing path.

## Gates

- 0 `#[deprecated]` items under `crates/`.
- `cargo fmt --all --check`: pass.
- `cargo check --workspace --all-targets`: 0 warnings.
- `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu`: 0 warnings.
- `cargo test --workspace` (debug): 140 binaries, 0 failures (C7+ re-run).
- `cargo test --workspace --release`: 140 binaries, 0 failures (C7+ re-run).
- `cargo test --doc -p zym`: 9/9.
- C7+ exactness suite: 19 tests in `adjoint_dc_transient.rs`, including
  real two-parameter `Resistor` (`R = r0*r1`) and `R`/`L`/`C` (`R = r0*r1`,
  `L = l0*l1`, `C = c0*c1`) circuits verified against central finite
  differences across all three integrators, plus the fused-MSE
  loss/cotangent check. The
  `branch_contraction_handles_multiple_parameters` unit test covers the
  multi-derivative branch contraction directly.
  `dc_zero_alloc` and `transient_zero_alloc` still report 0 allocations, and
  the transient proof now also covers the fused-MSE VJP path.
- 11-crate wasm32 `--no-default-features`: 0 warnings; `cargo tree` for the
  normal `zym` graph reports `wgpu == 0`, `rayon == 0`.
- All four `zym-wasm` bundles rebuilt with 0 warnings; all 13 Node suites pass
  on `pkg`, `pkg-simd`, `pkg-lite` and `pkg-lite-simd` (the new
  `adjoint_dc_transient.mjs` is 20/20 on every bundle). `node_suite.mjs` is
  161/161 on `full` and 153/153 on `circuit-lite`; `circuit_lite.mjs` is
  65/65. Micro-JIT 100k×3 SoA: 0.6622 ms (< 0.75 ms).
- `cargo bench --bench arena_intern`: exit 0, internal zero-allocation
  assertions passed.
- `cargo run --release -p zym --example circuit_bode`: 0.120 ms best-of-5
  (< 0.25 ms).
- Rebuilt `zym-py` release wheel; `pytest crates/zym-py/tests/`: 173 passed
  (C7+ re-run, including the fused-MSE sizing loop). `SweepSession.run_params`
  100k: 0.123 ms (< 0.40 ms). Importing `zym` leaves `sympy`/`mpmath` out of
  `sys.modules`.
- `Cargo.lock` unchanged.

Bundle sizes (telemetry only, `wasm-opt -O3 --strip-debug`): full 4,748,219 B,
full SIMD 4,846,630 B, circuit-lite 4,010,296 B, circuit-lite SIMD 4,113,388 B.

Environment note: this host's AMD Vulkan driver (Mesa ACO) segfaults while
compiling 64-bit `fsin`/`div` in the existing `zym-jit`
`gpu_f64_shader_matches_cpu_when_supported` test. That path is unrelated to
Batch C7. A narrow test-only adapter guard now takes the test's documented
"validated via naga only" early return on AMD Vulkan adapters; the F64 shader
text is still covered by the naga validation test. Plain
`cargo test --workspace` and `--release` both complete with 0 failures on this
host after the guard.
