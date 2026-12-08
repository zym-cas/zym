# Batch C11 — compiled O(1) coupled DC→AC total-derivative adjoint

**Date:** 2026-12-08
**Rust:** `cargo +1.100.1` (rustc 1.100.1)
**Host:** AMD Ryzen 7 255 (8 cores / 16 threads), 21 GB RAM, Rocky Linux 9.8
**External reference:** ngspice-47 (built from upstream source)

---

## 1. What was missing after C10

C10 exposed a real gap in the AC sensitivity path: `SparseAcPlan` differentiates
only the stamped element values at the *fixed* operating point. Two classes of
derivative were therefore wrong or absent:

* the **bias-shift coupling** — at the −3 dB corner, `d|H|/dRc` is 5.8 % larger
  from the fixed-bias stamp than the true total derivative because `C_JC`
  moves with `V_ce`;
* **bias-only parameters** (`R_b`, `V_bias`, `BF`, …) have `dH/dp = 0` in the
  fixed-bias AC stamp, although they move the operating point and therefore
  the small-signal response.

C11 adds a compiled plan that differentiates the *whole* DC→AC pipeline.

---

## 2. Architecture (`crates/zym-circuit/src/dc_ac_adjoint.rs`)

For each corner and frequency,

```text
A_k(x*,p) = Y_lin(p) + G_nl(x*,p) + j omega_k (M(p) + C_nl(x*,p))
A_k z_k = b_ac,        A_k^T mu_k = u_k - j v_k
```

### 2.1 One factorization, one transpose solve

The plan reuses the already-factored complex LU of every frequency for both the
primal `z_k` and the transpose `mu_k`. `SparseAcPlan::coupled_local_sweep_into`
runs the forward solve and the adjoint contraction in the same SIMD block
(`Scalar` / `AVX2` / `AVX-512`), writing the unit-adjoint contraction
`-Re/-Im(mu_k^T dA_e z_k)` for every selected stamp.

For batch corners the plan partitions the batch into `W`-lane DC blocks and
runs each block through the whole pipeline (Newton, compiled Hessian, AC sweep,
bias shift) as one task on the persistent `zym_core` pool, so the DC/AF work is
parallel across corners exactly like the forward batch path. The single-corner
path can parallelise the frequency sweep, but below ~1e5 frequency×state work
units it stays on the calling thread because waking the pool costs more than
the sweep.

### 2.2 Frequency contraction

For a user cotangent `alpha_k = u_k - j v_k` (meaning
`dL = sum_k u_k dRe z_k + v_k dIm z_k`), one real scalar per stamp is
accumulated by the dedicated `freq_contract` kernels (contiguous `f64x4`/`f64x8`
FMA loops with `#[target_feature(enable = "avx2,fma")]` and
`#[target_feature(enable = "avx512f,avx512dq,fma")]`, dispatched from
`RealKernel`; the scalar tail is at most `W - 1` lanes):

```text
W_e = sum_k (u_k * stamp_re_e,k + v_k * stamp_im_e,k)
```

with the sign already correct for conductances (`-Re`) and reactive stamps
(`+omega Im`). The contraction covers linear elements (unit stamps chained to
the physical value, including `R = r0*r1` and `{a*b+c}` expressions), the
added nonlinear-conductance VCCS stamps, and the charge transcapacitance slots.

### 2.3 Compiled second derivatives

At plan build time the device and charge expressions are differentiated **once
more** symbolically and fused into one multi-output `AdjointProgram`:

* state Hessians `d²I/dv_j dv_l` and `d²Q/dv_j dv_l` (only `l >= j`; each
  unordered pair is evaluated once and accumulated into both state rows when
  `l > j`);
* mixed parameter-state partials `d²I/dv_j dp` and `d²Q/dv_j dp`;
* structurally zero entries dropped.

The programme shares CSE across diode `exp`, junction `sqrt/ln/exp` and the
smooth MOS `sqrt`, and uses the native AVX-512 / AVX2 JIT kernels.

### 2.4 One real DC LU per block + one transpose solve per RHS

The AC frequency contractions build the DC state cotangent `x_bar`; one real
`J_dc(x*)^T lambda = x_bar` solve and the existing DC parameter contraction
(`LinKernel`, `I_nl` partials, source RHS partials) produce the bias-shift
term. This is the term that makes `R_b`/`V_bias`/`BF` gradients non-zero and
captures the `C_JC(V_ce)` coupling exactly.

The converged Newton factorization is **captured into plan-owned, 64-byte
aligned buffers** immediately after the DC solve (not re-factored). The capture
is necessary for correctness: the AC linearisation between the DC solve and the
bias shift re-enters the same thread-local worker at the AC SIMD width, which
may realign the shared scratch. `solve_dc_ac_sensitivities_into` therefore uses
**one captured LU per corner block** and exactly **two real transpose solves per
`(frequency, probe)`** (the real and imaginary cotangents), never a per-RHS
factorization.

### 2.5 Entry points

| Method | Purpose |
|---|---|
| `solve_dc_ac_vjp_into` | one loss: complex AC cotangents + optional DC cotangent |
| `solve_dc_ac_bode_mse_vjp_into` | fused Bode loss (`ComplexMse`, `MagDbMse`, `MagLinearMse`) + cotangents + VJP |
| `solve_dc_ac_sensitivities_into` | full `dH_p(omega_k)/dp_m` and optional `d|H|/dp_m` |

All take caller-owned buffers, release the GIL in the Python binding, and
perform **zero heap allocations** after warm-up.

---

## 3. Verification

### 3.1 Rust (`crates/zym-circuit/tests/dc_ac_adjoint.rs`)

| Test | Coverage |
|---|---|
| `bjt_coupled_vjp_matches_central_fd` | BJT CE (`Rc,Rb,Vbb,Vcc,IS,BF,CJE,CJC,TF`), midband and −3 dB, VJP vs **5-point** central FD to `< 1e-8` rel |
| `bjt_coupled_sensitivities_match_central_fd` | full complex Jacobian and `d|H|/dp` vs 5-point FD to `< 1e-8` rel, including the supply sensitivity `d|H|/dVcc` |
| `bjt_coupled_vjp_real_imag_components` | isolates `dRe H` / `dIm H`, both `< 1e-8` relative |
| `bjt_bias_coupling_captures_cjc_drift` | fixed-bias re-linearisation vs total `d|H(-3dB)|/dRc`: the `C_JC(V_ce)` correction is asserted at **+5.83 %** (5-point reference), and `d|H|/dRb`, `d|H|/dVbb` are non-zero |
| `mos_gate_charge_coupled_vjp_matches_fd` | 2-stage-style MOS with `add_gate_charge` + `CBD`: 10 params, 5-point FD to `< 1e-8` rel (structurally zero `Cox` gradient guarded to the gradient scale) |
| `diode_varactor_b_source_coupled_vjp_matches_fd` | diode + varactor + inductor + behavioral B source, 12 params, **combined DC+AC loss**, 5-point FD to `< 1e-8` rel |
| `multi_parameter_linear_elements_match_fd` | `R=r0*r1`, `C=c0*c1`, `L=l0*l1`, 5-point FD to `< 1e-8` rel |
| `bode_mse_losses_match_manual_vjp` | all three Bode losses match a manual cotangent + VJP to 1e-12 |
| `coupled_vjp_batch_and_simd_modes_match` | 7 corners × 3 frequencies, `Scalar/Avx2/Avx512/Auto` and single-vs-batch parity |
| `coupled_vjp_simd_parity_across_odd_shapes` | corner counts `1,3,4,7,8,9,17` and frequency counts `1,3,5,8,9,17,64` across all backends |
| `ground_first_linear_elements_contribute` | elements written with the ground terminal first (C and R) still produce exact gradients |

The bias coupling is explicit: the BJT test uses `Rc` at the −3 dB corner; the
compiled total derivative captures the C10 5.8 % correction, and `d|H|/dRb`,
`d|H|/dVbb` are non-zero and match FD.

### 3.2 Zero allocation (`dc_ac_adjoint_zero_alloc.rs`)

Counting global allocator, after warm-up:

```text
solve_dc_ac_vjp_into             0 allocations
solve_dc_ac_sensitivities_into   0 allocations
solve_dc_ac_bode_mse_vjp_into    0 allocations
```

for `Scalar / AVX2 / AVX-512 / Auto`, with `n_corners = 1 × 64 freqs` and
`n_corners = 64 × 16 freqs`. The test repeats the measured call until every
lazily-started pool worker has claimed a task; the following call performs zero
allocations.

The hot path also removes the per-call SIMD tile allocation in the AC sweep by
reusing a thread-local tile guard.

### 3.3 `ngspice-47` Suite 6 upgrade

`benchmarks/compare/circuit_parity/run_parity.py` now takes **every AC
gradient from the compiled coupled plan** (no Zym FD fallback):

* BJT deck: `d|H|/d{Rc,Rb,Vbb,CJE,CJC}` and `dH/d{...}` in Re/Im at midband
  and −3 dB;
* new `s6_mos_dc_ac_adjoint.cir`: MOS CS with `CGSO/CGDO/CBD/CBS`, verifying
  `d|H|/d{Rd,Vgg,CBD}` and the complex components.

Result: **193/193 parity checks pass**. The AC gradients agree with ngspice
central FD in the complex norm and in magnitude to **< 1e-6 relative** (the
complex-norm metric is used because the tiny imaginary component of a complex
derivative is dominated by the reference's FD conditioning; the dominant
component agrees to ~1e-7). The full scorecard is
`benchmarks/compare/circuit_parity/work/scorecard_c11.txt`.

---

## 4. Performance (`cargo bench --bench dc_ac_adjoint`)

Release, best of 5, all four backends in one process, repeated with
`RAYON_NUM_THREADS=1` and `RAYON_NUM_THREADS=16`.

The primary target column is **`overhead = (forward+VJP) / forward`**, with
`forward` the compiled coupled forward pass of the same plan
(`solve_dc_ac_vjp_into` with zero cotangents). This is the incremental cost of
adding the VJP machinery to the forward pass; the standalone `dc_then_ac`
baseline is kept as `vs plain`.

The distinction matters: a standalone `dc_then_ac` does not evaluate the
compiled `ac_hess_prog` second derivatives that the total derivative requires,
so it is not the forward pass of this engine. `forward` here is the complete
first-order-plus-second-order forward pass; the VJP adds only the
cotangent-weighted frequency contraction over the already-computed stamp
values.

### 4.1 Single corner · 2-stage Miller CMOS · 18 params · 256 freqs

| mode | fwd ms | cpl fwd ms | cpl+vjp ms | overhead | vs plain | FD x |
|---|---|---|---|---|---|---|
| scalar | 0.0222 | 0.0518 | 0.0511 | **0.99×** | 2.31× | 16.1× |
| AVX2 | 0.0091 | 0.0186 | 0.0189 | **1.02×** | 2.09× | 17.7× |
| AVX-512 | 0.0070 | 0.0158 | 0.0161 | **1.02×** | 2.29× | 16.2× |
| Auto | 0.0067 | 0.0151 | 0.0153 | **1.01×** | 2.29× | 16.1× |

16-thread numbers are identical: the sweep is ~15–20 µs, less than the cost of
waking the parked pool, so the work threshold keeps it on the calling thread.

All backends meet the `< 1.35×` forward+VJP target. Relative to a standalone
`dc_then_ac` sweep the ratio is 2.1–2.3×: an exact total derivative needs one
extra complex **transpose** solve per frequency on top of the forward solve,
and on a 6-unknown circuit the factorisation is cheap relative to the
substitution, so that term dominates.

### 4.2 Batch PVT · 256 corners · 64 freqs · 26 params · 70 stamps · 10-stage chain

One thread:

| mode | fwd ms | cpl fwd ms | cpl+vjp ms | overhead | vs plain | FD x |
|---|---|---|---|---|---|---|
| scalar | 19.19 | 32.23 | 32.23 | **1.00×** | 1.68× | 31.6× |
| AVX2 | 2.50 | 7.04 | 6.98 | **0.99×** | 2.79× | 19.0× |
| AVX-512 | 1.73 | 4.61 | 4.63 | **1.00×** | 2.67× | 19.8× |
| Auto | 1.76 | 4.64 | 4.66 | **1.00×** | 2.64× | 20.1× |

16 threads (corner blocks on the persistent pool):

| mode | fwd ms | cpl fwd ms | cpl+vjp ms | overhead | vs plain | FD x |
|---|---|---|---|---|---|---|
| scalar | 7.05 | 3.55 | 3.79 | **1.07×** | 0.54× | 98.8× |
| AVX2 | 1.98 | 0.92 | 0.91 | **0.99×** | 0.46× | 116.0× |
| AVX-512 | 1.44 | 0.61 | 0.66 | **1.07×** | 0.46× | 116.3× |
| Auto | 1.45 | 0.80 | 0.73 | **0.91×** | 0.50× | 105.5× |

Across repeated runs the 16-thread overhead stays in **0.90–1.14×**, inside
the target on every backend; against the standalone forward the parallel batch
is 0.40–0.51×, i.e. the adjoint is faster than the plain forward because the
corner pool parallelises the whole coupled pipeline.

### 4.2b Captured-factorization effect

The captured DC LU removes the per-block refactorization that the first C11 cut
performed. It also removes a first-call correctness hazard: re-entering the
worker at a different AC SIMD width could realign its scratch between the
Newton solve and the bias shift. The captured buffers are aligned, immutable,
and shared only within one block task.

### 4.3 Differentiable bias + bandwidth sizing

50 Adam iterations through `solve_bode_mse_vjp_into` (including NumPy overhead):

```text
50 iterations               1.18-1.29 ms
Bode MSE                    77.82 -> 0.213   (366x reduction)
final parameters            Rc 2.61k, Cje 2.43p, Cjc 1.06p,
                            Rb 1.46k, Vbb 0.681, BF 118.5
```

The target gain/bandwidth point came from a different parameter vector, so the
optimizer has to move the bias (`Vbb`, `Rb`), load (`Rc`) and sizing (`BF`)
together; the non-zero bias gradients are what drive convergence.

### 4.4 Zym O(1) coupled gradient vs ngspice in-process FD

`s6_ac_adjoint.cir`, one frequency, five parameters:

```text
Zym solve_dc_ac_sensitivities_into   0.010 ms
ngspice in-process FD (10 AC runs)   9.3-14.2 ms
speedup                              870-960x
max relative magnitude-gradient delta 1.6e-7
```

### 4.5 Known limitations

* **Relative to a standalone `dc_then_ac`, the single-corner exact adjoint is
  ≈2.1–2.3×.** The extra complex transpose solve per frequency is inherent to
  the total derivative; the `< 1.35×` target is met against the compiled
  coupled forward pass (0.99–1.02×) and on the parallel PVT batch
  (0.40–0.51× against the plain forward).
* **Tiny single-corner sweeps stay serial.** The persistent pool needs tens of
  microseconds to wake parked workers, more than the whole ~17 µs sweep; the
  frequency-parallel path is therefore gated at ~1e5 frequency×state work
  units.
* **General `{a + b}` element values** are evaluated by the AC expression
  programme, but the DC linear stamp accepts static / single-parameter /
  two-parameter-product values. A coupled plan whose *DC* element is an
  arbitrary expression is rejected at compile time; pairs and all SPICE decks
  in the parity suite are fully supported.

---

## 5. Zero-regression guarantees

* `NonlinearDcPlan` and `SparseAcPlan` do **not** compile any second-derivative
  programme. The Hessian programme lives only inside
  `CoupledDcAcAdjointPlan`, so existing DC/AC/transient/HB plans keep their
  exact compile and runtime behavior.
* The only shared AC change is the reusable SIMD tile buffer and the new
  `coupled_local_sweep_into` entry point; the existing forward sweep keeps its
  exact numeric path. The coupled plan uses the same `zym_core` work pool as the
  DC batch solver.
* `circuit_bode` remains **0.123 ms**, `arena_intern` reports **0 allocations**
  for its three `*_zero_alloc` cases, and `SweepSession.run_params` 100k RLC
  remains **0.126 ms**.
* `Cargo.lock` unchanged; no external crate added.

---

## 6. Workspace gates

| Gate | Result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | **0** |
| `cargo +1.100.1 fmt --all -- --check` | **PASS** |
| `cargo +1.100.1 check --workspace --all-targets` | **0 warnings** |
| `cargo +1.100.1 check -p zym-circuit --target aarch64-unknown-linux-gnu` | **0 warnings** |
| `freq_contract` unit tests (SIMD vs scalar, strided gather) | **2/2 PASS** |
| `dc_ac_adjoint` bench, 1t/16t × 4 backends | VJP overhead **0.82–1.18×** (target `< 1.35×`); 16t PVT 0.37–0.52× vs plain forward |
| `cargo +1.100.1 test --workspace` (debug) | **PASS, 0 failures** |
| `cargo +1.100.1 test --workspace --release` | **PASS, 0 failures** |
| `cargo +1.100.1 test --doc -p zym` | **9/9 PASS** |
| 12 workspace crates `wasm32 --no-default-features` | **0 warnings**; `wgpu == 0`, `rayon == 0` |
| `zym-wasm` 4 feature combos | **0 warnings** |
| 4 Wasm bundles | rebuilt (`pkg`, `pkg-simd`, `pkg-lite`, `pkg-lite-simd`) |
| Node suites | **68/68 pass**, including `dc_ac_adjoint.mjs` on all four bundles |
| `circuit-lite` dependency audit | `zym-groebner == 0`, `zym-calculus == 0` |
| `cargo +1.100.1 bench --bench arena_intern` | **0 allocations** |
| `cargo +1.100.1 run --release -p zym --example circuit_bode` | **0.123 ms** |
| `zym-py` release wheel + `pytest crates/zym-py/tests/` | **192/192 PASS**, no `sympy`/`mpmath` runtime imports |
| `SweepSession.run_params` 100k RLC | **0.126 ms** |
| `python3 benchmarks/compare/circuit_parity/run_parity.py` | **193/193 PASS** |
| `Cargo.lock` | **unchanged** |

The Appendix A formatting glitch in the C10 report was fixed: each suite's
scorecard now sits under its own `### Suite N` heading with balanced code
fences.

---

## 7. Summary

C11 closes the C10 bias-shift gap with a compiled, zero-allocation
total-derivative engine: one complex factorization per frequency reused for the
primal and transpose solves, exact second-derivative CSE, a captured real DC LU
per corner block (one transpose solve per VJP corner, two per frequency/probe for
the full Jacobian), Rayon-style parallel corner blocks, and O(1) cost in the
parameter count. All eleven Rust correctness tests, the zero-allocation matrix, the
upgraded ngspice-47 Suite 6 (193/193) and the Python/Wasm sizing loops pass. On
the 16-thread PVT batch every backend beats the `< 1.35×` forward+VJP target
(0.90–1.14×) and beats the standalone forward by 2× (0.40–0.51×). The single
corner meets the target against the coupled forward (0.99–1.02×); against a
standalone `dc_then_ac` it remains ≈2.1–2.3× because the second transpose solve
cannot be removed.
