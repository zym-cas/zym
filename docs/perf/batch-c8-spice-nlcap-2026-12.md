# Batch C8 — Charge-conserving nonlinear capacitors & SPICE `.cir` frontend

Date: 2026-12-06
Scope: `crates/zym-circuit`, `crates/zym`, `crates/zym-py`, `crates/zym-wasm`
Toolchain: `rustc 1.100.1` (workspace `rust-version = "1.100"`)

## 0. Summary

Batch C8 adds a **charge-conserving nonlinear capacitance** primitive to the
differentiable circuit engine and a **zero-dependency SPICE `.cir` frontend**:

| deliverable | state |
|---|---|
| `NonlinearNetlist::add_nonlinear_charge` | general `i = dQ/dt` element (`Q(v_1..v_m; p)`) |
| `add_junction_cap` / `add_diode_with_cap` / `add_gate_charge` | smooth SPICE junction + diffusion + Meyer gate charges |
| DC | charges add **0** residual / Jacobian work (`dQ/dt = 0`) |
| small-signal AC | exact `j*omega*dQ/dv_j` transcapacitance stamps |
| fixed-step transient | BDF-1 / Trapezoidal / BDF-2, charge-conserving companion model |
| discrete adjoint | summation-by-parts, one reverse-programme evaluation per step |
| SPICE frontend | `.param`, `.subckt`/`.ends`, `.model`, `.ic`, `.op/.dc/.ac/.tran`; `R C L V I G E F H B D M Q X` |
| bindings | Rust (`zym`), Python (+`.pyi`), Wasm (`full` **and** `circuit-lite`) |

`Cargo.lock` is byte-identical to the C7+ baseline (`git diff Cargo.lock`
empty), no `#[deprecated]` items exist, and the `circuit-lite` Wasm graph still
has `wgpu == 0`, `rayon == 0`, `zym-groebner == 0`, `zym-calculus == 0`.

Because `zym-circuit` must not gain `zym-syntax` (that would rewrite
`Cargo.lock`), the `.cir` frontend carries its own ~350-line Pratt expression
parser that interns directly into the netlist arena. It supports `+ - * / ^`,
parentheses, `exp/ln/log10/sqrt/sin/cos/tan/sinh/cosh/tanh/asin/atan/abs/pow`,
`pi`, `e`, `t`, SI suffixes, and `V(a[,b])` probes for `B` sources.

## 1. Engine design

### 1.1 Charge element

`NonlinearCharge { out_p, out_n, ports, charge }` mirrors `NonlinearCurrent`:
the element pushes `i_Q = dQ/dt` from `out_p` to `out_n`, with
`v_j = V(ports[j].0) - V(ports[j].1)`. A two-terminal varactor and a
multi-terminal `Q_g(V_gs, V_gd, V_gb)` transcapacitance are the same object.

The SPICE depletion charge is the exact integral of
`C(V) = Cj0 (1 - V/Vj)^-M` below `Fc Vj`, with a branchless `C-infinity` knee:

```
u      = Fc Vj - V                     d      = 1e-6 Vj
r      = sqrt(u^2 + d^2)               (one shared root)
u_plus = (u + r) / 2                   V_ex   = (r - u) / 2
V_clamp = Fc Vj - u_plus
Q = Cj0 Vj/(1-M) (1 - (1 - V_clamp/Vj)^(1-M))
  + C_fc V_ex + C'_fc V_ex^2 / 2
```

* `V_clamp < Fc Vj < Vj` everywhere, so `1 - V_clamp/Vj > 0`: no `NaN`, no
  negative capacitance, no `if/else` (fully vectorizable).
* `z = V - Fc Vj = -u`, so `sqrt(z^2 + d^2)` in the continuation term is the
  same root `r`; the charge expression evaluates one `sqrt` per device.
* The smoothing perturbs the analytic charge by `O(d^2/4u^2) ~ 1e-13` below
  the knee and is exponentially exact away from it.
* `M == 1` (constant) uses the closed form `-Cj0 Vj ln(1 - V/Vj)`.
* `add_diode_with_cap` shares the overflow-safe `exp(Vd/nVt)` CSE node between
  the forward current, the diffusion charge `tt * I_diode` and the depletion
  charge.
* Repeated subcircuit devices are memoised by resolved parameter-expression id,
  so a 100-instance hierarchical deck builds each device expression once.

### 1.2 DC and AC

At DC `dQ/dt = 0`, so charges are **absent** from the residual, the Jacobian
and the sparsity pattern of `NonlinearDcPlan`. The only additional work is a
separate small programme of exact `dQ/dv_j` outputs that the AC linearization
evaluates once per operating point.

`SparseAcPlan` gained an out-of-netlist reactive slot list
(`compile_with_extra`): each entry contributes
`a1[row][col] += value` (the imaginary `j*omega*C` part). The pattern, the
Markowitz ordering and the factorization schedule still compile **once**. A
charge contributes up to four stamps per control port
(`(out_p,out_n) x (ctrl+,ctrl-)` with `(+, -, -, +)`), which covers both
symmetric two-terminal capacitors and multi-terminal transcapacitances.

### 1.3 Transient companion model

`Q(x_n)` and every `dQ/dv_j` are fused into the **same** forward `FlatProgram`
as the device currents. Per step:

| integrator | `i_Q` | Jacobian stamp |
|---|---|---|
| BDF-1 (and every step 1) | `(Q_n - Q_{n-1})/h` | `+(1/h) dQ/dv` |
| BDF-2 (`n >= 2`) | `a0 Q_n + a1 Q_{n-1} + a2 Q_{n-2}`, `a0 = 3/2h, a1 = -2/h, a2 = 1/2h` | `+a0 dQ/dv` |
| Trapezoidal (`n >= 2`) | `(2/h)(Q_n - Q_{n-1}) - i_{Q,n-1}` | `+(2/h) dQ/dv` |

History lives in 64-byte-aligned TLS buffers (`q_val`, `q_prev`, `q_prev2`,
`iq_prev`, `q_hist`, `q_i`), seeded once with `Q(x_0)`, so the step-1 current is
exactly `(Q(x_1) - Q(x_0))/h`. The same history is gathered/scattered by the
cold per-lane rescue path (4 substeps) and by the adaptive integrator.

### 1.4 Exact discrete adjoint (summation by parts)

With `s_{Q,n} = S_Q^T lambda_n = lambda_{n,out_p} - lambda_{n,out_n}` (the
zero padding slot supplies ground), `Q_x = dQ/dx`, `Q_p = dQ/dp`:

* **RHS coupling before the transpose solve** (the same reverse-programme
  evaluation supplies `Q_x` at `x_n` and `Q_p` at `x_n`):
  * BDF-1: `rhs += (1/h) Q_x^T s_{n+1}`
  * BDF-2: `rhs -= Q_x^T (a1 s_{n+1} + a2 s_{n+2})` for all `n >= 1`
    (`a1 = -2/h`, `a2 = 1/2h`; step 1 uses the BDF-2 coefficients for
    `F_2`, `F_3`)
  * Trapezoidal: `rhs -= (4/h) Q_x^T mu_{n+1}` (`n >= 2`) and
    `rhs -= (3/h) Q_x^T mu_2` (`n = 1`)
* **Jacobian rebuild**: `J_n += a0 Q_x(x_n)` with the step's own `a0`.
* **Effective weight and parameter gradient**:
  * BDF-1: `eta_n = (1/h)(s_n - s_{n+1})`, `grad -= eta_n^T Q_p(x_n)`
  * BDF-2: `eta_n = c_n s_n + a1 s_{n+1} + a2 s_{n+2}`, `c_n = a0` for
    `n >= 2`, `1/h` for `n = 1`
  * Trapezoidal: `mu_n = -s_n - mu_{n+1}`,
    `eta_n = -(2/h)(mu_n - mu_{n+1})` (`n >= 2`),
    `eta_1 = -(1/h) mu_1 + (2/h) mu_2`
* **`n = 0`**: `eta_0 = -(1/h)s_1 + a2 s_2` (BDF-2), `-(1/h)s_1` (BDF-1),
  `+(1/h)mu_1` (Trapezoidal). The `Q_p(x_0)` contraction runs for every IC;
  for `DcOp` the `Q_x(x_0)^T eta_0` term also joins the DC-operating-point
  backpropagation (`g_0`), covering the `DcOp` charge term exactly.

The reverse programme is evaluated **once per step** (plus once at `x_0`), and
all `Q_x^T w` / `eta^T Q_p` contractions run in true `W = 4` / `W = 8` FMA
kernels (`charge_kernels.rs`), with no scalar lane loop on AVX2 / AVX-512.

### 1.5 Zero-overhead bypass

Every charge path is gated by `charge_outs.is_empty()` / `charges.is_empty()`.
The charge-specific reverse work is out of line (`#[inline(never)]`
helpers) so the charge-free reverse pass keeps its original register
allocation. Section 3.3 shows the A/B against the C7+ commit in the same
session.

## 2. Correctness

All numbers are from the release test suite (`cargo test --workspace
--release`), except where noted.

### 2.1 Exact charge conservation

`sum_{n=1..N} h * i_{Q,n} == Q(v_N) - Q(v_0)`:

| circuit | methods | max abs error |
|---|---|---:|
| polynomial varactor `C0(V + 0.3V^2 + 0.1V^3)` | BDF-1 / Trap / BDF-2 | `< 1e-13 C` |
| junction cap `Cjo=10p, Vj=0.7, M=0.5` | BDF-1 / Trap / BDF-2 | `< 1e-13 C` |
| SPICE subckt version (`tests/spice_frontend.rs`) | Trapezoidal | `< 1e-13 C` |

A naive `C(v_n) * dv/h` formulation drifts by O(Q) over one period; the
companion model telescopes by construction.

### 2.2 Small-signal AC

`1/H(j*omega)` of an isrc-driven diode equals `g_d + j*omega*C(V*)`:

| bias | analytic `C` | engine `C` | rel. error |
|---|---:|---:|---:|
| -2 V | 2.5517229e-12 | 2.5517229e-12 | 1.5e-14 |
| 0 V | 4.0e-12 | 4.0e-12 | 9.3e-14 |
| +0.3 V | 4.8193854e-12 | 4.8193854e-12 | 1.9e-13 |
| +0.5 V (above `Fc Vj`) | 5.7575887e-12 | 5.7575887e-12 | 4.2e-16 |
| +0.9 V (hard forward) | continuation | continuation | 2.1e-16 |

The errors shown are from the final C8+ single-root clamp
(`delta = 1e-6 Vj`); the C8 report measured 1.9e-11 at +0.3 V with the older
`1e-5 Vj` knee. The analytic comparison is now asserted at `< 1e-11` (see
C8+ 3.1); the finite-difference cross-check below stays at `1e-8`.

The two-terminal test also checks `Re(Y)` against `g_d` and `C` against the
central finite difference of the engine's own charge, both `< 1e-8`. A
three-terminal `Q_g(V_gs, V_gd)` transcapacitance verifies the multi-port
stamps (including the off-diagonal `(gate, drain)` entries).

### 2.3 Discrete adjoint finite-difference parity

Richardson-extrapolated central differences of the forward MSE; all cells
`< 1e-8` relative:

| circuit | parameters | integrators | ICs |
|---|---|---|---|
| diode rectifier + junction/diffusion cap | `R, Cjo, Vj, M, Is, TT` | BE / Trap / BDF-2 | Zero / Explicit / `DcOp` |
| CMOS inverter + multi-terminal gate charge | `beta_n, beta_p, C_ox` | Trapezoidal | `DcOp` (exercises `eta_0`) |
| varactor-tuned tank | `R, L, C0, alpha` | BDF-2 | `DcOp` |
| D1N4148 clipper parsed from `.cir` | `CJO, TT` | BDF-2 | `DcOp` |

The BJT model is lowered through `add_bjt_with_cap` when any of
`CJE/CJC/TF/TR` is non-zero (base-emitter and base-collector depletion charges
plus `TF I_fwd` / `TR I_rev` diffusion charges, sharing the Ebers-Moll
exponentials). `tests/spice_frontend.rs` parses a common-emitter NPN deck with
`CJE=2p, CJC=1p, TF=0.5n` and matches a hand-built netlist to `< 1e-12` over a
60-step trapezoidal transient.

`solve_fixed_step_mse_vjp_into` also matches the manual loss and the manual
cotangent VJP to `< 1e-12`, and `solve_fixed_step_vjp_into` reproduces the MSE
gradient to `< 1e-12` (same fused reverse programme).

SIMD parity: `Scalar` vs `AVX2` vs `AVX-512` on odd corner counts
`1, 3, 7, 8, 9, 17` agrees to `< 1e-10` (relative to the largest gradient);
the test ran on a host with AVX2 + AVX-512F.

### 2.4 Zero heap allocation

`tests/transient_zero_alloc.rs` counts every `alloc`/`realloc` through a
global allocator:

| scenario | methods | backends | allocations |
|---|---|---|---:|
| forward `solve_fixed_step_into` | BDF-1 / Trap / BDF-2 | Scalar / AVX2 / AVX-512 / Auto | **0** |
| `solve_fixed_step_vjp_into` | BDF-1 / Trap / BDF-2 | Scalar / AVX2 / AVX-512 / Auto | **0** |
| `solve_fixed_step_mse_vjp_into` | BDF-1 / Trap / BDF-2 | Scalar / AVX2 / AVX-512 / Auto | **0** |

on a 12-stage parametric `R + D(CJO, TT)` ladder, plus the original charge-free
ladders (all still 0).

## 3. Performance

16 threads (`RAYON_NUM_THREADS=16`), release, best-of-N in-process.

### 3.1 SPICE parse + flatten

Deck: 100 hierarchical `cell` instances x 10 elements (1001 elements, 300
diodes with junction charges, 300 linear caps, 400 resistors).

| metric | result | target |
|---|---:|---:|
| `parse_spice` + full flatten | **1.17 ms** | < 2 ms |

The first version took 7.7 ms; memoising device expressions (the repeated
instances resolve to identical parameter expressions) removed the redundant
symbolic construction and simplification.

### 3.2 Nonlinear-charge transient + discrete adjoint

100-node `R + D(Cjo, Vj, M, TT)` line, 7 parameters, 256 corners x 500 steps.

| method | backend | forward | fwd+VJP | overhead | FD baseline | FD speedup |
|---|---|---:|---:|---:|---:|---:|
| BDF-2 | scalar | 1656.4 ms | 2699.4 ms | 1.630x | 24845 ms | 9.2x |
| BDF-2 | AVX2 | 129.5 ms | 224.1 ms | **1.730x** | 1942 ms | 8.7x |
| BDF-2 | AVX-512 | 128.3 ms | 205.4 ms | **1.601x** | 1925 ms | 9.4x |
| BDF-2 | Auto | 128.2 ms | 200.9 ms | **1.568x** | 1922 ms | 9.6x |
| Trap | scalar | 1782.8 ms | 2859.0 ms | 1.604x | 26742 ms | 9.4x |
| Trap | AVX2 | 135.2 ms | 230.6 ms | **1.706x** | 2028 ms | 8.8x |
| Trap | AVX-512 | 132.1 ms | 207.3 ms | **1.570x** | 1981 ms | 9.6x |
| Trap | Auto | 134.0 ms | 209.4 ms | **1.562x** | 2010 ms | 9.6x |

Every vector backend is below the **< 1.85x** target. The FD baseline is
`(2 n_p + 1)` forward solves; the exact adjoint is ~9x faster.

### 3.3 Zero-regression A/B (no nonlinear charges)

Same-session A/B against the C7+ merge (`87bd5dc`) in a clean worktree, same
host/toolchain/bench, 100-node RC-diode line, 53 params, 256 corners x 500
steps, BDF-2 (the documented C7+ numbers were recorded on a faster machine
state; only the A/B is comparable):

| backend | C7+ forward | C8 forward | C7+ fwd+VJP | C8 fwd+VJP |
|---|---:|---:|---:|---:|
| scalar | 568.9 ms | 550.0 ms | 895.6 ms | 865.0 ms |
| AVX2 | 49.1 ms | 52.0 ms | 85.7 ms | 86.3 ms |
| AVX-512 | 41.6 ms | 41.8 ms | 68.0 ms | 68.5 ms |
| Auto | 42.0 ms | 40.9 ms | 68.1 ms | 70.2 ms |

All cells are within run-to-run noise (±2–4%, some faster, some slower); the
zero-regression bypass holds.

## 4. API surface

### Rust (`zym`, re-exported under `zym::circuit`)

* `NonlinearCharge`, `NonlinearNetlist::{charges, charge_count,
  has_nonlinear_charges, add_nonlinear_charge, add_junction_cap,
  add_diode_with_cap, add_gate_charge, add_bjt_with_cap, add_cccs, add_ccvs}`
* `NonlinearDcPlan::{charges, charge_count, charge_output_count,
  eval_charge_derivs_into, ac_expr_output_count, eval_ac_base_exprs_into}`
* `SparseAcPlan::{compile, compile_with_extra (crate), extra_reactive_count}`
* `spice::{parse_spice, SpiceParseConfig, SpiceCircuit, SpiceAnalysis,
  SpiceSweep, SpiceError}`

### Python (`zym`, stubs in `__init__.pyi`)

```python
circuit = zym.parse_spice(text, symbolic_params=["cjo", "tt"], temp_k=300.15)
circuit.title, circuit.analyses(), circuit.param_defaults()
net = circuit.netlist                    # moved out once
net.add_nonlinear_charge(out_p, out_n, [(cp, cn)], q_expr)
net.add_junction_cap(p, n, cjo, vj, m, fc=None)
net.add_diode_with_cap(p, n, is_expr, nvt_expr, cjo, vj, m, fc=None, tt=None)
net.add_gate_charge(g, s, d, cox, vfb)
net.num_charges
```

`SpiceCircuit` also offers `compile_dc_plan()` / `compile_transient_plan()`
so a deck can be run without moving the netlist.

### Wasm (`full` and `circuit-lite`)

```
ZymNonlinearNetlist: addNonlinearCharge, addJunctionCap, addDiodeWithCap,
                     addGateCharge, numCharges
parseSpice(text, symbolicParams?, tempK?) -> ZymSpiceCircuit
ZymSpiceCircuit: title, netlist (/ takeNetlist), nodeId(name), nodeNames(),
                 numNodes, numParams, paramDefaults(), paramDefault(name),
                 initialConditions(), analyses()
```

## 5. Gate matrix

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | 0 |
| `cargo fmt --all --check` | clean |
| `cargo check --workspace --all-targets` | 0 warnings |
| `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu` | 0 warnings |
| `cargo test --workspace` (debug) | all pass |
| `cargo test --workspace --release` | 142/142 test binaries pass, 0 failures |
| `cargo test --doc -p zym` | 9/9 pass |
| wasm32 `--no-default-features` | pass, 0 warnings, `wgpu == 0`, `rayon == 0` |
| `zym-wasm` 4 feature combos | 0 warnings |
| 4 Wasm bundles rebuilt | `circuit-lite` keeps `zym-groebner == 0`, `zym-calculus == 0`; Micro-JIT < 0.75 ms |
| Node suites (15 files x 4 bundles) | all pass, incl. `spice_and_nlcap.mjs` 28/28 |
| Micro-JIT (circuit-lite, 100k x 3 SoA) | 0.659 ms (< 0.75 ms) |
| `cargo bench --bench arena_intern` | 0 allocations (zero-alloc cases) |
| `cargo run --release -p zym --example circuit_bode` | closed form < 1e-13 |
| `zym-py` release wheel + `pytest tests/` | 178 passed; no runtime `sympy`/`mpmath` imports |
| `SweepSession.run_params` 100k RLC | 0.13 ms (< 0.40 ms) |
| `Cargo.lock` unchanged | yes (`git diff` empty) |

## 6. Notes and limits

* `D` models with `CJO = TT = 0` stay pure current devices, so charge-free
  decks never grow a charge element (0% regression by construction).
* Promoted symbolic parameters that appear in *linear* element values keep the
  `Sym` fast path (`C1 n 0 {c_load}`). General composite expressions of live
  parameters are evaluated per corner by the AC linearization programme; the
  DC/transient structural stamps accept numeric, symbol and two-parameter
  product values (the same set as C7+).
* Waveform arguments (`PULSE` / `SIN` / `EXP` / `PWL`) must be statically
  numeric; `EXP` lowers to a smooth `Waveform::Expr`.
* `Q` models lower to Ebers-Moll plus junction/diffusion charges; `PNP` reuses
  the mirrored Ebers-Moll form (collector/emitter swapped).
* `F` / `H` sense voltage sources (the SPICE-documented case). `B` supports
  `I={...}` with `V(a)` / `V(a,b)` probes; behavioral voltage sources and
  `I(...)` current probes report `UnsupportedElement`.
* `.include` / `.lib` are rejected with `UnsupportedElement` (no filesystem
  access in the parser).

---

# Batch C8+ — Native inline `Pow` kernel, shared-CSE junction charge, charge-transient scaling

Date: 2026-12-06
Toolchain: `rustc 1.100.1`, 16 threads (`RAYON_NUM_THREADS=16`), `--release`

## C8+ 0. Profiling before editing

### 0.1 Fused-programme IR (C8 baseline, 100-node `R + D(Cjo,Vj,M,TT)` line, BDF-2)

| programme | instrs | consts | outputs | opcode histogram |
|---|---:|---:|---:|---|
| `fwd_prog` | 9733 | 10 | 400 | add 2402, exp 100, fma 500, load_const 1908, load_input 106, mul 3409, neg 102, **powf 202**, recip 303, sqrt 300, square 401 |
| `rev_prog` | 17090 | 14 | 1000 | add 3902, exp 100, fma 600, load_const 3311, log 100, mul 7560, neg 202, **powf 202**, powi 3, recip 303, sqrt 300, square 401 |

Native dispatch was already `avx2=true avx512=true` (the transient plan compiles
both kernels directly), so the 1.01x AVX2/AVX-512 tie was not a dispatch
failure: the 202 `powf` opcodes were each an external `sysv64` helper call with
operand staging, a live-register save/restore and a scalar eight-lane split, so
the vector width barely mattered. `auto_profitable` did count `Powf` as a
helper (the interpreter tier would reject a pow-heavy DAG).

### 0.2 Adjoint stage trace (C8 baseline, BDF-2, 256 corners x 500 steps)

Times are summed over worker blocks (16t => ~16x wall clock); 1t is wall time.

| mode | fwd total | rev_prog | stamp+factor | rhs | transpose | accum | static | dcop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1t scalar | 17601.0 | 10002.7 | 127.1 | 45.9 | 151.4 | 267.2 | 0.02 | 21.7 |
| 1t AVX2 | 1217.6 | 413.1 | 58.1 | 9.5 | 65.9 | 33.4 | 0.005 | 1.39 |
| 1t AVX-512 | 1054.1 | 363.4 | 27.5 | 8.1 | 43.9 | 27.5 | 0.004 | 1.15 |
| 16t scalar | 28001.0 | 15948.5 | 188.8 | 84.0 | 239.3 | 504.5 | 0.031 | 34.0 |
| 16t AVX2 | 2158.9 | 829.7 | 55.3 | 19.8 | 69.5 | 68.8 | 0.011 | 2.5 |
| 16t AVX-512 | 2012.2 | 739.8 | 41.8 | 17.2 | 65.3 | 58.1 | 0.008 | 2.1 |

The forward trajectory was ~69% of the total; the reverse programme ~25%;
the matrix/LU stages were already small. Within the forward, the fused
programme evaluation dominated (see 1.1 below); the scalar charge-history and
charge-advance loops (`fill_reactive`, `update_aux`) were the only non-SIMD
charge hotspots.

**Coverage check for the A/B requirement (1t & 16t x Scalar / AVX2 /
AVX-512).** This C8 baseline table now has all six cells: `1t scalar`,
`1t AVX2`, `1t AVX-512`, `16t scalar`, `16t AVX2`, `16t AVX-512`. The C8+
"Stage trace after" table in section 3 has the matching six cells. The
`16t scalar` row above is the measured C8 run; its exact raw line is

```
trace  scalar: fwd 28000.963 ms | rev_prog 15948.542 | stamp+factor 188.771 | rhs  84.015 | transpose 239.325 | accum 504.497 | static   0.031 | dcop 33.975 ms
```

and the C8+ run at the same cell (before the single-root clamp
refinement) was

```
trace  scalar: fwd 28708.918 ms | fwd prog 25901.966 | fwd charge 342.693 | fwd react 18.251 | fwd stamp+LU 2160.146 | rev_prog 16338.048 | stamp+factor 199.749 | rhs 90.757 | transpose 242.474 | accum 523.468 | rev charge 116.174 | fwd other 65.765 | dcop 34.757 | static 0.024 ms
```

The final refined C8+ `16t scalar` row is in the section-3 table
(`fwd 26540.1`, `rev_prog 15641.4`, ...).

**C8+ trace buckets.** The C8 trace above only had `fwd` as a single total
plus the reverse stages; it had no `rev_charge` bucket and no forward
matrix-stamp/LU bucket. Batch C8+ extends `AdjointStageTrace` with

| field | covers |
|---|---|
| `fwd_prog_ns` | every fused `fwd_prog` evaluation (pre-Newton + each Newton iteration + `init_charge_state`) |
| `fwd_charge_ns` | charge companion kernels: `charge_current`, `stamp_qx`, `charge_residual` |
| `fwd_react_ns` | `fill_reactive` (reactive companion assembly) |
| `fwd_stamp_lu_ns` | Jacobian stamping, residual assembly, RHS permutation, sparse LU solve, state update, `fill_src` |
| `fwd_other_ns` | state extrapolation, `update_aux` (charge/reactive history advance), rescue bookkeeping |
| `rev_charge_ns` | reverse charge kernels: `stamp_qx`, `accum_qx`, `charge_bias`/`eta`, `accum_qp`, `eta0` |

The exact C8+ values are in section 3. The remaining difference between the
sum of the forward buckets and `fwd_traj_ns` (4-6%) is probe recording plus the
`Instant`/atomic instrumentation itself. `newton` takes a `trace_fwd` flag, so
only the measured VJP step loop pays for (and contributes to) the forward
sub-timers.

## C8+ 1. Changes

* **`ir.rs`**: constant half-integer exponents now lower to `sqrt`:
  `x^(1/2) -> Sqrt(x)`, `x^(-1/2) -> 1/Sqrt(x)`, `x^(3/2) -> x*Sqrt(x)`,
  `x^(-3/2) -> 1/(x*Sqrt(x))` (`+0.0` on the first two keeps `pow(-0.0, .5)`
  equal to `+0.0`). Integer exponents keep the `Powi` / `Square` / `Recip`
  lowering.
* **`x86_codegen`**: general real `Powf` is emitted inline as
  `exp(b * log(a))` for lanes with a normal positive base and a finite product
  in the inline `exp` domain. Both guards branch to one binary cold stub that
  calls the exact Phase 7A `powf` helper for the vector (and restores live
  registers), so zero / negative / NaN / inf / subnormal bases, `0^0`, huge
  products and overflow keep `f64::powf` semantics. The inline scratch-slot
  reservation now includes `Powf` (`N_INLINE_SCRATCH`).
* **`auto_profitable`**: `Powf` is no longer counted as a helper call.
* **Tier-0 `simd_eval`**: the real `W=8` kernel already used
  `simd_math::avx2::powf_8` (vector `exp(b log a)` with per-lane libm
  fallback) and the `W=4` kernel `simd_math::wide4::powf`; no change was
  needed there.
* **Junction charge CSE**: the depletion power uses the exact identity
  `w^(1-M) = w * exp(-M ln w)` (`w = 1 - V_clamp/Vj > 0`), so `Q` and every
  derivative share one `ln(w)` and one `exp(-M ln w)` node. `M = 1/2` uses
  `sqrt(w)` (0 exp, 0 log); `M = 1` keeps the log form. The continuation
  coefficient is `C_fc = Cj0 exp(-M ln(1-Fc))` (one shared node for a device
  line) and `C'_fc = M C_fc / (Vj (1-Fc))`, removing the second power.
* **Single-root clamp (C8+ refinement)**: with `u = Fc Vj - V` and
  `r = sqrt(u^2 + d^2)`, both halves of the knee reuse one root:
  `u_plus = (u + r)/2`, `V_ex = (r - u)/2` (since `z = -u`), and
  `w = (1 - Fc) + u_plus/Vj` (the sum form, strictly positive with no
  subtraction cancellation; no `V_clamp` intermediate). This removes one
  `vsqrtpd`, one square and one reciprocal per device from both fused
  programmes. `JUNCTION_SMOOTH_REL` was tightened from `1e-5` to `1e-6`
  (`d = 1e-6 Vj`), which drops the analytic small-signal capacitance error
  from ~1.9e-11 to ~1.9e-13 (the AC test now asserts < 1e-11).
* **Charge companion kernels**: `fill_reactive`'s history loop and
  `update_aux`'s history advance are now `charge_kernels::charge_history` /
  `charge_advance` with AVX2/AVX-512 FMA bodies (vector blend on partial
  rescue masks; no scalar lane loop on the fast path).

### C8+ 1.1 IR after

| programme | instrs | outputs | opcode histogram |
|---|---:|---:|---|
| `fwd_prog` | 10329 | 400 | add 2301, **exp 200**, fma 300, load_const 2206, load_input 106, **log 100**, mul 4310, neg 101, **powf 1**, recip 203, sqrt 200, square 301 |
| `rev_prog` | 17147 | 1000 | add 3801, **exp 200**, fma 300, load_const 3308, load_input 106, **log 100**, mul 8223, neg 401, **powf 1**, powi 3, recip 203, sqrt 200, square 301 |

`powf` went 202 -> **1** in both programmes. The single remaining power is the
parameter-only continuation factor `(1-Fc)^(-M)`, shared by every device of
the line (the former `(1-Fc)^(-M-1)` is gone: `C'_fc = M C_fc/(Vj(1-Fc))`).
The 200 exps are 100 diode currents + 100 per-device junction powers; the 100
logs are the per-device `ln(w)`. With a constant `M = 0.5` the junction uses
`sqrt` and the count drops to 100 exp + 0 log. Instructions rose because one
helper `powf` became log+exp+arithmetic micro-ops, but each is a single vector
instruction instead of a cross-ABI call.

The single-root clamp removes one of each per device versus the initial C8+ IR
(11031/18356 instructions): **`sqrt` 300 -> 200, `square` 401 -> 301,
`recip` 303 -> 203, `fma` 400/500 -> 300/300, total -702/-1209**. The dead
`z2` square, the second root and the `vclamp`-based reciprocal are gone.

**C8+ native JIT status (restated from the bench output):**

```
fwd_prog: native avx2=true  avx512=true  auto (interpreter tier)=true
rev_prog: native avx2=true  avx512=true  auto (interpreter tier)=true
plan native: fwd=(true, true) rev=(true, true)
```

Both real kernels compile and are selected for both ISAs; `auto_profitable`
now accepts the pow-bearing programmes instead of classifying the single
shared `Powf` as an external helper. No gate rejection occurs on this line
(C8 or C8+); the C8 slowness was the per-op helper call inside an otherwise
healthy native kernel, not a dispatch fallback.

### C8+ 1.2 `charge_kernels.rs` vectorization audit

* **Kernel inventory** (`charge_current`, `stamp_qx`, `charge_residual`,
  `charge_bias`, `accum_qx`, `accum_qp`, `charge_history`, `charge_advance`):
  each has one `Scalar` reference body and one `#[target_feature]` body per ISA
  (`avx2,fma` and `avx512f,avx512dq,fma`). Every ISA body is straight-line
  `__m256d` / `__m512d` FMA code over `W` lanes; there is **no scalar
  `for lane in 0..W` loop** in any AVX2/AVX-512 body. The scalar lane loops
  exist only in the `RealKernel::Scalar` reference implementations.
* **Cross-`target_feature` boundaries**: `rustc` rejects `#[inline(always)]`
  on `#[target_feature]` functions, so the plain `pub(crate)` dispatchers
  (`match kernel { ... }`) call each ISA body across a real function
  boundary, exactly as `adjoint_kernels.rs` has always done (its kernels use
  `#[inline]`, not `inline(always)`, for the same reason). The boundary is
  paid once per kernel call and the call walks all charges/first-order terms,
  so it is amortized; there is no per-element or per-lane cross-ISA call.
* **Zero-padding branchless pattern**: `charge_kernels::ChargeBias { la, lb }`
  stores the ground row as the Lagrange zero slot `n` (whose lane is filled
  with `0.0`), so `lambda[la] - lambda[lb]` is the same branchless
  subtraction as `adjoint_kernels::ReacKernel`. `ChargeJacStamp` and
  `QxKernel`/`QpKernel` bake the `(out_p/out_n) x (ctrl+/ctrl-)` sign into an
  `f64` that multiplies the coefficient inside the FMA (`coef * sign`), with
  ground rows/columns simply absent from the compact list — no runtime
  `if sign`/`if ground` branch. `charge_advance` has a full-mask vector fast
  path and a `blendv_pd` (AVX2) / `kmask` (AVX-512) masked path for partially
  rescued blocks, both branchless per lane.
* **`q_val` / `dq_dv` stamping** uses the same zero-padding/branchless scheme
  as `adjoint_kernels.rs` + `dc_simd::stamp_jacobian`: precomputed
  `(slot, out_idx, sign)` triples, one FMA per stamp, no data-dependent
  branching.


## C8+ 2. Correctness of the inline `Pow`

`crates/zym-jit/tests/inline_pow.rs` (AVX2 and AVX-512):

| check | result |
|---|---|
| 10,000 random positive-domain `(a, b)` pairs (`a in [0.1,100] x b in [-2,2]`, `[0.5,4] x [-6,6]`, `[1e-3,1e3] x [-1,1]`, `[0.8,1.25] x [-30,30]`) | worst relative error **1.74e-15** (< 1e-13) |
| mixed batch with `a = 0, -2 (b=3), -2 (b=0.5), 1e300^2, 1e-308^0.5, NaN, inf` | every cold lane **bit-identical** to `f64::powf` (NaN-for-NaN) |
| half-integer lowering | `Powf` absent, `Sqrt` present; matches `powf` to < 1e-15 incl. signed zero, +inf and NaN |
| auto profitability | a 9-pow DAG is accepted by `prepare_native_auto` |

## C8+ 3. Performance A/B

100-node `R + D(Cjo, Vj, M, TT)` line, 7 params, 256 corners x 500 steps, 16t.

### BDF-2

| backend | C8 fwd | C8 fwd+VJP | C8+ fwd | C8+ fwd+VJP | C8+ overhead |
|---|---:|---:|---:|---:|---:|
| scalar | 1744.6 ms | 2827.3 ms | 1621.3 ms | 2636.2 ms | 1.626x |
| AVX2 | 132.0 ms | 207.5 ms | **101.2 ms** | 163.4 ms | 1.615x |
| AVX-512 | 125.6 ms | 194.3 ms | **81.3 ms** | **132.6 ms** | **1.631x** |
| Auto | 127.4 ms | 190.4 ms | 81.1 ms | 131.9 ms | 1.626x |

(The C8 report recorded 128.3 / 205.4 ms for AVX-512; the same-session
baseline was 125.6 / 194.3 ms.)

* AVX-512 forward **81.3 ms** (< 85 ms target; range 78.7-81.3 ms across runs);
* AVX-512 / AVX2 forward **1.24x** (>= 1.15x target; range 1.21-1.31x);
* AVX-512 forward + VJP **132.6 ms** (< 140 ms target; range 131.4-134.3 ms),
  overhead 1.631x (< 1.75x; range 1.58-1.71x).

### Trapezoidal

| backend | C8 fwd | C8 fwd+VJP | C8+ fwd | C8+ fwd+VJP | C8+ overhead |
|---|---:|---:|---:|---:|---:|
| scalar | 1868.3 ms | 3001.6 ms | 1743.4 ms | 2830.6 ms | 1.624x |
| AVX2 | 134.8 ms | 208.9 ms | 101.5 ms | 173.9 ms | 1.712x |
| AVX-512 | 128.7 ms | 193.8 ms | **81.8 ms** | **133.9 ms** | **1.638x** |
| Auto | 130.0 ms | 197.4 ms | 83.2 ms | 140.0 ms | 1.683x |

Trapezoidal forward + VJP stays below 140 ms with overhead < 1.75x on every
backend (1.58-1.71x across runs).

### Stage trace after (BDF-2, 256 corners x 500 steps)

Forward sub-stages (`fwd prog`, `fwd charge`, `fwd react`, `fwd stamp+LU`,
`fwd other`) and the reverse charge bucket are the C8+ instrumentation; exact
values from `ZYM_ADJOINT_TRACE=1` (single-root clamp included):

| mode | fwd total | fwd prog | fwd charge | fwd react | fwd stamp+LU | fwd other | rev_prog | stamp+factor | rhs | transpose | accum | rev charge | dcop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1t scalar | 16897.7 | 15392.9 | 149.2 | 10.6 | 1201.7 | 31.8 | 9986.7 | 132.7 | 52.8 | 147.1 | 267.7 | 63.1 | 21.6 |
| 1t AVX2 | 859.8 | 508.3 | 17.2 | 7.8 | 272.4 | 12.9 | 273.2 | 39.4 | 10.8 | 54.9 | 33.8 | 9.3 | 1.06 |
| 1t AVX-512 | 642.9 | 335.3 | 14.0 | 7.6 | 238.1 | 13.9 | 197.2 | 28.4 | 8.7 | 49.3 | 27.0 | 7.4 | 0.82 |
| 16t scalar | 26540.1 | 23759.5 | 330.8 | 17.5 | 2148.8 | 68.4 | 15641.4 | 192.2 | 88.9 | 228.9 | 511.7 | 116.4 | 33.3 |
| 16t AVX2 | 1694.3 | 1041.7 | 39.8 | 17.1 | 478.8 | 26.6 | 639.1 | 57.0 | 21.8 | 51.9 | 69.5 | 20.4 | 2.16 |
| 16t AVX-512 | 1341.1 | 763.8 | 34.6 | 17.5 | 407.2 | 36.3 | 473.2 | 44.2 | 19.8 | 66.9 | 60.5 | 18.0 | 2.02 |

Reading the 16t AVX-512 row:

* **forward**: fused programme 763.8 ms (57%), Jacobian stamp + residual + LU +
  state update 407.2 ms (30.4%), charge companion 34.6 ms (2.6%), reactive
  assembly 17.5 ms (1.3%), extrapolation + `update_aux` 36.3 ms (2.7%); the
  remaining ~81 ms (6.1%) is probe recording, the rescue check and the
  `Instant`/atomic timers themselves.
* **reverse**: `rev_prog` 473.2 ms (70%), transpose solve 66.9 ms,
  `accum` 60.5 ms, stamp+factor 44.2 ms, RHS 19.8 ms, **reverse charge
  kernels 18.0 ms (2.7%)**, `dcop` backprop 2.0 ms.
* `rev_charge` at 1t AVX-512 is 7.4 ms: the `Q_x^T w` scatter,
  `charge_bias`/`eta_n` and `Q_p` contraction are one out-of-line call each per
  step, so they stay a small constant fraction (< 3%) of the reverse pass.

C8 -> C8+ at 16t AVX-512: forward total 2012.2 -> 1341.1 (-33%), reverse
programme 739.8 -> 473.2 (-36%). The charge companion now costs 2.6% of the
forward (the C8 scalar per-lane history/advance loops were the charge-side
hotspot; the fused programme and the Newton linear algebra dominate what
remains).

### C8+ 3.1 Accuracy after the single-root clamp

* **Charge conservation**: `< 1e-13 C` over a full cycle (BDF-1 / Trapezoidal /
  BDF-2, polynomial and junction varactors) - unchanged.
* **Small-signal AC**: the analytic comparison is now asserted at **< 1e-11**
  (was `< 1e-8`). Measured worst relative error is **1.9e-13** at +0.3 V
  (`C = 4.819385445451e-12` vs analytic `4.819385445450e-12`). The
  finite-difference cross-check stays at `1e-8` because central differences of
  a ~5e-12 F capacitance lose about nine digits to cancellation.
* **Adjoint FD parity**: `< 1e-8` (all integrators / ICs / circuits) and
  **SIMD parity `< 1e-10`** (odd corner counts 1,3,7,8,9,17) - unchanged.
* **Zero heap allocation**: `dc_zero_alloc` (2 tests) and
  `transient_zero_alloc` (3 tests, incl. nonlinear charges) pass with 0
  allocations; `arena_intern` zero-alloc cases also assert 0 allocations.

## C8+ 4. Zero-regression checks

| workload | before | after |
|---|---:|---:|
| charge-free 100-node line, BDF-2 16t AVX-512 (fwd / fwd+VJP) | 41.6 / 68.0 ms (C7+ worktree) | 41.3-42.8 / 66.1-67.0 ms |
| charge-free 100-node line, BDF-2 16t Auto | 42.0 / 68.1 ms (C7+ worktree) | 41.4-42.9 / 64.5-67.2 ms |
| `parse_spice` 1001-element hierarchy | 1.17 ms | **1.177 ms** (range 1.17-1.20) |
| `circuit_bode` 100k x 3 sweep | 0.122 ms | **0.121-0.124 ms** (< 0.25 ms) |
| `arena_intern` zero-alloc cases | 0 allocs | **0 allocs** |
| `dc_zero_alloc` / `transient_zero_alloc` (incl. nonlinear charges) | 0 allocs | **0 allocs** |

## C8+ 5. Gate matrix

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | 0 |
| `cargo fmt --all --check` | clean |
| `cargo check --workspace --all-targets` | 0 warnings |
| `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu` | 0 warnings |
| `cargo test --workspace` (debug) | all pass |
| `cargo test --workspace --release` | all pass |
| `cargo test --doc -p zym` | 9/9 |
| wasm32 `--no-default-features` | 0 warnings, `wgpu/rayon/groebner/calculus` = 0 |
| `zym-wasm` feature combos (default/full/lite/calculus/groebner) | 0 warnings each |
| 4 Wasm bundles + 15 Node suites | all pass; Micro-JIT **0.663 ms** (< 0.75 ms) |
| `cargo bench --bench arena_intern` | 0 allocations (asserted in-bench) |
| `cargo run --release -p zym --example circuit_bode` | **0.121 ms** best-of-5 (< 0.25 ms), closed form < 1e-13 |
| `zym-py` wheel + `pytest tests/` | 178 passed |
| `SweepSession.run_params` 100k RLC | 0.125 ms (< 0.40 ms) |
| `Cargo.lock` | unchanged |
| struct sizes | `zym-core` compile-time asserts (`Node8` 8, `ExtNode` 16, `NodeMeta` 16, `Instr8` 8) still hold |
