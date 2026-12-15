# Changelog

All notable changes to this project are documented in this file.

## [0.3.0] - 2026-12

Major differentiable DAE, analog IC/PDK sizing, and RF/power simulation release
across `zym-dae`, `zym-circuit`, `zym`, `zym-py`, and `zym-wasm`.

### Domain-agnostic DAE engine (`zym-dae`, Batch D1 + D2)

- **Semi-explicit affine-linear + templated-nonlinear Index-1 DAE solver**
  (`crates/zym-dae`): `SteadyPlan`, `LinearizedFreqPlan`, `TransientPlan`
  (`Bdf1` / `Trapezoidal` / `Bdf2` + `rannacher_steps` + pure-linear 1–2 LU
  fast path), `DiscreteAdjointPlan` (`LinearSharedLu`, `CachedLu`,
  `TrajectoryRecompute`, `BinomialCheckpoint`), and `reduce_index_baumgarte`.
- **Three-surface exposure**: Exposed as `zym::dae` (Rust), `zym.DaeBuilder` /
  `zym.DaeModel` (`crates/zym-py`, GIL-released PEP-3118 zero-copy NumPy API),
  and `ZymDaeBuilder` / `ZymDaeModel` (`crates/zym-wasm` behind additive
  `dae` feature; `circuit-lite` / `--no-default-features` remains isolated).
- **SIMD & headline performance**:
  - Upgraded 8-lane dual-YMM AVX2 companion LU kernel (`383.23 µs` on 64-corner
    Cart-Pole, **2.77×** over scalar, matching AVX-512 `380.46 µs`).
  - **1,000-node 1D Black-Scholes PDE** (`templates = 1` equation-signature
    instancing): **`5.82 ms`** compile, **`1.26 ms`** linear fast-path
    forward (`0` Newton iterations, `<= 2` LUs), **`4.02 ms`** full spatial
    Delta+Vega+Rho adjoint (`LinearSharedLu`), and **`10.48 ms`** SciPy implied
    volatility calibration to `1.94e-15` error.
  - **Cart-Pole 50-step trajectory optimization** (`scipy.optimize.minimize`
    `L-BFGS-B` + `DiscreteAdjointPlan`): **`4.97 ms`** wall time (`1008.0×`
    loss drop).
- **Shared sparse deduplication (`zym-linalg` → `zym-circuit`)**: Unified
  scalar complex LU factor/perm-CSR solve/transpose primitives in
  `zym_linalg::sparse` (`-133` net lines in `crates/zym-circuit/src/`).

### Analog IC & PDK modeling (`zym-circuit`, Batch C12–C12i + O1)

- **Device & noise expansions (Batch C12)**: `.noise` analysis (white +
  arbitrary-$E_f$ flicker noise with $W$-wide SIMD tiling), mutual inductance
  `K`, and smooth voltage/current switches `S`.
- **Charge-based EKV 2.6/3.0 & PIML-EKV (Batch C12b–C12e)**: 4-terminal
  smooth EKV MOSFET with Ward–Dutton channel/bulk charge conservation,
  operating-point extraction, and PIML residual correction.
- **Equation-signature `KernelTemplate` & cold convergence (Batch C12h–C12i)**:
  Templated current, charge, and noise evaluation eliminating `u16` SSA
  overflow (**120-FET** 6-flavor EKV HB compile in **`42.61–44.51 ms`** with
  `dev_ssa = 1, chg_ssa = 1`), plus `safe_pivot_order` static LU ordering and
  delayed-polish pseudo-transient continuation (`g <= 1e-6` + anchor restore),
  achieving **`99.6%` (`1,020/1,024`)** cold convergence across 16D Sobol
  32-FET designs.
- **Sky130 `01v8` 32-transistor Op-Amp global optimization & BSIM4 sign-off
  (Batch O1)**: 16-variable global search + 4-iteration Output Space-Mapping
  against raw `ngspice-47` Sky130 BSIM4 (`TT/FF/SS`) achieving **100% pass**
  across all 8 specs at **`1.198 mW`** (`TT`, **-31.8%** power vs nominal) and
  **`1,447×`** Stage 1+2 compute speedup vs BSIM4-only (`583×` end-to-end).

### RF & power electronics differentiable suite (`zym-circuit`, Batch C13–C15)

- **Driven HB-PAC / PXF & coupled HB→PAC $O(1)$ adjoint (`HbPacPlan`, Batch
  C13)**: Reuses converged HB time-domain derivatives (`0` extra device
  evals) + single HB transpose pullback; `H=7` 64-freq mixer sweep **`1.56 ms`**
  fwd / **`2.18 ms`** coupled VJP (`22.9×` vs 5-pt FD), and **`5,768×`** vs
  `ngspice-47` transient FFT (`0.132 ms` vs `760.67 ms`).
- **Autonomous Oscillator PSS (`AutonomousHbPlan`, Batch C13)**: Diagonal
  phase-anchor bordered LU with anti-DC-collapse guards and exact
  $\nabla_{\mathbf{p}} f_{\text{osc}}$ reusing factored $A$ (**`0.051 ms`**
  cached-LU gradient, **`3.4%`** overhead); **`24.86 ms`** SciPy `L-BFGS-B`
  LC VCO frequency/swing sizing (`6.01e-14` relative frequency error).
- **HB-PNOISE & Autonomous PPV Phase Noise (`HbPnoisePlan`,
  `AutonomousPnoisePlan`, Batch C13+)**: Parseval $O(M \log M)$ cyclostationary
  noise folding with IEEE/Spectre SSB/DSB Noise Figure, plus Demir–Mehrotra–
  Roychowdhury PPV phase noise $\mathcal{L}(\Delta f)$ reusing bordered LU
  (`0` extra LU factorizations); exact Leeson/Hajimiri–Lee agreement and
  **`303.94 ms`** SciPy VCO sizing cutting 1 MHz phase noise by **`-9.76 dB`**
  (`-98.97 -> -108.72 dBc/Hz`).
- **Two-Tone Harmonic Balance (`TwoToneHbPlan`, Batch C14)**: Separable
  2D real FFT (`RealFft2DPlan`), Diamond/Box RF truncation, matrix-free GMRES
  with 2D block-diagonal preconditioner, dual-axis SIMD (`Scalar/AVX2/AVX-512`),
  and $O(1)$ `OIP3`/`IMD3` adjoints; **`232.13 ms`** SciPy LNA/PA OIP3 sizing
  (**`+7.48 dB`** OIP3 gain, `14.76 -> 22.24 dBm`) and **`433–483×`** vs
  `ngspice-47` (`0.95 ms` vs `413.2–456.7 ms`).
- **Breakpoint-Aligned Shooting PSS (`ShootingPssPlan`, Batch C15)**: Per-breakpoint
  Rannacher BDF-1 startup (`Trapezoidal`/`Bdf2`), `DirectMonodromy` (with
  Floquet stability multipliers) and matrix-free `Gmres`, exact $O(1)$ 3-pass
  periodic adjoint, and SPICE `.shooting` / `.pss ... shooting` directives;
  **`100.21 ms`** SciPy 500 kHz Buck converter sizing (**`+7.40%`** efficiency,
  `78.03% -> 85.43%`) and **`506–1,953×`** vs `ngspice-47` across Buck CCM
  (`809×`), Boost DCM (`1,953×`), and isolated Flyback (`506×`).

### Cross-engine parity & packaging

- **`ngspice-47` cross-engine parity**: Expanded from Suites 1–6 (`193/193`) to
  Suites 1–10 (**`253/253 PASS`** across DC, AC, transient, charge caps, HB,
  noise, EKV, HB-PAC/PSS/PNOISE, two-tone HB, and shooting PSS).
- **Packaging**: Workspace crates, Python wheel (`crates/zym-py`), and
  `zym-wasm` manifests aligned on version **`0.3.0`** with 0 new external
  crates in `Cargo.lock`.

## [0.2.1] - 2026-12-08

Release cut of the post-C11 / post-O5 / post-R3 tree. No new solver features
were added after `v0.2.0`; this release publishes the differentiable circuit
stack and symbolic-core milestones below.

### Differentiable circuit stack (`zym-circuit`, `zym`, `zym-py`, `zym-wasm`)

- **Batch 7C & C8+.** Native inline AVX-512/AVX2 transcendental and `Pow` JIT
  kernels, plus half-integer `Sqrt` lowering.
- **Batch C7/C7+.** Compiled zero-allocation DC and transient discrete adjoint:
  `solve_batch_vjp_into`, `solve_fixed_step_vjp_into`,
  `solve_fixed_step_mse_vjp_into` and `solve_batch_sensitivities_into`, with
  hoisted branch contraction.
- **Batch C8/C8+.** Charge-conserving nonlinear capacitors `Q(V)` (smooth
  depletion, diffusion and gate charges across DC, AC, transient and adjoint),
  and a zero-dependency SPICE `.cir` frontend (`parse_spice`, `.subckt`,
  `.param` symbolic promotion, `.model`, `.op/.dc/.ac/.tran/.hb`).
- **Batch C9/C9+.** Compiled lockstep harmonic balance (`HarmonicBalancePlan`)
  with a half-size real FFT, exact Toeplitz+Hankel Jacobian,
  `DirectSparse` / matrix-free `Gmres` solvers, damped Newton with vectorized
  continuation, and an `O(1)` frequency-domain adjoint.
- **Batch C10.** Independent 193/193 cross-engine parity suite against
  `ngspice-47`, which found and fixed 9 SPICE convention issues.
- **Batch C11.** Compiled `O(1)` coupled DC→AC total-derivative adjoint
  (`CoupledDcAcAdjointPlan`), capturing operating-point shift coupling and
  bias-parameter sensitivities.

### Symbolic core & simplification (`zym-rules`, `zym-calculus`, `zym-poly`)

- **Batch O2–O5.** Solver closed forms, calculus closure, gated never-bloat
  `simplify` rewrite with branch-cut soundness (`logcombine(false)`,
  `powsimp(false)`), symbolic `apart`, standalone `fu`, and
  **1,357/1,357 (0 xfail)** frozen multi-oracle corpus parity.
- **Batch R3.** Zero-allocation fast-path exact integer/rational numeric-content
  cancellation in `cancel`, `rat_normal` and `simplify`.

### Behavior changes

- **Independent current-source sign convention.** `Isrc` / `add_isrc` now
  uniformly follow the standard SPICE convention (positive current flows
  `N+ → N-` inside the source) across all symbolic, semi-symbolic, DC, AC,
  transient and HB solvers.

### Packaging

- Workspace crates, the Python wheel and the four Wasm bundles now report
  version `0.2.1`.

[0.3.0]: https://github.com/ToddZZF/zym/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/ToddZZF/zym/compare/v0.2.0...v0.2.1
