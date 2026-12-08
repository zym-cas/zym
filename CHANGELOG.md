# Changelog

All notable changes to this project are documented in this file.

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

[0.2.1]: https://github.com/ToddZZF/zym/compare/v0.2.0...v0.2.1
