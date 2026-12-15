# Batch C15 — Breakpoint-Aligned Shooting PSS Performance & Parity Report (`2026-12`)

**Scope**: Compiled, zero-allocation **Breakpoint-Aligned Shooting Periodic Steady State (`ShootingPssPlan`)** solver (`crates/zym-circuit/src/shooting_pss.rs`), per-breakpoint Rannacher BDF-1 startup (`Trapezoidal` / `Bdf2`), `DirectMonodromy` (+ Floquet stability multipliers) and matrix-free `Gmres`, exact $O(1)$ 3-pass discrete periodic adjoint (`solve_vjp_into`, `solve_vjp_from_traj_into`), SPICE `.shooting` / `.pss ... shooting` directives, 3-surface exposure (`zym`, `zym-py`, `zym-wasm`), and `ngspice-47` Suite 10 parity.

**Methodology & Environment**:
- Toolchain: `cargo +1.100.1` (`bench` / `release` profiles, `x86_64`).
- Thread counts: 1-thread (`ZYM_NUM_THREADS=1 RAYON_NUM_THREADS=1`), 16-thread (`ZYM_NUM_THREADS=16 RAYON_NUM_THREADS=16`), and default host thread pool (`threads=32`).
- Source benchmark binary: [`benches/c15_shooting_pss.rs`](../../benches/c15_shooting_pss.rs).

---

## 1. High-Q 500 kHz Buck CCM (`L = 10 uH`, `C = 47 uF`, 7 Parameters)

500 kHz CCM Buck converter (`v_in=12 V, l_val=10 uH, c_val=47 uF, r_esr=15 mOhm, r_load=3.3 Ohm, r_on=40 mOhm, duty=0.32`, 128 steps/period, `Trapezoidal + Rannacher`):

| Threads | Linear Solver | 1c Fwd (ms) | `solve_vjp_into` (ms) | `fwd+vjp_from_traj` (ms) | VJP Overhead | 5-pt FD Est (ms) | VJP Speedup vs 5-pt FD | Naive 500-cyc Transient (ms) | Shooting Fwd Speedup |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1t` | `DirectMonodromy` | `2.253` | `2.277` | `2.280` | `1.01x` | `63.1` | `27.7x` | `306.12` | `135.9x` |
| `1t` | `Gmres` | `2.269` | `2.327` | `2.324` | `1.03x` | `63.5` | `27.3x` | `306.12` | `134.9x` |
| `16t` | `DirectMonodromy` | `2.612` | `2.635` | `2.396` | `1.01x` | `73.1` | `27.8x` | `343.47` | `131.5x` |
| `16t` | `Gmres` | `2.292` | `2.333` | `2.372` | `1.02x` | `64.2` | `27.5x` | `343.47` | `149.9x` |
| `32t` | `DirectMonodromy` | `2.245` | `2.262` | `2.270` | `1.01x` | `62.8` | `27.8x` | `324.75` | `144.7x` |
| `32t` | `Gmres` | `2.291` | `2.348` | `2.346` | `1.03x` | `64.1` | `27.3x` | `324.75` | `141.8x` |

---

## 2. Hard-Switching Boost DCM & Isolated Flyback (`K + S + D`) Sweeps

Single-corner forward vs exact periodic adjoint (`solve_vjp_into`) and 64-corner sweeps (`solve_batch_into` parallelized across corners vs `solve_sweep_into` sequential warm-start):

| Circuit | Threads | 1c Fwd (ms) | 1c VJP (ms) | VJP Overhead | 64c `solve_batch_into` (ms) | 64c `solve_sweep_into` (ms) | Notes |
|:---|---:|---:|---:|---:|---:|---:|:---|
| Boost DCM (`BDF2`, 128 steps, 7 params) | `1t` | `5.122` | `5.175` | `1.01x` | `302.91` | `80.17` | Warm sweep `3.78x` faster on `1t` |
| Boost DCM (`BDF2`, 128 steps, 7 params) | `16t` | `5.122` | `5.118` | `1.00x` | `31.08` | `83.11` | `9.75x` MT speedup vs `1t` batch |
| Boost DCM (`BDF2`, 128 steps, 7 params) | `32t` | `5.356` | `5.364` | `1.00x` | `24.18` | `86.33` | `12.53x` MT speedup vs `1t` batch |
| Flyback (`K+S+D`, `BDF2`, 96 steps, 5 params) | `1t` | `2.225` | `2.260` | `1.02x` | `1060.27` | `465.89` | Warm sweep `2.28x` faster on `1t` |
| Flyback (`K+S+D`, `BDF2`, 96 steps, 5 params) | `16t` | `2.337` | `2.371` | `1.01x` | `111.06` | `481.64` | `9.55x` MT speedup vs `1t` batch |
| Flyback (`K+S+D`, `BDF2`, 96 steps, 5 params) | `32t` | `2.310` | `2.344` | `1.01x` | `107.48` | `482.77` | `9.86x` MT speedup vs `1t` batch |

---

## 3. 50-FET Templated EKV CMOS Stage (`ShootingLinearSolver::Auto -> Gmres`)

50-stage templated EKV MOSFET chain (`unk = 54`, `steps = 32`, `Trapezoidal + Rannacher`, symbolic `w_n, r_stage`):

- **Templated SSA Op Counts (`jit_op_counts`)**: `(nl_cur_ssa=1, nl_chg_ssa=1, pt_src_ssa=0)` (zero SSA overflow).
- **Compile Time**: `16.34 ms` (`1t`), `15.93 ms` (`16t`), `15.85 ms` (`32t`).
- **Solve & Adjoint**: `fwd = 103.404 ms`, `VJP = 103.884 ms` (`1.00x` overhead, `1t`); `fwd = 102.275 ms`, `VJP = 102.550 ms` (`1.00x`, `16t`); `fwd = 103.617 ms`, `VJP = 104.044 ms` (`1.00x`, `32t`).

---

## 4. Python SciPy `L-BFGS-B` 500 kHz Buck Converter Sizing (`12 V -> 3.30 V`)

Closed-loop differentiable power-stage sizing in [`crates/zym-py/tests/test_shooting_pss.py`](../../crates/zym-py/tests/test_shooting_pss.py) using `solve_vjp_from_traj_into` + `period_mean_cotangent_into` + `period_rms_cotangent_into` + `smooth_ripple_cotangent_into` with `scipy.optimize.minimize(..., method="L-BFGS-B", jac=True)`:

- **Variables**: `(L, C, R_on, duty)` optimizing regulation at `V_target = 3.300 V`, smooth ripple cap `<= 20 mV`, efficiency (`P_out / P_in_tot` with `P_gate = k_qg / R_on`), and passive LC volume.
- **Observed Optimization Run**: `nit = 40`, `nfev = 44`, wall time **`100.21 ms`**:
  - Output voltage `V_out_avg`: `2.866 V -> 3.3001 V` (`0.1 mV` error)
  - Output ripple `V_pp`: `68.08 mV -> 1.33 mV`
  - System efficiency `eta`: `78.03% -> 85.43%` (`+7.40%` efficiency gain)
  - Sized design: `L = 60.00 uH`, `C = 38.36 uF`, `R_on = 156.2 mOhm`, `D = 0.3228`.

---

## 5. `ngspice-47` Suite 10 Cross-Engine Parity & Speedups

From `benchmarks/compare/circuit_parity/run_parity.py` (all **253/253** checks passing across Suites 1–10):

| Deck | Metric | Zym (`ShootingPssPlan`) | `ngspice-47` (Settled Tran) | Rel Error | Zym Solve Time (ms) | `ngspice-47` Time (ms) | Speedup |
|:---|:---|---:|---:|---:|---:|---:|---:|
| `s10_buck_ccm.cir` | `V_out_mean` | `3.8484 V` | `3.8432 V` | `1.354e-03` | `2.357` | `1906.7` | `809x` |
| `s10_buck_ccm.cir` | `V_out_ripple_pp` | `5.98 mV` | `5.99 mV` | `1.526e-03` | — | — | — |
| `s10_buck_ccm.cir` | `I_L_mean` / `I_L_pp` | matched | settled 350 cyc | `1.249e-03` / `6.027e-03` | — | — | — |
| `s10_buck_ccm.cir` | Efficiency `eta` | matched | settled 350 cyc | `6.995e-03` | — | — | — |
| `s10_boost_dcm.cir` | `V_out_mean` | `14.3072 V` | `14.3058 V` | `1.038e-04` | `13.809` | `26973.4` | `1953x` |
| `s10_boost_dcm.cir` | `V_out_ripple_pp` | `160.61 mV` | `160.15 mV` | `2.864e-03` | — | — | — |
| `s10_boost_dcm.cir` | `I_L_peak` / `I_L_mean` | matched | settled 550 cyc | `1.418e-02` / `9.193e-03` | — | — | — |
| `s10_flyback_k.cir` | `V_out_mean` | `3.3206 V` | `3.3306 V` | `3.000e-03` | `29.197` | `14779.4` | `506x` |
| `s10_flyback_k.cir` | `V_out_ripple_pp` | `72.56 mV` | `72.96 mV` | `5.518e-03` | — | — | — |

---

## 6. Regressions, Zero-Allocation & Workspace Gates

- **Hot-Loop Zero Heap Allocations (`crates/zym-circuit/tests/c15_zero_alloc.rs`)**: **0 allocations** after warm-up for both `DirectMonodromy` and `Gmres` modes across `solve_single_into`, `solve_vjp_from_traj_into`, `solve_vjp_into`, `solve_batch_into`, and `solve_sweep_into` (as well as all existing zero-alloc gates: `c14_zero_alloc`, `c13_zero_alloc`, `ekv_zero_alloc`, `hb_zero_alloc`, `dae_zero_alloc`, `arena_intern`).
- **Key Baseline Latencies (0% Regression)**:
  - `circuit_bode` (100k x 3 complex outputs): **`0.105 ms`** (gate `< 0.25 ms`, `2870.7 M point-outputs/s`).
  - Python `SweepSession.run_params` (100k x 3): **`0.084 ms`** (gate `< 0.40 ms`; `eval_complex_into = 0.188 ms`, `NumPy = 0.337 ms`).
  - `c14_two_tone_hb` (`Auto`): `1c fwd = 2.236 ms`, `1c fwd+VJP = 3.025 ms`, `64-pt batch = 17.92 ms`.
  - `c13_pac_pss`, `dae_core`, `harmonic_balance`, `nonlinear_transient`, `ekv_mos`, `noise_and_k`: all clean with no regression.
- **`zym-wasm` Dependency Boundary**: `cargo +1.100.1 tree -p zym-wasm --no-default-features --target wasm32-unknown-unknown` verified **0** hits for `zym-groebner`, `zym-calculus`, `zym-dae`, and `rayon`; all feature combinations compile with 0 warnings.
