# Batch C12b — 4-terminal $C^\infty$ smooth EKV MOSFET, Ward–Dutton charges, all-region noise, and compiled operating-point extraction

Date: 2026-12
Crates: `crates/zym-circuit` (`ekv.rs`, `dc_nonlinear.rs`, `transient.rs`,
`noise.rs`, `dc_ac_adjoint.rs`, `spice.rs`), `zym`, `zym-py`, `zym-wasm`
Toolchain: `cargo +1.100.1`, `Cargo.lock` unchanged (zero new external crates).

---

## 1. Model

### 1.1 Exact overflow-free `softplus`

`ekv::exact_softplus` implements the algebraic identity

```
r  = sqrt(u^2 + 1)
u+ = (u + r)/2 > 0          u- = (u - r)/2 < 0
softplus(u) = u+ + ln(exp(-u+) + exp(u-))
```

Because `u+ + u- = u`, the right-hand side is `ln(exp(u+)(exp(-u+) + exp(u-)))
= ln(1 + e^u)` **exactly** for every finite `u` — no knee bias anywhere — while
both exponents stay strictly negative (`exp(-u+) <= 1`, `exp(u-) <= 1`), so the
log argument always lies in `[1, 2]`. The expression is one `sqrt`, one `log`
and two `exp`s, which the JIT fuses into shared AVX-512/AVX2 kernels.

Numerical sweep (`tests/ekv_mos.rs::exact_softplus_*`):

| quantity | worst case |
|---|---|
| `|softplus - ln_1p(exp(u))|`, `u ∈ [-30, 500]` (5030 samples) | `9.1e-16` absolute |
| relative error where `softplus > 1e-13` | `< 1e-12` |
| symbolic derivative vs `sigmoid(u)`, `|u| <= 40` | `< 1e-8` relative |
| compiled value / derivative at `u = ±10^4` | finite, no overflow |

Deep subthreshold (`u < -30`) keeps the *absolute* error at the `ln`
conditioning floor (`~1e-16`), which is `1e-15` relative on `i_f = softplus²`
and far below any physical current.

### 1.2 Current law

Ports are `[(g, b), (s, b), (d, b)]`, so the four-terminal device is exactly
symmetric under `D ↔ S` with `V_ds → -V_ds` (verified to `1e-15`):

```
s   = +1 (NMOS) / -1 (PMOS)
b   = KP · W/L · (1 + DBETA)          V_T = VTO + DVT
V_P = (s V_gb - V_T)/n                                   (GAMMA = 0)
V_P = V_G' - PHI - GAMMA(sqrt(V_G'+ + (GAMMA/2)^2) - GAMMA/2)   (GAMMA > 0)
i_f = softplus((V_P - s V_sb)/(2U_T))^2
i_r = softplus((V_P - s V_db)/(2U_T))^2
I_D = s · 2 n_eff b U_T^2 (i_f - i_r)(1 + LAMBDA(sqrt(V_ds^2 + 1e-8) - 1e-4))
```

`GAMMA == 0` is a **compile-time** decision (the constant is inspected before
the arena is touched), so the fast simplified form and the EKV 2.6 body-effect
form each keep exact derivatives inside their regime.

### 1.3 Ward–Dutton charge conservation

```
q_I = 2/3 (x_f^2 + x_f x_r + x_r^2)/S_x - 1/2
q_D = 2/15 (2x_f^3 + 4x_f^2 x_r + 6x_f x_r^2 + 3x_r^3)/S_x^2 - 1/4
q_S = 2/15 (3x_f^3 + 6x_f^2 x_r + 4x_f x_r^2 + 2x_r^3)/S_x^2 - 1/4
Q_G = s(C_ox(WL)(n_eff-1)/n_eff · (s V_gb - V_T) + q_I Q_0/n_eff)
Q_D = -s Q_0 q_D          Q_S = -s Q_0 q_S          Q_0 = 2 n_eff U_T C_ox W L
```

All three branches are referenced to the **bulk**, so `Q_G + Q_D + Q_S + Q_B ≡ 0`
holds structurally (the bulk receives the exact negative sum): charge
conservation is exact for BDF-1, Trapezoidal and BDF-2 by construction.

Measured limits (`tests/ekv_mos.rs`):

| limit | analytic | measured |
|---|---|---|
| weak inversion `g_m/I_D` | `1/(n U_T)` | `< 1e-3` of the limit from `V_T-0.45 V`; 1.19e-2 at `V_T-0.25 V` where the exact `sp'/(sp nU_T)` (verified to `1e-10`) is 1.2 % below the asymptote |
| weak inversion `g_mb/g_m` | `n - 1` | `0` error |
| weak inversion `C_gs`, `C_gd` | `0` | `< 1e-6 C_ox WL` |
| weak inversion `C_gb` | `(n-1)/n C_ox WL` | `< 1e-6` |
| moderate inversion `g_m` | `I_S/(nU_T)√i_f(1-e^-√i_f)` | `< 1e-12` |
| strong inversion `I_D` | `β/(2n)(V_GS-V_T)²` | `2e-3` |
| strong inversion `C_gs` | `2/3 C_ox WL` | `2e-3` |
| strong inversion `C_gd` | `0` | `< 1e-5 C_ox WL` |
| strong inversion `C_gb` | `(n-1)/(3n) C_ox WL` | `5e-3` |
| `Q_D/Q_S` in saturation | `40/60` | `0.6533` at `i_f = 221`, `0.6636` at `i_f = 4500` |
| triode `C_gs = C_gd` | `C_ox WL/2` | `2e-3` |
| `C^∞` across `V_GS = V_T` | no kink | `d gm/dV_gs` jump `< 1e-2` over a 1 V sweep |
| transient gate charge (loop) | `0` | `< 1e-13 C` for BDF-1 / Trap / BDF-2 |

### 1.4 Unified all-region noise

One source carries `S_th = 4 k T (I_S/U_T) q_I` plus
`S_1/f = KF |I_D|^AF /(C_ox W L f^EF)`. Because `q_I` is the same normalized
inversion charge the charge model uses, the thermal law interpolates the three
textbook limits smoothly (verified against the closed forms):

| region | analytic identity | measured |
|---|---|---|
| weak inversion | `S_th = 2 q I_D` | **3.84e-4** at `V_T0-0.25`, `2.0e-5` at `V_T0-0.35`, `2.3e-7` at `V_T0-0.5` (gate `< 1e-3`) |
| strong-inversion saturation | `S_th = 8/3 n k T g_m · (1 - 3/(4√i_f))` | `< 3e-3` of the predicted first-order law |
| `V_DS = 0` | `S_th = 4 k T g_ds0 · (1 - 1/(4√i_f))` | trend to `> 0.98` |

The measured drain PSD is recovered from the compiled noise plan through a
noiseless load and agrees with the analytic expression to `< 1e-9`.

---

## 2. Compiled operating-point extraction

`NonlinearDcPlan` now stores a `MosDeviceRecord` per device plus two extra
programmes compiled from the same input layout
(`[i_f, V_dsat, overdrive, CGSO·W, CGDO·W, CGBO·L]` and the raw terminal
charges). `extract_mos_op[_into]` evaluates:

```
id, vgs, vds, vsb, gm, gds, ro, gmb, gm/|id|, cgs, cgd, cgb, cds,
inversion_coeff (None for LEVEL=1), region, vdsat
```

* conductances are the model's **own port partials**
  (`gm = ∂I/∂port_gate`, `gds = ∂I/∂port_drain`,
  `gmb = -(∂I/∂v_gb + ∂I/∂v_sb + ∂I/∂v_db)`), so `gmb = (n_eff-1)gm` stays
  exact even for the very common "source shorted to bulk" deck where the
  assembled node column would cancel the body term;
* capacitances are the gate row (`cgs, cgd, cgb`) and the drain row
  (`cds = -∂Q_D/∂V_S`, `cdg = -∂Q_D/∂V_G`, `cdd = -∂Q_D/∂V_D`) of the
  Ward–Dutton matrix from the compiled charge derivatives plus the overlap
  caps, so the hybrid-π built from the dictionary reproduces the compiled AC
  response exactly (bulk entries follow from charge conservation);
* `region` uses `i_f` and the polarity-normalized `V_ds` against
  `V_dsat = 2 n_eff U_T √(i_f + 1/4)`;
* the extractor is **allocation-free** (`extract_mos_op_into`,
  `mos_op_flat_into`) and ships `mos_op_names()` / `mos_op_dict()` for the
  symbolic MNA / SAG path.

Extractor vs 5-point finite differences of `I_D`, `Q_G`, `Q_D` at six biases
(saturation, triode, moderate, weak, body-biased, high overdrive):
`gm < 1e-7`, `gds/gmb < 1e-6`, `cgs/cgd/cgb/cds < 1e-7` relative (C-scale).
The extracted `gm`, `gds`, `ro` reproduce the DC→AC linearization gain to
`1e-6`.

---

## 3. Full-stack 5-point FD adjoint parity (`< 1e-8`)

`tests/ekv_mos.rs` differentiates an EKV common-source stage with respect to
**`w, l, kp, vto, n, lambda, dvt, dbeta, cox, vg, rl, cl`**. The reference is a
five-point central difference evaluated on a geometric step ladder; the
*flattest* consecutive pair is used and its residual drift is reported as the
reference's own resolution (`FdEstimate::floor`). The harness
(`assert_adjoint_parity`) prints one line per parameter and asserts
`rel <= 1e-8` for every parameter the reference can resolve; a parameter the FD
cannot resolve (its ladder never leaves round-off) is instead proven
*negligible* (`|d| * |p| <= 1e-9 * |metric|`) and must lie inside the measured
floor.

| solver | parameters | checked at `< 1e-8` | provably negligible | worst relative error |
|---|---|---|---|---|
| DC VJP | `vg rl w l kp vto n lam dvt dbeta` (`cl`, `cox` exactly zero) | 12 | 0 | **6.55e-10** |
| coupled DC→AC bode-MSE VJP | all 12 | 11 | 1 (`cox`) | **4.07e-11** |
| transient VJP (BDF-2, DcOp) | all 12 | 12 | 0 | **6.21e-10** |
| transient VJP (BDF-2, Zero) | all 12 | 12 | 0 | **6.64e-11** |
| harmonic-balance VJP (`H = 3`) | all 12 | 12 | 0 | **1.66e-10** |
| integrated input-referred noise VJP | all 12 | 9 | 3 (`lam`, `cl`, `cox`) | **1.06e-12** |

Two reference floors were diagnosed rather than papered over:

* **transient `cl`** — the earlier `~2e-8` discrepancy was *truncation of the
  reference*, not the adjoint: at a 1 % relative step the `O(h⁴)` term is
  `2e-8`. On the ladder the `3e-3` step gives `1.48e-10`
  (adjoint `3.6870284086e11` vs FD `3.6870284080e11`).
* **transient `cox`** — the floor is set by the *forward* Newton tolerance.
  With the default `rel_tol_v = 1e-6` the ladder plateaus at `4.8e-7`; with
  `abs_tol_v = 1e-12, rel_tol_v = 1e-10` it drops to `4.6e-9` and the measured
  error is `6.21e-10`. The test therefore runs the FD at the tighter tolerance
  and documents why.
* **noise `lam`, `cl`, `cox`** — for input-referred noise the metric is
  `S_id/g_m²`; `C_L` cancels identically and `lambda` only shifts `g_ds`
  against a 10 kΩ load, so `|d| * |p| <= 5e-19` against a metric of `8.6e-4`
  (`<= 1e-9 * metric`). Both the adjoint and the FD stay inside the measured
  floor (`1.2e-15` … `4.2e-7`).

Pelgrom mismatch: `∂V_out/∂ΔV_T` from the DC adjoint is a finite positive
offset gain, and the 1-pass `σ_Vos² = Σ_i(∂V_out/∂ΔV_T,i)²σ²` matches the
differential-pair FD.

### 3.1 Operating-point extractor (`< 1e-9`)

`extractor_matches_finite_differences` differentiates the extractor's own
`I_D`, `Q_G`, `Q_D` (Richardson-extrapolated five-point reference, so the
`O(h⁴)` truncation is removed at a step that stays above the ulp floor) at
seven biases (saturation, triode, moderate, weak, body-biased, high overdrive,
`V_ds = 0`):

| quantity | gate | measured worst |
|---|---|---|
| `gm`, `gds`, `gmb` | `< 1e-9` | **2.78e-10** |
| `cgs cgd cgb cds cdg cdd` | `< 1e-9` (relative to `C_ox W L`) | **6.06e-13** |
| four-terminal row sum `|Σ_T dQ_i/dV_T|` for `Q_G, Q_D, Q_S` | `< 1e-9 * C_ox W L` | **6.67e-13** (`6.8e-27 F` absolute) |

`ro` is asserted to be the exact reciprocal of the extracted `gds`.

### 3.2 Small-signal AC gain **and −3 dB bandwidth**

`extractor_small_signal_gain_matches_the_ac_linearization` plugs the extracted
dictionary into the symbolic hybrid-π of the loaded stage,

```
H(s) = (g_m - s c_dg) / (s (c_dd + C_L) - G),      G = 1/R + g_ds
```

and compares it with the compiled DC→AC linearization of the full four-terminal
device (`gmin = 0`, so the model carries no shunt):

```
DC gain    -4.574430e0  (agreement 1e-16 … better than 1e-9 asserted)
-3 dB      1.000126e8 rad/s (dictionary) vs 1.000126e8 rad/s (compiled),
           relative difference 3.3e-16   (gate: < 1e-9)
```

This is why the dictionary exposes the whole drain row: `cdg`, `cds`, `cdd`
(plus `cgs`, `cgd`, `cgb` for the gate row); the bulk entries follow from
charge conservation. `c_dd` — not `c_ds` — is the drain self-capacitance that
sets the pole, and `c_dg` is the feedforward zero.

## 4. Zero allocations

`tests/ekv_zero_alloc.rs` (counting global allocator) proves **0 bytes** after
warm-up for a netlist with a 4-terminal EKV device (3 intrinsic charges + 2
overlap caps + flicker/thermal noise), across `Scalar / AVX2 / AVX-512 / Auto`:

| hot loop | calls | allocations |
|---|---|---|
| DC Newton (`solve_batch_into_with_status`) | 1 block × 4 modes | 0 |
| transient (`solve_fixed_step_into`, BDF-2) | 24 steps × 4 modes | 0 |
| harmonic balance (`solve_batch_into`, `H = 5`) | 1 and 4 corners | 0 |
| coupled DC→AC VJP | 1 block × 4 modes | 0 |
| `.noise` forward | 1 block × 4 modes | 0 |
| `extract_mos_op_into` / `mos_op_flat_into` | 1 point | 0 |

---

## 5. Throughput (`cargo +1.100.1 bench --bench ekv_mos`)

### 5.1 EKV 5-stage CMOS chain transient — 256 corners × 500 steps, BDF-2

| mode | 1 thread forward | 1t forward+VJP | 16 threads forward | 16t forward+VJP |
|---|---|---|---|---|
| Scalar | 5861 ms | 8611 ms (1.47×) | 560 ms | 855 ms (1.53×) |
| AVX2 | 189 ms | 276 ms (1.46×) | 27.2 ms | 41.3 ms (1.52×) |
| AVX-512 | 133 ms | 192 ms (1.45×) | 20.7 ms | 31.1 ms (1.50×) |
| Auto | 133 ms | 192 ms (1.44×) | 20.8 ms | 31.3 ms (1.50×) |

AVX-512 is `44×` faster than scalar single-threaded and `27×` at 16 threads;
the VJP costs `~1.5×` the forward pass.

### 5.2 EKV differential pair — 1,000 PVT + Pelgrom corners, DC + 2-point AC + 32-point noise

| mode | DC | DC→AC + VJP | noise | corner-µs (all three) |
|---|---|---|---|---|
| Scalar | 3 µs | 57 µs | 20 µs | 79.9 |
| AVX2 | 1 µs | 58 µs | 42 µs | 25.4 |
| AVX-512 | 3 µs | 64 µs | 44 µs | 13.8 |
| Auto | 2 µs | 64 µs | 44 µs | 13.7 |

### 5.3 EKV 2-stage RF amplifier — harmonic balance `H = 15`, 256 corners

| threads | forward | forward + VJP | per corner |
|---|---|---|---|
| 1 | 19.0 ms | 26.5 ms (1.39×) | 74 µs |
| 16 | 4.8 ms | 7.6 ms (1.58×) | 19 µs |

### 5.4 Python 50-iteration joint gain + bandwidth + noise sizing

`crates/zym-py/tests/test_ekv_mos.py::test_ekv_ota_joint_gain_bandwidth_noise_sizing`
runs 50 Adam iterations, each with a DC solve, the operating-point extraction,
a DC VJP, a coupled DC→AC bode-MSE VJP over 3 frequencies and an integrated
input-referred noise VJP over 25 frequencies:

```
50 iterations: 70 ms   (1.4 ms per iteration, 5 compiled plans, no sympy/mpmath)
```

---

## 6. Surfaces

* Rust: `NonlinearNetlist::{add_ekv_mos, add_ekv_mos_values, ekv_params,
  set_mos_name, mos_devices}`, `NonlinearDcPlan::{extract_mos_op,
  extract_mos_op_into, extract_mos_op_batch_into, mos_op_flat[_into],
  mos_op_dict, mos_op_names, mos_devices, mos_device_count}`,
  `NonlinearDcPlan::eval_charge_values_into`, re-exported through `zym::circuit`.
* Python: `NonlinearNetlist.add_ekv_mos(d, g, s, b, w, l, kp, vto, *, n,
  lambda_expr, ut, gamma, phi, dvt, dbeta, cox, cgso, cgdo, cgbo, cbd, cbs, pb,
  mj, fc, kf, af, ef, pmos, name)`, `NonlinearDcPlan.extract_mos_op /
  mos_op_dict / mos_op_flat / mos_op_names / num_mos_devices`,
  `SpiceCircuit.mos_device_names / param_names`.
* Wasm (both `full` and `circuit-lite`): `ZymNonlinearNetlist.addEkvMos(d, g, s,
  b, opts)`, `mosDeviceNames`, `setMosName`,
  `ZymNonlinearDcPlan.extractMosOp / mosOpDict / mosOpFlat / mosOpNames /
  numMosDevices`.

SPICE: `.model <name> NMOS|PMOS(LEVEL=44 ...)` and `LEVEL=EKV`
(case-insensitive), with `VTO KP N GAMMA PHI LAMBDA TOX COX CGSO CGDO CGBO CBD
CBS PB MJ FC KF AF EF` and instance-level `DVT={..} DBETA={..}` mismatch
expressions. `M=` scales the geometry (and therefore every capacitance).

---

## 7. Gates

```
grep -rn "#\[deprecated" crates/                     -> 0
cargo +1.100.1 fmt --all -- --check                  -> PASS
cargo +1.100.1 check --workspace --all-targets       -> 0 warnings
cargo +1.100.1 check -p zym-circuit --target aarch64 -> 0 warnings
cargo +1.100.1 test --workspace (debug & release)    -> 0 failures
cargo +1.100.1 test --doc -p zym                     -> 9/9
wasm32 12-crate --no-default-features                -> 0 warnings, wgpu/rayon 0
zym-wasm 4 bundles + node suites                     -> PASS (incl. ekv_mos 34/34)
  circuit_lite (ZYM_PKG=.../pkg-lite)                -> 72/72 checks
  Micro-JIT 100k x 3 SoA sweep (circuit-lite)        -> 0.704-0.720 ms (median 0.709, 10 runs) < 0.75 ms
  same sweep on the pre-C12b tree (git worktree HEAD)-> 0.705-0.718 ms (median 0.706): no regression
  (the number is load-sensitive: under a load average of ~12 it can
   straddle 0.75 ms, which is the asserted check in circuit_lite.mjs)
pytest crates/zym-py/tests/                          -> 200 passed
circuit parity (Suites 1-7, ngspice-47)              -> 213/213
git diff Cargo.lock                                  -> empty
```
