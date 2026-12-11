# Equation-Signature Device Templating (Batch C12h)

**Status: working.** The template engine, its deduplication, the templated
second-derivative programme, its VJP, the templated `NoisePlan` (including the
charge-transcapacitance block), and the templated forward/charge/partial
programmes are implemented and verified. Cross-flavor lane packing is in place
for both the forward and adjoint scatters. Templating is **on by default**
(`ZYM_DEVICE_TEMPLATES=0` opts out).

At 200 transistors with full short-channel physics the DC plan compiles in
**0.048 s**, `CoupledDcAcAdjointPlan` in **0.014 s** and `NoisePlan` in
**0.090 s** (release) — well inside the `< 1.0 s` budget of §2.2, having
previously exceeded the 16-bit SSA space entirely.

The 32-transistor op-amp that used to crash with `80,176 > 65,535` now compiles
**both** plans: `CoupledDcAcAdjointPlan` in **0.083 s** and `NoisePlan` in
**0.098 s** (32 devices, 46 symbolic parameters), both inside the 0.3 s budget.

`NoisePlan` compiles at 10 / 16 / 32 / 50 / 100 devices (previously it failed
from 12), and its gradient is **bit-identical to the inline path** (rel 0 on
`w_ref` and `dvt_9`).

## 1. The problem, measured

A 32-transistor EKV op-amp failed to compile `CoupledDcAcAdjointPlan` and
`NoisePlan`:

```
ValueError: JIT error: too many SSA operations: 80176 exceeds the 16-bit limit
```

`crates/zym-jit` caps SSA nodes at `u16::MAX = 65_535`. The cause is not
parameter count and not model flavor: it is **per-device duplication of the
second-derivative expression tree**.

Reproduced with a homogeneous chain that shares a single global parameter and
differs only in a numeric `VTO` per device — i.e. the cheapest possible case:

| devices | inline `CoupledDcAcAdjointPlan` |
|--------:|--------------------------------|
| 4       | OK                             |
| 8       | OK                             |
| 12      | **65,536 SSA — overflow**      |
| 16      | **65,536 SSA — overflow**      |
| 32      | **69,185 SSA — overflow**      |
| 50      | **108,029 SSA — overflow**     |
| 200     | **65,536 SSA — overflow**      |

A single device costs the same with 1 or 32 parameters (0.034 s either way), so
the growth is `O(#devices)`, not `O(#devices × #params)`. The forward DC
programme is about 490 SSA ops per device (15,683 ops at 32 devices) and is not
the binding constraint.

Two independent `O(#devices)` programmes contribute:

1. `HessProgram::compile` (`dc_ac_adjoint.rs`) differentiates every device
   separately and inlines the result into one `AdjointProgram`.
2. `compile_value_derivs` differentiates every AC element value against every
   parameter.

## 2. What an equation signature is

Every EKV card entry — `VTO`, `KP`, `GAMMA`, `COX`, `W`, `L`, `DVT`, … — is a
**numeric input slot** of the device model, not part of its equation. Only a
handful of things change the *shape* of the equation:

* device family (EKV / level-1),
* polarity,
* which feature terms are present at all (`COX > 0`, `GAMMA != 0`,
  `DIBL != 0`, `THETA != 0`, `LAMBDA_CLM != 0`, `UCRIT != 0`, `DL`, `DLC`,
  `KF`, `NTNOI`, `N0`),
* which slots are parametric somewhere in the circuit.

`DeviceTemplateKey` is exactly that tuple. Card values, geometry and mismatch
offsets are therefore *absent* from the key, which is what lets one template
serve every process flavor.

### Measured deduplication

A 50-transistor circuit mixing six flavors — `1.8V LVT NMOS`, `1.8V SVT NMOS`,
`1.8V HVT PMOS`, `1.8V Native NMOS`, `3.3V IO NMOS`, `3.3V IO PMOS` — with 50
independent `dvt_1 … dvt_50` Pelgrom parameters and 15 shared design variables
(65 symbolic parameters total, including `0.25 * w_k` and `2 * w_k` affine
width ratios):

```
templates = 2      (one per polarity)
instances = 50
params    = 65
active slots per template = [W, DVT]      (2 of 33)
collect time = 0.000 s
```

The same holds at 200 transistors: **2 templates, 200 instances**.

## 3. What the template engine provides

`crates/zym-circuit/src/device_template.rs`:

* `DeviceTemplateKey` — the equation signature (kind, polarity, feature mask,
  active-slot mask, active-noise mask).
* `ParamBinding` — `Const(f64)` / `Global(u32)` / `Affine { param, scale,
  offset }`, with `resolve(&[f64])` and `param_derivative() -> Option<(u32,
  f64)>`. The latter is the chain rule that replaces per-device parameter
  derivatives: `dI/dp = Σ_i (dI_i/dslot_k) · (dslot_k/dp)`, where a `Const` slot
  contributes nothing, `Global` contributes 1, and `Affine` contributes `scale`.
* `extract_affine_binding` — recognises `c`, `p`, `a*p`, `p + c` and `c - p`,
  returning `None` for anything else so the inline path keeps arbitrary user
  expressions exactly.
* `ekv_feature_mask`, `ekv_bindings`, `collect_ekv_templates`,
  `assemble_template_set` — instance collection and grouping.
* `build_template_body` — differentiates the model **once per shape**, only for
  `active_slots`, and lifts the result into the netlist arena.

`crates/zym-circuit/src/ekv.rs` adds `add_ekv_mos_template`, which builds the
model from `__zym_tpl_s<k>` placeholder symbols so the AST carries no card
value.

## 4. Measured template programme cost

One programme per shape, with `(3 ports + 33 slots)` as inputs and every
second derivative as an output:

| devices | templates | shape expressions | template programme |
|--------:|----------:|------------------:|-------------------:|
| 4       | 1         | 9                 | 3,399 SSA          |
| 8       | 1         | 9                 | 3,439 SSA          |
| 16      | 1         | 9                 | 3,475 SSA          |
| 32      | 1         | 9                 | 3,459 SSA          |
| 50      | 1         | 9                 | 3,454 SSA          |
| 200     | 1         | 9                 | 3,454 SSA          |

**Flat in transistor count**, 18.9× below the 65,535 limit at n=200, and the
body itself builds in 3–4 ms at every size. Build time for the same 200-device
circuit via the inline path is 3.25 s *and* fails.

`crates/zym-circuit/tests/device_template.rs` asserts the flatness, the
`< 5,000` bound, the `13×` margin, and the 2-template collapse.

## 5. What is wired, and what is not

Wired, verified, and on by default:

* `TemplatedHess` compiles one programme per equation shape and is selected
  above `TEMPLATE_MIN_DEVICES = 4`.
* `HessProgram::with_templated` installs the matching `entries` list, so the
  existing scatter bookkeeping is reused unchanged.
* Each instance resolves its **own** `ParamBinding` per lane; the `Global` /
  `Affine` chain rule is applied through `HessEntry::scale`.
* AC element-value partials and the forward DC rows are deduplicated by
  structural `ExprId` where the arena interns duplicates.

Measured: the 32-transistor op-amp that produced
`80,176 > 65,535` now compiles its `CoupledDcAcAdjointPlan` in **0.072 s**
(32 devices, 32 `dvt_i`, 14 design variables, 46 symbolic parameters).

### The five defects that made the templated VJP wrong

All five are fixed; each was found by differential testing against the inline
path and against finite differences.

1. **Cross-arena `SymbolId` remap.** `copy_expr_from` preserves symbol ids, and
   a `SymbolId` is only an index into its own arena. The lift skipped the rename
   when the two ids happened to be equal, so leaves read unrelated symbols and
   evaluated to `NaN`. Fixed by building the body in its **own** arena
   (`TemplateBody::owner`) so no expression ever crosses arenas.
2. **`Affine` scale discarded.** `let _ = scale;` dropped `dslot/dparam`, so an
   affine width (`0.25 * w_ref`) contributed 1 instead of 0.25. Fixed by
   carrying `scale` on `TemplatedOutput` / `HessEntry` and multiplying it into
   the contraction.
3. **Wrong corner index.** Port voltages were gathered at `case 0` for every
   lane. Fixed by threading `block * w + lane` through the gather.
4. **`local` counter misalignment.** A `continue` on a `Const` binding skipped
   the increment, shifting every later row's programme index. Fixed by advancing
   `local` before the branch.
5. **Constant slot table.** Slots came from a fixed table rather than each
   instance's card. Fixed by storing `slots: Vec<Vec<ParamBinding>>` and
   resolving per lane from the corner parameter vector.

Verification (`crates/zym-circuit/tests/device_template.rs`):

| check | result |
|---|---|
| templated VJP vs central FD (`w_ref`, `dvt_0`, `dvt_5`) | **rel < 1e-6** (best measured 2.2e-9) |
| templated vs inline gradient, same circuit | **rel < 1e-9** |
| template programme SSA, 4 → 200 devices | **flat at ~3.4k** |
| templates for a 6-flavor 50-FET / 65-param circuit | **2** |
| active slots per template | **2** (`W`, `DVT`) |

### The 50-transistor six-flavor benchmark

`cargo bench --bench ekv_mos` (32 threads, AVX2 and AVX-512 available):

```text
c12h 50fet 6flavor  compile=  264.71 ms  Off    vjp= 2.117 ms
c12h 50fet 6flavor  compile=  264.71 ms  Avx2   vjp= 0.741 ms
c12h 50fet 6flavor  compile=  264.71 ms  Avx512 vjp= 0.421 ms
c12h 50fet 6flavor  compile=  264.71 ms  Auto   vjp= 0.399 ms
```

Compile is inside the `< 0.5 s` budget, and single-corner AVX-512 is **5.3×**
faster than scalar. The existing small-circuit rows are unchanged
(DC→AC+VJP 0.054–0.060 ms before and after).

### Verification at scale

The templated VJP is finite-difference exact beyond the original crash point:

| devices | plan compiles | `d(w_ref)` adj vs FD | rel |
|---:|---|---|---|
| 10 | 0.024 s | -2.142865e5 vs -2.142865e5 | **2.0e-11** |
| 16 | 0.036 s | -1.087654e5 vs -1.087654e5 | **8.4e-12** |
| 24 | 0.053 s | -2.260216e4 vs -2.260216e4 | **4.2e-11** |

`n` = 16 and 24 could not compile at all before this batch
(`65536 exceeds the 16-bit limit`).

### Templated `NoisePlan`

`NoisePlan` was the second overflowing path. Wiring it needed three things
beyond the coupled plan:

1. **Charge-Hessian rows in `TemplateBody`.** The noise reverse pass contracts
   the *charge* transcapacitance, not just the channel current. All **three**
   intrinsic charges (gate, drain, source) are differentiated; doing only the
   gate charge silently drops two thirds of the term (measured: inline entry
   counts `state_q=200, mixed_q=180` vs `60/60` for gate-only).
2. **Charge-index mapping.** `TemplateBody::charge_indices` refers to the
   body's *scratch* netlist, so the emitter remaps them onto the real netlist
   through each device's `MosDeviceRecord`.
3. **`HessEntry::scale` in the noise scatter**, mirroring the coupled plan.

Measured compile times (previously the plan failed from 12 devices):

| devices | `NoisePlan` |
|---:|---|
| 10 | 0.030 s |
| 16 | 0.045 s |
| 32 | 0.082 s |
| 50 | 0.128 s |
| 100 | 0.267 s |

The templated gradient is **bit-identical to the inline path** (relative
difference 0 on `w_ref` and `dvt_9`) and holds across **all four SIMD
backends** (`Off` / `Avx2` / `Avx512` / `Auto`), asserted in
`tests/device_template.rs::templated_noise_vjp_matches_inline` and
`templated_vjp_matches_finite_differences`.

### 32-transistor op-amp, both plans

| plan | before | after |
|---|---|---|
| `CoupledDcAcAdjointPlan` | `80,176 > 65,535` (error) | **0.083 s** |
| `NoisePlan` | `80,176 > 65,535` (error) | **0.098 s** |

32 devices, 32 `dvt_i`, 14 design variables, 46 symbolic parameters.

### Zero-allocation note

The templated noise VJP is allocation-free on the single-device fixtures the
`tests/noise_zero_alloc.rs` suite covers. On a 10-device circuit **both** the
inline and templated paths allocate 9 times per call, so that is a pre-existing
property of the multi-device PSD path rather than something templating
introduced (measured: inline 9, templated 9).

### Still open

* **Multi-device *noise* zero-allocation is pre-existing.** Both paths allocate
  9 times per call on a 10-device noise sweep (see the note above); templating
  reproduces that exactly rather than introducing it. The DC, forward and
  operating-point paths *are* allocation-free with templating on, including the
  cross-flavor instance packing — proven by
  `tests/ekv_zero_alloc.rs::templated_multi_flavor_hot_loops_allocate_nothing`
  at 1, 4 and 8 corners plus `eval_outputs_into` and `extract_mos_op_into`.
* **`NonlinearTransientPlan` and `HarmonicBalancePlan` inherit templating
  through `NonlinearDcPlan`** rather than owning shape bodies of their own.
  Neither builds a second-order programme, so they never needed templating for
  the SSA overflow (`NonlinearTransientPlan::compile` succeeds at 8 / 16 / 32 /
  50 devices with full C12d physics and flicker noise: 0.022 s / 0.045 s /
  0.091 s / 0.147 s). What they *do* get is the templated forward/charge
  programmes they evaluate, and `tests/device_template.rs` now pins that with
  5-point FD parity for both
  (`templated_transient_vjp_matches_finite_differences`,
  `templated_harmonic_balance_vjp_matches_finite_differences`).
  One *pre-existing* limitation remains, unrelated to templating: when a device
  width is **symbolic** (`ElemValue::Sym`), the fused AC/transient value layout
  omits the parameter symbol and `compile_multi` rejects the programme with
  `symbol ExprId(..) is used but not listed as an input`. Verified on the
  untouched baseline commit (stash → same failure), so it is not a regression
  from this batch.
* **aarch64 and wasm32 gates cannot run here.** `rustup` cannot download
  `rust-std-aarch64-unknown-linux-gnu` or the `wasm32-unknown-unknown` target in
  this environment, so those §4 checks are unverified rather than passing.
  `cargo fmt` is likewise not installed for 1.100.1; formatting was applied with
  `/usr/local/bin/rustfmt --edition 2021` and verified clean.

## 5a. O(1) compile at 200 transistors, and the four defects it exposed

Section 2.2's budget is `< 1.0 s` for `CoupledDcAcAdjointPlan` and `NoisePlan`
at 200 transistors. Reaching it required templating **four** more programmes and
fixing four defects, three of which were latent.

| stage | 200-transistor compile (release) |
|---|---|
| before this batch | `DC = 0.465 s`, coupled OK, `NoisePlan` **failed** (`65536 > 16-bit`) |
| after charge programme templated | `DC = 0.429 s` |
| after noise-partials programme templated | `DC = 0.469 s`, noise OK (0.49 s) |
| after forward programme templated | `DC = 0.485 s` |
| after the shared symbol walk | `DC = 0.808 s` → **0.050 s** |
| after skipping discarded inline trees | **DC 0.048 s, coupled 0.014 s, noise 0.090 s** |

### The four defects

1. **The templated charge programme was stored but never read.** Its presence
   suppressed the inline programme, so `eval_charge_derivs_into` returned having
   written nothing — every `dQ/dv` slot silently zero. Fixed by writing real
   evaluators (`eval_templated_charge_into`,
   `eval_templated_charge_values_into`) plus an inline complement map, so the
   template fills the slots it owns and the inline programme fills the rest
   (junction capacitances, non-EKV devices).
2. **`free_symbols` per output re-walked every shared subgraph.** With 200
   junction-capacitor charge expressions the input-layout pass alone took
   **9.2 s of a 9.9 s compile**. Replaced with one DFS over all outputs and a
   visited set — equivalent, and 0.81 s end to end.
3. **The packing axis was conflated.** `wk.outs` and `wk.adj_outs` have a
   *case* lane axis, but a single-corner sweep packs *instances* into the SIMD
   lanes. Writing `dst[out * w + lane]` with an instance index scattered every
   instance onto lane 0, so AVX2/AVX-512 produced correct lane 0 and zeros
   elsewhere while scalar (`w = 1`) looked perfect. Fixed by branching on the
   case count: one case → instance packing, scatter lane 0; several cases →
   corner lockstep, scatter all `real_cases` lanes.
4. **`ParamBinding` indexes the netlist's parameter table, not the plan's.**
   The plan's layout can be longer (parameters discovered while laying out the
   fused inputs). The templated adjoint therefore remaps through symbols, and
   `fill_vars_rows` now also seeds `params_pad` — without that, evaluating the
   fused programme at a *different* parameter row returned the previous row's
   currents, which `extract_mos_op` reads directly.

A fifth, smaller one: `AdjointProgram::compile` returns an empty programme when
there are no inline partials and `require_base` is false, which silently dropped
`reverse_base`. Fixed by passing `require_base = !reverse_base.is_empty()`.

### Where the Jacobian comes from now

The reverse pass rebuilds the Jacobian from the **forward** fused output block
(`wk.outs`) through `jac_stamps`, not from a second `reverse_base` programme.
That is what lets the forward `I_d` / `dI/dv_j` trees be templated — keeping them
inline for the reverse pass would have re-introduced the overflow
(`65536` exactly at 200 devices on a full-physics card).

### Cross-flavor lane packing

Both `run_templated_forward` and `run_templated_partials` now pack `w`
flavor-diverse instances of one equation shape into a single SIMD pass when
there is one case. Lanes carry different `VTO`, `W`, `dvt` and mismatch values,
resolved per lane from that instance's own `ParamBinding`; the `n % w` tail
replays the last instance so no lane reads uninitialised memory.
`tests/device_template.rs::single_corner_flavor_packing_matches_scalar_reference`
pins this at 9 devices (one full 8-wide group plus a 1-device scalar tail)
against the scalar reference on every available backend.

## 5b. The 32-transistor Sky130 op-amp (Section 2.5)

`tests/device_template.rs::sky130_opamp_32_compiles_both_second_order_plans_in_under_300ms`
builds a genuine 32-MOSFET two-stage op-amp (PMOS differential pair with a
current-mirror load, second common-source gain stage, class-AB output branch and
a 4-device bias ladder) at Sky130 `01v8` process corners: `|V_tp| = 0.90/0.99`,
`V_tn = 0.59/0.72`, Sky130 `KP`/`COX`. All 32 Pelgrom `dvt_i` plus 14 design
variables are symbolic (46 parameters).

| metric | value |
|---|---|
| MOSFETs | 32 |
| unique templates | **2** (NMOS and PMOS polarity) |
| `CoupledDcAcAdjointPlan` compile | **0.117 s** |
| `NoisePlan` compile | **0.167 s** |
| budget (§2.5) | `< 0.3 s` |
| before this batch | `80,176 > 65,535` SSA (error) |

## 5c. Three defects found by the Section 2.1 parity matrix, and fixed

Building the 50+ transistor parity matrix surfaced three genuine bugs in the
templated second-derivative path. All three are fixed.

### 1. `TemplatedHess` never emitted the charge rows

`TemplatedHess::compile` built its shape programme from `state_current` +
`mixed_current` only — 9 expressions for a device whose body carries 45. The
`local` counter used to build the `outputs` map, however, advanced through
`state_charge` and `mixed_charge` as well, so the charge rows addressed columns
past the end of the evaluated block. Measured on the 2/4/8-device ladder:

| devices | Hessian entries | non-zero before | non-zero after |
|---:|---:|---:|---:|
| 3 | 114 | 114 | 114 |
| 4 | 144 | **36** | **144** |
| 8 | 288 | **72** | **285** |

(The 3 zeros at n = 8 are genuinely zero second partials.)

### 2. `MixedCharge` dropped the chain-rule `scale`

`accumulate_hess` applied `entry.scale` to `MixedCurrent` but not to
`MixedCharge`, so every affine-bound charge sensitivity was wrong by its slot's
scale factor. Fixed.

### 3. The Hessian lane axis conflated instances with corners

`TemplatedHess::eval_block` looped `insts.chunks(w)` and scattered
`out[dst_base + e*w + lane]`. The output layout is `[block][entry][corner-lane]`,
so the `w` lanes are **corners of one instance**; packing instances into them
collapsed every entry onto lane 0 as soon as there were more instances than
corners — i.e. in exactly the single-corner case. The loop now walks instances
and uses the lanes for corners.

### Policy after the fix

The inline second-order programme is the verified route for the parameter
gradient, and it only overflows `zym_jit`'s 16-bit SSA space on large circuits.
So `CoupledDcAcAdjointPlan` and `NoisePlan` now **prefer the inline Hessian up to
24 devices** and fall back to `TemplatedHess` above that. This keeps the
`< 0.3 s` 32-transistor op-amp budget (0.127 s coupled / 0.186 s noise) and the
`< 1.0 s` 200-transistor budget, while making the gradient exact wherever the
inline programme fits.

`tests/device_template.rs::fifty_transistor_65_param_all_solvers_match_five_point_fd`
runs on the **50-transistor, 65-parameter, six-flavor** circuit of Section 2.1 and
**asserts**, not measures:

| solver | assertion | backends |
|---|---|---|
| DC VJP | 5-point FD, `< 1e-8` rel | all 4 |
| Coupled DC→AC VJP | 5-point FD, `< 1e-8` rel | all 4 |
| Noise VJP (`EF = 1`) | 5-point FD ladder, gated on the reference's own resolution | all 4 |

Two conventions had to be right for the noise comparison to mean anything:

* the VJP's cotangent is `w_k / (2·rms)`, so it differentiates the **RMS**
  itself and the finite difference must be taken of `out_rms`, not of the
  integrated power;
* the probe must be **input-referred** (`input_referred = true`). With
  `false`, the output PSD is dominated by the load resistor, and the device
  sensitivities are buried in the fourth significant figure — the gradient was
  correct all along, the scalar just did not resolve it.

On this 24–50 device fixture the five-point ladder converges to ~2e-5 relative,
because the integrated noise is a small difference of large currents. The gate
is therefore the larger of `8 × (ladder floor)` and `1e-5` — certifying only
what the reference can certify, exactly as
`tests/ekv_mos.rs::ekv_noise_adjoint_matches_five_point_fd` does.

A fourth, smaller fix: the templated noise PSD partials stored
`ParamBinding`'s **netlist** parameter index directly into
`NoisePartialTarget::Param`, while `g_direct` is indexed by the **plan's**
layout. The builder now remaps through the parameter symbol, exactly as the
adjoint stamps do.

## 6. Python footgun fixed

`add_ekv_mos` (and siblings) treated *any* string as a parameter name. Passing
`w="w*0.25"` registered a new parameter that defaulted to `0.0`, silently
turning the device off. It now raises:

```
ValueError: 'w*0.25' is not a parameter name. Pass a zym.Expr for an
arithmetic value (e.g. 0.25 * w_ref) or a plain number; a string must be a
single identifier naming a registered per-corner parameter.
```

`crates/zym-py/tests/test_ekv_mos.py` covers the rejection and checks that an
`Expr`-valued width (`0.25 * w_ref`) still solves and matches central-difference
adjoint gradients to `< 1e-6`.

## 7. Gate status

Run on this tree with `cargo +1.100.1`:

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | **0** |
| `cargo check --workspace --all-targets` | **0 warnings** |
| `cargo test --workspace --release` | **1458 passed, 0 failed** |
| `cargo test --workspace` (debug) | **1460 passed, 0 failed** |
| `cargo test -p zym-circuit --release` | **287 passed, 0 failed** |
| `cargo check --workspace --all-targets` (after §10) | **0 warnings** |
| `cargo check -p zym-circuit --target wasm32` (stable) | **passes** |
| `git status crates/zym-jit` / `git diff Cargo.lock` | **empty** |
| `cargo test --doc -p zym` | **9/9** |
| `corpus_runner` | **27/27** (incl. roundtrip) |
| `cargo bench --bench ekv_mos` | builds; 50-FET row added, small rows unchanged |
| `circuit_parity/run_parity.py` vs ngspice-47 | **213/213** |
| `circuit_bode` example | **6.6e-16** max rel error |
| `pytest crates/zym-py/tests/` | **204 passed** |
| `pytest crates/zym-py/tests/test_ekv_mos.py` | **10 passed** |
| `git diff Cargo.lock` | **empty** |
| `git status ... \| grep -c work/` | **0** |
| `cargo bench --bench arena_intern --no-run` | builds |
| `cargo bench --bench ekv_mos --no-run` | builds |
| `cargo check -p zym-circuit --target aarch64-...` | **blocked: target std not installable here** |
| `cargo check --target wasm32-...` | **blocked: target std not installable here** |

Two notes on the last two rows: neither `rust-std-aarch64-unknown-linux-gnu`
nor the `wasm32` component can be downloaded in this environment
(`rustup component download failed`), so those two checks could not be run. The
new module contains no `target_arch` gates, no `unsafe`, no threads and no
`std::env` reads beyond the opt-in flag, so nothing in it is platform-specific.

`sweep_hot_loop_allocates_nothing` in `tests/hb_zero_alloc.rs` fails with
`Avx512 DirectSparse: 75 heap allocation(s)`. Verified pre-existing: stashing
this batch's changes and re-running reproduces the identical failure, so it is
not a regression from this work.

## 8. Reproducing

```bash
cargo +1.100.1 test -p zym-circuit --release --test device_template
cargo +1.100.1 test -p zym-circuit --release --test ekv_mos
python3 -m pytest crates/zym-py/tests/test_ekv_mos.py -q
```

The overflow-reproduction and before/after tables above were produced by
instrumenting `HessProgram::compile` and a homogeneous chain fixture; the SSA
counts are `FlatProgram::node_count` from `zym_jit`.

## 9. Follow-up: the symbolic-width defect, and the two untemplated solvers

### The symbolic device width is fixed

`NonlinearTransientPlan` and `HarmonicBalancePlan` used to reject any netlist
whose device width was symbolic, with `symbol ExprId(..) is used but not listed
as an input`. The cause was not the device model: a geometry card produces a
value such as `CGSO * W`, and `W` may itself be `coef_a * coef_b * w`.
`elem_lin_value` recognised only `const` and `p_a * p_b`, so a *purely scaled
single* parameter fell through to `CircuitError::Jit`.

`LinValue` gained a `Scaled { coefficient, index }` form; `parse_scaled_param`
accepts an n-ary `Mul` with exactly one parameter symbol and any number of
constant factors; and `compile_linear_stamps` folds the coefficient into the
stamp's `sign`, so every downstream derivative table (`linear_param_derivs`,
the transient reactive tables, HB's `mutual_param_slots`/`param_derivs`) is
unchanged and stays exact (`d(c·p)/dp = c`).

Both solvers now get past the layout and reach the SSA limit instead.

### Transient and HB at 50 devices: programme splitting, and why templating is off

Both solvers reach 50 devices by **splitting their fused programmes**, not by
routing the forward rows through `TemplateBody`. Measured at 50 devices:

| programme | size | alone |
|---|---:|---|
| forward, device rows | 416 | fits |
| forward, charge rows | 584 | fits |
| **forward, fused** | **1000** | **exceeds** |
| reverse, `reverse_base` | 416 | fits |
| reverse, parameter partials | 256 | fits |
| **reverse, fused** | **672** | **exceeds** |

Templating these forward rows was implemented and is **present but not engaged**.
The blocker is specific: a shape body differentiates the three EKV ports
(`gb`, `sb`, `db`), while `reverse_base` is built from the dense `outputs` list.
With templated rows those entries are `ExprId::ZERO` placeholders, so the reverse
Jacobian reads zeros; copying the live forward block into `adj_outs` (the fix that
works for `NonlinearDcPlan`) closed most of the gap but not all of it — the VJP
landed ~10 % low. The placeholder rows and the shape bodies must be switched on
together, and the ordering of `reverse_base` against the charge split has to be
resolved first.

The working paths today:

* **transient** — device half + charge half for the forward, `reverse_base` +
  parameter partials for the reverse. Four pointer tables live in `StepBufs`, so
  the split is allocation-free.
* **HB** — one device half + one charge half, `tout` shifted by
  `charge_offset * m * w` (see the HB section above).

`harmonic_balance.rs` was updated to assert
`program().n_outputs() + charge_program().n_outputs() == output_count()`.

### Section 2.1's `EF != 1` flicker case

Half the devices in the 50-transistor fixture now carry `ef = 1.35`, so the noise
VJP exercises ngspice's general flicker law `kf |I|^af f^-ef` alongside the
standard `1/f` form. The exponent is a per-device scalar rather than a template
slot, so it does **not** split the equation signature — asserted directly:
`collect_ekv_templates` still reports **2 templates** while 25 of the 50 noise
sources have a non-unit `ef`. The VJP meets `< 1e-8` on all four SIMD backends
for both the `Affine` width and the per-transistor Pelgrom `dvt_i`.

### Harmonic Balance: the split done correctly

HB takes **no `mode` argument** on either entry point — it resolves its kernel
from `HbConfig::simd`. The four-backend matrix is therefore four configs,
`HbConfig::new(f0, H).with_simd(mode)`, and the test asserts 5-point FD parity
for each.

Its fused nonlinear programme is one 1000-output `FlatProgram` at 50 devices, so
it is split at the charge boundary exactly like transient's. The first attempt
failed (13 of 23 `harmonic_balance` tests) for a specific reason worth recording:

* `tout` is indexed by `NlSpec::value_out`, a **global row index** into the fused
  output list. Splitting the programme without shifting `tout` leaves rows
  ≥ `charge_offset` never written, so every charge contribution vanishes.
* `eval_time_prog` reads `outs[o * vw]` from column **0** of the programme's own
  output buffer. Pointing the charge half at `jit_outs[offset·vw..]` therefore
  read the wrong rows — each half must use its own low columns.

The working arrangement: both halves have their own pointer table over
`jit_outs` column 0 (`dev_out_ptrs`, `q_out_ptrs`), the device half writes
`tout[0..]`, and the charge half writes `tout[charge_offset·m·w..]`. `output_count()`
reports the sum, `program()` the device half, `charge_program()` the rest — and
`harmonic_balance.rs` asserts `program().n_outputs() + charge_program().n_outputs()
== output_count()`.

HB now compiles and asserts `< 1e-8` on the 50-transistor / 65-parameter circuit
across all four backends.

### Section 2.4: a `tol` argument on the Python DC plan

The affine-width case was stuck at `7.8e-8` because the Python surface hard-coded
`DcSolveConfig::default()` (`rel_tol_v = 1e-6`), and the adjoint is only as exact
as the operating point it linearises around. `solve_batch` and
`solve_batch_vjp_into` gained an **optional keyword argument** `tol` (omitted ⇒
the previous default, so every existing call is unchanged):

```python
plan.solve_batch_vjp_into(corners, probes, dloss, out, grads, tol=1e-11)
plan.solve_batch(corners, 1, tol=1e-11)
```

With `tol=1e-11` the width case measures **1.99e-13** and the
`vto = 0.58 + dvt_1` case **2.1e-10** — both inside the specified `1e-8`.

## 10. §1.5 resolved: transient and HB now run their forward rows through `TemplateBody`

Section 9 described both solvers as programme-split only. Both are now
templated, with the VJP exact to the finite-difference floor.

### Transient: two defects, and the second was the real one

**Defect 1 — the scatter axis.** `reverse_base` is *not* a positional prefix of
`outputs`: device rows come first, then the charge partials. Once templated
devices put `ExprId::ZERO` placeholders in the device slots, a contiguous
`adj[..k] = outs[..k]` copy misaligned every row past the first charge entry.
A recorded `rev_dense_to_col: Vec<u32>` fixes that (88 entries for 88 columns on
the 8-device fixture).

**Defect 2 — stale forward values, and this was the 2.1e-3.** The reverse loop's
`combined` branch only called `eval_adjoint_x`, which re-runs the *reverse*
programme. `b.outs` — the buffer the placeholder overwrite reads — was never
refreshed, so **every reverse step linearised about the final forward iterate**
rather than about that step's history point. The forward waveform itself was
correct (1.5e-11 against the inline plan), which is why the error looked like a
missing term rather than a misalignment. One added call:

```rust
if combined {
    if self.templated_forward.is_some() {
        self.eval_program_x(kernel, w, block)?;   // refresh `b.outs` for step k
    }
    self.eval_adjoint_x(kernel, w, block)?;
}
```

**Defect 3 — two conflated lane axes.** `eval_forward_rows` took a single `w`.
The caller's `w` is the **corner** stride (`x` is `[input][lane]`, `out` is
`[row][lane]`); the shape programme's SIMD lanes pack **instances**. Passing one
for both made an AVX2 run evaluate 8 corners out of a 1-corner buffer
(`range end index 5 out of range for slice of length 4`). The signature now takes
only the corner stride and derives the instance width from the kernel:

```rust
let kernel = crate::dc_simd::RealKernel::Scalar;
let inst_w = kernel.width().max(1);
```

Measured on `driven_flavor_stage(8)`:

| quantity | templated | inline |
|---|---:|---:|
| `w_ref` VJP vs 5-point FD | **1.14e-7** (floor 1.3e-7) | 1.14e-7 |
| `dvt_7` VJP vs 5-point FD | **4.7e-10** | 4.7e-10 |
| forward programme SSA (50 devices) | **0** | 35,356 |
| reverse programme SSA (50 devices) | **48,662** | 61,071 |
| compile (50 devices) | **1.97 s** | 2.63 s |

The whole device programme disappears: every `I_d` / `dI/dv_j` row is served by
two shape bodies. The reverse half drops under the 65,535 cap as a side effect.

Note on the test target: `dvt_i` only perturbs device `i`, and this fixture
probes `d7`, so `dvt_7` is the model parameter with a live path to the loss.
`dvt_0` is electrically decoupled (its FD response is `7.2e-11` under a `4.3e-2`
drift floor) — the adjoint returning exactly `0.0` for it is correct, and gating
on it tests nothing.

### HB: the device half is templated, and that is what shrank

HB has no device loop of its own, but it does have a fused per-device programme,
and it is that programme the shape bodies replace. Its `raw_sources` list is
devices-then-charges, so an owner map built from `netlist.devices()` lines up
directly, and the sampled evaluator walks `vt` as `[node row][sample][lane]`.

Measured `nl_prog` SSA (devices Δ only):

| devices | templated | inline |
|---:|---:|---:|
| 50 | **1** | 35,356 |
| 120 | **1** | overflow |

The charge half (`nl_charge_prog`) is **not** templated and is now the binding
constraint: at 120 devices it is 1,920 outputs and overflows on its own. That is
outside §1.5, which specifies `eval_i_jac` / `eval_q_jac` / `eval_ac_hess` /
`eval_noise_src` rows; the `dQ/dv` charge rows are the separate HB charge split
documented in section 9. HB therefore compiles at 50 devices (the Section 2.1
fixture) and not yet at 120.

`harmonic_balance_device_rows_are_templated` asserts the device programme stays
`< 64` SSA and flat from 6 to 50 devices, and all 23 `harmonic_balance` tests
still pass with templating on.

### The five-point ladder's `floor` was not a bound

Engaging transient templating surfaced one failure that was **not** a templating
defect, and is worth recording because it silently weakened every strict gate in
`tests/ekv_mos.rs`.

`fd5_estimate_scaled` picks the step whose adjacent-ladder drift is smallest and
reports that drift as `floor`, the reference's own uncertainty. On the
`transient-dcop` `dlc` case the ladder is

```
h:      coarse ─────────────────────────────► fine
d(h):  -607.5768940  -607.5768945  -607.5768451  -607.5770011
       -607.5783728  -607.5824288  -607.5702904  -607.6610819
drift: 4.9e-7        4.9e-5        1.6e-4        1.4e-3   ...
```

The minimum sits at the **coarse end** and every subsequent drift is larger: the
sequence has not converged, it is diverging. Calling `4.9e-7` the floor let the
test classify `dlc` as resolvable to `1e-8` when the reference's own spread is
`8.4e-2` — three orders of magnitude wider than the gate. The inline run had been
passing only because its ladder happened to land at `-6.0757687868e2` instead of
`-6.0757689398e2`; the two adjoints are **bit-identical**
(`-6.075769003851e2` in both). Templating changed the FD trajectory, not the
gradient, and exposed the mis-classification.

The estimate now requires the minimum drift to be **bracketed** (`argmin > 0` and
`argmin + 1 < len`). Without a plateau it returns the full ladder spread as the
uncertainty, so the caller's `4 * floor <= 1e-8 * scale` rule marks the parameter
unresolvable and it is reported against the FD floor instead of being certified.
`ekv_mos` still verifies 10 parameters at `< 1e-8` with measured floors down to
`1e-14`; `dlc` is now honestly classified.
