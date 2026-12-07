# `zym-wasm` release packaging

`build-pkg.sh` produces four Node/browser packages from two feature profiles
and two target variants:

| profile | target | output | exports |
|---|---|---|---|
| `full` | baseline | `pkg/` | every export |
| `full` | `+simd128` | `pkg-simd/` | every export |
| `circuit-lite` | baseline | `pkg-lite/` | circuit/numeric surface, no Gröbner/calculus |
| `circuit-lite` | `+simd128` | `pkg-lite-simd/` | circuit/numeric surface, no Gröbner/calculus |

```bash
# requires: rustup target add wasm32-unknown-unknown
#           cargo install wasm-bindgen --version 0.2.130
#           Binaryen's wasm-opt on PATH (or WASM_OPT=/path/to/wasm-opt)
./crates/zym-wasm/build-pkg.sh                              # full, both targets
./crates/zym-wasm/build-pkg.sh --profile circuit-lite       # lite, both targets
./crates/zym-wasm/build-pkg.sh --profile circuit-lite --simd
./crates/zym-wasm/build-pkg.sh --profile full --simd --out /tmp/pkg
```

The first positional argument is still accepted as the output directory, so
existing `./build-pkg.sh /tmp/out` invocations keep working.

## Feature profiles

`crates/zym-wasm/Cargo.toml` defaults to `full`; `circuit-lite` is a plain
`--no-default-features` build.

| export group | `full` | `circuit-lite` |
|---|---:|---:|
| `parse` / `parseLatex` / printers | ✓ | ✓ |
| `simplify*` / `expand` / `cancel` / `together` / `factor` / `apart` | ✓ | ✓ |
| `diff` (derivatives live in `zym-rules`) | ✓ | ✓ |
| `solve`, `parallel` / `foldParallel` | ✓ | ✓ |
| `ZymNetlist.solveSymbolic` / `solveSymbolicGuarded` | ✓ | ✓ |
| `ZymContext.solveParametric` / `solveParametricGuarded` / `compileBatch` | ✓ | ✓ |
| `ZymMatrix` (`det`, `solve`, `rref`, `inv`, `charpoly`) + `ZymIntMatrix` | ✓ | ✓ |
| `bigFloat` / `evalfMp` (incl. `RootOf`) / `asRealImag` / `re` / `im` / `conjugate` | ✓ | ✓ |
| `ratNormal` / `cancelWithStatus` / `cancelExact` / `asNumerDenomFlat` | ✓ | ✓ |
| `rootOf` / `rootOfParts` / `rootApprox` / `polyCoeffs` / `factorList` | ✓ | ✓ |
| `rootsWithMultiplicity` / `xreplace` / `isZeroSymbolic` / `asRational` | ✓ | ✓ |
| `freshSymbol` / `toInfixCompact` | ✓ | ✓ |
| `compile` / `ZymCompiledProgram` / `ZymSweepSession` / Micro-JIT / `emitWgsl` | ✓ | ✓ |
| `groebner`, `solveSystem` | ✓ | **absent** |
| `series`, `limit`, `integrate`, `summation` | ✓ | **absent** |
| `seriesTerms` | ✓ | **absent** |

The gated symbols are not stubbed: they do not exist in the JS class or the
`.d.ts` of a `circuit-lite` build. `diff` remains because it is implemented in
`zym-rules`, not `zym-calculus`.

## Rust ↔ Python ↔ JavaScript naming

Every Wasm class is `Zym` + the exact Rust canonical name, so the three
languages line up 1:1 with no aliases in either direction:

| concept | Rust (`zym`) | Python | Wasm / JS |
|---|---|---|---|
| compiled programme | `CompiledProgram` (`zym_jit::CompiledProgram`) | `CompiledProgram` | `ZymCompiledProgram` |
| sparse AC plan | `SparseAcPlan` | `SparseAcPlan` | `ZymSparseAcPlan` |
| nonlinear DC plan | `NonlinearDcPlan` | `NonlinearDcPlan` | `ZymNonlinearDcPlan` |
| nonlinear transient plan | `NonlinearTransientPlan` | `NonlinearTransientPlan` | `ZymNonlinearTransientPlan` |
| harmonic balance plan | `HarmonicBalancePlan` | `HarmonicBalancePlan` | `ZymHbPlan` (Batch C9 name) / `ZymHarmonicBalancePlan` (canonical-name spelling) |
| pinned sweep session | `RealSweepSession` / `ComplexSweepSession` / `ComplexSoaSweepSession` | `SweepSession` | `ZymSweepSession` |
| assumption scope | `AssumptionGuard` / `Context::with_assumptions` | `AssumptionGuard` | `assumePositive` / `assumeReal` / `clearAssumptions` |

The Batch C9 specification names the Wasm class `ZymHbPlan`, so
`compileHbPlan` returns `ZymHbPlan`. `compileHarmonicBalancePlan` returns the
same class under the `Zym` + Rust-canonical-name spelling; both names are real
`wasm_bindgen` classes generated from one API macro in `src/circuit.rs`, so
they cannot drift apart.

Within `ZymIntMatrix` the JS exports are pure `camelCase` (`getText`,
`detText`, `hnfParts`, `snfParts`, `lllParts`) with no `snake_case` shims.
`ZymNetlist` also exposes `addCccs` / `addCcvs` alongside the Rust
`add_cccs` / `add_ccvs` and Python methods.

The cross-language entry points cover the whole symbolic surface in both the
`full` and `circuit-lite` bundles: `ZymNetlist.solveSymbolic`, `ZymNetlist.
solveSymbolicGuarded`, `ZymContext.solveParametric` / `solveParametricGuarded`
and `ZymContext.compileBatch` never touch `zym-groebner` or `zym-calculus`.

## Build pipeline

```text
cargo build --profile wasm-release --target wasm32-unknown-unknown
    [--no-default-features [--features full]]
  -> wasm-bindgen --target nodejs
  -> wasm-opt -O3 --strip-debug --enable-simd ...
```

`wasm-release` (root `Cargo.toml`) inherits `release` with `lto = "fat"`,
`codegen-units = 1`, `panic = "abort"` and `opt-level = 3`. It is deliberately
separate from `[profile.release]`: the native Rust/Python builds and
`#[should_panic]` tests keep unwinding, and the shared native optimisation
level is untouched. `panic = "abort"` is valid on `wasm32-unknown-unknown` and
removes unwinding metadata from the artifact.

Profile selection was measured on both feature profiles and both targets.
`opt-level = "s"` saved another ~11% but slowed `simplifyBatch` by 9–18% and
symbolic MNA (`solve`/`det` 6×6/7×7) by 14–31%, so it was rejected. A
per-package `opt-level = "s"` variant that kept the engine crates at 3 offered
no size gain over `wasm-release` and was dropped. `wasm-opt --converge` saved
3.0–3.4 KB but made the symbolic medians unstable (repeat runs moved
`simplifyBatch` by up to 20% and `solve` 7×7 by up to 38% without code changes),
so the shipped pipeline uses plain `-O3`; the final profile is within ±5% of
the release build on every measured workload.

## Artifact sizes (W3)

Measured with wasm-bindgen 0.2.130 and Binaryen 123; brotli quality 11,
lgwin 22.

| profile/target | raw wasm-bindgen | `wasm-opt` | gzip -9 | brotli q11 | JS glue | `.d.ts` |
|---|---:|---:|---:|---:|---:|---:|
| full baseline | 4,624,294 | 3,712,714 | 1,612,133 | 1,111,899 | 75,479 | 19,724 |
| full simd128 | 4,698,620 | 3,801,971 | 1,614,711 | 1,112,583 | 75,479 | 19,724 |
| circuit-lite baseline | 3,867,254 | **3,100,556** | **1,361,422** | **933,325** | 72,261 | 18,837 |
| circuit-lite simd128 | 3,938,836 | **3,184,008** | **1,360,789** | **932,381** | 72,261 | 18,837 |

`circuit-lite` removes ~16.3% of the raw artifact and ~16.1% of the brotli
size versus `full`. The remaining bundle is dominated by `malachite-nz`
(680 KB of data incl. its FFT tables + 759 KB of code), `zym-factor`,
`zym-rules`, `zym-core`, `zym-poly`, `zym-linalg` and `zym-syntax`; those are
required by the kept `factor` / `simplify` / `det` / `solve` surface.

## Why every release must run `wasm-opt`

Measured on the original 2026-12 baseline
(`docs/perf/wasm-baseline-2026-12.md`):

| artifact | bytes |
|---|---:|
| wasm-bindgen output (no `wasm-opt`) | 5,170,301 |
| `wasm-opt -O3 --strip-debug` | 4,045,220 |
| … of the difference: `name` custom section | 541,725 |
| … Data section before / after memory packing | 810,524 / 543,830 |

`--strip-debug` removes the `name` custom section and DWARF; memory packing
turns the ~44% zero bytes in malachite's FFT tables into zero-initialised
memory. `--converge` was measured separately: it recovers ~3 KB but changes
symbolic code layout enough to make `simplifyBatch`/MNA medians unstable, so it
is not used.

The wasm-bindgen version must stay in lockstep with the `=0.2.130` dependency
pin in `Cargo.toml`; a different CLI release changes the JS/Rust ABI.

## Micro-JIT

`ZymSweepSession` compiles `FlatProgram` to a runtime `.wasm` module for
`n_pts >= 64`. The emitted kernel tries `f64x2` first even in the `baseline`
artifact (the host JS engine, not the artifact's target feature, decides
whether SIMD is available) and falls back to the scalar kernel if
`WebAssembly.Module` rejects it. This keeps `0.70 ms` complex SoA / `0.052 ms`
real rational sweeps on both artifacts.

## Tests

```bash
# run every suite against either bundle
for t in tests/*.mjs; do
  ZYM_PKG=crates/zym-wasm/pkg node "$t"
  ZYM_PKG=crates/zym-wasm/pkg-lite node "$t"
done

# the suites, by domain
node crates/zym-wasm/tests/node_suite.mjs        # shared expression core
node crates/zym-wasm/tests/wasm_api.mjs          # exported surface
node crates/zym-wasm/tests/guarded.mjs           # guarded solves
node crates/zym-wasm/tests/circuit.mjs           # netlist + sparse AC
node crates/zym-wasm/tests/sag.mjs               # SAG / asymptotic
node crates/zym-wasm/tests/adjoint.mjs           # adjoint sensitivities
node crates/zym-wasm/tests/nonlinear_dc.mjs      # nonlinear DC
node crates/zym-wasm/tests/transient.mjs         # nonlinear transient
node crates/zym-wasm/tests/harmonic_balance.mjs  # harmonic balance + HB adjoint
node crates/zym-wasm/tests/adjoint_dc_transient.mjs # DC / transient adjoints
node crates/zym-wasm/tests/spice_and_nlcap.mjs   # SPICE decks, nonlinear capacitors
node crates/zym-wasm/tests/optimizations.mjs     # zero-copy layouts
node crates/zym-wasm/tests/micro_jit.mjs         # Micro-JIT kernels
node crates/zym-wasm/tests/circuit_lite.mjs      # circuit-lite gating
node crates/zym-wasm/tests/api_parity.mjs        # 3-way naming parity
```
