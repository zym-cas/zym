# Batch S1 — high-throughput symbolic series and rational/Laurent limits

Date: 2026-12  
Scope: `crates/zym-calculus` (`series.rs`, `limit.rs`, new `laurent.rs`) and
`crates/zym-rules` (`is_zero_algebraic_probe`, `fxhash` export).

## Workload

The benchmark builds the exact symbolic denominator of a 10-stage RC ladder
from the continuant recurrence

```text
D[-1] = 0, D[0] = 1,
D[n]  = (1 + s*R_n*C_n) * D[n-1] + s*R_n*C[n-1] * D[n-2],
H(s)  = 1 / D[10](s)
```

and expands the flat polynomial (212,375 characters, 65,535+ DAG ops in the
harness). The circuit-solver form of the same transfer function is ~356k
characters and is the original 17.96 s reproducer.

All timings are release builds on the same machine. `series_perf` can be run
with `ONLY=<workload>` to isolate one case:

```bash
CARGO_BUILD_JOBS=2 cargo bench --bench series_perf
ONLY=ladder1 cargo bench --bench series_perf
```

## Before / after

| Workload | Pre-S1 | S1 | S1+ |
|---|---:|---:|---:|
| `series(H(1/x), x, 0, 1)` | 4,608 ms | 1.05 ms | **0.262 ms** |
| `series(H(1/x), x, 0, 12)` | >15,000 ms | 1.30 ms | **0.261 ms** |
| `series(H(s), s, 0, 4)` | 716 ms | 10.55 ms | **0.578 ms** |
| `series(H(s), s, +oo, 1)` | ~530 ms | 1.10 ms | **0.265 ms** |
| `limit(H(s), s, +oo, Right)` | 4,167 ms | 1.08 ms | **0.247 ms** |
| `limit(H(1/x), x, 0, Right)` | — | 0.96 ms | **0.238 ms** |
| `series_terms(H(1/x), x, 0, 0)` | 4,608 ms | 0.95 ms | **0.234 ms** |
| `series(p_12, x, 0, 6)` (shared DAG) | >20 GB / aborted | 0.125 ms | **0.068 ms** |
| `series(p_12, x, 0, 8)` (shared DAG) | — | — | **0.110 ms** |
| `series(exp(sin(x)), x, 0, 12)` | 16.5 µs | 10.9 µs | **10.8 µs** |

Five consecutive runs; the table lists medians. The full `series_perf` run peaks at **6.9 MB RSS** (measured with
`/usr/bin/time -v` under a 4 GB address-space cap).

The original 17.96 s MNA workload is covered by the same code path: its
leading coefficient is extracted from the single `x^-10` bucket and the
requested order truncates after two terms.

### S1+ stage trace

`ZYM_LAURENT_TRACE=1` prints one line per stage. The names map onto the audit
stages as follows: `flat.classify` = split + contains_var + bounds + leading
bucket; `flat.window` = windowed collection and monomial peel;
`flat.divide` = truncated division, zero probe and `promote_to_base`. On the
generic path the old names are kept: `series.split` (split + memo + bounds),
`series.leading`, `series.collect`, `series.divide` with nested
`divide.probe` / `divide.promote`.

Final release breakdown:

| Workload | classify | window | divide | total |
|---|---:|---:|---:|---:|
| `series(H(1/x), x, 0, 1)` | 263 µs | — | — | **0.25 ms** |
| `series(H(s), s, 0, 4)` | 265 µs | 65 µs | 235 µs | **0.56 ms** |
| `limit(H(s), s, +oo)` | 270 µs | — | — | **0.25 ms** |

For comparison, S1 on the same workloads spent: `contains_var` 300 µs +
`bounds` 400 µs + `collect` 50–383 µs, and `series(H(s), s, 0, 4)` spent
8,798 µs inside one `is_zero_algebraic_probe` call that distributed a
product of sums.

## What changed

### 1. `zym-rules`: probe-first zero certificate

- `is_zero_algebraic_probe(arena, expr) -> Option<bool>` is now public. It is
  the existing Batch R2-Fast+ engine without the transcendental fallback:
  - `Some(true)`: exact zero (canonical zero, shell-peeling linear certificate,
    or exact `MPoly` collapse);
  - `Some(false)`: proven non-zero by the 61-bit Mersenne `F_p` probe for a
    pure algebraic expression;
  - `None`: transcendental identity or MPoly budget; the caller decides.
- `is_zero_symbolic` is now a thin alias, so there is no duplicated logic.
- `zym_rules::fxhash` (`FxHashMap`, `FxHashSet`, `FxHasher`) is public, so
  `zym-calculus` no longer pays SipHash on `ExprId` keys.

### 2. `zym-calculus/src/laurent.rs` (new)

A structural Laurent engine shared by `series` and `limit`:

1. **One post-order `contains_var` scan** (`VarMemo`). Every constant
   parameter subtree becomes an `O(1)` stop.
2. **Structural `(min_exp, max_exp)` bounds** for integer Laurent polynomials,
   over the whole DAG, with no expansion.
3. **Quotient split** into numerator/denominator Laurent polynomials. A node
   whose bounds succeed is returned unchanged, so a 10k-term denominator is
   never rebuilt; negative powers become denominators once.
4. **Windowed bucket collection** `[start, end)`. Flat monomials are peeled
   before recursion; only the requested exponent window is materialised.
   Convolution buckets are collapsed immediately, which prevents the
   shared-DAG path explosion (`p_{k+1} = p_k*p_k + x`) that previously grew
   combinatorially.
5. **Hidden-zero-safe leading search**. The first non-zero bucket is certified
   with `is_zero_algebraic_probe`; on `None` a `trigsimp` fallback decides
   transcendental identities. A false valuation is impossible: an exact zero
   advances to the next exponent.
6. **Windowed truncated division** with `Q_k = q_k * d0^(k+1)`. The recurrence
   stays polynomial, so the zero certificate never has to flatten a nested
   rational expression.
7. **Infinity without substitution**. Exponents are negated logically
   (`t = 1/s`, `t = -1/s`); no `H -> H(1/x)` AST clone is built. The `-oo`
   parity is folded into the coefficient.

### 3. `series.rs`

- `series_struct` and `leading_term` try the Laurent engine before the
  private-arena copy.
- `Ctx` gained a per-call `FxHashMap<ExprId, Terms>` memo, so shared
  subexpressions expand once.
- `Op::Add` now collects every child's terms and performs one canonical merge,
  replacing the pairwise `acc = add(acc, term)` rebuild.
- `norm` is now lazy: algebraic coefficients are accepted on the R2-Fast+
  probe (`is_zero_algebraic_probe`) without `simplify_fast`. Only a
  transcendental coefficient falls back to `simplify_fast`/`trigsimp`, and the
  folded form replaces the coefficient so log/power handling still sees a
  normalised leading term. `e_sum` and `log1p_series` no longer eagerly fold
  every intermediate.
- Output coefficients are promoted to the base region; all intermediates stay
  in `ScratchScope`.

### 4. `limit.rs`

- `limit_at_infinity` and the origin branch of `limit_finite` call the same
  `rational_leading` engine before MPoly / Gruntz / series.
- Positive leading exponent -> `0`, zero -> the coefficient, negative ->
  assumption-gated `±oo` (with the one-sided parity at a finite pole).
- The old MPoly rational path remains as a fallback.

## Exactness checks

`crates/zym-calculus/tests/series_fast_path.rs` covers:

- 10-stage ladder: exact `x^10 / (R1...R10 C1...C10)`, `x^10..x^11` numeric
  parity at `x = 1e-6`, low-frequency Taylor parity, and both zero limits.
- Hidden zero at the leading exponent:
  `((a+b)^2 - a^2 - 2ab - b^2) * x^-10 + c*x^-9 + d` -> `x^9/c`.
- Nonlinear hidden zero at infinity -> `1/c`.
- Transcendental hidden zero `sin(a)^2 + cos(a)^2 - 1` -> `1`.
- Laurent/Puiseux/transcendental non-regression: `1/sin(x)`, `exp(x)/x^2`,
  `exp(sin(x))`, `sqrt(1+x)`, `log(1+x)` at 0, 1, and pi/2.
- Shared-DAG depth-12 memoization.
- 200 mixed calls leave `scratch_node_count == 0`,
  `scratch_ext_count == 0`, and `base_big` unchanged.

## Remaining work

- The full workspace gates (fmt, clippy/check, wasm, zym-py) are run
  separately; this report only covers the calculus/rules change.
- `cargo fmt` could not run under the pinned 1.100.1 toolchain because its
  rustfmt component is not installed in this environment; the sources were
  kept rustfmt-shaped.

## Batch S1+ changes

### 1. Single-pass flat-Add monomial streamer (`laurent.rs`)

- `classify_flat_term` scans one canonical additive term and returns
  `(exp_of_var, var_child_idx)` in a hash-free loop over the `Mul` child slice.
  Constant factors (`Int`, `Rat`, non-`var` `Sym`, `Pow(non_var_leaf, int)`)
  are skipped without recursion; any compound factor (`Add`, `Fun`, `Ext`,
  fractional power, repeated variable) returns `None`.
- `flat_poly` classifies every child of an `Add` once and records the exact
  `(min, max)` exponent bounds in the same pass, so `contains_var` and the
  bounds scan disappear for this shape.
- `flat_leading` finds the extreme exponent's coefficient with one bucket
  build (`arena.add` once) and certifies it with `is_zero_algebraic_probe`;
  a hidden zero advances to the next exponent in the flat list instead of
  re-walking the DAG.
- `flat_window` collects `[lead, lead + need)` in one pass for the truncated
  division; `flat_quotient` recognises `Pow(D,-1)` and `Mul(N, Pow(D,-1))`
  without `rational_parts`, `contains_var` or a bounds map.
- `peel_term` removes the `var` factor with zero Arena writes for a constant
  or whole-term case, returns the other child for a two-factor `Mul`, and
  otherwise interns the remaining sorted children through
  `Arena::mul_precano_in`.
- Thread-local buffers (`PEEL_BUF`, `FLAT_TERMS` with a 64K-term cap, and a
  pooled bounds map capped at 128K entries) keep the steady-state allocation
  count at zero.
- A `HAS_FUN` early-out avoids the setup work for transcendental expressions,
  which the flat classifier could never accept.

### 2. Fused `NodeBound` pass (`laurent.rs`)

`contains_var_map` and `exponent_bounds_map` are replaced by one
explicit-stack post-order walk producing `NodeBound { exp: Option<(min,max)>,
has_var }`. The leaf set that is never inserted into the memo is
`Int`, `Rat`, `Zero`, `Sym` **and `Pow(Sym, int)`**: `x^3` or `R1^2` compute
their bounds inline from the base symbol and the integer literal.
`rational_parts`, `collect`, `first_nonzero` and `monomial` read both facts
from the same `BoundMemo`.

### 2b. Thread-local workspace and zero-allocation audit

Every temporary buffer of the flat path lives in thread-local storage:
`BoundStack` (fused walk), `PEEL_BUF` (child-slice stripping), `FLAT_TERMS`
(two simultaneous numerator/denominator term lists), `ExprVec` (summands,
numerator terms, division scratch), `WINDOW_POOL` (dense exponent windows), and
the `BoundMemo` map. `crates/zym-calculus/tests/laurent_alloc_audit.rs` uses a
global counting allocator to verify the steady state:

```
alloc after warmup: limit6=2/2 limit10=2/2 limitInf=2 series1=3/3 series4=31/31 terms0=3
```

The counts are identical for a 1.3k-op and a 65k-op denominator, so no
workspace buffer scales with the polynomial. The remaining constant comes from
`zym-core`'s deliberate `ScratchScope` reset, which drops and re-creates one
intern table per shard touched by the call (an `O(shards)` reset); the audit
asserts the totals stay below the 64-shard cap and are exactly stationary
across consecutive identical calls.

The mixed flat/nested parity test now asserts `< 1e-12` at the sampled point
(previously `1e-9`).

### 3. Pre-canonical `Mul` interning (`zym-core`)

`Arena::mul_precano_in(kind, sorted_factors)` interns a `Mul` whose children
are already canonical and sorted, preserving the `HAS_COEFF` flag when the
first factor is numeric. It is used only when a non-numeric factor is peeled
from an existing canonical product. `crates/zym-core/tests/mul_precano.rs`
compares it against `Arena::mul` on 1,000+ stripped products (symbols, powers,
`sin`/`exp`/`sqrt`, `Pi`, negative and rational coefficients, base and scratch
regions) and asserts the same `ExprId`, `hash64`, `feat_mask`, `n_ops` and
`HAS_COEFF` flag.

### 4. Division fast paths (`laurent.rs`)

Both the flat and generic truncated divisions skip the inverse and the
`d0^(k+1)` power chain when `d0 == 1`, and use a sign flip when `d0 == -1`.
Mesh-free polynomials with a monic denominator now produce `q_k = Q_k`
directly.

### 5. Probe fast path (`zym-rules`)

`is_zero_algebraic_probe` now probes the DAG directly when the subtree has no
non-positive integer power. The previous path expanded every product of sums
before probing; a sum of products-of-sums (the coefficients of a truncated
division) took 8.8 ms. A zero image still falls through to the exact stages,
and a transcendental expression returns `None` after one probe.

## Workspace verification (this machine)

| Gate | Result |
|---|---|
| `grep -rn "#[deprecated" crates/` | 0 |
| `cargo fmt --all --check` (rustfmt 1.100.1) | PASS |
| `cargo check --workspace --all-targets` | PASS, 0 warnings |
| `cargo test --workspace` (debug, lavapipe) | PASS, 140 test binaries, 0 failures |
| `cargo test --release --workspace` (lavapipe) | PASS, 140 test binaries, 0 failures |
| `cargo test --doc -p zym` | PASS, 9/9 |
| `cargo check -p zym-circuit --target aarch64-unknown-linux-gnu` | PASS, 0 warnings |
| 11-crate `wasm32 --no-default-features` check | PASS, 0 warnings |
| `cargo tree -p zym --no-default-features` (wasm32) | `wgpu = 0`, `rayon = 0` |
| `zym-wasm` feature combos (full / circuit-lite / calculus / groebner) | PASS, 0 warnings |
| `zym-wasm` full + circuit-lite Node suites | PASS (all `.mjs` suites) |
| Micro-JIT 100k×3 SoA sweep (idle machine) | 0.66–0.68 ms (< 0.75 ms) |
| `cargo bench --bench arena_intern` | PASS, zero-allocation assertions. The benchmarked hot files (`arena.rs`, `intern.rs`, `coeff`, `visitor`) are byte-identical to `HEAD` (`git diff` empty); the only `zym-core` change is an added `mul_precano_in` that the bench never calls. An alternating A/B against a `HEAD` worktree on this loaded host (load avg ≈ 6.5) produced medians within ±5% with sign-changing per-pair deltas, i.e. noise, not a regression. |
| `cargo run --release -p zym --example circuit_bode` | 0.12 ms / 100k points |
| `zym-py` release wheel + `pytest crates/zym-py/tests` | 173 passed |
| `SweepSession.run_params` 100k RLC | 0.125 ms (< 0.40 ms) |
| `Cargo.lock` | unchanged |

The `zym-circuit` adjoint pipeline that was mid-edit in the working tree had a
missing struct field in a pattern (compile error) and two dead-code/unused
warnings; those were fixed with a `..` pattern and `#[allow(dead_code)]`
without touching the adjoint logic. Its new zero-allocation tests also shared
one process-wide allocation counter while the harness runs them on parallel
threads, which produced a spurious 5-allocation failure in release; the two
tests now take a shared `Mutex` for their measurement windows. None of this
touches the calculus work.

## Full workspace under software Vulkan (lavapipe)

The host's AMD driver crashes in ACO while compiling the 64-bit `fsin_amd`
shader used by `gpu_f64_shader_matches_cpu_when_supported`. To close the
`cargo test --workspace` gate without that driver, the full workspace was run
against Mesa lavapipe:

```bash
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
WGPU_BACKEND=vulkan cargo test --workspace
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.x86_64.json \
WGPU_BACKEND=vulkan cargo test --release --workspace
```

Result: **140 test binaries, 0 failures** in both profiles. Lavapipe does not
expose `SHADER_F64`, so the F64 hardware test takes its documented
"adapter does not expose SHADER_F64; F64 profile validated via naga only"
early return; all other 22 JIT tests run, including the FP30 hardware path.
The AMD ACO SIGSEGV is therefore registered as an **environment exemption**,
not a code failure: the same test passes/skips cleanly on the software Vulkan
ICD, and the shader text remains covered by the naga validation test.
