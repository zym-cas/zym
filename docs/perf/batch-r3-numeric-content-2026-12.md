# Batch R3 — exact numeric-content cancellation in `cancel` / `rat_normal`

Date: 2026-12
Scope: `crates/zym-core/src/coeff/mod.rs` (`Coeff8::content_gcd`,
`Coeff8::recip`, `gcd_u64`), `crates/zym-poly/src/mpoly.rs`
(`MPoly::int_content_and_clear_denoms`, constant-term `to_dag` fix), wiring in
`crates/zym-rules/src/algebra.rs` (new `cancel_numeric_content_dag`,
`scale_pair_content`, `cancel_numeric_content` and the hidden-content retry),
`crates/zym-rules/src/trig/trigsimp.rs` (`simplify` gates), benchmarks in
`benches/rational_perf.rs`, tests in
`crates/zym-rules/tests/cancel_content.rs` and
`crates/zym-rules/tests/cancel_content_zero_alloc.rs`.

## 1. Why

`cancel` and `rat_normal` only ever removed a **symbolic** common factor. The
numeric content was left untouched, so the two sides of an otherwise reduced
fraction kept their common integer or rational factor:

| input | before | after |
|---|---|---|
| `(6x + 9)/(3y + 6)` | `(6x + 9)/(3y + 6)` | `(2x + 3)/(y + 2)` |
| `(4x^2 - 4)/(6x - 6)` | `(4x + 4)/6` | `(2x + 2)/3` |
| `(12x + 18)/6` (`simplify`) | `(12x + 18)/6` | `2x + 3` |
| `((x+2)^2 - (x-2)^2)/(16y + 8)` | `8x/(16y + 8)` | `x/(2y + 1)` |
| `(x/2 + y/4)/(z/2)` | `(x + y/2)/z` | `(2x + y)/(2z)` |
| `(2sin(x) + 4cos(x))/(6sin(x) + 2)` | unchanged | `(sin(x) + 2cos(x))/(3sin(x) + 1)` |
| `(6(a+b+c+d+e)^12)/(9fgh)` (`cancel`) | expanded, 13 679 ops | `2(a+b+c+d+e)^12/(3fgh)`, 12 ops |
| `((3·2^80)x + 6·2^80)/((9·2^80)y + 3·2^80)` | unchanged | `(x + 2)/(3y + 1)` |
| `(-2x - 2)/(-2y - 2)` | `(-2x - 2)/(-2y - 2)` | `(x + 1)/(y + 1)` |

The polynomial GCD is **primitive by design**: `zym_factor::gcd` returns
`primitive_positive(·)` (content stripped, leading coefficient positive) because
Brown/Zippel interpolation and the factorization kernels depend on primitive
inputs. The content therefore cannot come out of the GCD call — it has to be a
separate, cheap stage, and the GCD must keep its contract untouched.

## 2. Design

Two layers, both exact, with an early exit that keeps a coprime pair free:

| Layer | Runs on | Work | Allocation |
|---|---|---|---|
| 1 | `(num, den)` DAG, before any `MPoly` work | top-level coefficient fold: `u64` Stein GCD with `g == 1` abort, `Coeff8` rational GCD only when a `SmallRat`/big coefficient appears; one combined scaling pass (content + denominator sign) | **0** on the coprime path |
| 2 | exact `MPoly` cofactors after the symbolic division | `MPoly::int_content_and_clear_denoms` per side (binary GCD, `g == 1` abort) + one `O(ℓ)` in-place coefficient scaling | scratch only |

**Layer 1** (`cancel_numeric_content_dag`) reads a term's coefficient in `O(1)`:
canonical `Mul` keeps the numeric factor strictly at `children[0]` behind
`NodeFlags::HAS_COEFF`, and every other head (`Sym`, `Fun`, `Pow`, `Ext`, a
coefficient-free product) contributes `1` after a single op check. It never
expands, so `(6(a+b+c+d+e)^12)/(9fgh)` is decided by the two `Mul` coefficients
alone, and the transcendental `(2sin + 4cos)/(6sin + 2)` is decided term-wise.
The pair is scanned on the side with fewer terms first, and the scan aborts the
instant the running content reaches one.

Two subtleties decide the design:

* a **unit is not the minimum over Q** — `gcd(1, 1/2) = 1/2` — so the
  `g == 1` early exit is only taken when neither side carries a rational
  coefficient (`HAS_RAT == 0`), which is what makes `1` minimal. The rational
  path folds `Coeff8::content_gcd` (`gcd(n₁,n₂)/lcm(d₁,d₂)`) over both sides:
  `x + y/2` has content `1/2`, so it scales by `2`.
* a product's **top-level coefficient is not its content**: `2*(x/2 + y/4)` has
  leading coefficient `2` but content `1`, because the rational coefficients sit
  inside the sum. Such a side must not settle for the read-only probe's coprime
  verdict; the pair falls through to the (bounded) exact stages instead.

Coefficient arithmetic runs in the **scratch** `BigArena` and the nodes are
interned with `Arena::intern_int`, which rebases and content-dedupes: a pass
over a base-region pair therefore never appends a temporary `BigVal` to
`base_big`. A pair whose two sides were assembled from single factors keeps the
children's own region; if the sides disagree the pass declines (their big
coefficients would live in different arenas) and the scalar stages handle it.

**Sign normalisation** rides along in the same scaling pass: when the
denominator's leading coefficient is negative (`is_negative_leading`, the
verdict `cancel_difference_of_squares` already uses) the scale is negated, so
`(-2x-2)/(-2y-2)` becomes `(x+1)/(y+1)` at no extra traversal. A pair that
needs no scaling is left alone — a sign-only rewrite would wrap canonical terms
for no gain, and the polynomial stage already normalises the sign.

**Layer 2** (`scale_pair_content`) runs on the exact cofactors. The symbolic
division path divides only when the GCD is non-constant; with a unit GCD the
expanded pair is used directly, which is exactly the "content behind an
expansion" case (`((x+1)^2 + (x-1)^2)/(4x^2+4)` → `1/2`). A pair with nothing to
scale keeps the caller's own (possibly unexpanded) DAG — zero `to_dag` rebuilds.

**No-expansion guard.** A single-term numerator whose expansion cannot fit the
polynomial term budget (`CANCEL_MAX_TERMS = 400` monomials, estimated by
`expansion_terms_bounded` with `C(ⁿ⁺ᵏ⁻¹,ᵏ)` for powers) cannot reach the
polynomial GCD anyway, so `cancel` now returns the content-reduced fraction
instead of materialising it: `(6(a+b+c+d+e)^12)/(9fgh)` goes from 13 679 ops
back to 12. Multi-term numerators keep the expansion, which is what collapses a
hidden zero (`(A - B)/c`), so the hidden-zero engine is untouched.

**`simplify`** (the min-ops chooser in `trig/trigsimp.rs`) had two gaps:

* a rational coefficient with no power node (`(12x+18)/6` is
  `Mul[1/6, Add[…]]`, so `HAS_NON_POS_INT_POW` is clear) skipped
  `cancel`/`rat_normal` entirely — the gate now also accepts `HAS_RAT`;
* a transcendental quotient never becomes a polynomial, so the exact stages are
  skipped — the new `cancel_numeric_content` entry point runs the Layer-1 pass
  alone, which is a structural scan with no GCD and no expansion.

## 3. Benchmarks

`benches/rational_perf.rs -- r2`, release, `auto_iters` targeting ~0.15 s
(environment: this container, rustc 1.100.1).

| Workload | Before (spread of 3–5 runs) | After (spread of 5 runs) |
|---|---|---|
| flat rational `(a*x^2+b*x+c)/d` | 0.482 – 0.571 µs | 0.477 – 0.490 µs |
| medium `((a+b+c)^3*(d+e))/(f*g)` | 1.908 – 2.142 µs | 1.921 – 2.036 µs |
| large `((a+b+c+d+e)^12)/(f*g*h)` | 0.689 – 0.740 µs | 0.719 – 0.744 µs |
| `(6(a+b+c+d+e)^12)/(9fgh)` (new row) | — | **3.96 – 4.07 µs** `rat_normal`, **3.31 – 3.46 µs** `cancel`, both **12 ops** |

The three coprime ranges overlap before and after: the Layer-1 pass is a single
`feat_mask` read, one `term_count` and one `u64` GCD on the smaller side (the
flat case exits on the denominator's coefficient `1`, the medium and large cases
on the numerator's `1`). An interleaved A/B over the same binary (5 alternating
runs, content pass disabled through a temporary `env` toggle) measured
`flat 0.479/0.490/0.477/0.490/0.486 µs` enabled against
`0.492/0.543/0.558/0.494/0.479 µs` disabled, and `medium 1.921 – 2.036 µs`
against `1.984 – 2.875 µs`. The earlier corpus-sweep ablation (min 17.782 ms
ablated versus min 17.665 ms enabled) points the same way: the pass is below the
noise floor.

`benches/simplify_corpus.rs` (271 cases, 30-round median):

| Run | median | min |
|---|---:|---:|
| R2/O5 baseline (before) | 17.543 ms | 17.405 ms |
| R3 run 1 | 17.624 ms | 17.489 ms |
| R3 run 2 | 18.215 ms | 17.479 ms |
| R3 run 3 | 18.477 ms | 17.724 ms |
| R3 final (after the last review pass) | **17.312 ms** | **17.198 ms** |

The bounds overlap the baseline and the final run is below it; the corpus does
not regress. The spread is machine load — the same binary re-measured minutes
apart moves by ±0.9 ms, which is larger than any effect the pass can have.

## 4. Correctness

`crates/zym-rules/tests/cancel_content.rs` (9 tests) checks every case from the
task through `cancel`, `rat_normal` **and** `simplify`:

* flat integer content: `(6x+9)/(3y+6)`, `(4x^2-4)/(6x-6)`,
  `(12x+18)/6`, `(6x^2+12x+6)/(3x+3)`;
* content behind an expansion: `((x+1)^2+(x-1)^2)/(4x^2+4) = 1/2`,
  `((x+2)^2-(x-2)^2)/(16y+8) = x/(2y+1)`;
* rational coefficients: `(x/2+1/2)/(x/3+1/3) = 3/2`, `(x/2+y/4)/(z/2)`;
* transcendental: `(2sin(x)+4cos(x))/(6sin(x)+2)`;
* unexpanded power: `(6(a+b+c+d+e)^12)/(9fgh)` plus a `< 32 ops` assertion that
  proves the power was not expanded;
* big coefficients beyond `2^62`: `((3·2^80)x + 6·2^80)/((9·2^80)y + 3·2^80)`;
* negative denominators: `(-2x-2)/(-2y-2)` and `x/(-2)`;
* coprime pairs are returned structurally unchanged (no scale-by-one rewrap);
* 200 mixed calls leave `scratch_node_count == 0`, `scratch_ext_count == 0`,
  `base_big.len()` and the symbol table unchanged.

`crates/zym-rules/tests/cancel_content_zero_alloc.rs` (own binary, counting
`GlobalAlloc`) pins the allocation contract:

* the content pass allocates **0** times per call on the flat, medium, large
  and transcendental coprime pairs, and returns them unchanged;
* the whole pipelines stay within measured budgets (flat: 1 alloc for `cancel`,
  6 for `rat_normal`; large: 20 / 9) so a content pass that starts allocating or
  that runs before the coprime early exit shows up as a budget breach.

## 5. Gates

Every gate below was run on this tree.

| gate | result |
|---|---|
| `grep -rn "#\[deprecated" crates/` | **0** |
| `cargo +1.100.1 fmt --all -- --check` | clean |
| `cargo +1.100.1 check --workspace --all-targets` | **0 warnings** |
| `cargo +1.100.1 test --workspace` (debug) | 157 test binaries, 0 failures |
| `cargo +1.100.1 test --workspace --release` | 157 test binaries, 0 failures |
| `cargo +1.100.1 test --doc -p zym` | 9/9 |
| frozen oracle corpus (`corpus_runner`) | **1 357 pass / 0 xfail / 0 fail / 0 disputed** |
| 11-crate wasm32 `--no-default-features` (`zym-core`, `zym-poly`, `zym-factor`, `zym-linalg`, `zym-jit`, `zym-rules`, `zym-calculus`, `zym-groebner`, `zym-syntax`, `zym-circuit`, `zym`) | **0 warnings** |
| `cargo tree --target wasm32-unknown-unknown -p zym --no-default-features \| grep -c wgpu` | **0** |
| same tree, `grep -c rayon` | **0** |
| `zym-wasm` 4 combos (lite / full × scalar / `+simd128`) | **0 warnings** |
| `zym-wasm` `circuit-lite` tree, `grep -cE "zym-groebner\|zym-calculus"` | **0** |
| `cargo +1.100.1 bench --bench arena_intern` | the three `*_zero_alloc` cases assert 0 allocations and pass |
| `size_of::<Node8>() == 8`, `<ExtNode>() == 16`, `<NodeMeta>() == 16`, `<Instr8>() == 8` | unchanged compile-time asserts |
| `git diff Cargo.lock` | empty |
