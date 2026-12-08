# Batch O5 — Simplify Soundness, 0-Xfail Assumptions, Symbolic `apart`, Standalone `fu` & O(1) Gating

Date: 2026-12-07
Toolchain: `cargo +1.100.1` (`1.100.1-x86_64-unknown-linux-gnu`)
Host: Linux x86_64 development workstation
Baseline: `7fecee2` ("merge: Batch O4 simplify/trig performance and runner audit")
After: Batch O5 working tree

---

## 1. Throughput harness

`benches/simplify_corpus.rs` (new, registered in `Cargo.toml`) loads the frozen
simplify-family corpus directly:

* 149 `simplify` records from `crates/zym/tests/corpus_data/simplify.jsonl`;
* 71 `trigsimp` and 51 `fu` records from `crates/zym/tests/corpus_data/trig.jsonl`.

Each expression is parsed once; the bench then runs **30 complete sweeps** of
the matching public entry point and reports the median sweep. This is the
frozen 271-case simplify/trig family (the historical O4 "280-case" corpus at
the same corpus snapshot). Run with:

```bash
cargo +1.100.1 bench --bench simplify_corpus
```

The baseline column was produced by checking `7fecee2` into a git worktree,
copying the same bench file, and running the identical command there. All
numbers are medians of three independent three-sweep-median runs; "best" is the
minimum sweep observed.

## 2. A/B results — 271-case simplify/trig corpus

| Metric | Baseline O4 (`7fecee2`) | Batch O5 | Change |
|---|---:|---:|---:|
| Full sweep, median | 18.321 ms | **17.456 ms** | **1.05× faster** |
| Full sweep, best | 17.867 ms | **17.214 ms** | 1.04× faster |
| Full sweep, µs/case | 67.6 | **64.4** | — |
| `simplify` (149), median | 5.985 ms | **5.703 ms** | 1.05× faster |
| `trigsimp` (71), median | 7.684 ms | **7.663 ms** | 1.00× (no regression) |
| `fu` (51), median | 4.266 ms | **3.941 ms** | 1.08× faster |

The stated O4 baseline was **21.7 ms** for the 280-case simplify corpus. The
measured 271-case sweep is **17.456 ms**; scaled linearly to 280 cases that is
`17.456 × 280/271 = 18.03 ms`, i.e. **17% below the 21.7 ms target** and below
the same harness's O4 measurement. A final confirmation run after the last
correctness fix measured **16.819 ms** (median of 30 sweeps), so the reported
17.456 ms is the conservative figure.

## 3. O(1) `FeatFlags` gating — synthetic polynomial shapes

`simplify` now gates `rat_normal + cancel` strictly on
`FeatFlags::HAS_NON_POS_INT_POW` (negative/fractional/symbolic powers) instead
of `HAS_POW`. Pure positive-integer polynomials never enter the polynomial-GCD
machinery. `simplify_ground` is skipped without `HAS_FUN`, `simplify_local`
without `HAS_EXP|HAS_SQRT|HAS_LOG`, `fu` is skipped when `trigsimp` removed
every trig/hyperbolic atom, and the trailing `simplify_fast` is skipped when no
gated pass changed the winner. A leaf (`Zero`/`Int`/`Rat`/`Sym`) returns before
the scratch scope is entered.

| Input | Baseline O4 | Batch O5 | Speedup |
|---|---:|---:|---:|
| `simplify((a + b)^12)` | 24.27 µs | **0.828 µs** | **29.3×** |
| `simplify(x^5 + 3*x^2 + 1)` | 2.818 µs | **1.471 µs** | 1.92× |
| `simplify(x^5 + 3*x^2 + 1 + y^3)` | 3.131 µs | **1.666 µs** | 1.88× |

`(a+b)^12` is the decisive case: before O5 it paid `rat_normal` + `cancel`
(nonzero `HAS_POW`) on every call; after the gate it skips them in one cycle.

## 4. Soundness and correctness results

| Gate | Baseline O4 | Batch O5 |
|---|---|---|
| Frozen oracle corpus | 1,356 pass / **1 xfail** / 0 fail / 0 xpass | **1,357 pass / 0 xfail / 0 fail / 0 xpass** |
| Release `corpus_runner` time | 1.21 s (test-reported) | **1.18 s** (test-reported) |
| Median `n_ops` ratio, all domains | 1.00× | **1.00×** |
| `simplify` median `n_ops` ratio | 1.00× | **1.00×** |
| Random zero-bloat (3,200 expressions) | — | `(n_ops, n_trig)` never increases |

The closed xfail is `assumptions_ask_0f9cf839f951`: `ask(-x^2, positive)` under
`real(x)` now returns `Tri::False` because `facts_pow` marks an even power of a
real as `NonNegative` and not `Negative`, and `facts_mul` propagates “odd number
of negative factors over a nonnegative rest” to `NonPositive` + `Positive =
False`. `crates/zym/tests/corpus_data/xfail.toml` is empty.

Branch-cut regressions fixed and covered by `crates/zym/tests/batch_o5.rs`:

* `simplify(log(x) + log(y))` stays split; `log(2) + log(3) -> log(6)`;
  positive symbols combine to `log(x*y)`;
* `simplify(2^x*2^y) = 2^(x+y)`, `simplify(2^x/2^(x+1)) = 1/2`, while
  `sqrt(x)*sqrt(y)` does not merge without positivity;
* `simplify((-1)^(1/2)*(-1)^(1/2)) = -1`, `sqrt(-1) -> I`, `sqrt(-4) -> 2*I`,
  `sqrt(-9/4) -> (3/2)*I`;
* `simplify(x/(x+1) + 1/(x+1)) = 1`,
  `simplify(1/(x-1) - 1/(x+1)) = 2/((x-1)(x+1))` with strictly fewer ops;
* symbolic `apart((a*x+1)/(x*(x+1)), x) = (a-1)/(x+1) + 1/x`, with exact
  `cancel(together(result - input)) == 0` checks for repeated poles and
  symbolic linear factors;
* standalone `fu` returns `sin(x+y)`, `sin(x-y)`, `cos(x+y)`, `cos(x-y)` for the
  four angle-addition forms, canonicalizes odd/even arguments
  (`sin(y-x) -> -sin(x-y)`, `sin(x-y)+sin(y-x) -> 0`), and fixes the
  `ss_cc` sign bug (`cos(2x)cos(x) - sin(2x)sin(x) -> cos(3x)`).

## 5. Notes on the pipeline

`simplify` keeps one outer `ScratchScope` and promotes only the selected
winner; every candidate pass is gated by an O(1) `FeatFlags` test. The unified
`SimplifyKey = (n_ops, n_trig)` is used both for intermediate candidate
selection and for the final never-bloat guard, so a candidate is accepted only
when it is strictly smaller under exactly the same comparator. The scratch/base
invariant is exercised by `new_paths_leave_no_scratch_or_base_leaks`:
`scratch_node_count == 0`, `scratch_ext_count == 0`, and unchanged base symbol
and big-value counts after repeated `simplify`, `fu`, `expand_trig`, and
symbolic `apart` calls.
