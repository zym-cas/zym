# Zym Offline Multi-Oracle Corpus — Harvest Report

Harvest date: 2026-12-05 at HEAD `531a5b1`. Post-merge verification: 2026-12-07 at origin/main `1e2d4d0`.
Frozen corpus: `crates/zym/tests/corpus_data/*.jsonl` (16 files, 1,302 records).
Runner: `crates/zym/tests/corpus_runner.rs`. Harvest statistics:
`benchmarks/compare/oracle_harvest/stats.json`.

**Post-report update (2026-12-07).** `cases/extra_cases.py` now contributes 55
curated cases, validated by SymPy alone, and the frozen corpus contains 1,357
records. All counts, source-tag totals and per-domain tables below describe the
2026-12-05 harvest unless explicitly marked otherwise.

> **Batch O5 update (2026-12-07).** The frozen corpus now passes **1,357 /
> 1,357** with **0 xfail, 0 xpass, 0 fail, 0 disputed** in **1.18 s** (release
> `corpus_runner`, test-reported time, `~0.87 ms` per case). The last entry in
> `crates/zym/tests/corpus_data/xfail.toml` — `ask(-x^2, positive)` under
> `real(x)` — was fixed by the assumptions engine and the file is now empty.
> The median `n_ops` ratio is **1.00×** in every ratio-bearing domain,
> including `simplify` (was 2.33×) and `trig` (was 1.25×). Section §5 and §6
> below are the historical 1,302-case harvest unless marked as the Batch O5
> result.

Number provenance:

* corpus composition, consensus, probe counts, oracle statuses in the frozen
  data and all xfail groupings were recomputed from the 16 JSONL files and
  `xfail.toml` (scripts kept outside the repo, under `/tmp/harvest_report/`);
* harvest-wide oracle invocations are read from `stats.json`;
* standalone results and runtimes are the output of the commands listed in
  §8, executed in this ask;
* the extra integration, gate and audit notes supplied with the task are used
  only where explicitly attributed.

> **Post-merge update (2026-12-07).** After merging `origin/main` at
> `1e2d4d0`, the frozen corpus was re-run: totals are unchanged at **1,220 pass
> / 82 xfail / 0 xpass / 0 fail / 0 disputed**, with `solve` 73/36 and `limit`
> 50/10. One xfail was promoted (`solve_solve_278bea4a55da`), one inert-limit
> case became xfail (`limit_limit_8e1f751e4614`), and one former timeout was
> reclassified as `unsupported_op` (`integrate_definite_integrate_2c37c865f57c`).
> The updated reason totals are **22 `bug` / 59 `unsupported_op` / 1 `timeout`
> / 0 `branch_cut`**.

---

## 1. Executive summary

The frozen corpus holds **1,302 cases** over **16 domains**, **27 ops** and
**six verify modes**. 1,223 cases are `tier="core"` and 79 are
`tier="frontier"`. Consensus over the frozen records is **1,175 agreed
(90.25%)**, **127 single-oracle (9.75%)** and **0 disputed**. The harvest
selected 1,312 raw cases; the 10 absent from the frozen data are 7 raw
disputed cases plus 3 skipped cases (`1,302 + 7 + 3 = 1,312`, matching
`stats.json`). The top-level `skippedOutOfScope` field is 0; the 3 are
per-domain skips (`solve` 2, `assumptions` 1) under the
`domains[].skipped` definition, not scope rejects (`README.md:586-594`).

| Headline metric | Value | Source |
|---|---:|---|
| Frozen cases | 1,302 | 16 JSONL files, recount in this ask |
| Raw cases selected | 1,312 | `stats.json:2` |
| Raw disputed / skipped / not frozen | 7 / 3 / 10 | `stats.json` domain rows; `1,312 − 1,302` |
| Frozen agreed / single-oracle / disputed | 1,175 / 127 / 0 | JSONL recount |
| Core / frontier | 1,223 / 79 | JSONL recount |
| Standalone pass | **1,220** | release `corpus_runner` run |
| Standalone xfail / xpass / fail / disputed | **82 / 0 / 0 / 0** | release `corpus_runner` run |
| Standalone pass rate | **93.70%** | 1,220 / 1,302 |
| Release runtime / throughput | **22.83 s / 57.0 cases·s⁻¹** | first full release run |
| Debug runtime | 48.55 s | debug `corpus_runner` rerun |

**Top gaps** (all 82 expected failures are unresolved Zym gaps; see §6):

1. **solve — 36 of 109 cases (33.03%)**, all tagged `unsupported_op`:
   algebraic, transcendental and parametric equations return an empty or
   partial solution set.
2. **sum — 16 of 41 cases (39.02%)**: 9 `unsupported_op` (inert `sum`) and
   7 `bug` (NaN or non-finite probe values on telescoping/geometric sums).
3. **integrate — 9 of 75 cases (12.00%)**: 7 `unsupported_op`, 1 `timeout`
   at the 10 s per-case budget, 1 wrong definite value.
4. **limit — 10 of 60 cases (16.67%)**: 7 `unsupported_op` inert limits and
   3 wrong limits.
5. **trig — 6 of 120 cases (5.00%)**, all `bug`: sign or factor errors in
   `fu`/`trigsimp`.
6. Remaining: series 2, simplify 2 and poly 1, all `bug`.

---

## 2. Method

### 2.1 Extraction sources and provenance

The harvester is offline. Expression strings come from three sources:
SymPy 1.14.0's BSD-3-Clause test modules (installed package, or a checked-out
source tree at HEAD `89ca05a`), SymEngine 0.15.0's MIT test suite, and
hand-written cases under `cases/` whose provenance is the original
`curated:` suite. `extract_sympy.py` reads only expression strings from its
selected SymPy root; it never opens a FLINT/GiAC/GiNaC/msolve tree
(`README.md:38-41`). The post-report additions in `cases/extra_cases.py` are
curated by hand and use SymPy as their only oracle.

Every case carries a `suite:module[#test]` provenance tag validated against
`common.PROVENANCE_LICENSES` (`README.md:47-67`). The frozen corpus contains
**926 distinct source tags** (759 `curated`, 162 `sympy`, 5 `symengine`);
weighting by cases gives 765 `curated` (58.76%), 518 `sympy` (39.78%) and 19
`symengine` (1.46%). The supplied corpus audit reports that all 926 tags
resolve under the documented installed-SymPy, source-SymPy, SymEngine and
curated roots with 0 unresolved; I independently recounted the 926 distinct
tags but did not re-run the resolution check.

### 2.2 Oracle matrix

Seven oracles are scheduled; two more are unavailable by licence or build.
`ORACLE_OPS` in `oracle_adapters.py` is the applicability table; an oracle is
invoked only for an op listed there (`README.md:435-438`,
`oracle_env.md:72-116`).

| Oracle | Version | Transport | Ops scheduled | Status |
|---|---|---|---:|---|
| SymPy | 1.14.0 | persistent worker subprocess | 27 | primary oracle, full coverage |
| GiAC | 2.1.0 (`icas`) | one subprocess per case | 26 (all except `ask`) | second full-coverage oracle |
| python-flint | 0.9.0 | persistent worker | 13 | structured polynomial/matrix only |
| ginacsympy (GiNaC) | 1.0.7 | persistent worker | 12 | narrow; no `integrate`/`limit`/`solve` |
| SymEngine | 0.15.0 | persistent worker | 6 | narrow |
| msolve | 0.11.0 | binary subprocess | 1 (`groebner`) | grevlex only |
| SimpliPy | 0.15.0-dev.2 | persistent worker | 1 (`simplify`) | partial witness |
| Alkahest | 3.14.0 | — | — | **unavailable**: offline build fails (`cudarc`) |

`README.md:460-503` documents the per-engine quirks (GiAC `csolve` for
non-real roots, FLINT's rational-only `roots`, SymEngine's lack of an
infinite series point, msolve's grevlex-only input, SimpliPy's learned AC
rewrite); the GiNaC adapter's function table has no `atan`/`asin` entries
(`oracle_adapters.py:820-833`). These are coverage limits, not mathematical
disagreements.

### 2.3 Consensus and verify modes

All applicable oracles are normalised per verify mode and compared
mathematically. The six modes and their frozen counts are:

| Verify mode | Cases | Comparison rule |
|---|---:|---|
| `exact_canonical` | 460 | pairwise `expand(a−b)==0`, bounded `simplify`, then deterministic high-precision probes; vectors element-wise; `ask` values string-equal |
| `equiv_with_probes` | 423 | structural/expanded zero, bounded symbolic simplify, then at least 3 finite high-precision points in the upper half-plane |
| `multiset_up_to_unit` | 214 | product `unit · ∏ f^m`; `roots` root/multiplicity plus leading unit; `solve` solution-set matching |
| `mp_numeric` | 83 | sorted complex values at relative tolerance `1e-9`; expected values independently recomputed at 40 dps |
| `reduced_groebner` | 73 | monic-normalise every basis element, then set equality under pairwise equivalence |
| `antiderivative_with_probes` | 49 | both candidates must differentiate to the integrand, then agree up to a constant |

(Counts from the 16 JSONL files; rule text from `README.md:338-367`.)

Labels are `agreed` (≥2 ok oracles in one equivalence cluster),
`single_oracle` (exactly one ok oracle), `disputed` (≥2 ok oracles in
different clusters) and internal `no_oracle` (`README.md:352-363`). For an
agreed case, SymPy is the arbiter when it is in the winning cluster;
otherwise the first oracle in `ORACLE_ORDER` supplies the expected payload.
`mp_numeric` expected values are recomputed by `mpmath.polyroots` or
`mpmath.quad` at 40 dps and every ok oracle is checked against them at
`rtol=1e-9`. Expected `solve`/`roots` values are substituted back into the
input at the stored probe parameters; a failing root skips the case rather
than freezing a false golden value (`README.md:368-394`). Units are
normalised before consensus: `roots` pins the input's leading coefficient,
`gcd` is compared up to a nonzero constant and sign-canonicalised
(`README.md:383-391`).

### 2.4 Probe generation

Probe counts are deterministic in the implementation:
`5 + int(sha256_hex(case_id + ":probes")[:8], 16) % 4`, giving 5–8 points
(`common.py:1483-1484`). `README.md:401` prints the same rule without the
`":probes"` suffix; the implementation is authoritative. I ran the count
check in this ask: the implementation formula reproduces all **891**
probe-bearing records, while the suffix-free form matches only 219 of 891.
Points are SHA-256-derived rationals converted to doubles, with
`re ∈ [−1.5, 1.5]` and `im ∈ [0.25, 0.75]`; the positive imaginary part
keeps principal `log`/`sqrt`/`atan` branches off their cuts
(`README.md:399-417`).
A point is rejected if any candidate is non-finite, exceeds magnitude
`1e40`, or fails the antiderivative continuity/central-difference check at
`eps = 2⁻¹⁸`. Every ok oracle in the winning cluster is evaluated at the
same point and must match `value_mp` to relative `1e-30`; fewer than five
surviving points skips the case. Values are computed with `mpmath` at 40 dps
via exact symbolic evaluation (SymPy `lambdify(..., modules="mpmath")`), never
from an oracle's low-precision output.

In the frozen corpus, **891 cases carry probes** (5: 213, 6: 201, 7: 243,
8: 234) and **411 carry none**. Probe-free cases are the documented classes:
`groebner`, `ask`, `nroots`, `definite_integrate`, matrix ops, constant
results with no input symbols, and non-finite constants (`README.md:221-231`).

### 2.5 Licence guardrails

Permissively licensed suites (SymPy BSD-3-Clause, SymEngine MIT, SimpliPy
MIT) may contribute expression strings and provenance; Alkahest is Apache-2.0
but unavailable offline and contributes no case. GPL/LGPL engines (FLINT,
GiAC, GiNaC, msolve) are used strictly as black boxes over mathematical
values; no test source, implementation source or copied output file from those
projects is part of the corpus (`README.md:9-41`). The post-report curated
cases are original work and carry only SymPy oracle records. Alkahest remains
unavailable because its offline build fails
(`oracle_env.md:41-44`, `:57-58`).

### 2.6 Runner-side integrity and xfail accounting

The runner enforces the frozen dataset before executing an op:

* **Manifest and count.** Exactly the 16 named files and 1,302 records must
  load; a missing file or truncated corpus is a hard error
  (`corpus_runner.rs:60-84`, `:1076`, `:1111`).
* **Expected-payload preflight.** Every non-disputed case runs
  `validate_expected_payload` **before** the op and outside xfail accounting
  (`corpus_runner.rs:2632-2732`, call site `:3385-3400`). It enforces the
  per-mode payload shape, parses every expected expression and `mp_numeric`
  value, rejects non-string units, pins `gcd`/`solve` to `unit="1"`, and
  reconstructs `factor`/`factor_list`/`roots` payloads against the input.
  A failure is a hard gate failure and can never be excused by an xfail. The
  supplied integration summary reports unit tests covering wrong
  roots/factor_list/factor/gcd/solve units, a JSON-number unit, and a
  malformed payload under `should_panic`
  (`corpus_runner.rs:3874-3918`).
* **Exact scalar factor unit.** The scalar `factor` branch compares the
  reconstructed `unit · ∏ f^m` to the input exactly; a wrong unit or sign
  flip fails (`corpus_runner.rs:2184-2190`; test
  `factor_pins_the_global_unit` at `:3676-3690`).
* **Failure-reason classification.** `observed_failure_reason` parses and
  cancels the input, attempts rational `MPoly` extraction, and tags a
  solve/roots failure `bug` when the input is in the supported
  rational-polynomial class, otherwise `unsupported_op`
  (`corpus_runner.rs:3276-3319`). The supplied integration summary reports
  the 36 solve/roots entries retagged under this policy, giving the frozen
  totals 59 `unsupported_op`, 22 `bug`, 1 `timeout`, 0 `branch_cut`.
  A declared reason that does not match the observed failure is a hard
  failure, with one documented profile-split exception for
  `integrate_definite_integrate_8100039290ff` (release timeout, debug inert
  integral; `corpus_runner.rs:3329-3343`).
* **RootOf probing.** `RootOf` nodes are replaced by `root_approx` before
  probe comparison (`corpus_runner.rs:2351-2375`); the former false xfail
  `solve_roots_181643e8c067` is no longer listed and passes.
* **No filter, direct Gröbner comparison.** `ZYM_CORPUS_FILTER` is absent
  from the runner (grep in this ask), so every run executes the full 1,302
  cases. `reduced_groebner` compares the frozen monic reduced basis directly
  against Zym's basis and normalises only the one deliberately non-monic unit
  fixture (`corpus_runner.rs:2886-2935`).
* **No external oracle.** The runner spawns no process and imports no
  SymPy/FLINT/GiAC code; the standalone proof checks this statically and by
  running under `env -i` (`prove_standalone.sh:1-30`).

Disputed cases are skipped by definition and are never written to
`corpus_data`; the logging/skip branch is exercised by the synthetic unit
test `disputed_case_is_logged_and_skipped`
(`corpus_runner.rs:3376-3381`, `:3934-3944`; `README.md:177`).

---

## 3. Corpus composition

### 3.1 By domain

| Domain | Frozen | Share | Core | Frontier | Agreed | Single-oracle | Probe-bearing |
|---|---:|---:|---:|---:|---:|---:|---:|
| poly | 129 | 9.91% | 120 | 9 | 121 | 8 | 100 |
| factor | 60 | 4.61% | 55 | 5 | 60 | 0 | 60 |
| gcd | 45 | 3.46% | 44 | 1 | 45 | 0 | 45 |
| resultant | 45 | 3.46% | 42 | 3 | 45 | 0 | 45 |
| linalg | 115 | 8.83% | 109 | 6 | 115 | 0 | 11 |
| simplify | 146 | 11.21% | 140 | 6 | 146 | 0 | 129 |
| trig | 120 | 9.22% | 109 | 11 | 116 | 4 | 108 |
| diff | 72 | 5.53% | 69 | 3 | 72 | 0 | 72 |
| series | 67 | 5.15% | 66 | 1 | 60 | 7 | 67 |
| limit | 60 | 4.61% | 52 | 8 | 55 | 5 | 55 |
| integrate | 75 | 5.76% | 70 | 5 | 69 | 6 | 49 |
| sum | 41 | 3.15% | 39 | 2 | 40 | 1 | 41 |
| solve | 109 | 8.37% | 98 | 11 | 101 | 8 | 109 |
| groebner | 73 | 5.61% | 68 | 5 | 73 | 0 | 0 |
| assumptions | 88 | 6.76% | 85 | 3 | 0 | 88 | 0 |
| nroots | 57 | 4.38% | 57 | 0 | 57 | 0 | 0 |
| **Total** | **1,302** | **100%** | **1,223** | **79** | **1,175** | **127** | **891** |

`assumptions` is deliberately single-oracle: only SymPy has an `ask` entry
point, so all 88 `ask` cases are `single_oracle` and contribute no
cross-oracle agreement. The other 127−88 = 39 single-oracle cases are
distributed across poly (8), series (7), solve (8), integrate (6), limit (5),
trig (4) and sum (1).

### 3.2 By source library

| Source library | Cases | Share | Core | Frontier | Domains represented |
|---|---:|---:|---:|---:|---|
| `curated:` | 765 | 58.76% | 734 | 31 | 16 |
| `sympy:` | 518 | 39.78% | 470 | 48 | 16 |
| `symengine:` | 19 | 1.46% | 19 | 0 | 2 (poly, series) |
| **Total** | **1,302** | **100%** | **1,223** | **79** | **16** |

The 79 frontier cases are 6.07% of the corpus; 48 come from SymPy tags and
31 from curated cases. No SymEngine case is tagged frontier.

### 3.3 Op mix

The 27 ops and their frozen counts are: `simplify` 146, `ask` 88, `groebner`
73, `diff` 72, `trigsimp` 69, `series` 67, `solve` 61, `limit` 60, `nroots`
57, `fu` 51, `integrate` 49, `roots` 48, `expand` 47, `gcd` 45, `resultant`
45, `sum` 41, `det` 37, `cancel` 33, `factor` 30, `factor_list` 30, `snf` 27,
`solve_linear` 27, `definite_integrate` 26, `hnf` 24, `sqrtdenest` 17,
`powsimp` 16 and `radsimp` 16. The per-domain op split is in the JSONL files
(for example, `integrate` = 49 `integrate` + 26 `definite_integrate`;
`solve` = 61 `solve` + 48 `roots`; `poly` = 47 `expand`, 33 `cancel`, 16
`powsimp`, 16 `radsimp`, 17 `sqrtdenest`).

---

## 4. Oracle coverage matrix

### 4.1 Harvest-wide invocations (`stats.json`)

`stats.json` counts adapter invocations over the **1,312 raw cases**, so the
denominators differ by oracle because the applicability table differs. Status
order below is the requested cases / ok / inert / unsupported / error /
timeout.

| Oracle | Cases | ok | inert | unsupported | error | timeout | ok % |
|---|---:|---:|---:|---:|---:|---:|---:|
| SymPy | 1,312 | 1,309 | 0 | 1 | 0 | 2 | 99.77% |
| GiAC | 1,223 | 1,174 | 23 | 24 | 2 | 0 | 95.99% |
| FLINT | 564 | 336 | 0 | 228 | 0 | 0 | 59.57% |
| ginacsympy | 653 | 563 | 56 | 31 | 1 | 2 | 86.22% |
| SymEngine | 400 | 389 | 0 | 9 | 2 | 0 | 97.25% |
| msolve | 73 | 45 | 0 | 28 | 0 | 0 | 61.64% |
| SimpliPy | 146 | 87 | 47 | 0 | 12 | 0 | 59.59% |

Source: `stats.json:151-215`. Statuses sum to each oracle's `cases` count.

### 4.2 Frozen-corpus records

The frozen 1,302 records carry the same oracle records without the 10
raw-only cases (7 disputed, 3 skipped). SymPy is present on all 10 excluded
cases, GiAC on 9, ginacsympy on 5 and SymEngine on 4; FLINT, msolve and
SimpliPy records are unchanged.

| Oracle | Cases | ok | inert | unsupported | error | timeout | ok % |
|---|---:|---:|---:|---:|---:|---:|---:|
| SymPy | 1,302 | 1,300 | 0 | 0 | 0 | 2 | 99.85% |
| GiAC | 1,214 | 1,165 | 23 | 24 | 2 | 0 | 95.96% |
| FLINT | 564 | 336 | 0 | 228 | 0 | 0 | 59.57% |
| ginacsympy | 648 | 558 | 56 | 31 | 1 | 2 | 86.11% |
| SymEngine | 396 | 385 | 0 | 9 | 2 | 0 | 97.22% |
| msolve | 73 | 45 | 0 | 28 | 0 | 0 | 61.64% |
| SimpliPy | 146 | 87 | 47 | 0 | 12 | 0 | 59.59% |

Per-domain `ok` counts in the frozen data (useful for reading the
single-oracle rows): assumptions SymPy 88; diff SymPy 72, GiAC 72, GiNaC 68,
SymEngine 72, FLINT 5; factor SymPy 60, GiAC 60, GiNaC 54, FLINT 38; gcd
SymPy/GiAC 45 each, GiNaC 45, FLINT 29; groebner SymPy/GiAC 73 each, FLINT
71, msolve 45; integrate SymPy 73, GiAC 71, FLINT 2; limit SymPy 60, GiAC 55;
linalg SymPy/GiAC 115 each, GiNaC 64, SymEngine 63, FLINT 99; nroots
SymPy/GiAC/FLINT 57 each; poly SymPy 129, GiAC 119, GiNaC 80, SymEngine 47;
resultant SymPy/GiAC/GiNaC 45 each, FLINT 21; series SymPy 67, GiAC 60, GiNaC
46, SymEngine 57; simplify SymPy 146, GiAC 136, GiNaC 113, SymEngine 146,
SimpliPy 87; solve SymPy 109, GiAC 101, FLINT 14; sum SymPy 41, GiAC 40; trig
SymPy 120, GiAC 116, GiNaC 43.

### 4.3 Concrete disagreement highlights

No disputed record is frozen, so the table below shows **normalised
disagreements that still reached consensus**. Every expected value was
verified by the mode's equivalence rule, not by string equality.

| Case id | Domain/op | Input | What the oracles returned | Consensus |
|---|---|---|---|---|
| `poly_cancel_5782197c08fa` | poly/cancel | `(x^2-2)/(x+sqrt(2))` | SymPy and GiNaC leave `(x^2 - 2)/(x + sqrt(2))`; GiAC cancels the algebraic denominator to `x - sqrt(2)` | agreed; SymPy form frozen, probes verify equivalence |
| `diff_diff_3d0248c7a064` | diff/diff | `(x+1)/(x^2+1)` | SymPy/GiNaC/SymEngine end with `1/(x^2 + 1)`; GiAC writes the same last term over the common denominator `1/(x^4 + 2*x^2 + 1)` | agreed; expanded difference is zero |
| `factor_factor_d7a0d1f3c88c` | factor/factor | `-x-1` | SymPy and FLINT return `x + 1` with unit `-1`; GiAC returns `-x - 1` with unit `1`; GiNaC's adapter rejects the product as non-reconstructing | agreed **up to unit**; SymPy payload frozen |
| `factor_factor_3984f19a0ff3` | factor/factor | `(x-y)^2-(x-z)^2` | SymPy `{2*x - y - z, y - z}` with unit `-1`; GiAC `{-y + z, 2*x - y - z}` with unit `1` | agreed up to unit; sign convention differs |
| `solve_roots_79b05b614a65` | solve/roots | `x^4-4*x^2+1` | SymPy nested radicals `±sqrt(2 - sqrt(3))`, `±sqrt(sqrt(3) + 2)`; GiAC `±sqrt(2)/2 ± sqrt(6)/2` | agreed; root products and probes match |
| `solve_roots_181643e8c067` | solve/roots | `x^6-x^5+x^4-x^3+x^2-x+1` | SymPy trigonometric roots (`-cos(2*pi/7) + I*sin(2*pi/7)`, …); GiAC exponential roots (`exp(±I*pi/7)`, …) | agreed; `RootOf` is approximated with `root_approx` and the case passes (it is **not** in `xfail.toml`) |
| `nroots_nroots_092305386d48` | nroots/nroots | `x^2-x-1` | SymPy `-0.618033988749895, 1.61803398874989`; GiAC 12-digit `-0.618033988750000, 1.61803398875000`; FLINT `-0.6180339887498949, 1.618033988749895` | agreed at `rtol=1e-9`; expected values independently recomputed at 40 dps |
| `simplify_simplify_2c54678e6eb1` | simplify/simplify | `exp(x*(1 - I)) - exp(x*(1 + I)) + 2*I*exp(x)*sin(x)` | SymPy, GiAC, SymEngine and SimpliPy return `0`; GiNaC returns `(-exp(x)^I + 2*I*sin(x) + exp(x)^(-I))*exp(x)` | agreed; probes establish the zero |
| `poly_sqrtdenest_3e956b56d6a5` | poly/sqrtdenest | `sqrt(3+2*sqrt(3))` | SymPy denests to `3^(3/4)*(sqrt(6) + 3*sqrt(2))/6`; GiAC returns the input unchanged `sqrt(3+2*sqrt(3))` | agreed on SymPy's denested form; capability difference, not a value conflict |
| `integrate_integrate_2a98e4416ca7` | integrate/integrate | `cos(x)^2` | SymPy `x/2 + sin(x)*cos(x)/2`; GiAC `x/2 + sin(2*x)/4` | agreed; both differentiate to the integrand and probes agree |

Coverage-limit examples (non-`ok` statuses, not value disputes):

* GiAC `error` on `integrate_definite_integrate_c2f6114ae696`
  (`sqrt(1-x^3)` on `[0,1]`): `TypeError: cannot determine truth value of
  Relational: …*im(Gamma(1/3)/Gamma(5/6)) > 0`.
* GiNaC `timeout` after 2 s on `trig_trigsimp_4cbad6ef805c`
  (`sinh(x)^2*sinh(y)^2 - sinh(x)^2*cosh(y)^2 + cosh(x)^2`).
* SimpliPy `error` on `simplify_simplify_2829ae10e503`
  (`1/(3 + 2*sqrt(2))`): `ValueError: invalid or malformed prefix
  expression`.
* FLINT `unsupported` on `diff_diff_05186fa221d5`
  (`log(x+sqrt(x^2+1))`): "FLINT requires a univariate polynomial in x".
* msolve `unsupported` on `groebner_groebner_0bd459f5815e` (grlex input):
  "msolve adapter only supports grevlex".

### 4.4 Where the 7 disputed cases went

`stats.json` reports raw disputes in poly (1), trig (2) and series (4).
`README.md:177` states that disputed records are never written to
`corpus_data`; my JSONL scan confirms **0 records with
`consensus="disputed"`**. The run therefore reports `disputed 0` by design,
not because the harvest found no disagreement. No disputed case id or
payload is retained in the frozen data, so no id-level dispute evidence can
be quoted from `corpus_data`. `README.md:646-652` documents one deliberate
example: GiAC's complex `abs` versus SymPy's principal `sqrt`, which keeps
the Fu test around `cos(x) + sqrt(sin(x)^2)` disputed over the complex probe
domain.

---

## 5. Zym standalone results

**Batch O5 result (2026-12-07).** Command: `cargo test --release -p zym
--test corpus_runner -- --nocapture` (exit 0, 1 passed, 0 failed; the
`corpus_roundtrip` test reported **1.18 s** for all 1,357 cases). `xfail.toml`
contains no entries.

| Domain | Frozen | Pass | xfail | xpass | fail | disputed | Pass % | Median n_ops |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| assumptions | 91 | 91 | 0 | 0 | 0 | 0 | 100.00% | — |
| diff | 74 | 74 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| factor | 66 | 66 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| gcd | 48 | 48 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| groebner | 77 | 77 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| integrate | 75 | 75 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| limit | 60 | 60 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| linalg | 116 | 116 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| nroots | 60 | 60 | 0 | 0 | 0 | 0 | 100.00% | — |
| poly | 141 | 141 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| resultant | 48 | 48 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| series | 71 | 71 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| simplify | 149 | 149 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| solve | 118 | 118 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| sum | 41 | 41 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| trig | 122 | 122 | 0 | 0 | 0 | 0 | 100.00% | 1.00x |
| **Total** | **1,357** | **1,357** | **0** | **0** | **0** | **0** | **100.00%** | **1.00x** |

The `n_ops` column is the median of `Zym n_ops / oracle n_ops` over passing
answers only, with the oracle chosen SymPy first and GiAC second
(`corpus_runner.rs:3197-3213`, `:3433-3445`). `—` means no passing case in
that domain exposes an oracle `n_ops` (all `ask` and `nroots` records omit
it). Every ratio-bearing domain is at parity in the median, including
`simplify` (2.33× -> 1.00×) and `trig` (1.25× -> 1.00×). This is a node-count
ratio, not a wall-clock cost benchmark.

Historical 1,302-case harvest (2026-12-05): 1,220 pass / 82 xfail / 0 xpass /
0 fail / 0 disputed, 22.83 s release. The 82 xfails have since been closed;
the last one was the `ask(-x^2, positive)` assumptions case. Debug profile:
`cargo test -p zym --test corpus_runner -- --nocapture` exits 0 with the same
1,357 totals.

---

## 6. xfail frontier

**Batch O5 (2026-12-07): `crates/zym/tests/corpus_data/xfail.toml` is empty.**
The final entry (`assumptions_ask_0f9cf839f951`, `-x^2` positive under
`real(x)`) was fixed in the assumptions engine, so the frontier is zero
entries and the runner reports 1,357/1,357 pass.

The rest of this section is the historical 1,302-case harvest: `xfail.toml`
contained **82 entries** at that point, all with input, expected, observed,
source and tier evidence. The reason totals were **22 `bug`, 59
`unsupported_op`, 1 `timeout`, 0 `branch_cut`**.

Engine API context (`ZYM_API_MAP.md`): `integrate`/`integrate_definite`
return an inert `Integral` on failure (`ZYM_API_MAP.md:65`), `solve` emits
canonical `RootOf(poly, var, i)` nodes for degree ≥ 5
(`ZYM_API_MAP.md:73`), and `poly_nroots` requires a univariate polynomial
with no second free symbol (`ZYM_API_MAP.md:75`). These behaviours are why
the `unsupported_op` group is dominated by inert nodes and empty solution
sets, and why the `RootOf` probing path matters.

### 6.1 Reason × domain

| Reason | poly | series | simplify | trig | limit | integrate | sum | solve | Total | Core / frontier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bug` | 1 | 2 | 2 | 6 | 3 | 1 | 7 | 0 | **22** | 21 / 1 |
| `unsupported_op` | 0 | 0 | 0 | 0 | 7 | 7 | 9 | 36 | **59** | 44 / 15 |
| `timeout` | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | **1** | 0 / 1 |
| `branch_cut` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | **0** | 0 / 0 |
| **Total** | **1** | **2** | **2** | **6** | **10** | **9** | **16** | **36** | **82** | **65 / 17** |

By tier: 65 of 1,223 core cases (5.31%) and 17 of 79 frontier cases
(21.52%) are expected failures. The only frontier `bug` is
`limit_limit_7397b1284742`; the other 16 frontier entries are 15 unsupported
operations and 1 timeout.

### 6.2 Genuine Zym bugs (22)

These are wrong answers, not unimplemented input classes: the operation
completes but returns a value that fails exact comparison and the stored
probes.

| Domain | Case ids | Evidence (frozen input → observed vs expected) |
|---|---|---|
| poly (1) | `poly_cancel_ac725ff8b3d1` | `(x^2+2*x+1)/(x+1)` → got `1/(x + 1)`, expected `x + 1` |
| limit (3) | `limit_limit_41e3939caddd`, `limit_limit_6b1910eb8ab7`, `limit_limit_7397b1284742` | `(exp(x)-exp(-x))/x` at 0 → got `0`, expected `2`; `atan(x)+sqrt(x+1)-sqrt(x)` at `oo` → got `0`, expected `pi/2`; `(3^(1/x)+5^(1/x))^x` at `0+` → got `1`, expected `5` |
| series (2) | `series_series_8ed0f7991c32`, `series_series_e04a5b2d41d6` | `atan(x)` at `oo` → got `1/(3*x^3) - 1/(5*x^5)`, expected `1/(3*x^3) + pi/2 - 1/(5*x^5) - 1/x`; the `-oo` case loses `-pi/2` and the `1/x` term and flips the two series-term signs |
| simplify (2) | `simplify_simplify_2b67d03fb4dc`, `simplify_simplify_56e208acb2e7` | `2*sin(x)^2 + 2*cos(x)^2` → got `1`, expected `2`; `log(2*sin(x)^2 + 2*cos(x)^2)` → got `0`, expected `log(2)` |
| trig (6) | `trig_fu_8d14ce60c9ad`, `trig_fu_d99248c5333a`, `trig_fu_e3b79bf06db6`, `trig_trigsimp_0ba945f30511`, `trig_trigsimp_4ef58c2dac81`, `trig_trigsimp_915f7c6170f9` | `sin(3*x)*cos(x)-cos(3*x)*sin(x)` → got `-4*cos(-x)*sin(-x)`, expected `sin(2*x)`; `cos(1)*sin(3)-sin(1)*cos(3)` → got `2*sin(2)`, expected `sin(2)`; `sin(x)*cos(y)-cos(x)*sin(y)` → got `2*sin(x - y)`; `1/sin(x)^2-1` → got `-cot(x)^2`, expected `1/tan(x)^2`; `5*cos(x/2)^2+2*sin(x/2)^2` → got `1`, expected `3*cos(x)/2 + 7/2`; `1/cos(x)^2-1` → got `-tan(x)^2`, expected `tan(x)^2` |
| sum (7) | `sum_sum_183325a725ac`, `sum_sum_40095899d2f3`, `sum_sum_897ab79fba59`, `sum_sum_c21250b87d85`, `sum_sum_e53384430bde`, `sum_sum_edc277a250b7`, `sum_sum_fd45b83d7092` | six telescoping sums (`1/(4*k^2-1)`, `1/(k^2-1)`, `1/(n*(n+1))`, `1/(k*(k+1)*(k+2)*(k+3))`, `1/(k*(k+1)*(k+2))`, `1/(k^2+3*k+2)`) evaluate to `nan` at the probes; `(-1/2)^k` yields `-2*(-1/2)^oo/3 + 2/3`, which is not finite |
| integrate (1) | `integrate_definite_integrate_f697a8c968a1` | `1/(2-cos(x))` on `[0, pi]` → got `0 + 0*I`, expected `1.813799364234217850594078257642155732284` |

### 6.3 Unsupported operations (59)

These failures are outside the implemented input class: Zym leaves an inert
node, returns an empty solution set for an algebraic/transcendental/
parametric equation, or the probe evaluator explicitly reports an unsupported
operation.

| Domain | Count | Case ids | Representative evidence |
|---|---:|---|---|
| solve domain, `roots` op | 8 | `solve_roots_472638c116ab`, `solve_roots_4dee70ea5b2c`, `solve_roots_5f8bd1e367dc`, `solve_roots_666047ee191f`, `solve_roots_875866081090`, `solve_roots_a14b5305f709`, `solve_roots_d39b7f1ae5e7`, `solve_roots_e34d0d6cffe9` | `(x+sqrt(2))^3-7` → `got []`; `x^3-y` → only `x-y^(1/3)`, missing the two complex cube roots; `sqrt(2)*x^2-1` → `got []` |
| solve domain, `solve` op | 28 | `solve_solve_0c32b7f9e389`, `solve_solve_12c7b174b3aa`, `solve_solve_23551e8fd992`, `solve_solve_42d25d24081b`, `solve_solve_449941eb6892`, `solve_solve_4f3b7c8c8cb7`, `solve_solve_5a60429caf0a`, `solve_solve_5d19e626f233`, `solve_solve_6bc3520dbdd0`, `solve_solve_871d57fe484a`, `solve_solve_899cee93afa0`, `solve_solve_8dd60ab345e2`, `solve_solve_9c8c45ab72dd`, `solve_solve_a48c05e084a7`, `solve_solve_aae2998f3e60`, `solve_solve_ac385b338829`, `solve_solve_b2fb0494a0dd`, `solve_solve_b4a9f83497c9`, `solve_solve_b813c770dec9`, `solve_solve_ba82423726b5`, `solve_solve_bc2106f3e4ad`, `solve_solve_bf812d114278`, `solve_solve_dd324afb3e27`, `solve_solve_e84878cb67ba`, `solve_solve_e85c2a4c1d86`, `solve_solve_eb9f1c168c9f`, `solve_solve_f25168b36c67`, `solve_solve_fd060df81403` | `atan(x)-1` → `got []`, expected `x-tan(1)`; `(x^2-1)^2-a` → `got []`, expected four radical roots; `tanh(x-1)*tanh(x+1)+1` → `got []`; `2^x+4^x` → `got []` |
| sum | 9 | `sum_sum_0498ed595bb9`, `sum_sum_1d566b898117`, `sum_sum_7918a6057f94`, `sum_sum_7ca5acfeb9bc`, `sum_sum_8a74ef286f3a`, `sum_sum_979742f09299`, `sum_sum_9e5a0c3a5ee6`, `sum_sum_e7a7d4bdd9d7`, `sum_sum_ffa342a10426` | probe evaluation of `sum(1/n^2, n, 1, oo)` fails with `numeric evaluation error: unsupported operation: sum`; same for `1/n^4`, `k^2/2^k`, `2^(-k)`, `(-1)^k/(2*k+1)`, etc. |
| integrate | 7 | `integrate_definite_integrate_2c37c865f57c`, `integrate_definite_integrate_68fc31e5f10e`, `integrate_definite_integrate_7390f9095257`, `integrate_definite_integrate_924b826c8ff9`, `integrate_definite_integrate_c2f6114ae696`, `integrate_definite_integrate_df119d2dbe88`, `integrate_integrate_22995fe4b2e9` | `tan(x)` on `[0, pi/4]` → `evalf() needs an expression without free symbols`; `1/(x^5+1)` on `[2,4]` and `sqrt(1-x^3)`/`1/sqrt(1-x^3)` on `[0,1]` leave an inert integral; `x^(4/3)*log(x)` leaves an inert `Integral` |
| limit | 7 | `limit_limit_0036899ab134`, `limit_limit_09359030e630`, `limit_limit_7505d32bfd73`, `limit_limit_a07bf99692f1`, `limit_limit_c9de0ed42c53`, `limit_limit_d8c457bb1dce`, `limit_limit_8e1f751e4614` | `asin(sin(x)/x)` at 0 → inert `limit(...)`; `((1+x)^(1/x)-E)/x` at 0 → inert; `sin(x)/x` at `oo` → inert; `1+(1+1/x)^x` at `oo` → inert |

### 6.4 Timeouts (1)

| Case id | Input / budget | Observed |
|---|---|---|
| `integrate_definite_integrate_8100039290ff` | `(1+cos(2*x))/(3-2*cos(2*x))` on `[0, pi]`, 10 s | release: timed out after 10.0 s; debug: returns an inert `Integral` before the budget. The evidence field records this profile split, and the reason matcher accepts the inert form only for this documented exception |

### 6.5 Branch cuts (0)

There are no `branch_cut` entries. The classifier recognises the category
(`corpus_runner.rs:3311-3312`), and the harvest deliberately probes in the
upper half-plane to keep principal branches off their cuts
(`README.md:402-404`), but no frozen case required that label.

### 6.6 Classification caveats

The frozen labels are the authoritative accounting, but two residual issues
are visible:

* The supplied runner audit argues that two of the 36 solve/roots
  `unsupported_op` entries are actually wrong answers:
  `solve_solve_42d25d24081b` (`x+1/x-1`) and
  `solve_solve_449941eb6892` (`2*x/(x+2)-1`). I checked the installed
  `zym 0.2.0` wheel in this ask: `cancel("2*x/(x+2)-1")` returns
  `(x - 2)/(x + 2)` and `solve` returns `()`, although `x = 2` is a root.
  `solve_expr` explicitly cancels removable denominator factors
  (`crates/zym-rules/src/solve.rs:809-823`), so this is a wrong answer in a
  class the engine claims to support. `x+1/x-1` is not combined by the
  wheel's `cancel` (it stays `x + 1/x - 1`), so its classification is more
  defensible. If the audit's reclassification were applied, the totals would
  move to 24 `bug` / 56 `unsupported_op`.
* The same audit reports that the payload preflight validates expected
  payloads but not malformed op-specific inputs, and does not substitute
  expected solve roots into the input. An xfail case with a bogus
  `inputs.dir` or a wrong expected solve root can therefore still be counted
  as an expected engine failure. These are runner-accounting gaps, not
  frozen-corpus edits; they are not reflected in the 82 labels above.

---

## 7. Gate results

All commands were executed in this ask from `/home/todd/Code/zym`.

| Gate | Exact command | Result |
|---|---|---|
| Formatting | `cargo fmt --all --check` | exit 0, no output |
| Compile | `cargo check --workspace --all-targets` | exit 0, `Finished dev profile … in 0.08s` |
| Workspace tests | `cargo test --workspace` | exit 0; **138** `test result: ok.` blocks, **0** `test result: FAILED`; **31** `should panic ... ok`; debug `corpus_runner` 50.30 s |
| Frozen corpus (release) | `cargo test --release -p zym --test corpus_runner -- --nocapture` | exit 0; `test result: ok. 25 passed; 0 failed`; real summary `TOTAL 1220 82 0 0 0`; 22.83 s first run, 22.40 s repeat |
| Frozen corpus (debug) | `cargo test -p zym --test corpus_runner -- --nocapture` | exit 0; 25 passed; same `TOTAL 1220 82 0 0 0`; 48.55 s |
| Standalone proof | `bash benchmarks/compare/oracle_harvest/prove_standalone.sh` | exit 0; `env -i` run exited 0 with `test result: ok. 25 passed` in 22.73 s; `SUMMARY: PASS — corpus_runner is standalone (env -i, exit 0)` |

**Post-merge re-run (2026-12-07, origin/main `1e2d4d0`).**
`cargo fmt --all --check` exit 0; `cargo check --workspace --all-targets`
exit 0; `cargo test --workspace` exit 0 (**147** `test result: ok.` blocks,
**0** `test result: FAILED`); release corpus test exit 0
(`TOTAL 1220 82 0 0 0`, 20.04 s); `bash prove_standalone.sh` PASS
(`env -i` exit 0). The only corpus-data change was `xfail.toml` (one
promotion, one new inert-limit xfail, one reason reclassification); the 16
JSONL files are unchanged.

**Pre-existing failures:** none. No gate failed and `cargo test --workspace`
contains no `test result: FAILED` block. Two failure-looking stderr panics at
`crates/zym/tests/corpus_runner.rs:3539` are the `#[should_panic]` tests
`malformed_expected_payload_is_never_xfailed` and
`xfail_reason_mismatch_fails_the_gate`; both report `should panic ... ok` in
my workspace run, and the supplied gate report additionally ran each alone
and got exit 0. The synthetic `TOTAL 0 0 0 1 0` lines in the corpus
log are their one-case fixtures, not the frozen corpus; the real corpus
summary is `TOTAL 1220 82 0 0 0`. GPU messages such as
`TU: … VK_ERROR_INCOMPATIBLE_DRIVER` and `D3D12: Removing Device` are host
Vulkan-probe noise from `zym-gpu` tests, all of which pass.

Standalone-proof supporting checks: no process-spawning or external-execution
construct in executable code; no Python/SymPy/FLINT/GiAC/GiNaC/msolve
identifier outside string literals; `std::process` used only for `id()`;
`Cargo.lock` unchanged versus HEAD; the only `Cargo.toml` delta is the
pre-existing adjoint bench registration; 43 in-scope corpus paths and 20
out-of-scope pre-existing Batch 7C adjoint paths, 0 unclassified.

**Audit status supplied with the task.** Per the supplied audit, the corpus
audit is `ok: true` (schema valid, licence ok, 39/39 fresh consensus sample
and 9/9 recovered records agree, 192 probe points — 20 fresh sets/132 plus
9 recovered sets/60 — re-evaluated at 40 dps with 0 failures and max
relative error `3.62e-40`, and `1,312 = 1,302 + 7 + 3` reconciles). The
runner audit is `ok: false`: its remaining medium-severity findings are the
xfail-accounting gaps summarised in §6.6 and §9, not a failing gate command.
I reproduced the gate command and the totals above; I did not re-run the
audit scripts, so the audit figures in this paragraph remain supplied
claims rather than checks performed here.

---

## 8. Reproduction

Commands run for this report:

```bash
cd /home/todd/Code/zym

# Frozen corpus, release (authoritative standalone gate)
cargo test --release -p zym --test corpus_runner -- --nocapture

# Frozen corpus, debug
cargo test -p zym --test corpus_runner -- --nocapture

# Gates
cargo fmt --all --check
cargo check --workspace --all-targets
cargo test --workspace

# Empty-environment proof (no PATH, no PYTHON*, no oracle homes)
bash benchmarks/compare/oracle_harvest/prove_standalone.sh
```

The release corpus command prints the per-domain table, the `TOTAL` row and
then the `xfail ...` lines. The summary to check is
`TOTAL 1220 82 0 0 0` (pass, xfail, xpass, fail, disputed) followed by
`test result: ok. 25 passed`.

Harvest regeneration (documented in `README.md:88-94`; **not executed in
this ask**, because it needs the installed oracle stack and writes the frozen
corpus):

```bash
cd /home/todd/Code/zym/benchmarks/compare/oracle_harvest
python3 run_harvest.py --all --jobs 4
python3 run_harvest.py --report
```

`--smoke` writes only under `/tmp/zym_oracle_smoke/`, never under
`crates/`; a real harvest is the only path that writes
`crates/zym/tests/corpus_data/` (`README.md:104-114`, `:658-661`).

---

## 9. Limitations

* **Oracle coverage is uneven.** `assumptions` is SymPy-only (88 cases, all
  `single_oracle`); `sum` has only SymPy and GiAC, `limit` only SymPy and
  GiAC, and `solve` only SymPy, GiAC and a polynomial-only FLINT record. FLINT
  and msolve accept structured input only, and SimpliPy is a partial
  `simplify` witness. Agreement therefore means "the scheduled oracles
  agree", not universal CAS agreement.
* **SymPy is the arbiter for expected forms.** When SymPy is in the winning
  cluster its spelling is frozen; equivalent GiAC/GiNaC/FLINT forms are
  accepted by the mode's equivalence rule. `poly_cancel_5782197c08fa` is an
  example where GiAC's stronger cancellation is not the frozen form.
* **Disputed cases are not in the corpus.** Seven raw disputes (poly 1,
  trig 2, series 4) were excluded before freezing, so the gate's `disputed 0`
  is a data-policy outcome. The logging/skip path is exercised only by a
  synthetic unit test; no real disputed record reaches the runner.
* **Probes are absent for 411 cases.** Those cases rely on exact, multiset,
  Gröbner or 40-dps numeric checks; they have no independent numeric
  equivalence check. The 891 probe-bearing cases have 5–8 points each.
* **`n_ops` is a node-count ratio.** It covers only passing cases and only
  oracles that expose a node count (SymPy `count_ops`, GiAC omitted), so the
  2.33× simplify and 1.25× trig medians are structural-cost indicators, not
  wall-clock benchmarks.
* **The 82 xfails are unresolved engine gaps.** 22 are wrong answers, 58 are
  unimplemented input classes, 2 are 10 s timeouts, and 0 are branch cuts.
  The two rational solve cases discussed in §6.6 may belong in the `bug`
  group; see that caveat.
* **Runner-accounting residuals.** The supplied runner audit reports that
  malformed op-specific inputs and wrong expected solve roots in xfail cases
  can still be masked by an xfail entry, and that the disputed path is not
  exercised by real data. These are not frozen-corpus edits and do not
  change the 1,220/82 totals, but they limit how much the gate proves about
  xfail payload validity.
* **The harvest itself was not re-run in this ask.** `stats.json` is the
  harvest artifact. I independently recomputed the frozen composition,
  consensus labels, probe counts and oracle statuses from the JSONL files,
  and they reconcile with `stats.json`; I did not re-invoke SymPy/GiAC/FLINT.
* **`xfail.toml` evidence is not fully complete.** The supplied corpus audit
  reports one low-severity truncation at `xfail.toml:414`
  (`solve_roots_e34d0d6cffe9`), where the expected payload is cut with `...`
  twice; the other 81 entries match their corpus payloads. This does not
  affect the case outcome, but it means that one evidence string is not a
  complete replay of the frozen payload.
* **Runtimes are host-specific.** The measurements are from this Linux
  6.18 WSL2 host with Cargo 1.100.0; release is 22.40–22.83 s and debug is
  48.55 s. The per-case timeout budget is 10 s, so the two timeout xfails
  are budget-dependent by definition.
* **The corpus is frozen at HEAD `531a5b1` plus the untracked corpus files.**
  The worktree also carries unrelated Batch 7C adjoint WIP; the standalone
  proof classifies those 20 paths as out of scope. No corpus-task change was
  made outside `benchmarks/compare/oracle_harvest/`,
  `crates/zym/tests/corpus_runner.rs` and `crates/zym/tests/corpus_data/`.
