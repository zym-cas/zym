# Zym API map for the golden corpus

Repo: `/home/todd/Code/zym`, branch `main`, working tree as of 2026-12-04
(uncommitted changes present and untouched).

Every call chain below was read in the source **and** compiled/run during this
ask. Provenance of the checks:

| Check | Command | Result |
|---|---|---|
| Facade type-check incl. tests | `cargo check -p zym --tests` (repo root) | `Finished dev profile ... in 8.34s`; warnings only, all from `zym-calculus` |
| Call-chain probe | `/tmp/zym_probe` (outside the repo) with `CARGO_TARGET_DIR=/home/todd/Code/zym/target cargo run -q`, `zym = { path = "/home/todd/Code/zym/crates/zym" }` | every chain in the table executed; sample outputs quoted in the notes |
| Test suite execution | **not run** (only type-checked). `cargo test` was not executed in this ask. | — |

No file in the repo was modified except this report.

Path note: the ask names `benchmarks/compare/oracle_harvest/ZYM_API_MAP.md`; the
repo's existing benchmark directory is `benches/`. This file was written at the
literal requested path (new top-level `benchmarks/` directory).

---

## 1. Table

Status semantics follow the ask: `supported` = the **facade** covers the op;
`partial` = only part of the domain works **or** the facade has no wrapper and
the op is reachable only through `zym::raw`; `missing` = not available at all.
Nothing in this corpus is `missing`.

Citation convention: a bare `expr.rs`, `matrix.rs` or `context.rs` means
`crates/zym/src/`; every other path is written in full.

### Algebra

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `expand` | `Expr` | `e.expand()` → `zym_rules::expand` (`crates/zym/src/expr.rs:333`) | supported | Pure rewrite, no error channel. Probe: `(x+1)^3` → `x^3 + 3*x^2 + 3*x + 1`. Pair with `.simplify()` for canonical form. |
| `cancel` | `Expr` | `e.cancel()` (`expr.rs:338`); observable variant `e.cancel_with_status()` (`expr.rs:622`) → `(Expr, zym_rules::CancelStatus)`; guard-bypassing `e.cancel_exact()` (`expr.rs:630`) | supported | Status enum: `CancelStatus::{Exact, SkippedOpsLimit, SkippedTermsLimit}` (`crates/zym-rules/src/lib.rs:35`). Probe: `(x^2-1)/(x-1)` → `x + 1` after `.simplify()`; parametric `(a^2-x^2)/(a-x)` → `a + x`. |
| `factor` | `Expr` | `e.factor()` → `zym_rules::factor_expr` (`expr.rs:343`) | supported | Multivariate Z factorization. Non-polynomial input is returned unchanged (probe: `sin(x)` → `sin(x)`). `x^2-y^2` → `(x + y)*(x - y)`; `x*y+x` → `x*(y + 1)`. |
| `factor_list` | `Expr` | `let (unit, facs) = e.factor_list();` → `(Expr, Vec<(Expr, u32)>)` (`expr.rs:708`) | supported | `unit` is the numeric leading coefficient: `2*x^2-2` → unit `2`; `-2*x^2+2` → unit `-2`, factors `x-1`, `x+1` (both multiplicity 1). Non-polynomial → `(e, [])` (`crates/zym-rules/src/api.rs:130-135`). |
| `gcd` | two `Expr` + generator list | **needs `zym::raw`**: `zym::raw::zym_poly::MPoly::from_dag(arena, a.raw_id(), &gens, zym::raw::zym_poly::Ordering::Lex)?` for both, then `zym::raw::zym_factor::gcd(&ma, &mb, arena)`, then `g.to_dag(arena, zym::raw::zym_core::RegionKind::Base, &gens)`, then `ctx.wrap_raw(id)` | partial | No facade method (`grep gcd crates/zym/src/*.rs` → no hits). Engine result is primitive with positive leading coefficient (`crates/zym-factor/src/gcd_dispatch.rs:42-44`). Probe: `gcd(x^2-1, x^2+2x+1)` → `x + 1`; `gcd(x^2-y^2, x^2+2xy+y^2)` with gens `[x,y]` → `x + y`. `gens` must be `Op::Sym` nodes in the same order for `from_dag` and `to_dag`. |
| `resultant` | two `Expr` + variable **index** | **needs `zym::raw`**: build both `MPoly`s over the full generator list (e.g. `[x, y]`), then `zym::raw::zym_poly::resultant(&pa, &pb, var_index, arena)`, then `to_dag(arena, RegionKind::Base, &gens)` + `ctx.wrap_raw` | partial | No facade method. `var` is a `usize` index into the generator list, **not** a `SymbolId` (`crates/zym-poly/src/resultant.rs:1757-1766`). Returns the zero polynomial when the inputs share a factor. Probe: `res(x^2-1, x-y, x)` → `y^2 - 1`. |

### Simplification

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `simplify` | `Expr` | `e.simplify()` (`expr.rs:323`); non-growing stage-1 `e.simplify_fast()` (`expr.rs:328`); batch `ctx.simplify_batch(&[Expr])` (`context.rs:647`) | supported | Probe: `sin(x)^2+cos(x)^2` → `1` for both. |
| `trigsimp` | `Expr` | `e.trigsimp()` → `zym_rules::trigsimp` (`expr.rs:353`) | supported | `1+tan(x)^2` → `sec(x)^2`. |
| `fu` | `Expr` | `e.fu()` → `zym_rules::fu` (`expr.rs:358`) | supported | `1+tan(x)^2` → `1/cos(x)^2` (deliberately differs from `trigsimp`). `sin(2*x)` stays. |
| `powsimp` | `Expr` + `force: bool` | `e.powsimp(force)` (`expr.rs:398`) | supported | `force=true` combines without assumptions; `force=false` consults `ctx.assumptions()` (`context.rs:543`). Probe: `x^a*x^b` → `x^(a + b)` in both modes. |
| `radsimp` | `Expr` | `e.radsimp()` (`expr.rs:363`) | supported | Works with symbolic parameters: `1/(a+sqrt(2))` → `(a - sqrt(2))/(a^2 - 2)`. |
| `sqrtdenest` | `Expr` | `e.sqrtdenest()` (`expr.rs:368`) | supported | Honest: returns input unchanged when not denestable (`sqrt(sqrt(2)+1)`). `sqrt(3+2*sqrt(2))` → `sqrt(2) + 1`. |
| `apart` | `Expr` + var symbol | `e.apart(&var)` (`expr.rs:378`) | **partial** | Only constant-numerator rational functions: `1/(x*(x+1))` → `1/x - 1/(x + 1)`, `x/(x^2+3x+2)` → `2/(x+2) - 1/(x+1)`, `1/(x^2-1)` → `1/((x-1)*2) - 1/((x+1)*2)`. A symbolic numerator (`(a*x+1)/(x*(x+1))`, `(a*x+b)/(x^2-1)`) is returned **unchanged**. Irreducible quadratic stays (`1/(x^2+1)`). |
| `together` | `Expr` | `e.together()` (`expr.rs:348`) | supported | Parametric OK: `a/x + 1/(x+1)` → `(a*(x + 1) + x)/(x*(x + 1))` after `.simplify()`. |

### Calculus

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `diff` | `Expr` + var (+ order) | `e.diff(&var)` (`expr.rs:469`) or `e.diff_n(&var, order: usize)` (`expr.rs:474`) | supported | No automatic simplification; `x^-1` → `-1/x^2` as emitted. |
| `series` | `Expr` + var + point + `order: usize` | `e.series(&var, &x0, order)` (`expr.rs:488`) → `zym_calculus::series(..., order as u32)` | supported | The result **contains an `O(...)` node**; `order` is the big-O order, i.e. terms `< order` (the doc comment at `expr.rs:487` says "up to and including", which contradicts the code and the test). Probe: `sin(x)` at 0 with order 6 → `x^5/120 + x + O(x^6) - x^3/6`. On failure returns the input unchanged (`crates/zym-calculus/src/series.rs:1342-1347`). |
| `series_terms` | `Expr` + var + point + `degree: u32` | `e.series_terms(&var, &point, degree)` (`expr.rs:720`) | supported | `degree` is **inclusive**, `O(...)` stripped (`crates/zym-calculus/src/series.rs:1349-1367`). Probe: `sin(x)`, degree 3 → `x - x^3/6`. Prefer this for oracle comparison. |
| `limit` | `Expr` + var + point + `LimitDir` | `e.limit(&var, &x0, LimitDir::Both)` (`expr.rs:498`) | supported | `LimitDir` = `zym_calculus::Direction` re-exported at `crates/zym/src/lib.rs:121`; variants exactly `Both`, `Right`, `Left` (`crates/zym-calculus/src/lib.rs:34-41`). Probe: `1/x` at `0` `Right` → `oo`; at `0` `Left` → `neginfinity`; at `oo` → `0`. Failure → inert `Limit` node (`limit.rs:112-119`). |
| `integrate` | `Expr` + var | `e.integrate(&var)` (`expr.rs:508`) | supported | Failure → inert `Integral` node, e.g. `integral(exp(x^2), x)` (probe `op_kind() == "Integral"`; `crates/zym-calculus/src/integrate/mod.rs:106-120`). |
| `integrate_definite` | `Expr` + var + lo + hi | `e.integrate_definite(&var, &lo, &hi)` (`expr.rs:518`) | supported | Pole guard refuses naive FTOC across an interior singularity: `1/x` on `[-1,1]` → inert `integral(1/x, x, -1, 1)`. `x^2` on `[0,1]` → `1/3`. |
| `summation` | `Expr` + var + lo + hi | `e.summation(&var, &lo, &hi)` (`expr.rs:528`) | supported | `k` over `1..n` → `n^2/2 + n/2` after `.simplify()`; failure → inert `Sum` (`sum.rs:33-42`). |

### Solving

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `solve` | `Expr` + var symbol | `e.solve(&var) -> Vec<Expr>` (`expr.rs:538`) | supported | Closed form up to degree 4; degree ≥ 5 emits canonical `RootOf(poly, var, i)` nodes. Probe: `x^2-1` → `["1","-1"]`; `exp(x)-2` → `["log(2)"]`; `sin(x)` → `["0","pi"]`; `x^5-x-1` → five `RootOf(...)`. Candidates are validated against the original equation, so a cancelled excluded point such as `x = 1` in `(x^2-1)/(x-1)` is never returned; an equation that is zero or does not depend on `var` yields an empty vec (`crates/zym-rules/src/solve.rs:809-823`). Var must be a single symbol (`symbol_id` panics otherwise, `expr.rs:1063-1072`). |
| `roots_with_multiplicity` | `Expr` + var symbol | `e.roots_with_multiplicity(&var) -> Vec<(Expr, u32)>` (`expr.rs:693`) | supported | Factors first, solves each factor, sums multiplicities of coincident roots (`crates/zym-rules/src/api.rs:168-189`). Probe: `x^3-2x^2+x` → `0^1, 1^2`. |
| `poly_nroots` | `Expr` + var + `dps: u32` | `e.poly_nroots(&var, dps) -> Result<Vec<Expr>, ZymError>` (`expr.rs:792`) | **partial** | Requires the polynomial to be univariate in `var` **and contain no other free symbols** — it builds `MPoly::from_dag(arena, id, &[var_id], Ordering::Lex)`, so any parameter errors with `poly_nroots() needs a polynomial: SymbolNotAGenerator` (probe `x^2-y`). Roots come back as `BigFloat` leaves (real) or `Complex` leaves (non-real); real roots sorted ascending (probe `(x-2)(x+3)` → `[-3.0, 2.0]`). |
| `numerical_roots_mp` | `MPoly` + var index + prec bits | `zym::mp::numerical_roots_mp(&poly, var_index, arena, zym::mp::dps_to_prec(dps))` (`crates/zym-poly/src/roots_mp.rs:344-349`), with `poly` built by **`zym::raw::zym_poly::MPoly::from_dag`** | **partial** | The function itself is re-exported by the facade (`crates/zym/src/lib.rs:81-86`), but its first argument is a raw `MPoly`, so a raw import is unavoidable. `Expr::poly_nroots` is the facade wrapper and is preferred. `zym::mp::numerical_roots_mp_coeffs(&[BigComplex], prec, max_iter, sort)` takes coefficients directly and needs no `MPoly`. |

### Gröbner bases

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `groebner` | `&[Expr]` polys, `&[Expr]` vars, `MonomialOrder`, `Option<u64>` modulus | `ctx.groebner(&polys, &vars, order, mod_p)` (`crates/zym/src/context.rs:662`) → `zym_groebner::groebner_basis_expr_with_vars` (Q) or `..._fp_with_vars` (F_p) | supported | `MonomialOrder::{Lex, GrLex, GRevLex, Block { first_k }}`, default `GRevLex` (`crates/zym-groebner/src/monomial.rs:17-34`). **Normalization**: the basis is the unique reduced GB, every element monic (leading coeff 1), interreduced (`crates/zym-groebner/src/buchberger.rs:161-170`, `crates/zym-groebner/src/poly.rs:596-639`), then sorted **ascending** by leading monomial under the chosen order (`poly.rs:564-573`, `sort_by`). Probe (Lex, `x^2+y^2-1, x-y`) → `["y^2 - 1/2", "x - y"]` (note the rational coefficient from monic normalization). **F_p** output coefficients are canonical residues in `[0, p)`: over `F_7` the same ideal gives `["x + 6*y", "y^2 + 3"]` (i.e. `x - y`, `y^2 - 4`). **Restriction**: every symbol occurring in `polys` must be one of `vars`; a parameter such as `a` in `x^2 - a` yields `Err(ZymError::Groebner("NonPolynomial"))`. A non-symbol var → `ZymError::Value("expected a symbol, got ...")`; a transcendental poly → `Groebner("NonPolynomial")`; no arena headroom → `ZymError::CapacityExceeded`. |

### Linear algebra

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `det` (symbolic) | `Matrix` | `m.det()` (`crates/zym/src/matrix.rs:315`) or fallible `m.try_det()` (`matrix.rs:321`) | supported | Panics on non-square; `0x0` → `1`, `1x1` → the entry. `Matrix::new(&ctx, vec![vec![a,b],vec![c,d]])` → `a*d - b*c` after `.simplify()`. |
| `det` (integer) | `IntMatrix` | `m.det() -> Option<BigInt>` (`matrix.rs:1031`); `m.det_i64() -> Option<i64>` (`matrix.rs:1036`) | supported | `None` for non-square. `[[3,2],[1,4]]` → `10`. |
| `solve_linear` | `Matrix` + rhs | `m.solve(&[Expr]) -> Result<Vec<Expr>, ZymError>` (`matrix.rs:359`); `m.solve_guarded(&Matrix) -> Result<Option<GuardedSolution>, _>` (`matrix.rs:391`); `m.solve_branched(&rhs, BranchConfig::default())` (`matrix.rs:423`); `m.gauss_jordan_solve(&[Expr])` (`matrix.rs:476`) | supported | `solve` **rejects** singular/inconsistent systems (`"system has no unique solution (singular or inconsistent)"`) and silently divides by pivots otherwise — probe `[[a,1],[1,a]] x = [1,0]` → `[-a/(-a^2+1), 1/(-a^2+1)]` with no guards. `solve_guarded` returns `GuardedSolution { solution: Vec<Expr>, non_degeneracy: Vec<Expr> }` — same system → guards `["a^2 - 1"]`. `rhs` for the guarded/branched forms must be an `n x 1` `Matrix`. |
| `hnf` | `IntMatrix` | `let (h, u) = m.hnf();` (`matrix.rs:1041`) → `zym_linalg::hnf` | supported | **Row** HNF with `H = U*A`; strictly increasing pivot columns, positive pivots, entries below a pivot zero, entries above reduced mod the pivot into `[0, pivot)`; `U` unimodular (`crates/zym-linalg/src/int_forms.rs:212-228`). Non-square allowed. Probe `[[3,2],[1,4]]` → `H=[[1,4],[0,10]]`, `U=[[0,1],[-1,3]]`. |
| `snf` | `IntMatrix` | `let (s, u, v) = m.snf();` (`matrix.rs:1047`) → `zym_linalg::snf` | supported | `S = U*A*V`, `S` diagonal, non-negative diagonal entries with `d_1` dividing `d_2` dividing ... `d_r`; `U`, `V` unimodular (`int_forms.rs:980-993`). Probe → `S=[[1,0],[0,10]]`. |
| `IntMatrix` construction | nested `Vec<Vec<i64>>` | `IntMatrix::new(rows)` (`matrix.rs:971`) | supported | Entries are `i64` only. Arbitrary-precision entries need `zym::raw::zym_linalg::IntMatrix::new(rows, cols, Vec<Integer>)`, and there is **no** facade `from_raw`, so HNF/SNF on >i64 entries must stay entirely in `zym_linalg`. |

### Assumptions

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| `ask` | `Expr` + `Predicate` | **needs `zym::raw`**: `ctx.with_arena(\|a\| a.ask(e.raw_id(), pred))` → `zym_core::assumptions::Predicate` / `Tri` (`crates/zym-core/src/assumptions.rs:1369-1378`) | partial | No facade method. Import as `use zym::raw::zym_core::{Predicate, Tri};` (as `crates/zym/tests/facade_suite.rs:1542-1543` does). **Exact enum names** — `Predicate::{Real, Complex, Integer, Rational, Positive, NonNegative, Negative, NonPositive, NonZero, Finite, Even, Odd, Zero}` (`assumptions.rs:206-220`); result `Tri::{True, False, Unknown}` (`assumptions.rs:266-270`). `Tri::Unknown` is never conflated with `True`. Probe: positive symbol → `ask(Real)=True`, `ask(Negative)=False`, `ask(Integer)=Unknown`. |
| `refine` | `Expr` | `e.refine()` (`expr.rs:373`) → `zym_rules::refine` | supported | Uses `Arena::ask` on **symbol attributes**, not the ambient assumption stack; `Unknown` never licenses a rewrite (`crates/zym-rules/src/refine.rs:1-27`). Probe: positive `u` → `sqrt(u^2)` → `u`; integer `y` → `abs(y)`; a symbol registered before any assumption keeps `sqrt(w^2)`. |
| assumption scopes | `Assumptions` bits | `ctx.assumptions_guard(bits)` (`context.rs:594`) / `ctx.with_assumptions(bits, \|c\| ...)` (`context.rs:610`) / `ctx.assume(bits)` (`context.rs:551`) / `ctx.assume_positive(&sym)` etc. (`context.rs:565-582`) | supported | `Assumptions` bits: `NONE, REAL, COMPLEX, INTEGER, RATIONAL, POSITIVE, NONNEGATIVE, NEGATIVE, NONPOSITIVE, NONZERO, FINITE, EVEN, ODD, ZERO, ALL` (`crates/zym-core/src/assumptions.rs:24-42`), re-exported as `zym::Assumptions` (`crates/zym/src/lib.rs:123`). **Gotchas**: (a) `assume_positive(&x)` ignores its argument and applies the bit **context-wide** (`context.rs:557-561`) — probe: `ctx.assumptions()` shows the closed set after `assume_positive(&x)`; (b) symbol attributes are immutable after first registration, so a pre-existing symbol makes a later `with_assumptions` + `try_symbol` return `Err("symbol \`z\` is already registered with assumptions none; ...")`; (c) only symbols interned *inside* the scope get the bits — a symbol created earlier is unaffected even while the scope is open. |

### Construction, probes and normalization

| op | input shape | exact call chain | status | notes |
|---|---|---|---|---|
| matrix from infix entries | `&[&[&str]]` | `Matrix::new(&ctx, rows)` (`matrix.rs:76`) with each cell `ctx.parse(cell)?`; flat form `Matrix::from_flat(&ctx, r, c, entries)` (`matrix.rs:94`) | supported | No string-taking constructor exists; parse each entry first. `Matrix::new(&ctx, vec![])` builds `0x0`; ragged/empty rows → `ZymError::Shape`. `Matrix::eye(&ctx, n)` / `Matrix::zeros(&ctx, r, c)` for structured inputs. |
| variable lists | `"x y z"` or comma-separated | `ctx.symbols("x y")` (`context.rs:307`) → `Vec<Expr>`; single `ctx.symbol("x")` (`context.rs:290`) | supported | Splits on any whitespace or `,` (`context.rs:184-188`). Order is preserved; it is the generator order for `groebner`/`solve_system`. |
| assumptions "map" | name → bits | one `ctx.with_assumptions(bits, \|c\| c.symbol(name))` per name (`context.rs:610`) | supported | There is no map-taking API. Separate scopes give per-symbol attributes that persist after the scope closes — probe: `x` positive + `y` integer registered in two scopes; `ask(x, Integer) = Unknown`, `ask(y, Integer) = True`, and `refine` acts on each independently. Nesting scopes unions the bits, so do not nest when you want disjoint attribute sets. |
| complex probe | `Expr` + `(symbol → point)` | `e.subs(&[(s, ctx.i() * &w)]).subs(&[(w, point)]).evalf_complex()` | supported | `Expr::subs` keys **must be single symbols** — it panics with `expected a single symbol, got \`sin(x)\`` otherwise (`expr.rs:1063-1072`, verified with `catch_unwind`); use `e.xreplace(&[(subexpr, repl)])` (`expr.rs:665`) for structural replacement. Substitution is simultaneous, not sequential (`x + y` with `{x→y, y→0}` → `y`). |
| numeric points | rational / decimal / float / Complex | exact rational `ctx.rat(1, 2)` (`context.rs:362`) or `ctx.parse("1/2")`; decimal `ctx.parse("0.5")` **is the exact rational `1/2`** (`crates/zym-syntax/src/num.rs`, `crates/zym-syntax/src/lib.rs:54-58`); `f64` leaf via `ctx.float(0.5)` (`context.rs:371`) or `ctx.parse("float(0.5)")`; complex leaf `ctx.parse("Complex(1, 2)")` | supported | Probe: `1/(1+s)` at `s = i/2` → `[0.8, -0.4]`; at `s = i*float(1.0)` → `[0.5, -0.5]`; `Complex(1,2)` evaluates to `[1.0, 2.0]`. |
| `evalf_complex` | ground `Expr` | `e.evalf_complex() -> Result<[f64; 2], ZymError>` (`expr.rs:832`) | supported | Errors on any free symbol: `"evalf() needs an expression without free symbols"` (`expr.rs:836-839`). `e.evalf()` (`expr.rs:821`) additionally errors when the imaginary part is non-zero. Batched alternative: `ctx.compile(&[h], &[s], &params)?.create_complex_session(n)` then `sess.var_mut(0)[k] = [re, im]; sess.run_params(&p)?; sess.out(0)` (`crates/zym/src/compiled.rs:318`, 534-552) — probe `[0.5, -0.5]`. |
| `evalf_mp` | `Expr` + `dps: u32` | `e.evalf_mp(dps)` (`expr.rs:746`); `e.evalf_mp_chop(dps, chop)` (`expr.rs:751`); `m.evalf_mp(dps)` (`matrix.rs:268`) | supported | Constants become `BigFloat` leaves, free symbols are preserved (probe `x + pi` at 25 dps → `x + 3.141592653589793238462643`). `ctx.bigfloat_str("1.380649e-23", 40)` (`context.rs:377`) builds exact decimal leaves. |
| `to_infix` | `Expr` | `e.to_infix()` (`expr.rs:246`); `e.to_infix_compact()` (`expr.rs:256`); `e.to_infix_circuit()` (`expr.rs:268`); `e.to_infix_with(&FormatConfig)` (`expr.rs:275`) | supported | `to_infix` uses `pretty_bigfloat: true` (`expr.rs:247-250`). Compact drops spaces around `+ - ,`: `(x^2 + 2*y)/(x + 1)` → `(x^2+2*y)/(x+1)`. Printer quirks to normalize against: `i` prints `I`, `-oo` prints `neginfinity`, `e` prints `e`. |
| `n_ops` | `Expr` | `e.n_ops() -> u16` (`expr.rs:733`); also `e.n_trig() -> u16` (`expr.rs:738`) | supported | Saturated `count_ops` cost stored in node metadata (`u16`, saturating). Probe: `(x+y)^3` expanded → `11`. |
| structural equality | two `Expr` | `a == b` (`expr.rs:932-936`), `a.hash64()` (`expr.rs:66`) | supported | `PartialEq` = same `Context` identity **and** same `ExprId` (the arena is hash-consed, so this is structural equality within one context). Cross-context comparison is always `false`; copy with `ctx.import_expr` (`context.rs:634`). `hash64` is the node's content hash. For algebraic zero use `e.is_zero_symbolic()` (`expr.rs:599`) or `e.rat_normal()` (`expr.rs:608`). |

---

## 2. Raw escape hatches

`zym::raw` (`crates/zym/src/lib.rs:264-274`) re-exports the nine engine crates.
Exact module paths:

| Path | What it gives you |
|---|---|
| `zym::raw::zym_core` | `Arena`, `ExprId`, `Op`, `ExtKind`, `FunKind`, `ConstId`, `RegionKind`, `SymbolId`, `Predicate`, `Tri`, `Assumptions`, `BigVal`, `Coeff8`. Methods used here: `Arena::ask` (`crates/zym-core/src/assumptions.rs:1369`), `Arena::symbol_with_assumptions` (`:1355`), `Arena::symbol_assumptions` (`:1361`). |
| `zym::raw::zym_poly` | `MPoly`, `NmodMPoly`, `MPolyCtx`, `Ordering::{Lex, DegLex, DegRevLex}` (`crates/zym-poly/src/ctx.rs:20-24`), `MPoly::from_dag` (`crates/zym-poly/src/mpoly.rs:308`), `MPoly::to_dag` (`:648`), `resultant` (`crates/zym-poly/src/resultant.rs:1757`), `resultant_univariate` (`:1823`), `discriminant`, `subresultants`, `numerical_roots_mp`, `numerical_roots_mp_coeffs`, `evalf_mp_full`, `root_approx`, `PolyError`. |
| `zym::raw::zym_factor` | `gcd`, `gcd_with_info`, `gcd_brown`, `gcd_zippel`, `GcdOutcome`, `GcdAlgorithm` (`crates/zym-factor/src/lib.rs:44-47`), `factor_multivariate_z`, `Factorization`, `FactorExt`, `factor_squarefree`, `roots`. |
| `zym::raw::zym_groebner` | `MonomialOrder` (`crates/zym-groebner/src/monomial.rs:17`), `groebner_basis_expr_with_vars` (`crates/zym-groebner/src/expr.rs:261`), `groebner_basis_expr_fp_with_vars` (`:291`), `normal_form_expr`, `ideal_membership_expr`, `eliminate_expr`, `solve_poly_system_expr`, `GroebnerError`. |
| `zym::raw::zym_linalg` | `IntMatrix` (+ `IntMatrix::new(rows, cols, Vec<Integer>)`, `crates/zym-linalg/src/int_forms.rs:31`), `hnf` (`:218`), `snf` (`:982`), `lll`, `sym_det`, `sym_solve`, `sym_rref`, `sym_inv`, `SymMatrix`, `charpoly`, `IntFormsError`, `LinalgError`. |
| `zym::raw::zym_rules` | `solve_linear_system` (used by `crates/zym/tests/algebra_facade.rs:157-158` for linear systems above 3 symbolic unknowns), `solve_expr`, `poly_coeffs`, `factor_list`, `roots_with_multiplicity`, `rat_normal`, `subs`, `xreplace`, `refine`, `CancelStatus`, `ParametricSolveError`. |
| `zym::raw::zym_calculus` | `Direction` (`crates/zym-calculus/src/lib.rs:34`), `series`, `series_terms`, `series_struct`, `remove_o`, `limit`, `integrate`, `definite_integrate`, `summation`, `gosper_sum`, `CalculusError`. |
| `zym::raw::zym_syntax` | `parse_infix`, `parse_infix_with_config`, `format_infix`, `format_infix_with_config`, `ParseConfig`, `FormatConfig`, `DisplayOrder`, `LatexConfig`. |
| `zym::raw::zym_jit` | `compile_multi`, `SkeletonCache`, `CompileConfig`, `WgslProfile`, `JitError`. |
| `zym::raw::zym_circuit` | circuit engines (`Netlist`, `NonlinearNetlist`, `SparseAcPlan`, ...). |

Facade handles into the same arena (no `raw` import needed):
`ctx.with_arena(f)` / `ctx.with_arena_mut(f)` (`context.rs:266`/`:274`),
`ctx.wrap_raw(id)` (`context.rs:245`), `Expr::raw_id()` (`expr.rs:55`),
`IntMatrix::raw()` (`matrix.rs:1065`), and `zym::mp::*`
(`crates/zym/src/lib.rs:81-86`, includes `dps_to_prec`, `BigFloat`, `BigComplex`,
`evalf_mp_full`, `numerical_roots_mp`, `root_approx`).

### Ops in this corpus that need `zym::raw`

1. **`gcd`** — no facade method; `zym::raw::zym_poly` + `zym::raw::zym_factor`.
2. **`resultant`** — no facade method; `zym::raw::zym_poly`.
3. **`ask`** — no facade method; `zym::raw::zym_core::{Predicate, Tri}`.
4. **`numerical_roots_mp`** (standalone) — the function is on `zym::mp`, but the
   polynomial argument is a `zym::raw::zym_poly::MPoly`.
5. **`hnf` / `snf` / `det` on arbitrary-precision integer matrices** — the
   facade `IntMatrix` only constructs from `i64` and cannot wrap a raw matrix
   back, so >i64 entries must stay in `zym::raw::zym_linalg`.

Everything else in the table is reachable through `zym::prelude::*` alone.

---

## 3. Construction notes for the runner

* **Matrices from infix strings** — there is no `Matrix::parse`; build the
  nested `Vec<Vec<Expr>>` yourself:
  `let rows = text_rows.iter().map(|r| r.iter().map(|c| ctx.parse(c)).collect::<Result<Vec<_>,_>>()).collect::<Result<Vec<_>,_>>()?; let m = Matrix::new(&ctx, rows)?;`
  (`matrix.rs:76-91`). Empty `rows` gives `0x0`; ragged rows give
  `ZymError::Shape`. For a flat list use `Matrix::from_flat` (`matrix.rs:94`).
* **Variable lists** — `ctx.symbols("x y z")` (`context.rs:307`) splits on
  whitespace/commas and keeps order. That order is the generator order for
  `groebner` and `solve_system`, and for the raw `MPoly` routes it is the index
  space used by `resultant`'s `var` argument.
* **Assumptions** — there is no map API. Register each symbol inside its own
  `with_assumptions(bits, |c| c.symbol(name))` (`context.rs:610`); attributes
  are frozen at first registration and outlive the scope. `assumptions_guard`
  (`context.rs:594`) is the RAII form. `assume_positive`/`assume_real`/... are
  context-wide and ignore their `&Expr` argument. `refine` reads symbol
  attributes only, so a symbol must be interned while the bits are active.
* **Gröbner input hygiene** — all symbols in `polys` must appear in `vars`
  (parameters are rejected as `NonPolynomial`); `vars` must be single symbols;
  the result is monic and sorted ascending by leading monomial, and F_p
  coefficients are residues in `[0, p)`.
* **Complex probes** — substitute the probe symbol with `ctx.i() * w` and then
  substitute `w` with an exact point (`ctx.rat`, a parsed decimal such as
  `"0.5"` which is exact `1/2`, `ctx.float`, or a `Complex(re, im)` literal) and
  call `evalf_complex()`. Keys of `subs` must be symbols; use `xreplace` for
  subexpressions. `evalf_complex` refuses expressions with free symbols.
* **Canonical strings** — `to_infix()` for display, `to_infix_compact()` when
  whitespace must be normalized away, `n_ops()` for cost. `i` prints `I`,
  `-oo` prints `neginfinity`. Compare structurally with `==` only inside one
  context (hash-consed ids); use `hash64()` for content hashes and
  `is_zero_symbolic()` / `rat_normal()` for algebraic-zero checks.

## 4. Honest limitations of this map

* `cargo test` was **not** run; the suite was only type-checked
  (`cargo check -p zym --tests`). The behavior quotes above come from the probe
  binary and from the source, not from the repo's tests.
* `apart` and `poly_nroots` are recorded as `partial` because of the concrete
  boundaries reproduced in the probes (parametric numerator; extra free
  symbols). Other simplifiers were spot-checked, not exhaustively characterized.
* `gcd`, `resultant`, `ask` and standalone `numerical_roots_mp` are recorded as
  `partial` **only** because the facade does not wrap them; the engine domain
  itself is complete.
