# Oracle environment for the Zym golden corpus

Date: 2026-12-04. Host: Linux 6.18.58.1-microsoft-standard-WSL2 x64, Python
3.14.4. Repo: `/home/todd/Code/zym` (working tree with unrelated uncommitted
changes left untouched).

Scope: 29 Zym-relevant ops — `expand`, `cancel`, `factor`, `factor_list`,
`gcd`, `resultant`, `simplify`, `trigsimp`, `fu`, `powsimp`, `radsimp`,
`sqrtdenest`, `apart`, `together`, `diff`, `series`, `limit`, `integrate`,
`definite_integrate`, `sum`, `solve`, `roots`, `nroots`, `groebner`, `det`,
`solve_linear`, `hnf`, `snf`, `ask`.

Method: every status in §2 was produced by a smoke call run in this session on
a tiny, unambiguous input; §9 lists the exact commands and the observed
outputs. GPL/LGPL/source-available engines (FLINT, GiAC, GiNaC, msolve,
Symbolica) were used strictly as black boxes over pure mathematical
expression strings. No test source, and no source of those projects, was read
or copied. The source read for this environment report was SymPy's and
SymEngine's license files and SimpliPy's MIT source (to find its public API);
the corpus extractor (``extract_sympy.py``, added later) also reads SymPy's
BSD-3-Clause test modules for expression strings only. No source from a
GPL/LGPL/source-available project is read by the harvest.

## 0. TL;DR

* **SymPy 1.14.0 is the primary oracle: 29/29 ops pass.**
* **GiAC 2.1.0 (`icas`) is the second full-coverage oracle: 28/29 ops pass**
  (no `ask`), using mapped command names (`tsimplify`, `partfrac`, `proot`,
  `gbasis`, `ihermite`, `ismith`, ...).
* **python-flint 0.9.0** is a structured polynomial/matrix oracle (no infix
  parser): factor/factor_list, gcd, resultant, det, solve_linear, hnf, snf,
  groebner, nroots, plus polynomial-only diff/series/integrate/roots.
* **msolve 0.11.0** is a Groebner/zero-dimensional-solve oracle only.
* **SymEngine 0.15.0** covers 6 ops (expand, simplify, diff, series, det,
  solve_linear); it has no factor/gcd/resultant/integrate/limit/solve.
* **ginacsympy 1.0.7** covers 12 ops, but its `integrate`, `limit`, `solve`
  and `apart` return **wrong or empty answers** on the smoke inputs — do not
  use those four.
* **SimpliPy 0.15.0-dev.2** covers `simplify` only, and only partially (its
  learned AC rewrite does not reduce `sin(x)^2+cos(x)^2`).
* **Symbolica is unavailable by license**: License.md §4(4) forbids using it
  as a behavioral oracle for a Competing Product, and Zym is a CAS.
* **Alkahest is unavailable**: no prebuilt extension, and the offline Cargo
  build fails because `cudarc` is absent from the local registry.

## 1. Environment and licensing

| Oracle | Version | Path | License | Status |
|---|---|---|---|---|
| SymPy | 1.14.0 | `python3 -c "import sympy"` (user site-packages) | BSD-3-Clause (`~/Code/sympy/LICENSE`) | available, full |
| SymEngine | 0.15.0 | `python3 -c "import symengine"` | MIT (`~/Code/symengine/LICENSE`) | available, narrow |
| python-flint | 0.9.0 | `python3 -c "import flint"` | python-flint MIT; FLINT GPL-3 (`~/Code/flint/COPYING`) | available, structured; black-box |
| GiAC | 2.1.0 | `/home/todd/Code/giac-2.1.0/src/icas` | GPL-3.0+ (icas banner) | available, full; black-box |
| ginacsympy | 1.0.7 | `python3 -c "import ginacsympy"` | GiNaC GPL family | available, narrow; black-box |
| msolve | 0.11.0 | `/tmp/msolve-install/bin/msolve` | GPL-2.0 (`~/Code/msolve-0.11.0/COPYING`) | available, Groebner/solve; black-box |
| SimpliPy | 0.15.0-dev.2 | `~/Code/simplipy` + built `lib_core.so` | MIT (`~/Code/simplipy/LICENSE`) | available, `simplify` only |
| Symbolica | 3.0.2 source | `~/Code/symbolica` | Source-Available License 1.0 | **unavailable (license)** |
| Alkahest | 3.14.0 | `~/Code/alkahest` | Apache-2.0 | **unavailable (build)** |

Python versions were verified in one process:

```
sympy 1.14.0
symengine 0.15.0
flint 0.9.0
ginacsympy 1.0.7
gmpy2 2.3.2
mpmath 1.3.0
```

## 2. Capability matrix

`✓` = smoke call passed with the recipe in §3–§7. `~` = partial or
domain-limited; read the oracle section before using. `—` = no such entry
point / not applicable (in particular, FLINT and msolve take structured
polynomial input, not arbitrary expressions).

| op | SymPy | SymEngine | FLINT | GiAC | GiNaC | msolve | SimpliPy |
|---|---|---|---|---|---|---|---|
| `expand` | ✓ | ✓ | — | ✓ | ✓ | — | — |
| `cancel` | ✓ | — | — | ✓ | ✓ | — | — |
| `factor` | ✓ | — | ✓ | ✓ | ✓ | — | — |
| `factor_list` | ✓ | — | ✓ | ✓ | — | — | — |
| `gcd` | ✓ | — | ✓ | ✓ | ✓ | — | — |
| `resultant` | ✓ | — | ✓ | ✓ | ✓ | — | — |
| `simplify` | ✓ | ✓ | — | ✓ | ✓ | — | ~ |
| `trigsimp` | ✓ | — | — | ✓ | ~ | — | — |
| `fu` | ✓ | — | — | ✓ | — | — | — |
| `powsimp` | ✓ | — | — | ✓ | — | — | — |
| `radsimp` | ✓ | — | — | ✓ | — | — | — |
| `sqrtdenest` | ✓ | — | — | ✓ | — | — | — |
| `apart` | ✓ | — | — | ✓ | — | — | — |
| `together` | ✓ | — | — | ✓ | ✓ | — | — |
| `diff` | ✓ | ✓ | ~ | ✓ | ✓ | — | — |
| `series` | ✓ | ✓ | ~ | ✓ | ✓ | — | — |
| `limit` | ✓ | — | — | ✓ | ~ | — | — |
| `integrate` | ✓ | — | ~ | ✓ | — | — | — |
| `definite_integrate` | ✓ | — | — | ✓ | ~ | — | — |
| `sum` | ✓ | — | — | ✓ | — | — | — |
| `solve` | ✓ | — | — | ✓ | — | ✓ | — |
| `roots` | ✓ | — | ~ | ✓ | — | — | — |
| `nroots` | ✓ | — | ✓ | ✓ | ✓ | ~ | — |
| `groebner` | ✓ | — | ✓ | ✓ | — | ✓ | — |
| `det` | ✓ | ✓ | ✓ | ✓ | ✓ | — | — |
| `solve_linear` | ✓ | ✓ | ✓ | ✓ | ✓ | — | — |
| `hnf` | ✓ | — | ✓ | ✓ | — | — | — |
| `snf` | ✓ | — | ✓ | ✓ | — | — | — |
| `ask` | ✓ | — | — | — | — | — | — |

Notes on the `~` cells:

* FLINT `diff`/`series`/`integrate`/`roots` are polynomial-only:
  `fmpz_poly.derivative`, `fmpq_series`, `fmpq_poly.integral`, and
  `fmpz_poly.roots` (rational roots only; `real_roots` raises
  `NotImplementedError` in 0.9.0).
* GiNaC `trigsimp` is only `simplify` (it does reduce the smoke identity);
  there is no Fu/trig algorithm. `limit` works for rational cancellation
  (`(x^2-1)/(x-1)` at 1 → `1+x`) but returns **0** for `sin(x)/x` at 0.
  `definite_integrate` works for `exp(x)` on `[0,1]` but returns `x^2`
  unevaluated for `x^2` on `[0,1]`.
* msolve `nroots` is real-root isolation only (no complex roots).
* SimpliPy `simplify` is a learned AC rewrite; it returns `cos(x)^2+sin(x)^2`
  unchanged.

## 3. SymPy — primary oracle

**Protocol:** in-process Python. Per-case subprocess is the simplest safe
form; a persistent worker reading JSONL is the throughput form.

```sh
python3 -c "import sympy as sp; x=sp.Symbol('x'); print(sp.factor(x**4-1))"
# (x - 1)*(x + 1)*(x**2 + 1)
```

Expression input: **`sp.sympify(s)` handles `^` as exponent** (verified:
`sp.sympify('x^2-1')` → `x**2 - 1`). `sp.parsing.sympy_parser.parse_expr(s)`
does **not** by default (verified: `TypeError: unsupported operand type(s) for
^: 'Symbol' and 'One'`); use `sympify`, or `parse_expr(s, convert_xor=True)`.

Exact call per op (all executed in this session):

| op | call | smoke output |
|---|---|---|
| `expand` | `sp.expand((x+y)**3)` | `x**3 + 3*x**2*y + 3*x*y**2 + y**3` |
| `cancel` | `sp.cancel((x**2-1)/(x-1))` | `x + 1` |
| `factor` | `sp.factor(x**4-1)` | `(x - 1)*(x + 1)*(x**2 + 1)` |
| `factor_list` | `sp.factor_list(x**4-1)` | `(1, [(x - 1, 1), (x + 1, 1), (x**2 + 1, 1)])` |
| `gcd` | `sp.gcd(x**2-1, x**2-2*x+1)` | `x - 1` |
| `resultant` | `sp.resultant(x**2-1, x**3-1, x)` | `0` |
| `simplify` | `sp.simplify(sin(x)**2+cos(x)**2)` | `1` |
| `trigsimp` | `sp.trigsimp(sin(x)**2+cos(x)**2)` | `1` |
| `fu` | `sp.fu(sin(x)**2+cos(x)**2)` | `1` |
| `powsimp` | `sp.powsimp(x**a*x**b)` | `x**(a + b)` |
| `radsimp` | `sp.radsimp(1/(sqrt(2)+1))` | `-1 + sqrt(2)` |
| `sqrtdenest` | `sp.sqrtdenest(sqrt(3+2*sqrt(2)))` | `1 + sqrt(2)` |
| `apart` | `sp.apart(1/(x**2-1), x)` | `-1/(2*(x + 1)) + 1/(2*(x - 1))` |
| `together` | `sp.together(1/x+1/(x+1))` | `(2*x + 1)/(x*(x + 1))` |
| `diff` | `sp.diff(x**3*sin(x), x)` | `x**3*cos(x) + 3*x**2*sin(x)` |
| `series` | `sp.series(1/(1-x), x, 0, 5)` | `1 + x + x**2 + x**3 + x**4 + O(x**5)` |
| `limit` | `sp.limit(sin(x)/x, x, 0)` | `1` |
| `integrate` | `sp.integrate(x*exp(x), x)` | `(x - 1)*exp(x)` |
| `definite_integrate` | `sp.integrate(x**2, (x,0,1))` | `1/3` |
| `sum` | `sp.summation(k, (k,1,n))` | `n**2/2 + n/2` |
| `solve` | `sp.solve(x**2-3*x+2, x)` | `[1, 2]` |
| `roots` | `sp.roots(x**2-3*x+2)` | `{2: 1, 1: 1}` |
| `nroots` | `sp.nroots(x**2-2)` | `[-1.41421356237310, 1.41421356237310]` |
| `groebner` | `sp.groebner([x**2+y**2-1, x-y], x, y)` | `GroebnerBasis([x - y, 2*y**2 - 1], x, y, domain='ZZ', order='lex')` |
| `det` | `sp.Matrix([[1,2],[3,4]]).det()` | `-2` |
| `solve_linear` | `sp.linsolve([x+y-3, x-y-1], x, y)` | `{(2, 1)}` |
| `hnf` | `sp.matrices.normalforms.hermite_normal_form(sp.Matrix([[2,1],[0,3]]))` | `Matrix([[2, 1], [0, 3]])` |
| `snf` | `sp.matrices.normalforms.smith_normal_form(sp.Matrix([[2,0],[0,3]]))` | `Matrix([[1, 0], [0, 6]])` |
| `ask` | `sp.ask(sp.Q.positive(x), sp.Q.positive(x))` | `True` |

Note: `Matrix` has **no** `.hermite_normal_form()` / `.smith_normal_form()`
methods in 1.14.0 (verified `hasattr` → `False`); import the functions from
`sympy.matrices.normalforms`.

Normalization: `str()` uses `**`, `*`, rationals as `1/2`. Compare exact ops
by canonical polynomial dictionaries; compare rewrite ops by
`sp.simplify(a-b) == 0`; strip `O(...)` from series (or use
`expr.removeO()`); sort `solve`/`roots`; round `nroots` to 15 digits.

Timeout: `signal.setitimer(signal.ITIMER_REAL, 30)` with a handler raising
`TimeoutError`; a supervisor kills the worker at 60 s and restarts it.

## 4. SymEngine — narrow fast oracle

**Protocol:** in-process Python.

```sh
python3 -c "import symengine as se; x,y=se.symbols('x y'); print(se.expand(se.sympify('(x+y)^3')))"
# 3*x*y**2 + 3*x**2*y + x**3 + y**3
```

Proven ops (all executed):

| op | call | smoke output |
|---|---|---|
| `expand` | `se.expand((x+y)**3)` | `3*x*y**2 + 3*x**2*y + x**3 + y**3` |
| `simplify` | `(sin(x)**2+cos(x)**2).simplify()` | `1` |
| `diff` | `se.diff(x**3*sin(x), x)` | `3*x**2*sin(x) + x**3*cos(x)` |
| `series` | `se.series(1/(1-x), x, 0, 5)` | `1 + x + x**2 + x**3 + x**4` |
| `det` | `se.Matrix([[1,2],[3,4]]).det()` | `-2` |
| `solve_linear` | `se.linsolve([x+y-3, x-y-1], [x,y])` | `(2, 1)` |

There is **no** `se.factor`, `se.gcd`, `se.resultant`, `se.integrate`,
`se.limit`, `se.solve`, `se.roots`, `se.nroots`, `se.groebner`, `se.ask`, and
no `se.simplify` function (only the `Expr.simplify()` method). `se.linsolve`
takes two iterables (equations, symbols); `se.linsolve(A, b)` with matrices
fails with `TypeError`.

Normalization: `str()` term order differs from SymPy
(`3*x*y**2 + 3*x**2*y + x**3 + y**3`); convert with `sp.sympify(str(e))` and
compare via SymPy. `series` returns a truncated polynomial with no `O` term.

## 5. python-flint — structured polynomial / matrix oracle

**Protocol:** in-process Python, structured inputs only. There is no infix
parser: polynomials are coefficient lists (low degree first), matrices are
list-of-lists, multivariate polynomials are built from a context.

```python
from flint import *
p = fmpz_poly([-1,0,0,0,1])                 # x^4 - 1
print(p.factor())                            # (1, [(x + 1, 1), (x + (-1), 1), (x^2 + 1, 1)])
print(fmpz_mat([[1,2],[3,4]]).det())         # -2
ctx = fmpz_mpoly_ctx.get(["x","y"], Ordering.lex)
x, y = ctx.gens()
print((x**2 + y**2 - 1).factor())
print(fmpz_mpoly_vec([x**2+y**2-1, x-y], ctx).buchberger_naive().autoreduction())
```

Proven ops (all executed):

| op | call | smoke output |
|---|---|---|
| `factor` / `factor_list` | `fmpz_poly([-1,0,0,0,1]).factor()` | `(1, [(x + 1, 1), (x + (-1), 1), (x^2 + 1, 1)])` |
| `gcd` | `fmpz_poly([-1,0,0,0,1]).gcd(fmpz_poly([1,-2,1]))` | `x + (-1)` |
| `resultant` | `fmpz_poly([-1,0,0,0,1]).resultant(fmpz_poly([-1,0,0,1]))` | `0` |
| `diff` (poly) | `fmpz_poly([-1,0,0,0,1]).derivative()` | `4*x^3` |
| `series` (poly) | `fmpq_series([1,1,1,1,1])` | `1 + x + x^2 + x^3 + x^4 + O(x^10)` |
| `integrate` (poly) | `fmpq_poly([-1,0,0,0,1]).integral()` | `1/5*x^5 + (-1)*x` |
| `roots` (rational) | `fmpz_poly([-1,0,0,0,1]).roots()` | `[(-1, 1), (1, 1)]` |
| `nroots` | `fmpz_poly([-2,0,1]).complex_roots()` | `[([-1.414... +/- ...], 1), ([1.414... +/- ...], 1)]` |
| `groebner` | `fmpz_mpoly_vec([x**2+y**2-1, x-y], ctx).buchberger_naive().autoreduction()` | `[2*y^2 - 1, x - y]` (`is_groebner()` → `True` after autoreduction) |
| `det` | `fmpz_mat([[1,2],[3,4]]).det()` | `-2` |
| `solve_linear` | `fmpq_mat([[1,1],[1,-1]]).solve(fmpq_mat([[3],[1]]))` | `[2]` / `[1]` |
| `hnf` | `fmpz_mat([[2,1],[0,3]]).hnf()` | `[2, 1]` / `[0, 3]` |
| `snf` | `fmpz_mat([[2,0],[0,3]]).snf()` | `[1, 0]` / `[0, 6]` |
| `nmod_poly.factor` | `nmod_poly([1,0,0,1], 7).factor()` | `(1, [(x + 1, 1), (x + 2, 1), (x + 4, 1)])` |

Traps verified in this session:

* `fmpz_poly.real_roots()` and `fmpq_poly.real_roots()` raise
  `NotImplementedError: Real roots are not supported for this polynomial` in
  0.9.0; use `complex_roots()` for numeric roots.
* `fmpz_poly` has **no** `.integral()` (only `fmpq_poly` does).
* `fmpz_mod_poly([...], fmpz_mod_ctx(7)).factor()` raises a bare `TypeError`;
  `nmod_poly([...], 7).factor()` works.
* `fmpz_mpoly_ctx.get(2, Ordering.lex)` fails; the working constructor is
  `fmpz_mpoly_ctx.get(["x","y"], Ordering.lex)`.
* `fmpz_mpoly_vec(...).buchberger_naive()` returns a non-reduced basis and
  `is_groebner()` on it is `False`; call `.autoreduction()` first, then
  `is_groebner()` is `True`.
* No `cancel`, `simplify`, `apart`, `together`, `limit`, `sum`, `solve`,
  `ask`, or any transcendental expression support.

Normalization: compare `fmpz_poly`/`fmpq_poly` by `.coeffs()` (low-to-high);
matrices by `.tolist()`; multivariate by `.terms()`/`.to_dict()`; factor
results by expanding the product and comparing to the input; Groebner bases
by monic-normalizing and sorting. `complex_roots()` returns `(acb, mult)`
pairs; extract `.mid()`/`float()` and sort by real then imaginary part.

## 6. ginacsympy (GiNaC) — narrow symbolic oracle

**Protocol:** in-process Python. **There is no string parser.**
`g.symbol("x^2-1")` creates an *atomic symbol whose name is the string*
(verified: `g.nops(g.symbol("x^2-1")) == 0`), so every earlier-looking result
on such an object is meaningless. Build expressions with Python operators
from a whitelisted namespace:

```python
import ginacsympy as g
x, y = g.symbol("x"), g.symbol("y")
ns = {"x": x, "y": y, "sin": g.sin, "cos": g.cos, "exp": g.exp,
      "log": g.log, "sqrt": g.sqrt}
def E(s):
    return eval(s.replace("^", "**"), {"__builtins__": {}}, ns)
print(g.factor(E("x^4-1")))            # (-1+x)*(1+x**2)*(1+x)
print(g.gcd([E("x^2-1"), E("x^2-2*x+1")]))   # -1+x
print(g.resultant(E("x^2-1"), E("x^3-1"), x)) # 0
print(g.simplify(E("sin(x)^2+cos(x)^2")))     # 1
print(g.diff(E("x^3*sin(x)"), x))             # x**3*cos(x)+3*sin(x)*x**2
print(g.series(E("1/(1-x)"), x, 5))           # 1+1*x+1*x**2+1*x**3+1*x**4+Order(x**5)
print(g.lsolve([E("x+y-3"), E("x-y-1")], [x,y]))  # {x==2,y==1}
print(g.matrix([[1,2],[3,4]]).determinant())  # -2
print(g.fsolve(E("x^2-2"), x, 1, 2))          # 1.414213562373095
```

Proven ops (all executed): `expand`, `cancel` (via `simplify`), `factor`,
`gcd` (takes a **Python list** of expressions), `resultant`, `simplify`,
`together` (via `simplify`; returns a factored denominator), `diff`, `series`,
`solve_linear` (`lsolve`), `det` (`matrix.determinant()`), `nroots`
(`fsolve`, real roots only, needs a bracket).

**Do not use these four** — observed wrong/empty answers:

| op | call | observed | correct |
|---|---|---|---|
| `integrate` | `g.integrate(x**2, x)` | `x*x**2` | `x**3/3` |
| `integrate` | `g.integrate(1/x, x)` | `x*x**(-1)` | `log(x)` |
| `integrate` | `g.integrate(x*exp(x), x)` | `x*exp(x)` | `(x-1)*exp(x)` |
| `solve` | `g.solve([x**2-3*x+2], [x])` | `{}` | `{1, 2}` |
| `limit` | `g.limit(sin(x)/x, x, 0)` | `0` | `1` |
| `apart` | `g.apart(1/(x**2-1), x)` | `(1+x)**(-1)*(-1+x)**(-1)` | partial fractions |

`g.limit((x**2-1)/(x-1), x, 1)` → `1+x` is correct, so `limit` is partial,
not wholly broken. `g.integrate(sin(x), x)` → `-cos(x)` and
`g.integrate(exp(x), x)` → `exp(x)` are correct, so `integrate` is partial in
the same way. The safe rule is: **exclude `integrate`, `limit`, `solve`,
`apart` from the harvest.**

Absent: `factor_list`, `roots`, `sum`, `groebner`, `hnf`, `snf`, `ask`,
`powsimp`, `radsimp`, `sqrtdenest`, `fu`, `trigsimp` (as a dedicated
algorithm). `g.symbol(sympy_expr)` does not convert SymPy objects (expects a
`str`), so there is no SymPy→GiNaC bridge.

Normalization: `str()` uses `**`; factor order differs; compare via
`g.expand(a-b)` and, for a second opinion, `sp.simplify(sp.sympify(str(a-b)))`.
`series` includes `Order(x**5)`; strip it. `lsolve` returns a dict
`{x==2,y==1}`. `fsolve` returns a float.

## 7. GiAC 2.1.0 (`icas`) — full-coverage subprocess oracle

**Protocol:** subprocess per case, stdin command, `timeout`. Startup measured
at **0.059 s** (`time (echo '1+1;' | .../icas >/dev/null)`), so
subprocess-per-case is cheap and gives a hard per-case timeout.

```sh
printf 'factor(x^4-1);\n' | timeout --signal=TERM --kill-after=5 30 \
  /home/todd/Code/giac-2.1.0/src/icas
```

Output parsing: `icas` prints a banner, then prompt/echo lines
`0>> <cmd>;`, then the result on stdout. `// Time ...` and `print(...)`
markers go to **stderr**, not stdout. Parse the stdout block after the first
prompt line, up to the next prompt line (the final prompt `1>> ` ends the
single-case output):

```python
import re, subprocess
ICAS = "/home/todd/Code/giac-2.1.0/src/icas"
PROMPT = re.compile(r"^\d+>> ")
def giac(cmd, timeout=30):
    p = subprocess.run([ICAS], input=cmd + ";\n", text=True,
                       capture_output=True, timeout=timeout)
    lines = p.stdout.splitlines()
    i = next(i for i, l in enumerate(lines) if PROMPT.match(l))
    out = []
    for l in lines[i+1:]:
        if PROMPT.match(l):
            break
        if l.strip():
            out.append(l)
    return "\n".join(out)
```

Persistent batch is also possible: feed `cmd1;\ncmd2;\n...`, split stdout on
prompt lines. Verified with three commands → three result blocks plus a final
empty block. Use per-case subprocess by default because a hang in one command
would block the whole session.

Command mapping (all executed in this session):

| op | giac command | smoke output |
|---|---|---|
| `expand` | `expand((x+y)^3)` | `x^3+y^3+3*x*y^2+3*x^2*y` |
| `cancel` | `normal((x^2-1)/(x-1))` | `x+1` |
| `factor` | `factor(x^4-1)` | `(x-1)*(x+1)*(x^2+1)` |
| `factor_list` | `factors(x^4-1)` | `[x-1,1,x+1,1,x^2+1,1]` |
| `gcd` | `gcd(x^2-1, x^2-2*x+1)` | `x-1` |
| `resultant` | `resultant(x^2-1, x^3-1, x)` | `0` |
| `simplify` | `simplify(sin(x)^2+cos(x)^2)` | `1` |
| `trigsimp` | `tsimplify(sin(x)^2+cos(x)^2)` | `1` |
| `fu` | `trigsimplify(sin(x)^2+cos(x)^2)` | `1` (mapped; not the Fu algorithm) |
| `powsimp` | `simplify(x^a*x^b)` | `x^(a+b)` |
| `radsimp` | `simplify(1/(sqrt(2)+1))` | `sqrt(2)-1` |
| `sqrtdenest` | `simplify(sqrt(3+2*sqrt(2)))` | `sqrt(2)+1` |
| `apart` | `partfrac(1/(x^2-1), x)` | `1/2/(x-1)-1/2/(x+1)` |
| `together` | `normal(1/x+1/(x+1))` | `(2*x+1)/(x^2+x)` |
| `diff` | `diff(x^3*sin(x), x)` | `3*x^2*sin(x)+x^3*cos(x)` |
| `series` | `series(1/(1-x), x=0, 5)` | `1+x+x^2+x^3+x^4+x^5+x^6*order_size(x)` |
| `limit` | `limit(sin(x)/x, x, 0)` | `1` |
| `integrate` | `integrate(x*exp(x), x)` | `x*exp(x)-exp(x)` |
| `definite_integrate` | `integrate(x^2, x, 0, 1)` | `1/3` |
| `sum` | `sum(k, k, 1, n)` | `(-n-1+(n+1)^2)/2` |
| `solve` | `solve(x^2-3*x+2, x)` | `list[1,2]` |
| `roots` | `roots(x^2-3*x+2)` | `[[2,1],[1,1]]` |
| `nroots` | `proot(x^2-2)` | `[-1.41421356237,1.41421356237]` |
| `groebner` | `gbasis([x^2+y^2-1, x-y], [x,y])` | `[2*y^2-1,x-y]` |
| `det` | `det([[1,2],[3,4]])` | `-2` |
| `solve_linear` | `linsolve([x+y-3, x-y-1], [x,y])` | `[2,1]` |
| `hnf` | `ihermite([[2,4],[6,8]])` | `[[-2,1],[3,-1]],[[2,0],[0,4]]` (take the second matrix) |
| `snf` | `ismith([[2,4],[6,8]])` | `[[1,0],[3,-1]],[[2,0],[0,4]],[[1,-2],[0,1]]` (take the middle matrix) |
| `ask` | **no command** | `assume(x>0); ask(x>0)` → `x,ask(true)` (unevaluated) |

Extra verified details:

* `ihermite` returns `[U, H]`; `H` is the Hermite normal form (column-style).
  For `[[2,4],[6,8]]`, `H = [[2,0],[0,4]]`.
* `ismith` returns `[U, S, V]`; `S` is the Smith normal form. For
  `[[2,4],[6,8]]`, `S = [[2,0],[0,4]]`.
* `hnf` is **not** a giac command (`hnf(M)` is echoed unevaluated).
* `solve` returns giac's typed list `list[1,2]`; `roots` returns
  `[[root,mult],...]`; `proot` returns complex floats as `a+b*i`.
* `series` includes a `x^6*order_size(x)` tail; strip it or compare
  coefficients up to the requested order.
* Unknown functions are **returned unevaluated** (e.g. `trigsimp(...)`
  → `trigsimp(...)`, `foo(1)` → `foo(1)`), so detect `output == input` and
  mark the case unsupported. Syntax errors go to stderr. `1/0` → `infinity`,
  not an error.
* Timeout verified: `factor((x^20+x+1) % 998244353)` under
  `timeout --signal=TERM --kill-after=2 2` exits **124** (the same hang the
  giac harness README documents).

Normalization: translate giac syntax to SymPy for comparison — `^` is already
exponent; `list[...]` → `[...]`; `ln(abs(x))` → `log(abs(x))`; `infinity` →
`oo`; `i` → `I`; `order_size(x)` → drop the O-term; `1/2/(x-1)` is
`(1/2)/(x-1)`. For exact ops, compare canonical polynomial dictionaries.

## 8. msolve 0.11.0 — Groebner / zero-dimensional solve

**Build.** The existing harness script
`benchmarks/compare/harnesses/msolve/build.sh` defaults to
`/tmp/full_landscape/sysroot/env.sh`, which **does not exist** on this
machine. The local FLINT/GMP/MPFR prefix used by Alkahest works instead. The
exact commands that built and installed msolve in this session:

```sh
export PKG_CONFIG_PATH=/home/todd/.cache/alkahest-deps/prefix/lib/pkgconfig
export CFLAGS="-O2 -I/home/todd/.cache/alkahest-deps/prefix/include"
export LDFLAGS="-L/home/todd/.cache/alkahest-deps/prefix/lib -Wl,-rpath,/home/todd/.cache/alkahest-deps/prefix/lib"
mkdir -p /tmp/msolve-build && cd /tmp/msolve-build
/home/todd/Code/msolve-0.11.0/configure --prefix=/tmp/msolve-install
make -j4 && make install
```

Result: `/tmp/msolve-install/bin/msolve` (configure rc=0, make rc=0,
install rc=0). `ldd` resolves `libflint.so.25`, `libgmp.so.10`,
`libmpfr.so.6` from `/home/todd/.cache/alkahest-deps/prefix/lib`, and
`libneogb.so.4` from `/tmp/msolve-install/lib`.

**Protocol:** subprocess per case; input and output files in a fresh temp
directory; `-v 0`.

```python
import os, subprocess, tempfile
BIN = "/tmp/msolve-install/bin/msolve"
def msolve(polys, variables, characteristic=0, mode="gb", timeout=60):
    d = tempfile.mkdtemp(prefix="msolve-case-")
    inp = os.path.join(d, "in.ms"); out = os.path.join(d, "out.txt")
    with open(inp, "w") as f:
        f.write(",".join(variables) + "\n")
        f.write(str(characteristic) + "\n")
        f.write(",\n".join(polys) + "\n")
    args = [BIN] + (["-g", "2"] if mode == "gb" else []) + \
           ["-f", inp, "-o", out, "-v", "0"]
    subprocess.run(args, check=True, timeout=timeout)
    return open(out).read()
```

Input syntax: first line = comma-separated variables; second line =
characteristic (`0` for Q, a prime for F_p); then polynomials separated by
commas, using `+`, `-`, `*`, `^` with integer coefficients (no division).

Proven cases (all executed):

| op | input | command | output |
|---|---|---|---|
| `groebner` (Q) | `x,y` / `0` / `x^2+y^2-1,` / `x-y` | `-g 2` | `[x-y, 2*y^2-1]:` |
| `groebner` (F_p) | same, char `998244353` | `-g 2` | `[1*x^1+998244352*y^1, 1*y^2+499122176]:` |
| `solve` (real roots) | `x,y` / `0` / `x^2-2,` / `y-1` | default | `[0, [1, [[[...],[1,1]], [[...],[1,1]]]]]` |
| `nroots` (univariate) | `x` / `0` / `x^2-2` | default | `[0, [1, [[[lo,hi]], [[lo,hi]]]]]` |

Output parsing:

* Groebner: the text after `#---` up to `:` is `[poly, poly, ...]`; split on
  commas at top level, parse each polynomial; `#field characteristic:` gives
  the characteristic. The basis is reduced and monic in F_p; over Q the
  leading coefficients may not be 1 (`2*y^2-1`), so monic-normalize before
  comparison.
* Solve: a nested list `[0, [1, [[interval, ...], ...]]]` for a
  zero-dimensional system; each coordinate is an interval `[lo, hi]` of
  rationals (possibly with `2^190`-style denominators). Take the midpoint
  and sort. `[0, [1, []]]` means zero real solutions.

Timeout: `subprocess.run(..., timeout=60)`; on `TimeoutExpired`, kill the
process, delete the temp directory and mark the case `timeout`; do not parse
any output file that may exist.

Limitations: polynomial systems only; no transcendental functions; real-root
mode only (no complex roots); GPL-2.0, black-box only.

## 9. SimpliPy — `simplify` only, partial

SimpliPy's Python package is not installed, but its Rust extension is already
built at `~/Code/simplipy/target/release/lib_core.so`, and the MIT Python
package is in `~/Code/simplipy/src/simplipy`. The only missing runtime
dependency is `tqdm` (a progress-bar import). A 12-line shim in `/tmp` makes
the package importable:

```sh
mkdir -p /tmp/simplipy_py
ln -s /home/todd/Code/simplipy/src/simplipy /tmp/simplipy_py/simplipy
ln -s /home/todd/Code/simplipy/target/release/lib_core.so \
      /tmp/simplipy_py/simplipy/_core.abi3.so
cat > /tmp/simplipy_py/tqdm.py <<'EOF'
class _T:
    def __init__(self, *a, **k): self.iterable = a[0] if a else k.get('iterable')
    def __iter__(self): return iter(self.iterable) if self.iterable is not None else iter(())
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def update(self, *a, **k): pass
    def close(self): pass
    def set_description(self, *a, **k): pass
def tqdm(iterable=None, *a, **k):
    return iterable if iterable is not None else _T(*a, **k)
EOF
PYTHONPATH=/tmp/simplipy_py python3 -c "
from simplipy.engine import SimpliPyEngine
e = SimpliPyEngine.from_config('/home/todd/Code/simplipy/assets/engines/acj-4/config.yaml')
print(e.simplify('x + x'))"
# 2*x
```

Proven calls (all executed):

| input | output |
|---|---|
| `x + x` | `2*x` |
| `x3 * sin(1 + 1) / (x3 * x3)` | `sin(2)/x3` |
| `sin(x)^2 + cos(x)^2` | `cos(x)^2 + sin(x)^2` (unchanged) |
| `x^2 - 1` | `x^2 - 1` (unchanged) |

Only `simplify` exists in the sense Zym uses it; there is no expand, cancel,
factor, gcd, resultant, diff, integrate, solve, groebner, hnf/snf or ask.
The engine prints a `UserWarning: measure fingerprint mismatch` on load (the
shipped `acj-4` ruleset was mined under a different measure); it still
simplifies. Treat its output as a *partial* witness, not a canonical form, and
compare via SymPy equivalence.

## 10. Unavailable oracles

### Symbolica — unavailable by license

`~/Code/symbolica/License.md` is the **Symbolica Source-Available License
1.0**. §4 ("Prohibited uses", line 108) item 4 (lines 129–139) forbids,
without prior written permission:

> use the Software, Source Materials, Binary Materials, or Derived Information
> as a reference implementation, **behavioral oracle**, development blueprint,
> or other development input for the competing functionality of a Competing
> Product, including to select, design, implement, port, improve, repair,
> test, validate, benchmark, document, maintain, or optimize any
> computer-algebra or symbolic-mathematics algorithm, architecture, data
> structure, internal API, heuristic, optimization, test, or feature

Zym is a computer-algebra system, so using Symbolica outputs to validate or
benchmark Zym is exactly the prohibited use. This is decisive regardless of
build feasibility. For completeness: `import symbolica` fails (no Python
module installed), `maturin` is not installed, and `~/Code/symbolica/target`
does not exist (a first build would be minutes). Do not build or use it for
this corpus.

### Alkahest — unavailable by build

No prebuilt wheel or `.so` exists in `~/Code/alkahest`, and the offline build
fails before compiling:

```sh
cd /home/todd/Code/alkahest
cargo build --release -p alkahest-py --offline
# error: no matching package named `cudarc` found
# location searched: `rsproxy-sparse` index (which is replacing registry `crates-io`)
# required by package `alkahest-cas v3.14.0 (.../alkahest-core)`
# rc=101
```

The network is disallowed, so the missing crate cannot be fetched. Even if it
built, `~/Code/alkahest/README.md` warns that Alkahest "will contain bugs,
including answers that are wrong without saying so" and that its silent-error
rate is not zero, so it would be a weak oracle. Mark unavailable.

## 11. Cross-cutting normalization rules

1. **Input syntax.** Use one canonical infix syntax: `^` for power, `*`, `/`,
   `+`, `-`, parentheses, functions `sin`, `cos`, `tan`, `exp`, `log`,
   `sqrt`, and single-letter variables. SymPy `sympify`, SymEngine
   `sympify`, SimpliPy, GiAC and msolve accept `^`. GiNaC needs `^` → `**`
   because expressions are built with Python `eval`. FLINT and msolve take
   structured polynomial input, not this syntax.
2. **Exact ops** (`factor`, `factor_list`, `gcd`, `resultant`, `det`,
   `solve_linear`, `hnf`, `snf`, `groebner`): compare canonical objects, not
   strings. Expand both sides and compare coefficient dictionaries
   (monomial → rational). For `factor_list`, multiply the factors back and
   compare to the input; compare the unit separately.
3. **Rewrite ops** (`simplify`, `trigsimp`, `fu`, `powsimp`, `radsimp`,
   `sqrtdenest`, `apart`, `together`): compare
   `sp.simplify(a - b) == 0` in SymPy, with a numeric spot-check at random
   rationals if `simplify` is inconclusive. Do not compare strings: every
   engine prints a different normal form.
4. **Series:** strip `O(...)` / `order_size(...)` and compare coefficients up
   to the requested order. SymPy `series` includes `O(x**5)`; SymEngine and
   GiNaC include truncated polynomials / `Order(...)`; GiAC appends
   `x^6*order_size(x)` for order 5.
5. **Sets and lists:** sort `solve` roots, `roots` pairs, `factor_list`
   factors, and Groebner bases by a canonical key (e.g. SymPy
   `default_sort_key`, or leading monomial for a basis).
6. **Groebner:** monic-normalize each polynomial, then compare as a set
   sorted by leading monomial. GiAC's `gbasis` is reduced for the tested
   cases; msolve's is reduced; FLINT's `buchberger_naive()` must be
   `autoreduction()`-ed first. FLINT's basis over Z may keep non-unit leading
   coefficients (`2*y^2-1`).
7. **HNF/SNF:** compare `snf` by the invariant diagonal (the middle matrix of
   GiAC's `ismith`, the matrix returned by FLINT's `.snf()`). For `hnf`,
   compare the column lattice/span rather than the exact basis, since HNF is
   not unique without a convention; GiAC's `ihermite` returns `[U, H]` and
   FLINT's `.hnf()` returns `H`.
8. **Numerics:** `nroots`, `proot`, `complex_roots`, `fsolve` — sort by real
   then imaginary part and compare with relative tolerance `1e-12`
   (15 significant digits). SymPy `nroots` and GiAC `proot` return decimal
   approximations; FLINT `complex_roots` returns `arb`/`acb` balls — take
   midpoints.
9. **GiAC unevaluated output:** an unknown function or unsupported command is
   echoed back (`foo(1)` → `foo(1)`, `trigsimp(...)` → `trigsimp(...)`).
   Normalize whitespace and compare output to input; if equal, record
   `unsupported`, not a result. `1/0` → `infinity` is not an error.
10. **SimpliPy output** is an infix string in its own notation (`x^2`); parse
    with SymPy and compare as a rewrite op.

## 12. Per-case timeout strategy

| Oracle | Mechanism | Soft limit | Hard limit | On timeout |
|---|---|---|---|---|
| SymPy | persistent worker + `signal.setitimer(ITIMER_REAL, 30)` handler raising `TimeoutError` | 30 s | supervisor kills worker at 60 s | mark case `timeout`, restart worker |
| SymEngine | same | 30 s | 60 s | same |
| FLINT | same | 30 s | 60 s | same |
| GiNaC | same | 30 s | 60 s | same |
| GiAC | `subprocess.run([icas], input=cmd+";\n", timeout=30)` (or `timeout --signal=TERM --kill-after=5 30`) | 30 s | 35 s | `TimeoutExpired` / rc 124 → `timeout`; fresh process next case |
| msolve | `subprocess.run([...], timeout=60)` | 60 s | 65 s | `TimeoutExpired`; delete temp dir; mark `timeout` |
| SimpliPy | `signal.setitimer(ITIMER_REAL, 30)` | 30 s | 60 s | mark `timeout`, restart |

Why not a persistent GiAC session by default: a single hanging command (e.g.
`factor((x^20+x+1) % 998244353)`, verified to hang) would block every later
case; icas startup is only 0.059 s, so per-case subprocess is both safe and
cheap. A batch session is fine for known-fast corpora: feed all commands,
split stdout on `^\d+>> ` lines.

For the in-process workers, a SIGALRM handler cannot interrupt a C-level
infinite loop; the supervisor's hard kill is the backstop. On restart, the
worker must re-import the library. Measured cold import times in this session:
`sympy` 0.53 s, `symengine` 0.15 s, `flint` 0.02 s, `ginacsympy` 0.05 s.

## 13. Reproduction / evidence

The commands below are the exact smoke calls run in this session. Outputs are
quoted in the tables above; this section records the command forms.

```sh
# SymPy: all 29 ops
python3 /tmp/oracle_smoke/sympy_smoke.py
# every line PASS; sample: PASS factor: (x - 1)*(x + 1)*(x**2 + 1)

# SymEngine: 6 PASS, 23 FAIL (no such entry point)
python3 /tmp/oracle_smoke/symengine_smoke.py

# FLINT: structured ops (the inline snippets in §5 were run via python3 - <<'EOF' ...)

# GiNaC: explicit construction; atomic-string trap and wrong integrate/solve/limit
python3 /tmp/oracle_smoke/ginac_smoke.py
python3 - <<'EOF'
import ginacsympy as g
x=g.symbol('x')
print(g.nops(g.symbol('x^2-1')))          # 0  (atomic symbol, not parsed)
print(g.integrate(x**2, x))                # x*x**2   (wrong)
print(g.solve([x**2-3*x+2], [x]))          # {}       (unsupported)
print(g.limit(g.sin(x)/x, x, 0))           # 0        (wrong)
EOF

# GiAC: one case, timeout, batch
printf 'factor(x^4-1);\n' | timeout 30 /home/todd/Code/giac-2.1.0/src/icas
printf 'factor((x^20+x+1) %% 998244353);\n' | \
  timeout --signal=TERM --kill-after=2 2 /home/todd/Code/giac-2.1.0/src/icas
echo $?   # 124
printf 'expand((x+y)^3);\nfactor(x^4-1);\nintegrate(x^2, x, 0, 1);\n' | \
  /home/todd/Code/giac-2.1.0/src/icas     # three result blocks

# msolve: build and smoke
bash -c 'export PKG_CONFIG_PATH=/home/todd/.cache/alkahest-deps/prefix/lib/pkgconfig
export CFLAGS="-O2 -I/home/todd/.cache/alkahest-deps/prefix/include"
export LDFLAGS="-L/home/todd/.cache/alkahest-deps/prefix/lib -Wl,-rpath,/home/todd/.cache/alkahest-deps/prefix/lib"
mkdir -p /tmp/msolve-build && cd /tmp/msolve-build
/home/todd/Code/msolve-0.11.0/configure --prefix=/tmp/msolve-install && make -j4 && make install'
printf 'x,y\n0\nx^2+y^2-1,\nx-y\n' > /tmp/gb.ms
/tmp/msolve-install/bin/msolve -g 2 -f /tmp/gb.ms -o /tmp/gb.out -v 0
cat /tmp/gb.out   # [x-y, 2*y^2-1]:

# SimpliPy: shim + simplify
PYTHONPATH=/tmp/simplipy_py python3 -c "
from simplipy.engine import SimpliPyEngine
e = SimpliPyEngine.from_config('/home/todd/Code/simplipy/assets/engines/acj-4/config.yaml')
print(e.simplify('x + x'))"    # 2*x

# Alkahest: failed offline build
cd /home/todd/Code/alkahest && cargo build --release -p alkahest-py --offline
# error: no matching package named `cudarc` found; rc=101

# Symbolica: no module; license read
python3 -c 'import symbolica'   # ModuleNotFoundError
grep -n 'behavioral oracle' /home/todd/Code/symbolica/License.md   # line 129
```

## 14. Caveats and recommendations

* **Use SymPy as the arbiter for equivalence.** It is the only oracle here
  with all 29 ops and a full parser. Use GiAC as the independent
  full-coverage second opinion; treat a disagreement as a case to inspect,
  not as an automatic Zym failure.
* **Never use GiNaC `integrate`, `limit`, `solve`, `apart`.** They return
  wrong or empty answers on the smoke inputs; the safe GiNaC set is
  expand/cancel/factor/gcd/resultant/simplify/together/diff/series/
  solve_linear/det/nroots.
* **FLINT and msolve are not arbitrary-expression oracles.** They accept
  polynomial coefficient lists / polynomial systems only. Their value is
  exact polynomial and linear-algebra ground truth, not transcendental
  rewriting.
* **GiAC's `ask` is absent.** For `ask`, SymPy is the only oracle.
* **SymEngine has no factor/gcd/resultant/integrate/limit/solve.** Do not
  schedule those ops for it.
* **SimpliPy is a partial `simplify` witness only.** It does not reduce the
  trig identity and has no other ops.
* **Symbolica must not be used.** License §4(4) prohibits behavioral-oracle
  use for a Competing Product.
* **Alkahest is unavailable offline.** `cudarc` is missing from the local
  registry; do not schedule it.
* **`/tmp` artifacts may vanish.** The msolve binary at
  `/tmp/msolve-install/bin/msolve` and the SimpliPy shim at
  `/tmp/simplipy_py` are rebuildable from the recipes in §8 and §9; the
  GiAC binary at `~/Code/giac-2.1.0/src/icas` is persistent.
* **GPL/LGPL/source-available hygiene.** Only pure mathematical expression
  strings were passed to FLINT, GiAC, GiNaC, msolve and Symbolica; no source
  or test file from those projects was read or copied. The report cites only
  their observed outputs and public license/CLI facts.
