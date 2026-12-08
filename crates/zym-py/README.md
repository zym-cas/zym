# zym (Python bindings)

SymPy-ergonomic symbolic, circuit and Gröbner APIs on top of the Zym engine,
plus lock-free zero-copy numerical evaluation through the CPython Buffer
Protocol.

The package is a **Maturin mixed Rust/Python package**: the compiled engine is
the private `zym._zym` extension, and `python/zym/` is the public package that
re-exports its `#[pyclass]` types unchanged (no subclasses, so operators and
`SweepSession.run_params` keep native speed). Importing `zym` never imports
SymPy; the bridge does so lazily.

```python
import numpy as np, zym

s, R1, R2, C, gm = zym.symbols("s R_1 R_2 C gm")
H = zym.parse("gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)", circuit=True)

prog = zym.compile([H, H.diff(R1), H.diff(C)], vars=[s], params=[R1, R2, C, gm])
w = 2j * np.pi * np.logspace(0, 6, 100_000)
out = np.zeros((3, w.size), dtype=np.complex128)
prog.eval_complex_into([w], out, params=[1e-3, 1e3, 1e-9, 2e-3])
```

## Read-only AST introspection

`Expr` exposes SymPy-style, zero-overhead inspection built directly on the
hash-consed arena:

```python
x, y = zym.symbols("x y")
e = (x + y) ** 2
e.op_kind            # "Pow"
e.args               # (y + x, 2)
e.func               # the constructor object; e.func(*e.args) == e
e.is_Pow, e.is_Add   # fast O(1) predicates
(x / y).as_numer_denom()   # (x, y)
zym.sqrt(2).evalf()        # 1.4142135623730951
e.subs({x: 1})             # dict, (old, new) and [(old, new), ...] forms
```

Leaf getters (`as_int_str`, `as_rat_strs`, `as_float`, `sym_name`, `fun_name`,
`const_name`) keep the SymPy bridge O(1) per node and free of text parsing.

## `zym.sympy_compat`

An isolated drop-in layer for migrating SymPy scripts and for side-by-side
benchmarks. It imports no SymPy:

```python
import zym.sympy_compat as sp

x, y = sp.symbols("x y")
sp.simplify(sp.sin(x) ** 2 + sp.cos(x) ** 2)      # 1
sp.diff(sp.exp(x) * sp.sin(x), x)                # e^x*sin(x) + e^x*cos(x)
sp.solve(sp.Eq(x ** 2, 4), x)                    # [2, -2]
sp.Matrix([[x, 1], [1, x]]).eigenvals()          # {x - 1: 1, x + 1: 1}
sp.lambdify((x, y), [x ** 2 + y, x - y])         # fused numeric callable
```

It covers `Symbol`/`symbols` (including `"R1:5"` and `"a:d"` ranges),
`S`/`sympify`, `Eq`, `Function("f")`, `Parallel`, every elementary function,
the simplifier/calculus/Gröbner free functions, inert
`Sum`/`Integral`/`Derivative`/`Limit` objects with `.doit()`, matrix helpers
(`eye`, `zeros`, `ones`, `diag`) and a NumPy-aware `lambdify` that splits array
arguments into fused `vars` and scalar arguments into per-sweep `params`.

## `Matrix.eigenvals()`

`eigenvals()` returns `{eigenvalue: algebraic_multiplicity}` exactly like
SymPy: the characteristic polynomial is factored over the rationals, each
irreducible factor of degree ≤ 4 is solved (closed-form quadratic fallback for
symbolic coefficients), and an irreducible factor of degree ≥ 5 raises
`NotImplementedError`. Matrices also support `M[i, j]` (negative indices), `M.T`,
`+`, `-`, `*` (matrix product or scalar scaling), `@`, `simplify()`, `subs()`
and `applyfunc()`.

## SymPy bridge and comparators

```python
from zym import to_sympy, from_sympy, verify_with_sympy, bench_vs_sympy

sympy_expr = to_sympy(H)             # lazy `import sympy`
back = from_sympy(sympy_expr)        # iterative, exact conversion
verify_with_sympy(H, sympy_expr)     # VerifyResult(equivalent, method, max_rel_err)

def workload(module):
    s, R1, R2, C, gm = module.symbols("s R_1 R_2 C gm")
    H = module.cancel(module.expand(gm * R1 * R2 / (R1 + R2 + s * C * R1 * R2)))
    return module.diff(H, R1)

print(bench_vs_sympy(workload, name="transfer"))   # zym vs sympy timing + verification
```

## Examples

[`examples/python/zym_python_demo.py`](../../examples/python/zym_python_demo.py) is a
self-checking end-to-end tour: symbols and LaTeX, circuit `parallel` folding,
calculus, fused multi-output compilation, zero-copy `eval_into` /
`eval_complex_into` / `eval_complex_soa_into`, pinned `SweepSession` sweeps,
the buffer-aliasing guards and timings.

```text
cd examples/python
uv sync
uv run zym_python_demo.py
```

[`examples/python/zym_vs_sympy_demo.py`](../../examples/python/zym_vs_sympy_demo.py) loads
`zym.sympy_compat` and real `sympy` in the same process, runs the **same**
symbolic-algebra, **simplification**, calculus, circuit, linear-algebra and
numeric workloads through both libraries, prints the outputs side by side, checks equivalence, and finishes
with `bench_vs_sympy` timings.

```text
uv run zym_vs_sympy_demo.py
```

The `examples/python` uv project pins NumPy/SymPy and builds `zym` from this
repository on the first `uv sync` (see its README for the wheel-based
alternative).

Build and install the mixed package in-place with:

```text
cd crates/zym-py
maturin develop --release        # or: maturin build --release -o dist
```

`maturin develop` requires an active virtual environment; without one, build a
wheel and install it (`pip install dist/zym-0.2.1-*.whl`).
