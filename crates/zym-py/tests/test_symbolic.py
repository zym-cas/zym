"""Symbolic surface: operators, parsing, formatting, simplification, calculus,
Gröbner bases, matrices, contexts, assumptions and zero-leak accounting."""

from fractions import Fraction

import pytest

import zym


def test_operators_and_coercion():
    x, y = zym.symbols("x y")
    assert str(x + y) == "x + y"
    assert str(2 * x) == "2*x"
    assert str(x * y) == "x*y"
    assert str(x**2) == "x^2"
    assert str(-x) == "-x"
    assert str(+x) == "x"
    assert x - y == zym.parse("x - y")
    assert x / y == zym.parse("x/y")
    # reflected forms
    assert 3 - x == zym.parse("3 - x")
    assert 2 / x == zym.parse("2/x")
    assert 2**x == zym.parse("2^x")
    # Fraction and float
    assert x + Fraction(1, 3) == zym.parse("x + 1/3")
    assert "0.5" in str(x + 0.5)
    assert zym.Float(0.25) == zym.Float(0.25)
    # arbitrary-precision ints
    big = 10**40 + 7
    assert zym.parse(str(big)) == zym.Integer(big)
    assert zym.Integer(big) + 1 == zym.Integer(big + 1)


def test_equality_and_hash():
    x, y = zym.symbols("x y")
    assert x + y == zym.parse("y + x")
    assert x + y != x - y
    assert hash(x + y) == hash(zym.parse("y + x"))
    assert (x == 1) is False
    assert zym.parse("2") == 2
    # Hash-consing means structural, not algebraic, equality.
    assert ((x - 1) * (x + 1)).expand() == x**2 - 1
    assert (x**2 - 1).factor() == (x - 1) * (x + 1)
    assert len({x, zym.parse("x"), x + y}) == 2
    # Distinct contexts never compare silently.
    other = zym.Context().symbols("x")
    with pytest.raises(ValueError):
        _ = x == other


def test_parse_and_latex_round_trip():
    x, y = zym.symbols("x y")
    e = zym.parse("x^2 + 2*x*y + y^2")
    assert e == ((x + y) ** 2).expand()
    assert zym.parse(e.to_infix()) == e
    assert zym.parse_latex(e.to_latex()) == e
    assert e._repr_latex_() == f"${e.to_latex()}$"
    assert zym.parse("2x") == 2 * x
    with pytest.raises(ValueError):
        zym.parse("2x", implicit_mul=False)
    with pytest.raises(ValueError):
        zym.parse("(x + 1")
    assert e.to_infix(canonical=True) == e.to_infix(canonical=True)


def test_simplifiers():
    x, y, a, b = zym.symbols("x y a b")
    assert (x + x).simplify() == 2 * x
    assert (x**2 - 1).factor() == (x - 1) * (x + 1)
    assert ((x**2 - 1) / (x - 1)).cancel() == x + 1
    assert ((x + 1) ** 2).expand() == x**2 + 2 * x + 1
    assert (1 / x + 1 / y).together() == zym.parse("(x + y)/(x*y)")
    assert (x * x).simplify_fast() == x**2
    assert zym.parse("sin(x)^2 + cos(x)^2").trigsimp() == 1
    assert zym.parse("log(x) + log(y)").logcombine(force=True) == zym.parse("log(x*y)")
    assert zym.parse("log(x*y)").expand_log(force=True) == zym.parse("log(x) + log(y)")
    assert zym.parse("sin(2*x)").expand_trig() == zym.parse("2*sin(x)*cos(x)")
    assert zym.parse("x^a*x^b").powsimp() == zym.parse("x^(a + b)")
    assert zym.parse("(x^2)^(1/2)").powdenest(force=True) == x
    assert zym.parse("sqrt(3 + 2*sqrt(2))").sqrtdenest() == 1 + zym.parse("sqrt(2)")
    assert "sqrt(2)" in str(zym.parse("1/(1 + sqrt(2))").radsimp())
    assert zym.parse("x + 0.5").nsimplify() == zym.parse("x + 1/2")
    assert (1 / (x * (x + 1))).apart(x) == zym.parse("1/x - 1/(x + 1)")
    assert (x * y + x * y**2 + y).collect(y) == zym.parse("x*y^2 + (x + 1)*y")
    assert (x**2 - 4).solve(x).__len__() == 2


def test_substitution():
    x, y = zym.symbols("x y")
    e = x + y
    assert e.subs({x: 1}) == 1 + y
    assert e.subs({"x": 2, "y": 3}) == 5
    assert e.subs({x: y}) == 2 * y


def test_calculus():
    x, n = zym.symbols("x n")
    assert (x**3).diff(x) == 3 * x**2
    assert (x**3).diff(x, 2) == 6 * x
    assert (x**3).integrate(x) == zym.parse("x^4/4")
    assert zym.parse("x^2").integrate(x, 0, 1) == zym.parse("1/3")
    assert zym.parse("sin(x)").limit(x, 0) == 0
    assert zym.parse("sin(x)/x").limit(x, 0) == 1
    s = zym.parse("1/(1 - x)").series(x, 0, 4)
    assert s is not None and "O(x^4)" in str(s)
    assert zym.parse("n").summation(n, 1, 10) == 55
    assert set(zym.parse("x^2 - 4").solve(x)) == {zym.parse("2"), zym.parse("-2")}
    with pytest.raises(ValueError):
        zym.parse("x").integrate(x, 0)


def test_groebner_and_solve_system():
    x, y = zym.symbols("x y")
    f = x**2 + y**2 - 1
    g = x - y
    basis = zym.groebner([f, g], [x, y])
    assert len(basis) >= 2
    assert all(len(str(b)) > 0 for b in basis)
    sols = zym.solve_system([f, g], [x, y])
    assert len(sols) == 2
    for sol in sols:
        assert len(sol) == 2
    basis_fp = zym.groebner([f, g], [x, y], mod_p=65537)
    assert len(basis_fp) == len(basis)
    lex = zym.groebner([f, g], [x, y], order="lex")
    assert len(lex) >= 1
    with pytest.raises(ValueError):
        zym.groebner([f], [x], order="bogus")


def test_matrices():
    x, y = zym.symbols("x y")
    m = zym.Matrix([[x, 1], [1, x]])
    assert m.shape == (2, 2)
    assert m.det() == x**2 - 1
    assert zym.Matrix([[1, 0], [0, 1]]).det() == 1
    assert zym.Matrix([[1, 2], [3, 4]]).charpoly(y) == zym.parse("y^2 - 5*y - 2")
    sol = m.solve([1, 0])
    assert len(sol) == 2
    inv = m.inv()
    assert inv.shape == (2, 2)
    assert m.to_latex().startswith("\\left[\\begin{matrix}")
    rref, pivots = zym.Matrix([[1, 2], [2, 4]]).rref()
    assert pivots == [0]
    assert rref[1, 0] == 0
    with pytest.raises(ValueError):
        zym.Matrix([[1, 2], [2, 4]]).inv()  # singular
    with pytest.raises(ValueError):
        zym.Matrix([[1, 2], [3]])

    im = zym.IntMatrix([[2, 4], [6, 8]])
    assert im.det() == -8
    h, u = im.hnf()
    assert h.shape == (2, 2) and u.shape == (2, 2)
    s, uu, vv = im.snf()
    assert s.tolist() == [[2, 0], [0, 4]]
    basis, transform = zym.IntMatrix([[1, 0], [0, 1]]).lll()
    assert basis.tolist() == [[1, 0], [0, 1]]
    assert transform.tolist() == [[1, 0], [0, 1]]
    assert zym.IntMatrix([[1, 2], [3, 4]]).tolist() == [[1, 2], [3, 4]]
    assert zym.IntMatrix([[1, 2]]).det() is None
    with pytest.raises(TypeError):
        zym.IntMatrix([[1.5]])


def test_contexts_are_isolated():
    with zym.Context() as ctx:
        x, y = ctx.symbols("x y")
        assert ctx.parse("x + y") == x + y
        e = ctx.parse("x^2 - 1")
        assert e.factor() == (x - 1) * (x + 1)
        # A foreign expression cannot be combined.
        gx = zym.symbols("x")
        with pytest.raises(ValueError):
            _ = x + gx
        # ... but it can be imported.
        imported = ctx.import_expr(gx)
        assert (imported + y) is not None
        assert ctx.stats()["base_nodes"] > 0
    # The default context still works afterwards.
    assert zym.parse("1 + 1") == 2


def test_assumptions():
    with zym.Context() as ctx:
        with ctx.assuming(positive=True, real=True):
            p = ctx.symbol("p")
        assert ctx.parse("sqrt(p^2)").refine() == p
        # Contradictory or unknown assumptions are rejected eagerly.
        with pytest.raises(ValueError):
            ctx.assuming(positive=True, negative=True)
        with pytest.raises(ValueError):
            ctx.assuming(bogus=True)


def test_symbols_argument_forms():
    one = zym.symbols("q")
    assert isinstance(one, zym.Expr)
    many = zym.symbols("a b, c")
    assert isinstance(many, tuple) and len(many) == 3
    with pytest.raises(ValueError):
        zym.symbols("")


def test_public_api_surface():
    """Every documented entry point is exported by the extension module."""
    expected = [
        "Expr",
        "Context",
        "AssumptionGuard",
        "CompiledProgram",
        "SweepSession",
        "Matrix",
        "IntMatrix",
        "symbols",
        "parse",
        "parse_latex",
        "default_context",
        "parallel",
        "Float",
        "Rational",
        "Integer",
        "simplify_batch",
        "groebner",
        "solve_system",
        "compile",
        "pi",
        "E",
        "I",
        "oo",
        "__version__",
    ]
    missing = [name for name in expected if not hasattr(zym, name)]
    assert not missing, missing
    methods = [
        "simplify",
        "simplify_fast",
        "expand",
        "cancel",
        "factor",
        "apart",
        "together",
        "collect",
        "trigsimp",
        "fu",
        "powsimp",
        "powdenest",
        "logcombine",
        "expand_log",
        "expand_trig",
        "radsimp",
        "sqrtdenest",
        "nsimplify",
        "fold_parallel",
        "expand_parallel",
        "subs",
        "refine",
        "diff",
        "series",
        "limit",
        "integrate",
        "summation",
        "solve",
        "to_infix",
        "to_latex",
        "_repr_latex_",
        "parallel",
        "free_symbols",
    ]
    for name in methods:
        assert hasattr(zym.Expr, name), name
    for name in [
        "eval_into",
        "eval_complex_into",
        "eval_complex_soa_into",
        "eval_real",
        "eval_complex",
        "create_real_session",
        "create_complex_session",
        "create_complex_soa_session",
        "emit_wgsl",
    ]:
        assert hasattr(zym.CompiledProgram, name), name
    for name in ["run_params", "close", "num_points", "closed"]:
        assert getattr(zym.SweepSession, name, None) is not None, name


def test_zero_leak_accounting():
    ctx = zym.Context()
    x, s = ctx.symbols("x s")
    H = ctx.parse("x/(1 + s*x)")
    before = ctx.stats()
    for _ in range(1000):
        e = ctx.parse("x^2 + 2*x + 1")
        e.simplify()
        H.fold_parallel()
        ctx.parse("x^2").integrate(x)
        e.to_latex()
    after = ctx.stats()
    assert after["base_big"] - before["base_big"] == 0
    assert after["scratch_nodes"] == 0


# ----------------------------------------------------------------------
# P0-11 / P1-7: iterators are materialized exactly once
# ----------------------------------------------------------------------

def test_simplify_batch_keeps_generator_context():
    ctx = zym.Context()
    syms = ctx.symbols(" ".join("v%d" % i for i in range(5000)))
    e = syms[-1]
    got = zym.simplify_batch(iter([e]))[0]
    # The old double-iteration path read the foreign id in the global arena
    # and produced `0`.
    assert str(got) == "v4999"
    assert got == e


def test_groebner_and_solve_system_accept_generators():
    x, y = zym.symbols("gb_x gb_y")
    f = x**2 + y**2 - 1
    g = x - y
    from_list = zym.groebner([f, g], [x, y])
    from_iter = zym.groebner(iter([f, g]), [x, y])
    assert list(from_iter) == list(from_list)
    sols_list = zym.solve_system([f, g], [x, y])
    sols_iter = zym.solve_system(iter([f, g]), [x, y])
    assert list(sols_iter) == list(sols_list)


def test_compile_accepts_generators():
    s = zym.symbols("cgen_s")
    assert zym.compile(iter([s * 2, s * 3]), vars=[s]).num_outputs == 2
    assert zym.compile(iter([s * 2]), vars=[s]).num_outputs == 1
    assert zym.compile(iter([s]), vars=[s]).num_outputs == 1


# ----------------------------------------------------------------------
# P1-9: user callbacks must not run under the arena read lock
# ----------------------------------------------------------------------

def test_python_callbacks_do_not_deadlock_on_context_write():
    """A `__float__` that needs `ctx.write()` must complete, not deadlock."""
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent(
        """
        import zym

        ctx = zym.Context()
        x = ctx.symbols("x")
        y = zym.symbols("y")

        class Evil:
            def __float__(self):
                ctx.import_expr(y)  # needs ctx.write()
                return 1.0

        # Operator coercion holds no lock while __float__ runs.
        assert "float(1.0)" in str(x + Evil())
        assert "x" in str(Evil() * x)
        assert (x == Evil()) is False

        # Matrix constructor and element-wise scaling.
        m = zym.Matrix([[x, Evil()]])
        assert m.shape == (1, 2)
        assert "float(1.0)" in str(m * Evil())

        # subs() value coercion.
        assert "float(1.0)" in str(x.subs({x: Evil()}))

        # applyfunc() callback may re-enter the context.
        f = zym.Matrix([[x]]).applyfunc(lambda e: ctx.import_expr(y))
        assert str(f[0, 0]) == "y"

        print("ok")
        """
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert "ok" in proc.stdout


# ----------------------------------------------------------------------
# P1-8: Matrix dimension products are checked and capped
# ----------------------------------------------------------------------

def test_matrix_rejects_overflowing_and_oversized_dimensions():
    with pytest.raises((ValueError, OverflowError)):
        zym.Matrix(2**63, 2, [])
    with pytest.raises((ValueError, OverflowError)):
        zym.Matrix(2**40, 1, [1])
    with pytest.raises(ValueError):
        zym.Matrix(2, 2, [1])
    with pytest.raises(ValueError):
        zym.Matrix(2, 2, [1, 2, 3])
    # A legitimate small matrix still works.
    x = zym.symbols("mat_x")
    m = zym.Matrix(1, 2, [x, 1])
    assert m.shape == (1, 2)
