"""``zym.sympy_compat``: drop-in SymPy scripts, introspection, eigenvals, lambdify.

The suite is one file so a single ``pytest crates/zym-py/tests`` run exercises
the whole compatibility surface in order: the drop-in script tests, relations
and inert nodes, arbitrary-precision numerics, the regressions found while
migrating downstream projects, and the engine/matrix parity surface.

Wherever possible the same workload is executed through
``zym.sympy_compat`` and real ``sympy``, and the results are compared exactly
or numerically.
"""

import math
import os
import pickle
import random
import subprocess
import sys
import textwrap
import time
from decimal import Decimal, getcontext
from fractions import Fraction

import pytest

import sympy as real

import zym
import zym.sympy_compat as sp
from zym.sympy_bridge import from_sympy, to_sympy
from zym.sympy_compat import Poly, PolynomialError
from zym.sympy_compat.matrices.exceptions import NonInvertibleMatrixError

def _lazy_import_probe() -> None:
    code = (
        "import sys\n"
        "import zym, zym.sympy_compat as sp\n"
        "assert 'sympy' not in sys.modules, sorted(\n"
        "    name for name in sys.modules if 'sympy' in name\n"
        ")\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
def test_import_is_lazy():
    _lazy_import_probe()
def test_identical_calculus_script():
    import sympy as real

    def script(module):
        x, y = module.symbols("cmp_x cmp_y")
        f = module.expand((x + y) ** 3)
        d = module.diff(module.sin(x) * module.exp(x), x)
        i = module.integrate(x**2, x)
        roots = module.solve(x**2 - 4, x)
        return f, d, i, roots

    zf, zd, zi, zroots = script(sp)
    sf, sd, si, sroots = script(real)

    assert zym.verify_with_sympy(zf, sf).equivalent
    assert zym.verify_with_sympy(zd, sd).equivalent
    assert zym.verify_with_sympy(zi, si).equivalent
    def _complex_key(value):
        value = complex(value)
        return (value.real, value.imag)

    assert sorted((complex(r) for r in zroots), key=_complex_key) == sorted(
        (complex(r) for r in sroots), key=_complex_key
    )
def test_identical_equation_matrix_script():
    import sympy as real

    def script(module):
        x = module.symbols("eq_x")
        solutions = module.solve(module.Eq(x**2, 4), x)
        a, b, c, d = module.symbols("eq_a eq_b eq_c eq_d")
        M = module.Matrix([[a, b], [c, d]])
        return solutions, M.det(), M.inv()[0, 0]

    zsols, zdet, zinv = script(sp)
    ssols, sdet, sinv = script(real)

    def _complex_key(value):
        value = complex(value)
        return (value.real, value.imag)

    assert sorted((complex(r) for r in zsols), key=_complex_key) == sorted(
        (complex(r) for r in ssols), key=_complex_key
    )
    assert zym.verify_with_sympy(zdet, sdet).equivalent
    assert zym.verify_with_sympy(zinv, sinv).equivalent
def test_solve_system_groebner_and_inert_doit():
    x, y, k = sp.symbols("sys_x sys_y sys_k")
    solutions = sp.solve([x + y - 3, x - y - 1], [x, y])
    assert len(solutions) == 1
    assert solutions[0][x] == 2 and solutions[0][y] == 1
    # Both SymPy calling conventions for the generators.
    assert len(sp.groebner([x**2 + y**2 - 1, x - y], x, y)) >= 2
    assert len(sp.groebner([x**2 + y**2 - 1, x - y], [x, y])) >= 2

    assert sp.Integral(x**2, (x, 0, 1)).doit() == sp.Rational(1, 3)
    assert sp.Sum(k, (k, 1, 10)).doit() == 55
    assert sp.Derivative(sp.sin(x), x).doit() == sp.cos(x)
    assert sp.Limit(sp.sin(x) / x, x, 0).doit() == 1
    assert sp.summation(k, (k, 1, 10)) == 55
    assert sp.diff(x**2 * y, x, y) == 2 * x
def test_symbols_range_syntax_and_seq():
    r = sp.symbols("R1:5")
    assert isinstance(r, tuple) and [str(s) for s in r] == [
        "R1",
        "R2",
        "R3",
        "R4",
    ]
    letters = sp.symbols("a:d")
    assert [str(s) for s in letters] == ["a", "b", "c"]
    numbered = sp.symbols("x0:3")
    assert [str(s) for s in numbered] == ["x0", "x1", "x2"]
    stepped = sp.symbols("y1:7:2")
    assert [str(s) for s in stepped] == ["y1", "y3", "y5"]
    assert isinstance(sp.symbols("single_name"), zym.Expr)
    assert isinstance(sp.symbols("single_name", seq=True), tuple)
    assert isinstance(sp.symbols("single_name,"), tuple)
def test_symbol_assumptions_refine():
    p = sp.Symbol("compat_positive_symbol", positive=True)
    assert zym.parse("sqrt(compat_positive_symbol^2)").refine() == p
    with pytest.raises(ValueError):
        sp.Symbol("compat_positive_symbol", negative=True)
def test_singletons_and_constructors():
    assert sp.S.Half == sp.Rational(1, 2)
    assert sp.S.Pi is sp.pi
    assert sp.S.Exp1 is sp.E
    assert sp.S.ImaginaryUnit is sp.I
    assert sp.S.NegativeInfinity is sp.neg_oo
    assert sp.S(3) == sp.Integer(3)
    assert sp.sympify("x + 1") == sp.symbols("x") + 1
    assert sp.sympify(0.5) == sp.Float(0.5)
    assert sp.Parallel(sp.symbols("par_a"), sp.symbols("par_b")).is_Parallel
def test_eq_function_and_subclass_guard():
    x, y = sp.symbols("fn_x fn_y")
    equation = sp.Eq(x, y + 1)
    assert equation.is_Equality and equation.op_kind == "Relation"
    f = sp.Function("f")
    applied = f(x, y)
    assert applied.is_Function and applied.args == (x, y)
    assert applied.name == "f"
    assert applied.func(x, y) == applied

    class Custom(sp.Function):
        pass

    with pytest.raises(NotImplementedError):
        Custom("g")
def test_op_kind_args_and_func():
    x, y = zym.symbols("ast_x ast_y")
    total = sp.Add(x, y, sp.Integer(1))
    product = sp.Mul(x, y)
    power = sp.Pow(x, 2)
    assert total.op_kind == "Add"
    assert product.op_kind == "Mul"
    assert power.op_kind == "Pow"
    assert x.op_kind == "Sym"
    assert sp.Integer(3).op_kind == "Int"
    assert sp.Rational(3, 4).op_kind == "Rat"
    assert sp.Float(0.5).op_kind == "Float"
    assert sp.pi.op_kind == "Const"
    assert sp.sin(x).op_kind == "Fun"
    assert sp.Eq(x, 1).op_kind == "Relation"
    assert zym.parallel(x, y).op_kind == "Parallel"

    assert set(total.args) == {x, y, sp.Integer(1)}
    assert sp.sin(x).args == (x,)
    assert x.args == ()
    assert sp.Integer(3).args == ()

    assert total.func is sp.Add
    assert product.func is sp.Mul
    assert power.func is sp.Pow
    assert sp.sin(x).func is sp.sin
    assert zym.parallel(x, y).func is sp.Parallel
    assert sp.Eq(x, 1).func is sp.Eq
    for node in (total, product, power, sp.sin(x), sp.Eq(x, 1), sp.Function("f")(x)):
        assert node.func(*node.args) == node
def test_predicates_and_leaf_getters():
    x = zym.symbols("pred_x")
    assert (x + 1).is_Add
    assert not (x + 1).is_Mul
    assert (x * 2).is_Mul
    assert (x**2).is_Pow
    assert x.is_Symbol
    assert sp.Integer(2).is_Integer and sp.Integer(2).is_Number
    assert sp.Rational(1, 2).is_Rational
    assert sp.Float(0.5).is_Float
    assert sp.sin(x).is_Function
    assert zym.parallel(x, 1).is_Parallel
    assert sp.Eq(x, 1).is_Equality
    assert x.is_Atom and sp.pi.is_Constant
    assert (x + 1).is_number is False and sp.Integer(2).is_number is True

    big = 10**50 + 7
    assert sp.Integer(big).as_int_str() == str(big)
    assert sp.Rational(-6, 4).as_rat_strs() == ("-3", "2")
    assert sp.Float(0.25).as_float() == 0.25
    assert x.sym_name() == "pred_x"
    assert sp.sin(x).fun_name() == "sin"
    assert sp.pi.const_name() == "pi"
    assert sp.Rational(-6, 4).p == -3 and sp.Rational(-6, 4).q == 2
def test_as_numer_denom():
    x, y = zym.symbols("nd_x nd_y")
    assert (x / y).as_numer_denom() == (x, y)
    assert sp.Rational(3, 2).as_numer_denom() == (
        sp.Integer(3),
        sp.Integer(2),
    )
    numerator, denominator = (1 / (x * (x + 1))).as_numer_denom()
    assert numerator == 1
    assert denominator == x * (x + 1)
    assert (x + 1).as_numer_denom() == (x + 1, sp.Integer(1))
def test_evalf_and_polymorphic_subs():
    x, y = zym.symbols("evalf_x evalf_y")
    assert sp.sqrt(2).evalf() == pytest.approx(math.sqrt(2), rel=1e-15)
    assert sp.pi.evalf() == pytest.approx(math.pi, rel=1e-15)
    assert sp.E.evalf() == pytest.approx(math.e, rel=1e-15)
    assert sp.I.evalf() == 1j
    assert (x**2 + y).evalf({x: 2, y: 3}) == 7
    assert x.evalf() == x  # free symbol stays symbolic

    assert (x + y).subs({x: 1, y: 2}) == 3
    assert (x + y).subs(x, 1) == y + 1
    assert (x + y).subs([(x, 1), (y, 2)]) == 3
    assert (x + y).subs([x, y], [3, 4]) == 7
    assert float(sp.sqrt(2)) == pytest.approx(math.sqrt(2))
    assert complex(sp.I) == 1j
    assert int(sp.Integer(7)) == 7
    assert abs(x).is_Function
def test_matrix_ergonomics():
    x = zym.symbols("m_x")
    a = sp.Matrix([[1, 2], [3, 4]])
    b = sp.Matrix([[1, 0], [0, 1]])
    assert a[0, 1] == 2 and a[-1, -1] == 4
    assert a.T.tolist() == [[1, 3], [2, 4]]
    assert (a + b).tolist() == [[2, 2], [3, 5]]
    assert (a - b).tolist() == [[0, 2], [3, 3]]
    assert (a * b).tolist() == [[1, 2], [3, 4]]
    assert (a @ b).tolist() == [[1, 2], [3, 4]]
    assert (a * 2).tolist() == [[2, 4], [6, 8]]
    assert (2 * a).tolist() == [[2, 4], [6, 8]]
    assert (-a).tolist() == [[-1, -2], [-3, -4]]
    assert a == sp.Matrix([[1, 2], [3, 4]])
    assert a != b

    symbolic = sp.Matrix([[x * x, 0], [0, x]])
    assert symbolic.simplify()[0, 0] == x**2
    substituted = symbolic.subs({x: 2}).simplify()
    assert substituted.tolist() == [[4, 0], [0, 2]]
    assert symbolic.applyfunc(lambda entry: entry + 1).tolist() == [
        [x * x + 1, 1],
        [1, x + 1],
    ]

    assert sp.Matrix([x, 2]).shape == (2, 1)
    assert sp.Matrix(2, 3, [1, 2, 3, 4, 5, 6]).tolist() == [
        [1, 2, 3],
        [4, 5, 6],
    ]
    assert sp.Matrix([]).shape == (0, 0)
    assert sp.eye(2).tolist() == [[1, 0], [0, 1]]
    assert sp.zeros(2, 3).shape == (2, 3)
    assert sp.ones(2).tolist() == [[1, 1], [1, 1]]
    assert sp.diag(1, 2, 3).tolist() == [[1, 0, 0], [0, 2, 0], [0, 0, 3]]
def test_eigenvals_matches_sympy():
    import sympy as real

    # Symbolic 2x2: compare numerically at random points.
    a, b, c, d = sp.symbols("eig_a eig_b eig_c eig_d")
    ours_matrix = sp.Matrix([[a, b], [c, d]])
    real_matrix = real.Matrix(
        [[real.Symbol("eig_a"), real.Symbol("eig_b")],
         [real.Symbol("eig_c"), real.Symbol("eig_d")]]
    )
    ours = list(ours_matrix.eigenvals())
    theirs = list(real_matrix.eigenvals())
    assert len(ours) == len(theirs) == 2
    rng = random.Random(3)
    for _ in range(6):
        values = {
            name: real.Rational(rng.choice([-3, -1, 1, 2, 3]), rng.choice([1, 2]))
            for name in ("eig_a", "eig_b", "eig_c", "eig_d")
        }
        zym_point = {
            a: zym.Rational(values["eig_a"].p, values["eig_a"].q),
            b: zym.Rational(values["eig_b"].p, values["eig_b"].q),
            c: zym.Rational(values["eig_c"].p, values["eig_c"].q),
            d: zym.Rational(values["eig_d"].p, values["eig_d"].q),
        }
        real_point = {
            real.Symbol(name): value for name, value in values.items()
        }
        got = sorted(
            (complex(root.evalf(zym_point)) for root in ours),
            key=lambda z: (z.real, z.imag),
        )
        want = sorted(
            (complex(root.subs(real_point).evalf()) for root in theirs),
            key=lambda z: (z.real, z.imag),
        )
        assert all(abs(g - w) < 1e-9 for g, w in zip(got, want))

    # Integer 3x3 cases, compared exactly against SymPy's multiplicity dict.
    cases = [
        ([[2, 1, 0], [0, 2, 1], [0, 0, 3]], "triangular"),
        ([[2, 1, 0], [1, 2, 0], [0, 0, 3]], "symmetric"),
        ([[2, 1, 0], [0, 2, 1], [0, 0, 2]], "defective"),
    ]
    for rows, label in cases:
        got = zym.Matrix(rows).eigenvals()
        want = real.Matrix(rows).eigenvals()
        assert {int(k): v for k, v in got.items()} == {
            int(k): int(v) for k, v in want.items()
        }, label

    # 1x1 and 0x0.
    assert zym.Matrix([[5]]).eigenvals() == {sp.Integer(5): 1}
    assert zym.Matrix([]).eigenvals() == {}

    # Irreducible degree-5 companion matrix (x^5 - x + 1) -> clear error.
    companion = zym.Matrix(
        [[0, 1, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [-1, 1, 0, 0, 0]]
    )
    with pytest.raises(NotImplementedError, match="degree >= 5"):
        companion.eigenvals()
def test_eigenvals_zero_big_leak():
    context = zym.Context()
    a, b, c, d = context.symbols("leak_a leak_b leak_c leak_d")
    matrix = zym.Matrix([[a, b], [c, d]])
    before = context.stats()
    for _ in range(50):
        matrix.eigenvals()
    after = context.stats()
    assert after["base_big"] - before["base_big"] == 0
    assert after["scratch_nodes"] == 0
def test_lambdify_bode_100k_and_sweep_regression():
    import numpy as np
    import sympy as real

    s, R1, R2, C, gm = sp.symbols("bode_s bode_R1 bode_R2 bode_C bode_gm")
    H = gm * R1 * R2 / (R1 + R2 + s * C * R1 * R2)
    derivatives = [H, sp.diff(H, R1), sp.diff(H, C)]
    zym_func = sp.lambdify((s, R1, R2, C, gm), derivatives)

    n = 100_000
    omega = 2 * np.pi * np.logspace(0, 6, n)
    s_array = np.zeros(n, dtype=np.complex128)
    s_array.imag = omega
    params = (1e-3, 1e3, 1e-9, 2e-3)
    got = zym_func(s_array, *params)

    rs, r_r1, r_r2, r_c, r_gm = real.symbols("rs rR1 rR2 rC rgm")
    H_real = r_gm * r_r1 * r_r2 / (
        r_r1 + r_r2 + rs * r_c * r_r1 * r_r2
    )
    reference_func = real.lambdify(
        (rs, r_r1, r_r2, r_c, r_gm),
        [H_real, real.diff(H_real, r_r1), real.diff(H_real, r_c)],
        "numpy",
    )
    reference = reference_func(s_array, *params)
    for value, want in zip(got, reference):
        rel = np.max(np.abs(value - want) / np.maximum(np.abs(want), 1e-300))
        assert rel < 1e-13, rel

    # Zero-copy SweepSession must keep its Phase 6C.2 speed.
    program = zym.compile(derivatives, vars=[s], params=[R1, R2, C, gm])
    out = np.zeros((3, n), dtype=np.complex128)
    with program.create_complex_session([s_array], out) as session:
        session.run_params(list(params))
        timings = []
        for _ in range(7):
            start = time.perf_counter()
            session.run_params(list(params))
            timings.append(time.perf_counter() - start)
    best_ms = min(timings) * 1e3
    print(f"\nSweepSession.run_params 100k: {best_ms:.3f} ms")
    # Batch C12d gate: a 100k-point complex sweep stays under 0.40 ms.  Steady
    # state is ~0.13 ms; the slack covers a cold first process (page faults,
    # frequency ramp), which measures ~0.38 ms.
    assert best_ms < 0.40, best_ms
    for row in range(3):
        rel = np.max(
            np.abs(out[row] - reference[row])
            / np.maximum(np.abs(reference[row]), 1e-300)
        )
        assert rel < 1e-13, rel
def test_lambdify_scalar_array_and_out():
    import numpy as np

    x, y = sp.symbols("lam_x lam_y")
    f = sp.lambdify((x, y), x * y + 1)

    # All-scalar call.
    assert f(2.0, 3.0) == pytest.approx(7.0)
    # Real array with scalar parameter.
    values = np.array([1.0, 2.0, 3.0])
    assert np.allclose(f(values, 2.0), [3.0, 5.0, 7.0])
    # Complex array.
    complex_values = np.array([1j, 2j], dtype=np.complex128)
    assert np.allclose(f(complex_values, 1.0), [1 + 1j, 1 + 2j])
    # Complex scalar.
    assert f(1j, 2.0) == pytest.approx(1 + 2j)

    # out= writes in place.
    target = np.zeros(3)
    returned = f(values, 2.0, out=target)
    assert returned is target
    assert np.allclose(target, [3.0, 5.0, 7.0])

    # Multi-output and Matrix outputs.
    multi = sp.lambdify([x], [x**2, x + 1])(np.array([2.0, 3.0]))
    assert np.allclose(multi[0], [4.0, 9.0])
    assert np.allclose(multi[1], [3.0, 4.0])
    matrix = sp.lambdify([x], sp.Matrix([[x, 1], [0, x]]))(2.0)
    assert matrix == [[2.0, 1.0], [0.0, 2.0]]

    with pytest.raises(NotImplementedError):
        sp.lambdify([x], x, modules={"sin": math.sin})
def test_custom_function_rewrites_preserve_arguments():
    x, y = sp.symbols("cfr_x cfr_y")
    f = sp.Function("cfr_f")
    g = sp.Function("cfr_g")
    h = sp.Function("cfr_h")
    one = sp.Integer(1)

    identity = sp.sin(x) ** 2 + sp.cos(x) ** 2

    assert sp.simplify(f(identity)) == f(one)
    assert sp.simplify(g(identity, y)) == g(one, y)
    assert sp.simplify(h()) == h()
    assert g(x, y).subs(x, 2) == g(sp.Integer(2), y)

    nested = f(g(identity, x), y)
    assert sp.simplify(nested) == f(g(one, x), y)
def test_custom_function_bridge_round_trip_arity():
    x, y = sp.symbols("cfb_x cfb_y")
    f = sp.Function("cfb_f")
    g = sp.Function("cfb_g")
    h = sp.Function("cfb_h")

    for expr in (h(), f(x), g(x, y)):
        converted = zym.to_sympy(expr)
        restored = zym.from_sympy(converted)
        assert restored == expr
        assert len(restored.args) == len(expr.args)


# ======================================================================
# Relations, inert nodes, pickle and printing
# ======================================================================

def test_relational_operators_and_constructors():
    x, y = sp.symbols("e2rel_x e2rel_y")
    assert (sp.Integer(2) <= 0) is False
    assert (sp.Rational(1, 2) > 0) is True

    relation = x < 1
    assert relation.op_kind == "Relation"
    assert relation.lhs == x and relation.rhs == sp.Integer(1)
    assert relation.rel_op == "<"
    assert relation.is_Relational is True
    with pytest.raises(TypeError, match="cannot determine truth value"):
        bool(relation)
    assert bool(sp.Symbol("e2pos", positive=True) > 0) is True
    assert bool(sp.Symbol("e2pos", positive=True) < 0) is False

    assert sp.Eq(x, x) is True
    assert sp.Eq(1, 1) is True
    assert sp.Eq(sp.Float(1.0), 1) is True
    assert sp.Eq(x, y).rel_op == "=="
    assert sp.Ne(x, x) is False
    assert sp.Ne(1, 2) is True
    assert sp.Ne(x, y).rel_op == "!="
    assert sp.Lt(x, y).rel_op == "<"
    assert sp.Le(x, y).rel_op == "<="
    assert sp.Gt(x, y).rel_op == ">"
    assert sp.Ge(x, y).rel_op == ">="

    assert isinstance(relation, sp.Relational)
    assert isinstance(relation, sp.StrictLessThan)
    assert not isinstance(relation, sp.GreaterThan)
    assert sp.Equality is sp.Eq and sp.Unequality is sp.Ne

    # Structural operations work on relations.
    assert (x < y).has(sp.Lt) and (x < y).has(x)
    assert (x < y).free_symbols == {x, y}
    substituted = (x < y).subs([(x, sp.Integer(1)), (y, sp.Integer(2))])
    assert substituted.lhs == 1 and substituted.rhs == 2
    replaced = (x < y).xreplace({x: sp.Integer(0)})
    assert replaced.lhs == 0
def test_inert_nodes_are_real_expressions():
    x, y = sp.symbols("e2int_x e2int_y")

    indefinite = sp.Integral(x, x)
    assert indefinite.op_kind == "Integral"
    assert indefinite.has(sp.Integral) and indefinite.has(x)
    # SymPy keeps the integration variable in an *indefinite* integral.
    assert indefinite.free_symbols == {x}
    assert indefinite.doit() == x**2 / 2

    definite = sp.Integral(x * y, (x, 0, 1))
    assert definite.op_kind == "Integral"
    # ... and excludes it in the definite form.
    assert definite.free_symbols == {y}
    assert definite.doit() == y / 2
    assert definite.subs([(y, sp.Integer(2))]).doit() == 1

    multi = sp.Integral(x * y, (x, 0, 1), y)
    assert multi.op_kind == "Integral"
    # The outer indefinite integral keeps its own variable, matching SymPy.
    assert multi.free_symbols == {y}
    assert sp.Integral(x * y, (x, 0, 1), (y, 0, 1)).free_symbols == set()

    limit = sp.Limit(sp.sin(x) / x, x, 0)
    assert limit.op_kind == "Limit"
    assert limit.has(sp.Limit)
    assert limit.free_symbols == set()
    assert limit.doit() == 1
    assert sp.Limit(x, x, 0, dir="+").limit_dir == "+"

    total = sp.Sum(x + y, (x, 1, 3))
    assert total.op_kind == "Sum"
    assert total.free_symbols == {y}
    assert total.doit() == 3 * y + 6

    product = sp.Product(x + y, (x, 1, 3))
    assert product.op_kind == "Product"
    assert product.has(sp.Product)
    assert product.free_symbols == {y}
    assert sp.expand(product.doit()) == sp.expand((y + 1) * (y + 2) * (y + 3))

    assert sp.Integer(1).has(sp.Integral) is False
def test_pickle_preserves_symbol_assumptions_and_isolates_conflicts():
    assumed = sp.Symbol("e2pickle_R", positive=True)
    payload = assumed + 1
    restored = pickle.loads(pickle.dumps(payload))
    (symbol,) = list(restored.free_symbols)
    assert symbol.is_positive is True and symbol.is_real is True

    # Conflicting pre-existing default-context symbol: unpickling must fall
    # back to a private context instead of raising.
    sp.Symbol("e2pickle_conf", positive=True)
    private = sp.Context()
    negative = private.symbol("e2pickle_conf", negative=True)
    expression = negative * 2
    rebuilt = pickle.loads(pickle.dumps(expression))
    (symbol,) = list(rebuilt.free_symbols)
    assert symbol.is_negative is True and symbol.is_positive is False

    matrix = sp.Matrix([[assumed, 1], [2, assumed**2]])
    matrix2 = pickle.loads(pickle.dumps(matrix))
    assert matrix2.shape == (2, 2)
    assert matrix2[0, 0] == matrix[0, 0]
    assert matrix2[1, 1] == matrix[1, 1]
    (symbol,) = list(matrix2.free_symbols)
    assert symbol.is_positive is True
def test_sympy_bridge_preserves_assumptions_relations_and_inert_nodes():
    assumed = sp.Symbol("e2bridge_R", positive=True)
    converted = sp.to_sympy(assumed)
    assert converted.is_positive is True and converted.is_real is True
    back = sp.from_sympy(converted)
    assert back.is_positive is True and back.is_real is True

    zero = sp.Symbol("e2bridge_zero", zero=True)
    assert sp.to_sympy(zero).is_zero is True
    assert sp.from_sympy(sp.to_sympy(zero)).is_zero is True

    for index, assumption in enumerate(
        ("real", "negative", "nonnegative", "nonpositive", "integer", "nonzero", "finite")
    ):
        symbol = sp.Symbol(f"e2bridge_a{index}", **{assumption: True})
        converted = sp.to_sympy(symbol)
        assert getattr(converted, f"is_{assumption}") is True, assumption
        back = sp.from_sympy(converted)
        assert getattr(back, f"is_{assumption}") is True, assumption

    x, y = sp.symbols("e2bridge_x e2bridge_y")
    for relation in (x < y, x <= y, x > y, x >= y, sp.Eq(x, y), sp.Ne(x, y)):
        round_trip = sp.from_sympy(sp.to_sympy(relation))
        assert round_trip.rel_op == relation.rel_op
        assert round_trip.lhs == relation.lhs
        assert round_trip.rhs == relation.rhs

    inert = sp.Integral(x * y, (x, 0, 1))
    round_trip = sp.from_sympy(sp.to_sympy(inert))
    assert round_trip.op_kind == "Integral"
    assert round_trip.doit() == inert.doit()

    multi = sp.Integral(x * y, (x, 0, 1), (y, 0, 1))
    round_trip = sp.from_sympy(sp.to_sympy(multi))
    assert round_trip.free_symbols == set()
    assert round_trip.doit() == sp.Rational(1, 4)
    assert multi.doit() == sp.Rational(1, 4)
def test_matrix_from_sympy_preserves_shape_and_conformance():
    x = sp.Symbol("e2mat_x")
    source = real.Matrix([[x, 1], [2, x]])
    matrix = sp.Matrix(source)
    assert (matrix.rows, matrix.cols) == (2, 2)
    assert matrix.shape == (2, 2)

    assert matrix.T.shape == (2, 2)
    assert matrix.H.shape == (2, 2)
    assert matrix.conjugate().shape == (2, 2)
    assert matrix.norm() == sp.sqrt(2 * sp.Abs(x) ** 2 + 5)
    assert matrix.rank() == 2
    assert matrix.nullspace() == []
    assert matrix.det() == x**2 - 2
    assert matrix.inv().shape == (2, 2)
    assert matrix.LUsolve(sp.Matrix([[1], [2]])).shape == (2, 1)
    solution, params = matrix.gauss_jordan_solve(sp.Matrix([[1], [2]]))
    assert solution.shape == (2, 1) and params.shape[0] == 0
    lam = sp.Symbol("e2mat_lam")
    assert sp.Poly(matrix.charpoly(lam), lam).degree() == 2
    assert matrix.applyfunc(sp.expand).shape == (2, 2)

    # A 3x1 foreign matrix must stay a column, not flatten to a 3x1 or 1x3.
    column = sp.Matrix(real.Matrix([[1], [2], [3]]))
    assert (column.rows, column.cols) == (3, 1)
def test_tri_state_predicate_table_against_sympy():
    properties = (
        "is_zero",
        "is_nonzero",
        "is_finite",
        "is_real",
        "is_positive",
        "is_negative",
        "is_nonnegative",
        "is_nonpositive",
        "is_integer",
    )
    cases = [
        (sp.Integer(0), real.Integer(0)),
        (sp.Integer(1), real.Integer(1)),
        (sp.Integer(-2), real.Integer(-2)),
        (sp.Rational(1, 2), real.Rational(1, 2)),
        (sp.Rational(-3, 4), real.Rational(-3, 4)),
        (sp.Float(0.0), real.Float(0.0)),
        (sp.Float(1.5), real.Float(1.5)),
        (sp.Float(-2.5), real.Float(-2.5)),
        (sp.Float(3.0), real.Float(3.0)),
        (sp.Float("1e-616", 40), real.Float("1e-616", 40)),
        (sp.Float("-1e-616", 40), real.Float("-1e-616", 40)),
        (sp.Float("1e616", 40), real.Float("1e616", 40)),
        (sp.Float("3.0", 40), real.Float("3.0", 40)),
        (sp.Float(0, 50), real.Float(0, 50)),
        (sp.pi, real.pi),
        (sp.E, real.E),
        (sp.I, real.I),
        (sp.oo, real.oo),
        (sp.neg_oo, -real.oo),
        (sp.zoo, real.zoo),
        (sp.nan, real.nan),
    ]
    for mine, theirs in cases:
        for prop in properties:
            assert getattr(mine, prop) == getattr(theirs, prop), (mine, prop)
        assert mine.is_constant() == theirs.is_constant(), mine
        assert mine.is_number == theirs.is_number, mine

    # Compound expressions use explicit assumptions so both engines see the
    # same real/finite inputs. Zym deliberately keeps `is_finite is True` for
    # the circuit-style `Parallel` and reciprocal nodes (existing contract);
    # everything else must agree.
    ctx = sp.Context()
    R1 = ctx.symbol("R1", real=True, finite=True)
    w = ctx.symbol("w", real=True, finite=True)
    R2 = ctx.symbol("R2", real=True, finite=True)
    C = ctx.symbol("C", real=True, finite=True)
    z = ctx.symbol("z", real=True, finite=True)
    I = ctx.parse("I")
    sR1, sw, sR2, sC, sz = real.symbols("R1 w R2 C z", real=True, finite=True)
    compound = [
        (R1 + I * w, sR1 + real.I * sw, {"is_real"}),
        (sp.Abs(R1 + I * w), real.Abs(sR1 + real.I * sw), set()),
        (1 / (R1 + I * w * R1 * C), 1 / (sR1 + real.I * sw * sR1 * sC), {"is_finite"}),
        (z.re(), real.re(sz), set()),
        (z.im(), real.im(sz), set()),
    ]
    for mine, theirs, skip in compound:
        for prop in properties:
            if prop in skip:
                continue
            assert getattr(mine, prop) == getattr(theirs, prop), (theirs, prop)
def test_cancel_guards_are_exposed():
    x = sp.Symbol("e2cancel_x")
    expression, status = sp.cancel_with_status((x**2 - 1) / (x - 1))
    assert status == sp.CancelStatus.Exact
    assert expression == x + 1
    assert sp.CANCEL_MAX_OPS > 0 and sp.CANCEL_MAX_TERMS > 0
    assert sp.cancel_exact((x**2 - 1) / (x - 1)) == x + 1
def test_structural_normal_forms():
    x = sp.Symbol("e2struct_x")
    a, b, eps = sp.symbols("e2struct_a e2struct_b e2struct_eps")
    nested = (a / eps) / (b / eps + sp.Symbol("e2struct_c"))
    normalized = sp.sympify(nested).rat_normal()
    assert sp.sympy_str(normalized) == "e2struct_a/(e2struct_c*e2struct_eps + e2struct_b)"

    numerator, denominator = sp.fraction((x**2 - 1) / (x - 1))
    assert sp.expand(numerator) == x**2 - 1
    assert denominator == x - 1
    assert sp.cancel((x**2 - 1) / (x - 1)) == x + 1

    expression = (x - 1) ** 2 * (x + 2)
    unit, factors = sp.factor_list(expression)
    assert unit == 1
    assert sorted(multiplicity for _, multiplicity in factors) == [1, 2]

    roots = sp.roots(x**5 - x - 1, x)
    assert len(roots) == 5
    assert all(root.op_kind == "RootOf" for root in roots)

    coefficients = sp.expand(a * x**2 + b * x + 3).poly_coeffs(x)
    assert coefficients == [a, b, sp.Integer(3)]
def test_sympy_str_and_latex_match_live_sympy():
    C1, C2, R0, R1, R2, s = sp.symbols("C1 C2 R0 R1 R2 s")
    expression = (
        C1 * C2 * R0 * R1 * s**2
        + C1 * C2 * R0 * R2 * s**2
        + C1 * C2 * R1 * R2 * s**2
    )
    reference = real.sympify(
        "C1*C2*R0*R1*s**2 + C1*C2*R0*R2*s**2 + C1*C2*R1*R2*s**2"
    )
    assert sp.sympy_str(expression) == real.sstr(reference)
    assert sp.sympy_latex(expression) == real.latex(reference)

    rl = sp.Symbol("Rl")
    vin = sp.Symbol("Vin")
    v0 = sp.Symbol("V0")
    r12 = sp.Symbol("R12")
    for mine, name in ((rl, "Rl"), (vin, "Vin"), (v0, "V0"), (r12, "R12")):
        assert sp.sympy_latex(mine) == real.latex(real.Symbol(name))
        assert sp.sympy_str(mine) == real.sstr(real.Symbol(name))

    # The default printers remain untouched and losslessly parseable.
    assert sp.sstr(v0) == "V0"
    assert sp.sstr(sp.Symbol("e2default_x") ** 2) == "e2default_x**2"
    assert sp.printing.sympy_str(expression) == sp.sympy_str(expression)
def test_zero_dependency_subprocess_bigfloat():
    code = textwrap.dedent(
        """
        import sys
        import pickle
        import zym.sympy_compat as sp

        x = sp.Symbol("x")
        rel = x < 1
        assert rel.op_kind == "Relation"
        assert sp.Integral(x, (x, 0, 1)).doit() == sp.Rational(1, 2)
        assert sp.Limit(sp.sin(x) / x, x, 0).doit() == 1
        assert sp.Sum(x, (x, 1, 3)).doit() == 6
        assert sp.Product(x, (x, 1, 3)).doit() == 6
        assert "RootOf" in sp.sstr(next(iter(sp.roots(x**5 - x - 1, x))))
        assert sp.sympy_str(x**2 + 1) == "x**2 + 1"
        assert "x" in sp.sympy_latex(x)
        payload = pickle.loads(pickle.dumps(sp.Symbol("p", positive=True) + 1))
        assert next(iter(payload.free_symbols)).is_positive is True
        assert sp.cancel_with_status((x**2 - 1) / (x - 1))[1] == sp.CancelStatus.Exact
        approx = sp.N(sp.Expr.root_of(x**5 - x - 1, x, 0), 40)
        assert "sympy" not in sys.modules, sorted(
            name for name in sys.modules if "sympy" in name
        )
        assert "mpmath" not in sys.modules, sorted(
            name for name in sys.modules if "mpmath" in name
        )
        """
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ======================================================================
# Arbitrary precision: BigFloat, evalf_mp and nroots_mp
# ======================================================================

getcontext().prec = 100
def _dec(value, digits=50) -> Decimal:
    """Decimal value of a Zym or SymPy numeric expression."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    if hasattr(value, "evalf") and not hasattr(value, "op_kind"):
        value = value.evalf(digits)
        return Decimal(sympy_sstr(value))
    return Decimal(str(sp.N(value, digits)))
def sympy_sstr(value) -> str:
    return str(value)
def _complex_parts(expr, digits=50):
    re_expr, im_expr = sp.re(expr), sp.im(expr)
    return _dec(re_expr, digits), _dec(im_expr, digits)
def _sorted_roots(roots):
    def key(expr):
        value = complex(sp.N(expr, 30))
        return (value.imag == 0.0, value.real, value.imag)

    return sorted(roots, key=key)
def test_zero_dependency_subprocess_bigfloat():
    code = textwrap.dedent(
        """
        import sys
        import zym
        import zym.sympy_compat as sp

        s = sp.Symbol("s")
        value = sp.N(sp.pi, 50)
        tiny = sp.Float("1.380649e-23", 40)
        roots = sp.Poly((s + 100) * (s + 10**6) * (s + 10**10), s).nroots(n=40)
        assert len(roots) == 3
        assert "1.380649e-23" in str(tiny)
        assert "3.141592653589793238462643383279502884197" in str(value)
        assert "sympy" not in sys.modules, sorted(k for k in sys.modules if "sympy" in k)
        assert "mpmath" not in sys.modules, sorted(k for k in sys.modules if "mpmath" in k)
        print("ZERO_DEP_OK")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr
    assert "ZERO_DEP_OK" in done.stdout
def test_high_precision_accuracy_vs_sympy():
    sympy = pytest.importorskip("sympy")

    third = sp.N(sp.Rational(1, 3), 40)
    sym_third = sympy.N(sympy.Rational(1, 3), 40)
    assert abs(_dec(third, 45) - Decimal(str(sym_third))) < Decimal("1e-39")

    pi50 = sp.N(sp.pi, 50)
    sym_pi = sympy.N(sympy.pi, 50)
    assert abs(_dec(pi50, 55) - Decimal(str(sym_pi))) < Decimal("1e-49")

    a = sp.Float("1.0000000000000000000000001", 40)
    b = sp.Float("1.0000000000000000000000002", 40)
    assert a != b
    diff = sp.N(b - a, 40)
    assert abs(_dec(diff, 45) - Decimal("1e-25")) < Decimal("1e-38")

    one50 = sp.Float(1, 50)
    assert one50._prec >= 166
    assert one50._dps >= 50
    zero50 = sp.Float(0, 50)
    assert zero50._prec >= 166
    assert zero50._dps >= 50
def test_partial_evaluation_and_matrix():
    x = sp.Symbol("x")
    expr = sp.N(sp.pi * x + sp.Rational(1, 3), 40)
    assert x in expr.free_symbols
    assert "3.141592653589793238462643383279502884197" in str(expr)
    at_one = sp.N(expr.subs({x: 1}), 40)
    expected = _dec(sp.N(sp.pi + sp.Rational(1, 3), 45), 45)
    assert abs(_dec(at_one, 45) - expected) < Decimal("1e-37")

    matrix = sp.Matrix([[sp.pi, sp.Rational(1, 3)], [sp.Integer(2), sp.I]])
    evaluated = sp.N(matrix, 40)
    assert "3.141592653589793238462643383279502884197" in str(evaluated[0, 0])
    assert "0.3333333333333333333333333333333333333333" in str(evaluated[0, 1])
def test_pretty_display_has_no_escape_leak():
    value = sp.Float("1.380649e-23", 40)
    for text in (str(value), sp.sstr(value)):
        assert "bigfloat(" not in text
        assert "1.380649e-23" in text
    latex = sp.latex(value)
    assert "bigfloat(" not in latex
    assert "10^{-23}" in latex
    pi = sp.N(sp.pi, 50)
    assert "bigfloat(" not in sp.sstr(pi)
    assert "3.1415926535897932384626433832795028841971693993751" in str(pi)
def test_to_from_sympy_preserves_precision():
    sympy = pytest.importorskip("sympy")
    text = "1.234567890123456789012345678901234567890"
    value = sp.Float(text, 40)
    converted = to_sympy(value)
    assert isinstance(converted, sympy.Float)
    assert getattr(converted, "_prec", 0) >= 130
    back = from_sympy(converted)
    assert back.op_kind == "BigFloat"
    assert back._prec >= 130
    assert abs(Decimal(str(back)) - Decimal(text)) < Decimal("1e-38")
def _root_errors(ours, theirs, relative: bool):
    import sympy

    assert len(ours) == len(theirs)
    got_values = [(complex(sp.N(r, 30)),) for r in ours]
    got_values = [g[0] for g in got_values]
    want_exprs = list(theirs)
    want_values = [complex(sympy.N(r, 30)) for r in want_exprs]
    errors = []
    for got, got_value in zip(ours, got_values):
        index = min(
            range(len(want_values)),
            key=lambda i: abs(want_values[i] - got_value),
        )
        want = want_exprs.pop(index)
        want_value = want_values.pop(index)
        got_re, got_im = _complex_parts(got, 45)
        want_re = Decimal(str(sympy.N(sympy.re(want), 45)))
        want_im = Decimal(str(sympy.N(sympy.im(want), 45)))
        # SymPy's multiple real roots carry ~1e-30 imaginary noise at n=40;
        # snap simultaneously-tiny imaginary parts before comparing.
        if abs(got_im) < Decimal("1e-25") and abs(want_im) < Decimal("1e-25"):
            got_im = want_im = Decimal(0)
        err_re, err_im = abs(got_re - want_re), abs(got_im - want_im)
        if relative:
            scale = max(abs(want_re), abs(want_im), Decimal(1))
            err_re /= scale
            err_im /= scale
        errors.append(max(err_re, err_im))
        assert abs(complex(want_value) - got_value) < max(1e-20, abs(got_value) * 1e-20)
    return max(errors)
def test_stiff_and_multiple_nroots_vs_sympy():
    sympy = pytest.importorskip("sympy")
    s = sp.Symbol("s")
    rs = sympy.Symbol("s")

    stiff = (s + 100) * (s + 10**6) * (s + 10**10)
    ours = sp.Poly(stiff, s).nroots(n=40)
    theirs = sympy.Poly(sympy.expand((rs + 100) * (rs + 10**6) * (rs + 10**10)), rs).nroots(n=40)
    assert _root_errors(ours, theirs, relative=True) < Decimal("1e-35")

    multi = s**2 * (s + 3) ** 2 * (s**2 + 2 * s + 5)
    ours = sp.Poly(multi, s).nroots(n=40)
    theirs = sympy.Poly(
        sympy.expand(rs**2 * (rs + 3) ** 2 * (rs**2 + 2 * rs + 5)), rs
    ).nroots(n=40, maxsteps=800)
    assert _root_errors(ours, theirs, relative=True) < Decimal("1e-33")

    wilkinson = sp.Integer(1)
    sym_wilkinson = sympy.Integer(1)
    for k in range(1, 13):
        wilkinson *= s - k
        sym_wilkinson *= rs - k
    ours = sp.Poly(wilkinson, s).nroots(n=50)
    theirs = sympy.Poly(sympy.expand(sym_wilkinson), rs).nroots(n=50)
    assert _root_errors(ours, theirs, relative=False) < Decimal("1e-38")

    complex_poly = (s - (1 + 2 * sp.I)) * (s - (-3 + sp.Rational(1, 2) * sp.I))
    ours = sp.Poly(complex_poly, s).nroots(n=40)
    expected_re_im = [(1, 2), (-3, Fraction(1, 2))]
    got = sorted((complex(sp.N(r, 30)) for r in ours), key=lambda z: (z.real, z.imag))
    want = sorted(
        (complex(1, 2), complex(-3, 0.5)), key=lambda z: (z.real, z.imag)
    )
    for g, w in zip(got, want):
        assert abs(g - w) < 1e-35
def test_fourth_order_filter_timing_vs_sympy():
    sympy = pytest.importorskip("sympy")
    s = sp.Symbol("s")
    rs = sympy.Symbol("s")
    poles = [-10_000_000, -1_000_000, -100_000, -10_000]
    poly = sp.Integer(1)
    sym_poly = sympy.Integer(1)
    for pole in poles:
        poly *= s - pole
        sym_poly *= rs - pole
    expr = sp.expand(poly)
    sym_expr = sympy.expand(sym_poly)

    start = time.perf_counter()
    ours = sp.Poly(expr, s).nroots(n=40)
    zym_time = time.perf_counter() - start

    start = time.perf_counter()
    theirs = sympy.Poly(sym_expr, rs).nroots(n=40, maxsteps=200)
    sympy_time = time.perf_counter() - start

    assert _root_errors(ours, theirs, relative=True) < Decimal("1e-35")
    print(f"nroots(4th-order, n=40): zym={zym_time*1e3:.3f} ms sympy={sympy_time*1e3:.3f} ms")
def test_recursive_assumptions_vs_sympy():
    sympy = pytest.importorskip("sympy")
    R1, R2, C = sp.symbols("R1_s2 R2_s2 C_s2", positive=True)
    w = sp.Symbol("w_s2", real=True, positive=True)
    sr1, sr2, sc = sympy.symbols("R1_s2 R2_s2 C_s2", positive=True)
    sw = sympy.Symbol("w_s2", real=True, positive=True)

    assert (R1 + R2).is_positive is True
    assert (R1 * R2).is_positive is True
    assert sp.Parallel(R1, R2).is_positive is True
    assert sp.sqrt(R1).is_positive is True
    assert (1 / (R1 + sp.I * w * R1 * R2 * C)).is_finite is True
    assert (R1 + sp.I * w).is_real is False
    assert sp.Abs(R1 + sp.I * w).is_positive is True
    x = sp.Symbol("x")
    assert sp.re(x).is_real is True
    assert sp.zoo.is_finite is False
    assert (R1 + 1).is_number is False
    assert (sp.pi + 1).is_number is True

    # SymPy agrees on the core predicates.
    assert (sr1 + sr2).is_positive is True
    assert (sr1 * sr2).is_positive is True
    assert sympy.sqrt(sr1).is_positive is True
    assert (sr1 + sympy.I * sw).is_real is False
    assert sympy.Abs(sr1 + sympy.I * sw).is_positive is True
    assert sympy.zoo.is_finite is False
def test_symbolic_complex_decomposition_and_noise():
    sympy = pytest.importorskip("sympy")
    R1, C = sp.symbols("R1_s2b C_s2b", positive=True)
    w = sp.Symbol("w_s2b", real=True, positive=True)
    H = 1 / (1 + sp.I * w * R1 * C)

    re_h, im_h = sp.re(H), sp.im(H)
    assert re_h.is_real is True and im_h.is_real is True
    assert sp.conjugate(H) != H
    assert H.as_real_imag() == (re_h, im_h)

    substitutions = {w: 1000, R1: 1000, C: sp.Rational(1, 10**6)}
    sym_subs = {
        sympy.Symbol("w_s2b"): 1000,
        sympy.Symbol("R1_s2b"): 1000,
        sympy.Symbol("C_s2b"): sympy.Rational(1, 10**6),
    }
    sym_h = 1 / (
        1
        + sympy.I
        * sympy.Symbol("w_s2b")
        * sympy.Symbol("R1_s2b")
        * sympy.Symbol("C_s2b")
    )

    # H(w=1000, R=1000, C=1e-6) = 1/(1+I) = 1/2 - I/2.
    for expr, expected in [(sp.re(H), 0.5), (sp.im(H), -0.5)]:
        value = sp.N(expr.subs(substitutions), 40)
        got = Decimal(str(value))
        assert abs(got - Decimal(str(expected))) < Decimal("1e-35")

    sym_value = sympy.N(sym_h.subs(sym_subs), 40)
    ours_value = sp.N(H.subs(substitutions), 40)
    assert abs(_complex_parts(ours_value)[0] - Decimal(str(sympy.re(sym_value)))) < Decimal("1e-35")
    assert abs(_complex_parts(ours_value)[1] - Decimal(str(sympy.im(sym_value)))) < Decimal("1e-35")

    gain = sp.N(
        20 * sp.log(sp.Abs(H.subs(substitutions)), 10),
        40,
    )
    sym_gain = sympy.N(
        20 * sympy.log(sympy.Abs(sym_h.subs(sym_subs)), 10), 40
    )
    assert abs(_dec(gain, 45) - Decimal(str(sym_gain))) < Decimal("1e-35")


# ======================================================================
# Migration regressions from downstream compatibility work
# ======================================================================

def _real_sympy():
    sympy = pytest.importorskip("sympy")
    return sympy
def test_sympify_and_subs_accept_foreign_sympy_objects():
    real = _real_sympy()
    s = real.Symbol("s")
    raw = real.Mul(s + 1, real.Pow(s + 1, -1, evaluate=False), evaluate=False)
    assert sp.sympify(raw) == 1

    native_x = sp.Symbol("x")
    assert sp.sympify(real.Symbol("x")) == native_x
    # Two-argument `subs` must treat a foreign SymPy symbol as a scalar target.
    assert (native_x + 1).subs(real.Symbol("x"), real.Integer(2)) == 3
    assert (native_x + sp.Symbol("y")).subs(
        {native_x: 1, sp.Symbol("y"): 2}
    ) == 3
def test_cancel_keeps_canonical_fraction_and_handles_big_rationals():
    s, r, d = sp.symbols("s R d")
    cancelled = ((s + r) / (s + 2 * r)).cancel()
    numerator, denominator = sp.fraction(cancelled)
    assert numerator == s + r
    assert denominator == s + 2 * r

    # A 10**27 denominator must survive the numerator/denominator split; the
    # old i64 parse silently turned it into 1 and dropped the denominator.
    residual = (
        sp.Integer(7 * 10**18) * (d + 1)
        - sp.Integer(7 * 10**18) * d
        - sp.Integer(7 * 10**18)
    ) / sp.Integer(10**27)
    assert residual.cancel() == 0
    # A constant denominator is distributed (`x/D + 1/D`) exactly as SymPy
    # does; the fraction must stay mathematically identical, not be dropped.
    x = sp.Symbol("x")
    assert sp.cancel(((x + 1) / sp.Integer(10**27)).cancel() - (x + 1) / sp.Integer(10**27)) == 0
def test_cancel_large_fraction_guards_never_panic_and_stay_value_preserving():
    real = _real_sympy()
    x, y, z = sp.symbols("x y z")

    def build(count):
        return ((x + 1) * sum(y**i for i in range(count))) / (
            (x**2 - 1) * sum(z**i for i in range(count))
        )

    # Below the 400-term guard the exact GCD must still cancel `x + 1`.
    mid = build(90)
    mid_numerator, mid_denominator = sp.fraction(mid)
    mid_terms = len(sp.expand(mid_numerator).args) + len(sp.expand(mid_denominator).args)
    assert mid_terms < 400
    mid_out = mid.cancel()
    assert mid_out != mid
    assert real.simplify(real.sympify(mid_out) - real.sympify(mid)) == 0

    # Above 400 expanded terms (and unrelated to the panic that used to occur
    # while widening exponent fields) cancel returns the input untouched.
    large = build(210)
    large_numerator, large_denominator = sp.fraction(large)
    large_terms = len(sp.expand(large_numerator).args) + len(sp.expand(large_denominator).args)
    assert large_terms > 400
    large_out = large.cancel()
    assert large_out == large
    assert real.simplify(real.sympify(large_out) - real.sympify(large)) == 0

    # The 4096-operation early exit is also value-preserving.
    many = sp.Add(*[sp.Symbol(f"a{index}") for index in range(5000)])
    assert many.count_ops() > 4096
    assert many.cancel() == many
def test_numeric_ordering_is_exact_and_builds_symbolic_relations():
    assert (sp.Integer(2) <= 0) is False
    assert (sp.Rational(1, 2) > 0) is True
    # 10**-440 is non-zero even though its binary64 projection underflows.
    tiny = sp.N(sp.Rational(1, 10**400), 40)
    assert float(tiny) == 0.0
    assert (tiny <= 0) is False
    assert (tiny > 0) is True
    relation = sp.Symbol("x") <= 0
    assert relation.op_kind == "Relation"
    assert relation.rel_op == "<="
    with pytest.raises(TypeError):
        bool(relation)
def test_to_sympy_is_linear_in_shared_dag_nodes():
    real = _real_sympy()
    x = sp.Symbol("x")
    expression = x
    for _ in range(24):
        expression = expression + expression
    started = time.perf_counter()
    converted = to_sympy(expression)
    assert time.perf_counter() - started < 5.0
    assert converted == real.Integer(2**24) * real.Symbol("x")
def test_sympy_protocol_and_pickle_roundtrip():
    real = _real_sympy()
    s = sp.Symbol("s")
    expression = (s + 1) / (s + 2)
    assert real.sympify(expression) == (real.Symbol("s") + 1) / (
        real.Symbol("s") + 2
    )
    assert pickle.loads(pickle.dumps(expression)) == expression

    matrix = sp.Matrix([[s, 1], [0, 2]])
    rebuilt = pickle.loads(pickle.dumps(matrix))
    assert rebuilt.tolist() == matrix.tolist()
    assert real.sympify(matrix) == real.Matrix(
        [[real.Symbol("s"), 1], [0, 2]]
    )
def test_matrix_sympy_api_free_symbols_equality_and_det_method():
    real = _real_sympy()
    a = sp.Symbol("a")
    matrix = sp.Matrix([[a, 0], [0, 4]])
    assert matrix.free_symbols == {a}
    assert isinstance(matrix, sp.MatrixBase)
    assert matrix == real.Matrix([[real.Symbol("a"), 0], [0, 4]])
    assert sp.Matrix([[1, 2], [3, 4]]).det(method="domain-ge") == -2
def test_lu_and_gauss_jordan_solve_multi_column_rhs():
    real = _real_sympy()
    a = sp.Matrix([[2, 1], [1, 3]])
    b = sp.Matrix([[1, 2], [3, 4]])
    solved = a.LUsolve(b)
    expected = real.Matrix([[2, 1], [1, 3]]).LUsolve(
        real.Matrix([[1, 2], [3, 4]])
    )
    assert solved.tolist() == [
        [sp.sympify(entry) for entry in row] for row in expected.tolist()
    ]

    singular = sp.Matrix([[1, 2], [2, 4]])
    rhs = sp.Matrix([[1, 2], [2, 4]])
    values, params, free = singular.gauss_jordan_solve(rhs, freevar=True)
    assert free == [1]
    assert values.shape == (2, 2)
    assert params.shape == (1, 2)
    assert (singular * values - rhs).applyfunc(sp.expand).is_zero_matrix
def test_has_accepts_foreign_sympy_constants_and_inert_limit_kind():
    real = _real_sympy()
    assert sp.Integer(0).has(real.nan) is False
    assert sp.nan.has(real.nan) is True
    x = sp.Symbol("x")
    limit = sp.limit(sp.sin(1 / x), x, 0)
    assert limit.has(sp.Limit) is True
    assert sp.Integer(1).has(sp.Limit) is False
def test_subs_after_full_substitution_is_not_left_untouched():
    x, y = sp.symbols("x y")
    assert (x + y).subs({x: 1, y: 2}) == 3
    # The old Pow rebuild refusal kept the original symbols instead of NaN.
    assert (1 / (x + y)).subs({x: 0, y: 0}) == sp.nan
def test_count_ops_visual_poly_eval_and_foreign_generators():
    real = _real_sympy()
    x = sp.Symbol("x")
    assert sp.count_ops(x + 1, visual=False) == sp.count_ops(x + 1)
    assert sp.Poly(x**2 - 1, real.Symbol("x")).degree() == 2
    assert sp.Poly(x**2 - 1, x).eval(2) == 3
def test_sstr_and_symbolic_text_match_sympy_conventions():
    real = _real_sympy()
    x = sp.Symbol("x")
    assert sp.sstr(x**2) == "x**2"
    assert sp.sstr(sp.Symbol("nan")) == "nan"
    assert str(sp.I) == "I"
    assert real.sstr(sp.N(sp.Rational(1, 3), 30)).startswith("0.3333333")

    a, s, b = sp.symbols("a s b")
    grouped = sp.sstr(1 / ((a + s) * (b + s)))
    assert grouped == "1/((a + s)*(b + s))"
def test_evalf_positional_precision_and_bigfloat_zero_detection():
    assert float(sp.Integer(1).evalf(25)) == 1.0
    third = sp.N(sp.Rational(1, 3), 40)
    assert abs(float(third) - 1 / 3) < 1e-15

    tiny = sp.N(sp.Rational(1, 10**400), 40)
    assert tiny.is_zero is False
    assert sp.Integer(0).is_zero is True
    assert sp.Float(0.0).is_zero is True
def test_transcendental_nonfinite_re_im_matches_sympy():
    assert sp.re(sp.nan) == sp.nan
    assert sp.im(sp.nan) == sp.nan
    assert sp.re(sp.zoo) == sp.nan
    assert sp.conjugate(sp.nan) == sp.nan


# ======================================================================
# Engine and matrix parity surface
# ======================================================================

def test_infinity_arithmetic_is_extended_real():
    assert sp.oo - sp.oo == sp.nan
    assert sp.oo + sp.oo == sp.oo
    assert sp.neg_oo - sp.oo == sp.neg_oo
    assert sp.oo + 1 == sp.oo
    x = sp.Symbol("inf_x")
    assert sp.oo - x == sp.oo
    assert sp.Integer(0) * sp.oo == sp.nan
    assert sp.oo / sp.oo == sp.nan
    assert sp.oo * -1 == sp.neg_oo
    assert (-sp.oo) * -1 == sp.oo
    assert sp.oo ** -1 == 0
    assert sp.oo ** 2 == sp.oo
def test_constant_folding_on_construction_and_subs():
    x = sp.Symbol("fold_x")
    assert (x**2).subs(x, 3) == 9
    assert (1 / x).subs(x, 2) == sp.Rational(1, 2)
    assert sp.Pow(3, 2) == 9
    assert sp.Pow(2, -1) == sp.Rational(1, 2)
    assert sp.Pow(sp.Rational(2, 3), -2) == sp.Rational(9, 4)
    assert sp.Pow(-2, 3) == -8
    assert sp.Abs(-3) == 3
    assert sp.Abs(sp.Rational(-2, 5)) == sp.Rational(2, 5)
    assert sp.Abs(0) == 0
    assert sp.Abs(3 + 4 * sp.I) == 5
    assert sp.sqrt(-1) == sp.I
    assert sp.sqrt(-4) == 2 * sp.I
    assert sp.sqrt(4) == 2
    assert sp.sqrt(sp.Rational(1, 4)) == sp.Rational(1, 2)
    # Huge exponents are refused instead of materialised.
    huge = sp.Pow(2, 1_000_000)
    assert huge.op_kind == "Pow"
def test_symbolic_quadratic_matches_sympy():
    import sympy as real

    x, a, b = sp.symbols("quad_x quad_a quad_b")
    roots = sp.solve(x**2 + a * x + b, x)
    assert len(roots) == 2

    rx, ra, rb = real.symbols("quad_x quad_a quad_b")
    expected = real.solve(rx**2 + ra * rx + rb, rx)
    assert len(expected) == 2

    for av, bv in [(2, -3), (-5, 4), (0, -9), (3, 1)]:
        ours = sorted(
            (complex(root.subs({a: av, b: bv})) for root in roots),
            key=lambda value: (value.real, value.imag),
        )
        theirs = sorted(
            (complex(root.subs({ra: av, rb: bv}).evalf()) for root in expected),
            key=lambda value: (value.real, value.imag),
        )
        for got, want in zip(ours, theirs):
            assert got == pytest.approx(want, rel=1e-12, abs=1e-12)

    # The leading coefficient stays symbolic too.
    general = sp.solve(a * x**2 + b * x + 1, x)
    assert len(general) == 2
    for root in general:
        residual = a * root**2 + b * root + 1
        for av, bv in [(2, 1), (-3, 2), (5, -4)]:
            value = complex(residual.subs({a: av, b: bv}))
            assert value == pytest.approx(0j, abs=1e-12)
def test_strict_singular_rejection_and_gauss_jordan():
    singular = sp.Matrix([[1, 1], [2, 2]])
    with pytest.raises(NonInvertibleMatrixError):
        singular.solve(sp.Matrix([1, 2]))
    with pytest.raises(NonInvertibleMatrixError):
        singular.LUsolve(sp.Matrix([1, 2]))
    # A list RHS keeps the backwards-compatible calling convention.
    full = sp.Matrix([[2, 1], [1, 3]])
    assert full.solve([1, 2]) == (
        sp.Rational(1, 5),
        sp.Rational(3, 5),
    )

    solution, params = singular.gauss_jordan_solve(sp.Matrix([1, 2]))
    assert solution.shape == (2, 1) and params.shape == (1, 1)
    tau = params[0, 0]
    assert solution[0, 0] == 1 - tau and solution[1, 0] == tau
    product = singular * solution
    assert product[0, 0] == 1
    assert product[1, 0].expand() == 2

    solution, params, free = singular.gauss_jordan_solve(
        sp.Matrix([1, 2]), freevar=True
    )
    assert free == [1]

    with pytest.raises(ValueError, match="System has no solution"):
        singular.gauss_jordan_solve(sp.Matrix([1, 1]))

    # Full-rank systems have no free parameters.
    _, params = full.gauss_jordan_solve(sp.Matrix([1, 2]))
    assert params.shape == (0, 1)
def test_matrices_submodule_and_exceptions():
    from zym.sympy_compat import matrices
    from zym.sympy_compat.matrices import diag as m_diag
    from zym.sympy_compat.matrices import eye as m_eye
    from zym.sympy_compat.matrices import ones as m_ones
    from zym.sympy_compat.matrices import zeros as m_zeros

    assert sp.Matrix is matrices.Matrix is zym.Matrix
    assert matrices.MatrixBase is zym.Matrix
    assert matrices.MutableDenseMatrix is zym.Matrix
    assert issubclass(NonInvertibleMatrixError, ValueError)
    assert matrices.exceptions.NonInvertibleMatrixError is NonInvertibleMatrixError
    assert issubclass(sp.PolynomialError, ValueError)
    assert issubclass(sp.PoleError, ValueError)

    # The constructors are shared objects, importable from either path.
    assert m_eye is sp.eye and m_zeros is sp.zeros
    assert m_ones is sp.ones and m_diag is sp.diag
    assert m_eye(2).tolist() == [[1, 0], [0, 1]]
    assert m_zeros(2, 3).tolist() == [[0, 0, 0], [0, 0, 0]]
    assert m_ones(2, 1).tolist() == [[1], [1]]
    assert m_diag(1, 2, 3).tolist() == [[1, 0, 0], [0, 2, 0], [0, 0, 3]]
def test_sstr_uses_sympy_power_syntax():
    x = sp.Symbol("x")
    # Native formatting keeps ``^``; the compat helper switches to SymPy ``**``.
    assert str(x**2) == "x^2"
    assert sp.sstr(x**2) == "x**2"
    assert sp.sstr((x + 1) ** 2) == "(x + 1)**2"
    assert sp.sstr(sp.Integer(3)) == "3"
def test_rational_parses_decimal_strings_exactly():
    tiny = sp.Rational("1.380649e-23")
    assert tiny.p == 1380649
    assert tiny.q == 10**29
    assert sp.Rational("0.1") == sp.Rational(1, 10)
    assert sp.Rational("3/4") == sp.Rational(3, 4)
    assert sp.Rational(Fraction(6, 8)) == sp.Rational(3, 4)
    assert sp.Rational(Decimal("0.25")) == sp.Rational(1, 4)
    assert sp.Rational(7) == 7
    assert sp.Rational(2, 4) == sp.Rational(1, 2)
def test_float_strings_and_precision_metadata():
    value = sp.Float("1e-12")
    assert value.op_kind == "Float"
    assert value.as_float() == pytest.approx(1e-12)
    precise = sp.Float(1, 50)
    assert precise._dps == 50
    assert precise._prec >= 160
    assert sp.Float("3.14", 40)._dps == 40
    assert sp.Float(0.5) == sp.Float("0.5")
def test_log_base_zoo_and_singletons():
    assert sp.log(sp.Integer(100), 10).evalf() == pytest.approx(2.0)
    assert sp.S.ComplexInfinity is sp.zoo
    assert sp.zoo == sp.zoo
    assert zym.parse("zoo") == sp.zoo
    assert "tilde" in sp.zoo.to_latex()
    zoo_cases = [
        (sp.zoo + 1, sp.zoo),
        (sp.zoo * 2, sp.zoo),
        (sp.zoo * sp.zoo, sp.zoo),
        (sp.Integer(0) * sp.zoo, sp.nan),
        (sp.zoo + sp.oo, sp.nan),
        (1 / sp.zoo, 0),
        (sp.zoo**-1, 0),
        (sp.zoo**2, sp.zoo),
    ]
    for got, want in zoo_cases:
        assert got == want
def test_free_symbols_set_algebra():
    x, y, z = sp.symbols("fss_x fss_y fss_z")
    left = (x + y).free_symbols
    right = (y + z).free_symbols
    assert isinstance(left, set)
    assert left | right == {x, y, z}
    assert left & right == {y}
    assert left - right == {x}
    assert {x}.issubset(left)
    assert (x + 1).free_symbols == {x}
    assert sp.Integer(5).free_symbols == set()
def test_has_xreplace_count_ops_fraction_preorder():
    x, y, a = sp.symbols("hx_x hx_y hx_a")
    value = 3 + 4 * sp.I
    assert value.has(sp.I)
    assert (x + sp.Float(1.5)).has(sp.Float)
    assert sp.sin(x).has(sp.sin)
    assert (x**2).has(sp.Pow) and (x**2).has(sp.Symbol)
    assert not (x + 1).has(sp.Float)

    assert (x**2 + x).xreplace({x**2: a}) == a + x
    assert (x + y).xreplace({x: a}) == a + y

    assert sp.count_ops(x**2 + 1) == (x**2 + 1).count_ops()
    assert sp.fraction(1 / (x + 1)) == (sp.Integer(1), x + 1)
    assert sp.fraction(sp.Rational(3, 2)) == (3, 2)

    traversed = list(sp.preorder_traversal(x + 1))
    assert traversed[0] == x + 1
    assert set(traversed) == {x + 1, x, sp.Integer(1)}

    ordered = sorted([x, sp.Integer(2), sp.pi], key=sp.default_sort_key)
    assert ordered[0] == 2
def test_dummy_is_unique():
    first = sp.Dummy()
    second = sp.Dummy()
    assert first != second
    assert str(first).startswith("_Dummy_")
    named = sp.Dummy("q")
    assert str(named).startswith("_q_")
def test_tri_state_predicates():
    x = sp.Symbol("pred2_x")
    positive = sp.Symbol("pred2_positive", positive=True)
    assert sp.Integer(0).is_zero is True
    assert sp.Integer(2).is_zero is False
    assert x.is_zero is None
    assert positive.is_zero is False

    assert sp.oo.is_finite is False
    assert sp.neg_oo.is_finite is False
    assert sp.zoo.is_finite is False
    # SymPy 1.14: nan predicates are Unknown, not False.
    assert sp.nan.is_finite is None
    assert x.is_finite is True
    assert (1 / x).is_finite is True
    assert (sp.Integer(1) / sp.Integer(0)).is_finite is False

    assert sp.Integer(3).is_real is True
    assert sp.pi.is_real is True
    assert sp.I.is_real is False
    assert (3 + 4 * sp.I).is_real is False
    assert x.is_real is None
    assert sp.Symbol("pred2_real", real=True).is_real is True

    assert sp.Integer(2).is_positive is True
    assert sp.Integer(-2).is_positive is False
    assert sp.I.is_positive is False
    assert positive.is_positive is True
    assert x.is_positive is None
def test_re_im_conjugate_arg_max():
    value = 3 + 4 * sp.I
    assert sp.re(value) == 3
    assert sp.im(value) == 4
    assert sp.conjugate(value) == 3 - 4 * sp.I
    assert sp.re(sp.Rational(-2, 5)) == sp.Rational(-2, 5)
    assert sp.im(sp.Rational(-2, 5)) == 0
    assert sp.arg(-1) == sp.pi
    assert sp.arg(sp.I) == sp.pi / 2
    assert sp.arg(5) == 0
    assert sp.Max(1, 3, 2) == 3
    assert sp.Max(sp.Rational(1, 3), sp.Rational(1, 2)) == sp.Rational(1, 2)

    x = sp.Symbol("ri_x")
    assert sp.re(x).op_kind == "Fun"
    assert sp.im(x).fun_name() == "im"
    assert sp.conjugate(x).fun_name() == "conjugate"
    assert sp.arg(x).fun_name() == "arg"
    assert sp.Max(x, 1).fun_name() == "Max"
def test_mna_stamping_and_indexing():
    G1, G2, s, C1 = sp.symbols("mna_G1 mna_G2 mna_s mna_C1")
    matrix = sp.zeros(4, 4)
    matrix[0, 0] += G1 + s * C1
    matrix[0, 0] += G1
    matrix[1, 1] = G2
    assert matrix[0, 0] == 2 * G1 + s * C1
    assert matrix[1, 1] == G2
    assert matrix[5] == G2  # flat row-major index
    assert matrix[-1, -1] == 0

    matrix[2, 2] = 3
    matrix[3, 3] = 4
    assert matrix[0, :].tolist() == [[2 * G1 + s * C1, 0, 0, 0]]
    assert matrix[:, 1].tolist() == [[0], [G2], [0], [0]]
    block = sp.Matrix([[1, 2], [3, 4]])
    matrix[:2, :2] = block
    assert matrix[:2, :2] == block
    assert matrix[0:2, 1:4:2].tolist() == [[2, 0], [4, 0]]
    with pytest.raises(ValueError):
        matrix[:2, :2] = sp.Matrix([[1, 2, 3]])

    assert matrix.row(0) == sp.Matrix([[1, 2, 0, 0]])
    assert matrix.col(0) == sp.Matrix([[1], [3], [0], [0]])
    assert matrix.row_join(sp.zeros(4, 1)).shape == (4, 5)
    assert matrix.col_join(sp.zeros(1, 4)).shape == (5, 4)
    assert matrix.transpose() == matrix.T
    assert matrix.copy()[0, 0] == 1
    assert sp.zeros(2, 2).is_zero_matrix
    assert not matrix.is_zero_matrix

    # Mutation is copy-on-access, never aliased.
    clone = matrix.copy()
    clone[0, 0] = 99
    assert matrix[0, 0] == 1

    # Structural replacement over entries (used by linear_system.py).
    replaced = matrix.xreplace({matrix[0, 1]: G2})
    assert replaced[0, 1] == G2
def test_matrix_solve_matches_sympy():
    import sympy as real

    entries = [
        [2, 1, 0, 0],
        [1, 3, 1, 0],
        [0, 1, 4, 1],
        [0, 0, 1, 5],
    ]
    rhs = [1, 2, 3, 4]
    ours = sp.Matrix(entries).LUsolve(sp.Matrix(rhs))
    theirs = real.Matrix(entries).LUsolve(real.Matrix(rhs))
    wanted = [float(value) for value in theirs]
    assert [float(ours[i, 0]) for i in range(4)] == pytest.approx(wanted)

    assert sp.Matrix(entries).rank() == 4
    assert sp.Matrix([[1, 2], [2, 4]]).rank() == 1
    assert sp.Matrix([[1, 2], [2, 4]]).row_join(sp.Matrix([[3], [6]])).rank() == 1
def test_sampled_data_block_construction():
    # State separation A = [[1, 0], [0, 2]] built by slice assignment.
    matrix = sp.zeros(2, 2)
    matrix[:1, :] = sp.Matrix([[1, 0]])
    matrix[1:, :] = sp.Matrix([[0, 2]])
    assert matrix.tolist() == [[1, 0], [0, 2]]

    # `row_join` + `rank` on the augmented initial-state check.
    incidence = sp.Matrix([[1, 0], [0, 1], [1, 1]])
    consistent = incidence.row_join(sp.Matrix([1, 2, 3]))
    assert consistent.rank() == incidence.rank() == 2
    contradictory = incidence.row_join(sp.Matrix([1, 2, 4]))
    assert contradictory.rank() > incidence.rank()
def test_poly_surface():
    import sympy as real

    s = sp.Symbol("poly_s")
    expression = s**3 + 3 * s**2 + 3 * s + 1
    coeffs, gens, degree = zym._zym._poly_extract(expression, (s,))
    assert coeffs == [1, 3, 3, 1]
    assert gens == (s,)
    assert degree == 3
    poly = Poly(expression, s)
    assert poly.all_coeffs() == [1, 3, 3, 1]
    assert poly.degree() == 3
    assert poly.gens == (s,)
    assert not poly.is_zero
    assert poly.as_expr() == expression.expand()
    assert poly.has(sp.Integer(1))

    roots = poly.nroots(n=15, maxsteps=100)
    assert len(roots) == 3
    for root in roots:
        assert complex(root) == pytest.approx(-1 + 0j, abs=1e-3)

    zero = Poly(sp.Integer(0), s)
    assert zero.is_zero and zero.all_coeffs() == [0]
    assert zero.degree() == -sp.oo
    assert Poly(sp.Integer(5), s).degree() == 0
    with pytest.raises(PolynomialError):
        Poly(sp.sin(s), s)

    # Symbolic coefficients are extracted through multivariate promotion.
    coefficient = sp.Symbol("poly_coeff")
    symbolic = Poly(coefficient * s**2 + 2 * s + 1, s)
    assert symbolic.all_coeffs() == [coefficient, 2, 1]
    assert symbolic.degree() == 2

    # Numeric cubic with well-separated roots cross-checked against SymPy.
    rs = real.Symbol("poly_s")
    numeric = Poly(s**3 - 6 * s**2 + 11 * s - 6, s).nroots()
    expected = real.Poly(rs**3 - 6 * rs**2 + 11 * rs - 6, rs).nroots(n=15)
    key = lambda value: (value.real, value.imag)
    assert sorted((complex(root) for root in numeric), key=key) == pytest.approx(
        sorted((complex(root) for root in expected), key=key), rel=1e-9, abs=1e-9
    )
def test_factor_list_and_roots_match_sympy():
    import sympy as real

    x = sp.Symbol("fac_x")
    expression = (x - 1) ** 2 * (2 * x + 3)
    unit, factors = sp.factor_list(expression)
    assert unit == 1
    assert sorted(multiplicity for _, multiplicity in factors) == [1, 2]
    rebuilt = unit
    for factor, multiplicity in factors:
        rebuilt = rebuilt * factor**multiplicity
    assert rebuilt.expand() == expression.expand()

    found = sp.roots((x - 1) ** 2 * (x - 2), x)
    # Numeric hashes follow Python/SymPy, so plain-int keys compare equal.
    assert hash(sp.Integer(2)) == hash(2)
    assert hash(sp.Float(0.5)) == hash(0.5)
    assert found == {1: 2, 2: 1}
    assert found == {sp.Integer(1): 2, sp.Integer(2): 1}
    repeated = sp.roots((x - 1) ** 2 * (x - 2), x, multiple=True)
    assert sorted(int(root) for root in repeated) == [1, 1, 2]

    rx = real.Symbol("fac_x")
    expected = real.roots((rx - 1) ** 2 * (rx - 2), rx)
    assert {int(root): multiplicity for root, multiplicity in expected.items()} == {
        1: 2,
        2: 1,
    }

    quartic = sp.roots(x**4 - 1, x)
    assert len(quartic) == 4
    assert quartic[sp.Integer(1)] == 1 and quartic[sp.Integer(-1)] == 1
    assert quartic[sp.I] == 1 and quartic[-sp.I] == 1
def test_import_is_still_sympy_free():
    code = (
        "import sys\n"
        "import zym, zym.sympy_compat as sp\n"
        "from zym.sympy_compat.matrices.exceptions import NonInvertibleMatrixError\n"
        "assert 'sympy' not in sys.modules, sorted(\n"
        "    name for name in sys.modules if 'sympy' in name\n"
        ")\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(sys.path)
    subprocess.run([sys.executable, "-c", code], check=True, env=env)
def test_bridge_roundtrip_for_new_surface():
    import sympy as real

    x = sp.Symbol("bridge2_x")
    value = sp.re(x) + sp.im(x) + sp.conjugate(x) + sp.arg(x) + sp.Max(x, 1)
    back = zym.from_sympy(zym.to_sympy(value))
    assert back == value

    assert zym.to_sympy(sp.zoo) == real.zoo
    assert zym.from_sympy(real.zoo) == sp.zoo
    assert zym.to_sympy(sp.re(sp.Symbol("bridge2_y"))) == real.re(
        real.Symbol("bridge2_y")
    )