#!/usr/bin/env python3
"""Black-box oracle adapters for the Zym golden-corpus harvester.

Every oracle that ``oracle_env.md`` marks *available* gets an adapter:

=========== ==========================================================
sympy       in-process worker, all allowed ops (27)
giac        ``icas`` subprocess per case, 26 ops (no ``ask``)
flint       in-process worker, structured polynomial / matrix ops only
ginacsympy  in-process worker, safe GiNaC subset (no integrate/limit/
            solve/apart; see ``oracle_env.md`` §6 and §14)
symengine   in-process worker, narrow six-op set
msolve      binary subprocess per case, Gröbner bases only
simplipy    in-process worker, ``simplify`` only (partial witness)
=========== ==========================================================

Contract:

* ``run_oracle(name, op, inputs, timeout=2.0)`` returns a JSON-able dict
  with ``status`` in ``ok`` / ``inert`` / ``unsupported`` / ``error`` /
  ``timeout``.  ``ok`` results carry a normalised, Zym-parseable payload
  (``expr``, ``exprs``, ``factors``+``unit``, ``roots``+``unit``,
  ``basis``, ``matrix``, ``values``, or ``value``) and, when the oracle
  exposes it, ``n_ops``.
* Each case gets a hard wall-clock timeout.  In-process oracles run in a
  persistent worker subprocess that is SIGKILLed and restarted on timeout,
  so a hanging SymPy/FLINT/GiNaC/SimpliPy call cannot stall the run.
* GPL/LGPL engines (GiAC, FLINT, GiNaC, msolve) are used strictly as black
  boxes over pure mathematical expression strings.  No test source or
  source code from those projects is read or copied here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
from fractions import Fraction

import common as c

# ---------------------------------------------------------------------------
# Capability table
# ---------------------------------------------------------------------------

_SYMPY_OPS = set(c.ALLOWED_OPS)
_GIAC_OPS = _SYMPY_OPS - {"ask"}
_FLINT_OPS = {
    "factor",
    "factor_list",
    "gcd",
    "resultant",
    "det",
    "solve_linear",
    "hnf",
    "snf",
    "groebner",
    "nroots",
    "roots",
    "diff",
    "integrate",
}
_GINAC_OPS = {
    "expand",
    "cancel",
    "factor",
    "factor_list",
    "simplify",
    "trigsimp",
    "diff",
    "series",
    "det",
    "solve_linear",
    "gcd",
    "resultant",
}
_SYMENGINE_OPS = {"expand", "simplify", "diff", "series", "det", "solve_linear"}
_MSOLVE_OPS = {"groebner"}
_SIMPLIPY_OPS = {"simplify"}

ORACLE_OPS = {
    "sympy": _SYMPY_OPS,
    "giac": _GIAC_OPS,
    "flint": _FLINT_OPS,
    "ginacsympy": _GINAC_OPS,
    "symengine": _SYMENGINE_OPS,
    "msolve": _MSOLVE_OPS,
    "simplipy": _SIMPLIPY_OPS,
}

# Preferred order when several oracles agree and one result must be chosen
# as the frozen expected value.  SymPy is the arbiter (oracle_env.md §14).
ORACLE_ORDER = ["sympy", "giac", "flint", "ginacsympy", "symengine", "msolve", "simplipy"]

ORACLE_INFO = {
    "sympy": {"version": "1.14.0", "license": "BSD-3-Clause", "mode": "in-process worker"},
    "giac": {"version": "2.1.0", "license": "GPL-3.0+ (black-box)", "mode": "icas subprocess"},
    "flint": {"version": "0.9.0", "license": "MIT wrapper / GPL-3.0 core (black-box)", "mode": "in-process worker"},
    "ginacsympy": {"version": "1.0.7", "license": "GiNaC GPL family (black-box)", "mode": "in-process worker"},
    "symengine": {"version": "0.15.0", "license": "MIT", "mode": "in-process worker"},
    "msolve": {"version": "0.11.0", "license": "GPL-2.0 (black-box)", "mode": "binary subprocess"},
    "simplipy": {"version": "0.15.0-dev.2", "license": "MIT", "mode": "in-process worker"},
}

ICAS = "/home/todd/Code/giac-2.1.0/src/icas"
MSOLVE = "/tmp/msolve-install/bin/msolve"
SIMPLIPY_PATH = "/tmp/simplipy_py"
SIMPLIPY_CONFIG = "/home/todd/Code/simplipy/assets/engines/acj-4/config.yaml"

DEFAULT_TIMEOUT = 2.0


class Unsupported(Exception):
    """The oracle has no entry point for this op/input shape."""


class Inert(Exception):
    """The oracle ran but returned its input unchanged."""


# ---------------------------------------------------------------------------
# Shared normalisation helpers
# ---------------------------------------------------------------------------


def _ok_expr(expr, n_ops=None) -> dict:
    problems = c.sympy_scope_violations(expr)
    if problems:
        raise Unsupported("result outside Zym scope: " + "; ".join(problems))
    text = c.to_zym(expr)
    c.assert_zym_parseable(text)
    payload = {"status": "ok", "expr": text}
    if n_ops is not None:
        payload["n_ops"] = int(n_ops)
    return payload


def _attach_sympy_nops(payload: dict, sp) -> dict:
    """Add SymPy's own count_ops when the adapter did not already."""
    if payload.get("status") != "ok":
        return payload
    try:
        if "expr" in payload and "n_ops" not in payload:
            payload["n_ops"] = int(sp.count_ops(c.sympify_zym(payload["expr"])))
        elif "exprs" in payload and "n_ops" not in payload:
            payload["n_ops"] = sum(
                int(sp.count_ops(c.sympify_zym(text))) for text in payload["exprs"]
            )
        elif "factors" in payload and "n_ops" not in payload:
            payload["n_ops"] = sum(
                int(sp.count_ops(c.sympify_zym(row["expr"]))) * int(row["mult"])
                for row in payload["factors"]
            )
        elif "roots" in payload and "n_ops" not in payload:
            payload["n_ops"] = sum(
                int(sp.count_ops(c.sympify_zym(row["expr"]))) * int(row["mult"])
                for row in payload["roots"]
            )
        elif "basis" in payload and "n_ops" not in payload:
            payload["n_ops"] = sum(
                int(sp.count_ops(c.sympify_zym(text))) for text in payload["basis"]
            )
    except Exception:
        pass
    return payload


def _ok_exprs(exprs, n_ops=None) -> dict:
    out = []
    total = 0
    for expr in exprs:
        payload = _ok_expr(expr)
        out.append(payload["expr"])
        if "n_ops" in payload:
            total += payload["n_ops"]
    result = {"status": "ok", "exprs": out}
    if n_ops is not None:
        result["n_ops"] = int(n_ops)
    elif out:
        result["n_ops"] = total
    return result


def _ok_factors(unit, factors, n_ops=None) -> dict:
    unit_text = c.to_zym(unit)
    c.assert_zym_parseable(unit_text)
    rows = []
    total = 0
    for factor, mult in factors:
        problems = c.sympy_scope_violations(factor)
        if problems:
            raise Unsupported("factor outside Zym scope: " + "; ".join(problems))
        text = c.to_zym(factor)
        c.assert_zym_parseable(text)
        rows.append({"expr": text, "mult": int(mult)})
    rows.sort(key=lambda r: r["expr"])
    result = {"status": "ok", "factors": rows, "unit": unit_text}
    if n_ops is not None:
        result["n_ops"] = int(n_ops)
    return result


def _ok_roots(unit, roots, n_ops=None) -> dict:
    unit_text = c.to_zym(unit)
    c.assert_zym_parseable(unit_text)
    rows = []
    for root, mult in roots:
        if c.sympy_scope_violations(root):
            raise Unsupported("root outside Zym scope")
        text = c.to_zym(root)
        c.assert_zym_parseable(text)
        rows.append({"expr": text, "mult": int(mult)})
    rows.sort(key=lambda r: r["expr"])
    result = {"status": "ok", "roots": rows, "unit": unit_text}
    if n_ops is not None:
        result["n_ops"] = int(n_ops)
    return result


def _ok_basis(polys) -> dict:
    rows = []
    for poly in polys:
        if c.sympy_scope_violations(poly):
            raise Unsupported("basis element outside Zym scope")
        text = c.to_zym(poly)
        c.assert_zym_parseable(text)
        rows.append(text)
    return {"status": "ok", "basis": rows}


def _ok_matrix(rows) -> dict:
    out = []
    for row in rows:
        new_row = []
        for cell in row:
            text = c.to_zym(cell)
            c.assert_zym_parseable(text)
            new_row.append(text)
        out.append(new_row)
    return {"status": "ok", "matrix": out}


def _maybe_expr_text(expr):
    """Optional Zym-parseable expression text (mp_numeric payloads only)."""
    try:
        if c.sympy_scope_violations(expr):
            return None
        text = c.to_zym(expr)
        c.assert_zym_parseable(text)
        return text
    except Exception:
        return None


def _value_string(expr, digits=40) -> str:
    """Decimal string for a real/complex SymPy number, parseable by common."""
    from sympy import N, sstr

    value = N(expr, max(digits + 4, 20))
    re, im = value.as_real_imag()
    re = N(re, digits)
    im = N(im, digits)
    if im == 0:
        return sstr(re)
    sign = "+" if im > 0 else "-"
    return "%s %s %s*I" % (sstr(re), sign, sstr(abs(im)))


def _parse_matrix(value) -> list[list[str]]:
    if not isinstance(value, list) or not all(isinstance(row, list) for row in value):
        raise Unsupported("matrix is not a nested list")
    return [[str(cell) for cell in row] for row in value]


def _matrix_rows(inputs) -> list[list[str]]:
    rows = inputs.get("entries")
    if not isinstance(rows, list) or not rows:
        raise Unsupported("entries must be a non-empty matrix")
    return [[str(cell) for cell in row] for row in rows]


def _primary_var(inputs: dict) -> str:
    """Variable for ops whose schema carries ``vars`` rather than ``var``."""
    if "var" in inputs:
        return str(inputs["var"])
    variables = inputs.get("vars") or []
    if variables:
        return str(variables[0])
    return "x"


def _roots_unit(inputs: dict):
    """Leading coefficient of the input polynomial, including parameters."""
    import sympy as sp

    try:
        expr = c.sympify_zym(inputs["expr"])
        var = sp.Symbol(inputs["var"])
        try:
            return sp.Poly(expr, var).LC()
        except Exception:
            return sp.Poly(expr, var, domain=sp.EX).LC()
    except Exception:
        return sp.Integer(1)


def _int_matrix(inputs) -> list[list[int]]:
    rows = _matrix_rows(inputs)
    out = []
    for row in rows:
        new_row = []
        for cell in row:
            expr = c.sympify_zym(cell)
            if expr.free_symbols or not expr.is_Integer:
                raise Unsupported("integer matrix required")
            new_row.append(int(expr))
        out.append(new_row)
    return out


def _rational_matrix(inputs):
    rows = _matrix_rows(inputs)
    out = []
    for row in rows:
        new_row = []
        for cell in row:
            expr = c.sympify_zym(cell)
            if expr.free_symbols or not expr.is_Rational:
                raise Unsupported("rational matrix required")
            new_row.append(Fraction(int(expr.p), int(expr.q)))
        out.append(new_row)
    return out


def _split_top_level(text: str, separator: str = ",") -> list[str]:
    parts, current, depth = [], [], 0
    for ch in text:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == separator and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [p.strip() for p in parts if p.strip()]


def _truncated_series(expr, var: str, point, order: int):
    """Canonical truncation to terms < order; reject non-finite garbage."""
    import sympy as sp

    try:
        result = sp.series(expr, sp.Symbol(var), point, int(order)).removeO()
    except Exception as exc:
        raise Unsupported("series expansion failed: %s" % exc) from exc
    if result.has(sp.oo) or result.has(-sp.oo) or result.has(sp.zoo) or result.has(sp.nan):
        raise Unsupported("series result is non-finite")
    return sp.expand(result)


# ---------------------------------------------------------------------------
# SymPy adapter
# ---------------------------------------------------------------------------


def _sp_symbol(name):
    return __import__("sympy").Symbol(name)


def _sympy_adapter(op: str, inputs: dict) -> dict:
    import sympy as sp

    def expr(key="expr"):
        return c.sympify_zym(inputs[key])

    def var():
        return sp.Symbol(inputs["var"])

    if op == "expand":
        e = expr()
        return _ok_expr(sp.expand(e))
    if op == "cancel":
        return _ok_expr(sp.cancel(expr()))
    if op in ("factor", "factor_list"):
        e = expr()
        unit, factors = sp.factor_list(e)
        if not c._obj_equiv(sp.expand(unit * sp.Mul(*[f ** m for f, m in factors])), e, "factor"):
            raise Unsupported("factor_list did not reconstruct the input")
        return _ok_factors(unit, factors)
    if op == "gcd":
        a, b = [c.sympify_zym(p) for p in inputs["polys"]]
        return _ok_expr(sp.gcd(a, b))
    if op == "resultant":
        a, b = [c.sympify_zym(p) for p in inputs["polys"]]
        return _ok_expr(sp.resultant(a, b, sp.Symbol(_primary_var(inputs))))
    if op == "simplify":
        return _ok_expr(sp.simplify(expr()))
    if op == "trigsimp":
        return _ok_expr(sp.trigsimp(expr()))
    if op == "fu":
        return _ok_expr(sp.fu(expr()))
    if op == "powsimp":
        return _ok_expr(sp.powsimp(expr(), force=True))
    if op == "radsimp":
        return _ok_expr(sp.radsimp(expr()))
    if op == "sqrtdenest":
        return _ok_expr(sp.sqrtdenest(expr()))
    if op == "apart":
        return _ok_expr(sp.apart(expr(), var()))
    if op == "together":
        return _ok_expr(sp.together(expr()))
    if op == "diff":
        return _ok_expr(sp.diff(expr(), var()))
    if op == "series":
        order = int(inputs["order"])
        result = _truncated_series(
            expr(), inputs["var"], c.sympify_zym(inputs["point"]), order
        )
        return _ok_expr(result)
    if op == "limit":
        direction = {"both": "+-", "left": "-", "right": "+"}[inputs.get("dir", "both")]
        return _ok_expr(sp.limit(expr(), var(), c.sympify_zym(inputs["point"]), dir=direction))
    if op == "integrate":
        result = sp.integrate(expr(), var())
        if result.has(sp.Integral):
            raise Inert("SymPy returned an inert Integral")
        return _ok_expr(result)
    if op == "definite_integrate":
        result = sp.integrate(
            expr(), (var(), c.sympify_zym(inputs["lo"]), c.sympify_zym(inputs["hi"]))
        )
        if result.has(sp.Integral):
            raise Inert("SymPy returned an inert Integral")
        payload = {"status": "ok", "values": [_value_string(result, 40)]}
        expr_text = _maybe_expr_text(result)
        if expr_text is not None:
            payload["expr"] = expr_text
        return payload
    if op == "sum":
        result = sp.summation(
            expr(), (var(), c.sympify_zym(inputs["lo"]), c.sympify_zym(inputs["hi"]))
        )
        if result.has(sp.Sum):
            raise Inert("SymPy returned an inert Sum")
        return _ok_expr(result)
    if op == "solve":
        e, x = expr(), var()
        roots = sp.solve(e, x)
        if not roots:
            # `solve` returns [] both for a genuinely empty solution set and
            # for equations it cannot solve.  Confirm emptiness with
            # `solveset` before freezing an empty result (e.g. a rational
            # equation whose only root is an input pole).
            if sp.solveset(e, x) is sp.EmptySet:
                return _ok_roots(sp.Integer(1), [])
            raise Unsupported("SymPy solve returned no roots")
        return _ok_roots(sp.Integer(1), [(root, 1) for root in roots])
    if op == "roots":
        e, x = expr(), var()
        roots = sp.roots(e, x)
        if not roots:
            raise Unsupported("SymPy roots returned no roots")
        try:
            unit = sp.Poly(e, x).LC()
        except sp.PolynomialError as exc:
            raise Unsupported("roots needs a polynomial") from exc
        return _ok_roots(unit, [(root, mult) for root, mult in roots.items()])
    if op == "nroots":
        roots = sp.nroots(expr(), n=30, maxsteps=200)
        if not roots:
            raise Unsupported("SymPy nroots returned no roots")
        return {"status": "ok", "values": [_value_string(root, 15) for root in roots]}
    if op == "groebner":
        basis = c.canonical_groebner_basis(
            inputs["polys"], inputs["vars"], inputs.get("order", "grevlex")
        )
        return {"status": "ok", "basis": basis}
    if op == "det":
        rows = [[c.sympify_zym(cell) for cell in row] for row in _matrix_rows(inputs)]
        return _ok_expr(sp.Matrix(rows).det())
    if op == "solve_linear":
        rows = _matrix_rows(inputs)
        vars_ = [sp.Symbol(v) for v in inputs["vars"]]
        rhs = [c.sympify_zym(r) for r in inputs["rhs"]]
        eqs = []
        for i, row in enumerate(rows):
            eq = -rhs[i]
            for j, cell in enumerate(row):
                eq += c.sympify_zym(cell) * vars_[j]
            eqs.append(eq)
        result = sp.linsolve(eqs, *vars_)
        if result is sp.EmptySet or not result:
            raise Unsupported("linear system is inconsistent")
        if not isinstance(result, sp.FiniteSet):
            raise Unsupported("linear system has infinitely many solutions")
        sol = next(iter(result))
        return _ok_exprs(list(sol))
    if op == "hnf":
        from sympy.matrices.normalforms import hermite_normal_form

        matrix = sp.Matrix(_int_matrix(inputs))
        hnf = hermite_normal_form(matrix.T).T
        return _ok_matrix(hnf.tolist())
    if op == "snf":
        from sympy.matrices.normalforms import smith_normal_form

        matrix = sp.Matrix(_int_matrix(inputs))
        return _ok_matrix(smith_normal_form(matrix).tolist())
    if op == "ask":
        predicate = inputs["predicate"]
        assumptions = inputs.get("assumptions", [])
        source = expr()
        names = sorted(s.name for s in source.free_symbols)
        if not names:
            raise Unsupported("ask needs at least one free symbol")
        kwargs = {a: True for a in assumptions}
        locals_map = {name: sp.Symbol(name, **kwargs) for name in names}
        parsed = sp.sympify(inputs["expr"], locals=locals_map)
        q = {
            "positive": sp.Q.positive,
            "negative": sp.Q.negative,
            "nonzero": sp.Q.nonzero,
            "zero": sp.Q.zero,
            "real": sp.Q.real,
            "complex": sp.Q.complex,
            "integer": sp.Q.integer,
            "rational": sp.Q.rational,
            "even": sp.Q.even,
            "odd": sp.Q.odd,
            "nonnegative": sp.Q.nonnegative,
            "nonpositive": sp.Q.nonpositive,
            "finite": sp.Q.finite,
        }[predicate]
        answer = sp.ask(q(parsed))
        if answer is True:
            return {"status": "ok", "value": "True"}
        if answer is False:
            return {"status": "ok", "value": "False"}
        raise Inert("SymPy ask returned None (unknown)")
    raise Unsupported("no SymPy recipe for op %r" % op)


# ---------------------------------------------------------------------------
# SymEngine adapter
# ---------------------------------------------------------------------------


def _se_expr(text: str):
    import symengine as se

    return se.sympify(text)


def _se_text(expr) -> str:
    text = str(expr).replace("**", "^")
    c.assert_zym_parseable(text)
    return text


def _se_payload(expr, n_ops=None) -> dict:
    import symengine as se

    payload = {"status": "ok", "expr": _se_text(expr)}
    if n_ops is None:
        try:
            n_ops = int(se.count_ops(expr))
        except Exception:
            n_ops = None
    if n_ops is not None:
        payload["n_ops"] = int(n_ops)
    return payload


def _symengine_adapter(op: str, inputs: dict) -> dict:
    import symengine as se
    import sympy as sp

    def expr():
        return _se_expr(inputs["expr"])

    def var():
        return se.Symbol(inputs["var"])

    if op == "expand":
        return _se_payload(se.expand(expr()))
    if op == "simplify":
        return _se_payload(expr().simplify())
    if op == "diff":
        return _se_payload(se.diff(expr(), var()))
    if op == "series":
        order = int(inputs["order"])
        point = c.sympify_zym(inputs["point"])
        if point in (sp.oo, -sp.oo):
            raise Unsupported("SymEngine series does not support an infinite point")
        raw = se.series(expr(), var(), se.sympify(inputs["point"]), order)
        parsed = c.sympify_zym(_se_text(raw))
        return _ok_expr(_truncated_series(parsed, inputs["var"], point, order))
    if op == "det":
        rows = [[_se_expr(cell) for cell in row] for row in _matrix_rows(inputs)]
        return _se_payload(se.Matrix(rows).det())
    if op == "solve_linear":
        rows = _matrix_rows(inputs)
        vars_ = [se.Symbol(v) for v in inputs["vars"]]
        rhs = [_se_expr(r) for r in inputs["rhs"]]
        eqs = []
        for i, row in enumerate(rows):
            eq = -rhs[i]
            for j, cell in enumerate(row):
                eq += _se_expr(cell) * vars_[j]
            eqs.append(eq)
        result = se.linsolve(eqs, vars_)
        try:
            values = list(result)
        except TypeError:
            values = [result]
        if not values:
            raise Unsupported("SymEngine linsolve returned no solution")
        return {"status": "ok", "exprs": [_se_text(v) for v in values]}
    raise Unsupported("no SymEngine entry point for op %r" % op)


# ---------------------------------------------------------------------------
# python-flint adapter (structured polynomial / matrix input only)
# ---------------------------------------------------------------------------


def _flint_coeffs(expr_text: str, var: str):
    import sympy as sp

    expr = c.sympify_zym(expr_text)
    x = sp.Symbol(var)
    try:
        poly = sp.Poly(expr, x, domain=sp.QQ)
    except (sp.PolynomialError, sp.GeneratorsNeeded, sp.CoercionFailed) as exc:
        raise Unsupported("FLINT requires a univariate polynomial in %s" % var) from exc
    if poly.free_symbols - {x}:
        raise Unsupported("FLINT polynomial input must be univariate")
    coeffs = []
    try:
        for coeff in reversed(poly.all_coeffs()):
            rat = sp.Rational(coeff)
            coeffs.append((int(rat.p), int(rat.q)))
    except (TypeError, ValueError) as exc:
        raise Unsupported("FLINT requires rational coefficients") from exc
    return coeffs


def _flint_poly(expr_text: str, var: str):
    import flint

    coeffs = _flint_coeffs(expr_text, var)
    return flint.fmpq_poly([flint.fmpq(p, q) for p, q in coeffs])


def _flint_fmpz_poly(expr_text: str, var: str):
    import flint

    coeffs = _flint_coeffs(expr_text, var)
    denominators = [q for _p, q in coeffs]
    scale = 1
    for q in denominators:
        scale = scale * q // math.gcd(scale, q)
    return flint.fmpz_poly([p * (scale // q) for p, q in coeffs])


def _flint_rat(value):
    import sympy as sp

    try:
        return sp.Rational(int(value.numerator), int(value.denominator))
    except AttributeError:
        return sp.Integer(int(value))


def _flint_poly_expr(poly, var: str):
    import sympy as sp

    x = sp.Symbol(var)
    expr = sp.Integer(0)
    for degree, coeff in enumerate(poly.coeffs()):
        expr += _flint_rat(coeff) * x ** degree
    return sp.expand(expr)


def _flint_matrix_expr(rows) -> str:
    import sympy as sp

    return c.to_zym(sp.Matrix(rows))


def _flint_adapter(op: str, inputs: dict) -> dict:
    import flint
    import sympy as sp

    var = _primary_var(inputs)

    if op in ("factor", "factor_list"):
        poly = _flint_poly(inputs["expr"], var)
        unit, factors = poly.factor()
        return _ok_factors(
            _flint_rat(unit),
            [(_flint_poly_expr(f, var), int(m)) for f, m in factors],
        )
    if op == "gcd":
        a = _flint_poly(inputs["polys"][0], var)
        b = _flint_poly(inputs["polys"][1], var)
        return _ok_expr(_flint_poly_expr(a.gcd(b), var))
    if op == "resultant":
        a = _flint_poly(inputs["polys"][0], var)
        b = _flint_poly(inputs["polys"][1], var)
        return _ok_expr(_flint_rat(a.resultant(b)))
    if op == "det":
        values = _rational_matrix(inputs)
        mat = flint.fmpq_mat([[flint.fmpq(v.numerator, v.denominator) for v in row] for row in values])
        return _ok_expr(_flint_rat(mat.det()))
    if op == "solve_linear":
        values = _rational_matrix(inputs)
        rhs = [c.sympify_zym(v) for v in inputs["rhs"]]
        if any(v.free_symbols or not v.is_Rational for v in rhs):
            raise Unsupported("FLINT solve_linear needs a rational right-hand side")
        mat = flint.fmpq_mat([[flint.fmpq(v.numerator, v.denominator) for v in row] for row in values])
        bmat = flint.fmpq_mat([[flint.fmpq(int(v.p), int(v.q))] for v in rhs])
        try:
            sol = mat.solve(bmat)
        except Exception as exc:
            raise Unsupported("FLINT solve_linear failed: %s" % exc) from exc
        return {
            "status": "ok",
            "exprs": [c.to_zym(_flint_rat(row[0])) for row in sol.tolist()],
        }
    if op == "hnf":
        mat = flint.fmpz_mat(_int_matrix(inputs))
        return _ok_matrix(mat.hnf().tolist())
    if op == "snf":
        mat = flint.fmpz_mat(_int_matrix(inputs))
        return _ok_matrix(mat.snf().tolist())
    if op == "groebner":
        variables = [sp.Symbol(v) for v in inputs["vars"]]
        order = inputs.get("order", "grevlex")
        ordering = {
            "lex": flint.Ordering.lex,
            "grlex": flint.Ordering.deglex,
            "grevlex": flint.Ordering.degrevlex,
        }[order]
        ctx = flint.fmpz_mpoly_ctx.get(list(inputs["vars"]), ordering)
        gens = ctx.gens()
        polys = []
        for text in inputs["polys"]:
            expr = c.sympify_zym(text)
            try:
                poly = sp.Poly(expr, *variables, domain=sp.ZZ)
            except (sp.PolynomialError, sp.CoercionFailed, sp.GeneratorsError) as exc:
                raise Unsupported(
                    "FLINT Groebner needs integer-coefficient polynomials"
                ) from exc
            total = None
            for monom, coeff in poly.as_dict().items():
                term = int(coeff)
                for gen, exponent in zip(gens, monom):
                    if exponent:
                        term *= gen ** exponent
                total = term if total is None else total + term
            polys.append(total if total is not None else 0)
        vec = flint.fmpz_mpoly_vec(polys, ctx)
        basis = vec.buchberger_naive().autoreduction()
        if not basis.is_groebner():
            raise Unsupported("FLINT basis failed is_groebner()")
        out = []
        for mpoly in basis:
            expr = sp.Integer(0)
            for monom, coeff in mpoly.to_dict().items():
                term = sp.Integer(int(coeff))
                for sym, exponent in zip(variables, monom):
                    if exponent:
                        term *= sym ** exponent
                expr += term
            out.append(expr)
        return _ok_basis(out)
    if op == "nroots":
        poly = _flint_fmpz_poly(inputs["expr"], var)
        values = []
        for acb, _mult in poly.complex_roots():
            value = complex(acb)
            real = repr(value.real)
            imag = repr(value.imag)
            if value.imag == 0.0:
                values.append(real)
            elif value.imag > 0.0:
                values.append("%s + %s*I" % (real, imag))
            else:
                values.append("%s - %s*I" % (real, repr(abs(value.imag))))
        return {"status": "ok", "values": values}
    if op == "roots":
        poly = _flint_poly(inputs["expr"], var)
        roots = poly.roots()
        degree = int(poly.degree())
        if sum(int(mult) for _root, mult in roots) != degree:
            raise Unsupported("FLINT roots() is rational-only and incomplete here")
        return _ok_roots(
            _roots_unit(inputs),
            [(_flint_rat(root), int(mult)) for root, mult in roots],
        )
    if op == "diff":
        poly = _flint_poly(inputs["expr"], var)
        return _ok_expr(_flint_poly_expr(poly.derivative(), var))
    if op == "integrate":
        poly = _flint_poly(inputs["expr"], var)
        return _ok_expr(_flint_poly_expr(poly.integral(), var))
    raise Unsupported("no FLINT recipe for op %r" % op)


# ---------------------------------------------------------------------------
# ginacsympy adapter
# ---------------------------------------------------------------------------


_GINAC_FUNCS = {
    "sin": "sin",
    "cos": "cos",
    "tan": "tan",
    "cot": "cot",
    "sec": "sec",
    "csc": "csc",
    "exp": "exp",
    "log": "log",
    "Abs": "abs",
    "sinh": "sinh",
    "cosh": "cosh",
    "tanh": "tanh",
}


def _ginac_symbol(name: str, cache: dict):
    import ginacsympy as g

    if name not in cache:
        cache[name] = g.symbol(name)
    return cache[name]


def _ginac_from_sympy(expr, cache: dict):
    import ginacsympy as g
    import sympy as sp

    if expr == sp.I:
        return g.I
    if expr == sp.pi:
        return g.Pi
    if expr == sp.E:
        return g.exp(1)
    if expr == sp.oo or expr == -sp.oo:
        raise Unsupported("GiNaC adapter does not build infinities")
    if expr.is_Integer:
        return int(expr)
    if expr.is_Rational:
        return g.numeric("%d/%d" % (int(expr.p), int(expr.q)))
    if expr.is_Float:
        raise Unsupported("GiNaC adapter rejects float coefficients")
    if expr.is_Symbol:
        return _ginac_symbol(expr.name, cache)
    if expr.is_Add:
        out = 0
        for term in expr.args:
            out = out + _ginac_from_sympy(term, cache)
        return out
    if expr.is_Mul:
        out = 1
        for factor in expr.args:
            out = out * _ginac_from_sympy(factor, cache)
        return out
    if expr.is_Pow:
        base = _ginac_from_sympy(expr.base, cache)
        exponent = expr.exp
        if exponent == sp.Rational(1, 2):
            return g.sqrt(base)
        return base ** _ginac_from_sympy(exponent, cache)
    cls = type(expr).__name__
    if cls == "Abs":
        return g.abs(_ginac_from_sympy(expr.args[0], cache))
    if cls in _GINAC_FUNCS and len(expr.args) == 1:
        function = getattr(g, _GINAC_FUNCS[cls])
        return function(_ginac_from_sympy(expr.args[0], cache))
    raise Unsupported("GiNaC adapter cannot build %s" % cls)


def _ginac_text(expr) -> str:
    text = str(expr).replace("**", "^")
    if "Order(" in text:
        index = text.find("Order(")
        cut = max(text.rfind("+", 0, index), text.rfind("-", 0, index))
        if cut > 0:
            text = text[:cut]
        else:
            text = text[:index]
    text = text.replace("order_size", "")
    text = re.sub(r"\bInfinity\b", "oo", text)
    text = re.sub(r"\bNaN\b", "nan", text)
    text = re.sub(r"\bPi\b", "pi", text)
    c.assert_zym_parseable(text)
    return text


def _split_top_product(text: str) -> list[str]:
    """Split a GiNaC product string on top-level ``*``."""
    parts, current, depth = [], [], 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "*" and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(ch)
    parts.append("".join(current))
    return [part.strip() for part in parts if part.strip()]


def _ginac_factor_payload(expr, source) -> dict:
    """Turn GiNaC's product form into the frozen factors+unit payload."""
    import sympy as sp

    text = _ginac_text(expr)
    unit = sp.Integer(1)
    if text.startswith("-"):
        unit = -unit
        text = text[1:].strip()
    factors = []
    for part in _split_top_product(text):
        piece = c.sympify_zym(part)
        mult = 1
        if isinstance(piece, sp.Pow) and piece.exp.is_Integer and int(piece.exp) > 1:
            mult = int(piece.exp)
            piece = piece.base
        if piece.is_number:
            unit *= piece ** mult
        else:
            factors.append((piece, mult))
    product = sp.expand(unit * sp.Mul(*[factor ** mult for factor, mult in factors]))
    if not c._obj_equiv(product, source, "ginac-factor"):
        raise Unsupported("GiNaC factor product did not reconstruct the input")
    return _ok_factors(unit, factors)


def _ginac_adapter(op: str, inputs: dict) -> dict:
    import ginacsympy as g
    import sympy as sp

    cache: dict = {}
    var = _primary_var(inputs)

    def expr():
        return _ginac_from_sympy(c.sympify_zym(inputs["expr"]), cache)

    def gx():
        return _ginac_symbol(var, cache)

    def text_output(value) -> dict:
        text = _ginac_text(value)
        n_ops = None
        try:
            n_ops = int(g.nops(value))
        except Exception:
            pass
        payload = {"status": "ok", "expr": text}
        if n_ops is not None:
            payload["n_ops"] = n_ops
        return payload

    if op == "expand":
        return text_output(g.expand(expr()))
    if op in ("factor", "factor_list"):
        source = c.sympify_zym(inputs["expr"])
        return _ginac_factor_payload(g.factor(expr()), source)
    if op == "cancel":
        return text_output(g.simplify(expr()))
    if op == "simplify":
        result = g.simplify(expr())
        if str(result).replace(" ", "") == str(expr()).replace(" ", ""):
            raise Inert("GiNaC simplify returned the input unchanged")
        return text_output(result)
    if op == "trigsimp":
        result = g.simplify(expr())
        if str(result).replace(" ", "") == str(expr()).replace(" ", ""):
            raise Inert("GiNaC simplify (its only trig normaliser) left the input unchanged")
        return text_output(result)
    if op == "together":
        return text_output(g.simplify(expr()))
    if op == "gcd":
        a = _ginac_from_sympy(c.sympify_zym(inputs["polys"][0]), cache)
        b = _ginac_from_sympy(c.sympify_zym(inputs["polys"][1]), cache)
        return text_output(g.gcd([a, b]))
    if op == "resultant":
        a = _ginac_from_sympy(c.sympify_zym(inputs["polys"][0]), cache)
        b = _ginac_from_sympy(c.sympify_zym(inputs["polys"][1]), cache)
        return text_output(g.resultant(a, b, gx()))
    if op == "diff":
        return text_output(g.diff(expr(), gx()))
    if op == "series":
        order = int(inputs["order"])
        if c.sympify_zym(inputs["point"]) != 0:
            raise Unsupported("GiNaC series only supports expansion at 0")
        raw = g.series(expr(), gx(), order)
        parsed = c.sympify_zym(_ginac_text(raw))
        truncated = _truncated_series(
            parsed, inputs["var"], c.sympify_zym(inputs["point"]), order
        )
        n_ops = None
        try:
            n_ops = int(g.nops(raw))
        except Exception:
            pass
        return _ok_expr(truncated, n_ops)
    if op == "det":
        rows = [
            [_ginac_from_sympy(c.sympify_zym(cell), cache) for cell in row]
            for row in _matrix_rows(inputs)
        ]
        return text_output(g.matrix(rows).determinant())
    if op == "solve_linear":
        rows = _matrix_rows(inputs)
        vars_ = [gx() if v == var else _ginac_symbol(v, cache) for v in inputs["vars"]]
        rhs = [_ginac_from_sympy(c.sympify_zym(r), cache) for r in inputs["rhs"]]
        eqs = []
        for i, row in enumerate(rows):
            eq = -rhs[i]
            for j, cell in enumerate(row):
                eq = eq + _ginac_from_sympy(c.sympify_zym(cell), cache) * vars_[j]
            eqs.append(eq)
        solution = g.lsolve(eqs, vars_)
        text = str(solution).strip()
        if not text.startswith("{") or not text.endswith("}"):
            raise Unsupported("GiNaC lsolve returned %r" % text)
        values = {}
        for part in _split_top_level(text[1:-1]):
            if "==" not in part:
                raise Unsupported("cannot parse GiNaC lsolve output")
            lhs, rhs_text = part.split("==", 1)
            values[lhs.strip()] = rhs_text.strip().replace("**", "^")
        ordered = []
        for symbol in inputs["vars"]:
            if symbol not in values:
                raise Unsupported("GiNaC lsolve did not solve for %r" % symbol)
            c.assert_zym_parseable(values[symbol])
            ordered.append(values[symbol])
        return {"status": "ok", "exprs": ordered}
    raise Unsupported("no GiNaC recipe for op %r" % op)


# ---------------------------------------------------------------------------
# GiAC adapter (subprocess, full-coverage second opinion)
# ---------------------------------------------------------------------------

_PROMPT = re.compile(r"^\d+>> ")


def _run_icas(command: str, timeout: float) -> str:
    # icas uses readline even on a pipe: without a wide COLUMNS it wraps long
    # commands at ~80 columns and echoes the wrapped fragments into stdout,
    # where they would be mistaken for results.  A huge COLUMNS keeps the
    # echoed command on the prompt line, which the parser skips.
    env = dict(os.environ)
    env["COLUMNS"] = "1000000"
    proc = subprocess.run(
        [ICAS],
        input=command + ";\n",
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )
    lines = proc.stdout.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if _PROMPT.match(line))
    except StopIteration:
        raise RuntimeError("icas produced no prompt (stderr: %s)" % proc.stderr.strip()[:200])
    output = []
    for line in lines[start + 1 :]:
        if _PROMPT.match(line):
            break
        if line.strip():
            output.append(line)
    return "\n".join(output).strip()


def _to_giac(expr_text: str) -> str:
    import sympy as sp

    expr = c.sympify_zym(expr_text)
    text = sp.sstr(expr).replace("**", "^").replace("Abs(", "abs(")
    text = re.sub(r"\bE\b", "exp(1)", text)
    text = re.sub(r"\bI\b", "i", text)
    text = re.sub(r"\boo\b", "infinity", text)
    return text


def _from_giac_atom(text: str):
    text = text.strip()
    if text in ("", "NULL", "undef", "undefined"):
        raise Unsupported("GiAC returned an undefined result")
    text = re.sub(r"\binfinity\b", "oo", text)
    text = re.sub(r"\bln\(", "log(", text)
    text = re.sub(r"\bi\b", "I", text)
    return c.sympify_zym(text)


def _strip_order_size(text: str) -> str:
    index = text.find("order_size")
    if index < 0:
        return text
    depth = 0
    cut = None
    for i in range(index - 1, -1, -1):
        ch = text[i]
        if ch == ")":
            depth += 1
        elif ch == "(":
            depth -= 1
        elif depth == 0 and ch in "+-" and i > 0:
            cut = i
            break
    return text[:cut].strip() if cut is not None else ""


def _parse_giac_structure(text: str):
    """Parse GiAC list/matrix output (``[...]`` with optional ``list``)."""
    text = text.strip().replace("list[", "[")
    if not text.startswith("["):
        return _from_giac_atom(text)
    position = [0]

    def skip_ws():
        while position[0] < len(text) and text[position[0]].isspace():
            position[0] += 1

    def parse_value():
        skip_ws()
        if position[0] >= len(text):
            raise Unsupported("unexpected end of GiAC output")
        if text[position[0]] == "[":
            position[0] += 1
            items = []
            skip_ws()
            if position[0] < len(text) and text[position[0]] == "]":
                position[0] += 1
                return items
            while True:
                items.append(parse_value())
                skip_ws()
                if position[0] >= len(text):
                    raise Unsupported("unbalanced GiAC list output")
                if text[position[0]] == ",":
                    position[0] += 1
                    continue
                if text[position[0]] == "]":
                    position[0] += 1
                    return items
                raise Unsupported("unexpected character in GiAC list output")
        start = position[0]
        depth = 0
        while position[0] < len(text):
            ch = text[position[0]]
            if ch in "([":
                depth += 1
            elif ch in ")]":
                if depth == 0 and ch == "]":
                    break
                depth -= 1
            elif ch == "," and depth == 0:
                break
            position[0] += 1
        atom = text[start:position[0]]
        return _from_giac_atom(atom)

    values = [parse_value()]
    skip_ws()
    while position[0] < len(text) and text[position[0]] == ",":
        position[0] += 1
        values.append(parse_value())
        skip_ws()
    if position[0] != len(text):
        raise Unsupported("trailing text in GiAC list output")
    return values[0] if len(values) == 1 else values


def _parse_giac_list(text: str):
    value = _parse_giac_structure(text)
    return value if isinstance(value, list) else [value]


def _parse_giac_nested(text: str):
    return _parse_giac_structure(text)


def _giac_numeric_string(expr, digits=15) -> str:
    return _value_string(expr, digits)


def _giac_adapter(op: str, inputs: dict, timeout: float) -> dict:
    import sympy as sp

    var = _primary_var(inputs)
    var_g = var

    def E(key="expr"):
        return _to_giac(inputs[key])

    if op == "expand":
        command = "expand(%s)" % E()
    elif op == "cancel":
        command = "normal(%s)" % E()
    elif op in ("factor", "factor_list"):
        command = "factors(%s)" % E()
    elif op == "gcd":
        command = "gcd(%s, %s)" % (_to_giac(inputs["polys"][0]), _to_giac(inputs["polys"][1]))
    elif op == "resultant":
        command = "resultant(%s, %s, %s)" % (
            _to_giac(inputs["polys"][0]),
            _to_giac(inputs["polys"][1]),
            var_g,
        )
    elif op == "simplify":
        command = "simplify(%s)" % E()
    elif op == "trigsimp":
        command = "tsimplify(%s)" % E()
    elif op == "fu":
        command = "trigsimplify(%s)" % E()
    elif op == "powsimp":
        command = "simplify(%s)" % E()
    elif op == "radsimp":
        command = "simplify(%s)" % E()
    elif op == "sqrtdenest":
        command = "simplify(%s)" % E()
    elif op == "apart":
        command = "partfrac(%s, %s)" % (E(), var_g)
    elif op == "together":
        command = "normal(%s)" % E()
    elif op == "diff":
        command = "diff(%s, %s)" % (E(), var_g)
    elif op == "series":
        order = int(inputs["order"])
        point = _to_giac(inputs["point"])
        command = "series(%s, %s=%s, %d)" % (E(), var_g, point, order)
    elif op == "limit":
        direction = {"both": "", "left": ",-1", "right": ",1"}[inputs.get("dir", "both")]
        command = "limit(%s, %s, %s%s)" % (E(), var_g, _to_giac(inputs["point"]), direction)
    elif op == "integrate":
        command = "integrate(%s, %s)" % (E(), var_g)
    elif op == "definite_integrate":
        command = "integrate(%s, %s, %s, %s)" % (
            E(),
            var_g,
            _to_giac(inputs["lo"]),
            _to_giac(inputs["hi"]),
        )
    elif op == "sum":
        command = "sum(%s, %s, %s, %s)" % (
            E(),
            var_g,
            _to_giac(inputs["lo"]),
            _to_giac(inputs["hi"]),
        )
    elif op == "solve":
        # csolve returns all complex roots; solve() drops non-real roots.
        command = "csolve(%s, %s)" % (E(), var_g)
    elif op == "roots":
        command = "roots(%s)" % E()
    elif op == "nroots":
        command = "proot(%s)" % E()
    elif op == "groebner":
        polys = ",".join(_to_giac(p) for p in inputs["polys"])
        variables = ",".join(inputs["vars"])
        command = "gbasis([%s],[%s])" % (polys, variables)
    elif op == "det":
        rows = [[_to_giac(cell) for cell in row] for row in _matrix_rows(inputs)]
        command = "det([%s])" % ",".join("[" + ",".join(row) + "]" for row in rows)
    elif op == "solve_linear":
        rows = _matrix_rows(inputs)
        vars_ = inputs["vars"]
        rhs = inputs["rhs"]
        eqs = []
        for i, row in enumerate(rows):
            terms = []
            for j, cell in enumerate(row):
                terms.append("(%s)*(%s)" % (_to_giac(cell), vars_[j]))
            eqs.append("(" + "+".join(terms) + ")-(%s)" % _to_giac(rhs[i]))
        command = "linsolve([%s],[%s])" % (",".join(eqs), ",".join(vars_))
    elif op == "hnf":
        rows = [[str(cell) for cell in row] for row in _int_matrix(inputs)]
        command = "ihermite([%s])" % ",".join("[" + ",".join(row) + "]" for row in rows)
    elif op == "snf":
        rows = [[str(cell) for cell in row] for row in _int_matrix(inputs)]
        command = "ismith([%s])" % ",".join("[" + ",".join(row) + "]" for row in rows)
    else:
        raise Unsupported("no GiAC command for op %r" % op)

    try:
        text = _run_icas(command, timeout)
    except subprocess.TimeoutExpired:
        raise
    except Exception as exc:
        raise Unsupported("icas failed: %s" % exc) from exc

    if not text:
        raise Unsupported("icas produced no output")

    # A command echoed back with an unknown function / unchanged input is inert.
    expressed_ops = {
        "expand",
        "cancel",
        "factor",
        "factor_list",
        "simplify",
        "trigsimp",
        "fu",
        "powsimp",
        "radsimp",
        "sqrtdenest",
        "apart",
        "together",
        "diff",
        "integrate",
        "definite_integrate",
        "sum",
        "solve",
        "roots",
        "nroots",
    }
    if op in expressed_ops:
        input_text = E()
        if text.replace(" ", "") == input_text.replace(" ", ""):
            raise Inert("GiAC echoed the input unchanged")

    if op in ("factor", "factor_list"):
        values = _parse_giac_list(text)
        if len(values) % 2 != 0:
            raise Unsupported("GiAC factors() returned an odd-length list")
        unit = sp.Integer(1)
        factors = []
        for i in range(0, len(values), 2):
            factor = values[i]
            mult = values[i + 1]
            if factor.is_number:
                unit *= factor ** int(mult)
            else:
                factors.append((factor, int(mult)))
        return _ok_factors(unit, factors)
    if op in ("gcd", "resultant", "expand", "cancel", "simplify", "trigsimp", "fu", "powsimp",
              "radsimp", "sqrtdenest", "apart", "together", "diff", "integrate",
              "limit", "sum"):
        result = _from_giac_atom(_strip_order_size(text))
        return _ok_expr(result)
    if op == "series":
        result = _from_giac_atom(_strip_order_size(text))
        return _ok_expr(
            _truncated_series(
                result, inputs["var"], c.sympify_zym(inputs["point"]), int(inputs["order"])
            )
        )
    if op == "definite_integrate":
        result = _from_giac_atom(text)
        payload = {"status": "ok", "values": [_value_string(result, 40)]}
        expr_text = _maybe_expr_text(result)
        if expr_text is not None:
            payload["expr"] = expr_text
        return payload
    if op == "solve":
        values = _parse_giac_list(text)
        return _ok_roots(sp.Integer(1), [(v, 1) for v in values])
    if op == "roots":
        values = _parse_giac_nested(text)
        pairs = []
        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                raise Unsupported("unexpected GiAC roots() shape")
            pairs.append((item[0], int(item[1])))
        return _ok_roots(_roots_unit(inputs), pairs)
    if op == "nroots":
        values = _parse_giac_list(text)
        return {"status": "ok", "values": [_giac_numeric_string(v, 15) for v in values]}
    if op == "groebner":
        polys = _parse_giac_list(text)
        basis = []
        for poly in polys:
            try:
                p = sp.Poly(poly, *[sp.Symbol(v) for v in inputs["vars"]], domain=sp.QQ)
            except sp.PolynomialError as exc:
                raise Unsupported("GiAC gbasis returned a non-polynomial") from exc
            basis.append(p.monic().as_expr())
        return _ok_basis(basis)
    if op == "det":
        return _ok_expr(_from_giac_atom(text))
    if op == "solve_linear":
        values = _parse_giac_list(text)
        if len(values) == 1 and isinstance(values[0], list):
            values = values[0]
        if len(values) != len(inputs["vars"]):
            raise Unsupported("GiAC linsolve returned an unexpected arity")
        return {"status": "ok", "exprs": [c.to_zym(v) for v in values]}
    if op in ("hnf", "snf"):
        pieces = _parse_giac_nested(text)
        if op == "hnf":
            if not isinstance(pieces, list) or len(pieces) != 2:
                raise Unsupported("unexpected GiAC ihermite shape")
            h = pieces[1]
            if not isinstance(h, list) or not all(isinstance(row, list) for row in h):
                raise Unsupported("unexpected GiAC ihermite matrix")
            # Verified in this session: ihermite returns H with H = U*A, i.e.
            # H's rows span the row lattice of the input (row-style HNF), the
            # same object FLINT's .hnf() returns.
            return _ok_matrix(h)
        if not isinstance(pieces, list) or len(pieces) != 3:
            raise Unsupported("unexpected GiAC ismith shape")
        s = pieces[1]
        if not isinstance(s, list) or not all(isinstance(row, list) for row in s):
            raise Unsupported("unexpected GiAC ismith matrix")
        return _ok_matrix(s)
    raise Unsupported("no GiAC converter for op %r" % op)


# ---------------------------------------------------------------------------
# msolve adapter (Groebner bases only)
# ---------------------------------------------------------------------------


def _run_msolve(polys, variables, timeout: float) -> str:
    import sympy as sp

    workdir = tempfile.mkdtemp(prefix="msolve-case-", dir="/tmp")
    try:
        input_path = os.path.join(workdir, "in.ms")
        output_path = os.path.join(workdir, "out.txt")
        rendered = []
        for text in polys:
            expr = c.sympify_zym(text)
            try:
                poly = sp.Poly(expr, *[sp.Symbol(v) for v in variables], domain=sp.ZZ)
            except (sp.PolynomialError, sp.CoercionFailed, sp.GeneratorsError) as exc:
                raise Unsupported("msolve needs integer-coefficient polynomials") from exc
            rendered.append(sp.sstr(poly.as_expr()).replace("**", "^").replace(" ", ""))
        with open(input_path, "w", encoding="utf-8") as handle:
            handle.write(",".join(variables) + "\n")
            handle.write("0\n")
            handle.write(",\n".join(rendered) + "\n")
        subprocess.run(
            [MSOLVE, "-g", "2", "-f", input_path, "-o", output_path, "-v", "0"],
            check=True,
            timeout=timeout,
            capture_output=True,
        )
        with open(output_path, "r", encoding="utf-8") as handle:
            return handle.read()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _msolve_adapter(op: str, inputs: dict, timeout: float) -> dict:
    import sympy as sp

    if op != "groebner":
        raise Unsupported("msolve adapter only implements groebner")
    if inputs.get("order", "grevlex") != "grevlex":
        raise Unsupported("msolve adapter only supports grevlex")
    text = _run_msolve(inputs["polys"], inputs["vars"], timeout)
    match = re.search(r"#---\s*\n\[(.*)\]:\s*$", text, re.S)
    if not match:
        raise Unsupported("msolve output had no basis block")
    body = re.sub(r"\s+", "", match.group(1))
    parts = [p for p in _split_top_level(body) if p]
    if not parts:
        raise Unsupported("msolve returned an empty basis")
    syms = [sp.Symbol(v) for v in inputs["vars"]]
    basis = []
    for part in parts:
        expr = c.sympify_zym(part)
        poly = sp.Poly(expr, *syms, domain=sp.QQ)
        basis.append(poly.monic().as_expr())
    return _ok_basis(basis)


# ---------------------------------------------------------------------------
# SimpliPy adapter
# ---------------------------------------------------------------------------

_SIMPLIPY_ENGINE = None


def _simplipy_engine():
    global _SIMPLIPY_ENGINE
    if _SIMPLIPY_ENGINE is None:
        if SIMPLIPY_PATH not in sys.path:
            sys.path.insert(0, SIMPLIPY_PATH)
        from simplipy.engine import SimpliPyEngine

        _SIMPLIPY_ENGINE = SimpliPyEngine.from_config(SIMPLIPY_CONFIG)
    return _SIMPLIPY_ENGINE


def _simplipy_adapter(op: str, inputs: dict) -> dict:
    if op != "simplify":
        raise Unsupported("SimpliPy has only simplify")
    engine = _simplipy_engine()
    source = inputs["expr"]
    output = engine.simplify(source)
    if not isinstance(output, str):
        output = str(output)
    if output.replace(" ", "") == source.replace(" ", ""):
        raise Inert("SimpliPy returned the input unchanged")
    expr = c.sympify_zym(output)
    return _ok_expr(expr)


# ---------------------------------------------------------------------------
# Worker protocol
# ---------------------------------------------------------------------------


def _dispatch(name: str, op: str, inputs: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    if name == "sympy":
        return _attach_sympy_nops(_sympy_adapter(op, inputs), __import__("sympy"))
    if name == "symengine":
        return _symengine_adapter(op, inputs)
    if name == "flint":
        return _flint_adapter(op, inputs)
    if name == "ginacsympy":
        return _ginac_adapter(op, inputs)
    if name == "giac":
        return _giac_adapter(op, inputs, timeout)
    if name == "msolve":
        return _msolve_adapter(op, inputs, timeout)
    if name == "simplipy":
        return _simplipy_adapter(op, inputs)
    raise Unsupported("unknown oracle %r" % name)


def _worker_main(name: str) -> int:
    import traceback

    try:
        # Import the engine once, before announcing readiness, so the
        # parent's per-case timer never includes a cold import.
        if name == "sympy":
            import sympy  # noqa: F401
        elif name == "symengine":
            import symengine  # noqa: F401
        elif name == "flint":
            import flint  # noqa: F401
        elif name == "ginacsympy":
            import ginacsympy  # noqa: F401
        elif name == "simplipy":
            _simplipy_engine()
        print(json.dumps({"status": "ready"}), flush=True)
    except Exception as exc:
        print(json.dumps({"status": "error", "message": "worker import failed: %s" % exc}), flush=True)
        return 1

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            result = _dispatch(name, request["op"], request["inputs"])
        except Unsupported as exc:
            result = {"status": "unsupported", "message": str(exc)}
        except Inert as exc:
            result = {"status": "inert", "message": str(exc)}
        except c.ScopeError as exc:
            result = {"status": "unsupported", "message": str(exc)}
        except Exception as exc:  # keep the worker alive for the next case
            result = {
                "status": "error",
                "message": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(limit=3),
            }
        print(json.dumps(result), flush=True)
    return 0


# ---------------------------------------------------------------------------
# Parent-side client with a hard per-case timeout
# ---------------------------------------------------------------------------


class WorkerClient:
    def __init__(self, name: str):
        self.name = name
        self.proc = None
        self.start_timeout = 60.0

    def _kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=2)
            except Exception:
                pass
        self.proc = None

    def _readline(self, timeout: float):
        if self.proc is None or self.proc.poll() is not None:
            return None
        try:
            ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        except Exception:
            return None
        if not ready:
            return None
        return self.proc.stdout.readline()

    def _start(self):
        script = os.path.abspath(__file__)
        self.proc = subprocess.Popen(
            [sys.executable, script, "--worker", self.name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        line = self._readline(self.start_timeout)
        if line is None:
            self._kill()
            raise Unsupported("worker for %s failed to start" % self.name)
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            self._kill()
            raise Unsupported("worker for %s emitted non-protocol output" % self.name)
        if message.get("status") != "ready":
            self._kill()
            raise Unsupported("worker for %s: %s" % (self.name, message.get("message", "failed")))

    def run(self, op: str, inputs: dict, timeout: float) -> dict:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        request = json.dumps({"op": op, "inputs": inputs})
        try:
            self.proc.stdin.write(request + "\n")
            self.proc.stdin.flush()
        except Exception as exc:
            self._kill()
            return {"status": "error", "message": "worker write failed: %s" % exc}
        line = self._readline(timeout)
        if line is None:
            self._kill()
            return {"status": "timeout", "message": "exceeded %.3fs" % timeout}
        if line == "":
            self._kill()
            return {"status": "error", "message": "worker exited unexpectedly"}
        try:
            result = json.loads(line)
        except json.JSONDecodeError:
            self._kill()
            return {"status": "error", "message": "worker emitted malformed JSON"}
        if result.get("status") == "error":
            # Worker stays alive; engine exceptions are per-case.
            result.pop("traceback", None)
        return result

    def close(self):
        self._kill()


_CLIENTS: dict = {}


def _client(name: str) -> WorkerClient:
    if name not in _CLIENTS:
        _CLIENTS[name] = WorkerClient(name)
    return _CLIENTS[name]


def close_all():
    for client in list(_CLIENTS.values()):
        client.close()
    _CLIENTS.clear()


import atexit  # noqa: E402  (kept next to close_all for clarity)

atexit.register(close_all)


def run_oracle(name: str, op: str, inputs: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
    """Run one oracle on one case and return a normalised result dict."""
    if name not in ORACLE_OPS:
        return {"status": "unsupported", "message": "unknown oracle %r" % name}
    if op not in ORACLE_OPS[name]:
        return {"status": "unsupported", "message": "%s has no %s adapter" % (name, op)}
    if name == "giac":
        try:
            return _giac_adapter(op, inputs, timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "message": "icas exceeded %.3fs" % timeout}
        except Unsupported as exc:
            return {"status": "unsupported", "message": str(exc)}
        except Inert as exc:
            return {"status": "inert", "message": str(exc)}
        except c.ScopeError as exc:
            return {"status": "unsupported", "message": str(exc)}
        except Exception as exc:
            return {"status": "error", "message": "%s: %s" % (type(exc).__name__, exc)}
    if name == "msolve":
        try:
            return _msolve_adapter(op, inputs, timeout)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "message": "msolve exceeded %.3fs" % timeout}
        except Unsupported as exc:
            return {"status": "unsupported", "message": str(exc)}
        except Inert as exc:
            return {"status": "inert", "message": str(exc)}
        except c.ScopeError as exc:
            return {"status": "unsupported", "message": str(exc)}
        except Exception as exc:
            return {"status": "error", "message": "%s: %s" % (type(exc).__name__, exc)}
    try:
        return _client(name).run(op, inputs, timeout)
    except Unsupported as exc:
        return {"status": "unsupported", "message": str(exc)}
    except Exception as exc:
        return {"status": "error", "message": "%s: %s" % (type(exc).__name__, exc)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Zym oracle adapters")
    parser.add_argument("--worker", metavar="NAME")
    args = parser.parse_args(argv)
    if args.worker:
        return _worker_main(args.worker)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
