#!/usr/bin/env python3
"""Curator module for the calculus group: ``diff``, ``series``, ``limit``,
``integrate`` and ``sum``.

Run it to materialise ``cases_raw/calculus.jsonl``:

    python3 cases/calculus.py

Sources and licensing
---------------------
* SymPy 1.14.0 test modules (BSD-3-Clause) contribute expression strings
  only.  Every imported case carries a ``sympy:<module>#<test>`` tag naming
  the module path relative to the SymPy package root.
* Cases marked ``curated:`` are hand-written from standard CAS identities and
  transformations; they are original work.
* No GPL/LGPL/source-available suite (FLINT, GiAC, GiNaC, msolve,
  Symbolica) was read for this module.  Those engines remain black-box
  oracles.

Scope filtering
---------------
Candidates containing special functions (gamma, erf, Bessel, LambertW, hyper,
meijerg), ``Piecewise``, ``RootOf``, inert ``Integral``/``Derivative`` or
relations are fed through :class:`common.Case`, which rejects them; the
rejected candidates are listed in ``REJECTED`` and the module prints a
per-reason skip counter instead of emitting them.

Notes on the case mix
---------------------
* ``diff`` and ``limit`` are ``exact_canonical``; ``series``, indefinite
  ``integrate`` and ``sum`` are probe-bearing; ``definite_integrate`` is
  ``mp_numeric``.  There is no ``multiset_up_to_unit`` op in this group
  (that mode belongs to factor/gcd/roots).
* Antiderivative candidates whose natural GiAC form wraps a logarithm in
  ``abs`` (e.g. ``1/x``, ``tan(x)``) are deliberately absent: over complex
  probes ``log(x)`` and ``log(abs(x))`` are not equivalent, so such cases
  would end up ``disputed``.  Integrands that integrate to ``Si``, ``Ci``,
  ``Ei``, ``erf`` or gamma are excluded as special-function results.
* Every ``definite_integrate`` case has finite bounds: the 40-dps expected
  builder in this tree cannot evaluate an infinite bound, so improper
  integrals are left out rather than emitted as cases that could not freeze.
* ``tier="frontier"`` marks the hard edge cases (asymptotic/branch-cut
  limits, logarithmic and elliptic integrals, parametric limits, high-degree
  power sums).  Everything else is ``core``.
"""

from __future__ import annotations

import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import common as c

# Provenance module paths, relative to the SymPy package root.
SYMPY_DIFF = "core/tests/test_diff.py"
SYMPY_SERIES = "series/tests/test_series.py"
SYMPY_LIMITS = "series/tests/test_limits.py"
SYMPY_INTEGRALS = "integrals/tests/test_integrals.py"
SYMPY_SUMS = "concrete/tests/test_sums_products.py"
SYMPY_GRUNTZ = "series/tests/test_gruntz.py"
SYMPY_MANUAL = "integrals/tests/test_manual.py"
SYMPY_HEURISCH = "integrals/tests/test_heurisch.py"

MIN_CASES = 190
TARGET_CASES = 280


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def _curated(domain: str, note: str) -> str:
    return c.prov("curated", "cases/calculus.py", "%s_%s" % (domain, _slug(note)))


# ---------------------------------------------------------------------------
# Builders: each returns (domain, op, inputs, tier, source)
# ---------------------------------------------------------------------------


def S_diff(expr, var, test):
    return ("diff", "diff", {"expr": expr, "var": var}, "core", c.prov("sympy", SYMPY_DIFF, test))


def C_diff(expr, var, note, tier="core"):
    return ("diff", "diff", {"expr": expr, "var": var}, tier, _curated("diff", note))


def S_series(expr, var, point, order, test, tier="core"):
    return (
        "series",
        "series",
        {"expr": expr, "var": var, "point": point, "order": order},
        tier,
        c.prov("sympy", SYMPY_SERIES, test),
    )


def C_series(expr, var, point, order, note, tier="core"):
    return (
        "series",
        "series",
        {"expr": expr, "var": var, "point": point, "order": order},
        tier,
        _curated("series", note),
    )


def S_limit(expr, var, point, direction, test, tier="core"):
    return (
        "limit",
        "limit",
        {"expr": expr, "var": var, "point": point, "dir": direction},
        tier,
        c.prov("sympy", SYMPY_LIMITS, test),
    )


def C_limit(expr, var, point, direction, note, tier="core"):
    return (
        "limit",
        "limit",
        {"expr": expr, "var": var, "point": point, "dir": direction},
        tier,
        _curated("limit", note),
    )


def S_integrate(expr, var, test):
    return ("integrate", "integrate", {"expr": expr, "var": var}, "core", c.prov("sympy", SYMPY_INTEGRALS, test))


def C_integrate(expr, var, note, tier="core"):
    return ("integrate", "integrate", {"expr": expr, "var": var}, tier, _curated("integrate", note))


def S_definite(expr, var, lo, hi, test, tier="core"):
    return (
        "integrate",
        "definite_integrate",
        {"expr": expr, "var": var, "lo": lo, "hi": hi},
        tier,
        c.prov("sympy", SYMPY_INTEGRALS, test),
    )


def C_definite(expr, var, lo, hi, note, tier="core"):
    return (
        "integrate",
        "definite_integrate",
        {"expr": expr, "var": var, "lo": lo, "hi": hi},
        tier,
        _curated("integrate", note),
    )


def G_limit(expr, var, point, direction, test, tier="core"):
    return (
        "limit",
        "limit",
        {"expr": expr, "var": var, "point": point, "dir": direction},
        tier,
        c.prov("sympy", SYMPY_GRUNTZ, test),
    )


def _integrate_from(module, expr, var, test):
    return ("integrate", "integrate", {"expr": expr, "var": var}, "core", c.prov("sympy", module, test))


def M_integrate(expr, var, test):
    return _integrate_from(SYMPY_MANUAL, expr, var, test)


def H_integrate(expr, var, test):
    return _integrate_from(SYMPY_HEURISCH, expr, var, test)


def H_definite(expr, var, lo, hi, test):
    return (
        "integrate",
        "definite_integrate",
        {"expr": expr, "var": var, "lo": lo, "hi": hi},
        "core",
        c.prov("sympy", SYMPY_HEURISCH, test),
    )


def S_sum(expr, var, lo, hi, test, tier="core"):
    return (
        "sum",
        "sum",
        {"expr": expr, "var": var, "lo": lo, "hi": hi},
        tier,
        c.prov("sympy", SYMPY_SUMS, test),
    )


def C_sum(expr, var, lo, hi, note, tier="core"):
    return (
        "sum",
        "sum",
        {"expr": expr, "var": var, "lo": lo, "hi": hi},
        tier,
        _curated("sum", note),
    )


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------

DIFF_CASES = [
    # --- imported from core/tests/test_diff.py ---
    S_diff("3*(-2+x^2)*cos(x)+x*(-6+x^2)*sin(x)", "x", "test_diff2"),
    S_diff("(x+1)^3", "x", "test_diff2"),
    S_diff("x*(x+1)^3", "x", "test_diff2"),
    S_diff("2*x*exp(x^2)", "x", "test_diff2"),
    S_diff("a*b+sin(b^5)", "a", "test_diff3"),
    S_diff("a*b+sin(b^5)", "b", "test_diff3"),
    S_diff("tan(c)", "c", "test_diff3"),
    S_diff("c*log(c)-c", "c", "test_diff3"),
    S_diff("log(sin(c))", "c", "test_diff3"),
    S_diff("2^a/log(2)", "a", "test_diff3"),
    S_diff("a*(b+c)", "a", "test_diff"),
    S_diff("a*(b+c)", "b", "test_diff"),
    S_diff("c^2", "c", "test_diff"),
    S_diff("a*b*c", "c", "test_diff"),
    # --- curated ---
    C_diff("x^3*sin(x)", "x", "product_rule_cubic_sine"),
    C_diff("x^2*exp(x)", "x", "product_rule_poly_exp"),
    C_diff("x*log(x)", "x", "product_rule_log"),
    C_diff("x^2*log(x)", "x", "product_rule_poly_log"),
    C_diff("log(x)/x", "x", "quotient_rule_log"),
    C_diff("exp(x)*sin(x)", "x", "exp_times_sin"),
    C_diff("exp(x)*cos(x)", "x", "exp_times_cos"),
    C_diff("sin(x)^2", "x", "chain_rule_sin_squared"),
    C_diff("cos(x)^3", "x", "chain_rule_cos_cubed"),
    C_diff("tan(x)", "x", "tan_derivative"),
    C_diff("sec(x)", "x", "sec_derivative"),
    C_diff("csc(x)", "x", "csc_derivative"),
    C_diff("cot(x)", "x", "cot_derivative"),
    C_diff("sqrt(x)", "x", "sqrt_derivative"),
    C_diff("1/sqrt(x)", "x", "reciprocal_sqrt"),
    C_diff("(x^2+1)^3", "x", "chain_rule_cube"),
    C_diff("1/(x^2+1)", "x", "reciprocal_quadratic"),
    C_diff("(x^2+1)/(x-1)", "x", "quotient_rule_quadratic_linear"),
    C_diff("(x^3-1)/(x+1)", "x", "quotient_rule_cubic_linear"),
    C_diff("atan(x)", "x", "atan_derivative"),
    C_diff("asin(x)", "x", "asin_derivative"),
    C_diff("log(x^2+1)", "x", "log_of_quadratic"),
    C_diff("exp(sin(x))", "x", "exp_of_sin"),
    C_diff("sin(exp(x))", "x", "sin_of_exp"),
    C_diff("sinh(x)", "x", "sinh_derivative"),
    C_diff("cosh(x)", "x", "cosh_derivative"),
    C_diff("tanh(x)", "x", "tanh_derivative"),
    C_diff("x^3*exp(-x)", "x", "product_rule_cubic_decay"),
    C_diff("a*x^2+b*x+c", "x", "general_quadratic"),
    C_diff("a*x^2+b*x+c", "a", "quadratic_in_coefficient"),
    C_diff("x^2*y^3", "y", "partial_in_y"),
    C_diff("x*y*log(x)", "y", "partial_log_product"),
    C_diff("sin(x*y)", "x", "partial_sin_product"),
    C_diff("log(x*y)", "x", "partial_log_product_2"),
    C_diff("sqrt(x^2+1)", "x", "sqrt_of_quadratic"),
    C_diff("1/(x^2-1)", "x", "reciprocal_difference"),
    C_diff("sin(x)/x", "x", "sinc_derivative"),
    C_diff("x^2*cos(x)", "x", "poly_times_cos"),
    C_diff("atan(x^2)", "x", "atan_of_square"),
    C_diff("exp(-x^2)", "x", "gaussian_derivative"),
    C_diff("1/(1+exp(x))", "x", "logistic_derivative"),
    C_diff("log(log(x))", "x", "iterated_log"),
    C_diff("x*sqrt(x)", "x", "three_halves_power"),
    C_diff("(x+1)/(x^2+1)", "x", "quotient_linear_quadratic"),
    C_diff("x^4-3*x^3+2*x^2-x+5", "x", "quartic_polynomial"),
    C_diff("x^x", "x", "x_to_the_x", tier="frontier"),
    C_diff("x^(1/x)", "x", "x_to_reciprocal_x", tier="frontier"),
    C_diff("sqrt(x+sqrt(x))", "x", "nested_radical"),
    C_diff("exp(x)*log(x)", "x", "exp_times_log"),
]

# ---------------------------------------------------------------------------
# series
# ---------------------------------------------------------------------------

SERIES_CASES = [
    # --- imported from series/tests/test_series.py ---
    S_series("sin(x)", "x", "0", 6, "test_sin"),
    S_series("cos(x)", "x", "0", 6, "test_cos"),
    S_series("exp(x)", "x", "0", 6, "test_exp"),
    S_series("exp(cos(x))", "x", "0", 6, "test_exp2"),
    S_series("cos(x)", "x", "pi", 3, "test_issue_7203"),
    S_series("1/(x^(-2)+x^(-3))", "x", "0", 6, "test_issue_10761"),
    S_series("(x^2+x+1)/(x^3+x^2)", "x", "oo", 6, "test_issue_9549"),
    S_series("atan(x)", "x", "oo", 6, "test_issue_15539"),
    S_series("atan(x)", "x", "-oo", 6, "test_issue_15539"),
    S_series("cos(1+x+x^2)", "x", "0", 5, "test_issue_4583"),
    S_series("sin(1/x)", "x", "oo", 5, "test_issue_5223"),
    # --- curated ---
    C_series("1/(1-x)", "x", "0", 8, "geometric_series"),
    C_series("1/(1+x)", "x", "0", 8, "alternating_geometric"),
    C_series("log(1+x)", "x", "0", 7, "log_series"),
    C_series("log(1-x)", "x", "0", 7, "log_series_negative"),
    C_series("tan(x)", "x", "0", 8, "tangent_series"),
    C_series("sin(x)/x", "x", "0", 6, "sinc_series"),
    C_series("(exp(x)-1)/x", "x", "0", 6, "expm1_over_x"),
    C_series("sqrt(1+x)", "x", "0", 6, "binomial_half"),
    C_series("1/sqrt(1-x)", "x", "0", 6, "binomial_minus_half"),
    C_series("sqrt(1-x^2)", "x", "0", 8, "circle_series"),
    C_series("sin(x^2)", "x", "0", 8, "sin_of_square"),
    C_series("exp(-x^2)", "x", "0", 8, "gaussian_series"),
    C_series("x/(exp(x)-1)", "x", "0", 6, "bernoulli_series", tier="frontier"),
    C_series("log(cos(x))", "x", "0", 8, "log_cosine"),
    C_series("sin(x)*exp(x)", "x", "0", 8, "sine_times_exp"),
    C_series("sinh(x)", "x", "0", 8, "sinh_series"),
    C_series("tanh(x)", "x", "0", 8, "tanh_series"),
    C_series("atan(x)", "x", "0", 8, "atan_series"),
    C_series("asin(x)", "x", "0", 8, "asin_series"),
    C_series("log(x)", "x", "1", 6, "log_at_one"),
    C_series("1/x", "x", "1", 6, "reciprocal_at_one"),
    C_series("sqrt(x)", "x", "1", 5, "sqrt_at_one"),
    C_series("1/(1-x)", "x", "2", 6, "geometric_at_two"),
    C_series("1/(x^2+1)", "x", "0", 8, "reciprocal_quadratic_series"),
    C_series("x^3/(1-x)", "x", "0", 7, "shifted_geometric"),
    C_series("1/(1-x)^2", "x", "0", 8, "negative_binomial"),
    C_series("exp(x)*cos(x)", "x", "0", 8, "exp_times_cosine"),
    C_series("log(1+x)/x", "x", "0", 7, "log_over_x"),
    C_series("tan(x)/x", "x", "0", 8, "tan_over_x"),
    C_series("1/(x^2-1)", "x", "0", 8, "reciprocal_difference_series"),
    C_series("exp(sin(x))", "x", "0", 7, "exp_of_sine_series"),
    C_series("1/(x+1)", "x", "oo", 5, "reciprocal_at_infinity"),
    C_series("sqrt(x^2+1)", "x", "oo", 6, "sqrt_at_infinity"),
    C_series("(x+1)/(x-1)", "x", "oo", 5, "rational_at_infinity"),
    C_series("exp(1/x)", "x", "oo", 5, "exp_reciprocal_at_infinity"),
    C_series("log(sin(x)/x)", "x", "0", 6, "log_sinc", tier="frontier"),
    C_series("1/(x+2)", "x", "-1", 5, "reciprocal_negative_point"),
    C_series("sqrt(1+x^2)", "x", "0", 6, "sqrt_one_plus_square"),
    C_series("(1+x)^(1/3)", "x", "0", 6, "binomial_third"),
    C_series("1/(1-x^2)", "x", "0", 8, "even_geometric"),
    C_series("log(1+x^2)", "x", "0", 8, "log_one_plus_square"),
    C_series("exp(x)/(1-x)", "x", "0", 8, "exp_over_one_minus_x"),
    C_series("cos(x)", "x", "1", 4, "cosine_at_one"),
    C_series("exp(x)", "x", "1", 5, "exp_at_one"),
    C_series("atan(x)/x", "x", "0", 8, "atan_over_x"),
]

# ---------------------------------------------------------------------------
# limit
# ---------------------------------------------------------------------------

LIMIT_CASES = [
    # --- imported from series/tests/test_limits.py ---
    S_limit("sin(x)/x", "x", "0", "both", "test_basic1"),
    S_limit("x*log(x)", "x", "0", "right", "test_basic1"),
    S_limit("1/x^2", "x", "0", "both", "test_basic1"),
    S_limit("1/x", "x", "0", "right", "test_basic3"),
    S_limit("1/x", "x", "0", "left", "test_basic3"),
    S_limit("sqrt(x+1)-sqrt(x)", "x", "oo", "both", "test_basic4"),
    S_limit("13+1/x-exp(-x)", "x", "oo", "both", "test_basic2"),
    S_limit("1+(1+1/x)^x", "x", "oo", "both", "test_exponential"),
    S_limit("log(x)/(x^2+3)", "x", "2", "both", "test_issue_4090"),
    S_limit("atan(x)", "x", "oo", "both", "test_issue_5184"),
    S_limit("sin(x)/x", "x", "oo", "both", "test_issue_5184"),
    S_limit("atan(1/x)", "x", "0", "left", "test_branch_cuts"),
    S_limit("atan(1/x)", "x", "0", "right", "test_branch_cuts"),
    S_limit("atan(exp(1/x))", "x", "0", "right", "test_issue_25847"),
    S_limit("atan(exp(1/x))", "x", "0", "left", "test_issue_25847"),
    S_limit("atan(sin(x)/x)", "x", "0", "both", "test_issue_25847"),
    S_limit("asin(sin(x)/x)", "x", "0", "both", "test_issue_25847"),
    S_limit("((1+x)^(1/x)-E)/x", "x", "0", "both", "test_issue_20365", tier="frontier"),
    S_limit("2^(1/x)", "x", "0", "right", "test_issue_28975", tier="frontier"),
    S_limit("log(x)", "x", "oo", "left", "test_issue_28558"),
    S_limit("x*(-1+(x+log(x+1)+1)/(x+log(x)))", "x", "oo", "both", "test_issue_13403"),
    S_limit(
        "(-x^3*log(x)^3+(x-1)*(x+1)^2*log(x+1)^3)/(x^2*log(x)^3)",
        "x",
        "oo",
        "both",
        "test_issue_13416",
    ),
    S_limit("atan(x)+sqrt(x+1)-sqrt(x)", "x", "oo", "both", "test_atan"),
    G_limit("x-log(1+exp(x))", "x", "oo", "both", "test_limit3"),
    G_limit("(3^(1/x)+5^(1/x))^x", "x", "0", "right", "test_limit4", tier="frontier"),
    G_limit("exp(x)/(1+exp(x))", "x", "oo", "both", "test_limit3"),
    # --- curated ---
    C_limit("(x^2-1)/(x-1)", "x", "1", "both", "removable_linear_factor"),
    C_limit("(x^2-4)/(x-2)", "x", "2", "both", "removable_at_two"),
    C_limit("(x^3-1)/(x^2-1)", "x", "1", "both", "cubic_over_quadratic"),
    C_limit("(x^2+5*x+6)/(x+2)", "x", "-2", "both", "removable_at_minus_two"),
    C_limit("(x^3+x^2-2*x)/(x^2-x)", "x", "1", "both", "double_removable_factor"),
    C_limit("(1+1/x)^x", "x", "oo", "both", "e_as_a_limit"),
    C_limit("(1+x)^(1/x)", "x", "0", "both", "e_as_a_limit_at_zero"),
    C_limit("x^x", "x", "0", "both", "zero_to_zero", tier="frontier"),
    C_limit("log(x)/x", "x", "oo", "both", "log_over_linear"),
    C_limit("(sqrt(1+x)-1)/x", "x", "0", "both", "conjugate_rationalization"),
    C_limit("(sqrt(4+x)-2)/x", "x", "0", "both", "conjugate_at_four"),
    C_limit("(exp(x)-1-x)/x^2", "x", "0", "both", "second_order_exp_cancellation"),
    C_limit("(exp(x)-1-x-x^2/2)/x^3", "x", "0", "both", "third_order_exp_cancellation", tier="frontier"),
    C_limit("(x-sin(x))/x^3", "x", "0", "both", "third_order_sine_cancellation"),
    C_limit("(tan(x)-x)/x^3", "x", "0", "both", "third_order_tangent_cancellation"),
    C_limit("(2*x^3-x)/(5*x^3+3)", "x", "oo", "both", "ratio_of_cubics"),
    C_limit("log(1+x)/x", "x", "0", "both", "log_one_plus_x_over_x"),
    C_limit("(1-cos(x))/x", "x", "0", "both", "cosine_cancellation"),
    C_limit("exp(-1/x)", "x", "0", "right", "exponential_reciprocal_right"),
    C_limit("(exp(x)-exp(-x))/x", "x", "0", "both", "hyperbolic_sine_over_x"),
    C_limit("(exp(x)-1)/sin(x)", "x", "0", "both", "exp_over_sine"),
    C_limit("(1+2/x)^x", "x", "oo", "both", "e_squared_limit"),
    C_limit("(x^2-3*x+2)/(x^2-1)", "x", "1", "both", "quadratic_ratio_at_root"),
    C_limit("(x^3-3*x+2)/(x-1)^2", "x", "1", "both", "double_root_cancellation"),
    C_limit("(x^4-1)/(x^3-1)", "x", "1", "both", "quartic_over_cubic"),
    C_limit("(sqrt(x)-1)/(x-1)", "x", "1", "both", "sqrt_difference_quotient"),
    C_limit("(sec(x)-1)/x^2", "x", "0", "both", "secant_cancellation"),
    C_limit("(exp(sin(x))-1)/x", "x", "0", "both", "exp_of_sine_at_zero"),
    C_limit("(x^2-a^2)/(x-a)", "x", "a", "both", "parametric_removable_singularity"),
    C_limit("(1-x)^(1/x)", "x", "0", "both", "one_minus_x_limit"),
    C_limit("(a*x^2+b*x+c)/(d*x^2+g*x+f)", "x", "oo", "both", "parametric_ratio_at_infinity"),
    C_limit("1/x^2-1/sin(x)^2", "x", "0", "both", "cosecant_expansion", tier="frontier"),
    C_limit("(sin(x)-x+x^3/6)/x^5", "x", "0", "both", "fifth_order_sine_cancellation", tier="frontier"),
]

# ---------------------------------------------------------------------------
# integrate (indefinite and definite)
# ---------------------------------------------------------------------------

INTEGRATE_CASES = [
    # --- imported from integrals/tests/test_integrals.py ---
    C_integrate("log(x)", "x", "logarithm"),
    C_integrate("x*exp(x)", "x", "poly_times_exp"),
    C_integrate("sin(x)/cos(x)^3", "x", "secant_cubed"),
    S_integrate("sqrt(x)", "x", "test_issue_3560"),
    S_integrate("1/(1+x^2)", "x", "test_issue_3788"),
    # --- curated indefinite ---
    C_integrate("x^2", "x", "monomial"),
    C_integrate("3*x^2+2*x-1", "x", "quadratic_polynomial"),
    C_integrate("x^2*exp(-x)", "x", "poly_times_decaying_exp"),
    C_integrate("exp(-x)", "x", "decaying_exp"),
    C_integrate("cos(x)", "x", "cosine"),
    C_integrate("cos(3*x)", "x", "cosine_scaled"),
    C_integrate("sin(x)^2", "x", "sine_squared"),
    C_integrate("cos(x)^2", "x", "cosine_squared"),
    M_integrate("sin(x)*cos(x)", "x", "test_manual_true"),
    C_integrate("sin(x)^3", "x", "sine_cubed"),
    C_integrate("1/(1+4*x^2)", "x", "scaled_arctangent"),
    C_integrate("x/(x^2+1)", "x", "log_derivative"),
    C_integrate("x^2/(x^2+1)", "x", "improper_rational"),
    C_integrate("1/sqrt(1-x^2)", "x", "arcsine_integrand"),
    C_integrate("x^(1/3)", "x", "cube_root"),
    H_integrate("x^(4/3)*log(x)", "x", "test_heurisch_issue_26930"),
    C_integrate("x*log(x)", "x", "poly_times_log"),
    C_integrate("x^2*log(x)", "x", "quadratic_times_log"),
    C_integrate("log(x)^2", "x", "log_squared"),
    M_integrate("exp(x)*sin(x)", "x", "test_manual_true"),
    C_integrate("exp(x)*cos(x)", "x", "exp_times_cosine"),
    C_integrate("x*sin(x)", "x", "poly_times_sine"),
    C_integrate("x^2*sin(x)", "x", "quadratic_times_sine"),
    C_integrate("sinh(x)", "x", "hyperbolic_sine"),
    C_integrate("cosh(x)", "x", "hyperbolic_cosine"),
    C_integrate("sec(x)^2", "x", "secant_squared"),
    C_integrate("csc(x)^2", "x", "cosecant_squared"),
    C_integrate("x*sqrt(x+1)", "x", "shifted_square_root"),
    C_integrate("sqrt(1-x^2)", "x", "circle_quarter"),
    C_integrate("x*sqrt(1-x^2)", "x", "circle_substitution"),
    C_integrate("1/(1+x)^2", "x", "reciprocal_square"),
    C_integrate("x/(1+x^2)^2", "x", "reciprocal_square_substitution"),
    C_integrate("x^3/(1+x^2)", "x", "odd_rational"),
    C_integrate("1/(x^2+x+1)", "x", "irreducible_quadratic"),
    C_integrate("sin(log(x))", "x", "sine_of_log"),
    C_integrate("cos(log(x))", "x", "cosine_of_log"),
    C_integrate("exp(sqrt(x))", "x", "exp_of_square_root"),
    C_integrate("exp(x)/(1+exp(x))", "x", "logistic"),
    C_integrate("sin(x)/(1+cos(x))", "x", "tangent_half_angle"),
    C_integrate("x*exp(-x)", "x", "linear_decay"),
    C_integrate("x*exp(x^2)", "x", "gaussian_antiderivative"),
    C_integrate("atan(x)", "x", "arctangent"),
    C_integrate("atan(x)/(1+x^2)", "x", "arctangent_squared"),
    # --- imported definite ---
    S_definite("log(x)", "x", "0", "1", "test_improper_integral"),
    S_definite("log(1-x)/x", "x", "0", "1", "test_log_polylog"),
    S_definite("1/(x^5+1)", "x", "2", "4", "test_evalf_issue_939", tier="frontier"),
    S_definite("sqrt(1-x^3)", "x", "0", "1", "test_issue_14144", tier="frontier"),
    S_definite("1/sqrt(1-x^3)", "x", "0", "1", "test_issue_14144", tier="frontier"),
    S_definite("1/(2-cos(x))", "x", "0", "pi", "test_issue_8623"),
    S_definite(
        "(1+cos(2*x))/(3-2*cos(2*x))", "x", "0", "pi", "test_issue_8623", tier="frontier"
    ),
    S_definite(
        "(x^4-2*x^2+1)*sqrt(1-x^2)", "x", "-1", "1", "test_issue_19427", tier="frontier"
    ),
    H_definite("x^(4/3)*log(x)", "x", "0", "1", "test_heurisch_issue_26930"),
    # --- curated definite (finite bounds only) ---
    C_definite("x^2", "x", "0", "1", "unit_parabola"),
    C_definite("x^3", "x", "0", "2", "cubic_on_zero_two"),
    C_definite("exp(-x)", "x", "0", "1", "decaying_exp_interval"),
    C_definite("exp(x)", "x", "0", "1", "exp_interval"),
    C_definite("sin(x)", "x", "0", "pi", "sine_half_period"),
    C_definite("cos(x)", "x", "0", "pi/2", "cosine_quarter_period"),
    C_definite("sin(x)^2", "x", "0", "2*pi", "sine_squared_period"),
    C_definite("cos(x)^2", "x", "0", "pi", "cosine_squared_half_period"),
    C_definite("1/(1+x^2)", "x", "0", "1", "arctangent_unit"),
    C_definite("1/(1+x^2)", "x", "-1", "1", "arctangent_symmetric"),
    C_definite("1/(1+x^4)", "x", "0", "1", "quartic_denominator"),
    C_definite("1/(x^2+4)", "x", "-2", "2", "shifted_quadratic"),
    C_definite("log(1+x)/x", "x", "0", "1", "log_ratio_integral"),
    C_definite("sqrt(1-x^2)", "x", "-1", "1", "semicircle"),
    C_definite("1/sqrt(x)", "x", "0", "1", "improper_endpoint_sqrt"),
    C_definite("tan(x)", "x", "0", "pi/4", "tangent_quarter"),
    C_definite("x*sin(x)", "x", "0", "pi", "poly_sine_interval"),
]

# ---------------------------------------------------------------------------
# sum
# ---------------------------------------------------------------------------

SUM_CASES = [
    # --- imported from concrete/tests/test_sums_products.py ---
    S_sum("k^3", "k", "1", "b", "test_polynomial_sums"),
    S_sum("k^6", "k", "1", "b", "test_polynomial_sums"),
    S_sum("k^2", "k", "3", "8", "test_polynomial_sums"),
    S_sum("2^k", "k", "0", "b", "test_geometric_sums"),
    S_sum("3^(-n)", "n", "4", "oo", "test_geometric_sums"),
    S_sum("(1/2)^n", "n", "1", "oo", "test_geometric_sums"),
    S_sum("1/n^2", "n", "1", "oo", "test_Sum_doit"),
    S_sum("1/n^4", "n", "1", "oo", "test_hypersum"),
    S_sum("1", "k", "a", "b", "test_arithmetic_sums"),
    # --- curated ---
    C_sum("k", "k", "1", "n", "arithmetic_sum"),
    C_sum("k^2", "k", "2", "n", "square_sum_shifted"),
    C_sum("k^4", "k", "1", "n", "quartic_power_sum"),
    C_sum("k^5", "k", "1", "n", "quintic_power_sum"),
    C_sum("2*k+1", "k", "0", "n", "odd_numbers"),
    C_sum("2^(-k)", "k", "0", "n", "halving_geometric"),
    C_sum("(1/2)^k", "k", "0", "n", "geometric_half"),
    C_sum("1/(n*(n+1))", "n", "1", "oo", "telescoping_infinite"),
    C_sum("1/(n*(n+1))", "n", "1", "m", "telescoping_finite"),
    C_sum("(-1)^k", "k", "0", "n", "alternating_constant"),
    C_sum("(-1)^k/(2*k+1)", "k", "0", "oo", "leibniz_series", tier="frontier"),
    C_sum("k/(2^k)", "k", "0", "oo", "weighted_geometric", tier="frontier"),
    C_sum("k^2/2^k", "k", "0", "oo", "quadratic_weighted_geometric"),
    C_sum("1/(4*k^2-1)", "k", "1", "oo", "odd_telescoping"),
    C_sum("1/(k*(k+1)*(k+2))", "k", "1", "oo", "triple_telescoping"),
    C_sum("3*2^k", "k", "0", "n", "scaled_geometric"),
    C_sum("(2/3)^k", "k", "0", "oo", "geometric_two_thirds"),
    C_sum("(-1/2)^k", "k", "0", "oo", "alternating_geometric"),
    C_sum("1/(k^2+3*k+2)", "k", "0", "oo", "shifted_telescoping"),
    C_sum("1/k^2", "k", "1", "10", "numeric_zeta_partial"),
    C_sum("2^k", "k", "0", "10", "numeric_geometric"),
    C_sum("k^2", "k", "1", "10", "numeric_square_sum"),
    C_sum("c", "k", "a", "b", "symbolic_constant"),
    C_sum("k*(k+1)", "k", "1", "n", "rising_product_sum"),
    C_sum("(2*k+1)^2", "k", "0", "n", "odd_squares"),
    C_sum("4*n*m", "n", "a", "1", "parameterized_arithmetic"),
    C_sum("2*n", "n", "0", "10", "numeric_arithmetic"),
    C_sum("1/(k*(k+2))", "k", "1", "n", "even_offset_telescoping"),
    C_sum("1/(k^2-1)", "k", "2", "oo", "quadratic_telescoping"),
    C_sum("1/(k*(k+1)*(k+2)*(k+3))", "k", "1", "oo", "quadruple_telescoping"),
    C_sum("k^3/2^k", "k", "0", "oo", "cubic_weighted_geometric"),
]

# ---------------------------------------------------------------------------
# Deliberately rejected candidates (special functions / out of scope)
# ---------------------------------------------------------------------------

REJECTED = [
    # diff
    ("diff", "diff", {"expr": "re(x)", "var": "x"}, "real_part_of_symbol"),
    ("diff", "diff", {"expr": "Piecewise((x,x>0),(0,True))", "var": "x"}, "piecewise_derivative"),
    ("diff", "diff", {"expr": "Derivative(x^2,x)", "var": "x"}, "inert_derivative"),
    # series
    ("series", "series", {"expr": "LambertW(x)", "var": "x", "point": "0", "order": 6}, "lambert_w"),
    ("series", "series", {"expr": "besselj(0,x)", "var": "x", "point": "0", "order": 6}, "bessel"),
    ("series", "series", {"expr": "hyper((1,),(2,),x)", "var": "x", "point": "0", "order": 6}, "hypergeometric"),
    ("series", "series", {"expr": "meijerg(((1,),()),((),()),x)", "var": "x", "point": "0", "order": 6}, "meijerg"),
    ("series", "series", {"expr": "gamma(x)", "var": "x", "point": "0", "order": 6}, "gamma"),
    # limit
    ("limit", "limit", {"expr": "floor(x)", "var": "x", "point": "0", "dir": "both"}, "floor"),
    ("limit", "limit", {"expr": "ceiling(x)", "var": "x", "point": "0", "dir": "both"}, "ceiling"),
    ("limit", "limit", {"expr": "besselj(0,x)", "var": "x", "point": "oo", "dir": "both"}, "bessel_at_infinity"),
    ("limit", "limit", {"expr": "erf(x)", "var": "x", "point": "oo", "dir": "both"}, "erf_at_infinity"),
    # integrate
    ("integrate", "integrate", {"expr": "gamma(x)", "var": "x"}, "gamma_antiderivative"),
    ("integrate", "integrate", {"expr": "erf(x)", "var": "x"}, "erf_antiderivative"),
    ("integrate", "integrate", {"expr": "besselj(0,x)", "var": "x"}, "bessel_antiderivative"),
    ("integrate", "integrate", {"expr": "Integral(x^2,x)", "var": "x"}, "inert_integral"),
    ("integrate", "integrate", {"expr": "CRootOf(x^5-x-1,0)", "var": "x"}, "rootof_antiderivative"),
    ("integrate", "integrate", {"expr": "Piecewise((x,x>0),(0,True))", "var": "x"}, "piecewise_integrand"),
    # sum
    ("sum", "sum", {"expr": "Sum(k,(k,1,10))", "var": "k", "lo": "1", "hi": "n"}, "inert_sum"),
    ("sum", "sum", {"expr": "factorial(k)", "var": "k", "lo": "0", "hi": "n"}, "factorial_sum"),
    ("sum", "sum", {"expr": "binomial(n,k)", "var": "k", "lo": "0", "hi": "n"}, "binomial_sum"),
    ("sum", "sum", {"expr": "gamma(k)", "var": "k", "lo": "1", "hi": "n"}, "gamma_sum"),
]


CASES = DIFF_CASES + SERIES_CASES + LIMIT_CASES + INTEGRATE_CASES + SUM_CASES

def _reason(message: str) -> str:
    text = " ".join(str(message).split())
    for prefix in ("expr: ", "polys[0]: "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text[:80]


def build():
    records = []
    skipped = Counter()
    duplicates = []
    seen = {}

    for domain, op, inputs, tier, source in CASES:
        try:
            case = c.Case(domain=domain, source=source, op=op, inputs=inputs, tier=tier)
        except (c.ScopeError, c.CaseError) as exc:
            skipped[_reason(exc)] += 1
            continue
        if case.key in seen:
            duplicates.append((case, seen[case.key]))
            continue
        seen[case.key] = case
        records.append(
            {
                "id": case.id,
                "domain": case.domain,
                "source": case.source,
                "op": case.op,
                "inputs": case.inputs,
                "verify_mode": case.verify_mode,
                "tier": case.tier,
            }
        )

    for domain, op, inputs, note in REJECTED:
        source = _curated(domain, "rejected_" + note)
        try:
            c.Case(domain=domain, source=source, op=op, inputs=inputs)
        except (c.ScopeError, c.CaseError) as exc:
            skipped[_reason(exc)] += 1
            continue
        raise SystemExit(
            "rejected candidate %r (%s) was accepted by the scope filter"
            % (inputs, note)
        )

    records.sort(key=lambda row: (row["domain"], row["op"], row["id"]))
    return records, skipped, duplicates


def main() -> int:
    out = os.path.join(HARNESS, "cases_raw", "calculus.jsonl")
    records, skipped, duplicates = build()
    c.emit_jsonl(out, records)

    per_domain = Counter(row["domain"] for row in records)
    per_op = Counter(row["op"] for row in records)
    total = len(records)

    print("wrote %d cases to %s" % (total, out))
    print("  %-10s %5s" % ("domain", "cases"))
    for domain in ("diff", "series", "limit", "integrate", "sum"):
        print("  %-10s %5d" % (domain, per_domain.get(domain, 0)))
    print("  %-10s %5s" % ("total", total))
    print(
        "  ops: integrate=%d definite_integrate=%d"
        % (per_op.get("integrate", 0), per_op.get("definite_integrate", 0))
    )
    frontier = sum(1 for row in records if row["tier"] == "frontier")
    print("  frontier: %d" % frontier)
    print("skipped candidates: %d" % sum(skipped.values()))
    for reason, count in skipped.most_common():
        print("  %4d x %s" % (count, reason))
    print("duplicates: %d" % len(duplicates))
    for case, original in duplicates:
        print("  duplicate %s of %s" % (case.id, original.id))

    if total < MIN_CASES:
        print("ERROR: %d cases is below the minimum %d" % (total, MIN_CASES))
        return 1
    if total < TARGET_CASES:
        print("NOTE: %d cases is below the target %d (minimum met)" % (total, TARGET_CASES))
    else:
        print("target reached: %d >= %d" % (total, TARGET_CASES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
