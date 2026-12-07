#!/usr/bin/env python3
"""Curator module: assumptions + cross-library stress.

Group ``assumptions_crosslib``.  Domains emitted: ``assumptions``, ``poly``,
``simplify``, ``diff``, ``series``.

Run it to materialise ``cases_raw/assumptions_crosslib.jsonl``:

    python3 cases/assumptions_crosslib.py

Sources and licences
--------------------
* ``sympy:`` — SymPy 1.14.0 tests, BSD-3-Clause.  Expression strings were
  read from the ``~/Code/sympy`` checkout; provenance modules are paths
  relative to the SymPy package root.  Only expression strings and the test
  function name are used; no expected value is copied from the test.
* ``symengine:`` — SymEngine's MIT-licensed Python test modules
  (``symengine/tests/...`` as installed with SymEngine 0.15.0).  Expression
  strings only.
* ``curated:`` — original cases written for this module.

Alkahest is Apache-2.0 but unavailable offline (no extension, ``cudarc``
missing; ``oracle_env.md`` §10), and its test tree was not read.  SimpliPy is
MIT but its raw stress corpus is a prefix token stream (``rootn``/``inv`` are
not Zym built-ins) and its test expressions are float-bearing; no SimpliPy
case is emitted.  FLINT, GiAC, GiNaC, msolve and Symbolica are GPL /
source-available: never opened, black-box oracles only.

Scope filter
------------
Every emitted input passes ``common.Case`` (schema + Zym-scope filter).
Candidates that the scope filter rejects are collected in
``FILTERED_CANDIDATES`` and reported by the printed skipped counter: special
functions, ``Piecewise``, ``RootOf`` and inert ``Integral``/``Sum`` are
outside Zym's algebraic/trig/polynomial/calculus scope.  Decimal literals are
not used in expression strings (inputs are exact integers, rationals or
symbols).

Case design
-----------
* ``assumptions`` cases are ``ask`` cases: (expression, predicate,
  assumptions).  The predicate/assumption vocabulary is the one accepted by
  the frozen schema (13 predicates).  Every case was checked against both
  SymPy's ``ask`` and Zym's ``Context::ask`` (raw route) so the answer is
  determinate for both; ``x*y negative`` under ``positive`` was dropped
  because Zym returns ``Unknown`` where SymPy says ``False``.
* ``poly`` cases stress multi-oracle agreement (SymPy, GiAC, SymEngine,
  GiNaC) on expand/cancel/powsimp/radsimp/sqrtdenest.  Inputs already
  authored by another curator in ``cases_raw/poly.jsonl`` are omitted.
* ``simplify``/``diff``/``series`` cases are genuine transformations, not
  0/1 identities, and include a small frontier slice of hard CAS edge cases
  (parametric cancellation, nested surds, branch-cut logs, x^x, series at
  infinity and fractional powers at 0).
* Probe-bearing modes use variables from x, y, z, a, b, k, n; degrees <= 6
  and coefficients stay small.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import common as c

# SymPy test modules (paths relative to the SymPy package root).
Q = "assumptions/tests/test_query.py"
REF = "assumptions/tests/test_refine.py"
A2 = "assumptions/tests/test_assumptions_2.py"
CTX = "assumptions/tests/test_context.py"
EXP = "core/tests/test_expand.py"
DIFF = "core/tests/test_diff.py"
POLY = "polys/tests/test_polytools.py"
SIMP = "simplify/tests/test_simplify.py"
POWS = "simplify/tests/test_powsimp.py"
RADS = "simplify/tests/test_radsimp.py"
SQRT = "simplify/tests/test_sqrtdenest.py"
SER = "series/tests/test_series.py"

# SymEngine Python test modules (MIT).
SE_ARIT = "symengine/tests/test_arit.py"
SE_SER = "symengine/tests/test_series_expansion.py"

# ---------------------------------------------------------------------------
# ask cases: (expr, predicate, assumptions, tier, note, suite, module, test)
# ---------------------------------------------------------------------------

ASK_CASES = [
    # -- symbol-level closure ------------------------------------------------
    ("x", "integer", ["integer"], "core", "symbol_integer", "sympy", CTX, "test_assuming"),
    ("x", "real", ["positive"], "core", "positive_implies_real", "sympy", Q, "test_positive"),
    ("x", "nonzero", ["positive"], "core", "positive_implies_nonzero", "sympy", Q, "test_nonzero"),
    ("x", "nonnegative", ["positive"], "core", "positive_implies_nonnegative", "sympy", Q, "test_nonnegative"),
    ("x", "nonpositive", ["negative"], "core", "negative_implies_nonpositive", "sympy", Q, "test_nonpositive"),
    ("x", "rational", ["even"], "core", "even_implies_rational", "sympy", Q, "test_rational"),
    ("x", "complex", ["even"], "core", "even_implies_complex", "sympy", Q, "test_complex"),
    ("x", "finite", ["even"], "core", "even_implies_finite", "sympy", Q, "test_bounded"),
    ("x", "even", ["odd"], "core", "odd_is_not_even", "sympy", A2, "test_ask_single_fact"),
    ("x", "odd", ["even"], "core", "even_is_not_odd", "sympy", Q, "test_zero"),
    # -- additive / multiplicative closure ----------------------------------
    ("x+1", "positive", ["positive"], "core", "positive_shift", "sympy", Q, "test_positive"),
    ("x-1", "negative", ["negative"], "core", "negative_shift", "sympy", Q, "test_negative"),
    ("x+y", "nonzero", ["positive"], "core", "positive_sum_nonzero", "sympy", Q, "test_nonzero"),
    ("2*x", "nonzero", ["positive"], "core", "scaled_positive_nonzero", "sympy", Q, "test_nonzero"),
    ("x*y", "nonzero", ["nonzero"], "core", "nonzero_product", "sympy", Q, "test_nonzero"),
    ("x*y", "positive", ["negative"], "core", "negative_times_negative", "sympy", Q, "test_positive"),
    ("x*y", "real", ["real"], "core", "real_product", "sympy", Q, "test_real_basic"),
    ("x+y", "real", ["real"], "core", "real_sum", "sympy", Q, "test_real_basic"),
    ("x+y", "complex", ["real"], "core", "real_sum_complex", "sympy", Q, "test_complex"),
    ("x*y", "finite", ["real"], "core", "real_product_finite", "sympy", Q, "test_bounded"),
    ("x+y", "integer", ["integer"], "core", "integer_sum", "sympy", Q, "test_integer"),
    ("x+y", "rational", ["rational"], "core", "rational_sum", "sympy", Q, "test_rational"),
    ("x+y", "nonnegative", ["nonnegative"], "core", "nonnegative_sum", "sympy", Q, "test_nonnegative"),
    ("x*y", "nonnegative", ["nonpositive"], "core", "product_of_nonpositives", "sympy", Q, "test_nonnegative"),
    ("-x", "negative", ["positive"], "core", "negation_flips_sign", "sympy", Q, "test_negative"),
    ("-x", "positive", ["negative"], "core", "negation_of_negative", "sympy", Q, "test_positive"),
    # -- parity --------------------------------------------------------------
    ("x*y", "even", ["even"], "core", "even_times_even", "sympy", Q, "test_even_query"),
    ("x*y", "even", ["odd"], "core", "odd_times_odd_is_even_false", "sympy", Q, "test_even_query"),
    ("x*y", "odd", ["odd"], "core", "odd_times_odd", "sympy", Q, "test_odd_query"),
    ("x+y", "even", ["odd"], "core", "odd_plus_odd", "sympy", Q, "test_even_query"),
    ("x+y", "odd", ["even"], "core", "even_plus_even_is_odd_false", "sympy", Q, "test_odd_query"),
    ("x-y", "even", ["odd"], "core", "odd_minus_odd", "sympy", Q, "test_even_query"),
    ("x-y", "odd", ["odd"], "core", "odd_minus_odd_is_odd_false", "sympy", Q, "test_odd_query"),
    ("-x", "odd", ["odd"], "core", "negated_odd_stays_odd", "sympy", Q, "test_odd_query"),
    ("-x", "even", ["odd"], "core", "negated_odd_is_even_false", "sympy", Q, "test_even_query"),
    ("x+1", "even", ["odd"], "core", "odd_plus_one_even", "sympy", Q, "test_even_query"),
    ("x+1", "even", ["even"], "core", "even_plus_one_even_false", "sympy", Q, "test_even_query"),
    ("x+2", "even", ["even"], "core", "even_plus_two_even", "sympy", Q, "test_even_query"),
    ("7-x", "even", ["odd"], "core", "constant_minus_odd", "sympy", Q, "test_even_query"),
    ("3-x", "odd", ["odd"], "core", "odd_minus_odd_three", "sympy", Q, "test_odd_query"),
    ("3+x", "odd", ["even"], "core", "odd_plus_even", "sympy", Q, "test_odd_query"),
    ("2*x", "even", ["integer"], "core", "twice_integer_even", "sympy", Q, "test_even_query"),
    ("2*x", "even", ["odd"], "core", "twice_odd_even", "sympy", Q, "test_even_query"),
    ("3*x", "even", ["even"], "core", "three_times_even", "sympy", Q, "test_even_query"),
    ("3*x", "even", ["odd"], "core", "three_times_odd_even_false", "sympy", Q, "test_even_query"),
    ("2*x+1", "odd", ["integer"], "core", "twice_integer_plus_one_odd", "sympy", Q, "test_odd_query"),
    ("2*x+1", "even", ["integer"], "core", "twice_integer_plus_one_even_false", "sympy", Q, "test_even_query"),
    ("2*x", "rational", ["odd"], "core", "twice_odd_rational", "sympy", Q, "test_rational"),
    ("2*x", "negative", ["negative"], "core", "positive_scale_negative", "sympy", Q, "test_negative"),
    ("x/2", "integer", ["odd"], "core", "half_odd_integer_false", "sympy", Q, "test_integer"),
    # -- rational functions --------------------------------------------------
    ("1/x", "rational", ["integer", "nonzero"], "core", "reciprocal_of_integer", "sympy", Q, "test_rational"),
    ("x/y", "rational", ["rational", "nonzero"], "core", "rational_ratio", "sympy", Q, "test_rational"),
    ("1/x", "positive", ["positive"], "core", "reciprocal_positive", "sympy", Q, "test_positive"),
    ("1/x", "negative", ["negative"], "core", "reciprocal_negative", "sympy", Q, "test_negative"),
    # -- powers --------------------------------------------------------------
    ("x^2", "nonnegative", ["real"], "core", "real_square_nonnegative", "sympy", Q, "test_nonnegative"),
    ("x^2", "positive", ["nonzero", "real"], "core", "nonzero_real_square_positive", "sympy", Q, "test_positive"),
    ("x^2", "even", ["even"], "core", "even_square_even", "sympy", Q, "test_even_query"),
    ("x^2", "integer", ["integer"], "core", "integer_square_integer", "sympy", Q, "test_integer"),
    ("x^2", "real", ["real"], "core", "real_square_real", "sympy", Q, "test_real_basic"),
    ("x^3", "odd", ["odd"], "core", "odd_cube_odd", "sympy", Q, "test_odd_query"),
    ("x^3", "negative", ["negative"], "core", "negative_cube_negative", "sympy", Q, "test_negative"),
    ("x^2+1", "positive", ["real"], "core", "square_plus_one_positive", "sympy", Q, "test_positive"),
    ("(x+1)^2", "nonnegative", ["real"], "core", "shifted_square_nonnegative", "sympy", Q, "test_nonnegative"),
    ("2^x", "integer", ["integer", "nonnegative"], "core", "two_to_nonnegative_integer", "sympy", Q, "test_integer"),
    ("2^x", "positive", ["real"], "core", "two_to_real_positive", "sympy", Q, "test_positive"),
    ("2^x", "rational", ["integer"], "core", "two_to_integer_rational", "sympy", Q, "test_rational"),
    ("(-1)^x", "negative", ["odd"], "core", "minus_one_to_odd", "sympy", REF, "test_pow1"),
    ("(-1)^x", "positive", ["even"], "core", "minus_one_to_even", "sympy", REF, "test_pow1"),
    ("(-1)^(x+y)", "nonzero", ["integer"], "frontier", "minus_one_to_integer_sum_nonzero", "sympy", REF, "test_pow1"),
    # -- elementary functions -------------------------------------------------
    ("exp(x)", "positive", ["real"], "core", "exp_positive", "sympy", Q, "test_positive"),
    ("exp(x)", "nonzero", ["real"], "core", "exp_nonzero", "sympy", Q, "test_nonzero"),
    ("exp(x)", "real", ["real"], "core", "exp_real", "sympy", Q, "test_real_basic"),
    ("log(x)", "real", ["positive"], "core", "log_positive_real", "sympy", Q, "test_real_functions"),
    ("sqrt(x)", "nonnegative", ["positive"], "core", "sqrt_positive_nonnegative", "sympy", Q, "test_nonnegative"),
    ("sqrt(x)", "real", ["nonnegative"], "core", "sqrt_nonnegative_real", "sympy", Q, "test_real_basic"),
    ("sqrt(x^2)", "nonnegative", ["real"], "core", "sqrt_square_nonnegative", "sympy", REF, "test_pow1"),
    ("sqrt(1/x)", "real", ["positive"], "frontier", "sqrt_reciprocal_real", "sympy", REF, "test_pow1"),
    ("(x^3)^(1/3)", "positive", ["positive"], "frontier", "cube_root_of_cube_positive", "sympy", REF, "test_pow1"),
    ("abs(x)", "positive", ["positive"], "core", "abs_positive", "sympy", REF, "test_Abs"),
    ("abs(x)", "real", ["real"], "core", "abs_real", "sympy", REF, "test_Abs"),
    ("sin(x)", "real", ["real"], "core", "sin_real", "sympy", Q, "test_real_functions"),
    ("cosh(x)", "positive", ["real"], "core", "cosh_positive", "sympy", Q, "test_positive"),
    ("atan(x)", "real", ["real"], "core", "atan_real", "sympy", Q, "test_real_functions"),
    ("pi", "rational", [], "core", "pi_not_rational", "sympy", Q, "test_pi"),
    ("x*y", "complex", ["real"], "core", "real_product_complex", "sympy", Q, "test_complex"),
    ("x^3", "even", ["even"], "core", "even_cube_even", "sympy", Q, "test_even_query"),
    ("(-1)^(x+y)", "real", ["integer"], "core", "minus_one_to_integer_sum_real", "sympy", REF, "test_pow1"),
    ("sqrt(x)", "complex", ["positive"], "core", "sqrt_positive_complex", "sympy", Q, "test_complex"),
]

# ---------------------------------------------------------------------------
# transformation cases:
# (domain, op, inputs, tier, note, suite, module, test)
# ---------------------------------------------------------------------------

CASES = [
    # ---------------- poly / expand ----------------------------------------
    ("poly", "expand", {"expr": "(x+y)^(-2)"}, "core", "negative_power_binomial", "sympy", EXP, "test_expand_negative_integer_powers"),
    ("poly", "expand", {"expr": "((x+y)^(1/2))^3"}, "core", "radical_power_expand", "sympy", EXP, "test_expand_radicals"),
    ("poly", "expand", {"expr": "((x+y)^(1/2))^5"}, "core", "radical_power_fifth", "sympy", EXP, "test_expand_radicals"),
    ("poly", "expand", {"expr": "((x+y)^(1/3))^4"}, "core", "cube_root_power_expand", "sympy", EXP, "test_expand_radicals"),
    ("poly", "expand", {"expr": "2^(a+b)"}, "core", "power_exp_split", "sympy", EXP, "test_power_expand"),
    ("poly", "expand", {"expr": "(a+b)*(a+c)*(b+c)"}, "core", "symmetric_cubic", "sympy", EXP, "test_expand_arit"),
    ("poly", "expand", {"expr": "(5+a+c)*(a+b+c)"}, "core", "integer_plus_sum", "sympy", EXP, "test_expand_arit"),
    ("poly", "expand", {"expr": "x*(x+(y+1)^2)"}, "core", "nested_square_base", "sympy", EXP, "test_expand_arit"),
    ("poly", "expand", {"expr": "(2*y)^z"}, "core", "power_base_split", "sympy", EXP, "test_expand_arit"),
    ("poly", "expand", {"expr": "(1+2*(1+a))^2"}, "core", "nested_integer_power", "sympy", EXP, "test_power_expand"),
    ("poly", "expand", {"expr": "(2*x/3+y/4)^2"}, "core", "rational_binomial_square", "symengine", SE_ARIT, "test_expand1"),
    ("poly", "expand", {"expr": "(1/(y*z)-y*z)*y*z"}, "core", "rational_times_product", "symengine", SE_ARIT, "test_expand2"),
    ("poly", "expand", {"expr": "(1/(x*y)-x*y+2)*(1+x*y)"}, "core", "rational_times_binomial", "symengine", SE_ARIT, "test_expand3"),
    ("poly", "expand", {"expr": "(x+y+z)^3"}, "core", "trivariate_cube", "curated", "cases/assumptions_crosslib.py", "trivariate_cube"),
    # ---------------- poly / cancel ----------------------------------------
    ("poly", "cancel", {"expr": "(a^3-b^3)/(a^2-b^2)"}, "frontier", "parametric_cubic_cancel", "curated", "cases/assumptions_crosslib.py", "parametric_cubic_cancel"),
    ("poly", "cancel", {"expr": "(x^6-1)/(x^4-1)"}, "core", "high_degree_cancel", "curated", "cases/assumptions_crosslib.py", "high_degree_cancel"),
    # ---------------- poly / powsimp ---------------------------------------
    ("poly", "powsimp", {"expr": "exp(x)*exp(y)*2^x*2^y"}, "core", "mixed_exp_base_combine", "sympy", POWS, "test_powsimp"),
    ("poly", "powsimp", {"expr": "4^(x/2)*2^x"}, "core", "base_two_unification", "sympy", POWS, "test_powsimp"),
    ("poly", "powsimp", {"expr": "x^2*y^3*(x*y^2)^(3/2)"}, "frontier", "fractional_exponent_combine", "sympy", POWS, "test_powsimp"),
    ("poly", "powsimp", {"expr": "(-x+y)/sqrt(x-y)"}, "core", "negated_base_sqrt", "sympy", POWS, "test_powsimp_negated_base"),
    # ---------------- poly / radsimp ---------------------------------------
    ("poly", "radsimp", {"expr": "(y^2-x)/(y-sqrt(x))"}, "core", "symbolic_surd_cancel", "sympy", RADS, "test_radsimp"),
    ("poly", "radsimp", {"expr": "1/(1-I+a*I)"}, "frontier", "complex_surd_denominator", "sympy", RADS, "test_radsimp"),
    ("poly", "radsimp", {"expr": "cos(1/(1+sqrt(2)))"}, "core", "radsimp_inside_function", "sympy", RADS, "test_radsimp"),
    ("poly", "radsimp", {"expr": "1/(sqrt(2)*a+sqrt(2)*b+sqrt(2)*c+sqrt(2)*d)"}, "core", "four_symbol_common_surd", "sympy", RADS, "test_radsimp"),
    # ---------------- poly / sqrtdenest ------------------------------------
    ("poly", "sqrtdenest", {"expr": "sqrt(3+2*sqrt(3))"}, "core", "nested_surd_three", "sympy", SQRT, "test_sqrtdenest"),
    ("poly", "sqrtdenest", {"expr": "sqrt(5*sqrt(3)+6*sqrt(2))"}, "frontier", "fourth_root_denest", "sympy", SQRT, "test_sqrtdenest2"),
    ("poly", "sqrtdenest", {"expr": "sqrt(4*sqrt(15)+8*sqrt(5)+12*sqrt(3)+24)"}, "frontier", "four_term_denest", "sympy", SQRT, "test_sqrtdenest_rec"),
    ("poly", "sqrtdenest", {"expr": "sqrt(13-2*sqrt(10)+2*sqrt(2)*sqrt(-2*sqrt(10)+11))"}, "frontier", "triple_nested_surd_denest", "sympy", SQRT, "test_sqrtdenest3"),
    # ---------------- simplify ---------------------------------------------
    ("simplify", "simplify", {"expr": "1/x+1/y"}, "core", "reciprocal_sum", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "(-4*x*y^2-2*y^3-2*x^2*y)/(x+y)^2"}, "core", "cubic_over_square", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "-x-y-(x+y)^(-1)*y^2+(x+y)^(-1)*x^2"}, "core", "difference_over_sum", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "(x+x*y)/x"}, "core", "factor_common_x", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "(2*(1/n-cos(n*pi)/n))/pi"}, "core", "cosine_parity_ratio", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "-x+y/(z+t)+z*x/(z+t)+z*a/(z+t)+t*x/(z+t)"}, "core", "common_denominator_four_terms", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "log(2)+log(3)"}, "core", "log_sum", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "log(2*x)-log(2)"}, "frontier", "log_quotient_branch", "sympy", SIMP, "test_simplify_expr"),
    ("simplify", "simplify", {"expr": "2^(2+x)/4"}, "core", "power_of_two_ratio", "sympy", SIMP, "test_simplify_other"),
    ("simplify", "simplify", {"expr": "(x+y)^2/(-4*x*y^2-2*y^3-2*x^2*y)"}, "core", "square_over_cubic", "sympy", SIMP, "test_simplify_fail1"),
    ("simplify", "simplify", {"expr": "exp(-1/2)+exp(-3/2)"}, "core", "exponential_sum", "sympy", SIMP, "test_simplify_issue_1308"),
    ("simplify", "simplify", {"expr": "x*y^2*sin(x)+x*sin(x)*sin(y)"}, "core", "trig_common_factor", "sympy", SIMP, "test_separatevars"),
    ("simplify", "simplify", {"expr": "x*exp(x+y)+x*exp(x)"}, "core", "exp_common_factor", "sympy", SIMP, "test_separatevars"),
    ("simplify", "simplify", {"expr": "2*n*x*z+2*x*y*z"}, "core", "two_term_gcd", "sympy", SIMP, "test_separatevars"),
    ("simplify", "simplify", {"expr": "pi*x*z+pi*x*y*z"}, "core", "pi_common_factor", "sympy", SIMP, "test_separatevars"),
    ("simplify", "simplify", {"expr": "(x+1)/(x+sin(x)^2+cos(x)^2)"}, "frontier", "trig_identity_denominator", "sympy", SIMP, "test_simplify_measure"),
    ("simplify", "simplify", {"expr": "a/x+1/(x+1)"}, "core", "parametric_reciprocal_sum", "curated", "cases/assumptions_crosslib.py", "parametric_reciprocal_sum"),
    ("simplify", "simplify", {"expr": "1/(x^2-1)+1/(x+1)"}, "core", "partial_reciprocal_sum", "curated", "cases/assumptions_crosslib.py", "partial_reciprocal_sum"),
    ("simplify", "simplify", {"expr": "(a+b)^2/(a^2-b^2)"}, "core", "parametric_square_ratio", "curated", "cases/assumptions_crosslib.py", "parametric_square_ratio"),
    ("simplify", "simplify", {"expr": "(x^2-y^2)/(x^2+2*x*y+y^2)"}, "core", "difference_over_square_sum", "curated", "cases/assumptions_crosslib.py", "difference_over_square_sum"),
    ("simplify", "simplify", {"expr": "(x^6-1)/(x^2-1)"}, "core", "cyclotomic_ratio", "curated", "cases/assumptions_crosslib.py", "cyclotomic_ratio"),
    ("simplify", "simplify", {"expr": "1/(sqrt(2)-1)"}, "core", "reciprocal_surd", "curated", "cases/assumptions_crosslib.py", "reciprocal_surd"),
    ("simplify", "simplify", {"expr": "(x^4-1)/(x^3-x)"}, "core", "quartic_over_odd_cubic", "curated", "cases/assumptions_crosslib.py", "quartic_over_odd_cubic"),
    ("simplify", "simplify", {"expr": "(1/x-1/y)/(1/x+1/y)"}, "core", "reciprocal_difference_ratio", "curated", "cases/assumptions_crosslib.py", "reciprocal_difference_ratio"),
    ("simplify", "simplify", {"expr": "sin(x)*cos(x)/(sin(x)^2+cos(x)^2)"}, "core", "pythagorean_ratio", "curated", "cases/assumptions_crosslib.py", "pythagorean_ratio"),
    ("simplify", "simplify", {"expr": "(1-tan(x)^2)/(1+tan(x)^2)"}, "core", "tan_double_angle", "curated", "cases/assumptions_crosslib.py", "tan_double_angle"),
    # ---------------- diff --------------------------------------------------
    ("diff", "diff", {"expr": "sqrt(1+sqrt(x))", "var": "x"}, "core", "nested_radical_chain", "curated", "cases/assumptions_crosslib.py", "nested_radical_chain"),
    ("diff", "diff", {"expr": "log(x+sqrt(x^2+1))", "var": "x"}, "frontier", "asinh_log_form", "curated", "cases/assumptions_crosslib.py", "asinh_log_form"),
    ("diff", "diff", {"expr": "x^a", "var": "x"}, "core", "symbolic_power", "curated", "cases/assumptions_crosslib.py", "symbolic_power"),
    ("diff", "diff", {"expr": "exp(x)*atan(x)", "var": "x"}, "core", "exp_atan_product", "curated", "cases/assumptions_crosslib.py", "exp_atan_product"),
    ("diff", "diff", {"expr": "sqrt(x)*log(x)", "var": "x"}, "core", "sqrt_log_product", "curated", "cases/assumptions_crosslib.py", "sqrt_log_product"),
    ("diff", "diff", {"expr": "sinh(x)*cosh(x)", "var": "x"}, "core", "hyperbolic_product", "curated", "cases/assumptions_crosslib.py", "hyperbolic_product"),
    ("diff", "diff", {"expr": "x*sin(x^2)", "var": "x"}, "core", "x_times_sine_square", "curated", "cases/assumptions_crosslib.py", "x_times_sine_square"),
    ("diff", "diff", {"expr": "exp(sqrt(x))", "var": "x"}, "core", "exp_of_sqrt", "curated", "cases/assumptions_crosslib.py", "exp_of_sqrt"),
    ("diff", "diff", {"expr": "x/(x^2+1)", "var": "x"}, "core", "x_over_quadratic", "curated", "cases/assumptions_crosslib.py", "x_over_quadratic"),
    # ---------------- series ------------------------------------------------
    ("series", "series", {"expr": "exp(x)", "var": "x", "point": "0", "order": 5}, "core", "exponential_series", "sympy", SER, "test_exp"),
    ("series", "series", {"expr": "1/(1-x-x^2)", "var": "x", "point": "0", "order": 7}, "core", "fibonacci_generating", "curated", "cases/assumptions_crosslib.py", "fibonacci_generating"),
    ("series", "series", {"expr": "log(1+x)", "var": "x", "point": "0", "order": 6}, "core", "logarithm_series", "curated", "cases/assumptions_crosslib.py", "logarithm_series"),
    ("series", "series", {"expr": "atan(x)", "var": "x", "point": "0", "order": 7}, "core", "arctangent_series", "curated", "cases/assumptions_crosslib.py", "arctangent_series"),
    ("series", "series", {"expr": "tan(x)", "var": "x", "point": "0", "order": 7}, "core", "tangent_series", "curated", "cases/assumptions_crosslib.py", "tangent_series"),
    ("series", "series", {"expr": "sin(1+x)", "var": "x", "point": "0", "order": 7}, "core", "shifted_sine", "symengine", SE_SER, "test_series_expansion"),
    ("series", "series", {"expr": "sin(x)*cos(x)", "var": "x", "point": "0", "order": 9}, "core", "product_to_double_angle", "symengine", SE_SER, "test_series_expansion"),
    ("series", "series", {"expr": "1/sqrt(4-x)", "var": "x", "point": "0", "order": 8}, "core", "binomial_inverse_sqrt", "symengine", SE_SER, "test_series_expansion"),
    ("series", "series", {"expr": "(1/x)^(2/3)", "var": "x", "point": "0", "order": 4}, "core", "fractional_power_at_zero", "curated", "cases/assumptions_crosslib.py", "fractional_power_at_zero"),
    ("series", "series", {"expr": "(1-x)^(-1/2)", "var": "x", "point": "0", "order": 5}, "core", "binomial_negative_half", "curated", "cases/assumptions_crosslib.py", "binomial_negative_half"),
    ("series", "series", {"expr": "sqrt(2+x)", "var": "x", "point": "0", "order": 5}, "core", "shifted_sqrt_series", "curated", "cases/assumptions_crosslib.py", "shifted_sqrt_series"),
    ("series", "series", {"expr": "log(2+x)", "var": "x", "point": "0", "order": 5}, "core", "shifted_log_series", "curated", "cases/assumptions_crosslib.py", "shifted_log_series"),
    ("series", "series", {"expr": "cos(x)^2", "var": "x", "point": "0", "order": 8}, "core", "cosine_squared_series", "curated", "cases/assumptions_crosslib.py", "cosine_squared_series"),
    ("series", "series", {"expr": "x/sin(x)", "var": "x", "point": "0", "order": 6}, "core", "x_over_sine_series", "curated", "cases/assumptions_crosslib.py", "x_over_sine_series"),
    ("series", "series", {"expr": "1/(1+x+x^2)", "var": "x", "point": "0", "order": 8}, "core", "cubic_roots_unity_denominator", "curated", "cases/assumptions_crosslib.py", "cubic_roots_unity_denominator"),
]

# ---------------------------------------------------------------------------
# Candidates rejected by the Zym-scope filter (printed counted, never emitted)
# ---------------------------------------------------------------------------

FILTERED_CANDIDATES = [
    # (category, expression in SymPy/Zym-ish syntax, provenance note)
    ("special_function", "gamma(x)", "sympy:simplify/tests/test_simplify.py#test_simplify_expr"),
    ("special_function", "hyper([], [], x)", "sympy:simplify/tests/test_simplify.py#test_simplify_expr"),
    ("special_function", "besselj(0, x)", "sympy:simplify/tests/test_simplify.py#test_besselsimp"),
    ("special_function", "meijerg([], [], [1/2], [0], x)", "curated:scope-filter probe"),
    ("piecewise", "Piecewise((x, x > 0), (0, True))", "sympy:simplify/tests/test_simplify.py#test_Piecewise"),
    ("rootof", "RootOf(x^5 - x - 1, 0)", "curated:scope-filter probe"),
    ("inert_integral", "integral(exp(x^2), x)", "curated:scope-filter probe"),
    ("inert_sum", "Sum(1/k^2, (k, 1, oo))", "curated:scope-filter probe"),
]

# Sources that are permissively licensed but not used here, with the reason.
UNAVAILABLE_SOURCES = [
    ("alkahest", "Apache-2.0 but unavailable offline (cudarc missing); test tree not read"),
    ("simplipy", "MIT but the stress corpus is a prefix token stream (rootn/inv are not Zym built-ins) and its test expressions are float-bearing; no case emitted"),
    ("flint", "GPL-3.0: black-box oracle only, never opened"),
    ("giac", "GPL-3.0+: black-box oracle only, never opened"),
    ("ginacsympy", "GiNaC GPL family: black-box oracle only, never opened"),
    ("msolve", "GPL-2.0: black-box oracle only, never opened"),
    ("symbolica", "Source-Available License 1.0: unavailable for a CAS benchmark, never opened"),
]


def build():
    cases = []
    for expr, predicate, assumptions, tier, note, suite, module, test in ASK_CASES:
        cases.append(
            c.Case(
                domain="assumptions",
                source=c.prov(suite, module, test),
                op="ask",
                inputs={"expr": expr, "predicate": predicate, "assumptions": list(assumptions)},
                tier=tier,
            )
        )
    for domain, op, inputs, tier, note, suite, module, test in CASES:
        cases.append(
            c.Case(
                domain=domain,
                source=c.prov(suite, module, test),
                op=op,
                inputs=inputs,
                tier=tier,
            )
        )
    return cases


def _filter_report():
    """Verify every filtered candidate really is out of scope, return counts."""
    counts = {}
    failures = []
    for category, expr, source in FILTERED_CANDIDATES:
        problems = c.scope_violations(expr)
        if not problems:
            failures.append((category, expr, source))
        counts[category] = counts.get(category, 0) + 1
    return counts, failures


def main() -> int:
    cases = build()
    unique, duplicates = c.dedupe_cases(cases)
    out = os.path.join(HARNESS, "cases_raw", "assumptions_crosslib.jsonl")
    records = []
    for case in unique:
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
    c.emit_jsonl(out, records)

    per_domain = {}
    per_tier = {"core": 0, "frontier": 0}
    per_op = {}
    for case in unique:
        per_domain[case.domain] = per_domain.get(case.domain, 0) + 1
        per_tier[case.tier] += 1
        per_op[case.op] = per_op.get(case.op, 0) + 1

    filtered, failures = _filter_report()
    print("wrote %d cases to %s" % (len(unique), out))
    print("per-domain counts:")
    for domain in ("assumptions", "poly", "simplify", "diff", "series"):
        print("  %-12s %3d" % (domain, per_domain.get(domain, 0)))
    print("  %-12s %3d" % ("total", len(unique)))
    print("per-op counts: %s" % ", ".join("%s=%d" % (op, per_op[op]) for op in sorted(per_op)))
    print("tiers: core=%d frontier=%d" % (per_tier["core"], per_tier["frontier"]))
    print(
        "skipped (scope filter): %d  %s"
        % (sum(filtered.values()), ", ".join("%s=%d" % (k, filtered[k]) for k in sorted(filtered)))
    )
    if duplicates:
        print("duplicates collapsed inside this module: %d" % len(duplicates))
        for duplicate, original in duplicates:
            print("  %s duplicates %s" % (duplicate.id, original.id))
    if failures:
        for category, expr, source in failures:
            print("ERROR: filtered candidate passed the scope filter: %r (%s)" % (expr, source))
        return 1
    print("not used (licence/offline): %s" % "; ".join("%s (%s)" % item for item in UNAVAILABLE_SOURCES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
