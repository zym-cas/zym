#!/usr/bin/env python3
"""Curator module: simplification and trigonometry (simplify + trig groups).

Emits ``cases_raw/simplify.jsonl``:

    python3 cases/simplify.py

Sources
-------
* Expression strings imported from SymPy 1.14.0 (BSD-3-Clause) test modules,
  with the module/test provenance preserved:
  ``simplify/tests/test_simplify.py``, ``test_trigsimp.py``, ``test_fu.py``,
  ``test_powsimp.py``, ``test_radsimp.py``, ``test_ratsimp.py``.
* Hand-written cases use ``curated:cases/simplify.py#<slug>`` provenance.

Scope
-----
Every emitted expression is Zym infix and passes ``common.scope_violations``.
Source constructs outside the Zym scope (special functions, Piecewise, RootOf,
inert Integral/Sum, matrices inside scalar expressions, relations, and function
names the Zym registry does not provide) are not emitted; the module prints a
skipped counter for the representative constructs it deliberately rejected.

Domains
-------
``simplify`` (op ``simplify``) and ``trig`` (ops ``trigsimp``, ``fu``).  All three
ops map to ``equiv_with_probes`` in ``common.OP_TO_VERIFY``; the exact and
multiset verify modes belong to other groups' ops and are not representable here.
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

S = "simplify/tests/test_simplify.py"
P = "simplify/tests/test_powsimp.py"
R = "simplify/tests/test_radsimp.py"
RT = "simplify/tests/test_ratsimp.py"
TS = "simplify/tests/test_trigsimp.py"
FU = "simplify/tests/test_fu.py"

# (domain, op, expr, tier, module, test) for imported SymPy expression strings.
SYMPY_CASES = [
    ("simplify", "simplify", "(x + 2*y)*(2*x + 2)", "core", S, "test_issue_6811"),
    ("simplify", "simplify", "1/(1 + 1/x)", "core", RT, "test_ratsimp"),
    ("simplify", "simplify", "sin(x)^2 + cos(x)^2", "core", S, "test_simplify_other"),
    ("simplify", "simplify", "cos(x) + I*sin(x)", "core", S, "test_issue_6920"),
    ("simplify", "simplify", "cos(x) - I*sin(x)", "core", S, "test_issue_6920"),
    ("simplify", "simplify", "cosh(x) - sinh(x)", "core", S, "test_issue_6920"),
    ("simplify", "simplify", "cosh(x) + sinh(x)", "core", S, "test_issue_6920"),
    ("simplify", "simplify", "exp(x) + exp(-x)", "core", TS, "test_exptrigsimp"),
    ("simplify", "simplify", "exp(x) - exp(-x)", "core", TS, "test_exptrigsimp"),
    ("simplify", "simplify", "(2*exp(x) - 2*exp(-x))/(exp(x) + exp(-x))", "core", TS, "test_exptrigsimp"),
    ("simplify", "simplify", "(2*exp(2*x) - 2)/(exp(2*x) + 1)", "core", TS, "test_exptrigsimp"),
    ("simplify", "simplify", "2*sin(x)^2 + 2*cos(x)^2", "core", TS, "test_trigsimp1"),
    ("simplify", "simplify", "log(2*sin(x)^2 + 2*cos(x)^2)", "core", TS, "test_trigsimp1"),
    ("simplify", "simplify", "sin(x + y) + sin(x - y)", "core", TS, "test_trigsimp1"),
    ("simplify", "simplify", "cos(x + y) + cos(x - y)", "core", TS, "test_trigsimp1"),
    ("simplify", "simplify", "sinh(x)^2 + cosh(x)^2", "core", FU, "test_hyper_as_trig"),
    ("simplify", "simplify", "exp(x*(1 - I)) + exp(x*(1 + I)) - 2*exp(x)*cos(x)", "frontier", TS, "test_trigsimp_add_split"),
    ("simplify", "simplify", "exp(x*(1 - I)) - exp(x*(1 + I)) + 2*I*exp(x)*sin(x)", "frontier", TS, "test_trigsimp_add_split"),
    ("simplify", "simplify", "4^x*2^(-x)*2^(-x)", "core", P, "test_powsimp"),
    ("simplify", "simplify", "exp(x)*exp(y)", "core", P, "test_powsimp"),
    ("simplify", "simplify", "exp(x)*exp(y)*2^x*2^y", "core", P, "test_powsimp"),
    ("simplify", "simplify", "x^2*x^y", "core", P, "test_powsimp"),
    ("simplify", "simplify", "16*2^a*8^b", "core", P, "test_issue_6440"),
    ("simplify", "simplify", "3^x*(2/3)", "core", P, "test_issue_15709"),
    ("simplify", "simplify", "sqrt(2 + sqrt(3))*sqrt(2 - sqrt(3)) + 1", "frontier", P, "test_issue_6367"),
    ("simplify", "simplify", "1/(1 + sqrt(2))", "core", R, "test_radsimp"),
    ("simplify", "simplify", "cos(1/(1 + sqrt(2)))", "core", R, "test_radsimp"),
    ("simplify", "simplify", "1/(sqrt(5)/2 + 1/2 - (sqrt(5)/2 + 1/2)^2)", "frontier", R, "test_radsimp"),
    ("trig", "trigsimp", "1 - sin(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1 - cos(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1 + tan(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1/cos(x)^2 - 1", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1/cos(x)^2 - tan(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1 + cot(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1/sin(x)^2 - 1", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "1/sin(x)^2 - cot(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "5*cos(x/2)^2 + 2*sin(x/2)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "2*tan(x)*cos(x)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "cot(x)^3*sin(x)^3", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "y*tan(x)^2/sin(x)^2", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "cot(x)/cos(x)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "sin(x + y) - sin(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "cos(x + y) - cos(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "sinh(x + y) + sinh(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "sinh(x + y) - sinh(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "cosh(x + y) + cosh(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "cosh(x + y) - cosh(x - y)", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "tan(x + y) - tan(x)/(1 - tan(x)*tan(y))", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "tanh(x + y) - tanh(x)/(1 + tanh(x)*tanh(y))", "core", TS, "test_trigsimp1"),
    ("trig", "trigsimp", "sin(x)^2/cos(x)^2", "core", TS, "test_trigsimp3"),
    ("trig", "trigsimp", "sin(x)^3/cos(x)^3", "core", TS, "test_trigsimp3"),
    ("trig", "trigsimp", "sin(x)^10/cos(x)^10", "core", TS, "test_trigsimp3"),
    ("trig", "trigsimp", "cos(x)^2/sin(x)^2", "core", TS, "test_trigsimp3"),
    ("trig", "trigsimp", "cos(x)^10/sin(x)^10", "core", TS, "test_trigsimp3"),
    ("trig", "trigsimp", "-4*sin(x)^4 + 4*cos(x)^4 - 8*cos(x)^2", "core", TS, "test_issue_4661"),
    ("trig", "trigsimp", "-2*cos(x)^2 + cos(x)^4 - sin(x)^4", "core", TS, "test_issue_4661"),
    ("trig", "trigsimp", "(-sin(x)^3/4)*cos(x) + (cos(x)^3/4)*sin(x) - sin(2*x)*cos(2*x)/8", "core", TS, "test_issue_4661"),
    ("trig", "trigsimp", "sin(a)^2*sin(b)^2 + cos(a)^2*cos(b)^2*tan(a)^2 + cos(a)^2", "core", TS, "test_issue_4494"),
    ("trig", "trigsimp", "cos(x)^2 + cos(y)^2*sin(x)^2 + sin(y)^2*sin(x)^2", "core", TS, "test_issue_4280"),
    ("trig", "trigsimp", "a^2*sin(x)^2 + a^2*cos(y)^2*cos(x)^2 + a^2*cos(x)^2*sin(y)^2", "core", TS, "test_issue_4280"),
    ("trig", "trigsimp", "a^2*cos(y)^2*sin(x)^2 + a^2*sin(y)^2*sin(x)^2", "core", TS, "test_issue_4280"),
    ("trig", "trigsimp", "cos(x)^2*sin(y)^2 + cos(x)^2*cos(y)^2 + sin(x)^2", "core", TS, "test_trigsimp2"),
    ("trig", "trigsimp", "sin(x)^3 + cos(x)^2*sin(x)", "core", TS, "test_trigsimp_issues"),
    ("trig", "trigsimp", "cos(x)^2/sin(x)^2*cos(y)^2/sin(y)^2", "frontier", TS, "test_trigsimp_issues"),
    ("trig", "trigsimp", "cos(x)/sin(x)*cos(x + y)/sin(x + y)", "frontier", TS, "test_trigsimp_issues"),
    ("trig", "trigsimp", "cos(2)*(cos(3) + 1)^2*(cos(3) - 1)^2", "core", TS, "test_trigsimp_issues"),
    ("trig", "trigsimp", "-sin(x)^4 - 2*sin(x)^2*cos(x)^2 - cos(x)^4", "core", TS, "test_trigsimp_issues"),
    ("trig", "trigsimp", "x*cos(x)*tan(x)", "core", TS, "test_trigsimp_issue_2515"),
    ("trig", "trigsimp", "-sin(x) + cos(x)*tan(x)", "core", TS, "test_trigsimp_issue_2515"),
    ("trig", "trigsimp", "x*(x - 1/x) - x^2 + cos(x)^2 + sin(x)^2 + cosh(x)^2 - sinh(x)^2", "core", TS, "test_trigsimp_add_split"),
    ("trig", "trigsimp", "a - 2*a*cos(x)^2 + a*y*(y - 1/y)", "core", TS, "test_trigsimp_add_split"),
    ("trig", "trigsimp", "a + a*sinh(x)^2 + a*y*(y - 1/y)", "core", TS, "test_trigsimp_add_split"),
    ("trig", "trigsimp", "sinh(x)^2 + 1", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "cosh(x)^2 - 1", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "1 - tanh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "1 - 1/cosh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "tanh(x)^2 + 1/cosh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "1/sinh(x)^2 + 1", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "5*cosh(x)^2 - 5*sinh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "5*cosh(x/2)^2 - 2*sinh(x/2)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sinh(x)/cosh(x)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "2*tanh(x)*cosh(x)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "y*tanh(x)^2/sinh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "tan(x) - 1/cot(x)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sqrt(cosh(x)^2 - 1)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "cosh(x)^2*cosh(y)^2 - cosh(x)^2*sinh(y)^2 - sinh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sinh(x)^2*sinh(y)^2 - sinh(x)^2*cosh(y)^2 + cosh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sinh(x)^2/cosh(x)^2", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sinh(x)^3/cosh(x)^3", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "sinh(x)^10/cosh(x)^10", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "cosh(x)^3/sinh(x)^3", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "cosh(x)^10/sinh(x)^10", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "x*cosh(x)*tanh(x)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "trigsimp", "-sinh(x) + cosh(x)*tanh(x)", "core", TS, "test_hyperbolic_simp"),
    ("trig", "fu", "cos(1)*sin(3) + sin(1)*cos(3)", "core", FU, "test_TR10i"),
    ("trig", "fu", "cos(1)*cos(3) + sin(1)*sin(3)", "core", FU, "test_TR10i"),
    ("trig", "fu", "cos(1)*cos(3) - sin(1)*sin(3)", "core", FU, "test_TR10i"),
    ("trig", "fu", "cos(1)*sin(3) - sin(1)*cos(3)", "core", FU, "test_TR10i"),
    ("trig", "fu", "cos(1)*sin(3) + sin(1)*cos(3) + 7", "core", FU, "test_TR10i"),
    ("trig", "fu", "cos(x) + sqrt(3)*sin(x) + 2*sqrt(3)*cos(x + pi/6)", "frontier", FU, "test_TR10i"),
    ("trig", "fu", "cos(x) + sqrt(3)*sin(x) + 4*sin(x) + 2*sqrt(3)*cos(x + pi/6)", "frontier", FU, "test_TR10i"),
    ("trig", "fu", "sqrt(2)*cos(x)*x + sqrt(6)*sin(x)*x", "frontier", FU, "test_TR10i"),
    ("trig", "fu", "cos(x)/sqrt(6) + sin(x)/sqrt(2) + cos(x)/sqrt(6)/3 + sin(x)/sqrt(2)/3", "frontier", FU, "test_TR10i"),
    ("trig", "fu", "cos(pi/7)*cos(2*pi/7)*cos(3*pi/7)", "frontier", FU, "test_TRmorrie"),
    ("trig", "fu", "cos(x/2)*sin(x/2)*cos(x)^3", "frontier", FU, "test_TRmorrie"),
    ("trig", "fu", "(tan(a) + tan(b))/(1 - tan(a)*tan(b))", "core", FU, "test_TR12i"),
    ("trig", "fu", "(tan(a) + tan(b))/(tan(a)*tan(b) - 1)", "core", FU, "test_TR12i"),
    ("trig", "fu", "(-tan(a) - tan(b))/(tan(a)*tan(b) - 1)", "core", FU, "test_TR12i"),
]

# (domain, op, expr, tier, note); ``note`` becomes the provenance test slug.
CURATED_CASES = [
    ("simplify", "simplify", "(x - 1)/(x^2 - 1)", "core", "ratio_x_minus_one"),
    ("simplify", "simplify", "(x^2 - 1)/(x - 1)", "core", "difference_of_squares_cancel"),
    ("simplify", "simplify", "(x^3 - 1)/(x - 1)", "core", "difference_of_cubes_cancel"),
    ("simplify", "simplify", "(x^3 + 1)/(x + 1)", "core", "sum_of_cubes_cancel"),
    ("simplify", "simplify", "(x^4 - 1)/(x^2 - 1)", "core", "quartic_over_quadratic"),
    ("simplify", "simplify", "(x^2 + 2*x + 1)/(x + 1)", "core", "perfect_square_cancel"),
    ("simplify", "simplify", "(x^2 - y^2)/(x - y)", "core", "bivariate_difference_of_squares"),
    ("simplify", "simplify", "(x^2 + 2*x*y + y^2)/(x + y)", "core", "bivariate_perfect_square"),
    ("simplify", "simplify", "(x^3 + 3*x^2 + 3*x + 1)/(x + 1)", "core", "cubic_binomial_over_linear"),
    ("simplify", "simplify", "x/(x^2 - 1) + 1/(x - 1)", "core", "partial_fraction_sum"),
    ("simplify", "simplify", "1/(x - 1) - 1/(x + 1)", "core", "conjugate_pole_sum"),
    ("simplify", "simplify", "1/(x^2 - 1) + 1/(x - 1)^2", "core", "repeated_pole_sum"),
    ("simplify", "simplify", "(x + 1)/(x^2 - 1)", "core", "cancel_common_linear"),
    ("simplify", "simplify", "(x^2 - 1)/(x^2 + 2*x + 1)", "core", "ratio_of_factorizations"),
    ("simplify", "simplify", "(x^6 - y^6)/(x^3 - y^3)", "core", "sextic_bivariate_cancel"),
    ("simplify", "simplify", "(x^4 - y^4)/(x^2 - y^2)", "core", "quartic_bivariate_cancel"),
    ("simplify", "simplify", "(x^2 - 2*x*y + y^2)/(x - y)", "core", "square_of_difference"),
    ("simplify", "simplify", "(x^3 - 3*x^2*y + 3*x*y^2 - y^3)/(x - y)^2", "core", "cube_of_difference"),
    ("simplify", "simplify", "(x^2 + x - 2)/(x - 1)", "core", "quadratic_factor_cancel"),
    ("simplify", "simplify", "(x^2 - 3*x + 2)/(x - 1)", "core", "monic_quadratic_cancel"),
    ("simplify", "simplify", "(2*x^2 + 5*x + 3)/(x + 1)", "core", "nonmonic_quadratic_cancel"),
    ("simplify", "simplify", "(6*x^2 + 5*x + 1)/(2*x + 1)", "core", "rational_root_cancel"),
    ("simplify", "simplify", "(x^3 - 6*x^2 + 11*x - 6)/(x^2 - 3*x + 2)", "core", "cubic_over_quadratic"),
    ("simplify", "simplify", "(x^4 - 5*x^2 + 4)/(x^2 - 1)", "core", "even_quartic_cancel"),
    ("simplify", "simplify", "1/(x + y) + 1/(x - y)", "core", "sum_of_conjugates"),
    ("simplify", "simplify", "1/(x - 1) + 1/(x + 1) + 1/(x^2 + 1)", "core", "three_term_partial_sum"),
    ("simplify", "simplify", "(x + 1)/(x - 1) - (x - 1)/(x + 1)", "core", "difference_of_ratios"),
    ("simplify", "simplify", "(x - 1/x)/(x + 1/x)", "core", "ratio_with_reciprocals"),
    ("simplify", "simplify", "(x^2 - 1/x^2)/(x - 1/x)", "core", "reciprocal_square_difference"),
    ("simplify", "simplify", "(x^2 + 2*x*y + y^2)/(x^2 - y^2)", "core", "square_over_difference"),
    ("simplify", "simplify", "(x^2 - 2*x*y + y^2)/(x^2 - y^2)", "core", "difference_over_difference"),
    ("simplify", "simplify", "(x^3 - y^3)/(x^2 - 2*x*y + y^2)", "core", "cubes_over_square"),
    ("simplify", "simplify", "(x^2 + x)/(x^2 - 1)", "core", "factor_x_cancel"),
    ("simplify", "simplify", "(x^3 - x)/(x^2 - 1)", "core", "odd_cubic_cancel"),
    ("simplify", "simplify", "(x*y + x + y + 1)/(x + 1)", "core", "two_by_two_grouping"),
    ("simplify", "simplify", "(x^2 - y^2)/(y - x)", "core", "sign_flip_difference"),
    ("simplify", "simplify", "(x^2 - 1)/(1 - x)", "core", "sign_flip_square_minus_one"),
    ("simplify", "simplify", "(x^6 - 1)/(x^3 - 1)", "core", "sextic_over_cubic"),
    ("simplify", "simplify", "(x^6 - x^4)/(x^4 - x^2)", "core", "even_sextic_cancel"),
    ("simplify", "simplify", "(x^2 + 3*x + 2)/(x^2 + 4*x + 3)", "core", "ratio_of_factorizations_2"),
    ("simplify", "simplify", "(x^2 - 4*x + 4)/(x^2 - 4)", "core", "ratio_of_squares"),
    ("simplify", "simplify", "(2*x^2 - 8)/(x - 2)", "core", "content_and_cancel"),
    ("simplify", "simplify", "(3*x^2 + 3*x)/(6*x)", "core", "numeric_content_cancel"),
    ("simplify", "simplify", "(9*x^2 - 16)/(3*x + 4)", "core", "difference_of_squares_scaled"),
    ("simplify", "simplify", "(x^4 - 2*x^2 + 1)/(x - 1)^2", "core", "square_of_quadratic_cancel"),
    ("simplify", "simplify", "(a^2 + 2*a*b + b^2)/(a + b)", "core", "symbolic_square_sum"),
    ("simplify", "simplify", "(x^2 + 2*x + 1)/(x^2 - 1)", "core", "square_over_difference_squares"),
    ("simplify", "simplify", "(x^3 + 2*x^2 + x)/(x^2 + x)", "core", "common_x_factor"),
    ("simplify", "simplify", "(x^4 + x^3)/(x^3 + x^2)", "core", "common_power_factor"),
    ("simplify", "simplify", "(x^4 - 13*x^2 + 36)/(x^2 - 4)", "core", "even_quartic_cancel_two"),
    ("simplify", "simplify", "(1/x + 1)/(1/x - 1)", "core", "reciprocal_ratio"),
    ("simplify", "simplify", "(x^3 + x^2 - x - 1)/(x^2 - 1)", "core", "grouped_cubic_linear"),
    ("simplify", "simplify", "(x^2 - 4)/(x^2 - x - 2)", "core", "quadratic_ratio_cancel"),
    ("simplify", "simplify", "(4*x^2 - 9)/(2*x - 3)", "core", "quadratic_content_cancel"),
    ("simplify", "simplify", "(x^2 - 2*x + 1)/(x^2 - 1)", "core", "difference_square_ratio"),
    ("simplify", "simplify", "(a^2 - 2*a*b + b^2)/(a - b)", "core", "symbolic_square_difference"),
    ("simplify", "simplify", "1/(x^3 + 1) + 1/(x + 1)", "core", "cubic_plus_linear_sum"),
    ("simplify", "simplify", "(a*x + b*x + a*y + b*y)/(a + b)", "core", "symbolic_grouping_cancel"),
    ("simplify", "simplify", "1/(x^3 - 1) - 1/(x - 1)", "core", "cubic_minus_linear_sum"),
    ("simplify", "simplify", "(x^5 - x^3)/(x^3 - x)", "core", "odd_quintic_cancel"),
    ("simplify", "simplify", "2^(2*x)/4^x", "core", "same_power_base"),
    ("simplify", "simplify", "2^(x + 1)/2^x", "core", "exponential_shift_ratio"),
    ("simplify", "simplify", "2^x/2^(x + 1)", "core", "exponential_ratio_half"),
    ("simplify", "simplify", "3^(x + 2)/3^x", "core", "exponential_shift_nine"),
    ("simplify", "simplify", "exp(x + y)/exp(x)", "core", "exponential_sum_ratio"),
    ("simplify", "simplify", "exp(x + 1)/exp(x)", "core", "exponential_shift_e_exp"),
    ("simplify", "simplify", "log(2*x) - log(x)", "core", "log_scale_difference"),
    ("simplify", "simplify", "log(8)/log(2)", "core", "log_base_eight"),
    ("simplify", "simplify", "x^a*x^b", "core", "power_product_same_base"),
    ("simplify", "simplify", "x^2*x^a", "core", "power_product_numeric_symbolic"),
    ("simplify", "simplify", "x^a*x^b*x^c", "core", "three_power_product"),
    ("simplify", "simplify", "exp(a)*exp(b)*exp(c)", "core", "three_exponential_product"),
    ("simplify", "simplify", "E^x*2^x", "core", "mixed_base_product"),
    ("simplify", "simplify", "(2^x)^2", "core", "integer_power_of_power"),
    ("simplify", "simplify", "x^2/x^a", "core", "power_ratio_same_base"),
    ("simplify", "simplify", "(sqrt(3) - sqrt(2))^2", "core", "square_of_surd_difference"),
    ("simplify", "simplify", "1/(2 + sqrt(3))", "core", "rationalize_two_plus_sqrt3"),
    ("simplify", "simplify", "(sqrt(2) + 1)/(sqrt(2) - 1)", "core", "surd_ratio"),
    ("simplify", "simplify", "(2 + 3*I)/(1 - I)", "core", "gaussian_ratio"),
    ("simplify", "simplify", "1/(2 + I)", "core", "complex_reciprocal"),
    ("simplify", "simplify", "1/(sqrt(5) - 1)", "core", "rationalize_sqrt5_minus_one"),
    ("simplify", "simplify", "1/(3 + 2*sqrt(2))", "core", "rationalize_three_plus_two_sqrt2"),
    ("simplify", "simplify", "(sqrt(2) + sqrt(3))^2", "core", "square_of_two_surds"),
    ("simplify", "simplify", "(3 + 2*sqrt(2))*(3 - 2*sqrt(2))", "core", "conjugate_surd_product"),
    ("simplify", "simplify", "sin(x)*cos(x)", "core", "simplify_sin_times_cos"),
    ("simplify", "simplify", "cos(x)^2 - sin(x)^2", "core", "simplify_cos_double_angle"),
    ("simplify", "simplify", "1 - 2*sin(x)^2", "core", "simplify_one_minus_two_sin_sq"),
    ("simplify", "simplify", "(1 - cos(2*x))/2", "core", "simplify_half_angle_sine"),
    ("simplify", "simplify", "(1 + cos(2*x))/2", "core", "simplify_half_angle_cosine"),
    ("simplify", "simplify", "sin(2*x)/(1 + cos(2*x))", "core", "simplify_tan_half_angle"),
    ("simplify", "simplify", "cosh(x)^2 - sinh(x)^2", "core", "simplify_hyperbolic_identity"),
    ("simplify", "simplify", "sinh(x)*cosh(x)", "core", "simplify_sinh_double_angle"),
    ("trig", "trigsimp", "cos(x)^3/sin(x)^3", "core", "cubic_cosine_over_sine"),
    ("trig", "trigsimp", "cos(x)^2 - 1", "core", "cosine_square_minus_one"),
    ("trig", "trigsimp", "sin(x)^2 - 1", "core", "sine_square_minus_one"),
    ("trig", "trigsimp", "tan(x + y)*(1 - tan(x)*tan(y))", "core", "tangent_addition_factored"),
    ("trig", "fu", "2*sin(x)*cos(x)", "core", "fu_double_angle_product_two"),
    ("trig", "fu", "2*cos(x)^2 - 1", "core", "fu_cosine_double_angle_three"),
    ("trig", "fu", "sin(x)^2 - cos(x)^2", "core", "fu_negative_cosine_double_angle"),
    ("trig", "fu", "(sin(x) + cos(x))^2", "core", "fu_square_amplitude"),
    ("trig", "fu", "sin(x)^2*cos(x)^2", "core", "fu_square_product"),
    ("trig", "fu", "tan(x)*cot(x)", "core", "fu_tangent_cotangent"),
    ("trig", "fu", "(1 - tan(x)^2)/(1 + tan(x)^2)", "core", "fu_tangent_double_angle"),
    ("trig", "fu", "2*tan(x)/(1 + tan(x)^2)", "core", "fu_tangent_double_angle_sine"),
    ("trig", "fu", "cos(x)^4 - sin(x)^4", "core", "fu_quartic_difference"),
    ("trig", "fu", "cos(x)^3 + cos(x)*sin(x)^2", "core", "fu_cubic_cosine"),
    ("trig", "fu", "tan(x) + tan(y) - tan(x + y) + tan(x)*tan(y)*tan(x + y)", "frontier", "fu_tangent_addition_identity"),
    ("trig", "fu", "cos(x)*cos(y) - sin(x)*sin(y)", "core", "fu_cosine_addition"),
    ("trig", "fu", "sin(x)*cos(y) - cos(x)*sin(y)", "core", "fu_sine_subtraction"),
    ("trig", "fu", "cos(x)*cos(y) + sin(x)*sin(y)", "core", "fu_cosine_subtraction"),
    ("trig", "fu", "sin(2*x)/(sin(x)*cos(x))", "core", "fu_double_angle_ratio"),
    ("trig", "fu", "sin(2*x)/sin(x)", "core", "fu_double_angle_over_sine"),
    ("trig", "fu", "cos(2*x)*cos(x) - sin(2*x)*sin(x)", "core", "fu_cosine_triple_angle"),
    ("trig", "fu", "sin(3*x)*cos(x) - cos(3*x)*sin(x)", "core", "fu_sine_double_angle_difference"),
    ("trig", "fu", "sin(x) + cos(x)", "core", "fu_sine_plus_cosine"),
    ("trig", "fu", "cos(x)*cos(2*x)*cos(3*x)", "frontier", "fu_three_cosine_product"),
    ("trig", "fu", "cos(x)*cos(2*x)*cos(4*x)", "frontier", "fu_cosine_product_powers_two"),
    ("trig", "fu", "sin(x)^4 + sin(x)^2*cos(x)^2 + cos(x)^4", "core", "fu_quartic_identity"),
    ("trig", "fu", "3*sin(x) - 4*sin(x)^3", "core", "fu_triple_angle_sine"),
]

# Constructs met in the source tests and deliberately not imported.  Each is
# rejected by the Zym scope filter; ``skipped_report`` counts them by reason.
SKIPPED_SAMPLES = [
    ("gamma(x + 1)/gamma(x)", "test_simplify.py#test_simplify_other"),
    ("erf(x)", "test_ratsimp.py#test_ratsimp"),
    ("exp_polar(x)", "test_powsimp.py#test_powsimp_polar"),
    ("f(x) + y*f(x)", "test_simplify.py#test_simplify_expr"),
    ("hyper([], [], x)", "test_simplify.py#test_simplify_expr"),
    ("coth(x)^2 - 1", "test_trigsimp.py#test_hyperbolic_simp"),
    ("besselj(0, x)", "test_simplify.py#test_besselsimp"),
    ("meijerg([], [], [], [], x)", "construct:meijerg (representative)"),
    ("Piecewise((x, x > 0), (0, True))", "test_trigsimp.py#test_Piecewise"),
    ("RootOf(x^3 - x - 1, 0)", "construct:RootOf (representative, not read from a test)"),
    ("Integral(x^2, x)", "test_simplify.py#test_issue_15965"),
    ("Sum(k, (k, 1, n))", "test_simplify.py#test_issue_15965"),
    ("Matrix([[1, 2], [3, 4]])", "test_simplify.py#test_simplify_complex"),
    ("x > 0", "test_trigsimp.py#test_Piecewise"),
    ("e*x", "test_simplify.py#test_simplify_expr"),
    ("nan + x", "test_simplify.py#test_issue_22020"),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def _case_from_sympy(row) -> c.Case:
    domain, op, expr, tier, module, test = row
    return c.Case(
        domain=domain,
        source=c.prov("sympy", module, test),
        op=op,
        inputs={"expr": expr},
        tier=tier,
    )


def _case_from_curated(row) -> c.Case:
    domain, op, expr, tier, note = row
    return c.Case(
        domain=domain,
        source=c.prov("curated", "cases/simplify.py", _slug(note)),
        op=op,
        inputs={"expr": expr},
        tier=tier,
    )


def build():
    """Return ``(records, counts)``; raise on an out-of-scope or duplicate case."""
    skipped = Counter()
    cases = []
    for row in SYMPY_CASES:
        problems = c.scope_violations(row[2])
        if problems:
            skipped["; ".join(problems)] += 1
            continue
        cases.append(_case_from_sympy(row))
    for row in CURATED_CASES:
        problems = c.scope_violations(row[2])
        if problems:
            skipped["; ".join(problems)] += 1
            continue
        cases.append(_case_from_curated(row))
    unique, duplicates = c.dedupe_cases(cases)
    if skipped:
        raise c.ScopeError("in-scope case rejected by the filter: %s" % skipped)
    if duplicates:
        raise c.CaseError("duplicate authored cases: %s" % [d.inputs for d, _ in duplicates])
    counts = {
        "domain": Counter(case.domain for case in unique),
        "op": Counter(case.op for case in unique),
        "tier": Counter(case.tier for case in unique),
        "verify_mode": Counter(case.verify_mode for case in unique),
    }
    return unique, counts


def skipped_report():
    """Count the deliberately rejected source constructs by first reason."""
    reasons = Counter()
    for expr, _source in SKIPPED_SAMPLES:
        problems = c.scope_violations(expr)
        if not problems:
            raise c.ScopeError("sample %r was expected to be out of scope" % expr)
        reasons[problems[0]] += 1
    return reasons


def main() -> int:
    out = os.path.join(HARNESS, "cases_raw", "simplify.jsonl")
    cases, counts = build()
    records = [
        {
            "id": case.id,
            "domain": case.domain,
            "source": case.source,
            "op": case.op,
            "inputs": case.inputs,
            "verify_mode": case.verify_mode,
            "tier": case.tier,
        }
        for case in cases
    ]
    c.emit_jsonl(out, records)
    print("wrote %d cases to %s" % (len(records), out))
    print("domain counts: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(counts["domain"].items())))
    print("op counts: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(counts["op"].items())))
    print("tier counts: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(counts["tier"].items())))
    print("verify modes: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(counts["verify_mode"].items())))
    rejected = skipped_report()
    print("skipped source constructs: %d" % sum(rejected.values()))
    for reason, count in rejected.most_common():
        print("  %3d x %s" % (count, reason))
    return 0


if __name__ == "__main__":
    sys.exit(main())





