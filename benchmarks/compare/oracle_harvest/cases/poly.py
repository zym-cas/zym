#!/usr/bin/env python3
"""Curator module for the Polynomial-algebra group.

Domains: ``poly`` (expand/cancel/powsimp/radsimp/sqrtdenest),
``factor`` (factor/factor_list), ``gcd`` and ``resultant``.

Sources
-------
Expression strings are taken from permissively licensed suites only:

* SymPy (BSD-3-Clause): ``polys/tests/test_polytools.py``,
  ``polys/tests/test_heuristicgcd.py``,
  ``polys/tests/test_multivariate_resultants.py``,
  ``polys/tests/test_groebnertools.py`` and ``core/tests/test_expr.py``;
* SymEngine (MIT): ``tests/basic/test_arit.cpp`` (the Expand2 cases,
  re-rendered as plain mathematical expressions);
* everything else is hand-written original work (``curated:``).

``polys/tests/test_polytools_lll.py`` is named in the harvesting brief but
does not exist in the installed SymPy 1.14.0 tree, so no cases come from it.
No GPL/LGPL/source-available test source (FLINT, GiAC, GiNaC, msolve,
Symbolica) is read or copied.

Filtering
---------
Every candidate passes a gate before it becomes a raw case:

1. schema + Zym-scope filter (``common.validate_inputs`` /
   ``common.scope_violations``): special functions, ``Piecewise``, relations,
   matrices, ambiguous symbols ``e``/``i`` and floats are rejected;
2. a polynomial check for ``factor``/``factor_list``/``gcd``/``resultant``
   (a SymPy ``Poly`` over the declared generators must exist), which also
   removes symbolic exponents and fractional multiplicities;
3. a degree budget: total degree <= 6 (<= 8 for ``tier="frontier"``) and
   integer coefficients <= 1e6; ``expand``/``cancel`` are checked on the
   numerator and denominator when the expression is rational-polynomial.

Filtered candidates are counted and printed by reason.  The accepted cases
are deduplicated by ``common.dedupe_key`` (op, canonical inputs) before the
JSONL is written, so the emitted count is the raw count the harvester sees.

Run::

    python3 cases/poly.py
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

import sympy as sp

import common as c

# (suite, module-relative-to-suite-root)
SPP = ("sympy", "polys/tests/test_polytools.py")
SPH = ("sympy", "polys/tests/test_heuristicgcd.py")
SPM = ("sympy", "polys/tests/test_multivariate_resultants.py")
SPG = ("sympy", "polys/tests/test_groebnertools.py")
SPE = ("sympy", "core/tests/test_expr.py")
SEA = ("symengine", "tests/basic/test_arit.cpp")
CUR = ("curated", "cases/poly.py")

DEGREE_LIMIT = {"core": 6, "frontier": 8}
COEFF_LIMIT = 10**6

# Rows: (suite_module, test, domain, op, inputs, tier)
# ``test`` is the SymPy/SymEngine test function name, or a curated slug.
CASES = [
    # ------------------------------------------------------------------
    # poly / expand
    # ------------------------------------------------------------------
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(x+1)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(3*x+5)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(2*x^2+3*y)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(x^3+x^2+x)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(2+x)*(3+y)"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(I*x+2)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(sqrt(3)+1)*(sqrt(3)+2)"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(2*x+sqrt(2))*(x+2*sqrt(2))"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(sqrt(3)*x+1)*(sqrt(3)*x-1)"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(2+x*y)^2"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(x+y)*(z+w)"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "w*(x+y+z)"}, "core"),
    (SEA, "Expand2_arit", "poly", "expand", {"expr": "(x+I*y)^3"}, "core"),
    (CUR, "expand_binomial_cube", "poly", "expand", {"expr": "(x+y)^3"}, "core"),
    (CUR, "expand_binomial_fourth", "poly", "expand", {"expr": "(x-y)^4"}, "core"),
    (CUR, "expand_trinomial_square", "poly", "expand", {"expr": "(x+y+z)^2"}, "core"),
    (CUR, "expand_four_linear_factors", "poly", "expand",
     {"expr": "(x+1)*(x-1)*(x+2)*(x-2)"}, "core"),
    (CUR, "expand_difference_square_product", "poly", "expand",
     {"expr": "(x+y)^2*(x-y)^2"}, "core"),
    (CUR, "expand_fifth_power", "poly", "expand", {"expr": "(x+1)^5"}, "core"),
    (CUR, "expand_parameter_binomial", "poly", "expand", {"expr": "(a+b)^4"}, "core"),
    (CUR, "expand_shifted_trinomial", "poly", "expand", {"expr": "(x+y-1)^2"}, "core"),
    (CUR, "expand_quadratic_trinomial", "poly", "expand", {"expr": "(x^2+x+1)^2"}, "core"),
    (CUR, "expand_rational_coefficients", "poly", "expand", {"expr": "(x/2+1)^3"}, "core"),
    (CUR, "expand_three_linear_factors", "poly", "expand",
     {"expr": "(x-2)*(x+3)*(x-1)"}, "core"),
    (CUR, "expand_symbolic_binomial", "poly", "expand", {"expr": "(a*x+b)^2"}, "core"),
    (CUR, "expand_linear_product", "poly", "expand", {"expr": "(2*x-3)*(3*x+2)"}, "core"),
    (CUR, "expand_consecutive_product", "poly", "expand", {"expr": "x*(x+1)*(x+2)"}, "core"),
    (CUR, "expand_square_of_difference", "poly", "expand", {"expr": "(x^2-1)^2"}, "core"),
    (CUR, "expand_monic_quartic_product", "poly", "expand",
     {"expr": "(x^2+x-1)*(x^2-x-1)"}, "core"),
    (CUR, "expand_pure_imaginary_shift", "poly", "expand", {"expr": "(x+2*I)^2"}, "core"),
    (CUR, "expand_conjugate_product", "poly", "expand", {"expr": "(x+I)*(x-I)"}, "core"),
    (CUR, "expand_fourth_power", "poly", "expand", {"expr": "(2*x+1)^4"}, "core"),
    # ------------------------------------------------------------------
    # poly / cancel
    # ------------------------------------------------------------------
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^2-y^2)/(x-y)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^3-1)/(x^2-1)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^3/2-1/2)/(x^2-1)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^2-y)/(x-y)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^2-2)/(x+sqrt(2))"}, "frontier"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x^2+1)/(x-I)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel",
     {"expr": "(exp(2*x)+2*exp(x)+1)/(exp(x)+1)"}, "core"),
    (SPP, "test_cancel", "poly", "cancel", {"expr": "(x/3+1)/(x/7+1)"}, "core"),
    (SPP, "test_cancel_modulus", "poly", "cancel", {"expr": "(x^2-1)/(x+1)"}, "core"),
    (SPE, "test_action_verbs", "poly", "cancel", {"expr": "(x^2+5*x+6)/(x+2)"}, "core"),
    (CUR, "cancel_quartic_over_quadratic", "poly", "cancel",
     {"expr": "(x^4-1)/(x^2-1)"}, "core"),
    (CUR, "cancel_linear_root", "poly", "cancel", {"expr": "(x^2-4)/(x-2)"}, "core"),
    (CUR, "cancel_perfect_square", "poly", "cancel",
     {"expr": "(x^2+2*x+1)/(x+1)"}, "core"),
    (CUR, "cancel_cubic_over_square", "poly", "cancel",
     {"expr": "(x^3+3*x^2+3*x+1)/(x^2+2*x+1)"}, "core"),
    (CUR, "cancel_parameter_difference", "poly", "cancel",
     {"expr": "(a^2-x^2)/(a-x)"}, "core"),
    (CUR, "cancel_partial_quadratic", "poly", "cancel",
     {"expr": "(x^2-1)/(x^2+2*x+1)"}, "core"),
    (CUR, "cancel_bivariate_quartic", "poly", "cancel",
     {"expr": "(x^4-y^4)/(x^2-y^2)"}, "core"),
    (CUR, "cancel_sum_of_cubes", "poly", "cancel", {"expr": "(x^3+y^3)/(x+y)"}, "core"),
    (CUR, "cancel_difference_of_cubes", "poly", "cancel",
     {"expr": "(x^3-y^3)/(x-y)"}, "core"),
    (CUR, "cancel_content_two", "poly", "cancel", {"expr": "(2*x^2-8)/(2*x+4)"}, "core"),
    (CUR, "cancel_quartic_cubic", "poly", "cancel",
     {"expr": "(x^3+2*x^2-x-2)/(x^2-1)"}, "core"),
    (CUR, "cancel_quartic_binomial", "poly", "cancel",
     {"expr": "(x^4+x^3-x-1)/(x^2-1)"}, "core"),
    (CUR, "cancel_sixth_over_cubic", "poly", "cancel",
     {"expr": "(x^6-1)/(x^3-1)"}, "core"),
    (CUR, "cancel_bivariate_common_factor", "poly", "cancel",
     {"expr": "(x^2*y-y)/(x^2-1)"}, "core"),
    (CUR, "cancel_quadratic_ratio", "poly", "cancel",
     {"expr": "(x^2+3*x+2)/(x^2+5*x+6)"}, "core"),
    (CUR, "cancel_content_two_linear", "poly", "cancel",
     {"expr": "(2*x^2+4*x+2)/(4*x+4)"}, "core"),
    (CUR, "cancel_repeated_root", "poly", "cancel",
     {"expr": "(x^3-2*x^2+x)/(x^2-x)"}, "core"),
    (CUR, "cancel_parameter_linear", "poly", "cancel", {"expr": "(a*x+a*y)/(x+y)"}, "core"),
    (CUR, "cancel_cubic_minus_eight", "poly", "cancel",
     {"expr": "(x^3-8)/(x^2-4)"}, "core"),
    (CUR, "cancel_sum_of_cubes_square", "poly", "cancel",
     {"expr": "(x^3+1)/(x^2-1)"}, "core"),
    # ------------------------------------------------------------------
    # poly / powsimp
    # ------------------------------------------------------------------
    (CUR, "powsimp_symbolic_exponents", "poly", "powsimp", {"expr": "x^a*x^b"}, "core"),
    (CUR, "powsimp_base_two", "poly", "powsimp", {"expr": "2^a*2^b"}, "core"),
    (CUR, "powsimp_exp_addition", "poly", "powsimp", {"expr": "E^x*E^y"}, "core"),
    (CUR, "powsimp_base_three", "poly", "powsimp", {"expr": "3^a*3^b"}, "core"),
    (CUR, "powsimp_two_four", "poly", "powsimp", {"expr": "2^a*4^a"}, "core"),
    (CUR, "powsimp_four_eight", "poly", "powsimp", {"expr": "4^a*8^a"}, "core"),
    (CUR, "powsimp_half_two_thirds", "poly", "powsimp", {"expr": "x^(1/2)*x^(2/3)"}, "core"),
    (CUR, "powsimp_half_five_halves", "poly", "powsimp",
     {"expr": "x^(1/2)*x^(5/2)"}, "core"),
    (CUR, "powsimp_quarter_three_quarters", "poly", "powsimp",
     {"expr": "x^(1/4)*x^(3/4)"}, "core"),
    (CUR, "powsimp_quotient_law", "poly", "powsimp",
     {"expr": "(x*y)^a/(x^a*y^a)"}, "core"),
    (CUR, "powsimp_numeric_base_product", "poly", "powsimp", {"expr": "2^a*x^a"}, "core"),
    (SPE, "test_action_verbs", "poly", "powsimp", {"expr": "x^y*x^z*y^z"}, "core"),
    # ------------------------------------------------------------------
    # poly / radsimp
    # ------------------------------------------------------------------
    (CUR, "radsimp_one_plus_sqrt2", "poly", "radsimp", {"expr": "1/(1+sqrt(2))"}, "core"),
    (SPE, "test_action_verbs", "poly", "radsimp", {"expr": "1/(2+sqrt(2))"}, "core"),
    (CUR, "radsimp_symbolic_plus_sqrt2", "poly", "radsimp",
     {"expr": "1/(a+sqrt(2))"}, "core"),
    (CUR, "radsimp_two_surds", "poly", "radsimp", {"expr": "1/(sqrt(3)+sqrt(2))"}, "core"),
    (CUR, "radsimp_sqrt5_minus_one", "poly", "radsimp", {"expr": "2/(sqrt(5)-1)"}, "core"),
    (CUR, "radsimp_ratio_of_conjugates", "poly", "radsimp",
     {"expr": "(1+sqrt(2))/(1-sqrt(2))"}, "core"),
    (CUR, "radsimp_sqrt2_over_one_plus", "poly", "radsimp",
     {"expr": "sqrt(2)/(1+sqrt(2))"}, "core"),
    (CUR, "radsimp_symbolic_x", "poly", "radsimp",
     {"expr": "(x+sqrt(2))/(x-sqrt(2))"}, "core"),
    (CUR, "radsimp_one_plus_sqrt3", "poly", "radsimp", {"expr": "1/(sqrt(3)+1)"}, "core"),
    (CUR, "radsimp_double_sqrt", "poly", "radsimp", {"expr": "3/(2*sqrt(2)-1)"}, "core"),
    (CUR, "radsimp_three_term_sqrt", "poly", "radsimp",
     {"expr": "1/(1+sqrt(2)+sqrt(3))"}, "frontier"),
    (CUR, "radsimp_three_surds", "poly", "radsimp",
     {"expr": "1/(sqrt(2)+sqrt(3)+sqrt(5))"}, "frontier"),
    # ------------------------------------------------------------------
    # poly / sqrtdenest
    # ------------------------------------------------------------------
    (CUR, "sqrtdenest_three_plus_two_sqrt2", "poly", "sqrtdenest",
     {"expr": "sqrt(3+2*sqrt(2))"}, "core"),
    (CUR, "sqrtdenest_five_plus_two_sqrt6", "poly", "sqrtdenest",
     {"expr": "sqrt(5+2*sqrt(6))"}, "core"),
    (CUR, "sqrtdenest_seven_plus_four_sqrt3", "poly", "sqrtdenest",
     {"expr": "sqrt(7+4*sqrt(3))"}, "core"),
    (CUR, "sqrtdenest_nine_minus_four_sqrt5", "poly", "sqrtdenest",
     {"expr": "sqrt(9-4*sqrt(5))"}, "core"),
    (CUR, "sqrtdenest_two_plus_sqrt3", "poly", "sqrtdenest",
     {"expr": "sqrt(2+sqrt(3))"}, "core"),
    (CUR, "sqrtdenest_five_minus_two_sqrt6", "poly", "sqrtdenest",
     {"expr": "sqrt(5-2*sqrt(6))"}, "core"),
    (CUR, "sqrtdenest_eleven_minus_six_sqrt2", "poly", "sqrtdenest",
     {"expr": "sqrt(11-6*sqrt(2))"}, "core"),
    (CUR, "sqrtdenest_non_denestable", "poly", "sqrtdenest",
     {"expr": "sqrt(1+sqrt(2))"}, "core"),
    (CUR, "sqrtdenest_three_plus_sqrt5", "poly", "sqrtdenest",
     {"expr": "sqrt(3+sqrt(5))"}, "core"),
    (CUR, "sqrtdenest_23_plus_4_sqrt15", "poly", "sqrtdenest",
     {"expr": "sqrt(23+4*sqrt(15))"}, "core"),
    (CUR, "sqrtdenest_four_minus_two_sqrt3", "poly", "sqrtdenest",
     {"expr": "sqrt(4-2*sqrt(3))"}, "core"),
    (CUR, "sqrtdenest_19_plus_6_sqrt10", "poly", "sqrtdenest",
     {"expr": "sqrt(19+6*sqrt(10))"}, "core"),
    # ------------------------------------------------------------------
    # factor / factor
    # ------------------------------------------------------------------
    (SPP, "test_factor", "factor", "factor", {"expr": "x^5-x^3-x^2+1"}, "core"),
    (SPP, "test_factor", "factor", "factor", {"expr": "x^4+1"}, "core"),
    (SPP, "test_factor", "factor", "factor", {"expr": "x^2+4*I*x-4"}, "frontier"),
    (SPP, "test_factor", "factor", "factor", {"expr": "x^2-2*y^2"}, "core"),
    (SPP, "test_factor", "factor", "factor", {"expr": "-x-1"}, "core"),
    (SPP, "test_factor", "factor", "factor", {"expr": "6*x-10"}, "core"),
    (SPP, "test_factor", "factor", "factor", {"expr": "x^3-x*y^2"}, "core"),
    (SPP, "test_factor", "factor", "factor",
     {"expr": "x^2*y^2+11*x^2*y+30*x^2+7*x*y^2+77*x*y+210*x+12*y^2+132*y+360"}, "core"),
    (SPE, "test_action_verbs", "factor", "factor", {"expr": "x^2+5*x+6"}, "core"),
    (CUR, "factor_sophie_germain", "factor", "factor", {"expr": "x^4+4*y^4"}, "frontier"),
    (CUR, "factor_cubic_identity", "factor", "factor",
     {"expr": "x^3+y^3+z^3-3*x*y*z"}, "frontier"),
    (CUR, "factor_sum_cubes_identity", "factor", "factor",
     {"expr": "(x+y+z)^3-x^3-y^3-z^3"}, "frontier"),
    (CUR, "factor_cyclotomic_seven", "factor", "factor",
     {"expr": "x^6+x^5+x^4+x^3+x^2+x+1"}, "core"),
    (CUR, "factor_quadratic_in_x2", "factor", "factor", {"expr": "x^4+3*x^2+2"}, "core"),
    (CUR, "factor_quartic_integer_roots", "factor", "factor",
     {"expr": "x^4-5*x^2+4"}, "core"),
    (CUR, "factor_cube_of_binomial", "factor", "factor",
     {"expr": "x^3-3*x^2+3*x-1"}, "core"),
    (CUR, "factor_sixth_repeated", "factor", "factor", {"expr": "x^6-2*x^3+1"}, "core"),
    (CUR, "factor_bivariate_square", "factor", "factor",
     {"expr": "x^4-2*x^2*y^2+y^4"}, "core"),
    (CUR, "factor_cubic_bivariate", "factor", "factor",
     {"expr": "x^3+x^2*y-x*y^2-y^3"}, "core"),
    (CUR, "factor_quartic_content_two", "factor", "factor", {"expr": "2*x^4-2"}, "core"),
    (CUR, "factor_square_of_difference", "factor", "factor",
     {"expr": "(x^2-1)^2"}, "core"),
    (CUR, "factor_triple_square", "factor", "factor", {"expr": "3*x^2+6*x+3"}, "core"),
    (CUR, "factor_quartic_binomial", "factor", "factor",
     {"expr": "x^4+2*x^3-2*x-1"}, "core"),
    (CUR, "factor_cubic_roots", "factor", "factor",
     {"expr": "x^3+6*x^2+11*x+6"}, "core"),
    (CUR, "factor_quartic_four_roots", "factor", "factor",
     {"expr": "x^4-13*x^2+36"}, "core"),
    (CUR, "factor_irreducible_quadratic", "factor", "factor", {"expr": "x^2-2"}, "core"),
    (CUR, "factor_shifted_squares", "factor", "factor",
     {"expr": "(x-y)^2-(x-z)^2"}, "core"),
    (CUR, "factor_parameter_squares", "factor", "factor", {"expr": "a^2-b^2"}, "core"),
    (CUR, "factor_bivariate_quartic", "factor", "factor", {"expr": "x^4-y^4"}, "core"),
    # ------------------------------------------------------------------
    # factor / factor_list
    # ------------------------------------------------------------------
    (SPP, "test_factor", "factor", "factor_list", {"expr": "x^5-x^3-x^2+1"}, "core"),
    (SPP, "test_factor", "factor", "factor_list", {"expr": "x^3-x*y^2"}, "core"),
    (CUR, "factorlist_linear_times_cubic", "factor", "factor_list",
     {"expr": "(x+1)*(x^3-1)"}, "core"),
    (SPP, "test_factor_terms", "factor", "factor_list", {"expr": "x*(x+y)"}, "core"),
    (SPP, "test_issue_11198", "factor", "factor_list", {"expr": "sqrt(2)*x"}, "core"),
    (SPP, "test_factor", "factor", "factor_list", {"expr": "3*x^2"}, "core"),
    (CUR, "factorlist_cube_of_binomial", "factor", "factor_list",
     {"expr": "x^3+3*x^2+3*x+1"}, "core"),
    (CUR, "factorlist_repeated_root", "factor", "factor_list",
     {"expr": "x^3-2*x^2+x"}, "core"),
    (CUR, "factorlist_bivariate_square", "factor", "factor_list",
     {"expr": "x^2*y^2+2*x*y+1"}, "core"),
    (CUR, "factorlist_cubic_bivariate", "factor", "factor_list",
     {"expr": "x^3+x^2*y-x*y^2-y^3"}, "core"),
    (CUR, "factorlist_quartic_content_two", "factor", "factor_list",
     {"expr": "2*x^4-2"}, "core"),
    (CUR, "factorlist_square_of_difference", "factor", "factor_list",
     {"expr": "(x^2-1)^2"}, "core"),
    (CUR, "factorlist_square_three_x_plus_two", "factor", "factor_list",
     {"expr": "9*x^2+12*x+4"}, "core"),
    (CUR, "factorlist_quartic_square", "factor", "factor_list",
     {"expr": "x^4-8*x^2+16"}, "core"),
    (CUR, "factorlist_cubic_roots", "factor", "factor_list",
     {"expr": "x^3+6*x^2+11*x+6"}, "core"),
    (CUR, "factorlist_square_x2_plus_three", "factor", "factor_list",
     {"expr": "x^4+6*x^2+9"}, "core"),
    (CUR, "factorlist_parameter_squares", "factor", "factor_list",
     {"expr": "a^2-b^2"}, "core"),
    (CUR, "factorlist_bivariate_quartic", "factor", "factor_list",
     {"expr": "x^4-y^4"}, "core"),
    (CUR, "factorlist_difference_squares", "factor", "factor_list",
     {"expr": "4*x^2-9"}, "core"),
    (CUR, "factorlist_quintic_binomial", "factor", "factor_list",
     {"expr": "x^5+x^4-x-1"}, "core"),
    (CUR, "factorlist_sixth_repeated", "factor", "factor_list",
     {"expr": "x^6+2*x^3+1"}, "core"),
    (CUR, "factorlist_two_cubes_minus_one", "factor", "factor_list",
     {"expr": "8*x^3-1"}, "core"),
    (CUR, "factorlist_sophie_germain_quartic", "factor", "factor_list",
     {"expr": "x^4+x^2+1"}, "core"),
    (CUR, "factorlist_cyclotomic_factors", "factor", "factor_list",
     {"expr": "x^4+x^3+x+1"}, "core"),
    (CUR, "factorlist_monomial_product", "factor", "factor_list",
     {"expr": "x^2*y+x*y^2"}, "core"),
    (CUR, "factorlist_monomial_cubic", "factor", "factor_list",
     {"expr": "x^3*y-x*y^3"}, "core"),
    (CUR, "factorlist_sum_of_cubes", "factor", "factor_list",
     {"expr": "x^3+8"}, "core"),
    (CUR, "factorlist_quartic_three_terms", "factor", "factor_list",
     {"expr": "x^4-3*x^2+2"}, "core"),
    (CUR, "factorlist_sophie_germain", "factor", "factor_list",
     {"expr": "x^4+4*y^4"}, "frontier"),
    # ------------------------------------------------------------------
    # gcd
    # ------------------------------------------------------------------
    (SPH, "test_heugcd_univariate_integers", "gcd", "gcd",
     {"polys": ["x^4+8*x^3+21*x^2+22*x+8", "x^3+6*x^2+11*x+6"], "vars": ["x"]}, "core"),
    (SPH, "test_heugcd_univariate_integers", "gcd", "gcd",
     {"polys": ["x^4-4", "x^4+4*x^2+4"], "vars": ["x"]}, "core"),
    (SPH, "test_heugcd_multivariate_integers", "gcd", "gcd",
     {"polys": ["2*x^2+4*x+2", "x+1"], "vars": ["x"]}, "core"),
    (SPH, "test_heugcd_multivariate_integers", "gcd", "gcd",
     {"polys": ["z^2*u^2+2*z^2*u+z^2+z*u+z", "u^2+2*u+1"], "vars": ["u", "z"]},
     "frontier"),
    (SPH, "test_issue_25793", "gcd", "gcd",
     {"polys": ["x-4851", "(x-4851)*(2*x+1)"], "vars": ["x"]}, "core"),
    (SPP, "test_gcd", "gcd", "gcd",
     {"polys": ["x^2-3*x-4", "x^3-4*x^2+x-4"], "vars": ["x"]}, "core"),
    (SPP, "test_gcd", "gcd", "gcd",
     {"polys": ["x^2+8*x+7", "x^3+7*x^2+x+7"], "vars": ["x"]}, "core"),
    (CUR, "gcd_common_square_content", "gcd", "gcd",
     {"polys": ["2*x^2+4*x+2", "3*x^2+6*x+3"], "vars": ["x"]}, "core"),
    (SPG, "test_groebner_gcd", "gcd", "gcd",
     {"polys": ["x^2-y^2", "x-y"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_perfect_squares", "gcd", "gcd",
     {"polys": ["x^2-y^2", "x^2+2*x*y+y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_cubes_and_squares", "gcd", "gcd",
     {"polys": ["x^3-y^3", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_sum_cubes_square", "gcd", "gcd",
     {"polys": ["x^3+y^3", "x^2+2*x*y+y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_quartic_square", "gcd", "gcd",
     {"polys": ["x^4-y^4", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_monomial_common", "gcd", "gcd",
     {"polys": ["x^2*y+x*y^2", "x*y"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_odd_symmetric", "gcd", "gcd",
     {"polys": ["x^3*y-x*y^3", "x+y"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_perfect_square_pair", "gcd", "gcd",
     {"polys": ["x^2+2*x+1", "x^2-1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_repeated_common", "gcd", "gcd",
     {"polys": ["(x^2-1)^2", "(x^2-1)*(x+2)"], "vars": ["x"]}, "core"),
    (CUR, "gcd_common_cubic", "gcd", "gcd",
     {"polys": ["x^4-1", "x^3-x^2+x-1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_parameter_squares", "gcd", "gcd",
     {"polys": ["a^2-b^2", "a^2+2*a*b+b^2"], "vars": ["a", "b"]}, "core"),
    (CUR, "gcd_parameter_shift", "gcd", "gcd",
     {"polys": ["x^2-a^2", "x^2+2*a*x+a^2"], "vars": ["a", "x"]}, "core"),
    (CUR, "gcd_linear_root_plus", "gcd", "gcd",
     {"polys": ["x^2-4", "x^2+4*x+4"], "vars": ["x"]}, "core"),
    (CUR, "gcd_linear_root_minus", "gcd", "gcd",
     {"polys": ["x^2-4", "x^2-4*x+4"], "vars": ["x"]}, "core"),
    (CUR, "gcd_binomial_square", "gcd", "gcd",
     {"polys": ["x^3+3*x^2+3*x+1", "x^2+2*x+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_cubic_binomial", "gcd", "gcd",
     {"polys": ["x^3-1", "x^4+x^3-x-1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_consecutive_roots", "gcd", "gcd",
     {"polys": ["x^2+5*x+6", "x^2+7*x+12"], "vars": ["x"]}, "core"),
    (CUR, "gcd_shared_root", "gcd", "gcd",
     {"polys": ["x^2+3*x+2", "x^2+5*x+6"], "vars": ["x"]}, "core"),
    (CUR, "gcd_bivariate_quadratics", "gcd", "gcd",
     {"polys": ["x^2+x*y-2*y^2", "x^2+3*x*y+2*y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_bivariate_cubic", "gcd", "gcd",
     {"polys": ["x^3+x^2*y-x*y^2-y^3", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_coprime_circles", "gcd", "gcd",
     {"polys": ["x^2+y^2", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_repeated_factor", "gcd", "gcd",
     {"polys": ["x^3-2*x^2+x", "x^2-x"], "vars": ["x"]}, "core"),
    (CUR, "gcd_coprime_irreducibles", "gcd", "gcd",
     {"polys": ["x^2-2", "x^3-2"], "vars": ["x"]}, "core"),
    (CUR, "gcd_parameter_common", "gcd", "gcd",
     {"polys": ["a*x+a*y", "b*x+b*y"], "vars": ["a", "b", "x", "y"]}, "core"),
    (CUR, "gcd_square_plus_one", "gcd", "gcd",
     {"polys": ["x^4+2*x^2+1", "x^2+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_double_root", "gcd", "gcd",
     {"polys": ["x^3-3*x+2", "x^2-2*x+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_square_factor", "gcd", "gcd",
     {"polys": ["x^3+2*x^2+x", "x^2+2*x+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_monomial_bivariate", "gcd", "gcd",
     {"polys": ["x^3*y+x^2*y^2", "x^2*y+x*y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "gcd_coprime_bivariate", "gcd", "gcd",
     {"polys": ["x^2-y^2", "x^2-z^2"], "vars": ["x", "y", "z"]}, "core"),
    (CUR, "gcd_linear_common", "gcd", "gcd",
     {"polys": ["x^2-1", "x^2-3*x+2"], "vars": ["x"]}, "core"),
    (CUR, "gcd_linear_common_plus", "gcd", "gcd",
     {"polys": ["x^2-1", "x^2+3*x+2"], "vars": ["x"]}, "core"),
    (CUR, "gcd_cyclotomic_pair", "gcd", "gcd",
     {"polys": ["x^4+x^2+1", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_cyclotomic_pair_minus", "gcd", "gcd",
     {"polys": ["x^4+x^2+1", "x^2-x+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_coprime_cubes", "gcd", "gcd",
     {"polys": ["x^3-1", "x^3+1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_cubic_self", "gcd", "gcd",
     {"polys": ["x^3-x", "x^2-1"], "vars": ["x"]}, "core"),
    (CUR, "gcd_quartic_even", "gcd", "gcd",
     {"polys": ["x^4-5*x^2+4", "x^2-1"], "vars": ["x"]}, "core"),
    # ------------------------------------------------------------------
    # resultant
    # ------------------------------------------------------------------
    (CUR, "resultant_quadratic_linear", "resultant", "resultant",
     {"polys": ["x^2+y", "x+y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_square_shift", "resultant", "resultant",
     {"polys": ["x^2-y", "x^2-1"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_two_and_cubic", "resultant", "resultant",
     {"polys": ["x^2-2", "x^3-1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_coprime_quadratics", "resultant", "resultant",
     {"polys": ["x^2+1", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_irreducible_pair", "resultant", "resultant",
     {"polys": ["x^3-2", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_parametric_quadratics", "resultant", "resultant",
     {"polys": ["x^2-a*x+1", "x^2+x+a"], "vars": ["x", "a"]}, "core"),
    (CUR, "resultant_cubic_linear", "resultant", "resultant",
     {"polys": ["x^3+y^3", "x^2-y"], "vars": ["x", "y"]}, "frontier"),
    (CUR, "resultant_unit_circle_line", "resultant", "resultant",
     {"polys": ["x^2+y^2-1", "x-y"], "vars": ["x", "y"]}, "core"),
    (SPP, "test_resultant", "resultant", "resultant",
     {"polys": ["x-a", "x-b"], "vars": ["x", "a", "b"]}, "core"),
    (CUR, "resultant_parametric_linear", "resultant", "resultant",
     {"polys": ["a*x+b", "x^2-1"], "vars": ["x", "a", "b"]}, "core"),
    (CUR, "resultant_two_quadratics_parameter", "resultant", "resultant",
     {"polys": ["x^2+y", "x^2+z"], "vars": ["x", "y", "z"]}, "core"),
    (CUR, "resultant_hyperbola_line", "resultant", "resultant",
     {"polys": ["x*y-1", "x+y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_coprime_line", "resultant", "resultant",
     {"polys": ["x^2+x*y+1", "x+y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_cubic_minus_x", "resultant", "resultant",
     {"polys": ["x^3-x-1", "x^2-2"], "vars": ["x"]}, "core"),
    (SPP, "test_resultant", "resultant", "resultant",
     {"polys": ["x^2-2*x+1", "x^2-1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_cubic_quadratic", "resultant", "resultant",
     {"polys": ["x^3-3*x+1", "x^2-2"], "vars": ["x"]}, "core"),
    (CUR, "resultant_cubic_coprime", "resultant", "resultant",
     {"polys": ["x^3+x+1", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_quadratic_parameter", "resultant", "resultant",
     {"polys": ["x^2+x*y+1", "x^2-y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_linear_cubic", "resultant", "resultant",
     {"polys": ["x^3-y", "x^2-1"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_double_root", "resultant", "resultant",
     {"polys": ["x^2-2*x*y+y^2", "x^2-1"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_shared_linear", "resultant", "resultant",
     {"polys": ["x^3-y^3", "x-y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_quartic_linear", "resultant", "resultant",
     {"polys": ["x^4+y^2", "x^2-y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_two_parametric_quadratics", "resultant", "resultant",
     {"polys": ["x^2+a*x+b", "x^2+c*x+d"], "vars": ["x", "a", "b", "c", "d"]},
     "frontier"),
    (CUR, "resultant_cubic_three", "resultant", "resultant",
     {"polys": ["x^3-2*x+1", "x^2-3"], "vars": ["x"]}, "core"),
    (CUR, "resultant_circles", "resultant", "resultant",
     {"polys": ["x^2+y^2", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_circle_line", "resultant", "resultant",
     {"polys": ["x^2+y^2", "x+y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_common_cyclotomic", "resultant", "resultant",
     {"polys": ["x^3-1", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_common_cyclotomic_plus", "resultant", "resultant",
     {"polys": ["x^3+1", "x^2-x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_cubes_pair", "resultant", "resultant",
     {"polys": ["x^3+1", "x^2+x+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_constant_four", "resultant", "resultant",
     {"polys": ["x^2-3", "x^2-5"], "vars": ["x"]}, "core"),
    (CUR, "resultant_cubic_pair", "resultant", "resultant",
     {"polys": ["x^2+y", "x^3+y"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_square_and_plus_one", "resultant", "resultant",
     {"polys": ["x^4-1", "x^2+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_quartic_plus_one", "resultant", "resultant",
     {"polys": ["x^4+1", "x^2+1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_parameter_constants", "resultant", "resultant",
     {"polys": ["x^2+a", "x^2+b"], "vars": ["x", "a", "b"]}, "core"),
    (CUR, "resultant_unit_circle_difference", "resultant", "resultant",
     {"polys": ["x^2+y^2-1", "x^2-y^2"], "vars": ["x", "y"]}, "core"),
    (CUR, "resultant_cubic_pair_second", "resultant", "resultant",
     {"polys": ["x^3-2*x+1", "x^3+x-1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_quartic_square", "resultant", "resultant",
     {"polys": ["x^4-2", "x^2-1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_quartic_linear_degree8", "resultant", "resultant",
     {"polys": ["x^4+y^4", "x^2-y"], "vars": ["x", "y"]}, "frontier"),
    (SPM, "test_dixon_resultant_init", "resultant", "resultant",
     {"polys": ["a*x+y", "x+b*y"], "vars": ["x", "a", "b", "y"]}, "core"),
    (SPM, "test_get_KSY_Dixon_resultant_example_one", "resultant", "resultant",
     {"polys": ["x^2-z^2", "x+y+z"], "vars": ["x", "y", "z"]}, "core"),
    (CUR, "resultant_four_squares", "resultant", "resultant",
     {"polys": ["x^2+1", "x^2-1"], "vars": ["x"]}, "core"),
    (CUR, "resultant_two_and_minus_two", "resultant", "resultant",
     {"polys": ["x^2-2", "x^2+2"], "vars": ["x"]}, "core"),
    (CUR, "resultant_conjugate_quadratics", "resultant", "resultant",
     {"polys": ["x^2+2*x+2", "x^2-2*x+2"], "vars": ["x"]}, "core"),
    (CUR, "resultant_quartic_plus_four", "resultant", "resultant",
     {"polys": ["x^2-4", "x^2+4"], "vars": ["x"]}, "core"),
]

# Candidates that the gate must reject; they document the filter.  Each row is
# (suite_module, test, domain, op, inputs, expected bucket).
REJECTED = [
    (SPP, "test_factor", "factor", "factor", {"expr": "sin(x^2+x)+x"},
     "not a polynomial"),
    (SPP, "test_factor", "factor", "factor", {"expr": "sqrt(3*x^2-3)"},
     "not a polynomial"),
    (SPP, "test_factor", "factor", "factor_list", {"expr": "(2*x)^y"},
     "not a polynomial"),
    (SPP, "test_cancel", "poly", "cancel",
     {"expr": "Piecewise(((x^2-1)/(x+1), x>1), ((x+2)/(x^2+2*x), True))"},
     "out-of-scope"),
    (SPP, "test_cancel", "poly", "cancel",
     {"expr": "Matrix([[1,2],[3,4]])+7"}, "out-of-scope"),
    (SPP, "test_gcd", "gcd", "gcd", {"polys": ["8", "6"], "vars": ["x"]},
     "constant"),
    (SPP, "test_resultant", "resultant", "resultant",
     {"polys": ["4", "2"], "vars": ["x"]}, "constant"),
    (SPP, "test_factor", "factor", "factor", {"expr": "x^11+x+1"},
     "degree"),
    (SPP, "test_factor", "factor", "factor", {"expr": "sqrt(x*y)"},
     "not a polynomial"),
    (SPP, "test_factor", "factor", "factor", {"expr": "(y*x^2-y)^i"},
     "ambiguous"),
    # Exotic constructs the Zym scope excludes; filtered before any oracle.
    (CUR, "reject_filter_bessel", "factor", "factor",
     {"expr": "besselj(0,x)+x"}, "special function"),
    (CUR, "reject_filter_hyper", "factor", "factor",
     {"expr": "hyper((1,2),(3,),x)"}, "special function"),
    (CUR, "reject_filter_rootof", "factor", "factor",
     {"expr": "RootOf(x^2-2,0)+x"}, "RootOf"),
    (CUR, "reject_filter_integral", "factor", "factor",
     {"expr": "Integral(exp(x),x)"}, "inert"),
    (CUR, "reject_filter_sum", "factor", "factor",
     {"expr": "Sum(1/k^2,(k,1,n))"}, "inert"),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def _provenance(spec, test):
    suite, module = spec
    return c.prov(suite, module, test)


def _input_texts(inputs: dict):
    texts = []
    if "expr" in inputs:
        texts.append(("expr", inputs["expr"]))
    for i, poly in enumerate(inputs.get("polys", [])):
        texts.append(("polys[%d]" % i, poly))
    return texts


def _scope_bucket(message: str) -> str:
    low = message.lower()
    if "piecewise" in low:
        return "out-of-scope: Piecewise"
    if "rootof" in low:
        return "out-of-scope: RootOf"
    if any(
        cls in message
        for cls in ("Integral", "Sum", "Product", "Derivative", "Limit")
    ):
        return "out-of-scope: inert calculus"
    if "special function" in low:
        return "out-of-scope: special function"
    if "relation" in low or "equality" in low:
        return "out-of-scope: relation"
    if (
        "matrix" in low
        or "not valid in zym" in low
        or "comma" in low
        or "character" in low
        or "list" in low
    ):
        return "out-of-scope: matrix/non-scalar syntax"
    if "ambiguous" in low or "parsed as a constant" in low:
        return "out-of-scope: ambiguous symbol"
    if "zoo" in low or "nan" in low or "non-finite" in low:
        return "out-of-scope: non-finite"
    return "out-of-scope: other"


def _degree_budget(op: str, text: str, tier: str, variables):
    """Best-effort degree check for expand/cancel; None means 'not checked'."""
    limit = DEGREE_LIMIT.get(tier, 6)
    try:
        expr = c.sympify_zym(text)
        free = sorted(expr.free_symbols, key=lambda s: s.name)
        if variables:
            syms = [sp.Symbol(v) for v in variables]
        else:
            syms = free
        if op == "cancel":
            numer, denom = sp.fraction(sp.together(expr))
            polys = [sp.Poly(sp.expand(numer), *syms), sp.Poly(sp.expand(denom), *syms)]
        else:
            polys = [sp.Poly(expr, *syms)]
    except Exception:
        return None
    for poly in polys:
        if poly.total_degree() > limit:
            return "degree %d exceeds %d" % (poly.total_degree(), limit)
    return ""


def _coeff_too_large(poly) -> bool:
    for coeff in poly.coeffs():
        try:
            if coeff.is_Integer and abs(int(coeff)) > COEFF_LIMIT:
                return True
        except Exception:
            continue
    return False


def _polynomial_gate(op: str, inputs: dict, tier: str):
    """Polynomial + degree gate for factor/factor_list/gcd/resultant."""
    variables = inputs.get("vars")
    declared = set(variables) if variables else None
    polys = []
    for label, text in _input_texts(inputs):
        try:
            expr = c.sympify_zym(text)
        except c.ScopeError as exc:
            return ("out-of-scope: other", "%s: %s" % (label, exc))
        if declared is not None:
            extra = {s.name for s in expr.free_symbols} - declared
            if extra:
                return ("schema", "%s uses symbols outside vars: %s" % (label, sorted(extra)))
            syms = [sp.Symbol(v) for v in variables]
        else:
            syms = sorted(expr.free_symbols, key=lambda s: s.name)
        try:
            poly = sp.Poly(expr, *syms)
        except Exception:
            return ("not a polynomial", "%s is not a polynomial over Q" % label)
        polys.append(poly)

    if op in ("gcd", "resultant") and all(poly.total_degree() == 0 for poly in polys):
        return ("constant", "%s inputs are both constants" % op)
    if op == "resultant" and variables:
        target = sp.Symbol(variables[0])
        if all(target not in poly.free_symbols for poly in polys):
            return ("constant", "eliminated variable does not occur")

    limit = DEGREE_LIMIT.get(tier, 6)
    for poly in polys:
        if poly.total_degree() > limit:
            return (
                "degree",
                "total degree %d exceeds %d" % (poly.total_degree(), limit),
            )
        if _coeff_too_large(poly):
            return ("coefficient", "integer coefficient exceeds %d" % COEFF_LIMIT)
    return None


def gate(domain: str, op: str, inputs: dict, tier: str):
    """Return (bucket, message) if the candidate must be filtered, else None."""
    schema = c.validate_inputs(op, inputs)
    text_problems = []
    for label, text in _input_texts(inputs):
        if not isinstance(text, str):
            continue
        try:
            text_problems.extend(
                "%s: %s" % (label, problem) for problem in c.scope_violations(text)
            )
        except Exception as exc:  # pragma: no cover - defensive
            text_problems.append("%s: %s" % (label, exc))
    if schema or text_problems:
        message = "; ".join(list(dict.fromkeys(schema + text_problems)))
        return (_scope_bucket(message), message)

    if op in ("factor", "factor_list", "gcd", "resultant"):
        return _polynomial_gate(op, inputs, tier)

    for label, text in _input_texts(inputs):
        reason = _degree_budget(op, text, tier, inputs.get("vars"))
        if reason:
            return ("degree", "%s: %s" % (label, reason))
    return None


def build():
    accepted = []
    skipped = Counter()
    skipped_messages = Counter()
    provenance = Counter()
    buckets_by_rejected = Counter()

    for spec, test, domain, op, inputs, tier in CASES:
        reason = gate(domain, op, inputs, tier)
        if reason is not None:
            bucket, message = reason
            skipped[bucket] += 1
            skipped_messages["%s | %s" % (bucket, message)] += 1
            continue
        case = c.Case(
            domain=domain,
            source=_provenance(spec, test),
            op=op,
            inputs=inputs,
            tier=tier,
        )
        accepted.append(case)
        provenance[spec[0]] += 1

    # Verify that every documented rejection really is rejected.
    for spec, test, domain, op, inputs, expected_bucket in REJECTED:
        reason = gate(domain, op, inputs, tier="core")
        if reason is None:
            raise SystemExit(
                "REJECTED candidate unexpectedly passed the gate: %s %s" % (op, inputs)
            )
        bucket, _message = reason
        if expected_bucket not in bucket:
            raise SystemExit(
                "REJECTED candidate %s %s filtered as %r, expected %r"
                % (op, inputs, bucket, expected_bucket)
            )
        buckets_by_rejected[bucket] += 1
        provenance[spec[0]] += 0  # rejected rows are not emitted

    return accepted, skipped, skipped_messages, provenance, buckets_by_rejected


def main() -> int:
    accepted, skipped, skipped_messages, provenance, rejected_buckets = build()
    unique, duplicates = c.dedupe_cases(accepted)

    out = os.path.join(HARNESS, "cases_raw", "poly.jsonl")
    c.emit_jsonl(out, unique)

    domain_counts = Counter(case.domain for case in unique)
    tier_counts = Counter(case.tier for case in unique)

    all_filtered = skipped + rejected_buckets
    print("poly curator: %d accepted, %d filtered, %d duplicates" % (
        len(accepted), sum(all_filtered.values()), len(duplicates)))
    print("filtered candidates by gate reason:")
    if all_filtered:
        for bucket, count in all_filtered.most_common():
            print("  %4d x %s" % (count, bucket))
    else:
        print("  none")
    print("  (of which documented rejects exercised by the gate: %d)"
          % sum(rejected_buckets.values()))
    if skipped_messages:
        print("first filtered messages:")
        for message, count in skipped_messages.most_common(6):
            print("  %4d x %s" % (count, message))
    if duplicates:
        print("duplicates dropped by (op, canonical inputs):")
        for duplicate, original in duplicates[:10]:
            print("  %s %s == %s" % (duplicate.op, duplicate.inputs, original.id))
    print("cases by domain: poly=%d factor=%d gcd=%d resultant=%d" % (
        domain_counts.get("poly", 0),
        domain_counts.get("factor", 0),
        domain_counts.get("gcd", 0),
        domain_counts.get("resultant", 0),
    ))
    print("tiers: core=%d frontier=%d" % (
        tier_counts.get("core", 0), tier_counts.get("frontier", 0)))
    print("provenance suites: %s" % ", ".join(
        "%s=%d" % (suite, count) for suite, count in sorted(provenance.items()) if count))
    print("wrote %d cases to %s" % (len(unique), out))

    # Verify the emitted JSONL parses and every record revalidates.
    back = c.read_jsonl(out)
    if len(back) != len(unique):
        raise SystemExit("JSONL round-trip failed: %d records vs %d cases" % (
            len(back), len(unique)))
    for record in back:
        c.normalize_raw_case(record)
    print("verified: %d JSONL records parse and revalidate" % len(back))
    return 0


if __name__ == "__main__":
    sys.exit(main())
