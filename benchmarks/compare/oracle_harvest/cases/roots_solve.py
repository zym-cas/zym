#!/usr/bin/env python3
"""Curator module for the ``roots_solve`` group: ``solve``, ``groebner``,
``nroots``.

Run it to materialise ``cases_raw/roots_solve.jsonl``:

    python3 cases/roots_solve.py

Sources
-------
* ``sympy:`` cases are pure mathematical expression strings taken from the
  BSD-3-Clause SymPy test modules named in ``SYMPY_CASES``
  (``solvers/tests/test_solvers.py``, ``solvers/tests/test_polysys.py``,
  ``polys/tests/test_polyroots.py``, ``polys/tests/test_groebnertools.py``).
  Only the mathematical input is used; expected results come from oracle
  consensus at harvest time.
* ``curated:`` cases are hand-written textbook systems (Katsura, cyclic,
  circle/hyperbola, ...) or classical polynomial choices.  The Katsura
  standard systems follow Zym's own fixture definitions in
  ``benchmarks/compare/harnesses/msolve/run`` (``g_katsura_std``); no source
  or test file of a GPL/LGPL/source-available engine was read.
* ``POOL_REJECTS`` feeds constructs that are deliberately outside Zym's
  scope through the same authoring filter, so the printed skipped counter
  records *why* they were dropped instead of hiding the decision.

Authoring filter
----------------
Every candidate is validated with :mod:`common` (schema, Zym infix, scope
filter) and then with SymPy: the solve/roots solution set, the nroots
polynomial and the Groebner basis must all be representable in Zym's scope.
A candidate whose expected result needs ``RootOf``/``LambertW``/``Piecewise``
or that has no closed form is skipped with a counted reason.  The module
never calls the harvest itself and does not query any second oracle.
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

S_SOLVERS = "solvers/tests/test_solvers.py"
S_POLYSYS = "solvers/tests/test_polysys.py"
P_POLYROOTS = "polys/tests/test_polyroots.py"
P_GROEBNER = "polys/tests/test_groebnertools.py"

# (expr, var, tier, module, test)
SYMPY_SOLVE = [
    ("3*x-2", "x", "core", S_SOLVERS, "test_solve_polynomial1"),
    ("x^2-1", "x", "core", S_SOLVERS, "test_solve_polynomial1"),
    ("x-y^3", "x", "core", S_SOLVERS, "test_solve_polynomial1"),
    ("x^3-15*x-4", "x", "core", S_SOLVERS, "test_solve_polynomial1"),
    ("(x^2-1)^2-a", "x", "frontier", S_SOLVERS, "test_solve_polynomial1"),
    ("sqrt(x)-2", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_1a"),
    ("x^(1/4)-2", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_1a"),
    ("sqrt(x)+x^(1/3)+x^(1/4)", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_1a"),
    ("4*x*(1-a*sqrt(x))", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_1b"),
    ("x*(x^(1/3)-3)", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_1b"),
    ("x+1/x-1", "x", "core", S_SOLVERS, "test_solve_polynomial_cv_2"),
    ("(x-y^3)/(y^2*sqrt(1-y^2))", "x", "core", S_SOLVERS, "test_solve_rational"),
    ("x^2-y^2", "x", "core", S_SOLVERS, "test_solve_nonlinear"),
    ("exp(x)-3", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("(a*x+b)*(exp(x)-3)", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("log(x)-3", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("sqrt(3*x)-4", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("(2*x+8)*(8+exp(x))", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("2*log(3*x+4)-3", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("exp(x)+1", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("y-b*x/(a+x)", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("y-b*exp(a/x)", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("y-b/(1+a*x)", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("y-a*x^b", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("z^x-y", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("2^x-10", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("sin(x+pi/6)", "x", "core", S_SOLVERS, "test_solve_transcendental"),
    ("x*(1-5/x)", "x", "core", S_SOLVERS, "test_issue_4793"),
    ("x+sqrt(x)-2", "x", "core", S_SOLVERS, "test_issue_4793"),
    ("x^2+x+sin(y)^2+cos(y)^2-1", "x", "core", S_SOLVERS, "test_issue_4793"),
    ("exp(x)-y", "x", "core", S_SOLVERS, "test_issue_4793"),
    ("2*x/(x+2)-1", "x", "core", S_SOLVERS, "test_PR1964"),
    ("sqrt(x)+sqrt(sqrt(x))-4", "x", "frontier", S_SOLVERS, "test_PR1964"),
    ("exp(x/y)*exp(-z/y)-2", "y", "core", S_SOLVERS, "test_PR1964"),
    ("atan(x)-1", "x", "core", S_SOLVERS, "test_issue_4671_4463_4467"),
    ("1-log(a+4*x^2)", "x", "core", S_SOLVERS, "test_issue_4671_4463_4467"),
    ("3-(sinh(a*x)+cosh(a*x))", "x", "core", S_SOLVERS, "test_issue_4671_4463_4467"),
    ("sqrt(x^2-1)-2", "x", "core", S_SOLVERS, "test_issue_4671_4463_4467"),
    ("4^(2*x^2+2*x)-8", "x", "core", S_SOLVERS, "test_issue_7228"),
    ("log(x-3)+log(x+3)", "x", "core", S_SOLVERS, "test_issue_7190"),
    ("-a*x+2*x*log(x)", "x", "core", S_SOLVERS, "test_issue_4463"),
    ("x^2*z^2-z^2*y^2", "x", "core", S_SOLVERS, "test_issue_4793"),
    ("tanh(x-1)*tanh(x+1)+1", "x", "core", S_SOLVERS, "test_issue_6056"),
    ("sinh(x)+tanh(x)", "x", "core", S_SOLVERS, "test_rewrite_trig"),
    ("x^2+E", "x", "core", S_SOLVERS, "test_issue_11538"),
    ("(1-x-I)^4", "x", "core", S_SOLVERS, "test_issue_17454"),
    ("2*x+sqrt(2*x^2)-21", "x", "frontier", S_SOLVERS, "test_issue_21852"),
    ("x*log(x-1)", "x", "core", S_SOLVERS, "test_issue_27062"),
    ("1+1/(x-1)", "x", "core", S_SOLVERS, "test_issue_9567"),
    ("x^(x+1/2)-4*sqrt(2)", "x", "frontier", S_SOLVERS, "test_issue_15731"),
    ("x^(2/x)-2", "x", "frontier", S_SOLVERS, "test_issue_15731"),
    ("(x/2)^(2/x)-sqrt(2)", "x", "frontier", S_SOLVERS, "test_issue_15731"),
    ("b^x-b^2", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("I^x+1", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("(1+I)^x-2*I", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("(sqrt(2)+sqrt(3))^x-(2*sqrt(6)+5)^(1/3)", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("sqrt(2)^x-sqrt(sqrt(2))", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("b^x-1/b", "x", "core", S_SOLVERS, "test_issue_15731"),
    ("2^x+4^x", "x", "core", S_SOLVERS,
     "test_issues_6819_6820_6821_6248_8692_25777_25779"),
    ("x/(x-2)", "x", "core", S_SOLVERS, "test_solve_rejects_nonfinite_denominator"),
]

# (expr, var, tier, module, test)
SYMPY_ROOTS = [
    ("2*x^2+3*x", "x", "core", P_POLYROOTS, "test_roots_quadratic"),
    ("2*x^2+3", "x", "core", P_POLYROOTS, "test_roots_quadratic"),
    ("2*x^2+4*x+3", "x", "core", P_POLYROOTS, "test_roots_quadratic"),
    ("x^2+(-y^2-2)*x+y^2+1", "x", "core", P_POLYROOTS, "test_roots_quadratic"),
    ("sqrt(2)*x^2-1", "x", "core", P_POLYROOTS, "test_roots_quadratic"),
    ("I*x^4+x^2+I", "x", "frontier", P_POLYROOTS, "test_issue_7724"),
    ("x^6+3*x^3+2", "x", "core", P_POLYROOTS, "test_issue_8289"),
    ("((x-1)^2+1)*((x-1)^2+2)*(x-1)", "x", "core", P_POLYROOTS, "test_issue_14291"),
    ("x^4+10*x^2+1", "x", "core", P_POLYROOTS, "test_issue_14291"),
    ("2*x^3", "x", "core", P_POLYROOTS, "test_roots_cubic"),
    ("x^3-3*x^2+3*x-1", "x", "core", P_POLYROOTS, "test_roots_cubic"),
    ("x^3-y", "x", "core", P_POLYROOTS, "test_roots_cubic"),
    ("x^3+1", "x", "core", P_POLYROOTS, "test_roots_cubic"),
    ("2*x^3-3*x^2-3*x-1", "x", "core", P_POLYROOTS, "test_roots_cubic"),
    ("x^4", "x", "core", P_POLYROOTS, "test_roots_quartic"),
    ("x^4+x^3", "x", "core", P_POLYROOTS, "test_roots_quartic"),
    ("x^4-x^3", "x", "core", P_POLYROOTS, "test_roots_quartic"),
    ("x^4+x", "x", "core", P_POLYROOTS, "test_roots_quartic"),
    ("(x-2)*(x+3)*(x-4)", "x", "core", P_POLYROOTS, "test_roots0"),
    ("2*x+1", "x", "core", P_POLYROOTS, "test_roots0"),
    ("(2*x+1)^2", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^4-1", "x", "core", P_POLYROOTS, "test_roots0"),
    ("(2*x-3)^2", "x", "core", P_POLYROOTS, "test_roots0"),
    ("(2*x-3)^3", "x", "core", P_POLYROOTS, "test_roots0"),
    ("(a*x-b)^5", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^2+(-a-1)*x+a", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^4-2*x^2+1", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^6-4*x^4+4*x^3-x^2", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^3+2*x^2+4*x+8", "x", "core", P_POLYROOTS, "test_roots0"),
    ("(x^2-x)*(x^3+2*x^2+4*x+8)", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^3+x^2-x+1", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^4+x^3+x^2+x+1", "x", "core", P_POLYROOTS, "test_roots0"),
    ("x^6-x^5+x^4-x^3+x^2-x+1", "x", "frontier", P_POLYROOTS, "test_roots0"),
    ("x^3+40*x+64", "x", "frontier", P_POLYROOTS, "test_roots0"),
    ("x^3-2*x^2+6*sqrt(2)*x^2-8*sqrt(2)*x+23*x-14+14*sqrt(2)", "x", "core",
     P_POLYROOTS, "test_roots0"),
    ("(x+sqrt(2))^3-7", "x", "core", P_POLYROOTS, "test_roots0"),
    ("41*x^5+29*sqrt(2)*x^5-153*x^4-108*sqrt(2)*x^4+175*x^3+125*sqrt(2)*x^3"
     "-45*x^2-30*sqrt(2)*x^2-26*sqrt(2)*x-26*x+24", "x", "frontier",
     P_POLYROOTS, "test_roots0"),
    ("(7+5*sqrt(2))*x^3+(-6-4*sqrt(2))*x^2+(-sqrt(2)-1)*x+2", "x", "core",
     P_POLYROOTS, "test_roots0"),
    ("x^2-2*x+1", "x", "core", P_POLYROOTS, "test_roots_strict"),
    ("a*x^3+(a+1)^5", "x", "frontier", P_POLYROOTS, "test_issue_22768"),
    ("x^3+2*x^2+8", "x", "core", P_POLYROOTS, "test_roots_slow"),
    # validated but not found verbatim in these modules -> added as curated
]

# (polys, vars, order, tier, module, test)
SYMPY_GROEBNER = [
    # polys/tests/test_groebnertools.py, helper _do_test_groebner
    (["x^2+2*x*y^2", "x*y+2*y^3-1"], ["x", "y"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["2*x^2*y+y^2", "2*x^3+x*y-1"], ["y", "x"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["x-z^2", "y-z^3"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["x^3-2*x*y", "x^2*y+x-2*y^2"], ["x", "y"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["-x^2+y", "-x^3+z"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["-x^2+z", "-x^3+y"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["x-y^2", "-y^3+z"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["-y^2+z", "x-y^3"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["y-z^2", "x-z^3"], ["x", "y", "z"], "grevlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["4*x^2*y^2+4*x*y+1", "x^2+y^2-1"], ["x", "y"], "grevlex", "frontier",
     P_GROEBNER, "_do_test_groebner"),
    (["x-z^2", "y-z^3"], ["x", "y", "z"], "grlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["x^3-2*x*y", "x^2*y+x-2*y^2"], ["x", "y"], "grlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["x-y^2", "-y^3+z"], ["x", "y", "z"], "grlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["-y^2+z", "x-y^3"], ["x", "y", "z"], "grlex", "core", P_GROEBNER, "_do_test_groebner"),
    (["4*x^2*y^2+4*x*y+1", "x^2+y^2-1"], ["x", "y"], "grlex", "core",
     P_GROEBNER, "_do_test_groebner"),
    (["x^2+2*x*y^2", "x*y+2*y^3-1"], ["x", "y"], "lex", "core", P_GROEBNER, "_do_test_groebner"),
    (["2*x^2*y+y^2", "2*x^3+x*y-1"], ["y", "x"], "lex", "core", P_GROEBNER, "_do_test_groebner"),
    (["-x^2+z", "-x^3+y"], ["x", "y", "z"], "lex", "core", P_GROEBNER, "_do_test_groebner"),
    # benchmark helpers
    (["x^3+x+1", "y^2+y+1", "(x+y)*z-(x^2+y)"], ["x", "y", "z"], "grevlex",
     "frontier", P_GROEBNER, "_do_test_benchmark_minpoly"),
    (["x^3+x+1", "y^2+y+1", "(x+y)*z-(x^2+y)"], ["x", "y", "z"], "grlex",
     "core", P_GROEBNER, "_do_test_benchmark_minpoly"),
    (["x0+2*x1+2*x2-1", "x0^2+2*x1^2+2*x2^2-x0", "2*x0*x1+2*x1*x2-x1"],
     ["x0", "x1", "x2"], "grevlex", "core", P_GROEBNER, "_do_test_benchmark_katsura_3"),
    (["x0+2*x1+2*x2-1", "x0^2+2*x1^2+2*x2^2-x0", "2*x0*x1+2*x1*x2-x1"],
     ["x0", "x1", "x2"], "grlex", "core", P_GROEBNER, "_do_test_benchmark_katsura_3"),
    (["x0+2*x1+2*x2+2*x3-1", "x0^2+2*x1^2+2*x2^2+2*x3^2-x0",
      "2*x0*x1+2*x1*x2+2*x2*x3-x1", "x1^2+2*x0*x2+2*x1*x3-x2"],
     ["x0", "x1", "x2", "x3"], "grevlex", "frontier", P_GROEBNER,
     "_do_test_benchmark_katsura_4"),
    (["a+b+c+d", "a*b+a*d+b*c+b*d", "a*b*c+a*b*d+a*c*d+b*c*d", "a*b*c*d-1"],
     ["a", "b", "c", "d"], "grevlex", "frontier", P_GROEBNER,
     "_do_test_benchmark_cyclic_4"),
    # solvers/tests/test_polysys.py
    (["y-x^2", "y+x^2"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x*y-2*y", "2*y^2-x^2"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["y-x^2", "y+x^2+1"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x^2+y+z-1", "x+y^2+z-1", "x+y+z^2-1"], ["x", "y", "z"], "grevlex", "core",
     S_POLYSYS, "test_solve_poly_system"),
    (["x+x*y-3", "y+x*y-4"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x^2-y^2", "x-1"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["2*x-3", "3*y/2-2*x", "z-5*y"], ["x", "y", "z"], "grevlex", "core",
     S_POLYSYS, "test_solve_poly_system"),
    (["x^2+y^2-2", "y^2-1"], ["x", "y"], "grevlex", "core", S_POLYSYS, "test_solve_biquadratic"),
    (["x^2+y^2-1", "x^2-x+y^2-1"], ["x", "y"], "grevlex", "core", S_POLYSYS,
     "test_solve_biquadratic"),
    (["y-x^2", "y+x^2"], ["x", "y"], "grlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x*y-2*y", "2*y^2-x^2"], ["x", "y"], "grlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x^2+y+z-1", "x+y^2+z-1", "x+y+z^2-1"], ["x", "y", "z"], "grlex", "core",
     S_POLYSYS, "test_solve_poly_system"),
    (["x+x*y-3", "y+x*y-4"], ["x", "y"], "grlex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["y-x^2", "y+x^2"], ["x", "y"], "lex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["x*y-2*y", "2*y^2-x^2"], ["x", "y"], "lex", "core", S_POLYSYS, "test_solve_poly_system"),
    (["2*x-3", "3*y/2-2*x", "z-5*y"], ["x", "y", "z"], "lex", "core",
     S_POLYSYS, "test_solve_poly_system"),
    (["x^2+y^2-2", "y^2-1"], ["x", "y"], "lex", "core", S_POLYSYS, "test_solve_biquadratic"),
    (["x^2+y^2-1", "x^2-x+y^2-1"], ["x", "y"], "lex", "core", S_POLYSYS,
     "test_solve_biquadratic"),
]

# (expr, var, tier, module, test)
SYMPY_NROOTS = [
    ("x^5+3*x+1", "x", "core", P_POLYROOTS, "test_nroots2"),
    ("-1936-5056*x-7592*x^2+2704*x^3-49*x^4", "x", "core", P_POLYROOTS, "test_roots_mixed"),
]

# (domain, op, inputs, tier, note)
CURATED_CASES = [
    # --- solve: classical cubics whose Cardano forms are not in the tests ---
    ("solve", "solve", {"expr": "x^3-3*x+1", "var": "x"}, "core",
     "Cubic with three real roots (minimal polynomial of 2cos(2pi/9))"),
    ("solve", "solve", {"expr": "x^3+x^2-2*x-1", "var": "x"}, "core",
     "Cubic factor of the 7th cyclotomic polynomial"),
    ("solve", "solve", {"expr": "x^3-2*x-5", "var": "x"}, "core",
     "Classic cubic with one real and two complex roots"),
    # --- roots: classical root structures ---
    ("solve", "roots", {"expr": "x^3-2", "var": "x"}, "core",
     "Binomial cubic: real cube root times the cube roots of unity"),
    ("solve", "roots", {"expr": "x^4-4*x^2+1", "var": "x"}, "core",
     "Biquadratic with nested square roots 2 +/- sqrt(3)"),
    ("solve", "roots", {"expr": "(x^2+1)^2", "var": "x"}, "core",
     "Two double imaginary roots, unit one"),
    ("solve", "roots", {"expr": "x^5-1", "var": "x"}, "core",
     "Fifth roots of unity in radicals"),
    ("solve", "roots", {"expr": "2*x^4-3*x^2+1", "var": "x"}, "core",
     "Even quartic with rational and irrational roots, unit two"),
    ("solve", "roots", {"expr": "x^6-1", "var": "x"}, "core",
     "Sixth roots of unity including the primitive cube roots"),
    # --- groebner: textbook geometric systems ---
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x*y-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Circle and rectangular hyperbola (no real intersection)"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x-y"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Unit circle cut by the diagonal"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-25", "x-y-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Circle of radius five and a shifted diagonal"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x^2+2*y^2-1"],
                              "vars": ["x", "y"], "order": "grevlex"}, "core",
     "Intersection of two ellipses with the same constant term"),
    ("groebner", "groebner", {"polys": ["x*y-1", "x+y-3"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Hyperbola and a line, symmetric in x and y"),
    ("groebner", "groebner", {"polys": ["x^2-y", "y^2-x"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Symmetric parabolas x^2=y and y^2=x"),
    ("groebner", "groebner", {"polys": ["x^2-2", "y^2-3"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Separable system with irrational coordinates"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x*y"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Circle meeting the coordinate axes"),
    ("groebner", "groebner", {"polys": ["x^3-y", "y^3-x"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Cubic analogue of the symmetric parabola system"),
    ("groebner", "groebner", {"polys": ["x*y-z", "y*z-x", "z*x-y"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Cyclic three-variable product system"),
    ("groebner", "groebner", {"polys": ["x^2+y^2+z^2-1", "x-y", "y-z"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Sphere cut by two coordinate planes"),
    ("groebner", "groebner", {"polys": ["x*y-2", "y*z-3", "z*x-5"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Pairwise product system with distinct constants"),
    ("groebner", "groebner", {"polys": ["x^2*y-1", "x*y^2-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Symmetric monomial system with unit products"),
    ("groebner", "groebner", {"polys": ["x^3+y^3-1", "x*y-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Sum of cubes constrained by a unit product"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x^2+y^2-2*x"],
                              "vars": ["x", "y"], "order": "grevlex"}, "core",
     "Two circles tangent at a point"),
    ("groebner", "groebner", {"polys": ["x*y*z-1", "x+y+z-3", "x*y+y*z+z*x-3"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Cyclic three system normalised to unit sum"),
    ("groebner", "groebner", {"polys": ["x^2-y*z", "y^2-x*z", "z^2-x*y"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Symmetric quadratic cross system"),
    ("groebner", "groebner", {"polys": ["x*y-z^2", "y*z-x^2", "z*x-y^2"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Cyclic quadratic monomial system"),
    ("groebner", "groebner", {"polys": ["x^2-x*y-1", "y^2-x-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Two coupled quadratic recurrences"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-4", "x*y-1"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core",
     "Circle of radius two and a unit hyperbola"),
    ("groebner", "groebner", {"polys": ["x+y+z", "x*y+y*z+z*x", "x*y*z-1"],
                              "vars": ["x", "y", "z"], "order": "grevlex"}, "core",
     "Cyclic three product system, elementary symmetric form"),
    ("groebner", "groebner", {"polys": ["a+2*b+2*c-1", "2*a*b+2*b*c-b",
                                        "b^2+2*a*c-c"],
                              "vars": ["a", "b", "c"], "order": "grevlex"}, "core",
     "Katsura(2) system from the Zym msolve harness fixture g_katsura_std"),
    ("groebner", "groebner", {"polys": ["a+2*b+2*c+2*d-1", "2*a*b+2*b*c+2*c*d-b",
                                        "b^2+2*a*c+2*b*d-c", "2*a*d+2*b*c-d"],
                              "vars": ["a", "b", "c", "d"], "order": "grevlex"},
     "frontier", "Katsura(3) system from the Zym msolve harness fixture g_katsura_std"),
    # --- additional order variants that exercise order sensitivity ---
    ("groebner", "groebner", {"polys": ["x+y+z", "x*y+y*z+z*x", "x*y*z-1"],
                              "vars": ["x", "y", "z"], "order": "grlex"}, "core",
     "Cyclic three elementary symmetric system under graded lex"),
    ("groebner", "groebner", {"polys": ["x*y-z", "y*z-x", "z*x-y"],
                              "vars": ["x", "y", "z"], "order": "grlex"}, "core",
     "Cyclic three product system under graded lex"),
    ("groebner", "groebner", {"polys": ["x^2+y^2+z^2-1", "x-y", "y-z"],
                              "vars": ["x", "y", "z"], "order": "grlex"}, "core",
     "Sphere cut by two coordinate planes under graded lex"),
    ("groebner", "groebner", {"polys": ["x*y-2", "y*z-3", "z*x-5"],
                              "vars": ["x", "y", "z"], "order": "grlex"}, "core",
     "Pairwise product system under graded lex"),
    ("groebner", "groebner", {"polys": ["x^3+y^3-1", "x*y-1"], "vars": ["x", "y"],
                              "order": "grlex"}, "core",
     "Sum of cubes constrained by a unit product under graded lex"),
    ("groebner", "groebner", {"polys": ["x*y*z-1", "x+y+z-3", "x*y+y*z+z*x-3"],
                              "vars": ["x", "y", "z"], "order": "grlex"}, "core",
     "Normalised cyclic three system under graded lex"),
    ("groebner", "groebner", {"polys": ["x*y-1", "x+y-3"], "vars": ["x", "y"],
                              "order": "lex"}, "core",
     "Hyperbola and line under lex order"),
    ("groebner", "groebner", {"polys": ["x^2+y^2-1", "x^2+y^2-2*x"],
                              "vars": ["x", "y"], "order": "lex"}, "core",
     "Tangent circles under lex order"),
    # --- nroots: classical polynomials with well separated roots ---
    ("nroots", "nroots", {"expr": "x^2-2", "var": "x"}, "core",
     "Square root of two"),
    ("nroots", "nroots", {"expr": "x^2+1", "var": "x"}, "core",
     "The imaginary unit pair"),
    ("nroots", "nroots", {"expr": "x^2-3", "var": "x"}, "core",
     "Square root of three"),
    ("nroots", "nroots", {"expr": "x^2+3", "var": "x"}, "core",
     "Pure imaginary pair from a negative discriminant"),
    ("nroots", "nroots", {"expr": "x^2-x-1", "var": "x"}, "core",
     "Golden ratio pair"),
    ("nroots", "nroots", {"expr": "x^2+x-1", "var": "x"}, "core",
     "Golden ratio pair with opposite signs"),
    ("nroots", "nroots", {"expr": "2*x^2-3*x+1", "var": "x"}, "core",
     "Rational roots of a non-monic quadratic"),
    ("nroots", "nroots", {"expr": "x^3-2", "var": "x"}, "core",
     "Real cube root and a complex conjugate pair"),
    ("nroots", "nroots", {"expr": "x^3+2", "var": "x"}, "core",
     "Negative cube root and a complex conjugate pair"),
    ("nroots", "nroots", {"expr": "x^3+x+1", "var": "x"}, "core",
     "Cubic with one real and one complex pair"),
    ("nroots", "nroots", {"expr": "x^3-3*x+1", "var": "x"}, "core",
     "Trigonometric cubic with three real roots"),
    ("nroots", "nroots", {"expr": "x^3+x^2-2*x-1", "var": "x"}, "core",
     "Cubic with roots 2cos(2pi/7), 2cos(4pi/7), 2cos(6pi/7)"),
    ("nroots", "nroots", {"expr": "x^3-3*x^2+3*x-2", "var": "x"}, "core",
     "Shifted unit cube root"),
    ("nroots", "nroots", {"expr": "2*x^3-3*x+1", "var": "x"}, "core",
     "Non-monic cubic with three real roots"),
    ("nroots", "nroots", {"expr": "x^4-1", "var": "x"}, "core",
     "Fourth roots of unity"),
    ("nroots", "nroots", {"expr": "x^4+1", "var": "x"}, "core",
     "Primitive eighth roots of unity"),
    ("nroots", "nroots", {"expr": "x^4+x^3+x^2+x+1", "var": "x"}, "core",
     "Fifth roots of unity other than one"),
    ("nroots", "nroots", {"expr": "x^4-10*x^2+1", "var": "x"}, "core",
     "Biquadratic with four real roots"),
    ("nroots", "nroots", {"expr": "x^4+10*x^2+1", "var": "x"}, "core",
     "Biquadratic with four imaginary roots"),
    ("nroots", "nroots", {"expr": "x^4-2*x^3-3*x^2+5*x-1", "var": "x"}, "core",
     "Quartic with four real irrational roots"),
    ("nroots", "nroots", {"expr": "x^4-4*x^2+x+1", "var": "x"}, "core",
     "Quartic with two real and two complex roots"),
    ("nroots", "nroots", {"expr": "x^4-x^3-4*x^2+4*x+1", "var": "x"}, "core",
     "Quartic with four real roots of mixed sign"),
    ("nroots", "nroots", {"expr": "x^4-3", "var": "x"}, "core",
     "Fourth roots of three"),
    ("nroots", "nroots", {"expr": "x^4+x^3-4*x^2-4*x+1", "var": "x"}, "core",
     "Quartic in four real roots"),
    ("nroots", "nroots", {"expr": "2*x^4-x^3-2*x^2+x+1", "var": "x"}, "core",
     "Quartic with a repeated-looking but distinct root pair"),
    ("nroots", "nroots", {"expr": "x^5-x-1", "var": "x"}, "core",
     "Classic quintic with one real root"),
    ("nroots", "nroots", {"expr": "x^5-5*x+1", "var": "x"}, "core",
     "Quintic with three real roots"),
    ("nroots", "nroots", {"expr": "x^5+x^4-1", "var": "x"}, "core",
     "Quintic with one real root"),
    ("nroots", "nroots", {"expr": "x^5+3*x^3+7", "var": "x"}, "core",
     "Real root and two complex pairs"),
    ("nroots", "nroots", {"expr": "x^5+2*x^4-x^3+x^2-3*x+1", "var": "x"}, "core",
     "Quintic with five distinct roots"),
    ("nroots", "nroots", {"expr": "x^5-2", "var": "x"}, "core",
     "Fifth roots of two"),
    ("nroots", "nroots", {"expr": "x^5+x+1", "var": "x"}, "core",
     "Quintic with one real root"),
    ("nroots", "nroots", {"expr": "x^5-2*x^4+x^3-x^2+x-1", "var": "x"}, "core",
     "Quintic with a real root and two complex pairs"),
    ("nroots", "nroots", {"expr": "2*x^5-3*x^4+x^3-2*x^2+x+1", "var": "x"}, "core",
     "Non-monic quintic with five distinct roots"),
    ("nroots", "nroots", {"expr": "x^5+x^4+x^3+x^2+x+1", "var": "x"}, "core",
     "Sixth roots of unity other than one"),
    ("nroots", "nroots", {"expr": "x^6-2", "var": "x"}, "core",
     "Sixth roots of two"),
    ("nroots", "nroots", {"expr": "x^6+1", "var": "x"}, "core",
     "Sixth roots of minus one"),
    ("nroots", "nroots", {"expr": "x^6-x-1", "var": "x"}, "core",
     "Sextic with two real roots"),
    ("nroots", "nroots", {"expr": "x^6+3*x^3+2", "var": "x"}, "core",
     "Factored sextic with two real and four complex roots"),
    ("nroots", "nroots", {"expr": "x^6-x^5+x^4-x^3+x^2-x+1", "var": "x"}, "core",
     "Fourteenth roots of unity other than the pair of one and minus one"),
    ("nroots", "nroots", {"expr": "x^6+x^5+x^4+x^3+x^2+x+1", "var": "x"}, "core",
     "Seventh roots of unity other than one"),
    ("nroots", "nroots", {"expr": "x^6-x^3-1", "var": "x"}, "core",
     "Sextic with two real roots"),
    ("nroots", "nroots", {"expr": "x^6-3", "var": "x"}, "core",
     "Sixth roots of three"),
    ("nroots", "nroots", {"expr": "x^6-4*x^5+2*x^4+3*x^3-x^2+x-1", "var": "x"}, "core",
     "Sextic with six distinct roots"),
    ("nroots", "nroots", {"expr": "2*x^6-3*x^5+x^4-2*x^3+5*x^2-x+1", "var": "x"}, "core",
     "Non-monic sextic with six distinct complex roots"),
    ("nroots", "nroots", {"expr": "x^6-2*x^5+3*x^4-4*x^3+5*x^2-6*x+7", "var": "x"},
     "core", "Sextic with six distinct complex roots in two clusters"),
    ("nroots", "nroots", {"expr": "x^6+x^5-x^4+x^3-x^2+x-1", "var": "x"}, "core",
     "Sextic with six distinct roots"),
    ("nroots", "nroots", {"expr": "x^6-2*x^4+x^2-3", "var": "x"}, "core",
     "Cubic in x^2 with six distinct roots"),
    ("nroots", "nroots", {"expr": "x^6+2*x^3-1", "var": "x"}, "core",
     "Quadratic in x^3 with two real and four complex roots"),
    ("nroots", "nroots", {"expr": "x^6-x^5-1", "var": "x"}, "core",
     "Sextic with two real roots"),
    ("nroots", "nroots", {"expr": "3*x^4-2*x^2+1", "var": "x"}, "core",
     "Even quartic with four complex roots"),
    ("nroots", "nroots", {"expr": "x^4+x^3+x^2+x-1", "var": "x"}, "core",
     "Quartic with two real and two complex roots"),
    ("nroots", "nroots", {"expr": "x^3-x^2-2*x+1", "var": "x"}, "core",
     "Cubic with three real roots"),
    ("nroots", "nroots", {"expr": "x^4-2*x^2-1", "var": "x"}, "core",
     "Biquadratic with two real and two imaginary roots"),
    ("nroots", "nroots", {"expr": "x^5-3*x^4+2*x^3+x^2-x+1", "var": "x"}, "core",
     "Quintic with five distinct roots"),
]

# Candidates fed through the authoring filter only to record why they are
# dropped (special functions, RootOf results, empty solution sets, parameters).
POOL_REJECTS = [
    ("solve", "solve", {"expr": "LambertW(x)-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "erf(x)-y", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "besselj(0,x)-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "gamma(x)-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "meijerg(((1,),(2,)),((3,),(4,)),x)-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "hyper((1,),(2,),x)-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "Piecewise((x,x>0),(0,True))", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "RootOf(x^5-x-1,0)", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "Integral(x,x)", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "Sum(k,(k,1,x))-5", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "x^5-x-1", "var": "x"}, "core"),
    ("solve", "solve", {"expr": "1/x", "var": "x"}, "core"),
    ("solve", "roots", {"expr": "x^5-x-1", "var": "x"}, "core"),
    ("solve", "roots", {"expr": "x^5+3*x+3", "var": "x"}, "core"),
    ("groebner", "groebner", {"polys": ["x^2-a", "y-x"], "vars": ["x", "y"],
                              "order": "grevlex"}, "core"),
    ("nroots", "nroots", {"expr": "x^2-y", "var": "x"}, "core"),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def _expected_problem(op: str, inputs: dict):
    """Return a reason if SymPy's expected value is outside Zym's scope.

    This is an authoring filter, not the harvest: it only checks that the
    case can have a Zym-representable expected payload.  The harvest derives
    the frozen expected value from oracle consensus independently.
    """
    sp = c.sp
    try:
        with c.time_limit(10.0):
            if op == "solve":
                var = sp.Symbol(inputs["var"])
                roots = sp.solve(c.sympify_zym(inputs["expr"]), var)
                if not roots:
                    return "no closed-form solution"
                for root in roots:
                    try:
                        c.assert_zym_parseable(c.to_zym(root))
                    except c.ScopeError as exc:
                        return "solve result out of scope: %s" % exc
            elif op == "roots":
                var = sp.Symbol(inputs["var"])
                expr = c.sympify_zym(inputs["expr"])
                try:
                    roots = sp.roots(expr, var)
                except Exception as exc:
                    return "roots failed: %s" % exc
                if not roots:
                    return "no closed-form roots"
                try:
                    unit = sp.Poly(expr, var).LC()
                except Exception as exc:
                    return "not a polynomial in %s: %s" % (inputs["var"], exc)
                for value in list(roots) + [unit]:
                    try:
                        c.assert_zym_parseable(c.to_zym(value))
                    except c.ScopeError as exc:
                        return "roots result out of scope: %s" % exc
            elif op == "nroots":
                var = sp.Symbol(inputs["var"])
                expr = c.sympify_zym(inputs["expr"])
                extra = sorted(s.name for s in expr.free_symbols - {var})
                if extra:
                    return "nroots needs a ground polynomial; extra symbols: %s" % ", ".join(extra)
                poly = sp.Poly(expr, var)
                if poly.degree() > 6:
                    return "nroots degree %d exceeds the authoring limit" % poly.degree()
                try:
                    values = c.high_precision_poly_roots(inputs["expr"], inputs["var"])
                except Exception as exc:
                    return "numeric root iteration failed: %s" % exc
                if len(values) != poly.degree():
                    return "numeric root iteration returned %d of %d roots" % (
                        len(values), poly.degree())
            elif op == "groebner":
                variables = list(inputs["vars"])
                free = set()
                for text in inputs["polys"]:
                    free.update(c.free_symbol_names(text))
                extra = sorted(free - set(variables))
                if extra:
                    return "groebner input has symbols outside vars: %s" % ", ".join(extra)
                if len(variables) > 4:
                    return "groebner has %d variables (authoring limit 4)" % len(variables)
                if len(inputs["polys"]) > 5:
                    return "groebner has %d polynomials (authoring limit 5)" % len(inputs["polys"])
                c.canonical_groebner_basis(
                    inputs["polys"], variables, inputs.get("order", "grevlex"))
            else:
                return "unknown op %r" % op
    except TimeoutError:
        return "authoring scope check timed out"
    except c.ScopeError as exc:
        return str(exc)
    except Exception as exc:
        return "%s: %s" % (type(exc).__name__, exc)
    return None


def build():
    records = []
    skipped = Counter()
    emitted = Counter()
    tiers = Counter()

    def consider(domain, op, inputs, tier, source):
        try:
            case = c.Case(domain=domain, source=source, op=op, inputs=inputs, tier=tier)
        except (c.CaseError, c.ScopeError) as exc:
            skipped[str(exc)] += 1
            return
        problem = _expected_problem(op, inputs)
        if problem is not None:
            skipped[problem] += 1
            return
        records.append(case)

    for expr, var, tier, module, test in SYMPY_SOLVE:
        consider("solve", "solve", {"expr": expr, "var": var}, tier,
                 c.prov("sympy", module, test))
    for expr, var, tier, module, test in SYMPY_ROOTS:
        consider("solve", "roots", {"expr": expr, "var": var}, tier,
                 c.prov("sympy", module, test))
    for polys, variables, order, tier, module, test in SYMPY_GROEBNER:
        consider("groebner", "groebner",
                 {"polys": list(polys), "vars": list(variables), "order": order},
                 tier, c.prov("sympy", module, test))
    for expr, var, tier, module, test in SYMPY_NROOTS:
        consider("nroots", "nroots", {"expr": expr, "var": var}, tier,
                 c.prov("sympy", module, test))

    module_rel = "cases/" + os.path.basename(__file__)
    for domain, op, inputs, tier, note in CURATED_CASES:
        consider(domain, op, inputs, tier, c.prov("curated", module_rel, _slug(note)))

    for domain, op, inputs, tier in POOL_REJECTS:
        try:
            case = c.Case(domain=domain, source=c.prov("curated", module_rel, "pool_reject"),
                          op=op, inputs=inputs, tier=tier)
        except (c.CaseError, c.ScopeError) as exc:
            skipped[str(exc)] += 1
            continue
        problem = _expected_problem(op, inputs)
        if problem is None:
            # The reject pool must never emit a case; surface the mistake.
            raise SystemExit("POOL_REJECTS case unexpectedly passed the filter: %r" % (inputs,))
        skipped[problem] += 1

    unique, dups = c.dedupe_cases(records)
    duplicates = len(dups)
    for case in unique:
        emitted[case.domain] += 1
        tiers[case.tier] += 1
    return unique, skipped, duplicates, emitted, tiers


def main() -> int:
    records, skipped, duplicates, emitted, tiers = build()
    out = os.path.join(HARNESS, "cases_raw", "roots_solve.jsonl")
    count = c.emit_jsonl(out, records)
    print("roots_solve: %d cases -> %s" % (count, out))
    for domain in ("solve", "groebner", "nroots"):
        ops = Counter(case.op for case in records if case.domain == domain)
        detail = ", ".join("%s %d" % (op, n) for op, n in sorted(ops.items()))
        print("  domain %-8s %3d  (%s)" % (domain, emitted[domain], detail))
    print("  tier core: %d, frontier: %d" % (tiers["core"], tiers["frontier"]))
    print("  duplicates skipped: %d" % duplicates)
    if skipped:
        print("  authoring filter skipped: %d" % sum(skipped.values()))
        for reason, n in skipped.most_common():
            print("    %3d x %s" % (n, reason))
    return 0


if __name__ == "__main__":
    sys.exit(main())
