#!/usr/bin/env python3
"""Additional curated edge cases for the Zym golden corpus.

These cases exercise algebraic, calculus and assumption edge behaviour
that is not covered by the main SymPy-derived corpus.  They are curated
by hand and validated with SymPy as the sole oracle: every frozen record
carries only the `sympy` oracle payload, and the expected result is
recomputed from SymPy by the harvester, never copied from another engine.

Run this module to materialise `cases_raw/extra_cases.jsonl`:

    python3 cases/extra_cases.py
"""

from __future__ import annotations

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.dirname(HERE)
if HARNESS not in sys.path:
    sys.path.insert(0, HARNESS)

import common as c

# domain, op, inputs, tier, note
CASES = [
    # poly
    (
        'poly',
        'expand',
        {"expr": "(1+x+y)^4"},
        'core',
        'multivariate binomial expansion',
    ),
    (
        'poly',
        'expand',
        {"expr": "(1+x)*(2+y)*(3+x)"},
        'core',
        'nested product expansion',
    ),
    (
        'poly',
        'expand',
        {"expr": "(2*x*y)^3*2"},
        'core',
        'product power with an outer factor',
    ),
    (
        'poly',
        'expand',
        {"expr": "(2*x*y)^-3"},
        'core',
        'negative product power',
    ),
    (
        'poly',
        'expand',
        {"expr": "5+2*z*(x-y)*(w+v)"},
        'core',
        'numeric factor over a product of sums',
    ),
    (
        'poly',
        'cancel',
        {"expr": "((x+1)/(x-2))^13"},
        'frontier',
        '13th power of a rational function',
    ),
    (
        'poly',
        'radsimp',
        {"expr": "1/(1+sqrt(x)+x^(1/3))"},
        'frontier',
        'common rational-power basis',
    ),
    (
        'poly',
        'powsimp',
        {"expr": "exp(3*x)/exp(x)"},
        'core',
        'exponential quotient',
    ),
    (
        'poly',
        'powsimp',
        {"expr": "x^(1/2)*x^(1/3)"},
        'core',
        'fractional exponent addition',
    ),
    (
        'poly',
        'cancel',
        {"expr": "((x^3+x+1)*(x^2+x+1))/(x^2+x+1)"},
        'core',
        'exact polynomial quotient',
    ),
    (
        'poly',
        'cancel',
        {"expr": "((x^3+a*x+1)*((a+1)*x^2+a*x+1))/((a+1)*x^2+a*x+1)"},
        'frontier',
        'symbolic-coefficient quotient',
    ),
    (
        'poly',
        'cancel',
        {"expr": "(((x+y+z+1)^5/33)*((x-2*y+3*z+1)^3*7/11))/((x-2*y+3*z+1)^3*7/11)"},
        'frontier',
        'multivariate rational-content cancellation',
    ),
    # factor
    (
        'factor',
        'factor_list',
        {"expr": "(x+y+z+1)^5/33"},
        'core',
        'rational unit and repeated factor',
    ),
    (
        'factor',
        'factor',
        {"expr": "(1+x+y+z)*(2+3*x+5*y+7*z)"},
        'core',
        'linear bivariate factor recovery',
    ),
    (
        'factor',
        'factor',
        {"expr": "(x+y+z+1)*(2*x+3*y+5*z+1)"},
        'core',
        'primitive bivariate factorization',
    ),
    (
        'factor',
        'factor',
        {"expr": "((u+1)*x+v+w+1)*((v+2)*x+u+w+3)"},
        'frontier',
        'non-monic quadratic in x',
    ),
    (
        'factor',
        'factor',
        {"expr": "(1+x+z*y+w*x^2*y)*(2+y+w*x+z*x*y^2)"},
        'frontier',
        'four-variable product',
    ),
    (
        'factor',
        'factor',
        {"expr": "x^2+y^2+z^2+1"},
        'core',
        'irreducible multivariate quadratic',
    ),
    # gcd
    (
        'gcd',
        'gcd',
        {"polys": ["(x^3+a*x+1)*((a+1)*x^2+a*x+1)", "(a+1)*x^2+a*x+1"], "vars": ["x", "a"]},
        'frontier',
        'gcd with symbolic coefficients',
    ),
    (
        'gcd',
        'gcd',
        {"polys": ["(x+y+z+1)*(2*x+3*y+5*z+1)", "2*x+3*y+5*z+1"], "vars": ["x", "y", "z"]},
        'core',
        'gcd recovers a linear factor',
    ),
    (
        'gcd',
        'gcd',
        {"polys": ["(x+2*y+z-1)^3*(x-y+1)^2", "(x+2*y+z-1)^3*(x+y+2)^4"], "vars": ["x", "y", "z"]},
        'frontier',
        'shared cubic factor in two variables',
    ),
    # resultant
    (
        'resultant',
        'resultant',
        {"polys": ["9*x^6-27*x^4-27*x^3+72*x^2+18*x-451", "3*x^4-4*x^2-9*x+21"], "vars": ["x"]},
        'core',
        'univariate resultant',
    ),
    (
        'resultant',
        'resultant',
        {"polys": ["x^2-y", "x^2-z"], "vars": ["x", "y", "z"]},
        'core',
        'resultant with parameters',
    ),
    (
        'resultant',
        'resultant',
        {"polys": ["x^5*y+x^3*(y^2+1)", "x^3*(y+3)+x*y^4"], "vars": ["x", "y"]},
        'frontier',
        'common factor gives zero',
    ),
    # diff
    (
        'diff',
        'diff',
        {"expr": "(1+2*x)^(5+x)", "var": "x"},
        'frontier',
        'variable exponent derivative',
    ),
    (
        'diff',
        'diff',
        {"expr": "log(2*x)+exp(3*x)+sin(4*x)+cos(y*x)", "var": "x"},
        'core',
        'chain rule over transcendental functions',
    ),
    # series
    (
        'series',
        'series',
        {"expr": "(1-cos(x))/sin(x)", "var": "x", "point": "0", "order": 5},
        'core',
        'removable pole series',
    ),
    (
        'series',
        'series',
        {"expr": "(x^3+x+1)^(1/2)", "var": "x", "point": "0", "order": 5},
        'core',
        'square-root series',
    ),
    (
        'series',
        'series',
        {"expr": "log(x)*(1+x)", "var": "x", "point": "0", "order": 5},
        'frontier',
        'logarithmic leading term',
    ),
    (
        'series',
        'series',
        {"expr": "1/(x^10+x^20)", "var": "x", "point": "0", "order": 1},
        'frontier',
        'high-order pole',
    ),
    # groebner
    (
        'groebner',
        'groebner',
        {"polys": ["x-y-z", "y^2-z", "z^2-2"], "vars": ["x", "y", "z"], "order": "lex"},
        'core',
        'lexicographic shape basis',
    ),
    (
        'groebner',
        'groebner',
        {"polys": ["x+y^2", "z-y"], "vars": ["x", "y", "z"], "order": "lex"},
        'core',
        'positive-dimensional parametrization',
    ),
    (
        'groebner',
        'groebner',
        {"polys": ["x+y", "x-y"], "vars": ["x", "y"], "order": "grevlex"},
        'core',
        'linear system basis',
    ),
    (
        'groebner',
        'groebner',
        {"polys": ["x^2+y^2-1"], "vars": ["x", "y"], "order": "lex"},
        'core',
        'circle ideal',
    ),
    # linalg
    (
        'linalg',
        'det',
        {"entries": [["2+a", "-1"], ["-1", "1+a"]]},
        'core',
        'parametric 2x2 determinant',
    ),
    # solve
    (
        'solve',
        'solve',
        {"expr": "x^3-1", "var": "x"},
        'core',
        'cube roots of unity',
    ),
    (
        'solve',
        'solve',
        {"expr": "x^2-2", "var": "x"},
        'core',
        'real and integer domain filtering',
    ),
    (
        'solve',
        'solve',
        {"expr": "(x-1/2)*(x^2-2)", "var": "x"},
        'core',
        'rational and irrational roots',
    ),
    (
        'solve',
        'solve',
        {"expr": "x^2-a^2", "var": "x"},
        'core',
        'symbolic factor parameters',
    ),
    (
        'solve',
        'solve',
        {"expr": "x^3-a", "var": "x"},
        'frontier',
        'parametric cubic',
    ),
    (
        'solve',
        'solve',
        {"expr": "x^2-x-a", "var": "x"},
        'core',
        'parametric quadratic',
    ),
    (
        'solve',
        'solve',
        {"expr": "1/x-2", "var": "x"},
        'core',
        'rational equation',
    ),
    (
        'solve',
        'solve',
        {"expr": "(x^2-1)/(x-1)", "var": "x"},
        'core',
        'cancellation preserves pole exclusion',
    ),
    (
        'solve',
        'solve',
        {"expr": "(x^2-2*x+1)/(x-1)", "var": "x"},
        'frontier',
        'all roots excluded by input pole',
    ),
    # nroots
    (
        'nroots',
        'nroots',
        {"expr": "10^40*(x^3-2)", "var": "x"},
        'frontier',
        'huge equation scale',
    ),
    (
        'nroots',
        'nroots',
        {"expr": "(x-10^-6)*(x-1)*(x-10^6)", "var": "x"},
        'frontier',
        'widely separated root magnitudes',
    ),
    (
        'nroots',
        'nroots',
        {"expr": "(x^2+1)*(x-2)", "var": "x"},
        'core',
        'mixed real and complex roots',
    ),
    # trig
    (
        'trig',
        'trigsimp',
        {"expr": "sin(x+y)-sin(x)*cos(y)-cos(x)*sin(y)"},
        'core',
        'sine addition formula',
    ),
    (
        'trig',
        'trigsimp',
        {"expr": "sec(x)*cos(x)-1"},
        'core',
        'secant reciprocal identity',
    ),
    # simplify
    (
        'simplify',
        'simplify',
        {"expr": "tan(x)-sin(x)/cos(x)"},
        'core',
        'tangent quotient identity',
    ),
    (
        'simplify',
        'simplify',
        {"expr": "cosh(x)^2-sinh(x)^2-1"},
        'core',
        'hyperbolic Pythagorean identity',
    ),
    (
        'simplify',
        'simplify',
        {"expr": "sqrt(2)*sqrt(3)-sqrt(6)"},
        'core',
        'surd product certificate',
    ),
    # assumptions
    (
        'assumptions',
        'ask',
        {"expr": "-x^2", "predicate": "positive", "assumptions": ["real"]},
        'core',
        'negative square is not positive',
    ),
    (
        'assumptions',
        'ask',
        {"expr": "x^2", "predicate": "positive", "assumptions": ["real", "nonzero"]},
        'core',
        'nonzero square is positive',
    ),
    (
        'assumptions',
        'ask',
        {"expr": "abs(x)", "predicate": "nonnegative", "assumptions": ["real"]},
        'core',
        'absolute value is nonnegative',
    ),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def build() -> list[dict]:
    records = []
    seen = set()
    for domain, op, inputs, tier, note in CASES:
        case = c.Case(
            domain=domain,
            source=c.prov("curated", "cases/extra_cases.py", _slug(note)),
            op=op,
            inputs=inputs,
            tier=tier,
        )
        if case.id in seen:
            raise c.CaseError("duplicate curated case %s (%s)" % (case.id, note))
        seen.add(case.id)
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
    return records


def main() -> int:
    out = os.path.join(HARNESS, "cases_raw", "extra_cases.jsonl")
    records = build()
    c.emit_jsonl(out, records)
    print("wrote %d cases to %s" % (len(records), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
