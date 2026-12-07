#!/usr/bin/env python3
"""Example curator module for the Zym golden corpus.

Run it to materialise ``cases_raw/example_poly.jsonl``:

    python3 cases/example_poly.py

Rules demonstrated here
-----------------------
* ``source`` is a provenance tag.  Hand-written cases use ``curated:...``;
  imported cases must use a permissively licensed suite (``sympy:``,
  ``symengine:``, ``simplipy:``, ``alkahest:``).  Never copy or port GPL /
  LGPL / source-available (FLINT, GiAC, GiNaC, msolve, Symbolica) test
  source: those engines are black-box oracles only.
* ``inputs`` values are strings in Zym infix (``^`` power, ``*``/``/``),
  never Python reprs.  Matrix entries and polynomial lists are nested
  string lists.
* ``verify_mode`` is derived from the op (see ``common.OP_TO_VERIFY``); this
  module leaves it implicit and lets :class:`common.Case` fill it in.
* ``tier`` is ``core`` for ordinary coverage and ``frontier`` for the shared
  pool of ~50 genuinely hard CAS edge cases.
* ``expected`` is normally omitted: the harvester derives it from oracle
  consensus.  Add it only when you need to assert a ground truth and want a
  contradiction to turn the case into ``disputed``.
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
    (
        "poly",
        "expand",
        {"expr": "(x+y)^4"},
        "core",
        "multivariate binomial expansion",
    ),
    (
        "poly",
        "cancel",
        {"expr": "(x^3-1)/(x-1)"},
        "core",
        "difference of cubes cancels",
    ),
    (
        "poly",
        "powsimp",
        {"expr": "x^a*x^b*x^c"},
        "core",
        "three exponent laws in one product",
    ),
    (
        "factor",
        "factor",
        {"expr": "x^6-1"},
        "core",
        "cyclotomic factors over Z",
    ),
    (
        "factor",
        "factor_list",
        {"expr": "-2*x^2+2"},
        "core",
        "negative unit and non-unit content",
    ),
    (
        "gcd",
        "gcd",
        {"polys": ["x^3-1", "x^2-1"], "vars": ["x"]},
        "core",
        "gcd with a common factor",
    ),
    (
        "resultant",
        "resultant",
        {"polys": ["x^2-2", "x^2-3"], "vars": ["x"]},
        "core",
        "univariate resultant of two quadratics",
    ),
    (
        "poly",
        "sqrtdenest",
        {"expr": "sqrt(11+6*sqrt(2))"},
        "frontier",
        "denesting with an integer plus surd (3+sqrt(2))",
    ),
    (
        "solve",
        "roots",
        {"expr": "x^3-2*x^2+x", "var": "x"},
        "core",
        "multiplicity bookkeeping: 0^1 and 1^2",
    ),
    (
        "linalg",
        "hnf",
        {"entries": [["2", "1"], ["0", "3"]]},
        "core",
        "row HNF with a non-trivial pivot column",
    ),
    (
        "linalg",
        "snf",
        {"entries": [["2", "4"], ["6", "8"]]},
        "core",
        "Smith invariants of a singular-looking but full-rank matrix",
    ),
    (
        "integrate",
        "integrate",
        {"expr": "x^2*exp(x)", "var": "x"},
        "core",
        "repeated integration by parts",
    ),
    (
        "limit",
        "limit",
        {"expr": "(1-cos(x))/x^2", "var": "x", "point": "0", "dir": "both"},
        "frontier",
        "cancellation of a second-order zero",
    ),
    (
        "sum",
        "sum",
        {"expr": "k^2", "var": "k", "lo": "1", "hi": "n"},
        "core",
        "closed form of the square-sum",
    ),
    (
        "assumptions",
        "ask",
        {"expr": "x", "predicate": "negative", "assumptions": ["negative"]},
        "core",
        "assumption propagation through one symbol",
    ),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def build() -> list[dict]:
    records = []
    for domain, op, inputs, tier, note in CASES:
        case = c.Case(
            domain=domain,
            source=c.prov("curated", "cases/example_poly.py", _slug(note)),
            op=op,
            inputs=inputs,
            tier=tier,
        )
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
    out = os.path.join(HARNESS, "cases_raw", "example_poly.jsonl")
    records = build()
    c.emit_jsonl(out, records)
    print("wrote %d cases to %s" % (len(records), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
