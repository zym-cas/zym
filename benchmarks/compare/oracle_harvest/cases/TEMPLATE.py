#!/usr/bin/env python3
"""TEMPLATE for a curator module.

Copy this file to ``cases/<your_domain>.py``, fill ``CASES``, and run it:

    python3 cases/<your_domain>.py        # writes cases_raw/<your_domain>.jsonl
    python3 run_harvest.py --domain <domain>

Each entry is ``(domain, op, inputs, tier, note)``.  ``note`` becomes the
``#test`` part of the provenance tag, so keep it short and unique.

Input shapes (strings only, never Python reprs)
-----------------------------------------------
    scalar rewrite / calculus:
        {"expr": "...", "var": "x"}
        {"expr": "...", "var": "x", "point": "0", "order": 6}
        {"expr": "...", "var": "x", "point": "0", "dir": "both"}
        {"expr": "...", "var": "x", "lo": "0", "hi": "1"}
    polynomial systems:
        {"polys": ["..."], "vars": ["x", "y"], "order": "grevlex"}
        {"polys": ["a", "b"], "vars": ["x"]}              # gcd / resultant
    matrices:
        {"entries": [["1", "2"], ["3", "4"]]}             # det / hnf / snf
        {"entries": [["1", "1"]], "rhs": ["3"], "vars": ["x"]}
    assumptions:
        {"expr": "x", "predicate": "positive", "assumptions": ["positive"]}

Scope rules enforced by ``common.py``
-------------------------------------
* Zym infix only: ``^``, ``*``, ``/``, ``+``, ``-``, parentheses.
* Functions: sin cos tan cot sec csc exp log ln sqrt abs sinh cosh tanh
  asin arcsin atan arctan.
* Constants: pi, E, I, oo, neginfinity.
* Rejected: special functions (gamma, zeta, erf, Bessel, ...), Piecewise,
  RootOf, inert Integral/Sum/Derivative, matrices inside expressions,
  floating-point literals, and symbols named e/E/i/I (Zym reads them as
  constants).
* Expected values are normally left to oracle consensus.  If you supply
  ``expected`` and it contradicts every ok oracle, the case is marked
  ``disputed`` and skipped.

Provenance
----------
* Hand-written cases: ``c.prov("curated", "cases/<file>.py", note)``.
* Imported expression strings: only SymPy (BSD-3), SymEngine (MIT),
  SimpliPy (MIT), Alkahest (Apache-2.0).  Use ``c.prov(suite, module,
  test)``.  Never copy GPL/LGPL/source-available test source.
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

# (domain, op, inputs, tier, note)
CASES = [
    # (
    #     "trig",
    #     "trigsimp",
    #     {"expr": "1+tan(x)^2"},
    #     "core",
    #     "tan-sec identity",
    # ),
]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", text.lower()).strip("_")


def build() -> list[dict]:
    records = []
    for domain, op, inputs, tier, note in CASES:
        case = c.Case(
            domain=domain,
            source=c.prov("curated", "cases/" + os.path.basename(__file__), _slug(note)),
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
    if not CASES:
        print("TEMPLATE: add entries to CASES before running", file=sys.stderr)
        return 2
    out = os.path.join(HARNESS, "cases_raw", os.path.basename(__file__).replace(".py", ".jsonl"))
    records = build()
    c.emit_jsonl(out, records)
    print("wrote %d cases to %s" % (len(records), out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
