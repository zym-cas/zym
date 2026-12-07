#!/usr/bin/env python3
"""Offline golden-corpus harvester for Zym.

What it does
------------
1. Loads raw cases (``cases_raw/*.jsonl``) or the built-in 24-case smoke set.
2. Validates each case against the frozen JSONL schema and the Zym-scope
   filter in :mod:`common`.
3. Deduplicates on ``(op, canonical inputs)``.
4. Runs every *applicable* available oracle (see ``oracle_adapters.py``) with
   a hard per-case timeout (default 2 s).
5. Normalises oracle payloads mathematically and computes a consensus:
   ``agreed`` / ``single_oracle`` / ``disputed``.
6. Derives the frozen ``expected`` object from the winning consensus cluster.
7. Generates 5-8 deterministic interior probes at 40 dps (upper half plane,
   finite, branch-cut checked) and verifies them against every agreeing
   oracle at 40 dps.
8. Writes ``<domain>.jsonl`` (frozen schema) and ``stats.json``.

``--smoke`` uses a built-in 24-case set spanning all 16 domains and all six
verify modes, writes only under ``/tmp/zym_oracle_smoke/`` and exits 0 only
if at least 20 cases have an ``ok`` oracle and verify with probes.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

import mpmath as mp
import sympy as sp

import common as c
import oracle_adapters as oa

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DEFAULT_CORPUS_DIR = os.path.join(REPO_ROOT, "crates", "zym", "tests", "corpus_data")
DEFAULT_STATS = os.path.join(HERE, "stats.json")
SMOKE_ROOT = "/tmp/zym_oracle_smoke"
SMOKE_CORPUS_DIR = os.path.join(SMOKE_ROOT, "corpus_data")
SMOKE_STATS = os.path.join(SMOKE_ROOT, "stats.json")

DEFAULT_TIMEOUT = 2.0
PROBE_TOLERANCE = mp.mpf("1e-30")


# ---------------------------------------------------------------------------
# Smoke cases: 24 cases, 16 domains, 6 verify modes, 20 probe-bearing
# ---------------------------------------------------------------------------

_SMOKE_SPECS = [
    # name, domain, op, inputs
    ("expand_cubic", "poly", "expand", {"expr": "(x+1)^3"}),
    ("expand_binomial", "poly", "expand", {"expr": "(x+y)^3"}),
    ("cancel_ratio", "poly", "cancel", {"expr": "(x^2-1)/(x-1)"}),
    ("radsimp_surd", "poly", "radsimp", {"expr": "1/(x+sqrt(2))"}),
    ("powsimp_exponents", "poly", "powsimp", {"expr": "x^a*x^b"}),
    ("factor_quartic", "factor", "factor", {"expr": "x^4-1"}),
    ("factor_list_scaled", "factor", "factor_list", {"expr": "2*x^2-2"}),
    ("gcd_shared_factor", "gcd", "gcd", {"polys": ["x^2-1", "x^2-2*x+1"], "vars": ["x"]}),
    ("resultant_two_var", "resultant", "resultant", {"polys": ["x^2-1", "x-y"], "vars": ["x", "y"]}),
    ("simplify_pythagorean", "simplify", "simplify", {"expr": "sin(x)^2+cos(x)^2"}),
    ("trigsimp_tan_sec", "trig", "trigsimp", {"expr": "1+tan(x)^2"}),
    ("fu_pythagorean", "trig", "fu", {"expr": "sin(x)^2+cos(x)^2"}),
    ("diff_product_trig", "diff", "diff", {"expr": "x^3*sin(x)", "var": "x"}),
    ("series_geometric", "series", "series", {"expr": "1/(1-x)", "var": "x", "point": "0", "order": 5}),
    ("limit_sinc", "limit", "limit", {"expr": "sin(x)/x", "var": "x", "point": "0", "dir": "both"}),
    ("integrate_x_exp", "integrate", "integrate", {"expr": "x*exp(x)", "var": "x"}),
    ("sum_first_n", "sum", "sum", {"expr": "k", "var": "k", "lo": "1", "hi": "n"}),
    ("solve_quadratic", "solve", "solve", {"expr": "x^2-3*x+2", "var": "x"}),
    ("det_symbolic_2x2", "linalg", "det", {"entries": [["a", "b"], ["c", "d"]]}),
    (
        "solve_linear_symbolic",
        "linalg",
        "solve_linear",
        {"entries": [["a"]], "rhs": ["6"], "vars": ["x"]},
    ),
    (
        "groebner_circle_line",
        "groebner",
        "groebner",
        {"polys": ["x^2+y^2-1", "x-y"], "vars": ["x", "y"], "order": "grevlex"},
    ),
    (
        "ask_positive_symbol",
        "assumptions",
        "ask",
        {"expr": "x", "predicate": "positive", "assumptions": ["positive"]},
    ),
    ("nroots_sqrt2", "nroots", "nroots", {"expr": "x^2-2", "var": "x"}),
    (
        "definite_integrate_x2",
        "integrate",
        "definite_integrate",
        {"expr": "x^2", "var": "x", "lo": "0", "hi": "1"},
    ),
]


def smoke_cases() -> list[c.Case]:
    cases = []
    for name, domain, op, inputs in _SMOKE_SPECS:
        cases.append(
            c.Case(
                domain=domain,
                source=c.prov("curated", "smoke/builtin.py", name),
                op=op,
                inputs=inputs,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# Payload normalisation
# ---------------------------------------------------------------------------


def _canon_text(op: str, text: str, inputs: dict) -> str:
    try:
        return c.canonical_for_op(op, text, inputs)
    except Exception:
        return text


def _input_lc(inputs: dict) -> Optional[str]:
    """Leading coefficient of the input polynomial, including parameters."""
    try:
        expr = c.sympify_zym(inputs["expr"])
        x = sp.Symbol(inputs["var"])
        poly = None
        try:
            poly = sp.Poly(expr, x)
        except Exception:
            try:
                poly = sp.Poly(expr, x, domain=sp.EX)
            except Exception:
                poly = None
        if poly is None:
            return None
        return c.to_zym(poly.LC())
    except Exception:
        return None


def _as_poly(expr, symbols):
    for domain in (None, sp.EX):
        try:
            if domain is None:
                return sp.Poly(expr, *symbols)
            return sp.Poly(expr, *symbols, domain=domain)
        except Exception:
            continue
    return None


def _canonical_gcd_expr(text: str, variables: list[str]) -> str:
    """Normalise a gcd only up to its unit: make a numeric leading coeff positive."""
    expr = c.sympify_zym(text)
    syms = [sp.Symbol(v) for v in variables]
    poly = _as_poly(expr, syms)
    if poly is not None:
        lc = poly.LC()
        try:
            negative = lc.is_negative
        except Exception:
            negative = None
        if negative is True:
            expr = -expr
    out = c.to_zym(sp.expand(expr))
    c.assert_zym_parseable(out)
    return out


def _unit_ratio_equiv(a: str, b: str, seed: str) -> bool:
    """True when a/b is a nonzero constant (gcd equivalence up to a unit)."""
    try:
        ea = c.sympify_zym(a)
        eb = c.sympify_zym(b)
    except c.ScopeError:
        return False
    if eb == 0:
        return ea == 0
    try:
        with c.time_limit(3.0):
            ratio = sp.simplify(ea / eb)
        if not ratio.free_symbols and ratio != 0:
            return True
    except Exception:
        pass
    # Numeric fallback: the ratio must be the same nonzero constant at
    # several deterministic interior points.
    names = sorted((ea.free_symbols | eb.free_symbols), key=lambda s: s.name)
    if not names:
        return False
    values = []
    for point in c.gen_probe_points(seed + ":unit", [s.name for s in names], 3):
        va = c.eval_expr_mp(c.to_zym(ea), [s.name for s in names], point)
        vb = c.eval_expr_mp(c.to_zym(eb), [s.name for s in names], point)
        if va is None or vb is None or vb == 0:
            return False
        values.append(va / vb)
    if len(values) < 3:
        return False
    first = values[0]
    return not (first == 0) and all(
        abs(value - first) <= mp.mpf("1e-25") * max(1, abs(value), abs(first))
        for value in values[1:]
    )


def _normalise_basis(polys: list[str], variables: list[str], order: str) -> list[str]:
    syms = [sp.Symbol(v) for v in variables]
    rows = []
    for text in polys:
        expr = c.sympify_zym(text)
        poly = sp.Poly(expr, *syms, domain=sp.QQ)
        monic = poly.monic()
        monom = max(monic.monoms(), key=lambda m: c._SortMonomial(m, order))
        rendered = c.to_zym(monic.as_expr())
        c.assert_zym_parseable(rendered)
        rows.append((monom, rendered))
    rows.sort(key=lambda item: c._SortMonomial(item[0], order))
    return [text for _, text in rows]


def _factor_product(payload: dict) -> str:
    parts = [payload.get("unit", "1")]
    for factor in payload.get("factors", []):
        mult = int(factor.get("mult", 1))
        base = "(%s)" % factor["expr"]
        parts.append(base + ("^%d" % mult if mult != 1 else ""))
    return "*".join(parts)


def case_input_symbols(case: c.Case) -> list[str]:
    """Free symbols of the case inputs (never the bound ``var``/``vars``)."""
    names = set()
    for key, value in case.inputs.items():
        if key in ("var", "vars", "order", "dir", "predicate", "assumptions"):
            continue
        tokens = []
        if isinstance(value, str):
            tokens = [value]
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    tokens.append(item)
                elif isinstance(item, list):
                    tokens.extend(str(cell) for cell in item)
        for token in tokens:
            try:
                names.update(c.free_symbol_names(token))
            except Exception:
                continue
    return sorted(names)


def _probe_symbols(case: c.Case, scalar: str) -> list[str]:
    symbols = c.free_symbol_names(scalar)
    if symbols:
        return symbols
    return case_input_symbols(case)


def _roots_product(payload: dict, var: str) -> str:
    parts = [payload.get("unit", "1")]
    for root in payload.get("roots", []):
        mult = int(root.get("mult", 1))
        base = "(%s - (%s))" % (var, root["expr"])
        parts.append(base + ("^%d" % mult if mult != 1 else ""))
    return "*".join(parts)


def normalise_payload(case: c.Case, payload: dict) -> dict:
    """Shape-normalise an ok oracle payload for comparison and storage."""
    if payload.get("status") != "ok":
        return payload
    out = dict(payload)
    mode, op, inputs = case.verify_mode, case.op, case.inputs
    try:
        if mode == "exact_canonical":
            if op in ("hnf", "snf"):
                if "matrix" not in payload:
                    raise ValueError("%s payload has no matrix" % op)
                matrix = [[int(c.sympify_zym(cell)) for cell in row] for row in payload["matrix"]]
                rows_in = len(inputs.get("entries", []))
                width = len(inputs.get("entries", [[]])[0]) if rows_in else 0
                if op == "hnf":
                    rows = c.canonical_row_hnf(matrix)
                    # Pad zero rows so the flat expected list keeps the
                    # input matrix shape (rank-deficient inputs included).
                    while len(rows) < rows_in:
                        rows.append([0] * width)
                    out = {"status": "ok", "exprs": [str(value) for row in rows for value in row]}
                else:
                    diagonal = c.canonical_snf_diagonal(matrix, keep_zeros=True)
                    out = {"status": "ok", "exprs": [str(value) for value in diagonal]}
                if "n_ops" in payload:
                    out["n_ops"] = payload["n_ops"]
            elif "expr" in payload:
                out["expr"] = _canon_text(op, payload["expr"], inputs)
            elif "exprs" in payload:
                out["exprs"] = [_canon_text(op, value, inputs) for value in payload["exprs"]]
            elif "value" in payload:
                pass
            else:
                raise ValueError("exact_canonical payload has no expr/exprs/value")
        elif mode == "multiset_up_to_unit":
            if op in ("factor", "factor_list"):
                if "factors" not in payload:
                    raise ValueError("factor payload has no factors")
                out["factors"] = [
                    {"expr": c.canonical_factor(row["expr"]), "mult": int(row.get("mult", 1))}
                    for row in payload["factors"]
                ]
                out["unit"] = c.canonical_expr(payload.get("unit", "1"))
                out["factors"].sort(key=lambda row: row["expr"])
            elif op == "gcd":
                if "expr" not in payload:
                    raise ValueError("gcd payload has no expr")
                out = {
                    "status": "ok",
                    "factors": [
                        {"expr": _canonical_gcd_expr(payload["expr"], inputs["vars"]), "mult": 1}
                    ],
                    "unit": "1",
                }
                if "n_ops" in payload:
                    out["n_ops"] = payload["n_ops"]
            else:  # roots / solve
                if "roots" not in payload:
                    raise ValueError("%s payload has no roots" % op)
                roots = [
                    {"expr": c.canonical_expr(row["expr"]), "mult": int(row.get("mult", 1))}
                    for row in payload["roots"]
                ]
                roots.sort(key=lambda row: row["expr"])
                unit = c.canonical_expr(payload.get("unit", "1"))
                if op == "roots":
                    lc = _input_lc(inputs)
                    if lc is not None:
                        unit = lc
                else:
                    unit = "1"
                out = {"status": "ok", "roots": roots, "unit": unit}
                if "n_ops" in payload:
                    out["n_ops"] = payload["n_ops"]
        elif mode in ("equiv_with_probes", "antiderivative_with_probes"):
            if "expr" not in payload:
                raise ValueError("probe-mode payload has no expr")
            out["expr"] = _canon_text(op, payload["expr"], inputs)
        elif mode == "reduced_groebner":
            if "basis" not in payload:
                raise ValueError("groebner payload has no basis")
            out = {
                "status": "ok",
                "basis": _normalise_basis(payload["basis"], inputs["vars"], inputs.get("order", "grevlex")),
            }
            if "n_ops" in payload:
                out["n_ops"] = payload["n_ops"]
        elif mode == "mp_numeric":
            if "values" not in payload:
                raise ValueError("mp_numeric payload has no values")
            # Parse once to reject garbage; sort for deterministic records.
            parsed = [c.parse_mp_number(value) for value in payload["values"]]
            order = sorted(range(len(parsed)), key=lambda i: (float(parsed[i].real), float(parsed[i].imag)))
            out["values"] = [payload["values"][i] for i in order]
            out["dps"] = 40
        return out
    except Exception as exc:
        return {"status": "unsupported", "message": "normalisation failed: %s" % exc}


# ---------------------------------------------------------------------------
# Mathematical comparison of normalised payloads
# ---------------------------------------------------------------------------


def payload_scalar(case: c.Case, payload: dict) -> Optional[str]:
    """Scalar expression a payload pins, for probing."""
    mode, op = case.verify_mode, case.op
    if payload.get("status") != "ok":
        return None
    if mode in ("exact_canonical", "equiv_with_probes", "antiderivative_with_probes"):
        if "expr" in payload:
            return payload["expr"]
        if "exprs" in payload and len(payload["exprs"]) == 1:
            return payload["exprs"][0]
        return None
    if mode == "multiset_up_to_unit":
        if "factors" in payload:
            return _factor_product(payload)
        if "roots" in payload:
            if op == "roots":
                return _roots_product(payload, case.inputs.get("var", "x"))
            return _roots_product(payload, case.inputs.get("var", "x"))
    return None


def _values_close(a_values, b_values, rtol=1e-9) -> bool:
    if len(a_values) != len(b_values):
        return False
    try:
        with mp.workdps(40):
            a = [c.parse_mp_number(value) for value in a_values]
            b = [c.parse_mp_number(value) for value in b_values]
    except Exception:
        return False
    if not a and not b:
        return True
    a = c.sort_complex(a)
    b = c.sort_complex(b)
    return all(c.numeric_close(x, y, rtol=rtol) for x, y in zip(a, b))


def _roots_equal(roots_a, roots_b, seed: str, compare_mult: bool) -> bool:
    if len(roots_a) != len(roots_b):
        return False
    used = [False] * len(roots_b)
    for row in roots_a:
        for index, other in enumerate(roots_b):
            if used[index]:
                continue
            if compare_mult and int(row.get("mult", 1)) != int(other.get("mult", 1)):
                continue
            if c.expr_equiv(row["expr"], other["expr"], seed=seed):
                used[index] = True
                break
        else:
            return False
    return all(used)


def payload_equiv(case: c.Case, a: dict, b: dict) -> bool:
    """Mathematical equivalence of two normalised payloads for this case."""
    mode, op = case.verify_mode, case.op
    if mode == "exact_canonical":
        if "value" in a or "value" in b:
            return a.get("value") == b.get("value")
        if "exprs" in a or "exprs" in b:
            ea = a.get("exprs", [a.get("expr")])
            eb = b.get("exprs", [b.get("expr")])
            if ea is None or eb is None or len(ea) != len(eb):
                return False
            return all(c.expr_equiv(x, y, seed=case.id) for x, y in zip(ea, eb))
        return c.expr_equiv(a.get("expr"), b.get("expr"), seed=case.id)
    if mode == "equiv_with_probes":
        return c.expr_equiv(a.get("expr"), b.get("expr"), seed=case.id)
    if mode == "antiderivative_with_probes":
        return c.antiderivative_equiv(
            a["expr"], b["expr"], case.inputs["expr"], case.inputs["var"], seed=case.id
        )
    if mode == "multiset_up_to_unit":
        if "factors" in a or "factors" in b:
            if op == "gcd":
                return _unit_ratio_equiv(
                    _factor_product(a), _factor_product(b), case.id
                )
            return c.expr_equiv(_factor_product(a), _factor_product(b), seed=case.id)
        if op == "solve":
            return _roots_equal(a.get("roots", []), b.get("roots", []), case.id, compare_mult=False)
        if not _roots_equal(a.get("roots", []), b.get("roots", []), case.id, compare_mult=True):
            return False
        return c.expr_equiv(a.get("unit", "1"), b.get("unit", "1"), seed=case.id)
    if mode == "reduced_groebner":
        basis_a, basis_b = a.get("basis", []), b.get("basis", [])
        if len(basis_a) != len(basis_b):
            return False
        used = [False] * len(basis_b)
        for poly in basis_a:
            for index, other in enumerate(basis_b):
                if used[index]:
                    continue
                if c.expr_equiv(poly, other, seed=case.id):
                    used[index] = True
                    break
            else:
                return False
        return all(used)
    if mode == "mp_numeric":
        return _values_close(a.get("values", []), b.get("values", []), rtol=1e-9)
    return False


# ---------------------------------------------------------------------------
# Consensus and expected-value construction
# ---------------------------------------------------------------------------


def compute_consensus(case: c.Case, results: dict):
    """Return (label, clusters, winner_name, winner_payload)."""
    ok = [
        (name, payload)
        for name, payload in results.items()
        if payload.get("status") == "ok"
    ]
    if not ok:
        return "no_oracle", [], None, None
    order = {name: i for i, name in enumerate(oa.ORACLE_ORDER)}
    ok.sort(key=lambda item: order.get(item[0], 999))
    clusters = []
    for item in ok:
        for cluster in clusters:
            if payload_equiv(case, cluster[0][1], item[1]):
                cluster.append(item)
                break
        else:
            clusters.append([item])
    clusters.sort(key=lambda cluster: (-len(cluster), order.get(cluster[0][0], 999)))
    winner_name, winner_payload = clusters[0][0]
    if len(ok) == 1:
        label = "single_oracle"
    elif len(clusters) == 1:
        # Equivalence must be an equivalence relation; do not let a
        # non-transitive numeric comparison hide a real disagreement.
        all_agree = all(
            payload_equiv(case, ok[i][1], ok[j][1])
            for i in range(len(ok))
            for j in range(i + 1, len(ok))
        )
        label = "agreed" if all_agree else "disputed"
        if not all_agree:
            clusters = [[item] for item in ok]
            winner_name, winner_payload = clusters[0][0]
    else:
        label = "disputed"
    return label, clusters, winner_name, winner_payload


def build_expected(case: c.Case, payload: dict) -> dict:
    mode, op, inputs = case.verify_mode, case.op, case.inputs
    if mode == "exact_canonical":
        if "value" in payload:
            return {"value": str(payload["value"])}
        if "exprs" in payload:
            expected = [_canon_text(op, value, inputs) for value in payload["exprs"]]
            for value in expected:
                c.assert_zym_parseable(value)
            return {"exprs": expected}
        text = payload.get("expr")
        if text is None:
            raise c.CaseError("winning payload has no expr")
        expected = _canon_text(op, text, inputs)
        c.assert_zym_parseable(expected)
        return {"expr": expected}
    if mode == "multiset_up_to_unit":
        if "factors" in payload:
            factors = []
            for row in payload["factors"]:
                if op == "gcd":
                    text = _canonical_gcd_expr(row["expr"], inputs["vars"])
                else:
                    text = c.canonical_factor(row["expr"])
                c.assert_zym_parseable(text)
                factors.append({"expr": text, "mult": int(row.get("mult", 1))})
            factors.sort(key=lambda row: row["expr"])
            unit = c.canonical_expr(payload.get("unit", "1"))
            c.assert_zym_parseable(unit)
            return {"factors": factors, "unit": unit}
        roots = []
        for row in payload["roots"]:
            text = c.canonical_expr(row["expr"])
            c.assert_zym_parseable(text)
            roots.append({"expr": text, "mult": int(row.get("mult", 1))})
        roots.sort(key=lambda row: row["expr"])
        unit = c.canonical_expr(payload.get("unit", "1"))
        c.assert_zym_parseable(unit)
        return {"roots": roots, "unit": unit}
    if mode in ("equiv_with_probes", "antiderivative_with_probes"):
        text = payload.get("expr")
        if text is None:
            raise c.CaseError("winning payload has no expr")
        expected = _canon_text(op, text, inputs)
        c.assert_zym_parseable(expected)
        return {"expr": expected}
    if mode == "reduced_groebner":
        basis = []
        for text in payload.get("basis", []):
            rendered = _canon_text(op, text, inputs)
            c.assert_zym_parseable(rendered)
            basis.append(rendered)
        return {"basis": basis}
    if mode == "mp_numeric":
        if op == "nroots":
            values = c.high_precision_poly_roots(inputs["expr"], inputs["var"])
        elif op == "definite_integrate":
            values = [c.high_precision_definite_integral(inputs)]
        else:
            raise c.CaseError("mp_numeric not implemented for op %r" % op)
        if not values:
            raise c.CaseError("mp_numeric produced no values")
        return {"values": [c.mp_value_string(value) for value in values], "dps": 40}
    raise c.CaseError("cannot build expected for verify_mode %r" % mode)


def expected_matches(case: c.Case, expected: dict, payload: dict) -> bool:
    """Check a curator-supplied expected object against the winning oracle."""
    try:
        mode = case.verify_mode
        if mode == "mp_numeric":
            if "values" not in expected:
                return False
            return _values_close(expected["values"], payload.get("values", []), rtol=1e-9)
        return payload_equiv(case, expected, payload)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Probe generation and verification
# ---------------------------------------------------------------------------


def _make_probe(symbols: list[str], point: dict, value) -> dict:
    pair = c.mp_value_pair(value)
    rendered = c.mp_value_string(value)
    if len(symbols) == 1:
        return {"z": [point[symbols[0]][0], point[symbols[0]][1]], "value": pair, "value_mp": rendered}
    return {
        "subs": {name: [point[name][0], point[name][1]] for name in symbols},
        "value": pair,
        "value_mp": rendered,
    }


def build_probes(case: c.Case, expected: dict, winners: list[tuple[str, dict]]):
    """Return (probes, verified, reason)."""
    mode = case.verify_mode
    scalar = c.expected_scalar_expression(mode, case.op, expected, case.inputs)
    if scalar is None:
        return [], False, "no scalar result to probe"
    symbols = _probe_symbols(case, scalar)
    if not symbols:
        return [], False, "no free symbols"
    if any(name in ("e", "E", "i", "I") for name in symbols):
        return [], False, "ambiguous probe symbol"

    companions = []
    for _name, payload in winners:
        other = payload_scalar(case, payload)
        if other and other != scalar and other not in companions:
            companions.append(other)
    expressions = [scalar] + companions

    wanted = c.probe_count(case.id)
    pool = c.gen_probe_points(case.id, symbols, wanted * 8)
    probes = []
    rejected = 0
    for point in pool:
        if len(probes) >= wanted:
            break
        if mode == "antiderivative_with_probes":
            stable = all(
                c.probe_antiderivative_stable(
                    text, case.inputs["expr"], case.inputs["var"], symbols, point
                )
                for text in expressions
            )
        else:
            stable = c.probe_is_stable(expressions, symbols, point)
        if not stable:
            rejected += 1
            continue
        value = c.eval_expr_mp(scalar, symbols, point)
        if value is None:
            rejected += 1
            continue
        mismatch = False
        for other in companions:
            other_value = c.eval_expr_mp(other, symbols, point)
            if other_value is None:
                mismatch = True
                break
            if abs(other_value - value) > PROBE_TOLERANCE * max(1, abs(other_value), abs(value)):
                mismatch = True
                break
        if mismatch:
            rejected += 1
            continue
        try:
            probes.append(_make_probe(symbols, point, value))
        except Exception:
            rejected += 1
            continue
    if len(probes) < wanted:
        return probes, False, "only %d/%d probes verified (%d rejected)" % (
            len(probes),
            wanted,
            rejected,
        )
    return probes, True, ""


# ---------------------------------------------------------------------------
# Per-case processing
# ---------------------------------------------------------------------------


@dataclass
class Processed:
    case: c.Case
    frozen: Optional[c.Case]
    outcome: str  # agreed / single_oracle / disputed / skipped
    reason: str
    n_ok: int
    probes_verified: bool


def _first_ok_probe_scalar(case: c.Case, payload: dict):
    scalar = payload_scalar(case, payload)
    if scalar is None:
        return None
    symbols = c.free_symbol_names(scalar)
    if not symbols:
        return None
    wanted = c.probe_count(case.id)
    probes = []
    for point in c.gen_probe_points(case.id, symbols, wanted * 4):
        if len(probes) >= wanted:
            break
        if not c.probe_is_stable([scalar], symbols, point):
            continue
        value = c.eval_expr_mp(scalar, symbols, point)
        if value is None:
            continue
        try:
            probes.append(_make_probe(symbols, point, value))
        except Exception:
            continue
    return probes


def _probe_parameter_points(case: c.Case, parameter_names: list[str], probes: list[dict]):
    """Parameter values for root validation, from probes or deterministic points."""
    if not parameter_names:
        return [{}]
    points = []
    for probe in probes:
        subs = probe.get("subs")
        if not isinstance(subs, dict):
            continue
        point = {}
        for name in parameter_names:
            value = subs.get(name)
            if not isinstance(value, list) or len(value) != 2:
                point = None
                break
            point[name] = mp.mpc(mp.mpf(value[0]), mp.mpf(value[1]))
        if point is not None:
            points.append(point)
    if points:
        return points
    return [
        {name: mp.mpc(mp.mpf(raw[name][0]), mp.mpf(raw[name][1])) for name in parameter_names}
        for raw in c.gen_probe_points(case.id + ":roots", parameter_names, 3)
    ]


def validate_root_solutions(case: c.Case, expected: dict, probes: list[dict]):
    """Every frozen solve/roots expected root must satisfy the input equation.

    Parameterized roots are checked at the stored probe parameter values
    (the corpus's complex probe domain), which catches branch-conditional
    roots such as ``a^(-2)`` from ``4*x*(1-a*sqrt(x))``.
    """
    if case.op not in ("solve", "roots") or not expected or "roots" not in expected:
        return True, ""
    try:
        expr = c.sympify_zym(case.inputs["expr"])
        var = sp.Symbol(case.inputs["var"])
        roots = [c.sympify_zym(row["expr"]) for row in expected["roots"]]
        if not roots:
            return True, ""
        parameters = set(expr.free_symbols) - {var}
        for root in roots:
            if var in root.free_symbols:
                return False, "root depends on the solved variable"
            parameters.update(root.free_symbols - {var})
        parameter_names = sorted((s.name for s in parameters))
        points = _probe_parameter_points(case, parameter_names, probes)
        param_syms = [sp.Symbol(name) for name in parameter_names]
        eq_fn = sp.lambdify(param_syms + [var], expr, modules="mpmath")
        root_fns = [sp.lambdify(param_syms, root, modules="mpmath") for root in roots]
        with mp.workdps(40):
            for point in points:
                values = [point[name] for name in parameter_names]
                for root, root_fn in zip(roots, root_fns):
                    root_value = mp.mpc(root_fn(*values))
                    if not (mp.isfinite(root_value.real) and mp.isfinite(root_value.imag)):
                        return False, "root value is non-finite"
                    residual = mp.mpc(eq_fn(*(values + [root_value])))
                    if not (mp.isfinite(residual.real) and mp.isfinite(residual.imag)):
                        return False, "root substitution is non-finite"
                    relative = abs(residual) / max(1, abs(root_value))
                    if relative > mp.mpf("1e-20"):
                        return False, "root residual %.3g for %s" % (
                            float(relative),
                            c.to_zym(root),
                        )
        return True, ""
    except Exception as exc:
        return False, "root validation failed: %s" % exc


def process_case(case: c.Case, timeout: float = DEFAULT_TIMEOUT, verbose: bool = False) -> Processed:
    results = {}
    for name in oa.ORACLE_ORDER:
        if case.op not in oa.ORACLE_OPS[name]:
            continue
        if verbose:
            print("  oracle %s on %s" % (name, case.id), file=sys.stderr)
        results[name] = oa.run_oracle(name, case.op, case.inputs, timeout)

    normalised = {}
    for name, payload in results.items():
        if payload.get("status") == "ok":
            payload = normalise_payload(case, payload)
        normalised[name] = payload
    case.oracles = normalised

    label, clusters, winner_name, winner_payload = compute_consensus(case, normalised)
    if label == "no_oracle":
        return Processed(case, None, "skipped", "no ok oracle", 0, False)

    n_ok = sum(1 for payload in normalised.values() if payload.get("status") == "ok")
    if label == "disputed":
        cluster_sizes = ",".join(
            "%s:%d" % (cluster[0][0], len(cluster)) for cluster in clusters
        )
        probe_payload = clusters[0][0][1] if clusters else None
        if probe_payload is not None:
            try:
                with c.time_limit(5.0):
                    _first_ok_probe_scalar(case, probe_payload)  # diagnostics only
            except Exception:
                pass
        return Processed(
            case,
            None,
            "disputed",
            "two ok oracles disagree (%s)" % cluster_sizes,
            n_ok,
            False,
        )

    # Consensus reached: agree with a curator-supplied expected if present.
    if case.expected is not None and not expected_matches(case, case.expected, winner_payload):
        return Processed(
            case, None, "disputed", "curator expected disagrees with all ok oracles", n_ok, False
        )

    try:
        with c.time_limit(15.0):
            expected = (
                case.expected if case.expected is not None else build_expected(case, winner_payload)
            )
    except Exception as exc:
        return Processed(case, None, "skipped", "cannot build expected: %s" % exc, n_ok, False)

    winners = [item for cluster in clusters for item in cluster]
    for oracle_name, payload in winners:
        if not expected_matches(case, expected, payload):
            return Processed(
                case,
                None,
                "skipped",
                "derived expected does not match oracle %s" % oracle_name,
                n_ok,
                False,
            )
    try:
        with c.time_limit(20.0):
            probes, verified, reason = build_probes(case, expected, winners)
    except Exception as exc:
        return Processed(case, None, "skipped", "probe generation failed: %s" % exc, n_ok, False)

    if case.op in ("solve", "roots"):
        try:
            with c.time_limit(30.0):
                roots_ok, roots_reason = validate_root_solutions(case, expected, probes)
        except Exception as exc:
            roots_ok, roots_reason = False, "root validation failed: %s" % exc
        if not roots_ok:
            return Processed(
                case, None, "skipped", "root check: %s" % roots_reason, n_ok, False
            )

    scalar = c.expected_scalar_expression(case.verify_mode, case.op, expected, case.inputs)
    if scalar is not None:
        scalar_symbols = c.free_symbol_names(scalar)
        probe_symbols = scalar_symbols or case_input_symbols(case)
        if probe_symbols and not verified:
            # A finite constant result with input symbols should always be
            # probeable; a non-finite constant (e.g. limit -> oo) cannot be.
            nonfinite_constant = (
                not scalar_symbols and c.eval_expr_mp(scalar, [], {}) is None
            )
            if not nonfinite_constant:
                return Processed(case, None, "skipped", "unstable probes: %s" % reason, n_ok, False)

    frozen = c.Case(
        domain=case.domain,
        source=case.source,
        op=case.op,
        inputs=case.inputs,
        verify_mode=case.verify_mode,
        tier=case.tier,
        expected=expected,
        oracles=normalised,
        consensus=label,
        probes=probes,
        id=case.id,
    )
    return Processed(case, frozen, label, reason, n_ok, verified)


def _process_star(args):
    case, timeout, verbose = args
    try:
        return process_case(case, timeout, verbose)
    except Exception as exc:  # never lose a case to a worker crash
        return Processed(case, None, "skipped", "processing failed: %s" % exc, 0, False)


# ---------------------------------------------------------------------------
# Case loading
# ---------------------------------------------------------------------------


@dataclass
class LoadResult:
    cases: list[c.Case] = field(default_factory=list)
    skipped: list[tuple[Optional[c.Case], str]] = field(default_factory=list)
    duplicates: int = 0
    invalid: int = 0
    total_records: int = 0


def load_cases(paths: list[str], domain: Optional[str] = None, group: Optional[str] = None) -> LoadResult:
    result = LoadResult()
    selected_domains = None
    if domain:
        selected_domains = {domain}
    elif group:
        selected_domains = set(c.DOMAIN_GROUPS[group])

    records = []
    for path in paths:
        records.extend(c.read_jsonl(path))
    result.total_records = len(records)

    built = []
    for obj in records:
        try:
            case = c.normalize_raw_case(obj)
        except Exception as exc:
            result.invalid += 1
            result.skipped.append((None, "invalid raw case: %s" % exc))
            continue
        if selected_domains is not None and case.domain not in selected_domains:
            continue
        built.append(case)

    unique, duplicates = c.dedupe_cases(built)
    result.cases = unique
    result.duplicates = len(duplicates)
    for duplicate, original in duplicates:
        result.skipped.append((duplicate, "duplicate of %s" % original.id))
    return result


def prefilter(case: c.Case) -> Optional[str]:
    """Return a reason if the case is out of scope, else None."""
    if case.domain not in c.ALLOWED_DOMAINS:
        return "unknown domain %r" % case.domain
    if case.op not in c.ALLOWED_OPS:
        return "unknown op %r" % case.op
    expected_mode = c.OP_TO_VERIFY[case.op]
    if case.verify_mode != expected_mode and not (
        case.op in c.VERIFY_OVERRIDES and case.verify_mode in c.VERIFY_OVERRIDES[case.op]
    ):
        return "verify_mode %r does not match op %r" % (case.verify_mode, case.op)
    if case.op == "groebner":
        variables = set(case.inputs["vars"])
        free = set()
        for text in case.inputs["polys"]:
            free.update(c.free_symbol_names(text))
        extra = free - variables
        if extra:
            # Zym's groebner rejects parameters: every symbol in the input
            # must be one of the declared generators.
            return "groebner input has symbols outside vars: %s" % ", ".join(sorted(extra))
    if case.op in ("nroots", "definite_integrate"):
        free = [
            name
            for name in c.free_symbol_names(case.inputs["expr"])
            if name != case.inputs.get("var")
        ]
        if free:
            return "%s mp_numeric inputs must be ground" % case.op
    return None


# ---------------------------------------------------------------------------
# Stats and output
# ---------------------------------------------------------------------------


def _stats_skeleton(raw_cases: list[c.Case]):
    domains = [d for d in c.ALLOWED_DOMAINS if any(case.domain == d for case in raw_cases)]
    stats = {
        "totalRaw": len(raw_cases),
        "totalFrozen": 0,
        "skippedOutOfScope": 0,
        "domains": [
            {
                "domain": domain,
                "raw": sum(1 for case in raw_cases if case.domain == domain),
                "frozen": 0,
                "agreed": 0,
                "single_oracle": 0,
                "disputed": 0,
                "skipped": 0,
            }
            for domain in domains
        ],
        "oracleCoverage": [
            {
                "oracle": name,
                "cases": 0,
                "ok": 0,
                "unsupported": 0,
                "inert": 0,
                "error": 0,
                "timeout": 0,
            }
            for name in oa.ORACLE_ORDER
        ],
    }
    return stats


def build_stats(
    raw_cases: list[c.Case],
    processed: list[Processed],
    out_of_scope: int,
    skipped_by_domain: Optional[dict] = None,
) -> dict:
    stats = _stats_skeleton(raw_cases)
    stats["skippedOutOfScope"] = out_of_scope
    by_domain = {row["domain"]: row for row in stats["domains"]}
    coverage = {row["oracle"]: row for row in stats["oracleCoverage"]}
    for domain, count in (skipped_by_domain or {}).items():
        row = by_domain.get(domain)
        if row is not None:
            row["skipped"] += count
    frozen_total = 0
    for item in processed:
        if item.frozen is not None:
            frozen_total += 1
        row = by_domain.get(item.case.domain)
        if row is not None:
            if item.frozen is not None:
                row["frozen"] += 1
            if item.outcome == "agreed":
                row["agreed"] += 1
            elif item.outcome == "single_oracle":
                row["single_oracle"] += 1
            elif item.outcome == "disputed":
                row["disputed"] += 1
            else:
                row["skipped"] += 1
        for name, payload in item.case.oracles.items():
            if name not in coverage:
                continue
            entry = coverage[name]
            status = payload.get("status", "error")
            entry["cases"] += 1
            if status in entry:
                entry[status] += 1
            else:
                entry["error"] += 1
    stats["totalFrozen"] = frozen_total
    return stats


def write_outputs(corpus_dir: str, stats_path: str, raw_cases: list[c.Case], processed: list[Processed], stats: dict):
    os.makedirs(corpus_dir, exist_ok=True)
    by_domain = {}
    for item in processed:
        if item.frozen is not None:
            by_domain.setdefault(item.frozen.domain, []).append(item.frozen)
    selected_domains = sorted({case.domain for case in raw_cases})
    for domain in selected_domains:
        path = os.path.join(corpus_dir, domain + ".jsonl")
        c.emit_jsonl(path, by_domain.get(domain, []))
    os.makedirs(os.path.dirname(os.path.abspath(stats_path)) or ".", exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, sort_keys=False)
        handle.write("\n")


def print_summary(stats: dict) -> None:
    print(
        "%-13s %5s %7s %7s %7s %7s %8s"
        % ("domain", "raw", "frozen", "agreed", "single", "disputed", "skipped")
    )
    for row in stats["domains"]:
        print(
            "%-13s %5d %7d %7d %7d %7d %8d"
            % (
                row["domain"],
                row["raw"],
                row["frozen"],
                row["agreed"],
                row["single_oracle"],
                row["disputed"],
                row["skipped"],
            )
        )
    print(
        "totalRaw=%d totalFrozen=%d skippedOutOfScope=%d"
        % (stats["totalRaw"], stats["totalFrozen"], stats["skippedOutOfScope"])
    )
    print("oracle coverage:")
    for row in stats["oracleCoverage"]:
        if row["cases"] == 0:
            continue
        print(
            "  %-11s cases=%4d ok=%4d unsupported=%4d inert=%4d error=%3d timeout=%3d"
            % (
                row["oracle"],
                row["cases"],
                row["ok"],
                row["unsupported"],
                row["inert"],
                row["error"],
                row["timeout"],
            )
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def run(raw_cases: list[c.Case], jobs: int, timeout: float, verbose: bool):
    cases = []
    out_of_scope = 0
    skipped_by_domain = {}
    for case in raw_cases:
        reason = prefilter(case)
        if reason is not None:
            out_of_scope += 1
            skipped_by_domain[case.domain] = skipped_by_domain.get(case.domain, 0) + 1
            if verbose:
                print("SKIP %s: %s" % (case.id, reason), file=sys.stderr)
            continue
        cases.append(case)

    if jobs <= 1:
        processed = [process_case(case, timeout, verbose) for case in cases]
    else:
        import multiprocessing as mp

        try:
            context = mp.get_context("fork")
        except ValueError:  # non-POSIX
            context = mp.get_context()
        with context.Pool(processes=jobs) as pool:
            processed = pool.map(
                _process_star, [(case, timeout, verbose) for case in cases], chunksize=1
            )
    oa.close_all()
    for item in processed:
        if item.outcome == "disputed":
            print("DISPUTED %s (%s): %s" % (item.case.id, item.case.op, item.reason), file=sys.stderr)
        elif item.frozen is None:
            print("SKIPPED  %s (%s): %s" % (item.case.id, item.case.op, item.reason), file=sys.stderr)
    return processed, out_of_scope, skipped_by_domain


def load_raw_paths(root: str) -> list[str]:
    return sorted(glob.glob(os.path.join(root, "cases_raw", "*.jsonl")))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Harvest and freeze the Zym golden corpus from black-box oracles.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="run the built-in 24-case smoke set")
    mode.add_argument("--all", action="store_true", help="harvest every case under cases_raw/")
    mode.add_argument("--group", metavar="KEY", help="harvest one domain group: %s" % ", ".join(c.DOMAIN_GROUPS))
    mode.add_argument("--domain", metavar="NAME", help="harvest one domain: %s" % ", ".join(c.ALLOWED_DOMAINS))
    mode.add_argument("--report", action="store_true", help="print the last stats.json")
    parser.add_argument("--jobs", type=int, default=1, help="parallel case workers (default 1)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="per-oracle per-case seconds (default 2)")
    parser.add_argument("--out", metavar="DIR", help="corpus output directory")
    parser.add_argument("--stats", metavar="FILE", help="stats.json path")
    parser.add_argument("--verbose", action="store_true", help="log each oracle call and skip reason")
    args = parser.parse_args(argv)

    if args.report:
        stats_path = args.stats or DEFAULT_STATS
        if not os.path.isfile(stats_path):
            print("no stats file at %s; run a harvest first" % stats_path, file=sys.stderr)
            return 2
        with open(stats_path, "r", encoding="utf-8") as handle:
            print_summary(json.load(handle))
        return 0

    if not (args.smoke or args.all or args.group or args.domain):
        parser.print_help()
        return 2

    if args.group and args.group not in c.DOMAIN_GROUPS:
        print("unknown group %r; choose from %s" % (args.group, ", ".join(c.DOMAIN_GROUPS)), file=sys.stderr)
        return 2
    if args.domain and args.domain not in c.ALLOWED_DOMAINS:
        print("unknown domain %r; choose from %s" % (args.domain, ", ".join(c.ALLOWED_DOMAINS)), file=sys.stderr)
        return 2

    if args.smoke:
        corpus_dir = SMOKE_CORPUS_DIR
        stats_path = SMOKE_STATS
        raw_cases = smoke_cases()
        processed, out_of_scope, skipped_by_domain = run(
            raw_cases, args.jobs, args.timeout, args.verbose
        )
    else:
        corpus_dir = args.out or DEFAULT_CORPUS_DIR
        stats_path = args.stats or DEFAULT_STATS
        paths = load_raw_paths(HERE)
        if not paths:
            print("no cases_raw/*.jsonl files under %s" % HERE, file=sys.stderr)
            return 2
        loaded = load_cases(paths, domain=args.domain, group=args.group)
        for _case, reason in loaded.skipped:
            if args.verbose:
                print("SKIP %s" % reason, file=sys.stderr)
        processed, out_of_scope, skipped_by_domain = run(
            loaded.cases, args.jobs, args.timeout, args.verbose
        )
        out_of_scope += loaded.invalid

    all_raw = raw_cases if args.smoke else loaded.cases
    stats = build_stats(all_raw, processed, out_of_scope, skipped_by_domain)
    write_outputs(corpus_dir, stats_path, all_raw, processed, stats)
    print_summary(stats)

    if args.smoke:
        verified = [
            item
            for item in processed
            if item.frozen is not None and item.n_ok >= 1 and item.probes_verified
        ]
        probe_bearing = sum(
            1
            for item in processed
            if item.frozen is not None
            and c.expected_scalar_expression(
                item.frozen.verify_mode, item.frozen.op, item.frozen.expected or {}, item.frozen.inputs
            )
        )
        print(
            "smoke: %d cases, %d frozen, %d probe-bearing, %d probe-verified"
            % (len(processed), sum(1 for item in processed if item.frozen), probe_bearing, len(verified))
        )
        if len(verified) < 20:
            print(
                "smoke FAILED: need at least 20 cases with an ok oracle and verified probes, got %d"
                % len(verified),
                file=sys.stderr,
            )
            return 1
        print("smoke PASSED")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
