#!/usr/bin/env python3
"""Shared schema, conversion, normalisation and probe helpers for the
Zym golden-corpus oracle harvester.

This module is the single source of truth for:

* the frozen JSONL schema and its dataclass (`Case`);
* deterministic case ids and input dedupe keys;
* the SymPy-syntax -> Zym-infix expression converter and the Zym-scope
  filter (no special functions, no Piecewise/RootOf, no inert
  Integral/Sum, no matrices inside expressions, no floats);
* provenance tags and the licence policy for contributing suites;
* canonical normalisation of oracle outputs;
* deterministic probe generation and 40-dps mpmath evaluation;
* mathematical comparison of oracle results (the consensus primitive);
* the canonical row-style Hermite normal form used to normalise the
  differing HNF conventions of the oracles.

All expressions in the corpus are strings in Zym infix syntax:
``^`` is power, ``*``/``/``/``+``/``-`` are binary, functions are
``sin cos tan cot sec csc exp log sqrt abs sinh cosh tanh asin atan``,
constants are ``pi``, ``E``, ``I``, ``oo``, ``neginfinity``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import signal
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Optional

import mpmath as mp
import sympy as sp

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

ALLOWED_DOMAINS = [
    "poly",
    "factor",
    "gcd",
    "resultant",
    "linalg",
    "simplify",
    "trig",
    "diff",
    "series",
    "limit",
    "integrate",
    "sum",
    "solve",
    "groebner",
    "assumptions",
    "nroots",
]

ALLOWED_OPS = [
    "expand",
    "cancel",
    "factor",
    "factor_list",
    "gcd",
    "resultant",
    "simplify",
    "trigsimp",
    "fu",
    "powsimp",
    "radsimp",
    "sqrtdenest",
    "diff",
    "series",
    "limit",
    "integrate",
    "definite_integrate",
    "sum",
    "solve",
    "roots",
    "nroots",
    "groebner",
    "det",
    "solve_linear",
    "hnf",
    "snf",
    "ask",
]

ALLOWED_VERIFY_MODES = [
    "exact_canonical",
    "multiset_up_to_unit",
    "equiv_with_probes",
    "antiderivative_with_probes",
    "reduced_groebner",
    "mp_numeric",
]

ALLOWED_TIERS = ["core", "frontier"]

# Explicit op -> verify-mode map.  This covers exactly ALLOWED_OPS; the
# harvesting brief's prose mentions apart/together but its explicit
# allowed-ops list omits them, and the frozen schema is authoritative.
OP_TO_VERIFY = {
    "expand": "exact_canonical",
    "cancel": "exact_canonical",
    "factor": "multiset_up_to_unit",
    "factor_list": "multiset_up_to_unit",
    "gcd": "multiset_up_to_unit",
    "resultant": "exact_canonical",
    "simplify": "equiv_with_probes",
    "trigsimp": "equiv_with_probes",
    "fu": "equiv_with_probes",
    "powsimp": "equiv_with_probes",
    "radsimp": "equiv_with_probes",
    "sqrtdenest": "equiv_with_probes",
    "diff": "exact_canonical",
    "series": "equiv_with_probes",
    "limit": "exact_canonical",
    "integrate": "antiderivative_with_probes",
    "definite_integrate": "mp_numeric",
    "sum": "equiv_with_probes",
    "solve": "multiset_up_to_unit",
    "roots": "multiset_up_to_unit",
    "nroots": "mp_numeric",
    "groebner": "reduced_groebner",
    "det": "exact_canonical",
    "solve_linear": "exact_canonical",
    "hnf": "exact_canonical",
    "snf": "exact_canonical",
    "ask": "exact_canonical",
}

# sum is the one op where the ask allows either of two modes.
VERIFY_OVERRIDES = {"sum": {"equiv_with_probes", "mp_numeric"}}

DOMAIN_GROUPS = {
    "algebra": ["poly", "factor", "gcd", "resultant"],
    "rewrite": ["simplify", "trig"],
    "calculus": ["diff", "series", "limit", "integrate", "sum"],
    "solve": ["solve", "groebner", "nroots"],
    "linalg": ["linalg"],
    "assumptions": ["assumptions"],
}

# Authoring targets, not enforced caps.  The full harvest may legitimately
# contain more; the workflow trims to these numbers when it builds the final
# corpus.  ``frontier`` is a global pool of ~50 hard, genuine CAS edge cases.
DOMAIN_QUOTAS = {
    "poly": 200,
    "factor": 150,
    "gcd": 100,
    "resultant": 100,
    "linalg": 120,
    "simplify": 200,
    "trig": 150,
    "diff": 150,
    "series": 150,
    "limit": 120,
    "integrate": 150,
    "sum": 100,
    "solve": 150,
    "groebner": 100,
    "assumptions": 80,
    "nroots": 100,
}
FRONTIER_QUOTA = 50

# Provenance policy.  Only these suites may contribute expression *strings*.
PROVENANCE_LICENSES = {
    "sympy": "BSD-3-Clause",
    "symengine": "MIT",
    "simplipy": "MIT",
    "alkahest": "Apache-2.0",
    # Hand-written cases by the curators themselves are original work.
    "curated": "hand-written (no third-party source)",
}

# GPL/LGPL/source-available engines are black-box oracles only.
BLACK_BOX_ORACLES = ["flint", "giac", "ginacsympy", "msolve", "symbolica"]

REJECTED_SUITES = {
    "flint": "GPL-3.0: black-box oracle only, no test/source extraction",
    "giac": "GPL-3.0+: black-box oracle only, no test/source extraction",
    "ginacsympy": "GiNaC GPL family: black-box oracle only",
    "msolve": "GPL-2.0: black-box oracle only",
    "symbolica": "Source-Available License 1.0 forbids oracle use for a CAS",
    "alkahest_source": "Alkahest is Apache-2.0 but unavailable offline; no extraction run",
}

# Functions Zym's infix parser accepts (crates/zym-syntax/src/registry.rs:9-34).
ZYM_FUNCS = {
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "exp",
    "log",
    "ln",
    "sqrt",
    "abs",
    "sinh",
    "cosh",
    "tanh",
    "asin",
    "arcsin",
    "atan",
    "arctan",
}

# SymPy function class names that convert to a Zym built-in.
_SYMPY_ALLOWED_FUNCTION_CLASSES = {
    "sin",
    "cos",
    "tan",
    "cot",
    "sec",
    "csc",
    "exp",
    "log",
    "Abs",
    "sinh",
    "cosh",
    "tanh",
    "asin",
    "atan",
}

# Free-symbol names that Zym's default parser would read as constants.
_AMBIGUOUS_SYMBOL_NAMES = {"e", "E", "i", "I"}
_CONSTANT_NAMES = {"pi", "oo", "inf", "infinity", "neginfinity"}
_RESERVED_VARIABLE_NAMES = _AMBIGUOUS_SYMBOL_NAMES | _CONSTANT_NAMES | {
    "const_e",
    "const_i",
    "nan",
    "zoo",
    "True",
    "False",
}

_S_ATTRIBUTES = {
    "Half": "(1/2)",
    "One": "1",
    "Zero": "0",
    "NegativeOne": "-1",
    "Exp1": "E",
    "Pi": "pi",
    "ImaginaryUnit": "I",
    "Infinity": "oo",
    "NegativeInfinity": "-oo",
}

_SUITE_RE = re.compile(r"^([a-z][a-z0-9_]*):([^#\s]+)(?:#(.+))?$")
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*_[a-z_]+_[0-9a-f]{12}$")

mp.mp.dps = 40


class ScopeError(ValueError):
    """An expression (or a case) is outside the Zym golden-corpus scope."""


class CaseError(ValueError):
    """A raw case does not conform to the schema."""


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def stable_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@contextmanager
def time_limit(seconds: float):
    """SIGALRM-based wall-clock guard for in-process symbolic comparisons.

    In a non-main thread (or a platform without SIGALRM) this is a no-op;
    the oracle workers have their own hard kill in ``oracle_adapters``.
    """
    if seconds <= 0 or not hasattr(signal, "SIGALRM") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def _handler(_signum, _frame):
        raise TimeoutError("symbolic comparison exceeded %.3fs" % seconds)

    previous = signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def prov(suite: str, module: str, test: Optional[str] = None) -> str:
    """Build a provenance tag: ``suite:module[#test]``.

    ``module`` is a path relative to the suite root, e.g.
    ``simplify/tests/test_fu.py``.
    """
    suite = suite.lower()
    if suite not in PROVENANCE_LICENSES:
        reason = REJECTED_SUITES.get(suite, "not a permissively licensed contributing suite")
        raise ScopeError("provenance suite %r is not allowed: %s" % (suite, reason))
    if not module or any(c.isspace() for c in module):
        raise ScopeError("provenance module must be a non-empty path without spaces")
    tag = "%s:%s" % (suite, module)
    if test:
        if any(c.isspace() for c in test):
            raise ScopeError("provenance test name may not contain whitespace")
        tag += "#" + test
    return tag


def parse_provenance(tag: str):
    m = _SUITE_RE.match(tag or "")
    if not m:
        raise CaseError("bad provenance tag %r (expected suite:module[#test])" % (tag,))
    suite, module, test = m.group(1), m.group(2), m.group(3)
    if suite not in PROVENANCE_LICENSES:
        raise CaseError("provenance suite %r is not permissively licensed" % suite)
    return suite, module, test


def provenance_license(tag: str) -> str:
    suite, _module, _test = parse_provenance(tag)
    return PROVENANCE_LICENSES[suite]


# ---------------------------------------------------------------------------
# SymPy-syntax -> Zym-infix converter
# ---------------------------------------------------------------------------


def _dotted_name(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return None if base is None else base + "." + node.attr
    return None


def _int_literal(node: ast.AST) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_int_literal(node.operand)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _int_literal(node.operand)
    raise ScopeError("expected an integer literal, got %s" % type(node).__name__)


def _wrap(s: str) -> str:
    return "(%s)" % s


class _ZymConverter:
    def convert(self, node: ast.AST) -> str:
        method = getattr(self, "_" + type(node).__name__, None)
        if method is None:
            raise ScopeError("unsupported Python syntax: %s" % type(node).__name__)
        return method(node)

    def _Expression(self, node):
        return self.convert(node.body)

    def _Constant(self, node):
        value = node.value
        if isinstance(value, bool):
            raise ScopeError("boolean literal is not an expression")
        if isinstance(value, int):
            return str(value)
        if isinstance(value, float):
            raise ScopeError("float literal %r is out of scope (use an exact rational)" % value)
        if isinstance(value, complex):
            raise ScopeError("complex literal is out of scope")
        raise ScopeError("string/bytes literal is out of scope")

    def _Name(self, node):
        name = node.id
        if name in ("True", "False", "None"):
            raise ScopeError("boolean/None name in expression")
        if name == "I":
            return "I"
        if name == "E":
            return "E"
        if name == "pi":
            return "pi"
        if name == "oo":
            return "oo"
        if name in ("nan", "zoo"):
            raise ScopeError("non-finite constant %r is out of scope" % name)
        if name in ("e", "i"):
            raise ScopeError("symbol %r is ambiguous in Zym (parsed as a constant)" % name)
        if name in ZYM_FUNCS:
            raise ScopeError("bare function name %r in expression" % name)
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise ScopeError("invalid variable name %r" % name)
        return name

    def _Attribute(self, node):
        dotted = _dotted_name(node) or ""
        parts = dotted.split(".")
        last = parts[-1]
        if len(parts) >= 2 and parts[-2] == "S" and last in _S_ATTRIBUTES:
            return _S_ATTRIBUTES[last]
        if last in ("pi", "oo", "NegativeInfinity"):
            return {"pi": "pi", "oo": "oo", "NegativeInfinity": "-oo"}[last]
        if last == "E":
            return "E"
        if last == "I":
            return "I"
        raise ScopeError("unsupported attribute access %r" % dotted)

    def _UnaryOp(self, node):
        operand = self.convert(node.operand)
        if isinstance(node.op, ast.USub):
            return "-" + _wrap(operand) if not _is_atom(operand) else "-" + operand
        if isinstance(node.op, ast.UAdd):
            return operand
        raise ScopeError("unsupported unary operator %s" % type(node.op).__name__)

    def _BinOp(self, node):
        left = self.convert(node.left)
        right = self.convert(node.right)
        if isinstance(node.op, ast.Pow):
            return "%s^(%s)" % (_wrap(left) if not _is_atom(left) else left, right)
        if isinstance(node.op, ast.Add):
            return "(%s + %s)" % (left, right)
        if isinstance(node.op, ast.Sub):
            return "(%s - %s)" % (left, right)
        if isinstance(node.op, ast.Mult):
            return "(%s*%s)" % (left, right)
        if isinstance(node.op, ast.Div):
            return "(%s/%s)" % (left, right)
        raise ScopeError(
            "binary operator %s is out of scope (SymPy tests must use ** for power)"
            % type(node.op).__name__
        )

    def _Call(self, node):
        dotted = _dotted_name(node.func) or ""
        name = dotted.split(".")[-1]
        args = node.args
        if any(isinstance(a, ast.Starred) for a in args):
            raise ScopeError("starred call arguments are out of scope (%s)" % name)
        if node.keywords:
            raise ScopeError("keyword arguments are out of scope (%s)" % name)

        if name in ("Rational", "rational"):
            if len(args) != 2:
                raise ScopeError("Rational() takes two integer arguments")
            p, q = _int_literal(args[0]), _int_literal(args[1])
            if q == 0:
                raise ScopeError("Rational() denominator is zero")
            return "(%d/%d)" % (p, q) if q != 1 else str(p)
        if name in ("Integer", "int") and len(args) == 1:
            return str(_int_literal(args[0]))
        if name == "S" and len(args) == 1:
            return str(_int_literal(args[0]))
        if name in ("Float", "RealNumber", "Complex"):
            raise ScopeError("float/complex constructor %s is out of scope" % name)
        if name == "sqrt" and len(args) == 1:
            return "sqrt(%s)" % self.convert(args[0])
        if name == "root" and len(args) == 2:
            base = self.convert(args[0])
            n = _int_literal(args[1])
            return "%s^(1/%d)" % (_wrap(base) if not _is_atom(base) else base, n)
        if name == "Abs" and len(args) == 1:
            return "abs(%s)" % self.convert(args[0])
        if name in ZYM_FUNCS and len(args) == 1:
            out_name = "abs" if name == "abs" else name
            return "%s(%s)" % (out_name, self.convert(args[0]))
        raise ScopeError("call to %r is out of scope" % (dotted or name))

    # Anything not listed above is rejected by convert().
    def _List(self, node):
        raise ScopeError("list literals inside expressions are out of scope")

    def _Tuple(self, node):
        raise ScopeError("tuple literals inside expressions are out of scope")

    def _Dict(self, node):
        raise ScopeError("dict literals inside expressions are out of scope")


def _is_atom(s: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*|\d+", s))


def ast_to_zym(node_or_text) -> str:
    """Convert a Python/SymPy-syntax AST (or source text) to Zym infix."""
    if isinstance(node_or_text, str):
        try:
            tree = ast.parse(node_or_text.strip(), mode="eval")
        except SyntaxError as exc:
            raise ScopeError("not a parseable expression: %s" % exc) from exc
    else:
        tree = node_or_text
    return _ZymConverter().convert(tree)


def sympify_zym(text: str):
    """Parse a Zym-infix expression string into a SymPy expression."""
    if not isinstance(text, str) or not text.strip():
        raise ScopeError("empty expression")
    if "__" in text or ";" in text:
        raise ScopeError("expression contains a forbidden token: %r" % text)
    # Zym spells -oo as ``neginfinity`` in some printers; SymPy knows oo.
    text = re.sub(r"\bneginfinity\b", "-oo", text)
    text = re.sub(r"\binfinity\b", "oo", text)
    try:
        expr = sp.sympify(text, convert_xor=True, rational=True)
    except Exception as exc:  # sympify raises many types
        raise ScopeError("cannot parse expression %r: %s" % (text, exc)) from exc
    if not isinstance(expr, sp.Basic):
        raise ScopeError("not an expression: %r" % text)
    return expr


def to_zym(expr) -> str:
    """Render a SymPy expression as Zym infix (``**`` -> ``^``, Abs -> abs)."""
    text = sp.sstr(expr)
    text = text.replace("**", "^")
    text = re.sub(r"\bAbs\(", "abs(", text)
    return text


def sympy_scope_violations(expr) -> list[str]:
    """Return every reason ``expr`` is outside the Zym golden-corpus scope."""
    problems: list[str] = []
    if not isinstance(expr, sp.Basic):
        return ["not a SymPy expression"]
    if expr.has(sp.Float):
        problems.append("floating-point coefficient (use an exact rational)")
    if expr.has(sp.nan):
        problems.append("nan")
    if expr.has(sp.zoo):
        problems.append("complex infinity (zoo)")
    for sub in sp.preorder_traversal(expr):
        cls = type(sub).__name__
        if isinstance(sub, sp.Symbol):
            name = sub.name
            if name in _AMBIGUOUS_SYMBOL_NAMES:
                problems.append("symbol %r is parsed as a constant by Zym" % name)
            elif name in _CONSTANT_NAMES:
                problems.append("symbol %r shadows a built-in constant" % name)
            elif not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                problems.append("invalid symbol name %r" % name)
        elif isinstance(sub, sp.Function):
            if cls not in _SYMPY_ALLOWED_FUNCTION_CLASSES:
                problems.append("special function %s is out of scope" % cls)
        elif cls in {
            "Derivative",
            "Integral",
            "Sum",
            "Product",
            "Limit",
            "Piecewise",
            "RootOf",
            "ComplexRootOf",
            "RootSum",
            "AccumBounds",
            "AccumulationBounds",
            "ConditionSet",
            "ImageSet",
            "Union",
            "Intersection",
            "Interval",
            "Matrix",
            "MatrixExpr",
            "ImmutableMatrix",
            "MatrixSymbol",
            "Tuple",
            "List",
            "FiniteSet",
            "Subs",
            "Indexed",
            "Idx",
            "Relational",
            "BooleanTrue",
            "BooleanFalse",
        }:
            problems.append("%s is out of scope" % cls)
        elif type(sub).__name__ in ("Equality", "Unequality", "StrictLessThan", "LessThan", "StrictGreaterThan", "GreaterThan"):
            problems.append("relation is out of scope")
    # de-duplicate while preserving order
    seen = set()
    out = []
    for p in problems:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def assert_scope(expr) -> None:
    problems = sympy_scope_violations(expr)
    if problems:
        raise ScopeError("; ".join(problems))


_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TEXT_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_+-*/^(). \t")
_TEXT_CONSTANTS = {"pi", "E", "I", "oo", "inf", "infinity", "neginfinity"}


def zym_text_violations(text: str) -> list[str]:
    """Token-level check that ``text`` is Zym infix, not just SymPy syntax.

    This catches SymPy objects whose ``sstr`` is not Zym syntax
    (``AccumBounds(-oo, oo)``, ``ConditionSet(...)``, matrices, lists, ...).
    """
    problems: list[str] = []
    if "**" in text:
        problems.append("'**' is not Zym syntax (use '^')")
    for ch in text:
        if ch not in _TEXT_CHARS:
            problems.append("character %r is not valid in Zym infix" % ch)
            break
    if "," in text:
        problems.append("comma is not valid in a scalar Zym expression")
    for match in _IDENTIFIER_RE.finditer(text):
        name = match.group(0)
        rest = text[match.end() :]
        # Scientific notation: the exponent marker is not a symbol.
        if (
            name in ("e", "E")
            and match.start() > 0
            and text[match.start() - 1] in "0123456789."
            and re.match(r"[+-]?\d", rest)
        ):
            continue
        is_call = rest.lstrip().startswith("(")
        if is_call:
            if name not in ZYM_FUNCS:
                problems.append("call to %r is not a Zym built-in" % name)
        else:
            if name in ZYM_FUNCS:
                problems.append("bare function name %r" % name)
            elif name in _TEXT_CONSTANTS:
                continue
            elif name in ("e", "i", "nan", "zoo", "const_e", "const_i", "True", "False", "None"):
                problems.append("token %r is not allowed" % name)
            elif not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
                problems.append("invalid identifier %r" % name)
    seen = set()
    out = []
    for problem in problems:
        if problem not in seen:
            seen.add(problem)
            out.append(problem)
    return out


def assert_zym_parseable(text: str) -> None:
    problems = zym_text_violations(text)
    if problems:
        raise ScopeError("; ".join(problems))
    assert_scope(sympify_zym(text))


def scope_violations(text: str) -> list[str]:
    """Scope-check a Zym-infix expression string."""
    text_problems = zym_text_violations(text)
    try:
        expr = sympify_zym(text)
    except ScopeError as exc:
        return text_problems + [str(exc)]
    return text_problems + sympy_scope_violations(expr)


def free_symbol_names(expr_or_text) -> list[str]:
    expr = sympify_zym(expr_or_text) if isinstance(expr_or_text, str) else expr_or_text
    return sorted(s.name for s in expr.free_symbols)


# ---------------------------------------------------------------------------
# Canonicalisation and comparison
# ---------------------------------------------------------------------------


def canonical_expr(text: str, do_expand: bool = True) -> str:
    """Canonical Zym-infix string for a scalar expression.

    The default is ``expand``-normalisation.  Op-specific normal forms live in
    :func:`canonical_for_op`; consumers must still compare mathematically
    (exact canonical difference or probes), never by byte equality.
    """
    expr = sympify_zym(text)
    if do_expand:
        try:
            with time_limit(3.0):
                expr = sp.expand(expr)
        except Exception:
            pass
    out = to_zym(expr)
    assert_zym_parseable(out)
    return out


def canonical_for_op(op: str, text: str, inputs: Optional[dict] = None) -> str:
    """Op-aware canonical representative for an oracle result."""
    expr = sympify_zym(text)
    inputs = inputs or {}
    try:
        with time_limit(4.0):
            if op == "expand":
                expr = sp.expand(expr)
            elif op == "cancel":
                expr = sp.cancel(expr)
            elif op == "together":
                expr = sp.together(expr)
            elif op == "apart":
                var = sp.Symbol(inputs.get("var", "x"))
                expr = sp.apart(expr, var)
            elif op in ("simplify", "trigsimp", "fu", "powsimp", "radsimp", "sqrtdenest", "sum"):
                expr = sp.simplify(expr)
            elif op in ("series", "diff", "integrate"):
                expr = sp.expand(expr)
            elif op in ("limit", "resultant", "det", "solve_linear"):
                expr = sp.simplify(expr)
            else:
                expr = sp.expand(expr)
    except Exception:
        pass
    out = to_zym(expr)
    assert_zym_parseable(out)
    return out


def canonical_factor(text: str) -> str:
    """Canonicalise one factor without expanding it into a sum of products."""
    expr = sympify_zym(text)
    if expr.is_Add:
        # A factor is normally irreducible; keep it structurally as-is.
        out = to_zym(expr)
    else:
        try:
            with time_limit(3.0):
                out = to_zym(sp.expand(expr))
        except Exception:
            out = to_zym(expr)
    assert_zym_parseable(out)
    return out


def _obj_equiv(a, b, seed: str, timeout: float = 3.0) -> bool:
    """Mathematical equivalence of two SymPy expressions.

    Exact structural/expanded zero first, then a bounded ``simplify``, then
    deterministic high-precision evaluation in the upper half plane.
    """
    if a == b:
        return True
    try:
        with time_limit(timeout):
            diff = sp.expand(a - b)
        if diff == 0:
            return True
    except Exception:
        pass
    try:
        with time_limit(timeout):
            if sp.simplify(a - b) == 0:
                return True
    except Exception:
        pass
    syms = sorted(a.free_symbols | b.free_symbols, key=lambda s: s.name)
    if not syms:
        try:
            with time_limit(timeout):
                va = sympy_to_mpc(a)
                vb = sympy_to_mpc(b)
            return bool(abs(va - vb) <= mp.mpf("1e-30") * max(1, abs(va)))
        except Exception:
            return False
    names = [s.name for s in syms]
    points = gen_probe_points(seed, names, 6)
    aa, bb = to_zym(a), to_zym(b)
    finite = 0
    for point in points:
        va = eval_expr_mp(aa, names, point)
        vb = eval_expr_mp(bb, names, point)
        if va is None or vb is None:
            continue
        finite += 1
        if abs(va - vb) > mp.mpf("1e-30") * max(1, abs(va), abs(vb)):
            return False
    return finite >= 3


def expr_equiv(a, b, seed: str = "equiv", timeout: float = 3.0) -> bool:
    """Mathematical equivalence of two Zym-infix expression strings."""
    try:
        ea = sympify_zym(a) if isinstance(a, str) else a
        eb = sympify_zym(b) if isinstance(b, str) else b
    except ScopeError:
        return False
    return _obj_equiv(ea, eb, seed, timeout)


def sympy_to_mpc(expr, dps: int = 40):
    """Convert a constant SymPy expression to mpmath at ``dps`` digits."""
    with mp.workdps(dps):
        value = sp.N(expr, dps)
        re, im = value.as_real_imag()
        return mp.mpc(mp.mpf(sp.sstr(re)), mp.mpf(sp.sstr(im)))


def antiderivative_equiv(a: str, b: str, integrand: str, var: str, seed: str = "antideriv") -> bool:
    """Two antiderivatives agree iff both differentiate to the integrand."""
    va, vb, f = sp.Symbol(var), sp.Symbol(var), sympify_zym(integrand)
    ea, eb = sympify_zym(a), sympify_zym(b)
    try:
        if not _obj_equiv(sp.diff(ea, va), f, seed + ":a"):
            return False
        if not _obj_equiv(sp.diff(eb, vb), f, seed + ":b"):
            return False
        return _obj_equiv(sp.diff(ea - eb, va), sp.Integer(0), seed + ":diff")
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Input normalisation, ids and dedupe
# ---------------------------------------------------------------------------


def _normalise_token(text: str) -> str:
    """Canonical token for inputs: exact number, or canonical SymPy srepr."""
    s = text.strip()
    if not s:
        return s
    if re.fullmatch(r"[-+]?(\d+(\.\d*)?|\.\d+)([eE][-+]?\d+)?", s) or re.fullmatch(
        r"[-+]?\d+\s*/\s*\d+", s
    ):
        try:
            return sp.sstr(sp.Rational(s.replace(" ", "")))
        except Exception:
            pass
    try:
        expr = sympify_zym(s)
        with time_limit(2.0):
            expr = sp.expand(expr)
        return sp.srepr(expr)
    except Exception:
        return " ".join(s.split())


def canonical_inputs(inputs: dict) -> dict:
    """Recursively normalise an inputs dict for dedupe and comparison keys."""

    def walk(value):
        if isinstance(value, str):
            return _normalise_token(value)
        if isinstance(value, (list, tuple)):
            return [walk(v) for v in value]
        if isinstance(value, dict):
            return {str(k): walk(v) for k, v in sorted(value.items())}
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        raise CaseError("input values must be strings, lists, dicts or ints; got %r" % (value,))

    return {str(k): walk(v) for k, v in sorted(inputs.items())}


def make_id(domain: str, op: str, inputs: dict) -> str:
    key = stable_json({"op": op, "inputs": canonical_inputs(inputs)})
    return "%s_%s_%s" % (domain, op, sha256_hex(key)[:12])


def dedupe_key(op: str, inputs: dict) -> str:
    return sha256_hex(stable_json({"op": op, "inputs": canonical_inputs(inputs)}))


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------


def read_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise CaseError("%s:%d: bad JSON: %s" % (path, lineno, exc)) from exc
            if not isinstance(obj, dict):
                raise CaseError("%s:%d: record is not a JSON object" % (path, lineno))
            records.append(obj)
    return records


def emit_jsonl(path: str, records: Iterable, sort_key=None) -> int:
    """Atomically write one JSON object per line. Returns the line count."""
    rows = []
    for record in records:
        if isinstance(record, Case):
            rows.append(record.to_json())
        elif isinstance(record, dict):
            rows.append(record)
        else:
            raise CaseError("cannot emit %r" % (type(record),))
    if sort_key is None:
        sort_key = lambda r: (r.get("domain", ""), r.get("op", ""), r.get("id", ""))
    rows.sort(key=sort_key)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")
    os.replace(tmp, path)
    return len(rows)


# ---------------------------------------------------------------------------
# Input-shape validation
# ---------------------------------------------------------------------------


def _require_strings(value, where: str, allow_symbols: bool = True) -> None:
    if isinstance(value, (str, int)):
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            _require_strings(item, "%s[%d]" % (where, i), allow_symbols)
        return
    raise CaseError("%s must be a string, int or list of those, got %r" % (where, type(value).__name__))


def validate_inputs(op: str, inputs: dict) -> list[str]:
    """Return a list of schema/scope violations for an op's inputs."""
    errors: list[str] = []
    if not isinstance(inputs, dict):
        return ["inputs must be an object"]

    def need(*keys: str):
        for key in keys:
            if key not in inputs:
                errors.append("missing input %r" % key)

    def check_expr(value, where):
        if not isinstance(value, str):
            errors.append("%s must be a string" % where)
            return
        try:
            expr = sympify_zym(value)
        except ScopeError as exc:
            errors.append("%s: %s" % (where, exc))
            return
        problems = sympy_scope_violations(expr)
        for problem in problems:
            errors.append("%s: %s" % (where, problem))

    def check_atom(value, where):
        if not isinstance(value, str):
            errors.append("%s must be a string" % where)
            return
        try:
            sympify_zym(value)
        except ScopeError as exc:
            errors.append("%s: %s" % (where, exc))

    scalar_ops = {
        "expand",
        "cancel",
        "simplify",
        "trigsimp",
        "fu",
        "powsimp",
        "radsimp",
        "sqrtdenest",
        "factor",
        "factor_list",
    }
    var_ops = {"diff", "integrate", "solve", "roots", "nroots"}

    if op in scalar_ops:
        need("expr")
        if "expr" in inputs:
            check_expr(inputs["expr"], "expr")
    elif op in var_ops:
        need("expr", "var")
        if "expr" in inputs:
            check_expr(inputs["expr"], "expr")
        check_atom(inputs.get("var"), "var")
    elif op == "series":
        need("expr", "var", "point", "order")
        check_expr(inputs.get("expr"), "expr")
        check_atom(inputs.get("var"), "var")
        check_atom(inputs.get("point"), "point")
        if not isinstance(inputs.get("order"), (int, str)):
            errors.append("order must be a positive integer")
        else:
            try:
                if int(inputs["order"]) < 1:
                    errors.append("order must be >= 1")
            except (TypeError, ValueError):
                errors.append("order must be an integer")
    elif op == "limit":
        need("expr", "var", "point")
        check_expr(inputs.get("expr"), "expr")
        check_atom(inputs.get("var"), "var")
        check_atom(inputs.get("point"), "point")
        if inputs.get("dir", "both") not in ("both", "left", "right"):
            errors.append("dir must be both/left/right")
    elif op == "definite_integrate":
        need("expr", "var", "lo", "hi")
        check_expr(inputs.get("expr"), "expr")
        check_atom(inputs.get("var"), "var")
        check_atom(inputs.get("lo"), "lo")
        check_atom(inputs.get("hi"), "hi")
    elif op == "sum":
        need("expr", "var", "lo", "hi")
        check_expr(inputs.get("expr"), "expr")
        check_atom(inputs.get("var"), "var")
        check_atom(inputs.get("lo"), "lo")
        check_atom(inputs.get("hi"), "hi")
    elif op in ("gcd", "resultant"):
        need("polys", "vars")
        polys = inputs.get("polys")
        if not isinstance(polys, list) or len(polys) != 2:
            errors.append("polys must be a list of exactly two expression strings")
        else:
            for i, poly in enumerate(polys):
                check_expr(poly, "polys[%d]" % i)
        vars_ = inputs.get("vars")
        if not isinstance(vars_, list) or not vars_ or not all(isinstance(v, str) for v in vars_):
            errors.append("vars must be a non-empty list of symbol names")
    elif op == "groebner":
        need("polys", "vars")
        polys = inputs.get("polys")
        if not isinstance(polys, list) or not polys:
            errors.append("polys must be a non-empty list")
        else:
            for i, poly in enumerate(polys):
                check_expr(poly, "polys[%d]" % i)
        vars_ = inputs.get("vars")
        if not isinstance(vars_, list) or not vars_ or not all(isinstance(v, str) for v in vars_):
            errors.append("vars must be a non-empty list of symbol names")
        if inputs.get("order", "grevlex") not in ("lex", "grlex", "grevlex"):
            errors.append("order must be lex/grlex/grevlex")
    elif op in ("det", "hnf", "snf"):
        need("entries")
        entries = inputs.get("entries")
        if not isinstance(entries, list) or not entries or not all(isinstance(r, list) for r in entries):
            errors.append("entries must be a non-empty list of rows")
        else:
            width = len(entries[0])
            if width == 0 or any(len(row) != width for row in entries):
                errors.append("entries must be a rectangular non-empty matrix")
            if op == "det" and len(entries) != width:
                errors.append("det needs a square matrix")
            for i, row in enumerate(entries):
                for j, cell in enumerate(row):
                    check_expr(cell, "entries[%d][%d]" % (i, j))
            if op in ("hnf", "snf"):
                symbolic = False
                for row in entries:
                    for cell in row:
                        try:
                            if sympify_zym(cell).free_symbols:
                                symbolic = True
                        except ScopeError:
                            pass
                if symbolic:
                    errors.append("%s needs an integer matrix (no free symbols)" % op)
    elif op == "solve_linear":
        need("entries", "rhs", "vars")
        entries = inputs.get("entries")
        if not isinstance(entries, list) or not entries:
            errors.append("entries must be a non-empty matrix")
        else:
            for i, row in enumerate(entries):
                if not isinstance(row, list) or len(row) != len(inputs.get("vars", [])):
                    errors.append("entries[%d] must have one cell per var" % i)
                    continue
                for j, cell in enumerate(row):
                    check_expr(cell, "entries[%d][%d]" % (i, j))
        rhs = inputs.get("rhs")
        if not isinstance(rhs, list) or len(rhs) != len(entries or []):
            errors.append("rhs must be a list with one entry per matrix row")
        else:
            for i, cell in enumerate(rhs):
                check_expr(cell, "rhs[%d]" % i)
        vars_ = inputs.get("vars")
        if not isinstance(vars_, list) or not vars_ or not all(isinstance(v, str) for v in vars_):
            errors.append("vars must be a non-empty list of symbol names")
    elif op == "ask":
        need("expr", "predicate")
        check_expr(inputs.get("expr"), "expr")
        if inputs.get("predicate") not in (
            "positive",
            "negative",
            "nonzero",
            "zero",
            "real",
            "complex",
            "integer",
            "rational",
            "even",
            "odd",
            "nonnegative",
            "nonpositive",
            "finite",
        ):
            errors.append("unsupported predicate %r" % (inputs.get("predicate"),))
        assumptions = inputs.get("assumptions", [])
        if not isinstance(assumptions, list) or not all(isinstance(a, str) for a in assumptions):
            errors.append("assumptions must be a list of strings")
        else:
            for a in assumptions:
                if a not in (
                    "positive",
                    "negative",
                    "nonzero",
                    "real",
                    "complex",
                    "integer",
                    "rational",
                    "even",
                    "odd",
                    "nonnegative",
                    "nonpositive",
                    "finite",
                ):
                    errors.append("unsupported assumption %r" % a)
    else:
        errors.append("unknown op %r" % op)

    # Every string in every known shape must be a string (no Python reprs).
    for key, value in inputs.items():
        try:
            _require_strings(value, key)
        except CaseError as exc:
            errors.append(str(exc))
    return errors


# ---------------------------------------------------------------------------
# Case dataclass
# ---------------------------------------------------------------------------


@dataclass
class Case:
    domain: str
    source: str
    op: str
    inputs: dict
    verify_mode: str = ""
    tier: str = "core"
    expected: Optional[dict] = None
    oracles: dict = field(default_factory=dict)
    consensus: Optional[str] = None
    probes: list = field(default_factory=list)
    id: str = ""
    group: str = ""

    def __post_init__(self):
        if not self.verify_mode:
            self.verify_mode = OP_TO_VERIFY.get(self.op, "")
        if not self.group:
            self.group = group_of_domain(self.domain)
        computed = make_id(self.domain, self.op, self.inputs)
        if self.id and self.id != computed:
            raise CaseError(
                "id %r does not match the deterministic id %r for (op, canonical inputs)"
                % (self.id, computed)
            )
        if not self.id:
            self.id = computed
        self.validate()

    def validate(self) -> None:
        if self.domain not in ALLOWED_DOMAINS:
            raise CaseError("unknown domain %r" % self.domain)
        if self.op not in ALLOWED_OPS:
            raise CaseError("unknown op %r" % self.op)
        if self.verify_mode not in ALLOWED_VERIFY_MODES:
            raise CaseError("unknown verify_mode %r" % self.verify_mode)
        mapped = OP_TO_VERIFY[self.op]
        if self.verify_mode != mapped:
            if not (self.op in VERIFY_OVERRIDES and self.verify_mode in VERIFY_OVERRIDES[self.op]):
                raise CaseError(
                    "verify_mode %r does not match op %r (expected %r)"
                    % (self.verify_mode, self.op, mapped)
                )
        if self.tier not in ALLOWED_TIERS:
            raise CaseError("tier must be core or frontier, got %r" % self.tier)
        parse_provenance(self.source)
        errors = validate_inputs(self.op, self.inputs)
        if errors:
            raise CaseError("; ".join(errors))
        if self.expected is not None:
            try:
                json.dumps(self.expected)
            except (TypeError, ValueError) as exc:
                raise CaseError("expected is not JSON-serialisable: %s" % exc) from exc
        if not _ID_RE.match(self.id):
            raise CaseError("malformed id %r" % self.id)

    @property
    def key(self) -> str:
        return dedupe_key(self.op, self.inputs)

    def to_json(self) -> dict:
        return {
            "id": self.id,
            "domain": self.domain,
            "source": self.source,
            "op": self.op,
            "inputs": self.inputs,
            "verify_mode": self.verify_mode,
            "oracles": self.oracles,
            "consensus": self.consensus,
            "expected": self.expected,
            "probes": self.probes,
            "tier": self.tier,
        }

    @classmethod
    def from_json(cls, obj: dict) -> "Case":
        return cls(
            domain=obj.get("domain", ""),
            source=obj.get("source", ""),
            op=obj.get("op", ""),
            inputs=obj.get("inputs", {}),
            verify_mode=obj.get("verify_mode", ""),
            tier=obj.get("tier", "core"),
            expected=obj.get("expected"),
            oracles=obj.get("oracles", {}),
            consensus=obj.get("consensus"),
            probes=obj.get("probes", []),
            id=obj.get("id", ""),
        )


def group_of_domain(domain: str) -> str:
    for group, domains in DOMAIN_GROUPS.items():
        if domain in domains:
            return group
    return "unknown"


def normalize_raw_case(obj: dict) -> Case:
    """Build a Case from a cases_raw JSONL record, defaulting optional fields."""
    allowed_keys = {
        "id",
        "domain",
        "source",
        "op",
        "inputs",
        "verify_mode",
        "expected",
        "tier",
        "oracles",
        "consensus",
        "probes",
        "group",
    }
    unknown = set(obj) - allowed_keys
    if unknown:
        raise CaseError("unknown raw-case keys: %s" % ", ".join(sorted(unknown)))
    for required in ("domain", "source", "op", "inputs"):
        if required not in obj:
            raise CaseError("raw case is missing required key %r" % required)
    if not isinstance(obj["inputs"], dict):
        raise CaseError("raw case 'inputs' must be an object")
    return Case(
        domain=obj["domain"],
        source=obj["source"],
        op=obj["op"],
        inputs=obj["inputs"],
        verify_mode=obj.get("verify_mode", ""),
        tier=obj.get("tier", "core"),
        expected=obj.get("expected"),
        oracles=obj.get("oracles", {}),
        consensus=obj.get("consensus"),
        probes=obj.get("probes", []),
        id=obj.get("id", ""),
    )


def dedupe_cases(cases: Iterable[Case]):
    """Return ``(unique_cases, duplicates)`` preserving first occurrence."""
    seen = {}
    unique, duplicates = [], []
    for case in cases:
        key = case.key
        if key in seen:
            duplicates.append((case, seen[key]))
            continue
        seen[key] = case
        unique.append(case)
    unique.sort(key=lambda c: c.id)
    return unique, duplicates


# ---------------------------------------------------------------------------
# HNF / SNF canonicalisation
# ---------------------------------------------------------------------------


def _xgcd(a: int, b: int):
    """Extended gcd: returns (g, s, t) with s*a + t*b == g >= 0."""
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        old_r, old_s, old_t = -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def canonical_row_hnf(matrix) -> list[list[int]]:
    """Canonical row-style HNF of the lattice spanned by the given rows.

    Convention: nonzero rows only, strictly increasing pivot columns,
    positive pivots, entries below a pivot zero, entries above a pivot
    reduced into ``[0, pivot)``.  This matches the Zym facade convention
    (``crates/zym-linalg/src/int_forms.rs:212-228``) and lets a matrix whose
    *columns* form a basis (SymPy/GiAC) be canonicalised by passing its
    transpose.
    """
    rows = [[int(x) for x in row] for row in matrix]
    if not rows:
        return []
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError("ragged matrix")
    a = [row[:] for row in rows]
    m = len(a)
    r = 0
    pivot_columns = []
    for c in range(width):
        if r >= m:
            break
        pivot = next((i for i in range(r, m) if a[i][c] != 0), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        # eliminate column c strictly below the pivot, using unimodular
        # two-row combinations so the pivot row keeps the same lattice.
        for i in range(r + 1, m):
            if a[i][c] == 0:
                continue
            pr, pi = a[r], a[i]
            g, s, t = _xgcd(pr[c], pi[c])
            new_r = [s * x + t * y for x, y in zip(pr, pi)]
            new_i = [(pr[c] // g) * y - (pi[c] // g) * x for x, y in zip(pr, pi)]
            a[r], a[i] = new_r, new_i
            if a[r][c] < 0:
                a[r] = [-x for x in a[r]]
        if a[r][c] < 0:
            a[r] = [-x for x in a[r]]
        pivot_columns.append(c)
        r += 1
    # reduce entries above each pivot, from the last pivot backwards; this
    # never destroys the zeros below earlier pivots.
    for row_index in range(r - 1, -1, -1):
        c = pivot_columns[row_index]
        p = a[row_index][c]
        for i in range(row_index):
            q = a[i][c] // p
            if q:
                a[i] = [x - q * y for x, y in zip(a[i], a[row_index])]
    a = [row for row in a if any(row)]
    return a


def canonical_snf_diagonal(matrix, keep_zeros: bool = False) -> list[int]:
    """Smith invariants (diagonal) of an integer matrix.

    ``keep_zeros`` preserves the full ``min(rows, cols)`` diagonal so the
    frozen flat list keeps the matrix shape; the default drops zeros for
    callers that only want the rank/invariants.
    """
    from sympy.matrices.normalforms import smith_normal_form

    mat = sp.Matrix([[int(x) for x in row] for row in matrix])
    smith = smith_normal_form(mat)
    diag = [abs(int(smith[i, i])) for i in range(min(smith.shape))]
    if keep_zeros:
        return diag
    return [d for d in diag if d != 0]


# ---------------------------------------------------------------------------
# Gröbner canonicalisation
# ---------------------------------------------------------------------------


def _monomial_cmp(a, b, order: str) -> int:
    """Compare exponent tuples: return -1/0/1 for a <,=,> b."""
    if order == "lex":
        return (a > b) - (a < b)
    da, db = sum(a), sum(b)
    if da != db:
        return (da > db) - (da < db)
    if order == "grlex":
        return (a > b) - (a < b)
    # grevlex: the rightmost differing exponent decides; the monomial with
    # the *smaller* rightmost exponent is larger.
    for x, y in zip(reversed(a), reversed(b)):
        if x != y:
            return 1 if x < y else -1
    return 0


def canonical_groebner_basis(polys, variables, order: str = "grevlex") -> list[str]:
    """Reduced monic GB, sorted ascending by leading monomial (Zym order)."""
    syms = [sp.Symbol(v) for v in variables]
    exprs = [sympify_zym(p) for p in polys]
    gb = sp.groebner(exprs, *syms, order=order)
    rows = []
    for poly in gb.exprs:
        p = sp.Poly(poly, *syms, domain=sp.QQ)
        monom = max(p.monoms(), key=lambda mono: _cmp_key(mono, order))
        lc = p.coeff_monomial(monom)
        monic = p.mul_ground(1 / lc)
        rows.append((monom, to_zym(monic.as_expr())))
    rows.sort(key=lambda item: _SortMonomial(item[0], order))
    for _, text in rows:
        assert_zym_parseable(text)
    return [text for _, text in rows]


class _SortMonomial:
    __slots__ = ("monom", "order")

    def __init__(self, monom, order):
        self.monom = monom
        self.order = order

    def __lt__(self, other):
        return _monomial_cmp(self.monom, other.monom, self.order) < 0


def _cmp_key(monom, order):
    return _SortMonomial(monom, order)


# ---------------------------------------------------------------------------
# Probe generation and 40-dps evaluation
# ---------------------------------------------------------------------------


def probe_count(case_id: str) -> int:
    return 5 + int(sha256_hex(case_id + ":probes")[:8], 16) % 4


def _hash_fraction(seed: str, i: int, j: int, k: int, lo: float, hi: float) -> float:
    digest = hashlib.sha256(("%s:%d:%d:%d" % (seed, i, j, k)).encode("utf-8")).digest()
    numerator = int.from_bytes(digest[:8], "big")
    frac = numerator / float(1 << 64)
    return lo + (hi - lo) * frac


def gen_probe_points(seed: str, symbols: list[str], count: int) -> list[dict]:
    """Deterministic complex probe points in the upper half plane.

    Each symbol gets ``re in [-1.5, 1.5]`` and ``im in [0.25, 0.75]``.  The
    strictly positive imaginary part keeps principal ``log``/``sqrt``/``atan``
    branches away from their cuts for every point we generate.
    """
    points = []
    seen = set()
    candidate = 0
    while len(points) < count and candidate < count * 16:
        point = {}
        for j, name in enumerate(symbols):
            re = _hash_fraction(seed, candidate, j, 0, -1.5, 1.5)
            im = _hash_fraction(seed, candidate, j, 1, 0.25, 0.75)
            point[name] = (float(re), float(im))
        candidate += 1
        signature = tuple(sorted((k, v) for k, v in point.items()))
        if signature in seen:
            continue
        seen.add(signature)
        points.append(point)
    return points


_LAMBDA_CACHE: dict = {}


def _lambdified(expr_text: str, symbols: tuple[str, ...]):
    key = (expr_text, symbols)
    func = _LAMBDA_CACHE.get(key)
    if func is None:
        expr = sympify_zym(expr_text)
        syms = [sp.Symbol(name) for name in symbols]
        func = sp.lambdify(syms, expr, modules="mpmath")
        _LAMBDA_CACHE[key] = func
    return func


def eval_expr_mp(expr_text: str, symbols: list[str], point: dict, dps: int = 40):
    """Evaluate at a stored f64 probe point with ``dps`` decimal digits.

    The point coordinates are converted through ``mp.mpf(float)``, i.e. the
    exact binary value of the stored double, so a consumer that substitutes
    the same doubles reproduces ``value_mp`` bit-for-bit at 40 dps.
    """
    try:
        with mp.workdps(dps):
            args = []
            for name in symbols:
                re, im = point[name]
                args.append(mp.mpc(mp.mpf(re), mp.mpf(im)))
            value = _lambdified(expr_text, tuple(symbols))(*args)
            value = mp.mpc(value)
            if not (mp.isfinite(value.real) and mp.isfinite(value.imag)):
                return None
            return value
    except Exception:
        return None


def mp_value_pair(value) -> list[float]:
    re = float(value.real)
    im = float(value.imag)
    if not (math.isfinite(re) and math.isfinite(im)):
        raise ValueError("probe value is not finite as f64")
    return [re, im]


def mp_value_string(value) -> str:
    """Render a 40-dps value.

    Real values are plain decimal strings.  Complex values use
    ``"<re> + <im>*I"`` (or ``"<re> - <im>*I"`` for a negative imaginary
    part); both components are rendered by ``mpmath.nstr`` with 40
    significant digits.
    """
    re = value.real
    im = value.imag
    if im == 0:
        return mp.nstr(re, 40)
    re_s = mp.nstr(re, 40)
    im_s = mp.nstr(abs(im), 40)
    return "%s %s %s*I" % (re_s, "+" if im > 0 else "-", im_s)


def probe_is_stable(exprs: list[str], symbols: list[str], point: dict, dps: int = 40) -> bool:
    """All expressions finite at the point, and none absurdly large."""
    for text in exprs:
        value = eval_expr_mp(text, symbols, point, dps)
        if value is None:
            return False
        if abs(value) > mp.mpf("1e40"):
            return False
    return True


def probe_antiderivative_stable(
    antiderivative: str, integrand: str, var: str, symbols: list[str], point: dict, dps: int = 40
) -> bool:
    """Reject points where the antiderivative jumps (branch cut / pole)."""
    if not probe_is_stable([antiderivative, integrand], symbols, point, dps):
        return False
    try:
        with mp.workdps(dps):
            f = _lambdified(antiderivative, tuple(symbols))
            fp = _lambdified(to_zym(sp.diff(sympify_zym(antiderivative), sp.Symbol(var))), tuple(symbols))
            args = [mp.mpc(mp.mpf(point[n][0]), mp.mpf(point[n][1])) for n in symbols]
            eps = mp.mpf(2) ** -18
            v0 = mp.mpc(f(*args))
            vplus = mp.mpc(f(*[a + eps for a in args]))
            vminus = mp.mpc(f(*[a - eps for a in args]))
            d = mp.mpc(fp(*args))
            if not (mp.isfinite(v0.real) and mp.isfinite(vplus.real) and mp.isfinite(d.real)):
                return False
            # continuity: a branch jump would be O(1), the true change O(eps)
            if abs(vplus - v0) > 10 * eps * (1 + abs(d)):
                return False
            # central-difference derivative check
            approx = (vplus - vminus) / (2 * eps)
            scale = 1 + abs(d)
            if abs(approx - d) > mp.mpf("1e-6") * scale:
                return False
            return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------------


def parse_mp_number(text: str):
    """Parse an oracle-produced decimal string into an mpmath value."""
    text = text.strip().replace(" ", "")
    if text in ("", "nan"):
        raise ValueError("not a number: %r" % text)
    if text in ("oo", "+oo", "inf", "infinity"):
        return mp.inf
    if text in ("-oo", "-inf", "-infinity"):
        return -mp.inf
    if text.endswith("I") or text.endswith("i"):
        if text.endswith("*I") or text.endswith("*i"):
            head = text[:-2]
        else:
            head = text[:-1]
        if head in ("", "+"):
            return mp.mpc(0, 1)
        if head == "-":
            return mp.mpc(0, -1)
        # Try each top-level sign from the right; the first split whose two
        # sides parse wins.  This handles "a+-b*I", scientific exponents and
        # a bare imaginary part.
        for index in range(len(head) - 1, 0, -1):
            ch = head[index]
            if ch not in "+-":
                continue
            if head[index - 1] in "eE":
                continue
            left, right = head[:index], head[index:]
            if right.startswith("+-"):
                right = right[1:]
            elif right.startswith("-+"):
                right = right[1:]
            elif right.startswith("--"):
                right = "+" + right[2:]
            try:
                re_part = mp.mpf(left)
                im_part = mp.mpf(right)
            except (ValueError, TypeError):
                continue
            return mp.mpc(re_part, im_part)
        # No explicit real part: pure imaginary.
        return mp.mpc(0, mp.mpf(head))
    return mp.mpf(text)


def numeric_close(a, b, rtol=1e-10, atol=0.0) -> bool:
    diff = abs(a - b)
    return diff <= atol + rtol * max(abs(a), abs(b))


def sort_complex(values):
    return sorted(values, key=lambda v: (float(v.real), float(v.imag)))


def high_precision_poly_roots(expr_text: str, var: str, dps: int = 40) -> list:
    """All roots at ``dps`` decimal digits, sorted by (Re, Im)."""
    expr = sympify_zym(expr_text)
    poly = sp.Poly(expr, sp.Symbol(var))
    coeffs = [Fraction(int(c.p), int(c.q)) for c in poly.all_coeffs()]
    numeric = [mp.mpf(c.numerator) / c.denominator for c in coeffs]
    with mp.workdps(dps):
        roots = mp.polyroots(numeric, maxsteps=300, extraprec=80)
        out = []
        for root in roots:
            value = mp.mpc(root)
            if abs(value.imag) < mp.mpf("1e-35") * max(1, abs(value.real)):
                value = mp.mpc(value.real, 0)
            out.append(value)
    return sort_complex(out)


def high_precision_definite_integral(inputs: dict, dps: int = 40):
    """40-dps value of a definite integral, computed with mpmath quad."""
    expr = sympify_zym(inputs["expr"])
    var = inputs["var"]
    lo = sympify_zym(inputs["lo"])
    hi = sympify_zym(inputs["hi"])
    free = sorted(expr.free_symbols - {sp.Symbol(var)}, key=lambda s: s.name)
    if free:
        raise ScopeError("definite_integrate mp_numeric inputs must be ground")
    func = sp.lambdify(sp.Symbol(var), expr, modules="mpmath")
    with mp.workdps(dps):
        a = eval_expr_mp(inputs["lo"], [], {}) if not lo.free_symbols else None
        a = mp.mpf(str(sp.N(lo, dps))) if a is None else a.real
        b = mp.mpf(str(sp.N(hi, dps)))
        try:
            value = mp.quad(func, [a, b], maxdegree=10)
        except Exception:
            value = mp.quad(lambda t: func(t), [a, b])
        value = mp.mpc(value)
        if not (mp.isfinite(value.real) and mp.isfinite(value.imag)):
            raise ValueError("integral is not finite")
        return value


# ---------------------------------------------------------------------------
# Expected-shape helpers
# ---------------------------------------------------------------------------


def expected_scalar_expression(mode: str, op: str, expected: dict, inputs: dict) -> Optional[str]:
    """Scalar expression whose value the probes pin, or None."""
    if not expected:
        return None
    if mode in ("exact_canonical", "equiv_with_probes", "antiderivative_with_probes"):
        if "expr" in expected:
            return expected["expr"]
        if "exprs" in expected and len(expected["exprs"]) == 1:
            return expected["exprs"][0]
        return None
    if mode == "multiset_up_to_unit":
        unit = expected.get("unit", "1")
        if "factors" in expected:
            parts = [unit]
            for factor in expected["factors"]:
                mult = int(factor.get("mult", 1))
                parts.append("(%s)^%d" % (factor["expr"], mult) if mult != 1 else "(%s)" % factor["expr"])
            return "*".join(parts)
        if "roots" in expected:
            var = inputs.get("var", "x")
            parts = [unit]
            for root in expected["roots"]:
                mult = int(root.get("mult", 1))
                base = "(%s - (%s))" % (var, root["expr"])
                parts.append(base + ("^%d" % mult if mult != 1 else ""))
            return "*".join(parts)
        return None
    return None
