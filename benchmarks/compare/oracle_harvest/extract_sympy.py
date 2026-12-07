#!/usr/bin/env python3
"""Reusable expression-string extractor over permissively licensed SymPy
test modules.

Only SymPy's BSD-3-Clause test sources are read.  GPL/LGPL suites (FLINT,
GiAC, GiNaC, msolve) are never opened by this script; they remain black-box
oracles in ``oracle_adapters.py``.  Additional curated cases live in
``cases/extra_cases.py``.

What it extracts
----------------
For every ``test_*`` function in a module it finds calls to a Zym-supported
operation, reconstructs the first argument as a Zym-infix expression string
(resolving simple local/module assignments), records the test name as
provenance, and writes a ``cases_raw`` JSONL record.  Expected values are
*not* taken from the test source: the harvest derives them from oracle
consensus.

Usage
-----
    # one module, explicit domain/op
    python3 extract_sympy.py --module simplify/tests/test_fu.py \
        --domain trig --op fu --out cases_raw/sympy_fu.jsonl

    # scan the default module table
    python3 extract_sympy.py --scan --out cases_raw/

    # limit and filter
    python3 extract_sympy.py --module simplify/tests/test_fu.py \
        --domain trig --op fu --limit 50 --test test_fu \
        --out cases_raw/sympy_fu.jsonl

``--module`` is relative to the installed SymPy package root (or an explicit
``--suite-root``).  Both the installed SymPy 1.14.0 package and a checked-out
BSD-3-Clause SymPy source tree (e.g. ``--suite-root /home/todd/Code/sympy/sympy``)
are valid roots; the provenance tag records the module path and test name,
and README §1.3 documents both allowed roots.  Paths outside the chosen root
are rejected.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys
from collections import Counter

import sympy

import common as c

# Which domain a bare op belongs to when the curator does not override it.
OP_DOMAIN = {
    "expand": "poly",
    "cancel": "poly",
    "powsimp": "poly",
    "radsimp": "poly",
    "sqrtdenest": "poly",
    "factor": "factor",
    "factor_list": "factor",
    "gcd": "gcd",
    "resultant": "resultant",
    "simplify": "simplify",
    "trigsimp": "trig",
    "fu": "trig",
    "diff": "diff",
    "series": "series",
    "limit": "limit",
    "integrate": "integrate",
    "definite_integrate": "integrate",
    "sum": "sum",
    "solve": "solve",
    "roots": "roots",
    "nroots": "nroots",
    "groebner": "groebner",
    "det": "linalg",
    "solve_linear": "linalg",
    "hnf": "linalg",
    "snf": "linalg",
    "ask": "assumptions",
}

# Default scan table.  Missing modules are reported and skipped, so a newer
# or older SymPy layout does not break the run.
DEFAULT_SCAN = [
    ("simplify/tests/test_fu.py", ["fu"]),
    ("simplify/tests/test_trigsimp.py", ["trigsimp"]),
    ("simplify/tests/test_powsimp.py", ["powsimp"]),
    ("simplify/tests/test_radsimp.py", ["radsimp"]),
    ("simplify/tests/test_sqrtdenest.py", ["sqrtdenest"]),
    ("simplify/tests/test_simplify.py", ["simplify"]),
    (
        "polys/tests/test_polytools.py",
        ["expand", "cancel", "factor", "factor_list", "gcd", "resultant"],
    ),
    ("calculus/tests/test_derivatives.py", ["diff"]),
    ("series/tests/test_series.py", ["series"]),
    ("series/tests/test_limits.py", ["limit"]),
    ("integrals/tests/test_integrals.py", ["integrate"]),
    ("concrete/tests/test_sums_products.py", ["sum"]),
    ("solvers/tests/test_solvers.py", ["solve", "roots", "nroots"]),
    ("polys/tests/test_groebner.py", ["groebner"]),
    ("assumptions/tests/test_query.py", ["ask"]),
]

# Ops whose first argument is the expression and which need a variable.
_VAR_OPS = {"diff", "integrate", "solve", "roots", "nroots", "series", "limit", "sum"}
# SymPy spellings that map onto a schema op.
_CALL_ALIASES = {"summation": "sum"}
# Scalar rewrite ops (first argument only).
_SCALAR_OPS = {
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


class Skip(Exception):
    pass


def _dotted(node) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return base + "." + node.attr if base else node.attr
    return ""


def _is_module_call(func) -> bool:
    """Accept ``simplify(...)`` and ``sp.simplify(...)``, not ``e.simplify()``."""
    if isinstance(func, ast.Name):
        return True
    dotted = _dotted(func)
    root = dotted.split(".")[0]
    return root in ("sympy", "sp")


def _call_name(node: ast.Call):
    if not _is_module_call(node.func):
        return None
    dotted = _dotted(node.func)
    return dotted.split(".")[-1] if dotted else None


def _literal_int(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_literal_int(node.operand)
    raise Skip("non-literal integer")


def _literal_expr(node) -> str:
    """Convert a literal AST (number, expression) to a Zym string."""
    return c.ast_to_zym(node)


def _collect_assignments(nodes) -> dict:
    env = {}
    for node in nodes:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value = node.value
            # ``x = Symbol('x')`` and ``x, y = symbols(...)`` are variable
            # declarations: keep them as free symbols, do not inline.
            if isinstance(value, ast.Call) and _dotted(value.func).split(".")[-1] in ("Symbol", "symbols", "var"):
                continue
            env[name] = value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            env[node.target.id] = node.value
    return env


def _resolve(node, env: dict, depth: int = 0):
    """Replace names by their assigned expression ASTs, recursively."""
    if depth >= 6:
        return node
    if isinstance(node, ast.Name):
        if node.id in env:
            return _resolve(env[node.id], env, depth + 1)
        return node
    if isinstance(node, ast.BinOp):
        return ast.BinOp(
            left=_resolve(node.left, env, depth + 1),
            op=node.op,
            right=_resolve(node.right, env, depth + 1),
        )
    if isinstance(node, ast.UnaryOp):
        return ast.UnaryOp(op=node.op, operand=_resolve(node.operand, env, depth + 1))
    if isinstance(node, ast.Call):
        return ast.Call(
            func=_resolve(node.func, env, depth + 1),
            args=[_resolve(arg, env, depth + 1) for arg in node.args],
            keywords=node.keywords,
        )
    if isinstance(node, ast.Attribute):
        return ast.Attribute(
            value=_resolve(node.value, env, depth + 1), attr=node.attr, ctx=node.ctx
        )
    if isinstance(node, (ast.Tuple, ast.List)):
        return type(node)(elts=[_resolve(item, env, depth + 1) for item in node.elts], ctx=node.ctx)
    return node


def _expr_string(node, env: dict) -> str:
    node = _resolve(node, env)
    try:
        text = c.ast_to_zym(node)
    except c.ScopeError as exc:
        raise Skip(str(exc)) from exc
    problems = c.scope_violations(text)
    if problems:
        raise Skip("; ".join(problems))
    return text


def _free(text: str) -> list[str]:
    try:
        return c.free_symbol_names(text)
    except Exception as exc:
        raise Skip("cannot determine free symbols: %s" % exc) from exc


def _var_name(node, env, expr_text: str, allow_infer: bool = True) -> str:
    if node is not None:
        resolved = _resolve(node, env)
        if isinstance(resolved, ast.Name):
            return resolved.id
        if isinstance(resolved, ast.Constant) and isinstance(resolved.value, str):
            return resolved.value
        try:
            text = _expr_string(resolved, env)
            names = _free(text)
            if len(names) == 1:
                return names[0]
        except Skip:
            pass
        raise Skip("cannot determine the variable")
    if allow_infer:
        names = _free(expr_text)
        if len(names) == 1:
            return names[0]
    raise Skip("cannot infer the variable")


def _point_order(args, offset: int, env):
    point = "0"
    order = 6
    if len(args) > offset:
        try:
            point = _literal_expr(_resolve(args[offset], env))
        except (Skip, c.ScopeError):
            raise Skip("non-literal series point")
    if len(args) > offset + 1:
        try:
            order = _literal_int(_resolve(args[offset + 1], env))
        except Skip:
            pass
        if order < 1 or order > 40:
            raise Skip("series order out of range")
    return point, order


def _tuple_items(node):
    if isinstance(node, (ast.Tuple, ast.List)):
        return list(node.elts)
    return None


def _build_case(op: str, args, env: dict, domain: str):
    """Build one raw case dict from a call's positional arguments."""
    if not args:
        raise Skip("call has no arguments")

    def expr_at(index: int) -> str:
        if len(args) <= index:
            raise Skip("missing expression argument")
        return _expr_string(args[index], env)

    if op in _SCALAR_OPS:
        text = expr_at(0)
        return {"expr": text}

    if op in ("gcd", "resultant"):
        if len(args) < 2:
            raise Skip("two polynomials required")
        a = _expr_string(args[0], env)
        b = _expr_string(args[1], env)
        if op == "resultant":
            if len(args) >= 3:
                var = _var_name(args[2], env, a)
            else:
                union = sorted(set(_free(a)) | set(_free(b)))
                if len(union) != 1:
                    raise Skip("cannot infer the resultant variable")
                var = union[0]
            others = sorted((set(_free(a)) | set(_free(b))) - {var})
            variables = [var] + others
        else:
            variables = sorted(set(_free(a)) | set(_free(b)))
            if not variables:
                raise Skip("gcd of constants has no generator")
        return {"polys": [a, b], "vars": variables}

    if op == "groebner":
        polys_node = _tuple_items(_resolve(args[0], env))
        if polys_node is None:
            raise Skip("groebner needs a list of polynomials")
        polys = [_expr_string(item, env) for item in polys_node]
        variables = []
        for arg in args[1:]:
            resolved = _resolve(arg, env)
            if isinstance(resolved, ast.Name):
                variables.append(resolved.id)
            else:
                break
        if not variables:
            union = set()
            for poly in polys:
                union.update(_free(poly))
            variables = sorted(union)
        if not variables:
            raise Skip("groebner needs variables")
        return {"polys": polys, "vars": variables, "order": "grevlex"}

    if op == "diff":
        text = expr_at(0)
        var = _var_name(args[1] if len(args) > 1 else None, env, text)
        if len(args) > 2:
            try:
                order = _literal_int(_resolve(args[2], env))
            except Skip as exc:
                raise Skip("non-literal diff order") from exc
            if order != 1:
                raise Skip("higher-order diff is not in the schema")
        return {"expr": text, "var": var}

    if op == "series":
        text = expr_at(0)
        var = _var_name(args[1] if len(args) > 1 else None, env, text)
        point, order = _point_order(args, 2, env)
        return {"expr": text, "var": var, "point": point, "order": order}

    if op == "limit":
        text = expr_at(0)
        var = _var_name(args[1] if len(args) > 1 else None, env, text)
        point = "0"
        if len(args) > 2:
            point = _literal_expr(_resolve(args[2], env))
        return {"expr": text, "var": var, "point": point, "dir": "both"}

    if op == "integrate":
        text = expr_at(0)
        tuple_items = _tuple_items(_resolve(args[1], env)) if len(args) > 1 else None
        if tuple_items is not None and len(tuple_items) == 3:
            var = _var_name(tuple_items[0], env, text)
            lo = _literal_expr(_resolve(tuple_items[1], env))
            hi = _literal_expr(_resolve(tuple_items[2], env))
            return {"expr": text, "var": var, "lo": lo, "hi": hi}
        var = _var_name(args[1] if len(args) > 1 else None, env, text)
        return {"expr": text, "var": var}

    if op == "sum":
        text = expr_at(0)
        tuple_items = _tuple_items(_resolve(args[1], env)) if len(args) > 1 else None
        if tuple_items is None or len(tuple_items) != 3:
            raise Skip("sum needs a (var, lo, hi) tuple")
        var = _var_name(tuple_items[0], env, text)
        lo = _literal_expr(_resolve(tuple_items[1], env))
        hi = _literal_expr(_resolve(tuple_items[2], env))
        return {"expr": text, "var": var, "lo": lo, "hi": hi}

    if op in ("solve", "roots", "nroots"):
        text = expr_at(0)
        var = _var_name(args[1] if len(args) > 1 else None, env, text)
        return {"expr": text, "var": var}

    raise Skip("op %r has no extraction recipe" % op)


def extract_module(
    path: str,
    module_rel: str,
    domain: str,
    ops: list[str],
    tests: list[str] | None = None,
    limit: int = 0,
):
    """Extract raw case dicts and a reason counter from one module."""
    with open(path, "r", encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=path)
    module_env = _collect_assignments(tree.body)

    wanted_ops = set(ops)
    records = []
    skipped = Counter()
    functions = 0
    calls_seen = 0

    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
            continue
        if tests and node.name not in tests:
            continue
        functions += 1
        local_env = dict(module_env)
        local_env.update(_collect_assignments(ast.walk(node)))
        for call in ast.walk(node):
            if not isinstance(call, ast.Call):
                continue
            name = _call_name(call)
            if name in _CALL_ALIASES:
                name = _CALL_ALIASES[name]
            if name not in wanted_ops:
                continue
            calls_seen += 1
            try:
                inputs = _build_case(name, call.args, local_env, OP_DOMAIN.get(name, domain))
                case = c.Case(
                    domain=OP_DOMAIN.get(name, domain),
                    source=c.prov("sympy", module_rel, node.name),
                    op=name,
                    inputs=inputs,
                    tier="core",
                )
            except Skip as exc:
                skipped[str(exc)] += 1
                continue
            except c.CaseError as exc:
                skipped["schema: %s" % exc] += 1
                continue
            except c.ScopeError as exc:
                skipped[str(exc)] += 1
                continue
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
            if limit and len(records) >= limit:
                break
        if limit and len(records) >= limit:
            break

    unique, duplicates = _dedupe_dicts(records)
    stats = {
        "module": module_rel,
        "functions": functions,
        "calls": calls_seen,
        "cases": len(unique),
        "duplicates": len(duplicates),
        "skipped": skipped,
    }
    return unique, stats


def _dedupe_dicts(records):
    seen = {}
    unique, duplicates = [], []
    for record in records:
        try:
            case = c.normalize_raw_case(record)
            key = case.key
        except Exception:
            unique.append(record)
            continue
        if key in seen:
            duplicates.append(record)
            continue
        seen[key] = record
        unique.append(record)
    unique.sort(key=lambda r: r.get("id", ""))
    return unique, duplicates


def _resolve_module(module: str, suite_root: str) -> tuple[str, str]:
    root = os.path.realpath(suite_root)
    path = os.path.realpath(os.path.join(root, module))
    if not (path == root or path.startswith(root + os.sep)):
        raise SystemExit("module %r escapes the suite root %r" % (module, root))
    return path, os.path.relpath(path, root)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract expression strings from SymPy test modules (BSD-3-Clause).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--module", help="module path relative to the SymPy package root")
    parser.add_argument("--suite-root", default=os.path.dirname(os.path.abspath(sympy.__file__)))
    parser.add_argument("--domain", help="override the default domain")
    parser.add_argument("--op", help="override/filter the op (single module mode)")
    parser.add_argument("--ops", help="comma-separated op filter (scan mode)")
    parser.add_argument("--test", action="append", help="only these test function names")
    parser.add_argument("--limit", type=int, default=0, help="maximum cases per module")
    parser.add_argument("--scan", action="store_true", help="scan the default module table")
    parser.add_argument("--out", required=True, help="output JSONL path (or directory with --scan)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if not args.scan and not args.module:
        parser.error("one of --module or --scan is required")

    jobs = []
    if args.scan:
        for module, default_ops in DEFAULT_SCAN:
            ops = default_ops
            if args.ops:
                wanted = {item.strip() for item in args.ops.split(",") if item.strip()}
                ops = [op for op in default_ops if op in wanted]
            if not ops:
                continue
            path, rel = _resolve_module(module, args.suite_root)
            if not os.path.isfile(path):
                if not args.quiet:
                    print("skip missing module %s" % module, file=sys.stderr)
                continue
            stem = os.path.basename(module).replace(".py", "")
            out_path = os.path.join(args.out, "sympy_%s_%s.jsonl" % (stem, "_".join(ops[:2])))
            jobs.append((path, rel, args.domain or OP_DOMAIN.get(ops[0], "simplify"), ops, out_path))
    else:
        path, rel = _resolve_module(args.module, args.suite_root)
        if not os.path.isfile(path):
            raise SystemExit("module not found: %s" % path)
        if args.op:
            ops = [args.op]
            domain = args.domain or OP_DOMAIN.get(args.op)
            if domain is None:
                raise SystemExit("unknown op %r; pass --domain" % args.op)
        elif args.domain:
            ops = [op for op, dom in OP_DOMAIN.items() if dom == args.domain]
            domain = args.domain
        else:
            raise SystemExit("pass --op (and optionally --domain) in single-module mode")
        out_path = args.out
        jobs.append((path, rel, domain, ops, out_path))

    total = 0
    for path, rel, domain, ops, out_path in jobs:
        records, stats = extract_module(
            path, rel, domain, ops, tests=args.test, limit=args.limit
        )
        if records:
            c.emit_jsonl(out_path, records)
        total += len(records)
        if not args.quiet:
            print(
                "%s: tests=%d calls=%d cases=%d duplicates=%d -> %s"
                % (rel, stats["functions"], stats["calls"], stats["cases"], stats["duplicates"], out_path)
            )
            for reason, count in stats["skipped"].most_common(8):
                print("  skipped %4d x %s" % (count, reason))
    if not args.quiet:
        print("total cases: %d" % total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
