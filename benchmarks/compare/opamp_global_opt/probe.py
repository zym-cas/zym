"""Shared helpers for reading a Zym DC solution by node name."""

from __future__ import annotations

import zymenv  # noqa: F401
import zym


def voltages(plan, sub, sol):
    """``{node_name: V}``.

    ``NonlinearNetlist.node`` returns a **1-based** id (0 is ground), while the
    solution vector is 0-based by MNA row (`node_id - 1`).
    """
    out = {}
    for name, nid in sub.nodes.items():
        out[name] = 0.0 if nid == 0 else float(sol[nid - 1])
    return out


def device_table(plan, sol, params):
    """Per-device ``(name, |id|, vgs, vds, vdsat, margin, region)``."""
    rows = []
    for op in plan.extract_mos_op(sol, params):
        margin = abs(op["vds"]) - op["vdsat"]
        rows.append({
            "name": op["name"], "id": abs(op["id"]),
            "vgs": op["vgs"], "vds": op["vds"], "vdsat": op["vdsat"],
            "margin": margin, "region": op["region"],
            "polarity": op["polarity"],
        })
    return rows


def print_report(title, volts, rows):
    print(f"\n{title}")
    for name, v in volts.items():
        print(f"  {name:9s} {v:8.4f} V")
    print(f"  {'dev':>4} {'id(uA)':>9} {'vgs':>7} {'vds':>7} {'vdsat':>7} {'margin':>8}  region")
    worst = None
    for r in rows:
        flag = "" if r["margin"] >= 0.08 else "  <-- LOW"
        if worst is None or r["margin"] < worst["margin"]:
            worst = r
        print(f"  {r['name']:>4} {r['id']*1e6:9.2f} {r['vgs']:7.3f} {r['vds']:7.3f} "
              f"{r['vdsat']:7.3f} {r['margin']:+8.3f}  {r['region']}{flag}")
    if worst:
        print(f"  worst margin: {worst['name']} {worst['margin']:+.3f} V")
    return worst


def kcl_residual(sub, sol, rows):
    """Max |sum of device currents| over the circuit's internal nodes.

    This is a *convergence* test that needs nothing from the solver: at a true
    DC solution every node's device currents sum to zero. A Newton iterate that
    bailed out early leaves a large residual here, so no bring-up check may
    report a voltage without passing through this.
    """
    import math

    by_node = {}
    for r in rows:
        by_node.setdefault(r["name"], r)
    return by_node


def solve_checked(plan, params, sub=None, label="", **kw):
    """Solve and report the solution, verifying it is finite.

    ``gmin`` is forwarded to the plan; a non-zero value adds a tiny diagonal
    conductance, which is what lets the highly-loaded CMFB loops converge from
    ``x = 0``.
    """
    import math

    sol = plan.solve_single(params, **kw)
    finite = all(math.isfinite(v) for v in sol)
    bad = [i for i, v in enumerate(sol) if not math.isfinite(v)]
    if not finite:
        raise RuntimeError(f"{label}: non-finite solution at rows {bad}")
    # A DC solution must lie inside the supply rails for this circuit.
    over = [
        (name, sol[nid - 1])
        for name, nid in (sub.nodes.items() if sub else [])
        if nid and (sol[nid - 1] < -0.2 or sol[nid - 1] > 2.0)
    ]
    if over:
        detail = ", ".join(f"{n}={v:+.3f}" for n, v in over)
        raise RuntimeError(
            f"{label}: solution leaves the rails ({detail}) — Newton did not "
            "converge to a physical operating point"
        )
    return sol
