"""Zym — SymPy-ergonomic symbolic algebra, circuit analysis and zero-copy evaluation.

The compiled engine lives in the private :mod:`zym._zym` extension module.
Everything it exports is re-exported here **unchanged** (no Python subclasses),
so operator dispatch and the zero-copy ``SweepSession`` path keep their native
speed.

The SymPy helpers (:func:`from_sympy`, :func:`to_sympy`,
:func:`verify_with_sympy`, :func:`bench_vs_sympy`) import ``sympy`` lazily on
first use; ``import zym`` never imports it.
"""

from ._zym import *  # noqa: F401,F403
from ._zym import __version__  # noqa: F401
from ._zym import _const_from_id  # noqa: F401  (used by Expr.func for constants)
from ._zym import AssumptionGuard as AssumptionGuard
from ._zym import AutonomousHbPlan as AutonomousHbPlan
from ._zym import AutonomousPnoisePlan as AutonomousPnoisePlan
from ._zym import HbPacPlan as HbPacPlan
from ._zym import HbPnoisePlan as HbPnoisePlan
from ._zym import NonlinearDcPlan as NonlinearDcPlan
from ._zym import NonlinearTransientPlan as NonlinearTransientPlan
from ._zym import ShootingPssPlan as ShootingPssPlan
from ._zym import TwoToneHbPlan as TwoToneHbPlan
from ._zym import conversion_gain as conversion_gain
from ._zym import AnalogIcApproxResult as AnalogIcApproxResult
from ._zym import ApproxConfig as ApproxConfig
from ._zym import ApproxReport as ApproxReport
from ._zym import DroppedTerm as DroppedTerm
from ._zym import LoopStabilityApproxResult as LoopStabilityApproxResult
from ._zym import OscLeesonApproxResult as OscLeesonApproxResult
from ._zym import PelgromParams as PelgromParams
from ._zym import PowerSsaApproxResult as PowerSsaApproxResult
from ._zym import RfIip3ApproxResult as RfIip3ApproxResult
from ._zym import SensitivityEntry as SensitivityEntry
from ._zym import SwitchedCapApproxResult as SwitchedCapApproxResult
from ._zym import approx_analog_ic as approx_analog_ic
from ._zym import approx_analog_ic_from_plans as approx_analog_ic_from_plans
from ._zym import approx_loop_stability as approx_loop_stability
from ._zym import approx_loop_stability_from_plan as approx_loop_stability_from_plan
from ._zym import approx_osc_leeson as approx_osc_leeson
from ._zym import approx_osc_leeson_from_plan as approx_osc_leeson_from_plan
from ._zym import approx_power_ssa as approx_power_ssa
from ._zym import approx_power_ssa_from_plan as approx_power_ssa_from_plan
from ._zym import approx_rf_iip3 as approx_rf_iip3
from ._zym import approx_rf_iip3_from_plan as approx_rf_iip3_from_plan
from ._zym import approx_switched_cap as approx_switched_cap
from ._zym import approx_switched_cap_from_plans as approx_switched_cap_from_plans
from ._zym import extract_device_taylor3_at_dc as extract_device_taylor3_at_dc
from ._zym import DesignVar as DesignVar
from ._zym import SpecTarget as SpecTarget
from ._zym import SizingConfig as SizingConfig
from ._zym import SymbolicInitStep as SymbolicInitStep
from ._zym import SizingMetricResult as SizingMetricResult
from ._zym import SizingResult as SizingResult
from ._zym import size_analog_ic as size_analog_ic
from ._zym import size_analog_ic_from_plans as size_analog_ic_from_plans
from ._zym import size_power_converter as size_power_converter
from ._zym import size_power_converter_from_plan as size_power_converter_from_plan
from ._zym import size_osc_leeson as size_osc_leeson
from ._zym import size_osc_leeson_from_plan as size_osc_leeson_from_plan
from ._zym import size_rf_iip3 as size_rf_iip3
from ._zym import size_rf_iip3_from_plan as size_rf_iip3_from_plan


_ASSUMPTION_BITS = (
    (1 << 0, "real"),
    (1 << 1, "complex"),
    (1 << 2, "integer"),
    (1 << 3, "rational"),
    (1 << 4, "positive"),
    (1 << 5, "nonnegative"),
    (1 << 6, "negative"),
    (1 << 7, "nonpositive"),
    (1 << 8, "nonzero"),
    (1 << 9, "finite"),
    (1 << 10, "even"),
    (1 << 11, "odd"),
    (1 << 12, "zero"),
)

_pickle_contexts: dict = {}


def _bits_to_kwargs(bits: int) -> dict:
    return {name: True for bit, name in _ASSUMPTION_BITS if bits & bit}


def _context_for_assumptions(assumptions):
    """Returns a context whose symbols carry exactly these assumptions.

    The default context is reused when it can accept the symbols; a conflicting
    pre-existing symbol silently falls back to a private, cached context, so
    unpickling never raises an assumption-conflict error.
    """
    from ._zym import Context, default_context

    key = tuple(sorted((name, int(bits)) for name, bits in assumptions))
    if not key:
        return default_context()
    cached = _pickle_contexts.get(key)
    if cached is not None:
        return cached
    kwargs = [(name, _bits_to_kwargs(bits)) for name, bits in key]
    ctx = default_context()
    try:
        for name, opts in kwargs:
            ctx.symbol(name, **opts)
    except ValueError:
        ctx = Context()
        for name, opts in kwargs:
            ctx.symbol(name, **opts)
    _pickle_contexts[key] = ctx
    return ctx


class CancelStatus:
    """Observable outcomes of :func:`cancel_with_status`."""

    Exact = "Exact"
    CoprimeScreened = "CoprimeScreened"
    SkippedOpsLimit = "SkippedOpsLimit"
    SkippedTermsLimit = "SkippedTermsLimit"


def cancel_with_status(expr):
    """``(cancelled, status)`` with the exact-path guard status."""
    return expr.cancel_with_status()


def cancel_exact(expr):
    """Exact cancellation that bypasses the operation/term guards."""
    return expr.cancel_exact()


def _rebuild_expr(text: str, assumptions=()):
    """Unpickle hook: rebuild an expression and its symbol assumptions."""
    ctx = _context_for_assumptions(assumptions)
    return ctx.parse(text)


def _rebuild_matrix(rows, assumptions=()):
    """Unpickle hook: rebuild a matrix from lossless entry text.

    Also accepts already-materialised ``Expr`` entries so payloads produced by
    older Zym releases keep unpickling.
    """
    from ._zym import Matrix

    ctx = _context_for_assumptions(assumptions)
    return Matrix(
        [
            [entry if isinstance(entry, Expr) else ctx.parse(entry) for entry in row]
            for row in rows
        ]
    )

from .sympy_bridge import from_sympy, to_sympy  # noqa: F401
from .compare import (  # noqa: F401
    BenchResult,
    VerifyResult,
    bench_vs_sympy,
    verify_with_sympy,
)

# Public surface for ``from zym import *``.
__all__ = [name for name in globals() if not name.startswith("_")]
