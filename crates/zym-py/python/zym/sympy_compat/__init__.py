"""SymPy-compatible facade over Zym — ``import zym.sympy_compat as sp``.

Drop-in names for the common SymPy workflow, so existing scripts migrate
without edits and can be cross-checked side by side. This package **never
imports SymPy**: every name is either a native ``zym._zym`` object or a thin
Python wrapper over the engine, so importing it costs nothing.

The v2 surface additionally covers the circuit-MNA / linear-system /
sampled-data / polynomial workflow: mutable sliceable matrices, exact ``Poly``
extraction, ``factor_list``/``roots`` with multiplicities, ``re``/``im``/
``conjugate``/``arg``/``Max``, tri-state assumptions, set-valued
``free_symbols`` and the ``matrices``/``exceptions`` submodules.

Example::

    import zym.sympy_compat as sp

    x, y = sp.symbols("x y")
    f = sp.expand((x + y) ** 2)
    g = sp.diff(sp.sin(x) ** 2, x)
    roots = sp.solve(x ** 2 - 4, x)
    H = sp.lambdify([x], x ** 2 + 1)
"""

from __future__ import annotations

import itertools as _itertools
import math as _math
import re as _re
from decimal import Decimal as _Decimal
from fractions import Fraction as _Fraction
from typing import Any as _Any

from .. import _zym as _core
from .._zym import (
    Abs,
    Add,
    Context,
    Eq,
    Expr,
    Float as _NativeFloat,
    I,
    IntMatrix,
    Integer as _NativeInteger,
    Mul,
    Pow,
    Rational as _NativeRational,
    Symbol as _NativeSymbol,
    _const_from_id,
    abs_,
    asin,
    atan,
    cos,
    cosh,
    cot,
    csc,
    custom_fun,
    exp,
    ln,
    nan,
    neg_oo,
    oo,
    parallel,
    pi,
    E,
    sec,
    sin,
    sinh,
    sqrt,
    tan,
    tanh,
    zoo,
)
from .._zym import symbols as _symbols
from .._zym import Matrix as _NativeMatrix

__version__ = _core.__version__

true = True
false = False

#: SymPy spelling of the circuit parallel constructor.
Parallel = parallel

#: SymPy's abstract base class for every expression.
Basic = Expr


# ----------------------------------------------------------------------
# Kind classes (isinstance-compatible constructors)
# ----------------------------------------------------------------------


class _KindMeta(type):
    """Metaclass making ``isinstance(expr, sp.Float)`` work.

    The constructors return native ``zym.Expr`` objects rather than Python
    instances, so ``isinstance`` dispatches on the expression's node kind
    instead of its Python class.
    """

    def __instancecheck__(cls, obj):
        # `__dict__` holds the raw descriptor (a `staticmethod` on Python
        # 3.9), while `getattr` binds it. The latter works on every supported
        # interpreter.
        check = getattr(cls, "_matches", None)
        if check is None:
            return False
        return bool(check(obj))


def _op_kind(obj) -> str:
    return getattr(obj, "op_kind", "")


class Symbol(metaclass=_KindMeta):
    """``Symbol("x", positive=True)`` — a named indeterminant."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Sym")

    def __new__(cls, name, **assumptions):
        return _NativeSymbol(str(name), **assumptions)


class Integer(metaclass=_KindMeta):
    """``Integer(3)`` — an exact integer leaf."""

    _matches = staticmethod(lambda obj: _op_kind(obj) in ("Int", "Zero"))

    def __new__(cls, value=0):
        if isinstance(value, Expr):
            return value
        if isinstance(value, str):
            value = int(value)
        elif isinstance(value, _Fraction):
            value = value.numerator // value.denominator
        elif isinstance(value, float):
            value = int(value)
        return _NativeInteger(value)


class Rational(metaclass=_KindMeta):
    """``Rational("1.380649e-23")`` / ``Rational(3, 4)`` — exact rational."""

    _matches = staticmethod(lambda obj: _op_kind(obj) in ("Rat", "Int", "Zero"))

    def __new__(cls, numerator, denominator=None):
        if isinstance(numerator, Expr) or isinstance(denominator, Expr):
            if denominator is None:
                return numerator
            return numerator / denominator
        if denominator is None:
            value = _as_fraction(numerator)
            return _NativeRational(value.numerator, value.denominator)
        value = _as_fraction(numerator) / _as_fraction(denominator)
        return _NativeRational(value.numerator, value.denominator)


def _as_fraction(value) -> _Fraction:
    if isinstance(value, _Fraction):
        return value
    if isinstance(value, bool):
        return _Fraction(int(value))
    if isinstance(value, int):
        return _Fraction(value)
    if isinstance(value, str):
        # ``Fraction`` parses decimal/scientific strings exactly and also
        # accepts ``"3/4"`` — no binary64 round-trip.
        return _Fraction(value)
    if isinstance(value, _Decimal):
        return _Fraction(value)
    if isinstance(value, float):
        return _Fraction(value)
    raise TypeError(f"cannot convert {type(value).__name__} to a rational")


def _significant_digits(text: str) -> int:
    """Digits after dropping sign/decimal/leading zeros and the exponent."""
    count = 0
    started = False
    for char in text:
        if char in "+-":
            continue
        if char == ".":
            continue
        if char in "eE":
            break
        if not char.isdigit():
            return 0
        if char == "0" and not started:
            continue
        started = True
        count += 1
    return count


class Float(metaclass=_KindMeta):
    """``Float("1e-12")`` / ``Float(1, 50)``.

    ``dps <= 15`` is a binary64 leaf with ``_dps``/``_prec`` metadata;
    ``dps > 15`` (or a >15-significant-digit string when ``dps`` is omitted)
    interns a native arbitrary-precision ``BigFloat`` leaf.
    """

    _matches = staticmethod(lambda obj: _op_kind(obj) in ("Float", "BigFloat"))

    def __new__(cls, value=0.0, precision=None):
        if isinstance(value, Expr):
            if precision is not None:
                _core._set_float_dps(value, int(precision))
            return value
        if precision is None and isinstance(value, str):
            digits = _significant_digits(value)
            if digits > 15:
                precision = digits
        if precision is not None and int(precision) > 15:
            if isinstance(value, _Decimal):
                value = str(value)
            return _NativeFloat(value, int(precision))
        if isinstance(value, str):
            value = float(value)
        elif isinstance(value, _Decimal):
            value = float(value)
        elif isinstance(value, _Fraction):
            value = float(value)
        elif isinstance(value, int):
            value = float(value)
        expr = _NativeFloat(value)
        if precision is not None:
            _core._set_float_dps(expr, int(precision))
        return expr


class Number(metaclass=_KindMeta):
    """``Number`` — exact/float numeric leaves (for ``isinstance``)."""

    _matches = staticmethod(
        lambda obj: _op_kind(obj) in ("Zero", "Int", "Rat", "Float", "BigFloat")
    )


# ----------------------------------------------------------------------
# Symbols and assumptions
# ----------------------------------------------------------------------


def _split_tokens(names: str) -> list[str]:
    return [token for token in names.replace(",", " ").split() if token]


def _expand_range(token: str) -> list[str]:
    """Expands SymPy's ``name:stop`` / ``name:stop:step`` range syntax."""
    if ":" not in token:
        return [token]
    parts = token.split(":")
    if len(parts) not in (2, 3):
        return [token]
    start, stop = parts[0], parts[1]
    step = int(parts[2]) if len(parts) == 3 else 1
    if step == 0:
        raise ValueError("symbols() range step must be non-zero")
    if len(start) == 1 and start.isalpha() and len(stop) == 1 and stop.isalpha():
        first, last = ord(start), ord(stop)
        if first <= last:
            return [chr(code) for code in range(first, last, step)]
        return [chr(code) for code in range(first, last, -abs(step))]
    split = len(start)
    while split > 0 and start[split - 1].isdigit():
        split -= 1
    prefix, digits = start[:split], start[split:]
    start_number = int(digits) if digits else 0
    stop_number = int(stop) if stop else start_number
    return [f"{prefix}{index}" for index in range(start_number, stop_number, step)]


def symbols(names: str, *, cls: _Any = None, seq: bool = False, **assumptions: bool):
    """``sp.symbols("x y")``, ``sp.symbols("R1:5")``, ``sp.symbols("a:d")``."""
    trailing_comma = names.strip().endswith(",")
    tokens = _split_tokens(names)
    if not tokens:
        raise ValueError("symbols() needs at least one name")
    expanded: list[str] = []
    for token in tokens:
        expanded.extend(_expand_range(token))
    creator = Symbol if cls is None else cls
    created = tuple(creator(name, **assumptions) for name in expanded)
    if len(created) == 1 and not seq and not trailing_comma:
        return created[0]
    return created


_dummy_counter = _itertools.count()


def Dummy(name: str | None = None, **assumptions: bool):
    """``Dummy()`` — a symbol guaranteed unique within the process."""
    index = next(_dummy_counter)
    if name is None:
        identifier = f"_Dummy_{index}"
    else:
        identifier = f"_{name}_{index}"
    return _NativeSymbol(identifier, **assumptions)


class _S:
    """The common attributes of SymPy's ``S`` singleton; ``S(x)`` sympifies."""

    Zero = Integer(0)
    One = Integer(1)
    NegativeOne = Integer(-1)
    Half = Rational(1, 2)
    Pi = pi
    Exp1 = E
    ImaginaryUnit = I
    Infinity = oo
    NegativeInfinity = neg_oo
    NaN = nan
    ComplexInfinity = zoo
    true = True
    false = False

    def __call__(self, value: _Any) -> Expr:
        return sympify(value)


S = _S()


class Function:
    """``f = sp.Function("f"); f(x)`` — an uninterpreted symbolic function."""

    def __init__(self, name: _Any):
        if type(self) is not Function:
            raise NotImplementedError(
                "subclassing zym.sympy_compat.Function with a custom eval is "
                "not supported; use custom_fun(name, args)"
            )
        self.name = str(name)

    def __call__(self, *args: _Any) -> Expr:
        if type(self) is not Function:
            raise NotImplementedError(
                "custom Function subclasses are not supported by zym"
            )
        return custom_fun(self.name, list(args))

    def __repr__(self) -> str:
        return f"Function({self.name!r})"


class SympifyError(TypeError):
    """Raised when :func:`sympify` cannot interpret an object."""


def _is_sympy_object(obj: _Any) -> bool:
    """True for a real SymPy object, without importing SymPy to find out."""
    module = type(obj).__module__
    return module == "sympy" or module.startswith("sympy.")


def _from_foreign_sympy(obj: _Any) -> Expr:
    # Lazy: only a caller that already holds SymPy objects pays for SymPy.
    from ..sympy_bridge import from_sympy

    return from_sympy(obj)


def sympify(obj: _Any) -> Expr:
    """Converts Python numbers/strings/expressions into a Zym expression."""
    if isinstance(obj, Expr):
        return obj
    if isinstance(obj, str):
        return _core.parse(obj)
    if isinstance(obj, bool):
        return Integer(int(obj))
    if isinstance(obj, int):
        return Integer(obj)
    if isinstance(obj, _Fraction):
        return Rational(obj.numerator, obj.denominator)
    if isinstance(obj, _Decimal):
        return Rational(str(obj))
    if isinstance(obj, float):
        return Float(obj)
    if isinstance(obj, complex):
        return Float(obj.real) + I * Float(obj.imag)
    if isinstance(obj, (list, tuple)):
        return type(obj)(sympify(item) for item in obj)
    if _is_sympy_object(obj):
        return _from_foreign_sympy(obj)
    raise SympifyError(f"cannot sympify {type(obj).__name__}")


def _apply(expr: _Any, method: str, *args: _Any, **kwargs: _Any) -> _Any:
    """Applies an ``Expr`` method, mapping over lists/tuples like SymPy."""
    if isinstance(expr, Expr):
        return getattr(expr, method)(*args, **kwargs)
    if isinstance(expr, (list, tuple)):
        return type(expr)(_apply(item, method, *args, **kwargs) for item in expr)
    if _is_sympy_object(expr):
        return getattr(_from_foreign_sympy(expr), method)(*args, **kwargs)
    raise TypeError(f"expected a zym.Expr, got {type(expr).__name__}")


# ----------------------------------------------------------------------
# Simplification
# ----------------------------------------------------------------------


def simplify(expr: _Any, **kwargs: _Any) -> _Any:
    return _apply(expr, "simplify")


def simplify_fast(expr: _Any) -> _Any:
    return _apply(expr, "simplify_fast")


def expand(expr: _Any, **kwargs: _Any) -> _Any:
    return _apply(expr, "expand")


def factor(expr: _Any, **kwargs: _Any) -> _Any:
    # SymPy maps `factor` over a rational function's numerator and denominator.
    if isinstance(expr, Expr):
        numerator, denominator = fraction(expr)
        if denominator != 1:
            return _apply(numerator, "factor", **kwargs) / _apply(
                denominator, "factor", **kwargs
            )
    return _apply(expr, "factor", **kwargs)


#: The guarded cancellation limits (same values as the Rust engine).
CANCEL_MAX_OPS = _core.CANCEL_MAX_OPS
CANCEL_MAX_TERMS = _core.CANCEL_MAX_TERMS


class CancelStatus:
    """Observable outcomes of :func:`cancel_with_status`."""

    Exact = "Exact"
    CoprimeScreened = "CoprimeScreened"
    SkippedOpsLimit = "SkippedOpsLimit"
    SkippedTermsLimit = "SkippedTermsLimit"


def cancel(expr: _Any) -> _Any:
    return _apply(expr, "cancel")


def cancel_with_status(expr: _Any):
    """``(cancelled, status)`` with the exact-path guard status."""
    return sympify(expr).cancel_with_status()


def cancel_exact(expr: _Any) -> _Any:
    """Exact cancellation that bypasses the operation/term guards."""
    return _apply(expr, "cancel_exact")


def together(expr: _Any) -> _Any:
    return _apply(expr, "together")


def apart(expr: _Any, var: _Any) -> _Any:
    return _apply(expr, "apart", var)


def collect(expr: _Any, var: _Any) -> _Any:
    return _apply(expr, "collect", var)


def trigsimp(expr: _Any) -> _Any:
    return _apply(expr, "trigsimp")


def fu(expr: _Any) -> _Any:
    return _apply(expr, "fu")


def radsimp(expr: _Any) -> _Any:
    return _apply(expr, "radsimp")


def sqrtdenest(expr: _Any) -> _Any:
    return _apply(expr, "sqrtdenest")


def refine(expr: _Any, **kwargs: _Any) -> _Any:
    return _apply(expr, "refine")


def powsimp(expr: _Any, force: bool = False) -> _Any:
    return _apply(expr, "powsimp", force)


def powdenest(expr: _Any, force: bool = False) -> _Any:
    return _apply(expr, "powdenest", force)


def logcombine(expr: _Any, force: bool = False) -> _Any:
    return _apply(expr, "logcombine", force)


def expand_log(expr: _Any, force: bool = False) -> _Any:
    return _apply(expr, "expand_log", force)


def expand_trig(expr: _Any) -> _Any:
    return _apply(expr, "expand_trig")


def nsimplify(expr: _Any, tol: float = 1e-10) -> _Any:
    return _apply(expr, "nsimplify", tol)


def fold_parallel(expr: _Any) -> _Any:
    return _apply(expr, "fold_parallel")


def expand_parallel(expr: _Any, cancel: bool = False) -> _Any:
    return _apply(expr, "expand_parallel", cancel)


def fraction(expr: _Any):
    """``sp.fraction(expr) -> (numerator, denominator)``."""
    return sympify(expr).as_numer_denom()


# ----------------------------------------------------------------------
# Complex helpers (symbolic via custom functions, exact on constants)
# ----------------------------------------------------------------------

_REAL_CONSTANT_NAMES = frozenset(
    {"Pi", "E", "EulerGamma", "Catalan", "GoldenRatio"}
)


def _exact_number(value: _Any):
    """Exact ``Fraction``/``float`` of a numeric leaf, else ``None``."""
    kind = getattr(value, "op_kind", None)
    if kind == "Zero":
        return _Fraction(0)
    if kind == "Int":
        return _Fraction(int(value.as_int_str()))
    if kind == "Rat":
        numerator, denominator = value.as_rat_strs()
        return _Fraction(int(numerator), int(denominator))
    if kind == "BigFloat":
        return _Fraction(_Decimal(value.as_bigfloat_str()))
    if kind == "Float":
        number = value.as_float()
        if not _math.isfinite(number):
            return None
        return number
    if isinstance(value, (int, _Fraction, _Decimal)):
        return _as_fraction(value)
    if isinstance(value, float):
        return value if _math.isfinite(value) else None
    return None


def _real_number(value: _Any) -> bool:
    return isinstance(value, (int, float, _Fraction))


def _is_zero(value: _Any) -> bool:
    if isinstance(value, Expr):
        return value == 0
    return value == 0


def _known_positive(value: _Any) -> bool:
    if _real_number(value):
        return value > 0
    if isinstance(value, Expr):
        return value.is_positive is True
    return False


def _known_negative(value: _Any) -> bool:
    if _real_number(value):
        return value < 0
    if isinstance(value, Expr):
        return value.is_positive is False and value.is_real is True
    return False


def _to_expr(value: _Any):
    if isinstance(value, Expr):
        return value
    if isinstance(value, _Fraction):
        return Rational(value.numerator, value.denominator)
    if isinstance(value, float):
        return Float(value)
    return Integer(value)


def _complex_parts(value: _Any):
    """Exact ``(real, imaginary)`` parts, or ``None`` for symbolic inputs."""
    if not isinstance(value, Expr):
        return (_exact_number(value), _Fraction(0))
    kind = value.op_kind
    number = _exact_number(value)
    if number is not None:
        return (number, _Fraction(0))
    if kind == "Const":
        name = value.const_name()
        if name == "I":
            return (_Fraction(0), _Fraction(1))
        if name in _REAL_CONSTANT_NAMES:
            return (value, _Fraction(0))
        return None
    if kind == "Add":
        total_real: _Any = _Fraction(0)
        total_imag: _Any = _Fraction(0)
        for child in value.args:
            part = _complex_parts(child)
            if part is None:
                return None
            total_real = total_real + part[0]
            total_imag = total_imag + part[1]
        return (total_real, total_imag)
    if kind == "Mul":
        total_real: _Any = _Fraction(1)
        total_imag: _Any = _Fraction(0)
        for child in value.args:
            part = _complex_parts(child)
            if part is None:
                return None
            other_real, other_imag = part
            total_real, total_imag = (
                total_real * other_real - total_imag * other_imag,
                total_real * other_imag + total_imag * other_real,
            )
        return (total_real, total_imag)
    return None


def re(value: _Any):
    """Real part, using Rust symbolic decomposition."""
    value = sympify(value)
    if value == nan or value == zoo:
        return nan
    if value.is_real is True:
        return value
    parts = _complex_parts(value)
    if parts is not None:
        return _to_expr(parts[0])
    return value.re()


def im(value: _Any):
    """Imaginary part, using Rust symbolic decomposition."""
    value = sympify(value)
    if value == nan or value == zoo:
        return nan
    if value.is_real is True:
        return Integer(0)
    parts = _complex_parts(value)
    if parts is not None:
        return _to_expr(parts[1])
    return value.im()


def conjugate(value: _Any):
    """Complex conjugate, using Rust symbolic decomposition."""
    value = sympify(value)
    if value == nan:
        return nan
    if value.is_real is True:
        return value
    parts = _complex_parts(value)
    if parts is not None:
        return _to_expr(parts[0]) - I * _to_expr(parts[1])
    return value.conjugate()


def arg(value: _Any):
    """Argument; exact for real/pure-imaginary values else symbolic."""
    value = sympify(value)
    parts = _complex_parts(value)
    if parts is not None:
        real, imag = parts
        if _is_zero(imag):
            if _is_zero(real):
                return Integer(0)
            if _known_positive(real):
                return Integer(0)
            if _known_negative(real):
                return pi
        elif _is_zero(real) and _real_number(imag):
            return pi / 2 if imag > 0 else -pi / 2
    return value.arg()


def Max(*args: _Any):
    """``Max(1, 3, 2) == 3`` for numeric arguments; symbolic otherwise."""
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        args = tuple(args[0])
    if not args:
        raise ValueError("Max() needs at least one argument")
    values = [_exact_number(value) for value in args]
    exact = all(value is not None for value in values)
    if not exact:
        # ``Abs(complex)`` and friends evaluate to an exact-looking real number
        # only after ``evalf``; fold those too so numeric tolerance checks do
        # not leave an uncompilable custom ``Max`` node behind.
        for index, value in enumerate(args):
            if values[index] is not None:
                continue
            try:
                evaluated = sympify(value).evalf()
            except (TypeError, ValueError, NotImplementedError):
                continue
            if isinstance(evaluated, float):
                values[index] = evaluated
                continue
            if getattr(evaluated, "free_symbols", None):
                continue
            try:
                values[index] = float(evaluated)
            except (TypeError, ValueError):
                continue
        if all(value is not None for value in values):
            best = max(range(len(values)), key=lambda index: values[index])
            return Float(values[best])
    if exact and all(value is not None for value in values):
        best = max(range(len(values)), key=lambda index: values[index])
        return sympify(args[best])
    # SymPy's Max sorts its arguments; doing it here keeps `Max(x, 1)` and
    # `Max(1, x)` structurally equal (and stable across a bridge round-trip).
    ordered = sorted((sympify(value) for value in args), key=default_sort_key)
    return custom_fun("Max", ordered)


# ----------------------------------------------------------------------
# Calculus
# ----------------------------------------------------------------------


def diff(expr: _Any, *args: _Any) -> _Any:
    """``diff(f, x)``, ``diff(f, x, 2)``, ``diff(f, x, 2, y)`` or ``diff(f, (x, 2))``."""
    out = expr
    i = 0
    while i < len(args):
        target = args[i]
        if isinstance(target, tuple):
            if len(target) != 2:
                raise ValueError("diff() tuples must be (variable, order)")
            out = out.diff(target[0], target[1])
            i += 1
            continue
        order = 1
        if i + 1 < len(args) and isinstance(args[i + 1], int):
            order = args[i + 1]
            i += 1
        out = out.diff(target, order)
        i += 1
    return out


def integrate(expr: _Any, *limits: _Any) -> _Any:
    """``integrate(f, x)``, ``integrate(f, (x, a, b))`` and iterated limits."""
    if not limits:
        raise TypeError("integrate() needs an integration variable")
    out = expr
    for limit in limits:
        if isinstance(limit, tuple):
            if not limit:
                raise ValueError("integrate() needs an integration variable")
            var, bounds = limit[0], limit[1:]
            if not bounds:
                out = out.integrate(var)
            elif len(bounds) == 2:
                out = out.integrate(var, bounds[0], bounds[1])
            else:
                raise ValueError("integrate() bounds must be (var, lo, hi)")
        else:
            out = out.integrate(limit)
    return out


def limit(expr: _Any, var: _Any, point: _Any, dir: str = "+") -> _Any:
    return expr.limit(var, point, dir)


def series(
    expr: _Any,
    x: _Any = None,
    x0: _Any = 0,
    n: int = 6,
    dir: str = "+",
) -> _Any:
    del dir
    if x is None:
        free = expr.free_symbols
        if not free:
            return expr
        x = sorted(free, key=str)[0]
    return expr.series(x, x0, n)


def summation(expr: _Any, *limits: _Any) -> _Any:
    """``summation(f, (k, a, b))`` (and iterated limits)."""
    out = expr
    for limit in limits:
        if len(limit) != 3:
            raise ValueError("summation() limits must be (var, lower, upper)")
        var, lower, upper = limit
        out = out.summation(var, lower, upper)
    return out


def _flatten_symbols(items: _Any) -> list:
    """Accepts both ``solve(eqs, x, y)`` and ``solve(eqs, [x, y])``."""
    out: list = []
    for item in items:
        if isinstance(item, (list, tuple)):
            out.extend(item)
        else:
            out.append(item)
    return out


def _equation_expr(obj: _Any) -> _Any:
    if isinstance(obj, Expr) and obj.is_Equality:
        lhs, rhs = obj.args
        return lhs - rhs
    return obj


def solve(f: _Any, *symbols: _Any, **flags: _Any) -> _Any:
    """``solve(eq, x)`` / ``solve([eq1, eq2], [x, y])`` (list of dicts)."""
    del flags
    core = _core
    if isinstance(f, (list, tuple)):
        equations = [_equation_expr(item) for item in f]
        vars_ = _flatten_symbols(symbols) or sorted(equations[0].free_symbols, key=str)
        solutions = core.solve_system(equations, vars_)
        return [dict(zip(vars_, solution)) for solution in solutions]
    equation = _equation_expr(f)
    vars_ = _flatten_symbols(symbols) or list(equation.free_symbols)
    vars_ = sorted(vars_, key=str)
    if not vars_:
        return []
    if len(vars_) != 1:
        raise NotImplementedError(
            "solve() with several free symbols needs an explicit equation system"
        )
    return list(equation.solve(vars_[0]))


def groebner(
    polys: _Any,
    *gens: _Any,
    order: str = "grevlex",
    modulus: _Any = None,
) -> _Any:
    """``groebner(polys, x, y, order=...)`` or ``groebner(polys, [x, y])``."""
    if len(gens) == 1 and isinstance(gens[0], (list, tuple)):
        gens = tuple(gens[0])
    return _core.groebner(list(polys), list(gens), order=order, mod_p=modulus)


def roots(expression: _Any, x: _Any = None, *, multiple: bool = False):
    """Exact roots with multiplicities: ``roots((x-1)**2*(x-2), x)``.

    Returns ``{root: multiplicity}`` by default and the repeated root list when
    ``multiple=True`` (SymPy's contract). Factors above degree 4 that have no
    closed form in the current engine are skipped.
    """
    from .poly import PolynomialError

    expression = sympify(expression)
    if x is None:
        free = sorted(expression.free_symbols, key=str)
        x = free[0] if free else None
    if x is None:
        return [] if multiple else {}
    x = sympify(x)
    try:
        roots_with_multiplicity = expression.roots_with_multiplicity(x)
    except (ValueError, TypeError) as exc:
        raise PolynomialError(str(exc)) from exc
    found: dict = {}
    for root, multiplicity in roots_with_multiplicity:
        found[root] = found.get(root, 0) + multiplicity
    if multiple:
        out: list = []
        for root, multiplicity in found.items():
            out.extend([root] * multiplicity)
        return out
    return found


def factor_list(expression: _Any, *gens: _Any):
    """``factor_list(expr) -> (unit, [(factor, multiplicity), ...])``."""
    del gens
    expression = sympify(expression)
    try:
        return _core._factor_list(expression)
    except ValueError as exc:
        from .poly import PolynomialError

        raise PolynomialError(str(exc)) from exc


# ----------------------------------------------------------------------
# Introspection helpers
# ----------------------------------------------------------------------


def count_ops(expr: _Any, visual: bool | None = None) -> int:
    """SymPy's operation count (saturated at 65535).

    ``visual`` is accepted for signature compatibility; the count is always the
    structural operation count.
    """
    del visual
    return sympify(expr).count_ops()


def default_sort_key(expr: _Any):
    """Deterministic total-order key used for stable result ordering."""
    value = _exact_number(expr)
    if value is not None:
        return (0, float(value), "")
    kind = getattr(expr, "op_kind", "")
    order = {
        "Zero": 0,
        "Int": 1,
        "Rat": 2,
        "Float": 3,
        "Const": 4,
        "Sym": 5,
        "Add": 6,
        "Mul": 7,
        "Pow": 8,
        "Fun": 9,
        "Parallel": 10,
    }
    return (1, order.get(kind, 99), sstr(expr))


def preorder_traversal(expr: _Any):
    """Yields every subexpression in preorder (explicit stack, no recursion)."""
    expression = sympify(expr)
    stack = [expression]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(list(node.args)))


# ----------------------------------------------------------------------
# Relational constructors (native `ExtKind::Relation` nodes)
# ----------------------------------------------------------------------


def _is_relation(obj: _Any, op: str | None = None) -> bool:
    if _op_kind(obj) != "Relation":
        return False
    return op is None or getattr(obj, "rel_op", None) == op


def _numeric_eq(lhs: Expr, rhs: Expr) -> bool:
    """Exact numeric equality for two concrete expressions."""
    try:
        return bool(lhs <= rhs) and bool(lhs >= rhs)
    except TypeError:
        return lhs == rhs


class Eq(metaclass=_KindMeta):
    """``Eq(lhs, rhs)`` — ``True``/``False`` for concrete equal/unequal values,
    otherwise a native equality relation."""

    _matches = staticmethod(lambda obj: _is_relation(obj, "=="))

    def __new__(cls, lhs: _Any, rhs: _Any):
        left, right = sympify(lhs), sympify(rhs)
        if left == right:
            return True
        if isinstance(left, Expr) and isinstance(right, Expr):
            if left.is_number and right.is_number:
                return _numeric_eq(left, right)
            return _core.Eq(left, right)
        return left == right


class Ne(metaclass=_KindMeta):
    """``Ne(lhs, rhs)`` — ``True``/``False`` for concrete values, otherwise an
    inequality relation."""

    _matches = staticmethod(lambda obj: _is_relation(obj, "!="))

    def __new__(cls, lhs: _Any, rhs: _Any):
        left, right = sympify(lhs), sympify(rhs)
        if left == right:
            return False
        if isinstance(left, Expr) and isinstance(right, Expr):
            if left.is_number and right.is_number:
                return not _numeric_eq(left, right)
            return _core._rel(left, right, "ne")
        return left != right


def _ordering(lhs: _Any, rhs: _Any, op: str):
    left, right = sympify(lhs), sympify(rhs)
    if not isinstance(left, Expr) or not isinstance(right, Expr):
        return left < right
    if left.is_number and right.is_number:
        return {
            "lt": lambda: left < right,
            "le": lambda: left <= right,
            "gt": lambda: left > right,
            "ge": lambda: left >= right,
        }[op]()
    return _core._rel(left, right, op)


class Lt(metaclass=_KindMeta):
    _matches = staticmethod(lambda obj: _is_relation(obj, "<"))

    def __new__(cls, lhs: _Any, rhs: _Any):
        return _ordering(lhs, rhs, "lt")


class Le(metaclass=_KindMeta):
    _matches = staticmethod(lambda obj: _is_relation(obj, "<="))

    def __new__(cls, lhs: _Any, rhs: _Any):
        return _ordering(lhs, rhs, "le")


class Gt(metaclass=_KindMeta):
    _matches = staticmethod(lambda obj: _is_relation(obj, ">"))

    def __new__(cls, lhs: _Any, rhs: _Any):
        return _ordering(lhs, rhs, "gt")


class Ge(metaclass=_KindMeta):
    _matches = staticmethod(lambda obj: _is_relation(obj, ">="))

    def __new__(cls, lhs: _Any, rhs: _Any):
        return _ordering(lhs, rhs, "ge")


class Relational(metaclass=_KindMeta):
    """Abstract relational base; constructs an equality like SymPy."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Relation")

    def __new__(cls, lhs: _Any, rhs: _Any):
        return Eq(lhs, rhs)


Equality = Eq
Unequality = Ne
StrictLessThan = Lt
LessThan = Le
StrictGreaterThan = Gt
GreaterThan = Ge


# ----------------------------------------------------------------------
# First-class inert calculus nodes (real `ExtKind::{Integral,Limit,Sum,Product}`)
# ----------------------------------------------------------------------


def _limit_parts(limit: _Any):
    if isinstance(limit, (tuple, list)):
        if len(limit) == 1:
            return sympify(limit[0]), None, None
        if len(limit) == 3:
            return sympify(limit[0]), sympify(limit[1]), sympify(limit[2])
        raise ValueError("a limit must be `(var,)` or `(var, lower, upper)`")
    return sympify(limit), None, None


class Integral(metaclass=_KindMeta):
    """``Integral(expr, x)`` / ``Integral(expr, (x, lo, hi))`` — native node."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Integral")

    def __new__(cls, expr: _Any, *limits: _Any):
        if not limits:
            raise ValueError("Integral expects at least one integration variable")
        out = sympify(expr)
        for limit in limits:
            var, lower, upper = _limit_parts(limit)
            if lower is None:
                out = _core.Integral(out, var)
            else:
                out = _core.Integral(out, var, lower, upper)
        return out


class Sum(metaclass=_KindMeta):
    """``Sum(expr, (k, lo, hi))`` — native summation node."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Sum")

    def __new__(cls, expr: _Any, *limits: _Any):
        out = sympify(expr)
        for limit in limits:
            var, lower, upper = _limit_parts(limit)
            if lower is None or upper is None:
                raise ValueError("Sum expects (variable, lower, upper)")
            out = _core.Sum(out, var, lower, upper)
        return out


class Product(metaclass=_KindMeta):
    """``Product(expr, (k, lo, hi))`` — native product node."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Product")

    def __new__(cls, expr: _Any, *limits: _Any):
        out = sympify(expr)
        for limit in limits:
            var, lower, upper = _limit_parts(limit)
            if lower is None or upper is None:
                raise ValueError("Product expects (variable, lower, upper)")
            out = _core.Product(out, var, lower, upper)
        return out


class Limit(metaclass=_KindMeta):
    """``Limit(expr, z, z0, dir='+')`` — native inert limit node."""

    _matches = staticmethod(lambda obj: _op_kind(obj) == "Limit")

    def __new__(
        cls, expr: _Any, var: _Any, point: _Any, dir: str = "+-"
    ):
        direction = {"+/-": "+-", "-/+": "+-"}.get(dir, dir)
        if direction not in ("+", "-", "+-"):
            raise ValueError('Limit dir must be "+", "-" or "+-"')
        return _core.Limit(sympify(expr), sympify(var), sympify(point), direction)


class Derivative:
    """``sp.Derivative(expr, x).doit()``."""

    def __init__(self, expr: _Any, *variables: _Any):
        if not variables:
            raise ValueError("Derivative expects at least one variable")
        self.expr = expr
        self.variables = variables

    def doit(self, **hints: _Any) -> Expr:
        del hints
        out = self.expr
        for var in self.variables:
            if isinstance(var, tuple):
                out = out.diff(var[0], var[1])
            else:
                out = out.diff(var)
        return out

    def __repr__(self) -> str:
        return f"Derivative({self.expr}, {self.variables})"


class AccumBounds:
    """A lightweight bounded interval, enough for ``isinstance`` checks."""

    def __init__(self, minimum: _Any, maximum: _Any):
        self.min = minimum
        self.max = maximum

    def __repr__(self) -> str:
        return f"AccumBounds({self.min}, {self.max})"

    def __eq__(self, other: _Any) -> bool:
        return (
            isinstance(other, AccumBounds)
            and self.min == other.min
            and self.max == other.max
        )

    def __hash__(self) -> int:
        return hash((self.min, self.max))


# ----------------------------------------------------------------------
# Matrices
# ----------------------------------------------------------------------

# The constructors live in the ``matrices`` subpackage and are re-exported
# here, so ``sp.eye is matrices.eye`` and both import paths share one object.
from .matrices import diag, eye, ones, zeros  # noqa: E402

Matrix = _NativeMatrix
MatrixBase = _NativeMatrix
MutableDenseMatrix = _NativeMatrix


# ----------------------------------------------------------------------
# Numeric helpers and printing
# ----------------------------------------------------------------------


def lambdify(
    args: _Any,
    expr: _Any,
    modules: _Any = "numpy",
    cse: bool = True,
) -> _Any:
    """Compiles ``expr`` into a fast numeric callable.

    ``args`` is a symbol or a sequence of symbols; ``expr`` may be one
    expression, a list/tuple (fused multi-output) or a :class:`Matrix`.
    Calling the result inspects its arguments: NumPy arrays become per-point
    ``vars`` and Python scalars become per-sweep ``params``, so
    ``f(s_array, R1, R2, C)`` compiles one fused programme per argument-shape
    signature and runs it on the Phase 6C.1 kernel.

    Supported ``modules`` values are ``"numpy"`` (default) and ``None``;
    custom module dicts raise ``NotImplementedError``.
    """
    del cse  # the engine always shares common subexpressions
    if modules not in (None, "numpy", "numpy,"):
        raise NotImplementedError(
            "zym.sympy_compat.lambdify supports modules='numpy' (or None); "
            f"got {modules!r}"
        )
    if isinstance(args, (str, Expr)):
        args = (args,)
    syms = [arg if isinstance(arg, Expr) else symbols(arg) for arg in args]

    core = _core
    kind = "expr"
    matrix_shape = None
    if isinstance(expr, Matrix):
        kind = "matrix"
        matrix_shape = expr.shape
        outputs = [
            expr[row, col]
            for row in range(matrix_shape[0])
            for col in range(matrix_shape[1])
        ]
    elif isinstance(expr, (list, tuple)):
        kind = "list"
        outputs = [sympify(item) for item in expr]
    else:
        outputs = [sympify(expr)]

    cache: dict = {}

    def _program(mask):
        key = tuple(mask)
        if key not in cache:
            variables = [sym for sym, flag in zip(syms, mask) if flag]
            params = [sym for sym, flag in zip(syms, mask) if not flag]
            cache[key] = core.compile(outputs, vars=variables, params=params)
        return cache[key]

    def _lambdified(*values: _Any, out: _Any = None) -> _Any:
        if len(values) != len(syms):
            raise TypeError(f"expected {len(syms)} argument(s), got {len(values)}")
        try:
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise ImportError("lambdify() needs NumPy") from exc

        mask = [isinstance(value, np.ndarray) and value.ndim >= 1 for value in values]
        array_values = [value for value, flag in zip(values, mask) if flag]
        n_points = 1
        if array_values:
            n_points = int(array_values[0].shape[0])
            if any(int(value.shape[0]) != n_points for value in array_values):
                raise ValueError("all array arguments must have the same length")
        complex_input = any(
            np.iscomplexobj(value) for value, flag in zip(values, mask) if flag
        ) or any(
            isinstance(value, complex) for value, flag in zip(values, mask) if not flag
        )

        program = _program(mask)
        var_planes = [np.ascontiguousarray(value) for value, flag in zip(values, mask) if flag]
        param_values = [value for value, flag in zip(values, mask) if not flag]

        results = None
        if not complex_input:
            try:
                real_out = [np.zeros(n_points) for _ in outputs]
                program.eval_into(
                    [
                        np.ascontiguousarray(value, dtype=np.float64)
                        for value in var_planes
                    ],
                    real_out,
                    params=[float(value) for value in param_values],
                )
                results = real_out
            except Exception:
                results = None
        if results is None:
            params_re = [float(np.real(value)) for value in param_values]
            params_im = [float(np.imag(value)) for value in param_values]
            if not any(params_im):
                # Interleaved `complex128` inputs with real parameters: one
                # fused AoS kernel call, no deinterleave scratch.
                block = np.zeros((len(outputs), n_points), dtype=np.complex128)
                program.eval_complex_into(
                    [
                        np.ascontiguousarray(value, dtype=np.complex128)
                        for value in var_planes
                    ],
                    block,
                    params=params_re,
                )
                results = [block[index] for index in range(len(outputs))]
            else:
                # Complex scalar parameters need the SoA entry point.
                re_planes = [
                    np.ascontiguousarray(np.real(value), dtype=np.float64)
                    for value in var_planes
                ]
                im_planes = [
                    np.ascontiguousarray(np.imag(value), dtype=np.float64)
                    for value in var_planes
                ]
                out_re = [np.zeros(n_points) for _ in outputs]
                out_im = [np.zeros(n_points) for _ in outputs]
                program.eval_complex_soa_into(
                    re_planes,
                    im_planes,
                    out_re,
                    out_im,
                    params=params_re,
                    params_im=params_im,
                )
                results = [re + 1j * im for re, im in zip(out_re, out_im)]

        scalar_call = not array_values
        if scalar_call:
            wrapped: list = []
            for array in results:
                value = complex(array[0])
                if not complex_input and value.imag == 0.0:
                    wrapped.append(value.real)
                else:
                    wrapped.append(value)
        else:
            wrapped = [np.asarray(array) for array in results]

        if kind == "matrix":
            rows, cols = matrix_shape
            if scalar_call:
                key = [
                    [wrapped[row * cols + col] for col in range(cols)]
                    for row in range(rows)
                ]
                final: _Any = key
            else:
                flat = [array.reshape(n_points) for array in wrapped]
                final = [flat[row * cols:(row + 1) * cols] for row in range(rows)]
        elif kind == "list":
            final = wrapped
        else:
            final = wrapped[0]

        if out is not None:
            targets = out if isinstance(out, (list, tuple)) else [out]
            sources = wrapped if isinstance(final, list) else [final]
            for target, source in zip(targets, sources):
                np.copyto(np.asarray(target), np.asarray(source))
            return out
        return final

    return _lambdified


def N(expr: _Any, n: int = 15, chop: bool = False, **kwargs: _Any) -> _Any:
    """``sp.N(expr, n)`` — pure-Rust numeric evaluation.

    ``n > 15`` or ``chop=True`` returns a ``BigFloat`` expression tree from
    ``zym-core``'s adaptive ``evalf_mp``; the default keeps the legacy binary64
    return value for script compatibility.
    """
    subs = kwargs.pop("subs", None)
    if kwargs:
        raise TypeError(f"unexpected N() keyword(s): {', '.join(kwargs)}")
    if isinstance(expr, _NativeMatrix):
        return expr.evalf(n, chop)
    expr = sympify(expr)
    if subs is None:
        return expr.evalf(n=n, chop=chop)
    return expr.evalf(subs=subs, n=n, chop=chop)


def latex(expr: _Any, *, sympy_style: bool = False) -> str:
    """LaTeX text.

    The default keeps the historical Zym rendering (and all existing tool
    goldens). ``sympy_style=True`` opts into SymPy's symbol conventions
    (``C1`` -> ``C_{1}``, ``Rl`` -> ``Rl``).
    """
    if isinstance(expr, Matrix):
        if sympy_style:
            rows = [
                " & ".join(latex(expr[r, c], sympy_style=True) for c in range(expr.cols))
                for r in range(expr.rows)
            ]
            return "\\left[\\begin{matrix} " + " \\\\ ".join(rows) + " \\end{matrix}\\right]"
        return expr.to_latex()
    if isinstance(expr, Expr):
        if sympy_style:
            return expr.to_sympy_latex()
        return expr.to_latex()
    return str(expr)


def sstr(expr: _Any, *, sympy_style: bool = False) -> str:
    """SymPy-style plain text: powers use ``**`` and names are unquoted.

    The default is the historical compatibility form (byte-for-byte stable for
    the existing circuit-tool golden assertions). ``sympy_style=True`` also
    applies SymPy's deterministic polynomial term ordering.
    """
    if isinstance(expr, Matrix):
        if sympy_style:
            rows = [
                "[" + ", ".join(sstr(expr[r, c], sympy_style=True) for c in range(expr.cols)) + "]"
                for r in range(expr.rows)
            ]
            return "Matrix([" + ", ".join(rows) + "])"
        return str(expr)
    if isinstance(expr, Expr):
        if sympy_style:
            return expr.to_sympy_str()
        text = str(expr).replace("^", "**")
        if "`" in text:
            text = _re.sub(
                r"`((?:[^`\\]|\\.)*)`",
                lambda match: _re.sub(r"\\(.)", r"\1", match.group(1)),
                text,
            )
        return text
    return str(expr)


def pprint(expr: _Any, **kwargs: _Any) -> None:
    del kwargs
    print(sstr(expr))


def init_printing(*args: _Any, **kwargs: _Any) -> None:
    """No-op accepted for SymPy script compatibility (Jupyter uses ``_repr_latex_``)."""


def log(x: _Any, base: _Any = None) -> _Any:
    """``log(x)`` or ``log(x, base) == log(x) / log(base)``."""
    if base is None:
        return _core.log(x)
    return _core.log(x) / _core.log(base)


# ----------------------------------------------------------------------
# Submodules and exceptions
# ----------------------------------------------------------------------

from .matrices import (  # noqa: E402  (re-exported after the core surface)
    Matrix,
    MatrixBase,
    MutableDenseMatrix,
    NonInvertibleMatrixError,
)
from .matrices.exceptions import PoleError, PolynomialError  # noqa: E402
from .poly import Poly  # noqa: E402
from . import printing  # noqa: E402
from ..sympy_bridge import from_sympy, to_sympy  # noqa: E402

sympy_str = printing.sympy_str
sympy_latex = printing.sympy_latex


__all__ = [
    "Abs",
    "AccumBounds",
    "Add",
    "Basic",
    "Context",
    "Derivative",
    "Dummy",
    "E",
    "Eq",
    "Expr",
    "Float",
    "Function",
    "I",
    "IntMatrix",
    "Integer",
    "Integral",
    "Limit",
    "Matrix",
    "MatrixBase",
    "Max",
    "Mul",
    "MutableDenseMatrix",
    "N",
    "NonInvertibleMatrixError",
    "Number",
    "Parallel",
    "PoleError",
    "Poly",
    "PolynomialError",
    "Pow",
    "Rational",
    "S",
    "Sum",
    "Symbol",
    "SympifyError",
    "abs_",
    "apart",
    "arg",
    "asin",
    "atan",
    "cancel",
    "collect",
    "conjugate",
    "cos",
    "cosh",
    "cot",
    "count_ops",
    "csc",
    "custom_fun",
    "default_sort_key",
    "diag",
    "diff",
    "exp",
    "expand",
    "expand_log",
    "expand_parallel",
    "expand_trig",
    "eye",
    "factor",
    "factor_list",
    "false",
    "fold_parallel",
    "fraction",
    "fu",
    "groebner",
    "im",
    "init_printing",
    "integrate",
    "lambdify",
    "latex",
    "limit",
    "ln",
    "log",
    "logcombine",
    "nan",
    "neg_oo",
    "nsimplify",
    "ones",
    "oo",
    "parallel",
    "pi",
    "powdenest",
    "powsimp",
    "pprint",
    "preorder_traversal",
    "radsimp",
    "re",
    "refine",
    "roots",
    "sec",
    "series",
    "simplify",
    "simplify_fast",
    "sin",
    "sinh",
    "solve",
    "sqrt",
    "sqrtdenest",
    "sstr",
    "summation",
    "sympify",
    "symbols",
    "tan",
    "tanh",
    "together",
    "trigsimp",
    "true",
    "zeros",
    "zoo",
    # Batch E2 additions
    "CANCEL_MAX_OPS",
    "CANCEL_MAX_TERMS",
    "CancelStatus",
    "cancel_with_status",
    "cancel_exact",
    "Ne",
    "Lt",
    "Le",
    "Gt",
    "Ge",
    "Relational",
    "Equality",
    "Unequality",
    "StrictLessThan",
    "LessThan",
    "StrictGreaterThan",
    "GreaterThan",
    "Product",
    "sympy_str",
    "sympy_latex",
    "printing",
    "to_sympy",
    "from_sympy",
]
