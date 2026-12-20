"""Type stubs for the Zym Python package (PEP 484)."""

from __future__ import annotations

from typing import (
    Any,
    ContextManager,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
import numpy.typing as npt

__version__: str

#: Mathematical constants as expressions in the default context.
pi: Expr
E: Expr
I: Expr
oo: Expr
neg_oo: Expr
nan: Expr
zoo: Expr

class NonInvertibleMatrixError(ValueError): ...

NumberLike = Union["Expr", int, float]

class Expr:
    """A symbolic expression bound to a :class:`Context`."""

    # --- read-only AST introspection ----------------------------------
    @property
    def context(self) -> Context: ...
    @property
    def op_kind(self) -> str: ...
    @property
    def args(self) -> Tuple[Expr, ...]: ...
    @property
    def func(self) -> Any: ...
    @property
    def name(self) -> Optional[str]: ...
    @property
    def p(self) -> Optional[int]: ...
    @property
    def q(self) -> Optional[int]: ...
    @property
    def limit_dir(self) -> Optional[str]: ...
    @property
    def is_Add(self) -> bool: ...
    @property
    def is_Mul(self) -> bool: ...
    @property
    def is_Pow(self) -> bool: ...
    @property
    def is_Symbol(self) -> bool: ...
    @property
    def is_Integer(self) -> bool: ...
    @property
    def is_Rational(self) -> bool: ...
    @property
    def is_Float(self) -> bool: ...
    @property
    def is_Number(self) -> bool: ...
    @property
    def is_number(self) -> bool: ...
    @property
    def is_Function(self) -> bool: ...
    @property
    def is_Atom(self) -> bool: ...
    @property
    def is_Constant(self) -> bool: ...
    @property
    def is_Relational(self) -> bool: ...
    @property
    def is_Equality(self) -> bool: ...
    @property
    def is_Integral(self) -> bool: ...
    @property
    def is_Limit(self) -> bool: ...
    @property
    def is_Sum(self) -> bool: ...
    @property
    def is_Product(self) -> bool: ...
    @property
    def is_Order(self) -> bool: ...
    @property
    def is_Parallel(self) -> bool: ...
    @property
    def is_Zero(self) -> bool: ...
    @property
    def is_zero(self) -> Optional[bool]: ...
    @property
    def is_finite(self) -> Optional[bool]: ...
    @property
    def is_real(self) -> Optional[bool]: ...
    @property
    def is_positive(self) -> Optional[bool]: ...
    @property
    def _dps(self) -> int: ...
    @property
    def _prec(self) -> int: ...
    def has(self, *patterns: Any) -> bool: ...
    def xreplace(self, mapping: Mapping[Expr, Expr]) -> Expr: ...
    def count_ops(self) -> int: ...
    def as_numer_denom(self) -> Tuple[Expr, Expr]: ...
    def as_numer_denom_flat(self) -> Tuple[Expr, Expr]: ...
    @property
    def lhs(self) -> Expr: ...
    @property
    def rhs(self) -> Expr: ...
    @property
    def rel_op(self) -> Optional[str]: ...
    def doit(self) -> Expr: ...
    def to_sympy_str(self) -> str: ...
    def to_sympy_latex(self) -> str: ...
    def as_rational(self) -> Optional[Tuple[str, str]]: ...
    def as_int_str(self) -> str: ...
    def as_rat_strs(self) -> Tuple[str, str]: ...
    def as_float(self) -> float: ...
    def sym_name(self) -> str: ...
    def fun_name(self) -> str: ...
    def const_name(self) -> str: ...
    def evalf(
        self, subs: Optional[Mapping[Union[Expr, str], NumberLike]] = ...
    ) -> Union[float, complex, Expr]: ...
    def to_sympy(self, expand_parallel: bool = ...) -> Any: ...
    # --- operators -----------------------------------------------------
    def __add__(self, other: NumberLike) -> Expr: ...
    def __radd__(self, other: NumberLike) -> Expr: ...
    def __sub__(self, other: NumberLike) -> Expr: ...
    def __rsub__(self, other: NumberLike) -> Expr: ...
    def __mul__(self, other: NumberLike) -> Expr: ...
    def __rmul__(self, other: NumberLike) -> Expr: ...
    def __truediv__(self, other: NumberLike) -> Expr: ...
    def __rtruediv__(self, other: NumberLike) -> Expr: ...
    def __pow__(self, other: NumberLike, modulo: Any = ...) -> Expr: ...
    def __rpow__(self, other: NumberLike, modulo: Any = ...) -> Expr: ...
    def __neg__(self) -> Expr: ...
    def __pos__(self) -> Expr: ...
    def __abs__(self) -> Expr: ...
    def __float__(self) -> float: ...
    def __complex__(self) -> complex: ...
    def __int__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def __str__(self) -> str: ...
    def __repr__(self) -> str: ...
    def _repr_latex_(self) -> str: ...
    # --- formatting ----------------------------------------------------
    def to_infix(self, *, circuit: bool = ..., canonical: bool = ...) -> str: ...
    def to_latex(self, *, canonical: bool = ...) -> str: ...
    @property
    def free_symbols(self) -> set[Expr]: ...
    def parallel(self, *others: NumberLike) -> Expr: ...
    # --- simplification ------------------------------------------------
    def simplify(self) -> Expr: ...
    def simplify_fast(self) -> Expr: ...
    def expand(self) -> Expr: ...
    def cancel(self) -> Expr: ...
    def cancel_with_status(self) -> Tuple[Expr, str]: ...
    def cancel_exact(self) -> Expr: ...
    def rat_normal(self) -> Expr: ...
    def is_zero_symbolic(self) -> bool: ...
    @staticmethod
    def root_of(poly: Expr, var: Expr, index: int) -> Expr: ...
    def root_of_parts(self) -> Optional[Tuple[Expr, Expr, int]]: ...
    def root_approx(self, dps: int) -> Expr: ...
    def poly_coeffs(self, var: Union[Expr, str]) -> List[Expr]: ...
    def roots_with_multiplicity(
        self, var: Union[Expr, str]
    ) -> List[Tuple[Expr, int]]: ...
    def factor_list(self) -> Tuple[Expr, List[Tuple[Expr, int]]]: ...
    def series_terms(
        self,
        var: Union[Expr, str],
        x0: Optional[NumberLike] = ...,
        degree: int = ...,
    ) -> Expr: ...
    def factor(self) -> Expr: ...
    def together(self) -> Expr: ...
    def trigsimp(self) -> Expr: ...
    def fu(self) -> Expr: ...
    def radsimp(self) -> Expr: ...
    def sqrtdenest(self) -> Expr: ...
    def refine(self) -> Expr: ...
    def apart(self, var: Union[Expr, str]) -> Expr: ...
    def collect(self, var: Union[Expr, str]) -> Expr: ...
    def powsimp(self, force: bool = ...) -> Expr: ...
    def powdenest(self, force: bool = ...) -> Expr: ...
    def logcombine(self, force: bool = ...) -> Expr: ...
    def expand_log(self, force: bool = ...) -> Expr: ...
    def expand_trig(self) -> Expr: ...
    def nsimplify(self, tol: float = ...) -> Expr: ...
    def subs(self, *args: Any, **kwargs: Any) -> Expr: ...
    # --- circuits ------------------------------------------------------
    def fold_parallel(self) -> Expr: ...
    def expand_parallel(self, cancel: bool = ...) -> Expr: ...
    # --- calculus ------------------------------------------------------
    def diff(self, var: Union[Expr, str], order: int = ...) -> Expr: ...
    def series(
        self, var: Union[Expr, str], x0: Optional[NumberLike] = ..., order: int = ...
    ) -> Expr: ...
    def limit(
        self, var: Union[Expr, str], x0: NumberLike, dir: str = ...
    ) -> Expr: ...
    def integrate(
        self,
        var: Union[Expr, str],
        lo: Optional[NumberLike] = ...,
        hi: Optional[NumberLike] = ...,
    ) -> Expr: ...
    def summation(
        self, var: Union[Expr, str], lo: NumberLike, hi: NumberLike
    ) -> Expr: ...
    def solve(self, var: Union[Expr, str]) -> Tuple[Expr, ...]: ...

class Context(ContextManager["Context"]):
    """An isolated expression universe."""

    def __init__(self, shards: Optional[int] = ...) -> None: ...
    def __enter__(self) -> Context: ...
    def __exit__(self, *exc: Any) -> bool: ...
    def symbols(self, names: str) -> Union[Expr, Tuple[Expr, ...]]: ...
    def symbol(self, name: str, **assumptions: bool) -> Expr: ...
    def fresh_symbol(self, prefix: str) -> Expr: ...
    def solve_parametric(
        self, eqs: Iterable[Any], vars: Iterable[Any]
    ) -> List[List[Tuple[Expr, Expr]]]: ...
    def solve_parametric_guarded(
        self, eqs: Iterable[Any], vars: Iterable[Any]
    ) -> List[Tuple[dict[Expr, Expr], list[Expr]]]: ...
    def compile_batch(
        self,
        exprs: Iterable[Expr],
        vars: Optional[Iterable[Expr]] = ...,
        params: Optional[Iterable[Expr]] = ...,
    ) -> list[CompiledProgram]: ...
    def parse(
        self, text: str, *, circuit: bool = ..., implicit_mul: bool = ...
    ) -> Expr: ...
    def parse_latex(
        self, text: str, *, split_multichar_vars: bool = ...
    ) -> Expr: ...
    def import_expr(self, expr: Expr) -> Expr: ...
    def assuming(self, **assumptions: bool) -> ContextManager[None]: ...
    def stats(self) -> dict[str, int]: ...

class AssumptionGuard(ContextManager["AssumptionGuard"]):
    def __enter__(self) -> AssumptionGuard: ...
    def __exit__(self, *exc: Any) -> bool: ...

class CompiledProgram:
    """A fused multi-output numerical program."""

    @property
    def num_outputs(self) -> int: ...
    @property
    def num_vars(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def has_params(self) -> bool: ...
    @property
    def num_instructions(self) -> int: ...
    def emit_wgsl(self, precision: str = ...) -> str: ...
    # --- zero-copy -----------------------------------------------------
    def eval_into(
        self,
        vars: Optional[Sequence[npt.NDArray[np.float64]]],
        out: npt.NDArray[np.float64],
        params: Optional[Sequence[float]] = ...,
    ) -> None: ...
    def eval_complex_into(
        self,
        vars: Optional[Sequence[npt.NDArray[np.complex128]]],
        out: npt.NDArray[np.complex128],
        params: Optional[Sequence[float]] = ...,
    ) -> None: ...
    def eval_complex_soa_into(
        self,
        vars_re: Optional[Sequence[npt.NDArray[np.float64]]],
        vars_im: Optional[Sequence[npt.NDArray[np.float64]]],
        out_re: npt.NDArray[np.float64],
        out_im: npt.NDArray[np.float64],
        params: Optional[Sequence[float]] = ...,
        *,
        params_im: Optional[Sequence[float]] = ...,
    ) -> None: ...
    # --- allocating ----------------------------------------------------
    def eval_real(
        self,
        vars: Optional[Sequence[npt.NDArray[np.float64]]],
        params: Optional[Sequence[float]] = ...,
    ) -> Union[npt.NDArray[np.float64], Tuple[npt.NDArray[np.float64], ...]]: ...
    def eval_complex(
        self,
        vars: Optional[Sequence[npt.NDArray[np.complex128]]],
        params: Optional[Sequence[float]] = ...,
    ) -> Union[
        npt.NDArray[np.complex128], Tuple[npt.NDArray[np.complex128], ...]
    ]: ...
    # --- pinned sweeps -------------------------------------------------
    def sweep_param_grid_into(
        self,
        vars_re: Any,
        vars_im: Any,
        out_re: Any,
        out_im: Any,
        param_grid: Any,
        n_corners: int,
    ) -> None: ...
    def create_real_session(
        self,
        vars: Optional[Sequence[npt.NDArray[np.float64]]],
        out: npt.NDArray[np.float64],
    ) -> SweepSession: ...
    def create_complex_session(
        self,
        vars: Optional[Sequence[npt.NDArray[np.complex128]]],
        out: npt.NDArray[np.complex128],
    ) -> SweepSession: ...
    def create_complex_soa_session(
        self,
        vars_re: Optional[Sequence[npt.NDArray[np.float64]]],
        vars_im: Optional[Sequence[npt.NDArray[np.float64]]],
        out_re: npt.NDArray[np.float64],
        out_im: npt.NDArray[np.float64],
    ) -> SweepSession: ...

class SweepSession(ContextManager["SweepSession"]):
    """Pinned buffers for repeated parameter sweeps."""

    @property
    def num_points(self) -> int: ...
    @property
    def closed(self) -> bool: ...
    def __enter__(self) -> SweepSession: ...
    def __exit__(self, *exc: Any) -> bool: ...
    def run_params(
        self,
        params: Optional[Sequence[float]] = ...,
        *,
        params_im: Optional[Sequence[float]] = ...,
    ) -> None: ...
    def run_param_grid(
        self, param_grid: Any, n_corners: int, n_freq: int
    ) -> None: ...
    def close(self) -> None: ...

class Matrix:
    def __init__(
        self,
        rows: Union[Sequence[Sequence[NumberLike]], int, Sequence[NumberLike]],
        cols: Optional[int] = ...,
        values: Optional[Sequence[NumberLike]] = ...,
    ) -> None: ...
    @staticmethod
    def from_rows(rows: Sequence[Sequence[NumberLike]]) -> Matrix: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...
    @property
    def shape(self) -> Tuple[int, int]: ...
    @property
    def T(self) -> Matrix: ...
    @property
    def H(self) -> Matrix: ...
    def conjugate(self) -> Matrix: ...
    def norm(self) -> Expr: ...
    def nullspace(self) -> list[Matrix]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: Any) -> Any: ...
    def __setitem__(self, index: Any, value: Any) -> None: ...
    def __add__(self, other: Matrix) -> Matrix: ...
    def __sub__(self, other: Matrix) -> Matrix: ...
    def __mul__(self, other: Union[Matrix, NumberLike]) -> Matrix: ...
    def __rmul__(self, other: NumberLike) -> Matrix: ...
    def __matmul__(self, other: Matrix) -> Matrix: ...
    def __neg__(self) -> Matrix: ...
    def __eq__(self, other: object) -> bool: ...
    def __repr__(self) -> str: ...
    def _repr_latex_(self) -> str: ...
    def tolist(self) -> list[list[Expr]]: ...
    def det(self) -> Expr: ...
    def rref(self) -> Tuple[Matrix, list[int]]: ...
    def solve(self, b: Any) -> Tuple[Expr, ...]: ...
    def solve_guarded(
        self, b: Any
    ) -> Optional[Tuple[Matrix, list[Expr]]]: ...
    def solve_branched(
        self,
        b: Any,
        max_depth: int = ...,
        max_branches: int = ...,
        max_pivot_terms: int = ...,
    ) -> list[dict[str, Any]]: ...
    def LUsolve(self, b: Any) -> Matrix: ...
    def gauss_jordan_solve(
        self, b: Any, freevar: bool = ...
    ) -> Any: ...
    def rank(self) -> int: ...
    def row(self, i: int) -> Matrix: ...
    def col(self, j: int) -> Matrix: ...
    def row_join(self, other: Matrix) -> Matrix: ...
    def col_join(self, other: Matrix) -> Matrix: ...
    def transpose(self) -> Matrix: ...
    def copy(self) -> Matrix: ...
    @property
    def is_zero_matrix(self) -> bool: ...
    def xreplace(self, mapping: Mapping[Expr, Expr]) -> Matrix: ...
    def inv(self) -> Matrix: ...
    def charpoly(self, var: Union[Expr, str]) -> Expr: ...
    def eigenvals(self) -> dict[Expr, int]: ...
    def simplify(self) -> Matrix: ...
    def subs(self, *args: Any, **kwargs: Any) -> Matrix: ...
    def applyfunc(self, fn: Any) -> Matrix: ...
    def to_latex(self) -> str: ...

class IntMatrix:
    def __init__(self, rows: Sequence[Sequence[int]]) -> None: ...
    @property
    def rows(self) -> int: ...
    @property
    def cols(self) -> int: ...
    @property
    def shape(self) -> Tuple[int, int]: ...
    def __len__(self) -> int: ...
    def __getitem__(self, index: Tuple[int, int]) -> int: ...
    def __repr__(self) -> str: ...
    def tolist(self) -> list[list[int]]: ...
    def det(self) -> Optional[int]: ...
    def hnf(self) -> Tuple[IntMatrix, IntMatrix]: ...
    def snf(self) -> Tuple[IntMatrix, IntMatrix, IntMatrix]: ...
    def lll(self) -> Tuple[IntMatrix, IntMatrix]: ...

# --- cancellation guard status ---------------------------------------
CANCEL_MAX_OPS: int
CANCEL_MAX_TERMS: int

class CancelStatus:
    Exact: str
    CoprimeScreened: str
    SkippedOpsLimit: str
    SkippedTermsLimit: str

def cancel_with_status(expr: Expr) -> Tuple[Expr, str]: ...
def cancel_exact(expr: Expr) -> Expr: ...

# --- elementary constructors & constants ------------------------------
def Symbol(name: str, **assumptions: bool) -> Expr: ...
def Add(*args: NumberLike) -> Expr: ...
def Mul(*args: NumberLike) -> Expr: ...
def Pow(base: NumberLike, exp: NumberLike) -> Expr: ...
def Eq(lhs: NumberLike, rhs: NumberLike) -> Expr: ...
def custom_fun(name: str, args: Any) -> Expr: ...
def Integral(
    body: NumberLike,
    var: Union[Expr, str],
    lo: Optional[NumberLike] = ...,
    hi: Optional[NumberLike] = ...,
) -> Expr: ...
def Sum(
    body: NumberLike,
    var: Union[Expr, str],
    lo: NumberLike,
    hi: NumberLike,
) -> Expr: ...
def Product(
    body: NumberLike,
    var: Union[Expr, str],
    lo: NumberLike,
    hi: NumberLike,
) -> Expr: ...
def Limit(
    body: NumberLike,
    var: Union[Expr, str],
    point: NumberLike,
    dir: str = ...,
) -> Expr: ...
def Order(arg: NumberLike) -> Expr: ...
def sin(x: NumberLike) -> Expr: ...
def cos(x: NumberLike) -> Expr: ...
def tan(x: NumberLike) -> Expr: ...
def cot(x: NumberLike) -> Expr: ...
def sec(x: NumberLike) -> Expr: ...
def csc(x: NumberLike) -> Expr: ...
def exp(x: NumberLike) -> Expr: ...
def log(x: NumberLike) -> Expr: ...
def ln(x: NumberLike) -> Expr: ...
def sqrt(x: NumberLike) -> Expr: ...
def Abs(x: NumberLike) -> Expr: ...
def abs_(x: NumberLike) -> Expr: ...
def sinh(x: NumberLike) -> Expr: ...
def cosh(x: NumberLike) -> Expr: ...
def tanh(x: NumberLike) -> Expr: ...
def asin(x: NumberLike) -> Expr: ...
def atan(x: NumberLike) -> Expr: ...

# --- module-level helpers ---------------------------------------------
def symbols(names: str) -> Union[Expr, Tuple[Expr, ...]]: ...
def parse(
    text: str, *, circuit: bool = ..., implicit_mul: bool = ...
) -> Expr: ...
def parse_latex(text: str, *, split_multichar_vars: bool = ...) -> Expr: ...
def default_context() -> Context: ...
def parallel(*args: NumberLike) -> Expr: ...
def Float(x: float) -> Expr: ...
def Rational(numerator: int, denominator: int) -> Expr: ...
def Integer(value: int) -> Expr: ...
def simplify_batch(exprs: Sequence[Expr]) -> Tuple[Expr, ...]: ...
def groebner(
    polys: Sequence[Expr],
    vars: Optional[Sequence[Union[Expr, str]]] = ...,
    order: str = ...,
    mod_p: Optional[int] = ...,
) -> Tuple[Expr, ...]: ...
def solve_system(
    polys: Sequence[Expr],
    vars: Optional[Sequence[Union[Expr, str]]] = ...,
) -> Tuple[Tuple[Expr, ...], ...]: ...
def sag_simplify(
    expr: Expr,
    freq_var: Expr,
    params: Sequence[Expr],
    nominal: Sequence[float],
    omegas: Any,
    max_mag_err_db: float = ...,
    max_phase_err_deg: float = ...,
    extra_corners: Optional[Sequence[Sequence[float]]] = ...,
    fold_parallel: bool = ...,
    cancel_common: bool = ...,
) -> Tuple[Expr, dict]: ...
def asymptotic_dominant(
    expr: Expr,
    weights: Union[Mapping[Expr, int], Sequence[Tuple[Expr, int]]],
    order_keep: int = ...,
    fold_parallel: bool = ...,
) -> Expr: ...
def compile(
    outputs: Union[Expr, Sequence[Expr]],
    vars: Optional[Sequence[Union[Expr, str]]] = ...,
    params: Optional[Sequence[Union[Expr, str]]] = ...,
) -> CompiledProgram: ...

# --- lazy SymPy bridge & comparators ----------------------------------
def to_sympy(obj: Any, expand_parallel: bool = ...) -> Any: ...
def from_sympy(obj: Any, ctx: Optional[Context] = ...) -> Any: ...

class VerifyResult:
    equivalent: bool
    method: str
    max_rel_err: float
    def __bool__(self) -> bool: ...
    def __str__(self) -> str: ...

class BenchResult:
    name: str
    zym_ms: float
    sympy_ms: float
    speedup: float
    verified: bool
    verify_method: str
    def __str__(self) -> str: ...

def verify_with_sympy(
    zym_expr: Any,
    sympy_expr: Any,
    *,
    n_samples: int = ...,
    rtol: float = ...,
    atol: float = ...,
) -> VerifyResult: ...
def bench_vs_sympy(
    fn: Any,
    *,
    name: Optional[str] = ...,
    repeats: int = ...,
    verify: bool = ...,
) -> BenchResult: ...

class Netlist:
    """Compact integer-node netlist builder."""

    def __init__(self, ctx: Optional[Context] = ...) -> None: ...
    def node(self, name: str) -> int: ...
    def add_node(self) -> int: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_branches(self) -> int: ...
    @property
    def num_unknowns(self) -> int: ...
    @property
    def num_elements(self) -> int: ...
    def add_resistor(self, p: int, n: int, val: Any) -> int: ...
    def add_conductance(self, p: int, n: int, val: Any) -> int: ...
    def add_capacitor(self, p: int, n: int, val: Any) -> int: ...
    def add_inductor(self, p: int, n: int, val: Any) -> int: ...
    def add_vccs(self, out_p: int, out_n: int, ctrl_p: int, ctrl_n: int, val: Any) -> int: ...
    def add_vcvs(self, out_p: int, out_n: int, ctrl_p: int, ctrl_n: int, val: Any) -> int: ...
    def add_cccs(self, out_p: int, out_n: int, sense_element: int, gain: Any) -> int: ...
    def add_ccvs(self, out_p: int, out_n: int, sense_element: int, rm: Any) -> int: ...
    def add_opamp(self, in_p: int, in_n: int, out: int) -> int: ...
    def add_vsrc(self, p: int, n: int, val: Any) -> int: ...
    def add_isrc(self, p: int, n: int, val: Any) -> int: ...
    def apply_values(self, values: Sequence[float]) -> None: ...
    def solve_symbolic(
        self, freq: Expr, *, resistor_mode: Optional[str] = ...
    ) -> list[Expr]: ...
    def solve_symbolic_guarded(
        self,
        out_p: int,
        out_n: int,
        freq: Expr,
        *,
        excitation: Optional[Expr] = ...,
        resistor_mode: Optional[str] = ...,
    ) -> Optional[tuple[Expr, list[Expr]]]: ...
    def solve_semi_symbolic(
        self, out_p: int, out_n: int
    ) -> tuple[list[int], list[int], dict]: ...
    def compile_ac_plan(
        self,
        out_p: int,
        out_n: int,
        *,
        excitation: Optional[int] = ...,
        gmin: float = ...,
    ) -> SparseAcPlan: ...

    def add_mutual_inductance(
        self, ind_a: int, ind_b: int, coupling: Any
    ) -> int: ...

class SparseAcPlan:
    @property
    def unknowns(self) -> int: ...
    @property
    def slots(self) -> int: ...
    @property
    def fill(self) -> int: ...
    @property
    def value_count(self) -> int: ...
    def solve_omega(self, omega: float) -> tuple[float, float]: ...
    def sweep(self, omegas: Any) -> list[complex]: ...
    def sweep_into(self, omegas: Any, out_re: Any, out_im: Any) -> None: ...
    def sweep_corners(
        self, corners: Any, n_corners: int, omegas: Any
    ) -> list[complex]: ...
    def sweep_corners_into(
        self, corners: Any, n_corners: int, omegas: Any, out_re: Any, out_im: Any
    ) -> None: ...
    def sweep_sensitivities(
        self, omegas: Any, elem_indices: Optional[Any] = ...
    ) -> tuple[list[complex], list[complex]]: ...
    def sweep_sensitivities_into(
        self,
        omegas: Any,
        out_re: Any,
        out_im: Any,
        sens_re: Any,
        sens_im: Any,
        elem_indices: Optional[Any] = ...,
    ) -> None: ...



class NonlinearNetlist:
    """Symbolic nonlinear DC netlist: linear AC elements plus nonlinear devices."""

    def __init__(self, ctx: Optional[Context] = ...) -> None: ...
    def node(self, name: str) -> int: ...
    def add_node(self) -> int: ...
    def add_param(self, name: str) -> str: ...
    @staticmethod
    def port_symbol_name(j: int) -> str: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_branches(self) -> int: ...
    @property
    def num_unknowns(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def num_nonlinear(self) -> int: ...
    @property
    def num_charges(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    def add_resistor(self, p: int, n: int, val: Any) -> int: ...
    def add_conductance(self, p: int, n: int, val: Any) -> int: ...
    def add_capacitor(self, p: int, n: int, val: Any) -> int: ...
    def add_inductor(self, p: int, n: int, val: Any) -> int: ...
    def add_vsrc(self, p: int, n: int, val: Any) -> int: ...
    def add_isrc(self, p: int, n: int, val: Any) -> int: ...
    def add_vccs(
        self, out_p: int, out_n: int, ctrl_p: int, ctrl_n: int, val: Any
    ) -> int: ...
    def add_vcvs(
        self, out_p: int, out_n: int, ctrl_p: int, ctrl_n: int, val: Any
    ) -> int: ...
    def add_diode(self, p: int, n: int, is_expr: Any, nvt_expr: Any) -> int: ...
    def add_mosfet_smooth(
        self,
        d: int,
        g: int,
        s: int,
        beta: Any,
        vth: Any,
        lambda_expr: Any,
        v_smooth: float = ...,
    ) -> int: ...
    def add_pmos_smooth(
        self,
        d: int,
        g: int,
        s: int,
        beta: Any,
        vth: Any,
        lambda_expr: Any,
        v_smooth: float = ...,
    ) -> int: ...
    def add_ekv_mos(
        self,
        d: int,
        g: int,
        s: int,
        b: int,
        w: Any = ...,
        l: Any = ...,
        kp: Any = ...,
        vto: Any = ...,
        *,
        n: Any = ...,
        lambda_expr: Any = ...,
        ut: Any = ...,
        gamma: Any = ...,
        phi: Any = ...,
        dvt: Any = ...,
        dbeta: Any = ...,
        cox: Any = ...,
        cgso: Any = ...,
        cgdo: Any = ...,
        cgbo: Any = ...,
        cbd: Any = ...,
        cbs: Any = ...,
        pb: Any = ...,
        mj: Any = ...,
        fc: Any = ...,
        kf: Any = ...,
        af: Any = ...,
        ef: float = ...,
        dibl: Any = ...,
        theta: Any = ...,
        lambda_clm: Any = ...,
        v_clm: Any = ...,
        ntnoi: Any = ...,
        n0: Any = ...,
        ucrit: Any = ...,
        dl: Any = ...,
        dlc: Any = ...,
        pmos: bool = ...,
        name: str | None = ...,
    ) -> int:
        """Adds a four-terminal C-infinity smooth EKV MOSFET (SPICE LEVEL=44).

        Every parameter accepts a float, a per-corner parameter name or a
        ``ZymExpr``, so geometry, process, PVT and Pelgrom mismatch offsets are
        all differentiable.

        ``dibl`` (V/V), ``theta`` (1/V), ``lambda_clm``, ``v_clm`` (V) and
        ``ntnoi`` are the optional C12d smooth short-channel extensions, and
        ``n0`` (baseline subthreshold slope), ``ucrit`` (critical lateral
        field, V/m), ``dl`` / ``dlc`` (DC / capacitance channel-length
        reductions, m) are the C12f core EKV 2.6/3.0 terms. Their defaults
        (0, 0, 0, 0.5, 1, 1, 0, 0, 0) are compile-time bypassed, so a card
        without short-channel data runs exactly the pre-existing model.
        """
        ...

    @property
    def mos_device_names(self) -> list[str]: ...
    def set_mos_name(self, device: int, name: str) -> None: ...
    def add_bjt_ebers_moll(
        self,
        c: int,
        b: int,
        e: int,
        is_expr: Any,
        bf_expr: Any,
        br_expr: Any,
        vt_expr: Any,
    ) -> int: ...
    def add_nonlinear_current(
        self, out_p: int, out_n: int, ctrl_ports: Any, expr: Expr
    ) -> int: ...
    def add_nonlinear_charge(
        self, out_p: int, out_n: int, ctrl_ports: Any, expr: Expr
    ) -> int: ...
    def add_junction_cap(
        self,
        p: int,
        n: int,
        cjo: Any,
        vj: Any,
        m: Any,
        fc: Any = ...,
    ) -> int: ...
    def add_diode_with_cap(
        self,
        p: int,
        n: int,
        is_expr: Any,
        nvt_expr: Any,
        cjo: Any,
        vj: Any,
        m: Any,
        fc: Any = ...,
        tt: Any = ...,
    ) -> tuple[int, int]: ...
    def add_gate_charge(
        self, g: int, s: int, d: int, cox: Any, vfb: Any
    ) -> int: ...
    def add_vsrc_waveform(self, p: int, n: int, waveform: Any) -> int: ...
    def add_isrc_waveform(self, p: int, n: int, waveform: Any) -> int: ...
    def add_vsrc_pulse(
        self,
        p: int,
        n: int,
        v1: float,
        v2: float,
        delay: float = ...,
        rise: float = ...,
        fall: float = ...,
        width: float = ...,
        period: float = ...,
    ) -> int: ...
    def add_vsrc_sine(
        self,
        p: int,
        n: int,
        offset: float,
        amp: float,
        freq: float,
        delay: float = ...,
        damping: float = ...,
        phase: float = ...,
    ) -> int: ...
    def add_vsrc_sine_expr(
        self, p: int, n: int, v_offset: Any, v_amp: Any, freq: float
    ) -> int: ...
    def add_isrc_sine_expr(
        self, p: int, n: int, i_offset: Any, i_amp: Any, freq: float
    ) -> int: ...
    def compile_dc_plan(self) -> NonlinearDcPlan: ...
    def compile_dc_ac_adjoint_plan(
        self, probes: list[int]
    ) -> CoupledDcAcAdjointPlan: ...
    def compile_dc_ac_adjoint_plan_with_excitation(
        self, probes: list[int], excitation: Optional[int] = ...
    ) -> CoupledDcAcAdjointPlan: ...
    def compile_hb_plan(
        self,
        f0: float,
        harmonics: int,
        n_samples: Optional[int] = ...,
        linear_solver: str = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> HarmonicBalancePlan: ...
    def compile_two_tone_hb_plan(
        self,
        f1: float,
        f2: float,
        truncation: str = ...,
        order: int = ...,
        h1: Optional[int] = ...,
        h2: Optional[int] = ...,
        tone_sources: Optional[Sequence[tuple[Any, ...]]] = ...,
        n_samples_1: Optional[int] = ...,
        n_samples_2: Optional[int] = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_restart: int = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> TwoToneHbPlan: ...
    def compile_shooting_pss_plan(
        self,
        period: float,
        steps_per_period: int = ...,
        min_edge_steps: int = ...,
        extra_breakpoints: Optional[list[float]] = ...,
        method: str = ...,
        rannacher_steps: int = ...,
        pre_shoot_cycles: int = ...,
        max_shooting_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        step_max_newton_iters: int = ...,
        step_abs_tol_i: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        linear_solver: str = ...,
        gmres_restart: int = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> ShootingPssPlan: ...
    def compile_hb_pac_plan(
        self,
        f0: float,
        harmonics: int,
        probes: list[int],
        input_source: Optional[int] = ...,
        input_sideband: int = ...,
        n_samples: Optional[int] = ...,
        linear_solver: str = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> HbPacPlan: ...
    def compile_autonomous_hb_plan(
        self,
        f0_hint: float,
        harmonics: int,
        phase_unknown: Optional[int] = ...,
        t_stop: Optional[float] = ...,
        n_steps: int = ...,
        kick_node: Optional[int] = ...,
        kick_v: float = ...,
        f0_guess: Optional[float] = ...,
        x_init: Optional[list[float]] = ...,
        max_iters: int = ...,
        abs_tol_i: float = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        min_amplitude: float = ...,
    ) -> AutonomousHbPlan: ...
    def compile_hb_pnoise_plan(
        self,
        f0: float,
        harmonics: int,
        out_p: int,
        out_n: int = ...,
        output_sideband: int = ...,
        input_source: Optional[int] = ...,
        input_sideband: int = ...,
        image_sideband: Optional[int] = ...,
        r_source: Optional[float] = ...,
        r_source_element: Optional[int] = ...,
        temp_k: float = ...,
        f_floor: float = ...,
        n_samples: Optional[int] = ...,
        linear_solver: str = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> HbPnoisePlan: ...
    def compile_autonomous_pnoise_plan(
        self,
        f0_hint: float,
        harmonics: int,
        phase_unknown: Optional[int] = ...,
        t_stop: Optional[float] = ...,
        n_steps: int = ...,
        kick_node: Optional[int] = ...,
        kick_v: float = ...,
        f0_guess: Optional[float] = ...,
        x_init: Optional[list[float]] = ...,
        max_iters: int = ...,
        abs_tol_i: float = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        min_amplitude: float = ...,
        temp_k: float = ...,
        f_floor: float = ...,
        supply_sources: Optional[list[int]] = ...,
    ) -> AutonomousPnoisePlan: ...
    def compile_transient_plan(
        self,
        method: str = ...,
        ic: str = ...,
        ic_values: Any = ...,
        max_newton_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        lte_rel_tol: float = ...,
        lte_abs_tol: float = ...,
        h_init: float = ...,
        h_min: float = ...,
        h_max: float = ...,
        max_steps: int = ...,
    ) -> NonlinearTransientPlan: ...

    def add_mutual_inductance(
        self, ind_a: int, ind_b: int, coupling: Any
    ) -> int: ...
    def add_smooth_switch(
        self,
        out_p: int,
        out_n: int,
        ctrl_p: int,
        ctrl_n: int,
        ron: Any,
        roff: Any,
        vth: Any,
        v_width: Any,
    ) -> int: ...
    def add_noise_source(
        self,
        out_p: int,
        out_n: int,
        ports: list[tuple[int, int]],
        white_psd: Expr,
        flicker_coeff: Expr,
        ef: float,
        name: str,
    ) -> int: ...
    def compile_noise_plan(
        self,
        out_p: int,
        out_n: int,
        *,
        input_source: Optional[int] = ...,
        temp_k: float = ...,
    ) -> NoisePlan: ...

class SpiceCircuit:
    """A parsed SPICE `.cir` deck.

    ``parse_spice(...).netlist`` moves the flattened netlist out once; the
    remaining metadata (title, analyses, defaults, initial conditions) stays
    available on the circuit.
    """

    @property
    def title(self) -> str: ...
    @property
    def netlist(self) -> NonlinearNetlist: ...
    @property
    def num_nodes(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def mos_device_names(self) -> list[str]: ...
    def param_defaults(self) -> list[tuple[str, float]]: ...
    def param_default(self, name: str) -> Optional[float]: ...
    def initial_conditions(self) -> list[tuple[int, float]]: ...
    def node_id(self, name: str) -> int: ...
    def node_names(self) -> list[str]: ...
    def analyses(self) -> list[Any]: ...
    def compile_dc_plan(self) -> NonlinearDcPlan: ...
    def compile_dc_ac_adjoint_plan(
        self, probes: list[int]
    ) -> CoupledDcAcAdjointPlan: ...
    def compile_dc_ac_adjoint_plan_with_excitation(
        self, probes: list[int], excitation: Optional[int] = ...
    ) -> CoupledDcAcAdjointPlan: ...
    def compile_hb_plan(
        self,
        f0: Optional[float] = ...,
        harmonics: Optional[int] = ...,
        n_samples: Optional[int] = ...,
        linear_solver: str = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> HarmonicBalancePlan: ...
    def compile_two_tone_hb_plan(
        self,
        f1: Optional[float] = ...,
        f2: Optional[float] = ...,
        truncation: Optional[str] = ...,
        order: Optional[int] = ...,
        h1: Optional[int] = ...,
        h2: Optional[int] = ...,
        tone_sources: Optional[Sequence[tuple[Any, ...]]] = ...,
        n_samples_1: Optional[int] = ...,
        n_samples_2: Optional[int] = ...,
        max_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        abs_tol_i: float = ...,
        max_step_v: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        enable_continuation: bool = ...,
        gmres_restart: int = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> TwoToneHbPlan: ...
    def compile_shooting_pss_plan(
        self,
        period: Optional[float] = ...,
        steps_per_period: Optional[int] = ...,
        min_edge_steps: int = ...,
        extra_breakpoints: Optional[list[float]] = ...,
        method: str = ...,
        rannacher_steps: int = ...,
        pre_shoot_cycles: int = ...,
        max_shooting_iters: int = ...,
        abs_tol_v: float = ...,
        rel_tol_v: float = ...,
        step_max_newton_iters: int = ...,
        step_abs_tol_i: float = ...,
        gmin: float = ...,
        dc_warm_start: bool = ...,
        linear_solver: str = ...,
        gmres_restart: int = ...,
        gmres_tol: float = ...,
        gmres_max_iters: int = ...,
        mode: str = ...,
    ) -> ShootingPssPlan: ...
    def compile_transient_plan(
        self, method: str = ..., ic: str = ..., max_newton_iters: int = ...
    ) -> NonlinearTransientPlan: ...
    def compile_hb_pac_plan(
        self,
        probes: list[int],
        f0: Optional[float] = ...,
        harmonics: Optional[int] = ...,
        input_source: Optional[int] = ...,
        input_sideband: Optional[int] = ...,
        linear_solver: str = ...,
        mode: str = ...,
    ) -> HbPacPlan: ...
    def compile_autonomous_hb_plan(
        self,
        f0_hint: Optional[float] = ...,
        harmonics: Optional[int] = ...,
        phase_unknown: Optional[int] = ...,
        t_stop: Optional[float] = ...,
        n_steps: int = ...,
        kick_node: Optional[int] = ...,
        kick_v: float = ...,
    ) -> AutonomousHbPlan: ...
    def pnoise_frequencies(self) -> Optional[list[float]]: ...
    def compile_hb_pnoise_plan(
        self,
        out_p: Optional[int] = ...,
        out_n: Optional[int] = ...,
        f0: Optional[float] = ...,
        harmonics: Optional[int] = ...,
        output_sideband: Optional[int] = ...,
        input_source: Optional[int] = ...,
        input_sideband: Optional[int] = ...,
        image_sideband: Optional[int] = ...,
        r_source: Optional[float] = ...,
        r_source_element: Optional[int] = ...,
        temp_k: float = ...,
        f_floor: float = ...,
        linear_solver: str = ...,
        mode: str = ...,
    ) -> HbPnoisePlan: ...
    def compile_autonomous_pnoise_plan(
        self,
        f0_hint: Optional[float] = ...,
        harmonics: Optional[int] = ...,
        phase_unknown: Optional[int] = ...,
        t_stop: Optional[float] = ...,
        n_steps: int = ...,
        kick_node: Optional[int] = ...,
        kick_v: float = ...,
        temp_k: float = ...,
        f_floor: float = ...,
        supply_sources: Optional[list[int]] = ...,
    ) -> AutonomousPnoisePlan: ...

def parse_spice(
    text: str,
    symbolic_params: Optional[list[str]] = ...,
    temp_k: float = ...,
) -> SpiceCircuit:
    """Parse and flatten a SPICE `.cir` deck."""
    ...

    def compile_noise_plan(self) -> NoisePlan: ...
    def noise_frequencies(self) -> Optional[list[float]]: ...

class NonlinearDcPlan:
    """Compiled nonlinear DC / PVT Newton plan."""

    @property
    def unknowns(self) -> int: ...
    @property
    def slots(self) -> int: ...
    @property
    def fill(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def num_outputs(self) -> int: ...
    @property
    def num_devices(self) -> int: ...
    def compile_dc_ac_adjoint_plan_with_excitation(
        self, netlist: NonlinearNetlist, probes: list[int], excitation: Optional[int] = ...
    ) -> CoupledDcAcAdjointPlan: ...
    def solve_single(
        self,
        params: Any = ...,
        mode: str = ...,
        gmin: float = ...,
        init: Any = ...,
    ) -> Any:
        """Solve one operating point.

        ``init`` is an optional warm start of ``unknowns()`` voltages; the
        continuation fallback is unchanged. ``None`` (the default) reproduces
        the previous behaviour exactly.
        """
        ...

    def solve_single_checked(
        self,
        params: Any = ...,
        tol: float | None = ...,
        gmin: float | None = ...,
        init: Any = ...,
        mode: str = ...,
    ) -> tuple[Any, bool, int, float]:
        """Solve one operating point and report convergence.

        Returns ``(solution, converged, iterations, residual)``. Check
        ``converged`` before taking any gradient: an unconverged Newton iterate
        still produces plausible voltages, but every derivative at it is wrong.
        """
        ...
    @property
    def num_mos_devices(self) -> int: ...
    def extract_mos_op(self, dc_solution: Any, params: Any) -> list[dict]:
        """Exact compiled small-signal operating point of every MOSFET.

        Each dict carries ``name, kind, polarity, id, vgs, vds, vsb, gm, gds,
        ro, gmb, gm_over_id, cgs, cgd, cgb, cds, cdg, cdd, inversion_coeff,
        region, vdsat`` from Zym's analytical derivatives. The six
        capacitances are the gate and drain rows of the Ward-Dutton matrix
        (``cdb`` follows from charge conservation), so the hybrid-pi model
        built from the dictionary reproduces the compiled AC linearization.
        """
        ...

    def mos_op_dict(self, dc_solution: Any, params: Any) -> dict[str, float]:
        """``{"M1_gm": ..., "M1_ro": ...}`` map for the symbolic MNA / SAG path."""
        ...

    def mos_op_flat(self, dc_solution: Any, params: Any) -> Any: ...
    def mos_op_names(self) -> list[str]: ...
    def solve_batch_into(
        self,
        corners: Any,
        n_cases: int,
        out: Any,
        mode: str = ...,
        init: Any = ...,
    ) -> int: ...
    def solve_batch(
        self, corners: Any, n_cases: int, mode: str = ...
    ) -> dict: ...
    def solve_dc_sweep_into(
        self,
        param_index: int,
        sweep_values: Any,
        base_params: Any,
        out: Any,
        mode: str = ...,
        gmin: float = ...,
    ) -> int: ...
    def solve_batch_vjp_into(
        self,
        corners: Any,
        probe_nodes: Any,
        d_loss_d_probes: Any,
        out_probes: Any,
        out_param_grads: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_batch_vjp(
        self,
        corners: Any,
        probe_nodes: Any,
        d_loss_d_probes: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_batch_sensitivities_into(
        self,
        corners: Any,
        probe_nodes: Any,
        out_probes: Any,
        out_sensitivities: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_batch_sensitivities(
        self,
        corners: Any,
        probe_nodes: Any,
        mode: str = ...,
    ) -> dict: ...
    def linearize_ac_plan(
        self,
        dc_solution: Any,
        params: Any,
        out_p: int,
        out_n: int,
        excitation: Optional[int] = ...,
        gmin: float = ...,
    ) -> SparseAcPlan: ...


class NonlinearTransientPlan:
    """Compiled nonlinear transient (BDF-1 / Trapezoidal / BDF-2) plan."""

    @property
    def unknowns(self) -> int: ...
    @property
    def slots(self) -> int: ...
    @property
    def fill(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def num_capacitors(self) -> int: ...
    @property
    def num_inductors(self) -> int: ...
    @property
    def num_waveforms(self) -> int: ...
    def solve_fixed_step_into(
        self,
        corners: Any,
        t_stop: float,
        n_steps: int,
        probe_nodes: Any,
        out: Any,
        n_corners: Optional[int] = ...,
        scales: Any = ...,
        mode: str = ...,
    ) -> dict: ...
    def solve_fixed_step(
        self,
        corners: Any,
        t_stop: float,
        n_steps: int,
        probe_nodes: Any,
        n_corners: Optional[int] = ...,
        scales: Any = ...,
        mode: str = ...,
    ) -> dict: ...
    def solve_fixed_step_vjp_into(
        self,
        corners: Any,
        t_stop: float,
        n_steps: int,
        probe_nodes: Any,
        d_loss_d_probes: Any,
        out_probes: Any,
        out_param_grads: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_fixed_step_mse_vjp_into(
        self,
        corners: Any,
        t_stop: float,
        n_steps: int,
        probe_nodes: Any,
        target: Any,
        out_loss: Any,
        out_probes: Any,
        out_param_grads: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_fixed_step_vjp(
        self,
        corners: Any,
        t_stop: float,
        n_steps: int,
        probe_nodes: Any,
        d_loss_d_probes: Any,
        mode: str = ...,
    ) -> dict: ...
    def solve_adaptive(
        self,
        params: Any,
        t_stop: float,
        probe_nodes: Any,
        scale: Optional[tuple[float, float, float]] = ...,
    ) -> dict: ...
    def solve_adaptive_corners_into(
        self,
        corners: Any,
        out_times: Any,
        probe_nodes: Any,
        out: Any,
        n_corners: Optional[int] = ...,
        scales: Any = ...,
        mode: str = ...,
    ) -> dict: ...


class CoupledDcAcAdjointPlan:
    """Compiled O(1) coupled DC→AC total-derivative adjoint plan."""

    @property
    def num_nodes(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def num_stamps(self) -> int: ...
    def param_names(self) -> list[str]: ...
    def probe_nodes(self) -> list[int]: ...
    def solve_vjp_into(
        self,
        corners: Any,
        n_corners: int,
        omegas: Any,
        ac_cotangents_re: Any,
        ac_cotangents_im: Any,
        dc_cotangents: Optional[Any],
        out_dc: Any,
        out_ac_re: Any,
        out_ac_im: Any,
        out_param_grads: Any,
        gmin: float = ...,
    ) -> dict: ...
    def solve_bode_mse_vjp_into(
        self,
        corners: Any,
        n_corners: int,
        omegas: Any,
        kind: str,
        targets_re: Any,
        targets_im: Optional[Any],
        weights: Optional[Any],
        out_losses: Any,
        out_dc: Any,
        out_ac_re: Any,
        out_ac_im: Any,
        out_param_grads: Any,
        gmin: float = ...,
    ) -> dict: ...
    def solve_sensitivities_into(
        self,
        corners: Any,
        n_corners: int,
        omegas: Any,
        out_dc: Any,
        out_ac_re: Any,
        out_ac_im: Any,
        out_sens_re: Any,
        out_sens_im: Any,
        out_mag_sens: Optional[Any],
        gmin: float = ...,
    ) -> dict: ...
    def solve_vjp(
        self,
        corners: list[float],
        n_corners: int,
        omegas: list[float],
        ac_cotangents_re: list[float],
        ac_cotangents_im: list[float],
        dc_cotangents: Optional[list[float]] = ...,
        gmin: float = ...,
    ) -> dict: ...
    def solve_bode_mse_vjp(
        self,
        corners: list[float],
        n_corners: int,
        omegas: list[float],
        kind: str,
        targets_re: list[float],
        targets_im: Optional[list[float]] = ...,
        weights: Optional[list[float]] = ...,
        gmin: float = ...,
    ) -> dict: ...
    def solve_sensitivities(
        self,
        corners: list[float],
        n_corners: int,
        omegas: list[float],
        magnitude: bool = ...,
        gmin: float = ...,
    ) -> dict: ...


class HarmonicBalancePlan:
    """Compiled Harmonic Balance (periodic steady state) plan.

    A solution is the dense real spectrum of every MNA unknown:
    ``solution_len == unknowns * spectrum_len`` values per corner in the
    packed ``[c_0, c_1, s_1, ..., c_H, s_H]`` order (``c_k`` / ``s_k`` the
    cosine / sine coefficient of harmonic ``k``), so
    ``spectrum[probe * spectrum_len + j]``.
    """

    @property
    def unknowns(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def num_harmonics(self) -> int: ...
    @property
    def num_samples(self) -> int: ...
    @property
    def fundamental(self) -> float: ...
    @property
    def solution_len(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def slots(self) -> int: ...
    @property
    def fill(self) -> int: ...
    @property
    def linear_solver(self) -> str: ...
    @property
    def lanes(self) -> int: ...
    @property
    def is_matrix_free(self) -> bool: ...
    @property
    def num_devices(self) -> int: ...
    def compile_dc_ac_adjoint_plan_with_excitation(
        self, netlist: NonlinearNetlist, probes: list[int], excitation: Optional[int] = ...
    ) -> CoupledDcAcAdjointPlan: ...
    @property
    def num_charges(self) -> int: ...
    @property
    def num_waveforms(self) -> int: ...
    @property
    def time_step(self) -> float: ...
    def sample_times_into(self, out: Any) -> None: ...
    def sample_times(self) -> Any: ...
    def solve_single(self, params: Any = ...) -> Any: ...
    def solve_single_into(self, params: Any, out: Any) -> dict: ...
    def solve_batch_into(self, corners: Any, n_corners: int, out: Any) -> dict: ...
    def solve_batch(self, corners: Any, n_corners: int) -> dict: ...
    def solve_sweep_into(
        self,
        param_index: int,
        sweep_values: Any,
        base_params: Any,
        out: Any,
    ) -> dict: ...
    def solve_sweep(
        self, param_index: int, sweep_values: Any, base_params: Any
    ) -> dict: ...
    def solve_batch_vjp_into(
        self,
        corners: Any,
        probes: Any,
        d_loss: Any,
        out_probes: Any,
        out_param_grads: Any,
    ) -> dict: ...
    def solve_batch_vjp(self, corners: Any, probes: Any, d_loss: Any) -> dict: ...
    def solve_batch_sensitivities_into(
        self,
        corners: Any,
        probes: Any,
        out_probes: Any,
        out_sensitivities: Any,
    ) -> dict: ...
    def solve_batch_sensitivities(self, corners: Any, probes: Any) -> dict: ...
    def harmonic_mag_phase(
        self, spectrum: Any, probe: int, harmonic: int
    ) -> tuple[float, float]: ...
    def harmonic_dbm(
        self,
        spectrum: Any,
        probe: int,
        harmonic: int,
        r_load: float = ...,
    ) -> float: ...
    def thd(self, spectrum: Any, probe: int) -> float: ...
    def reconstruct_waveform_into(self, spectrum: Any, probe: int, out: Any) -> None: ...
    def reconstruct_waveform(self, spectrum: Any, probe: int) -> Any: ...
    def residual_into(self, spectrum: Any, params: Any, out: Any) -> None: ...
    def residual_inf_norm(self, spectrum: Any, params: Any) -> float: ...


class TwoToneHbPlan:
    """Compiled Two-Tone Harmonic Balance plan (Diamond / Box, matrix-free GMRES, O(1) adjoints)."""

    @property
    def unknowns(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def total_unknowns(self) -> int: ...
    @property
    def num_tones(self) -> int: ...
    @property
    def sample_shape(self) -> tuple[int, int]: ...
    @property
    def num_samples(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def tone_pairs(self) -> list[tuple[int, int]]: ...
    @property
    def lanes(self) -> int: ...
    def tone_slot(self, k1: int, k2: int) -> Optional[tuple[int, Optional[int], float]]: ...
    def solve_single(self, params: Any = ...) -> Any: ...
    def solve_single_into(self, params: Any, out: Any) -> dict: ...
    def solve_batch_into(self, corners: Any, n_corners: int, out: Any) -> dict: ...
    def solve_batch(self, corners: Any, n_corners: int) -> dict: ...
    def solve_sweep_into(self, corners: Any, n_corners: int, out: Any) -> dict: ...
    def solve_param_sweep_into(
        self, param_index: int, sweep_values: Any, base_params: Any, out: Any
    ) -> dict: ...
    def solve_batch_vjp_into(
        self,
        corners: Any,
        probes: Any,
        d_loss: Any,
        out_probes: Any,
        out_param_grads: Any,
    ) -> dict: ...
    def solve_batch_vjp(self, corners: Any, probes: Any, d_loss: Any) -> dict: ...
    def solve_vjp_from_spectrum_into(
        self,
        corners: Any,
        n_corners: int,
        solutions: Any,
        d_loss_full: Any,
        out_param_grads: Any,
    ) -> None: ...
    def tone_mag_phase(
        self, spectrum: Any, probe: int, k1: int, k2: int
    ) -> tuple[float, float]: ...
    def tone_power_dbm(
        self, spectrum: Any, probe: int, k1: int, k2: int, r_load: float = ...
    ) -> float: ...
    def imd3_metrics(
        self, spectrum: Any, probe: int, r_load: float = ..., pin_dbm: float = ...
    ) -> dict: ...
    def imd3_cotangent_into(
        self, spectrum: Any, probe: int, out_cotangent: Any
    ) -> None: ...
    def oip3_cotangent_into(
        self, spectrum: Any, probe: int, out_cotangent: Any
    ) -> None: ...


class ShootingPssPlan:
    """Compiled breakpoint-aligned Shooting PSS plan with Floquet stability and O(1) adjoints."""

    @property
    def unknowns(self) -> int: ...
    @property
    def num_steps(self) -> int: ...
    @property
    def num_points(self) -> int: ...
    @property
    def traj_len(self) -> int: ...
    @property
    def period(self) -> float: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def is_matrix_free(self) -> bool: ...
    def time_grid(self) -> Any: ...
    def breakpoints(self) -> Any: ...
    def quad_weights(self) -> Any: ...
    def solve_single(self, params: Optional[Any] = ...) -> dict: ...
    def solve_single_into(self, params: Any, out: Any) -> dict: ...
    def solve_batch_into(self, corners: Any, n_corners: int, out: Any) -> dict: ...
    def solve_sweep_into(self, corners: Any, n_corners: int, out: Any) -> dict: ...
    def solve_vjp_into(
        self,
        corners: Any,
        n_corners: int,
        d_loss_traj: Any,
        out_trajs: Any,
        out_param_grads: Any,
    ) -> dict: ...
    def solve_vjp_from_traj_into(
        self,
        corners: Any,
        n_corners: int,
        trajs: Any,
        d_loss_traj: Any,
        out_param_grads: Any,
    ) -> None: ...
    def floquet_multipliers(self, params: Any, x0: Any) -> list[tuple[float, float]]: ...
    def floquet_spectral_radius(self, params: Any, x0: Any) -> float: ...
    def period_mean(self, traj: Any, probe: int) -> float: ...
    def period_rms(self, traj: Any, probe: int) -> float: ...
    def period_ripple_pp(self, traj: Any, probe: int) -> float: ...
    def smooth_ripple_pp(self, traj: Any, probe: int, beta: float = ...) -> float: ...
    def period_metrics(self, traj: Any, probe: int) -> dict: ...
    def period_mean_cotangent_into(self, probe: int, out_cotangent: Any) -> None: ...
    def period_rms_cotangent_into(
        self, traj: Any, probe: int, out_cotangent: Any
    ) -> None: ...
    def smooth_ripple_cotangent_into(
        self, traj: Any, probe: int, out_cotangent: Any, beta: float = ...
    ) -> None: ...


class HbPacPlan:
    """Compiled Harmonic Balance Periodic AC (HB-PAC) plan + coupled HB→PAC adjoint."""

    @property
    def unknowns(self) -> int: ...
    @property
    def harmonics(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def num_probes(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    def solve_pac_into(
        self,
        params: Any,
        freqs_hz: Any,
        out_re: Any,
        out_im: Any,
        input_sideband: Optional[int] = ...,
    ) -> None: ...
    def solve_pac(
        self,
        params: Any,
        freqs_hz: Any,
        input_sideband: Optional[int] = ...,
    ) -> tuple[Any, Any]: ...
    def solve_pac_pxf_into(
        self,
        params: Any,
        freqs_hz: Any,
        probe_idx: int,
        out_sideband: int,
        out_re: Any,
        out_im: Any,
    ) -> None: ...
    def solve_pac_vjp_into(
        self,
        params: Any,
        freqs_hz: Any,
        cot_re: Any,
        cot_im: Any,
        out_re: Any,
        out_im: Any,
        out_grads: Any,
        input_sideband: Optional[int] = ...,
    ) -> None: ...


def conversion_gain(
    re: Any,
    im: Any,
    n_probes: int,
    harmonics: int,
    freq_idx: int,
    probe_idx: int,
    sideband: int,
) -> tuple[float, float]: ...


class AutonomousHbPlan:
    """Compiled Autonomous Oscillator PSS plan + exact frequency/amplitude adjoints."""

    @property
    def unknowns(self) -> int: ...
    @property
    def harmonics(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def total_unknowns(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    def solve_single(self, params: Any = ...) -> dict[str, Any]: ...
    def solve_freq_grad_into(
        self, params: Any, out_spectrum: Any, out_grad: Any
    ) -> dict[str, Any]: ...
    def solve_vjp_into(
        self,
        params: Any,
        x_bar: Any,
        f_osc_bar: float,
        out_spectrum: Any,
        out_grad: Any,
    ) -> dict[str, Any]: ...
    def solve_sweep_into(
        self,
        corners: Any,
        n_corners: int,
        out_f_osc_hz: Any,
        out_spectra: Any = ...,
    ) -> int: ...
    def solve_sweep_freq_grad_into(
        self,
        corners: Any,
        n_corners: int,
        out_f_osc_hz: Any,
        out_grads: Any,
    ) -> int: ...


class HbPnoisePlan:
    """Compiled driven cyclostationary HB-PNOISE plan + O(1) coupled HB->PNOISE adjoint."""

    @property
    def unknowns(self) -> int: ...
    @property
    def harmonics(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def num_samples(self) -> int: ...
    @property
    def fundamental(self) -> float: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def num_noise_sources(self) -> int: ...
    @property
    def device_names(self) -> list[str]: ...
    def solve_single(self, params: Any, freqs_hz: Any) -> dict[str, Any]: ...
    def solve_pnoise_into(
        self,
        params: Any,
        freqs_hz: Any,
        out_psd: Any,
        *,
        out_nf_ssb_db: Any = ...,
        out_nf_dsb_db: Any = ...,
        out_gain_re: Any = ...,
        out_gain_im: Any = ...,
        out_device_psd: Any = ...,
    ) -> float: ...
    def solve_pnoise_vjp_into(
        self,
        params: Any,
        freqs_hz: Any,
        psd_cot: Any,
        out_psd: Any,
        out_grads: Any,
        *,
        rms_cot: float = ...,
        nf_ssb_db_cot: Any = ...,
        nf_dsb_db_cot: Any = ...,
        out_nf_ssb_db: Any = ...,
        out_nf_dsb_db: Any = ...,
    ) -> float: ...


class AutonomousPnoisePlan:
    """Compiled Autonomous Oscillator PPV Phase-Noise plan + exact O(1) adjoint."""

    @property
    def unknowns(self) -> int: ...
    @property
    def harmonics(self) -> int: ...
    @property
    def spectrum_len(self) -> int: ...
    @property
    def total_unknowns(self) -> int: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def num_noise_sources(self) -> int: ...
    @property
    def device_names(self) -> list[str]: ...
    def solve_single(self, params: Any, offsets_hz: Any) -> dict[str, Any]: ...
    def solve_into(
        self,
        params: Any,
        offsets_hz: Any,
        out_spectrum: Any,
        out_pn_linear: Any,
        *,
        out_dbc: Any = ...,
        out_white_dbc: Any = ...,
        out_flicker_dbc: Any = ...,
        out_fom_db: Any = ...,
        out_device_pn: Any = ...,
    ) -> dict[str, Any]: ...
    def solve_pnoise_vjp_into(
        self,
        params: Any,
        offsets_hz: Any,
        pn_linear_cot: Any,
        out_spectrum: Any,
        out_pn_linear: Any,
        out_grads: Any,
        *,
        dbc_cot: Any = ...,
        fom_cot: Any = ...,
        f_osc_cot: float = ...,
        x_bar: Any = ...,
        out_dbc: Any = ...,
        out_fom_db: Any = ...,
    ) -> dict[str, Any]: ...
    def solve_sweep_into(
        self,
        corners: Any,
        n_corners: int,
        offsets_hz: Any,
        out_f_osc_hz: Any,
        out_dbc: Any,
        *,
        out_fom_db: Any = ...,
    ) -> int: ...


class NoisePlan:
    """Compiled .noise analysis with the O(1) coupled DC→noise adjoint."""

    @property
    def num_noise_sources(self) -> int: ...
    @property
    def noise_source_names(self) -> list[str]: ...
    @property
    def num_params(self) -> int: ...
    @property
    def param_names(self) -> list[str]: ...
    @property
    def num_unknowns(self) -> int: ...
    def solve_noise(
        self,
        corners: list[float],
        n_corners: int,
        freqs: list[float],
        mode: str = ...,
    ) -> tuple[list[float], list[float], list[float]]: ...
    def solve_noise_vjp(
        self,
        corners: list[float],
        n_corners: int,
        freqs: list[float],
        onoise_cot: list[float],
        inoise_cot: list[float],
        *,
        gain_cot: Optional[list[float]] = ...,
        mode: str = ...,
    ) -> tuple[list[float], list[float], list[float], list[float]]: ...
    def solve_integrated_noise_vjp(
        self,
        corners: list[float],
        n_corners: int,
        freqs: list[float],
        *,
        input_referred: bool = ...,
        mode: str = ...,
    ) -> tuple[list[float], list[float], list[float], list[float]]: ...


class ParamBinding:
    """Parameter binding slot for a reusable `KernelTemplateDef` instance."""

    @staticmethod
    def const_val(value: float) -> ParamBinding: ...
    @staticmethod
    def global_param(param: int) -> ParamBinding: ...
    @staticmethod
    def affine(param: int, scale: float, offset: float) -> ParamBinding: ...


class KernelTemplateDef:
    """Equation-signature reusable nonlinear/stencil kernel template."""

    def __init__(
        self,
        state_vars: Sequence[Any],
        control_vars: Sequence[Any],
        param_vars: Sequence[Any],
        q_exprs: Sequence[Any],
        f_exprs: Sequence[Any],
        *,
        time_var: Any = ...,
        ctx: Optional[Context] = ...,
    ) -> None: ...


class DaeModel:
    """Compiled, immutable, thread-safe Index-1 DAE model."""

    @property
    def n_states(self) -> int: ...
    @property
    def n_controls(self) -> int: ...
    @property
    def n_params(self) -> int: ...
    @property
    def n_observables(self) -> int: ...
    @property
    def template_count(self) -> int: ...
    @property
    def instance_count(self) -> int: ...
    @property
    def is_linear_in_x(self) -> bool: ...
    @property
    def is_lti_jacobian(self) -> bool: ...
    @property
    def compile_time_secs(self) -> float: ...
    def steady_solve_checked(
        self,
        params: Any,
        u0: Any = ...,
        *,
        tol: Optional[float] = ...,
        init: Any = ...,
        mode: str = ...,
    ) -> tuple[Any, bool, int, float]: ...
    def steady_solve_batch_into(
        self,
        params_2d: Any,
        out_x_2d: Any,
        *,
        u0_2d: Any = ...,
        mode: str = ...,
        tol: Optional[float] = ...,
    ) -> tuple[list[bool], list[int], list[float]]: ...
    def steady_vjp_into(
        self,
        params: Any,
        dloss_dx: Any,
        grad_p_out: Any,
        *,
        u0: Any = ...,
        grad_u0_out: Any = ...,
        tol: Optional[float] = ...,
        x_star: Any = ...,
    ) -> bool: ...
    def freq_sweep_into(
        self,
        params: Any,
        freqs_hz: Any,
        out_h_complex: Any,
        *,
        u0: Any = ...,
        x_star: Any = ...,
        u_in: Any = ...,
    ) -> None: ...
    def freq_vjp_into(
        self,
        params: Any,
        freqs_hz: Any,
        dloss_dh_re: Any,
        dloss_dh_im: Any,
        grad_p_out: Any,
        *,
        u0: Any = ...,
        grad_u0_out: Any = ...,
        x_star: Any = ...,
        u_in: Any = ...,
    ) -> None: ...
    def transient_solve_into(
        self,
        params: Any,
        x0: Any,
        dt: float,
        n_steps: int,
        out_traj: Any,
        *,
        u_seq: Any = ...,
        method: str = ...,
        rannacher_steps: int = ...,
        init_mode: str = ...,
        mode: str = ...,
        t_start: float = ...,
        force_nonlinear: bool = ...,
    ) -> dict[str, Any]: ...
    def transient_batch_into(
        self,
        params_2d: Any,
        x0_2d: Any,
        dt: float,
        n_steps: int,
        out_traj_3d: Any,
        *,
        u_seq: Any = ...,
        method: str = ...,
        rannacher_steps: int = ...,
        mode: str = ...,
        t_start: float = ...,
    ) -> list[bool]: ...
    def discrete_adjoint_vjp_into(
        self,
        params: Any,
        x0: Any,
        dt: float,
        n_steps: int,
        dloss_dtraj: Any,
        grad_x0_out: Any,
        grad_p_out: Any,
        *,
        u_seq: Any = ...,
        grad_u_out: Any = ...,
        method: str = ...,
        rannacher_steps: int = ...,
        init_mode: str = ...,
        storage: str = ...,
        t_start: float = ...,
        force_nonlinear: bool = ...,
        out_traj: Any = ...,
    ) -> dict[str, Any]: ...


class DaeBuilder:
    """Builder for semi-explicit affine-linear + templated-nonlinear Index-1 DAEs."""

    def __init__(self, ctx: Optional[Context] = ...) -> None: ...
    @property
    def n_states(self) -> int: ...
    @property
    def n_rows(self) -> int: ...
    @property
    def n_controls(self) -> int: ...
    @property
    def n_params(self) -> int: ...
    def add_state(self, var: Any, kind: str = ...) -> int: ...
    def set_regularizable(self, state: Any, regularizable: bool) -> None: ...
    def add_control(self, var: Any) -> int: ...
    def add_param(self, var: Any) -> int: ...
    def time_symbol(self) -> Expr: ...
    def add_linear_m(self, row: int, col: Any, coeff: Any) -> None: ...
    def add_linear_g(self, row: int, col: Any, coeff: Any) -> None: ...
    def add_linear_b(self, row: int, coeff: Any) -> None: ...
    def add_q_nl(self, row: int, expr: Any) -> None: ...
    def add_f_nl(self, row: int, expr: Any) -> None: ...
    def add_residual(self, row: int, expr: Any) -> None: ...
    def add_conservation(self, row: int, expr: Any) -> None: ...
    def add_observable(self, expr: Any) -> int: ...
    def add_kernel_instance(
        self,
        template: KernelTemplateDef,
        state_ports: Sequence[Any],
        control_ports: Sequence[Any],
        param_bindings: Sequence[Any],
        target_rows: Sequence[int],
    ) -> None: ...
    def reduce_index_baumgarte(
        self,
        h_expr: Any,
        q_vars: Sequence[Any],
        v_vars: Sequence[Any],
        alpha: float,
        beta: float,
        *,
        row: Optional[int] = ...,
    ) -> int: ...
    def compile(self) -> DaeModel: ...


class ApproxConfig:
    """Configuration controlling error budgets, complexity caps, and symbolic style."""

    def __init__(
        self,
        *,
        max_rel_error: float = ...,
        max_err_db: Optional[float] = ...,
        max_err_deg: Optional[float] = ...,
        sbg_error_fraction: float = ...,
        max_reduced_nodes: int = ...,
        max_symbolic_terms: int = ...,
        max_contributors: int = ...,
        symbol_level: str = ...,
        fold_parallel: bool = ...,
    ) -> None: ...
    @property
    def max_rel_error(self) -> float: ...
    @max_rel_error.setter
    def max_rel_error(self, value: float) -> None: ...
    @property
    def max_err_db(self) -> Optional[float]: ...
    @max_err_db.setter
    def max_err_db(self, value: Optional[float]) -> None: ...
    @property
    def max_err_deg(self) -> Optional[float]: ...
    @max_err_deg.setter
    def max_err_deg(self, value: Optional[float]) -> None: ...
    @property
    def sbg_error_fraction(self) -> float: ...
    @sbg_error_fraction.setter
    def sbg_error_fraction(self, value: float) -> None: ...
    @property
    def max_reduced_nodes(self) -> int: ...
    @max_reduced_nodes.setter
    def max_reduced_nodes(self, value: int) -> None: ...
    @property
    def max_symbolic_terms(self) -> int: ...
    @max_symbolic_terms.setter
    def max_symbolic_terms(self, value: int) -> None: ...
    @property
    def max_contributors(self) -> int: ...
    @max_contributors.setter
    def max_contributors(self, value: int) -> None: ...
    @property
    def symbol_level(self) -> str: ...
    @symbol_level.setter
    def symbol_level(self, value: str) -> None: ...
    @property
    def fold_parallel(self) -> bool: ...
    @fold_parallel.setter
    def fold_parallel(self, value: bool) -> None: ...


class PelgromParams:
    """Process Pelgrom mismatch constants (`A_VT` in `V*m`, `A_beta` in `m`)."""

    def __init__(
        self,
        a_vt_n: float = ...,
        a_beta_n: float = ...,
        a_vt_p: float = ...,
        a_beta_p: float = ...,
    ) -> None: ...
    @property
    def a_vt_n(self) -> float: ...
    @a_vt_n.setter
    def a_vt_n(self, value: float) -> None: ...
    @property
    def a_beta_n(self) -> float: ...
    @a_beta_n.setter
    def a_beta_n(self, value: float) -> None: ...
    @property
    def a_vt_p(self) -> float: ...
    @a_vt_p.setter
    def a_vt_p(self, value: float) -> None: ...
    @property
    def a_beta_p(self) -> float: ...
    @a_beta_p.setter
    def a_beta_p(self, value: float) -> None: ...


class SensitivityEntry:
    @property
    def name(self) -> str: ...
    @property
    def normalized_sensitivity(self) -> float: ...
    @property
    def kept(self) -> bool: ...


class DroppedTerm:
    @property
    def description(self) -> str: ...
    @property
    def stage(self) -> str: ...
    @property
    def estimated_impact(self) -> float: ...


class ApproxReport:
    """Certified symbolic approximation report for a single circuit metric/formula."""

    @property
    def formula(self) -> Expr: ...
    @property
    def latex(self) -> str: ...
    def _repr_latex_(self) -> str: ...
    @property
    def rel_error(self) -> float: ...
    @property
    def err_db(self) -> Optional[float]: ...
    @property
    def err_deg(self) -> Optional[float]: ...
    @property
    def oracle_value(self) -> float: ...
    @property
    def approx_value(self) -> float: ...
    @property
    def active_regime(self) -> str: ...
    @property
    def regime_margin(self) -> Optional[float]: ...
    @property
    def certified(self) -> bool: ...
    @property
    def symbol_bindings(self) -> dict[str, float]: ...
    @property
    def sensitivity_ranking(self) -> list[SensitivityEntry]: ...
    @property
    def dropped_terms(self) -> list[DroppedTerm]: ...


class AnalogIcApproxResult:
    @property
    def dc_gain(self) -> ApproxReport: ...
    @property
    def transfer(self) -> ApproxReport: ...
    @property
    def dominant_poles(self) -> list[ApproxReport]: ...
    @property
    def dominant_zeros(self) -> list[ApproxReport]: ...
    @property
    def inoise_psd(self) -> Optional[ApproxReport]: ...
    @property
    def offset_variance(self) -> Optional[ApproxReport]: ...


class PowerSsaApproxResult:
    @property
    def conversion_ratio(self) -> ApproxReport: ...
    @property
    def control_to_output(self) -> Optional[ApproxReport]: ...
    @property
    def rhp_zero(self) -> Optional[ApproxReport]: ...
    @property
    def inductor_ripple(self) -> ApproxReport: ...
    @property
    def output_ripple(self) -> ApproxReport: ...
    @property
    def inductor_ripples(self) -> list[tuple[str, ApproxReport]]: ...
    @property
    def state_count(self) -> int: ...


class LoopStabilityApproxResult:
    @property
    def loop_gain(self) -> ApproxReport: ...
    @property
    def dc_loop_gain(self) -> ApproxReport: ...
    @property
    def ugf_hz(self) -> Optional[ApproxReport]: ...
    @property
    def phase_margin_deg(self) -> Optional[ApproxReport]: ...
    @property
    def gain_margin_db(self) -> Optional[ApproxReport]: ...
    @property
    def dominant_poles(self) -> list[ApproxReport]: ...
    @property
    def dominant_zeros(self) -> list[ApproxReport]: ...
    @property
    def bidirectional_used(self) -> bool: ...
    @property
    def reverse_ratio(self) -> float: ...
    def _repr_latex_(self) -> str: ...


class SwitchedCapApproxResult:
    @property
    def transfer_z(self) -> ApproxReport: ...
    @property
    def dc_gain(self) -> ApproxReport: ...
    @property
    def eq_resistance(self) -> Optional[ApproxReport]: ...
    @property
    def ktc_noise_var(self) -> Optional[ApproxReport]: ...
    @property
    def settling_ratio(self) -> float: ...
    def _repr_latex_(self) -> str: ...


class OscLeesonApproxResult:
    @property
    def phase_noise(self) -> ApproxReport: ...
    @property
    def f0(self) -> ApproxReport: ...
    @property
    def q_loaded(self) -> ApproxReport: ...
    @property
    def excess_noise_factor(self) -> ApproxReport: ...


class RfIip3ApproxResult:
    @property
    def iip3_v(self) -> ApproxReport: ...
    @property
    def iip3_dbm(self) -> ApproxReport: ...
    @property
    def g1(self) -> float: ...
    @property
    def g2(self) -> float: ...
    @property
    def g3(self) -> float: ...
    @property
    def pass2_feedback_active(self) -> bool: ...


def approx_analog_ic(
    netlist: NonlinearNetlist,
    out_p: int,
    out_n: int = ...,
    *,
    params: Optional[Any] = ...,
    input_source: Optional[int] = ...,
    omegas: Optional[Any] = ...,
    spot_freq_hz: float = ...,
    pelgrom: Optional[PelgromParams] = ...,
    temp_k: float = ...,
    config: Optional[ApproxConfig] = ...,
) -> AnalogIcApproxResult: ...


def approx_analog_ic_from_plans(
    netlist: NonlinearNetlist,
    dc_plan: NonlinearDcPlan,
    dc_x: Any,
    out_p: int,
    out_n: int = ...,
    *,
    noise_plan: Optional[NoisePlan] = ...,
    params: Optional[Any] = ...,
    input_source: Optional[int] = ...,
    omegas: Optional[Any] = ...,
    spot_freq_hz: float = ...,
    pelgrom: Optional[PelgromParams] = ...,
    temp_k: float = ...,
    config: Optional[ApproxConfig] = ...,
) -> AnalogIcApproxResult: ...


def approx_power_ssa(
    netlist: NonlinearNetlist,
    period: float,
    out_p: int,
    out_n: int = ...,
    *,
    steps_per_period: int = ...,
    min_edge_steps: int = ...,
    extra_breakpoints: Optional[list[float]] = ...,
    method: str = ...,
    rannacher_steps: int = ...,
    pre_shoot_cycles: int = ...,
    max_shooting_iters: int = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    step_max_newton_iters: int = ...,
    step_abs_tol_i: float = ...,
    gmin: float = ...,
    dc_warm_start: bool = ...,
    linear_solver: str = ...,
    gmres_restart: int = ...,
    gmres_tol: float = ...,
    gmres_max_iters: int = ...,
    mode: str = ...,
    input_source: Optional[int] = ...,
    inductor_elem: Optional[int] = ...,
    duty_cycle: Optional[float] = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> PowerSsaApproxResult: ...


def approx_power_ssa_from_plan(
    netlist: NonlinearNetlist,
    plan: ShootingPssPlan,
    traj: Any,
    out_p: int,
    out_n: int = ...,
    *,
    input_source: Optional[int] = ...,
    inductor_elem: Optional[int] = ...,
    duty_cycle: Optional[float] = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> PowerSsaApproxResult: ...


def approx_osc_leeson(
    netlist: NonlinearNetlist,
    f0_hint: float,
    harmonics: int,
    *,
    tank_p: Optional[int] = ...,
    tank_n: Optional[int] = ...,
    offsets_hz: Optional[Any] = ...,
    params: Optional[Any] = ...,
    phase_unknown: Optional[int] = ...,
    t_stop: Optional[float] = ...,
    n_steps: int = ...,
    kick_node: Optional[int] = ...,
    kick_v: float = ...,
    f0_guess: Optional[float] = ...,
    x_init: Optional[list[float]] = ...,
    max_iters: int = ...,
    abs_tol_i: float = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    min_amplitude: float = ...,
    temp_k: float = ...,
    f_floor: float = ...,
    supply_sources: Optional[list[int]] = ...,
    config: Optional[ApproxConfig] = ...,
) -> OscLeesonApproxResult: ...


def approx_osc_leeson_from_plan(
    netlist: NonlinearNetlist,
    plan: AutonomousPnoisePlan,
    pnoise_res: dict[str, Any],
    *,
    tank_p: Optional[int] = ...,
    tank_n: Optional[int] = ...,
    offsets_hz: Optional[Any] = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> OscLeesonApproxResult: ...


def approx_rf_iip3(
    netlist: NonlinearNetlist,
    out_node: int,
    load_resistance: float,
    f1: float,
    f2: float,
    tone_sources: Any,
    *,
    truncation: str = ...,
    order: int = ...,
    h1: Optional[int] = ...,
    h2: Optional[int] = ...,
    n_samples_1: Optional[int] = ...,
    n_samples_2: Optional[int] = ...,
    max_iters: int = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    abs_tol_i: float = ...,
    max_step_v: float = ...,
    gmin: float = ...,
    dc_warm_start: bool = ...,
    enable_continuation: bool = ...,
    gmres_restart: int = ...,
    gmres_tol: float = ...,
    gmres_max_iters: int = ...,
    mode: str = ...,
    out_n: int = ...,
    input_source: Optional[int] = ...,
    drive: str = ...,
    r_ref: float = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> RfIip3ApproxResult: ...


def approx_rf_iip3_from_plan(
    netlist: NonlinearNetlist,
    plan: TwoToneHbPlan,
    spectrum: Any,
    out_node: int,
    load_resistance: float,
    *,
    out_n: int = ...,
    input_source: Optional[int] = ...,
    drive: str = ...,
    r_ref: float = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> RfIip3ApproxResult: ...


def approx_loop_stability(
    netlist: NonlinearNetlist,
    *,
    break_elem: Optional[int] = ...,
    break_node: Optional[int] = ...,
    downstream_elems: Optional[list[int]] = ...,
    f_min: float = ...,
    f_max: float = ...,
    n_grid: int = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> LoopStabilityApproxResult: ...


def approx_loop_stability_from_plan(
    netlist: NonlinearNetlist,
    dc_plan: NonlinearDcPlan,
    dc_x: Any,
    *,
    break_elem: Optional[int] = ...,
    break_node: Optional[int] = ...,
    downstream_elems: Optional[list[int]] = ...,
    f_min: float = ...,
    f_max: float = ...,
    n_grid: int = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> LoopStabilityApproxResult: ...


def approx_switched_cap(
    netlist: NonlinearNetlist,
    in_source: int,
    out_p: int,
    out_n: int = ...,
    f_clk: float = ...,
    harmonics: int = ...,
    *,
    phi1_switches: Optional[list[int]] = ...,
    phi2_switches: Optional[list[int]] = ...,
    f_sig_grid: Optional[Any] = ...,
    temp_k: float = ...,
    compute_ktc_noise: bool = ...,
    n_samples: Optional[int] = ...,
    linear_solver: str = ...,
    max_iters: int = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    abs_tol_i: float = ...,
    max_step_v: float = ...,
    gmin: float = ...,
    dc_warm_start: bool = ...,
    enable_continuation: bool = ...,
    gmres_tol: float = ...,
    gmres_max_iters: int = ...,
    mode: str = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> SwitchedCapApproxResult: ...


def approx_switched_cap_from_plans(
    netlist: NonlinearNetlist,
    pac_plan: HbPacPlan,
    in_source: int,
    out_p: int,
    out_n: int = ...,
    f_clk: float = ...,
    *,
    pnoise_plan: Optional[HbPnoisePlan] = ...,
    phi1_switches: Optional[list[int]] = ...,
    phi2_switches: Optional[list[int]] = ...,
    f_sig_grid: Optional[Any] = ...,
    temp_k: float = ...,
    compute_ktc_noise: bool = ...,
    params: Optional[Any] = ...,
    config: Optional[ApproxConfig] = ...,
) -> SwitchedCapApproxResult: ...


def extract_device_taylor3_at_dc(
    netlist: NonlinearNetlist,
    dev_idx: int,
    dc_x: Any,
    params: Optional[Any] = ...,
    ctrl_port_idx: int = ...,
) -> tuple[float, float, float, float]: ...


class DesignVar:
    """Bounded optimization variable mapped to a named netlist parameter."""

    def __init__(
        self,
        name: str,
        lb: float,
        ub: float,
        scale: str = ...,
        initial_hint: Optional[float] = ...,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def lb(self) -> float: ...
    @lb.setter
    def lb(self, value: float) -> None: ...
    @property
    def ub(self) -> float: ...
    @ub.setter
    def ub(self, value: float) -> None: ...
    @property
    def scale(self) -> str: ...
    @scale.setter
    def scale(self, value: str) -> None: ...
    @property
    def initial_hint(self) -> Optional[float]: ...
    @initial_hint.setter
    def initial_hint(self, value: Optional[float]) -> None: ...
    def baseline_guess(self) -> float: ...


class SpecTarget:
    """Declarative target specification for closed-loop circuit sizing."""

    def __init__(
        self,
        metric: str,
        sense: str,
        target: float,
        tol: float = ...,
        weight: float = ...,
    ) -> None: ...
    @staticmethod
    def eq(
        metric: str, target: float, tol: float = ..., weight: float = ...
    ) -> SpecTarget: ...
    @staticmethod
    def ge(
        metric: str, target: float, tol: float = ..., weight: float = ...
    ) -> SpecTarget: ...
    @staticmethod
    def le(
        metric: str, target: float, tol: float = ..., weight: float = ...
    ) -> SpecTarget: ...
    @property
    def metric(self) -> str: ...
    @property
    def sense(self) -> str: ...
    @property
    def target(self) -> float: ...
    @target.setter
    def target(self, value: float) -> None: ...
    @property
    def tol(self) -> float: ...
    @tol.setter
    def tol(self, value: float) -> None: ...
    @property
    def weight(self) -> float: ...
    @weight.setter
    def weight(self, value: float) -> None: ...


class SizingConfig:
    """Configuration for Stage-1 symbolic warm-start, L-BFGS-B, and Stage-3 certification."""

    def __init__(
        self,
        *,
        max_iters: int = ...,
        gtol: float = ...,
        ftol: float = ...,
        memory_m: int = ...,
        penalty_weight: float = ...,
        regime_barrier_weight: float = ...,
        use_symbolic_warm_start: bool = ...,
        recertify_final: bool = ...,
        approx_config: Optional[ApproxConfig] = ...,
    ) -> None: ...
    @property
    def max_iters(self) -> int: ...
    @max_iters.setter
    def max_iters(self, value: int) -> None: ...
    @property
    def gtol(self) -> float: ...
    @gtol.setter
    def gtol(self, value: float) -> None: ...
    @property
    def ftol(self) -> float: ...
    @ftol.setter
    def ftol(self, value: float) -> None: ...
    @property
    def memory_m(self) -> int: ...
    @memory_m.setter
    def memory_m(self, value: int) -> None: ...
    @property
    def penalty_weight(self) -> float: ...
    @penalty_weight.setter
    def penalty_weight(self, value: float) -> None: ...
    @property
    def regime_barrier_weight(self) -> float: ...
    @regime_barrier_weight.setter
    def regime_barrier_weight(self, value: float) -> None: ...
    @property
    def use_symbolic_warm_start(self) -> bool: ...
    @use_symbolic_warm_start.setter
    def use_symbolic_warm_start(self, value: bool) -> None: ...
    @property
    def recertify_final(self) -> bool: ...
    @recertify_final.setter
    def recertify_final(self, value: bool) -> None: ...
    @property
    def approx_config(self) -> ApproxConfig: ...
    @approx_config.setter
    def approx_config(self, value: ApproxConfig) -> None: ...


class SymbolicInitStep:
    @property
    def metric(self) -> str: ...
    @property
    def formula_latex(self) -> str: ...
    @property
    def solved_var(self) -> str: ...
    @property
    def solved_expr_latex(self) -> str: ...
    @property
    def value(self) -> float: ...
    @property
    def clamped(self) -> bool: ...


class SizingMetricResult:
    @property
    def metric(self) -> str: ...
    @property
    def init_value(self) -> float: ...
    @property
    def final_value(self) -> float: ...
    @property
    def target(self) -> float: ...
    @property
    def sense(self) -> str: ...
    @property
    def satisfied(self) -> bool: ...


class SizingResult:
    @property
    def init_params(self) -> dict[str, float]: ...
    @property
    def opt_params(self) -> dict[str, float]: ...
    @property
    def symbolic_trace(self) -> list[SymbolicInitStep]: ...
    @property
    def metrics(self) -> list[SizingMetricResult]: ...
    @property
    def final_reports(self) -> list[ApproxReport]: ...
    @property
    def lbfgsb_iters(self) -> int: ...
    @property
    def oracle_evals(self) -> int: ...
    @property
    def warm_start_ms(self) -> float: ...
    @property
    def opt_ms(self) -> float: ...
    @property
    def recertify_ms(self) -> float: ...
    @property
    def wall_time_ms(self) -> float: ...
    @property
    def converged(self) -> bool: ...
    @property
    def all_specs_met(self) -> bool: ...


def size_analog_ic_from_plans(
    netlist: NonlinearNetlist,
    dc_plan: NonlinearDcPlan,
    ac_adj_plan: CoupledDcAcAdjointPlan,
    out_p: int,
    in_source: int,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    out_n: int = ...,
    noise_plan: Optional[NoisePlan] = ...,
    base_params: Optional[Any] = ...,
    f_dc: float = ...,
    f_min: float = ...,
    f_max: float = ...,
    f_noise: Optional[float] = ...,
    temp_k: float = ...,
    loop_break_elem: Optional[int] = ...,
    loop_break_node: Optional[int] = ...,
    loop_downstream_elems: Optional[list[int]] = ...,
    vdsat_margin: float = ...,
    power_weight: float = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_analog_ic(
    netlist: NonlinearNetlist,
    out_p: int,
    in_source: int,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    out_n: int = ...,
    base_params: Optional[Any] = ...,
    f_dc: float = ...,
    f_min: float = ...,
    f_max: float = ...,
    f_noise: Optional[float] = ...,
    temp_k: float = ...,
    loop_break_elem: Optional[int] = ...,
    loop_break_node: Optional[int] = ...,
    loop_downstream_elems: Optional[list[int]] = ...,
    vdsat_margin: float = ...,
    power_weight: float = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_power_converter_from_plan(
    netlist: NonlinearNetlist,
    pss_plan: ShootingPssPlan,
    v_in: float,
    out_node: int,
    f_sw: float,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    inductor_branch_idx: int = ...,
    inductor_elem_idx: Optional[int] = ...,
    duty_param_name: Optional[str] = ...,
    ccm_min_ratio: float = ...,
    ripple_beta: float = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_power_converter(
    netlist: NonlinearNetlist,
    period: float,
    v_in: float,
    out_node: int,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    steps_per_period: int = ...,
    min_edge_steps: int = ...,
    extra_breakpoints: Optional[list[float]] = ...,
    method: str = ...,
    rannacher_steps: int = ...,
    pre_shoot_cycles: int = ...,
    max_shooting_iters: int = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    step_max_newton_iters: int = ...,
    step_abs_tol_i: float = ...,
    gmin: float = ...,
    dc_warm_start: bool = ...,
    linear_solver: str = ...,
    gmres_restart: int = ...,
    gmres_tol: float = ...,
    gmres_max_iters: int = ...,
    mode: str = ...,
    inductor_branch_idx: int = ...,
    inductor_elem_idx: Optional[int] = ...,
    duty_param_name: Optional[str] = ...,
    ccm_min_ratio: float = ...,
    ripple_beta: float = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_osc_leeson_from_plan(
    netlist: NonlinearNetlist,
    pnoise_plan: AutonomousPnoisePlan,
    tank_p: int,
    f_osc_guess: float,
    f_offset: float,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    tank_n: int = ...,
    temp_k: float = ...,
    min_amp_v: float = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_osc_leeson(
    netlist: NonlinearNetlist,
    f0_hint: float,
    harmonics: int,
    tank_p: int,
    f_offset: float,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    tank_n: int = ...,
    phase_unknown: Optional[int] = ...,
    t_stop: Optional[float] = ...,
    n_steps: int = ...,
    kick_node: Optional[int] = ...,
    kick_v: float = ...,
    f0_guess: Optional[float] = ...,
    x_init: Optional[list[float]] = ...,
    max_iters: int = ...,
    abs_tol_i: float = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    min_amplitude: float = ...,
    temp_k: float = ...,
    f_floor: float = ...,
    supply_sources: Optional[list[int]] = ...,
    min_amp_v: float = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_rf_iip3_from_plan(
    netlist: NonlinearNetlist,
    hb2_plan: TwoToneHbPlan,
    out_p: int,
    in_source: int,
    out_probe_idx: int,
    r_load: float,
    pin_dbm: float,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    dc_plan: Optional[NonlinearDcPlan] = ...,
    out_n: int = ...,
    drive: str = ...,
    r_ref: float = ...,
    r_load_param_name: Optional[str] = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...


def size_rf_iip3(
    netlist: NonlinearNetlist,
    out_p: int,
    in_source: int,
    out_probe_idx: int,
    r_load: float,
    f1: float,
    f2: float,
    tone_sources: Any,
    pin_dbm: float,
    design_vars: list[DesignVar],
    specs: list[SpecTarget],
    *,
    truncation: str = ...,
    order: int = ...,
    h1: Optional[int] = ...,
    h2: Optional[int] = ...,
    n_samples_1: Optional[int] = ...,
    n_samples_2: Optional[int] = ...,
    max_iters: int = ...,
    abs_tol_v: float = ...,
    rel_tol_v: float = ...,
    abs_tol_i: float = ...,
    max_step_v: float = ...,
    gmin: float = ...,
    dc_warm_start: bool = ...,
    enable_continuation: bool = ...,
    gmres_restart: int = ...,
    gmres_tol: float = ...,
    gmres_max_iters: int = ...,
    mode: str = ...,
    out_n: int = ...,
    drive: str = ...,
    r_ref: float = ...,
    r_load_param_name: Optional[str] = ...,
    base_params: Optional[Any] = ...,
    config: Optional[SizingConfig] = ...,
) -> SizingResult: ...
