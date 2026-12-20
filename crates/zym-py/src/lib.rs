//! # zym — Python bindings
//!
//! SymPy-ergonomic symbolic, circuit and Gröbner APIs on top of the Zym engine,
//! plus lock-free zero-copy numerical evaluation through the CPython Buffer
//! Protocol.
//!
//! ```python
//! import numpy as np, zym
//!
//! s, R1, R2, C, gm = zym.symbols("s R_1 R_2 C gm")
//! H = zym.parse("gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)", circuit=True)
//! prog = zym.compile([H, H.diff(R1), H.diff(C)], vars=[s], params=[R1, R2, C, gm])
//!
//! w = 2j * np.pi * np.logspace(0, 6, 100_000)
//! out = np.zeros((3, w.size), dtype=np.complex128)
//! prog.eval_complex_into([w], out, params=[1e-3, 1e3, 1e-9, 2e-3])
//!
//! with prog.create_complex_session([w], out) as sess:      # validation happens once
//!     for r1 in (100.0, 1e3, 1e4):
//!         sess.run_params([r1, 1e3, 1e-9, 2e-3])
//! ```
//!
//! ## Design notes
//!
//! * Every numerical entry point validates the caller's buffers identically
//!   (format, item size, contiguity, alignment, shape, byte-range
//!   disjointness) — see [`buffer_check`]. A partial overlap such as
//!   `buf[:-1]` vs `buf[1:]` is rejected, never silently aliased.
//! * The GIL is released for every batch evaluation, batch simplification,
//!   Gröbner basis and heavy rewrite; the immutable compiled programme is
//!   shared by `Arc` so concurrent sweeps need no lock.
//! * Symbolic work happens in a [`Context`] (default: one process-wide
//!   instance). Expressions carry their context, so mixing two contexts is a
//!   clear `ValueError` instead of a foreign-id read.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList, PyTuple};
use zym_core::{ExtKind, ExtNode, FunKind, RegionKind, RelOp};

mod approx;
mod buffer_check;
mod circuit;
mod compiled;
mod context;
mod dae;
mod error;
mod expr;
mod matrix;
mod poly;

use context::{Context, CtxState};
use error::{expect_expr, from_groebner, type_err, value};
use expr::PyExpr;

/// `zym.symbols("x y")` in the default context.
#[pyfunction]
fn symbols(py: Python<'_>, names: &str) -> PyResult<Py<PyAny>> {
    context::global_context().symbols_impl(py, names)
}

/// `zym.parse("x**2 + 1")` in the default context.
#[pyfunction]
#[pyo3(signature = (text, *, circuit=false, implicit_mul=true))]
fn parse(text: &str, circuit: bool, implicit_mul: bool) -> PyResult<PyExpr> {
    context::global_context().parse_impl(text, circuit, implicit_mul)
}

/// `zym.parse_latex("\\frac{x}{2}")` in the default context.
#[pyfunction]
#[pyo3(signature = (text, *, split_multichar_vars=true))]
fn parse_latex(text: &str, split_multichar_vars: bool) -> PyResult<PyExpr> {
    context::global_context().parse_latex_impl(text, split_multichar_vars)
}

/// The default process-wide context.
#[pyfunction]
fn default_context() -> Context {
    context::global_context()
}

/// Collects expressions that must all share one context.
fn collect_shared(
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<(Arc<CtxState>, Vec<zym_core::ExprId>)> {
    let mut ctx: Option<Arc<CtxState>> = None;
    let mut ids = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        let expr = item.cast::<PyExpr>().map_err(|_| expect_expr(what))?;
        let expr = expr.get();
        match &ctx {
            None => ctx = Some(Arc::clone(&expr.ctx)),
            Some(c) if !Arc::ptr_eq(c, &expr.ctx) => {
                return Err(value(format!(
                    "{what} must all come from the same zym.Context"
                )))
            }
            Some(_) => {}
        }
        ids.push(expr.id);
    }
    Ok((ctx.unwrap_or_else(context::global_state), ids))
}

/// `zym.simplify_batch([e1, e2, ...])` — parallel Stage-1 simplification.
#[pyfunction]
fn simplify_batch(py: Python<'_>, exprs: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    // Materialize and extract the context exactly once: a caller may pass a
    // generator, which is exhausted after the first pass.
    let (ctx, ids) = collect_shared(exprs, "simplify_batch() inputs")?;
    let batch_ctx = Arc::clone(&ctx);
    let out = py.detach(move || -> PyResult<Vec<zym_core::ExprId>> {
        let mut arena = batch_ctx.write()?;
        Ok(zym_rules::simplify_fast_batch(&mut arena, &ids))
    })?;
    let items: Vec<Py<PyAny>> = Python::attach(|py| {
        out.into_iter()
            .map(|id| {
                Bound::new(py, PyExpr::new(Arc::clone(&ctx), id)).map(|b| b.into_any().unbind())
            })
            .collect::<PyResult<_>>()
    })?;
    Python::attach(|py| Ok(PyTuple::new(py, items)?.into_any().unbind()))
}

/// Maps `"lex"` / `"grlex"` / `"grevlex"` to [`zym_groebner::MonomialOrder`].
fn parse_order(order: &str) -> PyResult<zym_groebner::MonomialOrder> {
    match order {
        "lex" => Ok(zym_groebner::MonomialOrder::Lex),
        "grlex" => Ok(zym_groebner::MonomialOrder::GrLex),
        "grevlex" => Ok(zym_groebner::MonomialOrder::GRevLex),
        other => Err(value(format!(
            "order must be \"lex\", \"grlex\" or \"grevlex\", got {other:?}"
        ))),
    }
}

/// `zym.groebner(polys, vars, order="grevlex", mod_p=None)`.
#[pyfunction]
#[pyo3(signature = (polys, vars=None, order="grevlex", mod_p=None))]
fn groebner(
    py: Python<'_>,
    polys: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
    order: &str,
    mod_p: Option<u64>,
) -> PyResult<Py<PyAny>> {
    let order = parse_order(order)?;
    let (ctx, ids) = collect_shared(polys, "groebner() generators")?;
    // Traverse the caller's iterable before taking the arena lock: its
    // `__iter__`/`__next__` may re-enter this context.
    let var_items: Vec<Bound<'_, PyAny>> = match vars {
        Some(v) if !v.is_none() => v.try_iter()?.collect::<PyResult<_>>()?,
        _ => Vec::new(),
    };
    let var_ids = {
        let arena = ctx.read()?;
        let mut out = Vec::with_capacity(var_items.len());
        for item in &var_items {
            let sym = expr::coerce_symbol(&arena, &ctx, item)?;
            out.push(arena.intern_sym(RegionKind::Base, sym));
        }
        out
    };
    let basis_ctx = Arc::clone(&ctx);
    let basis = py.detach(move || -> PyResult<Vec<zym_core::ExprId>> {
        let arena = basis_ctx.read()?;
        match mod_p {
            Some(p) => {
                zym_groebner::groebner_basis_expr_fp_with_vars(&arena, &ids, &var_ids, order, p)
            }
            None => zym_groebner::groebner_basis_expr_with_vars(&arena, &ids, &var_ids, order),
        }
        .map_err(from_groebner)
    })?;
    let items: Vec<Py<PyAny>> = Python::attach(|py| {
        basis
            .into_iter()
            .map(|id| {
                Bound::new(py, PyExpr::new(Arc::clone(&ctx), id)).map(|b| b.into_any().unbind())
            })
            .collect::<PyResult<_>>()
    })?;
    Python::attach(|py| Ok(PyTuple::new(py, items)?.into_any().unbind()))
}

/// `zym.solve_system(polys, vars)` — exact zero-dimensional solutions.
#[pyfunction]
#[pyo3(signature = (polys, vars=None))]
fn solve_system(
    py: Python<'_>,
    polys: &Bound<'_, PyAny>,
    vars: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let (ctx, ids) = collect_shared(polys, "solve_system() equations")?;
    // Traverse the caller's iterable before taking the arena lock: its
    // `__iter__`/`__next__` may re-enter this context.
    let var_items: Vec<Bound<'_, PyAny>> = match vars {
        Some(v) if !v.is_none() => v.try_iter()?.collect::<PyResult<_>>()?,
        _ => Vec::new(),
    };
    let var_ids = {
        let arena = ctx.read()?;
        let mut out = Vec::with_capacity(var_items.len());
        for item in &var_items {
            let sym = expr::coerce_symbol(&arena, &ctx, item)?;
            out.push(arena.intern_sym(RegionKind::Base, sym));
        }
        out
    };
    let solve_ctx = Arc::clone(&ctx);
    let status = py.detach(move || -> PyResult<zym_groebner::SolveStatus> {
        let arena = solve_ctx.read()?;
        zym_groebner::solve_poly_system_expr(&arena, &ids, &var_ids).map_err(from_groebner)
    })?;
    let solutions = match status {
        zym_groebner::SolveStatus::ZeroDimensional(sols) => sols,
        zym_groebner::SolveStatus::Inconsistent => Vec::new(),
        zym_groebner::SolveStatus::PositiveDimensional => {
            return Err(value("system has infinitely many solutions"))
        }
        zym_groebner::SolveStatus::Unsupported => {
            return Err(value("system is not triangularly solvable"))
        }
    };
    Python::attach(|py| {
        let mut out: Vec<Py<PyAny>> = Vec::with_capacity(solutions.len());
        for sol in solutions {
            let items: Vec<Py<PyAny>> = sol
                .into_iter()
                .map(|id| {
                    Bound::new(py, PyExpr::new(Arc::clone(&ctx), id)).map(|b| b.into_any().unbind())
                })
                .collect::<PyResult<_>>()?;
            out.push(PyTuple::new(py, items)?.into_any().unbind());
        }
        Ok(PyTuple::new(py, out)?.into_any().unbind())
    })
}

// ----------------------------------------------------------------------
// Elementary functions, constants and SymPy-compatible constructors
// ----------------------------------------------------------------------

/// Context of the first `Expr` operand, else the process-wide default one.
fn operand_ctx(values: &[&Bound<'_, PyAny>]) -> Arc<CtxState> {
    values
        .iter()
        .find_map(|v| v.cast::<PyExpr>().ok().map(|e| Arc::clone(&e.get().ctx)))
        .unwrap_or_else(context::global_state)
}

/// Builds `kind(arg)` in the operand's context (or the default one).
fn unary_fun(obj: &Bound<'_, PyAny>, kind: FunKind) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[obj]);
    // All Python interaction (`__float__`, ...) happens before the lock.
    let pending = expr::prepare(&ctx, obj)?;
    let arena = ctx.read()?;
    let id = pending.mount(&arena)?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.fun(RegionKind::Base, kind, &[id]),
    ))
}

/// Declares one elementary function constructor.
macro_rules! fun_ctor {
    ($($rust:ident => $py:literal, $kind:ident);* $(;)?) => {
        $(
            #[pyfunction]
            #[pyo3(name = $py)]
            pub fn $rust(value: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
                unary_fun(value, FunKind::$kind)
            }
        )*
    };
}

fun_ctor!(
    py_sin => "sin", Sin;
    py_cos => "cos", Cos;
    py_tan => "tan", Tan;
    py_cot => "cot", Cot;
    py_sec => "sec", Sec;
    py_csc => "csc", Csc;
    py_exp => "exp", Exp;
    py_log => "log", Log;
    py_sqrt => "sqrt", Sqrt;
    py_abs => "Abs", Abs;
    py_sinh => "sinh", Sinh;
    py_cosh => "cosh", Cosh;
    py_tanh => "tanh", Tanh;
    py_asin => "asin", Asin;
    py_atan => "atan", Atan;
);

/// `ln(x)` — alias of `log(x)` (natural logarithm).
#[pyfunction]
#[pyo3(name = "ln")]
pub fn py_ln(value: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    unary_fun(value, FunKind::Log)
}

/// `abs_(x)` — alias of `Abs(x)` (also reachable through Python `abs()`).
#[pyfunction]
#[pyo3(name = "abs_")]
pub fn py_abs_underscore(value: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    unary_fun(value, FunKind::Abs)
}

/// `Add(*args)` — n-ary canonical sum.
#[pyfunction]
#[pyo3(name = "Add", signature = (*args))]
pub fn py_add(args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let items: Vec<Bound<'_, PyAny>> = args.iter().collect();
    let refs: Vec<&Bound<'_, PyAny>> = items.iter().collect();
    let ctx = operand_ctx(&refs);
    let pending = expr::prepare_all(&ctx, items.iter().cloned())?;
    let arena = ctx.read()?;
    let ids = expr::mount_all(&arena, &pending)?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.add(RegionKind::Base, &ids),
    ))
}

/// `Mul(*args)` — n-ary canonical product.
#[pyfunction]
#[pyo3(name = "Mul", signature = (*args))]
pub fn py_mul(args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let items: Vec<Bound<'_, PyAny>> = args.iter().collect();
    let refs: Vec<&Bound<'_, PyAny>> = items.iter().collect();
    let ctx = operand_ctx(&refs);
    let pending = expr::prepare_all(&ctx, items.iter().cloned())?;
    let arena = ctx.read()?;
    let ids = expr::mount_all(&arena, &pending)?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.mul(RegionKind::Base, &ids),
    ))
}

/// `Pow(base, exp)` — canonical power.
#[pyfunction]
#[pyo3(name = "Pow")]
pub fn py_pow(base: &Bound<'_, PyAny>, exp: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[base, exp]);
    let b = expr::prepare(&ctx, base)?;
    let e = expr::prepare(&ctx, exp)?;
    let arena = ctx.read()?;
    let b = b.mount(&arena)?;
    let e = e.mount(&arena)?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.pow(RegionKind::Base, b, e),
    ))
}

/// `Symbol(name, **assumptions)` in the default context.
#[pyfunction]
#[pyo3(name = "Symbol", signature = (name, **kwargs))]
pub fn py_symbol(name: &str, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<PyExpr> {
    let bits = context::assumptions_from_kwargs(kwargs)?;
    context::global_context().symbol_with_bits(name, bits)
}

/// `Eq(lhs, rhs)` — builds an `ExtKind::Relation(RelOp::Eq)` node.
#[pyfunction]
#[pyo3(name = "Eq")]
pub fn py_eq(lhs: &Bound<'_, PyAny>, rhs: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[lhs, rhs]);
    let l = expr::prepare(&ctx, lhs)?;
    let r = expr::prepare(&ctx, rhs)?;
    let arena = ctx.read()?;
    let l = l.mount(&arena)?;
    let r = r.mount(&arena)?;
    let id = arena.intern_ext(
        RegionKind::Base,
        ExtNode::new(ExtKind::Relation, RelOp::Eq as u16, 0, 0),
        &[l, r],
    );
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `_rel(lhs, rhs, "lt")` — build an `ExtKind::Relation` without evaluation.
///
/// Used by the `sympy_compat` relational constructors (`Ne`, `Lt`, ...).
#[pyfunction]
#[pyo3(name = "_rel")]
pub fn py_rel(lhs: &Bound<'_, PyAny>, rhs: &Bound<'_, PyAny>, op: &str) -> PyResult<PyExpr> {
    let rel = match op {
        "eq" | "==" => RelOp::Eq,
        "ne" | "!=" => RelOp::Ne,
        "lt" | "<" => RelOp::Lt,
        "le" | "<=" => RelOp::Le,
        "gt" | ">" => RelOp::Gt,
        "ge" | ">=" => RelOp::Ge,
        other => return Err(value(format!("unknown relation operator {other:?}"))),
    };
    let ctx = operand_ctx(&[lhs, rhs]);
    let l = expr::prepare(&ctx, lhs)?;
    let r = expr::prepare(&ctx, rhs)?;
    let arena = ctx.read()?;
    let l = l.mount(&arena)?;
    let r = r.mount(&arena)?;
    let id = arena.relation(RegionKind::Base, rel, l, r);
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `custom_fun("f", [x, y])` — an uninterpreted symbolic function call.
#[pyfunction]
#[pyo3(name = "custom_fun", signature = (name, args))]
pub fn py_custom_fun(name: &str, args: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    // A list/tuple holds the arguments; anything else is a single argument.
    let plain = if args.is_instance_of::<PyList>() || args.is_instance_of::<PyTuple>() {
        args.try_iter()?.collect::<PyResult<Vec<_>>>()?
    } else {
        vec![args.clone()]
    };
    let refs: Vec<&Bound<'_, PyAny>> = plain.iter().collect();
    let ctx = operand_ctx(&refs);
    let pending = expr::prepare_all(&ctx, plain.iter().cloned())?;
    let arena = ctx.read()?;
    let sym = ctx.symbol(&arena, name)?;
    let ids = expr::mount_all(&arena, &pending)?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.fun_custom(RegionKind::Base, sym, &ids),
    ))
}

/// `Integral(body, var[, lo, hi])` — inert integral node.
#[pyfunction]
#[pyo3(name = "Integral", signature = (body, var, lo=None, hi=None))]
pub fn py_integral(
    body: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    lo: Option<&Bound<'_, PyAny>>,
    hi: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[body, var]);
    let body = expr::prepare(&ctx, body)?;
    let lo = match lo {
        Some(o) => Some(expr::prepare(&ctx, o)?),
        None => None,
    };
    let hi = match hi {
        Some(o) => Some(expr::prepare(&ctx, o)?),
        None => None,
    };
    let arena = ctx.read()?;
    let body = body.mount(&arena)?;
    let sym = expr::coerce_symbol(&arena, &ctx, var)?;
    let var_expr = arena.intern_sym(RegionKind::Base, sym);
    let ext = ExtNode::new(ExtKind::Integral, 0, 0, 0);
    let id = match (&lo, &hi) {
        (Some(lo), Some(hi)) => {
            let lo = lo.mount(&arena)?;
            let hi = hi.mount(&arena)?;
            arena.intern_ext(RegionKind::Base, ext, &[body, var_expr, lo, hi])
        }
        (None, None) => arena.intern_ext(RegionKind::Base, ext, &[body, var_expr]),
        _ => return Err(value("Integral() takes both bounds or neither")),
    };
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `Sum(body, var, lo, hi)` — inert summation node.
#[pyfunction]
#[pyo3(name = "Sum")]
pub fn py_sum(
    body: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    lo: &Bound<'_, PyAny>,
    hi: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[body, var, lo, hi]);
    let body = expr::prepare(&ctx, body)?;
    let lo = expr::prepare(&ctx, lo)?;
    let hi = expr::prepare(&ctx, hi)?;
    let arena = ctx.read()?;
    let body = body.mount(&arena)?;
    let sym = expr::coerce_symbol(&arena, &ctx, var)?;
    let var_expr = arena.intern_sym(RegionKind::Base, sym);
    let lo = lo.mount(&arena)?;
    let hi = hi.mount(&arena)?;
    let id = arena.intern_ext(
        RegionKind::Base,
        ExtNode::new(ExtKind::Sum, 0, 0, 0),
        &[body, var_expr, lo, hi],
    );
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `Product(body, var, lo, hi)` — inert product node.
#[pyfunction]
#[pyo3(name = "Product")]
pub fn py_product(
    body: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    lo: &Bound<'_, PyAny>,
    hi: &Bound<'_, PyAny>,
) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[body, var, lo, hi]);
    let body = expr::prepare(&ctx, body)?;
    let lo = expr::prepare(&ctx, lo)?;
    let hi = expr::prepare(&ctx, hi)?;
    let arena = ctx.read()?;
    let body = body.mount(&arena)?;
    let sym = expr::coerce_symbol(&arena, &ctx, var)?;
    let var_expr = arena.intern_sym(RegionKind::Base, sym);
    let lo = lo.mount(&arena)?;
    let hi = hi.mount(&arena)?;
    let id = arena.intern_ext(
        RegionKind::Base,
        ExtNode::new(ExtKind::Product, 0, 0, 0),
        &[body, var_expr, lo, hi],
    );
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `Limit(body, var, point, dir="+-")` — inert limit node.
#[pyfunction]
#[pyo3(name = "Limit", signature = (body, var, point, dir="+-"))]
pub fn py_limit(
    body: &Bound<'_, PyAny>,
    var: &Bound<'_, PyAny>,
    point: &Bound<'_, PyAny>,
    dir: &str,
) -> PyResult<PyExpr> {
    let code = match dir {
        "+" => 1u16,
        "-" => 2u16,
        "+-" | "-+" | "both" => 0u16,
        other => {
            return Err(value(format!(
                "Limit() dir must be \"+\", \"-\" or \"+/-\", got {other:?}"
            )))
        }
    };
    let ctx = operand_ctx(&[body, var, point]);
    let body = expr::prepare(&ctx, body)?;
    let point = expr::prepare(&ctx, point)?;
    let arena = ctx.read()?;
    let body = body.mount(&arena)?;
    let sym = expr::coerce_symbol(&arena, &ctx, var)?;
    let var_expr = arena.intern_sym(RegionKind::Base, sym);
    let point = point.mount(&arena)?;
    let id = arena.intern_ext(
        RegionKind::Base,
        ExtNode::new(ExtKind::Limit, code, 0, 0),
        &[body, var_expr, point],
    );
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// `Order(arg)` — big-O order term.
#[pyfunction]
#[pyo3(name = "Order")]
pub fn py_order(arg: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    let ctx = operand_ctx(&[arg]);
    let arg = expr::prepare(&ctx, arg)?;
    let arena = ctx.read()?;
    let arg = arg.mount(&arena)?;
    let id = arena.intern_ext(
        RegionKind::Base,
        ExtNode::new(ExtKind::Order, 0, 0, 0),
        &[arg],
    );
    Ok(PyExpr::new(Arc::clone(&ctx), id))
}

/// Records the requested decimal precision of a `Float` leaf.
#[pyfunction]
#[pyo3(name = "_set_float_dps")]
pub fn py_set_float_dps(expr: &PyExpr, dps: u32) {
    expr.ctx.set_float_dps(expr.id, dps);
}

/// Rebuilds a constant leaf from its [`zym_core::ConstId`] (`Expr.func`).
#[pyfunction]
#[pyo3(name = "_const_from_id", signature = (cid, *args))]
pub fn py_const_from_id(cid: u16, args: &Bound<'_, PyTuple>) -> PyResult<PyExpr> {
    let _ = args;
    let ctx = context::global_state();
    let arena = ctx.read()?;
    let id = zym_core::ConstId::from_u16(cid).ok_or_else(|| value("invalid constant id"))?;
    Ok(PyExpr::new(
        Arc::clone(&ctx),
        arena.const_in_region(RegionKind::Base, id),
    ))
}

pyo3::create_exception!(
    zym,
    NonInvertibleMatrixError,
    pyo3::exceptions::PyValueError,
    "The matrix is singular or not of full rank."
);

#[pymodule]
fn _zym(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add(
        "NonInvertibleMatrixError",
        m.py().get_type::<NonInvertibleMatrixError>(),
    )?;
    m.add_class::<PyExpr>()?;
    m.add_class::<Context>()?;
    m.add_class::<context::AssumptionGuard>()?;
    m.add_class::<compiled::CompiledProgram>()?;
    m.add_class::<compiled::SweepSession>()?;
    m.add_class::<matrix::PyMatrix>()?;
    m.add_class::<matrix::PyIntMatrix>()?;
    m.add_class::<circuit::PyNetlist>()?;
    m.add_class::<circuit::PyAcPlan>()?;
    m.add_class::<circuit::PyNonlinearNetlist>()?;
    m.add_class::<circuit::PyNonlinearDcPlan>()?;
    m.add_class::<circuit::PyCoupledDcAcAdjointPlan>()?;
    m.add_class::<circuit::PyNoisePlan>()?;
    m.add_class::<circuit::PyNonlinearTransientPlan>()?;
    m.add_class::<circuit::PyHarmonicBalancePlan>()?;
    m.add_class::<circuit::PyTwoToneHbPlan>()?;
    m.add_class::<circuit::PyShootingPssPlan>()?;
    m.add_class::<circuit::PyHbPacPlan>()?;
    m.add_class::<circuit::PyAutonomousHbPlan>()?;
    m.add_class::<circuit::PyHbPnoisePlan>()?;
    m.add_class::<circuit::PyAutonomousPnoisePlan>()?;
    m.add_class::<circuit::PySpiceCircuit>()?;
    m.add_class::<approx::PyApproxConfig>()?;
    m.add_class::<approx::PyPelgromParams>()?;
    m.add_class::<approx::PySensitivityEntry>()?;
    m.add_class::<approx::PyDroppedTerm>()?;
    m.add_class::<approx::PyApproxReport>()?;
    m.add_class::<approx::PyAnalogIcApproxResult>()?;
    m.add_class::<approx::PyPowerSsaApproxResult>()?;
    m.add_class::<approx::PyOscLeesonApproxResult>()?;
    m.add_class::<approx::PyRfIip3ApproxResult>()?;
    m.add_class::<approx::PyLoopStabilityApproxResult>()?;
    m.add_class::<approx::PySwitchedCapApproxResult>()?;
    m.add_class::<approx::PyDesignVar>()?;
    m.add_class::<approx::PySpecTarget>()?;
    m.add_class::<approx::PySizingConfig>()?;
    m.add_class::<approx::PySymbolicInitStep>()?;
    m.add_class::<approx::PySizingMetricResult>()?;
    m.add_class::<approx::PySizingResult>()?;
    m.add_class::<dae::PyParamBinding>()?;
    m.add_class::<dae::PyKernelTemplateDef>()?;
    m.add_class::<dae::PyDaeBuilder>()?;
    m.add_class::<dae::PyDaeModel>()?;

    m.add_function(wrap_pyfunction!(symbols, m)?)?;
    m.add_function(wrap_pyfunction!(parse, m)?)?;
    m.add_function(wrap_pyfunction!(parse_latex, m)?)?;
    m.add_function(wrap_pyfunction!(default_context, m)?)?;
    m.add_function(wrap_pyfunction!(simplify_batch, m)?)?;
    m.add_function(wrap_pyfunction!(groebner, m)?)?;
    m.add_function(wrap_pyfunction!(solve_system, m)?)?;
    m.add_function(wrap_pyfunction!(compiled::compile, m)?)?;
    m.add_function(wrap_pyfunction!(circuit::parse_spice, m)?)?;
    m.add_function(wrap_pyfunction!(expr::parallel, m)?)?;
    m.add_function(wrap_pyfunction!(expr::py_float, m)?)?;
    m.add_function(wrap_pyfunction!(expr::py_rational, m)?)?;
    m.add_function(wrap_pyfunction!(expr::py_integer, m)?)?;
    m.add_function(wrap_pyfunction!(py_sin, m)?)?;
    m.add_function(wrap_pyfunction!(py_cos, m)?)?;
    m.add_function(wrap_pyfunction!(py_tan, m)?)?;
    m.add_function(wrap_pyfunction!(py_cot, m)?)?;
    m.add_function(wrap_pyfunction!(py_sec, m)?)?;
    m.add_function(wrap_pyfunction!(py_csc, m)?)?;
    m.add_function(wrap_pyfunction!(py_exp, m)?)?;
    m.add_function(wrap_pyfunction!(py_log, m)?)?;
    m.add_function(wrap_pyfunction!(py_ln, m)?)?;
    m.add_function(wrap_pyfunction!(py_sqrt, m)?)?;
    m.add_function(wrap_pyfunction!(py_abs, m)?)?;
    m.add_function(wrap_pyfunction!(py_abs_underscore, m)?)?;
    m.add_function(wrap_pyfunction!(py_sinh, m)?)?;
    m.add_function(wrap_pyfunction!(py_cosh, m)?)?;
    m.add_function(wrap_pyfunction!(py_tanh, m)?)?;
    m.add_function(wrap_pyfunction!(py_asin, m)?)?;
    m.add_function(wrap_pyfunction!(py_atan, m)?)?;
    m.add_function(wrap_pyfunction!(py_add, m)?)?;
    m.add_function(wrap_pyfunction!(py_mul, m)?)?;
    m.add_function(wrap_pyfunction!(py_pow, m)?)?;
    m.add_function(wrap_pyfunction!(py_symbol, m)?)?;
    m.add_function(wrap_pyfunction!(py_eq, m)?)?;
    m.add_function(wrap_pyfunction!(py_custom_fun, m)?)?;
    m.add_function(wrap_pyfunction!(py_const_from_id, m)?)?;
    m.add_function(wrap_pyfunction!(py_set_float_dps, m)?)?;
    m.add_function(wrap_pyfunction!(poly::poly_all_coeffs, m)?)?;
    m.add_function(wrap_pyfunction!(poly::poly_extract, m)?)?;
    m.add_function(wrap_pyfunction!(poly::poly_nroots, m)?)?;
    m.add_function(wrap_pyfunction!(poly::poly_nroots_mp, m)?)?;
    m.add_function(wrap_pyfunction!(poly::factor_list, m)?)?;
    m.add_function(wrap_pyfunction!(py_integral, m)?)?;
    m.add_function(wrap_pyfunction!(py_sum, m)?)?;
    m.add_function(wrap_pyfunction!(py_product, m)?)?;
    m.add_function(wrap_pyfunction!(py_limit, m)?)?;
    m.add_function(wrap_pyfunction!(py_order, m)?)?;
    m.add_function(wrap_pyfunction!(py_rel, m)?)?;
    m.add_function(wrap_pyfunction!(circuit::sag_simplify, m)?)?;
    m.add_function(wrap_pyfunction!(circuit::asymptotic_dominant, m)?)?;
    m.add_function(wrap_pyfunction!(circuit::conversion_gain, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_analog_ic, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_analog_ic_from_plans, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_power_ssa, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_power_ssa_from_plan, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_osc_leeson, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_osc_leeson_from_plan, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_rf_iip3, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_rf_iip3_from_plan, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_loop_stability, m)?)?;
    m.add_function(wrap_pyfunction!(
        approx::approx_loop_stability_from_plan,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(approx::approx_switched_cap, m)?)?;
    m.add_function(wrap_pyfunction!(approx::approx_switched_cap_from_plans, m)?)?;
    m.add_function(wrap_pyfunction!(approx::extract_device_taylor3_at_dc, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_analog_ic, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_analog_ic_from_plans, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_power_converter, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_power_converter_from_plan, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_osc_leeson, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_osc_leeson_from_plan, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_rf_iip3, m)?)?;
    m.add_function(wrap_pyfunction!(approx::size_rf_iip3_from_plan, m)?)?;
    m.add("CANCEL_MAX_OPS", zym_rules::CANCEL_MAX_OPS)?;
    m.add("CANCEL_MAX_TERMS", zym_rules::CANCEL_MAX_TERMS)?;

    // Common constants as expressions in the default context.
    let py = m.py();
    let ctx = context::global_state();
    {
        let arena = ctx.read()?;
        let consts = [
            ("pi", arena.pi()),
            ("E", arena.euler_e()),
            ("I", arena.imag_i()),
            ("oo", arena.infinity()),
            ("neg_oo", arena.neg_infinity()),
            ("nan", arena.nan()),
            ("zoo", arena.zoo()),
        ];
        for (name, id) in consts {
            let obj = Bound::new(py, PyExpr::new(Arc::clone(&ctx), id))?;
            m.add(name, obj)?;
        }
    }
    // Silence the unused-import lints for helpers used by feature-gated paths.
    let _ = (PyList::empty(py), type_err(""));
    Ok(())
}
