//! The [`PyExpr`] symbolic expression object.
//!
//! An expression is a cheap `(Arc<Context>, ExprId)` pair: the arena is
//! hash-consed, so `a == b` is an id comparison and `hash(a)` is the node's
//! content hash. Operators accept Python `int` (arbitrary precision),
//! `float`, `fractions.Fraction` and the `zym.Rational` / `zym.Float`
//! constructors.
//!
//! Heavy rewrites (simplification, calculus, Gröbner, circuit folding) run
//! with the GIL released: the arena handle is cloned into a `Send` closure
//! that takes the lock inside, which keeps the interpreter free while the
//! engine works.

use std::sync::Arc;

use malachite_nz::integer::Integer;
use pyo3::basic::CompareOp;
use pyo3::prelude::*;
use pyo3::types::{
    PyAny, PyBool, PyComplex, PyComplexMethods, PyDict, PyFloat, PyInt, PyString, PyTuple,
};
use zym_core::{
    Arena, BigVal, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, RelOp, SymbolId,
};

use crate::context::{Context, CtxState};
use crate::error::{from_jit, runtime, type_err, value};

/// A symbolic expression bound to its [`Context`].
#[pyclass(name = "Expr", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyExpr {
    pub(crate) ctx: Arc<CtxState>,
    pub(crate) id: ExprId,
}

impl PyExpr {
    pub(crate) fn new(ctx: Arc<CtxState>, id: ExprId) -> Self {
        Self { ctx, id }
    }

    pub(crate) fn state(&self) -> &Arc<CtxState> {
        &self.ctx
    }

    pub(crate) fn id(&self) -> ExprId {
        self.id
    }

    /// Numeric `(re, im)` of a ground expression without requiring `&self`.
    fn numeric_pair(ctx: &Arc<CtxState>, id: ExprId) -> PyResult<Option<(f64, f64)>> {
        let arena = ctx.read()?;
        if !zym_rules::free_symbols(&arena, id).is_empty() {
            return Ok(None);
        }
        let program = zym_jit::compile_multi(&arena, &[id], &[], &[]).map_err(from_jit)?;
        drop(arena);
        let mut out = [[0.0f64; 2]; 1];
        {
            let mut cols: [&mut [[f64; 2]]; 1] = [&mut out];
            program
                .eval_multi_complex_aos_into(&[], &[], &mut cols)
                .map_err(from_jit)?;
        }
        Ok(Some((out[0][0], out[0][1])))
    }

    /// Exact arbitrary-precision value of a numeric leaf, when available.
    fn exact_bigfloat(ctx: &Arc<CtxState>, id: ExprId) -> Option<zym_core::BigFloat> {
        let arena = ctx.read().ok()?;
        if let Some(value) = arena.bigfloat_of(id) {
            return Some(value.clone());
        }
        if let Some(value) = arena.float_value(id) {
            return Some(zym_core::BigFloat::from_f64(value, 53));
        }
        let kind = if id.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        arena
            .const_coeff(id)
            .map(|coeff| zym_core::BigFloat::from_coeff8(coeff, arena.big_for(kind), 256))
    }

    /// Expression id of the right-hand operand, coercing numbers and SymPy.
    fn other_id(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Option<ExprId>> {
        if let Ok(expr) = other.cast::<PyExpr>() {
            let expr = expr.get();
            if !Arc::ptr_eq(&self.ctx, &expr.ctx) {
                return Err(value(
                    "cannot compare expressions from different zym.Context instances",
                ));
            }
            return Ok(Some(expr.id));
        }
        if let Ok(pending) = prepare(&self.ctx, other) {
            let arena = self.ctx.read()?;
            return Ok(pending.mount(&arena).ok());
        }
        foreign_sympy_id(py, &self.ctx, other)
    }

    fn compare_numeric(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: CompareOp,
    ) -> PyResult<Py<PyAny>> {
        // Exact arbitrary-precision comparison first: a BigFloat magnitude
        // such as `1e-616` must not underflow through binary64 before `<= 0`.
        let Some(rhs_id) = self.other_id(py, other)? else {
            return Ok(py.NotImplemented());
        };
        if let (Some(left), Some(right)) = (
            Self::exact_bigfloat(&self.ctx, self.id),
            Self::exact_bigfloat(&self.ctx, rhs_id),
        ) {
            let ordering = if left.is_nan() || right.is_nan() {
                None
            } else {
                Some(left.cmp(&right))
            };
            let result = match ordering {
                None => matches!(op, CompareOp::Ne),
                Some(ordering) => match op {
                    CompareOp::Lt => ordering.is_lt(),
                    CompareOp::Le => ordering.is_le(),
                    CompareOp::Gt => ordering.is_gt(),
                    CompareOp::Ge => ordering.is_ge(),
                    CompareOp::Eq => ordering.is_eq(),
                    CompareOp::Ne => ordering.is_ne(),
                },
            };
            return Ok(PyBool::new(py, result).to_owned().into_any().unbind());
        }
        let left_numeric = Self::numeric_pair(&self.ctx, self.id)?;
        let right_numeric = Self::numeric_pair(&self.ctx, rhs_id)?;
        if let (Some((left_re, left_im)), Some((right_re, right_im))) =
            (left_numeric, right_numeric)
        {
            if left_im != 0.0 || right_im != 0.0 {
                return Err(type_err(
                    "ordering comparisons require real numeric expressions",
                ));
            }
            let result = match op {
                CompareOp::Lt => left_re < right_re,
                CompareOp::Le => left_re <= right_re,
                CompareOp::Gt => left_re > right_re,
                CompareOp::Ge => left_re >= right_re,
                CompareOp::Eq => left_re == right_re,
                CompareOp::Ne => left_re != right_re,
            };
            return Ok(PyBool::new(py, result).to_owned().into_any().unbind());
        }
        // A symbolic (or not-yet-decidable) comparison becomes a genuine
        // `ExtKind::Relation` expression instead of raising `TypeError`.
        let rel = match op {
            CompareOp::Lt => RelOp::Lt,
            CompareOp::Le => RelOp::Le,
            CompareOp::Gt => RelOp::Gt,
            CompareOp::Ge => RelOp::Ge,
            CompareOp::Eq => RelOp::Eq,
            CompareOp::Ne => RelOp::Ne,
        };
        let arena = self.ctx.read()?;
        let id = arena.relation(RegionKind::Base, rel, self.id, rhs_id);
        drop(arena);
        Ok(Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))?
            .into_any()
            .unbind())
    }
}

// ----------------------------------------------------------------------
// Numeric coercion
// ----------------------------------------------------------------------

/// Interns an arbitrary-precision Python integer (already rendered as a
/// decimal string) as an exact `Int` node.
fn big_int_from_str(arena: &Arena, text: &str) -> PyResult<ExprId> {
    let big = arena.big_for(RegionKind::Base);
    let value = integer_from_str(text)?;
    let coeff = Coeff8::demote(
        BigVal::from_parts(value, Integer::from(1u32)).ok_or_else(|| value_zero())?,
        big,
    );
    Ok(arena.intern_int(RegionKind::Base, coeff))
}

fn value_zero() -> PyErr {
    value("rational with a zero denominator")
}

fn integer_from_str(text: &str) -> PyResult<Integer> {
    let trimmed = text.trim();
    trimmed
        .parse::<Integer>()
        .map_err(|_| value(format!("cannot interpret {trimmed:?} as an integer")))
}

/// Interns `num / den` exactly.
fn rational_from_str(arena: &Arena, num: &str, den: &str) -> PyResult<ExprId> {
    let big = arena.big_for(RegionKind::Base);
    let n = integer_from_str(num)?;
    let d = integer_from_str(den)?;
    let coeff = Coeff8::demote(BigVal::from_parts(n, d).ok_or_else(value_zero)?, big);
    Ok(arena.intern_int(RegionKind::Base, coeff))
}

/// A Python value converted to an expression *representation* without holding
/// the arena lock.
///
/// Two-phase coercion exists because `extract::<f64>()` calls `__float__`,
/// `getattr("numerator")` calls `__getattr__`, and `str()` calls `__str__`:
/// user code that itself needs `ctx.write()` would deadlock against a held
/// `ctx.read()`. Callers must run [`prepare`] first and only then acquire the
/// arena lock to [`mount`](Coerced::mount) the value.
pub(crate) enum Coerced {
    Existing(ExprId),
    Int(i64),
    BigInt(String),
    Rational(String, String),
    Float(f64),
    Complex(f64, f64),
}

impl Coerced {
    /// Interns the prepared value; performs no Python calls.
    pub(crate) fn mount(&self, arena: &Arena) -> PyResult<ExprId> {
        match self {
            Coerced::Existing(id) => Ok(*id),
            Coerced::Int(v) => Ok(arena.int(RegionKind::Base, *v)),
            Coerced::BigInt(text) => big_int_from_str(arena, text),
            Coerced::Rational(num, den) => rational_from_str(arena, num, den),
            Coerced::Float(v) => Ok(arena.float(RegionKind::Base, *v)),
            Coerced::Complex(re, im) => {
                let real = arena.float(RegionKind::Base, *re);
                if *im == 0.0 {
                    return Ok(real);
                }
                let imag = arena.float(RegionKind::Base, *im);
                let term = arena.mul(RegionKind::Base, &[arena.imag_i(), imag]);
                Ok(arena.add(RegionKind::Base, &[real, term]))
            }
        }
    }
}

/// Converts a Python object into a [`Coerced`] value.
///
/// Accepts `Expr` (same context), `bool`/`int` (any size), `float`, and any
/// object exposing integer `numerator` / `denominator` attributes such as
/// `fractions.Fraction`. Every Python callback happens here, before any arena
/// lock is acquired.
pub(crate) fn prepare(ctx: &Arc<CtxState>, obj: &Bound<'_, PyAny>) -> PyResult<Coerced> {
    if let Ok(expr) = obj.cast::<PyExpr>() {
        let expr = expr.get();
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(value(
                "cannot combine expressions from different zym.Context instances",
            ));
        }
        return Ok(Coerced::Existing(expr.id));
    }
    if obj.is_instance_of::<PyInt>() {
        if let Ok(v) = obj.extract::<i64>() {
            return Ok(Coerced::Int(v));
        }
        let text = obj.str()?.to_string();
        return Ok(Coerced::BigInt(text));
    }
    // `fractions.Fraction` and friends: exact numerator / denominator pair.
    // This must run *before* the `f64` extraction, otherwise `Fraction(1, 3)`
    // would silently become an inexact `float` leaf.
    if let (Ok(num), Ok(den)) = (obj.getattr("numerator"), obj.getattr("denominator")) {
        if num.is_instance_of::<PyInt>() && den.is_instance_of::<PyInt>() {
            let n = num.str()?.to_string();
            let d = den.str()?.to_string();
            return Ok(Coerced::Rational(n, d));
        }
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Coerced::Float(v));
    }
    if let Ok(value) = obj.cast::<PyComplex>() {
        return Ok(Coerced::Complex(value.real(), value.imag()));
    }
    if is_sympy_object(obj)? {
        if let Some(id) = foreign_sympy_id(obj.py(), ctx, obj)? {
            return Ok(Coerced::Existing(id));
        }
    }
    Err(type_err(format!(
        "expected zym.Expr, int, float or Fraction, got {}",
        obj.get_type().name()?
    )))
}

/// True when `obj` is an instance of a real SymPy class (duck-typed by module).
pub(crate) fn is_sympy_object(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    let module: String = obj.get_type().getattr("__module__")?.extract()?;
    Ok(module == "sympy" || module.starts_with("sympy."))
}

/// Converts a foreign SymPy expression into this context, if it is one.
///
/// The conversion is lazy: the bridge imports SymPy only when a caller actually
/// hands a SymPy object to a Zym comparison. Pure-Zym code never pays for it.
pub(crate) fn foreign_sympy_id(
    py: Python<'_>,
    ctx: &Arc<CtxState>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Option<ExprId>> {
    if !is_sympy_object(obj)? {
        return Ok(None);
    }
    let bridge = py.import("zym.sympy_bridge")?;
    let converted = bridge.getattr("from_sympy")?.call1((obj.clone(),))?;
    let Ok(expr) = converted.cast::<PyExpr>() else {
        return Ok(None);
    };
    let expr = expr.get();
    if !Arc::ptr_eq(&expr.ctx, ctx) {
        return Ok(None);
    }
    Ok(Some(expr.id))
}

/// Prepares every item before the caller acquires an arena lock.
pub(crate) fn prepare_all<'py>(
    ctx: &Arc<CtxState>,
    items: impl IntoIterator<Item = Bound<'py, PyAny>>,
) -> PyResult<Vec<Coerced>> {
    items.into_iter().map(|item| prepare(ctx, &item)).collect()
}

/// Mounts every prepared item under one lock.
pub(crate) fn mount_all(arena: &Arena, items: &[Coerced]) -> PyResult<Vec<ExprId>> {
    items.iter().map(|item| item.mount(arena)).collect()
}

/// Resolves a symbol argument given either as an `Expr` or as a name.
pub(crate) fn coerce_symbol(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    obj: &Bound<'_, PyAny>,
) -> PyResult<SymbolId> {
    if let Ok(expr) = obj.cast::<PyExpr>() {
        let expr = expr.get();
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(value(
                "cannot combine expressions from different zym.Context instances",
            ));
        }
        return expr_symbol(arena, expr.id);
    }
    if let Ok(name) = obj.extract::<String>() {
        return Ok(arena.symbol(&name));
    }
    Err(type_err("expected a symbol expression or a symbol name"))
}

/// Extracts the `SymbolId` of a `Sym` expression.
pub(crate) fn expr_symbol(arena: &Arena, id: ExprId) -> PyResult<SymbolId> {
    if arena.op(id) == Op::Sym {
        Ok(SymbolId(arena.node(id).payload))
    } else {
        Err(value("expected a single symbol"))
    }
}

/// `a / b` in canonical form (`a * b^-1`).
fn div_expr(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    // SymPy distinguishes `0/0 = nan` from `c/0 = zoo`; the core canonical
    // form maps both to NaN, so the Python surface fixes the non-zero case.
    if arena.op(b) == Op::Zero {
        return if arena.op(a) == Op::Zero {
            arena.nan()
        } else {
            arena.zoo()
        };
    }
    let inv = arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, -1));
    arena.mul(RegionKind::Base, &[a, inv])
}

/// Exact structural replacement over a DAG, applied bottom-up once per node.
///
/// Thin wrapper over the shared `zym-rules` engine helper so Rust, Python and
/// Wasm all run the same traversal.
pub(crate) fn xreplace_dag(arena: &Arena, root: ExprId, pairs: &[(ExprId, ExprId)]) -> ExprId {
    zym_rules::xreplace(arena, RegionKind::Base, root, pairs)
}

/// Node-kind test used by `Expr.has(TypeName)`.
fn node_matches_kind(arena: &Arena, id: ExprId, kind: &str) -> bool {
    match kind {
        "Add" => arena.op(id) == Op::Add,
        "Mul" => arena.op(id) == Op::Mul,
        "Pow" => arena.op(id) == Op::Pow,
        "Symbol" => arena.op(id) == Op::Sym,
        "Integer" => arena.op(id) == Op::Int,
        "Rational" => matches!(arena.op(id), Op::Int | Op::Rat),
        "Float" => arena
            .ext_of(id)
            .map(|ext| ext.kind == ExtKind::Float)
            .unwrap_or(false),
        "Number" => {
            matches!(arena.op(id), Op::Zero | Op::Int | Op::Rat)
                || arena
                    .ext_of(id)
                    .map(|ext| ext.kind == ExtKind::Float)
                    .unwrap_or(false)
        }
        "Function" => arena.op(id) == Op::Fun,
        "Relation" => arena
            .ext_of(id)
            .map(|ext| ext.kind == ExtKind::Relation)
            .unwrap_or(false),
        "Eq" | "Ne" | "Lt" | "Le" | "Gt" | "Ge" => arena
            .ext_of(id)
            .map(|ext| {
                ext.kind == ExtKind::Relation
                    && RelOp::from_u16(ext.sub) == Some(relation_kind(kind))
            })
            .unwrap_or(false),
        "Limit" | "Integral" | "Sum" | "Product" | "Order" => arena
            .ext_of(id)
            .map(|ext| {
                matches!(
                    (kind, ext.kind),
                    ("Limit", ExtKind::Limit)
                        | ("Integral", ExtKind::Integral)
                        | ("Sum", ExtKind::Sum)
                        | ("Product", ExtKind::Product)
                        | ("Order", ExtKind::Order)
                )
            })
            .unwrap_or(false),
        name => arena
            .fun_kind(id)
            .map(|k| fun_kind_name(k) == name)
            .unwrap_or(false),
    }
}

fn relation_kind(name: &str) -> RelOp {
    match name {
        "Ne" => RelOp::Ne,
        "Lt" => RelOp::Lt,
        "Le" => RelOp::Le,
        "Gt" => RelOp::Gt,
        "Ge" => RelOp::Ge,
        _ => RelOp::Eq,
    }
}

/// Conservative tri-state `is_real`.
fn infer_real(arena: &Arena, id: ExprId) -> Option<bool> {
    match arena.ask(id, zym_core::Predicate::Real) {
        zym_core::Tri::True => return Some(true),
        zym_core::Tri::False => return Some(false),
        zym_core::Tri::Unknown => {}
    }
    if arena.const_coeff(id).is_some() {
        return Some(true);
    }
    match arena.const_id(id) {
        Some(
            zym_core::ConstId::Pi
            | zym_core::ConstId::E
            | zym_core::ConstId::EulerGamma
            | zym_core::ConstId::Catalan
            | zym_core::ConstId::GoldenRatio,
        ) => Some(true),
        Some(zym_core::ConstId::NaN) => None,
        Some(
            zym_core::ConstId::I
            | zym_core::ConstId::Infinity
            | zym_core::ConstId::NegInfinity
            | zym_core::ConstId::Zoo,
        ) => Some(false),
        None => match arena.op(id) {
            Op::Sym => None,
            Op::Add => {
                let mut unknown = false;
                for &c in arena.children_of(id) {
                    match infer_real(arena, c) {
                        Some(false) => return Some(false),
                        Some(true) => {}
                        None => unknown = true,
                    }
                }
                if unknown {
                    None
                } else {
                    Some(true)
                }
            }
            Op::Mul => {
                let mut unknown = false;
                let mut any_false = false;
                for &c in arena.children_of(id) {
                    match infer_real(arena, c) {
                        Some(false) => any_false = true,
                        Some(true) => {}
                        None => unknown = true,
                    }
                }
                if any_false {
                    // `I * x` is only real when x is zero, so leave it open.
                    if unknown {
                        None
                    } else {
                        Some(false)
                    }
                } else if unknown {
                    None
                } else {
                    Some(true)
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 && infer_real(arena, ch[0]) == Some(true) {
                    if let Some(c) = arena.coeff_of(ch[1]) {
                        let kind = if ch[1].is_scratch() {
                            RegionKind::Scratch
                        } else {
                            RegionKind::Base
                        };
                        if arena.coeff_is_integer(kind, c) {
                            return Some(true);
                        }
                    }
                }
                None
            }
            // Abs of a real *or* complex value is real; keep None only when
            // the argument itself is unknown.
            Op::Fun => match arena.fun_kind(id) {
                Some(FunKind::Abs) => {
                    let ch = arena.children_of(id);
                    ch.first().map(|_| true)
                }
                _ => None,
            },
            _ => None,
        },
    }
}

fn numeric_leaf_id(arena: &Arena, id: ExprId) -> bool {
    arena.coeff_of(id).is_some()
        || matches!(
            arena.ext_of(id).map(|e| e.kind),
            Some(ExtKind::Float | ExtKind::BigFloat)
        )
}

fn to_bigfloat(arena: &Arena, id: ExprId, prec: u32) -> Option<zym_core::BigFloat> {
    if let Some(bf) = arena.bigfloat_of(id) {
        return Some(bf.round(prec));
    }
    if let Some(v) = arena.float_value(id) {
        return Some(zym_core::BigFloat::from_f64(v, prec));
    }
    let c = arena.coeff_of(id)?;
    let kind = if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    };
    let _ = kind;
    Some(zym_core::BigFloat::from_coeff8(
        c,
        arena.big_of_coeff(c),
        prec,
    ))
}

/// Structural equality with numeric cross-kind comparison for floats.
fn exprs_equal(arena: &Arena, a: ExprId, b: ExprId) -> bool {
    if a == b {
        return true;
    }
    if !numeric_leaf_id(arena, a) || !numeric_leaf_id(arena, b) {
        return false;
    }
    let a_bf = arena.bigfloat_of(a).map(|v| v.prec);
    let b_bf = arena.bigfloat_of(b).map(|v| v.prec);
    if a_bf.is_none() && b_bf.is_none() {
        // Canonical exact leaves are interned by value.
        return false;
    }
    let prec = a_bf.unwrap_or(53).max(b_bf.unwrap_or(53)).max(53);
    match (to_bigfloat(arena, a, prec), to_bigfloat(arena, b, prec)) {
        (Some(x), Some(y)) => x.val == y.val,
        _ => false,
    }
}

/// SymPy's sign predicates for the non-finite / non-real constants.
///
/// `I`, `oo`, `-oo` and `zoo` answer `False` for every sign predicate;
/// `nan` answers `None`. `None` here means "use the normal engine path".
fn sympy_special_sign(arena: &Arena, id: ExprId) -> Option<Option<bool>> {
    match arena.const_id(id) {
        Some(zym_core::ConstId::NaN) => Some(None),
        Some(
            zym_core::ConstId::I
            | zym_core::ConstId::Infinity
            | zym_core::ConstId::NegInfinity
            | zym_core::ConstId::Zoo,
        ) => Some(Some(false)),
        _ => None,
    }
}

fn tri_pred(arena: &Arena, id: ExprId, pred: zym_core::Predicate) -> Option<bool> {
    match arena.ask(id, pred) {
        zym_core::Tri::True => Some(true),
        zym_core::Tri::False => Some(false),
        zym_core::Tri::Unknown => None,
    }
}

/// Free symbols with SymPy's binding rules.
///
/// `Sum` / `Product` / `Limit` exclude their bound variable; `Integral`
/// deliberately keeps it (SymPy 1.14 `Integral(x, x).free_symbols == {x}`).
fn scoped_free_symbols(arena: &Arena, root: ExprId) -> Vec<SymbolId> {
    fn bound_key(bound: &[SymbolId]) -> u64 {
        let mut ids: Vec<u32> = bound.iter().map(|s| s.0).collect();
        ids.sort_unstable();
        ids.iter().fold(0xcbf29ce484222325u64, |h, &v| {
            (h ^ u64::from(v)).wrapping_mul(0x100000001b3)
        })
    }
    fn walk(
        arena: &Arena,
        id: ExprId,
        bound: &mut Vec<SymbolId>,
        memo: &mut std::collections::HashMap<(ExprId, u64), Vec<SymbolId>>,
    ) -> Vec<SymbolId> {
        let key = (id, bound_key(bound));
        if let Some(hit) = memo.get(&key) {
            return hit.clone();
        }
        let mut out: Vec<SymbolId> = Vec::new();
        fn push(bound: &[SymbolId], out: &mut Vec<SymbolId>, sym: SymbolId) {
            if !bound.contains(&sym) && !out.contains(&sym) {
                out.push(sym);
            }
        }
        let node = arena.node(id);
        match node.op() {
            Op::Sym => push(bound, &mut out, SymbolId(node.payload)),
            Op::Ext => match arena.ext_of(id).map(|e| e.kind) {
                Some(ExtKind::Sum | ExtKind::Product) => {
                    let ch = arena.children_of(id);
                    if ch.len() == 4 {
                        let var = SymbolId(arena.node(ch[1]).payload);
                        bound.push(var);
                        for ns in walk(arena, ch[0], bound, memo) {
                            push(bound, &mut out, ns);
                        }
                        bound.pop();
                        for &side in &ch[2..] {
                            for ns in walk(arena, side, bound, memo) {
                                push(bound, &mut out, ns);
                            }
                        }
                    }
                }
                Some(ExtKind::Limit) => {
                    let ch = arena.children_of(id);
                    if ch.len() == 3 {
                        let var = SymbolId(arena.node(ch[1]).payload);
                        bound.push(var);
                        for ns in walk(arena, ch[0], bound, memo) {
                            push(bound, &mut out, ns);
                        }
                        bound.pop();
                        for ns in walk(arena, ch[2], bound, memo) {
                            push(bound, &mut out, ns);
                        }
                    }
                }
                Some(ExtKind::Integral) => {
                    let ch = arena.children_of(id);
                    if ch.len() == 4 {
                        // A definite integral binds its variable in SymPy;
                        // the indefinite form keeps it in `free_symbols`.
                        let var = SymbolId(arena.node(ch[1]).payload);
                        bound.push(var);
                        for ns in walk(arena, ch[0], bound, memo) {
                            push(bound, &mut out, ns);
                        }
                        bound.pop();
                        for &side in &ch[2..] {
                            for ns in walk(arena, side, bound, memo) {
                                push(bound, &mut out, ns);
                            }
                        }
                    } else {
                        for &child in arena.children_of(id) {
                            for ns in walk(arena, child, bound, memo) {
                                push(bound, &mut out, ns);
                            }
                        }
                    }
                }
                _ => {
                    for &child in arena.children_of(id) {
                        for ns in walk(arena, child, bound, memo) {
                            push(bound, &mut out, ns);
                        }
                    }
                }
            },
            _ => {
                for &child in arena.children_of(id) {
                    for ns in walk(arena, child, bound, memo) {
                        push(bound, &mut out, ns);
                    }
                }
            }
        }
        memo.insert(key, out.clone());
        out
    }
    let mut bound = Vec::new();
    let mut memo = std::collections::HashMap::new();
    let mut out = walk(arena, root, &mut bound, &mut memo);
    out.sort_by_key(|s| arena.symbols.name(*s).to_string());
    out
}

/// `(name, assumption_bits)` for every free symbol used by pickle.
pub(crate) fn free_symbol_assumptions(arena: &Arena, root: ExprId) -> Vec<(String, u32)> {
    scoped_free_symbols(arena, root)
        .into_iter()
        .map(|sym| {
            (
                arena.symbols.name(sym).to_string(),
                arena.symbols.assumptions(sym).0,
            )
        })
        .collect()
}

/// Evaluates one inert calculus node, recursively evaluating nested inert
/// bodies first (SymPy's `doit()` is deep).
fn eval_inert(arena: &Arena, id: ExprId) -> Option<ExprId> {
    let (kind, children, sub) = {
        let ext = arena.ext_of(id)?;
        if !matches!(
            ext.kind,
            ExtKind::Integral | ExtKind::Limit | ExtKind::Sum | ExtKind::Product
        ) {
            return None;
        }
        (ext.kind, arena.children_of(id).to_vec(), ext.sub)
    };
    let body = eval_inert(arena, children[0]).unwrap_or(children[0]);
    let out = match kind {
        ExtKind::Integral => {
            let var = SymbolId(arena.node(children[1]).payload);
            if children.len() == 4 {
                zym_calculus::definite_integrate(arena, body, var, children[2], children[3])
            } else {
                zym_calculus::integrate(arena, body, var)
            }
        }
        ExtKind::Limit => {
            let var = SymbolId(arena.node(children[1]).payload);
            let direction = match sub {
                1 => zym_calculus::Direction::Right,
                2 => zym_calculus::Direction::Left,
                _ => zym_calculus::Direction::Both,
            };
            zym_calculus::limit(arena, body, var, children[2], direction)
        }
        ExtKind::Sum => {
            let var = SymbolId(arena.node(children[1]).payload);
            zym_calculus::summation(arena, body, var, children[2], children[3])
        }
        ExtKind::Product => {
            let var = SymbolId(arena.node(children[1]).payload);
            finite_product(arena, body, var, children[2], children[3]).unwrap_or(id)
        }
        _ => unreachable!(),
    };
    Some(out)
}

/// Expands a `Product(body, var, lo, hi)` with concrete integer bounds.
fn finite_product(
    arena: &Arena,
    body: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> Option<ExprId> {
    let bound = |id: ExprId| -> Option<i64> {
        let coeff = arena.coeff_of(id)?;
        let kind = if id.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        arena.coeff_to_i64(kind, coeff)
    };
    let lo = bound(lo)?;
    let hi = bound(hi)?;
    if hi < lo {
        return Some(ExprId::ONE);
    }
    let count = (hi - lo).checked_add(1)?;
    if count > 10_000 {
        return None;
    }
    let mut factors = Vec::with_capacity(count as usize);
    for k in lo..=hi {
        let value = arena.int(RegionKind::Base, k);
        factors.push(zym_rules::simplify(
            arena,
            zym_rules::subs(arena, body, &[(var, value)]),
        ));
    }
    Some(zym_rules::simplify(
        arena,
        arena.mul(RegionKind::Base, &factors),
    ))
}

/// Conservative tri-state `is_positive`.
fn infer_positive(arena: &Arena, id: ExprId) -> Option<bool> {
    match arena.ask(id, zym_core::Predicate::Positive) {
        zym_core::Tri::True => return Some(true),
        zym_core::Tri::False => {
            // A definitely non-positive, definitely real value answers False;
            // a merely non-positive unknown (or non-real value) is handled by
            // the structural cases below.
            if arena.ask(id, zym_core::Predicate::NonPositive) == zym_core::Tri::True
                && arena.ask(id, zym_core::Predicate::Real) == zym_core::Tri::True
            {
                return Some(false);
            }
        }
        zym_core::Tri::Unknown => {}
    }
    if let Some(c) = arena.coeff_of(id) {
        let kind = if id.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        if arena.coeff_is_zero(kind, c) {
            return Some(false);
        }
        return Some(arena.coeff_is_positive(kind, c));
    }
    if let Some(v) = arena.float_value(id) {
        return Some(v > 0.0);
    }
    match arena.const_id(id) {
        Some(
            zym_core::ConstId::Pi
            | zym_core::ConstId::E
            | zym_core::ConstId::EulerGamma
            | zym_core::ConstId::Catalan
            | zym_core::ConstId::GoldenRatio,
        ) => Some(true),
        Some(
            zym_core::ConstId::I
            | zym_core::ConstId::NaN
            | zym_core::ConstId::Zoo
            | zym_core::ConstId::Infinity
            | zym_core::ConstId::NegInfinity,
        ) => Some(false),
        None => None,
    }
}

// ----------------------------------------------------------------------
// Operators
// ----------------------------------------------------------------------

impl PyExpr {
    /// Shared binary-operator implementation; `lhs` is always `self` unless
    /// `reversed`.
    /// Applies a binary operator, honouring reflected operators.
    ///
    /// Returning ``NotImplemented`` for a non-coercible operand (rather than
    /// raising) is what makes ``z * Matrix(...)`` reach ``Matrix.__rmul__`` and
    /// ``symbol + sympy_symbol`` reach SymPy's reflected handler, matching
    /// SymPy's operator protocol. Foreign SymPy expressions are converted
    /// eagerly so the result stays a Zym expression.
    fn binary(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        op: &str,
        reversed: bool,
    ) -> PyResult<Py<PyAny>> {
        if let Ok(expr) = other.cast::<PyExpr>() {
            if !Arc::ptr_eq(&self.ctx, &expr.get().ctx) {
                return Err(value(
                    "cannot combine expressions from different zym.Context instances",
                ));
            }
        }
        // `__float__`/`__index__`/`__getattr__` may run arbitrary Python. Do
        // that before taking the arena read lock; a callback needing
        // `ctx.write()` would otherwise deadlock.
        let rhs = match prepare(&self.ctx, other) {
            Ok(pending) => {
                let arena = self.ctx.read()?;
                match pending.mount(&arena) {
                    Ok(id) => id,
                    Err(_) => return Ok(py.NotImplemented()),
                }
            }
            Err(_) => match foreign_sympy_id(py, &self.ctx, other)? {
                Some(id) => id,
                None => return Ok(py.NotImplemented()),
            },
        };
        let arena = self.ctx.read()?;
        let (lhs, rhs) = if reversed {
            (rhs, self.id)
        } else {
            (self.id, rhs)
        };
        let id = match op {
            "+" => arena.add(RegionKind::Base, &[lhs, rhs]),
            "-" => arena.sub(RegionKind::Base, lhs, rhs),
            "*" => arena.mul(RegionKind::Base, &[lhs, rhs]),
            "/" => div_expr(&arena, lhs, rhs),
            "**" => arena.pow(RegionKind::Base, lhs, rhs),
            _ => return Err(runtime("unknown operator")),
        };
        drop(arena);
        Ok(Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))?
            .into_any()
            .unbind())
    }

    /// Runs a GIL-released read-only rewrite.
    fn rewrite<F>(&self, py: Python<'_>, f: F) -> PyResult<PyExpr>
    where
        F: FnOnce(&Arena, ExprId) -> ExprId + Send,
    {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(f(&arena, id))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Runs a GIL-released rewrite that needs `&mut Arena` (circuit folding).
    fn rewrite_mut<F>(&self, py: Python<'_>, f: F) -> PyResult<PyExpr>
    where
        F: FnOnce(&mut Arena, ExprId) -> ExprId + Send,
    {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let out = py.detach(move || -> PyResult<ExprId> {
            let mut arena = worker.write()?;
            Ok(f(&mut arena, id))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Runs a GIL-released rewrite that produces several expressions.
    fn rewrite_many<F>(&self, py: Python<'_>, f: F) -> PyResult<Vec<PyExpr>>
    where
        F: FnOnce(&Arena, ExprId) -> Vec<ExprId> + Send,
    {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let out = py.detach(move || -> PyResult<Vec<ExprId>> {
            let arena = worker.read()?;
            Ok(f(&arena, id))
        })?;
        Ok(out
            .into_iter()
            .map(|i| PyExpr::new(Arc::clone(&state), i))
            .collect())
    }
}

#[pymethods]
impl PyExpr {
    fn __add__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "+", false)
    }

    fn __radd__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "+", true)
    }

    fn __sub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "-", false)
    }

    fn __rsub__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "-", true)
    }

    fn __mul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "*", false)
    }

    fn __rmul__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "*", true)
    }

    fn __truediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "/", false)
    }

    fn __rtruediv__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "/", true)
    }

    fn __pow__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "**", false)
    }

    fn __rpow__(
        &self,
        py: Python<'_>,
        other: &Bound<'_, PyAny>,
        _modulo: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.binary(py, other, "**", true)
    }

    fn __neg__(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = arena.neg(RegionKind::Base, self.id);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    fn __pos__(&self) -> PyExpr {
        self.clone()
    }

    /// Canonical equality: the arena is hash-consed, so ids are structural.
    ///
    /// Numbers (`int`, `float`, `Fraction`) are interned on the fly, so
    /// `x**2 - 1 == 0` and `zym.Integer(2) == 2` behave as expected. Comparing
    /// two expressions from *different* contexts raises instead of silently
    /// comparing unrelated ids.
    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        if let Ok(o) = other.cast::<PyExpr>() {
            let o = o.get();
            if !Arc::ptr_eq(&self.ctx, &o.ctx) {
                return Err(value(
                    "cannot compare expressions from different zym.Context instances",
                ));
            }
            let arena = self.ctx.read()?;
            return Ok(exprs_equal(&arena, self.id, o.id));
        }
        if let Ok(pending) = prepare(&self.ctx, other) {
            let arena = self.ctx.read()?;
            return match pending.mount(&arena) {
                Ok(id) => Ok(exprs_equal(&arena, self.id, id)),
                Err(_) => Ok(false),
            };
        }
        if let Some(id) = foreign_sympy_id(py, &self.ctx, other)? {
            let arena = self.ctx.read()?;
            return Ok(exprs_equal(&arena, self.id, id));
        }
        Ok(false)
    }

    fn __ne__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(!self.__eq__(py, other)?)
    }

    /// Ordering comparisons: concrete real numbers return a Python `bool`;
    /// symbolic operands return an `ExtKind::Relation` expression, matching
    /// SymPy's `StrictLessThan` / `LessThan` / ... objects.
    fn __lt__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare_numeric(py, other, CompareOp::Lt)
    }

    fn __le__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare_numeric(py, other, CompareOp::Le)
    }

    fn __gt__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare_numeric(py, other, CompareOp::Gt)
    }

    fn __ge__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.compare_numeric(py, other, CompareOp::Ge)
    }

    /// Truth value of a relation.
    ///
    /// Decidable relations return a `bool`; undecidable ones raise the same
    /// `TypeError("cannot determine truth value of Relational")` as SymPy.
    /// Non-relational symbolic expressions keep Python's default truthiness
    /// (SymPy also treats `Symbol("x")` as truthy only in `bool()` context,
    /// while a plain number follows numeric zero-ness).
    fn __bool__(&self, _py: Python<'_>) -> PyResult<bool> {
        let rel = {
            let arena = self.ctx.read()?;
            match arena.ext_of(self.id) {
                Some(ext) if ext.kind == ExtKind::Relation => {
                    let children = arena.children_of(self.id);
                    if children.len() != 2 {
                        None
                    } else {
                        RelOp::from_u16(ext.sub).map(|op| (children[0], children[1], op))
                    }
                }
                _ => None,
            }
        };
        let Some((lhs, rhs, op)) = rel else {
            if self.is_zero()? == Some(true) {
                return Ok(false);
            }
            let numeric = Self::numeric_pair(&self.ctx, self.id)?;
            return Ok(match numeric {
                Some((re, im)) => re != 0.0 || im != 0.0,
                None => true,
            });
        };
        if op == RelOp::Eq && lhs == rhs {
            return Ok(true);
        }
        if op == RelOp::Ne && lhs == rhs {
            return Ok(false);
        }
        if let (Some(left), Some(right)) = (
            Self::exact_bigfloat(&self.ctx, lhs),
            Self::exact_bigfloat(&self.ctx, rhs),
        ) {
            if left.is_nan() || right.is_nan() {
                return Ok(matches!(op, RelOp::Ne));
            }
            let ordering = left.cmp(&right);
            return Ok(match op {
                RelOp::Eq => ordering.is_eq(),
                RelOp::Ne => ordering.is_ne(),
                RelOp::Lt => ordering.is_lt(),
                RelOp::Le => ordering.is_le(),
                RelOp::Gt => ordering.is_gt(),
                RelOp::Ge => ordering.is_ge(),
            });
        }
        if let (Some((lr, li)), Some((rr, ri))) = (
            Self::numeric_pair(&self.ctx, lhs)?,
            Self::numeric_pair(&self.ctx, rhs)?,
        ) {
            return Ok(match op {
                RelOp::Eq => lr == rr && li == ri,
                RelOp::Ne => lr != rr || li != ri,
                RelOp::Lt => lr < rr && li == 0.0 && ri == 0.0,
                RelOp::Le => lr <= rr && li == 0.0 && ri == 0.0,
                RelOp::Gt => lr > rr && li == 0.0 && ri == 0.0,
                RelOp::Ge => lr >= rr && li == 0.0 && ri == 0.0,
            });
        }
        let tri = {
            let arena = self.ctx.read()?;
            let diff = arena.sub(RegionKind::Base, lhs, rhs);
            match op {
                RelOp::Lt => arena.ask(diff, zym_core::Predicate::Negative),
                RelOp::Le => arena.ask(diff, zym_core::Predicate::NonPositive),
                RelOp::Gt => arena.ask(diff, zym_core::Predicate::Positive),
                RelOp::Ge => arena.ask(diff, zym_core::Predicate::NonNegative),
                RelOp::Eq => match arena.ask(diff, zym_core::Predicate::NonZero) {
                    zym_core::Tri::True => zym_core::Tri::False,
                    zym_core::Tri::False => zym_core::Tri::True,
                    zym_core::Tri::Unknown => zym_core::Tri::Unknown,
                },
                RelOp::Ne => arena.ask(diff, zym_core::Predicate::NonZero),
            }
        };
        match tri {
            zym_core::Tri::True => Ok(true),
            zym_core::Tri::False => Ok(false),
            zym_core::Tri::Unknown => Err(type_err("cannot determine truth value of Relational")),
        }
    }

    /// Relation operator (`"=="`, `"!="`, `"<"`, `"<="`, `">"`, `">="`).
    #[getter]
    fn rel_op(&self) -> PyResult<Option<&'static str>> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).and_then(|ext| {
            (ext.kind == ExtKind::Relation)
                .then(|| RelOp::from_u16(ext.sub))
                .flatten()
                .map(|op| match op {
                    RelOp::Eq => "==",
                    RelOp::Ne => "!=",
                    RelOp::Lt => "<",
                    RelOp::Le => "<=",
                    RelOp::Gt => ">",
                    RelOp::Ge => ">=",
                })
        }))
    }

    fn relation_side(&self, py: Python<'_>, left: bool) -> PyResult<Py<PyAny>> {
        let id = {
            let arena = self.ctx.read()?;
            match arena.ext_of(self.id) {
                Some(ext) if ext.kind == ExtKind::Relation => {
                    let children = arena.children_of(self.id);
                    if children.len() == 2 {
                        Some(children[if left { 0 } else { 1 }])
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        let Some(id) = id else {
            return Err(pyo3::exceptions::PyAttributeError::new_err(
                "only a relational expression has `.lhs` / `.rhs`",
            ));
        };
        Ok(Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))?
            .into_any()
            .unbind())
    }

    /// Left-hand side of a relational expression.
    #[getter]
    fn lhs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.relation_side(py, true)
    }

    /// Right-hand side of a relational expression.
    #[getter]
    fn rhs(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.relation_side(py, false)
    }

    /// Whether this leaf is an `ExtKind::Relation` (SymPy `is_Relational`).
    #[getter(is_Relational)]
    fn is_relational_expr(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Relation))
    }

    /// Assumption bit flags of a symbol leaf (consumed by the SymPy bridge).
    #[getter]
    fn assumption_bits(&self) -> PyResult<Option<u32>> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) != Op::Sym {
            return Ok(None);
        }
        Ok(Some(
            arena
                .symbols
                .assumptions(SymbolId(arena.node(self.id).payload))
                .0,
        ))
    }

    /// Evaluates an inert `Integral` / `Limit` / `Sum` / `Product` node.
    ///
    /// Non-inert nodes return themselves, matching SymPy's `doit()` contract.
    fn doit(&self, py: Python<'_>) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let original = self.id;
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(eval_inert(&arena, original).unwrap_or(original))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// The documented SymPy conversion protocol: ``sympy.sympify(zym_expr)``.
    fn _sympy_(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let bridge = py.import("zym.sympy_bridge")?;
        Ok(bridge.getattr("to_sympy")?.call1((self.clone(),))?.unbind())
    }

    /// Pickle support: multiprocessing workers may receive expressions.
    ///
    /// The payload is the lossless default infix form (no ``pretty_bigfloat``),
    /// rebuilt through ``zym._rebuild_expr`` in the target process.
    fn __reduce__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let (text, assumptions) = {
            let arena = self.ctx.read()?;
            (
                zym_syntax::format_infix_with_config(
                    &arena,
                    self.id,
                    &zym_syntax::FormatConfig::default(),
                ),
                free_symbol_assumptions(&arena, self.id),
            )
        };
        let rebuild = py.import("zym")?.getattr("_rebuild_expr")?;
        let list = pyo3::types::PyList::empty(py);
        for (name, bits) in assumptions {
            list.append((name, bits))?;
        }
        let args =
            pyo3::types::PyTuple::new(py, [PyString::new(py, &text).into_any(), list.into_any()])?;
        Ok(pyo3::types::PyTuple::new(py, [rebuild, args.into_any()])?
            .into_any()
            .unbind())
    }

    /// Hash that agrees with Python's numeric hashes for numeric leaves.
    ///
    /// SymPy guarantees `hash(Integer(2)) == hash(2)` and
    /// `hash(Float(0.5)) == hash(0.5)`, which makes `roots(...) == {1: 2, 2: 1}`
    /// work; non-numeric nodes keep the deterministic content hash.
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        enum NumericHash {
            Int(String),
            Float(f64),
        }
        let numeric = {
            let arena = self.ctx.read()?;
            match arena.op(self.id) {
                Op::Zero => Some(NumericHash::Int("0".to_string())),
                Op::Int => arena
                    .coeff_of(self.id)
                    .map(|coeff| NumericHash::Int(arena.coeff_to_string(coeff))),
                _ => arena.float_value(self.id).map(NumericHash::Float),
            }
        };
        match numeric {
            Some(NumericHash::Int(text)) => {
                let value = py_int_from_text(py, &text)?;
                Ok(value.bind(py).hash()? as isize)
            }
            Some(NumericHash::Float(value)) => Ok(PyFloat::new(py, value).hash()? as isize),
            None => {
                let arena = self.ctx.read()?;
                Ok(arena.meta(self.id).hash64 as isize)
            }
        }
    }

    fn __str__(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_infix_with_config(&arena, self.id, &cfg))
    }

    fn __repr__(&self) -> PyResult<String> {
        self.__str__()
    }

    /// Jupyter/markdown auto-rendering.
    fn _repr_latex_(&self) -> PyResult<String> {
        Ok(format!("${}$", self.to_latex(false)?))
    }

    /// The context that owns this expression.
    #[getter]
    fn context(&self) -> Context {
        Context::from_state(Arc::clone(&self.ctx))
    }

    /// Infix text; `circuit=True` prints `ExtKind::Parallel` as `a || b`.
    #[pyo3(signature = (circuit=false, canonical=false))]
    fn to_infix(&self, circuit: bool, canonical: bool) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            circuit_parallel_op: circuit,
            order: format_order(canonical),
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_infix_with_config(&arena, self.id, &cfg))
    }

    /// LaTeX text (always `\parallel` for parallel nodes).
    #[pyo3(signature = (canonical=false))]
    fn to_latex(&self, canonical: bool) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            order: format_order(canonical),
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_latex_with_config(&arena, self.id, &cfg))
    }

    /// Opt-in SymPy-style `sstr`: `**`, unquoted names and SymPy term order.
    #[pyo3(name = "to_sympy_str")]
    fn to_sympy_str(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            order: zym_syntax::DisplayOrder::Sympy,
            sympy_style: true,
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_infix_with_config(&arena, self.id, &cfg))
    }

    /// Opt-in SymPy-style `latex` (subscripted circuit identifiers).
    #[pyo3(name = "to_sympy_latex")]
    fn to_sympy_latex(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            order: zym_syntax::DisplayOrder::Sympy,
            sympy_latex: true,
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_latex_with_config(&arena, self.id, &cfg))
    }

    /// `parallel(self, other, ...)`: `a || b = 1 / (1/a + 1/b)`.
    #[pyo3(signature = (*others))]
    fn parallel(&self, others: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<PyExpr> {
        let pending = prepare_all(&self.ctx, others.iter())?;
        let arena = self.ctx.read()?;
        let mut args = Vec::with_capacity(others.len() + 1);
        args.push(self.id);
        args.extend(mount_all(&arena, &pending)?);
        let id = arena.parallel(RegionKind::Base, &args);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbols occurring in this expression, as a Python `set`.
    ///
    /// A `set` (rather than a tuple) matches SymPy's `Basic.free_symbols`, so
    /// `a.free_symbols | b.free_symbols`, `-`, `&` and `.issubset(...)` work
    /// without adaptation.
    #[getter]
    fn free_symbols(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arena = self.ctx.read()?;
        let syms = scoped_free_symbols(&arena, self.id);
        let ids: Vec<ExprId> = syms
            .iter()
            .map(|&s| arena.intern_sym(RegionKind::Base, s))
            .collect();
        drop(arena);
        let set = pyo3::types::PySet::empty(py)?;
        for id in ids {
            set.add(Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))?.into_any())?;
        }
        Ok(set.into_any().unbind())
    }

    /// Structural membership test, matching SymPy's `expr.has(...)`.
    ///
    /// Accepts expressions (`x.has(sp.I)`), builtin function constructors
    /// (`x.has(sp.sin)`), and type/kind predicates (`x.has(sp.Float)`,
    /// `x.has(sp.Add)`, `x.has(sp.Symbol)`).
    #[pyo3(signature = (*patterns))]
    fn has(&self, py: Python<'_>, patterns: &Bound<'_, PyTuple>) -> PyResult<bool> {
        if patterns.len() == 0 {
            return Ok(false);
        }
        enum Pattern {
            Exact(ExprId),
            Kind(&'static str),
            Any,
        }
        let mut wanted: Vec<Pattern> = Vec::with_capacity(patterns.len());
        for item in patterns.iter() {
            if let Ok(bound) = item.cast::<PyExpr>() {
                let expr = bound.get();
                if !Arc::ptr_eq(&expr.ctx, &self.ctx) {
                    return Err(value("has() patterns must belong to the same zym.Context"));
                }
                wanted.push(Pattern::Exact(expr.id));
                continue;
            }
            if is_sympy_object(&item)? {
                if let Some(id) = foreign_sympy_id(py, &self.ctx, &item)? {
                    wanted.push(Pattern::Exact(id));
                    continue;
                }
            }
            let name = item
                .getattr("__name__")
                .ok()
                .and_then(|v| v.extract::<String>().ok())
                .or_else(|| item.extract::<String>().ok());
            let Some(name) = name else {
                return Err(type_err(
                    "has() patterns must be expressions, functions or type names",
                ));
            };
            let kind: &'static str = match name.as_str() {
                "Expr" | "Basic" | "object" => "Any",
                "Add" => "Add",
                "Mul" => "Mul",
                "Pow" => "Pow",
                "Symbol" => "Symbol",
                "Integer" => "Integer",
                "Rational" => "Rational",
                "Float" => "Float",
                "Number" => "Number",
                "Function" | "Application" => "Function",
                "Limit" => "Limit",
                "Integral" => "Integral",
                "Sum" => "Sum",
                "Product" => "Product",
                "Order" => "Order",
                "Eq" | "Equality" => "Eq",
                "Ne" | "Unequality" => "Ne",
                "Lt" | "StrictLessThan" => "Lt",
                "Le" | "LessThan" => "Le",
                "Gt" | "StrictGreaterThan" => "Gt",
                "Ge" | "GreaterThan" => "Ge",
                "Relational" => "Relation",
                "sin" => "sin",
                "cos" => "cos",
                "tan" => "tan",
                "cot" => "cot",
                "sec" => "sec",
                "csc" => "csc",
                "exp" => "exp",
                "log" => "log",
                "sqrt" => "sqrt",
                "Abs" | "abs" => "Abs",
                "sinh" => "sinh",
                "cosh" => "cosh",
                "tanh" => "tanh",
                "asin" => "asin",
                "atan" => "atan",
                other => {
                    return Err(type_err(format!("has() does not understand {other:?}")));
                }
            };
            wanted.push(if kind == "Any" {
                Pattern::Any
            } else {
                Pattern::Kind(kind)
            });
        }

        let arena = self.ctx.read()?;
        let mut stack = vec![self.id];
        let mut seen: std::collections::HashSet<ExprId> = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            for pattern in &wanted {
                let hit = match pattern {
                    Pattern::Any => true,
                    Pattern::Exact(target) => id == *target,
                    Pattern::Kind(kind) => node_matches_kind(&arena, id, kind),
                };
                if hit {
                    return Ok(true);
                }
            }
            stack.extend_from_slice(arena.children_of(id));
        }
        Ok(false)
    }

    /// Exact structural replacement (`Basic.xreplace`).
    ///
    /// Unlike `subs`, the mapping keys are arbitrary subexpressions and the
    /// replacement is applied bottom-up exactly once.
    fn xreplace(&self, mapping: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let dict = mapping
            .cast::<PyDict>()
            .map_err(|_| type_err("xreplace() needs a mapping of expressions"))?;
        let mut pending: Vec<(Coerced, Coerced)> = Vec::new();
        for (key, val) in dict.iter() {
            pending.push((prepare(&self.ctx, &key)?, prepare(&self.ctx, &val)?));
        }
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let out = {
            let arena = worker.read()?;
            let mut map: Vec<(ExprId, ExprId)> = Vec::with_capacity(pending.len());
            for (k, v) in &pending {
                map.push((k.mount(&arena)?, v.mount(&arena)?));
            }
            xreplace_dag(&arena, id, &map)
        };
        Ok(PyExpr::new(state, out))
    }

    /// SymPy's cost model (`count_ops`), saturated at `u16::MAX`.
    fn count_ops(&self) -> PyResult<u32> {
        let arena = self.ctx.read()?;
        Ok(u32::from(arena.meta(self.id).n_ops))
    }

    /// Requested decimal digits of an explicit `Float` leaf (SymPy `_dps`).
    #[getter]
    fn _dps(&self) -> PyResult<u32> {
        let arena = self.ctx.read()?;
        if let Some(bf) = arena.bigfloat_of(self.id) {
            return Ok(zym_core::prec_to_dps(bf.prec));
        }
        Ok(self.ctx.float_dps(self.id))
    }

    /// Requested binary precision bits (SymPy `_prec`).
    #[getter]
    fn _prec(&self) -> PyResult<u32> {
        let arena = self.ctx.read()?;
        if let Some(bf) = arena.bigfloat_of(self.id) {
            return Ok(bf.prec);
        }
        Ok(zym_core::dps_to_prec(self.ctx.float_dps(self.id)))
    }

    /// `True`, `False` or `None`, mirroring SymPy's tri-state assumptions.
    #[getter]
    fn is_zero(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) == Op::Zero {
            return Ok(Some(true));
        }
        // Numeric leaves are determinate: SymPy reports `Float(0.0).is_zero`
        // as True and every non-zero float as False. Check BigFloat first: its
        // `f64` projection may underflow to zero while the value is non-zero.
        if let Some(value) = arena.bigfloat_of(self.id) {
            return Ok(Some(value.is_zero()));
        }
        if let Some(value) = arena.float_value(self.id) {
            return Ok(Some(value == 0.0));
        }
        if arena.ask(self.id, zym_core::Predicate::Zero) == zym_core::Tri::True {
            return Ok(Some(true));
        }
        // A reciprocal is never structurally zero (`1/x.is_zero is False` in
        // SymPy); the expression is undefined only at the pole.
        if arena.op(self.id) == Op::Pow {
            let children = arena.children_of(self.id);
            if children.len() == 2 {
                if let Some(coeff) = arena.coeff_of(children[1]) {
                    let kind = if children[1].is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    if arena
                        .coeff_to_i64(kind, coeff)
                        .map(|k| k < 0)
                        .unwrap_or(false)
                    {
                        return Ok(Some(false));
                    }
                }
            }
        }
        if arena.ask(self.id, zym_core::Predicate::NonZero) == zym_core::Tri::True {
            return Ok(Some(false));
        }
        if arena.const_coeff(self.id).is_some() {
            return Ok(Some(false));
        }
        match arena.const_id(self.id) {
            Some(
                zym_core::ConstId::Infinity
                | zym_core::ConstId::NegInfinity
                | zym_core::ConstId::Zoo
                | zym_core::ConstId::I
                | zym_core::ConstId::Pi
                | zym_core::ConstId::E
                | zym_core::ConstId::EulerGamma
                | zym_core::ConstId::Catalan
                | zym_core::ConstId::GoldenRatio,
            ) => Ok(Some(false)),
            _ => Ok(None),
        }
    }

    /// `False` for every non-finite constant; `True` for finite expressions
    /// whose every atom is finite; `None` when the answer depends on unknown
    /// symbol assumptions.
    #[getter]
    fn is_finite(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        match arena.const_id(self.id) {
            // SymPy 1.14: `nan.is_finite is None`, not False.
            Some(zym_core::ConstId::NaN) => return Ok(None),
            Some(
                zym_core::ConstId::Infinity
                | zym_core::ConstId::NegInfinity
                | zym_core::ConstId::Zoo,
            ) => return Ok(Some(false)),
            _ => {}
        }
        let mut stack = vec![self.id];
        let mut seen: std::collections::HashSet<ExprId> = std::collections::HashSet::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if matches!(
                arena.const_id(id),
                Some(
                    zym_core::ConstId::Infinity
                        | zym_core::ConstId::NegInfinity
                        | zym_core::ConstId::Zoo
                        | zym_core::ConstId::NaN
                )
            ) {
                return Ok(Some(false));
            }
            stack.extend_from_slice(arena.children_of(id));
        }
        Ok(Some(true))
    }

    /// `True` for real values, `False` for explicit non-real constants,
    /// `None` when a symbol's realness is unknown.
    #[getter]
    fn is_real(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        Ok(infer_real(&arena, self.id))
    }

    /// `True` for positive real values, `False` for known non-positive or
    /// non-real values, `None` when unknown.
    #[getter]
    fn is_positive(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        if let Some(special) = sympy_special_sign(&arena, self.id) {
            return Ok(special);
        }
        Ok(infer_positive(&arena, self.id))
    }

    /// Tri-state `is_nonzero`.
    #[getter]
    fn is_nonzero(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        // SymPy reports False for `I`, `oo`, `-oo` and `zoo`, and None for
        // `nan`; only finite non-zero complexes satisfy SymPy's `is_nonzero`.
        match arena.const_id(self.id) {
            Some(zym_core::ConstId::NaN) => return Ok(None),
            Some(
                zym_core::ConstId::I
                | zym_core::ConstId::Infinity
                | zym_core::ConstId::NegInfinity
                | zym_core::ConstId::Zoo,
            ) => return Ok(Some(false)),
            _ => {}
        }
        Ok(tri_pred(&arena, self.id, zym_core::Predicate::NonZero))
    }

    /// Tri-state `is_negative`.
    #[getter]
    fn is_negative(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        if let Some(special) = sympy_special_sign(&arena, self.id) {
            return Ok(special);
        }
        Ok(tri_pred(&arena, self.id, zym_core::Predicate::Negative))
    }

    /// Tri-state `is_nonnegative`.
    #[getter]
    fn is_nonnegative(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        if let Some(special) = sympy_special_sign(&arena, self.id) {
            return Ok(special);
        }
        Ok(tri_pred(&arena, self.id, zym_core::Predicate::NonNegative))
    }

    /// Tri-state `is_nonpositive`.
    #[getter]
    fn is_nonpositive(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        if let Some(special) = sympy_special_sign(&arena, self.id) {
            return Ok(special);
        }
        Ok(tri_pred(&arena, self.id, zym_core::Predicate::NonPositive))
    }

    /// Tri-state `is_integer` (distinct from the `is_Integer` node-kind test).
    #[getter(is_integer)]
    fn is_integer_pred(&self) -> PyResult<Option<bool>> {
        let arena = self.ctx.read()?;
        Ok(tri_pred(&arena, self.id, zym_core::Predicate::Integer))
    }

    // ------------------------------------------------------------------
    // Simplification
    // ------------------------------------------------------------------

    /// Full simplifier (`zym_rules::simplify`).
    fn simplify(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, |a, id| zym_rules::simplify(a, id))
    }

    /// Stage-1 monotonic normalisation (`zym_rules::simplify_fast`).
    fn simplify_fast(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, |a, id| zym_rules::simplify_fast(a, id))
    }

    fn expand(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::expand)
    }

    fn cancel(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::cancel)
    }

    fn factor(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::factor_expr)
    }

    fn together(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::together)
    }

    /// Idempotent rational normal form: one flattened quotient with a
    /// positive leading denominator and exact common factors cancelled.
    fn rat_normal(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::rat_normal)
    }

    /// Flattened `(numerator, denominator)` with exact cancellation.
    fn as_numer_denom_flat(&self) -> PyResult<(PyExpr, PyExpr)> {
        let arena = self.ctx.read()?;
        let (num, den) = zym_rules::as_numer_denom_flat(&arena, self.id);
        drop(arena);
        Ok((
            PyExpr::new(Arc::clone(&self.ctx), num),
            PyExpr::new(Arc::clone(&self.ctx), den),
        ))
    }

    /// `cancel()` with the observable guard status
    /// (`"Exact"`, `"CoprimeScreened"`, `"SkippedOpsLimit"`,
    /// `"SkippedTermsLimit"`).
    fn cancel_with_status(&self) -> PyResult<(PyExpr, &'static str)> {
        let arena = self.ctx.read()?;
        let (id, status) = zym_rules::cancel_with_status(&arena, self.id);
        let name = match status {
            zym_rules::CancelStatus::Exact => "Exact",
            zym_rules::CancelStatus::CoprimeScreened => "CoprimeScreened",
            zym_rules::CancelStatus::SkippedOpsLimit => "SkippedOpsLimit",
            zym_rules::CancelStatus::SkippedTermsLimit => "SkippedTermsLimit",
        };
        drop(arena);
        Ok((PyExpr::new(Arc::clone(&self.ctx), id), name))
    }

    /// Exact cancellation that bypasses the operation/term guards.
    fn cancel_exact(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::cancel_exact)
    }

    /// `True` when structurally zero or zero after `rat_normal()`.
    fn is_zero_symbolic(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) == Op::Zero {
            return Ok(true);
        }
        let normal = zym_rules::rat_normal(&arena, self.id);
        Ok(arena.op(normal) == Op::Zero)
    }

    /// Exact `(numerator, denominator)` decimal strings for rationals.
    fn as_rational(&self) -> PyResult<Option<(String, String)>> {
        let arena = self.ctx.read()?;
        let Some(coeff) = arena.coeff_of(self.id) else {
            return Ok(None);
        };
        let text = arena.coeff_to_string(coeff);
        Ok(Some(match text.split_once('/') {
            Some((num, den)) => (num.to_string(), den.to_string()),
            None => (text, "1".to_string()),
        }))
    }

    /// Builds `RootOf(poly, var, index)`.
    #[staticmethod]
    fn root_of(poly: &PyExpr, var: &PyExpr, index: usize) -> PyResult<PyExpr> {
        if !Arc::ptr_eq(&poly.ctx, &var.ctx) {
            return Err(value(
                "RootOf(poly, var, index) needs expressions from one context",
            ));
        }
        let arena = poly.ctx.read()?;
        let id = arena.root_of(RegionKind::Base, poly.id, var.id, index);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&poly.ctx), id))
    }

    /// `(poly, var, index)` for a `RootOf` node.
    fn root_of_parts(&self) -> PyResult<Option<(PyExpr, PyExpr, usize)>> {
        let arena = self.ctx.read()?;
        Ok(arena.root_of_parts(self.id).map(|(poly, var, index)| {
            (
                PyExpr::new(Arc::clone(&self.ctx), poly),
                PyExpr::new(Arc::clone(&self.ctx), var),
                index,
            )
        }))
    }

    /// Numerically evaluates a `RootOf` node at `dps` decimal digits.
    fn root_approx(&self, dps: u32) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = zym_poly::root_approx(&arena, RegionKind::Base, self.id, dps)
            .map_err(|e| value(e.to_string()))?;
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Descending polynomial coefficients in `var` (symbolic coefficients
    /// included).
    fn poly_coeffs(&self, var: &Bound<'_, PyAny>) -> PyResult<Vec<PyExpr>> {
        let coeffs = {
            let arena = self.ctx.read()?;
            let sym = coerce_symbol(&arena, &self.ctx, var)?;
            zym_rules::poly_coeffs(&arena, self.id, sym)
                .map_err(|e| value(format!("poly_coeffs() needs a polynomial: {e:?}")))?
        };
        Ok(coeffs
            .into_iter()
            .map(|id| PyExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// All roots in `var` aggregated with multiplicity.
    fn roots_with_multiplicity(&self, var: &Bound<'_, PyAny>) -> PyResult<Vec<(PyExpr, u32)>> {
        let roots = {
            let arena = self.ctx.read()?;
            let sym = coerce_symbol(&arena, &self.ctx, var)?;
            zym_rules::roots_with_multiplicity(&arena, self.id, sym)
        };
        Ok(roots
            .into_iter()
            .map(|(id, mult)| (PyExpr::new(Arc::clone(&self.ctx), id), mult))
            .collect())
    }

    /// Exact irreducible factorization `(unit, [(factor, multiplicity)])`.
    fn factor_list(&self) -> PyResult<(PyExpr, Vec<(PyExpr, u32)>)> {
        let (unit, factors) = {
            let arena = self.ctx.read()?;
            zym_rules::factor_list(&arena, self.id)
        };
        Ok((
            PyExpr::new(Arc::clone(&self.ctx), unit),
            factors
                .into_iter()
                .map(|(id, mult)| (PyExpr::new(Arc::clone(&self.ctx), id), mult))
                .collect(),
        ))
    }

    /// Expansion through the `(var - point)^degree` term, without `O(...)`.
    #[pyo3(signature = (var, x0=None, degree=6))]
    fn series_terms(
        &self,
        py: Python<'_>,
        var: &Bound<'_, PyAny>,
        x0: Option<&Bound<'_, PyAny>>,
        degree: u32,
    ) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let point_pending = match x0 {
            Some(o) => Some(prepare(&self.ctx, o)?),
            None => None,
        };
        let (var, point) = {
            let arena = self.ctx.read()?;
            let var = coerce_symbol(&arena, &self.ctx, var)?;
            let point = match &point_pending {
                Some(p) => p.mount(&arena)?,
                None => arena.int(RegionKind::Base, 0),
            };
            (var, point)
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_calculus::series_terms(&arena, id, var, point, degree))
        })?;
        Ok(PyExpr::new(state, out))
    }

    fn trigsimp(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::trigsimp)
    }

    /// Fu's trigonometric simplifier.
    fn fu(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::fu)
    }

    fn radsimp(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::radsimp)
    }

    fn sqrtdenest(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::sqrtdenest)
    }

    fn refine(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::refine)
    }

    /// `apart(var)` — partial fractions in `var`.
    fn apart(&self, py: Python<'_>, var: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let var = {
            let arena = self.ctx.read()?;
            coerce_symbol(&arena, &self.ctx, var)?
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_rules::apart(&arena, id, var))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// `collect(var)` — group by powers of `var`.
    fn collect(&self, py: Python<'_>, var: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let var = {
            let arena = self.ctx.read()?;
            coerce_symbol(&arena, &self.ctx, var)?
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_rules::collect(&arena, id, var))
        })?;
        Ok(PyExpr::new(state, out))
    }

    #[pyo3(signature = (force=false))]
    fn powsimp(&self, py: Python<'_>, force: bool) -> PyResult<PyExpr> {
        let assumptions = self.ctx.active_assumptions();
        self.rewrite(py, move |a, id| {
            zym_rules::powsimp(a, id, assumptions, force)
        })
    }

    #[pyo3(signature = (force=false))]
    fn powdenest(&self, py: Python<'_>, force: bool) -> PyResult<PyExpr> {
        let assumptions = self.ctx.active_assumptions();
        self.rewrite(py, move |a, id| {
            zym_rules::powdenest(a, id, assumptions, force)
        })
    }

    #[pyo3(signature = (force=false))]
    fn logcombine(&self, py: Python<'_>, force: bool) -> PyResult<PyExpr> {
        let assumptions = self.ctx.active_assumptions();
        self.rewrite(py, move |a, id| {
            zym_rules::logcombine(a, id, assumptions, force)
        })
    }

    #[pyo3(signature = (force=false))]
    fn expand_log(&self, py: Python<'_>, force: bool) -> PyResult<PyExpr> {
        let assumptions = self.ctx.active_assumptions();
        self.rewrite(py, move |a, id| {
            zym_rules::expand_log(a, id, assumptions, force)
        })
    }

    /// Expand trigonometric angle sums and small integer multiples.
    fn expand_trig(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite(py, zym_rules::expand_trig)
    }

    #[pyo3(signature = (tol=1e-10))]
    fn nsimplify(&self, py: Python<'_>, tol: f64) -> PyResult<PyExpr> {
        self.rewrite(py, move |a, id| zym_rules::nsimplify(a, id, tol))
    }

    /// Substitutes variables, accepting every SymPy spelling:
    ///
    /// * `subs({x: 1, y: z + 1})`
    /// * `subs(x, 1)`
    /// * `subs([(x, 1), (y, 2)])`
    /// * `subs([x, y], [1, 2])` (simultaneous)
    /// * `subs(x=1)` keyword form
    #[pyo3(signature = (*args, **kwargs))]
    fn subs(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let pending = prepare_subs_pairs(&self.ctx, args, kwargs)?;
        let pairs = {
            let arena = self.ctx.read()?;
            mount_subs_pairs(&arena, &self.ctx, &pending)?
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_rules::subs(&arena, id, &pairs))
        })?;
        Ok(PyExpr::new(state, out))
    }

    // ------------------------------------------------------------------
    // Circuit
    // ------------------------------------------------------------------

    /// Folds nested `parallel(a, b || c)` into one native `Parallel` node.
    fn fold_parallel(&self, py: Python<'_>) -> PyResult<PyExpr> {
        self.rewrite_mut(py, |arena, id| zym_rules::fold_parallel(arena, id))
    }

    /// Expands `Parallel` into the rational `N / D` form.
    #[pyo3(signature = (cancel=false))]
    fn expand_parallel(&self, py: Python<'_>, cancel: bool) -> PyResult<PyExpr> {
        self.rewrite_mut(py, move |a, id| {
            if cancel {
                zym_rules::expand_parallel_cancel(a, id)
            } else {
                zym_rules::expand_parallel(a, id)
            }
        })
    }

    // ------------------------------------------------------------------
    // Calculus
    // ------------------------------------------------------------------

    #[pyo3(signature = (var, order=1))]
    fn diff(&self, py: Python<'_>, var: &Bound<'_, PyAny>, order: usize) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let var = {
            let arena = self.ctx.read()?;
            coerce_symbol(&arena, &self.ctx, var)?
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            let mut out = id;
            for _ in 0..order {
                out = zym_rules::diff(&arena, out, var);
            }
            Ok(out)
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Taylor expansion around `x0` up to (and including) `order`.
    #[pyo3(signature = (var, x0=None, order=6))]
    fn series(
        &self,
        py: Python<'_>,
        var: &Bound<'_, PyAny>,
        x0: Option<&Bound<'_, PyAny>>,
        order: u32,
    ) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let point_pending = match x0 {
            Some(o) => Some(prepare(&self.ctx, o)?),
            None => None,
        };
        let (var, point) = {
            let arena = self.ctx.read()?;
            let var = coerce_symbol(&arena, &self.ctx, var)?;
            let point = match &point_pending {
                Some(p) => p.mount(&arena)?,
                None => arena.int(RegionKind::Base, 0),
            };
            (var, point)
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_calculus::series(&arena, id, var, point, order))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// One-sided (`dir="+"` / `"-"`) or two-sided (`dir="+-"`) limit.
    #[pyo3(signature = (var, x0, dir="+-"))]
    fn limit(
        &self,
        py: Python<'_>,
        var: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
        dir: &str,
    ) -> PyResult<PyExpr> {
        let direction = match dir {
            "+" => zym_calculus::Direction::Right,
            "-" => zym_calculus::Direction::Left,
            "+-" | "-+" | "both" => zym_calculus::Direction::Both,
            other => {
                return Err(value(format!(
                    "dir must be \"+\", \"-\" or \"+-\", got {other:?}"
                )))
            }
        };
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let point_pending = prepare(&self.ctx, x0)?;
        let (var, point) = {
            let arena = self.ctx.read()?;
            let var = coerce_symbol(&arena, &self.ctx, var)?;
            let point = point_pending.mount(&arena)?;
            (var, point)
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_calculus::limit(&arena, id, var, point, direction))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Antiderivative, or the definite integral when both bounds are given.
    #[pyo3(signature = (var, lo=None, hi=None))]
    fn integrate(
        &self,
        py: Python<'_>,
        var: &Bound<'_, PyAny>,
        lo: Option<&Bound<'_, PyAny>>,
        hi: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let lo_pending = match lo {
            Some(o) => Some(prepare(&self.ctx, o)?),
            None => None,
        };
        let hi_pending = match hi {
            Some(o) => Some(prepare(&self.ctx, o)?),
            None => None,
        };
        let (var, lo, hi) = {
            let arena = self.ctx.read()?;
            let var = coerce_symbol(&arena, &self.ctx, var)?;
            let lo = match &lo_pending {
                Some(p) => Some(p.mount(&arena)?),
                None => None,
            };
            let hi = match &hi_pending {
                Some(p) => Some(p.mount(&arena)?),
                None => None,
            };
            (var, lo, hi)
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            match (lo, hi) {
                (Some(lo), Some(hi)) => {
                    Ok(zym_calculus::definite_integrate(&arena, id, var, lo, hi))
                }
                (None, None) => Ok(zym_calculus::integrate(&arena, id, var)),
                _ => Err(value("integrate() takes both bounds or neither")),
            }
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Closed form of `sum(self, var=lo..hi)`.
    fn summation(
        &self,
        py: Python<'_>,
        var: &Bound<'_, PyAny>,
        lo: &Bound<'_, PyAny>,
        hi: &Bound<'_, PyAny>,
    ) -> PyResult<PyExpr> {
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let lo_pending = prepare(&self.ctx, lo)?;
        let hi_pending = prepare(&self.ctx, hi)?;
        let (var, lo, hi) = {
            let arena = self.ctx.read()?;
            let var = coerce_symbol(&arena, &self.ctx, var)?;
            let lo = lo_pending.mount(&arena)?;
            let hi = hi_pending.mount(&arena)?;
            (var, lo, hi)
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_calculus::summation(&arena, id, var, lo, hi))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Solutions of `self = 0` for `var`.
    fn solve(&self, py: Python<'_>, var: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let var = {
            let arena = self.ctx.read()?;
            coerce_symbol(&arena, &self.ctx, var)?
        };
        let roots = self.rewrite_many(py, move |a, id| zym_rules::solve_expr(a, id, var))?;
        Python::attach(|py| {
            let items: Vec<Py<PyAny>> = roots
                .into_iter()
                .map(|e| Bound::new(py, e).map(|b| b.into_any().unbind()))
                .collect::<PyResult<_>>()?;
            Ok(pyo3::types::PyTuple::new(py, items)?.into_any().unbind())
        })
    }

    /// Canonical tag of this node kind: `"Zero"`, `"Int"`, `"Rat"`, `"Sym"`,
    /// `"Add"`, `"Mul"`, `"Pow"`, `"Fun"`, `"Parallel"`, `"Const"`,
    /// `"Relation"`, `"Integral"`, `"Limit"`, `"Sum"`, `"Product"`, `"Order"`,
    /// `"Float"`, ...
    #[getter]
    fn op_kind(&self) -> PyResult<&'static str> {
        let arena = self.ctx.read()?;
        Ok(op_kind_tag(&arena, self.id))
    }

    /// Direct child expressions in canonical order (`()` for atoms).
    #[getter]
    fn args(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arena = self.ctx.read()?;
        let children = arena.children_of(self.id);
        let mut items = Vec::with_capacity(children.len());
        for &child in children {
            items.push(
                Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), child))?
                    .into_any()
                    .unbind(),
            );
        }
        Ok(PyTuple::new(py, items)?.into_any().unbind())
    }

    /// Reconstructor of this node, mirroring SymPy's `Basic.func`.
    ///
    /// For every node with a public constructor this is the constructor object
    /// itself (`Add`, `Mul`, `Pow`, `Symbol`, `Integer`, `Rational`, `Float`,
    /// `sin`, ..., `parallel`, `Eq`), so `expr.func(*expr.args) == expr`.
    /// Custom functions and constants return a bound partial of
    /// `custom_fun` / `_const_from_id`; inert nodes without a constructor
    /// return their `op_kind` tag.
    #[getter]
    fn func(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arena = self.ctx.read()?;
        let simple: Option<&'static str> = match arena.op(self.id) {
            Op::Add => Some("Add"),
            Op::Mul => Some("Mul"),
            Op::Pow => Some("Pow"),
            Op::Sym => Some("Symbol"),
            Op::Zero | Op::Int => Some("Integer"),
            Op::Rat => Some("Rational"),
            Op::Fun => arena.fun_kind(self.id).map(fun_kind_name),
            Op::Ext => match arena.ext_of(self.id) {
                Some(ext) => match ext.kind {
                    ExtKind::Parallel => Some("Parallel"),
                    ExtKind::Relation => RelOp::from_u16(ext.sub).map(|op| match op {
                        RelOp::Eq => "Eq",
                        RelOp::Ne => "Ne",
                        RelOp::Lt => "Lt",
                        RelOp::Le => "Le",
                        RelOp::Gt => "Gt",
                        RelOp::Ge => "Ge",
                    }),
                    ExtKind::Float => Some("Float"),
                    _ => None,
                },
                None => None,
            },
        };
        if let Some(name) = simple {
            drop(arena);
            return Ok(py.import("zym.sympy_compat")?.getattr(name)?.unbind());
        }
        if let Some(sym) = arena.fun_custom_symbol(self.id) {
            let name = arena.symbols.name(sym).to_string();
            drop(arena);
            let ctor = py.import("zym.sympy_compat")?.getattr("Function")?;
            return Ok(ctor.call1((name,))?.unbind());
        }
        if let Some(ext) = arena.ext_of(self.id) {
            if ext.kind == ExtKind::Const {
                let cid = ext.sub;
                drop(arena);
                let ctor = py.import("zym.sympy_compat")?.getattr("_const_from_id")?;
                let partial = py
                    .import("functools")?
                    .getattr("partial")?
                    .call1((ctor, cid))?;
                return Ok(partial.unbind());
            }
        }
        let tag = op_kind_tag(&arena, self.id);
        drop(arena);
        Ok(PyString::new(py, tag).into_any().unbind())
    }

    /// Symbol / function / constant name (`None` for other node kinds).
    #[getter]
    fn name(&self) -> PyResult<Option<String>> {
        let arena = self.ctx.read()?;
        Ok(node_name(&arena, self.id))
    }

    /// Numerator of an exact leaf (`Integer(3).p == 3`), else `None`.
    #[getter]
    fn p(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let arena = self.ctx.read()?;
        let Some(coeff) = arena.coeff_of(self.id) else {
            return Ok(None);
        };
        let (num, _) = coeff_parts(&arena, coeff);
        drop(arena);
        Ok(Some(py_int_from_text(py, &num)?))
    }

    /// Denominator of an exact leaf (`Rational(3, 2).q == 2`), else `None`.
    #[getter]
    fn q(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        let arena = self.ctx.read()?;
        let Some(coeff) = arena.coeff_of(self.id) else {
            return Ok(None);
        };
        let (_, den) = coeff_parts(&arena, coeff);
        drop(arena);
        Ok(Some(py_int_from_text(py, &den)?))
    }

    /// Decimal digits of an exact integer leaf (`O(1)` bridge getter).
    fn as_int_str(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) != Op::Int {
            return Err(type_err("as_int_str() needs an integer leaf"));
        }
        let coeff = arena
            .coeff_of(self.id)
            .ok_or_else(|| type_err("as_int_str() needs an integer leaf"))?;
        Ok(coeff_parts(&arena, coeff).0)
    }

    /// `(numerator, denominator)` decimal strings of an exact leaf.
    fn as_rat_strs(&self) -> PyResult<(String, String)> {
        let arena = self.ctx.read()?;
        let op = arena.op(self.id);
        if op != Op::Int && op != Op::Rat {
            return Err(type_err(
                "as_rat_strs() needs an exact integer/rational leaf",
            ));
        }
        let coeff = arena
            .coeff_of(self.id)
            .ok_or_else(|| type_err("as_rat_strs() needs an exact leaf"))?;
        Ok(coeff_parts(&arena, coeff))
    }

    /// Value of an `f64` leaf.
    fn as_float(&self) -> PyResult<f64> {
        let arena = self.ctx.read()?;
        if let Some(bf) = arena.bigfloat_of(self.id) {
            return Ok(bf.to_f64());
        }
        let ext = arena
            .ext_of(self.id)
            .filter(|e| e.kind == ExtKind::Float)
            .ok_or_else(|| type_err("as_float() needs a float leaf"))?;
        Ok(f64::from_bits(ext.aux_u64()))
    }

    /// Full decimal text of a BigFloat leaf.
    fn as_bigfloat_str(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        let bf = arena
            .bigfloat_of(self.id)
            .ok_or_else(|| type_err("as_bigfloat_str() needs a BigFloat leaf"))?;
        Ok(bf.to_decimal_string(zym_core::prec_to_dps(bf.prec)))
    }

    /// Binary precision of a BigFloat leaf.
    #[getter]
    fn bigfloat_prec(&self) -> PyResult<Option<u32>> {
        let arena = self.ctx.read()?;
        Ok(arena.bigfloat_of(self.id).map(|bf| bf.prec))
    }

    /// Symbol name of a `Sym` leaf.
    fn sym_name(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) != Op::Sym {
            return Err(type_err("sym_name() needs a symbol leaf"));
        }
        Ok(arena
            .symbols
            .name(SymbolId(arena.node(self.id).payload))
            .to_string())
    }

    /// Builtin (lower-case) or custom function name of a `Fun` node.
    fn fun_name(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) != Op::Fun {
            return Err(type_err("fun_name() needs a function node"));
        }
        match arena.fun_kind(self.id) {
            Some(kind) => Ok(fun_kind_name(kind).to_string()),
            None => arena
                .fun_custom_symbol(self.id)
                .map(|sym| arena.symbols.name(sym).to_string())
                .ok_or_else(|| type_err("custom function node has no name")),
        }
    }

    /// Display name of a constant leaf (`"pi"`, `"E"`, `"oo"`, ...).
    fn const_name(&self) -> PyResult<String> {
        let arena = self.ctx.read()?;
        arena
            .const_id(self.id)
            .map(|cid| const_id_name(cid).to_string())
            .ok_or_else(|| type_err("const_name() needs a constant leaf"))
    }

    /// Direction of an inert `Limit` node (`"+-"`, `"+"`, `"-"`), else `None`.
    #[getter]
    fn limit_dir(&self) -> PyResult<Option<&'static str>> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).and_then(|ext| {
            if ext.kind != ExtKind::Limit {
                return None;
            }
            Some(match ext.sub {
                1 => "+",
                2 => "-",
                _ => "+-",
            })
        }))
    }

    /// `True` for an `Add` node.
    #[getter(is_Add)]
    fn is_add(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Add)
    }

    /// `True` for a `Mul` node.
    #[getter(is_Mul)]
    fn is_mul(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Mul)
    }

    /// `True` for a `Pow` node.
    #[getter(is_Pow)]
    fn is_pow(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Pow)
    }

    /// `True` for a symbol leaf.
    #[getter(is_Symbol)]
    fn is_symbol(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Sym)
    }

    /// `True` for an exact integer leaf.
    #[getter(is_Integer)]
    fn is_integer(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Int)
    }

    /// `True` for an exact rational leaf.
    #[getter(is_Rational)]
    fn is_rational(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Rat)
    }

    /// `True` for an `f64` leaf.
    #[getter(is_Float)]
    fn is_float(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(matches!(
            arena.ext_of(self.id).map(|e| e.kind),
            Some(ExtKind::Float | ExtKind::BigFloat)
        ))
    }

    /// `True` for integer/rational/float leaves.
    #[getter(is_Number)]
    fn is_number(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        let op = arena.op(self.id);
        Ok(op == Op::Int
            || op == Op::Rat
            || matches!(
                arena.ext_of(self.id).map(|e| e.kind),
                Some(ExtKind::Float | ExtKind::BigFloat)
            ))
    }

    /// `True` when the expression has no free symbols.
    #[getter(is_number)]
    fn is_number_expr(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(zym_rules::free_symbols(&arena, self.id).is_empty())
    }

    /// `True` for a builtin or custom function call.
    #[getter(is_Function)]
    fn is_function(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Fun)
    }

    /// `True` for leaves with no children (numbers, symbols, constants).
    #[getter(is_Atom)]
    fn is_atom(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.children_of(self.id).is_empty()
            && (arena.op(self.id).is_leaf()
                || matches!(
                    arena.ext_of(self.id).map(|e| e.kind),
                    Some(ExtKind::Float) | Some(ExtKind::BigFloat) | Some(ExtKind::Const)
                )))
    }

    /// `True` for a mathematical constant leaf.
    #[getter(is_Constant)]
    fn is_constant(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Const))
    }

    /// `True` for an equality (`Eq`) relation.
    #[getter(is_Equality)]
    fn is_equality(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena
            .ext_of(self.id)
            .map(|e| e.kind == ExtKind::Relation && e.sub == zym_core::RelOp::Eq as u16)
            .unwrap_or(false))
    }

    /// `True` for an inert `Integral` node.
    #[getter(is_Integral)]
    fn is_integral(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Integral))
    }

    /// `True` for an inert `Limit` node.
    #[getter(is_Limit)]
    fn is_limit(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Limit))
    }

    /// `True` for an inert `Sum` node.
    #[getter(is_Sum)]
    fn is_sum(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Sum))
    }

    /// `True` for an inert `Product` node.
    #[getter(is_Product)]
    fn is_product(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Product))
    }

    /// `True` for an `Order` node.
    #[getter(is_Order)]
    fn is_order(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Order))
    }

    /// `True` for a `Parallel` (circuit) node.
    #[getter(is_Parallel)]
    fn is_parallel(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Parallel))
    }

    /// `True` for the canonical zero node.
    #[getter(is_Zero)]
    fn is_zero_node(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Zero)
    }

    /// Splits into `(numerator, denominator)`.
    fn as_numer_denom(&self) -> PyResult<(PyExpr, PyExpr)> {
        let arena = self.ctx.read()?;
        let (num, den) = split_num_den(&arena, self.id);
        Ok((
            PyExpr::new(Arc::clone(&self.ctx), num),
            PyExpr::new(Arc::clone(&self.ctx), den),
        ))
    }

    /// Numerically evaluates a ground expression.
    ///
    /// With no `n` (or `n <= 15`) this keeps the fast binary64 path and
    /// returns a Python `float`/`complex` (or the rewritten expression when
    /// symbols remain). With `n > 15` or `chop=True` it runs the pure-Rust
    /// adaptive `evalf_mp` and returns a `BigFloat` expression tree.
    #[pyo3(signature = (subs=None, n=None, chop=None))]
    fn evalf(
        &self,
        py: Python<'_>,
        subs: Option<&Bound<'_, PyAny>>,
        n: Option<u32>,
        chop: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        // SymPy accepts `expr.evalf(25)` as a precision as well as
        // `expr.evalf(subs={...})`; the first positional argument is overloaded.
        let mut n = n;
        let mut subs = subs;
        if let Some(obj) = subs {
            if n.is_none() && (obj.is_instance_of::<PyInt>() || obj.is_instance_of::<PyFloat>()) {
                n = Some(obj.extract::<u32>()?);
                subs = None;
            }
        }
        let target = match subs {
            Some(obj) if !obj.is_none() => self.subs_from_object(py, obj)?,
            _ => PyExpr::new(Arc::clone(&self.ctx), self.id),
        };
        let high_precision = n.map(|d| d > 15).unwrap_or(false) || chop.unwrap_or(false);
        if high_precision {
            let dps = n.unwrap_or(15).max(15);
            let prec = zym_core::dps_to_prec(dps);
            let arena = self.ctx.read()?;
            let id = zym_poly::evalf_mp_full(
                &arena,
                RegionKind::Base,
                target.id,
                prec,
                chop.unwrap_or(false),
            );
            drop(arena);
            return Ok(Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))?
                .into_any()
                .unbind());
        }
        match target.numeric_value()? {
            Some((re, im)) if im == 0.0 => Ok(PyFloat::new(py, re).into_any().unbind()),
            Some((re, im)) => Ok(PyComplex::from_doubles(py, re, im).into_any().unbind()),
            None => Ok(Bound::new(py, target)?.into_any().unbind()),
        }
    }

    /// Pure-Rust arbitrary-precision evaluation (always returns an expression).
    #[pyo3(signature = (dps=15, chop=false))]
    fn evalf_mp(&self, dps: u32, chop: bool) -> PyResult<PyExpr> {
        let prec = zym_core::dps_to_prec(dps.max(1));
        let arena = self.ctx.read()?;
        let id = zym_poly::evalf_mp_full(&arena, RegionKind::Base, self.id, prec, chop);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Splits into `(real, imaginary)` parts.
    fn as_real_imag(&self) -> PyResult<(PyExpr, PyExpr)> {
        let arena = self.ctx.read()?;
        let (re, im) = zym_rules::as_real_imag(&arena, RegionKind::Base, self.id);
        drop(arena);
        Ok((
            PyExpr::new(Arc::clone(&self.ctx), re),
            PyExpr::new(Arc::clone(&self.ctx), im),
        ))
    }

    /// Symbolic real part.
    fn re(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = zym_rules::re_expr(&arena, RegionKind::Base, self.id);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbolic imaginary part.
    fn im(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = zym_rules::im_expr(&arena, RegionKind::Base, self.id);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbolic complex conjugate.
    fn conjugate(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = zym_rules::conjugate_expr(&arena, RegionKind::Base, self.id);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbolic argument.
    fn arg(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let id = zym_rules::arg_expr(&arena, RegionKind::Base, self.id);
        drop(arena);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    /// SymPy-style `is_constant()`: true when no free symbols remain.
    #[pyo3(name = "is_constant")]
    fn is_constant_method(&self) -> PyResult<bool> {
        let arena = self.ctx.read()?;
        Ok(zym_rules::free_symbols(&arena, self.id).is_empty())
    }

    /// Converts this expression to a SymPy object.
    ///
    /// Imports `sympy` lazily (only when called); `import zym` never does.
    /// With `expand_parallel=True` (default) a circuit `Parallel` node becomes
    /// the exact rational impedance; with `False` it becomes
    /// `sympy.Function("Parallel")(...)`.
    #[pyo3(signature = (expand_parallel=true))]
    fn to_sympy(&self, py: Python<'_>, expand_parallel: bool) -> PyResult<Py<PyAny>> {
        let bridge = py.import("zym.sympy_bridge")?;
        let me = Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), self.id))?;
        Ok(bridge
            .getattr("to_sympy")?
            .call1((me, expand_parallel))?
            .unbind())
    }

    /// `float(expr)` for a ground real expression.
    fn __float__(&self) -> PyResult<f64> {
        match self.numeric_value()? {
            Some((re, im)) => {
                if im != 0.0 {
                    return Err(value("float() of a complex-valued expression"));
                }
                Ok(re)
            }
            None => Err(value("float() needs a numeric expression")),
        }
    }

    /// `complex(expr)` for a ground expression.
    fn __complex__(&self, py: Python<'_>) -> PyResult<Py<PyComplex>> {
        match self.numeric_value()? {
            Some((re, im)) => Ok(PyComplex::from_doubles(py, re, im).unbind()),
            None => Err(value("complex() needs a numeric expression")),
        }
    }

    /// `int(expr)` for an exact integer leaf.
    fn __int__(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) != Op::Int {
            return Err(type_err("int() needs an integer expression"));
        }
        let coeff = arena
            .coeff_of(self.id)
            .ok_or_else(|| value("int() needs an integer expression"))?;
        let (num, _) = coeff_parts(&arena, coeff);
        drop(arena);
        py_int_from_text(py, &num)
    }

    /// `abs(expr)` builds the symbolic `Abs` node.
    fn __abs__(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        Ok(PyExpr::new(
            Arc::clone(&self.ctx),
            arena.fun(RegionKind::Base, FunKind::Abs, &[self.id]),
        ))
    }
}

fn format_order(canonical: bool) -> zym_syntax::DisplayOrder {
    if canonical {
        zym_syntax::DisplayOrder::Canonical
    } else {
        zym_syntax::DisplayOrder::Pretty
    }
}

/// Builds `zym.Float(x)` / `zym.Rational(p, q)` / `zym.Integer(n)` expressions
/// in the default context.
fn significant_digits(text: &str) -> u32 {
    let mut digits = 0u32;
    let mut started = false;
    for byte in text.bytes() {
        match byte {
            b'0' if !started => {}
            b'0'..=b'9' => {
                started = true;
                digits += 1;
            }
            b'.' => {}
            b'e' | b'E' => break,
            b'+' | b'-' => {}
            _ => return 0,
        }
    }
    digits
}

/// Builds `zym.Float(x, dps=None)`.
///
/// `dps <= 15` keeps the binary64 leaf (with `_dps` metadata); `dps > 15`
/// interns a native arbitrary-precision `ExtKind::BigFloat` parsed from the
/// decimal text without a binary64 intermediate.
#[pyfunction]
#[pyo3(name = "Float", signature = (x, dps=None))]
pub fn py_float(x: &Bound<'_, PyAny>, dps: Option<u32>) -> PyResult<PyExpr> {
    let ctx = crate::context::global_state();
    if let Ok(expr) = x.cast::<PyExpr>() {
        let expr = expr.get();
        if !Arc::ptr_eq(&expr.ctx, &ctx) {
            return Err(value("cannot copy a Float between zym.Context instances"));
        }
        if let Some(d) = dps {
            ctx.set_float_dps(expr.id, d);
        }
        return Ok(PyExpr::new(ctx, expr.id));
    }

    enum Source {
        Text(String),
        Float(f64),
        Rational(String, String),
    }
    let source = if x.is_instance_of::<PyString>() {
        Source::Text(x.extract::<String>()?)
    } else if x.is_instance_of::<PyInt>() {
        Source::Text(x.str()?.to_string())
    } else if let (Ok(num), Ok(den)) = (x.getattr("numerator"), x.getattr("denominator")) {
        if num.is_instance_of::<PyInt>() && den.is_instance_of::<PyInt>() {
            Source::Rational(num.str()?.to_string(), den.str()?.to_string())
        } else {
            Source::Float(x.extract::<f64>()?)
        }
    } else {
        Source::Float(x.extract::<f64>()?)
    };

    let requested = match (dps, &source) {
        (Some(d), _) => d.max(1),
        (None, Source::Text(text)) => {
            let digits = significant_digits(text);
            if digits > 15 {
                digits
            } else {
                15
            }
        }
        (None, _) => 15,
    };

    let arena = ctx.read()?;
    let id = if requested <= 15 {
        let value = match &source {
            Source::Text(text) => text
                .trim()
                .parse::<f64>()
                .map_err(|_| value(format!("cannot interpret {text:?} as a float")))?,
            Source::Float(v) => *v,
            Source::Rational(n, d) => {
                let num = n.trim().parse::<f64>().unwrap_or(f64::NAN);
                let den = d.trim().parse::<f64>().unwrap_or(f64::NAN);
                num / den
            }
        };
        let id = arena.float(RegionKind::Base, value);
        if dps.is_some() {
            ctx.set_float_dps(id, requested);
        }
        id
    } else {
        let prec = zym_core::dps_to_prec(requested);
        let value = match &source {
            Source::Text(text) => zym_core::BigFloat::parse_decimal(text, prec)
                .map_err(|e| value(format!("invalid arbitrary-precision float {text:?}: {e}")))?,
            Source::Float(v) => zym_core::BigFloat::from_f64(*v, prec),
            Source::Rational(n, d) => {
                let num = n
                    .trim()
                    .parse::<Integer>()
                    .map_err(|_| value(format!("cannot interpret {n:?} as an integer")))?;
                let den = d
                    .trim()
                    .parse::<Integer>()
                    .map_err(|_| value(format!("cannot interpret {d:?} as an integer")))?;
                let rational = BigVal::from_parts(num, den).ok_or_else(value_zero)?;
                zym_core::BigFloat::from_bigval(&rational, prec)
            }
        };
        let id = arena.bigfloat(RegionKind::Base, value);
        if arena.bigfloat_of(id).is_none() {
            // Exact zero canonicalizes to the binary64 zero leaf; retain the
            // requested precision metadata so `_prec`/`_dps` stay meaningful.
            ctx.set_float_dps(id, requested);
        }
        id
    };
    drop(arena);
    Ok(PyExpr::new(ctx, id))
}

/// Exact rational from two Python integers of any size.
#[pyfunction]
#[pyo3(name = "Rational")]
pub fn py_rational(num: &Bound<'_, PyAny>, den: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    if !num.is_instance_of::<PyInt>() || !den.is_instance_of::<PyInt>() {
        return Err(type_err(
            "Rational(numerator, denominator) needs two integers",
        ));
    }
    let n = num.str()?.to_string();
    let d = den.str()?.to_string();
    let ctx = crate::context::global_state();
    let arena = ctx.read()?;
    let id = rational_from_str(&arena, &n, &d)?;
    drop(arena);
    Ok(PyExpr::new(ctx, id))
}

/// Exact integer (any size) in the default context.
#[pyfunction]
#[pyo3(name = "Integer")]
pub fn py_integer(v: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
    if !v.is_instance_of::<PyInt>() {
        return Err(type_err("Integer(x) needs an integer"));
    }
    let ctx = crate::context::global_state();
    let arena = ctx.read()?;
    let id = if let Ok(small) = v.extract::<i64>() {
        arena.int(RegionKind::Base, small)
    } else {
        big_int_from_str(&arena, &v.str()?.to_string())?
    };
    drop(arena);
    Ok(PyExpr::new(ctx, id))
}

/// `zym.parallel(a, b, ...)`.
#[pyfunction]
#[pyo3(signature = (*args))]
pub fn parallel(args: &Bound<'_, pyo3::types::PyTuple>) -> PyResult<PyExpr> {
    if args.is_empty() {
        return Err(value("parallel() needs at least one argument"));
    }
    let ctx = args
        .get_item(0)
        .ok()
        .and_then(|first| {
            first
                .cast::<PyExpr>()
                .ok()
                .map(|e| Arc::clone(&e.get().ctx))
        })
        .unwrap_or_else(crate::context::global_state);
    let pending = prepare_all(&ctx, args.iter())?;
    let arena = ctx.read()?;
    let ids = mount_all(&arena, &pending)?;
    let id = arena.parallel(RegionKind::Base, &ids);
    drop(arena);
    Ok(PyExpr::new(ctx, id))
}

// ----------------------------------------------------------------------
// Read-only AST introspection, numeric evaluation and the SymPy hook
// ----------------------------------------------------------------------

/// Lower-case name of a builtin function node (`sin`, `sqrt`, `Abs`, ...).
pub(crate) fn fun_kind_name(kind: FunKind) -> &'static str {
    match kind {
        FunKind::Sin => "sin",
        FunKind::Cos => "cos",
        FunKind::Tan => "tan",
        FunKind::Cot => "cot",
        FunKind::Sec => "sec",
        FunKind::Csc => "csc",
        FunKind::Exp => "exp",
        FunKind::Log => "log",
        FunKind::Sqrt => "sqrt",
        FunKind::Abs => "Abs",
        FunKind::Sinh => "sinh",
        FunKind::Cosh => "cosh",
        FunKind::Tanh => "tanh",
        FunKind::Asin => "asin",
        FunKind::Atan => "atan",
    }
}

/// Display name of a mathematical constant leaf.
pub(crate) fn const_id_name(id: ConstId) -> &'static str {
    match id {
        ConstId::Pi => "pi",
        ConstId::E => "E",
        ConstId::I => "I",
        ConstId::Infinity => "oo",
        ConstId::NegInfinity => "-oo",
        ConstId::NaN => "nan",
        ConstId::Zoo => "zoo",
        ConstId::EulerGamma => "EulerGamma",
        ConstId::Catalan => "Catalan",
        ConstId::GoldenRatio => "GoldenRatio",
    }
}

/// Canonical tag of a node kind (`Expr.op_kind`).
fn op_kind_tag(arena: &Arena, id: ExprId) -> &'static str {
    match arena.op(id) {
        Op::Zero => "Zero",
        Op::Int => "Int",
        Op::Rat => "Rat",
        Op::Sym => "Sym",
        Op::Add => "Add",
        Op::Mul => "Mul",
        Op::Pow => "Pow",
        Op::Fun => "Fun",
        Op::Ext => match arena.ext_of(id).map(|e| e.kind) {
            Some(ExtKind::Relation) => "Relation",
            Some(ExtKind::Logic) => "Logic",
            Some(ExtKind::Set) => "Set",
            Some(ExtKind::Piecewise) => "Piecewise",
            Some(ExtKind::Integral) => "Integral",
            Some(ExtKind::Limit) => "Limit",
            Some(ExtKind::Sum) => "Sum",
            Some(ExtKind::Product) => "Product",
            Some(ExtKind::RootOf) => "RootOf",
            Some(ExtKind::Complex) => "Complex",
            Some(ExtKind::Float) => "Float",
            Some(ExtKind::BigFloat) => "BigFloat",
            Some(ExtKind::Const) => "Const",
            Some(ExtKind::Special) => "Special",
            Some(ExtKind::Order) => "Order",
            Some(ExtKind::Parallel) => "Parallel",
            None => "Ext",
        },
    }
}

/// Symbol / function / constant name of a node (`Expr.name`).
fn node_name(arena: &Arena, id: ExprId) -> Option<String> {
    match arena.op(id) {
        Op::Sym => Some(
            arena
                .symbols
                .name(SymbolId(arena.node(id).payload))
                .to_string(),
        ),
        Op::Fun => match arena.fun_kind(id) {
            Some(kind) => Some(fun_kind_name(kind).to_string()),
            None => arena
                .fun_custom_symbol(id)
                .map(|sym| arena.symbols.name(sym).to_string()),
        },
        Op::Ext => match arena.const_id(id) {
            Some(cid) => Some(const_id_name(cid).to_string()),
            None => None,
        },
        _ => None,
    }
}

/// True when `exp` is a numeric leaf with a negative value.
fn is_negative_exponent(arena: &Arena, exp: ExprId) -> bool {
    arena
        .coeff_of(exp)
        .map(|c| c.is_negative(arena.big_for(RegionKind::Base)))
        .unwrap_or(false)
}

/// Splits an expression into `(numerator, denominator)` without simplifying.
///
/// Only negative integer/rational powers of `Mul`/`Pow` nodes move down, which
/// matches `as_numer_denom()` on a canonical rational expression while staying
/// O(children) and allocation-free apart from the rebuilt products.
fn split_num_den(arena: &Arena, id: ExprId) -> (ExprId, ExprId) {
    let one = arena.int(RegionKind::Base, 1);
    let mut num: Vec<ExprId> = Vec::new();
    let mut den: Vec<ExprId> = Vec::new();
    let push = |branch: ExprId, num: &mut Vec<ExprId>, den: &mut Vec<ExprId>| {
        if arena.op(branch) == Op::Pow {
            let args = arena.children_of(branch);
            if args.len() == 2 && is_negative_exponent(arena, args[1]) {
                let positive = arena.neg(RegionKind::Base, args[1]);
                den.push(arena.pow(RegionKind::Base, args[0], positive));
                return;
            }
        }
        num.push(branch);
    };
    match arena.op(id) {
        Op::Mul => {
            for &child in arena.children_of(id) {
                push(child, &mut num, &mut den);
            }
        }
        Op::Rat => {
            // `Rational(p, q).as_numer_denom() == (p, q)`.
            if let Some(coeff) = arena.coeff_of(id) {
                let (p, q) = coeff_parts(arena, coeff);
                if let Ok(p) = p.parse::<i128>() {
                    if let Ok(q) = q.parse::<i128>() {
                        return (
                            arena.int(RegionKind::Base, p as i64),
                            arena.int(RegionKind::Base, q as i64),
                        );
                    }
                }
            }
            push(id, &mut num, &mut den);
        }
        _ => push(id, &mut num, &mut den),
    }
    let numerator = match num.len() {
        0 => one,
        1 => num[0],
        _ => arena.mul(RegionKind::Base, &num),
    };
    let denominator = match den.len() {
        0 => one,
        1 => den[0],
        _ => arena.mul(RegionKind::Base, &den),
    };
    (numerator, denominator)
}

/// Extracts `(numerator, denominator)` decimal strings of an exact leaf.
fn coeff_parts(arena: &Arena, c: Coeff8) -> (String, String) {
    if let Some(v) = c.as_small_int() {
        return (v.to_string(), "1".to_string());
    }
    if let Some((n, d)) = c.as_small_rat() {
        return (n.to_string(), d.to_string());
    }
    let text = c.to_string_value(arena.big_of_coeff(c));
    match text.split_once('/') {
        Some((n, d)) => (n.to_string(), d.to_string()),
        None => (text, "1".to_string()),
    }
}

/// Builds a Python `int` from a decimal string (arbitrary precision).
fn py_int_from_text(py: Python<'_>, text: &str) -> PyResult<Py<PyAny>> {
    Ok(py
        .import("builtins")?
        .getattr("int")?
        .call1((text,))?
        .unbind())
}

/// True when `obj` should be treated as a single substitution target rather
/// than a sequence of targets.
fn is_scalar_target(obj: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(obj.cast::<PyExpr>().is_ok()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_none()
        || is_sympy_object(obj)?)
}

/// A substitution target before the arena lock is taken.
pub(crate) enum SymbolKey {
    Expr(ExprId),
    Name(String),
}

/// One `(target, value)` substitution pending arena interning.
pub(crate) struct PendingPair {
    key: SymbolKey,
    value: Coerced,
}

fn prepare_symbol(ctx: &Arc<CtxState>, obj: &Bound<'_, PyAny>) -> PyResult<SymbolKey> {
    if let Ok(expr) = obj.cast::<PyExpr>() {
        let expr = expr.get();
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(value(
                "cannot combine expressions from different zym.Context instances",
            ));
        }
        return Ok(SymbolKey::Expr(expr.id));
    }
    if let Ok(name) = obj.extract::<String>() {
        return Ok(SymbolKey::Name(name));
    }
    if is_sympy_object(obj)? {
        if let Some(id) = foreign_sympy_id(obj.py(), ctx, obj)? {
            return Ok(SymbolKey::Expr(id));
        }
    }
    Err(type_err("expected a symbol expression or a symbol name"))
}

fn mount_symbol(arena: &Arena, ctx: &Arc<CtxState>, key: &SymbolKey) -> PyResult<SymbolId> {
    match key {
        SymbolKey::Expr(id) => expr_symbol(arena, *id),
        SymbolKey::Name(name) => ctx.symbol(arena, name),
    }
}

/// Parses every supported `subs` argument form into prepared pairs.
///
/// Accepted, mirroring SymPy:
/// * `subs({x: 1, y: z + 1})`
/// * `subs(x, 1)`
/// * `subs([(x, 1), (y, 2)])`
/// * `subs([x, y], [1, 2])` (simultaneous)
/// * `subs(x=1)` keyword form
///
/// This phase may call arbitrary Python (`__iter__`, `__float__`, ...) and
/// must run before the caller acquires the arena lock.
pub(crate) fn prepare_subs_pairs(
    ctx: &Arc<CtxState>,
    args: &Bound<'_, PyTuple>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<PendingPair>> {
    let mut pairs: Vec<PendingPair> = Vec::new();
    if let Some(kwargs) = kwargs {
        for (key, val) in kwargs.iter() {
            let name: String = key.extract()?;
            pairs.push(PendingPair {
                key: SymbolKey::Name(name),
                value: prepare(ctx, &val)?,
            });
        }
    }
    let collect_pairs = |obj: &Bound<'_, PyAny>| -> PyResult<Vec<PendingPair>> {
        let mut out = Vec::new();
        for item in obj.try_iter()? {
            let item = item?;
            let parts: Vec<Bound<'_, PyAny>> = item.try_iter()?.collect::<PyResult<_>>()?;
            if parts.len() != 2 {
                return Err(type_err("subs() pairs must contain exactly 2 items"));
            }
            out.push(PendingPair {
                key: prepare_symbol(ctx, &parts[0])?,
                value: prepare(ctx, &parts[1])?,
            });
        }
        Ok(out)
    };
    match args.len() {
        0 => {}
        1 => {
            let obj = args.get_item(0)?;
            if let Ok(dict) = obj.cast::<PyDict>() {
                for (key, val) in dict.iter() {
                    pairs.push(PendingPair {
                        key: prepare_symbol(ctx, &key)?,
                        value: prepare(ctx, &val)?,
                    });
                }
            } else if is_scalar_target(&obj)? {
                return Err(type_err(
                    "subs() needs a mapping or an (old, new) pair, not a single value",
                ));
            } else {
                pairs.extend(collect_pairs(&obj)?);
            }
        }
        2 => {
            let old = args.get_item(0)?;
            let new = args.get_item(1)?;
            if is_scalar_target(&old)? || is_scalar_target(&new)? {
                pairs.push(PendingPair {
                    key: prepare_symbol(ctx, &old)?,
                    value: prepare(ctx, &new)?,
                });
            } else {
                // Simultaneous `subs([x, y], [1, 2])`.
                let olds: Vec<Bound<'_, PyAny>> = old.try_iter()?.collect::<PyResult<_>>()?;
                let news: Vec<Bound<'_, PyAny>> = new.try_iter()?.collect::<PyResult<_>>()?;
                if olds.len() != news.len() {
                    return Err(value("subs() needs the same number of old and new values"));
                }
                for (o, n) in olds.iter().zip(news.iter()) {
                    pairs.push(PendingPair {
                        key: prepare_symbol(ctx, o)?,
                        value: prepare(ctx, n)?,
                    });
                }
            }
        }
        _ => {
            return Err(type_err(
                "subs() takes a mapping, an (old, new) pair or a list of pairs",
            ))
        }
    }
    Ok(pairs)
}

/// Interns prepared substitution pairs. Performs no Python calls.
pub(crate) fn mount_subs_pairs(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    pairs: &[PendingPair],
) -> PyResult<Vec<(SymbolId, ExprId)>> {
    let mut out = Vec::with_capacity(pairs.len());
    for pair in pairs {
        out.push((
            mount_symbol(arena, ctx, &pair.key)?,
            pair.value.mount(arena)?,
        ));
    }
    Ok(out)
}

impl PyExpr {
    /// Applies a mapping / list-of-pairs substitution object (`evalf(subs=...)`).
    fn subs_from_object(&self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<PyExpr> {
        let args = PyTuple::new(py, [obj.clone()])?;
        let state = Arc::clone(&self.ctx);
        let worker = Arc::clone(&state);
        let id = self.id;
        let pending = prepare_subs_pairs(&self.ctx, &args, None)?;
        let pairs = {
            let arena = self.ctx.read()?;
            mount_subs_pairs(&arena, &self.ctx, &pending)?
        };
        let out = py.detach(move || -> PyResult<ExprId> {
            let arena = worker.read()?;
            Ok(zym_rules::subs(&arena, id, &pairs))
        })?;
        Ok(PyExpr::new(state, out))
    }

    /// Numeric `(re, im)` value of a ground expression, or `None` when free
    /// symbols remain.
    fn numeric_value(&self) -> PyResult<Option<(f64, f64)>> {
        let arena = self.ctx.read()?;
        if !zym_rules::free_symbols(&arena, self.id).is_empty() {
            return Ok(None);
        }
        let program = zym_jit::compile_multi(&arena, &[self.id], &[], &[]).map_err(from_jit)?;
        drop(arena);
        let mut out = [[0.0f64; 2]; 1];
        {
            let mut cols: [&mut [[f64; 2]]; 1] = [&mut out];
            program
                .eval_multi_complex_aos_into(&[], &[], &mut cols)
                .map_err(from_jit)?;
        }
        Ok(Some((out[0][0], out[0][1])))
    }
}
