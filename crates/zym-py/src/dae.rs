//! Python bindings and zero-copy NumPy entry points for the templated
//! differentiable implicit DAE engine (`zym-dae`).

use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::Arc;

use parking_lot::Mutex;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyList};
use zym_core::{ExprId, RegionKind, SimdMode, SymbolId};
use zym_dae::{
    AdjointStorage, ControlId, ControlSchedule, DaeBuilder, DaeCompiledModel, DaeError, DaeSystem,
    DaeWorkspace, DiscreteAdjointPlan, InitialCondition, KernelTemplateDef, LinearCoeff,
    LinearizedFreqPlan, ParamBinding, ParamId, StateId, SteadyConfig, SteadyPlan, TimeStepper,
    TransientConfig, TransientPlan,
};

use crate::buffer_check::{self, check_disjoint, check_py_nd_buffer, get_buffer, ByteRange, Elem};
use crate::context::{global_state, Context as PyContext, CtxState};
use crate::error::{runtime, type_err, value};
use crate::expr::{expr_symbol, prepare, PyExpr};

fn map_dae_err(err: DaeError) -> PyErr {
    match err {
        DaeError::ArenaMismatch
        | DaeError::EmptySystem
        | DaeError::NonSquareSystem { .. }
        | DaeError::InvalidTemplate(_)
        | DaeError::InvalidIndex(_)
        | DaeError::InvalidConfig(_)
        | DaeError::LengthMismatch { .. } => value(err.to_string()),
        DaeError::StructurallySingular
        | DaeError::SingularJacobian(_)
        | DaeError::TransientDidNotConverge { .. }
        | DaeError::Jit(_) => runtime(err.to_string()),
    }
}

fn parse_simd_mode(mode: &str) -> PyResult<SimdMode> {
    match mode {
        "auto" => Ok(SimdMode::Auto),
        "off" | "scalar" => Ok(SimdMode::Off),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" => Ok(SimdMode::Avx512),
        other => Err(value(format!(
            "mode must be 'auto', 'off'/'scalar', 'avx2', or 'avx512', got {other:?}"
        ))),
    }
}

fn parse_stepper(method: &str) -> PyResult<TimeStepper> {
    match method {
        "bdf1" | "euler" => Ok(TimeStepper::Bdf1),
        "trapezoidal" | "trap" => Ok(TimeStepper::Trapezoidal),
        "bdf2" => Ok(TimeStepper::Bdf2),
        other => Err(value(format!(
            "method must be 'bdf1', 'trapezoidal'/'trap', or 'bdf2', got {other:?}"
        ))),
    }
}

fn parse_init_mode(init_mode: &str) -> PyResult<InitialCondition> {
    match init_mode {
        "given" | "fixed" => Ok(InitialCondition::Fixed),
        "steady" => Ok(InitialCondition::Steady),
        other => Err(value(format!(
            "init_mode must be 'given'/'fixed' or 'steady', got {other:?}"
        ))),
    }
}

fn parse_adjoint_storage(storage: &str) -> PyResult<AdjointStorage> {
    match storage {
        "auto" => Ok(AdjointStorage::Auto),
        "linear_shared_lu" => Ok(AdjointStorage::LinearSharedLu),
        "cached_lu" => Ok(AdjointStorage::CachedLu),
        "trajectory_recompute" => Ok(AdjointStorage::TrajectoryRecompute),
        "binomial_checkpoint" => Ok(AdjointStorage::BinomialCheckpoint { max_snapshots: 32 }),
        other => Err(value(format!(
            "storage must be 'auto', 'linear_shared_lu', 'cached_lu', 'trajectory_recompute', or 'binomial_checkpoint', got {other:?}"
        ))),
    }
}

fn coerce_symbol(
    ctx: &Arc<CtxState>,
    obj: &Bound<'_, PyAny>,
    what: &str,
) -> PyResult<(String, SymbolId)> {
    if let Ok(name) = obj.extract::<String>() {
        if name.trim().is_empty() {
            return Err(value(format!("{what} symbol name cannot be empty")));
        }
        let arena = ctx.read()?;
        let sym = arena.symbol(&name);
        return Ok((name, sym));
    }
    if let Ok(expr) = obj.cast::<PyExpr>() {
        let e = expr.get();
        if !Arc::ptr_eq(&e.ctx, ctx) {
            return Err(value("cannot mix zym.Expr from a different Context"));
        }
        let arena = ctx.read()?;
        let sym = expr_symbol(&arena, e.id)
            .map_err(|_| value(format!("{what} must be a single symbol")))?;
        let name = arena.symbols.name(sym).to_string();
        return Ok((name, sym));
    }
    Err(type_err(format!(
        "{what} must be a str or single-symbol zym.Expr"
    )))
}

fn coerce_expr_in_ctx(ctx: &Arc<CtxState>, obj: &Bound<'_, PyAny>) -> PyResult<ExprId> {
    let prepared = prepare(ctx, obj)?;
    let arena = ctx.read()?;
    prepared.mount(&arena)
}

fn extract_f64_vec(obj: &Bound<'_, PyAny>, expected: usize, what: &str) -> PyResult<Vec<f64>> {
    if let Ok(buf) = pyo3::buffer::PyUntypedBuffer::get(obj) {
        let checked = buffer_check::check_py_buffer_flat(&buf, Elem::F64, false)?;
        if checked.n != expected {
            return Err(value(format!(
                "{what} length mismatch: expected {expected}, got {}",
                checked.n
            )));
        }
        let slice =
            unsafe { std::slice::from_raw_parts(checked.range.start as *const f64, checked.n) };
        return Ok(slice.to_vec());
    }
    let mut out = Vec::with_capacity(expected);
    for item in obj.try_iter()? {
        out.push(item?.extract::<f64>()?);
    }
    if out.len() != expected {
        return Err(value(format!(
            "{what} length mismatch: expected {expected}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

fn f64_ndarray(py: Python<'_>, values: &[f64]) -> PyResult<Py<PyAny>> {
    if let Ok(np) = py.import("numpy") {
        let list = PyList::new(py, values)?;
        return Ok(np
            .call_method1("asarray", (list,))?
            .call_method1("astype", ("float64",))?
            .unbind());
    }
    let arr = py.import("array")?;
    Ok(arr.call_method1("array", ("d", values.to_vec()))?.unbind())
}

struct BorrowedF64In {
    _buf: pyo3::buffer::PyUntypedBuffer,
    range: ByteRange,
    len: usize,
}

impl BorrowedF64In {
    fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.range.start as *const f64, self.len) }
        }
    }
}

struct BorrowedF64Out {
    _buf: pyo3::buffer::PyUntypedBuffer,
    range: ByteRange,
    len: usize,
}

impl BorrowedF64Out {
    fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.range.start as *mut f64, self.len) }
        }
    }
}

struct BorrowedC128Out {
    _buf: pyo3::buffer::PyUntypedBuffer,
    range: ByteRange,
    len: usize,
}

impl BorrowedC128Out {
    fn as_mut_slice(&mut self) -> &mut [[f64; 2]] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.range.start as *mut [f64; 2], self.len) }
        }
    }
}

fn borrow_nd_f64_in(
    obj: &Bound<'_, PyAny>,
    shape: &[usize],
    what: &str,
) -> PyResult<BorrowedF64In> {
    let buf = get_buffer(obj)?;
    let checked = check_py_nd_buffer(&buf, Elem::F64, false, shape, what)?;
    Ok(BorrowedF64In {
        _buf: buf,
        range: checked.range,
        len: checked.n,
    })
}

fn borrow_nd_f64_out(
    obj: &Bound<'_, PyAny>,
    shape: &[usize],
    what: &str,
) -> PyResult<BorrowedF64Out> {
    let buf = get_buffer(obj)?;
    let checked = check_py_nd_buffer(&buf, Elem::F64, true, shape, what)?;
    Ok(BorrowedF64Out {
        _buf: buf,
        range: checked.range,
        len: checked.n,
    })
}

fn borrow_1d_or_2d_f64_in(
    obj: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    what: &str,
) -> PyResult<BorrowedF64In> {
    let buf = get_buffer(obj)?;
    let checked = if cols == 1 && buf.shape() == [rows] {
        check_py_nd_buffer(&buf, Elem::F64, false, &[rows], what)?
    } else {
        check_py_nd_buffer(&buf, Elem::F64, false, &[rows, cols], what)?
    };
    Ok(BorrowedF64In {
        _buf: buf,
        range: checked.range,
        len: checked.n,
    })
}

fn borrow_1d_or_2d_c128_out(
    obj: &Bound<'_, PyAny>,
    rows: usize,
    cols: usize,
    what: &str,
) -> PyResult<BorrowedC128Out> {
    let buf = get_buffer(obj)?;
    let checked = if cols == 1 && buf.shape() == [rows] {
        check_py_nd_buffer(&buf, Elem::Complex128, true, &[rows], what)?
    } else {
        check_py_nd_buffer(&buf, Elem::Complex128, true, &[rows, cols], what)?
    };
    Ok(BorrowedC128Out {
        _buf: buf,
        range: checked.range,
        len: checked.n,
    })
}

/// Parameter binding slot for a reusable `KernelTemplateDef` instance.
#[pyclass(name = "ParamBinding", module = "zym", from_py_object)]
#[derive(Clone, Copy, Debug)]
pub struct PyParamBinding {
    inner: ParamBinding,
}

#[pymethods]
impl PyParamBinding {
    #[staticmethod]
    fn const_val(value: f64) -> Self {
        Self {
            inner: ParamBinding::Const(value),
        }
    }

    #[staticmethod]
    fn global_param(param: u32) -> Self {
        Self {
            inner: ParamBinding::Global(param),
        }
    }

    #[staticmethod]
    fn affine(param: u32, scale: f64, offset: f64) -> Self {
        Self {
            inner: ParamBinding::Affine {
                param,
                scale,
                offset,
            },
        }
    }
}

/// Equation-signature reusable nonlinear/stencil kernel template.
#[pyclass(name = "KernelTemplateDef", module = "zym")]
pub struct PyKernelTemplateDef {
    ctx: Arc<CtxState>,
    inner: KernelTemplateDef,
}

#[pymethods]
impl PyKernelTemplateDef {
    #[new]
    #[pyo3(signature = (state_vars, control_vars, param_vars, q_exprs, f_exprs, *, time_var=None, ctx=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        state_vars: &Bound<'_, PyAny>,
        control_vars: &Bound<'_, PyAny>,
        param_vars: &Bound<'_, PyAny>,
        q_exprs: &Bound<'_, PyAny>,
        f_exprs: &Bound<'_, PyAny>,
        time_var: Option<&Bound<'_, PyAny>>,
        ctx: Option<&PyContext>,
    ) -> PyResult<Self> {
        let state = ctx
            .map(|c| Arc::clone(&c.state))
            .unwrap_or_else(global_state);
        let mut state_ports = Vec::new();
        for item in state_vars.try_iter()? {
            let item = item?;
            state_ports.push(coerce_symbol(&state, &item, "template state_var")?.1);
        }
        let mut control_ports = Vec::new();
        for item in control_vars.try_iter()? {
            let item = item?;
            control_ports.push(coerce_symbol(&state, &item, "template control_var")?.1);
        }
        let mut param_slots = Vec::new();
        for item in param_vars.try_iter()? {
            let item = item?;
            param_slots.push(coerce_symbol(&state, &item, "template param_var")?.1);
        }
        let mut q_ids = Vec::new();
        for item in q_exprs.try_iter()? {
            let item = item?;
            q_ids.push(coerce_expr_in_ctx(&state, &item)?);
        }
        let mut f_ids = Vec::new();
        for item in f_exprs.try_iter()? {
            let item = item?;
            f_ids.push(coerce_expr_in_ctx(&state, &item)?);
        }
        let time_sym = match time_var {
            Some(tv) if !tv.is_none() => Some(coerce_symbol(&state, tv, "time_var")?.1),
            _ => None,
        };
        Ok(Self {
            ctx: state,
            inner: KernelTemplateDef {
                state_ports,
                control_ports,
                param_slots,
                time_sym,
                q_exprs: q_ids,
                f_exprs: f_ids,
            },
        })
    }
}

/// Incremental builder for semi-explicit Index-1 implicit DAE systems.
#[pyclass(name = "DaeBuilder", module = "zym")]
pub struct PyDaeBuilder {
    ctx: Arc<CtxState>,
    states: Vec<(SymbolId, zym_dae::StateKind, bool)>,
    controls: Vec<SymbolId>,
    params: Vec<SymbolId>,
    param_names: HashMap<String, usize>,
    state_names: HashMap<String, usize>,
    control_names: HashMap<String, usize>,
    linear_m: Vec<(usize, StateId, LinearCoeff)>,
    linear_g: Vec<(usize, StateId, LinearCoeff)>,
    linear_b: Vec<(usize, LinearCoeff)>,
    q_nl: Vec<(usize, ExprId)>,
    f_nl: Vec<(usize, ExprId)>,
    observables: Vec<ExprId>,
    kernel_instances: Vec<(
        KernelTemplateDef,
        Vec<StateId>,
        Vec<ControlId>,
        Vec<ParamBinding>,
        Vec<usize>,
    )>,
    baumgarte_constraints: Vec<(usize, ExprId, Vec<StateId>, Vec<StateId>, f64, f64)>,
    n_rows: usize,
}

impl PyDaeBuilder {
    fn resolve_linear_coeff(&self, obj: &Bound<'_, PyAny>) -> PyResult<LinearCoeff> {
        if let Ok(name) = obj.extract::<String>() {
            let Some(&pid) = self.param_names.get(&name) else {
                return Err(value(format!(
                    "unrecognized parameter name {name:?} in linear coefficient"
                )));
            };
            return Ok(LinearCoeff::Param(ParamId(pid)));
        }
        if let Ok(expr) = obj.cast::<PyExpr>() {
            let e = expr.get();
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(value("linear coefficient Expr belongs to another Context"));
            }
            let arena = self.ctx.read()?;
            if let Ok(sym) = expr_symbol(&arena, e.id) {
                if let Some((idx, _)) = self.params.iter().enumerate().find(|(_, &s)| s == sym) {
                    return Ok(LinearCoeff::Param(ParamId(idx)));
                }
            }
            return Ok(LinearCoeff::Expr(e.id));
        }
        if let Ok(v) = obj.extract::<f64>() {
            if !v.is_finite() {
                return Err(value("linear coefficient must be finite"));
            }
            return Ok(LinearCoeff::Const(v));
        }
        let eid = coerce_expr_in_ctx(&self.ctx, obj)?;
        Ok(LinearCoeff::Expr(eid))
    }

    fn resolve_state_id(&self, obj: &Bound<'_, PyAny>) -> PyResult<StateId> {
        if let Ok(idx) = obj.extract::<usize>() {
            if idx >= self.states.len() {
                return Err(value(format!("state index {idx} out of bounds")));
            }
            return Ok(StateId(idx));
        }
        if let Ok(name) = obj.extract::<String>() {
            if let Some(&idx) = self.state_names.get(&name) {
                return Ok(StateId(idx));
            }
            return Err(value(format!("unknown state {name:?}")));
        }
        if let Ok(expr) = obj.cast::<PyExpr>() {
            let e = expr.get();
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(value("state Expr belongs to another Context"));
            }
            let arena = self.ctx.read()?;
            let sym = expr_symbol(&arena, e.id).map_err(|_| value("state must be a symbol"))?;
            if let Some(idx) = self.states.iter().position(|(s, _, _)| *s == sym) {
                return Ok(StateId(idx));
            }
            return Err(value("symbol is not registered as a state"));
        }
        Err(type_err(
            "state must be an int index, str name, or symbol Expr",
        ))
    }

    fn resolve_control_id(&self, obj: &Bound<'_, PyAny>) -> PyResult<ControlId> {
        if let Ok(idx) = obj.extract::<usize>() {
            if idx >= self.controls.len() {
                return Err(value(format!("control index {idx} out of bounds")));
            }
            return Ok(ControlId(idx));
        }
        if let Ok(name) = obj.extract::<String>() {
            if let Some(&idx) = self.control_names.get(&name) {
                return Ok(ControlId(idx));
            }
            return Err(value(format!("unknown control {name:?}")));
        }
        if let Ok(expr) = obj.cast::<PyExpr>() {
            let e = expr.get();
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(value("control Expr belongs to another Context"));
            }
            let arena = self.ctx.read()?;
            let sym = expr_symbol(&arena, e.id).map_err(|_| value("control must be a symbol"))?;
            if let Some(idx) = self.controls.iter().position(|&s| s == sym) {
                return Ok(ControlId(idx));
            }
            return Err(value("symbol is not registered as a control"));
        }
        Err(type_err(
            "control must be an int index, str name, or symbol Expr",
        ))
    }

    fn resolve_param_idx(&self, obj: &Bound<'_, PyAny>) -> PyResult<u32> {
        if let Ok(idx) = obj.extract::<u32>() {
            if (idx as usize) >= self.params.len() {
                return Err(value(format!("parameter index {idx} out of bounds")));
            }
            return Ok(idx);
        }
        if let Ok(name) = obj.extract::<String>() {
            if let Some(&idx) = self.param_names.get(&name) {
                return Ok(idx as u32);
            }
            return Err(value(format!("unknown parameter {name:?}")));
        }
        if let Ok(expr) = obj.cast::<PyExpr>() {
            let e = expr.get();
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(value("param Expr belongs to another Context"));
            }
            let arena = self.ctx.read()?;
            let sym = expr_symbol(&arena, e.id).map_err(|_| value("param must be a symbol"))?;
            if let Some(idx) = self.params.iter().position(|&s| s == sym) {
                return Ok(idx as u32);
            }
            return Err(value("symbol is not registered as a parameter"));
        }
        Err(type_err(
            "parameter must be an int index, str name, or symbol Expr",
        ))
    }

    fn resolve_param_binding(&self, obj: &Bound<'_, PyAny>) -> PyResult<ParamBinding> {
        if let Ok(b) = obj.extract::<PyParamBinding>() {
            if let ParamBinding::Global(p) | ParamBinding::Affine { param: p, .. } = b.inner {
                if (p as usize) >= self.params.len() {
                    return Err(value(format!("parameter index {p} out of bounds")));
                }
            }
            return Ok(b.inner);
        }
        if let Ok(name) = obj.extract::<String>() {
            let p = self
                .param_names
                .get(&name)
                .copied()
                .ok_or_else(|| value(format!("unknown parameter name {name:?}")))?;
            return Ok(ParamBinding::Global(p as u32));
        }
        if let Ok((p_obj, scale, offset)) = obj.extract::<(Bound<'_, PyAny>, f64, f64)>() {
            let p = self.resolve_param_idx(&p_obj)?;
            return Ok(ParamBinding::Affine {
                param: p,
                scale,
                offset,
            });
        }
        if let Ok(v) = obj.extract::<f64>() {
            return Ok(ParamBinding::Const(v));
        }
        Err(type_err(
            "param binding must be ParamBinding, float, registered param str, or (param, scale, offset)",
        ))
    }

    fn next_unstamped_row(&self) -> usize {
        for r in 0..self.n_rows {
            let used = self.linear_m.iter().any(|&(row, _, _)| row == r)
                || self.linear_g.iter().any(|&(row, _, _)| row == r)
                || self.linear_b.iter().any(|&(row, _)| row == r)
                || self.q_nl.iter().any(|&(row, _)| row == r)
                || self.f_nl.iter().any(|&(row, _)| row == r)
                || self.baumgarte_constraints.iter().any(|&(row, ..)| row == r);
            if !used {
                return r;
            }
        }
        self.n_rows
    }

    fn build_system<'a>(&self, arena: &'a zym_core::Arena) -> DaeSystem {
        let mut b = DaeBuilder::new(arena);
        let mut sids = Vec::with_capacity(self.states.len());
        for &(sym, kind, reg) in &self.states {
            let sid = match kind {
                zym_dae::StateKind::Differential => b.add_differential_state(sym),
                zym_dae::StateKind::Algebraic => b.add_algebraic_state(sym),
            };
            b.set_regularizable(sid, reg);
            sids.push(sid);
        }
        for &sym in &self.controls {
            b.add_control(sym);
        }
        for &sym in &self.params {
            b.add_param(sym);
        }
        for &(row, col, coeff) in &self.linear_m {
            b.add_linear_m(row, col, coeff);
        }
        for &(row, col, coeff) in &self.linear_g {
            b.add_linear_g(row, col, coeff);
        }
        for &(row, coeff) in &self.linear_b {
            b.add_linear_b(row, coeff);
        }
        for &(row, expr) in &self.q_nl {
            b.add_q_nl(row, expr);
        }
        for &(row, expr) in &self.f_nl {
            b.add_f_nl(row, expr);
        }
        for &obs in &self.observables {
            b.add_observable(obs);
        }
        for (def, sp, cp, pb, rows) in &self.kernel_instances {
            b.add_kernel_instance(def, sp, cp, pb, rows);
        }
        for (row, h_expr, q_vars, v_vars, alpha, beta) in &self.baumgarte_constraints {
            b.reduce_index_baumgarte(*row, *h_expr, q_vars, v_vars, *alpha, *beta);
        }
        b.build()
    }
}

#[pymethods]
impl PyDaeBuilder {
    #[new]
    #[pyo3(signature = (ctx=None))]
    fn new(ctx: Option<&PyContext>) -> Self {
        let state = ctx
            .map(|c| Arc::clone(&c.state))
            .unwrap_or_else(global_state);
        Self {
            ctx: state,
            states: Vec::new(),
            controls: Vec::new(),
            params: Vec::new(),
            param_names: HashMap::new(),
            state_names: HashMap::new(),
            control_names: HashMap::new(),
            linear_m: Vec::new(),
            linear_g: Vec::new(),
            linear_b: Vec::new(),
            q_nl: Vec::new(),
            f_nl: Vec::new(),
            observables: Vec::new(),
            kernel_instances: Vec::new(),
            baumgarte_constraints: Vec::new(),
            n_rows: 0,
        }
    }

    #[pyo3(signature = (var, kind="differential"))]
    fn add_state(&mut self, var: &Bound<'_, PyAny>, kind: &str) -> PyResult<usize> {
        let sk = match kind {
            "differential" | "diff" => zym_dae::StateKind::Differential,
            "algebraic" | "alg" => zym_dae::StateKind::Algebraic,
            other => {
                return Err(value(format!(
                    "state kind must be 'differential' or 'algebraic', got {other:?}"
                )))
            }
        };
        let (name, sym) = coerce_symbol(&self.ctx, var, "state")?;
        let idx = self.states.len();
        let reg = matches!(sk, zym_dae::StateKind::Differential);
        self.states.push((sym, sk, reg));
        self.state_names.insert(name, idx);
        self.n_rows = self.n_rows.max(self.states.len());
        Ok(idx)
    }

    fn set_regularizable(&mut self, state: &Bound<'_, PyAny>, regularizable: bool) -> PyResult<()> {
        let sid = self.resolve_state_id(state)?;
        self.states[sid.0].2 = regularizable;
        Ok(())
    }

    fn add_control(&mut self, var: &Bound<'_, PyAny>) -> PyResult<usize> {
        let (name, sym) = coerce_symbol(&self.ctx, var, "control")?;
        let idx = self.controls.len();
        self.controls.push(sym);
        self.control_names.insert(name, idx);
        Ok(idx)
    }

    fn add_param(&mut self, var: &Bound<'_, PyAny>) -> PyResult<usize> {
        let (name, sym) = coerce_symbol(&self.ctx, var, "param")?;
        let idx = self.params.len();
        self.params.push(sym);
        self.param_names.insert(name, idx);
        Ok(idx)
    }

    fn time_symbol(&self) -> PyResult<PyExpr> {
        let arena = self.ctx.read()?;
        let sym = arena.symbol(zym_dae::TIME_SYMBOL_NAME);
        let id = arena.intern_sym(RegionKind::Base, sym);
        Ok(PyExpr::new(Arc::clone(&self.ctx), id))
    }

    fn add_linear_m(
        &mut self,
        row: usize,
        col: &Bound<'_, PyAny>,
        coeff: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let sid = self.resolve_state_id(col)?;
        let c = self.resolve_linear_coeff(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_m.push((row, sid, c));
        Ok(())
    }

    fn add_linear_g(
        &mut self,
        row: usize,
        col: &Bound<'_, PyAny>,
        coeff: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let sid = self.resolve_state_id(col)?;
        let c = self.resolve_linear_coeff(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_g.push((row, sid, c));
        Ok(())
    }

    fn add_linear_b(&mut self, row: usize, coeff: &Bound<'_, PyAny>) -> PyResult<()> {
        let c = self.resolve_linear_coeff(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_b.push((row, c));
        Ok(())
    }

    fn add_q_nl(&mut self, row: usize, expr: &Bound<'_, PyAny>) -> PyResult<()> {
        let eid = coerce_expr_in_ctx(&self.ctx, expr)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.q_nl.push((row, eid));
        Ok(())
    }

    fn add_f_nl(&mut self, row: usize, expr: &Bound<'_, PyAny>) -> PyResult<()> {
        let eid = coerce_expr_in_ctx(&self.ctx, expr)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.f_nl.push((row, eid));
        Ok(())
    }

    fn add_residual(&mut self, row: usize, expr: &Bound<'_, PyAny>) -> PyResult<()> {
        self.add_f_nl(row, expr)
    }

    fn add_conservation(&mut self, row: usize, expr: &Bound<'_, PyAny>) -> PyResult<()> {
        self.add_q_nl(row, expr)
    }

    fn add_observable(&mut self, expr: &Bound<'_, PyAny>) -> PyResult<usize> {
        let eid = coerce_expr_in_ctx(&self.ctx, expr)?;
        let idx = self.observables.len();
        self.observables.push(eid);
        Ok(idx)
    }

    fn add_kernel_instance(
        &mut self,
        template: &PyKernelTemplateDef,
        state_ports: &Bound<'_, PyAny>,
        control_ports: &Bound<'_, PyAny>,
        param_bindings: &Bound<'_, PyAny>,
        target_rows: Vec<usize>,
    ) -> PyResult<()> {
        if !Arc::ptr_eq(&template.ctx, &self.ctx) {
            return Err(value("KernelTemplateDef belongs to another Context"));
        }
        let mut sp = Vec::new();
        for item in state_ports.try_iter()? {
            sp.push(self.resolve_state_id(&item?)?);
        }
        let mut cp = Vec::new();
        for item in control_ports.try_iter()? {
            cp.push(self.resolve_control_id(&item?)?);
        }
        let mut pb = Vec::new();
        for item in param_bindings.try_iter()? {
            pb.push(self.resolve_param_binding(&item?)?);
        }
        if let Some(&max_r) = target_rows.iter().max() {
            self.n_rows = self.n_rows.max(max_r + 1);
        }
        self.kernel_instances
            .push((template.inner.clone(), sp, cp, pb, target_rows));
        Ok(())
    }

    #[pyo3(signature = (h_expr, q_vars, v_vars, alpha, beta, *, row=None))]
    fn reduce_index_baumgarte(
        &mut self,
        h_expr: &Bound<'_, PyAny>,
        q_vars: &Bound<'_, PyAny>,
        v_vars: &Bound<'_, PyAny>,
        alpha: f64,
        beta: f64,
        row: Option<usize>,
    ) -> PyResult<usize> {
        let heid = coerce_expr_in_ctx(&self.ctx, h_expr)?;
        let mut qs = Vec::new();
        for item in q_vars.try_iter()? {
            qs.push(self.resolve_state_id(&item?)?);
        }
        let mut vs = Vec::new();
        for item in v_vars.try_iter()? {
            vs.push(self.resolve_state_id(&item?)?);
        }
        if qs.len() != vs.len() {
            return Err(value("q_vars and v_vars must have equal length"));
        }
        let target_row = row.unwrap_or_else(|| self.next_unstamped_row());
        self.n_rows = self.n_rows.max(target_row + 1);
        self.baumgarte_constraints
            .push((target_row, heid, qs, vs, alpha, beta));
        Ok(target_row)
    }

    #[getter]
    fn n_states(&self) -> usize {
        self.states.len()
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[getter]
    fn n_controls(&self) -> usize {
        self.controls.len()
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.params.len()
    }

    fn compile(&self, py: Python<'_>) -> PyResult<PyDaeModel> {
        let compiled = py.detach(|| -> PyResult<Arc<DaeCompiledModel>> {
            let arena = self.ctx.read()?;
            let sys = self.build_system(&arena);
            let m = sys.compile(&arena).map_err(map_dae_err)?;
            Ok(Arc::new(m))
        })?;
        Ok(PyDaeModel::from_compiled(compiled))
    }
}

/// Compiled, immutable, thread-safe Index-1 DAE model with cached solvers
/// (`SteadyPlan`, `LinearizedFreqPlan`, `TransientPlan`, `DiscreteAdjointPlan`)
/// and reusable internal workspace.
#[pyclass(name = "DaeModel", module = "zym")]
pub struct PyDaeModel {
    model: Arc<DaeCompiledModel>,
    steady: SteadyPlan,
    freq: LinearizedFreqPlan,
    transient: TransientPlan,
    adjoint: DiscreteAdjointPlan,
    workspace: Mutex<DaeWorkspace>,
}

impl PyDaeModel {
    fn from_compiled(model: Arc<DaeCompiledModel>) -> Self {
        let wk = model.new_workspace();
        let steady = SteadyPlan::new(model.clone());
        let freq = LinearizedFreqPlan::new(model.clone());
        let transient = TransientPlan::new(model.clone());
        let adjoint = DiscreteAdjointPlan::new(model.clone());
        Self {
            model,
            steady,
            freq,
            transient,
            adjoint,
            workspace: Mutex::new(wk),
        }
    }
}

#[pymethods]
impl PyDaeModel {
    #[getter]
    fn n_states(&self) -> usize {
        self.model.n_states()
    }

    #[getter]
    fn n_controls(&self) -> usize {
        self.model.n_controls()
    }

    #[getter]
    fn n_params(&self) -> usize {
        self.model.n_params()
    }

    #[getter]
    fn n_observables(&self) -> usize {
        self.model.n_observables()
    }

    #[getter]
    fn template_count(&self) -> usize {
        self.model.template_count()
    }

    #[getter]
    fn instance_count(&self) -> usize {
        self.model.instance_count()
    }

    #[getter]
    fn is_linear_in_x(&self) -> bool {
        self.model.is_linear_in_x()
    }

    #[getter]
    fn is_lti_jacobian(&self) -> bool {
        self.model.is_lti_jacobian()
    }

    #[getter]
    fn compile_time_secs(&self) -> f64 {
        self.model.compile_time_secs()
    }

    #[pyo3(signature = (params, u0=None, *, tol=None, init=None, mode="auto"))]
    fn steady_solve_checked(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        u0: Option<&Bound<'_, PyAny>>,
        tol: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let p = extract_f64_vec(params, self.model.n_params(), "params")?;
        let u = match u0 {
            Some(obj) if !obj.is_none() => extract_f64_vec(obj, self.model.n_controls(), "u0")?,
            _ => vec![0.0; self.model.n_controls()],
        };
        let mut x = match init {
            Some(obj) if !obj.is_none() => extract_f64_vec(obj, self.model.n_states(), "init")?,
            _ => vec![0.0; self.model.n_states()],
        };
        let simd_mode = parse_simd_mode(mode)?;
        let mut cfg = SteadyConfig::default();
        cfg.simd_mode = simd_mode;
        if let Some(t) = tol {
            if !t.is_finite() || t <= 0.0 {
                return Err(value("tol must be positive and finite"));
            }
            cfg.abs_tol = t;
            cfg.rel_tol = t;
            cfg.step_tol = t;
        }
        let res = py
            .detach(|| {
                let mut wk = self.workspace.lock();
                self.steady
                    .solve_checked_into(&p, &u, &mut x, &cfg, &mut wk)
            })
            .map_err(map_dae_err)?;
        let arr = f64_ndarray(py, &x)?;
        Ok((arr, res.converged, res.iters, res.residual)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    #[pyo3(signature = (params_2d, out_x_2d, *, u0_2d=None, mode="auto", tol=None))]
    fn steady_solve_batch_into(
        &self,
        py: Python<'_>,
        params_2d: &Bound<'_, PyAny>,
        out_x_2d: &Bound<'_, PyAny>,
        u0_2d: Option<&Bound<'_, PyAny>>,
        mode: &str,
        tol: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.model.n_params();
        let n = self.model.n_states();
        let nu = self.model.n_controls();

        let p_buf = get_buffer(params_2d)?;
        let x_buf = get_buffer(out_x_2d)?;
        let x_shape = x_buf.shape().to_vec();
        if x_shape.len() != 2 || x_shape[1] != n {
            return Err(value(format!(
                "out_x_2d must have shape (n_corners, {n}), got {x_shape:?}"
            )));
        }
        let n_corners = x_shape[0];
        let p_checked =
            check_py_nd_buffer(&p_buf, Elem::F64, false, &[n_corners, np], "params_2d")?;
        let x_checked = check_py_nd_buffer(&x_buf, Elem::F64, true, &[n_corners, n], "out_x_2d")?;

        let u0_guard = match u0_2d {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[n_corners, nu], "u0_2d")?),
            _ => None,
        };
        let mut in_ranges = vec![p_checked.range];
        if let Some(ref ug) = u0_guard {
            in_ranges.push(ug.range);
        }
        check_disjoint(&[x_checked.range], &in_ranges).map_err(value)?;

        let simd_mode = parse_simd_mode(mode)?;
        let mut cfg = SteadyConfig::default();
        cfg.simd_mode = simd_mode;
        if let Some(t) = tol {
            if !t.is_finite() || t <= 0.0 {
                return Err(value("tol must be positive and finite"));
            }
            cfg.abs_tol = t;
            cfg.rel_tol = t;
            cfg.step_tol = t;
        }

        let p_slice = if p_checked.n == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(p_checked.range.start as *const f64, p_checked.n) }
        };
        let x_slice = if x_checked.n == 0 {
            &mut []
        } else {
            unsafe {
                std::slice::from_raw_parts_mut(x_checked.range.start as *mut f64, x_checked.n)
            }
        };
        let u_slice = u0_guard.as_ref().map(|ug| ug.as_slice());

        let mut conv = vec![false; n_corners];
        let mut iters = vec![0usize; n_corners];
        let mut residuals = vec![0.0f64; n_corners];
        py.detach(|| {
            let mut wk = self.workspace.lock();
            self.steady.solve_batch_into(
                n_corners,
                p_slice,
                u_slice,
                x_slice,
                &mut conv,
                &mut iters,
                &mut residuals,
                &cfg,
                &mut wk,
            )
        })
        .map_err(map_dae_err)?;

        Ok((conv, iters, residuals)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    #[pyo3(signature = (params, dloss_dx, grad_p_out, *, u0=None, grad_u0_out=None, tol=None, x_star=None))]
    #[allow(clippy::too_many_arguments)]
    fn steady_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        dloss_dx: &Bound<'_, PyAny>,
        grad_p_out: &Bound<'_, PyAny>,
        u0: Option<&Bound<'_, PyAny>>,
        grad_u0_out: Option<&Bound<'_, PyAny>>,
        tol: Option<f64>,
        x_star: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<bool> {
        let np = self.model.n_params();
        let nu = self.model.n_controls();
        let n = self.model.n_states();

        let p_in = borrow_nd_f64_in(params, &[np], "params")?;
        let dl_in = borrow_nd_f64_in(dloss_dx, &[n], "dloss_dx")?;
        let mut gp_out = borrow_nd_f64_out(grad_p_out, &[np], "grad_p_out")?;
        let u_in = match u0 {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[nu], "u0")?),
            _ => None,
        };
        let x_in = match x_star {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[n], "x_star")?),
            _ => None,
        };
        let mut gu_out = match grad_u0_out {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_out(obj, &[nu], "grad_u0_out")?),
            _ => None,
        };

        let mut in_ranges = vec![p_in.range, dl_in.range];
        if let Some(ref ui) = u_in {
            in_ranges.push(ui.range);
        }
        if let Some(ref xi) = x_in {
            in_ranges.push(xi.range);
        }
        let mut out_ranges = vec![gp_out.range];
        if let Some(ref go) = gu_out {
            out_ranges.push(go.range);
        }
        check_disjoint(&out_ranges, &in_ranges).map_err(value)?;

        let mut cfg = SteadyConfig::default();
        if let Some(t) = tol {
            if !t.is_finite() || t <= 0.0 {
                return Err(value("tol must be positive and finite"));
            }
            cfg.abs_tol = t;
            cfg.rel_tol = t;
            cfg.step_tol = t;
        }

        let u_default = vec![0.0f64; nu];
        let u_slice = u_in.as_ref().map(|x| x.as_slice()).unwrap_or(&u_default);
        let mut gu_scratch = vec![0.0f64; nu];
        let gu_slice = match gu_out.as_mut() {
            Some(g) => g.as_mut_slice(),
            None => &mut gu_scratch,
        };
        let mut x_solve_buf = vec![0.0f64; n];

        let converged = py
            .detach(|| -> Result<bool, DaeError> {
                let mut wk = self.workspace.lock();
                let (xs_ref, ok) = match &x_in {
                    Some(xi) => (xi.as_slice(), true),
                    None => {
                        let r = self.steady.solve_checked_into(
                            p_in.as_slice(),
                            u_slice,
                            &mut x_solve_buf,
                            &cfg,
                            &mut wk,
                        )?;
                        (&x_solve_buf[..], r.converged)
                    }
                };
                self.steady.solve_vjp_into(
                    p_in.as_slice(),
                    u_slice,
                    xs_ref,
                    dl_in.as_slice(),
                    gp_out.as_mut_slice(),
                    gu_slice,
                    &cfg,
                    &mut wk,
                )?;
                Ok(ok)
            })
            .map_err(map_dae_err)?;
        Ok(converged)
    }

    #[pyo3(signature = (params, freqs_hz, out_h_complex, *, u0=None, x_star=None, u_in=None))]
    #[allow(clippy::too_many_arguments)]
    fn freq_sweep_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        out_h_complex: &Bound<'_, PyAny>,
        u0: Option<&Bound<'_, PyAny>>,
        x_star: Option<&Bound<'_, PyAny>>,
        u_in: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let np = self.model.n_params();
        let nu = self.model.n_controls();
        let n = self.model.n_states();
        let ny = self.model.n_observables();

        let p_in = borrow_nd_f64_in(params, &[np], "params")?;
        let f_buf = get_buffer(freqs_hz)?;
        let f_checked = buffer_check::check_py_buffer_flat(&f_buf, Elem::F64, false)?;
        let n_freqs = f_checked.n;
        let f_slice =
            unsafe { std::slice::from_raw_parts(f_checked.range.start as *const f64, n_freqs) };

        let out_cols = if ny > 0 { ny } else { n };
        let mut h_out =
            borrow_1d_or_2d_c128_out(out_h_complex, n_freqs, out_cols, "out_h_complex")?;
        let u0_in = match u0 {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[nu], "u0")?),
            _ => None,
        };
        let xs_in = match x_star {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[n], "x_star")?),
            _ => None,
        };

        let mut in_ranges = vec![p_in.range, f_checked.range];
        if let Some(ref u) = u0_in {
            in_ranges.push(u.range);
        }
        if let Some(ref x) = xs_in {
            in_ranges.push(x.range);
        }
        check_disjoint(&[h_out.range], &in_ranges).map_err(value)?;

        let u_ac_vec: Vec<[f64; 2]> = match u_in {
            Some(obj) if !obj.is_none() => {
                let b = get_buffer(obj)?;
                if let Ok(chk) = buffer_check::check_py_nd_buffer(
                    &b,
                    Elem::Complex128,
                    false,
                    &if nu == 1 && b.shape() == [n_freqs] {
                        vec![n_freqs]
                    } else {
                        vec![n_freqs, nu]
                    },
                    "u_in",
                ) {
                    let sl = unsafe {
                        std::slice::from_raw_parts(chk.range.start as *const [f64; 2], chk.n)
                    };
                    sl.to_vec()
                } else {
                    let reals = extract_f64_vec(obj, nu, "u_in")?;
                    let mut v = Vec::with_capacity(n_freqs * nu);
                    for _ in 0..n_freqs {
                        for &r in &reals {
                            v.push([r, 0.0]);
                        }
                    }
                    v
                }
            }
            _ => {
                let mut v = vec![[0.0, 0.0]; n_freqs * nu];
                if nu > 0 {
                    for k in 0..n_freqs {
                        v[k * nu] = [1.0, 0.0];
                    }
                }
                v
            }
        };

        let freqs_s: Vec<[f64; 2]> = f_slice.iter().map(|&hz| [0.0, TAU * hz]).collect();
        let u0_default = vec![0.0f64; nu];
        let u0_slice = u0_in.as_ref().map(|x| x.as_slice()).unwrap_or(&u0_default);
        let cfg = SteadyConfig::default();

        py.detach(|| -> Result<(), DaeError> {
            let mut wk = self.workspace.lock();
            wk.ensure_freq_points(n_freqs);
            let mut xs_buf = vec![0.0f64; n];
            let xs_ref = match &xs_in {
                Some(xi) => xi.as_slice(),
                None => {
                    self.steady.solve_checked_into(
                        p_in.as_slice(),
                        u0_slice,
                        &mut xs_buf,
                        &cfg,
                        &mut wk,
                    )?;
                    &xs_buf[..]
                }
            };
            let h_slice = h_out.as_mut_slice();
            if ny > 0 {
                let mut x_scratch = vec![[0.0, 0.0]; n_freqs * n];
                self.freq.sweep_into(
                    p_in.as_slice(),
                    u0_slice,
                    xs_ref,
                    &freqs_s,
                    &u_ac_vec,
                    &mut x_scratch,
                    h_slice,
                    cfg.t0,
                    &mut wk,
                )
            } else {
                let mut y_empty = [];
                self.freq.sweep_into(
                    p_in.as_slice(),
                    u0_slice,
                    xs_ref,
                    &freqs_s,
                    &u_ac_vec,
                    h_slice,
                    &mut y_empty,
                    cfg.t0,
                    &mut wk,
                )
            }
        })
        .map_err(map_dae_err)
    }

    #[pyo3(signature = (params, freqs_hz, dloss_dh_re, dloss_dh_im, grad_p_out, *, u0=None, grad_u0_out=None, x_star=None, u_in=None))]
    #[allow(clippy::too_many_arguments)]
    fn freq_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        dloss_dh_re: &Bound<'_, PyAny>,
        dloss_dh_im: &Bound<'_, PyAny>,
        grad_p_out: &Bound<'_, PyAny>,
        u0: Option<&Bound<'_, PyAny>>,
        grad_u0_out: Option<&Bound<'_, PyAny>>,
        x_star: Option<&Bound<'_, PyAny>>,
        u_in: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let np = self.model.n_params();
        let nu = self.model.n_controls();
        let n = self.model.n_states();
        let ny = self.model.n_observables();

        let p_in = borrow_nd_f64_in(params, &[np], "params")?;
        let f_buf = get_buffer(freqs_hz)?;
        let f_checked = buffer_check::check_py_buffer_flat(&f_buf, Elem::F64, false)?;
        let n_freqs = f_checked.n;
        let f_slice =
            unsafe { std::slice::from_raw_parts(f_checked.range.start as *const f64, n_freqs) };

        let out_cols = if ny > 0 { ny } else { n };
        let dh_re = borrow_1d_or_2d_f64_in(dloss_dh_re, n_freqs, out_cols, "dloss_dh_re")?;
        let dh_im = borrow_1d_or_2d_f64_in(dloss_dh_im, n_freqs, out_cols, "dloss_dh_im")?;
        let mut gp_out = borrow_nd_f64_out(grad_p_out, &[np], "grad_p_out")?;
        let u0_in = match u0 {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[nu], "u0")?),
            _ => None,
        };
        let xs_in = match x_star {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_in(obj, &[n], "x_star")?),
            _ => None,
        };
        let mut gu_out = match grad_u0_out {
            Some(obj) if !obj.is_none() => Some(borrow_nd_f64_out(obj, &[nu], "grad_u0_out")?),
            _ => None,
        };

        let mut in_ranges = vec![p_in.range, f_checked.range, dh_re.range, dh_im.range];
        if let Some(ref u) = u0_in {
            in_ranges.push(u.range);
        }
        if let Some(ref x) = xs_in {
            in_ranges.push(x.range);
        }
        let mut out_ranges = vec![gp_out.range];
        if let Some(ref g) = gu_out {
            out_ranges.push(g.range);
        }
        check_disjoint(&out_ranges, &in_ranges).map_err(value)?;

        let u_ac_vec: Vec<[f64; 2]> = match u_in {
            Some(obj) if !obj.is_none() => {
                let reals = extract_f64_vec(obj, nu, "u_in")?;
                let mut v = Vec::with_capacity(n_freqs * nu);
                for _ in 0..n_freqs {
                    for &r in &reals {
                        v.push([r, 0.0]);
                    }
                }
                v
            }
            _ => {
                let mut v = vec![[0.0, 0.0]; n_freqs * nu];
                if nu > 0 {
                    for k in 0..n_freqs {
                        v[k * nu] = [1.0, 0.0];
                    }
                }
                v
            }
        };

        let freqs_s: Vec<[f64; 2]> = f_slice.iter().map(|&hz| [0.0, TAU * hz]).collect();
        let dl_pairs: Vec<[f64; 2]> = dh_re
            .as_slice()
            .iter()
            .zip(dh_im.as_slice().iter())
            .map(|(&re, &im)| [re, im])
            .collect();
        let u0_default = vec![0.0f64; nu];
        let u0_slice = u0_in.as_ref().map(|x| x.as_slice()).unwrap_or(&u0_default);
        let mut gu_scratch = vec![0.0f64; nu];
        let gu_slice = match gu_out.as_mut() {
            Some(g) => g.as_mut_slice(),
            None => &mut gu_scratch,
        };
        let cfg = SteadyConfig::default();

        py.detach(|| -> Result<(), DaeError> {
            let mut wk = self.workspace.lock();
            wk.ensure_freq_points(n_freqs);
            let mut xs_buf = vec![0.0f64; n];
            let xs_ref = match &xs_in {
                Some(xi) => xi.as_slice(),
                None => {
                    self.steady.solve_checked_into(
                        p_in.as_slice(),
                        u0_slice,
                        &mut xs_buf,
                        &cfg,
                        &mut wk,
                    )?;
                    &xs_buf[..]
                }
            };
            let (dl_dx, dl_dy) = if ny > 0 {
                (None, Some(&dl_pairs[..]))
            } else {
                (Some(&dl_pairs[..]), None)
            };
            self.freq.solve_vjp_into(
                p_in.as_slice(),
                u0_slice,
                xs_ref,
                &freqs_s,
                &u_ac_vec,
                dl_dx,
                dl_dy,
                gp_out.as_mut_slice(),
                gu_slice,
                cfg.t0,
                &mut wk,
            )
        })
        .map_err(map_dae_err)
    }

    #[pyo3(signature = (params, x0, dt, n_steps, out_traj, *, u_seq=None, method="bdf2", rannacher_steps=0, init_mode="given", mode="auto", t_start=0.0, force_nonlinear=false))]
    #[allow(clippy::too_many_arguments)]
    fn transient_solve_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
        dt: f64,
        n_steps: usize,
        out_traj: &Bound<'_, PyAny>,
        u_seq: Option<&Bound<'_, PyAny>>,
        method: &str,
        rannacher_steps: usize,
        init_mode: &str,
        mode: &str,
        t_start: f64,
        force_nonlinear: bool,
    ) -> PyResult<Py<PyAny>> {
        let np = self.model.n_params();
        let n = self.model.n_states();
        let nu = self.model.n_controls();

        let p_in = borrow_nd_f64_in(params, &[np], "params")?;
        let x0_in = borrow_nd_f64_in(x0, &[n], "x0")?;
        let mut traj_out = borrow_nd_f64_out(out_traj, &[n_steps + 1, n], "out_traj")?;
        let (u_guard, u_kind) = prepare_controls(u_seq, nu, n_steps)?;

        let mut in_ranges = vec![p_in.range, x0_in.range];
        if let Some(ref ug) = u_guard {
            in_ranges.push(ug.range);
        }
        check_disjoint(&[traj_out.range], &in_ranges).map_err(value)?;

        let cfg = TransientConfig {
            method: parse_stepper(method)?,
            rannacher_steps,
            ic: parse_init_mode(init_mode)?,
            t_start,
            dt,
            n_steps,
            simd_mode: parse_simd_mode(mode)?,
            force_nonlinear,
            ..Default::default()
        };

        let stats = py
            .detach(|| {
                let sched = build_schedule(&u_guard, u_kind, nu);
                let mut wk = self.workspace.lock();
                self.transient.solve_fixed_step_into(
                    p_in.as_slice(),
                    x0_in.as_slice(),
                    sched,
                    &cfg,
                    traj_out.as_mut_slice(),
                    &mut wk,
                )
            })
            .map_err(map_dae_err)?;

        let d = PyDict::new(py);
        d.set_item("converged", stats.converged)?;
        d.set_item("steps", stats.steps)?;
        d.set_item("newton_iters", stats.newton_iters)?;
        d.set_item("lu_factorizations", stats.lu_factorizations)?;
        d.set_item("used_linear_fast_path", stats.used_linear_fast_path)?;
        Ok(d.into_any().unbind())
    }

    #[pyo3(signature = (params_2d, x0_2d, dt, n_steps, out_traj_3d, *, u_seq=None, method="bdf2", rannacher_steps=0, mode="auto", t_start=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn transient_batch_into(
        &self,
        py: Python<'_>,
        params_2d: &Bound<'_, PyAny>,
        x0_2d: &Bound<'_, PyAny>,
        dt: f64,
        n_steps: usize,
        out_traj_3d: &Bound<'_, PyAny>,
        u_seq: Option<&Bound<'_, PyAny>>,
        method: &str,
        rannacher_steps: usize,
        mode: &str,
        t_start: f64,
    ) -> PyResult<Vec<bool>> {
        let np = self.model.n_params();
        let n = self.model.n_states();
        let nu = self.model.n_controls();

        let out_buf = get_buffer(out_traj_3d)?;
        let out_shape = out_buf.shape().to_vec();
        if out_shape.len() != 3 || out_shape[1] != n_steps + 1 || out_shape[2] != n {
            return Err(value(format!(
                "out_traj_3d must have shape (n_corners, {}, {n}), got {out_shape:?}",
                n_steps + 1
            )));
        }
        let n_corners = out_shape[0];
        let p_in = borrow_nd_f64_in(params_2d, &[n_corners, np], "params_2d")?;
        let x0_in = borrow_nd_f64_in(x0_2d, &[n_corners, n], "x0_2d")?;
        let mut traj_out =
            borrow_nd_f64_out(out_traj_3d, &[n_corners, n_steps + 1, n], "out_traj_3d")?;
        let (u_guard, u_kind) = prepare_controls(u_seq, nu, n_steps)?;

        let mut in_ranges = vec![p_in.range, x0_in.range];
        if let Some(ref ug) = u_guard {
            in_ranges.push(ug.range);
        }
        check_disjoint(&[traj_out.range], &in_ranges).map_err(value)?;

        let cfg = TransientConfig {
            method: parse_stepper(method)?,
            rannacher_steps,
            ic: InitialCondition::Fixed,
            t_start,
            dt,
            n_steps,
            simd_mode: parse_simd_mode(mode)?,
            ..Default::default()
        };

        let mut converged = vec![false; n_corners];
        py.detach(|| {
            let sched = build_schedule(&u_guard, u_kind, nu);
            let mut wk = self.workspace.lock();
            self.transient.solve_fixed_step_batch_into(
                n_corners,
                p_in.as_slice(),
                x0_in.as_slice(),
                sched,
                &cfg,
                traj_out.as_mut_slice(),
                &mut converged,
                &mut wk,
            )
        })
        .map_err(map_dae_err)?;
        Ok(converged)
    }

    #[pyo3(signature = (params, x0, dt, n_steps, dloss_dtraj, grad_x0_out, grad_p_out, *, u_seq=None, grad_u_out=None, method="bdf2", rannacher_steps=0, init_mode="given", storage="auto", t_start=0.0, force_nonlinear=false, out_traj=None))]
    #[allow(clippy::too_many_arguments)]
    fn discrete_adjoint_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
        dt: f64,
        n_steps: usize,
        dloss_dtraj: &Bound<'_, PyAny>,
        grad_x0_out: &Bound<'_, PyAny>,
        grad_p_out: &Bound<'_, PyAny>,
        u_seq: Option<&Bound<'_, PyAny>>,
        grad_u_out: Option<&Bound<'_, PyAny>>,
        method: &str,
        rannacher_steps: usize,
        init_mode: &str,
        storage: &str,
        t_start: f64,
        force_nonlinear: bool,
        out_traj: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let np = self.model.n_params();
        let n = self.model.n_states();
        let nu = self.model.n_controls();

        let p_in = borrow_nd_f64_in(params, &[np], "params")?;
        let x0_in = borrow_nd_f64_in(x0, &[n], "x0")?;
        let dl_in = borrow_nd_f64_in(dloss_dtraj, &[n_steps + 1, n], "dloss_dtraj")?;
        let mut gx0_out = borrow_nd_f64_out(grad_x0_out, &[n], "grad_x0_out")?;
        let mut gp_out = borrow_nd_f64_out(grad_p_out, &[np], "grad_p_out")?;
        let (u_guard, u_kind) = prepare_controls(u_seq, nu, n_steps)?;

        let mut gu_out = match grad_u_out {
            Some(obj) if !obj.is_none() => {
                let b = get_buffer(obj)?;
                let shape = b.shape().to_vec();
                let valid = if nu == 0 {
                    shape == [0] || shape == [n_steps, 0] || shape == [n_steps + 1, 0]
                } else {
                    shape == [nu]
                        || shape == [n_steps, nu]
                        || shape == [n_steps + 1, nu]
                        || (nu == 1 && (shape == [n_steps] || shape == [n_steps + 1]))
                };
                if !valid {
                    return Err(value(format!(
                        "grad_u_out shape {shape:?} does not match n_steps={n_steps}, n_controls={nu}"
                    )));
                }
                let chk = check_py_nd_buffer(&b, Elem::F64, true, &shape, "grad_u_out")?;
                Some(BorrowedF64Out {
                    _buf: b,
                    range: chk.range,
                    len: chk.n,
                })
            }
            _ => None,
        };
        let mut traj_out = match out_traj {
            Some(obj) if !obj.is_none() => {
                Some(borrow_nd_f64_out(obj, &[n_steps + 1, n], "out_traj")?)
            }
            _ => None,
        };

        let mut in_ranges = vec![p_in.range, x0_in.range, dl_in.range];
        if let Some(ref ug) = u_guard {
            in_ranges.push(ug.range);
        }
        let mut out_ranges = vec![gx0_out.range, gp_out.range];
        if let Some(ref go) = gu_out {
            out_ranges.push(go.range);
        }
        if let Some(ref to) = traj_out {
            out_ranges.push(to.range);
        }
        check_disjoint(&out_ranges, &in_ranges).map_err(value)?;

        let cfg = TransientConfig {
            method: parse_stepper(method)?,
            rannacher_steps,
            ic: parse_init_mode(init_mode)?,
            t_start,
            dt,
            n_steps,
            force_nonlinear,
            ..Default::default()
        };
        let req_storage = parse_adjoint_storage(storage)?;
        let mut gu_scratch = vec![0.0f64; (n_steps + 1) * nu];
        let gu_slice = match gu_out.as_mut() {
            Some(g) => g.as_mut_slice(),
            None => &mut gu_scratch,
        };

        let adj_res = py
            .detach(|| -> Result<zym_dae::AdjointResult, DaeError> {
                let sched = build_schedule(&u_guard, u_kind, nu);
                let mut wk = self.workspace.lock();
                let res = self.adjoint.solve_adjoint_into(
                    p_in.as_slice(),
                    x0_in.as_slice(),
                    sched,
                    &cfg,
                    req_storage,
                    dl_in.as_slice(),
                    gx0_out.as_mut_slice(),
                    gp_out.as_mut_slice(),
                    gu_slice,
                    &mut wk,
                )?;
                if let Some(to) = traj_out.as_mut() {
                    to.as_mut_slice().copy_from_slice(wk.adjoint_trajectory());
                }
                Ok(res)
            })
            .map_err(map_dae_err)?;

        let d = PyDict::new(py);
        d.set_item("converged", adj_res.forward_stats.converged)?;
        d.set_item("steps", adj_res.forward_stats.steps)?;
        d.set_item("newton_iters", adj_res.forward_stats.newton_iters)?;
        d.set_item(
            "forward_lu_factorizations",
            adj_res.forward_stats.lu_factorizations,
        )?;
        d.set_item(
            "reverse_lu_factorizations",
            adj_res.reverse_lu_factorizations,
        )?;
        d.set_item(
            "used_linear_fast_path",
            adj_res.forward_stats.used_linear_fast_path,
        )?;
        d.set_item(
            "used_storage",
            match adj_res.storage_used {
                AdjointStorage::Auto => "auto",
                AdjointStorage::LinearSharedLu => "linear_shared_lu",
                AdjointStorage::CachedLu => "cached_lu",
                AdjointStorage::TrajectoryRecompute => "trajectory_recompute",
                AdjointStorage::BinomialCheckpoint { .. } => "binomial_checkpoint",
            },
        )?;
        Ok(d.into_any().unbind())
    }
}

#[derive(Clone, Copy)]
enum ControlKind {
    Zero,
    Constant,
    Piecewise,
}

fn prepare_controls(
    u_seq: Option<&Bound<'_, PyAny>>,
    nu: usize,
    n_steps: usize,
) -> PyResult<(Option<BorrowedF64In>, ControlKind)> {
    let Some(obj) = u_seq else {
        return Ok((None, ControlKind::Zero));
    };
    if obj.is_none() {
        return Ok((None, ControlKind::Zero));
    }
    let buf = get_buffer(obj)?;
    let shape = buf.shape().to_vec();
    if shape == [nu] {
        let chk = check_py_nd_buffer(&buf, Elem::F64, false, &[nu], "u_seq")?;
        return Ok((
            Some(BorrowedF64In {
                _buf: buf,
                range: chk.range,
                len: chk.n,
            }),
            ControlKind::Constant,
        ));
    }
    let valid_pw = shape == [n_steps, nu]
        || shape == [n_steps + 1, nu]
        || (nu == 1 && (shape == [n_steps] || shape == [n_steps + 1]));
    if valid_pw {
        let chk = check_py_nd_buffer(&buf, Elem::F64, false, &shape, "u_seq")?;
        return Ok((
            Some(BorrowedF64In {
                _buf: buf,
                range: chk.range,
                len: chk.n,
            }),
            ControlKind::Piecewise,
        ));
    }
    Err(value(format!(
        "u_seq must have shape ({nu},), ({n_steps}, {nu}), or ({}, {nu}), got {shape:?}",
        n_steps + 1
    )))
}

fn build_schedule<'a>(
    guard: &'a Option<BorrowedF64In>,
    kind: ControlKind,
    nu: usize,
) -> ControlSchedule<'a> {
    match (kind, guard) {
        (ControlKind::Zero, _) | (_, None) => ControlSchedule::Zero,
        (ControlKind::Constant, Some(g)) => ControlSchedule::Constant(g.as_slice()),
        (ControlKind::Piecewise, Some(g)) => ControlSchedule::PiecewiseConstant {
            data: g.as_slice(),
            n_controls: nu,
        },
    }
}
