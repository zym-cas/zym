//! Python bindings for the direct sparse circuit engine.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyComplex, PyDict, PyList};
use zym_circuit::{
    AcPlanConfig, AutoStartup, AutonomousHbConfig, AutonomousHbPlan, AutonomousHbSummary,
    AutonomousPnoiseConfig, AutonomousPnoisePlan, AutonomousPnoiseSummary, BodeLossKind,
    CoupledDcAcAdjointPlan, DcSolveConfig, HarmonicBalancePlan, HbBatchResult, HbConfig,
    HbLinearSolver, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, Imd3Report, Netlist,
    NodeId, NoiseConfig, NoisePlan, NonlinearDcPlan, NonlinearNetlist, ShootingBatchResult,
    ShootingLinearSolver, ShootingPowerMetrics, ShootingPssConfig, ShootingPssPlan,
    ShootingPssResult, SimdMode, SparseAcPlan, SymbolicSolveConfig, TwoToneBatchResult,
    TwoToneHbConfig, TwoToneHbPlan, TwoToneSource, TwoToneTruncation,
};
use zym_core::{ExprId, RegionKind, SymbolId};

use crate::buffer_check::{self, Checked, Elem, Role};
use crate::context::{global_state, Context as PyContext, CtxState};
use crate::error::{expect_expr, type_err, value};
use crate::expr::{prepare, Coerced, PyExpr};

/// Whether `name` is a bare identifier usable as a parameter name.
///
/// A per-corner parameter is referenced by name, so it must be a single
/// identifier: ASCII letter or underscore first, then letters, digits or
/// underscores. Anything else (an arithmetic expression, whitespace, an
/// operator) is a mistake the caller should fix rather than have silently
/// evaluate to zero.
fn is_param_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Builds a `ValueError` with `msg`.
fn value_err(msg: String) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(msg)
}

pub(crate) fn map_error(e: zym_circuit::CircuitError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn coerce_value(ctx: &Arc<CtxState>, obj: &Bound<'_, PyAny>) -> PyResult<zym_circuit::ElemValue> {
    match prepare(ctx, obj)? {
        Coerced::Existing(id) => Ok(zym_circuit::ElemValue::Expr(id)),
        Coerced::Int(v) => Ok(zym_circuit::ElemValue::Rational(v, 1)),
        Coerced::Rational(n, d) => {
            let n: i64 = n
                .parse()
                .map_err(|_| type_err("rational numerator is too large"))?;
            let d: i64 = d
                .parse()
                .map_err(|_| type_err("rational denominator is too large"))?;
            Ok(zym_circuit::ElemValue::rational(n, d))
        }
        Coerced::BigInt(text) => {
            if let Ok(v) = text.parse::<i64>() {
                Ok(zym_circuit::ElemValue::Rational(v, 1))
            } else {
                let v: f64 = text
                    .parse()
                    .map_err(|_| type_err("big integer is out of range"))?;
                Ok(zym_circuit::ElemValue::Numeric(v))
            }
        }
        Coerced::Float(v) => Ok(zym_circuit::ElemValue::Numeric(v)),
        Coerced::Complex(_, _) => Err(type_err("circuit element values must be real")),
    }
}

fn symbol_of(expr: &PyExpr) -> PyResult<SymbolId> {
    let arena = expr.state().read()?;
    crate::expr::expr_symbol(&arena, expr.id())
        .map_err(|_| value("argument must be a single symbol"))
}

fn py_integer(py: Python<'_>, value: &malachite_nz::integer::Integer) -> PyResult<Py<PyAny>> {
    py.import("builtins")?
        .getattr("int")?
        .call1((value.to_string(),))
        .map(|v| v.unbind())
}

fn read_f64s(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(buf) = pyo3::buffer::PyUntypedBuffer::get(obj) {
        let checked = buffer_check::check_py_buffer(&buf, Elem::F64, Role::Input)?;
        let mut out = vec![0.0f64; checked.n];
        // SAFETY: the validated buffer is alive for this call and the range is
        // exactly `n` 8-byte elements.
        unsafe {
            std::ptr::copy_nonoverlapping(
                checked.range.start as *const f64,
                out.as_mut_ptr(),
                checked.n,
            );
        }
        return Ok(out);
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(item?.extract::<f64>()?);
    }
    Ok(out)
}

fn read_usize_indices(obj: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    if obj.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(item?.extract::<usize>()?);
    }
    Ok(out)
}

fn output_spans(
    out_re: &Bound<'_, PyAny>,
    out_im: &Bound<'_, PyAny>,
    len: usize,
) -> PyResult<(Checked, Checked)> {
    let re_buf = buffer_check::get_buffer(out_re)?;
    let re = buffer_check::check_py_buffer(&re_buf, Elem::F64, Role::Output { n_outputs: 1 })?;
    let im_buf = buffer_check::get_buffer(out_im)?;
    let im = buffer_check::check_py_buffer(&im_buf, Elem::F64, Role::Output { n_outputs: 1 })?;
    if re.n < len || im.n < len {
        return Err(value(format!(
            "output buffers need {len} entries, got {} and {}",
            re.n, im.n
        )));
    }
    Ok((re, im))
}

fn copy_to_spans(values: &[[f64; 2]], re: Checked, im: Checked) -> PyResult<()> {
    for (i, value) in values.iter().enumerate() {
        // SAFETY: both buffers were validated as writable f64 spans of at
        // least `values.len()` elements.
        unsafe {
            *(re.range.start as *mut f64).add(i) = value[0];
            *(im.range.start as *mut f64).add(i) = value[1];
        }
    }
    Ok(())
}

fn resistor_stamp(name: Option<&str>) -> PyResult<zym_circuit::ResistorStamp> {
    match name.unwrap_or("conductance") {
        "conductance" => Ok(zym_circuit::ResistorStamp::Conductance),
        "branch" => Ok(zym_circuit::ResistorStamp::Branch),
        other => Err(value(format!(
            "resistor_mode must be 'conductance' or 'branch', got {other}"
        ))),
    }
}

// ----------------------------------------------------------------------
// Netlist
// ----------------------------------------------------------------------

/// A compact integer-node netlist builder.
#[pyclass(name = "Netlist", module = "zym")]
pub struct PyNetlist {
    ctx: Arc<CtxState>,
    net: Netlist,
}

impl PyNetlist {
    fn value(&self, obj: &Bound<'_, PyAny>) -> PyResult<zym_circuit::ElemValue> {
        coerce_value(&self.ctx, obj)
    }
}

#[pymethods]
impl PyNetlist {
    #[new]
    #[pyo3(signature = (ctx=None))]
    fn new(ctx: Option<&PyContext>) -> Self {
        Self {
            ctx: ctx
                .map(|c| Arc::clone(&c.state))
                .unwrap_or_else(global_state),
            net: Netlist::new(),
        }
    }

    fn node(&mut self, name: &str) -> u32 {
        self.net.node(name).0
    }

    fn add_node(&mut self) -> u32 {
        self.net.add_node().0
    }

    #[getter]
    fn num_nodes(&self) -> u32 {
        self.net.nodes()
    }

    #[getter]
    fn num_branches(&self) -> u32 {
        self.net.branches()
    }

    #[getter]
    fn num_unknowns(&self) -> usize {
        self.net.unknowns()
    }

    #[getter]
    fn num_elements(&self) -> usize {
        self.net.elements().len()
    }

    fn add_resistor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_resistor(NodeId(p), NodeId(n), val))
    }

    fn add_conductance(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_conductance(NodeId(p), NodeId(n), val))
    }

    fn add_capacitor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_capacitor(NodeId(p), NodeId(n), val))
    }

    fn add_inductor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_inductor(NodeId(p), NodeId(n), val))
    }

    /// Adds a mutual-inductance coupling `K L_a L_b k` between two inductor
    /// element indices.
    fn add_mutual_inductance(
        &mut self,
        ind_a: usize,
        ind_b: usize,
        coupling: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let coupling = self.value(coupling)?;
        self.net
            .add_mutual_inductance(ind_a, ind_b, coupling)
            .map_err(map_error)
    }

    fn add_vccs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_vccs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            val,
        ))
    }

    fn add_vcvs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_vcvs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            val,
        ))
    }

    #[pyo3(signature = (out_p, out_n, sense_element, gain))]
    fn add_cccs(
        &mut self,
        out_p: u32,
        out_n: u32,
        sense_element: usize,
        gain: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let gain = self.value(gain)?;
        self.net
            .add_cccs(NodeId(out_p), NodeId(out_n), sense_element, gain)
            .map_err(map_error)
    }

    #[pyo3(signature = (out_p, out_n, sense_element, rm))]
    fn add_ccvs(
        &mut self,
        out_p: u32,
        out_n: u32,
        sense_element: usize,
        rm: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let rm = self.value(rm)?;
        self.net
            .add_ccvs(NodeId(out_p), NodeId(out_n), sense_element, rm)
            .map_err(map_error)
    }

    fn add_opamp(&mut self, in_p: u32, in_n: u32, out: u32) -> usize {
        self.net.add_opamp(NodeId(in_p), NodeId(in_n), NodeId(out))
    }

    fn add_vsrc(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_vsrc(NodeId(p), NodeId(n), val))
    }

    fn add_isrc(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let val = self.value(val)?;
        Ok(self.net.add_isrc(NodeId(p), NodeId(n), val))
    }

    /// Applies one numeric value per element (for corner preparation).
    fn apply_values(&mut self, values: Vec<f64>) -> PyResult<()> {
        self.net.apply_values(&values).map_err(map_error)
    }

    /// Strict symbolic solve; returns every MNA unknown.
    #[pyo3(signature = (freq, *, resistor_mode=None))]
    fn solve_symbolic(&self, freq: &PyExpr, resistor_mode: Option<&str>) -> PyResult<Vec<PyExpr>> {
        let freq = symbol_of(freq)?;
        let opts = SymbolicSolveConfig {
            resistor: resistor_stamp(resistor_mode)?,
        };
        let solution = {
            let arena = self.ctx.read()?;
            zym_circuit::solve_symbolic(&arena, &self.net, freq, opts).map_err(map_error)?
        };
        Ok(solution
            .into_iter()
            .map(|id| PyExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// Guarded transfer: `None` or `(expr, non_degeneracy)`.
    #[pyo3(signature = (out_p, out_n, freq, *, excitation=None, resistor_mode=None))]
    fn solve_symbolic_guarded(
        &self,
        py: Python<'_>,
        out_p: u32,
        out_n: u32,
        freq: &PyExpr,
        excitation: Option<&PyExpr>,
        resistor_mode: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let freq = symbol_of(freq)?;
        let excitation = match excitation {
            Some(e) => {
                if !Arc::ptr_eq(e.state(), &self.ctx) {
                    return Err(value("excitation must belong to this context"));
                }
                e.id()
            }
            None => ExprId::ONE,
        };
        let options = SymbolicSolveConfig {
            resistor: resistor_stamp(resistor_mode)?,
        };
        let transfer = {
            let arena = self.ctx.read()?;
            zym_circuit::transfer_function(
                &arena,
                &self.net,
                NodeId(out_p),
                NodeId(out_n),
                freq,
                excitation,
                options,
            )
            .map_err(map_error)?
        };
        let expr = PyExpr::new(Arc::clone(&self.ctx), transfer.expr);
        let guards: Vec<Py<PyAny>> = transfer
            .non_degeneracy
            .into_iter()
            .map(|id| {
                Bound::new(py, PyExpr::new(Arc::clone(&self.ctx), id))
                    .map(|b| b.into_any().unbind())
            })
            .collect::<PyResult<_>>()?;
        let list = PyList::new(py, guards)?;
        let expr: Py<PyAny> = Bound::new(py, expr)?.into_any().unbind();
        Ok(
            pyo3::types::PyTuple::new(py, [expr, list.into_any().unbind()])?
                .into_any()
                .unbind(),
        )
    }

    /// Exact semi-symbolic `(numer, denom, report)` with integer coefficients.
    fn solve_semi_symbolic(&self, py: Python<'_>, out_p: u32, out_n: u32) -> PyResult<Py<PyAny>> {
        let transfer = {
            let arena = self.ctx.read()?;
            zym_circuit::solve_semi_symbolic(&arena, &self.net, NodeId(out_p), NodeId(out_n))
                .map_err(map_error)?
        };
        let numer: Vec<Py<PyAny>> = transfer
            .numer
            .iter()
            .map(|v| py_integer(py, v))
            .collect::<PyResult<_>>()?;
        let denom: Vec<Py<PyAny>> = transfer
            .denom
            .iter()
            .map(|v| py_integer(py, v))
            .collect::<PyResult<_>>()?;
        let report = PyDict::new(py);
        report.set_item("primes_used", transfer.report.primes_used)?;
        report.set_item("fft_len", transfer.report.fft_len)?;
        report.set_item("plan_slots", transfer.report.plan_slots)?;
        report.set_item("fill_markowitz", transfer.report.fill_markowitz)?;
        report.set_item("primes_retried", transfer.report.primes_retried)?;
        report.set_item("frequency_shift", transfer.report.frequency_shift)?;
        Ok(pyo3::types::PyTuple::new(
            py,
            [
                PyList::new(py, numer)?.into_any(),
                PyList::new(py, denom)?.into_any(),
                report.into_any(),
            ],
        )?
        .into_any()
        .unbind())
    }

    /// Compiles the sparse complex AC topology plan.
    #[pyo3(signature = (out_p, out_n, *, excitation=None, gmin=0.0))]
    fn compile_ac_plan(
        &self,
        out_p: u32,
        out_n: u32,
        excitation: Option<usize>,
        gmin: f64,
    ) -> PyResult<PyAcPlan> {
        let plan = SparseAcPlan::compile(
            &self.net,
            AcPlanConfig {
                out_p: NodeId(out_p),
                out_n: NodeId(out_n),
                excitation,
                gmin,
            },
        )
        .map_err(map_error)?;
        Ok(PyAcPlan { plan })
    }
}

// ----------------------------------------------------------------------
// SparseAcPlan
// ----------------------------------------------------------------------

/// A compiled sparse complex AC plan.
#[pyclass(name = "SparseAcPlan", module = "zym")]
pub struct PyAcPlan {
    plan: SparseAcPlan,
}

#[pymethods]
impl PyAcPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[getter]
    fn fill(&self) -> usize {
        self.plan.fill()
    }

    #[getter]
    fn value_count(&self) -> usize {
        self.plan.value_count()
    }

    /// One complex frequency `s = j*omega`.
    fn solve_omega(&self, omega: f64) -> PyResult<(f64, f64)> {
        let value = self
            .plan
            .solve_omega(omega)
            .map_err(|e| value(e.to_string()))?;
        Ok((value[0], value[1]))
    }

    /// Allocating sweep returning a list of Python complex values.
    fn sweep(&self, py: Python<'_>, omegas: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let omegas = read_f64s(omegas)?;
        let values = {
            py.detach(|| self.plan.sweep(&omegas))
                .map_err(|e| value(e.to_string()))?
        };
        let out = PyList::empty(py);
        for value in values {
            out.append(PyComplex::from_doubles(py, value[0], value[1]))?;
        }
        Ok(out.into_any().unbind())
    }

    /// Zero-copy SoA sweep into writable `float64` buffers.
    fn sweep_into(
        &self,
        py: Python<'_>,
        omegas: &Bound<'_, PyAny>,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let omegas = read_f64s(omegas)?;
        let (re, im) = output_spans(out_re, out_im, omegas.len())?;
        let values = {
            py.detach(|| self.plan.sweep(&omegas))
                .map_err(|e| value(e.to_string()))?
        };
        copy_to_spans(&values, re, im)
    }

    /// Allocating corner sweep (`n_corners * n_freq` complex values).
    fn sweep_corners(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        omegas: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = read_f64s(corners)?;
        let omegas = read_f64s(omegas)?;
        let values = {
            py.detach(|| self.plan.sweep_corners(&corners, n_corners, &omegas))
                .map_err(|e| value(e.to_string()))?
        };
        let out = PyList::empty(py);
        for value in values {
            out.append(PyComplex::from_doubles(py, value[0], value[1]))?;
        }
        Ok(out.into_any().unbind())
    }

    /// Zero-copy corner sweep into SoA buffers (corner-major).
    fn sweep_corners_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        omegas: &Bound<'_, PyAny>,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let corners = read_f64s(corners)?;
        let omegas = read_f64s(omegas)?;
        let len = n_corners * omegas.len();
        let (re, im) = output_spans(out_re, out_im, len)?;
        let values = {
            py.detach(|| self.plan.sweep_corners(&corners, n_corners, &omegas))
                .map_err(|e| value(e.to_string()))?
        };
        copy_to_spans(&values, re, im)
    }

    /// Primal sweep plus exact complex sensitivities for every selected
    /// element (all elements when `elem_indices` is `None`).
    ///
    /// Returns `(values, sens)` where `values` has one complex value per
    /// frequency and `sens[k * n_freq + i]` is the derivative of the output
    /// with respect to element `elements[k]`.
    #[pyo3(signature = (omegas, elem_indices=None))]
    fn sweep_sensitivities(
        &self,
        py: Python<'_>,
        omegas: &Bound<'_, PyAny>,
        elem_indices: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let omegas = read_f64s(omegas)?;
        let indices = match elem_indices {
            Some(obj) => read_usize_indices(obj)?,
            None => Vec::new(),
        };
        let sweep = {
            py.detach(|| self.plan.sweep_sensitivities(&omegas, &indices))
                .map_err(|e| value(e.to_string()))?
        };
        let values = PyList::empty(py);
        for value in &sweep.values {
            values.append(PyComplex::from_doubles(py, value[0], value[1]))?;
        }
        let sens = PyList::empty(py);
        for value in &sweep.sens {
            sens.append(PyComplex::from_doubles(py, value[0], value[1]))?;
        }
        Ok(
            pyo3::types::PyTuple::new(py, [values.into_any(), sens.into_any()])?
                .into_any()
                .unbind(),
        )
    }

    /// Zero-copy primal + sensitivity sweep through the NumPy Buffer Protocol.
    ///
    /// `out_re`/`out_im` need `len(omegas)` entries; `sens_re`/`sens_im` need
    /// `n_elems * len(omegas)` entries in element-major order.
    #[pyo3(signature = (omegas, out_re, out_im, sens_re, sens_im, elem_indices=None))]
    fn sweep_sensitivities_into(
        &self,
        py: Python<'_>,
        omegas: &Bound<'_, PyAny>,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
        sens_re: &Bound<'_, PyAny>,
        sens_im: &Bound<'_, PyAny>,
        elem_indices: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let omegas = read_f64s(omegas)?;
        let indices = match elem_indices {
            Some(obj) => read_usize_indices(obj)?,
            None => Vec::new(),
        };
        let n_sel = if indices.is_empty() {
            self.plan.value_count()
        } else {
            indices.len()
        };
        let (ore, oim) = output_spans(out_re, out_im, omegas.len())?;
        let (sre, sim) = output_spans(sens_re, sens_im, n_sel * omegas.len())?;
        // SAFETY: `output_spans` validated writable `f64` spans of the exact
        // required lengths. The core writes only the first `len` elements.
        let out_re = unsafe { std::slice::from_raw_parts_mut(ore.range.start as *mut f64, ore.n) };
        let out_im = unsafe { std::slice::from_raw_parts_mut(oim.range.start as *mut f64, oim.n) };
        let sens_re = unsafe { std::slice::from_raw_parts_mut(sre.range.start as *mut f64, sre.n) };
        let sens_im = unsafe { std::slice::from_raw_parts_mut(sim.range.start as *mut f64, sim.n) };
        py.detach(|| {
            self.plan
                .sweep_sensitivities_into(&omegas, &indices, out_re, out_im, sens_re, sens_im)
                .map_err(|e| value(e.to_string()))
        })
    }
}

// ======================================================================
// SAG + asymptotic dominant-term truncation
// ======================================================================

fn read_symbol_list(
    items: &Bound<'_, PyAny>,
    ctx: &Arc<CtxState>,
    what: &str,
) -> PyResult<Vec<SymbolId>> {
    let mut out = Vec::new();
    for item in items.try_iter()? {
        let item = item?;
        let expr = item.cast::<PyExpr>().map_err(|_| expect_expr(what))?.get();
        if !Arc::ptr_eq(expr.state(), ctx) {
            return Err(value(format!("{what} must belong to the same zym.Context")));
        }
        out.push(symbol_of(expr)?);
    }
    Ok(out)
}

fn read_corners(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
    let mut out = Vec::new();
    for row in obj.try_iter()? {
        out.push(read_f64s(&row?)?);
    }
    Ok(out)
}

/// Error-bounded simplification after generation.
///
/// Returns `(simplified_expr, report_dict)`.
#[pyfunction]
#[pyo3(signature = (expr, freq_var, params, nominal, omegas, max_mag_err_db=0.5, max_phase_err_deg=2.0, extra_corners=None, fold_parallel=true, cancel_common=true))]
pub fn sag_simplify(
    py: Python<'_>,
    expr: &PyExpr,
    freq_var: &PyExpr,
    params: &Bound<'_, PyAny>,
    nominal: &Bound<'_, PyAny>,
    omegas: &Bound<'_, PyAny>,
    max_mag_err_db: f64,
    max_phase_err_deg: f64,
    extra_corners: Option<&Bound<'_, PyAny>>,
    fold_parallel: bool,
    cancel_common: bool,
) -> PyResult<Py<PyAny>> {
    let ctx = Arc::clone(expr.state());
    if !Arc::ptr_eq(freq_var.state(), &ctx) {
        return Err(value("freq_var must belong to the same zym.Context"));
    }
    let freq = symbol_of(freq_var)?;
    let params = read_symbol_list(params, &ctx, "params")?;
    let nominal = read_f64s(nominal)?;
    let omegas = read_f64s(omegas)?;
    let extra_corners = match extra_corners {
        Some(obj) if !obj.is_none() => read_corners(obj)?,
        _ => Vec::new(),
    };
    let cfg = zym_circuit::SagConfig {
        max_mag_err_db,
        max_phase_err_deg,
        omegas,
        extra_corners,
        fold_parallel,
        cancel_common,
        ..zym_circuit::SagConfig::default()
    };
    let expr_id = expr.id();
    let run_ctx = Arc::clone(&ctx);
    let (expr_out, report) = py.detach(move || -> PyResult<_> {
        let arena = run_ctx.read()?;
        let result = zym_circuit::sag_simplify(&arena, expr_id, freq, &params, &nominal, &cfg)
            .map_err(map_error)?;
        Ok((result.expr, result.report))
    })?;
    let out_expr = Bound::new(py, PyExpr::new(Arc::clone(&ctx), expr_out))?;
    let dict = PyDict::new(py);
    dict.set_item("original_terms", report.original_terms)?;
    dict.set_item("kept_terms", report.kept_terms)?;
    dict.set_item("dropped_terms", report.dropped_terms)?;
    dict.set_item("original_ops", report.original_ops)?;
    dict.set_item("simplified_ops", report.simplified_ops)?;
    dict.set_item("max_mag_err_db", report.max_mag_err_db)?;
    dict.set_item("max_phase_err_deg", report.max_phase_err_deg)?;
    dict.set_item("worst_omega", report.worst_omega)?;
    dict.set_item("verified_corners", report.verified_corners)?;
    dict.set_item("drop_trials", report.drop_trials)?;
    dict.set_item("prune_us", report.prune_us)?;
    let tuple = pyo3::types::PyTuple::new(py, [out_expr.into_any(), dict.into_any()])?;
    Ok(tuple.into_any().unbind())
}

fn read_weights(obj: &Bound<'_, PyAny>, ctx: &Arc<CtxState>) -> PyResult<Vec<(SymbolId, i32)>> {
    let items = if obj.hasattr("items")? {
        obj.call_method0("items")?
    } else {
        obj.clone()
    };
    let mut out = Vec::new();
    for item in items.try_iter()? {
        let item = item?;
        let pair: Vec<Bound<'_, PyAny>> = item.try_iter()?.collect::<PyResult<_>>()?;
        if pair.len() != 2 {
            return Err(value("weights must be (symbol, integer) pairs"));
        }
        let expr = pair[0]
            .cast::<PyExpr>()
            .map_err(|_| expect_expr("weights keys"))?
            .get();
        if !Arc::ptr_eq(expr.state(), ctx) {
            return Err(value("weights must belong to the same zym.Context"));
        }
        let weight: i64 = pair[1].extract()?;
        let weight = i32::try_from(weight)
            .map_err(|_| value("asymptotic weight must fit in a signed 32-bit integer"))?;
        out.push((symbol_of(expr)?, weight));
    }
    Ok(out)
}

/// Exact leading-order (or `order_keep`-corrected) asymptotic truncation.
#[pyfunction]
#[pyo3(signature = (expr, weights, order_keep=0, fold_parallel=true))]
pub fn asymptotic_dominant(
    py: Python<'_>,
    expr: &PyExpr,
    weights: &Bound<'_, PyAny>,
    order_keep: u32,
    fold_parallel: bool,
) -> PyResult<PyExpr> {
    let ctx = Arc::clone(expr.state());
    let weights = read_weights(weights, &ctx)?;
    let expr_id = expr.id();
    let run_ctx = Arc::clone(&ctx);
    let out = py.detach(move || -> PyResult<ExprId> {
        let arena = run_ctx.read()?;
        zym_circuit::asymptotic_dominant(&arena, expr_id, &weights, order_keep, fold_parallel)
            .map_err(map_error)
    })?;
    Ok(PyExpr::new(ctx, out))
}

// ----------------------------------------------------------------------
// Compiled nonlinear DC / PVT engine
// ----------------------------------------------------------------------

fn dc_mode(name: &str) -> PyResult<SimdMode> {
    match name {
        "auto" => Ok(SimdMode::Auto),
        "off" | "scalar" => Ok(SimdMode::Off),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" | "avx-512" => Ok(SimdMode::Avx512),
        other => Err(value(format!(
            "dc mode must be 'auto', 'off', 'avx2' or 'avx512', got {other}"
        ))),
    }
}

fn f64_array(py: Python<'_>, values: &[f64]) -> PyResult<Py<PyAny>> {
    if let Ok(np) = py.import("numpy") {
        let list = PyList::new(py, values)?;
        return Ok(np.call_method1("asarray", (list,))?.unbind());
    }
    let array = py.import("array")?;
    Ok(array
        .call_method1("array", ("d", values.to_vec()))?
        .unbind())
}

/// Borrows a validated read-only `f64` buffer of any rank without copying.
fn input_f64_flat<'a>(obj: &'a Bound<'_, PyAny>) -> PyResult<&'a [f64]> {
    let buf = buffer_check::get_buffer(obj)?;
    let checked = buffer_check::check_py_buffer_flat(&buf, Elem::F64, false)?;
    // SAFETY: the validated buffer is a contiguous f64 span that stays alive
    // for the duration of the call.
    Ok(unsafe { std::slice::from_raw_parts(checked.range.start as *const f64, checked.n) })
}

/// Borrows a validated writable `f64` buffer of any rank without copying.
fn output_f64_flat_mut<'a>(obj: &'a Bound<'_, PyAny>, len: usize) -> PyResult<&'a mut [f64]> {
    let buf = buffer_check::get_buffer(obj)?;
    let checked = buffer_check::check_py_buffer_flat(&buf, Elem::F64, true)?;
    if checked.n < len {
        return Err(value(format!(
            "output buffer needs {len} entries, got {}",
            checked.n
        )));
    }
    // SAFETY: the validated buffer is a contiguous writable f64 span of at
    // least `len` elements and stays alive for the duration of the call.
    Ok(unsafe { std::slice::from_raw_parts_mut(checked.range.start as *mut f64, len) })
}

fn output_f64_span(obj: &Bound<'_, PyAny>, len: usize) -> PyResult<Checked> {
    let buf = buffer_check::get_buffer(obj)?;
    let checked = buffer_check::check_py_buffer(&buf, Elem::F64, Role::Output { n_outputs: 1 })?;
    if checked.n < len {
        return Err(value(format!(
            "output buffer needs {len} entries, got {}",
            checked.n
        )));
    }
    Ok(checked)
}

fn copy_f64_to_span(values: &[f64], dst: Checked) {
    for (i, &value) in values.iter().enumerate() {
        // SAFETY: the buffer was validated as a writable f64 span of at least
        // `values.len()` elements.
        unsafe {
            *(dst.range.start as *mut f64).add(i) = value;
        }
    }
}

/// Borrows a validated read-only `f64` buffer without copying.
fn input_f64_slice<'a>(obj: &'a Bound<'_, PyAny>) -> PyResult<&'a [f64]> {
    let buf = buffer_check::get_buffer(obj)?;
    let checked = buffer_check::check_py_buffer(&buf, Elem::F64, Role::Input)?;
    // SAFETY: the validated buffer is a contiguous f64 span that stays alive
    // for the duration of the call.
    Ok(unsafe { std::slice::from_raw_parts(checked.range.start as *const f64, checked.n) })
}

/// Borrows a validated writable `f64` buffer without copying.
fn output_f64_mut_slice<'a>(obj: &'a Bound<'_, PyAny>, len: usize) -> PyResult<&'a mut [f64]> {
    let checked = output_f64_span(obj, len)?;
    // SAFETY: the validated buffer is a contiguous writable f64 span of at
    // least `len` elements and stays alive for the duration of the call.
    Ok(unsafe { std::slice::from_raw_parts_mut(checked.range.start as *mut f64, len) })
}

fn f64_byte_range(slice: &[f64]) -> buffer_check::ByteRange {
    let start = slice.as_ptr() as usize;
    buffer_check::ByteRange {
        start,
        end: start + slice.len() * 8,
    }
}

fn check_adjoint_aliasing(outs: &[&[f64]], ins: &[&[f64]]) -> PyResult<()> {
    let out_ranges: Vec<_> = outs.iter().map(|s| f64_byte_range(s)).collect();
    let in_ranges: Vec<_> = ins.iter().map(|s| f64_byte_range(s)).collect();
    buffer_check::check_disjoint(&out_ranges, &in_ranges).map_err(value)
}

fn adjoint_corners(
    n_params: usize,
    corners: &[f64],
    n_probes: usize,
    aux_len: usize,
) -> PyResult<usize> {
    if n_params > 0 {
        if corners.len() % n_params != 0 {
            return Err(value(format!(
                "corner buffer length {} is not a multiple of {n_params} parameters",
                corners.len()
            )));
        }
        Ok(corners.len() / n_params)
    } else if n_probes > 0 && aux_len % n_probes == 0 {
        Ok(aux_len / n_probes)
    } else {
        Ok(0)
    }
}

fn dc_stats(py: Python<'_>, result: &zym_circuit::DcBatchResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("cases", result.cases)?;
    d.set_item("converged", result.converged)?;
    d.set_item("failed", result.failed)?;
    d.set_item("fallback_cases", result.fallback_cases)?;
    d.set_item("blocks", result.blocks)?;
    d.set_item("max_residual", result.max_residual)?;
    d.set_item("avg_iterations", result.avg_iterations)?;
    d.set_item(
        "iterations",
        f64_array(
            py,
            &result
                .iterations
                .iter()
                .map(|&i| i as f64)
                .collect::<Vec<_>>(),
        )?,
    )?;
    d.set_item("residuals", f64_array(py, &result.residuals)?)?;
    d.set_item(
        "converged_mask",
        PyList::new(py, result.converged_mask.iter().map(|&b| b))?,
    )?;
    Ok(d.into_any().unbind())
}

/// A symbolic nonlinear circuit builder.
#[pyclass(name = "NonlinearNetlist", module = "zym")]
pub struct PyNonlinearNetlist {
    pub(crate) ctx: Arc<CtxState>,
    pub(crate) net: NonlinearNetlist,
}

impl PyNonlinearNetlist {
    /// Resolves a Python value: a string names a per-corner parameter, a
    /// `zym.Expr` is copied into the netlist arena, and numbers are numeric.
    fn value(&mut self, obj: &Bound<'_, PyAny>) -> PyResult<zym_circuit::ElemValue> {
        if let Ok(name) = obj.extract::<String>() {
            // A string names a per-corner parameter. Only a bare identifier can
            // be one: an arithmetic string such as `"w*0.25"` used to be
            // silently registered as a brand-new parameter and therefore
            // evaluated to 0.0, which turned devices off without any error.
            // Rejecting it here turns that class of silent wrong answer into a
            // loud, actionable failure.
            if !is_param_identifier(&name) {
                return Err(value_err(format!(
                    "'{name}' is not a parameter name. Pass a zym.Expr for an \
                     arithmetic value (e.g. 0.25 * w_ref) or a plain number; a \
                     string must be a single identifier naming a registered \
                     per-corner parameter."
                )));
            }
            let sym = self.net.param(&name);
            return Ok(zym_circuit::ElemValue::Sym(sym));
        }
        if let Ok(expr) = obj.extract::<PyRef<'_, PyExpr>>() {
            let src = expr.state().read()?;
            if let Ok(symbol) = crate::expr::expr_symbol(&src, expr.id()) {
                let name = src.symbols.name(symbol).to_string();
                drop(src);
                let sym = self.net.param(&name);
                return Ok(zym_circuit::ElemValue::Sym(sym));
            }
            let id = self
                .net
                .arena()
                .copy_expr_from(&src, expr.id(), RegionKind::Base)
                .ok_or_else(|| value("expression could not be copied into the DC netlist"))?;
            return Ok(zym_circuit::ElemValue::Expr(id));
        }
        match coerce_value(&self.ctx, obj)? {
            zym_circuit::ElemValue::Expr(id) => {
                let src = self.ctx.read()?;
                if let Ok(symbol) = crate::expr::expr_symbol(&src, id) {
                    let name = src.symbols.name(symbol).to_string();
                    drop(src);
                    let sym = self.net.param(&name);
                    return Ok(zym_circuit::ElemValue::Sym(sym));
                }
                let copied = self
                    .net
                    .arena()
                    .copy_expr_from(&src, id, RegionKind::Base)
                    .ok_or_else(|| value("expression could not be copied into the DC netlist"))?;
                Ok(zym_circuit::ElemValue::Expr(copied))
            }
            other => Ok(other),
        }
    }

    fn expr(&self, obj: &Bound<'_, PyAny>) -> PyResult<ExprId> {
        let expr = obj
            .extract::<PyRef<'_, PyExpr>>()
            .map_err(|_| expect_expr("expr"))?;
        let src = expr.state().read()?;
        self.net
            .arena()
            .copy_expr_from(&src, expr.id(), RegionKind::Base)
            .ok_or_else(|| value("expression could not be copied into the DC netlist"))
    }

    /// Resolves a Python value into one expression inside the netlist arena:
    /// a string names a per-corner parameter, a `zym.Expr` is copied in, and
    /// numbers become constants.
    fn expr_arg(&mut self, obj: &Bound<'_, PyAny>) -> PyResult<ExprId> {
        if let Ok(name) = obj.extract::<String>() {
            let sym = self.net.param(&name);
            return Ok(self.net.arena().intern_sym(RegionKind::Base, sym));
        }
        if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
            return self.expr(obj);
        }
        match coerce_value(&self.ctx, obj)? {
            zym_circuit::ElemValue::Numeric(v) => Ok(self.net.arena().intern_ext(
                RegionKind::Base,
                zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, v.to_bits()),
                &[],
            )),
            zym_circuit::ElemValue::Rational(n, d) => {
                Ok(self.net.arena().rat(RegionKind::Base, n, d))
            }
            zym_circuit::ElemValue::Sym(sym) => {
                Ok(self.net.arena().intern_sym(RegionKind::Base, sym))
            }
            zym_circuit::ElemValue::Expr(id) => {
                let src = self.ctx.read()?;
                // A bare symbol keeps the netlist parameter of the same name.
                if let Ok(symbol) = crate::expr::expr_symbol(&src, id) {
                    let name = src.symbols.name(symbol).to_string();
                    drop(src);
                    let sym = self.net.param(&name);
                    return Ok(self.net.arena().intern_sym(RegionKind::Base, sym));
                }
                self.net
                    .arena()
                    .copy_expr_from(&src, id, RegionKind::Base)
                    .ok_or_else(|| value("expression could not be copied into the DC netlist"))
            }
        }
    }
}

#[pymethods]
impl PyNonlinearNetlist {
    #[new]
    #[pyo3(signature = (ctx=None))]
    fn new(ctx: Option<&PyContext>) -> Self {
        Self {
            ctx: ctx
                .map(|c| Arc::clone(&c.state))
                .unwrap_or_else(global_state),
            net: NonlinearNetlist::new(),
        }
    }

    fn node(&mut self, name: &str) -> u32 {
        self.net.node(name).0
    }

    fn add_node(&mut self) -> u32 {
        self.net.add_node().0
    }

    /// Registers a per-corner parameter; the returned string is accepted as an
    /// element / device value.
    fn add_param(&mut self, name: &str) -> String {
        self.net.param(name);
        name.to_string()
    }

    /// Interned symbol name a user expression must use for port `j`.
    #[staticmethod]
    fn port_symbol_name(j: usize) -> String {
        NonlinearNetlist::port_symbol_name(j)
    }

    #[getter]
    fn num_nodes(&self) -> u32 {
        self.net.nodes()
    }

    #[getter]
    fn num_branches(&self) -> u32 {
        self.net.branches()
    }

    #[getter]
    fn num_unknowns(&self) -> usize {
        self.net.unknowns()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.net.param_count()
    }

    #[getter]
    fn num_nonlinear(&self) -> usize {
        self.net.devices().len()
    }

    #[getter]
    fn num_charges(&self) -> usize {
        self.net.charge_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.net.param_names().to_vec()
    }

    fn add_resistor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_resistor(NodeId(p), NodeId(n), v))
    }

    fn add_conductance(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_conductance(NodeId(p), NodeId(n), v))
    }

    fn add_capacitor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_capacitor(NodeId(p), NodeId(n), v))
    }

    fn add_inductor(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_inductor(NodeId(p), NodeId(n), v))
    }

    /// Adds a mutual-inductance coupling `K L_a L_b k`.
    fn add_mutual_inductance(
        &mut self,
        ind_a: usize,
        ind_b: usize,
        coupling: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let coupling = self.value(coupling)?;
        self.net
            .add_mutual_inductance(ind_a, ind_b, coupling)
            .map_err(map_error)
    }

    /// Adds a `C-infinity` voltage-controlled switch.
    #[allow(clippy::too_many_arguments)]
    fn add_smooth_switch(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        ron: &Bound<'_, PyAny>,
        roff: &Bound<'_, PyAny>,
        vth: &Bound<'_, PyAny>,
        v_width: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let ron = self.value(ron)?;
        let roff = self.value(roff)?;
        let vth = self.value(vth)?;
        let v_width = self.value(v_width)?;
        self.net
            .add_smooth_switch(
                NodeId(out_p),
                NodeId(out_n),
                NodeId(ctrl_p),
                NodeId(ctrl_n),
                ron,
                roff,
                vth,
                v_width,
            )
            .map_err(map_error)
    }

    /// Registers a user symbolic noise current source.
    #[allow(clippy::too_many_arguments)]
    fn add_noise_source(
        &mut self,
        out_p: u32,
        out_n: u32,
        ports: Vec<(u32, u32)>,
        white_psd: &PyExpr,
        flicker_coeff: &PyExpr,
        ef: f64,
        name: &str,
    ) -> PyResult<usize> {
        if !Arc::ptr_eq(white_psd.state(), &self.ctx)
            || !Arc::ptr_eq(flicker_coeff.state(), &self.ctx)
        {
            return Err(value("noise expressions must belong to this context"));
        }
        let ports: Vec<(NodeId, NodeId)> = ports
            .into_iter()
            .map(|(p, n)| (NodeId(p), NodeId(n)))
            .collect();
        Ok(self.net.add_noise_source(
            NodeId(out_p),
            NodeId(out_n),
            &ports,
            white_psd.id(),
            flicker_coeff.id(),
            ef,
            name,
        ))
    }

    /// Compiles the compiled `.noise` plan.
    #[pyo3(signature = (out_p, out_n, *, input_source=None, temp_k=300.15))]
    fn compile_noise_plan(
        &self,
        out_p: u32,
        out_n: u32,
        input_source: Option<usize>,
        temp_k: f64,
    ) -> PyResult<PyNoisePlan> {
        let config = NoiseConfig {
            out_p: NodeId(out_p),
            out_n: NodeId(out_n),
            input_source,
            temp_k,
        };
        let plan = self.net.compile_noise_plan(config).map_err(map_error)?;
        Ok(PyNoisePlan { plan })
    }

    fn add_vsrc(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_vsrc(NodeId(p), NodeId(n), v))
    }

    fn add_isrc(&mut self, p: u32, n: u32, val: &Bound<'_, PyAny>) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_isrc(NodeId(p), NodeId(n), v))
    }

    fn add_vccs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_vccs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            v,
        ))
    }

    fn add_vcvs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let v = self.value(val)?;
        Ok(self.net.add_vcvs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            v,
        ))
    }

    fn add_diode(
        &mut self,
        p: u32,
        n: u32,
        is_expr: &Bound<'_, PyAny>,
        nvt_expr: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let is = self.value(is_expr)?;
        let nvt = self.value(nvt_expr)?;
        self.net
            .add_diode(NodeId(p), NodeId(n), is, nvt)
            .map_err(map_error)
    }

    /// Four-terminal `C-infinity` smooth EKV MOSFET (`LEVEL=44`).
    ///
    /// Every parameter accepts a number, a per-corner parameter name or a
    /// `ZymExpr`, so geometry, process, PVT and Pelgrom mismatch offsets all
    /// take part in the compiled Jacobian and in every adjoint.
    ///
    /// The last nine are the optional short-channel extensions. C12d added
    /// `dibl` (`V/V`, default 0), `theta` (`1/V`, default 0), `lambda_clm`
    /// (default 0), `v_clm` (`V`, default 0.5) and `ntnoi` (default 1); C12f
    /// added the core EKV 2.6/3.0 set: `n0` (baseline subthreshold slope,
    /// default 1), `ucrit` (critical lateral field, `V/m`, default 0 =
    /// disabled), `dl` (DC channel-length reduction, `m`, default 0) and `dlc`
    /// (intrinsic-capacitance channel-length reduction, `m`, default 0). All
    /// of them are compile-time bypassed at those defaults, so omitting them
    /// emits the exact same expression graph as before.
    #[pyo3(signature = (
        d, g, s, b,
        w=None, l=None, kp=None, vto=None,
        *,
        n=None,
        lambda_expr=None,
        ut=None,
        gamma=None,
        phi=None,
        dvt=None,
        dbeta=None,
        cox=None,
        cgso=None,
        cgdo=None,
        cgbo=None,
        cbd=None,
        cbs=None,
        pb=None,
        mj=None,
        fc=None,
        kf=None,
        af=None,
        ef=1.0,
        dibl=None,
        theta=None,
        lambda_clm=None,
        v_clm=None,
        ntnoi=None,
        n0=None,
        ucrit=None,
        dl=None,
        dlc=None,
        pmos=false,
        name=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn add_ekv_mos(
        &mut self,
        d: u32,
        g: u32,
        s: u32,
        b: u32,
        w: Option<&Bound<'_, PyAny>>,
        l: Option<&Bound<'_, PyAny>>,
        kp: Option<&Bound<'_, PyAny>>,
        vto: Option<&Bound<'_, PyAny>>,
        n: Option<&Bound<'_, PyAny>>,
        lambda_expr: Option<&Bound<'_, PyAny>>,
        ut: Option<&Bound<'_, PyAny>>,
        gamma: Option<&Bound<'_, PyAny>>,
        phi: Option<&Bound<'_, PyAny>>,
        dvt: Option<&Bound<'_, PyAny>>,
        dbeta: Option<&Bound<'_, PyAny>>,
        cox: Option<&Bound<'_, PyAny>>,
        cgso: Option<&Bound<'_, PyAny>>,
        cgdo: Option<&Bound<'_, PyAny>>,
        cgbo: Option<&Bound<'_, PyAny>>,
        cbd: Option<&Bound<'_, PyAny>>,
        cbs: Option<&Bound<'_, PyAny>>,
        pb: Option<&Bound<'_, PyAny>>,
        mj: Option<&Bound<'_, PyAny>>,
        fc: Option<&Bound<'_, PyAny>>,
        kf: Option<&Bound<'_, PyAny>>,
        af: Option<&Bound<'_, PyAny>>,
        ef: f64,
        dibl: Option<&Bound<'_, PyAny>>,
        theta: Option<&Bound<'_, PyAny>>,
        lambda_clm: Option<&Bound<'_, PyAny>>,
        v_clm: Option<&Bound<'_, PyAny>>,
        ntnoi: Option<&Bound<'_, PyAny>>,
        n0: Option<&Bound<'_, PyAny>>,
        ucrit: Option<&Bound<'_, PyAny>>,
        dl: Option<&Bound<'_, PyAny>>,
        dlc: Option<&Bound<'_, PyAny>>,
        pmos: bool,
        name: Option<&str>,
    ) -> PyResult<usize> {
        let mut values = zym_circuit::ekv::EkvMosValues::new();
        values.polarity = if pmos {
            zym_circuit::MosPolarity::Pmos
        } else {
            zym_circuit::MosPolarity::Nmos
        };
        macro_rules! assign {
            ($field:ident : $arg:expr) => {
                if let Some(value) = $arg {
                    values.$field = self.value(value)?;
                }
            };
        }
        assign!(w: w);
        assign!(l: l);
        assign!(kp: kp);
        assign!(vto: vto);
        assign!(n: n);
        assign!(lambda: lambda_expr);
        assign!(ut: ut);
        assign!(gamma: gamma);
        assign!(phi: phi);
        assign!(dvt: dvt);
        assign!(dbeta: dbeta);
        assign!(cox: cox);
        assign!(cgso: cgso);
        assign!(cgdo: cgdo);
        assign!(cgbo: cgbo);
        assign!(cbd: cbd);
        assign!(cbs: cbs);
        assign!(pb: pb);
        assign!(mj: mj);
        assign!(fc: fc);
        assign!(kf: kf);
        assign!(af: af);
        assign!(dibl: dibl);
        assign!(theta: theta);
        assign!(lambda_clm: lambda_clm);
        assign!(v_clm: v_clm);
        assign!(ntnoi: ntnoi);
        assign!(n0: n0);
        assign!(ucrit: ucrit);
        assign!(dl: dl);
        assign!(dlc: dlc);
        values.ef = ef;
        let device = self
            .net
            .add_ekv_mos_values(NodeId(d), NodeId(g), NodeId(s), NodeId(b), &values)
            .map_err(map_error)?;
        if let Some(name) = name {
            self.net.set_mos_name(device, name);
        }
        Ok(device)
    }

    /// Registered MOSFET instance names, in insertion order.
    #[getter]
    fn mos_device_names(&self) -> Vec<String> {
        self.net
            .mos_devices()
            .iter()
            .map(|record| record.name.clone())
            .collect()
    }

    /// Renames a registered MOSFET instance.
    fn set_mos_name(&mut self, device: usize, name: &str) {
        self.net.set_mos_name(device, name);
    }

    #[pyo3(signature = (d, g, s, beta, vth, lambda_expr, v_smooth=0.05))]
    fn add_mosfet_smooth(
        &mut self,
        d: u32,
        g: u32,
        s: u32,
        beta: &Bound<'_, PyAny>,
        vth: &Bound<'_, PyAny>,
        lambda_expr: &Bound<'_, PyAny>,
        v_smooth: f64,
    ) -> PyResult<usize> {
        let beta = self.value(beta)?;
        let vth = self.value(vth)?;
        let lambda = self.value(lambda_expr)?;
        self.net
            .add_mosfet_smooth(NodeId(d), NodeId(g), NodeId(s), beta, vth, lambda, v_smooth)
            .map_err(map_error)
    }

    #[pyo3(signature = (d, g, s, beta, vth, lambda_expr, v_smooth=0.05))]
    fn add_pmos_smooth(
        &mut self,
        d: u32,
        g: u32,
        s: u32,
        beta: &Bound<'_, PyAny>,
        vth: &Bound<'_, PyAny>,
        lambda_expr: &Bound<'_, PyAny>,
        v_smooth: f64,
    ) -> PyResult<usize> {
        let beta = self.value(beta)?;
        let vth = self.value(vth)?;
        let lambda = self.value(lambda_expr)?;
        self.net
            .add_pmos_smooth(NodeId(d), NodeId(g), NodeId(s), beta, vth, lambda, v_smooth)
            .map_err(map_error)
    }

    fn add_bjt_ebers_moll(
        &mut self,
        c: u32,
        b: u32,
        e: u32,
        is_expr: &Bound<'_, PyAny>,
        bf_expr: &Bound<'_, PyAny>,
        br_expr: &Bound<'_, PyAny>,
        vt_expr: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let is = self.value(is_expr)?;
        let bf = self.value(bf_expr)?;
        let br = self.value(br_expr)?;
        let vt = self.value(vt_expr)?;
        self.net
            .add_bjt_ebers_moll(NodeId(c), NodeId(b), NodeId(e), is, bf, br, vt)
            .map_err(map_error)
    }

    fn add_nonlinear_current(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_ports: Vec<(u32, u32)>,
        expr: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let id = self.expr(expr)?;
        let ports: Vec<(NodeId, NodeId)> = ctrl_ports
            .into_iter()
            .map(|(p, n)| (NodeId(p), NodeId(n)))
            .collect();
        Ok(self
            .net
            .add_nonlinear_current(NodeId(out_p), NodeId(out_n), &ports, id))
    }

    /// Charge-conserving nonlinear capacitance: `i = dQ/dt` from `out_p` to
    /// `out_n`, with `Q` written in terms of the control ports.
    fn add_nonlinear_charge(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_ports: Vec<(u32, u32)>,
        expr: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let id = self.expr(expr)?;
        let ports: Vec<(NodeId, NodeId)> = ctrl_ports
            .into_iter()
            .map(|(p, n)| (NodeId(p), NodeId(n)))
            .collect();
        Ok(self
            .net
            .add_nonlinear_charge(NodeId(out_p), NodeId(out_n), &ports, id))
    }

    /// SPICE junction capacitor with the smooth singularity-free depletion
    /// charge.
    #[pyo3(signature = (p, n, cjo, vj, m, fc=None))]
    fn add_junction_cap(
        &mut self,
        p: u32,
        n: u32,
        cjo: &Bound<'_, PyAny>,
        vj: &Bound<'_, PyAny>,
        m: &Bound<'_, PyAny>,
        fc: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let cjo = self.value(cjo)?;
        let vj = self.value(vj)?;
        let m = self.value(m)?;
        let fc = match fc {
            Some(value) => self.value(value)?,
            None => zym_circuit::ElemValue::Numeric(0.5),
        };
        self.net
            .add_junction_cap(NodeId(p), NodeId(n), cjo, vj, m, fc)
            .map_err(map_error)
    }

    /// Diode current plus the full depletion + diffusion charge model.
    /// Returns `(diode_current_index, charge_index)`.
    #[pyo3(signature = (p, n, is_expr, nvt_expr, cjo, vj, m, fc=None, tt=None))]
    fn add_diode_with_cap(
        &mut self,
        p: u32,
        n: u32,
        is_expr: &Bound<'_, PyAny>,
        nvt_expr: &Bound<'_, PyAny>,
        cjo: &Bound<'_, PyAny>,
        vj: &Bound<'_, PyAny>,
        m: &Bound<'_, PyAny>,
        fc: Option<&Bound<'_, PyAny>>,
        tt: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<(usize, usize)> {
        let is = self.value(is_expr)?;
        let nvt = self.value(nvt_expr)?;
        let cjo = self.value(cjo)?;
        let vj = self.value(vj)?;
        let m = self.value(m)?;
        let fc = match fc {
            Some(value) => self.value(value)?,
            None => zym_circuit::ElemValue::Numeric(0.5),
        };
        let tt = match tt {
            Some(value) => self.value(value)?,
            None => zym_circuit::ElemValue::Numeric(0.0),
        };
        self.net
            .add_diode_with_cap(NodeId(p), NodeId(n), is, nvt, cjo, vj, m, fc, tt)
            .map_err(map_error)
    }

    /// Meyer-style multi-terminal gate charge `Q_g(V_gs, V_gd)`.
    fn add_gate_charge(
        &mut self,
        g: u32,
        s: u32,
        d: u32,
        cox: &Bound<'_, PyAny>,
        vfb: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let cox = self.value(cox)?;
        let vfb = self.value(vfb)?;
        self.net
            .add_gate_charge(NodeId(g), NodeId(s), NodeId(d), cox, vfb)
            .map_err(map_error)
    }

    /// Compiles the merged topology, exact symbolic Jacobian and factorisation
    /// schedule once.
    fn compile_dc_plan(&self) -> PyResult<PyNonlinearDcPlan> {
        let plan = NonlinearDcPlan::compile(&self.net).map_err(map_error)?;
        Ok(PyNonlinearDcPlan { plan })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan.
    #[pyo3(signature = (probes))]
    fn compile_dc_ac_adjoint_plan(&self, probes: Vec<u32>) -> PyResult<PyCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.into_iter().map(NodeId).collect();
        let plan = self
            .net
            .compile_dc_ac_adjoint_plan(&probes)
            .map_err(map_error)?;
        Ok(PyCoupledDcAcAdjointPlan { plan })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan with an explicit small-signal excitation source index.
    #[pyo3(signature = (probes, excitation=None))]
    fn compile_dc_ac_adjoint_plan_with_excitation(
        &self,
        probes: Vec<u32>,
        excitation: Option<usize>,
    ) -> PyResult<PyCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.into_iter().map(NodeId).collect();
        let plan = self
            .net
            .compile_dc_ac_adjoint_plan_with_excitation(&probes, excitation)
            .map_err(map_error)?;
        Ok(PyCoupledDcAcAdjointPlan { plan })
    }
    /// Adds an independent voltage source driven by a waveform dict (or a
    /// `zym.Expr` of the time symbol).
    fn add_vsrc_waveform(
        &mut self,
        p: u32,
        n: u32,
        waveform: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let waveform = self.waveform(waveform)?;
        Ok(self.net.add_vsrc_waveform(NodeId(p), NodeId(n), waveform))
    }

    /// Adds an independent current source driven by a waveform dict.
    fn add_isrc_waveform(
        &mut self,
        p: u32,
        n: u32,
        waveform: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let waveform = self.waveform(waveform)?;
        Ok(self.net.add_isrc_waveform(NodeId(p), NodeId(n), waveform))
    }

    /// SPICE `PULSE` voltage source.
    #[pyo3(signature = (p, n, v1, v2, delay=0.0, rise=0.0, fall=0.0, width=f64::INFINITY, period=0.0))]
    fn add_vsrc_pulse(
        &mut self,
        p: u32,
        n: u32,
        v1: f64,
        v2: f64,
        delay: f64,
        rise: f64,
        fall: f64,
        width: f64,
        period: f64,
    ) -> usize {
        self.net.add_vsrc_pulse(
            NodeId(p),
            NodeId(n),
            v1,
            v2,
            delay,
            rise,
            fall,
            width,
            period,
        )
    }

    /// SPICE `SIN` voltage source.
    #[pyo3(signature = (p, n, offset, amp, freq, delay=0.0, damping=0.0, phase=0.0))]
    fn add_vsrc_sine(
        &mut self,
        p: u32,
        n: u32,
        offset: f64,
        amp: f64,
        freq: f64,
        delay: f64,
        damping: f64,
        phase: f64,
    ) -> usize {
        self.net.add_vsrc_sine(
            NodeId(p),
            NodeId(n),
            offset,
            amp,
            freq,
            delay,
            damping,
            phase,
        )
    }

    /// Compiles the merged transient topology, fused symbolic Jacobian and
    /// waveform programme once.
    #[pyo3(signature = (
        method="bdf2",
        ic="dc",
        ic_values=None,
        max_newton_iters=30usize,
        abs_tol_v=1e-8,
        rel_tol_v=1e-5,
        abs_tol_i=1e-10,
        max_step_v=2.0,
        gmin=1e-12,
        lte_rel_tol=1e-3,
        lte_abs_tol=1e-6,
        h_init=0.0,
        h_min=1e-15,
        h_max=0.0,
        max_steps=100_000usize,
    ))]
    fn compile_transient_plan(
        &self,
        method: &str,
        ic: &str,
        ic_values: Option<&Bound<'_, PyAny>>,
        max_newton_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        lte_rel_tol: f64,
        lte_abs_tol: f64,
        h_init: f64,
        h_min: f64,
        h_max: f64,
        max_steps: usize,
    ) -> PyResult<PyNonlinearTransientPlan> {
        let values = match ic_values {
            Some(obj) => Some(read_f64s(obj)?),
            None => None,
        };
        let config = zym_circuit::TransientConfig {
            method: transient_method(method)?,
            ic: initial_condition(ic, values)?,
            max_newton_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            lte_rel_tol,
            lte_abs_tol,
            h_init,
            h_min,
            h_max,
            max_steps,
        };
        let plan =
            zym_circuit::NonlinearTransientPlan::compile(&self.net, config).map_err(map_error)?;
        Ok(PyNonlinearTransientPlan { plan })
    }

    /// SPICE `SIN` voltage source `v_offset + v_amp * sin(2 pi freq t)` with
    /// symbolic offset / amplitude (parameter names, `zym.Expr` or numbers),
    /// so transient and harmonic-balance plans evaluate them per corner.
    fn add_vsrc_sine_expr(
        &mut self,
        p: u32,
        n: u32,
        v_offset: &Bound<'_, PyAny>,
        v_amp: &Bound<'_, PyAny>,
        freq: f64,
    ) -> PyResult<usize> {
        let v_offset = self.expr_arg(v_offset)?;
        let v_amp = self.expr_arg(v_amp)?;
        Ok(self
            .net
            .add_vsrc_sine_expr(NodeId(p), NodeId(n), v_offset, v_amp, freq))
    }

    /// SPICE `SIN` current source `i_offset + i_amp * sin(2 pi freq t)` with
    /// symbolic offset / amplitude.
    fn add_isrc_sine_expr(
        &mut self,
        p: u32,
        n: u32,
        i_offset: &Bound<'_, PyAny>,
        i_amp: &Bound<'_, PyAny>,
        freq: f64,
    ) -> PyResult<usize> {
        let i_offset = self.expr_arg(i_offset)?;
        let i_amp = self.expr_arg(i_amp)?;
        Ok(self
            .net
            .add_isrc_sine_expr(NodeId(p), NodeId(n), i_offset, i_amp, freq))
    }

    /// Compiles the Harmonic Balance plan (periodic steady state) once.
    ///
    /// `harmonics` harmonics of `f0` are retained (`K = 2H + 1` real
    /// coefficients per unknown). `n_samples` defaults to the alias-free
    /// `next_pow2(4H + 2)`; `linear_solver` is `'auto'`, `'direct_sparse'` or
    /// `'gmres'` and `mode` the SIMD backend (`'auto'`, `'off'`, `'avx2'`,
    /// `'avx512'`).
    #[pyo3(signature = (
        f0,
        harmonics,
        n_samples=None,
        linear_solver="auto",
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    fn compile_hb_plan(
        &self,
        f0: f64,
        harmonics: usize,
        n_samples: Option<usize>,
        linear_solver: &str,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyHarmonicBalancePlan> {
        let config = hb_config(
            f0,
            harmonics,
            n_samples,
            linear_solver,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = HarmonicBalancePlan::compile(&self.net, &config).map_err(map_error)?;
        Ok(PyHarmonicBalancePlan { plan })
    }

    /// Compiles a Two-Tone Harmonic Balance plan (`Diamond` or `Box` truncation).
    #[pyo3(signature = (
        f1,
        f2,
        truncation="diamond",
        order=5usize,
        h1=None,
        h2=None,
        tone_sources=None,
        n_samples_1=None,
        n_samples_2=None,
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_restart=30usize,
        gmres_tol=1e-9,
        gmres_max_iters=150usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_two_tone_hb_plan(
        &mut self,
        f1: f64,
        f2: f64,
        truncation: &str,
        order: usize,
        h1: Option<usize>,
        h2: Option<usize>,
        tone_sources: Option<&Bound<'_, PyAny>>,
        n_samples_1: Option<usize>,
        n_samples_2: Option<usize>,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_restart: usize,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyTwoToneHbPlan> {
        let trunc = parse_two_tone_truncation(truncation, order, h1, h2)?;
        let sources = match tone_sources {
            Some(obj) if !obj.is_none() => {
                parse_two_tone_sources_net(&self.ctx, &mut self.net, obj)?
            }
            _ => Vec::new(),
        };
        let config = two_tone_hb_config(
            f1,
            f2,
            trunc,
            sources,
            n_samples_1,
            n_samples_2,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_restart,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = TwoToneHbPlan::compile(&self.net, &config).map_err(map_error)?;
        Ok(PyTwoToneHbPlan { plan })
    }

    /// Compiles a breakpoint-aligned Shooting Periodic Steady State (PSS) plan
    /// for hard-switching PWM power electronics (`period = 1 / f_s`).
    #[pyo3(signature = (
        period,
        steps_per_period=128usize,
        min_edge_steps=4usize,
        extra_breakpoints=None,
        method="trap",
        rannacher_steps=2usize,
        pre_shoot_cycles=1usize,
        max_shooting_iters=30usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        step_max_newton_iters=200usize,
        step_abs_tol_i=1e-11,
        gmin=1e-12,
        dc_warm_start=true,
        linear_solver="auto",
        gmres_restart=30usize,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_shooting_pss_plan(
        &self,
        period: f64,
        steps_per_period: usize,
        min_edge_steps: usize,
        extra_breakpoints: Option<Vec<f64>>,
        method: &str,
        rannacher_steps: usize,
        pre_shoot_cycles: usize,
        max_shooting_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        step_max_newton_iters: usize,
        step_abs_tol_i: f64,
        gmin: f64,
        dc_warm_start: bool,
        linear_solver: &str,
        gmres_restart: usize,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyShootingPssPlan> {
        let cfg = shooting_pss_config(
            period,
            steps_per_period,
            min_edge_steps,
            extra_breakpoints,
            method,
            rannacher_steps,
            pre_shoot_cycles,
            max_shooting_iters,
            abs_tol_v,
            rel_tol_v,
            step_max_newton_iters,
            step_abs_tol_i,
            gmin,
            dc_warm_start,
            linear_solver,
            gmres_restart,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = ShootingPssPlan::compile(&self.net, &cfg).map_err(map_error)?;
        Ok(PyShootingPssPlan { plan })
    }

    /// Compiles an HB-PAC periodic small-signal frequency-conversion plan.
    #[pyo3(signature = (
        f0,
        harmonics,
        probes,
        input_source=None,
        input_sideband=0isize,
        n_samples=None,
        linear_solver="auto",
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_hb_pac_plan(
        &self,
        f0: f64,
        harmonics: usize,
        probes: Vec<usize>,
        input_source: Option<usize>,
        input_sideband: isize,
        n_samples: Option<usize>,
        linear_solver: &str,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyHbPacPlan> {
        let hb = hb_config(
            f0,
            harmonics,
            n_samples,
            linear_solver,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let mut cfg = HbPacConfig::new(f0, harmonics, probes).with_input_sideband(input_sideband);
        if let Some(src) = input_source {
            cfg = cfg.with_input_source(src);
        }
        cfg.hb = hb;
        let plan = HbPacPlan::compile(&self.net, &cfg).map_err(map_error)?;
        Ok(PyHbPacPlan { plan })
    }

    /// Compiles an autonomous oscillator PSS plan.
    #[pyo3(signature = (
        f0_hint,
        harmonics,
        phase_unknown=None,
        t_stop=None,
        n_steps=4096usize,
        kick_node=None,
        kick_v=5e-3,
        f0_guess=None,
        x_init=None,
        max_iters=60usize,
        abs_tol_i=1e-12,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        min_amplitude=1e-4,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_autonomous_hb_plan(
        &self,
        f0_hint: f64,
        harmonics: usize,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: usize,
        kick_node: Option<u32>,
        kick_v: f64,
        f0_guess: Option<f64>,
        x_init: Option<Vec<f64>>,
        max_iters: usize,
        abs_tol_i: f64,
        abs_tol_v: f64,
        rel_tol_v: f64,
        min_amplitude: f64,
    ) -> PyResult<PyAutonomousHbPlan> {
        let mut cfg = AutonomousHbConfig::new(f0_hint, harmonics)
            .with_max_iters(max_iters)
            .with_min_amplitude(min_amplitude);
        cfg.phase_unknown = phase_unknown;
        cfg.abs_tol_i = abs_tol_i;
        cfg.abs_tol_v = abs_tol_v;
        cfg.rel_tol_v = rel_tol_v;
        cfg.startup = match (f0_guess, x_init) {
            (Some(f0_hz), Some(x_init)) => AutoStartup::Guess { f0_hz, x_init },
            (None, None) => AutoStartup::TransientFft {
                t_stop,
                n_steps,
                kick_node,
                kick_v,
            },
            _ => {
                return Err(value(
                    "f0_guess and x_init must both be provided for Guess startup",
                ))
            }
        };
        let plan = AutonomousHbPlan::compile(&self.net, &cfg).map_err(map_error)?;
        Ok(PyAutonomousHbPlan { plan })
    }

    /// Compiles a driven cyclostationary HB-PNOISE plan.
    #[pyo3(signature = (
        f0,
        harmonics,
        out_p,
        out_n=0u32,
        output_sideband=0isize,
        input_source=None,
        input_sideband=0isize,
        image_sideband=None,
        r_source=None,
        r_source_element=None,
        temp_k=300.15,
        f_floor=1e-3,
        n_samples=None,
        linear_solver="auto",
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_hb_pnoise_plan(
        &self,
        f0: f64,
        harmonics: usize,
        out_p: u32,
        out_n: u32,
        output_sideband: isize,
        input_source: Option<usize>,
        input_sideband: isize,
        image_sideband: Option<isize>,
        r_source: Option<f64>,
        r_source_element: Option<usize>,
        temp_k: f64,
        f_floor: f64,
        n_samples: Option<usize>,
        linear_solver: &str,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyHbPnoisePlan> {
        let hb = hb_config(
            f0,
            harmonics,
            n_samples,
            linear_solver,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let mut cfg = HbPnoiseConfig::new(f0, harmonics, NodeId(out_p), NodeId(out_n))
            .with_hb_config(hb)
            .with_output_sideband(output_sideband)
            .with_temp_k(temp_k)
            .with_f_floor(f_floor);
        cfg.input_source = input_source;
        cfg.input_sideband = input_sideband;
        cfg.image_sideband = image_sideband;
        cfg.r_source = r_source;
        cfg.r_source_element = r_source_element;
        let plan = HbPnoisePlan::compile(&self.net, &cfg).map_err(map_error)?;
        Ok(PyHbPnoisePlan { plan })
    }

    /// Compiles an autonomous oscillator PPV phase-noise plan.
    #[pyo3(signature = (
        f0_hint,
        harmonics,
        phase_unknown=None,
        t_stop=None,
        n_steps=4096usize,
        kick_node=None,
        kick_v=5e-3,
        f0_guess=None,
        x_init=None,
        max_iters=60usize,
        abs_tol_i=1e-12,
        abs_tol_v=1e-11,
        rel_tol_v=1e-11,
        min_amplitude=1e-4,
        temp_k=300.15,
        f_floor=1e-3,
        supply_sources=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_autonomous_pnoise_plan(
        &self,
        f0_hint: f64,
        harmonics: usize,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: usize,
        kick_node: Option<u32>,
        kick_v: f64,
        f0_guess: Option<f64>,
        x_init: Option<Vec<f64>>,
        max_iters: usize,
        abs_tol_i: f64,
        abs_tol_v: f64,
        rel_tol_v: f64,
        min_amplitude: f64,
        temp_k: f64,
        f_floor: f64,
        supply_sources: Option<Vec<usize>>,
    ) -> PyResult<PyAutonomousPnoisePlan> {
        let mut auto_cfg = AutonomousHbConfig::new(f0_hint, harmonics)
            .with_max_iters(max_iters)
            .with_min_amplitude(min_amplitude);
        auto_cfg.phase_unknown = phase_unknown;
        auto_cfg.abs_tol_i = abs_tol_i;
        auto_cfg.abs_tol_v = abs_tol_v;
        auto_cfg.rel_tol_v = rel_tol_v;
        auto_cfg.startup = match (f0_guess, x_init) {
            (Some(f0_hz), Some(x_init)) => AutoStartup::Guess { f0_hz, x_init },
            (None, None) => AutoStartup::TransientFft {
                t_stop,
                n_steps,
                kick_node,
                kick_v,
            },
            _ => {
                return Err(value(
                    "f0_guess and x_init must both be provided for Guess startup",
                ))
            }
        };
        let mut cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
            .with_temp_k(temp_k)
            .with_f_floor(f_floor);
        if let Some(sups) = supply_sources {
            cfg = cfg.with_supply_sources(sups);
        }
        let plan = AutonomousPnoisePlan::compile(&self.net, &cfg).map_err(map_error)?;
        Ok(PyAutonomousPnoisePlan { plan })
    }
}

/// A compiled nonlinear DC / PVT plan.
#[pyclass(name = "NonlinearDcPlan", module = "zym")]
pub struct PyNonlinearDcPlan {
    pub(crate) plan: NonlinearDcPlan,
}

#[pymethods]
impl PyNonlinearDcPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[getter]
    fn fill(&self) -> usize {
        self.plan.fill()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn num_outputs(&self) -> usize {
        self.plan.output_count()
    }

    #[getter]
    fn num_devices(&self) -> usize {
        self.plan.device_count()
    }

    /// Compiles a coupled DC→AC adjoint plan reusing this compiled DC topology.
    #[pyo3(signature = (netlist, probes, excitation=None))]
    fn compile_dc_ac_adjoint_plan_with_excitation(
        &self,
        netlist: &PyNonlinearNetlist,
        probes: Vec<u32>,
        excitation: Option<usize>,
    ) -> PyResult<PyCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.into_iter().map(NodeId).collect();
        let plan = self
            .plan
            .compile_dc_ac_adjoint_plan_with_excitation(&netlist.net, &probes, excitation)
            .map_err(map_error)?;
        Ok(PyCoupledDcAcAdjointPlan { plan })
    }

    #[pyo3(signature = (params=None, mode="auto", gmin=1e-12, init=None))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
        mode: &str,
        gmin: f64,
        init: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let params = match params {
            Some(obj) => read_f64s(obj)?,
            None => Vec::new(),
        };
        let mode = dc_mode(mode)?;
        let init = match init {
            Some(obj) => Some(read_f64s(obj)?),
            None => None,
        };
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let solution = py
            .detach(|| match init.as_deref() {
                Some(v) => self
                    .plan
                    .solve_single_with_initial(&params, Some(v), &cfg, mode),
                None => self.plan.solve_single(&params, &cfg, mode),
            })
            .map_err(map_error)?;
        f64_array(py, &solution)
    }

    /// Solves one operating point and reports whether Newton actually converged.
    ///
    /// Returns `(solution, converged, iters, residual)`. Without this a caller
    /// cannot distinguish a true solution from a Newton iterate that bailed out,
    /// which silently invalidates any gradient taken at that point.
    #[pyo3(signature = (params=None, tol=None, gmin=None, init=None, mode="auto"))]
    fn solve_single_checked(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
        tol: Option<f64>,
        gmin: Option<f64>,
        init: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let params = match params {
            Some(obj) => read_f64s(obj)?,
            None => Vec::new(),
        };
        let init = match init {
            Some(obj) => Some(read_f64s(obj)?),
            None => None,
        };
        let mode = dc_mode(mode)?;
        let mut cfg = DcSolveConfig::default();
        if let Some(t) = tol {
            cfg.rel_tol_v = t;
        }
        if let Some(g) = gmin {
            cfg.gmin = g;
        }
        let (solution, converged, iters, residual) = py
            .detach(|| {
                self.plan
                    .solve_single_reported(&params, init.as_deref(), &cfg, mode)
            })
            .map_err(map_error)?;
        Ok((solution, converged, iters, residual)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    /// Zero-copy batch solve: `corners` is a readable f64 buffer
    /// (`n_cases * num_params`) and `out` a writable f64 buffer
    /// (`n_cases * unknowns`). Returns the continuation-fallback count.
    #[pyo3(signature = (corners, n_cases, out, mode="auto"))]
    fn solve_batch_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_cases: usize,
        out: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<usize> {
        let corners = read_f64s(corners)?;
        let mode = dc_mode(mode)?;
        let checked = output_f64_span(out, n_cases * self.plan.unknowns())?;
        let mut values = vec![0.0f64; n_cases * self.plan.unknowns()];
        let cfg = DcSolveConfig::default();
        let result = py
            .detach(|| {
                self.plan
                    .solve_batch_into(&corners, n_cases, &mut values, &cfg, mode)
            })
            .map_err(map_error)?;
        copy_f64_to_span(&values, checked);
        Ok(result.fallback_cases)
    }

    #[pyo3(signature = (corners, n_cases, mode="auto", tol=None))]
    fn solve_batch(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_cases: usize,
        mode: &str,
        tol: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let corners = read_f64s(corners)?;
        let mode = dc_mode(mode)?;
        let cfg = match tol {
            Some(t) if t.is_finite() && t > 0.0 => DcSolveConfig {
                rel_tol_v: t,
                ..DcSolveConfig::default()
            },
            _ => DcSolveConfig::default(),
        };
        let (values, result) = py
            .detach(|| self.plan.solve_batch(&corners, n_cases, &cfg, mode))
            .map_err(map_error)?;
        let d = dc_stats(py, &result)?;
        let dict = d.bind(py).cast::<PyDict>()?;
        dict.set_item("solutions", f64_array(py, &values)?)?;
        Ok(d)
    }

    /// Warm-started 1-D sweep; returns the fallback count like
    /// `solve_batch_into`.
    #[pyo3(signature = (param_index, sweep_values, base_params, out, mode="auto", gmin=1e-12))]
    fn solve_dc_sweep_into(
        &self,
        py: Python<'_>,
        param_index: usize,
        sweep_values: &Bound<'_, PyAny>,
        base_params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
        mode: &str,
        gmin: f64,
    ) -> PyResult<usize> {
        let sweep = input_f64_slice(sweep_values)?;
        let base = input_f64_slice(base_params)?;
        let mode = dc_mode(mode)?;
        let values = output_f64_mut_slice(out, sweep.len() * self.plan.unknowns())?;
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan
                    .solve_dc_sweep_into(param_index, sweep, base, values, &cfg, mode)
            })
            .map_err(map_error)?;
        Ok(result.fallback_cases)
    }

    /// Exact DC adjoint VJP into caller-owned NumPy buffers (zero-copy).
    ///
    /// # Parameters
    /// * `tol` — optional relative voltage tolerance for the Newton solve. The
    ///   adjoint is only as exact as the operating point it linearises around,
    ///   so a finite-difference parity check needs a tighter solve than the
    ///   default `1e-6`.
    #[pyo3(signature = (corners, probe_nodes, d_loss_d_probes, out_probes, out_param_grads, mode="auto", tol=None))]
    fn solve_batch_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probe_nodes: &Bound<'_, PyAny>,
        d_loss_d_probes: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
        mode: &str,
        tol: Option<f64>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let dloss = input_f64_flat(d_loss_d_probes)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let n_params = self.plan.param_count();
        let n_corners = adjoint_corners(n_params, corners, probes.len(), dloss.len())?;
        let mut out_probes = output_f64_flat_mut(out_probes, n_corners * probes.len())?;
        let mut grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        check_adjoint_aliasing(&[&out_probes, &grads], &[corners, dloss])?;
        let cfg = match tol {
            Some(t) if t.is_finite() && t > 0.0 => DcSolveConfig {
                rel_tol_v: t,
                ..DcSolveConfig::default()
            },
            _ => DcSolveConfig::default(),
        };
        let result = py
            .detach(|| {
                self.plan.solve_batch_vjp_into(
                    corners,
                    &probes,
                    dloss,
                    &mut out_probes,
                    &mut grads,
                    &cfg,
                    mode,
                )
            })
            .map_err(map_error)?;
        dc_stats(py, &result)
    }

    /// Exact full probe Jacobian into caller-owned NumPy buffers (zero-copy).
    #[pyo3(signature = (corners, probe_nodes, out_probes, out_sensitivities, mode="auto"))]
    fn solve_batch_sensitivities_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probe_nodes: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_sensitivities: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let n_params = self.plan.param_count();
        let n_corners = adjoint_corners(n_params, corners, probes.len(), 0)?;
        let mut out_probes = output_f64_flat_mut(out_probes, n_corners * probes.len())?;
        let mut sens = output_f64_flat_mut(out_sensitivities, n_corners * probes.len() * n_params)?;
        check_adjoint_aliasing(&[&out_probes, &sens], &[corners])?;
        let cfg = DcSolveConfig::default();
        let result = py
            .detach(|| {
                self.plan.solve_batch_sensitivities_into(
                    corners,
                    &probes,
                    &mut out_probes,
                    &mut sens,
                    &cfg,
                    mode,
                )
            })
            .map_err(map_error)?;
        dc_stats(py, &result)
    }

    /// Allocating DC adjoint VJP returning `{"probes", "param_grads", ...}`.
    #[pyo3(signature = (corners, probe_nodes, d_loss_d_probes, mode="auto"))]
    fn solve_batch_vjp(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probe_nodes: &Bound<'_, PyAny>,
        d_loss_d_probes: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let dloss = input_f64_flat(d_loss_d_probes)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (probes_out, grads, result) = py
            .detach(|| {
                self.plan
                    .solve_batch_vjp(corners, &probes, dloss, &cfg, mode)
            })
            .map_err(map_error)?;
        let d = dc_stats(py, &result)?;
        let dict = d.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("param_grads", f64_array(py, &grads)?)?;
        Ok(d)
    }

    /// Allocating DC probe-Jacobian sensitivity wrapper.
    #[pyo3(signature = (corners, probe_nodes, mode="auto"))]
    fn solve_batch_sensitivities(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probe_nodes: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (probes_out, sens, result) = py
            .detach(|| {
                self.plan
                    .solve_batch_sensitivities(corners, &probes, &cfg, mode)
            })
            .map_err(map_error)?;
        let d = dc_stats(py, &result)?;
        let dict = d.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("sensitivities", f64_array(py, &sens)?)?;
        Ok(d)
    }

    #[pyo3(signature = (dc_solution, params, out_p, out_n, excitation=None, gmin=0.0))]
    fn linearize_ac_plan(
        &self,
        py: Python<'_>,
        dc_solution: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
        out_p: u32,
        out_n: u32,
        excitation: Option<usize>,
        gmin: f64,
    ) -> PyResult<PyAcPlan> {
        let dc = read_f64s(dc_solution)?;
        let params = read_f64s(params)?;
        let options = AcPlanConfig {
            out_p: NodeId(out_p),
            out_n: NodeId(out_n),
            excitation,
            gmin,
        };
        let plan = py
            .detach(|| self.plan.linearize_ac_plan(&dc, &params, options))
            .map_err(map_error)?;
        Ok(PyAcPlan { plan })
    }

    /// Compiled device operating-point small-signal dictionary.
    ///
    /// Returns one dict per registered MOSFET with the exact analytical
    /// `id, vgs, vds, vsb, gm, gds, ro, gmb, gm_over_id, cgs, cgd, cgb, cds,
    /// cdg, cdd`, the EKV inversion coefficient, the region and `vdsat`.
    /// The six capacitances are the gate and drain rows of the Ward-Dutton
    /// matrix (`cdb` follows from charge conservation), so the hybrid-pi
    /// model built from the dictionary reproduces the compiled AC response
    /// exactly.
    #[pyo3(signature = (dc_solution, params))]
    fn extract_mos_op(
        &self,
        py: Python<'_>,
        dc_solution: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let dc = read_f64s(dc_solution)?;
        let params = read_f64s(params)?;
        let ops = py
            .detach(|| self.plan.extract_mos_op(&dc, &params))
            .map_err(map_error)?;
        let list = PyList::empty(py);
        for op in &ops {
            let d = PyDict::new(py);
            d.set_item("name", op.name.clone())?;
            d.set_item("kind", op.kind.name())?;
            d.set_item("polarity", op.polarity.name())?;
            d.set_item("id", op.id)?;
            d.set_item("vgs", op.vgs)?;
            d.set_item("vds", op.vds)?;
            d.set_item("vsb", op.vsb)?;
            d.set_item("gm", op.gm)?;
            d.set_item("gds", op.gds)?;
            d.set_item("ro", op.ro)?;
            d.set_item("gmb", op.gmb)?;
            d.set_item("gm_over_id", op.gm_over_id)?;
            d.set_item("cgs", op.cgs)?;
            d.set_item("cgd", op.cgd)?;
            d.set_item("cgb", op.cgb)?;
            d.set_item("cds", op.cds)?;
            d.set_item("cdg", op.cdg)?;
            d.set_item("cdd", op.cdd)?;
            match op.inversion_coeff {
                Some(ic) => d.set_item("inversion_coeff", ic)?,
                None => d.set_item("inversion_coeff", py.None())?,
            }
            d.set_item("region", op.region.variant_name())?;
            d.set_item("vdsat", op.vdsat)?;
            list.append(d)?;
        }
        Ok(list.into_any().unbind())
    }

    /// `{ "M1_gm": ..., "M1_ro": ... }` map for the symbolic MNA / SAG path.
    #[pyo3(signature = (dc_solution, params))]
    fn mos_op_dict(
        &self,
        py: Python<'_>,
        dc_solution: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let dc = read_f64s(dc_solution)?;
        let params = read_f64s(params)?;
        let map = py
            .detach(|| self.plan.mos_op_dict(&dc, &params))
            .map_err(map_error)?;
        let d = PyDict::new(py);
        for (key, value) in map {
            d.set_item(key, value)?;
        }
        Ok(d.into_any().unbind())
    }

    /// Flat operating-point row per device, in `mos_op_names()` order.
    #[pyo3(signature = (dc_solution, params))]
    fn mos_op_flat(
        &self,
        py: Python<'_>,
        dc_solution: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let dc = read_f64s(dc_solution)?;
        let params = read_f64s(params)?;
        let values = py
            .detach(|| self.plan.mos_op_flat(&dc, &params))
            .map_err(map_error)?;
        f64_array(py, &values)
    }

    /// Flat key names for [`Self::mos_op_flat`].
    fn mos_op_names(&self) -> Vec<String> {
        self.plan.mos_op_names()
    }

    /// Number of registered MOSFETs.
    #[getter]
    fn num_mos_devices(&self) -> usize {
        self.plan.mos_device_count()
    }
}

// ----------------------------------------------------------------------
// compiled nonlinear transient simulation
// ----------------------------------------------------------------------

fn transient_stats(
    py: Python<'_>,
    result: &zym_circuit::TransientBatchResult,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("corners", result.corners)?;
    d.set_item("steps", result.steps)?;
    d.set_item("blocks", result.blocks)?;
    d.set_item("converged", result.converged)?;
    d.set_item("failed", result.failed)?;
    d.set_item("fallback_steps", result.fallback_steps)?;
    d.set_item("nan_count", result.nan_count)?;
    d.set_item("total_newton_iters", result.total_newton_iters)?;
    d.set_item("avg_newton_iters", result.avg_newton_iters)?;
    d.set_item("max_residual", result.max_residual)?;
    Ok(d.into_any().unbind())
}

fn transient_method(name: &str) -> PyResult<zym_circuit::TransientMethod> {
    match name {
        "be" | "bdf1" | "euler" | "backward-euler" => {
            Ok(zym_circuit::TransientMethod::BackwardEuler)
        }
        "trap" | "trapezoidal" | "tr" => Ok(zym_circuit::TransientMethod::Trapezoidal),
        "bdf2" | "gear2" => Ok(zym_circuit::TransientMethod::Bdf2),
        other => Err(value(format!(
            "transient method must be 'be', 'trap' or 'bdf2', got {other}"
        ))),
    }
}

fn initial_condition(
    name: &str,
    values: Option<Vec<f64>>,
) -> PyResult<zym_circuit::InitialCondition> {
    match name {
        "zero" => Ok(zym_circuit::InitialCondition::Zero),
        "dc" | "dcop" | "op" => Ok(zym_circuit::InitialCondition::DcOp),
        "explicit" => Ok(zym_circuit::InitialCondition::Explicit(
            values.ok_or_else(|| value("explicit initial condition needs ic_values"))?,
        )),
        other => Err(value(format!(
            "initial condition must be 'zero', 'dc' or 'explicit', got {other}"
        ))),
    }
}

fn corner_scales(
    obj: Option<&Bound<'_, PyAny>>,
    n_corners: usize,
) -> PyResult<Option<Vec<zym_circuit::CornerScale>>> {
    let Some(obj) = obj else {
        return Ok(None);
    };
    let flat = read_f64s(obj)?;
    if flat.len() == 3 {
        return Ok(Some(vec![
            zym_circuit::CornerScale::new(
                flat[0], flat[1], flat[2]
            );
            n_corners
        ]));
    }
    if flat.len() != 3 * n_corners {
        return Err(value(format!(
            "corner scales need 3 or {} values, got {}",
            3 * n_corners,
            flat.len()
        )));
    }
    Ok(Some(
        flat.chunks_exact(3)
            .map(|c| zym_circuit::CornerScale::new(c[0], c[1], c[2]))
            .collect(),
    ))
}

fn infer_corners(corners: &[f64], n_params: usize, n_corners: Option<usize>) -> PyResult<usize> {
    let n = match n_corners {
        Some(n) => n,
        None if n_params == 0 => 1,
        None => corners.len() / n_params,
    };
    if n_params > 0 && corners.len() < n * n_params {
        return Err(value(format!(
            "expected {} corner parameter values, got {}",
            n * n_params,
            corners.len()
        )));
    }
    Ok(n)
}

impl PyNonlinearNetlist {
    fn waveform(&self, obj: &Bound<'_, PyAny>) -> PyResult<zym_circuit::Waveform> {
        if obj.extract::<PyRef<'_, PyExpr>>().is_ok() {
            let id = self.expr(obj)?;
            return Ok(zym_circuit::Waveform::Expr {
                expr: id,
                time_sym: self.net.time_symbol(),
            });
        }
        let dict = obj
            .cast::<PyDict>()
            .map_err(|_| type_err("waveform must be a dict or a zym.Expr"))?;
        let kind: String = match dict.get_item("type")? {
            Some(value) => value.extract()?,
            None => "dc".to_string(),
        };
        let number = |key: &str, default: f64| -> PyResult<f64> {
            match dict.get_item(key)? {
                Some(value) => value.extract::<f64>(),
                None => Ok(default),
            }
        };
        match kind.as_str() {
            "dc" => Ok(zym_circuit::Waveform::Dc(number("value", 0.0)?)),
            "pulse" => Ok(zym_circuit::Waveform::Pulse {
                v1: number("v1", 0.0)?,
                v2: number("v2", 1.0)?,
                t_delay: number("delay", 0.0)?,
                t_rise: number("rise", 0.0)?,
                t_fall: number("fall", 0.0)?,
                t_width: number("width", f64::INFINITY)?,
                period: number("period", 0.0)?,
            }),
            "sine" | "sin" => Ok(zym_circuit::Waveform::Sine {
                v_offset: number("offset", 0.0)?,
                v_amp: number("amp", 1.0)?,
                freq_hz: number("freq", 1.0)?,
                t_delay: number("delay", 0.0)?,
                damping: number("damping", 0.0)?,
                phase_deg: number("phase", 0.0)?,
            }),
            "pwl" => {
                let points = dict
                    .get_item("points")?
                    .ok_or_else(|| value("pwl waveform needs a 'points' list"))?;
                let mut out = Vec::new();
                for item in points.try_iter()? {
                    let item = item?;
                    let pair: (f64, f64) = item.extract()?;
                    out.push(pair);
                }
                out.sort_by(|a: &(f64, f64), b| {
                    a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
                });
                Ok(zym_circuit::Waveform::Pwl(out))
            }
            "expr" => {
                let expr = dict
                    .get_item("expr")?
                    .ok_or_else(|| value("expr waveform needs an 'expr' entry"))?;
                let id = self.expr(&expr)?;
                Ok(zym_circuit::Waveform::Expr {
                    expr: id,
                    time_sym: self.net.time_symbol(),
                })
            }
            other => Err(value(format!(
                "waveform type must be 'dc', 'pulse', 'sine', 'pwl' or 'expr', got {other}"
            ))),
        }
    }
}

/// A compiled nonlinear transient plan.
#[pyclass(name = "NonlinearTransientPlan", module = "zym")]
pub struct PyNonlinearTransientPlan {
    plan: zym_circuit::NonlinearTransientPlan,
}

#[pymethods]
impl PyNonlinearTransientPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[getter]
    fn fill(&self) -> usize {
        self.plan.fill()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn num_capacitors(&self) -> usize {
        self.plan.capacitor_count()
    }

    #[getter]
    fn num_inductors(&self) -> usize {
        self.plan.inductor_count()
    }

    #[getter]
    fn num_waveforms(&self) -> usize {
        self.plan.waveform_count()
    }

    /// Zero-copy fixed-step batch solve.
    ///
    /// `out` is `n_corners * n_probes * (n_steps + 1)` row-major: corner, then
    /// probe, then time. Returns a statistics dict.
    #[pyo3(signature = (corners, t_stop, n_steps, probe_nodes, out, n_corners=None, scales=None, mode="auto"))]
    fn solve_fixed_step_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: Vec<usize>,
        out: &Bound<'_, PyAny>,
        n_corners: Option<usize>,
        scales: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = read_f64s(corners)?;
        let n_corners = infer_corners(&corners, self.plan.param_count(), n_corners)?;
        let scales = corner_scales(scales, n_corners)?;
        let mode = dc_mode(mode)?;
        let values = output_f64_mut_slice(out, n_corners * probe_nodes.len() * (n_steps + 1))?;
        let result = py
            .detach(|| {
                self.plan.solve_fixed_step_into(
                    &corners,
                    n_corners,
                    scales.as_deref(),
                    t_stop,
                    n_steps,
                    &probe_nodes,
                    values,
                    mode,
                )
            })
            .map_err(map_error)?;
        transient_stats(py, &result)
    }

    /// Allocating fixed-step batch solve returning `{values, ...stats}`.
    #[pyo3(signature = (corners, t_stop, n_steps, probe_nodes, n_corners=None, scales=None, mode="auto"))]
    fn solve_fixed_step(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: Vec<usize>,
        n_corners: Option<usize>,
        scales: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = read_f64s(corners)?;
        let n_corners = infer_corners(&corners, self.plan.param_count(), n_corners)?;
        let scales = corner_scales(scales, n_corners)?;
        let mode = dc_mode(mode)?;
        let (values, result) = py
            .detach(|| {
                self.plan.solve_fixed_step(
                    &corners,
                    n_corners,
                    scales.as_deref(),
                    t_stop,
                    n_steps,
                    &probe_nodes,
                    mode,
                )
            })
            .map_err(map_error)?;
        let stats = transient_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("values", f64_array(py, &values)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Exact discrete-adjoint transient VJP into caller-owned NumPy buffers.
    ///
    /// `d_loss_d_probes` and `out_probes` are
    /// `n_corners * n_probes * (n_steps + 1)`; `out_param_grads` is
    /// `n_corners * num_params`. All buffers pass full aliasing/shape checks.
    #[pyo3(signature = (corners, t_stop, n_steps, probe_nodes, d_loss_d_probes, out_probes, out_param_grads, mode="auto"))]
    fn solve_fixed_step_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: &Bound<'_, PyAny>,
        d_loss_d_probes: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let dloss = input_f64_flat(d_loss_d_probes)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let n_params = self.plan.param_count();
        let n_probes = probes.len();
        let stride = n_steps + 1;
        let n_corners = if n_params > 0 {
            if corners.len() % n_params != 0 {
                return Err(value(format!(
                    "corner buffer length {} is not a multiple of {n_params} parameters",
                    corners.len()
                )));
            }
            corners.len() / n_params
        } else if n_probes > 0 && dloss.len() % (n_probes * stride) == 0 {
            dloss.len() / (n_probes * stride)
        } else {
            0
        };
        let mut probes_out = output_f64_flat_mut(out_probes, n_corners * n_probes * stride)?;
        let mut grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        check_adjoint_aliasing(&[&probes_out, &grads], &[corners, dloss])?;
        let cfg = self.plan.config().clone();
        let result = py
            .detach(|| {
                self.plan.solve_fixed_step_vjp_into(
                    corners,
                    t_stop,
                    n_steps,
                    &probes,
                    dloss,
                    &mut probes_out,
                    &mut grads,
                    &cfg,
                    mode,
                )
            })
            .map_err(map_error)?;
        transient_stats(py, &result)
    }

    /// Exact MSE-loss transient VJP: one forward and one backward pass.
    ///
    /// `target`, `out_probes` are `n_corners * n_probes * (n_steps + 1)`;
    /// `out_loss` is `n_corners`; `out_param_grads` is `n_corners * num_params`.
    #[pyo3(signature = (corners, t_stop, n_steps, probe_nodes, target, out_loss, out_probes, out_param_grads, mode="auto"))]
    fn solve_fixed_step_mse_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: &Bound<'_, PyAny>,
        target: &Bound<'_, PyAny>,
        out_loss: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let target = input_f64_flat(target)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let n_params = self.plan.param_count();
        let n_probes = probes.len();
        let stride = n_steps + 1;
        let n_corners = if n_params > 0 {
            if corners.len() % n_params != 0 {
                return Err(value(format!(
                    "corner buffer length {} is not a multiple of {n_params} parameters",
                    corners.len()
                )));
            }
            corners.len() / n_params
        } else if n_probes > 0 && target.len() % (n_probes * stride) == 0 {
            target.len() / (n_probes * stride)
        } else {
            0
        };
        let mut loss = output_f64_flat_mut(out_loss, n_corners)?;
        let mut probes_out = output_f64_flat_mut(out_probes, n_corners * n_probes * stride)?;
        let mut grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        check_adjoint_aliasing(&[&loss, &probes_out, &grads], &[corners, target])?;
        let cfg = self.plan.config().clone();
        let result = py
            .detach(|| {
                self.plan.solve_fixed_step_mse_vjp_into(
                    corners,
                    t_stop,
                    n_steps,
                    &probes,
                    target,
                    &mut loss,
                    &mut probes_out,
                    &mut grads,
                    &cfg,
                    mode,
                )
            })
            .map_err(map_error)?;
        transient_stats(py, &result)
    }

    /// Allocating transient discrete-adjoint VJP returning
    /// `{"probes", "param_grads", ...stats}`.
    #[pyo3(signature = (corners, t_stop, n_steps, probe_nodes, d_loss_d_probes, mode="auto"))]
    fn solve_fixed_step_vjp(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: &Bound<'_, PyAny>,
        d_loss_d_probes: &Bound<'_, PyAny>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let dloss = input_f64_flat(d_loss_d_probes)?;
        let probes = read_usize_indices(probe_nodes)?;
        let mode = dc_mode(mode)?;
        let n_params = self.plan.param_count();
        let n_probes = probes.len();
        let stride = n_steps + 1;
        let n_corners = if n_params > 0 {
            corners.len() / n_params
        } else if n_probes > 0 {
            dloss.len() / (n_probes * stride)
        } else {
            0
        };
        let cfg = self.plan.config().clone();
        let (probes_out, grads, result) = py
            .detach(|| {
                self.plan
                    .solve_fixed_step_vjp(corners, t_stop, n_steps, &probes, dloss, &cfg, mode)
            })
            .map_err(map_error)?;
        let _ = n_corners;
        let stats = transient_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("param_grads", f64_array(py, &grads)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Variable-step adaptive LTE integration of one corner.
    #[pyo3(signature = (params, t_stop, probe_nodes, scale=None))]
    fn solve_adaptive(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        t_stop: f64,
        probe_nodes: Vec<usize>,
        scale: Option<(f64, f64, f64)>,
    ) -> PyResult<Py<PyAny>> {
        let params = read_f64s(params)?;
        let scale = scale
            .map(|(r, c, l)| zym_circuit::CornerScale::new(r, c, l))
            .unwrap_or_default();
        let result = py
            .detach(|| {
                self.plan
                    .solve_adaptive_scaled(&params, scale, t_stop, &probe_nodes)
            })
            .map_err(map_error)?;
        let d = PyDict::new(py);
        d.set_item("times", f64_array(py, &result.times)?)?;
        let probes = PyList::empty(py);
        for values in &result.probes {
            probes.append(f64_array(py, values)?)?;
        }
        d.set_item("probes", probes)?;
        d.set_item("accepted_steps", result.accepted_steps)?;
        d.set_item("rejected_steps", result.rejected_steps)?;
        d.set_item("total_newton_iters", result.total_newton_iters)?;
        Ok(d.into_any().unbind())
    }

    /// Runs the adaptive integrator for every corner and interpolates each
    /// trajectory onto `out_times`.
    #[pyo3(signature = (corners, out_times, probe_nodes, out, n_corners=None, scales=None, mode="auto"))]
    fn solve_adaptive_corners_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        out_times: &Bound<'_, PyAny>,
        probe_nodes: Vec<usize>,
        out: &Bound<'_, PyAny>,
        n_corners: Option<usize>,
        scales: Option<&Bound<'_, PyAny>>,
        mode: &str,
    ) -> PyResult<Py<PyAny>> {
        let corners = read_f64s(corners)?;
        let out_times = read_f64s(out_times)?;
        let n_corners = infer_corners(&corners, self.plan.param_count(), n_corners)?;
        let scales = corner_scales(scales, n_corners)?;
        let mode = dc_mode(mode)?;
        let values = output_f64_mut_slice(out, n_corners * probe_nodes.len() * out_times.len())?;
        let result = py
            .detach(|| {
                self.plan.solve_adaptive_corners_into(
                    &corners,
                    n_corners,
                    scales.as_deref(),
                    &out_times,
                    &probe_nodes,
                    values,
                    mode,
                )
            })
            .map_err(map_error)?;
        let d = PyDict::new(py);
        d.set_item("corners", result.corners)?;
        d.set_item("out_times", result.out_times)?;
        d.set_item("accepted_steps", result.accepted_steps)?;
        d.set_item("rejected_steps", result.rejected_steps)?;
        d.set_item("total_newton_iters", result.total_newton_iters)?;
        d.set_item("min_steps", result.min_steps)?;
        d.set_item("max_steps", result.max_steps)?;
        Ok(d.into_any().unbind())
    }
}

// ----------------------------------------------------------------------
// compiled harmonic balance (periodic steady state)
// ----------------------------------------------------------------------

/// Borrows a validated read-only `f64` buffer without copying; any other
/// sequence (list, tuple, range) is read into a temporary.
pub(crate) fn input_f64s<'a>(obj: &'a Bound<'a, PyAny>) -> PyResult<std::borrow::Cow<'a, [f64]>> {
    if pyo3::buffer::PyUntypedBuffer::get(obj).is_ok() {
        return Ok(std::borrow::Cow::Borrowed(input_f64_flat(obj)?));
    }
    Ok(std::borrow::Cow::Owned(read_f64s(obj)?))
}

fn hb_solver(name: &str) -> PyResult<HbLinearSolver> {
    match name {
        "auto" => Ok(HbLinearSolver::Auto),
        "direct_sparse" | "direct" | "sparse" | "lu" => Ok(HbLinearSolver::DirectSparse),
        "gmres" => Ok(HbLinearSolver::Gmres),
        other => Err(value(format!(
            "linear_solver must be 'auto', 'direct_sparse' or 'gmres', got {other}"
        ))),
    }
}

fn hb_solver_name(solver: HbLinearSolver) -> &'static str {
    match solver {
        HbLinearSolver::Auto => "auto",
        HbLinearSolver::DirectSparse => "direct_sparse",
        HbLinearSolver::Gmres => "gmres",
    }
}

fn hb_stats(py: Python<'_>, result: &HbBatchResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("cases", result.cases)?;
    d.set_item("converged", result.converged)?;
    d.set_item("failed", result.failed)?;
    d.set_item("fallback_cases", result.fallback_cases)?;
    d.set_item("blocks", result.blocks)?;
    d.set_item("max_residual", result.max_residual)?;
    d.set_item("avg_iterations", result.avg_iterations)?;
    d.set_item(
        "iterations",
        f64_array(
            py,
            &result
                .iterations
                .iter()
                .map(|&i| i as f64)
                .collect::<Vec<_>>(),
        )?,
    )?;
    d.set_item("residuals", f64_array(py, &result.residuals)?)?;
    d.set_item(
        "converged_mask",
        PyList::new(py, result.converged_mask.iter().map(|&b| b))?,
    )?;
    Ok(d.into_any().unbind())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hb_config(
    f0: f64,
    harmonics: usize,
    n_samples: Option<usize>,
    linear_solver: &str,
    max_iters: usize,
    abs_tol_v: f64,
    rel_tol_v: f64,
    abs_tol_i: f64,
    max_step_v: f64,
    gmin: f64,
    dc_warm_start: bool,
    enable_continuation: bool,
    gmres_tol: f64,
    gmres_max_iters: usize,
    mode: &str,
) -> PyResult<HbConfig> {
    if !f0.is_finite() || f0 <= 0.0 {
        return Err(value(format!("f0 must be finite and positive, got {f0}")));
    }
    if harmonics == 0 {
        return Err(value("harmonics must be at least 1"));
    }
    Ok(HbConfig {
        f0,
        harmonics,
        n_samples,
        linear_solver: hb_solver(linear_solver)?,
        max_iters,
        abs_tol_v,
        rel_tol_v,
        abs_tol_i,
        max_step_v,
        gmin,
        dc_warm_start,
        enable_continuation,
        gmres_tol,
        gmres_max_iters,
        simd: dc_mode(mode)?,
    })
}

/// Element count of a validated writable flat `f64` buffer.
fn output_f64_len(obj: &Bound<'_, PyAny>) -> PyResult<usize> {
    let buf = buffer_check::get_buffer(obj)?;
    Ok(buffer_check::check_py_buffer_flat(&buf, Elem::F64, true)?.n)
}

/// Corner count of a cotangent-style buffer, as the Rust entry points infer
/// it: a whole number of `param_count` rows, else `aux_len / aux_unit`.
fn hb_infer_corners(
    corners: &[f64],
    n_params: usize,
    aux_len: usize,
    aux_unit: usize,
) -> PyResult<usize> {
    if n_params > 0 {
        if corners.len() % n_params != 0 {
            return Err(value(format!(
                "expected a whole number of {n_params}-value corner rows, got {}",
                corners.len()
            )));
        }
        Ok(corners.len() / n_params)
    } else if aux_unit > 0 && aux_len % aux_unit == 0 {
        Ok(aux_len / aux_unit)
    } else {
        Err(value(
            "cannot infer the corner count from the cotangent length",
        ))
    }
}

/// Validates one dense spectrum before it reaches functions that only
/// `assert!` on the Rust side.
fn hb_check_spectrum(
    plan: &HarmonicBalancePlan,
    spectrum: &[f64],
    probe: usize,
    harmonic: usize,
) -> PyResult<()> {
    let k = plan.spectrum_len();
    if probe >= plan.unknowns() {
        return Err(value(format!(
            "probe {probe} is outside the {} MNA unknowns",
            plan.unknowns()
        )));
    }
    if harmonic > plan.num_harmonics() {
        return Err(value(format!(
            "harmonic {harmonic} exceeds the {} retained harmonics",
            plan.num_harmonics()
        )));
    }
    if spectrum.len() < (probe + 1) * k {
        return Err(value(format!(
            "spectrum needs {} values for probe {probe}, got {}",
            (probe + 1) * k,
            spectrum.len()
        )));
    }
    Ok(())
}

/// A compiled Harmonic Balance (periodic steady state) plan.
#[pyclass(name = "HarmonicBalancePlan", module = "zym")]
pub struct PyHarmonicBalancePlan {
    plan: HarmonicBalancePlan,
}

#[pymethods]
impl PyHarmonicBalancePlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    /// Real coefficients per unknown, `K = 2H + 1`.
    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn num_harmonics(&self) -> usize {
        self.plan.num_harmonics()
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.plan.num_samples()
    }

    #[getter]
    fn fundamental(&self) -> f64 {
        self.plan.fundamental()
    }

    /// Values per corner in a solution, `N * K`.
    #[getter]
    fn solution_len(&self) -> usize {
        self.plan.solution_len()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[getter]
    fn fill(&self) -> usize {
        self.plan.fill()
    }

    /// Linear solver the compiled plan uses: `'direct_sparse'` or `'gmres'`
    /// (`'auto'` resolves at compile time).
    #[getter]
    fn linear_solver(&self) -> &'static str {
        hb_solver_name(self.plan.linear_solver())
    }

    #[getter]
    fn lanes(&self) -> usize {
        self.plan.lanes()
    }

    #[getter]
    fn is_matrix_free(&self) -> bool {
        self.plan.is_matrix_free()
    }

    #[getter]
    fn num_devices(&self) -> usize {
        self.plan.device_count()
    }

    #[getter]
    fn num_charges(&self) -> usize {
        self.plan.charge_count()
    }

    #[getter]
    fn num_waveforms(&self) -> usize {
        self.plan.waveform_count()
    }

    #[getter]
    fn time_step(&self) -> f64 {
        self.plan.time_step()
    }

    /// Writes the `num_samples` sample times of one period into `out`.
    fn sample_times_into(&self, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let out = output_f64_flat_mut(out, self.plan.num_samples())?;
        self.plan.sample_times_into(out);
        Ok(())
    }

    /// Sample times `m / (M f0)` of one period.
    fn sample_times(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let mut out = vec![0.0f64; self.plan.num_samples()];
        self.plan.sample_times_into(&mut out);
        f64_array(py, &out)
    }

    /// Solves one periodic steady state and returns its dense spectrum
    /// (`solution_len` values).
    #[pyo3(signature = (params=None))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let empty = [0.0f64; 0];
        let params = match params {
            Some(obj) => input_f64s(obj)?,
            None => std::borrow::Cow::Borrowed(&empty[..]),
        };
        let solution = py
            .detach(|| self.plan.solve_single(&params))
            .map_err(map_error)?;
        f64_array(py, &solution)
    }

    /// Zero-copy single solve into `out` (`solution_len` values); returns a
    /// statistics dict.
    #[pyo3(signature = (params, out))]
    fn solve_single_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let out = output_f64_flat_mut(out, self.plan.solution_len())?;
        check_adjoint_aliasing(&[out], &[params.as_ref()])?;
        let (mut iterations, mut residuals, mut converged) =
            ([0usize; 1], [f64::INFINITY; 1], [false; 1]);
        let fallback_cases = py
            .detach(|| {
                self.plan.solve_batch_into_with_status(
                    &params,
                    1,
                    out,
                    &mut iterations,
                    &mut residuals,
                    &mut converged,
                )
            })
            .map_err(map_error)?;
        let result = HbBatchResult::aggregate(
            1,
            fallback_cases,
            1,
            &iterations,
            &residuals,
            &converged,
            true,
        );
        hb_stats(py, &result)
    }

    /// Zero-copy batch solve: `corners` is a readable f64 buffer
    /// (`n_corners * num_params`) and `out` a writable f64 buffer
    /// (`n_corners * solution_len`). Returns a statistics dict with the
    /// per-corner Newton iterations, residuals and convergence mask.
    fn solve_batch_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let out = output_f64_flat_mut(out, n_corners * self.plan.solution_len())?;
        check_adjoint_aliasing(&[out], &[corners.as_ref()])?;
        let mut iterations = vec![0usize; n_corners];
        let mut residuals = vec![f64::INFINITY; n_corners];
        let mut converged = vec![false; n_corners];
        let fallback_cases = py
            .detach(|| {
                self.plan.solve_batch_into_with_status(
                    &corners,
                    n_corners,
                    out,
                    &mut iterations,
                    &mut residuals,
                    &mut converged,
                )
            })
            .map_err(map_error)?;
        let result = HbBatchResult::aggregate(
            n_corners,
            fallback_cases,
            n_corners.div_ceil(self.plan.lanes()),
            &iterations,
            &residuals,
            &converged,
            true,
        );
        hb_stats(py, &result)
    }

    /// Allocating batch solve returning `{"solutions", ...stats}`.
    fn solve_batch(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let (values, result) = py
            .detach(|| self.plan.solve_batch(&corners, n_corners))
            .map_err(map_error)?;
        let stats = hb_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("solutions", f64_array(py, &values)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Warm-started 1-D RF sweep into `out` (`n_cases * solution_len`);
    /// returns a statistics dict with the per-corner Newton arrays.
    fn solve_sweep_into(
        &self,
        py: Python<'_>,
        param_index: usize,
        sweep_values: &Bound<'_, PyAny>,
        base_params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let sweep = input_f64s(sweep_values)?;
        let base = input_f64s(base_params)?;
        let out = output_f64_flat_mut(out, sweep.len() * self.plan.solution_len())?;
        check_adjoint_aliasing(&[out], &[sweep.as_ref(), base.as_ref()])?;
        // The zero-copy Rust entry point drops the per-corner status arrays;
        // the Python floor keeps them, so go through the `_with_status` variant
        // (same solve, same order of writes into `out`).
        let n_cases = sweep.len();
        let mut iterations = vec![0usize; n_cases];
        let mut residuals = vec![f64::INFINITY; n_cases];
        let mut converged = vec![false; n_cases];
        let result = py
            .detach(|| {
                self.plan.solve_sweep_into_with_status(
                    param_index,
                    &sweep,
                    &base,
                    out,
                    &mut iterations,
                    &mut residuals,
                    &mut converged,
                )
            })
            .map_err(map_error)?;
        hb_stats(py, &result)
    }

    /// Allocating warm-started RF sweep returning `{"solutions", ...stats}`.
    fn solve_sweep(
        &self,
        py: Python<'_>,
        param_index: usize,
        sweep_values: &Bound<'_, PyAny>,
        base_params: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let sweep = input_f64s(sweep_values)?;
        let base = input_f64s(base_params)?;
        let (values, result) = py
            .detach(|| self.plan.solve_sweep(param_index, &sweep, &base))
            .map_err(map_error)?;
        let stats = hb_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("solutions", f64_array(py, &values)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Exact frequency-domain adjoint VJP into caller-owned NumPy buffers
    /// (zero-copy).
    ///
    /// `probes` lists MNA unknowns, `d_loss` is
    /// `n_corners * (n_probes * spectrum_len)` cotangents in the packed
    /// `[c_0, c_1, s_1, ..., c_H, s_H]` order, `out_probes` receives the probe
    /// spectra and `out_param_grads` the gradients
    /// (`n_corners * num_params`). All buffers pass full aliasing/shape
    /// checks; a corner that did not converge gets NaN rows.
    fn solve_batch_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
        d_loss: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let dloss = input_f64s(d_loss)?;
        let probes = read_usize_indices(probes)?;
        let n_params = self.plan.param_count();
        let n_probek = probes.len() * self.plan.spectrum_len();
        let n_corners = hb_infer_corners(&corners, n_params, dloss.len(), n_probek)?;
        if dloss.len() < n_corners * n_probek {
            return Err(value(format!(
                "d_loss needs {} values, got {}",
                n_corners * n_probek,
                dloss.len()
            )));
        }
        let mut probes_out = output_f64_flat_mut(out_probes, n_corners * n_probek)?;
        let mut grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        check_adjoint_aliasing(&[&probes_out, &grads], &[corners.as_ref(), dloss.as_ref()])?;
        let result = py
            .detach(|| {
                self.plan.solve_batch_vjp_into(
                    &corners,
                    &probes,
                    &dloss,
                    &mut probes_out,
                    &mut grads,
                )
            })
            .map_err(map_error)?;
        hb_stats(py, &result)
    }

    /// Allocating adjoint VJP returning
    /// `{"probes", "param_grads", ...stats}`.
    fn solve_batch_vjp(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
        d_loss: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let dloss = input_f64s(d_loss)?;
        let probes = read_usize_indices(probes)?;
        let (probes_out, grads, result) = py
            .detach(|| self.plan.solve_batch_vjp(&corners, &probes, &dloss))
            .map_err(map_error)?;
        let stats = hb_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("param_grads", f64_array(py, &grads)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Exact full probe Jacobian `dX_probe / dp` into caller-owned NumPy
    /// buffers (zero-copy). `out_probes` is
    /// `n_corners * n_probes * spectrum_len`; `out_sensitivities` is
    /// `[corner][probe * spectrum_len][param]`.
    fn solve_batch_sensitivities_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_sensitivities: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let probes = read_usize_indices(probes)?;
        let n_params = self.plan.param_count();
        let n_probek = probes.len() * self.plan.spectrum_len();
        let n_corners =
            hb_infer_corners(&corners, n_params, output_f64_len(out_probes)?, n_probek)?;
        let mut probes_out = output_f64_flat_mut(out_probes, n_corners * n_probek)?;
        let mut sens = output_f64_flat_mut(out_sensitivities, n_corners * n_probek * n_params)?;
        check_adjoint_aliasing(&[&probes_out, &sens], &[corners.as_ref()])?;
        let result = py
            .detach(|| {
                self.plan.solve_batch_sensitivities_into(
                    &corners,
                    &probes,
                    &mut probes_out,
                    &mut sens,
                )
            })
            .map_err(map_error)?;
        hb_stats(py, &result)
    }

    /// Allocating full probe Jacobian returning
    /// `{"probes", "sensitivities", ...stats}`.
    fn solve_batch_sensitivities(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let probes = read_usize_indices(probes)?;
        let (probes_out, sens, result) = py
            .detach(|| self.plan.solve_batch_sensitivities(&corners, &probes))
            .map_err(map_error)?;
        let stats = hb_stats(py, &result)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("sensitivities", f64_array(py, &sens)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    /// Magnitude and phase (radians) of `harmonic` of MNA unknown `probe`.
    fn harmonic_mag_phase(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        harmonic: usize,
    ) -> PyResult<(f64, f64)> {
        let spectrum = input_f64s(spectrum)?;
        hb_check_spectrum(&self.plan, &spectrum, probe, harmonic)?;
        Ok(self.plan.harmonic_mag_phase(&spectrum, probe, harmonic))
    }

    /// Harmonic magnitude in dBm across `r_load` ohms.
    #[pyo3(signature = (spectrum, probe, harmonic, r_load=50.0))]
    fn harmonic_dbm(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        harmonic: usize,
        r_load: f64,
    ) -> PyResult<f64> {
        let spectrum = input_f64s(spectrum)?;
        hb_check_spectrum(&self.plan, &spectrum, probe, harmonic)?;
        Ok(self.plan.harmonic_dbm(&spectrum, probe, harmonic, r_load))
    }

    /// Total harmonic distortion of MNA unknown `probe` (NaN without a
    /// fundamental).
    fn thd(&self, spectrum: &Bound<'_, PyAny>, probe: usize) -> PyResult<f64> {
        let spectrum = input_f64s(spectrum)?;
        hb_check_spectrum(&self.plan, &spectrum, probe, self.plan.num_harmonics())?;
        Ok(self.plan.thd(&spectrum, probe))
    }

    /// Reconstructs one period of `probe` into `out` (`num_samples` values).
    fn reconstruct_waveform_into(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let spectrum = input_f64s(spectrum)?;
        hb_check_spectrum(&self.plan, &spectrum, probe, 0)?;
        let out = output_f64_flat_mut(out, self.plan.num_samples())?;
        check_adjoint_aliasing(&[out], &[spectrum.as_ref()])?;
        self.plan.reconstruct_waveform_into(&spectrum, probe, out);
        Ok(())
    }

    /// Allocating [`HarmonicBalancePlan::reconstruct_waveform_into`].
    fn reconstruct_waveform(
        &self,
        py: Python<'_>,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
    ) -> PyResult<Py<PyAny>> {
        let spectrum = input_f64s(spectrum)?;
        hb_check_spectrum(&self.plan, &spectrum, probe, 0)?;
        let mut out = vec![0.0f64; self.plan.num_samples()];
        self.plan
            .reconstruct_waveform_into(&spectrum, probe, &mut out);
        f64_array(py, &out)
    }

    /// Writes the Harmonic Balance residual `R(X; p)` of one spectrum into
    /// `out` (`solution_len` values).
    fn residual_into(
        &self,
        py: Python<'_>,
        spectrum: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let spectrum = input_f64s(spectrum)?;
        let params = input_f64s(params)?;
        let out = output_f64_flat_mut(out, self.plan.solution_len())?;
        check_adjoint_aliasing(&[out], &[spectrum.as_ref(), params.as_ref()])?;
        py.detach(|| self.plan.residual_into(&spectrum, &params, out))
            .map_err(map_error)
    }

    /// `||R(X; p)||_inf` of one spectrum.
    fn residual_inf_norm(
        &self,
        py: Python<'_>,
        spectrum: &Bound<'_, PyAny>,
        params: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let spectrum = input_f64s(spectrum)?;
        let params = input_f64s(params)?;
        py.detach(|| self.plan.residual_inf_norm(&spectrum, &params))
            .map_err(map_error)
    }
}

/// Compiled Harmonic Balance Periodic AC (HB-PAC) plan + coupled HB→PAC adjoint.
pub(crate) fn parse_two_tone_truncation(
    truncation: &str,
    order: usize,
    h1: Option<usize>,
    h2: Option<usize>,
) -> PyResult<TwoToneTruncation> {
    match truncation.to_ascii_lowercase().as_str() {
        "diamond" => Ok(TwoToneTruncation::Diamond { order }),
        "box" => Ok(TwoToneTruncation::Box {
            h1: h1.unwrap_or(order),
            h2: h2.unwrap_or(order),
        }),
        other => Err(value(format!(
            "truncation must be 'diamond' or 'box', got {other}"
        ))),
    }
}

fn net_elem_value(
    ctx: &Arc<CtxState>,
    net: &mut NonlinearNetlist,
    obj: &Bound<'_, PyAny>,
) -> PyResult<zym_circuit::ElemValue> {
    if let Ok(name) = obj.extract::<String>() {
        if !is_param_identifier(&name) {
            return Err(value_err(format!(
                "'{name}' is not a parameter name. Pass a zym.Expr, number, or identifier."
            )));
        }
        let sym = net.param(&name);
        return Ok(zym_circuit::ElemValue::Sym(sym));
    }
    if let Ok(expr) = obj.extract::<PyRef<'_, PyExpr>>() {
        let src = expr.state().read()?;
        if let Ok(symbol) = crate::expr::expr_symbol(&src, expr.id()) {
            let name = src.symbols.name(symbol).to_string();
            drop(src);
            let sym = net.param(&name);
            return Ok(zym_circuit::ElemValue::Sym(sym));
        }
        let id = net
            .arena()
            .copy_expr_from(&src, expr.id(), RegionKind::Base)
            .ok_or_else(|| value("expression could not be copied into the netlist"))?;
        return Ok(zym_circuit::ElemValue::Expr(id));
    }
    match coerce_value(ctx, obj)? {
        zym_circuit::ElemValue::Expr(id) => {
            let src = ctx.read()?;
            if let Ok(symbol) = crate::expr::expr_symbol(&src, id) {
                let name = src.symbols.name(symbol).to_string();
                drop(src);
                let sym = net.param(&name);
                return Ok(zym_circuit::ElemValue::Sym(sym));
            }
            let copied = net
                .arena()
                .copy_expr_from(&src, id, RegionKind::Base)
                .ok_or_else(|| value("expression could not be copied into the netlist"))?;
            Ok(zym_circuit::ElemValue::Expr(copied))
        }
        other => Ok(other),
    }
}

pub(crate) fn parse_two_tone_sources_net(
    ctx: &Arc<CtxState>,
    net: &mut NonlinearNetlist,
    obj: &Bound<'_, PyAny>,
) -> PyResult<Vec<TwoToneSource>> {
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        let item = item?;
        let seq: Vec<Bound<'_, PyAny>> = item.try_iter()?.collect::<PyResult<Vec<_>>>()?;
        if seq.len() != 4 && seq.len() != 5 {
            return Err(value(
                "each tone_sources item must be (source_idx, k1, k2, cos_amp[, sin_amp])",
            ));
        }
        let source_idx = seq[0].extract::<usize>()?;
        let k1 = seq[1].extract::<isize>()?;
        let k2 = seq[2].extract::<isize>()?;
        let cos_amp = net_elem_value(ctx, net, &seq[3])?;
        let sin_amp = if seq.len() == 5 {
            net_elem_value(ctx, net, &seq[4])?
        } else {
            zym_circuit::ElemValue::Numeric(0.0)
        };
        out.push(TwoToneSource::new(source_idx, k1, k2, cos_amp, sin_amp));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn two_tone_hb_config(
    f1: f64,
    f2: f64,
    truncation: TwoToneTruncation,
    tone_sources: Vec<TwoToneSource>,
    n_samples_1: Option<usize>,
    n_samples_2: Option<usize>,
    max_iters: usize,
    abs_tol_v: f64,
    rel_tol_v: f64,
    abs_tol_i: f64,
    max_step_v: f64,
    gmin: f64,
    dc_warm_start: bool,
    enable_continuation: bool,
    gmres_restart: usize,
    gmres_tol: f64,
    gmres_max_iters: usize,
    mode: &str,
) -> PyResult<TwoToneHbConfig> {
    if !f1.is_finite() || f1 <= 0.0 || !f2.is_finite() || f2 <= 0.0 {
        return Err(value(format!(
            "f1 and f2 must be finite and positive, got ({f1}, {f2})"
        )));
    }
    Ok(TwoToneHbConfig {
        f1,
        f2,
        truncation,
        tone_sources,
        n_samples_1,
        n_samples_2,
        max_iters,
        abs_tol_v,
        rel_tol_v,
        abs_tol_i,
        max_step_v,
        gmin,
        dc_warm_start,
        enable_continuation,
        gmres_restart,
        gmres_tol,
        gmres_max_iters,
        simd: dc_mode(mode)?,
    })
}

fn two_tone_stats(py: Python<'_>, result: &TwoToneBatchResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("cases", result.cases)?;
    d.set_item("converged", result.converged)?;
    d.set_item("failed", result.failed)?;
    d.set_item("fallback_cases", result.fallback_cases)?;
    d.set_item("blocks", result.blocks)?;
    d.set_item("max_residual", result.max_residual)?;
    d.set_item("avg_iterations", result.avg_iterations)?;
    d.set_item(
        "iterations",
        f64_array(
            py,
            &result
                .iterations
                .iter()
                .map(|&i| i as f64)
                .collect::<Vec<_>>(),
        )?,
    )?;
    d.set_item("residuals", f64_array(py, &result.residuals)?)?;
    d.set_item(
        "converged_mask",
        PyList::new(py, result.converged_mask.iter().map(|&b| b))?,
    )?;
    Ok(d.into_any().unbind())
}

fn imd3_dict(py: Python<'_>, report: Imd3Report) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("p_fund1_dbm", report.p_fund1_dbm)?;
    d.set_item("p_fund2_dbm", report.p_fund2_dbm)?;
    d.set_item("p_im3_low_dbm", report.p_im3_low_dbm)?;
    d.set_item("p_im3_high_dbm", report.p_im3_high_dbm)?;
    d.set_item("im3_dbc", report.im3_dbc)?;
    d.set_item("oip3_dbm", report.oip3_dbm)?;
    d.set_item("iip3_dbm", report.iip3_dbm)?;
    Ok(d.into_any().unbind())
}

/// Compiled Two-Tone Harmonic Balance plan (`Diamond` / `Box`, matrix-free GMRES,
/// and exact $O(1)$ adjoints).
#[pyclass(name = "TwoToneHbPlan", module = "zym")]
pub struct PyTwoToneHbPlan {
    pub(crate) plan: TwoToneHbPlan,
}

#[pymethods]
impl PyTwoToneHbPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[getter]
    fn num_tones(&self) -> usize {
        self.plan.num_tones()
    }

    #[getter]
    fn sample_shape(&self) -> (usize, usize) {
        self.plan.sample_shape()
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.plan.num_samples()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn tone_pairs(&self) -> Vec<(isize, isize)> {
        self.plan.tone_pairs().to_vec()
    }

    #[getter]
    fn lanes(&self) -> usize {
        self.plan.lanes()
    }

    fn tone_slot(&self, k1: isize, k2: isize) -> Option<(usize, Option<usize>, f64)> {
        self.plan
            .tone_slot(k1, k2)
            .map(|s| (s.cos_idx, s.sin_idx, s.sin_sign))
    }

    #[pyo3(signature = (params=None))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let p = match params {
            Some(obj) if !obj.is_none() => input_f64s(obj)?,
            _ => std::borrow::Cow::Owned(Vec::new()),
        };
        let spec = py
            .detach(|| self.plan.solve_single(&p))
            .map_err(map_error)?;
        f64_array(py, &spec)
    }

    fn solve_single_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = input_f64s(params)?;
        let out_slice = output_f64_flat_mut(out, self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out_slice], &[p.as_ref()])?;
        let res = py
            .detach(|| self.plan.solve_single_into(&p, out_slice))
            .map_err(map_error)?;
        two_tone_stats(py, &res)
    }

    fn solve_batch_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let out_slice = output_f64_flat_mut(out, n_corners * self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out_slice], &[corners.as_ref()])?;
        let mut iterations = vec![0usize; n_corners];
        let mut residuals = vec![f64::INFINITY; n_corners];
        let mut converged = vec![false; n_corners];
        let res = py
            .detach(|| {
                self.plan.solve_batch_into_with_status(
                    &corners,
                    n_corners,
                    out_slice,
                    &mut iterations,
                    &mut residuals,
                    &mut converged,
                )
            })
            .map_err(map_error)?;
        two_tone_stats(py, &res)
    }

    fn solve_batch(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let (values, res) = py
            .detach(|| self.plan.solve_batch(&corners, n_corners))
            .map_err(map_error)?;
        let stats = two_tone_stats(py, &res)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("solutions", f64_array(py, &values)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    fn solve_sweep_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let out_slice = output_f64_flat_mut(out, n_corners * self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out_slice], &[corners.as_ref()])?;
        let res = py
            .detach(|| self.plan.solve_sweep_into(&corners, n_corners, out_slice))
            .map_err(map_error)?;
        two_tone_stats(py, &res)
    }

    fn solve_param_sweep_into(
        &self,
        py: Python<'_>,
        param_index: usize,
        sweep_values: &Bound<'_, PyAny>,
        base_params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let sweep = input_f64s(sweep_values)?;
        let base = input_f64s(base_params)?;
        let out_slice = output_f64_flat_mut(out, sweep.len() * self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out_slice], &[sweep.as_ref(), base.as_ref()])?;
        let res = py
            .detach(|| {
                self.plan
                    .solve_param_sweep_into(param_index, &sweep, &base, out_slice)
            })
            .map_err(map_error)?;
        two_tone_stats(py, &res)
    }

    fn solve_batch_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
        d_loss: &Bound<'_, PyAny>,
        out_probes: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let dloss = input_f64s(d_loss)?;
        let probes = read_usize_indices(probes)?;
        let n_params = self.plan.param_count();
        let n_probek = probes.len() * self.plan.spectrum_len();
        let n_corners = hb_infer_corners(&corners, n_params, dloss.len(), n_probek)?;
        let probes_out = output_f64_flat_mut(out_probes, n_corners * n_probek)?;
        let grads_out = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        check_adjoint_aliasing(
            &[probes_out, grads_out],
            &[corners.as_ref(), dloss.as_ref()],
        )?;
        let res = py
            .detach(|| {
                self.plan
                    .solve_batch_vjp_into(&corners, &probes, &dloss, probes_out, grads_out)
            })
            .map_err(map_error)?;
        two_tone_stats(py, &res)
    }

    fn solve_batch_vjp(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        probes: &Bound<'_, PyAny>,
        d_loss: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64s(corners)?;
        let dloss = input_f64s(d_loss)?;
        let probes = read_usize_indices(probes)?;
        let (probes_out, grads, res) = py
            .detach(|| self.plan.solve_batch_vjp(&corners, &probes, &dloss))
            .map_err(map_error)?;
        let stats = two_tone_stats(py, &res)?;
        let dict = stats.bind(py).cast::<PyDict>()?;
        dict.set_item("probes", f64_array(py, &probes_out)?)?;
        dict.set_item("param_grads", f64_array(py, &grads)?)?;
        Ok(dict.clone().into_any().unbind())
    }

    fn solve_vjp_from_spectrum_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        solutions: &Bound<'_, PyAny>,
        d_loss_full: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let corners = input_f64s(corners)?;
        let sols = input_f64s(solutions)?;
        let dloss = input_f64s(d_loss_full)?;
        let grads = output_f64_flat_mut(out_param_grads, n_corners * self.plan.param_count())?;
        check_adjoint_aliasing(&[grads], &[corners.as_ref(), sols.as_ref(), dloss.as_ref()])?;
        py.detach(|| {
            self.plan
                .solve_vjp_from_spectrum_into(&corners, n_corners, &sols, &dloss, grads)
        })
        .map_err(map_error)
    }

    fn tone_mag_phase(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        k1: isize,
        k2: isize,
    ) -> PyResult<(f64, f64)> {
        let spec = input_f64s(spectrum)?;
        self.plan
            .tone_mag_phase(&spec, probe, k1, k2)
            .map_err(map_error)
    }

    #[pyo3(signature = (spectrum, probe, k1, k2, r_load=50.0))]
    fn tone_power_dbm(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        k1: isize,
        k2: isize,
        r_load: f64,
    ) -> PyResult<f64> {
        let spec = input_f64s(spectrum)?;
        self.plan
            .tone_power_dbm(&spec, probe, k1, k2, r_load)
            .map_err(map_error)
    }

    #[pyo3(signature = (spectrum, probe, r_load=50.0, pin_dbm=0.0))]
    fn imd3_metrics(
        &self,
        py: Python<'_>,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        r_load: f64,
        pin_dbm: f64,
    ) -> PyResult<Py<PyAny>> {
        let spec = input_f64s(spectrum)?;
        let rep = self
            .plan
            .imd3_metrics(&spec, probe, r_load, pin_dbm)
            .map_err(map_error)?;
        imd3_dict(py, rep)
    }

    fn imd3_cotangent_into(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        out_cotangent: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let spec = input_f64s(spectrum)?;
        let out = output_f64_flat_mut(out_cotangent, self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out], &[spec.as_ref()])?;
        self.plan
            .imd3_cotangent_into(&spec, probe, out)
            .map_err(map_error)
    }

    fn oip3_cotangent_into(
        &self,
        spectrum: &Bound<'_, PyAny>,
        probe: usize,
        out_cotangent: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let spec = input_f64s(spectrum)?;
        let out = output_f64_flat_mut(out_cotangent, self.plan.total_unknowns())?;
        check_adjoint_aliasing(&[out], &[spec.as_ref()])?;
        self.plan
            .oip3_cotangent_into(&spec, probe, out)
            .map_err(map_error)
    }
}

fn shooting_linear_solver(name: &str) -> PyResult<ShootingLinearSolver> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(ShootingLinearSolver::Auto),
        "direct" | "direct_monodromy" | "monodromy" => Ok(ShootingLinearSolver::DirectMonodromy),
        "gmres" | "matrix_free" => Ok(ShootingLinearSolver::Gmres),
        _ => Err(value(format!(
            "shooting linear_solver must be 'auto', 'direct_monodromy', or 'gmres', got {name}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shooting_pss_config(
    period: f64,
    steps_per_period: usize,
    min_edge_steps: usize,
    extra_breakpoints: Option<Vec<f64>>,
    method: &str,
    rannacher_steps: usize,
    pre_shoot_cycles: usize,
    max_shooting_iters: usize,
    abs_tol_v: f64,
    rel_tol_v: f64,
    step_max_newton_iters: usize,
    step_abs_tol_i: f64,
    gmin: f64,
    dc_warm_start: bool,
    linear_solver: &str,
    gmres_restart: usize,
    gmres_tol: f64,
    gmres_max_iters: usize,
    mode: &str,
) -> PyResult<ShootingPssConfig> {
    Ok(ShootingPssConfig {
        period,
        steps_per_period,
        min_edge_steps,
        extra_breakpoints: extra_breakpoints.unwrap_or_default(),
        method: transient_method(method)?,
        rannacher_steps,
        pre_shoot_cycles,
        max_shooting_iters,
        abs_tol_v,
        rel_tol_v,
        step_max_newton_iters,
        step_abs_tol_i,
        gmin,
        linear_solver: shooting_linear_solver(linear_solver)?,
        gmres_restart,
        gmres_tol,
        gmres_max_iters,
        dc_warm_start,
        simd: dc_mode(mode)?,
    })
}

fn shooting_result_dict(py: Python<'_>, res: &ShootingPssResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("converged", res.converged)?;
    d.set_item("shooting_iters", res.shooting_iters)?;
    d.set_item("residual_inf", res.residual_inf)?;
    d.set_item("gmres_iters", res.gmres_iters)?;
    d.set_item("floquet_spectral_radius", res.floquet_spectral_radius)?;
    Ok(d.into_any().unbind())
}

fn shooting_batch_dict(py: Python<'_>, res: &ShootingBatchResult) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("corners", res.corners)?;
    d.set_item("converged", res.converged)?;
    d.set_item("failed", res.failed)?;
    d.set_item("max_residual_inf", res.max_residual_inf)?;
    d.set_item("total_shooting_iters", res.total_shooting_iters)?;
    Ok(d.into_any().unbind())
}

fn shooting_power_metrics_dict(py: Python<'_>, m: ShootingPowerMetrics) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("mean", m.mean)?;
    d.set_item("rms", m.rms)?;
    d.set_item("min", m.min)?;
    d.set_item("max", m.max)?;
    d.set_item("ripple_pp", m.ripple_pp)?;
    Ok(d.into_any().unbind())
}

/// Compiled Breakpoint-Aligned Shooting Periodic Steady State (`ShootingPssPlan`) solver
/// with Floquet stability multipliers and exact `O(1)` discrete periodic adjoints.
#[pyclass(name = "ShootingPssPlan", module = "zym")]
pub struct PyShootingPssPlan {
    pub(crate) plan: ShootingPssPlan,
}

#[pymethods]
impl PyShootingPssPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn num_steps(&self) -> usize {
        self.plan.num_steps()
    }

    #[getter]
    fn num_points(&self) -> usize {
        self.plan.num_points()
    }

    #[getter]
    fn traj_len(&self) -> usize {
        self.plan.traj_len()
    }

    #[getter]
    fn period(&self) -> f64 {
        self.plan.period()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.num_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn is_matrix_free(&self) -> bool {
        self.plan.is_matrix_free()
    }

    fn time_grid<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        f64_array(py, self.plan.time_grid())
    }

    fn breakpoints<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        f64_array(py, self.plan.breakpoints())
    }

    fn quad_weights<'py>(&self, py: Python<'py>) -> PyResult<Py<PyAny>> {
        f64_array(py, self.plan.quad_weights())
    }

    #[pyo3(signature = (params=None))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let checked;
        let zeros;
        let p: &[f64] = match params {
            Some(obj) => {
                checked = input_f64s(obj)?;
                &checked
            }
            None => {
                zeros = vec![0.0; self.plan.num_params()];
                &zeros
            }
        };
        let (traj, res) = py.detach(|| self.plan.solve_single(p)).map_err(map_error)?;
        let out = shooting_result_dict(py, &res)?;
        let dict = out.bind(py).cast::<PyDict>()?;
        dict.set_item("traj", f64_array(py, &traj)?)?;
        Ok(out)
    }

    fn solve_single_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let p = input_f64s(params)?;
        let out_slice = output_f64_flat_mut(out, self.plan.traj_len())?;
        check_adjoint_aliasing(&[out_slice], &[p.as_ref()])?;
        let res = py
            .detach(|| self.plan.solve_single_into(&p, out_slice))
            .map_err(map_error)?;
        shooting_result_dict(py, &res)
    }

    fn solve_batch_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners_buf = input_f64s(corners)?;
        let out_slice = output_f64_flat_mut(out, n_corners * self.plan.traj_len())?;
        check_adjoint_aliasing(&[out_slice], &[corners_buf.as_ref()])?;
        let res = py
            .detach(|| {
                self.plan
                    .solve_batch_into(&corners_buf, n_corners, out_slice)
            })
            .map_err(map_error)?;
        shooting_batch_dict(py, &res)
    }

    fn solve_sweep_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners_buf = input_f64s(corners)?;
        let out_slice = output_f64_flat_mut(out, n_corners * self.plan.traj_len())?;
        check_adjoint_aliasing(&[out_slice], &[corners_buf.as_ref()])?;
        let res = py
            .detach(|| {
                self.plan
                    .solve_sweep_into(&corners_buf, n_corners, out_slice)
            })
            .map_err(map_error)?;
        shooting_batch_dict(py, &res)
    }

    fn solve_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        d_loss_traj: &Bound<'_, PyAny>,
        out_trajs: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let corners_buf = input_f64s(corners)?;
        let d_loss = input_f64s(d_loss_traj)?;
        let trajs_out = output_f64_flat_mut(out_trajs, n_corners * self.plan.traj_len())?;
        let grads_out = output_f64_flat_mut(out_param_grads, n_corners * self.plan.num_params())?;
        check_adjoint_aliasing(
            &[trajs_out, grads_out],
            &[corners_buf.as_ref(), d_loss.as_ref()],
        )?;
        let res = py
            .detach(|| {
                self.plan
                    .solve_vjp_into(&corners_buf, n_corners, &d_loss, trajs_out, grads_out)
            })
            .map_err(map_error)?;
        shooting_batch_dict(py, &res)
    }

    fn solve_vjp_from_traj_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        trajs: &Bound<'_, PyAny>,
        d_loss_traj: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let corners_buf = input_f64s(corners)?;
        let trajs_buf = input_f64s(trajs)?;
        let d_loss = input_f64s(d_loss_traj)?;
        let grads_out = output_f64_flat_mut(out_param_grads, n_corners * self.plan.num_params())?;
        check_adjoint_aliasing(
            &[grads_out],
            &[corners_buf.as_ref(), trajs_buf.as_ref(), d_loss.as_ref()],
        )?;
        py.detach(|| {
            self.plan.solve_vjp_from_traj_into(
                &corners_buf,
                n_corners,
                &trajs_buf,
                &d_loss,
                grads_out,
            )
        })
        .map_err(map_error)
    }

    fn floquet_multipliers(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
    ) -> PyResult<Vec<(f64, f64)>> {
        let p = input_f64s(params)?;
        let x = input_f64s(x0)?;
        py.detach(|| self.plan.floquet_multipliers(&p, &x))
            .map_err(map_error)
    }

    fn floquet_spectral_radius(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        x0: &Bound<'_, PyAny>,
    ) -> PyResult<f64> {
        let eigs = self.floquet_multipliers(py, params, x0)?;
        Ok(eigs
            .iter()
            .map(|(re, im)| re.hypot(*im))
            .fold(0.0_f64, f64::max))
    }

    fn period_mean(&self, traj: &Bound<'_, PyAny>, probe: usize) -> PyResult<f64> {
        let t = input_f64s(traj)?;
        self.plan.period_mean(&t, probe).map_err(map_error)
    }

    fn period_rms(&self, traj: &Bound<'_, PyAny>, probe: usize) -> PyResult<f64> {
        let t = input_f64s(traj)?;
        self.plan.period_rms(&t, probe).map_err(map_error)
    }

    fn period_ripple_pp(&self, traj: &Bound<'_, PyAny>, probe: usize) -> PyResult<f64> {
        let t = input_f64s(traj)?;
        self.plan.period_ripple_pp(&t, probe).map_err(map_error)
    }

    #[pyo3(signature = (traj, probe, beta=50.0))]
    fn smooth_ripple_pp(&self, traj: &Bound<'_, PyAny>, probe: usize, beta: f64) -> PyResult<f64> {
        let t = input_f64s(traj)?;
        self.plan
            .smooth_ripple_pp(&t, probe, beta)
            .map_err(map_error)
    }

    fn period_metrics(
        &self,
        py: Python<'_>,
        traj: &Bound<'_, PyAny>,
        probe: usize,
    ) -> PyResult<Py<PyAny>> {
        let t = input_f64s(traj)?;
        let m = self.plan.period_metrics(&t, probe).map_err(map_error)?;
        shooting_power_metrics_dict(py, m)
    }

    fn period_mean_cotangent_into(
        &self,
        probe: usize,
        out_cotangent: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let out = output_f64_flat_mut(out_cotangent, self.plan.traj_len())?;
        self.plan
            .period_mean_cotangent_into(probe, out)
            .map_err(map_error)
    }

    fn period_rms_cotangent_into(
        &self,
        traj: &Bound<'_, PyAny>,
        probe: usize,
        out_cotangent: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let t = input_f64s(traj)?;
        let out = output_f64_flat_mut(out_cotangent, self.plan.traj_len())?;
        check_adjoint_aliasing(&[out], &[t.as_ref()])?;
        self.plan
            .period_rms_cotangent_into(&t, probe, out)
            .map_err(map_error)
    }

    #[pyo3(signature = (traj, probe, out_cotangent, beta=50.0))]
    fn smooth_ripple_cotangent_into(
        &self,
        traj: &Bound<'_, PyAny>,
        probe: usize,
        out_cotangent: &Bound<'_, PyAny>,
        beta: f64,
    ) -> PyResult<()> {
        let t = input_f64s(traj)?;
        let out = output_f64_flat_mut(out_cotangent, self.plan.traj_len())?;
        check_adjoint_aliasing(&[out], &[t.as_ref()])?;
        self.plan
            .smooth_ripple_cotangent_into(&t, probe, beta, out)
            .map_err(map_error)
    }
}

/// Compiled Harmonic Balance Periodic AC (HB-PAC) plan + coupled HB→PAC adjoint.
fn check_disjoint_slices(a: &[f64], b: &[f64]) -> PyResult<()> {
    buffer_check::check_disjoint(&[f64_byte_range(a)], &[f64_byte_range(b)]).map_err(value)
}

#[pyclass(name = "HbPacPlan", module = "zym")]
pub struct PyHbPacPlan {
    pub(crate) plan: HbPacPlan,
}

#[pymethods]
impl PyHbPacPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn harmonics(&self) -> usize {
        self.plan.num_harmonics()
    }

    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn num_probes(&self) -> usize {
        self.plan.probe_count()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_names().len()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    /// Zero-copy HB-PAC sweep into caller buffers `(out_re, out_im)`.
    #[pyo3(signature = (params, freqs_hz, out_re, out_im, input_sideband=None))]
    fn solve_pac_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
        input_sideband: Option<isize>,
    ) -> PyResult<()> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let needed = freqs.len() * self.plan.probe_count() * self.plan.spectrum_len();
        let out_re = output_f64_flat_mut(out_re, needed)?;
        let out_im = output_f64_flat_mut(out_im, needed)?;
        check_disjoint_slices(out_re, out_im)?;
        check_adjoint_aliasing(&[out_re, out_im], &[params.as_ref(), freqs.as_ref()])?;
        py.detach(|| match input_sideband {
            Some(sb) => self
                .plan
                .solve_pac_with_sideband_into(&params, &freqs, sb, out_re, out_im),
            None => self.plan.solve_pac_into(&params, &freqs, out_re, out_im),
        })
        .map_err(map_error)
    }

    /// Allocating convenience HB-PAC sweep returning `(re, im)` NumPy arrays.
    #[pyo3(signature = (params, freqs_hz, input_sideband=None))]
    fn solve_pac(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        input_sideband: Option<isize>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let needed = freqs.len() * self.plan.probe_count() * self.plan.spectrum_len();
        let mut re = vec![0.0; needed];
        let mut im = vec![0.0; needed];
        py.detach(|| match input_sideband {
            Some(sb) => self
                .plan
                .solve_pac_with_sideband_into(&params, &freqs, sb, &mut re, &mut im),
            None => self.plan.solve_pac_into(&params, &freqs, &mut re, &mut im),
        })
        .map_err(map_error)?;
        Ok((f64_array(py, &re)?, f64_array(py, &im)?))
    }

    /// Reciprocal Periodic Transfer Function (PXF) from all unknowns/sidebands into `out_re, out_im`.
    #[pyo3(signature = (params, freqs_hz, probe_idx, out_sideband, out_re, out_im))]
    fn solve_pac_pxf_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        probe_idx: usize,
        out_sideband: isize,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let needed = freqs.len() * self.plan.unknowns() * self.plan.spectrum_len();
        let out_re = output_f64_flat_mut(out_re, needed)?;
        let out_im = output_f64_flat_mut(out_im, needed)?;
        check_disjoint_slices(out_re, out_im)?;
        check_adjoint_aliasing(&[out_re, out_im], &[params.as_ref(), freqs.as_ref()])?;
        py.detach(|| {
            self.plan
                .solve_pac_pxf_into(&params, &freqs, probe_idx, out_sideband, out_re, out_im)
        })
        .map_err(map_error)
    }

    /// Exact coupled HB → HB-PAC total-derivative VJP into `(out_re, out_im, out_grads)`.
    #[pyo3(signature = (params, freqs_hz, cot_re, cot_im, out_re, out_im, out_grads, input_sideband=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_pac_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        cot_re: &Bound<'_, PyAny>,
        cot_im: &Bound<'_, PyAny>,
        out_re: &Bound<'_, PyAny>,
        out_im: &Bound<'_, PyAny>,
        out_grads: &Bound<'_, PyAny>,
        input_sideband: Option<isize>,
    ) -> PyResult<()> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let cot_re = input_f64s(cot_re)?;
        let cot_im = input_f64s(cot_im)?;
        let needed = freqs.len() * self.plan.probe_count() * self.plan.spectrum_len();
        let n_params = self.plan.param_names().len();
        let out_re = output_f64_flat_mut(out_re, needed)?;
        let out_im = output_f64_flat_mut(out_im, needed)?;
        let out_grads = output_f64_flat_mut(out_grads, n_params)?;
        check_disjoint_slices(out_re, out_im)?;
        check_disjoint_slices(out_re, out_grads)?;
        check_disjoint_slices(out_im, out_grads)?;
        check_adjoint_aliasing(
            &[out_re, out_im, out_grads],
            &[
                params.as_ref(),
                freqs.as_ref(),
                cot_re.as_ref(),
                cot_im.as_ref(),
            ],
        )?;
        py.detach(|| match input_sideband {
            Some(sb) => self.plan.solve_pac_vjp_with_sideband_into(
                &params, &freqs, sb, &cot_re, &cot_im, out_re, out_im, out_grads,
            ),
            None => self
                .plan
                .solve_pac_vjp_into(&params, &freqs, &cot_re, &cot_im, out_re, out_im, out_grads),
        })
        .map_err(map_error)
    }
}

/// Extracts complex sideband `(re, im)` for `(freq_idx, probe_idx, sideband)` from HB-PAC outputs.
#[pyfunction]
pub fn conversion_gain(
    re: &Bound<'_, PyAny>,
    im: &Bound<'_, PyAny>,
    n_probes: usize,
    harmonics: usize,
    freq_idx: usize,
    probe_idx: usize,
    sideband: isize,
) -> PyResult<(f64, f64)> {
    let re = input_f64s(re)?;
    let im = input_f64s(im)?;
    let [c_re, c_im] =
        zym_circuit::conversion_gain(&re, &im, n_probes, harmonics, freq_idx, probe_idx, sideband);
    Ok((c_re, c_im))
}

fn auto_summary_dict(py: Python<'_>, s: &AutonomousHbSummary) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("f_osc_hz", s.f_osc_hz)?;
    d.set_item("omega0", s.omega0)?;
    d.set_item("phase_unknown", s.phase_unknown)?;
    d.set_item("iterations", s.iterations)?;
    d.set_item("residual_inf", s.residual_inf)?;
    d.set_item("converged", s.converged)?;
    Ok(d.into())
}

/// Compiled Autonomous Oscillator Periodic Steady-State (PSS) plan + exact frequency/amplitude adjoints.
#[pyclass(name = "AutonomousHbPlan", module = "zym")]
pub struct PyAutonomousHbPlan {
    plan: AutonomousHbPlan,
}

#[pymethods]
impl PyAutonomousHbPlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn harmonics(&self) -> usize {
        self.plan.harmonics()
    }

    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.n_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    /// Solves the autonomous limit cycle for one parameter vector `params`, returning a result dict.
    #[pyo3(signature = (params=None))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let empty = [0.0f64; 0];
        let params = match params {
            Some(obj) => input_f64s(obj)?,
            None => std::borrow::Cow::Borrowed(&empty[..]),
        };
        let res = py
            .detach(|| self.plan.solve_single(&params))
            .map_err(map_error)?;
        let d = PyDict::new(py);
        d.set_item("f_osc_hz", res.f_osc_hz)?;
        d.set_item("omega0", res.omega0)?;
        d.set_item("spectrum", f64_array(py, &res.spectrum)?)?;
        d.set_item("phase_unknown", res.phase_unknown)?;
        d.set_item("iterations", res.iterations)?;
        d.set_item("residual_inf", res.residual_inf)?;
        d.set_item("converged", res.converged)?;
        Ok(d.into())
    }

    /// Solves autonomous PSS and computes exact `df_osc/dp` using 1 transpose triangular solve.
    fn solve_freq_grad_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        out_spectrum: &Bound<'_, PyAny>,
        out_grad: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let n_hb = self.plan.total_unknowns();
        let n_p = self.plan.n_params();
        let out_spectrum = output_f64_flat_mut(out_spectrum, n_hb)?;
        let out_grad = output_f64_flat_mut(out_grad, n_p)?;
        check_disjoint_slices(out_spectrum, out_grad)?;
        check_adjoint_aliasing(&[out_spectrum, out_grad], &[params.as_ref()])?;
        let summary = py
            .detach(|| {
                self.plan
                    .solve_freq_grad_into(&params, out_spectrum, out_grad)
            })
            .map_err(map_error)?;
        auto_summary_dict(py, &summary)
    }

    /// Solves autonomous PSS and computes exact total VJP wrt `(x_bar, f_osc_bar)`.
    fn solve_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        x_bar: &Bound<'_, PyAny>,
        f_osc_bar: f64,
        out_spectrum: &Bound<'_, PyAny>,
        out_grad: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let x_bar = input_f64s(x_bar)?;
        let n_hb = self.plan.total_unknowns();
        let n_p = self.plan.n_params();
        let out_spectrum = output_f64_flat_mut(out_spectrum, n_hb)?;
        let out_grad = output_f64_flat_mut(out_grad, n_p)?;
        check_disjoint_slices(out_spectrum, out_grad)?;
        check_adjoint_aliasing(
            &[out_spectrum, out_grad],
            &[params.as_ref(), x_bar.as_ref()],
        )?;
        let summary = py
            .detach(|| {
                self.plan
                    .solve_vjp_into(&params, &x_bar, f_osc_bar, out_spectrum, out_grad)
            })
            .map_err(map_error)?;
        auto_summary_dict(py, &summary)
    }

    /// Sequential warm-started tuning sweep returning number of converged corners.
    #[pyo3(signature = (corners, n_corners, out_f_osc_hz, out_spectra=None))]
    fn solve_sweep_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out_f_osc_hz: &Bound<'_, PyAny>,
        out_spectra: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let corners = input_f64s(corners)?;
        let out_f = output_f64_flat_mut(out_f_osc_hz, n_corners)?;
        match out_spectra {
            Some(sp_obj) => {
                let out_sp = output_f64_flat_mut(sp_obj, n_corners * self.plan.total_unknowns())?;
                check_disjoint_slices(out_f, out_sp)?;
                check_adjoint_aliasing(&[out_f, out_sp], &[corners.as_ref()])?;
                py.detach(|| {
                    self.plan
                        .solve_sweep_into(&corners, n_corners, out_f, Some(out_sp), None)
                })
                .map_err(map_error)
            }
            None => {
                check_adjoint_aliasing(&[out_f], &[corners.as_ref()])?;
                py.detach(|| {
                    self.plan
                        .solve_sweep_into(&corners, n_corners, out_f, None, None)
                })
                .map_err(map_error)
            }
        }
    }

    /// Sequential warm-started sweep returning both `out_f_osc_hz` and `out_grads`.
    fn solve_sweep_freq_grad_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        out_f_osc_hz: &Bound<'_, PyAny>,
        out_grads: &Bound<'_, PyAny>,
    ) -> PyResult<usize> {
        let corners = input_f64s(corners)?;
        let n_p = self.plan.n_params();
        let out_f = output_f64_flat_mut(out_f_osc_hz, n_corners)?;
        let out_g = output_f64_flat_mut(out_grads, n_corners * n_p)?;
        check_disjoint_slices(out_f, out_g)?;
        check_adjoint_aliasing(&[out_f, out_g], &[corners.as_ref()])?;
        py.detach(|| {
            self.plan
                .solve_sweep_freq_grad_into(&corners, n_corners, out_f, out_g)
        })
        .map_err(map_error)
    }
}

fn auto_pnoise_summary_dict(py: Python<'_>, s: &AutonomousPnoiseSummary) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("f_osc_hz", s.hb.f_osc_hz)?;
    d.set_item("omega0", s.hb.omega0)?;
    d.set_item("phase_unknown", s.hb.phase_unknown)?;
    d.set_item("iterations", s.hb.iterations)?;
    d.set_item("residual_inf", s.hb.residual_inf)?;
    d.set_item("converged", s.hb.converged)?;
    d.set_item("ppv_norm_c", s.ppv_norm_c)?;
    d.set_item("f_corner_1f3_hz", s.f_corner_1f3_hz)?;
    d.set_item("p_dc_w", s.p_dc_w)?;
    d.set_item("ppv_null_residual", s.ppv_null_residual)?;
    d.set_item("biortho_error", s.biortho_error)?;
    Ok(d.into())
}

/// Compiled driven cyclostationary HB-PNOISE plan + O(1) coupled HB->PNOISE adjoint.
#[pyclass(name = "HbPnoisePlan", module = "zym")]
pub struct PyHbPnoisePlan {
    pub(crate) plan: HbPnoisePlan,
}

#[pymethods]
impl PyHbPnoisePlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn harmonics(&self) -> usize {
        self.plan.num_harmonics()
    }

    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn num_samples(&self) -> usize {
        self.plan.num_samples()
    }

    #[getter]
    fn fundamental(&self) -> f64 {
        self.plan.fundamental()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[getter]
    fn device_names(&self) -> Vec<String> {
        self.plan
            .device_names()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Forward HB-PNOISE returning a full result dict.
    #[pyo3(signature = (params, freqs_hz))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let res = py
            .detach(|| self.plan.solve_single(&params, &freqs))
            .map_err(map_error)?;
        let d = PyDict::new(py);
        d.set_item("freqs_hz", f64_array(py, &res.freqs_hz)?)?;
        d.set_item("out_psd", f64_array(py, &res.out_psd)?)?;
        d.set_item("out_rms", res.out_rms)?;
        d.set_item("nf_ssb_db", f64_array(py, &res.nf_ssb_db)?)?;
        d.set_item("nf_dsb_db", f64_array(py, &res.nf_dsb_db)?)?;
        d.set_item("gain_re", f64_array(py, &res.gain_re)?)?;
        d.set_item("gain_im", f64_array(py, &res.gain_im)?)?;
        d.set_item("device_psd", f64_array(py, &res.device_psd)?)?;
        d.set_item("device_names", res.device_names)?;
        Ok(d.into())
    }

    /// Zero-allocation forward HB-PNOISE sweep into preallocated NumPy buffers.
    #[pyo3(signature = (
        params,
        freqs_hz,
        out_psd,
        *,
        out_nf_ssb_db=None,
        out_nf_dsb_db=None,
        out_gain_re=None,
        out_gain_im=None,
        out_device_psd=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_pnoise_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        out_psd: &Bound<'_, PyAny>,
        out_nf_ssb_db: Option<&Bound<'_, PyAny>>,
        out_nf_dsb_db: Option<&Bound<'_, PyAny>>,
        out_gain_re: Option<&Bound<'_, PyAny>>,
        out_gain_im: Option<&Bound<'_, PyAny>>,
        out_device_psd: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let nf = freqs.len();
        let n_src = self.plan.num_noise_sources();
        let out_psd = output_f64_flat_mut(out_psd, nf)?;
        let mut ssb_dummy = [];
        let out_ssb = match out_nf_ssb_db {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut ssb_dummy,
        };
        let mut dsb_dummy = [];
        let out_dsb = match out_nf_dsb_db {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut dsb_dummy,
        };
        let mut gr_dummy = [];
        let out_gr = match out_gain_re {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut gr_dummy,
        };
        let mut gi_dummy = [];
        let out_gi = match out_gain_im {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut gi_dummy,
        };
        let out_dev = match out_device_psd {
            Some(b) => Some(output_f64_flat_mut(b, nf * n_src)?),
            None => None,
        };
        py.detach(|| {
            self.plan.solve_pnoise_into(
                &params, &freqs, out_psd, out_ssb, out_dsb, out_gr, out_gi, out_dev,
            )
        })
        .map_err(map_error)
    }

    /// Exact coupled HB->PNOISE total-derivative VJP into preallocated NumPy buffers.
    #[pyo3(signature = (
        params,
        freqs_hz,
        psd_cot,
        out_psd,
        out_grads,
        *,
        rms_cot=0.0,
        nf_ssb_db_cot=None,
        nf_dsb_db_cot=None,
        out_nf_ssb_db=None,
        out_nf_dsb_db=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_pnoise_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        freqs_hz: &Bound<'_, PyAny>,
        psd_cot: &Bound<'_, PyAny>,
        out_psd: &Bound<'_, PyAny>,
        out_grads: &Bound<'_, PyAny>,
        rms_cot: f64,
        nf_ssb_db_cot: Option<&Bound<'_, PyAny>>,
        nf_dsb_db_cot: Option<&Bound<'_, PyAny>>,
        out_nf_ssb_db: Option<&Bound<'_, PyAny>>,
        out_nf_dsb_db: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<f64> {
        let params = input_f64s(params)?;
        let freqs = input_f64s(freqs_hz)?;
        let psd_cot = input_f64s(psd_cot)?;
        let ssb_cot = match nf_ssb_db_cot {
            Some(b) => Some(input_f64s(b)?),
            None => None,
        };
        let dsb_cot = match nf_dsb_db_cot {
            Some(b) => Some(input_f64s(b)?),
            None => None,
        };
        let nf = freqs.len();
        let n_p = self.plan.param_count();
        let out_psd = output_f64_flat_mut(out_psd, nf)?;
        let out_grads = output_f64_flat_mut(out_grads, n_p)?;
        check_disjoint_slices(out_psd, out_grads)?;
        let mut ssb_dummy = [];
        let out_ssb = match out_nf_ssb_db {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut ssb_dummy,
        };
        let mut dsb_dummy = [];
        let out_dsb = match out_nf_dsb_db {
            Some(b) => output_f64_flat_mut(b, nf)?,
            None => &mut dsb_dummy,
        };
        py.detach(|| {
            self.plan.solve_pnoise_vjp_into(
                &params,
                &freqs,
                &psd_cot,
                rms_cot,
                ssb_cot.as_deref(),
                dsb_cot.as_deref(),
                out_psd,
                out_ssb,
                out_dsb,
                out_grads,
            )
        })
        .map_err(map_error)
    }
}

/// Compiled Autonomous Oscillator PPV Phase-Noise plan + exact O(1) adjoint.
#[pyclass(name = "AutonomousPnoisePlan", module = "zym")]
pub struct PyAutonomousPnoisePlan {
    pub(crate) plan: AutonomousPnoisePlan,
}

#[pymethods]
impl PyAutonomousPnoisePlan {
    #[getter]
    fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[getter]
    fn harmonics(&self) -> usize {
        self.plan.harmonics()
    }

    #[getter]
    fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[getter]
    fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.n_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[getter]
    fn device_names(&self) -> Vec<String> {
        self.plan
            .device_names()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    /// Solves autonomous PSS + PPV phase noise for one parameter vector and offset grid.
    #[pyo3(signature = (params, offsets_hz))]
    fn solve_single(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        offsets_hz: &Bound<'_, PyAny>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let offsets = input_f64s(offsets_hz)?;
        let res = py
            .detach(|| self.plan.solve_single(&params, &offsets))
            .map_err(map_error)?;
        let d = PyDict::new(py);
        d.set_item("f_osc_hz", res.summary.hb.f_osc_hz)?;
        d.set_item("omega0", res.summary.hb.omega0)?;
        d.set_item("phase_unknown", res.summary.hb.phase_unknown)?;
        d.set_item("iterations", res.summary.hb.iterations)?;
        d.set_item("residual_inf", res.summary.hb.residual_inf)?;
        d.set_item("converged", res.summary.hb.converged)?;
        d.set_item("ppv_norm_c", res.summary.ppv_norm_c)?;
        d.set_item("f_corner_1f3_hz", res.summary.f_corner_1f3_hz)?;
        d.set_item("p_dc_w", res.summary.p_dc_w)?;
        d.set_item("ppv_null_residual", res.summary.ppv_null_residual)?;
        d.set_item("biortho_error", res.summary.biortho_error)?;
        d.set_item("spectrum", f64_array(py, &res.spectrum)?)?;
        d.set_item("offsets_hz", f64_array(py, &res.offsets_hz)?)?;
        d.set_item("pn_linear", f64_array(py, &res.pn_linear)?)?;
        d.set_item("dbc_per_hz", f64_array(py, &res.dbc_per_hz)?)?;
        d.set_item("white_dbc_per_hz", f64_array(py, &res.white_dbc_per_hz)?)?;
        d.set_item(
            "flicker_dbc_per_hz",
            f64_array(py, &res.flicker_dbc_per_hz)?,
        )?;
        d.set_item("fom_db", f64_array(py, &res.fom_db)?)?;
        d.set_item("device_pn", f64_array(py, &res.device_pn)?)?;
        d.set_item("device_names", res.device_names)?;
        Ok(d.into())
    }

    /// Zero-allocation forward PPV solve into preallocated NumPy buffers.
    #[pyo3(signature = (
        params,
        offsets_hz,
        out_spectrum,
        out_pn_linear,
        *,
        out_dbc=None,
        out_white_dbc=None,
        out_flicker_dbc=None,
        out_fom_db=None,
        out_device_pn=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        offsets_hz: &Bound<'_, PyAny>,
        out_spectrum: &Bound<'_, PyAny>,
        out_pn_linear: &Bound<'_, PyAny>,
        out_dbc: Option<&Bound<'_, PyAny>>,
        out_white_dbc: Option<&Bound<'_, PyAny>>,
        out_flicker_dbc: Option<&Bound<'_, PyAny>>,
        out_fom_db: Option<&Bound<'_, PyAny>>,
        out_device_pn: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let offsets = input_f64s(offsets_hz)?;
        let n_hb = self.plan.total_unknowns();
        let noff = offsets.len();
        let n_src = self.plan.num_noise_sources();
        let out_sp = output_f64_flat_mut(out_spectrum, n_hb)?;
        let out_lin = output_f64_flat_mut(out_pn_linear, noff)?;
        check_disjoint_slices(out_sp, out_lin)?;
        let mut dbc_dummy = [];
        let out_dbc = match out_dbc {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut dbc_dummy,
        };
        let mut wdbc_dummy = [];
        let out_wdbc = match out_white_dbc {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut wdbc_dummy,
        };
        let mut fdbc_dummy = [];
        let out_fdbc = match out_flicker_dbc {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut fdbc_dummy,
        };
        let mut fom_dummy = [];
        let out_fom = match out_fom_db {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut fom_dummy,
        };
        let out_dev = match out_device_pn {
            Some(b) => Some(output_f64_flat_mut(b, noff * n_src)?),
            None => None,
        };
        let s = py
            .detach(|| {
                self.plan.solve_into(
                    &params, &offsets, out_sp, out_lin, out_dbc, out_wdbc, out_fdbc, out_fom,
                    out_dev,
                )
            })
            .map_err(map_error)?;
        auto_pnoise_summary_dict(py, &s)
    }

    /// Exact O(1) autonomous PPV phase-noise & FoM VJP into preallocated NumPy buffers.
    #[pyo3(signature = (
        params,
        offsets_hz,
        pn_linear_cot,
        out_spectrum,
        out_pn_linear,
        out_grads,
        *,
        dbc_cot=None,
        fom_cot=None,
        f_osc_cot=0.0,
        x_bar=None,
        out_dbc=None,
        out_fom_db=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_pnoise_vjp_into(
        &self,
        py: Python<'_>,
        params: &Bound<'_, PyAny>,
        offsets_hz: &Bound<'_, PyAny>,
        pn_linear_cot: &Bound<'_, PyAny>,
        out_spectrum: &Bound<'_, PyAny>,
        out_pn_linear: &Bound<'_, PyAny>,
        out_grads: &Bound<'_, PyAny>,
        dbc_cot: Option<&Bound<'_, PyAny>>,
        fom_cot: Option<&Bound<'_, PyAny>>,
        f_osc_cot: f64,
        x_bar: Option<&Bound<'_, PyAny>>,
        out_dbc: Option<&Bound<'_, PyAny>>,
        out_fom_db: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let params = input_f64s(params)?;
        let offsets = input_f64s(offsets_hz)?;
        let pn_lin_cot = input_f64s(pn_linear_cot)?;
        let dbc_c = match dbc_cot {
            Some(b) => Some(input_f64s(b)?),
            None => None,
        };
        let fom_c = match fom_cot {
            Some(b) => Some(input_f64s(b)?),
            None => None,
        };
        let xb_c = match x_bar {
            Some(b) => Some(input_f64s(b)?),
            None => None,
        };
        let n_hb = self.plan.total_unknowns();
        let noff = offsets.len();
        let n_p = self.plan.n_params();
        let out_sp = output_f64_flat_mut(out_spectrum, n_hb)?;
        let out_lin = output_f64_flat_mut(out_pn_linear, noff)?;
        let out_g = output_f64_flat_mut(out_grads, n_p)?;
        check_disjoint_slices(out_sp, out_lin)?;
        check_disjoint_slices(out_sp, out_g)?;
        check_disjoint_slices(out_lin, out_g)?;
        let mut dbc_dummy = [];
        let out_dbc = match out_dbc {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut dbc_dummy,
        };
        let mut fom_dummy = [];
        let out_fom = match out_fom_db {
            Some(b) => output_f64_flat_mut(b, noff)?,
            None => &mut fom_dummy,
        };
        let s = py
            .detach(|| {
                self.plan.solve_pnoise_vjp_into(
                    &params,
                    &offsets,
                    &pn_lin_cot,
                    dbc_c.as_deref(),
                    fom_c.as_deref(),
                    f_osc_cot,
                    xb_c.as_deref(),
                    out_sp,
                    out_lin,
                    out_dbc,
                    out_fom,
                    out_g,
                )
            })
            .map_err(map_error)?;
        auto_pnoise_summary_dict(py, &s)
    }

    /// Sequential warm-started tuning sweep returning converged count.
    #[pyo3(signature = (corners, n_corners, offsets_hz, out_f_osc_hz, out_dbc, *, out_fom_db=None))]
    fn solve_sweep_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        offsets_hz: &Bound<'_, PyAny>,
        out_f_osc_hz: &Bound<'_, PyAny>,
        out_dbc: &Bound<'_, PyAny>,
        out_fom_db: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let corners = input_f64s(corners)?;
        let offsets = input_f64s(offsets_hz)?;
        let noff = offsets.len();
        let out_f = output_f64_flat_mut(out_f_osc_hz, n_corners)?;
        let out_d = output_f64_flat_mut(out_dbc, n_corners * noff)?;
        check_disjoint_slices(out_f, out_d)?;
        let out_fm = match out_fom_db {
            Some(b) => Some(output_f64_flat_mut(b, n_corners * noff)?),
            None => None,
        };
        py.detach(|| {
            self.plan
                .solve_sweep_into(&corners, n_corners, &offsets, out_f, out_d, out_fm)
        })
        .map_err(map_error)
    }
}

// ----------------------------------------------------------------------
// SPICE frontend
// ----------------------------------------------------------------------

/// A parsed SPICE `.cir` deck: a ready-to-compile netlist plus analyses.
/// Compiles the coupled DC→AC total-derivative adjoint plan.
#[pyclass(name = "CoupledDcAcAdjointPlan", module = "zym")]
pub struct PyCoupledDcAcAdjointPlan {
    pub(crate) plan: CoupledDcAcAdjointPlan,
}

fn bode_loss_kind(name: &str) -> PyResult<BodeLossKind> {
    match name.to_ascii_lowercase().as_str() {
        "complex_mse" | "complexmse" => Ok(BodeLossKind::ComplexMse),
        "mag_db_mse" | "magdbmse" => Ok(BodeLossKind::MagDbMse),
        "mag_linear_mse" | "maglinearmse" => Ok(BodeLossKind::MagLinearMse),
        other => Err(value(format!(
            "Bode loss must be 'complex_mse', 'mag_db_mse' or 'mag_linear_mse', got {other}"
        ))),
    }
}

#[pymethods]
impl PyCoupledDcAcAdjointPlan {
    #[getter]
    fn num_nodes(&self) -> usize {
        self.plan.unknowns()
    }
    #[getter]
    fn num_params(&self) -> usize {
        self.plan.num_params()
    }
    #[getter]
    fn num_probes(&self) -> usize {
        self.plan.num_probes()
    }
    #[getter]
    fn num_stamps(&self) -> usize {
        self.plan.num_stamps()
    }
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }
    fn probe_nodes(&self) -> Vec<u32> {
        self.plan.probes().iter().map(|n| n.0).collect()
    }

    /// Exact coupled DC→AC VJP into caller-owned NumPy buffers.
    #[pyo3(signature = (
        corners, n_corners, omegas, ac_cotangents_re, ac_cotangents_im,
        dc_cotangents, out_dc, out_ac_re, out_ac_im, out_param_grads, gmin=1e-12
    ))]
    fn solve_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        omegas: &Bound<'_, PyAny>,
        ac_cotangents_re: &Bound<'_, PyAny>,
        ac_cotangents_im: &Bound<'_, PyAny>,
        dc_cotangents: Option<&Bound<'_, PyAny>>,
        out_dc: &Bound<'_, PyAny>,
        out_ac_re: &Bound<'_, PyAny>,
        out_ac_im: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let omegas = input_f64_flat(omegas)?;
        let cot_re = input_f64_flat(ac_cotangents_re)?;
        let cot_im = input_f64_flat(ac_cotangents_im)?;
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        if cot_re.len() < ac_len || cot_im.len() < ac_len {
            return Err(value("AC cotangent buffers are too short"));
        }
        let dc_cot: Option<&[f64]> = match dc_cotangents {
            Some(obj) => Some(input_f64_flat(obj)?),
            None => None,
        };
        let out_dc = output_f64_flat_mut(out_dc, n_corners * n_probes)?;
        let out_ac_re = output_f64_flat_mut(out_ac_re, ac_len)?;
        let out_ac_im = output_f64_flat_mut(out_ac_im, ac_len)?;
        let out_param_grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        {
            let outs: Vec<&[f64]> = vec![out_dc, out_ac_re, out_ac_im, out_param_grads];
            let mut ins: Vec<&[f64]> = vec![corners, omegas, cot_re, cot_im];
            if let Some(dc) = dc_cot {
                ins.push(dc);
            }
            check_adjoint_aliasing(&outs, &ins)?;
        }
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_vjp_into(
                    corners,
                    n_corners,
                    omegas,
                    cot_re,
                    cot_im,
                    dc_cot,
                    out_dc,
                    out_ac_re,
                    out_ac_im,
                    out_param_grads,
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        dc_stats(py, &result)
    }

    /// Fused differentiable Bode loss + coupled VJP into caller buffers.
    #[pyo3(signature = (
        corners, n_corners, omegas, kind, targets_re, targets_im, weights,
        out_losses, out_dc, out_ac_re, out_ac_im, out_param_grads, gmin=1e-12
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_bode_mse_vjp_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        omegas: &Bound<'_, PyAny>,
        kind: &str,
        targets_re: &Bound<'_, PyAny>,
        targets_im: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        out_losses: &Bound<'_, PyAny>,
        out_dc: &Bound<'_, PyAny>,
        out_ac_re: &Bound<'_, PyAny>,
        out_ac_im: &Bound<'_, PyAny>,
        out_param_grads: &Bound<'_, PyAny>,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let kind = bode_loss_kind(kind)?;
        let corners = input_f64_flat(corners)?;
        let omegas = input_f64_flat(omegas)?;
        let targets_re = input_f64_flat(targets_re)?;
        let targets_im: Option<&[f64]> = match targets_im {
            Some(obj) => Some(input_f64_flat(obj)?),
            None => None,
        };
        let weights: Option<&[f64]> = match weights {
            Some(obj) => Some(input_f64_flat(obj)?),
            None => None,
        };
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        if targets_re.len() < ac_len {
            return Err(value("Bode target buffer is too short"));
        }
        let out_losses = output_f64_flat_mut(out_losses, n_corners)?;
        let out_dc = output_f64_flat_mut(out_dc, n_corners * n_probes)?;
        let out_ac_re = output_f64_flat_mut(out_ac_re, ac_len)?;
        let out_ac_im = output_f64_flat_mut(out_ac_im, ac_len)?;
        let out_param_grads = output_f64_flat_mut(out_param_grads, n_corners * n_params)?;
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_bode_mse_vjp_into(
                    corners,
                    n_corners,
                    omegas,
                    kind,
                    targets_re,
                    targets_im,
                    weights,
                    out_losses,
                    out_dc,
                    out_ac_re,
                    out_ac_im,
                    out_param_grads,
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        dc_stats(py, &result)
    }

    /// Full exact total Jacobian (and optional magnitude sensitivity).
    #[pyo3(signature = (
        corners, n_corners, omegas, out_dc, out_ac_re, out_ac_im,
        out_sens_re, out_sens_im, out_mag_sens, gmin=1e-12
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sensitivities_into(
        &self,
        py: Python<'_>,
        corners: &Bound<'_, PyAny>,
        n_corners: usize,
        omegas: &Bound<'_, PyAny>,
        out_dc: &Bound<'_, PyAny>,
        out_ac_re: &Bound<'_, PyAny>,
        out_ac_im: &Bound<'_, PyAny>,
        out_sens_re: &Bound<'_, PyAny>,
        out_sens_im: &Bound<'_, PyAny>,
        out_mag_sens: Option<&Bound<'_, PyAny>>,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let corners = input_f64_flat(corners)?;
        let omegas = input_f64_flat(omegas)?;
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        let sens_len = ac_len * n_params;
        let out_dc = output_f64_flat_mut(out_dc, n_corners * n_probes)?;
        let out_ac_re = output_f64_flat_mut(out_ac_re, ac_len)?;
        let out_ac_im = output_f64_flat_mut(out_ac_im, ac_len)?;
        let out_sens_re = output_f64_flat_mut(out_sens_re, sens_len)?;
        let out_sens_im = output_f64_flat_mut(out_sens_im, sens_len)?;
        let mut mag_buf = match out_mag_sens {
            Some(obj) => Some(output_f64_flat_mut(obj, sens_len)?),
            None => None,
        };
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_sensitivities_into(
                    corners,
                    n_corners,
                    omegas,
                    out_dc,
                    out_ac_re,
                    out_ac_im,
                    out_sens_re,
                    out_sens_im,
                    mag_buf.as_deref_mut(),
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        dc_stats(py, &result)
    }

    /// Allocating `solve_vjp_into` wrapper.
    #[pyo3(signature = (
        corners, n_corners, omegas, ac_cotangents_re, ac_cotangents_im,
        dc_cotangents=None, gmin=1e-12
    ))]
    fn solve_vjp(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        omegas: Vec<f64>,
        ac_cotangents_re: Vec<f64>,
        ac_cotangents_im: Vec<f64>,
        dc_cotangents: Option<Vec<f64>>,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        let mut dc = vec![0.0; n_corners * n_probes];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut grads = vec![0.0; n_corners * n_params];
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_vjp_into(
                    &corners,
                    n_corners,
                    &omegas,
                    &ac_cotangents_re,
                    &ac_cotangents_im,
                    dc_cotangents.as_deref(),
                    &mut dc,
                    &mut ar,
                    &mut ai,
                    &mut grads,
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        let out = PyDict::new(py);
        out.set_item("dc", f64_array(py, &dc)?)?;
        out.set_item("ac_re", f64_array(py, &ar)?)?;
        out.set_item("ac_im", f64_array(py, &ai)?)?;
        out.set_item("param_grads", f64_array(py, &grads)?)?;
        for (k, v) in dc_stats(py, &result)?.bind(py).cast::<PyDict>()? {
            out.set_item(k, v)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Allocating `solve_bode_mse_vjp_into` wrapper.
    #[pyo3(signature = (
        corners, n_corners, omegas, kind, targets_re, targets_im=None, weights=None, gmin=1e-12
    ))]
    #[allow(clippy::too_many_arguments)]
    fn solve_bode_mse_vjp(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        omegas: Vec<f64>,
        kind: &str,
        targets_re: Vec<f64>,
        targets_im: Option<Vec<f64>>,
        weights: Option<Vec<f64>>,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let kind = bode_loss_kind(kind)?;
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        let mut losses = vec![0.0; n_corners];
        let mut dc = vec![0.0; n_corners * n_probes];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut grads = vec![0.0; n_corners * n_params];
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_bode_mse_vjp_into(
                    &corners,
                    n_corners,
                    &omegas,
                    kind,
                    &targets_re,
                    targets_im.as_deref(),
                    weights.as_deref(),
                    &mut losses,
                    &mut dc,
                    &mut ar,
                    &mut ai,
                    &mut grads,
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        let out = PyDict::new(py);
        out.set_item("losses", f64_array(py, &losses)?)?;
        out.set_item("dc", f64_array(py, &dc)?)?;
        out.set_item("ac_re", f64_array(py, &ar)?)?;
        out.set_item("ac_im", f64_array(py, &ai)?)?;
        out.set_item("param_grads", f64_array(py, &grads)?)?;
        for (k, v) in dc_stats(py, &result)?.bind(py).cast::<PyDict>()? {
            out.set_item(k, v)?;
        }
        Ok(out.into_any().unbind())
    }

    /// Allocating `solve_sensitivities_into` wrapper.
    #[pyo3(signature = (corners, n_corners, omegas, magnitude=true, gmin=1e-12))]
    fn solve_sensitivities(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        omegas: Vec<f64>,
        magnitude: bool,
        gmin: f64,
    ) -> PyResult<Py<PyAny>> {
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        let sens_len = ac_len * n_params;
        let mut dc = vec![0.0; n_corners * n_probes];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut sre = vec![0.0; sens_len];
        let mut sim = vec![0.0; sens_len];
        let mut mag = vec![0.0; sens_len];
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        let result = py
            .detach(|| {
                self.plan.solve_dc_ac_sensitivities_into(
                    &corners,
                    n_corners,
                    &omegas,
                    &mut dc,
                    &mut ar,
                    &mut ai,
                    &mut sre,
                    &mut sim,
                    if magnitude { Some(&mut mag) } else { None },
                    &cfg,
                    SimdMode::Auto,
                )
            })
            .map_err(map_error)?;
        let out = PyDict::new(py);
        out.set_item("dc", f64_array(py, &dc)?)?;
        out.set_item("ac_re", f64_array(py, &ar)?)?;
        out.set_item("ac_im", f64_array(py, &ai)?)?;
        out.set_item("sens_re", f64_array(py, &sre)?)?;
        out.set_item("sens_im", f64_array(py, &sim)?)?;
        if magnitude {
            out.set_item("mag_sens", f64_array(py, &mag)?)?;
        }
        for (k, v) in dc_stats(py, &result)?.bind(py).cast::<PyDict>()? {
            out.set_item(k, v)?;
        }
        Ok(out.into_any().unbind())
    }
}

/// A parsed SPICE `.cir` deck: a ready-to-compile netlist plus analyses.
#[pyclass(name = "SpiceCircuit", module = "zym")]
pub struct PySpiceCircuit {
    title: String,
    net: Option<NonlinearNetlist>,
    node_map: Vec<(String, NodeId)>,
    param_defaults: Vec<(String, f64)>,
    initial_conditions: Vec<(NodeId, f64)>,
    analyses: Vec<zym_circuit::spice::SpiceAnalysis>,
}

impl PySpiceCircuit {
    fn from_circuit(circuit: zym_circuit::spice::SpiceCircuit) -> Self {
        Self {
            title: circuit.title,
            net: Some(circuit.netlist),
            node_map: circuit.node_map,
            param_defaults: circuit.param_defaults,
            initial_conditions: circuit.initial_conditions,
            analyses: circuit.analyses,
        }
    }

    fn net(&mut self) -> PyResult<&NonlinearNetlist> {
        self.net.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "SpiceCircuit.netlist has already been taken; parse the deck again for a new builder",
            )
        })
    }

    /// The deck's `.hb f0 nharm` directive, if any.
    fn hb_analysis(&self) -> Option<(f64, usize)> {
        self.analyses.iter().find_map(|analysis| match analysis {
            zym_circuit::spice::SpiceAnalysis::Hb { f0, harmonics } => Some((*f0, *harmonics)),
            _ => None,
        })
    }
}

#[pymethods]
impl PySpiceCircuit {
    #[getter]
    fn title(&self) -> &str {
        &self.title
    }

    /// The flattened [`NonlinearNetlist`].
    ///
    /// The netlist is *moved* out of the parsed circuit, so access it once
    /// (`net = parse_spice(text).netlist`). All remaining metadata stays
    /// available on the circuit object.
    #[getter]
    fn netlist(&mut self) -> PyResult<PyNonlinearNetlist> {
        let net = self.net.take().ok_or_else(|| {
            PyValueError::new_err(
                "SpiceCircuit.netlist has already been taken; parse the deck again for a new builder",
            )
        })?;
        Ok(PyNonlinearNetlist {
            ctx: global_state(),
            net,
        })
    }

    #[getter]
    fn num_nodes(&self) -> u32 {
        self.node_map.len() as u32
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.param_defaults.len()
    }

    /// Registered parameter names, in the order corners supply them.
    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.param_defaults
            .iter()
            .map(|(name, _)| name.clone())
            .collect()
    }

    fn param_defaults(&self) -> Vec<(String, f64)> {
        self.param_defaults.clone()
    }

    fn param_default(&self, name: &str) -> Option<f64> {
        let key = name.trim().to_ascii_lowercase();
        self.param_defaults
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, v)| v)
    }

    fn initial_conditions(&self) -> Vec<(u32, f64)> {
        self.initial_conditions
            .iter()
            .map(|&(node, value)| (node.0, value))
            .collect()
    }

    fn node_id(&self, name: &str) -> PyResult<u32> {
        let key = name.trim().to_ascii_lowercase();
        if key == "0" || key == "gnd" {
            return Ok(0);
        }
        self.node_map
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, id)| id.0)
            .ok_or_else(|| PyValueError::new_err(format!("unknown node '{name}'")))
    }

    fn node_names(&self) -> Vec<String> {
        self.node_map.iter().map(|(name, _)| name.clone()).collect()
    }

    /// Parsed analyses as `("op",)`, `("dc", src, start, stop, step)`,
    /// `("ac", kind, n_points, f_start, f_stop)`,
    /// `("tran", t_step, t_stop, t_start, uic)` and `("hb", f0, nharm)`
    /// tuples.
    fn analyses(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use zym_circuit::spice::SpiceAnalysis;
        let list = PyList::empty(py);
        for analysis in &self.analyses {
            match analysis {
                SpiceAnalysis::Op => list.append("op")?,
                SpiceAnalysis::Dc {
                    source,
                    start,
                    stop,
                    step,
                } => list.append(("dc", source.clone(), *start, *stop, *step))?,
                SpiceAnalysis::Ac {
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                } => {
                    let kind = match sweep {
                        zym_circuit::spice::SpiceSweep::Dec => "dec",
                        zym_circuit::spice::SpiceSweep::Oct => "oct",
                        zym_circuit::spice::SpiceSweep::Lin => "lin",
                    };
                    list.append(("ac", kind, *n_points, *f_start, *f_stop))?
                }
                SpiceAnalysis::Tran {
                    t_step,
                    t_stop,
                    t_start,
                    uic,
                } => list.append(("tran", *t_step, *t_stop, *t_start, *uic))?,
                SpiceAnalysis::Hb { f0, harmonics } => list.append(("hb", *f0, *harmonics))?,
                SpiceAnalysis::Hb2 { f1, f2, truncation } => match truncation {
                    TwoToneTruncation::Diamond { order } => {
                        list.append(("hb2", *f1, *f2, "diamond", *order))?
                    }
                    TwoToneTruncation::Box { h1, h2 } => {
                        list.append(("hb2", *f1, *f2, "box", *h1, *h2))?
                    }
                },
                SpiceAnalysis::HbPac {
                    f0,
                    harmonics,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                    input_source,
                    input_sideband,
                } => {
                    let kind = match sweep {
                        zym_circuit::spice::SpiceSweep::Dec => "dec",
                        zym_circuit::spice::SpiceSweep::Oct => "oct",
                        zym_circuit::spice::SpiceSweep::Lin => "lin",
                    };
                    list.append((
                        "hbpac",
                        *f0,
                        *harmonics,
                        kind,
                        *n_points,
                        *f_start,
                        *f_stop,
                        *input_source,
                        *input_sideband,
                    ))?
                }
                SpiceAnalysis::Pss {
                    f0_hint,
                    harmonics,
                    phase_node,
                } => list.append(("pss", *f0_hint, *harmonics, phase_node.map(|n| n.0)))?,
                SpiceAnalysis::ShootingPss {
                    period,
                    steps_per_period,
                } => list.append(("shooting_pss", *period, *steps_per_period))?,
                SpiceAnalysis::Pnoise {
                    autonomous,
                    out_p,
                    out_n,
                    output_sideband,
                    input_source,
                    input_sideband,
                    image_sideband,
                    r_source,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                } => {
                    let kind = match sweep {
                        zym_circuit::spice::SpiceSweep::Dec => "dec",
                        zym_circuit::spice::SpiceSweep::Oct => "oct",
                        zym_circuit::spice::SpiceSweep::Lin => "lin",
                    };
                    list.append((
                        "pnoise",
                        *autonomous,
                        (out_p.0, out_n.0),
                        *output_sideband,
                        *input_source,
                        *input_sideband,
                        *image_sideband,
                        *r_source,
                        kind,
                        *n_points,
                        *f_start,
                        *f_stop,
                    ))?
                }
                SpiceAnalysis::Noise {
                    out_p,
                    out_n,
                    input_source,
                    sweep,
                    n_points,
                    f_start,
                    f_stop,
                } => {
                    let kind = match sweep {
                        zym_circuit::spice::SpiceSweep::Dec => "dec",
                        zym_circuit::spice::SpiceSweep::Oct => "oct",
                        zym_circuit::spice::SpiceSweep::Lin => "lin",
                    };
                    list.append((
                        "noise",
                        out_p.0,
                        out_n.0,
                        *input_source,
                        kind,
                        *n_points,
                        *f_start,
                        *f_stop,
                    ))?
                }
            }
        }
        Ok(list.into())
    }

    /// Registered MOSFET instance names, in insertion order.
    #[getter]
    fn mos_device_names(&mut self) -> PyResult<Vec<String>> {
        Ok(self
            .net()?
            .mos_devices()
            .iter()
            .map(|record| record.name.clone())
            .collect())
    }

    /// Compiles the DC plan without moving the netlist out.
    fn compile_dc_plan(&mut self) -> PyResult<PyNonlinearDcPlan> {
        let plan = NonlinearDcPlan::compile(self.net()?).map_err(map_error)?;
        Ok(PyNonlinearDcPlan { plan })
    }

    /// Compiles the first `.noise` directive.
    fn compile_noise_plan(&mut self) -> PyResult<PyNoisePlan> {
        use zym_circuit::spice::SpiceAnalysis;
        let config = self
            .analyses
            .iter()
            .find_map(|analysis| match analysis {
                SpiceAnalysis::Noise {
                    out_p,
                    out_n,
                    input_source,
                    ..
                } => Some(NoiseConfig {
                    out_p: *out_p,
                    out_n: *out_n,
                    input_source: Some(*input_source),
                    temp_k: 300.15,
                }),
                _ => None,
            })
            .ok_or_else(|| PyValueError::new_err("deck has no .noise analysis"))?;
        let plan = self.net()?.compile_noise_plan(config).map_err(map_error)?;
        Ok(PyNoisePlan { plan })
    }

    /// Frequencies of the first `.noise` directive, in Hz.
    fn noise_frequencies(&self) -> Option<Vec<f64>> {
        use zym_circuit::spice::{SpiceAnalysis, SpiceSweep};
        self.analyses.iter().find_map(|analysis| match analysis {
            SpiceAnalysis::Noise {
                sweep,
                n_points,
                f_start,
                f_stop,
                ..
            } => {
                let mut out = Vec::new();
                if *n_points == 0 || !(*f_start > 0.0) || !(*f_stop > 0.0) {
                    return Some(out);
                }
                match sweep {
                    SpiceSweep::Dec => {
                        let count =
                            ((f_stop / f_start).log10() * *n_points as f64).floor() as usize;
                        for k in 0..=count {
                            out.push(f_start * 10f64.powf(k as f64 / *n_points as f64));
                        }
                    }
                    SpiceSweep::Oct => {
                        let count = ((f_stop / f_start).log2() * *n_points as f64).floor() as usize;
                        for k in 0..=count {
                            out.push(f_start * 2f64.powf(k as f64 / *n_points as f64));
                        }
                    }
                    SpiceSweep::Lin => {
                        let step = (f_stop - f_start) / *n_points as f64;
                        let count = ((f_stop - f_start) / step).floor() as usize;
                        for k in 0..=count {
                            out.push(f_start + step * k as f64);
                        }
                    }
                }
                Some(out)
            }
            _ => None,
        })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan.
    #[pyo3(signature = (probes))]
    fn compile_dc_ac_adjoint_plan(
        &mut self,
        probes: Vec<u32>,
    ) -> PyResult<PyCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.into_iter().map(NodeId).collect();
        let plan = self
            .net()?
            .compile_dc_ac_adjoint_plan(&probes)
            .map_err(map_error)?;
        Ok(PyCoupledDcAcAdjointPlan { plan })
    }

    /// Compiles the Harmonic Balance plan without moving the netlist out.
    ///
    /// `f0` and `harmonics` default to the deck's `.hb f0 nharm` directive.
    #[pyo3(signature = (
        f0=None,
        harmonics=None,
        n_samples=None,
        linear_solver="auto",
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    fn compile_hb_plan(
        &mut self,
        f0: Option<f64>,
        harmonics: Option<usize>,
        n_samples: Option<usize>,
        linear_solver: &str,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyHarmonicBalancePlan> {
        let deck = self.hb_analysis();
        let need_directive = || {
            value(
                "compile_hb_plan needs f0 and harmonics, or a `.hb f0 nharm` directive in the deck",
            )
        };
        let f0 = match (f0, deck) {
            (Some(f0), _) => f0,
            (None, Some((f0, _))) => f0,
            (None, None) => return Err(need_directive()),
        };
        let harmonics = match (harmonics, deck) {
            (Some(harmonics), _) => harmonics,
            (None, Some((_, harmonics))) => harmonics,
            (None, None) => return Err(need_directive()),
        };
        let config = hb_config(
            f0,
            harmonics,
            n_samples,
            linear_solver,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = HarmonicBalancePlan::compile(self.net()?, &config).map_err(map_error)?;
        Ok(PyHarmonicBalancePlan { plan })
    }

    /// Compiles a Two-Tone Harmonic Balance plan from the deck's `.hb2` directive
    /// (or explicit `(f1, f2, truncation)` overrides).
    #[pyo3(signature = (
        f1=None,
        f2=None,
        truncation=None,
        order=None,
        h1=None,
        h2=None,
        tone_sources=None,
        n_samples_1=None,
        n_samples_2=None,
        max_iters=50usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        abs_tol_i=1e-11,
        max_step_v=2.0,
        gmin=1e-12,
        dc_warm_start=true,
        enable_continuation=true,
        gmres_restart=30usize,
        gmres_tol=1e-9,
        gmres_max_iters=150usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_two_tone_hb_plan(
        &mut self,
        f1: Option<f64>,
        f2: Option<f64>,
        truncation: Option<&str>,
        order: Option<usize>,
        h1: Option<usize>,
        h2: Option<usize>,
        tone_sources: Option<&Bound<'_, PyAny>>,
        n_samples_1: Option<usize>,
        n_samples_2: Option<usize>,
        max_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        abs_tol_i: f64,
        max_step_v: f64,
        gmin: f64,
        dc_warm_start: bool,
        enable_continuation: bool,
        gmres_restart: usize,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyTwoToneHbPlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Hb2 { f1, f2, truncation } => {
                Some((*f1, *f2, *truncation))
            }
            _ => None,
        });
        let (f1_val, f2_val, trunc_def) =
            match (f1, f2, deck) {
                (Some(a), Some(b), _) => (
                    a,
                    b,
                    deck.map_or(TwoToneTruncation::Diamond { order: 5 }, |d| d.2),
                ),
                (None, None, Some(d)) => d,
                (Some(a), None, Some(d)) => (a, d.1, d.2),
                (None, Some(b), Some(d)) => (d.0, b, d.2),
                _ => return Err(value(
                    "compile_two_tone_hb_plan needs f1 and f2, or a `.hb2` directive in the deck",
                )),
            };
        let trunc = match (truncation, order, h1, h2) {
            (None, None, None, None) => trunc_def,
            (Some(kind), ord, hh1, hh2) => {
                parse_two_tone_truncation(kind, ord.unwrap_or(5), hh1, hh2)?
            }
            (None, Some(ord), None, None) => TwoToneTruncation::Diamond { order: ord },
            (None, _, Some(hh1), Some(hh2)) => TwoToneTruncation::Box { h1: hh1, h2: hh2 },
            _ => {
                return Err(value(
                    "pass both h1 and h2 for Box truncation, or truncation='diamond'/'box'",
                ))
            }
        };
        let sources = if let Some(obj) = tone_sources {
            if !obj.is_none() {
                let net = self.net.as_mut().ok_or_else(|| {
                    PyValueError::new_err(
                        "SpiceCircuit.netlist has already been taken; parse the deck again",
                    )
                })?;
                parse_two_tone_sources_net(&global_state(), net, obj)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let config = two_tone_hb_config(
            f1_val,
            f2_val,
            trunc,
            sources,
            n_samples_1,
            n_samples_2,
            max_iters,
            abs_tol_v,
            rel_tol_v,
            abs_tol_i,
            max_step_v,
            gmin,
            dc_warm_start,
            enable_continuation,
            gmres_restart,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = TwoToneHbPlan::compile(self.net()?, &config).map_err(map_error)?;
        Ok(PyTwoToneHbPlan { plan })
    }

    /// Compiles a breakpoint-aligned Shooting PSS plan, defaulting `period` and
    /// `steps_per_period` from a `.shooting` or `.pss ... shooting` directive.
    #[pyo3(signature = (
        period=None,
        steps_per_period=None,
        min_edge_steps=4usize,
        extra_breakpoints=None,
        method="trap",
        rannacher_steps=2usize,
        pre_shoot_cycles=1usize,
        max_shooting_iters=30usize,
        abs_tol_v=1e-9,
        rel_tol_v=1e-6,
        step_max_newton_iters=200usize,
        step_abs_tol_i=1e-11,
        gmin=1e-12,
        dc_warm_start=true,
        linear_solver="auto",
        gmres_restart=30usize,
        gmres_tol=1e-9,
        gmres_max_iters=120usize,
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_shooting_pss_plan(
        &mut self,
        period: Option<f64>,
        steps_per_period: Option<usize>,
        min_edge_steps: usize,
        extra_breakpoints: Option<Vec<f64>>,
        method: &str,
        rannacher_steps: usize,
        pre_shoot_cycles: usize,
        max_shooting_iters: usize,
        abs_tol_v: f64,
        rel_tol_v: f64,
        step_max_newton_iters: usize,
        step_abs_tol_i: f64,
        gmin: f64,
        dc_warm_start: bool,
        linear_solver: &str,
        gmres_restart: usize,
        gmres_tol: f64,
        gmres_max_iters: usize,
        mode: &str,
    ) -> PyResult<PyShootingPssPlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::ShootingPss {
                period,
                steps_per_period,
            } => Some((*period, *steps_per_period)),
            _ => None,
        });
        let period_val = match (period, deck) {
            (Some(p), _) => p,
            (None, Some((p, _))) => p,
            (None, None) => {
                return Err(value(
                    "compile_shooting_pss_plan needs period or a `.shooting` / `.pss ... shooting` directive",
                ))
            }
        };
        let steps_val = steps_per_period
            .or_else(|| deck.and_then(|(_, s)| s))
            .unwrap_or(128);
        let cfg = shooting_pss_config(
            period_val,
            steps_val,
            min_edge_steps,
            extra_breakpoints,
            method,
            rannacher_steps,
            pre_shoot_cycles,
            max_shooting_iters,
            abs_tol_v,
            rel_tol_v,
            step_max_newton_iters,
            step_abs_tol_i,
            gmin,
            dc_warm_start,
            linear_solver,
            gmres_restart,
            gmres_tol,
            gmres_max_iters,
            mode,
        )?;
        let plan = ShootingPssPlan::compile(self.net()?, &cfg).map_err(map_error)?;
        Ok(PyShootingPssPlan { plan })
    }

    /// Compiles the transient plan without moving the netlist out.
    #[pyo3(signature = (method="bdf2", ic="dc", max_newton_iters=50))]
    fn compile_transient_plan(
        &mut self,
        method: &str,
        ic: &str,
        max_newton_iters: usize,
    ) -> PyResult<PyNonlinearTransientPlan> {
        let config = zym_circuit::TransientConfig {
            method: transient_method(method)?,
            ic: initial_condition(ic, None)?,
            max_newton_iters,
            ..Default::default()
        };
        let plan =
            zym_circuit::NonlinearTransientPlan::compile(self.net()?, config).map_err(map_error)?;
        Ok(PyNonlinearTransientPlan { plan })
    }

    /// Compiles an HB-PAC periodic small-signal frequency-conversion plan from the deck.
    #[pyo3(signature = (
        probes,
        f0=None,
        harmonics=None,
        input_source=None,
        input_sideband=None,
        linear_solver="auto",
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_hb_pac_plan(
        &mut self,
        probes: Vec<usize>,
        f0: Option<f64>,
        harmonics: Option<usize>,
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        linear_solver: &str,
        mode: &str,
    ) -> PyResult<PyHbPacPlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::HbPac {
                f0,
                harmonics,
                input_source,
                input_sideband,
                ..
            } => Some((*f0, *harmonics, *input_source, *input_sideband)),
            _ => None,
        });
        let (f0_val, harm_val, src_def, sb_def) = match (f0, harmonics, deck) {
            (Some(f0), Some(h), _) => (f0, h, None, 0),
            (None, None, Some(d)) => d,
            (Some(f0), None, Some(d)) => (f0, d.1, d.2, d.3),
            (None, Some(h), Some(d)) => (d.0, h, d.2, d.3),
            _ => {
                return Err(value(
                    "compile_hb_pac_plan needs f0 and harmonics or `.hbpac` directive",
                ))
            }
        };
        let hb = hb_config(
            f0_val,
            harm_val,
            None,
            linear_solver,
            50,
            1e-9,
            1e-6,
            1e-11,
            2.0,
            1e-12,
            true,
            true,
            1e-9,
            120,
            mode,
        )?;
        let mut cfg = HbPacConfig::new(f0_val, harm_val, probes)
            .with_input_sideband(input_sideband.unwrap_or(sb_def));
        if let Some(src) = input_source.or(src_def) {
            cfg = cfg.with_input_source(src);
        }
        cfg.hb = hb;
        let plan = HbPacPlan::compile(self.net()?, &cfg).map_err(map_error)?;
        Ok(PyHbPacPlan { plan })
    }

    /// Compiles an Autonomous Oscillator PSS plan from the deck.
    #[pyo3(signature = (
        f0_hint=None,
        harmonics=None,
        phase_unknown=None,
        t_stop=None,
        n_steps=4096usize,
        kick_node=None,
        kick_v=5e-3,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_autonomous_hb_plan(
        &mut self,
        f0_hint: Option<f64>,
        harmonics: Option<usize>,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: usize,
        kick_node: Option<u32>,
        kick_v: f64,
    ) -> PyResult<PyAutonomousHbPlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Pss {
                f0_hint,
                harmonics,
                phase_node,
            } => Some((*f0_hint, *harmonics, *phase_node)),
            _ => None,
        });
        let deck_net = self.net()?;
        let (f0_val, harm_val, phase_node_def) =
            match (f0_hint, harmonics, deck) {
                (Some(f), Some(h), _) => (f, h, None),
                (None, None, Some(d)) => d,
                (Some(f), None, Some(d)) => (f, d.1, d.2),
                (None, Some(h), Some(d)) => (d.0, h, d.2),
                _ => return Err(value(
                    "compile_autonomous_hb_plan needs f0_hint and harmonics or `.pss` directive",
                )),
            };
        let pu_def =
            phase_node_def.and_then(|nid| deck_net.net().node_unknown(nid).map(|u| u as u32));
        let mut cfg = AutonomousHbConfig::new(f0_val, harm_val);
        cfg.phase_unknown = phase_unknown.or(pu_def);
        cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps,
            kick_node,
            kick_v,
        };
        let plan = AutonomousHbPlan::compile(deck_net, &cfg).map_err(map_error)?;
        Ok(PyAutonomousHbPlan { plan })
    }

    /// Frequencies / offsets of the first `.pnoise` directive, in Hz.
    fn pnoise_frequencies(&self) -> Option<Vec<f64>> {
        let c = zym_circuit::spice::SpiceCircuit {
            title: String::new(),
            netlist: NonlinearNetlist::new(),
            node_map: Vec::new(),
            param_defaults: Vec::new(),
            initial_conditions: Vec::new(),
            analyses: self.analyses.clone(),
        };
        c.pnoise_frequencies()
    }

    /// Compiles a driven HB-PNOISE plan from `.hb`/`.hbpac`/`.pnoise` directives.
    #[pyo3(signature = (
        out_p=None,
        out_n=None,
        f0=None,
        harmonics=None,
        output_sideband=None,
        input_source=None,
        input_sideband=None,
        image_sideband=None,
        r_source=None,
        r_source_element=None,
        temp_k=300.15,
        f_floor=1e-3,
        linear_solver="auto",
        mode="auto",
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_hb_pnoise_plan(
        &mut self,
        out_p: Option<u32>,
        out_n: Option<u32>,
        f0: Option<f64>,
        harmonics: Option<usize>,
        output_sideband: Option<isize>,
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        image_sideband: Option<isize>,
        r_source: Option<f64>,
        r_source_element: Option<usize>,
        temp_k: f64,
        f_floor: f64,
        linear_solver: &str,
        mode: &str,
    ) -> PyResult<PyHbPnoisePlan> {
        let hb_def = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Hb { f0, harmonics } => Some((*f0, *harmonics)),
            zym_circuit::spice::SpiceAnalysis::HbPac { f0, harmonics, .. } => {
                Some((*f0, *harmonics))
            }
            _ => None,
        });
        let (f0_val, harm_val) = match (f0, harmonics, hb_def) {
            (Some(f), Some(h), _) => (f, h),
            (None, None, Some(d)) => d,
            (Some(f), None, Some(d)) => (f, d.1),
            (None, Some(h), Some(d)) => (d.0, h),
            _ => {
                return Err(value(
                    "compile_hb_pnoise_plan needs f0 and harmonics or `.hb`/`.hbpac`",
                ))
            }
        };
        let pn_def = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Pnoise {
                out_p,
                out_n,
                output_sideband,
                input_source,
                input_sideband,
                image_sideband,
                r_source,
                ..
            } => Some((
                *out_p,
                *out_n,
                *output_sideband,
                *input_source,
                *input_sideband,
                *image_sideband,
                *r_source,
            )),
            _ => None,
        });
        let (op_def, on_def, osb_def, isrc_def, isb_def, imgsb_def, rs_def) = match pn_def {
            Some(d) => d,
            None => (NodeId(1), NodeId(0), 0, None, 0, None, None),
        };
        let hb = hb_config(
            f0_val,
            harm_val,
            None,
            linear_solver,
            50,
            1e-9,
            1e-6,
            1e-11,
            2.0,
            1e-12,
            true,
            true,
            1e-9,
            120,
            mode,
        )?;
        let mut cfg = HbPnoiseConfig::new(
            f0_val,
            harm_val,
            out_p.map_or(op_def, NodeId),
            out_n.map_or(on_def, NodeId),
        )
        .with_hb_config(hb)
        .with_output_sideband(output_sideband.unwrap_or(osb_def))
        .with_temp_k(temp_k)
        .with_f_floor(f_floor);
        cfg.input_source = input_source.or(isrc_def);
        cfg.input_sideband = input_sideband.unwrap_or(isb_def);
        cfg.image_sideband = image_sideband.or(imgsb_def);
        cfg.r_source = r_source.or(rs_def);
        cfg.r_source_element = r_source_element;
        let plan = HbPnoisePlan::compile(self.net()?, &cfg).map_err(map_error)?;
        Ok(PyHbPnoisePlan { plan })
    }

    /// Compiles an autonomous oscillator PPV phase-noise plan from `.pss` directive.
    #[pyo3(signature = (
        f0_hint=None,
        harmonics=None,
        phase_unknown=None,
        t_stop=None,
        n_steps=4096usize,
        kick_node=None,
        kick_v=5e-3,
        temp_k=300.15,
        f_floor=1e-3,
        supply_sources=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn compile_autonomous_pnoise_plan(
        &mut self,
        f0_hint: Option<f64>,
        harmonics: Option<usize>,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: usize,
        kick_node: Option<u32>,
        kick_v: f64,
        temp_k: f64,
        f_floor: f64,
        supply_sources: Option<Vec<usize>>,
    ) -> PyResult<PyAutonomousPnoisePlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Pss {
                f0_hint,
                harmonics,
                phase_node,
            } => Some((*f0_hint, *harmonics, *phase_node)),
            _ => None,
        });
        let deck_net = self.net()?;
        let (f0_val, harm_val, phase_node_def) = match (f0_hint, harmonics, deck) {
            (Some(f), Some(h), _) => (f, h, None),
            (None, None, Some(d)) => d,
            (Some(f), None, Some(d)) => (f, d.1, d.2),
            (None, Some(h), Some(d)) => (d.0, h, d.2),
            _ => return Err(value(
                "compile_autonomous_pnoise_plan needs f0_hint and harmonics or `.pss` directive",
            )),
        };
        let pu_def =
            phase_node_def.and_then(|nid| deck_net.net().node_unknown(nid).map(|u| u as u32));
        let mut auto_cfg = AutonomousHbConfig::new(f0_val, harm_val);
        auto_cfg.phase_unknown = phase_unknown.or(pu_def);
        auto_cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps,
            kick_node,
            kick_v,
        };
        let mut cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
            .with_temp_k(temp_k)
            .with_f_floor(f_floor);
        if let Some(sups) = supply_sources {
            cfg = cfg.with_supply_sources(sups);
        }
        let plan = AutonomousPnoisePlan::compile(deck_net, &cfg).map_err(map_error)?;
        Ok(PyAutonomousPnoisePlan { plan })
    }
}

/// Parses a SPICE `.cir` deck.
#[pyfunction]
#[pyo3(signature = (text, symbolic_params=None, temp_k=300.15))]
pub fn parse_spice(
    text: &str,
    symbolic_params: Option<Vec<String>>,
    temp_k: f64,
) -> PyResult<PySpiceCircuit> {
    let config = zym_circuit::spice::SpiceParseConfig {
        symbolic_params: symbolic_params.unwrap_or_default(),
        temp_k,
        ..Default::default()
    };
    let circuit = zym_circuit::spice::parse_spice(text, &config)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PySpiceCircuit::from_circuit(circuit))
}

// ----------------------------------------------------------------------
// NoisePlan
// ----------------------------------------------------------------------

/// A compiled `.noise` analysis with the O(1) coupled DC→noise adjoint.
#[pyclass(name = "NoisePlan", module = "zym")]
pub struct PyNoisePlan {
    pub(crate) plan: NoisePlan,
}

#[pymethods]
impl PyNoisePlan {
    #[getter]
    fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[getter]
    fn noise_source_names(&self) -> Vec<String> {
        self.plan
            .noise_source_names()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    #[getter]
    fn num_params(&self) -> usize {
        self.plan.num_params()
    }

    #[getter]
    fn param_names(&self) -> Vec<String> {
        self.plan.param_names().to_vec()
    }

    #[getter]
    fn num_unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    /// Forward `.noise`: returns `(onoise, inoise, gain)` flat
    /// `[corner * n_freq + k]` lists (`V^2/Hz`, `V^2/Hz`, `|H|`).
    #[pyo3(signature = (corners, n_corners, freqs, mode="auto"))]
    fn solve_noise(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        freqs: Vec<f64>,
        mode: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let simd = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (onoise, inoise, gain, _) = py
            .detach(|| {
                self.plan
                    .solve_noise(&corners, n_corners, &freqs, &cfg, simd)
            })
            .map_err(map_error)?;
        Ok((onoise, inoise, gain))
    }

    /// Exact VJP of a real loss over the `.noise` outputs. Returns
    /// `(onoise, inoise, gain, grads)`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (corners, n_corners, freqs, onoise_cot, inoise_cot, *, gain_cot=None, mode="auto"))]
    fn solve_noise_vjp(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        freqs: Vec<f64>,
        onoise_cot: Vec<f64>,
        inoise_cot: Vec<f64>,
        gain_cot: Option<Vec<f64>>,
        mode: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let simd = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let len = n_corners * freqs.len();
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut gain = vec![0.0; len];
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        py.detach(|| {
            self.plan.solve_noise_vjp_into(
                &corners,
                n_corners,
                &freqs,
                &onoise_cot,
                &inoise_cot,
                gain_cot.as_deref(),
                &mut onoise,
                &mut inoise,
                &mut gain,
                &mut grads,
                &cfg,
                simd,
            )
        })
        .map_err(map_error)?;
        Ok((onoise, inoise, gain, grads))
    }

    /// Exact VJP of the band-integrated RMS output / input-referred noise.
    /// Returns `(rms, onoise, inoise, grads)`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (corners, n_corners, freqs, *, input_referred=false, mode="auto"))]
    fn solve_integrated_noise_vjp(
        &self,
        py: Python<'_>,
        corners: Vec<f64>,
        n_corners: usize,
        freqs: Vec<f64>,
        input_referred: bool,
        mode: &str,
    ) -> PyResult<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>)> {
        let simd = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let len = n_corners * freqs.len();
        let mut rms = vec![0.0; n_corners];
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut device = vec![0.0; n_corners * self.plan.num_noise_sources()];
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        py.detach(|| {
            self.plan.solve_integrated_noise_vjp_into(
                &corners,
                n_corners,
                &freqs,
                input_referred,
                &mut rms,
                &mut onoise,
                &mut inoise,
                &mut device,
                &mut grads,
                &cfg,
                simd,
            )
        })
        .map_err(map_error)?;
        Ok((rms, onoise, inoise, grads))
    }
}
