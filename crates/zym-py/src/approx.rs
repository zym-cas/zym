//! Python bindings for Batch A1 Numerical-Guided Textbook Symbolic Approximation Engine.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict};
use zym_circuit::approx::{
    approx_analog_ic as rs_approx_analog_ic,
    approx_analog_ic_from_plans as rs_approx_analog_ic_from_plans,
    approx_loop_stability as rs_approx_loop_stability,
    approx_loop_stability_from_plan as rs_approx_loop_stability_from_plan,
    approx_osc_leeson as rs_approx_osc_leeson,
    approx_osc_leeson_from_plan as rs_approx_osc_leeson_from_plan,
    approx_power_ssa as rs_approx_power_ssa,
    approx_power_ssa_from_plan as rs_approx_power_ssa_from_plan,
    approx_rf_iip3 as rs_approx_rf_iip3, approx_rf_iip3_from_plan as rs_approx_rf_iip3_from_plan,
    approx_switched_cap as rs_approx_switched_cap,
    approx_switched_cap_from_plans as rs_approx_switched_cap_from_plans,
    extract_device_taylor3_at_dc as rs_extract_device_taylor3_at_dc,
    size_analog_ic as rs_size_analog_ic, size_analog_ic_from_plans as rs_size_analog_ic_from_plans,
    size_osc_leeson as rs_size_osc_leeson,
    size_osc_leeson_from_plan as rs_size_osc_leeson_from_plan,
    size_power_converter as rs_size_power_converter,
    size_power_converter_from_plan as rs_size_power_converter_from_plan,
    size_rf_iip3 as rs_size_rf_iip3, size_rf_iip3_from_plan as rs_size_rf_iip3_from_plan,
    AnalogIcApproxResult, AnalogIcRequest, AnalogIcSizingRequest, ApproxConfig, ApproxReport,
    DesignVar, DroppedTerm, LoopStabilityApproxResult, LoopStabilityRequest, OscLeesonApproxResult,
    OscLeesonRequest, OscSizingRequest, PelgromParams, PowerSizingRequest, PowerSsaApproxResult,
    PowerSsaRequest, RfDriveConvention, RfIip3ApproxResult, RfIip3Request, RfIip3SizingRequest,
    SensitivityEntry, SizingConfig, SizingMetricResult, SizingResult, SpecSense, SpecTarget,
    SwitchedCapApproxResult, SwitchedCapRequest, SymbolLevel, SymbolicInitStep, VarScale,
};
use zym_circuit::{
    AutoStartup, AutonomousHbConfig, AutonomousHbSummary, AutonomousPnoiseConfig,
    AutonomousPnoiseResult, AutonomousPnoiseSummary, NodeId,
};

use crate::circuit::{
    hb_config, input_f64s, map_error, parse_two_tone_sources_net, parse_two_tone_truncation,
    shooting_pss_config, two_tone_hb_config, PyAutonomousPnoisePlan, PyCoupledDcAcAdjointPlan,
    PyHbPacPlan, PyHbPnoisePlan, PyNoisePlan, PyNonlinearDcPlan, PyNonlinearNetlist,
    PyShootingPssPlan, PyTwoToneHbPlan,
};
use crate::context::CtxState;
use crate::error::value;
use crate::expr::PyExpr;

fn parse_symbol_level(s: &str) -> PyResult<SymbolLevel> {
    match s.to_ascii_lowercase().as_str() {
        "small_signal" | "small-signal" | "smallsignal" => Ok(SymbolLevel::SmallSignal),
        "physical" => Ok(SymbolLevel::Physical),
        _ => Err(value(format!(
            "symbol_level must be 'small_signal' or 'physical', got {s}"
        ))),
    }
}

fn parse_drive_convention(drive: &str, r_ref: f64) -> PyResult<RfDriveConvention> {
    match drive.to_ascii_lowercase().as_str() {
        "direct_voltage" | "direct" | "voltage" => Ok(RfDriveConvention::DirectVoltage { r_ref }),
        "series_matched" | "matched" | "available" => {
            Ok(RfDriveConvention::SeriesMatched { r_s: r_ref })
        }
        _ => Err(value(format!(
            "drive must be 'direct_voltage' or 'series_matched', got {drive}"
        ))),
    }
}

/// Configuration controlling error budgets, complexity caps, and symbolic style.
#[pyclass(name = "ApproxConfig", module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyApproxConfig {
    pub(crate) inner: ApproxConfig,
}

#[pymethods]
impl PyApproxConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_rel_error=0.05,
        max_err_db=Some(0.5),
        max_err_deg=Some(3.0),
        sbg_error_fraction=0.5,
        max_reduced_nodes=10,
        max_symbolic_terms=512,
        max_contributors=6,
        symbol_level="small_signal",
        fold_parallel=true,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_rel_error: f64,
        max_err_db: Option<f64>,
        max_err_deg: Option<f64>,
        sbg_error_fraction: f64,
        max_reduced_nodes: usize,
        max_symbolic_terms: usize,
        max_contributors: usize,
        symbol_level: &str,
        fold_parallel: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ApproxConfig {
                max_rel_error,
                max_err_db,
                max_err_deg,
                sbg_error_fraction,
                max_reduced_nodes,
                max_symbolic_terms,
                max_contributors,
                symbol_level: parse_symbol_level(symbol_level)?,
                fold_parallel,
            },
        })
    }

    #[getter]
    fn max_rel_error(&self) -> f64 {
        self.inner.max_rel_error
    }

    #[setter]
    fn set_max_rel_error(&mut self, v: f64) {
        self.inner.max_rel_error = v;
    }

    #[getter]
    fn max_err_db(&self) -> Option<f64> {
        self.inner.max_err_db
    }

    #[setter]
    fn set_max_err_db(&mut self, v: Option<f64>) {
        self.inner.max_err_db = v;
    }

    #[getter]
    fn max_err_deg(&self) -> Option<f64> {
        self.inner.max_err_deg
    }

    #[setter]
    fn set_max_err_deg(&mut self, v: Option<f64>) {
        self.inner.max_err_deg = v;
    }

    #[getter]
    fn sbg_error_fraction(&self) -> f64 {
        self.inner.sbg_error_fraction
    }

    #[setter]
    fn set_sbg_error_fraction(&mut self, v: f64) {
        self.inner.sbg_error_fraction = v;
    }

    #[getter]
    fn max_reduced_nodes(&self) -> usize {
        self.inner.max_reduced_nodes
    }

    #[setter]
    fn set_max_reduced_nodes(&mut self, v: usize) {
        self.inner.max_reduced_nodes = v;
    }

    #[getter]
    fn max_symbolic_terms(&self) -> usize {
        self.inner.max_symbolic_terms
    }

    #[setter]
    fn set_max_symbolic_terms(&mut self, v: usize) {
        self.inner.max_symbolic_terms = v;
    }

    #[getter]
    fn max_contributors(&self) -> usize {
        self.inner.max_contributors
    }

    #[setter]
    fn set_max_contributors(&mut self, v: usize) {
        self.inner.max_contributors = v;
    }

    #[getter]
    fn symbol_level(&self) -> &'static str {
        self.inner.symbol_level.name()
    }

    #[setter]
    fn set_symbol_level(&mut self, v: &str) -> PyResult<()> {
        self.inner.symbol_level = parse_symbol_level(v)?;
        Ok(())
    }

    #[getter]
    fn fold_parallel(&self) -> bool {
        self.inner.fold_parallel
    }

    #[setter]
    fn set_fold_parallel(&mut self, v: bool) {
        self.inner.fold_parallel = v;
    }
}

/// Process Pelgrom mismatch constants (`A_VT` in `V*m`, `A_beta` in `m`).
#[pyclass(name = "PelgromParams", module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyPelgromParams {
    pub(crate) inner: PelgromParams,
}

#[pymethods]
impl PyPelgromParams {
    #[new]
    #[pyo3(signature = (a_vt_n=5.0e-9, a_beta_n=1.0e-8, a_vt_p=5.0e-9, a_beta_p=1.0e-8))]
    fn new(a_vt_n: f64, a_beta_n: f64, a_vt_p: f64, a_beta_p: f64) -> Self {
        Self {
            inner: PelgromParams {
                a_vt_n,
                a_beta_n,
                a_vt_p,
                a_beta_p,
            },
        }
    }

    #[getter]
    fn a_vt_n(&self) -> f64 {
        self.inner.a_vt_n
    }

    #[setter]
    fn set_a_vt_n(&mut self, v: f64) {
        self.inner.a_vt_n = v;
    }

    #[getter]
    fn a_beta_n(&self) -> f64 {
        self.inner.a_beta_n
    }

    #[setter]
    fn set_a_beta_n(&mut self, v: f64) {
        self.inner.a_beta_n = v;
    }

    #[getter]
    fn a_vt_p(&self) -> f64 {
        self.inner.a_vt_p
    }

    #[setter]
    fn set_a_vt_p(&mut self, v: f64) {
        self.inner.a_vt_p = v;
    }

    #[getter]
    fn a_beta_p(&self) -> f64 {
        self.inner.a_beta_p
    }

    #[setter]
    fn set_a_beta_p(&mut self, v: f64) {
        self.inner.a_beta_p = v;
    }
}

/// Sensitivity/share ranking entry for one device or circuit element.
#[pyclass(name = "SensitivityEntry", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PySensitivityEntry {
    inner: SensitivityEntry,
}

#[pymethods]
impl PySensitivityEntry {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn normalized_sensitivity(&self) -> f64 {
        self.inner.normalized_sensitivity
    }

    #[getter]
    fn kept(&self) -> bool {
        self.inner.kept
    }
}

/// Record of one element, node, or additive monomial pruned during approximation.
#[pyclass(name = "DroppedTerm", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyDroppedTerm {
    inner: DroppedTerm,
}

#[pymethods]
impl PyDroppedTerm {
    #[getter]
    fn description(&self) -> &str {
        &self.inner.description
    }

    #[getter]
    fn stage(&self) -> &'static str {
        self.inner.stage.name()
    }

    #[getter]
    fn estimated_impact(&self) -> f64 {
        self.inner.estimated_impact
    }
}

/// Certified symbolic approximation report for a single circuit metric/formula.
#[pyclass(name = "ApproxReport", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyApproxReport {
    ctx: Arc<CtxState>,
    raw: ApproxReport,
}

impl PyApproxReport {
    fn from_raw(ctx: &Arc<CtxState>, raw: ApproxReport) -> Self {
        Self {
            ctx: Arc::clone(ctx),
            raw,
        }
    }
}

#[pymethods]
impl PyApproxReport {
    #[getter]
    fn formula(&self) -> PyExpr {
        PyExpr::new(Arc::clone(&self.ctx), self.raw.formula)
    }

    #[getter]
    fn latex(&self) -> &str {
        &self.raw.latex
    }

    fn _repr_latex_(&self) -> String {
        format!("$${}$$", self.raw.latex)
    }

    #[getter]
    fn rel_error(&self) -> f64 {
        self.raw.rel_error
    }

    #[getter]
    fn err_db(&self) -> Option<f64> {
        self.raw.err_db
    }

    #[getter]
    fn err_deg(&self) -> Option<f64> {
        self.raw.err_deg
    }

    #[getter]
    fn oracle_value(&self) -> f64 {
        self.raw.oracle_value
    }

    #[getter]
    fn approx_value(&self) -> f64 {
        self.raw.approx_value
    }

    #[getter]
    fn active_regime(&self) -> String {
        self.raw.active_regime.tag()
    }

    #[getter]
    fn regime_margin(&self) -> Option<f64> {
        self.raw.regime_margin
    }

    #[getter]
    fn certified(&self) -> bool {
        self.raw.certified
    }

    #[getter]
    fn symbol_bindings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, val) in &self.raw.symbol_bindings {
            d.set_item(name, *val)?;
        }
        Ok(d)
    }

    #[getter]
    fn sensitivity_ranking(&self) -> Vec<PySensitivityEntry> {
        self.raw
            .sensitivity_ranking
            .iter()
            .cloned()
            .map(|inner| PySensitivityEntry { inner })
            .collect()
    }

    #[getter]
    fn dropped_terms(&self) -> Vec<PyDroppedTerm> {
        self.raw
            .dropped_terms
            .iter()
            .cloned()
            .map(|inner| PyDroppedTerm { inner })
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "ApproxReport(certified={}, regime='{}', rel_error={:.3e}, latex={:?})",
            self.raw.certified,
            self.raw.active_regime.tag(),
            self.raw.rel_error,
            self.raw.latex
        )
    }
}

/// Composite result for Template ① (Analog IC small-signal, poles/zeros, noise, mismatch).
#[pyclass(
    name = "AnalogIcApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyAnalogIcApproxResult {
    ctx: Arc<CtxState>,
    raw: AnalogIcApproxResult,
}

#[pymethods]
impl PyAnalogIcApproxResult {
    #[getter]
    fn dc_gain(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.dc_gain.clone())
    }

    #[getter]
    fn transfer(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.transfer.clone())
    }

    #[getter]
    fn dominant_poles(&self) -> Vec<PyApproxReport> {
        self.raw
            .dominant_poles
            .iter()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    #[getter]
    fn dominant_zeros(&self) -> Vec<PyApproxReport> {
        self.raw
            .dominant_zeros
            .iter()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    #[getter]
    fn inoise_psd(&self) -> Option<PyApproxReport> {
        self.raw
            .inoise_psd
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn offset_variance(&self) -> Option<PyApproxReport> {
        self.raw
            .offset_variance
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }
}

/// Composite result for Template ② (Hard-switching power converter SSA, RHP zero & ripple).
#[pyclass(
    name = "PowerSsaApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyPowerSsaApproxResult {
    ctx: Arc<CtxState>,
    raw: PowerSsaApproxResult,
}

#[pymethods]
impl PyPowerSsaApproxResult {
    #[getter]
    fn conversion_ratio(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.conversion_ratio.clone())
    }

    #[getter]
    fn control_to_output(&self) -> Option<PyApproxReport> {
        self.raw
            .control_to_output
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn rhp_zero(&self) -> Option<PyApproxReport> {
        self.raw
            .rhp_zero
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn inductor_ripple(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.inductor_ripple.clone())
    }

    #[getter]
    fn output_ripple(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.output_ripple.clone())
    }

    #[getter]
    fn inductor_ripples(&self) -> Vec<(String, PyApproxReport)> {
        self.raw
            .inductor_ripples
            .iter()
            .map(|(name, rep)| {
                (
                    name.clone(),
                    PyApproxReport::from_raw(&self.ctx, rep.clone()),
                )
            })
            .collect()
    }

    #[getter]
    fn state_count(&self) -> usize {
        self.raw.state_count
    }
}

/// Composite result for Template ④ (Closed-loop Tian stability: loop gain, UGF, PM & GM).
#[pyclass(
    name = "LoopStabilityApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyLoopStabilityApproxResult {
    ctx: Arc<CtxState>,
    raw: LoopStabilityApproxResult,
}

#[pymethods]
impl PyLoopStabilityApproxResult {
    #[getter]
    fn loop_gain(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.loop_gain.clone())
    }

    #[getter]
    fn dc_loop_gain(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.dc_loop_gain.clone())
    }

    #[getter]
    fn ugf_hz(&self) -> Option<PyApproxReport> {
        self.raw
            .ugf_hz
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn phase_margin_deg(&self) -> Option<PyApproxReport> {
        self.raw
            .phase_margin_deg
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn gain_margin_db(&self) -> Option<PyApproxReport> {
        self.raw
            .gain_margin_db
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn dominant_poles(&self) -> Vec<PyApproxReport> {
        self.raw
            .dominant_poles
            .iter()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    #[getter]
    fn dominant_zeros(&self) -> Vec<PyApproxReport> {
        self.raw
            .dominant_zeros
            .iter()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    #[getter]
    fn bidirectional_used(&self) -> bool {
        self.raw.bidirectional_used
    }

    #[getter]
    fn reverse_ratio(&self) -> f64 {
        self.raw.reverse_ratio
    }

    fn _repr_latex_(&self) -> String {
        format!("$${}$$", self.raw.loop_gain.latex)
    }
}

/// Composite result for Template ⑤ (Switched-capacitor z-domain H(z), R_eq & kT/C noise).
#[pyclass(
    name = "SwitchedCapApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PySwitchedCapApproxResult {
    ctx: Arc<CtxState>,
    raw: SwitchedCapApproxResult,
}

#[pymethods]
impl PySwitchedCapApproxResult {
    #[getter]
    fn transfer_z(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.transfer_z.clone())
    }

    #[getter]
    fn dc_gain(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.dc_gain.clone())
    }

    #[getter]
    fn eq_resistance(&self) -> Option<PyApproxReport> {
        self.raw
            .eq_resistance
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn ktc_noise_var(&self) -> Option<PyApproxReport> {
        self.raw
            .ktc_noise_var
            .as_ref()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
    }

    #[getter]
    fn settling_ratio(&self) -> f64 {
        self.raw.settling_ratio
    }

    fn _repr_latex_(&self) -> String {
        format!("$${}$$", self.raw.transfer_z.latex)
    }
}

/// Composite result for Template ③A (Autonomous oscillator Leeson phase noise).
#[pyclass(
    name = "OscLeesonApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyOscLeesonApproxResult {
    ctx: Arc<CtxState>,
    raw: OscLeesonApproxResult,
}

#[pymethods]
impl PyOscLeesonApproxResult {
    #[getter]
    fn phase_noise(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.phase_noise.clone())
    }

    #[getter]
    fn f0(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.f0.clone())
    }

    #[getter]
    fn q_loaded(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.q_loaded.clone())
    }

    #[getter]
    fn excess_noise_factor(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.excess_noise_factor.clone())
    }
}

/// Composite result for Template ③B (Two-tone RF 3rd-order weak-nonlinearity IIP3).
#[pyclass(
    name = "RfIip3ApproxResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PyRfIip3ApproxResult {
    ctx: Arc<CtxState>,
    raw: RfIip3ApproxResult,
}

#[pymethods]
impl PyRfIip3ApproxResult {
    #[getter]
    fn iip3_v(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.iip3_v.clone())
    }

    #[getter]
    fn iip3_dbm(&self) -> PyApproxReport {
        PyApproxReport::from_raw(&self.ctx, self.raw.iip3_dbm.clone())
    }

    #[getter]
    fn g1(&self) -> f64 {
        self.raw.g1
    }

    #[getter]
    fn g2(&self) -> f64 {
        self.raw.g2
    }

    #[getter]
    fn g3(&self) -> f64 {
        self.raw.g3
    }

    #[getter]
    fn pass2_feedback_active(&self) -> bool {
        self.raw.pass2_feedback_active
    }
}

fn opt_f64_vec<'a>(obj: Option<&'a Bound<'a, PyAny>>) -> PyResult<Vec<f64>> {
    match obj {
        Some(o) if !o.is_none() => Ok(input_f64s(o)?.into_owned()),
        _ => Ok(Vec::new()),
    }
}

/// One-shot Template ① analog IC small-signal, noise, mismatch & dominant poles/zeros.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    out_p,
    out_n=0,
    *,
    params=None,
    input_source=None,
    omegas=None,
    spot_freq_hz=1.0e3,
    pelgrom=None,
    temp_k=300.15,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_analog_ic(
    netlist: &PyNonlinearNetlist,
    out_p: u32,
    out_n: u32,
    params: Option<&Bound<'_, PyAny>>,
    input_source: Option<usize>,
    omegas: Option<&Bound<'_, PyAny>>,
    spot_freq_hz: f64,
    pelgrom: Option<PyRef<'_, PyPelgromParams>>,
    temp_k: f64,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyAnalogIcApproxResult> {
    let params_vec = opt_f64_vec(params)?;
    let omegas_vec = opt_f64_vec(omegas)?;
    let mut req = AnalogIcRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.omegas = &omegas_vec;
    req.spot_freq_hz = spot_freq_hz;
    req.pelgrom = pelgrom.map(|p| p.inner);
    req.temp_k = temp_k;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_analog_ic(&out_arena, &netlist.net, &req).map_err(map_error)?;
    Ok(PyAnalogIcApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-state Template ① fast path reusing `NonlinearDcPlan`, `dc_x`, and optional `NoisePlan`.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    dc_plan,
    dc_x,
    out_p,
    out_n=0,
    *,
    noise_plan=None,
    params=None,
    input_source=None,
    omegas=None,
    spot_freq_hz=1.0e3,
    pelgrom=None,
    temp_k=300.15,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_analog_ic_from_plans(
    netlist: &PyNonlinearNetlist,
    dc_plan: &PyNonlinearDcPlan,
    dc_x: &Bound<'_, PyAny>,
    out_p: u32,
    out_n: u32,
    noise_plan: Option<PyRef<'_, PyNoisePlan>>,
    params: Option<&Bound<'_, PyAny>>,
    input_source: Option<usize>,
    omegas: Option<&Bound<'_, PyAny>>,
    spot_freq_hz: f64,
    pelgrom: Option<PyRef<'_, PyPelgromParams>>,
    temp_k: f64,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyAnalogIcApproxResult> {
    let dc_x_buf = input_f64s(dc_x)?;
    let params_vec = opt_f64_vec(params)?;
    let omegas_vec = opt_f64_vec(omegas)?;
    let mut req = AnalogIcRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.omegas = &omegas_vec;
    req.spot_freq_hz = spot_freq_hz;
    req.pelgrom = pelgrom.map(|p| p.inner);
    req.temp_k = temp_k;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_analog_ic_from_plans(
        &out_arena,
        &netlist.net,
        &dc_plan.plan,
        &dc_x_buf,
        noise_plan.as_deref().map(|p| &p.plan),
        &req,
    )
    .map_err(map_error)?;
    Ok(PyAnalogIcApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Template ② power converter SSA, RHP zero & ripple approximation.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    period,
    out_p,
    out_n=0,
    *,
    steps_per_period=128,
    min_edge_steps=4,
    extra_breakpoints=None,
    method="trap",
    rannacher_steps=2,
    pre_shoot_cycles=1,
    max_shooting_iters=30,
    abs_tol_v=1e-9,
    rel_tol_v=1e-6,
    step_max_newton_iters=200,
    step_abs_tol_i=1e-11,
    gmin=1e-12,
    dc_warm_start=true,
    linear_solver="auto",
    gmres_restart=30,
    gmres_tol=1e-9,
    gmres_max_iters=120,
    mode="auto",
    input_source=None,
    inductor_elem=None,
    duty_cycle=None,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_power_ssa(
    netlist: &PyNonlinearNetlist,
    period: f64,
    out_p: u32,
    out_n: u32,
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
    input_source: Option<usize>,
    inductor_elem: Option<usize>,
    duty_cycle: Option<f64>,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyPowerSsaApproxResult> {
    let pss_cfg = shooting_pss_config(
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
    let params_vec = opt_f64_vec(params)?;
    let mut req = PowerSsaRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.inductor_elem = inductor_elem;
    req.duty_cycle = duty_cycle;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_power_ssa(&out_arena, &netlist.net, &pss_cfg, &req).map_err(map_error)?;
    Ok(PyPowerSsaApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-state Template ② fast path reusing `ShootingPssPlan` and converged `traj`.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    plan,
    traj,
    out_p,
    out_n=0,
    *,
    input_source=None,
    inductor_elem=None,
    duty_cycle=None,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_power_ssa_from_plan(
    netlist: &PyNonlinearNetlist,
    plan: &PyShootingPssPlan,
    traj: &Bound<'_, PyAny>,
    out_p: u32,
    out_n: u32,
    input_source: Option<usize>,
    inductor_elem: Option<usize>,
    duty_cycle: Option<f64>,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyPowerSsaApproxResult> {
    let traj_buf = input_f64s(traj)?;
    let params_vec = opt_f64_vec(params)?;
    let mut req = PowerSsaRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.inductor_elem = inductor_elem;
    req.duty_cycle = duty_cycle;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_power_ssa_from_plan(&out_arena, &netlist.net, &plan.plan, &traj_buf, &req)
        .map_err(map_error)?;
    Ok(PyPowerSsaApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Template ③A autonomous oscillator Leeson phase noise approximation.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    f0_hint,
    harmonics,
    *,
    tank_p=None,
    tank_n=None,
    offsets_hz=None,
    params=None,
    phase_unknown=None,
    t_stop=None,
    n_steps=4096,
    kick_node=None,
    kick_v=5e-3,
    f0_guess=None,
    x_init=None,
    max_iters=60,
    abs_tol_i=1e-12,
    abs_tol_v=1e-11,
    rel_tol_v=1e-11,
    min_amplitude=1e-4,
    temp_k=300.15,
    f_floor=1e-3,
    supply_sources=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_osc_leeson(
    netlist: &PyNonlinearNetlist,
    f0_hint: f64,
    harmonics: usize,
    tank_p: Option<u32>,
    tank_n: Option<u32>,
    offsets_hz: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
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
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyOscLeesonApproxResult> {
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
    let mut pnoise_cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
        .with_temp_k(temp_k)
        .with_f_floor(f_floor);
    if let Some(sups) = supply_sources {
        pnoise_cfg = pnoise_cfg.with_supply_sources(sups);
    }

    let offsets_vec = opt_f64_vec(offsets_hz)?;
    let params_vec = opt_f64_vec(params)?;
    let mut req = OscLeesonRequest::new(&offsets_vec, &params_vec);
    req.tank_p = tank_p.map(NodeId);
    req.tank_n = tank_n.map(NodeId);
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw =
        rs_approx_osc_leeson(&out_arena, &netlist.net, &pnoise_cfg, &req).map_err(map_error)?;
    Ok(PyOscLeesonApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

fn extract_auto_pnoise_result(obj: &Bound<'_, PyAny>) -> PyResult<AutonomousPnoiseResult> {
    let d = obj.cast::<PyDict>().map_err(|_| {
        value("pnoise_res must be the dict returned by AutonomousPnoisePlan.solve_single")
    })?;
    let get_f64 = |k: &str| -> PyResult<f64> {
        d.get_item(k)?
            .ok_or_else(|| value(format!("pnoise_res dict missing '{k}'")))?
            .extract()
    };
    let get_vec = |k: &str| -> PyResult<Vec<f64>> {
        let item = d
            .get_item(k)?
            .ok_or_else(|| value(format!("pnoise_res dict missing '{k}'")))?;
        Ok(input_f64s(&item)?.into_owned())
    };
    let summary = AutonomousPnoiseSummary {
        hb: AutonomousHbSummary {
            f_osc_hz: get_f64("f_osc_hz")?,
            omega0: get_f64("omega0")?,
            phase_unknown: d
                .get_item("phase_unknown")?
                .ok_or_else(|| value("pnoise_res missing 'phase_unknown'"))?
                .extract()?,
            iterations: d
                .get_item("iterations")?
                .ok_or_else(|| value("pnoise_res missing 'iterations'"))?
                .extract()?,
            residual_inf: get_f64("residual_inf")?,
            converged: d
                .get_item("converged")?
                .ok_or_else(|| value("pnoise_res missing 'converged'"))?
                .extract()?,
        },
        ppv_norm_c: get_f64("ppv_norm_c")?,
        f_corner_1f3_hz: get_f64("f_corner_1f3_hz")?,
        p_dc_w: get_f64("p_dc_w")?,
        ppv_null_residual: get_f64("ppv_null_residual")?,
        biortho_error: get_f64("biortho_error")?,
    };
    let device_names: Vec<String> = d
        .get_item("device_names")?
        .ok_or_else(|| value("pnoise_res missing 'device_names'"))?
        .extract()?;
    Ok(AutonomousPnoiseResult {
        summary,
        spectrum: get_vec("spectrum")?,
        offsets_hz: get_vec("offsets_hz")?,
        pn_linear: get_vec("pn_linear")?,
        dbc_per_hz: get_vec("dbc_per_hz")?,
        white_dbc_per_hz: get_vec("white_dbc_per_hz")?,
        flicker_dbc_per_hz: get_vec("flicker_dbc_per_hz")?,
        fom_db: get_vec("fom_db")?,
        device_pn: get_vec("device_pn")?,
        device_names,
    })
}

/// Borrowed-state Template ③A fast path reusing `AutonomousPnoisePlan` and its `solve_single` dict.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    plan,
    pnoise_res,
    *,
    tank_p=None,
    tank_n=None,
    offsets_hz=None,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_osc_leeson_from_plan(
    netlist: &PyNonlinearNetlist,
    plan: &PyAutonomousPnoisePlan,
    pnoise_res: &Bound<'_, PyAny>,
    tank_p: Option<u32>,
    tank_n: Option<u32>,
    offsets_hz: Option<&Bound<'_, PyAny>>,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyOscLeesonApproxResult> {
    let res = extract_auto_pnoise_result(pnoise_res)?;
    let offsets_vec = opt_f64_vec(offsets_hz)?;
    let offsets_slice = if offsets_vec.is_empty() {
        res.offsets_hz.as_slice()
    } else {
        offsets_vec.as_slice()
    };
    let params_vec = opt_f64_vec(params)?;
    let mut req = OscLeesonRequest::new(offsets_slice, &params_vec);
    req.tank_p = tank_p.map(NodeId);
    req.tank_n = tank_n.map(NodeId);
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_osc_leeson_from_plan(&out_arena, &netlist.net, &plan.plan, &res, &req)
        .map_err(map_error)?;
    Ok(PyOscLeesonApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Template ③B RF 3rd-order weak-nonlinearity IIP3 approximation.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    out_node,
    load_resistance,
    f1,
    f2,
    tone_sources,
    *,
    truncation="diamond",
    order=5,
    h1=None,
    h2=None,
    n_samples_1=None,
    n_samples_2=None,
    max_iters=60,
    abs_tol_v=1e-11,
    rel_tol_v=1e-9,
    abs_tol_i=1e-12,
    max_step_v=2.0,
    gmin=1e-12,
    dc_warm_start=true,
    enable_continuation=true,
    gmres_restart=40,
    gmres_tol=1e-9,
    gmres_max_iters=120,
    mode="auto",
    out_n=0,
    input_source=None,
    drive="direct_voltage",
    r_ref=50.0,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_rf_iip3(
    netlist: &mut PyNonlinearNetlist,
    out_node: u32,
    load_resistance: f64,
    f1: f64,
    f2: f64,
    tone_sources: &Bound<'_, PyAny>,
    truncation: &str,
    order: usize,
    h1: Option<usize>,
    h2: Option<usize>,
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
    out_n: u32,
    input_source: Option<usize>,
    drive: &str,
    r_ref: f64,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyRfIip3ApproxResult> {
    let trunc = parse_two_tone_truncation(truncation, order, h1, h2)?;
    let sources = parse_two_tone_sources_net(&netlist.ctx, &mut netlist.net, tone_sources)?;
    let hb_cfg = two_tone_hb_config(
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
    let conv = parse_drive_convention(drive, r_ref)?;
    let params_vec = opt_f64_vec(params)?;
    let mut req = RfIip3Request::new(NodeId(out_node), load_resistance, conv, &params_vec);
    req.out_n = NodeId(out_n);
    req.input_source = input_source;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_rf_iip3(&out_arena, &netlist.net, &hb_cfg, &req).map_err(map_error)?;
    Ok(PyRfIip3ApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-state Template ③B fast path reusing `TwoToneHbPlan` and solved `spectrum`.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    plan,
    spectrum,
    out_node,
    load_resistance,
    *,
    out_n=0,
    input_source=None,
    drive="direct_voltage",
    r_ref=50.0,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_rf_iip3_from_plan(
    netlist: &PyNonlinearNetlist,
    plan: &PyTwoToneHbPlan,
    spectrum: &Bound<'_, PyAny>,
    out_node: u32,
    load_resistance: f64,
    out_n: u32,
    input_source: Option<usize>,
    drive: &str,
    r_ref: f64,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyRfIip3ApproxResult> {
    let spec_buf = input_f64s(spectrum)?;
    let conv = parse_drive_convention(drive, r_ref)?;
    let params_vec = opt_f64_vec(params)?;
    let mut req = RfIip3Request::new(NodeId(out_node), load_resistance, conv, &params_vec);
    req.out_n = NodeId(out_n);
    req.input_source = input_source;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_rf_iip3_from_plan(&out_arena, &netlist.net, &plan.plan, &spec_buf, &req)
        .map_err(map_error)?;
    Ok(PyRfIip3ApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Evaluates zero-alloc 3rd-order Taylor coefficients `[I0, g1, g2, g3]` at DC.
#[pyfunction]
#[pyo3(signature = (netlist, dev_idx, dc_x, params=None, ctrl_port_idx=0))]
pub(crate) fn extract_device_taylor3_at_dc(
    netlist: &PyNonlinearNetlist,
    dev_idx: usize,
    dc_x: &Bound<'_, PyAny>,
    params: Option<&Bound<'_, PyAny>>,
    ctrl_port_idx: usize,
) -> PyResult<(f64, f64, f64, f64)> {
    let dc_buf = input_f64s(dc_x)?;
    let params_vec = opt_f64_vec(params)?;
    let [i0, g1, g2, g3] =
        rs_extract_device_taylor3_at_dc(&netlist.net, dev_idx, &dc_buf, &params_vec, ctrl_port_idx)
            .map_err(map_error)?;
    Ok((i0, g1, g2, g3))
}

/// One-shot Template ④ closed-loop Tian stability approximation (`T(s)`, UGF, PM, GM).
#[pyfunction]
#[pyo3(signature = (
    netlist,
    *,
    break_elem=None,
    break_node=None,
    downstream_elems=None,
    f_min=1.0,
    f_max=1.0e9,
    n_grid=64,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_loop_stability(
    netlist: &PyNonlinearNetlist,
    break_elem: Option<usize>,
    break_node: Option<u32>,
    downstream_elems: Option<Vec<usize>>,
    f_min: f64,
    f_max: f64,
    n_grid: usize,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyLoopStabilityApproxResult> {
    let params_vec = opt_f64_vec(params)?;
    let req = LoopStabilityRequest {
        break_elem,
        break_node: break_node.map(NodeId),
        downstream_elems: downstream_elems.unwrap_or_default(),
        f_min,
        f_max,
        n_grid,
        params: &params_vec,
        config: config.map_or_else(ApproxConfig::default, |c| c.inner.clone()),
    };
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_loop_stability(&out_arena, &netlist.net, &req).map_err(map_error)?;
    Ok(PyLoopStabilityApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-state Template ④ fast path reusing `NonlinearDcPlan` and converged `dc_x`.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    dc_plan,
    dc_x,
    *,
    break_elem=None,
    break_node=None,
    downstream_elems=None,
    f_min=1.0,
    f_max=1.0e9,
    n_grid=64,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_loop_stability_from_plan(
    netlist: &PyNonlinearNetlist,
    dc_plan: &PyNonlinearDcPlan,
    dc_x: &Bound<'_, PyAny>,
    break_elem: Option<usize>,
    break_node: Option<u32>,
    downstream_elems: Option<Vec<usize>>,
    f_min: f64,
    f_max: f64,
    n_grid: usize,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PyLoopStabilityApproxResult> {
    let dc_buf = input_f64s(dc_x)?;
    let params_vec = opt_f64_vec(params)?;
    let req = LoopStabilityRequest {
        break_elem,
        break_node: break_node.map(NodeId),
        downstream_elems: downstream_elems.unwrap_or_default(),
        f_min,
        f_max,
        n_grid,
        params: &params_vec,
        config: config.map_or_else(ApproxConfig::default, |c| c.inner.clone()),
    };
    let out_arena = netlist.ctx.read()?;
    let raw =
        rs_approx_loop_stability_from_plan(&out_arena, &netlist.net, &dc_plan.plan, &dc_buf, &req)
            .map_err(map_error)?;
    Ok(PyLoopStabilityApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Template ⑤ switched-capacitor `H(z)`, `R_eq`, & `kT/C` symbolic approximation.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    in_source,
    out_p,
    out_n=0,
    f_clk=1.0e6,
    harmonics=7,
    *,
    phi1_switches=None,
    phi2_switches=None,
    f_sig_grid=None,
    temp_k=300.15,
    compute_ktc_noise=true,
    n_samples=None,
    linear_solver="auto",
    max_iters=80,
    abs_tol_v=1e-9,
    rel_tol_v=1e-8,
    abs_tol_i=1e-12,
    max_step_v=5.0,
    gmin=1e-12,
    dc_warm_start=true,
    enable_continuation=true,
    gmres_tol=1e-9,
    gmres_max_iters=64,
    mode="auto",
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_switched_cap(
    netlist: &PyNonlinearNetlist,
    in_source: usize,
    out_p: u32,
    out_n: u32,
    f_clk: f64,
    harmonics: usize,
    phi1_switches: Option<Vec<usize>>,
    phi2_switches: Option<Vec<usize>>,
    f_sig_grid: Option<&Bound<'_, PyAny>>,
    temp_k: f64,
    compute_ktc_noise: bool,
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
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PySwitchedCapApproxResult> {
    let hb_cfg = hb_config(
        f_clk,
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
    let params_vec = opt_f64_vec(params)?;
    let sig_vec = opt_f64_vec(f_sig_grid)?;
    let mut req =
        SwitchedCapRequest::new(in_source, NodeId(out_p), NodeId(out_n), f_clk, &params_vec);
    req.phi1_switches = phi1_switches.unwrap_or_default();
    req.phi2_switches = phi2_switches.unwrap_or_default();
    if !sig_vec.is_empty() {
        req.f_sig_grid = sig_vec;
    }
    req.temp_k = temp_k;
    req.compute_ktc_noise = compute_ktc_noise;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_switched_cap(&out_arena, &netlist.net, &hb_cfg, &req).map_err(map_error)?;
    Ok(PySwitchedCapApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-state Template ⑤ fast path reusing compiled `HbPacPlan` and optional `HbPnoisePlan`.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    pac_plan,
    in_source,
    out_p,
    out_n=0,
    f_clk=1.0e6,
    *,
    pnoise_plan=None,
    phi1_switches=None,
    phi2_switches=None,
    f_sig_grid=None,
    temp_k=300.15,
    compute_ktc_noise=true,
    params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn approx_switched_cap_from_plans(
    netlist: &PyNonlinearNetlist,
    pac_plan: &PyHbPacPlan,
    in_source: usize,
    out_p: u32,
    out_n: u32,
    f_clk: f64,
    pnoise_plan: Option<PyRef<'_, PyHbPnoisePlan>>,
    phi1_switches: Option<Vec<usize>>,
    phi2_switches: Option<Vec<usize>>,
    f_sig_grid: Option<&Bound<'_, PyAny>>,
    temp_k: f64,
    compute_ktc_noise: bool,
    params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PyApproxConfig>>,
) -> PyResult<PySwitchedCapApproxResult> {
    let params_vec = opt_f64_vec(params)?;
    let sig_vec = opt_f64_vec(f_sig_grid)?;
    let mut req =
        SwitchedCapRequest::new(in_source, NodeId(out_p), NodeId(out_n), f_clk, &params_vec);
    req.phi1_switches = phi1_switches.unwrap_or_default();
    req.phi2_switches = phi2_switches.unwrap_or_default();
    if !sig_vec.is_empty() {
        req.f_sig_grid = sig_vec;
    }
    req.temp_k = temp_k;
    req.compute_ktc_noise = compute_ktc_noise;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let pn_ref = pnoise_plan.as_ref().map(|p| &p.plan);
    let raw =
        rs_approx_switched_cap_from_plans(&out_arena, &netlist.net, &pac_plan.plan, pn_ref, &req)
            .map_err(map_error)?;
    Ok(PySwitchedCapApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

// ======================================================================
// Batch A2b: Symbolic-to-Sizing Reverse Synthesis & O(1) Adjoint Engine
// ======================================================================

fn parse_var_scale(s: &str) -> PyResult<VarScale> {
    match s.to_ascii_lowercase().as_str() {
        "linear" => Ok(VarScale::Linear),
        "log" => Ok(VarScale::Log),
        "logit" => Ok(VarScale::Logit),
        _ => Err(value(format!(
            "scale must be 'linear', 'log', or 'logit', got {s}"
        ))),
    }
}

fn parse_spec_sense(s: &str) -> PyResult<SpecSense> {
    match s.to_ascii_lowercase().as_str() {
        "eq" | "==" => Ok(SpecSense::Eq),
        "ge" | ">=" => Ok(SpecSense::Ge),
        "le" | "<=" => Ok(SpecSense::Le),
        _ => Err(value(format!("sense must be 'eq', 'ge', or 'le', got {s}"))),
    }
}

/// Bounded design variable mapped to a named netlist parameter.
#[pyclass(name = "DesignVar", module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PyDesignVar {
    pub(crate) inner: DesignVar,
}

#[pymethods]
impl PyDesignVar {
    #[new]
    #[pyo3(signature = (name, lb, ub, scale="log", initial_hint=None))]
    fn new(
        name: String,
        lb: f64,
        ub: f64,
        scale: &str,
        initial_hint: Option<f64>,
    ) -> PyResult<Self> {
        let mut inner = DesignVar::new(name, lb, ub, parse_var_scale(scale)?);
        inner.initial_hint = initial_hint;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn lb(&self) -> f64 {
        self.inner.lb
    }

    #[setter]
    fn set_lb(&mut self, v: f64) {
        self.inner.lb = v;
    }

    #[getter]
    fn ub(&self) -> f64 {
        self.inner.ub
    }

    #[setter]
    fn set_ub(&mut self, v: f64) {
        self.inner.ub = v;
    }

    #[getter]
    fn scale(&self) -> &'static str {
        self.inner.scale.name()
    }

    #[setter]
    fn set_scale(&mut self, s: &str) -> PyResult<()> {
        self.inner.scale = parse_var_scale(s)?;
        Ok(())
    }

    #[getter]
    fn initial_hint(&self) -> Option<f64> {
        self.inner.initial_hint
    }

    #[setter]
    fn set_initial_hint(&mut self, v: Option<f64>) {
        self.inner.initial_hint = v;
    }

    fn baseline_guess(&self) -> f64 {
        self.inner.baseline_guess()
    }
}

/// Declarative target specification for closed-loop circuit sizing.
#[pyclass(name = "SpecTarget", module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PySpecTarget {
    pub(crate) inner: SpecTarget,
}

#[pymethods]
impl PySpecTarget {
    #[new]
    #[pyo3(signature = (metric, sense, target, tol=1e-6, weight=1.0))]
    fn new(metric: String, sense: &str, target: f64, tol: f64, weight: f64) -> PyResult<Self> {
        Ok(Self {
            inner: SpecTarget {
                metric,
                sense: parse_spec_sense(sense)?,
                target,
                weight,
                tol,
            },
        })
    }

    #[staticmethod]
    #[pyo3(signature = (metric, target, tol=1e-6, weight=1.0))]
    fn eq(metric: String, target: f64, tol: f64, weight: f64) -> Self {
        Self {
            inner: SpecTarget::eq(metric, target, tol).with_weight(weight),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (metric, target, tol=1e-6, weight=1.0))]
    fn ge(metric: String, target: f64, tol: f64, weight: f64) -> Self {
        Self {
            inner: SpecTarget::ge(metric, target, tol).with_weight(weight),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (metric, target, tol=1e-6, weight=1.0))]
    fn le(metric: String, target: f64, tol: f64, weight: f64) -> Self {
        Self {
            inner: SpecTarget::le(metric, target, tol).with_weight(weight),
        }
    }

    #[getter]
    fn metric(&self) -> &str {
        &self.inner.metric
    }

    #[getter]
    fn sense(&self) -> &'static str {
        self.inner.sense.name()
    }

    #[getter]
    fn target(&self) -> f64 {
        self.inner.target
    }

    #[setter]
    fn set_target(&mut self, v: f64) {
        self.inner.target = v;
    }

    #[getter]
    fn tol(&self) -> f64 {
        self.inner.tol
    }

    #[setter]
    fn set_tol(&mut self, v: f64) {
        self.inner.tol = v;
    }

    #[getter]
    fn weight(&self) -> f64 {
        self.inner.weight
    }

    #[setter]
    fn set_weight(&mut self, v: f64) {
        self.inner.weight = v;
    }
}

/// Configuration for Stage-1 symbolic warm-start + L-BFGS-B + Stage-3 re-certification.
#[pyclass(name = "SizingConfig", module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PySizingConfig {
    pub(crate) inner: SizingConfig,
}

#[pymethods]
impl PySizingConfig {
    #[new]
    #[pyo3(signature = (
        *,
        max_iters=60,
        gtol=1e-6,
        ftol=1e-10,
        memory_m=8,
        penalty_weight=100.0,
        regime_barrier_weight=10.0,
        use_symbolic_warm_start=true,
        recertify_final=true,
        approx_config=None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        max_iters: usize,
        gtol: f64,
        ftol: f64,
        memory_m: usize,
        penalty_weight: f64,
        regime_barrier_weight: f64,
        use_symbolic_warm_start: bool,
        recertify_final: bool,
        approx_config: Option<PyRef<'_, PyApproxConfig>>,
    ) -> Self {
        Self {
            inner: SizingConfig {
                max_iters,
                gtol,
                ftol,
                memory_m,
                penalty_weight,
                regime_barrier_weight,
                use_symbolic_warm_start,
                recertify_final,
                approx_config: approx_config.map(|c| c.inner.clone()).unwrap_or_default(),
            },
        }
    }

    #[getter]
    fn max_iters(&self) -> usize {
        self.inner.max_iters
    }
    #[setter]
    fn set_max_iters(&mut self, v: usize) {
        self.inner.max_iters = v;
    }
    #[getter]
    fn gtol(&self) -> f64 {
        self.inner.gtol
    }
    #[setter]
    fn set_gtol(&mut self, v: f64) {
        self.inner.gtol = v;
    }
    #[getter]
    fn ftol(&self) -> f64 {
        self.inner.ftol
    }
    #[setter]
    fn set_ftol(&mut self, v: f64) {
        self.inner.ftol = v;
    }
    #[getter]
    fn memory_m(&self) -> usize {
        self.inner.memory_m
    }
    #[setter]
    fn set_memory_m(&mut self, v: usize) {
        self.inner.memory_m = v;
    }
    #[getter]
    fn penalty_weight(&self) -> f64 {
        self.inner.penalty_weight
    }
    #[setter]
    fn set_penalty_weight(&mut self, v: f64) {
        self.inner.penalty_weight = v;
    }
    #[getter]
    fn regime_barrier_weight(&self) -> f64 {
        self.inner.regime_barrier_weight
    }
    #[setter]
    fn set_regime_barrier_weight(&mut self, v: f64) {
        self.inner.regime_barrier_weight = v;
    }
    #[getter]
    fn use_symbolic_warm_start(&self) -> bool {
        self.inner.use_symbolic_warm_start
    }
    #[setter]
    fn set_use_symbolic_warm_start(&mut self, v: bool) {
        self.inner.use_symbolic_warm_start = v;
    }
    #[getter]
    fn recertify_final(&self) -> bool {
        self.inner.recertify_final
    }
    #[setter]
    fn set_recertify_final(&mut self, v: bool) {
        self.inner.recertify_final = v;
    }
    #[getter]
    fn approx_config(&self) -> PyApproxConfig {
        PyApproxConfig {
            inner: self.inner.approx_config.clone(),
        }
    }
    #[setter]
    fn set_approx_config(&mut self, c: &PyApproxConfig) {
        self.inner.approx_config = c.inner.clone();
    }
}

/// Record of one Stage-1 symbolic inversion step producing an initial design-variable value.
#[pyclass(name = "SymbolicInitStep", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PySymbolicInitStep {
    inner: SymbolicInitStep,
}

#[pymethods]
impl PySymbolicInitStep {
    #[getter]
    fn metric(&self) -> &str {
        &self.inner.metric
    }
    #[getter]
    fn formula_latex(&self) -> &str {
        &self.inner.formula_latex
    }
    #[getter]
    fn solved_var(&self) -> &str {
        &self.inner.solved_var
    }
    #[getter]
    fn solved_expr_latex(&self) -> &str {
        &self.inner.solved_expr_latex
    }
    #[getter]
    fn value(&self) -> f64 {
        self.inner.value
    }
    #[getter]
    fn clamped(&self) -> bool {
        self.inner.clamped
    }
}

/// Before/after quantitative evaluation of one sizing specification metric.
#[pyclass(
    name = "SizingMetricResult",
    frozen,
    module = "zym",
    skip_from_py_object
)]
#[derive(Clone)]
pub struct PySizingMetricResult {
    inner: SizingMetricResult,
}

#[pymethods]
impl PySizingMetricResult {
    #[getter]
    fn metric(&self) -> &str {
        &self.inner.metric
    }
    #[getter]
    fn init_value(&self) -> f64 {
        self.inner.init_value
    }
    #[getter]
    fn final_value(&self) -> f64 {
        self.inner.final_value
    }
    #[getter]
    fn target(&self) -> f64 {
        self.inner.target
    }
    #[getter]
    fn sense(&self) -> &'static str {
        self.inner.sense.name()
    }
    #[getter]
    fn satisfied(&self) -> bool {
        self.inner.satisfied
    }
}

/// Full closed-loop sizing result returned by `size_*` synthesis routines.
#[pyclass(name = "SizingResult", frozen, module = "zym", skip_from_py_object)]
#[derive(Clone)]
pub struct PySizingResult {
    ctx: Arc<CtxState>,
    raw: SizingResult,
}

#[pymethods]
impl PySizingResult {
    #[getter]
    fn init_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, val) in &self.raw.init_params {
            d.set_item(name, *val)?;
        }
        Ok(d)
    }

    #[getter]
    fn opt_params<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (name, val) in &self.raw.opt_params {
            d.set_item(name, *val)?;
        }
        Ok(d)
    }

    #[getter]
    fn symbolic_trace(&self) -> Vec<PySymbolicInitStep> {
        self.raw
            .symbolic_trace
            .iter()
            .cloned()
            .map(|inner| PySymbolicInitStep { inner })
            .collect()
    }

    #[getter]
    fn metrics(&self) -> Vec<PySizingMetricResult> {
        self.raw
            .metrics
            .iter()
            .cloned()
            .map(|inner| PySizingMetricResult { inner })
            .collect()
    }

    #[getter]
    fn final_reports(&self) -> Vec<PyApproxReport> {
        self.raw
            .final_reports
            .iter()
            .cloned()
            .map(|r| PyApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    #[getter]
    fn lbfgsb_iters(&self) -> usize {
        self.raw.lbfgsb_iters
    }
    #[getter]
    fn oracle_evals(&self) -> usize {
        self.raw.oracle_evals
    }
    #[getter]
    fn warm_start_ms(&self) -> f64 {
        self.raw.warm_start_ms
    }
    #[getter]
    fn opt_ms(&self) -> f64 {
        self.raw.opt_ms
    }
    #[getter]
    fn recertify_ms(&self) -> f64 {
        self.raw.recertify_ms
    }
    #[getter]
    fn wall_time_ms(&self) -> f64 {
        self.raw.wall_time_ms
    }
    #[getter]
    fn converged(&self) -> bool {
        self.raw.converged
    }
    #[getter]
    fn all_specs_met(&self) -> bool {
        self.raw.all_specs_met
    }
}

fn collect_design_vars(items: Vec<PyRef<'_, PyDesignVar>>) -> Vec<DesignVar> {
    items.into_iter().map(|d| d.inner.clone()).collect()
}

fn collect_spec_targets(items: Vec<PyRef<'_, PySpecTarget>>) -> Vec<SpecTarget> {
    items.into_iter().map(|s| s.inner.clone()).collect()
}

/// Borrowed-plan Domain 1 closed-loop Analog IC sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    dc_plan,
    ac_adj_plan,
    out_p,
    in_source,
    design_vars,
    specs,
    *,
    out_n=0,
    noise_plan=None,
    base_params=None,
    f_dc=1.0,
    f_min=1.0,
    f_max=1.0e9,
    f_noise=Some(1.0e4),
    temp_k=300.15,
    loop_break_elem=None,
    loop_break_node=None,
    loop_downstream_elems=None,
    vdsat_margin=0.05,
    power_weight=0.0,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_analog_ic_from_plans(
    netlist: &PyNonlinearNetlist,
    dc_plan: &PyNonlinearDcPlan,
    ac_adj_plan: &PyCoupledDcAcAdjointPlan,
    out_p: u32,
    in_source: usize,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    out_n: u32,
    noise_plan: Option<PyRef<'_, PyNoisePlan>>,
    base_params: Option<&Bound<'_, PyAny>>,
    f_dc: f64,
    f_min: f64,
    f_max: f64,
    f_noise: Option<f64>,
    temp_k: f64,
    loop_break_elem: Option<usize>,
    loop_break_node: Option<u32>,
    loop_downstream_elems: Option<Vec<usize>>,
    vdsat_margin: f64,
    power_weight: f64,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let bp = opt_f64_vec(base_params)?;
    let mut req = AnalogIcSizingRequest::new(
        NodeId(out_p),
        NodeId(out_n),
        in_source,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.f_dc = f_dc;
    req.f_min = f_min;
    req.f_max = f_max;
    req.f_noise = f_noise;
    req.temp_k = temp_k;
    req.loop_break_elem = loop_break_elem;
    req.loop_break_node = loop_break_node.map(NodeId);
    req.loop_downstream_elems = loop_downstream_elems.unwrap_or_default();
    req.vdsat_margin = vdsat_margin;
    req.power_weight = power_weight;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_analog_ic_from_plans(
        &netlist.net,
        &dc_plan.plan,
        &ac_adj_plan.plan,
        noise_plan.as_ref().map(|p| &p.plan),
        &req,
        &out_arena,
    )
    .map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Domain 1 closed-loop Analog IC sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    out_p,
    in_source,
    design_vars,
    specs,
    *,
    out_n=0,
    base_params=None,
    f_dc=1.0,
    f_min=1.0,
    f_max=1.0e9,
    f_noise=Some(1.0e4),
    temp_k=300.15,
    loop_break_elem=None,
    loop_break_node=None,
    loop_downstream_elems=None,
    vdsat_margin=0.05,
    power_weight=0.0,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_analog_ic(
    netlist: &PyNonlinearNetlist,
    out_p: u32,
    in_source: usize,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    out_n: u32,
    base_params: Option<&Bound<'_, PyAny>>,
    f_dc: f64,
    f_min: f64,
    f_max: f64,
    f_noise: Option<f64>,
    temp_k: f64,
    loop_break_elem: Option<usize>,
    loop_break_node: Option<u32>,
    loop_downstream_elems: Option<Vec<usize>>,
    vdsat_margin: f64,
    power_weight: f64,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let bp = opt_f64_vec(base_params)?;
    let mut req = AnalogIcSizingRequest::new(
        NodeId(out_p),
        NodeId(out_n),
        in_source,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.f_dc = f_dc;
    req.f_min = f_min;
    req.f_max = f_max;
    req.f_noise = f_noise;
    req.temp_k = temp_k;
    req.loop_break_elem = loop_break_elem;
    req.loop_break_node = loop_break_node.map(NodeId);
    req.loop_downstream_elems = loop_downstream_elems.unwrap_or_default();
    req.vdsat_margin = vdsat_margin;
    req.power_weight = power_weight;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_analog_ic(&netlist.net, &req, &out_arena).map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-plan Domain 2 closed-loop power converter sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    pss_plan,
    v_in,
    out_node,
    f_sw,
    design_vars,
    specs,
    *,
    inductor_branch_idx=0,
    inductor_elem_idx=None,
    duty_param_name=None,
    ccm_min_ratio=0.05,
    ripple_beta=25.0,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_power_converter_from_plan(
    netlist: &PyNonlinearNetlist,
    pss_plan: &PyShootingPssPlan,
    v_in: f64,
    out_node: u32,
    f_sw: f64,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    inductor_branch_idx: usize,
    inductor_elem_idx: Option<usize>,
    duty_param_name: Option<String>,
    ccm_min_ratio: f64,
    ripple_beta: f64,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let bp = opt_f64_vec(base_params)?;
    let mut req = PowerSizingRequest::new(
        v_in,
        NodeId(out_node),
        f_sw,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.inductor_branch_idx = inductor_branch_idx;
    req.inductor_elem_idx = inductor_elem_idx;
    req.duty_param_name = duty_param_name;
    req.ccm_min_ratio = ccm_min_ratio;
    req.ripple_beta = ripple_beta;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_power_converter_from_plan(&netlist.net, &pss_plan.plan, &req, &out_arena)
        .map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Domain 2 closed-loop power converter sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    period,
    v_in,
    out_node,
    design_vars,
    specs,
    *,
    steps_per_period=128,
    min_edge_steps=4,
    extra_breakpoints=None,
    method="bdf2",
    rannacher_steps=2,
    pre_shoot_cycles=2,
    max_shooting_iters=30,
    abs_tol_v=1e-11,
    rel_tol_v=1e-11,
    step_max_newton_iters=20,
    step_abs_tol_i=1e-10,
    gmin=1e-12,
    dc_warm_start=true,
    linear_solver="direct",
    gmres_restart=40,
    gmres_tol=1e-9,
    gmres_max_iters=120,
    mode="auto",
    inductor_branch_idx=0,
    inductor_elem_idx=None,
    duty_param_name=None,
    ccm_min_ratio=0.05,
    ripple_beta=25.0,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_power_converter(
    netlist: &PyNonlinearNetlist,
    period: f64,
    v_in: f64,
    out_node: u32,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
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
    inductor_branch_idx: usize,
    inductor_elem_idx: Option<usize>,
    duty_param_name: Option<String>,
    ccm_min_ratio: f64,
    ripple_beta: f64,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let pss_cfg = shooting_pss_config(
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
    let bp = opt_f64_vec(base_params)?;
    let mut req = PowerSizingRequest::new(
        v_in,
        NodeId(out_node),
        1.0 / period.max(1e-30),
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.inductor_branch_idx = inductor_branch_idx;
    req.inductor_elem_idx = inductor_elem_idx;
    req.duty_param_name = duty_param_name;
    req.ccm_min_ratio = ccm_min_ratio;
    req.ripple_beta = ripple_beta;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw =
        rs_size_power_converter(&netlist.net, &pss_cfg, &req, &out_arena).map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-plan Domain 3A closed-loop oscillator phase-noise sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    pnoise_plan,
    tank_p,
    f_osc_guess,
    f_offset,
    design_vars,
    specs,
    *,
    tank_n=0,
    temp_k=300.15,
    min_amp_v=0.05,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_osc_leeson_from_plan(
    netlist: &PyNonlinearNetlist,
    pnoise_plan: &PyAutonomousPnoisePlan,
    tank_p: u32,
    f_osc_guess: f64,
    f_offset: f64,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    tank_n: u32,
    temp_k: f64,
    min_amp_v: f64,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let bp = opt_f64_vec(base_params)?;
    let mut req = OscSizingRequest::new(
        NodeId(tank_p),
        NodeId(tank_n),
        f_osc_guess,
        f_offset,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.temp_k = temp_k;
    req.min_amp_v = min_amp_v;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_osc_leeson_from_plan(&netlist.net, &pnoise_plan.plan, &req, &out_arena)
        .map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Domain 3A closed-loop oscillator phase-noise sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    f0_hint,
    harmonics,
    tank_p,
    f_offset,
    design_vars,
    specs,
    *,
    tank_n=0,
    phase_unknown=None,
    t_stop=None,
    n_steps=4096,
    kick_node=None,
    kick_v=5e-3,
    f0_guess=None,
    x_init=None,
    max_iters=60,
    abs_tol_i=1e-12,
    abs_tol_v=1e-11,
    rel_tol_v=1e-11,
    min_amplitude=1e-4,
    temp_k=300.15,
    f_floor=1e-3,
    supply_sources=None,
    min_amp_v=0.05,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_osc_leeson(
    netlist: &PyNonlinearNetlist,
    f0_hint: f64,
    harmonics: usize,
    tank_p: u32,
    f_offset: f64,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    tank_n: u32,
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
    min_amp_v: f64,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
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
    let mut pnoise_cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
        .with_temp_k(temp_k)
        .with_f_floor(f_floor);
    if let Some(sups) = supply_sources {
        pnoise_cfg = pnoise_cfg.with_supply_sources(sups);
    }
    let bp = opt_f64_vec(base_params)?;
    let mut req = OscSizingRequest::new(
        NodeId(tank_p),
        NodeId(tank_n),
        f0_hint,
        f_offset,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.temp_k = temp_k;
    req.min_amp_v = min_amp_v;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_osc_leeson(&netlist.net, &pnoise_cfg, &req, &out_arena).map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// Borrowed-plan Domain 3B closed-loop RF gain & IIP3 sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    hb2_plan,
    out_p,
    in_source,
    out_probe_idx,
    r_load,
    pin_dbm,
    design_vars,
    specs,
    *,
    dc_plan=None,
    out_n=0,
    drive="direct_voltage",
    r_ref=50.0,
    r_load_param_name=None,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_rf_iip3_from_plan(
    netlist: &PyNonlinearNetlist,
    hb2_plan: &PyTwoToneHbPlan,
    out_p: u32,
    in_source: usize,
    out_probe_idx: usize,
    r_load: f64,
    pin_dbm: f64,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    dc_plan: Option<PyRef<'_, PyNonlinearDcPlan>>,
    out_n: u32,
    drive: &str,
    r_ref: f64,
    r_load_param_name: Option<String>,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let bp = opt_f64_vec(base_params)?;
    let conv = parse_drive_convention(drive, r_ref)?;
    let mut req = RfIip3SizingRequest::new(
        NodeId(out_p),
        in_source,
        out_probe_idx,
        r_load,
        pin_dbm,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.out_n = NodeId(out_n);
    req.drive = conv;
    req.r_load_param_name = r_load_param_name;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_rf_iip3_from_plan(
        &netlist.net,
        &hb2_plan.plan,
        dc_plan.as_ref().map(|p| &p.plan),
        &req,
        &out_arena,
    )
    .map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

/// One-shot Domain 3B closed-loop RF gain & IIP3 sizing.
#[pyfunction]
#[pyo3(signature = (
    netlist,
    out_p,
    in_source,
    out_probe_idx,
    r_load,
    f1,
    f2,
    tone_sources,
    pin_dbm,
    design_vars,
    specs,
    *,
    truncation="diamond",
    order=5,
    h1=None,
    h2=None,
    n_samples_1=None,
    n_samples_2=None,
    max_iters=60,
    abs_tol_v=1e-12,
    rel_tol_v=1e-10,
    abs_tol_i=1e-12,
    max_step_v=2.0,
    gmin=1e-12,
    dc_warm_start=true,
    enable_continuation=true,
    gmres_restart=40,
    gmres_tol=1e-9,
    gmres_max_iters=120,
    mode="auto",
    out_n=0,
    drive="direct_voltage",
    r_ref=50.0,
    r_load_param_name=None,
    base_params=None,
    config=None,
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn size_rf_iip3(
    netlist: &mut PyNonlinearNetlist,
    out_p: u32,
    in_source: usize,
    out_probe_idx: usize,
    r_load: f64,
    f1: f64,
    f2: f64,
    tone_sources: &Bound<'_, PyAny>,
    pin_dbm: f64,
    design_vars: Vec<PyRef<'_, PyDesignVar>>,
    specs: Vec<PyRef<'_, PySpecTarget>>,
    truncation: &str,
    order: usize,
    h1: Option<usize>,
    h2: Option<usize>,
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
    out_n: u32,
    drive: &str,
    r_ref: f64,
    r_load_param_name: Option<String>,
    base_params: Option<&Bound<'_, PyAny>>,
    config: Option<PyRef<'_, PySizingConfig>>,
) -> PyResult<PySizingResult> {
    let trunc = parse_two_tone_truncation(truncation, order, h1, h2)?;
    let sources = parse_two_tone_sources_net(&netlist.ctx, &mut netlist.net, tone_sources)?;
    let hb2_cfg = two_tone_hb_config(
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
    let bp = opt_f64_vec(base_params)?;
    let conv = parse_drive_convention(drive, r_ref)?;
    let mut req = RfIip3SizingRequest::new(
        NodeId(out_p),
        in_source,
        out_probe_idx,
        r_load,
        pin_dbm,
        collect_design_vars(design_vars),
        collect_spec_targets(specs),
        &bp,
    );
    req.out_n = NodeId(out_n);
    req.drive = conv;
    req.r_load_param_name = r_load_param_name;
    if let Some(cfg) = config {
        req.config = cfg.inner.clone();
    }
    let out_arena = netlist.ctx.read()?;
    let raw = rs_size_rf_iip3(&netlist.net, &hb2_cfg, &req, &out_arena).map_err(map_error)?;
    Ok(PySizingResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}
