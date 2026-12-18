//! WebAssembly (`camelCase`, `circuit-lite` clean) bindings for Batch A1
//! Numerical-Guided Textbook Symbolic Approximation Engine.

use std::sync::Arc;

use wasm_bindgen::prelude::*;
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
    extract_device_taylor3_at_dc as rs_extract_device_taylor3_at_dc, AnalogIcApproxResult,
    AnalogIcRequest, ApproxConfig, ApproxReport, DroppedTerm, LoopStabilityApproxResult,
    LoopStabilityRequest, OscLeesonApproxResult, OscLeesonRequest, PelgromParams,
    PowerSsaApproxResult, PowerSsaRequest, RfDriveConvention, RfIip3ApproxResult, RfIip3Request,
    SensitivityEntry, SwitchedCapApproxResult, SwitchedCapRequest, SymbolLevel,
};
use zym_circuit::{
    AutoStartup, AutonomousHbConfig, AutonomousHbSummary, AutonomousPnoiseConfig,
    AutonomousPnoiseResult, AutonomousPnoiseSummary, HbConfig, NodeId, ShootingPssConfig,
    TwoToneHbConfig,
};

use crate::circuit::{
    f64_array, hb_config, parse_wasm_two_tone_sources, wasm_shooting_pss_config,
    wasm_two_tone_hb_config, wasm_two_tone_truncation, ZymAutonomousPnoisePlan, ZymHbPacPlan,
    ZymHbPnoisePlan, ZymNoisePlan, ZymNonlinearDcPlan, ZymNonlinearNetlist, ZymShootingPssPlan,
    ZymTwoToneHbPlan,
};
use crate::context::CtxState;
use crate::error::{invalid, Result};
use crate::expr::ZymExpr;

fn parse_symbol_level(s: &str) -> Result<SymbolLevel> {
    match s.to_ascii_lowercase().as_str() {
        "small_signal" | "small-signal" | "smallsignal" | "small" => Ok(SymbolLevel::SmallSignal),
        "physical" => Ok(SymbolLevel::Physical),
        _ => Err(invalid(format!(
            "symbolLevel must be 'small_signal' or 'physical', got {s}"
        ))),
    }
}

fn parse_drive_convention(drive: Option<&str>, r_ref: Option<f64>) -> Result<RfDriveConvention> {
    let r = r_ref.unwrap_or(50.0);
    match drive
        .unwrap_or("direct_voltage")
        .to_ascii_lowercase()
        .as_str()
    {
        "direct_voltage" | "directvoltage" | "direct" | "voltage" => {
            Ok(RfDriveConvention::DirectVoltage { r_ref: r })
        }
        "series_matched" | "seriesmatched" | "matched" | "available" => {
            Ok(RfDriveConvention::SeriesMatched { r_s: r })
        }
        other => Err(invalid(format!(
            "drive must be 'direct_voltage' or 'series_matched', got {other}"
        ))),
    }
}

/// Configuration controlling error budgets, complexity caps, and symbolic style.
#[wasm_bindgen]
#[derive(Clone)]
pub struct ZymApproxConfig {
    pub(crate) inner: ApproxConfig,
}

#[wasm_bindgen]
impl ZymApproxConfig {
    #[wasm_bindgen(constructor)]
    pub fn new() -> ZymApproxConfig {
        Self {
            inner: ApproxConfig::default(),
        }
    }

    #[wasm_bindgen(getter, js_name = maxRelError)]
    pub fn max_rel_error(&self) -> f64 {
        self.inner.max_rel_error
    }

    #[wasm_bindgen(setter, js_name = maxRelError)]
    pub fn set_max_rel_error(&mut self, v: f64) {
        self.inner.max_rel_error = v;
    }

    #[wasm_bindgen(getter, js_name = maxErrDb)]
    pub fn max_err_db(&self) -> Option<f64> {
        self.inner.max_err_db
    }

    #[wasm_bindgen(setter, js_name = maxErrDb)]
    pub fn set_max_err_db(&mut self, v: Option<f64>) {
        self.inner.max_err_db = v;
    }

    #[wasm_bindgen(getter, js_name = maxErrDeg)]
    pub fn max_err_deg(&self) -> Option<f64> {
        self.inner.max_err_deg
    }

    #[wasm_bindgen(setter, js_name = maxErrDeg)]
    pub fn set_max_err_deg(&mut self, v: Option<f64>) {
        self.inner.max_err_deg = v;
    }

    #[wasm_bindgen(getter, js_name = sbgErrorFraction)]
    pub fn sbg_error_fraction(&self) -> f64 {
        self.inner.sbg_error_fraction
    }

    #[wasm_bindgen(setter, js_name = sbgErrorFraction)]
    pub fn set_sbg_error_fraction(&mut self, v: f64) {
        self.inner.sbg_error_fraction = v;
    }

    #[wasm_bindgen(getter, js_name = maxReducedNodes)]
    pub fn max_reduced_nodes(&self) -> usize {
        self.inner.max_reduced_nodes
    }

    #[wasm_bindgen(setter, js_name = maxReducedNodes)]
    pub fn set_max_reduced_nodes(&mut self, v: usize) {
        self.inner.max_reduced_nodes = v;
    }

    #[wasm_bindgen(getter, js_name = maxSymbolicTerms)]
    pub fn max_symbolic_terms(&self) -> usize {
        self.inner.max_symbolic_terms
    }

    #[wasm_bindgen(setter, js_name = maxSymbolicTerms)]
    pub fn set_max_symbolic_terms(&mut self, v: usize) {
        self.inner.max_symbolic_terms = v;
    }

    #[wasm_bindgen(getter, js_name = maxContributors)]
    pub fn max_contributors(&self) -> usize {
        self.inner.max_contributors
    }

    #[wasm_bindgen(setter, js_name = maxContributors)]
    pub fn set_max_contributors(&mut self, v: usize) {
        self.inner.max_contributors = v;
    }

    #[wasm_bindgen(getter, js_name = symbolLevel)]
    pub fn symbol_level(&self) -> String {
        self.inner.symbol_level.name().to_string()
    }

    #[wasm_bindgen(setter, js_name = symbolLevel)]
    pub fn set_symbol_level(&mut self, v: &str) -> Result<()> {
        self.inner.symbol_level = parse_symbol_level(v)?;
        Ok(())
    }

    #[wasm_bindgen(getter, js_name = foldParallel)]
    pub fn fold_parallel(&self) -> bool {
        self.inner.fold_parallel
    }

    #[wasm_bindgen(setter, js_name = foldParallel)]
    pub fn set_fold_parallel(&mut self, v: bool) {
        self.inner.fold_parallel = v;
    }
}

impl Default for ZymApproxConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Process Pelgrom mismatch constants (`A_VT` in `V*m`, `A_beta` in `m`).
#[wasm_bindgen]
#[derive(Clone)]
pub struct ZymPelgromParams {
    pub(crate) inner: PelgromParams,
}

#[wasm_bindgen]
impl ZymPelgromParams {
    #[wasm_bindgen(constructor)]
    pub fn new(
        a_vt_n: Option<f64>,
        a_beta_n: Option<f64>,
        a_vt_p: Option<f64>,
        a_beta_p: Option<f64>,
    ) -> ZymPelgromParams {
        let def = PelgromParams::default();
        Self {
            inner: PelgromParams {
                a_vt_n: a_vt_n.unwrap_or(def.a_vt_n),
                a_beta_n: a_beta_n.unwrap_or(def.a_beta_n),
                a_vt_p: a_vt_p.unwrap_or(def.a_vt_p),
                a_beta_p: a_beta_p.unwrap_or(def.a_beta_p),
            },
        }
    }

    #[wasm_bindgen(getter, js_name = aVtN)]
    pub fn a_vt_n(&self) -> f64 {
        self.inner.a_vt_n
    }

    #[wasm_bindgen(setter, js_name = aVtN)]
    pub fn set_a_vt_n(&mut self, v: f64) {
        self.inner.a_vt_n = v;
    }

    #[wasm_bindgen(getter, js_name = aBetaN)]
    pub fn a_beta_n(&self) -> f64 {
        self.inner.a_beta_n
    }

    #[wasm_bindgen(setter, js_name = aBetaN)]
    pub fn set_a_beta_n(&mut self, v: f64) {
        self.inner.a_beta_n = v;
    }

    #[wasm_bindgen(getter, js_name = aVtP)]
    pub fn a_vt_p(&self) -> f64 {
        self.inner.a_vt_p
    }

    #[wasm_bindgen(setter, js_name = aVtP)]
    pub fn set_a_vt_p(&mut self, v: f64) {
        self.inner.a_vt_p = v;
    }

    #[wasm_bindgen(getter, js_name = aBetaP)]
    pub fn a_beta_p(&self) -> f64 {
        self.inner.a_beta_p
    }

    #[wasm_bindgen(setter, js_name = aBetaP)]
    pub fn set_a_beta_p(&mut self, v: f64) {
        self.inner.a_beta_p = v;
    }
}

impl Default for ZymPelgromParams {
    fn default() -> Self {
        Self::new(None, None, None, None)
    }
}

/// Sensitivity/share ranking entry for one device or element.
#[wasm_bindgen]
#[derive(Clone)]
pub struct ZymSensitivityEntry {
    inner: SensitivityEntry,
}

#[wasm_bindgen]
impl ZymSensitivityEntry {
    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    #[wasm_bindgen(getter, js_name = normalizedSensitivity)]
    pub fn normalized_sensitivity(&self) -> f64 {
        self.inner.normalized_sensitivity
    }

    #[wasm_bindgen(getter)]
    pub fn kept(&self) -> bool {
        self.inner.kept
    }
}

/// Record of one pruned element, node, or additive term.
#[wasm_bindgen]
#[derive(Clone)]
pub struct ZymDroppedTerm {
    inner: DroppedTerm,
}

#[wasm_bindgen]
impl ZymDroppedTerm {
    #[wasm_bindgen(getter)]
    pub fn description(&self) -> String {
        self.inner.description.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn stage(&self) -> String {
        self.inner.stage.name().to_string()
    }

    #[wasm_bindgen(getter, js_name = estimatedImpact)]
    pub fn estimated_impact(&self) -> f64 {
        self.inner.estimated_impact
    }
}

/// Certified symbolic approximation report for a single circuit metric/formula.
#[wasm_bindgen]
#[derive(Clone)]
pub struct ZymApproxReport {
    ctx: Arc<CtxState>,
    raw: ApproxReport,
}

impl ZymApproxReport {
    fn from_raw(ctx: &Arc<CtxState>, raw: ApproxReport) -> Self {
        Self {
            ctx: Arc::clone(ctx),
            raw,
        }
    }

    pub fn symbol_bindings_native(&self) -> &[(String, f64)] {
        &self.raw.symbol_bindings
    }

    pub fn sensitivity_ranking_native(&self) -> &[SensitivityEntry] {
        &self.raw.sensitivity_ranking
    }

    pub fn dropped_terms_native(&self) -> &[DroppedTerm] {
        &self.raw.dropped_terms
    }
}

#[wasm_bindgen]
impl ZymApproxReport {
    #[wasm_bindgen(getter)]
    pub fn formula(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.ctx), self.raw.formula)
    }

    #[wasm_bindgen(getter)]
    pub fn latex(&self) -> String {
        self.raw.latex.clone()
    }

    #[wasm_bindgen(getter, js_name = relError)]
    pub fn rel_error(&self) -> f64 {
        self.raw.rel_error
    }

    #[wasm_bindgen(getter, js_name = errDb)]
    pub fn err_db(&self) -> Option<f64> {
        self.raw.err_db
    }

    #[wasm_bindgen(getter, js_name = errDeg)]
    pub fn err_deg(&self) -> Option<f64> {
        self.raw.err_deg
    }

    #[wasm_bindgen(getter, js_name = oracleValue)]
    pub fn oracle_value(&self) -> f64 {
        self.raw.oracle_value
    }

    #[wasm_bindgen(getter, js_name = approxValue)]
    pub fn approx_value(&self) -> f64 {
        self.raw.approx_value
    }

    #[wasm_bindgen(getter, js_name = activeRegime)]
    pub fn active_regime(&self) -> String {
        self.raw.active_regime.tag()
    }

    #[wasm_bindgen(getter, js_name = regimeMargin)]
    pub fn regime_margin(&self) -> Option<f64> {
        self.raw.regime_margin
    }

    #[wasm_bindgen(getter)]
    pub fn certified(&self) -> bool {
        self.raw.certified
    }

    #[wasm_bindgen(getter, js_name = symbolBindings)]
    pub fn symbol_bindings(&self) -> Result<js_sys::Object> {
        let obj = js_sys::Object::new();
        for (k, v) in &self.raw.symbol_bindings {
            js_sys::Reflect::set(&obj, &JsValue::from_str(k), &JsValue::from_f64(*v))
                .map_err(|_| invalid("failed to populate symbolBindings"))?;
        }
        Ok(obj)
    }

    #[wasm_bindgen(getter, js_name = sensitivityRanking)]
    pub fn sensitivity_ranking(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for entry in &self.raw.sensitivity_ranking {
            let item = ZymSensitivityEntry {
                inner: entry.clone(),
            };
            arr.push(&JsValue::from(item));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = droppedTerms)]
    pub fn dropped_terms(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for dt in &self.raw.dropped_terms {
            let item = ZymDroppedTerm { inner: dt.clone() };
            arr.push(&JsValue::from(item));
        }
        arr
    }
}

/// Composite result for Template ① (Analog IC small-signal, poles/zeros, noise, mismatch).
#[wasm_bindgen]
pub struct ZymAnalogIcApproxResult {
    ctx: Arc<CtxState>,
    raw: AnalogIcApproxResult,
}

impl ZymAnalogIcApproxResult {
    pub fn dominant_poles_native(&self) -> Vec<ZymApproxReport> {
        self.raw
            .dominant_poles
            .iter()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    pub fn dominant_zeros_native(&self) -> Vec<ZymApproxReport> {
        self.raw
            .dominant_zeros
            .iter()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
            .collect()
    }
}

#[wasm_bindgen]
impl ZymAnalogIcApproxResult {
    #[wasm_bindgen(getter, js_name = dcGain)]
    pub fn dc_gain(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.dc_gain.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn transfer(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.transfer.clone())
    }

    #[wasm_bindgen(getter, js_name = dominantPoles)]
    pub fn dominant_poles(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for r in &self.raw.dominant_poles {
            arr.push(&JsValue::from(ZymApproxReport::from_raw(
                &self.ctx,
                r.clone(),
            )));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = dominantZeros)]
    pub fn dominant_zeros(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for r in &self.raw.dominant_zeros {
            arr.push(&JsValue::from(ZymApproxReport::from_raw(
                &self.ctx,
                r.clone(),
            )));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = inoisePsd)]
    pub fn inoise_psd(&self) -> Option<ZymApproxReport> {
        self.raw
            .inoise_psd
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = offsetVariance)]
    pub fn offset_variance(&self) -> Option<ZymApproxReport> {
        self.raw
            .offset_variance
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }
}

/// Composite result for Template ② (Hard-switching power converter SSA, RHP zero & ripple).
#[wasm_bindgen]
pub struct ZymPowerSsaApproxResult {
    ctx: Arc<CtxState>,
    raw: PowerSsaApproxResult,
}

#[wasm_bindgen]
impl ZymPowerSsaApproxResult {
    #[wasm_bindgen(getter, js_name = conversionRatio)]
    pub fn conversion_ratio(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.conversion_ratio.clone())
    }

    #[wasm_bindgen(getter, js_name = controlToOutput)]
    pub fn control_to_output(&self) -> Option<ZymApproxReport> {
        self.raw
            .control_to_output
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = rhpZero)]
    pub fn rhp_zero(&self) -> Option<ZymApproxReport> {
        self.raw
            .rhp_zero
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = inductorRipple)]
    pub fn inductor_ripple(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.inductor_ripple.clone())
    }

    #[wasm_bindgen(getter, js_name = outputRipple)]
    pub fn output_ripple(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.output_ripple.clone())
    }

    #[wasm_bindgen(getter, js_name = stateCount)]
    pub fn state_count(&self) -> usize {
        self.raw.state_count
    }

    #[wasm_bindgen(getter, js_name = inductorRipples)]
    pub fn inductor_ripples(&self) -> Result<js_sys::Array> {
        let arr = js_sys::Array::new();
        for (name, rep) in &self.raw.inductor_ripples {
            let entry = js_sys::Object::new();
            js_sys::Reflect::set(&entry, &JsValue::from_str("name"), &JsValue::from_str(name))
                .map_err(|_| invalid("failed to set inductorRipples entry name"))?;
            js_sys::Reflect::set(
                &entry,
                &JsValue::from_str("report"),
                &JsValue::from(ZymApproxReport::from_raw(&self.ctx, rep.clone())),
            )
            .map_err(|_| invalid("failed to set inductorRipples entry report"))?;
            arr.push(&entry);
        }
        Ok(arr)
    }
}

impl ZymPowerSsaApproxResult {
    pub fn inductor_ripples_native(&self) -> Vec<(String, ZymApproxReport)> {
        self.raw
            .inductor_ripples
            .iter()
            .map(|(n, r)| (n.clone(), ZymApproxReport::from_raw(&self.ctx, r.clone())))
            .collect()
    }
}

/// Composite result for Template ④ (Closed-loop Tian stability: loop gain, UGF, PM & GM).
#[wasm_bindgen]
pub struct ZymLoopStabilityApproxResult {
    ctx: Arc<CtxState>,
    raw: LoopStabilityApproxResult,
}

impl ZymLoopStabilityApproxResult {
    pub fn dominant_poles_native(&self) -> Vec<ZymApproxReport> {
        self.raw
            .dominant_poles
            .iter()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
            .collect()
    }

    pub fn dominant_zeros_native(&self) -> Vec<ZymApproxReport> {
        self.raw
            .dominant_zeros
            .iter()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
            .collect()
    }
}

#[wasm_bindgen]
impl ZymLoopStabilityApproxResult {
    #[wasm_bindgen(getter, js_name = loopGain)]
    pub fn loop_gain(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.loop_gain.clone())
    }

    #[wasm_bindgen(getter, js_name = dcLoopGain)]
    pub fn dc_loop_gain(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.dc_loop_gain.clone())
    }

    #[wasm_bindgen(getter, js_name = ugfHz)]
    pub fn ugf_hz(&self) -> Option<ZymApproxReport> {
        self.raw
            .ugf_hz
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = phaseMarginDeg)]
    pub fn phase_margin_deg(&self) -> Option<ZymApproxReport> {
        self.raw
            .phase_margin_deg
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = gainMarginDb)]
    pub fn gain_margin_db(&self) -> Option<ZymApproxReport> {
        self.raw
            .gain_margin_db
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = dominantPoles)]
    pub fn dominant_poles(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for r in &self.raw.dominant_poles {
            arr.push(&JsValue::from(ZymApproxReport::from_raw(
                &self.ctx,
                r.clone(),
            )));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = dominantZeros)]
    pub fn dominant_zeros(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for r in &self.raw.dominant_zeros {
            arr.push(&JsValue::from(ZymApproxReport::from_raw(
                &self.ctx,
                r.clone(),
            )));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = bidirectionalUsed)]
    pub fn bidirectional_used(&self) -> bool {
        self.raw.bidirectional_used
    }

    #[wasm_bindgen(getter, js_name = reverseRatio)]
    pub fn reverse_ratio(&self) -> f64 {
        self.raw.reverse_ratio
    }
}

/// Composite result for Template ⑤ (Switched-capacitor z-domain H(z), R_eq & kT/C noise).
#[wasm_bindgen]
pub struct ZymSwitchedCapApproxResult {
    ctx: Arc<CtxState>,
    raw: SwitchedCapApproxResult,
}

#[wasm_bindgen]
impl ZymSwitchedCapApproxResult {
    #[wasm_bindgen(getter, js_name = transferZ)]
    pub fn transfer_z(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.transfer_z.clone())
    }

    #[wasm_bindgen(getter, js_name = dcGain)]
    pub fn dc_gain(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.dc_gain.clone())
    }

    #[wasm_bindgen(getter, js_name = eqResistance)]
    pub fn eq_resistance(&self) -> Option<ZymApproxReport> {
        self.raw
            .eq_resistance
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = ktcNoiseVar)]
    pub fn ktc_noise_var(&self) -> Option<ZymApproxReport> {
        self.raw
            .ktc_noise_var
            .as_ref()
            .cloned()
            .map(|r| ZymApproxReport::from_raw(&self.ctx, r))
    }

    #[wasm_bindgen(getter, js_name = settlingRatio)]
    pub fn settling_ratio(&self) -> f64 {
        self.raw.settling_ratio
    }
}

/// Composite result for Template ③A (Autonomous oscillator Leeson phase noise).
#[wasm_bindgen]
pub struct ZymOscLeesonApproxResult {
    ctx: Arc<CtxState>,
    raw: OscLeesonApproxResult,
}

#[wasm_bindgen]
impl ZymOscLeesonApproxResult {
    #[wasm_bindgen(getter, js_name = phaseNoise)]
    pub fn phase_noise(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.phase_noise.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn f0(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.f0.clone())
    }

    #[wasm_bindgen(getter, js_name = qLoaded)]
    pub fn q_loaded(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.q_loaded.clone())
    }

    #[wasm_bindgen(getter, js_name = excessNoiseFactor)]
    pub fn excess_noise_factor(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.excess_noise_factor.clone())
    }
}

/// Composite result for Template ③B (Two-tone RF 3rd-order weak-nonlinearity IIP3).
#[wasm_bindgen]
pub struct ZymRfIip3ApproxResult {
    ctx: Arc<CtxState>,
    raw: RfIip3ApproxResult,
}

#[wasm_bindgen]
impl ZymRfIip3ApproxResult {
    #[wasm_bindgen(getter, js_name = iip3V)]
    pub fn iip3_v(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.iip3_v.clone())
    }

    #[wasm_bindgen(getter, js_name = iip3Dbm)]
    pub fn iip3_dbm(&self) -> ZymApproxReport {
        ZymApproxReport::from_raw(&self.ctx, self.raw.iip3_dbm.clone())
    }

    #[wasm_bindgen(getter)]
    pub fn g1(&self) -> f64 {
        self.raw.g1
    }

    #[wasm_bindgen(getter)]
    pub fn g2(&self) -> f64 {
        self.raw.g2
    }

    #[wasm_bindgen(getter)]
    pub fn g3(&self) -> f64 {
        self.raw.g3
    }

    #[wasm_bindgen(getter, js_name = pass2FeedbackActive)]
    pub fn pass2_feedback_active(&self) -> bool {
        self.raw.pass2_feedback_active
    }
}

// ----------------------------------------------------------------------
// Native (non-js_sys) entry points for Rust parity tests
// ----------------------------------------------------------------------

pub fn approx_analog_ic_native(
    netlist: &ZymNonlinearNetlist,
    req: &AnalogIcRequest<'_>,
) -> Result<ZymAnalogIcApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw =
        rs_approx_analog_ic(&out_arena, &netlist.net, req).map_err(|e| invalid(e.to_string()))?;
    Ok(ZymAnalogIcApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_analog_ic_from_plans_native(
    netlist: &ZymNonlinearNetlist,
    dc_plan: &ZymNonlinearDcPlan,
    dc_x: &[f64],
    noise_plan: Option<&ZymNoisePlan>,
    req: &AnalogIcRequest<'_>,
) -> Result<ZymAnalogIcApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_analog_ic_from_plans(
        &out_arena,
        &netlist.net,
        &dc_plan.plan,
        dc_x,
        noise_plan.map(|p| &p.plan),
        req,
    )
    .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymAnalogIcApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_power_ssa_native(
    netlist: &ZymNonlinearNetlist,
    pss_config: &ShootingPssConfig,
    req: &PowerSsaRequest<'_>,
) -> Result<ZymPowerSsaApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_power_ssa(&out_arena, &netlist.net, pss_config, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymPowerSsaApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_power_ssa_from_plan_native(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymShootingPssPlan,
    traj: &[f64],
    req: &PowerSsaRequest<'_>,
) -> Result<ZymPowerSsaApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_power_ssa_from_plan(&out_arena, &netlist.net, &plan.plan, traj, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymPowerSsaApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_osc_leeson_native(
    netlist: &ZymNonlinearNetlist,
    pnoise_cfg: &AutonomousPnoiseConfig,
    req: &OscLeesonRequest<'_>,
) -> Result<ZymOscLeesonApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_osc_leeson(&out_arena, &netlist.net, pnoise_cfg, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymOscLeesonApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_osc_leeson_from_plan_native(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymAutonomousPnoisePlan,
    pnoise_res: &AutonomousPnoiseResult,
    req: &OscLeesonRequest<'_>,
) -> Result<ZymOscLeesonApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_osc_leeson_from_plan(&out_arena, &netlist.net, &plan.plan, pnoise_res, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymOscLeesonApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_rf_iip3_native(
    netlist: &ZymNonlinearNetlist,
    hb_config: &TwoToneHbConfig,
    req: &RfIip3Request<'_>,
) -> Result<ZymRfIip3ApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_rf_iip3(&out_arena, &netlist.net, hb_config, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymRfIip3ApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_rf_iip3_from_plan_native(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymTwoToneHbPlan,
    spectrum: &[f64],
    req: &RfIip3Request<'_>,
) -> Result<ZymRfIip3ApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_rf_iip3_from_plan(&out_arena, &netlist.net, &plan.plan, spectrum, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymRfIip3ApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn extract_device_taylor3_at_dc_native(
    netlist: &ZymNonlinearNetlist,
    dev_idx: usize,
    dc_x: &[f64],
    params: &[f64],
    ctrl_port_idx: usize,
) -> Result<[f64; 4]> {
    rs_extract_device_taylor3_at_dc(&netlist.net, dev_idx, dc_x, params, ctrl_port_idx)
        .map_err(|e| invalid(e.to_string()))
}

// ----------------------------------------------------------------------
// Wasm-bindgen camelCase exports
// ----------------------------------------------------------------------

#[wasm_bindgen(js_name = approxAnalogIc)]
#[allow(clippy::too_many_arguments)]
pub fn approx_analog_ic(
    netlist: &ZymNonlinearNetlist,
    out_p: u32,
    out_n: u32,
    params: Option<Vec<f64>>,
    input_source: Option<usize>,
    omegas: Option<Vec<f64>>,
    spot_freq_hz: Option<f64>,
    pelgrom: Option<ZymPelgromParams>,
    temp_k: Option<f64>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymAnalogIcApproxResult> {
    let params_vec = params.unwrap_or_default();
    let omegas_vec = omegas.unwrap_or_default();
    let mut req = AnalogIcRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.omegas = &omegas_vec;
    if let Some(f) = spot_freq_hz {
        req.spot_freq_hz = f;
    }
    req.pelgrom = pelgrom.map(|p| p.inner);
    if let Some(t) = temp_k {
        req.temp_k = t;
    }
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_analog_ic_native(netlist, &req)
}

#[wasm_bindgen(js_name = approxAnalogIcFromPlans)]
#[allow(clippy::too_many_arguments)]
pub fn approx_analog_ic_from_plans(
    netlist: &ZymNonlinearNetlist,
    dc_plan: &ZymNonlinearDcPlan,
    dc_x: &[f64],
    noise_plan: Option<ZymNoisePlan>,
    out_p: u32,
    out_n: u32,
    params: Option<Vec<f64>>,
    input_source: Option<usize>,
    omegas: Option<Vec<f64>>,
    spot_freq_hz: Option<f64>,
    pelgrom: Option<ZymPelgromParams>,
    temp_k: Option<f64>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymAnalogIcApproxResult> {
    let params_vec = params.unwrap_or_default();
    let omegas_vec = omegas.unwrap_or_default();
    let mut req = AnalogIcRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.omegas = &omegas_vec;
    if let Some(f) = spot_freq_hz {
        req.spot_freq_hz = f;
    }
    req.pelgrom = pelgrom.map(|p| p.inner);
    if let Some(t) = temp_k {
        req.temp_k = t;
    }
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_analog_ic_from_plans_native(netlist, dc_plan, dc_x, noise_plan.as_ref(), &req)
}

#[wasm_bindgen(js_name = approxPowerSsa)]
#[allow(clippy::too_many_arguments)]
pub fn approx_power_ssa(
    netlist: &ZymNonlinearNetlist,
    period: f64,
    out_p: u32,
    out_n: u32,
    input_source: Option<usize>,
    inductor_elem: Option<usize>,
    duty_cycle: Option<f64>,
    params: Option<Vec<f64>>,
    pss_options: Option<js_sys::Object>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymPowerSsaApproxResult> {
    let pss_cfg = wasm_shooting_pss_config(period, &pss_options)?;
    let params_vec = params.unwrap_or_default();
    let mut req = PowerSsaRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.inductor_elem = inductor_elem;
    req.duty_cycle = duty_cycle;
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_power_ssa_native(netlist, &pss_cfg, &req)
}

#[wasm_bindgen(js_name = approxPowerSsaFromPlan)]
#[allow(clippy::too_many_arguments)]
pub fn approx_power_ssa_from_plan(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymShootingPssPlan,
    traj: &[f64],
    out_p: u32,
    out_n: u32,
    input_source: Option<usize>,
    inductor_elem: Option<usize>,
    duty_cycle: Option<f64>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymPowerSsaApproxResult> {
    let params_vec = params.unwrap_or_default();
    let mut req = PowerSsaRequest::new(NodeId(out_p), NodeId(out_n), &params_vec);
    req.input_source = input_source;
    req.inductor_elem = inductor_elem;
    req.duty_cycle = duty_cycle;
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_power_ssa_from_plan_native(netlist, plan, traj, &req)
}

#[wasm_bindgen(js_name = approxOscLeeson)]
#[allow(clippy::too_many_arguments)]
pub fn approx_osc_leeson(
    netlist: &ZymNonlinearNetlist,
    f0_hint: f64,
    harmonics: usize,
    tank_p: Option<u32>,
    tank_n: Option<u32>,
    offsets_hz: Option<Vec<f64>>,
    params: Option<Vec<f64>>,
    phase_unknown: Option<u32>,
    f0_guess: Option<f64>,
    x_init: Option<Vec<f64>>,
    temp_k: Option<f64>,
    f_floor: Option<f64>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymOscLeesonApproxResult> {
    let mut auto_cfg = AutonomousHbConfig::new(f0_hint, harmonics);
    auto_cfg.phase_unknown = phase_unknown;
    auto_cfg.startup = match (f0_guess, x_init) {
        (Some(f0_hz), Some(x_init)) => AutoStartup::Guess { f0_hz, x_init },
        (None, None) => AutoStartup::TransientFft {
            t_stop: None,
            n_steps: 4096,
            kick_node: None,
            kick_v: 5.0e-3,
        },
        _ => {
            return Err(invalid(
                "f0Guess and xInit must both be provided for Guess startup",
            ))
        }
    };
    let mut pnoise_cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg);
    if let Some(t) = temp_k {
        pnoise_cfg = pnoise_cfg.with_temp_k(t);
    }
    if let Some(fl) = f_floor {
        pnoise_cfg = pnoise_cfg.with_f_floor(fl);
    }
    let offsets_vec = offsets_hz.unwrap_or_default();
    let params_vec = params.unwrap_or_default();
    let mut req = OscLeesonRequest::new(&offsets_vec, &params_vec);
    req.tank_p = tank_p.map(NodeId);
    req.tank_n = tank_n.map(NodeId);
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_osc_leeson_native(netlist, &pnoise_cfg, &req)
}

fn extract_js_pnoise_result(
    plan: &ZymAutonomousPnoisePlan,
    obj: &JsValue,
    offsets_hz: &[f64],
) -> Result<AutonomousPnoiseResult> {
    let get_val = |k: &str| -> Result<JsValue> {
        js_sys::Reflect::get(obj, &JsValue::from_str(k))
            .map_err(|_| invalid(format!("pnoiseRes missing '{k}'")))
    };
    let get_f64 = |k: &str| -> Result<f64> {
        get_val(k)?
            .as_f64()
            .ok_or_else(|| invalid(format!("pnoiseRes.{k} must be a number")))
    };
    let get_vec = |k: &str| -> Result<Vec<f64>> {
        let v = get_val(k)?;
        let arr = js_sys::Float64Array::from(v);
        Ok(arr.to_vec())
    };
    let converged = get_val("converged")?.as_bool().unwrap_or(false);
    let summary = AutonomousPnoiseSummary {
        hb: AutonomousHbSummary {
            f_osc_hz: get_f64("fOscHz")?,
            omega0: get_f64("omega0")?,
            phase_unknown: get_val("phaseUnknown")
                .ok()
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as u32,
            iterations: 1,
            residual_inf: 0.0,
            converged,
        },
        ppv_norm_c: get_f64("ppvNormC")?,
        f_corner_1f3_hz: get_f64("fCorner1f3Hz")?,
        p_dc_w: get_f64("pDcW")?,
        ppv_null_residual: get_f64("ppvNullResidual")?,
        biortho_error: get_f64("biorthoError")?,
    };
    Ok(AutonomousPnoiseResult {
        summary,
        spectrum: get_vec("spectrum")?,
        offsets_hz: offsets_hz.to_vec(),
        pn_linear: get_vec("pnLinear")?,
        dbc_per_hz: get_vec("dbcPerHz")?,
        white_dbc_per_hz: get_vec("whiteDbcPerHz")?,
        flicker_dbc_per_hz: get_vec("flickerDbcPerHz")?,
        fom_db: get_vec("fomDb")?,
        device_pn: get_vec("devicePn")?,
        device_names: plan
            .plan
            .device_names()
            .into_iter()
            .map(str::to_string)
            .collect(),
    })
}

#[wasm_bindgen(js_name = approxOscLeesonFromPlan)]
#[allow(clippy::too_many_arguments)]
pub fn approx_osc_leeson_from_plan(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymAutonomousPnoisePlan,
    pnoise_res: &JsValue,
    offsets_hz: &[f64],
    tank_p: Option<u32>,
    tank_n: Option<u32>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymOscLeesonApproxResult> {
    let res = extract_js_pnoise_result(plan, pnoise_res, offsets_hz)?;
    let params_vec = params.unwrap_or_default();
    let mut req = OscLeesonRequest::new(offsets_hz, &params_vec);
    req.tank_p = tank_p.map(NodeId);
    req.tank_n = tank_n.map(NodeId);
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_osc_leeson_from_plan_native(netlist, plan, &res, &req)
}

#[wasm_bindgen(js_name = approxRfIip3)]
#[allow(clippy::too_many_arguments)]
pub fn approx_rf_iip3(
    netlist: &mut ZymNonlinearNetlist,
    out_node: u32,
    load_resistance: f64,
    f1: f64,
    f2: f64,
    tone_sources: &js_sys::Array,
    truncation: Option<String>,
    order: Option<usize>,
    h1: Option<usize>,
    h2: Option<usize>,
    out_n: Option<u32>,
    input_source: Option<usize>,
    drive: Option<String>,
    r_ref: Option<f64>,
    params: Option<Vec<f64>>,
    hb_options: Option<js_sys::Object>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymRfIip3ApproxResult> {
    let trunc = wasm_two_tone_truncation(truncation.as_deref(), order, h1, h2)?;
    let sources = parse_wasm_two_tone_sources(&netlist.ctx, &mut netlist.net, tone_sources)?;
    let hb_cfg = wasm_two_tone_hb_config(f1, f2, trunc, sources, &hb_options)?;
    let conv = parse_drive_convention(drive.as_deref(), r_ref)?;
    let params_vec = params.unwrap_or_default();
    let mut req = RfIip3Request::new(NodeId(out_node), load_resistance, conv, &params_vec);
    if let Some(on) = out_n {
        req.out_n = NodeId(on);
    }
    req.input_source = input_source;
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_rf_iip3_native(netlist, &hb_cfg, &req)
}

#[wasm_bindgen(js_name = approxRfIip3FromPlan)]
#[allow(clippy::too_many_arguments)]
pub fn approx_rf_iip3_from_plan(
    netlist: &ZymNonlinearNetlist,
    plan: &ZymTwoToneHbPlan,
    spectrum: &[f64],
    out_node: u32,
    load_resistance: f64,
    out_n: Option<u32>,
    input_source: Option<usize>,
    drive: Option<String>,
    r_ref: Option<f64>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymRfIip3ApproxResult> {
    let conv = parse_drive_convention(drive.as_deref(), r_ref)?;
    let params_vec = params.unwrap_or_default();
    let mut req = RfIip3Request::new(NodeId(out_node), load_resistance, conv, &params_vec);
    if let Some(on) = out_n {
        req.out_n = NodeId(on);
    }
    req.input_source = input_source;
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_rf_iip3_from_plan_native(netlist, plan, spectrum, &req)
}

#[wasm_bindgen(js_name = extractDeviceTaylor3AtDc)]
pub fn extract_device_taylor3_at_dc(
    netlist: &ZymNonlinearNetlist,
    dev_idx: usize,
    dc_x: &[f64],
    params: Option<Vec<f64>>,
    ctrl_port_idx: Option<usize>,
) -> Result<js_sys::Float64Array> {
    let params_vec = params.unwrap_or_default();
    let jet = extract_device_taylor3_at_dc_native(
        netlist,
        dev_idx,
        dc_x,
        &params_vec,
        ctrl_port_idx.unwrap_or(0),
    )?;
    Ok(f64_array(&jet))
}

pub fn approx_loop_stability_native(
    netlist: &ZymNonlinearNetlist,
    req: &LoopStabilityRequest<'_>,
) -> Result<ZymLoopStabilityApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_loop_stability(&out_arena, &netlist.net, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymLoopStabilityApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_loop_stability_from_plan_native(
    netlist: &ZymNonlinearNetlist,
    dc_plan: &ZymNonlinearDcPlan,
    dc_x: &[f64],
    req: &LoopStabilityRequest<'_>,
) -> Result<ZymLoopStabilityApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw =
        rs_approx_loop_stability_from_plan(&out_arena, &netlist.net, &dc_plan.plan, dc_x, req)
            .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymLoopStabilityApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_switched_cap_native(
    netlist: &ZymNonlinearNetlist,
    hb_cfg: &HbConfig,
    req: &SwitchedCapRequest<'_>,
) -> Result<ZymSwitchedCapApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_switched_cap(&out_arena, &netlist.net, hb_cfg, req)
        .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymSwitchedCapApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

pub fn approx_switched_cap_from_plans_native(
    netlist: &ZymNonlinearNetlist,
    pac_plan: &ZymHbPacPlan,
    pnoise_plan: Option<&ZymHbPnoisePlan>,
    req: &SwitchedCapRequest<'_>,
) -> Result<ZymSwitchedCapApproxResult> {
    let out_arena = netlist.ctx.read()?;
    let raw = rs_approx_switched_cap_from_plans(
        &out_arena,
        &netlist.net,
        &pac_plan.plan,
        pnoise_plan.map(|p| &p.plan),
        req,
    )
    .map_err(|e| invalid(e.to_string()))?;
    Ok(ZymSwitchedCapApproxResult {
        ctx: Arc::clone(&netlist.ctx),
        raw,
    })
}

#[wasm_bindgen(js_name = approxLoopStability)]
#[allow(clippy::too_many_arguments)]
pub fn approx_loop_stability(
    netlist: &ZymNonlinearNetlist,
    break_elem: Option<usize>,
    break_node: Option<u32>,
    downstream_elems: Option<Vec<usize>>,
    f_min: Option<f64>,
    f_max: Option<f64>,
    n_grid: Option<usize>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymLoopStabilityApproxResult> {
    let params_vec = params.unwrap_or_default();
    let req = LoopStabilityRequest {
        break_elem,
        break_node: break_node.map(NodeId),
        downstream_elems: downstream_elems.unwrap_or_default(),
        f_min: f_min.unwrap_or(1.0),
        f_max: f_max.unwrap_or(1.0e9),
        n_grid: n_grid.unwrap_or(64),
        params: &params_vec,
        config: config.map_or_else(ApproxConfig::default, |c| c.inner),
    };
    approx_loop_stability_native(netlist, &req)
}

#[wasm_bindgen(js_name = approxLoopStabilityFromPlan)]
#[allow(clippy::too_many_arguments)]
pub fn approx_loop_stability_from_plan(
    netlist: &ZymNonlinearNetlist,
    dc_plan: &ZymNonlinearDcPlan,
    dc_x: &[f64],
    break_elem: Option<usize>,
    break_node: Option<u32>,
    downstream_elems: Option<Vec<usize>>,
    f_min: Option<f64>,
    f_max: Option<f64>,
    n_grid: Option<usize>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymLoopStabilityApproxResult> {
    let params_vec = params.unwrap_or_default();
    let req = LoopStabilityRequest {
        break_elem,
        break_node: break_node.map(NodeId),
        downstream_elems: downstream_elems.unwrap_or_default(),
        f_min: f_min.unwrap_or(1.0),
        f_max: f_max.unwrap_or(1.0e9),
        n_grid: n_grid.unwrap_or(64),
        params: &params_vec,
        config: config.map_or_else(ApproxConfig::default, |c| c.inner),
    };
    approx_loop_stability_from_plan_native(netlist, dc_plan, dc_x, &req)
}

#[wasm_bindgen(js_name = approxSwitchedCap)]
#[allow(clippy::too_many_arguments)]
pub fn approx_switched_cap(
    netlist: &ZymNonlinearNetlist,
    in_source: usize,
    out_p: u32,
    out_n: Option<u32>,
    f_clk: Option<f64>,
    harmonics: Option<usize>,
    phi1_switches: Option<Vec<usize>>,
    phi2_switches: Option<Vec<usize>>,
    f_sig_grid: Option<Vec<f64>>,
    temp_k: Option<f64>,
    compute_ktc_noise: Option<bool>,
    hb_options: Option<js_sys::Object>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymSwitchedCapApproxResult> {
    let clk_hz = f_clk.unwrap_or(1.0e6);
    let hb_cfg = hb_config(clk_hz, harmonics.unwrap_or(7), &hb_options)?;
    let params_vec = params.unwrap_or_default();
    let mut req = SwitchedCapRequest::new(
        in_source,
        NodeId(out_p),
        NodeId(out_n.unwrap_or(0)),
        clk_hz,
        &params_vec,
    );
    req.phi1_switches = phi1_switches.unwrap_or_default();
    req.phi2_switches = phi2_switches.unwrap_or_default();
    if let Some(grid) = f_sig_grid {
        if !grid.is_empty() {
            req.f_sig_grid = grid;
        }
    }
    if let Some(tk) = temp_k {
        req.temp_k = tk;
    }
    if let Some(ktc) = compute_ktc_noise {
        req.compute_ktc_noise = ktc;
    }
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_switched_cap_native(netlist, &hb_cfg, &req)
}

#[wasm_bindgen(js_name = approxSwitchedCapFromPlans)]
#[allow(clippy::too_many_arguments)]
pub fn approx_switched_cap_from_plans(
    netlist: &ZymNonlinearNetlist,
    pac_plan: &ZymHbPacPlan,
    in_source: usize,
    out_p: u32,
    out_n: Option<u32>,
    f_clk: Option<f64>,
    pnoise_plan: Option<ZymHbPnoisePlan>,
    phi1_switches: Option<Vec<usize>>,
    phi2_switches: Option<Vec<usize>>,
    f_sig_grid: Option<Vec<f64>>,
    temp_k: Option<f64>,
    compute_ktc_noise: Option<bool>,
    params: Option<Vec<f64>>,
    config: Option<ZymApproxConfig>,
) -> Result<ZymSwitchedCapApproxResult> {
    let clk_hz = f_clk.unwrap_or(1.0e6);
    let params_vec = params.unwrap_or_default();
    let mut req = SwitchedCapRequest::new(
        in_source,
        NodeId(out_p),
        NodeId(out_n.unwrap_or(0)),
        clk_hz,
        &params_vec,
    );
    req.phi1_switches = phi1_switches.unwrap_or_default();
    req.phi2_switches = phi2_switches.unwrap_or_default();
    if let Some(grid) = f_sig_grid {
        if !grid.is_empty() {
            req.f_sig_grid = grid;
        }
    }
    if let Some(tk) = temp_k {
        req.temp_k = tk;
    }
    if let Some(ktc) = compute_ktc_noise {
        req.compute_ktc_noise = ktc;
    }
    if let Some(cfg) = config {
        req.config = cfg.inner;
    }
    approx_switched_cap_from_plans_native(netlist, pac_plan, pnoise_plan.as_ref(), &req)
}
