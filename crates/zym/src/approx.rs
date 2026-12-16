//! `Context`-wired wrapper over [`zym_circuit::approx`] returning first-class [`Expr`] formulas.
//!
//! ```rust
//! use zym::circuit::{EkvMosValues, ElemValue, MosPolarity, NonlinearNetlist, GND};
//! use zym::circuit::approx::{approx_analog_ic, AnalogIcRequest, PelgromParams};
//! use zym::prelude::*;
//!
//! let mut net = NonlinearNetlist::new();
//! let vdd = net.node("vdd");
//! let vin = net.node("vin");
//! let gate = net.node("gate");
//! let out = net.node("out");
//! net.add_vsrc(vdd, GND, 1.8);
//! net.add_vsrc(vin, GND, 0.72);
//! net.add_resistor(vin, gate, 100.0);
//! net.add_resistor(vdd, out, 10_000.0);
//! net.add_capacitor(out, GND, 1.0e-12);
//! let mut m1 = EkvMosValues::with_geometry(20.0e-6, 0.5e-6, 1.8e-4, 0.45);
//! m1.polarity = MosPolarity::Nmos;
//! m1.lambda = ElemValue::Numeric(0.05);
//! m1.cox = ElemValue::Numeric(8.5e-3);
//! net.add_ekv_mos_values(out, gate, GND, GND, &m1).unwrap();
//!
//! let ctx = Context::new();
//! let mut req = AnalogIcRequest::new(out, GND, &[]);
//! req.input_source = Some(1);
//! req.pelgrom = Some(PelgromParams::default());
//! let res = approx_analog_ic(&ctx, &net, &req).unwrap();
//! assert!(res.dc_gain.certified);
//! let _expr: Expr = &res.dc_gain.formula + ctx.symbol("delta");
//! ```

pub use zym_circuit::approx::{
    extract_device_taylor3_at_dc, ActiveRegime, AnalogIcRequest, ApproxConfig, DropStage,
    DroppedTerm, OscLeesonRequest, PelgromParams, PowerSsaRequest, RfDriveConvention,
    RfIip3Request, SensitivityEntry, SymbolLevel,
};
use zym_circuit::{
    AutonomousPnoiseConfig, AutonomousPnoisePlan, AutonomousPnoiseResult, CircuitError, NoisePlan,
    NonlinearDcPlan, NonlinearNetlist, ShootingPssConfig, ShootingPssPlan, TwoToneHbConfig,
    TwoToneHbPlan,
};

use crate::context::Context;
use crate::expr::Expr;

/// Certified symbolic approximation report with [`Expr`] bound to a [`Context`].
#[derive(Clone, Debug)]
pub struct ApproxReport {
    pub formula: Expr,
    pub latex: String,
    pub rel_error: f64,
    pub err_db: Option<f64>,
    pub oracle_value: f64,
    pub approx_value: f64,
    pub active_regime: ActiveRegime,
    pub regime_margin: Option<f64>,
    pub certified: bool,
    pub symbol_bindings: Vec<(String, f64)>,
    pub sensitivity_ranking: Vec<SensitivityEntry>,
    pub dropped_terms: Vec<DroppedTerm>,
}

impl ApproxReport {
    /// Converts a raw engine report whose `ExprId` was interned into `ctx`'s arena.
    pub fn from_raw(ctx: &Context, raw: zym_circuit::approx::ApproxReport) -> Self {
        Self {
            formula: ctx.wrap_raw(raw.formula),
            latex: raw.latex,
            rel_error: raw.rel_error,
            err_db: raw.err_db,
            oracle_value: raw.oracle_value,
            approx_value: raw.approx_value,
            active_regime: raw.active_regime,
            regime_margin: raw.regime_margin,
            certified: raw.certified,
            symbol_bindings: raw.symbol_bindings,
            sensitivity_ranking: raw.sensitivity_ranking,
            dropped_terms: raw.dropped_terms,
        }
    }
}

/// Composite result for Template ① (Analog IC small-signal, poles/zeros, noise, mismatch).
#[derive(Clone, Debug)]
pub struct AnalogIcApproxResult {
    pub dc_gain: ApproxReport,
    pub transfer: ApproxReport,
    pub dominant_poles: Vec<ApproxReport>,
    pub dominant_zeros: Vec<ApproxReport>,
    pub inoise_psd: Option<ApproxReport>,
    pub offset_variance: Option<ApproxReport>,
}

impl AnalogIcApproxResult {
    pub fn from_raw(ctx: &Context, raw: zym_circuit::approx::AnalogIcApproxResult) -> Self {
        Self {
            dc_gain: ApproxReport::from_raw(ctx, raw.dc_gain),
            transfer: ApproxReport::from_raw(ctx, raw.transfer),
            dominant_poles: raw
                .dominant_poles
                .into_iter()
                .map(|r| ApproxReport::from_raw(ctx, r))
                .collect(),
            dominant_zeros: raw
                .dominant_zeros
                .into_iter()
                .map(|r| ApproxReport::from_raw(ctx, r))
                .collect(),
            inoise_psd: raw.inoise_psd.map(|r| ApproxReport::from_raw(ctx, r)),
            offset_variance: raw.offset_variance.map(|r| ApproxReport::from_raw(ctx, r)),
        }
    }
}

/// Composite result for Template ② (Hard-switching power converter SSA, RHP zero & ripple).
#[derive(Clone, Debug)]
pub struct PowerSsaApproxResult {
    pub conversion_ratio: ApproxReport,
    pub control_to_output: Option<ApproxReport>,
    pub rhp_zero: Option<ApproxReport>,
    pub inductor_ripple: ApproxReport,
    pub output_ripple: ApproxReport,
}

impl PowerSsaApproxResult {
    pub fn from_raw(ctx: &Context, raw: zym_circuit::approx::PowerSsaApproxResult) -> Self {
        Self {
            conversion_ratio: ApproxReport::from_raw(ctx, raw.conversion_ratio),
            control_to_output: raw
                .control_to_output
                .map(|r| ApproxReport::from_raw(ctx, r)),
            rhp_zero: raw.rhp_zero.map(|r| ApproxReport::from_raw(ctx, r)),
            inductor_ripple: ApproxReport::from_raw(ctx, raw.inductor_ripple),
            output_ripple: ApproxReport::from_raw(ctx, raw.output_ripple),
        }
    }
}

/// Composite result for Template ③A (Autonomous LC / Ring oscillator Leeson phase noise).
#[derive(Clone, Debug)]
pub struct OscLeesonApproxResult {
    pub phase_noise: ApproxReport,
    pub f0: ApproxReport,
    pub q_loaded: ApproxReport,
    pub excess_noise_factor: ApproxReport,
}

impl OscLeesonApproxResult {
    pub fn from_raw(ctx: &Context, raw: zym_circuit::approx::OscLeesonApproxResult) -> Self {
        Self {
            phase_noise: ApproxReport::from_raw(ctx, raw.phase_noise),
            f0: ApproxReport::from_raw(ctx, raw.f0),
            q_loaded: ApproxReport::from_raw(ctx, raw.q_loaded),
            excess_noise_factor: ApproxReport::from_raw(ctx, raw.excess_noise_factor),
        }
    }
}

/// Composite result for Template ③B (Two-tone RF 3rd-order weak-nonlinearity IIP3).
#[derive(Clone, Debug)]
pub struct RfIip3ApproxResult {
    pub iip3_v: ApproxReport,
    pub iip3_dbm: ApproxReport,
    pub g1: f64,
    pub g2: f64,
    pub g3: f64,
    pub pass2_feedback_active: bool,
}

impl RfIip3ApproxResult {
    pub fn from_raw(ctx: &Context, raw: zym_circuit::approx::RfIip3ApproxResult) -> Self {
        Self {
            iip3_v: ApproxReport::from_raw(ctx, raw.iip3_v),
            iip3_dbm: ApproxReport::from_raw(ctx, raw.iip3_dbm),
            g1: raw.g1,
            g2: raw.g2,
            g3: raw.g3,
            pass2_feedback_active: raw.pass2_feedback_active,
        }
    }
}

/// One-shot Template ① wrapper returning [`Expr`]-bound results on `ctx`.
pub fn approx_analog_ic(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    req: &AnalogIcRequest<'_>,
) -> Result<AnalogIcApproxResult, CircuitError> {
    let raw =
        ctx.with_arena(|out_arena| zym_circuit::approx::approx_analog_ic(out_arena, netlist, req))?;
    Ok(AnalogIcApproxResult::from_raw(ctx, raw))
}

/// Borrowed-state Template ① fast path returning [`Expr`]-bound results on `ctx`.
pub fn approx_analog_ic_from_plans(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    dc_plan: &NonlinearDcPlan,
    dc_x: &[f64],
    noise_plan: Option<&NoisePlan>,
    req: &AnalogIcRequest<'_>,
) -> Result<AnalogIcApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_analog_ic_from_plans(
            out_arena, netlist, dc_plan, dc_x, noise_plan, req,
        )
    })?;
    Ok(AnalogIcApproxResult::from_raw(ctx, raw))
}

/// One-shot Template ② wrapper returning [`Expr`]-bound results on `ctx`.
pub fn approx_power_ssa(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    pss_config: &ShootingPssConfig,
    req: &PowerSsaRequest<'_>,
) -> Result<PowerSsaApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_power_ssa(out_arena, netlist, pss_config, req)
    })?;
    Ok(PowerSsaApproxResult::from_raw(ctx, raw))
}

/// Borrowed-state Template ② fast path returning [`Expr`]-bound results on `ctx`.
pub fn approx_power_ssa_from_plan(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    plan: &ShootingPssPlan,
    traj: &[f64],
    req: &PowerSsaRequest<'_>,
) -> Result<PowerSsaApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_power_ssa_from_plan(out_arena, netlist, plan, traj, req)
    })?;
    Ok(PowerSsaApproxResult::from_raw(ctx, raw))
}

/// One-shot Template ③A wrapper returning [`Expr`]-bound results on `ctx`.
pub fn approx_osc_leeson(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    pnoise_cfg: &AutonomousPnoiseConfig,
    req: &OscLeesonRequest<'_>,
) -> Result<OscLeesonApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_osc_leeson(out_arena, netlist, pnoise_cfg, req)
    })?;
    Ok(OscLeesonApproxResult::from_raw(ctx, raw))
}

/// Borrowed-state Template ③A fast path returning [`Expr`]-bound results on `ctx`.
pub fn approx_osc_leeson_from_plan(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    plan: &AutonomousPnoisePlan,
    pnoise_res: &AutonomousPnoiseResult,
    req: &OscLeesonRequest<'_>,
) -> Result<OscLeesonApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_osc_leeson_from_plan(out_arena, netlist, plan, pnoise_res, req)
    })?;
    Ok(OscLeesonApproxResult::from_raw(ctx, raw))
}

/// One-shot Template ③B wrapper returning [`Expr`]-bound results on `ctx`.
pub fn approx_rf_iip3(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    hb_config: &TwoToneHbConfig,
    req: &RfIip3Request<'_>,
) -> Result<RfIip3ApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_rf_iip3(out_arena, netlist, hb_config, req)
    })?;
    Ok(RfIip3ApproxResult::from_raw(ctx, raw))
}

/// Borrowed-state Template ③B fast path returning [`Expr`]-bound results on `ctx`.
pub fn approx_rf_iip3_from_plan(
    ctx: &Context,
    netlist: &NonlinearNetlist,
    plan: &TwoToneHbPlan,
    spectrum: &[f64],
    req: &RfIip3Request<'_>,
) -> Result<RfIip3ApproxResult, CircuitError> {
    let raw = ctx.with_arena(|out_arena| {
        zym_circuit::approx::approx_rf_iip3_from_plan(out_arena, netlist, plan, spectrum, req)
    })?;
    Ok(RfIip3ApproxResult::from_raw(ctx, raw))
}
