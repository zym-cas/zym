//! Unified Symbolic-to-Sizing Reverse Synthesis & O(1) Adjoint Closed-Loop Design Engine (Batch A2b).
//!
//! Closes the Forward <-> Reverse analog/power/RF circuit design loop:
//! 1. **Stage 1 — Symbolic Formula Inversion & EKV `gm/Id` Physical Warm-Start**:
//!    Runs Batch A1/A2a symbolic templates inside a temporary `private_arena()`,
//!    performs greedy triangular peeling over `ApproxReport` equations with
//!    `zym_rules::solve::{invert, solve_expr}` (preserving symbolic design
//!    equations before numeric substitution), applies exact EKV `gm/Id` inverse
//!    mapping for physical MOSFET `(W, L, I_bias)`, and optionally polishes
//!    coupled algebraic blocks via bounded damped Gauss-Newton.
//! 2. **Stage 2 — Pure-Rust Box-Constrained L-BFGS-B + O(1) Adjoint Oracles**:
//!    Drives [`minimize_with_workspace_into`] using Zym's exact coupled DC->AC
//!    IFT UGF/PM adjoint, Noise adjoint, Periodic Shooting VJP, Autonomous PPV
//!    phase-noise VJP, and Two-Tone HB IM3/IIP3 VJP across all parameters in O(1).
//! 3. **Stage 3 — Post-Sizing Symbolic Re-Certification**:
//!    Re-runs the forward symbolic template at `opt_params` into caller
//!    `out_arena` and attaches certified `ApproxReport` formulas.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{LN_10, PI, TAU};

use zym_core::{private_arena, Arena, ExprId, RegionKind, SimdMode, SymbolId};
use zym_syntax::format_latex;

use super::analog_ic::{approx_analog_ic_from_plans, AnalogIcRequest};
use super::generalized_sag::eval_expr_f64_cached;
use super::lbfgsb::{minimize_with_workspace_into, LbfgsbConfig, LbfgsbWorkspace, VarScale};
use super::loop_stability::{approx_loop_stability_from_plan, LoopStabilityRequest};
use super::power_ssa::{approx_power_ssa_from_plan, PowerSsaRequest};
use super::report::{ApproxConfig, ApproxReport, RfDriveConvention};
use super::rf_osc::{
    approx_osc_leeson_from_plan, approx_rf_iip3_from_plan, OscLeesonRequest, RfIip3Request,
};
use crate::ac_plan::{AcPlanConfig, SparseAcPlan};
use crate::dc_ac_adjoint::CoupledDcAcAdjointPlan;
use crate::dc_nonlinear::{DcSolveConfig, NonlinearAcTemplate, NonlinearDcPlan, NonlinearNetlist};
use crate::ekv::{MosOpPoint, EKV_DEFAULT_UT};
use crate::hb2::{TwoToneHbConfig, TwoToneHbPlan};
use crate::hb_auto_pnoise::{
    AutonomousPnoiseConfig, AutonomousPnoisePlan, AutonomousPnoiseSummary,
};
use crate::netlist::{ElemValue, Element, NodeId, GND};
use crate::noise::{NoiseConfig, NoisePlan, DEFAULT_TEMP_K};
use crate::shooting_pss::{ShootingPssConfig, ShootingPssPlan};
use crate::CircuitError;

// ======================================================================
// Platform Timing Helper (`wasm32` Safe)
// ======================================================================

#[cfg(not(target_arch = "wasm32"))]
struct Timer(std::time::Instant);

#[cfg(not(target_arch = "wasm32"))]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self(std::time::Instant::now())
    }
    #[inline]
    fn ms(&self) -> f64 {
        self.0.elapsed().as_secs_f64() * 1.0e3
    }
}

#[cfg(target_arch = "wasm32")]
struct Timer;

#[cfg(target_arch = "wasm32")]
impl Timer {
    #[inline]
    fn start() -> Self {
        Self
    }
    #[inline]
    fn ms(&self) -> f64 {
        0.0
    }
}

// ======================================================================
// Public Unified Sizing Data Types
// ======================================================================

impl From<super::lbfgsb::LbfgsbError> for CircuitError {
    fn from(e: super::lbfgsb::LbfgsbError) -> Self {
        CircuitError::Shape(e.to_string())
    }
}

/// Bounded optimization variable mapped to a named netlist parameter.
#[derive(Clone, Debug)]
pub struct DesignVar {
    pub name: String,
    pub lb: f64,
    pub ub: f64,
    pub scale: VarScale,
    pub initial_hint: Option<f64>,
}

impl DesignVar {
    /// Creates a bounded design variable with no initial override.
    pub fn new(name: impl Into<String>, lb: f64, ub: f64, scale: VarScale) -> Self {
        Self {
            name: name.into(),
            lb,
            ub,
            scale,
            initial_hint: None,
        }
    }

    /// Attaches an explicit physical initial guess.
    pub fn with_initial_hint(mut self, hint: f64) -> Self {
        self.initial_hint = Some(hint);
        self
    }

    /// Returns the scale-aware box midpoint (or clamped `initial_hint` when present).
    pub fn baseline_guess(&self) -> f64 {
        if let Some(h) = self.initial_hint {
            if h.is_finite() {
                return clamp_interior(h, self.lb, self.ub, self.scale);
            }
        }
        match self.scale {
            VarScale::Linear | VarScale::Logit => 0.5 * (self.lb + self.ub),
            VarScale::Log => (self.lb.max(1e-300) * self.ub.max(1e-300)).sqrt(),
        }
    }
}

/// Direction of a declarative specification target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecSense {
    /// Equality constraint `|metric - target| <= tol`.
    Eq,
    /// Lower bound constraint `metric >= target - tol`.
    Ge,
    /// Upper bound constraint `metric <= target + tol`.
    Le,
}

impl SpecSense {
    pub fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ge => "ge",
            Self::Le => "le",
        }
    }
}

/// Declarative target specification for closed-loop circuit sizing.
#[derive(Clone, Debug)]
pub struct SpecTarget {
    pub metric: String,
    pub sense: SpecSense,
    pub target: f64,
    pub weight: f64,
    pub tol: f64,
}

impl SpecTarget {
    /// Creates an equality target (`metric == target` within `tol`).
    pub fn eq(metric: impl Into<String>, target: f64, tol: f64) -> Self {
        Self {
            metric: metric.into(),
            sense: SpecSense::Eq,
            target,
            weight: 1.0,
            tol,
        }
    }

    /// Creates a lower-bound target (`metric >= target - tol`).
    pub fn ge(metric: impl Into<String>, target: f64, tol: f64) -> Self {
        Self {
            metric: metric.into(),
            sense: SpecSense::Ge,
            target,
            weight: 1.0,
            tol,
        }
    }

    /// Creates an upper-bound target (`metric <= target + tol`).
    pub fn le(metric: impl Into<String>, target: f64, tol: f64) -> Self {
        Self {
            metric: metric.into(),
            sense: SpecSense::Le,
            target,
            weight: 1.0,
            tol,
        }
    }

    /// Sets relative loss weighting (`default: 1.0`).
    pub fn with_weight(mut self, weight: f64) -> Self {
        self.weight = weight;
        self
    }
}

/// Configuration for the symbolic warm-start + L-BFGS-B sizing loop.
#[derive(Clone, Debug)]
pub struct SizingConfig {
    pub max_iters: usize,
    pub gtol: f64,
    pub ftol: f64,
    pub memory_m: usize,
    pub penalty_weight: f64,
    pub regime_barrier_weight: f64,
    pub use_symbolic_warm_start: bool,
    pub recertify_final: bool,
    pub approx_config: ApproxConfig,
}

impl Default for SizingConfig {
    fn default() -> Self {
        Self {
            max_iters: 60,
            gtol: 1e-6,
            ftol: 1e-10,
            memory_m: 8,
            penalty_weight: 100.0,
            regime_barrier_weight: 10.0,
            use_symbolic_warm_start: true,
            recertify_final: true,
            approx_config: ApproxConfig::default(),
        }
    }
}

/// Record of one Stage-1 symbolic inversion step producing an initial design-variable value.
#[derive(Clone, Debug)]
pub struct SymbolicInitStep {
    pub metric: String,
    pub formula_latex: String,
    pub solved_var: String,
    pub solved_expr_latex: String,
    pub value: f64,
    pub clamped: bool,
}

/// Quantitative before/after evaluation of one specification metric.
#[derive(Clone, Debug)]
pub struct SizingMetricResult {
    pub metric: String,
    pub init_value: f64,
    pub final_value: f64,
    pub target: f64,
    pub sense: SpecSense,
    pub satisfied: bool,
}

/// Full closed-loop sizing result with symbolic trace, optimal parameters, and
/// post-sizing certified symbolic formulas.
#[derive(Clone, Debug)]
pub struct SizingResult {
    pub init_params: Vec<(String, f64)>,
    pub opt_params: Vec<(String, f64)>,
    pub symbolic_trace: Vec<SymbolicInitStep>,
    pub metrics: Vec<SizingMetricResult>,
    pub final_reports: Vec<ApproxReport>,
    pub lbfgsb_iters: usize,
    pub oracle_evals: usize,
    pub warm_start_ms: f64,
    pub opt_ms: f64,
    pub recertify_ms: f64,
    pub wall_time_ms: f64,
    pub converged: bool,
    pub all_specs_met: bool,
}

// ======================================================================
// Shared Parameter Mapping, Bounds, and Smooth Spec Penalties
// ======================================================================

#[inline]
fn clamp_interior(v: f64, lb: f64, ub: f64, scale: VarScale) -> f64 {
    if ub - lb <= 1e-15 {
        return 0.5 * (lb + ub);
    }
    match scale {
        VarScale::Log => {
            let lo = lb * 1.001;
            let hi = ub / 1.001;
            if lo < hi {
                v.clamp(lo, hi)
            } else {
                v.clamp(lb, ub)
            }
        }
        VarScale::Linear | VarScale::Logit => {
            let margin = 1e-5 * (ub - lb);
            v.clamp(lb + margin, ub - margin)
        }
    }
}

#[inline]
fn metric_is_log_unit(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with("_db")
        || lower.ends_with("_dbm")
        || lower.ends_with("_dbc")
        || lower.ends_with("_deg")
        || lower == "pm"
}

#[inline]
fn spec_scale(metric: &str, target: f64) -> f64 {
    if metric_is_log_unit(metric) {
        target.abs().max(10.0)
    } else {
        target.abs().max(1e-12)
    }
}

#[inline]
fn spec_satisfied(sense: SpecSense, val: f64, target: f64, tol: f64) -> bool {
    if !val.is_finite() {
        return false;
    }
    match sense {
        SpecSense::Eq => (val - target).abs() <= tol,
        SpecSense::Ge => val >= target - tol,
        SpecSense::Le => val <= target + tol,
    }
}

fn accumulate_spec_losses(
    specs: &[SpecTarget],
    metric_vals: &[f64],
    penalty_weight: f64,
    dloss_dmetric: &mut [f64],
) -> (f64, bool) {
    dloss_dmetric.fill(0.0);
    let mut loss = 0.0;
    let mut all_ok = true;
    for (i, sp) in specs.iter().enumerate() {
        let v = metric_vals[i];
        let ok = spec_satisfied(sp.sense, v, sp.target, sp.tol);
        all_ok &= ok;
        if sp.weight <= 0.0 {
            continue;
        }
        let scale = spec_scale(&sp.metric, sp.target);
        let w = sp.weight * penalty_weight;
        let r = (v - sp.target) / scale;
        match sp.sense {
            SpecSense::Eq => {
                loss += 0.5 * w * r * r;
                dloss_dmetric[i] = w * r / scale;
            }
            SpecSense::Ge => {
                if v < sp.target {
                    let e = (sp.target - v) / scale;
                    loss += 0.5 * w * e * e;
                    dloss_dmetric[i] = -w * e / scale;
                }
            }
            SpecSense::Le => {
                if v > sp.target {
                    let e = (v - sp.target) / scale;
                    loss += 0.5 * w * e * e;
                    dloss_dmetric[i] = w * e / scale;
                }
            }
        }
    }
    (loss, all_ok)
}

struct DesignParamMap {
    net_indices: Vec<usize>,
    base_params: Vec<f64>,
    name_to_dv: HashMap<String, usize>,
}

struct PlanParamAdapter {
    base_plan: Vec<f64>,
    /// `(design_idx, plan_param_idx)` for design variables present in this plan.
    dv_to_plan: Vec<(usize, usize)>,
}

impl PlanParamAdapter {
    fn build(
        plan_param_names: &[String],
        net_param_names: &[String],
        base_net_params: &[f64],
        design_vars: &[DesignVar],
        name_to_dv: &HashMap<String, usize>,
    ) -> Result<Self, CircuitError> {
        let mut net_by_name: HashMap<&str, f64> = HashMap::with_capacity(net_param_names.len());
        for (idx, nm) in net_param_names.iter().enumerate() {
            net_by_name.insert(nm.as_str(), base_net_params[idx]);
        }
        let mut base_plan = vec![0.0; plan_param_names.len()];
        let mut dv_to_plan = Vec::with_capacity(design_vars.len());
        for (p_idx, pname) in plan_param_names.iter().enumerate() {
            if let Some(&val) = net_by_name.get(pname.as_str()) {
                base_plan[p_idx] = val;
            } else {
                return Err(CircuitError::Shape(format!(
                    "plan parameter '{pname}' missing from netlist parameter table"
                )));
            }
            if let Some(&dv_idx) = name_to_dv.get(pname.as_str()) {
                dv_to_plan.push((dv_idx, p_idx));
            }
        }
        Ok(Self {
            base_plan,
            dv_to_plan,
        })
    }

    #[inline]
    fn fill_plan_params(&self, design_x: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&self.base_plan);
        for &(dv_idx, p_idx) in &self.dv_to_plan {
            out[p_idx] = design_x[dv_idx];
        }
    }

    #[inline]
    fn scatter_plan_grads(&self, plan_grads: &[f64], design_grads: &mut [f64]) {
        for &(dv_idx, p_idx) in &self.dv_to_plan {
            design_grads[dv_idx] += plan_grads[p_idx];
        }
    }
}

impl DesignParamMap {
    fn new(
        netlist: &NonlinearNetlist,
        design_vars: &[DesignVar],
        base_params: &[f64],
    ) -> Result<Self, CircuitError> {
        let n_net = netlist.param_count();
        let mut base = if base_params.is_empty() {
            vec![0.0; n_net]
        } else if base_params.len() == n_net {
            base_params.to_vec()
        } else {
            return Err(CircuitError::Shape(format!(
                "base_params length {} does not match netlist param_count {}",
                base_params.len(),
                n_net
            )));
        };

        let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(n_net);
        for (idx, nm) in netlist.param_names().iter().enumerate() {
            name_to_idx.insert(nm.as_str(), idx);
        }

        let mut net_indices = Vec::with_capacity(design_vars.len());
        let mut name_to_dv = HashMap::with_capacity(design_vars.len());
        let mut seen = HashSet::with_capacity(design_vars.len());
        for (dv_idx, dv) in design_vars.iter().enumerate() {
            if !dv.lb.is_finite() || !dv.ub.is_finite() || dv.lb > dv.ub {
                return Err(CircuitError::Shape(format!(
                    "DesignVar '{}' has invalid bounds [{}, {}]",
                    dv.name, dv.lb, dv.ub
                )));
            }
            let &p_idx = name_to_idx.get(dv.name.as_str()).ok_or_else(|| {
                CircuitError::Shape(format!(
                    "DesignVar '{}' is not a declared parameter on NonlinearNetlist",
                    dv.name
                ))
            })?;
            if !seen.insert(p_idx) {
                return Err(CircuitError::Shape(format!(
                    "duplicate DesignVar mapped to parameter '{}'",
                    dv.name
                )));
            }
            net_indices.push(p_idx);
            name_to_dv.insert(dv.name.clone(), dv_idx);
            if base_params.is_empty() {
                base[p_idx] = dv.baseline_guess();
            }
        }
        Ok(Self {
            net_indices,
            base_params: base,
            name_to_dv,
        })
    }

    fn adapter_for(
        &self,
        netlist: &NonlinearNetlist,
        plan_param_names: &[String],
    ) -> Result<PlanParamAdapter, CircuitError> {
        PlanParamAdapter::build(
            plan_param_names,
            netlist.param_names(),
            &self.base_params,
            &[],
            &self.name_to_dv,
        )
    }

    #[inline]
    fn fill_net_params(&self, design_x: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&self.base_params);
        for (&idx, &val) in self.net_indices.iter().zip(design_x.iter()) {
            out[idx] = val;
        }
    }

    #[inline]
    #[allow(dead_code)]
    fn scatter_net_grads(&self, net_grads: &[f64], design_grads: &mut [f64]) {
        for (i, &idx) in self.net_indices.iter().enumerate() {
            design_grads[i] += net_grads[idx];
        }
    }
}

fn baseline_design_vector(vars: &[DesignVar]) -> Vec<f64> {
    vars.iter().map(DesignVar::baseline_guess).collect()
}

fn build_lbfgsb_config(cfg: &SizingConfig) -> LbfgsbConfig {
    LbfgsbConfig {
        max_iters: cfg.max_iters,
        gtol: cfg.gtol,
        ftol: cfg.ftol,
        memory_m: cfg.memory_m.max(1),
        max_line_search: 20,
    }
}

fn collect_bounds(vars: &[DesignVar]) -> (Vec<f64>, Vec<f64>, Vec<VarScale>) {
    let mut lb = Vec::with_capacity(vars.len());
    let mut ub = Vec::with_capacity(vars.len());
    let mut scales = Vec::with_capacity(vars.len());
    for v in vars {
        lb.push(v.lb);
        ub.push(v.ub);
        scales.push(v.scale);
    }
    (lb, ub, scales)
}

fn pairs_from(vars: &[DesignVar], vals: &[f64]) -> Vec<(String, f64)> {
    vars.iter()
        .zip(vals.iter())
        .map(|(dv, &val)| (dv.name.clone(), val))
        .collect()
}

fn finish_metrics(
    specs: &[SpecTarget],
    init_vals: &[f64],
    final_vals: &[f64],
) -> (Vec<SizingMetricResult>, bool) {
    let mut out = Vec::with_capacity(specs.len());
    let mut all_ok = true;
    for (i, sp) in specs.iter().enumerate() {
        let sat = spec_satisfied(sp.sense, final_vals[i], sp.target, sp.tol);
        all_ok &= sat;
        out.push(SizingMetricResult {
            metric: sp.metric.clone(),
            init_value: init_vals[i],
            final_value: final_vals[i],
            target: sp.target,
            sense: sp.sense,
            satisfied: sat,
        });
    }
    (out, all_ok)
}

// ======================================================================
// Exact EKV gm/Id Physical Inverse Mapper (`< 2 us`)
// ======================================================================

/// Computes the exact EKV saturation normalized transconductance ratio
/// `(gm * n * U_T) / I_D = (1 - exp(-sqrt(IC))) / sqrt(IC)` matching `ekv.rs`.
#[inline]
pub(crate) fn ekv_norm_gm_over_id_from_s(s: f64) -> f64 {
    if s <= 1e-6 {
        1.0 - 0.5 * s + (1.0 / 6.0) * s * s
    } else if s >= 40.0 {
        1.0 / s
    } else {
        (-s).exp_m1().abs() / s
    }
}

/// Solves for inversion coefficient `IC = s^2` given `gm_target`, `id_target`,
/// slope factor `n_eff`, and thermal voltage `ut`.
fn solve_ic_for_gm_over_id(gm_target: f64, id_target: f64, n_eff: f64, ut: f64) -> Option<f64> {
    if !(gm_target > 0.0 && id_target > 0.0 && n_eff > 0.0 && ut > 0.0) {
        return None;
    }
    let ratio = (gm_target * n_eff * ut) / id_target;
    if !ratio.is_finite() || ratio <= 0.0 {
        return None;
    }
    if ratio >= 0.9995 {
        return Some(1e-4);
    }
    // `f(s) = (1 - exp(-s)) / s` is strictly decreasing on (0, inf).
    let mut lo = 1e-4_f64;
    let mut hi = (2.0 / ratio).max(40.0);
    let mut s = (1.0 / ratio).clamp(lo, hi);
    for _ in 0..16 {
        let fs = ekv_norm_gm_over_id_from_s(s);
        let err = fs - ratio;
        if err.abs() <= 1e-11 * ratio {
            break;
        }
        if err > 0.0 {
            lo = s;
        } else {
            hi = s;
        }
        let exp_ms = (-s).exp();
        let df_ds = (s * exp_ms - (1.0 - exp_ms)) / (s * s);
        let s_new = if df_ds.abs() > 1e-24 {
            s - err / df_ds
        } else {
            0.5 * (lo + hi)
        };
        s = if s_new > lo && s_new < hi {
            s_new
        } else {
            0.5 * (lo + hi)
        };
    }
    Some(s * s)
}

/// Exact EKV `gm/Id` inverse mapper: given `(gm_target, id_target, L)`, computes
/// channel width `W` in saturation (`I_spec = 2 * n * kp * (W/L) * U_T^2`).
pub fn invert_ekv_w_for_gm_id(
    kp: f64,
    n_eff: f64,
    ut: f64,
    gm_target: f64,
    id_target: f64,
    l_val: f64,
) -> Option<f64> {
    if !(kp > 0.0 && l_val > 0.0) {
        return None;
    }
    let ic = solve_ic_for_gm_over_id(gm_target, id_target, n_eff, ut)?;
    let ispec = id_target / ic;
    let w = ispec * l_val / (2.0 * n_eff * kp * ut * ut);
    if w.is_finite() && w > 0.0 {
        Some(w)
    } else {
        None
    }
}

/// Exact EKV `gm/Id` inverse mapper: given `(gm_target, W, L)`, computes drain
/// current `I_D` such that the EKV MOSFET achieves `gm_target`.
pub fn invert_ekv_id_for_gm_w(
    kp: f64,
    n_eff: f64,
    ut: f64,
    gm_target: f64,
    w_val: f64,
    l_val: f64,
) -> Option<f64> {
    if !(kp > 0.0 && n_eff > 0.0 && ut > 0.0 && gm_target > 0.0 && w_val > 0.0 && l_val > 0.0) {
        return None;
    }
    let ispec = 2.0 * n_eff * kp * (w_val / l_val) * ut * ut;
    let rhs = (gm_target * n_eff * ut) / ispec;
    if !(rhs.is_finite() && rhs > 0.0) {
        return None;
    }
    // Solve `g(s) = s * (1 - exp(-s)) = rhs` (`s = sqrt(IC) > 0`, strictly increasing).
    let mut lo = 0.0_f64;
    let mut hi = (rhs + 2.0).max(40.0);
    let mut s = if rhs < 0.5 { rhs.sqrt() } else { rhs + 0.5 };
    for _ in 0..16 {
        let exp_ms = (-s).exp();
        let gs = s * (1.0 - exp_ms);
        let err = gs - rhs;
        if err.abs() <= 1e-11 * rhs.max(1e-15) {
            break;
        }
        if err < 0.0 {
            lo = s;
        } else {
            hi = s;
        }
        let dgs = (1.0 - exp_ms) + s * exp_ms;
        let s_new = if dgs.abs() > 1e-24 {
            s - err / dgs
        } else {
            0.5 * (lo + hi)
        };
        s = if s_new > lo && s_new < hi {
            s_new
        } else {
            0.5 * (lo + hi)
        };
    }
    let id = ispec * s * s;
    if id.is_finite() && id > 0.0 {
        Some(id)
    } else {
        None
    }
}

// ======================================================================
// Stage-1 Symbolic Formula Inversion Warm-Start Engine
// ======================================================================

#[derive(Clone, Debug)]
struct EkvLinkInfo {
    is_width: bool, // true => design var scales W; false => scales I_bias / tail current
    kp: f64,
    n_eff: f64,
    ut: f64,
    w_curr: f64,
    l_curr: f64,
    id_curr: f64,
    scale_factor: f64, // relation between EKV W or Id and the DesignVar
}

#[derive(Clone, Debug)]
struct SymbolVarTarget {
    var_name: String,
    kind: SymbolVarKind,
}

#[derive(Clone, Debug)]
enum SymbolVarKind {
    /// Direct linear scale: `formula_sym = scale * design_var`.
    LinearScale(f64),
    /// EKV transconductance symbol `gm_M` mapped to physical `W` or `I_bias`.
    EkvGm(EkvLinkInfo),
}

struct WarmEquation {
    metric: String,
    formula: ExprId,
    formula_latex: String,
    target_val: f64,
    sense: SpecSense,
    bindings: HashMap<String, f64>,
}

fn free_sym_names_in_expr(arena: &Arena, id: ExprId) -> Vec<String> {
    let mut stack = vec![id];
    let mut visited = HashSet::new();
    let mut out = Vec::new();
    let mut out_set = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        match arena.op(cur) {
            zym_core::Op::Sym => {
                let sid = SymbolId(arena.node(cur).payload);
                let s = arena.symbols.get(sid).name.clone();
                if out_set.insert(s.clone()) {
                    out.push(s);
                }
            }
            _ => {
                for &ch in arena.children_of(cur) {
                    stack.push(ch);
                }
            }
        }
    }
    out
}

fn elem_referenced_param_name(netlist: &NonlinearNetlist, val: ElemValue) -> Option<String> {
    match val {
        ElemValue::Sym(sid) => {
            for (i, &nsid) in netlist.param_symbols().iter().enumerate() {
                if nsid == sid {
                    return Some(netlist.param_names()[i].clone());
                }
            }
            None
        }
        ElemValue::Expr(eid) => {
            let names = free_sym_names_in_expr(netlist.arena(), eid);
            for nm in names {
                if netlist.param_names().iter().any(|p| p == &nm) {
                    return Some(nm);
                }
            }
            None
        }
        _ => None,
    }
}

fn resolve_elem_val_with_params(
    netlist: &NonlinearNetlist,
    val: ElemValue,
    param_syms: &HashMap<SymbolId, f64>,
) -> Result<f64, CircuitError> {
    match val {
        ElemValue::Numeric(x) => Ok(x),
        ElemValue::Rational(n, d) => Ok(n as f64 / d as f64),
        ElemValue::Sym(sym) => param_syms
            .get(&sym)
            .copied()
            .ok_or(CircuitError::NonNumericValue),
        ElemValue::Expr(eid) => {
            if eid == ExprId::ZERO {
                return Ok(0.0);
            }
            let mut memo = HashMap::new();
            let mut stack = Vec::new();
            eval_expr_f64_cached(netlist.arena(), eid, param_syms, &mut memo, &mut stack)
        }
    }
}

/// Maps symbols appearing in `ApproxReport` formulas to bounded `DesignVar`s.
fn build_symbol_alias_table(
    netlist: &NonlinearNetlist,
    design_vars: &[DesignVar],
    params: &[f64],
    mos_ops: Option<&[MosOpPoint]>,
) -> HashMap<String, SymbolVarTarget> {
    let mut table: HashMap<String, SymbolVarTarget> = HashMap::new();
    let dv_set: HashSet<&str> = design_vars.iter().map(|d| d.name.as_str()).collect();
    let mut param_syms = HashMap::with_capacity(netlist.param_count());
    let mut param_vals_by_name = HashMap::with_capacity(netlist.param_count());
    for (i, &sid) in netlist.param_symbols().iter().enumerate() {
        param_syms.insert(sid, params[i]);
        param_vals_by_name.insert(netlist.param_names()[i].as_str(), params[i]);
    }

    // 1. Direct name identity (`D -> D`, `L_1 -> L_1`, etc.)
    for dv in design_vars {
        table.insert(
            dv.name.clone(),
            SymbolVarTarget {
                var_name: dv.name.clone(),
                kind: SymbolVarKind::LinearScale(1.0),
            },
        );
    }

    // 2. Netlist linear element aliases: `C_{idx}`, `R_{idx}`, `L_{idx}`, `G_{idx}`, `I_{idx}`
    let mut inductors: Vec<(usize, String, f64)> = Vec::new();
    let mut cap_groups: BTreeMap<(u32, u32), Option<String>> = BTreeMap::new();
    for (idx, el) in netlist.net().elements().iter().enumerate() {
        match *el {
            Element::Capacitor { p, n, val } => {
                if let Some(p_name) = elem_referenced_param_name(netlist, val) {
                    if dv_set.contains(p_name.as_str()) {
                        let ratio = resolve_elem_val_with_params(netlist, val, &param_syms)
                            .ok()
                            .zip(param_vals_by_name.get(p_name.as_str()).copied())
                            .map(|(v, pv)| if pv.abs() > 1e-30 { v / pv } else { 1.0 })
                            .unwrap_or(1.0);
                        table.insert(
                            format!("C_{idx}"),
                            SymbolVarTarget {
                                var_name: p_name.clone(),
                                kind: SymbolVarKind::LinearScale(ratio),
                            },
                        );
                        let key = if p.0 <= n.0 { (p.0, n.0) } else { (n.0, p.0) };
                        cap_groups.entry(key).or_insert(Some(p_name));
                        continue;
                    }
                }
                let key = if p.0 <= n.0 { (p.0, n.0) } else { (n.0, p.0) };
                cap_groups.entry(key).or_insert(None);
            }
            Element::Resistor { val, .. } => {
                if let Some(p_name) = elem_referenced_param_name(netlist, val) {
                    if dv_set.contains(p_name.as_str()) {
                        let ratio = resolve_elem_val_with_params(netlist, val, &param_syms)
                            .ok()
                            .zip(param_vals_by_name.get(p_name.as_str()).copied())
                            .map(|(v, pv)| if pv.abs() > 1e-30 { v / pv } else { 1.0 })
                            .unwrap_or(1.0);
                        table.insert(
                            format!("R_{idx}"),
                            SymbolVarTarget {
                                var_name: p_name,
                                kind: SymbolVarKind::LinearScale(ratio),
                            },
                        );
                    }
                }
            }
            Element::Conductance { val, .. } => {
                if let Some(p_name) = elem_referenced_param_name(netlist, val) {
                    if dv_set.contains(p_name.as_str()) {
                        table.insert(
                            format!("G_{idx}"),
                            SymbolVarTarget {
                                var_name: p_name,
                                kind: SymbolVarKind::LinearScale(1.0),
                            },
                        );
                    }
                }
            }
            Element::Inductor { val, .. } => {
                let lv = resolve_elem_val_with_params(netlist, val, &param_syms).unwrap_or(0.0);
                if let Some(p_name) = elem_referenced_param_name(netlist, val) {
                    if dv_set.contains(p_name.as_str()) {
                        let ratio = param_vals_by_name
                            .get(p_name.as_str())
                            .copied()
                            .map(|pv| if pv.abs() > 1e-30 { lv / pv } else { 1.0 })
                            .unwrap_or(1.0);
                        table.insert(
                            format!("L_{idx}"),
                            SymbolVarTarget {
                                var_name: p_name.clone(),
                                kind: SymbolVarKind::LinearScale(ratio),
                            },
                        );
                        inductors.push((idx, p_name, ratio));
                        continue;
                    }
                }
                inductors.push((idx, String::new(), 1.0));
            }
            Element::Isrc { val, .. } => {
                if let Some(p_name) = elem_referenced_param_name(netlist, val) {
                    if dv_set.contains(p_name.as_str()) {
                        table.insert(
                            format!("I_{idx}"),
                            SymbolVarTarget {
                                var_name: p_name,
                                kind: SymbolVarKind::LinearScale(1.0),
                            },
                        );
                    }
                }
            }
            _ => {}
        }
    }

    // Power SSA naming convention (`L` or `L_1`, `L_2`, ..., and `C` or `C_1`, `C_2`, ...).
    if inductors.len() == 1 && !inductors[0].1.is_empty() {
        table
            .entry("L".to_string())
            .or_insert_with(|| SymbolVarTarget {
                var_name: inductors[0].1.clone(),
                kind: SymbolVarKind::LinearScale(inductors[0].2),
            });
    } else if inductors.len() > 1 {
        for (j, (_, ref p_name, ratio)) in inductors.iter().enumerate() {
            if !p_name.is_empty() {
                table
                    .entry(format!("L_{}", j + 1))
                    .or_insert_with(|| SymbolVarTarget {
                        var_name: p_name.clone(),
                        kind: SymbolVarKind::LinearScale(*ratio),
                    });
            }
        }
    }
    let cap_list: Vec<Option<String>> = cap_groups.into_values().collect();
    if cap_list.len() == 1 {
        if let Some(ref p_name) = cap_list[0] {
            table
                .entry("C".to_string())
                .or_insert_with(|| SymbolVarTarget {
                    var_name: p_name.clone(),
                    kind: SymbolVarKind::LinearScale(1.0),
                });
        }
    } else {
        for (r, opt_name) in cap_list.iter().enumerate() {
            if let Some(ref p_name) = opt_name {
                table
                    .entry(format!("C_{}", r + 1))
                    .or_insert_with(|| SymbolVarTarget {
                        var_name: p_name.clone(),
                        kind: SymbolVarKind::LinearScale(1.0),
                    });
            }
        }
    }

    // 3. EKV MOSFET mappings: `gm_{rec.name}`, `W_{rec.name}` -> physical W / I_bias DesignVars
    let i_bias_dv: Option<(String, f64)> = design_vars
        .iter()
        .find(|d| {
            let l = d.name.to_ascii_lowercase();
            l.contains("ibias")
                || l.contains("i_bias")
                || l.contains("itail")
                || l.contains("i_tail")
        })
        .and_then(|d| {
            param_vals_by_name
                .get(d.name.as_str())
                .copied()
                .map(|pv| (d.name.clone(), pv))
        });

    if let Some(ops) = mos_ops {
        for (m_idx, rec) in netlist.mos_devices().iter().enumerate() {
            let op = match ops.get(m_idx) {
                Some(op) => op,
                None => continue,
            };
            let w_val = match netlist.arena().op(rec.w) {
                _ => {
                    let mut memo = HashMap::new();
                    let mut stack = Vec::new();
                    eval_expr_f64_cached(netlist.arena(), rec.w, &param_syms, &mut memo, &mut stack)
                        .unwrap_or(10e-6)
                }
            };
            let l_val = {
                let mut memo = HashMap::new();
                let mut stack = Vec::new();
                eval_expr_f64_cached(netlist.arena(), rec.l, &param_syms, &mut memo, &mut stack)
                    .unwrap_or(0.5e-6)
            };

            let w_names = free_sym_names_in_expr(netlist.arena(), rec.w);
            let w_dv = w_names.into_iter().find(|nm| dv_set.contains(nm.as_str()));
            if let Some(ref w_name) = w_dv {
                let pv = param_vals_by_name
                    .get(w_name.as_str())
                    .copied()
                    .unwrap_or(w_val);
                let ratio = if pv.abs() > 1e-30 { w_val / pv } else { 1.0 };
                table.insert(
                    format!("W_{}", rec.name),
                    SymbolVarTarget {
                        var_name: w_name.clone(),
                        kind: SymbolVarKind::LinearScale(ratio),
                    },
                );
            }

            if let Some(ekv) = netlist.ekv_values_of(rec.device) {
                let kp =
                    resolve_elem_val_with_params(netlist, ekv.kp, &param_syms).unwrap_or(1.8e-4);
                let n_eff = resolve_elem_val_with_params(netlist, ekv.n0, &param_syms)
                    .unwrap_or(1.0)
                    .max(1.0);
                let ut = resolve_elem_val_with_params(netlist, ekv.ut, &param_syms)
                    .unwrap_or(EKV_DEFAULT_UT);
                let id_abs = op.id.abs().max(1e-12);
                if let Some(w_name) = w_dv {
                    let pv = param_vals_by_name
                        .get(w_name.as_str())
                        .copied()
                        .unwrap_or(w_val);
                    let sf = if pv.abs() > 1e-30 { w_val / pv } else { 1.0 };
                    table.insert(
                        format!("gm_{}", rec.name),
                        SymbolVarTarget {
                            var_name: w_name,
                            kind: SymbolVarKind::EkvGm(EkvLinkInfo {
                                is_width: true,
                                kp,
                                n_eff,
                                ut,
                                w_curr: w_val,
                                l_curr: l_val,
                                id_curr: id_abs,
                                scale_factor: sf,
                            }),
                        },
                    );
                } else if let Some((ref ib_name, ib_val)) = i_bias_dv {
                    let sf = if ib_val.abs() > 1e-30 {
                        id_abs / ib_val
                    } else {
                        1.0
                    };
                    table.insert(
                        format!("gm_{}", rec.name),
                        SymbolVarTarget {
                            var_name: ib_name.clone(),
                            kind: SymbolVarKind::EkvGm(EkvLinkInfo {
                                is_width: false,
                                kp,
                                n_eff,
                                ut,
                                w_curr: w_val,
                                l_curr: l_val,
                                id_curr: id_abs,
                                scale_factor: sf,
                            }),
                        },
                    );
                }
            }
        }
    }

    table
}

fn eval_candidate_root(
    arena: &Arena,
    root: ExprId,
    bindings: &HashMap<String, f64>,
) -> Option<f64> {
    let mut smap = HashMap::with_capacity(bindings.len());
    for (k, &v) in bindings {
        smap.insert(arena.symbol(k), v);
    }
    let mut memo = HashMap::new();
    let mut stack = Vec::new();
    let val = eval_expr_f64_cached(arena, root, &smap, &mut memo, &mut stack).ok()?;
    if val.is_finite() {
        Some(val)
    } else {
        None
    }
}

fn is_bias_var_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.contains("ibias") || l.contains("i_bias") || l.contains("itail") || l.contains("i_tail")
}

/// Negates an expression while distributing over `Op::Add` so `zym-core`
/// always produces canonical nodes (avoids `Mul([-1, Add])` merge issues).
fn s_neg_canon(arena: &Arena, e: ExprId) -> ExprId {
    if e == ExprId::ZERO {
        return ExprId::ZERO;
    }
    if arena.op(e) == zym_core::Op::Add {
        let neg_terms: Vec<ExprId> = arena
            .children_of(e)
            .iter()
            .map(|&ch| s_neg_canon(arena, ch))
            .collect();
        arena.add(RegionKind::Base, &neg_terms)
    } else {
        arena.neg(RegionKind::Base, e)
    }
}

fn expr_region(e: ExprId) -> RegionKind {
    if e.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    }
}

fn expr_to_i64(arena: &Arena, e: ExprId) -> Option<i64> {
    if arena.op(e) != zym_core::Op::Int {
        return None;
    }
    let reg = expr_region(e);
    arena.coeff_of(e).and_then(|c| arena.coeff_to_i64(reg, c))
}

/// Returns `true` when an expression represents a manifestly negative term
/// (negative `Int`/`Rat`/`Float` scalar factor).
fn is_negative_factor(arena: &Arena, e: ExprId) -> bool {
    let reg = expr_region(e);
    match arena.op(e) {
        zym_core::Op::Int | zym_core::Op::Rat => arena
            .coeff_of(e)
            .map_or(false, |c| arena.coeff_is_negative(reg, c)),
        zym_core::Op::Ext => arena.ext_of(e).map_or(false, |ext| {
            ext.kind == zym_core::ExtKind::Float && f64::from_bits(ext.aux_u64()) < 0.0
        }),
        zym_core::Op::Mul => arena
            .children_of(e)
            .iter()
            .any(|&ch| is_negative_factor(arena, ch)),
        _ => false,
    }
}

/// Returns `true` when an `Op::Add` has every child manifestly negative.
fn all_add_terms_negative(arena: &Arena, e: ExprId) -> bool {
    arena.op(e) == zym_core::Op::Add
        && !arena.children_of(e).is_empty()
        && arena
            .children_of(e)
            .iter()
            .all(|&ch| is_negative_factor(arena, ch))
}

/// Cleans Stage-1 inverted expressions for textbook-grade LaTeX output:
/// - Cancels shared positive/negative integer-power symbol/const factors
///   (even when `ConstId::Pi` is present, e.g. Miller `C_c` cancelling `gm_m6`);
/// - Eliminates double negatives `-num / (-a - b)` -> `num / (a + b)`;
/// - Runs bounded `normalize_textbook_rational` when free of floats/consts.
fn polish_solved_expr(arena: &Arena, mut expr: ExprId) -> ExprId {
    let neg_one = arena.int(RegionKind::Base, -1);

    // Pass 1: cancel shared symbol/const factors in a top-level `Mul` product.
    if arena.op(expr) == zym_core::Op::Mul {
        let mut factors: Vec<ExprId> = arena.children_of(expr).to_vec();
        let mut num_adds = Vec::new();
        let mut den_adds = Vec::new();
        for (i, &f) in factors.iter().enumerate() {
            if arena.op(f) == zym_core::Op::Add {
                num_adds.push(i);
            } else if arena.op(f) == zym_core::Op::Pow {
                let ch = arena.children_of(f);
                if ch.len() == 2
                    && arena.op(ch[0]) == zym_core::Op::Add
                    && expr_to_i64(arena, ch[1]) == Some(-1)
                {
                    den_adds.push(i);
                }
            }
        }
        // Pull common `Sym` factors out of numerator and denominator `Add` nodes.
        if num_adds.len() == 1 && den_adds.len() == 1 {
            let ni = num_adds[0];
            let di = den_adds[0];
            let num_e = factors[ni];
            let den_base = arena.children_of(factors[di])[0];
            let common_syms = |e: ExprId| -> HashSet<ExprId> {
                let terms = if arena.op(e) == zym_core::Op::Add {
                    arena.children_of(e)
                } else {
                    std::slice::from_ref(&e)
                };
                let mut acc: Option<HashSet<ExprId>> = None;
                for &t in terms {
                    let mut ts = HashSet::new();
                    if arena.op(t) == zym_core::Op::Sym {
                        ts.insert(t);
                    } else if arena.op(t) == zym_core::Op::Mul {
                        for &c in arena.children_of(t) {
                            if arena.op(c) == zym_core::Op::Sym {
                                ts.insert(c);
                            }
                        }
                    }
                    acc = Some(match acc {
                        None => ts,
                        Some(prev) => prev.intersection(&ts).copied().collect(),
                    });
                }
                acc.unwrap_or_default()
            };
            let shared: Vec<ExprId> = common_syms(num_e)
                .intersection(&common_syms(den_base))
                .copied()
                .collect();
            if !shared.is_empty() {
                let divide_add = |e: ExprId, sym_e: ExprId| -> ExprId {
                    let mut new_terms = Vec::with_capacity(arena.children_of(e).len());
                    for &t in arena.children_of(e) {
                        if t == sym_e {
                            new_terms.push(ExprId::ONE);
                        } else if arena.op(t) == zym_core::Op::Mul {
                            let rem: Vec<ExprId> = arena
                                .children_of(t)
                                .iter()
                                .copied()
                                .filter(|&c| c != sym_e)
                                .collect();
                            let nt = match rem.len() {
                                0 => ExprId::ONE,
                                1 => rem[0],
                                _ => arena.mul(RegionKind::Base, &rem),
                            };
                            new_terms.push(nt);
                        } else {
                            new_terms.push(t);
                        }
                    }
                    arena.add(RegionKind::Base, &new_terms)
                };
                let mut new_num = num_e;
                let mut new_den = den_base;
                for sym_e in shared {
                    new_num = divide_add(new_num, sym_e);
                    new_den = divide_add(new_den, sym_e);
                }
                factors[ni] = new_num;
                factors[di] = arena.pow(RegionKind::Base, new_den, neg_one);
                expr = arena.mul(RegionKind::Base, &factors);
            }
        }
    }

    // Pass 2: eliminate double negatives `-num / (-a - b)` -> `num / (a + b)`
    if arena.op(expr) == zym_core::Op::Mul {
        let mut factors: Vec<ExprId> = arena.children_of(expr).to_vec();
        let neg_scalar_idx = factors.iter().position(|&f| f == neg_one);
        let neg_den_idx = factors.iter().position(|&f| {
            if arena.op(f) == zym_core::Op::Pow {
                let ch = arena.children_of(f);
                ch.len() == 2
                    && expr_to_i64(arena, ch[1]) == Some(-1)
                    && all_add_terms_negative(arena, ch[0])
            } else {
                false
            }
        });
        if let Some(di) = neg_den_idx {
            let den_base = arena.children_of(factors[di])[0];
            if let Some(si) = neg_scalar_idx {
                factors[di] = arena.pow(RegionKind::Base, s_neg_canon(arena, den_base), neg_one);
                factors.remove(si);
                expr = match factors.len() {
                    0 => ExprId::ONE,
                    1 => factors[0],
                    _ => arena.mul(RegionKind::Base, &factors),
                };
            } else if let Some(ni) = factors
                .iter()
                .position(|&f| all_add_terms_negative(arena, f))
            {
                let num_base = factors[ni];
                factors[ni] = s_neg_canon(arena, num_base);
                factors[di] = arena.pow(RegionKind::Base, s_neg_canon(arena, den_base), neg_one);
                expr = arena.mul(RegionKind::Base, &factors);
            }
        }
    }

    super::report::normalize_textbook_rational(arena, expr, 64, 6)
}

/// Substitutes numeric float values from `bindings` for every symbol in `expr`
/// except `keep_var` and `keep_target`.
fn substitute_numeric_context(
    arena: &Arena,
    expr: ExprId,
    bindings: &HashMap<String, f64>,
    keep_var: SymbolId,
    keep_target: SymbolId,
) -> ExprId {
    let mut subs_pairs: Vec<(SymbolId, ExprId)> = Vec::new();
    for name in free_sym_names_in_expr(arena, expr) {
        let sid = arena.symbol(&name);
        if sid == keep_var || sid == keep_target {
            continue;
        }
        if let Some(&v) = bindings.get(&name) {
            if v.is_finite() {
                let fe = arena.intern_ext(
                    RegionKind::Base,
                    zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, v.to_bits()),
                    &[],
                );
                subs_pairs.push((sid, fe));
            }
        }
    }
    if subs_pairs.is_empty() {
        expr
    } else {
        zym_rules::subs(arena, expr, &subs_pairs)
    }
}

/// Fast 1D bracketed root search (`<= 24` evaluations, `< 10 us`) for solving
/// `formula(sym_name) = target_val` over `[lo, hi]` when symbolic inversion
/// cannot isolate a radical or high-degree expression.
fn solve_1d_bracketed_root(
    arena: &Arena,
    formula: ExprId,
    sym_name: &str,
    target_val: f64,
    bindings: &HashMap<String, f64>,
    lo: f64,
    hi: f64,
    use_log: bool,
) -> Option<f64> {
    if !(lo.is_finite() && hi.is_finite() && hi > lo) {
        return None;
    }
    let mut b = bindings.clone();
    let eval_err = |x: f64, bm: &mut HashMap<String, f64>| -> Option<f64> {
        bm.insert(sym_name.to_string(), x);
        let y = eval_candidate_root(arena, formula, bm)?;
        let e = y - target_val;
        if e.is_finite() {
            Some(e)
        } else {
            None
        }
    };

    let (u_lo, u_hi) = if use_log && lo > 0.0 {
        (lo.ln(), hi.ln())
    } else {
        (lo, hi)
    };
    let to_x = |u: f64| -> f64 {
        if use_log && lo > 0.0 {
            u.exp()
        } else {
            u
        }
    };

    // Sample a coarse 9-point grid to pick a sign-changing bracket (or closest feasible point).
    let n_grid = 8usize;
    let mut prev_u = u_lo;
    let mut prev_e = eval_err(to_x(u_lo), &mut b);
    let mut best_x = to_x(u_lo);
    let mut best_abs = prev_e.map_or(f64::INFINITY, |e| e.abs());
    let mut bracket: Option<(f64, f64, f64, f64)> = None;

    for i in 1..=n_grid {
        let u = u_lo + (u_hi - u_lo) * (i as f64 / n_grid as f64);
        let x = to_x(u);
        let cur_e = eval_err(x, &mut b);
        if let Some(ce) = cur_e {
            if ce.abs() < best_abs {
                best_abs = ce.abs();
                best_x = x;
            }
            if bracket.is_none() {
                if let Some(pe) = prev_e {
                    if (pe <= 0.0 && ce >= 0.0) || (pe >= 0.0 && ce <= 0.0) {
                        bracket = Some((prev_u, u, pe, ce));
                    }
                }
            }
        }
        prev_u = u;
        prev_e = cur_e;
    }

    let Some((mut a, mut c, mut fa, mut fc)) = bracket else {
        return best_abs.is_finite().then_some(best_x);
    };
    for _ in 0..24 {
        let mid = if (fc - fa).abs() > 1e-18 {
            let s = a - fa * (c - a) / (fc - fa);
            if s > a && s < c {
                0.5 * (s + 0.5 * (a + c))
            } else {
                0.5 * (a + c)
            }
        } else {
            0.5 * (a + c)
        };
        let xm = to_x(mid);
        let Some(fm) = eval_err(xm, &mut b) else {
            break;
        };
        if fm.abs() <= 1e-6 * target_val.abs().max(1e-12) || (c - a).abs() <= 1e-6 {
            return Some(xm);
        }
        if (fa <= 0.0 && fm >= 0.0) || (fa >= 0.0 && fm <= 0.0) {
            c = mid;
            fc = fm;
        } else {
            a = mid;
            fa = fm;
        }
    }
    Some(to_x(0.5 * (a + c)))
}

/// Runs Stage-1 greedy symbolic peeling + `zym_rules::solve::{invert, solve_expr}`
/// + EKV `gm/Id` mapping + bounded damped Gauss-Newton polish inside `work_arena`.
fn solve_symbolic_warm_start(
    work_arena: &Arena,
    design_vars: &[DesignVar],
    x_init: &mut [f64],
    equations: &[WarmEquation],
    alias_table: &HashMap<String, SymbolVarTarget>,
) -> Vec<SymbolicInitStep> {
    let mut trace = Vec::new();
    let dv_map: HashMap<&str, usize> = design_vars
        .iter()
        .enumerate()
        .map(|(i, d)| (d.name.as_str(), i))
        .collect();
    let mut solved_vars: HashSet<String> = HashSet::new();
    let mut used_eqs: Vec<bool> = vec![false; equations.len()];

    // Track updated design var values across bindings so peeled equations feed downstream ones.
    let mut updated_design: HashMap<String, f64> = design_vars
        .iter()
        .zip(x_init.iter())
        .map(|(d, &v)| (d.name.clone(), v))
        .collect();
    let mut solved_sym_vals: HashMap<String, f64> = HashMap::new();

    let refresh_bindings = |base: &HashMap<String, f64>,
                            design: &HashMap<String, f64>,
                            aliases: &HashMap<String, SymbolVarTarget>,
                            solved_syms: &HashMap<String, f64>|
     -> HashMap<String, f64> {
        let mut out = base.clone();
        for (sym_name, target) in aliases {
            if let Some(&dv_val) = design.get(&target.var_name) {
                match target.kind {
                    SymbolVarKind::LinearScale(sf) => {
                        out.insert(sym_name.clone(), dv_val * sf);
                    }
                    SymbolVarKind::EkvGm(_) => {}
                }
            }
        }
        for (k, &v) in solved_syms {
            out.insert(k.clone(), v);
        }
        out
    };

    // Pass 1: Greedy triangular peeling (1 unsolved design variable first, then fewest).
    // Prioritize noise equations (`inoise_*`) before `f_ugf`/`pm_deg` so input-pair `gm_m1 -> W_in`
    // (and `I_bias` if needed) updates BEFORE `C_c` is inverted from `f_ugf`.
    for _pass in 0..equations.len() {
        let mut best_pick: Option<(usize, String, SymbolVarTarget, usize, u8)> = None;
        for (eq_idx, eq) in equations.iter().enumerate() {
            if used_eqs[eq_idx] {
                continue;
            }
            let cur_b =
                refresh_bindings(&eq.bindings, &updated_design, alias_table, &solved_sym_vals);
            if let Some(cur_val) = eval_candidate_root(work_arena, eq.formula, &cur_b) {
                let already_ok = match eq.sense {
                    SpecSense::Ge => cur_val >= eq.target_val,
                    SpecSense::Le => cur_val <= eq.target_val,
                    SpecSense::Eq => {
                        (cur_val - eq.target_val).abs() <= 1e-4 * eq.target_val.abs().max(1e-12)
                    }
                };
                if already_ok {
                    used_eqs[eq_idx] = true;
                    continue;
                }
            }
            let syms = free_sym_names_in_expr(work_arena, eq.formula);
            let mut unsolved_candidates: Vec<(String, SymbolVarTarget)> = Vec::new();
            let mut seen_dv = HashSet::new();
            for s in syms {
                if let Some(t) = alias_table.get(&s) {
                    if !solved_vars.contains(&t.var_name) && seen_dv.insert(t.var_name.clone()) {
                        unsolved_candidates.push((s, t.clone()));
                    }
                }
            }
            if unsolved_candidates.is_empty() {
                continue;
            }
            let ml = eq.metric.to_ascii_lowercase();
            let eq_prio = if ml.starts_with("inoise") {
                0u8
            } else if ml == "dc_gain_db" || ml == "iip3_dbm" {
                1u8
            } else if ml == "gain_db"
                || ml == "f_ugf"
                || ml == "ugf_hz"
                || ml == "v_out"
                || ml == "m_dc"
                || ml == "f_osc"
                || ml == "f0"
            {
                2u8
            } else {
                3u8
            };
            // For noise equations, prefer the symbol with the largest favorable normalized
            // sensitivity (e.g. input-pair `gm_m1 -> W_in` rather than load `gm_m3 -> I_bias`).
            // Otherwise prefer passive `LinearScale` variables (`C_c`, `L`, `C`, `D`) over `EkvGm`.
            if ml.starts_with("inoise") && unsolved_candidates.len() > 1 {
                let base_y = eval_candidate_root(work_arena, eq.formula, &cur_b).unwrap_or(0.0);
                let mut scored: Vec<(f64, String, SymbolVarTarget)> = unsolved_candidates
                    .into_iter()
                    .map(|(s, t)| {
                        let sv = cur_b.get(&s).copied().unwrap_or(1.0);
                        let mut bp = cur_b.clone();
                        bp.insert(s.clone(), sv * 1.01);
                        let yp = eval_candidate_root(work_arena, eq.formula, &bp).unwrap_or(base_y);
                        // For `Le` noise targets, a more negative `dy/ds` is more favorable.
                        let norm_slope = ((yp - base_y) / 0.01) / base_y.abs().max(1e-30);
                        let score = match eq.sense {
                            SpecSense::Le => norm_slope,
                            SpecSense::Ge => -norm_slope,
                            SpecSense::Eq => -norm_slope.abs(),
                        };
                        (score, s, t)
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.total_cmp(&b.0));
                unsolved_candidates = scored.into_iter().map(|(_, s, t)| (s, t)).collect();
            } else {
                unsolved_candidates.sort_by_key(|(_, t)| match t.kind {
                    SymbolVarKind::LinearScale(_) => 0u8,
                    SymbolVarKind::EkvGm(_) => 1u8,
                });
            }
            let count = unsolved_candidates.len();
            let better = match best_pick.as_ref() {
                None => true,
                Some(b) => (eq_prio, count) < (b.4, b.3),
            };
            if better {
                let (sym_s, targ) = unsolved_candidates.remove(0);
                best_pick = Some((eq_idx, sym_s, targ, count, eq_prio));
                if eq_prio == 0 && count == 1 {
                    break;
                }
            }
        }

        let Some((eq_idx, sym_name, target, _cnt, _prio)) = best_pick else {
            break;
        };
        used_eqs[eq_idx] = true;
        let eq = &equations[eq_idx];
        let dv_idx = match dv_map.get(target.var_name.as_str()) {
            Some(&i) => i,
            None => continue,
        };
        let dv = &design_vars[dv_idx];

        let sym_id = work_arena.symbol(&sym_name);
        let target_sym_name = format!("{}_target", eq.metric);
        let target_sym_id = work_arena.symbol(&target_sym_name);
        let target_sym_expr = work_arena.intern_sym(RegionKind::Base, target_sym_id);

        // Substitute duplicate aliases sharing `target.var_name` with `sym_id` (e.g., matched diff-pair
        // `gm_m1` and `gm_m2` both backed by `W_in`), scaling proportionally if their ratios differ,
        // so inverting `sym_id` accounts for the full physical device change cleanly.
        let mut solve_lhs = eq.formula;
        let mut cur_bindings =
            refresh_bindings(&eq.bindings, &updated_design, alias_table, &solved_sym_vals);
        cur_bindings.insert(target_sym_name, eq.target_val);
        let base_sym_val = cur_bindings.get(&sym_name).copied().unwrap_or(1.0);
        if matches!(
            target.kind,
            SymbolVarKind::LinearScale(_) | SymbolVarKind::EkvGm(_)
        ) {
            let sym_expr_main = work_arena.intern_sym(RegionKind::Base, sym_id);
            for other_s in free_sym_names_in_expr(work_arena, eq.formula) {
                if other_s == sym_name {
                    continue;
                }
                if let Some(other_t) = alias_table.get(&other_s) {
                    if other_t.var_name == target.var_name {
                        let other_id = work_arena.symbol(&other_s);
                        let other_val = cur_bindings.get(&other_s).copied().unwrap_or(base_sym_val);
                        if base_sym_val.abs() > 1e-30 && other_val.abs() > 1e-30 {
                            let ratio = other_val / base_sym_val;
                            let repl = if (ratio - 1.0).abs() < 1e-6 {
                                sym_expr_main
                            } else {
                                let rf = work_arena.intern_ext(
                                    RegionKind::Base,
                                    zym_core::ExtNode::with_aux_u64(
                                        zym_core::ExtKind::Float,
                                        0,
                                        ratio.to_bits(),
                                    ),
                                    &[],
                                );
                                work_arena.mul(RegionKind::Base, &[rf, sym_expr_main])
                            };
                            solve_lhs = zym_rules::subs(work_arena, solve_lhs, &[(other_id, repl)]);
                        }
                    }
                }
            }
        }

        // Normalize after alias substitution so matched diff pairs collapse cleanly
        // (e.g. `gm_m1`/`gm_m2` in Miller `inoise_psd` -> `A/gm_m1 + B/gm_m1^2`).
        let solve_lhs_norm =
            super::report::normalize_textbook_rational(work_arena, solve_lhs, 64, 6);
        let solve_lhs_clean = solve_lhs_norm;

        // 1. Invert SYMBOLICALLY BEFORE numeric substitution of other symbols so the
        //    trace carries a clean textbook design expression!
        let mut candidates = Vec::new();
        if let Some(inv_expr) =
            zym_rules::solve::invert(work_arena, solve_lhs_clean, target_sym_expr, sym_id)
        {
            candidates.push(inv_expr);
        }
        if candidates.is_empty() {
            let diff_eq = work_arena.sub(RegionKind::Base, solve_lhs_clean, target_sym_expr);
            candidates = zym_rules::solve::solve_expr(work_arena, diff_eq, sym_id);
        }
        if candidates.is_empty() {
            let norm_lhs = zym_rules::rat_normal(work_arena, solve_lhs_clean);
            if norm_lhs != solve_lhs_clean {
                if let Some(inv_expr) =
                    zym_rules::solve::invert(work_arena, norm_lhs, target_sym_expr, sym_id)
                {
                    candidates.push(inv_expr);
                }
                if candidates.is_empty() {
                    let diff_eq = work_arena.sub(RegionKind::Base, norm_lhs, target_sym_expr);
                    candidates = zym_rules::solve::solve_expr(work_arena, diff_eq, sym_id);
                }
            }
        }
        // 2. Numeric-context fallback: substitute fixed symbols to isolate `sym_id`
        //    (solves multi-term rational equations like 7-term Miller `inoise_psd`).
        let mut used_numeric_fallback = false;
        if candidates.is_empty() {
            let num_lhs = substitute_numeric_context(
                work_arena,
                solve_lhs_clean,
                &cur_bindings,
                sym_id,
                target_sym_id,
            );
            let num_norm = zym_rules::rat_normal(work_arena, num_lhs);
            if let Some(inv_expr) =
                zym_rules::solve::invert(work_arena, num_norm, target_sym_expr, sym_id)
            {
                candidates.push(inv_expr);
                used_numeric_fallback = true;
            }
            if candidates.is_empty() {
                let diff_eq = work_arena.sub(RegionKind::Base, num_norm, target_sym_expr);
                candidates = zym_rules::solve::solve_expr(work_arena, diff_eq, sym_id);
                if !candidates.is_empty() {
                    used_numeric_fallback = true;
                }
            }
        }
        let (expected_lo, expected_hi) = match &target.kind {
            SymbolVarKind::LinearScale(sf) => {
                let a = dv.lb * sf;
                let b = dv.ub * sf;
                (a.min(b), a.max(b))
            }
            SymbolVarKind::EkvGm(_) => (1e-6, 0.2),
        };

        let mut picked: Option<(Option<ExprId>, f64)> = None;
        for cand in candidates {
            if let Some(val) = eval_candidate_root(work_arena, cand, &cur_bindings) {
                if matches!(target.kind, SymbolVarKind::EkvGm(_)) && val <= 0.0 {
                    continue;
                }
                let inside = val >= expected_lo * 0.5 && val <= expected_hi * 2.0;
                match picked {
                    None => picked = Some((Some(cand), val)),
                    Some((_, prev_v)) => {
                        let prev_in = prev_v >= expected_lo * 0.5 && prev_v <= expected_hi * 2.0;
                        if inside && !prev_in {
                            picked = Some((Some(cand), val));
                        }
                    }
                }
            }
        }
        // 3. Bracketed 1D numeric root fallback (`< 10 us`) for radicals / high-degree formulas
        //    such as degenerated LNA `iip3_v = sqrt(|...|)`.
        if picked.is_none() {
            let use_log =
                matches!(dv.scale, VarScale::Log) || matches!(target.kind, SymbolVarKind::EkvGm(_));
            if let Some(val) = solve_1d_bracketed_root(
                work_arena,
                solve_lhs_clean,
                &sym_name,
                eq.target_val,
                &cur_bindings,
                expected_lo,
                expected_hi,
                use_log,
            ) {
                picked = Some((None, val));
                used_numeric_fallback = true;
            }
        }
        let Some((solved_expr_opt, sym_val)) = picked else {
            continue;
        };

        let physical_raw = match &target.kind {
            SymbolVarKind::LinearScale(sf) => {
                if sf.abs() > 1e-30 {
                    sym_val / sf
                } else {
                    sym_val
                }
            }
            SymbolVarKind::EkvGm(info) => {
                if !sym_val.is_finite() || sym_val <= 0.0 {
                    continue;
                }
                let mut id_eff = info.id_curr;
                if info.is_width {
                    // Check if current `I_D` cannot support `gm_target` without hitting weak-inversion ceiling.
                    let ratio = (sym_val * info.n_eff * info.ut) / id_eff.max(1e-18);
                    if ratio >= 0.85 {
                        if let Some((ib_idx, ib_dv)) = design_vars
                            .iter()
                            .enumerate()
                            .find(|(_, d)| is_bias_var_name(&d.name))
                        {
                            if !solved_vars.contains(&ib_dv.name) {
                                let ib_curr = updated_design
                                    .get(&ib_dv.name)
                                    .copied()
                                    .unwrap_or(x_init[ib_idx])
                                    .max(1e-15);
                                let id_per_ib = id_eff / ib_curr;
                                if id_per_ib > 1e-12 {
                                    let id_needed = (sym_val * info.n_eff * info.ut) / 0.55;
                                    let ib_raw = id_needed / id_per_ib;
                                    let ib_clamped =
                                        clamp_interior(ib_raw, ib_dv.lb, ib_dv.ub, ib_dv.scale);
                                    let ib_was_clamped =
                                        (ib_clamped - ib_raw).abs() > 1e-12 * ib_raw.abs().max(1.0);
                                    x_init[ib_idx] = ib_clamped;
                                    updated_design.insert(ib_dv.name.clone(), ib_clamped);
                                    solved_vars.insert(ib_dv.name.clone());
                                    id_eff = id_eff * (ib_clamped / ib_curr);
                                    trace.push(SymbolicInitStep {
                                        metric: eq.metric.clone(),
                                        formula_latex: eq.formula_latex.clone(),
                                        solved_var: ib_dv.name.clone(),
                                        solved_expr_latex: format!(
                                            "\\frac{{{} \\cdot n U_T}}{{0.55}}",
                                            format_latex(
                                                work_arena,
                                                work_arena.intern_sym(RegionKind::Base, sym_id)
                                            )
                                        ),
                                        value: ib_clamped,
                                        clamped: ib_was_clamped,
                                    });
                                }
                            }
                        }
                    }
                }
                let mapped = if info.is_width {
                    invert_ekv_w_for_gm_id(
                        info.kp,
                        info.n_eff,
                        info.ut,
                        sym_val,
                        id_eff,
                        info.l_curr,
                    )
                    .map(|w| w / info.scale_factor)
                } else {
                    invert_ekv_id_for_gm_w(
                        info.kp,
                        info.n_eff,
                        info.ut,
                        sym_val,
                        info.w_curr,
                        info.l_curr,
                    )
                    .map(|id| id / info.scale_factor)
                };
                match mapped {
                    Some(v) => v,
                    None => continue,
                }
            }
        };

        if !physical_raw.is_finite() {
            continue;
        }
        let clamped_val = clamp_interior(physical_raw, dv.lb, dv.ub, dv.scale);
        let was_clamped = (clamped_val - physical_raw).abs() > 1e-12 * physical_raw.abs().max(1.0);
        x_init[dv_idx] = clamped_val;
        updated_design.insert(dv.name.clone(), clamped_val);
        solved_vars.insert(dv.name.clone());
        if matches!(target.kind, SymbolVarKind::EkvGm(_)) {
            solved_sym_vals.insert(sym_name.clone(), sym_val);
            for (other_s, other_t) in alias_table {
                if other_t.var_name == target.var_name
                    && matches!(other_t.kind, SymbolVarKind::EkvGm(_))
                {
                    let ratio = if other_s == &sym_name {
                        1.0
                    } else {
                        let other_val = cur_bindings.get(other_s).copied().unwrap_or(base_sym_val);
                        if base_sym_val.abs() > 1e-30 && other_val.abs() > 1e-30 {
                            other_val / base_sym_val
                        } else {
                            1.0
                        }
                    };
                    solved_sym_vals.insert(other_s.clone(), sym_val * ratio);
                }
            }
        }

        let solved_expr_latex = match solved_expr_opt {
            Some(solved_expr) => {
                let polished = polish_solved_expr(work_arena, solved_expr);
                let ltx = format_latex(work_arena, polished);
                if used_numeric_fallback {
                    format!("\\text{{inv}}_{{\\text{{num}}}}({ltx})")
                } else {
                    ltx
                }
            }
            None => format!(
                "\\text{{num\\_inv}}({} = {:.4e})",
                format_latex(
                    work_arena,
                    work_arena.intern_sym(RegionKind::Base, work_arena.symbol(&sym_name))
                ),
                sym_val
            ),
        };
        trace.push(SymbolicInitStep {
            metric: eq.metric.clone(),
            formula_latex: eq.formula_latex.clone(),
            solved_var: dv.name.clone(),
            solved_expr_latex,
            value: clamped_val,
            clamped: was_clamped,
        });
    }

    // Pass 2: Bounded damped Gauss-Newton polish on coupled symbolic equations (`<= 6` eqs)
    // whenever `equations.len() >= 2` and variables participate cleanly via LinearScale.
    let active_lin_vars: Vec<(usize, String)> = design_vars
        .iter()
        .enumerate()
        .filter_map(|(i, dv)| {
            if alias_table.iter().any(|(_, t)| {
                t.var_name == dv.name && matches!(t.kind, SymbolVarKind::LinearScale(_))
            }) {
                Some((i, dv.name.clone()))
            } else {
                None
            }
        })
        .collect();
    if !equations.is_empty()
        && equations.len() <= 6
        && !active_lin_vars.is_empty()
        && active_lin_vars.len() <= 6
    {
        let m = equations.len();
        let k = active_lin_vars.len();
        let mut x_cur: Vec<f64> = active_lin_vars
            .iter()
            .map(|&(idx, _)| x_init[idx])
            .collect();
        let mut res = vec![0.0; m];
        let mut jac = vec![0.0; m * k];
        let eval_res = |xv: &[f64], out: &mut [f64]| {
            let mut dmap = updated_design.clone();
            for (c, &(_, ref nm)) in active_lin_vars.iter().enumerate() {
                dmap.insert(nm.clone(), xv[c]);
            }
            for (r, eq) in equations.iter().enumerate() {
                let b = refresh_bindings(&eq.bindings, &dmap, alias_table, &solved_sym_vals);
                let val = eval_candidate_root(work_arena, eq.formula, &b).unwrap_or(eq.target_val);
                let sc = eq.target_val.abs().max(1e-12);
                let diff = (val - eq.target_val) / sc;
                out[r] = match eq.sense {
                    SpecSense::Eq => diff,
                    SpecSense::Ge => {
                        if val < eq.target_val {
                            diff
                        } else {
                            0.0
                        }
                    }
                    SpecSense::Le => {
                        if val > eq.target_val {
                            diff
                        } else {
                            0.0
                        }
                    }
                };
            }
        };
        let mut r_tmp = vec![0.0; m];
        for _iter in 0..20 {
            eval_res(&x_cur, &mut res);
            let norm2: f64 = res.iter().map(|v| v * v).sum();
            if norm2 <= 1e-12 {
                break;
            }
            for c in 0..k {
                let h = x_cur[c].abs().max(1e-12) * 1e-6;
                let orig = x_cur[c];
                x_cur[c] = orig + h;
                eval_res(&x_cur, &mut r_tmp);
                x_cur[c] = orig;
                for r in 0..m {
                    jac[r * k + c] = (r_tmp[r] - res[r]) / h;
                }
            }
            // Solve `(J^T J + 1e-3 I) dx = -J^T res` via tiny Gauss elimination (`k <= 6`).
            let mut a = vec![0.0; k * k];
            let mut rhs = vec![0.0; k];
            for r in 0..m {
                for i in 0..k {
                    rhs[i] -= jac[r * k + i] * res[r];
                    for j in 0..k {
                        a[i * k + j] += jac[r * k + i] * jac[r * k + j];
                    }
                }
            }
            for i in 0..k {
                a[i * k + i] += 1e-3;
            }
            if let Some(dx) = solve_small_dense_linear(&mut a, &mut rhs, k) {
                let mut cand = vec![0.0; k];
                for c in 0..k {
                    let (dv_idx, _) = active_lin_vars[c];
                    let dv = &design_vars[dv_idx];
                    cand[c] = clamp_interior(x_cur[c] + dx[c], dv.lb, dv.ub, dv.scale);
                }
                eval_res(&cand, &mut r_tmp);
                let cand_norm2: f64 = r_tmp.iter().map(|v| v * v).sum();
                if cand_norm2 < norm2 {
                    x_cur = cand;
                } else {
                    break;
                }
            } else {
                break;
            }
        }
        for (c, &(dv_idx, _)) in active_lin_vars.iter().enumerate() {
            x_init[dv_idx] = x_cur[c];
        }
    }

    trace
}

fn solve_small_dense_linear(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if max_v <= 1e-18 || !max_v.is_finite() {
            return None;
        }
        if piv != col {
            for j in col..n {
                a.swap(col * n + j, piv * n + j);
            }
            b.swap(col, piv);
        }
        let inv_p = 1.0 / a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] * inv_p;
            if factor == 0.0 {
                continue;
            }
            for j in col..n {
                a[row * n + j] -= factor * a[col * n + j];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        x[i] = s / a[i * n + i];
        if !x[i].is_finite() {
            return None;
        }
    }
    Some(x)
}

// ======================================================================
// Domain 1: Analog IC Closed-Loop Sizing (Gain + UGF + PM + Noise)
// ======================================================================

/// Sizing request for Domain 1 Analog IC amplifiers & op-amps.
#[derive(Clone, Debug)]
pub struct AnalogIcSizingRequest<'a> {
    pub base_params: &'a [f64],
    pub design_vars: Vec<DesignVar>,
    pub specs: Vec<SpecTarget>,
    pub in_source: usize,
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub f_dc: f64,
    pub f_min: f64,
    pub f_max: f64,
    pub f_noise: Option<f64>,
    pub temp_k: f64,
    pub loop_break_elem: Option<usize>,
    pub loop_break_node: Option<NodeId>,
    pub loop_downstream_elems: Vec<usize>,
    pub vdsat_margin: f64,
    pub power_weight: f64,
    pub config: SizingConfig,
}

impl<'a> AnalogIcSizingRequest<'a> {
    pub fn new(
        out_p: NodeId,
        out_n: NodeId,
        in_source: usize,
        design_vars: Vec<DesignVar>,
        specs: Vec<SpecTarget>,
        base_params: &'a [f64],
    ) -> Self {
        Self {
            base_params,
            design_vars,
            specs,
            in_source,
            out_p,
            out_n,
            f_dc: 1.0,
            f_min: 1.0,
            f_max: 1.0e9,
            f_noise: Some(1.0e4),
            temp_k: DEFAULT_TEMP_K,
            loop_break_elem: None,
            loop_break_node: None,
            loop_downstream_elems: Vec::new(),
            vdsat_margin: 0.05,
            power_weight: 0.0,
            config: SizingConfig::default(),
        }
    }
}

/// Evaluates scalar open-loop DC gain (dB), UGF (Hz), continuously unwrapped PM (deg),
/// spot input-referred noise (`V/rtHz`), and `(dg_dw, dphi_dw)` at `w_ugf` for the
/// current operating point without any extra DC solves.
#[allow(clippy::too_many_arguments)]
fn eval_analog_ac_metrics(
    ac_tpl: &NonlinearAcTemplate,
    ac_plan: &SparseAcPlan,
    dc_x: &[f64],
    params: &[f64],
    f_dc: f64,
    f_min: f64,
    f_max: f64,
    lin_vals_buf: &mut [f64],
    grid_omegas: &[f64],
    grid_re: &mut [f64],
    grid_im: &mut [f64],
) -> Result<(f64, f64, f64, f64, f64, f64, f64, f64), CircuitError> {
    ac_tpl.linearize_values_into(dc_x, params, SimdMode::Off, lin_vals_buf)?;
    ac_plan
        .sweep_corners_into(lin_vals_buf, 1, grid_omegas, grid_re, grid_im)
        .map_err(|e| CircuitError::Shape(format!("analog AC sweep failed: {e}")))?;

    let w_dc = TAU * f_dc.max(1e-3);
    let h_dc_re = grid_re[0];
    let h_dc_im = grid_im[0];
    let h_dc_mag = h_dc_re.hypot(h_dc_im).max(1e-30);
    let dc_gain_db = 20.0 * h_dc_mag.log10();
    let dc_sign = if h_dc_re >= 0.0 { 1.0 } else { -1.0 };

    // Sweep log grid `grid_omegas[1..]` to locate unity-gain crossing (`|H| = 1`)
    // and track continuously unwrapped phase from DC sign reference.
    let n_grid = grid_omegas.len() - 1;
    let mut prev_re = h_dc_re * dc_sign;
    let mut prev_im = h_dc_im * dc_sign;
    let mut phi_unwrapped = prev_im.atan2(prev_re);
    let mut prev_log_mag = (prev_re.hypot(prev_im)).max(1e-30).ln();

    let mut bracket: Option<(f64, f64, f64, f64, f64)> = None; // (w_lo, w_hi, log_lo, log_hi, phi_at_lo)
    for k in 1..=n_grid {
        let re = grid_re[k] * dc_sign;
        let im = grid_im[k] * dc_sign;
        // Phase step from `(prev_re, prev_im)` to `(re, im)` using dot & cross products
        let dot = prev_re * re + prev_im * im;
        let cross = prev_re * im - prev_im * re;
        let dphi = cross.atan2(dot);
        let phi_curr = phi_unwrapped + dphi;
        let log_mag = re.hypot(im).max(1e-30).ln();

        if bracket.is_none() && k >= 2 && (prev_log_mag >= 0.0 && log_mag <= 0.0) {
            bracket = Some((
                grid_omegas[k - 1],
                grid_omegas[k],
                prev_log_mag,
                log_mag,
                phi_unwrapped,
            ));
        }
        prev_re = re;
        prev_im = im;
        phi_unwrapped = phi_curr;
        prev_log_mag = log_mag;
    }

    let eval_one = |w: f64| -> Result<(f64, f64), CircuitError> {
        let mut r = [0.0f64; 1];
        let mut im = [0.0f64; 1];
        ac_plan
            .sweep_corners_into(lin_vals_buf, 1, &[w], &mut r, &mut im)
            .map_err(|e| CircuitError::Shape(e.to_string()))?;
        Ok((r[0], im[0]))
    };

    let (w_ugf, phi_ugf_rad) =
        if let Some((mut w_lo, mut w_hi, mut f_lo, mut f_hi, phi_lo)) = bracket {
            for _ in 0..16 {
                let log_w = if (f_hi - f_lo).abs() > 1e-12 {
                    let lw0 = w_lo.ln();
                    let lw1 = w_hi.ln();
                    let s = lw0 - f_lo * (lw1 - lw0) / (f_hi - f_lo);
                    if s > lw0 && s < lw1 {
                        s
                    } else {
                        0.5 * (lw0 + lw1)
                    }
                } else {
                    0.5 * (w_lo.ln() + w_hi.ln())
                };
                let w_mid = log_w.exp();
                let (rm, im) = eval_one(w_mid)?;
                let fm = rm.hypot(im).max(1e-30).ln();
                if fm.abs() < 1e-10 || (w_hi - w_lo) / w_mid <= 1e-9 {
                    w_lo = w_mid;
                    w_hi = w_mid;
                    break;
                }
                if fm > 0.0 {
                    w_lo = w_mid;
                    f_lo = fm;
                } else {
                    w_hi = w_mid;
                    f_hi = fm;
                }
            }
            let w_u = 0.5 * (w_lo + w_hi);
            let (ru, imu) = eval_one(w_u)?;
            let (r_lo_w, i_lo_w) = eval_one(w_lo.min(bracket.unwrap().0))?;
            let dot = (r_lo_w * dc_sign) * (ru * dc_sign) + (i_lo_w * dc_sign) * (imu * dc_sign);
            let cross = (r_lo_w * dc_sign) * (imu * dc_sign) - (i_lo_w * dc_sign) * (ru * dc_sign);
            let phi_u = phi_lo + cross.atan2(dot);
            (w_u, phi_u)
        } else {
            // Gain never crossed 0 dB in [f_min, f_max] -> fall back smoothly to geometric midpoint or upper edge
            let w_fb = if prev_log_mag > 0.0 {
                TAU * f_max
            } else {
                TAU * f_min.max(f_dc * 2.0)
            };
            (w_fb, phi_unwrapped)
        };

    let f_ugf = w_ugf / TAU;
    let pm_deg = 180.0 + phi_ugf_rad * (180.0 / PI);

    // Local frequency derivatives at `w_ugf`: `dg/dw` and `dphi/dw` where `g = ln|H|`
    let eps = 1e-4;
    let wm = w_ugf * (1.0 - eps);
    let wp = w_ugf * (1.0 + eps);
    let (rm, imm) = eval_one(wm)?;
    let (rp, imp) = eval_one(wp)?;
    let gm = rm.hypot(imm).max(1e-30).ln();
    let gp = rp.hypot(imp).max(1e-30).ln();
    let dw = 2.0 * eps * w_ugf;
    let dg_dw = (gp - gm) / dw;
    let dot_pm = rm * rp + imm * imp;
    let cross_pm = rm * imp - imm * rp;
    let dphi_dw = cross_pm.atan2(dot_pm) / dw;

    let (ru_raw, iu_raw) = eval_one(w_ugf)?;
    let _ = w_dc;
    Ok((
        dc_gain_db, f_ugf, pm_deg, w_ugf, dg_dw, dphi_dw, ru_raw, iu_raw,
    ))
}

/// Evaluates MOS saturation barrier penalty + DC node cotangents `d(barrier)/d(dc_x)`
/// using finite perturbation of EKV operating point extraction (called ONLY when a MOS
/// violates `|vds| >= |vdsat| + vdsat_margin`).
#[allow(clippy::too_many_arguments)]
fn accumulate_mos_sat_barrier(
    netlist: &NonlinearNetlist,
    dc_plan: &NonlinearDcPlan,
    dc_x: &[f64],
    params: &[f64],
    vdsat_margin: f64,
    barrier_weight: f64,
    dc_node_cot: &mut [f64],
    ops_buf: &mut [MosOpPoint],
    ops_tmp: &mut [MosOpPoint],
    x_pert: &mut [f64],
) -> Result<f64, CircuitError> {
    if barrier_weight <= 0.0 || netlist.mos_devices().is_empty() {
        return Ok(0.0);
    }
    dc_plan.extract_mos_op_into(dc_x, params, ops_buf)?;
    let mut barrier_loss = 0.0;
    let scale = 0.1_f64;
    let h = 1e-6_f64;

    x_pert.copy_from_slice(dc_x);
    for (idx, rec) in netlist.mos_devices().iter().enumerate() {
        let op = &ops_buf[idx];
        let margin = op.vds.abs() - (op.vdsat.abs() + vdsat_margin);
        if margin >= 0.0 {
            continue;
        }
        let e = -margin / scale;
        barrier_loss += 0.5 * barrier_weight * e * e;
        let dloss_dmargin = -barrier_weight * e / scale;

        let terminals = [
            netlist.net().node_unknown(rec.d),
            netlist.net().node_unknown(rec.g),
            netlist.net().node_unknown(rec.s),
            netlist.net().node_unknown(rec.b),
        ];
        for t in terminals.into_iter().flatten() {
            let orig = x_pert[t];
            x_pert[t] = orig + h;
            dc_plan.extract_mos_op_into(x_pert, params, ops_tmp)?;
            let mp = ops_tmp[idx].vds.abs() - (ops_tmp[idx].vdsat.abs() + vdsat_margin);
            x_pert[t] = orig - h;
            dc_plan.extract_mos_op_into(x_pert, params, ops_tmp)?;
            let mm = ops_tmp[idx].vds.abs() - (ops_tmp[idx].vdsat.abs() + vdsat_margin);
            x_pert[t] = orig;
            let dm_dx = (mp - mm) / (2.0 * h);
            dc_node_cot[t] += dloss_dmargin * dm_dx;
        }
    }
    Ok(barrier_loss)
}

/// Borrowed-state Domain 1 closed-loop sizing reusing already-compiled `NonlinearDcPlan`,
/// `CoupledDcAcAdjointPlan`, and optional `NoisePlan`.
#[allow(clippy::too_many_arguments)]
pub fn size_analog_ic_from_plans(
    netlist: &NonlinearNetlist,
    dc_plan: &NonlinearDcPlan,
    ac_adj_plan: &CoupledDcAcAdjointPlan,
    noise_plan: Option<&NoisePlan>,
    req: &AnalogIcSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let t_total = Timer::start();
    if req.design_vars.is_empty() {
        return Err(CircuitError::Shape(
            "AnalogIcSizing requires at least one DesignVar".into(),
        ));
    }
    let pmap = DesignParamMap::new(netlist, &req.design_vars, req.base_params)?;
    let n_dv = req.design_vars.len();
    let n_net_p = netlist.param_count();
    let is_diff = req.out_n != GND;
    let ac_n_probes = if is_diff { 2 } else { 1 };
    if ac_adj_plan.num_probes() != ac_n_probes {
        return Err(CircuitError::Shape(format!(
            "CoupledDcAcAdjointPlan has {} probes, expected {ac_n_probes} for out_p/out_n",
            ac_adj_plan.num_probes()
        )));
    }

    let mut ac_cfg = AcPlanConfig::new(req.out_p, req.out_n);
    ac_cfg.excitation = Some(req.in_source);
    let ac_tpl = dc_plan.compile_ac_template(ac_cfg)?;
    let ac_plan = ac_tpl.ac_plan().with_output(req.out_p, req.out_n);

    // Precompute frequency grid [w_dc, w_grid_0 .. w_grid_31]
    let n_grid = 32usize;
    let f_lo = req.f_min.max(req.f_dc).max(1e-3);
    let f_hi = req.f_max.max(f_lo * 10.0);
    let mut grid_omegas = Vec::with_capacity(1 + n_grid);
    grid_omegas.push(TAU * req.f_dc.max(1e-3));
    for i in 0..n_grid {
        let logf = f_lo.ln() + (f_hi.ln() - f_lo.ln()) * (i as f64 / (n_grid - 1) as f64);
        grid_omegas.push(TAU * logf.exp());
    }

    let dc_cfg = DcSolveConfig::default();

    let dc_adapter = pmap.adapter_for(netlist, dc_plan.param_names())?;
    let ac_adapter = pmap.adapter_for(netlist, ac_adj_plan.param_names())?;
    let noise_adapter = match noise_plan {
        Some(np) => Some(pmap.adapter_for(netlist, np.param_names())?),
        None => None,
    };

    // Pre-allocated scratch buffers
    let mut params_buf = vec![0.0f64; n_net_p];
    let mut dc_params_buf = vec![0.0f64; dc_plan.param_count()];
    let mut ac_params_buf = vec![0.0f64; ac_adj_plan.num_params()];
    let mut noise_params_buf = vec![0.0f64; noise_plan.map_or(0, |p| p.param_names().len())];
    let mut dc_grads_buf = vec![0.0f64; dc_plan.param_count()];
    let mut ac_grads_buf = vec![0.0f64; ac_adj_plan.num_params()];
    let mut noise_grads_buf = vec![0.0f64; noise_plan.map_or(0, |p| p.param_names().len())];
    let n_unk = dc_plan.unknowns();
    let mut dc_x = vec![0.0f64; n_unk];
    let mut x_pert = vec![0.0f64; n_unk];
    let mut lin_vals_buf = vec![0.0f64; ac_tpl.value_count()];
    let mut grid_re = vec![0.0f64; grid_omegas.len()];
    let mut grid_im = vec![0.0f64; grid_omegas.len()];
    let n_mos = netlist.mos_devices().len();
    let mut ops_buf = vec![MosOpPoint::default(); n_mos];
    let mut ops_tmp = vec![MosOpPoint::default(); n_mos];
    let all_unknowns: Vec<usize> = (0..n_unk).collect();
    let mut dc_node_cot = vec![0.0f64; n_unk];
    let mut dc_probe_out = vec![0.0f64; n_unk];
    let mut adj_dc_out = vec![0.0f64; ac_n_probes];
    let mut adj_ac_re = vec![0.0f64; 2 * ac_n_probes];
    let mut adj_ac_im = vec![0.0f64; 2 * ac_n_probes];
    let mut adj_cot_re = vec![0.0f64; 2 * ac_n_probes];
    let mut adj_cot_im = vec![0.0f64; 2 * ac_n_probes];

    let mut noise_o = [0.0f64; 1];
    let mut noise_in = [0.0f64; 1];
    let mut noise_g = [0.0f64; 1];
    let mut noise_ocot = [0.0f64; 1];
    let mut noise_icot = [0.0f64; 1];
    let mut dloss_dmetric = vec![0.0f64; req.specs.len()];

    // ------------------------------------------------------------------
    // Stage 1: Symbolic Formula Inversion & EKV gm/Id Physical Warm-Start
    // ------------------------------------------------------------------
    let t_warm = Timer::start();
    let mut x_init = baseline_design_vector(&req.design_vars);
    let mut symbolic_trace = Vec::new();
    if req.config.use_symbolic_warm_start {
        pmap.fill_net_params(&x_init, &mut params_buf);
        dc_adapter.fill_plan_params(&x_init, &mut dc_params_buf);
        if dc_plan
            .solve_single_into(&dc_params_buf, &mut dc_x, &dc_cfg, SimdMode::Off)
            .is_ok()
        {
            if n_mos > 0 {
                let _ = dc_plan.extract_mos_op_into(&dc_x, &dc_params_buf, &mut ops_buf);
            }
            let tmp_arena = private_arena();
            let mut ai_req = AnalogIcRequest::new(req.out_p, req.out_n, &params_buf);
            ai_req.input_source = Some(req.in_source);
            ai_req.spot_freq_hz = req.f_noise.unwrap_or(1.0e4);
            ai_req.temp_k = req.temp_k;
            ai_req.config = req.config.approx_config.clone();

            if let Ok(ai_res) = approx_analog_ic_from_plans(
                &tmp_arena, netlist, dc_plan, &dc_x, noise_plan, &ai_req,
            ) {
                let aliases = build_symbol_alias_table(
                    netlist,
                    &req.design_vars,
                    &params_buf,
                    if n_mos > 0 { Some(&ops_buf) } else { None },
                );
                let mut eqs = Vec::new();

                // Map requested specs onto symbolic equations in `tmp_arena`:
                for sp in &req.specs {
                    let ml = sp.metric.to_ascii_lowercase();
                    if ml == "dc_gain_db" {
                        let sign_mult = if ai_res.dc_gain.oracle_value < 0.0 {
                            -1.0
                        } else {
                            1.0
                        };
                        let mut formula = ai_res.dc_gain.formula;
                        if sign_mult < 0.0 {
                            formula = tmp_arena.neg(RegionKind::Base, formula);
                        }
                        let mut bmap = HashMap::new();
                        for &(ref k, v) in &ai_res.dc_gain.symbol_bindings {
                            bmap.insert(k.clone(), v);
                        }
                        eqs.push(WarmEquation {
                            metric: sp.metric.clone(),
                            formula,
                            formula_latex: ai_res.dc_gain.latex.clone(),
                            target_val: 10.0f64.powf(sp.target / 20.0),
                            sense: sp.sense,
                            bindings: bmap,
                        });
                    } else if ml == "f_ugf" || ml == "ugf_hz" {
                        if let Some(p1) = ai_res.dominant_poles.first() {
                            // Form textbook `|dc_gain * p1| / (2*pi)` and cancel shared factors
                            let raw_prod = tmp_arena
                                .mul(RegionKind::Base, &[ai_res.dc_gain.formula, p1.formula]);
                            let mut f_ugf_expr =
                                super::report::cancel_compact_rational(&tmp_arena, raw_prod);
                            if ai_res.dc_gain.oracle_value * p1.oracle_value < 0.0 {
                                f_ugf_expr = tmp_arena.neg(RegionKind::Base, f_ugf_expr);
                            }
                            let pi_e = tmp_arena.intern_ext(
                                RegionKind::Base,
                                zym_core::ExtNode::with_aux_u64(
                                    zym_core::ExtKind::Const,
                                    zym_core::ConstId::Pi as u16,
                                    0,
                                ),
                                &[],
                            );
                            let two_pi = tmp_arena.mul(
                                RegionKind::Base,
                                &[tmp_arena.int(RegionKind::Base, 2), pi_e],
                            );
                            let f_hz = tmp_arena.mul(
                                RegionKind::Base,
                                &[
                                    f_ugf_expr,
                                    tmp_arena.pow(
                                        RegionKind::Base,
                                        two_pi,
                                        tmp_arena.int(RegionKind::Base, -1),
                                    ),
                                ],
                            );
                            let mut bmap = HashMap::new();
                            for &(ref k, v) in &ai_res.dc_gain.symbol_bindings {
                                bmap.insert(k.clone(), v);
                            }
                            for &(ref k, v) in &p1.symbol_bindings {
                                bmap.insert(k.clone(), v);
                            }
                            eqs.push(WarmEquation {
                                metric: sp.metric.clone(),
                                formula: f_hz,
                                formula_latex: format_latex(&tmp_arena, f_hz),
                                target_val: sp.target,
                                sense: sp.sense,
                                bindings: bmap,
                            });
                        }
                    } else if ml == "inoise_v_rt_hz" || ml == "inoise_psd" {
                        if let Some(ref inoise) = ai_res.inoise_psd {
                            let target_psd = if ml == "inoise_v_rt_hz" {
                                sp.target * sp.target
                            } else {
                                sp.target
                            };
                            let mut bmap = HashMap::new();
                            for &(ref k, v) in &inoise.symbol_bindings {
                                bmap.insert(k.clone(), v);
                            }
                            eqs.push(WarmEquation {
                                metric: sp.metric.clone(),
                                formula: inoise.formula,
                                formula_latex: inoise.latex.clone(),
                                target_val: target_psd,
                                sense: sp.sense,
                                bindings: bmap,
                            });
                        }
                    } else if (ml == "pm_deg" || ml == "phase_margin_deg")
                        && ai_res.dominant_poles.len() >= 2
                    {
                        // Approximate second pole requirement for phase margin:
                        // `p2 / (2*pi) >= f_ugf_target / tan(90 - PM_target)` -> `|p2|` target
                        let f_ugf_ref = req
                            .specs
                            .iter()
                            .find(|s| {
                                let l = s.metric.to_ascii_lowercase();
                                l == "f_ugf" || l == "ugf_hz"
                            })
                            .map(|s| s.target)
                            .unwrap_or(1.0e7);
                        let phi_rem_rad = (90.0 - sp.target).clamp(5.0, 85.0) * (PI / 180.0);
                        let p2_target = TAU * f_ugf_ref / phi_rem_rad.tan();
                        let p2 = &ai_res.dominant_poles[1];
                        let mut p2_expr = p2.formula;
                        if p2.oracle_value < 0.0 {
                            p2_expr = tmp_arena.neg(RegionKind::Base, p2_expr);
                        }
                        let mut bmap = HashMap::new();
                        for &(ref k, v) in &p2.symbol_bindings {
                            bmap.insert(k.clone(), v);
                        }
                        eqs.push(WarmEquation {
                            metric: sp.metric.clone(),
                            formula: p2_expr,
                            formula_latex: format_latex(&tmp_arena, p2_expr),
                            target_val: p2_target,
                            sense: SpecSense::Ge,
                            bindings: bmap,
                        });
                    }
                }

                // Order `inoise` before `f_ugf` before `pm_deg` so gm_in sets C_c which sets p2.
                symbolic_trace = solve_symbolic_warm_start(
                    &tmp_arena,
                    &req.design_vars,
                    &mut x_init,
                    &eqs,
                    &aliases,
                );
            }
        }
    }
    let warm_start_ms = t_warm.ms();

    // ------------------------------------------------------------------
    // Stage 2: Exact O(1) Adjoint Oracle + Box-Constrained L-BFGS-B
    // ------------------------------------------------------------------
    let mut eval_analog_point = |design_x: &[f64],
                                 want_grad: bool,
                                 out_metrics: &mut [f64],
                                 out_grad: &mut [f64]|
     -> Result<(f64, bool), CircuitError> {
        out_grad.fill(0.0);
        pmap.fill_net_params(design_x, &mut params_buf);
        dc_adapter.fill_plan_params(design_x, &mut dc_params_buf);
        ac_adapter.fill_plan_params(design_x, &mut ac_params_buf);
        if noise_adapter.is_some() {
            if let Some(ref na) = noise_adapter {
                na.fill_plan_params(design_x, &mut noise_params_buf);
            }
        }

        dc_plan.solve_single_into(&dc_params_buf, &mut dc_x, &dc_cfg, SimdMode::Off)?;
        let (dc_gain_db, f_ugf, pm_deg, w_ugf, dg_dw, dphi_dw, ru_raw, iu_raw) =
            eval_analog_ac_metrics(
                &ac_tpl,
                &ac_plan,
                &dc_x,
                &dc_params_buf,
                req.f_dc,
                req.f_min,
                req.f_max,
                &mut lin_vals_buf,
                &grid_omegas,
                &mut grid_re,
                &mut grid_im,
            )?;

        let mut need_noise = false;
        for sp in &req.specs {
            let ml = sp.metric.to_ascii_lowercase();
            if ml == "inoise_v_rt_hz" || ml == "inoise_psd" {
                need_noise = true;
            }
        }

        let inoise_psd = if need_noise {
            let np = noise_plan.ok_or_else(|| {
                CircuitError::Shape("inoise spec requested but NoisePlan is None".into())
            })?;
            let f_n = req.f_noise.unwrap_or(1.0e4);
            np.solve_noise_into(
                &noise_params_buf,
                1,
                &[f_n],
                &mut noise_o,
                &mut noise_in,
                &mut noise_g,
                &dc_cfg,
                SimdMode::Off,
            )?;
            noise_in[0].max(0.0)
        } else {
            0.0
        };

        dloss_dmetric.fill(0.0);
        for (i, sp) in req.specs.iter().enumerate() {
            let ml = sp.metric.to_ascii_lowercase();
            out_metrics[i] = match ml.as_str() {
                "dc_gain_db" => dc_gain_db,
                "f_ugf" | "ugf_hz" => f_ugf,
                "pm_deg" | "phase_margin_deg" => pm_deg,
                "inoise_psd" => inoise_psd,
                "inoise_v_rt_hz" => inoise_psd.sqrt(),
                other => {
                    return Err(CircuitError::Shape(format!(
                        "unsupported AnalogIcSizing metric '{other}'"
                    )));
                }
            };
        }

        let (mut total_loss, all_met) = accumulate_spec_losses(
            &req.specs,
            out_metrics,
            req.config.penalty_weight,
            &mut dloss_dmetric,
        );

        if !want_grad {
            // Still add barrier to objective consistency
            dc_node_cot.fill(0.0);
            let b_loss = accumulate_mos_sat_barrier(
                netlist,
                dc_plan,
                &dc_x,
                &dc_params_buf,
                req.vdsat_margin,
                req.config.regime_barrier_weight,
                &mut dc_node_cot,
                &mut ops_buf,
                &mut ops_tmp,
                &mut x_pert,
            )?;
            return Ok((total_loss + b_loss, all_met && b_loss == 0.0));
        }

        // Aggregate metric cotangents onto DC Gain, f_ugf, PM_deg, and Noise
        let mut c_gain_db = 0.0;
        let mut c_fugf = 0.0;
        let mut c_pm_deg = 0.0;
        let mut c_noise_psd = 0.0;
        for (i, sp) in req.specs.iter().enumerate() {
            let dl = dloss_dmetric[i];
            if dl == 0.0 {
                continue;
            }
            match sp.metric.to_ascii_lowercase().as_str() {
                "dc_gain_db" => c_gain_db += dl,
                "f_ugf" | "ugf_hz" => c_fugf += dl,
                "pm_deg" | "phase_margin_deg" => c_pm_deg += dl,
                "inoise_psd" => c_noise_psd += dl,
                "inoise_v_rt_hz" => {
                    let vn = inoise_psd.sqrt().max(1e-18);
                    c_noise_psd += dl / (2.0 * vn);
                }
                _ => {}
            }
        }

        // Coupled DC->AC + IFT UGF/PM gradient via ONE `solve_dc_ac_vjp_into`
        if c_gain_db != 0.0 || c_fugf != 0.0 || c_pm_deg != 0.0 {
            let omegas_2 = [grid_omegas[0], w_ugf];
            adj_cot_re.fill(0.0);
            adj_cot_im.fill(0.0);

            // Slot 0 (`f_dc`): `H0 = grid_re[0] + j grid_im[0]`
            if c_gain_db != 0.0 {
                let r0 = grid_re[0];
                let i0 = grid_im[0];
                let m2 = (r0 * r0 + i0 * i0).max(1e-30);
                let g_bar = c_gain_db * (20.0 / LN_10);
                let cr = g_bar * r0 / m2;
                let ci = g_bar * i0 / m2;
                if is_diff {
                    adj_cot_re[0] = cr;
                    adj_cot_im[0] = ci;
                    adj_cot_re[1] = -cr;
                    adj_cot_im[1] = -ci;
                } else {
                    adj_cot_re[0] = cr;
                    adj_cot_im[0] = ci;
                }
            }

            // Slot 1 (`w_ugf`): IFT `d(w_ugf)/dp = -(dg/dp) / dg_dw`,
            // `d(PM_deg)/dp = (180/pi) * (dphi/dp - (dphi_dw / dg_dw) * dg/dp)`
            if c_fugf != 0.0 || c_pm_deg != 0.0 {
                let safe_dg_dw = if dg_dw.abs() > 1e-18 {
                    dg_dw
                } else if dg_dw < 0.0 {
                    -1e-18
                } else {
                    1e-18
                };
                let deg_per_rad = 180.0 / PI;
                let g_bar =
                    -c_fugf / (TAU * safe_dg_dw) - c_pm_deg * deg_per_rad * (dphi_dw / safe_dg_dw);
                let phi_bar = c_pm_deg * deg_per_rad;
                let m2u = (ru_raw * ru_raw + iu_raw * iu_raw).max(1e-30);
                // Complex cotangent for `(g = ln|H|, phi = arg H)`:
                // `dL/dR = (g_bar * R - phi_bar * I) / |H|^2`
                // `dL/dI = (g_bar * I + phi_bar * R) / |H|^2`
                let cr = (g_bar * ru_raw - phi_bar * iu_raw) / m2u;
                let ci = (g_bar * iu_raw + phi_bar * ru_raw) / m2u;
                let base = ac_n_probes;
                if is_diff {
                    adj_cot_re[base] = cr;
                    adj_cot_im[base] = ci;
                    adj_cot_re[base + 1] = -cr;
                    adj_cot_im[base + 1] = -ci;
                } else {
                    adj_cot_re[base] = cr;
                    adj_cot_im[base] = ci;
                }
            }

            ac_grads_buf.fill(0.0);
            ac_adj_plan.solve_dc_ac_vjp_into(
                &ac_params_buf,
                1,
                &omegas_2,
                &adj_cot_re,
                &adj_cot_im,
                None,
                &mut adj_dc_out,
                &mut adj_ac_re,
                &mut adj_ac_im,
                &mut ac_grads_buf,
                &dc_cfg,
                SimdMode::Off,
            )?;
            ac_adapter.scatter_plan_grads(&ac_grads_buf, out_grad);
        }

        // Noise VJP
        if c_noise_psd != 0.0 {
            if let (Some(np), Some(ref na)) = (noise_plan, &noise_adapter) {
                let f_n = req.f_noise.unwrap_or(1.0e4);
                noise_ocot[0] = 0.0;
                noise_icot[0] = c_noise_psd;
                noise_grads_buf.fill(0.0);
                np.solve_noise_vjp_into(
                    &noise_params_buf,
                    1,
                    &[f_n],
                    &noise_ocot,
                    &noise_icot,
                    None,
                    &mut noise_o,
                    &mut noise_in,
                    &mut noise_g,
                    &mut noise_grads_buf,
                    &dc_cfg,
                    SimdMode::Off,
                )?;
                na.scatter_plan_grads(&noise_grads_buf, out_grad);
            }
        }

        // Smooth MOS saturation barrier VJP (active only when margin < 0)
        dc_node_cot.fill(0.0);
        let b_loss = accumulate_mos_sat_barrier(
            netlist,
            dc_plan,
            &dc_x,
            &dc_params_buf,
            req.vdsat_margin,
            req.config.regime_barrier_weight,
            &mut dc_node_cot,
            &mut ops_buf,
            &mut ops_tmp,
            &mut x_pert,
        )?;
        if b_loss > 0.0 {
            total_loss += b_loss;
            dc_grads_buf.fill(0.0);
            dc_plan.solve_batch_vjp_into(
                &dc_params_buf,
                &all_unknowns,
                &dc_node_cot,
                &mut dc_probe_out,
                &mut dc_grads_buf,
                &dc_cfg,
                SimdMode::Off,
            )?;
            dc_adapter.scatter_plan_grads(&dc_grads_buf, out_grad);
        }

        // Optional soft area/bias regularization
        if req.power_weight > 0.0 {
            for (i, dv) in req.design_vars.iter().enumerate() {
                let ref_v = x_init[i].abs().max(1e-12);
                let r = design_x[i] / ref_v;
                total_loss += 1e-3 * req.power_weight * r;
                out_grad[i] += 1e-3 * req.power_weight / ref_v;
                let _ = dv;
            }
        }

        Ok((total_loss, all_met && b_loss == 0.0))
    };

    let n_specs = req.specs.len();
    let mut init_metric_vals = vec![0.0; n_specs];
    let mut final_metric_vals = vec![0.0; n_specs];
    let mut tmp_grad = vec![0.0; n_dv];
    let _ = eval_analog_point(&x_init, false, &mut init_metric_vals, &mut tmp_grad)
        .map_err(|e| CircuitError::Shape(format!("Stage2 initial eval at {x_init:?}: {e}")))?;

    let t_opt = Timer::start();
    let (lb, ub, scales) = collect_bounds(&req.design_vars);
    let lcfg = build_lbfgsb_config(&req.config);
    let mut ws = LbfgsbWorkspace::new(n_dv, lcfg.memory_m);
    let mut x_opt = vec![0.0; n_dv];
    let mut opt_metrics_scratch = vec![0.0; n_specs];

    let (_, _, lbfgsb_iters, oracle_evals, converged, _) = minimize_with_workspace_into(
        &mut ws,
        &x_init,
        &lb,
        &ub,
        &scales,
        &lcfg,
        |x, g| eval_analog_point(x, true, &mut opt_metrics_scratch, g),
        &mut x_opt,
    )?;
    let _ = eval_analog_point(&x_opt, false, &mut final_metric_vals, &mut tmp_grad)
        .map_err(|e| CircuitError::Shape(format!("Stage2 final eval at {x_opt:?}: {e}")))?;
    let opt_ms = t_opt.ms();

    let (metrics, all_specs_met) =
        finish_metrics(&req.specs, &init_metric_vals, &final_metric_vals);

    // ------------------------------------------------------------------
    // Stage 3: Post-Sizing Symbolic Re-Certification
    // ------------------------------------------------------------------
    let t_recert = Timer::start();
    let mut final_reports = Vec::new();
    if req.config.recertify_final {
        pmap.fill_net_params(&x_opt, &mut params_buf);
        dc_adapter.fill_plan_params(&x_opt, &mut dc_params_buf);
        dc_plan.solve_single_into(&dc_params_buf, &mut dc_x, &dc_cfg, SimdMode::Off)?;
        let mut ai_req = AnalogIcRequest::new(req.out_p, req.out_n, &params_buf);
        ai_req.input_source = Some(req.in_source);
        ai_req.spot_freq_hz = req.f_noise.unwrap_or(1.0e4);
        ai_req.temp_k = req.temp_k;
        ai_req.config = req.config.approx_config.clone();

        let ai_final =
            approx_analog_ic_from_plans(out_arena, netlist, dc_plan, &dc_x, noise_plan, &ai_req)
                .map_err(|e| {
                    CircuitError::Shape(format!("Stage3 approx_analog_ic at {x_opt:?}: {e}"))
                })?;
        final_reports.push(ai_final.dc_gain);
        final_reports.push(ai_final.transfer);
        final_reports.extend(ai_final.dominant_poles);
        if let Some(np_rep) = ai_final.inoise_psd {
            final_reports.push(np_rep);
        }

        if req.loop_break_elem.is_some() || req.loop_break_node.is_some() {
            let ls_req = LoopStabilityRequest {
                break_elem: req.loop_break_elem,
                break_node: req.loop_break_node,
                downstream_elems: req.loop_downstream_elems.clone(),
                f_min: req.f_min,
                f_max: req.f_max,
                n_grid: 64,
                params: &params_buf,
                config: req.config.approx_config.clone(),
            };
            if let Ok(ls_res) =
                approx_loop_stability_from_plan(out_arena, netlist, dc_plan, &dc_x, &ls_req)
            {
                final_reports.push(ls_res.loop_gain);
                if let Some(ugf) = ls_res.ugf_hz {
                    final_reports.push(ugf);
                }
                if let Some(pm) = ls_res.phase_margin_deg {
                    final_reports.push(pm);
                }
            }
        }
    }
    let recertify_ms = t_recert.ms();

    Ok(SizingResult {
        init_params: pairs_from(&req.design_vars, &x_init),
        opt_params: pairs_from(&req.design_vars, &x_opt),
        symbolic_trace,
        metrics,
        final_reports,
        lbfgsb_iters,
        oracle_evals,
        warm_start_ms,
        opt_ms,
        recertify_ms,
        wall_time_ms: t_total.ms(),
        converged,
        all_specs_met,
    })
}

/// One-shot convenience wrapper compiling DC, Coupled DC->AC, and optional Noise plans
/// before delegating to [`size_analog_ic_from_plans`].
pub fn size_analog_ic(
    netlist: &NonlinearNetlist,
    req: &AnalogIcSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let dc_plan = NonlinearDcPlan::compile(netlist)?;
    let probes = if req.out_n == GND {
        vec![req.out_p]
    } else {
        vec![req.out_p, req.out_n]
    };
    let ac_adj_plan = dc_plan.compile_dc_ac_adjoint_plan_with_excitation(
        netlist,
        &probes,
        Some(req.in_source),
    )?;
    let need_noise = req.f_noise.is_some()
        || req.specs.iter().any(|s| {
            let ml = s.metric.to_ascii_lowercase();
            ml == "inoise_v_rt_hz" || ml == "inoise_psd"
        });
    let noise_plan = if need_noise {
        let mut ncfg = NoiseConfig::new(req.out_p, req.out_n);
        ncfg.input_source = Some(req.in_source);
        ncfg.temp_k = req.temp_k;
        NoisePlan::compile(netlist, ncfg).ok()
    } else {
        None
    };
    size_analog_ic_from_plans(
        netlist,
        &dc_plan,
        &ac_adj_plan,
        noise_plan.as_ref(),
        req,
        out_arena,
    )
}

// ======================================================================
// Domain 2: Power Converter Closed-Loop Sizing (Boost / SEPIC CCM)
// ======================================================================

/// Sizing request for Domain 2 hard-switching power converters (`ShootingPssPlan`).
#[derive(Clone, Debug)]
pub struct PowerSizingRequest<'a> {
    pub base_params: &'a [f64],
    pub design_vars: Vec<DesignVar>,
    pub specs: Vec<SpecTarget>,
    pub v_in: f64,
    pub out_node: NodeId,
    pub inductor_branch_idx: usize,
    pub inductor_elem_idx: Option<usize>,
    pub f_sw: f64,
    pub duty_param_name: Option<String>,
    pub ccm_min_ratio: f64,
    pub ripple_beta: f64,
    pub config: SizingConfig,
}

impl<'a> PowerSizingRequest<'a> {
    pub fn new(
        v_in: f64,
        out_node: NodeId,
        f_sw: f64,
        design_vars: Vec<DesignVar>,
        specs: Vec<SpecTarget>,
        base_params: &'a [f64],
    ) -> Self {
        Self {
            base_params,
            design_vars,
            specs,
            v_in,
            out_node,
            inductor_branch_idx: 0,
            inductor_elem_idx: None,
            f_sw,
            duty_param_name: None,
            ccm_min_ratio: 0.05,
            ripple_beta: 25.0,
            config: SizingConfig::default(),
        }
    }
}

fn resolve_primary_inductor_unknown(
    netlist: &NonlinearNetlist,
    req: &PowerSizingRequest<'_>,
) -> Result<usize, CircuitError> {
    if let Some(elem_idx) = req.inductor_elem_idx {
        if let Some(Element::Inductor { branch, .. }) = netlist.net().elements().get(elem_idx) {
            return Ok(netlist.net().branch_unknown(*branch));
        }
        return Err(CircuitError::Shape(format!(
            "inductor_elem_idx {elem_idx} is not a valid inductor element"
        )));
    }
    Ok(req.inductor_branch_idx)
}

/// Computes smooth minimum `smin = -(1/beta) * ln(sum_m exp(-beta * (sign * v_m)))`
/// and accumulates `weight * d(smin)/d_traj` into `cot`.
fn add_smooth_min_cotangent(
    traj: &[f64],
    m_pts: usize,
    n_unk: usize,
    probe: usize,
    ind_sign: f64,
    beta: f64,
    weight: f64,
    cot: &mut [f64],
) -> f64 {
    let mut vmin = f64::INFINITY;
    for m in 0..m_pts {
        let v = ind_sign * traj[m * n_unk + probe];
        vmin = vmin.min(v);
    }
    let mut sum_lo = 0.0;
    for m in 0..m_pts {
        let v = ind_sign * traj[m * n_unk + probe];
        sum_lo += (beta * (vmin - v)).exp();
    }
    let inv_lo = 1.0 / sum_lo;
    if weight != 0.0 {
        for m in 0..m_pts {
            let v = ind_sign * traj[m * n_unk + probe];
            let p_lo = (beta * (vmin - v)).exp() * inv_lo;
            cot[m * n_unk + probe] += weight * ind_sign * p_lo;
        }
    }
    vmin - sum_lo.ln() / beta
}

/// Borrowed-state Domain 2 closed-loop sizing reusing `ShootingPssPlan`.
pub fn size_power_converter_from_plan(
    netlist: &NonlinearNetlist,
    pss_plan: &ShootingPssPlan,
    req: &PowerSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let t_total = Timer::start();
    if req.design_vars.is_empty() {
        return Err(CircuitError::Shape(
            "PowerSizing requires at least one DesignVar".into(),
        ));
    }
    let pmap = DesignParamMap::new(netlist, &req.design_vars, req.base_params)?;
    let n_dv = req.design_vars.len();
    let n_net_p = netlist.param_count();
    let out_unk = netlist
        .net()
        .node_unknown(req.out_node)
        .ok_or_else(|| CircuitError::Shape("out_node is GND or invalid".into()))?;
    let il_unk = resolve_primary_inductor_unknown(netlist, req)?;
    let n_unk = pss_plan.unknowns();
    let m_pts = pss_plan.num_steps();
    let traj_len = pss_plan.traj_len();

    let pss_adapter = pmap.adapter_for(netlist, pss_plan.param_names())?;
    let mut params_buf = vec![0.0f64; n_net_p];
    let mut pss_params_buf = vec![0.0f64; pss_plan.num_params()];
    let mut traj = vec![0.0f64; traj_len];
    let mut traj_warm = vec![0.0f64; traj_len];
    let mut traj_cot = vec![0.0f64; traj_len];
    let mut pss_grads_buf = vec![0.0f64; pss_plan.num_params()];
    let mut dloss_dmetric = vec![0.0f64; req.specs.len()];
    let mut last_solved_x = vec![0.0f64; n_dv];
    let mut last_solved_valid = false;
    let mut has_warm = false;

    // ------------------------------------------------------------------
    // Stage 1: Symbolic Inversion Warm-Start (M(D), Delta I_L, Delta V_o)
    // ------------------------------------------------------------------
    let mut x_init = baseline_design_vector(&req.design_vars);
    let mut symbolic_trace = Vec::new();
    let mut warm_start_ms = 0.0;
    let mut ind_sign_opt: Option<f64> = None;
    let mut beta_tuple_opt: Option<(f64, f64, f64)> = None;

    if req.config.use_symbolic_warm_start {
        let t_warm = Timer::start();
        pmap.fill_net_params(&x_init, &mut params_buf);
        pss_adapter.fill_plan_params(&x_init, &mut pss_params_buf);
        let init_solve = pss_plan.solve_single_into(&pss_params_buf, &mut traj)?;
        if !init_solve.converged {
            return Err(CircuitError::Shape(format!(
                "initial PowerSizing ShootingPssPlan solve did not converge (res={:.3e})",
                init_solve.residual_inf
            )));
        }
        traj_warm.copy_from_slice(&traj);
        has_warm = true;
        last_solved_x.copy_from_slice(&x_init);
        last_solved_valid = true;

        let base_il = pss_plan.period_metrics(&traj, il_unk)?;
        let base_vo = pss_plan.period_metrics(&traj, out_unk)?;
        ind_sign_opt = Some(if base_il.mean < 0.0 { -1.0 } else { 1.0 });
        let il_scale = base_il
            .ripple_pp
            .abs()
            .max(base_il.mean.abs() * 0.1)
            .max(1e-3);
        let vo_scale = base_vo.ripple_pp.abs().max(req.v_in * 1e-3).max(1e-4);
        beta_tuple_opt = Some((
            (req.ripple_beta / il_scale).clamp(1.0, 5.0e3),
            (req.ripple_beta / vo_scale).clamp(1.0, 1.0e4),
            (req.ripple_beta / base_il.mean.abs().max(0.05)).clamp(2.0, 2.0e3),
        ));

        let tmp_arena = private_arena();
        let mut pssa_req = PowerSsaRequest::new(req.out_node, GND, &params_buf);
        pssa_req.inductor_elem = req.inductor_elem_idx;
        pssa_req.config = req.config.approx_config.clone();
        if let Some(ref d_name) = req.duty_param_name {
            if let Some(idx) = netlist.param_names().iter().position(|n| n == d_name) {
                pssa_req.duty_cycle = Some(params_buf[idx]);
            }
        }
        if let Ok(pssa_res) =
            approx_power_ssa_from_plan(&tmp_arena, netlist, pss_plan, &traj, &pssa_req)
        {
            let mut aliases =
                build_symbol_alias_table(netlist, &req.design_vars, &params_buf, None);
            if let Some(ref d_name) = req.duty_param_name {
                if req.design_vars.iter().any(|d| &d.name == d_name) {
                    aliases.insert(
                        "D".to_string(),
                        SymbolVarTarget {
                            var_name: d_name.clone(),
                            kind: SymbolVarKind::LinearScale(1.0),
                        },
                    );
                }
            }
            let mut eqs = Vec::new();
            for sp in &req.specs {
                let ml = sp.metric.to_ascii_lowercase();
                if ml == "v_out" || ml == "m_dc" {
                    let target_m = if ml == "v_out" {
                        sp.target / req.v_in
                    } else {
                        sp.target
                    };
                    // Match sign of `approx_value` (e.g., inverting Cuk has `M < 0` when `v_out < 0`,
                    // or positive spec magnitude `-v_out` requested by caller).
                    let signed_m = if pssa_res.conversion_ratio.oracle_value < 0.0 && target_m > 0.0
                    {
                        -target_m
                    } else {
                        target_m
                    };
                    let mut bmap = HashMap::new();
                    for &(ref k, v) in &pssa_res.conversion_ratio.symbol_bindings {
                        bmap.insert(k.clone(), v);
                    }
                    eqs.push(WarmEquation {
                        metric: sp.metric.clone(),
                        formula: pssa_res.conversion_ratio.formula,
                        formula_latex: pssa_res.conversion_ratio.latex.clone(),
                        target_val: signed_m,
                        sense: sp.sense,
                        bindings: bmap,
                    });
                } else if ml == "delta_il" || ml == "delta_il_ratio" {
                    let target_dil = if ml == "delta_il_ratio" {
                        sp.target * base_il.mean.abs().max(1e-3)
                    } else {
                        sp.target
                    };
                    let mut bmap = HashMap::new();
                    for &(ref k, v) in &pssa_res.inductor_ripple.symbol_bindings {
                        bmap.insert(k.clone(), v);
                    }
                    eqs.push(WarmEquation {
                        metric: sp.metric.clone(),
                        formula: pssa_res.inductor_ripple.formula,
                        formula_latex: pssa_res.inductor_ripple.latex.clone(),
                        target_val: target_dil,
                        sense: sp.sense,
                        bindings: bmap,
                    });
                } else if ml == "delta_vo" || ml == "delta_vo_ratio" {
                    let v_out_target = req
                        .specs
                        .iter()
                        .find(|s| s.metric.eq_ignore_ascii_case("v_out"))
                        .map(|s| s.target.abs())
                        .unwrap_or_else(|| base_vo.mean.abs().max(req.v_in));
                    let target_dvo = if ml == "delta_vo_ratio" {
                        sp.target * v_out_target
                    } else {
                        sp.target
                    };
                    let mut bmap = HashMap::new();
                    for &(ref k, v) in &pssa_res.output_ripple.symbol_bindings {
                        bmap.insert(k.clone(), v);
                    }
                    // Update `V_out` binding if `v_out` spec present so C_o scales at target V_out!
                    if bmap.contains_key("V_out") {
                        bmap.insert("V_out".to_string(), v_out_target);
                    }
                    eqs.push(WarmEquation {
                        metric: sp.metric.clone(),
                        formula: pssa_res.output_ripple.formula,
                        formula_latex: pssa_res.output_ripple.latex.clone(),
                        target_val: target_dvo,
                        sense: sp.sense,
                        bindings: bmap,
                    });
                }
            }
            symbolic_trace = solve_symbolic_warm_start(
                &tmp_arena,
                &req.design_vars,
                &mut x_init,
                &eqs,
                &aliases,
            );
        }
        warm_start_ms = t_warm.ms();
    }

    // ------------------------------------------------------------------
    // Stage 2: Warm-Started Shooting PSS + O(1) Periodic Adjoint VJP
    // ------------------------------------------------------------------
    let mut eval_power_point = |design_x: &[f64],
                                want_grad: bool,
                                out_metrics: &mut [f64],
                                out_grad: &mut [f64]|
     -> Result<(f64, bool), CircuitError> {
        out_grad.fill(0.0);
        pmap.fill_net_params(design_x, &mut params_buf);
        pss_adapter.fill_plan_params(design_x, &mut pss_params_buf);

        let same_as_last = last_solved_valid
            && last_solved_x
                .iter()
                .zip(design_x.iter())
                .all(|(&a, &b)| (a - b).abs() == 0.0);
        if !same_as_last {
            let res = if has_warm {
                let r_warm = pss_plan.solve_single_warm_into(
                    &pss_params_buf,
                    &traj_warm[..n_unk],
                    &mut traj,
                )?;
                if r_warm.converged {
                    r_warm
                } else {
                    pss_plan.solve_single_into(&pss_params_buf, &mut traj)?
                }
            } else {
                pss_plan.solve_single_into(&pss_params_buf, &mut traj)?
            };
            if !res.converged {
                return Err(CircuitError::Shape(format!(
                    "ShootingPssPlan failed at trial point (res={:.3e})",
                    res.residual_inf
                )));
            }
            traj_warm.copy_from_slice(&traj);
            has_warm = true;
            last_solved_x.copy_from_slice(design_x);
            last_solved_valid = true;
        }

        let m_vo = pss_plan.period_metrics(&traj, out_unk)?;
        let m_il = pss_plan.period_metrics(&traj, il_unk)?;
        let ind_sign =
            *ind_sign_opt.get_or_insert_with(|| if m_il.mean < 0.0 { -1.0 } else { 1.0 });
        let (beta_il, beta_vo, beta_ccm) = *beta_tuple_opt.get_or_insert_with(|| {
            let il_scale = m_il.ripple_pp.abs().max(m_il.mean.abs() * 0.1).max(1e-3);
            let vo_scale = m_vo.ripple_pp.abs().max(req.v_in * 1e-3).max(1e-4);
            (
                (req.ripple_beta / il_scale).clamp(1.0, 5.0e3),
                (req.ripple_beta / vo_scale).clamp(1.0, 1.0e4),
                (req.ripple_beta / m_il.mean.abs().max(0.05)).clamp(2.0, 2.0e3),
            )
        });
        let v_out_mean = m_vo.mean;
        let il_mean_abs = m_il.mean.abs().max(1e-9);
        let il_sign = if m_il.mean < 0.0 { -1.0 } else { 1.0 };

        let dil_smooth = pss_plan.smooth_ripple_pp(&traj, il_unk, beta_il)?;
        let dvo_smooth = pss_plan.smooth_ripple_pp(&traj, out_unk, beta_vo)?;
        // Exact peak-to-peak for feasibility predicate; smooth LogSumExp for C^infty gradient
        let dil_check = if want_grad {
            dil_smooth
        } else {
            m_il.ripple_pp
        };
        let dvo_check = if want_grad {
            dvo_smooth
        } else {
            m_vo.ripple_pp
        };

        for (i, sp) in req.specs.iter().enumerate() {
            out_metrics[i] = match sp.metric.to_ascii_lowercase().as_str() {
                "v_out" => v_out_mean,
                "m_dc" => v_out_mean / req.v_in,
                "delta_il" => dil_check,
                "delta_il_ratio" => dil_check / il_mean_abs,
                "delta_vo" => dvo_check,
                "delta_vo_ratio" => dvo_check / v_out_mean.abs().max(1e-9),
                other => {
                    return Err(CircuitError::Shape(format!(
                        "unsupported PowerSizing metric '{other}'"
                    )));
                }
            };
        }

        dloss_dmetric.fill(0.0);
        let (mut total_loss, all_met) = accumulate_spec_losses(
            &req.specs,
            out_metrics,
            req.config.penalty_weight,
            &mut dloss_dmetric,
        );

        traj_cot.fill(0.0);
        if want_grad {
            for (i, sp) in req.specs.iter().enumerate() {
                let dl = dloss_dmetric[i];
                if dl == 0.0 {
                    continue;
                }
                match sp.metric.to_ascii_lowercase().as_str() {
                    "v_out" => {
                        pss_plan.add_period_mean_cotangent_into(out_unk, dl, &mut traj_cot)?;
                    }
                    "m_dc" => {
                        pss_plan.add_period_mean_cotangent_into(
                            out_unk,
                            dl / req.v_in,
                            &mut traj_cot,
                        )?;
                    }
                    "delta_il" => {
                        pss_plan.add_smooth_ripple_cotangent_into(
                            &traj,
                            il_unk,
                            beta_il,
                            dl,
                            &mut traj_cot,
                        )?;
                    }
                    "delta_il_ratio" => {
                        pss_plan.add_smooth_ripple_cotangent_into(
                            &traj,
                            il_unk,
                            beta_il,
                            dl / il_mean_abs,
                            &mut traj_cot,
                        )?;
                        pss_plan.add_period_mean_cotangent_into(
                            il_unk,
                            -dl * il_sign * dil_smooth / (il_mean_abs * il_mean_abs),
                            &mut traj_cot,
                        )?;
                    }
                    "delta_vo" => {
                        pss_plan.add_smooth_ripple_cotangent_into(
                            &traj,
                            out_unk,
                            beta_vo,
                            dl,
                            &mut traj_cot,
                        )?;
                    }
                    "delta_vo_ratio" => {
                        let vo_sign = if v_out_mean < 0.0 { -1.0 } else { 1.0 };
                        let vo_abs = v_out_mean.abs().max(1e-9);
                        pss_plan.add_smooth_ripple_cotangent_into(
                            &traj,
                            out_unk,
                            beta_vo,
                            dl / vo_abs,
                            &mut traj_cot,
                        )?;
                        pss_plan.add_period_mean_cotangent_into(
                            out_unk,
                            -dl * vo_sign * dvo_smooth / (vo_abs * vo_abs),
                            &mut traj_cot,
                        )?;
                    }
                    _ => {}
                }
            }
        }

        // Smooth CCM regime barrier (`min(i_L) >= ccm_min_ratio * mean(i_L)`)
        let smin_il = add_smooth_min_cotangent(
            &traj,
            m_pts,
            n_unk,
            il_unk,
            ind_sign,
            beta_ccm,
            0.0,
            &mut traj_cot,
        );
        let target_min = req.ccm_min_ratio * il_mean_abs;
        let mut ccm_ok = true;
        if req.config.regime_barrier_weight > 0.0 && smin_il < target_min {
            ccm_ok = false;
            let sc = il_mean_abs.max(0.1);
            let e = (target_min - smin_il) / sc;
            total_loss += 0.5 * req.config.regime_barrier_weight * e * e;
            if want_grad {
                let dl_dmin = -req.config.regime_barrier_weight * e / sc;
                let _ = add_smooth_min_cotangent(
                    &traj,
                    m_pts,
                    n_unk,
                    il_unk,
                    ind_sign,
                    beta_ccm,
                    dl_dmin,
                    &mut traj_cot,
                );
                pss_plan.add_period_mean_cotangent_into(
                    il_unk,
                    -dl_dmin * req.ccm_min_ratio * il_sign,
                    &mut traj_cot,
                )?;
            }
        }

        if want_grad {
            pss_grads_buf.fill(0.0);
            pss_plan.solve_vjp_from_traj_into(
                &pss_params_buf,
                1,
                &traj,
                &traj_cot,
                &mut pss_grads_buf,
            )?;
            pss_adapter.scatter_plan_grads(&pss_grads_buf, out_grad);
        }

        Ok((total_loss, all_met && ccm_ok))
    };

    let n_specs = req.specs.len();
    let mut init_metric_vals = vec![0.0; n_specs];
    let mut final_metric_vals = vec![0.0; n_specs];
    let mut tmp_grad = vec![0.0; n_dv];
    let _ = eval_power_point(&x_init, false, &mut init_metric_vals, &mut tmp_grad)?;

    let t_opt = Timer::start();
    let (lb, ub, scales) = collect_bounds(&req.design_vars);
    let lcfg = build_lbfgsb_config(&req.config);
    let mut ws = LbfgsbWorkspace::new(n_dv, lcfg.memory_m);
    let mut x_opt = vec![0.0; n_dv];
    let mut opt_metrics_scratch = vec![0.0; n_specs];

    let (_, _, lbfgsb_iters, oracle_evals, converged, _) = minimize_with_workspace_into(
        &mut ws,
        &x_init,
        &lb,
        &ub,
        &scales,
        &lcfg,
        |x, g| eval_power_point(x, true, &mut opt_metrics_scratch, g),
        &mut x_opt,
    )?;
    let _ = eval_power_point(&x_opt, false, &mut final_metric_vals, &mut tmp_grad)?;
    let opt_ms = t_opt.ms();

    let (metrics, all_specs_met) =
        finish_metrics(&req.specs, &init_metric_vals, &final_metric_vals);

    // ------------------------------------------------------------------
    // Stage 3: Post-Sizing Symbolic Re-Certification (`PowerSSA`)
    // ------------------------------------------------------------------
    let t_recert = Timer::start();
    let mut final_reports = Vec::new();
    if req.config.recertify_final {
        // `eval_power_point(&x_opt, ...)` above already solved `pss_plan` into `traj`
        // and populated `params_buf` for `&x_opt`.
        let mut pssa_req = PowerSsaRequest::new(req.out_node, GND, &params_buf);
        pssa_req.inductor_elem = req.inductor_elem_idx;
        pssa_req.config = req.config.approx_config.clone();
        if let Some(ref d_name) = req.duty_param_name {
            if let Some(idx) = netlist.param_names().iter().position(|n| n == d_name) {
                pssa_req.duty_cycle = Some(params_buf[idx]);
            }
        }
        let ssa_final = approx_power_ssa_from_plan(out_arena, netlist, pss_plan, &traj, &pssa_req)?;
        final_reports.push(ssa_final.conversion_ratio);
        final_reports.push(ssa_final.inductor_ripple);
        final_reports.push(ssa_final.output_ripple);
        if let Some(rhp) = ssa_final.rhp_zero {
            final_reports.push(rhp);
        }
    }
    let recertify_ms = t_recert.ms();

    Ok(SizingResult {
        init_params: pairs_from(&req.design_vars, &x_init),
        opt_params: pairs_from(&req.design_vars, &x_opt),
        symbolic_trace,
        metrics,
        final_reports,
        lbfgsb_iters,
        oracle_evals,
        warm_start_ms,
        opt_ms,
        recertify_ms,
        wall_time_ms: t_total.ms(),
        converged,
        all_specs_met,
    })
}

/// One-shot convenience wrapper compiling [`ShootingPssPlan`] before delegating
/// to [`size_power_converter_from_plan`].
pub fn size_power_converter(
    netlist: &NonlinearNetlist,
    pss_cfg: &ShootingPssConfig,
    req: &PowerSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let plan = ShootingPssPlan::compile(netlist, pss_cfg)?;
    size_power_converter_from_plan(netlist, &plan, req, out_arena)
}

// ======================================================================
// Domain 3A: Autonomous LC Oscillator Leeson Phase Noise Sizing
// ======================================================================

/// Sizing request for Domain 3A autonomous oscillators (`AutonomousPnoisePlan`).
#[derive(Clone, Debug)]
pub struct OscSizingRequest<'a> {
    pub base_params: &'a [f64],
    pub design_vars: Vec<DesignVar>,
    pub specs: Vec<SpecTarget>,
    pub tank_p: NodeId,
    pub tank_n: NodeId,
    pub f_osc_guess: f64,
    pub f_offset: f64,
    pub temp_k: f64,
    pub min_amp_v: f64,
    pub config: SizingConfig,
}

impl<'a> OscSizingRequest<'a> {
    pub fn new(
        tank_p: NodeId,
        tank_n: NodeId,
        f_osc_guess: f64,
        f_offset: f64,
        design_vars: Vec<DesignVar>,
        specs: Vec<SpecTarget>,
        base_params: &'a [f64],
    ) -> Self {
        Self {
            base_params,
            design_vars,
            specs,
            tank_p,
            tank_n,
            f_osc_guess,
            f_offset,
            temp_k: DEFAULT_TEMP_K,
            min_amp_v: 0.05,
            config: SizingConfig::default(),
        }
    }
}

fn find_tank_inductor_var(
    netlist: &NonlinearNetlist,
    design_vars: &[DesignVar],
    params: &[f64],
    tank_p: NodeId,
    tank_n: NodeId,
) -> (f64, Vec<(String, String, f64)>) {
    let dv_set: HashSet<&str> = design_vars.iter().map(|d| d.name.as_str()).collect();
    let mut param_syms = HashMap::with_capacity(netlist.param_count());
    let mut pvals = HashMap::with_capacity(netlist.param_count());
    for (i, &sid) in netlist.param_symbols().iter().enumerate() {
        param_syms.insert(sid, params[i]);
        pvals.insert(netlist.param_names()[i].as_str(), params[i]);
    }
    let mut extra = Vec::new();
    let mut l_eff_cand = Vec::new();
    let mut c_lin_cand = Vec::new();
    for el in netlist.net().elements() {
        match *el {
            Element::Inductor { p, n, val, .. } => {
                if p == tank_p || n == tank_p || (tank_n != GND && (p == tank_n || n == tank_n)) {
                    let lv = resolve_elem_val_with_params(netlist, val, &param_syms).unwrap_or(0.0);
                    l_eff_cand.push(lv);
                    if let Some(pname) = elem_referenced_param_name(netlist, val) {
                        if dv_set.contains(pname.as_str()) {
                            let pv = pvals.get(pname.as_str()).copied().unwrap_or(lv);
                            if pv.abs() > 1e-30 {
                                extra.push(("L_eff".into(), pname, lv / pv));
                            }
                        }
                    }
                }
            }
            Element::Capacitor { p, n, val } => {
                if p == tank_p || n == tank_p || (tank_n != GND && (p == tank_n || n == tank_n)) {
                    let cv = resolve_elem_val_with_params(netlist, val, &param_syms).unwrap_or(0.0);
                    c_lin_cand.push(cv);
                    if let Some(pname) = elem_referenced_param_name(netlist, val) {
                        if dv_set.contains(pname.as_str()) {
                            extra.push(("C_eff".into(), pname, cv));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let _ = (l_eff_cand, c_lin_cand);
    (0.0, extra)
}

/// Borrowed-state Domain 3A closed-loop oscillator sizing reusing [`AutonomousPnoisePlan`].
pub fn size_osc_leeson_from_plan(
    netlist: &NonlinearNetlist,
    pnoise_plan: &AutonomousPnoisePlan,
    req: &OscSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let t_total = Timer::start();
    if req.design_vars.is_empty() {
        return Err(CircuitError::Shape(
            "OscSizing requires at least one DesignVar".into(),
        ));
    }
    let pmap = DesignParamMap::new(netlist, &req.design_vars, req.base_params)?;
    let n_dv = req.design_vars.len();
    let n_net_p = netlist.param_count();
    let k_spec = pnoise_plan.spectrum_len();
    let n_hb = pnoise_plan.total_unknowns();
    let up_idx = netlist
        .net()
        .node_unknown(req.tank_p)
        .ok_or_else(|| CircuitError::Shape("tank_p is not a circuit node".into()))?;
    let un_idx = if req.tank_n != GND {
        netlist.net().node_unknown(req.tank_n)
    } else {
        None
    };

    let pnoise_adapter = pmap.adapter_for(netlist, pnoise_plan.param_names())?;
    let offsets = [req.f_offset.max(1.0)];
    let mut params_buf = vec![0.0f64; n_net_p];
    let mut pnoise_params_buf = vec![0.0f64; pnoise_plan.n_params()];
    let mut spec_buf = vec![0.0f64; n_hb];
    let mut pn_lin = [0.0f64; 1];
    let mut pn_dbc = [0.0f64; 1];
    let mut fom_db = [0.0f64; 1];
    let mut pn_lin_cot = [0.0f64; 1];
    let mut pn_dbc_cot = [0.0f64; 1];
    let mut fom_cot = [0.0f64; 1];
    let mut x_bar = vec![0.0f64; n_hb];
    let mut pnoise_grads_buf = vec![0.0f64; pnoise_plan.n_params()];
    let mut dloss_dmetric = vec![0.0f64; req.specs.len()];

    // ------------------------------------------------------------------
    // Stage 1: Symbolic Leeson & Tank f0 Formula Inversion Warm-Start
    // ------------------------------------------------------------------
    let t_warm = Timer::start();
    let mut x_init = baseline_design_vector(&req.design_vars);
    let mut symbolic_trace = Vec::new();
    if req.config.use_symbolic_warm_start {
        pmap.fill_net_params(&x_init, &mut params_buf);
        pnoise_adapter.fill_plan_params(&x_init, &mut pnoise_params_buf);
        if let Ok(pn_res) = pnoise_plan.solve_single(&pnoise_params_buf, &offsets) {
            let tmp_arena = private_arena();
            let mut osc_req = OscLeesonRequest::new(&offsets, &params_buf);
            osc_req.tank_p = Some(req.tank_p);
            osc_req.tank_n = if req.tank_n != GND {
                Some(req.tank_n)
            } else {
                None
            };
            osc_req.config = req.config.approx_config.clone();
            if let Ok(leeson_res) =
                approx_osc_leeson_from_plan(&tmp_arena, netlist, pnoise_plan, &pn_res, &osc_req)
            {
                let mut aliases =
                    build_symbol_alias_table(netlist, &req.design_vars, &params_buf, None);
                let (_, extra_tank) = find_tank_inductor_var(
                    netlist,
                    &req.design_vars,
                    &params_buf,
                    req.tank_p,
                    req.tank_n,
                );
                // Match `L_eff` and `C_eff` proportions from `f0.symbol_bindings`.
                let mut b_f0: HashMap<String, f64> = HashMap::new();
                for &(ref k, v) in &leeson_res.f0.symbol_bindings {
                    b_f0.insert(k.clone(), v);
                }
                for (sym_tank, dv_name, raw_elem_val) in extra_tank {
                    if let Some(&eff_val) = b_f0.get(&sym_tank) {
                        if let Some(dv) = req.design_vars.iter().find(|d| d.name == dv_name) {
                            let idx_p = netlist
                                .param_names()
                                .iter()
                                .position(|n| n == &dv.name)
                                .unwrap();
                            let pv = params_buf[idx_p].max(1e-30);
                            // Effective ratio combines series/parallel factor + param multiplier
                            let _ = raw_elem_val;
                            aliases.insert(
                                sym_tank,
                                SymbolVarTarget {
                                    var_name: dv_name,
                                    kind: SymbolVarKind::LinearScale(eff_val / pv),
                                },
                            );
                        }
                    }
                }
                // Map `P_sig` (proportional to tail current/conductance if tail var exists)
                if let Some(&p_sig_val) = leeson_res
                    .phase_noise
                    .symbol_bindings
                    .iter()
                    .find(|(k, _)| k == "P_sig")
                    .map(|(_, v)| v)
                {
                    if let Some(dv) = req.design_vars.iter().find(|d| {
                        let l = d.name.to_ascii_lowercase();
                        l.contains("tail") || l.contains("bias") || l.contains("g_neg")
                    }) {
                        let idx_p = netlist
                            .param_names()
                            .iter()
                            .position(|n| n == &dv.name)
                            .unwrap();
                        let pv = params_buf[idx_p].max(1e-30);
                        aliases.insert(
                            "P_sig".to_string(),
                            SymbolVarTarget {
                                var_name: dv.name.clone(),
                                kind: SymbolVarKind::LinearScale(p_sig_val / pv),
                            },
                        );
                    }
                }

                let mut eqs = Vec::new();
                for sp in &req.specs {
                    let ml = sp.metric.to_ascii_lowercase();
                    if ml == "f_osc" || ml == "f0" {
                        let mut bmap = HashMap::new();
                        for &(ref k, v) in &leeson_res.f0.symbol_bindings {
                            bmap.insert(k.clone(), v);
                        }
                        eqs.push(WarmEquation {
                            metric: sp.metric.clone(),
                            formula: leeson_res.f0.formula,
                            formula_latex: leeson_res.f0.latex.clone(),
                            target_val: sp.target,
                            sense: sp.sense,
                            bindings: bmap,
                        });
                    } else if ml == "phase_noise_dbc" {
                        let mut bmap = HashMap::new();
                        for &(ref k, v) in &leeson_res.phase_noise.symbol_bindings {
                            bmap.insert(k.clone(), v);
                        }
                        eqs.push(WarmEquation {
                            metric: sp.metric.clone(),
                            formula: leeson_res.phase_noise.formula,
                            formula_latex: leeson_res.phase_noise.latex.clone(),
                            target_val: 10.0f64.powf(sp.target / 10.0),
                            sense: sp.sense,
                            bindings: bmap,
                        });
                    }
                }
                symbolic_trace = solve_symbolic_warm_start(
                    &tmp_arena,
                    &req.design_vars,
                    &mut x_init,
                    &eqs,
                    &aliases,
                );
            }
        }
    }
    let warm_start_ms = t_warm.ms();

    // ------------------------------------------------------------------
    // Stage 2: Autonomous PPV Phase-Noise O(1) Adjoint Optimization
    // ------------------------------------------------------------------
    let mut eval_osc_point = |design_x: &[f64],
                              want_grad: bool,
                              out_metrics: &mut [f64],
                              out_grad: &mut [f64]|
     -> Result<(f64, bool), CircuitError> {
        out_grad.fill(0.0);
        pmap.fill_net_params(design_x, &mut params_buf);
        pnoise_adapter.fill_plan_params(design_x, &mut pnoise_params_buf);

        pn_lin_cot[0] = 0.0;
        pn_dbc_cot[0] = 0.0;
        fom_cot[0] = 0.0;
        x_bar.fill(0.0);

        // First solve / warm-evaluate summary + spectrum without cotangents (unless we only need 1 VJP pass?
        // Notice `solve_pnoise_vjp_into` uses fixed cotangents and writes forward outputs! To avoid calling
        // `solve_pnoise_vjp_into` twice, evaluate forward values at `[pn_lin_cot = 0]` or cache — better:
        // `ensure_solved_and_ppv_into_worker` caches exact `params` in worker scratch so a second call with
        // cotangents at identical `params` reuses the exact converged HB+PPV LU with zero forward solve!)
        pnoise_grads_buf.fill(0.0);
        let sum: AutonomousPnoiseSummary = pnoise_plan.solve_pnoise_vjp_into(
            &pnoise_params_buf,
            &offsets,
            &pn_lin_cot,
            None,
            None,
            0.0,
            None,
            &mut spec_buf,
            &mut pn_lin,
            &mut pn_dbc,
            &mut fom_db,
            &mut pnoise_grads_buf,
        )?;
        if !sum.hb.converged {
            return Err(CircuitError::Shape(
                "AutonomousPnoisePlan failed to converge".into(),
            ));
        }

        let c_p = spec_buf[up_idx * k_spec + 1];
        let s_p = spec_buf[up_idx * k_spec + 2];
        let (c1, s1) = if let Some(un) = un_idx {
            (
                c_p - spec_buf[un * k_spec + 1],
                s_p - spec_buf[un * k_spec + 2],
            )
        } else {
            (c_p, s_p)
        };
        let v_amp = c1.hypot(s1);

        for (i, sp) in req.specs.iter().enumerate() {
            out_metrics[i] = match sp.metric.to_ascii_lowercase().as_str() {
                "f_osc" | "f0" => sum.hb.f_osc_hz,
                "phase_noise_dbc" => pn_dbc[0],
                "fom_dbc" => fom_db[0],
                "v_amp" => v_amp,
                other => {
                    return Err(CircuitError::Shape(format!(
                        "unsupported OscSizing metric '{other}'"
                    )));
                }
            };
        }

        dloss_dmetric.fill(0.0);
        let (mut total_loss, all_met) = accumulate_spec_losses(
            &req.specs,
            out_metrics,
            req.config.penalty_weight,
            &mut dloss_dmetric,
        );

        // Smooth startup oscillation amplitude barrier (`v_amp >= min_amp_v`)
        let mut amp_ok = true;
        let mut amp_cot = 0.0;
        if req.config.regime_barrier_weight > 0.0 && v_amp < req.min_amp_v {
            amp_ok = false;
            let sc = req.min_amp_v.max(0.05);
            let e = (req.min_amp_v - v_amp) / sc;
            total_loss += 0.5 * req.config.regime_barrier_weight * e * e;
            amp_cot = -req.config.regime_barrier_weight * e / sc;
        }

        if want_grad {
            let mut f_osc_cot = 0.0;
            for (i, sp) in req.specs.iter().enumerate() {
                let dl = dloss_dmetric[i];
                if dl == 0.0 {
                    continue;
                }
                match sp.metric.to_ascii_lowercase().as_str() {
                    "f_osc" | "f0" => f_osc_cot += dl,
                    "phase_noise_dbc" => pn_dbc_cot[0] += dl,
                    "fom_dbc" => fom_cot[0] += dl,
                    "v_amp" => amp_cot += dl,
                    _ => {}
                }
            }
            if amp_cot != 0.0 && v_amp > 1e-18 {
                let gc = amp_cot * c1 / v_amp;
                let gs = amp_cot * s1 / v_amp;
                x_bar[up_idx * k_spec + 1] += gc;
                x_bar[up_idx * k_spec + 2] += gs;
                if let Some(un) = un_idx {
                    x_bar[un * k_spec + 1] -= gc;
                    x_bar[un * k_spec + 2] -= gs;
                }
            }

            pnoise_grads_buf.fill(0.0);
            let _ = pnoise_plan.solve_pnoise_vjp_into(
                &pnoise_params_buf,
                &offsets,
                &pn_lin_cot,
                Some(&pn_dbc_cot),
                Some(&fom_cot),
                f_osc_cot,
                Some(&x_bar),
                &mut spec_buf,
                &mut pn_lin,
                &mut pn_dbc,
                &mut fom_db,
                &mut pnoise_grads_buf,
            )?;
            pnoise_adapter.scatter_plan_grads(&pnoise_grads_buf, out_grad);
        }

        Ok((total_loss, all_met && amp_ok))
    };

    let n_specs = req.specs.len();
    let mut init_metric_vals = vec![0.0; n_specs];
    let mut final_metric_vals = vec![0.0; n_specs];
    let mut tmp_grad = vec![0.0; n_dv];
    let _ = eval_osc_point(&x_init, false, &mut init_metric_vals, &mut tmp_grad)?;

    let t_opt = Timer::start();
    let (lb, ub, scales) = collect_bounds(&req.design_vars);
    let lcfg = build_lbfgsb_config(&req.config);
    let mut ws = LbfgsbWorkspace::new(n_dv, lcfg.memory_m);
    let mut x_opt = vec![0.0; n_dv];
    let mut opt_metrics_scratch = vec![0.0; n_specs];

    let (_, _, lbfgsb_iters, oracle_evals, converged, _) = minimize_with_workspace_into(
        &mut ws,
        &x_init,
        &lb,
        &ub,
        &scales,
        &lcfg,
        |x, g| eval_osc_point(x, true, &mut opt_metrics_scratch, g),
        &mut x_opt,
    )?;
    let _ = eval_osc_point(&x_opt, false, &mut final_metric_vals, &mut tmp_grad)?;
    let opt_ms = t_opt.ms();

    let (metrics, all_specs_met) =
        finish_metrics(&req.specs, &init_metric_vals, &final_metric_vals);

    // ------------------------------------------------------------------
    // Stage 3: Post-Sizing Symbolic Re-Certification (`OscLeeson`)
    // ------------------------------------------------------------------
    let t_recert = Timer::start();
    let mut final_reports = Vec::new();
    if req.config.recertify_final {
        pmap.fill_net_params(&x_opt, &mut params_buf);
        pnoise_adapter.fill_plan_params(&x_opt, &mut pnoise_params_buf);
        let pn_res = pnoise_plan.solve_single(&pnoise_params_buf, &offsets)?;
        let mut osc_req = OscLeesonRequest::new(&offsets, &params_buf);
        osc_req.tank_p = Some(req.tank_p);
        osc_req.tank_n = if req.tank_n != GND {
            Some(req.tank_n)
        } else {
            None
        };
        osc_req.config = req.config.approx_config.clone();
        let res_final =
            approx_osc_leeson_from_plan(out_arena, netlist, pnoise_plan, &pn_res, &osc_req)?;
        final_reports.push(res_final.f0);
        final_reports.push(res_final.q_loaded);
        final_reports.push(res_final.excess_noise_factor);
        final_reports.push(res_final.phase_noise);
    }
    let recertify_ms = t_recert.ms();

    Ok(SizingResult {
        init_params: pairs_from(&req.design_vars, &x_init),
        opt_params: pairs_from(&req.design_vars, &x_opt),
        symbolic_trace,
        metrics,
        final_reports,
        lbfgsb_iters,
        oracle_evals,
        warm_start_ms,
        opt_ms,
        recertify_ms,
        wall_time_ms: t_total.ms(),
        converged,
        all_specs_met,
    })
}

/// One-shot convenience wrapper compiling [`AutonomousPnoisePlan`] before delegating
/// to [`size_osc_leeson_from_plan`].
pub fn size_osc_leeson(
    netlist: &NonlinearNetlist,
    pnoise_cfg: &AutonomousPnoiseConfig,
    req: &OscSizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let plan = AutonomousPnoisePlan::compile(netlist, pnoise_cfg)?;
    size_osc_leeson_from_plan(netlist, &plan, req, out_arena)
}

// ======================================================================
// Domain 3B: RF LNA / Amplifier Gain + IIP3 Closed-Loop Sizing
// ======================================================================

/// Sizing request for Domain 3B weakly-nonlinear RF amplifiers (`TwoToneHbPlan`).
#[derive(Clone, Debug)]
pub struct RfIip3SizingRequest<'a> {
    pub base_params: &'a [f64],
    pub design_vars: Vec<DesignVar>,
    pub specs: Vec<SpecTarget>,
    pub in_source: usize,
    pub out_probe_idx: usize,
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub r_load: f64,
    pub pin_dbm: f64,
    pub drive: RfDriveConvention,
    pub r_load_param_name: Option<String>,
    pub config: SizingConfig,
}

impl<'a> RfIip3SizingRequest<'a> {
    pub fn new(
        out_p: NodeId,
        in_source: usize,
        out_probe_idx: usize,
        r_load: f64,
        pin_dbm: f64,
        design_vars: Vec<DesignVar>,
        specs: Vec<SpecTarget>,
        base_params: &'a [f64],
    ) -> Self {
        Self {
            base_params,
            design_vars,
            specs,
            in_source,
            out_probe_idx,
            out_p,
            out_n: GND,
            r_load,
            pin_dbm,
            drive: RfDriveConvention::DirectVoltage { r_ref: 50.0 },
            r_load_param_name: None,
            config: SizingConfig::default(),
        }
    }
}

/// Borrowed-state Domain 3B RF linearity + gain sizing reusing [`TwoToneHbPlan`].
pub fn size_rf_iip3_from_plan(
    netlist: &NonlinearNetlist,
    hb2_plan: &TwoToneHbPlan,
    dc_plan: Option<&NonlinearDcPlan>,
    req: &RfIip3SizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let t_total = Timer::start();
    if req.design_vars.is_empty() {
        return Err(CircuitError::Shape(
            "RfIip3Sizing requires at least one DesignVar".into(),
        ));
    }
    let pmap = DesignParamMap::new(netlist, &req.design_vars, req.base_params)?;
    let n_dv = req.design_vars.len();
    let n_net_p = netlist.param_count();
    let n_unk = hb2_plan.unknowns();
    let k_spec = hb2_plan.spectrum_len();
    let n_hb = n_unk * k_spec;

    let r_load_dv_idx = req
        .r_load_param_name
        .as_ref()
        .and_then(|nm| req.design_vars.iter().position(|d| &d.name == nm));
    let r_load_net_idx = req
        .r_load_param_name
        .as_ref()
        .and_then(|nm| netlist.param_names().iter().position(|n| n == nm));

    let hb2_adapter = pmap.adapter_for(netlist, hb2_plan.param_names())?;
    let dc_adapter = match dc_plan {
        Some(dcp) => Some(pmap.adapter_for(netlist, dcp.param_names())?),
        None => None,
    };

    let mut params_buf = vec![0.0f64; n_net_p];
    let mut hb2_params_buf = vec![0.0f64; hb2_plan.param_names().len()];
    let mut dc_params_buf = vec![0.0f64; dc_plan.map_or(0, NonlinearDcPlan::param_count)];
    let mut spectrum = vec![0.0f64; n_hb];
    let mut spec_cot = vec![0.0f64; n_hb];
    let mut cot_oip3 = vec![0.0f64; n_hb];
    let mut cot_imd3 = vec![0.0f64; n_hb];
    let mut hb2_grads_buf = vec![0.0f64; hb2_plan.param_names().len()];
    let mut dloss_dmetric = vec![0.0f64; req.specs.len()];

    // ------------------------------------------------------------------
    // Stage 1: Symbolic IIP3 / Gain Formula Inversion Warm-Start
    // ------------------------------------------------------------------
    let t_warm = Timer::start();
    let mut x_init = baseline_design_vector(&req.design_vars);
    let mut symbolic_trace = Vec::new();
    if req.config.use_symbolic_warm_start {
        pmap.fill_net_params(&x_init, &mut params_buf);
        hb2_adapter.fill_plan_params(&x_init, &mut hb2_params_buf);
        if let Ok(init_spec) = hb2_plan.solve_single(&hb2_params_buf) {
            let tmp_arena = private_arena();
            let r_l_init = r_load_net_idx.map(|i| params_buf[i]).unwrap_or(req.r_load);
            let mut rf_req = RfIip3Request::new(req.out_p, r_l_init, req.drive, &params_buf);
            rf_req.out_n = req.out_n;
            rf_req.input_source = Some(req.in_source);
            rf_req.config = req.config.approx_config.clone();

            if let Ok(rf_res) =
                approx_rf_iip3_from_plan(&tmp_arena, netlist, hb2_plan, &init_spec, &rf_req)
            {
                let mut mos_ops_tmp = Vec::new();
                let mut dc_x_opt: Option<Vec<f64>> = None;
                if let (Some(dcp), Some(ref dca)) = (dc_plan, &dc_adapter) {
                    dca.fill_plan_params(&x_init, &mut dc_params_buf);
                    let dc_cfg = DcSolveConfig::default();
                    if let Ok(dc_x) = dcp.solve_single(&dc_params_buf, &dc_cfg, SimdMode::Off) {
                        if let Ok(ops) = dcp.extract_mos_op(&dc_x, &dc_params_buf) {
                            mos_ops_tmp = ops;
                        }
                        dc_x_opt = Some(dc_x);
                    }
                }
                let mut aliases = build_symbol_alias_table(
                    netlist,
                    &req.design_vars,
                    &params_buf,
                    if mos_ops_tmp.is_empty() {
                        None
                    } else {
                        Some(&mos_ops_tmp)
                    },
                );
                // Alias Taylor `g1` to the dominant MOSFET's `EkvGm` entry so `iip3_v`
                // formulas referencing `g1` map directly to `W_lna` via `invert_ekv_w_for_gm_id`.
                if let Some(dom_rec) = netlist.mos_devices().first() {
                    let gm_key = format!("gm_{}", dom_rec.name);
                    if let Some(target) = aliases.get(&gm_key).cloned() {
                        aliases.entry("g1".to_string()).or_insert(target);
                    }
                }
                let mut eqs = Vec::new();
                let init_gain_db = hb2_plan
                    .imd3_metrics(&init_spec, req.out_probe_idx, r_l_init, req.pin_dbm)
                    .ok()
                    .map(|m| 0.5 * (m.p_fund1_dbm + m.p_fund2_dbm) - req.pin_dbm);
                let wants_gain = req
                    .specs
                    .iter()
                    .any(|s| s.metric.eq_ignore_ascii_case("gain_db"));
                if wants_gain {
                    if let (Some(dcp), Some(ref dc_x), Some(g_init_db)) =
                        (dc_plan, &dc_x_opt, init_gain_db)
                    {
                        let mut ai_req = AnalogIcRequest::new(req.out_p, req.out_n, &params_buf);
                        ai_req.input_source = Some(req.in_source);
                        ai_req.config = req.config.approx_config.clone();
                        if let Ok(ai_res) = approx_analog_ic_from_plans(
                            &tmp_arena, netlist, dcp, dc_x, None, &ai_req,
                        ) {
                            let oracle_mag = ai_res.dc_gain.oracle_value.abs();
                            if oracle_mag > 1e-12 {
                                let k_gain = 10.0f64.powf(g_init_db / 20.0) / oracle_mag;
                                if let Some(sp) = req
                                    .specs
                                    .iter()
                                    .find(|s| s.metric.eq_ignore_ascii_case("gain_db"))
                                {
                                    let sign_neg = ai_res.dc_gain.oracle_value < 0.0;
                                    let formula = if sign_neg {
                                        tmp_arena.neg(RegionKind::Base, ai_res.dc_gain.formula)
                                    } else {
                                        ai_res.dc_gain.formula
                                    };
                                    let mut bmap = HashMap::new();
                                    for &(ref k, v) in &ai_res.dc_gain.symbol_bindings {
                                        bmap.insert(k.clone(), v);
                                    }
                                    let v_target =
                                        10.0f64.powf(sp.target / 20.0) / k_gain.max(1e-12);
                                    eqs.push(WarmEquation {
                                        metric: sp.metric.clone(),
                                        formula,
                                        formula_latex: ai_res.dc_gain.latex.clone(),
                                        target_val: v_target,
                                        sense: sp.sense,
                                        bindings: bmap,
                                    });
                                }
                            }
                        }
                    }
                }
                for sp in &req.specs {
                    let ml = sp.metric.to_ascii_lowercase();
                    if ml == "iip3_dbm" {
                        let v_target = req.drive.dbm_to_peak_v(sp.target);
                        let mut bmap = HashMap::new();
                        for &(ref k, v) in &rf_res.iip3_v.symbol_bindings {
                            bmap.insert(k.clone(), v);
                        }
                        eqs.push(WarmEquation {
                            metric: sp.metric.clone(),
                            formula: rf_res.iip3_v.formula,
                            formula_latex: rf_res.iip3_v.latex.clone(),
                            target_val: v_target,
                            sense: sp.sense,
                            bindings: bmap,
                        });
                    }
                }
                symbolic_trace = solve_symbolic_warm_start(
                    &tmp_arena,
                    &req.design_vars,
                    &mut x_init,
                    &eqs,
                    &aliases,
                );
            }
        }
    }
    let warm_start_ms = t_warm.ms();

    // ------------------------------------------------------------------
    // Stage 2: Exact O(1) Two-Tone HB Adjoint Optimization
    // ------------------------------------------------------------------
    let mut eval_rf_point = |design_x: &[f64],
                             want_grad: bool,
                             out_metrics: &mut [f64],
                             out_grad: &mut [f64]|
     -> Result<(f64, bool), CircuitError> {
        out_grad.fill(0.0);
        pmap.fill_net_params(design_x, &mut params_buf);
        hb2_adapter.fill_plan_params(design_x, &mut hb2_params_buf);
        let r_load_curr = r_load_net_idx
            .map(|i| params_buf[i])
            .unwrap_or(req.r_load)
            .max(1e-12);

        let res = hb2_plan.solve_single_into(&hb2_params_buf, &mut spectrum)?;
        if res.failed > 0 || res.converged == 0 {
            return Err(CircuitError::Shape(
                "TwoToneHbPlan failed to converge".into(),
            ));
        }
        let m = hb2_plan.imd3_metrics(&spectrum, req.out_probe_idx, r_load_curr, req.pin_dbm)?;
        let gain_db = 0.5 * (m.p_fund1_dbm + m.p_fund2_dbm) - req.pin_dbm;

        for (i, sp) in req.specs.iter().enumerate() {
            out_metrics[i] = match sp.metric.to_ascii_lowercase().as_str() {
                "gain_db" => gain_db,
                "iip3_dbm" => m.iip3_dbm,
                "oip3_dbm" => m.oip3_dbm,
                "im3_dbc" => m.im3_dbc,
                other => {
                    return Err(CircuitError::Shape(format!(
                        "unsupported RfIip3Sizing metric '{other}'"
                    )));
                }
            };
        }

        dloss_dmetric.fill(0.0);
        let (total_loss, all_met) = accumulate_spec_losses(
            &req.specs,
            out_metrics,
            req.config.penalty_weight,
            &mut dloss_dmetric,
        );

        if want_grad {
            hb2_plan.oip3_cotangent_into(&spectrum, req.out_probe_idx, &mut cot_oip3)?;
            hb2_plan.imd3_cotangent_into(&spectrum, req.out_probe_idx, &mut cot_imd3)?;
            spec_cot.fill(0.0);

            let mut c_oip3 = 0.0;
            let mut c_gain = 0.0;
            let mut c_iip3 = 0.0;
            let mut c_im3 = 0.0;
            for (i, sp) in req.specs.iter().enumerate() {
                let dl = dloss_dmetric[i];
                if dl == 0.0 {
                    continue;
                }
                match sp.metric.to_ascii_lowercase().as_str() {
                    "oip3_dbm" => c_oip3 += dl,
                    "gain_db" => c_gain += dl,
                    "iip3_dbm" => c_iip3 += dl,
                    "im3_dbc" => c_im3 += dl,
                    _ => {}
                }
            }
            // Linear combination of `oip3_cotangent` (`w_fund=0.75, w_im3=-0.25`)
            // and `imd3_cotangent` (`w_fund=-0.5, w_im3=0.5`):
            // - `gain_db`: `w_fund=0.5, w_im3=0.0` => `oip3 + 0.5 * imd3`
            // - `iip3_dbm`: `w_fund=0.25, w_im3=-0.25` => `-0.5 * imd3`
            let alpha_oip3 = c_oip3 + c_gain;
            let alpha_imd3 = c_im3 + 0.5 * c_gain - 0.5 * c_iip3;
            for k in 0..n_hb {
                spec_cot[k] = alpha_oip3 * cot_oip3[k] + alpha_imd3 * cot_imd3[k];
            }

            hb2_grads_buf.fill(0.0);
            hb2_plan.solve_vjp_from_spectrum_into(
                &hb2_params_buf,
                1,
                &spectrum,
                &spec_cot,
                &mut hb2_grads_buf,
            )?;
            hb2_adapter.scatter_plan_grads(&hb2_grads_buf, out_grad);
            if let Some(rl_dv) = r_load_dv_idx {
                let expl = -10.0 / (LN_10 * r_load_curr);
                out_grad[rl_dv] += (c_oip3 + c_gain) * expl;
            }
        }

        Ok((total_loss, all_met))
    };

    let n_specs = req.specs.len();
    let mut init_metric_vals = vec![0.0; n_specs];
    let mut final_metric_vals = vec![0.0; n_specs];
    let mut tmp_grad = vec![0.0; n_dv];
    let _ = eval_rf_point(&x_init, false, &mut init_metric_vals, &mut tmp_grad)?;

    let t_opt = Timer::start();
    let (lb, ub, scales) = collect_bounds(&req.design_vars);
    let lcfg = build_lbfgsb_config(&req.config);
    let mut ws = LbfgsbWorkspace::new(n_dv, lcfg.memory_m);
    let mut x_opt = vec![0.0; n_dv];
    let mut opt_metrics_scratch = vec![0.0; n_specs];

    let (_, _, lbfgsb_iters, oracle_evals, converged, _) = minimize_with_workspace_into(
        &mut ws,
        &x_init,
        &lb,
        &ub,
        &scales,
        &lcfg,
        |x, g| eval_rf_point(x, true, &mut opt_metrics_scratch, g),
        &mut x_opt,
    )?;
    let _ = eval_rf_point(&x_opt, false, &mut final_metric_vals, &mut tmp_grad)?;
    let opt_ms = t_opt.ms();

    let (metrics, all_specs_met) =
        finish_metrics(&req.specs, &init_metric_vals, &final_metric_vals);

    // ------------------------------------------------------------------
    // Stage 3: Post-Sizing Symbolic Re-Certification (`RfIip3`)
    // ------------------------------------------------------------------
    let t_recert = Timer::start();
    let mut final_reports = Vec::new();
    if req.config.recertify_final {
        pmap.fill_net_params(&x_opt, &mut params_buf);
        hb2_adapter.fill_plan_params(&x_opt, &mut hb2_params_buf);
        let final_spec = hb2_plan.solve_single(&hb2_params_buf)?;
        let r_l_final = r_load_net_idx
            .map(|i| params_buf[i])
            .unwrap_or(req.r_load)
            .max(1e-12);
        let mut rf_req = RfIip3Request::new(req.out_p, r_l_final, req.drive, &params_buf);
        rf_req.out_n = req.out_n;
        rf_req.input_source = Some(req.in_source);
        rf_req.config = req.config.approx_config.clone();
        let rf_final =
            approx_rf_iip3_from_plan(out_arena, netlist, hb2_plan, &final_spec, &rf_req)?;
        final_reports.push(rf_final.iip3_v);
        final_reports.push(rf_final.iip3_dbm);
    }
    let recertify_ms = t_recert.ms();

    Ok(SizingResult {
        init_params: pairs_from(&req.design_vars, &x_init),
        opt_params: pairs_from(&req.design_vars, &x_opt),
        symbolic_trace,
        metrics,
        final_reports,
        lbfgsb_iters,
        oracle_evals,
        warm_start_ms,
        opt_ms,
        recertify_ms,
        wall_time_ms: t_total.ms(),
        converged,
        all_specs_met,
    })
}

/// One-shot convenience wrapper compiling [`TwoToneHbPlan`] before delegating
/// to [`size_rf_iip3_from_plan`].
pub fn size_rf_iip3(
    netlist: &NonlinearNetlist,
    hb2_cfg: &TwoToneHbConfig,
    req: &RfIip3SizingRequest<'_>,
    out_arena: &Arena,
) -> Result<SizingResult, CircuitError> {
    let plan = TwoToneHbPlan::compile(netlist, hb2_cfg)?;
    let dc_plan = NonlinearDcPlan::compile(netlist).ok();
    size_rf_iip3_from_plan(netlist, &plan, dc_plan.as_ref(), req, out_arena)
}
