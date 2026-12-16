//! WebAssembly bindings (`camelCase`) for the templated differentiable implicit
//! DAE engine (`zym-dae`). Gated behind the additive `dae` feature so
//! `circuit-lite` (`--no-default-features`) stays untouched.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::TAU;
use std::sync::Arc;

use wasm_bindgen::prelude::*;
use zym_core::{ExprId, RegionKind, SimdMode, SymbolId};
use zym_dae::{
    AdjointStorage, ControlSchedule, DaeBuilder, DaeCompiledModel, DaeError, DaeWorkspace,
    DiscreteAdjointPlan, InitialCondition, LinearCoeff, LinearizedFreqPlan, ParamId, StateId,
    StateKind, SteadyConfig, SteadyPlan, TimeStepper, TransientConfig, TransientPlan,
};

use crate::context::{borrow_context, global_state, CtxState, ZymContext};
use crate::error::{err, invalid, Result};
use crate::expr::{borrow, coerce, expr_symbol, ZymExpr};

fn map_dae_err(e: DaeError) -> JsError {
    match e {
        DaeError::ArenaMismatch
        | DaeError::EmptySystem
        | DaeError::NonSquareSystem { .. }
        | DaeError::InvalidTemplate(_)
        | DaeError::InvalidIndex(_)
        | DaeError::InvalidConfig(_)
        | DaeError::LengthMismatch { .. } => invalid(e.to_string()),
        DaeError::StructurallySingular
        | DaeError::SingularJacobian(_)
        | DaeError::TransientDidNotConverge { .. }
        | DaeError::Jit(_) => err(format!("engine error: {e}")),
    }
}

fn parse_stepper(method: Option<String>) -> Result<TimeStepper> {
    match method.as_deref().unwrap_or("bdf2") {
        "bdf1" | "euler" => Ok(TimeStepper::Bdf1),
        "trapezoidal" | "trap" => Ok(TimeStepper::Trapezoidal),
        "bdf2" => Ok(TimeStepper::Bdf2),
        other => Err(invalid(format!(
            "method must be 'bdf1', 'trapezoidal'/'trap', or 'bdf2', got {other:?}"
        ))),
    }
}

fn parse_init_mode(init_mode: Option<String>) -> Result<InitialCondition> {
    match init_mode.as_deref().unwrap_or("given") {
        "given" | "fixed" => Ok(InitialCondition::Fixed),
        "steady" => Ok(InitialCondition::Steady),
        other => Err(invalid(format!(
            "initMode must be 'given'/'fixed' or 'steady', got {other:?}"
        ))),
    }
}

fn parse_storage(storage: Option<String>) -> Result<AdjointStorage> {
    match storage.as_deref().unwrap_or("auto") {
        "auto" => Ok(AdjointStorage::Auto),
        "linear_shared_lu" | "linearSharedLu" => Ok(AdjointStorage::LinearSharedLu),
        "cached_lu" | "cachedLu" => Ok(AdjointStorage::CachedLu),
        "trajectory_recompute" | "trajectoryRecompute" => Ok(AdjointStorage::TrajectoryRecompute),
        "binomial_checkpoint" | "binomialCheckpoint" => {
            Ok(AdjointStorage::BinomialCheckpoint { max_snapshots: 32 })
        }
        other => Err(invalid(format!(
            "storage must be 'auto', 'linearSharedLu', 'cachedLu', 'trajectoryRecompute', or 'binomialCheckpoint', got {other:?}"
        ))),
    }
}

/// WebAssembly builder for semi-explicit affine-linear + nonlinear Index-1 DAEs.
#[wasm_bindgen]
pub struct ZymDaeBuilder {
    ctx: Arc<CtxState>,
    states: Vec<(SymbolId, StateKind, bool)>,
    controls: Vec<SymbolId>,
    params: Vec<SymbolId>,
    param_names: HashMap<String, usize>,
    state_names: HashMap<String, usize>,
    linear_m: Vec<(usize, StateId, LinearCoeff)>,
    linear_g: Vec<(usize, StateId, LinearCoeff)>,
    linear_b: Vec<(usize, LinearCoeff)>,
    q_nl: Vec<(usize, ExprId)>,
    f_nl: Vec<(usize, ExprId)>,
    observables: Vec<ExprId>,
    baumgarte_constraints: Vec<(usize, ExprId, Vec<StateId>, Vec<StateId>, f64, f64)>,
    n_rows: usize,
}

impl ZymDaeBuilder {
    fn resolve_state_js(&self, value: &JsValue) -> Result<StateId> {
        if let Some(n) = value.as_f64() {
            if n.fract() == 0.0 && n >= 0.0 {
                let idx = n as usize;
                if idx < self.states.len() {
                    return Ok(StateId(idx));
                }
            }
            return Err(invalid("state index out of bounds"));
        }
        if let Some(name) = value.as_string() {
            return self
                .state_names
                .get(&name)
                .copied()
                .map(StateId)
                .ok_or_else(|| invalid(format!("unknown state {name:?}")));
        }
        if let Some(e) = borrow(value) {
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(invalid("state ZymExpr belongs to another ZymContext"));
            }
            let arena = self.ctx.read()?;
            let sym = expr_symbol(&arena, e.id).map_err(|_| invalid("state must be a symbol"))?;
            return self
                .states
                .iter()
                .position(|(s, _, _)| *s == sym)
                .map(StateId)
                .ok_or_else(|| invalid("symbol is not registered as a state"));
        }
        Err(invalid(
            "state must be an index, string name, or ZymExpr symbol",
        ))
    }

    fn resolve_coeff_js(&self, value: &JsValue) -> Result<LinearCoeff> {
        if let Some(v) = value.as_f64() {
            if !v.is_finite() {
                return Err(invalid("linear coefficient must be finite"));
            }
            return Ok(LinearCoeff::Const(v));
        }
        if let Some(name) = value.as_string() {
            let pid = self
                .param_names
                .get(&name)
                .copied()
                .ok_or_else(|| invalid(format!("unrecognized parameter {name:?}")))?;
            return Ok(LinearCoeff::Param(ParamId(pid)));
        }
        if let Some(e) = borrow(value) {
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(invalid(
                    "linear coefficient ZymExpr belongs to another ZymContext",
                ));
            }
            let arena = self.ctx.read()?;
            if let Ok(sym) = expr_symbol(&arena, e.id) {
                if let Some((idx, _)) = self.params.iter().enumerate().find(|(_, &s)| s == sym) {
                    return Ok(LinearCoeff::Param(ParamId(idx)));
                }
            }
            return Ok(LinearCoeff::Expr(e.id));
        }
        Err(invalid(
            "linear coefficient must be a finite number, registered param name, or ZymExpr",
        ))
    }

    fn coerce_symbol_js(&self, value: &JsValue, what: &str) -> Result<(String, SymbolId)> {
        if let Some(name) = value.as_string() {
            if name.trim().is_empty() {
                return Err(invalid(format!("{what} symbol name cannot be empty")));
            }
            let arena = self.ctx.read()?;
            let sym = arena.symbol(&name);
            return Ok((name, sym));
        }
        if let Some(e) = borrow(value) {
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(invalid(format!("{what} belongs to another ZymContext")));
            }
            let arena = self.ctx.read()?;
            let sym = expr_symbol(&arena, e.id)
                .map_err(|_| invalid(format!("{what} must be a single symbol")))?;
            let name = arena.symbols.name(sym).to_string();
            return Ok((name, sym));
        }
        Err(invalid(format!(
            "{what} must be a string or single-symbol ZymExpr"
        )))
    }

    /// Native helper for tests (`StateId` registration without `JsValue`).
    #[doc(hidden)]
    pub fn add_state_expr(&mut self, sym: &ZymExpr, differential: bool) -> Result<usize> {
        if !Arc::ptr_eq(&sym.ctx, &self.ctx) {
            return Err(invalid("state belongs to another ZymContext"));
        }
        let arena = self.ctx.read()?;
        let s = expr_symbol(&arena, sym.id).map_err(|_| invalid("state must be a symbol"))?;
        let name = arena.symbols.name(s).to_string();
        let kind = if differential {
            StateKind::Differential
        } else {
            StateKind::Algebraic
        };
        let idx = self.states.len();
        self.states.push((s, kind, differential));
        self.state_names.insert(name, idx);
        self.n_rows = self.n_rows.max(self.states.len());
        Ok(idx)
    }

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn add_param_expr(&mut self, sym: &ZymExpr) -> Result<usize> {
        if !Arc::ptr_eq(&sym.ctx, &self.ctx) {
            return Err(invalid("param belongs to another ZymContext"));
        }
        let arena = self.ctx.read()?;
        let s = expr_symbol(&arena, sym.id).map_err(|_| invalid("param must be a symbol"))?;
        let name = arena.symbols.name(s).to_string();
        let idx = self.params.len();
        self.params.push(s);
        self.param_names.insert(name, idx);
        Ok(idx)
    }

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn add_control_expr(&mut self, sym: &ZymExpr) -> Result<usize> {
        if !Arc::ptr_eq(&sym.ctx, &self.ctx) {
            return Err(invalid("control belongs to another ZymContext"));
        }
        let arena = self.ctx.read()?;
        let s = expr_symbol(&arena, sym.id).map_err(|_| invalid("control must be a symbol"))?;
        let idx = self.controls.len();
        self.controls.push(s);
        Ok(idx)
    }

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn stamp_linear_m_const(&mut self, row: usize, col: usize, v: f64) {
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_m
            .push((row, StateId(col), LinearCoeff::Const(v)));
    }

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn stamp_linear_g_const(&mut self, row: usize, col: usize, v: f64) {
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_g
            .push((row, StateId(col), LinearCoeff::Const(v)));
    }

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn stamp_f_nl_expr(&mut self, row: usize, expr: &ZymExpr) -> Result<()> {
        if !Arc::ptr_eq(&expr.ctx, &self.ctx) {
            return Err(invalid("f_nl belongs to another ZymContext"));
        }
        self.n_rows = self.n_rows.max(row + 1);
        self.f_nl.push((row, expr.id));
        Ok(())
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

    /// Native helper for tests.
    #[doc(hidden)]
    pub fn add_baumgarte_native(
        &mut self,
        h_expr: &ZymExpr,
        q_vars: &[usize],
        v_vars: &[usize],
        alpha: f64,
        beta: f64,
    ) -> Result<usize> {
        if !Arc::ptr_eq(&h_expr.ctx, &self.ctx) {
            return Err(invalid("h_expr belongs to another ZymContext"));
        }
        let row = self.next_unstamped_row();
        self.n_rows = self.n_rows.max(row + 1);
        let qs: Vec<StateId> = q_vars.iter().copied().map(StateId).collect();
        let vs: Vec<StateId> = v_vars.iter().copied().map(StateId).collect();
        self.baumgarte_constraints
            .push((row, h_expr.id, qs, vs, alpha, beta));
        Ok(row)
    }

    /// Native constructor (used by native Rust tests).
    #[doc(hidden)]
    pub fn new(ctx: Option<ZymContext>) -> Self {
        let state = ctx
            .map(|c| Arc::clone(&c.state))
            .unwrap_or_else(global_state);
        Self::from_state(state)
    }

    fn from_state(state: Arc<CtxState>) -> Self {
        Self {
            ctx: state,
            states: Vec::new(),
            controls: Vec::new(),
            params: Vec::new(),
            param_names: HashMap::new(),
            state_names: HashMap::new(),
            linear_m: Vec::new(),
            linear_g: Vec::new(),
            linear_b: Vec::new(),
            q_nl: Vec::new(),
            f_nl: Vec::new(),
            observables: Vec::new(),
            baumgarte_constraints: Vec::new(),
            n_rows: 0,
        }
    }
}

#[wasm_bindgen]
impl ZymDaeBuilder {
    /// Constructs a DAE builder bound to `ctx` (borrowing `ctx` without consuming it)
    /// or the default context when omitted.
    #[wasm_bindgen(constructor)]
    pub fn new_js(ctx: &JsValue) -> Result<ZymDaeBuilder> {
        let state = if ctx.is_undefined() || ctx.is_null() {
            global_state()
        } else {
            borrow_context(ctx)
                .ok_or_else(|| invalid("ZymDaeBuilder(ctx) expects a ZymContext or undefined"))?
        };
        Ok(Self::from_state(state))
    }

    #[wasm_bindgen(js_name = addState)]
    pub fn add_state(&mut self, var: &JsValue, kind: Option<String>) -> Result<usize> {
        let sk = match kind.as_deref().unwrap_or("differential") {
            "differential" | "diff" => StateKind::Differential,
            "algebraic" | "alg" => StateKind::Algebraic,
            other => {
                return Err(invalid(format!(
                    "state kind must be 'differential' or 'algebraic', got {other:?}"
                )))
            }
        };
        let (name, sym) = self.coerce_symbol_js(var, "state")?;
        let idx = self.states.len();
        let reg = matches!(sk, StateKind::Differential);
        self.states.push((sym, sk, reg));
        self.state_names.insert(name, idx);
        self.n_rows = self.n_rows.max(self.states.len());
        Ok(idx)
    }

    #[wasm_bindgen(js_name = setRegularizable)]
    pub fn set_regularizable(&mut self, state: &JsValue, regularizable: bool) -> Result<()> {
        let sid = self.resolve_state_js(state)?;
        self.states[sid.0].2 = regularizable;
        Ok(())
    }

    #[wasm_bindgen(js_name = addControl)]
    pub fn add_control(&mut self, var: &JsValue) -> Result<usize> {
        let (_name, sym) = self.coerce_symbol_js(var, "control")?;
        let idx = self.controls.len();
        self.controls.push(sym);
        Ok(idx)
    }

    #[wasm_bindgen(js_name = addParam)]
    pub fn add_param(&mut self, var: &JsValue) -> Result<usize> {
        let (name, sym) = self.coerce_symbol_js(var, "param")?;
        let idx = self.params.len();
        self.params.push(sym);
        self.param_names.insert(name, idx);
        Ok(idx)
    }

    #[wasm_bindgen(js_name = timeSymbol)]
    pub fn time_symbol(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let sym = arena.symbol(zym_dae::TIME_SYMBOL_NAME);
        let id = arena.intern_sym(RegionKind::Base, sym);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    #[wasm_bindgen(js_name = addLinearM)]
    pub fn add_linear_m(&mut self, row: usize, col: &JsValue, coeff: &JsValue) -> Result<()> {
        let sid = self.resolve_state_js(col)?;
        let c = self.resolve_coeff_js(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_m.push((row, sid, c));
        Ok(())
    }

    #[wasm_bindgen(js_name = addLinearG)]
    pub fn add_linear_g(&mut self, row: usize, col: &JsValue, coeff: &JsValue) -> Result<()> {
        let sid = self.resolve_state_js(col)?;
        let c = self.resolve_coeff_js(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_g.push((row, sid, c));
        Ok(())
    }

    #[wasm_bindgen(js_name = addLinearB)]
    pub fn add_linear_b(&mut self, row: usize, coeff: &JsValue) -> Result<()> {
        let c = self.resolve_coeff_js(coeff)?;
        self.n_rows = self.n_rows.max(row + 1);
        self.linear_b.push((row, c));
        Ok(())
    }

    #[wasm_bindgen(js_name = addQNl)]
    pub fn add_q_nl(&mut self, row: usize, expr: &JsValue) -> Result<()> {
        let arena = self.ctx.read()?;
        let eid = coerce(&arena, &self.ctx, expr, "addQNl() expr")?;
        drop(arena);
        self.n_rows = self.n_rows.max(row + 1);
        self.q_nl.push((row, eid));
        Ok(())
    }

    #[wasm_bindgen(js_name = addFNl)]
    pub fn add_f_nl(&mut self, row: usize, expr: &JsValue) -> Result<()> {
        let arena = self.ctx.read()?;
        let eid = coerce(&arena, &self.ctx, expr, "addFNl() expr")?;
        drop(arena);
        self.n_rows = self.n_rows.max(row + 1);
        self.f_nl.push((row, eid));
        Ok(())
    }

    #[wasm_bindgen(js_name = addResidual)]
    pub fn add_residual(&mut self, row: usize, expr: &JsValue) -> Result<()> {
        self.add_f_nl(row, expr)
    }

    #[wasm_bindgen(js_name = addConservation)]
    pub fn add_conservation(&mut self, row: usize, expr: &JsValue) -> Result<()> {
        self.add_q_nl(row, expr)
    }

    #[wasm_bindgen(getter, js_name = nStates)]
    pub fn n_states(&self) -> usize {
        self.states.len()
    }

    #[wasm_bindgen(getter, js_name = nRows)]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    #[wasm_bindgen(getter, js_name = nControls)]
    pub fn n_controls(&self) -> usize {
        self.controls.len()
    }

    #[wasm_bindgen(getter, js_name = nParams)]
    pub fn n_params(&self) -> usize {
        self.params.len()
    }

    #[wasm_bindgen(js_name = addObservable)]
    pub fn add_observable(&mut self, expr: &JsValue) -> Result<usize> {
        let arena = self.ctx.read()?;
        let eid = coerce(&arena, &self.ctx, expr, "addObservable() expr")?;
        drop(arena);
        let idx = self.observables.len();
        self.observables.push(eid);
        Ok(idx)
    }

    #[wasm_bindgen(js_name = reduceIndexBaumgarte)]
    pub fn reduce_index_baumgarte(
        &mut self,
        h_expr: &JsValue,
        q_vars: &js_sys::Array,
        v_vars: &js_sys::Array,
        alpha: f64,
        beta: f64,
        row: Option<usize>,
    ) -> Result<usize> {
        let heid = {
            let arena = self.ctx.read()?;
            coerce(&arena, &self.ctx, h_expr, "reduceIndexBaumgarte() hExpr")?
        };
        let mut qs = Vec::with_capacity(q_vars.length() as usize);
        for v in q_vars.iter() {
            qs.push(self.resolve_state_js(&v)?);
        }
        let mut vs = Vec::with_capacity(v_vars.length() as usize);
        for v in v_vars.iter() {
            vs.push(self.resolve_state_js(&v)?);
        }
        if qs.len() != vs.len() {
            return Err(invalid("qVars and vVars must have equal length"));
        }
        let target_row = row.unwrap_or_else(|| self.next_unstamped_row());
        self.n_rows = self.n_rows.max(target_row + 1);
        self.baumgarte_constraints
            .push((target_row, heid, qs, vs, alpha, beta));
        Ok(target_row)
    }

    pub fn compile(&self) -> Result<ZymDaeModel> {
        let arena = self.ctx.read()?;
        let mut b = DaeBuilder::new(&arena);
        for &(sym, kind, reg) in &self.states {
            let sid = match kind {
                StateKind::Differential => b.add_differential_state(sym),
                StateKind::Algebraic => b.add_algebraic_state(sym),
            };
            b.set_regularizable(sid, reg);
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
        for (row, heid, qs, vs, alpha, beta) in &self.baumgarte_constraints {
            b.reduce_index_baumgarte(*row, *heid, qs, vs, *alpha, *beta);
        }
        let compiled = Arc::new(b.compile().map_err(map_dae_err)?);
        Ok(ZymDaeModel::from_compiled(compiled))
    }
}

/// Compiled Wasm Index-1 DAE model operating directly over `&[f64]` / `&mut [f64]`
/// slices (`Float64Array` in JS) with reusable internal workspace.
#[wasm_bindgen]
pub struct ZymDaeModel {
    model: Arc<DaeCompiledModel>,
    steady: SteadyPlan,
    freq: LinearizedFreqPlan,
    transient: TransientPlan,
    adjoint: DiscreteAdjointPlan,
    workspace: RefCell<DaeWorkspace>,
}

impl ZymDaeModel {
    fn from_compiled(model: Arc<DaeCompiledModel>) -> Self {
        let wk = model.new_workspace();
        Self {
            steady: SteadyPlan::new(model.clone()),
            freq: LinearizedFreqPlan::new(model.clone()),
            transient: TransientPlan::new(model.clone()),
            adjoint: DiscreteAdjointPlan::new(model.clone()),
            model,
            workspace: RefCell::new(wk),
        }
    }

    #[doc(hidden)]
    pub fn steady_solve_slice(
        &self,
        params: &[f64],
        u0: &[f64],
        out_x: &mut [f64],
        tol: Option<f64>,
    ) -> Result<bool> {
        let mut cfg = SteadyConfig::default();
        cfg.simd_mode = SimdMode::Off;
        if let Some(t) = tol {
            cfg.abs_tol = t;
            cfg.rel_tol = t;
        }
        let mut wk = self.workspace.borrow_mut();
        let r = self
            .steady
            .solve_checked_into(params, u0, out_x, &cfg, &mut wk)
            .map_err(map_dae_err)?;
        Ok(r.converged)
    }

    #[doc(hidden)]
    pub fn steady_vjp_slice(
        &self,
        params: &[f64],
        u0: &[f64],
        dloss_dx: &[f64],
        grad_p: &mut [f64],
        grad_u0: &mut [f64],
    ) -> Result<()> {
        let n = self.model.n_states();
        let cfg = SteadyConfig::default();
        let mut wk = self.workspace.borrow_mut();
        let mut x_star = vec![0.0; n];
        self.steady
            .solve_checked_into(params, u0, &mut x_star, &cfg, &mut wk)
            .map_err(map_dae_err)?;
        self.steady
            .solve_vjp_into(
                params, u0, &x_star, dloss_dx, grad_p, grad_u0, &cfg, &mut wk,
            )
            .map_err(map_dae_err)
    }

    #[doc(hidden)]
    pub fn freq_vjp_slice(
        &self,
        params: &[f64],
        u0: &[f64],
        freqs_hz: &[f64],
        dloss_interleaved: &[f64],
        grad_p: &mut [f64],
        grad_u0: &mut [f64],
    ) -> Result<()> {
        let n = self.model.n_states();
        let nu = self.model.n_controls();
        let ny = self.model.n_observables();
        let out_cols = if ny > 0 { ny } else { n };
        let k_len = freqs_hz.len();
        if dloss_interleaved.len() != k_len * out_cols * 2 {
            return Err(invalid(format!(
                "dlossInterleaved length mismatch: expected {}, got {}",
                k_len * out_cols * 2,
                dloss_interleaved.len()
            )));
        }
        let freqs_s: Vec<[f64; 2]> = freqs_hz.iter().map(|&hz| [0.0, TAU * hz]).collect();
        let mut u_in = vec![[0.0, 0.0]; k_len * nu];
        if nu > 0 {
            for k in 0..k_len {
                u_in[k * nu] = [1.0, 0.0];
            }
        }
        let loss_pairs: Vec<[f64; 2]> = dloss_interleaved
            .chunks_exact(2)
            .map(|c| [c[0], c[1]])
            .collect();
        let (dl_dx, dl_dy) = if ny > 0 {
            (None, Some(&loss_pairs[..]))
        } else {
            (Some(&loss_pairs[..]), None)
        };
        let cfg = SteadyConfig::default();
        let mut wk = self.workspace.borrow_mut();
        wk.ensure_freq_points(k_len);
        let mut x_star = vec![0.0; n];
        self.steady
            .solve_checked_into(params, u0, &mut x_star, &cfg, &mut wk)
            .map_err(map_dae_err)?;
        self.freq
            .solve_vjp_into(
                params, u0, &x_star, &freqs_s, &u_in, dl_dx, dl_dy, grad_p, grad_u0, cfg.t0,
                &mut wk,
            )
            .map_err(map_dae_err)
    }

    #[doc(hidden)]
    pub fn transient_solve_slice(
        &self,
        params: &[f64],
        x0: &[f64],
        dt: f64,
        n_steps: usize,
        out_traj: &mut [f64],
        u_seq: &[f64],
        method: TimeStepper,
        rannacher_steps: usize,
        ic: InitialCondition,
    ) -> Result<bool> {
        let nu = self.model.n_controls();
        let sched = if u_seq.is_empty() {
            ControlSchedule::Zero
        } else if u_seq.len() == nu {
            ControlSchedule::Constant(u_seq)
        } else {
            ControlSchedule::PiecewiseConstant {
                data: u_seq,
                n_controls: nu,
            }
        };
        let cfg = TransientConfig {
            method,
            rannacher_steps,
            ic,
            dt,
            n_steps,
            simd_mode: SimdMode::Off,
            ..Default::default()
        };
        let mut wk = self.workspace.borrow_mut();
        let st = self
            .transient
            .solve_fixed_step_into(params, x0, sched, &cfg, out_traj, &mut wk)
            .map_err(map_dae_err)?;
        Ok(st.converged)
    }

    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn discrete_adjoint_slice(
        &self,
        params: &[f64],
        x0: &[f64],
        dt: f64,
        n_steps: usize,
        dl_dx_traj: &[f64],
        grad_x0: &mut [f64],
        grad_p: &mut [f64],
        grad_u: &mut [f64],
        u_seq: &[f64],
        method: TimeStepper,
        rannacher_steps: usize,
        ic: InitialCondition,
        storage: AdjointStorage,
    ) -> Result<()> {
        let nu = self.model.n_controls();
        let sched = if u_seq.is_empty() {
            ControlSchedule::Zero
        } else if u_seq.len() == nu {
            ControlSchedule::Constant(u_seq)
        } else {
            ControlSchedule::PiecewiseConstant {
                data: u_seq,
                n_controls: nu,
            }
        };
        let cfg = TransientConfig {
            method,
            rannacher_steps,
            ic,
            dt,
            n_steps,
            simd_mode: SimdMode::Off,
            ..Default::default()
        };
        let mut wk = self.workspace.borrow_mut();
        self.adjoint
            .solve_adjoint_into(
                params, x0, sched, &cfg, storage, dl_dx_traj, grad_x0, grad_p, grad_u, &mut wk,
            )
            .map_err(map_dae_err)?;
        Ok(())
    }
}

#[wasm_bindgen]
impl ZymDaeModel {
    #[wasm_bindgen(getter, js_name = nStates)]
    pub fn n_states(&self) -> usize {
        self.model.n_states()
    }

    #[wasm_bindgen(getter, js_name = nControls)]
    pub fn n_controls(&self) -> usize {
        self.model.n_controls()
    }

    #[wasm_bindgen(getter, js_name = nParams)]
    pub fn n_params(&self) -> usize {
        self.model.n_params()
    }

    #[wasm_bindgen(getter, js_name = nObservables)]
    pub fn n_observables(&self) -> usize {
        self.model.n_observables()
    }

    #[wasm_bindgen(getter, js_name = templateCount)]
    pub fn template_count(&self) -> usize {
        self.model.template_count()
    }

    #[wasm_bindgen(getter, js_name = instanceCount)]
    pub fn instance_count(&self) -> usize {
        self.model.instance_count()
    }

    #[wasm_bindgen(getter, js_name = isLinearInX)]
    pub fn is_linear_in_x(&self) -> bool {
        self.model.is_linear_in_x()
    }

    #[wasm_bindgen(getter, js_name = isLtiJacobian)]
    pub fn is_lti_jacobian(&self) -> bool {
        self.model.is_lti_jacobian()
    }

    #[wasm_bindgen(getter, js_name = compileTimeSecs)]
    pub fn compile_time_secs(&self) -> f64 {
        self.model.compile_time_secs()
    }

    /// Steady-state solve writing into caller-provided `outX` (`Float64Array` of `nStates`).
    /// Returns `true` if converged.
    #[wasm_bindgen(js_name = steadySolve)]
    pub fn steady_solve(
        &self,
        params: &[f64],
        out_x: &mut [f64],
        u0: Option<Vec<f64>>,
        tol: Option<f64>,
    ) -> Result<bool> {
        let nu = self.model.n_controls();
        let u_vec = u0.unwrap_or_else(|| vec![0.0; nu]);
        self.steady_solve_slice(params, &u_vec, out_x, tol)
    }

    /// Steady-state VJP writing parameter gradients into `gradPOut`.
    #[wasm_bindgen(js_name = steadyVjp)]
    pub fn steady_vjp(
        &self,
        params: &[f64],
        dloss_dx: &[f64],
        grad_p_out: &mut [f64],
        u0: Option<Vec<f64>>,
        grad_u0_out: Option<js_sys::Float64Array>,
    ) -> Result<()> {
        let nu = self.model.n_controls();
        let u_vec = u0.unwrap_or_else(|| vec![0.0; nu]);
        let mut gu_scratch = vec![0.0; nu];
        if let Some(ref arr) = grad_u0_out {
            if arr.length() as usize != nu {
                return Err(invalid(format!(
                    "gradU0Out length mismatch: expected {nu}, got {}",
                    arr.length()
                )));
            }
        }
        self.steady_vjp_slice(params, &u_vec, dloss_dx, grad_p_out, &mut gu_scratch)?;
        if let Some(arr) = grad_u0_out {
            arr.copy_from(&gu_scratch);
        }
        Ok(())
    }

    /// Frequency sweep writing interleaved `[re, im, ...]` pairs into `outInterleaved`.
    #[wasm_bindgen(js_name = freqSweep)]
    pub fn freq_sweep(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        out_interleaved: &mut [f64],
        u0: Option<Vec<f64>>,
    ) -> Result<()> {
        let n = self.model.n_states();
        let nu = self.model.n_controls();
        let ny = self.model.n_observables();
        let out_cols = if ny > 0 { ny } else { n };
        let k_len = freqs_hz.len();
        if out_interleaved.len() != k_len * out_cols * 2 {
            return Err(invalid(format!(
                "outInterleaved length mismatch: expected {}, got {}",
                k_len * out_cols * 2,
                out_interleaved.len()
            )));
        }
        let u_vec = u0.unwrap_or_else(|| vec![0.0; nu]);
        let freqs_s: Vec<[f64; 2]> = freqs_hz.iter().map(|&hz| [0.0, TAU * hz]).collect();
        let mut u_in = vec![[0.0, 0.0]; k_len * nu];
        if nu > 0 {
            for k in 0..k_len {
                u_in[k * nu] = [1.0, 0.0];
            }
        }
        let cfg = SteadyConfig::default();
        let mut wk = self.workspace.borrow_mut();
        wk.ensure_freq_points(k_len);
        let mut x_star = vec![0.0; n];
        self.steady
            .solve_checked_into(params, &u_vec, &mut x_star, &cfg, &mut wk)
            .map_err(map_dae_err)?;
        let mut x_pairs = vec![[0.0, 0.0]; k_len * n];
        let mut y_pairs = vec![[0.0, 0.0]; k_len * ny];
        self.freq
            .sweep_into(
                params,
                &u_vec,
                &x_star,
                &freqs_s,
                &u_in,
                &mut x_pairs,
                &mut y_pairs,
                cfg.t0,
                &mut wk,
            )
            .map_err(map_dae_err)?;
        let src = if ny > 0 { &y_pairs[..] } else { &x_pairs[..] };
        for (i, &[re, im]) in src.iter().enumerate() {
            out_interleaved[2 * i] = re;
            out_interleaved[2 * i + 1] = im;
        }
        Ok(())
    }

    /// Frequency-domain adjoint VJP writing parameter gradients into `gradPOut`.
    #[wasm_bindgen(js_name = freqVjp)]
    pub fn freq_vjp(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        dloss_interleaved: &[f64],
        grad_p_out: &mut [f64],
        u0: Option<Vec<f64>>,
        grad_u0_out: Option<js_sys::Float64Array>,
    ) -> Result<()> {
        let nu = self.model.n_controls();
        let u_vec = u0.unwrap_or_else(|| vec![0.0; nu]);
        let mut gu_scratch = vec![0.0; nu];
        if let Some(ref arr) = grad_u0_out {
            if arr.length() as usize != nu {
                return Err(invalid(format!(
                    "gradU0Out length mismatch: expected {nu}, got {}",
                    arr.length()
                )));
            }
        }
        self.freq_vjp_slice(
            params,
            &u_vec,
            freqs_hz,
            dloss_interleaved,
            grad_p_out,
            &mut gu_scratch,
        )?;
        if let Some(arr) = grad_u0_out {
            arr.copy_from(&gu_scratch);
        }
        Ok(())
    }

    /// Fixed-step transient solve writing `(nSteps + 1) * nStates` trajectory into `outTraj`.
    #[wasm_bindgen(js_name = transientSolve)]
    #[allow(clippy::too_many_arguments)]
    pub fn transient_solve(
        &self,
        params: &[f64],
        x0: &[f64],
        dt: f64,
        n_steps: usize,
        out_traj: &mut [f64],
        u_seq: Option<Vec<f64>>,
        method: Option<String>,
        rannacher_steps: Option<usize>,
        init_mode: Option<String>,
    ) -> Result<bool> {
        let m = parse_stepper(method)?;
        let ic = parse_init_mode(init_mode)?;
        let u_vec = u_seq.unwrap_or_default();
        self.transient_solve_slice(
            params,
            x0,
            dt,
            n_steps,
            out_traj,
            &u_vec,
            m,
            rannacher_steps.unwrap_or(0),
            ic,
        )
    }

    /// Discrete reverse adjoint writing `gradX0Out` and `gradPOut` (and optional `gradUOut`).
    #[wasm_bindgen(js_name = discreteAdjoint)]
    #[allow(clippy::too_many_arguments)]
    pub fn discrete_adjoint(
        &self,
        params: &[f64],
        x0: &[f64],
        dt: f64,
        n_steps: usize,
        dl_dx_traj: &[f64],
        grad_x0_out: &mut [f64],
        grad_p_out: &mut [f64],
        u_seq: Option<Vec<f64>>,
        grad_u_out: Option<js_sys::Float64Array>,
        method: Option<String>,
        rannacher_steps: Option<usize>,
        init_mode: Option<String>,
        storage: Option<String>,
    ) -> Result<()> {
        let m = parse_stepper(method)?;
        let ic = parse_init_mode(init_mode)?;
        let st = parse_storage(storage)?;
        let u_vec = u_seq.unwrap_or_default();
        let nu = self.model.n_controls();
        let mut gu_scratch = vec![0.0; (n_steps + 1) * nu];
        if let Some(ref arr) = grad_u_out {
            let gl = arr.length() as usize;
            if gl != nu && gl != n_steps * nu && gl != (n_steps + 1) * nu {
                return Err(invalid(format!(
                    "gradUOut length mismatch: expected {nu}, {}, or {}, got {gl}",
                    n_steps * nu,
                    (n_steps + 1) * nu
                )));
            }
        }
        self.discrete_adjoint_slice(
            params,
            x0,
            dt,
            n_steps,
            dl_dx_traj,
            grad_x0_out,
            grad_p_out,
            &mut gu_scratch,
            &u_vec,
            m,
            rannacher_steps.unwrap_or(0),
            ic,
            st,
        )?;
        if let Some(arr) = grad_u_out {
            let gl = arr.length() as usize;
            arr.copy_from(&gu_scratch[..gl]);
        }
        Ok(())
    }
}
