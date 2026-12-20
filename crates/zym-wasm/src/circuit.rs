//! WebAssembly bindings for the direct sparse circuit engine.

use std::sync::Arc;

use wasm_bindgen::prelude::*;
use zym_circuit::{
    AcPlanConfig, AutoStartup, AutonomousHbConfig, AutonomousHbPlan, AutonomousPnoiseConfig,
    AutonomousPnoisePlan, BodeLossKind, CoupledDcAcAdjointPlan, DcSolveConfig, ElemValue,
    HarmonicBalancePlan, HbBatchResult, HbConfig, HbLinearSolver, HbPacConfig, HbPacPlan,
    HbPnoiseConfig, HbPnoisePlan, Imd3Report, Netlist, NodeId, NoiseConfig, NoisePlan,
    NonlinearDcPlan, NonlinearNetlist, ResistorStamp, ShootingBatchResult, ShootingLinearSolver,
    ShootingPowerMetrics, ShootingPssConfig, ShootingPssPlan, ShootingPssResult, SimdMode,
    SparseAcPlan, SymbolicSolveConfig, TwoToneBatchResult, TwoToneHbConfig, TwoToneHbPlan,
    TwoToneSource, TwoToneTruncation,
};
use zym_core::{ExprId, RegionKind, SymbolId};

use crate::context::{CtxState, ZymContext};
use crate::error::{invalid, Result};
use crate::expr::{borrow, coerce, expr_symbol, ZymExpr};

fn elem_value(ctx: &Arc<CtxState>, value: &JsValue, what: &str) -> Result<ElemValue> {
    if let Some(expr) = borrow(value) {
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(invalid(format!("{what} must belong to this ZymContext")));
        }
        return Ok(ElemValue::Expr(expr.id));
    }
    if let Some(v) = value.as_f64() {
        if !v.is_finite() {
            return Err(invalid(format!("{what} must be finite")));
        }
        if v.fract() == 0.0 && v.abs() < 9.0e15 {
            return Ok(ElemValue::Rational(v as i64, 1));
        }
        return Ok(ElemValue::Numeric(v));
    }
    Err(invalid(format!("{what} must be a number or ZymExpr")))
}

fn freq_symbol(expr: &ZymExpr) -> Result<SymbolId> {
    let arena = expr.ctx.read()?;
    expr_symbol(&arena, expr.id).map_err(|_| invalid("freq must be a single symbol"))
}

pub(crate) fn f64_array(values: &[f64]) -> js_sys::Float64Array {
    js_sys::Float64Array::from(values)
}

fn complex_pair(result: &[zym_jit::interp::Complex64], py: ()) -> js_sys::Array {
    let _ = py;
    let re: Vec<f64> = result.iter().map(|v| v[0]).collect();
    let im: Vec<f64> = result.iter().map(|v| v[1]).collect();
    let out = js_sys::Array::new();
    out.push(&f64_array(&re));
    out.push(&f64_array(&im));
    out
}

pub(crate) fn read_f64_array(values: &js_sys::Float64Array) -> Vec<f64> {
    values.to_vec()
}

/// A compact integer-node netlist builder.
#[wasm_bindgen]
pub struct ZymNetlist {
    ctx: Arc<CtxState>,
    net: Netlist,
}

impl ZymNetlist {
    fn ctx_value(&self, value: &JsValue, what: &str) -> Result<ElemValue> {
        elem_value(&self.ctx, value, what)
    }
}

#[wasm_bindgen]
impl ZymNetlist {
    /// `new ZymNetlist(ctx)`.
    #[wasm_bindgen(constructor)]
    pub fn new(ctx: &ZymContext) -> ZymNetlist {
        Self {
            ctx: Arc::clone(&ctx.state),
            net: Netlist::new(),
        }
    }

    /// Interns a named node (`"0"` / `"gnd"` is the ground).
    pub fn node(&mut self, name: &str) -> u32 {
        self.net.node(name).0
    }

    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(&mut self) -> u32 {
        self.net.add_node().0
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> u32 {
        self.net.nodes()
    }

    #[wasm_bindgen(getter, js_name = numBranches)]
    pub fn num_branches(&self) -> u32 {
        self.net.branches()
    }

    #[wasm_bindgen(getter, js_name = numUnknowns)]
    pub fn num_unknowns(&self) -> usize {
        self.net.unknowns()
    }

    #[wasm_bindgen(getter, js_name = numElements)]
    pub fn num_elements(&self) -> usize {
        self.net.elements().len()
    }

    #[wasm_bindgen(js_name = addResistor)]
    pub fn add_resistor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "resistor")?;
        Ok(self.net.add_resistor(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = addConductance)]
    pub fn add_conductance(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "conductance")?;
        Ok(self.net.add_conductance(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = addCapacitor)]
    pub fn add_capacitor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "capacitor")?;
        Ok(self.net.add_capacitor(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = addInductor)]
    pub fn add_inductor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "inductor")?;
        Ok(self.net.add_inductor(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = addMutualInductance)]
    pub fn add_mutual_inductance(
        &mut self,
        ind_a: usize,
        ind_b: usize,
        coupling: JsValue,
    ) -> Result<usize> {
        let coupling = self.ctx_value(&coupling, "mutual coupling")?;
        self.net
            .add_mutual_inductance(ind_a, ind_b, coupling)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addVccs)]
    pub fn add_vccs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: JsValue,
    ) -> Result<usize> {
        let val = self.ctx_value(&val, "VCCS gain")?;
        Ok(self.net.add_vccs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            val,
        ))
    }

    #[wasm_bindgen(js_name = addVcvs)]
    pub fn add_vcvs(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        val: JsValue,
    ) -> Result<usize> {
        let val = self.ctx_value(&val, "VCVS gain")?;
        Ok(self.net.add_vcvs(
            NodeId(out_p),
            NodeId(out_n),
            NodeId(ctrl_p),
            NodeId(ctrl_n),
            val,
        ))
    }

    #[wasm_bindgen(js_name = addCcvs)]
    pub fn add_ccvs(
        &mut self,
        out_p: u32,
        out_n: u32,
        sense_element: usize,
        val: JsValue,
    ) -> Result<usize> {
        let val = self.ctx_value(&val, "CCVS transresistance")?;
        self.net
            .add_ccvs(NodeId(out_p), NodeId(out_n), sense_element, val)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addCccs)]
    pub fn add_cccs(
        &mut self,
        out_p: u32,
        out_n: u32,
        sense_element: usize,
        val: JsValue,
    ) -> Result<usize> {
        let val = self.ctx_value(&val, "CCCS gain")?;
        self.net
            .add_cccs(NodeId(out_p), NodeId(out_n), sense_element, val)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addOpamp)]
    pub fn add_opamp(&mut self, in_p: u32, in_n: u32, out: u32) -> usize {
        self.net.add_opamp(NodeId(in_p), NodeId(in_n), NodeId(out))
    }

    #[wasm_bindgen(js_name = addVsrc)]
    pub fn add_vsrc(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "voltage source")?;
        Ok(self.net.add_vsrc(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = addIsrc)]
    pub fn add_isrc(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let val = self.ctx_value(&val, "current source")?;
        Ok(self.net.add_isrc(NodeId(p), NodeId(n), val))
    }

    #[wasm_bindgen(js_name = applyValues)]
    pub fn apply_values(&mut self, values: &js_sys::Float64Array) -> Result<()> {
        self.net
            .apply_values(&values.to_vec())
            .map_err(|e| invalid(e.to_string()))
    }

    /// Strict symbolic solve; returns every MNA unknown as a `ZymExpr` array.
    ///
    /// `resistorMode` is `"conductance"` (default) or `"branch"`, matching the
    /// Rust `ResistorStamp` and the Python `Netlist.solve_symbolic`.
    #[wasm_bindgen(js_name = solveSymbolic)]
    pub fn solve_symbolic(
        &self,
        freq: &ZymExpr,
        resistor_mode: Option<String>,
    ) -> Result<js_sys::Array> {
        if !Arc::ptr_eq(&freq.ctx, &self.ctx) {
            return Err(invalid("freq must belong to this ZymContext"));
        }
        let freq = freq_symbol(freq)?;
        let resistor = match resistor_mode.as_deref().unwrap_or("conductance") {
            "conductance" => ResistorStamp::Conductance,
            "branch" => ResistorStamp::Branch,
            other => {
                return Err(invalid(format!(
                    "resistorMode must be 'conductance' or 'branch', got {other}"
                )))
            }
        };
        let solution = {
            let arena = self.ctx.read()?;
            zym_circuit::solve_symbolic(&arena, &self.net, freq, SymbolicSolveConfig { resistor })
                .map_err(|e| invalid(e.to_string()))?
        };
        let out = js_sys::Array::new();
        for id in solution {
            out.push(&ZymExpr::new(Arc::clone(&self.ctx), id).into());
        }
        Ok(out)
    }

    /// Guarded transfer `{ expr, nonDegeneracy }` or `null`.
    #[wasm_bindgen(js_name = solveSymbolicGuarded)]
    pub fn solve_symbolic_guarded(
        &self,
        out_p: u32,
        out_n: u32,
        freq: &ZymExpr,
        excitation: Option<ZymExpr>,
    ) -> Result<JsValue> {
        if !Arc::ptr_eq(&freq.ctx, &self.ctx) {
            return Err(invalid("freq must belong to this ZymContext"));
        }
        let freq = freq_symbol(freq)?;
        let excitation = match excitation {
            Some(expr) => {
                if !Arc::ptr_eq(&expr.ctx, &self.ctx) {
                    return Err(invalid("excitation must belong to this ZymContext"));
                }
                expr.id
            }
            None => ExprId::ONE,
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
                SymbolicSolveConfig::default(),
            )
            .map_err(|e| invalid(e.to_string()))?
        };
        let obj = js_sys::Object::new();
        let expr = ZymExpr::new(Arc::clone(&self.ctx), transfer.expr);
        js_sys::Reflect::set(&obj, &JsValue::from_str("expr"), &expr.into())
            .map_err(|_| invalid("cannot build guarded result"))?;
        let guards = js_sys::Array::new();
        for id in transfer.non_degeneracy {
            guards.push(&ZymExpr::new(Arc::clone(&self.ctx), id).into());
        }
        js_sys::Reflect::set(&obj, &JsValue::from_str("nonDegeneracy"), &guards)
            .map_err(|_| invalid("cannot build guarded result"))?;
        Ok(obj.into())
    }

    /// Exact semi-symbolic `(numer, denom, report)` transfer function with `BigInt[]` coefficients.
    #[wasm_bindgen(js_name = solveSemiSymbolic)]
    pub fn solve_semi_symbolic(&self, out_p: u32, out_n: u32) -> Result<JsValue> {
        let transfer = {
            let arena = self.ctx.read()?;
            zym_circuit::solve_semi_symbolic(&arena, &self.net, NodeId(out_p), NodeId(out_n))
                .map_err(|e| invalid(e.to_string()))?
        };
        let numer = js_sys::Array::new();
        for v in &transfer.numer {
            numer.push(&crate::matrix::integer_to_bigint(v)?.into());
        }
        let denom = js_sys::Array::new();
        for v in &transfer.denom {
            denom.push(&crate::matrix::integer_to_bigint(v)?.into());
        }
        let report = js_sys::Object::new();
        let set_num = |k: &str, v: f64| {
            js_sys::Reflect::set(&report, &JsValue::from_str(k), &JsValue::from_f64(v))
                .map_err(|_| invalid("cannot build solveSemiSymbolic report"))
        };
        set_num("primesUsed", transfer.report.primes_used as f64)?;
        set_num("fftLen", transfer.report.fft_len as f64)?;
        set_num("planSlots", transfer.report.plan_slots as f64)?;
        set_num("fillMarkowitz", transfer.report.fill_markowitz as f64)?;
        set_num("primesRetried", transfer.report.primes_retried as f64)?;
        set_num("frequencyShift", transfer.report.frequency_shift as f64)?;

        let out = js_sys::Object::new();
        js_sys::Reflect::set(&out, &JsValue::from_str("numer"), &numer)
            .map_err(|_| invalid("cannot build solveSemiSymbolic result"))?;
        js_sys::Reflect::set(&out, &JsValue::from_str("denom"), &denom)
            .map_err(|_| invalid("cannot build solveSemiSymbolic result"))?;
        js_sys::Reflect::set(&out, &JsValue::from_str("report"), &report)
            .map_err(|_| invalid("cannot build solveSemiSymbolic result"))?;
        Ok(out.into())
    }

    /// Compiles the sparse complex AC topology plan.
    #[wasm_bindgen(js_name = compileAcPlan)]
    pub fn compile_ac_plan(
        &self,
        out_p: u32,
        out_n: u32,
        excitation: Option<usize>,
        gmin: Option<f64>,
    ) -> Result<ZymSparseAcPlan> {
        let plan = SparseAcPlan::compile(
            &self.net,
            AcPlanConfig {
                out_p: NodeId(out_p),
                out_n: NodeId(out_n),
                excitation,
                gmin: gmin.unwrap_or(0.0),
            },
        )
        .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymSparseAcPlan { plan })
    }
}

/// A compiled sparse complex AC plan.
#[wasm_bindgen]
pub struct ZymSparseAcPlan {
    plan: SparseAcPlan,
}

#[wasm_bindgen]
impl ZymSparseAcPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter)]
    pub fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[wasm_bindgen(getter)]
    pub fn fill(&self) -> usize {
        self.plan.fill()
    }

    #[wasm_bindgen(getter, js_name = valueCount)]
    pub fn value_count(&self) -> usize {
        self.plan.value_count()
    }

    /// Evaluates one complex frequency `s = j * omega`, returning `[re, im]`.
    #[wasm_bindgen(js_name = solveOmega)]
    pub fn solve_omega(&self, omega: f64) -> Result<Vec<f64>> {
        let value = self
            .plan
            .solve_omega(omega)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(vec![value[0], value[1]])
    }

    /// `sweep(omegas)` → `[re: Float64Array, im: Float64Array]`.
    pub fn sweep(&self, omegas: &js_sys::Float64Array) -> Result<js_sys::Array> {
        let values = self
            .plan
            .sweep(&read_f64_array(omegas))
            .map_err(|e| invalid(e.to_string()))?;
        Ok(complex_pair(&values, ()))
    }

    /// Zero-copy SoA sweep into caller-owned arrays.
    #[wasm_bindgen(js_name = sweepInto)]
    pub fn sweep_into(
        &self,
        omegas: &js_sys::Float64Array,
        out_re: &js_sys::Float64Array,
        out_im: &js_sys::Float64Array,
    ) -> Result<()> {
        let omegas = read_f64_array(omegas);
        let mut re = out_re.to_vec();
        let mut im = out_im.to_vec();
        self.plan
            .sweep_into(&omegas, &mut re, &mut im)
            .map_err(|e| invalid(e.to_string()))?;
        out_re.copy_from(&re);
        out_im.copy_from(&im);
        Ok(())
    }

    /// `sweepCorners(corners, nCorners, omegas)` → `[re, im]` (corner-major).
    #[wasm_bindgen(js_name = sweepCorners)]
    pub fn sweep_corners(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        omegas: &js_sys::Float64Array,
    ) -> Result<js_sys::Array> {
        let values = self
            .plan
            .sweep_corners(&corners.to_vec(), n_corners, &omegas.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(complex_pair(&values, ()))
    }

    /// Primal + exact adjoint sensitivities.
    ///
    /// `elemIndices` is a `Float64Array` of element indices; an empty array
    /// selects every element. Returns `[outRe, outIm, sensRe, sensIm]` in
    /// element-major order (`sens[k * nFreq + i]`).
    #[wasm_bindgen(js_name = sweepSensitivities)]
    pub fn sweep_sensitivities(
        &self,
        omegas: &js_sys::Float64Array,
        elem_indices: &js_sys::Float64Array,
    ) -> Result<js_sys::Array> {
        let omegas = read_f64_array(omegas);
        let indices: Vec<usize> = elem_indices.to_vec().iter().map(|&v| v as usize).collect();
        let sweep = self
            .plan
            .sweep_sensitivities(&omegas, &indices)
            .map_err(|e| invalid(e.to_string()))?;
        let re: Vec<f64> = sweep.values.iter().map(|v| v[0]).collect();
        let im: Vec<f64> = sweep.values.iter().map(|v| v[1]).collect();
        let sre: Vec<f64> = sweep.sens.iter().map(|v| v[0]).collect();
        let sim: Vec<f64> = sweep.sens.iter().map(|v| v[1]).collect();
        let out = js_sys::Array::new();
        out.push(&f64_array(&re));
        out.push(&f64_array(&im));
        out.push(&f64_array(&sre));
        out.push(&f64_array(&sim));
        Ok(out)
    }
}

/// Kept for the `coerce` used by future builder overloads.
#[allow(dead_code)]
fn _coerce(ctx: &Arc<CtxState>, arena: &zym_core::Arena, v: &JsValue) -> Result<ExprId> {
    coerce(arena, ctx, v, "value")
}

// ======================================================================
// SAG + asymptotic dominant-term truncation
// ======================================================================

fn read_float_rows(value: &JsValue, what: &str) -> Result<Vec<Vec<f64>>> {
    if value.is_undefined() || value.is_null() {
        return Ok(Vec::new());
    }
    let rows = value
        .dyn_ref::<js_sys::Array>()
        .ok_or_else(|| invalid(format!("{what} must be an array of number arrays")))?;
    let mut out = Vec::with_capacity(rows.length() as usize);
    for row in rows.iter() {
        if let Some(typed) = row.dyn_ref::<js_sys::Float64Array>() {
            out.push(typed.to_vec());
            continue;
        }
        if let Some(list) = row.dyn_ref::<js_sys::Array>() {
            let mut values = Vec::with_capacity(list.length() as usize);
            for item in list.iter() {
                values.push(
                    item.as_f64()
                        .ok_or_else(|| invalid(format!("{what} values must be numbers")))?,
                );
            }
            out.push(values);
            continue;
        }
        return Err(invalid(format!("{what} rows must be number arrays")));
    }
    Ok(out)
}

fn symbol_list(ctx: &Arc<CtxState>, items: &js_sys::Array, what: &str) -> Result<Vec<SymbolId>> {
    let arena = ctx.read()?;
    let mut out = Vec::with_capacity(items.length() as usize);
    for item in items.iter() {
        let expr = borrow(&item).ok_or_else(|| invalid(format!("{what} must contain ZymExpr")))?;
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(invalid(format!("{what} must belong to this ZymContext")));
        }
        out.push(
            expr_symbol(&arena, expr.id)
                .map_err(|_| invalid(format!("{what} must contain single symbols")))?,
        );
    }
    Ok(out)
}

fn set_report(obj: &js_sys::Object, report: &zym_circuit::SagReport) -> Result<()> {
    let set = |key: &str, value: f64| {
        js_sys::Reflect::set(obj, &JsValue::from_str(key), &value.into())
            .map_err(|_| invalid("cannot build SAG report"))
    };
    set("originalTerms", report.original_terms as f64)?;
    set("keptTerms", report.kept_terms as f64)?;
    set("droppedTerms", report.dropped_terms as f64)?;
    set("originalOps", report.original_ops as f64)?;
    set("simplifiedOps", report.simplified_ops as f64)?;
    set("maxMagErrDb", report.max_mag_err_db)?;
    set("maxPhaseErrDeg", report.max_phase_err_deg)?;
    set("worstOmega", report.worst_omega)?;
    set("verifiedCorners", report.verified_corners as f64)?;
    set("dropTrials", report.drop_trials as f64)?;
    set("pruneUs", report.prune_us)?;
    Ok(())
}

#[wasm_bindgen]
impl ZymContext {
    /// Error-bounded simplification after generation.
    ///
    /// Returns `{ expr, report }`; `extraCorners` is optional.
    #[wasm_bindgen(js_name = sagSimplify)]
    pub fn sag_simplify(
        &self,
        expr: &ZymExpr,
        freq_var: &ZymExpr,
        params: &js_sys::Array,
        nominal: &js_sys::Float64Array,
        omegas: &js_sys::Float64Array,
        max_mag_err_db: Option<f64>,
        max_phase_err_deg: Option<f64>,
        extra_corners: JsValue,
        fold_parallel: Option<bool>,
        cancel_common: Option<bool>,
    ) -> Result<JsValue> {
        if !Arc::ptr_eq(&expr.ctx, &self.state) || !Arc::ptr_eq(&freq_var.ctx, &self.state) {
            return Err(invalid(
                "sagSimplify expressions must belong to this ZymContext",
            ));
        }
        let freq = {
            let arena = self.state.read()?;
            expr_symbol(&arena, freq_var.id)
                .map_err(|_| invalid("freqVar must be a single symbol"))?
        };
        let params = symbol_list(&self.state, params, "params")?;
        let cfg = zym_circuit::SagConfig {
            max_mag_err_db: max_mag_err_db.unwrap_or(0.5),
            max_phase_err_deg: max_phase_err_deg.unwrap_or(2.0),
            omegas: omegas.to_vec(),
            extra_corners: read_float_rows(&extra_corners, "extraCorners")?,
            fold_parallel: fold_parallel.unwrap_or(true),
            cancel_common: cancel_common.unwrap_or(true),
            ..zym_circuit::SagConfig::default()
        };
        let result = {
            let arena = self.state.read()?;
            zym_circuit::sag_simplify(&arena, expr.id, freq, &params, &nominal.to_vec(), &cfg)
                .map_err(|e| invalid(e.to_string()))?
        };
        let obj = js_sys::Object::new();
        let out = ZymExpr::new(Arc::clone(&self.state), result.expr);
        js_sys::Reflect::set(&obj, &JsValue::from_str("expr"), &out.into())
            .map_err(|_| invalid("cannot build SAG result"))?;
        let report = js_sys::Object::new();
        set_report(&report, &result.report)?;
        js_sys::Reflect::set(&obj, &JsValue::from_str("report"), &report)
            .map_err(|_| invalid("cannot build SAG result"))?;
        Ok(obj.into())
    }

    /// Exact leading-order (or `orderKeep`-corrected) asymptotic truncation.
    ///
    /// `weights` is an array of `[symbol, integer]` pairs.
    #[wasm_bindgen(js_name = asymptoticDominant)]
    pub fn asymptotic_dominant(
        &self,
        expr: &ZymExpr,
        weights: &js_sys::Array,
        order_keep: Option<u32>,
        fold_parallel: Option<bool>,
    ) -> Result<ZymExpr> {
        if !Arc::ptr_eq(&expr.ctx, &self.state) {
            return Err(invalid(
                "asymptoticDominant expression must belong to this ZymContext",
            ));
        }
        let mut pairs: Vec<(SymbolId, i32)> = Vec::with_capacity(weights.length() as usize);
        {
            let arena = self.state.read()?;
            for item in weights.iter() {
                let pair = item
                    .dyn_ref::<js_sys::Array>()
                    .ok_or_else(|| invalid("weights must be [symbol, integer] pairs"))?;
                if pair.length() != 2 {
                    return Err(invalid("weights must be [symbol, integer] pairs"));
                }
                let sym = borrow(&pair.get(0))
                    .ok_or_else(|| invalid("weights must contain ZymExpr symbols"))?;
                if !Arc::ptr_eq(&sym.ctx, &self.state) {
                    return Err(invalid("weights must belong to this ZymContext"));
                }
                let sym = expr_symbol(&arena, sym.id)
                    .map_err(|_| invalid("weights must contain single symbols"))?;
                let raw = pair
                    .get(1)
                    .as_f64()
                    .ok_or_else(|| invalid("asymptotic weights must be integers"))?;
                if !raw.is_finite() || raw.fract() != 0.0 {
                    return Err(invalid("asymptotic weights must be integers"));
                }
                let value = i32::try_from(raw as i64)
                    .map_err(|_| invalid("asymptotic weight out of range"))?;
                pairs.push((sym, value));
            }
        }
        let out = {
            let arena = self.state.read()?;
            zym_circuit::asymptotic_dominant(
                &arena,
                expr.id,
                &pairs,
                order_keep.unwrap_or(0),
                fold_parallel.unwrap_or(true),
            )
            .map_err(|e| invalid(e.to_string()))?
        };
        Ok(ZymExpr::new(Arc::clone(&self.state), out))
    }
}

// ----------------------------------------------------------------------
// Compiled nonlinear DC / PVT engine
// ----------------------------------------------------------------------

/// MNA unknown indices of a `Uint32Array` probe list.
fn read_probe_nodes(probes: &js_sys::Uint32Array) -> Vec<usize> {
    probes.to_vec().into_iter().map(|p| p as usize).collect()
}

fn dc_mode(name: &str) -> Result<SimdMode> {
    match name {
        "auto" => Ok(SimdMode::Auto),
        "off" | "scalar" => Ok(SimdMode::Off),
        "avx2" => Ok(SimdMode::Avx2),
        "avx512" | "avx-512" => Ok(SimdMode::Avx512),
        other => Err(invalid(format!(
            "dc mode must be 'auto', 'off', 'avx2' or 'avx512', got {other}"
        ))),
    }
}

/// A symbolic nonlinear DC netlist builder.
#[wasm_bindgen]
pub struct ZymNonlinearNetlist {
    pub(crate) ctx: Arc<CtxState>,
    pub(crate) net: NonlinearNetlist,
}

impl ZymNonlinearNetlist {
    pub fn net_native(&self) -> &NonlinearNetlist {
        &self.net
    }

    pub fn net_mut_native(&mut self) -> &mut NonlinearNetlist {
        &mut self.net
    }
}

impl ZymNonlinearNetlist {
    fn value(&mut self, value: &JsValue, what: &str) -> Result<ElemValue> {
        if let Some(name) = value.as_string() {
            let sym = self.net.param(&name);
            return Ok(ElemValue::Sym(sym));
        }
        if let Some(expr) = borrow(value) {
            let src = expr.ctx.read()?;
            if let Ok(symbol) = expr_symbol(&src, expr.id) {
                let name = src.symbols.name(symbol).to_string();
                drop(src);
                let sym = self.net.param(&name);
                return Ok(ElemValue::Sym(sym));
            }
            let id = self
                .net
                .arena()
                .copy_expr_from(&src, expr.id, RegionKind::Base)
                .ok_or_else(|| invalid("expression could not be copied into the DC netlist"))?;
            return Ok(ElemValue::Expr(id));
        }
        match elem_value(&self.ctx, value, what)? {
            ElemValue::Expr(id) => {
                let src = self.ctx.read()?;
                if let Ok(symbol) = expr_symbol(&src, id) {
                    let name = src.symbols.name(symbol).to_string();
                    drop(src);
                    let sym = self.net.param(&name);
                    return Ok(ElemValue::Sym(sym));
                }
                let copied = self
                    .net
                    .arena()
                    .copy_expr_from(&src, id, RegionKind::Base)
                    .ok_or_else(|| invalid("expression could not be copied into the DC netlist"))?;
                Ok(ElemValue::Expr(copied))
            }
            other => Ok(other),
        }
    }

    fn expr(&self, value: &JsValue, what: &str) -> Result<ExprId> {
        let expr = borrow(value).ok_or_else(|| invalid(format!("{what} must be a ZymExpr")))?;
        let src = expr.ctx.read()?;
        self.net
            .arena()
            .copy_expr_from(&src, expr.id, RegionKind::Base)
            .ok_or_else(|| invalid(format!("{what} could not be copied into the DC netlist")))
    }

    /// Resolves a JS value into one expression inside the netlist arena: a
    /// string names a per-corner parameter, a `ZymExpr` is copied in, and
    /// numbers become constants.
    fn expr_arg(&mut self, value: &JsValue, what: &str) -> Result<ExprId> {
        if let Some(name) = value.as_string() {
            let sym = self.net.param(&name);
            return Ok(self.net.arena().intern_sym(RegionKind::Base, sym));
        }
        if borrow(value).is_some() {
            return self.expr(value, what);
        }
        match elem_value(&self.ctx, value, what)? {
            ElemValue::Numeric(v) => Ok(self.net.arena().intern_ext(
                RegionKind::Base,
                zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, v.to_bits()),
                &[],
            )),
            ElemValue::Rational(n, d) => Ok(self.net.arena().rat(RegionKind::Base, n, d)),
            ElemValue::Sym(sym) => Ok(self.net.arena().intern_sym(RegionKind::Base, sym)),
            ElemValue::Expr(id) => {
                let src = self.ctx.read()?;
                // A bare symbol keeps the netlist parameter of the same name.
                if let Ok(symbol) = expr_symbol(&src, id) {
                    let name = src.symbols.name(symbol).to_string();
                    drop(src);
                    let sym = self.net.param(&name);
                    return Ok(self.net.arena().intern_sym(RegionKind::Base, sym));
                }
                self.net
                    .arena()
                    .copy_expr_from(&src, id, RegionKind::Base)
                    .ok_or_else(|| {
                        invalid(format!("{what} could not be copied into the DC netlist"))
                    })
            }
        }
    }
}

#[wasm_bindgen]
impl ZymNonlinearNetlist {
    #[wasm_bindgen(constructor)]
    pub fn new(ctx: &ZymContext) -> ZymNonlinearNetlist {
        Self {
            ctx: Arc::clone(&ctx.state),
            net: NonlinearNetlist::new(),
        }
    }

    pub fn node(&mut self, name: &str) -> u32 {
        self.net.node(name).0
    }

    #[wasm_bindgen(js_name = addNode)]
    pub fn add_node(&mut self) -> u32 {
        self.net.add_node().0
    }

    /// Registers a per-corner parameter; the returned string is accepted as an
    /// element / device value.
    #[wasm_bindgen(js_name = addParam)]
    pub fn add_param(&mut self, name: &str) -> String {
        self.net.param(name);
        name.to_string()
    }

    /// Interned symbol name a user expression must use for port `j`.
    #[wasm_bindgen(js_name = portSymbolName)]
    pub fn port_symbol_name(j: usize) -> String {
        NonlinearNetlist::port_symbol_name(j)
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> u32 {
        self.net.nodes()
    }

    #[wasm_bindgen(getter, js_name = numBranches)]
    pub fn num_branches(&self) -> u32 {
        self.net.branches()
    }

    #[wasm_bindgen(getter, js_name = numUnknowns)]
    pub fn num_unknowns(&self) -> usize {
        self.net.unknowns()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.net.param_count()
    }

    #[wasm_bindgen(getter, js_name = numNonlinear)]
    pub fn num_nonlinear(&self) -> usize {
        self.net.devices().len()
    }

    #[wasm_bindgen(getter, js_name = numCharges)]
    pub fn num_charges(&self) -> usize {
        self.net.charge_count()
    }

    #[wasm_bindgen(js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.net.param_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    #[wasm_bindgen(js_name = addResistor)]
    pub fn add_resistor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "resistor")?;
        Ok(self.net.add_resistor(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addConductance)]
    pub fn add_conductance(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "conductance")?;
        Ok(self.net.add_conductance(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addCapacitor)]
    pub fn add_capacitor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "capacitor")?;
        Ok(self.net.add_capacitor(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addInductor)]
    pub fn add_inductor(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "inductor")?;
        Ok(self.net.add_inductor(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addMutualInductance)]
    pub fn add_mutual_inductance(
        &mut self,
        ind_a: usize,
        ind_b: usize,
        coupling: JsValue,
    ) -> Result<usize> {
        let coupling = self.value(&coupling, "mutual coupling")?;
        self.net
            .add_mutual_inductance(ind_a, ind_b, coupling)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addVsrc)]
    pub fn add_vsrc(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "vsrc")?;
        Ok(self.net.add_vsrc(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addIsrc)]
    pub fn add_isrc(&mut self, p: u32, n: u32, val: JsValue) -> Result<usize> {
        let v = self.value(&val, "isrc")?;
        Ok(self.net.add_isrc(NodeId(p), NodeId(n), v))
    }

    #[wasm_bindgen(js_name = addSmoothSwitch)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_smooth_switch(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_p: u32,
        ctrl_n: u32,
        ron: JsValue,
        roff: JsValue,
        vth: JsValue,
        v_width: JsValue,
    ) -> Result<usize> {
        let ron = self.value(&ron, "ron")?;
        let roff = self.value(&roff, "roff")?;
        let vth = self.value(&vth, "vth")?;
        let v_width = self.value(&v_width, "v_width")?;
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
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addNoiseSource)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_noise_source(
        &mut self,
        out_p: u32,
        out_n: u32,
        ports: &js_sys::Float64Array,
        white_psd: JsValue,
        flicker_coeff: JsValue,
        ef: f64,
        name: &str,
    ) -> Result<usize> {
        let white = borrow(&white_psd).ok_or_else(|| invalid("white PSD must be a ZymExpr"))?;
        let flicker = borrow(&flicker_coeff)
            .ok_or_else(|| invalid("flicker coefficient must be a ZymExpr"))?;
        let raw = read_f64_array(ports);
        let mut pairs = Vec::with_capacity(raw.len() / 2);
        for chunk in raw.chunks_exact(2) {
            pairs.push((NodeId(chunk[0] as u32), NodeId(chunk[1] as u32)));
        }
        Ok(self.net.add_noise_source(
            NodeId(out_p),
            NodeId(out_n),
            &pairs,
            white.id,
            flicker.id,
            ef,
            name,
        ))
    }

    #[wasm_bindgen(js_name = compileNoisePlan)]
    pub fn compile_noise_plan(
        &self,
        out_p: u32,
        out_n: u32,
        input_source: Option<usize>,
        temp_k: Option<f64>,
    ) -> Result<ZymNoisePlan> {
        let config = NoiseConfig {
            out_p: NodeId(out_p),
            out_n: NodeId(out_n),
            input_source,
            temp_k: temp_k.unwrap_or(300.15),
        };
        let plan = self
            .net
            .compile_noise_plan(config)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymNoisePlan { plan })
    }

    #[wasm_bindgen(js_name = addDiode)]
    pub fn add_diode(
        &mut self,
        p: u32,
        n: u32,
        is_expr: JsValue,
        nvt_expr: JsValue,
    ) -> Result<usize> {
        let is = self.value(&is_expr, "is")?;
        let nvt = self.value(&nvt_expr, "nvt")?;
        self.net
            .add_diode(NodeId(p), NodeId(n), is, nvt)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addMosfetSmooth)]
    pub fn add_mosfet_smooth(
        &mut self,
        d: u32,
        g: u32,
        s: u32,
        beta: JsValue,
        vth: JsValue,
        lambda: JsValue,
        v_smooth: Option<f64>,
    ) -> Result<usize> {
        let beta = self.value(&beta, "beta")?;
        let vth = self.value(&vth, "vth")?;
        let lambda = self.value(&lambda, "lambda")?;
        self.net
            .add_mosfet_smooth(
                NodeId(d),
                NodeId(g),
                NodeId(s),
                beta,
                vth,
                lambda,
                v_smooth.unwrap_or(0.05),
            )
            .map_err(|e| invalid(e.to_string()))
    }

    /// Four-terminal `C-infinity` smooth EKV MOSFET (SPICE `LEVEL=44`).
    ///
    /// `opts` carries any of `w, l, kp, vto, n, lambdaExpr, ut, gamma, phi,
    /// dvt, dbeta, cox, cgso, cgdo, cgbo, cbd, cbs, pb, mj, fc, kf, af, ef,
    /// pmos, name`; every value accepts a number, a per-corner parameter name
    /// or a `ZymExpr`.
    #[wasm_bindgen(js_name = addEkvMos)]
    pub fn add_ekv_mos(&mut self, d: u32, g: u32, s: u32, b: u32, opts: JsValue) -> Result<usize> {
        let mut values = zym_circuit::ekv::EkvMosValues::new();
        if opts.is_object() {
            let obj: &js_sys::Object = opts.unchecked_ref();
            let get = |key: &str| js_sys::Reflect::get(obj, &JsValue::from_str(key)).ok();
            let mut set = |field: &mut zym_circuit::ElemValue, key: &str| -> Result<()> {
                let Some(value) = get(key) else { return Ok(()) };
                if value.is_undefined() || value.is_null() {
                    return Ok(());
                }
                *field = self.value(&value, key)?;
                Ok(())
            };
            set(&mut values.w, "w")?;
            set(&mut values.l, "l")?;
            set(&mut values.kp, "kp")?;
            set(&mut values.vto, "vto")?;
            set(&mut values.n, "n")?;
            set(&mut values.lambda, "lambdaExpr")?;
            set(&mut values.ut, "ut")?;
            set(&mut values.gamma, "gamma")?;
            set(&mut values.phi, "phi")?;
            set(&mut values.dvt, "dvt")?;
            set(&mut values.dbeta, "dbeta")?;
            set(&mut values.cox, "cox")?;
            set(&mut values.cgso, "cgso")?;
            set(&mut values.cgdo, "cgdo")?;
            set(&mut values.cgbo, "cgbo")?;
            set(&mut values.cbd, "cbd")?;
            set(&mut values.cbs, "cbs")?;
            set(&mut values.pb, "pb")?;
            set(&mut values.mj, "mj")?;
            set(&mut values.fc, "fc")?;
            set(&mut values.kf, "kf")?;
            set(&mut values.af, "af")?;
            set(&mut values.dibl, "dibl")?;
            set(&mut values.theta, "theta")?;
            set(&mut values.lambda_clm, "lambdaClm")?;
            set(&mut values.v_clm, "vClm")?;
            set(&mut values.ntnoi, "ntnoi")?;
            // EKV 2.6/3.0 core short-channel set (C12f).
            set(&mut values.n0, "n0")?;
            set(&mut values.ucrit, "ucrit")?;
            set(&mut values.dl, "dl")?;
            set(&mut values.dlc, "dlc")?;
            if let Some(ef) = get("ef").and_then(|v| v.as_f64()) {
                values.ef = ef;
            }
            if get("pmos").and_then(|v| v.as_bool()).unwrap_or(false) {
                values.polarity = zym_circuit::MosPolarity::Pmos;
            }
            let device = self
                .net
                .add_ekv_mos_values(NodeId(d), NodeId(g), NodeId(s), NodeId(b), &values)
                .map_err(|e| invalid(e.to_string()))?;
            if let Some(name) = get("name").and_then(|v| v.as_string()) {
                self.net.set_mos_name(device, &name);
            }
            return Ok(device);
        }
        self.net
            .add_ekv_mos_values(NodeId(d), NodeId(g), NodeId(s), NodeId(b), &values)
            .map_err(|e| invalid(e.to_string()))
    }

    /// Registered MOSFET instance names, in insertion order.
    #[wasm_bindgen(getter, js_name = mosDeviceNames)]
    pub fn mos_device_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for record in self.net.mos_devices() {
            out.push(&JsValue::from_str(&record.name));
        }
        out
    }

    /// Renames a registered MOSFET instance.
    #[wasm_bindgen(js_name = setMosName)]
    pub fn set_mos_name(&mut self, device: usize, name: &str) {
        self.net.set_mos_name(device, name);
    }

    #[wasm_bindgen(js_name = addPmosSmooth)]
    pub fn add_pmos_smooth(
        &mut self,
        d: u32,
        g: u32,
        s: u32,
        beta: JsValue,
        vth: JsValue,
        lambda: JsValue,
        v_smooth: Option<f64>,
    ) -> Result<usize> {
        let beta = self.value(&beta, "beta")?;
        let vth = self.value(&vth, "vth")?;
        let lambda = self.value(&lambda, "lambda")?;
        self.net
            .add_pmos_smooth(
                NodeId(d),
                NodeId(g),
                NodeId(s),
                beta,
                vth,
                lambda,
                v_smooth.unwrap_or(0.05),
            )
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addBjtEbersMoll)]
    pub fn add_bjt_ebers_moll(
        &mut self,
        c: u32,
        b: u32,
        e: u32,
        is_expr: JsValue,
        bf_expr: JsValue,
        br_expr: JsValue,
        vt_expr: JsValue,
    ) -> Result<usize> {
        let is = self.value(&is_expr, "is")?;
        let bf = self.value(&bf_expr, "bf")?;
        let br = self.value(&br_expr, "br")?;
        let vt = self.value(&vt_expr, "vt")?;
        self.net
            .add_bjt_ebers_moll(NodeId(c), NodeId(b), NodeId(e), is, bf, br, vt)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = addNonlinearCurrent)]
    pub fn add_nonlinear_current(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_ports: &js_sys::Array,
        expr: JsValue,
    ) -> Result<usize> {
        let mut ports = Vec::with_capacity(ctrl_ports.length() as usize);
        for pair in ctrl_ports.iter() {
            let pair = pair
                .dyn_into::<js_sys::Array>()
                .map_err(|_| invalid("ctrl_ports must be a list of [p, n] pairs"))?;
            if pair.length() != 2 {
                return Err(invalid("ctrl_ports entries must be [p, n]"));
            }
            let p = pair.get(0).as_f64().ok_or_else(|| invalid("port p"))? as u32;
            let n = pair.get(1).as_f64().ok_or_else(|| invalid("port n"))? as u32;
            ports.push((NodeId(p), NodeId(n)));
        }
        let id = self.expr(&expr, "expr")?;
        Ok(self
            .net
            .add_nonlinear_current(NodeId(out_p), NodeId(out_n), &ports, id))
    }

    /// Charge-conserving nonlinear capacitance `i = dQ/dt` from `outP` to
    /// `outN`, with `Q` written in terms of `ctrlPorts`.
    #[wasm_bindgen(js_name = addNonlinearCharge)]
    pub fn add_nonlinear_charge(
        &mut self,
        out_p: u32,
        out_n: u32,
        ctrl_ports: &js_sys::Array,
        expr: JsValue,
    ) -> Result<usize> {
        let mut ports = Vec::with_capacity(ctrl_ports.length() as usize);
        for pair in ctrl_ports.iter() {
            let pair = pair
                .dyn_into::<js_sys::Array>()
                .map_err(|_| invalid("ctrlPorts must be a list of [p, n] pairs"))?;
            if pair.length() != 2 {
                return Err(invalid("ctrlPorts entries must be [p, n]"));
            }
            let p = pair.get(0).as_f64().ok_or_else(|| invalid("port p"))? as u32;
            let n = pair.get(1).as_f64().ok_or_else(|| invalid("port n"))? as u32;
            ports.push((NodeId(p), NodeId(n)));
        }
        let id = self.expr(&expr, "expr")?;
        Ok(self
            .net
            .add_nonlinear_charge(NodeId(out_p), NodeId(out_n), &ports, id))
    }

    /// SPICE junction capacitor (smooth, singularity-free depletion charge).
    #[wasm_bindgen(js_name = addJunctionCap)]
    pub fn add_junction_cap(
        &mut self,
        p: u32,
        n: u32,
        cjo: JsValue,
        vj: JsValue,
        m: JsValue,
        fc: Option<f64>,
    ) -> Result<usize> {
        let cjo = self.value(&cjo, "cjo")?;
        let vj = self.value(&vj, "vj")?;
        let m = self.value(&m, "m")?;
        let fc = ElemValue::Numeric(fc.unwrap_or(0.5));
        self.net
            .add_junction_cap(NodeId(p), NodeId(n), cjo, vj, m, fc)
            .map_err(|e| invalid(e.to_string()))
    }

    /// Diode current plus the full depletion + diffusion charge model.
    /// Returns `[diodeIndex, chargeIndex]`.
    #[wasm_bindgen(js_name = addDiodeWithCap)]
    pub fn add_diode_with_cap(
        &mut self,
        p: u32,
        n: u32,
        is_expr: JsValue,
        nvt_expr: JsValue,
        cjo: JsValue,
        vj: JsValue,
        m: JsValue,
        fc: Option<f64>,
        tt: JsValue,
    ) -> Result<js_sys::Array> {
        let is = self.value(&is_expr, "is")?;
        let nvt = self.value(&nvt_expr, "nvt")?;
        let cjo = self.value(&cjo, "cjo")?;
        let vj = self.value(&vj, "vj")?;
        let m = self.value(&m, "m")?;
        let fc = ElemValue::Numeric(fc.unwrap_or(0.5));
        // Like every other device value: a parameter name, a `ZymExpr` or a
        // number (omitted -> no diffusion charge).
        let tt = if tt.is_undefined() || tt.is_null() {
            ElemValue::Numeric(0.0)
        } else {
            self.value(&tt, "tt")?
        };
        let (diode, charge) = self
            .net
            .add_diode_with_cap(NodeId(p), NodeId(n), is, nvt, cjo, vj, m, fc, tt)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&JsValue::from_f64(diode as f64));
        out.push(&JsValue::from_f64(charge as f64));
        Ok(out)
    }

    /// Meyer-style multi-terminal gate charge `Q_g(V_gs, V_gd)`.
    #[wasm_bindgen(js_name = addGateCharge)]
    pub fn add_gate_charge(
        &mut self,
        g: u32,
        s: u32,
        d: u32,
        cox: JsValue,
        vfb: JsValue,
    ) -> Result<usize> {
        let cox = self.value(&cox, "cox")?;
        let vfb = self.value(&vfb, "vfb")?;
        self.net
            .add_gate_charge(NodeId(g), NodeId(s), NodeId(d), cox, vfb)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = compileDcPlan)]
    pub fn compile_dc_plan(&self) -> Result<ZymNonlinearDcPlan> {
        let plan = NonlinearDcPlan::compile(&self.net).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymNonlinearDcPlan { plan })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan.
    #[wasm_bindgen(js_name = compileDcAcAdjointPlan)]
    pub fn compile_dc_ac_adjoint_plan(
        &self,
        probes: &js_sys::Uint32Array,
    ) -> Result<ZymCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.to_vec().into_iter().map(NodeId).collect();
        let plan = self
            .net
            .compile_dc_ac_adjoint_plan(&probes)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymCoupledDcAcAdjointPlan { plan })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan with an explicit small-signal excitation source index.
    #[wasm_bindgen(js_name = compileDcAcAdjointPlanWithExcitation)]
    pub fn compile_dc_ac_adjoint_plan_with_excitation(
        &self,
        probes: &js_sys::Uint32Array,
        excitation: Option<usize>,
    ) -> Result<ZymCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.to_vec().into_iter().map(NodeId).collect();
        let plan = self
            .net
            .compile_dc_ac_adjoint_plan_with_excitation(&probes, excitation)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymCoupledDcAcAdjointPlan { plan })
    }
}

fn bode_loss(name: &str) -> Result<BodeLossKind> {
    match name.to_ascii_lowercase().as_str() {
        "complex_mse" | "complexmse" => Ok(BodeLossKind::ComplexMse),
        "mag_db_mse" | "magdbmse" => Ok(BodeLossKind::MagDbMse),
        "mag_linear_mse" | "maglinearmse" => Ok(BodeLossKind::MagLinearMse),
        other => Err(invalid(format!(
            "Bode loss must be complex_mse, mag_db_mse or mag_linear_mse, got {other}"
        ))),
    }
}

fn set_field(obj: &js_sys::Object, name: &str, value: &JsValue) {
    let _ = js_sys::Reflect::set(obj, &JsValue::from_str(name), value);
}

/// A compiled O(1) coupled DC→AC total-derivative adjoint plan.
#[wasm_bindgen]
pub struct ZymCoupledDcAcAdjointPlan {
    pub(crate) plan: CoupledDcAcAdjointPlan,
}

impl ZymCoupledDcAcAdjointPlan {
    pub fn from_raw_native(plan: CoupledDcAcAdjointPlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &CoupledDcAcAdjointPlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymCoupledDcAcAdjointPlan {
    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.num_params()
    }

    #[wasm_bindgen(getter, js_name = numProbes)]
    pub fn num_probes(&self) -> usize {
        self.plan.num_probes()
    }

    #[wasm_bindgen(js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.param_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    /// Coupled VJP: returns `{ dc, acRe, acIm, paramGrads }`.
    #[wasm_bindgen(js_name = solveVjp)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_vjp(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        omegas: &js_sys::Float64Array,
        ac_cotangents_re: &js_sys::Float64Array,
        ac_cotangents_im: &js_sys::Float64Array,
        dc_cotangents: Option<js_sys::Float64Array>,
        gmin: f64,
    ) -> Result<js_sys::Object> {
        let corners = corners.to_vec();
        let omegas = omegas.to_vec();
        let cot_re = ac_cotangents_re.to_vec();
        let cot_im = ac_cotangents_im.to_vec();
        let dc_cot = dc_cotangents.map(|v| v.to_vec());
        let n_probes = self.plan.num_probes();
        let n_params = self.plan.num_params();
        let ac_len = n_corners * omegas.len() * n_probes;
        let mut dc = vec![0.0; n_corners * n_probes];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut grads = vec![0.0; n_corners * n_params];
        let mut cfg = DcSolveConfig::default();
        cfg.gmin = gmin;
        self.plan
            .solve_dc_ac_vjp_into(
                &corners,
                n_corners,
                &omegas,
                &cot_re,
                &cot_im,
                dc_cot.as_deref(),
                &mut dc,
                &mut ar,
                &mut ai,
                &mut grads,
                &cfg,
                SimdMode::Auto,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Object::new();
        set_field(&out, "dc", &f64_array(&dc).into());
        set_field(&out, "acRe", &f64_array(&ar).into());
        set_field(&out, "acIm", &f64_array(&ai).into());
        set_field(&out, "paramGrads", &f64_array(&grads).into());
        Ok(out)
    }

    /// Fused Bode loss + VJP: returns `{ losses, dc, acRe, acIm, paramGrads }`.
    #[wasm_bindgen(js_name = solveBodeMseVjp)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_bode_mse_vjp(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        omegas: &js_sys::Float64Array,
        kind: &str,
        targets_re: &js_sys::Float64Array,
        targets_im: Option<js_sys::Float64Array>,
        weights: Option<js_sys::Float64Array>,
        gmin: f64,
    ) -> Result<js_sys::Object> {
        let kind = bode_loss(kind)?;
        let corners = corners.to_vec();
        let omegas = omegas.to_vec();
        let targets_re = targets_re.to_vec();
        let targets_im = targets_im.map(|v| v.to_vec());
        let weights = weights.map(|v| v.to_vec());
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
        self.plan
            .solve_dc_ac_bode_mse_vjp_into(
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
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Object::new();
        set_field(&out, "losses", &f64_array(&losses).into());
        set_field(&out, "dc", &f64_array(&dc).into());
        set_field(&out, "acRe", &f64_array(&ar).into());
        set_field(&out, "acIm", &f64_array(&ai).into());
        set_field(&out, "paramGrads", &f64_array(&grads).into());
        Ok(out)
    }

    /// Full total Jacobian: returns `{ dc, acRe, acIm, sensRe, sensIm, magSens }`.
    #[wasm_bindgen(js_name = solveSensitivities)]
    pub fn solve_sensitivities(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        omegas: &js_sys::Float64Array,
        magnitude: bool,
        gmin: f64,
    ) -> Result<js_sys::Object> {
        let corners = corners.to_vec();
        let omegas = omegas.to_vec();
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
        self.plan
            .solve_dc_ac_sensitivities_into(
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
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Object::new();
        set_field(&out, "dc", &f64_array(&dc).into());
        set_field(&out, "acRe", &f64_array(&ar).into());
        set_field(&out, "acIm", &f64_array(&ai).into());
        set_field(&out, "sensRe", &f64_array(&sre).into());
        set_field(&out, "sensIm", &f64_array(&sim).into());
        if magnitude {
            set_field(&out, "magSens", &f64_array(&mag).into());
        }
        Ok(out)
    }
}

/// A compiled nonlinear DC / PVT plan.
#[wasm_bindgen]
pub struct ZymNonlinearDcPlan {
    pub(crate) plan: NonlinearDcPlan,
}

impl ZymNonlinearDcPlan {
    pub fn from_raw_native(plan: NonlinearDcPlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &NonlinearDcPlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymNonlinearDcPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    /// Number of registered MOSFETs.
    #[wasm_bindgen(getter, js_name = numMosDevices)]
    pub fn num_mos_devices(&self) -> usize {
        self.plan.mos_device_count()
    }

    /// Exact compiled small-signal operating point of every MOSFET.
    ///
    /// Returns one JS object per device with `name, kind, polarity, id, vgs,
    /// vds, vsb, gm, gds, ro, gmb, gmOverId, cgs, cgd, cgb, cds, cdg, cdd,
    /// inversionCoeff (null for level-1), region, vdsat`. The six
    /// capacitances are the gate and drain rows of the Ward-Dutton matrix
    /// (`cdb` follows from charge conservation), so the hybrid-pi model built
    /// from the dictionary reproduces the compiled AC response exactly.
    #[wasm_bindgen(js_name = extractMosOp)]
    pub fn extract_mos_op(
        &self,
        dc: &js_sys::Float64Array,
        params: &js_sys::Float64Array,
    ) -> Result<js_sys::Array> {
        let dc = dc.to_vec();
        let params = params.to_vec();
        let ops = self
            .plan
            .extract_mos_op(&dc, &params)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        for op in &ops {
            let obj = js_sys::Object::new();
            set_field(&obj, "name", &JsValue::from_str(&op.name));
            set_field(&obj, "kind", &JsValue::from_str(op.kind.name()));
            set_field(&obj, "polarity", &JsValue::from_str(op.polarity.name()));
            set_field(&obj, "id", &op.id.into());
            set_field(&obj, "vgs", &op.vgs.into());
            set_field(&obj, "vds", &op.vds.into());
            set_field(&obj, "vsb", &op.vsb.into());
            set_field(&obj, "gm", &op.gm.into());
            set_field(&obj, "gds", &op.gds.into());
            set_field(&obj, "ro", &op.ro.into());
            set_field(&obj, "gmb", &op.gmb.into());
            set_field(&obj, "gmOverId", &op.gm_over_id.into());
            set_field(&obj, "cgs", &op.cgs.into());
            set_field(&obj, "cgd", &op.cgd.into());
            set_field(&obj, "cgb", &op.cgb.into());
            set_field(&obj, "cds", &op.cds.into());
            set_field(&obj, "cdg", &op.cdg.into());
            set_field(&obj, "cdd", &op.cdd.into());
            set_field(
                &obj,
                "inversionCoeff",
                &match op.inversion_coeff {
                    Some(ic) => JsValue::from_f64(ic),
                    None => JsValue::NULL,
                },
            );
            set_field(&obj, "region", &JsValue::from_str(op.region.variant_name()));
            set_field(&obj, "vdsat", &op.vdsat.into());
            out.push(&obj);
        }
        Ok(out)
    }

    /// `{ "M1_gm": ..., "M1_ro": ... }` flat operating-point dictionary.
    #[wasm_bindgen(js_name = mosOpDict)]
    pub fn mos_op_dict(
        &self,
        dc: &js_sys::Float64Array,
        params: &js_sys::Float64Array,
    ) -> Result<js_sys::Object> {
        let map = self
            .plan
            .mos_op_dict(&dc.to_vec(), &params.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        for (key, value) in map {
            set_field(&obj, &key, &value.into());
        }
        Ok(obj)
    }

    /// Flat operating-point row per device, in `mosOpNames` order.
    #[wasm_bindgen(js_name = mosOpFlat)]
    pub fn mos_op_flat(
        &self,
        dc: &js_sys::Float64Array,
        params: &js_sys::Float64Array,
    ) -> Result<js_sys::Float64Array> {
        let values = self
            .plan
            .mos_op_flat(&dc.to_vec(), &params.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&values))
    }

    /// Flat key names for `mosOpFlat`.
    #[wasm_bindgen(js_name = mosOpNames)]
    pub fn mos_op_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.mos_op_names() {
            out.push(&JsValue::from_str(&name));
        }
        out
    }

    #[wasm_bindgen(getter)]
    pub fn slots(&self) -> usize {
        self.plan.slots()
    }

    #[wasm_bindgen(getter)]
    pub fn fill(&self) -> usize {
        self.plan.fill()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[wasm_bindgen(js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.param_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    #[wasm_bindgen(getter, js_name = numOutputs)]
    pub fn num_outputs(&self) -> usize {
        self.plan.output_count()
    }

    #[wasm_bindgen(getter, js_name = numDevices)]
    pub fn num_devices(&self) -> usize {
        self.plan.device_count()
    }

    /// Compiles a coupled DC→AC adjoint plan reusing this compiled DC topology.
    #[wasm_bindgen(js_name = compileDcAcAdjointPlanWithExcitation)]
    pub fn compile_dc_ac_adjoint_plan_with_excitation(
        &self,
        netlist: &ZymNonlinearNetlist,
        probes: &js_sys::Uint32Array,
        excitation: Option<usize>,
    ) -> Result<ZymCoupledDcAcAdjointPlan> {
        let probes: Vec<NodeId> = probes.to_vec().into_iter().map(NodeId).collect();
        let plan = self
            .plan
            .compile_dc_ac_adjoint_plan_with_excitation(&netlist.net, &probes, excitation)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymCoupledDcAcAdjointPlan { plan })
    }

    #[wasm_bindgen(js_name = solveSingle)]
    pub fn solve_single(
        &self,
        params: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<js_sys::Float64Array> {
        let params = params.to_vec();
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let solution = self
            .plan
            .solve_single(&params, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&solution))
    }

    /// Zero-copy batch solve: `corners` (`nCases * numParams`) and `out`
    /// (`nCases * unknowns`) are caller-owned `Float64Array`s. Returns the
    /// continuation-fallback count.
    #[wasm_bindgen(js_name = solveBatchInto)]
    pub fn solve_batch_into(
        &self,
        corners: &js_sys::Float64Array,
        n_cases: usize,
        out: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<usize> {
        let corners = corners.to_vec();
        let mode = dc_mode(mode)?;
        let mut values = out.to_vec();
        let cfg = DcSolveConfig::default();
        let result = self
            .plan
            .solve_batch_into(&corners, n_cases, &mut values, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        out.copy_from(&values);
        Ok(result.fallback_cases)
    }

    /// `solveBatch(corners, nCases, mode)` →
    /// `[solutions, iterations, residuals, failed, fallbackCases]`.
    #[wasm_bindgen(js_name = solveBatch)]
    pub fn solve_batch(
        &self,
        corners: &js_sys::Float64Array,
        n_cases: usize,
        mode: &str,
    ) -> Result<js_sys::Array> {
        let corners = corners.to_vec();
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (values, result) = self
            .plan
            .solve_batch(&corners, n_cases, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        let iterations: Vec<f64> = result.iterations.iter().map(|&i| i as f64).collect();
        let out = js_sys::Array::new();
        out.push(&f64_array(&values));
        out.push(&f64_array(&iterations));
        out.push(&f64_array(&result.residuals));
        out.push(&JsValue::from_f64(result.failed as f64));
        out.push(&JsValue::from_f64(result.fallback_cases as f64));
        Ok(out)
    }

    /// Exact DC adjoint VJP. Returns
    /// `[probes, paramGrads, failed, maxResidual]`.
    #[wasm_bindgen(js_name = solveBatchVjp)]
    pub fn solve_batch_vjp(
        &self,
        corners: &js_sys::Float64Array,
        probe_nodes: &js_sys::Uint32Array,
        d_loss_d_probes: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<js_sys::Array> {
        let corners = corners.to_vec();
        let probes: Vec<usize> = probe_nodes
            .to_vec()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let dloss = d_loss_d_probes.to_vec();
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (probe_values, grads, result) = self
            .plan
            .solve_batch_vjp(&corners, &probes, &dloss, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&probe_values));
        out.push(&f64_array(&grads));
        out.push(&JsValue::from_f64(result.failed as f64));
        out.push(&JsValue::from_f64(result.max_residual));
        Ok(out)
    }

    /// Exact full probe Jacobian. Returns
    /// `[probes, sensitivities, failed, maxResidual]`.
    #[wasm_bindgen(js_name = solveBatchSensitivities)]
    pub fn solve_batch_sensitivities(
        &self,
        corners: &js_sys::Float64Array,
        probe_nodes: &js_sys::Uint32Array,
        mode: &str,
    ) -> Result<js_sys::Array> {
        let corners = corners.to_vec();
        let probes: Vec<usize> = probe_nodes
            .to_vec()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let mode = dc_mode(mode)?;
        let cfg = DcSolveConfig::default();
        let (probe_values, sens, result) = self
            .plan
            .solve_batch_sensitivities(&corners, &probes, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&probe_values));
        out.push(&f64_array(&sens));
        out.push(&JsValue::from_f64(result.failed as f64));
        out.push(&JsValue::from_f64(result.max_residual));
        Ok(out)
    }

    /// Warm-started 1-D sweep into a caller-owned output array.
    #[wasm_bindgen(js_name = solveDcSweepInto)]
    pub fn solve_dc_sweep_into(
        &self,
        param_index: usize,
        sweep_values: &js_sys::Float64Array,
        base_params: &js_sys::Float64Array,
        out: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<usize> {
        let sweep = sweep_values.to_vec();
        let base = base_params.to_vec();
        let mode = dc_mode(mode)?;
        let mut values = out.to_vec();
        let cfg = DcSolveConfig::default();
        let result = self
            .plan
            .solve_dc_sweep_into(param_index, &sweep, &base, &mut values, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        out.copy_from(&values);
        Ok(result.fallback_cases)
    }

    #[wasm_bindgen(js_name = linearizeAcPlan)]
    pub fn linearize_ac_plan(
        &self,
        dc_solution: &js_sys::Float64Array,
        params: &js_sys::Float64Array,
        out_p: u32,
        out_n: u32,
        excitation: Option<usize>,
        gmin: Option<f64>,
    ) -> Result<ZymSparseAcPlan> {
        let options = AcPlanConfig {
            out_p: NodeId(out_p),
            out_n: NodeId(out_n),
            excitation,
            gmin: gmin.unwrap_or(0.0),
        };
        let plan = self
            .plan
            .linearize_ac_plan(&dc_solution.to_vec(), &params.to_vec(), options)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymSparseAcPlan { plan })
    }
}

// ----------------------------------------------------------------------
// compiled nonlinear transient simulation
// ----------------------------------------------------------------------

fn transient_method(name: &str) -> Result<zym_circuit::TransientMethod> {
    match name {
        "be" | "bdf1" | "euler" => Ok(zym_circuit::TransientMethod::BackwardEuler),
        "trap" | "tr" | "trapezoidal" => Ok(zym_circuit::TransientMethod::Trapezoidal),
        "bdf2" | "gear2" => Ok(zym_circuit::TransientMethod::Bdf2),
        other => Err(invalid(format!(
            "transient method must be 'be', 'trap' or 'bdf2', got {other}"
        ))),
    }
}

#[wasm_bindgen]
impl ZymNonlinearNetlist {
    /// SPICE `PULSE` voltage source.
    #[wasm_bindgen(js_name = addVsrcPulse)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vsrc_pulse(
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
    #[wasm_bindgen(js_name = addVsrcSine)]
    #[allow(clippy::too_many_arguments)]
    pub fn add_vsrc_sine(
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

    /// Compiles the merged transient topology, fused Jacobian and waveform
    /// programme once. `ic` is `"zero"`, `"dc"` or `"explicit"`.
    #[wasm_bindgen(js_name = compileTransientPlan)]
    pub fn compile_transient_plan(
        &self,
        method: &str,
        ic: &str,
        ic_values: Option<js_sys::Float64Array>,
    ) -> Result<ZymNonlinearTransientPlan> {
        let initial = match ic {
            "zero" => zym_circuit::InitialCondition::Zero,
            "dc" | "dcop" | "op" => zym_circuit::InitialCondition::DcOp,
            "explicit" => zym_circuit::InitialCondition::Explicit(
                ic_values
                    .ok_or_else(|| invalid("explicit initial condition needs ic_values"))?
                    .to_vec(),
            ),
            other => {
                return Err(invalid(format!(
                    "initial condition must be 'zero', 'dc' or 'explicit', got {other}"
                )))
            }
        };
        let config = zym_circuit::TransientConfig {
            method: transient_method(method)?,
            ic: initial,
            ..Default::default()
        };
        let plan = zym_circuit::NonlinearTransientPlan::compile(&self.net, config)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymNonlinearTransientPlan { plan })
    }

    /// SPICE `SIN` voltage source `vOffset + vAmp * sin(2 pi freq t)` with a
    /// symbolic offset / amplitude (a parameter name, a `ZymExpr` or a
    /// number), so transient and harmonic-balance plans evaluate them per
    /// corner.
    #[wasm_bindgen(js_name = addVsrcSineExpr)]
    pub fn add_vsrc_sine_expr(
        &mut self,
        p: u32,
        n: u32,
        v_offset: JsValue,
        v_amp: JsValue,
        freq: f64,
    ) -> Result<usize> {
        let v_offset = self.expr_arg(&v_offset, "vOffset")?;
        let v_amp = self.expr_arg(&v_amp, "vAmp")?;
        Ok(self
            .net
            .add_vsrc_sine_expr(NodeId(p), NodeId(n), v_offset, v_amp, freq))
    }

    /// SPICE `SIN` current source `iOffset + iAmp * sin(2 pi freq t)` with a
    /// symbolic offset / amplitude.
    #[wasm_bindgen(js_name = addIsrcSineExpr)]
    pub fn add_isrc_sine_expr(
        &mut self,
        p: u32,
        n: u32,
        i_offset: JsValue,
        i_amp: JsValue,
        freq: f64,
    ) -> Result<usize> {
        let i_offset = self.expr_arg(&i_offset, "iOffset")?;
        let i_amp = self.expr_arg(&i_amp, "iAmp")?;
        Ok(self
            .net
            .add_isrc_sine_expr(NodeId(p), NodeId(n), i_offset, i_amp, freq))
    }

    /// Independent voltage source driven by a time-dependent symbolic `ZymExpr`
    /// using the canonical time symbol `t`.
    #[wasm_bindgen(js_name = addVsrcExpr)]
    pub fn add_vsrc_expr(&mut self, p: u32, n: u32, expr: JsValue) -> Result<usize> {
        let expr_id = self.expr_arg(&expr, "expr")?;
        let time_sym = self.net.time_symbol();
        Ok(self
            .net
            .add_vsrc_expr(NodeId(p), NodeId(n), expr_id, time_sym))
    }

    /// Compiles the Harmonic Balance (periodic steady state) plan for
    /// `harmonics` harmonics of `f0`. `options` (all optional, camelCase):
    /// `nSamples`, `linearSolver` (`"auto"` / `"direct_sparse"` /
    /// `"gmres"`), `maxIters`, `absTolV`, `relTolV`, `absTolI`, `maxStepV`,
    /// `gmin`, `dcWarmStart`, `enableContinuation`, `gmresTol`,
    /// `gmresMaxIters`, `mode`.
    #[wasm_bindgen(js_name = compileHbPlan)]
    pub fn compile_hb_plan(
        &self,
        f0: f64,
        harmonics: usize,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPlan> {
        let config = hb_config(f0, harmonics, &options)?;
        let plan =
            HarmonicBalancePlan::compile(&self.net, &config).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPlan { plan })
    }

    /// [`ZymHbPlan`] under the `Zym` + Rust-canonical-name spelling
    /// (`HarmonicBalancePlan`). Same options, same generated API.
    #[wasm_bindgen(js_name = compileHarmonicBalancePlan)]
    pub fn compile_harmonic_balance_plan(
        &self,
        f0: f64,
        harmonics: usize,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHarmonicBalancePlan> {
        let config = hb_config(f0, harmonics, &options)?;
        let plan =
            HarmonicBalancePlan::compile(&self.net, &config).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHarmonicBalancePlan { plan })
    }

    /// Compiles a Two-Tone Harmonic Balance plan (`Diamond` or `Box` truncation).
    #[wasm_bindgen(js_name = compileTwoToneHbPlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_two_tone_hb_plan(
        &mut self,
        f1: f64,
        f2: f64,
        truncation: Option<String>,
        order: Option<usize>,
        h1: Option<usize>,
        h2: Option<usize>,
        tone_sources: Option<js_sys::Array>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymTwoToneHbPlan> {
        let trunc = wasm_two_tone_truncation(truncation.as_deref(), order, h1, h2)?;
        let sources = match tone_sources {
            Some(arr) => parse_wasm_two_tone_sources(&self.ctx, &mut self.net, &arr)?,
            None => Vec::new(),
        };
        let cfg = wasm_two_tone_hb_config(f1, f2, trunc, sources, &options)?;
        let plan = TwoToneHbPlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymTwoToneHbPlan { plan })
    }

    /// Compiles a breakpoint-aligned Shooting PSS plan for hard-switching PWM circuits.
    #[wasm_bindgen(js_name = compileShootingPssPlan)]
    pub fn compile_shooting_pss_plan(
        &self,
        period: f64,
        options: Option<js_sys::Object>,
    ) -> Result<ZymShootingPssPlan> {
        let cfg = wasm_shooting_pss_config(period, &options)?;
        let plan = ShootingPssPlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymShootingPssPlan { plan })
    }

    /// Compiles an HB-PAC periodic small-signal frequency-conversion plan.
    #[wasm_bindgen(js_name = compileHbPacPlan)]
    pub fn compile_hb_pac_plan(
        &self,
        f0: f64,
        harmonics: usize,
        probes: &[u32],
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPacPlan> {
        let hb = hb_config(f0, harmonics, &options)?;
        let probe_vec: Vec<usize> = probes.iter().map(|&p| p as usize).collect();
        let mut cfg = HbPacConfig::new(f0, harmonics, probe_vec)
            .with_input_sideband(input_sideband.unwrap_or(0));
        if let Some(src) = input_source {
            cfg = cfg.with_input_source(src);
        }
        cfg.hb = hb;
        let plan = HbPacPlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPacPlan { plan })
    }

    /// Compiles an Autonomous Oscillator PSS plan.
    #[wasm_bindgen(js_name = compileAutonomousHbPlan)]
    pub fn compile_autonomous_hb_plan(
        &self,
        f0_hint: f64,
        harmonics: usize,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: Option<usize>,
        kick_node: Option<u32>,
        kick_v: Option<f64>,
    ) -> Result<ZymAutonomousHbPlan> {
        let mut cfg = AutonomousHbConfig::new(f0_hint, harmonics);
        cfg.phase_unknown = phase_unknown;
        cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps: n_steps.unwrap_or(4096),
            kick_node,
            kick_v: kick_v.unwrap_or(5.0e-3),
        };
        let plan =
            AutonomousHbPlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymAutonomousHbPlan { plan })
    }

    /// Compiles a driven cyclostationary HB-PNOISE plan.
    #[wasm_bindgen(js_name = compileHbPnoisePlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_hb_pnoise_plan(
        &self,
        f0: f64,
        harmonics: usize,
        out_p: u32,
        out_n: Option<u32>,
        output_sideband: Option<isize>,
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        image_sideband: Option<isize>,
        r_source: Option<f64>,
        temp_k: Option<f64>,
        f_floor: Option<f64>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPnoisePlan> {
        let hb = hb_config(f0, harmonics, &options)?;
        let mut cfg = HbPnoiseConfig::new(f0, harmonics, NodeId(out_p), NodeId(out_n.unwrap_or(0)))
            .with_hb_config(hb)
            .with_output_sideband(output_sideband.unwrap_or(0))
            .with_temp_k(temp_k.unwrap_or(300.15))
            .with_f_floor(f_floor.unwrap_or(1e-3));
        cfg.input_source = input_source;
        cfg.input_sideband = input_sideband.unwrap_or(0);
        cfg.image_sideband = image_sideband;
        cfg.r_source = r_source;
        let plan = HbPnoisePlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPnoisePlan { plan })
    }

    /// Compiles an Autonomous Oscillator PPV Phase-Noise plan.
    #[wasm_bindgen(js_name = compileAutonomousPnoisePlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_autonomous_pnoise_plan(
        &self,
        f0_hint: f64,
        harmonics: usize,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: Option<usize>,
        kick_node: Option<u32>,
        kick_v: Option<f64>,
        temp_k: Option<f64>,
        f_floor: Option<f64>,
    ) -> Result<ZymAutonomousPnoisePlan> {
        let mut auto_cfg = AutonomousHbConfig::new(f0_hint, harmonics);
        auto_cfg.phase_unknown = phase_unknown;
        auto_cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps: n_steps.unwrap_or(4096),
            kick_node,
            kick_v: kick_v.unwrap_or(5.0e-3),
        };
        let cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
            .with_temp_k(temp_k.unwrap_or(300.15))
            .with_f_floor(f_floor.unwrap_or(1e-3));
        let plan =
            AutonomousPnoisePlan::compile(&self.net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymAutonomousPnoisePlan { plan })
    }
}

/// A compiled nonlinear transient plan.
#[wasm_bindgen]
pub struct ZymNonlinearTransientPlan {
    plan: zym_circuit::NonlinearTransientPlan,
}

#[wasm_bindgen]
impl ZymNonlinearTransientPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[wasm_bindgen(js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.param_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    #[wasm_bindgen(getter, js_name = numCapacitors)]
    pub fn num_capacitors(&self) -> usize {
        self.plan.capacitor_count()
    }

    #[wasm_bindgen(getter, js_name = numInductors)]
    pub fn num_inductors(&self) -> usize {
        self.plan.inductor_count()
    }

    #[wasm_bindgen(getter, js_name = numWaveforms)]
    pub fn num_waveforms(&self) -> usize {
        self.plan.waveform_count()
    }

    /// Zero-copy-in/out fixed-step batch solve. `out` is
    /// `nCorners * probes * (nSteps + 1)`. Returns
    /// `[converged, failed, fallbackSteps, nanCount, avgIters, maxResidual]`.
    #[wasm_bindgen(js_name = solveFixedStep)]
    pub fn solve_fixed_step(
        &self,
        corners: &js_sys::Float64Array,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: &js_sys::Uint32Array,
        out: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<js_sys::Array> {
        let corners = corners.to_vec();
        let probes: Vec<usize> = probe_nodes
            .to_vec()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let n_params = self.plan.param_count();
        let n_corners = if n_params == 0 {
            1
        } else {
            corners.len() / n_params
        };
        let mode = dc_mode(mode)?;
        let mut values = out.to_vec();
        let stats = self
            .plan
            .solve_fixed_step_into(
                &corners,
                n_corners,
                None,
                t_stop,
                n_steps,
                &probes,
                &mut values,
                mode,
            )
            .map_err(|e| invalid(e.to_string()))?;
        out.copy_from(&values);
        let result = js_sys::Array::new();
        result.push(&JsValue::from_f64(stats.converged as f64));
        result.push(&JsValue::from_f64(stats.failed as f64));
        result.push(&JsValue::from_f64(stats.fallback_steps as f64));
        result.push(&JsValue::from_f64(stats.nan_count as f64));
        result.push(&JsValue::from_f64(stats.avg_newton_iters));
        result.push(&JsValue::from_f64(stats.max_residual));
        Ok(result)
    }

    /// Exact transient discrete-adjoint VJP. Returns
    /// `[probes, paramGrads, failed, fallbackSteps, avgIters, maxResidual]`.
    #[wasm_bindgen(js_name = solveFixedStepVjp)]
    pub fn solve_fixed_step_vjp(
        &self,
        corners: &js_sys::Float64Array,
        t_stop: f64,
        n_steps: usize,
        probe_nodes: &js_sys::Uint32Array,
        d_loss_d_probes: &js_sys::Float64Array,
        mode: &str,
    ) -> Result<js_sys::Array> {
        let corners = corners.to_vec();
        let probes: Vec<usize> = probe_nodes
            .to_vec()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let dloss = d_loss_d_probes.to_vec();
        let mode = dc_mode(mode)?;
        let cfg = self.plan.config().clone();
        let (probe_values, grads, stats) = self
            .plan
            .solve_fixed_step_vjp(&corners, t_stop, n_steps, &probes, &dloss, &cfg, mode)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&probe_values));
        out.push(&f64_array(&grads));
        out.push(&JsValue::from_f64(stats.failed as f64));
        out.push(&JsValue::from_f64(stats.fallback_steps as f64));
        out.push(&JsValue::from_f64(stats.avg_newton_iters));
        out.push(&JsValue::from_f64(stats.max_residual));
        Ok(out)
    }

    /// Adaptive LTE integration. Returns
    /// `[times, [probe0, probe1, ...], acceptedSteps, rejectedSteps, iters]`.
    #[wasm_bindgen(js_name = solveAdaptive)]
    pub fn solve_adaptive(
        &self,
        params: &js_sys::Float64Array,
        t_stop: f64,
        probe_nodes: &js_sys::Uint32Array,
    ) -> Result<js_sys::Array> {
        let params = params.to_vec();
        let probes: Vec<usize> = probe_nodes
            .to_vec()
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let result = self
            .plan
            .solve_adaptive(&params, t_stop, &probes)
            .map_err(|e| invalid(e.to_string()))?;
        let probes_out = js_sys::Array::new();
        for values in &result.probes {
            probes_out.push(&f64_array(values));
        }
        let out = js_sys::Array::new();
        out.push(&f64_array(&result.times));
        out.push(&probes_out);
        out.push(&JsValue::from_f64(result.accepted_steps as f64));
        out.push(&JsValue::from_f64(result.rejected_steps as f64));
        out.push(&JsValue::from_f64(result.total_newton_iters as f64));
        Ok(out)
    }
}

// ----------------------------------------------------------------------
// compiled harmonic balance (periodic steady state)
// ----------------------------------------------------------------------

fn option_value(options: &Option<js_sys::Object>, key: &str) -> Result<Option<JsValue>> {
    let Some(options) = options else {
        return Ok(None);
    };
    let value = js_sys::Reflect::get(options, &JsValue::from_str(key))
        .map_err(|_| invalid(format!("cannot read options.{key}")))?;
    Ok(if value.is_undefined() || value.is_null() {
        None
    } else {
        Some(value)
    })
}

fn option_f64(options: &Option<js_sys::Object>, key: &str) -> Result<Option<f64>> {
    option_value(options, key)?
        .map(|value| {
            value
                .as_f64()
                .ok_or_else(|| invalid(format!("options.{key} must be a number")))
        })
        .transpose()
}

fn option_usize(options: &Option<js_sys::Object>, key: &str) -> Result<Option<usize>> {
    option_value(options, key)?
        .map(|value| {
            let number = value
                .as_f64()
                .ok_or_else(|| invalid(format!("options.{key} must be a non-negative integer")))?;
            if number < 0.0 || number.fract() != 0.0 {
                return Err(invalid(format!(
                    "options.{key} must be a non-negative integer"
                )));
            }
            Ok(number as usize)
        })
        .transpose()
}

fn option_bool(options: &Option<js_sys::Object>, key: &str) -> Result<Option<bool>> {
    option_value(options, key)?
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| invalid(format!("options.{key} must be a boolean")))
        })
        .transpose()
}

fn hb_solver(name: &str) -> Result<HbLinearSolver> {
    match name {
        "auto" => Ok(HbLinearSolver::Auto),
        "direct_sparse" | "direct" | "sparse" | "lu" => Ok(HbLinearSolver::DirectSparse),
        "gmres" => Ok(HbLinearSolver::Gmres),
        other => Err(invalid(format!(
            "linearSolver must be 'auto', 'direct_sparse' or 'gmres', got {other}"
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

pub(crate) fn hb_config(
    f0: f64,
    harmonics: usize,
    options: &Option<js_sys::Object>,
) -> Result<HbConfig> {
    if !f0.is_finite() || f0 <= 0.0 {
        return Err(invalid(format!("f0 must be finite and positive, got {f0}")));
    }
    if harmonics == 0 {
        return Err(invalid("harmonics must be at least 1"));
    }
    let mut config = HbConfig::new(f0, harmonics);
    if let Some(value) = option_usize(options, "nSamples")? {
        config.n_samples = Some(value);
    }
    if let Some(value) = option_value(options, "linearSolver")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.linearSolver must be a string"))?;
        config.linear_solver = hb_solver(&name)?;
    }
    if let Some(value) = option_usize(options, "maxIters")? {
        config.max_iters = value;
    }
    if let Some(value) = option_f64(options, "absTolV")? {
        config.abs_tol_v = value;
    }
    if let Some(value) = option_f64(options, "relTolV")? {
        config.rel_tol_v = value;
    }
    if let Some(value) = option_f64(options, "absTolI")? {
        config.abs_tol_i = value;
    }
    if let Some(value) = option_f64(options, "maxStepV")? {
        config.max_step_v = value;
    }
    if let Some(value) = option_f64(options, "gmin")? {
        config.gmin = value;
    }
    if let Some(value) = option_bool(options, "dcWarmStart")? {
        config.dc_warm_start = value;
    }
    if let Some(value) = option_bool(options, "enableContinuation")? {
        config.enable_continuation = value;
    }
    if let Some(value) = option_f64(options, "gmresTol")? {
        config.gmres_tol = value;
    }
    if let Some(value) = option_usize(options, "gmresMaxIters")? {
        config.gmres_max_iters = value;
    }
    if let Some(value) = option_value(options, "mode")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.mode must be a string"))?;
        config.simd = dc_mode(&name)?;
    }
    Ok(config)
}

/// Corner count of a cotangent-style buffer, as the Rust entry points infer
/// it: a whole number of `param_count` rows, else `aux_len / aux_unit`.
fn hb_infer_corners(
    corners: &[f64],
    n_params: usize,
    aux_len: usize,
    aux_unit: usize,
) -> Result<usize> {
    if n_params > 0 {
        if corners.len() % n_params != 0 {
            return Err(invalid(format!(
                "expected a whole number of {n_params}-value corner rows, got {}",
                corners.len()
            )));
        }
        Ok(corners.len() / n_params)
    } else if aux_unit > 0 && aux_len % aux_unit == 0 {
        Ok(aux_len / aux_unit)
    } else {
        Err(invalid(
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
) -> Result<()> {
    let k = plan.spectrum_len();
    if probe >= plan.unknowns() {
        return Err(invalid(format!(
            "probe {probe} is outside the {} MNA unknowns",
            plan.unknowns()
        )));
    }
    if harmonic > plan.num_harmonics() {
        return Err(invalid(format!(
            "harmonic {harmonic} exceeds the {} retained harmonics",
            plan.num_harmonics()
        )));
    }
    if spectrum.len() < (probe + 1) * k {
        return Err(invalid(format!(
            "spectrum needs {} values for probe {probe}, got {}",
            (probe + 1) * k,
            spectrum.len()
        )));
    }
    Ok(())
}

/// Full status of one batch from caller-sized per-corner arrays.
fn hb_aggregate(
    cases: usize,
    fallback_cases: usize,
    blocks: usize,
    iterations: Vec<usize>,
    residuals: Vec<f64>,
    converged: Vec<bool>,
) -> HbBatchResult {
    HbBatchResult::aggregate(
        cases,
        fallback_cases,
        blocks,
        &iterations,
        &residuals,
        &converged,
        true,
    )
}

/// `[converged, failed, fallbackCases, blocks, iterations, residuals,
/// convergedMask, maxResidual, avgIterations]`; the per-corner arrays are
/// empty on the adjoint entry points.
fn hb_stats(result: &HbBatchResult) -> js_sys::Array {
    let iterations: Vec<f64> = result.iterations.iter().map(|&i| i as f64).collect();
    let mask: Vec<u8> = result.converged_mask.iter().map(|&b| b as u8).collect();
    let out = js_sys::Array::new();
    out.push(&JsValue::from_f64(result.converged as f64));
    out.push(&JsValue::from_f64(result.failed as f64));
    out.push(&JsValue::from_f64(result.fallback_cases as f64));
    out.push(&JsValue::from_f64(result.blocks as f64));
    out.push(&f64_array(&iterations));
    out.push(&f64_array(&result.residuals));
    out.push(&js_sys::Uint8Array::from(&mask[..]));
    out.push(&JsValue::from_f64(result.max_residual));
    out.push(&JsValue::from_f64(result.avg_iterations));
    out
}

/// A compiled Harmonic Balance (periodic steady state) plan.
///
/// Batch C9's canonical Wasm name. `ZymHarmonicBalancePlan` is the same class
/// under the `Zym` + Rust-canonical-name spelling the rest of the surface
/// follows; both share one generated API (see `hb_plan_api!`).
#[wasm_bindgen]
pub struct ZymHbPlan {
    plan: HarmonicBalancePlan,
}

/// The `Zym` + Rust-canonical-name (`HarmonicBalancePlan`) spelling of
/// [`ZymHbPlan`].
#[wasm_bindgen]
pub struct ZymHarmonicBalancePlan {
    plan: HarmonicBalancePlan,
}

/// Emits the full plan surface for one Wasm class. Every method forwards to
/// the owned [`HarmonicBalancePlan`], so `ZymHbPlan` and
/// `ZymHarmonicBalancePlan` cannot drift apart.
macro_rules! hb_plan_api {
    ($ty:ty) => {
        #[wasm_bindgen]
        impl $ty {
            #[wasm_bindgen(getter)]
            pub fn unknowns(&self) -> usize {
                self.plan.unknowns()
            }

            /// Real coefficients per unknown, `K = 2H + 1`.
            #[wasm_bindgen(getter, js_name = spectrumLen)]
            pub fn spectrum_len(&self) -> usize {
                self.plan.spectrum_len()
            }

            #[wasm_bindgen(getter, js_name = numHarmonics)]
            pub fn num_harmonics(&self) -> usize {
                self.plan.num_harmonics()
            }

            #[wasm_bindgen(getter, js_name = numSamples)]
            pub fn num_samples(&self) -> usize {
                self.plan.num_samples()
            }

            #[wasm_bindgen(getter)]
            pub fn fundamental(&self) -> f64 {
                self.plan.fundamental()
            }

            /// Values per corner in a solution, `N * K`.
            #[wasm_bindgen(getter, js_name = solutionLen)]
            pub fn solution_len(&self) -> usize {
                self.plan.solution_len()
            }

            #[wasm_bindgen(getter, js_name = numParams)]
            pub fn num_params(&self) -> usize {
                self.plan.param_count()
            }

            #[wasm_bindgen(js_name = paramNames)]
            pub fn param_names(&self) -> js_sys::Array {
                let out = js_sys::Array::new();
                for name in self.plan.param_names() {
                    out.push(&JsValue::from_str(name));
                }
                out
            }

            #[wasm_bindgen(getter)]
            pub fn slots(&self) -> usize {
                self.plan.slots()
            }

            #[wasm_bindgen(getter)]
            pub fn fill(&self) -> usize {
                self.plan.fill()
            }

            /// `"direct_sparse"` or `"gmres"` (`"auto"` resolves at compile time).
            #[wasm_bindgen(getter, js_name = linearSolver)]
            pub fn linear_solver(&self) -> String {
                hb_solver_name(self.plan.linear_solver()).to_string()
            }

            #[wasm_bindgen(getter)]
            pub fn lanes(&self) -> usize {
                self.plan.lanes()
            }

            #[wasm_bindgen(getter, js_name = isMatrixFree)]
            pub fn is_matrix_free(&self) -> bool {
                self.plan.is_matrix_free()
            }

            #[wasm_bindgen(getter, js_name = numDevices)]
            pub fn num_devices(&self) -> usize {
                self.plan.device_count()
            }

            #[wasm_bindgen(getter, js_name = numCharges)]
            pub fn num_charges(&self) -> usize {
                self.plan.charge_count()
            }

            #[wasm_bindgen(getter, js_name = numWaveforms)]
            pub fn num_waveforms(&self) -> usize {
                self.plan.waveform_count()
            }

            #[wasm_bindgen(getter, js_name = timeStep)]
            pub fn time_step(&self) -> f64 {
                self.plan.time_step()
            }

            /// Writes the `numSamples` sample times of one period into `out`.
            #[wasm_bindgen(js_name = sampleTimesInto)]
            pub fn sample_times_into(&self, out: &js_sys::Float64Array) -> Result<()> {
                if (out.length() as usize) < self.plan.num_samples() {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        self.plan.num_samples(),
                        out.length()
                    )));
                }
                let mut values = out.to_vec();
                self.plan.sample_times_into(&mut values);
                out.copy_from(&values);
                Ok(())
            }

            /// Sample times `m / (M f0)` of one period.
            #[wasm_bindgen(js_name = sampleTimes)]
            pub fn sample_times(&self) -> js_sys::Float64Array {
                let mut out = vec![0.0f64; self.plan.num_samples()];
                self.plan.sample_times_into(&mut out);
                f64_array(&out)
            }

            /// Solves one periodic steady state and returns its dense spectrum
            /// (`solutionLen` values).
            #[wasm_bindgen(js_name = solveSingle)]
            pub fn solve_single(
                &self,
                params: &js_sys::Float64Array,
            ) -> Result<js_sys::Float64Array> {
                let solution = self
                    .plan
                    .solve_single(&params.to_vec())
                    .map_err(|e| invalid(e.to_string()))?;
                Ok(f64_array(&solution))
            }

            /// Zero-copy single solve into `out` (`solutionLen` values). Returns the
            /// status array of [`ZymHarmonicBalancePlan::solve_batch_into`].
            #[wasm_bindgen(js_name = solveSingleInto)]
            pub fn solve_single_into(
                &self,
                params: &js_sys::Float64Array,
                out: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                self.solve_batch_into_impl(params, 1, out)
            }

            /// Zero-copy batch solve: `corners` (`nCorners * numParams`) and `out`
            /// (`nCorners * solutionLen`) are caller-owned `Float64Array`s. Returns
            /// `[converged, failed, fallbackCases, blocks, iterations, residuals,
            /// convergedMask, maxResidual, avgIterations]`.
            #[wasm_bindgen(js_name = solveBatchInto)]
            pub fn solve_batch_into(
                &self,
                corners: &js_sys::Float64Array,
                n_corners: usize,
                out: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                self.solve_batch_into_impl(corners, n_corners, out)
            }

            fn solve_batch_into_impl(
                &self,
                corners: &js_sys::Float64Array,
                n_corners: usize,
                out: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let corners = corners.to_vec();
                if (out.length() as usize) < n_corners * self.plan.solution_len() {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        n_corners * self.plan.solution_len(),
                        out.length()
                    )));
                }
                let mut values = out.to_vec();
                let mut iterations = vec![0usize; n_corners];
                let mut residuals = vec![f64::INFINITY; n_corners];
                let mut converged = vec![false; n_corners];
                let fallback_cases = self
                    .plan
                    .solve_batch_into_with_status(
                        &corners,
                        n_corners,
                        &mut values,
                        &mut iterations,
                        &mut residuals,
                        &mut converged,
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                out.copy_from(&values);
                let result = hb_aggregate(
                    n_corners,
                    fallback_cases,
                    n_corners.div_ceil(self.plan.lanes()),
                    iterations,
                    residuals,
                    converged,
                );
                Ok(hb_stats(&result))
            }

            /// Allocating batch solve. Returns
            /// `[solutions, converged, failed, fallbackCases, blocks, iterations,
            /// residuals, convergedMask, maxResidual, avgIterations]`.
            #[wasm_bindgen(js_name = solveBatch)]
            pub fn solve_batch(
                &self,
                corners: &js_sys::Float64Array,
                n_corners: usize,
            ) -> Result<js_sys::Array> {
                let (values, result) = self
                    .plan
                    .solve_batch(&corners.to_vec(), n_corners)
                    .map_err(|e| invalid(e.to_string()))?;
                let out = js_sys::Array::new();
                out.push(&f64_array(&values));
                for entry in hb_stats(&result).iter() {
                    out.push(&entry);
                }
                Ok(out)
            }

            /// Warm-started 1-D RF sweep into a caller-owned `out`
            /// (`sweepValues.length * solutionLen`). Returns the status array of
            /// [`ZymHarmonicBalancePlan::solve_batch_into`].
            #[wasm_bindgen(js_name = solveSweepInto)]
            pub fn solve_sweep_into(
                &self,
                param_index: usize,
                sweep_values: &js_sys::Float64Array,
                base_params: &js_sys::Float64Array,
                out: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let sweep = sweep_values.to_vec();
                let n_cases = sweep.len();
                if (out.length() as usize) < n_cases * self.plan.solution_len() {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        n_cases * self.plan.solution_len(),
                        out.length()
                    )));
                }
                let mut values = out.to_vec();
                // The JS floor keeps the per-corner status (the zero-copy
                // Rust entry point deliberately drops it); going through
                // `solve_sweep_into_with_status` also writes the spectra into
                // the caller's view exactly once.
                let mut iterations = vec![0usize; n_cases];
                let mut residuals = vec![f64::INFINITY; n_cases];
                let mut converged = vec![false; n_cases];
                let result = self
                    .plan
                    .solve_sweep_into_with_status(
                        param_index,
                        &sweep,
                        &base_params.to_vec(),
                        &mut values,
                        &mut iterations,
                        &mut residuals,
                        &mut converged,
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                out.copy_from(&values);
                Ok(hb_stats(&result))
            }

            /// Allocating warm-started RF sweep. Returns
            /// `[solutions, ...status]`.
            #[wasm_bindgen(js_name = solveSweep)]
            pub fn solve_sweep(
                &self,
                param_index: usize,
                sweep_values: &js_sys::Float64Array,
                base_params: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let (values, result) = self
                    .plan
                    .solve_sweep(param_index, &sweep_values.to_vec(), &base_params.to_vec())
                    .map_err(|e| invalid(e.to_string()))?;
                let out = js_sys::Array::new();
                out.push(&f64_array(&values));
                for entry in hb_stats(&result).iter() {
                    out.push(&entry);
                }
                Ok(out)
            }

            /// Exact frequency-domain adjoint VJP into caller-owned arrays (zero
            /// copy). `probes` lists MNA unknowns, `dLoss` is
            /// `nCorners * (probes.length * spectrumLen)` cotangents in the packed
            /// `[c0, c1, s1, ..., cH, sH]` order; `outProbes` receives the probe
            /// spectra and `outParamGrads` the gradients
            /// (`nCorners * numParams`). The corner count is inferred from
            /// `corners`. Returns the status array (per-corner arrays empty; a corner
            /// that did not converge gets NaN rows).
            #[wasm_bindgen(js_name = solveBatchVjpInto)]
            pub fn solve_batch_vjp_into(
                &self,
                corners: &js_sys::Float64Array,
                probes: &js_sys::Uint32Array,
                d_loss: &js_sys::Float64Array,
                out_probes: &js_sys::Float64Array,
                out_param_grads: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let probes = read_probe_nodes(probes);
                let n_params = self.plan.param_count();
                let n_probek = probes.len() * self.plan.spectrum_len();
                let n_corners = hb_infer_corners(
                    &corners.to_vec(),
                    n_params,
                    d_loss.length() as usize,
                    n_probek,
                )?;
                if (d_loss.length() as usize) < n_corners * n_probek {
                    return Err(invalid(format!(
                        "dLoss needs {} values, got {}",
                        n_corners * n_probek,
                        d_loss.length()
                    )));
                }
                if (out_probes.length() as usize) < n_corners * n_probek {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        n_corners * n_probek,
                        out_probes.length()
                    )));
                }
                if (out_param_grads.length() as usize) < n_corners * n_params {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        n_corners * n_params,
                        out_param_grads.length()
                    )));
                }
                let mut probes_out = out_probes.to_vec();
                let mut grads = out_param_grads.to_vec();
                let result = self
                    .plan
                    .solve_batch_vjp_into(
                        &corners.to_vec(),
                        &probes,
                        &d_loss.to_vec(),
                        &mut probes_out,
                        &mut grads,
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                out_probes.copy_from(&probes_out);
                out_param_grads.copy_from(&grads);
                Ok(hb_stats(&result))
            }

            /// Allocating adjoint VJP. Returns
            /// `[probes, paramGrads, converged, failed]`.
            #[wasm_bindgen(js_name = solveBatchVjp)]
            pub fn solve_batch_vjp(
                &self,
                corners: &js_sys::Float64Array,
                probes: &js_sys::Uint32Array,
                d_loss: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let (probes_out, grads, result) = self
                    .plan
                    .solve_batch_vjp(
                        &corners.to_vec(),
                        &read_probe_nodes(probes),
                        &d_loss.to_vec(),
                    )
                    .map_err(|e| invalid(e.to_string()))?;
                let out = js_sys::Array::new();
                out.push(&f64_array(&probes_out));
                out.push(&f64_array(&grads));
                out.push(&JsValue::from_f64(result.converged as f64));
                out.push(&JsValue::from_f64(result.failed as f64));
                Ok(out)
            }

            /// Exact full probe Jacobian `dX_probe / dp` into caller-owned arrays
            /// (zero copy). `outProbes` is `nCorners * probes.length * spectrumLen`;
            /// `outSensitivities` is `[corner][probe * spectrumLen][param]`. The
            /// corner count is inferred from `outProbes.length`.
            #[wasm_bindgen(js_name = solveBatchSensitivitiesInto)]
            pub fn solve_batch_sensitivities_into(
                &self,
                corners: &js_sys::Float64Array,
                probes: &js_sys::Uint32Array,
                out_probes: &js_sys::Float64Array,
                out_sensitivities: &js_sys::Float64Array,
            ) -> Result<js_sys::Array> {
                let corners = corners.to_vec();
                let probes = read_probe_nodes(probes);
                let n_params = self.plan.param_count();
                let n_probek = probes.len() * self.plan.spectrum_len();
                let n_corners =
                    hb_infer_corners(&corners, n_params, out_probes.length() as usize, n_probek)?;
                if (out_sensitivities.length() as usize) < n_corners * n_probek * n_params {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        n_corners * n_probek * n_params,
                        out_sensitivities.length()
                    )));
                }
                let mut probes_out = out_probes.to_vec();
                let mut sens = out_sensitivities.to_vec();
                let result = self
                    .plan
                    .solve_batch_sensitivities_into(&corners, &probes, &mut probes_out, &mut sens)
                    .map_err(|e| invalid(e.to_string()))?;
                out_probes.copy_from(&probes_out);
                out_sensitivities.copy_from(&sens);
                Ok(hb_stats(&result))
            }

            /// Allocating full probe Jacobian. Returns
            /// `[probes, sensitivities, converged, failed]`.
            #[wasm_bindgen(js_name = solveBatchSensitivities)]
            pub fn solve_batch_sensitivities(
                &self,
                corners: &js_sys::Float64Array,
                probes: &js_sys::Uint32Array,
            ) -> Result<js_sys::Array> {
                let (probes_out, sens, result) = self
                    .plan
                    .solve_batch_sensitivities(&corners.to_vec(), &read_probe_nodes(probes))
                    .map_err(|e| invalid(e.to_string()))?;
                let out = js_sys::Array::new();
                out.push(&f64_array(&probes_out));
                out.push(&f64_array(&sens));
                out.push(&JsValue::from_f64(result.converged as f64));
                out.push(&JsValue::from_f64(result.failed as f64));
                Ok(out)
            }

            /// Magnitude and phase (radians) of `harmonic` of MNA unknown `probe`:
            /// `[magnitude, phase]`.
            #[wasm_bindgen(js_name = harmonicMagPhase)]
            pub fn harmonic_mag_phase(
                &self,
                spectrum: &js_sys::Float64Array,
                probe: usize,
                harmonic: usize,
            ) -> Result<js_sys::Array> {
                let spectrum = spectrum.to_vec();
                hb_check_spectrum(&self.plan, &spectrum, probe, harmonic)?;
                let (magnitude, phase) = self.plan.harmonic_mag_phase(&spectrum, probe, harmonic);
                let out = js_sys::Array::new();
                out.push(&JsValue::from_f64(magnitude));
                out.push(&JsValue::from_f64(phase));
                Ok(out)
            }

            /// Harmonic magnitude in dBm across `rLoad` ohms (default 50).
            #[wasm_bindgen(js_name = harmonicDbm)]
            pub fn harmonic_dbm(
                &self,
                spectrum: &js_sys::Float64Array,
                probe: usize,
                harmonic: usize,
                r_load: Option<f64>,
            ) -> Result<f64> {
                let spectrum = spectrum.to_vec();
                hb_check_spectrum(&self.plan, &spectrum, probe, harmonic)?;
                Ok(self
                    .plan
                    .harmonic_dbm(&spectrum, probe, harmonic, r_load.unwrap_or(50.0)))
            }

            /// Total harmonic distortion of MNA unknown `probe` (NaN without a
            /// fundamental).
            #[wasm_bindgen(js_name = thd)]
            pub fn thd(&self, spectrum: &js_sys::Float64Array, probe: usize) -> Result<f64> {
                let spectrum = spectrum.to_vec();
                hb_check_spectrum(&self.plan, &spectrum, probe, self.plan.num_harmonics())?;
                Ok(self.plan.thd(&spectrum, probe))
            }

            /// Reconstructs one period of `probe` into `out` (`numSamples` values).
            #[wasm_bindgen(js_name = reconstructWaveformInto)]
            pub fn reconstruct_waveform_into(
                &self,
                spectrum: &js_sys::Float64Array,
                probe: usize,
                out: &js_sys::Float64Array,
            ) -> Result<()> {
                let spectrum = spectrum.to_vec();
                hb_check_spectrum(&self.plan, &spectrum, probe, 0)?;
                if (out.length() as usize) < self.plan.num_samples() {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        self.plan.num_samples(),
                        out.length()
                    )));
                }
                let mut values = out.to_vec();
                self.plan
                    .reconstruct_waveform_into(&spectrum, probe, &mut values);
                out.copy_from(&values);
                Ok(())
            }

            /// Reconstructs one period of `probe` (`numSamples` values).
            #[wasm_bindgen(js_name = reconstructWaveform)]
            pub fn reconstruct_waveform(
                &self,
                spectrum: &js_sys::Float64Array,
                probe: usize,
            ) -> Result<js_sys::Float64Array> {
                let spectrum = spectrum.to_vec();
                hb_check_spectrum(&self.plan, &spectrum, probe, 0)?;
                let mut out = vec![0.0f64; self.plan.num_samples()];
                self.plan
                    .reconstruct_waveform_into(&spectrum, probe, &mut out);
                Ok(f64_array(&out))
            }

            /// Writes the Harmonic Balance residual `R(X; p)` of one spectrum into
            /// `out` (`solutionLen` values).
            #[wasm_bindgen(js_name = residualInto)]
            pub fn residual_into(
                &self,
                spectrum: &js_sys::Float64Array,
                params: &js_sys::Float64Array,
                out: &js_sys::Float64Array,
            ) -> Result<()> {
                if (out.length() as usize) < self.plan.solution_len() {
                    return Err(invalid(format!(
                        "output buffer needs {} entries, got {}",
                        self.plan.solution_len(),
                        out.length()
                    )));
                }
                let mut values = out.to_vec();
                self.plan
                    .residual_into(&spectrum.to_vec(), &params.to_vec(), &mut values)
                    .map_err(|e| invalid(e.to_string()))?;
                out.copy_from(&values);
                Ok(())
            }

            /// `||R(X; p)||_inf` of one spectrum.
            #[wasm_bindgen(js_name = residualInfNorm)]
            pub fn residual_inf_norm(
                &self,
                spectrum: &js_sys::Float64Array,
                params: &js_sys::Float64Array,
            ) -> Result<f64> {
                self.plan
                    .residual_inf_norm(&spectrum.to_vec(), &params.to_vec())
                    .map_err(|e| invalid(e.to_string()))
            }
        }
    };
}

hb_plan_api!(ZymHbPlan);
hb_plan_api!(ZymHarmonicBalancePlan);

fn js_set_prop(obj: &js_sys::Object, key: &str, value: &JsValue) -> Result<()> {
    js_sys::Reflect::set(obj, &JsValue::from_str(key), value)
        .map_err(|_| invalid(format!("cannot set property '{key}'")))?;
    Ok(())
}

/// Compiled Harmonic Balance Periodic AC (HB-PAC) plan.
pub(crate) fn wasm_two_tone_truncation(
    kind: Option<&str>,
    order: Option<usize>,
    h1: Option<usize>,
    h2: Option<usize>,
) -> Result<TwoToneTruncation> {
    match kind.unwrap_or("diamond").to_ascii_lowercase().as_str() {
        "diamond" => Ok(TwoToneTruncation::Diamond {
            order: order.unwrap_or(5),
        }),
        "box" => Ok(TwoToneTruncation::Box {
            h1: h1.or(order).unwrap_or(7),
            h2: h2.unwrap_or(3),
        }),
        other => Err(invalid(format!(
            "truncation must be 'diamond' or 'box', got {other}"
        ))),
    }
}

fn wasm_tone_elem(
    ctx: &Arc<CtxState>,
    net: &mut NonlinearNetlist,
    value: &JsValue,
    what: &str,
) -> Result<ElemValue> {
    if let Some(name) = value.as_string() {
        let sym = net.param(&name);
        return Ok(ElemValue::Sym(sym));
    }
    if let Some(expr) = borrow(value) {
        if !Arc::ptr_eq(&expr.ctx, ctx) {
            return Err(invalid(format!("{what} must belong to this ZymContext")));
        }
        let src = ctx.read()?;
        if let Ok(sym) = expr_symbol(&src, expr.id) {
            let name = src.symbols.name(sym).to_string();
            drop(src);
            return Ok(ElemValue::Sym(net.param(&name)));
        }
        let copied = net
            .arena()
            .copy_expr_from(&src, expr.id, RegionKind::Base)
            .ok_or_else(|| invalid(format!("{what} could not be copied into netlist")))?;
        return Ok(ElemValue::Expr(copied));
    }
    elem_value(ctx, value, what)
}

pub(crate) fn parse_wasm_two_tone_sources(
    ctx: &Arc<CtxState>,
    net: &mut NonlinearNetlist,
    arr: &js_sys::Array,
) -> Result<Vec<TwoToneSource>> {
    let mut out = Vec::with_capacity(arr.length() as usize);
    for i in 0..arr.length() {
        let entry = arr.get(i);
        let item = js_sys::Array::from(&entry);
        let len = item.length();
        if len != 4 && len != 5 {
            return Err(invalid(
                "each toneSources entry must be [sourceIdx, k1, k2, cosAmp, sinAmp?]",
            ));
        }
        let source_idx =
            item.get(0)
                .as_f64()
                .ok_or_else(|| invalid("tone sourceIdx must be numeric"))? as usize;
        let k1 = item
            .get(1)
            .as_f64()
            .ok_or_else(|| invalid("tone k1 must be numeric"))? as isize;
        let k2 = item
            .get(2)
            .as_f64()
            .ok_or_else(|| invalid("tone k2 must be numeric"))? as isize;
        let cos_amp = wasm_tone_elem(ctx, net, &item.get(3), "cosAmp")?;
        let sin_amp = if len == 5 {
            wasm_tone_elem(ctx, net, &item.get(4), "sinAmp")?
        } else {
            ElemValue::Numeric(0.0)
        };
        out.push(TwoToneSource::new(source_idx, k1, k2, cos_amp, sin_amp));
    }
    Ok(out)
}

pub(crate) fn wasm_two_tone_hb_config(
    f1: f64,
    f2: f64,
    truncation: TwoToneTruncation,
    tone_sources: Vec<TwoToneSource>,
    options: &Option<js_sys::Object>,
) -> Result<TwoToneHbConfig> {
    if !f1.is_finite() || f1 <= 0.0 || !f2.is_finite() || f2 <= 0.0 {
        return Err(invalid("f1 and f2 must be finite and positive"));
    }
    let mut cfg = TwoToneHbConfig::new(f1, f2, truncation).with_tone_sources(tone_sources);
    if let Some(v) = option_usize(options, "nSamples1")? {
        cfg.n_samples_1 = Some(v);
    }
    if let Some(v) = option_usize(options, "nSamples2")? {
        cfg.n_samples_2 = Some(v);
    }
    if let Some(v) = option_usize(options, "maxIters")? {
        cfg.max_iters = v;
    }
    if let Some(v) = option_f64(options, "absTolV")? {
        cfg.abs_tol_v = v;
    }
    if let Some(v) = option_f64(options, "relTolV")? {
        cfg.rel_tol_v = v;
    }
    if let Some(v) = option_f64(options, "absTolI")? {
        cfg.abs_tol_i = v;
    }
    if let Some(v) = option_f64(options, "maxStepV")? {
        cfg.max_step_v = v;
    }
    if let Some(v) = option_f64(options, "gmin")? {
        cfg.gmin = v;
    }
    if let Some(v) = option_bool(options, "dcWarmStart")? {
        cfg.dc_warm_start = v;
    }
    if let Some(v) = option_bool(options, "enableContinuation")? {
        cfg.enable_continuation = v;
    }
    if let Some(v) = option_usize(options, "gmresRestart")? {
        cfg.gmres_restart = v;
    }
    if let Some(v) = option_f64(options, "gmresTol")? {
        cfg.gmres_tol = v;
    }
    if let Some(v) = option_usize(options, "gmresMaxIters")? {
        cfg.gmres_max_iters = v;
    }
    if let Some(value) = option_value(options, "mode")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.mode must be a string"))?;
        cfg.simd = dc_mode(&name)?;
    }
    Ok(cfg)
}

fn two_tone_stats_js(result: &TwoToneBatchResult) -> js_sys::Array {
    let iterations: Vec<f64> = result.iterations.iter().map(|&i| i as f64).collect();
    let mask: Vec<u8> = result.converged_mask.iter().map(|&b| b as u8).collect();
    let out = js_sys::Array::new();
    out.push(&JsValue::from_f64(result.converged as f64));
    out.push(&JsValue::from_f64(result.failed as f64));
    out.push(&JsValue::from_f64(result.fallback_cases as f64));
    out.push(&JsValue::from_f64(result.blocks as f64));
    out.push(&f64_array(&iterations));
    out.push(&f64_array(&result.residuals));
    out.push(&js_sys::Uint8Array::from(&mask[..]));
    out.push(&JsValue::from_f64(result.max_residual));
    out.push(&JsValue::from_f64(result.avg_iterations));
    out
}

fn imd3_report_js(report: Imd3Report) -> Result<js_sys::Object> {
    let obj = js_sys::Object::new();
    let set = |k: &str, v: f64| -> Result<()> {
        js_sys::Reflect::set(&obj, &JsValue::from_str(k), &JsValue::from_f64(v))
            .map_err(|_| invalid("failed to set IMD3 report property"))?;
        Ok(())
    };
    set("pFund1Dbm", report.p_fund1_dbm)?;
    set("pFund2Dbm", report.p_fund2_dbm)?;
    set("pIm3LowDbm", report.p_im3_low_dbm)?;
    set("pIm3HighDbm", report.p_im3_high_dbm)?;
    set("im3Dbc", report.im3_dbc)?;
    set("oip3Dbm", report.oip3_dbm)?;
    set("iip3Dbm", report.iip3_dbm)?;
    Ok(obj)
}

/// Compiled Two-Tone Harmonic Balance plan (`Diamond` / `Box`, matrix-free GMRES,
/// and exact `O(1)` adjoints).
#[wasm_bindgen]
pub struct ZymTwoToneHbPlan {
    pub(crate) plan: TwoToneHbPlan,
}

impl ZymTwoToneHbPlan {
    pub fn from_raw_native(plan: TwoToneHbPlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &TwoToneHbPlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymTwoToneHbPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter, js_name = spectrumLen)]
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[wasm_bindgen(getter, js_name = totalUnknowns)]
    pub fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[wasm_bindgen(getter, js_name = numTones)]
    pub fn num_tones(&self) -> usize {
        self.plan.num_tones()
    }

    #[wasm_bindgen(js_name = sampleShape)]
    pub fn sample_shape(&self) -> js_sys::Array {
        let (m1, m2) = self.plan.sample_shape();
        let arr = js_sys::Array::new();
        arr.push(&JsValue::from_f64(m1 as f64));
        arr.push(&JsValue::from_f64(m2 as f64));
        arr
    }

    #[wasm_bindgen(getter, js_name = numSamples)]
    pub fn num_samples(&self) -> usize {
        self.plan.num_samples()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[wasm_bindgen(js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.param_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    #[wasm_bindgen(js_name = solveSingle)]
    pub fn solve_single(&self, params: &js_sys::Float64Array) -> Result<js_sys::Float64Array> {
        let spec = self
            .plan
            .solve_single(&params.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&spec))
    }

    #[wasm_bindgen(js_name = solveBatch)]
    pub fn solve_batch(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
    ) -> Result<js_sys::Array> {
        let (vals, result) = self
            .plan
            .solve_batch(&corners.to_vec(), n_corners)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&vals));
        out.push(&two_tone_stats_js(&result));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveSweep)]
    pub fn solve_sweep(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
    ) -> Result<js_sys::Array> {
        let mut vals = vec![0.0; n_corners * self.plan.total_unknowns()];
        let result = self
            .plan
            .solve_sweep_into(&corners.to_vec(), n_corners, &mut vals)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&vals));
        out.push(&two_tone_stats_js(&result));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveBatchVjp)]
    pub fn solve_batch_vjp(
        &self,
        corners: &js_sys::Float64Array,
        probes: &js_sys::Uint32Array,
        d_loss: &js_sys::Float64Array,
    ) -> Result<js_sys::Array> {
        let (probes_out, grads, result) = self
            .plan
            .solve_batch_vjp(
                &corners.to_vec(),
                &read_probe_nodes(probes),
                &d_loss.to_vec(),
            )
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&probes_out));
        out.push(&f64_array(&grads));
        out.push(&JsValue::from_f64(result.converged as f64));
        out.push(&JsValue::from_f64(result.failed as f64));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveVjpFromSpectrum)]
    pub fn solve_vjp_from_spectrum(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        solutions: &js_sys::Float64Array,
        d_loss_full: &js_sys::Float64Array,
    ) -> Result<js_sys::Float64Array> {
        let mut grads = vec![0.0; n_corners * self.plan.param_count()];
        self.plan
            .solve_vjp_from_spectrum_into(
                &corners.to_vec(),
                n_corners,
                &solutions.to_vec(),
                &d_loss_full.to_vec(),
                &mut grads,
            )
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&grads))
    }

    #[wasm_bindgen(js_name = toneMagPhase)]
    pub fn tone_mag_phase(
        &self,
        spectrum: &js_sys::Float64Array,
        probe: usize,
        k1: isize,
        k2: isize,
    ) -> Result<js_sys::Array> {
        let (mag, phase) = self
            .plan
            .tone_mag_phase(&spectrum.to_vec(), probe, k1, k2)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&JsValue::from_f64(mag));
        out.push(&JsValue::from_f64(phase));
        Ok(out)
    }

    #[wasm_bindgen(js_name = tonePowerDbm)]
    pub fn tone_power_dbm(
        &self,
        spectrum: &js_sys::Float64Array,
        probe: usize,
        k1: isize,
        k2: isize,
        r_load: Option<f64>,
    ) -> Result<f64> {
        self.plan
            .tone_power_dbm(&spectrum.to_vec(), probe, k1, k2, r_load.unwrap_or(50.0))
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = imd3Metrics)]
    pub fn imd3_metrics(
        &self,
        spectrum: &js_sys::Float64Array,
        probe: usize,
        r_load: Option<f64>,
        pin_dbm: Option<f64>,
    ) -> Result<js_sys::Object> {
        let rep = self
            .plan
            .imd3_metrics(
                &spectrum.to_vec(),
                probe,
                r_load.unwrap_or(50.0),
                pin_dbm.unwrap_or(0.0),
            )
            .map_err(|e| invalid(e.to_string()))?;
        imd3_report_js(rep)
    }

    #[wasm_bindgen(js_name = imd3Cotangent)]
    pub fn imd3_cotangent(
        &self,
        spectrum: &js_sys::Float64Array,
        probe: usize,
    ) -> Result<js_sys::Float64Array> {
        let mut out = vec![0.0; self.plan.total_unknowns()];
        self.plan
            .imd3_cotangent_into(&spectrum.to_vec(), probe, &mut out)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&out))
    }

    #[wasm_bindgen(js_name = oip3Cotangent)]
    pub fn oip3_cotangent(
        &self,
        spectrum: &js_sys::Float64Array,
        probe: usize,
    ) -> Result<js_sys::Float64Array> {
        let mut out = vec![0.0; self.plan.total_unknowns()];
        self.plan
            .oip3_cotangent_into(&spectrum.to_vec(), probe, &mut out)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&out))
    }
}

fn wasm_shooting_linear_solver(name: &str) -> Result<ShootingLinearSolver> {
    match name.to_ascii_lowercase().as_str() {
        "auto" => Ok(ShootingLinearSolver::Auto),
        "direct" | "direct_monodromy" | "monodromy" => Ok(ShootingLinearSolver::DirectMonodromy),
        "gmres" | "matrix_free" => Ok(ShootingLinearSolver::Gmres),
        _ => Err(invalid(format!(
            "options.linearSolver must be 'auto', 'direct_monodromy' or 'gmres', got {name}"
        ))),
    }
}

pub(crate) fn wasm_shooting_pss_config(
    period: f64,
    options: &Option<js_sys::Object>,
) -> Result<ShootingPssConfig> {
    let mut cfg = ShootingPssConfig::new(period);
    if let Some(v) = option_usize(options, "stepsPerPeriod")? {
        cfg.steps_per_period = v;
    }
    if let Some(v) = option_usize(options, "minEdgeSteps")? {
        cfg.min_edge_steps = v;
    }
    if let Some(value) = option_value(options, "extraBreakpoints")? {
        let arr = js_sys::Array::from(&value);
        let mut bps = Vec::with_capacity(arr.length() as usize);
        for item in arr.iter() {
            let bp = item
                .as_f64()
                .ok_or_else(|| invalid("options.extraBreakpoints entries must be numbers"))?;
            bps.push(bp);
        }
        cfg.extra_breakpoints = bps;
    }
    if let Some(value) = option_value(options, "method")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.method must be a string"))?;
        cfg.method = transient_method(&name)?;
    }
    if let Some(v) = option_usize(options, "rannacherSteps")? {
        cfg.rannacher_steps = v;
    }
    if let Some(v) = option_usize(options, "preShootCycles")? {
        cfg.pre_shoot_cycles = v;
    }
    if let Some(v) = option_usize(options, "maxShootingIters")? {
        cfg.max_shooting_iters = v;
    }
    if let Some(v) = option_f64(options, "absTolV")? {
        cfg.abs_tol_v = v;
    }
    if let Some(v) = option_f64(options, "relTolV")? {
        cfg.rel_tol_v = v;
    }
    if let Some(v) = option_usize(options, "stepMaxNewtonIters")? {
        cfg.step_max_newton_iters = v;
    }
    if let Some(v) = option_f64(options, "stepAbsTolI")? {
        cfg.step_abs_tol_i = v;
    }
    if let Some(v) = option_f64(options, "gmin")? {
        cfg.gmin = v;
    }
    if let Some(v) = option_bool(options, "dcWarmStart")? {
        cfg.dc_warm_start = v;
    }
    if let Some(value) = option_value(options, "linearSolver")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.linearSolver must be a string"))?;
        cfg.linear_solver = wasm_shooting_linear_solver(&name)?;
    }
    if let Some(v) = option_usize(options, "gmresRestart")? {
        cfg.gmres_restart = v;
    }
    if let Some(v) = option_f64(options, "gmresTol")? {
        cfg.gmres_tol = v;
    }
    if let Some(v) = option_usize(options, "gmresMaxIters")? {
        cfg.gmres_max_iters = v;
    }
    if let Some(value) = option_value(options, "mode")? {
        let name = value
            .as_string()
            .ok_or_else(|| invalid("options.mode must be a string"))?;
        cfg.simd = dc_mode(&name)?;
    }
    Ok(cfg)
}

fn shooting_result_js(res: &ShootingPssResult) -> Result<js_sys::Object> {
    let obj = js_sys::Object::new();
    set_field(&obj, "converged", &JsValue::from_bool(res.converged));
    set_field(
        &obj,
        "shootingIters",
        &JsValue::from_f64(res.shooting_iters as f64),
    );
    set_field(&obj, "residualInf", &JsValue::from_f64(res.residual_inf));
    set_field(
        &obj,
        "gmresIters",
        &JsValue::from_f64(res.gmres_iters as f64),
    );
    set_field(
        &obj,
        "floquetSpectralRadius",
        &res.floquet_spectral_radius
            .map_or(JsValue::NULL, JsValue::from_f64),
    );
    Ok(obj)
}

fn shooting_batch_js(res: &ShootingBatchResult) -> js_sys::Object {
    let obj = js_sys::Object::new();
    set_field(&obj, "corners", &JsValue::from_f64(res.corners as f64));
    set_field(&obj, "converged", &JsValue::from_f64(res.converged as f64));
    set_field(&obj, "failed", &JsValue::from_f64(res.failed as f64));
    set_field(
        &obj,
        "maxResidualInf",
        &JsValue::from_f64(res.max_residual_inf),
    );
    set_field(
        &obj,
        "totalShootingIters",
        &JsValue::from_f64(res.total_shooting_iters as f64),
    );
    obj
}

fn shooting_power_metrics_js(m: ShootingPowerMetrics) -> js_sys::Object {
    let obj = js_sys::Object::new();
    set_field(&obj, "mean", &JsValue::from_f64(m.mean));
    set_field(&obj, "rms", &JsValue::from_f64(m.rms));
    set_field(&obj, "min", &JsValue::from_f64(m.min));
    set_field(&obj, "max", &JsValue::from_f64(m.max));
    set_field(&obj, "ripplePp", &JsValue::from_f64(m.ripple_pp));
    obj
}

/// Compiled Breakpoint-Aligned Shooting Periodic Steady State (`ShootingPssPlan`) solver
/// with Floquet stability multipliers and exact `O(1)` discrete periodic adjoints.
#[wasm_bindgen]
pub struct ZymShootingPssPlan {
    pub(crate) plan: ShootingPssPlan,
}

impl ZymShootingPssPlan {
    pub fn from_raw_native(plan: ShootingPssPlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &ShootingPssPlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymShootingPssPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter, js_name = numSteps)]
    pub fn num_steps(&self) -> usize {
        self.plan.num_steps()
    }

    #[wasm_bindgen(getter, js_name = numPoints)]
    pub fn num_points(&self) -> usize {
        self.plan.num_points()
    }

    #[wasm_bindgen(getter, js_name = trajLen)]
    pub fn traj_len(&self) -> usize {
        self.plan.traj_len()
    }

    #[wasm_bindgen(getter)]
    pub fn period(&self) -> f64 {
        self.plan.period()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.num_params()
    }

    #[wasm_bindgen(getter, js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.param_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = isMatrixFree)]
    pub fn is_matrix_free(&self) -> bool {
        self.plan.is_matrix_free()
    }

    #[wasm_bindgen(js_name = timeGrid)]
    pub fn time_grid(&self) -> js_sys::Float64Array {
        f64_array(self.plan.time_grid())
    }

    #[wasm_bindgen]
    pub fn breakpoints(&self) -> js_sys::Float64Array {
        f64_array(self.plan.breakpoints())
    }

    #[wasm_bindgen(js_name = quadWeights)]
    pub fn quad_weights(&self) -> js_sys::Float64Array {
        f64_array(self.plan.quad_weights())
    }

    #[wasm_bindgen(js_name = solveSingle)]
    pub fn solve_single(&self, params: Option<js_sys::Float64Array>) -> Result<js_sys::Array> {
        let p = match params {
            Some(arr) => arr.to_vec(),
            None => vec![0.0; self.plan.num_params()],
        };
        let (traj, res) = self
            .plan
            .solve_single(&p)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&traj));
        out.push(&shooting_result_js(&res)?.into());
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveBatch)]
    pub fn solve_batch(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
    ) -> Result<js_sys::Array> {
        let mut trajs = vec![0.0; n_corners * self.plan.traj_len()];
        let res = self
            .plan
            .solve_batch_into(&corners.to_vec(), n_corners, &mut trajs)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&trajs));
        out.push(&shooting_batch_js(&res));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveSweep)]
    pub fn solve_sweep(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
    ) -> Result<js_sys::Array> {
        let mut trajs = vec![0.0; n_corners * self.plan.traj_len()];
        let res = self
            .plan
            .solve_sweep_into(&corners.to_vec(), n_corners, &mut trajs)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&trajs));
        out.push(&shooting_batch_js(&res));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveVjp)]
    pub fn solve_vjp(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        d_loss_traj: &js_sys::Float64Array,
    ) -> Result<js_sys::Array> {
        let mut trajs = vec![0.0; n_corners * self.plan.traj_len()];
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        let res = self
            .plan
            .solve_vjp_into(
                &corners.to_vec(),
                n_corners,
                &d_loss_traj.to_vec(),
                &mut trajs,
                &mut grads,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&trajs));
        out.push(&f64_array(&grads));
        out.push(&shooting_batch_js(&res));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveVjpFromTraj)]
    pub fn solve_vjp_from_traj(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        trajs: &js_sys::Float64Array,
        d_loss_traj: &js_sys::Float64Array,
    ) -> Result<js_sys::Float64Array> {
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        self.plan
            .solve_vjp_from_traj_into(
                &corners.to_vec(),
                n_corners,
                &trajs.to_vec(),
                &d_loss_traj.to_vec(),
                &mut grads,
            )
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&grads))
    }

    #[wasm_bindgen(js_name = floquetMultipliers)]
    pub fn floquet_multipliers(
        &self,
        params: &js_sys::Float64Array,
        x0: &js_sys::Float64Array,
    ) -> Result<js_sys::Float64Array> {
        let eigs = self
            .plan
            .floquet_multipliers(&params.to_vec(), &x0.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        let mut flat = Vec::with_capacity(eigs.len() * 2);
        for (re, im) in eigs {
            flat.push(re);
            flat.push(im);
        }
        Ok(f64_array(&flat))
    }

    #[wasm_bindgen(js_name = floquetSpectralRadius)]
    pub fn floquet_spectral_radius(
        &self,
        params: &js_sys::Float64Array,
        x0: &js_sys::Float64Array,
    ) -> Result<f64> {
        let eigs = self
            .plan
            .floquet_multipliers(&params.to_vec(), &x0.to_vec())
            .map_err(|e| invalid(e.to_string()))?;
        Ok(eigs
            .iter()
            .map(|(re, im)| re.hypot(*im))
            .fold(0.0_f64, f64::max))
    }

    #[wasm_bindgen(js_name = periodMean)]
    pub fn period_mean(&self, traj: &js_sys::Float64Array, probe: usize) -> Result<f64> {
        self.plan
            .period_mean(&traj.to_vec(), probe)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = periodRms)]
    pub fn period_rms(&self, traj: &js_sys::Float64Array, probe: usize) -> Result<f64> {
        self.plan
            .period_rms(&traj.to_vec(), probe)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = periodRipplePp)]
    pub fn period_ripple_pp(&self, traj: &js_sys::Float64Array, probe: usize) -> Result<f64> {
        self.plan
            .period_ripple_pp(&traj.to_vec(), probe)
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = smoothRipplePp)]
    pub fn smooth_ripple_pp(
        &self,
        traj: &js_sys::Float64Array,
        probe: usize,
        beta: Option<f64>,
    ) -> Result<f64> {
        self.plan
            .smooth_ripple_pp(&traj.to_vec(), probe, beta.unwrap_or(50.0))
            .map_err(|e| invalid(e.to_string()))
    }

    #[wasm_bindgen(js_name = periodMetrics)]
    pub fn period_metrics(
        &self,
        traj: &js_sys::Float64Array,
        probe: usize,
    ) -> Result<js_sys::Object> {
        let m = self
            .plan
            .period_metrics(&traj.to_vec(), probe)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(shooting_power_metrics_js(m))
    }

    #[wasm_bindgen(js_name = smoothRippleCotangent)]
    pub fn smooth_ripple_cotangent(
        &self,
        traj: &js_sys::Float64Array,
        probe: usize,
        beta: Option<f64>,
    ) -> Result<js_sys::Float64Array> {
        let mut cot = vec![0.0; self.plan.traj_len()];
        self.plan
            .smooth_ripple_cotangent_into(&traj.to_vec(), probe, beta.unwrap_or(50.0), &mut cot)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(f64_array(&cot))
    }
}

/// Compiled Harmonic Balance Periodic AC (HB-PAC) plan.
#[wasm_bindgen]
pub struct ZymHbPacPlan {
    pub(crate) plan: HbPacPlan,
}

impl ZymHbPacPlan {
    pub fn from_raw_native(plan: HbPacPlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &HbPacPlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymHbPacPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter)]
    pub fn harmonics(&self) -> usize {
        self.plan.num_harmonics()
    }

    #[wasm_bindgen(getter, js_name = spectrumLen)]
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[wasm_bindgen(getter, js_name = numProbes)]
    pub fn num_probes(&self) -> usize {
        self.plan.probe_count()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.param_names().len()
    }

    #[wasm_bindgen(getter, js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.param_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(js_name = solvePac)]
    pub fn solve_pac(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        input_sideband: Option<isize>,
    ) -> Result<JsValue> {
        let len = freqs_hz.len() * self.plan.probe_count() * self.plan.spectrum_len();
        let mut re = vec![0.0; len];
        let mut im = vec![0.0; len];
        match input_sideband {
            Some(sb) => self
                .plan
                .solve_pac_with_sideband_into(params, freqs_hz, sb, &mut re, &mut im),
            None => self.plan.solve_pac_into(params, freqs_hz, &mut re, &mut im),
        }
        .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "re", &f64_array(&re).into())?;
        js_set_prop(&obj, "im", &f64_array(&im).into())?;
        Ok(obj.into())
    }

    #[wasm_bindgen(js_name = solvePacVjp)]
    pub fn solve_pac_vjp(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        cot_re: &[f64],
        cot_im: &[f64],
        input_sideband: Option<isize>,
    ) -> Result<JsValue> {
        let len = freqs_hz.len() * self.plan.probe_count() * self.plan.spectrum_len();
        let mut re = vec![0.0; len];
        let mut im = vec![0.0; len];
        let mut grads = vec![0.0; self.plan.param_names().len()];
        match input_sideband {
            Some(sb) => self.plan.solve_pac_vjp_with_sideband_into(
                params, freqs_hz, sb, cot_re, cot_im, &mut re, &mut im, &mut grads,
            ),
            None => self.plan.solve_pac_vjp_into(
                params, freqs_hz, cot_re, cot_im, &mut re, &mut im, &mut grads,
            ),
        }
        .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "re", &f64_array(&re).into())?;
        js_set_prop(&obj, "im", &f64_array(&im).into())?;
        js_set_prop(&obj, "grads", &f64_array(&grads).into())?;
        Ok(obj.into())
    }
}

/// Compiled Autonomous Oscillator Periodic Steady-State (PSS) plan.
#[wasm_bindgen]
pub struct ZymAutonomousHbPlan {
    plan: AutonomousHbPlan,
}

#[wasm_bindgen]
impl ZymAutonomousHbPlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter)]
    pub fn harmonics(&self) -> usize {
        self.plan.harmonics()
    }

    #[wasm_bindgen(getter, js_name = spectrumLen)]
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[wasm_bindgen(getter, js_name = totalUnknowns)]
    pub fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.n_params()
    }

    #[wasm_bindgen(getter, js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.param_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(js_name = solveSingle)]
    pub fn solve_single(&self, params: &[f64]) -> Result<JsValue> {
        let res = self
            .plan
            .solve_single(params)
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "fOscHz", &JsValue::from_f64(res.f_osc_hz))?;
        js_set_prop(&obj, "omega0", &JsValue::from_f64(res.omega0))?;
        js_set_prop(&obj, "spectrum", &f64_array(&res.spectrum).into())?;
        js_set_prop(
            &obj,
            "phaseUnknown",
            &JsValue::from_f64(res.phase_unknown as f64),
        )?;
        js_set_prop(
            &obj,
            "iterations",
            &JsValue::from_f64(res.iterations as f64),
        )?;
        js_set_prop(&obj, "residualInf", &JsValue::from_f64(res.residual_inf))?;
        js_set_prop(&obj, "converged", &JsValue::from_bool(res.converged))?;
        Ok(obj.into())
    }

    #[wasm_bindgen(js_name = solveFreqGrad)]
    pub fn solve_freq_grad(&self, params: &[f64]) -> Result<JsValue> {
        let mut spectrum = vec![0.0; self.plan.total_unknowns()];
        let mut grads = vec![0.0; self.plan.n_params()];
        let s = self
            .plan
            .solve_freq_grad_into(params, &mut spectrum, &mut grads)
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "fOscHz", &JsValue::from_f64(s.f_osc_hz))?;
        js_set_prop(&obj, "omega0", &JsValue::from_f64(s.omega0))?;
        js_set_prop(&obj, "spectrum", &f64_array(&spectrum).into())?;
        js_set_prop(&obj, "grads", &f64_array(&grads).into())?;
        js_set_prop(
            &obj,
            "phaseUnknown",
            &JsValue::from_f64(s.phase_unknown as f64),
        )?;
        js_set_prop(&obj, "iterations", &JsValue::from_f64(s.iterations as f64))?;
        js_set_prop(&obj, "residualInf", &JsValue::from_f64(s.residual_inf))?;
        js_set_prop(&obj, "converged", &JsValue::from_bool(s.converged))?;
        Ok(obj.into())
    }
}

/// Compiled driven cyclostationary HB-PNOISE plan.
#[wasm_bindgen]
pub struct ZymHbPnoisePlan {
    pub(crate) plan: HbPnoisePlan,
}

impl ZymHbPnoisePlan {
    pub fn from_raw_native(plan: HbPnoisePlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &HbPnoisePlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymHbPnoisePlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter)]
    pub fn harmonics(&self) -> usize {
        self.plan.num_harmonics()
    }

    #[wasm_bindgen(getter, js_name = spectrumLen)]
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[wasm_bindgen(getter, js_name = numNoiseSources)]
    pub fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[wasm_bindgen(js_name = deviceNames)]
    pub fn device_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.device_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.param_count()
    }

    #[wasm_bindgen(getter, js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.param_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(js_name = solvePnoise)]
    pub fn solve_pnoise(&self, params: &[f64], freqs_hz: &[f64]) -> Result<JsValue> {
        let res = self
            .plan
            .solve_single(params, freqs_hz)
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "outPsd", &f64_array(&res.out_psd).into())?;
        js_set_prop(&obj, "outRms", &JsValue::from_f64(res.out_rms))?;
        js_set_prop(&obj, "nfSsbDb", &f64_array(&res.nf_ssb_db).into())?;
        js_set_prop(&obj, "nfDsbDb", &f64_array(&res.nf_dsb_db).into())?;
        js_set_prop(&obj, "gainRe", &f64_array(&res.gain_re).into())?;
        js_set_prop(&obj, "gainIm", &f64_array(&res.gain_im).into())?;
        js_set_prop(&obj, "devicePsd", &f64_array(&res.device_psd).into())?;
        Ok(obj.into())
    }

    #[wasm_bindgen(js_name = solvePnoiseVjp)]
    pub fn solve_pnoise_vjp(
        &self,
        params: &[f64],
        freqs_hz: &[f64],
        psd_cot: &[f64],
        rms_cot: Option<f64>,
        nf_ssb_db_cot: Option<Vec<f64>>,
        nf_dsb_db_cot: Option<Vec<f64>>,
    ) -> Result<JsValue> {
        let nf = freqs_hz.len();
        let mut out_psd = vec![0.0; nf];
        let mut out_ssb = vec![0.0; nf];
        let mut out_dsb = vec![0.0; nf];
        let mut grads = vec![0.0; self.plan.param_count()];
        let rms = self
            .plan
            .solve_pnoise_vjp_into(
                params,
                freqs_hz,
                psd_cot,
                rms_cot.unwrap_or(0.0),
                nf_ssb_db_cot.as_deref(),
                nf_dsb_db_cot.as_deref(),
                &mut out_psd,
                &mut out_ssb,
                &mut out_dsb,
                &mut grads,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "outPsd", &f64_array(&out_psd).into())?;
        js_set_prop(&obj, "outRms", &JsValue::from_f64(rms))?;
        js_set_prop(&obj, "nfSsbDb", &f64_array(&out_ssb).into())?;
        js_set_prop(&obj, "nfDsbDb", &f64_array(&out_dsb).into())?;
        js_set_prop(&obj, "grads", &f64_array(&grads).into())?;
        Ok(obj.into())
    }
}

/// Compiled Autonomous Oscillator PPV Phase-Noise plan.
#[wasm_bindgen]
pub struct ZymAutonomousPnoisePlan {
    pub(crate) plan: AutonomousPnoisePlan,
}

impl ZymAutonomousPnoisePlan {
    pub fn from_raw_native(plan: AutonomousPnoisePlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &AutonomousPnoisePlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymAutonomousPnoisePlan {
    #[wasm_bindgen(getter)]
    pub fn unknowns(&self) -> usize {
        self.plan.unknowns()
    }

    #[wasm_bindgen(getter)]
    pub fn harmonics(&self) -> usize {
        self.plan.harmonics()
    }

    #[wasm_bindgen(getter, js_name = spectrumLen)]
    pub fn spectrum_len(&self) -> usize {
        self.plan.spectrum_len()
    }

    #[wasm_bindgen(getter, js_name = totalUnknowns)]
    pub fn total_unknowns(&self) -> usize {
        self.plan.total_unknowns()
    }

    #[wasm_bindgen(getter, js_name = numNoiseSources)]
    pub fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[wasm_bindgen(js_name = deviceNames)]
    pub fn device_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.device_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.n_params()
    }

    #[wasm_bindgen(getter, js_name = paramNames)]
    pub fn param_names(&self) -> js_sys::Array {
        let arr = js_sys::Array::new();
        for name in self.plan.param_names() {
            arr.push(&JsValue::from_str(name));
        }
        arr
    }

    #[wasm_bindgen(js_name = solveSingle)]
    pub fn solve_single(&self, params: &[f64], offsets_hz: &[f64]) -> Result<JsValue> {
        let res = self
            .plan
            .solve_single(params, offsets_hz)
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "fOscHz", &JsValue::from_f64(res.summary.hb.f_osc_hz))?;
        js_set_prop(&obj, "omega0", &JsValue::from_f64(res.summary.hb.omega0))?;
        js_set_prop(
            &obj,
            "converged",
            &JsValue::from_bool(res.summary.hb.converged),
        )?;
        js_set_prop(&obj, "ppvNormC", &JsValue::from_f64(res.summary.ppv_norm_c))?;
        js_set_prop(
            &obj,
            "fCorner1f3Hz",
            &JsValue::from_f64(res.summary.f_corner_1f3_hz),
        )?;
        js_set_prop(&obj, "pDcW", &JsValue::from_f64(res.summary.p_dc_w))?;
        js_set_prop(
            &obj,
            "ppvNullResidual",
            &JsValue::from_f64(res.summary.ppv_null_residual),
        )?;
        js_set_prop(
            &obj,
            "biorthoError",
            &JsValue::from_f64(res.summary.biortho_error),
        )?;
        js_set_prop(&obj, "spectrum", &f64_array(&res.spectrum).into())?;
        js_set_prop(&obj, "pnLinear", &f64_array(&res.pn_linear).into())?;
        js_set_prop(&obj, "dbcPerHz", &f64_array(&res.dbc_per_hz).into())?;
        js_set_prop(
            &obj,
            "whiteDbcPerHz",
            &f64_array(&res.white_dbc_per_hz).into(),
        )?;
        js_set_prop(
            &obj,
            "flickerDbcPerHz",
            &f64_array(&res.flicker_dbc_per_hz).into(),
        )?;
        js_set_prop(&obj, "fomDb", &f64_array(&res.fom_db).into())?;
        js_set_prop(&obj, "devicePn", &f64_array(&res.device_pn).into())?;
        Ok(obj.into())
    }

    #[wasm_bindgen(js_name = solvePnoiseVjp)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_pnoise_vjp(
        &self,
        params: &[f64],
        offsets_hz: &[f64],
        pn_linear_cot: &[f64],
        dbc_cot: Option<Vec<f64>>,
        fom_cot: Option<Vec<f64>>,
        f_osc_cot: Option<f64>,
    ) -> Result<JsValue> {
        let noff = offsets_hz.len();
        let mut spectrum = vec![0.0; self.plan.total_unknowns()];
        let mut pn_linear = vec![0.0; noff];
        let mut dbc = vec![0.0; noff];
        let mut fom = vec![0.0; noff];
        let mut grads = vec![0.0; self.plan.n_params()];
        let s = self
            .plan
            .solve_pnoise_vjp_into(
                params,
                offsets_hz,
                pn_linear_cot,
                dbc_cot.as_deref(),
                fom_cot.as_deref(),
                f_osc_cot.unwrap_or(0.0),
                None,
                &mut spectrum,
                &mut pn_linear,
                &mut dbc,
                &mut fom,
                &mut grads,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let obj = js_sys::Object::new();
        js_set_prop(&obj, "fOscHz", &JsValue::from_f64(s.hb.f_osc_hz))?;
        js_set_prop(&obj, "converged", &JsValue::from_bool(s.hb.converged))?;
        js_set_prop(&obj, "ppvNormC", &JsValue::from_f64(s.ppv_norm_c))?;
        js_set_prop(&obj, "fCorner1f3Hz", &JsValue::from_f64(s.f_corner_1f3_hz))?;
        js_set_prop(&obj, "pDcW", &JsValue::from_f64(s.p_dc_w))?;
        js_set_prop(&obj, "spectrum", &f64_array(&spectrum).into())?;
        js_set_prop(&obj, "pnLinear", &f64_array(&pn_linear).into())?;
        js_set_prop(&obj, "dbcPerHz", &f64_array(&dbc).into())?;
        js_set_prop(&obj, "fomDb", &f64_array(&fom).into())?;
        js_set_prop(&obj, "grads", &f64_array(&grads).into())?;
        Ok(obj.into())
    }
}

// ----------------------------------------------------------------------
// SPICE frontend
// ----------------------------------------------------------------------

/// A parsed SPICE `.cir` deck.
#[wasm_bindgen]
pub struct ZymSpiceCircuit {
    title: String,
    net: Option<NonlinearNetlist>,
    node_map: Vec<(String, NodeId)>,
    param_defaults: Vec<(String, f64)>,
    initial_conditions: Vec<(NodeId, f64)>,
    analyses: Vec<zym_circuit::spice::SpiceAnalysis>,
}

#[wasm_bindgen]
impl ZymSpiceCircuit {
    #[wasm_bindgen(getter)]
    pub fn title(&self) -> String {
        self.title.clone()
    }

    /// The flattened netlist.
    ///
    /// The netlist is moved out of the parsed circuit, so access it once
    /// (`const net = circuit.netlist`). Metadata stays available afterwards.
    #[wasm_bindgen(getter)]
    pub fn netlist(&mut self) -> Result<ZymNonlinearNetlist> {
        let net = self.net.take().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        Ok(ZymNonlinearNetlist {
            ctx: crate::context::global_state(),
            net,
        })
    }

    #[wasm_bindgen(js_name = takeNetlist)]
    pub fn take_netlist(&mut self) -> Result<ZymNonlinearNetlist> {
        self.netlist()
    }

    #[wasm_bindgen(getter, js_name = numNodes)]
    pub fn num_nodes(&self) -> usize {
        self.node_map.len()
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.param_defaults.len()
    }

    #[wasm_bindgen(js_name = nodeId)]
    pub fn node_id(&self, name: &str) -> Result<u32> {
        let key = name.trim().to_ascii_lowercase();
        if key == "0" || key == "gnd" {
            return Ok(0);
        }
        self.node_map
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, id)| id.0)
            .ok_or_else(|| invalid(format!("unknown node '{name}'")))
    }

    #[wasm_bindgen(js_name = nodeNames)]
    pub fn node_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for (name, _) in &self.node_map {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    /// `[[name, default], ...]` aligned with the netlist parameter order.
    #[wasm_bindgen(js_name = paramDefaults)]
    pub fn param_defaults(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for (name, value) in &self.param_defaults {
            let pair = js_sys::Array::new();
            pair.push(&JsValue::from_str(name));
            pair.push(&JsValue::from_f64(*value));
            out.push(&pair);
        }
        out
    }

    #[wasm_bindgen(js_name = paramDefault)]
    pub fn param_default(&self, name: &str) -> Option<f64> {
        let key = name.trim().to_ascii_lowercase();
        self.param_defaults
            .iter()
            .find(|(n, _)| *n == key)
            .map(|&(_, value)| value)
    }

    #[wasm_bindgen(js_name = initialConditions)]
    pub fn initial_conditions(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for &(node, value) in &self.initial_conditions {
            let pair = js_sys::Array::new();
            pair.push(&JsValue::from_f64(node.0 as f64));
            pair.push(&JsValue::from_f64(value));
            out.push(&pair);
        }
        out
    }

    #[wasm_bindgen(js_name = analyses)]
    pub fn analyses(&self) -> js_sys::Array {
        use zym_circuit::spice::SpiceAnalysis;
        let out = js_sys::Array::new();
        for analysis in &self.analyses {
            let entry = js_sys::Array::new();
            match analysis {
                SpiceAnalysis::Op => {
                    entry.push(&JsValue::from_str("op"));
                }
                SpiceAnalysis::Dc {
                    source,
                    start,
                    stop,
                    step,
                } => {
                    entry.push(&JsValue::from_str("dc"));
                    entry.push(&JsValue::from_str(source));
                    entry.push(&JsValue::from_f64(*start));
                    entry.push(&JsValue::from_f64(*stop));
                    entry.push(&JsValue::from_f64(*step));
                }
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
                    entry.push(&JsValue::from_str("ac"));
                    entry.push(&JsValue::from_str(kind));
                    entry.push(&JsValue::from_f64(*n_points as f64));
                    entry.push(&JsValue::from_f64(*f_start));
                    entry.push(&JsValue::from_f64(*f_stop));
                }
                SpiceAnalysis::Tran {
                    t_step,
                    t_stop,
                    t_start,
                    uic,
                } => {
                    entry.push(&JsValue::from_str("tran"));
                    entry.push(&JsValue::from_f64(*t_step));
                    entry.push(&JsValue::from_f64(*t_stop));
                    entry.push(&JsValue::from_f64(*t_start));
                    entry.push(&JsValue::from_bool(*uic));
                }
                SpiceAnalysis::Hb { f0, harmonics } => {
                    entry.push(&JsValue::from_str("hb"));
                    entry.push(&JsValue::from_f64(*f0));
                    entry.push(&JsValue::from_f64(*harmonics as f64));
                }
                SpiceAnalysis::Hb2 { f1, f2, truncation } => {
                    entry.push(&JsValue::from_str("hb2"));
                    entry.push(&JsValue::from_f64(*f1));
                    entry.push(&JsValue::from_f64(*f2));
                    match truncation {
                        TwoToneTruncation::Diamond { order } => {
                            entry.push(&JsValue::from_str("diamond"));
                            entry.push(&JsValue::from_f64(*order as f64));
                        }
                        TwoToneTruncation::Box { h1, h2 } => {
                            entry.push(&JsValue::from_str("box"));
                            entry.push(&JsValue::from_f64(*h1 as f64));
                            entry.push(&JsValue::from_f64(*h2 as f64));
                        }
                    }
                }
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
                    entry.push(&JsValue::from_str("hbpac"));
                    entry.push(&JsValue::from_f64(*f0));
                    entry.push(&JsValue::from_f64(*harmonics as f64));
                    entry.push(&JsValue::from_str(kind));
                    entry.push(&JsValue::from_f64(*n_points as f64));
                    entry.push(&JsValue::from_f64(*f_start));
                    entry.push(&JsValue::from_f64(*f_stop));
                    entry
                        .push(&input_source.map_or(JsValue::NULL, |s| JsValue::from_f64(s as f64)));
                    entry.push(&JsValue::from_f64(*input_sideband as f64));
                }
                SpiceAnalysis::Pss {
                    f0_hint,
                    harmonics,
                    phase_node,
                } => {
                    entry.push(&JsValue::from_str("pss"));
                    entry.push(&JsValue::from_f64(*f0_hint));
                    entry.push(&JsValue::from_f64(*harmonics as f64));
                    entry
                        .push(&phase_node.map_or(JsValue::NULL, |n| JsValue::from_f64(n.0 as f64)));
                }
                SpiceAnalysis::ShootingPss {
                    period,
                    steps_per_period,
                } => {
                    entry.push(&JsValue::from_str("shooting_pss"));
                    entry.push(&JsValue::from_f64(*period));
                    entry.push(
                        &steps_per_period.map_or(JsValue::NULL, |s| JsValue::from_f64(s as f64)),
                    );
                }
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
                    entry.push(&JsValue::from_str("pnoise"));
                    entry.push(&JsValue::from_bool(*autonomous));
                    entry.push(&JsValue::from_f64(out_p.0 as f64));
                    entry.push(&JsValue::from_f64(out_n.0 as f64));
                    entry.push(&JsValue::from_f64(*output_sideband as f64));
                    entry
                        .push(&input_source.map_or(JsValue::NULL, |s| JsValue::from_f64(s as f64)));
                    entry.push(&JsValue::from_f64(*input_sideband as f64));
                    entry.push(
                        &image_sideband.map_or(JsValue::NULL, |s| JsValue::from_f64(s as f64)),
                    );
                    entry.push(&r_source.map_or(JsValue::NULL, JsValue::from_f64));
                    entry.push(&JsValue::from_str(kind));
                    entry.push(&JsValue::from_f64(*n_points as f64));
                    entry.push(&JsValue::from_f64(*f_start));
                    entry.push(&JsValue::from_f64(*f_stop));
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
                    entry.push(&JsValue::from_str("noise"));
                    entry.push(&JsValue::from_f64(out_p.0 as f64));
                    entry.push(&JsValue::from_f64(out_n.0 as f64));
                    entry.push(&JsValue::from_f64(*input_source as f64));
                    entry.push(&JsValue::from_str(kind));
                    entry.push(&JsValue::from_f64(*n_points as f64));
                    entry.push(&JsValue::from_f64(*f_start));
                    entry.push(&JsValue::from_f64(*f_stop));
                }
            }
            out.push(&entry);
        }
        out
    }

    /// The deck's `.hb f0 nharm` directive, if any.
    fn hb_analysis(&self) -> Option<(f64, usize)> {
        self.analyses.iter().find_map(|analysis| match analysis {
            zym_circuit::spice::SpiceAnalysis::Hb { f0, harmonics } => Some((*f0, *harmonics)),
            _ => None,
        })
    }

    /// Compiles the coupled DC→AC total-derivative adjoint plan.
    #[wasm_bindgen(js_name = compileDcAcAdjointPlan)]
    pub fn compile_dc_ac_adjoint_plan(
        &self,
        probes: &js_sys::Uint32Array,
    ) -> Result<ZymCoupledDcAcAdjointPlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let probes: Vec<NodeId> = probes.to_vec().into_iter().map(NodeId).collect();
        let plan = net
            .compile_dc_ac_adjoint_plan(&probes)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymCoupledDcAcAdjointPlan { plan })
    }

    /// Compiles the Harmonic Balance plan without moving the netlist out.
    /// `f0` and `harmonics` default to the deck's `.hb f0 nharm` directive.
    #[wasm_bindgen(js_name = compileHbPlan)]
    pub fn compile_hb_plan(
        &self,
        f0: Option<f64>,
        harmonics: Option<usize>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let deck = self.hb_analysis();
        let need_directive = || {
            invalid(
                "compileHbPlan needs f0 and harmonics, or a `.hb f0 nharm` directive in the deck",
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
        let config = hb_config(f0, harmonics, &options)?;
        let plan =
            HarmonicBalancePlan::compile(net, &config).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPlan { plan })
    }

    /// [`ZymHbPlan`] under the `Zym` + Rust-canonical-name spelling.
    #[wasm_bindgen(js_name = compileHarmonicBalancePlan)]
    pub fn compile_harmonic_balance_plan(
        &self,
        f0: Option<f64>,
        harmonics: Option<usize>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHarmonicBalancePlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let deck = self.hb_analysis();
        let need_directive = || {
            invalid(
                "compileHarmonicBalancePlan needs f0 and harmonics, or a `.hb f0 nharm` directive in the deck",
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
        let config = hb_config(f0, harmonics, &options)?;
        let plan =
            HarmonicBalancePlan::compile(net, &config).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHarmonicBalancePlan { plan })
    }

    #[wasm_bindgen(js_name = compileTwoToneHbPlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_two_tone_hb_plan(
        &mut self,
        f1: Option<f64>,
        f2: Option<f64>,
        truncation: Option<String>,
        order: Option<usize>,
        h1: Option<usize>,
        h2: Option<usize>,
        tone_sources: Option<js_sys::Array>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymTwoToneHbPlan> {
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Hb2 { f1, f2, truncation } => {
                Some((*f1, *f2, *truncation))
            }
            _ => None,
        });
        let (f1_val, f2_val, trunc_def) = match (f1, f2, deck) {
            (Some(a), Some(b), _) => (
                a,
                b,
                deck.map_or(TwoToneTruncation::Diamond { order: 5 }, |d| d.2),
            ),
            (None, None, Some(d)) => d,
            (Some(a), None, Some(d)) => (a, d.1, d.2),
            (None, Some(b), Some(d)) => (d.0, b, d.2),
            _ => {
                return Err(invalid(
                    "compileTwoToneHbPlan needs f1 and f2, or a `.hb2` directive",
                ))
            }
        };
        let trunc = match (truncation.as_deref(), order, h1, h2) {
            (None, None, None, None) => trunc_def,
            (Some(k), ord, hh1, hh2) => wasm_two_tone_truncation(Some(k), ord, hh1, hh2)?,
            (None, Some(ord), None, None) => TwoToneTruncation::Diamond { order: ord },
            (None, _, Some(hh1), Some(hh2)) => TwoToneTruncation::Box { h1: hh1, h2: hh2 },
            _ => {
                return Err(invalid(
                    "pass both h1 and h2 for Box truncation, or truncation='diamond'/'box'",
                ))
            }
        };
        let net = self.net.as_mut().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let ctx = crate::context::global_state();
        let sources = match tone_sources {
            Some(arr) => parse_wasm_two_tone_sources(&ctx, net, &arr)?,
            None => Vec::new(),
        };
        let cfg = wasm_two_tone_hb_config(f1_val, f2_val, trunc, sources, &options)?;
        let plan = TwoToneHbPlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymTwoToneHbPlan { plan })
    }

    #[wasm_bindgen(js_name = compileShootingPssPlan)]
    pub fn compile_shooting_pss_plan(
        &self,
        period: Option<f64>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymShootingPssPlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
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
                return Err(invalid(
                    "compileShootingPssPlan needs period or a `.shooting` / `.pss ... shooting` directive",
                ))
            }
        };
        let mut cfg = wasm_shooting_pss_config(period_val, &options)?;
        if option_usize(&options, "stepsPerPeriod")?.is_none() {
            if let Some((_, Some(steps))) = deck {
                cfg.steps_per_period = steps;
            }
        }
        let plan = ShootingPssPlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymShootingPssPlan { plan })
    }

    #[wasm_bindgen(js_name = compileHbPacPlan)]
    pub fn compile_hb_pac_plan(
        &self,
        probes: &[u32],
        f0: Option<f64>,
        harmonics: Option<usize>,
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPacPlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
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
                return Err(invalid(
                    "compileHbPacPlan needs f0 and harmonics or a `.hbpac` directive",
                ))
            }
        };
        let hb = hb_config(f0_val, harm_val, &options)?;
        let probe_vec: Vec<usize> = probes.iter().map(|&p| p as usize).collect();
        let mut cfg = HbPacConfig::new(f0_val, harm_val, probe_vec)
            .with_input_sideband(input_sideband.unwrap_or(sb_def));
        if let Some(src) = input_source.or(src_def) {
            cfg = cfg.with_input_source(src);
        }
        cfg.hb = hb;
        let plan = HbPacPlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPacPlan { plan })
    }

    #[wasm_bindgen(js_name = compileAutonomousHbPlan)]
    pub fn compile_autonomous_hb_plan(
        &self,
        f0_hint: Option<f64>,
        harmonics: Option<usize>,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: Option<usize>,
        kick_node: Option<u32>,
        kick_v: Option<f64>,
    ) -> Result<ZymAutonomousHbPlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Pss {
                f0_hint,
                harmonics,
                phase_node,
            } => {
                let pu = phase_node.and_then(|nid| net.net().node_unknown(nid).map(|u| u as u32));
                Some((*f0_hint, *harmonics, pu))
            }
            _ => None,
        });
        let (f0_val, harm_val, pu_def) = match (f0_hint, harmonics, deck) {
            (Some(f), Some(h), _) => (f, h, None),
            (None, None, Some(d)) => d,
            (Some(f), None, Some(d)) => (f, d.1, d.2),
            (None, Some(h), Some(d)) => (d.0, h, d.2),
            _ => {
                return Err(invalid(
                    "compileAutonomousHbPlan needs f0Hint and harmonics or a `.pss` directive",
                ))
            }
        };
        let mut cfg = AutonomousHbConfig::new(f0_val, harm_val);
        cfg.phase_unknown = phase_unknown.or(pu_def);
        cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps: n_steps.unwrap_or(4096),
            kick_node,
            kick_v: kick_v.unwrap_or(5.0e-3),
        };
        let plan = AutonomousHbPlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymAutonomousHbPlan { plan })
    }

    #[wasm_bindgen(js_name = pnoiseFrequencies)]
    pub fn pnoise_frequencies(&self) -> Option<js_sys::Float64Array> {
        let c = zym_circuit::spice::SpiceCircuit {
            title: String::new(),
            netlist: NonlinearNetlist::new(),
            node_map: Vec::new(),
            param_defaults: Vec::new(),
            initial_conditions: Vec::new(),
            analyses: self.analyses.clone(),
        };
        c.pnoise_frequencies().map(|v| f64_array(&v))
    }

    #[wasm_bindgen(js_name = compileHbPnoisePlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_hb_pnoise_plan(
        &self,
        out_p: Option<u32>,
        out_n: Option<u32>,
        f0: Option<f64>,
        harmonics: Option<usize>,
        output_sideband: Option<isize>,
        input_source: Option<usize>,
        input_sideband: Option<isize>,
        image_sideband: Option<isize>,
        r_source: Option<f64>,
        temp_k: Option<f64>,
        f_floor: Option<f64>,
        options: Option<js_sys::Object>,
    ) -> Result<ZymHbPnoisePlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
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
                return Err(invalid(
                    "compileHbPnoisePlan needs f0 and harmonics or `.hb`/`.hbpac`",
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
        let hb = hb_config(f0_val, harm_val, &options)?;
        let mut cfg = HbPnoiseConfig::new(
            f0_val,
            harm_val,
            out_p.map_or(op_def, NodeId),
            out_n.map_or(on_def, NodeId),
        )
        .with_hb_config(hb)
        .with_output_sideband(output_sideband.unwrap_or(osb_def))
        .with_temp_k(temp_k.unwrap_or(300.15))
        .with_f_floor(f_floor.unwrap_or(1e-3));
        cfg.input_source = input_source.or(isrc_def);
        cfg.input_sideband = input_sideband.unwrap_or(isb_def);
        cfg.image_sideband = image_sideband.or(imgsb_def);
        cfg.r_source = r_source.or(rs_def);
        let plan = HbPnoisePlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymHbPnoisePlan { plan })
    }

    #[wasm_bindgen(js_name = compileAutonomousPnoisePlan)]
    #[allow(clippy::too_many_arguments)]
    pub fn compile_autonomous_pnoise_plan(
        &self,
        f0_hint: Option<f64>,
        harmonics: Option<usize>,
        phase_unknown: Option<u32>,
        t_stop: Option<f64>,
        n_steps: Option<usize>,
        kick_node: Option<u32>,
        kick_v: Option<f64>,
        temp_k: Option<f64>,
        f_floor: Option<f64>,
    ) -> Result<ZymAutonomousPnoisePlan> {
        let net = self.net.as_ref().ok_or_else(|| {
            invalid("SpiceCircuit.netlist has already been taken; parse the deck again")
        })?;
        let deck = self.analyses.iter().find_map(|a| match a {
            zym_circuit::spice::SpiceAnalysis::Pss {
                f0_hint,
                harmonics,
                phase_node,
            } => {
                let pu = phase_node.and_then(|nid| net.net().node_unknown(nid).map(|u| u as u32));
                Some((*f0_hint, *harmonics, pu))
            }
            _ => None,
        });
        let (f0_val, harm_val, pu_def) =
            match (f0_hint, harmonics, deck) {
                (Some(f), Some(h), _) => (f, h, None),
                (None, None, Some(d)) => d,
                (Some(f), None, Some(d)) => (f, d.1, d.2),
                (None, Some(h), Some(d)) => (d.0, h, d.2),
                _ => return Err(invalid(
                    "compileAutonomousPnoisePlan needs f0Hint and harmonics or a `.pss` directive",
                )),
            };
        let mut auto_cfg = AutonomousHbConfig::new(f0_val, harm_val);
        auto_cfg.phase_unknown = phase_unknown.or(pu_def);
        auto_cfg.startup = AutoStartup::TransientFft {
            t_stop,
            n_steps: n_steps.unwrap_or(4096),
            kick_node,
            kick_v: kick_v.unwrap_or(5.0e-3),
        };
        let cfg = AutonomousPnoiseConfig::from_auto_config(auto_cfg)
            .with_temp_k(temp_k.unwrap_or(300.15))
            .with_f_floor(f_floor.unwrap_or(1e-3));
        let plan = AutonomousPnoisePlan::compile(net, &cfg).map_err(|e| invalid(e.to_string()))?;
        Ok(ZymAutonomousPnoisePlan { plan })
    }
}

/// Parses a SPICE `.cir` deck into a [`ZymSpiceCircuit`].
#[wasm_bindgen(js_name = parseSpice)]
pub fn parse_spice(
    text: &str,
    symbolic_params: Option<js_sys::Array>,
    temp_k: Option<f64>,
) -> Result<ZymSpiceCircuit> {
    let mut symbolic = Vec::new();
    if let Some(params) = symbolic_params {
        for value in params.iter() {
            let Some(name) = value.as_string() else {
                return Err(invalid("symbolicParams must be an array of names"));
            };
            symbolic.push(name);
        }
    }
    let config = zym_circuit::spice::SpiceParseConfig {
        symbolic_params: symbolic,
        temp_k: temp_k.unwrap_or(300.15),
        ..Default::default()
    };
    let circuit =
        zym_circuit::spice::parse_spice(text, &config).map_err(|e| invalid(e.to_string()))?;
    Ok(ZymSpiceCircuit {
        title: circuit.title,
        net: Some(circuit.netlist),
        node_map: circuit.node_map,
        param_defaults: circuit.param_defaults,
        initial_conditions: circuit.initial_conditions,
        analyses: circuit.analyses,
    })
}

// ----------------------------------------------------------------------
// NoisePlan
// ----------------------------------------------------------------------

/// A compiled `.noise` analysis with the O(1) coupled DC→noise adjoint.
#[wasm_bindgen]
pub struct ZymNoisePlan {
    pub(crate) plan: NoisePlan,
}

impl ZymNoisePlan {
    pub fn from_raw_native(plan: NoisePlan) -> Self {
        Self { plan }
    }

    pub fn plan_native(&self) -> &NoisePlan {
        &self.plan
    }
}

#[wasm_bindgen]
impl ZymNoisePlan {
    #[wasm_bindgen(getter, js_name = numNoiseSources)]
    pub fn num_noise_sources(&self) -> usize {
        self.plan.num_noise_sources()
    }

    #[wasm_bindgen(js_name = noiseSourceNames)]
    pub fn noise_source_names(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        for name in self.plan.noise_source_names() {
            out.push(&JsValue::from_str(name));
        }
        out
    }

    #[wasm_bindgen(getter, js_name = numParams)]
    pub fn num_params(&self) -> usize {
        self.plan.num_params()
    }

    #[wasm_bindgen(js_name = solveNoise)]
    pub fn solve_noise(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        freqs: &js_sys::Float64Array,
        mode: Option<String>,
    ) -> Result<js_sys::Array> {
        let corners = read_f64_array(corners);
        let freqs = read_f64_array(freqs);
        let simd = dc_mode(mode.as_deref().unwrap_or("auto"))?;
        let cfg = DcSolveConfig::default();
        let (onoise, inoise, gain, _) = self
            .plan
            .solve_noise(&corners, n_corners, &freqs, &cfg, simd)
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&onoise));
        out.push(&f64_array(&inoise));
        out.push(&f64_array(&gain));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveNoiseVjp)]
    #[allow(clippy::too_many_arguments)]
    pub fn solve_noise_vjp(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        freqs: &js_sys::Float64Array,
        onoise_cot: &js_sys::Float64Array,
        inoise_cot: &js_sys::Float64Array,
        mode: Option<String>,
    ) -> Result<js_sys::Array> {
        let corners = read_f64_array(corners);
        let freqs = read_f64_array(freqs);
        let onoise_cot = read_f64_array(onoise_cot);
        let inoise_cot = read_f64_array(inoise_cot);
        let simd = dc_mode(mode.as_deref().unwrap_or("auto"))?;
        let cfg = DcSolveConfig::default();
        let len = n_corners * freqs.len();
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut gain = vec![0.0; len];
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        self.plan
            .solve_noise_vjp_into(
                &corners,
                n_corners,
                &freqs,
                &onoise_cot,
                &inoise_cot,
                None,
                &mut onoise,
                &mut inoise,
                &mut gain,
                &mut grads,
                &cfg,
                simd,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&onoise));
        out.push(&f64_array(&inoise));
        out.push(&f64_array(&gain));
        out.push(&f64_array(&grads));
        Ok(out)
    }

    #[wasm_bindgen(js_name = solveIntegratedNoiseVjp)]
    pub fn solve_integrated_noise_vjp(
        &self,
        corners: &js_sys::Float64Array,
        n_corners: usize,
        freqs: &js_sys::Float64Array,
        input_referred: Option<bool>,
        mode: Option<String>,
    ) -> Result<js_sys::Array> {
        let corners = read_f64_array(corners);
        let freqs = read_f64_array(freqs);
        let simd = dc_mode(mode.as_deref().unwrap_or("auto"))?;
        let cfg = DcSolveConfig::default();
        let len = n_corners * freqs.len();
        let mut rms = vec![0.0; n_corners];
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut device = vec![0.0; n_corners * self.plan.num_noise_sources()];
        let mut grads = vec![0.0; n_corners * self.plan.num_params()];
        self.plan
            .solve_integrated_noise_vjp_into(
                &corners,
                n_corners,
                &freqs,
                input_referred.unwrap_or(false),
                &mut rms,
                &mut onoise,
                &mut inoise,
                &mut device,
                &mut grads,
                &cfg,
                simd,
            )
            .map_err(|e| invalid(e.to_string()))?;
        let out = js_sys::Array::new();
        out.push(&f64_array(&rms));
        out.push(&f64_array(&onoise));
        out.push(&f64_array(&inoise));
        out.push(&f64_array(&grads));
        Ok(out)
    }
}
