//! # zym-wasm — WebAssembly / JavaScript bindings for Zym
//!
//! Full symbolic, circuit and Gröbner algebra with **zero-copy
//! `Float64Array` sweeps** over Wasm linear memory, `wasm32` `simd128`
//! vectorization, and a lightweight `emitWgsl()` / `wgslDescriptor()` export
//! for direct WebGPU integration (no `wgpu` in the Wasm binary).
//!
//! ```js
//! import * as zym from "./pkg/zym_wasm.js";
//!
//! const [s, R1, R2, C, gm] = zym.symbols("s R_1 R_2 C gm");
//! const H = zym
//!   .parse("gm * R_1 * R_2 / (R_1 + R_2 + s * C * R_1 * R_2)", true)
//!   .foldParallel();
//! const prog = zym.compile([H, H.diff(R1), H.diff(C)], [s], [R1, R2, C, gm]);
//!
//! const sess = prog.createComplexSession(100_000);
//! const sPlane = sess.varView(0);        // fresh view over Wasm memory
//! for (let p = 0; p < 100_000; p++) {
//!   sPlane[2 * p] = 0;
//!   sPlane[2 * p + 1] = 2 * Math.PI * 10 ** (p / 20_000);
//! }
//!
//! for (const r1 of [100, 1e3, 1e4]) {
//!   sess.runParams(new Float64Array([r1, 1e3, 1e-9, 2e-3]));
//!   render(sess.outView());              // zero readback into JS land
//! }
//! ```
//!
//! ## Package layout
//!
//! * [`context`] — `ZymContext`, assumptions, the process-wide default context;
//! * [`expr`] — `ZymExpr` operators, simplifiers, circuit and calculus;
//! * [`matrix`] — `ZymMatrix` / `ZymIntMatrix`;
//! * [`compiled`] — `ZymCompiledProgram`, `ZymSweepSession`, WGSL descriptors;
//! * [`error`] — `JsError` categorisation.
//!
//! Every symbolic class is a thin view over the same `zym-core` engine the
//! Python and native bindings use, so expression ids, simplifier results and
//! numeric kernels are identical across targets.

use std::sync::Arc;

use wasm_bindgen::prelude::*;
#[cfg(feature = "groebner")]
use zym_core::Arena;
use zym_core::RegionKind;

mod approx;
mod circuit;
mod compiled;
mod context;
#[cfg(feature = "dae")]
mod dae;
mod error;
mod expr;
mod matrix;

pub use approx::{
    approx_analog_ic, approx_analog_ic_from_plans, approx_analog_ic_from_plans_native,
    approx_analog_ic_native, approx_loop_stability, approx_loop_stability_from_plan,
    approx_loop_stability_from_plan_native, approx_loop_stability_native, approx_osc_leeson,
    approx_osc_leeson_from_plan, approx_osc_leeson_from_plan_native, approx_osc_leeson_native,
    approx_power_ssa, approx_power_ssa_from_plan, approx_power_ssa_from_plan_native,
    approx_power_ssa_native, approx_rf_iip3, approx_rf_iip3_from_plan,
    approx_rf_iip3_from_plan_native, approx_rf_iip3_native, approx_switched_cap,
    approx_switched_cap_from_plans, approx_switched_cap_from_plans_native,
    approx_switched_cap_native, extract_device_taylor3_at_dc, extract_device_taylor3_at_dc_native,
    size_analog_ic, size_analog_ic_from_plans, size_analog_ic_from_plans_native,
    size_analog_ic_native, size_osc_leeson, size_osc_leeson_from_plan,
    size_osc_leeson_from_plan_native, size_osc_leeson_native, size_power_converter,
    size_power_converter_from_plan, size_power_converter_from_plan_native,
    size_power_converter_native, size_rf_iip3, size_rf_iip3_from_plan,
    size_rf_iip3_from_plan_native, size_rf_iip3_native, ZymAnalogIcApproxResult, ZymApproxConfig,
    ZymApproxReport, ZymDesignVar, ZymDroppedTerm, ZymLoopStabilityApproxResult,
    ZymOscLeesonApproxResult, ZymPelgromParams, ZymPowerSsaApproxResult, ZymRfIip3ApproxResult,
    ZymSensitivityEntry, ZymSizingConfig, ZymSizingMetricResult, ZymSizingResult, ZymSpecTarget,
    ZymSwitchedCapApproxResult, ZymSymbolicInitStep,
};
pub use circuit::{
    ZymAutonomousPnoisePlan, ZymCoupledDcAcAdjointPlan, ZymHbPacPlan, ZymHbPnoisePlan,
    ZymNoisePlan, ZymNonlinearDcPlan, ZymNonlinearNetlist, ZymShootingPssPlan, ZymTwoToneHbPlan,
};
pub use compiled::{WgslBindings, WgslDescriptor, ZymCompiledProgram, ZymSweepSession};
pub use context::{ArenaStats, ZymContext};
#[cfg(feature = "dae")]
pub use dae::{ZymDaeBuilder, ZymDaeModel};
pub use error::{ZymParseDiagnostic, ZymParseResult};
pub use expr::{ZymCancelResult, ZymExpr, ZymFactor, ZymRootOfParts};
pub use matrix::{ZymIntMatrix, ZymMatrix};

use context::{global_context, global_state, CtxState};
use error::{invalid, Result};
use expr::{borrow, coerce, coerce_symbol, is_expr, ZymExpr as Expr};

/// The process-wide default context.
#[wasm_bindgen(js_name = defaultContext)]
pub fn default_context() -> ZymContext {
    global_context()
}

/// `parse("x**2 + 1")` in the default context.
#[wasm_bindgen]
pub fn parse(text: &str, circuit: Option<bool>, implicit_mul: Option<bool>) -> Result<ZymExpr> {
    global_context().parse(text, circuit, implicit_mul)
}

/// `parseLatex("\\frac{x}{2}")` in the default context.
#[wasm_bindgen(js_name = parseLatex)]
pub fn parse_latex(text: &str, split_multichar_vars: Option<bool>) -> Result<ZymExpr> {
    global_context().parse_latex(text, split_multichar_vars)
}

/// Alias for `parseLatex` in the default context.
#[wasm_bindgen(js_name = fromLatex)]
pub fn from_latex(text: &str, split_multichar_vars: Option<bool>) -> Result<ZymExpr> {
    global_context().from_latex(text, split_multichar_vars)
}

/// Non-throwing `parse` returning `{ ok, expr?, error? }` with UTF-16 spans.
#[wasm_bindgen(js_name = parseChecked)]
pub fn parse_checked(
    text: &str,
    circuit: Option<bool>,
    implicit_mul: Option<bool>,
) -> Result<ZymParseResult> {
    global_context().parse_checked(text, circuit, implicit_mul)
}

/// Non-throwing `fromLatex` returning `{ ok, expr?, error? }` with UTF-16 spans.
#[wasm_bindgen(js_name = fromLatexChecked)]
pub fn from_latex_checked(
    text: &str,
    split_multichar_vars: Option<bool>,
) -> Result<ZymParseResult> {
    global_context().from_latex_checked(text, split_multichar_vars)
}

/// Alias for `fromLatexChecked`.
#[wasm_bindgen(js_name = parseLatexChecked)]
pub fn parse_latex_checked(
    text: &str,
    split_multichar_vars: Option<bool>,
) -> Result<ZymParseResult> {
    global_context().from_latex_checked(text, split_multichar_vars)
}

fn relation_top(op: zym_core::RelOp, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    let ctx = resolve_ctx(&[lhs.clone(), rhs.clone()]);
    let arena = ctx.read()?;
    let l = coerce(&arena, &ctx, lhs, "relation lhs")?;
    let r = coerce(&arena, &ctx, rhs, "relation rhs")?;
    let id = arena.relation(RegionKind::Base, op, l, r);
    Ok(Expr::new(Arc::clone(&ctx), id))
}

/// Relation `lhs == rhs` (uses operand context if any, else default context).
#[wasm_bindgen]
pub fn eq(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Eq, lhs, rhs)
}

/// Relation `lhs != rhs`.
#[wasm_bindgen]
pub fn ne(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Ne, lhs, rhs)
}

/// Relation `lhs < rhs`.
#[wasm_bindgen]
pub fn lt(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Lt, lhs, rhs)
}

/// Relation `lhs <= rhs`.
#[wasm_bindgen]
pub fn le(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Le, lhs, rhs)
}

/// Relation `lhs > rhs`.
#[wasm_bindgen]
pub fn gt(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Gt, lhs, rhs)
}

/// Relation `lhs >= rhs`.
#[wasm_bindgen]
pub fn ge(lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
    relation_top(zym_core::RelOp::Ge, lhs, rhs)
}

/// Solves `exprOrRel` (expression `= 0` or `Relation`) for `var` (using `exprOrRel`'s context).
#[wasm_bindgen]
pub fn solve(expr_or_rel: &ZymExpr, var: &JsValue) -> Result<Vec<ZymExpr>> {
    expr_or_rel.context().solve(expr_or_rel, var)
}

/// Solves univariate inequality/relation `rel` for `var` (using `rel`'s context).
#[wasm_bindgen(js_name = solveInequality)]
pub fn solve_inequality(rel: &ZymExpr, var: &JsValue) -> Result<ZymExpr> {
    rel.context().solve_inequality(rel, var)
}

/// Declares `predicate` on `symbol` in the default context (or `symbol`'s context).
#[wasm_bindgen]
pub fn assume(symbol: &JsValue, predicate: &str) -> Result<()> {
    let ctx = borrow(symbol)
        .map(|e| e.context())
        .unwrap_or_else(global_context);
    ctx.assume(symbol, predicate)
}

/// Retracts `predicate` (or all predicates when omitted) on `symbol`.
#[wasm_bindgen]
pub fn unassume(symbol: &JsValue, predicate: Option<String>) -> Result<()> {
    let ctx = borrow(symbol)
        .map(|e| e.context())
        .unwrap_or_else(global_context);
    ctx.unassume(symbol, predicate)
}

/// Clears all requested assumptions in the default context.
#[wasm_bindgen(js_name = clearAssumptions)]
pub fn clear_assumptions() {
    global_context().clear_assumptions();
}

/// Lists active assumptions in the default context.
#[wasm_bindgen(js_name = listAssumptions)]
pub fn list_assumptions() -> Result<JsValue> {
    global_context().list_assumptions()
}

/// 3-valued predicate query on `expr` in its owning context.
#[wasm_bindgen]
pub fn ask(expr: &ZymExpr, predicate: &str) -> Result<Option<bool>> {
    expr.ask(predicate)
}

/// Refines `expr` under its owning context's assumptions.
#[wasm_bindgen]
pub fn refine(expr: &ZymExpr) -> Result<ZymExpr> {
    expr.refine()
}

/// Simplifies `expr` under its owning context's assumptions.
#[wasm_bindgen(js_name = simplifyWithAssumptions)]
pub fn simplify_with_assumptions(expr: &ZymExpr) -> Result<ZymExpr> {
    expr.simplify_with_assumptions()
}

/// Builds a built-in or custom function node `name(args...)` in the first argument's context (or default).
#[wasm_bindgen]
pub fn func(name: &str, args: &js_sys::Array) -> Result<ZymExpr> {
    let items: Vec<JsValue> = args.iter().collect();
    let ctx = ZymContext::from_state(resolve_ctx(&items));
    ctx.func(name, args)
}

/// Builds a `Piecewise((expr0, cond0), ...)` node.
#[wasm_bindgen]
pub fn piecewise(branches: &js_sys::Array) -> Result<ZymExpr> {
    let mut flat = Vec::new();
    for pair in branches.iter() {
        if let Some(arr) = pair.dyn_ref::<js_sys::Array>() {
            for v in arr.iter() {
                flat.push(v);
            }
        }
    }
    let ctx = ZymContext::from_state(resolve_ctx(&flat));
    ctx.piecewise(branches)
}

/// Interns a named constant (`pi`, `e`, `i`, `oo`, `-oo`, ...) in the default context.
#[wasm_bindgen(js_name = constExpr)]
pub fn const_expr(name: &str) -> Result<ZymExpr> {
    global_context().const_expr(name)
}

/// `symbols("x y")` in the default context (always an array).
#[wasm_bindgen]
pub fn symbols(names: &str) -> Result<Vec<ZymExpr>> {
    global_context().symbols(names)
}

/// `parallel(a, b, ...)` in the default context (or the first argument's
/// context when one is supplied).
#[wasm_bindgen]
pub fn parallel(exprs: &js_sys::Array) -> Result<ZymExpr> {
    let items: Vec<JsValue> = exprs.iter().collect();
    if items.is_empty() {
        return Err(invalid("parallel() needs at least one expression"));
    }
    let ctx = resolve_ctx(&items);
    let arena = ctx.read()?;
    let mut ids = Vec::with_capacity(items.len());
    for item in &items {
        ids.push(coerce(&arena, &ctx, item, "parallel() element")?);
    }
    Ok(Expr::new(
        Arc::clone(&ctx),
        arena.parallel(RegionKind::Base, &ids),
    ))
}

/// Shared batch-simplification core.
fn batch_simplify(ctx: Arc<CtxState>, ids: Vec<zym_core::ExprId>) -> Result<Vec<ZymExpr>> {
    let out = {
        let mut arena = ctx.write()?;
        zym_rules::simplify_fast_batch(&mut arena, &ids)
    };
    Ok(out
        .into_iter()
        .map(|id| Expr::new(Arc::clone(&ctx), id))
        .collect())
}

/// `simplifyBatch([e1, e2, ...])`: parallel Stage-1 simplification.
#[wasm_bindgen(js_name = simplifyBatch)]
pub fn simplify_batch(exprs: &js_sys::Array) -> Result<Vec<ZymExpr>> {
    let (ctx, ids) = shared_ids_array(exprs, "simplifyBatch() inputs")?;
    batch_simplify(ctx, ids)
}

/// `simplifyBatch` over Rust expressions (native helper).
#[doc(hidden)]
pub fn simplify_batch_exprs(exprs: &[ZymExpr]) -> Result<Vec<ZymExpr>> {
    let Some(first) = exprs.first() else {
        return Ok(Vec::new());
    };
    let ctx = Arc::clone(&first.ctx);
    let mut ids = Vec::with_capacity(exprs.len());
    for e in exprs {
        if !Arc::ptr_eq(&e.ctx, &ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        ids.push(e.id);
    }
    batch_simplify(ctx, ids)
}

/// Shared compile core (native-testable, no JS values).
fn compile_core(
    ctx: Arc<CtxState>,
    out_ids: Vec<zym_core::ExprId>,
    var_syms: Vec<zym_core::SymbolId>,
    param_syms: Vec<zym_core::SymbolId>,
) -> Result<ZymCompiledProgram> {
    let program = {
        let arena = ctx.read()?;
        zym_jit::compile_multi(&arena, &out_ids, &var_syms, &param_syms).map_err(error::from_jit)?
    };
    Ok(ZymCompiledProgram::new(program))
}

/// `compile` over Rust expressions (native helper).
#[doc(hidden)]
pub fn compile_exprs(
    outputs: &[ZymExpr],
    vars: &[ZymExpr],
    params: &[ZymExpr],
) -> Result<ZymCompiledProgram> {
    let Some(first) = outputs.first() else {
        return Err(invalid("compile() needs at least one output"));
    };
    let ctx = Arc::clone(&first.ctx);
    let mut out_ids = Vec::with_capacity(outputs.len());
    for e in outputs {
        if !Arc::ptr_eq(&e.ctx, &ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        out_ids.push(e.id);
    }
    let mut var_syms = Vec::with_capacity(vars.len());
    for e in vars {
        if !Arc::ptr_eq(&e.ctx, &ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        var_syms.push(e.symbol_id()?);
    }
    let mut param_syms = Vec::with_capacity(params.len());
    for e in params {
        if !Arc::ptr_eq(&e.ctx, &ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        param_syms.push(e.symbol_id()?);
    }
    compile_core(ctx, out_ids, var_syms, param_syms)
}

/// `compile([H, dH], [s], [R1, R2, C])`: lowers every output in one fused
/// pass. The programme keeps no arena reference.
#[wasm_bindgen]
pub fn compile(outputs: JsValue, vars: JsValue, params: JsValue) -> Result<ZymCompiledProgram> {
    let out_items = value_items(&outputs, true, "outputs")?;
    if out_items.is_empty() {
        return Err(invalid("compile() needs at least one output"));
    }
    let (ctx, out_ids) = shared_ids(&out_items, "compile() outputs")?;
    let var_items = value_items(&vars, false, "vars")?;
    let param_items = value_items(&params, false, "params")?;
    let (var_syms, param_syms) = {
        let arena = ctx.read()?;
        let mut var_syms = Vec::with_capacity(var_items.len());
        for item in &var_items {
            var_syms.push(coerce_symbol(&arena, &ctx, item, "compile() var")?);
        }
        let mut param_syms = Vec::with_capacity(param_items.len());
        for item in &param_items {
            param_syms.push(coerce_symbol(&arena, &ctx, item, "compile() param")?);
        }
        (var_syms, param_syms)
    };
    compile_core(ctx, out_ids, var_syms, param_syms)
}

/// Maps `"lex"` / `"grlex"` / `"grevlex"` to a monomial order.
#[cfg(feature = "groebner")]
fn parse_order(order: &str) -> Result<zym_groebner::MonomialOrder> {
    match order {
        "lex" => Ok(zym_groebner::MonomialOrder::Lex),
        "grlex" => Ok(zym_groebner::MonomialOrder::GrLex),
        "grevlex" => Ok(zym_groebner::MonomialOrder::GRevLex),
        other => Err(invalid(format!(
            "order must be \"lex\", \"grlex\" or \"grevlex\", got {other:?}"
        ))),
    }
}

/// Collects symbol arguments (expressions or names) into `Op::Sym` expression
/// ids, as the Gröbner entry points expect.
#[cfg(feature = "groebner")]
fn symbol_args(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    items: &[JsValue],
    what: &str,
) -> Result<Vec<zym_core::ExprId>> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let sym = coerce_symbol(arena, ctx, item, what)?;
        out.push(arena.intern_sym(RegionKind::Base, sym));
    }
    Ok(out)
}

/// `groebner(polys, vars, order?, modP?)`.
#[cfg(feature = "groebner")]
#[wasm_bindgen]
pub fn groebner(
    polys: &js_sys::Array,
    vars: JsValue,
    order: Option<String>,
    mod_p: Option<u32>,
) -> Result<Vec<ZymExpr>> {
    let order = parse_order(order.as_deref().unwrap_or("grevlex"))?;
    if polys.length() == 0 {
        return Err(invalid("groebner() needs at least one polynomial"));
    }
    let (ctx, ids) = shared_ids_array(polys, "groebner() generators")?;
    let var_items = value_items(&vars, false, "vars")?;
    let basis = {
        let arena = ctx.read()?;
        let var_ids = symbol_args(&arena, &ctx, &var_items, "groebner() var")?;
        match mod_p {
            Some(p) => zym_groebner::groebner_basis_expr_fp_with_vars(
                &arena, &ids, &var_ids, order, p as u64,
            ),
            None => zym_groebner::groebner_basis_expr_with_vars(&arena, &ids, &var_ids, order),
        }
        .map_err(error::from_groebner)?
    };
    Ok(basis
        .into_iter()
        .map(|id| Expr::new(Arc::clone(&ctx), id))
        .collect())
}

/// `solveSystem(polys, vars)`: exact zero-dimensional solutions.
#[cfg(feature = "groebner")]
#[wasm_bindgen(js_name = solveSystem)]
pub fn solve_system(polys: &js_sys::Array, vars: JsValue) -> Result<JsValue> {
    if polys.length() == 0 {
        return Err(invalid("solveSystem() needs at least one equation"));
    }
    let (ctx, ids) = shared_ids_array(polys, "solveSystem() equations")?;
    let var_items = value_items(&vars, false, "vars")?;
    let status = {
        let arena = ctx.read()?;
        let var_ids = symbol_args(&arena, &ctx, &var_items, "solveSystem() var")?;
        zym_groebner::solve_poly_system_expr(&arena, &ids, &var_ids)
            .map_err(error::from_groebner)?
    };
    let solutions = match status {
        zym_groebner::SolveStatus::ZeroDimensional(sols) => sols,
        zym_groebner::SolveStatus::Inconsistent => Vec::new(),
        zym_groebner::SolveStatus::PositiveDimensional => {
            return Err(invalid("system has infinitely many solutions"))
        }
        zym_groebner::SolveStatus::Unsupported => {
            return Err(invalid("system is not triangularly solvable"))
        }
    };
    let out = js_sys::Array::new();
    for sol in solutions {
        let tuple = js_sys::Array::new();
        for id in sol {
            tuple.push(&Expr::new(Arc::clone(&ctx), id).into());
        }
        out.push(&tuple);
    }
    Ok(out.into())
}

// ----------------------------------------------------------------------
// Shared argument helpers
// ----------------------------------------------------------------------

/// Context of the first expression argument, falling back to the default one.
fn resolve_ctx(items: &[JsValue]) -> Arc<CtxState> {
    items
        .iter()
        .find_map(|v| borrow(v).map(|e| Arc::clone(&e.ctx)))
        .unwrap_or_else(global_state)
}

/// Collects expressions that must all share one context.
fn shared_ids(items: &[JsValue], what: &str) -> Result<(Arc<CtxState>, Vec<zym_core::ExprId>)> {
    let ctx = resolve_ctx(items);
    let arena = ctx.read()?;
    let mut ids = Vec::with_capacity(items.len());
    for item in items {
        ids.push(coerce(&arena, &ctx, item, what)?);
    }
    drop(arena);
    Ok((ctx, ids))
}

/// Fast path for arrays of `ZymExpr` wrappers.
///
/// A single JS loop extracts every `__wbg_ptr` (instead of one
/// `Reflect.get("constructor")` + UTF-8 decode per element). Any non-expression
/// element makes the helper return zeros, in which case the original
/// value-coercion path runs, so numbers, strings, BigInt and mixed arrays keep
/// their exact previous semantics.
fn shared_ids_array(
    items: &js_sys::Array,
    what: &str,
) -> Result<(Arc<CtxState>, Vec<zym_core::ExprId>)> {
    if let Some(exprs) = expr::array_expressions(items) {
        let Some(first) = exprs.first() else {
            return Ok((context::global_state(), Vec::new()));
        };
        let ctx = Arc::clone(&first.ctx);
        let mut ids = Vec::with_capacity(exprs.len());
        for e in &exprs {
            if !Arc::ptr_eq(&e.ctx, &ctx) {
                return Err(invalid(
                    "cannot combine expressions from different ZymContext instances",
                ));
            }
            ids.push(e.id);
        }
        return Ok((ctx, ids));
    }
    let values: Vec<JsValue> = items.iter().collect();
    shared_ids(&values, what)
}

/// Expands a JS value that is either a single expression/array or a JS array.
fn value_items(value: &JsValue, required: bool, what: &str) -> Result<Vec<JsValue>> {
    if value.is_undefined() || value.is_null() {
        if required {
            return Err(invalid(format!("{what} is required")));
        }
        return Ok(Vec::new());
    }
    if is_expr(value) {
        return Ok(vec![value.clone()]);
    }
    if let Some(arr) = value.dyn_ref::<js_sys::Array>() {
        return Ok(arr.iter().collect());
    }
    Err(invalid(format!(
        "{what} must be a ZymExpr or an array of ZymExpr"
    )))
}

/// `pi` in the default context.
#[wasm_bindgen]
pub fn pi() -> Result<ZymExpr> {
    let ctx = global_state();
    let arena = ctx.read()?;
    Ok(Expr::new(Arc::clone(&ctx), arena.pi()))
}

/// Euler's number in the default context.
#[wasm_bindgen(js_name = e)]
pub fn e() -> Result<ZymExpr> {
    let ctx = global_state();
    let arena = ctx.read()?;
    Ok(Expr::new(Arc::clone(&ctx), arena.euler_e()))
}

/// The imaginary unit in the default context.
#[wasm_bindgen(js_name = i)]
pub fn i() -> Result<ZymExpr> {
    let ctx = global_state();
    let arena = ctx.read()?;
    Ok(Expr::new(Arc::clone(&ctx), arena.imag_i()))
}

/// Infinity in the default context.
#[wasm_bindgen(js_name = oo)]
pub fn oo() -> Result<ZymExpr> {
    let ctx = global_state();
    let arena = ctx.read()?;
    Ok(Expr::new(Arc::clone(&ctx), arena.infinity()))
}
