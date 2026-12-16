//! Symbolic contexts and the process-wide default context.
//!
//! An [`Arena`] is a single hash-consed expression universe: expression ids are
//! only meaningful inside the arena that produced them. Every [`ZymExpr`]
//! therefore carries a cheap `Arc` to its owning context, so combining
//! expressions from two `ZymContext` instances is a clear `JsError` instead of
//! a foreign-id read.
//!
//! Wasm is single-threaded and JavaScript never runs two Wasm calls at the same
//! time, but the arena still lives behind `RwLock` (exactly like the Python
//! binding) so the same code is native-testable and the lock cost is a single
//! uncontended atomic.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use wasm_bindgen::prelude::*;
use zym_core::{
    Arena, Assumptions, ConstId, ExprId, ExtKind, ExtNode, FunKind, Predicate, RegionKind, RelOp,
    SymbolId,
};

use crate::error::{invalid, Result, ZymParseResult};
use crate::expr::ZymExpr;

/// Plain-Rust accounting snapshot used by the zero-leak audits.
///
/// Deliberately **not** a `#[wasm_bindgen]` type: the JavaScript `stats()`
/// getter builds an object from it, while `tests/native_core.rs` reads it
/// directly without touching the JS glue.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaStats {
    /// `RegionKind::Base` node count.
    pub base_nodes: usize,
    /// `RegionKind::Scratch` node count.
    pub scratch_nodes: usize,
    /// Arbitrary-precision coefficient pool length.
    pub base_big: usize,
    /// Registered symbol count.
    pub symbols: usize,
}

/// Shared, immutable-identity state of one context.
pub(crate) struct CtxState {
    /// Unique context identity (diagnostics only; isolation uses `Arc::ptr_eq`).
    pub(crate) id: u64,
    /// The expression universe.
    pub(crate) arena: RwLock<Arena>,
    /// Assumptions requested per symbol (overlayed on `ask_with`/`refine_with`).
    assumed: Mutex<BTreeMap<String, Assumptions>>,
    /// Monotonic counter behind `freshSymbol`.
    fresh: AtomicU64,
}

impl CtxState {
    fn new(shards: usize) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            arena: RwLock::new(Arena::new(shards)),
            assumed: Mutex::new(BTreeMap::new()),
            fresh: AtomicU64::new(0),
        }
    }

    /// Read guard over the arena.
    pub(crate) fn read(&self) -> Result<RwLockReadGuard<'_, Arena>> {
        self.arena
            .read()
            .map_err(|_| crate::error::err("engine error: context arena lock was poisoned"))
    }

    /// Write guard over the arena (circuit folding needs `&mut Arena`).
    pub(crate) fn write(&self) -> Result<RwLockWriteGuard<'_, Arena>> {
        self.arena
            .write()
            .map_err(|_| crate::error::err("engine error: context arena lock was poisoned"))
    }

    /// Union of every assumption requested so far.
    ///
    /// The simplifiers take one context-level bitmask (mirroring the Python
    /// binding's `with ctx.assuming(...)` stack); the per-symbol bits are
    /// applied when the symbol is interned.
    pub(crate) fn active_assumptions(&self) -> Assumptions {
        let map = self.assumed.lock().unwrap_or_else(|e| e.into_inner());
        map.values()
            .fold(Assumptions::NONE, |acc, &a| Assumptions(acc.0 | a.0))
    }

    /// Per-symbol closed assumption overrides for all currently assumed symbols
    /// that exist in `arena`.
    pub(crate) fn assumption_overrides(&self, arena: &Arena) -> HashMap<SymbolId, Assumptions> {
        let map = self.assumed.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = HashMap::with_capacity(map.len());
        for (name, &raw) in map.iter() {
            if let Some(sym) = arena.symbols.lookup(name) {
                let closed = raw.closed().unwrap_or(raw);
                out.insert(sym, closed);
            }
        }
        out
    }

    /// Registers (or looks up) `name` in the arena without mutating symbol attributes.
    pub(crate) fn symbol(&self, arena: &Arena, name: &str) -> Result<SymbolId> {
        Ok(arena.symbol(name))
    }

    /// Records a per-symbol assumption, rejecting contradictory combinations.
    pub(crate) fn assume(&self, name: &str, bit: Assumptions) -> Result<()> {
        if name.trim().is_empty() {
            return Err(invalid("symbol name cannot be empty"));
        }
        let mut map = self.assumed.lock().unwrap_or_else(|e| e.into_inner());
        let prev = map.get(name).copied().unwrap_or(Assumptions::NONE);
        let merged = Assumptions(prev.0 | bit.0);
        merged.closed().map_err(|e| invalid(e.to_string()))?;
        map.insert(name.to_string(), merged);
        Ok(())
    }

    /// Retracts a per-symbol assumption (or all assumptions on `name` when `bit` is `None`).
    pub(crate) fn unassume(&self, name: &str, bit: Option<Assumptions>) {
        let mut map = self.assumed.lock().unwrap_or_else(|e| e.into_inner());
        let Some(target) = bit else {
            map.remove(name);
            return;
        };
        let Some(&current) = map.get(name) else {
            return;
        };
        let mut next = 0u32;
        for shift in 0..13u32 {
            let b = Assumptions(1u32 << shift);
            if current.contains(b) {
                let implied = b.closed().unwrap_or(b);
                if !implied.contains(target) {
                    next |= b.0;
                }
            }
        }
        if next == 0 {
            map.remove(name);
        } else {
            map.insert(name.to_string(), Assumptions(next));
        }
    }

    /// Sorted list of `(symbol, [predicates...])` for every assumed symbol.
    pub(crate) fn list_assumptions_raw(&self) -> Vec<(String, Vec<String>)> {
        let map = self.assumed.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(map.len());
        for (name, &raw) in map.iter() {
            let mut preds: Vec<String> = Predicate::ALL
                .iter()
                .filter(|&&p| raw.contains(predicate_assumption(p)))
                .map(|p| p.name().to_string())
                .collect();
            preds.sort();
            if !preds.is_empty() {
                out.push((name.clone(), preds));
            }
        }
        out
    }

    /// Forgets every requested assumption.
    fn clear_assumptions(&self) {
        self.assumed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
}

/// The process-wide default context.
static GLOBAL: OnceLock<Arc<CtxState>> = OnceLock::new();

/// Shared handle to the default context (used by module-level functions).
pub(crate) fn global_state() -> Arc<CtxState> {
    GLOBAL.get_or_init(|| Arc::new(CtxState::new(8))).clone()
}

/// The default context as a JavaScript-facing handle.
pub(crate) fn global_context() -> ZymContext {
    ZymContext {
        state: global_state(),
    }
}

/// Borrows the live `Arc<CtxState>` from a JS `ZymContext` without consuming it.
#[cfg(feature = "dae")]
pub(crate) fn borrow_context(value: &JsValue) -> Option<Arc<CtxState>> {
    if value.is_null() || value.is_undefined() {
        return None;
    }
    let ctor = js_sys::Reflect::get(value, &JsValue::from_str("constructor")).ok()?;
    let name = js_sys::Reflect::get(&ctor, &JsValue::from_str("name")).ok()?;
    if name.as_string().as_deref() != Some("ZymContext") {
        return None;
    }
    let p = js_sys::Reflect::get(value, &JsValue::from_str("__wbg_ptr"))
        .ok()?
        .as_f64()?;
    if !p.is_finite() || p <= 0.0 || p.fract() != 0.0 || p > u32::MAX as f64 || (p as u32) % 4 != 0
    {
        return None;
    }
    use wasm_bindgen::convert::RefFromWasmAbi;
    type CtxAbi = <ZymContext as RefFromWasmAbi>::Abi;
    let abi: CtxAbi = wasm_bindgen::__rt::WasmPtr::from_usize(p as usize);
    // SAFETY: `p` came from a live `ZymContext` JS wrapper validated above.
    let anchor = unsafe { <ZymContext as RefFromWasmAbi>::ref_from_abi(abi) };
    let state = Arc::clone(&anchor.state);
    drop(anchor);
    Some(state)
}

/// An isolated expression universe.
///
/// ```js
/// const ctx = new zym.ZymContext();
/// const [x, y] = ctx.symbols("x y");
/// assert(ctx.parse("x + y").equals(x.add(y)));
/// ```
#[wasm_bindgen]
pub struct ZymContext {
    pub(crate) state: Arc<CtxState>,
}

impl ZymContext {
    pub(crate) fn from_state(state: Arc<CtxState>) -> Self {
        Self { state }
    }

    /// Plain-Rust accounting snapshot (not exported to JavaScript).
    #[doc(hidden)]
    pub fn arena_stats(&self) -> Result<ArenaStats> {
        let arena = self.state.read()?;
        Ok(ArenaStats {
            base_nodes: arena.region(RegionKind::Base).node_count(),
            scratch_nodes: arena.region(RegionKind::Scratch).node_count(),
            base_big: arena.base_big.len(),
            symbols: arena.symbols.len(),
        })
    }

    fn ensure_expr_ctx(&self, expr: &ZymExpr) -> Result<()> {
        if Arc::ptr_eq(&self.state, &expr.ctx) {
            Ok(())
        } else {
            Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ))
        }
    }

    fn relation_js(&self, op: RelOp, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let l = crate::expr::coerce(&arena, &self.state, lhs, "relation lhs")?;
        let r = crate::expr::coerce(&arena, &self.state, rhs, "relation rhs")?;
        let id = arena.relation(RegionKind::Base, op, l, r);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Native helper: builds a relation node from two expressions in this context.
    #[doc(hidden)]
    pub fn relation_native(&self, op: RelOp, lhs: &ZymExpr, rhs: &ZymExpr) -> Result<ZymExpr> {
        self.ensure_expr_ctx(lhs)?;
        self.ensure_expr_ctx(rhs)?;
        let arena = self.state.read()?;
        let id = arena.relation(RegionKind::Base, op, lhs.id, rhs.id);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Native helper: assumes a predicate on `symbol` by name.
    #[doc(hidden)]
    pub fn assume_native(&self, symbol: &str, predicate: &str) -> Result<()> {
        let (_, bit) = parse_predicate(predicate)?;
        self.state.assume(symbol, bit)
    }

    /// Native helper: retracts one predicate (or all when `predicate` is `None`).
    #[doc(hidden)]
    pub fn unassume_native(&self, symbol: &str, predicate: Option<&str>) -> Result<()> {
        let bit = match predicate {
            Some(p) => Some(parse_predicate(p)?.1),
            None => None,
        };
        self.state.unassume(symbol, bit);
        Ok(())
    }

    /// Native helper: sorted `(symbol, predicates)` entries.
    #[doc(hidden)]
    pub fn list_assumptions_native(&self) -> Vec<(String, Vec<String>)> {
        self.state.list_assumptions_raw()
    }

    /// Native helper: builds a builtin or custom function call expression.
    #[doc(hidden)]
    pub fn func_native(&self, name: &str, args: &[&ZymExpr]) -> Result<ZymExpr> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(invalid("func() name cannot be empty"));
        }
        let mut arg_ids = Vec::with_capacity(args.len());
        for a in args {
            self.ensure_expr_ctx(a)?;
            arg_ids.push(a.id);
        }
        let arena = self.state.read()?;
        let id = if arg_ids.len() == 1 {
            if let Some(kind) = builtin_fun_kind(trimmed) {
                arena.fun(RegionKind::Base, kind, &arg_ids)
            } else {
                let sym = arena.symbol(trimmed);
                arena.fun_custom(RegionKind::Base, sym, &arg_ids)
            }
        } else {
            let sym = arena.symbol(trimmed);
            arena.fun_custom(RegionKind::Base, sym, &arg_ids)
        };
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Native helper: builds a `Piecewise((expr0, cond0), ...)` node.
    #[doc(hidden)]
    pub fn piecewise_native(&self, branches: &[(&ZymExpr, &ZymExpr)]) -> Result<ZymExpr> {
        if branches.is_empty() {
            return Err(invalid(
                "piecewise() needs at least one [expr, cond] branch",
            ));
        }
        let mut children = Vec::with_capacity(branches.len() * 2);
        for (expr, cond) in branches {
            self.ensure_expr_ctx(expr)?;
            self.ensure_expr_ctx(cond)?;
            children.push(expr.id);
            children.push(cond.id);
        }
        let arena = self.state.read()?;
        let id = arena.intern_ext(
            RegionKind::Base,
            ExtNode::new(ExtKind::Piecewise, 0, 0, 0),
            &children,
        );
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Native helper: solves `expr_or_rel` for `var_name`.
    #[doc(hidden)]
    pub fn solve_native(&self, expr_or_rel: &ZymExpr, var_name: &str) -> Result<Vec<ZymExpr>> {
        self.ensure_expr_ctx(expr_or_rel)?;
        let var = self.symbol(var_name)?;
        expr_or_rel.solve(&var)
    }

    /// Native helper: solves a relational `rel` for `var_name`.
    #[doc(hidden)]
    pub fn solve_inequality_native(&self, rel: &ZymExpr, var_name: &str) -> Result<ZymExpr> {
        self.ensure_expr_ctx(rel)?;
        let var = self.symbol(var_name)?;
        rel.solve_inequality(&var)
    }
}

pub(crate) fn predicate_assumption(pred: Predicate) -> Assumptions {
    match pred {
        Predicate::Real => Assumptions::REAL,
        Predicate::Complex => Assumptions::COMPLEX,
        Predicate::Integer => Assumptions::INTEGER,
        Predicate::Rational => Assumptions::RATIONAL,
        Predicate::Positive => Assumptions::POSITIVE,
        Predicate::NonNegative => Assumptions::NONNEGATIVE,
        Predicate::Negative => Assumptions::NEGATIVE,
        Predicate::NonPositive => Assumptions::NONPOSITIVE,
        Predicate::NonZero => Assumptions::NONZERO,
        Predicate::Finite => Assumptions::FINITE,
        Predicate::Even => Assumptions::EVEN,
        Predicate::Odd => Assumptions::ODD,
        Predicate::Zero => Assumptions::ZERO,
    }
}

pub(crate) fn parse_predicate(name: &str) -> Result<(Predicate, Assumptions)> {
    let norm = name.trim().to_ascii_lowercase();
    match norm.as_str() {
        "real" => Ok((Predicate::Real, Assumptions::REAL)),
        "complex" => Ok((Predicate::Complex, Assumptions::COMPLEX)),
        "integer" => Ok((Predicate::Integer, Assumptions::INTEGER)),
        "rational" => Ok((Predicate::Rational, Assumptions::RATIONAL)),
        "positive" => Ok((Predicate::Positive, Assumptions::POSITIVE)),
        "nonnegative" | "non_negative" | "non-negative" => {
            Ok((Predicate::NonNegative, Assumptions::NONNEGATIVE))
        }
        "negative" => Ok((Predicate::Negative, Assumptions::NEGATIVE)),
        "nonpositive" | "non_positive" | "non-positive" => {
            Ok((Predicate::NonPositive, Assumptions::NONPOSITIVE))
        }
        "nonzero" | "non_zero" | "non-zero" => Ok((Predicate::NonZero, Assumptions::NONZERO)),
        "finite" => Ok((Predicate::Finite, Assumptions::FINITE)),
        "even" => Ok((Predicate::Even, Assumptions::EVEN)),
        "odd" => Ok((Predicate::Odd, Assumptions::ODD)),
        "zero" => Ok((Predicate::Zero, Assumptions::ZERO)),
        _ => Err(invalid(format!("unknown predicate {name:?}"))),
    }
}

fn builtin_fun_kind(name: &str) -> Option<FunKind> {
    match name {
        "sin" => Some(FunKind::Sin),
        "cos" => Some(FunKind::Cos),
        "tan" => Some(FunKind::Tan),
        "cot" => Some(FunKind::Cot),
        "sec" => Some(FunKind::Sec),
        "csc" => Some(FunKind::Csc),
        "exp" => Some(FunKind::Exp),
        "log" | "ln" => Some(FunKind::Log),
        "sqrt" => Some(FunKind::Sqrt),
        "abs" | "Abs" => Some(FunKind::Abs),
        "sinh" => Some(FunKind::Sinh),
        "cosh" => Some(FunKind::Cosh),
        "tanh" => Some(FunKind::Tanh),
        "asin" | "arcsin" => Some(FunKind::Asin),
        "atan" | "arctan" => Some(FunKind::Atan),
        _ => None,
    }
}

fn parse_const_id(name: &str) -> Option<ConstId> {
    match name.trim() {
        "pi" => Some(ConstId::Pi),
        "e" | "E" | "const_e" | "euler_e" => Some(ConstId::E),
        "i" | "I" | "const_i" => Some(ConstId::I),
        "oo" | "inf" | "infinity" | "Infinity" => Some(ConstId::Infinity),
        "-oo" | "-inf" | "-infinity" | "neginfinity" | "NegInfinity" => Some(ConstId::NegInfinity),
        "nan" | "NaN" => Some(ConstId::NaN),
        "zoo" | "complexinfinity" | "ComplexInfinity" => Some(ConstId::Zoo),
        "eulergamma" | "EulerGamma" | "gamma" => Some(ConstId::EulerGamma),
        "catalan" | "Catalan" => Some(ConstId::Catalan),
        "goldenratio" | "GoldenRatio" | "phi" => Some(ConstId::GoldenRatio),
        _ => None,
    }
}

/// Splits a `symbols("x y, z")` argument into names.
fn split_names(text: &str) -> Vec<&str> {
    text.split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .collect()
}

/// Validates a raw `ZymExpr.rawId()` against this context's base region.
fn validate_base_id(arena: &Arena, raw: u32) -> Result<ExprId> {
    if raw & ExprId::SCRATCH_BIT != 0 || raw as usize >= arena.region(RegionKind::Base).node_count()
    {
        return Err(invalid(format!(
            "expression id {raw} is not a live base expression in this context"
        )));
    }
    Ok(ExprId(raw))
}

#[wasm_bindgen]
impl ZymContext {
    /// Creates an isolated expression universe.
    ///
    /// `shards` is the arena shard count (default 8, clamped to `1..=64`).
    #[wasm_bindgen(constructor)]
    pub fn new(shards: Option<u32>) -> ZymContext {
        let shards = shards.unwrap_or(8).clamp(1, 64) as usize;
        Self::from_state(Arc::new(CtxState::new(shards)))
    }

    /// Registers one symbol.
    pub fn symbol(&self, name: &str) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let sym = self.state.symbol(&arena, name)?;
        let id = arena.intern_sym(RegionKind::Base, sym);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Returns a fresh symbol named `prefix + n` that cannot collide with any
    /// symbol already registered in this context.
    #[wasm_bindgen(js_name = freshSymbol)]
    pub fn fresh_symbol(&self, prefix: &str) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        loop {
            let n = self.state.fresh.fetch_add(1, Ordering::Relaxed) + 1;
            let name = format!("{prefix}{n}");
            if arena.symbols.lookup(&name).is_some() {
                continue;
            }
            let sym = self.state.symbol(&arena, &name)?;
            return Ok(ZymExpr::new(
                Arc::clone(&self.state),
                arena.intern_sym(RegionKind::Base, sym),
            ));
        }
    }

    /// `ctx.symbols("x y")` → `[x, y]` (always an array in JavaScript).
    pub fn symbols(&self, names: &str) -> Result<Vec<ZymExpr>> {
        let names = split_names(names);
        if names.is_empty() {
            return Err(invalid("symbols() needs at least one name"));
        }
        let arena = self.state.read()?;
        let mut out = Vec::with_capacity(names.len());
        for name in &names {
            let sym = self.state.symbol(&arena, name)?;
            let id = arena.intern_sym(RegionKind::Base, sym);
            out.push(ZymExpr::new(Arc::clone(&self.state), id));
        }
        Ok(out)
    }

    /// Parses infix text inside this context.
    ///
    /// `circuit` enables `||` as the parallel operator; `implicitMul` enables
    /// `2x` / `(x+1)(x-1)` juxtaposition.
    pub fn parse(
        &self,
        text: &str,
        circuit: Option<bool>,
        implicit_mul: Option<bool>,
    ) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let cfg = zym_syntax::ParseConfig {
            implicit_mul: implicit_mul.unwrap_or(true),
            circuit_parallel_op: circuit.unwrap_or(false),
            ..zym_syntax::ParseConfig::default()
        };
        let id = zym_syntax::parse_infix_with_config(&arena, text, &cfg)
            .map_err(crate::error::from_parse)?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Parses LaTeX inside this context.
    #[wasm_bindgen(js_name = parseLatex)]
    pub fn parse_latex(&self, text: &str, split_multichar_vars: Option<bool>) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let cfg = zym_syntax::LatexConfig {
            split_multichar_vars: split_multichar_vars.unwrap_or(true),
            ..zym_syntax::LatexConfig::default()
        };
        let id = zym_syntax::parse_latex_with_config(&arena, text, &cfg)
            .map_err(crate::error::from_parse)?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Deep-copies an expression (from any context) into this one.
    #[wasm_bindgen(js_name = importExpr)]
    pub fn import_expr(&self, expr: &ZymExpr) -> Result<ZymExpr> {
        if Arc::ptr_eq(&self.state, &expr.ctx) {
            return Ok(ZymExpr::new(Arc::clone(&self.state), expr.id));
        }
        let src = expr.ctx.read()?;
        let dst = self.state.write()?;
        let id = dst
            .copy_expr_from(&src, expr.id, RegionKind::Base)
            .ok_or_else(|| invalid("expression could not be copied into the target context"))?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Interns an exact integer from a decimal string / JS number / BigInt.
    pub fn integer(&self, value: JsValue) -> Result<ZymExpr> {
        let text = crate::expr::js_integer_text(&value, "integer()")?;
        let arena = self.state.read()?;
        let id = crate::expr::big_int_from_str(&arena, &text)?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Interns the exact rational `num / den`.
    pub fn rational(&self, num: JsValue, den: JsValue) -> Result<ZymExpr> {
        let num = crate::expr::js_integer_text(&num, "rational() numerator")?;
        let den = crate::expr::js_integer_text(&den, "rational() denominator")?;
        let arena = self.state.read()?;
        let id = crate::expr::rational_from_str(&arena, &num, &den)?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Interns an inexact `f64` leaf.
    #[wasm_bindgen(js_name = floatVal)]
    pub fn float_val(&self, x: f64) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let id = arena.float(RegionKind::Base, x);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Interns an arbitrary-precision decimal/scientific literal.
    #[wasm_bindgen(js_name = bigFloat)]
    pub fn big_float(&self, s: &str, dps: u32) -> Result<ZymExpr> {
        let value = zym_core::BigFloat::parse_decimal(s, zym_core::dps_to_prec(dps.max(1)))
            .map_err(|e| invalid(format!("invalid bigfloat literal: {e}")))?;
        let arena = self.state.read()?;
        let id = arena.bigfloat(RegionKind::Base, value);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// `ctx.parallel([a, b, ...])`: `a || b = 1 / (1/a + 1/b)`.
    pub fn parallel(&self, exprs: &js_sys::Array) -> Result<ZymExpr> {
        if exprs.length() == 0 {
            return Err(invalid("parallel() needs at least one expression"));
        }
        let arena = self.state.read()?;
        let mut ids = Vec::with_capacity(exprs.length() as usize);
        for item in exprs.iter() {
            ids.push(crate::expr::coerce(
                &arena,
                &self.state,
                &item,
                "parallel() element",
            )?);
        }
        let id = arena.parallel(RegionKind::Base, &ids);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Batch-compiles expressions sharing `(vars, params)` with one shared
    /// skeleton cache.
    ///
    /// Returns one `ZymCompiledProgram` per input expression, in order.
    /// Available in the `circuit-lite` bundle: it never touches `zym-groebner`
    /// or `zym-calculus`.
    #[wasm_bindgen(js_name = compileBatch)]
    pub fn compile_batch(
        &self,
        exprs: &js_sys::Array,
        vars: &js_sys::Array,
        params: &js_sys::Array,
    ) -> Result<js_sys::Array> {
        let (expr_ids, var_syms, param_syms) = {
            let arena = self.state.read()?;
            let mut expr_ids = Vec::with_capacity(exprs.length() as usize);
            for item in exprs.iter() {
                expr_ids.push(crate::expr::coerce(
                    &arena,
                    &self.state,
                    &item,
                    "compileBatch() expression",
                )?);
            }
            let collect = |items: &js_sys::Array, what: &str| -> Result<Vec<SymbolId>> {
                let mut out = Vec::with_capacity(items.length() as usize);
                for item in items.iter() {
                    let id = crate::expr::coerce(&arena, &self.state, &item, what)?;
                    out.push(
                        crate::expr::expr_symbol(&arena, id)
                            .map_err(|_| invalid(format!("{what} must be symbols")))?,
                    );
                }
                Ok(out)
            };
            let var_syms = collect(vars, "compileBatch() vars")?;
            let param_syms = collect(params, "compileBatch() params")?;
            (expr_ids, var_syms, param_syms)
        };
        let (compiled, _stats) = {
            let arena = self.state.read()?;
            zym_circuit::compile_batch(
                &arena,
                &expr_ids,
                &var_syms,
                &param_syms,
                zym_jit::CompileConfig::default(),
            )
        };
        let out = js_sys::Array::new();
        for result in compiled {
            let program = result.map_err(crate::error::from_jit)?;
            out.push(&JsValue::from(crate::compiled::ZymCompiledProgram::new(
                program.program().clone(),
            )));
        }
        Ok(out)
    }

    /// Solves a parametric (possibly nonlinear) system by triangular
    /// elimination.
    ///
    /// Returns one array of `[variable, value]` expression pairs per branch.
    /// Available in the `circuit-lite` bundle: it never touches `zym-groebner`
    /// or `zym-calculus`.
    #[wasm_bindgen(js_name = solveParametric)]
    pub fn solve_parametric(&self, eqs: &js_sys::Array, vars: &js_sys::Array) -> Result<JsValue> {
        let (eq_ids, var_syms, var_exprs) = {
            let arena = self.state.read()?;
            let mut eq_ids = Vec::with_capacity(eqs.length() as usize);
            for item in eqs.iter() {
                let id =
                    crate::expr::coerce(&arena, &self.state, &item, "solveParametric() equation")?;
                eq_ids.push(id);
            }
            let mut var_syms = Vec::with_capacity(vars.length() as usize);
            let mut var_exprs = Vec::with_capacity(vars.length() as usize);
            for item in vars.iter() {
                let id =
                    crate::expr::coerce(&arena, &self.state, &item, "solveParametric() variable")?;
                var_syms.push(
                    crate::expr::expr_symbol(&arena, id)
                        .map_err(|_| invalid("solveParametric() variables must be symbols"))?,
                );
                var_exprs.push(ZymExpr::new(Arc::clone(&self.state), id));
            }
            (eq_ids, var_syms, var_exprs)
        };
        let solutions = {
            let arena = self.state.read()?;
            zym_rules::solve_system_parametric(&arena, &eq_ids, &var_syms)
                .ok_or_else(|| invalid("parametric system is not triangularly solvable"))?
        };
        let out = js_sys::Array::new();
        for solution in solutions {
            let row = js_sys::Array::new();
            for (sym, solved) in solution {
                let var = var_exprs
                    .iter()
                    .zip(var_syms.iter())
                    .find(|(_, s)| **s == sym)
                    .map(|(e, _)| e.id)
                    .ok_or_else(|| invalid("solver returned an unknown variable"))?;
                let pair = js_sys::Array::new();
                pair.push(&ZymExpr::new(Arc::clone(&self.state), var).into());
                pair.push(&ZymExpr::new(Arc::clone(&self.state), solved).into());
                row.push(&pair);
            }
            out.push(&row);
        }
        Ok(out.into())
    }

    /// DM-decomposed parametric solve with non-degeneracy conditions.
    ///
    /// Returns one `[assignments, nonDegeneracy]` pair per branch, where
    /// `assignments` is an array of `[variable, value]` expression pairs.
    /// Available in the `circuit-lite` bundle: it never touches
    /// `zym-groebner` or `zym-calculus`.
    #[wasm_bindgen(js_name = solveParametricGuarded)]
    pub fn solve_parametric_guarded(
        &self,
        eqs: &js_sys::Array,
        vars: &js_sys::Array,
    ) -> Result<JsValue> {
        let (eq_ids, var_syms) =
            {
                let arena = self.state.read()?;
                let mut eq_ids = Vec::with_capacity(eqs.length() as usize);
                for item in eqs.iter() {
                    eq_ids.push(crate::expr::coerce(
                        &arena,
                        &self.state,
                        &item,
                        "solveParametricGuarded() equation",
                    )?);
                }
                let mut var_syms = Vec::with_capacity(vars.length() as usize);
                for item in vars.iter() {
                    let id = crate::expr::coerce(
                        &arena,
                        &self.state,
                        &item,
                        "solveParametricGuarded() variable",
                    )?;
                    var_syms.push(crate::expr::expr_symbol(&arena, id).map_err(|_| {
                        invalid("solveParametricGuarded() variables must be symbols")
                    })?);
                }
                (eq_ids, var_syms)
            };
        let branches = {
            let arena = self.state.read()?;
            zym_rules::solve_system_parametric_guarded(&arena, &eq_ids, &var_syms).map_err(|e| {
                match e {
                    zym_rules::ParametricSolveError::CapacityExceeded => {
                        invalid("parametric system exceeded the capacity budget")
                    }
                    zym_rules::ParametricSolveError::Unsupported => {
                        invalid("parametric system is outside the supported DM router")
                    }
                }
            })?
        };
        let out = js_sys::Array::new();
        for branch in branches {
            let assignments = js_sys::Array::new();
            for (var, value) in branch.assignments {
                let pair = js_sys::Array::new();
                pair.push(&ZymExpr::new(Arc::clone(&self.state), var).into());
                pair.push(&ZymExpr::new(Arc::clone(&self.state), value).into());
                assignments.push(&pair);
            }
            let guards = js_sys::Array::new();
            for guard in branch.non_degeneracy {
                guards.push(&ZymExpr::new(Arc::clone(&self.state), guard).into());
            }
            let tuple = js_sys::Array::new();
            tuple.push(&assignments);
            tuple.push(&guards);
            out.push(&tuple);
        }
        Ok(out.into())
    }

    /// Wraps a context-local raw expression id produced by `ZymExpr.rawId()`.
    ///
    /// The id is validated against this context's base region before use, so a
    /// forged or out-of-range number is a clean `JsError`, never an
    /// out-of-bounds arena access.
    #[wasm_bindgen(js_name = fromRawId)]
    pub fn from_raw_id(&self, id: u32) -> Result<ZymExpr> {
        let arena = self.state.read()?;
        let id = validate_base_id(&arena, id)?;
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Batch-simplifies context-local raw ids, returning raw ids.
    ///
    /// This is the zero-wrapper fast path for large batches: no `ZymExpr`
    /// object is created per input or output. Every id is bounds-checked in
    /// Rust first; ids are only meaningful in the context that produced them.
    #[wasm_bindgen(js_name = simplifyExprIds)]
    pub fn simplify_expr_ids(&self, ids: &[u32]) -> Result<Vec<u32>> {
        let expr_ids = {
            let arena = self.state.read()?;
            ids.iter()
                .map(|&raw| validate_base_id(&arena, raw))
                .collect::<Result<Vec<_>>>()?
        };
        let out = {
            let mut arena = self.state.write()?;
            zym_rules::simplify_fast_batch(&mut arena, &expr_ids)
        };
        Ok(out.into_iter().map(|id| id.0).collect())
    }

    /// Lightweight accounting used by the zero-leak audits.
    pub fn stats(&self) -> Result<JsValue> {
        let s = self.arena_stats()?;
        let d = js_sys::Object::new();
        let set = |k: &str, v: f64| js_sys::Reflect::set(&d, &JsValue::from_str(k), &v.into());
        set("baseNodes", s.base_nodes as f64)
            .map_err(|_| crate::error::err("engine error: cannot build stats object"))?;
        set("scratchNodes", s.scratch_nodes as f64)
            .map_err(|_| crate::error::err("engine error: cannot build stats object"))?;
        set("baseBig", s.base_big as f64)
            .map_err(|_| crate::error::err("engine error: cannot build stats object"))?;
        Ok(d.into())
    }

    /// Declares `sym` positive for subsequent simplification/queries.
    #[wasm_bindgen(js_name = assumePositive)]
    pub fn assume_positive(&self, sym: &str) -> Result<()> {
        self.state.assume(sym, Assumptions::POSITIVE)
    }

    /// Declares `sym` real for subsequent simplification/queries.
    #[wasm_bindgen(js_name = assumeReal)]
    pub fn assume_real(&self, sym: &str) -> Result<()> {
        self.state.assume(sym, Assumptions::REAL)
    }

    /// Declares `predicate` on `symbol` (a `ZymExpr` symbol or string name).
    pub fn assume(&self, symbol: &JsValue, predicate: &str) -> Result<()> {
        let (_, bit) = parse_predicate(predicate)?;
        let name = {
            let arena = self.state.read()?;
            let sym = crate::expr::coerce_symbol(&arena, &self.state, symbol, "assume() symbol")?;
            arena.symbols.name(sym).to_string()
        };
        self.state.assume(&name, bit)
    }

    /// Retracts `predicate` (or all predicates when omitted) from `symbol`.
    pub fn unassume(&self, symbol: &JsValue, predicate: Option<String>) -> Result<()> {
        let bit = match predicate.as_deref() {
            Some(p) => Some(parse_predicate(p)?.1),
            None => None,
        };
        let name = {
            let arena = self.state.read()?;
            let sym = crate::expr::coerce_symbol(&arena, &self.state, symbol, "unassume() symbol")?;
            arena.symbols.name(sym).to_string()
        };
        self.state.unassume(&name, bit);
        Ok(())
    }

    /// Forgets every requested assumption.
    #[wasm_bindgen(js_name = clearAssumptions)]
    pub fn clear_assumptions(&self) {
        self.state.clear_assumptions();
    }

    /// Returns `{ [symbol]: string[] }` listing all active context assumptions.
    #[wasm_bindgen(js_name = listAssumptions)]
    pub fn list_assumptions(&self) -> Result<JsValue> {
        let entries = self.state.list_assumptions_raw();
        let obj = js_sys::Object::new();
        for (name, preds) in entries {
            let arr = js_sys::Array::new();
            for p in preds {
                arr.push(&JsValue::from_str(&p));
            }
            js_sys::Reflect::set(&obj, &JsValue::from_str(&name), &arr)
                .map_err(|_| crate::error::err("engine error: cannot build assumptions map"))?;
        }
        Ok(obj.into())
    }

    /// 3-valued predicate query (`true`, `false`, or `undefined` for unknown).
    pub fn ask(&self, expr: &ZymExpr, predicate: &str) -> Result<Option<bool>> {
        self.ensure_expr_ctx(expr)?;
        expr.ask(predicate)
    }

    /// Refines `expr` using the context's active assumptions.
    pub fn refine(&self, expr: &ZymExpr) -> Result<ZymExpr> {
        self.ensure_expr_ctx(expr)?;
        expr.refine()
    }

    /// Simplifies `expr` under the context's active assumptions.
    #[wasm_bindgen(js_name = simplifyWithAssumptions)]
    pub fn simplify_with_assumptions(&self, expr: &ZymExpr) -> Result<ZymExpr> {
        self.ensure_expr_ctx(expr)?;
        expr.simplify_with_assumptions()
    }

    /// Alias for `parseLatex(text, splitMulticharVars)`.
    #[wasm_bindgen(js_name = fromLatex)]
    pub fn from_latex(&self, text: &str, split_multichar_vars: Option<bool>) -> Result<ZymExpr> {
        self.parse_latex(text, split_multichar_vars)
    }

    /// Non-throwing infix parse returning `{ ok, expr?, error?: { kind, message, start, end, byteStart, byteEnd } }`.
    #[wasm_bindgen(js_name = parseChecked)]
    pub fn parse_checked(
        &self,
        text: &str,
        circuit: Option<bool>,
        implicit_mul: Option<bool>,
    ) -> Result<ZymParseResult> {
        let arena = self.state.read()?;
        let cfg = zym_syntax::ParseConfig {
            implicit_mul: implicit_mul.unwrap_or(true),
            circuit_parallel_op: circuit.unwrap_or(false),
            ..zym_syntax::ParseConfig::default()
        };
        Ok(
            match zym_syntax::parse_infix_with_config(&arena, text, &cfg) {
                Ok(id) => ZymParseResult::from_ok(ZymExpr::new(Arc::clone(&self.state), id)),
                Err(err) => ZymParseResult::from_parse_err(text, err),
            },
        )
    }

    /// Non-throwing LaTeX parse returning `{ ok, expr?, error? }`.
    #[wasm_bindgen(js_name = fromLatexChecked)]
    pub fn from_latex_checked(
        &self,
        text: &str,
        split_multichar_vars: Option<bool>,
    ) -> Result<ZymParseResult> {
        let arena = self.state.read()?;
        let cfg = zym_syntax::LatexConfig {
            split_multichar_vars: split_multichar_vars.unwrap_or(true),
            ..zym_syntax::LatexConfig::default()
        };
        Ok(
            match zym_syntax::parse_latex_with_config(&arena, text, &cfg) {
                Ok(id) => ZymParseResult::from_ok(ZymExpr::new(Arc::clone(&self.state), id)),
                Err(err) => ZymParseResult::from_parse_err(text, err),
            },
        )
    }

    /// Alias for `fromLatexChecked`.
    #[wasm_bindgen(js_name = parseLatexChecked)]
    pub fn parse_latex_checked(
        &self,
        text: &str,
        split_multichar_vars: Option<bool>,
    ) -> Result<ZymParseResult> {
        self.from_latex_checked(text, split_multichar_vars)
    }

    /// Relation `lhs == rhs`.
    pub fn eq(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Eq, lhs, rhs)
    }

    /// Relation `lhs != rhs`.
    pub fn ne(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Ne, lhs, rhs)
    }

    /// Relation `lhs < rhs`.
    pub fn lt(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Lt, lhs, rhs)
    }

    /// Relation `lhs <= rhs`.
    pub fn le(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Le, lhs, rhs)
    }

    /// Relation `lhs > rhs`.
    pub fn gt(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Gt, lhs, rhs)
    }

    /// Relation `lhs >= rhs`.
    pub fn ge(&self, lhs: &JsValue, rhs: &JsValue) -> Result<ZymExpr> {
        self.relation_js(RelOp::Ge, lhs, rhs)
    }

    /// Solves an expression (`expr = 0`) or relational (`lhs <op> rhs`) for `var`.
    pub fn solve(&self, expr_or_rel: &ZymExpr, var: &JsValue) -> Result<Vec<ZymExpr>> {
        self.ensure_expr_ctx(expr_or_rel)?;
        let var_expr = {
            let arena = self.state.read()?;
            let sym = crate::expr::coerce_symbol(&arena, &self.state, var, "solve() variable")?;
            ZymExpr::new(
                Arc::clone(&self.state),
                arena.intern_sym(RegionKind::Base, sym),
            )
        };
        expr_or_rel.solve(&var_expr)
    }

    /// Solves a univariate inequality or relation `rel` for `var`, returning a set expression.
    #[wasm_bindgen(js_name = solveInequality)]
    pub fn solve_inequality(&self, rel: &ZymExpr, var: &JsValue) -> Result<ZymExpr> {
        self.ensure_expr_ctx(rel)?;
        let var_expr = {
            let arena = self.state.read()?;
            let sym =
                crate::expr::coerce_symbol(&arena, &self.state, var, "solveInequality() variable")?;
            ZymExpr::new(
                Arc::clone(&self.state),
                arena.intern_sym(RegionKind::Base, sym),
            )
        };
        rel.solve_inequality(&var_expr)
    }

    /// Builds a built-in or custom function node `name(args...)`.
    pub fn func(&self, name: &str, args: &js_sys::Array) -> Result<ZymExpr> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err(invalid("func() name cannot be empty"));
        }
        let arena = self.state.read()?;
        let mut arg_ids = Vec::with_capacity(args.length() as usize);
        for item in args.iter() {
            arg_ids.push(crate::expr::coerce(
                &arena,
                &self.state,
                &item,
                "func() argument",
            )?);
        }
        let id = if arg_ids.len() == 1 {
            if let Some(kind) = builtin_fun_kind(trimmed) {
                arena.fun(RegionKind::Base, kind, &arg_ids)
            } else {
                let sym = arena.symbol(trimmed);
                arena.fun_custom(RegionKind::Base, sym, &arg_ids)
            }
        } else {
            let sym = arena.symbol(trimmed);
            arena.fun_custom(RegionKind::Base, sym, &arg_ids)
        };
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Builds a `Piecewise((expr0, cond0), ...)` node from `[expr, cond]` pairs.
    pub fn piecewise(&self, branches: &js_sys::Array) -> Result<ZymExpr> {
        if branches.length() == 0 {
            return Err(invalid(
                "piecewise() needs at least one [expr, cond] branch",
            ));
        }
        let arena = self.state.read()?;
        let mut children = Vec::with_capacity(branches.length() as usize * 2);
        for pair in branches.iter() {
            let arr = pair
                .dyn_into::<js_sys::Array>()
                .map_err(|_| invalid("piecewise() branches must be [expr, cond] arrays"))?;
            if arr.length() != 2 {
                return Err(invalid("piecewise() branch must have length 2"));
            }
            let expr_id = crate::expr::coerce(
                &arena,
                &self.state,
                &arr.get(0),
                "piecewise() branch expression",
            )?;
            let cond_val = arr.get(1);
            let cond_id = if let Some(b) = cond_val.as_bool() {
                let sym = arena.symbol(if b { "True" } else { "False" });
                arena.intern_sym(RegionKind::Base, sym)
            } else {
                crate::expr::coerce(
                    &arena,
                    &self.state,
                    &cond_val,
                    "piecewise() branch condition",
                )?
            };
            children.push(expr_id);
            children.push(cond_id);
        }
        let id = arena.intern_ext(
            RegionKind::Base,
            ExtNode::new(ExtKind::Piecewise, 0, 0, 0),
            &children,
        );
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Interns a named mathematical constant (`pi`, `e`, `i`, `oo`, `-oo`, `nan`, `zoo`, `eulergamma`, `catalan`, `goldenratio`).
    #[wasm_bindgen(js_name = constExpr)]
    pub fn const_expr(&self, name: &str) -> Result<ZymExpr> {
        let cid =
            parse_const_id(name).ok_or_else(|| invalid(format!("unknown constant {name:?}")))?;
        let arena = self.state.read()?;
        let id = arena.const_in_region(RegionKind::Base, cid);
        Ok(ZymExpr::new(Arc::clone(&self.state), id))
    }

    /// Diagnostics string, e.g. `<ZymContext #3>`.
    #[wasm_bindgen(js_name = toString)]
    pub fn fmt_to_string(&self) -> String {
        format!("<ZymContext #{}>", self.state.id)
    }
}
