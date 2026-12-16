//! The [`ZymExpr`] symbolic expression class.
//!
//! An expression is a cheap `(Arc<CtxState>, ExprId)` pair; the arena is
//! hash-consed, so equality is an id comparison and `hash64()` is the node's
//! content hash.
//!
//! ## Ownership redline
//!
//! Every binary operation takes `&self` and `&ZymExpr` — never `ZymExpr` by
//! value — so a JavaScript caller's operand object is *borrowed*, never moved
//! out of and freed. The same rule applies to the array-taking helpers
//! (`subs`, `parallel`, `compile`, ...): elements are borrowed through their
//! live heap pointer (see [`borrow`]).

use std::sync::Arc;

use malachite_nz::integer::Integer;
use wasm_bindgen::prelude::*;
use zym_core::{
    Arena, Assumptions, BigVal, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, RelOp,
    SymbolId, Tri,
};

use crate::context::CtxState;
use crate::error::{err, expect_expr, invalid, Result};

/// A symbolic expression bound to its [`crate::ZymContext`].
#[wasm_bindgen]
pub struct ZymExpr {
    pub(crate) ctx: Arc<CtxState>,
    pub(crate) id: ExprId,
}

/// `(expression, status)` returned by `cancelWithStatus()`.
#[wasm_bindgen]
pub struct ZymCancelResult {
    expr: ZymExpr,
    status: String,
}

#[wasm_bindgen]
impl ZymCancelResult {
    #[wasm_bindgen(getter)]
    pub fn expr(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.expr.ctx), self.expr.id)
    }

    #[wasm_bindgen(getter)]
    pub fn status(&self) -> String {
        self.status.clone()
    }
}

/// `(poly, var, index)` returned by `rootOfParts()`.
#[wasm_bindgen]
pub struct ZymRootOfParts {
    poly: ZymExpr,
    var: ZymExpr,
    index: u32,
}

#[wasm_bindgen]
impl ZymRootOfParts {
    #[wasm_bindgen(getter)]
    pub fn poly(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.poly.ctx), self.poly.id)
    }

    #[wasm_bindgen(getter)]
    pub fn var(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.var.ctx), self.var.id)
    }

    #[wasm_bindgen(getter)]
    pub fn index(&self) -> u32 {
        self.index
    }
}

/// One `(factor/root, multiplicity)` pair.
#[wasm_bindgen]
pub struct ZymFactor {
    factor: ZymExpr,
    multiplicity: u32,
}

#[wasm_bindgen]
impl ZymFactor {
    #[wasm_bindgen(getter)]
    pub fn factor(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.factor.ctx), self.factor.id)
    }

    #[wasm_bindgen(getter)]
    pub fn multiplicity(&self) -> u32 {
        self.multiplicity
    }
}

impl ZymExpr {
    pub(crate) fn new(ctx: Arc<CtxState>, id: ExprId) -> Self {
        Self { ctx, id }
    }

    fn ensure_same_ctx(&self, other: &ZymExpr) -> Result<()> {
        if Arc::ptr_eq(&self.ctx, &other.ctx) {
            Ok(())
        } else {
            Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ))
        }
    }

    /// Runs a read-only rewrite.
    fn rewrite(&self, f: impl FnOnce(&Arena, ExprId) -> ExprId) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(Arc::clone(&self.ctx), f(&arena, self.id)))
    }

    /// Runs a rewrite that needs `&mut Arena` (circuit folding).
    fn rewrite_mut(&self, f: impl FnOnce(&mut Arena, ExprId) -> ExprId) -> Result<ZymExpr> {
        let mut arena = self.ctx.write()?;
        Ok(ZymExpr::new(Arc::clone(&self.ctx), f(&mut arena, self.id)))
    }

    fn symbol_of(&self, arena: &Arena, var: &ZymExpr, what: &str) -> Result<SymbolId> {
        self.ensure_same_ctx(var)?;
        expr_symbol(arena, var.id).map_err(|_| invalid(format!("{what} must be a single symbol")))
    }

    fn binary(&self, other: &ZymExpr, op: &str) -> Result<ZymExpr> {
        self.ensure_same_ctx(other)?;
        let arena = self.ctx.read()?;
        let (l, r) = (self.id, other.id);
        let id = match op {
            "+" => arena.add(RegionKind::Base, &[l, r]),
            "-" => arena.sub(RegionKind::Base, l, r),
            "*" => arena.mul(RegionKind::Base, &[l, r]),
            "/" => div_expr(&arena, l, r),
            "**" => arena.pow(RegionKind::Base, l, r),
            _ => return Err(err("engine error: unknown operator")),
        };
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    fn relation(&self, other: &ZymExpr, op: RelOp) -> Result<ZymExpr> {
        self.ensure_same_ctx(other)?;
        let arena = self.ctx.read()?;
        let id = arena.relation(RegionKind::Base, op, self.id, other.id);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    fn relation_side(&self, left: bool, what: &str) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        match arena.ext_of(self.id) {
            Some(ext) if ext.kind == ExtKind::Relation => {
                let ch = arena.children_of(self.id);
                if ch.len() == 2 {
                    let id = ch[if left { 0 } else { 1 }];
                    return Ok(ZymExpr::new(Arc::clone(&self.ctx), id));
                }
            }
            _ => {}
        }
        Err(invalid(format!(
            "{what}() requires a relational expression"
        )))
    }
}

// ----------------------------------------------------------------------
// JS value → expression coercion
// ----------------------------------------------------------------------

/// Bulk JavaScript helper: extracts every `ZymExpr.__wbg_ptr` in one JS loop.
///
/// The per-element Rust path has to call `Reflect.get("constructor")`, read
/// `constructor.name` and UTF-8 decode it; on a 10,000-element batch that is
/// ~49% of the benchmark. This helper performs the same prototype check in JS,
/// writes the raw pointers into a `Uint32Array`, and returns all-zeroes when
/// any element is not a live `ZymExpr`, so the caller can fall back to the
/// fully general coercion path (numbers, strings, BigInt, mixed arrays).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen(inline_js = r#"
export function zym_expr_ptrs(arr) {
    const n = arr.length >>> 0;
    const out = new Uint32Array(n);
    if (n === 0) return out;
    const first = arr[0];
    if (first === null || first === undefined) return out;
    const proto = Object.getPrototypeOf(first);
    if (proto === null || !proto.constructor || proto.constructor.name !== 'ZymExpr') {
        return out;
    }
    for (let i = 0; i < n; i++) {
        const v = arr[i];
        if (v === null || v === undefined) return out;
        // Same class/prototype => same generated wrapper class.
        if (Object.getPrototypeOf(v) !== proto) return out;
        const p = v.__wbg_ptr;
        if (typeof p !== 'number' || p <= 0 || (p & 3) !== 0) return out;
        out[i] = p;
    }
    return out;
}
"#)]
extern "C" {
    #[wasm_bindgen(js_name = zym_expr_ptrs)]
    fn zym_expr_ptrs(array: &js_sys::Array) -> js_sys::Uint32Array;
}

thread_local! {
    /// Cached `ZymExpr` constructor function, learned on the first slow check.
    static EXPR_CTOR: std::cell::RefCell<Option<JsValue>> = const { std::cell::RefCell::new(None) };
    static KEY_CONSTRUCTOR: std::cell::RefCell<Option<JsValue>> = const { std::cell::RefCell::new(None) };
    static KEY_NAME: std::cell::RefCell<Option<JsValue>> = const { std::cell::RefCell::new(None) };
}

#[inline]
fn cached_key(
    slot: &'static std::thread::LocalKey<std::cell::RefCell<Option<JsValue>>>,
    text: &str,
) -> JsValue {
    slot.with(|cell| {
        let mut cell = cell.borrow_mut();
        cell.get_or_insert_with(|| JsValue::from_str(text)).clone()
    })
}

/// Reads the live heap pointer of a JavaScript `ZymExpr` object.
///
/// `wasm-bindgen` stores it in the generated wrapper's `__wbg_ptr` property
/// (the same field its own `&T` argument glue reads). A freed/destroyed object
/// has a zero pointer, which is reported instead of dereferenced.
///
/// The constructor identity is cached after the first verified call, so the
/// steady-state check is one `Reflect.get` plus a function comparison instead
/// of two reflect calls and a UTF-8 decode of `constructor.name` per element.
#[inline]
fn live_ptr(value: &JsValue) -> Option<u32> {
    if value.is_null() || value.is_undefined() {
        return None;
    }
    // Only a `ZymExpr` wrapper may be treated as one: check the generated
    // class so passing a `ZymMatrix`/`ZymContext` is a clean error rather
    // than a reinterpreted pointer.
    let ctor_key = cached_key(&KEY_CONSTRUCTOR, "constructor");
    let ctor = js_sys::Reflect::get(value, &ctor_key).ok()?;
    let cached = EXPR_CTOR.with(|cell| cell.borrow().clone());
    let is_expr = match cached {
        Some(cached) => JsValue::eq(&cached, &ctor),
        None => {
            let name_key = cached_key(&KEY_NAME, "name");
            let name = js_sys::Reflect::get(&ctor, &name_key).ok()?;
            let ok = name.as_string().as_deref() == Some("ZymExpr");
            if ok {
                EXPR_CTOR.with(|cell| *cell.borrow_mut() = Some(ctor));
            }
            ok
        }
    };
    if !is_expr {
        return None;
    }
    let p = js_sys::Reflect::get(value, &JsValue::from_str("__wbg_ptr")).ok()?;
    let n = p.as_f64()?;
    // Reject anything that cannot be a live wasm pointer: zero, negative,
    // fractional, out of u32 range or unaligned.
    if !n.is_finite() || n <= 0.0 || n.fract() != 0.0 || n > u32::MAX as f64 || (n as u32) % 4 != 0
    {
        return None;
    }
    Some(n as u32)
}

/// Rebuilds an owned snapshot from a validated `__wbg_ptr` word.
#[inline]
fn snapshot_from_ptr(ptr: u32) -> ZymExpr {
    use wasm_bindgen::convert::RefFromWasmAbi;

    // The ABI of an exported class is `WasmPtr<WasmRefCell<ZymExpr>>`; rebuild
    // it from the word the JS wrapper stores.
    type ExprAbi = <ZymExpr as RefFromWasmAbi>::Abi;
    let abi: ExprAbi = wasm_bindgen::__rt::WasmPtr::from_usize(ptr as usize);
    // SAFETY: the caller obtained `ptr` from a live wrapper (either
    // `Reflect.get("__wbg_ptr")` after the class check, or the JS bulk helper
    // which validates the prototype and pointer before writing it).
    let anchor = unsafe { <ZymExpr as RefFromWasmAbi>::ref_from_abi(abi) };
    // Copy while the guard pins the allocation. No reference escapes.
    let snapshot = ZymExpr::new(Arc::clone(&anchor.ctx), anchor.id);
    drop(anchor);
    snapshot
}

/// Takes a safe snapshot of a `ZymExpr` out of a JavaScript value.
///
/// # Safety
///
/// [`live_ptr`] validates the JS object's shape; the raw pointer is still only
/// trusted to the extent that the caller's JavaScript is trusted not to forge
/// a `ZymExpr` wrapper or cross module instances (wasm-bindgen's own `&T`
/// argument glue has the same caveat).
pub(crate) fn borrow(value: &JsValue) -> Option<ZymExpr> {
    let ptr = live_ptr(value)?;
    Some(snapshot_from_ptr(ptr))
}

/// Snapshots every element of a JS array that is a live `ZymExpr`.
///
/// Returns `None` when the array contains anything else, in which case the
/// caller falls back to the general [`crate::ZymContext`] coercion path (numbers,
/// strings, BigInt, and clean type errors are unchanged).
pub(crate) fn array_expressions(items: &js_sys::Array) -> Option<Vec<ZymExpr>> {
    #[cfg(target_arch = "wasm32")]
    {
        let ptrs = zym_expr_ptrs(items);
        let raw = ptrs.to_vec();
        if raw.len() != items.length() as usize || raw.contains(&0) {
            return None;
        }
        Some(raw.into_iter().map(snapshot_from_ptr).collect())
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = items;
        None
    }
}

/// Reports whether the value is a live `ZymExpr` wrapper.
pub(crate) fn is_expr(value: &JsValue) -> bool {
    live_ptr(value).is_some()
}

/// Reads an exact integer argument from a JS number, BigInt or decimal string.
pub(crate) fn js_integer_text(value: &JsValue, what: &str) -> Result<String> {
    if value.is_undefined() || value.is_null() {
        return Err(invalid(format!("{what} needs an integer")));
    }
    if let Some(big) = value.dyn_ref::<js_sys::BigInt>() {
        return match big.to_string(10) {
            Ok(s) => Ok(String::from(s)),
            Err(_) => Err(invalid(format!("{what}: cannot read BigInt"))),
        };
    }
    if let Some(s) = value.as_string() {
        return Ok(s);
    }
    if let Some(f) = value.as_f64() {
        if f.is_finite() && f.fract() == 0.0 {
            return Ok(format!("{f:.0}"));
        }
    }
    Err(invalid(format!(
        "{what} must be an integer (number, bigint or decimal string)"
    )))
}

/// Parses a decimal integer into an exact `Int` node.
pub(crate) fn big_int_from_str(arena: &Arena, text: &str) -> Result<ExprId> {
    let trimmed = text.trim();
    let value = trimmed
        .parse::<Integer>()
        .map_err(|_| invalid(format!("cannot interpret {trimmed:?} as an integer")))?;
    let big = arena.big_for(RegionKind::Base);
    let coeff = Coeff8::demote(
        BigVal::from_parts(value, Integer::from(1u32))
            .ok_or_else(|| invalid("rational with a zero denominator"))?,
        big,
    );
    Ok(arena.intern_int(RegionKind::Base, coeff))
}

/// Interns `num / den` exactly.
pub(crate) fn rational_from_str(arena: &Arena, num: &str, den: &str) -> Result<ExprId> {
    let n = num
        .trim()
        .parse::<Integer>()
        .map_err(|_| invalid(format!("cannot interpret {num:?} as an integer")))?;
    let d = den
        .trim()
        .parse::<Integer>()
        .map_err(|_| invalid(format!("cannot interpret {den:?} as an integer")))?;
    let big = arena.big_for(RegionKind::Base);
    let coeff = Coeff8::demote(
        BigVal::from_parts(n, d).ok_or_else(|| invalid("rational with a zero denominator"))?,
        big,
    );
    Ok(arena.intern_int(RegionKind::Base, coeff))
}

/// Converts a JS value into an expression id in `arena`.
///
/// Accepts a `ZymExpr` (same context), a JS number, a BigInt and an exact
/// numeric literal string such as `"7"` or `"-3/4"`.
pub(crate) fn coerce(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    value: &JsValue,
    what: &str,
) -> Result<ExprId> {
    if let Some(e) = borrow(value) {
        if !Arc::ptr_eq(&e.ctx, ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        return Ok(e.id);
    }
    if let Some(big) = value.dyn_ref::<js_sys::BigInt>() {
        let text = big
            .to_string(10)
            .map_err(|_| invalid(format!("{what}: cannot read BigInt")))?;
        return big_int_from_str(arena, &String::from(text));
    }
    if let Some(f) = value.as_f64() {
        if f.is_finite() && f.fract() == 0.0 && f.abs() <= 9_007_199_254_740_992.0 {
            return Ok(arena.int(RegionKind::Base, f as i64));
        }
        return Ok(arena.float(RegionKind::Base, f));
    }
    if let Some(s) = value.as_string() {
        let text = s.trim();
        if let Some((n, d)) = text.split_once('/') {
            if n.trim().parse::<Integer>().is_ok() && d.trim().parse::<Integer>().is_ok() {
                return rational_from_str(arena, n, d);
            }
        }
        if text.parse::<Integer>().is_ok() {
            return big_int_from_str(arena, text);
        }
        return Err(invalid(format!(
            "{what} must be a ZymExpr or a number, got the string {s:?}"
        )));
    }
    Err(expect_expr(what))
}

/// Resolves a symbol argument given as a `ZymExpr` or a symbol name.
pub(crate) fn coerce_symbol(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    value: &JsValue,
    what: &str,
) -> Result<SymbolId> {
    if let Some(e) = borrow(value) {
        if !Arc::ptr_eq(&e.ctx, ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        return expr_symbol(arena, e.id)
            .map_err(|_| invalid(format!("{what} must be a single symbol")));
    }
    if let Some(name) = value.as_string() {
        return ctx.symbol(arena, &name);
    }
    Err(invalid(format!(
        "{what} must be a symbol expression or a symbol name"
    )))
}

/// Extracts the `SymbolId` of a `Sym` expression.
pub(crate) fn expr_symbol(arena: &Arena, id: ExprId) -> Result<SymbolId> {
    if arena.op(id) == Op::Sym {
        Ok(SymbolId(arena.node(id).payload))
    } else {
        Err(invalid("expected a single symbol"))
    }
}

/// `a / b` in canonical form (`a * b^-1`).
fn div_expr(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    let inv = arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, -1));
    arena.mul(RegionKind::Base, &[a, inv])
}

fn format_order(canonical: bool) -> zym_syntax::DisplayOrder {
    if canonical {
        zym_syntax::DisplayOrder::Canonical
    } else {
        zym_syntax::DisplayOrder::Pretty
    }
}

// ----------------------------------------------------------------------
// Exported expression API
// ----------------------------------------------------------------------

#[wasm_bindgen]
impl ZymExpr {
    // ---------------- Arithmetic ----------------

    /// `self + other`.
    pub fn add(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.binary(other, "+")
    }

    /// `self - other`.
    pub fn sub(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.binary(other, "-")
    }

    /// `self * other`.
    pub fn mul(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.binary(other, "*")
    }

    /// `self / other`.
    pub fn div(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.binary(other, "/")
    }

    /// `self ** other`.
    pub fn pow(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.binary(other, "**")
    }

    /// `-self`.
    pub fn neg(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            arena.neg(RegionKind::Base, self.id),
        ))
    }

    /// `self || other`: `1 / (1/self + 1/other)`.
    #[wasm_bindgen(js_name = parallel)]
    pub fn parallel_with(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.ensure_same_ctx(other)?;
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            arena.parallel(RegionKind::Base, &[self.id, other.id]),
        ))
    }

    /// Relation `self == other`.
    pub fn eq(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Eq)
    }

    /// Relation `self != other`.
    pub fn ne(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Ne)
    }

    /// Relation `self < other`.
    pub fn lt(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Lt)
    }

    /// Relation `self <= other`.
    pub fn le(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Le)
    }

    /// Relation `self > other`.
    pub fn gt(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Gt)
    }

    /// Relation `self >= other`.
    pub fn ge(&self, other: &ZymExpr) -> Result<ZymExpr> {
        self.relation(other, RelOp::Ge)
    }

    /// `true` when this expression is an `ExtKind::Relation` node.
    #[wasm_bindgen(js_name = isRelation)]
    pub fn is_relation(&self) -> Result<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Relation))
    }

    /// Relation operator (`"eq" | "ne" | "lt" | "le" | "gt" | "ge"`), or `undefined`.
    #[wasm_bindgen(js_name = relOp)]
    pub fn rel_op(&self) -> Result<Option<String>> {
        let arena = self.ctx.read()?;
        Ok(arena.ext_of(self.id).and_then(|ext| {
            (ext.kind == ExtKind::Relation)
                .then(|| RelOp::from_u16(ext.sub))
                .flatten()
                .map(|op| {
                    match op {
                        RelOp::Eq => "eq",
                        RelOp::Ne => "ne",
                        RelOp::Lt => "lt",
                        RelOp::Le => "le",
                        RelOp::Gt => "gt",
                        RelOp::Ge => "ge",
                    }
                    .to_string()
                })
        }))
    }

    /// Left-hand side of a relational expression.
    pub fn lhs(&self) -> Result<ZymExpr> {
        self.relation_side(true, "lhs")
    }

    /// Right-hand side of a relational expression.
    pub fn rhs(&self) -> Result<ZymExpr> {
        self.relation_side(false, "rhs")
    }

    /// Canonical structural equality (same context, same hash-consed id).
    pub fn equals(&self, other: &ZymExpr) -> Result<bool> {
        self.ensure_same_ctx(other)?;
        Ok(self.id == other.id)
    }

    /// Content hash of the root node, as a JavaScript `BigInt`.
    pub fn hash64(&self) -> Result<js_sys::BigInt> {
        let arena = self.ctx.read()?;
        let text = arena.meta(self.id).hash64.to_string();
        js_sys::BigInt::new(&JsValue::from_str(&text))
            .map_err(|_| err("engine error: cannot build BigInt hash"))
    }

    /// Infix text; `circuit` prints `ExtKind::Parallel` as `a || b`.
    #[wasm_bindgen(js_name = toInfix)]
    pub fn to_infix(&self, circuit: Option<bool>, canonical: Option<bool>) -> Result<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            circuit_parallel_op: circuit.unwrap_or(false),
            order: format_order(canonical.unwrap_or(false)),
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_infix_with_config(&arena, self.id, &cfg))
    }

    /// Compact infix text (no cosmetic spaces around `+`, `-`, `,`).
    #[wasm_bindgen(js_name = toInfixCompact)]
    pub fn to_infix_compact(&self) -> Result<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            pretty_bigfloat: true,
            compact: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_infix_with_config(&arena, self.id, &cfg))
    }

    /// LaTeX text (always `\parallel` for parallel nodes).
    #[wasm_bindgen(js_name = toLatex)]
    pub fn to_latex(&self, canonical: Option<bool>) -> Result<String> {
        let arena = self.ctx.read()?;
        let cfg = zym_syntax::FormatConfig {
            order: format_order(canonical.unwrap_or(false)),
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        Ok(zym_syntax::format_latex_with_config(&arena, self.id, &cfg))
    }

    /// Infix text (same as `toInfix(false, false)`).
    #[wasm_bindgen(js_name = toString)]
    pub fn fmt_to_string(&self) -> Result<String> {
        self.to_infix(None, None)
    }

    /// The context that owns this expression.
    #[wasm_bindgen(getter)]
    pub fn context(&self) -> crate::context::ZymContext {
        crate::context::ZymContext::from_state(Arc::clone(&self.ctx))
    }

    /// Arbitrary-precision evaluation at `dps` decimal digits.
    #[wasm_bindgen(js_name = evalfMp)]
    pub fn evalf_mp(&self, dps: u32, chop: Option<bool>) -> Result<ZymExpr> {
        let prec = zym_core::dps_to_prec(dps.max(1));
        let arena = self.ctx.read()?;
        let id = zym_poly::evalf_mp_full(
            &arena,
            RegionKind::Base,
            self.id,
            prec,
            chop.unwrap_or(false),
        );
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Splits into `[real, imaginary]` parts.
    #[wasm_bindgen(js_name = asRealImag)]
    pub fn as_real_imag(&self) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let (re, im) = zym_rules::as_real_imag_with(&arena, RegionKind::Base, self.id, &overrides);
        Ok(vec![
            ZymExpr::new(Arc::clone(&self.ctx), re),
            ZymExpr::new(Arc::clone(&self.ctx), im),
        ])
    }

    /// Symbolic real part.
    pub fn re(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let id = zym_rules::re_expr_with(&arena, RegionKind::Base, self.id, &overrides);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbolic imaginary part.
    pub fn im(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let id = zym_rules::im_expr_with(&arena, RegionKind::Base, self.id, &overrides);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbolic complex conjugate.
    pub fn conjugate(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let id = zym_rules::conjugate_expr_with(&arena, RegionKind::Base, self.id, &overrides);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Symbols occurring in this expression (sorted by name).
    #[wasm_bindgen(js_name = freeSymbols)]
    pub fn free_symbols(&self) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        let mut syms = zym_rules::free_symbols(&arena, self.id);
        syms.sort_by(|&a, &b| arena.symbols.name(a).cmp(arena.symbols.name(b)));
        Ok(syms
            .into_iter()
            .map(|s| ZymExpr::new(Arc::clone(&self.ctx), arena.intern_sym(RegionKind::Base, s)))
            .collect())
    }

    /// Sorted names of symbols occurring in this expression.
    #[wasm_bindgen(js_name = freeSymbolNames)]
    pub fn free_symbol_names(&self) -> Result<Vec<String>> {
        let arena = self.ctx.read()?;
        let mut names: Vec<String> = zym_rules::free_symbols(&arena, self.id)
            .into_iter()
            .map(|s| arena.symbols.name(s).to_string())
            .collect();
        names.sort();
        Ok(names)
    }

    /// Canonical operator kind tag (`"Zero"`, `"Int"`, `"Rat"`, `"Sym"`, `"Add"`, `"Mul"`, `"Pow"`, `"Fun"`, `"Relation"`, `"Set"`, `"Piecewise"`, `"Const"`, `"Parallel"`, ...).
    #[wasm_bindgen(js_name = opKind)]
    pub fn op_kind(&self) -> Result<String> {
        let arena = self.ctx.read()?;
        Ok(op_kind_tag(&arena, self.id).to_string())
    }

    /// Symbol / function / constant name of this node, or `undefined`.
    pub fn name(&self) -> Result<Option<String>> {
        let arena = self.ctx.read()?;
        Ok(node_name(&arena, self.id))
    }

    /// Direct child expressions in canonical order (empty for leaves).
    pub fn args(&self) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        Ok(arena
            .children_of(self.id)
            .iter()
            .map(|&id| ZymExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// Number of unique DAG nodes reachable from this expression (including root).
    #[wasm_bindgen(js_name = nodeCount)]
    pub fn node_count(&self) -> Result<u32> {
        let arena = self.ctx.read()?;
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![self.id];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            for &child in arena.children_of(id) {
                if !seen.contains(&child) {
                    stack.push(child);
                }
            }
        }
        Ok(seen.len() as u32)
    }

    /// SymPy-style `countOps()` weight of this expression.
    #[wasm_bindgen(js_name = countOps)]
    pub fn count_ops(&self) -> Result<u32> {
        let arena = self.ctx.read()?;
        Ok(arena.count_ops(self.id))
    }

    /// `true` when structurally the canonical zero node.
    #[wasm_bindgen(js_name = isZero)]
    pub fn is_zero(&self) -> Result<bool> {
        let arena = self.ctx.read()?;
        Ok(arena.op(self.id) == Op::Zero)
    }

    /// Three-valued predicate query (`true`, `false`, or `undefined` for unknown).
    pub fn ask(&self, predicate: &str) -> Result<Option<bool>> {
        let (pred, _) = crate::context::parse_predicate(predicate)?;
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        Ok(match arena.ask_with(self.id, pred, &overrides) {
            Tri::True => Some(true),
            Tri::False => Some(false),
            Tri::Unknown => None,
        })
    }

    // ---------------- Simplifiers ----------------

    /// Full simplifier (`zym_rules::simplify`).
    pub fn simplify(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::simplify)
    }

    /// Stage-1 monotonic normalisation (`zym_rules::simplify_fast`).
    #[wasm_bindgen(js_name = simplifyFast)]
    pub fn simplify_fast(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::simplify_fast)
    }

    /// Distribute products over sums.
    pub fn expand(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::expand)
    }

    /// Cancel common factors in a rational expression.
    pub fn cancel(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::cancel)
    }

    /// Idempotent rational normal form.
    #[wasm_bindgen(js_name = ratNormal)]
    pub fn rat_normal(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::rat_normal)
    }

    /// Flattened `[numerator, denominator]` with exact cancellation.
    #[wasm_bindgen(js_name = asNumerDenomFlat)]
    pub fn as_numer_denom_flat(&self) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        let (num, den) = zym_rules::as_numer_denom_flat(&arena, self.id);
        Ok(vec![
            ZymExpr::new(Arc::clone(&self.ctx), num),
            ZymExpr::new(Arc::clone(&self.ctx), den),
        ])
    }

    /// `cancel()` plus the observable guard status.
    #[wasm_bindgen(js_name = cancelWithStatus)]
    pub fn cancel_with_status(&self) -> Result<ZymCancelResult> {
        let arena = self.ctx.read()?;
        let (id, status) = zym_rules::cancel_with_status(&arena, self.id);
        let status = match status {
            zym_rules::CancelStatus::Exact => "Exact",
            zym_rules::CancelStatus::CoprimeScreened => "CoprimeScreened",
            zym_rules::CancelStatus::SkippedOpsLimit => "SkippedOpsLimit",
            zym_rules::CancelStatus::SkippedTermsLimit => "SkippedTermsLimit",
        };
        Ok(ZymCancelResult {
            expr: ZymExpr::new(Arc::clone(&self.ctx), id),
            status: status.to_string(),
        })
    }

    /// Exact cancellation that bypasses the guards.
    #[wasm_bindgen(js_name = cancelExact)]
    pub fn cancel_exact(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::cancel_exact)
    }

    /// `true` when structurally zero or zero after `ratNormal()`.
    #[wasm_bindgen(js_name = isZeroSymbolic)]
    pub fn is_zero_symbolic(&self) -> Result<bool> {
        let arena = self.ctx.read()?;
        if arena.op(self.id) == Op::Zero {
            return Ok(true);
        }
        let normal = zym_rules::rat_normal(&arena, self.id);
        Ok(arena.op(normal) == Op::Zero)
    }

    /// Exact `[numerator, denominator]` decimal strings for rationals.
    #[wasm_bindgen(js_name = asRational)]
    pub fn as_rational(&self) -> Result<Option<Vec<String>>> {
        let arena = self.ctx.read()?;
        let Some(coeff) = arena.coeff_of(self.id) else {
            return Ok(None);
        };
        let text = arena.coeff_to_string(coeff);
        Ok(Some(match text.split_once('/') {
            Some((num, den)) => vec![num.to_string(), den.to_string()],
            None => vec![text, "1".to_string()],
        }))
    }

    /// Builds `RootOf(poly, var, index)`.
    #[wasm_bindgen(js_name = rootOf)]
    pub fn root_of(poly: &ZymExpr, var: &ZymExpr, index: u32) -> Result<ZymExpr> {
        if !Arc::ptr_eq(&poly.ctx, &var.ctx) {
            return Err(invalid(
                "rootOf(poly, var, index) needs expressions from one context",
            ));
        }
        let arena = poly.ctx.read()?;
        let id = arena.root_of(RegionKind::Base, poly.id, var.id, index as usize);
        Ok(ZymExpr::new(Arc::clone(&poly.ctx), id))
    }

    /// `[poly, var, index]` for a `RootOf` node.
    #[wasm_bindgen(js_name = rootOfParts)]
    pub fn root_of_parts(&self) -> Result<Option<ZymRootOfParts>> {
        let arena = self.ctx.read()?;
        Ok(arena
            .root_of_parts(self.id)
            .map(|(poly, var, index)| ZymRootOfParts {
                poly: ZymExpr::new(Arc::clone(&self.ctx), poly),
                var: ZymExpr::new(Arc::clone(&self.ctx), var),
                index: index as u32,
            }))
    }

    /// Numerically evaluates a `RootOf` node.
    #[wasm_bindgen(js_name = rootApprox)]
    pub fn root_approx(&self, dps: u32) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let id = zym_poly::root_approx(&arena, RegionKind::Base, self.id, dps)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Descending polynomial coefficients in `var`.
    #[wasm_bindgen(js_name = polyCoeffs)]
    pub fn poly_coeffs(&self, var: &ZymExpr) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        let sym = self.symbol_of(&arena, var, "polyCoeffs() variable")?;
        let coeffs = zym_rules::poly_coeffs(&arena, self.id, sym)
            .map_err(|e| invalid(format!("polyCoeffs() needs a polynomial: {e:?}")))?;
        Ok(coeffs
            .into_iter()
            .map(|id| ZymExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// All roots in `var`, aggregated with multiplicity.
    #[wasm_bindgen(js_name = rootsWithMultiplicity)]
    pub fn roots_with_multiplicity(&self, var: &ZymExpr) -> Result<Vec<ZymFactor>> {
        let roots = {
            let arena = self.ctx.read()?;
            let sym = self.symbol_of(&arena, var, "rootsWithMultiplicity() variable")?;
            zym_rules::roots_with_multiplicity(&arena, self.id, sym)
        };
        Ok(roots
            .into_iter()
            .map(|(id, multiplicity)| ZymFactor {
                factor: ZymExpr::new(Arc::clone(&self.ctx), id),
                multiplicity,
            })
            .collect())
    }

    /// Exact irreducible factorization `(unit, factors)`.
    #[wasm_bindgen(js_name = factorList)]
    pub fn factor_list(&self) -> Result<Vec<ZymFactor>> {
        let (unit, factors) = {
            let arena = self.ctx.read()?;
            zym_rules::factor_list(&arena, self.id)
        };
        let mut out = Vec::with_capacity(factors.len() + 1);
        out.push(ZymFactor {
            factor: ZymExpr::new(Arc::clone(&self.ctx), unit),
            multiplicity: 0,
        });
        out.extend(factors.into_iter().map(|(id, multiplicity)| ZymFactor {
            factor: ZymExpr::new(Arc::clone(&self.ctx), id),
            multiplicity,
        }));
        Ok(out)
    }

    /// Expansion through `(var - point)^degree`, without `O(...)`.
    #[cfg(feature = "calculus")]
    #[wasm_bindgen(js_name = seriesTerms)]
    pub fn series_terms(&self, var: &ZymExpr, x0: JsValue, degree: Option<u32>) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let sym = self.symbol_of(&arena, var, "seriesTerms() variable")?;
        let point = if x0.is_undefined() || x0.is_null() {
            arena.int(RegionKind::Base, 0)
        } else {
            coerce(&arena, &self.ctx, &x0, "seriesTerms() point")?
        };
        let id = zym_calculus::series_terms(&arena, self.id, sym, point, degree.unwrap_or(6));
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Factor a polynomial expression.
    pub fn factor(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::factor_expr)
    }

    /// Combine a sum of fractions over a common denominator.
    pub fn together(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::together)
    }

    /// Trigonometric simplification.
    pub fn trigsimp(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::trigsimp)
    }

    /// Fu's trigonometric simplifier.
    pub fn fu(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::fu)
    }

    /// Rationalise denominators with radicals.
    pub fn radsimp(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::radsimp)
    }

    /// Denest nested square roots.
    pub fn sqrtdenest(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::sqrtdenest)
    }

    /// Refine using the context's assumptions.
    pub fn refine(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let id = zym_rules::refine_with(&arena, self.id, &overrides);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Simplifies using the context's active assumptions.
    #[wasm_bindgen(js_name = simplifyWithAssumptions)]
    pub fn simplify_with_assumptions(&self) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let overrides = self.ctx.assumption_overrides(&arena);
        let r1 = zym_rules::refine_with(&arena, self.id, &overrides);
        let s1 = zym_rules::simplify(&arena, r1);
        let r2 = zym_rules::refine_with(&arena, s1, &overrides);
        let out = if r2 != s1 {
            zym_rules::simplify_fast(&arena, r2)
        } else {
            r2
        };
        Ok(ZymExpr::new(Arc::clone(&self.ctx), out))
    }

    /// Partial fractions in `var`.
    pub fn apart(&self, var: &ZymExpr) -> Result<ZymExpr> {
        let var = {
            let arena = self.ctx.read()?;
            self.symbol_of(&arena, var, "apart() variable")?
        };
        self.rewrite(move |a, id| zym_rules::apart(a, id, var))
    }

    /// Group terms by powers of `var`.
    pub fn collect(&self, var: &ZymExpr) -> Result<ZymExpr> {
        let var = {
            let arena = self.ctx.read()?;
            self.symbol_of(&arena, var, "collect() variable")?
        };
        self.rewrite(move |a, id| zym_rules::collect(a, id, var))
    }

    /// Combine powers with the same base.
    pub fn powsimp(&self, force: Option<bool>) -> Result<ZymExpr> {
        let assumptions: Assumptions = self.ctx.active_assumptions();
        let force = force.unwrap_or(false);
        self.rewrite(move |a, id| zym_rules::powsimp(a, id, assumptions, force))
    }

    /// Denest nested powers.
    pub fn powdenest(&self, force: Option<bool>) -> Result<ZymExpr> {
        let assumptions: Assumptions = self.ctx.active_assumptions();
        let force = force.unwrap_or(false);
        self.rewrite(move |a, id| zym_rules::powdenest(a, id, assumptions, force))
    }

    /// Combine logarithms.
    pub fn logcombine(&self, force: Option<bool>) -> Result<ZymExpr> {
        let assumptions: Assumptions = self.ctx.active_assumptions();
        let force = force.unwrap_or(false);
        self.rewrite(move |a, id| zym_rules::logcombine(a, id, assumptions, force))
    }

    /// Expand logarithms of products/quotients.
    #[wasm_bindgen(js_name = expandLog)]
    pub fn expand_log(&self, force: Option<bool>) -> Result<ZymExpr> {
        let assumptions: Assumptions = self.ctx.active_assumptions();
        let force = force.unwrap_or(false);
        self.rewrite(move |a, id| zym_rules::expand_log(a, id, assumptions, force))
    }

    /// Expand trigonometric angle sums and small integer multiples.
    #[wasm_bindgen(js_name = expandTrig)]
    pub fn expand_trig(&self) -> Result<ZymExpr> {
        self.rewrite(zym_rules::expand_trig)
    }

    /// Snap floating-point leaves to nearby exact values.
    pub fn nsimplify(&self, tol: Option<f64>) -> Result<ZymExpr> {
        let tol = tol.unwrap_or(1e-10);
        self.rewrite(move |a, id| zym_rules::nsimplify(a, id, tol))
    }

    /// Simultaneous substitution: `subs([x, y], [1, z])`.
    pub fn subs(&self, vars: &js_sys::Array, vals: &js_sys::Array) -> Result<ZymExpr> {
        if vars.length() != vals.length() {
            return Err(invalid(format!(
                "subs() needs the same number of variables and values, got {} and {}",
                vars.length(),
                vals.length()
            )));
        }
        let arena = self.ctx.read()?;
        let mut pairs = Vec::with_capacity(vars.length() as usize);
        for i in 0..vars.length() {
            let sym = coerce_symbol(&arena, &self.ctx, &vars.get(i), "subs() variable")?;
            let val = coerce(&arena, &self.ctx, &vals.get(i), "subs() value")?;
            pairs.push((sym, val));
        }
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_rules::subs(&arena, self.id, &pairs),
        ))
    }

    /// Exact structural replacement (`Basic.xreplace`) of `from` by `to`.
    #[wasm_bindgen(js_name = xreplace)]
    pub fn xreplace(&self, from: &ZymExpr, to: &ZymExpr) -> Result<ZymExpr> {
        self.ensure_same_ctx(from)?;
        self.ensure_same_ctx(to)?;
        let arena = self.ctx.read()?;
        let id = zym_rules::xreplace(&arena, RegionKind::Base, self.id, &[(from.id, to.id)]);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    // ---------------- Circuit ----------------

    /// Folds nested `parallel(a, b || c)` into one native `Parallel` node.
    #[wasm_bindgen(js_name = foldParallel)]
    pub fn fold_parallel(&self) -> Result<ZymExpr> {
        self.rewrite_mut(|arena, id| zym_rules::fold_parallel(arena, id))
    }

    /// Expands `Parallel` into the rational `N / D` form.
    #[wasm_bindgen(js_name = expandParallel)]
    pub fn expand_parallel(&self, cancel: Option<bool>) -> Result<ZymExpr> {
        let cancel = cancel.unwrap_or(false);
        self.rewrite_mut(move |a, id| {
            if cancel {
                zym_rules::expand_parallel_cancel(a, id)
            } else {
                zym_rules::expand_parallel(a, id)
            }
        })
    }

    // ---------------- Calculus ----------------

    /// `order`-th derivative with respect to `var` (default 1).
    pub fn diff(&self, var: &ZymExpr, order: Option<u32>) -> Result<ZymExpr> {
        self.diff_native(var, order.unwrap_or(1))
    }

    /// Taylor expansion around `x0` (default `0`) up to `order` (default 6).
    #[cfg(feature = "calculus")]
    pub fn series(&self, var: &ZymExpr, x0: JsValue, order: Option<u32>) -> Result<ZymExpr> {
        let point = if x0.is_undefined() || x0.is_null() {
            None
        } else {
            let arena = self.ctx.read()?;
            Some(ZymExpr::new(
                Arc::clone(&self.ctx),
                coerce(&arena, &self.ctx, &x0, "series() expansion point")?,
            ))
        };
        self.series_native(var, point.as_ref(), order.unwrap_or(6))
    }

    /// One-sided (`"+"` / `"-"`) or two-sided (`"+-"`, default) limit.
    #[cfg(feature = "calculus")]
    pub fn limit(&self, var: &ZymExpr, x0: JsValue, dir: Option<String>) -> Result<ZymExpr> {
        let point = {
            let arena = self.ctx.read()?;
            ZymExpr::new(
                Arc::clone(&self.ctx),
                coerce(&arena, &self.ctx, &x0, "limit() point")?,
            )
        };
        self.limit_native(var, &point, dir.as_deref())
    }

    /// Antiderivative, or the definite integral when both bounds are given.
    #[cfg(feature = "calculus")]
    pub fn integrate(&self, var: &ZymExpr, lo: JsValue, hi: JsValue) -> Result<ZymExpr> {
        let has_lo = !(lo.is_undefined() || lo.is_null());
        let has_hi = !(hi.is_undefined() || hi.is_null());
        match (has_lo, has_hi) {
            (true, true) => {
                let (lo, hi) = {
                    let arena = self.ctx.read()?;
                    (
                        ZymExpr::new(
                            Arc::clone(&self.ctx),
                            coerce(&arena, &self.ctx, &lo, "integrate() lower bound")?,
                        ),
                        ZymExpr::new(
                            Arc::clone(&self.ctx),
                            coerce(&arena, &self.ctx, &hi, "integrate() upper bound")?,
                        ),
                    )
                };
                self.integrate_native(var, Some((&lo, &hi)))
            }
            (false, false) => self.integrate_native(var, None),
            _ => Err(invalid("integrate() takes both bounds or neither")),
        }
    }

    /// Closed form of `sum(self, var = lo..hi)`.
    #[cfg(feature = "calculus")]
    pub fn summation(&self, var: &ZymExpr, lo: JsValue, hi: JsValue) -> Result<ZymExpr> {
        let (lo, hi) = {
            let arena = self.ctx.read()?;
            (
                ZymExpr::new(
                    Arc::clone(&self.ctx),
                    coerce(&arena, &self.ctx, &lo, "summation() lower bound")?,
                ),
                ZymExpr::new(
                    Arc::clone(&self.ctx),
                    coerce(&arena, &self.ctx, &hi, "summation() upper bound")?,
                ),
            )
        };
        self.summation_native(var, &lo, &hi)
    }

    /// Solutions of `self = 0` (or relational `lhs <op> rhs`) for `var`.
    pub fn solve(&self, var: &ZymExpr) -> Result<Vec<ZymExpr>> {
        let var = self.symbol_id_of(var, "solve() variable")?;
        let arena = self.ctx.read()?;
        if let Some(ext) = arena.ext_of(self.id) {
            if ext.kind == ExtKind::Relation {
                let op =
                    RelOp::from_u16(ext.sub).ok_or_else(|| invalid("invalid relation operator"))?;
                let ch = arena.children_of(self.id);
                if ch.len() != 2 {
                    return Err(invalid("invalid relation arity"));
                }
                if op == RelOp::Eq {
                    let eq = arena.sub(RegionKind::Base, ch[0], ch[1]);
                    return Ok(zym_rules::solve_expr(&arena, eq, var)
                        .into_iter()
                        .map(|id| ZymExpr::new(Arc::clone(&self.ctx), id))
                        .collect());
                }
                let set_id = zym_rules::solve_inequality(&arena, self.id, var);
                return Ok(vec![ZymExpr::new(Arc::clone(&self.ctx), set_id)]);
            }
        }
        Ok(zym_rules::solve_expr(&arena, self.id, var)
            .into_iter()
            .map(|id| ZymExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// Solves a univariate inequality or relation `self` for `var`, returning a set expression.
    #[wasm_bindgen(js_name = solveInequality)]
    pub fn solve_inequality(&self, var: &ZymExpr) -> Result<ZymExpr> {
        let var = self.symbol_id_of(var, "solveInequality() variable")?;
        let arena = self.ctx.read()?;
        if arena.ext_of(self.id).map(|e| e.kind) != Some(ExtKind::Relation) {
            return Err(invalid(
                "solveInequality() requires a relational expression",
            ));
        }
        let set_id = zym_rules::solve_inequality(&arena, self.id, var);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), set_id))
    }

    /// The context-local numeric id behind this handle.
    ///
    /// Pair with [`crate::ZymContext::from_raw_id`] and
    /// [`crate::ZymContext::simplify_expr_ids`] to process large batches
    /// without allocating one JS wrapper per expression. Ids are only valid
    /// for the context that produced them.
    #[wasm_bindgen(js_name = rawId)]
    pub fn raw_id(&self) -> u32 {
        self.id.0
    }
}

impl ZymExpr {
    /// A second handle to the same expression (native helper).
    #[doc(hidden)]
    pub fn dup(&self) -> ZymExpr {
        ZymExpr::new(Arc::clone(&self.ctx), self.id)
    }

    /// Interns a small integer in this expression's context (native helper).
    #[doc(hidden)]
    pub fn int_val(&self, v: i64) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            arena.int(RegionKind::Base, v),
        ))
    }

    /// The `SymbolId` of a `Sym` expression (native helper).
    #[doc(hidden)]
    pub fn symbol_id(&self) -> Result<SymbolId> {
        let arena = self.ctx.read()?;
        expr_symbol(&arena, self.id)
    }

    fn symbol_id_of(&self, var: &ZymExpr, what: &str) -> Result<SymbolId> {
        self.ensure_same_ctx(var)?;
        let arena = self.ctx.read()?;
        expr_symbol(&arena, var.id).map_err(|_| invalid(format!("{what} must be a single symbol")))
    }

    /// `order`-th derivative (native core).
    #[doc(hidden)]
    pub fn diff_native(&self, var: &ZymExpr, order: u32) -> Result<ZymExpr> {
        let var = self.symbol_id_of(var, "diff() variable")?;
        let arena = self.ctx.read()?;
        let mut out = self.id;
        for _ in 0..order {
            out = zym_rules::diff(&arena, out, var);
        }
        Ok(ZymExpr::new(Arc::clone(&self.ctx), out))
    }

    /// Taylor expansion (native core); `None` expands around 0.
    #[cfg(feature = "calculus")]
    #[doc(hidden)]
    pub fn series_native(
        &self,
        var: &ZymExpr,
        point: Option<&ZymExpr>,
        order: u32,
    ) -> Result<ZymExpr> {
        let var = self.symbol_id_of(var, "series() variable")?;
        let arena = self.ctx.read()?;
        let point = match point {
            Some(p) => {
                if !Arc::ptr_eq(&p.ctx, &self.ctx) {
                    return Err(invalid(
                        "cannot combine expressions from different ZymContext instances",
                    ));
                }
                p.id
            }
            None => arena.int(RegionKind::Base, 0),
        };
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_calculus::series(&arena, self.id, var, point, order),
        ))
    }

    /// Limit (native core).
    #[cfg(feature = "calculus")]
    #[doc(hidden)]
    pub fn limit_native(
        &self,
        var: &ZymExpr,
        point: &ZymExpr,
        dir: Option<&str>,
    ) -> Result<ZymExpr> {
        let direction = match dir.unwrap_or("+-") {
            "+" => zym_calculus::Direction::Right,
            "-" => zym_calculus::Direction::Left,
            "+-" | "-+" | "both" => zym_calculus::Direction::Both,
            other => {
                return Err(invalid(format!(
                    "dir must be \"+\", \"-\" or \"+/-\", got {other:?}"
                )))
            }
        };
        let var = self.symbol_id_of(var, "limit() variable")?;
        self.ensure_same_ctx(point)?;
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_calculus::limit(&arena, self.id, var, point.id, direction),
        ))
    }

    /// Antiderivative / definite integral (native core).
    #[cfg(feature = "calculus")]
    #[doc(hidden)]
    pub fn integrate_native(
        &self,
        var: &ZymExpr,
        bounds: Option<(&ZymExpr, &ZymExpr)>,
    ) -> Result<ZymExpr> {
        let var = self.symbol_id_of(var, "integrate() variable")?;
        if let Some((lo, hi)) = bounds {
            self.ensure_same_ctx(lo)?;
            self.ensure_same_ctx(hi)?;
            let arena = self.ctx.read()?;
            return Ok(ZymExpr::new(
                Arc::clone(&self.ctx),
                zym_calculus::definite_integrate(&arena, self.id, var, lo.id, hi.id),
            ));
        }
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_calculus::integrate(&arena, self.id, var),
        ))
    }

    /// Closed-form summation (native core).
    #[cfg(feature = "calculus")]
    #[doc(hidden)]
    pub fn summation_native(&self, var: &ZymExpr, lo: &ZymExpr, hi: &ZymExpr) -> Result<ZymExpr> {
        let var = self.symbol_id_of(var, "summation() variable")?;
        self.ensure_same_ctx(lo)?;
        self.ensure_same_ctx(hi)?;
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_calculus::summation(&arena, self.id, var, lo.id, hi.id),
        ))
    }

    /// Simultaneous substitution (native core).
    #[doc(hidden)]
    pub fn subs_native(&self, pairs: &[(&ZymExpr, &ZymExpr)]) -> Result<ZymExpr> {
        let arena = self.ctx.read()?;
        let mut resolved = Vec::with_capacity(pairs.len());
        for (var, val) in pairs {
            self.ensure_same_ctx(var)?;
            self.ensure_same_ctx(val)?;
            let sym = expr_symbol(&arena, var.id)
                .map_err(|_| invalid("subs() variable must be a single symbol"))?;
            resolved.push((sym, val.id));
        }
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_rules::subs(&arena, self.id, &resolved),
        ))
    }
}

/// Canonical tag of a node kind.
pub(crate) fn op_kind_tag(arena: &Arena, id: ExprId) -> &'static str {
    match arena.op(id) {
        Op::Zero => "Zero",
        Op::Int => "Int",
        Op::Rat => "Rat",
        Op::Sym => "Sym",
        Op::Add => "Add",
        Op::Mul => "Mul",
        Op::Pow => "Pow",
        Op::Fun => "Fun",
        Op::Ext => match arena.ext_of(id).map(|e| e.kind) {
            Some(ExtKind::Relation) => "Relation",
            Some(ExtKind::Logic) => "Logic",
            Some(ExtKind::Set) => "Set",
            Some(ExtKind::Piecewise) => "Piecewise",
            Some(ExtKind::Integral) => "Integral",
            Some(ExtKind::Limit) => "Limit",
            Some(ExtKind::Sum) => "Sum",
            Some(ExtKind::Product) => "Product",
            Some(ExtKind::RootOf) => "RootOf",
            Some(ExtKind::Complex) => "Complex",
            Some(ExtKind::Float) => "Float",
            Some(ExtKind::BigFloat) => "BigFloat",
            Some(ExtKind::Const) => "Const",
            Some(ExtKind::Special) => "Special",
            Some(ExtKind::Order) => "Order",
            Some(ExtKind::Parallel) => "Parallel",
            None => "Ext",
        },
    }
}

fn fun_kind_name(kind: FunKind) -> &'static str {
    match kind {
        FunKind::Sin => "sin",
        FunKind::Cos => "cos",
        FunKind::Tan => "tan",
        FunKind::Cot => "cot",
        FunKind::Sec => "sec",
        FunKind::Csc => "csc",
        FunKind::Exp => "exp",
        FunKind::Log => "log",
        FunKind::Sqrt => "sqrt",
        FunKind::Abs => "Abs",
        FunKind::Sinh => "sinh",
        FunKind::Cosh => "cosh",
        FunKind::Tanh => "tanh",
        FunKind::Asin => "asin",
        FunKind::Atan => "atan",
    }
}

fn const_id_name(id: ConstId) -> &'static str {
    match id {
        ConstId::Pi => "pi",
        ConstId::E => "E",
        ConstId::I => "I",
        ConstId::Infinity => "oo",
        ConstId::NegInfinity => "-oo",
        ConstId::NaN => "nan",
        ConstId::Zoo => "zoo",
        ConstId::EulerGamma => "EulerGamma",
        ConstId::Catalan => "Catalan",
        ConstId::GoldenRatio => "GoldenRatio",
    }
}

fn node_name(arena: &Arena, id: ExprId) -> Option<String> {
    match arena.op(id) {
        Op::Sym => Some(
            arena
                .symbols
                .name(SymbolId(arena.node(id).payload))
                .to_string(),
        ),
        Op::Fun => match arena.fun_kind(id) {
            Some(kind) => Some(fun_kind_name(kind).to_string()),
            None => arena
                .fun_custom_symbol(id)
                .map(|sym| arena.symbols.name(sym).to_string()),
        },
        Op::Ext => arena.const_id(id).map(|cid| const_id_name(cid).to_string()),
        _ => None,
    }
}
