//! Clean `JsError` mapping for every engine failure.
//!
//! JavaScript has one `Error` class, so the Python binding's three exception
//! classes collapse into a single `JsError`. Every message is prefixed with a
//! stable category so callers can distinguish a parse problem from an engine
//! limitation without parsing the prose:
//!
//! * `parse error: ...`   — unparsable infix / LaTeX text;
//! * `invalid argument:` — a well-formed request with invalid arguments
//!   (shape mismatch, foreign context, missing bound, ...);
//! * `engine error: ...` — an internal JIT/Gröbner/linalg failure.

use std::sync::Arc;

use wasm_bindgen::prelude::*;

use crate::expr::ZymExpr;

/// Crate-wide result alias: every exported entry point returns `JsError`.
pub(crate) type Result<T> = std::result::Result<T, JsError>;

/// Converts a UTF-8 byte offset in `src` into a JavaScript UTF-16 code-unit
/// offset (`String.prototype.slice(start, end)`).
pub(crate) fn byte_offset_to_utf16(src: &str, byte_offset: usize) -> u32 {
    let mut clamped = byte_offset.min(src.len());
    while clamped > 0 && !src.is_char_boundary(clamped) {
        clamped -= 1;
    }
    src[..clamped].chars().map(|ch| ch.len_utf16() as u32).sum()
}

/// Structured parse diagnostic with both UTF-16 (JS editor) and UTF-8 byte spans.
#[wasm_bindgen]
#[derive(Clone, Debug)]
pub struct ZymParseDiagnostic {
    kind: String,
    message: String,
    start: u32,
    end: u32,
    byte_start: u32,
    byte_end: u32,
}

#[wasm_bindgen]
impl ZymParseDiagnostic {
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> String {
        self.kind.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn message(&self) -> String {
        self.message.clone()
    }

    /// UTF-16 start offset for JavaScript `string.slice(start, end)` and CodeMirror.
    #[wasm_bindgen(getter)]
    pub fn start(&self) -> u32 {
        self.start
    }

    /// UTF-16 end offset for JavaScript `string.slice(start, end)` and CodeMirror.
    #[wasm_bindgen(getter)]
    pub fn end(&self) -> u32 {
        self.end
    }

    /// Raw UTF-8 byte start offset in the source string.
    #[wasm_bindgen(getter, js_name = byteStart)]
    pub fn byte_start(&self) -> u32 {
        self.byte_start
    }

    /// Raw UTF-8 byte end offset in the source string.
    #[wasm_bindgen(getter, js_name = byteEnd)]
    pub fn byte_end(&self) -> u32 {
        self.byte_end
    }
}

/// Non-throwing parse result returned by `parseChecked` / `fromLatexChecked`.
#[wasm_bindgen]
pub struct ZymParseResult {
    expr: Option<ZymExpr>,
    error: Option<ZymParseDiagnostic>,
}

impl ZymParseResult {
    pub(crate) fn from_ok(expr: ZymExpr) -> Self {
        Self {
            expr: Some(expr),
            error: None,
        }
    }

    pub(crate) fn from_parse_err(src: &str, err: zym_syntax::ParseError) -> Self {
        let start = byte_offset_to_utf16(src, err.span.start);
        let end = byte_offset_to_utf16(src, err.span.end);
        Self {
            expr: None,
            error: Some(ZymParseDiagnostic {
                kind: format!("{:?}", err.kind),
                message: err.message,
                start,
                end,
                byte_start: err.span.start as u32,
                byte_end: err.span.end as u32,
            }),
        }
    }
}

#[wasm_bindgen]
impl ZymParseResult {
    #[wasm_bindgen(getter)]
    pub fn ok(&self) -> bool {
        self.expr.is_some()
    }

    #[wasm_bindgen(getter)]
    pub fn expr(&self) -> Option<ZymExpr> {
        self.expr
            .as_ref()
            .map(|e| ZymExpr::new(Arc::clone(&e.ctx), e.id))
    }

    #[wasm_bindgen(getter)]
    pub fn error(&self) -> Option<ZymParseDiagnostic> {
        self.error.clone()
    }
}

/// Builds a `JsError` with `invalid argument: ` context.
#[inline]
pub(crate) fn invalid(msg: impl Into<String>) -> JsError {
    JsError::new(&format!("invalid argument: {}", msg.into()))
}

/// Builds a `JsError` from an already categorised message.
#[inline]
pub(crate) fn err(msg: impl Into<String>) -> JsError {
    JsError::new(&msg.into())
}

/// Maps a JIT failure. Argument-shape problems are reported as invalid
/// arguments; anything else is an engine failure.
pub(crate) fn from_jit(e: zym_jit::JitError) -> JsError {
    use zym_jit::JitError as J;
    let category = match &e {
        J::InputMismatch { .. }
        | J::ParamMismatch { .. }
        | J::OutputMismatch { .. }
        | J::ColumnLength { .. }
        | J::ScratchTooSmall { .. }
        | J::NoOutputs
        | J::DuplicateInput(_)
        | J::MissingInput(_)
        | J::MissingOutput(_)
        | J::NotLowered(_)
        | J::InexactConstant { .. }
        | J::NonInvertibleConstant(_)
        | J::OutOfRange(_) => "invalid argument",
        _ => "engine error",
    };
    JsError::new(&format!("{category}: {}", e))
}

/// Maps a parser failure.
pub(crate) fn from_parse(e: zym_syntax::ParseError) -> JsError {
    JsError::new(&format!("parse error: {e}"))
}

/// Maps a Gröbner failure.
#[cfg(feature = "groebner")]
pub(crate) fn from_groebner(e: zym_groebner::GroebnerError) -> JsError {
    JsError::new(&format!("invalid argument: groebner: {e:?}"))
}

/// Maps an integer-matrix form failure.
pub(crate) fn from_int_forms(e: zym_linalg::IntFormsError) -> JsError {
    JsError::new(&format!("invalid argument: integer matrix form: {e:?}"))
}

/// `expected a ZymExpr` style type error for a named argument.
pub(crate) fn expect_expr(what: &str) -> JsError {
    invalid(format!("{what} must be a ZymExpr"))
}
