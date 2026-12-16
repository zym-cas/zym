//! Dense symbolic and exact-integer matrices.
//!
//! [`ZymMatrix`] mirrors the Python `zym.Matrix` (determinant, RREF, solve,
//! inverse, characteristic polynomial); [`ZymIntMatrix`] mirrors
//! `zym.IntMatrix` (determinant, Hermite/Smith normal forms, LLL reduction).

use std::sync::Arc;

use malachite_nz::integer::Integer;
use wasm_bindgen::prelude::*;
use zym_core::{Arena, ExprId, RegionKind};
use zym_linalg::{IntMatrix, SymMatrix};

use crate::context::CtxState;
use crate::error::{from_int_forms, invalid, Result};
use crate::expr::{coerce, expr_symbol, js_integer_text, ZymExpr};

/// Builds the JS `[matrix, pivots]` pair returned by `rref()`.
fn pair(matrix: ZymMatrix, pivots: Vec<usize>) -> js_sys::Array {
    let out = js_sys::Array::new();
    let cols = js_sys::Array::new();
    for p in pivots {
        cols.push(&JsValue::from_f64(p as f64));
    }
    out.push(&matrix.into());
    out.push(&cols);
    out
}

/// Builds a nested JS array from symbolic entries.
fn exprs_to_js(
    ctx: Arc<CtxState>,
    rows: usize,
    cols: usize,
    get: impl Fn(usize, usize) -> ExprId,
) -> js_sys::Array {
    let out = js_sys::Array::new();
    for r in 0..rows {
        let row = js_sys::Array::new();
        for c in 0..cols {
            let e = ZymExpr::new(Arc::clone(&ctx), get(r, c));
            row.push(&e.into());
        }
        out.push(&row);
    }
    out
}

/// Reads `[[a, b], [c, d]]` into rectangular rows of expressions.
fn read_rows(
    arena: &Arena,
    ctx: &Arc<CtxState>,
    data: &js_sys::Array,
    what: &str,
) -> Result<Vec<Vec<ExprId>>> {
    let mut rows = Vec::with_capacity(data.length() as usize);
    for row in data.iter() {
        let row = row
            .dyn_into::<js_sys::Array>()
            .map_err(|_| invalid(format!("{what} rows must be arrays")))?;
        let mut entries = Vec::with_capacity(row.length() as usize);
        for item in row.iter() {
            entries.push(coerce(arena, ctx, &item, &format!("{what} entry"))?);
        }
        if entries.is_empty() {
            return Err(invalid("matrix rows must not be empty"));
        }
        rows.push(entries);
    }
    if rows.is_empty() {
        return Err(invalid("matrix needs at least one row"));
    }
    let cols = rows[0].len();
    if rows.iter().any(|r| r.len() != cols) {
        return Err(invalid("all matrix rows must have the same length"));
    }
    Ok(rows)
}

/// A dense symbolic matrix.
#[wasm_bindgen]
pub struct ZymMatrix {
    ctx: Arc<CtxState>,
    m: Arc<SymMatrix>,
}

impl ZymMatrix {
    fn from_matrix(ctx: Arc<CtxState>, m: SymMatrix) -> Self {
        Self {
            ctx,
            m: Arc::new(m),
        }
    }

    /// Builds a symbolic matrix from expressions of one context.
    ///
    /// Native helper for `tests/native_core.rs` (the JavaScript constructor
    /// reads the same data out of a JS array).
    #[doc(hidden)]
    pub fn from_rows(
        ctx: &crate::context::ZymContext,
        rows: Vec<Vec<ZymExpr>>,
    ) -> Result<ZymMatrix> {
        if rows.is_empty() {
            return Err(invalid("matrix needs at least one row"));
        }
        let n_rows = rows.len();
        let n_cols = rows[0].len();
        if n_cols == 0 {
            return Err(invalid("matrix rows must not be empty"));
        }
        if rows.iter().any(|r| r.len() != n_cols) {
            return Err(invalid("all matrix rows must have the same length"));
        }
        let state = Arc::clone(&ctx.state);
        let mut entries = Vec::with_capacity(n_rows * n_cols);
        for row in &rows {
            for e in row {
                if !Arc::ptr_eq(&e.ctx, &state) {
                    return Err(invalid(
                        "cannot combine expressions from different ZymContext instances",
                    ));
                }
                entries.push(e.id);
            }
        }
        Ok(Self::from_matrix(
            state,
            SymMatrix::new(n_rows, n_cols, entries),
        ))
    }

    /// Solves `self @ x = b` over Rust expressions (native core).
    #[doc(hidden)]
    pub fn solve_native(&self, rhs: &[ZymExpr]) -> Result<Vec<ZymExpr>> {
        let mut ids = Vec::with_capacity(rhs.len());
        for e in rhs {
            if !Arc::ptr_eq(&e.ctx, &self.ctx) {
                return Err(invalid(
                    "cannot combine expressions from different ZymContext instances",
                ));
            }
            ids.push(e.id);
        }
        let sol = {
            let arena = self.ctx.read()?;
            zym_linalg::sym_solve(&arena, &self.m, &ids)
        }
        .ok_or_else(|| invalid("system has no unique solution"))?;
        Ok(sol
            .into_iter()
            .map(|id| ZymExpr::new(Arc::clone(&self.ctx), id))
            .collect())
    }

    /// Reduced row echelon form plus its pivot columns (native core).
    #[doc(hidden)]
    pub fn rref_parts(&self) -> (ZymMatrix, Vec<usize>) {
        let (reduced, pivots) = {
            let arena = self.ctx.read().expect("zym-wasm context lock");
            zym_linalg::sym_rref(&arena, &self.m)
        };
        (
            ZymMatrix::from_matrix(Arc::clone(&self.ctx), reduced),
            pivots,
        )
    }

    fn ensure_same_ctx(&self, other: &ZymMatrix) -> Result<()> {
        if Arc::ptr_eq(&self.ctx, &other.ctx) {
            Ok(())
        } else {
            Err(invalid(
                "cannot combine matrices from different ZymContext instances",
            ))
        }
    }
}

#[wasm_bindgen]
impl ZymMatrix {
    /// `new ZymMatrix([[a, b], [c, d]])`.
    ///
    /// Entries may be `ZymExpr`s from one context or numbers. When the first
    /// entry is an expression its context owns the matrix; otherwise the
    /// process-wide default context is used.
    #[wasm_bindgen(constructor)]
    pub fn new(rows: &js_sys::Array) -> Result<ZymMatrix> {
        let ctx = {
            let first_entry = rows
                .get(0)
                .dyn_into::<js_sys::Array>()
                .ok()
                .map(|row| row.get(0));
            first_entry
                .as_ref()
                .and_then(|v| crate::expr::borrow(v).map(|e| Arc::clone(&e.ctx)))
                .unwrap_or_else(crate::context::global_state)
        };
        let rows = {
            let arena = ctx.read()?;
            read_rows(&arena, &ctx, rows, "matrix")?
        };
        let (r, c) = (rows.len(), rows[0].len());
        let entries: Vec<ExprId> = rows.into_iter().flatten().collect();
        Ok(Self::from_matrix(ctx, SymMatrix::new(r, c, entries)))
    }

    /// Number of rows.
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.m.rows
    }

    /// Number of columns.
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.m.cols
    }

    /// `[rows, cols]`.
    #[wasm_bindgen(getter)]
    pub fn shape(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        out.push(&JsValue::from_f64(self.m.rows as f64));
        out.push(&JsValue::from_f64(self.m.cols as f64));
        out
    }

    /// Element at `(row, col)`.
    pub fn get(&self, row: usize, col: usize) -> Result<ZymExpr> {
        if row >= self.m.rows || col >= self.m.cols {
            return Err(invalid("matrix index out of range"));
        }
        Ok(ZymExpr::new(Arc::clone(&self.ctx), self.m.get(row, col)))
    }

    /// Nested JS array of the entries.
    #[wasm_bindgen(js_name = tolist)]
    pub fn to_list(&self) -> js_sys::Array {
        let ctx = Arc::clone(&self.ctx);
        let m = Arc::clone(&self.m);
        exprs_to_js(ctx, m.rows, m.cols, |r, c| m.get(r, c))
    }

    /// Diagnostics string.
    #[wasm_bindgen(js_name = toString)]
    pub fn fmt_to_string(&self) -> Result<String> {
        let arena = self.ctx.read()?;
        let mut out = String::from("ZymMatrix([");
        for r in 0..self.m.rows {
            if r > 0 {
                out.push_str(", ");
            }
            out.push('[');
            for c in 0..self.m.cols {
                if c > 0 {
                    out.push_str(", ");
                }
                out.push_str(&zym_syntax::format_infix(&arena, self.m.get(r, c)));
            }
            out.push(']');
        }
        out.push_str("])");
        Ok(out)
    }

    /// Determinant (square matrices).
    pub fn det(&self) -> Result<ZymExpr> {
        if !self.m.is_square() {
            return Err(invalid("det() requires a square matrix"));
        }
        let arena = self.ctx.read()?;
        Ok(ZymExpr::new(
            Arc::clone(&self.ctx),
            zym_linalg::sym_det(&arena, &self.m),
        ))
    }

    /// Reduced row echelon form plus its pivot columns: `[matrix, pivots]`.
    pub fn rref(&self) -> Result<js_sys::Array> {
        let (m, pivots) = self.rref_parts();
        Ok(pair(m, pivots))
    }

    /// Solves `self @ x = b`; raises when the system is not uniquely solvable.
    pub fn solve(&self, b: &js_sys::Array) -> Result<Vec<ZymExpr>> {
        let rhs = {
            let arena = self.ctx.read()?;
            let mut items = Vec::with_capacity(b.length() as usize);
            for item in b.iter() {
                let id = coerce(&arena, &self.ctx, &item, "solve() right-hand side")?;
                items.push(ZymExpr::new(Arc::clone(&self.ctx), id));
            }
            items
        };
        self.solve_native(&rhs)
    }

    /// Pivot-guarded solve.
    ///
    /// Returns `{ solution: ZymMatrix, nonDegeneracy: ZymExpr[] }`, or `null`
    /// when the generic system is singular/inconsistent.
    #[wasm_bindgen(js_name = solveGuarded)]
    pub fn solve_guarded(&self, b: &js_sys::Array) -> Result<JsValue> {
        let rhs: Vec<ExprId> = {
            let arena = self.ctx.read()?;
            let mut items = Vec::with_capacity(b.length() as usize);
            for item in b.iter() {
                items.push(coerce(&arena, &self.ctx, &item, "solveGuarded() rhs")?);
            }
            items
        };
        let result = {
            let arena = self.ctx.read()?;
            self.m
                .solve_guarded(&arena, &rhs)
                .map_err(|e| invalid(format!("solveGuarded failed: {e:?}")))?
        };
        let Some(guarded) = result else {
            return Ok(JsValue::NULL);
        };
        let solution = ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(guarded.solution.len(), 1, guarded.solution),
        );
        let obj = js_sys::Object::new();
        js_sys::Reflect::set(&obj, &JsValue::from_str("solution"), &solution.into())
            .map_err(|_| crate::error::err("engine error: cannot build solveGuarded result"))?;
        let guards = js_sys::Array::new();
        for id in guarded.non_degeneracy {
            guards.push(&ZymExpr::new(Arc::clone(&self.ctx), id).into());
        }
        js_sys::Reflect::set(&obj, &JsValue::from_str("nonDegeneracy"), &guards)
            .map_err(|_| crate::error::err("engine error: cannot build solveGuarded result"))?;
        Ok(obj.into())
    }

    /// Matrix inverse.
    pub fn inv(&self) -> Result<ZymMatrix> {
        let inv = {
            let arena = self.ctx.read()?;
            zym_linalg::sym_inv(&arena, &self.m)
        }
        .ok_or_else(|| invalid("matrix is singular"))?;
        Ok(ZymMatrix::from_matrix(Arc::clone(&self.ctx), inv))
    }

    /// Characteristic polynomial in `var`.
    pub fn charpoly(&self, var: &ZymExpr) -> Result<ZymExpr> {
        let id = {
            let arena = self.ctx.read()?;
            if !Arc::ptr_eq(&self.ctx, &var.ctx) {
                return Err(invalid(
                    "cannot combine expressions from different ZymContext instances",
                ));
            }
            let sym = expr_symbol(&arena, var.id)
                .map_err(|_| invalid("charpoly() variable must be a single symbol"))?;
            let var_expr = arena.intern_sym(RegionKind::Base, sym);
            zym_linalg::charpoly(&arena, &self.m, var_expr)
        };
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Exact matrix rank (pivot count of RREF).
    pub fn rank(&self) -> Result<usize> {
        let arena = self.ctx.read()?;
        let (_, pivots) = zym_linalg::sym_rref(&arena, &self.m);
        Ok(pivots.len())
    }

    /// Nullspace basis as an array of `cols x 1` column `ZymMatrix` vectors.
    pub fn nullspace(&self) -> Result<Vec<ZymMatrix>> {
        let arena = self.ctx.read()?;
        let vectors = zym_linalg::nullspace(&arena, &self.m);
        Ok(vectors
            .into_iter()
            .map(|entries| {
                ZymMatrix::from_matrix(
                    Arc::clone(&self.ctx),
                    SymMatrix::new(entries.len(), 1, entries),
                )
            })
            .collect())
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Result<ZymMatrix> {
        let mut entries = Vec::with_capacity(self.m.entries.len());
        for c in 0..self.m.cols {
            for r in 0..self.m.rows {
                entries.push(self.m.get(r, c));
            }
        }
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.cols, self.m.rows, entries),
        ))
    }

    /// Element-wise `self + other`.
    pub fn add(&self, other: &ZymMatrix) -> Result<ZymMatrix> {
        self.ensure_same_ctx(other)?;
        if self.m.rows != other.m.rows || self.m.cols != other.m.cols {
            return Err(invalid(format!(
                "add() shape mismatch: ({}, {}) vs ({}, {})",
                self.m.rows, self.m.cols, other.m.rows, other.m.cols
            )));
        }
        let arena = self.ctx.read()?;
        let entries = self
            .m
            .entries
            .iter()
            .zip(other.m.entries.iter())
            .map(|(&a, &b)| arena.add(RegionKind::Base, &[a, b]))
            .collect();
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, self.m.cols, entries),
        ))
    }

    /// Element-wise `self - other`.
    pub fn sub(&self, other: &ZymMatrix) -> Result<ZymMatrix> {
        self.ensure_same_ctx(other)?;
        if self.m.rows != other.m.rows || self.m.cols != other.m.cols {
            return Err(invalid(format!(
                "sub() shape mismatch: ({}, {}) vs ({}, {})",
                self.m.rows, self.m.cols, other.m.rows, other.m.cols
            )));
        }
        let arena = self.ctx.read()?;
        let entries = self
            .m
            .entries
            .iter()
            .zip(other.m.entries.iter())
            .map(|(&a, &b)| arena.sub(RegionKind::Base, a, b))
            .collect();
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, self.m.cols, entries),
        ))
    }

    /// Matrix product `self * other`.
    pub fn mul(&self, other: &ZymMatrix) -> Result<ZymMatrix> {
        self.ensure_same_ctx(other)?;
        if self.m.cols != other.m.rows {
            return Err(invalid(format!(
                "mul() inner dimension mismatch: ({}, {}) * ({}, {})",
                self.m.rows, self.m.cols, other.m.rows, other.m.cols
            )));
        }
        let arena = self.ctx.read()?;
        let mut entries = Vec::with_capacity(self.m.rows * other.m.cols);
        for r in 0..self.m.rows {
            for c in 0..other.m.cols {
                let mut terms = Vec::with_capacity(self.m.cols);
                for k in 0..self.m.cols {
                    terms.push(arena.mul(RegionKind::Base, &[self.m.get(r, k), other.m.get(k, c)]));
                }
                entries.push(arena.add(RegionKind::Base, &terms));
            }
        }
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, other.m.cols, entries),
        ))
    }

    /// Element-wise scalar multiplication `self * scalar`.
    pub fn scale(&self, scalar: &ZymExpr) -> Result<ZymMatrix> {
        if !Arc::ptr_eq(&self.ctx, &scalar.ctx) {
            return Err(invalid(
                "cannot combine expressions from different ZymContext instances",
            ));
        }
        let arena = self.ctx.read()?;
        let entries = self
            .m
            .entries
            .iter()
            .map(|&e| arena.mul(RegionKind::Base, &[e, scalar.id]))
            .collect();
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, self.m.cols, entries),
        ))
    }

    /// Element-wise `-self`.
    pub fn neg(&self) -> Result<ZymMatrix> {
        let arena = self.ctx.read()?;
        let entries = self
            .m
            .entries
            .iter()
            .map(|&e| arena.neg(RegionKind::Base, e))
            .collect();
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, self.m.cols, entries),
        ))
    }

    /// Applies `zym_rules::simplify` to every entry.
    pub fn simplify(&self) -> Result<ZymMatrix> {
        let arena = self.ctx.read()?;
        let entries = self
            .m
            .entries
            .iter()
            .map(|&e| zym_rules::simplify(&arena, e))
            .collect();
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, self.m.cols, entries),
        ))
    }

    /// Sum of diagonal entries (square matrices).
    pub fn trace(&self) -> Result<ZymExpr> {
        if !self.m.is_square() {
            return Err(invalid("trace() requires a square matrix"));
        }
        let arena = self.ctx.read()?;
        let diag: Vec<ExprId> = (0..self.m.rows).map(|i| self.m.get(i, i)).collect();
        let id = arena.add(RegionKind::Base, &diag);
        Ok(ZymExpr::new(Arc::clone(&self.ctx), id))
    }

    /// Horizontal concatenation `[self | other]`.
    #[wasm_bindgen(js_name = rowJoin)]
    pub fn row_join(&self, other: &ZymMatrix) -> Result<ZymMatrix> {
        self.ensure_same_ctx(other)?;
        if self.m.rows != other.m.rows {
            return Err(invalid(format!(
                "rowJoin() needs equal row counts, got {} and {}",
                self.m.rows, other.m.rows
            )));
        }
        let cols = self.m.cols + other.m.cols;
        let mut entries = Vec::with_capacity(self.m.rows * cols);
        for r in 0..self.m.rows {
            for c in 0..self.m.cols {
                entries.push(self.m.get(r, c));
            }
            for c in 0..other.m.cols {
                entries.push(other.m.get(r, c));
            }
        }
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(self.m.rows, cols, entries),
        ))
    }

    /// Vertical concatenation `[self; other]`.
    #[wasm_bindgen(js_name = colJoin)]
    pub fn col_join(&self, other: &ZymMatrix) -> Result<ZymMatrix> {
        self.ensure_same_ctx(other)?;
        if self.m.cols != other.m.cols {
            return Err(invalid(format!(
                "colJoin() needs equal column counts, got {} and {}",
                self.m.cols, other.m.cols
            )));
        }
        let rows = self.m.rows + other.m.rows;
        let mut entries = self.m.entries.clone();
        entries.extend_from_slice(&other.m.entries);
        Ok(ZymMatrix::from_matrix(
            Arc::clone(&self.ctx),
            SymMatrix::new(rows, self.m.cols, entries),
        ))
    }

    /// `true` when every entry is canonical zero.
    #[wasm_bindgen(getter, js_name = isZeroMatrix)]
    pub fn is_zero_matrix(&self) -> bool {
        self.m.entries.iter().all(|&e| e == ExprId::ZERO)
    }

    /// Sorted free symbol expressions occurring across all entries.
    #[wasm_bindgen(js_name = freeSymbols)]
    pub fn free_symbols(&self) -> Result<Vec<ZymExpr>> {
        let arena = self.ctx.read()?;
        let mut syms = zym_rules::collect_symbols(&arena, &self.m.entries);
        syms.sort_by(|&a, &b| arena.symbols.name(a).cmp(arena.symbols.name(b)));
        Ok(syms
            .into_iter()
            .map(|s| ZymExpr::new(Arc::clone(&self.ctx), arena.intern_sym(RegionKind::Base, s)))
            .collect())
    }

    /// Structural matrix equality (same context, shape, and hash-consed entries).
    pub fn equals(&self, other: &ZymMatrix) -> Result<bool> {
        self.ensure_same_ctx(other)?;
        Ok(self.m.rows == other.m.rows
            && self.m.cols == other.m.cols
            && self.m.entries == other.m.entries)
    }

    /// LaTeX `\left[\begin{matrix} ... \end{matrix}\right]` form.
    #[wasm_bindgen(js_name = toLatex)]
    pub fn to_latex(&self) -> Result<String> {
        let arena = self.ctx.read()?;
        let mut out = String::from("\\left[\\begin{matrix} ");
        for r in 0..self.m.rows {
            if r > 0 {
                out.push_str(" \\\\ ");
            }
            for c in 0..self.m.cols {
                if c > 0 {
                    out.push_str(" & ");
                }
                out.push_str(&zym_syntax::format_latex(&arena, self.m.get(r, c)));
            }
        }
        out.push_str(" \\end{matrix}\\right]");
        Ok(out)
    }
}

/// Converts an exact integer to a JavaScript `BigInt`.
pub(crate) fn integer_to_bigint(v: &Integer) -> Result<js_sys::BigInt> {
    js_sys::BigInt::new(&JsValue::from_str(&v.to_string()))
        .map_err(|_| crate::error::err("engine error: cannot build BigInt"))
}

/// A dense matrix of arbitrary-precision integers.
#[wasm_bindgen]
pub struct ZymIntMatrix {
    m: Arc<IntMatrix>,
}

impl ZymIntMatrix {
    fn from_matrix(m: IntMatrix) -> Self {
        Self { m: Arc::new(m) }
    }

    /// Builds an exact integer matrix from `i64` rows.
    ///
    /// Native helper for `tests/native_core.rs`.
    #[doc(hidden)]
    pub fn from_i64_rows(rows: Vec<Vec<i64>>) -> Result<ZymIntMatrix> {
        if rows.is_empty() {
            return Err(invalid("matrix needs at least one row"));
        }
        let n_rows = rows.len();
        let n_cols = rows[0].len();
        if n_cols == 0 {
            return Err(invalid("matrix rows must not be empty"));
        }
        if rows.iter().any(|r| r.len() != n_cols) {
            return Err(invalid("all matrix rows must have the same length"));
        }
        let data: Vec<Integer> = rows.into_iter().flatten().map(Integer::from).collect();
        Ok(Self::from_matrix(IntMatrix::new(n_rows, n_cols, data)))
    }

    fn form_array(items: Vec<ZymIntMatrix>) -> js_sys::Array {
        let out = js_sys::Array::new();
        for item in items {
            out.push(&item.into());
        }
        out
    }
}

#[wasm_bindgen]
impl ZymIntMatrix {
    /// `new ZymIntMatrix([[1, 2], [3, 4]])`; entries are numbers, BigInts or
    /// decimal strings.
    #[wasm_bindgen(constructor)]
    pub fn new(rows: &js_sys::Array) -> Result<ZymIntMatrix> {
        let mut data: Vec<Vec<Integer>> = Vec::with_capacity(rows.length() as usize);
        for row in rows.iter() {
            let row = row
                .dyn_into::<js_sys::Array>()
                .map_err(|_| invalid("int matrix rows must be arrays"))?;
            let mut entries = Vec::with_capacity(row.length() as usize);
            for item in row.iter() {
                let text = js_integer_text(&item, "int matrix entry")?;
                let v = text
                    .trim()
                    .parse::<Integer>()
                    .map_err(|_| invalid("cannot interpret matrix entry as an integer"))?;
                entries.push(v);
            }
            if entries.is_empty() {
                return Err(invalid("matrix rows must not be empty"));
            }
            data.push(entries);
        }
        if data.is_empty() {
            return Err(invalid("matrix needs at least one row"));
        }
        let cols = data[0].len();
        if data.iter().any(|r| r.len() != cols) {
            return Err(invalid("all matrix rows must have the same length"));
        }
        let (r, c) = (data.len(), cols);
        Ok(Self::from_matrix(IntMatrix::new(
            r,
            c,
            data.into_iter().flatten().collect(),
        )))
    }

    /// Number of rows.
    #[wasm_bindgen(getter)]
    pub fn rows(&self) -> usize {
        self.m.rows
    }

    /// Number of columns.
    #[wasm_bindgen(getter)]
    pub fn cols(&self) -> usize {
        self.m.cols
    }

    /// `[rows, cols]`.
    #[wasm_bindgen(getter)]
    pub fn shape(&self) -> js_sys::Array {
        let out = js_sys::Array::new();
        out.push(&JsValue::from_f64(self.m.rows as f64));
        out.push(&JsValue::from_f64(self.m.cols as f64));
        out
    }

    /// Element at `(row, col)` as a decimal string.
    #[wasm_bindgen(js_name = getText)]
    pub fn get_text(&self, row: usize, col: usize) -> Result<String> {
        if row >= self.m.rows || col >= self.m.cols {
            return Err(invalid("matrix index out of range"));
        }
        Ok(self.m.get(row, col).to_string())
    }

    /// Element at `(row, col)` as a `BigInt`.
    pub fn get(&self, row: usize, col: usize) -> Result<js_sys::BigInt> {
        if row >= self.m.rows || col >= self.m.cols {
            return Err(invalid("matrix index out of range"));
        }
        integer_to_bigint(self.m.get(row, col))
    }

    /// Nested JS array of the entries (each a `BigInt`).
    #[wasm_bindgen(js_name = tolist)]
    pub fn to_list(&self) -> Result<js_sys::Array> {
        let out = js_sys::Array::new();
        for r in 0..self.m.rows {
            let row = js_sys::Array::new();
            for c in 0..self.m.cols {
                row.push(&integer_to_bigint(self.m.get(r, c))?.into());
            }
            out.push(&row);
        }
        Ok(out)
    }

    /// Diagnostics string.
    #[wasm_bindgen(js_name = toString)]
    pub fn fmt_to_string(&self) -> String {
        let mut out = String::from("ZymIntMatrix([");
        for r in 0..self.m.rows {
            if r > 0 {
                out.push_str(", ");
            }
            out.push('[');
            for c in 0..self.m.cols {
                if c > 0 {
                    out.push_str(", ");
                }
                out.push_str(&self.m.get(r, c).to_string());
            }
            out.push(']');
        }
        out.push_str("])");
        out
    }

    /// Determinant as a decimal string, or `None` for non-square matrices
    ///.
    #[wasm_bindgen(js_name = detText)]
    pub fn det_text(&self) -> Option<String> {
        self.m.det().map(|d| d.to_string())
    }

    /// Determinant, or `null` for non-square matrices.
    pub fn det(&self) -> Result<JsValue> {
        match self.m.det() {
            Some(d) => Ok(integer_to_bigint(&d)?.into()),
            None => Ok(JsValue::NULL),
        }
    }

    /// Hermite normal form plus the unimodular transform.
    #[wasm_bindgen(js_name = hnfParts)]
    pub fn hnf_parts(&self) -> Vec<ZymIntMatrix> {
        let (h, u) = zym_linalg::hnf(&self.m);
        vec![Self::from_matrix(h), Self::from_matrix(u)]
    }

    /// Smith normal form plus the transforms.
    #[wasm_bindgen(js_name = snfParts)]
    pub fn snf_parts(&self) -> Vec<ZymIntMatrix> {
        let (s, u, v) = zym_linalg::snf(&self.m);
        vec![
            Self::from_matrix(s),
            Self::from_matrix(u),
            Self::from_matrix(v),
        ]
    }

    /// LLL reduction (`delta = 3/4`) of the row basis.
    #[wasm_bindgen(js_name = lllParts)]
    pub fn lll_parts(&self) -> Result<Vec<ZymIntMatrix>> {
        let res = zym_linalg::lll(&self.m).map_err(from_int_forms)?;
        Ok(vec![
            Self::from_matrix(res.basis),
            Self::from_matrix(res.transform),
        ])
    }

    /// Hermite normal form plus the unimodular transform: `[h, u]`.
    pub fn hnf(&self) -> js_sys::Array {
        Self::form_array(self.hnf_parts())
    }

    /// Smith normal form plus the transforms: `[s, u, v]` with `s = u * a * v`.
    pub fn snf(&self) -> js_sys::Array {
        Self::form_array(self.snf_parts())
    }

    /// LLL reduction (`delta = 3/4`) of the row basis: `[basis, transform]`.
    pub fn lll(&self) -> Result<js_sys::Array> {
        Ok(Self::form_array(self.lll_parts()?))
    }
}
