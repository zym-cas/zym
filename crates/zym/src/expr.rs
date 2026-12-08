//! [`Expr`]: a cheap `(Context, ExprId)` handle with ergonomic operators.
//!
//! The arena is hash-consed, so `a == b` is an id comparison inside one context
//! and `hash64()` is the node's content hash. Mixed-context operands are
//! rejected by every `try_*` method with [`ZymError::ForeignContext`]; the
//! `std::ops` implementations panic with the same diagnostic because an
//! operator has nowhere to return an error.
//!
//! ```rust
//! use zym::prelude::*;
//!
//! let ctx = Context::new();
//! let (x, y) = (ctx.symbol("x"), ctx.symbol("y"));
//! let f = (x.powi(2) + 2 * &y) / (1 + &x);   // owned and borrowed operands mix freely
//! assert_eq!(f.to_infix(), "(x^2 + 2*y)/(x + 1)");
//! ```

use std::fmt;
use std::hash::{Hash, Hasher};

use zym_core::{Arena, Coeff8, ConstId, ExprId, ExtKind, FunKind, Op, RegionKind, SymbolId};
use zym_rules::free_symbols as engine_free_symbols;

use crate::compiled::{CompiledProgram, WgslPrecision};
use crate::context::Context;
use crate::error::ZymError;
use crate::LimitDir;

/// A symbolic expression bound to its [`Context`].
///
/// Cloning is an `Arc` bump plus a 4-byte id copy; expressions are `Send +
/// Sync` and can be shared across threads.
#[derive(Clone)]
pub struct Expr {
    pub(crate) ctx: Context,
    pub(crate) id: ExprId,
}

/// The operator selector behind [`Expr`]'s overloaded arithmetic.
#[derive(Clone, Copy)]
pub(crate) enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
}

impl Expr {
    pub(crate) fn new(ctx: Context, id: ExprId) -> Self {
        Self { ctx, id }
    }

    /// The raw arena id (valid inside [`Expr::context`]'s arena only).
    #[inline]
    pub fn raw_id(&self) -> ExprId {
        self.id
    }

    /// The context that owns this expression.
    #[inline]
    pub fn context(&self) -> &Context {
        &self.ctx
    }

    /// The node's content hash (`NodeMeta::hash64`).
    pub fn hash64(&self) -> u64 {
        self.ctx.with_arena(|a| a.meta(self.id).hash64)
    }

    // ------------------------------------------------------------------
    // Arithmetic
    // ------------------------------------------------------------------

    fn combine(lhs: &Expr, rhs: &Expr, op: BinOp) -> Expr {
        Self::try_combine(lhs, rhs, op).unwrap_or_else(|e| panic!("{e}"))
    }

    fn try_combine(lhs: &Expr, rhs: &Expr, op: BinOp) -> Result<Expr, ZymError> {
        lhs.ctx.ensure_same(rhs)?;
        let arena = lhs.ctx.read();
        let (a, b) = (lhs.id, rhs.id);
        let id = match op {
            BinOp::Add => arena.add(RegionKind::Base, &[a, b]),
            BinOp::Sub => arena.sub(RegionKind::Base, a, b),
            BinOp::Mul => arena.mul(RegionKind::Base, &[a, b]),
            BinOp::Div => {
                let inv = arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, -1));
                arena.mul(RegionKind::Base, &[a, inv])
            }
        };
        Ok(lhs.ctx.make_expr(id))
    }

    /// Fallible `self + rhs`.
    pub fn try_add(&self, rhs: &Expr) -> Result<Expr, ZymError> {
        Self::try_combine(self, rhs, BinOp::Add)
    }

    /// Fallible `self - rhs`.
    pub fn try_sub(&self, rhs: &Expr) -> Result<Expr, ZymError> {
        Self::try_combine(self, rhs, BinOp::Sub)
    }

    /// Fallible `self * rhs`.
    pub fn try_mul(&self, rhs: &Expr) -> Result<Expr, ZymError> {
        Self::try_combine(self, rhs, BinOp::Mul)
    }

    /// Fallible `self / rhs` (canonical `self * rhs^-1`).
    pub fn try_div(&self, rhs: &Expr) -> Result<Expr, ZymError> {
        Self::try_combine(self, rhs, BinOp::Div)
    }

    /// The exact integer `v` in this expression's context.
    pub(crate) fn int_lit(&self, v: i64) -> Expr {
        self.ctx.int(v)
    }

    /// `-self`.
    pub fn neg(&self) -> Expr {
        let arena = self.ctx.read();
        self.ctx.make_expr(arena.neg(RegionKind::Base, self.id))
    }

    // ------------------------------------------------------------------
    // Builders
    // ------------------------------------------------------------------

    /// `self ^ exp`.
    pub fn pow(&self, exp: &Expr) -> Expr {
        self.ctx.ensure_same(exp).unwrap_or_else(|e| panic!("{e}"));
        let arena = self.ctx.read();
        self.ctx
            .make_expr(arena.pow(RegionKind::Base, self.id, exp.id))
    }

    /// `self ^ n` for an exact integer exponent.
    pub fn powi(&self, n: i64) -> Expr {
        let arena = self.ctx.read();
        let exp = arena.int(RegionKind::Base, n);
        self.ctx
            .make_expr(arena.pow(RegionKind::Base, self.id, exp))
    }

    /// `self || other` as a canonical `ExtKind::Parallel` node.
    pub fn parallel(&self, other: &Expr) -> Expr {
        self.ctx
            .ensure_same(other)
            .unwrap_or_else(|e| panic!("{e}"));
        let arena = self.ctx.read();
        self.ctx
            .make_expr(arena.parallel(RegionKind::Base, &[self.id, other.id]))
    }

    fn fun(&self, kind: FunKind) -> Expr {
        let arena = self.ctx.read();
        self.ctx
            .make_expr(arena.fun(RegionKind::Base, kind, &[self.id]))
    }

    /// `sin(self)`.
    pub fn sin(&self) -> Expr {
        self.fun(FunKind::Sin)
    }

    /// `cos(self)`.
    pub fn cos(&self) -> Expr {
        self.fun(FunKind::Cos)
    }

    /// `tan(self)`.
    pub fn tan(&self) -> Expr {
        self.fun(FunKind::Tan)
    }

    /// `cot(self)`.
    pub fn cot(&self) -> Expr {
        self.fun(FunKind::Cot)
    }

    /// `sec(self)`.
    pub fn sec(&self) -> Expr {
        self.fun(FunKind::Sec)
    }

    /// `csc(self)`.
    pub fn csc(&self) -> Expr {
        self.fun(FunKind::Csc)
    }

    /// `exp(self)`.
    pub fn exp(&self) -> Expr {
        self.fun(FunKind::Exp)
    }

    /// `log(self)`.
    pub fn log(&self) -> Expr {
        self.fun(FunKind::Log)
    }

    /// `ln(self)` (alias of [`Expr::log`]).
    pub fn ln(&self) -> Expr {
        self.fun(FunKind::Log)
    }

    /// `sqrt(self)`.
    pub fn sqrt(&self) -> Expr {
        self.fun(FunKind::Sqrt)
    }

    /// `abs(self)`.
    pub fn abs(&self) -> Expr {
        self.fun(FunKind::Abs)
    }

    /// `sinh(self)`.
    pub fn sinh(&self) -> Expr {
        self.fun(FunKind::Sinh)
    }

    /// `cosh(self)`.
    pub fn cosh(&self) -> Expr {
        self.fun(FunKind::Cosh)
    }

    /// `tanh(self)`.
    pub fn tanh(&self) -> Expr {
        self.fun(FunKind::Tanh)
    }

    /// `asin(self)`.
    pub fn asin(&self) -> Expr {
        self.fun(FunKind::Asin)
    }

    /// `atan(self)`.
    pub fn atan(&self) -> Expr {
        self.fun(FunKind::Atan)
    }

    // ------------------------------------------------------------------
    // Formatting
    // ------------------------------------------------------------------

    /// Plain infix text (`x**2`-free: powers print as `x^2`).
    pub fn to_infix(&self) -> String {
        let cfg = zym_syntax::FormatConfig {
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        self.ctx
            .with_arena(|a| zym_syntax::format_infix_with_config(a, self.id, &cfg))
    }

    /// Compact infix text: no cosmetic spaces around `+`, `-`, `,`.
    pub fn to_infix_compact(&self) -> String {
        let cfg = zym_syntax::FormatConfig {
            pretty_bigfloat: true,
            compact: true,
            ..zym_syntax::FormatConfig::default()
        };
        self.ctx
            .with_arena(|a| zym_syntax::format_infix_with_config(a, self.id, &cfg))
    }

    /// Infix text in circuit mode: parallel nodes print as `a || b` and `i` is
    /// a symbol.
    pub fn to_infix_circuit(&self) -> String {
        let cfg = zym_syntax::FormatConfig::circuit();
        self.ctx
            .with_arena(|a| zym_syntax::format_infix_with_config(a, self.id, &cfg))
    }

    /// Infix text with an explicit [`zym_syntax::FormatConfig`].
    pub fn to_infix_with(&self, cfg: &zym_syntax::FormatConfig) -> String {
        self.ctx
            .with_arena(|a| zym_syntax::format_infix_with_config(a, self.id, cfg))
    }

    /// LaTeX text (parallel nodes always print as `\parallel`).
    pub fn to_latex(&self) -> String {
        let cfg = zym_syntax::FormatConfig {
            pretty_bigfloat: true,
            ..zym_syntax::FormatConfig::default()
        };
        self.ctx
            .with_arena(|a| zym_syntax::format_latex_with_config(a, self.id, &cfg))
    }

    /// LaTeX text with an explicit [`zym_syntax::FormatConfig`].
    pub fn to_latex_with(&self, cfg: &zym_syntax::FormatConfig) -> String {
        self.ctx
            .with_arena(|a| zym_syntax::format_latex_with_config(a, self.id, cfg))
    }

    // ------------------------------------------------------------------
    // Simplification and algebra
    // ------------------------------------------------------------------

    fn rewrite<F>(&self, f: F) -> Expr
    where
        F: FnOnce(&Arena, ExprId) -> ExprId,
    {
        let out = {
            let arena = self.ctx.read();
            f(&arena, self.id)
        };
        self.ctx.make_expr(out)
    }

    fn rewrite_mut<F>(&self, f: F) -> Expr
    where
        F: FnOnce(&mut Arena, ExprId) -> ExprId,
    {
        let out = {
            let mut arena = self.ctx.write();
            f(&mut arena, self.id)
        };
        self.ctx.make_expr(out)
    }

    /// Full simplifier.
    pub fn simplify(&self) -> Expr {
        self.rewrite(zym_rules::simplify)
    }

    /// Stage-1 monotonic normalisation (strictly non-growing).
    pub fn simplify_fast(&self) -> Expr {
        self.rewrite(zym_rules::simplify_fast)
    }

    /// Expand products and integer powers.
    pub fn expand(&self) -> Expr {
        self.rewrite(zym_rules::expand)
    }

    /// Cancel common factors.
    pub fn cancel(&self) -> Expr {
        self.rewrite(zym_rules::cancel)
    }

    /// Factor over the integers.
    pub fn factor(&self) -> Expr {
        self.rewrite(zym_rules::factor_expr)
    }

    /// Combine over a common denominator.
    pub fn together(&self) -> Expr {
        self.rewrite(zym_rules::together)
    }

    /// Trigonometric simplification (SymPy `trigsimp`).
    pub fn trigsimp(&self) -> Expr {
        self.rewrite(zym_rules::trigsimp)
    }

    /// Fu's trigonometric simplifier.
    pub fn fu(&self) -> Expr {
        self.rewrite(zym_rules::fu)
    }

    /// Rationalise radicals in denominators.
    pub fn radsimp(&self) -> Expr {
        self.rewrite(zym_rules::radsimp)
    }

    /// Denest nested square roots.
    pub fn sqrtdenest(&self) -> Expr {
        self.rewrite(zym_rules::sqrtdenest)
    }

    /// Refine under the symbol assumptions registered in this context.
    pub fn refine(&self) -> Expr {
        self.rewrite(zym_rules::refine)
    }

    /// Partial fractions in `var`.
    pub fn apart(&self, var: &Expr) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_rules::apart(&arena, self.id, sym)
        };
        self.ctx.make_expr(out)
    }

    /// Group terms by powers of `var`.
    pub fn collect(&self, var: &Expr) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_rules::collect(&arena, self.id, sym)
        };
        self.ctx.make_expr(out)
    }

    /// Combine powers with the same base.
    pub fn powsimp(&self, force: bool) -> Expr {
        let bits = self.ctx.assumptions();
        self.rewrite(move |a, id| zym_rules::powsimp(a, id, bits, force))
    }

    /// Denest nested powers.
    pub fn powdenest(&self, force: bool) -> Expr {
        let bits = self.ctx.assumptions();
        self.rewrite(move |a, id| zym_rules::powdenest(a, id, bits, force))
    }

    /// Combine logarithms of products/quotients.
    pub fn logcombine(&self, force: bool) -> Expr {
        let bits = self.ctx.assumptions();
        self.rewrite(move |a, id| zym_rules::logcombine(a, id, bits, force))
    }

    /// Expand logarithms of products/quotients/powers.
    pub fn expand_log(&self, force: bool) -> Expr {
        let bits = self.ctx.assumptions();
        self.rewrite(move |a, id| zym_rules::expand_log(a, id, bits, force))
    }

    /// Expand trigonometric angle sums and small integer multiples
    /// (SymPy `expand_trig`).
    pub fn expand_trig(&self) -> Expr {
        self.rewrite(zym_rules::expand_trig)
    }

    /// Numerically guess exact constants with tolerance `tol`.
    pub fn nsimplify(&self, tol: f64) -> Expr {
        self.rewrite(move |a, id| zym_rules::nsimplify(a, id, tol))
    }

    /// Simultaneous substitution of `(symbol, value)` pairs.
    pub fn subs(&self, pairs: &[(Expr, Expr)]) -> Expr {
        self.try_subs(pairs).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Fallible [`Expr::subs`].
    pub fn try_subs(&self, pairs: &[(Expr, Expr)]) -> Result<Expr, ZymError> {
        let arena = self.ctx.read();
        let mut resolved = Vec::with_capacity(pairs.len());
        for (old, new) in pairs {
            self.ctx.ensure_same(old)?;
            self.ctx.ensure_same(new)?;
            resolved.push((symbol_id(&self.ctx, &arena, old), new.id));
        }
        let out = zym_rules::subs(&arena, self.id, &resolved);
        Ok(self.ctx.make_expr(out))
    }

    // ------------------------------------------------------------------
    // Circuit
    // ------------------------------------------------------------------

    /// Folds `R1*R2/(R1+R2)`-style rational forms and nested parallells back
    /// into canonical `ExtKind::Parallel` nodes.
    pub fn fold_parallel(&self) -> Expr {
        self.rewrite_mut(|arena, id| zym_rules::fold_parallel(arena, id))
    }

    /// Expands every parallel node into its rational `N / D` form.
    pub fn expand_parallel(&self) -> Expr {
        self.rewrite_mut(|arena, id| zym_rules::expand_parallel(arena, id))
    }

    /// [`Expr::expand_parallel`] followed by [`Expr::cancel`].
    pub fn expand_parallel_cancel(&self) -> Expr {
        self.rewrite_mut(zym_rules::expand_parallel_cancel)
    }

    // ------------------------------------------------------------------
    // Calculus
    // ------------------------------------------------------------------

    /// `d/d(var) self`.
    pub fn diff(&self, var: &Expr) -> Expr {
        self.diff_n(var, 1)
    }

    /// `d^n/d(var)^n self` (`order = 0` returns `self`).
    pub fn diff_n(&self, var: &Expr, order: usize) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            let mut out = self.id;
            for _ in 0..order {
                out = zym_rules::diff(&arena, out, sym);
            }
            out
        };
        self.ctx.make_expr(out)
    }

    /// Taylor expansion around `x0` up to and including `order`.
    pub fn series(&self, var: &Expr, x0: &Expr, order: usize) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_calculus::series(&arena, self.id, sym, x0.id, order as u32)
        };
        self.ctx.make_expr(out)
    }

    /// `lim(self, var -> x0)` from `dir`.
    pub fn limit(&self, var: &Expr, x0: &Expr, dir: LimitDir) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_calculus::limit(&arena, self.id, sym, x0.id, dir)
        };
        self.ctx.make_expr(out)
    }

    /// Antiderivative in `var`.
    pub fn integrate(&self, var: &Expr) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_calculus::integrate(&arena, self.id, sym)
        };
        self.ctx.make_expr(out)
    }

    /// `integral(lo..hi) self d(var)`.
    pub fn integrate_definite(&self, var: &Expr, lo: &Expr, hi: &Expr) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_calculus::definite_integrate(&arena, self.id, sym, lo.id, hi.id)
        };
        self.ctx.make_expr(out)
    }

    /// Closed form of `sum(self, var = lo..hi)`.
    pub fn summation(&self, var: &Expr, lo: &Expr, hi: &Expr) -> Expr {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_calculus::summation(&arena, self.id, sym, lo.id, hi.id)
        };
        self.ctx.make_expr(out)
    }

    /// Solutions of `self = 0` for `var`.
    pub fn solve(&self, var: &Expr) -> Vec<Expr> {
        let out = {
            let arena = self.ctx.read();
            let sym = symbol_id(&self.ctx, &arena, var);
            zym_rules::solve_expr(&arena, self.id, sym)
        };
        out.into_iter().map(|id| self.ctx.make_expr(id)).collect()
    }

    // ------------------------------------------------------------------
    // Read-only introspection
    // ------------------------------------------------------------------

    /// Canonical node-kind tag: `"Zero"`, `"Int"`, `"Rat"`, `"Sym"`, `"Add"`,
    /// `"Mul"`, `"Pow"`, `"Fun"`, `"Parallel"`, `"Const"`, ...
    pub fn op_kind(&self) -> &'static str {
        self.ctx.with_arena(|a| op_kind_tag(a, self.id))
    }

    /// Direct children in canonical order (`[]` for atoms).
    pub fn args(&self) -> Vec<Expr> {
        let ids = self.ctx.with_arena(|a| a.children_of(self.id).to_vec());
        ids.into_iter().map(|id| self.ctx.make_expr(id)).collect()
    }

    /// Symbols occurring in this expression.
    pub fn free_symbols(&self) -> Vec<Expr> {
        let ids = self.ctx.with_arena(|a| {
            engine_free_symbols(a, self.id)
                .into_iter()
                .map(|sym| a.intern_sym(RegionKind::Base, sym))
                .collect::<Vec<_>>()
        });
        ids.into_iter().map(|id| self.ctx.make_expr(id)).collect()
    }

    /// Splits into `(numerator, denominator)` without simplifying.
    pub fn as_numer_denom(&self) -> (Expr, Expr) {
        let (num, den) = self.ctx.with_arena(|a| split_num_den(a, self.id));
        (self.ctx.make_expr(num), self.ctx.make_expr(den))
    }

    /// Exact `(numerator, denominator)` as arbitrary-precision decimal strings.
    ///
    /// Returns `None` for non-rational expressions. No `i64`/`i128` narrowing
    /// happens, so 100-digit rationals round-trip losslessly.
    pub fn as_rational(&self) -> Option<(String, String)> {
        let text = self
            .ctx
            .with_arena(|a| a.coeff_of(self.id).map(|coeff| a.coeff_to_string(coeff)))?;
        match text.split_once('/') {
            Some((num, den)) => Some((num.to_string(), den.to_string())),
            None => Some((text, "1".to_string())),
        }
    }

    /// `true` when the expression is structurally zero *or* becomes zero after
    /// the exact rational normal form (`(x+1)^2 - x^2 - 2*x - 1`).
    ///
    /// The hidden-zero engine answers most cases without expanding: a
    /// non-zero `F_p` image proves non-zero, while a zero image gates into
    /// the exact linear/`MPoly` stages. Transcendental identities such as
    /// `sin(x)^2 + cos(x)^2 - 1` keep the full simplifier fallback.
    ///
    /// This is deliberately stronger than [`Expr::is_zero`], which only
    /// recognises the canonical zero node (no algebra).
    pub fn is_zero_symbolic(&self) -> bool {
        if self.is_zero() {
            return true;
        }
        if let Some(answer) = self
            .ctx
            .with_arena(|arena| zym_rules::is_zero_symbolic(arena, self.id))
        {
            return answer;
        }
        let has_fun = self
            .ctx
            .with_arena(|arena| arena.meta(self.id).feat_mask & zym_core::FeatFlags::HAS_FUN != 0);
        if has_fun {
            // Trig and transcendental identities need rewriting rules; the
            // polynomial probe deliberately treats functions as opaque atoms.
            self.simplify().is_zero()
        } else {
            self.rat_normal().is_zero()
        }
    }

    /// Idempotent rational normal form: one flattened quotient, positive
    /// leading denominator and every exact common factor cancelled.
    pub fn rat_normal(&self) -> Expr {
        self.rewrite(zym_rules::rat_normal)
    }

    /// Flattened `(numerator, denominator)` with a positive leading
    /// denominator coefficient and exact polynomial cancellation.
    pub fn as_numer_denom_flat(&self) -> (Expr, Expr) {
        let (num, den) = self
            .ctx
            .with_arena(|a| zym_rules::as_numer_denom_flat(a, self.id));
        (self.ctx.make_expr(num), self.ctx.make_expr(den))
    }

    /// [`Expr::cancel`] with an observable [`zym_rules::CancelStatus`].
    pub fn cancel_with_status(&self) -> (Expr, zym_rules::CancelStatus) {
        let (id, status) = self
            .ctx
            .with_arena(|a| zym_rules::cancel_with_status(a, self.id));
        (self.ctx.make_expr(id), status)
    }

    /// Exact cancellation that bypasses the operation/term guards.
    pub fn cancel_exact(&self) -> Expr {
        self.rewrite(zym_rules::cancel_exact)
    }

    /// Builds `RootOf(poly, var, index)` in `poly`'s context.
    ///
    /// # Panics
    ///
    /// Panics when `var` belongs to a different [`Context`].
    pub fn root_of(poly: &Expr, var: &Expr, index: usize) -> Expr {
        poly.ctx
            .ensure_same(var)
            .unwrap_or_else(|e| panic!("Expr::root_of: {e}"));
        let id = poly
            .ctx
            .with_arena(|a| a.root_of(RegionKind::Base, poly.id, var.id, index));
        poly.ctx.make_expr(id)
    }

    /// `(poly, var, index)` for a `RootOf` node (legacy encodings included).
    pub fn root_of_parts(&self) -> Option<(Expr, Expr, usize)> {
        let parts = self.ctx.with_arena(|a| a.root_of_parts(self.id));
        parts.map(|(poly, var, index)| (self.ctx.make_expr(poly), self.ctx.make_expr(var), index))
    }

    /// Numerically evaluates a `RootOf` node to `dps` decimal digits.
    pub fn root_approx(&self, dps: u32) -> Result<Expr, ZymError> {
        let id = self
            .ctx
            .with_arena(|a| zym_poly::root_approx(a, RegionKind::Base, self.id, dps))
            .map_err(|e| ZymError::value(e.to_string()))?;
        Ok(self.ctx.make_expr(id))
    }

    /// Exact structural simultaneous replacement (`Basic.xreplace`).
    pub fn xreplace(&self, pairs: &[(Expr, Expr)]) -> Expr {
        for (from, to) in pairs {
            self.ctx.ensure_same(from).unwrap_or_else(|e| panic!("{e}"));
            self.ctx.ensure_same(to).unwrap_or_else(|e| panic!("{e}"));
        }
        let raw: Vec<(ExprId, ExprId)> = pairs.iter().map(|(a, b)| (a.id, b.id)).collect();
        let id = self
            .ctx
            .with_arena(|a| zym_rules::xreplace(a, RegionKind::Base, self.id, &raw));
        self.ctx.make_expr(id)
    }

    /// Descending coefficients of this expression as a polynomial in `var`
    /// (symbolic coefficients included).
    pub fn poly_coeffs(&self, var: &Expr) -> Result<Vec<Expr>, ZymError> {
        self.ctx.ensure_same(var)?;
        let sym = {
            let arena = self.ctx.read();
            symbol_id(&self.ctx, &arena, var)
        };
        let ids = self
            .ctx
            .with_arena(|a| zym_rules::poly_coeffs(a, self.id, sym));
        ids.map(|ids| ids.into_iter().map(|id| self.ctx.make_expr(id)).collect())
            .map_err(|e| ZymError::value(format!("poly_coeffs() needs a polynomial: {e:?}")))
    }

    /// All roots of `self = 0` in `var`, aggregated with multiplicity.
    pub fn roots_with_multiplicity(&self, var: &Expr) -> Vec<(Expr, u32)> {
        let sym = {
            let arena = self.ctx.read();
            symbol_id(&self.ctx, &arena, var)
        };
        let roots = self
            .ctx
            .with_arena(|a| zym_rules::roots_with_multiplicity(a, self.id, sym));
        roots
            .into_iter()
            .map(|(id, mult)| (self.ctx.make_expr(id), mult))
            .collect()
    }

    /// Exact irreducible factorization `(unit, [(factor, multiplicity)])`.
    pub fn factor_list(&self) -> (Expr, Vec<(Expr, u32)>) {
        let (unit, factors) = self.ctx.with_arena(|a| zym_rules::factor_list(a, self.id));
        (
            self.ctx.make_expr(unit),
            factors
                .into_iter()
                .map(|(id, mult)| (self.ctx.make_expr(id), mult))
                .collect(),
        )
    }

    /// Expansion through the `(var - point)^degree` term, without `O(...)`.
    pub fn series_terms(&self, var: &Expr, point: &Expr, degree: u32) -> Expr {
        self.ctx.ensure_same(var).unwrap_or_else(|e| panic!("{e}"));
        self.ctx
            .ensure_same(point)
            .unwrap_or_else(|e| panic!("{e}"));
        let id = self.ctx.with_arena(|a| {
            let sym = symbol_id(&self.ctx, a, var);
            zym_calculus::series_terms(a, self.id, sym, point.id, degree)
        });
        self.ctx.make_expr(id)
    }

    /// Saturated `count_ops` cost of the subtree.
    pub fn n_ops(&self) -> u16 {
        self.ctx.with_arena(|a| a.meta(self.id).n_ops)
    }

    /// Count of trigonometric function atoms in the subtree.
    pub fn n_trig(&self) -> u16 {
        self.ctx.with_arena(|a| a.meta(self.id).n_trig)
    }

    /// Arbitrary-precision evaluation at `dps` decimal digits.
    ///
    /// Constant subexpressions become `BigFloat` leaves; free symbols are
    /// preserved.
    pub fn evalf_mp(&self, dps: u32) -> Expr {
        self.evalf_mp_chop(dps, false)
    }

    /// [`Expr::evalf_mp`] with optional small-imaginary-part chopping.
    pub fn evalf_mp_chop(&self, dps: u32, chop: bool) -> Expr {
        let prec = zym_core::dps_to_prec(dps.max(1));
        let id = self.ctx.with_arena(|arena| {
            zym_poly::evalf_mp_full(arena, RegionKind::Base, self.id, prec, chop)
        });
        self.ctx.make_expr(id)
    }

    /// Splits this expression into `(real, imaginary)` parts.
    pub fn as_real_imag(&self) -> (Expr, Expr) {
        let (re, im) = self
            .ctx
            .with_arena(|arena| zym_rules::as_real_imag(arena, RegionKind::Base, self.id));
        (self.ctx.make_expr(re), self.ctx.make_expr(im))
    }

    /// Symbolic real part.
    pub fn re(&self) -> Expr {
        let id = self
            .ctx
            .with_arena(|arena| zym_rules::re_expr(arena, RegionKind::Base, self.id));
        self.ctx.make_expr(id)
    }

    /// Symbolic imaginary part.
    pub fn im(&self) -> Expr {
        let id = self
            .ctx
            .with_arena(|arena| zym_rules::im_expr(arena, RegionKind::Base, self.id));
        self.ctx.make_expr(id)
    }

    /// Symbolic complex conjugate.
    pub fn conjugate(&self) -> Expr {
        let id = self
            .ctx
            .with_arena(|arena| zym_rules::conjugate_expr(arena, RegionKind::Base, self.id));
        self.ctx.make_expr(id)
    }

    /// Numerical roots of this univariate polynomial in `var`.
    pub fn poly_nroots(&self, var: &Expr, dps: u32) -> Result<Vec<Expr>, ZymError> {
        let ctx = self.context();
        let (id, var_id) = (self.id, var.id);
        let (roots, _) = ctx.with_arena(|arena| {
            let poly = zym_poly::MPoly::from_dag(arena, id, &[var_id], zym_poly::Ordering::Lex)
                .map_err(|e| ZymError::value(format!("poly_nroots() needs a polynomial: {e:?}")))?;
            let roots =
                zym_poly::numerical_roots_mp(&poly, 0, arena, zym_core::dps_to_prec(dps.max(1)))
                    .map_err(|e| ZymError::value(format!("numerical_roots_mp failed: {e:?}")))?;
            let mut out = Vec::with_capacity(roots.len());
            for root in roots {
                if root.im.is_zero() {
                    out.push(if root.re.is_zero() {
                        ExprId::ZERO
                    } else {
                        arena.bigfloat(RegionKind::Base, root.re)
                    });
                } else {
                    let re = arena.bigfloat(RegionKind::Base, root.re);
                    let im = arena.bigfloat(RegionKind::Base, root.im);
                    out.push(arena.complex_from_parts(RegionKind::Base, re, im));
                }
            }
            Ok::<_, ZymError>((out, ()))
        })?;
        Ok(roots.into_iter().map(|id| ctx.make_expr(id)).collect())
    }

    /// Numeric real value of a ground expression.
    pub fn evalf(&self) -> Result<f64, ZymError> {
        let [re, im] = self.evalf_complex()?;
        if im != 0.0 {
            return Err(ZymError::value(
                "evalf() of a complex-valued expression; use evalf_complex()",
            ));
        }
        Ok(re)
    }

    /// Numeric `[re, im]` value of a ground expression.
    pub fn evalf_complex(&self) -> Result<[f64; 2], ZymError> {
        let program = {
            let arena = self.ctx.read();
            if !engine_free_symbols(&arena, self.id).is_empty() {
                return Err(ZymError::value(
                    "evalf() needs an expression without free symbols",
                ));
            }
            zym_jit::compile_multi(&arena, &[self.id], &[], &[])?
        };
        let mut out = [[0.0f64; 2]; 1];
        let mut scratch = vec![[0.0f64; 2]; program.scratch_len()];
        program.eval_complex(&[], &mut out, &mut scratch)?;
        Ok(out[0])
    }

    /// `true` for the canonical zero node.
    pub fn is_zero(&self) -> bool {
        self.ctx.with_arena(|a| a.op(self.id) == Op::Zero)
    }

    /// `true` for the exact integer one.
    pub fn is_one(&self) -> bool {
        self.ctx
            .with_arena(|a| a.op(self.id) == Op::Int && a.coeff_of(self.id) == Some(Coeff8::ONE))
    }

    /// `true` for an `Add` node.
    pub fn is_add(&self) -> bool {
        self.ctx.with_arena(|a| a.op(self.id) == Op::Add)
    }

    /// `true` for a `Mul` node.
    pub fn is_mul(&self) -> bool {
        self.ctx.with_arena(|a| a.op(self.id) == Op::Mul)
    }

    /// `true` for a `Pow` node.
    pub fn is_pow(&self) -> bool {
        self.ctx.with_arena(|a| a.op(self.id) == Op::Pow)
    }

    /// `true` for integer, rational and float leaves.
    pub fn is_number(&self) -> bool {
        self.ctx.with_arena(|a| {
            let op = a.op(self.id);
            op == Op::Int
                || op == Op::Rat
                || a.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Float)
        })
    }

    /// `true` for a symbol leaf.
    pub fn is_symbol(&self) -> bool {
        self.ctx.with_arena(|a| a.op(self.id) == Op::Sym)
    }

    /// `true` for a circuit `Parallel` node.
    pub fn is_parallel(&self) -> bool {
        self.ctx
            .with_arena(|a| a.ext_of(self.id).map(|e| e.kind) == Some(ExtKind::Parallel))
    }

    /// Symbol / function / constant name (`None` for other node kinds).
    pub fn name(&self) -> Option<String> {
        self.ctx.with_arena(|a| node_name(a, self.id))
    }

    // ------------------------------------------------------------------
    // Compilation
    // ------------------------------------------------------------------

    /// Compiles this expression as the single output of a [`CompiledProgram`].
    pub fn compile(&self, vars: &[Expr], params: &[Expr]) -> Result<CompiledProgram, ZymError> {
        self.ctx.compile(&[self.clone()], vars, params)
    }

    /// WGSL source for this expression compiled with `vars` / `params`.
    pub fn emit_wgsl(
        &self,
        vars: &[Expr],
        params: &[Expr],
        precision: WgslPrecision,
    ) -> Result<String, ZymError> {
        self.compile(vars, params)?.emit_wgsl(precision)
    }
}

impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_infix())
    }
}

impl fmt::Debug for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Expr({self})")
    }
}

impl PartialEq for Expr {
    fn eq(&self, other: &Self) -> bool {
        self.ctx.same(&other.ctx) && self.id == other.id
    }
}

impl Eq for Expr {}

impl Hash for Expr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash64().hash(state);
    }
}

impl std::ops::Neg for Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr::neg(&self)
    }
}

impl std::ops::Neg for &Expr {
    type Output = Expr;
    fn neg(self) -> Expr {
        Expr::neg(self)
    }
}

/// Declares all four reference/owned operand combinations.
macro_rules! impl_expr_binop {
    ($tr:ident, $meth:ident, $op:ident) => {
        impl std::ops::$tr<Expr> for Expr {
            type Output = Expr;
            fn $meth(self, rhs: Expr) -> Expr {
                Expr::combine(&self, &rhs, BinOp::$op)
            }
        }
        impl std::ops::$tr<&Expr> for Expr {
            type Output = Expr;
            fn $meth(self, rhs: &Expr) -> Expr {
                Expr::combine(&self, rhs, BinOp::$op)
            }
        }
        impl std::ops::$tr<Expr> for &Expr {
            type Output = Expr;
            fn $meth(self, rhs: Expr) -> Expr {
                Expr::combine(self, &rhs, BinOp::$op)
            }
        }
        impl std::ops::$tr<&Expr> for &Expr {
            type Output = Expr;
            fn $meth(self, rhs: &Expr) -> Expr {
                Expr::combine(self, rhs, BinOp::$op)
            }
        }
    };
}

impl_expr_binop!(Add, add, Add);
impl_expr_binop!(Sub, sub, Sub);
impl_expr_binop!(Mul, mul, Mul);
impl_expr_binop!(Div, div, Div);

/// `Expr op scalar` for every integer type convertible to `i64` (`i32`,
/// `i64`, `u8` .. `u32`, ...).
///
/// A *single* generic impl keeps bare literals unambiguous in every position,
/// including chained use: `let f = (x.powi(2) - 1) / 4;` infers `1` as `i32`
/// and converts it. Two concrete impls (`i32` and `i64`) would instead force
/// the caller to annotate the result type.
macro_rules! impl_expr_scalar_rhs {
    ($tr:ident, $meth:ident, $op:ident) => {
        impl<T: Into<i64>> std::ops::$tr<T> for Expr {
            type Output = Expr;
            fn $meth(self, rhs: T) -> Expr {
                Expr::combine(&self, &self.int_lit(rhs.into()), BinOp::$op)
            }
        }
        impl<T: Into<i64>> std::ops::$tr<T> for &Expr {
            type Output = Expr;
            fn $meth(self, rhs: T) -> Expr {
                Expr::combine(self, &self.int_lit(rhs.into()), BinOp::$op)
            }
        }
    };
}

/// `scalar op Expr` for `i64`.
///
/// The left-hand side must be a *single* concrete type: bare integer literals
/// resolve through the one applicable impl (Rust's integer fallback picks
/// `i32`, which unifies with this `i64` impl), so `1 + &x` and
/// `2 * &r1 / (&r1 + &r2)` both work without annotations. Explicit `i32`
/// scalars convert on the expression side (`x + 2i32`) and via
/// [`Context::int`] on the left.
macro_rules! impl_expr_scalar_lhs {
    ($tr:ident, $meth:ident, $op:ident) => {
        impl std::ops::$tr<Expr> for i64 {
            type Output = Expr;
            fn $meth(self, rhs: Expr) -> Expr {
                Expr::combine(&rhs.int_lit(self), &rhs, BinOp::$op)
            }
        }
        impl std::ops::$tr<&Expr> for i64 {
            type Output = Expr;
            fn $meth(self, rhs: &Expr) -> Expr {
                Expr::combine(&rhs.int_lit(self), rhs, BinOp::$op)
            }
        }
    };
}

impl_expr_scalar_rhs!(Add, add, Add);
impl_expr_scalar_rhs!(Sub, sub, Sub);
impl_expr_scalar_rhs!(Mul, mul, Mul);
impl_expr_scalar_rhs!(Div, div, Div);
impl_expr_scalar_lhs!(Add, add, Add);
impl_expr_scalar_lhs!(Sub, sub, Sub);
impl_expr_scalar_lhs!(Mul, mul, Mul);
impl_expr_scalar_lhs!(Div, div, Div);

// ----------------------------------------------------------------------
// Introspection helpers
// ----------------------------------------------------------------------

/// Extracts the [`SymbolId`] of a symbol expression.
///
/// # Panics
///
/// Panics on a foreign-context expression (whose id would be meaningless in
/// `arena`) and on a non-symbol operand.
fn symbol_id(ctx: &Context, arena: &Arena, expr: &Expr) -> SymbolId {
    assert!(ctx.same(expr.context()), "{}", ZymError::ForeignContext);
    let id = expr.raw_id();
    assert!(
        arena.op(id) == Op::Sym,
        "expected a single symbol, got `{}`",
        zym_syntax::format_infix(arena, id)
    );
    SymbolId(arena.node(id).payload)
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

/// Lower-case name of a builtin function node.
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

/// Display name of a mathematical constant leaf.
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

/// Symbol / function / constant name of a node.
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

/// True when `exp` is a numeric leaf with a negative value.
fn is_negative_exponent(arena: &Arena, exp: ExprId) -> bool {
    arena
        .coeff_of(exp)
        .map(|c| c.is_negative(arena.big_for(RegionKind::Base)))
        .unwrap_or(false)
}

/// `(numerator, denominator)` decimal strings of an exact leaf.
fn coeff_parts(arena: &Arena, c: Coeff8) -> (String, String) {
    if let Some(v) = c.as_small_int() {
        return (v.to_string(), "1".to_string());
    }
    if let Some((n, d)) = c.as_small_rat() {
        return (n.to_string(), d.to_string());
    }
    let text = c.to_string_value(arena.big_of_coeff(c));
    match text.split_once('/') {
        Some((n, d)) => (n.to_string(), d.to_string()),
        None => (text, "1".to_string()),
    }
}

/// Splits an expression into `(numerator, denominator)` without simplifying.
fn split_num_den(arena: &Arena, id: ExprId) -> (ExprId, ExprId) {
    let one = arena.int(RegionKind::Base, 1);
    let mut num: Vec<ExprId> = Vec::new();
    let mut den: Vec<ExprId> = Vec::new();
    let push = |branch: ExprId, num: &mut Vec<ExprId>, den: &mut Vec<ExprId>| {
        if arena.op(branch) == Op::Pow {
            let args = arena.children_of(branch);
            if args.len() == 2 && is_negative_exponent(arena, args[1]) {
                let positive = arena.neg(RegionKind::Base, args[1]);
                den.push(arena.pow(RegionKind::Base, args[0], positive));
                return;
            }
        }
        num.push(branch);
    };
    match arena.op(id) {
        Op::Mul => {
            for &child in arena.children_of(id) {
                push(child, &mut num, &mut den);
            }
        }
        Op::Rat => {
            in_place_rat(arena, id, &mut num, &mut den);
        }
        _ => push(id, &mut num, &mut den),
    }
    let numerator = match num.len() {
        0 => one,
        1 => num[0],
        _ => arena.mul(RegionKind::Base, &num),
    };
    let denominator = match den.len() {
        0 => one,
        1 => den[0],
        _ => arena.mul(RegionKind::Base, &den),
    };
    (numerator, denominator)
}

/// `Rational(p, q).as_numer_denom() == (p, q)` for small leaves.
fn in_place_rat(arena: &Arena, id: ExprId, num: &mut Vec<ExprId>, den: &mut Vec<ExprId>) {
    let Some(coeff) = arena.coeff_of(id) else {
        num.push(id);
        return;
    };
    let (p, q) = coeff_parts(arena, coeff);
    match (p.parse::<i64>(), q.parse::<i64>()) {
        (Ok(p), Ok(q)) => {
            num.push(arena.int(RegionKind::Base, p));
            den.push(arena.int(RegionKind::Base, q));
        }
        _ => num.push(id),
    }
}
