//! Tiered symbolic integration and definite integration.
//!
//! Pipeline (each tier is exact; failure falls through to the next):
//!
//! 1. linearity, constant factors and the elementary table;
//! 2. complete rational integration (division, Hermite reduction, square-free
//!    factorisation, real quadratic/quartic forms, Rothstein–Trager residues);
//! 3. rationalising radical engines (Möbius radicals, Euler substitutions for
//!    `sqrt(a x^2 + b x + c)`, Chebyshev binomials);
//! 4. exponential Risch differential equations and logarithmic derivative
//!    search (`R(x) exp(u)`, `log(x e^x + 1)`);
//! 5. kernel-inverting substitution (`u = g(x)` solved for `x = phi(u)`);
//! 6. trigonometric/hyperbolic rational functions (Bioche/Weierstrass);
//! 7. generalized LIATE integration by parts and polynomial times exp/trig;
//! 8. trigonometric power reduction;
//! 9. bounded Risch–Norman-style algebraic-tower derivative matching.
//!
//! Every candidate produced by tiers 3–9 passes the [`verify`] gate: a
//! candidate is returned only when `d/dx F == f` is proved exactly (including
//! radical reduction `sqrt(q)^2 = q`). When no tier succeeds the public entry
//! points return an inert `ExtKind::Integral` node.

use zym_core::{Arena, ExprId, Op, RegionKind, SymbolId};

use crate::util;

mod definite;
mod ibp;
mod radical;
mod rational;
mod risch;
mod special_values;
mod substitute;
mod table;
mod trig;
pub(crate) mod verify;

pub(crate) const MAX_DEPTH: usize = 10;
/// Bounded integration-by-parts recursion (LIATE).
pub(crate) const MAX_IBP_DEPTH: usize = 8;
pub(crate) const MAX_SUBSTITUTIONS: usize = 16;
/// Hard expression-size ceiling for every recursion step. Adversarial inputs
/// stop instead of letting a substitution chain grow without bound.
pub(crate) const MAX_EXPR_OPS: u16 = 3_000;

thread_local! {
    /// Deterministic per-call work budget. Every recursive integration attempt
    /// consumes one tick; adversarial inputs return the inert integral instead
    /// of exploring an exponential substitution tree.
    static STEP_BUDGET: std::cell::Cell<u32> = const { std::cell::Cell::new(u32::MAX) };
    /// Hard wall-clock guard: a single simplification step inside `zym-rules`
    /// can still be expensive, so the deterministic tick budget is backed by a
    /// deadline for adversarial inputs.
    static DEADLINE: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

#[inline]
pub(crate) fn tick() -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    if DEADLINE.with(|d| d.get().is_some_and(|t| std::time::Instant::now() >= t)) {
        return false;
    }
    STEP_BUDGET.with(|b| {
        let v = b.get();
        if v == 0 {
            false
        } else {
            b.set(v - 1);
            true
        }
    })
}

fn reset_budget(v: u32) {
    STEP_BUDGET.with(|b| b.set(v));
    #[cfg(not(target_arch = "wasm32"))]
    {
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(300);
        DEADLINE.with(|d| d.set(Some(deadline)));
    }
}

// ----------------------------------------------------------------------
// Public entry points
// ----------------------------------------------------------------------

/// Indefinite integral of `expr` with respect to `var`.
///
/// Returns the exact antiderivative or the canonical inert
/// `ExtKind::Integral` node when the function is outside the supported
/// fragment (for example `exp(-x^2)` or `sin(x)/x`).
pub fn integrate(arena: &Arena, expr: ExprId, var: SymbolId) -> ExprId {
    let _stage = zym_core::stage::timer("calc_integrate");
    let local = zym_core::private_arena();
    let Some(local_expr) = local.copy_expr_from(arena, expr, RegionKind::Base) else {
        return crate::inert::inert_integral(arena, RegionKind::Base, expr, var, None);
    };
    let local_var = local.symbols.intern(arena.symbols.name(var));
    reset_budget(15_000);
    // The engines are panic-free by construction; the guard is a last-resort
    // robustness net for adversarial inputs in third-party polynomial kernels.
    #[cfg(not(target_arch = "wasm32"))]
    let solved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        integrate_local(&local, local_expr, local_var, 0)
    }))
    .ok()
    .flatten();
    #[cfg(target_arch = "wasm32")]
    let solved = integrate_local(&local, local_expr, local_var, 0);
    match solved {
        Some(v) => arena
            .copy_expr_from(&local, v, RegionKind::Base)
            .unwrap_or_else(|| {
                crate::inert::inert_integral(arena, RegionKind::Base, expr, var, None)
            }),
        None => crate::inert::inert_integral(arena, RegionKind::Base, expr, var, None),
    }
}

/// Definite integral `integral_lo^hi expr dvar`.
///
/// The pole guard refuses a naive fundamental-theorem evaluation across an
/// interior singularity: a double divergence with the same sign gives
/// `+oo` / `-oo`, anything else stays inert.
pub fn definite_integrate(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    lo: ExprId,
    hi: ExprId,
) -> ExprId {
    let _stage = zym_core::stage::timer("calc_definite_integrate");
    let local = zym_core::private_arena();
    let (Some(local_expr), Some(local_lo), Some(local_hi)) = (
        local.copy_expr_from(arena, expr, RegionKind::Base),
        local.copy_expr_from(arena, lo, RegionKind::Base),
        local.copy_expr_from(arena, hi, RegionKind::Base),
    ) else {
        return crate::inert::inert_integral(arena, RegionKind::Base, expr, var, Some((lo, hi)));
    };
    let local_var = local.symbols.intern(arena.symbols.name(var));
    reset_budget(15_000);
    #[cfg(not(target_arch = "wasm32"))]
    let solved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        definite::definite_local(&local, local_expr, local_var, local_lo, local_hi)
    }))
    .ok()
    .flatten();
    #[cfg(target_arch = "wasm32")]
    let solved = definite::definite_local(&local, local_expr, local_var, local_lo, local_hi);
    match solved {
        Some(v) => arena
            .copy_expr_from(&local, v, RegionKind::Base)
            .unwrap_or_else(|| {
                crate::inert::inert_integral(arena, RegionKind::Base, expr, var, Some((lo, hi)))
            }),
        None => crate::inert::inert_integral(arena, RegionKind::Base, expr, var, Some((lo, hi))),
    }
}

// ----------------------------------------------------------------------
// Indefinite integration dispatch
// ----------------------------------------------------------------------

pub(crate) fn integrate_local(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    depth: usize,
) -> Option<ExprId> {
    if depth > MAX_DEPTH || !tick() || arena.meta(expr).n_ops > MAX_EXPR_OPS {
        return None;
    }
    let var_expr = arena.intern_sym(RegionKind::Base, var);
    if util::free_of(arena, expr, var) {
        return Some(arena.mul(RegionKind::Base, &[expr, var_expr]));
    }
    // Linearity over sums.
    if arena.op(expr) == Op::Add {
        let children = arena.children_of(expr).to_vec();
        let mut parts = Vec::with_capacity(children.len());
        for c in children {
            parts.push(integrate_local(arena, c, var, depth + 1)?);
        }
        return Some(arena.add(RegionKind::Base, &parts));
    }
    // Constant factors.
    if arena.op(expr) == Op::Mul {
        let children = arena.children_of(expr).to_vec();
        let mut consts: Vec<ExprId> = Vec::new();
        let mut deps: Vec<ExprId> = Vec::new();
        for c in children {
            if util::free_of(arena, c, var) {
                consts.push(c);
            } else {
                deps.push(c);
            }
        }
        if !consts.is_empty() && !deps.is_empty() {
            let inner = arena.mul(RegionKind::Base, &deps);
            let f = integrate_local(arena, inner, var, depth + 1)?;
            let mut factors = consts;
            factors.push(f);
            return Some(arena.mul(RegionKind::Base, &factors));
        }
    }
    // Equal-base rational powers in a product: `x^(7/3)/x = x^(4/3)` before
    // the table sees the quotient (also lets IBP recurse into the reduced
    // integrand instead of bailing out on an opaque product).
    if arena.meta(expr).feat_mask & zym_core::FeatFlags::HAS_POW != 0 {
        let combined = util::combine_powers(arena, expr);
        if combined != expr {
            return integrate_local(arena, combined, var, depth + 1);
        }
    }
    // Elementary table.
    if let Some(v) = timed("integrate_table", || {
        table::table(arena, expr, var, var_expr)
    }) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Rational functions.
    if let Some(v) = timed("integrate_rational_try", || {
        rational::integrate_rational(arena, expr, var, var_expr)
    }) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Real-domain radical normalisation (local to integration): half-integer
    // powers and radical products are folded before the radical engines.
    if arena.meta(expr).feat_mask & (zym_core::FeatFlags::HAS_SQRT | zym_core::FeatFlags::HAS_POW)
        != 0
    {
        let normalized = util::normalize_radicals(arena, expr);
        if normalized != expr {
            return integrate_local(arena, normalized, var, depth + 1);
        }
    }
    // Rationalising radicals (Möbius, Euler, quadratic forms).
    if let Some(v) = timed("integrate_radical_try", || {
        radical::try_radical(arena, expr, var, depth)
    }) {
        return Some(v);
    }
    // Algebraic tower ansatz first when the radical sits over a
    // transcendental radicand (e.g. sqrt(x + log x)); generic substitution
    // would otherwise explore an exponential tree first.
    if risch::has_transcendental_radical(arena, expr, var) {
        if let Some(v) = timed("integrate_tower_early", || {
            risch::try_tower_ansatz(arena, expr, var, depth)
        }) {
            return Some(v);
        }
    }
    // Exponential RDE and logarithmic derivative search.
    if let Some(v) = timed("integrate_risch_try", || {
        risch::try_risch(arena, expr, var, depth)
    }) {
        return Some(v);
    }
    // A pure exponential RDE with no rational solution is provably
    // non-elementary: stop instead of exploring substitutions.
    if risch::pure_exp_rational(arena, expr, var) {
        return None;
    }
    // Fast LIATE attempt for an inverse/log factor with a rational partner.
    if ibp::should_try_early(arena, expr, var) {
        if let Some(v) = timed("integrate_parts_early", || {
            ibp::integrate_parts(arena, expr, var, depth)
        }) {
            return Some(zym_rules::simplify_fast(arena, v));
        }
    }
    // u-substitution, kernel inversion included.
    if let Some(v) = timed("integrate_usub_try", || {
        substitute::try_substitution(arena, expr, var, depth)
    }) {
        return Some(v);
    }
    // Integration by parts.
    if let Some(v) = timed("integrate_parts_try", || {
        ibp::integrate_parts(arena, expr, var, depth)
    }) {
        return Some(zym_rules::simplify_fast(arena, v));
    }
    // Trigonometric power reduction.
    if let Some(v) = timed("integrate_trig_try", || {
        trig::integrate_trig_powers(arena, expr, var, depth)
    }) {
        return Some(zym_rules::simplify_fast(arena, v));
    }

    // Trigonometric/hyperbolic rational functions.
    if let Some(v) = timed("integrate_trig_rational_try", || {
        trig::try_trig_rational(arena, expr, var, depth)
    }) {
        return Some(v);
    }
    // Bounded Risch–Norman derivative matching over algebraic towers.
    if let Some(v) = timed("integrate_tower_try", || {
        risch::try_tower_ansatz(arena, expr, var, depth)
    }) {
        return Some(v);
    }
    None
}

fn timed<T>(name: &'static str, f: impl FnOnce() -> Option<T>) -> Option<T> {
    let _stage = zym_core::stage::timer(name);
    f()
}

// ----------------------------------------------------------------------
// Polynomial-in-the-variable helpers
// ----------------------------------------------------------------------

pub(crate) fn affine(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<(ExprId, ExprId)> {
    let coeffs = util::poly_coeffs(arena, expr, var, var_expr)?;
    if coeffs.len() != 2 || util::is_zero(arena, coeffs[1]) {
        return None;
    }
    Some((coeffs[1], coeffs[0]))
}

pub(crate) fn quadratic(
    arena: &Arena,
    expr: ExprId,
    var: SymbolId,
    var_expr: ExprId,
) -> Option<(ExprId, ExprId, ExprId)> {
    let coeffs = util::poly_coeffs(arena, expr, var, var_expr)?;
    if coeffs.len() != 3 || util::is_zero(arena, coeffs[2]) {
        return None;
    }
    Some((coeffs[2], coeffs[1], coeffs[0]))
}
