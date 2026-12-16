//! Simplification After Generation (SAG): error-bounded pruning of rational
//! transfer functions.
//!
//! Given a symbolic `H(s, p) = N(s, p) / D(s, p)`, [`sag_simplify`] removes
//! additive terms whose contribution is numerically irrelevant on a frequency
//! grid (and optionally a set of extra parameter corners), then certifies the
//! result independently through the Phase 7B Micro-JIT.
//!
//! The hot path never rebuilds expressions or recompiles a JIT kernel per
//! candidate drop:
//!
//! 1. `as_numer_denom_flat` + `poly_coeffs` split `H` into coefficients
//!    `a_k(p)`, `b_k(p)`; every coefficient is decomposed into its top-level
//!    additive monomials once.
//! 2. Every monomial is evaluated at the nominal point and every extra corner
//!    exactly once (`term_val`), and the reference `N(jw)`, `D(jw)` and
//!    `H(jw)` tables are precomputed.
//! 3. Terms are ranked by their maximum normalized contribution, then a
//!    binary-search prefix drop plus one greedy sweep test candidates by
//!    mutating flat `f64` coefficient sums and evaluating a compact complex
//!    Horner polynomial. No `Arena` call happens inside the loop.
//! 4. The surviving terms are rebuilt **once**, normalized with `rat_normal`,
//!    optionally rewritten with `fold_parallel`, and certified with a single
//!    `[H_orig, H_simp]` fused `FlatProgram` sweep.

use std::collections::HashMap;

use zym_core::{Arena, ExprId, FeatFlags, Op, RegionKind, SymbolId};

use crate::CircuitError;

/// Hard node budget for the input expression. Larger inputs are rejected with
/// [`CircuitError::CapacityExceeded`] before any expansion runs.
const MAX_DAG_OPS: usize = 2_000_000;
/// Hard budget for decomposed additive terms.
pub(crate) const MAX_TERMS: usize = 200_000;
/// Hard budget for the frequency grid.
const MAX_GRID_POINTS: usize = 8192;
/// Ranked terms above this normalized contribution are never greedily tested
/// (unless the whole expression is tiny).
const EARLY_REJECT_SCORE: f64 = 0.5;
/// Tiny absolute magnitude used only to keep `log10` / divisions finite.
const MAG_FLOOR: f64 = 1e-300;

/// Configuration for [`sag_simplify`].
#[derive(Clone, Debug)]
pub struct SagConfig {
    /// Maximum allowed magnitude deviation in dB across all frequencies (and
    /// corners, if provided).
    pub max_mag_err_db: f64,
    /// Maximum allowed wrapped phase deviation in degrees across all
    /// frequencies (and corners, if provided).
    pub max_phase_err_deg: f64,
    /// Frequency grid (rad/s) for error checking (e.g. 256 log-spaced points).
    ///
    /// An empty grid selects 256 log-spaced points from 1 to 1e6 rad/s.
    pub omegas: Vec<f64>,
    /// Optional extra verification/pruning corners `[corner_idx][param_idx]`
    /// beyond the nominal point.
    pub extra_corners: Vec<Vec<f64>>,
    /// Apply [`zym_rules::fold_parallel`] to the pruned result to recover
    /// intuitive `R1 || R2` forms.
    pub fold_parallel: bool,
    /// Apply [`zym_rules::rat_normal`] after pruning to cancel newly exposed
    /// common factors.
    pub cancel_common: bool,
    /// Protect DC gain (`w = 0`) from excessive drift when true.
    pub preserve_dc: bool,
    /// Below this relative magnitude, phase error is ignored (avoids `0/0`
    /// noise at exact transmission zeros).
    pub phase_mag_floor_rel: f64,
}

impl Default for SagConfig {
    fn default() -> Self {
        Self {
            max_mag_err_db: 0.5,
            max_phase_err_deg: 2.0,
            omegas: Vec::new(),
            extra_corners: Vec::new(),
            fold_parallel: true,
            cancel_common: true,
            preserve_dc: true,
            phase_mag_floor_rel: 1e-6,
        }
    }
}

/// Statistics and independently certified error bounds.
#[derive(Clone, Debug)]
pub struct SagReport {
    /// Additive `N` + `D` terms in the generated expression.
    pub original_terms: usize,
    /// Terms kept after pruning.
    pub kept_terms: usize,
    /// Terms dropped (`original_terms - kept_terms`).
    pub dropped_terms: usize,
    /// Unique DAG nodes reachable from the input expression.
    pub original_ops: usize,
    /// Unique DAG nodes reachable from the returned expression.
    pub simplified_ops: usize,
    /// Certified worst-case magnitude error in dB (Phase 7B Micro-JIT).
    pub max_mag_err_db: f64,
    /// Certified worst-case wrapped phase error in degrees.
    pub max_phase_err_deg: f64,
    /// Frequency (rad/s) at which the worst magnitude error occurred.
    pub worst_omega: f64,
    /// Number of parameter corners certified (nominal + `extra_corners`).
    pub verified_corners: usize,
    /// Number of incremental drop trials performed in Stage 3.
    pub drop_trials: usize,
    /// Time spent in the Stage-3 pruning loop in microseconds (`0` on
    /// `wasm32`, where `Instant` is unavailable).
    pub prune_us: f64,
}

/// A pruned expression and its certification report.
#[derive(Clone, Debug)]
pub struct SagResult {
    pub expr: ExprId,
    pub report: SagReport,
}

/// One additive monomial of a coefficient `a_k(p)` / `b_k(p)`.
#[derive(Clone, Copy, Debug)]
struct TermDesc {
    side: u8,
    k: usize,
    expr: ExprId,
}

fn default_grid() -> Vec<f64> {
    const N: usize = 256;
    (0..N)
        .map(|i| 10f64.powf(6.0 * i as f64 / (N - 1) as f64))
        .collect()
}

fn map_poly_error(e: zym_poly::PolyError) -> CircuitError {
    match e {
        zym_poly::PolyError::ExponentTooLarge => CircuitError::CapacityExceeded,
        _ => CircuitError::Unsupported(
            "SAG needs a rational expression that is polynomial in the frequency symbol".into(),
        ),
    }
}

fn has_parallel(arena: &Arena, expr: ExprId) -> bool {
    arena.meta(expr).feat_mask & FeatFlags::HAS_PARALLEL != 0
}

fn expand_parallel_if_needed(arena: &Arena, expr: ExprId) -> ExprId {
    if has_parallel(arena, expr) {
        zym_rules::expand_parallel(arena, expr)
    } else {
        expr
    }
}

/// Unique DAG node count with a hard cap.
pub(crate) fn count_ops(arena: &Arena, root: ExprId) -> Result<usize, CircuitError> {
    let mut seen: HashMap<ExprId, ()> = HashMap::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if seen.insert(id, ()).is_some() {
            continue;
        }
        if seen.len() > MAX_DAG_OPS {
            return Err(CircuitError::CapacityExceeded);
        }
        if !arena.node(id).is_leaf() {
            stack.extend(arena.children_of(id).iter().copied());
        }
    }
    Ok(seen.len())
}

/// Conservative `(numerator, denominator)` additive-term estimate used to
/// reject pathological powers before they run.
///
/// Unlike a plain polynomial term count this keeps the numerator and
/// denominator sides separate, so `N * D^-1` costs `N + D` terms (not
/// `N * D`) while a genuine product of sums still multiplies.
pub(crate) fn estimate_expanded_terms(arena: &Arena, root: ExprId, budget: u64) -> u64 {
    let cap = budget.saturating_add(1);
    let mut memo: HashMap<ExprId, (u64, u64)> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            for &c in arena.children_of(id) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let estimate = match arena.op(id) {
            Op::Zero | Op::Int | Op::Rat | Op::Sym | Op::Fun | Op::Ext => (1u64, 1u64),
            Op::Add => {
                let children = arena.children_of(id);
                let n = children.len();
                let mut dens = Vec::with_capacity(n);
                let mut den = 1u64;
                for &c in children {
                    let d = memo.get(&c).copied().unwrap_or((1, 1)).1;
                    dens.push(d);
                    den = den.saturating_mul(d);
                }
                let mut num = 0u64;
                if den >= cap {
                    (cap, cap)
                } else if den == 1 {
                    for &c in children {
                        num = num.saturating_add(memo.get(&c).copied().unwrap_or((1, 1)).0);
                        if num >= cap {
                            break;
                        }
                    }
                    (num.min(cap), den)
                } else {
                    // Prefix/suffix products keep the common-denominator
                    // estimate linear even for very wide sums.
                    let mut suffix = vec![1u64; n + 1];
                    for i in (0..n).rev() {
                        suffix[i] = suffix[i + 1].saturating_mul(dens[i]);
                    }
                    let mut prefix = 1u64;
                    for (i, &c) in children.iter().enumerate() {
                        let own = memo.get(&c).copied().unwrap_or((1, 1)).0;
                        let term = own.saturating_mul(prefix).saturating_mul(suffix[i + 1]);
                        num = num.saturating_add(term);
                        if num >= cap {
                            break;
                        }
                        prefix = prefix.saturating_mul(dens[i]);
                    }
                    (num.min(cap), den.min(cap))
                }
            }
            Op::Mul => {
                let mut num = 1u64;
                let mut den = 1u64;
                for &c in arena.children_of(id) {
                    let (cn, cd) = memo.get(&c).copied().unwrap_or((1, 1));
                    num = num.saturating_mul(cn);
                    den = den.saturating_mul(cd);
                    if num >= cap || den >= cap {
                        break;
                    }
                }
                (num.min(cap), den.min(cap))
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                let (bn, bd) = memo.get(&ch[0]).copied().unwrap_or((1, 1));
                let exp = if ch.len() == 2 {
                    arena.coeff_of(ch[1]).and_then(|c| {
                        let kind = if ch[1].is_scratch() {
                            RegionKind::Scratch
                        } else {
                            RegionKind::Base
                        };
                        arena.coeff_to_i64(kind, c)
                    })
                } else {
                    None
                };
                match exp {
                    Some(0) => (1, 1),
                    Some(1) => (bn, bd),
                    Some(n) if n > 1 => {
                        let n = n as u64;
                        let num = if bn <= 1 {
                            1
                        } else {
                            // C(n + bn - 1, bn - 1), saturating.
                            let mut out = 1u64;
                            for j in 0..(bn - 1).min(63) {
                                out = out.saturating_mul(n + j).saturating_div(j + 1);
                                if out >= cap {
                                    break;
                                }
                            }
                            out
                        };
                        let mut den = 1u64;
                        for _ in 0..n.min(32) {
                            den = den.saturating_mul(bd);
                            if den >= cap {
                                break;
                            }
                        }
                        (num.min(cap), den.min(cap))
                    }
                    Some(n) if n < 0 => {
                        // Reciprocal: numerator and denominator swap. For
                        // `-m` the `m`-th powers bound both sides.
                        let m = n.unsigned_abs().min(32);
                        let mut num = 1u64;
                        let mut den = 1u64;
                        for _ in 0..m {
                            num = num.saturating_mul(bd);
                            den = den.saturating_mul(bn);
                            if num >= cap || den >= cap {
                                break;
                            }
                        }
                        (num.min(cap), den.min(cap))
                    }
                    _ => (bd, bn),
                }
            }
        };
        memo.insert(id, estimate);
    }
    let (num, den) = memo.get(&root).copied().unwrap_or((cap, cap));
    num.saturating_add(den).min(cap)
}

/// Evaluates one additive monomial at a parameter point.
fn eval_term(
    arena: &Arena,
    root: ExprId,
    point: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
) -> Result<f64, CircuitError> {
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            for &c in arena.children_of(id) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let value = match arena.op(id) {
            Op::Zero => 0.0,
            Op::Int | Op::Rat => {
                let coeff = arena.coeff_of(id).expect("constant node");
                zym_jit::coeff_to_f64(arena, coeff)
            }
            Op::Sym => {
                let sym = SymbolId(arena.node(id).payload);
                *point.get(&sym).ok_or_else(|| {
                    CircuitError::Unsupported(format!(
                        "SAG needs a nominal value for parameter '{}'",
                        arena.symbols.name(sym)
                    ))
                })?
            }
            Op::Add => {
                let mut acc = 0.0f64;
                for &c in arena.children_of(id) {
                    acc += memo.get(&c).copied().unwrap_or(0.0);
                }
                acc
            }
            Op::Mul => {
                let mut acc = 1.0f64;
                for &c in arena.children_of(id) {
                    acc *= memo.get(&c).copied().unwrap_or(1.0);
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                let base = memo.get(&ch[0]).copied().unwrap_or(1.0);
                let exp = memo.get(&ch[1]).copied().unwrap_or(0.0);
                if !exp.is_finite() || exp.fract() != 0.0 || exp.abs() > 1024.0 {
                    return Err(CircuitError::Unsupported(
                        "SAG term contains a non-integer power".into(),
                    ));
                }
                base.powi(exp as i32)
            }
            _ => {
                return Err(CircuitError::Unsupported(
                    "SAG term contains a non-polynomial atom".into(),
                ))
            }
        };
        memo.insert(id, value);
    }
    Ok(*memo.get(&root).unwrap_or(&0.0))
}

fn collect_terms(
    arena: &Arena,
    coeffs: &[ExprId],
    side: u8,
    out: &mut Vec<TermDesc>,
) -> Result<(), CircuitError> {
    for (k, &coeff) in coeffs.iter().enumerate() {
        if coeff == ExprId::ZERO {
            continue;
        }
        if arena.op(coeff) == Op::Add {
            for &term in arena.children_of(coeff) {
                if term == ExprId::ZERO {
                    continue;
                }
                out.push(TermDesc {
                    side,
                    k,
                    expr: term,
                });
                if out.len() > MAX_TERMS {
                    return Err(CircuitError::CapacityExceeded);
                }
            }
        } else {
            out.push(TermDesc {
                side,
                k,
                expr: coeff,
            });
            if out.len() > MAX_TERMS {
                return Err(CircuitError::CapacityExceeded);
            }
        }
    }
    Ok(())
}

/// Evaluates the real-coefficient polynomial `sum_k c[k] (jw)^k` on `grid`.
fn eval_coeff_poly(
    coeffs: &[f64],
    base: usize,
    n_powers: usize,
    grid: &[f64],
    out_re: &mut [f64],
    out_im: &mut [f64],
) {
    for j in 0..grid.len() {
        out_re[j] = coeffs[base + n_powers - 1];
        out_im[j] = 0.0;
    }
    for k in (0..n_powers - 1).rev() {
        let a = coeffs[base + k];
        for j in 0..grid.len() {
            let w = grid[j];
            let re = a - out_im[j] * w;
            out_im[j] = out_re[j] * w;
            out_re[j] = re;
        }
    }
}

/// Allocation-free candidate evaluator over flat coefficient sums.
struct DropChecker<'a> {
    grid: &'a [f64],
    n_corners: usize,
    n_powers: usize,
    dmax: usize,
    ref_h_re: &'a [f64],
    ref_h_im: &'a [f64],
    ref_abs2: &'a [f64],
    ref_valid: &'a [bool],
    phase_ok: &'a [bool],
    hi2: f64,
    lo2: f64,
    tan_phase: f64,
    n_re: Vec<f64>,
    n_im: Vec<f64>,
    d_re: Vec<f64>,
    d_im: Vec<f64>,
    /// Number of `ok` calls (drop trials).
    trials: usize,
}

impl<'a> DropChecker<'a> {
    fn new(
        grid: &'a [f64],
        n_corners: usize,
        n_powers: usize,
        n_deg: usize,
        d_deg: usize,
        refs: (&'a [f64], &'a [f64], &'a [f64], &'a [bool], &'a [bool]),
        max_mag_err_db: f64,
        max_phase_err_deg: f64,
    ) -> Self {
        let m = grid.len();
        let hi = 10f64.powf(max_mag_err_db / 20.0);
        // `tan` flips sign past 90 degrees; a tolerance at/above 90 degrees
        // cannot be expressed by the dot/cross test, so treat it as unbounded
        // (a wrapped phase difference never exceeds 180 degrees).
        let tan_phase = if max_phase_err_deg >= 90.0 {
            f64::INFINITY
        } else {
            (max_phase_err_deg * std::f64::consts::PI / 180.0).tan()
        };
        Self {
            grid,
            n_corners,
            n_powers,
            dmax: n_deg.max(d_deg),
            ref_h_re: refs.0,
            ref_h_im: refs.1,
            ref_abs2: refs.2,
            ref_valid: refs.3,
            phase_ok: refs.4,
            hi2: hi * hi,
            lo2: 1.0 / (hi * hi),
            tan_phase,
            n_re: vec![0.0; m],
            n_im: vec![0.0; m],
            d_re: vec![0.0; m],
            d_im: vec![0.0; m],
            trials: 0,
        }
    }

    /// Tests candidate coefficient sums against every corner and frequency.
    fn ok(&mut self, coeffs: &[f64]) -> bool {
        self.trials += 1;
        let m = self.grid.len();
        for c in 0..self.n_corners {
            let base = (c * 2) * self.n_powers;
            let dbase = base + self.n_powers;
            for j in 0..m {
                self.n_re[j] = coeffs[base + self.dmax];
                self.n_im[j] = 0.0;
                self.d_re[j] = coeffs[dbase + self.dmax];
                self.d_im[j] = 0.0;
            }
            for k in (0..self.dmax).rev() {
                let an = coeffs[base + k];
                let ad = coeffs[dbase + k];
                for j in 0..m {
                    let w = self.grid[j];
                    let nr = an - self.n_im[j] * w;
                    self.n_im[j] = self.n_re[j] * w;
                    self.n_re[j] = nr;
                    let dr = ad - self.d_im[j] * w;
                    self.d_im[j] = self.d_re[j] * w;
                    self.d_re[j] = dr;
                }
            }
            for j in 0..m {
                let idx = c * m + j;
                if !self.ref_valid[idx] {
                    continue;
                }
                let rr = self.ref_h_re[idx];
                let ri = self.ref_h_im[idx];
                let dr = self.d_re[j];
                let di = self.d_im[j];
                let den2 = dr * dr + di * di;
                if !(den2 > 0.0) || !den2.is_finite() {
                    return false;
                }
                let nr = self.n_re[j];
                let ni = self.n_im[j];
                let hr = (nr * dr + ni * di) / den2;
                let hi = (ni * dr - nr * di) / den2;
                if !hr.is_finite() || !hi.is_finite() {
                    return false;
                }
                let s2 = hr * hr + hi * hi;
                let r2 = self.ref_abs2[idx];
                if s2 > self.hi2 * r2 || s2 < self.lo2 * r2 {
                    return false;
                }
                if self.phase_ok[idx] {
                    let dot = hr * rr + hi * ri;
                    let cross = hi * rr - hr * ri;
                    if dot <= 0.0 || cross.abs() > self.tan_phase * dot {
                        return false;
                    }
                }
            }
        }
        true
    }
}

fn subtract_term(
    coeffs: &mut [f64],
    n_corners: usize,
    n_powers: usize,
    term_val: &[f64],
    n_terms: usize,
    index: usize,
    term: &TermDesc,
) {
    let slot = (term.side as usize) * n_powers + term.k;
    for c in 0..n_corners {
        coeffs[c * 2 * n_powers + slot] -= term_val[c * n_terms + index];
    }
}

/// Rebuilds one side (`N` or `D`) from its surviving monomials.
fn rebuild_side(
    arena: &Arena,
    terms: &[TermDesc],
    dropped: &[bool],
    side: u8,
    n_powers: usize,
    freq_node: ExprId,
) -> ExprId {
    let mut powers: Vec<ExprId> = Vec::with_capacity(n_powers);
    powers.push(ExprId::ONE);
    for k in 1..n_powers {
        let p = if k == 1 {
            freq_node
        } else {
            let e = arena.int(RegionKind::Base, k as i64);
            arena.pow(RegionKind::Base, freq_node, e)
        };
        powers.push(p);
    }
    let mut poly_terms: Vec<ExprId> = Vec::new();
    for k in 0..n_powers {
        let mut coeff_terms: Vec<ExprId> = Vec::new();
        for (i, term) in terms.iter().enumerate() {
            if !dropped[i] && term.side == side && term.k == k {
                coeff_terms.push(term.expr);
            }
        }
        if coeff_terms.is_empty() {
            continue;
        }
        let coeff = arena.add(RegionKind::Base, &coeff_terms);
        if k == 0 {
            poly_terms.push(coeff);
        } else {
            poly_terms.push(arena.mul(RegionKind::Base, &[coeff, powers[k]]));
        }
    }
    arena.add(RegionKind::Base, &poly_terms)
}

fn cmul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn cinv(a: [f64; 2]) -> [f64; 2] {
    let d = a[0] * a[0] + a[1] * a[1];
    [a[0] / d, -a[1] / d]
}

fn cpowi(base: [f64; 2], exp: i64) -> [f64; 2] {
    if exp == 0 {
        return [1.0, 0.0];
    }
    let n = exp.unsigned_abs().min(4096);
    let mut result = [1.0, 0.0];
    let mut b = base;
    let mut k = n;
    while k > 0 {
        if k & 1 == 1 {
            result = cmul(result, b);
        }
        b = cmul(b, b);
        k >>= 1;
    }
    if exp < 0 {
        cinv(result)
    } else {
        result
    }
}

/// Direct complex DAG evaluation used only when the Micro-JIT cannot lower an
/// expression (e.g. an opaque atom).
fn eval_complex_expr(
    arena: &Arena,
    root: ExprId,
    freq: SymbolId,
    point: &HashMap<SymbolId, f64>,
    omega: f64,
) -> Result<[f64; 2], CircuitError> {
    let mut memo: HashMap<ExprId, [f64; 2]> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = vec![(root, false)];
    while let Some((id, ready)) = stack.pop() {
        if memo.contains_key(&id) {
            continue;
        }
        if !ready {
            stack.push((id, true));
            for &c in arena.children_of(id) {
                if !memo.contains_key(&c) {
                    stack.push((c, false));
                }
            }
            continue;
        }
        let value = match arena.op(id) {
            Op::Zero => [0.0, 0.0],
            Op::Int | Op::Rat => {
                let c = arena.coeff_of(id).expect("constant node");
                [zym_jit::coeff_to_f64(arena, c), 0.0]
            }
            Op::Sym => {
                let sym = SymbolId(arena.node(id).payload);
                if sym == freq {
                    [0.0, omega]
                } else {
                    [
                        *point.get(&sym).ok_or_else(|| {
                            CircuitError::Unsupported(format!(
                                "SAG needs a nominal value for parameter '{}'",
                                arena.symbols.name(sym)
                            ))
                        })?,
                        0.0,
                    ]
                }
            }
            Op::Add => {
                let mut acc = [0.0, 0.0];
                for &c in arena.children_of(id) {
                    if let Some(v) = memo.get(&c) {
                        acc[0] += v[0];
                        acc[1] += v[1];
                    }
                }
                acc
            }
            Op::Mul => {
                let mut acc = [1.0, 0.0];
                for &c in arena.children_of(id) {
                    if let Some(v) = memo.get(&c) {
                        acc = cmul(acc, *v);
                    }
                }
                acc
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                let base = memo.get(&ch[0]).copied().unwrap_or([1.0, 0.0]);
                let e = memo.get(&ch[1]).copied().unwrap_or([0.0, 0.0]);
                if e[1].abs() > 1e-12 || !e[0].is_finite() || e[0].fract() != 0.0 {
                    return Err(CircuitError::Unsupported(
                        "SAG certification hit a non-integer power".into(),
                    ));
                }
                cpowi(base, e[0] as i64)
            }
            _ => {
                return Err(CircuitError::Unsupported(
                    "SAG certification hit a non-polynomial atom".into(),
                ))
            }
        };
        memo.insert(id, value);
    }
    Ok(*memo.get(&root).unwrap_or(&[0.0, 0.0]))
}

#[derive(Clone, Copy, Debug, Default)]
struct Certification {
    max_mag_err_db: f64,
    max_phase_err_deg: f64,
    worst_omega: f64,
}

fn point_error(o: [f64; 2], s: [f64; 2]) -> (f64, f64) {
    let mo = o[0].hypot(o[1]).max(MAG_FLOOR);
    let ms = s[0].hypot(s[1]).max(MAG_FLOOR);
    let db = 20.0 * (ms.log10() - mo.log10());
    let db = if db.is_finite() {
        db.abs()
    } else {
        f64::INFINITY
    };
    let deg = (o[0] * s[1] - o[1] * s[0])
        .atan2(o[0] * s[0] + o[1] * s[1])
        .abs()
        .to_degrees();
    let deg = if deg.is_finite() { deg } else { 180.0 };
    (db, deg)
}

fn accumulate_errors(
    grid: &[f64],
    phase_floor_rel: f64,
    orig_re: &[f64],
    orig_im: &[f64],
    simp_re: &[f64],
    simp_im: &[f64],
    cert: &mut Certification,
) {
    let mut max_ref = 0.0f64;
    for j in 0..grid.len() {
        max_ref = max_ref.max(orig_re[j].hypot(orig_im[j]));
    }
    let floor2 = (phase_floor_rel * max_ref).powi(2);
    for j in 0..grid.len() {
        let db_raw = {
            let mo = orig_re[j].hypot(orig_im[j]).max(MAG_FLOOR);
            let ms = simp_re[j].hypot(simp_im[j]).max(MAG_FLOOR);
            20.0 * (ms.log10() - mo.log10())
        };
        let db = if db_raw.is_finite() {
            db_raw.abs()
        } else {
            f64::INFINITY
        };
        if db > cert.max_mag_err_db {
            cert.max_mag_err_db = db;
            cert.worst_omega = grid[j];
        }
        let ref2 = orig_re[j] * orig_re[j] + orig_im[j] * orig_im[j];
        if ref2 >= floor2 {
            let (_db, deg) = point_error([orig_re[j], orig_im[j]], [simp_re[j], simp_im[j]]);
            if deg > cert.max_phase_err_deg {
                cert.max_phase_err_deg = deg;
            }
        }
    }
}

fn certify_jit(
    arena: &Arena,
    original: ExprId,
    candidate: ExprId,
    freq: SymbolId,
    params: &[SymbolId],
    corners: &[Vec<f64>],
    grid: &[f64],
    phase_floor_rel: f64,
) -> Result<Certification, CircuitError> {
    let program = zym_jit::compile_multi(arena, &[original, candidate], &[freq], params)?;
    let m = grid.len();
    // `s = j*omega`: the grid is the imaginary plane, the real plane is zero.
    let omega_im = grid.to_vec();
    let zero_re = vec![0.0f64; m];
    let mut orig_re = vec![0.0f64; m];
    let mut orig_im = vec![0.0f64; m];
    let mut simp_re = vec![0.0f64; m];
    let mut simp_im = vec![0.0f64; m];
    let mut cert = Certification::default();
    cert.worst_omega = grid.first().copied().unwrap_or(0.0);
    for corner in corners {
        let zero_ref: &[f64] = &zero_re;
        let omega_ref: &[f64] = &omega_im;
        {
            let mut outs_re: [&mut [f64]; 2] = [&mut orig_re, &mut simp_re];
            let mut outs_im: [&mut [f64]; 2] = [&mut orig_im, &mut simp_im];
            program.eval_multi_complex_soa_real_params_into(
                &[zero_ref],
                &[omega_ref],
                corner,
                &mut outs_re,
                &mut outs_im,
            )?;
        }
        accumulate_errors(
            grid,
            phase_floor_rel,
            &orig_re,
            &orig_im,
            &simp_re,
            &simp_im,
            &mut cert,
        );
    }
    Ok(cert)
}

fn certify_direct(
    arena: &Arena,
    original: ExprId,
    candidate: ExprId,
    freq: SymbolId,
    params: &[SymbolId],
    corners: &[Vec<f64>],
    grid: &[f64],
    phase_floor_rel: f64,
) -> Result<Certification, CircuitError> {
    let mut orig_re = vec![0.0f64; grid.len()];
    let mut orig_im = vec![0.0f64; grid.len()];
    let mut simp_re = vec![0.0f64; grid.len()];
    let mut simp_im = vec![0.0f64; grid.len()];
    let mut cert = Certification::default();
    cert.worst_omega = grid.first().copied().unwrap_or(0.0);
    for corner in corners {
        let mut point = HashMap::with_capacity(params.len());
        for (i, &sym) in params.iter().enumerate() {
            point.insert(sym, corner[i]);
        }
        for (j, &w) in grid.iter().enumerate() {
            let o = eval_complex_expr(arena, original, freq, &point, w)?;
            let s = eval_complex_expr(arena, candidate, freq, &point, w)?;
            orig_re[j] = o[0];
            orig_im[j] = o[1];
            simp_re[j] = s[0];
            simp_im[j] = s[1];
        }
        accumulate_errors(
            grid,
            phase_floor_rel,
            &orig_re,
            &orig_im,
            &simp_re,
            &simp_im,
            &mut cert,
        );
    }
    Ok(cert)
}

fn certify(
    arena: &Arena,
    original: ExprId,
    candidate: ExprId,
    freq: SymbolId,
    params: &[SymbolId],
    corners: &[Vec<f64>],
    grid: &[f64],
    phase_floor_rel: f64,
) -> Result<Certification, CircuitError> {
    match certify_jit(
        arena,
        original,
        candidate,
        freq,
        params,
        corners,
        grid,
        phase_floor_rel,
    ) {
        Ok(cert) => Ok(cert),
        // The Micro-JIT is the certification oracle whenever it can lower the
        // expression; opaque atoms fall back to the direct complex evaluator.
        Err(CircuitError::Jit(_)) => certify_direct(
            arena,
            original,
            candidate,
            freq,
            params,
            corners,
            grid,
            phase_floor_rel,
        ),
        Err(e) => Err(e),
    }
}

/// Prunes the additive terms of `H(s, p)` while keeping the certified Bode
/// response within `cfg.max_mag_err_db` / `cfg.max_phase_err_deg` on every
/// grid frequency and every corner.
///
/// `params[i]` is the symbol whose nominal value is `nominal[i]`; every free
/// symbol of `expr` except `freq` must appear in `params`.
pub fn sag_simplify(
    arena: &Arena,
    expr: ExprId,
    freq: SymbolId,
    params: &[SymbolId],
    nominal: &[f64],
    cfg: &SagConfig,
) -> Result<SagResult, CircuitError> {
    if params.len() != nominal.len() {
        return Err(CircuitError::Shape(
            "SAG needs one nominal value per parameter".into(),
        ));
    }
    if params.contains(&freq) {
        return Err(CircuitError::Shape(
            "the frequency symbol cannot also be a SAG parameter".into(),
        ));
    }
    if !cfg.max_mag_err_db.is_finite() || cfg.max_mag_err_db < 0.0 {
        return Err(CircuitError::Shape(
            "max_mag_err_db must be finite and >= 0".into(),
        ));
    }
    if !cfg.max_phase_err_deg.is_finite() || cfg.max_phase_err_deg < 0.0 {
        return Err(CircuitError::Shape(
            "max_phase_err_deg must be finite and >= 0".into(),
        ));
    }
    if !cfg.phase_mag_floor_rel.is_finite() || cfg.phase_mag_floor_rel < 0.0 {
        return Err(CircuitError::Shape(
            "phase_mag_floor_rel must be finite and >= 0".into(),
        ));
    }
    let mut point: HashMap<SymbolId, f64> = HashMap::with_capacity(params.len());
    for (i, &sym) in params.iter().enumerate() {
        if !nominal[i].is_finite() {
            return Err(CircuitError::Shape(format!(
                "nominal value for '{}' is not finite",
                arena.symbols.name(sym)
            )));
        }
        if point.insert(sym, nominal[i]).is_some() {
            return Err(CircuitError::Shape(
                "SAG parameter list contains a duplicate symbol".into(),
            ));
        }
    }
    let symbols = zym_rules::collect_symbols(arena, &[expr]);
    for &sym in &symbols {
        if sym != freq && !point.contains_key(&sym) {
            return Err(CircuitError::Unsupported(format!(
                "SAG needs a nominal value for parameter '{}'",
                arena.symbols.name(sym)
            )));
        }
    }

    let mut corners: Vec<Vec<f64>> = Vec::with_capacity(1 + cfg.extra_corners.len());
    corners.push(nominal.to_vec());
    for corner in &cfg.extra_corners {
        if corner.len() != params.len() {
            return Err(CircuitError::Shape(
                "each SAG corner needs one value per parameter".into(),
            ));
        }
        if corner.iter().any(|v| !v.is_finite()) {
            return Err(CircuitError::Shape(
                "SAG corner values must be finite".into(),
            ));
        }
        corners.push(corner.clone());
    }
    let n_corners = corners.len();

    let mut grid: Vec<f64> = if cfg.omegas.is_empty() {
        default_grid()
    } else {
        cfg.omegas.clone()
    };
    if grid.len() > MAX_GRID_POINTS {
        return Err(CircuitError::CapacityExceeded);
    }
    if grid.iter().any(|w| !w.is_finite() || *w < 0.0) {
        return Err(CircuitError::Shape(
            "SAG omegas must be finite and non-negative".into(),
        ));
    }
    grid.sort_by(|a, b| a.partial_cmp(b).expect("finite grid"));
    grid.dedup();
    if grid.is_empty() {
        grid = default_grid();
    }
    if cfg.preserve_dc && grid.first() != Some(&0.0) {
        grid.insert(0, 0.0);
    }

    let original_ops = count_ops(arena, expr)?;
    let estimate = estimate_expanded_terms(arena, expr, MAX_TERMS as u64);
    if estimate >= MAX_TERMS as u64 {
        return Err(CircuitError::CapacityExceeded);
    }
    let input = expand_parallel_if_needed(arena, expr);
    let (num, den) = zym_rules::as_numer_denom_flat(arena, input);
    if den == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    if num == ExprId::ZERO {
        let simplified_ops = count_ops(arena, expr)?;
        return Ok(SagResult {
            expr,
            report: SagReport {
                original_terms: 0,
                kept_terms: 0,
                dropped_terms: 0,
                original_ops,
                simplified_ops,
                max_mag_err_db: 0.0,
                max_phase_err_deg: 0.0,
                worst_omega: grid.first().copied().unwrap_or(0.0),
                verified_corners: n_corners,
                drop_trials: 0,
                prune_us: 0.0,
            },
        });
    }

    let mut ncoef = zym_rules::poly_coeffs(arena, num, freq).map_err(map_poly_error)?;
    let mut dcoef = zym_rules::poly_coeffs(arena, den, freq).map_err(map_poly_error)?;
    ncoef.reverse();
    dcoef.reverse();
    if dcoef.is_empty() {
        return Err(CircuitError::Singular);
    }
    let n_deg = ncoef.len().saturating_sub(1);
    let d_deg = dcoef.len().saturating_sub(1);
    let n_powers = n_deg.max(d_deg) + 1;

    let mut terms: Vec<TermDesc> = Vec::new();
    collect_terms(arena, &ncoef, 0, &mut terms)?;
    collect_terms(arena, &dcoef, 1, &mut terms)?;
    let n_terms = terms.len();
    if n_terms == 0 {
        return Err(CircuitError::Singular);
    }
    let n_den_terms = terms.iter().filter(|t| t.side == 1).count();
    if n_den_terms == 0 {
        return Err(CircuitError::Singular);
    }

    // ------------------------------------------------------------------
    // Stage 2: one scalar evaluation pass per corner.
    // ------------------------------------------------------------------
    let m = grid.len();
    let mut term_val = vec![0.0f64; n_terms * n_corners];
    for (c, values) in corners.iter().enumerate() {
        let mut point = HashMap::with_capacity(params.len());
        for (i, &sym) in params.iter().enumerate() {
            point.insert(sym, values[i]);
        }
        let mut memo: HashMap<ExprId, f64> = HashMap::new();
        for (t, term) in terms.iter().enumerate() {
            term_val[c * n_terms + t] = eval_term(arena, term.expr, &point, &mut memo)?;
        }
    }
    let mut coeff_sum = vec![0.0f64; n_corners * 2 * n_powers];
    for (t, term) in terms.iter().enumerate() {
        let slot = (term.side as usize) * n_powers + term.k;
        for c in 0..n_corners {
            coeff_sum[c * 2 * n_powers + slot] += term_val[c * n_terms + t];
        }
    }

    // Precompute omega^k once for scoring.
    let mut wpow = vec![0.0f64; n_powers * m];
    for k in 0..n_powers {
        for j in 0..m {
            wpow[k * m + j] = if k == 0 { 1.0 } else { grid[j].powi(k as i32) };
        }
    }

    // Reference N(jw), D(jw), H(jw) tables.
    let mut ref_n_re = vec![0.0f64; n_corners * m];
    let mut ref_n_im = vec![0.0f64; n_corners * m];
    let mut ref_d_re = vec![0.0f64; n_corners * m];
    let mut ref_d_im = vec![0.0f64; n_corners * m];
    let mut ref_h_re = vec![0.0f64; n_corners * m];
    let mut ref_h_im = vec![0.0f64; n_corners * m];
    let mut ref_abs2 = vec![0.0f64; n_corners * m];
    let mut ref_valid = vec![false; n_corners * m];
    let mut phase_ok = vec![false; n_corners * m];
    let mut max_abs2 = vec![0.0f64; n_corners];
    for c in 0..n_corners {
        let range = c * m..(c + 1) * m;
        eval_coeff_poly(
            &coeff_sum,
            (c * 2) * n_powers,
            n_powers,
            &grid,
            &mut ref_n_re[range.clone()],
            &mut ref_n_im[range.clone()],
        );
        eval_coeff_poly(
            &coeff_sum,
            (c * 2 + 1) * n_powers,
            n_powers,
            &grid,
            &mut ref_d_re[range.clone()],
            &mut ref_d_im[range.clone()],
        );
        for j in 0..m {
            let idx = c * m + j;
            let dr = ref_d_re[idx];
            let di = ref_d_im[idx];
            let den2 = dr * dr + di * di;
            if den2 > 0.0 && den2.is_finite() {
                let nr = ref_n_re[idx];
                let ni = ref_n_im[idx];
                let hr = (nr * dr + ni * di) / den2;
                let hi = (ni * dr - nr * di) / den2;
                if hr.is_finite() && hi.is_finite() {
                    let a2 = hr * hr + hi * hi;
                    ref_h_re[idx] = hr;
                    ref_h_im[idx] = hi;
                    ref_abs2[idx] = a2;
                    ref_valid[idx] = true;
                    max_abs2[c] = max_abs2[c].max(a2);
                }
            }
        }
    }
    let mut ref_n_abs = vec![0.0f64; n_corners * m];
    let mut ref_d_abs = vec![0.0f64; n_corners * m];
    for idx in 0..n_corners * m {
        ref_n_abs[idx] = ref_n_re[idx].hypot(ref_n_im[idx]);
        ref_d_abs[idx] = ref_d_re[idx].hypot(ref_d_im[idx]);
    }
    for c in 0..n_corners {
        let floor2 = (cfg.phase_mag_floor_rel * max_abs2[c].sqrt()).powi(2);
        for j in 0..m {
            let idx = c * m + j;
            phase_ok[idx] = ref_valid[idx] && ref_abs2[idx] >= floor2;
        }
    }

    // ------------------------------------------------------------------
    // Stage 3: ranking + incremental coefficient pruning.
    // ------------------------------------------------------------------
    #[cfg(not(target_arch = "wasm32"))]
    let prune_start = std::time::Instant::now();
    let mut score = vec![0.0f64; n_terms];
    for (t, term) in terms.iter().enumerate() {
        let mut s = 0.0f64;
        for c in 0..n_corners {
            let tv = term_val[c * n_terms + t].abs();
            if tv == 0.0 {
                continue;
            }
            for j in 0..m {
                let idx = c * m + j;
                if !ref_valid[idx] {
                    continue;
                }
                let p = if term.side == 0 {
                    ref_n_abs[idx]
                } else {
                    ref_d_abs[idx]
                };
                if p <= 0.0 {
                    s = f64::INFINITY;
                    break;
                }
                let w = wpow[term.k * m + j];
                let contribution = tv * w / p.max(MAG_FLOOR);
                if contribution > s {
                    s = contribution;
                }
            }
        }
        score[t] = s;
    }
    let mut order: Vec<usize> = (0..n_terms).collect();
    order.sort_by(|&a, &b| {
        score[a]
            .partial_cmp(&score[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut checker = DropChecker::new(
        &grid,
        n_corners,
        n_powers,
        n_deg,
        d_deg,
        (&ref_h_re, &ref_h_im, &ref_abs2, &ref_valid, &phase_ok),
        cfg.max_mag_err_db,
        cfg.max_phase_err_deg,
    );
    let mut candidate = vec![0.0f64; coeff_sum.len()];
    let mut current = coeff_sum.clone();
    let mut dropped = vec![false; n_terms];

    // Phase A: binary-search the longest droppable low-rank prefix.
    let mut lo = 0usize;
    let mut hi = n_terms;
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        candidate.copy_from_slice(&current);
        for &index in &order[..mid] {
            subtract_term(
                &mut candidate,
                n_corners,
                n_powers,
                &term_val,
                n_terms,
                index,
                &terms[index],
            );
        }
        if checker.ok(&candidate) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let mut den_left = n_den_terms;
    if lo > 0 {
        candidate.copy_from_slice(&current);
        for &index in &order[..lo] {
            subtract_term(
                &mut candidate,
                n_corners,
                n_powers,
                &term_val,
                n_terms,
                index,
                &terms[index],
            );
            dropped[index] = true;
            if terms[index].side == 1 {
                den_left -= 1;
            }
        }
        current.copy_from_slice(&candidate);
    }

    // Phase B: one greedy sweep over the remaining low/medium ranks.
    for &index in &order[lo..] {
        if dropped[index] {
            continue;
        }
        if n_terms > 32 && score[index] > EARLY_REJECT_SCORE {
            continue;
        }
        if terms[index].side == 1 && den_left <= 1 {
            continue;
        }
        candidate.copy_from_slice(&current);
        subtract_term(
            &mut candidate,
            n_corners,
            n_powers,
            &term_val,
            n_terms,
            index,
            &terms[index],
        );
        if checker.ok(&candidate) {
            current.copy_from_slice(&candidate);
            dropped[index] = true;
            if terms[index].side == 1 {
                den_left -= 1;
            }
        }
    }
    let kept_terms = n_terms - dropped.iter().filter(|d| **d).count();
    let drop_trials = checker.trials;
    #[cfg(not(target_arch = "wasm32"))]
    let prune_us = prune_start.elapsed().as_secs_f64() * 1e6;
    #[cfg(target_arch = "wasm32")]
    let prune_us = 0.0;

    // ------------------------------------------------------------------
    // Stage 4: rebuild once, normalize, fold, certify.
    // ------------------------------------------------------------------
    let freq_node = arena.intern_sym(RegionKind::Base, freq);
    let raw_num = rebuild_side(arena, &terms, &dropped, 0, n_powers, freq_node);
    let raw_den = rebuild_side(arena, &terms, &dropped, 1, n_powers, freq_node);
    if raw_den == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    let raw = if raw_den == ExprId::ONE {
        raw_num
    } else {
        let inv = arena.pow(RegionKind::Base, raw_den, arena.int(RegionKind::Base, -1));
        arena.mul(RegionKind::Base, &[raw_num, inv])
    };
    let cancelled = if cfg.cancel_common {
        zym_rules::rat_normal(arena, raw)
    } else {
        raw
    };
    let folded = if cfg.fold_parallel {
        zym_rules::fold_parallel(arena, cancelled)
    } else {
        cancelled
    };

    let mut chosen: Option<(ExprId, Certification, usize)> = None;
    let mut tried: Vec<ExprId> = Vec::new();
    for &cand in &[folded, cancelled, raw] {
        if tried.contains(&cand) {
            continue;
        }
        tried.push(cand);
        let eval_form = expand_parallel_if_needed(arena, cand);
        let cert = certify(
            arena,
            input,
            eval_form,
            freq,
            params,
            &corners,
            &grid,
            cfg.phase_mag_floor_rel,
        )?;
        if cert.max_mag_err_db <= cfg.max_mag_err_db + 1e-9
            && cert.max_phase_err_deg <= cfg.max_phase_err_deg + 1e-9
        {
            chosen = Some((cand, cert, kept_terms));
            break;
        }
    }
    let (expr_out, cert, kept) = match chosen {
        Some(value) => value,
        None => {
            // Everything above lost the independent certification: keep the
            // exact input rather than returning an uncertified simplification.
            let cert = certify(
                arena,
                input,
                input,
                freq,
                params,
                &corners,
                &grid,
                cfg.phase_mag_floor_rel,
            )?;
            (expr, cert, n_terms)
        }
    };
    let simplified_ops = count_ops(arena, expr_out)?;
    Ok(SagResult {
        expr: expr_out,
        report: SagReport {
            original_terms: n_terms,
            kept_terms: kept,
            dropped_terms: n_terms - kept,
            original_ops,
            simplified_ops,
            max_mag_err_db: cert.max_mag_err_db,
            max_phase_err_deg: cert.max_phase_err_deg,
            worst_omega: cert.worst_omega,
            verified_corners: n_corners,
            drop_trials,
            prune_us,
        },
    })
}
