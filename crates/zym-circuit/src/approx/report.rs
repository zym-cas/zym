//! Unified configuration, regime tags, sensitivity diagnostics, and certified
//! report types for Zym's Numerical-Guided Textbook Symbolic Approximation Engine.

use std::collections::HashMap;

use zym_core::{Arena, Coeff8, ExprId, ExtKind, FeatFlags, Op, RegionKind, SymbolId};
use zym_syntax::{format_latex_with_config, FormatConfig};

/// Symbolic abstraction level for extracted small-signal/device parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SymbolLevel {
    /// Default & all-region accurate: `gm_M1`, `ro_M1`, `Cgs_M1`, `g1..g3`, etc.
    SmallSignal,
    /// Optional physical parameter back-substitution (e.g., EKV weak/strong-inversion
    /// limits, BJT thermal voltage `V_T`), always re-certified against the full
    /// numerical Oracle.
    Physical,
}

impl SymbolLevel {
    /// Snake-case name used in Python bindings and diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Self::SmallSignal => "small_signal",
            Self::Physical => "physical",
        }
    }
}

/// Active physical operating regime identified by the numerical Oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActiveRegime {
    MosSummary {
        dominant_region: String,
        all_saturated: bool,
    },
    PowerCcm,
    PowerDcm,
    PowerBcm,
    OscHarmonicLc,
    OscHardSwitchingRing,
    RfWeakCubic,
    RfModerateCompression,
    RfStrongCompression,
    LoopStable {
        pm_deg_tenths: i32,
    },
    LoopMarginallyStable,
    LoopUnstable,
    LoopNoCrossover,
    ScCompleteSettling,
    ScIncompleteSettling,
    ScFiniteOpampGain,
}

impl ActiveRegime {
    /// Human-readable regime tag string.
    pub fn tag(&self) -> String {
        match self {
            Self::MosSummary {
                dominant_region,
                all_saturated,
            } => format!("mos:{dominant_region}:sat={all_saturated}"),
            Self::PowerCcm => "power_ccm".to_string(),
            Self::PowerDcm => "power_dcm".to_string(),
            Self::PowerBcm => "power_bcm".to_string(),
            Self::OscHarmonicLc => "osc_harmonic_lc".to_string(),
            Self::OscHardSwitchingRing => "osc_hard_switching_ring".to_string(),
            Self::RfWeakCubic => "rf_weak_cubic".to_string(),
            Self::RfModerateCompression => "rf_moderate_compression".to_string(),
            Self::RfStrongCompression => "rf_strong_compression".to_string(),
            Self::LoopStable { pm_deg_tenths } => {
                format!("loop_stable:pm={:.1}deg", *pm_deg_tenths as f64 / 10.0)
            }
            Self::LoopMarginallyStable => "loop_marginally_stable".to_string(),
            Self::LoopUnstable => "loop_unstable".to_string(),
            Self::LoopNoCrossover => "loop_no_crossover".to_string(),
            Self::ScCompleteSettling => "sc_complete_settling".to_string(),
            Self::ScIncompleteSettling => "sc_incomplete_settling".to_string(),
            Self::ScFiniteOpampGain => "sc_finite_opamp_gain".to_string(),
        }
    }
}

/// Pipeline stage at which a term or circuit element was pruned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DropStage {
    SbgTopology,
    GraphElim,
    SagTerm,
}

impl DropStage {
    pub fn name(self) -> &'static str {
        match self {
            Self::SbgTopology => "sbg_topology",
            Self::GraphElim => "graph_elim",
            Self::SagTerm => "sag_term",
        }
    }
}

/// One element or contributor's sensitivity/share ranking entry.
#[derive(Clone, Debug, PartialEq)]
pub struct SensitivityEntry {
    pub name: String,
    /// Normalized sensitivity `|S_p^y|` or fractional noise/variance/IM3 contribution.
    pub normalized_sensitivity: f64,
    pub kept: bool,
}

/// Record of one element, node, or additive monomial removed during pruning.
#[derive(Clone, Debug, PartialEq)]
pub struct DroppedTerm {
    pub description: String,
    pub stage: DropStage,
    pub estimated_impact: f64,
}

/// Configuration controlling error budgets, complexity caps, and symbolic style.
#[derive(Clone, Debug)]
pub struct ApproxConfig {
    /// Maximum allowed relative error (default `0.05` = 5%).
    pub max_rel_error: f64,
    /// Maximum allowed error in dB for Bode/PNOISE/IIP3 (default `Some(0.5)`).
    pub max_err_db: Option<f64>,
    /// Maximum allowed angular error in degrees for phase margin (default `Some(3.0)`).
    pub max_err_deg: Option<f64>,
    /// Fraction of the error budget reserved for Stage-2 SBG pruning (default `0.5`).
    pub sbg_error_fraction: f64,
    /// Hard circuit breaker on reduced node count before symbolic stamping (default `10`).
    pub max_reduced_nodes: usize,
    /// Hard term budget for generalized SAG pruning (default `512`).
    pub max_symbolic_terms: usize,
    /// Top-K cap for noise, mismatch, and nonlinearity contributors (default `6`).
    pub max_contributors: usize,
    /// Symbolic abstraction level (default `SymbolLevel::SmallSignal`).
    pub symbol_level: SymbolLevel,
    /// Rewrite `a*b/(a+b)` and reciprocal sums to `||` parallel form (default `true`).
    pub fold_parallel: bool,
}

impl Default for ApproxConfig {
    fn default() -> Self {
        Self {
            max_rel_error: 0.05,
            max_err_db: Some(0.5),
            max_err_deg: Some(3.0),
            sbg_error_fraction: 0.5,
            max_reduced_nodes: 10,
            max_symbolic_terms: 512,
            max_contributors: 6,
            symbol_level: SymbolLevel::SmallSignal,
            fold_parallel: true,
        }
    }
}

/// Certified symbolic approximation report for a single circuit metric/formula.
#[derive(Clone, Debug)]
pub struct ApproxReport {
    /// Interned in caller-supplied `out_arena` `BaseRegion`.
    pub formula: ExprId,
    pub latex: String,
    pub rel_error: f64,
    pub err_db: Option<f64>,
    pub err_deg: Option<f64>,
    pub oracle_value: f64,
    pub approx_value: f64,
    pub active_regime: ActiveRegime,
    /// Distance to CCM/DCM boundary, P1dB compression, or saturation edge.
    pub regime_margin: Option<f64>,
    /// True iff `rel_error <= max_rel_error` (and `err_db <= max_err_db` / `err_deg <= max_err_deg` when set) and regime is valid.
    pub certified: bool,
    /// Nominal numeric values for every symbol appearing in `formula`.
    pub symbol_bindings: Vec<(String, f64)>,
    pub sensitivity_ranking: Vec<SensitivityEntry>,
    pub dropped_terms: Vec<DroppedTerm>,
}

/// Process Pelgrom mismatch constants (`A_VT` in `V*m`, `A_beta` in `m`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PelgromParams {
    pub a_vt_n: f64,
    pub a_beta_n: f64,
    pub a_vt_p: f64,
    pub a_beta_p: f64,
}

impl Default for PelgromParams {
    fn default() -> Self {
        // Typical 180 nm CMOS values: 5 mV*um and 1 %*um in SI units.
        Self {
            a_vt_n: 5.0e-9,
            a_beta_n: 1.0e-8,
            a_vt_p: 5.0e-9,
            a_beta_p: 1.0e-8,
        }
    }
}

/// Input-power reference convention for `iip3_dbm` conversion.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RfDriveConvention {
    /// Direct ideal voltage source `V_peak` referenced to `r_ref`: `P_in = V_peak^2 / (2 * r_ref)`.
    DirectVoltage { r_ref: f64 },
    /// Series-matched source `V_s_peak` behind `r_s`: `P_avs = V_s_peak^2 / (8 * r_s)`.
    SeriesMatched { r_s: f64 },
}

impl Default for RfDriveConvention {
    fn default() -> Self {
        Self::DirectVoltage { r_ref: 50.0 }
    }
}

impl RfDriveConvention {
    /// Converts peak voltage amplitude (at the source) into available/reference power in dBm.
    pub fn peak_v_to_dbm(self, v_peak: f64) -> f64 {
        let p_w = match self {
            Self::DirectVoltage { r_ref } => (v_peak * v_peak) / (2.0 * r_ref.max(1e-30)),
            Self::SeriesMatched { r_s } => (v_peak * v_peak) / (8.0 * r_s.max(1e-30)),
        };
        10.0 * (p_w / 1.0e-3).max(1e-300).log10()
    }

    /// Inverse of [`Self::peak_v_to_dbm`]: converts power in dBm to source peak voltage.
    pub fn dbm_to_peak_v(self, dbm: f64) -> f64 {
        let p_w = 1.0e-3 * 10.0f64.powf(dbm / 10.0);
        match self {
            Self::DirectVoltage { r_ref } => (2.0 * r_ref.max(1e-30) * p_w).sqrt(),
            Self::SeriesMatched { r_s } => (8.0 * r_s.max(1e-30) * p_w).sqrt(),
        }
    }
}

/// Composite result for Template ① (Analog IC small-signal, poles/zeros, noise, mismatch).
#[derive(Clone, Debug)]
pub struct AnalogIcApproxResult {
    pub dc_gain: ApproxReport,
    pub transfer: ApproxReport,
    pub dominant_poles: Vec<ApproxReport>,
    pub dominant_zeros: Vec<ApproxReport>,
    pub inoise_psd: Option<ApproxReport>,
    pub offset_variance: Option<ApproxReport>,
}

/// Composite result for Template ② (Hard-switching power converter SSA, RHP zero & ripple).
#[derive(Clone, Debug)]
pub struct PowerSsaApproxResult {
    pub conversion_ratio: ApproxReport,
    pub control_to_output: Option<ApproxReport>,
    pub rhp_zero: Option<ApproxReport>,
    pub inductor_ripple: ApproxReport,
    pub output_ripple: ApproxReport,
    pub inductor_ripples: Vec<(String, ApproxReport)>,
    pub state_count: usize,
}

/// Composite result for Template ④ (Closed-loop Tian bidirectional loop stability, UGF, PM & GM).
#[derive(Clone, Debug)]
pub struct LoopStabilityApproxResult {
    pub loop_gain: ApproxReport,
    pub dc_loop_gain: ApproxReport,
    pub ugf_hz: Option<ApproxReport>,
    pub phase_margin_deg: Option<ApproxReport>,
    pub gain_margin_db: Option<ApproxReport>,
    pub dominant_poles: Vec<ApproxReport>,
    pub dominant_zeros: Vec<ApproxReport>,
    pub bidirectional_used: bool,
    pub reverse_ratio: f64,
}

/// Composite result for Template ⑤ (Switched-capacitor z-domain transfer & sampled kT/C noise).
#[derive(Clone, Debug)]
pub struct SwitchedCapApproxResult {
    pub transfer_z: ApproxReport,
    pub dc_gain: ApproxReport,
    pub eq_resistance: Option<ApproxReport>,
    pub ktc_noise_var: Option<ApproxReport>,
    pub settling_ratio: f64,
}

/// Composite result for Template ③A (Autonomous LC / Ring oscillator Leeson phase noise).
#[derive(Clone, Debug)]
pub struct OscLeesonApproxResult {
    pub phase_noise: ApproxReport,
    pub f0: ApproxReport,
    pub q_loaded: ApproxReport,
    pub excess_noise_factor: ApproxReport,
}

/// Composite result for Template ③B (Two-tone RF 3rd-order weak-nonlinearity IIP3).
#[derive(Clone, Debug)]
pub struct RfIip3ApproxResult {
    pub iip3_v: ApproxReport,
    pub iip3_dbm: ApproxReport,
    pub g1: f64,
    pub g2: f64,
    pub g3: f64,
    pub pass2_feedback_active: bool,
}

/// Shared promotion & formatting cache across multiple reports emitted from the same
/// `work_arena` into the same caller `out_arena` (`BaseRegion`).
pub(crate) struct PromoteCache {
    expr_memo: HashMap<ExprId, ExprId>,
    sym_memo: Vec<(SymbolId, SymbolId)>,
    comb_memo: SmallExprMemo,
    fold_memo: SmallExprMemo,
    vis_buf: Vec<ExprId>,
    syms_buf: Vec<SymbolId>,
    stack_buf: Vec<ExprId>,
    latex_buf: String,
}

impl PromoteCache {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            expr_memo: HashMap::with_capacity(64),
            sym_memo: Vec::with_capacity(32),
            comb_memo: SmallExprMemo::new(),
            fold_memo: SmallExprMemo::new(),
            vis_buf: Vec::with_capacity(32),
            syms_buf: Vec::with_capacity(16),
            stack_buf: Vec::with_capacity(32),
            latex_buf: String::with_capacity(128),
        }
    }

    fn copy_expr(&mut self, out_arena: &Arena, src: &Arena, id: ExprId) -> ExprId {
        if let Some(&hit) = self.expr_memo.get(&id) {
            return hit;
        }
        let node = src.node(id);
        let copy_coeff = |c: Coeff8| -> Option<Coeff8> {
            if !c.is_big() {
                Some(c)
            } else {
                None
            }
        };
        let out = match src.op(id) {
            Op::Zero => ExprId::ZERO,
            Op::Int | Op::Rat => match src.coeff_of(id).and_then(copy_coeff) {
                Some(c) => out_arena.intern_int(RegionKind::Base, c),
                None => out_arena
                    .copy_expr_from(src, id, RegionKind::Base)
                    .unwrap_or(ExprId::ZERO),
            },
            Op::Sym => {
                let s_src = SymbolId(node.payload);
                let s_dst =
                    if let Some(&(_, cached)) = self.sym_memo.iter().find(|&&(k, _)| k == s_src) {
                        cached
                    } else {
                        let data = src.symbols.get(s_src);
                        let interned = out_arena.symbols.intern_with_attrs(&data.name, data.attrs);
                        self.sym_memo.push((s_src, interned));
                        interned
                    };
                out_arena.intern_sym(RegionKind::Base, s_dst)
            }
            Op::Add => {
                let ch = src.children_of(id);
                if ch.len() <= 8 {
                    let mut buf = [ExprId::ZERO; 8];
                    for (i, &c) in ch.iter().enumerate() {
                        buf[i] = self.copy_expr(out_arena, src, c);
                    }
                    out_arena.add(RegionKind::Base, &buf[..ch.len()])
                } else {
                    let kids: Vec<ExprId> = ch
                        .iter()
                        .map(|&c| self.copy_expr(out_arena, src, c))
                        .collect();
                    out_arena.add(RegionKind::Base, &kids)
                }
            }
            Op::Mul => {
                let ch = src.children_of(id);
                if ch.len() <= 8 {
                    let mut buf = [ExprId::ZERO; 8];
                    for (i, &c) in ch.iter().enumerate() {
                        buf[i] = self.copy_expr(out_arena, src, c);
                    }
                    out_arena.mul(RegionKind::Base, &buf[..ch.len()])
                } else {
                    let kids: Vec<ExprId> = ch
                        .iter()
                        .map(|&c| self.copy_expr(out_arena, src, c))
                        .collect();
                    out_arena.mul(RegionKind::Base, &kids)
                }
            }
            Op::Pow => {
                let ch = src.children_of(id);
                if ch.len() == 2 {
                    let b = self.copy_expr(out_arena, src, ch[0]);
                    let e = self.copy_expr(out_arena, src, ch[1]);
                    out_arena.pow(RegionKind::Base, b, e)
                } else {
                    ExprId::ZERO
                }
            }
            Op::Fun => {
                if let Some(fk) = src.fun_kind(id) {
                    let ch = src.children_of(id);
                    if ch.len() <= 4 {
                        let mut buf = [ExprId::ZERO; 4];
                        for (i, &c) in ch.iter().enumerate() {
                            buf[i] = self.copy_expr(out_arena, src, c);
                        }
                        out_arena.fun(RegionKind::Base, fk, &buf[..ch.len()])
                    } else {
                        let kids: Vec<ExprId> = ch
                            .iter()
                            .map(|&c| self.copy_expr(out_arena, src, c))
                            .collect();
                        out_arena.fun(RegionKind::Base, fk, &kids)
                    }
                } else {
                    out_arena
                        .copy_expr_from(src, id, RegionKind::Base)
                        .unwrap_or(ExprId::ZERO)
                }
            }
            Op::Ext => {
                if let Some(ext) = src.ext_of(id) {
                    if ext.kind == ExtKind::BigFloat {
                        out_arena
                            .copy_expr_from(src, id, RegionKind::Base)
                            .unwrap_or(ExprId::ZERO)
                    } else {
                        let ch = src.children_of(id);
                        if ch.len() <= 8 {
                            let mut buf = [ExprId::ZERO; 8];
                            for (i, &c) in ch.iter().enumerate() {
                                buf[i] = self.copy_expr(out_arena, src, c);
                            }
                            out_arena.intern_ext(RegionKind::Base, ext, &buf[..ch.len()])
                        } else {
                            let kids: Vec<ExprId> = ch
                                .iter()
                                .map(|&c| self.copy_expr(out_arena, src, c))
                                .collect();
                            out_arena.intern_ext(RegionKind::Base, ext, &kids)
                        }
                    }
                } else {
                    ExprId::ZERO
                }
            }
        };
        self.expr_memo.insert(id, out);
        out
    }
}

/// Counts `(unique_dag_ops, total_add_terms, unique_syms)` bounded by `limit`.
/// Returns `None` as soon as `unique_dag_ops > limit`.
pub(crate) fn count_unique_ops_bounded(
    arena: &Arena,
    root: ExprId,
    limit: usize,
) -> Option<(usize, usize, usize)> {
    let mut stack_seen = [ExprId::ZERO; 32];
    let mut heap_seen = Vec::new();
    let mut seen_len = 0usize;
    let mut stack_buf = [ExprId::ZERO; 64];
    let mut heap_stack = Vec::new();
    let mut stack_len = 1usize;
    if limit <= 32 {
        stack_buf[0] = root;
    } else {
        heap_seen.reserve(limit.min(64));
        heap_stack.reserve(64);
        heap_stack.push(root);
    }
    let mut add_terms = 0usize;
    let mut unique_syms = 0usize;
    while if limit <= 32 {
        stack_len > 0
    } else {
        !heap_stack.is_empty()
    } {
        let id = if limit <= 32 {
            stack_len -= 1;
            stack_buf[stack_len]
        } else {
            heap_stack.pop().expect("non-empty")
        };
        let already = if limit <= 32 {
            stack_seen[..seen_len].contains(&id)
        } else {
            heap_seen.contains(&id)
        };
        if already {
            continue;
        }
        if limit <= 32 {
            if seen_len >= limit {
                return None;
            }
            stack_seen[seen_len] = id;
            seen_len += 1;
        } else {
            if heap_seen.len() >= limit {
                return None;
            }
            heap_seen.push(id);
        }
        match arena.op(id) {
            Op::Add => add_terms += arena.children_of(id).len(),
            Op::Sym => unique_syms += 1,
            _ => {}
        }
        if !arena.node(id).is_leaf() {
            let ch = arena.children_of(id);
            if limit <= 32 {
                if stack_len + ch.len() > stack_buf.len() {
                    return None;
                }
                stack_buf[stack_len..stack_len + ch.len()].copy_from_slice(ch);
                stack_len += ch.len();
            } else {
                heap_stack.extend_from_slice(ch);
            }
        }
    }
    let ops = if limit <= 32 {
        seen_len
    } else {
        heap_seen.len()
    };
    Some((ops, add_terms, unique_syms))
}

#[inline]
fn is_simple_single_fraction(arena: &Arena, expr: ExprId) -> bool {
    match arena.op(expr) {
        Op::Pow => {
            let ch = arena.children_of(expr);
            ch.len() == 2 && (arena.meta(ch[0]).feat_mask & FeatFlags::HAS_NON_POS_INT_POW) == 0
        }
        Op::Mul => {
            let mut neg_count = 0usize;
            for &c in arena.children_of(expr) {
                if (arena.meta(c).feat_mask & FeatFlags::HAS_NON_POS_INT_POW) == 0 {
                    continue;
                }
                if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    if ch.len() == 2
                        && (arena.meta(ch[0]).feat_mask & FeatFlags::HAS_NON_POS_INT_POW) == 0
                    {
                        neg_count += 1;
                        if neg_count <= 2 {
                            continue;
                        }
                    }
                }
                return false;
            }
            neg_count > 0
        }
        _ => false,
    }
}

#[inline]
fn bump_factor_exp(factors: &mut Vec<(ExprId, i64)>, base: ExprId, exp: i64) {
    if exp == 0 {
        return;
    }
    if let Some((_, e)) = factors.iter_mut().find(|(b, _)| *b == base) {
        *e += exp;
    } else {
        factors.push((base, exp));
    }
}

fn decompose_pos_term(arena: &Arena, id: ExprId) -> Option<(i64, Vec<(ExprId, i64)>)> {
    let reg = if id.is_scratch() {
        RegionKind::Scratch
    } else {
        RegionKind::Base
    };
    match arena.op(id) {
        Op::Int => {
            let c = arena
                .coeff_of(id)
                .and_then(|c| arena.coeff_to_i64(reg, c))?;
            Some((c, Vec::new()))
        }
        Op::Pow => {
            let ch = arena.children_of(id);
            if ch.len() == 2 {
                let rk = if ch[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if let Some(p) = arena
                    .coeff_of(ch[1])
                    .and_then(|c| arena.coeff_to_i64(rk, c))
                {
                    if p > 0 {
                        return Some((1, vec![(ch[0], p)]));
                    }
                }
            }
            Some((1, vec![(id, 1)]))
        }
        Op::Mul => {
            let mut coef = 1i64;
            let mut factors = Vec::with_capacity(arena.children_of(id).len());
            for &c in arena.children_of(id) {
                let ck = if c.is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if arena.op(c) == Op::Int {
                    if let Some(k) = arena.coeff_of(c).and_then(|cf| arena.coeff_to_i64(ck, cf)) {
                        coef = coef.checked_mul(k)?;
                        continue;
                    }
                }
                if arena.op(c) == Op::Pow {
                    let ch = arena.children_of(c);
                    if ch.len() == 2 {
                        let rk = if ch[1].is_scratch() {
                            RegionKind::Scratch
                        } else {
                            RegionKind::Base
                        };
                        if let Some(p) = arena
                            .coeff_of(ch[1])
                            .and_then(|cf| arena.coeff_to_i64(rk, cf))
                        {
                            if p > 0 {
                                bump_factor_exp(&mut factors, ch[0], p);
                                continue;
                            }
                        }
                    }
                }
                bump_factor_exp(&mut factors, c, 1);
            }
            Some((coef, factors))
        }
        _ => Some((1, vec![(id, 1)])),
    }
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn rebuild_pos_term(arena: &Arena, coef: i64, factors: &[(ExprId, i64)]) -> ExprId {
    if coef == 0 {
        return ExprId::ZERO;
    }
    let mut parts: Vec<ExprId> = Vec::with_capacity(factors.len() + 1);
    if coef != 1 {
        parts.push(arena.int(RegionKind::Base, coef));
    }
    for &(b, e) in factors {
        if e <= 0 {
            continue;
        }
        if e == 1 {
            parts.push(b);
        } else {
            parts.push(arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, e)));
        }
    }
    match parts.len() {
        0 => ExprId::ONE,
        1 => parts[0],
        _ => arena.mul(RegionKind::Base, &parts),
    }
}

/// Factors monomial content (sign, integer GCD, common symbolic powers) out of a
/// small `Op::Add` node (`<= 6` terms). Returns `None` if nothing factored out.
fn factor_monomial_content_of_sum(
    arena: &Arena,
    sum_id: ExprId,
) -> Option<(i64, Vec<(ExprId, i64)>, ExprId)> {
    if arena.op(sum_id) != Op::Add {
        return None;
    }
    let children = arena.children_of(sum_id);
    if !(2..=6).contains(&children.len()) {
        return None;
    }
    let mut terms = Vec::with_capacity(children.len());
    for &c in children {
        terms.push(decompose_pos_term(arena, c)?);
    }
    let all_neg = terms.iter().all(|(cf, _)| *cf < 0);
    let pull_sign = if all_neg { -1i64 } else { 1i64 };
    let mut g_int = 0u64;
    for &(cf, _) in &terms {
        let a = cf.unsigned_abs();
        g_int = if g_int == 0 { a } else { gcd_u64(g_int, a) };
    }
    let g_int = g_int.max(1);
    let pull_coef = pull_sign.checked_mul(i64::try_from(g_int).ok()?)?;

    let mut common_bases: Vec<(ExprId, i64)> = Vec::new();
    for &(base, exp) in &terms[0].1 {
        if exp <= 0 {
            continue;
        }
        let mut min_e = exp;
        let mut ok = true;
        for (_, fs) in &terms[1..] {
            if let Some(&(_, e)) = fs.iter().find(|&&(b, _)| b == base) {
                if e <= 0 {
                    ok = false;
                    break;
                }
                min_e = min_e.min(e);
            } else {
                ok = false;
                break;
            }
        }
        if ok && min_e > 0 {
            common_bases.push((base, min_e));
        }
    }
    if pull_coef == 1 && common_bases.is_empty() {
        return None;
    }

    let mut new_terms = Vec::with_capacity(terms.len());
    for (cf, fs) in terms {
        let ncf = cf / pull_coef;
        let mut nfs = Vec::with_capacity(fs.len());
        for (b, e) in fs {
            let sub = common_bases
                .iter()
                .find(|&&(cb, _)| cb == b)
                .map_or(0, |&(_, ce)| ce);
            if e > sub {
                nfs.push((b, e - sub));
            }
        }
        new_terms.push(rebuild_pos_term(arena, ncf, &nfs));
    }
    let residual = arena.add(RegionKind::Base, &new_terms);
    Some((pull_coef, common_bases, residual))
}

/// Strips redundant negative signs inside bases raised to any nonzero even integer
/// power (e.g., `(-C_f)^2 -> C_f^2`, `(-C_3*(C_3-C_f))^2 -> (C_3*(C_3-C_f))^2`)
/// in `< 1 us` directly on the Arena DAG.
fn strip_even_neg_powers(arena: &Arena, expr: ExprId) -> ExprId {
    fn flip_sign_if_neg_lead(arena: &Arena, base: ExprId) -> Option<ExprId> {
        let reg = if base.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        match arena.op(base) {
            Op::Int => {
                let k = arena
                    .coeff_of(base)
                    .and_then(|c| arena.coeff_to_i64(reg, c))?;
                (k < 0).then(|| arena.int(RegionKind::Base, k.saturating_neg()))
            }
            Op::Mul => {
                let ch = arena.children_of(base);
                let mut flipped = false;
                let mut parts = Vec::with_capacity(ch.len());
                for &c in ch {
                    let ck = if c.is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    if !flipped && arena.op(c) == Op::Int {
                        if let Some(k) = arena.coeff_of(c).and_then(|cf| arena.coeff_to_i64(ck, cf))
                        {
                            if k < 0 {
                                flipped = true;
                                if k != -1 {
                                    parts.push(arena.int(RegionKind::Base, k.saturating_neg()));
                                }
                                continue;
                            }
                        }
                    }
                    parts.push(c);
                }
                if !flipped {
                    return None;
                }
                Some(match parts.len() {
                    0 => ExprId::ONE,
                    1 => parts[0],
                    _ => arena.mul(RegionKind::Base, &parts),
                })
            }
            _ => None,
        }
    }

    fn rec(arena: &Arena, id: ExprId, depth: usize, memo: &mut HashMap<ExprId, ExprId>) -> ExprId {
        if arena.node(id).is_leaf() || depth > 32 {
            return id;
        }
        if let Some(&hit) = memo.get(&id) {
            return hit;
        }
        let op = arena.op(id);
        let res = match op {
            Op::Add | Op::Mul => {
                let ch = arena.children_of(id);
                let mut changed = false;
                let mut new_ch = Vec::with_capacity(ch.len());
                for &c in ch {
                    let nc = rec(arena, c, depth + 1, memo);
                    if nc != c {
                        changed = true;
                    }
                    new_ch.push(nc);
                }
                if !changed {
                    id
                } else if op == Op::Add {
                    arena.add(RegionKind::Base, &new_ch)
                } else {
                    arena.mul(RegionKind::Base, &new_ch)
                }
            }
            Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    let b0 = rec(arena, ch[0], depth + 1, memo);
                    let rk = if ch[1].is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    let mut b1 = b0;
                    if arena.op(ch[1]) == Op::Int {
                        if let Some(p) = arena
                            .coeff_of(ch[1])
                            .and_then(|cf| arena.coeff_to_i64(rk, cf))
                        {
                            if p != 0 && p % 2 == 0 {
                                if let Some(nb) = flip_sign_if_neg_lead(arena, b0) {
                                    b1 = nb;
                                }
                            }
                        }
                    }
                    if b1 != ch[0] {
                        arena.pow(RegionKind::Base, b1, ch[1])
                    } else {
                        id
                    }
                } else {
                    id
                }
            }
            _ => id,
        };
        if memo.len() < 512 {
            memo.insert(id, res);
        }
        res
    }

    let mut memo = HashMap::new();
    rec(arena, expr, 0, &mut memo)
}

/// `< 1 us` Arena-native structural cancellation & nested-quotient flattening for
/// single-fraction quotients.
///
/// Factors monomial content out of small `Add` factors in numerator &
/// denominator (e.g. `(-gm3*gm5*gm6 - gm3*gm4*gm6) / (-C20*gm3*gm4 - C20*gm3*gm5)`
/// becomes `(-1)*gm3*gm6*(gm4+gm5) / ((-1)*C20*gm3*(gm4+gm5))`), hoists inverted
/// denominator factors (e.g. `D / ((-D+1)/n) -> D*n / (-D+1)`), strips even
/// negative signs, and cancels identical hash-consed `ExprId` factors and signs
/// in `O(1)` without `MPoly`.
pub(crate) fn cancel_factored_quotient(arena: &Arena, expr: ExprId) -> ExprId {
    let expr = strip_even_neg_powers(arena, expr);
    let mut num_coef = 1i64;
    let mut den_coef = 1i64;
    let mut num_raw: Vec<(ExprId, i64)> = Vec::new();
    let mut den_raw: Vec<(ExprId, i64)> = Vec::new();
    let mut hoisted = false;

    fn push_polarized(
        arena: &Arena,
        c: ExprId,
        mult_exp: i64,
        num_coef: &mut i64,
        den_coef: &mut i64,
        num_raw: &mut Vec<(ExprId, i64)>,
        den_raw: &mut Vec<(ExprId, i64)>,
        hoisted: &mut bool,
    ) -> Option<()> {
        let ck = if c.is_scratch() {
            RegionKind::Scratch
        } else {
            RegionKind::Base
        };
        if arena.op(c) == Op::Int {
            let k = arena
                .coeff_of(c)
                .and_then(|cf| arena.coeff_to_i64(ck, cf))?;
            let ap = mult_exp.unsigned_abs();
            for _ in 0..ap {
                if mult_exp > 0 {
                    *num_coef = num_coef.checked_mul(k)?;
                } else {
                    *den_coef = den_coef.checked_mul(k)?;
                }
            }
            return Some(());
        }
        if arena.op(c) == Op::Pow {
            let ch = arena.children_of(c);
            if ch.len() == 2 {
                let rk = if ch[1].is_scratch() {
                    RegionKind::Scratch
                } else {
                    RegionKind::Base
                };
                if let Some(p) = arena
                    .coeff_of(ch[1])
                    .and_then(|cf| arena.coeff_to_i64(rk, cf))
                {
                    let total_exp = mult_exp.checked_mul(p)?;
                    if total_exp != 0 {
                        if arena.op(ch[0]) == Op::Int || arena.op(ch[0]) == Op::Mul {
                            if mult_exp < 0 {
                                *hoisted = true;
                            }
                            return push_polarized(
                                arena, ch[0], total_exp, num_coef, den_coef, num_raw, den_raw,
                                hoisted,
                            );
                        }
                        if mult_exp < 0 && p < 0 {
                            *hoisted = true;
                        }
                        if total_exp > 0 {
                            bump_factor_exp(num_raw, ch[0], total_exp);
                        } else {
                            bump_factor_exp(den_raw, ch[0], -total_exp);
                        }
                        return Some(());
                    }
                }
            }
        }
        if arena.op(c) == Op::Mul {
            if mult_exp < 0 {
                *hoisted = true;
            }
            for &mc in arena.children_of(c) {
                push_polarized(
                    arena, mc, mult_exp, num_coef, den_coef, num_raw, den_raw, hoisted,
                )?;
            }
            return Some(());
        }
        if mult_exp > 0 {
            bump_factor_exp(num_raw, c, mult_exp);
        } else {
            bump_factor_exp(den_raw, c, -mult_exp);
        }
        Some(())
    }

    if push_polarized(
        arena,
        expr,
        1,
        &mut num_coef,
        &mut den_coef,
        &mut num_raw,
        &mut den_raw,
        &mut hoisted,
    )
    .is_none()
    {
        return expr;
    }

    let mut num_factors: Vec<(ExprId, i64)> = Vec::with_capacity(num_raw.len() + 2);
    for (b, e) in num_raw {
        if e > 0 && arena.op(b) == Op::Add {
            if let Some((pull_c, common, res)) = factor_monomial_content_of_sum(arena, b) {
                for _ in 0..e {
                    let Some(next) = num_coef.checked_mul(pull_c) else {
                        return expr;
                    };
                    num_coef = next;
                }
                for (cb, ce) in common {
                    bump_factor_exp(&mut num_factors, cb, ce * e);
                }
                if res != ExprId::ONE {
                    bump_factor_exp(&mut num_factors, res, e);
                }
                continue;
            }
        }
        bump_factor_exp(&mut num_factors, b, e);
    }

    let mut den_factors: Vec<(ExprId, i64)> = Vec::with_capacity(den_raw.len() + 2);
    for (b, e) in den_raw {
        if e > 0 && arena.op(b) == Op::Add {
            if let Some((pull_c, common, res)) = factor_monomial_content_of_sum(arena, b) {
                for _ in 0..e {
                    let Some(next) = den_coef.checked_mul(pull_c) else {
                        return expr;
                    };
                    den_coef = next;
                }
                for (cb, ce) in common {
                    bump_factor_exp(&mut den_factors, cb, ce * e);
                }
                if res != ExprId::ONE {
                    bump_factor_exp(&mut den_factors, res, e);
                }
                continue;
            }
        }
        bump_factor_exp(&mut den_factors, b, e);
    }

    let mut cancelled_any = hoisted;
    if den_coef < 0 && num_coef < 0 {
        num_coef = -num_coef;
        den_coef = -den_coef;
        cancelled_any = true;
    }
    if num_coef != 0 && den_coef != 0 {
        let g = gcd_u64(num_coef.unsigned_abs(), den_coef.unsigned_abs());
        if g > 1 {
            let gi = g as i64;
            num_coef /= gi;
            den_coef /= gi;
            cancelled_any = true;
        }
    }

    for (nb, ne) in &mut num_factors {
        if *ne <= 0 {
            continue;
        }
        if let Some((_, de)) = den_factors
            .iter_mut()
            .find(|(db, de)| *db == *nb && *de > 0)
        {
            let k = (*ne).min(*de);
            *ne -= k;
            *de -= k;
            cancelled_any = true;
        }
    }
    if !cancelled_any {
        return expr;
    }

    let mut parts: Vec<ExprId> = Vec::with_capacity(num_factors.len() + den_factors.len() + 2);
    if num_coef != 1 {
        parts.push(arena.int(RegionKind::Base, num_coef));
    }
    for (b, e) in num_factors {
        if e <= 0 {
            continue;
        }
        if e == 1 {
            parts.push(b);
        } else {
            parts.push(arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, e)));
        }
    }
    if den_coef != 1 {
        parts.push(arena.pow(
            RegionKind::Base,
            arena.int(RegionKind::Base, den_coef),
            arena.int(RegionKind::Base, -1),
        ));
    }
    for (b, e) in den_factors {
        if e <= 0 {
            continue;
        }
        parts.push(arena.pow(RegionKind::Base, b, arena.int(RegionKind::Base, -e)));
    }
    match parts.len() {
        0 => ExprId::ONE,
        1 => parts[0],
        _ => arena.mul(RegionKind::Base, &parts),
    }
}

pub(crate) fn fast_skip_mpoly_cancel(arena: &Arena, expr: ExprId) -> bool {
    let is_neg_pow = |e: ExprId| -> Option<ExprId> {
        if arena.op(e) == Op::Pow {
            let ch = arena.children_of(e);
            if ch.len() == 2 && arena.op(ch[1]) == Op::Int {
                if let Some(p) = arena
                    .coeff_of(ch[1])
                    .and_then(|c| arena.coeff_to_i64(RegionKind::Base, c))
                {
                    if p < 0 {
                        return Some(ch[0]);
                    }
                }
            }
        }
        None
    };
    let is_simple_atom_or_pow = |e: ExprId| -> bool {
        match arena.op(e) {
            Op::Int | Op::Rat | Op::Sym => true,
            Op::Pow => {
                let ch = arena.children_of(e);
                ch.len() == 2 && arena.op(ch[0]) == Op::Sym && arena.op(ch[1]) == Op::Int
            }
            _ => false,
        }
    };
    let is_numeric_binomial = |e: ExprId| -> bool {
        arena.op(e) == Op::Add
            && arena.children_of(e).len() == 2
            && arena
                .children_of(e)
                .iter()
                .any(|&c| matches!(arena.op(c), Op::Int | Op::Rat))
            && arena.children_of(e).iter().all(|&c| {
                is_simple_atom_or_pow(c)
                    || (arena.op(c) == Op::Mul
                        && arena
                            .children_of(c)
                            .iter()
                            .all(|&mc| is_simple_atom_or_pow(mc)))
            })
    };

    let mut n_bin = 0u8;
    let mut d_bin = 0u8;
    let mut classify = |e: ExprId, is_den: bool| -> bool {
        if is_simple_atom_or_pow(e) {
            return true;
        }
        let is_bin_pow = is_numeric_binomial(e)
            || (arena.op(e) == Op::Pow && {
                let ch = arena.children_of(e);
                ch.len() == 2 && is_numeric_binomial(ch[0]) && arena.op(ch[1]) == Op::Int
            });
        if is_bin_pow {
            if is_den {
                d_bin += 1;
            } else {
                n_bin += 1;
            }
            return true;
        }
        false
    };

    if let Some(base) = is_neg_pow(expr) {
        if !classify(base, true) {
            return false;
        }
    } else if arena.op(expr) == Op::Mul {
        for &c in arena.children_of(expr) {
            if let Some(base) = is_neg_pow(c) {
                if base == ExprId::ZERO {
                    return false;
                }
                if !classify(base, true) {
                    if arena.op(base) == Op::Mul {
                        for &bc in arena.children_of(base) {
                            if !classify(bc, true) {
                                return false;
                            }
                        }
                    } else {
                        return false;
                    }
                }
            } else if !classify(c, false) {
                return false;
            }
        }
    } else if !classify(expr, false) {
        return false;
    }

    (n_bin == 0 && d_bin <= 1) || (d_bin == 0 && n_bin <= 1)
}

/// Strictly-bounded polynomial GCD cancellation for compact single-fraction formulas.
///
/// First runs `< 1 us` Arena-native structural factor cancellation (handling
/// multi-variable binomial/monomial cancellations like Miller `z_1` in `O(1)`).
/// Only invokes `zym_rules::rat_normal` when the expression is a single-fraction
/// polynomial quotient with `<= 22` unique DAG ops, `<= 6` add terms, and
/// `<= 2` distinct symbols (handling univariate/bivariate cancellations like
/// Boost CCM `(-D + 1) / (D^2 - 2D + 1)` without incurring 5-variable `MPoly` GCD).
pub(crate) fn cancel_compact_rational(arena: &Arena, mut expr: ExprId) -> ExprId {
    if arena.node(expr).is_leaf() {
        return expr;
    }
    let mask = arena.meta(expr).feat_mask;
    if (mask & FeatFlags::HAS_NON_POS_INT_POW) == 0 {
        return expr;
    }
    const REJECT_MASK: u32 = FeatFlags::HAS_PARALLEL
        | FeatFlags::HAS_FUN
        | FeatFlags::HAS_EXT
        | FeatFlags::HAS_FLOAT
        | FeatFlags::HAS_CONST;
    if (mask & REJECT_MASK) != 0 {
        return expr;
    }
    if !is_simple_single_fraction(arena, expr) {
        return expr;
    }
    if fast_skip_mpoly_cancel(arena, expr) {
        return expr;
    }
    expr = cancel_factored_quotient(arena, expr);
    if arena.node(expr).is_leaf() || !is_simple_single_fraction(arena, expr) {
        return expr;
    }
    let Some((orig_ops, orig_adds, orig_syms)) = count_unique_ops_bounded(arena, expr, 22) else {
        return expr;
    };
    if orig_adds > 6 || orig_syms > 2 {
        return expr;
    }
    let cand = zym_rules::rat_normal(arena, expr);
    if cand == expr {
        return expr;
    }
    let Some((cand_ops, cand_adds, _)) = count_unique_ops_bounded(arena, cand, orig_ops) else {
        return expr;
    };
    if cand_ops < orig_ops || (cand_ops == orig_ops && cand_adds < orig_adds) {
        cand
    } else {
        expr
    }
}

/// Bounded textbook rational normalizer that also clears nested denominators
/// (e.g. Boost/Flyback/SEPIC `omega_z`, Flyback `M(D)`, SC `H(z)`) and
/// combines sums of fractions (e.g. SC LPF `kT/C` variance) without sacrificing
/// hot-path performance on `cancel_compact_rational`.
pub(crate) fn normalize_textbook_rational(
    arena: &Arena,
    expr: ExprId,
    max_ops: usize,
    max_syms: usize,
) -> ExprId {
    let cleaned = cancel_factored_quotient(arena, strip_even_neg_powers(arena, expr));
    if arena.node(cleaned).is_leaf() {
        return cleaned;
    }
    let mask = arena.meta(cleaned).feat_mask;
    if (mask & FeatFlags::HAS_NON_POS_INT_POW) == 0 {
        return cleaned;
    }
    const REJECT_MASK: u32 = FeatFlags::HAS_PARALLEL
        | FeatFlags::HAS_FUN
        | FeatFlags::HAS_EXT
        | FeatFlags::HAS_FLOAT
        | FeatFlags::HAS_CONST;
    if (mask & REJECT_MASK) != 0 {
        return cleaned;
    }
    if is_simple_single_fraction(arena, cleaned) && fast_skip_mpoly_cancel(arena, cleaned) {
        return cleaned;
    }
    let Some((orig_ops, orig_adds, orig_syms)) = count_unique_ops_bounded(arena, cleaned, max_ops)
    else {
        return cleaned;
    };
    if orig_syms > max_syms {
        return cleaned;
    }
    let raw_cand = zym_rules::rat_normal(arena, cleaned);
    let cand = cancel_factored_quotient(arena, strip_even_neg_powers(arena, raw_cand));
    if cand == cleaned {
        return cleaned;
    }
    let was_non_simple = !is_simple_single_fraction(arena, cleaned);
    let max_accept_ops = if was_non_simple {
        orig_ops.max(16).saturating_add(4).min(max_ops)
    } else {
        orig_ops
    };
    let Some((cand_ops, cand_adds, _)) = count_unique_ops_bounded(arena, cand, max_accept_ops)
    else {
        return cleaned;
    };
    let is_now_simple = arena.node(cand).is_leaf() || is_simple_single_fraction(arena, cand);
    if cand_ops < orig_ops
        || (cand_ops == orig_ops && cand_adds < orig_adds)
        || (was_non_simple && is_now_simple && cand_syms_improved(arena, cleaned, cand))
    {
        cand
    } else {
        cleaned
    }
}

fn cand_syms_improved(arena: &Arena, orig: ExprId, cand: ExprId) -> bool {
    let orig_info = count_unique_ops_bounded(arena, orig, 256);
    let cand_info = count_unique_ops_bounded(arena, cand, 256);
    match (orig_info, cand_info) {
        (Some((_, _, os)), Some((_, _, cs))) => cs <= os,
        _ => true,
    }
}

fn is_pure_monomial(arena: &Arena, expr: ExprId) -> bool {
    let is_atom = |e: ExprId| -> bool {
        match arena.op(e) {
            Op::Int | Op::Rat | Op::Sym => true,
            Op::Pow => {
                let ch = arena.children_of(e);
                ch.len() == 2 && arena.op(ch[0]) == Op::Sym && arena.op(ch[1]) == Op::Int
            }
            _ => false,
        }
    };
    is_atom(expr)
        || (arena.op(expr) == Op::Mul && arena.children_of(expr).iter().all(|&c| is_atom(c)))
}

fn finalize_report_expr_inner(
    out_arena: &Arena,
    work_arena: &Arena,
    mut expr: ExprId,
    fold_parallel: bool,
    cache: &mut PromoteCache,
) -> (ExprId, ExprId, String) {
    if !work_arena.node(expr).is_leaf() && !is_pure_monomial(work_arena, expr) {
        expr = combine_like_add_terms_memo(work_arena, expr, &mut cache.comb_memo);
        expr = cancel_compact_rational(work_arena, expr);
        let feat = work_arena.meta(expr).feat_mask;
        if fold_parallel
            && (feat & FeatFlags::HAS_PARALLEL) == 0
            && (feat & FeatFlags::HAS_NON_POS_INT_POW) != 0
        {
            expr = fold_simple_parallel_memo(work_arena, expr, &mut cache.fold_memo);
        }
    }
    cache.latex_buf.clear();
    zym_syntax::format_latex_into(
        work_arena,
        expr,
        &FormatConfig::circuit(),
        &mut cache.latex_buf,
    );
    let latex = cache.latex_buf.clone();
    let promoted = cache.copy_expr(out_arena, work_arena, expr);
    (promoted, expr, latex)
}

/// Finalizes `(promoted_expr, latex)` when the caller already holds `ScratchScope::enter(out_arena)`,
/// reusing `cache` across sibling reports to avoid repeated symbol/subtree promotion.
#[allow(dead_code)]
pub(crate) fn finalize_report_expr_cached(
    out_arena: &Arena,
    work_arena: &Arena,
    expr: ExprId,
    fold_parallel: bool,
    cache: &mut PromoteCache,
) -> (ExprId, String) {
    let (promoted, _, latex) =
        finalize_report_expr_inner(out_arena, work_arena, expr, fold_parallel, cache);
    (promoted, latex)
}

/// Finalizes `(promoted_expr, latex)` and collects sorted `(name, val)` symbol bindings
/// using `sym_map` directly with zero string hash lookups.
pub(crate) fn finalize_and_bind_cached(
    out_arena: &Arena,
    work_arena: &Arena,
    expr: ExprId,
    fold_parallel: bool,
    sym_map: &HashMap<SymbolId, f64>,
    cache: &mut PromoteCache,
) -> (ExprId, String, Vec<(String, f64)>) {
    let (promoted, finalized_expr, latex) =
        finalize_report_expr_inner(out_arena, work_arena, expr, fold_parallel, cache);
    let binds = filter_symbol_bindings_sym_map(work_arena, finalized_expr, sym_map, cache);
    (promoted, latex, binds)
}

fn filter_symbol_bindings_sym_map(
    work_arena: &Arena,
    expr: ExprId,
    sym_map: &HashMap<SymbolId, f64>,
    cache: &mut PromoteCache,
) -> Vec<(String, f64)> {
    cache.vis_buf.clear();
    cache.syms_buf.clear();
    cache.stack_buf.clear();
    cache.stack_buf.push(expr);
    while let Some(id) = cache.stack_buf.pop() {
        if work_arena.op(id) == Op::Sym {
            let sym = SymbolId(work_arena.node(id).payload);
            if !cache.syms_buf.contains(&sym) {
                cache.syms_buf.push(sym);
            }
            continue;
        }
        if work_arena.node(id).is_leaf() || cache.vis_buf.contains(&id) {
            continue;
        }
        cache.vis_buf.push(id);
        for &c in work_arena.children_of(id) {
            cache.stack_buf.push(c);
        }
    }
    let mut out: Vec<(String, f64)> = cache
        .syms_buf
        .iter()
        .filter_map(|sym| {
            sym_map
                .get(sym)
                .map(|&val| (work_arena.symbols.name(*sym).to_string(), val))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Finalizes `(promoted_expr, latex)` when the caller already holds `ScratchScope::enter(out_arena)`.
#[allow(dead_code)]
pub(crate) fn finalize_report_expr_in_scope(
    out_arena: &Arena,
    work_arena: &Arena,
    mut expr: ExprId,
    fold_parallel: bool,
    _merge_rational: bool,
) -> (ExprId, String) {
    if !work_arena.node(expr).is_leaf() {
        expr = combine_like_add_terms(work_arena, expr);
        expr = cancel_compact_rational(work_arena, expr);
        if fold_parallel && (work_arena.meta(expr).feat_mask & FeatFlags::HAS_PARALLEL) == 0 {
            expr = fold_simple_parallel(work_arena, expr);
        }
    }
    let latex = format_latex_with_config(work_arena, expr, &FormatConfig::circuit());
    let promoted = out_arena
        .copy_expr_from(work_arena, expr, RegionKind::Base)
        .unwrap_or(ExprId::ZERO);
    (promoted, latex)
}

struct SmallExprMemo {
    pairs: Vec<(ExprId, ExprId)>,
    big: Option<HashMap<ExprId, ExprId>>,
}

impl SmallExprMemo {
    #[inline]
    fn new() -> Self {
        Self {
            pairs: Vec::with_capacity(16),
            big: None,
        }
    }

    #[inline]
    fn get(&self, k: ExprId) -> Option<ExprId> {
        if let Some(ref map) = self.big {
            return map.get(&k).copied();
        }
        self.pairs.iter().find(|&&(id, _)| id == k).map(|&(_, v)| v)
    }

    #[inline]
    fn insert(&mut self, k: ExprId, v: ExprId) {
        if let Some(ref mut map) = self.big {
            map.insert(k, v);
            return;
        }
        if self.pairs.len() >= 64 {
            let mut map = HashMap::with_capacity(128);
            for &(pk, pv) in &self.pairs {
                map.insert(pk, pv);
            }
            map.insert(k, v);
            self.pairs.clear();
            self.big = Some(map);
        } else {
            self.pairs.push((k, v));
        }
    }
}

fn fold_simple_parallel(arena: &Arena, id: ExprId) -> ExprId {
    if arena.node(id).is_leaf() {
        return id;
    }
    let mut memo = SmallExprMemo::new();
    fold_simple_parallel_memo(arena, id, &mut memo)
}

fn fold_simple_parallel_memo(arena: &Arena, id: ExprId, memo: &mut SmallExprMemo) -> ExprId {
    if arena.node(id).is_leaf() {
        return id;
    }
    fn fold_rec(arena: &Arena, id: ExprId, memo: &mut SmallExprMemo) -> ExprId {
        if arena.node(id).is_leaf() {
            return id;
        }
        if let Some(hit) = memo.get(id) {
            return hit;
        }
        let out = match arena.op(id) {
            zym_core::Op::Add => {
                let orig = arena.children_of(id);
                if orig.len() <= 8 {
                    let mut ch = [ExprId::ZERO; 8];
                    let mut changed = false;
                    for (i, &c) in orig.iter().enumerate() {
                        let nc = fold_rec(arena, c, memo);
                        changed |= nc != c;
                        ch[i] = nc;
                    }
                    if changed {
                        arena.add(RegionKind::Base, &ch[..orig.len()])
                    } else {
                        id
                    }
                } else {
                    let mut ch = Vec::with_capacity(orig.len());
                    let mut changed = false;
                    for &c in orig {
                        let nc = fold_rec(arena, c, memo);
                        changed |= nc != c;
                        ch.push(nc);
                    }
                    if changed {
                        arena.add(RegionKind::Base, &ch)
                    } else {
                        id
                    }
                }
            }
            zym_core::Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    let base = fold_rec(arena, ch[0], memo);
                    let k = if ch[1].is_scratch() {
                        RegionKind::Scratch
                    } else {
                        RegionKind::Base
                    };
                    if arena.coeff_of(ch[1]).and_then(|c| arena.coeff_to_i64(k, c)) == Some(-1)
                        && arena.op(base) == zym_core::Op::Add
                    {
                        let terms = arena.children_of(base);
                        if (2..=4).contains(&terms.len()) {
                            let mut branches = [ExprId::ZERO; 4];
                            let mut all_recip = true;
                            for (i, &t) in terms.iter().enumerate() {
                                if arena.op(t) == zym_core::Op::Pow {
                                    let tch = arena.children_of(t);
                                    if tch.len() == 2 {
                                        let tk = if tch[1].is_scratch() {
                                            RegionKind::Scratch
                                        } else {
                                            RegionKind::Base
                                        };
                                        if arena
                                            .coeff_of(tch[1])
                                            .and_then(|c| arena.coeff_to_i64(tk, c))
                                            == Some(-1)
                                        {
                                            branches[i] = tch[0];
                                            continue;
                                        }
                                    }
                                }
                                all_recip = false;
                                break;
                            }
                            if all_recip {
                                let res =
                                    arena.parallel(RegionKind::Base, &branches[..terms.len()]);
                                memo.insert(id, res);
                                return res;
                            }
                        }
                    }
                    if base == ch[0] {
                        id
                    } else {
                        arena.pow(RegionKind::Base, base, ch[1])
                    }
                } else {
                    id
                }
            }
            zym_core::Op::Mul => {
                let orig = arena.children_of(id);
                let mut stack_ch = [ExprId::ZERO; 8];
                let mut vec_ch = Vec::new();
                let ch_slice: &[ExprId] = if orig.len() <= 8 {
                    let mut changed = false;
                    for (i, &c) in orig.iter().enumerate() {
                        let nc = fold_rec(arena, c, memo);
                        changed |= nc != c;
                        stack_ch[i] = nc;
                    }
                    let _ = changed;
                    &stack_ch[..orig.len()]
                } else {
                    vec_ch.reserve(orig.len());
                    for &c in orig {
                        vec_ch.push(fold_rec(arena, c, memo));
                    }
                    &vec_ch
                };
                // Look for `outer * a * b * (a + b)^{-1}` -> `outer * (a || b)`.
                let mut inv_add_idx = None;
                let mut add_terms: &[ExprId] = &[];
                for (idx, &f) in ch_slice.iter().enumerate() {
                    if arena.op(f) == zym_core::Op::Pow {
                        let fch = arena.children_of(f);
                        if fch.len() == 2 && arena.op(fch[0]) == zym_core::Op::Add {
                            let fk = if fch[1].is_scratch() {
                                RegionKind::Scratch
                            } else {
                                RegionKind::Base
                            };
                            if arena
                                .coeff_of(fch[1])
                                .and_then(|c| arena.coeff_to_i64(fk, c))
                                == Some(-1)
                            {
                                let terms = arena.children_of(fch[0]);
                                if terms.len() == 2 {
                                    inv_add_idx = Some(idx);
                                    add_terms = terms;
                                    break;
                                }
                            }
                        }
                    }
                }
                if let Some(inv_idx) = inv_add_idx {
                    let d0 = add_terms[0];
                    let d1 = add_terms[1];
                    let mut pos0 = None;
                    let mut pos1 = None;
                    for (i, &f) in ch_slice.iter().enumerate() {
                        if i == inv_idx {
                            continue;
                        }
                        if f == d0 && pos0.is_none() {
                            pos0 = Some(i);
                        } else if f == d1 && pos1.is_none() {
                            pos1 = Some(i);
                        }
                    }
                    if let (Some(i0), Some(i1)) = (pos0, pos1) {
                        let is_numeric_branch = |e: ExprId| -> bool {
                            matches!(arena.op(e), Op::Zero | Op::Int | Op::Rat)
                                || (arena.op(e) == Op::Ext
                                    && matches!(
                                        arena.ext_of(e).map(|ex| ex.kind),
                                        Some(ExtKind::Float | ExtKind::Const)
                                    ))
                        };
                        if !is_numeric_branch(d0) && !is_numeric_branch(d1) {
                            let par = arena.parallel(RegionKind::Base, &[d0, d1]);
                            let mut rest_stack = [ExprId::ZERO; 8];
                            if ch_slice.len() <= 8 {
                                let mut n = 0usize;
                                for (i, &f) in ch_slice.iter().enumerate() {
                                    if i != inv_idx && i != i0 && i != i1 {
                                        rest_stack[n] = f;
                                        n += 1;
                                    }
                                }
                                rest_stack[n] = par;
                                n += 1;
                                let res = if n == 1 {
                                    rest_stack[0]
                                } else {
                                    arena.mul(RegionKind::Base, &rest_stack[..n])
                                };
                                memo.insert(id, res);
                                return res;
                            } else {
                                let mut rest: Vec<ExprId> = Vec::with_capacity(ch_slice.len());
                                for (i, &f) in ch_slice.iter().enumerate() {
                                    if i != inv_idx && i != i0 && i != i1 {
                                        rest.push(f);
                                    }
                                }
                                rest.push(par);
                                let res = if rest.len() == 1 {
                                    rest[0]
                                } else {
                                    arena.mul(RegionKind::Base, &rest)
                                };
                                memo.insert(id, res);
                                return res;
                            }
                        }
                    }
                }
                if ch_slice != orig {
                    arena.mul(RegionKind::Base, ch_slice)
                } else {
                    id
                }
            }
            _ => id,
        };
        memo.insert(id, out);
        out
    }
    fold_rec(arena, id, memo)
}

#[allow(dead_code)]
fn combine_like_add_terms(arena: &Arena, id: ExprId) -> ExprId {
    if arena.node(id).is_leaf() {
        return id;
    }
    let mut memo = SmallExprMemo::new();
    combine_like_add_terms_memo(arena, id, &mut memo)
}

fn combine_like_add_terms_memo(arena: &Arena, id: ExprId, memo: &mut SmallExprMemo) -> ExprId {
    if arena.node(id).is_leaf() {
        return id;
    }
    fn combine_rec(arena: &Arena, id: ExprId, memo: &mut SmallExprMemo) -> ExprId {
        if arena.node(id).is_leaf() {
            return id;
        }
        if let Some(hit) = memo.get(id) {
            return hit;
        }
        let out = match arena.op(id) {
            zym_core::Op::Add => {
                let orig = arena.children_of(id);
                let mut stack_ch = [ExprId::ZERO; 16];
                let mut vec_ch = Vec::new();
                let mut changed = false;
                let ch_slice: &[ExprId] = if orig.len() <= 16 {
                    for (i, &c) in orig.iter().enumerate() {
                        let nc = combine_rec(arena, c, memo);
                        changed |= nc != c;
                        stack_ch[i] = nc;
                    }
                    &stack_ch[..orig.len()]
                } else {
                    vec_ch.reserve(orig.len());
                    for &c in orig {
                        let nc = combine_rec(arena, c, memo);
                        changed |= nc != c;
                        vec_ch.push(nc);
                    }
                    &vec_ch
                };
                let ch_len = ch_slice.len();
                let mut counts: Vec<(ExprId, i64)> = Vec::with_capacity(ch_len);
                let mut all_unit_coef = true;
                for &t in ch_slice {
                    let (coef, base) = if arena.op(t) == zym_core::Op::Mul {
                        let mc = arena.children_of(t);
                        if let Some(&first) = mc.first() {
                            let k = if first.is_scratch() {
                                RegionKind::Scratch
                            } else {
                                RegionKind::Base
                            };
                            if let Some(c) = arena
                                .coeff_of(first)
                                .and_then(|cf| arena.coeff_to_i64(k, cf))
                            {
                                all_unit_coef = false;
                                let rest = if mc.len() == 2 {
                                    mc[1]
                                } else {
                                    arena.mul(RegionKind::Base, &mc[1..])
                                };
                                (c, rest)
                            } else {
                                (1, t)
                            }
                        } else {
                            (1, t)
                        }
                    } else {
                        (1, t)
                    };
                    if let Some((_, existing)) = counts.iter_mut().find(|(b, _)| *b == base) {
                        *existing += coef;
                    } else {
                        counts.push((base, coef));
                    }
                }
                if !changed && all_unit_coef && counts.len() == ch_len {
                    memo.insert(id, id);
                    return id;
                }
                let mut terms = Vec::with_capacity(counts.len());
                for (base, c) in counts {
                    if c == 0 {
                        continue;
                    }
                    if c == 1 {
                        terms.push(base);
                    } else {
                        let ci = arena.int(RegionKind::Base, c);
                        terms.push(arena.mul(RegionKind::Base, &[ci, base]));
                    }
                }
                match terms.len() {
                    0 => ExprId::ZERO,
                    1 => terms[0],
                    _ => arena.add(RegionKind::Base, &terms),
                }
            }
            zym_core::Op::Mul => {
                let orig = arena.children_of(id);
                if orig.len() <= 8 {
                    let mut ch = [ExprId::ZERO; 8];
                    let mut changed = false;
                    for (i, &c) in orig.iter().enumerate() {
                        let nc = combine_rec(arena, c, memo);
                        changed |= nc != c;
                        ch[i] = nc;
                    }
                    if changed {
                        arena.mul(RegionKind::Base, &ch[..orig.len()])
                    } else {
                        id
                    }
                } else {
                    let mut ch = Vec::with_capacity(orig.len());
                    let mut changed = false;
                    for &c in orig {
                        let nc = combine_rec(arena, c, memo);
                        changed |= nc != c;
                        ch.push(nc);
                    }
                    if changed {
                        arena.mul(RegionKind::Base, &ch)
                    } else {
                        id
                    }
                }
            }
            zym_core::Op::Pow => {
                let ch = arena.children_of(id);
                if ch.len() == 2 {
                    let b = combine_rec(arena, ch[0], memo);
                    if b == ch[0] {
                        id
                    } else {
                        arena.pow(RegionKind::Base, b, ch[1])
                    }
                } else {
                    id
                }
            }
            _ => id,
        };
        memo.insert(id, out);
        out
    }
    combine_rec(arena, id, memo)
}

/// Evaluates whether an approximation meets relative error, optional dB, and optional degree bounds.
#[inline]
pub(crate) fn is_certified_full(
    rel_error: f64,
    err_db: Option<f64>,
    err_deg: Option<f64>,
    cfg: &ApproxConfig,
    regime_valid: bool,
) -> bool {
    if !regime_valid || !rel_error.is_finite() || rel_error > cfg.max_rel_error {
        return false;
    }
    if let (Some(limit), Some(db)) = (cfg.max_err_db, err_db) {
        if !db.is_finite() || db > limit {
            return false;
        }
    }
    if let (Some(limit), Some(deg)) = (cfg.max_err_deg, err_deg) {
        if !deg.is_finite() || deg > limit {
            return false;
        }
    }
    true
}

/// Evaluates whether an approximation meets both relative error and optional dB bounds.
#[inline]
pub(crate) fn is_certified(
    rel_error: f64,
    err_db: Option<f64>,
    cfg: &ApproxConfig,
    regime_valid: bool,
) -> bool {
    is_certified_full(rel_error, err_db, None, cfg, regime_valid)
}

/// Computes relative error `|approx - oracle| / max(|oracle|, floor)`.
#[inline]
pub(crate) fn rel_err_f64(approx: f64, oracle: f64) -> f64 {
    let denom = oracle.abs().max(approx.abs()).max(1e-300);
    (approx - oracle).abs() / denom
}

/// Computes magnitude error in dB `|20 * log10(|approx| / |oracle|)|`.
#[inline]
pub(crate) fn mag_err_db(approx: f64, oracle: f64) -> f64 {
    let a = approx.abs().max(1e-300);
    let o = oracle.abs().max(1e-300);
    20.0 * (a / o).log10().abs()
}

/// Computes power-ratio error in dB `|10 * log10(approx / oracle)|`.
#[inline]
pub(crate) fn psd_err_db(approx: f64, oracle: f64) -> f64 {
    let a = approx.abs().max(1e-300);
    let o = oracle.abs().max(1e-300);
    10.0 * (a / o).log10().abs()
}
