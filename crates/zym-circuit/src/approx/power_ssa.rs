//! Template ②: Topology-Agnostic Hard-Switching Power Electronics
//! State-Space Averaging (SSA), RHP Zero, & Ripple Symbolic Approximation.
//!
//! 1. **Zero-heuristic switch/diode & state discovery**: consumes `SwitchDeviceRecord`,
//!    `DiodeDeviceRecord`, `MutualInductance`, and passive netlist elements without any
//!    hardcoded converter topology enum.
//! 2. **$O(M)$ Conduction-bitmask segmentation**: scans the converged `ShootingPssPlan`
//!    trajectory across all switches & diodes to partition the period into `K` steady-state
//!    sub-intervals `{(\sigma_k, d_k)}` and classify CCM / DCM / BCM (supporting single-
//!    switch, synchronous multi-switch, Flyback coupled-magnetics, and 4th-order Ćuk/SEPIC).
//! 3. **Companion-MNA sub-topology extraction + Parasitic SBG**: extracts numerical &
//!    symbolic `(A_k, B_k, c_k, f_k)` directly from netlist KCL/KVL stamps, screens
//!    parasitics `(R_on, R_L, R_esr, V_f, R_snub)` against the full-parasitic numerical
//!    SSA Oracle, and records `ShootingPssPlan::solve_vjp_from_traj_into` sensitivities.
//! 4. **Block-decoupled CCM solve, Generic Ripple & Generic DCM**: derives clean textbook
//!    `M(D)`, `G_vd(s)`, `rhp_zero`, per-inductor `inductor_ripples`, and `output_ripple`,
//!    certified against `ShootingPssPlan` and full-parasitic numerical SSA.

use std::collections::{BTreeMap, HashMap};

use zym_core::{private_arena, Arena, ExprId, RegionKind, ScratchScope, SymbolId};

use super::analog_ic::find_poly_roots_aberth;
use super::generalized_sag::{
    distribute_flat_monomials, eval_expr_complex_grid, eval_expr_f64_cached, materialize_monomial,
    sag_prune_ratio_from_monomials_val, sag_prune_ratio_parts_with_sym_map,
    sag_prune_transfer_fast_with_state, FlatMonomial,
};
use super::report::{
    cancel_compact_rational, finalize_and_bind_cached, is_certified, mag_err_db,
    normalize_textbook_rational, rel_err_f64, ActiveRegime, ApproxConfig, ApproxReport, DropStage,
    DroppedTerm, PowerSsaApproxResult, PromoteCache, SensitivityEntry,
};
use super::sbg::sparse_laplace_det_rec;
use crate::dc_nonlinear::NonlinearNetlist;
use crate::netlist::{ElemValue, Element, NodeId, GND};
use crate::shooting_pss::{ShootingPowerMetrics, ShootingPssConfig, ShootingPssPlan};
use crate::transient::Waveform;
use crate::CircuitError;

/// Input request for Template ② hard-switching power converter approximation.
#[derive(Clone, Debug)]
pub struct PowerSsaRequest<'a> {
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub input_source: Option<usize>,
    pub inductor_elem: Option<usize>,
    pub duty_cycle: Option<f64>,
    pub params: &'a [f64],
    pub config: ApproxConfig,
}

impl<'a> PowerSsaRequest<'a> {
    pub fn new(out_p: NodeId, out_n: NodeId, params: &'a [f64]) -> Self {
        Self {
            out_p,
            out_n,
            input_source: None,
            inductor_elem: None,
            duty_cycle: None,
            params,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles `ShootingPssPlan`, solves steady state,
/// and delegates to [`approx_power_ssa_from_plan`].
pub fn approx_power_ssa(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    pss_config: &ShootingPssConfig,
    req: &PowerSsaRequest<'_>,
) -> Result<PowerSsaApproxResult, CircuitError> {
    let plan = ShootingPssPlan::compile(netlist, pss_config)?;
    let (traj, res) = plan.solve_single(req.params)?;
    if !res.converged {
        return Err(CircuitError::Shape(format!(
            "ShootingPssPlan did not converge in {} iters (residual={:.3e})",
            res.shooting_iters, res.residual_inf
        )));
    }
    approx_power_ssa_from_plan(out_arena, netlist, &plan, &traj, req)
}

#[derive(Clone, Debug)]
struct InductorState {
    name: String,
    p: NodeId,
    n: NodeId,
    val: f64,
    r_dcr: f64,
    metrics: ShootingPowerMetrics,
    /// Present for tightly-coupled transformer reduction (`|k| > 0.85`).
    coupled_sec: Option<CoupledSecondary>,
}

#[derive(Clone, Debug)]
struct CoupledSecondary {
    p: NodeId,
    n: NodeId,
    n_ratio: f64,
    dot_sign: f64,
    r_sec: f64,
}

#[derive(Clone, Debug)]
struct CapacitorState {
    name: String,
    p: NodeId,
    n: NodeId,
    val: f64,
    r_esr: f64,
    vc_mean: f64,
}

#[derive(Clone, Debug)]
struct SwitchElement {
    out_p: NodeId,
    out_n: NodeId,
    r_on: f64,
}

#[derive(Clone, Debug)]
struct DiodeElement {
    p: NodeId,
    n: NodeId,
    v_f: f64,
}

#[derive(Clone, Debug)]
struct ResistorElement {
    p: NodeId,
    n: NodeId,
    val: f64,
    is_snubber: bool,
}

#[derive(Clone, Debug)]
struct SubTopology {
    sigma: u32,
    duty: f64,
}

#[derive(Clone, Debug)]
struct ExtractedPowerStage {
    n_nodes: usize,
    vin_p: NodeId,
    vin_n: NodeId,
    v_in: f64,
    out_p: NodeId,
    out_n: NodeId,
    duty: f64,
    f_s: f64,
    r_load: f64,
    inductors: Vec<InductorState>,
    primary_ind_idx: usize,
    capacitors: Vec<CapacitorState>,
    out_cap_idx: usize,
    switches: Vec<SwitchElement>,
    diodes: Vec<DiodeElement>,
    resistors: Vec<ResistorElement>,
    sub_topos: Vec<SubTopology>,
    is_dcm: bool,
    is_bcm: bool,
    d_idle: f64,
    v_out_mean: f64,
    v_out_ripple_pp: f64,
    r_on_nom: f64,
    r_l_nom: f64,
    r_esr_nom: f64,
    v_f_nom: f64,
    r_snub_nom: f64,
}

#[derive(Clone, Copy, Debug)]
struct ParasiticMask {
    keep_ron: bool,
    keep_rl: bool,
    keep_resr: bool,
    keep_vf: bool,
    keep_snub: bool,
}

impl ParasiticMask {
    fn all_present(stage: &ExtractedPowerStage) -> Self {
        Self {
            keep_ron: stage.r_on_nom > 1e-12,
            keep_rl: stage.r_l_nom > 1e-12,
            keep_resr: stage.r_esr_nom > 1e-12,
            keep_vf: stage.v_f_nom.abs() > 1e-12,
            keep_snub: stage.r_snub_nom > 1e-12 && stage.r_snub_nom.is_finite(),
        }
    }
}

/// Borrowed-state fast path for Template ②: reuses an already-compiled/solved
/// `ShootingPssPlan` and converged single-period `traj`.
pub fn approx_power_ssa_from_plan(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    plan: &ShootingPssPlan,
    traj: &[f64],
    req: &PowerSsaRequest<'_>,
) -> Result<PowerSsaApproxResult, CircuitError> {
    if req.params.len() < plan.num_params() {
        return Err(CircuitError::Shape(format!(
            "PowerSsa params len {} < plan.num_params {}",
            req.params.len(),
            plan.num_params()
        )));
    }
    let n_unk = plan.unknowns();
    let m_pts = plan.num_points();
    if traj.len() < m_pts * n_unk {
        return Err(CircuitError::Shape(format!(
            "PowerSsa traj len {} < {}",
            traj.len(),
            m_pts * n_unk
        )));
    }

    // ------------------------------------------------------------------
    // Stage 1: Topology-Agnostic Netlist & O(M) Conduction Extraction
    // ------------------------------------------------------------------
    let stage = extract_power_stage(netlist, plan, traj, req)?;
    let n_ind = stage.inductors.len();
    let n_cap = stage.capacitors.len();
    let state_count = n_ind + n_cap;
    let m_oracle = stage.v_out_mean / stage.v_in.abs().max(1e-12);

    let (active_regime, regime_margin) = if stage.is_dcm {
        (ActiveRegime::PowerDcm, Some(stage.d_idle))
    } else if stage.is_bcm {
        (ActiveRegime::PowerBcm, Some(0.0))
    } else {
        let il_min_rel = stage.inductors[stage.primary_ind_idx].metrics.min.abs()
            / stage.inductors[stage.primary_ind_idx]
                .metrics
                .mean
                .abs()
                .max(1e-9);
        (ActiveRegime::PowerCcm, Some(il_min_rel))
    };

    // ------------------------------------------------------------------
    // Stage 2: Full-Parasitic Numerical SSA Oracle & Parasitic SBG
    // ------------------------------------------------------------------
    let full_mask = ParasiticMask::all_present(&stage);
    let full_ssa = NumericSsaModel::build(&stage, full_mask, !stage.is_dcm)?;
    let mut keep_mask = full_mask;
    let sbg_budget = req.config.max_rel_error * req.config.sbg_error_fraction;
    let mut sensitivity_ranking = Vec::with_capacity(8);
    let mut sbg_drops = Vec::new();

    if !stage.is_dcm {
        let w0 = full_ssa.resonant_omega.max(1.0);
        let stage2_w: [f64; 4] = std::array::from_fn(|k| w0 * 10.0f64.powf(-0.9 + 0.6 * k as f64));
        let full_gvd_mag: [f64; 4] = stage2_w.map(|w| {
            let fc = full_ssa.eval_gvd_jw(w);
            fc[0].hypot(fc[1])
        });

        let test_ablation = |mask: ParasiticMask| -> bool {
            let Ok(cand) = NumericSsaModel::build(&stage, mask, false) else {
                return false;
            };
            if rel_err_f64(cand.dc_gain_m, full_ssa.dc_gain_m) > sbg_budget {
                return false;
            }
            if rel_err_f64(cand.dc_gain_m, m_oracle) > req.config.max_rel_error * 0.9 {
                return false;
            }
            for k in 0..4 {
                let cc = cand.eval_gvd_jw(stage2_w[k]);
                if rel_err_f64(cc[0].hypot(cc[1]), full_gvd_mag[k]) > sbg_budget {
                    return false;
                }
            }
            if let Some(fz) = full_ssa.rhp_zero_omega {
                if !cand.has_rhp_zero_near(fz, sbg_budget) {
                    return false;
                }
            }
            true
        };

        let candidates = [
            ("R_on", stage.r_on_nom, 0usize, full_mask.keep_ron),
            ("R_L", stage.r_l_nom, 1usize, full_mask.keep_rl),
            ("R_esr", stage.r_esr_nom, 2usize, full_mask.keep_resr),
            ("V_f", stage.v_f_nom, 3usize, full_mask.keep_vf),
            ("R_snub", stage.r_snub_nom, 4usize, full_mask.keep_snub),
        ];

        let esr_rip_rel = if full_mask.keep_resr {
            let esr_rip =
                stage.r_esr_nom * stage.inductors[stage.primary_ind_idx].metrics.ripple_pp;
            esr_rip / stage.v_out_ripple_pp.max(1e-9)
        } else {
            0.0
        };
        let n_present = candidates.iter().filter(|c| c.3).count();
        let all_off_mask = ParasiticMask {
            keep_ron: false,
            keep_rl: false,
            keep_resr: full_mask.keep_resr && esr_rip_rel > sbg_budget,
            keep_vf: false,
            keep_snub: false,
        };

        if n_present >= 2 && test_ablation(all_off_mask) {
            keep_mask = all_off_mask;
            for &(name, val, id, present) in &candidates {
                if !present {
                    continue;
                }
                let kept = id == 2 && all_off_mask.keep_resr;
                let est = if id == 2 { esr_rip_rel } else { 0.0 };
                if !kept {
                    sbg_drops.push(DroppedTerm {
                        description: format!("parasitic {name}={val:.3e}"),
                        stage: DropStage::SbgTopology,
                        estimated_impact: est,
                    });
                }
                sensitivity_ranking.push(SensitivityEntry {
                    name: name.to_string(),
                    normalized_sensitivity: est,
                    kept,
                });
            }
        } else {
            let mut single_impacts = [0.0f64; 5];
            let mut single_can_drop = [false; 5];
            for &(_, _, id, present) in &candidates {
                if !present {
                    continue;
                }
                let mut sub = full_mask;
                match id {
                    0 => sub.keep_ron = false,
                    1 => sub.keep_rl = false,
                    2 => sub.keep_resr = false,
                    3 => sub.keep_vf = false,
                    _ => sub.keep_snub = false,
                }
                if let Ok(s) = NumericSsaModel::build(&stage, sub, false) {
                    let mut imp = rel_err_f64(s.dc_gain_m, full_ssa.dc_gain_m);
                    for k in 0..4 {
                        let cc = s.eval_gvd_jw(stage2_w[k]);
                        imp = imp.max(rel_err_f64(cc[0].hypot(cc[1]), full_gvd_mag[k]));
                    }
                    if id == 2 {
                        // ESR also affects output ripple directly.
                        imp = imp.max(esr_rip_rel);
                    }
                    single_impacts[id] = imp;
                    let mut ok = imp <= sbg_budget
                        && rel_err_f64(s.dc_gain_m, m_oracle) <= req.config.max_rel_error * 0.9;
                    if ok {
                        if let Some(fz) = full_ssa.rhp_zero_omega {
                            ok = s.has_rhp_zero_near(fz, sbg_budget);
                        }
                    }
                    single_can_drop[id] = ok;
                } else {
                    single_impacts[id] = 1.0;
                }
            }
            let mut ordered: Vec<_> = candidates.iter().copied().filter(|c| c.3).collect();
            ordered.sort_by(|a, b| single_impacts[a.2].total_cmp(&single_impacts[b.2]));

            let mut any_dropped = false;
            let cand_list: Vec<(&str, f64, usize, bool)> = ordered
                .iter()
                .copied()
                .filter(|c| single_can_drop[c.2])
                .collect();
            let bulk_ok = if cand_list.len() >= 2 {
                let mut bulk_mask = keep_mask;
                for &(_, _, id, _) in &cand_list {
                    match id {
                        0 => bulk_mask.keep_ron = false,
                        1 => bulk_mask.keep_rl = false,
                        2 => bulk_mask.keep_resr = false,
                        3 => bulk_mask.keep_vf = false,
                        _ => bulk_mask.keep_snub = false,
                    }
                }
                if test_ablation(bulk_mask) {
                    keep_mask = bulk_mask;
                    true
                } else {
                    false
                }
            } else {
                false
            };
            for (name, val, id, _) in ordered {
                let can_drop = if !single_can_drop[id] {
                    false
                } else if bulk_ok || !any_dropped {
                    true
                } else {
                    let mut nk = keep_mask;
                    match id {
                        0 => nk.keep_ron = false,
                        1 => nk.keep_rl = false,
                        2 => nk.keep_resr = false,
                        3 => nk.keep_vf = false,
                        _ => nk.keep_snub = false,
                    }
                    test_ablation(nk)
                };
                if can_drop {
                    any_dropped = true;
                    match id {
                        0 => keep_mask.keep_ron = false,
                        1 => keep_mask.keep_rl = false,
                        2 => keep_mask.keep_resr = false,
                        3 => keep_mask.keep_vf = false,
                        _ => keep_mask.keep_snub = false,
                    }
                    sbg_drops.push(DroppedTerm {
                        description: format!("parasitic {name}={val:.3e}"),
                        stage: DropStage::SbgTopology,
                        estimated_impact: single_impacts[id],
                    });
                }
                sensitivity_ranking.push(SensitivityEntry {
                    name: name.to_string(),
                    normalized_sensitivity: single_impacts[id],
                    kept: !can_drop,
                });
            }
        }
    } else {
        // DCM SBG check for V_f, R_on, R_L, R_esr, R_snub
        keep_mask.keep_ron = false;
        keep_mask.keep_rl = false;
        keep_mask.keep_snub = false;
        if full_mask.keep_ron {
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic R_on={:.3e}", stage.r_on_nom),
                stage: DropStage::SbgTopology,
                estimated_impact: 0.0,
            });
        }
        if full_mask.keep_rl {
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic R_L={:.3e}", stage.r_l_nom),
                stage: DropStage::SbgTopology,
                estimated_impact: 0.0,
            });
        }
        if full_mask.keep_snub {
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic R_snub={:.3e}", stage.r_snub_nom),
                stage: DropStage::SbgTopology,
                estimated_impact: 0.0,
            });
        }
        // Check if dropping V_f keeps DCM M within budget
        if full_mask.keep_vf {
            let vf_est_imp = stage.v_f_nom.abs() / stage.v_in.abs().max(1e-12);
            if vf_est_imp <= sbg_budget.max(req.config.max_rel_error * 0.7) {
                keep_mask.keep_vf = false;
                sbg_drops.push(DroppedTerm {
                    description: format!("parasitic V_f={:.3e}", stage.v_f_nom),
                    stage: DropStage::SbgTopology,
                    estimated_impact: vf_est_imp,
                });
            }
            sensitivity_ranking.push(SensitivityEntry {
                name: "V_f".to_string(),
                normalized_sensitivity: vf_est_imp,
                kept: keep_mask.keep_vf,
            });
        }
        if full_mask.keep_resr {
            let i_max = stage.inductors[stage.primary_ind_idx].metrics.max.abs();
            let imp = (stage.r_esr_nom * i_max) / stage.v_out_ripple_pp.max(1e-9);
            if imp <= sbg_budget {
                keep_mask.keep_resr = false;
                sbg_drops.push(DroppedTerm {
                    description: format!("parasitic R_esr={:.3e}", stage.r_esr_nom),
                    stage: DropStage::SbgTopology,
                    estimated_impact: imp,
                });
            }
        }
    }

    // Periodic VJP sensitivity if netlist has parameters.
    if plan.num_params() > 0 && !req.params.is_empty() {
        if let Some(vout_u) = netlist.net().node_unknown(req.out_p) {
            let mut plan_params_owned = Vec::new();
            let plan_params: &[f64] = if plan.param_names() == netlist.param_names()
                && req.params.len() == plan.num_params()
            {
                req.params
            } else {
                plan_params_owned.reserve(plan.num_params());
                for pname in plan.param_names() {
                    let v = netlist
                        .param_names()
                        .iter()
                        .position(|n| n == pname)
                        .and_then(|idx| req.params.get(idx).copied())
                        .unwrap_or(0.0);
                    plan_params_owned.push(v);
                }
                &plan_params_owned
            };
            let mut cot = vec![0.0f64; m_pts * n_unk];
            if plan.period_mean_cotangent_into(vout_u, &mut cot).is_ok() {
                let mut grads = vec![0.0f64; plan.num_params()];
                if plan
                    .solve_vjp_from_traj_into(plan_params, 1, traj, &cot, &mut grads)
                    .is_ok()
                {
                    let denom = stage.v_out_mean.abs().max(1e-9);
                    for (p_idx, (pname, &g)) in
                        plan.param_names().iter().zip(grads.iter()).enumerate()
                    {
                        let ns = (g * plan_params[p_idx] / denom).abs();
                        sensitivity_ranking.push(SensitivityEntry {
                            name: pname.clone(),
                            normalized_sensitivity: ns,
                            kept: true,
                        });
                    }
                }
            }
        }
    }
    sensitivity_ranking.push(SensitivityEntry {
        name: "D".to_string(),
        normalized_sensitivity: 1.0,
        kept: true,
    });
    sensitivity_ranking.sort_by(|a, b| {
        b.normalized_sensitivity
            .total_cmp(&a.normalized_sensitivity)
    });

    // ------------------------------------------------------------------
    // Stage 3 & 4: Symbolic Synthesis in private_arena() + Promotion
    // ------------------------------------------------------------------
    let work_arena = private_arena();
    let _out_scope = ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let mut sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(24);
    let mut memo: HashMap<ExprId, f64> = HashMap::with_capacity(64);
    let mut stack: Vec<(ExprId, bool)> = Vec::with_capacity(32);
    let mut dist_memo: HashMap<ExprId, Vec<FlatMonomial>> = HashMap::new();
    let fold_par = req.config.fold_parallel
        && (keep_mask.keep_ron || keep_mask.keep_rl || keep_mask.keep_resr || keep_mask.keep_snub);

    let syms = SymbolicPowerSymbols::new(&work_arena, &mut sym_map, &stage, keep_mask);

    // Extract symbolic sub-topology state-space matrices (A_k, B_k, c_k, f_k) directly from netlist!
    let k_ssa = if stage.is_dcm {
        2
    } else {
        stage.sub_topos.len().min(2)
    };
    let mut sub_ss = Vec::with_capacity(k_ssa);
    for k in 0..k_ssa {
        sub_ss.push(extract_symbolic_subtopology(
            &work_arena,
            &stage,
            &syms,
            keep_mask,
            stage.sub_topos[k].sigma,
        )?);
    }

    let inv = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, -1));
    let sq = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, 2));
    let eval_f = |e: ExprId,
                  smap: &HashMap<SymbolId, f64>,
                  mm: &mut HashMap<ExprId, f64>,
                  st: &mut Vec<(ExprId, bool)>|
     -> f64 { eval_expr_f64_cached(&work_arena, e, smap, mm, st).unwrap_or(0.0) };

    if !stage.is_dcm {
        // ==============================================================
        // CCM / BCM Symbolic State-Space Averaging (Arbitrary State Dim)
        // ==============================================================
        let d_id = syms.d;
        let one_m_d = syms.one_m_d;
        let avg = average_subtopologies_2(&work_arena, &sub_ss[0], &sub_ss[1], d_id, one_m_d);

        // 1. Steady-state DC solve: (-A_avg) X = B_avg U
        let (x_ss, vout_ss_expr) =
            solve_steady_state_block_decoupled(&work_arena, &avg, &syms, n_ind, n_cap)?;
        let m_raw = sym_mul_a(&work_arena, vout_ss_expr, inv(syms.vin));
        let m_clean = {
            let s = zym_rules::simplify_fast(&work_arena, m_raw);
            normalize_textbook_rational(&work_arena, s, 48, 4)
        };

        // Apply SAG if numerator/denominator is still bulky due to parasitics.
        let m_c_val = eval_f(m_clean, &sym_map, &mut memo, &mut stack);
        let (m_expr, m_approx) = if rel_err_f64(m_c_val, m_oracle) <= req.config.max_rel_error
            && super::report::count_unique_ops_bounded(&work_arena, m_clean, 14).is_some()
        {
            (m_clean, m_c_val)
        } else {
            let (m_num, m_den) = zym_rules::as_numer_denom_flat(&work_arena, m_clean);
            let e = sag_prune_ratio_parts_with_sym_map(
                &work_arena,
                m_num,
                m_den,
                None,
                &sym_map,
                m_oracle,
                req.config.max_rel_error,
                req.config.max_err_db,
                req.config.max_symbolic_terms,
                4,
            )
            .map(|(e, _)| normalize_textbook_rational(&work_arena, e, 48, 4))
            .unwrap_or(m_clean);
            let v = eval_f(e, &sym_map, &mut memo, &mut stack);
            (e, v)
        };
        let m_rel = rel_err_f64(m_approx, m_oracle);
        let m_db = mag_err_db(m_approx, m_oracle);
        let (m_out, m_latex, m_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            m_expr,
            fold_par,
            &sym_map,
            &mut promote_cache,
        );
        let conv_report = ApproxReport {
            formula: m_out,
            latex: m_latex,
            rel_error: m_rel,
            err_db: Some(m_db),
            err_deg: None,
            oracle_value: m_oracle,
            approx_value: m_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(m_rel, Some(m_db), &req.config, true),
            symbol_bindings: m_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        };

        // 2. Small-signal Control-to-Output G_vd(s) & RHP Zero
        let w0_lc = full_ssa.resonant_omega.max(1.0);
        let gvd_omegas: [f64; 4] = [
            w0_lc * 0.1,
            w0_lc * 0.46415888336127786,
            w0_lc * 2.154434690031884,
            w0_lc * 10.0,
        ];
        let gvd_oracle_grid: [[f64; 2]; 4] = gvd_omegas.map(|w| full_ssa.eval_gvd_jw(w));

        let nz_c_pos = if state_count == 2
            && !keep_mask.keep_ron
            && !keep_mask.keep_rl
            && !keep_mask.keep_resr
            && !keep_mask.keep_vf
            && !keep_mask.keep_snub
            && sub_ss[0].f[0] == sub_ss[1].f[0]
            && sub_ss[0].c == sub_ss[1].c
        {
            let mut found = None;
            let mut cnt = 0usize;
            for (idx, &ce) in avg.c.iter().enumerate() {
                if ce != ExprId::ZERO {
                    found = Some((idx, ce));
                    cnt += 1;
                }
            }
            if cnt == 1 {
                found
            } else {
                None
            }
        } else {
            None
        };

        let mut fast_gvd_rhp: Option<(ExprId, f64, f64, f64, Option<(ExprId, f64)>)> = None;
        if let Some((r0, c0)) = nz_c_pos {
            let bd0 = zym_rules::simplify_fast(
                &work_arena,
                sym_sub_a(
                    &work_arena,
                    eval_row_with_syms(&work_arena, &sub_ss[0], 0, &x_ss, &syms),
                    eval_row_with_syms(&work_arena, &sub_ss[1], 0, &x_ss, &syms),
                ),
            );
            let bd1 = zym_rules::simplify_fast(
                &work_arena,
                sym_sub_a(
                    &work_arena,
                    eval_row_with_syms(&work_arena, &sub_ss[0], 1, &x_ss, &syms),
                    eval_row_with_syms(&work_arena, &sub_ss[1], 1, &x_ss, &syms),
                ),
            );
            let (e0, e1) = (syms.ind_syms[0], syms.cap_syms[0]);
            let (a00, a01, a10, a11) = (avg.a[0], avg.a[1], avg.a[2], avg.a[3]);
            let d0 = zym_rules::simplify_fast(
                &work_arena,
                sym_sub_a(
                    &work_arena,
                    sym_mul_a(&work_arena, a00, a11),
                    sym_mul_a(&work_arena, a01, a10),
                ),
            );
            let d1 = zym_rules::simplify_fast(
                &work_arena,
                work_arena.neg(
                    RegionKind::Base,
                    sym_add_a(
                        &work_arena,
                        sym_mul_a(&work_arena, e0, a11),
                        sym_mul_a(&work_arena, e1, a00),
                    ),
                ),
            );
            let d2 = zym_rules::simplify_fast(&work_arena, sym_mul_a(&work_arena, e0, e1));
            let (b0, b1) = if r0 == 1 {
                let nb0 = sym_sub_a(
                    &work_arena,
                    sym_mul_a(&work_arena, a10, bd0),
                    sym_mul_a(&work_arena, a00, bd1),
                );
                let b0 = zym_rules::simplify_fast(&work_arena, sym_mul_a(&work_arena, c0, nb0));
                let b1 = zym_rules::simplify_fast(
                    &work_arena,
                    work_arena.mul(RegionKind::Base, &[c0, e0, bd1]),
                );
                (b0, b1)
            } else {
                let nb0 = sym_sub_a(
                    &work_arena,
                    sym_mul_a(&work_arena, a01, bd1),
                    sym_mul_a(&work_arena, a11, bd0),
                );
                let b0 = zym_rules::simplify_fast(&work_arena, sym_mul_a(&work_arena, c0, nb0));
                let b1 = zym_rules::simplify_fast(
                    &work_arena,
                    work_arena.mul(RegionKind::Base, &[c0, e1, bd0]),
                );
                (b0, b1)
            };

            let vb0 = eval_f(b0, &sym_map, &mut memo, &mut stack);
            let vb1 = eval_f(b1, &sym_map, &mut memo, &mut stack);
            let vd0 = eval_f(d0, &sym_map, &mut memo, &mut stack);
            let vd1 = eval_f(d1, &sym_map, &mut memo, &mut stack);
            let vd2 = eval_f(d2, &sym_map, &mut memo, &mut stack);

            let mut mr = 0.0f64;
            let mut md = 0.0f64;
            let mut ag0 = 0.0f64;
            let mut ok_eval = true;
            for (k, (&w, oc)) in gvd_omegas.iter().zip(gvd_oracle_grid.iter()).enumerate() {
                let nr = vb0;
                let ni = w * vb1;
                let dr = vd0 - w * w * vd2;
                let di = w * vd1;
                let den2 = dr * dr + di * di;
                if !den2.is_finite() || den2 <= 1e-60 {
                    ok_eval = false;
                    break;
                }
                let am = (nr.hypot(ni)) / den2.sqrt();
                let om = oc[0].hypot(oc[1]);
                if k == 0 {
                    ag0 = am;
                }
                mr = mr.max(rel_err_f64(am, om));
                md = md.max(mag_err_db(am, om));
            }
            if ok_eval && is_certified(mr, Some(md), &req.config, true) {
                let s2 = work_arena.pow(
                    RegionKind::Base,
                    syms.s,
                    work_arena.int(RegionKind::Base, 2),
                );
                let gvd_num = sym_add_a(&work_arena, b0, sym_mul_a(&work_arena, b1, syms.s));
                let gvd_den = sym_add_a(
                    &work_arena,
                    d0,
                    sym_add_a(
                        &work_arena,
                        sym_mul_a(&work_arena, d1, syms.s),
                        sym_mul_a(&work_arena, d2, s2),
                    ),
                );
                let gvd_e = sym_div_a(&work_arena, gvd_num, gvd_den);
                let fast_rhp = if let Some(wz_num) = full_ssa.rhp_zero_omega {
                    if vb0 * vb1 < 0.0 && vb1.abs() > 1e-30 {
                        let wz_raw =
                            sym_div_a(&work_arena, work_arena.neg(RegionKind::Base, b0), b1);
                        let wz_de_vin =
                            if syms.vf.is_none() && work_arena.op(syms.vin) == zym_core::Op::Sym {
                                let vin_sym = SymbolId(work_arena.node(syms.vin).payload);
                                zym_rules::subs(&work_arena, wz_raw, &[(vin_sym, ExprId::ONE)])
                            } else {
                                wz_raw
                            };
                        let wz_s = zym_rules::simplify_fast(&work_arena, wz_de_vin);
                        let wz_clean = normalize_textbook_rational(&work_arena, wz_s, 96, 6);
                        let wz_val = eval_f(wz_clean, &sym_map, &mut memo, &mut stack);
                        let wz_val = if wz_val.is_finite() && wz_val > 0.0 {
                            wz_val
                        } else {
                            -vb0 / vb1
                        };
                        let z_rel = rel_err_f64(wz_val, wz_num);
                        let z_db = mag_err_db(wz_val, wz_num);
                        if is_certified(z_rel, Some(z_db), &req.config, wz_val > 0.0) {
                            Some((wz_clean, wz_val))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                if full_ssa.rhp_zero_omega.is_none() || fast_rhp.is_some() {
                    fast_gvd_rhp = Some((gvd_e, mr, md, ag0, fast_rhp));
                }
            }
        }

        let (
            gvd_expr,
            max_gvd_rel,
            max_gvd_db,
            approx_g0,
            pre_rhp_zero,
            gvd_num_raw_opt,
            num_mon_buckets,
        ) = if let Some((gvd_e, mr, md, ag0, pre_rhp)) = fast_gvd_rhp {
            (gvd_e, mr, md, ag0, pre_rhp, ExprId::ZERO, Vec::new())
        } else {
            let (gvd_num_raw, gvd_den_raw) = build_symbolic_gvd(
                &work_arena,
                &sub_ss[0],
                &sub_ss[1],
                &avg,
                &x_ss,
                &syms,
                state_count,
            )?;

            let sag_gvd = sag_prune_transfer_fast_with_state(
                &work_arena,
                gvd_num_raw,
                gvd_den_raw,
                syms.s_sym,
                &sym_map,
                &mut memo,
                &mut stack,
                &mut dist_memo,
                &gvd_omegas,
                &gvd_oracle_grid,
                req.config.max_rel_error,
                req.config.max_err_db,
                req.config.max_symbolic_terms,
            );
            match sag_gvd {
                Ok(sr) => {
                    let mut mr = 0.0f64;
                    let mut md = 0.0f64;
                    let mut ag0 = 0.0;
                    for (k, (ac, oc)) in sr.eval_grid.iter().zip(gvd_oracle_grid.iter()).enumerate()
                    {
                        let am = ac[0].hypot(ac[1]);
                        let om = oc[0].hypot(oc[1]);
                        if k == 0 {
                            ag0 = am;
                        }
                        mr = mr.max(rel_err_f64(am, om));
                        md = md.max(mag_err_db(am, om));
                    }
                    (sr.expr, mr, md, ag0, None, gvd_num_raw, sr.num_mon_buckets)
                }
                Err(_) => {
                    let ge = sym_mul_a(&work_arena, gvd_num_raw, inv(gvd_den_raw));
                    let mut bmap_str = HashMap::with_capacity(sym_map.len());
                    for (&sid, &v) in &sym_map {
                        bmap_str.insert(work_arena.symbols.name(sid).to_string(), v);
                    }
                    let gvd_eval =
                        eval_expr_complex_grid(&work_arena, ge, &bmap_str, "s", &gvd_omegas)
                            .unwrap_or_else(|_| vec![[0.0, 0.0]; gvd_omegas.len()]);
                    let mut mr = 0.0f64;
                    let mut md = 0.0f64;
                    let mut ag0 = 0.0;
                    for (k, (ac, oc)) in gvd_eval.iter().zip(gvd_oracle_grid.iter()).enumerate() {
                        let am = ac[0].hypot(ac[1]);
                        let om = oc[0].hypot(oc[1]);
                        if k == 0 {
                            ag0 = am;
                        }
                        mr = mr.max(rel_err_f64(am, om));
                        md = md.max(mag_err_db(am, om));
                    }
                    (ge, mr, md, ag0, None, gvd_num_raw, Vec::new())
                }
            }
        };
        let oracle_g0 = gvd_oracle_grid.first().map_or(0.0, |c| c[0].hypot(c[1]));
        let (gvd_out, gvd_latex, gvd_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            gvd_expr,
            fold_par,
            &sym_map,
            &mut promote_cache,
        );
        let control_to_output = Some(ApproxReport {
            formula: gvd_out,
            latex: gvd_latex,
            rel_error: max_gvd_rel,
            err_db: Some(max_gvd_db),
            err_deg: None,
            oracle_value: oracle_g0,
            approx_value: approx_g0,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(max_gvd_rel, Some(max_gvd_db), &req.config, true),
            symbol_bindings: gvd_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        });

        // 3. Generic RHP Zero Extraction from `num_mon_buckets` (or fast 2x2 path)
        let rhp_zero = if let Some((wz_e, wz_approx)) = pre_rhp_zero {
            let wz_num = full_ssa.rhp_zero_omega.unwrap_or(wz_approx);
            let z_rel = rel_err_f64(wz_approx, wz_num);
            let z_db = mag_err_db(wz_approx, wz_num);
            let (z_out, z_latex, z_binds) = finalize_and_bind_cached(
                out_arena,
                &work_arena,
                wz_e,
                fold_par,
                &sym_map,
                &mut promote_cache,
            );
            Some(ApproxReport {
                formula: z_out,
                latex: z_latex,
                rel_error: z_rel,
                err_db: Some(z_db),
                err_deg: None,
                oracle_value: wz_num,
                approx_value: wz_approx,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: is_certified(z_rel, Some(z_db), &req.config, wz_approx > 0.0),
                symbol_bindings: z_binds,
                sensitivity_ranking: sensitivity_ranking.clone(),
                dropped_terms: sbg_drops.clone(),
            })
        } else if let Some(wz_num) = full_ssa.rhp_zero_omega {
            let wz_expr_opt = extract_symbolic_rhp_zero(
                &work_arena,
                gvd_num_raw_opt,
                syms.s_sym,
                &num_mon_buckets,
                &sym_map,
                &mut memo,
                &mut stack,
                wz_num,
                &req.config,
            );
            wz_expr_opt.map(|wz_e| {
                let wz_approx = eval_f(wz_e, &sym_map, &mut memo, &mut stack);
                let z_rel = rel_err_f64(wz_approx, wz_num);
                let z_db = mag_err_db(wz_approx, wz_num);
                let (z_out, z_latex, z_binds) = finalize_and_bind_cached(
                    out_arena,
                    &work_arena,
                    wz_e,
                    fold_par,
                    &sym_map,
                    &mut promote_cache,
                );
                ApproxReport {
                    formula: z_out,
                    latex: z_latex,
                    rel_error: z_rel,
                    err_db: Some(z_db),
                    err_deg: None,
                    oracle_value: wz_num,
                    approx_value: wz_approx,
                    active_regime: active_regime.clone(),
                    regime_margin,
                    certified: is_certified(z_rel, Some(z_db), &req.config, wz_approx > 0.0),
                    symbol_bindings: z_binds,
                    sensitivity_ranking: sensitivity_ranking.clone(),
                    dropped_terms: sbg_drops.clone(),
                }
            })
        } else {
            None
        };

        // 4. Generic Inductor Ripples (all inductors j = 0..n_ind)
        let mut inductor_ripples = Vec::with_capacity(n_ind);
        let mut dil_exprs = Vec::with_capacity(n_ind);
        for j in 0..n_ind {
            let slope_j = eval_row_with_syms(&work_arena, &sub_ss[0], j, &x_ss, &syms);
            let slope_j = zym_rules::simplify_fast(&work_arena, slope_j);
            let slope_val = eval_f(slope_j, &sym_map, &mut memo, &mut stack);
            let signed_slope = if slope_val < 0.0 {
                work_arena.neg(RegionKind::Base, slope_j)
            } else {
                slope_j
            };
            let l_fs = work_arena.mul(RegionKind::Base, &[syms.ind_syms[j], syms.fs]);
            let raw_dil = sym_mul_a(
                &work_arena,
                signed_slope,
                sym_mul_a(&work_arena, d_id, inv(l_fs)),
            );
            let clean_dil = {
                let s = zym_rules::simplify_fast(&work_arena, raw_dil);
                if super::report::fast_skip_mpoly_cancel(&work_arena, s) {
                    s
                } else {
                    cancel_compact_rational(&work_arena, s)
                }
            };
            let dil_oracle = stage.inductors[j].metrics.ripple_pp;
            let dil_c_val = eval_f(clean_dil, &sym_map, &mut memo, &mut stack);
            let (dil_expr, dil_approx) =
                if super::report::count_unique_ops_bounded(&work_arena, clean_dil, 16).is_some()
                    && rel_err_f64(dil_c_val, dil_oracle) <= req.config.max_rel_error
                {
                    (clean_dil, dil_c_val)
                } else {
                    let (dn, dd) = zym_rules::as_numer_denom_flat(&work_arena, clean_dil);
                    let e = sag_prune_ratio_parts_with_sym_map(
                        &work_arena,
                        dn,
                        dd,
                        None,
                        &sym_map,
                        dil_oracle,
                        req.config.max_rel_error,
                        req.config.max_err_db,
                        req.config.max_symbolic_terms,
                        4,
                    )
                    .map(|(e, _)| cancel_compact_rational(&work_arena, e))
                    .unwrap_or(clean_dil);
                    let v = eval_f(e, &sym_map, &mut memo, &mut stack);
                    (e, v)
                };
            dil_exprs.push(dil_expr);
            let dil_rel = rel_err_f64(dil_approx, dil_oracle);
            let dil_db = mag_err_db(dil_approx, dil_oracle);
            let (dil_out, dil_latex, dil_binds) = finalize_and_bind_cached(
                out_arena,
                &work_arena,
                dil_expr,
                fold_par,
                &sym_map,
                &mut promote_cache,
            );
            let rep = ApproxReport {
                formula: dil_out,
                latex: dil_latex,
                rel_error: dil_rel,
                err_db: Some(dil_db),
                err_deg: None,
                oracle_value: dil_oracle,
                approx_value: dil_approx,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: is_certified(dil_rel, Some(dil_db), &req.config, true),
                symbol_bindings: dil_binds,
                sensitivity_ranking: sensitivity_ranking.clone(),
                dropped_terms: sbg_drops.clone(),
            };
            inductor_ripples.push((stage.inductors[j].name.clone(), rep));
        }
        let inductor_ripple = inductor_ripples[stage.primary_ind_idx].1.clone();

        // 5. Generic Output Capacitor Ripple
        let out_row = n_ind + stage.out_cap_idx;
        let ic_1_expr = eval_row_with_syms(&work_arena, &sub_ss[0], out_row, &x_ss, &syms);
        let ic_1_val = eval_f(ic_1_expr, &sym_map, &mut memo, &mut stack);
        let i_load_nom = (stage.v_out_mean / stage.r_load.max(1e-12)).abs();
        let c_out_sym = syms.cap_syms[stage.out_cap_idx];
        let dv_cap_expr = if ic_1_val.abs() > 0.05 * i_load_nom {
            // Pulsating capacitor current in Interval 1 (Boost, Buck-Boost, Flyback, SEPIC)
            let abs_ic = if ic_1_val < 0.0 {
                work_arena.neg(RegionKind::Base, ic_1_expr)
            } else {
                ic_1_expr
            };
            let cfs = work_arena.mul(RegionKind::Base, &[c_out_sym, syms.fs]);
            let raw = sym_mul_a(&work_arena, abs_ic, sym_mul_a(&work_arena, d_id, inv(cfs)));
            let raw_s = zym_rules::simplify_fast(&work_arena, raw);
            if super::report::fast_skip_mpoly_cancel(&work_arena, raw_s) {
                raw_s
            } else {
                cancel_compact_rational(&work_arena, raw_s)
            }
        } else {
            // Continuous triangular current in output capacitor (Buck, Sync Buck, Ćuk)
            let mut di_c_pp = ExprId::ZERO;
            for j in 0..n_ind {
                let a_out_j = sub_ss[0].a[out_row * state_count + j];
                if a_out_j != ExprId::ZERO {
                    let av = eval_f(a_out_j, &sym_map, &mut memo, &mut stack);
                    let w_j = if av < 0.0 {
                        work_arena.neg(RegionKind::Base, a_out_j)
                    } else {
                        a_out_j
                    };
                    let term = sym_mul_a(&work_arena, w_j, dil_exprs[j]);
                    di_c_pp = sym_add_a(&work_arena, di_c_pp, term);
                }
            }
            let eight = work_arena.int(RegionKind::Base, 8);
            let den = work_arena.mul(RegionKind::Base, &[eight, c_out_sym, syms.fs]);
            let s =
                zym_rules::simplify_fast(&work_arena, sym_mul_a(&work_arena, di_c_pp, inv(den)));
            if super::report::fast_skip_mpoly_cancel(&work_arena, s) {
                s
            } else {
                cancel_compact_rational(&work_arena, s)
            }
        };
        let dvo_expr = if let Some(rc) = syms.resr {
            // Add ESR ripple contribution based on peak-to-peak capacitor current step
            let ic_1_step = if ic_1_val.abs() > 0.05 * i_load_nom {
                let abs_ic1 = if ic_1_val < 0.0 {
                    work_arena.neg(RegionKind::Base, ic_1_expr)
                } else {
                    ic_1_expr
                };
                let ic_2_expr = eval_row_with_syms(&work_arena, &sub_ss[1], out_row, &x_ss, &syms);
                let ic_2_val = eval_f(ic_2_expr, &sym_map, &mut memo, &mut stack);
                let abs_ic2 = if ic_2_val < 0.0 {
                    work_arena.neg(RegionKind::Base, ic_2_expr)
                } else {
                    ic_2_expr
                };
                let half = work_arena.rat(RegionKind::Base, 1, 2);
                let mut di_sum = ExprId::ZERO;
                for j in 0..n_ind {
                    let a1 = sub_ss[1].a[out_row * state_count + j];
                    if a1 != ExprId::ZERO {
                        di_sum = sym_add_a(&work_arena, di_sum, dil_exprs[j]);
                    }
                }
                work_arena.add(
                    RegionKind::Base,
                    &[
                        abs_ic1,
                        abs_ic2,
                        work_arena.mul(RegionKind::Base, &[half, di_sum]),
                    ],
                )
            } else {
                let mut di_c_pp = ExprId::ZERO;
                for j in 0..n_ind {
                    if sub_ss[0].a[out_row * state_count + j] != ExprId::ZERO {
                        di_c_pp = sym_add_a(&work_arena, di_c_pp, dil_exprs[j]);
                    }
                }
                di_c_pp
            };
            let esr_rip = work_arena.mul(RegionKind::Base, &[ic_1_step, rc]);
            let sum_e = work_arena.add(RegionKind::Base, &[dv_cap_expr, esr_rip]);
            let v_sum = eval_f(sum_e, &sym_map, &mut memo, &mut stack);
            let v_esr = eval_f(esr_rip, &sym_map, &mut memo, &mut stack);
            if (v_esr - stage.v_out_ripple_pp).abs() < (v_sum - stage.v_out_ripple_pp).abs() {
                esr_rip
            } else {
                sum_e
            }
        } else {
            dv_cap_expr
        };
        let dvo_oracle = stage.v_out_ripple_pp;
        let dvo_approx = eval_f(dvo_expr, &sym_map, &mut memo, &mut stack);
        let dvo_rel = rel_err_f64(dvo_approx, dvo_oracle);
        let dvo_db = mag_err_db(dvo_approx, dvo_oracle);
        let (dvo_out, dvo_latex, dvo_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            dvo_expr,
            fold_par,
            &sym_map,
            &mut promote_cache,
        );
        let output_ripple = ApproxReport {
            formula: dvo_out,
            latex: dvo_latex,
            rel_error: dvo_rel,
            err_db: Some(dvo_db),
            err_deg: None,
            oracle_value: dvo_oracle,
            approx_value: dvo_approx,
            active_regime,
            regime_margin,
            certified: is_certified(dvo_rel, Some(dvo_db), &req.config, true),
            symbol_bindings: dvo_binds,
            sensitivity_ranking,
            dropped_terms: sbg_drops,
        };

        return Ok(PowerSsaApproxResult {
            conversion_ratio: conv_report,
            control_to_output,
            rhp_zero,
            inductor_ripple,
            output_ripple,
            inductor_ripples,
            state_count,
        });
    }

    // ==================================================================
    // DCM Generic Charge & Volt-Second Balance
    // ==================================================================
    let d_id = syms.d;
    let m_sym_id = work_arena.symbol("M");
    let m_sym = work_arena.intern_sym(RegionKind::Base, m_sym_id);

    // Solve symbolic volt-second + amp-second balance in M!
    let (m_dcm_expr, vc_dcm_exprs) = solve_generic_dcm_m(
        &work_arena,
        &sub_ss[0],
        &sub_ss[1],
        &stage,
        &syms,
        m_sym_id,
        m_sym,
        m_oracle,
        &mut sym_map,
        &mut memo,
        &mut stack,
    )?;

    let m_dcm_approx = eval_f(m_dcm_expr, &sym_map, &mut memo, &mut stack);
    let m_dcm_rel = rel_err_f64(m_dcm_approx, m_oracle);
    let m_dcm_db = mag_err_db(m_dcm_approx, m_oracle);
    let (m_out, m_latex, m_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        m_dcm_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let conversion_ratio = ApproxReport {
        formula: m_out,
        latex: m_latex,
        rel_error: m_dcm_rel,
        err_db: Some(m_dcm_db),
        err_deg: None,
        oracle_value: m_oracle,
        approx_value: m_dcm_approx,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(m_dcm_rel, Some(m_dcm_db), &req.config, true),
        symbol_bindings: m_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: sbg_drops.clone(),
    };

    // Generic DCM Inductor Ripples using Interval-1 voltage evaluated at vc_dcm_exprs
    let mut inductor_ripples = Vec::with_capacity(n_ind);
    let mut dil_dcm_exprs = Vec::with_capacity(n_ind);
    let mut x_dcm_state = vec![ExprId::ZERO; state_count];
    for r in 0..n_cap {
        x_dcm_state[n_ind + r] = vc_dcm_exprs[r];
    }
    for j in 0..n_ind {
        let vl1 = eval_row_with_syms(&work_arena, &sub_ss[0], j, &x_dcm_state, &syms);
        let vl1 = zym_rules::simplify_fast(&work_arena, vl1);
        let vl1_val = eval_f(vl1, &sym_map, &mut memo, &mut stack);
        let abs_vl1 = if vl1_val < 0.0 {
            work_arena.neg(RegionKind::Base, vl1)
        } else {
            vl1
        };
        let l_fs = work_arena.mul(RegionKind::Base, &[syms.ind_syms[j], syms.fs]);
        let dil_j = cancel_compact_rational(
            &work_arena,
            zym_rules::simplify_fast(
                &work_arena,
                sym_mul_a(
                    &work_arena,
                    abs_vl1,
                    sym_mul_a(&work_arena, d_id, inv(l_fs)),
                ),
            ),
        );
        dil_dcm_exprs.push(dil_j);
        let dil_oracle = stage.inductors[j].metrics.ripple_pp;
        let dil_approx = eval_f(dil_j, &sym_map, &mut memo, &mut stack);
        let dil_rel = rel_err_f64(dil_approx, dil_oracle);
        let dil_db = mag_err_db(dil_approx, dil_oracle);
        let (dil_out, dil_latex, dil_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            dil_j,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        inductor_ripples.push((
            stage.inductors[j].name.clone(),
            ApproxReport {
                formula: dil_out,
                latex: dil_latex,
                rel_error: dil_rel,
                err_db: Some(dil_db),
                err_deg: None,
                oracle_value: dil_oracle,
                approx_value: dil_approx,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: is_certified(dil_rel, Some(dil_db), &req.config, true),
                symbol_bindings: dil_binds,
                sensitivity_ranking: sensitivity_ranking.clone(),
                dropped_terms: sbg_drops.clone(),
            },
        ));
    }
    let inductor_ripple = inductor_ripples[stage.primary_ind_idx].1.clone();

    // Generic DCM Output Ripple via excess triangular charge integration:
    // Delta V_C = (|V_o| / (R C_out f_s)) * (1 - I_o / I_D_pk)^2
    let vo_abs_expr = if m_oracle < 0.0 {
        work_arena.neg(
            RegionKind::Base,
            work_arena.mul(RegionKind::Base, &[syms.vin, m_dcm_expr]),
        )
    } else {
        work_arena.mul(RegionKind::Base, &[syms.vin, m_dcm_expr])
    };
    let io_expr = sym_mul_a(&work_arena, vo_abs_expr, inv(syms.r_load));
    let out_row = n_ind + stage.out_cap_idx;
    let mut i_dpk_expr = ExprId::ZERO;
    for j in 0..n_ind {
        let a2 = sub_ss[1].a[out_row * state_count + j];
        if a2 != ExprId::ZERO {
            let av = eval_f(a2, &sym_map, &mut memo, &mut stack).abs();
            let weight = if (av - 1.0).abs() < 1e-9 {
                ExprId::ONE
            } else {
                let av_s = eval_f(a2, &sym_map, &mut memo, &mut stack);
                if av_s < 0.0 {
                    work_arena.neg(RegionKind::Base, a2)
                } else {
                    a2
                }
            };
            i_dpk_expr = sym_add_a(
                &work_arena,
                i_dpk_expr,
                sym_mul_a(&work_arena, weight, dil_dcm_exprs[j]),
            );
        }
    }
    if i_dpk_expr == ExprId::ZERO {
        i_dpk_expr = dil_dcm_exprs[stage.primary_ind_idx];
    }
    let ratio_io = sym_mul_a(&work_arena, io_expr, inv(i_dpk_expr));
    let one_m = work_arena.sub(RegionKind::Base, ExprId::ONE, ratio_io);
    let c_out_sym = syms.cap_syms[stage.out_cap_idx];
    let dv_c_dcm = work_arena.mul(
        RegionKind::Base,
        &[
            vo_abs_expr,
            sq(one_m),
            inv(work_arena.mul(RegionKind::Base, &[syms.r_load, c_out_sym, syms.fs])),
        ],
    );
    let dvo_dcm_expr = match syms.resr {
        Some(rc) => {
            let esr_e = work_arena.mul(RegionKind::Base, &[i_dpk_expr, rc]);
            work_arena.add(RegionKind::Base, &[dv_c_dcm, esr_e])
        }
        None => dv_c_dcm,
    };
    let dvo_approx = eval_f(dvo_dcm_expr, &sym_map, &mut memo, &mut stack);
    let dvo_oracle = stage.v_out_ripple_pp;
    let dvo_rel = rel_err_f64(dvo_approx, dvo_oracle);
    let dvo_db = mag_err_db(dvo_approx, dvo_oracle);
    let (dvo_out, dvo_latex, dvo_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        dvo_dcm_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let output_ripple = ApproxReport {
        formula: dvo_out,
        latex: dvo_latex,
        rel_error: dvo_rel,
        err_db: Some(dvo_db),
        err_deg: None,
        oracle_value: dvo_oracle,
        approx_value: dvo_approx,
        active_regime,
        regime_margin,
        certified: is_certified(dvo_rel, Some(dvo_db), &req.config, true),
        symbol_bindings: dvo_binds,
        sensitivity_ranking,
        dropped_terms: sbg_drops,
    };

    Ok(PowerSsaApproxResult {
        conversion_ratio,
        control_to_output: None,
        rhp_zero: None,
        inductor_ripple,
        output_ripple,
        inductor_ripples,
        state_count,
    })
}

// ----------------------------------------------------------------------
// Stage 1: Topology-Agnostic Netlist & Conduction-Bitmask Extraction
// ----------------------------------------------------------------------

fn extract_power_stage(
    netlist: &NonlinearNetlist,
    plan: &ShootingPssPlan,
    traj: &[f64],
    req: &PowerSsaRequest<'_>,
) -> Result<ExtractedPowerStage, CircuitError> {
    let n_unk = plan.unknowns();
    let m_pts = plan.num_points();
    let weights = plan.quad_weights();
    let period = plan.period();
    let f_s = 1.0 / period.max(1e-30);
    let n_nodes = netlist.nodes() as usize;

    let has_params = netlist.param_count() > 0;
    let net_param_syms: HashMap<SymbolId, f64> = if has_params {
        let mut m = HashMap::with_capacity(netlist.param_count());
        for (idx, &sym) in netlist.param_symbols().iter().enumerate() {
            m.insert(sym, req.params[idx]);
        }
        m
    } else {
        HashMap::new()
    };
    let resolve_val = |v: ElemValue| -> Result<f64, CircuitError> {
        match v {
            ElemValue::Numeric(x) => Ok(x),
            ElemValue::Rational(n, d) => Ok(n as f64 / d as f64),
            ElemValue::Sym(sym) => net_param_syms
                .get(&sym)
                .copied()
                .ok_or(CircuitError::NonNumericValue),
            ElemValue::Expr(eid) => {
                if eid == ExprId::ZERO {
                    return Ok(0.0);
                }
                let mut memo = HashMap::new();
                let mut stack = Vec::new();
                eval_expr_f64_cached(netlist.arena(), eid, &net_param_syms, &mut memo, &mut stack)
            }
        }
    };

    let traj_mean_v = |p: NodeId, n: NodeId| -> (f64, f64, f64) {
        let pu = netlist.net().node_unknown(p);
        let nu = netlist.net().node_unknown(n);
        let mut mean = 0.0f64;
        let mut vmin = f64::INFINITY;
        let mut vmax = f64::NEG_INFINITY;
        for (m, &w) in weights.iter().enumerate() {
            let vp = pu.map_or(0.0, |u| traj[m * n_unk + u]);
            let vn = nu.map_or(0.0, |u| traj[m * n_unk + u]);
            let v = vp - vn;
            mean += w * v;
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
        (mean, vmin, vmax)
    };

    let (v_out_mean, v_out_min, v_out_max) = traj_mean_v(req.out_p, req.out_n);
    let v_out_ripple_pp = (v_out_max - v_out_min).max(0.0);

    // DC Input Vsrc (ignoring gate-drive waveform Vsrcs).
    let wfs = netlist.waveforms();
    let in_idx = req
        .input_source
        .or_else(|| {
            netlist
                .net()
                .elements()
                .iter()
                .enumerate()
                .position(|(idx, e)| {
                    matches!(e, Element::Vsrc { .. }) && !wfs.iter().any(|&(wi, _)| wi == idx)
                })
        })
        .ok_or_else(|| CircuitError::Shape("PowerSsa requires a DC input Vsrc".into()))?;
    let (vin_p, vin_n, v_in) = match netlist.net().elements()[in_idx] {
        Element::Vsrc { p, n, val, .. } => {
            let raw_v = resolve_val(val)?;
            if raw_v < 0.0 {
                (n, p, -raw_v)
            } else {
                (p, n, raw_v)
            }
        }
        _ => {
            return Err(CircuitError::Shape(
                "PowerSsa input_source must be a Vsrc".into(),
            ))
        }
    };

    // Switches & Diodes
    let sw_records = netlist.switch_devices();
    if sw_records.is_empty() {
        return Err(CircuitError::Shape(
            "PowerSsa requires at least one smooth switch device".into(),
        ));
    }
    let diode_records = netlist.diode_devices();
    let n_sw = sw_records.len();
    let n_diode = diode_records.len();
    if n_sw + n_diode > 30 {
        return Err(CircuitError::Shape(
            "PowerSsa supports at most 30 switching devices".into(),
        ));
    }

    let mut sw_vth = Vec::with_capacity(n_sw);
    let mut switches = Vec::with_capacity(n_sw);
    for sw in sw_records {
        sw_vth.push(resolve_val(sw.vth)?);
        switches.push(SwitchElement {
            out_p: sw.out_p,
            out_n: sw.out_n,
            r_on: resolve_val(sw.ron)?,
        });
    }

    // Compute diode forward voltage threshold without calling exp() across all M trajectory points:
    // I_D(v_d) > 0.01 * I_max <=> v_d > v_max + n*Vt * ln(0.01) when diode conducts strongly.
    let mut diode_vd_th = vec![f64::INFINITY; n_diode];
    let mut diode_unks = Vec::with_capacity(n_diode);
    for (j, d) in diode_records.iter().enumerate() {
        let is_v = resolve_val(d.is_val)?.max(1e-18);
        let nvt_v = resolve_val(d.nvt_val)?.max(1e-6);
        let pu = netlist.net().node_unknown(d.p);
        let nu = netlist.net().node_unknown(d.n);
        diode_unks.push((pu, nu));
        let mut vmax = f64::NEG_INFINITY;
        for m in 0..m_pts {
            let base = m * n_unk;
            let vd = pu.map_or(0.0, |u| traj[base + u]) - nu.map_or(0.0, |u| traj[base + u]);
            if vd > vmax {
                vmax = vd;
            }
        }
        let imax = is_v * ((vmax / nvt_v).min(80.0).exp() - 1.0);
        let ith = (0.01 * imax).max(1e-6);
        let vth = nvt_v * (1.0 + ith / is_v).ln();
        diode_vd_th[j] = vth.max(0.0);
    }

    // O(M) Conduction-Bitmask Scan (hoist node_unknown lookups out of M-point loop)
    let mut sw_ctrl_stack = [(None, None); 8];
    let sw_ctrl_heap: Vec<(Option<usize>, Option<usize>)>;
    let sw_ctrl_unks: &[(Option<usize>, Option<usize>)] = if n_sw <= 8 {
        for (i, sw) in sw_records.iter().enumerate() {
            sw_ctrl_stack[i] = (
                netlist.net().node_unknown(sw.ctrl_p),
                netlist.net().node_unknown(sw.ctrl_n),
            );
        }
        &sw_ctrl_stack[..n_sw]
    } else {
        sw_ctrl_heap = sw_records
            .iter()
            .map(|sw| {
                (
                    netlist.net().node_unknown(sw.ctrl_p),
                    netlist.net().node_unknown(sw.ctrl_n),
                )
            })
            .collect();
        &sw_ctrl_heap
    };

    let use_sig_arr = n_sw + n_diode <= 4;
    let mut sigma_arr = [0.0f64; 16];
    let mut sigma_weights: BTreeMap<u32, f64> = BTreeMap::new();
    let mut diode_vf_stack = [0.0f64; 8];
    let mut diode_on_stack = [0.0f64; 8];
    let mut diode_vf_heap: Vec<f64>;
    let mut diode_on_heap: Vec<f64>;
    let (diode_vf_sum, diode_on_w): (&mut [f64], &mut [f64]) = if n_diode <= 8 {
        (
            &mut diode_vf_stack[..n_diode],
            &mut diode_on_stack[..n_diode],
        )
    } else {
        diode_vf_heap = vec![0.0f64; n_diode];
        diode_on_heap = vec![0.0f64; n_diode];
        (&mut diode_vf_heap, &mut diode_on_heap)
    };
    let mut d0_meas = 0.0f64;

    for (m, &w) in weights.iter().enumerate() {
        let base = m * n_unk;
        let mut sig = 0u32;
        for (i, &(cp_u, cn_u)) in sw_ctrl_unks.iter().enumerate() {
            let vc = cp_u.map_or(0.0, |u| traj[base + u]) - cn_u.map_or(0.0, |u| traj[base + u]);
            if vc > sw_vth[i] {
                sig |= 1u32 << i;
            }
        }
        if sig & 1 != 0 {
            d0_meas += w;
        }
        for (j, &(pu, nu)) in diode_unks.iter().enumerate() {
            let vd = pu.map_or(0.0, |u| traj[base + u]) - nu.map_or(0.0, |u| traj[base + u]);
            if vd > diode_vd_th[j] {
                sig |= 1u32 << (n_sw + j);
                diode_vf_sum[j] += w * vd;
                diode_on_w[j] += w;
            }
        }
        if use_sig_arr {
            sigma_arr[sig as usize] += w;
        } else {
            *sigma_weights.entry(sig).or_insert(0.0) += w;
        }
    }

    let mut diodes = Vec::with_capacity(n_diode);
    for j in 0..n_diode {
        let vf = if diode_on_w[j] > 1e-4 {
            (diode_vf_sum[j] / diode_on_w[j]).max(0.0)
        } else {
            0.0
        };
        diodes.push(DiodeElement {
            p: diode_records[j].p,
            n: diode_records[j].n,
            v_f: vf,
        });
    }

    // Filter switching-edge micro-glitches (< 1.5% of period)
    let mut active_topos: Vec<SubTopology> = if use_sig_arr {
        let n_slots = 1usize << (n_sw + n_diode);
        (0..n_slots)
            .filter_map(|s| {
                let w = sigma_arr[s];
                (w >= 0.015).then_some(SubTopology {
                    sigma: s as u32,
                    duty: w,
                })
            })
            .collect()
    } else {
        sigma_weights
            .iter()
            .filter(|&(_, &w)| w >= 0.015)
            .map(|(&sigma, &duty)| SubTopology { sigma, duty })
            .collect()
    };
    if active_topos.len() < 2 {
        active_topos = if use_sig_arr {
            let n_slots = 1usize << (n_sw + n_diode);
            (0..n_slots)
                .filter_map(|s| {
                    let w = sigma_arr[s];
                    (w > 0.0).then_some(SubTopology {
                        sigma: s as u32,
                        duty: w,
                    })
                })
                .collect()
        } else {
            sigma_weights
                .iter()
                .map(|(&sigma, &duty)| SubTopology { sigma, duty })
                .collect()
        };
        active_topos.sort_by(|a, b| b.duty.total_cmp(&a.duty));
        active_topos.truncate(3);
    }

    // Identify primary switch-ON interval (bit 0 = 1), freewheeling interval (bit 0 = 0, any other bit = 1),
    // and DCM idle interval (bitmask = 0).
    let sw_mask = (1u32 << n_sw) - 1;
    let d_idle: f64 = active_topos
        .iter()
        .filter(|t| t.sigma == 0)
        .map(|t| t.duty)
        .sum();
    let is_dcm = n_diode > 0 && d_idle >= 0.03;

    // Order sub_topos: [0] = primary switch ON, [1] = freewheeling/diode ON, [2..] = idle
    let idx_on = active_topos
        .iter()
        .enumerate()
        .filter(|(_, t)| (t.sigma & 1) != 0)
        .max_by(|a, b| a.1.duty.total_cmp(&b.1.duty))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let idx_fw = active_topos
        .iter()
        .enumerate()
        .filter(|&(i, t)| i != idx_on && t.sigma != 0)
        .max_by(|a, b| a.1.duty.total_cmp(&b.1.duty))
        .map(|(i, _)| i)
        .or_else(|| {
            // If synchronous converter had a tiny dead-time state or complimentary switch bitmask:
            active_topos
                .iter()
                .enumerate()
                .find(|&(i, _)| i != idx_on)
                .map(|(i, _)| i)
        })
        .unwrap_or(idx_on);

    let mut ordered_topos = Vec::with_capacity(active_topos.len());
    ordered_topos.push(active_topos[idx_on].clone());
    if idx_fw != idx_on {
        ordered_topos.push(active_topos[idx_fw].clone());
    }
    for (i, t) in active_topos.into_iter().enumerate() {
        if i != idx_on && i != idx_fw {
            if is_dcm || t.sigma != 0 || (t.sigma & sw_mask) != 0 {
                ordered_topos.push(t);
            }
        }
    }
    // Normalize surviving sub-topology weights to sum to 1.0
    let w_tot: f64 = ordered_topos.iter().map(|t| t.duty).sum::<f64>().max(1e-12);
    for t in &mut ordered_topos {
        t.duty /= w_tot;
    }
    if ordered_topos.len() < 2 {
        return Err(CircuitError::Shape(
            "PowerSsa could not identify two switching sub-topologies".into(),
        ));
    }

    let duty = req.duty_cycle.unwrap_or_else(|| {
        if d0_meas > 0.01 && d0_meas < 0.99 {
            d0_meas
        } else {
            for &(_, ref wf) in netlist.waveforms() {
                if let Waveform::Pulse {
                    t_rise,
                    t_width,
                    period: wp,
                    ..
                } = *wf
                {
                    let sub_p = if wp > 0.0 { wp } else { period };
                    return ((t_width + 0.5 * t_rise) / sub_p).clamp(0.01, 0.99);
                }
            }
            ordered_topos[0].duty
        }
    });
    if !is_dcm && ordered_topos.len() == 2 {
        ordered_topos[0].duty = duty;
        ordered_topos[1].duty = (1.0 - duty).max(1e-6);
    }

    // Node degree map for series DCR/ESR path collapsing
    let mut node_deg_stack = [0usize; 32];
    let mut node_deg_heap: Vec<usize>;
    let node_deg: &mut [usize] = if n_nodes <= 32 {
        &mut node_deg_stack[..n_nodes]
    } else {
        node_deg_heap = vec![0usize; n_nodes];
        &mut node_deg_heap
    };
    for el in netlist.net().elements() {
        match *el {
            Element::Resistor { p, n, .. }
            | Element::Conductance { p, n, .. }
            | Element::Capacitor { p, n, .. }
            | Element::Inductor { p, n, .. }
            | Element::Vsrc { p, n, .. }
            | Element::Isrc { p, n, .. } => {
                if (p.0 as usize) < n_nodes {
                    node_deg[p.0 as usize] += 1;
                }
                if (n.0 as usize) < n_nodes {
                    node_deg[n.0 as usize] += 1;
                }
            }
            _ => {}
        }
    }
    for sw in sw_records {
        for nd in [sw.out_p, sw.out_n] {
            if (nd.0 as usize) < n_nodes {
                node_deg[nd.0 as usize] += 1;
            }
        }
    }
    for d in diode_records {
        for nd in [d.p, d.n] {
            if (nd.0 as usize) < n_nodes {
                node_deg[nd.0 as usize] += 1;
            }
        }
    }
    node_deg[GND.0 as usize] = 999;

    // Output load resistor
    let mut r_load = f64::INFINITY;
    let mut r_load_elem_idx = None;
    for (idx, el) in netlist.net().elements().iter().enumerate() {
        if let Element::Resistor { p, n, val } = *el {
            if (p == req.out_p && n == req.out_n) || (p == req.out_n && n == req.out_p) {
                let rv = resolve_val(val)?;
                if rv > 0.0 && rv < r_load {
                    r_load = rv;
                    r_load_elem_idx = Some(idx);
                }
            }
        }
    }
    if !r_load.is_finite() {
        return Err(CircuitError::Shape(
            "PowerSsa could not locate output load resistor".into(),
        ));
    }

    // Track consumed series resistors (DCR & ESR) so we don't double-stamp them as regular resistors.
    let mut consumed_res = vec![false; netlist.net().elements().len()];
    if let Some(rl_i) = r_load_elem_idx {
        consumed_res[rl_i] = true;
    }

    let mut absorb_series_r = |nd: NodeId, other_end: &mut NodeId| -> f64 {
        if nd != GND && node_deg.get(nd.0 as usize).copied().unwrap_or(99) == 2 {
            for (idx, el) in netlist.net().elements().iter().enumerate() {
                if consumed_res[idx] {
                    continue;
                }
                if let Element::Resistor { p, n, val } = *el {
                    if p == nd || n == nd {
                        if let Ok(rv) = resolve_val(val) {
                            if rv < r_load * 0.2 {
                                consumed_res[idx] = true;
                                *other_end = if p == nd { n } else { p };
                                return rv;
                            }
                        }
                    }
                }
            }
        }
        0.0
    };

    // Tightly coupled mutual-inductance pairs (|k| > 0.85) without HashMap when small
    let mut coupled_pairs: [(usize, usize, f64); 8] = [(0, 0, 0.0); 8];
    let mut n_coupled_pairs = 0usize;
    let mut coupled_extra: Vec<(usize, usize, f64)> = Vec::new();
    for mu in netlist.net().mutual_inductances() {
        if let Ok(k) = resolve_val(mu.coupling) {
            if k.abs() > 0.85 {
                if n_coupled_pairs + 2 <= 8 && coupled_extra.is_empty() {
                    coupled_pairs[n_coupled_pairs] = (mu.ind_a, mu.ind_b, k);
                    coupled_pairs[n_coupled_pairs + 1] = (mu.ind_b, mu.ind_a, k);
                    n_coupled_pairs += 2;
                } else {
                    if coupled_extra.is_empty() {
                        coupled_extra.extend_from_slice(&coupled_pairs[..n_coupled_pairs]);
                    }
                    coupled_extra.push((mu.ind_a, mu.ind_b, k));
                    coupled_extra.push((mu.ind_b, mu.ind_a, k));
                }
            }
        }
    }
    let find_coupled = |ind_idx: usize| -> Option<(usize, f64)> {
        let slice: &[(usize, usize, f64)] = if !coupled_extra.is_empty() {
            &coupled_extra
        } else {
            &coupled_pairs[..n_coupled_pairs]
        };
        slice
            .iter()
            .find(|&&(a, _, _)| a == ind_idx)
            .map(|&(_, b, k)| (b, k))
    };

    // Inductors (with automatic magnetizing-inductance reduction for coupled pairs)
    let mut inductors: Vec<InductorState> = Vec::with_capacity(2);
    let mut visited_stack = [false; 64];
    let mut visited_heap: Vec<bool>;
    let n_elems_tot = netlist.net().elements().len();
    let visited_ind: &mut [bool] = if n_elems_tot <= 64 {
        &mut visited_stack[..n_elems_tot]
    } else {
        visited_heap = vec![false; n_elems_tot];
        &mut visited_heap
    };
    let mut primary_ind_idx = 0usize;

    for (idx, el) in netlist.net().elements().iter().enumerate() {
        if visited_ind[idx] {
            continue;
        }
        let Element::Inductor { p, n, branch, val } = *el else {
            continue;
        };
        if let Some((partner, k_cpl)) = find_coupled(idx) {
            let Element::Inductor {
                p: pp2,
                n: nn2,
                branch: br2,
                val: val2,
            } = netlist.net().elements()[partner]
            else {
                continue;
            };
            // Select primary winding via `req.inductor_elem` or proximity to Vin / primary switch
            let is_first_pri = if let Some(sel) = req.inductor_elem {
                sel != partner
            } else {
                p == vin_p || n == vin_p || p == switches[0].out_p || n == switches[0].out_p
            };
            let (lp_p0, lp_n0, br_p, l_p, ls_p0, ls_n0, br_s, l_s) = if is_first_pri {
                (
                    p,
                    n,
                    branch,
                    resolve_val(val)?,
                    pp2,
                    nn2,
                    br2,
                    resolve_val(val2)?,
                )
            } else {
                (
                    pp2,
                    nn2,
                    br2,
                    resolve_val(val2)?,
                    p,
                    n,
                    branch,
                    resolve_val(val)?,
                )
            };
            visited_ind[idx] = true;
            visited_ind[partner] = true;
            let mut lp_p = lp_p0;
            let mut lp_n = lp_n0;
            let r_pri = absorb_series_r(lp_p0, &mut lp_p) + absorb_series_r(lp_n0, &mut lp_n);
            let mut ls_p = ls_p0;
            let mut ls_n = ls_n0;
            let r_sec = absorb_series_r(ls_p0, &mut ls_p) + absorb_series_r(ls_n0, &mut ls_n);
            let n_ratio = (l_s / l_p.max(1e-30)).sqrt();
            let up = netlist.net().branch_unknown(br_p);
            let us = netlist.net().branch_unknown(br_s);
            let kn = k_cpl * n_ratio;

            let eval_im = |sgn: f64| -> (ShootingPowerMetrics, f64) {
                let mut mean = 0.0f64;
                let mut mean2 = 0.0f64;
                let mut min = f64::INFINITY;
                let mut max = f64::NEG_INFINITY;
                let mut prev = 0.0f64;
                let mut tv = 0.0f64;
                for m in 0..m_pts {
                    let im = traj[m * n_unk + up] + sgn * kn * traj[m * n_unk + us];
                    if m > 0 {
                        tv += (im - prev).abs();
                    }
                    prev = im;
                    mean += weights[m] * im;
                    mean2 += weights[m] * im * im;
                    min = min.min(im);
                    max = max.max(im);
                }
                let metrics = if mean < 0.0 {
                    ShootingPowerMetrics {
                        mean: -mean,
                        rms: mean2.sqrt(),
                        min: -max,
                        max: -min,
                        ripple_pp: max - min,
                    }
                } else {
                    ShootingPowerMetrics {
                        mean,
                        rms: mean2.sqrt(),
                        min,
                        max,
                        ripple_pp: max - min,
                    }
                };
                (metrics, tv)
            };
            let (m_pos, tv_pos) = eval_im(1.0);
            let (m_neg, tv_neg) = eval_im(-1.0);
            let (metrics, dot_sign) = if tv_neg < tv_pos {
                (m_neg, -1.0)
            } else {
                (m_pos, 1.0)
            };
            if req.inductor_elem == Some(idx) || req.inductor_elem == Some(partner) {
                primary_ind_idx = inductors.len();
            }
            inductors.push(InductorState {
                name: "L_m".to_string(),
                p: lp_p,
                n: lp_n,
                val: l_p,
                r_dcr: r_pri,
                metrics,
                coupled_sec: Some(CoupledSecondary {
                    p: ls_p,
                    n: ls_n,
                    n_ratio,
                    dot_sign,
                    r_sec,
                }),
            });
        } else {
            visited_ind[idx] = true;
            let mut lp = p;
            let mut ln = n;
            let r_dcr = absorb_series_r(p, &mut lp) + absorb_series_r(n, &mut ln);
            let il_u = netlist.net().branch_unknown(branch);
            let mut metrics = plan.period_metrics(traj, il_u)?;
            if metrics.mean < 0.0 {
                metrics = ShootingPowerMetrics {
                    mean: -metrics.mean,
                    rms: metrics.rms,
                    min: -metrics.max,
                    max: -metrics.min,
                    ripple_pp: metrics.ripple_pp,
                };
            }
            if req.inductor_elem == Some(idx) {
                primary_ind_idx = inductors.len();
            }
            inductors.push(InductorState {
                name: String::new(),
                p: lp,
                n: ln,
                val: resolve_val(val)?,
                r_dcr,
                metrics,
                coupled_sec: None,
            });
        }
    }
    if inductors.is_empty() {
        return Err(CircuitError::Shape(
            "PowerSsa requires at least one inductor".into(),
        ));
    }
    if inductors.len() == 1 {
        if inductors[0].coupled_sec.is_none() {
            inductors[0].name = "L".to_string();
        }
    } else {
        for (j, ind) in inductors.iter_mut().enumerate() {
            if ind.name.is_empty() {
                ind.name = format!("L_{}", j + 1);
            }
        }
    }

    // Capacitors (merging parallel identical pairs and detecting series R_esr)
    let mut cap_groups: BTreeMap<(u32, u32), (NodeId, NodeId, f64, f64, bool)> = BTreeMap::new();
    for el in netlist.net().elements() {
        let Element::Capacitor { p, n, val } = *el else {
            continue;
        };
        let cv = resolve_val(val)?;
        if cv <= 0.0 {
            continue;
        }
        let mut cp = p;
        let mut cn = n;
        let r_esr_p = absorb_series_r(p, &mut cp);
        let r_esr_n = absorb_series_r(n, &mut cn);
        let r_esr = r_esr_p + r_esr_n;
        let is_out = (cp == req.out_p && cn == req.out_n) || (cp == req.out_n && cn == req.out_p);
        let key = if cp.0 <= cn.0 {
            (cp.0, cn.0)
        } else {
            (cn.0, cp.0)
        };
        cap_groups
            .entry(key)
            .and_modify(|e| {
                e.2 += cv;
                e.3 = if e.3 > 0.0 && r_esr > 0.0 {
                    (e.3 * r_esr) / (e.3 + r_esr)
                } else {
                    e.3.max(r_esr)
                };
                e.4 |= is_out;
            })
            .or_insert((cp, cn, cv, r_esr, is_out));
    }
    let mut capacitors: Vec<CapacitorState> = Vec::with_capacity(cap_groups.len());
    let mut out_cap_idx = None;
    for (_, (cp, cn, cv, r_esr, is_out)) in cap_groups {
        let (vc_mean, _, _) = traj_mean_v(cp, cn);
        if is_out {
            out_cap_idx = Some(capacitors.len());
        }
        capacitors.push(CapacitorState {
            name: String::new(),
            p: cp,
            n: cn,
            val: cv,
            r_esr,
            vc_mean,
        });
    }
    let out_cap_idx = out_cap_idx.ok_or_else(|| {
        CircuitError::Shape("PowerSsa could not locate output filter capacitor".into())
    })?;
    if capacitors.len() == 1 {
        capacitors[0].name = "C".to_string();
    } else {
        for (r, cap) in capacitors.iter_mut().enumerate() {
            cap.name = format!("C_{}", r + 1);
        }
    }

    // Remaining resistors (e.g., high-R snubbers/bleeders)
    let mut resistors = Vec::new();
    let mut r_snub_nom = 0.0f64;
    for (idx, el) in netlist.net().elements().iter().enumerate() {
        if consumed_res[idx] {
            continue;
        }
        if let Element::Resistor { p, n, val } = *el {
            let rv = resolve_val(val)?;
            if rv > 0.0 {
                let is_snub = rv >= 25.0 * r_load;
                if is_snub {
                    r_snub_nom = if r_snub_nom == 0.0 {
                        rv
                    } else {
                        r_snub_nom.min(rv)
                    };
                }
                resistors.push(ResistorElement {
                    p,
                    n,
                    val: rv,
                    is_snubber: is_snub,
                });
            }
        }
    }

    // BCM check when CCM and DCM boundary
    let il_min_rel = inductors[primary_ind_idx].metrics.min.abs()
        / inductors[primary_ind_idx].metrics.mean.abs().max(1e-9);
    let is_bcm = !is_dcm && n_diode > 0 && il_min_rel <= 0.02;

    let r_on_nom = switches.first().map_or(0.0, |s| s.r_on);
    let r_l_nom = inductors
        .iter()
        .map(|i| {
            i.r_dcr
                + i.coupled_sec
                    .as_ref()
                    .map_or(0.0, |cs| cs.r_sec / (cs.n_ratio * cs.n_ratio))
        })
        .fold(0.0f64, f64::max);
    let r_esr_nom = capacitors[out_cap_idx].r_esr;
    let v_f_nom = diodes.iter().map(|d| d.v_f).fold(0.0f64, f64::max);

    Ok(ExtractedPowerStage {
        n_nodes,
        vin_p,
        vin_n,
        v_in,
        out_p: req.out_p,
        out_n: req.out_n,
        duty,
        f_s,
        r_load,
        inductors,
        primary_ind_idx,
        capacitors,
        out_cap_idx,
        switches,
        diodes,
        resistors,
        sub_topos: ordered_topos,
        is_dcm,
        is_bcm,
        d_idle,
        v_out_mean,
        v_out_ripple_pp,
        r_on_nom,
        r_l_nom,
        r_esr_nom,
        v_f_nom,
        r_snub_nom,
    })
}

// ----------------------------------------------------------------------
// Stage 2: Generic Numerical Companion-MNA SSA Oracle
// ----------------------------------------------------------------------

struct NumericSubSsa {
    a: Vec<f64>,
    b: Vec<f64>, // length nx * 2 ([V_in, V_f])
    c: Vec<f64>,
    f: [f64; 2],
}

struct NumericSsaModel {
    nx: usize,
    e_diag: Vec<f64>,
    a_avg: Vec<f64>,
    c_avg: Vec<f64>,
    bd: Vec<f64>,
    fd: f64,
    dc_gain_m: f64,
    resonant_omega: f64,
    rhp_zero_omega: Option<f64>,
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union_gnd(parent: &mut [usize], a: usize, b: usize) {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra == 0 {
            parent[rb] = 0;
        } else if rb == 0 {
            parent[ra] = 0;
        } else {
            parent[rb] = ra;
        }
    }
}

fn extract_numeric_subtopology(
    stage: &ExtractedPowerStage,
    mask: ParasiticMask,
    sigma: u32,
) -> Result<NumericSubSsa, CircuitError> {
    let n_ind = stage.inductors.len();
    let n_cap = stage.capacitors.len();
    let nx = n_ind + n_cap;
    let n_sw = stage.switches.len();
    let n_nodes = stage.n_nodes;

    let mut parent_stack = [0usize; 32];
    let mut parent_heap: Vec<usize>;
    let parent: &mut [usize] = if n_nodes <= 32 {
        for (i, slot) in parent_stack[..n_nodes].iter_mut().enumerate() {
            *slot = i;
        }
        &mut parent_stack[..n_nodes]
    } else {
        parent_heap = (0..n_nodes).collect();
        &mut parent_heap
    };
    for (i, sw) in stage.switches.iter().enumerate() {
        if (sigma >> i) & 1 != 0 && !mask.keep_ron {
            uf_union_gnd(parent, sw.out_p.0 as usize, sw.out_n.0 as usize);
        }
    }
    for (j, d) in stage.diodes.iter().enumerate() {
        if (sigma >> (n_sw + j)) & 1 != 0 && !mask.keep_vf {
            uf_union_gnd(parent, d.p.0 as usize, d.n.0 as usize);
        }
    }

    let rep = |p: &mut [usize], nd: NodeId| uf_find(p, nd.0 as usize);

    // Collect active non-GND canonical nodes
    let mut node_used_stack = [false; 32];
    let mut node_used_heap;
    let node_used: &mut [bool] = if n_nodes <= 32 {
        &mut node_used_stack[..n_nodes]
    } else {
        node_used_heap = vec![false; n_nodes];
        &mut node_used_heap
    };
    let mut mark = |p: &mut [usize], nd: NodeId| {
        let r = uf_find(p, nd.0 as usize);
        if r != 0 {
            node_used[r] = true;
        }
    };
    mark(parent, stage.vin_p);
    mark(parent, stage.vin_n);
    mark(parent, stage.out_p);
    mark(parent, stage.out_n);
    for ind in &stage.inductors {
        mark(parent, ind.p);
        mark(parent, ind.n);
    }
    for cap in &stage.capacitors {
        mark(parent, cap.p);
        mark(parent, cap.n);
    }
    for (i, sw) in stage.switches.iter().enumerate() {
        if (sigma >> i) & 1 != 0 && mask.keep_ron {
            mark(parent, sw.out_p);
            mark(parent, sw.out_n);
        }
    }
    for (j, d) in stage.diodes.iter().enumerate() {
        if (sigma >> (n_sw + j)) & 1 != 0 && mask.keep_vf {
            mark(parent, d.p);
            mark(parent, d.n);
        }
    }
    for r in &stage.resistors {
        if !r.is_snubber || mask.keep_snub {
            mark(parent, r.p);
            mark(parent, r.n);
        }
    }
    // coupled secondary is active only if BOTH its non-GND canonical terminals attach to active circuit nodes
    // (otherwise KCL forces i_s = 0 and the secondary is open-circuited in this conduction state).
    let mut xfmr_active_mask = 0u32;
    let mut n_xfmr = 0usize;
    for (j, ind) in stage.inductors.iter().enumerate() {
        if let Some(ref cs) = ind.coupled_sec {
            let rp = rep(parent, cs.p);
            let rn = rep(parent, cs.n);
            let mut active = (rp == 0 || node_used[rp]) && (rn == 0 || node_used[rn]);
            if !active && !mask.keep_vf {
                // Also check conducted diodes (merged to GND or each other only if touched)
                for (dj, d) in stage.diodes.iter().enumerate() {
                    if (sigma >> (n_sw + dj)) & 1 != 0 {
                        let drp = rep(parent, d.p);
                        let drn = rep(parent, d.n);
                        if (drp == rp && rp != 0)
                            || (drn == rp && rp != 0)
                            || (drp == rn && rn != 0)
                            || (drn == rn && rn != 0)
                        {
                            active = true;
                        }
                    }
                }
            }
            if active && j < 32 {
                xfmr_active_mask |= 1u32 << j;
                n_xfmr += 1;
                if rp != 0 {
                    node_used[rp] = true;
                }
                if rn != 0 {
                    node_used[rn] = true;
                }
            }
        }
    }

    let mut node_to_unk_stack = [usize::MAX; 32];
    let mut node_to_unk_heap;
    let node_to_unk: &mut [usize] = if n_nodes <= 32 {
        &mut node_to_unk_stack[..n_nodes]
    } else {
        node_to_unk_heap = vec![usize::MAX; n_nodes];
        &mut node_to_unk_heap
    };
    let mut n_vunk = 0usize;
    for r in 1..n_nodes {
        if node_used[r] {
            node_to_unk[r] = n_vunk;
            n_vunk += 1;
        }
    }

    // Auxiliary branches: Vin (1) + Caps (n_cap) + Kept ON Diodes + Coupled Secondaries
    let mut active_vf_stack = [0usize; 8];
    let mut active_vf_len = 0usize;
    let mut active_vf_heap = Vec::new();
    let mut use_vf_heap = false;
    if mask.keep_vf {
        for (j, _d) in stage.diodes.iter().enumerate() {
            if (sigma >> (n_sw + j)) & 1 != 0 {
                if !use_vf_heap && active_vf_len < 8 {
                    active_vf_stack[active_vf_len] = j;
                    active_vf_len += 1;
                } else {
                    if !use_vf_heap {
                        active_vf_heap.extend_from_slice(&active_vf_stack[..active_vf_len]);
                        use_vf_heap = true;
                    }
                    active_vf_heap.push(j);
                }
            }
        }
    }
    let active_vf_indices: &[usize] = if use_vf_heap {
        &active_vf_heap
    } else {
        &active_vf_stack[..active_vf_len]
    };
    let n_tot = n_vunk + 1 + n_cap + active_vf_indices.len() + n_xfmr;
    let n_rhs = nx + 2; // x_0..x_{nx-1}, V_in, V_f

    let mut mat_stack = [0.0f64; 144];
    let mut rhs_stack = [0.0f64; 120];
    let mut mat_heap;
    let mut rhs_heap;
    let (mat, rhs): (&mut [f64], &mut [f64]) = if n_tot * n_tot <= 144 && n_tot * n_rhs <= 120 {
        (
            &mut mat_stack[..n_tot * n_tot],
            &mut rhs_stack[..n_tot * n_rhs],
        )
    } else {
        mat_heap = vec![0.0f64; n_tot * n_tot];
        rhs_heap = vec![0.0f64; n_tot * n_rhs];
        (&mut mat_heap, &mut rhs_heap)
    };

    let stamp_res = |m: &mut [f64], p: NodeId, n: NodeId, g: f64, parent: &mut [usize]| {
        let up = node_to_unk[rep(parent, p)];
        let un = node_to_unk[rep(parent, n)];
        if up != usize::MAX {
            m[up * n_tot + up] += g;
        }
        if un != usize::MAX {
            m[un * n_tot + un] += g;
        }
        if up != usize::MAX && un != usize::MAX {
            m[up * n_tot + un] -= g;
            m[un * n_tot + up] -= g;
        }
    };

    // Tiny gmin for numerical robustness on floating/capacitive nodes
    for i in 0..n_vunk {
        mat[i * n_tot + i] += 1e-15;
    }

    // Load resistor
    stamp_res(mat, stage.out_p, stage.out_n, 1.0 / stage.r_load, parent);

    // Regular & snubber resistors
    for r in &stage.resistors {
        if !r.is_snubber || mask.keep_snub {
            stamp_res(mat, r.p, r.n, 1.0 / r.val, parent);
        }
    }

    // Kept switch R_on
    for (i, sw) in stage.switches.iter().enumerate() {
        if (sigma >> i) & 1 != 0 && mask.keep_ron && sw.r_on > 0.0 {
            stamp_res(mat, sw.out_p, sw.out_n, 1.0 / sw.r_on, parent);
        }
    }

    // Kept inductor DCR & coupled secondary DCR as small Norton/series?
    // Wait: DCR is in series with the inductor, so `v_L = V(p) - V(n) - R_dcr * i_L`!
    // And ESR is in series with capacitor `C_r`, so `V(cp) - V(cn) = v_{C_r} + R_esr * i_{C_r}`!
    // That handles series DCR and ESR directly inside the companion MNA without extra nodes!
    let stamp_vbranch = |m: &mut [f64], br: usize, p: NodeId, n: NodeId, parent: &mut [usize]| {
        let up = node_to_unk[rep(parent, p)];
        let un = node_to_unk[rep(parent, n)];
        if up != usize::MAX {
            m[up * n_tot + br] += 1.0;
            m[br * n_tot + up] += 1.0;
        }
        if un != usize::MAX {
            m[un * n_tot + br] -= 1.0;
            m[br * n_tot + un] -= 1.0;
        }
    };

    // Vin branch
    let br_vin = n_vunk;
    stamp_vbranch(mat, br_vin, stage.vin_p, stage.vin_n, parent);
    rhs[br_vin * n_rhs + nx] += 1.0;

    // Capacitor branches (with optional R_esr in series: V(p) - V(n) - R_esr * i_C = v_C)
    let br_cap_base = br_vin + 1;
    for (r, cap) in stage.capacitors.iter().enumerate() {
        let br = br_cap_base + r;
        stamp_vbranch(mat, br, cap.p, cap.n, parent);
        if mask.keep_resr && cap.r_esr > 0.0 {
            mat[br * n_tot + br] -= cap.r_esr;
        }
        rhs[br * n_rhs + (n_ind + r)] += 1.0;
    }

    // Kept ON diode V_f branches
    let br_vf_base = br_cap_base + n_cap;
    for (d_i, &d_idx) in active_vf_indices.iter().enumerate() {
        let d = &stage.diodes[d_idx];
        let br = br_vf_base + d_i;
        stamp_vbranch(mat, br, d.p, d.n, parent);
        rhs[br * n_rhs + (nx + 1)] += 1.0;
    }

    // Inductor currents on RHS (known state i_{L_j} leaves p, enters n)
    // Coupled secondary winding constraint: V(sp) - V(sn) - s_dot*n*(V(pp) - V(pn)) = 0
    // (and with kept R_sec: -R_sec * i_s on constraint row)
    let mut br_xfmr = br_vf_base + active_vf_indices.len();
    for (j, ind) in stage.inductors.iter().enumerate() {
        let up = node_to_unk[rep(parent, ind.p)];
        let un = node_to_unk[rep(parent, ind.n)];
        if up != usize::MAX {
            rhs[up * n_rhs + j] -= 1.0;
        }
        if un != usize::MAX {
            rhs[un * n_rhs + j] += 1.0;
        }
        if let Some(ref cs) = ind.coupled_sec {
            if j < 32 && (xfmr_active_mask & (1u32 << j)) == 0 {
                continue;
            }
            let br = br_xfmr;
            br_xfmr += 1;
            let k_n = cs.dot_sign * cs.n_ratio;
            let usp = node_to_unk[rep(parent, cs.p)];
            let usn = node_to_unk[rep(parent, cs.n)];
            // Secondary KCL (+i_s) and constraint row (+(V(sp)-V(sn)))
            if usp != usize::MAX {
                mat[usp * n_tot + br] += 1.0;
                mat[br * n_tot + usp] += 1.0;
            }
            if usn != usize::MAX {
                mat[usn * n_tot + br] -= 1.0;
                mat[br * n_tot + usn] -= 1.0;
            }
            // Primary reflected current (-k_n * i_s) and constraint row (-k_n*(V(pp)-V(pn)))
            if up != usize::MAX {
                mat[up * n_tot + br] -= k_n;
                mat[br * n_tot + up] -= k_n;
            }
            if un != usize::MAX {
                mat[un * n_tot + br] += k_n;
                mat[br * n_tot + un] += k_n;
            }
            if mask.keep_rl && cs.r_sec > 0.0 {
                mat[br * n_tot + br] -= cs.r_sec;
            }
        }
    }

    dense_real_solve_multi(mat, rhs, n_tot, n_rhs)?;

    // Read out (A_k, B_k, c_k, f_k)
    let mut a = vec![0.0f64; nx * nx];
    let mut b = vec![0.0f64; nx * 2];
    let mut c = vec![0.0f64; nx];
    let mut f = [0.0f64; 2];

    let get_v = |rhs_buf: &[f64], nd: NodeId, col: usize, p: &mut [usize]| -> f64 {
        let r = rep(p, nd);
        let u = node_to_unk[r];
        if u == usize::MAX {
            0.0
        } else {
            rhs_buf[u * n_rhs + col]
        }
    };

    for j in 0..n_ind {
        let ind = &stage.inductors[j];
        for col in 0..nx {
            let mut vl = get_v(rhs, ind.p, col, parent) - get_v(rhs, ind.n, col, parent);
            if mask.keep_rl && col == j && ind.r_dcr > 0.0 {
                vl -= ind.r_dcr;
            }
            a[j * nx + col] = vl;
        }
        for u_col in 0..2 {
            b[j * 2 + u_col] =
                get_v(rhs, ind.p, nx + u_col, parent) - get_v(rhs, ind.n, nx + u_col, parent);
        }
    }
    for r in 0..n_cap {
        let br = br_cap_base + r;
        for col in 0..nx {
            a[(n_ind + r) * nx + col] = rhs[br * n_rhs + col];
        }
        for u_col in 0..2 {
            b[(n_ind + r) * 2 + u_col] = rhs[br * n_rhs + nx + u_col];
        }
    }
    for col in 0..nx {
        c[col] = get_v(rhs, stage.out_p, col, parent) - get_v(rhs, stage.out_n, col, parent);
    }
    for u_col in 0..2 {
        f[u_col] = get_v(rhs, stage.out_p, nx + u_col, parent)
            - get_v(rhs, stage.out_n, nx + u_col, parent);
    }

    Ok(NumericSubSsa { a, b, c, f })
}

impl NumericSsaModel {
    fn build(
        stage: &ExtractedPowerStage,
        mask: ParasiticMask,
        need_rhp_zero: bool,
    ) -> Result<Self, CircuitError> {
        let n_ind = stage.inductors.len();
        let n_cap = stage.capacitors.len();
        let nx = n_ind + n_cap;
        let mut e_diag = Vec::with_capacity(nx);
        for ind in &stage.inductors {
            e_diag.push(ind.val);
        }
        for cap in &stage.capacitors {
            e_diag.push(cap.val);
        }

        let k_ssa = if stage.is_dcm {
            2
        } else {
            stage.sub_topos.len().min(2)
        };
        let mut subs = Vec::with_capacity(k_ssa);
        for k in 0..k_ssa {
            subs.push(extract_numeric_subtopology(
                stage,
                mask,
                stage.sub_topos[k].sigma,
            )?);
        }

        let mut a_avg = vec![0.0f64; nx * nx];
        let mut b_avg = vec![0.0f64; nx * 2];
        let mut c_avg = vec![0.0f64; nx];
        let mut f_avg = [0.0f64; 2];
        for (k, sub) in subs.iter().enumerate() {
            let dk = stage.sub_topos[k].duty;
            for i in 0..nx * nx {
                a_avg[i] += dk * sub.a[i];
            }
            for i in 0..nx * 2 {
                b_avg[i] += dk * sub.b[i];
            }
            for i in 0..nx {
                c_avg[i] += dk * sub.c[i];
            }
            f_avg[0] += dk * sub.f[0];
            f_avg[1] += dk * sub.f[1];
        }

        // Solve (-A_avg) X = B_avg U
        let mut mat_dc = vec![0.0f64; nx * nx];
        for i in 0..nx * nx {
            mat_dc[i] = -a_avg[i];
        }
        let mut x_ss = vec![0.0f64; nx];
        let u = [stage.v_in, stage.v_f_nom];
        for i in 0..nx {
            x_ss[i] = b_avg[i * 2] * u[0] + b_avg[i * 2 + 1] * u[1];
        }
        dense_real_solve_multi(&mut mat_dc, &mut x_ss, nx, 1)?;

        let mut vout_dc = f_avg[0] * u[0] + f_avg[1] * u[1];
        for i in 0..nx {
            vout_dc += c_avg[i] * x_ss[i];
        }
        let dc_gain_m = vout_dc / stage.v_in.abs().max(1e-12);

        // Compute b_d and f_d
        let mut bd = vec![0.0f64; nx];
        let mut fd = 0.0f64;
        if subs.len() >= 2 {
            for i in 0..nx {
                let mut v = (subs[0].b[i * 2] - subs[1].b[i * 2]) * u[0]
                    + (subs[0].b[i * 2 + 1] - subs[1].b[i * 2 + 1]) * u[1];
                for j in 0..nx {
                    v += (subs[0].a[i * nx + j] - subs[1].a[i * nx + j]) * x_ss[j];
                }
                bd[i] = v;
            }
            fd = (subs[0].f[0] - subs[1].f[0]) * u[0] + (subs[0].f[1] - subs[1].f[1]) * u[1];
            for j in 0..nx {
                fd += (subs[0].c[j] - subs[1].c[j]) * x_ss[j];
            }
        }

        // Characteristic resonant frequency from |det(A_avg)| / prod(e_diag)
        let det_a = dense_real_det(&a_avg, nx).abs();
        let prod_e: f64 = e_diag.iter().product::<f64>().max(1e-60);
        let resonant_omega = (det_a / prod_e).powf(1.0 / nx as f64).max(1.0);

        // Exact numerical numerator polynomial of G_vd(s) via polynomial cofactor expansion
        // over (s E - A_avg) to detect positive real RHP zero(s) without ESR LHP contamination.
        let rhp_zero_omega = if need_rhp_zero && !stage.is_dcm && nx <= 6 {
            let num_poly = numeric_gvd_num_poly(&e_diag, &a_avg, &c_avg, &bd, fd, nx);
            let roots = find_poly_roots_aberth(&num_poly);
            roots
                .into_iter()
                .filter(|r| r[0] > 1.0 && r[1].abs() <= 1e-4 * r[0])
                .map(|r| r[0])
                .min_by(|a, b| a.total_cmp(b))
        } else {
            None
        };

        Ok(Self {
            nx,
            e_diag,
            a_avg,
            c_avg,
            bd,
            fd,
            dc_gain_m,
            resonant_omega,
            rhp_zero_omega,
        })
    }

    /// O(1) bracketed check verifying whether real numerator of G_vd(s) changes sign
    /// across `[fz*(1 - tol), fz*(1 + tol)]` (avoids polynomial determinant expansion + Aberth).
    fn has_rhp_zero_near(&self, fz: f64, tol: f64) -> bool {
        let nx = self.nx;
        if nx > 6 {
            return false;
        }
        let tol_eff = tol.clamp(1e-4, 0.25);
        let s_lo = fz * (1.0 - tol_eff);
        let s_hi = fz * (1.0 + tol_eff);
        let eval_num = |s: f64| -> f64 {
            let mut mat = [0.0f64; 36];
            let mut rhs = [0.0f64; 6];
            let n2 = nx * nx;
            for i in 0..nx {
                for j in 0..nx {
                    mat[i * nx + j] = -self.a_avg[i * nx + j];
                }
                mat[i * nx + i] += s * self.e_diag[i];
                rhs[i] = self.bd[i];
            }
            if dense_real_solve_multi(&mut mat[..n2], &mut rhs[..nx], nx, 1).is_err() {
                return f64::NAN;
            }
            let mut acc = self.fd;
            for i in 0..nx {
                acc += self.c_avg[i] * rhs[i];
            }
            acc
        };
        let v_lo = eval_num(s_lo);
        let v_hi = eval_num(s_hi);
        v_lo.is_finite() && v_hi.is_finite() && (v_lo * v_hi <= 0.0)
    }

    fn eval_gvd_jw(&self, w: f64) -> [f64; 2] {
        let nx = self.nx;
        if nx <= 6 {
            let mut mat = [[0.0f64; 2]; 36];
            let mut rhs = [[0.0f64; 2]; 6];
            let n2 = nx * nx;
            for i in 0..nx {
                for j in 0..nx {
                    mat[i * nx + j] = [-self.a_avg[i * nx + j], 0.0];
                }
                mat[i * nx + i][1] += w * self.e_diag[i];
                rhs[i] = [self.bd[i], 0.0];
            }
            if dense_complex_solve_small(&mut mat[..n2], &mut rhs[..nx], nx).is_err() {
                return [0.0, 0.0];
            }
            let mut acc = [self.fd, 0.0];
            for i in 0..nx {
                acc[0] += self.c_avg[i] * rhs[i][0];
                acc[1] += self.c_avg[i] * rhs[i][1];
            }
            return acc;
        }
        let mut mat = vec![[0.0f64; 2]; nx * nx];
        for i in 0..nx {
            for j in 0..nx {
                mat[i * nx + j] = [-self.a_avg[i * nx + j], 0.0];
            }
            mat[i * nx + i][1] += w * self.e_diag[i];
        }
        let mut rhs: Vec<[f64; 2]> = self.bd.iter().map(|&v| [v, 0.0]).collect();
        if dense_complex_solve_small(&mut mat, &mut rhs, nx).is_err() {
            return [0.0, 0.0];
        }
        let mut acc = [self.fd, 0.0];
        for i in 0..nx {
            acc[0] += self.c_avg[i] * rhs[i][0];
            acc[1] += self.c_avg[i] * rhs[i][1];
        }
        acc
    }
}

fn poly_mul_add_lin(dst: &mut [f64], src: &[f64], c0: f64, c1: f64, sign: f64) {
    for (k, &v) in src.iter().enumerate() {
        if v == 0.0 {
            continue;
        }
        dst[k] += sign * c0 * v;
        if k + 1 < dst.len() {
            dst[k + 1] += sign * c1 * v;
        }
    }
}

fn numeric_det_poly_rec(
    e_diag: &[f64],
    a_avg: &[f64],
    nx: usize,
    row: usize,
    mask: usize,
    memo: &mut [Option<Vec<f64>>],
) -> Vec<f64> {
    if row == nx {
        return vec![1.0];
    }
    if let Some(ref hit) = memo[mask] {
        return hit.clone();
    }
    let rem = nx - row;
    let mut acc = vec![0.0f64; rem + 1];
    let mut active_pos = 0usize;
    for col in 0..nx {
        let bit = 1usize << col;
        if (mask & bit) == 0 {
            continue;
        }
        let c0 = -a_avg[row * nx + col];
        let c1 = if row == col { e_diag[row] } else { 0.0 };
        if c0 != 0.0 || c1 != 0.0 {
            let sub = numeric_det_poly_rec(e_diag, a_avg, nx, row + 1, mask & !bit, memo);
            let sgn = if active_pos % 2 == 0 { 1.0 } else { -1.0 };
            poly_mul_add_lin(&mut acc, &sub, c0, c1, sgn);
        }
        active_pos += 1;
    }
    memo[mask] = Some(acc.clone());
    acc
}

fn numeric_gvd_num_poly(
    e_diag: &[f64],
    a_avg: &[f64],
    c_avg: &[f64],
    bd: &[f64],
    fd: f64,
    nx: usize,
) -> Vec<f64> {
    if nx == 2 {
        // Exact 2x2 cofactor expansion for c^T adj(sE - A) bd + fd * det(sE - A)
        // M(s) = [[s*e0 - a00, -a01], [-a10, s*e1 - a11]]
        let (e0, e1) = (e_diag[0], e_diag[1]);
        let (a00, a01, a10, a11) = (a_avg[0], a_avg[1], a_avg[2], a_avg[3]);
        // adj(M) = [[s*e1 - a11, a01], [a10, s*e0 - a00]]
        let c0 = c_avg[0] * (-a11 * bd[0] + a01 * bd[1])
            + c_avg[1] * (a10 * bd[0] - a00 * bd[1])
            + fd * (a00 * a11 - a01 * a10);
        let c1 = c_avg[0] * (e1 * bd[0]) + c_avg[1] * (e0 * bd[1]) + fd * (-e0 * a11 - e1 * a00);
        let c2 = fd * (e0 * e1);
        return vec![c0, c1, c2];
    }
    // Evaluate c_avg^T adj(sE - A_avg) bd + fd * det(sE - A_avg)
    let mut total = vec![0.0f64; nx + 1];
    let full_mask = (1usize << nx) - 1;
    if fd.abs() > 0.0 {
        let mut memo = vec![None; 1usize << nx];
        let det_p = numeric_det_poly_rec(e_diag, a_avg, nx, 0, full_mask, &mut memo);
        for (k, &v) in det_p.iter().enumerate() {
            total[k] += fd * v;
        }
    }
    // For each non-zero c_avg[out_r], replace row `out_r` of (sE - A_avg)^T?
    // Equivalently, compute cofactor C_{j, out_r}(sE - A_avg) = det with row `j` replaced by `e_out_r`!
    // Even simpler: swap row `out_r` to row 0 or directly compute cofactor of `M` by replacing col `out_r` with `bd`!
    // Cramer: (sE - A_avg) x = bd => sum_i c_avg[i] det(M with col i replaced by bd)
    for col_out in 0..nx {
        let ci = c_avg[col_out];
        if ci == 0.0 {
            continue;
        }
        // Expand determinant along column `col_out` (whose entries are `bd[row]`)
        for row_in in 0..nx {
            let b_val = bd[row_in];
            if b_val == 0.0 {
                continue;
            }
            // Minor removing row `row_in` and col `col_out`
            let minor = numeric_minor_poly(e_diag, a_avg, nx, row_in, col_out);
            let sgn = if (row_in + col_out) % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            let w = ci * b_val * sgn;
            for (k, &v) in minor.iter().enumerate() {
                total[k] += w * v;
            }
        }
    }
    total
}

fn numeric_minor_poly(
    e_diag: &[f64],
    a_avg: &[f64],
    nx: usize,
    skip_row: usize,
    skip_col: usize,
) -> Vec<f64> {
    fn rec(
        e_diag: &[f64],
        a_avg: &[f64],
        nx: usize,
        skip_row: usize,
        row: usize,
        mask: usize,
    ) -> Vec<f64> {
        let mut r = row;
        if r == skip_row {
            r += 1;
        }
        if r >= nx {
            return vec![1.0];
        }
        let mut acc = vec![0.0f64; nx];
        let mut active_pos = 0usize;
        for col in 0..nx {
            let bit = 1usize << col;
            if (mask & bit) == 0 {
                continue;
            }
            let c0 = -a_avg[r * nx + col];
            let c1 = if r == col { e_diag[r] } else { 0.0 };
            if c0 != 0.0 || c1 != 0.0 {
                let sub = rec(e_diag, a_avg, nx, skip_row, r + 1, mask & !bit);
                let sgn = if active_pos % 2 == 0 { 1.0 } else { -1.0 };
                poly_mul_add_lin(&mut acc, &sub, c0, c1, sgn);
            }
            active_pos += 1;
        }
        acc
    }
    let full_mask = ((1usize << nx) - 1) & !(1usize << skip_col);
    rec(e_diag, a_avg, nx, skip_row, 0, full_mask)
}

fn dense_real_det(a_in: &[f64], n: usize) -> f64 {
    let mut a = a_in.to_vec();
    let mut det = 1.0f64;
    for k in 0..n {
        let mut best_r = k;
        let mut best_v = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v < 1e-24 {
            return 0.0;
        }
        if best_r != k {
            for c in k..n {
                a.swap(k * n + c, best_r * n + c);
            }
            det = -det;
        }
        let piv = a[k * n + k];
        det *= piv;
        for r in (k + 1)..n {
            let f = a[r * n + k] / piv;
            if f != 0.0 {
                for c in (k + 1)..n {
                    a[r * n + c] -= f * a[k * n + c];
                }
            }
        }
    }
    det
}

fn dense_real_solve_multi(
    a: &mut [f64],
    b: &mut [f64],
    n: usize,
    m_rhs: usize,
) -> Result<(), CircuitError> {
    for k in 0..n {
        let mut best_r = k;
        let mut best_v = a[k * n + k].abs();
        for r in (k + 1)..n {
            let v = a[r * n + k].abs();
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v < 1e-18 || !best_v.is_finite() {
            return Err(CircuitError::Singular);
        }
        if best_r != k {
            for c in k..n {
                a.swap(k * n + c, best_r * n + c);
            }
            for col in 0..m_rhs {
                b.swap(k * m_rhs + col, best_r * m_rhs + col);
            }
        }
        let inv_p = 1.0 / a[k * n + k];
        for r in (k + 1)..n {
            let f = a[r * n + k] * inv_p;
            if f == 0.0 {
                continue;
            }
            for c in (k + 1)..n {
                a[r * n + c] -= f * a[k * n + c];
            }
            for col in 0..m_rhs {
                b[r * m_rhs + col] -= f * b[k * m_rhs + col];
            }
        }
    }
    for k in (0..n).rev() {
        let inv_p = 1.0 / a[k * n + k];
        for col in 0..m_rhs {
            let mut s = b[k * m_rhs + col];
            for c in (k + 1)..n {
                s -= a[k * n + c] * b[c * m_rhs + col];
            }
            b[k * m_rhs + col] = s * inv_p;
        }
    }
    Ok(())
}

fn dense_complex_solve_small(
    a: &mut [[f64; 2]],
    b: &mut [[f64; 2]],
    n: usize,
) -> Result<(), CircuitError> {
    for k in 0..n {
        let mut best_r = k;
        let mut best_v = a[k * n + k][0].hypot(a[k * n + k][1]);
        for r in (k + 1)..n {
            let v = a[r * n + k][0].hypot(a[r * n + k][1]);
            if v > best_v {
                best_v = v;
                best_r = r;
            }
        }
        if best_v < 1e-18 || !best_v.is_finite() {
            return Err(CircuitError::Singular);
        }
        if best_r != k {
            for c in k..n {
                a.swap(k * n + c, best_r * n + c);
            }
            b.swap(k, best_r);
        }
        let piv = a[k * n + k];
        let p2 = piv[0] * piv[0] + piv[1] * piv[1];
        let inv = [piv[0] / p2, -piv[1] / p2];
        for r in (k + 1)..n {
            let ar = a[r * n + k];
            if ar[0] == 0.0 && ar[1] == 0.0 {
                continue;
            }
            let f = [
                ar[0] * inv[0] - ar[1] * inv[1],
                ar[0] * inv[1] + ar[1] * inv[0],
            ];
            for c in (k + 1)..n {
                let akc = a[k * n + c];
                a[r * n + c][0] -= f[0] * akc[0] - f[1] * akc[1];
                a[r * n + c][1] -= f[0] * akc[1] + f[1] * akc[0];
            }
            let bk = b[k];
            b[r][0] -= f[0] * bk[0] - f[1] * bk[1];
            b[r][1] -= f[0] * bk[1] + f[1] * bk[0];
        }
    }
    for k in (0..n).rev() {
        let mut s = b[k];
        for c in (k + 1)..n {
            let akc = a[k * n + c];
            let bc = b[c];
            s[0] -= akc[0] * bc[0] - akc[1] * bc[1];
            s[1] -= akc[0] * bc[1] + akc[1] * bc[0];
        }
        let piv = a[k * n + k];
        let p2 = piv[0] * piv[0] + piv[1] * piv[1];
        b[k] = [
            (s[0] * piv[0] + s[1] * piv[1]) / p2,
            (s[1] * piv[0] - s[0] * piv[1]) / p2,
        ];
    }
    Ok(())
}

// ----------------------------------------------------------------------
// Stage 3: Symbolic Companion-MNA Extraction & Block-Decoupled SSA
// ----------------------------------------------------------------------

#[derive(Clone)]
struct SymbolicPowerSymbols {
    d: ExprId,
    one_m_d: ExprId,
    s_sym: SymbolId,
    s: ExprId,
    vin: ExprId,
    fs: ExprId,
    r_load: ExprId,
    ind_syms: Vec<ExprId>,
    cap_syms: Vec<ExprId>,
    n_ratios: Vec<Option<ExprId>>,
    ron: Option<ExprId>,
    r_l: Option<ExprId>,
    r_sec: Option<ExprId>,
    resr: Option<ExprId>,
    vf: Option<ExprId>,
    r_snub: Option<ExprId>,
}

impl SymbolicPowerSymbols {
    fn new(
        arena: &Arena,
        sym_map: &mut HashMap<SymbolId, f64>,
        stage: &ExtractedPowerStage,
        mask: ParasiticMask,
    ) -> Self {
        let mut mk = |name: &str, val: f64| -> ExprId {
            let s = arena.symbol(name);
            sym_map.insert(s, val);
            arena.intern_sym(RegionKind::Base, s)
        };
        let d = mk("D", stage.duty);
        let one_m_d = arena.sub(RegionKind::Base, ExprId::ONE, d);
        let s_sym = arena.symbol("s");
        let s = arena.intern_sym(RegionKind::Base, s_sym);
        let vin = mk("V_in", stage.v_in);
        let fs = mk("f_s", stage.f_s);
        let r_load = mk("R", stage.r_load);

        let ind_syms = stage
            .inductors
            .iter()
            .map(|ind| mk(&ind.name, ind.val))
            .collect();
        let cap_syms = stage
            .capacitors
            .iter()
            .map(|cap| mk(&cap.name, cap.val))
            .collect();
        let n_ratios = stage
            .inductors
            .iter()
            .map(|ind| ind.coupled_sec.as_ref().map(|cs| mk("n", cs.n_ratio)))
            .collect();
        let ron = if mask.keep_ron {
            Some(mk("R_on", stage.r_on_nom))
        } else {
            None
        };
        let r_l = if mask.keep_rl {
            Some(mk("R_L", stage.inductors[stage.primary_ind_idx].r_dcr))
        } else {
            None
        };
        let r_sec = if mask.keep_rl
            && stage
                .inductors
                .iter()
                .any(|i| i.coupled_sec.as_ref().map_or(false, |cs| cs.r_sec > 0.0))
        {
            let rs_val = stage
                .inductors
                .iter()
                .filter_map(|i| i.coupled_sec.as_ref().map(|cs| cs.r_sec))
                .fold(0.0f64, f64::max);
            Some(mk("R_sec", rs_val))
        } else {
            None
        };
        let resr = if mask.keep_resr {
            Some(mk("R_esr", stage.r_esr_nom))
        } else {
            None
        };
        let vf = if mask.keep_vf {
            Some(mk("V_f", stage.v_f_nom))
        } else {
            None
        };
        let r_snub = if mask.keep_snub {
            Some(mk("R_snub", stage.r_snub_nom))
        } else {
            None
        };
        Self {
            d,
            one_m_d,
            s_sym,
            s,
            vin,
            fs,
            r_load,
            ind_syms,
            cap_syms,
            n_ratios,
            ron,
            r_l,
            r_sec,
            resr,
            vf,
            r_snub,
        }
    }
}

#[derive(Clone, Debug)]
struct SymbolicSubSsa {
    nx: usize,
    a: Vec<ExprId>,
    b: Vec<ExprId>, // nx * 2
    c: Vec<ExprId>,
    f: [ExprId; 2],
}

#[inline]
fn sym_add_a(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO {
        b
    } else if b == ExprId::ZERO {
        a
    } else {
        arena.add(RegionKind::Base, &[a, b])
    }
}

#[inline]
fn sym_sub_a(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if b == ExprId::ZERO {
        a
    } else if a == ExprId::ZERO {
        arena.neg(RegionKind::Base, b)
    } else {
        arena.sub(RegionKind::Base, a, b)
    }
}

#[inline]
fn sym_mul_a(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO || b == ExprId::ZERO {
        ExprId::ZERO
    } else if a == ExprId::ONE {
        b
    } else if b == ExprId::ONE {
        a
    } else {
        arena.mul(RegionKind::Base, &[a, b])
    }
}

fn sym_div_a(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO {
        ExprId::ZERO
    } else if b == ExprId::ONE {
        a
    } else {
        let neg1 = arena.int(RegionKind::Base, -1);
        if b == neg1 {
            arena.neg(RegionKind::Base, a)
        } else {
            let inv_b = arena.pow(RegionKind::Base, b, neg1);
            arena.mul(RegionKind::Base, &[a, inv_b])
        }
    }
}

fn extract_symbolic_subtopology(
    arena: &Arena,
    stage: &ExtractedPowerStage,
    syms: &SymbolicPowerSymbols,
    mask: ParasiticMask,
    sigma: u32,
) -> Result<SymbolicSubSsa, CircuitError> {
    let n_ind = stage.inductors.len();
    let n_cap = stage.capacitors.len();
    let nx = n_ind + n_cap;
    let n_sw = stage.switches.len();
    let n_nodes = stage.n_nodes;
    let n_rhs_u = if syms.vf.is_some() { 2 } else { 1 };

    let mut parent_stack = [0usize; 32];
    let mut parent_heap: Vec<usize>;
    let parent: &mut [usize] = if n_nodes <= 32 {
        for (i, slot) in parent_stack[..n_nodes].iter_mut().enumerate() {
            *slot = i;
        }
        &mut parent_stack[..n_nodes]
    } else {
        parent_heap = (0..n_nodes).collect();
        &mut parent_heap
    };
    for (i, sw) in stage.switches.iter().enumerate() {
        if (sigma >> i) & 1 != 0 && !mask.keep_ron {
            uf_union_gnd(parent, sw.out_p.0 as usize, sw.out_n.0 as usize);
        }
    }
    for (j, d) in stage.diodes.iter().enumerate() {
        if (sigma >> (n_sw + j)) & 1 != 0 && !mask.keep_vf {
            uf_union_gnd(parent, d.p.0 as usize, d.n.0 as usize);
        }
    }

    let rep = |p: &mut [usize], nd: NodeId| uf_find(p, nd.0 as usize);
    let mut node_used_stack = [false; 32];
    let mut node_used_heap: Vec<bool>;
    let node_used: &mut [bool] = if n_nodes <= 32 {
        &mut node_used_stack[..n_nodes]
    } else {
        node_used_heap = vec![false; n_nodes];
        &mut node_used_heap
    };
    let mut mark = |p: &mut [usize], nd: NodeId| {
        let r = uf_find(p, nd.0 as usize);
        if r != 0 {
            node_used[r] = true;
        }
    };
    mark(parent, stage.vin_p);
    mark(parent, stage.vin_n);
    mark(parent, stage.out_p);
    mark(parent, stage.out_n);
    for ind in &stage.inductors {
        mark(parent, ind.p);
        mark(parent, ind.n);
    }
    for cap in &stage.capacitors {
        mark(parent, cap.p);
        mark(parent, cap.n);
    }
    for (i, sw) in stage.switches.iter().enumerate() {
        if (sigma >> i) & 1 != 0 && mask.keep_ron {
            mark(parent, sw.out_p);
            mark(parent, sw.out_n);
        }
    }
    for (j, d) in stage.diodes.iter().enumerate() {
        if (sigma >> (n_sw + j)) & 1 != 0 && mask.keep_vf {
            mark(parent, d.p);
            mark(parent, d.n);
        }
    }
    for r in &stage.resistors {
        if !r.is_snubber || mask.keep_snub {
            mark(parent, r.p);
            mark(parent, r.n);
        }
    }
    // coupled secondary is active only if BOTH its non-GND canonical terminals attach to active circuit nodes
    // (otherwise KCL forces i_s = 0 and the secondary is open-circuited in this conduction state).
    let mut xfmr_active_mask = 0u32;
    let mut n_xfmr = 0usize;
    for (j, ind) in stage.inductors.iter().enumerate() {
        if let Some(ref cs) = ind.coupled_sec {
            let rp = rep(parent, cs.p);
            let rn = rep(parent, cs.n);
            let mut active = (rp == 0 || node_used[rp]) && (rn == 0 || node_used[rn]);
            if !active && !mask.keep_vf {
                // Also check conducted diodes (merged to GND or each other only if touched)
                for (dj, d) in stage.diodes.iter().enumerate() {
                    if (sigma >> (n_sw + dj)) & 1 != 0 {
                        let drp = rep(parent, d.p);
                        let drn = rep(parent, d.n);
                        if (drp == rp && rp != 0)
                            || (drn == rp && rp != 0)
                            || (drp == rn && rn != 0)
                            || (drn == rn && rn != 0)
                        {
                            active = true;
                        }
                    }
                }
            }
            if active && j < 32 {
                xfmr_active_mask |= 1u32 << j;
                n_xfmr += 1;
                if rp != 0 {
                    node_used[rp] = true;
                }
                if rn != 0 {
                    node_used[rn] = true;
                }
            }
        }
    }

    let mut node_to_unk_stack = [usize::MAX; 32];
    let mut node_to_unk_heap: Vec<usize>;
    let node_to_unk: &mut [usize] = if n_nodes <= 32 {
        &mut node_to_unk_stack[..n_nodes]
    } else {
        node_to_unk_heap = vec![usize::MAX; n_nodes];
        &mut node_to_unk_heap
    };
    let mut n_vunk = 0usize;
    for r in 1..n_nodes {
        if node_used[r] {
            node_to_unk[r] = n_vunk;
            n_vunk += 1;
        }
    }

    let mut active_vf_stack = [0usize; 8];
    let mut active_vf_len = 0usize;
    let mut active_vf_heap = Vec::new();
    let mut use_vf_heap = false;
    if mask.keep_vf {
        for (j, _d) in stage.diodes.iter().enumerate() {
            if (sigma >> (n_sw + j)) & 1 != 0 {
                if !use_vf_heap && active_vf_len < 8 {
                    active_vf_stack[active_vf_len] = j;
                    active_vf_len += 1;
                } else {
                    if !use_vf_heap {
                        active_vf_heap.extend_from_slice(&active_vf_stack[..active_vf_len]);
                        use_vf_heap = true;
                    }
                    active_vf_heap.push(j);
                }
            }
        }
    }
    let active_vf_indices: &[usize] = if use_vf_heap {
        &active_vf_heap
    } else {
        &active_vf_stack[..active_vf_len]
    };
    let n_tot = n_vunk + 1 + n_cap + active_vf_indices.len() + n_xfmr;
    let n_rhs = nx + n_rhs_u;

    let mut mat_stack = [ExprId::ZERO; 100];
    let mut rhs_stack = [ExprId::ZERO; 80];
    let mut mat_heap: Vec<ExprId>;
    let mut rhs_heap: Vec<ExprId>;
    let (mat, rhs): (&mut [ExprId], &mut [ExprId]) = if n_tot <= 10 && n_tot * n_rhs <= 80 {
        (
            &mut mat_stack[..n_tot * n_tot],
            &mut rhs_stack[..n_tot * n_rhs],
        )
    } else {
        mat_heap = vec![ExprId::ZERO; n_tot * n_tot];
        rhs_heap = vec![ExprId::ZERO; n_tot * n_rhs];
        (&mut mat_heap, &mut rhs_heap)
    };
    let neg_one = arena.int(RegionKind::Base, -1);

    let add_m = |m: &mut [ExprId], r: usize, c: usize, v: ExprId| {
        if v != ExprId::ZERO {
            m[r * n_tot + c] = sym_add_a(arena, m[r * n_tot + c], v);
        }
    };
    let add_rhs = |rb: &mut [ExprId], r: usize, c: usize, v: ExprId| {
        if v != ExprId::ZERO {
            rb[r * n_rhs + c] = sym_add_a(arena, rb[r * n_rhs + c], v);
        }
    };

    let stamp_adm = |m: &mut [ExprId], p: NodeId, n: NodeId, g: ExprId, par: &mut [usize]| {
        let up = node_to_unk[rep(par, p)];
        let un = node_to_unk[rep(par, n)];
        if up != usize::MAX {
            add_m(m, up, up, g);
        }
        if un != usize::MAX {
            add_m(m, un, un, g);
        }
        if up != usize::MAX && un != usize::MAX {
            let neg_g = arena.neg(RegionKind::Base, g);
            add_m(m, up, un, neg_g);
            add_m(m, un, up, neg_g);
        }
    };

    let g_load = arena.pow(RegionKind::Base, syms.r_load, neg_one);
    stamp_adm(mat, stage.out_p, stage.out_n, g_load, parent);

    for r in &stage.resistors {
        if !r.is_snubber || mask.keep_snub {
            if let Some(rs_sym) = syms.r_snub.filter(|_| r.is_snubber) {
                let gs = arena.pow(RegionKind::Base, rs_sym, neg_one);
                stamp_adm(mat, r.p, r.n, gs, parent);
            } else {
                let g_num = arena.intern_ext(
                    RegionKind::Base,
                    zym_core::ExtNode::with_aux_u64(
                        zym_core::ExtKind::Float,
                        0,
                        (1.0 / r.val).to_bits(),
                    ),
                    &[],
                );
                stamp_adm(mat, r.p, r.n, g_num, parent);
            }
        }
    }

    if let Some(ron_sym) = syms.ron {
        let g_on = arena.pow(RegionKind::Base, ron_sym, neg_one);
        for (i, sw) in stage.switches.iter().enumerate() {
            if (sigma >> i) & 1 != 0 {
                stamp_adm(mat, sw.out_p, sw.out_n, g_on, parent);
            }
        }
    }

    let stamp_vbr = |m: &mut [ExprId], br: usize, p: NodeId, n: NodeId, par: &mut [usize]| {
        let up = node_to_unk[rep(par, p)];
        let un = node_to_unk[rep(par, n)];
        if up != usize::MAX {
            add_m(m, up, br, ExprId::ONE);
            add_m(m, br, up, ExprId::ONE);
        }
        if un != usize::MAX {
            add_m(m, un, br, neg_one);
            add_m(m, br, un, neg_one);
        }
    };

    let br_vin = n_vunk;
    stamp_vbr(mat, br_vin, stage.vin_p, stage.vin_n, parent);
    add_rhs(rhs, br_vin, nx, ExprId::ONE);

    let br_cap_base = br_vin + 1;
    for (r, cap) in stage.capacitors.iter().enumerate() {
        let br = br_cap_base + r;
        stamp_vbr(mat, br, cap.p, cap.n, parent);
        if r == stage.out_cap_idx {
            if let Some(rc) = syms.resr {
                add_m(mat, br, br, arena.neg(RegionKind::Base, rc));
            }
        }
        add_rhs(rhs, br, n_ind + r, ExprId::ONE);
    }

    let br_vf_base = br_cap_base + n_cap;
    for (d_i, &d_idx) in active_vf_indices.iter().enumerate() {
        let d = &stage.diodes[d_idx];
        let br = br_vf_base + d_i;
        stamp_vbr(mat, br, d.p, d.n, parent);
        if n_rhs_u == 2 {
            add_rhs(rhs, br, nx + 1, ExprId::ONE);
        }
    }

    let mut br_xfmr = br_vf_base + active_vf_indices.len();
    for (j, ind) in stage.inductors.iter().enumerate() {
        let up = node_to_unk[rep(parent, ind.p)];
        let un = node_to_unk[rep(parent, ind.n)];
        if up != usize::MAX {
            add_rhs(rhs, up, j, neg_one);
        }
        if un != usize::MAX {
            add_rhs(rhs, un, j, ExprId::ONE);
        }
        if let Some(ref cs) = ind.coupled_sec {
            if j < 32 && (xfmr_active_mask & (1u32 << j)) == 0 {
                continue;
            }
            let br = br_xfmr;
            br_xfmr += 1;
            let n_sym = syms.n_ratios[j].expect("coupled n");
            let k_n = if cs.dot_sign < 0.0 {
                arena.neg(RegionKind::Base, n_sym)
            } else {
                n_sym
            };
            let neg_kn = arena.neg(RegionKind::Base, k_n);
            let usp = node_to_unk[rep(parent, cs.p)];
            let usn = node_to_unk[rep(parent, cs.n)];
            if usp != usize::MAX {
                add_m(mat, usp, br, ExprId::ONE);
                add_m(mat, br, usp, ExprId::ONE);
            }
            if usn != usize::MAX {
                add_m(mat, usn, br, neg_one);
                add_m(mat, br, usn, neg_one);
            }
            if up != usize::MAX {
                add_m(mat, up, br, neg_kn);
                add_m(mat, br, up, neg_kn);
            }
            if un != usize::MAX {
                add_m(mat, un, br, k_n);
                add_m(mat, br, un, k_n);
            }
            if let Some(rs) = syms.r_sec {
                add_m(mat, br, br, arena.neg(RegionKind::Base, rs));
            }
        }
    }

    // Symbolic Gaussian elimination prioritizing unit pivots (+1/-1), then simplest pivots.
    sym_gaussian_solve_multi(arena, mat, rhs, n_tot, n_rhs)?;

    let mut a = vec![ExprId::ZERO; nx * nx];
    let mut b = vec![ExprId::ZERO; nx * 2];
    let mut c = vec![ExprId::ZERO; nx];
    let mut f = [ExprId::ZERO; 2];

    let get_v = |rb: &[ExprId], nd: NodeId, col: usize, p: &mut [usize]| -> ExprId {
        let r = rep(p, nd);
        let u = node_to_unk[r];
        if u == usize::MAX {
            ExprId::ZERO
        } else {
            rb[u * n_rhs + col]
        }
    };

    for j in 0..n_ind {
        let ind = &stage.inductors[j];
        for col in 0..nx {
            let mut vl = sym_sub_a(
                arena,
                get_v(rhs, ind.p, col, parent),
                get_v(rhs, ind.n, col, parent),
            );
            if col == j && j == stage.primary_ind_idx {
                if let Some(rl_s) = syms.r_l {
                    vl = sym_sub_a(arena, vl, rl_s);
                }
            }
            a[j * nx + col] = zym_rules::simplify_fast(arena, vl);
        }
        for u_col in 0..n_rhs_u {
            let v = sym_sub_a(
                arena,
                get_v(rhs, ind.p, nx + u_col, parent),
                get_v(rhs, ind.n, nx + u_col, parent),
            );
            b[j * 2 + u_col] = zym_rules::simplify_fast(arena, v);
        }
    }
    for r in 0..n_cap {
        let br = br_cap_base + r;
        for col in 0..nx {
            a[(n_ind + r) * nx + col] = zym_rules::simplify_fast(arena, rhs[br * n_rhs + col]);
        }
        for u_col in 0..n_rhs_u {
            b[(n_ind + r) * 2 + u_col] =
                zym_rules::simplify_fast(arena, rhs[br * n_rhs + nx + u_col]);
        }
    }
    for col in 0..nx {
        let v = sym_sub_a(
            arena,
            get_v(rhs, stage.out_p, col, parent),
            get_v(rhs, stage.out_n, col, parent),
        );
        c[col] = zym_rules::simplify_fast(arena, v);
    }
    for u_col in 0..n_rhs_u {
        let v = sym_sub_a(
            arena,
            get_v(rhs, stage.out_p, nx + u_col, parent),
            get_v(rhs, stage.out_n, nx + u_col, parent),
        );
        f[u_col] = zym_rules::simplify_fast(arena, v);
    }

    Ok(SymbolicSubSsa { nx, a, b, c, f })
}

fn sym_gaussian_solve_multi(
    arena: &Arena,
    mat: &mut [ExprId],
    rhs: &mut [ExprId],
    n: usize,
    m_rhs: usize,
) -> Result<(), CircuitError> {
    let neg_one = arena.int(RegionKind::Base, -1);
    let score_entry = |e: ExprId| -> usize {
        if e == ExprId::ZERO {
            usize::MAX
        } else if e == ExprId::ONE || e == neg_one {
            0
        } else if arena.node(e).is_leaf() {
            1
        } else {
            2 + arena.children_of(e).len()
        }
    };

    for k in 0..n {
        let mut best_r = None;
        let mut best_score = usize::MAX;
        for r in k..n {
            let s = score_entry(mat[r * n + k]);
            if s < best_score {
                best_score = s;
                best_r = Some(r);
                if s == 0 {
                    break;
                }
            }
        }
        let Some(br) = best_r else {
            return Err(CircuitError::Singular);
        };
        if br != k {
            for c in k..n {
                mat.swap(k * n + c, br * n + c);
            }
            for col in 0..m_rhs {
                rhs.swap(k * m_rhs + col, br * m_rhs + col);
            }
        }
        let piv = mat[k * n + k];
        let piv_is_one = piv == ExprId::ONE;
        let piv_is_neg_one = piv == neg_one;
        for r in (k + 1)..n {
            let ar = mat[r * n + k];
            if ar == ExprId::ZERO {
                continue;
            }
            let factor = if piv_is_one {
                ar
            } else if piv_is_neg_one {
                arena.neg(RegionKind::Base, ar)
            } else {
                zym_rules::simplify_fast(arena, sym_div_a(arena, ar, piv))
            };
            for c in (k + 1)..n {
                let akc = mat[k * n + c];
                if akc != ExprId::ZERO {
                    let prod = sym_mul_a(arena, factor, akc);
                    let old = mat[r * n + c];
                    mat[r * n + c] = if old == ExprId::ZERO && piv_is_one {
                        arena.neg(RegionKind::Base, prod)
                    } else {
                        zym_rules::simplify_fast(arena, sym_sub_a(arena, old, prod))
                    };
                }
            }
            for col in 0..m_rhs {
                let rkc = rhs[k * m_rhs + col];
                if rkc != ExprId::ZERO {
                    let prod = sym_mul_a(arena, factor, rkc);
                    let old = rhs[r * m_rhs + col];
                    rhs[r * m_rhs + col] = if old == ExprId::ZERO && piv_is_one {
                        arena.neg(RegionKind::Base, prod)
                    } else {
                        zym_rules::simplify_fast(arena, sym_sub_a(arena, old, prod))
                    };
                }
            }
        }
    }

    for k in (0..n).rev() {
        let piv = mat[k * n + k];
        let piv_is_one = piv == ExprId::ONE;
        let piv_is_neg_one = piv == neg_one;
        for col in 0..m_rhs {
            let mut acc = rhs[k * m_rhs + col];
            for c in (k + 1)..n {
                let akc = mat[k * n + c];
                let rc = rhs[c * m_rhs + col];
                if akc != ExprId::ZERO && rc != ExprId::ZERO {
                    acc = sym_sub_a(arena, acc, sym_mul_a(arena, akc, rc));
                }
            }
            if piv_is_one {
                rhs[k * m_rhs + col] = if acc == ExprId::ZERO || arena.node(acc).is_leaf() {
                    acc
                } else {
                    zym_rules::simplify_fast(arena, acc)
                };
            } else if piv_is_neg_one {
                rhs[k * m_rhs + col] = if acc == ExprId::ZERO {
                    ExprId::ZERO
                } else {
                    zym_rules::simplify_fast(arena, arena.neg(RegionKind::Base, acc))
                };
            } else {
                rhs[k * m_rhs + col] = zym_rules::simplify_fast(arena, sym_div_a(arena, acc, piv));
            }
        }
    }
    Ok(())
}

fn average_subtopologies_2(
    arena: &Arena,
    s1: &SymbolicSubSsa,
    s2: &SymbolicSubSsa,
    d1: ExprId,
    d2: ExprId,
) -> SymbolicSubSsa {
    let nx = s1.nx;
    let avg_e = |x: ExprId, y: ExprId| -> ExprId {
        if x == y {
            x
        } else if x == ExprId::ZERO {
            sym_mul_a(arena, d2, y)
        } else if y == ExprId::ZERO {
            sym_mul_a(arena, d1, x)
        } else {
            let t = sym_add_a(arena, sym_mul_a(arena, d1, x), sym_mul_a(arena, d2, y));
            zym_rules::simplify_fast(arena, t)
        }
    };
    let a = (0..nx * nx).map(|i| avg_e(s1.a[i], s2.a[i])).collect();
    let b = (0..nx * 2).map(|i| avg_e(s1.b[i], s2.b[i])).collect();
    let c = (0..nx).map(|i| avg_e(s1.c[i], s2.c[i])).collect();
    let f = [avg_e(s1.f[0], s2.f[0]), avg_e(s1.f[1], s2.f[1])];
    SymbolicSubSsa { nx, a, b, c, f }
}

fn solve_symbolic_square(
    arena: &Arena,
    mat: &[ExprId],
    rhs: &[ExprId],
    n: usize,
) -> Result<Vec<ExprId>, CircuitError> {
    if n == 1 {
        if mat[0] == ExprId::ZERO {
            return Err(CircuitError::Singular);
        }
        return Ok(vec![zym_rules::simplify_fast(
            arena,
            sym_div_a(arena, rhs[0], mat[0]),
        )]);
    }
    if n == 2 {
        let det = sym_sub_a(
            arena,
            sym_mul_a(arena, mat[0], mat[3]),
            sym_mul_a(arena, mat[1], mat[2]),
        );
        if det == ExprId::ZERO {
            return Err(CircuitError::Singular);
        }
        let x0 = sym_sub_a(
            arena,
            sym_mul_a(arena, rhs[0], mat[3]),
            sym_mul_a(arena, mat[1], rhs[1]),
        );
        let x1 = sym_sub_a(
            arena,
            sym_mul_a(arena, mat[0], rhs[1]),
            sym_mul_a(arena, rhs[0], mat[2]),
        );
        let inv_d = arena.pow(RegionKind::Base, det, arena.int(RegionKind::Base, -1));
        return Ok(vec![
            zym_rules::simplify_fast(arena, sym_mul_a(arena, x0, inv_d)),
            zym_rules::simplify_fast(arena, sym_mul_a(arena, x1, inv_d)),
        ]);
    }
    let mut m = mat.to_vec();
    let mut r = rhs.to_vec();
    sym_gaussian_solve_multi(arena, &mut m, &mut r, n, 1)?;
    Ok(r)
}

fn solve_steady_state_block_decoupled(
    arena: &Arena,
    avg: &SymbolicSubSsa,
    syms: &SymbolicPowerSymbols,
    n_ind: usize,
    n_cap: usize,
) -> Result<(Vec<ExprId>, ExprId), CircuitError> {
    let nx = avg.nx;
    let vf_val = syms.vf.unwrap_or(ExprId::ZERO);
    let mut b_u = vec![ExprId::ZERO; nx];
    for i in 0..nx {
        let t0 = sym_mul_a(arena, avg.b[i * 2], syms.vin);
        let t1 = sym_mul_a(arena, avg.b[i * 2 + 1], vf_val);
        b_u[i] = zym_rules::simplify_fast(arena, sym_add_a(arena, t0, t1));
    }

    // Check if A_LL == 0 and n_ind == n_cap (block-decoupled ideal volt-second solve!)
    let mut a_ll_zero = n_ind == n_cap;
    if a_ll_zero {
        'chk: for i in 0..n_ind {
            for j in 0..n_ind {
                if avg.a[i * nx + j] != ExprId::ZERO {
                    a_ll_zero = false;
                    break 'chk;
                }
            }
        }
    }

    let x_ss = if a_ll_zero {
        // 1. Solve (-A_LC) V_C = B_L U
        let mut neg_alc = vec![ExprId::ZERO; n_cap * n_cap];
        for i in 0..n_ind {
            for r in 0..n_cap {
                neg_alc[i * n_cap + r] = arena.neg(RegionKind::Base, avg.a[i * nx + n_ind + r]);
            }
        }
        let vc = solve_symbolic_square(arena, &neg_alc, &b_u[..n_ind], n_cap)?;

        // 2. Solve (-A_CL) I_L = B_C U + A_CC V_C
        let mut neg_acl = vec![ExprId::ZERO; n_ind * n_ind];
        let mut rhs_c = vec![ExprId::ZERO; n_cap];
        for r in 0..n_cap {
            let mut acc = b_u[n_ind + r];
            for c_i in 0..n_cap {
                let a_cc = avg.a[(n_ind + r) * nx + n_ind + c_i];
                if a_cc != ExprId::ZERO {
                    acc = sym_add_a(arena, acc, sym_mul_a(arena, a_cc, vc[c_i]));
                }
            }
            rhs_c[r] = zym_rules::simplify_fast(arena, acc);
            for j in 0..n_ind {
                neg_acl[r * n_ind + j] = arena.neg(RegionKind::Base, avg.a[(n_ind + r) * nx + j]);
            }
        }
        let il = solve_symbolic_square(arena, &neg_acl, &rhs_c, n_ind)?;
        let mut x = Vec::with_capacity(nx);
        x.extend(il);
        x.extend(vc);
        x
    } else {
        let mut mat: Vec<ExprId> = avg
            .a
            .iter()
            .map(|&e| {
                if e == ExprId::ZERO {
                    ExprId::ZERO
                } else {
                    arena.neg(RegionKind::Base, e)
                }
            })
            .collect();
        let mut rhs = b_u;
        if nx >= 4 {
            // 4th-order coupled-parasitic topologies (e.g., SEPIC/Cuk with shared switch R_on)
            // can have rank-1 A_LL sub-blocks where Schur elimination produces exact zero pivots
            // that only simplify via bounded rational normalization.
            let neg_one = arena.int(RegionKind::Base, -1);
            for k in 0..nx {
                let mut best_r = None;
                let mut best_ops = usize::MAX;
                for r in k..nx {
                    let mut cell = mat[r * nx + k];
                    if cell != ExprId::ZERO
                        && (arena.meta(cell).feat_mask & zym_core::FeatFlags::HAS_NON_POS_INT_POW)
                            != 0
                    {
                        let norm = normalize_textbook_rational(arena, cell, 64, 6);
                        if norm != cell {
                            cell = norm;
                            mat[r * nx + k] = norm;
                        }
                    }
                    if cell == ExprId::ZERO {
                        continue;
                    }
                    let ops = if cell == ExprId::ONE || cell == neg_one {
                        0
                    } else if arena.node(cell).is_leaf() {
                        1
                    } else {
                        2 + arena.children_of(cell).len()
                    };
                    if ops < best_ops {
                        best_ops = ops;
                        best_r = Some(r);
                        if ops == 0 {
                            break;
                        }
                    }
                }
                let Some(br) = best_r else {
                    return Err(CircuitError::Singular);
                };
                if br != k {
                    for c in k..nx {
                        mat.swap(k * nx + c, br * nx + c);
                    }
                    rhs.swap(k, br);
                }
                let piv = mat[k * nx + k];
                let piv_is_one = piv == ExprId::ONE;
                let piv_is_neg_one = piv == neg_one;
                for r in (k + 1)..nx {
                    let ar = mat[r * nx + k];
                    if ar == ExprId::ZERO {
                        continue;
                    }
                    let factor = if piv_is_one {
                        ar
                    } else if piv_is_neg_one {
                        arena.neg(RegionKind::Base, ar)
                    } else if ar == piv {
                        ExprId::ONE
                    } else {
                        normalize_textbook_rational(
                            arena,
                            zym_rules::simplify_fast(arena, sym_div_a(arena, ar, piv)),
                            48,
                            5,
                        )
                    };
                    for c in (k + 1)..nx {
                        let akc = mat[k * nx + c];
                        if akc != ExprId::ZERO {
                            let prod = sym_mul_a(arena, factor, akc);
                            let old = mat[r * nx + c];
                            let upd = zym_rules::simplify_fast(arena, sym_sub_a(arena, old, prod));
                            mat[r * nx + c] = normalize_textbook_rational(arena, upd, 48, 5);
                        }
                    }
                    let rkc = rhs[k];
                    if rkc != ExprId::ZERO {
                        let prod = sym_mul_a(arena, factor, rkc);
                        let upd = zym_rules::simplify_fast(arena, sym_sub_a(arena, rhs[r], prod));
                        rhs[r] = normalize_textbook_rational(arena, upd, 48, 5);
                    }
                }
            }
            for k in (0..nx).rev() {
                let piv = mat[k * nx + k];
                let mut acc = rhs[k];
                for c in (k + 1)..nx {
                    let akc = mat[k * nx + c];
                    let rc = rhs[c];
                    if akc != ExprId::ZERO && rc != ExprId::ZERO {
                        acc = sym_sub_a(arena, acc, sym_mul_a(arena, akc, rc));
                    }
                }
                let sol = zym_rules::simplify_fast(arena, sym_div_a(arena, acc, piv));
                rhs[k] = normalize_textbook_rational(arena, sol, 64, 5);
            }
            rhs
        } else {
            solve_symbolic_square(arena, &mat, &rhs, nx)?
        }
    };

    let mut vout = sym_add_a(
        arena,
        sym_mul_a(arena, avg.f[0], syms.vin),
        sym_mul_a(arena, avg.f[1], vf_val),
    );
    for i in 0..nx {
        vout = sym_add_a(arena, vout, sym_mul_a(arena, avg.c[i], x_ss[i]));
    }
    Ok((x_ss, zym_rules::simplify_fast(arena, vout)))
}

fn eval_row_with_syms(
    arena: &Arena,
    sub: &SymbolicSubSsa,
    row: usize,
    x: &[ExprId],
    syms: &SymbolicPowerSymbols,
) -> ExprId {
    let nx = sub.nx;
    let vf_val = syms.vf.unwrap_or(ExprId::ZERO);
    let mut acc = sym_add_a(
        arena,
        sym_mul_a(arena, sub.b[row * 2], syms.vin),
        sym_mul_a(arena, sub.b[row * 2 + 1], vf_val),
    );
    for j in 0..nx {
        let aij = sub.a[row * nx + j];
        if aij != ExprId::ZERO && x[j] != ExprId::ZERO {
            acc = sym_add_a(arena, acc, sym_mul_a(arena, aij, x[j]));
        }
    }
    acc
}

fn build_symbolic_gvd(
    arena: &Arena,
    s1: &SymbolicSubSsa,
    s2: &SymbolicSubSsa,
    avg: &SymbolicSubSsa,
    x_ss: &[ExprId],
    syms: &SymbolicPowerSymbols,
    nx: usize,
) -> Result<(ExprId, ExprId), CircuitError> {
    let vf_val = syms.vf.unwrap_or(ExprId::ZERO);
    let mut bd = Vec::with_capacity(nx);
    for i in 0..nx {
        let r1 = eval_row_with_syms(arena, s1, i, x_ss, syms);
        let r2 = eval_row_with_syms(arena, s2, i, x_ss, syms);
        bd.push(zym_rules::simplify_fast(arena, sym_sub_a(arena, r1, r2)));
    }
    let mut fd = sym_add_a(
        arena,
        sym_mul_a(arena, sym_sub_a(arena, s1.f[0], s2.f[0]), syms.vin),
        sym_mul_a(arena, sym_sub_a(arena, s1.f[1], s2.f[1]), vf_val),
    );
    for j in 0..nx {
        let dc = sym_sub_a(arena, s1.c[j], s2.c[j]);
        if dc != ExprId::ZERO {
            fd = sym_add_a(arena, fd, sym_mul_a(arena, dc, x_ss[j]));
        }
    }
    fd = zym_rules::simplify_fast(arena, fd);

    // Stamp M(s) = (s E - A_avg)^T
    let mut mt = vec![ExprId::ZERO; nx * nx];
    let n_ind = syms.ind_syms.len();
    for i in 0..nx {
        let e_i = if i < n_ind {
            syms.ind_syms[i]
        } else {
            syms.cap_syms[i - n_ind]
        };
        for j in 0..nx {
            let neg_a = if avg.a[i * nx + j] == ExprId::ZERO {
                ExprId::ZERO
            } else {
                arena.neg(RegionKind::Base, avg.a[i * nx + j])
            };
            let entry = if i == j {
                sym_add_a(arena, sym_mul_a(arena, syms.s, e_i), neg_a)
            } else {
                neg_a
            };
            // Transpose: mt[j, i] = m[i, j]
            mt[j * nx + i] = entry;
        }
    }

    // Solve M(s)^T z(s) = c_avg via closed 2x2 cofactor when nx == 2, or single-pass Laplace expansion when nx <= 6.
    let mut nz_stack = [(0usize, ExprId::ZERO); 6];
    let mut nz_len = 0usize;
    for (r, &cr) in avg.c.iter().enumerate() {
        if cr != ExprId::ZERO && nz_len < 6 {
            nz_stack[nz_len] = (r, cr);
            nz_len += 1;
        }
    }
    let (det_s, z_num) = if nz_len == 1 && nx == 2 {
        let (r0, c0) = nz_stack[0];
        let r1 = 1 - r0;
        let (a00, a01) = (mt[r0 * 2], mt[r0 * 2 + 1]);
        let (a10, a11) = (mt[r1 * 2], mt[r1 * 2 + 1]);
        let det = sym_sub_a(
            arena,
            sym_mul_a(arena, a00, a11),
            sym_mul_a(arena, a01, a10),
        );
        let z0 = sym_mul_a(arena, c0, a11);
        let z1 = if a10 == ExprId::ZERO {
            ExprId::ZERO
        } else {
            sym_mul_a(arena, c0, arena.neg(RegionKind::Base, a10))
        };
        (det, vec![z0, z1])
    } else if nz_len == 1 && nx <= 6 {
        let (r0, c0) = nz_stack[0];
        let mut a_reord = Vec::with_capacity(nx * nx);
        a_reord.extend_from_slice(&mt[r0 * nx..(r0 + 1) * nx]);
        for r in 0..nx {
            if r != r0 {
                a_reord.extend_from_slice(&mt[r * nx..(r + 1) * nx]);
            }
        }
        let mut memo = vec![None; 1usize << nx];
        let full_mask = ((1u32 << nx) - 1) as u16;
        let mut det = ExprId::ZERO;
        let mut z = vec![ExprId::ZERO; nx];
        for col in 0..nx {
            let minor = sparse_laplace_det_rec(
                arena,
                &a_reord,
                nx,
                1,
                full_mask & !(1u16 << col),
                &mut memo,
            );
            if minor == ExprId::ZERO {
                continue;
            }
            let signed_m = if col % 2 == 0 {
                minor
            } else {
                arena.neg(RegionKind::Base, minor)
            };
            z[col] = sym_mul_a(arena, c0, signed_m);
            let a0c = a_reord[col];
            if a0c != ExprId::ZERO {
                det = sym_add_a(arena, det, sym_mul_a(arena, a0c, signed_m));
            }
        }
        (det, z)
    } else if nx <= 6 {
        let det = super::sbg::sparse_laplace_det(arena, &mt, nx);
        let mut z = vec![ExprId::ZERO; nx];
        for col in 0..nx {
            let mut m_rep = mt.clone();
            for r in 0..nx {
                m_rep[r * nx + col] = avg.c[r];
            }
            z[col] = super::sbg::sparse_laplace_det(arena, &m_rep, nx);
        }
        (det, z)
    } else {
        return Err(CircuitError::Shape("PowerSsa state count > 6".into()));
    };

    if det_s == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }
    let mut num = if fd == ExprId::ZERO {
        ExprId::ZERO
    } else {
        sym_mul_a(arena, fd, det_s)
    };
    for j in 0..nx {
        if z_num[j] != ExprId::ZERO && bd[j] != ExprId::ZERO {
            num = sym_add_a(arena, num, sym_mul_a(arena, z_num[j], bd[j]));
        }
    }
    Ok((num, det_s))
}

#[allow(clippy::too_many_arguments)]
fn extract_symbolic_rhp_zero(
    arena: &Arena,
    gvd_num_raw: ExprId,
    s_sym: SymbolId,
    num_mon_buckets: &[Vec<FlatMonomial>],
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    wz_num: f64,
    cfg: &ApproxConfig,
) -> Option<ExprId> {
    let mat_bucket = |mons: &[FlatMonomial]| -> ExprId {
        if mons.is_empty() {
            ExprId::ZERO
        } else if mons.len() == 1 {
            materialize_monomial(arena, &mons[0])
        } else {
            let parts: Vec<ExprId> = mons
                .iter()
                .map(|m| materialize_monomial(arena, m))
                .collect();
            arena.add(RegionKind::Base, &parts)
        }
    };

    let buckets: Vec<Vec<FlatMonomial>> = if !num_mon_buckets.is_empty() {
        num_mon_buckets.to_vec()
    } else {
        let coeffs = zym_rules::poly_coeffs(arena, gvd_num_raw, s_sym).ok()?;
        let mut out = Vec::with_capacity(coeffs.len());
        let mut dm = HashMap::new();
        for &c in coeffs.iter().rev() {
            let mons = distribute_flat_monomials(
                arena,
                c,
                cfg.max_symbolic_terms,
                sym_map,
                memo,
                stack,
                1e-4,
                &mut dm,
            )
            .unwrap_or_else(|| vec![FlatMonomial::single(c, 0.0)]);
            out.push(mons);
        }
        out
    };

    if buckets.len() < 2 {
        return None;
    }

    // Pick the sign-flip pair `(k, k+1)` whose ratio `-v0/v1` matches `wz_num` closest
    let mut cands: Vec<(f64, usize, f64)> = Vec::with_capacity(buckets.len());
    for k in 0..(buckets.len() - 1) {
        if buckets[k].is_empty() || buckets[k + 1].is_empty() {
            continue;
        }
        let v0: f64 = buckets[k].iter().map(|m| m.val).sum();
        let v1: f64 = buckets[k + 1].iter().map(|m| m.val).sum();
        if v0 * v1 >= 0.0 || v1.abs() < 1e-30 {
            continue;
        }
        let cand_val = -v0 / v1;
        cands.push((rel_err_f64(cand_val, wz_num), k, cand_val));
    }
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best: Option<(f64, ExprId)> = None;
    for (_, k, cand_val) in cands.into_iter().take(1) {
        if best
            .as_ref()
            .is_some_and(|&(be, _)| rel_err_f64(cand_val, wz_num) > be * 4.0 + 0.5)
        {
            continue;
        }
        let neg_k: Vec<FlatMonomial> = if buckets[k].len() == 1 {
            let mut m = buckets[k][0].clone();
            m.neg = !m.neg;
            m.val = -m.val;
            vec![m]
        } else {
            let mut v = buckets[k].clone();
            for m in &mut v {
                m.neg = !m.neg;
                m.val = -m.val;
            }
            v
        };
        if neg_k.len() <= 2 && buckets[k + 1].len() <= 2 {
            let fb_n = mat_bucket(&neg_k);
            let fb_d = mat_bucket(&buckets[k + 1]);
            let direct = zym_rules::simplify_fast(arena, sym_div_a(arena, fb_n, fb_d));
            let clean = if super::report::fast_skip_mpoly_cancel(arena, direct) {
                direct
            } else {
                cancel_compact_rational(arena, direct)
            };
            let err = rel_err_f64(cand_val, wz_num);
            if best.as_ref().map_or(true, |&(be, _)| err < be) {
                best = Some((err, clean));
            }
            continue;
        }
        if buckets[k + 1].len() == 1
            && neg_k.len() <= 3
            && rel_err_f64(cand_val, wz_num) <= cfg.max_rel_error
        {
            let mut dm = buckets[k + 1][0];
            let mut nk = neg_k.clone();
            let remove_factor_at = |m: &mut FlatMonomial, idx: usize| {
                let len = m.len as usize;
                for t in idx..(len - 1) {
                    m.factors[t] = m.factors[t + 1];
                }
                m.factors[len - 1] = ExprId::ZERO;
                m.len -= 1;
            };
            let is_pow2_sym = |e: ExprId| -> Option<ExprId> {
                if arena.op(e) == zym_core::Op::Pow {
                    let ch = arena.children_of(e);
                    if ch.len() == 2
                        && arena.op(ch[0]) == zym_core::Op::Sym
                        && arena.op(ch[1]) == zym_core::Op::Int
                    {
                        if let Some(2) = arena
                            .coeff_of(ch[1])
                            .and_then(|c| arena.coeff_to_i64(RegionKind::Base, c))
                        {
                            return Some(ch[0]);
                        }
                    }
                }
                None
            };
            let mut i = 0usize;
            while i < dm.len as usize {
                let f = dm.factors[i];
                let mut pos_arr = [0usize; 3];
                let mut ok = true;
                for (mi, m) in nk.iter().enumerate() {
                    if let Some(pos) = m.factors[..m.len as usize].iter().position(|&x| x == f) {
                        pos_arr[mi] = pos;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    for mi in 0..nk.len() {
                        remove_factor_at(&mut nk[mi], pos_arr[mi]);
                    }
                    remove_factor_at(&mut dm, i);
                    continue;
                }
                if let Some(b) = is_pow2_sym(f) {
                    let mut ok_b = true;
                    for (mi, m) in nk.iter().enumerate() {
                        if let Some(pos) = m.factors[..m.len as usize].iter().position(|&x| x == b)
                        {
                            pos_arr[mi] = pos;
                        } else {
                            ok_b = false;
                            break;
                        }
                    }
                    if ok_b {
                        for mi in 0..nk.len() {
                            remove_factor_at(&mut nk[mi], pos_arr[mi]);
                        }
                        dm.factors[i] = b;
                        continue;
                    }
                }
                i += 1;
            }

            let base_sym = |e: ExprId| -> Option<ExprId> {
                match arena.op(e) {
                    zym_core::Op::Sym => Some(e),
                    zym_core::Op::Pow => {
                        Some(arena.children_of(e)[0]).filter(|&b| arena.op(b) == zym_core::Op::Sym)
                    }
                    _ => None,
                }
            };
            let shared_den_sym = dm.factors[..dm.len as usize]
                .iter()
                .filter_map(|&f| base_sym(f))
                .any(|ds| {
                    nk.iter().all(|m| {
                        m.factors[..m.len as usize]
                            .iter()
                            .filter_map(|&f| base_sym(f))
                            .any(|ms| ms == ds)
                    })
                });
            if !shared_den_sym {
                let fb_n_c = mat_bucket(&nk);
                let fb_d_c = materialize_monomial(arena, &dm);
                let clean = zym_rules::simplify_fast(arena, sym_div_a(arena, fb_n_c, fb_d_c));
                let err = rel_err_f64(cand_val, wz_num);
                if best.as_ref().map_or(true, |&(be, _)| err < be) {
                    best = Some((err, clean));
                }
                continue;
            }
        }
        let fb_n = mat_bucket(&neg_k);
        let fb_d = mat_bucket(&buckets[k + 1]);
        let (pruned, val, _) = sag_prune_ratio_from_monomials_val(
            arena,
            &neg_k,
            &buckets[k + 1],
            fb_n,
            fb_d,
            cand_val,
            cfg.max_rel_error,
            cfg.max_err_db,
            cfg.max_symbolic_terms,
            4,
        )
        .unwrap_or((sym_div_a(arena, fb_n, fb_d), cand_val, Vec::new()));
        let clean = if super::report::fast_skip_mpoly_cancel(arena, pruned) {
            pruned
        } else {
            cancel_compact_rational(arena, pruned)
        };
        let err = rel_err_f64(val, wz_num);
        if best.as_ref().map_or(true, |&(be, _)| err < be) {
            best = Some((err, clean));
        }
    }
    best.map(|(_, e)| normalize_textbook_rational(arena, e, 96, 6))
}

// ----------------------------------------------------------------------
// Stage 3B: Generic DCM Charge & Volt-Second Balance
// ----------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn solve_generic_dcm_m(
    arena: &Arena,
    s1: &SymbolicSubSsa,
    s2: &SymbolicSubSsa,
    stage: &ExtractedPowerStage,
    syms: &SymbolicPowerSymbols,
    m_sym_id: SymbolId,
    m_sym: ExprId,
    m_oracle: f64,
    sym_map: &mut HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
) -> Result<(ExprId, Vec<ExprId>), CircuitError> {
    let n_ind = stage.inductors.len();
    let n_cap = stage.capacitors.len();
    let out_c = stage.out_cap_idx;

    let inv = |e: ExprId| arena.pow(RegionKind::Base, e, arena.int(RegionKind::Base, -1));
    let eval_f = |e: ExprId,
                  smap: &HashMap<SymbolId, f64>,
                  mm: &mut HashMap<ExprId, f64>,
                  st: &mut Vec<(ExprId, bool)>|
     -> f64 { eval_expr_f64_cached(arena, e, smap, mm, st).unwrap_or(0.0) };

    // When diode forward drop V_f is absent, normalize all steady-state voltages by V_in
    // so `V_in` cancels identically before solving and never pollutes `M(D, K_e)`.
    let unit_scale = syms.vf.is_none() && stage.v_in.abs() > 1e-12;
    let mut syms_work = syms.clone();
    if unit_scale {
        syms_work.vin = ExprId::ONE;
    }
    let syms_u = &syms_work;

    // Express V_C in terms of M (or M * V_in) for out_cap and auxiliary capacitor voltages
    let mut vc_syms = vec![ExprId::ZERO; n_cap];
    let vo_expr = if unit_scale {
        m_sym
    } else {
        sym_mul_a(arena, m_sym, syms_u.vin)
    };
    vc_syms[out_c] = vo_expr;
    let mut aux_vc_ids = Vec::new();
    for r in 0..n_cap {
        if r != out_c {
            let sid = arena.symbol(&format!("V_{}", stage.capacitors[r].name));
            let aux_v = if unit_scale {
                stage.capacitors[r].vc_mean / stage.v_in
            } else {
                stage.capacitors[r].vc_mean
            };
            sym_map.insert(sid, aux_v);
            let eid = arena.intern_sym(RegionKind::Base, sid);
            vc_syms[r] = eid;
            aux_vc_ids.push((r, sid, eid, aux_v));
        }
    }

    let mut x_v = vec![ExprId::ZERO; n_ind + n_cap];
    for r in 0..n_cap {
        x_v[n_ind + r] = vc_syms[r];
    }

    // Read symbolic inductor voltages v_{L_j,1} and v_{L_j,2}
    let mut vl1 = Vec::with_capacity(n_ind);
    let mut vl2 = Vec::with_capacity(n_ind);
    for j in 0..n_ind {
        vl1.push(zym_rules::simplify_fast(
            arena,
            eval_row_with_syms(arena, s1, j, &x_v, syms_u),
        ));
        vl2.push(zym_rules::simplify_fast(
            arena,
            eval_row_with_syms(arena, s2, j, &x_v, syms_u),
        ));
    }

    // Eliminate auxiliary capacitor voltages (e.g. V_{C_1} in Ćuk / SEPIC) from
    // DC KVL loop invariant across phases (linear solve avoids spurious quadratic radicals),
    // falling back to quadratic volt-second determinant if needed.
    sym_map.insert(m_sym_id, m_oracle);
    if n_ind == 2 && aux_vc_ids.len() == 1 {
        let (aux_r, aux_sid, _, aux_num) = aux_vc_ids[0];
        let mut best_vc1 = None;
        for sigma in [1i32, -1] {
            let s1_lin = zym_rules::simplify_fast(
                arena,
                if sigma > 0 {
                    sym_add_a(arena, vl1[0], vl1[1])
                } else {
                    sym_sub_a(arena, vl1[0], vl1[1])
                },
            );
            let s2_lin = zym_rules::simplify_fast(
                arena,
                if sigma > 0 {
                    sym_add_a(arena, vl2[0], vl2[1])
                } else {
                    sym_sub_a(arena, vl2[0], vl2[1])
                },
            );
            let diff = zym_rules::simplify_fast(arena, sym_sub_a(arena, s1_lin, s2_lin));
            let diff_zero = diff == ExprId::ZERO || eval_f(diff, sym_map, memo, stack).abs() < 1e-9;
            if diff_zero {
                let lin_roots = zym_rules::solve::solve_expr(arena, s1_lin, aux_sid);
                let mut best_err = f64::INFINITY;
                for root in lin_roots {
                    let rv = eval_f(root, sym_map, memo, stack);
                    if rv.is_finite() {
                        let err = (rv - aux_num).abs();
                        if err < best_err {
                            best_err = err;
                            best_vc1 = Some(root);
                        }
                    }
                }
                if best_vc1.is_some() {
                    break;
                }
            }
        }
        if best_vc1.is_none() {
            let eq_vc1 = sym_sub_a(
                arena,
                sym_mul_a(arena, vl1[0], vl2[1]),
                sym_mul_a(arena, vl1[1], vl2[0]),
            );
            let roots = zym_rules::solve::solve_expr(arena, eq_vc1, aux_sid);
            let mut best_err = f64::INFINITY;
            for root in roots {
                let rv = eval_f(root, sym_map, memo, stack);
                if rv.is_finite() {
                    let err = (rv - aux_num).abs();
                    if err < best_err {
                        best_err = err;
                        best_vc1 = Some(root);
                    }
                }
            }
        }
        if let Some(vc1_sol) = best_vc1 {
            let vc1_clean =
                cancel_compact_rational(arena, zym_rules::simplify_fast(arena, vc1_sol));
            vc_syms[aux_r] = vc1_clean;
            let sub_pair = [(aux_sid, vc1_clean)];
            for j in 0..n_ind {
                vl1[j] = zym_rules::simplify_fast(arena, zym_rules::subs(arena, vl1[j], &sub_pair));
                vl2[j] = zym_rules::simplify_fast(arena, zym_rules::subs(arena, vl2[j], &sub_pair));
            }
        }
    }

    // Express D_2 from primary inductor volt-second balance: D_2 = -v_{L_0,1} D / v_{L_0,2}
    let d2_expr = sym_div_a(
        arena,
        arena.neg(RegionKind::Base, sym_mul_a(arena, vl1[0], syms.d)),
        vl2[0],
    );

    // Compute peak inductor current ripple contribution & diode average current
    // For single inductor: i_out_avg = gamma_1 * (0.5 * di_L * D) + gamma_2 * (0.5 * di_L * D_2)
    // For 2-inductor (Ćuk/SEPIC): i_D_pk = sum |alpha_{j,2}| * (|vl1_j| * D / (L_j * f_s)) and i_D_avg = 0.5 * i_D_pk * D_2 = |V_o| / R
    let half = arena.rat(RegionKind::Base, 1, 2);
    let out_row = n_ind + out_c;
    let mut abs_sign = |e: ExprId| -> ExprId {
        let v = eval_f(e, sym_map, memo, stack);
        if v < 0.0 {
            arena.neg(RegionKind::Base, e)
        } else {
            e
        }
    };

    let i_charge_avg = if n_ind == 1 {
        let l_fs = arena.mul(RegionKind::Base, &[syms_u.ind_syms[0], syms_u.fs]);
        let dil = sym_mul_a(
            arena,
            abs_sign(vl1[0]),
            sym_mul_a(arena, syms_u.d, inv(l_fs)),
        );
        let g1 = s1.a[out_row * s1.nx + 0];
        let g2 = s2.a[out_row * s2.nx + 0];
        let t1 = if g1 == ExprId::ZERO {
            ExprId::ZERO
        } else {
            arena.mul(RegionKind::Base, &[half, g1, dil, syms_u.d])
        };
        let t2 = if g2 == ExprId::ZERO {
            ExprId::ZERO
        } else {
            arena.mul(RegionKind::Base, &[half, g2, dil, d2_expr])
        };
        sym_add_a(arena, t1, t2)
    } else {
        // Multi-inductor DCM: diode peak current sum across inductors
        let mut i_dpk = ExprId::ZERO;
        for j in 0..n_ind {
            let l_fs = arena.mul(RegionKind::Base, &[syms_u.ind_syms[j], syms_u.fs]);
            let dil_j = sym_mul_a(
                arena,
                abs_sign(vl1[j]),
                sym_mul_a(arena, syms_u.d, inv(l_fs)),
            );
            let w_j = if s2.a[out_row * s2.nx + j] != ExprId::ZERO {
                abs_sign(s2.a[out_row * s2.nx + j])
            } else {
                ExprId::ONE
            };
            i_dpk = sym_add_a(arena, i_dpk, sym_mul_a(arena, w_j, dil_j));
        }
        arena.mul(RegionKind::Base, &[half, i_dpk, d2_expr])
    };

    let i_load_expr = sym_mul_a(arena, abs_sign(vo_expr), inv(syms_u.r_load));
    let balance_eq = sym_sub_a(arena, i_charge_avg, i_load_expr);

    // Fast closed-form linear/quadratic rational solver avoids heavy generic `solve_expr`
    let mut roots_m: Vec<ExprId> = Vec::new();
    let rn = zym_rules::rat_normal(arena, balance_eq);
    let (numer, _denom) = zym_rules::as_numer_denom_flat(arena, rn);
    if let Ok(coeffs_desc) = zym_rules::poly_coeffs(arena, numer, m_sym_id) {
        if coeffs_desc.len() == 2 && coeffs_desc[0] != ExprId::ZERO {
            let root = normalize_textbook_rational(
                arena,
                sym_div_a(
                    arena,
                    arena.neg(RegionKind::Base, coeffs_desc[1]),
                    coeffs_desc[0],
                ),
                48,
                5,
            );
            roots_m.push(root);
        } else if coeffs_desc.len() == 3 && coeffs_desc[0] != ExprId::ZERO {
            let b_n = normalize_textbook_rational(
                arena,
                sym_div_a(arena, coeffs_desc[1], coeffs_desc[0]),
                48,
                5,
            );
            let c_n = normalize_textbook_rational(
                arena,
                sym_div_a(arena, coeffs_desc[2], coeffs_desc[0]),
                48,
                5,
            );
            let two = arena.int(RegionKind::Base, 2);
            let four = arena.int(RegionKind::Base, 4);
            let disc = normalize_textbook_rational(
                arena,
                zym_rules::simplify_fast(
                    arena,
                    sym_sub_a(
                        arena,
                        arena.pow(RegionKind::Base, b_n, two),
                        sym_mul_a(arena, four, c_n),
                    ),
                ),
                64,
                5,
            );
            let sqrt_disc = arena.intern_fun(RegionKind::Base, zym_core::FunKind::Sqrt, &[disc]);
            let neg_b = arena.neg(RegionKind::Base, b_n);
            let inv_2 = arena.rat(RegionKind::Base, 1, 2);
            roots_m.push(zym_rules::simplify_fast(
                arena,
                sym_mul_a(arena, sym_add_a(arena, neg_b, sqrt_disc), inv_2),
            ));
            roots_m.push(zym_rules::simplify_fast(
                arena,
                sym_mul_a(arena, sym_sub_a(arena, neg_b, sqrt_disc), inv_2),
            ));
        }
    }
    if roots_m.is_empty() {
        roots_m = zym_rules::solve::solve_expr(arena, balance_eq, m_sym_id);
    }

    let mut best_m = None;
    let mut best_err = f64::INFINITY;
    for r in roots_m {
        let rv = eval_f(r, sym_map, memo, stack);
        if rv.is_finite() && rv * m_oracle > 0.0 {
            let err = rel_err_f64(rv, m_oracle);
            if err < best_err {
                best_err = err;
                best_m = Some(r);
            }
        }
    }

    let m_sol = best_m.ok_or_else(|| {
        CircuitError::Shape(
            "PowerSsa DCM symbolic solve did not yield a physical root for M".into(),
        )
    })?;
    let m_clean = normalize_textbook_rational(arena, zym_rules::simplify_fast(arena, m_sol), 64, 5);
    let sub_m = [(m_sym_id, m_clean)];
    for &(_, sid, _, _) in &aux_vc_ids {
        // Restore physical value in caller sym_map in case any caller symbol references it
        if let Some(pos) = aux_vc_ids.iter().position(|x| x.1 == sid) {
            let r_idx = aux_vc_ids[pos].0;
            sym_map.insert(sid, stage.capacitors[r_idx].vc_mean);
        }
    }
    let vc_final: Vec<ExprId> = vc_syms
        .into_iter()
        .map(|vc| {
            let subbed = zym_rules::subs(arena, vc, &sub_m);
            let physical = if unit_scale {
                sym_mul_a(arena, subbed, syms.vin)
            } else {
                subbed
            };
            zym_rules::simplify_fast(arena, physical)
        })
        .collect();
    Ok((m_clean, vc_final))
}
