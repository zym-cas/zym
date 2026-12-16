//! Template ②: Hard-Switching Power Electronics State-Space Averaging (SSA),
//! RHP Zero, & Ripple Symbolic Approximation.
//!
//! 1. **Zero-heuristic switch/diode discovery**: consumes `SwitchDeviceRecord`,
//!    `DiodeDeviceRecord`, `MutualInductance`, and passive netlist elements.
//! 2. **$O(M)$ CCM / DCM / BCM classification**: scans the converged single-period
//!    `ShootingPssPlan` trajectory (`< 5 us`, 0 extra solves), performing tight-coupling
//!    (`|k| > 0.85`) Flyback magnetizing-inductance reduction `(L_m, n, i_m(t))`.
//! 3. **Parasitic SBG screening**: compares full-parasitic numerical SSA (and
//!    `ShootingPssPlan::solve_vjp_from_traj_into` when parametric) against idealized
//!    sub-topologies, retaining significant `(R_on, R_L, R_esr, V_f)` only when needed.
//! 4. **CCM 2x2/3x3 Cramer SSA & DCM Charge Balance**: emits closed-form textbook
//!    `M(D)`, `G_vd(s)`, independently certified `rhp_zero`, `inductor_ripple`, and
//!    non-optional `output_ripple`, certified against `ShootingPssPlan::period_metrics`
//!    and full-parasitic numerical SSA `G_vd_num`.

use std::collections::HashMap;

use zym_core::{private_arena, Arena, ExprId, FunKind, RegionKind, ScratchScope, SymbolId};

use super::generalized_sag::{eval_expr_f64_cached, sag_prune_ratio_parts_with_sym_map};
use super::report::{
    finalize_and_bind_cached, is_certified, mag_err_db, rel_err_f64, ActiveRegime, ApproxConfig,
    ApproxReport, DropStage, DroppedTerm, PowerSsaApproxResult, PromoteCache, SensitivityEntry,
};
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConverterKind {
    Buck,
    Boost,
    BuckBoost,
    Flyback,
}

#[derive(Clone, Copy, Debug)]
struct ExtractedConverter {
    kind: ConverterKind,
    v_in: f64,
    duty: f64,
    f_s: f64,
    l_m: f64,
    n_ratio: f64,
    c_out: f64,
    r_load: f64,
    r_on: f64,
    r_l: f64,
    r_sec: f64,
    r_esr: f64,
    v_f: f64,
    v_out_mean: f64,
    v_out_ripple_pp: f64,
    i_l_metrics: ShootingPowerMetrics,
    d3_zero: f64,
}

/// Borrowed-state fast path for Template ②: reuses an already-compiled/solved
/// `ShootingPssPlan` and converged single-period `traj` (`< 0.5 ms` release).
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
    // Stage 1: Topology, Parasitic & O(M) Regime Extraction
    // ------------------------------------------------------------------
    let conv = extract_converter(netlist, plan, traj, req)?;
    let ke = match conv.kind {
        ConverterKind::Flyback => {
            2.0 * conv.n_ratio * conv.n_ratio * conv.l_m * conv.f_s / conv.r_load.max(1e-12)
        }
        _ => 2.0 * conv.l_m * conv.f_s / conv.r_load.max(1e-12),
    };
    let k_crit = match conv.kind {
        ConverterKind::Buck => (1.0 - conv.duty).max(0.0),
        ConverterKind::Boost => conv.duty * (1.0 - conv.duty) * (1.0 - conv.duty),
        ConverterKind::BuckBoost | ConverterKind::Flyback => (1.0 - conv.duty) * (1.0 - conv.duty),
    };

    let il_mean_abs = conv.i_l_metrics.mean.abs().max(1e-9);
    let il_min_rel = conv.i_l_metrics.min / il_mean_abs;
    let is_dcm =
        conv.d3_zero >= 0.03 && conv.i_l_metrics.min <= 0.03 * conv.i_l_metrics.max.abs().max(1e-9);
    let (active_regime, regime_margin) = if is_dcm {
        (ActiveRegime::PowerDcm, Some(k_crit - ke))
    } else if il_min_rel > 0.02 && conv.d3_zero < 0.03 {
        (ActiveRegime::PowerCcm, Some(il_min_rel))
    } else {
        (ActiveRegime::PowerBcm, Some(0.0))
    };

    // ------------------------------------------------------------------
    // Stage 2: Full-Parasitic Numerical SSA Oracle & Parasitic SBG
    // ------------------------------------------------------------------
    let full_ssa = NumericSsa2x2::from_converter(&conv, true);
    let m_oracle = conv.v_out_mean / conv.v_in.abs().max(1e-12);

    // Compute VJP adjoint sensitivities (optional parametric sensitivity table) +
    // ablation impacts for SBG pruning of (R_on, R_L, R_esr, V_f).
    let (mut keep_ron, mut keep_rl, mut keep_resr, mut keep_vf) = (
        conv.r_on > 1e-12,
        conv.r_l > 1e-12 || conv.r_sec > 1e-12,
        conv.r_esr > 1e-12,
        conv.v_f.abs() > 1e-12,
    );
    let sbg_budget = req.config.max_rel_error * req.config.sbg_error_fraction;
    let mut sensitivity_ranking = Vec::with_capacity(4);
    let mut sbg_drops = Vec::new();

    if !is_dcm {
        // Check parasitic ablations greedily from smallest impact to largest.
        let test_ablation = |k_ron: bool, k_rl: bool, k_resr: bool, k_vf: bool| -> bool {
            let mut sub = conv;
            if !k_ron {
                sub.r_on = 0.0;
            }
            if !k_rl {
                sub.r_l = 0.0;
                sub.r_sec = 0.0;
            }
            if !k_resr {
                sub.r_esr = 0.0;
            }
            if !k_vf {
                sub.v_f = 0.0;
            }
            let cand_ssa = NumericSsa2x2::from_converter(&sub, true);
            if rel_err_f64(cand_ssa.dc_gain_m, full_ssa.dc_gain_m) > sbg_budget {
                return false;
            }
            if rel_err_f64(cand_ssa.dc_gain_m, m_oracle) > req.config.max_rel_error * 0.9 {
                return false;
            }
            // Check G_vd(jw) across [0.05 f_lc, 5 f_lc] against full-parasitic numerical SSA.
            let w0 = full_ssa.resonant_omega.max(1.0);
            for k in 0..5 {
                let w = w0 * 10.0f64.powf(-1.0 + 0.5 * k as f64);
                let fc = full_ssa.eval_gvd_jw(w);
                let cc = cand_ssa.eval_gvd_jw(w);
                let fm = fc[0].hypot(fc[1]);
                let cm = cc[0].hypot(cc[1]);
                if rel_err_f64(cm, fm) > sbg_budget {
                    return false;
                }
            }
            // Also check RHP zero stability when present.
            if let (Some(fz), Some(cz)) = (full_ssa.rhp_zero_omega, cand_ssa.rhp_zero_omega) {
                if rel_err_f64(cz, fz) > sbg_budget {
                    return false;
                }
            } else if full_ssa.rhp_zero_omega.is_some() != cand_ssa.rhp_zero_omega.is_some() {
                return false;
            }
            true
        };

        let mut impacts = [
            ("R_on", conv.r_on, 0usize),
            ("R_L", conv.r_l + conv.r_sec, 1usize),
            ("R_esr", conv.r_esr, 2usize),
            ("V_f", conv.v_f, 3usize),
        ];
        // Compute ablation impact for each single parasitic.
        let single_impacts: [f64; 4] = [0, 1, 2, 3].map(|id| {
            let mut sub = conv;
            match id {
                0 => sub.r_on = 0.0,
                1 => {
                    sub.r_l = 0.0;
                    sub.r_sec = 0.0;
                }
                2 => sub.r_esr = 0.0,
                _ => sub.v_f = 0.0,
            }
            let s = NumericSsa2x2::from_converter(&sub, true);
            let mut imp = rel_err_f64(s.dc_gain_m, full_ssa.dc_gain_m);
            let w0 = full_ssa.resonant_omega.max(1.0);
            for k in 0..5 {
                let w = w0 * 10.0f64.powf(-1.0 + 0.5 * k as f64);
                let fc = full_ssa.eval_gvd_jw(w);
                let cc = s.eval_gvd_jw(w);
                imp = imp.max(rel_err_f64(cc[0].hypot(cc[1]), fc[0].hypot(fc[1])));
            }
            imp
        });
        // Sort ascending by impact and drop cumulative prefix while `test_ablation` passes.
        impacts.sort_by(|a, b| {
            single_impacts[a.2]
                .partial_cmp(&single_impacts[b.2])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for &(name, val, id) in &impacts {
            if val.abs() <= 1e-12 {
                continue;
            }
            let mut nk = (keep_ron, keep_rl, keep_resr, keep_vf);
            match id {
                0 => nk.0 = false,
                1 => nk.1 = false,
                2 => nk.2 = false,
                _ => nk.3 = false,
            }
            let can_drop = test_ablation(nk.0, nk.1, nk.2, nk.3);
            if can_drop {
                (keep_ron, keep_rl, keep_resr, keep_vf) = nk;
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
    } else {
        // DCM SBG check for diode V_f + switch R_on/R_L/R_esr
        let ideal_m_dcm = eval_dcm_m(conv.kind, conv.duty, ke, conv.n_ratio, 0.0, conv.v_in);
        if conv.v_f.abs() > 1e-12
            && rel_err_f64(ideal_m_dcm, m_oracle) <= sbg_budget.max(req.config.max_rel_error * 0.7)
        {
            keep_vf = false;
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic V_f={:.3e}", conv.v_f),
                stage: DropStage::SbgTopology,
                estimated_impact: rel_err_f64(ideal_m_dcm, m_oracle),
            });
        }
        keep_ron = false;
        keep_rl = false;
        keep_resr = false;
        if conv.r_on > 1e-12 {
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic R_on={:.3e}", conv.r_on),
                stage: DropStage::SbgTopology,
                estimated_impact: 0.0,
            });
        }
        if conv.r_esr > 1e-12
            && conv.r_esr * (conv.i_l_metrics.max) <= sbg_budget * conv.v_out_ripple_pp.max(1e-9)
        {
            keep_resr = false;
            sbg_drops.push(DroppedTerm {
                description: format!("parasitic R_esr={:.3e}", conv.r_esr),
                stage: DropStage::SbgTopology,
                estimated_impact: (conv.r_esr * conv.i_l_metrics.max)
                    / conv.v_out_ripple_pp.max(1e-9),
            });
        } else if conv.r_esr > 1e-12 {
            keep_resr = true;
        }
        sensitivity_ranking.push(SensitivityEntry {
            name: "V_f".to_string(),
            normalized_sensitivity: rel_err_f64(ideal_m_dcm, m_oracle),
            kept: keep_vf,
        });
    }

    // Add VJP periodic sensitivity if plan has parameters (zero extra LU).
    if plan.num_params() > 0 {
        if let Some(vout_u) = netlist.net().node_unknown(req.out_p) {
            let mut cot = vec![0.0f64; m_pts * n_unk];
            if plan.period_mean_cotangent_into(vout_u, &mut cot).is_ok() {
                let mut grads = vec![0.0f64; plan.num_params()];
                if plan
                    .solve_vjp_from_traj_into(req.params, 1, traj, &cot, &mut grads)
                    .is_ok()
                {
                    let denom = conv.v_out_mean.abs().max(1e-9);
                    for (p_idx, (pname, &g)) in
                        plan.param_names().iter().zip(grads.iter()).enumerate()
                    {
                        let ns = (g * req.params[p_idx] / denom).abs();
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

    // Also include core design parameters in ranking.
    sensitivity_ranking.push(SensitivityEntry {
        name: "D".to_string(),
        normalized_sensitivity: 1.0,
        kept: true,
    });
    sensitivity_ranking.sort_by(|a, b| {
        b.normalized_sensitivity
            .partial_cmp(&a.normalized_sensitivity)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // ------------------------------------------------------------------
    // Stage 3 & 4: Symbolic Synthesis in private_arena() + Promotion
    // ------------------------------------------------------------------
    let work_arena = private_arena();
    let _out_scope = ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let mut sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(16);
    let mut memo: HashMap<ExprId, f64> = HashMap::new();
    let mut stack: Vec<(ExprId, bool)> = Vec::new();

    let mut mk_sym = |name: &str, val: f64| -> ExprId {
        let s = work_arena.symbol(name);
        sym_map.insert(s, val);
        work_arena.intern_sym(RegionKind::Base, s)
    };
    let d_id = mk_sym("D", conv.duty);
    let one_m_d = work_arena.sub(RegionKind::Base, ExprId::ONE, d_id);
    let s_sym_id = work_arena.symbol("s");
    let s_id = work_arena.intern_sym(RegionKind::Base, s_sym_id);
    let vin_id = mk_sym("V_in", conv.v_in);
    let fs_id = mk_sym("f_s", conv.f_s);
    let l_name = if conv.kind == ConverterKind::Flyback {
        "L_m"
    } else {
        "L"
    };
    let l_id = mk_sym(l_name, conv.l_m);
    let c_id = mk_sym("C", conv.c_out);
    let r_id = mk_sym("R", conv.r_load);
    let n_id = if conv.kind == ConverterKind::Flyback {
        Some(mk_sym("n", conv.n_ratio))
    } else {
        None
    };
    let ron_id = if keep_ron {
        Some(mk_sym("R_on", conv.r_on))
    } else {
        None
    };
    let rl_id = if keep_rl {
        Some(mk_sym(
            "R_L",
            conv.r_l + conv.r_sec / (conv.n_ratio * conv.n_ratio),
        ))
    } else {
        None
    };
    let resr_id = if keep_resr {
        Some(mk_sym("R_esr", conv.r_esr))
    } else {
        None
    };
    let vf_id = if keep_vf {
        Some(mk_sym("V_f", conv.v_f))
    } else {
        None
    };

    let inv = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, -1));
    let sq = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, 2));

    let eval_f = |e: ExprId,
                  smap: &HashMap<SymbolId, f64>,
                  mm: &mut HashMap<ExprId, f64>,
                  st: &mut Vec<(ExprId, bool)>|
     -> f64 { eval_expr_f64_cached(&work_arena, e, smap, mm, st).unwrap_or(0.0) };

    if !is_dcm {
        // -------------------- CCM Closed-Form 2x2 Cramer SSA --------------------
        // Build symbolic 2x2 SSA matrices without upfront division until polynomial solve.
        // E = diag(L, C) * x_dot = A_avg x + b_in u -> M_avg = -A_avg
        // Let's keep state equation in standard unscaled power form (no division by L or C
        // until polynomial solve, avoiding fractions!):
        // Row 0: -L s * i_L + m00 * i_L + m01 * v_C + u0 = 0  (Wait: d/dt row = A00 i_L + A01 v_C + u0)
        let r1_expr = match (ron_id, rl_id) {
            (Some(ro), Some(rl)) => work_arena.add(RegionKind::Base, &[ro, rl]),
            (Some(ro), None) => ro,
            (None, Some(rl)) => rl,
            (None, None) => ExprId::ZERO,
        };
        let r2_expr = rl_id.unwrap_or(ExprId::ZERO);
        let par_r_rc = if let Some(rc) = resr_id {
            let sum = work_arena.add(RegionKind::Base, &[r_id, rc]);
            work_arena.mul(RegionKind::Base, &[r_id, rc, inv(sum)])
        } else {
            ExprId::ZERO
        };
        let k_c_expr = if let Some(rc) = resr_id {
            let sum = work_arena.add(RegionKind::Base, &[r_id, rc]);
            work_arena.mul(RegionKind::Base, &[r_id, inv(sum)])
        } else {
            ExprId::ONE
        };
        let inv_r_rc = if let Some(rc) = resr_id {
            inv(work_arena.add(RegionKind::Base, &[r_id, rc]))
        } else {
            inv(r_id)
        };

        // Construct M = s*diag(L, C) - A_avg, steady-state (-A_avg) X = B_avg U, and G_vd.
        let r1_eff = if keep_resr {
            work_arena.add(RegionKind::Base, &[r1_expr, par_r_rc])
        } else {
            r1_expr
        };
        let r2_eff = if keep_resr {
            work_arena.add(RegionKind::Base, &[r2_expr, par_r_rc])
        } else {
            r2_expr
        };
        let r2_par_only = par_r_rc;

        let (m00_dc, m01_dc, m10_dc, m11_dc, b0_dc, c_out_i_weight, c_out_v_weight) =
            match conv.kind {
                ConverterKind::Buck => {
                    let m00 = work_arena.add(
                        RegionKind::Base,
                        &[
                            work_arena.mul(RegionKind::Base, &[d_id, r1_eff]),
                            work_arena.mul(RegionKind::Base, &[one_m_d, r2_eff]),
                        ],
                    );
                    let m01 = k_c_expr;
                    let m10 = work_arena.neg(RegionKind::Base, k_c_expr);
                    let m11 = inv_r_rc;
                    let b0 = match vf_id {
                        Some(vf) => {
                            let num_t = work_arena.mul(RegionKind::Base, &[d_id, vin_id]);
                            let vf_t = work_arena.mul(RegionKind::Base, &[one_m_d, vf]);
                            work_arena.sub(RegionKind::Base, num_t, vf_t)
                        }
                        None => work_arena.mul(RegionKind::Base, &[d_id, vin_id]),
                    };
                    (m00, m01, m10, m11, b0, par_r_rc, k_c_expr)
                }
                ConverterKind::Boost => {
                    let r2_tot = if keep_resr {
                        work_arena.add(RegionKind::Base, &[r2_expr, r2_par_only])
                    } else {
                        r2_expr
                    };
                    let m00 = work_arena.add(
                        RegionKind::Base,
                        &[
                            work_arena.mul(RegionKind::Base, &[d_id, r1_expr]),
                            work_arena.mul(RegionKind::Base, &[one_m_d, r2_tot]),
                        ],
                    );
                    let m01 = work_arena.mul(RegionKind::Base, &[one_m_d, k_c_expr]);
                    let m10 = work_arena.neg(RegionKind::Base, m01);
                    let m11 = inv_r_rc;
                    let b0 = match vf_id {
                        Some(vf) => work_arena.sub(
                            RegionKind::Base,
                            vin_id,
                            work_arena.mul(RegionKind::Base, &[one_m_d, vf]),
                        ),
                        None => vin_id,
                    };
                    (
                        m00,
                        m01,
                        m10,
                        m11,
                        b0,
                        work_arena.mul(RegionKind::Base, &[one_m_d, par_r_rc]),
                        k_c_expr,
                    )
                }
                ConverterKind::BuckBoost => {
                    let r2_tot = if keep_resr {
                        work_arena.add(RegionKind::Base, &[r2_expr, r2_par_only])
                    } else {
                        r2_expr
                    };
                    let m00 = work_arena.add(
                        RegionKind::Base,
                        &[
                            work_arena.mul(RegionKind::Base, &[d_id, r1_expr]),
                            work_arena.mul(RegionKind::Base, &[one_m_d, r2_tot]),
                        ],
                    );
                    let m01 = work_arena.mul(RegionKind::Base, &[one_m_d, k_c_expr]);
                    let m10 = work_arena.neg(RegionKind::Base, m01);
                    let m11 = inv_r_rc;
                    let b0 = match vf_id {
                        Some(vf) => work_arena.sub(
                            RegionKind::Base,
                            work_arena.mul(RegionKind::Base, &[d_id, vin_id]),
                            work_arena.mul(RegionKind::Base, &[one_m_d, vf]),
                        ),
                        None => work_arena.mul(RegionKind::Base, &[d_id, vin_id]),
                    };
                    (
                        m00,
                        m01,
                        m10,
                        m11,
                        b0,
                        work_arena.mul(RegionKind::Base, &[one_m_d, par_r_rc]),
                        k_c_expr,
                    )
                }
                ConverterKind::Flyback => {
                    let n_ex = n_id.expect("flyback n");
                    let inv_n = inv(n_ex);
                    let inv_n2 = inv(sq(n_ex));
                    let r2_sec = if keep_resr {
                        work_arena.mul(
                            RegionKind::Base,
                            &[
                                work_arena.add(RegionKind::Base, &[r2_expr, r2_par_only]),
                                inv_n2,
                            ],
                        )
                    } else if keep_rl {
                        work_arena.mul(RegionKind::Base, &[r2_expr, inv_n2])
                    } else {
                        ExprId::ZERO
                    };
                    let m00 = work_arena.add(
                        RegionKind::Base,
                        &[
                            work_arena.mul(RegionKind::Base, &[d_id, r1_expr]),
                            work_arena.mul(RegionKind::Base, &[one_m_d, r2_sec]),
                        ],
                    );
                    let d_over_n = work_arena.mul(RegionKind::Base, &[one_m_d, inv_n]);
                    let m01 = work_arena.mul(RegionKind::Base, &[d_over_n, k_c_expr]);
                    let m10 = work_arena.neg(RegionKind::Base, m01);
                    let m11 = inv_r_rc;
                    let b0 = match vf_id {
                        Some(vf) => work_arena.sub(
                            RegionKind::Base,
                            work_arena.mul(RegionKind::Base, &[d_id, vin_id]),
                            work_arena.mul(RegionKind::Base, &[d_over_n, vf]),
                        ),
                        None => work_arena.mul(RegionKind::Base, &[d_id, vin_id]),
                    };
                    (
                        m00,
                        m01,
                        m10,
                        m11,
                        b0,
                        work_arena.mul(RegionKind::Base, &[d_over_n, par_r_rc]),
                        k_c_expr,
                    )
                }
            };

        // Unrolled 2x2 Cramer steady-state:
        // (-A_avg) X = B_avg U  where u0 = b0_dc, u1 = 0
        // det_dc = m00*m11 - m01*m10
        let m_det_dc = work_arena.sub(
            RegionKind::Base,
            work_arena.mul(RegionKind::Base, &[m00_dc, m11_dc]),
            work_arena.mul(RegionKind::Base, &[m01_dc, m10_dc]),
        );
        let il_dc_num = work_arena.mul(RegionKind::Base, &[b0_dc, m11_dc]);
        let vc_dc_num = work_arena.neg(
            RegionKind::Base,
            work_arena.mul(RegionKind::Base, &[m10_dc, b0_dc]),
        );
        let vout_dc_num = if keep_resr {
            work_arena.add(
                RegionKind::Base,
                &[
                    work_arena.mul(RegionKind::Base, &[c_out_v_weight, vc_dc_num]),
                    work_arena.mul(RegionKind::Base, &[c_out_i_weight, il_dc_num]),
                ],
            )
        } else {
            vc_dc_num
        };

        // Ideal closed-form check when no parasitics are kept for ultra-clean textbook M(D)
        let m_raw = if !keep_ron && !keep_rl && !keep_resr && !keep_vf {
            match conv.kind {
                ConverterKind::Buck => d_id,
                ConverterKind::Boost => inv(one_m_d),
                ConverterKind::BuckBoost => work_arena.mul(RegionKind::Base, &[d_id, inv(one_m_d)]),
                ConverterKind::Flyback => {
                    work_arena.mul(RegionKind::Base, &[n_id.expect("n"), d_id, inv(one_m_d)])
                }
            }
        } else {
            let m_cramer_num = work_arena.mul(RegionKind::Base, &[vout_dc_num, inv(vin_id)]);
            let m_cramer_num = zym_rules::simplify_fast(&work_arena, m_cramer_num);
            let m_den = zym_rules::simplify_fast(&work_arena, m_det_dc);
            let (pruned, _) = sag_prune_ratio_parts_with_sym_map(
                &work_arena,
                m_cramer_num,
                m_den,
                None,
                &sym_map,
                m_oracle,
                req.config.max_rel_error,
                req.config.max_err_db,
                req.config.max_symbolic_terms,
                4,
            )
            .unwrap_or((
                work_arena.mul(RegionKind::Base, &[m_cramer_num, inv(m_den)]),
                Vec::new(),
            ));
            pruned
        };

        let m_approx = eval_f(m_raw, &sym_map, &mut memo, &mut stack);
        let m_rel = rel_err_f64(m_approx, m_oracle);
        let m_db = mag_err_db(m_approx, m_oracle);
        let (m_out, m_latex, m_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            m_raw,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let conv_report = ApproxReport {
            formula: m_out,
            latex: m_latex,
            rel_error: m_rel,
            err_db: Some(m_db),
            oracle_value: m_oracle,
            approx_value: m_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(m_rel, Some(m_db), &req.config, true),
            symbol_bindings: m_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        };

        // -------------------- Control-to-Output G_vd(s) & RHP Zero --------------------
        // Use clean closed-form factored transfer when no parasitics kept; otherwise solve 2x2 Cramer symbolically.
        let s_l = work_arena.mul(RegionKind::Base, &[s_id, l_id]);
        let s_c = work_arena.mul(RegionKind::Base, &[s_id, c_id]);
        let (gvd_expr, wz_opt_expr) = if !keep_ron && !keep_rl && !keep_resr && !keep_vf {
            match conv.kind {
                ConverterKind::Buck => {
                    // G_vd(s) = V_in / (1 + s L / R + s^2 L C)
                    let sl_r = work_arena.mul(RegionKind::Base, &[s_l, inv(r_id)]);
                    let s2_lc = work_arena.mul(RegionKind::Base, &[sq(s_id), l_id, c_id]);
                    let den = work_arena.add(RegionKind::Base, &[ExprId::ONE, sl_r, s2_lc]);
                    (work_arena.mul(RegionKind::Base, &[vin_id, inv(den)]), None)
                }
                ConverterKind::Boost => {
                    // G_vd(s) = (V_in / (1 - D)^2) * (1 - s L / ((1 - D)^2 R)) / (1 + s L / ((1 - D)^2 R) + s^2 L C / (1 - D)^2)
                    // Equivalently normalized: V_in * (1 - s L / ((1 - D)^2 R)) / ((1 - D)^2 + s L / R + s^2 L C)
                    let d_p2 = sq(one_m_d);
                    let wz = work_arena.mul(RegionKind::Base, &[d_p2, r_id, inv(l_id)]);
                    let num = work_arena.mul(
                        RegionKind::Base,
                        &[
                            vin_id,
                            work_arena.sub(
                                RegionKind::Base,
                                ExprId::ONE,
                                work_arena.mul(RegionKind::Base, &[s_id, inv(wz)]),
                            ),
                        ],
                    );
                    let den = work_arena.add(
                        RegionKind::Base,
                        &[
                            d_p2,
                            work_arena.mul(RegionKind::Base, &[s_l, inv(r_id)]),
                            work_arena.mul(RegionKind::Base, &[sq(s_id), l_id, c_id]),
                        ],
                    );
                    (work_arena.mul(RegionKind::Base, &[num, inv(den)]), Some(wz))
                }
                ConverterKind::BuckBoost => {
                    // G_vd(s) = (V_in / (1 - D)^2) * (1 - s D L / ((1 - D)^2 R)) / (1 + s L / ((1 - D)^2 R) + s^2 L C / (1 - D)^2)
                    let d_p2 = sq(one_m_d);
                    let wz = work_arena.mul(RegionKind::Base, &[d_p2, r_id, inv(d_id), inv(l_id)]);
                    let num = work_arena.mul(
                        RegionKind::Base,
                        &[
                            vin_id,
                            work_arena.sub(
                                RegionKind::Base,
                                ExprId::ONE,
                                work_arena.mul(RegionKind::Base, &[s_id, inv(wz)]),
                            ),
                        ],
                    );
                    let den = work_arena.add(
                        RegionKind::Base,
                        &[
                            d_p2,
                            work_arena.mul(RegionKind::Base, &[s_l, inv(r_id)]),
                            work_arena.mul(RegionKind::Base, &[sq(s_id), l_id, c_id]),
                        ],
                    );
                    (work_arena.mul(RegionKind::Base, &[num, inv(den)]), Some(wz))
                }
                ConverterKind::Flyback => {
                    let n_ex = n_id.expect("n");
                    let d_p2 = sq(one_m_d);
                    let n2 = sq(n_ex);
                    // Flyback RHP zero: (1 - D)^2 R / (n^2 D L_m)
                    let wz = work_arena.mul(
                        RegionKind::Base,
                        &[d_p2, r_id, inv(n2), inv(d_id), inv(l_id)],
                    );
                    let num = work_arena.mul(
                        RegionKind::Base,
                        &[
                            n_ex,
                            vin_id,
                            work_arena.sub(
                                RegionKind::Base,
                                ExprId::ONE,
                                work_arena.mul(RegionKind::Base, &[s_id, inv(wz)]),
                            ),
                        ],
                    );
                    let den = work_arena.add(
                        RegionKind::Base,
                        &[
                            d_p2,
                            work_arena.mul(RegionKind::Base, &[s_l, n2, inv(r_id)]),
                            work_arena.mul(RegionKind::Base, &[sq(s_id), n2, l_id, c_id]),
                        ],
                    );
                    (work_arena.mul(RegionKind::Base, &[num, inv(den)]), Some(wz))
                }
            }
        } else {
            // Unrolled 2x2 symbolic Cramer with kept parasitics:
            // (s E + M_dc) x_hat = b_d d_hat
            let il_dc_expr = work_arena.mul(RegionKind::Base, &[il_dc_num, inv(m_det_dc)]);
            let vc_dc_expr = work_arena.mul(RegionKind::Base, &[vc_dc_num, inv(m_det_dc)]);
            let vf_val = vf_id.unwrap_or(ExprId::ZERO);
            let bd0 = match conv.kind {
                ConverterKind::Buck => {
                    let v_diff = work_arena.add(RegionKind::Base, &[vin_id, vf_val]);
                    let r_diff = work_arena.mul(
                        RegionKind::Base,
                        &[work_arena.sub(RegionKind::Base, r2_eff, r1_eff), il_dc_expr],
                    );
                    work_arena.add(RegionKind::Base, &[v_diff, r_diff])
                }
                ConverterKind::Boost | ConverterKind::BuckBoost => {
                    let n_v = match conv.kind {
                        ConverterKind::Boost => {
                            work_arena.add(RegionKind::Base, &[vc_dc_expr, vf_val])
                        }
                        _ => work_arena.add(RegionKind::Base, &[vin_id, vc_dc_expr, vf_val]),
                    };
                    let r_diff = work_arena.mul(
                        RegionKind::Base,
                        &[
                            work_arena.sub(RegionKind::Base, r2_eff, r1_expr),
                            il_dc_expr,
                        ],
                    );
                    work_arena.add(RegionKind::Base, &[n_v, r_diff])
                }
                ConverterKind::Flyback => {
                    let n_ex = n_id.expect("n");
                    let v_sec = work_arena.mul(
                        RegionKind::Base,
                        &[
                            work_arena.add(RegionKind::Base, &[vc_dc_expr, vf_val]),
                            inv(n_ex),
                        ],
                    );
                    work_arena.add(RegionKind::Base, &[vin_id, v_sec])
                }
            };
            let bd1 = match conv.kind {
                ConverterKind::Buck => ExprId::ZERO,
                ConverterKind::Boost | ConverterKind::BuckBoost => work_arena.neg(
                    RegionKind::Base,
                    work_arena.mul(RegionKind::Base, &[k_c_expr, il_dc_expr]),
                ),
                ConverterKind::Flyback => {
                    let n_ex = n_id.expect("n");
                    work_arena.neg(
                        RegionKind::Base,
                        work_arena.mul(RegionKind::Base, &[k_c_expr, il_dc_expr, inv(n_ex)]),
                    )
                }
            };
            let s00 = work_arena.add(RegionKind::Base, &[s_l, m00_dc]);
            let s11 = work_arena.add(RegionKind::Base, &[s_c, m11_dc]);
            let det_s = work_arena.sub(
                RegionKind::Base,
                work_arena.mul(RegionKind::Base, &[s00, s11]),
                work_arena.mul(RegionKind::Base, &[m01_dc, m10_dc]),
            );
            let num_vc = work_arena.sub(
                RegionKind::Base,
                work_arena.mul(RegionKind::Base, &[s00, bd1]),
                work_arena.mul(RegionKind::Base, &[m10_dc, bd0]),
            );
            let num_vo = if keep_resr {
                let num_il = work_arena.sub(
                    RegionKind::Base,
                    work_arena.mul(RegionKind::Base, &[bd0, s11]),
                    work_arena.mul(RegionKind::Base, &[m01_dc, bd1]),
                );
                work_arena.add(
                    RegionKind::Base,
                    &[
                        work_arena.mul(RegionKind::Base, &[c_out_v_weight, num_vc]),
                        work_arena.mul(RegionKind::Base, &[c_out_i_weight, num_il]),
                    ],
                )
            } else {
                num_vc
            };
            let g_raw = work_arena.mul(RegionKind::Base, &[num_vo, inv(det_s)]);
            let wz_opt = full_ssa.rhp_zero_omega.map(|wz_num| {
                // Derive reduced zero from symbolic `num_vc` linear s coefficient `-a0 / a1`
                let n_ex_opt = n_id;
                match conv.kind {
                    ConverterKind::Boost => {
                        let d_p2 = sq(one_m_d);
                        let eff_r = work_arena.sub(
                            RegionKind::Base,
                            work_arena.mul(RegionKind::Base, &[d_p2, r_id]),
                            r1_expr,
                        );
                        let candidate = work_arena.mul(RegionKind::Base, &[eff_r, inv(l_id)]);
                        let cv = eval_f(candidate, &sym_map, &mut memo, &mut stack);
                        if cv > 0.0 && rel_err_f64(cv, wz_num) <= req.config.max_rel_error {
                            candidate
                        } else {
                            let d_p2 = sq(one_m_d);
                            work_arena.mul(RegionKind::Base, &[d_p2, r_id, inv(l_id)])
                        }
                    }
                    ConverterKind::Flyback => {
                        let d_p2 = sq(one_m_d);
                        let n2 = sq(n_ex_opt.expect("n"));
                        work_arena.mul(
                            RegionKind::Base,
                            &[d_p2, r_id, inv(n2), inv(d_id), inv(l_id)],
                        )
                    }
                    _ => {
                        let d_p2 = sq(one_m_d);
                        work_arena.mul(RegionKind::Base, &[d_p2, r_id, inv(d_id), inv(l_id)])
                    }
                }
            });
            (g_raw, wz_opt)
        };

        // Certify G_vd(s) against FULL-PARASITIC numerical SSA across 5 frequencies!
        let gvd_sym_eval = |w: f64| -> [f64; 2] {
            let mut bmap = HashMap::new();
            for (&sid, &v) in &sym_map {
                bmap.insert(work_arena.symbols.name(sid).to_string(), v);
            }
            super::generalized_sag::eval_expr_complex_grid(&work_arena, gvd_expr, &bmap, "s", &[w])
                .map(|v| v[0])
                .unwrap_or([0.0, 0.0])
        };
        let mut max_gvd_rel = 0.0f64;
        let mut max_gvd_db = 0.0f64;
        let mut oracle_g0 = 0.0;
        let mut approx_g0 = 0.0;
        let w0_lc = full_ssa.resonant_omega.max(1.0);
        for k in 0..5 {
            let w = w0_lc * 10.0f64.powf(-1.0 + 0.5 * k as f64);
            let oc = full_ssa.eval_gvd_jw(w);
            let ac = gvd_sym_eval(w);
            let om = oc[0].hypot(oc[1]);
            let am = ac[0].hypot(ac[1]);
            if k == 0 {
                oracle_g0 = om;
                approx_g0 = am;
            }
            max_gvd_rel = max_gvd_rel.max(rel_err_f64(am, om));
            max_gvd_db = max_gvd_db.max(mag_err_db(am, om));
        }
        let (gvd_out, gvd_latex, gvd_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            gvd_expr,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let control_to_output = Some(ApproxReport {
            formula: gvd_out,
            latex: gvd_latex,
            rel_error: max_gvd_rel,
            err_db: Some(max_gvd_db),
            oracle_value: oracle_g0,
            approx_value: approx_g0,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(max_gvd_rel, Some(max_gvd_db), &req.config, true),
            symbol_bindings: gvd_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        });

        // Independently certify RHP zero against full-parasitic numerical `z_rhp_num`!
        let rhp_zero = match (wz_opt_expr, full_ssa.rhp_zero_omega) {
            (Some(wz_e), Some(wz_num)) if wz_num > 0.0 => {
                let wz_approx = eval_f(wz_e, &sym_map, &mut memo, &mut stack);
                let z_rel = rel_err_f64(wz_approx, wz_num);
                let z_db = mag_err_db(wz_approx, wz_num);
                let (z_out, z_latex, z_binds) = finalize_and_bind_cached(
                    out_arena,
                    &work_arena,
                    wz_e,
                    req.config.fold_parallel,
                    &sym_map,
                    &mut promote_cache,
                );
                Some(ApproxReport {
                    formula: z_out,
                    latex: z_latex,
                    rel_error: z_rel,
                    err_db: Some(z_db),
                    oracle_value: wz_num,
                    approx_value: wz_approx,
                    active_regime: active_regime.clone(),
                    regime_margin,
                    certified: is_certified(z_rel, Some(z_db), &req.config, wz_approx > 0.0),
                    symbol_bindings: z_binds,
                    sensitivity_ranking: sensitivity_ranking.clone(),
                    dropped_terms: sbg_drops.clone(),
                })
            }
            _ => None,
        };

        // -------------------- Inductor & Output Ripple --------------------
        let l_fs = work_arena.mul(RegionKind::Base, &[l_id, fs_id]);
        let dil_expr = match conv.kind {
            ConverterKind::Buck => {
                work_arena.mul(RegionKind::Base, &[vin_id, d_id, one_m_d, inv(l_fs)])
            }
            ConverterKind::Boost | ConverterKind::BuckBoost | ConverterKind::Flyback => {
                work_arena.mul(RegionKind::Base, &[vin_id, d_id, inv(l_fs)])
            }
        };
        let dil_approx = eval_f(dil_expr, &sym_map, &mut memo, &mut stack);
        let dil_oracle = conv.i_l_metrics.ripple_pp;
        let dil_rel = rel_err_f64(dil_approx, dil_oracle);
        let dil_db = mag_err_db(dil_approx, dil_oracle);
        let (dil_out, dil_latex, dil_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            dil_expr,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let inductor_ripple = ApproxReport {
            formula: dil_out,
            latex: dil_latex,
            rel_error: dil_rel,
            err_db: Some(dil_db),
            oracle_value: dil_oracle,
            approx_value: dil_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(dil_rel, Some(dil_db), &req.config, true),
            symbol_bindings: dil_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        };

        let dv_cap_expr = match conv.kind {
            ConverterKind::Buck => {
                // Delta V_o = Delta I_L / (8 C f_s) = V_in D (1 - D) / (8 L C f_s^2)
                let eight = work_arena.int(RegionKind::Base, 8);
                let den = work_arena.mul(RegionKind::Base, &[eight, l_id, c_id, sq(fs_id)]);
                work_arena.mul(RegionKind::Base, &[vin_id, d_id, one_m_d, inv(den)])
            }
            ConverterKind::Boost => {
                // V_out = V_in / (1 - D) -> Delta V_o = V_in D / ((1 - D) R C f_s)
                let den = work_arena.mul(RegionKind::Base, &[one_m_d, r_id, c_id, fs_id]);
                work_arena.mul(RegionKind::Base, &[vin_id, d_id, inv(den)])
            }
            ConverterKind::BuckBoost => {
                // |V_out| = V_in D / (1 - D) -> Delta V_o = V_in D^2 / ((1 - D) R C f_s)
                let den = work_arena.mul(RegionKind::Base, &[one_m_d, r_id, c_id, fs_id]);
                work_arena.mul(RegionKind::Base, &[vin_id, sq(d_id), inv(den)])
            }
            ConverterKind::Flyback => {
                let n_ex = n_id.expect("n");
                let den = work_arena.mul(RegionKind::Base, &[one_m_d, r_id, c_id, fs_id]);
                work_arena.mul(RegionKind::Base, &[n_ex, vin_id, sq(d_id), inv(den)])
            }
        };
        let dvo_expr = match resr_id {
            Some(rc) => {
                let esr_rip = match conv.kind {
                    ConverterKind::Buck => work_arena.mul(RegionKind::Base, &[dil_expr, rc]),
                    ConverterKind::Boost | ConverterKind::BuckBoost => {
                        let vo_approx = work_arena.mul(RegionKind::Base, &[vin_id, m_raw]);
                        let ipk = work_arena.add(
                            RegionKind::Base,
                            &[
                                work_arena
                                    .mul(RegionKind::Base, &[vo_approx, inv(one_m_d), inv(r_id)]),
                                work_arena.mul(
                                    RegionKind::Base,
                                    &[work_arena.rat(RegionKind::Base, 1, 2), dil_expr],
                                ),
                            ],
                        );
                        work_arena.mul(RegionKind::Base, &[ipk, rc])
                    }
                    ConverterKind::Flyback => {
                        let n_ex = n_id.expect("n");
                        let vo_approx = work_arena.mul(RegionKind::Base, &[vin_id, m_raw]);
                        let is_pk = work_arena.mul(
                            RegionKind::Base,
                            &[
                                inv(n_ex),
                                work_arena.add(
                                    RegionKind::Base,
                                    &[
                                        work_arena.mul(
                                            RegionKind::Base,
                                            &[n_ex, vo_approx, inv(one_m_d), inv(r_id)],
                                        ),
                                        work_arena.mul(
                                            RegionKind::Base,
                                            &[work_arena.rat(RegionKind::Base, 1, 2), dil_expr],
                                        ),
                                    ],
                                ),
                            ],
                        );
                        work_arena.mul(RegionKind::Base, &[is_pk, rc])
                    }
                };
                // Pick ESR-only vs cap+ESR based on closer match if cap+esr overshoots phase lag.
                let sum_e = work_arena.add(RegionKind::Base, &[dv_cap_expr, esr_rip]);
                let v_sum = eval_f(sum_e, &sym_map, &mut memo, &mut stack);
                let v_esr = eval_f(esr_rip, &sym_map, &mut memo, &mut stack);
                if (v_esr - conv.v_out_ripple_pp).abs() < (v_sum - conv.v_out_ripple_pp).abs() {
                    esr_rip
                } else {
                    sum_e
                }
            }
            None => dv_cap_expr,
        };
        let dvo_approx = eval_f(dvo_expr, &sym_map, &mut memo, &mut stack);
        let dvo_oracle = conv.v_out_ripple_pp;
        let dvo_rel = rel_err_f64(dvo_approx, dvo_oracle);
        let dvo_db = mag_err_db(dvo_approx, dvo_oracle);
        let (dvo_out, dvo_latex, dvo_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            dvo_expr,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let output_ripple = ApproxReport {
            formula: dvo_out,
            latex: dvo_latex,
            rel_error: dvo_rel,
            err_db: Some(dvo_db),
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
        });
    }

    // -------------------- DCM Reduced-Order Charge-Balance --------------------
    let two = work_arena.int(RegionKind::Base, 2);
    let four = work_arena.int(RegionKind::Base, 4);
    let half = work_arena.rat(RegionKind::Base, 1, 2);
    let ke_sym_id = work_arena.symbol("K_e");
    sym_map.insert(ke_sym_id, ke);
    let ke_id = match conv.kind {
        ConverterKind::Flyback => {
            let n_ex = n_id.expect("n");
            work_arena.mul(RegionKind::Base, &[two, sq(n_ex), l_id, fs_id, inv(r_id)])
        }
        _ => work_arena.mul(RegionKind::Base, &[two, l_id, fs_id, inv(r_id)]),
    };

    let vf_norm = vf_id.map(|vf| work_arena.mul(RegionKind::Base, &[vf, inv(vin_id)]));
    let m_dcm_expr = match conv.kind {
        ConverterKind::Buck => {
            // M = 2 / (1 + sqrt(1 + 4 K_e / D^2))
            let ratio = work_arena.mul(RegionKind::Base, &[four, ke_id, inv(sq(d_id))]);
            let inner = work_arena.add(RegionKind::Base, &[ExprId::ONE, ratio]);
            let sqr = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[inner]);
            let den = work_arena.add(RegionKind::Base, &[ExprId::ONE, sqr]);
            let base_m = work_arena.mul(RegionKind::Base, &[two, inv(den)]);
            match vf_norm {
                Some(vfn) => work_arena.sub(RegionKind::Base, base_m, vfn),
                None => base_m,
            }
        }
        ConverterKind::Boost => {
            // M = ((1 - V_f/V_in) + sqrt((1 - V_f/V_in)^2 + 4 D^2 / K_e)) / 2
            let b_term = match vf_norm {
                Some(vfn) => work_arena.sub(RegionKind::Base, ExprId::ONE, vfn),
                None => ExprId::ONE,
            };
            let four_d2_ke = work_arena.mul(RegionKind::Base, &[four, sq(d_id), inv(ke_id)]);
            let disc = work_arena.add(RegionKind::Base, &[sq(b_term), four_d2_ke]);
            let sqr = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[disc]);
            let num = work_arena.add(RegionKind::Base, &[b_term, sqr]);
            work_arena.mul(RegionKind::Base, &[half, num])
        }
        ConverterKind::BuckBoost => {
            let root = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[inv(ke_id)]);
            let base_m = work_arena.mul(RegionKind::Base, &[d_id, root]);
            match vf_norm {
                Some(vfn) => {
                    let half_vf = work_arena.mul(RegionKind::Base, &[half, vfn]);
                    let rad = work_arena.add(
                        RegionKind::Base,
                        &[
                            sq(half_vf),
                            work_arena.mul(RegionKind::Base, &[sq(d_id), inv(ke_id)]),
                        ],
                    );
                    let srad = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[rad]);
                    work_arena.sub(RegionKind::Base, srad, half_vf)
                }
                None => base_m,
            }
        }
        ConverterKind::Flyback => {
            let n_ex = n_id.expect("n");
            if let Some(vfn) = vf_norm {
                let half_vf = work_arena.mul(RegionKind::Base, &[half, vfn]);
                let rad = work_arena.add(
                    RegionKind::Base,
                    &[
                        sq(half_vf),
                        work_arena.mul(RegionKind::Base, &[sq(n_ex), sq(d_id), inv(ke_id)]),
                    ],
                );
                let srad = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[rad]);
                work_arena.sub(RegionKind::Base, srad, half_vf)
            } else {
                let inv_ke_root =
                    work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[inv(ke_id)]);
                work_arena.mul(RegionKind::Base, &[n_ex, d_id, inv_ke_root])
            }
        }
    };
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
        oracle_value: m_oracle,
        approx_value: m_dcm_approx,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(m_dcm_rel, Some(m_dcm_db), &req.config, true),
        symbol_bindings: m_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: sbg_drops.clone(),
    };

    let l_fs = work_arena.mul(RegionKind::Base, &[l_id, fs_id]);
    let dil_dcm_expr = match conv.kind {
        ConverterKind::Buck => {
            let vout_sym = work_arena.mul(RegionKind::Base, &[vin_id, m_dcm_expr]);
            let diff = work_arena.sub(RegionKind::Base, vin_id, vout_sym);
            work_arena.mul(RegionKind::Base, &[diff, d_id, inv(l_fs)])
        }
        _ => work_arena.mul(RegionKind::Base, &[vin_id, d_id, inv(l_fs)]),
    };
    let dil_approx = eval_f(dil_dcm_expr, &sym_map, &mut memo, &mut stack);
    let dil_oracle = conv.i_l_metrics.ripple_pp;
    let dil_rel = rel_err_f64(dil_approx, dil_oracle);
    let dil_db = mag_err_db(dil_approx, dil_oracle);
    let (dil_out, dil_latex, dil_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        dil_dcm_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let inductor_ripple = ApproxReport {
        formula: dil_out,
        latex: dil_latex,
        rel_error: dil_rel,
        err_db: Some(dil_db),
        oracle_value: dil_oracle,
        approx_value: dil_approx,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(dil_rel, Some(dil_db), &req.config, true),
        symbol_bindings: dil_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: sbg_drops.clone(),
    };

    // DCM output ripple via excess triangular charge integration:
    // Delta V_C = (V_o / (R C f_s)) * (1 - I_o / I_D_pk)^2
    let vo_expr = work_arena.mul(RegionKind::Base, &[vin_id, m_dcm_expr]);
    let io_expr = work_arena.mul(RegionKind::Base, &[vo_expr, inv(r_id)]);
    let i_dpk_expr = match conv.kind {
        ConverterKind::Flyback => {
            work_arena.mul(RegionKind::Base, &[dil_dcm_expr, inv(n_id.expect("n"))])
        }
        _ => dil_dcm_expr,
    };
    let ratio_io = work_arena.mul(RegionKind::Base, &[io_expr, inv(i_dpk_expr)]);
    let one_m = work_arena.sub(RegionKind::Base, ExprId::ONE, ratio_io);
    let dv_c_dcm = work_arena.mul(
        RegionKind::Base,
        &[
            vo_expr,
            sq(one_m),
            inv(work_arena.mul(RegionKind::Base, &[r_id, c_id, fs_id])),
        ],
    );
    let dvo_dcm_expr = match resr_id {
        Some(rc) => {
            let esr_e = work_arena.mul(RegionKind::Base, &[i_dpk_expr, rc]);
            work_arena.add(RegionKind::Base, &[dv_c_dcm, esr_e])
        }
        None => dv_c_dcm,
    };
    let dvo_approx = eval_f(dvo_dcm_expr, &sym_map, &mut memo, &mut stack);
    let dvo_oracle = conv.v_out_ripple_pp;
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
    })
}

fn eval_dcm_m(kind: ConverterKind, d: f64, ke: f64, n_ratio: f64, v_f: f64, v_in: f64) -> f64 {
    let vfn = v_f / v_in.abs().max(1e-12);
    match kind {
        ConverterKind::Buck => (2.0 / (1.0 + (1.0 + 4.0 * ke / (d * d)).sqrt())) - vfn,
        ConverterKind::Boost => {
            let b = 1.0 - vfn;
            0.5 * (b + (b * b + 4.0 * d * d / ke.max(1e-12)).sqrt())
        }
        ConverterKind::BuckBoost => {
            let h = 0.5 * vfn;
            (h * h + (d * d) / ke.max(1e-12)).sqrt() - h
        }
        ConverterKind::Flyback => {
            let h = 0.5 * vfn;
            (h * h + (n_ratio * n_ratio * d * d) / ke.max(1e-12)).sqrt() - h
        }
    }
}

/// Compact 2x2 numerical state-space matrix evaluator for full-parasitic Oracle certification.
struct NumericSsa2x2 {
    l_m: f64,
    c_out: f64,
    m00_dc: f64,
    m01_dc: f64,
    m10_dc: f64,
    m11_dc: f64,
    c_out_i: f64,
    c_out_v: f64,
    bd0: f64,
    bd1: f64,
    dc_gain_m: f64,
    resonant_omega: f64,
    rhp_zero_omega: Option<f64>,
}

impl NumericSsa2x2 {
    fn from_converter(c: &ExtractedConverter, compute_rhs: bool) -> Self {
        let r1 = c.r_on + c.r_l;
        let r2 = c.r_l;
        let par_r_rc = if c.r_esr > 0.0 {
            (c.r_load * c.r_esr) / (c.r_load + c.r_esr)
        } else {
            0.0
        };
        let k_c = c.r_load / (c.r_load + c.r_esr);
        let inv_r_rc = 1.0 / (c.r_load + c.r_esr).max(1e-12);
        let d = c.duty;
        let dp = 1.0 - d;
        let n = c.n_ratio;

        let (m00_dc, m01_dc, m10_dc, m11_dc, b0_dc, c_out_i, c_out_v) = match c.kind {
            ConverterKind::Buck => {
                let r1e = r1 + par_r_rc;
                let r2e = r2 + par_r_rc;
                (
                    d * r1e + dp * r2e,
                    k_c,
                    -k_c,
                    inv_r_rc,
                    d * c.v_in - dp * c.v_f,
                    par_r_rc,
                    k_c,
                )
            }
            ConverterKind::Boost => {
                let r2e = r2 + par_r_rc;
                (
                    d * r1 + dp * r2e,
                    dp * k_c,
                    -dp * k_c,
                    inv_r_rc,
                    c.v_in - dp * c.v_f,
                    dp * par_r_rc,
                    k_c,
                )
            }
            ConverterKind::BuckBoost => {
                let r2e = r2 + par_r_rc;
                (
                    d * r1 + dp * r2e,
                    dp * k_c,
                    -dp * k_c,
                    inv_r_rc,
                    d * c.v_in - dp * c.v_f,
                    dp * par_r_rc,
                    k_c,
                )
            }
            ConverterKind::Flyback => {
                let r2e = (c.r_sec + par_r_rc) / (n * n);
                let dn = dp / n;
                (
                    d * r1 + dp * r2e,
                    dn * k_c,
                    -dn * k_c,
                    inv_r_rc,
                    d * c.v_in - dn * c.v_f,
                    dn * par_r_rc,
                    k_c,
                )
            }
        };
        let det_dc = m00_dc * m11_dc - m01_dc * m10_dc;
        let il_dc = if det_dc.abs() > 1e-30 {
            (b0_dc * m11_dc) / det_dc
        } else {
            0.0
        };
        let vc_dc = if det_dc.abs() > 1e-30 {
            (-m10_dc * b0_dc) / det_dc
        } else {
            0.0
        };
        let vout_dc = c_out_v * vc_dc + c_out_i * il_dc;
        let dc_gain_m = vout_dc / c.v_in.abs().max(1e-12);
        let resonant_omega = (det_dc.abs() / (c.l_m * c.c_out).max(1e-30)).sqrt();

        let (bd0, bd1) = if compute_rhs {
            match c.kind {
                ConverterKind::Buck => (
                    c.v_in + c.v_f + (r2 + par_r_rc - (r1 + par_r_rc)) * il_dc,
                    0.0,
                ),
                ConverterKind::Boost => {
                    (vc_dc + c.v_f + (r2 + par_r_rc - r1) * il_dc, -k_c * il_dc)
                }
                ConverterKind::BuckBoost => (
                    c.v_in + vc_dc + c.v_f + (r2 + par_r_rc - r1) * il_dc,
                    -k_c * il_dc,
                ),
                ConverterKind::Flyback => (
                    c.v_in + (vc_dc + c.v_f) / n + ((c.r_sec + par_r_rc) / (n * n) - r1) * il_dc,
                    -k_c * il_dc / n,
                ),
            }
        } else {
            (0.0, 0.0)
        };

        // G_vd(s) numerator in `num_vo(s) = a0 + a1 * s + a2 * s^2`:
        // num_vc(s) = (s*L + m00)*bd1 - m10*bd0 = (-m10*bd0 + m00*bd1) + (L*bd1)*s
        // num_il(s) = bd0*(s*C + m11) - m01*bd1 = (bd0*m11 - m01*bd1) + (C*bd0)*s
        let a0 = c_out_v * (-m10_dc * bd0 + m00_dc * bd1) + c_out_i * (bd0 * m11_dc - m01_dc * bd1);
        let a1 = c_out_v * (c.l_m * bd1) + c_out_i * (c.c_out * bd0);
        // Zero ignoring ESR left-half-plane zero, i.e. check `num_vc(s)`:
        let vc_a0 = -m10_dc * bd0 + m00_dc * bd1;
        let vc_a1 = c.l_m * bd1;
        let rhp_zero_omega = if vc_a0 * vc_a1 < 0.0 && vc_a1.abs() > 1e-30 {
            let z = -vc_a0 / vc_a1;
            if z > 0.0 {
                Some(z)
            } else {
                None
            }
        } else {
            let _ = (a0, a1);
            None
        };

        Self {
            l_m: c.l_m,
            c_out: c.c_out,
            m00_dc,
            m01_dc,
            m10_dc,
            m11_dc,
            c_out_i,
            c_out_v,
            bd0,
            bd1,
            dc_gain_m,
            resonant_omega,
            rhp_zero_omega,
        }
    }

    #[inline]
    fn eval_gvd_jw(&self, w: f64) -> [f64; 2] {
        // s = j w
        let s00 = [self.m00_dc, w * self.l_m];
        let s11 = [self.m11_dc, w * self.c_out];
        let cmul =
            |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
        let cdiv = |a: [f64; 2], b: [f64; 2]| {
            let d = b[0] * b[0] + b[1] * b[1];
            if d == 0.0 {
                [0.0, 0.0]
            } else {
                [
                    (a[0] * b[0] + a[1] * b[1]) / d,
                    (a[1] * b[0] - a[0] * b[1]) / d,
                ]
            }
        };
        let p = cmul(s00, s11);
        let det = [p[0] - self.m01_dc * self.m10_dc, p[1]];
        let num_vc = [
            self.m00_dc * self.bd1 - self.m10_dc * self.bd0,
            w * self.l_m * self.bd1,
        ];
        let num_il = [
            self.bd0 * self.m11_dc - self.m01_dc * self.bd1,
            w * self.c_out * self.bd0,
        ];
        let num_vo = [
            self.c_out_v * num_vc[0] + self.c_out_i * num_il[0],
            self.c_out_v * num_vc[1] + self.c_out_i * num_il[1],
        ];
        cdiv(num_vo, det)
    }
}

fn extract_converter(
    netlist: &NonlinearNetlist,
    plan: &ShootingPssPlan,
    traj: &[f64],
    req: &PowerSsaRequest<'_>,
) -> Result<ExtractedConverter, CircuitError> {
    let n_unk = plan.unknowns();
    let m_pts = plan.num_points();
    let weights = plan.quad_weights();
    let period = plan.period();
    let f_s = 1.0 / period.max(1e-30);

    let mut net_param_syms: HashMap<SymbolId, f64> = HashMap::with_capacity(netlist.param_count());
    for (idx, &sym) in netlist.param_symbols().iter().enumerate() {
        net_param_syms.insert(sym, req.params[idx]);
    }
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

    // Output voltage trajectory metrics.
    let out_p_u = netlist.net().node_unknown(req.out_p);
    let out_n_u = netlist.net().node_unknown(req.out_n);
    let mut v_out_mean = 0.0f64;
    let mut v_out_min = f64::INFINITY;
    let mut v_out_max = f64::NEG_INFINITY;
    for (m, &w) in weights.iter().enumerate() {
        let vp = out_p_u.map_or(0.0, |u| traj[m * n_unk + u]);
        let vn = out_n_u.map_or(0.0, |u| traj[m * n_unk + u]);
        let v = vp - vn;
        v_out_mean += w * v;
        v_out_min = v_out_min.min(v);
        v_out_max = v_out_max.max(v);
    }
    let v_out_ripple_pp = (v_out_max - v_out_min).max(0.0);
    let out_pos_sign = if v_out_mean < 0.0 { -1.0 } else { 1.0 };
    let v_out_mean_abs = v_out_mean.abs();

    // Waveform source set so we distinguish DC V_in from gate drive V_ctrl.
    let wf_elems: Vec<usize> = netlist.waveforms().iter().map(|&(idx, _)| idx).collect();
    let in_idx = req
        .input_source
        .or_else(|| {
            netlist
                .net()
                .elements()
                .iter()
                .enumerate()
                .position(|(idx, e)| matches!(e, Element::Vsrc { .. }) && !wf_elems.contains(&idx))
        })
        .ok_or_else(|| CircuitError::Shape("PowerSsa requires a DC input Vsrc".into()))?;
    let (vin_p, vin_n, v_in) = match netlist.net().elements()[in_idx] {
        Element::Vsrc { p, n, val, .. } => (p, n, resolve_val(val)?.abs()),
        _ => {
            return Err(CircuitError::Shape(
                "PowerSsa input_source must be a Vsrc".into(),
            ))
        }
    };

    // Primary switch & duty cycle extraction.
    let sw_rec = netlist
        .switch_devices()
        .first()
        .ok_or_else(|| CircuitError::Shape("PowerSsa requires a smooth switch device".into()))?;
    let r_on = resolve_val(sw_rec.ron)?;
    let vth = resolve_val(sw_rec.vth)?;
    let cp_u = netlist.net().node_unknown(sw_rec.ctrl_p);
    let cn_u = netlist.net().node_unknown(sw_rec.ctrl_n);
    let mut is_on = vec![false; m_pts];
    let mut d_measured = 0.0f64;
    for (m, &w) in weights.iter().enumerate() {
        let vc =
            cp_u.map_or(0.0, |u| traj[m * n_unk + u]) - cn_u.map_or(0.0, |u| traj[m * n_unk + u]);
        if vc > vth {
            is_on[m] = true;
            d_measured += w;
        }
    }
    let duty = req.duty_cycle.unwrap_or_else(|| {
        if d_measured > 0.01 && d_measured < 0.99 {
            d_measured
        } else {
            // Fallback check pulse waveform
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
            0.5
        }
    });

    // Primary diode detection & effective forward voltage drop V_f.
    let diode_rec = netlist.diode_devices().first();
    let v_f = if let Some(d_rec) = diode_rec {
        let dp_u = netlist.net().node_unknown(d_rec.p);
        let dn_u = netlist.net().node_unknown(d_rec.n);
        let mut w_sum = 0.0f64;
        let mut vf_sum = 0.0f64;
        for (m, &w) in weights.iter().enumerate() {
            if !is_on[m] {
                let vd = dp_u.map_or(0.0, |u| traj[m * n_unk + u])
                    - dn_u.map_or(0.0, |u| traj[m * n_unk + u]);
                if vd > 0.05 {
                    w_sum += w;
                    vf_sum += w * vd;
                }
            }
        }
        if w_sum > 1e-4 {
            (vf_sum / w_sum).max(0.0)
        } else {
            0.0
        }
    } else {
        0.0
    };

    // Node degree map for series DCR / ESR path collapsing (count ALL connected elements & devices
    // so switching nodes, Vsrcs, or snubber junctions are never misclassified as internal series nodes).
    let n_nodes = netlist.nodes() as usize;
    let mut node_deg = vec![0usize; n_nodes];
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
    for sw in netlist.switch_devices() {
        for nd in [sw.out_p, sw.out_n] {
            if (nd.0 as usize) < n_nodes {
                node_deg[nd.0 as usize] += 1;
            }
        }
    }
    for d in netlist.diode_devices() {
        for nd in [d.p, d.n] {
            if (nd.0 as usize) < n_nodes {
                node_deg[nd.0 as usize] += 1;
            }
        }
    }
    node_deg[GND.0 as usize] = 999;

    // Extract load R and output capacitor C + R_esr around `(out_p, out_n)`.
    let mut r_load = f64::INFINITY;
    let mut c_out = 0.0f64;
    let mut r_esr = 0.0f64;
    for el in netlist.net().elements() {
        match *el {
            Element::Resistor { p, n, val } => {
                if (p == req.out_p && n == req.out_n) || (p == req.out_n && n == req.out_p) {
                    let rv = resolve_val(val)?;
                    if rv > 0.0 {
                        r_load = r_load.min(rv);
                    }
                } else if p == req.out_p || n == req.out_p {
                    let other = if p == req.out_p { n } else { p };
                    if other != GND && node_deg.get(other.0 as usize).copied().unwrap_or(0) == 2 {
                        // Series ESR resistor + capacitor to out_n?
                        for el2 in netlist.net().elements() {
                            if let Element::Capacitor {
                                p: cp,
                                n: cn,
                                val: cv,
                            } = *el2
                            {
                                if (cp == other && cn == req.out_n)
                                    || (cn == other && cp == req.out_n)
                                {
                                    r_esr = resolve_val(val)?;
                                    c_out += resolve_val(cv)?;
                                }
                            }
                        }
                    }
                }
            }
            Element::Capacitor { p, n, val } => {
                if (p == req.out_p && n == req.out_n) || (p == req.out_n && n == req.out_p) {
                    c_out += resolve_val(val)?;
                }
            }
            _ => {}
        }
    }
    if !r_load.is_finite() || c_out <= 0.0 {
        return Err(CircuitError::Shape(
            "PowerSsa could not locate output load resistor and filter capacitor".into(),
        ));
    }

    // Helper: sum small series DCR resistors attached via degree-2 nodes to `nd`.
    let sum_series_r = |nd: NodeId| -> f64 {
        let mut r_sum = 0.0f64;
        if nd != GND && node_deg.get(nd.0 as usize).copied().unwrap_or(99) == 2 {
            for el in netlist.net().elements() {
                if let Element::Resistor { p, n, val } = *el {
                    if p == nd || n == nd {
                        if let Ok(rv) = resolve_val(val) {
                            if rv < r_load * 0.2 {
                                r_sum += rv;
                            }
                        }
                    }
                }
            }
        }
        r_sum
    };

    // Detect Flyback mutual inductance vs single inductor converter.
    let mutual_match = netlist.net().mutual_inductances().iter().find_map(|mu| {
        let k = resolve_val(mu.coupling).ok()?;
        if k.abs() > 0.85 {
            Some((mu.ind_a, mu.ind_b, k))
        } else {
            None
        }
    });

    if let Some((ia, ib, k_cpl)) = mutual_match {
        // Tight-coupling Flyback reduction!
        let (lp_idx, ls_idx) = if let Some(sel) = req.inductor_elem {
            if sel == ib {
                (ib, ia)
            } else {
                (ia, ib)
            }
        } else {
            // Pick primary as inductor connected closer to Vin / switch.
            let (pa, na, _, _) = match netlist.net().elements()[ia] {
                Element::Inductor { p, n, branch, val } => (p, n, branch, resolve_val(val)?),
                _ => return Err(CircuitError::Shape("invalid mutual inductor a".into())),
            };
            let is_a_pri = pa == vin_p || na == vin_p || pa == sw_rec.out_p || na == sw_rec.out_p;
            if is_a_pri {
                (ia, ib)
            } else {
                (ib, ia)
            }
        };
        let (lp_p, lp_n, br_p, l_p) = match netlist.net().elements()[lp_idx] {
            Element::Inductor { p, n, branch, val } => (p, n, branch, resolve_val(val)?),
            _ => return Err(CircuitError::Shape("invalid primary inductor".into())),
        };
        let (ls_p, ls_n, br_s, l_s) = match netlist.net().elements()[ls_idx] {
            Element::Inductor { p, n, branch, val } => (p, n, branch, resolve_val(val)?),
            _ => return Err(CircuitError::Shape("invalid secondary inductor".into())),
        };
        let n_ratio = (l_s / l_p.max(1e-30)).sqrt();
        let mut r_l = sum_series_r(lp_p) + sum_series_r(lp_n);
        let mut r_sec = sum_series_r(ls_p) + sum_series_r(ls_n);
        let _ = (&mut r_l, &mut r_sec);

        let up = netlist.net().branch_unknown(br_p);
        let us = netlist.net().branch_unknown(br_s);
        // Magnetizing current `i_m(t) = i_p(t) + (M / L_p) i_s(t) = i_p(t) + sign * k * n * i_s(t)`
        // Check sign matching continuity + positive mean:
        let kn = k_cpl * n_ratio;
        let eval_im = |sgn: f64| -> (ShootingPowerMetrics, f64, f64) {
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
            // Flip sign of i_m if primary branch convention points opposite to positive energy flow.
            if mean < 0.0 {
                (
                    ShootingPowerMetrics {
                        mean: -mean,
                        rms: mean2.sqrt(),
                        min: -max,
                        max: -min,
                        ripple_pp: max - min,
                    },
                    tv,
                    mean.abs(),
                )
            } else {
                (
                    ShootingPowerMetrics {
                        mean,
                        rms: mean2.sqrt(),
                        min,
                        max,
                        ripple_pp: max - min,
                    },
                    tv,
                    mean.abs(),
                )
            }
        };
        let (m_pos, tv_pos, _) = eval_im(1.0);
        let (m_neg, tv_neg, _) = eval_im(-1.0);
        let (i_l_metrics, sgn_best) = if tv_neg < tv_pos {
            (m_neg, -1.0)
        } else {
            (m_pos, 1.0)
        };
        let zero_thr = (0.02 * i_l_metrics.max.abs()).max(5e-4);
        let mut d3_zero = 0.0f64;
        for m in 0..m_pts {
            let im = (traj[m * n_unk + up] + sgn_best * kn * traj[m * n_unk + us]).abs();
            if im <= zero_thr {
                d3_zero += weights[m];
            }
        }

        return Ok(ExtractedConverter {
            kind: ConverterKind::Flyback,
            v_in,
            duty,
            f_s,
            l_m: l_p,
            n_ratio,
            c_out,
            r_load,
            r_on,
            r_l,
            r_sec,
            r_esr,
            v_f,
            v_out_mean: v_out_mean_abs,
            v_out_ripple_pp,
            i_l_metrics,
            d3_zero,
        });
    }

    // Non-coupled converter: locate inductor.
    let ind_idx = req
        .inductor_elem
        .or_else(|| {
            netlist
                .net()
                .elements()
                .iter()
                .position(|e| matches!(e, Element::Inductor { .. }))
        })
        .ok_or_else(|| CircuitError::Shape("PowerSsa requires at least one inductor".into()))?;
    let (lp, ln, br, l_val) = match netlist.net().elements()[ind_idx] {
        Element::Inductor { p, n, branch, val } => (p, n, branch, resolve_val(val)?),
        _ => return Err(CircuitError::Shape("invalid inductor element".into())),
    };
    let r_l = sum_series_r(lp) + sum_series_r(ln);
    let il_u = netlist.net().branch_unknown(br);
    let mut i_l_metrics = plan.period_metrics(traj, il_u)?;
    if i_l_metrics.mean < 0.0 {
        i_l_metrics = ShootingPowerMetrics {
            mean: -i_l_metrics.mean,
            rms: i_l_metrics.rms,
            min: -i_l_metrics.max,
            max: -i_l_metrics.min,
            ripple_pp: i_l_metrics.ripple_pp,
        };
    }
    let zero_thr = (0.02 * i_l_metrics.max.abs()).max(5e-4);
    let mut d3_zero = 0.0f64;
    for m in 0..m_pts {
        if traj[m * n_unk + il_u].abs() <= zero_thr {
            d3_zero += weights[m];
        }
    }

    // Topology classification via terminal connectivity (resolving through degree-2 DCR nodes):
    let resolve_series_partner = |nd: NodeId| -> NodeId {
        if nd != GND && node_deg.get(nd.0 as usize).copied().unwrap_or(99) == 2 {
            for el in netlist.net().elements() {
                if let Element::Resistor { p, n, val } = *el {
                    if p == nd || n == nd {
                        if let Ok(rv) = resolve_val(val) {
                            if rv < r_load * 0.2 {
                                return if p == nd { n } else { p };
                            }
                        }
                    }
                }
            }
        }
        nd
    };
    let lp_r = resolve_series_partner(lp);
    let ln_r = resolve_series_partner(ln);
    let l_touches_vin = lp == vin_p || ln == vin_p || lp_r == vin_p || ln_r == vin_p;
    let l_touches_vout =
        lp == req.out_p || ln == req.out_p || lp_r == req.out_p || ln_r == req.out_p;
    let l_touches_gnd = lp == vin_n || ln == vin_n || lp == GND || ln == GND;
    let kind = if l_touches_vout && !l_touches_vin {
        ConverterKind::Buck
    } else if l_touches_vin && !l_touches_vout && !l_touches_gnd {
        ConverterKind::Boost
    } else if l_touches_gnd && !l_touches_vout {
        ConverterKind::BuckBoost
    } else if out_pos_sign < 0.0 {
        ConverterKind::BuckBoost
    } else if v_out_mean_abs > v_in * 1.02 {
        ConverterKind::Boost
    } else {
        ConverterKind::Buck
    };

    Ok(ExtractedConverter {
        kind,
        v_in,
        duty,
        f_s,
        l_m: l_val,
        n_ratio: 1.0,
        c_out,
        r_load,
        r_on,
        r_l,
        r_sec: 0.0,
        r_esr,
        v_f,
        v_out_mean: v_out_mean_abs,
        v_out_ripple_pp,
        i_l_metrics,
        d3_zero,
    })
}
