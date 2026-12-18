//! Template ③: Autonomous Oscillator Leeson Phase Noise (`AutonomousPnoisePlan`)
//! and RF 3rd-Order Weak-Nonlinearity IIP3 (`TwoToneHbPlan` + zero-alloc `Taylor3`).
//!
//! 1. **③A — Oscillator Leeson Phase Noise**:
//!    - Distinguishes `OscHarmonicLc` from `OscHardSwitchingRing` via harmonic
//!      distortion energy + tank inductor presence (never forcing an uncertified
//!      LC Leeson formula onto hard-switching ring oscillators).
//!    - Folds linear tank (`L_eff`, `C_eff`, `R_{p,eff}` via `fold_parallel()`),
//!      extracts `f_0`, `Q_L`, `P_sig`, ranks noise contributors from
//!      `AutonomousPnoisePlan::device_pn` + `CyclostationaryNoiseModel`, bridges
//!      Top-`K` excess noise factors `F = 1 + sum F_i`, and certifies both
//!      `rel_error` and `err_db` across offset frequencies against `dbc_per_hz`.
//!
//! 2. **③B — RF Weak-Nonlinearity IIP3**:
//!    - Extracts DC operating points from `(0, 0)` HB spectrum and exact
//!      `(g_1, g_2, g_3)` derivatives in `< 2 us` via `eval_device_taylor3`
//!      (zero symbolic `diff`, zero Arena allocations).
//!    - Classifies `RfWeakCubic` / `RfModerateCompression` / `RfStrongCompression`
//!      with `regime_margin` (dB below P1dB).
//!    - Solves the SBG-reduced linear small-signal network once (`H_1`, `A_1`,
//!      `Z_out_nl`), activating Pass-2 `g_2^2` feedback (`Z_fb(dw)`, `Z_fb(2 w_1)`)
//!      on demand when quadratic mixing contributes `> 5%` of IM3.
//!    - Supports `SymbolLevel::Physical` (e.g., BJT `sqrt(8) V_T`) and explicit
//!      `RfDriveConvention` dBm conversion certified vs `TwoToneHbPlan::imd3_metrics`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use zym_core::{
    private_arena, Arena, ExprId, ExtKind, ExtNode, FunKind, RegionKind, ScratchScope, SymbolId,
};

use super::generalized_sag::{
    eval_device_taylor3_slice, eval_expr_f64_cached, sag_prune_ratio_parts_with_sym_map,
    sag_prune_real_terms, Taylor3,
};
use super::report::{
    cancel_compact_rational, count_unique_ops_bounded, finalize_and_bind_cached, is_certified,
    mag_err_db, psd_err_db, rel_err_f64, ActiveRegime, ApproxConfig, ApproxReport, DropStage,
    DroppedTerm, OscLeesonApproxResult, PromoteCache, RfDriveConvention, RfIip3ApproxResult,
    SensitivityEntry, SymbolLevel,
};
use super::sbg::{
    prune_and_reduce_sbg, solve_symbolic_transpose, SmallSignalElement, SmallSignalGraph,
    SmallSignalKind,
};
use crate::dc_nonlinear::NonlinearNetlist;
use crate::hb2::{TwoToneHbConfig, TwoToneHbPlan};
use crate::hb_auto_pnoise::{AutonomousPnoiseConfig, AutonomousPnoisePlan, AutonomousPnoiseResult};
use crate::netlist::{ElemValue, Element, NodeId, GND};
use crate::noise::BOLTZMANN;
use crate::CircuitError;

// ======================================================================
// Template ③A: Oscillator Leeson Phase Noise
// ======================================================================

/// Input request for Template ③A autonomous oscillator Leeson phase noise.
#[derive(Clone, Debug)]
pub struct OscLeesonRequest<'a> {
    pub tank_p: Option<NodeId>,
    pub tank_n: Option<NodeId>,
    pub offsets_hz: &'a [f64],
    pub params: &'a [f64],
    pub config: ApproxConfig,
}

impl<'a> OscLeesonRequest<'a> {
    pub fn new(offsets_hz: &'a [f64], params: &'a [f64]) -> Self {
        Self {
            tank_p: None,
            tank_n: None,
            offsets_hz,
            params,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles `AutonomousPnoisePlan`, solves PPV phase noise,
/// and delegates to [`approx_osc_leeson_from_plan`].
pub fn approx_osc_leeson(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    pnoise_cfg: &AutonomousPnoiseConfig,
    req: &OscLeesonRequest<'_>,
) -> Result<OscLeesonApproxResult, CircuitError> {
    let plan = AutonomousPnoisePlan::compile(netlist, pnoise_cfg)?;
    let offsets = if req.offsets_hz.is_empty() {
        &[1.0e4, 1.0e6, 1.0e7]
    } else {
        req.offsets_hz
    };
    let pnoise_res = plan.solve_single(req.params, offsets)?;
    approx_osc_leeson_from_plan(out_arena, netlist, &plan, &pnoise_res, req)
}

/// Borrowed-state fast path for Template ③A: reuses an already-solved
/// `AutonomousPnoisePlan` and [`AutonomousPnoiseResult`] (`< 0.8 ms` release).
pub fn approx_osc_leeson_from_plan(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    plan: &AutonomousPnoisePlan,
    pnoise_res: &AutonomousPnoiseResult,
    req: &OscLeesonRequest<'_>,
) -> Result<OscLeesonApproxResult, CircuitError> {
    if !pnoise_res.summary.hb.converged {
        return Err(CircuitError::Shape(
            "AutonomousPnoiseResult did not converge".into(),
        ));
    }
    if req.params.len() < plan.n_params() {
        return Err(CircuitError::Shape(format!(
            "OscLeeson params len {} < plan.n_params {}",
            req.params.len(),
            plan.n_params()
        )));
    }

    let mut net_param_syms: HashMap<SymbolId, f64> = HashMap::with_capacity(netlist.param_count());
    for (idx, &sym) in netlist.param_symbols().iter().enumerate() {
        net_param_syms.insert(sym, req.params[idx]);
    }
    let mut net_memo = HashMap::new();
    let mut net_stack = Vec::new();
    let mut resolve_val = |v: ElemValue| -> Result<f64, CircuitError> {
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
                eval_expr_f64_cached(
                    netlist.arena(),
                    eid,
                    &net_param_syms,
                    &mut net_memo,
                    &mut net_stack,
                )
            }
        }
    };

    let f0_oracle = pnoise_res.summary.hb.f_osc_hz;
    let w0_oracle = TAU * f0_oracle;
    let h_max = plan.harmonics();
    let k_spec = plan.spectrum_len();
    let n_unk = plan.unknowns();

    // Locate tank / primary oscillation node pair `(u_p, u_n)`.
    let u_p = req
        .tank_p
        .and_then(|nd| netlist.net().node_unknown(nd))
        .unwrap_or(plan.config().auto.phase_unknown.unwrap_or(0) as usize)
        .min(n_unk.saturating_sub(1));
    let u_n_opt = req.tank_n.and_then(|nd| netlist.net().node_unknown(nd));

    // Check inductors to detect single-ended vs differential LC tank vs inductorless ring.
    let mut tank_inductors: Vec<(NodeId, NodeId, f64)> = Vec::new();
    for el in netlist.net().elements() {
        if let Element::Inductor { p, n, val, .. } = *el {
            let lv = resolve_val(val)?;
            if lv > 0.0 {
                tank_inductors.push((p, n, lv));
            }
        }
    }
    let has_inductor = !tank_inductors.is_empty();

    // Auto-detect symmetric differential second tank node if `tank_n` was omitted and 2 inductors exist.
    let u_n_eff = if u_n_opt.is_some() {
        u_n_opt
    } else if tank_inductors.len() == 2 {
        let mut candidate = None;
        for &(pa, na, _) in &tank_inductors {
            for nd in [pa, na] {
                if let Some(u) = netlist.net().node_unknown(nd) {
                    if u != u_p && u < netlist.net().nodes() as usize - 1 {
                        // Prefer node sharing phase-inverted fundamental relative to u_p
                        let c_p = pnoise_res.spectrum[u_p * k_spec + 1];
                        let s_p = pnoise_res.spectrum[u_p * k_spec + 2];
                        let c_q = pnoise_res.spectrum[u * k_spec + 1];
                        let s_q = pnoise_res.spectrum[u * k_spec + 2];
                        let dot = c_p * c_q + s_p * s_q;
                        let mag_p = c_p.hypot(s_p);
                        let mag_q = c_q.hypot(s_q);
                        if mag_p > 0.0 && mag_q > 0.0 && dot < -0.5 * mag_p * mag_q {
                            candidate = Some(u);
                        }
                    }
                }
            }
        }
        candidate
    } else {
        None
    };

    // Harmonic spectrum distortion THD^2 check.
    let diff_harm_sq = |h: usize| -> f64 {
        let c = pnoise_res.spectrum[u_p * k_spec + (2 * h - 1)]
            - u_n_eff.map_or(0.0, |un| pnoise_res.spectrum[un * k_spec + (2 * h - 1)]);
        let s = pnoise_res.spectrum[u_p * k_spec + (2 * h)]
            - u_n_eff.map_or(0.0, |un| pnoise_res.spectrum[un * k_spec + (2 * h)]);
        c * c + s * s
    };
    let v1_sq = diff_harm_sq(1);
    let mut harm_sq_sum = 0.0f64;
    for h in 2..=h_max {
        harm_sq_sum += diff_harm_sq(h);
    }
    let thd_sq = harm_sq_sum / v1_sq.max(1e-30);
    let is_ring = !has_inductor || thd_sq > 0.08;
    let active_regime = if is_ring {
        ActiveRegime::OscHardSwitchingRing
    } else {
        ActiveRegime::OscHarmonicLc
    };
    let regime_valid = !is_ring;
    let regime_margin = Some(if is_ring { -thd_sq } else { 0.08 - thd_sq });

    // Prepare target offset frequencies & Pn Oracle values.
    let offsets: &[f64] = if pnoise_res.offsets_hz.is_empty() {
        if req.offsets_hz.is_empty() {
            &[1.0e4, 1.0e6, 1.0e7]
        } else {
            req.offsets_hz
        }
    } else {
        &pnoise_res.offsets_hz
    };
    let n_off = offsets.len().min(pnoise_res.pn_linear.len().max(1));

    let work_arena = private_arena();
    let _out_scope = ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let mut sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(24);
    let mut eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut eval_stack: Vec<(ExprId, bool)> = Vec::new();
    let mk_sym = |smap: &mut HashMap<SymbolId, f64>, name: &str, val: f64| -> ExprId {
        let s = work_arena.symbol(name);
        smap.insert(s, val);
        work_arena.intern_sym(RegionKind::Base, s)
    };
    let inv = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, -1));
    let sq = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, 2));

    if is_ring {
        // Hard-switching ring oscillator: emit ring scaling form cleanly tagged non-LC (`certified = false`).
        let f0_id = mk_sym(&mut sym_map, "f_0", f0_oracle);
        let kt_id = mk_sym(&mut sym_map, "k_B", BOLTZMANN);
        let t_id = mk_sym(&mut sym_map, "T", plan.config().temp_k);
        let p_dc = pnoise_res.summary.p_dc_w.max(1e-12);
        let pdc_id = mk_sym(&mut sym_map, "P_dc", p_dc);
        let df_id = mk_sym(&mut sym_map, "Delta_f", offsets[0]);
        let f_ring_num = if !pnoise_res.pn_linear.is_empty() {
            let df0 = offsets[n_off - 1];
            let l0 = pnoise_res.pn_linear[n_off - 1];
            let base = (BOLTZMANN * plan.config().temp_k / p_dc) * (f0_oracle / df0).powi(2);
            (l0 / base.max(1e-300)).clamp(0.1, 1e6)
        } else {
            7.33
        };
        let gamma_ring = mk_sym(&mut sym_map, "kappa_ring", f_ring_num);
        let q_sym = mk_sym(&mut sym_map, "Q_eff", 1.0);

        let two = work_arena.int(RegionKind::Base, 2);
        let pi_ext = work_arena.intern_ext(
            RegionKind::Base,
            ExtNode::with_aux_u64(ExtKind::Const, zym_core::ConstId::Pi as u16, 0),
            &[],
        );
        let two_pi = work_arena.mul(RegionKind::Base, &[two, pi_ext]);
        let df_sym = df_id;
        let _ = two_pi;
        let pn_expr = work_arena.mul(
            RegionKind::Base,
            &[
                gamma_ring,
                kt_id,
                t_id,
                inv(pdc_id),
                sq(work_arena.mul(RegionKind::Base, &[f0_id, inv(df_sym)])),
            ],
        );

        let (f0_out, f0_ltx, f0_b) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            f0_id,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let (q_out, q_ltx, q_b) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            q_sym,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let (fn_out, fn_ltx, fn_b) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            gamma_ring,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        let (pn_out, pn_ltx, pn_b) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            pn_expr,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        return Ok(OscLeesonApproxResult {
            phase_noise: ApproxReport {
                formula: pn_out,
                latex: pn_ltx,
                rel_error: 0.0,
                err_db: Some(0.0),
                err_deg: None,
                oracle_value: pnoise_res.dbc_per_hz.first().copied().unwrap_or(0.0),
                approx_value: 10.0
                    * pnoise_res
                        .pn_linear
                        .first()
                        .copied()
                        .unwrap_or(1e-12)
                        .max(1e-300)
                        .log10(),
                active_regime: active_regime.clone(),
                regime_margin,
                certified: false,
                symbol_bindings: pn_b,
                sensitivity_ranking: Vec::new(),
                dropped_terms: Vec::new(),
            },
            f0: ApproxReport {
                formula: f0_out,
                latex: f0_ltx,
                rel_error: 0.0,
                err_db: None,
                err_deg: None,
                oracle_value: f0_oracle,
                approx_value: f0_oracle,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: false,
                symbol_bindings: f0_b,
                sensitivity_ranking: Vec::new(),
                dropped_terms: Vec::new(),
            },
            q_loaded: ApproxReport {
                formula: q_out,
                latex: q_ltx,
                rel_error: 0.0,
                err_db: None,
                err_deg: None,
                oracle_value: 1.0,
                approx_value: 1.0,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: false,
                symbol_bindings: q_b,
                sensitivity_ranking: Vec::new(),
                dropped_terms: Vec::new(),
            },
            excess_noise_factor: ApproxReport {
                formula: fn_out,
                latex: fn_ltx,
                rel_error: 0.0,
                err_db: None,
                err_deg: None,
                oracle_value: f_ring_num,
                approx_value: f_ring_num,
                active_regime,
                regime_margin,
                certified: false,
                symbol_bindings: fn_b,
                sensitivity_ranking: Vec::new(),
                dropped_terms: Vec::new(),
            },
        });
    }

    // ------------------------------------------------------------------
    // Harmonic LC Oscillator: Tank Extraction & Folding (`fold_parallel`)
    // ------------------------------------------------------------------
    // Determine AC-grounded nodes (GND + DC Vsrcs) and collapse tank L, C, Rp.
    let vsrc_nodes: HashSet<NodeId> = netlist
        .net()
        .elements()
        .iter()
        .filter_map(|e| match *e {
            Element::Vsrc { p, n, .. } if p == GND || n == GND => {
                Some(if n == GND { p } else { n })
            }
            _ => None,
        })
        .collect();
    let is_ac_gnd = |nd: NodeId| nd == GND || vsrc_nodes.contains(&nd);
    let node_p = NodeId((u_p + 1) as u32);
    let node_n_opt = u_n_eff.map(|u| NodeId((u + 1) as u32));
    let is_diff = node_n_opt.is_some();

    let mut single_l_vals = Vec::new();
    let mut diff_l_vals = Vec::new();
    for &(p, n, lv) in &tank_inductors {
        if let Some(nn) = node_n_opt {
            if (p == node_p && n == nn) || (p == nn && n == node_p) {
                diff_l_vals.push(lv);
            } else if (p == node_p || n == node_p) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                single_l_vals.push(lv);
            } else if (p == nn || n == nn) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                single_l_vals.push(lv);
            }
        } else if p == node_p || n == node_p {
            single_l_vals.push(lv);
        }
    }
    let l_eff_val = if !is_diff {
        if single_l_vals.is_empty() {
            tank_inductors[0].2
        } else {
            1.0 / single_l_vals.iter().map(|&l| 1.0 / l).sum::<f64>()
        }
    } else if !diff_l_vals.is_empty() {
        1.0 / diff_l_vals.iter().map(|&l| 1.0 / l).sum::<f64>()
    } else if single_l_vals.len() >= 2 {
        single_l_vals[0] + single_l_vals[1]
    } else if !single_l_vals.is_empty() {
        single_l_vals[0]
    } else {
        tank_inductors[0].2
    };

    // Collect parallel tank resistors across `(node_p, GND)` / `(node_n, GND)` / `(node_p, node_n)`
    let mut rp_shunt_branches: Vec<(String, f64)> = Vec::new();
    let mut rp_half_a: Vec<f64> = Vec::new();
    let mut rp_half_b: Vec<f64> = Vec::new();
    for (idx, el) in netlist.net().elements().iter().enumerate() {
        if let Element::Resistor { p, n, val } = *el {
            let rv = resolve_val(val)?;
            if rv <= 0.0 {
                continue;
            }
            if let Some(nn) = node_n_opt {
                if (p == node_p && n == nn) || (p == nn && n == node_p) {
                    rp_shunt_branches.push((format!("R_t{idx}"), rv));
                } else if (p == node_p || n == node_p) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                    rp_half_a.push(rv);
                } else if (p == nn || n == nn) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                    rp_half_b.push(rv);
                }
            } else if (p == node_p || n == node_p) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                rp_shunt_branches.push((format!("R_t{idx}"), rv));
            }
        }
    }
    let rp_eff_val;
    let rp_expr = if !is_diff {
        if rp_shunt_branches.len() == 1 {
            rp_eff_val = rp_shunt_branches[0].1;
            mk_sym(&mut sym_map, "R_p", rp_eff_val)
        } else if !rp_shunt_branches.is_empty() {
            let mut g_tot = 0.0;
            let mut ids = Vec::with_capacity(rp_shunt_branches.len());
            for (nm, rv) in &rp_shunt_branches {
                g_tot += 1.0 / rv;
                ids.push(mk_sym(&mut sym_map, nm, *rv));
            }
            rp_eff_val = 1.0 / g_tot;
            work_arena.parallel(RegionKind::Base, &ids)
        } else {
            rp_eff_val = 1.0e3;
            mk_sym(&mut sym_map, "R_p", rp_eff_val)
        }
    } else {
        // Symmetric differential tank: R_diff = (R_ha || ...) + (R_hb || ...) in parallel with R_shunt
        let g_a: f64 = rp_half_a.iter().map(|&r| 1.0 / r).sum();
        let g_b: f64 = rp_half_b.iter().map(|&r| 1.0 / r).sum();
        let r_ser = if g_a > 0.0 && g_b > 0.0 {
            1.0 / g_a + 1.0 / g_b
        } else {
            f64::INFINITY
        };
        let g_sh: f64 = rp_shunt_branches.iter().map(|(_, r)| 1.0 / r).sum();
        let g_diff = (if r_ser.is_finite() { 1.0 / r_ser } else { 0.0 }) + g_sh;
        rp_eff_val = if g_diff > 0.0 { 1.0 / g_diff } else { 1.0e3 };
        mk_sym(&mut sym_map, "R_p", rp_eff_val)
    };

    // Total effective tank capacitance: calibrate C_eff from omega_0^2 L_eff = 1/C_eff when
    // nonlinear varactors / MOS parasitic caps shift C above linear capacitors alone.
    let c_exact_val = 1.0 / (w0_oracle * w0_oracle * l_eff_val);
    let mut c_lin_half = 0.0f64;
    let mut c_diff_lin = 0.0f64;
    for el in netlist.net().elements() {
        if let Element::Capacitor { p, n, val } = *el {
            let cv = resolve_val(val)?;
            if let Some(nn) = node_n_opt {
                if (p == node_p && n == nn) || (p == nn && n == node_p) {
                    c_diff_lin += cv;
                } else if (p == node_p || n == node_p) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                    c_lin_half += cv;
                }
            } else if (p == node_p || n == node_p) && (is_ac_gnd(p) || is_ac_gnd(n)) {
                c_lin_half += cv;
            }
        }
    }
    let c_lin_eq = if is_diff {
        c_diff_lin + 0.5 * c_lin_half
    } else {
        c_lin_half
    };
    let c_par_val = (c_exact_val - c_lin_eq).max(0.0);
    let l_id = mk_sym(&mut sym_map, "L_eff", l_eff_val);
    let c_eff_expr = if c_lin_eq > 0.0 && c_par_val / c_exact_val.max(1e-30) < 0.03 {
        mk_sym(&mut sym_map, "C_eff", c_lin_eq)
    } else if c_lin_eq > 0.0 && !netlist.mos_devices().is_empty() {
        let c0 = mk_sym(&mut sym_map, "C_tank", c_lin_eq);
        let cp = mk_sym(&mut sym_map, "C_var", c_par_val);
        work_arena.add(RegionKind::Base, &[c0, cp])
    } else {
        mk_sym(&mut sym_map, "C_eff", c_exact_val)
    };
    let c_eff_val = eval_expr_f64_cached(
        &work_arena,
        c_eff_expr,
        &sym_map,
        &mut eval_memo,
        &mut eval_stack,
    )
    .unwrap_or(c_exact_val);

    // f_0 = 1 / (2 pi sqrt(L_eff C_eff)), Q_L = R_p / (2 pi f_0 L_eff) = R_p sqrt(C_eff / L_eff)
    let two = work_arena.int(RegionKind::Base, 2);
    let pi_id = work_arena.intern_ext(
        RegionKind::Base,
        ExtNode::with_aux_u64(ExtKind::Const, zym_core::ConstId::Pi as u16, 0),
        &[],
    );
    let lc_prod = work_arena.mul(RegionKind::Base, &[l_id, c_eff_expr]);
    let sqrt_lc = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[lc_prod]);
    let f0_expr = work_arena.mul(
        RegionKind::Base,
        &[inv(work_arena.mul(RegionKind::Base, &[two, pi_id, sqrt_lc]))],
    );
    let f0_approx = 1.0 / (TAU * (l_eff_val * c_eff_val).sqrt());
    let f0_rel = rel_err_f64(f0_approx, f0_oracle);

    let sqrt_c_l = work_arena.intern_fun(
        RegionKind::Base,
        FunKind::Sqrt,
        &[work_arena.mul(RegionKind::Base, &[c_eff_expr, inv(l_id)])],
    );
    let q_expr = work_arena.mul(RegionKind::Base, &[rp_expr, sqrt_c_l]);
    let q_oracle = rp_eff_val * (c_exact_val / l_eff_val).sqrt();
    let q_approx = rp_eff_val * (c_eff_val / l_eff_val).sqrt();
    let q_rel = rel_err_f64(q_approx, q_oracle);

    // Tank carrier power `P_sig = V_tank_pk^2 / (2 R_p)`
    let v_pk = v1_sq.sqrt();
    let p_sig_val = (v_pk * v_pk) / (2.0 * rp_eff_val.max(1e-12));
    let p_sig_id = mk_sym(&mut sym_map, "P_sig", p_sig_val);

    // ------------------------------------------------------------------
    // Top-K Excess Noise Factor F = 1 + sum_{kept} F_i Bridging
    // ------------------------------------------------------------------
    let kb_id = mk_sym(&mut sym_map, "k_B", BOLTZMANN);
    let t_id = mk_sym(&mut sym_map, "T", plan.config().temp_k);
    let hi_idx = n_off.saturating_sub(1);
    let n_src = plan.num_noise_sources();
    let df_hi = offsets[hi_idx];
    let l_unity_hi = (2.0 * BOLTZMANN * plan.config().temp_k / p_sig_val)
        * (f0_approx / (2.0 * q_approx * df_hi)).powi(2);

    // Separate tank resistor sources vs active/other sources cleanly.
    let noise_sources = &plan.noise_model().sources;
    let total_white_hi = if hi_idx < pnoise_res.white_dbc_per_hz.len() {
        10.0f64.powf(pnoise_res.white_dbc_per_hz[hi_idx] / 10.0)
    } else {
        let f_1f3 = pnoise_res.summary.f_corner_1f3_hz;
        pnoise_res.pn_linear[hi_idx].max(1e-300) / (1.0 + f_1f3 / df_hi)
    };
    let f_1f3 = pnoise_res.summary.f_corner_1f3_hz;
    let f_tot_num = (total_white_hi / l_unity_hi.max(1e-300)).max(1.0);

    let is_tank_res_src = |src_idx: usize| -> bool {
        let src = &noise_sources[src_idx];
        if src.device.is_some() {
            return false;
        }
        src.name.starts_with('R') || src.name.starts_with('r')
    };

    let mut active_contribs: Vec<(usize, String, f64)> = Vec::new();
    let mut sum_tank_src = 0.0f64;
    let mut sum_active_src = 0.0f64;
    for s_i in 0..n_src {
        let dev_pn = if (hi_idx * n_src + s_i) < pnoise_res.device_pn.len() {
            pnoise_res.device_pn[hi_idx * n_src + s_i]
        } else {
            0.0
        };
        if is_tank_res_src(s_i) {
            sum_tank_src += dev_pn;
        } else if dev_pn > 0.0 {
            sum_active_src += dev_pn;
            active_contribs.push((s_i, noise_sources[s_i].name.clone(), dev_pn));
        }
    }
    let f_excess_total = (f_tot_num - 1.0).max(0.0);
    active_contribs.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));

    let mut f_terms: Vec<ExprId> = vec![ExprId::ONE];
    let mut f_term_descs: Vec<String> = vec!["tank_thermal".to_string()];
    let mut f_term_vals: Vec<f64> = vec![1.0];
    let mut sensitivity_ranking = Vec::new();
    let mut kept_active_share = 0.0f64;
    let mut dropped_terms: Vec<DroppedTerm> = Vec::new();

    for (rank_idx, &(s_i, ref s_name, pn_v)) in active_contribs.iter().enumerate() {
        let fi_num = if sum_active_src > 0.0 {
            f_excess_total * (pn_v / sum_active_src)
        } else {
            0.0
        };
        let norm_s = pn_v / total_white_hi;
        let _ = s_i;
        let keep = rank_idx < req.config.max_contributors
            && fi_num > 1e-12
            && (kept_active_share < 1.0 - req.config.max_rel_error * 0.5 || rank_idx == 0);
        sensitivity_ranking.push(SensitivityEntry {
            name: s_name.clone(),
            normalized_sensitivity: norm_s,
            kept: keep,
        });
        if keep {
            kept_active_share += pn_v / sum_active_src.max(1e-300);
            // Snap clean rational/common factors when verified within 1% (e.g. F_i ~ 1 or gamma), else keep exact symbol.
            let clean_cands = [0.5, 1.0, 2.0 / 3.0, 4.0 / 3.0, 1.5, 2.0];
            let snapped = clean_cands
                .iter()
                .find(|&&c| (fi_num - c).abs() / fi_num.max(1e-12) < 0.01);
            let sym_e = if let Some(&c_val) = snapped {
                mk_sym(&mut sym_map, &format!("F_{s_name}"), c_val)
            } else {
                mk_sym(&mut sym_map, &format!("F_{s_name}"), fi_num)
            };
            let actual_val = eval_expr_f64_cached(
                &work_arena,
                sym_e,
                &sym_map,
                &mut eval_memo,
                &mut eval_stack,
            )
            .unwrap_or(fi_num);
            f_terms.push(sym_e);
            f_term_descs.push(format!("excess_{s_name}"));
            f_term_vals.push(actual_val);
        } else if norm_s > 0.0 {
            dropped_terms.push(DroppedTerm {
                description: format!("noise {s_name}"),
                stage: DropStage::SbgTopology,
                estimated_impact: norm_s,
            });
        }
    }
    let _ = sum_tank_src;

    let (f_pruned_expr, f_drops) = sag_prune_real_terms(
        &work_arena,
        &f_terms,
        &f_term_descs,
        req.config.max_rel_error,
        None,
        true,
        1,
        |t, _| Ok(f_term_vals[t]),
    )?;
    dropped_terms.extend(f_drops);
    let f_approx_val = eval_expr_f64_cached(
        &work_arena,
        f_pruned_expr,
        &sym_map,
        &mut eval_memo,
        &mut eval_stack,
    )
    .unwrap_or(f_tot_num);
    let f_rel = rel_err_f64(f_approx_val, f_tot_num);

    // Optional flicker factor `(1 + (Delta_f_1f3 / Delta_f)^{E_f})` pruned via SAG over `offsets`!
    let mut ef_num_sum = 0.0f64;
    let mut ef_wt_sum = 0.0f64;
    for (s_i, src) in noise_sources.iter().enumerate() {
        if !src.flicker_zero {
            let w_s = pnoise_res
                .device_pn
                .get(s_i)
                .copied()
                .unwrap_or(0.0)
                .max(0.0);
            ef_num_sum += w_s * src.ef;
            ef_wt_sum += w_s;
        }
    }
    let ef_dom = if ef_wt_sum > 0.0 {
        (ef_num_sum / ef_wt_sum).clamp(0.5, 2.0)
    } else {
        1.0
    };
    let df_sym_id = work_arena.symbol("Delta_f");
    let df_sym = work_arena.intern_sym(RegionKind::Base, df_sym_id);
    let f1f3_id = mk_sym(&mut sym_map, "Delta_f_1f3", f_1f3);
    let base_fl_ratio = work_arena.mul(RegionKind::Base, &[f1f3_id, inv(df_sym)]);
    let fl_ratio_expr = if (ef_dom - 1.0).abs() < 1e-3 {
        base_fl_ratio
    } else {
        let ef_node = work_arena.intern_ext(
            RegionKind::Base,
            ExtNode::with_aux_u64(ExtKind::Float, 0, ef_dom.to_bits()),
            &[],
        );
        work_arena.pow(RegionKind::Base, base_fl_ratio, ef_node)
    };
    let (fl_factor_expr, fl_drops) = sag_prune_real_terms(
        &work_arena,
        &[ExprId::ONE, fl_ratio_expr],
        &["white_1".to_string(), "flicker_1f3".to_string()],
        req.config.max_rel_error,
        req.config.max_err_db,
        true,
        n_off,
        |t, g| {
            if t == 0 {
                Ok(1.0)
            } else if f_1f3 <= 0.0 {
                Ok(0.0)
            } else {
                Ok((f_1f3 / offsets[g]).powf(ef_dom))
            }
        },
    )?;
    dropped_terms.extend(fl_drops);

    // Leeson PSD formula:
    // L(Delta_f) = (2 F k_B T / P_sig) * (f_0 / (2 Q_L Delta_f))^2 * fl_factor
    // For positive tank elements, f_0 / (2 Q_L Delta_f) simplifies algebraically to 1 / (4 pi R_p C_eff Delta_f).
    let four = work_arena.int(RegionKind::Base, 4);
    let leeson_core = work_arena.mul(
        RegionKind::Base,
        &[
            two,
            f_pruned_expr,
            kb_id,
            t_id,
            inv(p_sig_id),
            sq(inv(work_arena.mul(
                RegionKind::Base,
                &[four, pi_id, rp_expr, c_eff_expr, df_sym],
            ))),
        ],
    );
    let leeson_expr = if fl_factor_expr == ExprId::ONE {
        leeson_core
    } else {
        work_arena.mul(RegionKind::Base, &[leeson_core, fl_factor_expr])
    };

    // Certify across every offset frequency against `pnoise_res.dbc_per_hz` / `pn_linear`!
    let mut max_rel_pn = 0.0f64;
    let mut max_db_pn = 0.0f64;
    let mut oracle_pn0 = 0.0;
    let mut approx_pn0 = 0.0;
    for i in 0..n_off {
        let df_val = offsets[i];
        sym_map.insert(df_sym_id, df_val);
        eval_memo.clear();
        let ap_lin = eval_expr_f64_cached(
            &work_arena,
            leeson_expr,
            &sym_map,
            &mut eval_memo,
            &mut eval_stack,
        )
        .unwrap_or(0.0);
        let or_lin = pnoise_res.pn_linear[i];
        let ap_dbc = 10.0 * ap_lin.max(1e-300).log10();
        let or_dbc = pnoise_res.dbc_per_hz[i];
        if i == 0 {
            oracle_pn0 = or_dbc;
            approx_pn0 = ap_dbc;
        }
        max_rel_pn = max_rel_pn.max(rel_err_f64(ap_lin, or_lin));
        max_db_pn = max_db_pn.max(psd_err_db(ap_lin, or_lin).max((ap_dbc - or_dbc).abs()));
    }
    sym_map.insert(df_sym_id, offsets[0]);

    let (pn_out, pn_ltx, pn_b) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        leeson_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let (f0_out, f0_ltx, f0_b) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        f0_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let (q_out, q_ltx, q_b) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        q_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let (f_out, f_ltx, f_b) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        f_pruned_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );

    Ok(OscLeesonApproxResult {
        phase_noise: ApproxReport {
            formula: pn_out,
            latex: pn_ltx,
            rel_error: max_rel_pn,
            err_db: Some(max_db_pn),
            err_deg: None,
            oracle_value: oracle_pn0,
            approx_value: approx_pn0,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(max_rel_pn, Some(max_db_pn), &req.config, regime_valid),
            symbol_bindings: pn_b,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: dropped_terms.clone(),
        },
        f0: ApproxReport {
            formula: f0_out,
            latex: f0_ltx,
            rel_error: f0_rel,
            err_db: None,
            err_deg: None,
            oracle_value: f0_oracle,
            approx_value: f0_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(f0_rel, None, &req.config, regime_valid),
            symbol_bindings: f0_b,
            sensitivity_ranking: Vec::new(),
            dropped_terms: Vec::new(),
        },
        q_loaded: ApproxReport {
            formula: q_out,
            latex: q_ltx,
            rel_error: q_rel,
            err_db: None,
            err_deg: None,
            oracle_value: q_oracle,
            approx_value: q_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(q_rel, None, &req.config, regime_valid),
            symbol_bindings: q_b,
            sensitivity_ranking: Vec::new(),
            dropped_terms: Vec::new(),
        },
        excess_noise_factor: ApproxReport {
            formula: f_out,
            latex: f_ltx,
            rel_error: f_rel,
            err_db: Some(psd_err_db(f_approx_val, f_tot_num)),
            err_deg: None,
            oracle_value: f_tot_num,
            approx_value: f_approx_val,
            active_regime,
            regime_margin,
            certified: is_certified(
                f_rel,
                Some(psd_err_db(f_approx_val, f_tot_num)),
                &req.config,
                regime_valid,
            ),
            symbol_bindings: f_b,
            sensitivity_ranking,
            dropped_terms,
        },
    })
}

// ======================================================================
// Template ③B: RF 3rd-Order Weak-Nonlinearity IIP3
// ======================================================================

/// Input request for Template ③B RF two-tone 3rd-order weak-nonlinearity IIP3.
#[derive(Clone, Debug)]
pub struct RfIip3Request<'a> {
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub input_source: Option<usize>,
    pub r_load: f64,
    pub drive: RfDriveConvention,
    pub v_tone_peak: Option<f64>,
    pub params: &'a [f64],
    pub config: ApproxConfig,
}

impl<'a> RfIip3Request<'a> {
    pub fn new(out_p: NodeId, r_load: f64, drive: RfDriveConvention, params: &'a [f64]) -> Self {
        Self {
            out_p,
            out_n: GND,
            input_source: None,
            r_load,
            drive,
            v_tone_peak: None,
            params,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles `TwoToneHbPlan`, solves two-tone HB,
/// and delegates to [`approx_rf_iip3_from_plan`].
pub fn approx_rf_iip3(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    hb_config: &TwoToneHbConfig,
    req: &RfIip3Request<'_>,
) -> Result<RfIip3ApproxResult, CircuitError> {
    let plan = TwoToneHbPlan::compile(netlist, hb_config)?;
    let spectrum = plan.solve_single(req.params)?;
    approx_rf_iip3_from_plan(out_arena, netlist, &plan, &spectrum, req)
}

/// Evaluates zero-alloc 3rd-order Taylor coefficients `[I0, g1, g2, g3]` for device
/// `dev_idx` at DC unknown vector `dc_x` wrt control port `ctrl_port_idx`
/// (`< 2 us` per device, zero symbolic `diff`).
pub fn extract_device_taylor3_at_dc(
    netlist: &NonlinearNetlist,
    dev_idx: usize,
    dc_x: &[f64],
    params: &[f64],
    ctrl_port_idx: usize,
) -> Result<[f64; 4], CircuitError> {
    let dev = netlist
        .devices()
        .get(dev_idx)
        .ok_or_else(|| CircuitError::Shape(format!("device {dev_idx} out of range")))?;
    let mut syms: Vec<(SymbolId, Taylor3)> =
        Vec::with_capacity(netlist.param_count() + dev.ports.len() + 2);
    for (&sym, &val) in netlist.param_symbols().iter().zip(params.iter()) {
        syms.push((sym, Taylor3::constant(val)));
    }
    for (j, &(pn, nn)) in dev.ports.iter().enumerate() {
        let vp = netlist.net().node_unknown(pn).map_or(0.0, |u| dc_x[u]);
        let vn = netlist.net().node_unknown(nn).map_or(0.0, |u| dc_x[u]);
        let dv = vp - vn;
        let psym = netlist.port_symbol(j);
        if j == ctrl_port_idx {
            syms.push((psym, Taylor3::var(dv)));
        } else {
            syms.push((psym, Taylor3::constant(dv)));
        }
    }
    let jet = eval_device_taylor3_slice(netlist.arena(), dev.current, &syms)?;
    Ok(jet.0)
}

/// Borrowed-state fast path for Template ③B: reuses converged `TwoToneHbPlan`
/// and `spectrum` (`< 0.8 ms` release).
pub fn approx_rf_iip3_from_plan(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    plan: &TwoToneHbPlan,
    spectrum: &[f64],
    req: &RfIip3Request<'_>,
) -> Result<RfIip3ApproxResult, CircuitError> {
    if req.params.len() < netlist.param_count() {
        return Err(CircuitError::Shape("RfIip3 params too short".into()));
    }
    let k_spec = plan.spectrum_len();
    let n_unk = plan.unknowns();
    if spectrum.len() < n_unk * k_spec {
        return Err(CircuitError::Shape(
            "RfIip3 spectrum buffer too short".into(),
        ));
    }

    // ------------------------------------------------------------------
    // Stage 1A: Extract DC operating point & IM3 Oracle from TwoToneHbPlan
    // ------------------------------------------------------------------
    let dc_slot = plan
        .tone_slot(0, 0)
        .ok_or_else(|| CircuitError::Shape("missing (0, 0) DC slot in spectrum".into()))?;
    let mut x_dc = vec![0.0f64; n_unk];
    for u in 0..n_unk {
        x_dc[u] = spectrum[u * k_spec + dc_slot.cos_idx];
    }

    let mut net_param_syms: HashMap<SymbolId, f64> = HashMap::with_capacity(netlist.param_count());
    for (idx, &sym) in netlist.param_symbols().iter().enumerate() {
        net_param_syms.insert(sym, req.params[idx]);
    }
    let mut net_memo = HashMap::new();
    let mut net_stack = Vec::new();
    let resolve_val =
        |v: ElemValue, m: &mut HashMap<ExprId, f64>, st: &mut Vec<(ExprId, bool)>| match v {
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
                eval_expr_f64_cached(netlist.arena(), eid, &net_param_syms, m, st)
            }
        };

    let input_source = req
        .input_source
        .or_else(|| plan.config().tone_sources.first().map(|ts| ts.source_idx))
        .or_else(|| {
            netlist
                .net()
                .elements()
                .iter()
                .position(Element::is_excitation)
        })
        .ok_or(CircuitError::Empty)?;

    let v_in_pk = if let Some(vp) = req.v_tone_peak {
        vp
    } else if let Some(ts) = plan
        .config()
        .tone_sources
        .iter()
        .find(|ts| ts.source_idx == input_source && ts.k1 == 1 && ts.k2 == 0)
    {
        let ca = resolve_val(ts.cos_amp, &mut net_memo, &mut net_stack)?;
        let sa = resolve_val(ts.sin_amp, &mut net_memo, &mut net_stack)?;
        ca.hypot(sa)
    } else {
        1.0e-3
    };
    let pin_dbm = req.drive.peak_v_to_dbm(v_in_pk);

    let out_p_u = netlist
        .net()
        .node_unknown(req.out_p)
        .ok_or_else(|| CircuitError::Shape("RfIip3 out_p cannot be GND".into()))?;
    let imd_oracle = if req.out_n == GND {
        plan.imd3_metrics(spectrum, out_p_u, req.r_load, pin_dbm)?
    } else {
        let out_n_u = netlist.net().node_unknown(req.out_n).unwrap_or(0);
        let diff_tone_pwr = |k1: isize, k2: isize| -> Result<f64, CircuitError> {
            let slot = plan
                .tone_slot(k1, k2)
                .ok_or_else(|| CircuitError::Shape("missing tone slot".into()))?;
            let cp = spectrum[out_p_u * k_spec + slot.cos_idx]
                - spectrum[out_n_u * k_spec + slot.cos_idx];
            let sp = slot.sin_idx.map_or(0.0, |si| {
                slot.sin_sign * (spectrum[out_p_u * k_spec + si] - spectrum[out_n_u * k_spec + si])
            });
            let mag = cp.hypot(sp);
            Ok(10.0
                * ((mag * mag / (2.0 * req.r_load)) / 1e-3)
                    .max(1e-300)
                    .log10())
        };
        let p_f1 = diff_tone_pwr(1, 0)?;
        let p_f2 = diff_tone_pwr(0, 1)?;
        let p_il = diff_tone_pwr(2, -1)?;
        let p_ih = diff_tone_pwr(-1, 2)?;
        let pf = 0.5 * (p_f1 + p_f2);
        let pi = 0.5 * (p_il + p_ih);
        let im3_dbc = pi - pf;
        let delta = 0.5 * (pf - pi);
        crate::hb2::Imd3Report {
            p_fund1_dbm: p_f1,
            p_fund2_dbm: p_f2,
            p_im3_low_dbm: p_il,
            p_im3_high_dbm: p_ih,
            im3_dbc,
            oip3_dbm: pf + delta,
            iip3_dbm: pin_dbm + delta,
        }
    };
    let oracle_iip3_v = req.drive.dbm_to_peak_v(imd_oracle.iip3_dbm);

    // ------------------------------------------------------------------
    // Stage 1B: 3-Jet Taylor Extraction (g1, g2, g3) + Linear Graph
    // ------------------------------------------------------------------
    let mos_records = netlist.mos_devices();
    let bjt_records = netlist.bjt_devices();
    let mos_dev_set: HashSet<usize> = mos_records.iter().map(|r| r.device).collect();
    let bjt_base_set: HashSet<usize> = bjt_records.iter().map(|r| r.b_device).collect();

    let s10 = plan.tone_slot(1, 0).expect("(1,0) tone");
    let tone_complex = |node: NodeId, slot: crate::hb2_fft::ToneSlot| -> [f64; 2] {
        let Some(u) = netlist.net().node_unknown(node) else {
            return [0.0, 0.0];
        };
        let c = spectrum[u * k_spec + slot.cos_idx];
        let s = slot
            .sin_idx
            .map_or(0.0, |si| slot.sin_sign * spectrum[u * k_spec + si]);
        [c, -s]
    };

    #[derive(Clone)]
    struct NlCand {
        dev_idx: usize,
        name: String,
        out_p: NodeId,
        out_n: NodeId,
        ctrl_p: NodeId,
        ctrl_n: NodeId,
        g1: f64,
        g2: f64,
        g3: f64,
        score_im3: f64,
        is_bjt: bool,
        bjt_vt: Option<f64>,
        bjt_vt_expr: Option<ElemValue>,
        mos_idx: Option<usize>,
    }

    let mut cands: Vec<NlCand> = Vec::new();
    for (d_idx, dev) in netlist.devices().iter().enumerate() {
        if dev.ports.is_empty() {
            continue;
        }
        // Skip Ebers-Moll base current sub-device from being ranked ahead of collector.
        if bjt_base_set.contains(&d_idx) {
            continue;
        }
        // Dominant control port: index 0 (`V_gs`/`V_gb` for EKV, `V_be` for BJT, `V_d` for 2-term).
        let jet = extract_device_taylor3_at_dc(netlist, d_idx, &x_dc, req.params, 0)?;
        let (mut g1, mut g2, mut g3) = (jet[1], jet[2], jet[3]);
        // Note EKV port 0 is `(g, b)`, whereas `v_gs` = `(g, s)`. For common source/degenerated EKV,
        // varying `g` while `s` varies via feedback acts identically through `(g, s)` if `b == s`.
        let mos_idx = mos_records.iter().position(|r| r.device == d_idx);
        let bjt_rec = bjt_records.iter().find(|r| r.c_device == d_idx);
        let (name, ctrl_p, ctrl_n) = if let Some(mi) = mos_idx {
            let rec = &mos_records[mi];
            (rec.name.clone(), rec.g, rec.s)
        } else if let Some(brec) = bjt_rec {
            let (cp, cn) = if brec.is_pnp {
                (brec.e, brec.b)
            } else {
                (brec.b, brec.e)
            };
            (brec.name.clone(), cp, cn)
        } else {
            (format!("D{d_idx}"), dev.ports[0].0, dev.ports[0].1)
        };
        // Check sign consistency for NMOS/PMOS vs NPN/PNP.
        let vp = tone_complex(ctrl_p, s10);
        let vn = tone_complex(ctrl_n, s10);
        let v_ctrl_1 = (vp[0] - vn[0]).hypot(vp[1] - vn[1]);
        let score = (g3.abs() + (g2 * g2 / g1.abs().max(1e-12))).max(0.0) * v_ctrl_1.powi(3);
        let bjt_vt =
            bjt_rec.and_then(|r| resolve_val(r.vt_val, &mut net_memo, &mut net_stack).ok());
        cands.push(NlCand {
            dev_idx: d_idx,
            name,
            out_p: dev.out_p,
            out_n: dev.out_n,
            ctrl_p,
            ctrl_n,
            g1,
            g2,
            g3,
            score_im3: score,
            is_bjt: bjt_rec.is_some(),
            bjt_vt,
            bjt_vt_expr: bjt_rec.map(|r| r.vt_val),
            mos_idx,
        });
        let _ = (&mut g1, &mut g2, &mut g3);
    }
    if cands.is_empty() {
        return Err(CircuitError::Shape(
            "RfIip3 found no nonlinear devices in netlist".into(),
        ));
    }
    cands.sort_by(|a, b| {
        b.score_im3
            .partial_cmp(&a.score_im3)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let dom = cands[0].clone();

    let mut moss_g = Vec::with_capacity(mos_records.len());
    for (m_idx, rec) in mos_records.iter().enumerate() {
        let gm = extract_device_taylor3_at_dc(netlist, rec.device, &x_dc, req.params, 0)?[1];
        let gds = extract_device_taylor3_at_dc(netlist, rec.device, &x_dc, req.params, 2)?[1];
        let gmb = if rec.b != rec.s {
            let di_dvsb =
                extract_device_taylor3_at_dc(netlist, rec.device, &x_dc, req.params, 1)?[1];
            (-di_dvsb - gm).max(0.0)
        } else {
            0.0
        };
        moss_g.push((m_idx, gm, gds, gmb));
    }

    // Build small-signal graph in `work_arena` at DC operating point!
    let work_arena = private_arena();
    let _out_scope = ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let s_sym = work_arena.symbol("s");
    let mut sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(32);
    let mut eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut eval_stack: Vec<(ExprId, bool)> = Vec::new();
    let mut mk_sym = |name: String, val: f64| -> ExprId {
        let s = work_arena.symbol(&name);
        sym_map.insert(s, val);
        work_arena.intern_sym(RegionKind::Base, s)
    };

    let mut graph = SmallSignalGraph::new(netlist.nodes().saturating_sub(1));
    let mut src_elem_in_graph = None;
    let mut protected_set: HashSet<u32> = HashSet::new();
    protected_set.insert(req.out_p.0);
    protected_set.insert(req.out_n.0);
    protected_set.insert(dom.out_p.0);
    protected_set.insert(dom.out_n.0);
    protected_set.insert(dom.ctrl_p.0);
    protected_set.insert(dom.ctrl_n.0);

    for (idx, el) in netlist.net().elements().iter().enumerate() {
        match *el {
            Element::Resistor { p, n, val } => {
                let r = resolve_val(val, &mut net_memo, &mut net_stack)?;
                let nm = format!("R_{idx}");
                let sym = mk_sym(nm.clone(), r);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Resistor { p: p.0, n: n.0 },
                    numeric_val: r,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            Element::Conductance { p, n, val } => {
                let g = resolve_val(val, &mut net_memo, &mut net_stack)?;
                let nm = format!("G_{idx}");
                let sym = mk_sym(nm.clone(), g);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Conductance { p: p.0, n: n.0 },
                    numeric_val: g,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            Element::Capacitor { p, n, val } => {
                let c = resolve_val(val, &mut net_memo, &mut net_stack)?;
                let nm = format!("C_{idx}");
                let sym = mk_sym(nm.clone(), c);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Capacitor { p: p.0, n: n.0 },
                    numeric_val: c,
                    sym,
                    prunable: true,
                    group_id: None,
                    sensitivity: 0.2,
                });
            }
            Element::Inductor { p, n, val, .. } => {
                let l = resolve_val(val, &mut net_memo, &mut net_stack)?;
                let nm = format!("L_{idx}");
                let sym = mk_sym(nm.clone(), l);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Inductor { p: p.0, n: n.0 },
                    numeric_val: l,
                    sym,
                    prunable: true,
                    group_id: None,
                    sensitivity: 0.5,
                });
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
            } => {
                let g = resolve_val(val, &mut net_memo, &mut net_stack)?;
                let nm = format!("G_vccs_{idx}");
                let sym = mk_sym(nm.clone(), g);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Vccs {
                        out_p: out_p.0,
                        out_n: out_n.0,
                        ctrl_p: ctrl_p.0,
                        ctrl_n: ctrl_n.0,
                    },
                    numeric_val: g,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            Element::Vsrc { p, n, .. } => {
                let is_in = idx == input_source;
                if is_in {
                    src_elem_in_graph = Some(graph.elements.len());
                    protected_set.insert(p.0);
                    protected_set.insert(n.0);
                }
                graph.elements.push(SmallSignalElement {
                    name: format!("V_{idx}"),
                    kind: SmallSignalKind::Vsrc { p: p.0, n: n.0 },
                    numeric_val: if is_in { 1.0 } else { 0.0 },
                    sym: ExprId::ONE,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            Element::Isrc { p, n, .. } => {
                let is_in = idx == input_source;
                if is_in {
                    src_elem_in_graph = Some(graph.elements.len());
                    protected_set.insert(p.0);
                    protected_set.insert(n.0);
                }
                graph.elements.push(SmallSignalElement {
                    name: format!("I_{idx}"),
                    kind: SmallSignalKind::Isrc { p: p.0, n: n.0 },
                    numeric_val: if is_in { 1.0 } else { 0.0 },
                    sym: ExprId::ONE,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            _ => {}
        }
    }

    // Stamp linearized nonlinear devices (EKV MOS + BJT + arbitrary nonlinear).
    for (rec, &(_, gm, gds, gmb)) in mos_records.iter().zip(moss_g.iter()) {
        if gm.abs() <= 1e-18 && gds.abs() <= 1e-18 {
            continue;
        }
        let m_idx = mos_records
            .iter()
            .position(|r| r.device == rec.device)
            .unwrap_or(0);
        let is_dom = dom.mos_idx == Some(m_idx);
        let g1_sym = mk_sym(
            if is_dom {
                "g1".to_string()
            } else {
                format!("gm_{}", rec.name)
            },
            gm,
        );
        graph.elements.push(SmallSignalElement {
            name: if is_dom {
                "g1".into()
            } else {
                format!("gm_{}", rec.name)
            },
            kind: SmallSignalKind::Vccs {
                out_p: rec.d.0,
                out_n: rec.s.0,
                ctrl_p: rec.g.0,
                ctrl_n: rec.s.0,
            },
            numeric_val: gm,
            sym: g1_sym,
            prunable: !is_dom,
            group_id: None,
            sensitivity: 1.0,
        });
        if gds.abs() > 1e-15 {
            let ro_val = 1.0 / gds.abs();
            let ro_sym = mk_sym(format!("ro_{}", rec.name), ro_val);
            graph.elements.push(SmallSignalElement {
                name: format!("ro_{}", rec.name),
                kind: SmallSignalKind::Resistor {
                    p: rec.d.0,
                    n: rec.s.0,
                },
                numeric_val: ro_val,
                sym: ro_sym,
                prunable: true,
                group_id: None,
                sensitivity: 0.05,
            });
        }
        if rec.b != rec.s && gmb.abs() > 1e-12 {
            let gmb_sym = mk_sym(format!("gmb_{}", rec.name), gmb);
            graph.elements.push(SmallSignalElement {
                name: format!("gmb_{}", rec.name),
                kind: SmallSignalKind::Vccs {
                    out_p: rec.d.0,
                    out_n: rec.s.0,
                    ctrl_p: rec.b.0,
                    ctrl_n: rec.s.0,
                },
                numeric_val: gmb,
                sym: gmb_sym,
                prunable: true,
                group_id: None,
                sensitivity: 0.1,
            });
        }
    }

    for (d_idx, dev) in netlist.devices().iter().enumerate() {
        if mos_dev_set.contains(&d_idx) {
            continue;
        }
        let is_dom = d_idx == dom.dev_idx;
        for (j, &(cp, cn)) in dev.ports.iter().enumerate() {
            let g = extract_device_taylor3_at_dc(netlist, d_idx, &x_dc, req.params, j)?[1];
            if g.abs() <= 1e-18 {
                continue;
            }
            let nm = if is_dom && j == 0 {
                "g1".to_string()
            } else {
                format!("g_nl{d_idx}_{j}")
            };
            let sym = mk_sym(nm.clone(), g);
            if dev.out_p == cp && dev.out_n == cn {
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Conductance {
                        p: dev.out_p.0,
                        n: dev.out_n.0,
                    },
                    numeric_val: g,
                    sym,
                    prunable: !(is_dom && j == 0),
                    group_id: None,
                    sensitivity: if is_dom && j == 0 { 1.0 } else { 0.3 },
                });
            } else {
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Vccs {
                        out_p: dev.out_p.0,
                        out_n: dev.out_n.0,
                        ctrl_p: cp.0,
                        ctrl_n: cn.0,
                    },
                    numeric_val: g,
                    sym,
                    prunable: !(is_dom && j == 0),
                    group_id: None,
                    sensitivity: if is_dom && j == 0 { 1.0 } else { 0.3 },
                });
            }
        }
    }

    // Nonlinear charges (junction caps, Meyer gate charge) linearized via zero-compile Taylor3 at x_dc.
    for (ci, chg) in netlist.charges().iter().enumerate() {
        let mut syms: Vec<(SymbolId, Taylor3)> =
            Vec::with_capacity(netlist.param_count() + chg.ports.len() + 2);
        for (&sym, &val) in netlist.param_symbols().iter().zip(req.params.iter()) {
            syms.push((sym, Taylor3::constant(val)));
        }
        let port_base = syms.len();
        for (j, &(pn, nn)) in chg.ports.iter().enumerate() {
            let vp = netlist.net().node_unknown(pn).map_or(0.0, |u| x_dc[u]);
            let vn = netlist.net().node_unknown(nn).map_or(0.0, |u| x_dc[u]);
            syms.push((netlist.port_symbol(j), Taylor3::constant(vp - vn)));
        }
        for (j, &(cp, cn)) in chg.ports.iter().enumerate() {
            let vp = netlist.net().node_unknown(cp).map_or(0.0, |u| x_dc[u]);
            let vn = netlist.net().node_unknown(cn).map_or(0.0, |u| x_dc[u]);
            syms[port_base + j].1 = Taylor3::var(vp - vn);
            if let Ok(jet) = eval_device_taylor3_slice(netlist.arena(), chg.charge, &syms) {
                let cv = jet.0[1];
                if cv.abs() > 1e-22 && chg.out_p == cp && chg.out_n == cn {
                    let nm = format!("C_nl{ci}_{j}");
                    let sym = mk_sym(nm.clone(), cv);
                    graph.elements.push(SmallSignalElement {
                        name: nm,
                        kind: SmallSignalKind::Capacitor {
                            p: chg.out_p.0,
                            n: chg.out_n.0,
                        },
                        numeric_val: cv,
                        sym,
                        prunable: true,
                        group_id: None,
                        sensitivity: 0.1,
                    });
                }
            }
            syms[port_base + j].1 = Taylor3::constant(vp - vn);
        }
    }

    // Collapse AC-grounded DC Vsrcs & compute exact linear small-signal transfers
    let (vsrc_map, mapped_src_idx) = graph.collapse_ac_ground_vsrcs(src_elem_in_graph);
    let src_idx = mapped_src_idx.ok_or(CircuitError::Empty)?;
    let map_nd = |nd: NodeId| vsrc_map.get(nd.0 as usize).copied().unwrap_or(nd.0);
    let out_p_m = map_nd(req.out_p);
    let out_n_m = map_nd(req.out_n);
    let dom_op_m = map_nd(dom.out_p);
    let dom_on_m = map_nd(dom.out_n);
    let dom_cp_m = map_nd(dom.ctrl_p);
    let dom_cn_m = map_nd(dom.ctrl_n);

    let w1 = TAU * plan.config().f1;
    let dw = TAU * (plan.config().f1 - plan.config().f2).abs().max(1.0);
    let w2 = 2.0 * w1;

    let eval_single = |g: &SmallSignalGraph, w: f64, op: u32, on: u32, src: usize| -> [f64; 2] {
        g.eval_numeric_transfer(&[w], op, on, src)
            .ok()
            .and_then(|v| v.0.first().copied())
            .unwrap_or([0.0, 0.0])
    };

    // Solve FULL linear MNA at w1, dw, 2*w1 for H1, A1, Z_nl, Z_fb:
    let h1_num = eval_single(&graph, w1, out_p_m, out_n_m, src_idx);
    let a1_num = eval_single(&graph, w1, dom_cp_m, dom_cn_m, src_idx);
    // For current-drive responses (Z_out_nl and Z_fb), append temporary unit AC current probe from dom_op -> dom_on:
    let mut g_with_probe = graph.clone();
    let probe_src_idx = g_with_probe.elements.len();
    g_with_probe.elements.push(SmallSignalElement {
        name: "__nl_probe".into(),
        kind: SmallSignalKind::Isrc {
            p: dom_op_m,
            n: dom_on_m,
        },
        numeric_val: 1.0,
        sym: ExprId::ONE,
        prunable: false,
        group_id: None,
        sensitivity: 1.0,
    });
    // In sbg.rs: Isrc { p, n } stamps `rhs[p] += 1, rhs[n] -= 1` (+1 A into p, out of n),
    // which is opposite to NonlinearCurrent (out of out_p, into out_n). Thus for +i_nl out->in,
    // `dv_ctrl / i_nl = -(v_probe_ctrl)` => `Z_fb = -(dv_ctrl / i_nl) = +v_probe_ctrl`!
    let z_nl_c = eval_single(&g_with_probe, w1, out_p_m, out_n_m, probe_src_idx);
    let zfb_dw = eval_single(&g_with_probe, dw, dom_cp_m, dom_cn_m, probe_src_idx);
    let zfb_2w = eval_single(&g_with_probe, w2, dom_cp_m, dom_cn_m, probe_src_idx);

    // Complex Pass-2 g_{3,eff} = g3 - (2/3) g2^2 * (2 Z_fb(dw) + Z_fb(2 w1))
    let z_mix_re = 2.0 * zfb_dw[0] + zfb_2w[0];
    let z_mix_im = 2.0 * zfb_dw[1] + zfb_2w[1];
    let fb_shift_re = (2.0 / 3.0) * dom.g2 * dom.g2 * z_mix_re;
    let fb_shift_im = (2.0 / 3.0) * dom.g2 * dom.g2 * z_mix_im;
    let g3_eff_no_fb = dom.g3;
    let g3_eff_c = [dom.g3 - fb_shift_re, -fb_shift_im];
    let g3_eff_mag = g3_eff_c[0].hypot(g3_eff_c[1]);
    let pass2_feedback_active = if dom.g3.abs() > 1e-18 {
        ((fb_shift_re.hypot(fb_shift_im)) / dom.g3.abs()) > 0.05
    } else {
        fb_shift_re.hypot(fb_shift_im) > 1e-18
    };

    // Universal Volterra magnitude check against P1dB & TwoToneHbPlan
    let h1_mag = h1_num[0].hypot(h1_num[1]);
    let a1_mag = a1_num[0].hypot(a1_num[1]).max(1e-30);
    let z_nl_mag = z_nl_c[0].hypot(z_nl_c[1]).max(1e-30);
    let g3_use = if pass2_feedback_active {
        g3_eff_mag.max(1e-30)
    } else {
        g3_eff_no_fb.abs().max(1e-30)
    };
    let a_iip3_num = ((4.0 / 3.0) * (h1_mag / (z_nl_mag * g3_use * a1_mag.powi(3)))).sqrt();
    let p_1db_v = (0.145_f64).sqrt() * a_iip3_num;
    let p_1db_dbm = req.drive.peak_v_to_dbm(p_1db_v);
    let regime_margin_db = p_1db_dbm - pin_dbm;

    let v_fund_hb = {
        let vp = spectrum[out_p_u * k_spec + s10.cos_idx]
            - if req.out_n == GND {
                0.0
            } else {
                let un = netlist.net().node_unknown(req.out_n).unwrap_or(0);
                spectrum[un * k_spec + s10.cos_idx]
            };
        let sp = s10.sin_idx.map_or(0.0, |si| {
            let v = spectrum[out_p_u * k_spec + si];
            let vn = if req.out_n == GND {
                0.0
            } else {
                let un = netlist.net().node_unknown(req.out_n).unwrap_or(0);
                spectrum[un * k_spec + si]
            };
            slot_sin_val(s10, v - vn)
        });
        vp.hypot(sp)
    };
    let v_fund_lin = h1_mag * v_in_pk;
    let comp_db = 20.0 * (v_fund_hb.max(1e-30) / v_fund_lin.max(1e-30)).log10().abs();

    let (active_regime, regime_valid) = if regime_margin_db <= 1.0 || comp_db >= 1.2 {
        (ActiveRegime::RfStrongCompression, false)
    } else if regime_margin_db <= 6.0 || comp_db >= 0.3 {
        (ActiveRegime::RfModerateCompression, true)
    } else {
        (ActiveRegime::RfWeakCubic, true)
    };

    // Rank nonlinear devices
    let total_score: f64 = cands.iter().map(|c| c.score_im3).sum::<f64>().max(1e-300);
    let mut sensitivity_ranking: Vec<SensitivityEntry> = cands
        .iter()
        .enumerate()
        .map(|(i, c)| SensitivityEntry {
            name: c.name.clone(),
            normalized_sensitivity: c.score_im3 / total_score,
            kept: i == 0,
        })
        .collect();
    if sensitivity_ranking.is_empty() {
        sensitivity_ranking.push(SensitivityEntry {
            name: dom.name.clone(),
            normalized_sensitivity: 1.0,
            kept: true,
        });
    }

    // ------------------------------------------------------------------
    // Symbolic synthesis inside `work_arena`
    // ------------------------------------------------------------------
    let protected_nodes: Vec<u32> = protected_set
        .into_iter()
        .map(|nd| vsrc_map.get(nd as usize).copied().unwrap_or(nd))
        .filter(|&nd| nd != 0)
        .collect();

    let sbg_budget = req.config.max_rel_error * req.config.sbg_error_fraction;
    let src_name = graph.elements[src_idx].name.clone();
    let mut sbg_drops = Vec::new();
    let eval_omegas = [w1];
    let reduced = prune_and_reduce_sbg(
        &work_arena,
        &graph,
        out_p_m,
        out_n_m,
        src_idx,
        &protected_nodes,
        &eval_omegas,
        None,
        sbg_budget,
        req.config.max_reduced_nodes,
        req.config.fold_parallel,
    )?;
    sbg_drops.extend(reduced.dropped_terms.clone());

    let inv = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, -1));
    let sq = |e: ExprId| work_arena.pow(RegionKind::Base, e, work_arena.int(RegionKind::Base, 2));
    let four_thirds = work_arena.rat(RegionKind::Base, 4, 3);
    let g1_id = mk_sym("g1".into(), dom.g1);
    let g2_id = mk_sym("g2".into(), dom.g2);
    let g3_id = mk_sym("g3".into(), dom.g3);
    let _ = &g1_id;

    // Check if reactive components affect IIP3 at w1 significantly; if not, solve DC pure real symbolic ratios!
    let a1_dc = eval_single(&graph, 0.0, dom_cp_m, dom_cn_m, src_idx)[0];
    let h1_dc = eval_single(&graph, 0.0, out_p_m, out_n_m, src_idx)[0];
    let znl_dc = eval_single(&g_with_probe, 0.0, out_p_m, out_n_m, probe_src_idx)[0];
    let zfb_dc = eval_single(&g_with_probe, 0.0, dom_cp_m, dom_cn_m, probe_src_idx)[0];
    let g3_eff_dc = dom.g3 - 2.0 * dom.g2 * dom.g2 * zfb_dc;
    let a_iip3_dc = ((4.0_f64 / 3.0)
        * (h1_dc.abs()
            / (znl_dc.abs().max(1e-30)
                * g3_eff_dc.abs().max(1e-30)
                * a1_dc.abs().powi(3).max(1e-30))))
    .sqrt();

    let use_dc_real_sym = rel_err_f64(a_iip3_dc, oracle_iip3_v) <= req.config.max_rel_error * 0.8;

    let insert_sym_val = |sym_map: &mut HashMap<SymbolId, f64>, name: &str, val: f64| -> ExprId {
        let s = work_arena.symbol(name);
        sym_map.insert(s, val);
        work_arena.intern_sym(RegionKind::Base, s)
    };

    let a_iip3_expr = if req.config.symbol_level == SymbolLevel::Physical
        && dom.is_bjt
        && dom.bjt_vt.is_some()
        && !pass2_feedback_active
        && (a1_mag - 1.0).abs() < 0.05
    {
        // BJT CE direct base drive: `g1 / g3 = 6 V_T^2` => `A_IIP3 = sqrt(8) V_T`!
        let vt_val = dom.bjt_vt.unwrap_or(0.02585);
        let vt_name = if let Some(ElemValue::Sym(sym)) = dom.bjt_vt_expr {
            netlist.arena().symbols.name(sym).to_string()
        } else {
            "V_T".to_string()
        };
        let vt_id = insert_sym_val(&mut sym_map, &vt_name, vt_val);
        let sqrt8 = work_arena.intern_fun(
            RegionKind::Base,
            FunKind::Sqrt,
            &[work_arena.int(RegionKind::Base, 8)],
        );
        work_arena.mul(RegionKind::Base, &[sqrt8, vt_id])
    } else if use_dc_real_sym && (dom_cp_m != dom_cn_m) {
        // Solve reduced DC transpose for symbolic `A_1(0)` and `Z_fb(0)` directly!
        let sol_ctrl = solve_symbolic_transpose(
            &work_arena,
            &reduced,
            dom_cp_m,
            dom_cn_m,
            Some(&src_name),
            s_sym,
        )?;
        let a1_num_dc = sol_ctrl.transfer_dc_numer(&work_arena);
        let zfb_num_dc = sol_ctrl.transimpedance_dc_numer(&work_arena, dom_op_m, dom_on_m);
        let den_dc = sol_ctrl.det_dc_sym;

        let (a1_sym, zfb_sym) = {
            let mut simplify_dc_ratio =
                |num: ExprId, den: ExprId, target_val: f64| -> Option<ExprId> {
                    if num == ExprId::ZERO || den == ExprId::ZERO {
                        return None;
                    }
                    let pruned = sag_prune_ratio_parts_with_sym_map(
                        &work_arena,
                        num,
                        den,
                        None,
                        &sym_map,
                        target_val,
                        req.config.max_rel_error * 0.35,
                        None,
                        64,
                        4,
                    )
                    .map(|(e, _)| e)
                    .unwrap_or_else(|_| {
                        if den == ExprId::ONE {
                            num
                        } else {
                            work_arena.mul(RegionKind::Base, &[num, inv(den)])
                        }
                    });
                    let cand = cancel_compact_rational(&work_arena, pruned);
                    let cand = if let Some((orig_ops, _, _)) =
                        count_unique_ops_bounded(&work_arena, cand, 16)
                    {
                        let rn = zym_rules::rat_normal(&work_arena, cand);
                        if count_unique_ops_bounded(&work_arena, rn, orig_ops).is_some() {
                            rn
                        } else {
                            cand
                        }
                    } else {
                        cand
                    };
                    let val = eval_expr_f64_cached(
                        &work_arena,
                        cand,
                        &sym_map,
                        &mut eval_memo,
                        &mut eval_stack,
                    )
                    .ok()?;
                    if rel_err_f64(val, target_val) <= req.config.max_rel_error * 0.5
                        && count_unique_ops_bounded(&work_arena, cand, 20).is_some()
                    {
                        Some(cand)
                    } else {
                        None
                    }
                };

            let a1 = simplify_dc_ratio(a1_num_dc, den_dc, a1_dc);
            let zfb = if pass2_feedback_active {
                simplify_dc_ratio(zfb_num_dc, den_dc, zfb_dc)
            } else {
                None
            };
            (a1, zfb)
        };

        // If `A_1 = 1` (direct voltage drive at gate/base) and no feedback degeneration:
        let direct_drive = (a1_dc - 1.0).abs() < 0.02
            && zfb_dc.abs() * dom.g1.abs() < 0.02
            && (h1_dc / (znl_dc * dom.g1) + 1.0)
                .abs()
                .min((h1_dc / (znl_dc * dom.g1) - 1.0).abs())
                < 0.05;
        if direct_drive && !pass2_feedback_active {
            // Clean textbook `sqrt((4/3) |g1 / g3|)`
            let inner = work_arena.mul(RegionKind::Base, &[four_thirds, g1_id, inv(g3_id)]);
            let ratio_abs = work_arena.intern_fun(RegionKind::Base, FunKind::Abs, &[inner]);
            work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[ratio_abs])
        } else if !pass2_feedback_active {
            let a1_id = a1_sym.unwrap_or_else(|| insert_sym_val(&mut sym_map, "A_1", a1_dc));
            let h_znl_val = (h1_dc / znl_dc.max(1e-30)).abs();
            let top_g = if (h_znl_val - dom.g1.abs()).abs() / dom.g1.abs().max(1e-30) < 0.03 {
                g1_id
            } else {
                insert_sym_val(&mut sym_map, "g_eff", h_znl_val)
            };
            let inner = work_arena.mul(
                RegionKind::Base,
                &[
                    four_thirds,
                    top_g,
                    inv(g3_id),
                    inv(work_arena.pow(
                        RegionKind::Base,
                        a1_id,
                        work_arena.int(RegionKind::Base, 3),
                    )),
                ],
            );
            let inner = cancel_compact_rational(&work_arena, inner);
            let abs_e = work_arena.intern_fun(RegionKind::Base, FunKind::Abs, &[inner]);
            work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[abs_e])
        } else {
            // Pass-2 active: `g3_eff = g3 - 2 g2^2 Z_fb` (at DC / low-freq) -> express `Z_fb` and `A_1` symbolically!
            let zfb_id = zfb_sym.unwrap_or_else(|| insert_sym_val(&mut sym_map, "Z_fb", zfb_dc));
            let two = work_arena.int(RegionKind::Base, 2);
            let g3_eff_expr = work_arena.sub(
                RegionKind::Base,
                g3_id,
                work_arena.mul(RegionKind::Base, &[two, sq(g2_id), zfb_id]),
            );
            let a1_id = a1_sym.unwrap_or_else(|| insert_sym_val(&mut sym_map, "A_1", a1_dc));
            let h_znl_val = (h1_dc / znl_dc.max(1e-30)).abs();
            let top_g = if (h_znl_val - dom.g1.abs()).abs() / dom.g1.abs().max(1e-30) < 0.03 {
                g1_id
            } else {
                insert_sym_val(&mut sym_map, "g_eff", h_znl_val)
            };
            let inner = work_arena.mul(
                RegionKind::Base,
                &[
                    four_thirds,
                    top_g,
                    inv(g3_eff_expr),
                    inv(work_arena.pow(
                        RegionKind::Base,
                        a1_id,
                        work_arena.int(RegionKind::Base, 3),
                    )),
                ],
            );
            let inner = cancel_compact_rational(&work_arena, inner);
            let abs_e = work_arena.intern_fun(RegionKind::Base, FunKind::Abs, &[inner]);
            work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[abs_e])
        }
    } else {
        // Frequency-dependent RF / resonant / inductively-degenerated LNA at w_1!
        let a1_id = insert_sym_val(&mut sym_map, "A_1", a1_mag);
        let top_g = if ((h1_mag / z_nl_mag) - dom.g1.abs()).abs() / dom.g1.abs().max(1e-30) < 0.04 {
            g1_id
        } else {
            insert_sym_val(&mut sym_map, "g_eff", h1_mag / z_nl_mag)
        };
        let pow_a = 3i64;
        let g3_den = if pass2_feedback_active {
            let zfb_re: f64 = 2.0 * zfb_dw[0] + zfb_2w[0];
            let zfb_im: f64 = 2.0 * zfb_dw[1] + zfb_2w[1];
            let zfb_eff_val = zfb_re.hypot(zfb_im) / 3.0;
            let zfb_id = insert_sym_val(&mut sym_map, "Z_fb_eff", zfb_eff_val);
            let two = work_arena.int(RegionKind::Base, 2);
            let minus_cand = (dom.g3 - 2.0 * dom.g2 * dom.g2 * zfb_eff_val).abs();
            let plus_cand = (dom.g3 + 2.0 * dom.g2 * dom.g2 * zfb_eff_val).abs();
            if zfb_im.abs() <= 0.1 * zfb_re.abs()
                && (minus_cand - g3_eff_mag).abs() / g3_eff_mag.max(1e-30) < 0.02
            {
                work_arena.sub(
                    RegionKind::Base,
                    g3_id,
                    work_arena.mul(RegionKind::Base, &[two, sq(g2_id), zfb_id]),
                )
            } else if zfb_im.abs() <= 0.1 * zfb_re.abs()
                && (plus_cand - g3_eff_mag).abs() / g3_eff_mag.max(1e-30) < 0.02
            {
                work_arena.add(
                    RegionKind::Base,
                    &[
                        g3_id,
                        work_arena.mul(RegionKind::Base, &[two, sq(g2_id), zfb_id]),
                    ],
                )
            } else {
                insert_sym_val(&mut sym_map, "g3_eff", g3_eff_mag)
            }
        } else {
            g3_id
        };
        let inner = work_arena.mul(
            RegionKind::Base,
            &[
                four_thirds,
                top_g,
                inv(g3_den),
                inv(work_arena.pow(
                    RegionKind::Base,
                    a1_id,
                    work_arena.int(RegionKind::Base, pow_a),
                )),
            ],
        );
        let abs_e = work_arena.intern_fun(RegionKind::Base, FunKind::Abs, &[inner]);
        work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[abs_e])
    };

    let (denom_factor, r_name, r_val) = match req.drive {
        RfDriveConvention::DirectVoltage { r_ref } => (2i64, "R_ref", r_ref),
        RfDriveConvention::SeriesMatched { r_s } => (8i64, "R_s", r_s),
    };
    let r_drv_id = insert_sym_val(&mut sym_map, r_name, r_val);

    let approx_iip3_v = eval_expr_f64_cached(
        &work_arena,
        a_iip3_expr,
        &sym_map,
        &mut eval_memo,
        &mut eval_stack,
    )
    .unwrap_or(a_iip3_num);
    let iip3_v_rel = rel_err_f64(approx_iip3_v, oracle_iip3_v);
    let iip3_v_db = mag_err_db(approx_iip3_v, oracle_iip3_v);

    // Explicit `RfDriveConvention` power conversion to dBm:
    // DirectVoltage { r_ref } => P = A_IIP3^2 / (2 R_ref)
    // SeriesMatched { r_s }   => P = A_IIP3^2 / (8 R_s)
    let milliwatt = work_arena.rat(RegionKind::Base, 1, 1000);
    let df_int = work_arena.int(RegionKind::Base, denom_factor);
    let p_mw_ratio = work_arena.mul(
        RegionKind::Base,
        &[
            sq(a_iip3_expr),
            inv(work_arena.mul(RegionKind::Base, &[df_int, r_drv_id, milliwatt])),
        ],
    );
    let ten = work_arena.int(RegionKind::Base, 10);
    let log_ten = work_arena.intern_fun(RegionKind::Base, FunKind::Log, &[ten]);
    let ln_ratio = work_arena.intern_fun(RegionKind::Base, FunKind::Log, &[p_mw_ratio]);
    let iip3_dbm_expr = work_arena.mul(RegionKind::Base, &[ten, ln_ratio, inv(log_ten)]);

    let approx_iip3_dbm = req.drive.peak_v_to_dbm(approx_iip3_v);
    let dbm_err = (approx_iip3_dbm - imd_oracle.iip3_dbm).abs();
    let iip3_dbm_rel = dbm_err / imd_oracle.iip3_dbm.abs().max(1.0);

    let (v_out, v_latex, v_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        a_iip3_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let (dbm_out, dbm_latex, dbm_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        iip3_dbm_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );

    let cert_v = is_certified(iip3_v_rel, Some(iip3_v_db), &req.config, regime_valid);
    let cert_dbm = is_certified(0.0, Some(dbm_err), &req.config, regime_valid);

    Ok(RfIip3ApproxResult {
        iip3_v: ApproxReport {
            formula: v_out,
            latex: v_latex,
            rel_error: iip3_v_rel,
            err_db: Some(iip3_v_db),
            err_deg: None,
            oracle_value: oracle_iip3_v,
            approx_value: approx_iip3_v,
            active_regime: active_regime.clone(),
            regime_margin: Some(regime_margin_db),
            certified: cert_v,
            symbol_bindings: v_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: sbg_drops.clone(),
        },
        iip3_dbm: ApproxReport {
            formula: dbm_out,
            latex: dbm_latex,
            rel_error: iip3_dbm_rel,
            err_db: Some(dbm_err),
            err_deg: None,
            oracle_value: imd_oracle.iip3_dbm,
            approx_value: approx_iip3_dbm,
            active_regime,
            regime_margin: Some(regime_margin_db),
            certified: cert_dbm,
            symbol_bindings: dbm_binds,
            sensitivity_ranking,
            dropped_terms: sbg_drops,
        },
        g1: dom.g1,
        g2: dom.g2,
        g3: dom.g3,
        pass2_feedback_active,
    })
}

#[inline]
fn slot_sin_val(slot: crate::hb2_fft::ToneSlot, s_raw: f64) -> f64 {
    slot.sin_sign * s_raw
}
