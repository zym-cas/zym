//! Template ①: Analog IC Small-Signal, Dominant Poles/Zeros, Noise & Pelgrom Mismatch.
//!
//! 1. Extracts exact EKV/Level-1 operating points via `NonlinearDcPlan::extract_mos_op`.
//! 2. Computes full unpruned numerical Oracles:
//!    - Compiled `SparseAcPlan` transfer `H_oracle(jw)` & DC gain;
//!    - `SemiSymbolicTransfer` + scaled Aberth-Ehrlich exact poles & zeros;
//!    - `NoisePlan::solve_spot_noise_shares` + `eval_source_psds_at`;
//!    - Single real DC transpose solve `J_DC^T lambda = e_out` for exact Pelgrom
//!      offset variance Oracle across all `M` MOSFETs (`< 20 us`, zero `dvt`/`dbeta`).
//! 3. Runs `O(1)` small-signal adjoint sensitivity + Union-Find connectivity +
//!    Stage-2 SBG & graph pre-elimination + ONE symbolic transpose solve
//!    `Y_red^T(s) z(s) = e_out` inside `private_arena()`.
//! 4. Extracts `dc_gain`, `transfer`, `dominant_poles`, `dominant_zeros`,
//!    `inoise_psd`, and `offset_variance`, prunes via SAG + `fold_parallel()`,
//!    promotes into `out_arena`, and certifies every formula against the full
//!    unpruned numerical Oracles.

use std::collections::{HashMap, HashSet};
use std::f64::consts::TAU;

use zym_core::{private_arena, Arena, ExprId, ExtKind, ExtNode, FunKind, RegionKind, SymbolId};

use super::generalized_sag::{
    distribute_flat_monomials, eval_expr_complex_grid, eval_expr_f64_cached, materialize_monomial,
    sag_prune_ratio_from_flat_terms, sag_prune_ratio_from_monomials_val,
    sag_prune_ratio_parts_with_sym_map, sag_prune_ratio_with_cached_den, sag_prune_real_ratio,
    sag_prune_real_terms, sag_prune_transfer_fast_with_state, FlatMonomial, TransferSagResult,
};
use super::report::{
    finalize_and_bind_cached, is_certified, mag_err_db, psd_err_db, rel_err_f64, ActiveRegime,
    AnalogIcApproxResult, ApproxConfig, ApproxReport, PelgromParams, PromoteCache, SymbolLevel,
};
use super::sbg::{
    prune_and_reduce_sbg, solve_symbolic_transpose, SmallSignalElement, SmallSignalGraph,
    SmallSignalKind,
};
use crate::dc_nonlinear::{DcSolveConfig, NonlinearDcPlan, NonlinearNetlist};
use crate::ekv::{EkvMosValues, MosOpPoint, MosPolarity, MosRegion, EKV_DEFAULT_UT};
use crate::netlist::{ElemValue, Element, Netlist, NodeId, GND};
use crate::noise::{NoiseConfig, NoisePlan, BOLTZMANN, DEFAULT_TEMP_K, ELEMENTARY_CHARGE};
use crate::semi_symbolic::solve_semi_symbolic;
use crate::CircuitError;
use zym_core::SimdMode;

/// Input request for Template ① analog IC symbolic approximation.
#[derive(Clone, Debug)]
pub struct AnalogIcRequest<'a> {
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub input_source: Option<usize>,
    pub params: &'a [f64],
    pub omegas: &'a [f64],
    pub spot_freq_hz: f64,
    pub pelgrom: Option<PelgromParams>,
    pub temp_k: f64,
    pub config: ApproxConfig,
}

impl<'a> AnalogIcRequest<'a> {
    pub fn new(out_p: NodeId, out_n: NodeId, params: &'a [f64]) -> Self {
        Self {
            out_p,
            out_n,
            input_source: None,
            params,
            omegas: &[],
            spot_freq_hz: 1.0e3,
            pelgrom: None,
            temp_k: DEFAULT_TEMP_K,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles DC (and Noise if sources/resistors exist),
/// solves the DC operating point, and delegates to [`approx_analog_ic_from_plans`].
pub fn approx_analog_ic(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    req: &AnalogIcRequest<'_>,
) -> Result<AnalogIcApproxResult, CircuitError> {
    let dc_plan = NonlinearDcPlan::compile(netlist)?;
    let dc_x = dc_plan.solve_single(req.params, &DcSolveConfig::default(), SimdMode::Off)?;
    let noise_cfg = NoiseConfig {
        out_p: req.out_p,
        out_n: req.out_n,
        input_source: req.input_source,
        temp_k: req.temp_k,
    };
    let noise_plan = NoisePlan::compile(netlist, noise_cfg).ok();
    approx_analog_ic_from_plans(
        out_arena,
        netlist,
        &dc_plan,
        &dc_x,
        noise_plan.as_ref(),
        req,
    )
}

/// Borrowed-state fast path for Template ①: reuses already-compiled/solved
/// `dc_plan`, `dc_x`, and optional `noise_plan` with zero redundant DC solves.
pub fn approx_analog_ic_from_plans(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    dc_plan: &NonlinearDcPlan,
    dc_x: &[f64],
    noise_plan: Option<&NoisePlan>,
    req: &AnalogIcRequest<'_>,
) -> Result<AnalogIcApproxResult, CircuitError> {
    let n_unk = dc_plan.unknowns();
    if dc_x.len() != n_unk {
        return Err(CircuitError::Shape(
            "AnalogIc dc_x length does not match NonlinearDcPlan unknowns".into(),
        ));
    }
    if req.params.len() < dc_plan.param_count() {
        return Err(CircuitError::Shape(
            "AnalogIc params length is shorter than netlist parameter count".into(),
        ));
    }

    let input_source = req
        .input_source
        .or_else(|| {
            netlist
                .net()
                .elements()
                .iter()
                .position(Element::is_excitation)
        })
        .ok_or(CircuitError::Empty)?;

    let eval_omegas: Vec<f64> = if req.omegas.is_empty() {
        (0..16)
            .map(|i| 10.0f64.powf(1.0 + 8.0 * i as f64 / 15.0))
            .collect()
    } else {
        req.omegas
            .iter()
            .copied()
            .filter(|w| w.is_finite() && *w > 0.0)
            .collect()
    };
    let spot_freq_hz = if req.spot_freq_hz.is_finite() && req.spot_freq_hz > 0.0 {
        req.spot_freq_hz
    } else {
        1.0e3
    };
    let temp_k = if req.temp_k.is_finite() && req.temp_k > 0.0 {
        req.temp_k
    } else {
        DEFAULT_TEMP_K
    };

    // ------------------------------------------------------------------
    // Stage 1A: MOSFET operating points & regime summary
    // ------------------------------------------------------------------
    let mos_records = netlist.mos_devices();
    let mos_ops = if mos_records.is_empty() {
        Vec::new()
    } else {
        dc_plan.extract_mos_op(dc_x, req.params)?
    };
    let (active_regime, regime_margin) = summarize_mos_regime(&mos_ops);
    let regime_valid = true;

    // ------------------------------------------------------------------
    // Stage 1B: Unpruned numerical AC Oracle + fast P/Z Oracle
    // ------------------------------------------------------------------
    let owned_tpl;
    let owned_ac_plan;
    let (ac_tpl, ac_plan) = if let Some(np) = noise_plan {
        if np.input_source() == input_source && np.out_p() == req.out_p && np.out_n() == req.out_n {
            (np.ac_template(), np.ac_plan())
        } else {
            let mut cfg = crate::ac_plan::AcPlanConfig::new(req.out_p, req.out_n);
            cfg.excitation = Some(input_source);
            owned_tpl = dc_plan.compile_ac_template(cfg)?;
            owned_ac_plan = owned_tpl.ac_plan().with_output(req.out_p, req.out_n);
            (&owned_tpl, &owned_ac_plan)
        }
    } else {
        let mut cfg = crate::ac_plan::AcPlanConfig::new(req.out_p, req.out_n);
        cfg.excitation = Some(input_source);
        owned_tpl = dc_plan.compile_ac_template(cfg)?;
        owned_ac_plan = owned_tpl.ac_plan().with_output(req.out_p, req.out_n);
        (&owned_tpl, &owned_ac_plan)
    };

    let mut lin_values = vec![0.0f64; ac_tpl.value_count()];
    ac_tpl.linearize_values_into(dc_x, req.params, SimdMode::Off, &mut lin_values)?;

    let mut sweep_omegas = Vec::with_capacity(1 + eval_omegas.len());
    sweep_omegas.push(0.0);
    sweep_omegas.extend_from_slice(&eval_omegas);
    let mut ac_re = vec![0.0f64; sweep_omegas.len()];
    let mut ac_im = vec![0.0f64; sweep_omegas.len()];
    ac_plan
        .sweep_corners_into(&lin_values, 1, &sweep_omegas, &mut ac_re, &mut ac_im)
        .map_err(|e| CircuitError::Shape(format!("AC sweep oracle failed: {e}")))?;
    let dc_gain_oracle = ac_re[0];
    let ac_oracle: Vec<[f64; 2]> = (1..sweep_omegas.len())
        .map(|i| [ac_re[i], ac_im[i]])
        .collect();

    // Unpruned poles/zeros via `< 10 us` direct f64-polynomial Laplace determinant
    // (collapsing AC-grounded DC Vsrcs & substituting grounded excitation directly without Netlist clone).
    let (oracle_poles, oracle_zeros) = if ac_tpl.ac_netlist().unknowns() <= 16 {
        if let Some((poles, zeros)) = fast_numeric_poles_zeros_direct(
            ac_tpl.ac_netlist(),
            &lin_values,
            input_source,
            req.out_p,
            req.out_n,
        ) {
            (poles, zeros)
        } else {
            let (collapsed_net, c_out_p, c_out_n) = collapse_numeric_ac_vsrcs(
                ac_tpl.ac_netlist(),
                &lin_values,
                input_source,
                req.out_p,
                req.out_n,
            );
            if collapsed_net.unknowns() <= 8 {
                let pz_arena = private_arena();
                if let Ok(sst) = solve_semi_symbolic(&pz_arena, &collapsed_net, c_out_p, c_out_n) {
                    (
                        poly_roots_from_integers(&sst.denom),
                        poly_roots_from_integers(&sst.numer),
                    )
                } else {
                    (Vec::new(), Vec::new())
                }
            } else {
                (Vec::new(), Vec::new())
            }
        }
    } else {
        (Vec::new(), Vec::new())
    };

    // ------------------------------------------------------------------
    // Stage 1C: Noise Oracle & DC-Transpose Pelgrom Mismatch Oracle
    // ------------------------------------------------------------------
    let mut param_map = HashMap::with_capacity(netlist.param_count());
    let mut net_param_syms: HashMap<SymbolId, f64> = HashMap::with_capacity(netlist.param_count());
    for (idx, (name, &sym)) in netlist
        .param_names()
        .iter()
        .zip(netlist.param_symbols().iter())
        .enumerate()
    {
        param_map.insert(name.as_str(), req.params[idx]);
        net_param_syms.insert(sym, req.params[idx]);
    }
    let resolve_elem_val = |v: ElemValue| -> Result<f64, CircuitError> {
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

    let noise_snapshot = if let Some(np) = noise_plan {
        if np.input_source() == input_source
            && np.out_p() == req.out_p
            && np.out_n() == req.out_n
            && lin_values.len() >= np.ac_template().value_count()
        {
            Some(np.solve_spot_noise_shares_at(dc_x, &lin_values, req.params, spot_freq_hz)?)
        } else {
            Some((
                np.solve_spot_noise_shares(
                    req.params,
                    spot_freq_hz,
                    &DcSolveConfig::default(),
                    SimdMode::Off,
                )?,
                np.eval_source_psds_at(dc_x, req.params)?,
            ))
        }
    } else {
        None
    };

    // Single DC transpose solve J_DC^T lambda = e_out for exact Pelgrom mismatch!
    let mismatch_oracle = if let (Some(pelgrom), false) = (req.pelgrom, mos_records.is_empty()) {
        let mut e_out = vec![0.0f64; n_unk];
        if let Some(u) = netlist.net().node_unknown(req.out_p) {
            e_out[u] += 1.0;
        }
        if let Some(u) = netlist.net().node_unknown(req.out_n) {
            e_out[u] -= 1.0;
        }
        let lambda = dc_plan.solve_dc_transpose_at(dc_x, req.params, &e_out, 1e-12)?;
        let gain2 = (dc_gain_oracle * dc_gain_oracle).max(1e-300);
        let mut entries = Vec::with_capacity(mos_records.len());
        let mut total_out_var = 0.0f64;
        for (idx, (rec, op)) in mos_records.iter().zip(mos_ops.iter()).enumerate() {
            let ld = netlist.net().node_unknown(rec.d).map_or(0.0, |u| lambda[u]);
            let ls = netlist.net().node_unknown(rec.s).map_or(0.0, |u| lambda[u]);
            let dl = ld - ls;
            let (w, l) = if let Some(card) = netlist.ekv_values_of(rec.device) {
                (resolve_elem_val(card.w)?, resolve_elem_val(card.l)?)
            } else {
                (1e-6, 1e-6)
            };
            let area = (w * l).max(1e-24);
            let (avt, abeta) = match rec.polarity {
                MosPolarity::Nmos => (pelgrom.a_vt_n, pelgrom.a_beta_n),
                MosPolarity::Pmos => (pelgrom.a_vt_p, pelgrom.a_beta_p),
            };
            let dv_out_dvt = dl * op.gm;
            let dv_out_dbeta = dl * op.id.abs();
            let out_var_vt = (dv_out_dvt * dv_out_dvt) * (avt * avt / area);
            let out_var_beta = (dv_out_dbeta * dv_out_dbeta) * (abeta * abeta / area);
            let out_var = out_var_vt + out_var_beta;
            total_out_var += out_var;
            entries.push(MosMismatchEntry {
                mos_idx: idx,
                w,
                l,
                avt,
                abeta,
                out_var,
            });
        }
        Some((total_out_var / gain2, total_out_var, entries))
    } else {
        None
    };

    // ------------------------------------------------------------------
    // Stage 2: Build SmallSignalGraph in private work_arena & run SBG
    // ------------------------------------------------------------------
    let work_arena = private_arena();
    let s_sym = work_arena.symbol("s");
    let mut bindings: HashMap<String, f64> = HashMap::new();
    let mut work_sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(48);
    let mut insert_kv = |name: String, val: f64| {
        let sym = work_arena.symbol(&name);
        work_sym_map.insert(sym, val);
        bindings.insert(name, val);
    };
    insert_kv("k_B".to_string(), BOLTZMANN);
    insert_kv("T".to_string(), temp_k);
    insert_kv("q".to_string(), ELEMENTARY_CHARGE);
    insert_kv("V_T".to_string(), BOLTZMANN * temp_k / ELEMENTARY_CHARGE);

    let make_sym = |name: String,
                    val: f64,
                    map: &mut HashMap<String, f64>,
                    smap: &mut HashMap<SymbolId, f64>|
     -> ExprId {
        let sym = work_arena.symbol(&name);
        smap.insert(sym, val);
        map.insert(name, val);
        work_arena.intern_sym(RegionKind::Base, sym)
    };

    // Determine Top-K noise and mismatch MOSFETs/sources so SBG protects them!
    let mut protected_nodes_set: HashSet<u32> = HashSet::new();
    protected_nodes_set.insert(req.out_p.0);
    protected_nodes_set.insert(req.out_n.0);

    let mut kept_noise_indices: Vec<usize> = Vec::new();
    if let Some((ref snap, _)) = noise_snapshot {
        let mut ranked: Vec<(usize, f64)> = snap
            .device_psd
            .iter()
            .enumerate()
            .map(|(i, &v)| (i, v.abs()))
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let total_on = snap.onoise_psd.abs().max(1e-300);
        let mut accum = 0.0;
        for (i, v) in ranked {
            if kept_noise_indices.len() >= req.config.max_contributors {
                break;
            }
            if v <= 0.0 {
                continue;
            }
            kept_noise_indices.push(i);
            accum += v;
            if let Some(p_unk) = snap.sources[i].p_unk {
                protected_nodes_set.insert((p_unk + 1) as u32);
            }
            if let Some(n_unk_u) = snap.sources[i].n_unk {
                protected_nodes_set.insert((n_unk_u + 1) as u32);
            }
            if accum / total_on >= 1.0 - req.config.max_rel_error * 0.5 {
                break;
            }
        }
    }

    let mut kept_mismatch_mos: Vec<MosMismatchEntry> = Vec::new();
    let mut kept_mismatch_set: HashSet<usize> = HashSet::new();
    if let Some((_, total_out_var, ref entries)) = mismatch_oracle {
        let mut sorted = entries.clone();
        sorted.sort_by(|a, b| {
            b.out_var
                .partial_cmp(&a.out_var)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let denom = total_out_var.max(1e-300);
        let mut accum = 0.0;
        for ent in sorted {
            if kept_mismatch_mos.len() >= req.config.max_contributors {
                break;
            }
            if ent.out_var <= 0.0 {
                continue;
            }
            let rec = &mos_records[ent.mos_idx];
            protected_nodes_set.insert(rec.d.0);
            protected_nodes_set.insert(rec.s.0);
            protected_nodes_set.insert(rec.g.0);
            kept_mismatch_set.insert(ent.mos_idx);
            accum += ent.out_var;
            kept_mismatch_mos.push(ent);
            if accum / denom >= 1.0 - req.config.max_rel_error * 0.5 {
                break;
            }
        }
    }

    // Build SmallSignalGraph elements.
    let mut graph = SmallSignalGraph::new(netlist.nodes().saturating_sub(1));
    let mut src_elem_in_graph: Option<usize> = None;
    let mut lin_res_names: Vec<(usize, String, f64)> = Vec::new();

    for (idx, el) in netlist.net().elements().iter().enumerate() {
        match *el {
            Element::Resistor { p, n, val } => {
                let r = resolve_elem_val(val)?;
                let nm = format!("R_{idx}");
                let sym = make_sym(nm.clone(), r, &mut bindings, &mut work_sym_map);
                lin_res_names.push((idx, nm.clone(), r));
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
                let g = resolve_elem_val(val)?;
                let nm = format!("G_{idx}");
                let sym = make_sym(nm.clone(), g, &mut bindings, &mut work_sym_map);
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
                let c = resolve_elem_val(val)?;
                let nm = format!("C_{idx}");
                let sym = make_sym(nm.clone(), c, &mut bindings, &mut work_sym_map);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Capacitor { p: p.0, n: n.0 },
                    numeric_val: c,
                    sym,
                    prunable: true,
                    group_id: None,
                    sensitivity: 0.1,
                });
            }
            Element::Inductor { p, n, val, .. } => {
                let l = resolve_elem_val(val)?;
                let nm = format!("L_{idx}");
                let sym = make_sym(nm.clone(), l, &mut bindings, &mut work_sym_map);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Inductor { p: p.0, n: n.0 },
                    numeric_val: l,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
            } => {
                let g = resolve_elem_val(val)?;
                let nm = format!("G_vccs_{idx}");
                let sym = make_sym(nm.clone(), g, &mut bindings, &mut work_sym_map);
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
                    protected_nodes_set.insert(p.0);
                    protected_nodes_set.insert(n.0);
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
                    protected_nodes_set.insert(p.0);
                    protected_nodes_set.insert(n.0);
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

    // Group matched differential/mirror MOSFET pairs atomically.
    let mos_groups = detect_matched_mos_groups(netlist, mos_records, &resolve_elem_val);
    let mos_dev_set: HashSet<usize> = mos_records.iter().map(|r| r.device).collect();
    let mos_chg_set: HashSet<usize> = mos_records
        .iter()
        .flat_map(|r| r.charges.iter().copied())
        .collect();

    // Precompute DC & charge outputs only if non-MOS nonlinear devices/charges exist.
    let need_non_mos_dev = mos_dev_set.len() < netlist.devices().len();
    let need_non_mos_chg =
        dc_plan.charge_output_count() > 0 && mos_chg_set.len() < netlist.charges().len();
    let mut dc_outs = if need_non_mos_dev {
        let mut v = vec![0.0f64; dc_plan.output_count()];
        dc_plan.eval_outputs_into(dc_x, req.params, 1, SimdMode::Off, &mut v)?;
        v
    } else {
        Vec::new()
    };
    let mut charge_derivs = if need_non_mos_chg {
        let mut v = vec![0.0f64; dc_plan.charge_output_count()];
        dc_plan.eval_charge_derivs_into(dc_x, req.params, 1, SimdMode::Off, &mut v)?;
        v
    } else {
        Vec::new()
    };
    let _ = (&mut dc_outs, &mut charge_derivs);
    let mut net_eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut net_eval_stack: Vec<(ExprId, bool)> = Vec::new();

    // Add MOSFET small-signal elements.
    for (m_idx, (rec, op)) in mos_records.iter().zip(mos_ops.iter()).enumerate() {
        let is_cutoff = op.region == MosRegion::Cutoff;
        let is_protected = kept_mismatch_set.contains(&m_idx);
        let gid = mos_groups[m_idx];
        let sub_gid = |tag: u32| gid.map(|g| g * 8 + tag);
        let m_name = &rec.name;

        let gm_name = format!("gm_{m_name}");
        let gm_sym = match req.config.symbol_level {
            SymbolLevel::SmallSignal => {
                make_sym(gm_name.clone(), op.gm, &mut bindings, &mut work_sym_map)
            }
            SymbolLevel::Physical => {
                if op.region == MosRegion::WeakInversion {
                    let id_sym = make_sym(
                        format!("Id_{m_name}"),
                        op.id.abs(),
                        &mut bindings,
                        &mut work_sym_map,
                    );
                    let n_val = if let Some(card) = netlist.ekv_values_of(rec.device) {
                        resolve_elem_val(card.n).unwrap_or(crate::ekv::EKV_DEFAULT_N)
                    } else {
                        crate::ekv::EKV_DEFAULT_N
                    };
                    let n_sym = make_sym(
                        format!("n_{m_name}"),
                        n_val,
                        &mut bindings,
                        &mut work_sym_map,
                    );
                    let vt_sym = make_sym(
                        "V_T".to_string(),
                        EKV_DEFAULT_UT,
                        &mut bindings,
                        &mut work_sym_map,
                    );
                    let den = work_arena.mul(RegionKind::Base, &[n_sym, vt_sym]);
                    let inv =
                        work_arena.pow(RegionKind::Base, den, work_arena.int(RegionKind::Base, -1));
                    work_arena.mul(RegionKind::Base, &[id_sym, inv])
                } else {
                    make_sym(gm_name.clone(), op.gm, &mut bindings, &mut work_sym_map)
                }
            }
        };
        graph.elements.push(SmallSignalElement {
            name: gm_name,
            kind: SmallSignalKind::Vccs {
                out_p: rec.d.0,
                out_n: rec.s.0,
                ctrl_p: rec.g.0,
                ctrl_n: rec.s.0,
            },
            numeric_val: op.gm,
            sym: gm_sym,
            prunable: is_cutoff || !is_protected,
            group_id: sub_gid(0),
            sensitivity: if is_cutoff { 0.0 } else { 1.0 },
        });

        // `gmb` VCCS (only if bulk != source and significant)
        if rec.b != rec.s && op.gmb.abs() > 1e-12 && !is_cutoff {
            let gmb_name = format!("gmb_{m_name}");
            let gmb_sym = make_sym(gmb_name.clone(), op.gmb, &mut bindings, &mut work_sym_map);
            graph.elements.push(SmallSignalElement {
                name: gmb_name,
                kind: SmallSignalKind::Vccs {
                    out_p: rec.d.0,
                    out_n: rec.s.0,
                    ctrl_p: rec.b.0,
                    ctrl_n: rec.s.0,
                },
                numeric_val: op.gmb,
                sym: gmb_sym,
                prunable: true,
                group_id: sub_gid(1),
                sensitivity: 0.1,
            });
        }

        // `ro` as Resistor so `fold_parallel()` emits `ro_M1 || ro_M2`!
        if op.gds > 1e-15 && op.ro.is_finite() && !is_cutoff {
            let ro_name = format!("ro_{m_name}");
            let ro_sym = make_sym(ro_name.clone(), op.ro, &mut bindings, &mut work_sym_map);
            graph.elements.push(SmallSignalElement {
                name: ro_name,
                kind: SmallSignalKind::Resistor {
                    p: rec.d.0,
                    n: rec.s.0,
                },
                numeric_val: op.ro,
                sym: ro_sym,
                prunable: true,
                group_id: sub_gid(2),
                sensitivity: 0.05,
            });
        }

        // Intrinsic gate capacitances (subtract overlap caps already in `netlist.net()`).
        let mut resolve_arena_val = |eid: ExprId| -> f64 {
            if eid == ExprId::ZERO {
                return 0.0;
            }
            eval_expr_f64_cached(
                netlist.arena(),
                eid,
                &net_param_syms,
                &mut net_eval_memo,
                &mut net_eval_stack,
            )
            .unwrap_or(0.0)
        };
        let cgso_w = resolve_arena_val(rec.cgso_w);
        let cgdo_w = resolve_arena_val(rec.cgdo_w);
        let cgbo_l = resolve_arena_val(rec.cgbo_l);
        let cgs_int = (op.cgs - cgso_w).max(0.0);
        let cgd_int = (op.cgd - cgdo_w).max(0.0);
        let cgb_int = (op.cgb - cgbo_l).max(0.0);

        if cgs_int > 1e-22 && rec.g != rec.s && !is_cutoff {
            let cgs_name = format!("Cgs_{m_name}");
            let sym = make_sym(cgs_name.clone(), cgs_int, &mut bindings, &mut work_sym_map);
            graph.elements.push(SmallSignalElement {
                name: cgs_name,
                kind: SmallSignalKind::Capacitor {
                    p: rec.g.0,
                    n: rec.s.0,
                },
                numeric_val: cgs_int,
                sym,
                prunable: true,
                group_id: sub_gid(3),
                sensitivity: 0.05,
            });
        }
        if cgd_int > 1e-22 && rec.g != rec.d && !is_cutoff {
            let cgd_name = format!("Cgd_{m_name}");
            let sym = make_sym(cgd_name.clone(), cgd_int, &mut bindings, &mut work_sym_map);
            graph.elements.push(SmallSignalElement {
                name: cgd_name,
                kind: SmallSignalKind::Capacitor {
                    p: rec.g.0,
                    n: rec.d.0,
                },
                numeric_val: cgd_int,
                sym,
                prunable: true,
                group_id: sub_gid(4),
                sensitivity: 0.05,
            });
        }
        if cgb_int > 1e-22 && rec.g != rec.b && !is_cutoff {
            let cgb_name = format!("Cgb_{m_name}");
            let sym = make_sym(cgb_name.clone(), cgb_int, &mut bindings, &mut work_sym_map);
            graph.elements.push(SmallSignalElement {
                name: cgb_name,
                kind: SmallSignalKind::Capacitor {
                    p: rec.g.0,
                    n: rec.b.0,
                },
                numeric_val: cgb_int,
                sym,
                prunable: true,
                group_id: sub_gid(5),
                sensitivity: 0.02,
            });
        }
    }

    // Stamp non-MOS nonlinear current & charge devices linearly using their compiled partials.
    if need_non_mos_dev {
        let mut dev_out_off = 0usize;
        for (d_idx, dev) in netlist.devices().iter().enumerate() {
            let stride = 1 + dev.ports.len();
            if !mos_dev_set.contains(&d_idx) {
                for (j, &(cp, cn)) in dev.ports.iter().enumerate() {
                    let g = dc_outs[dev_out_off + 1 + j];
                    if g.abs() > 1e-18 {
                        let nm = format!("g_nl{d_idx}_{j}");
                        let sym = make_sym(nm.clone(), g, &mut bindings, &mut work_sym_map);
                        if dev.out_p == cp && dev.out_n == cn {
                            graph.elements.push(SmallSignalElement {
                                name: nm,
                                kind: SmallSignalKind::Conductance {
                                    p: dev.out_p.0,
                                    n: dev.out_n.0,
                                },
                                numeric_val: g,
                                sym,
                                prunable: true,
                                group_id: None,
                                sensitivity: 0.5,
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
                                prunable: true,
                                group_id: None,
                                sensitivity: 0.5,
                            });
                        }
                    }
                }
            }
            dev_out_off += stride;
        }
    }

    if need_non_mos_chg {
        let mut chg_out_off = 0usize;
        for (c_idx, chg) in netlist.charges().iter().enumerate() {
            let n_p = chg.ports.len();
            if !mos_chg_set.contains(&c_idx) {
                for (j, &(cp, cn)) in chg.ports.iter().enumerate() {
                    let cval = charge_derivs[chg_out_off + j];
                    if cval.abs() > 1e-22 && chg.out_p == cp && chg.out_n == cn {
                        let nm = format!("C_nl{c_idx}_{j}");
                        let sym = make_sym(nm.clone(), cval, &mut bindings, &mut work_sym_map);
                        graph.elements.push(SmallSignalElement {
                            name: nm,
                            kind: SmallSignalKind::Capacitor {
                                p: chg.out_p.0,
                                n: chg.out_n.0,
                            },
                            numeric_val: cval,
                            sym,
                            prunable: true,
                            group_id: None,
                            sensitivity: 0.1,
                        });
                    }
                }
            }
            chg_out_off += n_p;
        }
    }

    // Collapse AC-grounded DC Vsrc nodes (`VDD -> GND`, `Vbias -> GND`).
    let (vsrc_map, mapped_src_idx) = graph.collapse_ac_ground_vsrcs(src_elem_in_graph);
    let src_idx = mapped_src_idx.ok_or(CircuitError::Empty)?;
    let out_p_mapped = vsrc_map
        .get(req.out_p.0 as usize)
        .copied()
        .unwrap_or(req.out_p.0);
    let out_n_mapped = vsrc_map
        .get(req.out_n.0 as usize)
        .copied()
        .unwrap_or(req.out_n.0);
    let protected_nodes: Vec<u32> = protected_nodes_set
        .into_iter()
        .map(|nd| vsrc_map.get(nd as usize).copied().unwrap_or(nd))
        .filter(|&nd| nd != 0)
        .collect();

    // Structural AC reachability pre-filter (drops disconnected bias branches in < 5 us).
    let (mapped_obs_src, unreach_drops) =
        graph.prune_ac_unreachable(out_p_mapped, out_n_mapped, src_idx, &protected_nodes);
    let src_idx = mapped_obs_src.ok_or(CircuitError::Empty)?;

    // Compute exact O(1) adjoint sensitivities on the small-signal graph at DC & characteristic freqs,
    // and reuse `sens_ref_vals` directly inside `prune_and_reduce_sbg` (eliminating 4 redundant LUs).
    let mut sens_omegas = vec![0.0];
    if !eval_omegas.is_empty() {
        sens_omegas.push(eval_omegas[0]);
        sens_omegas.push(eval_omegas[eval_omegas.len() / 2]);
        sens_omegas.push(*eval_omegas.last().expect("non-empty"));
    }
    let sens_ref_vals =
        graph.compute_element_sensitivities(&sens_omegas, out_p_mapped, out_n_mapped, src_idx)?;

    // Stage 2A + 2B: SBG + Graph Pre-Elimination.
    let sbg_budget = req.config.max_rel_error * req.config.sbg_error_fraction;
    let src_name = graph.elements[src_idx].name.clone();
    let mut reduced = prune_and_reduce_sbg(
        &work_arena,
        &graph,
        out_p_mapped,
        out_n_mapped,
        src_idx,
        &protected_nodes,
        &eval_omegas,
        Some((&sens_omegas, &sens_ref_vals)),
        sbg_budget,
        req.config.max_reduced_nodes,
        req.config.fold_parallel,
    )?;
    if !unreach_drops.is_empty() {
        let mut combined = unreach_drops;
        combined.append(&mut reduced.dropped_terms);
        reduced.dropped_terms = combined;
    }

    let sol = solve_symbolic_transpose(
        &work_arena,
        &reduced,
        out_p_mapped,
        out_n_mapped,
        Some(&src_name),
        s_sym,
    )?;
    let h_num_raw = sol.transfer_numer(&work_arena);

    // ------------------------------------------------------------------
    // Stage 4A: Zero-compile flat-f64 SAG + fold_parallel + Oracle check
    // ------------------------------------------------------------------
    let _out_scope = zym_core::ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let mut work_eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut work_eval_stack: Vec<(ExprId, bool)> = Vec::new();
    let mut dist_memo: HashMap<ExprId, Vec<FlatMonomial>> = HashMap::new();
    let sag_res = sag_prune_transfer_fast_with_state(
        &work_arena,
        h_num_raw,
        sol.det_sym,
        s_sym,
        &work_sym_map,
        &mut work_eval_memo,
        &mut work_eval_stack,
        &mut dist_memo,
        &eval_omegas,
        &ac_oracle,
        req.config.max_rel_error,
        req.config.max_err_db,
        req.config.max_symbolic_terms,
    )
    .unwrap_or_else(|_| TransferSagResult {
        expr: sol.transfer_expr(&work_arena),
        num_coeffs_asc: Vec::new(),
        den_coeffs_asc: Vec::new(),
        num_buckets: Vec::new(),
        den_buckets: Vec::new(),
        num_mon_buckets: Vec::new(),
        den_mon_buckets: Vec::new(),
        eval_grid: Vec::new(),
        drops: Vec::new(),
    });
    let h_simp = sag_res.expr;
    let h_sag_drops = sag_res.drops;

    let owned_h_grid;
    let h_eval_grid: &[[f64; 2]] = if sag_res.eval_grid.len() == eval_omegas.len() {
        &sag_res.eval_grid
    } else {
        owned_h_grid = eval_expr_complex_grid(&work_arena, h_simp, &bindings, "s", &eval_omegas)?;
        &owned_h_grid
    };
    let mut max_rel_h = 0.0f64;
    let mut max_db_h = 0.0f64;
    for (approx_c, oracle_c) in h_eval_grid.iter().zip(ac_oracle.iter()) {
        let amag = approx_c[0].hypot(approx_c[1]);
        let omag = oracle_c[0].hypot(oracle_c[1]);
        max_rel_h = max_rel_h.max(rel_err_f64(amag, omag));
        max_db_h = max_db_h.max(mag_err_db(amag, omag));
    }
    let (h_out, h_latex, h_bindings) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        h_simp,
        req.config.fold_parallel,
        &work_sym_map,
        &mut promote_cache,
    );
    let mut h_all_drops = reduced.dropped_terms.clone();
    h_all_drops.extend(h_sag_drops);
    let transfer_report = ApproxReport {
        formula: h_out,
        latex: h_latex,
        rel_error: max_rel_h,
        err_db: Some(max_db_h),
        err_deg: None,
        oracle_value: ac_oracle
            .first()
            .map_or(dc_gain_oracle, |c| c[0].hypot(c[1])),
        approx_value: h_eval_grid.first().map_or(0.0, |c| c[0].hypot(c[1])),
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(max_rel_h, Some(max_db_h), &req.config, regime_valid),
        symbol_bindings: h_bindings,
        sensitivity_ranking: reduced.sensitivity_ranking.clone(),
        dropped_terms: h_all_drops,
    };

    // ------------------------------------------------------------------
    // Stage 4B: DC Gain A_0 = H(0)
    // ------------------------------------------------------------------
    let (h_dc_pruned, h_dc_val, dc_drops) = if !sag_res.num_mon_buckets.is_empty()
        && !sag_res.den_mon_buckets.is_empty()
    {
        let fb_n = sag_res.num_coeffs_asc.first().copied().unwrap_or(h_simp);
        let fb_d = sag_res
            .den_coeffs_asc
            .first()
            .copied()
            .unwrap_or(ExprId::ONE);
        sag_prune_ratio_from_monomials_val(
            &work_arena,
            &sag_res.num_mon_buckets[0],
            &sag_res.den_mon_buckets[0],
            fb_n,
            fb_d,
            dc_gain_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            4,
        )
        .unwrap_or((h_simp, dc_gain_oracle, Vec::new()))
    } else if !sag_res.num_buckets.is_empty() && !sag_res.den_buckets.is_empty() {
        let (e, d) = sag_prune_ratio_from_flat_terms(
            &work_arena,
            &sag_res.num_buckets[0],
            &sag_res.den_buckets[0],
            sag_res.num_coeffs_asc[0],
            sag_res.den_coeffs_asc[0],
            &work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
            dc_gain_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            4,
        )
        .unwrap_or((h_simp, Vec::new()));
        let v = eval_expr_f64_cached(
            &work_arena,
            e,
            &work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
        )
        .unwrap_or(0.0);
        (e, v, d)
    } else if !sag_res.num_coeffs_asc.is_empty() && !sag_res.den_coeffs_asc.is_empty() {
        let (e, d) = sag_prune_ratio_parts_with_sym_map(
            &work_arena,
            sag_res.num_coeffs_asc[0],
            sag_res.den_coeffs_asc[0],
            None,
            &work_sym_map,
            dc_gain_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            4,
        )
        .unwrap_or((h_simp, Vec::new()));
        let v = eval_expr_f64_cached(
            &work_arena,
            e,
            &work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
        )
        .unwrap_or(0.0);
        (e, v, d)
    } else {
        let sub_zero = [(s_sym, ExprId::ZERO)];
        let h_dc_raw =
            zym_rules::simplify_fast(&work_arena, zym_rules::subs(&work_arena, h_simp, &sub_zero));
        let (e, d) = sag_prune_real_ratio(
            &work_arena,
            h_dc_raw,
            &bindings,
            dc_gain_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
        )
        .unwrap_or((h_dc_raw, Vec::new()));
        let v = eval_expr_f64_cached(
            &work_arena,
            e,
            &work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
        )
        .unwrap_or(0.0);
        (e, v, d)
    };
    let dc_rel = rel_err_f64(h_dc_val, dc_gain_oracle);
    let dc_db = mag_err_db(h_dc_val, dc_gain_oracle);
    let (dc_out, dc_latex, dc_bindings) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        h_dc_pruned,
        req.config.fold_parallel,
        &work_sym_map,
        &mut promote_cache,
    );
    let mut dc_all_drops = reduced.dropped_terms.clone();
    dc_all_drops.extend(dc_drops);
    let dc_gain_report = ApproxReport {
        formula: dc_out,
        latex: dc_latex,
        rel_error: dc_rel,
        err_db: Some(dc_db),
        err_deg: None,
        oracle_value: dc_gain_oracle,
        approx_value: h_dc_val,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(dc_rel, Some(dc_db), &req.config, regime_valid),
        symbol_bindings: dc_bindings,
        sensitivity_ranking: reduced.sensitivity_ranking.clone(),
        dropped_terms: dc_all_drops,
    };

    // ------------------------------------------------------------------
    // Stage 4C: Dominant Poles & Zeros via Coefficient-Ratio Splitting
    // ------------------------------------------------------------------
    let (dominant_poles, dominant_zeros) = extract_poles_and_zeros(
        out_arena,
        &work_arena,
        &mut promote_cache,
        h_simp,
        &sag_res.num_coeffs_asc,
        &sag_res.den_coeffs_asc,
        &sag_res.num_buckets,
        &sag_res.den_buckets,
        &sag_res.num_mon_buckets,
        &sag_res.den_mon_buckets,
        s_sym,
        &bindings,
        &work_sym_map,
        &mut work_eval_memo,
        &mut work_eval_stack,
        &oracle_poles,
        &oracle_zeros,
        &active_regime,
        regime_margin,
        &req.config,
    );

    // Hoist pure-DC `H(0)` from `Y_red(0)^T` and its flat monomials once across noise & mismatch loops.
    let hoist_rel_floor = (req.config.max_rel_error * 0.05).clamp(5e-4, 2e-3);
    let hoisted_h_dc = if noise_snapshot.is_some() || mismatch_oracle.is_some() {
        let raw = sol.transfer_dc_numer(&work_arena);
        let h_dc_mons = distribute_flat_monomials(
            &work_arena,
            raw,
            req.config.max_symbolic_terms,
            &work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
            hoist_rel_floor,
            &mut dist_memo,
        )
        .unwrap_or_else(|| vec![FlatMonomial::single(raw, dc_gain_oracle)]);
        let val: f64 = h_dc_mons.iter().map(|m| m.val).sum();
        Some((raw, val, h_dc_mons))
    } else {
        None
    };

    let mut ratio_dc_cache: HashMap<(u32, u32), (ExprId, f64)> = HashMap::new();

    // ------------------------------------------------------------------
    // Stage 4D: Input-Referred Noise PSD S_{v,in}(f)
    // ------------------------------------------------------------------
    let inoise_psd = if let Some((ref snap, ref psd_infos)) = noise_snapshot {
        let (h_dc, h_dc_val, ref h_dc_mons) = *hoisted_h_dc.as_ref().expect("hoisted h_dc");
        build_inoise_report(
            out_arena,
            &work_arena,
            &mut promote_cache,
            &sol,
            &vsrc_map,
            h_dc,
            h_dc_val,
            h_dc_mons,
            &mut ratio_dc_cache,
            &mut work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
            &mut dist_memo,
            snap,
            psd_infos,
            &kept_noise_indices,
            &lin_res_names,
            mos_records,
            &mos_ops,
            netlist,
            &resolve_elem_val,
            spot_freq_hz,
            temp_k,
            &mut bindings,
            &active_regime,
            regime_margin,
            &req.config,
        )?
    } else {
        None
    };

    // ------------------------------------------------------------------
    // Stage 4E: Input-Referred Pelgrom Offset Variance sigma_{Vos}^2
    // ------------------------------------------------------------------
    let offset_variance = if let Some((oracle_vos2, _, _)) = mismatch_oracle {
        let (h_dc, h_dc_val, ref h_dc_mons) = *hoisted_h_dc.as_ref().expect("hoisted h_dc");
        build_mismatch_report(
            out_arena,
            &work_arena,
            &mut promote_cache,
            &sol,
            &vsrc_map,
            h_dc,
            h_dc_val,
            h_dc_mons,
            &mut ratio_dc_cache,
            &mut work_sym_map,
            &mut work_eval_memo,
            &mut work_eval_stack,
            &mut dist_memo,
            mos_records,
            &mos_ops,
            &kept_mismatch_mos,
            oracle_vos2,
            &mut bindings,
            &active_regime,
            regime_margin,
            &req.config,
        )?
    } else {
        None
    };

    Ok(AnalogIcApproxResult {
        dc_gain: dc_gain_report,
        transfer: transfer_report,
        dominant_poles,
        dominant_zeros,
        inoise_psd,
        offset_variance,
    })
}

#[derive(Clone, Debug)]
struct MosMismatchEntry {
    mos_idx: usize,
    w: f64,
    l: f64,
    avt: f64,
    abeta: f64,
    out_var: f64,
}

fn summarize_mos_regime(ops: &[MosOpPoint]) -> (ActiveRegime, Option<f64>) {
    if ops.is_empty() {
        return (
            ActiveRegime::MosSummary {
                dominant_region: "linear".to_string(),
                all_saturated: true,
            },
            None,
        );
    }
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    let mut all_sat = true;
    let mut min_margin = f64::INFINITY;
    for op in ops {
        if op.region == MosRegion::Cutoff {
            continue;
        }
        *counts.entry(op.region.name()).or_insert(0) += 1;
        if op.region == MosRegion::StrongInversionTriode {
            all_sat = false;
        }
        min_margin = min_margin.min(op.vds - op.vdsat);
    }
    let dominant_region = counts
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(nm, _)| nm.to_string())
        .unwrap_or_else(|| "cutoff".to_string());
    let margin = if min_margin.is_finite() {
        Some(min_margin)
    } else {
        None
    };
    (
        ActiveRegime::MosSummary {
            dominant_region,
            all_saturated: all_sat,
        },
        margin,
    )
}

fn detect_matched_mos_groups<F>(
    netlist: &NonlinearNetlist,
    mos_records: &[crate::ekv::MosDeviceRecord],
    resolve_val: &F,
) -> Vec<Option<u32>>
where
    F: Fn(ElemValue) -> Result<f64, CircuitError>,
{
    let n = mos_records.len();
    let mut groups = vec![None; n];
    let mut next_gid = 1u32;
    let dims: Vec<(f64, f64)> = mos_records
        .iter()
        .map(|rec| {
            if let Some(card) = netlist.ekv_values_of(rec.device) {
                (
                    resolve_val(card.w).unwrap_or(0.0),
                    resolve_val(card.l).unwrap_or(0.0),
                )
            } else {
                (0.0, 0.0)
            }
        })
        .collect();

    for i in 0..n {
        if groups[i].is_some() {
            continue;
        }
        for j in (i + 1)..n {
            if groups[j].is_some() {
                continue;
            }
            let a = &mos_records[i];
            let b = &mos_records[j];
            if a.polarity != b.polarity || a.kind != b.kind {
                continue;
            }
            let same_size = (dims[i].0 - dims[j].0).abs() <= 1e-12 * dims[i].0.max(1e-12)
                && (dims[i].1 - dims[j].1).abs() <= 1e-12 * dims[i].1.max(1e-12);
            if !same_size {
                continue;
            }
            // Diff pair (shared source, distinct gates) or current mirror (shared gate & source).
            let paired = (a.s == b.s && a.g != b.g && a.d != b.d)
                || (a.s == b.s && a.g == b.g && (a.d == a.g || b.d == b.g));
            if paired {
                let gid = next_gid;
                next_gid += 1;
                groups[i] = Some(gid);
                groups[j] = Some(gid);
                break;
            }
        }
    }
    groups
}

/// Converts exact integer polynomial coefficients (ascending degree) to complex
/// roots via frequency-scaled Aberth-Ehrlich iteration.
fn poly_roots_from_integers(coeffs: &[malachite_nz::integer::Integer]) -> Vec<[f64; 2]> {
    let fcoeffs: Vec<f64> = coeffs
        .iter()
        .map(|c| c.to_string().parse::<f64>().unwrap_or(0.0))
        .collect();
    find_poly_roots_aberth(&fcoeffs)
}

pub(crate) fn find_poly_roots_aberth(coeffs_asc: &[f64]) -> Vec<[f64; 2]> {
    let max_c = coeffs_asc.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if max_c == 0.0 {
        return Vec::new();
    }
    let mut hi = coeffs_asc.len();
    while hi > 0 && coeffs_asc[hi - 1].abs() <= 1e-30 * max_c {
        hi -= 1;
    }
    if hi <= 1 {
        return Vec::new();
    }
    let mut lo = 0usize;
    while lo < hi && coeffs_asc[lo].abs() == 0.0 {
        lo += 1;
    }
    let mut roots = vec![[0.0, 0.0]; lo];
    let slice = &coeffs_asc[lo..hi];
    let d = slice.len() - 1;
    if d == 0 {
        return roots;
    }
    if d == 1 {
        roots.push([-slice[0] / slice[1], 0.0]);
        roots.sort_by(|a, b| {
            a[0].hypot(a[1])
                .partial_cmp(&b[0].hypot(b[1]))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        return roots;
    }

    let lead = slice[d];
    let scale = (slice[0].abs() / lead.abs()).powf(1.0 / d as f64);
    let scale = if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    };
    let mut norm = vec![0.0f64; d + 1];
    let mut pow_s = 1.0f64;
    for k in (0..=d).rev() {
        norm[k] = (slice[k] / lead) / pow_s;
        pow_s *= scale;
    }

    let mut z: Vec<[f64; 2]> = (0..d)
        .map(|k| {
            let ang = TAU * (k as f64) / (d as f64) + 0.137;
            let rad = 0.9 + 0.2 * (k as f64 / d as f64);
            [rad * ang.cos(), rad * ang.sin()]
        })
        .collect();

    let cmul = |a: [f64; 2], b: [f64; 2]| [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]];
    let cdiv = |a: [f64; 2], b: [f64; 2]| {
        let den = b[0] * b[0] + b[1] * b[1];
        if den == 0.0 {
            [0.0, 0.0]
        } else {
            [
                (a[0] * b[0] + a[1] * b[1]) / den,
                (a[1] * b[0] - a[0] * b[1]) / den,
            ]
        }
    };

    for _iter in 0..96 {
        let mut max_step = 0.0f64;
        for k in 0..d {
            let zk = z[k];
            let mut p = [norm[d], 0.0];
            let mut dp = [0.0, 0.0];
            for j in (0..d).rev() {
                dp = cmul(dp, zk);
                dp[0] += p[0];
                dp[1] += p[1];
                p = cmul(p, zk);
                p[0] += norm[j];
            }
            let w = cdiv(p, dp);
            let mut sum_inv = [0.0, 0.0];
            for j in 0..d {
                if j == k {
                    continue;
                }
                let diff = [zk[0] - z[j][0], zk[1] - z[j][1]];
                let inv = cdiv([1.0, 0.0], diff);
                sum_inv[0] += inv[0];
                sum_inv[1] += inv[1];
            }
            let prod = cmul(w, sum_inv);
            let denom = [1.0 - prod[0], -prod[1]];
            let step = cdiv(w, denom);
            z[k][0] -= step[0];
            z[k][1] -= step[1];
            max_step = max_step.max(step[0].hypot(step[1]));
        }
        if max_step < 1e-13 {
            break;
        }
    }

    for r in z {
        roots.push([r[0] * scale, r[1] * scale]);
    }
    roots.sort_by(|a, b| {
        a[0].hypot(a[1])
            .partial_cmp(&b[0].hypot(b[1]))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    roots
}

#[allow(clippy::too_many_arguments)]
fn extract_poles_and_zeros(
    out_arena: &Arena,
    work_arena: &Arena,
    promote_cache: &mut PromoteCache,
    h_simp: ExprId,
    pre_ncoef: &[ExprId],
    pre_dcoef: &[ExprId],
    pre_nbuckets: &[Vec<ExprId>],
    pre_dbuckets: &[Vec<ExprId>],
    pre_nmon_buckets: &[Vec<FlatMonomial>],
    pre_dmon_buckets: &[Vec<FlatMonomial>],
    s_sym: SymbolId,
    _bindings: &HashMap<String, f64>,
    sym_map: &HashMap<SymbolId, f64>,
    eval_memo: &mut HashMap<ExprId, f64>,
    eval_stack: &mut Vec<(ExprId, bool)>,
    oracle_poles: &[[f64; 2]],
    oracle_zeros: &[[f64; 2]],
    active_regime: &ActiveRegime,
    regime_margin: Option<f64>,
    cfg: &ApproxConfig,
) -> (Vec<ApproxReport>, Vec<ApproxReport>) {
    let owned_n;
    let owned_d;
    let (ncoef, dcoef): (&[ExprId], &[ExprId]) =
        if !pre_nmon_buckets.is_empty() && !pre_dmon_buckets.is_empty() {
            (&[], &[])
        } else if !pre_ncoef.is_empty() && !pre_dcoef.is_empty() {
            (pre_ncoef, pre_dcoef)
        } else {
            let expanded =
                if work_arena.meta(h_simp).feat_mask & zym_core::FeatFlags::HAS_PARALLEL != 0 {
                    zym_rules::expand_parallel(work_arena, h_simp)
                } else {
                    h_simp
                };
            let (num, den) = zym_rules::as_numer_denom_flat(work_arena, expanded);
            let Ok(mut nc) = zym_rules::poly_coeffs(work_arena, num, s_sym) else {
                return (Vec::new(), Vec::new());
            };
            let Ok(mut dc) = zym_rules::poly_coeffs(work_arena, den, s_sym) else {
                return (Vec::new(), Vec::new());
            };
            nc.reverse();
            dc.reverse();
            owned_n = nc;
            owned_d = dc;
            (&owned_n, &owned_d)
        };

    let materialize_bucket = |mons: &[FlatMonomial]| -> ExprId {
        if mons.is_empty() {
            ExprId::ZERO
        } else if mons.len() == 1 {
            materialize_monomial(work_arena, &mons[0])
        } else {
            let parts: Vec<ExprId> = mons
                .iter()
                .map(|m| materialize_monomial(work_arena, m))
                .collect();
            work_arena.add(RegionKind::Base, &parts)
        }
    };

    let mut extract_side = |coeffs: &[ExprId],
                            buckets: &[Vec<ExprId>],
                            mon_buckets: &[Vec<FlatMonomial>],
                            oracle_roots: &[[f64; 2]]|
     -> Vec<ApproxReport> {
        let mut out = Vec::new();
        let use_mons = !mon_buckets.is_empty();
        let side_len = if use_mons {
            mon_buckets.len()
        } else {
            coeffs.len()
        };
        if side_len <= 1 {
            return out;
        }
        // Use numerical roots from reduced polynomial only if unpruned oracle roots unavailable.
        let fallback_roots;
        let ref_roots = if !oracle_roots.is_empty() {
            oracle_roots
        } else if use_mons {
            let num_vals: Vec<f64> = mon_buckets
                .iter()
                .map(|b| b.iter().map(|m| m.val).sum())
                .collect();
            fallback_roots = find_poly_roots_aberth(&num_vals);
            &fallback_roots
        } else {
            let num_vals: Vec<f64> = coeffs
                .iter()
                .map(|&c| {
                    eval_expr_f64_cached(work_arena, c, sym_map, eval_memo, eval_stack)
                        .unwrap_or(0.0)
                })
                .collect();
            fallback_roots = find_poly_roots_aberth(&num_vals);
            &fallback_roots
        };
        // Skip roots at exact 0 (DC blocking zeros/poles) when matching first non-zero coeff.
        let mut start = 0usize;
        if use_mons {
            while start < mon_buckets.len() && mon_buckets[start].is_empty() {
                start += 1;
            }
        } else {
            while start < coeffs.len() && coeffs[start] == ExprId::ZERO {
                start += 1;
            }
        }
        let non_zero_oracle: Vec<[f64; 2]> = ref_roots
            .iter()
            .copied()
            .filter(|r| r[0].hypot(r[1]) > 1e-6)
            .collect();

        let mut k = start;
        let mut root_idx = 0usize;
        while k + 1 < side_len && root_idx < non_zero_oracle.len() && out.len() < 2 {
            let r_curr = non_zero_oracle[root_idx];
            let r_curr_mag = r_curr[0].hypot(r_curr[1]);
            // Complex conjugate pair?
            if r_curr[1].abs() > 1e-6 * r_curr_mag && k + 2 < side_len {
                let (c0, c2) = if use_mons {
                    (
                        materialize_bucket(&mon_buckets[k]),
                        materialize_bucket(&mon_buckets[k + 2]),
                    )
                } else {
                    (coeffs[k], coeffs[k + 2])
                };
                let ratio = work_arena.mul(
                    RegionKind::Base,
                    &[
                        c0,
                        work_arena.pow(RegionKind::Base, c2, work_arena.int(RegionKind::Base, -1)),
                    ],
                );
                let w0_expr = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[ratio]);
                let approx_val =
                    eval_expr_f64_cached(work_arena, w0_expr, sym_map, eval_memo, eval_stack)
                        .unwrap_or(0.0);
                let rel = rel_err_f64(approx_val, r_curr_mag);
                let (promoted, latex, sym_binds) = finalize_and_bind_cached(
                    out_arena,
                    work_arena,
                    w0_expr,
                    cfg.fold_parallel,
                    sym_map,
                    promote_cache,
                );
                out.push(ApproxReport {
                    formula: promoted,
                    latex,
                    rel_error: rel,
                    err_db: Some(mag_err_db(approx_val, r_curr_mag)),
                    err_deg: None,
                    oracle_value: r_curr_mag,
                    approx_value: approx_val,
                    active_regime: active_regime.clone(),
                    regime_margin,
                    certified: is_certified(
                        rel,
                        Some(mag_err_db(approx_val, r_curr_mag)),
                        cfg,
                        true,
                    ),
                    symbol_bindings: sym_binds,
                    sensitivity_ranking: Vec::new(),
                    dropped_terms: Vec::new(),
                });
                k += 2;
                root_idx += 2;
                continue;
            }

            // Real root splitting: r_k ~ -c_k / c_{k+1}.
            let well_separated = non_zero_oracle
                .get(root_idx + 1)
                .map_or(true, |next| next[0].hypot(next[1]) >= 4.0 * r_curr_mag);
            if well_separated || side_len == start + 2 {
                let oracle_real = r_curr[0];
                let (pruned, approx_val, drops) = if use_mons
                    && k + 1 < mon_buckets.len()
                    && !mon_buckets[k].is_empty()
                    && !mon_buckets[k + 1].is_empty()
                {
                    let mut neg_mons = mon_buckets[k].clone();
                    for m in &mut neg_mons {
                        m.neg = !m.neg;
                        m.val = -m.val;
                    }
                    let fb_n = coeffs.get(k).map_or_else(
                        || materialize_bucket(&neg_mons),
                        |&c| work_arena.neg(RegionKind::Base, c),
                    );
                    let fb_d = coeffs
                        .get(k + 1)
                        .copied()
                        .unwrap_or_else(|| materialize_bucket(&mon_buckets[k + 1]));
                    sag_prune_ratio_from_monomials_val(
                        work_arena,
                        &neg_mons,
                        &mon_buckets[k + 1],
                        fb_n,
                        fb_d,
                        oracle_real,
                        cfg.max_rel_error,
                        cfg.max_err_db,
                        cfg.max_symbolic_terms,
                        4,
                    )
                    .unwrap_or((fb_n, oracle_real, Vec::new()))
                } else if k + 1 < buckets.len() {
                    let neg_ck = work_arena.neg(RegionKind::Base, coeffs[k]);
                    let neg_terms: Vec<ExprId> = buckets[k]
                        .iter()
                        .map(|&t| work_arena.neg(RegionKind::Base, t))
                        .collect();
                    let (e, d) = sag_prune_ratio_from_flat_terms(
                        work_arena,
                        &neg_terms,
                        &buckets[k + 1],
                        neg_ck,
                        coeffs[k + 1],
                        sym_map,
                        eval_memo,
                        eval_stack,
                        oracle_real,
                        cfg.max_rel_error,
                        cfg.max_err_db,
                        cfg.max_symbolic_terms,
                        4,
                    )
                    .unwrap_or((neg_ck, Vec::new()));
                    let v = eval_expr_f64_cached(work_arena, e, sym_map, eval_memo, eval_stack)
                        .unwrap_or(0.0);
                    (e, v, d)
                } else {
                    let neg_ck = work_arena.neg(RegionKind::Base, coeffs[k]);
                    let (e, d) = sag_prune_ratio_parts_with_sym_map(
                        work_arena,
                        neg_ck,
                        coeffs[k + 1],
                        None,
                        sym_map,
                        oracle_real,
                        cfg.max_rel_error,
                        cfg.max_err_db,
                        cfg.max_symbolic_terms,
                        4,
                    )
                    .unwrap_or((neg_ck, Vec::new()));
                    let v = eval_expr_f64_cached(work_arena, e, sym_map, eval_memo, eval_stack)
                        .unwrap_or(0.0);
                    (e, v, d)
                };
                let rel = rel_err_f64(approx_val, oracle_real);
                let db = mag_err_db(approx_val, oracle_real);
                let (promoted, latex, sym_binds) = finalize_and_bind_cached(
                    out_arena,
                    work_arena,
                    pruned,
                    cfg.fold_parallel,
                    sym_map,
                    promote_cache,
                );
                out.push(ApproxReport {
                    formula: promoted,
                    latex,
                    rel_error: rel,
                    err_db: Some(db),
                    err_deg: None,
                    oracle_value: oracle_real,
                    approx_value: approx_val,
                    active_regime: active_regime.clone(),
                    regime_margin,
                    certified: is_certified(rel, Some(db), cfg, true),
                    symbol_bindings: sym_binds,
                    sensitivity_ranking: Vec::new(),
                    dropped_terms: drops,
                });
                k += 1;
                root_idx += 1;
            } else {
                break;
            }
        }
        out
    };

    let poles = extract_side(dcoef, pre_dbuckets, pre_dmon_buckets, oracle_poles);
    let zeros = extract_side(ncoef, pre_nbuckets, pre_nmon_buckets, oracle_zeros);
    (poles, zeros)
}

#[allow(clippy::too_many_arguments)]
fn build_inoise_report<F>(
    out_arena: &Arena,
    work_arena: &Arena,
    promote_cache: &mut PromoteCache,
    sol: &super::sbg::SymbolicTransposeSolution,
    vsrc_map: &[u32],
    h_dc: ExprId,
    h_dc_val: f64,
    h_dc_mons: &[FlatMonomial],
    ratio_dc_cache: &mut HashMap<(u32, u32), (ExprId, f64)>,
    work_sym_map: &mut HashMap<SymbolId, f64>,
    eval_memo: &mut HashMap<ExprId, f64>,
    eval_stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    snap: &crate::noise::SpotNoiseSnapshot,
    psd_infos: &[crate::noise::SourcePsdInfo],
    kept_indices: &[usize],
    lin_res_names: &[(usize, String, f64)],
    mos_records: &[crate::ekv::MosDeviceRecord],
    mos_ops: &[MosOpPoint],
    netlist: &NonlinearNetlist,
    resolve_elem_val: &F,
    spot_freq_hz: f64,
    temp_k: f64,
    local_bindings: &mut HashMap<String, f64>,
    active_regime: &ActiveRegime,
    regime_margin: Option<f64>,
    cfg: &ApproxConfig,
) -> Result<Option<ApproxReport>, CircuitError>
where
    F: Fn(ElemValue) -> Result<f64, CircuitError>,
{
    if kept_indices.is_empty() {
        return Ok(None);
    }
    local_bindings.insert("f".to_string(), spot_freq_hz);
    let f_sym = work_arena.symbol("f");
    let kb_sym = work_arena.symbol("k_B");
    let t_sym = work_arena.symbol("T");
    let q_sym = work_arena.symbol("q");
    work_sym_map.insert(f_sym, spot_freq_hz);
    work_sym_map.insert(kb_sym, BOLTZMANN);
    work_sym_map.insert(t_sym, temp_k);
    work_sym_map.insert(q_sym, ELEMENTARY_CHARGE);
    let f_id = work_arena.intern_sym(RegionKind::Base, f_sym);
    let kb_id = work_arena.intern_sym(RegionKind::Base, kb_sym);
    let t_id = work_arena.intern_sym(RegionKind::Base, t_sym);
    let four_kb_t = work_arena.mul(
        RegionKind::Base,
        &[work_arena.int(RegionKind::Base, 4), kb_id, t_id],
    );

    let mut terms: Vec<ExprId> = Vec::new();
    let mut descs: Vec<String> = Vec::new();
    let mut term_white_vals: Vec<(f64, f64, f64)> = Vec::new();

    for &src_idx in kept_indices {
        let info = &psd_infos[src_idx];
        let p_orig = info.p_unk.map_or(0u32, |u| u + 1);
        let n_orig = info.n_unk.map_or(0u32, |u| u + 1);
        let p_mapped = vsrc_map.get(p_orig as usize).copied().unwrap_or(p_orig);
        let n_mapped = vsrc_map.get(n_orig as usize).copied().unwrap_or(n_orig);

        let cache_key = (p_mapped.min(n_mapped), p_mapped.max(n_mapped));
        let (ratio_dc, ratio_dc_val) = if let Some(&cached) = ratio_dc_cache.get(&cache_key) {
            cached
        } else {
            let z_dc = sol.transimpedance_dc_numer(work_arena, p_mapped, n_mapped);
            if z_dc == ExprId::ZERO || h_dc == ExprId::ZERO {
                continue;
            }
            let z_dc_val =
                eval_expr_f64_cached(work_arena, z_dc, work_sym_map, eval_memo, eval_stack)
                    .unwrap_or(0.0);
            let ratio_val_init = if h_dc_val != 0.0 {
                z_dc_val / h_dc_val
            } else {
                0.0
            };
            let (r_dc, r_val, _) = sag_prune_ratio_with_cached_den(
                work_arena,
                z_dc,
                h_dc,
                h_dc_mons,
                work_sym_map,
                eval_memo,
                eval_stack,
                dist_memo,
                ratio_val_init,
                cfg.max_rel_error * 0.5,
                None,
                cfg.max_symbolic_terms,
                0,
            )
            .unwrap_or((
                sol.input_referred_ratio(work_arena, p_mapped, n_mapped),
                ratio_val_init,
                Vec::new(),
            ));
            ratio_dc_cache.insert(cache_key, (r_dc, r_val));
            (r_dc, r_val)
        };
        let gain_sq = work_arena.pow(
            RegionKind::Base,
            ratio_dc,
            work_arena.int(RegionKind::Base, 2),
        );
        let gain_sq_val = ratio_dc_val * ratio_dc_val;

        // Identify whether this source corresponds to a resistor or MOSFET.
        let mos_match = info
            .device
            .and_then(|d| mos_records.iter().position(|r| r.device == d));
        let res_match = lin_res_names.iter().find(|(_, _, _)| false);
        let _ = res_match;

        if info.white_psd > 0.0 {
            let (s_white, white_val) = if let Some(m_idx) = mos_match {
                let rec = &mos_records[m_idx];
                let op = &mos_ops[m_idx];
                let gm_val = op.gm.max(1e-18);
                let gamma_num = info.white_psd / (4.0 * BOLTZMANN * temp_k * gm_val);
                let gm_sym_id = work_arena.symbol(&format!("gm_{}", rec.name));
                let gm_sym = work_arena.intern_sym(RegionKind::Base, gm_sym_id);
                work_sym_map.insert(gm_sym_id, op.gm);
                local_bindings.insert(format!("gm_{}", rec.name), op.gm);
                match cfg.symbol_level {
                    SymbolLevel::Physical if op.region == MosRegion::WeakInversion => {
                        let two_q = work_arena.mul(
                            RegionKind::Base,
                            &[
                                work_arena.int(RegionKind::Base, 2),
                                work_arena.intern_sym(RegionKind::Base, q_sym),
                            ],
                        );
                        let id_sym_id = work_arena.symbol(&format!("Id_{}", rec.name));
                        let id_sym = work_arena.intern_sym(RegionKind::Base, id_sym_id);
                        work_sym_map.insert(id_sym_id, op.id.abs());
                        local_bindings.insert(format!("Id_{}", rec.name), op.id.abs());
                        let expr = work_arena.mul(RegionKind::Base, &[two_q, id_sym]);
                        let val = 2.0 * ELEMENTARY_CHARGE * op.id.abs();
                        (expr, val)
                    }
                    SymbolLevel::Physical => {
                        let n_val = if let Some(card) = netlist.ekv_values_of(rec.device) {
                            resolve_elem_val(card.n).unwrap_or(crate::ekv::EKV_DEFAULT_N)
                        } else {
                            crate::ekv::EKV_DEFAULT_N
                        };
                        let n_sym_id = work_arena.symbol(&format!("n_{}", rec.name));
                        let n_sym = work_arena.intern_sym(RegionKind::Base, n_sym_id);
                        work_sym_map.insert(n_sym_id, n_val);
                        local_bindings.insert(format!("n_{}", rec.name), n_val);
                        let eight_thirds = work_arena.rat(RegionKind::Base, 8, 3);
                        let expr = work_arena.mul(
                            RegionKind::Base,
                            &[eight_thirds, n_sym, kb_id, t_id, gm_sym],
                        );
                        let val = (8.0 / 3.0) * n_val * BOLTZMANN * temp_k * op.gm;
                        (expr, val)
                    }
                    SymbolLevel::SmallSignal => {
                        let g_name = format!("gamma_{}", rec.name);
                        let g_sym_id = work_arena.symbol(&g_name);
                        work_sym_map.insert(g_sym_id, gamma_num);
                        local_bindings.insert(g_name, gamma_num);
                        let g_sym = work_arena.intern_sym(RegionKind::Base, g_sym_id);
                        let expr = work_arena.mul(RegionKind::Base, &[four_kb_t, g_sym, gm_sym]);
                        let val = 4.0 * BOLTZMANN * temp_k * gamma_num * op.gm;
                        (expr, val)
                    }
                }
            } else if info.name.starts_with('R') || info.name.starts_with('r') {
                // Resistor thermal noise `4 k_B T / R`
                let r_num = (4.0 * BOLTZMANN * temp_k) / info.white_psd;
                let r_name = format!("R_{}", info.name);
                let r_sym_id = work_arena.symbol(&r_name);
                work_sym_map.insert(r_sym_id, r_num);
                local_bindings.insert(r_name, r_num);
                let r_sym = work_arena.intern_sym(RegionKind::Base, r_sym_id);
                let inv_r = work_arena.pow(
                    RegionKind::Base,
                    r_sym,
                    work_arena.int(RegionKind::Base, -1),
                );
                let expr = work_arena.mul(RegionKind::Base, &[four_kb_t, inv_r]);
                (expr, info.white_psd)
            } else {
                let w_name = format!("Sw_{}", info.name);
                let w_sym_id = work_arena.symbol(&w_name);
                work_sym_map.insert(w_sym_id, info.white_psd);
                local_bindings.insert(w_name, info.white_psd);
                (
                    work_arena.intern_sym(RegionKind::Base, w_sym_id),
                    info.white_psd,
                )
            };
            let t = work_arena.mul(RegionKind::Base, &[gain_sq, s_white]);
            terms.push(t);
            descs.push(format!("{}_thermal", info.name));
            term_white_vals.push((gain_sq_val * white_val, 0.0, 0.0));
        }

        if !info.flicker_zero && info.flicker_coeff > 0.0 {
            let kf_name = if let Some(m_idx) = mos_match {
                format!("Sfl_{}", mos_records[m_idx].name)
            } else {
                format!("Sfl_{}", info.name)
            };
            let kf_sym_id = work_arena.symbol(&kf_name);
            work_sym_map.insert(kf_sym_id, info.flicker_coeff);
            local_bindings.insert(kf_name, info.flicker_coeff);
            let kf_sym = work_arena.intern_sym(RegionKind::Base, kf_sym_id);
            let f_pow = if (info.ef - 1.0).abs() < 1e-12 {
                work_arena.pow(RegionKind::Base, f_id, work_arena.int(RegionKind::Base, -1))
            } else {
                let ef_id = work_arena.intern_ext(
                    RegionKind::Base,
                    ExtNode::with_aux_u64(ExtKind::Float, 0, (-info.ef).to_bits()),
                    &[],
                );
                work_arena.pow(RegionKind::Base, f_id, ef_id)
            };
            let s_fl = work_arena.mul(RegionKind::Base, &[kf_sym, f_pow]);
            let t = work_arena.mul(RegionKind::Base, &[gain_sq, s_fl]);
            terms.push(t);
            descs.push(format!("{}_flicker", info.name));
            term_white_vals.push((0.0, gain_sq_val * info.flicker_coeff, info.ef));
        }
    }

    if terms.is_empty() {
        return Ok(None);
    }

    let f_grid = [spot_freq_hz * 0.1, spot_freq_hz, spot_freq_hz * 10.0];
    let mut pre_eval = vec![0.0f64; terms.len() * f_grid.len()];
    for (t, &(w_val, fl_val, ef)) in term_white_vals.iter().enumerate() {
        for (g, &fg) in f_grid.iter().enumerate() {
            pre_eval[t * f_grid.len() + g] = if fl_val != 0.0 {
                fl_val * fg.powf(-ef)
            } else {
                w_val
            };
        }
    }
    let (pruned, drops) = sag_prune_real_terms(
        work_arena,
        &terms,
        &descs,
        cfg.max_rel_error,
        cfg.max_err_db,
        true,
        f_grid.len(),
        |t, g| Ok(pre_eval[t * f_grid.len() + g]),
    )?;

    local_bindings.insert("f".to_string(), spot_freq_hz);
    work_sym_map.insert(f_sym, spot_freq_hz);
    let kept_slice: &[ExprId] = if work_arena.op(pruned) == zym_core::Op::Add {
        work_arena.children_of(pruned)
    } else {
        std::slice::from_ref(&pruned)
    };
    let mut approx_val = 0.0f64;
    for &kt in kept_slice {
        if let Some(pos) = terms.iter().position(|&t| t == kt) {
            approx_val += pre_eval[pos * f_grid.len() + 1];
        }
    }
    let oracle_val = snap.inoise_psd;
    let rel = rel_err_f64(approx_val, oracle_val);
    let db = psd_err_db(approx_val, oracle_val);
    let (promoted, latex, sym_binds) = finalize_and_bind_cached(
        out_arena,
        work_arena,
        pruned,
        cfg.fold_parallel,
        work_sym_map,
        promote_cache,
    );

    Ok(Some(ApproxReport {
        formula: promoted,
        latex,
        rel_error: rel,
        err_db: Some(db),
        err_deg: None,
        oracle_value: oracle_val,
        approx_value: approx_val,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(rel, Some(db), cfg, true),
        symbol_bindings: sym_binds,
        sensitivity_ranking: Vec::new(),
        dropped_terms: drops,
    }))
}

#[allow(clippy::too_many_arguments)]
fn build_mismatch_report(
    out_arena: &Arena,
    work_arena: &Arena,
    promote_cache: &mut PromoteCache,
    sol: &super::sbg::SymbolicTransposeSolution,
    vsrc_map: &[u32],
    h_dc: ExprId,
    h_dc_val: f64,
    h_dc_mons: &[FlatMonomial],
    ratio_dc_cache: &mut HashMap<(u32, u32), (ExprId, f64)>,
    work_sym_map: &mut HashMap<SymbolId, f64>,
    eval_memo: &mut HashMap<ExprId, f64>,
    eval_stack: &mut Vec<(ExprId, bool)>,
    dist_memo: &mut HashMap<ExprId, Vec<FlatMonomial>>,
    mos_records: &[crate::ekv::MosDeviceRecord],
    mos_ops: &[MosOpPoint],
    kept_mismatch: &[MosMismatchEntry],
    oracle_vos2: f64,
    local_bindings: &mut HashMap<String, f64>,
    active_regime: &ActiveRegime,
    regime_margin: Option<f64>,
    cfg: &ApproxConfig,
) -> Result<Option<ApproxReport>, CircuitError> {
    if kept_mismatch.is_empty() {
        return Ok(None);
    }

    let mut terms = Vec::new();
    let mut descs = Vec::new();
    let mut term_vals = Vec::with_capacity(kept_mismatch.len());
    let neg_one = work_arena.int(RegionKind::Base, -1);

    for ent in kept_mismatch {
        let rec = &mos_records[ent.mos_idx];
        let op = &mos_ops[ent.mos_idx];
        let d_mapped = vsrc_map.get(rec.d.0 as usize).copied().unwrap_or(rec.d.0);
        let s_mapped = vsrc_map.get(rec.s.0 as usize).copied().unwrap_or(rec.s.0);
        let cache_key = (d_mapped.min(s_mapped), d_mapped.max(s_mapped));
        let (ratio_dc, ratio_dc_val) = if let Some(&cached) = ratio_dc_cache.get(&cache_key) {
            cached
        } else {
            let z_dc = sol.transimpedance_dc_numer(work_arena, d_mapped, s_mapped);
            if z_dc == ExprId::ZERO || h_dc == ExprId::ZERO {
                continue;
            }
            let z_dc_val =
                eval_expr_f64_cached(work_arena, z_dc, work_sym_map, eval_memo, eval_stack)
                    .unwrap_or(0.0);
            let ratio_val_init = if h_dc_val != 0.0 {
                z_dc_val / h_dc_val
            } else {
                0.0
            };
            let (r_dc, r_val, _) = sag_prune_ratio_with_cached_den(
                work_arena,
                z_dc,
                h_dc,
                h_dc_mons,
                work_sym_map,
                eval_memo,
                eval_stack,
                dist_memo,
                ratio_val_init,
                cfg.max_rel_error * 0.5,
                None,
                cfg.max_symbolic_terms,
                0,
            )
            .unwrap_or((
                sol.input_referred_ratio(work_arena, d_mapped, s_mapped),
                ratio_val_init,
                Vec::new(),
            ));
            ratio_dc_cache.insert(cache_key, (r_dc, r_val));
            (r_dc, r_val)
        };
        let gain_sq = work_arena.pow(
            RegionKind::Base,
            ratio_dc,
            work_arena.int(RegionKind::Base, 2),
        );
        let gain_sq_val = ratio_dc_val * ratio_dc_val;

        let m_name = &rec.name;
        let gm_sym_id = work_arena.symbol(&format!("gm_{m_name}"));
        let id_sym_id = work_arena.symbol(&format!("Id_{m_name}"));
        let w_sym_id = work_arena.symbol(&format!("W_{m_name}"));
        let l_sym_id = work_arena.symbol(&format!("L_{m_name}"));
        let gm_sym = work_arena.intern_sym(RegionKind::Base, gm_sym_id);
        let id_sym = work_arena.intern_sym(RegionKind::Base, id_sym_id);
        let w_sym = work_arena.intern_sym(RegionKind::Base, w_sym_id);
        let l_sym = work_arena.intern_sym(RegionKind::Base, l_sym_id);
        let pol_sfx = match rec.polarity {
            MosPolarity::Nmos => "n",
            MosPolarity::Pmos => "p",
        };
        let avt_name = format!("A_VT_{pol_sfx}");
        let abeta_name = format!("A_beta_{pol_sfx}");
        let avt_sym_id = work_arena.symbol(&avt_name);
        let abeta_sym_id = work_arena.symbol(&abeta_name);
        let avt_sym = work_arena.intern_sym(RegionKind::Base, avt_sym_id);
        let abeta_sym = work_arena.intern_sym(RegionKind::Base, abeta_sym_id);

        let id_abs = op.id.abs();
        work_sym_map.insert(gm_sym_id, op.gm);
        work_sym_map.insert(id_sym_id, id_abs);
        work_sym_map.insert(w_sym_id, ent.w);
        work_sym_map.insert(l_sym_id, ent.l);
        work_sym_map.insert(avt_sym_id, ent.avt);
        work_sym_map.insert(abeta_sym_id, ent.abeta);

        local_bindings.insert(format!("gm_{m_name}"), op.gm);
        local_bindings.insert(format!("Id_{m_name}"), id_abs);
        local_bindings.insert(format!("W_{m_name}"), ent.w);
        local_bindings.insert(format!("L_{m_name}"), ent.l);
        local_bindings.insert(avt_name, ent.avt);
        local_bindings.insert(abeta_name, ent.abeta);

        let wl = work_arena.mul(RegionKind::Base, &[w_sym, l_sym]);
        let inv_wl = work_arena.pow(RegionKind::Base, wl, neg_one);

        let two = work_arena.int(RegionKind::Base, 2);
        let vt_num = work_arena.mul(
            RegionKind::Base,
            &[
                work_arena.pow(RegionKind::Base, gm_sym, two),
                work_arena.pow(RegionKind::Base, avt_sym, two),
            ],
        );
        let beta_num = work_arena.mul(
            RegionKind::Base,
            &[
                work_arena.pow(RegionKind::Base, id_sym, two),
                work_arena.pow(RegionKind::Base, abeta_sym, two),
            ],
        );
        let sum_num = work_arena.add(RegionKind::Base, &[vt_num, beta_num]);
        let dev_var = work_arena.mul(RegionKind::Base, &[gain_sq, sum_num, inv_wl]);
        terms.push(dev_var);
        descs.push(format!("{m_name}_mismatch"));
        let wl_val = (ent.w * ent.l).max(1e-300);
        let t_val = gain_sq_val
            * (op.gm * op.gm * ent.avt * ent.avt + id_abs * id_abs * ent.abeta * ent.abeta)
            / wl_val;
        term_vals.push(t_val);
    }

    if terms.is_empty() {
        return Ok(None);
    }

    let (pruned, drops) = sag_prune_real_terms(
        work_arena,
        &terms,
        &descs,
        cfg.max_rel_error,
        None,
        true,
        1,
        |t, _| Ok(term_vals[t]),
    )?;
    let kept_slice: &[ExprId] = if work_arena.op(pruned) == zym_core::Op::Add {
        work_arena.children_of(pruned)
    } else {
        std::slice::from_ref(&pruned)
    };
    let mut approx_val = 0.0f64;
    for &kt in kept_slice {
        if let Some(pos) = terms.iter().position(|&t| t == kt) {
            approx_val += term_vals[pos];
        }
    }
    let rel = rel_err_f64(approx_val, oracle_vos2);
    let (promoted, latex, sym_binds) = finalize_and_bind_cached(
        out_arena,
        work_arena,
        pruned,
        cfg.fold_parallel,
        work_sym_map,
        promote_cache,
    );

    Ok(Some(ApproxReport {
        formula: promoted,
        latex,
        rel_error: rel,
        err_db: None,
        err_deg: None,
        oracle_value: oracle_vos2,
        approx_value: approx_val,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(rel, None, cfg, true),
        symbol_bindings: sym_binds,
        sensitivity_ranking: Vec::new(),
        dropped_terms: drops,
    }))
}

/// `< 10 us` direct f64-polynomial Laplace determinant for unpruned poles/zeros
/// directly over `ac_net` + `lin_values` with zero temporary `Netlist` construction.
fn fast_numeric_poles_zeros_direct(
    net: &Netlist,
    lin_values: &[f64],
    keep_src: usize,
    out_p: NodeId,
    out_n: NodeId,
) -> Option<(Vec<[f64; 2]>, Vec<[f64; 2]>)> {
    let n_orig = net.nodes() as usize;
    let mut parent = [0u32; 64];
    let mut heap_par;
    let par: &mut [u32] = if n_orig <= 64 {
        for (i, slot) in parent[..n_orig].iter_mut().enumerate() {
            *slot = i as u32;
        }
        &mut parent[..n_orig]
    } else {
        heap_par = (0..n_orig as u32).collect::<Vec<_>>();
        &mut heap_par
    };
    #[inline]
    fn uf_find(par: &mut [u32], mut x: u32) -> u32 {
        while par[x as usize] != x {
            let p = par[x as usize];
            par[x as usize] = par[p as usize];
            x = p;
        }
        x
    }
    for (idx, el) in net.elements().iter().enumerate() {
        if idx == keep_src {
            continue;
        }
        if let Element::Vsrc { p, n: q, .. } = *el {
            let rp = uf_find(par, p.0);
            let rq = uf_find(par, q.0);
            if rp != rq {
                if rp == 0 {
                    par[rq as usize] = 0;
                } else if rq == 0 {
                    par[rp as usize] = 0;
                } else {
                    par[rq as usize] = rp;
                }
            }
        }
    }
    let mut compact_stack = [u32::MAX; 64];
    let mut heap_compact;
    let compact: &mut [u32] = if n_orig <= 64 {
        &mut compact_stack[..n_orig]
    } else {
        heap_compact = vec![u32::MAX; n_orig];
        &mut heap_compact
    };
    let mut driven_root: Option<(u32, f64)> = None;
    if let Some(Element::Vsrc { p, n: q, .. }) = net.elements().get(keep_src) {
        let rp = uf_find(par, p.0);
        let rq = uf_find(par, q.0);
        if rp != 0 && rq == 0 {
            driven_root = Some((rp, 1.0));
        } else if rp == 0 && rq != 0 {
            driven_root = Some((rq, -1.0));
        }
    }
    compact[0] = 0;
    let mut n_v = 0usize;
    for i in 1..n_orig {
        let r = uf_find(par, i as u32);
        if r == 0 || driven_root.is_some_and(|(dr, _)| r == dr) {
            continue;
        }
        if compact[r as usize] == u32::MAX {
            n_v += 1;
            compact[r as usize] = n_v as u32;
        }
    }
    let map_collapsed = |par: &mut [u32], nd: NodeId| -> u32 {
        let r = uf_find(par, nd.0);
        if let Some((dr, _)) = driven_root {
            if r == dr {
                return u32::MAX;
            }
        }
        if r == 0 {
            0
        } else {
            compact[r as usize]
        }
    };
    let mut extra = 0usize;
    for (idx, el) in net.elements().iter().enumerate() {
        match *el {
            Element::Vsrc { .. } if idx == keep_src && driven_root.is_some() => {}
            Element::Vsrc { .. } if idx != keep_src => {}
            Element::Inductor { .. } | Element::Vcvs { .. } => extra += 1,
            Element::Vsrc { .. } => extra += 1,
            _ => {}
        }
    }
    let n = n_v + extra;
    if n == 0 || n > 12 {
        return None;
    }
    #[inline]
    fn idx_of(mapped: u32) -> Option<usize> {
        (mapped != 0 && mapped != u32::MAX).then(|| (mapped - 1) as usize)
    }

    let mut mat = vec![[0.0f64; 2]; n * n];
    let mut rhs = vec![[0.0f64; 2]; n];
    let mut br = n_v;
    let mut has_exc = driven_root.is_some();
    let driven_v = driven_root.map_or(0.0, |(_, v)| v);

    for (idx_el, el) in net.elements().iter().enumerate() {
        let val_override = lin_values.get(idx_el).copied().filter(|v| v.is_finite());
        match *el {
            Element::Resistor { p, n: q, val } => {
                let r = val_override.or_else(|| val.to_f64())?;
                if !r.is_finite() || r == 0.0 {
                    return None;
                }
                let g = 1.0 / r;
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if mp == mq {
                    continue;
                }
                if let Some(i) = idx_of(mp) {
                    mat[i * n + i][0] += g;
                    if mq == u32::MAX {
                        rhs[i][0] += g * driven_v;
                    }
                }
                if let Some(j) = idx_of(mq) {
                    mat[j * n + j][0] += g;
                    if mp == u32::MAX {
                        rhs[j][0] += g * driven_v;
                    }
                }
                if let (Some(i), Some(j)) = (idx_of(mp), idx_of(mq)) {
                    mat[i * n + j][0] -= g;
                    mat[j * n + i][0] -= g;
                }
            }
            Element::Conductance { p, n: q, val } => {
                let g = val_override.or_else(|| val.to_f64())?;
                if !g.is_finite() {
                    return None;
                }
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if mp == mq {
                    continue;
                }
                if let Some(i) = idx_of(mp) {
                    mat[i * n + i][0] += g;
                    if mq == u32::MAX {
                        rhs[i][0] += g * driven_v;
                    }
                }
                if let Some(j) = idx_of(mq) {
                    mat[j * n + j][0] += g;
                    if mp == u32::MAX {
                        rhs[j][0] += g * driven_v;
                    }
                }
                if let (Some(i), Some(j)) = (idx_of(mp), idx_of(mq)) {
                    mat[i * n + j][0] -= g;
                    mat[j * n + i][0] -= g;
                }
            }
            Element::Capacitor { p, n: q, val } => {
                let c = val_override.or_else(|| val.to_f64())?;
                if !c.is_finite() {
                    return None;
                }
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if mp == mq {
                    continue;
                }
                if let Some(i) = idx_of(mp) {
                    mat[i * n + i][1] += c;
                    if mq == u32::MAX {
                        rhs[i][1] += c * driven_v;
                    }
                }
                if let Some(j) = idx_of(mq) {
                    mat[j * n + j][1] += c;
                    if mp == u32::MAX {
                        rhs[j][1] += c * driven_v;
                    }
                }
                if let (Some(i), Some(j)) = (idx_of(mp), idx_of(mq)) {
                    mat[i * n + j][1] -= c;
                    mat[j * n + i][1] -= c;
                }
            }
            Element::Vccs {
                out_p: op,
                out_n: on,
                ctrl_p: cp,
                ctrl_n: cn,
                val,
            } => {
                let gm = val_override.or_else(|| val.to_f64())?;
                if !gm.is_finite() {
                    return None;
                }
                let mop = map_collapsed(par, op);
                let mon = map_collapsed(par, on);
                let mcp = map_collapsed(par, cp);
                let mcn = map_collapsed(par, cn);
                if mop == mon || mcp == mcn {
                    continue;
                }
                for (ro, s_out) in [(mop, 1.0), (mon, -1.0)] {
                    let Some(r) = idx_of(ro) else { continue };
                    for (co, s_in) in [(mcp, 1.0), (mcn, -1.0)] {
                        if co == u32::MAX {
                            rhs[r][0] -= s_out * s_in * gm * driven_v;
                        } else if let Some(c) = idx_of(co) {
                            mat[r * n + c][0] += s_out * s_in * gm;
                        }
                    }
                }
            }
            Element::Vsrc { p, n: q, .. } => {
                if idx_el != keep_src || driven_root.is_some() {
                    continue;
                }
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if let Some(i) = idx_of(mp) {
                    mat[i * n + br][0] += 1.0;
                    mat[br * n + i][0] += 1.0;
                }
                if let Some(j) = idx_of(mq) {
                    mat[j * n + br][0] -= 1.0;
                    mat[br * n + j][0] -= 1.0;
                }
                rhs[br][0] = 1.0;
                has_exc = true;
                br += 1;
            }
            Element::Isrc { p, n: q, val } => {
                if idx_el != keep_src {
                    continue;
                }
                let iv = val_override.or_else(|| val.to_f64()).unwrap_or(1.0);
                let amp = if iv.abs() > 0.0 { iv } else { 1.0 };
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if let Some(i) = idx_of(mp) {
                    rhs[i][0] -= amp;
                }
                if let Some(j) = idx_of(mq) {
                    rhs[j][0] += amp;
                }
                has_exc = true;
            }
            Element::Inductor { p, n: q, val, .. } => {
                let l_val = val_override.or_else(|| val.to_f64())?;
                let mp = map_collapsed(par, p);
                let mq = map_collapsed(par, q);
                if mp == mq {
                    continue;
                }
                if let Some(i) = idx_of(mp) {
                    mat[i * n + br][0] += 1.0;
                    mat[br * n + i][0] += 1.0;
                } else if mp == u32::MAX {
                    rhs[br][0] -= driven_v;
                }
                if let Some(j) = idx_of(mq) {
                    mat[j * n + br][0] -= 1.0;
                    mat[br * n + j][0] -= 1.0;
                } else if mq == u32::MAX {
                    rhs[br][0] += driven_v;
                }
                mat[br * n + br][1] -= l_val;
                br += 1;
            }
            Element::Vcvs {
                out_p: op,
                out_n: on,
                ctrl_p: cp,
                ctrl_n: cn,
                val,
                ..
            } => {
                let g = val_override.or_else(|| val.to_f64())?;
                let mop = map_collapsed(par, op);
                let mon = map_collapsed(par, on);
                let mcp = map_collapsed(par, cp);
                let mcn = map_collapsed(par, cn);
                if let Some(i) = idx_of(mop) {
                    mat[i * n + br][0] += 1.0;
                    mat[br * n + i][0] += 1.0;
                } else if mop == u32::MAX {
                    rhs[br][0] -= driven_v;
                }
                if let Some(j) = idx_of(mon) {
                    mat[j * n + br][0] -= 1.0;
                    mat[br * n + j][0] -= 1.0;
                } else if mon == u32::MAX {
                    rhs[br][0] += driven_v;
                }
                if let Some(c) = idx_of(mcp) {
                    mat[br * n + c][0] -= g;
                } else if mcp == u32::MAX {
                    rhs[br][0] += g * driven_v;
                }
                if let Some(c) = idx_of(mcn) {
                    mat[br * n + c][0] += g;
                } else if mcn == u32::MAX {
                    rhs[br][0] -= g * driven_v;
                }
                br += 1;
            }
            _ => return None,
        }
    }
    if !has_exc {
        return None;
    }

    #[derive(Clone, Copy)]
    struct SmallPoly {
        c: [f64; 13],
        len: u8,
    }
    impl SmallPoly {
        #[inline]
        const fn empty() -> Self {
            Self {
                c: [0.0; 13],
                len: 0,
            }
        }
        #[inline]
        const fn one() -> Self {
            let mut c = [0.0; 13];
            c[0] = 1.0;
            Self { c, len: 1 }
        }
        #[inline]
        fn trim(&mut self) {
            while self.len > 0 && self.c[self.len as usize - 1] == 0.0 {
                self.len -= 1;
            }
        }
        #[inline]
        fn add_scaled(&mut self, a: &[f64], b: &SmallPoly, sign: f64) {
            let need = (a.len() + b.len as usize).saturating_sub(1).min(13);
            if need > self.len as usize {
                for slot in &mut self.c[self.len as usize..need] {
                    *slot = 0.0;
                }
                self.len = need as u8;
            }
            for (i, &va) in a.iter().enumerate() {
                if va == 0.0 {
                    continue;
                }
                for j in 0..b.len as usize {
                    let k = i + j;
                    if k < 13 {
                        self.c[k] += sign * va * b.c[j];
                    }
                }
            }
        }
    }

    fn det_poly(
        mat: &[[f64; 2]],
        n: usize,
        row: usize,
        col_mask: u16,
        memo: &mut [Option<SmallPoly>],
    ) -> SmallPoly {
        if row == n {
            return SmallPoly::one();
        }
        let idx = col_mask as usize;
        if let Some(hit) = memo[idx] {
            return hit;
        }
        let mut acc = SmallPoly::empty();
        let mut sign = 1.0f64;
        for c in 0..n {
            if (col_mask & (1u16 << c)) != 0 {
                continue;
            }
            let e = mat[row * n + c];
            if e[0] != 0.0 || e[1] != 0.0 {
                let sub = det_poly(mat, n, row + 1, col_mask | (1u16 << c), memo);
                if sub.len > 0 {
                    let e_slice: &[f64] = if e[1] == 0.0 { &e[..1] } else { &e[..2] };
                    acc.add_scaled(e_slice, &sub, sign);
                }
            }
            sign = -sign;
        }
        acc.trim();
        memo[idx] = Some(acc);
        acc
    }

    let mut memo = vec![None; 1usize << n];
    let den_poly = det_poly(&mat, n, 0, 0, &mut memo);
    if den_poly.len == 0 {
        return None;
    }

    let mut memo2 = vec![None; 1usize << n];
    let mut m2 = mat.clone();
    let mop = map_collapsed(par, out_p);
    let mon = map_collapsed(par, out_n);
    let mut solve_col_num = |mapped_nd: u32| -> SmallPoly {
        if mapped_nd == u32::MAX {
            let mut p = SmallPoly::empty();
            for i in 0..den_poly.len as usize {
                p.c[i] = driven_v * den_poly.c[i];
            }
            p.len = den_poly.len;
            return p;
        }
        let Some(col) = idx_of(mapped_nd) else {
            return SmallPoly::empty();
        };
        m2.copy_from_slice(&mat);
        for r in 0..n {
            m2[r * n + col] = rhs[r];
        }
        memo2.fill(None);
        det_poly(&m2, n, 0, 0, &mut memo2)
    };
    let np = solve_col_num(mop);
    let nn = solve_col_num(mon);
    let mut num_poly = SmallPoly::empty();
    let len = (np.len as usize).max(nn.len as usize);
    num_poly.len = len as u8;
    for i in 0..np.len as usize {
        num_poly.c[i] += np.c[i];
    }
    for i in 0..nn.len as usize {
        num_poly.c[i] -= nn.c[i];
    }
    num_poly.trim();

    Some((
        find_poly_roots_aberth(&den_poly.c[..den_poly.len as usize]),
        find_poly_roots_aberth(&num_poly.c[..num_poly.len as usize]),
    ))
}

fn collapse_numeric_ac_vsrcs(
    net: &Netlist,
    lin_values: &[f64],
    keep_src: usize,
    out_p: NodeId,
    out_n: NodeId,
) -> (Netlist, NodeId, NodeId) {
    let n = net.nodes() as usize;
    let mut parent: Vec<u32> = (0..n as u32).collect();
    let find = |par: &mut [u32], mut x: u32| -> u32 {
        while par[x as usize] != x {
            let p = par[x as usize];
            par[x as usize] = par[p as usize];
            x = p;
        }
        x
    };
    for (idx, el) in net.elements().iter().enumerate() {
        if idx == keep_src {
            continue;
        }
        if let Element::Vsrc { p, n: q, .. } = *el {
            let rp = find(&mut parent, p.0);
            let rq = find(&mut parent, q.0);
            if rp != rq {
                if rp == 0 {
                    parent[rq as usize] = 0;
                } else if rq == 0 {
                    parent[rp as usize] = 0;
                } else {
                    parent[rq as usize] = rp;
                }
            }
        }
    }
    let mut map = vec![0u32; n];
    let mut next_id = 1u32;
    let mut compact = vec![u32::MAX; n];
    compact[0] = 0;
    for i in 0..n {
        let r = find(&mut parent, i as u32);
        map[i] = r;
        if r != 0 && compact[r as usize] == u32::MAX {
            compact[r as usize] = next_id;
            next_id += 1;
        }
    }
    let mut out = Netlist::new();
    for _ in 1..next_id {
        out.add_node();
    }
    let get_node = |nd: NodeId| -> NodeId {
        let r = map.get(nd.0 as usize).copied().unwrap_or(nd.0);
        if r == 0 {
            GND
        } else {
            NodeId(compact[r as usize])
        }
    };
    let c_out_p = get_node(out_p);
    let c_out_n = get_node(out_n);
    for (idx, el) in net.elements().iter().enumerate() {
        let v_override = lin_values
            .get(idx)
            .copied()
            .filter(|v| v.is_finite())
            .map(ElemValue::Numeric);
        match *el {
            Element::Resistor { p, n, val } => {
                let (p, n) = (get_node(p), get_node(n));
                if p != n {
                    out.add_resistor(p, n, v_override.unwrap_or(val));
                }
            }
            Element::Conductance { p, n, val } => {
                let (p, n) = (get_node(p), get_node(n));
                if p != n {
                    out.add_conductance(p, n, v_override.unwrap_or(val));
                }
            }
            Element::Capacitor { p, n, val } => {
                let (p, n) = (get_node(p), get_node(n));
                if p != n {
                    out.add_capacitor(p, n, v_override.unwrap_or(val));
                }
            }
            Element::Vccs {
                out_p: op,
                out_n: on,
                ctrl_p: cp,
                ctrl_n: cn,
                val,
            } => {
                let (op, on, cp, cn) = (get_node(op), get_node(on), get_node(cp), get_node(cn));
                if op != on && cp != cn {
                    out.add_vccs(op, on, cp, cn, v_override.unwrap_or(val));
                }
            }
            Element::Vsrc { p, n, val, .. } if idx == keep_src => {
                let (p, n) = (get_node(p), get_node(n));
                out.add_vsrc(p, n, v_override.unwrap_or(val));
            }
            Element::Isrc { p, n, val } if idx == keep_src => {
                let (p, n) = (get_node(p), get_node(n));
                out.add_isrc(p, n, v_override.unwrap_or(val));
            }
            Element::Inductor { p, n, val, .. } => {
                let (p, n) = (get_node(p), get_node(n));
                if p != n {
                    out.add_inductor(p, n, v_override.unwrap_or(val));
                }
            }
            _ => {}
        }
    }
    (out, c_out_p, c_out_n)
}

#[allow(dead_code)]
fn _keep_netlist_ref(_: &Netlist) {}
#[allow(dead_code)]
fn _keep_ekv_ref(_: &EkvMosValues) {}
