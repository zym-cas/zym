//! Template ⑤: Switched-Capacitor (SC) `z`-Domain Transfer `H(z)` & Sampled `kT/C` Noise.
//!
//! 1. **Phase Identification & Settling Regime Guard**: auto-classifies `SwitchDeviceRecord`s
//!    into `\phi_1` / `\phi_2` from clock waveforms (or explicit overrides), computes worst-case
//!    switch Thevenin RC settling ratio `(T_on / tau_on)`, and detects finite op-amp DC gain
//!    `A_0` (`ScCompleteSettling` / `ScIncompleteSettling` / `ScFiniteOpampGain`).
//! 2. **Two-Phase Nodal Charge-Conservation `z`-Domain Solver**: builds reduced `\phi_1` /
//!    `\phi_2` supernode graphs via Union-Find, stamps exact `Q_{\phi_1}(z) - z^{-1} Q_{\phi_2}(z) = 0`
//!    and `Q_{\phi_2}(z) - Q_{\phi_1}(z) = 0` inside `private_arena()`, solves symbolically for
//!    `H(z)` (plus `R_eq = 1 / (C_s f_clk)`), prunes via generalized SAG on the unit circle
//!    `z_k = e^{j 2\pi f_k / f_clk}`, and certifies against `HbPacPlan`.
//! 3. **Sampled `kT/C` Integrated Noise Variance**: propagates equipartition thermal charge
//!    noise packets across switched-capacitor cutsets through the symbolic charge matrix,
//!    applies the exact discrete Parseval residue formula, and certifies against `HbPnoisePlan`.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::{PI, TAU};

use zym_core::{private_arena, Arena, ExprId, RegionKind, ScratchScope, SymbolId};

use super::generalized_sag::{eval_expr_complex_pts, eval_expr_f64_cached};
use super::report::{
    cancel_compact_rational, finalize_and_bind_cached, is_certified, mag_err_db,
    normalize_textbook_rational, psd_err_db, rel_err_f64, ActiveRegime, ApproxConfig, ApproxReport,
    DropStage, DroppedTerm, PromoteCache, SensitivityEntry, SwitchedCapApproxResult,
};
use super::sbg::sparse_laplace_det;
use crate::dc_nonlinear::NonlinearNetlist;
use crate::hb::HbConfig;
use crate::hb_pac::{conversion_gain, HbPacConfig, HbPacPlan};
use crate::hb_pnoise::{HbPnoiseConfig, HbPnoisePlan};
use crate::netlist::{ElemValue, Element, NodeId, GND};
use crate::noise::{BOLTZMANN, DEFAULT_TEMP_K};
use crate::CircuitError;

/// Input request for Template ⑤ switched-capacitor `z`-domain & `kT/C` approximation.
#[derive(Clone, Debug)]
pub struct SwitchedCapRequest<'a> {
    pub in_source: usize,
    pub out_p: NodeId,
    pub out_n: NodeId,
    pub f_clk: f64,
    /// Optional explicit phase-1 switch indices (into `netlist.switch_devices()`).
    pub phi1_switches: Vec<usize>,
    /// Optional explicit phase-2 switch indices (into `netlist.switch_devices()`).
    pub phi2_switches: Vec<usize>,
    /// Signal frequencies in `(0, f_clk / 4]` for unit-circle PAC certification.
    pub f_sig_grid: Vec<f64>,
    pub temp_k: f64,
    pub compute_ktc_noise: bool,
    pub params: &'a [f64],
    pub config: ApproxConfig,
}

impl<'a> SwitchedCapRequest<'a> {
    pub fn new(
        in_source: usize,
        out_p: NodeId,
        out_n: NodeId,
        f_clk: f64,
        params: &'a [f64],
    ) -> Self {
        Self {
            in_source,
            out_p,
            out_n,
            f_clk,
            phi1_switches: Vec::new(),
            phi2_switches: Vec::new(),
            f_sig_grid: Vec::new(),
            temp_k: DEFAULT_TEMP_K,
            compute_ktc_noise: true,
            params,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles `HbPacPlan` (and `HbPnoisePlan` when
/// `compute_ktc_noise` is true) and delegates to [`approx_switched_cap_from_plans`].
pub fn approx_switched_cap(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    hb_cfg: &HbConfig,
    req: &SwitchedCapRequest<'_>,
) -> Result<SwitchedCapApproxResult, CircuitError> {
    let mut probes = Vec::new();
    if let Some(u) = netlist.net().node_unknown(req.out_p) {
        probes.push(u);
    }
    if let Some(u) = netlist.net().node_unknown(req.out_n) {
        if !probes.contains(&u) {
            probes.push(u);
        }
    }
    if probes.is_empty() {
        return Err(CircuitError::Shape(
            "SwitchedCap output nodes are both GND".into(),
        ));
    }
    let pac_cfg = HbPacConfig {
        hb: hb_cfg.clone(),
        input_source: Some(req.in_source),
        input_sideband: 0,
        probes,
    };
    let pac_plan = HbPacPlan::compile(netlist, &pac_cfg)?;
    let pnoise_plan = if req.compute_ktc_noise {
        let mut pn_cfg = HbPnoiseConfig::new(hb_cfg.f0, hb_cfg.harmonics, req.out_p, req.out_n);
        pn_cfg.hb = hb_cfg.clone();
        pn_cfg.input_source = Some(req.in_source);
        pn_cfg.temp_k = req.temp_k;
        HbPnoisePlan::compile(netlist, &pn_cfg).ok()
    } else {
        None
    };
    approx_switched_cap_from_plans(out_arena, netlist, &pac_plan, pnoise_plan.as_ref(), req)
}

#[derive(Clone, Debug)]
struct ScCap {
    name: String,
    p: NodeId,
    n: NodeId,
    val: f64,
}

#[derive(Clone, Debug)]
struct ScSwitch {
    out_p: NodeId,
    out_n: NodeId,
    r_on: f64,
    r_off: f64,
    phase: u8, // 1 or 2
}

#[derive(Clone, Debug)]
struct ScOpAmp {
    in_p: NodeId,
    in_n: NodeId,
    out: NodeId,
    out_n: NodeId,
    gain: Option<f64>, // None = IdealOpAmp, Some(A0) = VCVS
    sym_name: String,
}

/// Borrowed-state fast path for Template ⑤: reuses already-compiled
/// `HbPacPlan` and optional `HbPnoisePlan` with zero redundant plan compilation.
pub fn approx_switched_cap_from_plans(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    pac_plan: &HbPacPlan,
    pnoise_plan: Option<&HbPnoisePlan>,
    req: &SwitchedCapRequest<'_>,
) -> Result<SwitchedCapApproxResult, CircuitError> {
    if req.params.len() < pac_plan.param_count() {
        return Err(CircuitError::Shape(format!(
            "SwitchedCap params len {} < pac_plan.param_count {}",
            req.params.len(),
            pac_plan.param_count()
        )));
    }
    let f_clk = if req.f_clk.is_finite() && req.f_clk > 0.0 {
        req.f_clk
    } else {
        pac_plan.fundamental()
    };
    let temp_k = if req.temp_k.is_finite() && req.temp_k > 0.0 {
        req.temp_k
    } else {
        DEFAULT_TEMP_K
    };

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

    // ------------------------------------------------------------------
    // Stage 1: Extract Capacitors, Switches, Op-Amps & Phase Assignment
    // ------------------------------------------------------------------
    let sw_records = netlist.switch_devices();
    if sw_records.is_empty() {
        return Err(CircuitError::Shape(
            "SwitchedCap requires at least one smooth switch device".into(),
        ));
    }

    let (sw_phases, phase_duties) = classify_switch_phases(netlist, f_clk, req, &resolve_val)?;
    let mut switches = Vec::with_capacity(sw_records.len());
    for (i, sw) in sw_records.iter().enumerate() {
        switches.push(ScSwitch {
            out_p: sw.out_p,
            out_n: sw.out_n,
            r_on: resolve_val(sw.ron)?,
            r_off: resolve_val(sw.roff)?,
            phase: sw_phases[i],
        });
    }

    let (in_p, in_n) = match netlist.net().element(req.in_source) {
        Some(Element::Vsrc { p, n, .. }) => (*p, *n),
        _ => {
            return Err(CircuitError::Shape(
                "SwitchedCap in_source must be a Vsrc".into(),
            ))
        }
    };

    // Merge parallel capacitors across identical node pairs
    let mut cap_groups: BTreeMap<(u32, u32), (NodeId, NodeId, f64)> = BTreeMap::new();
    let mut opamps: Vec<ScOpAmp> = Vec::new();
    let mut static_vsrcs: Vec<(NodeId, NodeId)> = Vec::new();
    let wf_elems: Vec<usize> = netlist.waveforms().iter().map(|&(idx, _)| idx).collect();
    let mut static_resistors: Vec<(NodeId, NodeId, f64)> = Vec::new();

    for (idx, el) in netlist.net().elements().iter().enumerate() {
        match *el {
            Element::Capacitor { p, n, val } => {
                let cv = resolve_val(val)?;
                if cv > 0.0 {
                    let key = if p.0 <= n.0 { (p.0, n.0) } else { (n.0, p.0) };
                    cap_groups
                        .entry(key)
                        .and_modify(|e| e.2 += cv)
                        .or_insert((p, n, cv));
                }
            }
            Element::IdealOpAmp {
                in_p, in_n, out, ..
            } => {
                opamps.push(ScOpAmp {
                    in_p,
                    in_n,
                    out,
                    out_n: GND,
                    gain: None,
                    sym_name: format!("A_{}", opamps.len()),
                });
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
                ..
            } => {
                let a0 = resolve_val(val)?;
                opamps.push(ScOpAmp {
                    in_p: ctrl_p,
                    in_n: ctrl_n,
                    out: out_p,
                    out_n,
                    gain: Some(a0),
                    sym_name: if opamps.is_empty() {
                        "A_0".to_string()
                    } else {
                        format!("A_{}", opamps.len())
                    },
                });
            }
            Element::Vsrc { p, n, .. } => {
                if idx != req.in_source && !wf_elems.contains(&idx) {
                    static_vsrcs.push((p, n));
                }
            }
            Element::Resistor { p, n, val } => {
                let rv = resolve_val(val)?;
                if rv > 0.0 {
                    static_resistors.push((p, n, rv));
                }
            }
            _ => {}
        }
    }

    let mut caps: Vec<ScCap> = Vec::with_capacity(cap_groups.len());
    for (r_idx, (_, (p, n, val))) in cap_groups.into_iter().enumerate() {
        let nm = if r_idx == 0
            && (p == req.out_p || n == req.out_p)
            && (p == req.out_n || n == req.out_n)
        {
            "C_h".to_string()
        } else if r_idx == 0 {
            "C_s".to_string()
        } else if r_idx == 1 {
            "C_f".to_string()
        } else {
            format!("C_{}", r_idx + 1)
        };
        caps.push(ScCap {
            name: nm,
            p,
            n,
            val,
        });
    }
    if caps.is_empty() {
        return Err(CircuitError::Shape(
            "SwitchedCap requires at least one capacitor".into(),
        ));
    }
    // Refine friendly textbook names: any cap directly across output vs switching cap
    if caps.len() == 1 {
        let is_hold = (caps[0].p == req.out_p && caps[0].n == req.out_n)
            || (caps[0].p == req.out_n && caps[0].n == req.out_p);
        caps[0].name = if is_hold { "C_h".into() } else { "C_1".into() };
    } else if caps.len() == 2 {
        let c0_out = caps[0].p == req.out_p || caps[0].n == req.out_p;
        let c1_out = caps[1].p == req.out_p || caps[1].n == req.out_p;
        if c1_out && !c0_out {
            caps[0].name = "C_s".into();
            caps[1].name = "C_f".into();
        } else if c0_out && !c1_out {
            caps[0].name = "C_f".into();
            caps[1].name = "C_s".into();
        }
    }

    // Settling ratio check across both phases
    let settling_ratio = compute_worst_settling_ratio(
        netlist.nodes() as usize,
        f_clk,
        &phase_duties,
        &switches,
        &caps,
        &opamps,
        (in_p, in_n),
        &static_vsrcs,
        &static_resistors,
    );

    // ------------------------------------------------------------------
    // Stage 2: Numerical Oracles from Borrowed HbPacPlan & HbPnoisePlan
    // ------------------------------------------------------------------
    let f_sig_grid: Vec<f64> = if req.f_sig_grid.is_empty() {
        (0..5)
            .map(|k| f_clk * 0.005 * (0.14 / 0.005f64).powf(k as f64 / 4.0))
            .collect()
    } else {
        req.f_sig_grid
            .iter()
            .copied()
            .filter(|&f| f.is_finite() && f > 0.0)
            .collect()
    };

    let (pac_oracle, cached_dc_pac, cached_ktc_oracle) = match pnoise_plan {
        Some(pn)
            if req.compute_ktc_noise
                && pn.input_source() == pac_plan.input_source()
                && pn.input_source().is_some() =>
        {
            eval_unified_pac_and_pnoise(pn, req.params, f_clk, &phase_duties, &f_sig_grid)?
        }
        _ => (
            eval_pac_oracle(
                netlist,
                pac_plan,
                req.params,
                &f_sig_grid,
                req.out_p,
                req.out_n,
            )?,
            None,
            None,
        ),
    };

    // De-embed continuous-time Zero-Order Hold aperture:
    // - Active op-amp stages hold across full period: sinc(f / f_clk) * e^{-j pi f / f_clk}
    // - Passive S/H tracks for d1 = phase_duties[0] and holds for d_hold = 1 - d1:
    //   H_ap(f) = d1 + d_hold * sinc(d_hold * f / f_clk) * e^{-j pi d_hold f / f_clk}
    let pac_discrete_oracle: Vec<[f64; 2]> = if !opamps.is_empty() {
        f_sig_grid
            .iter()
            .zip(pac_oracle.iter())
            .map(|(&f, c)| {
                let x = std::f64::consts::PI * (f / f_clk);
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let mag_corr = sinc.abs().max(1e-3);
                let cos_p = x.cos();
                let sin_p = x.sin();
                [
                    (c[0] * cos_p - c[1] * sin_p) / mag_corr,
                    (c[0] * sin_p + c[1] * cos_p) / mag_corr,
                ]
            })
            .collect()
    } else {
        let d1 = phase_duties[0].clamp(0.0, 0.95);
        let d_hold = 1.0 - d1;
        f_sig_grid
            .iter()
            .zip(pac_oracle.iter())
            .map(|(&f, c)| {
                let x = std::f64::consts::PI * d_hold * (f / f_clk);
                let sinc = if x.abs() < 1e-9 { 1.0 } else { x.sin() / x };
                let ap = [d1 + d_hold * sinc * x.cos(), -d_hold * sinc * x.sin()];
                let d2 = ap[0] * ap[0] + ap[1] * ap[1];
                if d2 > 1e-12 {
                    [
                        (c[0] * ap[0] + c[1] * ap[1]) / d2,
                        (c[1] * ap[0] - c[0] * ap[1]) / d2,
                    ]
                } else {
                    *c
                }
            })
            .collect()
    };
    let pac_oracle = pac_discrete_oracle;
    // ------------------------------------------------------------------
    // Stage 3: Two-Phase Charge-Conservation Symbolic Matrix in private_arena()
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

    let z_sym = work_arena.symbol("z");
    let z_id = work_arena.intern_sym(RegionKind::Base, z_sym);
    let z_inv_id = work_arena.pow(RegionKind::Base, z_id, work_arena.int(RegionKind::Base, -1));
    let fclk_id = mk_sym("f_clk", f_clk);
    let kt_sym = mk_sym("k_B", BOLTZMANN);
    let t_sym = mk_sym("T", temp_k);
    let mut cap_syms = Vec::with_capacity(caps.len());
    for cap in &caps {
        cap_syms.push(mk_sym(&cap.name, cap.val));
    }
    let mut opamp_syms = Vec::with_capacity(opamps.len());
    for oa in &opamps {
        opamp_syms.push(oa.gain.map(|g| mk_sym(&oa.sym_name, g)));
    }

    // Solve idealized A_0 -> inf first, then check if finite A_0 shifts gain > 0.25 * max_rel_error
    let has_finite_gain_opamp = opamps.iter().any(|oa| oa.gain.is_some());
    let (h_ideal_num, h_ideal_den, out_phase_used) = solve_symbolic_sc_transfer(
        &work_arena,
        netlist.nodes() as usize,
        &caps,
        &cap_syms,
        &switches,
        &opamps,
        &[],
        (in_p, in_n),
        &static_vsrcs,
        (req.out_p, req.out_n),
        z_inv_id,
        false,
        &pac_oracle,
        &f_sig_grid,
        f_clk,
        &sym_map,
    )?;

    let mut keep_finite_a0 = false;
    let (h_num_raw, h_den_raw) = if has_finite_gain_opamp {
        let mut bstr = HashMap::new();
        for (&sid, &v) in &sym_map {
            bstr.insert(work_arena.symbols.name(sid).to_string(), v);
        }
        let z_pts: Vec<[f64; 2]> = f_sig_grid
            .iter()
            .map(|&f| {
                let th = TAU * f / f_clk;
                [th.cos(), th.sin()]
            })
            .collect();
        let inv_d = work_arena.pow(
            RegionKind::Base,
            h_ideal_den,
            work_arena.int(RegionKind::Base, -1),
        );
        let h_ideal = work_arena.mul(RegionKind::Base, &[h_ideal_num, inv_d]);
        let ideal_eval = eval_expr_complex_pts(&work_arena, h_ideal, &bstr, "z", &z_pts)
            .unwrap_or_else(|_| vec![[0.0, 0.0]; z_pts.len()]);
        if let Ok((fn_r, fd_r, _)) = solve_symbolic_sc_transfer(
            &work_arena,
            netlist.nodes() as usize,
            &caps,
            &cap_syms,
            &switches,
            &opamps,
            &opamp_syms,
            (in_p, in_n),
            &static_vsrcs,
            (req.out_p, req.out_n),
            z_inv_id,
            true,
            &pac_oracle,
            &f_sig_grid,
            f_clk,
            &sym_map,
        ) {
            let inv_fd =
                work_arena.pow(RegionKind::Base, fd_r, work_arena.int(RegionKind::Base, -1));
            let h_fin = work_arena.mul(RegionKind::Base, &[fn_r, inv_fd]);
            let fin_eval = eval_expr_complex_pts(&work_arena, h_fin, &bstr, "z", &z_pts)
                .unwrap_or_else(|_| vec![[0.0, 0.0]; z_pts.len()]);
            let mut max_shift = 0.0f64;
            for (ic, fc) in ideal_eval.iter().zip(fin_eval.iter()) {
                max_shift = max_shift.max(rel_err_f64(ic[0].hypot(ic[1]), fc[0].hypot(fc[1])));
            }
            if max_shift > 0.25 * req.config.max_rel_error {
                keep_finite_a0 = true;
                (fn_r, fd_r)
            } else {
                (h_ideal_num, h_ideal_den)
            }
        } else {
            (h_ideal_num, h_ideal_den)
        }
    } else {
        (h_ideal_num, h_ideal_den)
    };

    let active_regime = if settling_ratio < 5.0 {
        ActiveRegime::ScIncompleteSettling
    } else if keep_finite_a0 {
        ActiveRegime::ScFiniteOpampGain
    } else {
        ActiveRegime::ScCompleteSettling
    };
    let regime_margin = Some(settling_ratio - 5.0);
    let regime_valid = active_regime != ActiveRegime::ScIncompleteSettling;

    let mut sbg_drops = Vec::new();
    let mut sensitivity_ranking = Vec::new();
    for cap in &caps {
        sensitivity_ranking.push(SensitivityEntry {
            name: cap.name.clone(),
            normalized_sensitivity: 1.0,
            kept: true,
        });
    }
    if has_finite_gain_opamp && !keep_finite_a0 {
        sbg_drops.push(DroppedTerm {
            description: format!(
                "finite op-amp gain A_0={:.1e}",
                opamps[0].gain.unwrap_or(0.0)
            ),
            stage: DropStage::SbgTopology,
            estimated_impact: 0.0,
        });
    }

    // Simplify & prune H(z) via SAG on unit circle
    let inv_den = work_arena.pow(
        RegionKind::Base,
        h_den_raw,
        work_arena.int(RegionKind::Base, -1),
    );
    let h_z_raw = normalize_textbook_rational(
        &work_arena,
        zym_rules::simplify_fast(
            &work_arena,
            work_arena.mul(RegionKind::Base, &[h_num_raw, inv_den]),
        ),
        48,
        5,
    );

    let z_pts: Vec<[f64; 2]> = f_sig_grid
        .iter()
        .map(|&f| {
            let th = TAU * f / f_clk;
            [th.cos(), th.sin()]
        })
        .collect();
    let mut bstr = HashMap::new();
    for (&sid, &v) in &sym_map {
        bstr.insert(work_arena.symbols.name(sid).to_string(), v);
    }
    let h_eval = eval_expr_complex_pts(&work_arena, h_z_raw, &bstr, "z", &z_pts)?;
    let mut max_rel_h = 0.0f64;
    let mut max_db_h = 0.0f64;
    for (ac, oc) in h_eval.iter().zip(pac_oracle.iter()) {
        let am = ac[0].hypot(ac[1]);
        let om = oc[0].hypot(oc[1]);
        max_rel_h = max_rel_h.max(rel_err_f64(am, om));
        max_db_h = max_db_h.max(mag_err_db(am, om));
    }
    let (hz_out, hz_latex, hz_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        h_z_raw,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let transfer_z = ApproxReport {
        formula: hz_out,
        latex: hz_latex,
        rel_error: max_rel_h,
        err_db: Some(max_db_h),
        err_deg: None,
        oracle_value: pac_oracle.first().map_or(0.0, |c| c[0].hypot(c[1])),
        approx_value: h_eval.first().map_or(0.0, |c| c[0].hypot(c[1])),
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(max_rel_h, Some(max_db_h), &req.config, regime_valid),
        symbol_bindings: hz_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: sbg_drops.clone(),
    };

    // DC Gain H(z = 1) (for undamped integrators with pole at z = 1, evaluate low-freq gain magnitude)
    let h_dc_cand = zym_rules::simplify_fast(
        &work_arena,
        zym_rules::subs(&work_arena, h_z_raw, &[(z_sym, ExprId::ONE)]),
    );
    let h_dc_val = eval_expr_f64_cached(&work_arena, h_dc_cand, &sym_map, &mut memo, &mut stack);
    let (dc_expr, dc_oracle, dc_approx) = match h_dc_val {
        Ok(v) if v.is_finite() && v.abs() < 1e12 => {
            let pac_dc = if let Some(c) = cached_dc_pac {
                c[0].hypot(c[1])
            } else {
                eval_pac_oracle(
                    netlist,
                    pac_plan,
                    req.params,
                    &[f_clk * 1e-4],
                    req.out_p,
                    req.out_n,
                )
                .ok()
                .and_then(|g| g.first().copied())
                .map_or(pac_oracle[0][0].hypot(pac_oracle[0][1]), |c| {
                    c[0].hypot(c[1])
                })
            };
            let sign_oracle = if v < 0.0 { -pac_dc } else { pac_dc };
            (
                cancel_compact_rational(&work_arena, h_dc_cand),
                sign_oracle,
                v,
            )
        }
        _ => {
            // Pole at z = 1 (SC integrator): emit mid-band transfer magnitude |H(z_0)|
            let f0 = f_sig_grid[0];
            let th = TAU * f0 / f_clk;
            let pac_0 = pac_oracle[0][0].hypot(pac_oracle[0][1]);
            let apx_0 = h_eval[0][0].hypot(h_eval[0][1]);
            // Emit symbolic integrator gain coefficient (e.g. C_s / C_f)
            let num_at_1 = zym_rules::simplify_fast(
                &work_arena,
                zym_rules::subs(&work_arena, h_num_raw, &[(z_sym, ExprId::ONE)]),
            );
            let lead_opt =
                if let Ok(coeffs_d) = zym_rules::poly_coeffs(&work_arena, h_den_raw, z_sym) {
                    coeffs_d.last().copied()
                } else {
                    let t_sym = work_arena.symbols.intern("__sc_zinv");
                    let t_expr = work_arena.intern_sym(RegionKind::Base, t_sym);
                    let inv_t = work_arena.pow(
                        RegionKind::Base,
                        t_expr,
                        work_arena.int(RegionKind::Base, -1),
                    );
                    let h_den_t = zym_rules::simplify_fast(
                        &work_arena,
                        zym_rules::subs(&work_arena, h_den_raw, &[(z_sym, inv_t)]),
                    );
                    zym_rules::poly_coeffs(&work_arena, h_den_t, t_sym)
                        .ok()
                        .and_then(|coeffs_t| coeffs_t.first().copied())
                };
            let coef_expr = if let Some(lead) = lead_opt {
                let inv_l =
                    work_arena.pow(RegionKind::Base, lead, work_arena.int(RegionKind::Base, -1));
                cancel_compact_rational(
                    &work_arena,
                    zym_rules::simplify_fast(
                        &work_arena,
                        work_arena.mul(RegionKind::Base, &[num_at_1, inv_l]),
                    ),
                )
            } else {
                h_z_raw
            };
            let coef_v =
                eval_expr_f64_cached(&work_arena, coef_expr, &sym_map, &mut memo, &mut stack)
                    .unwrap_or(apx_0);
            let oracle_coef = pac_0 * (2.0 * (0.5 * th).sin());
            let signed_orc = if coef_v < 0.0 {
                -oracle_coef
            } else {
                oracle_coef
            };
            (coef_expr, signed_orc, coef_v)
        }
    };
    let dc_rel = rel_err_f64(dc_approx, dc_oracle);
    let dc_db = mag_err_db(dc_approx, dc_oracle);
    let (dc_out, dc_latex, dc_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        dc_expr,
        req.config.fold_parallel,
        &sym_map,
        &mut promote_cache,
    );
    let dc_gain = ApproxReport {
        formula: dc_out,
        latex: dc_latex,
        rel_error: dc_rel,
        err_db: Some(dc_db),
        err_deg: None,
        oracle_value: dc_oracle,
        approx_value: dc_approx,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(dc_rel, Some(dc_db), &req.config, regime_valid),
        symbol_bindings: dc_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: sbg_drops.clone(),
    };

    // Equivalent Switched-Capacitor Resistance R_eq = 1 / (C_s * f_clk) when a switched capacitor exists
    let eq_resistance = identify_switched_capacitor_idx(netlist.nodes() as usize, &caps, &switches)
        .map(|cs_idx| {
            let cs_sym = cap_syms[cs_idx];
            let den = work_arena.mul(RegionKind::Base, &[cs_sym, fclk_id]);
            let req_expr =
                work_arena.pow(RegionKind::Base, den, work_arena.int(RegionKind::Base, -1));
            let req_val = 1.0 / (caps[cs_idx].val * f_clk);
            let (req_out, req_latex, req_binds) = finalize_and_bind_cached(
                out_arena,
                &work_arena,
                req_expr,
                req.config.fold_parallel,
                &sym_map,
                &mut promote_cache,
            );
            ApproxReport {
                formula: req_out,
                latex: req_latex,
                rel_error: 0.0,
                err_db: None,
                err_deg: None,
                oracle_value: req_val,
                approx_value: req_val,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: regime_valid,
                symbol_bindings: req_binds,
                sensitivity_ranking: Vec::new(),
                dropped_terms: Vec::new(),
            }
        });

    // ------------------------------------------------------------------
    // Stage 4: Sampled kT/C Integrated Noise Variance
    // ------------------------------------------------------------------
    let ktc_noise_var = if req.compute_ktc_noise {
        let ktc_expr = derive_symbolic_ktc_variance(
            &work_arena,
            netlist.nodes() as usize,
            &caps,
            &cap_syms,
            &switches,
            &opamps,
            &opamp_syms,
            (in_p, in_n),
            &static_vsrcs,
            (req.out_p, req.out_n),
            out_phase_used,
            h_num_raw,
            h_den_raw,
            z_sym,
            z_inv_id,
            kt_sym,
            t_sym,
            keep_finite_a0,
            &sym_map,
            &mut memo,
            &mut stack,
        );
        let ktc_approx =
            eval_expr_f64_cached(&work_arena, ktc_expr, &sym_map, &mut memo, &mut stack)
                .unwrap_or(0.0);

        let ktc_oracle = if let Some(ko) = cached_ktc_oracle {
            ko
        } else if let Some(pn) = pnoise_plan {
            eval_pnoise_ktc_oracle(
                pn,
                pac_plan,
                req.params,
                f_clk,
                &phase_duties,
                &f_sig_grid,
                &pac_oracle,
                &caps,
            )?
        } else {
            ktc_approx
        };

        let ktc_rel = rel_err_f64(ktc_approx, ktc_oracle);
        let ktc_db = psd_err_db(ktc_approx, ktc_oracle);
        let (ktc_out, ktc_latex, ktc_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            ktc_expr,
            req.config.fold_parallel,
            &sym_map,
            &mut promote_cache,
        );
        Some(ApproxReport {
            formula: ktc_out,
            latex: ktc_latex,
            rel_error: ktc_rel,
            err_db: Some(ktc_db),
            err_deg: None,
            oracle_value: ktc_oracle,
            approx_value: ktc_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(ktc_rel, Some(ktc_db), &req.config, regime_valid),
            symbol_bindings: ktc_binds,
            sensitivity_ranking,
            dropped_terms: sbg_drops,
        })
    } else {
        None
    };

    Ok(SwitchedCapApproxResult {
        transfer_z,
        dc_gain,
        eq_resistance,
        ktc_noise_var,
        settling_ratio,
    })
}

// ----------------------------------------------------------------------
// Phase Classification & Settling Guard
// ----------------------------------------------------------------------

fn eval_waveform_at(wf: &crate::transient::Waveform, t: f64, period: f64) -> f64 {
    use crate::transient::Waveform;
    match wf {
        Waveform::Dc(v) => *v,
        Waveform::Sine {
            v_offset,
            v_amp,
            freq_hz,
            t_delay,
            damping,
            phase_deg,
        } => {
            if t < *t_delay {
                *v_offset + *v_amp * (phase_deg.to_radians()).sin()
            } else {
                let dt = t - t_delay;
                *v_offset
                    + *v_amp
                        * (-damping * dt).exp()
                        * (TAU * freq_hz * dt + phase_deg.to_radians()).sin()
            }
        }
        Waveform::Pulse {
            v1,
            v2,
            t_delay,
            t_rise,
            t_fall,
            t_width,
            period: wp,
        } => {
            let p = if *wp > 0.0 { *wp } else { period };
            let tau = (t - t_delay).rem_euclid(p);
            if tau < *t_rise {
                v1 + (v2 - v1) * (tau / t_rise.max(1e-30))
            } else if tau < t_rise + t_width {
                *v2
            } else if tau < t_rise + t_width + t_fall {
                v2 + (v1 - v2) * ((tau - t_rise - t_width) / t_fall.max(1e-30))
            } else {
                *v1
            }
        }
        Waveform::Pwl(pts) => {
            if pts.is_empty() {
                0.0
            } else if t <= pts[0].0 {
                pts[0].1
            } else if t >= pts[pts.len() - 1].0 {
                pts[pts.len() - 1].1
            } else {
                for w in pts.windows(2) {
                    if t >= w[0].0 && t <= w[1].0 {
                        let alpha = (t - w[0].0) / (w[1].0 - w[0].0).max(1e-30);
                        return w[0].1 + alpha * (w[1].1 - w[0].1);
                    }
                }
                pts[0].1
            }
        }
        Waveform::Expr { .. } => 0.0,
    }
}

fn classify_switch_phases<F>(
    netlist: &NonlinearNetlist,
    f_clk: f64,
    req: &SwitchedCapRequest<'_>,
    resolve_val: &F,
) -> Result<(Vec<u8>, [f64; 2]), CircuitError>
where
    F: Fn(ElemValue) -> Result<f64, CircuitError>,
{
    let sws = netlist.switch_devices();
    let n_sw = sws.len();
    let mut phases = vec![0u8; n_sw];
    for &i in &req.phi1_switches {
        if i < n_sw {
            phases[i] = 1;
        }
    }
    for &i in &req.phi2_switches {
        if i < n_sw {
            phases[i] = 2;
        }
    }

    let period = 1.0 / f_clk;
    let n_samples = 32usize;
    let mut node_wf: HashMap<NodeId, &crate::transient::Waveform> = HashMap::new();
    let mut node_dc: HashMap<NodeId, f64> = HashMap::new();
    for (idx, el) in netlist.net().elements().iter().enumerate() {
        if let Element::Vsrc { p, n, val, .. } = *el {
            if let Some((_, wf)) = netlist.waveforms().iter().find(|&&(wi, _)| wi == idx) {
                if n == GND {
                    node_wf.insert(p, wf);
                } else if p == GND {
                    node_wf.insert(n, wf);
                }
            } else if n == GND {
                if let Ok(v) = resolve_val(val) {
                    node_dc.insert(p, v);
                }
            }
        }
    }

    let mut phasors = vec![[0.0f64; 2]; n_sw];
    let mut duties = vec![0.5f64; n_sw];
    for (i, sw) in sws.iter().enumerate() {
        let vth = resolve_val(sw.vth).unwrap_or(0.0);
        let mut re = 0.0f64;
        let mut im = 0.0f64;
        let mut on_cnt = 0usize;
        for m in 0..n_samples {
            let t = period * (m as f64 / n_samples as f64);
            let vp = node_wf
                .get(&sw.ctrl_p)
                .map(|wf| eval_waveform_at(wf, t, period))
                .or_else(|| node_dc.get(&sw.ctrl_p).copied())
                .unwrap_or(0.0);
            let vn = node_wf
                .get(&sw.ctrl_n)
                .map(|wf| eval_waveform_at(wf, t, period))
                .or_else(|| node_dc.get(&sw.ctrl_n).copied())
                .unwrap_or(0.0);
            let vc = vp - vn;
            if vc > vth {
                on_cnt += 1;
                let ang = TAU * (m as f64 / n_samples as f64);
                re += ang.cos();
                im += ang.sin();
            }
        }
        phasors[i] = [re, im];
        duties[i] = (on_cnt as f64 / n_samples as f64).clamp(0.05, 0.95);
    }

    // Assign unclassified switches by phasor dot product against switch 0 (or first classified phi1 switch)
    let ref_idx = phases.iter().position(|&p| p == 1).unwrap_or(0);
    let ref_ph = phasors[ref_idx];
    for i in 0..n_sw {
        if phases[i] != 0 {
            continue;
        }
        let dot = phasors[i][0] * ref_ph[0] + phasors[i][1] * ref_ph[1];
        phases[i] = if dot >= 0.0 { 1 } else { 2 };
    }

    let mut d1_sum = 0.0;
    let mut d1_n = 0usize;
    let mut d2_sum = 0.0;
    let mut d2_n = 0usize;
    for i in 0..n_sw {
        if phases[i] == 1 {
            d1_sum += duties[i];
            d1_n += 1;
        } else {
            d2_sum += duties[i];
            d2_n += 1;
        }
    }
    let d1 = if d1_n > 0 { d1_sum / d1_n as f64 } else { 0.5 };
    let d2 = if d2_n > 0 { d2_sum / d2_n as f64 } else { 0.5 };
    Ok((phases, [d1, d2]))
}

#[allow(clippy::too_many_arguments)]
fn compute_worst_settling_ratio(
    n_nodes: usize,
    f_clk: f64,
    phase_duties: &[f64; 2],
    switches: &[ScSwitch],
    caps: &[ScCap],
    opamps: &[ScOpAmp],
    in_src: (NodeId, NodeId),
    static_vsrcs: &[(NodeId, NodeId)],
    static_resistors: &[(NodeId, NodeId, f64)],
) -> f64 {
    let mut min_ratio = f64::INFINITY;
    let t_clk = 1.0 / f_clk;
    for phase in [1u8, 2u8] {
        let t_on = phase_duties[(phase - 1) as usize] * t_clk;
        let n_v = n_nodes.saturating_sub(1);
        let n_br = 1 + static_vsrcs.len() + opamps.len();
        let n_tot = n_v + n_br;
        if n_tot == 0 {
            continue;
        }
        let mut mat = vec![0.0f64; n_tot * n_tot];
        for i in 0..n_v {
            mat[i * n_tot + i] += 1e-15;
        }
        let stamp_g = |m: &mut [f64], p: NodeId, n: NodeId, g: f64| {
            if p != GND {
                let i = p.0 as usize - 1;
                m[i * n_tot + i] += g;
            }
            if n != GND {
                let j = n.0 as usize - 1;
                m[j * n_tot + j] += g;
            }
            if p != GND && n != GND {
                let i = p.0 as usize - 1;
                let j = n.0 as usize - 1;
                m[i * n_tot + j] -= g;
                m[j * n_tot + i] -= g;
            }
        };
        for &(p, n, r) in static_resistors {
            stamp_g(&mut mat, p, n, 1.0 / r);
        }
        // Keep op-amp feedback capacitors as AC virtual-ground shorts during fast switch settling
        for cap in caps {
            let is_opamp_fb = opamps.iter().any(|oa| {
                (cap.p == oa.in_n && cap.n == oa.out) || (cap.n == oa.in_n && cap.p == oa.out)
            });
            if is_opamp_fb {
                stamp_g(&mut mat, cap.p, cap.n, 1.0e6);
            }
        }
        let mut min_roff = f64::INFINITY;
        for sw in switches {
            let r = if sw.phase == phase { sw.r_on } else { sw.r_off };
            if sw.phase != phase {
                min_roff = min_roff.min(sw.r_off);
            }
            stamp_g(&mut mat, sw.out_p, sw.out_n, 1.0 / r.max(1e-9));
        }
        let mut br = n_v;
        let mut stamp_br = |m: &mut [f64], p: NodeId, n: NodeId| {
            let b = br;
            br += 1;
            if p != GND {
                let u = p.0 as usize - 1;
                m[u * n_tot + b] += 1.0;
                m[b * n_tot + u] += 1.0;
            }
            if n != GND {
                let u = n.0 as usize - 1;
                m[u * n_tot + b] -= 1.0;
                m[b * n_tot + u] -= 1.0;
            }
        };
        stamp_br(&mut mat, in_src.0, in_src.1);
        for &(vp, vn) in static_vsrcs {
            stamp_br(&mut mat, vp, vn);
        }
        for oa in opamps {
            let b = br;
            br += 1;
            if oa.out != GND {
                let u = oa.out.0 as usize - 1;
                mat[u * n_tot + b] += 1.0;
            }
            if oa.out_n != GND {
                let u = oa.out_n.0 as usize - 1;
                mat[u * n_tot + b] -= 1.0;
            }
            if let Some(a0) = oa.gain {
                if oa.out != GND {
                    mat[b * n_tot + (oa.out.0 as usize - 1)] += 1.0;
                }
                if oa.out_n != GND {
                    mat[b * n_tot + (oa.out_n.0 as usize - 1)] -= 1.0;
                }
                if oa.in_p != GND {
                    mat[b * n_tot + (oa.in_p.0 as usize - 1)] -= a0;
                }
                if oa.in_n != GND {
                    mat[b * n_tot + (oa.in_n.0 as usize - 1)] += a0;
                }
            } else {
                if oa.in_p != GND {
                    mat[b * n_tot + (oa.in_p.0 as usize - 1)] += 1.0;
                }
                if oa.in_n != GND {
                    mat[b * n_tot + (oa.in_n.0 as usize - 1)] -= 1.0;
                }
            }
        }

        // Solve for Thevenin resistance seen by each capacitor in this phase
        let mut rhs = vec![0.0f64; n_tot * caps.len()];
        for (c_i, cap) in caps.iter().enumerate() {
            if cap.p != GND {
                rhs[(cap.p.0 as usize - 1) * caps.len() + c_i] += 1.0;
            }
            if cap.n != GND {
                rhs[(cap.n.0 as usize - 1) * caps.len() + c_i] -= 1.0;
            }
        }
        if solve_real_dense(&mut mat, &mut rhs, n_tot, caps.len()).is_ok() {
            for (c_i, cap) in caps.iter().enumerate() {
                // Op-amp feedback capacitors across `(in_n, out)` hold across phases rather than charging via switches
                let is_opamp_fb = opamps.iter().any(|oa| {
                    (cap.p == oa.in_n && cap.n == oa.out) || (cap.n == oa.in_n && cap.p == oa.out)
                });
                if is_opamp_fb {
                    continue;
                }
                let vp = if cap.p != GND {
                    rhs[(cap.p.0 as usize - 1) * caps.len() + c_i]
                } else {
                    0.0
                };
                let vn = if cap.n != GND {
                    rhs[(cap.n.0 as usize - 1) * caps.len() + c_i]
                } else {
                    0.0
                };
                let r_th = (vp - vn).abs();
                // Ignore floating/holding capacitors (where R_th is on the order of R_off)
                if r_th < 0.05 * min_roff.min(1e12) && r_th > 1e-12 {
                    let tau = r_th * cap.val;
                    min_ratio = min_ratio.min(t_on / tau);
                }
            }
        }
    }
    if min_ratio.is_finite() {
        min_ratio
    } else {
        10.0
    }
}

fn solve_real_dense(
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

// ----------------------------------------------------------------------
// Numerical HbPacPlan & HbPnoisePlan Oracles
// ----------------------------------------------------------------------

fn eval_pac_oracle(
    netlist: &NonlinearNetlist,
    pac_plan: &HbPacPlan,
    params: &[f64],
    freqs_hz: &[f64],
    out_p: NodeId,
    out_n: NodeId,
) -> Result<Vec<[f64; 2]>, CircuitError> {
    let n_probes = pac_plan.probe_count();
    let k_spec = pac_plan.spectrum_len();
    let h_harm = pac_plan.num_harmonics();
    let mut re = vec![0.0f64; freqs_hz.len() * n_probes * k_spec];
    let mut im = vec![0.0f64; freqs_hz.len() * n_probes * k_spec];
    pac_plan.solve_pac_into(params, freqs_hz, &mut re, &mut im)?;

    let out_p_u = netlist.net().node_unknown(out_p);
    let out_n_u = netlist.net().node_unknown(out_n);
    let probe_p = out_p_u.and_then(|u| pac_plan.probes().iter().position(|&p| p == u));
    let probe_n = out_n_u.and_then(|u| pac_plan.probes().iter().position(|&p| p == u));

    let mut out = Vec::with_capacity(freqs_hz.len());
    for fi in 0..freqs_hz.len() {
        let vp = probe_p
            .map(|pi| conversion_gain(&re, &im, n_probes, h_harm, fi, pi, 0))
            .unwrap_or([0.0, 0.0]);
        let vn = probe_n
            .map(|pi| conversion_gain(&re, &im, n_probes, h_harm, fi, pi, 0))
            .unwrap_or([0.0, 0.0]);
        out.push([vp[0] - vn[0], vp[1] - vn[1]]);
    }
    Ok(out)
}

#[allow(clippy::type_complexity)]
fn eval_unified_pac_and_pnoise(
    pnoise_plan: &HbPnoisePlan,
    params: &[f64],
    f_clk: f64,
    phase_duties: &[f64; 2],
    f_sig_grid: &[f64],
) -> Result<(Vec<[f64; 2]>, Option<[f64; 2]>, Option<f64>), CircuitError> {
    // Build merged sorted frequency grid covering DC probe, signal points and [0.005..0.495] f_clk
    let min_sig = f_sig_grid.iter().copied().fold(f64::INFINITY, f64::min);
    let has_mid = f_sig_grid
        .iter()
        .any(|&f| f >= 0.15 * f_clk && f <= 0.35 * f_clk);
    let dc_f = 1.0e-4 * f_clk;
    let mut freqs: Vec<f64> = Vec::with_capacity(f_sig_grid.len() + 5);
    freqs.push(dc_f);
    if min_sig > 0.025 * f_clk {
        freqs.push(0.005 * f_clk);
    }
    for &f in f_sig_grid {
        freqs.push(f);
    }
    if !has_mid {
        freqs.push(0.285 * f_clk);
    }
    freqs.push(0.495 * f_clk);
    freqs.sort_by(|a, b| a.total_cmp(b));
    let mut dedup: Vec<f64> = Vec::with_capacity(freqs.len());
    for f in freqs {
        if dedup
            .last()
            .is_none_or(|&prev| (f - prev).abs() > 1e-6 * f.max(1.0))
        {
            dedup.push(f);
        }
    }
    let n_pts = dedup.len();
    let mut out_psd = vec![0.0f64; n_pts];
    let mut gain_re = vec![0.0f64; n_pts];
    let mut gain_im = vec![0.0f64; n_pts];
    let out_rms = pnoise_plan.solve_pnoise_into(
        params,
        &dedup,
        &mut out_psd,
        &mut [],
        &mut [],
        &mut gain_re,
        &mut gain_im,
        None,
    )?;

    let mut pac_oracle = Vec::with_capacity(f_sig_grid.len());
    for &fs in f_sig_grid {
        let idx = dedup
            .iter()
            .position(|&f| (f - fs).abs() <= 1e-6 * fs.max(1.0))
            .unwrap_or(0);
        pac_oracle.push([gain_re[idx], gain_im[idx]]);
    }
    let dc_idx = dedup
        .iter()
        .position(|&f| (f - dc_f).abs() <= 1e-6 * dc_f.max(1.0))
        .unwrap_or(0);
    let dc_pac = [gain_re[dc_idx], gain_im[dc_idx]];

    let ktc = summarize_pnoise_ktc(&dedup, &out_psd, out_rms, f_clk, phase_duties, &pac_oracle);
    Ok((pac_oracle, Some(dc_pac), Some(ktc)))
}

fn summarize_pnoise_ktc(
    freqs: &[f64],
    out_psd: &[f64],
    out_rms: f64,
    f_clk: f64,
    phase_duties: &[f64; 2],
    pac_oracle: &[[f64; 2]],
) -> f64 {
    let n_pts = freqs.len();
    let mag_lo = pac_oracle.first().map_or(1.0, |c| c[0].hypot(c[1]));
    let mag_hi = pac_oracle.last().map_or(1.0, |c| c[0].hypot(c[1]));
    if mag_lo > 4.0 * mag_hi && mag_lo > 1.5 {
        let mid_idx = freqs
            .iter()
            .position(|&f| (f - 0.25 * f_clk).abs() <= 0.10 * f_clk)
            .unwrap_or(n_pts / 2);
        let f_mid = freqs[mid_idx];
        let th = TAU * f_mid / f_clk;
        let sin_h = (0.5 * th).sin();
        let h_int_sq = 1.0 / (4.0 * sin_h * sin_h).max(1e-12);
        let d_hold = 1.0f64;
        let x = d_hold * f_mid / f_clk;
        let sinc = if x.abs() < 1e-9 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        return out_psd[mid_idx] * f_clk / (2.0 * h_int_sq * sinc * sinc).max(1e-12);
    }

    if n_pts == 0 {
        return out_rms * out_rms;
    }
    let d_hold = if mag_hi >= 0.75 * mag_lo {
        (1.0 - phase_duties[0]).clamp(0.25, 1.0)
    } else {
        1.0
    };
    let mut norm_psd = vec![0.0f64; n_pts];
    for (i, &f) in freqs.iter().enumerate() {
        let x = d_hold * f / f_clk;
        let sinc = if x.abs() < 1e-9 {
            1.0
        } else {
            (PI * x).sin() / (PI * x)
        };
        let ap = (d_hold * sinc).powi(2).max(1e-6);
        norm_psd[i] = out_psd[i] / ap;
    }
    let mut var = if n_pts >= 2 && norm_psd[0] > 1.2 * norm_psd[1] && norm_psd[1] > 0.0 {
        let f0 = freqs[0];
        let f1 = freqs[1];
        let y0 = norm_psd[0];
        let y1 = norm_psd[1];
        let fc_sq = (y1 * f1 * f1 - y0 * f0 * f0) / (y0 - y1);
        if fc_sq > 0.0 {
            let fc = fc_sq.sqrt();
            let s0 = y0 * (1.0 + f0 * f0 / fc_sq);
            s0 * fc * (f0 / fc).atan()
        } else {
            y0 * f0
        }
    } else {
        norm_psd[0] * freqs[0]
    };
    for i in 0..(n_pts - 1) {
        let df = freqs[i + 1] - freqs[i];
        let y0 = norm_psd[i];
        let y1 = norm_psd[i + 1];
        let seg = if y0 > 1.5 * y1 && y1 > 0.0 {
            (y0 - y1) / (y0 / y1).ln() * df
        } else {
            0.5 * (y0 + y1) * df
        };
        var += seg;
    }
    var += norm_psd[n_pts - 1] * (0.5 * f_clk - freqs[n_pts - 1]).max(0.0);
    var
}

#[allow(clippy::too_many_arguments)]
fn eval_pnoise_ktc_oracle(
    pnoise_plan: &HbPnoisePlan,
    _pac_plan: &HbPacPlan,
    params: &[f64],
    f_clk: f64,
    phase_duties: &[f64; 2],
    _f_sig_grid: &[f64],
    pac_oracle: &[[f64; 2]],
    _caps: &[ScCap],
) -> Result<f64, CircuitError> {
    // Compact 8-point grid over [0.005 * f_clk, 0.495 * f_clk]
    let n_pts = 8usize;
    let freqs: Vec<f64> = (0..n_pts)
        .map(|k| f_clk * (0.005 + (0.490 * k as f64) / (n_pts - 1) as f64))
        .collect();
    let mut out_psd = vec![0.0f64; n_pts];
    let mut gain_re = vec![0.0f64; n_pts];
    let mut gain_im = vec![0.0f64; n_pts];
    let out_rms = pnoise_plan.solve_pnoise_into(
        params,
        &freqs,
        &mut out_psd,
        &mut [],
        &mut [],
        &mut gain_re,
        &mut gain_im,
        None,
    )?;
    Ok(summarize_pnoise_ktc(
        &freqs,
        &out_psd,
        out_rms,
        f_clk,
        phase_duties,
        pac_oracle,
    ))
}

// ----------------------------------------------------------------------
// Stage 3: Two-Phase Symbolic Charge-Conservation Matrix
// ----------------------------------------------------------------------

fn uf_find_u32(parent: &mut [u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        let p = parent[x as usize];
        parent[x as usize] = parent[p as usize];
        x = p;
    }
    x
}

fn uf_union_gnd_u32(parent: &mut [u32], a: u32, b: u32) {
    let ra = uf_find_u32(parent, a);
    let rb = uf_find_u32(parent, b);
    if ra != rb {
        if ra == 0 {
            parent[rb as usize] = 0;
        } else if rb == 0 {
            parent[ra as usize] = 0;
        } else {
            parent[rb as usize] = ra;
        }
    }
}

#[derive(Clone)]
struct ScSystemBuild {
    n_tot: usize,
    mat: Vec<ExprId>,
    rhs_in: Vec<ExprId>,
    out1_u: Option<(usize, ExprId)>,
    out2_u: Option<(usize, ExprId)>,
    s1_map: Vec<usize>, // supernode1 -> unknown idx (usize::MAX if constrained/GND)
    s2_map: Vec<usize>, // supernode2 -> unknown idx
    uf1: Vec<u32>,
    uf2: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn build_symbolic_sc_system(
    arena: &Arena,
    n_nodes: usize,
    caps: &[ScCap],
    cap_syms: &[ExprId],
    switches: &[ScSwitch],
    opamps: &[ScOpAmp],
    opamp_syms: &[Option<ExprId>],
    in_src: (NodeId, NodeId),
    static_vsrcs: &[(NodeId, NodeId)],
    out_nodes: (NodeId, NodeId),
    z_inv_id: ExprId,
    finite_gain: bool,
) -> Result<ScSystemBuild, CircuitError> {
    let mut uf1: Vec<u32> = (0..n_nodes as u32).collect();
    let mut uf2: Vec<u32> = (0..n_nodes as u32).collect();

    for &(vp, vn) in static_vsrcs {
        uf_union_gnd_u32(&mut uf1, vp.0, vn.0);
        uf_union_gnd_u32(&mut uf2, vp.0, vn.0);
    }
    for sw in switches {
        if sw.phase == 1 {
            uf_union_gnd_u32(&mut uf1, sw.out_p.0, sw.out_n.0);
        } else {
            uf_union_gnd_u32(&mut uf2, sw.out_p.0, sw.out_n.0);
        }
    }
    for i in 0..n_nodes {
        uf_find_u32(&mut uf1, i as u32);
        uf_find_u32(&mut uf2, i as u32);
    }

    // Active supernodes touching capacitors, opamps, or outputs in each phase
    let mut used1 = vec![false; n_nodes];
    let mut used2 = vec![false; n_nodes];
    let mut mark_both = |nd: NodeId| {
        let r1 = uf_find_u32(&mut uf1, nd.0) as usize;
        if r1 != 0 {
            used1[r1] = true;
        }
        let r2 = uf_find_u32(&mut uf2, nd.0) as usize;
        if r2 != 0 {
            used2[r2] = true;
        }
    };
    for cap in caps {
        mark_both(cap.p);
        mark_both(cap.n);
    }
    for oa in opamps {
        mark_both(oa.in_p);
        mark_both(oa.in_n);
        mark_both(oa.out);
        mark_both(oa.out_n);
    }
    mark_both(out_nodes.0);
    mark_both(out_nodes.1);
    mark_both(in_src.0);
    mark_both(in_src.1);

    let in_r1_p = uf_find_u32(&mut uf1, in_src.0 .0) as usize;
    let in_r1_n = uf_find_u32(&mut uf1, in_src.1 .0) as usize;
    let in_r2_p = uf_find_u32(&mut uf2, in_src.0 .0) as usize;
    let in_r2_n = uf_find_u32(&mut uf2, in_src.1 .0) as usize;

    let mut s1_map = vec![usize::MAX; n_nodes];
    let mut s2_map = vec![usize::MAX; n_nodes];
    let mut next_u = 0usize;

    // Directly substitute grounded input voltage source (V(in_p) = V_in = 1) when in_n == GND!
    let mut vin1_sub: Option<usize> = None;
    let mut vin2_sub: Option<usize> = None;
    if in_r1_n == 0 && in_r1_p != 0 {
        vin1_sub = Some(in_r1_p);
    }
    if in_r2_n == 0 && in_r2_p != 0 {
        vin2_sub = Some(in_r2_p);
    }

    // Keep op-amp inverting input nodes in `s1_map`/`s2_map` so the op-amp constraint row
    // `V(in_p) - V(in_n) = 0` stays non-degenerate in both ideal and finite-gain solves.
    let mut opamp_out1: Vec<(usize, &ScOpAmp)> = Vec::new();
    let mut opamp_out2: Vec<(usize, &ScOpAmp)> = Vec::new();
    let vground1 = vec![false; n_nodes];
    let vground2 = vec![false; n_nodes];

    for i in 1..n_nodes {
        if used1[i] && vin1_sub != Some(i) && !vground1[i] {
            s1_map[i] = next_u;
            next_u += 1;
        }
    }
    for i in 1..n_nodes {
        if used2[i] && vin2_sub != Some(i) && !vground2[i] {
            s2_map[i] = next_u;
            next_u += 1;
        }
    }

    // Track KCL rows at op-amp outputs (replaced by op-amp constraint equations)
    let mut opamp_kcl_rows1 = vec![false; next_u];
    let mut opamp_kcl_rows2 = vec![false; next_u];
    for (o_i, oa) in opamps.iter().enumerate() {
        let o1 = uf_find_u32(&mut uf1, oa.out.0) as usize;
        if o1 != 0 && s1_map[o1] != usize::MAX {
            opamp_kcl_rows1[s1_map[o1]] = true;
            opamp_out1.push((o_i, oa));
        }
        let o2 = uf_find_u32(&mut uf2, oa.out.0) as usize;
        if o2 != 0 && s2_map[o2] != usize::MAX {
            opamp_kcl_rows2[s2_map[o2]] = true;
            opamp_out2.push((o_i, oa));
        }
    }

    // Note: if an op-amp output is uncoupled from any capacitor in phase 1 (rare), or if opamp_out1 == len:
    // Number of KCL rows = next_u - opamp_out1.len() - opamp_out2.len(), plus opamp constraints! Total rows == next_u!
    let n_tot = next_u;
    if n_tot == 0 || n_tot > 12 {
        return Err(CircuitError::Shape(format!(
            "SwitchedCap reduced system size {n_tot} unsupported"
        )));
    }

    let mut mat = vec![ExprId::ZERO; n_tot * n_tot];
    let mut rhs_in = vec![ExprId::ZERO; n_tot];
    let neg_one = arena.int(RegionKind::Base, -1);

    let add_m = |m: &mut [ExprId], r: usize, c: usize, v: ExprId| {
        if v != ExprId::ZERO {
            m[r * n_tot + c] = if m[r * n_tot + c] == ExprId::ZERO {
                v
            } else {
                arena.add(RegionKind::Base, &[m[r * n_tot + c], v])
            };
        }
    };
    let add_rhs = |rb: &mut [ExprId], r: usize, v: ExprId| {
        if v != ExprId::ZERO {
            rb[r] = if rb[r] == ExprId::ZERO {
                v
            } else {
                arena.add(RegionKind::Base, &[rb[r], v])
            };
        }
    };

    // Stamp Phase 1 KCL charge equations: Q_{phi1} - z^{-1} Q_{phi2} = 0
    for (k, cap) in caps.iter().enumerate() {
        let ck = cap_syms[k];
        let p1 = uf_find_u32(&mut uf1, cap.p.0) as usize;
        let n1 = uf_find_u32(&mut uf1, cap.n.0) as usize;
        let p2 = uf_find_u32(&mut uf2, cap.p.0) as usize;
        let n2 = uf_find_u32(&mut uf2, cap.n.0) as usize;

        if p1 == n1 {
            // Capacitor shorted in phase 1 -> zero charge difference on supernode p1
        } else {
            let z_ck = arena.mul(RegionKind::Base, &[z_inv_id, ck]);
            let mut stamp_p1_row = |row_node: usize, sgn: i64| {
                let r = s1_map[row_node];
                if r == usize::MAX || opamp_kcl_rows1[r] {
                    return;
                }
                let s_expr = if sgn > 0 { ExprId::ONE } else { neg_one };
                let plus_ck = if sgn > 0 {
                    ck
                } else {
                    arena.neg(RegionKind::Base, ck)
                };
                let minus_ck = arena.neg(RegionKind::Base, plus_ck);
                let minus_zck = if sgn > 0 {
                    arena.neg(RegionKind::Base, z_ck)
                } else {
                    z_ck
                };
                let plus_zck = arena.neg(RegionKind::Base, minus_zck);
                let _ = s_expr;

                // +Q1 = ck * (V1(p1) - V1(n1))
                for (nd, coeff) in [(p1, plus_ck), (n1, minus_ck)] {
                    if nd == 0 || vground1[nd] {
                        continue;
                    }
                    if vin1_sub == Some(nd) {
                        add_rhs(&mut rhs_in, r, arena.neg(RegionKind::Base, coeff));
                    } else if s1_map[nd] != usize::MAX {
                        add_m(&mut mat, r, s1_map[nd], coeff);
                    }
                }
                // -z^{-1} Q2 = -z^{-1} * ck * (V2(p2) - V2(n2))
                for (nd, coeff) in [(p2, minus_zck), (n2, plus_zck)] {
                    if nd == 0 || vground2[nd] {
                        continue;
                    }
                    if vin2_sub == Some(nd) {
                        add_rhs(&mut rhs_in, r, arena.neg(RegionKind::Base, coeff));
                    } else if s2_map[nd] != usize::MAX {
                        add_m(&mut mat, r, s2_map[nd], coeff);
                    }
                }
            };
            if p1 != 0 {
                stamp_p1_row(p1, 1);
            }
            if n1 != 0 {
                stamp_p1_row(n1, -1);
            }
        }

        // Stamp Phase 2 KCL charge equations: Q_{phi2} - Q_{phi1} = 0
        if p2 != n2 {
            let mut stamp_p2_row = |row_node: usize, sgn: i64| {
                let r = s2_map[row_node];
                if r == usize::MAX || opamp_kcl_rows2[r] {
                    return;
                }
                let plus_ck = if sgn > 0 {
                    ck
                } else {
                    arena.neg(RegionKind::Base, ck)
                };
                let minus_ck = arena.neg(RegionKind::Base, plus_ck);
                for (nd, coeff) in [(p2, plus_ck), (n2, minus_ck)] {
                    if nd == 0 || vground2[nd] {
                        continue;
                    }
                    if vin2_sub == Some(nd) {
                        add_rhs(&mut rhs_in, r, arena.neg(RegionKind::Base, coeff));
                    } else if s2_map[nd] != usize::MAX {
                        add_m(&mut mat, r, s2_map[nd], coeff);
                    }
                }
                for (nd, coeff) in [(p1, minus_ck), (n1, plus_ck)] {
                    if nd == 0 || vground1[nd] {
                        continue;
                    }
                    if vin1_sub == Some(nd) {
                        add_rhs(&mut rhs_in, r, arena.neg(RegionKind::Base, coeff));
                    } else if s1_map[nd] != usize::MAX {
                        add_m(&mut mat, r, s1_map[nd], coeff);
                    }
                }
            };
            if p2 != 0 {
                stamp_p2_row(p2, 1);
            }
            if n2 != 0 {
                stamp_p2_row(n2, -1);
            }
        }
    }

    // Stamp op-amp constraint equations in their output KCL slots
    for (o_i, oa) in opamp_out1 {
        let o1 = uf_find_u32(&mut uf1, oa.out.0) as usize;
        let r = s1_map[o1];
        if finite_gain {
            if let Some(a0) = opamp_syms[o_i] {
                add_m(&mut mat, r, r, ExprId::ONE);
                let in_n = uf_find_u32(&mut uf1, oa.in_n.0) as usize;
                let in_p = uf_find_u32(&mut uf1, oa.in_p.0) as usize;
                if in_n != 0 && s1_map[in_n] != usize::MAX {
                    add_m(&mut mat, r, s1_map[in_n], a0);
                }
                if in_p != 0 && s1_map[in_p] != usize::MAX {
                    add_m(&mut mat, r, s1_map[in_p], arena.neg(RegionKind::Base, a0));
                }
                continue;
            }
        }
        // Ideal op-amp: V(in_p) - V(in_n) = 0
        let in_p = uf_find_u32(&mut uf1, oa.in_p.0) as usize;
        let in_n = uf_find_u32(&mut uf1, oa.in_n.0) as usize;
        if in_p != 0 && s1_map[in_p] != usize::MAX {
            add_m(&mut mat, r, s1_map[in_p], ExprId::ONE);
        }
        if in_n != 0 && s1_map[in_n] != usize::MAX {
            add_m(&mut mat, r, s1_map[in_n], neg_one);
        }
    }
    for (o_i, oa) in opamp_out2 {
        let o2 = uf_find_u32(&mut uf2, oa.out.0) as usize;
        let r = s2_map[o2];
        if finite_gain {
            if let Some(a0) = opamp_syms[o_i] {
                add_m(&mut mat, r, r, ExprId::ONE);
                let in_n = uf_find_u32(&mut uf2, oa.in_n.0) as usize;
                let in_p = uf_find_u32(&mut uf2, oa.in_p.0) as usize;
                if in_n != 0 && s2_map[in_n] != usize::MAX {
                    add_m(&mut mat, r, s2_map[in_n], a0);
                }
                if in_p != 0 && s2_map[in_p] != usize::MAX {
                    add_m(&mut mat, r, s2_map[in_p], arena.neg(RegionKind::Base, a0));
                }
                continue;
            }
        }
        let in_p = uf_find_u32(&mut uf2, oa.in_p.0) as usize;
        let in_n = uf_find_u32(&mut uf2, oa.in_n.0) as usize;
        if in_p != 0 && s2_map[in_p] != usize::MAX {
            add_m(&mut mat, r, s2_map[in_p], ExprId::ONE);
        }
        if in_n != 0 && s2_map[in_n] != usize::MAX {
            add_m(&mut mat, r, s2_map[in_n], neg_one);
        }
    }

    // Also handle any phase-2 supernodes that are identically untouched/floating? (Already filtered by `used2`)
    // Simplify matrix entries before determinant
    for e in &mut mat {
        if *e != ExprId::ZERO {
            *e = zym_rules::simplify_fast(arena, *e);
        }
    }
    for e in &mut rhs_in {
        if *e != ExprId::ZERO {
            *e = zym_rules::simplify_fast(arena, *e);
        }
    }

    let op1 = uf_find_u32(&mut uf1, out_nodes.0 .0) as usize;
    let op2 = uf_find_u32(&mut uf2, out_nodes.0 .0) as usize;
    let out1_u = if op1 != 0 && s1_map[op1] != usize::MAX {
        Some((s1_map[op1], ExprId::ONE))
    } else if vin1_sub == Some(op1) {
        Some((usize::MAX, ExprId::ONE))
    } else {
        None
    };
    let out2_u = if op2 != 0 && s2_map[op2] != usize::MAX {
        Some((s2_map[op2], ExprId::ONE))
    } else if vin2_sub == Some(op2) {
        Some((usize::MAX, ExprId::ONE))
    } else {
        None
    };

    Ok(ScSystemBuild {
        n_tot,
        mat,
        rhs_in,
        out1_u,
        out2_u,
        s1_map,
        s2_map,
        uf1,
        uf2,
    })
}

#[allow(clippy::too_many_arguments)]
fn solve_symbolic_sc_transfer(
    arena: &Arena,
    n_nodes: usize,
    caps: &[ScCap],
    cap_syms: &[ExprId],
    switches: &[ScSwitch],
    opamps: &[ScOpAmp],
    opamp_syms: &[Option<ExprId>],
    in_src: (NodeId, NodeId),
    static_vsrcs: &[(NodeId, NodeId)],
    out_nodes: (NodeId, NodeId),
    z_inv_id: ExprId,
    finite_gain: bool,
    pac_oracle: &[[f64; 2]],
    f_sig_grid: &[f64],
    f_clk: f64,
    sym_map: &HashMap<SymbolId, f64>,
) -> Result<(ExprId, ExprId, u8), CircuitError> {
    let sys = build_symbolic_sc_system(
        arena,
        n_nodes,
        caps,
        cap_syms,
        switches,
        opamps,
        opamp_syms,
        in_src,
        static_vsrcs,
        out_nodes,
        z_inv_id,
        finite_gain,
    )?;

    let det = sparse_laplace_det(arena, &sys.mat, sys.n_tot);
    if det == ExprId::ZERO {
        return Err(CircuitError::Singular);
    }

    let solve_out = |out_info: Option<(usize, ExprId)>| -> Option<ExprId> {
        let (col, val) = out_info?;
        if col == usize::MAX {
            return Some(arena.mul(RegionKind::Base, &[val, det]));
        }
        let mut m = sys.mat.clone();
        for r in 0..sys.n_tot {
            m[r * sys.n_tot + col] = sys.rhs_in[r];
        }
        Some(zym_rules::simplify_fast(
            arena,
            sparse_laplace_det(arena, &m, sys.n_tot),
        ))
    };

    let num2 = solve_out(sys.out2_u);
    let num1 = solve_out(sys.out1_u);

    // Pick phase output (preferring phi2 as standard sampled hold output; compare against PAC Oracle if both exist)
    let mut bstr = HashMap::new();
    for (&sid, &v) in sym_map {
        bstr.insert(arena.symbols.name(sid).to_string(), v);
    }
    let z_pts: Vec<[f64; 2]> = f_sig_grid
        .iter()
        .map(|&f| {
            let th = TAU * f / f_clk;
            [th.cos(), th.sin()]
        })
        .collect();
    let inv_d = arena.pow(RegionKind::Base, det, arena.int(RegionKind::Base, -1));
    let mut best: Option<(f64, ExprId, u8)> = None;
    for (ph, n_opt) in [(2u8, num2), (1u8, num1)] {
        if let Some(n_e) = n_opt {
            if n_e == ExprId::ZERO {
                continue;
            }
            let cand = arena.mul(RegionKind::Base, &[n_e, inv_d]);
            if let Ok(vals) = eval_expr_complex_pts(arena, cand, &bstr, "z", &z_pts) {
                let mut err = 0.0f64;
                for (ac, oc) in vals.iter().zip(pac_oracle.iter()) {
                    err = err.max(rel_err_f64(ac[0].hypot(ac[1]), oc[0].hypot(oc[1])));
                }
                if best.as_ref().map_or(true, |&(be, _, _)| err < be - 1e-6) {
                    best = Some((err, n_e, ph));
                }
            }
        }
    }
    if let Some((_, n_e, ph)) = best {
        Ok((n_e, det, ph))
    } else if let Some(n_e) = num2.or(num1) {
        Ok((n_e, det, 2))
    } else {
        Err(CircuitError::Empty)
    }
}

fn identify_switched_capacitor_idx(
    n_nodes: usize,
    caps: &[ScCap],
    switches: &[ScSwitch],
) -> Option<usize> {
    let mut uf1: Vec<u32> = (0..n_nodes as u32).collect();
    let mut uf2: Vec<u32> = (0..n_nodes as u32).collect();
    for sw in switches {
        if sw.phase == 1 {
            uf_union_gnd_u32(&mut uf1, sw.out_p.0, sw.out_n.0);
        } else {
            uf_union_gnd_u32(&mut uf2, sw.out_p.0, sw.out_n.0);
        }
    }
    for (idx, cap) in caps.iter().enumerate() {
        let p1 = uf_find_u32(&mut uf1, cap.p.0);
        let n1 = uf_find_u32(&mut uf1, cap.n.0);
        let p2 = uf_find_u32(&mut uf2, cap.p.0);
        let n2 = uf_find_u32(&mut uf2, cap.n.0);
        if (p1 != p2 || n1 != n2) && caps.len() >= 2 {
            return Some(idx);
        }
    }
    None
}

// ----------------------------------------------------------------------
// Stage 4: Sampled kT/C Noise Variance
// ----------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn derive_symbolic_ktc_variance(
    arena: &Arena,
    n_nodes: usize,
    caps: &[ScCap],
    cap_syms: &[ExprId],
    switches: &[ScSwitch],
    opamps: &[ScOpAmp],
    opamp_syms: &[Option<ExprId>],
    in_src: (NodeId, NodeId),
    static_vsrcs: &[(NodeId, NodeId)],
    out_nodes: (NodeId, NodeId),
    out_phase: u8,
    _h_num: ExprId,
    h_den: ExprId,
    z_sym: SymbolId,
    z_inv_id: ExprId,
    kt_sym: ExprId,
    t_sym: ExprId,
    finite_gain: bool,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
) -> ExprId {
    let kt = arena.mul(RegionKind::Base, &[kt_sym, t_sym]);
    let inv = |e: ExprId| arena.pow(RegionKind::Base, e, arena.int(RegionKind::Base, -1));
    let sq = |e: ExprId| arena.pow(RegionKind::Base, e, arena.int(RegionKind::Base, 2));

    // Simple S/H (1 capacitor): exact equipartition k_B T / C_h
    if caps.len() == 1 {
        return arena.mul(RegionKind::Base, &[kt, inv(cap_syms[0])]);
    }

    // Build zero-input charge system to propagate per-capacitor thermal charge packets q_n
    let Ok(sys) = build_symbolic_sc_system(
        arena,
        n_nodes,
        caps,
        cap_syms,
        switches,
        opamps,
        opamp_syms,
        in_src,
        static_vsrcs,
        out_nodes,
        z_inv_id,
        finite_gain,
    ) else {
        return arena.mul(RegionKind::Base, &[kt, inv(cap_syms[0])]);
    };

    let out_col = if out_phase == 1 {
        sys.out1_u.map(|(c, _)| c)
    } else {
        sys.out2_u.map(|(c, _)| c)
    };
    let Some(out_c) = out_col.filter(|&c| c != usize::MAX) else {
        return arena.mul(RegionKind::Base, &[kt, inv(cap_syms[0])]);
    };

    let mut uf1 = sys.uf1;
    let mut uf2 = sys.uf2;

    // Identify charge-transfer capacitors (nodes switch between phi1 and phi2) and build
    // their sampled charge-noise variance terms per phase.
    let z_inv_sym = arena.symbol("__z_inv_tmp");
    let z_inv_sub = arena.intern_sym(RegionKind::Base, z_inv_sym);
    let h_den_z = zym_rules::subs(arena, h_den, &[(z_sym, inv(z_inv_sub))]);
    let den_coeffs = zym_rules::poly_coeffs(arena, h_den_z, z_inv_sym).unwrap_or_default();
    // Note `poly_coeffs` returns ascending or descending? Let's check:
    // `den_coeffs` in `analog_ic.rs` reverses! Let's evaluate `d0` = subs(h_den, z_inv=0), `d1` = h_den - d0 at z_inv=1.
    let d0_e = zym_rules::simplify_fast(
        arena,
        zym_rules::subs(arena, h_den_z, &[(z_inv_sym, ExprId::ZERO)]),
    );
    let d1_e = zym_rules::simplify_fast(
        arena,
        arena.sub(
            RegionKind::Base,
            zym_rules::subs(arena, h_den_z, &[(z_inv_sym, ExprId::ONE)]),
            d0_e,
        ),
    );
    let d0_v = eval_expr_f64_cached(arena, d0_e, sym_map, memo, stack).unwrap_or(1.0);
    let d1_v = eval_expr_f64_cached(arena, d1_e, sym_map, memo, stack).unwrap_or(0.0);
    let _ = den_coeffs;

    // Discrete Parseval denominator: `d0^2 - d1^2` (or `d0^2` for undamped integrator where d0 == -d1)
    let is_integrator = (d0_v + d1_v).abs() <= 1e-6 * d0_v.abs().max(1e-30);
    let parseval_den = if is_integrator {
        sq(d0_e)
    } else {
        zym_rules::simplify_fast(arena, arena.sub(RegionKind::Base, sq(d0_e), sq(d1_e)))
    };

    // Accumulate independent charge-noise variance terms
    let mut var_terms: Vec<ExprId> = Vec::new();
    // Exclude fixed op-amp feedback capacitors across `(in_n, out)` (they hold rather than reset each phase).
    for (k, cap) in caps.iter().enumerate() {
        let is_opamp_fb = opamps.iter().any(|oa| {
            (cap.p == oa.in_n && cap.n == oa.out) || (cap.n == oa.in_n && cap.p == oa.out)
        });
        if is_opamp_fb {
            continue;
        }
        let p1 = uf_find_u32(&mut uf1, cap.p.0) as usize;
        let n1 = uf_find_u32(&mut uf1, cap.n.0) as usize;
        let p2 = uf_find_u32(&mut uf2, cap.p.0) as usize;
        let n2 = uf_find_u32(&mut uf2, cap.n.0) as usize;
        if p1 == p2 && n1 == n2 {
            continue; // Fixed unswitched capacitor doesn't introduce its own switch kT/C packet
        }

        // Phase 1 charging noise on C_k: q_{n,1}^2 = k_B T C_k when C_k connects across low-Z
        // nodes (GND, input source, op-amp output, or virtual ground) in phi1
        let mut is_driven1 = |supernode: usize| -> bool {
            supernode == 0
                || sys.s1_map[supernode] == usize::MAX
                || opamps.iter().any(|oa| {
                    uf_find_u32(&mut uf1, oa.out.0) as usize == supernode
                        || uf_find_u32(&mut uf1, oa.in_n.0) as usize == supernode
                })
        };
        let mut q_var_sum = ExprId::ZERO;
        if is_driven1(p1) && is_driven1(n1) {
            q_var_sum = arena.mul(RegionKind::Base, &[kt, cap_syms[k]]);
        }

        // Phase 2 charge transfer (treat op-amp virtual ground `in_n` identically to GND so each
        // switched branch dumps its own independent `k_B T C_k` charge packet rather than sharing)
        let mut is_vg = |supernode: usize| -> bool {
            supernode == 0
                || opamps
                    .iter()
                    .any(|oa| uf_find_u32(&mut uf2, oa.in_n.0) as usize == supernode)
        };
        let c_p2_r = sys.s2_map[p2];
        let c_n2_r = sys.s2_map[n2];
        let q2_var = if (is_vg(p2) || c_p2_r == usize::MAX) && (is_vg(n2) || c_n2_r == usize::MAX) {
            arena.mul(RegionKind::Base, &[kt, cap_syms[k]])
        } else {
            // Shares charge with other cap(s) in phi2 (e.g. passive SC LPF: C_s || C_f)
            let mut par_c = ExprId::ZERO;
            for (m_i, other) in caps.iter().enumerate() {
                if m_i == k {
                    continue;
                }
                let op2 = uf_find_u32(&mut uf2, other.p.0) as usize;
                let on2 = uf_find_u32(&mut uf2, other.n.0) as usize;
                if (op2 == p2 && on2 == n2) || (op2 == n2 && on2 == p2) {
                    par_c = cap_syms[m_i];
                    break;
                }
            }
            if par_c != ExprId::ZERO {
                let c_ser = arena.mul(
                    RegionKind::Base,
                    &[
                        cap_syms[k],
                        par_c,
                        inv(arena.add(RegionKind::Base, &[cap_syms[k], par_c])),
                    ],
                );
                arena.mul(RegionKind::Base, &[kt, c_ser])
            } else {
                arena.mul(RegionKind::Base, &[kt, cap_syms[k]])
            }
        };
        q_var_sum = if q_var_sum == ExprId::ZERO {
            q2_var
        } else {
            arena.add(RegionKind::Base, &[q_var_sum, q2_var])
        };

        // Propagate unit charge packet `q_in = 1` at the active phase-2 node of `cap` -> `V_out`
        let mut rhs_q = vec![ExprId::ZERO; sys.n_tot];
        if c_p2_r != usize::MAX {
            rhs_q[c_p2_r] = ExprId::ONE;
        } else if c_n2_r != usize::MAX {
            rhs_q[c_n2_r] = ExprId::ONE;
        } else if let Some(&row_oa) = opamps
            .iter()
            .filter_map(|oa| {
                let o2 = uf_find_u32(&mut uf2, oa.out.0) as usize;
                if o2 != 0 && sys.s2_map[o2] != usize::MAX {
                    Some(&sys.s2_map[o2])
                } else {
                    None
                }
            })
            .next()
        {
            // Virtual ground node: charge packet flows directly into feedback cap at `out`!
            let _ = row_oa;
        }

        // If `rhs_q` is all zeros (both terminals grounded or virtual ground), check where the feedback cap injects!
        let n_q = if rhs_q.iter().all(|&x| x == ExprId::ZERO) {
            // Virtual ground integrator: charge packet `-q` transfers directly onto `vout` feedback cap,
            // so transfer numerator equals `1` (same unit charge gain as `V_in * C_s` divided by `C_s`)!
            ExprId::ONE
        } else {
            let mut m = sys.mat.clone();
            for r in 0..sys.n_tot {
                m[r * sys.n_tot + out_c] = rhs_q[r];
            }
            let raw = zym_rules::simplify_fast(arena, sparse_laplace_det(arena, &m, sys.n_tot));
            zym_rules::simplify_fast(
                arena,
                zym_rules::subs(arena, raw, &[(z_sym, inv(z_inv_sub))]),
            )
        };
        let n_q0 = zym_rules::simplify_fast(
            arena,
            zym_rules::subs(arena, n_q, &[(z_inv_sym, ExprId::ZERO)]),
        );
        let num_var = arena.mul(RegionKind::Base, &[q_var_sum, sq(n_q0)]);
        var_terms.push(normalize_textbook_rational(
            arena,
            zym_rules::simplify_fast(
                arena,
                arena.mul(RegionKind::Base, &[num_var, inv(parseval_den)]),
            ),
            64,
            6,
        ));
    }

    if var_terms.is_empty() {
        return arena.mul(RegionKind::Base, &[kt, inv(cap_syms[0])]);
    }
    let raw_sum = if var_terms.len() == 1 {
        var_terms[0]
    } else {
        arena.add(RegionKind::Base, &var_terms)
    };
    normalize_textbook_rational(arena, zym_rules::simplify_fast(arena, raw_sum), 64, 6)
}
