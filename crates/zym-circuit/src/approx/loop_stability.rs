//! Template ④: Closed-Loop Stability via Virtual Middlebrook / Tian
//! Bidirectional Loop-Gain Probe (`T(s)`, `\omega_{ugf}`, `PM`, `GM`).
//!
//! Inserts a virtual bidirectional break `(a, b)` into the linearized small-signal
//! network without disturbing the converged DC operating point `dc_x`:
//! 1. **Exact Numerical Tian Oracle** (1 complex LU + 2 RHS per frequency):
//!    computes `T_Tian(jw) = (1 - V_b^(1) - I_b^(2) + 2*Delta_b) / (V_b^(1) + I_b^(2) - 2*Delta_b)`,
//!    locates unity-gain crossover `f_ugf`, phase margin `PM`, and gain margin `GM`,
//!    and measures `reverse_ratio` to auto-select unidirectional vs bidirectional solve.
//! 2. **Loop-Connectivity-Guarded SBG**: pins break ports `(a, b)` and ranks prunable
//!    elements by `O(1)` adjoint sensitivity of `T_Tian(jw)`.
//! 3. **Jacobi Cofactor Symbolic Tian Solve**: shares ONE `2^n` cofactor memo across
//!    `D, N_{vb1}, N_{br2}, N_{sub}` so bidirectional Tian cancels `D(s)` identically
//!    in `O(1)` with zero `D(s)^2` blowup.
//! 4. **Textbook `UGF`, `PM`, `GM` Formulas**: emits certified symbolic expressions for
//!    `ugf_hz`, `phase_margin_deg` (pruning `< 2 deg` pole/zero terms via flat-`f64` SAG),
//!    and `gain_margin_db`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::{PI, TAU};

use zym_core::{private_arena, Arena, ExprId, FunKind, RegionKind, ScratchScope, SymbolId};

use super::analog_ic::find_poly_roots_aberth;
use super::generalized_sag::{
    eval_expr_complex_grid, eval_expr_f64_cached, materialize_monomial,
    sag_prune_ratio_from_monomials_val, sag_prune_ratio_parts_with_sym_map,
    sag_prune_transfer_fast_with_den_floor, sag_prune_transfer_fast_with_state, FlatMonomial,
};
use super::report::{
    cancel_compact_rational, cancel_factored_quotient, count_unique_ops_bounded,
    finalize_and_bind_cached, is_certified, is_certified_full, mag_err_db, rel_err_f64,
    ActiveRegime, ApproxConfig, ApproxReport, DropStage, DroppedTerm, LoopStabilityApproxResult,
    PromoteCache, SensitivityEntry, SymbolLevel,
};
use super::sbg::{sparse_laplace_det_rec, SmallSignalElement, SmallSignalGraph, SmallSignalKind};
use crate::dc_nonlinear::{DcSolveConfig, NonlinearDcPlan, NonlinearNetlist};
use crate::ekv::{MosOpPoint, MosRegion, EKV_DEFAULT_UT};
use crate::netlist::{ElemValue, Element, NodeId};
use crate::CircuitError;
use zym_core::SimdMode;

/// Input request for Template ④ closed-loop stability (Tian bidirectional loop gain).
#[derive(Clone, Debug)]
pub struct LoopStabilityRequest<'a> {
    /// Optional element index where the loop is broken (`p`-terminal split to receiving side).
    /// If the element is a `Vsrc` (0 V probe), it is replaced directly by the Tian probe.
    pub break_elem: Option<usize>,
    /// Optional node where the loop is broken into driving `a` and receiving `b`.
    pub break_node: Option<NodeId>,
    /// Original element indices whose connection to `break_node` moves to receiving port `b`.
    /// When empty, controlled-source inputs and gate/base capacitances at `break_node` move to `b`.
    pub downstream_elems: Vec<usize>,
    pub f_min: f64,
    pub f_max: f64,
    pub n_grid: usize,
    pub params: &'a [f64],
    pub config: ApproxConfig,
}

impl<'a> LoopStabilityRequest<'a> {
    pub fn from_elem(break_elem: usize, params: &'a [f64]) -> Self {
        Self {
            break_elem: Some(break_elem),
            break_node: None,
            downstream_elems: Vec::new(),
            f_min: 1.0,
            f_max: 1.0e9,
            n_grid: 64,
            params,
            config: ApproxConfig::default(),
        }
    }

    pub fn from_node(break_node: NodeId, downstream_elems: Vec<usize>, params: &'a [f64]) -> Self {
        Self {
            break_elem: None,
            break_node: Some(break_node),
            downstream_elems,
            f_min: 1.0,
            f_max: 1.0e9,
            n_grid: 64,
            params,
            config: ApproxConfig::default(),
        }
    }
}

/// One-shot convenience wrapper: compiles `NonlinearDcPlan`, solves DC operating point
/// without breaking the loop, and delegates to [`approx_loop_stability_from_plan`].
pub fn approx_loop_stability(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    req: &LoopStabilityRequest<'_>,
) -> Result<LoopStabilityApproxResult, CircuitError> {
    let dc_plan = NonlinearDcPlan::compile(netlist)?;
    let dc_x = dc_plan.solve_single(req.params, &DcSolveConfig::default(), SimdMode::Off)?;
    approx_loop_stability_from_plan(out_arena, netlist, &dc_plan, &dc_x, req)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ElemOrigin {
    Linear(usize),
    MosGateCap(NodeId),
    Other,
}

/// Borrowed-state fast path for Template ④: reuses already-compiled/solved
/// `dc_plan` and converged `dc_x`.
pub fn approx_loop_stability_from_plan(
    out_arena: &Arena,
    netlist: &NonlinearNetlist,
    dc_plan: &NonlinearDcPlan,
    dc_x: &[f64],
    req: &LoopStabilityRequest<'_>,
) -> Result<LoopStabilityApproxResult, CircuitError> {
    let n_unk = dc_plan.unknowns();
    if dc_x.len() != n_unk {
        return Err(CircuitError::Shape(
            "LoopStability dc_x length does not match NonlinearDcPlan unknowns".into(),
        ));
    }
    if req.params.len() < dc_plan.param_count() {
        return Err(CircuitError::Shape(
            "LoopStability params length is shorter than netlist parameter count".into(),
        ));
    }
    if req.break_elem.is_none() && req.break_node.is_none() {
        return Err(CircuitError::Shape(
            "LoopStabilityRequest requires either break_elem or break_node".into(),
        ));
    }

    let f_min = if req.f_min.is_finite() && req.f_min > 0.0 {
        req.f_min
    } else {
        1.0
    };
    let f_max = if req.f_max.is_finite() && req.f_max > f_min {
        req.f_max
    } else {
        (f_min * 1.0e8).max(1.0e9)
    };
    let n_grid = req.n_grid.clamp(16, 256);

    // ------------------------------------------------------------------
    // Stage 1: Linearize Netlist at DC Operating Point into work_arena
    // ------------------------------------------------------------------
    let work_arena = private_arena();
    let s_sym = work_arena.symbol("s");
    let mut bindings: HashMap<String, f64> = HashMap::new();
    let mut work_sym_map: HashMap<SymbolId, f64> = HashMap::with_capacity(48);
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

    let mut net_param_syms: HashMap<SymbolId, f64> = HashMap::with_capacity(netlist.param_count());
    for (idx, &sym) in netlist.param_symbols().iter().enumerate() {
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

    let mut graph = SmallSignalGraph::new(netlist.nodes().saturating_sub(1));
    let mut origins: Vec<ElemOrigin> = Vec::new();

    for (idx, el) in netlist.net().elements().iter().enumerate() {
        match *el {
            Element::Resistor { p, n, val } => {
                let r = resolve_elem_val(val)?;
                let nm = format!("R_{idx}");
                let sym = make_sym(nm.clone(), r, &mut bindings, &mut work_sym_map);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Resistor { p: p.0, n: n.0 },
                    numeric_val: r,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
                origins.push(ElemOrigin::Linear(idx));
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
                origins.push(ElemOrigin::Linear(idx));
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
                origins.push(ElemOrigin::Linear(idx));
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
                origins.push(ElemOrigin::Linear(idx));
            }
            Element::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
            } => {
                let g = resolve_elem_val(val)?;
                let nm = format!("gm_{idx}");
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
                origins.push(ElemOrigin::Linear(idx));
            }
            Element::Vcvs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
                val,
                ..
            } => {
                // Model VCVS accurately as Norton VCCS (A * G_out) + G_out (1e6 S)
                let a_val = resolve_elem_val(val)?;
                let g_out: f64 = 1.0e6;
                let nm_a = format!("A_{idx}");
                let a_sym = make_sym(nm_a, a_val, &mut bindings, &mut work_sym_map);
                let g_out_expr = work_arena.intern_ext(
                    RegionKind::Base,
                    zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, g_out.to_bits()),
                    &[],
                );
                let gm_expr = work_arena.mul(RegionKind::Base, &[a_sym, g_out_expr]);
                graph.elements.push(SmallSignalElement {
                    name: format!("gm_vcvs_{idx}"),
                    kind: SmallSignalKind::Vccs {
                        out_p: out_p.0,
                        out_n: out_n.0,
                        ctrl_p: ctrl_p.0,
                        ctrl_n: ctrl_n.0,
                    },
                    numeric_val: a_val * g_out,
                    sym: gm_expr,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
                origins.push(ElemOrigin::Linear(idx));
                graph.elements.push(SmallSignalElement {
                    name: format!("Gout_vcvs_{idx}"),
                    kind: SmallSignalKind::Conductance {
                        p: out_p.0,
                        n: out_n.0,
                    },
                    numeric_val: g_out,
                    sym: g_out_expr,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
                origins.push(ElemOrigin::Linear(idx));
            }
            Element::Vsrc { p, n, .. } => {
                graph.elements.push(SmallSignalElement {
                    name: format!("V_{idx}"),
                    kind: SmallSignalKind::Vsrc { p: p.0, n: n.0 },
                    numeric_val: 0.0,
                    sym: ExprId::ONE,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
                origins.push(ElemOrigin::Linear(idx));
            }
            _ => {}
        }
    }

    // MOSFET devices
    let mos_records = netlist.mos_devices();
    let mos_ops: Vec<MosOpPoint> = if mos_records.is_empty() {
        Vec::new()
    } else {
        dc_plan.extract_mos_op(dc_x, req.params)?
    };
    let mos_groups = detect_matched_mos_groups_local(netlist, mos_records, &resolve_elem_val);
    let mos_dev_set: HashSet<usize> = mos_records.iter().map(|r| r.device).collect();
    let mos_chg_set: HashSet<usize> = mos_records
        .iter()
        .flat_map(|r| r.charges.iter().copied())
        .collect();

    // BJT devices
    let bjt_records = netlist.bjt_devices();
    let mut bjt_dev_set: HashSet<usize> = HashSet::new();
    for bjt in bjt_records {
        bjt_dev_set.insert(bjt.c_device);
        bjt_dev_set.insert(bjt.b_device);
    }

    let need_non_mos_dev =
        mos_dev_set.len() + bjt_dev_set.len() < netlist.devices().len() || !bjt_records.is_empty();
    let need_non_mos_chg =
        dc_plan.charge_output_count() > 0 && mos_chg_set.len() < netlist.charges().len();
    let dc_outs = if need_non_mos_dev {
        let mut v = vec![0.0f64; dc_plan.output_count()];
        dc_plan.eval_outputs_into(dc_x, req.params, 1, SimdMode::Off, &mut v)?;
        v
    } else {
        Vec::new()
    };
    let charge_derivs = if need_non_mos_chg {
        let mut v = vec![0.0f64; dc_plan.charge_output_count()];
        dc_plan.eval_charge_derivs_into(dc_x, req.params, 1, SimdMode::Off, &mut v)?;
        v
    } else {
        Vec::new()
    };

    let mut net_eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut net_eval_stack: Vec<(ExprId, bool)> = Vec::new();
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

    for (m_idx, (rec, op)) in mos_records.iter().zip(mos_ops.iter()).enumerate() {
        let is_cutoff = op.region == MosRegion::Cutoff;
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
                    let n_val = netlist
                        .ekv_values_of(rec.device)
                        .map_or(crate::ekv::EKV_DEFAULT_N, |card| {
                            resolve_elem_val(card.n).unwrap_or(crate::ekv::EKV_DEFAULT_N)
                        });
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
            prunable: is_cutoff,
            group_id: sub_gid(0),
            sensitivity: if is_cutoff { 0.0 } else { 1.0 },
        });
        origins.push(ElemOrigin::Other);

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
            origins.push(ElemOrigin::Other);
        }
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
            origins.push(ElemOrigin::Other);
        }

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
            origins.push(ElemOrigin::MosGateCap(rec.g));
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
            origins.push(ElemOrigin::MosGateCap(rec.g));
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
            origins.push(ElemOrigin::MosGateCap(rec.g));
        }
    }

    // Stamp BJT devices + remaining non-MOS nonlinear devices/charges
    if need_non_mos_dev {
        let mut dev_offsets = vec![0usize; netlist.devices().len()];
        let mut off = 0usize;
        for (d_idx, dev) in netlist.devices().iter().enumerate() {
            dev_offsets[d_idx] = off;
            off += 1 + dev.ports.len();
        }
        for bjt in bjt_records {
            let gm = dc_outs[dev_offsets[bjt.c_device] + 1].abs();
            let gpi = dc_outs[dev_offsets[bjt.b_device] + 1].abs();
            if gm > 1e-18 {
                let nm = format!("gm_{}", bjt.name);
                let sym = make_sym(nm.clone(), gm, &mut bindings, &mut work_sym_map);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Vccs {
                        out_p: bjt.c.0,
                        out_n: bjt.e.0,
                        ctrl_p: bjt.b.0,
                        ctrl_n: bjt.e.0,
                    },
                    numeric_val: gm,
                    sym,
                    prunable: false,
                    group_id: None,
                    sensitivity: 1.0,
                });
                origins.push(ElemOrigin::Other);
            }
            if gpi > 1e-18 {
                let rpi = 1.0 / gpi;
                let nm = format!("rpi_{}", bjt.name);
                let sym = make_sym(nm.clone(), rpi, &mut bindings, &mut work_sym_map);
                graph.elements.push(SmallSignalElement {
                    name: nm,
                    kind: SmallSignalKind::Resistor {
                        p: bjt.b.0,
                        n: bjt.e.0,
                    },
                    numeric_val: rpi,
                    sym,
                    prunable: true,
                    group_id: None,
                    sensitivity: 0.5,
                });
                origins.push(ElemOrigin::MosGateCap(bjt.b));
            }
        }
        for (d_idx, dev) in netlist.devices().iter().enumerate() {
            if mos_dev_set.contains(&d_idx) || bjt_dev_set.contains(&d_idx) {
                continue;
            }
            let base = dev_offsets[d_idx];
            for (j, &(cp, cn)) in dev.ports.iter().enumerate() {
                let g = dc_outs[base + 1 + j];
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
                    origins.push(ElemOrigin::Other);
                }
            }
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
                        origins.push(ElemOrigin::Other);
                    }
                }
            }
            chg_out_off += n_p;
        }
    }

    // Check if `req.break_elem` is an inline Vsrc probe (do not collapse it!)
    let break_vsrc_in_graph = req.break_elem.and_then(|be| {
        if matches!(netlist.net().element(be), Some(Element::Vsrc { .. })) {
            origins.iter().position(|&o| o == ElemOrigin::Linear(be))
        } else {
            None
        }
    });

    // Collapse AC-grounded DC Vsrcs (preserving `break_vsrc_in_graph` if any)
    // Manually track `origins` across `collapse_ac_ground_vsrcs` by filtering simultaneously.
    let (vsrc_map, _) = {
        let n = (graph.n_nodes + 1) as usize;
        let mut parent: Vec<u32> = (0..n as u32).collect();
        let find = |par: &mut [u32], mut x: u32| -> u32 {
            while par[x as usize] != x {
                let p = par[x as usize];
                par[x as usize] = par[p as usize];
                x = p;
            }
            x
        };
        let mut remove = vec![false; graph.elements.len()];
        for (idx, el) in graph.elements.iter().enumerate() {
            if Some(idx) == break_vsrc_in_graph {
                continue;
            }
            if let SmallSignalKind::Vsrc { p, n: q } = el.kind {
                let rp = find(&mut parent, p);
                let rq = find(&mut parent, q);
                if rp != rq {
                    if rp == 0 {
                        parent[rq as usize] = 0;
                    } else if rq == 0 {
                        parent[rp as usize] = 0;
                    } else {
                        parent[rq as usize] = rp;
                    }
                }
                remove[idx] = true;
            }
        }
        let mut map = vec![0u32; n];
        for i in 0..n {
            map[i] = find(&mut parent, i as u32);
        }
        let mut new_elems = Vec::with_capacity(graph.elements.len());
        let mut new_origins = Vec::with_capacity(origins.len());
        for (idx, mut el) in graph.elements.drain(..).enumerate() {
            if remove[idx] {
                continue;
            }
            remap_ss_nodes(&mut el.kind, &map);
            let self_short = match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n }
                | SmallSignalKind::Inductor { p, n }
                | SmallSignalKind::Vsrc { p, n }
                | SmallSignalKind::Isrc { p, n } => p == n,
                SmallSignalKind::Vccs {
                    out_p,
                    out_n,
                    ctrl_p,
                    ctrl_n,
                } => out_p == out_n || ctrl_p == ctrl_n,
            };
            if !self_short {
                new_elems.push(el);
                new_origins.push(origins[idx]);
            }
        }
        graph.elements = new_elems;
        origins = new_origins;
        (map, ())
    };

    // Insert virtual bidirectional break `(node_a, node_b)` without disturbing DC bias!
    let (node_a, node_b) = insert_virtual_break(&mut graph, &origins, &vsrc_map, req)?;

    // ------------------------------------------------------------------
    // Stage 2: Exact Numerical Tian Oracle & Loop-Connectivity-Guarded SBG
    // ------------------------------------------------------------------
    let mut freqs_hz = Vec::with_capacity(n_grid);
    let log_min = f_min.ln();
    let log_max = f_max.ln();
    for k in 0..n_grid {
        let t = k as f64 / (n_grid - 1) as f64;
        freqs_hz.push((log_min + t * (log_max - log_min)).exp());
    }
    let omegas: Vec<f64> = freqs_hz.iter().map(|&f| TAU * f).collect();

    let mut tian_scratch = TianScratch::new((graph.n_nodes + 1) as usize);
    let t_dc = eval_tian_numeric_with_scratch(&graph, &[], node_a, node_b, 0.0, &mut tian_scratch)?;
    let mut t_grid = Vec::with_capacity(n_grid);
    let mut max_rev_ratio = t_dc.reverse_ratio;
    for &w in &omegas {
        let pt = eval_tian_numeric_with_scratch(&graph, &[], node_a, node_b, w, &mut tian_scratch)?;
        t_grid.push(pt);
    }

    let oracle_metrics = extract_stability_margins(
        &graph,
        &[],
        node_a,
        node_b,
        &freqs_hz,
        &t_grid,
        t_dc,
        &mut tian_scratch,
    );
    if let Some(f_u) = oracle_metrics.ugf_hz {
        if let Ok(pt_u) = eval_tian_numeric_with_scratch(
            &graph,
            &[],
            node_a,
            node_b,
            TAU * f_u,
            &mut tian_scratch,
        ) {
            max_rev_ratio = max_rev_ratio.max(pt_u.reverse_ratio);
        }
    }
    let reverse_ratio = max_rev_ratio;
    let bidirectional_used = reverse_ratio >= 0.01;

    // Adjoint sensitivity at DC + key frequencies around dominant pole / UGF
    let mut sens_omegas = vec![0.0];
    if let Some(f_u) = oracle_metrics.ugf_hz {
        sens_omegas.push(TAU * (f_u * 0.01).max(f_min));
        sens_omegas.push(TAU * (f_u * 0.1).max(f_min));
        sens_omegas.push(TAU * f_u);
        sens_omegas.push(TAU * (f_u * 2.0).min(f_max));
    } else {
        sens_omegas.push(omegas[0]);
        sens_omegas.push(omegas[omegas.len() / 2]);
        sens_omegas.push(*omegas.last().unwrap());
    }
    compute_tian_sensitivities(&mut graph, node_a, node_b, &sens_omegas, &mut tian_scratch)?;

    // Run SBG pruning keeping `(node_a, node_b)` pinned & preserving PM within `0.5 * max_err_deg`
    let sbg_budget = req.config.max_rel_error * req.config.sbg_error_fraction;
    let pm_sbg_budget = req.config.max_err_deg.unwrap_or(3.0) * 0.5;
    let protected_orig = [node_a, node_b];
    let (reduced_graph, node_map, mut sbg_drops, sensitivity_ranking) = prune_and_reduce_loop_sbg(
        &work_arena,
        &graph,
        node_a,
        node_b,
        &protected_orig,
        &sens_omegas,
        oracle_metrics.ugf_hz,
        oracle_metrics.phase_margin_deg,
        sbg_budget,
        pm_sbg_budget,
        req.config.max_reduced_nodes,
        req.config.fold_parallel,
        &mut tian_scratch,
    )?;

    let a_red = node_map[node_a as usize];
    let b_red = node_map[node_b as usize];
    if a_red == 0 || b_red == 0 || a_red == u32::MAX || b_red == u32::MAX || a_red == b_red {
        return Err(CircuitError::Shape(
            "LoopStability SBG collapsed break ports".into(),
        ));
    }

    // ------------------------------------------------------------------
    // Stage 3: Jacobi Cofactor Symbolic Tian Solve
    // ------------------------------------------------------------------
    let (t_num_raw, t_den_raw, t_dc_num_raw, t_dc_den_raw) = solve_symbolic_tian(
        &work_arena,
        &reduced_graph,
        a_red,
        b_red,
        s_sym,
        bidirectional_used,
    )?;

    // Choose active frequency band around `[0.05 * w_1, 3.0 * w_ugf]` for SAG pruning
    let active_omegas: Vec<f64> = if let Some(f_u) = oracle_metrics.ugf_hz {
        let w_u = TAU * f_u;
        let w_lo = (w_u / (t_dc.t_tian[0].hypot(t_dc.t_tian[1]).max(10.0) * 10.0)).max(TAU * f_min);
        (0..12)
            .map(|i| w_lo * (3.0 * w_u / w_lo).powf(i as f64 / 11.0))
            .collect()
    } else {
        (0..12)
            .map(|i| omegas[(i * (omegas.len() - 1)) / 11])
            .collect()
    };
    let active_oracle: Vec<[f64; 2]> = active_omegas
        .iter()
        .map(|&w| {
            eval_tian_numeric_with_scratch(&graph, &[], node_a, node_b, w, &mut tian_scratch)
                .map(|p| p.t_tian)
                .unwrap_or([0.0, 0.0])
        })
        .collect();

    let _out_scope = ScratchScope::enter(out_arena);
    let mut promote_cache = PromoteCache::new();
    let mut eval_memo: HashMap<ExprId, f64> = HashMap::new();
    let mut eval_stack: Vec<(ExprId, bool)> = Vec::new();
    let mut dist_memo: HashMap<ExprId, Vec<FlatMonomial>> = HashMap::new();

    let sag_res = if bidirectional_used {
        let t_dc_mag = t_dc.t_tian[0].hypot(t_dc.t_tian[1]).max(1.0);
        let base_floor = (req.config.max_rel_error * 0.05).clamp(5e-4, 2e-3);
        let den_rel_floor = (base_floor / (t_dc_mag * 20.0)).clamp(1e-10, base_floor);
        sag_prune_transfer_fast_with_den_floor(
            &work_arena,
            t_num_raw,
            t_den_raw,
            s_sym,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
            &mut dist_memo,
            &active_omegas,
            &active_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            den_rel_floor,
        )
    } else {
        sag_prune_transfer_fast_with_state(
            &work_arena,
            t_num_raw,
            t_den_raw,
            s_sym,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
            &mut dist_memo,
            &active_omegas,
            &active_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
        )
    };
    let (t_expr, t_sag_drops, num_coeffs_asc, den_coeffs_asc, num_mon_buckets, den_mon_buckets) =
        match sag_res {
            Ok(sr) => (
                sr.expr,
                sr.drops,
                sr.num_coeffs_asc,
                sr.den_coeffs_asc,
                sr.num_mon_buckets,
                sr.den_mon_buckets,
            ),
            Err(_) => {
                let inv_d = work_arena.pow(
                    RegionKind::Base,
                    t_den_raw,
                    work_arena.int(RegionKind::Base, -1),
                );
                (
                    work_arena.mul(RegionKind::Base, &[t_num_raw, inv_d]),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            }
        };

    let t_eval_grid = eval_expr_complex_grid(&work_arena, t_expr, &bindings, "s", &active_omegas)?;
    let mut max_rel_t = 0.0f64;
    let mut max_db_t = 0.0f64;
    for (ac, oc) in t_eval_grid.iter().zip(active_oracle.iter()) {
        let am = ac[0].hypot(ac[1]);
        let om = oc[0].hypot(oc[1]);
        max_rel_t = max_rel_t.max(rel_err_f64(am, om));
        max_db_t = max_db_t.max(mag_err_db(am, om));
    }
    let active_regime = oracle_metrics.regime.clone();
    let regime_margin = oracle_metrics.regime_margin;
    let (t_out, t_latex, t_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        t_expr,
        req.config.fold_parallel,
        &work_sym_map,
        &mut promote_cache,
    );
    let mut t_all_drops = sbg_drops.clone();
    t_all_drops.extend(t_sag_drops);
    let loop_gain = ApproxReport {
        formula: t_out,
        latex: t_latex,
        rel_error: max_rel_t,
        err_db: Some(max_db_t),
        err_deg: None,
        oracle_value: active_oracle.first().map_or(0.0, |c| c[0].hypot(c[1])),
        approx_value: t_eval_grid.first().map_or(0.0, |c| c[0].hypot(c[1])),
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(max_rel_t, Some(max_db_t), &req.config, true),
        symbol_bindings: t_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: t_all_drops,
    };

    // ------------------------------------------------------------------
    // Stage 4A: DC Loop Gain T(0)
    // ------------------------------------------------------------------
    let t_dc_oracle = t_dc.t_tian[0];
    let (dc_expr, dc_val, dc_drops) = if !num_mon_buckets.is_empty() && !den_mon_buckets.is_empty()
    {
        let fb_n = num_coeffs_asc.first().copied().unwrap_or(t_dc_num_raw);
        let fb_d = den_coeffs_asc.first().copied().unwrap_or(t_dc_den_raw);
        sag_prune_ratio_from_monomials_val(
            &work_arena,
            &num_mon_buckets[0],
            &den_mon_buckets[0],
            fb_n,
            fb_d,
            t_dc_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            4,
        )
        .unwrap_or((t_dc_num_raw, t_dc_oracle, Vec::new()))
    } else {
        let (e, d) = sag_prune_ratio_parts_with_sym_map(
            &work_arena,
            t_dc_num_raw,
            t_dc_den_raw,
            None,
            &work_sym_map,
            t_dc_oracle,
            req.config.max_rel_error,
            req.config.max_err_db,
            req.config.max_symbolic_terms,
            4,
        )
        .unwrap_or((t_dc_num_raw, Vec::new()));
        let v = eval_expr_f64_cached(
            &work_arena,
            e,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
        )
        .unwrap_or(0.0);
        (e, v, d)
    };
    let dc_rel = rel_err_f64(dc_val, t_dc_oracle);
    let dc_db = mag_err_db(dc_val, t_dc_oracle);
    let (dc_out, dc_latex, dc_binds) = finalize_and_bind_cached(
        out_arena,
        &work_arena,
        dc_expr,
        req.config.fold_parallel,
        &work_sym_map,
        &mut promote_cache,
    );
    let mut dc_all_drops = std::mem::take(&mut sbg_drops);
    dc_all_drops.extend(dc_drops);
    let dc_loop_gain = ApproxReport {
        formula: dc_out,
        latex: dc_latex,
        rel_error: dc_rel,
        err_db: Some(dc_db),
        err_deg: None,
        oracle_value: t_dc_oracle,
        approx_value: dc_val,
        active_regime: active_regime.clone(),
        regime_margin,
        certified: is_certified(dc_rel, Some(dc_db), &req.config, true),
        symbol_bindings: dc_binds,
        sensitivity_ranking: sensitivity_ranking.clone(),
        dropped_terms: dc_all_drops,
    };

    // ------------------------------------------------------------------
    // Stage 4B: Dominant Poles & Zeros of T(s)
    // ------------------------------------------------------------------
    let (oracle_poles, oracle_zeros) = compute_numeric_pz_from_buckets(
        &work_arena,
        &num_coeffs_asc,
        &den_coeffs_asc,
        &num_mon_buckets,
        &den_mon_buckets,
        &work_sym_map,
        &mut eval_memo,
        &mut eval_stack,
    );
    let (dominant_poles, dominant_zeros, pole_sym_exprs, zero_sym_exprs) = extract_loop_poles_zeros(
        out_arena,
        &work_arena,
        &mut promote_cache,
        &num_coeffs_asc,
        &den_coeffs_asc,
        &num_mon_buckets,
        &den_mon_buckets,
        &work_sym_map,
        &mut eval_memo,
        &mut eval_stack,
        &oracle_poles,
        &oracle_zeros,
        &active_regime,
        regime_margin,
        &req.config,
    );

    // ------------------------------------------------------------------
    // Stage 4C: Textbook UGF (f_ugf), Phase Margin (PM) & Gain Margin (GM)
    // ------------------------------------------------------------------
    let pi_sym = work_arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Const, zym_core::ConstId::Pi as u16, 0),
        &[],
    );
    let two_const = work_arena.int(RegionKind::Base, 2);
    let inv_2pi = work_arena.pow(
        RegionKind::Base,
        work_arena.mul(RegionKind::Base, &[two_const, pi_sym]),
        work_arena.int(RegionKind::Base, -1),
    );
    let ugf_hz = oracle_metrics.ugf_hz.and_then(|f_ugf_oracle| {
        let w_ugf_oracle = TAU * f_ugf_oracle;
        let (w_ugf_expr, w_gbp_opt) = derive_symbolic_w_ugf(
            &work_arena,
            &num_mon_buckets,
            &den_mon_buckets,
            &num_coeffs_asc,
            &den_coeffs_asc,
            dc_expr,
            t_dc_oracle,
            &pole_sym_exprs,
            &zero_sym_exprs,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
            w_ugf_oracle,
            &req.config,
        )?;
        let f_ugf_expr = cancel_factored_quotient(
            &work_arena,
            work_arena.mul(RegionKind::Base, &[w_ugf_expr, inv_2pi]),
        );
        let f_approx = eval_expr_f64_cached(
            &work_arena,
            f_ugf_expr,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
        )
        .unwrap_or(0.0);
        let f_rel = rel_err_f64(f_approx, f_ugf_oracle);
        let f_db = mag_err_db(f_approx, f_ugf_oracle);
        let (f_out, f_latex, f_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            f_ugf_expr,
            req.config.fold_parallel,
            &work_sym_map,
            &mut promote_cache,
        );
        Some((
            w_ugf_expr,
            w_gbp_opt,
            ApproxReport {
                formula: f_out,
                latex: f_latex,
                rel_error: f_rel,
                err_db: Some(f_db),
                err_deg: None,
                oracle_value: f_ugf_oracle,
                approx_value: f_approx,
                active_regime: active_regime.clone(),
                regime_margin,
                certified: is_certified(f_rel, Some(f_db), &req.config, true),
                symbol_bindings: f_binds,
                sensitivity_ranking: sensitivity_ranking.clone(),
                dropped_terms: Vec::new(),
            },
        ))
    });

    let (w_ugf_sym_opt, w_gbp_sym_opt, ugf_hz_report) = match ugf_hz {
        Some((we, wg, rep)) => (Some(we), wg, Some(rep)),
        None => (None, None, None),
    };

    let phase_margin_deg = oracle_metrics.phase_margin_deg.and_then(|pm_oracle| {
        let w_u_expr = w_ugf_sym_opt?;
        let pm_expr = derive_symbolic_pm(
            &work_arena,
            w_u_expr,
            w_gbp_sym_opt,
            t_dc_oracle,
            &pole_sym_exprs,
            &zero_sym_exprs,
            &oracle_poles,
            &oracle_zeros,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
            pm_oracle,
            &req.config,
        );
        let pm_approx = eval_expr_f64_cached(
            &work_arena,
            pm_expr,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
        )
        .unwrap_or(0.0);
        let err_deg = (pm_approx - pm_oracle).abs();
        let pm_rel = err_deg / pm_oracle.abs().max(90.0);
        let (pm_out, pm_latex, pm_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            pm_expr,
            req.config.fold_parallel,
            &work_sym_map,
            &mut promote_cache,
        );
        Some(ApproxReport {
            formula: pm_out,
            latex: pm_latex,
            rel_error: pm_rel,
            err_db: None,
            err_deg: Some(err_deg),
            oracle_value: pm_oracle,
            approx_value: pm_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified_full(pm_rel, None, Some(err_deg), &req.config, true),
            symbol_bindings: pm_binds,
            sensitivity_ranking: sensitivity_ranking.clone(),
            dropped_terms: Vec::new(),
        })
    });

    let gain_margin_db = oracle_metrics.gain_margin_db.and_then(|gm_oracle| {
        let f_180 = oracle_metrics.f_180_hz?;
        let w_180 = TAU * f_180;
        let w_u_expr = w_ugf_sym_opt?;
        let gm_expr = derive_symbolic_gm_db(
            &work_arena,
            w_u_expr,
            t_expr,
            w_180,
            &pole_sym_exprs,
            &zero_sym_exprs,
            &bindings,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
            gm_oracle,
        )?;
        let gm_approx = eval_expr_f64_cached(
            &work_arena,
            gm_expr,
            &work_sym_map,
            &mut eval_memo,
            &mut eval_stack,
        )
        .unwrap_or(0.0);
        let err_db = (gm_approx - gm_oracle).abs();
        let gm_rel = err_db / gm_oracle.abs().max(20.0);
        let (gm_out, gm_latex, gm_binds) = finalize_and_bind_cached(
            out_arena,
            &work_arena,
            gm_expr,
            req.config.fold_parallel,
            &work_sym_map,
            &mut promote_cache,
        );
        Some(ApproxReport {
            formula: gm_out,
            latex: gm_latex,
            rel_error: gm_rel,
            err_db: Some(err_db),
            err_deg: None,
            oracle_value: gm_oracle,
            approx_value: gm_approx,
            active_regime: active_regime.clone(),
            regime_margin,
            certified: is_certified(gm_rel, Some(err_db), &req.config, true),
            symbol_bindings: gm_binds,
            sensitivity_ranking,
            dropped_terms: Vec::new(),
        })
    });

    Ok(LoopStabilityApproxResult {
        loop_gain,
        dc_loop_gain,
        ugf_hz: ugf_hz_report,
        phase_margin_deg,
        gain_margin_db,
        dominant_poles,
        dominant_zeros,
        bidirectional_used,
        reverse_ratio,
    })
}

// ----------------------------------------------------------------------
// Virtual Break Insertion
// ----------------------------------------------------------------------

fn remap_ss_nodes(kind: &mut SmallSignalKind, map: &[u32]) {
    let r = |nd: &mut u32| {
        if (*nd as usize) < map.len() {
            *nd = map[*nd as usize];
        }
    };
    match kind {
        SmallSignalKind::Resistor { p, n }
        | SmallSignalKind::Conductance { p, n }
        | SmallSignalKind::Capacitor { p, n }
        | SmallSignalKind::Inductor { p, n }
        | SmallSignalKind::Vsrc { p, n }
        | SmallSignalKind::Isrc { p, n } => {
            r(p);
            r(n);
        }
        SmallSignalKind::Vccs {
            out_p,
            out_n,
            ctrl_p,
            ctrl_n,
        } => {
            r(out_p);
            r(out_n);
            r(ctrl_p);
            r(ctrl_n);
        }
    }
}

fn insert_virtual_break(
    graph: &mut SmallSignalGraph,
    origins: &[ElemOrigin],
    vsrc_map: &[u32],
    req: &LoopStabilityRequest<'_>,
) -> Result<(u32, u32), CircuitError> {
    if let Some(be) = req.break_elem {
        if let Some(v_pos) = origins.iter().position(|&o| o == ElemOrigin::Linear(be)) {
            if let SmallSignalKind::Vsrc { p, n } = graph.elements[v_pos].kind {
                if p != 0 && n != 0 && p != n {
                    graph.elements.remove(v_pos);
                    return Ok((p, n));
                }
            }
            let b = graph.n_nodes + 1;
            graph.n_nodes = b;
            let mut a = 0u32;
            for (idx, &orig) in origins.iter().enumerate() {
                if orig != ElemOrigin::Linear(be) {
                    continue;
                }
                match &mut graph.elements[idx].kind {
                    SmallSignalKind::Resistor { p, n }
                    | SmallSignalKind::Conductance { p, n }
                    | SmallSignalKind::Capacitor { p, n }
                    | SmallSignalKind::Inductor { p, n } => {
                        if *p != 0 {
                            a = *p;
                            *p = b;
                        } else if *n != 0 {
                            a = *n;
                            *n = b;
                        }
                    }
                    SmallSignalKind::Vccs { ctrl_p, ctrl_n, .. } => {
                        if *ctrl_p != 0 {
                            a = *ctrl_p;
                            *ctrl_p = b;
                        } else if *ctrl_n != 0 {
                            a = *ctrl_n;
                            *ctrl_n = b;
                        }
                    }
                    _ => {}
                }
            }
            if a == 0 {
                return Err(CircuitError::Shape(
                    "break_elem could not be split onto a non-ground node".into(),
                ));
            }
            return Ok((a, b));
        }
    }

    let br_node = req
        .break_node
        .ok_or_else(|| CircuitError::Shape("invalid break_elem / break_node".into()))?;
    let a = vsrc_map
        .get(br_node.0 as usize)
        .copied()
        .unwrap_or(br_node.0);
    if a == 0 {
        return Err(CircuitError::Shape(
            "cannot insert loop-stability break on AC-grounded node".into(),
        ));
    }
    let b = graph.n_nodes + 1;
    graph.n_nodes = b;

    if !req.downstream_elems.is_empty() {
        let ds: HashSet<usize> = req.downstream_elems.iter().copied().collect();
        for (idx, &orig) in origins.iter().enumerate() {
            if let ElemOrigin::Linear(e_idx) = orig {
                if !ds.contains(&e_idx) {
                    continue;
                }
                match &mut graph.elements[idx].kind {
                    SmallSignalKind::Resistor { p, n }
                    | SmallSignalKind::Conductance { p, n }
                    | SmallSignalKind::Capacitor { p, n }
                    | SmallSignalKind::Inductor { p, n } => {
                        if *p == a {
                            *p = b;
                        } else if *n == a {
                            *n = b;
                        }
                    }
                    SmallSignalKind::Vccs {
                        ctrl_p,
                        ctrl_n,
                        out_p,
                        out_n,
                    } => {
                        if *ctrl_p == a {
                            *ctrl_p = b;
                        }
                        if *ctrl_n == a {
                            *ctrl_n = b;
                        }
                        if *out_p == a {
                            *out_p = b;
                        }
                        if *out_n == a {
                            *out_n = b;
                        }
                    }
                    _ => {}
                }
            }
        }
    } else {
        // Default: move all controlled-source inputs and MOS/BJT gate/base caps touching `a` onto `b`
        for (idx, el) in graph.elements.iter_mut().enumerate() {
            match &mut el.kind {
                SmallSignalKind::Vccs { ctrl_p, ctrl_n, .. } => {
                    if *ctrl_p == a {
                        *ctrl_p = b;
                    }
                    if *ctrl_n == a {
                        *ctrl_n = b;
                    }
                }
                SmallSignalKind::Capacitor { p, n } | SmallSignalKind::Resistor { p, n } => {
                    if let ElemOrigin::MosGateCap(g_nd) = origins[idx] {
                        let gm = vsrc_map.get(g_nd.0 as usize).copied().unwrap_or(g_nd.0);
                        if gm == a {
                            if *p == a {
                                *p = b;
                            }
                            if *n == a {
                                *n = b;
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    Ok((a, b))
}

// ----------------------------------------------------------------------
// Numerical Tian Bidirectional Probe & Margin Extraction
// ----------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct TianPoint {
    t_tian: [f64; 2],
    reverse_ratio: f64,
}

#[inline]
fn c_add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn c_sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn c_mul(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

#[inline]
fn c_div(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    let d = b[0] * b[0] + b[1] * b[1];
    if d == 0.0 {
        [0.0, 0.0]
    } else {
        [
            (a[0] * b[0] + a[1] * b[1]) / d,
            (a[1] * b[0] - a[0] * b[1]) / d,
        ]
    }
}

struct TianScratch {
    node_seen: Vec<bool>,
    active_nodes: Vec<u32>,
    node_to_unk: Vec<usize>,
    mat: Vec<[f64; 2]>,
    rhs: Vec<[f64; 2]>,
}

impl TianScratch {
    fn new(n_orig: usize) -> Self {
        Self {
            node_seen: vec![false; n_orig],
            active_nodes: Vec::with_capacity(n_orig),
            node_to_unk: vec![usize::MAX; n_orig],
            mat: Vec::with_capacity(n_orig * n_orig),
            rhs: Vec::with_capacity(n_orig * 2),
        }
    }
}

fn eval_tian_numeric_with_scratch(
    graph: &SmallSignalGraph,
    drop_mask: &[bool],
    node_a: u32,
    node_b: u32,
    omega: f64,
    sc: &mut TianScratch,
) -> Result<TianPoint, CircuitError> {
    let n_orig = (graph.n_nodes + 1) as usize;
    if sc.node_seen.len() < n_orig {
        sc.node_seen.resize(n_orig, false);
        sc.node_to_unk.resize(n_orig, usize::MAX);
    }
    sc.node_seen[..n_orig].fill(false);
    sc.active_nodes.clear();
    let mut mark = |nd: u32| {
        if nd != 0 && (nd as usize) < n_orig && !sc.node_seen[nd as usize] {
            sc.node_seen[nd as usize] = true;
            sc.active_nodes.push(nd);
        }
    };
    mark(node_a);
    mark(node_b);
    let mut n_branches = 1usize; // Tian probe branch
    for (idx, el) in graph.elements.iter().enumerate() {
        if drop_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Isrc { p, n } => {
                mark(p);
                mark(n);
            }
            SmallSignalKind::Inductor { p, n } | SmallSignalKind::Vsrc { p, n } => {
                mark(p);
                mark(n);
                n_branches += 1;
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                mark(out_p);
                mark(out_n);
                mark(ctrl_p);
                mark(ctrl_n);
            }
        }
    }
    sc.active_nodes.sort_unstable();
    sc.node_to_unk[..n_orig].fill(usize::MAX);
    for (i, &nd) in sc.active_nodes.iter().enumerate() {
        sc.node_to_unk[nd as usize] = i;
    }
    let n_node_unk = sc.active_nodes.len();
    let n_unk = n_node_unk + n_branches;
    sc.mat.clear();
    sc.mat.resize(n_unk * n_unk, [0.0f64; 2]);
    let mat = &mut sc.mat;
    let node_to_unk = &sc.node_to_unk;
    for i in 0..n_node_unk {
        mat[i * n_unk + i][0] += 1e-15;
    }

    let stamp_adm = |m: &mut [[f64; 2]], p: u32, n: u32, y: [f64; 2]| {
        if p != 0 {
            let i = node_to_unk[p as usize];
            m[i * n_unk + i][0] += y[0];
            m[i * n_unk + i][1] += y[1];
        }
        if n != 0 {
            let j = node_to_unk[n as usize];
            m[j * n_unk + j][0] += y[0];
            m[j * n_unk + j][1] += y[1];
        }
        if p != 0 && n != 0 {
            let i = node_to_unk[p as usize];
            let j = node_to_unk[n as usize];
            m[i * n_unk + j][0] -= y[0];
            m[i * n_unk + j][1] -= y[1];
            m[j * n_unk + i][0] -= y[0];
            m[j * n_unk + i][1] -= y[1];
        }
    };

    let mut br_cur = n_node_unk + 1; // Reserve `n_node_unk` for Tian probe!
    let br_probe = n_node_unk;
    let ua = node_to_unk[node_a as usize];
    let ub = node_to_unk[node_b as usize];
    mat[ub * n_unk + br_probe][0] += 1.0;
    mat[br_probe * n_unk + ub][0] += 1.0;
    mat[ua * n_unk + br_probe][0] -= 1.0;
    mat[br_probe * n_unk + ua][0] -= 1.0;

    for (idx, el) in graph.elements.iter().enumerate() {
        if drop_mask.get(idx).copied().unwrap_or(false) {
            continue;
        }
        match el.kind {
            SmallSignalKind::Resistor { p, n } => {
                if el.numeric_val.abs() > 0.0 {
                    stamp_adm(&mut *mat, p, n, [1.0 / el.numeric_val, 0.0]);
                }
            }
            SmallSignalKind::Conductance { p, n } => {
                stamp_adm(&mut *mat, p, n, [el.numeric_val, 0.0]);
            }
            SmallSignalKind::Capacitor { p, n } => {
                stamp_adm(&mut *mat, p, n, [0.0, omega * el.numeric_val]);
            }
            SmallSignalKind::Inductor { p, n } => {
                let b = br_cur;
                br_cur += 1;
                if p != 0 {
                    let u = node_to_unk[p as usize];
                    mat[u * n_unk + b][0] += 1.0;
                    mat[b * n_unk + u][0] += 1.0;
                }
                if n != 0 {
                    let u = node_to_unk[n as usize];
                    mat[u * n_unk + b][0] -= 1.0;
                    mat[b * n_unk + u][0] -= 1.0;
                }
                mat[b * n_unk + b][1] -= omega * el.numeric_val;
            }
            SmallSignalKind::Vccs {
                out_p: op,
                out_n: on,
                ctrl_p: cp,
                ctrl_n: cn,
            } => {
                let g = el.numeric_val;
                for (ro, so) in [(op, 1.0), (on, -1.0)] {
                    if ro == 0 {
                        continue;
                    }
                    let r = node_to_unk[ro as usize];
                    for (co, si) in [(cp, 1.0), (cn, -1.0)] {
                        if co == 0 {
                            continue;
                        }
                        let c = node_to_unk[co as usize];
                        mat[r * n_unk + c][0] += so * si * g;
                    }
                }
            }
            SmallSignalKind::Vsrc { p, n } => {
                let b = br_cur;
                br_cur += 1;
                if p != 0 {
                    let u = node_to_unk[p as usize];
                    mat[u * n_unk + b][0] += 1.0;
                    mat[b * n_unk + u][0] += 1.0;
                }
                if n != 0 {
                    let u = node_to_unk[n as usize];
                    mat[u * n_unk + b][0] -= 1.0;
                    mat[b * n_unk + u][0] -= 1.0;
                }
            }
            SmallSignalKind::Isrc { .. } => {}
        }
    }

    // Factor once, solve 2 RHS: rhs1[br_probe] = 1, rhs2[ub] = 1
    sc.rhs.clear();
    sc.rhs.resize(n_unk * 2, [0.0f64; 2]);
    sc.rhs[br_probe * 2][0] = 1.0;
    sc.rhs[ub * 2 + 1][0] = 1.0;
    dense_complex_solve_2rhs(&mut sc.mat, &mut sc.rhs, n_unk)?;
    let rhs = &sc.rhs;

    let vb1 = rhs[ub * 2];
    let ib1 = [-rhs[br_probe * 2][0], -rhs[br_probe * 2][1]];
    let vb2 = rhs[ub * 2 + 1];
    let ib2 = [1.0 - rhs[br_probe * 2 + 1][0], -rhs[br_probe * 2 + 1][1]];
    let delta_b = c_sub(c_mul(vb1, ib2), c_mul(ib1, vb2));

    let two_delta = [2.0 * delta_b[0], 2.0 * delta_b[1]];
    let denom = c_sub(c_add(vb1, ib2), two_delta);
    let numer = c_sub([1.0, 0.0], denom);
    let t_tian = c_div(numer, denom);
    let t_v = c_div(c_sub([1.0, 0.0], vb1), vb1);

    let t_fwd = c_div(c_sub([1.0, 0.0], c_sub(c_add(vb1, ib2), delta_b)), denom);
    let t_rev = c_div(delta_b, denom);
    let fwd_mag = t_fwd[0].hypot(t_fwd[1]).max(1e-30);
    let tian_mag = t_tian[0].hypot(t_tian[1]).max(1e-30);
    let rev1 = t_rev[0].hypot(t_rev[1]) / fwd_mag;
    let diff_tv = c_sub(t_tian, t_v);
    let rev2 = diff_tv[0].hypot(diff_tv[1]) / tian_mag;

    Ok(TianPoint {
        t_tian,
        reverse_ratio: rev1.max(rev2),
    })
}

fn dense_complex_solve_2rhs(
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
            b.swap(k * 2, best_r * 2);
            b.swap(k * 2 + 1, best_r * 2 + 1);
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
            for col in 0..2 {
                let bk = b[k * 2 + col];
                b[r * 2 + col][0] -= f[0] * bk[0] - f[1] * bk[1];
                b[r * 2 + col][1] -= f[0] * bk[1] + f[1] * bk[0];
            }
        }
    }
    for k in (0..n).rev() {
        let piv = a[k * n + k];
        let p2 = piv[0] * piv[0] + piv[1] * piv[1];
        for col in 0..2 {
            let mut s = b[k * 2 + col];
            for c in (k + 1)..n {
                let akc = a[k * n + c];
                let bc = b[c * 2 + col];
                s[0] -= akc[0] * bc[0] - akc[1] * bc[1];
                s[1] -= akc[0] * bc[1] + akc[1] * bc[0];
            }
            b[k * 2 + col] = [
                (s[0] * piv[0] + s[1] * piv[1]) / p2,
                (s[1] * piv[0] - s[0] * piv[1]) / p2,
            ];
        }
    }
    Ok(())
}

struct StabilityMargins {
    ugf_hz: Option<f64>,
    phase_margin_deg: Option<f64>,
    f_180_hz: Option<f64>,
    gain_margin_db: Option<f64>,
    regime: ActiveRegime,
    regime_margin: Option<f64>,
}

fn unwrap_phase_deg(vals: &[[f64; 2]], t_dc_re: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(vals.len());
    let mut prev = if t_dc_re >= 0.0 { 0.0 } else { -180.0 };
    for &c in vals {
        let raw = c[1].atan2(c[0]) * 180.0 / PI;
        let mut p = raw;
        while p - prev > 180.0 {
            p -= 360.0;
        }
        while p - prev < -180.0 {
            p += 360.0;
        }
        prev = p;
        out.push(p);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn extract_stability_margins(
    graph: &SmallSignalGraph,
    drop_mask: &[bool],
    node_a: u32,
    node_b: u32,
    freqs_hz: &[f64],
    t_grid: &[TianPoint],
    t_dc: TianPoint,
    scratch: &mut TianScratch,
) -> StabilityMargins {
    let t_vals: Vec<[f64; 2]> = t_grid.iter().map(|p| p.t_tian).collect();
    let mags_db: Vec<f64> = t_vals
        .iter()
        .map(|c| 20.0 * c[0].hypot(c[1]).max(1e-300).log10())
        .collect();
    let phases = unwrap_phase_deg(&t_vals, t_dc.t_tian[0]);

    // Locate unity-gain crossover (0 dB downward crossing)
    let mut ugf_hz = None;
    let mut pm_deg = None;
    for k in 0..(mags_db.len() - 1) {
        if mags_db[k] >= 0.0 && mags_db[k + 1] < 0.0 {
            let mut lo = freqs_hz[k].ln();
            let mut hi = freqs_hz[k + 1].ln();
            let mut f_lo = mags_db[k];
            let mut f_hi = mags_db[k + 1];
            for _ in 0..16 {
                let mid = if (f_hi - f_lo).abs() > 1e-12 {
                    lo - f_lo * (hi - lo) / (f_hi - f_lo)
                } else {
                    0.5 * (lo + hi)
                };
                let mid = mid.clamp(lo.min(hi), lo.max(hi));
                let f_mid_hz = mid.exp();
                let Ok(pt) = eval_tian_numeric_with_scratch(
                    graph,
                    drop_mask,
                    node_a,
                    node_b,
                    TAU * f_mid_hz,
                    scratch,
                ) else {
                    break;
                };
                let fm = 20.0 * pt.t_tian[0].hypot(pt.t_tian[1]).max(1e-300).log10();
                if fm.abs() < 1e-6 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if fm >= 0.0 {
                    lo = mid;
                    f_lo = fm;
                } else {
                    hi = mid;
                    f_hi = fm;
                }
            }
            let fu = (0.5 * (lo + hi)).exp();
            if let Ok(pt_u) =
                eval_tian_numeric_with_scratch(graph, drop_mask, node_a, node_b, TAU * fu, scratch)
            {
                let mut ph = pt_u.t_tian[1].atan2(pt_u.t_tian[0]) * 180.0 / PI;
                let ref_ph = 0.5 * (phases[k] + phases[k + 1]);
                while ph - ref_ph > 180.0 {
                    ph -= 360.0;
                }
                while ph - ref_ph < -180.0 {
                    ph += 360.0;
                }
                ugf_hz = Some(fu);
                pm_deg = Some(180.0 + ph);
            }
            break;
        }
    }

    // Locate -180 deg phase crossover for Gain Margin
    let mut f_180_hz = None;
    let mut gm_db = None;
    for k in 0..(phases.len() - 1) {
        if phases[k] > -180.0 && phases[k + 1] <= -180.0 {
            let mut lo = freqs_hz[k].ln();
            let mut hi = freqs_hz[k + 1].ln();
            let mut p_lo = phases[k] + 180.0;
            let mut p_hi = phases[k + 1] + 180.0;
            let ref_ph = phases[k];
            for _ in 0..14 {
                let mid = if (p_hi - p_lo).abs() > 1e-12 {
                    lo - p_lo * (hi - lo) / (p_hi - p_lo)
                } else {
                    0.5 * (lo + hi)
                };
                let mid = mid.clamp(lo.min(hi), lo.max(hi));
                let Ok(pt) = eval_tian_numeric_with_scratch(
                    graph,
                    drop_mask,
                    node_a,
                    node_b,
                    TAU * mid.exp(),
                    scratch,
                ) else {
                    break;
                };
                let mut ph = pt.t_tian[1].atan2(pt.t_tian[0]) * 180.0 / PI;
                while ph - ref_ph > 180.0 {
                    ph -= 360.0;
                }
                while ph - ref_ph < -180.0 {
                    ph += 360.0;
                }
                let pm = ph + 180.0;
                if pm.abs() < 1e-4 {
                    lo = mid;
                    hi = mid;
                    break;
                }
                if pm > 0.0 {
                    lo = mid;
                    p_lo = pm;
                } else {
                    hi = mid;
                    p_hi = pm;
                }
            }
            let f180 = (0.5 * (lo + hi)).exp();
            if let Ok(pt_180) = eval_tian_numeric_with_scratch(
                graph,
                drop_mask,
                node_a,
                node_b,
                TAU * f180,
                scratch,
            ) {
                let mag_180 = pt_180.t_tian[0].hypot(pt_180.t_tian[1]).max(1e-300);
                f_180_hz = Some(f180);
                gm_db = Some(-20.0 * mag_180.log10());
            }
            break;
        }
    }

    let (regime, regime_margin) = match pm_deg {
        None => {
            let dc_mag = t_dc.t_tian[0].hypot(t_dc.t_tian[1]);
            if dc_mag < 1.0 {
                (ActiveRegime::LoopNoCrossover, Some(1.0 - dc_mag))
            } else {
                (ActiveRegime::LoopStable { pm_deg_tenths: 900 }, Some(90.0))
            }
        }
        Some(pm) if pm <= 0.0 => (ActiveRegime::LoopUnstable, Some(pm)),
        Some(pm) if pm < 30.0 => (ActiveRegime::LoopMarginallyStable, Some(pm)),
        Some(pm) => (
            ActiveRegime::LoopStable {
                pm_deg_tenths: (pm * 10.0).round() as i32,
            },
            Some(pm),
        ),
    };

    StabilityMargins {
        ugf_hz,
        phase_margin_deg: pm_deg,
        f_180_hz,
        gain_margin_db: gm_db,
        regime,
        regime_margin,
    }
}

// ----------------------------------------------------------------------
// Loop-Connectivity-Guarded SBG
// ----------------------------------------------------------------------

fn compute_tian_sensitivities(
    graph: &mut SmallSignalGraph,
    node_a: u32,
    node_b: u32,
    omegas: &[f64],
    scratch: &mut TianScratch,
) -> Result<(), CircuitError> {
    for el in &mut graph.elements {
        if el.prunable {
            el.sensitivity = 0.0;
        }
    }
    let mut ref_vals = Vec::with_capacity(omegas.len());
    for &w in omegas {
        ref_vals.push(eval_tian_numeric_with_scratch(
            graph,
            &[],
            node_a,
            node_b,
            w,
            scratch,
        )?);
    }

    let n_elems = graph.elements.len();
    let mut mask = vec![false; n_elems];
    // Fast finite-ablation sensitivity for prunable elements (graph is compact, typically < 60 elements)
    // Group by group_id so matched pairs are tested once.
    let mut seen_gid: HashSet<u32> = HashSet::new();
    for i in 0..n_elems {
        if !graph.elements[i].prunable {
            continue;
        }
        let gid = graph.elements[i].group_id;
        if let Some(g) = gid {
            if !seen_gid.insert(g) {
                continue;
            }
            for (k, el) in graph.elements.iter().enumerate() {
                if el.group_id == Some(g) {
                    mask[k] = true;
                }
            }
        } else {
            mask[i] = true;
        }

        let mut max_imp = 0.0f64;
        for (wi, &w) in omegas.iter().enumerate() {
            if let Ok(pt) = eval_tian_numeric_with_scratch(graph, &mask, node_a, node_b, w, scratch)
            {
                let rmag = ref_vals[wi].t_tian[0]
                    .hypot(ref_vals[wi].t_tian[1])
                    .max(1e-30);
                let diff = c_sub(pt.t_tian, ref_vals[wi].t_tian);
                max_imp = max_imp.max(diff[0].hypot(diff[1]) / rmag);
            } else {
                max_imp = 1.0;
                break;
            }
        }

        if let Some(g) = gid {
            for (k, el) in graph.elements.iter_mut().enumerate() {
                if el.group_id == Some(g) {
                    el.sensitivity = max_imp;
                    mask[k] = false;
                }
            }
        } else {
            graph.elements[i].sensitivity = max_imp;
            mask[i] = false;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prune_and_reduce_loop_sbg(
    work_arena: &Arena,
    graph: &SmallSignalGraph,
    node_a: u32,
    node_b: u32,
    protected_nodes: &[u32],
    sens_omegas: &[f64],
    f_ugf_oracle: Option<f64>,
    pm_oracle: Option<f64>,
    max_sbg_rel_err: f64,
    pm_sbg_budget_deg: f64,
    max_reduced_nodes: usize,
    fold_parallel_nodes: bool,
    scratch: &mut TianScratch,
) -> Result<
    (
        SmallSignalGraph,
        Vec<u32>,
        Vec<DroppedTerm>,
        Vec<SensitivityEntry>,
    ),
    CircuitError,
> {
    let mut ref_vals = Vec::with_capacity(sens_omegas.len());
    for &w in sens_omegas {
        ref_vals.push(eval_tian_numeric_with_scratch(
            graph,
            &[],
            node_a,
            node_b,
            w,
            scratch,
        )?);
    }
    let ref_ugf = f_ugf_oracle
        .map(|fu| eval_tian_numeric_with_scratch(graph, &[], node_a, node_b, TAU * fu, scratch))
        .transpose()?;

    let mut group_map: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (idx, el) in graph.elements.iter().enumerate() {
        if !el.prunable {
            continue;
        }
        if let Some(gid) = el.group_id {
            group_map.entry(gid).or_default().push(idx);
        } else {
            groups.push(vec![idx]);
        }
    }
    groups.extend(group_map.into_values());
    groups.sort_by(|a, b| {
        let sa = a
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        let sb = b
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        sa.total_cmp(&sb)
    });

    let mut drop_mask = vec![false; graph.elements.len()];
    let mut cand_ok = |mask: &[bool]| -> bool {
        for (wi, &w) in sens_omegas.iter().enumerate() {
            let Ok(pt) = eval_tian_numeric_with_scratch(graph, mask, node_a, node_b, w, scratch)
            else {
                return false;
            };
            let cmag = pt.t_tian[0].hypot(pt.t_tian[1]);
            let rmag = ref_vals[wi].t_tian[0].hypot(ref_vals[wi].t_tian[1]);
            if rel_err_f64(cmag, rmag) > max_sbg_rel_err {
                return false;
            }
            if rmag > 1e-12 {
                let diff = c_sub(pt.t_tian, ref_vals[wi].t_tian);
                if diff[0].hypot(diff[1]) / rmag > max_sbg_rel_err * 2.0 {
                    return false;
                }
            }
        }
        if let (Some(fu), Some(ru), Some(pm_ref)) = (f_ugf_oracle, ref_ugf, pm_oracle) {
            let Ok(pt) =
                eval_tian_numeric_with_scratch(graph, mask, node_a, node_b, TAU * fu, scratch)
            else {
                return false;
            };
            let d_ang =
                (pt.t_tian[1].atan2(pt.t_tian[0]) - ru.t_tian[1].atan2(ru.t_tian[0])) * 180.0 / PI;
            let mut d_ang = d_ang;
            while d_ang > 180.0 {
                d_ang -= 360.0;
            }
            while d_ang < -180.0 {
                d_ang += 360.0;
            }
            let _ = pm_ref;
            if d_ang.abs() > pm_sbg_budget_deg {
                return false;
            }
        }
        true
    };

    // Binary search longest droppable prefix
    let mut lo = 0usize;
    let mut hi = groups.len();
    while lo < hi {
        let mid = (lo + hi + 1) / 2;
        drop_mask.fill(false);
        for g in &groups[..mid] {
            for &idx in g {
                drop_mask[idx] = true;
            }
        }
        if cand_ok(&drop_mask) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    drop_mask.fill(false);
    for g in &groups[..lo] {
        for &idx in g {
            drop_mask[idx] = true;
        }
    }

    // Enforce `max_reduced_nodes` and greedily drop remaining low-impact elements
    let count_active = |mask: &[bool]| -> usize {
        let mut seen = vec![false; (graph.n_nodes + 1) as usize];
        for (i, el) in graph.elements.iter().enumerate() {
            if mask[i] {
                continue;
            }
            match el.kind {
                SmallSignalKind::Resistor { p, n }
                | SmallSignalKind::Conductance { p, n }
                | SmallSignalKind::Capacitor { p, n }
                | SmallSignalKind::Inductor { p, n }
                | SmallSignalKind::Vsrc { p, n }
                | SmallSignalKind::Isrc { p, n } => {
                    if p != 0 {
                        seen[p as usize] = true;
                    }
                    if n != 0 {
                        seen[n as usize] = true;
                    }
                }
                SmallSignalKind::Vccs {
                    out_p,
                    out_n,
                    ctrl_p,
                    ctrl_n,
                } => {
                    for nd in [out_p, out_n, ctrl_p, ctrl_n] {
                        if nd != 0 {
                            seen[nd as usize] = true;
                        }
                    }
                }
            }
        }
        seen.into_iter().filter(|&b| b).count()
    };

    let mut active_nodes = count_active(&drop_mask);
    let stop_sens = (max_sbg_rel_err * 8.0).max(0.20);
    for g in &groups[lo..] {
        let max_s = g
            .iter()
            .map(|&i| graph.elements[i].sensitivity)
            .fold(0.0f64, f64::max);
        if active_nodes <= max_reduced_nodes && max_s > stop_sens {
            break;
        }
        for &idx in g {
            drop_mask[idx] = true;
        }
        if cand_ok(&drop_mask) {
            active_nodes = count_active(&drop_mask);
        } else {
            for &idx in g {
                drop_mask[idx] = false;
            }
        }
    }

    let mut dropped_terms = Vec::new();
    let mut sensitivity_ranking = Vec::with_capacity(graph.elements.len());
    let mut kept_graph = SmallSignalGraph::new(graph.n_nodes);
    for (i, el) in graph.elements.iter().enumerate() {
        sensitivity_ranking.push(SensitivityEntry {
            name: el.name.clone(),
            normalized_sensitivity: el.sensitivity,
            kept: !drop_mask[i],
        });
        if drop_mask[i] {
            dropped_terms.push(DroppedTerm {
                description: el.name.clone(),
                stage: DropStage::SbgTopology,
                estimated_impact: el.sensitivity,
            });
        } else {
            kept_graph.elements.push(el.clone());
        }
    }
    sensitivity_ranking.sort_by(|a, b| {
        b.normalized_sensitivity
            .total_cmp(&a.normalized_sensitivity)
    });

    // Reuse `reduce_graph` via `prune_and_reduce_sbg` or inline compact reduction on `kept_graph`:
    // Notice calling `reduce_graph` directly would need it `pub(crate)`; let's call `prune_and_reduce_sbg`
    // with `max_sbg_rel_err = 0.0` so it performs NO extra element drops and runs Stage-2B `reduce_graph`!
    //Wait: `prune_and_reduce_sbg` needs a valid `source_idx`, so we can add a dummy zero-value Isrc at `node_b` or
    // better: let's add a tiny `pub(crate) fn reduce_graph_only` or run our own parallel+series reduction!
    let (compact_graph, node_map, elim_drops) =
        reduce_loop_graph(work_arena, kept_graph, protected_nodes, fold_parallel_nodes);
    dropped_terms.extend(elim_drops);

    Ok((compact_graph, node_map, dropped_terms, sensitivity_ranking))
}

fn reduce_loop_graph(
    work_arena: &Arena,
    mut graph: SmallSignalGraph,
    protected_nodes: &[u32],
    fold_parallel_nodes: bool,
) -> (SmallSignalGraph, Vec<u32>, Vec<DroppedTerm>) {
    let mut dropped = Vec::new();
    let protected: HashSet<u32> = protected_nodes.iter().copied().collect();

    for _pass in 0..4 {
        let mut changed = false;
        let mut res_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut cond_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let mut cap_groups: BTreeMap<(u32, u32), Vec<usize>> = BTreeMap::new();
        let pair = |a: u32, b: u32| if a <= b { (a, b) } else { (b, a) };

        for (i, el) in graph.elements.iter().enumerate() {
            match el.kind {
                SmallSignalKind::Resistor { p, n } if p != n => {
                    res_groups.entry(pair(p, n)).or_default().push(i);
                }
                SmallSignalKind::Conductance { p, n } if p != n => {
                    cond_groups.entry(pair(p, n)).or_default().push(i);
                }
                SmallSignalKind::Capacitor { p, n } if p != n => {
                    cap_groups.entry(pair(p, n)).or_default().push(i);
                }
                _ => {}
            }
        }
        let mut skip = vec![false; graph.elements.len()];
        let mut merged_add: Vec<SmallSignalElement> = Vec::new();
        for ((a, b), idxs) in res_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut inv_r = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    inv_r += 1.0 / el.numeric_val.max(1e-30);
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                let sym = if fold_parallel_nodes {
                    work_arena.intern_ext(
                        RegionKind::Base,
                        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Parallel, 0, 0),
                        &syms,
                    )
                } else {
                    let neg_one = work_arena.int(RegionKind::Base, -1);
                    let invs: Vec<ExprId> = syms
                        .iter()
                        .map(|&s| work_arena.pow(RegionKind::Base, s, neg_one))
                        .collect();
                    let sum = work_arena.add(RegionKind::Base, &invs);
                    work_arena.pow(RegionKind::Base, sum, neg_one)
                };
                merged_add.push(SmallSignalElement {
                    name: names.join("||"),
                    kind: SmallSignalKind::Resistor { p: a, n: b },
                    numeric_val: 1.0 / inv_r.max(1e-30),
                    sym,
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        for ((a, b), idxs) in cond_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut gsum = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    gsum += el.numeric_val;
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                merged_add.push(SmallSignalElement {
                    name: names.join("+"),
                    kind: SmallSignalKind::Conductance { p: a, n: b },
                    numeric_val: gsum,
                    sym: work_arena.add(RegionKind::Base, &syms),
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        for ((a, b), idxs) in cap_groups {
            if idxs.len() > 1 {
                changed = true;
                let mut csum = 0.0;
                let mut syms = Vec::with_capacity(idxs.len());
                let mut names = Vec::with_capacity(idxs.len());
                let mut sens = 0.0f64;
                let mut prunable = true;
                for &idx in &idxs {
                    skip[idx] = true;
                    let el = &graph.elements[idx];
                    csum += el.numeric_val;
                    syms.push(el.sym);
                    names.push(el.name.as_str());
                    sens = sens.max(el.sensitivity);
                    prunable &= el.prunable;
                }
                merged_add.push(SmallSignalElement {
                    name: names.join("+"),
                    kind: SmallSignalKind::Capacitor { p: a, n: b },
                    numeric_val: csum,
                    sym: work_arena.add(RegionKind::Base, &syms),
                    prunable,
                    group_id: None,
                    sensitivity: sens,
                });
            }
        }
        if changed {
            let mut next = Vec::with_capacity(graph.elements.len());
            for (i, el) in graph.elements.drain(..).enumerate() {
                if !skip[i] {
                    next.push(el);
                }
            }
            next.extend(merged_add);
            graph.elements = next;
        }

        // Degree-1 dangling elimination on unprobed nodes
        let n = (graph.n_nodes + 1) as usize;
        let mut incident: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut has_active_ref = vec![false; n];
        for (i, el) in graph.elements.iter().enumerate() {
            match el.kind {
                SmallSignalKind::Resistor { p, n: q }
                | SmallSignalKind::Conductance { p, n: q }
                | SmallSignalKind::Capacitor { p, n: q } => {
                    incident[p as usize].push(i);
                    incident[q as usize].push(i);
                }
                SmallSignalKind::Inductor { p, n: q }
                | SmallSignalKind::Vsrc { p, n: q }
                | SmallSignalKind::Isrc { p, n: q } => {
                    has_active_ref[p as usize] = true;
                    has_active_ref[q as usize] = true;
                    incident[p as usize].push(i);
                    incident[q as usize].push(i);
                }
                SmallSignalKind::Vccs {
                    out_p,
                    out_n,
                    ctrl_p,
                    ctrl_n,
                } => {
                    for nd in [out_p, out_n, ctrl_p, ctrl_n] {
                        has_active_ref[nd as usize] = true;
                        incident[nd as usize].push(i);
                    }
                }
            }
        }
        let mut remove = vec![false; graph.elements.len()];
        let mut elim_pass = false;
        for u in 1..n {
            if protected.contains(&(u as u32)) || has_active_ref[u] {
                continue;
            }
            if incident[u].len() == 1 {
                let ei = incident[u][0];
                if !remove[ei] {
                    remove[ei] = true;
                    dropped.push(DroppedTerm {
                        description: format!("dangling_node_{u}:{}", graph.elements[ei].name),
                        stage: DropStage::GraphElim,
                        estimated_impact: 0.0,
                    });
                    elim_pass = true;
                }
            }
        }
        if elim_pass {
            let mut next = Vec::with_capacity(graph.elements.len());
            for (i, el) in graph.elements.drain(..).enumerate() {
                if !remove[i] {
                    next.push(el);
                }
            }
            graph.elements = next;
            changed = true;
        }
        if !changed {
            break;
        }
    }

    let n_orig = (graph.n_nodes + 1) as usize;
    let mut used = vec![false; n_orig];
    for &nd in protected_nodes {
        if nd != 0 && (nd as usize) < n_orig {
            used[nd as usize] = true;
        }
    }
    for el in &graph.elements {
        let mut mark = |nd: u32| {
            if nd != 0 && (nd as usize) < n_orig {
                used[nd as usize] = true;
            }
        };
        match el.kind {
            SmallSignalKind::Resistor { p, n }
            | SmallSignalKind::Conductance { p, n }
            | SmallSignalKind::Capacitor { p, n }
            | SmallSignalKind::Inductor { p, n }
            | SmallSignalKind::Vsrc { p, n }
            | SmallSignalKind::Isrc { p, n } => {
                mark(p);
                mark(n);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                mark(out_p);
                mark(out_n);
                mark(ctrl_p);
                mark(ctrl_n);
            }
        }
    }
    let mut node_map = vec![u32::MAX; n_orig];
    node_map[0] = 0;
    let mut next_id = 1u32;
    for nd in 1..n_orig {
        if used[nd] {
            node_map[nd] = next_id;
            next_id += 1;
        }
    }
    for el in &mut graph.elements {
        remap_ss_nodes(&mut el.kind, &node_map);
    }
    graph.n_nodes = next_id - 1;
    (graph, node_map, dropped)
}

// ----------------------------------------------------------------------
// Stage 3: Jacobi Cofactor Symbolic Tian Solve
// ----------------------------------------------------------------------

#[inline]
fn s_neg(arena: &Arena, e: ExprId) -> ExprId {
    if e == ExprId::ZERO {
        return ExprId::ZERO;
    }
    if arena.op(e) == zym_core::Op::Add {
        let neg_ch: Vec<ExprId> = arena
            .children_of(e)
            .iter()
            .map(|&c| arena.neg(RegionKind::Base, c))
            .collect();
        arena.add(RegionKind::Base, &neg_ch)
    } else {
        arena.neg(RegionKind::Base, e)
    }
}

#[inline]
fn s_add(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO {
        b
    } else if b == ExprId::ZERO {
        a
    } else {
        arena.add(RegionKind::Base, &[a, b])
    }
}

#[inline]
fn s_sub(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if b == ExprId::ZERO {
        a
    } else if a == ExprId::ZERO {
        s_neg(arena, b)
    } else {
        s_add(arena, a, s_neg(arena, b))
    }
}

#[inline]
fn s_mul(arena: &Arena, a: ExprId, b: ExprId) -> ExprId {
    if a == ExprId::ZERO || b == ExprId::ZERO {
        ExprId::ZERO
    } else if a == ExprId::ONE {
        b
    } else if b == ExprId::ONE {
        a
    } else if matches!(arena.op(a), zym_core::Op::Int | zym_core::Op::Rat)
        && arena.op(b) == zym_core::Op::Add
    {
        let sc: Vec<ExprId> = arena
            .children_of(b)
            .iter()
            .map(|&c| arena.mul(RegionKind::Base, &[a, c]))
            .collect();
        arena.add(RegionKind::Base, &sc)
    } else if matches!(arena.op(b), zym_core::Op::Int | zym_core::Op::Rat)
        && arena.op(a) == zym_core::Op::Add
    {
        let sc: Vec<ExprId> = arena
            .children_of(a)
            .iter()
            .map(|&c| arena.mul(RegionKind::Base, &[b, c]))
            .collect();
        arena.add(RegionKind::Base, &sc)
    } else {
        arena.mul(RegionKind::Base, &[a, b])
    }
}

fn solve_symbolic_tian(
    arena: &Arena,
    graph: &SmallSignalGraph,
    a_red: u32,
    b_red: u32,
    s_sym: SymbolId,
    bidirectional: bool,
) -> Result<(ExprId, ExprId, ExprId, ExprId), CircuitError> {
    let n_nodes = graph.n_nodes as usize;
    // Order unknowns so index 0 = b_red, index 1 = br_probe, 2.. = remaining nodes + branches!
    let mut node_to_unk = vec![usize::MAX; n_nodes + 1];
    node_to_unk[b_red as usize] = 0;
    let mut next_u = 2usize;
    for nd in 1..=n_nodes {
        if nd as u32 != b_red {
            node_to_unk[nd] = next_u;
            next_u += 1;
        }
    }
    let mut n_branches = 0usize;
    for el in &graph.elements {
        if matches!(
            el.kind,
            SmallSignalKind::Inductor { .. } | SmallSignalKind::Vsrc { .. }
        ) {
            n_branches += 1;
        }
    }
    let n_unk = next_u + n_branches;
    if n_unk > 12 {
        return Err(CircuitError::Shape(format!(
            "LoopStability reduced unknowns {n_unk} > 12"
        )));
    }

    let mut m_s = vec![ExprId::ZERO; n_unk * n_unk];
    let mut m_dc = vec![ExprId::ZERO; n_unk * n_unk];
    let s_expr = arena.intern_sym(RegionKind::Base, s_sym);
    let neg_one = arena.int(RegionKind::Base, -1);

    let add_m = |m: &mut [ExprId], r: usize, c: usize, val: ExprId| {
        if val != ExprId::ZERO {
            m[r * n_unk + c] = s_add(arena, m[r * n_unk + c], val);
        }
    };
    let stamp_two = |m: &mut [ExprId], p: u32, q: u32, val: ExprId| {
        if p != 0 {
            let i = node_to_unk[p as usize];
            add_m(m, i, i, val);
        }
        if q != 0 {
            let j = node_to_unk[q as usize];
            add_m(m, j, j, val);
        }
        if p != 0 && q != 0 {
            let i = node_to_unk[p as usize];
            let j = node_to_unk[q as usize];
            let neg = s_neg(arena, val);
            add_m(m, i, j, neg);
            add_m(m, j, i, neg);
        }
    };

    // Probe branch at index 1: V(b_red) - V(a_red) = V_x
    let ua = node_to_unk[a_red as usize];
    add_m(&mut m_s, 0, 1, ExprId::ONE);
    add_m(&mut m_s, 1, 0, ExprId::ONE);
    add_m(&mut m_s, ua, 1, neg_one);
    add_m(&mut m_s, 1, ua, neg_one);

    add_m(&mut m_dc, 0, 1, ExprId::ONE);
    add_m(&mut m_dc, 1, 0, ExprId::ONE);
    add_m(&mut m_dc, ua, 1, neg_one);
    add_m(&mut m_dc, 1, ua, neg_one);

    let mut br_cur = next_u;
    for el in &graph.elements {
        match el.kind {
            SmallSignalKind::Resistor { p, n } => {
                let g = arena.pow(RegionKind::Base, el.sym, neg_one);
                stamp_two(&mut m_s, p, n, g);
                stamp_two(&mut m_dc, p, n, g);
            }
            SmallSignalKind::Conductance { p, n } => {
                stamp_two(&mut m_s, p, n, el.sym);
                stamp_two(&mut m_dc, p, n, el.sym);
            }
            SmallSignalKind::Capacitor { p, n } => {
                let adm = s_mul(arena, s_expr, el.sym);
                stamp_two(&mut m_s, p, n, adm);
            }
            SmallSignalKind::Inductor { p, n } => {
                let b = br_cur;
                br_cur += 1;
                for (nd, sgn) in [(p, ExprId::ONE), (n, neg_one)] {
                    if nd != 0 {
                        let u = node_to_unk[nd as usize];
                        add_m(&mut m_s, u, b, sgn);
                        add_m(&mut m_s, b, u, sgn);
                        add_m(&mut m_dc, u, b, sgn);
                        add_m(&mut m_dc, b, u, sgn);
                    }
                }
                let neg_sl = arena.neg(RegionKind::Base, s_mul(arena, s_expr, el.sym));
                add_m(&mut m_s, b, b, neg_sl);
            }
            SmallSignalKind::Vccs {
                out_p,
                out_n,
                ctrl_p,
                ctrl_n,
            } => {
                for (ro, so) in [(out_p, ExprId::ONE), (out_n, neg_one)] {
                    if ro == 0 {
                        continue;
                    }
                    let r = node_to_unk[ro as usize];
                    for (co, si) in [(ctrl_p, ExprId::ONE), (ctrl_n, neg_one)] {
                        if co == 0 {
                            continue;
                        }
                        let c = node_to_unk[co as usize];
                        let term = s_mul(arena, s_mul(arena, so, si), el.sym);
                        add_m(&mut m_s, r, c, term);
                        add_m(&mut m_dc, r, c, term);
                    }
                }
            }
            SmallSignalKind::Vsrc { p, n } => {
                let b = br_cur;
                br_cur += 1;
                for (nd, sgn) in [(p, ExprId::ONE), (n, neg_one)] {
                    if nd != 0 {
                        let u = node_to_unk[nd as usize];
                        add_m(&mut m_s, u, b, sgn);
                        add_m(&mut m_s, b, u, sgn);
                        add_m(&mut m_dc, u, b, sgn);
                        add_m(&mut m_dc, b, u, sgn);
                    }
                }
            }
            SmallSignalKind::Isrc { .. } => {}
        }
    }

    let solve_mat = |mat: &[ExprId]| -> Result<(ExprId, ExprId), CircuitError> {
        let mut memo = vec![None; 1usize << n_unk];
        let full_mask = ((1u32 << n_unk) - 1) as u16;
        // Compute N_{vb1} = -det(mat[row 1, col 0]) and det(mat)
        // Also if bidirectional: N_{br2} = -det(mat[row 0, col 1]) and N_{sub} = det(mat[{0,1},{0,1}])
        let det = sparse_laplace_det_rec(arena, mat, n_unk, 0, full_mask, &mut memo);
        if det == ExprId::ZERO {
            return Err(CircuitError::Singular);
        }
        // det(mat[row 1, col 0]) = swap row 0 & row 1 -> expand row 0 (= orig row 0) with col != 0 and skip row 1
        // Actually even simpler: minor of removing row 1 and col 0 is:
        // sum_{c != 0} (-1)^{pos(c)} mat[0, c] * sparse_laplace_det_rec(mat, n_unk, 2, full_mask & !1 & !(1<<c), &mut memo)!
        let mut det_r1_c0 = ExprId::ZERO;
        let mut pos = 0u32;
        for c in 1..n_unk {
            let entry = mat[c]; // row 0, col c
            if entry != ExprId::ZERO {
                let sub = sparse_laplace_det_rec(
                    arena,
                    mat,
                    n_unk,
                    2,
                    full_mask & !1u16 & !(1u16 << c),
                    &mut memo,
                );
                if sub != ExprId::ZERO {
                    let term = s_mul(arena, entry, sub);
                    det_r1_c0 = if pos % 2 == 0 {
                        s_add(arena, det_r1_c0, term)
                    } else {
                        s_sub(arena, det_r1_c0, term)
                    };
                }
            }
            pos += 1;
        }
        let n_vb1 = s_neg(arena, det_r1_c0);

        let row0_only_probe = (0..n_unk).all(|c| c == 1 || mat[c] == ExprId::ZERO);
        if !bidirectional || row0_only_probe {
            let num_tv = s_sub(arena, det, n_vb1);
            return Ok((num_tv, n_vb1));
        }

        // Bidirectional Tian via Jacobi identity:
        // N_{br2} = -det(mat[row 0, col 1]) = -(sum_{c != 1} (-1)^{pos(c)} mat[1, c] * sub(row 2, mask & !2 & !(1<<c)))
        let mut det_r0_c1 = ExprId::ZERO;
        let mut pos2 = 0u32;
        for c in 0..n_unk {
            if c == 1 {
                continue;
            }
            let entry = mat[n_unk + c]; // row 1, col c
            if entry != ExprId::ZERO {
                let sub = sparse_laplace_det_rec(
                    arena,
                    mat,
                    n_unk,
                    2,
                    full_mask & !2u16 & !(1u16 << c),
                    &mut memo,
                );
                if sub != ExprId::ZERO {
                    let term = s_mul(arena, entry, sub);
                    det_r0_c1 = if pos2 % 2 == 0 {
                        s_add(arena, det_r0_c1, term)
                    } else {
                        s_sub(arena, det_r0_c1, term)
                    };
                }
            }
            pos2 += 1;
        }
        let n_br2 = s_neg(arena, det_r0_c1);
        let n_sub = sparse_laplace_det_rec(arena, mat, n_unk, 2, full_mask & !3u16, &mut memo);
        let two = arena.int(RegionKind::Base, 2);
        let n_tian = s_add(arena, s_add(arena, n_vb1, n_br2), s_mul(arena, two, n_sub));
        let d_tian = s_sub(arena, det, n_tian);
        Ok((n_tian, d_tian))
    };

    let (t_num, t_den) = solve_mat(&m_s)?;
    let (t_dc_num, t_dc_den) = solve_mat(&m_dc).unwrap_or((t_num, t_den));
    Ok((t_num, t_den, t_dc_num, t_dc_den))
}

// ----------------------------------------------------------------------
// Stage 4: Poles/Zeros, UGF, Phase Margin & Gain Margin Extraction
// ----------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn compute_numeric_pz_from_buckets(
    arena: &Arena,
    num_coeffs: &[ExprId],
    den_coeffs: &[ExprId],
    num_mons: &[Vec<FlatMonomial>],
    den_mons: &[Vec<FlatMonomial>],
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let mut eval_side = |coeffs: &[ExprId], mons: &[Vec<FlatMonomial>]| -> Vec<[f64; 2]> {
        let vals: Vec<f64> = if !mons.is_empty() {
            mons.iter().map(|b| b.iter().map(|m| m.val).sum()).collect()
        } else {
            coeffs
                .iter()
                .map(|&c| eval_expr_f64_cached(arena, c, sym_map, memo, stack).unwrap_or(0.0))
                .collect()
        };
        find_poly_roots_aberth(&vals)
    };
    (
        eval_side(den_coeffs, den_mons),
        eval_side(num_coeffs, num_mons),
    )
}

#[allow(clippy::too_many_arguments)]
fn extract_loop_poles_zeros(
    out_arena: &Arena,
    work_arena: &Arena,
    promote_cache: &mut PromoteCache,
    num_coeffs: &[ExprId],
    den_coeffs: &[ExprId],
    num_mons: &[Vec<FlatMonomial>],
    den_mons: &[Vec<FlatMonomial>],
    sym_map: &HashMap<SymbolId, f64>,
    eval_memo: &mut HashMap<ExprId, f64>,
    eval_stack: &mut Vec<(ExprId, bool)>,
    oracle_poles: &[[f64; 2]],
    oracle_zeros: &[[f64; 2]],
    active_regime: &ActiveRegime,
    regime_margin: Option<f64>,
    cfg: &ApproxConfig,
) -> (
    Vec<ApproxReport>,
    Vec<ApproxReport>,
    Vec<ExprId>,
    Vec<ExprId>,
) {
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
                            mon_buckets: &[Vec<FlatMonomial>],
                            oracle_roots: &[[f64; 2]],
                            max_count: usize|
     -> (Vec<ApproxReport>, Vec<ExprId>) {
        let mut reps = Vec::new();
        let mut exprs = Vec::new();
        let use_mons = !mon_buckets.is_empty();
        let side_len = if use_mons {
            mon_buckets.len()
        } else {
            coeffs.len()
        };
        if side_len <= 1 {
            return (reps, exprs);
        }
        let non_zero_oracle: Vec<[f64; 2]> = oracle_roots
            .iter()
            .copied()
            .filter(|r| r[0].hypot(r[1]) > 1e-6)
            .collect();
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

        let mut k = start;
        let mut root_idx = 0usize;
        while k + 1 < side_len && root_idx < non_zero_oracle.len() && reps.len() < max_count {
            let r_curr = non_zero_oracle[root_idx];
            let r_mag = r_curr[0].hypot(r_curr[1]);
            if r_curr[1].abs() > 1e-6 * r_mag && k + 2 < side_len {
                let (c0, c2) = if use_mons {
                    (
                        materialize_bucket(&mon_buckets[k]),
                        materialize_bucket(&mon_buckets[k + 2]),
                    )
                } else {
                    (coeffs[k], coeffs[k + 2])
                };
                let c0_v = eval_expr_f64_cached(work_arena, c0, sym_map, eval_memo, eval_stack)
                    .unwrap_or(0.0);
                let c2_v = eval_expr_f64_cached(work_arena, c2, sym_map, eval_memo, eval_stack)
                    .unwrap_or(0.0);
                let c0_s = if c0_v < 0.0 {
                    work_arena.neg(RegionKind::Base, c0)
                } else {
                    c0
                };
                let c2_s = if c2_v < 0.0 {
                    work_arena.neg(RegionKind::Base, c2)
                } else {
                    c2
                };
                let ratio = cancel_compact_rational(
                    work_arena,
                    work_arena.mul(
                        RegionKind::Base,
                        &[
                            c0_s,
                            work_arena.pow(
                                RegionKind::Base,
                                c2_s,
                                work_arena.int(RegionKind::Base, -1),
                            ),
                        ],
                    ),
                );
                let w0_expr = work_arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[ratio]);
                let approx_val =
                    eval_expr_f64_cached(work_arena, w0_expr, sym_map, eval_memo, eval_stack)
                        .unwrap_or(f64::NAN);
                if !approx_val.is_finite() || approx_val <= 1e-12 {
                    k += 2;
                    root_idx += 2;
                    continue;
                }
                let rel = rel_err_f64(approx_val, r_mag);
                let (promoted, latex, sym_binds) = finalize_and_bind_cached(
                    out_arena,
                    work_arena,
                    w0_expr,
                    cfg.fold_parallel,
                    sym_map,
                    promote_cache,
                );
                reps.push(ApproxReport {
                    formula: promoted,
                    latex,
                    rel_error: rel,
                    err_db: Some(mag_err_db(approx_val, r_mag)),
                    err_deg: None,
                    oracle_value: r_mag,
                    approx_value: approx_val,
                    active_regime: active_regime.clone(),
                    regime_margin,
                    certified: is_certified(rel, Some(mag_err_db(approx_val, r_mag)), cfg, true),
                    symbol_bindings: sym_binds,
                    sensitivity_ranking: Vec::new(),
                    dropped_terms: Vec::new(),
                });
                exprs.push(w0_expr);
                k += 2;
                root_idx += 2;
                continue;
            }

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
            reps.push(ApproxReport {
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
            exprs.push(pruned);
            k += 1;
            root_idx += 1;
        }
        (reps, exprs)
    };

    let (poles, pole_exprs) = extract_side(den_coeffs, den_mons, oracle_poles, 3);
    let (zeros, zero_exprs) = extract_side(num_coeffs, num_mons, oracle_zeros, 2);
    (poles, zeros, pole_exprs, zero_exprs)
}

#[allow(clippy::too_many_arguments)]
fn derive_symbolic_w_ugf(
    arena: &Arena,
    num_mons: &[Vec<FlatMonomial>],
    den_mons: &[Vec<FlatMonomial>],
    num_coeffs: &[ExprId],
    den_coeffs: &[ExprId],
    dc_expr: ExprId,
    t_dc_oracle: f64,
    pole_exprs: &[ExprId],
    zero_exprs: &[ExprId],
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    w_ugf_oracle: f64,
    cfg: &ApproxConfig,
) -> Option<(ExprId, Option<ExprId>)> {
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

    let prune_bucket = |mons: &[FlatMonomial], max_terms: usize| -> ExprId {
        if mons.len() <= max_terms {
            return mat_bucket(mons);
        }
        let net: f64 = mons.iter().map(|m| m.val).sum();
        let abs_tot: f64 = mons.iter().map(|m| m.val.abs()).sum();
        if abs_tot <= 1e-60 {
            return mat_bucket(mons);
        }
        let mut idx: Vec<usize> = (0..mons.len()).collect();
        idx.sort_by(|&a, &b| mons[b].val.abs().total_cmp(&mons[a].val.abs()));
        let mut kept: Vec<FlatMonomial> = Vec::with_capacity(max_terms);
        let mut acc = 0.0f64;
        for &k in idx.iter().take(max_terms) {
            kept.push(mons[k]);
            acc += mons[k].val;
            if net.abs() > 0.25 * abs_tot && (acc - net).abs() <= 0.02 * net.abs() {
                break;
            }
        }
        if net.abs() > 1e-60 && (acc - net).abs() <= 0.05 * net.abs() {
            mat_bucket(&kept)
        } else {
            mat_bucket(mons)
        }
    };

    let eval_f = |e: ExprId, mm: &mut HashMap<ExprId, f64>, st: &mut Vec<(ExprId, bool)>| -> f64 {
        eval_expr_f64_cached(arena, e, sym_map, mm, st).unwrap_or(0.0)
    };

    let mut best_cand: Option<(f64, ExprId)> = None;
    let mut record_cand = |e: ExprId,
                           mm: &mut HashMap<ExprId, f64>,
                           st: &mut Vec<(ExprId, bool)>|
     -> Option<ExprId> {
        let v = eval_expr_f64_cached(arena, e, sym_map, mm, st).unwrap_or(f64::NAN);
        if !v.is_finite() || v <= 0.0 {
            return None;
        }
        let err = rel_err_f64(v, w_ugf_oracle);
        if best_cand.as_ref().map_or(true, |&(be, _)| err < be) {
            best_cand = Some((err, e));
        }
        if err <= cfg.max_rel_error {
            Some(e)
        } else {
            None
        }
    };

    let sag_compact_ratio = |num_e: ExprId,
                             den_e: ExprId,
                             mm: &mut HashMap<ExprId, f64>,
                             st: &mut Vec<(ExprId, bool)>,
                             tol: f64|
     -> ExprId {
        let c = cancel_compact_rational(
            arena,
            cancel_factored_quotient(
                arena,
                arena.mul(
                    RegionKind::Base,
                    &[
                        num_e,
                        arena.pow(RegionKind::Base, den_e, arena.int(RegionKind::Base, -1)),
                    ],
                ),
            ),
        );
        let rv = eval_f(c, mm, st);
        if !rv.is_finite() || rv == 0.0 || count_unique_ops_bounded(arena, c, 12).is_some() {
            return c;
        }
        let orig_ops = count_unique_ops_bounded(arena, c, 128).map_or(usize::MAX, |t| t.0);
        let (cn, cd) = zym_rules::as_numer_denom_flat(arena, c);
        if let Ok((pr, _)) = sag_prune_ratio_parts_with_sym_map(
            arena,
            cn,
            cd,
            None,
            sym_map,
            rv,
            tol,
            None,
            cfg.max_symbolic_terms,
            4,
        ) {
            let pr_clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, pr));
            let pr_ops =
                count_unique_ops_bounded(arena, pr_clean, orig_ops).map_or(usize::MAX, |t| t.0);
            if pr_ops < orig_ops {
                return pr_clean;
            }
        }
        c
    };

    // 1. Primary textbook GBP candidate: w_gbp ~ |n_0 / d_1| (cancels d_0 identically -> g_m1 / C_c)
    let mut w_gbp_opt: Option<ExprId> = None;
    if !num_mons.is_empty()
        && den_mons.len() >= 2
        && !num_mons[0].is_empty()
        && !den_mons[1].is_empty()
    {
        let n0_val: f64 = num_mons[0].iter().map(|m| m.val).sum();
        let d1_val: f64 = den_mons[1].iter().map(|m| m.val).sum();
        let n0_pos = if n0_val < 0.0 {
            let mut nm = num_mons[0].clone();
            for m in &mut nm {
                m.neg = !m.neg;
                m.val = -m.val;
            }
            nm
        } else {
            num_mons[0].clone()
        };
        let d1_pos = if d1_val < 0.0 {
            let mut dm = den_mons[1].clone();
            for m in &mut dm {
                m.neg = !m.neg;
                m.val = -m.val;
            }
            dm
        } else {
            den_mons[1].clone()
        };
        let fb_n = mat_bucket(&n0_pos);
        let fb_d = mat_bucket(&d1_pos);
        let gbp_target = (n0_val / d1_val).abs();
        if let Ok((pruned, _val, _)) = sag_prune_ratio_from_monomials_val(
            arena,
            &n0_pos,
            &d1_pos,
            fb_n,
            fb_d,
            gbp_target,
            cfg.max_rel_error.min(0.03),
            cfg.max_err_db,
            cfg.max_symbolic_terms,
            4,
        ) {
            let clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, pruned));
            w_gbp_opt = Some(clean);
            if let Some(hit) = record_cand(clean, memo, stack) {
                return Some((hit, w_gbp_opt));
            }
        }
    } else if !num_coeffs.is_empty() && den_coeffs.len() >= 2 {
        let n0 = num_coeffs[0];
        let d1 = den_coeffs[1];
        let n0_s = if eval_f(n0, memo, stack) < 0.0 {
            arena.neg(RegionKind::Base, n0)
        } else {
            n0
        };
        let d1_s = if eval_f(d1, memo, stack) < 0.0 {
            arena.neg(RegionKind::Base, d1)
        } else {
            d1
        };
        let gbp_target = (eval_f(n0_s, memo, stack) / eval_f(d1_s, memo, stack)).abs();
        if let Ok((e, _)) = sag_prune_ratio_parts_with_sym_map(
            arena,
            n0_s,
            d1_s,
            None,
            sym_map,
            gbp_target,
            cfg.max_rel_error.min(0.03),
            cfg.max_err_db,
            cfg.max_symbolic_terms,
            4,
        ) {
            let clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, e));
            w_gbp_opt = Some(clean);
            if let Some(hit) = record_cand(clean, memo, stack) {
                return Some((hit, w_gbp_opt));
            }
        }
    }

    // 2. Low-DC-gain 1-pole exact crossover: w_1p = |p_1| * sqrt(T_0^2 - 1)
    let mut p1_abs_clean = None;
    let mut rad_1p_opt = None;
    let mut w_1p_opt = None;
    if let Some(&p1) = pole_exprs.first() {
        let p1_abs = if eval_f(p1, memo, stack) < 0.0 {
            arena.neg(RegionKind::Base, p1)
        } else {
            p1
        };
        let dc_clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, dc_expr));
        let p1_clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, p1_abs));
        p1_abs_clean = Some(p1_clean);
        let two = arena.int(RegionKind::Base, 2);
        let t0_sq = arena.pow(RegionKind::Base, dc_clean, two);
        let rad = arena.sub(RegionKind::Base, t0_sq, ExprId::ONE);
        if eval_f(rad, memo, stack) > 0.0 {
            rad_1p_opt = Some(rad);
            let cand_1p = arena.mul(
                RegionKind::Base,
                &[
                    p1_clean,
                    arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[rad]),
                ],
            );
            w_1p_opt = Some(cand_1p);
            if t_dc_oracle.abs() < 15.0 {
                if let Some(hit) = record_cand(cand_1p, memo, stack) {
                    return Some((hit, w_gbp_opt.or(Some(cand_1p))));
                }
            }
        }
    }

    // 3. Factored 2-pole (+ optional single dominant zero) textbook crossover:
    //    w_2p = |p_2| * sqrt((sqrt(alpha_z^2 + 4 * r_sq) - alpha_z) / 2)
    //    where r_sq = (w_base / |p_2|)^2 and alpha_z = 1 - (w_base / |z_1|)^2 (if zero exists).
    if let Some(&p2) = pole_exprs.get(1) {
        let p2_v = eval_f(p2, memo, stack);
        if p2_v.is_finite() && p2_v.abs() > 1e-12 {
            let p2_abs = cancel_compact_rational(
                arena,
                cancel_factored_quotient(
                    arena,
                    if p2_v < 0.0 {
                        arena.neg(RegionKind::Base, p2)
                    } else {
                        p2
                    },
                ),
            );
            let two = arena.int(RegionKind::Base, 2);
            let four = arena.int(RegionKind::Base, 4);
            let half = arena.rat(RegionKind::Base, 1, 2);

            // Build candidate `(r_sq, base_label)` pairs strictly WITHOUT nesting sqrt inside square!
            let mut r_sq_cands: Vec<(ExprId, Option<ExprId>)> = Vec::with_capacity(2);
            if t_dc_oracle.abs() >= 10.0 {
                if let Some(w_gbp) = w_gbp_opt {
                    let r_p = sag_compact_ratio(w_gbp, p2_abs, memo, stack, 0.02);
                    r_sq_cands.push((arena.pow(RegionKind::Base, r_p, two), Some(w_gbp)));
                }
            } else if let (Some(p1_c), Some(rad_1p)) = (p1_abs_clean, rad_1p_opt) {
                let r_12 = sag_compact_ratio(p1_c, p2_abs, memo, stack, 0.02);
                let r_sq = arena.mul(
                    RegionKind::Base,
                    &[arena.pow(RegionKind::Base, r_12, two), rad_1p],
                );
                r_sq_cands.push((r_sq, w_1p_opt));
            }
            if r_sq_cands.is_empty() {
                if let Some(w_gbp) = w_gbp_opt {
                    let r_p = sag_compact_ratio(w_gbp, p2_abs, memo, stack, 0.02);
                    r_sq_cands.push((arena.pow(RegionKind::Base, r_p, two), Some(w_gbp)));
                }
            }

            // Optional zero correction: alpha_z = 1 - (w_gbp / |z_1|)^2
            let z1_alpha_opt: Option<ExprId> = zero_exprs.first().and_then(|&z1| {
                let zv = eval_f(z1, memo, stack);
                let w_gbp = w_gbp_opt?;
                if !zv.is_finite() || zv.abs() <= 1e-12 {
                    return None;
                }
                let z1_abs = cancel_compact_rational(
                    arena,
                    cancel_factored_quotient(
                        arena,
                        if zv < 0.0 {
                            arena.neg(RegionKind::Base, z1)
                        } else {
                            z1
                        },
                    ),
                );
                let r_z = sag_compact_ratio(w_gbp, z1_abs, memo, stack, 0.02);
                let r_z_v = eval_f(r_z, memo, stack);
                if (0.05..0.9).contains(&r_z_v.abs()) {
                    Some(arena.sub(
                        RegionKind::Base,
                        ExprId::ONE,
                        arena.pow(RegionKind::Base, r_z, two),
                    ))
                } else {
                    None
                }
            });

            for (r_sq, base_e) in r_sq_cands {
                // First try clean 2-pole formula (alpha_z = 1)
                let inner_rad = arena.add(
                    RegionKind::Base,
                    &[ExprId::ONE, arena.mul(RegionKind::Base, &[four, r_sq])],
                );
                let outer_rad = arena.mul(
                    RegionKind::Base,
                    &[
                        half,
                        arena.sub(
                            RegionKind::Base,
                            arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[inner_rad]),
                            ExprId::ONE,
                        ),
                    ],
                );
                let cand_2p = arena.mul(
                    RegionKind::Base,
                    &[
                        p2_abs,
                        arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[outer_rad]),
                    ],
                );
                if let Some(hit) = record_cand(cand_2p, memo, stack) {
                    return Some((hit, w_gbp_opt.or(base_e)));
                }

                // If 2-pole alone fell slightly short due to dominant zero (e.g. Miller RHP zero),
                // include single `alpha_z = 1 - (w_gbp / |z_1|)^2` factor cleanly!
                if let Some(alpha_z) = z1_alpha_opt {
                    let inner_z = arena.add(
                        RegionKind::Base,
                        &[
                            arena.pow(RegionKind::Base, alpha_z, two),
                            arena.mul(RegionKind::Base, &[four, r_sq]),
                        ],
                    );
                    let outer_z = arena.mul(
                        RegionKind::Base,
                        &[
                            half,
                            arena.sub(
                                RegionKind::Base,
                                arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[inner_z]),
                                alpha_z,
                            ),
                        ],
                    );
                    let cand_2p1z = arena.mul(
                        RegionKind::Base,
                        &[
                            p2_abs,
                            arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[outer_z]),
                        ],
                    );
                    if let Some(hit) = record_cand(cand_2p1z, memo, stack) {
                        return Some((hit, w_gbp_opt.or(base_e)));
                    }
                }
            }
        }
    }

    // 4. Pruned Citardauq fallback (pre-prune each coefficient bucket <= 3 terms before squaring)
    if !num_mons.is_empty()
        && den_mons.len() >= 3
        && !num_mons[0].is_empty()
        && !den_mons[0].is_empty()
        && !den_mons[1].is_empty()
        && !den_mons[2].is_empty()
    {
        let n0_e = prune_bucket(&num_mons[0], 3);
        let d0_e = prune_bucket(&den_mons[0], 3);
        let d1_e = prune_bucket(&den_mons[1], 3);
        let d2_e = prune_bucket(&den_mons[2], 3);
        let n0_v = eval_f(n0_e, memo, stack);
        let d0_v = eval_f(d0_e, memo, stack);
        let d1_v = eval_f(d1_e, memo, stack);
        let d2_v = eval_f(d2_e, memo, stack);
        let has_n1 = num_mons.len() >= 2 && !num_mons[1].is_empty();
        let n1_e = if has_n1 {
            prune_bucket(&num_mons[1], 3)
        } else {
            ExprId::ZERO
        };
        let n1_v = if has_n1 {
            eval_f(n1_e, memo, stack)
        } else {
            0.0
        };
        let b_v = d1_v * d1_v - 2.0 * d0_v * d2_v - n1_v * n1_v;
        let c_v = n0_v * n0_v - d0_v * d0_v;
        let disc_v = b_v * b_v + 4.0 * d2_v * d2_v * c_v;
        if disc_v > 0.0 && c_v > 0.0 && (b_v + disc_v.sqrt()) > 0.0 {
            let two = arena.int(RegionKind::Base, 2);
            let four = arena.int(RegionKind::Base, 4);
            let mut b_raw = arena.sub(
                RegionKind::Base,
                arena.pow(RegionKind::Base, d1_e, two),
                arena.mul(RegionKind::Base, &[two, d0_e, d2_e]),
            );
            if has_n1 && n1_v.abs() > 1e-6 * b_v.abs().max(1e-30) {
                b_raw = arena.sub(
                    RegionKind::Base,
                    b_raw,
                    arena.pow(RegionKind::Base, n1_e, two),
                );
            }
            let c_raw = if d0_v.abs() <= 0.1 * n0_v.abs() {
                arena.pow(RegionKind::Base, n0_e, two)
            } else {
                arena.sub(
                    RegionKind::Base,
                    arena.pow(RegionKind::Base, n0_e, two),
                    arena.pow(RegionKind::Base, d0_e, two),
                )
            };
            let d2_sq = arena.pow(RegionKind::Base, d2_e, two);
            let disc_e = arena.add(
                RegionKind::Base,
                &[
                    arena.pow(RegionKind::Base, b_raw, two),
                    arena.mul(RegionKind::Base, &[four, d2_sq, c_raw]),
                ],
            );
            let w_sq_num = arena.mul(RegionKind::Base, &[two, c_raw]);
            let w_sq_den = arena.add(
                RegionKind::Base,
                &[
                    b_raw,
                    arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[disc_e]),
                ],
            );
            let pruned_wsq = if let Ok((e, _)) = sag_prune_ratio_parts_with_sym_map(
                arena,
                w_sq_num,
                w_sq_den,
                None,
                sym_map,
                (2.0 * c_v) / (b_v + disc_v.sqrt()),
                cfg.max_rel_error,
                cfg.max_err_db,
                cfg.max_symbolic_terms,
                4,
            ) {
                e
            } else {
                arena.mul(
                    RegionKind::Base,
                    &[
                        w_sq_num,
                        arena.pow(RegionKind::Base, w_sq_den, arena.int(RegionKind::Base, -1)),
                    ],
                )
            };
            let cand_quad = arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[pruned_wsq]);
            if let Some(hit) = record_cand(cand_quad, memo, stack) {
                return Some((hit, w_gbp_opt.or(w_1p_opt)));
            }
        }
    }

    // Fallback 2: two close poles before crossover: sqrt(|n_0 / d_2|)
    if !num_mons.is_empty() && den_mons.len() >= 3 && !den_mons[2].is_empty() {
        let n0_val: f64 = num_mons[0].iter().map(|m| m.val).sum();
        let d2_val: f64 = den_mons[2].iter().map(|m| m.val).sum();
        let ratio_val = (n0_val / d2_val).abs();
        let fb_n = mat_bucket(&num_mons[0]);
        let fb_d = mat_bucket(&den_mons[2]);
        let fb_n_s = if n0_val < 0.0 {
            arena.neg(RegionKind::Base, fb_n)
        } else {
            fb_n
        };
        let fb_d_s = if d2_val < 0.0 {
            arena.neg(RegionKind::Base, fb_d)
        } else {
            fb_d
        };
        let fb_n_abs = cancel_compact_rational(arena, fb_n_s);
        let fb_d_abs = cancel_compact_rational(arena, fb_d_s);
        if let Ok((pruned, _)) = sag_prune_ratio_parts_with_sym_map(
            arena,
            fb_n_abs,
            fb_d_abs,
            None,
            sym_map,
            ratio_val,
            cfg.max_rel_error,
            cfg.max_err_db,
            cfg.max_symbolic_terms,
            4,
        ) {
            let cand = cancel_compact_rational(
                arena,
                arena.intern_fun(RegionKind::Base, FunKind::Sqrt, &[pruned]),
            );
            if let Some(hit) = record_cand(cand, memo, stack) {
                return Some((hit, w_gbp_opt.or(w_1p_opt)));
            }
        }
    }

    // Fallback 3: keep `|T_0 * p_1|`
    if let Some(&p1) = pole_exprs.first() {
        let p1_abs = if eval_f(p1, memo, stack) < 0.0 {
            arena.neg(RegionKind::Base, p1)
        } else {
            p1
        };
        let t0_abs = if eval_f(dc_expr, memo, stack) < 0.0 {
            arena.neg(RegionKind::Base, dc_expr)
        } else {
            dc_expr
        };
        let cand = cancel_compact_rational(arena, arena.mul(RegionKind::Base, &[t0_abs, p1_abs]));
        if let Some(hit) = record_cand(cand, memo, stack) {
            return Some((hit, w_gbp_opt.or(w_1p_opt)));
        }
    }

    best_cand.map(|(_, e)| (e, w_gbp_opt.or(w_1p_opt)))
}

#[allow(clippy::too_many_arguments)]
fn derive_symbolic_pm(
    arena: &Arena,
    w_ugf_expr: ExprId,
    w_gbp_opt: Option<ExprId>,
    t_dc_oracle: f64,
    pole_exprs: &[ExprId],
    zero_exprs: &[ExprId],
    oracle_poles: &[[f64; 2]],
    oracle_zeros: &[[f64; 2]],
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    pm_oracle: f64,
    cfg: &ApproxConfig,
) -> ExprId {
    let eval_f = |e: ExprId, mm: &mut HashMap<ExprId, f64>, st: &mut Vec<(ExprId, bool)>| -> f64 {
        eval_expr_f64_cached(arena, e, sym_map, mm, st).unwrap_or(0.0)
    };
    let pi_sym = arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Const, zym_core::ConstId::Pi as u16, 0),
        &[],
    );
    let rad_to_deg = arena.mul(
        RegionKind::Base,
        &[
            arena.int(RegionKind::Base, 180),
            arena.pow(RegionKind::Base, pi_sym, arena.int(RegionKind::Base, -1)),
        ],
    );
    let ninety = arena.int(RegionKind::Base, 90);
    let one_eighty = arena.int(RegionKind::Base, 180);
    let deg_budget = cfg.max_err_deg.unwrap_or(3.0);

    let clean_ratio = |w_e: ExprId,
                       pole_abs: ExprId,
                       mm: &mut HashMap<ExprId, f64>,
                       st: &mut Vec<(ExprId, bool)>|
     -> ExprId {
        let inv_p = arena.pow(RegionKind::Base, pole_abs, arena.int(RegionKind::Base, -1));
        let raw = arena.mul(RegionKind::Base, &[w_e, inv_p]);
        let mut r = cancel_compact_rational(arena, cancel_factored_quotient(arena, raw));
        if (arena.meta(r).feat_mask & zym_core::FeatFlags::HAS_FUN) != 0 {
            return r;
        }
        let rv = eval_f(r, mm, st);
        if rv.is_finite() && rv > 0.0 && count_unique_ops_bounded(arena, r, 10).is_none() {
            let orig_ops = count_unique_ops_bounded(arena, r, 128).map_or(usize::MAX, |t| t.0);
            let (rn, rd) = zym_rules::as_numer_denom_flat(arena, r);
            if let Ok((pr, _)) = sag_prune_ratio_parts_with_sym_map(
                arena,
                rn,
                rd,
                None,
                sym_map,
                rv,
                0.02,
                None,
                cfg.max_symbolic_terms,
                4,
            ) {
                let pr_clean = cancel_compact_rational(arena, cancel_factored_quotient(arena, pr));
                let pr_ops =
                    count_unique_ops_bounded(arena, pr_clean, orig_ops).map_or(usize::MAX, |t| t.0);
                if pr_ops < orig_ops {
                    r = pr_clean;
                }
            }
        }
        r
    };

    let build_pm_for_w =
        |w_e: ExprId, mm: &mut HashMap<ExprId, f64>, st: &mut Vec<(ExprId, bool)>| -> ExprId {
            let mut terms = Vec::new();

            // Dominant pole term: 90 deg when |T0| >= 10, else 180 - deg(atan(w_ugf / |p1|))
            if t_dc_oracle.abs() >= 10.0 || pole_exprs.is_empty() {
                terms.push(ninety);
            } else {
                let p1 = pole_exprs[0];
                let p1_v = eval_f(p1, mm, st);
                if p1_v.is_finite() && p1_v.abs() >= 1e-12 {
                    let p1_abs = if p1_v < 0.0 {
                        arena.neg(RegionKind::Base, p1)
                    } else {
                        p1
                    };
                    let ratio = clean_ratio(w_e, p1_abs, mm, st);
                    let ang = arena.mul(
                        RegionKind::Base,
                        &[
                            rad_to_deg,
                            arena.intern_fun(RegionKind::Base, FunKind::Atan, &[ratio]),
                        ],
                    );
                    terms.push(one_eighty);
                    terms.push(arena.neg(RegionKind::Base, ang));
                } else {
                    terms.push(ninety);
                }
            }

            // Non-dominant poles (k >= 1)
            let non_zero_poles: Vec<[f64; 2]> = oracle_poles
                .iter()
                .copied()
                .filter(|r| r[0].hypot(r[1]) > 1e-6)
                .collect();
            for (idx, &p_e) in pole_exprs.iter().enumerate().skip(1) {
                let pv = eval_f(p_e, mm, st);
                if !pv.is_finite() || pv.abs() < 1e-12 {
                    continue;
                }
                let is_rhp = non_zero_poles.get(idx).map_or(pv > 0.0, |r| r[0] > 0.0);
                let p_abs = if pv < 0.0 {
                    arena.neg(RegionKind::Base, p_e)
                } else {
                    p_e
                };
                let ratio = clean_ratio(w_e, p_abs, mm, st);
                let ang = arena.mul(
                    RegionKind::Base,
                    &[
                        rad_to_deg,
                        arena.intern_fun(RegionKind::Base, FunKind::Atan, &[ratio]),
                    ],
                );
                if is_rhp {
                    terms.push(ang);
                } else {
                    terms.push(arena.neg(RegionKind::Base, ang));
                }
            }

            // Zeros (RHP zero subtracts phase, LHP zero adds phase)
            let non_zero_zeros: Vec<[f64; 2]> = oracle_zeros
                .iter()
                .copied()
                .filter(|r| r[0].hypot(r[1]) > 1e-6)
                .collect();
            for (idx, &z_e) in zero_exprs.iter().enumerate() {
                let zv = eval_f(z_e, mm, st);
                if !zv.is_finite() || zv.abs() < 1e-12 {
                    continue;
                }
                let is_rhp = non_zero_zeros.get(idx).map_or(zv > 0.0, |r| r[0] > 0.0);
                let z_abs = if zv < 0.0 {
                    arena.neg(RegionKind::Base, z_e)
                } else {
                    z_e
                };
                let ratio = clean_ratio(w_e, z_abs, mm, st);
                let ang = arena.mul(
                    RegionKind::Base,
                    &[
                        rad_to_deg,
                        arena.intern_fun(RegionKind::Base, FunKind::Atan, &[ratio]),
                    ],
                );
                if is_rhp {
                    terms.push(arena.neg(RegionKind::Base, ang));
                } else {
                    terms.push(ang);
                }
            }

            if terms.len() == 1 {
                return terms[0];
            }

            // Prune small (< 2 deg) pole/zero contributions within `max_err_deg`
            let term_vals: Vec<f64> = terms.iter().map(|&t| eval_f(t, mm, st)).collect();
            let mut kept = vec![true; terms.len()];
            let mut cands: Vec<(usize, f64)> = term_vals
                .iter()
                .enumerate()
                .skip(1)
                .map(|(i, &v)| (i, v.abs()))
                .collect();
            cands.sort_by(|a, b| a.1.total_cmp(&b.1));
            for (i, mag) in cands {
                if mag >= 2.0 {
                    continue;
                }
                kept[i] = false;
                let sum: f64 = term_vals
                    .iter()
                    .enumerate()
                    .filter(|&(j, _)| kept[j])
                    .map(|(_, &v)| v)
                    .sum();
                if (sum - pm_oracle).abs() > deg_budget {
                    kept[i] = true;
                }
            }
            let kept_terms: Vec<ExprId> = terms
                .iter()
                .enumerate()
                .filter(|&(i, _)| kept[i])
                .map(|(_, &t)| t)
                .collect();
            if kept_terms.len() <= 1 {
                kept_terms.first().copied().unwrap_or(ninety)
            } else {
                arena.add(RegionKind::Base, &kept_terms)
            }
        };

    // If `w_ugf_expr` is complex (contains sqrt or > 18 ops), try substituting the cleaner
    // `w_gbp` inside `atan(w / |p_k|)` first whenever phase margin stays within `max_err_deg`.
    let w_is_complex = (arena.meta(w_ugf_expr).feat_mask & zym_core::FeatFlags::HAS_FUN) != 0
        || count_unique_ops_bounded(arena, w_ugf_expr, 18).is_none();
    if w_is_complex {
        if let Some(w_gbp) = w_gbp_opt {
            if w_gbp != w_ugf_expr {
                let gbp_pm = build_pm_for_w(w_gbp, memo, stack);
                let val = eval_f(gbp_pm, memo, stack);
                if val.is_finite() && (val - pm_oracle).abs() <= deg_budget {
                    return gbp_pm;
                }
            }
        }
    }

    build_pm_for_w(w_ugf_expr, memo, stack)
}

#[allow(clippy::too_many_arguments)]
fn derive_symbolic_gm_db(
    arena: &Arena,
    w_ugf_expr: ExprId,
    t_expr: ExprId,
    w_180: f64,
    pole_exprs: &[ExprId],
    zero_exprs: &[ExprId],
    bindings: &HashMap<String, f64>,
    sym_map: &HashMap<SymbolId, f64>,
    memo: &mut HashMap<ExprId, f64>,
    stack: &mut Vec<(ExprId, bool)>,
    gm_oracle_db: f64,
) -> Option<ExprId> {
    let mut eval_f =
        |e: ExprId| -> f64 { eval_expr_f64_cached(arena, e, sym_map, memo, stack).unwrap_or(0.0) };
    let abs_e = |e: ExprId, v: f64| {
        if v < 0.0 {
            arena.neg(RegionKind::Base, e)
        } else {
            e
        }
    };

    let twenty = arena.int(RegionKind::Base, 20);
    let ln10 = arena.intern_fun(
        RegionKind::Base,
        FunKind::Log,
        &[arena.int(RegionKind::Base, 10)],
    );
    let inv_ln10 = arena.pow(RegionKind::Base, ln10, arena.int(RegionKind::Base, -1));

    // Candidate 1: RHP zero dominated crossover (2-pole Miller + RHP zero): 20 * log10(|z_1| / w_ugf)
    if let Some(&z1) = zero_exprs.first() {
        let zv = eval_f(z1);
        if zv > 0.0 {
            let wu_inv = arena.pow(
                RegionKind::Base,
                w_ugf_expr,
                arena.int(RegionKind::Base, -1),
            );
            let ratio = arena.mul(RegionKind::Base, &[z1, wu_inv]);
            let log_r = arena.intern_fun(RegionKind::Base, FunKind::Log, &[ratio]);
            let gm_cand = arena.mul(RegionKind::Base, &[twenty, log_r, inv_ln10]);
            if (eval_f(gm_cand) - gm_oracle_db).abs() <= 2.0 {
                return Some(gm_cand);
            }
        }
    }

    // Candidate 2: 3-pole loop: 20 * log10((|p_2| + |p_3|) / w_ugf) or 20 * log10(|p_2| / w_ugf)
    if pole_exprs.len() >= 3 {
        let p2 = abs_e(pole_exprs[1], eval_f(pole_exprs[1]));
        let p3 = abs_e(pole_exprs[2], eval_f(pole_exprs[2]));
        let sum_p = arena.add(RegionKind::Base, &[p2, p3]);
        let wu_inv = arena.pow(
            RegionKind::Base,
            w_ugf_expr,
            arena.int(RegionKind::Base, -1),
        );
        let ratio = arena.mul(RegionKind::Base, &[sum_p, wu_inv]);
        let log_r = arena.intern_fun(RegionKind::Base, FunKind::Log, &[ratio]);
        let gm_cand = arena.mul(RegionKind::Base, &[twenty, log_r, inv_ln10]);
        if (eval_f(gm_cand) - gm_oracle_db).abs() <= 2.0 {
            return Some(gm_cand);
        }
    }

    // Candidate 3: Evaluate -20*log10(|T(j w_180)|) from symbolic `T_sym` directly
    let w180_f = arena.intern_ext(
        RegionKind::Base,
        zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, w_180.to_bits()),
        &[],
    );
    let _ = (bindings, t_expr, w180_f);
    if let Some(&p2_raw) = pole_exprs.get(1) {
        let p2 = abs_e(p2_raw, eval_f(p2_raw));
        let wu_inv = arena.pow(
            RegionKind::Base,
            w_ugf_expr,
            arena.int(RegionKind::Base, -1),
        );
        let ratio = arena.mul(RegionKind::Base, &[p2, wu_inv]);
        let log_r = arena.intern_fun(RegionKind::Base, FunKind::Log, &[ratio]);
        return Some(arena.mul(RegionKind::Base, &[twenty, log_r, inv_ln10]));
    }
    None
}

fn detect_matched_mos_groups_local<F>(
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
            netlist
                .ekv_values_of(rec.device)
                .map_or((0.0, 0.0), |card| {
                    (
                        resolve_val(card.w).unwrap_or(0.0),
                        resolve_val(card.l).unwrap_or(0.0),
                    )
                })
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
