//! Numerical-Guided Textbook Symbolic Approximation Engine (Batch A1).
//!
//! Never expands full-circuit symbolic equations before pruning:
//! 1. **Numerical Oracle & `O(1)` Adjoint Sensitivity** — extracts exact operating-point,
//!    noise, mismatch, Floquet/PSS, PPV, or HB/3-jet sensitivities;
//! 2. **Topology-Level SBG Pre-Pruning** — sensitivity-ordered binary-prefix pruning
//!    guarded by Union-Find connectivity and fast dense LU;
//! 3. **Graph Pre-Elimination & Single Symbolic Solve** — folds parallel branches
//!    (`ExtKind::Parallel`), collapses degree-1/2 passive nodes, and executes a single
//!    symbolic transpose solve inside a temporary `private_arena()`;
//! 4. **Generalized Flat-`f64` SAG + `fold_parallel()` + Full Oracle Certification** —
//!    prunes low-impact terms in flat `f64` arithmetic, formats LaTeX via `zym-syntax`,
//!    promotes the final expression into caller `out_arena`, and certifies against the
//!    unpruned nonlinear numerical Oracle.

pub mod analog_ic;
pub(crate) mod generalized_sag;
pub mod lbfgsb;
pub mod loop_stability;
pub mod power_ssa;
pub mod report;
pub mod rf_osc;
pub(crate) mod sbg;
pub mod sizing;
pub mod switched_cap;

pub use analog_ic::{approx_analog_ic, approx_analog_ic_from_plans, AnalogIcRequest};
pub use lbfgsb::{
    minimize_box, minimize_with_workspace, minimize_with_workspace_into, LbfgsbConfig, LbfgsbError,
    LbfgsbOutcome, LbfgsbWorkspace, VarScale,
};
pub use loop_stability::{
    approx_loop_stability, approx_loop_stability_from_plan, LoopStabilityRequest,
};
pub use power_ssa::{approx_power_ssa, approx_power_ssa_from_plan, PowerSsaRequest};
pub use report::{
    ActiveRegime, AnalogIcApproxResult, ApproxConfig, ApproxReport, DropStage, DroppedTerm,
    LoopStabilityApproxResult, OscLeesonApproxResult, PelgromParams, PowerSsaApproxResult,
    RfDriveConvention, RfIip3ApproxResult, SensitivityEntry, SwitchedCapApproxResult, SymbolLevel,
};
pub use rf_osc::{
    approx_osc_leeson, approx_osc_leeson_from_plan, approx_rf_iip3, approx_rf_iip3_from_plan,
    extract_device_taylor3_at_dc, OscLeesonRequest, RfIip3Request,
};
pub use sizing::{
    invert_ekv_id_for_gm_w, invert_ekv_w_for_gm_id, size_analog_ic, size_analog_ic_from_plans,
    size_osc_leeson, size_osc_leeson_from_plan, size_power_converter,
    size_power_converter_from_plan, size_rf_iip3, size_rf_iip3_from_plan, AnalogIcSizingRequest,
    DesignVar, OscSizingRequest, PowerSizingRequest, RfIip3SizingRequest, SizingConfig,
    SizingMetricResult, SizingResult, SpecSense, SpecTarget, SymbolicInitStep,
};
pub use switched_cap::{approx_switched_cap, approx_switched_cap_from_plans, SwitchedCapRequest};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use zym_core::{Arena, RegionKind, ScratchScope};

    use super::generalized_sag::{
        eval_device_taylor3, eval_expr_f64, sag_prune_real_terms, Taylor3,
    };
    use super::sbg::{
        prune_and_reduce_sbg, solve_symbolic_transpose, SmallSignalElement, SmallSignalGraph,
        SmallSignalKind,
    };

    #[test]
    fn taylor3_matches_shockley_and_ekv_derivatives() {
        let arena = Arena::new(4);
        let vd = arena.symbol("vd");
        let vd_id = arena.intern_sym(RegionKind::Base, vd);
        let vt = 0.02585f64;
        let is_val = 1.0e-14f64;
        let vt_id = arena.intern_ext(
            RegionKind::Base,
            zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, vt.to_bits()),
            &[],
        );
        let is_id = arena.intern_ext(
            RegionKind::Base,
            zym_core::ExtNode::with_aux_u64(zym_core::ExtKind::Float, 0, is_val.to_bits()),
            &[],
        );
        let ratio = arena.mul(
            RegionKind::Base,
            &[
                vd_id,
                arena.pow(RegionKind::Base, vt_id, arena.int(RegionKind::Base, -1)),
            ],
        );
        let exp_x = arena.intern_fun(RegionKind::Base, zym_core::FunKind::Exp, &[ratio]);
        let cur = arena.mul(
            RegionKind::Base,
            &[
                is_id,
                arena.sub(RegionKind::Base, exp_x, zym_core::ExprId::ONE),
            ],
        );

        let v0 = 0.7;
        let mut syms = HashMap::new();
        syms.insert(vd, Taylor3::var(v0));
        let jet = eval_device_taylor3(&arena, cur, &syms).expect("taylor3");

        let i_f = is_val * (v0 / vt).exp();
        let g1_ref = i_f / vt;
        let g2_ref = i_f / (2.0 * vt * vt);
        let g3_ref = i_f / (6.0 * vt * vt * vt);
        assert!((jet.0[1] - g1_ref).abs() / g1_ref < 1e-12);
        assert!((jet.0[2] - g2_ref).abs() / g2_ref < 1e-12);
        assert!((jet.0[3] - g3_ref).abs() / g3_ref < 1e-12);
    }

    #[test]
    fn generalized_sag_prunes_fractional_flicker_sum() {
        let arena = Arena::new(4);
        let f = arena.symbol("f");
        let f_id = arena.intern_sym(RegionKind::Base, f);
        let s_w = arena.symbol("Sw");
        let s_w_id = arena.intern_sym(RegionKind::Base, s_w);
        let k_f = arena.symbol("Kf");
        let k_f_id = arena.intern_sym(RegionKind::Base, k_f);
        let tiny = arena.symbol("Stiny");
        let tiny_id = arena.intern_sym(RegionKind::Base, tiny);

        let inv_f085 = arena.pow(RegionKind::Base, f_id, arena.rat(RegionKind::Base, -17, 20));
        let inv_f05 = arena.pow(RegionKind::Base, f_id, arena.rat(RegionKind::Base, -1, 2));
        let t_flicker = arena.mul(RegionKind::Base, &[k_f_id, inv_f085]);
        let t_tiny = arena.mul(RegionKind::Base, &[tiny_id, inv_f05]);

        let freqs = [10.0, 100.0, 1000.0, 10_000.0];
        let terms = [s_w_id, t_flicker, t_tiny];
        let descs = ["white".into(), "flicker".into(), "tiny".into()];
        let mut map = HashMap::new();
        map.insert("Sw".to_string(), 1e-16);
        map.insert("Kf".to_string(), 1e-12);
        map.insert("Stiny".to_string(), 1e-22);

        let (pruned, drops) = sag_prune_real_terms(
            &arena,
            &terms,
            &descs,
            0.01,
            Some(0.1),
            true,
            freqs.len(),
            |t, g| {
                map.insert("f".to_string(), freqs[g]);
                eval_expr_f64(&arena, terms[t], &map)
            },
        )
        .expect("sag_prune_real_terms");

        assert_eq!(drops.len(), 1);
        assert_eq!(drops[0].description, "tiny");
        map.insert("f".to_string(), 100.0);
        let val = eval_expr_f64(&arena, pruned, &map).expect("eval");
        let expected = 1e-16 + 1e-12 * 100.0f64.powf(-0.85);
        assert!((val - expected).abs() / expected < 1e-12);
    }

    #[test]
    fn sbg_graph_reduction_and_symbolic_transpose() {
        let arena = Arena::new(4);
        let _scope = ScratchScope::enter(&arena);
        let s_sym = arena.symbol("s");
        let r1 = arena.intern_sym(RegionKind::Base, arena.symbol("R1"));
        let r2 = arena.intern_sym(RegionKind::Base, arena.symbol("R2"));
        let gm = arena.intern_sym(RegionKind::Base, arena.symbol("gm"));
        let r_par = arena.intern_sym(RegionKind::Base, arena.symbol("R_par"));
        let c_tiny = arena.intern_sym(RegionKind::Base, arena.symbol("C_tiny"));

        // Nodes: 1 = in, 2 = mid (series R1+R2), 3 = gate, 4 = out, 5 = dangling
        let mut g = SmallSignalGraph::new(5);
        g.elements.push(SmallSignalElement {
            name: "Vin".into(),
            kind: SmallSignalKind::Vsrc { p: 1, n: 0 },
            numeric_val: 1.0,
            sym: zym_core::ExprId::ONE,
            prunable: false,
            group_id: None,
            sensitivity: 1.0,
        });
        g.elements.push(SmallSignalElement {
            name: "R1".into(),
            kind: SmallSignalKind::Resistor { p: 1, n: 2 },
            numeric_val: 500.0,
            sym: r1,
            prunable: false,
            group_id: None,
            sensitivity: 0.5,
        });
        g.elements.push(SmallSignalElement {
            name: "R2".into(),
            kind: SmallSignalKind::Resistor { p: 2, n: 3 },
            numeric_val: 500.0,
            sym: r2,
            prunable: false,
            group_id: None,
            sensitivity: 0.5,
        });
        // Shunt resistor at gate so node 3 has finite DC path and isn't series-eliminated.
        g.elements.push(SmallSignalElement {
            name: "R_g".into(),
            kind: SmallSignalKind::Resistor { p: 3, n: 0 },
            numeric_val: 100_000.0,
            sym: arena.intern_sym(RegionKind::Base, arena.symbol("Rg")),
            prunable: false,
            group_id: None,
            sensitivity: 0.2,
        });
        // Dangling cap at node 5
        g.elements.push(SmallSignalElement {
            name: "C_dangle".into(),
            kind: SmallSignalKind::Capacitor { p: 4, n: 5 },
            numeric_val: 1e-15,
            sym: c_tiny,
            prunable: false,
            group_id: None,
            sensitivity: 0.0,
        });
        // Active VCCS + parallel loads R_l1 || R_l2 + tiny prunable C_tiny
        g.elements.push(SmallSignalElement {
            name: "gm".into(),
            kind: SmallSignalKind::Vccs {
                out_p: 4,
                out_n: 0,
                ctrl_p: 3,
                ctrl_n: 0,
            },
            numeric_val: 1e-3,
            sym: gm,
            prunable: false,
            group_id: None,
            sensitivity: 1.0,
        });
        g.elements.push(SmallSignalElement {
            name: "Rl1".into(),
            kind: SmallSignalKind::Resistor { p: 4, n: 0 },
            numeric_val: 10_000.0,
            sym: r_par,
            prunable: false,
            group_id: None,
            sensitivity: 0.5,
        });
        g.elements.push(SmallSignalElement {
            name: "C_par".into(),
            kind: SmallSignalKind::Capacitor { p: 4, n: 0 },
            numeric_val: 1e-18,
            sym: c_tiny,
            prunable: true,
            group_id: None,
            sensitivity: 1e-9,
        });

        let reduced = prune_and_reduce_sbg(
            &arena,
            &g,
            4,
            0,
            0,
            &[1, 3, 4],
            &[1e3, 1e6],
            None,
            0.02,
            10,
            true,
        )
        .expect("sbg");
        // Node 2 (series) and node 5 (dangling) eliminated -> 3 nodes (1, 3, 4)
        assert_eq!(reduced.graph.n_nodes, 3);
        let sol = solve_symbolic_transpose(&arena, &reduced, 4, 0, Some("Vin"), s_sym)
            .expect("symbolic transpose");
        let h = sol.transfer_expr(&arena);
        let mut bindings = HashMap::new();
        bindings.insert("R1".into(), 500.0);
        bindings.insert("R2".into(), 500.0);
        bindings.insert("Rg".into(), 100_000.0);
        bindings.insert("gm".into(), 1e-3);
        bindings.insert("R_par".into(), 10_000.0);
        let dc_gain = eval_expr_f64(&arena, h, &bindings).expect("eval h");
        // Expected: -(100e3 / (100e3 + 1e3)) * gm * R_par = -(100/101) * 10
        let expected = -(100_000.0 / 101_000.0) * 10.0;
        assert!((dc_gain - expected).abs() / expected.abs() < 1e-9);
    }
}
