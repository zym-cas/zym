//! SPICE `.cir` frontend: lexing, hierarchy and the full C4/C5/C6/C7 pipeline.

use zym_circuit::spice::{parse_spice, SpiceAnalysis, SpiceError, SpiceParseConfig, SpiceSweep};
use zym_circuit::{Element, NodeId, GND};

fn parse(text: &str) -> zym_circuit::spice::SpiceCircuit {
    parse_spice(text, &SpiceParseConfig::default()).expect("parse")
}

fn element_values(circuit: &zym_circuit::spice::SpiceCircuit) -> Vec<f64> {
    circuit
        .netlist
        .net()
        .elements()
        .iter()
        .map(|e| e.value().to_f64().unwrap_or(f64::NAN))
        .collect()
}

#[test]
fn engineering_suffixes_decode_exactly() {
    let deck = "\
* suffix check
C1 a 0 10k
C2 a 0 4.7uF
C3 a 0 2.2meg
C4 a 0 100m
C5 a 0 1mil
C6 a 0 10p
C7 a 0 1g
C8 a 0 1t
C9 a 0 1f
C10 a 0 1n
C11 a 0 3.3ohm
.end
";
    let circuit = parse(deck);
    let values = element_values(&circuit);
    let expected = [
        1e4, 4.7e-6, 2.2e6, 0.1, 25.4e-6, 1e-11, 1e9, 1e12, 1e-15, 1e-9, 3.3,
    ];
    assert_eq!(values.len(), expected.len());
    for (index, (&got, &want)) in values.iter().zip(expected.iter()).enumerate() {
        assert!(
            (got / want - 1.0).abs() < 1e-14,
            "value {index}: {got:e} vs {want:e}"
        );
    }
}

#[test]
fn continuations_comments_and_case_insensitivity() {
    let deck = "\
My RC Deck ; inline title comment
* full line comment
R1 In Out 1K $ trailing comment
C1
+ OUT 0
+ 1U
.OP
.end
";
    let circuit = parse(deck);
    assert_eq!(circuit.title, "My RC Deck");
    assert_eq!(circuit.netlist.net().elements().len(), 2);
    let values = element_values(&circuit);
    assert!((values[0] - 1000.0).abs() < 1e-12);
    assert!((values[1] - 1e-6).abs() < 1e-20);
    let in_node = circuit.node_id("in").expect("in");
    let out_node = circuit.node_id("OUT").expect("out");
    assert_ne!(in_node, GND);
    assert_ne!(out_node, GND);
    assert_eq!(circuit.node_id("0"), Some(GND));
    assert_eq!(circuit.analyses, vec![SpiceAnalysis::Op]);
}

#[test]
fn param_expressions_and_promotion() {
    let deck = "\
* params
.param a=2 b={a*3+1} c=1n
R1 x 0 b*1k
C1 x 0 {c*2}
.end
";
    let circuit = parse(deck);
    let values = element_values(&circuit);
    assert!((values[0] - 7000.0).abs() < 1e-9, "R {}", values[0]);
    assert!((values[1] - 2e-9).abs() < 1e-24, "C {}", values[1]);

    let config = SpiceParseConfig {
        symbolic_params: vec!["c".into()],
        ..Default::default()
    };
    let circuit = parse_spice(deck, &config).expect("parse");
    let names = circuit.netlist.param_names().to_vec();
    assert_eq!(names, vec!["c".to_string()]);
    assert_eq!(circuit.param_defaults, vec![("c".to_string(), 1e-9)]);
    assert_eq!(circuit.param_default("C"), Some(1e-9));
    // The capacitor value is now a live expression of `c`.
    assert!(matches!(
        circuit.netlist.net().elements()[1].value(),
        zym_circuit::ElemValue::Expr(_)
    ));
}

#[test]
fn nested_subcircuits_scope_nodes_and_params() {
    let deck = "\
* nested divider
.param rtop=1k
.subckt div a b PARAMS: r=1k
R1 a mid {r}
R2 mid b {r}
.ends
.subckt load in out
Xa in out div r=2k
C1 out 0 1p
.ends
X1 top 0 load
.end
";
    let circuit = parse(deck);
    let names: Vec<&str> = circuit.node_map.iter().map(|(n, _)| n.as_str()).collect();
    assert!(names.contains(&"x1:xa:mid"), "{names:?}");
    let values = element_values(&circuit);
    // Two 2k resistors and the 1 pF load.
    assert_eq!(values.len(), 3);
    assert!((values[0] - 2000.0).abs() < 1e-9, "{values:?}");
    assert!((values[1] - 2000.0).abs() < 1e-9);
    assert!((values[2] - 1e-12).abs() < 1e-24);
    let top = circuit.node_id("top").unwrap();
    let mid = circuit.node_id("x1:xa:mid").unwrap();
    assert_ne!(top, mid);
}

#[test]
fn behavioral_current_and_nonlinear_capacitor() {
    let deck = "\
* behavioral + charge
B1 out 0 I={1m*V(in) + 2*V(in,out)}
C1 out 0 Q={1p*(V(out) + 0.2*V(out)*V(out))}
V1 in 0 1
.end
";
    let circuit = parse(deck);
    assert_eq!(circuit.netlist.devices().len(), 1);
    let device = &circuit.netlist.devices()[0];
    assert_eq!(device.ports.len(), 2);
    assert_eq!(circuit.netlist.charge_count(), 1);
    assert_eq!(circuit.netlist.charges()[0].ports.len(), 1);
}

#[test]
fn analysis_directives_are_typed() {
    let deck = "\
.op
.dc V1 0 5 0.5
.ac dec 10 1 1e9
.tran 1n 1u 0.5u uic
.end
";
    let circuit = parse(deck);
    assert_eq!(
        circuit.analyses,
        vec![
            SpiceAnalysis::Op,
            SpiceAnalysis::Dc {
                source: "v1".into(),
                start: 0.0,
                stop: 5.0,
                step: 0.5
            },
            SpiceAnalysis::Ac {
                sweep: SpiceSweep::Dec,
                n_points: 10,
                f_start: 1.0,
                f_stop: 1e9
            },
            SpiceAnalysis::Tran {
                t_step: 1e-9,
                t_stop: 1e-6,
                t_start: 0.5e-6,
                uic: true
            },
        ]
    );
}

#[test]
fn initial_conditions_and_waveforms() {
    let deck = "\
* waveform deck
V1 in 0 PULSE(0 1.2 1n 100p 100p 5n 10n)
V2 b 0 SIN(0.5 0.2 1meg 0 0 0)
V3 c 0 EXP(0 1 1n 2n 5n 3n)
V4 d 0 PWL(0 0 1n 1 2n 0)
.ic V(in)=0.3 V(b)=-0.2
.end
";
    let circuit = parse(deck);
    assert_eq!(circuit.netlist.waveforms().len(), 4);
    assert_eq!(circuit.initial_conditions.len(), 2);
    let vin = circuit.node_id("in").unwrap();
    let vb = circuit.node_id("b").unwrap();
    assert_eq!(circuit.initial_conditions[0], (vin, 0.3));
    assert_eq!(circuit.initial_conditions[1], (vb, -0.2));
}

#[test]
fn malformed_decks_return_structured_errors() {
    let cfg = SpiceParseConfig::default();
    let cases: Vec<(&str, fn(&SpiceError) -> bool)> = vec![
        ("* bad\nR1 in\n", |e| matches!(e, SpiceError::Syntax { .. })),
        ("* bad\nD1 a 0 nope\n", |e| {
            matches!(e, SpiceError::UnknownModel { .. })
        }),
        ("* bad\nX1 a b missing\n", |e| {
            matches!(e, SpiceError::UnknownSubckt { .. })
        }),
        ("* bad\n.subckt s a b\n.ends\nX1 a s\n", |e| {
            matches!(e, SpiceError::SubcktPortMismatch { .. })
        }),
        ("* bad\n.subckt s a\nX1 a s\n.ends\nX0 b s\n", |e| {
            matches!(e, SpiceError::SubcktCycle { .. })
        }),
        ("* bad\nR1 a 0 {1+}\n", |e| {
            matches!(e, SpiceError::ExprParse { .. })
        }),
        ("* bad\nR1 a 0 {bogus*2}\n", |e| {
            matches!(e, SpiceError::ExprParse { .. })
        }),
        ("* bad\nZ1 a 0 1\n", |e| {
            matches!(e, SpiceError::UnsupportedElement { .. })
        }),
        ("* bad\n.subckt s a\nR1 a 0 1\n", |e| {
            matches!(e, SpiceError::Syntax { .. })
        }),
    ];
    for (deck, check) in cases {
        match parse_spice(deck, &cfg) {
            Ok(_) => panic!("deck should fail: {deck}"),
            Err(error) => {
                assert!(check(&error), "unexpected error for {deck:?}: {error:?}");
                assert!(!error.to_string().is_empty());
            }
        }
    }
}

#[test]
fn ground_spellings_and_node_dedup() {
    let deck = "\
* ground
R1 a GND 1
R2 a 0 2
R3 gnd a 3
.end
";
    let circuit = parse(deck);
    let a = circuit.node_id("a").unwrap();
    let gnd = circuit.node_id("gnd").unwrap();
    assert_eq!(gnd, GND);
    assert_eq!(circuit.netlist.net().nodes(), 2);
    for element in circuit.netlist.net().elements() {
        match element {
            Element::Resistor { p, n, .. } => {
                assert!(
                    (*p == a && *n == GND) || (*p == GND && *n == a),
                    "unexpected resistor endpoints"
                )
            }
            other => panic!("unexpected {other:?}"),
        }
    }
}

#[test]
fn models_build_expected_devices() {
    let deck = "\
* models
.model D1N4148 D(IS=2.52n N=1.752 CJO=4p VJ=0.7 M=0.333 TT=5n)
.model nmos1 NMOS (VTO=0.4 KP=1e-3 LAMBDA=0.02 W=10u L=1u CGSO=1p CGDO=0.5p)
.model npn1 NPN(IS=1e-15 BF=100 BR=2 CJE=2p VJE=0.8 MJE=0.4)
D1 a 0 D1N4148
M1 b g 0 0 nmos1
Q1 c b 0 npn1
.end
";
    let circuit = parse(deck);
    // Two nonlinear current devices (MOS + BJT share the Ebers-Moll pair) and
    // one charge element from the diode model.
    assert!(circuit.netlist.devices().len() >= 2);
    assert_eq!(circuit.netlist.charge_count(), 2); // diode + BJT Cje
    let values = element_values(&circuit);
    // CGSO*W and CGDO*W overlap capacitors (per-metre CGSO/CGDO * 10 um).
    assert!(
        values.iter().any(|v| (v - 1e-17).abs() < 1e-29),
        "{values:?}"
    );
    assert!(
        values.iter().any(|v| (v - 0.5e-17).abs() < 1e-29),
        "{values:?}"
    );
}

// ----------------------------------------------------------------------
// End-to-end `.cir` -> C4 / C5 / C6 / C7 pipelines
// ----------------------------------------------------------------------

use zym_circuit::{
    AcPlanConfig, DcSolveConfig, InitialCondition, NonlinearDcPlan, NonlinearNetlist,
    NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod,
};

const RING: &str = "\
* five stage CMOS ring oscillator
.param beta_n=1e-3 beta_p=5e-4 c_load=10f
Vdd vdd 0 1.2
Vin in 0 PULSE(0 1.2 0 10p 10p 5n 10n)
.model nmos nmos(vto=0.4 kp={beta_n} lambda=0.02 cgso=1p cgdo=1p)
.model pmos pmos(vto=0.45 kp={beta_p} lambda=0.02 cgso=1p cgdo=1p)
.subckt inv a y vdd vss
M1 y a vdd vdd pmos
M2 y a vss vss nmos
.ends
X1 in n1 vdd 0 inv
X2 n1 n2 vdd 0 inv
X3 n2 n3 vdd 0 inv
X4 n3 n4 vdd 0 inv
X5 n4 n5 vdd 0 inv
Cload n5 0 {c_load}
.op
.ac dec 8 1k 1g
.tran 20p 2n
.end
";

/// The same ring built by hand, so the parsed deck can be compared bit-for-bit
/// through the whole DC / AC / transient / adjoint stack.
fn ring_manual() -> (NonlinearNetlist, Vec<NodeId>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let input = net.node("in");
    let p_bn = net.param("beta_n");
    let p_bp = net.param("beta_p");
    let p_cl = net.param("c_load");
    net.add_vsrc(vdd, GND, 1.2);
    net.add_vsrc_pulse(input, GND, 0.0, 1.2, 0.0, 10e-12, 10e-12, 5e-9, 10e-9);
    let mut nodes = Vec::new();
    for _ in 0..5 {
        nodes.push(net.add_node());
    }
    let cg = 1e-16; // cgso * W (default W = 100 um)
    let stages = [input, nodes[0], nodes[1], nodes[2], nodes[3]];
    for (stage, &gate) in stages.iter().enumerate() {
        let out = nodes[stage];
        net.add_pmos_smooth(out, gate, vdd, p_bp, 0.45, 0.02, 1e-3)
            .expect("pmos");
        net.add_mosfet_smooth(out, gate, GND, p_bn, 0.4, 0.02, 1e-3)
            .expect("nmos");
        // CGSO and CGDO overlap capacitors of both devices.
        net.add_capacitor(gate, vdd, cg); // pmos gate-source
        net.add_capacitor(gate, out, cg); // pmos gate-drain
        net.add_capacitor(gate, GND, cg); // nmos gate-source
        net.add_capacitor(gate, out, cg); // nmos gate-drain
    }
    net.add_capacitor(nodes[4], GND, p_cl);
    (net, nodes)
}

fn corner_named(plan: &NonlinearTransientPlan, values: &[(&str, f64)]) -> Vec<f64> {
    let mut out = vec![0.0f64; plan.param_names().len()];
    for &(name, value) in values {
        let index = plan
            .param_names()
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("parameter {name} missing"));
        out[index] = value;
    }
    out
}

fn node_by_name(circuit: &zym_circuit::spice::SpiceCircuit, name: &str) -> NodeId {
    circuit
        .node_id(name)
        .unwrap_or_else(|| panic!("node {name}"))
}

#[test]
fn ring_oscillator_cir_matches_manual_netlist_end_to_end() {
    let cfg = SpiceParseConfig {
        symbolic_params: vec!["beta_n".into(), "beta_p".into(), "c_load".into()],
        ..Default::default()
    };
    let circuit = parse_spice(RING, &cfg).expect("parse ring");
    assert_eq!(
        circuit.netlist.param_names(),
        &["beta_n", "beta_p", "c_load"]
    );
    assert!(circuit.param_defaults.iter().all(|(_, v)| v.is_finite()));
    // `.op`, `.ac`, `.tran` were all parsed.
    assert_eq!(circuit.analyses.len(), 3);

    let (manual, manual_nodes) = ring_manual();
    assert_eq!(manual.devices().len(), circuit.netlist.devices().len());
    assert_eq!(
        manual.net().elements().len(),
        circuit.netlist.net().elements().len()
    );

    let base = [("beta_n", 1e-3), ("beta_p", 5e-4), ("c_load", 10e-15)];
    // ---- DC ----
    let dc_cfg = DcSolveConfig::default();
    let parsed_dc_plan = NonlinearDcPlan::compile(&circuit.netlist).expect("parsed dc");
    let manual_dc_plan = NonlinearDcPlan::compile(&manual).expect("manual dc");
    let parsed_corner = {
        let mut out = vec![0.0; parsed_dc_plan.param_count()];
        for (i, name) in parsed_dc_plan.param_names().iter().enumerate() {
            out[i] = base.iter().find(|(n, _)| n == name).unwrap().1;
        }
        out
    };
    let manual_corner = {
        let mut out = vec![0.0; manual_dc_plan.param_count()];
        for (i, name) in manual_dc_plan.param_names().iter().enumerate() {
            out[i] = base.iter().find(|(n, _)| n == name).unwrap().1;
        }
        out
    };
    let (parsed_sol, parsed_stats) = parsed_dc_plan
        .solve_batch(&parsed_corner, 1, &dc_cfg, SimdMode::Off)
        .expect("parsed dc solve");
    let (manual_sol, manual_stats) = manual_dc_plan
        .solve_batch(&manual_corner, 1, &dc_cfg, SimdMode::Off)
        .expect("manual dc solve");
    assert!(parsed_stats.all_converged() && manual_stats.all_converged());
    for (name, pat) in circuit.node_map.iter() {
        let Some(mid) = manual.net().node_by_name(name) else {
            continue;
        };
        let pu = circuit.netlist.net().node_unknown(*pat);
        let mu = manual.net().node_unknown(mid);
        if let (Some(pu), Some(mu)) = (pu, mu) {
            assert!(
                (parsed_sol[pu] - manual_sol[mu]).abs() < 1e-12,
                "DC node {name}: {} vs {}",
                parsed_sol[pu],
                manual_sol[mu]
            );
        }
    }

    // ---- AC linearization ----
    let out_parsed = node_by_name(&circuit, "n5");
    let out_manual = manual_nodes[4];
    let ac_cfg = AcPlanConfig::new(out_parsed, GND);
    let parsed_tpl = parsed_dc_plan
        .compile_ac_template(ac_cfg)
        .expect("parsed ac");
    let manual_tpl = manual_dc_plan
        .compile_ac_template(AcPlanConfig::new(out_manual, GND))
        .expect("manual ac");
    let mut pv = vec![0.0; parsed_tpl.value_count()];
    let mut mv = vec![0.0; manual_tpl.value_count()];
    parsed_tpl
        .linearize_values_into(&parsed_sol, &parsed_corner, SimdMode::Off, &mut pv)
        .expect("parsed linearize");
    manual_tpl
        .linearize_values_into(&manual_sol, &manual_corner, SimdMode::Off, &mut mv)
        .expect("manual linearize");
    let omegas = [1e3, 1e5, 1e7, 1e9];
    let mut pr = vec![0.0; omegas.len()];
    let mut pi = vec![0.0; omegas.len()];
    let mut mr = vec![0.0; omegas.len()];
    let mut mi = vec![0.0; omegas.len()];
    parsed_tpl
        .ac_plan()
        .sweep_corners_into(&pv, 1, &omegas, &mut pr, &mut pi)
        .expect("parsed sweep");
    manual_tpl
        .ac_plan()
        .sweep_corners_into(&mv, 1, &omegas, &mut mr, &mut mi)
        .expect("manual sweep");
    let ac_scale = mr.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-30);
    for k in 0..omegas.len() {
        assert!(
            (pr[k] - mr[k]).abs() < 1e-12 * ac_scale && (pi[k] - mi[k]).abs() < 1e-12 * ac_scale,
            "AC {k}: ({:e},{:e}) vs ({:e},{:e})",
            pr[k],
            pi[k],
            mr[k],
            mi[k]
        );
    }

    // ---- Fixed-step transient ----
    let steps = 100usize;
    let t_stop = 2e-9;
    for method in [TransientMethod::Trapezoidal, TransientMethod::Bdf2] {
        let tcfg = TransientConfig {
            method,
            ic: InitialCondition::DcOp,
            ..Default::default()
        };
        let parsed_plan =
            NonlinearTransientPlan::compile(&circuit.netlist, tcfg.clone()).expect("parsed tran");
        let manual_plan =
            NonlinearTransientPlan::compile(&manual, tcfg.clone()).expect("manual tran");
        let pc = corner_named(&parsed_plan, &base);
        let mc = corner_named(&manual_plan, &base);
        let (pvals, ps) = parsed_plan
            .solve_fixed_step(
                &pc,
                1,
                None,
                t_stop,
                steps,
                &[out_parsed.0 as usize - 1],
                SimdMode::Off,
            )
            .expect("parsed tran");
        let (mvals, ms) = manual_plan
            .solve_fixed_step(
                &mc,
                1,
                None,
                t_stop,
                steps,
                &[out_manual.0 as usize - 1],
                SimdMode::Off,
            )
            .expect("manual tran");
        assert_eq!(ps.failed, 0, "{ps:?}");
        assert_eq!(ms.failed, 0, "{ms:?}");
        for (k, (a, b)) in pvals.iter().zip(mvals.iter()).enumerate() {
            assert!((a - b).abs() < 1e-12, "{method:?} step {k}: {a} vs {b}");
        }
    }

    // ---- Discrete adjoint ----
    let tcfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        ..Default::default()
    };
    let parsed_plan =
        NonlinearTransientPlan::compile(&circuit.netlist, tcfg.clone()).expect("parsed tran");
    let manual_plan = NonlinearTransientPlan::compile(&manual, tcfg.clone()).expect("manual tran");
    let pc = corner_named(&parsed_plan, &base);
    let mc = corner_named(&manual_plan, &base);
    let steps = 64usize;
    let t_stop = 1.2e-9;
    let stride = steps + 1;
    // A non-trivial target trajectory: the nominal response shifted by 10 mV.
    let target: Vec<f64> = {
        let mut t = vec![0.0f64; stride];
        for value in t.iter_mut() {
            *value = 0.01;
        }
        t
    };
    let mut ploss = vec![0.0; 1];
    let mut mloss = vec![0.0; 1];
    let mut pp = vec![0.0f64; stride];
    let mut mp = vec![0.0f64; stride];
    let mut pg = vec![0.0f64; parsed_plan.param_count()];
    let mut mg = vec![0.0f64; manual_plan.param_count()];
    parsed_plan
        .solve_fixed_step_mse_vjp_into(
            &pc,
            t_stop,
            steps,
            &[out_parsed.0 as usize - 1],
            &target,
            &mut ploss,
            &mut pp,
            &mut pg,
            &tcfg,
            SimdMode::Off,
        )
        .expect("parsed vjp");
    manual_plan
        .solve_fixed_step_mse_vjp_into(
            &mc,
            t_stop,
            steps,
            &[out_manual.0 as usize - 1],
            &target,
            &mut mloss,
            &mut mp,
            &mut mg,
            &tcfg,
            SimdMode::Off,
        )
        .expect("manual vjp");
    assert!(
        (ploss[0] - mloss[0]).abs() < 1e-12,
        "{ploss:?} vs {mloss:?}"
    );
    for (i, name) in parsed_plan.param_names().iter().enumerate() {
        let j = manual_plan
            .param_names()
            .iter()
            .position(|n| n == name)
            .expect("param");
        assert!(
            (pg[i] - mg[j]).abs() < 1e-12 * mg[j].abs().max(1e-12),
            "grad {name}: {} vs {}",
            pg[i],
            mg[j]
        );
    }
}

const CLIPPER: &str = "\
* D1N4148 clipper / half-wave rectifier
.param cjo=4p tt=5n
Vin in 0 SIN(0 1 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO={cjo} VJ=0.7 M=0.333 TT={tt})
.tran 5n 1u
.ac dec 10 1k 100meg
.end
";

/// `k*T/q` at the parser default temperature (300.15 K).
const CLIPPER_VT: f64 = 0.025_864_925_786_328_753;

fn clipper_manual() -> NonlinearNetlist {
    let mut net = NonlinearNetlist::new();
    let input = net.node("in");
    let out = net.node("out");
    let p_cjo = net.param("cjo");
    let p_tt = net.param("tt");
    net.add_vsrc_sine(input, GND, 0.0, 1.0, 1.0e6, 0.0, 0.0, 0.0);
    net.add_resistor(input, out, 100.0);
    net.add_diode_with_cap(
        out,
        GND,
        2.52e-9,
        1.752 * CLIPPER_VT,
        p_cjo,
        0.7,
        0.333,
        0.5,
        p_tt,
    )
    .expect("diode with cap");
    net
}

#[test]
fn d1n4148_clipper_end_to_end() {
    let cfg = SpiceParseConfig {
        symbolic_params: vec!["cjo".into(), "tt".into()],
        ..Default::default()
    };
    let circuit = parse_spice(CLIPPER, &cfg).expect("parse clipper");
    assert_eq!(circuit.netlist.param_names(), &["cjo", "tt"]);
    assert_eq!(circuit.netlist.charge_count(), 1);
    let manual = clipper_manual();
    let base = [("cjo", 4e-12), ("tt", 5e-9)];

    // ---- DC + small-signal AC capacitance at 0 V ----
    let out = circuit.node_id("out").expect("out");
    let dc_plan = NonlinearDcPlan::compile(&circuit.netlist).expect("dc");
    let manual_dc = NonlinearDcPlan::compile(&manual).expect("manual dc");
    let parsed_corner = {
        let mut c = vec![0.0; dc_plan.param_count()];
        for (i, name) in dc_plan.param_names().iter().enumerate() {
            c[i] = base.iter().find(|(n, _)| n == name).unwrap().1;
        }
        c
    };
    let manual_corner = {
        let mut c = vec![0.0; manual_dc.param_count()];
        for (i, name) in manual_dc.param_names().iter().enumerate() {
            c[i] = base.iter().find(|(n, _)| n == name).unwrap().1;
        }
        c
    };
    let dc_cfg = DcSolveConfig::default();
    let (sol, stats) = dc_plan
        .solve_batch(&parsed_corner, 1, &dc_cfg, SimdMode::Off)
        .expect("dc solve");
    assert!(stats.all_converged(), "{stats:?}");
    let out_unknown = circuit.netlist.net().node_unknown(out).unwrap();
    assert!(sol[out_unknown].abs() < 1e-9, "out at {}", sol[out_unknown]);

    let tpl = dc_plan
        .compile_ac_template(AcPlanConfig::new(out, GND))
        .expect("ac");
    let mut values = vec![0.0; tpl.value_count()];
    tpl.linearize_values_into(&sol, &parsed_corner, SimdMode::Off, &mut values)
        .expect("linearize");
    let omega = 2.0 * std::f64::consts::PI * 1.0e7;
    let mut re = vec![0.0; 1];
    let mut im = vec![0.0; 1];
    tpl.ac_plan()
        .sweep_corners_into(&values, 1, &[omega], &mut re, &mut im)
        .expect("sweep");
    let den = re[0] * re[0] + im[0] * im[0];
    let r = 100.0;
    // H = Z/(R+Z) => Y = (1/H - 1)/R.
    let adm_re = (re[0] / den - 1.0) / r;
    let adm_im = (-im[0] / den) / r;
    let g_d = 2.52e-9 / (1.752 * CLIPPER_VT);
    // Junction capacitance plus the diffusion capacitance `TT * g_d`.
    let c_analytic = 4e-12 + 5e-9 * g_d;
    // The hand-built netlist produces the same admittance.
    let (manual_sol, mstats) = manual_dc
        .solve_batch(&manual_corner, 1, &dc_cfg, SimdMode::Off)
        .expect("manual dc");
    assert!(mstats.all_converged(), "{mstats:?}");
    let manual_out = manual.net().node_unknown(out).unwrap();
    assert!((manual_sol[manual_out] - sol[out_unknown]).abs() < 1e-12);
    let manual_tpl = manual_dc
        .compile_ac_template(AcPlanConfig::new(out, GND))
        .expect("manual ac");
    let mut manual_values = vec![0.0; manual_tpl.value_count()];
    manual_tpl
        .linearize_values_into(
            &manual_sol,
            &manual_corner,
            SimdMode::Off,
            &mut manual_values,
        )
        .expect("manual linearize");
    let mut mre = vec![0.0; 1];
    let mut mim = vec![0.0; 1];
    manual_tpl
        .ac_plan()
        .sweep_corners_into(&manual_values, 1, &[omega], &mut mre, &mut mim)
        .expect("manual sweep");
    assert!((mre[0] - re[0]).abs() < 1e-12 && (mim[0] - im[0]).abs() < 1e-12);
    assert!(
        (adm_re - g_d).abs() <= 1e-8 * g_d.max(1e-12),
        "Re(Y) {adm_re:e} vs {g_d:e}"
    );
    assert!(
        ((adm_im / omega - c_analytic) / c_analytic).abs() < 1e-8,
        "C {:e} vs {c_analytic:e}",
        adm_im / omega
    );

    // ---- Transient: reverse recovery + parsed/manual parity ----
    let tcfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 100,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-16,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&circuit.netlist, tcfg.clone()).expect("tran");
    let manual_plan = NonlinearTransientPlan::compile(&manual, tcfg.clone()).expect("manual tran");
    let pc = corner_named(&plan, &base);
    let mc = corner_named(&manual_plan, &base);
    let in_node = circuit.node_id("in").expect("in").0 as usize - 1;
    let out_node = out.0 as usize - 1;
    let steps = 200usize;
    let t_stop = 1e-6;
    let (values, stats) = plan
        .solve_fixed_step(
            &pc,
            1,
            None,
            t_stop,
            steps,
            &[in_node, out_node],
            SimdMode::Off,
        )
        .expect("tran");
    assert_eq!(stats.failed, 0, "{stats:?}");
    let stride = steps + 1;
    let mut min_current = 0.0f64;
    for step in 0..=steps {
        let vin = values[step];
        let vout = values[stride + step];
        min_current = min_current.min((vin - vout) / 100.0);
    }
    assert!(
        min_current < -1e-6,
        "reverse recovery should drive the diode current negative: {min_current:e}"
    );
    let (mvalues, mstats) = manual_plan
        .solve_fixed_step(
            &mc,
            1,
            None,
            t_stop,
            steps,
            &[in_node, out_node],
            SimdMode::Off,
        )
        .expect("manual tran");
    assert_eq!(mstats.failed, 0);
    for (k, (a, b)) in values.iter().zip(mvalues.iter()).enumerate() {
        assert!((a - b).abs() < 1e-12, "step {k}: {a} vs {b}");
    }

    // ---- Adjoint gradients wrt CJO and TT (finite-difference parity) ----
    let dsteps = 80usize;
    let dt_stop = 4e-7;
    let dstride = dsteps + 1;
    let target_params = corner_named(&plan, &[("cjo", 5e-12), ("tt", 8e-9)]);
    let target = plan
        .solve_fixed_step(
            &target_params,
            1,
            None,
            dt_stop,
            dsteps,
            &[out_node],
            SimdMode::Off,
        )
        .expect("target")
        .0;
    let mut loss = vec![0.0; 1];
    let mut probes = vec![0.0; dstride];
    let mut grads = vec![0.0; plan.param_count()];
    plan.solve_fixed_step_mse_vjp_into(
        &pc,
        dt_stop,
        dsteps,
        &[out_node],
        &target,
        &mut loss,
        &mut probes,
        &mut grads,
        &tcfg,
        SimdMode::Off,
    )
    .expect("vjp");
    assert!(
        grads.iter().all(|g| g.is_finite() && g.abs() > 0.0),
        "{grads:?}"
    );
    let scale = grads.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-15);
    for (i, &p) in pc.iter().enumerate() {
        // Richardson-extrapolated central differences: the O(h^2) truncation
        // term is removed, leaving the exact discrete adjoint to agree with
        // finite differences well inside 1e-8. The step is large enough that
        // the loss difference stays far above the forward solve's roundoff.
        let delta: f64 = 1e-3;
        let mut gg = vec![0.0; plan.param_count()];
        let mut diff = |step: f64| -> f64 {
            let mut plus = pc.clone();
            let mut minus = pc.clone();
            plus[i] = p * step.exp();
            minus[i] = p * (-step).exp();
            let mut lp = vec![0.0; 1];
            let mut pp = vec![0.0; dstride];
            plan.solve_fixed_step_mse_vjp_into(
                &plus,
                dt_stop,
                dsteps,
                &[out_node],
                &target,
                &mut lp,
                &mut pp,
                &mut gg,
                &tcfg,
                SimdMode::Off,
            )
            .expect("plus");
            let mut lm = vec![0.0; 1];
            let mut pm = vec![0.0; dstride];
            plan.solve_fixed_step_mse_vjp_into(
                &minus,
                dt_stop,
                dsteps,
                &[out_node],
                &target,
                &mut lm,
                &mut pm,
                &mut gg,
                &tcfg,
                SimdMode::Off,
            )
            .expect("minus");
            (lp[0] - lm[0]) / (2.0 * step) / p
        };
        let fd_coarse = diff(delta);
        let fd_fine = diff(delta * 0.5);
        let fd = (4.0 * fd_fine - fd_coarse) / 3.0;
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 1e-8 * fd.abs().max(scale),
            "{}: vjp {:.10e} fd {:.10e} err {err:.2e}",
            plan.param_names()[i],
            grads[i],
            fd
        );
    }
}

#[test]
fn bjt_model_with_junction_and_diffusion_charge() {
    let deck = "\
* common-emitter with BJT capacitances
.param vcc=3.0
Vcc vcc 0 3.0
Vin b 0 SIN(0.65 0.02 10meg)
Rc vcc c 1000
Q1 c b 0 qnpn
.model qnpn NPN(IS=1e-15 BF=120 BR=2 CJE=2p VJE=0.8 MJE=0.4 CJC=1p VJC=0.7 MJC=0.33 TF=0.5n)
.end
";
    let circuit = parse(deck);
    // Base-emitter and base-collector charge elements.
    assert_eq!(circuit.netlist.charge_count(), 2);
    let manual = {
        let mut net = NonlinearNetlist::new();
        let vcc = net.node("vcc");
        let b = net.node("b");
        let c = net.node("c");
        net.add_vsrc(vcc, GND, 3.0);
        net.add_vsrc_sine(b, GND, 0.65, 0.02, 1.0e7, 0.0, 0.0, 0.0);
        net.add_resistor(vcc, c, 1000.0);
        net.add_bjt_with_cap(
            c, b, GND, 1e-15, 120.0, 2.0, CLIPPER_VT, 2e-12, 0.8, 0.4, 1e-12, 0.7, 0.33, 0.5e-9,
            0.0, 0.5,
        )
        .expect("bjt with cap");
        net
    };
    assert_eq!(manual.charge_count(), circuit.netlist.charge_count());
    let tcfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::DcOp,
        max_newton_iters: 100,
        ..Default::default()
    };
    let probe = circuit.node_id("c").unwrap().0 as usize - 1;
    let parsed_plan =
        NonlinearTransientPlan::compile(&circuit.netlist, tcfg.clone()).expect("parsed");
    let manual_plan = NonlinearTransientPlan::compile(&manual, tcfg.clone()).expect("manual");
    // Vcc is a constant and unused by the parameter vector.
    assert_eq!(parsed_plan.param_count(), 0);
    let steps = 60usize;
    let t_stop = 3e-8;
    let (pvals, pstats) = parsed_plan
        .solve_fixed_step(&[], 1, None, t_stop, steps, &[probe], SimdMode::Off)
        .expect("parsed tran");
    let (mvals, mstats) = manual_plan
        .solve_fixed_step(&[], 1, None, t_stop, steps, &[probe], SimdMode::Off)
        .expect("manual tran");
    assert_eq!(pstats.failed, 0, "{pstats:?}");
    assert_eq!(mstats.failed, 0, "{mstats:?}");
    for (k, (a, b)) in pvals.iter().zip(mvals.iter()).enumerate() {
        assert!((a - b).abs() < 1e-12, "step {k}: {a} vs {b}");
    }
}
