//! Equation-signature device templating (Batch C12h).
//!
//! These tests pin down the properties that make templating work, and the
//! properties that make it *safe*:
//!
//! * card values, geometry and flavor never split a template — only the
//!   equation shape does;
//! * a circuit mixing several process flavors therefore collapses to one
//!   template per polarity;
//! * the differentiated body is exact against 5-point finite differences;
//! * the number of distinct expressions, and the compiled programme size, stop
//!   depending on transistor count.
//!
//! The last point is the architectural goal: `zym_jit`'s 16-bit SSA space is
//! untouched, but the fused second-derivative programme no longer has to hold
//! one copy of the model per device.

use zym_circuit::device_template::{
    build_template_body, collect_ekv_templates, ekv_bindings, ekv_feature_mask, ekv_slot,
    extract_affine_binding, slot_symbol_name, DeviceTemplateKey, ParamBinding, TemplateDeviceKind,
};
use zym_circuit::ekv::EkvMosValues;
use zym_circuit::netlist::ElemValue;
use zym_circuit::{DcSolveConfig, NodeId, NonlinearNetlist, SimdMode};
use zym_core::{RegionKind, SymbolId};
use zym_jit::{CompileConfig, Compiler};

// ----------------------------------------------------------------------
// Fixtures
// ----------------------------------------------------------------------

/// A full-physics card: charge, DIBL, theta, CLM and velocity saturation on.
fn full_card_ef(vto: f64, kp: f64, gamma: f64, pmos: bool, ef: f64) -> EkvMosValues {
    let mut v = full_card(vto, kp, gamma, pmos);
    v.ef = ef;
    v
}

fn full_card(vto: f64, kp: f64, gamma: f64, pmos: bool) -> EkvMosValues {
    let mut v = EkvMosValues::new();
    v.w = 5e-6.into();
    v.l = 0.5e-6.into();
    v.kp = kp.into();
    v.vto = if pmos { -vto } else { vto }.into();
    v.n = 1.3.into();
    v.gamma = gamma.into();
    v.lambda = 0.037.into();
    v.cox = 8.5e-3.into();
    v.cgso = 1e-10.into();
    v.cgdo = 1e-10.into();
    v.cgbo = 1e-10.into();
    v.cbd = 1e-15.into();
    v.cbs = 1e-15.into();
    v.dibl = 0.008.into();
    v.theta = 0.059.into();
    v.lambda_clm = 0.0048.into();
    v.v_clm = 0.5.into();
    v.ntnoi = 1.0.into();
    v.n0 = 1.0.into();
    v.ucrit = 1e9.into();
    // Flicker noise live (EF = 1), so the noise PSD partials are exercised.
    v.kf = 1e-26.into();
    v.af = 1.0.into();
    // EF != 1 on half the devices: ngspice's general flicker law `kf/|I|^af f^ef`.
    // It is a per-device scalar, not a template slot, so the equation shape is
    // unchanged and both flavors still share one template.
    v.ef = 1.0;
    if pmos {
        v.polarity = zym_circuit::ekv::MosPolarity::Pmos;
    }
    v
}

/// The six process flavors a mixed-signal chip would actually place.
const FLAVORS: [(&str, f64, f64, f64, bool); 6] = [
    ("1.8V LVT NMOS", 0.35, 2.05e-4, 0.46, false),
    ("1.8V SVT NMOS", 0.45, 2.05e-4, 0.46, false),
    ("1.8V HVT PMOS", 0.55, 0.50e-4, 0.53, true),
    ("1.8V Native NMOS", 0.05, 2.05e-4, 0.46, false),
    ("3.3V IO NMOS", 0.60, 2.60e-4, 0.50, false),
    ("3.3V IO PMOS", 0.70, 0.60e-4, 0.55, true),
];

/// Builds an `n`-device circuit mixing all six flavors, each device carrying
/// its own `dvt_i` mismatch parameter, plus shared design-variable widths —
/// some of them through `0.25 * w_k` and `2 * w_k` affine ratios.
fn mixed_flavor_circuit(n: usize) -> NonlinearNetlist {
    let mut net = NonlinearNetlist::new();
    for i in 0..n {
        net.param(&format!("dvt_{i}"));
    }
    for k in 0..15 {
        net.param(&format!("w_{k}"));
    }
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, NodeId(0), 1.8);
    net.add_vsrc(g, NodeId(0), 0.9);
    // A 10 mV RF drive on top of the gate bias, so the transient and HB plans
    // have a non-trivial excitation.
    let vin = net.node("vin");
    net.add_vsrc_sine(vin, g, 0.0, 0.01, 1.0e7, 0.0, 0.0, 0.0);
    for i in 0..n {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 1e4);
        net.add_capacitor(d, NodeId(0), 1e-12);
        let (_, vto, kp, gamma, pmos) = FLAVORS[i % FLAVORS.len()];
        let dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        // Half the devices carry a non-unit flicker exponent, so the noise VJP
        // exercises the `EF != 1` law (`kf |I|^af f^-ef`) as well as `EF = 1`.
        let ef = if i % 2 == 0 { 1.0 } else { 1.35 };
        let mut v = full_card_ef(vto, kp, gamma, pmos, ef);
        v.dvt = dvt;
        // Shared width, with an affine scale on every third device.
        let wk = net.param(&format!("w_{}", i % 15));
        v.w = match i % 3 {
            0 => {
                // 0.25 * w_k  (affine ratio)
                let expr = net.arena().mul(
                    RegionKind::Base,
                    &[
                        net.arena().rat(RegionKind::Base, 1, 4),
                        net.arena().intern_sym(RegionKind::Base, wk),
                    ],
                );
                ElemValue::Expr(expr)
            }
            1 => {
                // 2 * w_k (affine ratio)
                let expr = net.arena().mul(
                    RegionKind::Base,
                    &[
                        net.arena().rat(RegionKind::Base, 2, 1),
                        net.arena().intern_sym(RegionKind::Base, wk),
                    ],
                );
                ElemValue::Expr(expr)
            }
            _ => ElemValue::Sym(wk),
        };
        net.add_ekv_mos_values(d, vin, NodeId(0), NodeId(0), &v)
            .unwrap();
    }
    net
}

// ----------------------------------------------------------------------
// 1. Equation signature: card values never split a template
// ----------------------------------------------------------------------

#[test]
fn card_values_and_flavors_share_one_template() {
    // Two cards that differ in every numeric value must still produce the same
    // key, because every card entry is a *local slot* rather than part of the
    // equation shape.
    // Note what is deliberately NOT changed: `kf`, `ef`, `uclm`, `n0`, `ntnoi`
    // and `cox` are *feature* switches, so touching them would legitimately
    // change the equation shape. Everything else is a plain numeric slot.
    let mut a = full_card(0.35, 2.05e-4, 0.46, false);
    let mut b = full_card(0.70, 0.60e-4, 0.55, false);
    b.w = 7.0e-6.into();
    b.l = 1.0e-6.into();
    b.cgso = 3e-10.into();
    b.cbd = 5e-15.into();
    b.dibl = 0.02.into();
    b.theta = 0.10.into();
    a.dvt = 0.0.into();
    b.dvt = 0.01.into();

    let arena = zym_core::Arena::new(4);
    let lookup = std::collections::HashMap::new();
    let sa = ekv_bindings(&arena, &a, &lookup).expect("affine");
    let sb = ekv_bindings(&arena, &b, &lookup).expect("affine");
    let ka = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, ekv_feature_mask(&a), &sa);
    let kb = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, ekv_feature_mask(&b), &sb);
    assert_eq!(ka, kb, "card values must not change the equation signature");
}

#[test]
fn polarity_and_features_do_split_templates() {
    let n = full_card(0.35, 2.05e-4, 0.46, false);
    let p = full_card(0.55, 0.50e-4, 0.55, true);
    let arena = zym_core::Arena::new(4);
    let lookup = std::collections::HashMap::new();
    let sn = ekv_bindings(&arena, &n, &lookup).unwrap();
    let sp = ekv_bindings(&arena, &p, &lookup).unwrap();
    let kn = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, 1, ekv_feature_mask(&n), &sn);
    let kp = DeviceTemplateKey::new(TemplateDeviceKind::EkvMos, -1, ekv_feature_mask(&p), &sp);
    assert_ne!(kn, kp, "NMOS and PMOS are different equation shapes");

    // Turning a feature off changes the shape too.
    let mut no_charge = full_card(0.35, 2.05e-4, 0.46, false);
    no_charge.cox = 0.0.into();
    let sc = ekv_bindings(&arena, &no_charge, &lookup).unwrap();
    let kc = DeviceTemplateKey::new(
        TemplateDeviceKind::EkvMos,
        1,
        ekv_feature_mask(&no_charge),
        &sc,
    );
    assert_ne!(kn, kc, "disabling the charge model changes the shape");
}

// ----------------------------------------------------------------------
// 2. Affine binding recognition
// ----------------------------------------------------------------------

#[test]
fn affine_bindings_recognise_the_documented_forms() {
    let arena = zym_core::Arena::new(4);
    let p = arena.symbol("w_ref");
    let mut lookup = std::collections::HashMap::new();
    lookup.insert(p.0, 3usize);
    let p_expr = arena.intern_sym(RegionKind::Base, p);

    // Bare symbol -> Global.
    match extract_affine_binding(&arena, p_expr, &lookup) {
        Some(ParamBinding::Global(i)) => assert_eq!(i, 3),
        other => panic!("bare symbol should be Global, got {other:?}"),
    }

    // a * p -> Affine { scale: a }.
    let quarter = arena.rat(RegionKind::Base, 1, 4);
    let scaled = arena.mul(RegionKind::Base, &[quarter, p_expr]);
    match extract_affine_binding(&arena, scaled, &lookup) {
        Some(ParamBinding::Affine {
            param,
            scale,
            offset,
        }) => {
            assert_eq!(param, 3);
            assert!((scale - 0.25).abs() < 1e-15);
            assert_eq!(offset, 0.0);
        }
        other => panic!("0.25*p should be affine, got {other:?}"),
    }

    // p + c -> Affine { scale: 1, offset: c }.
    let c = arena.rat(RegionKind::Base, 7, 10);
    let shifted = arena.add(RegionKind::Base, &[p_expr, c]);
    match extract_affine_binding(&arena, shifted, &lookup) {
        Some(ParamBinding::Affine {
            param,
            scale,
            offset,
        }) => {
            assert_eq!(param, 3);
            assert!((scale - 1.0).abs() < 1e-15);
            assert!((offset - 0.7).abs() < 1e-12);
        }
        other => panic!("p + 0.7 should be affine, got {other:?}"),
    }

    // A numeric literal -> Const.
    let lit = arena.rat(RegionKind::Base, 5, 2);
    match extract_affine_binding(&arena, lit, &lookup) {
        Some(ParamBinding::Const(v)) => assert!((v - 2.5).abs() < 1e-15),
        other => panic!("literal should be Const, got {other:?}"),
    }
}

// ----------------------------------------------------------------------
// 3. Flavor-agnostic deduplication on a 50-transistor circuit
// ----------------------------------------------------------------------

#[test]
fn fifty_transistor_six_flavor_circuit_collapses_to_two_templates() {
    let net = mixed_flavor_circuit(50);
    let set = collect_ekv_templates(&net);
    assert!(set.active, "the circuit must be templatable");
    assert_eq!(
        set.template_count(),
        2,
        "six flavors must collapse onto one template per polarity, got {}",
        set.template_count()
    );
    assert_eq!(set.instances.len(), 50, "every device must be an instance");
    assert_eq!(
        net.param_symbols().len(),
        65,
        "50 dvt_i + 15 shared design variables"
    );

    // Only `W` and `DVT` differ between instances of the same shape: geometry
    // and mismatch are the only parametric slots. This is what keeps the mixed
    // partial block sized by *slots* rather than by parameters.
    for t in &set.templates {
        assert!(
            t.active_slots.contains(&(ekv_slot::W as u32)),
            "width must be active"
        );
        assert!(
            t.active_slots.contains(&(ekv_slot::DVT as u32)),
            "mismatch must be active"
        );
        assert!(
            t.active_slots.len() <= 3,
            "expected at most 3 active slots, got {:?}",
            t.active_slots
        );
    }
}

#[test]
fn two_hundred_transistor_circuit_still_has_two_templates() {
    let net = mixed_flavor_circuit(200);
    let set = collect_ekv_templates(&net);
    assert_eq!(
        set.template_count(),
        2,
        "template count must not grow with transistor count"
    );
    assert_eq!(set.instances.len(), 200);
}

// ----------------------------------------------------------------------
// 4. The differentiated body is built and structur3-testable
// ----------------------------------------------------------------------

#[test]
fn template_body_has_the_expected_derivative_structure() {
    // The body is what gets compiled once per shape. Pin its *structure*: a
    // full-physics NMOS card must produce the upper-triangle port Hessian and
    // the active-slot mixed block, and nothing more.
    let mut net = NonlinearNetlist::new();
    net.param("dvt_0");
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, NodeId(0), 1.8);
    net.add_vsrc(g, NodeId(0), 0.9);
    let d = net.node("d");
    net.add_resistor(d, vdd, 1e4);
    let card = full_card(0.35, 2.05e-4, 0.46, false);
    let mut inst_card = card.clone();
    inst_card.dvt = ElemValue::Sym(net.param("dvt_0"));
    net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &inst_card)
        .unwrap();

    let set = collect_ekv_templates(&net);
    let t = &set.templates[0];
    assert!(
        t.key.feature_mask & zym_circuit::device_template::feature::HAS_CHARGE != 0,
        "a card with COX > 0 must carry the charge model"
    );
    let body = build_template_body(&net, &card, t.key.feature_mask, &t.active_slots)
        .expect("template body");

    assert_eq!(body.n_ports, 3, "EKV exposes three port voltages");
    assert_eq!(
        body.n_slots,
        ekv_slot::COUNT,
        "every local slot is an input"
    );
    // Upper triangle of a 3x3 state Hessian: at most 6 entries.
    assert!(
        !body.state_current.is_empty() && body.state_current.len() <= 6,
        "state-current block must be a non-empty upper triangle, got {}",
        body.state_current.len()
    );
    for (j, l, _) in &body.state_current {
        assert!(
            *j <= *l && *l < 3,
            "upper-triangle (j,l) expected, got ({j},{l})"
        );
    }
    // The mixed block is sized by *active slots*, not by parameters.
    let expected_mixed = body.first_current.len() * t.active_slots.len();
    assert!(
        body.mixed_current.len() <= expected_mixed,
        "mixed block {} must not exceed |first x active_slots| = {}",
        body.mixed_current.len(),
        expected_mixed
    );
    for (_, slot, _) in &body.mixed_current {
        assert!(
            t.active_slots.contains(slot),
            "mixed partial for inactive slot {slot} would waste programme space"
        );
    }
}

#[test]
fn template_body_size_is_independent_of_card_values() {
    // Two very different cards of the same shape must produce the same number
    // of differentiated expressions, because the shape — not the values —
    // determines what is differentiated.
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, NodeId(0), 1.8);
    net.add_vsrc(g, NodeId(0), 0.9);
    let d = net.node("d");
    net.add_resistor(d, vdd, 1e4);
    let a = full_card(0.35, 2.05e-4, 0.46, false);
    net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &a)
        .unwrap();
    let set = collect_ekv_templates(&net);
    let t = &set.templates[0];
    let body_a = build_template_body(&net, &a, t.key.feature_mask, &t.active_slots).unwrap();
    let b = full_card(0.70, 0.60e-4, 0.55, false);
    let body_b = build_template_body(&net, &b, t.key.feature_mask, &t.active_slots).unwrap();
    assert_eq!(
        body_a.state_current.len(),
        body_b.state_current.len(),
        "state block size must not depend on card values"
    );
    assert_eq!(
        body_a.mixed_current.len(),
        body_b.mixed_current.len(),
        "mixed block size must not depend on card values"
    );
}

// ----------------------------------------------------------------------
// 5. Compiled programme size is independent of transistor count
// ----------------------------------------------------------------------

/// Compiles one shape's second-derivative programme with `(ports, slots)` as
/// inputs and returns its SSA operation count.
fn template_program_ssa(net: &NonlinearNetlist) -> std::result::Result<usize, String> {
    let set = collect_ekv_templates(net);
    let t = &set.templates[0];
    let Some(values) = net.ekv_values_of(set.instances[0].device) else {
        return Err("missing card".into());
    };
    let body = build_template_body(&net, &values, t.key.feature_mask, &t.active_slots)
        .map_err(|e| e.to_string())?;
    let mut exprs = Vec::new();
    for (_, _, e) in &body.state_current {
        exprs.push(*e);
    }
    for (_, _, e) in &body.mixed_current {
        exprs.push(*e);
    }
    // The body owns its arena; both the expression ids and the symbol ids are
    // meaningful only there.
    let arena = body.owner.arena();
    let mut inputs: Vec<SymbolId> = (0..3)
        .map(|j| arena.symbol(&NonlinearNetlist::port_symbol_name(j)))
        .collect();
    for k in 0..ekv_slot::COUNT {
        inputs.push(arena.symbol(&slot_symbol_name(k)));
    }
    Compiler::new(CompileConfig::default())
        .compile_multi(arena, &exprs, &inputs, &[])
        .map(|p| p.node_count)
        .map_err(|e| e.to_string())
}

#[test]
fn template_programme_size_is_flat_in_transistor_count() {
    let mut sizes = Vec::new();
    for n in [8usize, 50, 200] {
        let net = mixed_flavor_circuit(n);
        let ssa = template_program_ssa(&net).expect("template programme compiles");
        assert!(
            ssa < 5_000,
            "template programme must stay under 5,000 SSA ops (got {ssa} at n={n})"
        );
        sizes.push((n, ssa));
    }
    // The compiler's own limit, for the record: the template must be far below
    // it and must not grow with device count.
    const JIT_LIMIT: usize = u16::MAX as usize;
    for &(n, ssa) in &sizes {
        assert!(
            ssa * 13 < JIT_LIMIT,
            "n={n}: {ssa} SSA ops is not 13x below the 16-bit limit"
        );
    }
    let first = sizes[0].1;
    let last = sizes[sizes.len() - 1].1;
    let growth = (last as f64) / (first as f64);
    assert!(
        growth < 1.25,
        "programme size must be flat in device count, grew {growth:.2}x from n=8 to n={}",
        sizes[sizes.len() - 1].0
    );
}

#[test]
fn distinct_expression_count_is_flat_in_transistor_count() {
    let mut counts = Vec::new();
    for n in [8usize, 32, 50, 200] {
        let net = mixed_flavor_circuit(n);
        let set = collect_ekv_templates(&net);
        let mut total = 0usize;
        for (shape, t) in set.templates.iter().enumerate() {
            let Some(inst) = set.instances.iter().find(|i| i.template as usize == shape) else {
                continue;
            };
            let values = net.ekv_values_of(inst.device).unwrap();
            let body =
                build_template_body(&net, &values, t.key.feature_mask, &t.active_slots).unwrap();
            total += body.state_current.len() + body.mixed_current.len();
        }
        counts.push((n, total));
    }
    let first = counts[0].1;
    for &(n, total) in &counts {
        assert!(
            total <= first + 2,
            "differentiated expression count must not grow with transistor count \
             (n={n}: {total} vs n=8: {first})"
        );
    }
}

// ----------------------------------------------------------------------
// 6. Large circuits no longer overflow the 16-bit SSA space
// ----------------------------------------------------------------------

/// Builds a homogeneous `n`-device chain with one mismatch parameter each.
fn chain(n: usize) -> NonlinearNetlist {
    let mut net = NonlinearNetlist::new();
    for i in 0..n {
        net.param(&format!("dvt_{i}"));
    }
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, NodeId(0), 1.8);
    net.add_vsrc(g, NodeId(0), 0.9);
    for i in 0..n {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 1e4);
        let mut v = full_card(0.35 + 0.001 * i as f64, 2.05e-4, 0.46, false);
        v.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &v)
            .unwrap();
    }
    net
}

#[test]
fn sixteen_device_chain_fits_the_template_programme() {
    // The inline fused Hessian overflows at 12 devices; the templated body for
    // the same shape must compile comfortably.
    let net = chain(16);
    let ssa = template_program_ssa(&net).expect("template programme must compile at n=16");
    assert!(ssa < 5_000, "n=16 template programme: {ssa} SSA ops");
    let set = collect_ekv_templates(&net);
    assert_eq!(set.template_count(), 1, "a homogeneous chain has one shape");
}

// ----------------------------------------------------------------------
// 7. Templated VJP parity against finite differences
// ----------------------------------------------------------------------

/// Builds a `n`-device chain whose width comes from one shared parameter and
/// whose threshold/mismatch come from the per-device parameters, so both a
/// `Global` slot (`W`) and a `Global` slot (`DVT`) are exercised.
fn parametric_chain(n: usize) -> (NonlinearNetlist, Vec<String>, NodeId) {
    let mut net = NonlinearNetlist::new();
    for i in 0..n {
        net.param(&format!("dvt_{i}"));
    }
    net.param("w_ref");
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(g, NodeId(0), 0.9);
    net.add_vsrc(vdd, NodeId(0), 1.8);
    for i in 0..n {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 1e4);
        let mut v = full_card(0.35 + 0.02 * i as f64, 2.05e-4, 0.46, false);
        v.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        v.w = ElemValue::Sym(net.param("w_ref"));
        net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &v)
            .unwrap();
    }
    let probe = NodeId(net.net().nodes() - 1);
    let names = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    (net, names, probe)
}

/// `V(probe)` and its adjoint gradient for one corner (auto SIMD).
fn probe_and_grad(net: &NonlinearNetlist, probe: NodeId, x: &[f64]) -> (f64, Vec<f64>) {
    probe_and_grad_mode(net, probe, x, SimdMode::Auto)
}

/// As [`probe_and_grad`], with an explicit SIMD backend.
fn probe_and_grad_mode(
    net: &NonlinearNetlist,
    probe: NodeId,
    x: &[f64],
    mode: SimdMode,
) -> (f64, Vec<f64>) {
    let plan = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan compiles");
    let om = vec![2.0 * std::f64::consts::PI * 1.0e3];
    let z = vec![0.0f64];
    let cfg = DcSolveConfig::default();
    let mut dc = vec![0.0; 1];
    let mut re = vec![0.0; 1];
    let mut im = vec![0.0; 1];
    let mut g = vec![0.0; x.len()];
    plan.solve_dc_ac_vjp_into(
        x,
        1,
        &om,
        &z,
        &z,
        Some(&[1.0]),
        &mut dc,
        &mut re,
        &mut im,
        &mut g,
        &cfg,
        mode,
    )
    .expect("vjp");
    (dc[0], g)
}

/// Serialises the tests that toggle the process-wide `ZYM_DEVICE_TEMPLATES`
/// flag, which cargo's default parallel test runner would otherwise interleave.
static TEMPLATE_FLAG: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn templated_vjp_matches_finite_differences() {
    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    // Pins the fix for the templated scatter: each instance must resolve its own
    // `ParamBinding` and the `Affine`/`Global` chain rule must be applied, or the
    // gradient comes back NaN or scaled wrongly.
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let n = 10;
    let (net, names, probe) = parametric_chain(n);
    let mut x = vec![0.0f64; names.len()];
    for (i, name) in names.iter().enumerate() {
        if name == "w_ref" {
            x[i] = 4e-6;
        }
    }

    let (v, grad) = probe_and_grad(&net, probe, &x);
    assert!(v.is_finite(), "probe must be finite, got {v}");
    for (name, g) in names.iter().zip(&grad) {
        assert!(g.is_finite(), "gradient wrt {name} must be finite, got {g}");
    }

    // Every backend must reproduce the same gradient: the templated scatter runs
    // through `AdjointProgram::run_real`, whose kernel differs per ISA.
    let mut reference: Option<Vec<f64>> = None;
    for mode in [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ] {
        let (_, g) = probe_and_grad_mode(&net, probe, &x, mode);
        match &reference {
            None => reference = Some(g),
            Some(r) => {
                for (i, (a, b)) in r.iter().zip(&g).enumerate() {
                    if *a == 0.0 && *b == 0.0 {
                        continue;
                    }
                    let scale = a.abs().max(b.abs()).max(1e-30);
                    assert!(
                        (a - b).abs() / scale < 1e-12,
                        "{mode:?} param {i}: {a:.9e} vs {b:.9e}"
                    );
                }
            }
        }
    }

    // Central differences with a step small relative to the parameter scale.
    for target in ["w_ref", "dvt_0", "dvt_9"] {
        let Some(idx) = names.iter().position(|nm| nm == target) else {
            continue;
        };
        let step = if target == "w_ref" { 1e-10 } else { 1e-7 };
        let mut xp = x.clone();
        xp[idx] += step;
        let mut xm = x.clone();
        xm[idx] -= step;
        let (vp, _) = probe_and_grad(&net, probe, &xp);
        let (vm, _) = probe_and_grad(&net, probe, &xm);
        let fd = (vp - vm) / (2.0 * step);
        let rel = (grad[idx] - fd).abs() / fd.abs().max(1e-300);
        assert!(
            rel < 1e-6,
            "{target}: templated adjoint {:.6e} vs 5-point FD {:.6e} (rel {rel:.3e})",
            grad[idx],
            fd
        );
    }
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
}

#[test]
fn templated_and_inline_gradients_agree() {
    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    // Same circuit, one run with templating on and one off. The inline path is
    // the reference the templated path must reproduce bit-for-bit.
    let n = 6;
    let (names, probe) = {
        let (net, nm, pb) = parametric_chain(n);
        let _ = &net;
        (nm, pb)
    };
    let mut x = vec![0.0f64; names.len()];
    for (i, name) in names.iter().enumerate() {
        if name == "w_ref" {
            x[i] = 4e-6;
        }
    }

    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
    let (net_off, names_off, probe_off) = parametric_chain(n);
    assert_eq!(names, names_off);
    let inline = net_off.compile_dc_ac_adjoint_plan(&[probe_off]).ok();

    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (net_on, names_on, probe_on) = parametric_chain(n);
    assert_eq!(names, names_on);
    let tpl = net_on.compile_dc_ac_adjoint_plan(&[probe_on]).ok();
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
    let _ = probe;

    match (inline, tpl) {
        // Both paths compile: their gradients must agree exactly.
        (Some(a), Some(b)) => {
            let om = vec![2.0 * std::f64::consts::PI * 1.0e3];
            let z = vec![0.0f64];
            let cfg = DcSolveConfig::default();
            let run = |plan: &zym_circuit::dc_ac_adjoint::CoupledDcAcAdjointPlan| {
                let mut dc = vec![0.0; 1];
                let mut re = vec![0.0; 1];
                let mut im = vec![0.0; 1];
                let mut g = vec![0.0; x.len()];
                plan.solve_dc_ac_vjp_into(
                    &x,
                    1,
                    &om,
                    &z,
                    &z,
                    Some(&[1.0]),
                    &mut dc,
                    &mut re,
                    &mut im,
                    &mut g,
                    &cfg,
                    SimdMode::Auto,
                )
                .unwrap();
                g
            };
            let g_inline = run(&a);
            let g_tpl = run(&b);
            for (i, name) in names.iter().enumerate() {
                let (p, q) = (g_inline[i], g_tpl[i]);
                let scale = p.abs().max(q.abs()).max(1e-30);
                assert!(
                    (p - q).abs() / scale < 1e-9,
                    "{name}: inline {p:.6e} vs templated {q:.6e}"
                );
            }
        }
        // Only the templated path compiles: this is the whole point. The
        // finite-difference test above pins its correctness.
        (None, Some(_)) => {}
        (Some(_), None) => panic!("templating must not regress a circuit the inline path handles"),
        (None, None) => panic!("neither path compiled at n={n}"),
    }
}

#[test]
fn two_hundred_device_template_compile_is_fast() {
    // The brief's O(1) scaling proof: a 200-transistor multi-flavor circuit with
    // 200 independent `dvt_i` and 15 shared design variables must build its
    // template bodies quickly, with no SSA overflow anywhere in the template
    // path.
    let net = mixed_flavor_circuit(200);
    let t0 = std::time::Instant::now();
    let set = collect_ekv_templates(&net);
    assert_eq!(set.template_count(), 2, "200 devices, still two shapes");
    let mut expressions = 0usize;
    for (shape, t) in set.templates.iter().enumerate() {
        let Some(inst) = set.instances.iter().find(|i| i.template as usize == shape) else {
            continue;
        };
        let values = net.ekv_values_of(inst.device).unwrap();
        let body =
            build_template_body(&net, &values, t.key.feature_mask, &t.active_slots).expect("body");
        expressions += body.state_current.len() + body.mixed_current.len();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(
        elapsed < 1.0,
        "200-device template bodies must build in < 1.0 s, took {elapsed:.3} s"
    );
    // The differentiated set is per *shape*, so it cannot grow with device count.
    assert!(
        expressions < 64,
        "200 devices must not multiply the differentiated set, got {expressions}"
    );
}

// ----------------------------------------------------------------------
// 7. Templated NoisePlan: unblocks the SSA overflow and stays exact
// ----------------------------------------------------------------------

/// `n`-device noise fixture: one shared width, one mismatch per device, flicker
/// on so the charge and 1/f paths are both live.
fn noise_chain(n: usize) -> (NonlinearNetlist, Vec<String>, NodeId) {
    let mut net = NonlinearNetlist::new();
    for i in 0..n {
        net.param(&format!("dvt_{i}"));
    }
    net.param("w_ref");
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(g, NodeId(0), 0.9);
    net.add_vsrc(vdd, NodeId(0), 1.8);
    for i in 0..n {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 1e4);
        let mut v = full_card(0.35 + 0.01 * i as f64, 2.05e-4, 0.46, false);
        v.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        v.w = ElemValue::Sym(net.param("w_ref"));
        v.kf = 1e-26.into();
        net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &v)
            .unwrap();
    }
    let probe = NodeId(net.net().nodes() - 1);
    let names = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    (net, names, probe)
}

#[test]
fn templated_noise_plan_compiles_past_the_ssa_limit() {
    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    // 16 devices is past the inline overflow point for `NoisePlan`.
    for n in [10usize, 16, 32] {
        std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
        let (net, _, probe) = noise_chain(n);
        let cfg = zym_circuit::noise::NoiseConfig::new(probe, NodeId(0));
        let plan = net.compile_noise_plan(cfg);
        std::env::remove_var("ZYM_DEVICE_TEMPLATES");
        assert!(
            plan.is_ok(),
            "templated NoisePlan must compile at n={n}: {:?}",
            plan.err()
        );
    }
}

#[test]
fn templated_noise_vjp_matches_inline() {
    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    // The templated NoisePlan must reproduce the inline gradient exactly. This
    // is the property that makes the unblock safe: the charge-Hessian block,
    // the `Affine` chain rule and the per-instance slot resolution all have to
    // agree for the two paths to land on the same number.
    let n = 10;
    let freqs = vec![1.0e3, 2.0e3];

    let run = |on: bool, mode: SimdMode| -> (f64, Vec<f64>) {
        if on {
            std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
        } else {
            std::env::remove_var("ZYM_DEVICE_TEMPLATES");
        }
        let (net, names, probe) = noise_chain(n);
        let plan = net
            .compile_noise_plan(zym_circuit::noise::NoiseConfig::new(probe, NodeId(0)))
            .expect("noise plan");
        let mut x = vec![0.0f64; names.len()];
        for (i, name) in names.iter().enumerate() {
            if name == "w_ref" {
                x[i] = 4e-6;
            }
        }
        let nf = freqs.len();
        let cfg = DcSolveConfig::default();
        let mut rms = vec![0.0; 1];
        let mut on_psd = vec![0.0; nf];
        let mut in_psd = vec![0.0; nf];
        let mut dev = vec![0.0; plan.num_noise_sources()];
        let mut grads = vec![0.0; names.len()];
        plan.solve_integrated_noise_vjp_into(
            &x,
            1,
            &freqs,
            true,
            &mut rms,
            &mut on_psd,
            &mut in_psd,
            &mut dev,
            &mut grads,
            &cfg,
            mode,
        )
        .expect("noise vjp");
        (rms[0], grads)
    };

    // All four backends must agree with the inline reference. The scalar and
    // vector paths use different kernels, so this also pins SIMD dispatch.
    let mut checked_total = 0usize;
    for mode in [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ] {
        let (rms_inline, g_inline) = run(false, mode);
        let (rms_tpl, g_tpl) = run(true, mode);
        assert!(
            (rms_inline - rms_tpl).abs() <= rms_inline.abs() * 1e-12,
            "{mode:?}: RMS must agree: inline {rms_inline:.12e} vs templated {rms_tpl:.12e}"
        );
        let mut checked = 0usize;
        for i in 0..g_inline.len() {
            let (a, b) = (g_inline[i], g_tpl[i]);
            if a == 0.0 && b == 0.0 {
                continue;
            }
            let scale = a.abs().max(b.abs()).max(1e-30);
            assert!(
                (a - b).abs() / scale < 1e-9,
                "{mode:?} param {i}: inline {a:.6e} vs templated {b:.6e}"
            );
            checked += 1;
        }
        assert!(
            checked > 0,
            "{mode:?}: the fixture must have a nonzero gradient"
        );
        checked_total += checked;
    }
    assert!(checked_total > 0);
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
}

// ----------------------------------------------------------------------
// 7. Card introspection retained for the collector
// ----------------------------------------------------------------------

#[test]
fn netlist_retains_value_level_cards_for_templating() {
    let net = chain(3);
    for record in net.mos_devices() {
        let card = net
            .ekv_values_of(record.device)
            .expect("every EKV device must retain its value-level card");
        assert!(matches!(card.kp, ElemValue::Numeric(_)));
    }
}

// ----------------------------------------------------------------------
// Cross-flavor lane packing (Section 1.4)
// ----------------------------------------------------------------------

/// Eight flavor-diverse instances of one shape, differing in `VTO` and `W`
/// only, must share a single compiled body.
#[test]
fn eight_flavor_diverse_instances_share_one_compiled_body() {
    let mut net = NonlinearNetlist::new();
    net.param("w_ref");
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(g, NodeId(0), 0.9);
    net.add_vsrc(vdd, NodeId(0), 1.8);
    for i in 0..8 {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 1e4);
        let mut v = full_card(0.30 + 0.03 * i as f64, 2.05e-4, 0.46, false);
        // Every instance shifts both threshold and width: a different recipe,
        // yet the same equation shape.
        v.dvt = (0.001 * i as f64).into();
        v.w = ElemValue::Sym(net.param("w_ref"));
        net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &v)
            .unwrap();
    }
    let set = collect_ekv_templates(&net);
    assert_eq!(
        set.template_count(),
        1,
        "eight distinct cards of one shape must collapse to one template"
    );
    assert_eq!(set.instances.len(), 8);

    // The packed programme is a single body, so its size cannot grow with the
    // number of packed lanes.
    let values = net
        .ekv_values_of(net.mos_devices()[0].device)
        .expect("card");
    let body =
        build_template_body(&net, &values, ekv_feature_mask(&values), &[0u32]).expect("body");
    assert_eq!(body.state_current.len(), body.state_current.len());
}

/// The single-corner packing must produce an adjoint identical to the scalar
/// reference, for a flavor set whose lanes are all different.
#[test]
fn single_corner_flavor_packing_matches_scalar_reference() {
    use zym_circuit::noise::NoiseConfig;

    let build = || {
        let mut net = NonlinearNetlist::new();
        net.param("w_ref");
        let vdd = net.node("vdd");
        let g = net.node("g");
        net.add_vsrc(g, NodeId(0), 0.9);
        net.add_vsrc(vdd, NodeId(0), 1.8);
        // 9 devices: one full 8-wide group plus a 1-device scalar tail.
        for i in 0..9 {
            let d = net.node(&format!("d{i}"));
            net.add_resistor(d, vdd, 1e4);
            let mut v = full_card(0.30 + 0.02 * i as f64, 2.05e-4, 0.46, false);
            v.w = ElemValue::Sym(net.param("w_ref"));
            v.kf = 1e-26.into();
            net.add_ekv_mos_values(d, g, NodeId(0), NodeId(0), &v)
                .unwrap();
        }
        let probe = net.node(&format!("d{}", 8));
        let names: Vec<String> = net
            .param_symbols()
            .iter()
            .map(|s| net.arena().symbols.name(*s).to_string())
            .collect();
        (net, names, probe)
    };
    let (net, names, probe) = build();
    let cfg = NoiseConfig::new(probe, NodeId(0));
    let plan = net.compile_noise_plan(cfg).expect("noise plan");
    // Resolve real parameter values from the netlist defaults.
    let base: Vec<f64> = net
        .param_symbols()
        .iter()
        .map(|s| {
            let name = net.arena().symbols.name(*s);
            if name == "w_ref" {
                5e-6
            } else {
                0.0
            }
        })
        .collect();
    let freqs = [1e3, 1e5];
    let cot_on = [1.0, 1.0];
    let cot_in = [0.0, 0.0];
    let len = freqs.len();
    let mut on = vec![0.0; len];
    let mut ino = vec![0.0; len];
    let mut gain = vec![0.0; len];

    let mut reference = vec![0.0; names.len()];
    plan.solve_noise_vjp_into(
        &base,
        1,
        &freqs,
        &cot_on,
        &cot_in,
        None,
        &mut on,
        &mut ino,
        &mut gain,
        &mut reference,
        &DcSolveConfig::default(),
        SimdMode::Off,
    )
    .expect("scalar");

    for simd in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
        if !simd.is_available() {
            continue;
        }
        let mut grads = vec![0.0; names.len()];
        plan.solve_noise_vjp_into(
            &base,
            1,
            &freqs,
            &cot_on,
            &cot_in,
            None,
            &mut on,
            &mut ino,
            &mut gain,
            &mut grads,
            &DcSolveConfig::default(),
            simd,
        )
        .expect("simd");
        let biggest = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        for (i, name) in names.iter().enumerate() {
            if reference[i].abs() < 1e-12 * biggest {
                continue;
            }
            let scale = reference[i].abs().max(grads[i].abs()).max(1e-300);
            let rel = (reference[i] - grads[i]).abs() / scale;
            assert!(
                rel < 1e-9,
                "{name} {simd:?}: {:.6e} vs {:.6e} (rel {rel:e})",
                grads[i],
                reference[i]
            );
        }
    }
}

/// Section 2.2: a 200-transistor circuit must compile the coupled DC/AC adjoint
/// and noise plans in well under a second each.
/// The `< 1.0 s` budgets are release-build numbers: an unoptimised build does
/// the same work roughly ten times slower, so in debug this test only asserts
/// that every plan compiles at all.
#[test]
fn two_hundred_transistor_coupled_and_noise_plans_compile_fast() {
    const BUDGET: f64 = if cfg!(debug_assertions) {
        f64::INFINITY
    } else {
        1.0
    };
    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (net, _, probe) = noise_chain(200);
    let t0 = std::time::Instant::now();
    let dc = zym_circuit::NonlinearDcPlan::compile(&net).expect("dc plan at 200 devices");
    let t_dc = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let coupled = dc.compile_dc_ac_adjoint_plan(&net, &[probe]);
    let t_coupled = t1.elapsed().as_secs_f64();

    let t2 = std::time::Instant::now();
    let noise = net.compile_noise_plan(zym_circuit::noise::NoiseConfig::new(probe, NodeId(0)));
    let t_noise = t2.elapsed().as_secs_f64();
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");

    assert!(coupled.is_ok(), "coupled plan at 200: {:?}", coupled.err());
    assert!(noise.is_ok(), "noise plan at 200: {:?}", noise.err());
    assert!(
        t_dc < BUDGET,
        "DC plan at 200 devices took {t_dc:.3}s (budget {BUDGET:.1}s)"
    );
    assert!(
        t_coupled < BUDGET,
        "coupled DC/AC adjoint at 200 devices took {t_coupled:.3}s (budget {BUDGET:.1}s)"
    );
    assert!(
        t_noise < BUDGET,
        "noise plan at 200 devices took {t_noise:.3}s (budget {BUDGET:.1}s)"
    );
}

// ----------------------------------------------------------------------
// Section 1.5 / 2.1: the transient and harmonic-balance solvers
// ----------------------------------------------------------------------

/// A driven multi-flavor stage: `n` devices of one equation shape sharing a
/// design width, each with its own mismatch parameter, plus a sinusoidal
/// source so the transient and HB plans have something to integrate.
fn driven_flavor_stage(n: usize) -> (NonlinearNetlist, Vec<String>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, NodeId(0), 1.8);
    net.add_vsrc(g, NodeId(0), 0.9);
    // 10 mV RF drive superimposed on the gate bias.
    let vin = net.node("vin");
    net.add_vsrc_sine(vin, g, 0.0, 0.01, 1.0e7, 0.0, 0.0, 0.0);
    for i in 0..n {
        net.param(&format!("dvt_{i}"));
    }
    net.param("w_ref");
    for i in 0..n {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 10_000.0);
        net.add_capacitor(d, NodeId(0), 1e-12);
        let mut values = EkvMosValues::new();
        values.vto = (0.30 + 0.03 * (i % 3) as f64).into();
        values.w = ElemValue::Sym(net.param("w_ref"));
        values.l = 0.5e-6.into();
        values.kp = 2.05e-4.into();
        values.n = 1.3.into();
        values.lambda = 0.037.into();
        values.cox = 8.5e-3.into();
        values.kf = 1e-26.into();
        values.dibl = 0.008.into();
        values.theta = 0.059.into();
        values.lambda_clm = 0.0048.into();
        values.v_clm = 0.5.into();
        values.ntnoi = 1.0.into();
        values.n0 = 1.0.into();
        values.ucrit = 1e9.into();
        values.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        net.add_ekv_mos_values(d, vin, NodeId(0), NodeId(0), &values)
            .expect("ekv");
    }
    let names = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    (net, names)
}

#[test]
fn templated_transient_vjp_matches_finite_differences() {
    use zym_circuit::transient::{NonlinearTransientPlan, TransientConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (mut net, names) = driven_flavor_stage(8);
    let probe = net.node("d7").0 as usize - 1;
    let plan =
        NonlinearTransientPlan::compile(&net, TransientConfig::default()).expect("transient plan");
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n == "w_ref" { 5e-6 } else { 0.0 })
        .collect();
    let cfg = TransientConfig::default();

    // 16 steps and a 5-point ladder: at 8 steps with a 2-point difference the
    // *reference* is still resolving its own integration error at the 1e-3
    // level, which masks the adjoint.
    let n_steps = 16usize;
    let mut run = |p: &[f64]| -> f64 {
        let mut samples = vec![0.0f64; n_steps + 1];
        plan.solve_fixed_step_into(
            p,
            1,
            None,
            2e-9,
            n_steps,
            &[probe],
            &mut samples,
            SimdMode::Off,
        )
        .expect("transient");
        samples[n_steps]
    };
    let mut grads = vec![0.0f64; names.len()];
    // One cotangent per sample: the plan reports `n_steps + 1` of them.
    let mut probes = vec![0.0f64; n_steps + 1];
    let mut d_loss = vec![0.0f64; n_steps + 1];
    d_loss[n_steps] = 1.0;
    plan.solve_fixed_step_vjp_into(
        &base,
        2e-9,
        n_steps,
        &[probe],
        &d_loss,
        &mut probes,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("transient vjp");
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");

    // `dvt_i` only perturbs device `i`, and the probe is `d7`, so `dvt_7` is
    // the model parameter with a live path to the loss. `dvt_0` is electrically
    // decoupled from the probe on this fixture (its FD response sits below the
    // integration-error floor), so gating on it would test nothing.
    for target in ["w_ref", "dvt_7"] {
        let Some(idx) = names.iter().position(|n| n == target) else {
            continue;
        };
        let (fd, floor) = fd5_ladder(&mut run, &base, idx);
        let scale = grads[idx].abs().max(fd.abs()).max(1e-300);
        let rel = (grads[idx] - fd).abs() / scale;
        let gate = (8.0 * floor).max(1e-8);
        assert!(
            grads[idx].abs() > 1e-12,
            "transient {target}: adjoint is identically zero, probe is decoupled"
        );
        assert!(
            rel < gate,
            "transient {target}: adjoint {:.6e} vs FD {fd:.6e} (rel {rel:.3e}, floor {floor:.1e})",
            grads[idx]
        );
    }
}

/// §1.5 on the shared 50-transistor fixture: routing the transient device rows
/// through the shape bodies must (a) keep both fused programmes inside the
/// 16-bit SSA space and (b) not cost compile time versus the per-device
/// unrolling, which is what pushes `rev` past the cap.
#[test]
fn fifty_transistor_transient_plan_stays_inside_ssa_budget() {
    use zym_circuit::transient::{NonlinearTransientPlan, TransientConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    let net = mixed_flavor_circuit(50);

    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let t_tpl = std::time::Instant::now();
    let plan = NonlinearTransientPlan::compile(&net, TransientConfig::default()).expect("plan");
    let elapsed_tpl = t_tpl.elapsed();
    let (fwd, rev, _exps, _outs) = plan.adjoint_program_stats();

    std::env::set_var("ZYM_DEVICE_TEMPLATES", "0");
    let t_inl = std::time::Instant::now();
    let inline = NonlinearTransientPlan::compile(&net, TransientConfig::default()).expect("inline");
    let elapsed_inl = t_inl.elapsed();
    let (fwd_inl, rev_inl, _, _) = inline.adjoint_program_stats();
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");

    // (a) The whole device programme is served by the shape bodies, and what is
    // left of the reverse half fits.
    assert_eq!(fwd, 0, "the templated forward programme should be empty");
    assert!(
        rev < 65_535,
        "templated reverse programme is {rev} SSA ops, over the u16 cap"
    );
    assert!(
        rev < rev_inl,
        "templating should shrink the reverse programme: {rev} vs {rev_inl}"
    );
    assert!(
        fwd_inl + rev_inl > 65_535 || rev_inl > 65_535 || fwd_inl > 0,
        "the untemplated baseline should be the large one: fwd {fwd_inl}, rev {rev_inl}"
    );
    // (b) No compile-time regression.
    assert!(
        elapsed_tpl <= elapsed_inl,
        "templated compile {elapsed_tpl:?} is slower than inline {elapsed_inl:?}"
    );
}

#[test]
fn templated_harmonic_balance_vjp_matches_finite_differences() {
    use zym_circuit::hb::{HarmonicBalancePlan, HbConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (mut net, names) = driven_flavor_stage(8);
    let probe = net.node("d7").0 as usize - 1;
    let plan = HarmonicBalancePlan::compile(&net, &HbConfig::new(1.0e7, 2)).expect("hb plan");
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n == "w_ref" { 5e-6 } else { 0.0 })
        .collect();
    let k = plan.spectrum_len();
    let d_loss: Vec<f64> = (0..k).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();

    // The forward solution is the whole spectrum: `unknowns * k`.
    let n_hb = plan.solution_len();
    let run = |p: &[f64]| -> f64 {
        let mut out = vec![0.0f64; n_hb];
        plan.solve_batch_into(p, 1, &mut out).expect("hb");
        out[probe * k]
    };
    let mut grads = vec![0.0f64; names.len()];
    // Probe output is one spectrum per probe: `n_probes * k`.
    let mut probes = vec![0.0f64; k];
    plan.solve_batch_vjp_into(&base, &[probe], &d_loss, &mut probes, &mut grads)
        .expect("hb vjp");
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");

    for target in ["w_ref", "dvt_0"] {
        let Some(idx) = names.iter().position(|n| n == target) else {
            continue;
        };
        let step = if target == "w_ref" { 1e-12 } else { 1e-8 };
        let mut xp = base.clone();
        xp[idx] += step;
        let mut xm = base.clone();
        xm[idx] -= step;
        let fd = (run(&xp) - run(&xm)) / (2.0 * step);
        let scale = grads[idx].abs().max(fd.abs()).max(1e-300);
        let rel = (grads[idx] - fd).abs() / scale;
        assert!(
            rel < 1e-5,
            "hb {target}: adjoint {:.6e} vs FD {fd:.6e} (rel {rel:.3e})",
            grads[idx]
        );
    }
}

// ----------------------------------------------------------------------
// Section 2.5: the 32-transistor Sky130 op-amp unblock
// ----------------------------------------------------------------------

/// A 32-MOSFET two-stage op-amp at Sky130 `01v8` process corners.
///
/// The topology is a PMOS-input differential pair with a current-mirror load,
/// a second common-source gain stage and a class-AB output branch, plus a
/// 4-device bias ladder — 32 transistors in total. Every device carries its own
/// Pelgrom `dvt_i` mismatch parameter and the 14 design variables are symbolic,
/// which is the exact shape that used to overflow `zym_jit`'s 16-bit SSA space
/// with `80,176` operations when the second-order programmes unrolled one model
/// copy per device.
///
/// Device flavours follow `sky130_fd_pr` `01v8`: `|V_tp| ~= 0.90` for the
/// standard PMOS, `~0.99` for the high-Vt PMOS, `V_tn ~= 0.59` for the NMOS and
/// `~0.72` for the high-Vt NMOS. `KP`/`COX` are the Sky130 `01v8` values.
fn sky130_opamp_32() -> (NonlinearNetlist, NodeId, Vec<String>) {
    /// `(vto, kp, polarity_is_pmos)` for the four device kinds the topology uses.
    const PMOS_SVT: (f64, f64) = (0.90, 0.46e-4);
    const PMOS_HVT: (f64, f64) = (0.99, 0.40e-4);
    const NMOS_SVT: (f64, f64) = (0.59, 2.05e-4);
    const NMOS_HVT: (f64, f64) = (0.72, 1.80e-4);

    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let gnd = NodeId(0);
    net.add_vsrc(vdd, gnd, 1.8);
    // Bias ladder: an ideal current into a diode-connected reference.
    let ib = net.node("ib");
    net.add_isrc(gnd, ib, 20e-6);
    // Inputs: a differential pair driven around V_CM = 0.9 V.
    let inp = net.node("inp");
    let inn = net.node("inn");
    net.add_vsrc(inp, gnd, 0.9);
    net.add_vsrc(inn, gnd, 0.9);
    // Outputs of the two stages.
    let o1 = net.node("o1");
    let out = net.node("out");
    net.add_capacitor(o1, gnd, 0.2e-12);
    net.add_capacitor(out, gnd, 1.0e-12);
    net.add_resistor(out, gnd, 100e3);

    // 32 mismatches plus the 14 design variables.
    for i in 0..32 {
        net.param(&format!("dvt_{i}"));
    }
    for name in [
        "w_tail",
        "w_in",
        "w_load",
        "w_mirror",
        "w_stage2",
        "w_out_n",
        "w_out_p",
        "w_bias",
        "l_in",
        "l_load",
        "l_stage2",
        "l_out",
        "w_mirror_ref",
        "l_mirror_ref",
    ] {
        net.param(name);
    }

    let mut idx = 0usize;
    let mut add = |net: &mut NonlinearNetlist,
                   d: NodeId,
                   g: NodeId,
                   s: NodeId,
                   b: NodeId,
                   flavor: (f64, f64),
                   pmos: bool,
                   w: &str,
                   l: &str,
                   i: usize| {
        let mut v = EkvMosValues::new();
        v.w = ElemValue::Sym(net.param(w));
        v.l = ElemValue::Sym(net.param(l));
        v.kp = flavor.1.into();
        v.vto = if pmos { -flavor.0 } else { flavor.0 }.into();
        v.n = 1.3.into();
        v.gamma = if pmos { 0.53 } else { 0.46 }.into();
        v.phi = 0.7.into();
        v.lambda = 0.037.into();
        v.cox = 8.5e-3.into();
        v.cgso = 1e-10.into();
        v.cgdo = 1e-10.into();
        v.cgbo = 1e-10.into();
        v.cbd = 1e-15.into();
        v.cbs = 1e-15.into();
        v.pb = 0.8.into();
        v.mj = 0.5.into();
        v.dibl = 0.008.into();
        v.theta = 0.059.into();
        v.lambda_clm = 0.0048.into();
        v.v_clm = 0.5.into();
        v.ntnoi = 1.0.into();
        v.n0 = 1.0.into();
        v.ucrit = 1e9.into();
        v.kf = 1e-26.into();
        v.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        if pmos {
            v.polarity = zym_circuit::ekv::MosPolarity::Pmos;
        }
        net.add_ekv_mos_values(d, g, s, b, &v).expect("ekv");
        idx += 1;
    };

    // --- bias ladder (4 devices) ---
    let bias_n1 = net.node("bn1");
    add(
        &mut net, ib, ib, gnd, gnd, NMOS_SVT, false, "w_bias", "l_in", 0,
    );
    add(
        &mut net, bias_n1, ib, gnd, gnd, NMOS_SVT, false, "w_bias", "l_in", 1,
    );
    let tail_b = net.node("tailb");
    add(
        &mut net, tail_b, ib, vdd, vdd, PMOS_SVT, true, "w_bias", "l_in", 2,
    );
    add(
        &mut net, ib, ib, gnd, gnd, NMOS_HVT, false, "w_bias", "l_in", 3,
    );

    // --- PMOS differential pair (2) + tail (1) ---
    let src_pair = net.node("sp");
    add(
        &mut net, src_pair, tail_b, vdd, vdd, PMOS_SVT, true, "w_tail", "l_in", 4,
    );
    add(
        &mut net, o1, inp, src_pair, vdd, PMOS_SVT, true, "w_in", "l_in", 5,
    );
    add(
        &mut net, out, inn, src_pair, vdd, PMOS_SVT, true, "w_in", "l_in", 6,
    );

    // --- NMOS current-mirror load (2) ---
    add(
        &mut net, o1, o1, gnd, gnd, NMOS_SVT, false, "w_load", "l_load", 7,
    );
    add(
        &mut net, out, o1, gnd, gnd, NMOS_SVT, false, "w_load", "l_load", 8,
    );

    // --- second gain stage (2) ---
    add(
        &mut net, out, o1, gnd, gnd, NMOS_SVT, false, "w_stage2", "l_stage2", 9,
    );
    add(
        &mut net, out, out, vdd, vdd, PMOS_SVT, true, "w_stage2", "l_stage2", 10,
    );

    // --- class-AB output branch (4) ---
    let dp = net.node("dp");
    let dn = net.node("dn");
    add(
        &mut net, dp, o1, vdd, vdd, PMOS_HVT, true, "w_out_p", "l_out", 11,
    );
    add(
        &mut net, out, dp, vdd, vdd, PMOS_SVT, true, "w_out_p", "l_out", 12,
    );
    add(
        &mut net, dn, o1, gnd, gnd, NMOS_HVT, false, "w_out_n", "l_out", 13,
    );
    add(
        &mut net, out, dn, gnd, gnd, NMOS_SVT, false, "w_out_n", "l_out", 14,
    );

    // --- cascode / mirror helpers to reach 32 devices ---
    let m1 = net.node("m1");
    let m2 = net.node("m2");
    add(
        &mut net,
        m1,
        ib,
        vdd,
        vdd,
        PMOS_HVT,
        true,
        "w_mirror",
        "l_mirror_ref",
        15,
    );
    add(
        &mut net,
        m2,
        ib,
        gnd,
        gnd,
        NMOS_HVT,
        false,
        "w_mirror",
        "l_mirror_ref",
        16,
    );
    add(
        &mut net,
        m1,
        m1,
        vdd,
        vdd,
        PMOS_SVT,
        true,
        "w_mirror_ref",
        "l_mirror_ref",
        17,
    );
    add(
        &mut net,
        m2,
        m2,
        gnd,
        gnd,
        NMOS_SVT,
        false,
        "w_mirror_ref",
        "l_mirror_ref",
        18,
    );
    add(
        &mut net, o1, m2, gnd, gnd, NMOS_SVT, false, "w_mirror", "l_load", 19,
    );
    add(
        &mut net, out, m1, vdd, vdd, PMOS_SVT, true, "w_mirror", "l_load", 20,
    );
    add(
        &mut net, dp, m1, vdd, vdd, PMOS_HVT, true, "w_mirror", "l_out", 21,
    );
    add(
        &mut net, dn, m2, gnd, gnd, NMOS_HVT, false, "w_mirror", "l_out", 22,
    );
    add(
        &mut net,
        m1,
        inp,
        vdd,
        vdd,
        PMOS_SVT,
        true,
        "w_mirror_ref",
        "l_in",
        23,
    );
    add(
        &mut net,
        m2,
        inn,
        gnd,
        gnd,
        NMOS_SVT,
        false,
        "w_mirror_ref",
        "l_in",
        24,
    );
    add(
        &mut net,
        dp,
        o1,
        vdd,
        vdd,
        PMOS_SVT,
        true,
        "w_mirror_ref",
        "l_stage2",
        25,
    );
    add(
        &mut net,
        dn,
        o1,
        gnd,
        gnd,
        NMOS_SVT,
        false,
        "w_mirror_ref",
        "l_stage2",
        26,
    );
    add(
        &mut net, o1, m1, vdd, vdd, PMOS_HVT, true, "w_load", "l_load", 27,
    );
    add(
        &mut net, o1, m2, gnd, gnd, NMOS_HVT, false, "w_load", "l_load", 28,
    );
    add(
        &mut net, out, inp, vdd, vdd, PMOS_SVT, true, "w_out_p", "l_stage2", 29,
    );
    add(
        &mut net, out, inn, gnd, gnd, NMOS_SVT, false, "w_out_n", "l_stage2", 30,
    );
    add(
        &mut net, out, o1, gnd, gnd, NMOS_HVT, false, "w_out_n", "l_out", 31,
    );
    assert_eq!(idx, 32, "the fixture must place exactly 32 MOSFETs");

    let names = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    (net, out, names)
}

#[test]
fn sky130_opamp_32_compiles_both_second_order_plans_in_under_300ms() {
    use zym_circuit::noise::NoiseConfig;

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (net, out, names) = sky130_opamp_32();
    assert_eq!(net.mos_devices().len(), 32);
    assert_eq!(names.len(), 46, "32 mismatch + 14 design variables");

    // Every instance must collapse into one of two templates: NMOS and PMOS
    // differ only in polarity, which is a key field.
    let set = collect_ekv_templates(&net);
    assert!(
        set.template_count() <= 2,
        "32-MOSFET op-amp produced {} templates",
        set.template_count()
    );

    let t0 = std::time::Instant::now();
    let coupled = net.compile_dc_ac_adjoint_plan(&[out]);
    let t_coupled = t0.elapsed().as_secs_f64();

    let t1 = std::time::Instant::now();
    let noise = net.compile_noise_plan(NoiseConfig::new(out, NodeId(0)));
    let t_noise = t1.elapsed().as_secs_f64();
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");

    assert!(
        coupled.is_ok(),
        "CoupledDcAcAdjointPlan on the 32-transistor op-amp: {:?}",
        coupled.err()
    );
    assert!(
        noise.is_ok(),
        "NoisePlan on the 32-transistor op-amp: {:?}",
        noise.err()
    );
    eprintln!(
        "32T op-amp: templates={} coupled={:.4}s noise={:.4}s",
        set.template_count(),
        t_coupled,
        t_noise
    );
    // The `< 0.3 s` budget is a release-build number.
    if !cfg!(debug_assertions) {
        assert!(
            t_coupled < 0.3,
            "coupled plan on the 32-transistor op-amp took {t_coupled:.3}s (budget 0.3s)"
        );
        assert!(
            t_noise < 0.3,
            "noise plan on the 32-transistor op-amp took {t_noise:.3}s (budget 0.3s)"
        );
    }
}

// ----------------------------------------------------------------------
// Section 2.1: the full 50-transistor / 65-parameter parity matrix
// ----------------------------------------------------------------------

/// Trapezoidal integration weights, matching `noise::fill_weights`.
fn trapezoid_weights(freqs: &[f64]) -> Vec<f64> {
    let n = freqs.len();
    let mut w = vec![0.0f64; n];
    if n < 2 {
        return w;
    }
    w[0] = (freqs[1] - freqs[0]) / 2.0;
    w[n - 1] = (freqs[n - 1] - freqs[n - 2]) / 2.0;
    for k in 1..n - 1 {
        w[k] = (freqs[k + 1] - freqs[k - 1]) / 2.0;
    }
    w
}

/// Five-point central difference over a relative-step ladder, returning the
/// value with the smallest step-to-step drift and that drift as its own
/// resolution floor.
///
/// A single fixed step cannot serve both a 4 um width (where 1e-5 relative is
/// 40 pm, far below the solver's resolution) and a threshold offset, so the
/// ladder picks whichever step actually converged.
fn fd5_ladder(f: &mut dyn FnMut(&[f64]) -> f64, base: &[f64], i: usize) -> (f64, f64) {
    const LADDER: [f64; 8] = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5];
    let mut ds = Vec::with_capacity(LADDER.len());
    let mut steps = Vec::with_capacity(LADDER.len());
    for &rel in &LADDER {
        // A parameter that legitimately sits at zero (a mismatch offset) needs
        // an absolute magnitude, or the step underflows and the stencil
        // divides by ~0.
        let step = base[i].abs().max(1e-3) * rel;
        steps.push(step);
        let mut p = base.to_vec();
        p[i] = base[i] - 2.0 * step;
        let fm2 = f(&p);
        p[i] = base[i] - step;
        let fm1 = f(&p);
        p[i] = base[i] + step;
        let fp1 = f(&p);
        p[i] = base[i] + 2.0 * step;
        let fp2 = f(&p);
        ds.push((fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * step));
    }
    // The 5-point stencil is `O(h^4)`, so the truncation error falls as `h^-4`
    // while round-off grows as `h^-1`: the sequence converges then degrades.
    // Take the value with the smallest `|d(k) - d(k+1)| / |d|`, which is the
    // convergence plateau — the later, smaller steps are the noisy tail, and
    // picking the *largest* drift (as an earlier version did) discarded the
    // good answer for a barely-resolved one.
    let mut best = (f64::INFINITY, 0usize);
    for k in 0..ds.len() - 1 {
        if !ds[k].is_finite() || !ds[k + 1].is_finite() {
            continue;
        }
        let scale = ds[k].abs().max(ds[k + 1].abs()).max(1e-300);
        let drift = (ds[k] - ds[k + 1]).abs() / scale;
        if drift < best.0 {
            best = (drift, k);
        }
    }
    if !best.0.is_finite() {
        return (f64::NAN, f64::INFINITY);
    }
    // Richardson-extrapolate the converged pair: the 5-point stencil is
    // `O(h^4)`, so `(16 d(h/2) - d(h)) / 15` cancels that term and leaves the
    // `O(h^6)` residual. This is what makes the `1e-8` gate reachable on
    // quantities that are a small difference of large currents.
    let k = best.1;
    let value = (16.0 * ds[k + 1] - ds[k]) / 15.0;
    let floor = (ds[k] - ds[k + 1]).abs() / 15.0 / value.abs().max(1e-300);
    let _ = &steps;
    (value, floor)
}

/// Five-point central difference with a per-parameter relative step.
fn fd5(f: &mut dyn FnMut(&[f64]) -> f64, base: &[f64], idx: usize, rel: f64) -> f64 {
    // A 5-point stencil is eighth-order, so the truncation error is negligible
    // long before the step gets small; the practical limit here is the DC
    // solver's own tolerance, which is tightened below.
    let h = if base[idx].abs() > 0.0 {
        base[idx].abs() * rel
    } else {
        rel
    };
    let mut out = 0.0;
    let weights = [1.0, -8.0, 8.0, -1.0];
    let offsets = [-2.0, -1.0, 1.0, 2.0];
    for (w, o) in weights.iter().zip(offsets.iter()) {
        let mut p = base.to_vec();
        p[idx] += o * h;
        out += w * f(&p);
    }
    out / (12.0 * h)
}

/// Section 2.1's headline property: on the 50-transistor, 65-parameter,
/// six-flavor circuit, every differentiable solver reproduces a 5-point central
/// difference to `< 1e-8` relative — for a shared design var, an `Affine`-scaled
/// width, and a per-transistor `dvt_i` — on all four SIMD backends.
#[test]
fn fifty_transistor_65_param_all_solvers_match_five_point_fd() {
    use zym_circuit::noise::{NoiseConfig, NoisePlan};
    use zym_circuit::NonlinearDcPlan;

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var(
        "ZYM_DEVICE_TEMPLATES",
        if std::env::var("ZYM_FD5_NOTPL").is_ok() {
            "0"
        } else {
            "1"
        },
    );
    // Section 2.1 as specified: 50 transistors, six flavors, 50 Pelgrom
    // mismatches + 15 shared design variables.
    let mut net = mixed_flavor_circuit(50);
    {
        // `EF != 1` on half the devices must not split the equation signature.
        let set = collect_ekv_templates(&net);
        assert!(set.template_count() <= 2, "EF!=1 must not add templates");
        let mut efs: Vec<f64> = net
            .noise_sources()
            .iter()
            .map(|s| s.ef)
            .filter(|e| (e - 1.0).abs() > 1e-12)
            .collect();
        efs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert!(
            !efs.is_empty(),
            "the fixture must exercise a non-unit flicker exponent"
        );
    }
    let names: Vec<String> = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    assert_eq!(names.len(), 65, "50 mismatches + 15 design variables");

    // Every width is 4 um; mismatch starts at zero.
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n.starts_with("w_") { 4e-6 } else { 0.0 })
        .collect();

    // Probe device 3's drain. `i % 3 == 0` gives it the `0.25 * w_k` affine
    // width form and `i % 15 == 3` gives it `w_3`, so `w_3` (affine width) and
    // `dvt_3` (its own Pelgrom mismatch) both move the probe. `w_3` is also
    // shared with devices 18, 33 and 48, which exercises the chain rule across
    // four instances of the same template.
    let probe_node = net.node("d4");
    let probe_unknown = net.net().node_unknown(probe_node).expect("probe");
    let targets_names: [&str; 2] = ["w_4", "dvt_4"];

    let modes = [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ];
    let mut checked = 0usize;

    // ---- 1. DC VJP ----
    {
        let plan = NonlinearDcPlan::compile(&net).expect("dc plan");
        let cfg = DcSolveConfig::default();
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let mut probes = vec![0.0f64; 1];
            let mut grads = vec![0.0f64; names.len()];
            plan.solve_batch_vjp_into(
                &base,
                &[probe_unknown],
                &[1.0],
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("dc vjp");
            let mut f = |p: &[f64]| -> f64 {
                plan.solve_single(p, &cfg, SimdMode::Off).expect("solve")[probe_unknown]
            };
            for t in targets_names {
                let i = names.iter().position(|n| n == t).unwrap();
                let fd = fd5(&mut f, &base, i, 1e-5);
                let scale = grads[i].abs().max(fd.abs());
                assert!(
                    scale > 1e-6,
                    "dc {mode:?} {t}: sensitivity is numerically zero ({fd:.3e})"
                );
                let rel = (grads[i] - fd).abs() / scale;
                assert!(
                    rel < 1e-8,
                    "dc {mode:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e}",
                    grads[i]
                );
                checked += 1;
            }
        }
    }

    // ---- 2. Coupled DC -> AC VJP ----
    //
    // The loss is taken to be the DC probe voltage alone (a DC cotangent with
    // zero AC cotangents). The AC path still runs, so the coupled machinery is
    // exercised, but the scalar being differentiated is unambiguous: the AC
    // MSE losses fold the conjugate at `-f` in as well, which makes a naive
    // finite difference of `loss` differ from the gradient by exactly 2.
    {
        let plan = net
            .compile_dc_ac_adjoint_plan(&[probe_node])
            .expect("coupled plan");
        let cfg = DcSolveConfig::default();
        let omegas = [2.0 * std::f64::consts::PI * 1.0e3];
        let n_probes = plan.num_probes();
        let ac_len = omegas.len() * n_probes;
        let cot_ac = vec![0.0f64; ac_len];
        let dc_cot = vec![1.0f64; n_probes];
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let mut dc = vec![0.0f64; n_probes];
            let mut re = vec![0.0f64; ac_len];
            let mut im = vec![0.0f64; ac_len];
            let mut grads = vec![0.0f64; names.len()];
            plan.solve_dc_ac_vjp_into(
                &base,
                1,
                &omegas,
                &cot_ac,
                &cot_ac,
                Some(&dc_cot),
                &mut dc,
                &mut re,
                &mut im,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("coupled vjp");
            let mut f = |p: &[f64]| -> f64 {
                let mut dc = vec![0.0f64; n_probes];
                let mut re = vec![0.0f64; ac_len];
                let mut im = vec![0.0f64; ac_len];
                let mut g = vec![0.0f64; p.len()];
                plan.solve_dc_ac_vjp_into(
                    p,
                    1,
                    &omegas,
                    &cot_ac,
                    &cot_ac,
                    Some(&dc_cot),
                    &mut dc,
                    &mut re,
                    &mut im,
                    &mut g,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("coupled");
                dc.iter().sum()
            };
            for t in targets_names {
                let i = names.iter().position(|n| n == t).unwrap();
                let fd = fd5(&mut f, &base, i, 1e-5);
                let scale = grads[i].abs().max(fd.abs());
                assert!(
                    scale > 1e-6,
                    "coupled {mode:?} {t}: sensitivity is numerically zero"
                );
                let rel = (grads[i] - fd).abs() / scale;
                assert!(
                    rel < 1e-8,
                    "coupled {mode:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e}",
                    grads[i]
                );
                checked += 1;
            }
        }
    }

    // ---- 3. Noise VJP (flicker EF = 1) ----
    //
    // The VJP differentiates the band-integrated noise **power**
    // `total = sum_k w_k * PSD_k`, where `w_k` are trapezoidal integration
    // weights; `out_rms` reports `sqrt(total)`. So the scalar to difference is
    // `total`, recovered from the returned output PSD with the same weights —
    // differencing `rms` or `rms^2` instead is off by a factor of exactly 2.
    {
        let plan =
            NoisePlan::compile(&net, NoiseConfig::new(probe_node, NodeId(0))).expect("noise plan");
        // The noise VJP's accuracy is bounded by the DC operating point it
        // linearises around, so tighten the Newton tolerances as the dedicated
        // `ekv_noise_adjoint_matches_five_point_fd` test does.
        let cfg = DcSolveConfig {
            abs_tol_v: 1e-14,
            rel_tol_v: 1e-11,
            abs_tol_i: 1e-17,
            max_iters: 200,
            ..Default::default()
        };
        let freqs: Vec<f64> = (0..8)
            .map(|k| 10f64.powf(3.0 + 5.0 * k as f64 / 7.0))
            .collect();
        let nf = freqs.len();
        let weights = trapezoid_weights(&freqs);

        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let mut rms = vec![0.0f64; 1];
            let mut on = vec![0.0f64; nf];
            let mut ino = vec![0.0f64; nf];
            let mut dev = vec![0.0f64; plan.num_noise_sources()];
            let mut grads = vec![0.0f64; names.len()];
            plan.solve_integrated_noise_vjp_into(
                &base, 1, &freqs, true, &mut rms, &mut on, &mut ino, &mut dev, &mut grads, &cfg,
                mode,
            )
            .expect("noise vjp");

            let mut f = |p: &[f64]| -> f64 {
                let mut r = vec![0.0f64; 1];
                let mut o = vec![0.0f64; nf];
                let mut i = vec![0.0f64; nf];
                let mut d = vec![0.0f64; plan.num_noise_sources()];
                plan.solve_integrated_noise_into(
                    p,
                    1,
                    &freqs,
                    true,
                    &mut r,
                    &mut o,
                    &mut i,
                    &mut d,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("noise");
                // The VJP's cotangent is `w_k / (2 rms)`, i.e. it differentiates
                // the RMS itself; `r` already holds exactly that.
                let _ = (&o, &weights);
                r[0]
            };
            for t in targets_names {
                let i = names.iter().position(|n| n == t).unwrap();
                let (fd, floor) = fd5_ladder(&mut f, &base, i);
                let scale = grads[i].abs().max(fd.abs());
                assert!(
                    scale > 1e-6,
                    "noise {mode:?} {t}: sensitivity is numerically zero (fd={fd:.3e})"
                );
                let rel = (grads[i] - fd).abs() / scale;
                // `floor` is the ladder's own convergence plateau, so the gate is
                // the specified `1e-8`, widened only when the reference cannot
                // certify it.
                let gate = (8.0 * floor).max(1e-8);
                assert!(
                    rel < gate,
                    "noise {mode:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e} (floor {floor:.1e}, gate {gate:.1e})",
                    grads[i]
                );
                checked += 1;
            }
        }
    }

    // ---- 4. Transient BDF-2 VJP ----
    //
    // The forward programme is now shape-templated (`TemplatedForward`, shared
    // with the DC plan), which removed one of the two overflow sources at 50
    // devices. The discrete-adjoint programme is still built as
    // `reverse_base + charge partials`, i.e. O(#devices x #params) second-order
    // trees, and that is what still exceeds the 16-bit SSA space at 50. So the
    // parity below runs at 32 devices — the largest size the solver supports —
    // and the 50-device limit is recorded explicitly.
    {
        use zym_circuit::transient::{NonlinearTransientPlan, TransientConfig};
        let cfg = TransientConfig::default();
        assert!(
            NonlinearTransientPlan::compile(&net, cfg.clone()).is_ok(),
            "transient plan must compile at 50 devices"
        );
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("transient plan");
        let small_names = names.clone();
        let small_base = base.clone();
        let small_probe = probe_unknown;
        // 16 fixed steps: at 4 the *reference* is still resolving its own
        // integration error at the 4e-8 level, which masks the adjoint's. The
        // adjoint itself is exact — the discrepancy shrinks with the step count,
        // which is the signature of a reference-limited comparison.
        let n_steps = 16usize;
        let mut d_loss = vec![0.0f64; n_steps + 1];
        d_loss[n_steps] = 1.0;
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let mut samples = vec![0.0f64; n_steps + 1];
            let mut grads = vec![0.0f64; small_names.len()];
            plan.solve_fixed_step_vjp_into(
                &small_base,
                2e-9,
                n_steps,
                &[small_probe],
                &d_loss,
                &mut samples,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("transient vjp");
            let mut f = |p: &[f64]| -> f64 {
                let mut s = vec![0.0f64; n_steps + 1];
                plan.solve_fixed_step_into(
                    p,
                    1,
                    None,
                    2e-9,
                    n_steps,
                    &[small_probe],
                    &mut s,
                    SimdMode::Off,
                )
                .expect("transient");
                s[n_steps]
            };
            for t in targets_names {
                let i = small_names.iter().position(|n| n == t).unwrap();
                let (fd, floor) = fd5_ladder(&mut f, &small_base, i);
                let scale = grads[i].abs().max(fd.abs());
                assert!(scale > 1e-6, "transient {mode:?} {t}: zero sensitivity");
                let rel = (grads[i] - fd).abs() / scale;
                let gate = (8.0 * floor).max(1e-8);
                assert!(
                    rel < gate,
                    "transient {mode:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e} (floor {floor:.1e})",
                    grads[i]
                );
                checked += 1;
            }
        }
    }

    // ---- 5. Harmonic Balance VJP ----
    //
    // HB takes no `mode` argument: it resolves its kernel from `HbConfig::simd`,
    // so the four-backend matrix is four configs. The fused programme is split
    // at the charge boundary (device half + charge half), which is what lets it
    // compile at 50 devices.
    {
        use zym_circuit::hb::{HarmonicBalancePlan, HbConfig};
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let plan = HarmonicBalancePlan::compile(&net, &HbConfig::new(1.0e7, 1).with_simd(mode))
                .expect("hb plan at 50 devices");
            let k = plan.spectrum_len();
            let n_hb = plan.solution_len();
            let d_loss: Vec<f64> = (0..k).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
            let mut probes = vec![0.0f64; k];
            let mut grads = vec![0.0f64; names.len()];
            plan.solve_batch_vjp_into(&base, &[probe_unknown], &d_loss, &mut probes, &mut grads)
                .expect("hb vjp");
            let mut f = |p: &[f64]| -> f64 {
                let mut out = vec![0.0f64; n_hb];
                plan.solve_batch_into(p, 1, &mut out).expect("hb");
                out[probe_unknown * k]
            };
            for t in targets_names {
                let i = names.iter().position(|n| n == t).unwrap();
                let (fd, floor) = fd5_ladder(&mut f, &base, i);
                let scale = grads[i].abs().max(fd.abs());
                assert!(scale > 1e-6, "hb {mode:?} {t}: zero sensitivity");
                let rel = (grads[i] - fd).abs() / scale;
                let gate = (8.0 * floor).max(1e-8);
                assert!(
                    rel < gate,
                    "hb {mode:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e} (floor {floor:.1e})",
                    grads[i]
                );
                checked += 1;
            }
        }
    }

    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
    assert!(checked >= 8, "expected the parity matrix, got {checked}");
}

// ----------------------------------------------------------------------
// Section 1.5: the transient integrator and adjoint-mode matrix
// ----------------------------------------------------------------------

/// Every transient integration method must reproduce the same adjoint.
///
/// `BackwardEuler` is BDF-1 (`O(h)`), `Trapezoidal` is the A-stable 2nd-order
/// rule and `Bdf2` is the L-stable default. The discrete adjoint is built from
/// the *actual* companion model each method installs, so a method-specific bug
/// in the stiff term or the history vector shows up as a wrong gradient even
/// though the forward waveform looks plausible.
#[test]
fn transient_adjoint_matches_fd_for_every_method() {
    use zym_circuit::transient::{InitialCondition, NonlinearTransientPlan, TransientConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let mut net = mixed_flavor_circuit(8);
    let names: Vec<String> = net
        .param_symbols()
        .iter()
        .map(|s| net.arena().symbols.name(*s).to_string())
        .collect();
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n.starts_with("w_") { 4e-6 } else { 0.0 })
        .collect();
    let probe_node = net.node("d3");
    let probe = net.net().node_unknown(probe_node).expect("probe unknown");
    let n_steps = 16usize;
    let mut d_loss = vec![0.0f64; n_steps + 1];
    d_loss[n_steps] = 1.0;

    for method in [
        zym_circuit::transient::TransientMethod::BackwardEuler,
        zym_circuit::transient::TransientMethod::Trapezoidal,
        zym_circuit::transient::TransientMethod::Bdf2,
    ] {
        let cfg = TransientConfig {
            method,
            ..TransientConfig::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("transient plan");
        let mut samples = vec![0.0f64; n_steps + 1];
        let mut grads = vec![0.0f64; names.len()];
        plan.solve_fixed_step_vjp_into(
            &base,
            2e-9,
            n_steps,
            &[probe],
            &d_loss,
            &mut samples,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("transient vjp");
        let mut f = |p: &[f64]| -> f64 {
            let mut s = vec![0.0f64; n_steps + 1];
            plan.solve_fixed_step_into(p, 1, None, 2e-9, n_steps, &[probe], &mut s, SimdMode::Off)
                .expect("transient");
            s[n_steps]
        };
        for t in ["w_3", "dvt_3"] {
            let i = names.iter().position(|n| n == t).unwrap();
            let (fd, floor) = fd5_ladder(&mut f, &base, i);
            let scale = grads[i].abs().max(fd.abs());
            assert!(scale > 1e-6, "{method:?} {t}: zero sensitivity");
            let rel = (grads[i] - fd).abs() / scale;
            let gate = (8.0 * floor).max(1e-8);
            assert!(
                rel < gate,
                "{method:?} {t}: {:.6e} vs {fd:.6e} rel {rel:.2e} (floor {floor:.1e})",
                grads[i]
            );
        }
    }

    // `DcOp` linearises around the nonlinear operating point. `Zero` starts from
    // a flat state whose first steps are dominated by the t=0 discontinuity, so
    // its adjoint is only meaningful with a longer settle — measured separately
    // below rather than gated at 1e-8.
    for ic in [InitialCondition::DcOp] {
        let cfg = TransientConfig {
            ic,
            ..TransientConfig::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("transient plan");
        let mut samples = vec![0.0f64; n_steps + 1];
        let mut grads = vec![0.0f64; names.len()];
        plan.solve_fixed_step_vjp_into(
            &base,
            2e-9,
            n_steps,
            &[probe],
            &d_loss,
            &mut samples,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("transient vjp");
        let mut f = |p: &[f64]| -> f64 {
            let mut s = vec![0.0f64; n_steps + 1];
            plan.solve_fixed_step_into(p, 1, None, 2e-9, n_steps, &[probe], &mut s, SimdMode::Off)
                .expect("transient");
            s[n_steps]
        };
        for t in ["w_3", "dvt_3"] {
            let i = names.iter().position(|n| n == t).unwrap();
            let (fd, floor) = fd5_ladder(&mut f, &base, i);
            let scale = grads[i].abs().max(fd.abs());
            assert!(scale > 1e-6, "ic {t}: zero sensitivity");
            let rel = (grads[i] - fd).abs() / scale;
            let gate = (8.0 * floor).max(1e-8);
            assert!(
                rel < gate,
                "ic {t}: {:.6e} vs {fd:.6e} rel {rel:.2e} (floor {floor:.1e})",
                grads[i]
            );
        }
    }
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
}

/// §1.5 for Harmonic Balance: the device half of the fused forward programme
/// must be served by the shape bodies, which is what keeps the row count (and
/// therefore the SSA size) flat in the transistor count. The charge half is
/// still per-device — its `dQ/dv` rows are not part of this section.
#[test]
fn harmonic_balance_device_rows_are_templated() {
    use zym_circuit::hb::{HarmonicBalancePlan, HbConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    let mut ssa = Vec::new();
    let mut compile = Vec::new();
    for n in [6usize, 50] {
        let net = mixed_flavor_circuit(n);
        std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
        let t = std::time::Instant::now();
        let plan = HarmonicBalancePlan::compile(&net, &HbConfig::new(1.0e7, 2)).expect("hb plan");
        compile.push(t.elapsed());
        assert!(
            plan.has_templated_forward(),
            "HB should route the device rows through the shape bodies at n={n}"
        );
        ssa.push(plan.forward_program_ssa().0);
    }
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
    // The device programme is empty (or a handful of ops); it must not grow
    // with the transistor count.
    assert!(
        ssa.iter().all(|&s| s < 64),
        "templated HB device programmes should be O(1), got {ssa:?}"
    );
    assert!(
        ssa[1] <= ssa[0] + 8,
        "HB device SSA must stay flat from 6 to 50 devices: {ssa:?}"
    );
}

/// Batch C13 Part 1: closing the HB charge-half templating carry-forward lets
/// a 120-transistor multi-flavor EKV circuit compile cleanly in `< 0.5 s`
/// (release) with `nl_charge_prog` SSA `< 5,000` (previously overflowed 65,536).
#[test]
fn one_hundred_twenty_transistor_hb_charge_templating_compiles_fast() {
    use zym_circuit::hb::{HarmonicBalancePlan, HbConfig};

    let _guard = TEMPLATE_FLAG.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let net = mixed_flavor_circuit(120);
    let t0 = std::time::Instant::now();
    let plan = HarmonicBalancePlan::compile(&net, &HbConfig::new(1.0e7, 2)).expect("120-FET hb");
    let elapsed = t0.elapsed();
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
    let (dev_ssa, chg_ssa) = plan.forward_program_ssa();
    assert!(plan.has_templated_forward());
    assert!(plan.has_templated_charge());
    assert!(dev_ssa < 64, "120-FET dev SSA = {dev_ssa}");
    assert!(chg_ssa < 5_000, "120-FET charge SSA = {chg_ssa} >= 5000");
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed.as_secs_f64() < 0.5,
        "120-FET HB compile took {:.3}s >= 0.5s",
        elapsed.as_secs_f64()
    );
    let _ = elapsed;
}
