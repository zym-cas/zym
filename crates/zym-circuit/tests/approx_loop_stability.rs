//! Verification suite for Template ④ (Tian Closed-Loop Stability, UGF, PM & GM).

use std::time::Instant;

use zym_circuit::approx::{
    approx_loop_stability, approx_loop_stability_from_plan, ActiveRegime, LoopStabilityRequest,
};
use zym_circuit::{
    DcSolveConfig, EkvMosValues, ElemValue, MosPolarity, NonlinearDcPlan, NonlinearNetlist,
    SimdMode, GND,
};
use zym_core::Arena;

fn median_ms_of_15(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut times = [0.0f64; 15];
    for slot in &mut times {
        let t0 = Instant::now();
        f();
        *slot = t0.elapsed().as_secs_f64() * 1e3;
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[7]
}

fn ekv_card(polarity: MosPolarity, w: f64, l: f64) -> EkvMosValues {
    let mut m = EkvMosValues::with_geometry(w, l, 1.8e-4, 0.45);
    m.polarity = polarity;
    m.lambda = ElemValue::Numeric(0.05);
    m.cox = ElemValue::Numeric(8.5e-3);
    m.cgso = ElemValue::Numeric(2.0e-10);
    m.cgdo = ElemValue::Numeric(2.0e-10);
    m
}

fn build_feedback_miller_opamp(cc_f: f64) -> (NonlinearNetlist, zym_circuit::NodeId, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias = net.node("vbias");
    let inp = net.node("inp");
    let inn = net.node("inn");
    let tail = net.node("tail");
    let d1 = net.node("d1");
    let out1 = net.node("out1");
    let out = net.node("out");

    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vbias, GND, 0.68);
    net.add_vsrc(inn, GND, 0.90);

    // Zero-volt Tian loop-break probe inserted in the negative-feedback path: out -> inp
    // (In this PMOS current-mirror topology, inp is inverting: inp UP -> d1 DOWN -> out1 UP -> out DOWN.)
    let probe_idx = net.add_vsrc(out, inp, 0.0);

    // Tail & mirror bias
    let m_bias = ekv_card(MosPolarity::Nmos, 20.0e-6, 1.0e-6);
    net.add_ekv_mos_values(vbias, vbias, GND, GND, &m_bias)
        .unwrap();
    let m_tail = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(tail, vbias, GND, GND, &m_tail)
        .unwrap();

    // Differential pair (non-inverting inp, inverting feedback inn)
    let m_in = ekv_card(MosPolarity::Nmos, 30.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();

    // PMOS active current-mirror load
    let m_load = ekv_card(MosPolarity::Pmos, 25.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();

    // 2nd stage PMOS CS + NMOS current source load (sized for ~70 deg compensated PM)
    let m_s2 = ekv_card(MosPolarity::Pmos, 120.0e-6, 0.5e-6);
    net.add_ekv_mos_values(out, out1, vdd, vdd, &m_s2).unwrap();
    let m_s2_load = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(out, vbias, GND, GND, &m_s2_load)
        .unwrap();

    // Miller compensation & load cap
    net.add_capacitor(out1, out, cc_f);
    net.add_capacitor(out, GND, 2.0e-12);

    (net, out, probe_idx)
}

#[test]
fn feedback_miller_opamp_tian_ugf_pm_and_speed() {
    let (net, _out, probe_idx) = build_feedback_miller_opamp(10.0e-12);
    let dc_plan = NonlinearDcPlan::compile(&net).expect("compile miller feedback");
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .expect("solve miller feedback dc");

    let out_arena = Arena::new(4);
    let mut req = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req.f_min = 1.0;
    req.f_max = 1.0e9;
    let res = approx_loop_stability_from_plan(&out_arena, &net, &dc_plan, &dc_x, &req)
        .expect("miller loop stability");

    assert!(
        matches!(res.loop_gain.active_regime, ActiveRegime::LoopStable { .. }),
        "expected LoopStable for compensated Miller op-amp, got {:?} (pm={:?})",
        res.loop_gain.active_regime,
        res.phase_margin_deg
    );
    assert!(
        res.loop_gain.certified,
        "loop_gain T(s) not certified: db={:?}, rel={:.3e}, latex={}",
        res.loop_gain.err_db, res.loop_gain.rel_error, res.loop_gain.latex
    );
    assert!(
        res.dc_loop_gain.certified,
        "dc_loop_gain not certified: rel={:.3e}, oracle={:.2}, approx={:.2}, latex={}",
        res.dc_loop_gain.rel_error,
        res.dc_loop_gain.oracle_value,
        res.dc_loop_gain.approx_value,
        res.dc_loop_gain.latex
    );
    let ugf = res.ugf_hz.as_ref().expect("expected ugf_hz");
    assert!(
        ugf.certified,
        "ugf_hz not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}, latex={}",
        ugf.rel_error, ugf.oracle_value, ugf.approx_value, ugf.latex
    );
    assert!(
        !ugf.latex.contains("float")
            && ugf.latex.contains("\\pi")
            && !ugf.latex.contains("ro_{m3}")
            && ugf.latex.len() < 750,
        "expected symbolic-pi factored Miller f_ugf (<750 chars), got len={} latex={}",
        ugf.latex.len(),
        ugf.latex
    );
    let pm = res
        .phase_margin_deg
        .as_ref()
        .expect("expected phase_margin_deg");
    assert!(
        pm.certified,
        "phase_margin_deg not certified: err_deg={:?}, rel={:.3e}, oracle={:.2}, approx={:.2}, latex={}",
        pm.err_deg, pm.rel_error, pm.oracle_value, pm.approx_value, pm.latex
    );
    assert!(
        !pm.latex.contains("float") && pm.latex.contains("\\pi") && pm.latex.len() < 1500,
        "expected symbolic-pi compact Miller PM (<1500 chars), got len={} latex={}",
        pm.latex.len(),
        pm.latex
    );
    assert!(
        pm.err_deg.unwrap_or(99.0) <= 3.0,
        "expected err_deg <= 3.0, got {:?}",
        pm.err_deg
    );

    let med_ms = median_ms_of_15(|| {
        let _ = approx_loop_stability_from_plan(&out_arena, &net, &dc_plan, &dc_x, &req).unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 0.60,
        "Miller Tian LoopStability median exceeded 0.60 ms: {med_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn bidirectional_resistive_feedback_requires_tian_probe() {
    // Low-Z resistive shunt-shunt feedback loop (inverting VCCS amp + resistive network)
    // where forward loading & reverse feedback through R_f mean unidirectional T_v fails!
    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let x = net.node("x");
    let fb = net.node("fb");
    let y = net.node("y");

    net.add_vsrc(vcc, GND, 0.0);
    // Input resistance Rs=1k, zero-ohm DC probe at loop break fb -> x
    net.add_resistor(vcc, fb, 1.0e3);
    let probe_idx = net.add_vsrc(fb, x, 0.0);
    // Low input impedance Rx = 200 Ohm + input cap 20 pF (significant loading across break!)
    net.add_resistor(x, GND, 200.0);
    net.add_capacitor(x, GND, 20.0e-12);
    // Inverting gain stage: gm = 0.15 S (sinking from y -> GND when x > 0) into Ro = 500 Ohm, Co = 150 pF
    net.add_vccs(y, GND, x, GND, 0.15);
    net.add_resistor(y, GND, 500.0);
    net.add_capacitor(y, GND, 150.0e-12);
    // Low-value resistive feedback Rf = 800 Ohm returns from y to fb
    net.add_resistor(y, fb, 800.0);

    let out_arena = Arena::new(4);
    let mut req = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req.f_min = 10.0;
    req.f_max = 1.0e9;
    let res = approx_loop_stability(&out_arena, &net, &req).expect("bidirectional loop approx");

    assert!(
        res.bidirectional_used,
        "expected bidirectional Tian solve for low-Z resistive loop (reverse_ratio={:.4})",
        res.reverse_ratio
    );
    assert!(
        res.reverse_ratio >= 0.01,
        "expected reverse_ratio >= 0.01, got {:.4}",
        res.reverse_ratio
    );
    assert!(
        res.loop_gain.certified,
        "bidirectional Tian T(s) not certified: db={:?}, rel={:.3e}, latex={}",
        res.loop_gain.err_db, res.loop_gain.rel_error, res.loop_gain.latex
    );
    if let Some(ugf) = &res.ugf_hz {
        assert!(
            !ugf.latex.contains("float") && ugf.latex.contains("\\pi"),
            "expected symbolic pi in bidirectional ugf_hz, got latex={}",
            ugf.latex
        );
    }
    if let Some(pm) = &res.phase_margin_deg {
        assert!(
            pm.certified,
            "bidirectional Tian PM not certified: err_deg={:?}, oracle={:.2}, approx={:.2}, latex={}",
            pm.err_deg, pm.oracle_value, pm.approx_value, pm.latex
        );
        assert!(
            !pm.latex.contains("float") && pm.latex.contains("\\pi"),
            "expected symbolic pi in bidirectional PM, got latex={}",
            pm.latex
        );
    }
}

#[test]
fn uncompensated_three_pole_loop_detects_unstable_or_marginal_regime() {
    // Unity-feedback 3-pole loop with excessive DC gain (T0 = 100) and 3 equal poles
    // so phase crosses -180 deg while |T| = 100 / (1 + sqrt(3)^2)^(3/2) = 12.5 >> 1 -> LoopUnstable!
    let mut net = NonlinearNetlist::new();
    let n1 = net.node("n1");
    let n2 = net.node("n2");
    let n3 = net.node("n3");
    let fb = net.node("fb");

    let probe_idx = net.add_vsrc(n3, fb, 0.0);
    // Stage 1: gm1 = 0.01 into R1 = 1k, C1 = 159.15 pF (f_p = 1 MHz)
    net.add_vccs(n1, GND, GND, fb, 0.01);
    net.add_resistor(n1, GND, 1.0e3);
    net.add_capacitor(n1, GND, 159.15e-12);
    // Stage 2: gm2 = 0.01 into R2 = 1k, C2 = 159.15 pF (gain = 10, T0 = 100)
    net.add_vccs(n2, GND, n1, GND, 0.01);
    net.add_resistor(n2, GND, 1.0e3);
    net.add_capacitor(n2, GND, 159.15e-12);
    // Stage 3: unity buffer into R3 = 1k, C3 = 159.15 pF
    net.add_vccs(n3, GND, n2, GND, 1.0e-3);
    net.add_resistor(n3, GND, 1.0e3);
    net.add_capacitor(n3, GND, 159.15e-12);

    let out_arena = Arena::new(4);
    let mut req = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req.f_min = 1.0e3;
    req.f_max = 1.0e9;
    let res = approx_loop_stability(&out_arena, &net, &req).expect("unstable 3-pole approx");

    assert!(
        matches!(
            res.loop_gain.active_regime,
            ActiveRegime::LoopUnstable | ActiveRegime::LoopMarginallyStable
        ),
        "expected LoopUnstable / LoopMarginallyStable for uncompensated 3-pole loop, got {:?} (pm={:?})",
        res.loop_gain.active_regime,
        res.phase_margin_deg
    );
    assert!(
        res.loop_gain.certified,
        "unstable 3-pole loop_gain T(s) not certified: db={:?}, rel={:.3e}, latex={}",
        res.loop_gain.err_db, res.loop_gain.rel_error, res.loop_gain.latex
    );
}

#[test]
fn pmos_ldo_regulator_tian_certified() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias = net.node("vbias");
    let vref = net.node("vref");
    let vfb = net.node("vfb");
    let vfb_tap = net.node("vfb_tap");
    let tail = net.node("tail");
    let d1 = net.node("d1");
    let vgate = net.node("vgate");
    let vout = net.node("vout");
    net.add_vsrc(vdd, GND, 2.5);
    net.add_vsrc(vbias, GND, 0.68);
    net.add_vsrc(vref, GND, 0.90);
    let probe_idx = net.add_vsrc(vfb_tap, vfb, 0.0);

    net.add_ekv_mos_values(
        vbias,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 20e-6, 1e-6),
    )
    .unwrap();
    net.add_ekv_mos_values(
        tail,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 40e-6, 1e-6),
    )
    .unwrap();
    let m_err = ekv_card(MosPolarity::Nmos, 30e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, vfb, tail, GND, &m_err).unwrap();
    net.add_ekv_mos_values(vgate, vref, tail, GND, &m_err)
        .unwrap();
    let m_mirr = ekv_card(MosPolarity::Pmos, 25e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_mirr).unwrap();
    net.add_ekv_mos_values(vgate, d1, vdd, vdd, &m_mirr)
        .unwrap();
    net.add_ekv_mos_values(
        vout,
        vgate,
        vdd,
        vdd,
        &ekv_card(MosPolarity::Pmos, 200e-6, 0.5e-6),
    )
    .unwrap();
    net.add_resistor(vout, GND, 5.0e3);
    net.add_resistor(vout, vfb_tap, 10.0e3);
    net.add_resistor(vfb_tap, GND, 10.0e3);
    net.add_capacitor(vgate, vout, 15.0e-12);
    net.add_capacitor(vout, GND, 5.0e-12);

    let out_arena = Arena::new(4);
    let mut req = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req.f_min = 1.0;
    req.f_max = 1.0e9;
    let res = approx_loop_stability(&out_arena, &net, &req).expect("LDO approx");
    assert!(
        res.loop_gain.certified,
        "LDO loop_gain not certified: db={:?}, rel={:.3e}, oracle={:.4}, approx={:.4}, dc_orc={:.4}, dc_apx={:.4}, rev={:.4}, bidir={}, drops={:?}, latex={}",
        res.loop_gain.err_db,
        res.loop_gain.rel_error,
        res.loop_gain.oracle_value,
        res.loop_gain.approx_value,
        res.dc_loop_gain.oracle_value,
        res.dc_loop_gain.approx_value,
        res.reverse_ratio,
        res.bidirectional_used,
        res.loop_gain.dropped_terms,
        res.loop_gain.latex
    );
    if let Some(ugf) = &res.ugf_hz {
        assert!(
            !ugf.latex.contains("float") && ugf.latex.contains("\\pi"),
            "expected symbolic pi in LDO ugf_hz, got latex={}",
            ugf.latex
        );
    }
    if let Some(pm) = &res.phase_margin_deg {
        assert!(
            !pm.latex.contains("float") && pm.latex.contains("\\pi"),
            "expected symbolic pi in LDO PM, got latex={}",
            pm.latex
        );
    }
}
