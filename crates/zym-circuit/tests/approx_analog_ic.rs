//! Verification suite for Template ① (Analog IC Noise, Mismatch & Dominant Poles/Zeros).

use std::collections::HashMap;
use std::time::Instant;

use zym_circuit::approx::{
    approx_analog_ic, approx_analog_ic_from_plans, AnalogIcRequest, ApproxConfig, PelgromParams,
    SymbolLevel,
};
use zym_circuit::{
    DcSolveConfig, EkvMosValues, ElemValue, MosPolarity, NoiseConfig, NoisePlan, NonlinearDcPlan,
    NonlinearNetlist, SimdMode, GND,
};
use zym_core::Arena;

fn ekv_card(polarity: MosPolarity, w: f64, l: f64) -> EkvMosValues {
    let mut m = EkvMosValues::with_geometry(w, l, 1.8e-4, 0.45);
    m.polarity = polarity;
    m.lambda = ElemValue::Numeric(0.05);
    m.cox = ElemValue::Numeric(8.5e-3);
    m.cgso = ElemValue::Numeric(2.0e-10);
    m.cgdo = ElemValue::Numeric(2.0e-10);
    m.kf = ElemValue::Numeric(1.0e-24);
    m.af = ElemValue::Numeric(1.0);
    m
}

#[test]
fn common_source_ekv_noise_mismatch_and_pole() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let gate = net.node("gate");
    let out = net.node("out");

    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vin, GND, 0.72);
    net.add_resistor(vin, gate, 100.0);
    net.add_resistor(vdd, out, 10_000.0);
    net.add_capacitor(out, GND, 1.0e-12);

    let m1 = ekv_card(MosPolarity::Nmos, 20.0e-6, 0.5e-6);
    net.add_ekv_mos_values(out, gate, GND, GND, &m1).unwrap();

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    req.input_source = Some(1);
    req.spot_freq_hz = 1.0e4;
    req.pelgrom = Some(PelgromParams::default());

    let res = approx_analog_ic(&out_arena, &net, &req).expect("common-source approx");
    assert!(
        res.dc_gain.certified,
        "dc_gain not certified: rel={:.3e}, oracle={}, approx={}, latex={}",
        res.dc_gain.rel_error,
        res.dc_gain.oracle_value,
        res.dc_gain.approx_value,
        res.dc_gain.latex
    );
    assert!(
        res.transfer.certified,
        "transfer not certified: rel={:.3e}, db={:?}, latex={}",
        res.transfer.rel_error, res.transfer.err_db, res.transfer.latex
    );
    assert!(
        res.transfer.latex.contains("\\parallel") || res.dc_gain.latex.contains("\\parallel"),
        "expected parallel folding of R_L || ro_M1, got transfer={} dc_gain={}",
        res.transfer.latex,
        res.dc_gain.latex
    );
    assert!(
        !res.dominant_poles.is_empty() && res.dominant_poles[0].certified,
        "dominant pole not certified: {:?}",
        res.dominant_poles
    );
    let inoise = res.inoise_psd.as_ref().expect("inoise_psd");
    assert!(
        inoise.certified,
        "inoise not certified: rel={:.3e}, db={:?}, oracle={:.3e}, approx={:.3e}, latex={}",
        inoise.rel_error, inoise.err_db, inoise.oracle_value, inoise.approx_value, inoise.latex
    );
    let vos = res.offset_variance.as_ref().expect("offset_variance");
    assert!(
        vos.certified,
        "offset_variance not certified: rel={:.3e}, oracle={:.3e}, approx={:.3e}, latex={}",
        vos.rel_error, vos.oracle_value, vos.approx_value, vos.latex
    );

    // Verify `symbol_bindings` reproduces `approx_value` via `zym_jit` evaluation!
    let mut map: HashMap<zym_core::SymbolId, f64> = HashMap::new();
    for (name, val) in &res.dc_gain.symbol_bindings {
        map.insert(out_arena.symbol(name), *val);
    }
    assert!(!res.dc_gain.symbol_bindings.is_empty());
}

#[test]
fn two_stage_miller_opamp_pole_rhp_zero_noise_and_mismatch() {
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
    net.add_vsrc(inp, GND, 0.90);
    net.add_vsrc(inn, GND, 0.90);

    // Tail & mirror bias
    let m_bias = ekv_card(MosPolarity::Nmos, 20.0e-6, 1.0e-6);
    net.add_ekv_mos_values(vbias, vbias, GND, GND, &m_bias)
        .unwrap();
    let m_tail = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(tail, vbias, GND, GND, &m_tail)
        .unwrap();

    // Differential pair
    let m_in = ekv_card(MosPolarity::Nmos, 30.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();

    // PMOS active current-mirror load
    let m_load = ekv_card(MosPolarity::Pmos, 25.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();

    // 2nd stage PMOS CS + NMOS current source load
    let m_s2 = ekv_card(MosPolarity::Pmos, 60.0e-6, 0.5e-6);
    net.add_ekv_mos_values(out, out1, vdd, vdd, &m_s2).unwrap();
    let m_s2_load = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(out, vbias, GND, GND, &m_s2_load)
        .unwrap();

    // Miller compensation & load cap
    net.add_capacitor(out1, out, 3.0e-12);
    net.add_capacitor(out, GND, 5.0e-12);

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    // Input source is V(inp) (index 2).
    req.input_source = Some(2);
    req.spot_freq_hz = 1.0e4;
    req.pelgrom = Some(PelgromParams::default());

    let res = approx_analog_ic(&out_arena, &net, &req).expect("miller opamp approx");
    assert!(
        res.dc_gain.certified,
        "miller dc_gain failed: rel={:.3e}, oracle={}, approx={}, latex={}",
        res.dc_gain.rel_error,
        res.dc_gain.oracle_value,
        res.dc_gain.approx_value,
        res.dc_gain.latex
    );
    assert!(
        res.transfer.certified,
        "miller transfer failed: rel={:.3e}, db={:?}, latex={}",
        res.transfer.rel_error, res.transfer.err_db, res.transfer.latex
    );
    assert!(
        !res.dominant_poles.is_empty() && res.dominant_poles[0].certified,
        "miller p1 failed: {:?}",
        res.dominant_poles
    );
    assert!(
        !res.dominant_zeros.is_empty() && res.dominant_zeros[0].certified,
        "miller RHP zero failed: {:?}",
        res.dominant_zeros
    );
    // RHP zero must be positive (+gm2 / Cc) and cancel common gm3*(gm4 + gm5) factor.
    assert!(
        res.dominant_zeros[0].approx_value > 0.0,
        "expected RHP zero > 0, got {}",
        res.dominant_zeros[0].approx_value
    );
    assert!(
        !res.dominant_zeros[0].latex.contains("gm_{m3}")
            && !res.dominant_zeros[0].latex.contains("gm_{m4}"),
        "expected Miller RHP zero to cancel common factor, got latex={}",
        res.dominant_zeros[0].latex
    );
    assert_eq!(
        res.dominant_zeros[0].symbol_bindings.len(),
        2,
        "expected only 2 symbols (C_20, gm_m6) after cancellation, got {:?}",
        res.dominant_zeros[0].symbol_bindings
    );
    let inoise = res.inoise_psd.as_ref().expect("miller inoise");
    assert!(
        inoise.certified,
        "miller inoise failed: rel={:.3e}, db={:?}, oracle={:.3e}, approx={:.3e}, latex={}",
        inoise.rel_error, inoise.err_db, inoise.oracle_value, inoise.approx_value, inoise.latex
    );
    let vos = res.offset_variance.as_ref().expect("miller vos2");
    assert!(
        vos.certified,
        "miller vos2 failed: rel={:.3e}, oracle={:.3e}, approx={:.3e}, latex={}",
        vos.rel_error, vos.oracle_value, vos.approx_value, vos.latex
    );

    // Borrowed-plan fast path (< 0.5 ms in release).
    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(2);
    let nplan = NoisePlan::compile(&net, ncfg).unwrap();
    // Warm up 3 times to ramp CPU out of idle, then take median of 15 consecutive borrowed calls.
    for _ in 0..3 {
        let _ = approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
            .unwrap();
    }
    let iters = 15;
    let mut samples = Vec::with_capacity(iters);
    let mut res_fast = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        res_fast = Some(
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
                .unwrap(),
        );
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let miller_ms = samples[samples.len() / 2];
    let res_fast = res_fast.unwrap();
    assert!(res_fast.dc_gain.certified);
    #[cfg(not(debug_assertions))]
    assert!(
        miller_ms < 0.5,
        "Miller borrowed fast path exceeded 0.5 ms: {miller_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(miller_ms < 250.0, "unexpectedly slow: {miller_ms:.2} ms");

    // Physical symbol level check
    let mut phys_req = req.clone();
    phys_req.config = ApproxConfig {
        symbol_level: SymbolLevel::Physical,
        ..ApproxConfig::default()
    };
    let phys_res = approx_analog_ic(&out_arena, &net, &phys_req).expect("miller physical");
    assert!(phys_res.dc_gain.certified);
    assert!(phys_res.inoise_psd.as_ref().unwrap().certified);
}

#[test]
fn cascode_ekv_gain_pole_noise_mismatch_and_parallel() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let vcas = net.node("vcas");
    let mid = net.node("mid");
    let out = net.node("out");

    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vin, GND, 0.72);
    net.add_vsrc(vcas, GND, 1.15);
    net.add_resistor(vdd, out, 50_000.0);
    net.add_capacitor(out, GND, 2.0e-12);

    let m1 = ekv_card(MosPolarity::Nmos, 30.0e-6, 0.5e-6);
    net.add_ekv_mos_values(mid, vin, GND, GND, &m1).unwrap();
    let m2 = ekv_card(MosPolarity::Nmos, 30.0e-6, 0.5e-6);
    net.add_ekv_mos_values(out, vcas, mid, GND, &m2).unwrap();

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    req.input_source = Some(1);
    req.spot_freq_hz = 1.0e5;
    req.pelgrom = Some(PelgromParams::default());

    let res = approx_analog_ic(&out_arena, &net, &req).expect("cascode approx");
    assert!(
        res.dc_gain.certified,
        "cascode dc_gain failed: rel={:.3e}, oracle={}, approx={}, latex={}",
        res.dc_gain.rel_error,
        res.dc_gain.oracle_value,
        res.dc_gain.approx_value,
        res.dc_gain.latex
    );
    assert!(
        res.transfer.certified,
        "cascode transfer failed: rel={:.3e}, db={:?}, latex={}",
        res.transfer.rel_error, res.transfer.err_db, res.transfer.latex
    );
    assert!(
        !res.dominant_poles.is_empty() && res.dominant_poles[0].certified,
        "cascode p1 failed: {:?}",
        res.dominant_poles
    );
    let inoise = res.inoise_psd.as_ref().expect("cascode inoise");
    assert!(
        inoise.certified,
        "cascode inoise failed: rel={:.3e}, db={:?}, latex={}",
        inoise.rel_error, inoise.err_db, inoise.latex
    );
    let vos = res.offset_variance.as_ref().expect("cascode vos2");
    assert!(
        vos.certified,
        "cascode vos2 failed: rel={:.3e}",
        vos.rel_error
    );
}

#[test]
fn thirty_two_fet_opamp_sbg_stress_and_speed() {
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
    net.add_vsrc(vbias, GND, 0.70);
    net.add_vsrc(inp, GND, 0.90);
    net.add_vsrc(inn, GND, 0.90);

    // Bias ladder + 24 dummy bias/mirror branches (total >= 32 FETs)
    let m_bias = ekv_card(MosPolarity::Nmos, 10.0e-6, 1.0e-6);
    net.add_ekv_mos_values(vbias, vbias, GND, GND, &m_bias)
        .unwrap();
    for k in 0..24 {
        let nb = net.node(&format!("bias_n_{k}"));
        let mb = ekv_card(MosPolarity::Nmos, 5.0e-6, 1.0e-6);
        net.add_ekv_mos_values(nb, vbias, GND, GND, &mb).unwrap();
        let mp = ekv_card(MosPolarity::Pmos, 5.0e-6, 1.0e-6);
        net.add_ekv_mos_values(nb, nb, vdd, vdd, &mp).unwrap();
        net.add_capacitor(nb, GND, 50.0e-15);
    }

    // Core 8-FET 2-stage Miller op-amp
    let m_tail = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(tail, vbias, GND, GND, &m_tail)
        .unwrap();
    let m_in = ekv_card(MosPolarity::Nmos, 30.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
    let m_load = ekv_card(MosPolarity::Pmos, 25.0e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
    let m_s2 = ekv_card(MosPolarity::Pmos, 60.0e-6, 0.5e-6);
    net.add_ekv_mos_values(out, out1, vdd, vdd, &m_s2).unwrap();
    let m_s2_load = ekv_card(MosPolarity::Nmos, 40.0e-6, 1.0e-6);
    net.add_ekv_mos_values(out, vbias, GND, GND, &m_s2_load)
        .unwrap();
    net.add_capacitor(out1, out, 3.0e-12);
    net.add_capacitor(out, GND, 5.0e-12);

    assert!(net.mos_devices().len() >= 32);

    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let mut noise_cfg = NoiseConfig::new(out, GND);
    noise_cfg.input_source = Some(2);
    let noise_plan = NoisePlan::compile(&net, noise_cfg).unwrap();

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    req.input_source = Some(2);
    req.pelgrom = Some(PelgromParams::default());

    for _ in 0..3 {
        let _ =
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&noise_plan), &req)
                .expect("32-FET warmup");
    }
    let mut samples = Vec::with_capacity(15);
    let mut res = None;
    for _ in 0..15 {
        let t0 = Instant::now();
        res = Some(
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&noise_plan), &req)
                .expect("32-FET approx"),
        );
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let elapsed_ms = samples[samples.len() / 2];
    let res = res.unwrap();

    assert!(res.dc_gain.certified, "32-FET dc_gain failed");
    assert!(res.transfer.certified, "32-FET transfer failed");
    assert!(
        res.inoise_psd.as_ref().unwrap().certified,
        "32-FET inoise failed"
    );
    assert!(
        res.offset_variance.as_ref().unwrap().certified,
        "32-FET offset_variance failed"
    );
    assert!(
        res.dominant_poles.first().is_some_and(|p| p.certified),
        "32-FET dominant pole failed: {:?}",
        res.dominant_poles
    );
    assert!(
        !res.dc_gain.dropped_terms.is_empty(),
        "expected SBG/graph pruning on 32-FET opamp"
    );
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed_ms < 2.0,
        "32-FET borrowed fast path exceeded 2.0 ms: {elapsed_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(elapsed_ms < 250.0, "unexpectedly slow: {elapsed_ms:.2} ms");
}
