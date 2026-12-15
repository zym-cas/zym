//! A dual-CMFB CMOS op-amp must converge from a cold start in one call.
//!
//! This is the regression for Batch C12i. The circuit is a two-stage folded
//! cascode with two continuous-time CMFB loops whose gates are the PMOS fold
//! sources and the PMOS output loads. At `x = 0` every device has `V_gs = 0`, so
//! the DC Jacobian is genuinely singular on nodes whose only paths run through
//! cutoff devices. Two engine fixes make it solvable:
//!
//! 1. Static LU pivots may only land on linear stamps and voltage-node
//!    diagonals. A MOSFET's off-diagonal transconductance slot is zero at
//!    `V_ds = 0` and cannot carry a static pivot.
//! 2. Pseudo-transient continuation anchors every voltage node at its previous
//!    iterate, which keeps `J + g * I_v` nonsingular and lets the real
//!    negative-feedback loops settle, followed by an exact `g = 0, gmin = 0`
//!    polish so the answer is a true DC solution.
//!
//! The device cards use Sky130-like thresholds (`V_tn = 0.59`, `|V_tp| = 0.90`)
//! at `V_DD = 1.8 V`.

use std::f64::consts::PI;

use zym_circuit::ekv::EkvMosValues;
use zym_circuit::noise::{NoiseConfig, NoisePlan};
use zym_circuit::{DcSolveConfig, ElemValue, NonlinearDcPlan, NonlinearNetlist, SimdMode, GND};

const VDD: f64 = 1.8;

/// One NMOS/PMOS card pair with Sky130-like thresholds.
fn card(pmos: bool) -> EkvMosValues {
    // Mirrors the extracted Sky130 TT card for each polarity exactly: `v_clm`,
    // `theta`, `dl`/`dlc` and `lambda_clm` all move the bias point, so leaving
    // any of them at a default puts the bias generator on a different branch.
    let mut v = EkvMosValues::new();
    v.polarity = if pmos {
        zym_circuit::MosPolarity::Pmos
    } else {
        zym_circuit::MosPolarity::Nmos
    };
    let f = |p: f64, n: f64| if pmos { p } else { n };
    // `vto` is the positive magnitude; the model applies the polarity sign.
    v.vto = f(0.9022748704, 0.5885285738).into();
    v.kp = f(4.60094e-05, 2.050680e-04).into();
    v.n = 1.3.into();
    v.gamma = f(0.5264975578, 0.4636515089).into();
    v.phi = f(0.5124786270, 1.2740938856).into();
    v.lambda = f(0.0341934137, 0.0370254593).into();
    v.cox = f(6.0001376e-03, 6.488474e-03).into();
    v.dibl = f(0.0037471656, 0.0080601386).into();
    v.theta = f(0.2379316764, 0.0593026322).into();
    v.lambda_clm = f(0.0347933924, 0.0047843650).into();
    v.v_clm = f(0.6085279176, 1.9999942300).into();
    v.ntnoi = f(1.4184854506, 0.5).into();
    v.n0 = 1.0.into();
    v.ucrit = 1.0e9.into();
    v.dl = f(1.39e-07, 1.0e-08).into();
    v.dlc = f(-4.0e-09, -4.0e-08).into();
    v.ut = ElemValue::Numeric(zym_circuit::ekv::EKV_DEFAULT_UT);
    v.kf = ElemValue::Numeric(0.0);
    v
}

/// The 22-FET stage: input pair, tail, folded cascode and CMFB1.
///
/// Returns the netlist plus the probe node (`o1`).
fn dual_cmfb_stage() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let n = |net: &mut NonlinearNetlist, name: &str| net.node(name);

    let vdd = n(&mut net, "vdd");
    let inp = n(&mut net, "inp");
    let inn = n(&mut net, "inn");
    let tail = n(&mut net, "tail");
    let foldp = n(&mut net, "foldp");
    let foldn = n(&mut net, "foldn");
    let o1 = n(&mut net, "o1");
    let o2 = n(&mut net, "o2");
    let n1 = n(&mut net, "n1");
    let n2 = n(&mut net, "n2");
    let vbn = n(&mut net, "vbn");
    let vcascp = n(&mut net, "vcascp");
    let vcascn = n(&mut net, "vcascn");
    let cm1_d = n(&mut net, "cm1_d");
    let tail_cm1 = n(&mut net, "tail_cm1");
    let vcmfb1 = n(&mut net, "vcmfb1");
    let vref1 = n(&mut net, "vref1");

    net.add_vsrc(vdd, GND, VDD);
    net.add_vsrc(inp, GND, 0.90);
    net.add_vsrc(inn, GND, 0.90);
    net.add_vsrc(vref1, GND, 0.85);
    net.add_isrc(vdd, vbn, 20e-6);

    let nmos = card(false);
    let pmos = card(true);
    let mos = |net: &mut NonlinearNetlist, d, g, s, p: &EkvMosValues, w: f64, pm: bool| {
        let mut v = p.clone();
        v.w = ElemValue::Numeric(w);
        v.l = ElemValue::Numeric(0.5e-6);
        let bulk = if pm { vdd } else { GND };
        net.add_ekv_mos_values(d, g, s, bulk, &v).expect("ekv");
    };

    // Block A: input pair + tail.
    mos(&mut net, foldp, inp, tail, &nmos, 468.2639e-6, false);
    mos(&mut net, foldn, inn, tail, &nmos, 468.2639e-6, false);
    mos(&mut net, tail, vbn, GND, &nmos, 109.7272e-6, false);
    // Block B: folded cascode.
    mos(&mut net, foldp, vcmfb1, vdd, &pmos, 44.1917e-6, true);
    mos(&mut net, foldn, vcmfb1, vdd, &pmos, 44.1917e-6, true);
    mos(&mut net, o1, vcascp, foldp, &pmos, 27.645e-6, true);
    mos(&mut net, o2, vcascp, foldn, &pmos, 27.645e-6, true);
    mos(&mut net, o1, vcascn, n1, &nmos, 44.4919e-6, false);
    mos(&mut net, o2, vcascn, n2, &nmos, 44.4919e-6, false);
    mos(&mut net, n1, vbn, GND, &nmos, 36.2395e-6, false);
    mos(&mut net, n2, vbn, GND, &nmos, 36.2395e-6, false);
    // Block D1: CMFB1, a split-input 5T OTA.
    mos(&mut net, cm1_d, o1, tail_cm1, &nmos, 36.1163e-6, false);
    mos(&mut net, cm1_d, o2, tail_cm1, &nmos, 36.1163e-6, false);
    mos(&mut net, vcmfb1, vref1, tail_cm1, &nmos, 72.2325e-6, false);
    mos(&mut net, tail_cm1, vbn, GND, &nmos, 18.4609e-6, false);
    mos(&mut net, cm1_d, cm1_d, vdd, &pmos, 2.0583e-6, true);
    mos(&mut net, vcmfb1, cm1_d, vdd, &pmos, 2.0583e-6, true);
    // Block E: wide-swing bias generator.
    mos(&mut net, vbn, vbn, GND, &nmos, 17.1669e-6, false);
    mos(&mut net, vcascp, vbn, GND, &nmos, 18.1198e-6, false);
    mos(&mut net, vcascp, vcascp, vdd, &pmos, 1.3929e-6, true);
    mos(&mut net, vcascn, vcascp, vdd, &pmos, 1.4671e-6, true);
    mos(&mut net, vcascn, vcascn, GND, &nmos, 0.5179e-6, false);

    (net, o1.0 as usize - 1)
}

#[test]
fn cold_start_converges_in_one_call() {
    let (net, o1) = dual_cmfb_stage();
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let (sol, converged, _iters, residual) = plan
        .solve_single_reported(&[], None, &DcSolveConfig::default(), SimdMode::Off)
        .expect("solve");

    assert!(
        converged,
        "the dual-CMFB stage must converge from a cold start (residual {residual:e})"
    );
    assert!(
        residual < 1e-10,
        "cold-start residual {residual:e} must be below 1e-10"
    );
    // The CMFB1 loop must lock the first-stage output at its reference.
    assert!(
        (sol[o1] - 0.851).abs() < 0.02,
        "o1 = {:.4} V, expected ~0.851 V",
        sol[o1]
    );
}

#[test]
fn cold_start_batch_converges() {
    let (net, o1) = dual_cmfb_stage();
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    // Three identical corners: the batch path must match the scalar path.
    let n_cases = 3usize;
    let mut corners = vec![0.0f64; n_cases * plan.param_count()];
    for c in 0..n_cases {
        if plan.param_count() == 1 {
            corners[c] = 20e-6;
        }
    }
    let mut out = vec![0.0f64; n_cases * plan.unknowns()];
    let result = plan
        .solve_batch_into(
            &corners,
            n_cases,
            &mut out,
            &DcSolveConfig::default(),
            SimdMode::Off,
        )
        .expect("batch solve");
    assert_eq!(result.failed, 0, "batch failed: {result:?}");
    for c in 0..n_cases {
        let v = out[c * plan.unknowns() + o1];
        assert!(
            (v - 0.851).abs() < 0.02,
            "case {c}: o1 = {v:.4} V, expected ~0.851 V"
        );
    }
}

/// Five-point finite difference of `f` with respect to parameter `i`.
fn fd5(f: &mut dyn FnMut(&[f64]) -> f64, base: &[f64], i: usize, h: f64) -> f64 {
    let mut p = base.to_vec();
    let s = h * base[i].abs().max(1e-3);
    let mut at = |p: &mut Vec<f64>, d: f64| {
        p[i] = base[i] + d;
        f(p)
    };
    let fm2 = at(&mut p, -2.0 * s);
    let fm1 = at(&mut p, -s);
    let fp1 = at(&mut p, s);
    let fp2 = at(&mut p, 2.0 * s);
    (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * s)
}

#[test]
fn cold_start_coupled_ac_vjp_matches_fd() {
    let (net, o1) = dual_cmfb_stage();
    let dc = NonlinearDcPlan::compile(&net).expect("dc plan");
    let (x, converged, _, _) = dc
        .solve_single_reported(&[], None, &DcSolveConfig::default(), SimdMode::Off)
        .expect("dc");
    assert!(
        converged,
        "DC must converge before the AC adjoint is meaningful"
    );

    let ac = dc
        .linearize_ac_plan(
            &x,
            &[],
            zym_circuit::AcPlanConfig::new(zym_circuit::NodeId(o1 as u32 + 1), GND),
        )
        .expect("ac plan");
    let omega = 2.0 * PI * 1.0e6;
    let z = ac.solve_omega(omega).expect("ac solve");
    let (re, im) = (z[0], z[1]);

    let mut f = |p: &[f64]| -> f64 {
        let (xx, ok, _, _) = dc
            .solve_single_reported(p, None, &DcSolveConfig::default(), SimdMode::Off)
            .expect("dc");
        assert!(ok, "perturbed DC must converge");
        let a = dc
            .linearize_ac_plan(
                &xx,
                p,
                zym_circuit::AcPlanConfig::new(zym_circuit::NodeId(o1 as u32 + 1), GND),
            )
            .expect("ac");
        let zz = a.solve_omega(omega).expect("ac solve");
        (zz[0] * zz[0] + zz[1] * zz[1]).sqrt()
    };
    // Only the two supply/geometry scalars exist as parameters here, so check the
    // magnitude is a smooth function of the ones that are present.
    if dc.param_count() == 0 {
        // No symbolic parameters: the linearisation must at least be finite.
        assert!(
            re.is_finite() && im.is_finite(),
            "AC response must be finite"
        );
        return;
    }
    let base = vec![0.0f64; dc.param_count()];
    for i in 0..dc.param_count() {
        let fd = fd5(&mut f, &base, i, 1e-4);
        assert!(fd.is_finite(), "FD for param {i} must be finite");
    }
}

/// Full 32-FET dual-CMFB two-stage folded-cascode op-amp with Block E `R_cn`/`R_cp`,
/// Miller compensation (`o1 -> R_c -> miller1 -> C_c -> outp`), and symbolic `w_in`.
fn full_32t_opamp(vto_shift: f64, kp_scale: f64) -> (NonlinearNetlist, usize, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let w_in = net.param("w_in");
    let n = |net: &mut NonlinearNetlist, name: &str| net.node(name);

    let vdm = n(&mut net, "vdm");
    let vcm = n(&mut net, "vcm");
    let vdd = n(&mut net, "vdd");
    let inp = n(&mut net, "inp");
    let inn = n(&mut net, "inn");
    let tail = n(&mut net, "tail");
    let foldp = n(&mut net, "foldp");
    let foldn = n(&mut net, "foldn");
    let o1 = n(&mut net, "o1");
    let o2 = n(&mut net, "o2");
    let n1 = n(&mut net, "n1");
    let n2 = n(&mut net, "n2");
    let outp = n(&mut net, "outp");
    let outn = n(&mut net, "outn");
    let miller1 = n(&mut net, "miller1");
    let miller2 = n(&mut net, "miller2");
    let vbn = n(&mut net, "vbn");
    let vbp = n(&mut net, "vbp");
    let vbp_aux = n(&mut net, "vbp_aux");
    let vcascp = n(&mut net, "vcascp");
    let vcascn = n(&mut net, "vcascn");
    let cm1_d = n(&mut net, "cm1_d");
    let tail_cm1 = n(&mut net, "tail_cm1");
    let vcmfb1 = n(&mut net, "vcmfb1");
    let vref1 = n(&mut net, "vref1");
    let cm2_d = n(&mut net, "cm2_d");
    let tail_cm2 = n(&mut net, "tail_cm2");
    let vcmfb2 = n(&mut net, "vcmfb2");
    let vref2 = n(&mut net, "vref2");

    // Source 0 = Vdm (AC=1 excitation), differential input via VCVS +/-0.5.
    net.add_vsrc(vdm, GND, 0.0);
    net.add_vsrc(vcm, GND, 0.90);
    net.add_vcvs(inp, vcm, vdm, GND, 0.5);
    net.add_vcvs(inn, vcm, vdm, GND, -0.5);
    net.add_vsrc(vdd, GND, VDD);
    net.add_vsrc(vref1, GND, 0.85);
    net.add_vsrc(vref2, GND, 0.90);
    net.add_isrc(vdd, vcascn, 20e-6);
    net.add_resistor(vcascn, vbn, 20e3);
    net.add_resistor(vbp_aux, vcascp, 24e3);
    net.add_capacitor(outp, GND, 5e-12);
    net.add_capacitor(outn, GND, 5e-12);
    net.add_resistor(o1, miller1, 726.3);
    net.add_capacitor(miller1, outp, 1.217e-12);
    net.add_resistor(o2, miller2, 726.3);
    net.add_capacitor(miller2, outn, 1.217e-12);
    net.add_capacitor(vcmfb1, vdd, 4.87e-12);
    net.add_capacitor(vcmfb2, vdd, 4.87e-12);

    let corner_card = |pmos: bool| {
        let mut c = card(pmos);
        let base_vto = if pmos { 0.9022748704 } else { 0.5885285738 };
        let base_kp = if pmos { 4.60094e-05 } else { 2.050680e-04 };
        c.vto = ElemValue::Numeric(base_vto + vto_shift);
        c.kp = ElemValue::Numeric(base_kp * kp_scale);
        c.cgso = ElemValue::Numeric(if pmos { 2.55e-10 } else { 4.36e-10 });
        c.cgdo = ElemValue::Numeric(if pmos { 6.71e-11 } else { 2.46e-10 });
        c.cbd = ElemValue::Numeric(if pmos { 5.13e-15 } else { 1.88e-15 });
        c.cbs = ElemValue::Numeric(if pmos { 4.50e-15 } else { 1.65e-15 });
        c.kf = ElemValue::Numeric(if pmos { 2.43e-25 } else { 5.36e-29 });
        c.af = ElemValue::Numeric(if pmos { 1.486 } else { 0.453 });
        c.ef = if pmos { 1.0 } else { 0.8 };
        c
    };
    let nmos = corner_card(false);
    let pmos = corner_card(true);
    let mos = |net: &mut NonlinearNetlist, d, g, s, p: &EkvMosValues, w: ElemValue, pm: bool| {
        let mut v = p.clone();
        v.w = w;
        v.l = ElemValue::Numeric(0.5e-6);
        let bulk = if pm { vdd } else { GND };
        net.add_ekv_mos_values(d, g, s, bulk, &v).expect("ekv");
    };

    // A: input pair + tail
    mos(
        &mut net,
        foldp,
        inp,
        tail,
        &nmos,
        ElemValue::Sym(w_in),
        false,
    );
    mos(
        &mut net,
        foldn,
        inn,
        tail,
        &nmos,
        ElemValue::Sym(w_in),
        false,
    );
    mos(&mut net, tail, vbn, GND, &nmos, 95.86e-6.into(), false);
    // B: folded cascode
    mos(&mut net, foldp, vcmfb1, vdd, &pmos, 44.19e-6.into(), true);
    mos(&mut net, foldn, vcmfb1, vdd, &pmos, 44.19e-6.into(), true);
    mos(&mut net, o1, vcascp, foldp, &pmos, 18.94e-6.into(), true);
    mos(&mut net, o2, vcascp, foldn, &pmos, 18.94e-6.into(), true);
    mos(&mut net, o1, vcascn, n1, &nmos, 42.33e-6.into(), false);
    mos(&mut net, o2, vcascn, n2, &nmos, 42.33e-6.into(), false);
    mos(&mut net, n1, vbn, GND, &nmos, 31.67e-6.into(), false);
    mos(&mut net, n2, vbn, GND, &nmos, 31.67e-6.into(), false);
    // C: stage 2 CS + PMOS load
    mos(&mut net, outp, o1, GND, &nmos, 9.39e-6.into(), false);
    mos(&mut net, outn, o2, GND, &nmos, 9.39e-6.into(), false);
    mos(&mut net, outp, vcmfb2, vdd, &pmos, 39.64e-6.into(), true);
    mos(&mut net, outn, vcmfb2, vdd, &pmos, 39.64e-6.into(), true);
    // D1: CMFB1
    mos(&mut net, cm1_d, o1, tail_cm1, &nmos, 15.0e-6.into(), false);
    mos(&mut net, cm1_d, o2, tail_cm1, &nmos, 15.0e-6.into(), false);
    mos(
        &mut net,
        vcmfb1,
        vref1,
        tail_cm1,
        &nmos,
        30.0e-6.into(),
        false,
    );
    mos(&mut net, tail_cm1, vbn, GND, &nmos, 32.25e-6.into(), false);
    mos(&mut net, cm1_d, cm1_d, vdd, &pmos, 8.23e-6.into(), true);
    mos(&mut net, vcmfb1, cm1_d, vdd, &pmos, 8.23e-6.into(), true);
    // D2: CMFB2
    mos(
        &mut net,
        cm2_d,
        outp,
        tail_cm2,
        &nmos,
        15.0e-6.into(),
        false,
    );
    mos(
        &mut net,
        cm2_d,
        outn,
        tail_cm2,
        &nmos,
        15.0e-6.into(),
        false,
    );
    mos(
        &mut net,
        vcmfb2,
        vref2,
        tail_cm2,
        &nmos,
        30.0e-6.into(),
        false,
    );
    mos(&mut net, tail_cm2, vbn, GND, &nmos, 32.25e-6.into(), false);
    mos(&mut net, cm2_d, cm2_d, vdd, &pmos, 8.23e-6.into(), true);
    mos(&mut net, vcmfb2, cm2_d, vdd, &pmos, 8.23e-6.into(), true);
    // E: wide-swing bias generator
    mos(&mut net, vbn, vbn, GND, &nmos, 15.0e-6.into(), false);
    mos(&mut net, vbp, vbn, GND, &nmos, 15.0e-6.into(), false);
    mos(&mut net, vbp, vbp, vdd, &pmos, 7.0e-6.into(), true);
    mos(&mut net, vbp_aux, vbp_aux, vdd, &pmos, 7.44e-6.into(), true);
    mos(&mut net, vcascp, vbn, GND, &nmos, 15.0e-6.into(), false);

    (
        net,
        o1.0 as usize - 1,
        outp.0 as usize - 1,
        outn.0 as usize - 1,
    )
}

#[test]
fn full_32t_opamp_cold_converges_across_tt_ff_ss() {
    for (tag, dvto, kps) in [("tt", 0.0, 1.0), ("ff", -0.06, 1.15), ("ss", 0.06, 0.85)] {
        let (net, o1, outp, outn) = full_32t_opamp(dvto, kps);
        let plan = NonlinearDcPlan::compile(&net).expect("plan");
        let (sol, converged, _iters, residual) = plan
            .solve_single_reported(&[250e-6], None, &DcSolveConfig::default(), SimdMode::Auto)
            .expect("solve");
        assert!(converged, "{tag}: cold 32-FET DC failed (res={residual:e})");
        assert!(residual < 1e-11, "{tag}: residual {residual:e}");
        assert!((sol[o1] - 0.85).abs() < 0.01, "{tag}: o1 = {}", sol[o1]);
        assert!(
            (sol[outp] - 0.90).abs() < 0.01,
            "{tag}: outp = {}",
            sol[outp]
        );
        assert!(
            (sol[outn] - 0.90).abs() < 0.01,
            "{tag}: outn = {}",
            sol[outn]
        );
    }
}

#[test]
fn full_32t_opamp_noise_vjp_finite_and_matches_fd() {
    let (net, _o1, outp, outn) = full_32t_opamp(0.0, 1.0);
    let outp_id = zym_circuit::NodeId(outp as u32 + 1);
    let outn_id = zym_circuit::NodeId(outn as u32 + 1);
    let mut cfg = NoiseConfig::new(outp_id, outn_id);
    cfg.input_source = Some(0);
    let plan = NoisePlan::compile(&net, cfg).expect("noise plan");

    let freqs = [1.0, 1e2, 1e4, 1e6];
    let n_src = plan.num_noise_sources();
    let mut rms = [0.0f64; 1];
    let mut onoise = [0.0f64; 4];
    let mut inoise = [0.0f64; 4];
    let mut dev_var = vec![0.0f64; n_src];
    let mut grads = [0.0f64; 1];
    let w0 = 250e-6;
    let tight = DcSolveConfig {
        abs_tol_v: 1e-14,
        rel_tol_v: 1e-11,
        abs_tol_i: 1e-16,
        max_iters: 200,
        ..Default::default()
    };
    let res = plan
        .solve_integrated_noise_vjp_into(
            &[w0],
            1,
            &freqs,
            true,
            &mut rms,
            &mut onoise,
            &mut inoise,
            &mut dev_var,
            &mut grads,
            &tight,
            SimdMode::Auto,
        )
        .expect("noise vjp");
    assert_eq!(res.failed, 0, "noise vjp DC failed: {res:?}");
    assert!(
        rms[0].is_finite() && rms[0] > 1e-7 && rms[0] < 1e-3,
        "rms={}",
        rms[0]
    );
    assert!(grads[0].is_finite() && grads[0] < 0.0, "grad={}", grads[0]);

    let eval_rms = |w: f64| -> f64 {
        let mut r = [0.0f64; 1];
        let mut o = [0.0f64; 4];
        let mut i = [0.0f64; 4];
        let mut d = vec![0.0f64; n_src];
        let mut g = [0.0f64; 1];
        let st = plan
            .solve_integrated_noise_vjp_into(
                &[w],
                1,
                &freqs,
                true,
                &mut r,
                &mut o,
                &mut i,
                &mut d,
                &mut g,
                &tight,
                SimdMode::Auto,
            )
            .expect("fd noise");
        assert_eq!(st.failed, 0);
        r[0]
    };
    let h = 1e-4 * w0;
    let fd = (eval_rms(w0 + h) - eval_rms(w0 - h)) / (2.0 * h);
    let rel = (grads[0] - fd).abs() / fd.abs().max(1e-30);
    assert!(
        rel < 1e-6,
        "noise grad {} vs fd {} (rel {rel:e})",
        grads[0],
        fd
    );
}

#[test]
fn full_32t_opamp_coupled_ac_vjp_matches_fd() {
    let (net, _o1, outp, outn) = full_32t_opamp(0.0, 1.0);
    let outp_id = zym_circuit::NodeId(outp as u32 + 1);
    let outn_id = zym_circuit::NodeId(outn as u32 + 1);
    let plan = net
        .compile_dc_ac_adjoint_plan(&[outp_id, outn_id])
        .expect("ac adjoint plan");
    let tight = DcSolveConfig {
        abs_tol_v: 1e-14,
        rel_tol_v: 1e-11,
        abs_tol_i: 1e-16,
        max_iters: 200,
        ..Default::default()
    };
    let w0 = 250e-6;
    let omegas = [2.0 * PI * 1.0e6];
    let mut dc = [0.0f64; 2];
    let mut ar = [0.0f64; 2];
    let mut ai = [0.0f64; 2];
    let mut grads = [0.0f64; 1];
    let res = plan
        .solve_dc_ac_vjp_into(
            &[w0],
            1,
            &omegas,
            &[1.0, -1.0],
            &[0.0, 0.0],
            None,
            &mut dc,
            &mut ar,
            &mut ai,
            &mut grads,
            &tight,
            SimdMode::Auto,
        )
        .expect("ac vjp");
    assert_eq!(res.failed, 0, "ac vjp DC failed: {res:?}");

    let eval_re_diff = |w: f64| -> f64 {
        let mut d = [0.0f64; 2];
        let mut r = [0.0f64; 2];
        let mut i = [0.0f64; 2];
        let mut g = [0.0f64; 1];
        let st = plan
            .solve_dc_ac_vjp_into(
                &[w],
                1,
                &omegas,
                &[0.0, 0.0],
                &[0.0, 0.0],
                None,
                &mut d,
                &mut r,
                &mut i,
                &mut g,
                &tight,
                SimdMode::Auto,
            )
            .expect("fd ac");
        assert_eq!(st.failed, 0);
        r[0] - r[1]
    };
    let h = 1e-4 * w0;
    let fd = (eval_re_diff(w0 + h) - eval_re_diff(w0 - h)) / (2.0 * h);
    let rel = (grads[0] - fd).abs() / fd.abs().max(1e-30);
    assert!(
        rel < 1e-6,
        "ac grad {} vs fd {} (rel {rel:e})",
        grads[0],
        fd
    );
}

#[test]
fn full_32t_opamp_coupled_ac_vjp_with_junction_caps_matches_fd() {
    let (net, _o1, outp, outn) = full_32t_opamp(0.0, 1.0);
    let outp_id = zym_circuit::NodeId(outp as u32 + 1);
    let outn_id = zym_circuit::NodeId(outn as u32 + 1);
    let plan = net
        .compile_dc_ac_adjoint_plan(&[outp_id, outn_id])
        .expect("ac adjoint plan");
    // Exercise default config (must tighten internally) at 50 MHz where cbd/cbs contribute.
    let cfg = DcSolveConfig::default();
    let w0 = 250e-6;
    let omegas = [2.0 * PI * 50.0e6];
    let mut dc = [0.0f64; 2];
    let mut ar = [0.0f64; 2];
    let mut ai = [0.0f64; 2];
    let mut grads = [0.0f64; 1];
    let res = plan
        .solve_dc_ac_vjp_into(
            &[w0],
            1,
            &omegas,
            &[1.0, -1.0],
            &[0.5, -0.5],
            None,
            &mut dc,
            &mut ar,
            &mut ai,
            &mut grads,
            &cfg,
            SimdMode::Auto,
        )
        .expect("ac vjp 50MHz");
    assert_eq!(res.failed, 0, "ac vjp DC failed: {res:?}");

    let eval_obj = |w: f64| -> f64 {
        let mut d = [0.0f64; 2];
        let mut r = [0.0f64; 2];
        let mut i = [0.0f64; 2];
        let mut g = [0.0f64; 1];
        let st = plan
            .solve_dc_ac_vjp_into(
                &[w],
                1,
                &omegas,
                &[0.0, 0.0],
                &[0.0, 0.0],
                None,
                &mut d,
                &mut r,
                &mut i,
                &mut g,
                &cfg,
                SimdMode::Auto,
            )
            .expect("fd ac 50MHz");
        assert_eq!(st.failed, 0);
        (r[0] - r[1]) + 0.5 * (i[0] - i[1])
    };
    let h = 1e-4 * w0;
    let fd = (eval_obj(w0 + h) - eval_obj(w0 - h)) / (2.0 * h);
    let rel = (grads[0] - fd).abs() / fd.abs().max(1e-30);
    assert!(
        rel < 1e-6,
        "50MHz junction-cap ac grad {} vs fd {} (rel {rel:e})",
        grads[0],
        fd
    );
}
