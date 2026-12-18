//! Verification suite for Template ⑤ (Switched-Capacitor z-Domain H(z), R_eq & kT/C Noise).

use std::time::Instant;

use zym_circuit::approx::{
    approx_switched_cap, approx_switched_cap_from_plans, ActiveRegime, SwitchedCapRequest,
};
use zym_circuit::{
    ElemValue, HbConfig, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, NonlinearNetlist,
    GND,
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

fn add_sc_clock_pair(
    net: &mut NonlinearNetlist,
    f_clk: f64,
) -> (zym_circuit::NodeId, zym_circuit::NodeId) {
    let clk1 = net.node("clk1");
    let clk2 = net.node("clk2");
    // HarmonicBalancePlan requires t_delay == 0.0 for Waveform::Pulse, so drive smooth
    // switches with non-overlapping 0/180-deg Sine clocks + positive threshold vth = 0.6 V.
    net.add_vsrc_sine(clk1, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 0.0);
    net.add_vsrc_sine(clk2, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 180.0);
    (clk1, clk2)
}

#[test]
fn sample_and_hold_sc_transfer_and_ktc_noise() {
    let f_clk = 1.0e6; // T_clk = 1 us -> T_clk/2 = 0.5 us
    let c_h = 1.0e-12; // 1 pF
                       // Choose R_on = 50 kOhm -> tau = 50 ns -> settling_ratio = 500ns / 50ns = 10.0 (> 5.0 complete settling)
                       // and RC f_3dB = 3.18 MHz fits comfortably inside H=15 harmonics (15 MHz).
    let r_on = 10.0e3; // tau = 10 ns -> settling_ratio = 120ns / 10ns = 12.0

    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let vout = net.node("vout");
    let clk1 = net.node("clk1");
    // Compact track duty (~12%, d_hold ~ 0.88) so held kT/C dominates S/H baseband PSD
    net.add_vsrc_sine(clk1, GND, -1.4, 2.0, f_clk, 0.0, 0.0, 0.0);

    let in_src = net.add_vsrc(vin, GND, 0.0);
    net.add_smooth_switch(
        vin,
        vout,
        clk1,
        GND,
        ElemValue::Numeric(r_on),
        ElemValue::Numeric(1.0e9),
        ElemValue::Numeric(0.46),
        ElemValue::Numeric(0.05),
    )
    .unwrap();
    net.add_capacitor(vout, GND, c_h);
    net.add_resistor(vout, GND, 1.0e9);

    let mut hb_cfg = HbConfig::new(f_clk, 15);
    hb_cfg.max_iters = 80;
    let out_arena = Arena::new(4);
    let mut req = SwitchedCapRequest::new(in_src, vout, GND, f_clk, &[]);
    req.f_sig_grid = vec![1.0e4, 5.0e4, 1.0e5, 2.0e5];

    let res = approx_switched_cap(&out_arena, &net, &hb_cfg, &req).expect("S/H approx");
    assert_eq!(
        res.transfer_z.active_regime,
        ActiveRegime::ScCompleteSettling
    );
    assert!(res.settling_ratio >= 5.0);
    assert!(
        res.transfer_z.certified,
        "S/H H(z) not certified: db={:?}, rel={:.3e}, latex={}",
        res.transfer_z.err_db, res.transfer_z.rel_error, res.transfer_z.latex
    );
    assert!(res.dc_gain.certified);
    let ktc = res
        .ktc_noise_var
        .as_ref()
        .expect("expected S/H kT/C variance");
    assert!(
        ktc.certified,
        "S/H kT/C noise not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}, latex={}",
        ktc.rel_error, ktc.oracle_value, ktc.approx_value, ktc.latex
    );
}

#[test]
fn parasitic_insensitive_sc_integrator_z_domain_and_ktc() {
    // Non-inverting/inverting stray-insensitive SC integrator (here inverting topology):
    // phi1: Cs charges between vin and GND -> S1(vin -> n_left), S2(n_right -> GND)
    // phi2: Cs transfers to C_f across op-amp virtual ground -> S3(n_left -> GND), S4(n_right -> vsum)
    let f_clk = 1.0e6;
    let c_s = 1.0e-12;
    let c_f = 4.0e-12;
    let r_on = 30.0e3; // tau = 30 ns -> settling_ratio > 5, BW ~ 5.3 MHz well within H=15

    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let n_l = net.node("n_l");
    let n_r = net.node("n_r");
    let vsum = net.node("vsum");
    let vout = net.node("vout");
    let (clk1, clk2) = add_sc_clock_pair(&mut net, f_clk);

    let in_src = net.add_vsrc(vin, GND, 0.0);
    // phi1 switches
    for (p, n) in [(vin, n_l), (n_r, GND)] {
        net.add_smooth_switch(
            p,
            n,
            clk1,
            GND,
            ElemValue::Numeric(r_on),
            ElemValue::Numeric(1.0e9),
            ElemValue::Numeric(0.6),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
    }
    // phi2 switches
    for (p, n) in [(n_l, GND), (n_r, vsum)] {
        net.add_smooth_switch(
            p,
            n,
            clk2,
            GND,
            ElemValue::Numeric(r_on),
            ElemValue::Numeric(1.0e9),
            ElemValue::Numeric(0.6),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
    }
    net.add_capacitor(n_l, n_r, c_s);
    net.add_capacitor(vsum, vout, c_f);
    // Finite high-gain op-amp (A0 = 1e4) + DC leak resistors for HB convergence
    net.add_vcvs(vout, GND, GND, vsum, 1.0e4);
    net.add_resistor(vsum, GND, 1.0e9);
    net.add_resistor(vout, GND, 1.0e9);

    let mut hb_cfg = HbConfig::new(f_clk, 15);
    hb_cfg.max_iters = 80;
    let out_arena = Arena::new(4);
    let mut req = SwitchedCapRequest::new(in_src, vout, GND, f_clk, &[]);
    req.f_sig_grid = vec![2.0e4, 5.0e4, 1.0e5, 2.0e5];

    let res = approx_switched_cap(&out_arena, &net, &hb_cfg, &req).expect("SC integrator approx");
    assert_eq!(
        res.transfer_z.active_regime,
        ActiveRegime::ScCompleteSettling
    );
    assert!(
        res.transfer_z.certified,
        "SC integrator H(z) not certified: db={:?}, rel={:.3e}, latex={}",
        res.transfer_z.err_db, res.transfer_z.rel_error, res.transfer_z.latex
    );
    assert!(
        !res.transfer_z.latex.contains("C_{f}^{2}"),
        "expected SC integrator H(z) to cancel C_f, got latex={}",
        res.transfer_z.latex
    );
    let ktc = res
        .ktc_noise_var
        .as_ref()
        .expect("expected SC integrator kT/C");
    assert!(
        ktc.certified,
        "SC integrator kT/C not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}, latex={}",
        ktc.rel_error, ktc.oracle_value, ktc.approx_value, ktc.latex
    );
    assert!(
        !ktc.latex.contains("(-C_{f})") && !ktc.latex.contains("C_{f}^{4}"),
        "expected SC integrator kT/C without (-C_f)^2 or C_f^4, got latex={}",
        ktc.latex
    );
}

#[test]
fn first_order_sc_lpf_z_domain_req_ktc_and_borrowed_speed() {
    let f_clk = 1.0e6;
    let c_s = 1.0e-12;
    let c_f = 5.0e-12;
    let c_p = 1.0e-12;
    let r_on = 40.0e3; // tau_2sw = 80ns -> f_3dB = 1.99MHz well inside H=15, settling_ratio > 5.0

    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let n_l = net.node("n_l");
    let n_r = net.node("n_r");
    let n_pl = net.node("n_pl");
    let n_pr = net.node("n_pr");
    let vsum = net.node("vsum");
    let vout = net.node("vout");
    let (clk1, clk2) = add_sc_clock_pair(&mut net, f_clk);

    let in_src = net.add_vsrc(vin, GND, 0.0);
    // Sampling branch C_s (phi1: vin->GND, phi2: GND->vsum)
    for (p, n) in [(vin, n_l), (n_r, GND), (vout, n_pl), (n_pr, GND)] {
        net.add_smooth_switch(
            p,
            n,
            clk1,
            GND,
            ElemValue::Numeric(r_on),
            ElemValue::Numeric(1.0e9),
            ElemValue::Numeric(0.6),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
    }
    for (p, n) in [(n_l, GND), (n_r, vsum), (n_pl, vsum), (n_pr, GND)] {
        net.add_smooth_switch(
            p,
            n,
            clk2,
            GND,
            ElemValue::Numeric(r_on),
            ElemValue::Numeric(1.0e9),
            ElemValue::Numeric(0.6),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
    }
    net.add_capacitor(n_l, n_r, c_s);
    net.add_capacitor(n_pl, n_pr, c_p);
    net.add_capacitor(vsum, vout, c_f);
    net.add_vcvs(vout, GND, GND, vsum, 1.0e4);
    net.add_resistor(vsum, GND, 1.0e9);
    net.add_resistor(vout, GND, 1.0e9);

    let mut hb_cfg = HbConfig::new(f_clk, 7);
    hb_cfg.max_iters = 80;
    let u_out = net.net().node_unknown(vout).unwrap();
    let pac_plan = HbPacPlan::compile(
        &net,
        &HbPacConfig {
            hb: hb_cfg.clone(),
            input_source: Some(in_src),
            input_sideband: 0,
            probes: vec![u_out],
        },
    )
    .expect("compile LPF PAC");
    let mut pn_cfg = HbPnoiseConfig::new(f_clk, 7, vout, GND);
    pn_cfg.hb = hb_cfg.clone();
    pn_cfg.input_source = Some(in_src);
    let pnoise_plan = HbPnoisePlan::compile(&net, &pn_cfg).expect("compile LPF Pnoise");

    let out_arena = Arena::new(4);
    let mut req = SwitchedCapRequest::new(in_src, vout, GND, f_clk, &[]);
    req.f_sig_grid = vec![2.0e4, 8.0e4, 2.0e5];

    let res = approx_switched_cap_from_plans(&out_arena, &net, &pac_plan, Some(&pnoise_plan), &req)
        .expect("SC LPF approx");
    assert_eq!(
        res.transfer_z.active_regime,
        ActiveRegime::ScCompleteSettling
    );
    assert!(
        res.transfer_z.certified,
        "SC LPF H(z) not certified: db={:?}, rel={:.3e}, latex={}",
        res.transfer_z.err_db, res.transfer_z.rel_error, res.transfer_z.latex
    );
    assert!(
        !res.transfer_z.latex.contains("C_{3}^{2}"),
        "expected SC LPF H(z) to cancel C_3, got latex={}",
        res.transfer_z.latex
    );
    let req_res = res
        .eq_resistance
        .as_ref()
        .expect("expected R_eq = 1/(C_s f_clk)");
    assert!(
        req_res.certified,
        "SC LPF R_eq not certified: rel={:.3e}, oracle={:.2}, approx={:.2}, latex={}",
        req_res.rel_error, req_res.oracle_value, req_res.approx_value, req_res.latex
    );
    let ktc = res.ktc_noise_var.as_ref().expect("expected SC LPF kT/C");
    assert!(
        ktc.certified,
        "SC LPF kT/C not certified: rel={:.3e}, oracle={:.4e}, approx={:.4e}, latex={}",
        ktc.rel_error, ktc.oracle_value, ktc.approx_value, ktc.latex
    );
    assert!(
        !ktc.latex.contains("C_{3}^{4}"),
        "expected SC LPF kT/C to cancel C_3^4, got latex={}",
        ktc.latex
    );

    let med_ms = median_ms_of_15(|| {
        let _ =
            approx_switched_cap_from_plans(&out_arena, &net, &pac_plan, Some(&pnoise_plan), &req)
                .unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 0.40,
        "SC LPF borrowed SwitchedCap median exceeded 0.40 ms: {med_ms:.3} ms"
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 50.0, "unexpectedly slow: {med_ms:.2} ms");
}

#[test]
fn incomplete_settling_guard_triggers_regime_warning() {
    let f_clk = 1.0e6; // T_clk/2 = 0.5 us
    let c_h = 1.0e-12;
    let r_on = 250.0e3; // tau = 250 ns -> settling_ratio = 2.0 (< 5.0!)

    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let vout = net.node("vout");
    let (clk1, _clk2) = add_sc_clock_pair(&mut net, f_clk);

    let in_src = net.add_vsrc(vin, GND, 0.0);
    net.add_smooth_switch(
        vin,
        vout,
        clk1,
        GND,
        ElemValue::Numeric(r_on),
        ElemValue::Numeric(1.0e9),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.15),
    )
    .unwrap();
    net.add_capacitor(vout, GND, c_h);
    net.add_resistor(vout, GND, 1.0e9);

    let mut hb_cfg = HbConfig::new(f_clk, 15);
    hb_cfg.max_iters = 80;
    let out_arena = Arena::new(4);
    let mut req = SwitchedCapRequest::new(in_src, vout, GND, f_clk, &[]);
    req.f_sig_grid = vec![1.0e4, 5.0e4, 1.0e5];
    req.compute_ktc_noise = false;

    let res =
        approx_switched_cap(&out_arena, &net, &hb_cfg, &req).expect("incomplete settling approx");
    assert_eq!(
        res.transfer_z.active_regime,
        ActiveRegime::ScIncompleteSettling,
        "expected ScIncompleteSettling when settling_ratio={:.2}",
        res.settling_ratio
    );
    assert!(
        res.settling_ratio < 5.0,
        "expected settling_ratio < 5.0, got {:.2}",
        res.settling_ratio
    );
}
