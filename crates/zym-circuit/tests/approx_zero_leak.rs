//! Memory hygiene and zero-leak verification across all 5 Batch A1 + A2a templates:
//! guarantees `scratch_node_count() == 0` and `scratch_ext_count() == 0` on EVERY call,
//! and `base_big_delta == 0` across 245 mixed calls into an external `out_arena`
//! after 1 warm-up round.

use std::f64::consts::TAU;

use zym_circuit::approx::{
    approx_analog_ic_from_plans, approx_loop_stability_from_plan, approx_osc_leeson_from_plan,
    approx_power_ssa_from_plan, approx_rf_iip3_from_plan, approx_switched_cap_from_plans,
    AnalogIcRequest, LoopStabilityRequest, OscLeesonRequest, PelgromParams, PowerSsaRequest,
    RfDriveConvention, RfIip3Request, SwitchedCapRequest,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, DcSolveConfig, EkvMosValues,
    ElemValue, HbConfig, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, MosPolarity,
    NoiseConfig, NoisePlan, NonlinearDcPlan, NonlinearNetlist, ShootingLinearSolver,
    ShootingPssConfig, ShootingPssPlan, SimdMode, TransientMethod, TwoToneHbConfig, TwoToneHbPlan,
    TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::{Arena, RegionKind};

#[test]
fn approx_templates_zero_scratch_and_zero_big_leak_over_200_mixed_calls() {
    // 1. Template ①: Common-source EKV MOSFET + Pelgrom mismatch + NoisePlan
    let (net_ic, dc_plan, dc_x, noise_plan, out_ic) = {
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
        let mut m1 = EkvMosValues::with_geometry(20.0e-6, 0.5e-6, 1.8e-4, 0.45);
        m1.polarity = MosPolarity::Nmos;
        m1.lambda = ElemValue::Numeric(0.05);
        m1.cox = ElemValue::Numeric(8.5e-3);
        m1.kf = ElemValue::Numeric(1.0e-24);
        m1.af = ElemValue::Numeric(1.0);
        net.add_ekv_mos_values(out, gate, GND, GND, &m1).unwrap();
        let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
        let dc_x = dc_plan
            .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
            .unwrap();
        let mut ncfg = NoiseConfig::new(out, GND);
        ncfg.input_source = Some(1);
        let noise_plan = NoisePlan::compile(&net, ncfg).unwrap();
        (net, dc_plan, dc_x, noise_plan, out)
    };
    let mut req_ic = AnalogIcRequest::new(out_ic, GND, &[]);
    req_ic.input_source = Some(1);
    req_ic.spot_freq_hz = 1.0e4;
    req_ic.pelgrom = Some(PelgromParams::default());

    // 2. Template ②: Buck CCM
    let (net_pwr, pss_plan, pss_traj, vout_pwr, l_idx_pwr) = {
        let period = 2.0e-6;
        let duty = 0.40;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin_n, GND, 24.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (duty - 0.008) * period,
            period,
        );
        net.add_smooth_switch(
            vin_n,
            sw,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(GND, sw, ElemValue::Numeric(1e-5), ElemValue::Numeric(0.005))
            .unwrap();
        let l_idx = net.add_inductor(sw, vout, 22.0e-6);
        net.add_capacitor(vout, GND, 22.0e-6);
        net.add_resistor(vout, GND, 6.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(64)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let (traj, pss_res) = plan.solve_single(&[]).unwrap();
        assert!(pss_res.converged);
        (net, plan, traj, vout, l_idx)
    };
    let mut req_pwr = PowerSsaRequest::new(vout_pwr, GND, &[]);
    req_pwr.inductor_elem = Some(l_idx_pwr);

    // 3. Template ③A: RLC VdP Oscillator Leeson
    let (net_osc, osc_plan, osc_res, vt_osc, offsets_osc) = {
        let l_val = 2.0e-9;
        let c_val = 5.0e-12;
        let r_tank = 1.0e3;
        let g_neg = 1.02e-3_f64;
        let alpha3 = 0.04e-3_f64;
        let mut net = NonlinearNetlist::new();
        let vt = net.node("vt");
        net.add_inductor(vt, GND, l_val);
        net.add_capacitor(vt, GND, c_val);
        net.add_resistor(vt, GND, r_tank);
        let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
        let neg_g = net
            .arena()
            .rat(RegionKind::Base, -(g_neg * 1e6).round() as i64, 1_000_000);
        let al = net
            .arena()
            .rat(RegionKind::Base, (alpha3 * 1e6).round() as i64, 1_000_000);
        let lin_t = net.arena().mul(RegionKind::Base, &[neg_g, v0]);
        let v3 = net
            .arena()
            .pow(RegionKind::Base, v0, net.arena().int(RegionKind::Base, 3));
        let cub_t = net.arena().mul(RegionKind::Base, &[al, v3]);
        let i_neg = net.arena().add(RegionKind::Base, &[lin_t, cub_t]);
        net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);
        let f0_nom = 1.0 / (TAU * (l_val * c_val).sqrt());
        let amp0 = ((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3).sqrt();
        let v_unk = net.net().node_unknown(vt).unwrap();
        let harmonics = 5usize;
        let k = 2 * harmonics + 1;
        let mut cfg =
            AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
        let mut x_init = vec![0.0; net.unknowns() * k];
        x_init[v_unk * k + 1] = amp0;
        let l_br = usize::from(v_unk == 0);
        x_init[l_br * k + 2] = amp0 / (TAU * f0_nom * l_val);
        cfg.auto.startup = AutoStartup::Guess {
            f0_hz: f0_nom,
            x_init,
        };
        let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
        let offsets = [1.0e3, 1.0e4, 1.0e5];
        let pnoise_res = plan.solve_single(&[], &offsets).unwrap();
        (net, plan, pnoise_res, vt, offsets)
    };
    let mut req_osc = OscLeesonRequest::new(&offsets_osc, &[]);
    req_osc.tank_p = Some(vt_osc);

    // 4. Template ③B: BJT CE IIP3
    let (net_rf, rf_plan, rf_spec, vc_rf, vin_rf, r_load_rf) = {
        let mut net = NonlinearNetlist::new();
        let vcc = net.node("vcc");
        let vb = net.node("vb");
        let vc = net.node("vc");
        let r_load = 50.0;
        net.add_vsrc(vcc, GND, 3.3);
        let v_in = net.add_vsrc(vb, GND, 0.72);
        net.add_resistor(vcc, vc, r_load);
        net.add_bjt_ebers_moll(vc, vb, GND, 1e-15, 100.0, 1.0, 0.02585)
            .unwrap();
        let mut cfg = TwoToneHbConfig::new(10.0e6, 11.0e6, TwoToneTruncation::Diamond { order: 5 })
            .with_tone_sources(vec![
                TwoToneSource::cos(v_in, 1, 0, 2.0e-3),
                TwoToneSource::cos(v_in, 0, 1, 2.0e-3),
            ]);
        cfg.abs_tol_v = 1e-14;
        cfg.rel_tol_v = 1e-14;
        let plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
        let spec = plan.solve_single(&[]).unwrap();
        (net, plan, spec, vc, v_in, r_load)
    };
    let mut req_rf = RfIip3Request::new(
        vc_rf,
        r_load_rf,
        RfDriveConvention::DirectVoltage { r_ref: 50.0 },
        &[],
    );
    req_rf.input_source = Some(vin_rf);

    // 5. Template ② (A2a): 4th-order SEPIC CCM
    let (net_sepic, sepic_plan, sepic_traj, vout_sepic) = {
        let period = 5.0e-6;
        let duty = 0.40;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let d_an = net.node("d_an");
        let vout = net.node("vout");
        net.add_vsrc(vin_n, GND, 12.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (duty - 0.008) * period,
            period,
        );
        net.add_inductor(vin_n, sw, 200.0e-6);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_capacitor(sw, d_an, 10.0e-6);
        net.add_inductor(d_an, GND, 200.0e-6);
        net.add_diode(
            d_an,
            vout,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(0.01),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47.0e-6);
        net.add_resistor(vout, GND, 10.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let (traj, pss_res) = plan.solve_single(&[]).unwrap();
        assert!(pss_res.converged);
        (net, plan, traj, vout)
    };
    let req_sepic = PowerSsaRequest::new(vout_sepic, GND, &[]);

    // 6. Template ④: Feedback 2-stage Miller op-amp (Tian closed-loop stability)
    let (net_loop, loop_plan, loop_dc_x, loop_probe) = {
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
        let probe_idx = net.add_vsrc(out, inp, 0.0);
        let card = |pol: MosPolarity, w: f64, l: f64| {
            let mut m = EkvMosValues::with_geometry(w, l, 1.8e-4, 0.45);
            m.polarity = pol;
            m.lambda = ElemValue::Numeric(0.05);
            m.cox = ElemValue::Numeric(8.5e-3);
            m.cgso = ElemValue::Numeric(2.0e-10);
            m.cgdo = ElemValue::Numeric(2.0e-10);
            m
        };
        net.add_ekv_mos_values(
            vbias,
            vbias,
            GND,
            GND,
            &card(MosPolarity::Nmos, 20e-6, 1e-6),
        )
        .unwrap();
        net.add_ekv_mos_values(tail, vbias, GND, GND, &card(MosPolarity::Nmos, 40e-6, 1e-6))
            .unwrap();
        let m_in = card(MosPolarity::Nmos, 30e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
        net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
        let m_load = card(MosPolarity::Pmos, 25e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
        net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
        net.add_ekv_mos_values(
            out,
            out1,
            vdd,
            vdd,
            &card(MosPolarity::Pmos, 120e-6, 0.5e-6),
        )
        .unwrap();
        net.add_ekv_mos_values(out, vbias, GND, GND, &card(MosPolarity::Nmos, 40e-6, 1e-6))
            .unwrap();
        net.add_capacitor(out1, out, 10.0e-12);
        net.add_capacitor(out, GND, 2.0e-12);
        let plan = NonlinearDcPlan::compile(&net).unwrap();
        let dc_x = plan
            .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
            .unwrap();
        (net, plan, dc_x, probe_idx)
    };
    let mut req_loop = LoopStabilityRequest::from_elem(loop_probe, &[]);
    req_loop.f_min = 1.0;
    req_loop.f_max = 1.0e9;

    // 7. Template ⑤: 1st-Order SC LPF (H = 7, HbPacPlan + HbPnoisePlan)
    let (net_sc, sc_pac_plan, sc_pnoise_plan, sc_in_src, sc_vout, sc_f_clk) = {
        let f_clk = 1.0e6;
        let r_on = 40.0e3;
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let n_l = net.node("n_l");
        let n_r = net.node("n_r");
        let n_pl = net.node("n_pl");
        let n_pr = net.node("n_pr");
        let vsum = net.node("vsum");
        let vout = net.node("vout");
        let clk1 = net.node("clk1");
        let clk2 = net.node("clk2");
        net.add_vsrc_sine(clk1, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 0.0);
        net.add_vsrc_sine(clk2, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 180.0);
        let in_src = net.add_vsrc(vin, GND, 0.0);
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
        net.add_capacitor(n_l, n_r, 1.0e-12);
        net.add_capacitor(n_pl, n_pr, 1.0e-12);
        net.add_capacitor(vsum, vout, 5.0e-12);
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
        .unwrap();
        let mut pn_cfg = HbPnoiseConfig::new(f_clk, 7, vout, GND);
        pn_cfg.hb = hb_cfg;
        pn_cfg.input_source = Some(in_src);
        let pnoise_plan = HbPnoisePlan::compile(&net, &pn_cfg).unwrap();
        (net, pac_plan, pnoise_plan, in_src, vout, f_clk)
    };
    let mut req_sc = SwitchedCapRequest::new(sc_in_src, sc_vout, GND, sc_f_clk, &[]);
    req_sc.f_sig_grid = vec![2.0e4, 8.0e4, 2.0e5];

    let out_arena = Arena::new(4);

    // Warm-up call (populates out_arena BaseRegion once for all 7 fixtures across all 5 templates)
    {
        let r1 = approx_analog_ic_from_plans(
            &out_arena,
            &net_ic,
            &dc_plan,
            &dc_x,
            Some(&noise_plan),
            &req_ic,
        )
        .unwrap();
        assert!(r1.dc_gain.certified);
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r2 = approx_power_ssa_from_plan(&out_arena, &net_pwr, &pss_plan, &pss_traj, &req_pwr)
            .unwrap();
        assert!(r2.conversion_ratio.certified);
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r3 = approx_osc_leeson_from_plan(&out_arena, &net_osc, &osc_plan, &osc_res, &req_osc)
            .unwrap();
        assert!(r3.phase_noise.certified);
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r4 =
            approx_rf_iip3_from_plan(&out_arena, &net_rf, &rf_plan, &rf_spec, &req_rf).unwrap();
        assert!(r4.iip3_v.certified);
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r5 = approx_power_ssa_from_plan(
            &out_arena,
            &net_sepic,
            &sepic_plan,
            &sepic_traj,
            &req_sepic,
        )
        .unwrap();
        assert_eq!(r5.state_count, 4);
        assert!(r5.conversion_ratio.certified);
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r6 = approx_loop_stability_from_plan(
            &out_arena, &net_loop, &loop_plan, &loop_dc_x, &req_loop,
        )
        .unwrap();
        assert!(r6.loop_gain.certified);
        assert!(r6.phase_margin_deg.as_ref().is_some_and(|p| p.certified));
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);

        let r7 = approx_switched_cap_from_plans(
            &out_arena,
            &net_sc,
            &sc_pac_plan,
            Some(&sc_pnoise_plan),
            &req_sc,
        )
        .unwrap();
        assert!(r7.transfer_z.certified);
        assert!(r7.ktc_noise_var.as_ref().is_some_and(|k| k.certified));
        assert_eq!(out_arena.scratch_node_count(), 0);
        assert_eq!(out_arena.scratch_ext_count(), 0);
    }

    let base_big_before = out_arena.base_big.len();

    // 245 mixed calls (35 rounds × 7 fixtures across all 5 templates)
    for round in 0..35 {
        approx_analog_ic_from_plans(
            &out_arena,
            &net_ic,
            &dc_plan,
            &dc_x,
            Some(&noise_plan),
            &req_ic,
        )
        .unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at analog_ic round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at analog_ic round {round}"
        );

        approx_power_ssa_from_plan(&out_arena, &net_pwr, &pss_plan, &pss_traj, &req_pwr).unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at power_ssa round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at power_ssa round {round}"
        );

        approx_osc_leeson_from_plan(&out_arena, &net_osc, &osc_plan, &osc_res, &req_osc).unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at osc_leeson round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at osc_leeson round {round}"
        );

        approx_rf_iip3_from_plan(&out_arena, &net_rf, &rf_plan, &rf_spec, &req_rf).unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at rf_iip3 round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at rf_iip3 round {round}"
        );

        approx_power_ssa_from_plan(&out_arena, &net_sepic, &sepic_plan, &sepic_traj, &req_sepic)
            .unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at sepic_ssa round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at sepic_ssa round {round}"
        );

        approx_loop_stability_from_plan(&out_arena, &net_loop, &loop_plan, &loop_dc_x, &req_loop)
            .unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at loop_stability round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at loop_stability round {round}"
        );

        approx_switched_cap_from_plans(
            &out_arena,
            &net_sc,
            &sc_pac_plan,
            Some(&sc_pnoise_plan),
            &req_sc,
        )
        .unwrap();
        assert_eq!(
            out_arena.scratch_node_count(),
            0,
            "scratch node leak at switched_cap round {round}"
        );
        assert_eq!(
            out_arena.scratch_ext_count(),
            0,
            "scratch ext leak at switched_cap round {round}"
        );
    }

    let base_big_delta = out_arena.base_big.len() - base_big_before;
    assert_eq!(
        base_big_delta, 0,
        "BaseRegion big-coeff leak detected across 245 calls: delta={base_big_delta}"
    );
}
