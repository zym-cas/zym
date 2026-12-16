//! Batch A1 — Numerical-Guided Textbook Symbolic Approximation Engine benchmarks.
//!
//! Measures (borrowed-plan hot paths + one-shot totals + 3-jet Taylor + SAG `powi` -> `wpow` micro-fix):
//! 1. Template ①: 2-stage Miller op-amp (`< 0.5 ms`) & 32-FET op-amp (`< 2.0 ms`);
//! 2. Template ②: Buck CCM, Boost CCM (+ RHP zero), Boost DCM, Flyback CCM (`< 0.5 ms`);
//! 3. Template ③: Cross-coupled EKV LC VCO Leeson & degenerated LNA IIP3 (`< 0.8 ms`) + `Taylor3` (`< 2 us`);
//! 4. Micro-benchmark of `sag.rs:1230` `powi` vs `wpow` table lookup;
//! 5. Summary table of generated LaTeX formulas, active regimes, errors, and certification.
//!
//! Run with: `cargo +1.100.1 bench --bench a1_symbolic_approx`

use std::hint::black_box;
use std::time::Instant;

use zym_circuit::approx::{
    approx_analog_ic_from_plans, approx_osc_leeson_from_plan, approx_power_ssa_from_plan,
    approx_rf_iip3_from_plan, extract_device_taylor3_at_dc, AnalogIcRequest, OscLeesonRequest,
    PelgromParams, PowerSsaRequest, RfDriveConvention, RfIip3Request,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, DcSolveConfig, EkvMosValues,
    ElemValue, MosPolarity, NoiseConfig, NoisePlan, NonlinearDcPlan, NonlinearNetlist,
    ShootingLinearSolver, ShootingPssConfig, ShootingPssPlan, SimdMode, TransientMethod,
    TwoToneHbConfig, TwoToneHbPlan, TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::Arena;

struct ShowcaseRow {
    circuit: &'static str,
    metric: &'static str,
    median_ms: f64,
    regime: String,
    rel_error: f64,
    err_db: Option<f64>,
    certified: bool,
    latex: String,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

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

fn bench_template1_miller(rows: &mut Vec<ShowcaseRow>) {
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
    let m_in = ekv_card(MosPolarity::Nmos, 30e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
    let m_load = ekv_card(MosPolarity::Pmos, 25e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(
        out,
        out1,
        vdd,
        vdd,
        &ekv_card(MosPolarity::Pmos, 60e-6, 0.5e-6),
    )
    .unwrap();
    net.add_ekv_mos_values(
        out,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 40e-6, 1e-6),
    )
    .unwrap();
    net.add_capacitor(out1, out, 3.0e-12);
    net.add_capacitor(out, GND, 5.0e-12);

    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(2);
    let nplan = NoisePlan::compile(&net, ncfg).unwrap();

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    req.input_source = Some(2);
    req.spot_freq_hz = 1.0e4;
    req.pelgrom = Some(PelgromParams::default());

    for _ in 0..5 {
        let _ = black_box(
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
                .unwrap(),
        );
    }
    let mut times = Vec::with_capacity(40);
    let mut last = None;
    for _ in 0..40 {
        let t0 = Instant::now();
        let res =
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
                .unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(res));
    }
    let med = median_ms(&mut times);
    let res = last.unwrap();
    rows.push(ShowcaseRow {
        circuit: "2-stage Miller (8 FET)",
        metric: "dc_gain + poles/zero + noise + Vos",
        median_ms: med,
        regime: res.dc_gain.active_regime.tag(),
        rel_error: res.dc_gain.rel_error,
        err_db: res.transfer.err_db,
        certified: res.dc_gain.certified
            && res.transfer.certified
            && res.dominant_poles.first().is_some_and(|p| p.certified)
            && res.dominant_zeros.first().is_some_and(|z| z.certified)
            && res.inoise_psd.as_ref().is_some_and(|n| n.certified)
            && res.offset_variance.as_ref().is_some_and(|v| v.certified),
        latex: format!(
            "A_0={},\\; p_1={},\\; z_1={}",
            res.dc_gain.latex,
            res.dominant_poles.first().map_or("-", |p| p.latex.as_str()),
            res.dominant_zeros.first().map_or("-", |z| z.latex.as_str())
        ),
    });
}

fn bench_template1_32fet(rows: &mut Vec<ShowcaseRow>) {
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
    net.add_ekv_mos_values(
        vbias,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 10e-6, 1e-6),
    )
    .unwrap();
    for k in 0..24 {
        let nb = net.node(&format!("bias_n_{k}"));
        net.add_ekv_mos_values(
            nb,
            vbias,
            GND,
            GND,
            &ekv_card(MosPolarity::Nmos, 5e-6, 1e-6),
        )
        .unwrap();
        net.add_ekv_mos_values(nb, nb, vdd, vdd, &ekv_card(MosPolarity::Pmos, 5e-6, 1e-6))
            .unwrap();
        net.add_capacitor(nb, GND, 50.0e-15);
    }
    net.add_ekv_mos_values(
        tail,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 40e-6, 1e-6),
    )
    .unwrap();
    let m_in = ekv_card(MosPolarity::Nmos, 30e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
    let m_load = ekv_card(MosPolarity::Pmos, 25e-6, 0.5e-6);
    net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
    net.add_ekv_mos_values(
        out,
        out1,
        vdd,
        vdd,
        &ekv_card(MosPolarity::Pmos, 60e-6, 0.5e-6),
    )
    .unwrap();
    net.add_ekv_mos_values(
        out,
        vbias,
        GND,
        GND,
        &ekv_card(MosPolarity::Nmos, 40e-6, 1e-6),
    )
    .unwrap();
    net.add_capacitor(out1, out, 3.0e-12);
    net.add_capacitor(out, GND, 5.0e-12);

    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(2);
    let nplan = NoisePlan::compile(&net, ncfg).unwrap();

    let out_arena = Arena::new(4);
    let mut req = AnalogIcRequest::new(out, GND, &[]);
    req.input_source = Some(2);
    req.pelgrom = Some(PelgromParams::default());

    for _ in 0..3 {
        let _ = black_box(
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
                .unwrap(),
        );
    }
    let mut times = Vec::with_capacity(20);
    let mut last = None;
    for _ in 0..20 {
        let t0 = Instant::now();
        let res =
            approx_analog_ic_from_plans(&out_arena, &net, &dc_plan, &dc_x, Some(&nplan), &req)
                .unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(res));
    }
    let med = median_ms(&mut times);
    let res = last.unwrap();
    rows.push(ShowcaseRow {
        circuit: "32-FET CMOS Op-Amp (57 dev)",
        metric: "SBG + dc_gain + p1 + noise + Vos",
        median_ms: med,
        regime: res.dc_gain.active_regime.tag(),
        rel_error: res.dc_gain.rel_error,
        err_db: res.transfer.err_db,
        certified: res.dc_gain.certified
            && res.transfer.certified
            && res.dominant_poles.first().is_some_and(|p| p.certified)
            && res.inoise_psd.as_ref().is_some_and(|n| n.certified)
            && res.offset_variance.as_ref().is_some_and(|v| v.certified),
        latex: format!(
            "A_0={},\\; p_1={}",
            res.dc_gain.latex,
            res.dominant_poles.first().map_or("-", |p| p.latex.as_str())
        ),
    });
}

fn bench_power_converter(
    rows: &mut Vec<ShowcaseRow>,
    name: &'static str,
    net: NonlinearNetlist,
    cfg: ShootingPssConfig,
    vout: zym_circuit::NodeId,
    l_idx: usize,
) {
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let (traj, pss_res) = plan.solve_single(&[]).unwrap();
    assert!(pss_res.converged);
    let out_arena = Arena::new(4);
    let mut req = PowerSsaRequest::new(vout, GND, &[]);
    req.inductor_elem = Some(l_idx);

    for _ in 0..5 {
        let _ =
            black_box(approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap());
    }
    let mut times = Vec::with_capacity(40);
    let mut last = None;
    for _ in 0..40 {
        let t0 = Instant::now();
        let res = approx_power_ssa_from_plan(&out_arena, &net, &plan, &traj, &req).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(res));
    }
    let med = median_ms(&mut times);
    let res = last.unwrap();
    let wz_part = res
        .rhp_zero
        .as_ref()
        .map_or(String::new(), |z| format!(",\\; \\omega_z={}", z.latex));
    rows.push(ShowcaseRow {
        circuit: name,
        metric: "M(D) + ripple + RHP zero",
        median_ms: med,
        regime: res.conversion_ratio.active_regime.tag(),
        rel_error: res.conversion_ratio.rel_error,
        err_db: res
            .rhp_zero
            .as_ref()
            .and_then(|z| z.err_db)
            .or(res.conversion_ratio.err_db),
        certified: res.conversion_ratio.certified
            && res.inductor_ripple.certified
            && res.output_ripple.certified
            && res.rhp_zero.as_ref().is_none_or(|z| z.certified),
        latex: format!(
            "M={}{wz_part},\\; \\Delta I_L={}",
            res.conversion_ratio.latex, res.inductor_ripple.latex
        ),
    });
}

fn bench_template2_power(rows: &mut Vec<ShowcaseRow>) {
    let period = 2.0e-6;
    // 1. Buck CCM
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin, GND, 24.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (0.40 - 0.008) * period,
            period,
        );
        net.add_smooth_switch(
            vin,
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
        let l_idx = net.add_inductor(sw, vout, 22e-6);
        net.add_capacitor(vout, GND, 22e-6);
        net.add_resistor(vout, GND, 6.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_converter(rows, "Buck CCM (500 kHz)", net, cfg, vout, l_idx);
    }
    // 2. Boost CCM (+ RHP zero)
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin, GND, 12.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (0.50 - 0.008) * period,
            period,
        );
        let l_idx = net.add_inductor(vin, sw, 15e-6);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(
            sw,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47e-6);
        net.add_resistor(vout, GND, 12.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_converter(rows, "Boost CCM (+RHP zero)", net, cfg, vout, l_idx);
    }
    // 3. Boost DCM
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let ctrl = net.node("ctrl");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin, GND, 12.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.008 * period,
            0.008 * period,
            (0.35 - 0.008) * period,
            period,
        );
        let l_idx = net.add_inductor(vin, sw, 4e-6);
        net.add_smooth_switch(
            sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        net.add_diode(
            sw,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47e-6);
        net.add_resistor(vout, GND, 120.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Bdf2)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 50;
        bench_power_converter(rows, "Boost DCM", net, cfg, vout, l_idx);
    }
    // 4. Flyback CCM (K=0.998)
    {
        let f_period = 4.0e-6;
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let ctrl = net.node("ctrl");
        let lp_sw = net.node("lp_sw");
        let sec_d = net.node("sec_d");
        let vout = net.node("vout");
        net.add_vsrc(vin, GND, 24.0);
        net.add_vsrc_pulse(
            ctrl,
            GND,
            0.0,
            5.0,
            0.04 * f_period,
            0.008 * f_period,
            0.008 * f_period,
            (0.40 - 0.008) * f_period,
            f_period,
        );
        let lp_idx = net.add_inductor(vin, lp_sw, 80e-6);
        net.add_smooth_switch(
            lp_sw,
            GND,
            ctrl,
            GND,
            ElemValue::Numeric(0.005),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.25),
        )
        .unwrap();
        net.add_resistor(lp_sw, vin, 4.0e3);
        let ls_idx = net.add_inductor(GND, sec_d, 20e-6);
        net.add_mutual_inductance(lp_idx, ls_idx, 0.998).unwrap();
        net.add_diode(
            sec_d,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47e-6);
        net.add_resistor(vout, GND, 8.0);
        let mut cfg = ShootingPssConfig::new(f_period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.max_shooting_iters = 50;
        bench_power_converter(rows, "Flyback CCM (K=0.998)", net, cfg, vout, lp_idx);
    }
}

fn bench_template3_rf_osc(rows: &mut Vec<ShowcaseRow>) -> (f64, f64) {
    // 1. Cross-coupled EKV LC VCO Leeson
    {
        let mut net = NonlinearNetlist::new();
        let vdd = net.node("vdd");
        let vp = net.node("vp");
        let vn = net.node("vn");
        let vdd_src = net.add_vsrc(vdd, GND, 1.2);
        net.add_inductor(vdd, vp, 8.0e-9);
        net.add_inductor(vdd, vn, 8.0e-9);
        net.add_resistor(vdd, vp, 1.2e3);
        net.add_resistor(vdd, vn, 1.2e3);
        net.add_capacitor(vp, GND, 3.0e-12);
        net.add_capacitor(vn, GND, 3.0e-12);

        let mut nmos = EkvMosValues::with_geometry(35e-6, 0.5e-6, 2.0e-4, 0.45);
        nmos.polarity = MosPolarity::Nmos;
        nmos.cox = ElemValue::Numeric(8.5e-3);
        nmos.cbd = ElemValue::Numeric(4.0e-15);
        nmos.cbs = ElemValue::Numeric(4.0e-15);
        nmos.kf = ElemValue::Numeric(1.0e-23);
        nmos.af = ElemValue::Numeric(1.0);
        nmos.ef = 1.15;
        nmos.ntnoi = ElemValue::Numeric(1.5);
        net.add_ekv_mos_values(vp, vn, GND, GND, &nmos).unwrap();
        net.add_ekv_mos_values(vn, vp, GND, GND, &nmos).unwrap();

        let u_vp = net.net().node_unknown(vp).unwrap() as u32;
        let mut cfg = AutonomousPnoiseConfig::new(1.0e9, 7)
            .with_phase_unknown(u_vp)
            .with_supply_sources(vec![vdd_src]);
        cfg.auto.startup = AutoStartup::TransientFft {
            t_stop: Some(40.0e-9),
            n_steps: 4096,
            kick_node: Some(u_vp),
            kick_v: 20.0e-3,
        };
        let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
        let offsets = [1.0e4, 1.0e6, 1.0e7];
        let pnoise_res = plan.solve_single(&[], &offsets).unwrap();

        let out_arena = Arena::new(4);
        let mut req = OscLeesonRequest::new(&offsets, &[]);
        req.tank_p = Some(vp);
        req.tank_n = Some(vn);

        for _ in 0..5 {
            let _ = black_box(
                approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap(),
            );
        }
        let mut times = Vec::with_capacity(40);
        let mut last = None;
        for _ in 0..40 {
            let t0 = Instant::now();
            let res =
                approx_osc_leeson_from_plan(&out_arena, &net, &plan, &pnoise_res, &req).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            last = Some(black_box(res));
        }
        let med = median_ms(&mut times);
        let res = last.unwrap();
        rows.push(ShowcaseRow {
            circuit: "EKV Cross-Coupled LC VCO",
            metric: "Leeson phase noise L(df)",
            median_ms: med,
            regime: res.phase_noise.active_regime.tag(),
            rel_error: res.phase_noise.rel_error,
            err_db: res.phase_noise.err_db,
            certified: res.phase_noise.certified && res.f0.certified && res.q_loaded.certified,
            latex: res.phase_noise.latex,
        });
    }

    // 2. Degenerated LNA IIP3 (Pass-2 g2^2 feedback active)
    let taylor_ekv_us = {
        let mut net = NonlinearNetlist::new();
        let vdd = net.node("vdd");
        let vin = net.node("vin");
        let gate = net.node("gate");
        let src_n = net.node("src_n");
        let out = net.node("out");
        let r_load = 500.0;
        let r_s = 50.0;

        net.add_vsrc(vdd, GND, 1.8);
        let rf_src = net.add_vsrc(vin, GND, 0.90);
        net.add_resistor(vin, gate, r_s);
        net.add_resistor(vdd, out, r_load);
        net.add_resistor(src_n, GND, 120.0);
        let mut m1 = EkvMosValues::with_geometry(40e-6, 0.5e-6, 2.0e-4, 0.45);
        m1.polarity = MosPolarity::Nmos;
        m1.lambda = ElemValue::Numeric(0.02);
        net.add_ekv_mos_values(out, gate, src_n, src_n, &m1)
            .unwrap();

        let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
        let dc_x = dc_plan
            .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
            .unwrap();
        for _ in 0..50 {
            let _ = black_box(extract_device_taylor3_at_dc(&net, 0, &dc_x, &[], 0).unwrap());
        }
        let mut t3_samples = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            for _ in 0..100 {
                let _ = black_box(extract_device_taylor3_at_dc(&net, 0, &dc_x, &[], 0).unwrap());
            }
            t3_samples.push(t0.elapsed().as_secs_f64() * 1e6 / 100.0);
        }
        let t3_med = median_ms(&mut t3_samples);

        let mut cfg =
            TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 5 })
                .with_tone_sources(vec![
                    TwoToneSource::cos(rf_src, 1, 0, 5.0e-3),
                    TwoToneSource::cos(rf_src, 0, 1, 5.0e-3),
                ]);
        cfg.abs_tol_v = 1e-14;
        cfg.rel_tol_v = 1e-14;
        let plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
        let spec = plan.solve_single(&[]).unwrap();

        let out_arena = Arena::new(4);
        let mut req =
            RfIip3Request::new(out, r_load, RfDriveConvention::SeriesMatched { r_s }, &[]);
        req.input_source = Some(rf_src);

        for _ in 0..5 {
            let _ =
                black_box(approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap());
        }
        let mut times = Vec::with_capacity(40);
        let mut last = None;
        for _ in 0..40 {
            let t0 = Instant::now();
            let res = approx_rf_iip3_from_plan(&out_arena, &net, &plan, &spec, &req).unwrap();
            times.push(t0.elapsed().as_secs_f64() * 1e3);
            last = Some(black_box(res));
        }
        let med = median_ms(&mut times);
        let res = last.unwrap();
        rows.push(ShowcaseRow {
            circuit: "Degenerated LNA (Pass-2 g2^2)",
            metric: "A_IIP3 + IIP3_dBm",
            median_ms: med,
            regime: res.iip3_dbm.active_regime.tag(),
            rel_error: res.iip3_v.rel_error,
            err_db: res.iip3_dbm.err_db,
            certified: res.iip3_v.certified && res.iip3_dbm.certified,
            latex: res.iip3_v.latex,
        });
        t3_med
    };

    // 3. BJT Taylor3 timing
    let taylor_bjt_us = {
        let mut net = NonlinearNetlist::new();
        let vcc = net.node("vcc");
        let vb = net.node("vb");
        let vc = net.node("vc");
        net.add_vsrc(vcc, GND, 3.3);
        net.add_vsrc(vb, GND, 0.72);
        net.add_resistor(vcc, vc, 50.0);
        net.add_bjt_ebers_moll(vc, vb, GND, 1e-15, 100.0, 1.0, 0.02585)
            .unwrap();
        let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
        let dc_x = dc_plan
            .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
            .unwrap();
        for _ in 0..50 {
            let _ = black_box(extract_device_taylor3_at_dc(&net, 0, &dc_x, &[], 0).unwrap());
        }
        let mut samples = Vec::with_capacity(200);
        for _ in 0..200 {
            let t0 = Instant::now();
            for _ in 0..100 {
                let _ = black_box(extract_device_taylor3_at_dc(&net, 0, &dc_x, &[], 0).unwrap());
            }
            samples.push(t0.elapsed().as_secs_f64() * 1e6 / 100.0);
        }
        median_ms(&mut samples)
    };

    (taylor_ekv_us, taylor_bjt_us)
}

fn bench_sag_powi_vs_wpow() -> (f64, f64) {
    let m = 32usize;
    let deg = 7usize;
    let n_corners = 4usize;
    let n_terms = 256usize;
    let grid: Vec<f64> = (0..m)
        .map(|j| 10.0f64.powf(1.0 + 7.0 * (j as f64) / ((m - 1) as f64)))
        .collect();
    let mut wpow = vec![1.0f64; (deg + 1) * m];
    for k in 1..=deg {
        for j in 0..m {
            wpow[k * m + j] = wpow[(k - 1) * m + j] * grid[j];
        }
    }
    let term_k: Vec<usize> = (0..n_terms).map(|i| i % (deg + 1)).collect();
    let corner_val = vec![1.25f64; n_terms * n_corners];
    let ref_abs = vec![2.5f64; n_corners * m];

    let mut before_us = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for t in 0..n_terms {
            let k = term_k[t];
            for ci in 0..n_corners {
                let tv = corner_val[t * n_corners + ci];
                for j in 0..m {
                    let w = grid[j].powi(k as i32);
                    let contrib = tv * w / ref_abs[ci * m + j];
                    if contrib > acc {
                        acc = contrib;
                    }
                }
            }
        }
        black_box(acc);
        before_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let mut after_us = Vec::with_capacity(60);
    for _ in 0..60 {
        let t0 = Instant::now();
        let mut acc = 0.0f64;
        for t in 0..n_terms {
            let k = term_k[t];
            for ci in 0..n_corners {
                let tv = corner_val[t * n_corners + ci];
                for j in 0..m {
                    let w = wpow[k * m + j];
                    let contrib = tv * w / ref_abs[ci * m + j];
                    if contrib > acc {
                        acc = contrib;
                    }
                }
            }
        }
        black_box(acc);
        after_us.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    (median_ms(&mut before_us), median_ms(&mut after_us))
}

fn main() {
    let mut rows = Vec::new();
    bench_template1_miller(&mut rows);
    bench_template1_32fet(&mut rows);
    bench_template2_power(&mut rows);
    let (taylor_ekv_us, taylor_bjt_us) = bench_template3_rf_osc(&mut rows);
    let (powi_us, wpow_us) = bench_sag_powi_vs_wpow();

    println!("=== Batch A1 Showcase Benchmark Results (median, release) ===");
    println!(
        "{:<30} | {:>9} | {:<22} | {:>9} | {:>8} | {:>5}",
        "Circuit", "Time (ms)", "Active Regime", "Rel Err", "Err (dB)", "Cert"
    );
    println!("{}", "-".repeat(98));
    for r in &rows {
        let db_str = r
            .err_db
            .map_or_else(|| "—".to_string(), |d| format!("{d:.4}"));
        println!(
            "{:<30} | {:>9.3} | {:<22} | {:>9.2e} | {:>8} | {:>5}",
            r.circuit, r.median_ms, r.regime, r.rel_error, db_str, r.certified
        );
    }
    println!();
    println!(
        "3-Jet Taylor (`extract_device_taylor3_at_dc`): EKV={taylor_ekv_us:.3} us, BJT={taylor_bjt_us:.3} us"
    );
    println!(
        "SAG Triple-Loop Scoring (`n_terms=256, m=32, corners=4`): powi={powi_us:.2} us -> wpow={wpow_us:.2} us ({:.2}x speedup)",
        powi_us / wpow_us
    );
    println!();
    println!("=== Emitted Showcase LaTeX Formulas ===");
    for r in &rows {
        println!("[{}] ({}): ${}$", r.circuit, r.metric, r.latex);
    }
}
