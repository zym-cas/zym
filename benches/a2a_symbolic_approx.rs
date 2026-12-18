//! Batch A2a — Topology-Agnostic SSA, Tian Closed-Loop Stability & Switched-Capacitor
//! (`z`-domain + `kT/C` noise) benchmarks.
//!
//! Measures (borrowed-plan hot paths, 5 warm-ups + 40 median iterations, release):
//! 1. Pillar 1 — Topology-Agnostic SSA (`power_ssa.rs`):
//!    Buck CCM (< 0.10 ms), Boost CCM (< 0.10 ms), Boost DCM (< 0.10 ms), Flyback CCM (< 0.10 ms),
//!    4th-order Cuk CCM (< 0.50 ms), 4th-order SEPIC CCM (< 0.50 ms), Sync Buck CCM (< 0.10 ms).
//! 2. Pillar 2 — Tian Closed-Loop Stability (`loop_stability.rs`):
//!    Feedback 2-stage Miller op-amp (< 0.60 ms), EKV LDO regulator loop, Bidirectional resistive loop.
//! 3. Pillar 3 — Switched-Capacitor z-Domain & kT/C (`switched_cap.rs`, H = 7):
//!    Sample-and-Hold (< 0.40 ms), Parasitic-Insensitive SC Integrator (< 0.40 ms),
//!    1st-Order SC Low-Pass Filter (< 0.40 ms).
//!
//! Run with: `cargo +1.100.1 bench --bench a2a_symbolic_approx`

use std::hint::black_box;
use std::time::Instant;

use zym_circuit::approx::{
    approx_loop_stability_from_plan, approx_power_ssa_from_plan, approx_switched_cap_from_plans,
    LoopStabilityRequest, PowerSsaRequest, SwitchedCapRequest,
};
use zym_circuit::{
    DcSolveConfig, EkvMosValues, ElemValue, HbConfig, HbPacConfig, HbPacPlan, HbPnoiseConfig,
    HbPnoisePlan, MosPolarity, NonlinearDcPlan, NonlinearNetlist, ShootingLinearSolver,
    ShootingPssConfig, ShootingPssPlan, SimdMode, TransientMethod, GND,
};
use zym_core::Arena;

struct SsaRow {
    circuit: &'static str,
    states: usize,
    median_ms: f64,
    regime: String,
    rel_error: f64,
    err_db: Option<f64>,
    certified: bool,
    latex: String,
}

struct LoopRow {
    circuit: &'static str,
    median_ms: f64,
    bidirectional: bool,
    reverse_ratio: f64,
    regime: String,
    rel_error: f64,
    err_db: Option<f64>,
    err_deg: Option<f64>,
    certified: bool,
    latex: String,
}

struct ScRow {
    circuit: &'static str,
    median_ms: f64,
    settling_ratio: f64,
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
    m
}

fn bench_power_case(
    rows: &mut Vec<SsaRow>,
    name: &'static str,
    net: NonlinearNetlist,
    cfg: ShootingPssConfig,
    vout: zym_circuit::NodeId,
    l_idx: Option<usize>,
) {
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let (traj, pss_res) = plan.solve_single(&[]).unwrap();
    assert!(pss_res.converged, "{name} ShootingPss did not converge");
    let out_arena = Arena::new(4);
    let mut req = PowerSsaRequest::new(vout, GND, &[]);
    req.inductor_elem = l_idx;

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
    rows.push(SsaRow {
        circuit: name,
        states: res.state_count,
        median_ms: med,
        regime: res.conversion_ratio.active_regime.tag(),
        rel_error: res.conversion_ratio.rel_error,
        err_db: res
            .rhp_zero
            .as_ref()
            .and_then(|z| z.err_db)
            .or_else(|| res.control_to_output.as_ref().and_then(|g| g.err_db))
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

fn bench_pillar1_power_ssa(rows: &mut Vec<SsaRow>) {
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
        let l_idx = net.add_inductor(sw, vout, 22.0e-6);
        net.add_capacitor(vout, GND, 22.0e-6);
        net.add_resistor(vout, GND, 6.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_case(rows, "Buck CCM (500 kHz)", net, cfg, vout, Some(l_idx));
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
        let l_idx = net.add_inductor(vin, sw, 15.0e-6);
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
        net.add_capacitor(vout, GND, 47.0e-6);
        net.add_resistor(vout, GND, 12.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_case(rows, "Boost CCM (+RHP zero)", net, cfg, vout, Some(l_idx));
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
        let l_idx = net.add_inductor(vin, sw, 4.0e-6);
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
        net.add_capacitor(vout, GND, 47.0e-6);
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
        bench_power_case(rows, "Boost DCM", net, cfg, vout, Some(l_idx));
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
        let lp_idx = net.add_inductor(vin, lp_sw, 80.0e-6);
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
        let ls_idx = net.add_inductor(GND, sec_d, 20.0e-6);
        net.add_mutual_inductance(lp_idx, ls_idx, 0.998).unwrap();
        net.add_diode(
            sec_d,
            vout,
            ElemValue::Numeric(1e-5),
            ElemValue::Numeric(0.005),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 47.0e-6);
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
        bench_power_case(rows, "Flyback CCM (K=0.998)", net, cfg, vout, Some(lp_idx));
    }

    // 5. 4th-order Cuk CCM
    {
        let c_period = 5.0e-6;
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
            0.04 * c_period,
            0.008 * c_period,
            0.008 * c_period,
            (duty - 0.008) * c_period,
            c_period,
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
        net.add_diode(
            d_an,
            GND,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(0.01),
        )
        .unwrap();
        net.add_inductor(d_an, vout, 200.0e-6);
        net.add_capacitor(vout, GND, 47.0e-6);
        net.add_resistor(vout, GND, 10.0);
        let mut cfg = ShootingPssConfig::new(c_period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_case(rows, "Cuk CCM (4th-order)", net, cfg, vout, None);
    }

    // 6. 4th-order SEPIC CCM (+ RHP zero)
    {
        let s_period = 5.0e-6;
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
            0.04 * s_period,
            0.008 * s_period,
            0.008 * s_period,
            (duty - 0.008) * s_period,
            s_period,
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
        let mut cfg = ShootingPssConfig::new(s_period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_case(rows, "SEPIC CCM (4th-order)", net, cfg, vout, None);
    }

    // 7. Synchronous Buck CCM (2 complementary switches, 0 diodes)
    {
        let duty = 0.50;
        let mut net = NonlinearNetlist::new();
        let vin_n = net.node("vin");
        let ctrl_hs = net.node("ctrl_hs");
        let ctrl_ls = net.node("ctrl_ls");
        let sw = net.node("sw");
        let vout = net.node("vout");
        net.add_vsrc(vin_n, GND, 12.0);
        net.add_vsrc_pulse(
            ctrl_hs,
            GND,
            0.0,
            5.0,
            0.04 * period,
            0.002 * period,
            0.002 * period,
            (duty - 0.002) * period,
            period,
        );
        net.add_vsrc_pulse(
            ctrl_ls,
            GND,
            5.0,
            0.0,
            0.04 * period,
            0.002 * period,
            0.002 * period,
            (duty - 0.002) * period,
            period,
        );
        net.add_smooth_switch(
            vin_n,
            sw,
            ctrl_hs,
            GND,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
        net.add_smooth_switch(
            GND,
            sw,
            ctrl_ls,
            GND,
            ElemValue::Numeric(5e-3),
            ElemValue::Numeric(1.0e6),
            ElemValue::Numeric(2.5),
            ElemValue::Numeric(0.15),
        )
        .unwrap();
        net.add_inductor(sw, vout, 22.0e-6);
        net.add_capacitor(vout, GND, 22.0e-6);
        net.add_resistor(vout, GND, 4.0);
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_min_edge_steps(4)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        bench_power_case(rows, "Sync Buck CCM (0 diodes)", net, cfg, vout, None);
    }
}

fn bench_loop_case(
    rows: &mut Vec<LoopRow>,
    name: &'static str,
    net: NonlinearNetlist,
    probe_idx: usize,
    f_min: f64,
    f_max: f64,
) {
    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let dc_x = dc_plan
        .solve_single(&[], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    let out_arena = Arena::new(4);
    let mut req = LoopStabilityRequest::from_elem(probe_idx, &[]);
    req.f_min = f_min;
    req.f_max = f_max;

    for _ in 0..5 {
        let _ = black_box(
            approx_loop_stability_from_plan(&out_arena, &net, &dc_plan, &dc_x, &req).unwrap(),
        );
    }
    let mut times = Vec::with_capacity(40);
    let mut last = None;
    for _ in 0..40 {
        let t0 = Instant::now();
        let res = approx_loop_stability_from_plan(&out_arena, &net, &dc_plan, &dc_x, &req).unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(res));
    }
    let med = median_ms(&mut times);
    let res = last.unwrap();
    let ugf_part = res
        .ugf_hz
        .as_ref()
        .map_or("-".to_string(), |u| u.latex.clone());
    let pm_part = res
        .phase_margin_deg
        .as_ref()
        .map_or("-".to_string(), |p| p.latex.clone());
    rows.push(LoopRow {
        circuit: name,
        median_ms: med,
        bidirectional: res.bidirectional_used,
        reverse_ratio: res.reverse_ratio,
        regime: res.loop_gain.active_regime.tag(),
        rel_error: res
            .ugf_hz
            .as_ref()
            .map_or(res.loop_gain.rel_error, |u| u.rel_error),
        err_db: res.loop_gain.err_db,
        err_deg: res.phase_margin_deg.as_ref().and_then(|p| p.err_deg),
        certified: res.loop_gain.certified
            && res.ugf_hz.as_ref().is_none_or(|u| u.certified)
            && res.phase_margin_deg.as_ref().is_none_or(|p| p.certified),
        latex: format!("f_{{ugf}}={ugf_part},\\; \\text{{PM}}={pm_part}"),
    });
}

fn bench_pillar2_loop_stability(rows: &mut Vec<LoopRow>) {
    // 1. Feedback 2-stage Miller op-amp (EKV MOSFET)
    {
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
            &ekv_card(MosPolarity::Pmos, 120e-6, 0.5e-6),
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
        net.add_capacitor(out1, out, 10.0e-12);
        net.add_capacitor(out, GND, 2.0e-12);
        bench_loop_case(
            rows,
            "2-stage Miller Op-Amp (EKV)",
            net,
            probe_idx,
            1.0,
            1.0e9,
        );
    }

    // 2. EKV PMOS LDO Regulator Loop (error amp + PMOS pass device + R1/R2 divider + Miller Cc)
    {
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

        // Error amp biasing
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
        // Error pair: vfb UP -> d1 DOWN -> PMOS mirror pulls vgate UP -> PMOS pass turns OFF -> vout DOWN
        let m_err = ekv_card(MosPolarity::Nmos, 30e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, vfb, tail, GND, &m_err).unwrap();
        net.add_ekv_mos_values(vgate, vref, tail, GND, &m_err)
            .unwrap();
        let m_mirr = ekv_card(MosPolarity::Pmos, 25e-6, 0.5e-6);
        net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_mirr).unwrap();
        net.add_ekv_mos_values(vgate, d1, vdd, vdd, &m_mirr)
            .unwrap();
        // Pass PMOS + resistive load + divider (R1=10k, R2=10k -> nominal Vout=1.8V)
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
        // Miller + output capacitance
        net.add_capacitor(vgate, vout, 15.0e-12);
        net.add_capacitor(vout, GND, 5.0e-12);
        bench_loop_case(rows, "PMOS LDO Regulator Loop", net, probe_idx, 1.0, 1.0e9);
    }

    // 3. Bidirectional low-Z resistive feedback loop (Tian required)
    {
        let mut net = NonlinearNetlist::new();
        let vcc = net.node("vcc");
        let x = net.node("x");
        let fb = net.node("fb");
        let y = net.node("y");
        net.add_vsrc(vcc, GND, 0.0);
        net.add_resistor(vcc, fb, 1.0e3);
        let probe_idx = net.add_vsrc(fb, x, 0.0);
        net.add_resistor(x, GND, 200.0);
        net.add_capacitor(x, GND, 20.0e-12);
        net.add_vccs(y, GND, x, GND, 0.15);
        net.add_resistor(y, GND, 500.0);
        net.add_capacitor(y, GND, 150.0e-12);
        net.add_resistor(y, fb, 800.0);
        bench_loop_case(
            rows,
            "Bidirectional Resistive Loop",
            net,
            probe_idx,
            10.0,
            1.0e9,
        );
    }
}

fn bench_sc_case(
    rows: &mut Vec<ScRow>,
    name: &'static str,
    net: NonlinearNetlist,
    in_src: usize,
    vout: zym_circuit::NodeId,
    f_clk: f64,
    harmonics: usize,
    f_sig_grid: Vec<f64>,
) {
    let mut hb_cfg = HbConfig::new(f_clk, harmonics);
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
    let mut pn_cfg = HbPnoiseConfig::new(f_clk, harmonics, vout, GND);
    pn_cfg.hb = hb_cfg;
    pn_cfg.input_source = Some(in_src);
    let pnoise_plan = HbPnoisePlan::compile(&net, &pn_cfg).unwrap();

    let out_arena = Arena::new(4);
    let mut req = SwitchedCapRequest::new(in_src, vout, GND, f_clk, &[]);
    req.f_sig_grid = f_sig_grid;

    for _ in 0..5 {
        let _ = black_box(
            approx_switched_cap_from_plans(&out_arena, &net, &pac_plan, Some(&pnoise_plan), &req)
                .unwrap(),
        );
    }
    let mut times = Vec::with_capacity(40);
    let mut last = None;
    for _ in 0..40 {
        let t0 = Instant::now();
        let res =
            approx_switched_cap_from_plans(&out_arena, &net, &pac_plan, Some(&pnoise_plan), &req)
                .unwrap();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(res));
    }
    let med = median_ms(&mut times);
    let res = last.unwrap();
    let ktc_part = res
        .ktc_noise_var
        .as_ref()
        .map_or("-".to_string(), |k| k.latex.clone());
    rows.push(ScRow {
        circuit: name,
        median_ms: med,
        settling_ratio: res.settling_ratio,
        regime: res.transfer_z.active_regime.tag(),
        rel_error: res.transfer_z.rel_error,
        err_db: res.transfer_z.err_db,
        certified: res.transfer_z.certified
            && res.dc_gain.certified
            && res.ktc_noise_var.as_ref().is_none_or(|k| k.certified),
        latex: format!(
            "H(z)={},\\; \\overline{{v_n^2}}={ktc_part}",
            res.transfer_z.latex
        ),
    });
}

fn bench_pillar3_switched_cap(rows: &mut Vec<ScRow>) {
    let f_clk = 1.0e6;
    // 1. Sample-and-Hold (H = 15 for narrow-pulse held kT/C oracle)
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let vout = net.node("vout");
        let clk1 = net.node("clk1");
        net.add_vsrc_sine(clk1, GND, -1.4, 2.0, f_clk, 0.0, 0.0, 0.0);
        let in_src = net.add_vsrc(vin, GND, 0.0);
        net.add_smooth_switch(
            vin,
            vout,
            clk1,
            GND,
            ElemValue::Numeric(10.0e3),
            ElemValue::Numeric(1.0e9),
            ElemValue::Numeric(0.46),
            ElemValue::Numeric(0.05),
        )
        .unwrap();
        net.add_capacitor(vout, GND, 1.0e-12);
        net.add_resistor(vout, GND, 1.0e9);
        bench_sc_case(
            rows,
            "Sample-and-Hold (H=15)",
            net,
            in_src,
            vout,
            f_clk,
            15,
            vec![1.0e4, 5.0e4, 1.0e5, 2.0e5],
        );
    }

    // 2. Parasitic-Insensitive SC Integrator (H = 7)
    {
        let r_on = 40.0e3;
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let n_l = net.node("n_l");
        let n_r = net.node("n_r");
        let vsum = net.node("vsum");
        let vout = net.node("vout");
        let clk1 = net.node("clk1");
        let clk2 = net.node("clk2");
        net.add_vsrc_sine(clk1, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 0.0);
        net.add_vsrc_sine(clk2, GND, 0.0, 2.0, f_clk, 0.0, 0.0, 180.0);
        let in_src = net.add_vsrc(vin, GND, 0.0);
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
        net.add_capacitor(n_l, n_r, 1.0e-12);
        net.add_capacitor(vsum, vout, 4.0e-12);
        net.add_vcvs(vout, GND, GND, vsum, 1.0e4);
        net.add_resistor(vsum, GND, 1.0e9);
        net.add_resistor(vout, GND, 1.0e9);
        bench_sc_case(
            rows,
            "SC Integrator (H=7)",
            net,
            in_src,
            vout,
            f_clk,
            7,
            vec![2.0e4, 5.0e4, 1.0e5, 2.0e5],
        );
    }

    // 3. 1st-Order SC Low-Pass Filter (H = 7)
    {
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
        bench_sc_case(
            rows,
            "1st-Order SC LPF (H=7)",
            net,
            in_src,
            vout,
            f_clk,
            7,
            vec![2.0e4, 8.0e4, 2.0e5],
        );
    }
}

fn main() {
    let mut ssa_rows = Vec::new();
    let mut loop_rows = Vec::new();
    let mut sc_rows = Vec::new();
    bench_pillar1_power_ssa(&mut ssa_rows);
    bench_pillar2_loop_stability(&mut loop_rows);
    bench_pillar3_switched_cap(&mut sc_rows);

    println!("=== Batch A2a Pillar 1: Topology-Agnostic Power SSA (median 40 iters, release) ===");
    println!(
        "{:<28} | {:>6} | {:>9} | {:<11} | {:>9} | {:>8} | {:>5}",
        "Converter", "States", "Time (ms)", "Regime", "Rel Err", "Err (dB)", "Cert"
    );
    println!("{}", "-".repeat(92));
    for r in &ssa_rows {
        let db = r
            .err_db
            .map_or_else(|| "-".to_string(), |d| format!("{d:.4}"));
        println!(
            "{:<28} | {:>6} | {:>9.3} | {:<11} | {:>9.2e} | {:>8} | {:>5}",
            r.circuit, r.states, r.median_ms, r.regime, r.rel_error, db, r.certified
        );
    }
    println!();

    println!("=== Batch A2a Pillar 2: Tian Closed-Loop Stability (median 40 iters, release) ===");
    println!(
        "{:<28} | {:>9} | {:>5} | {:>8} | {:<21} | {:>9} | {:>8} | {:>8} | {:>5}",
        "Circuit",
        "Time (ms)",
        "BiDir",
        "RevRatio",
        "Regime",
        "UGF Rel",
        "Err (dB)",
        "Err(deg)",
        "Cert"
    );
    println!("{}", "-".repeat(122));
    for r in &loop_rows {
        let db = r
            .err_db
            .map_or_else(|| "-".to_string(), |d| format!("{d:.4}"));
        let deg = r
            .err_deg
            .map_or_else(|| "-".to_string(), |d| format!("{d:.3}"));
        println!(
            "{:<28} | {:>9.3} | {:>5} | {:>8.4} | {:<21} | {:>9.2e} | {:>8} | {:>8} | {:>5}",
            r.circuit,
            r.median_ms,
            r.bidirectional,
            r.reverse_ratio,
            r.regime,
            r.rel_error,
            db,
            deg,
            r.certified
        );
    }
    println!();

    println!(
        "=== Batch A2a Pillar 3: Switched-Capacitor z-Domain & kT/C (median 40 iters, release) ==="
    );
    println!(
        "{:<28} | {:>9} | {:>8} | {:<22} | {:>9} | {:>8} | {:>5}",
        "Circuit", "Time (ms)", "Settle", "Regime", "Rel Err", "Err (dB)", "Cert"
    );
    println!("{}", "-".repeat(104));
    for r in &sc_rows {
        let db = r
            .err_db
            .map_or_else(|| "-".to_string(), |d| format!("{d:.4}"));
        println!(
            "{:<28} | {:>9.3} | {:>8.2} | {:<22} | {:>9.2e} | {:>8} | {:>5}",
            r.circuit, r.median_ms, r.settling_ratio, r.regime, r.rel_error, db, r.certified
        );
    }
    println!();

    println!("=== Emitted Batch A2a Certified LaTeX Formulas ===");
    for r in &ssa_rows {
        println!("[SSA: {}]: ${}$", r.circuit, r.latex);
    }
    for r in &loop_rows {
        println!("[Loop: {}]: ${}$", r.circuit, r.latex);
    }
    for r in &sc_rows {
        println!("[SC: {}]: ${}$", r.circuit, r.latex);
    }
}
