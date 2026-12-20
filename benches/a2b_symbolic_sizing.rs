use std::f64::consts::{PI, TAU};
use std::hint::black_box;
use std::time::Instant;

use zym_circuit::approx::{
    size_analog_ic_from_plans, size_osc_leeson_from_plan, size_power_converter_from_plan,
    size_rf_iip3_from_plan, AnalogIcSizingRequest, DesignVar, OscSizingRequest, PowerSizingRequest,
    RfDriveConvention, RfIip3SizingRequest, SizingResult, SpecTarget, VarScale,
};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, EkvMosValues, ElemValue,
    MosPolarity, NoiseConfig, NoisePlan, NonlinearDcPlan, NonlinearNetlist, ShootingLinearSolver,
    ShootingPssConfig, ShootingPssPlan, TransientMethod, TwoToneHbConfig, TwoToneHbPlan,
    TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::{Arena, FunKind, RegionKind};

struct SizingBenchRow {
    circuit: &'static str,
    mode: &'static str,
    target_ms: &'static str,
    med_wall_ms: f64,
    warm_start_ms: f64,
    opt_ms: f64,
    recertify_ms: f64,
    lbfgsb_iters: usize,
    oracle_evals: usize,
    all_specs_met: bool,
    certified_all: bool,
}

fn median_ms(samples: &mut [f64]) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn bench_closure(iters: usize, mut f: impl FnMut() -> SizingResult) -> (f64, SizingResult) {
    for _ in 0..2 {
        let _ = black_box(f());
    }
    let mut times = Vec::with_capacity(iters);
    let mut last = None;
    for _ in 0..iters {
        let t0 = Instant::now();
        let r = f();
        times.push(t0.elapsed().as_secs_f64() * 1e3);
        last = Some(black_box(r));
    }
    (median_ms(&mut times), last.unwrap())
}

fn parametric_ekv_card(polarity: MosPolarity, w: ElemValue, l: f64) -> EkvMosValues {
    let mut m = EkvMosValues::with_geometry(20.0e-6, l, 1.8e-4, 0.45);
    m.w = w;
    m.l = ElemValue::Numeric(l);
    m.polarity = polarity;
    m.lambda = ElemValue::Numeric(0.05);
    m.cox = ElemValue::Numeric(8.5e-3);
    m.cgso = ElemValue::Numeric(2.0e-10);
    m.cgdo = ElemValue::Numeric(2.0e-10);
    m.kf = ElemValue::Numeric(1.0e-24);
    m.af = ElemValue::Numeric(1.0);
    m
}

fn smooth_gate_expr(
    net: &mut NonlinearNetlist,
    time_sym: zym_core::SymbolId,
    period: f64,
    duty_sym: zym_core::SymbolId,
    v_off: f64,
    v_on: f64,
    sharpness: f64,
) -> zym_core::ExprId {
    let omega_e = net.real_expr((2.0 * PI) / period).unwrap();
    let pi_e = net.real_expr(PI).unwrap();
    let k_e = net.real_expr(sharpness).unwrap();
    let half_e = net.real_expr(0.5).unwrap();
    let span_e = net.real_expr(v_on - v_off).unwrap();
    let voff_e = net.real_expr(v_off).unwrap();

    let arena = net.arena();
    let t = arena.intern_sym(RegionKind::Base, time_sym);
    let d = arena.intern_sym(RegionKind::Base, duty_sym);
    let phase = arena.mul(RegionKind::Base, &[omega_e, t]);
    let c_phase = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[phase]);
    let half_d = arena.mul(RegionKind::Base, &[pi_e, d]);
    let c_thresh = arena.intern_fun(RegionKind::Base, FunKind::Cos, &[half_d]);
    let neg_ct = arena.neg(RegionKind::Base, c_thresh);
    let diff = arena.add(RegionKind::Base, &[c_phase, neg_ct]);
    let arg = arena.mul(RegionKind::Base, &[k_e, diff]);
    let th = arena.intern_fun(RegionKind::Base, FunKind::Tanh, &[arg]);
    let th_p1 = arena.add(RegionKind::Base, &[th, zym_core::ExprId::ONE]);
    let gate01 = arena.mul(RegionKind::Base, &[half_e, th_p1]);
    let scaled = arena.mul(RegionKind::Base, &[span_e, gate01]);
    arena.add(RegionKind::Base, &[voff_e, scaled])
}

fn push_pair(
    rows: &mut Vec<SizingBenchRow>,
    traces: &mut Vec<(&'static str, SizingResult)>,
    circuit: &'static str,
    target_ms: &'static str,
    warm_fn: impl FnMut() -> SizingResult,
    cold_fn: impl FnMut() -> SizingResult,
) {
    let (med_warm, warm_res) = bench_closure(15, warm_fn);
    let (med_cold, cold_res) = bench_closure(15, cold_fn);
    rows.push(SizingBenchRow {
        circuit,
        mode: "Warm (Sym inv + L-BFGS-B)",
        target_ms,
        med_wall_ms: med_warm,
        warm_start_ms: warm_res.warm_start_ms,
        opt_ms: warm_res.opt_ms,
        recertify_ms: warm_res.recertify_ms,
        lbfgsb_iters: warm_res.lbfgsb_iters,
        oracle_evals: warm_res.oracle_evals,
        all_specs_met: warm_res.all_specs_met,
        certified_all: !warm_res.final_reports.is_empty()
            && warm_res.final_reports.iter().all(|r| r.certified),
    });
    rows.push(SizingBenchRow {
        circuit,
        mode: "Cold (Box mid + L-BFGS-B)",
        target_ms,
        med_wall_ms: med_cold,
        warm_start_ms: cold_res.warm_start_ms,
        opt_ms: cold_res.opt_ms,
        recertify_ms: cold_res.recertify_ms,
        lbfgsb_iters: cold_res.lbfgsb_iters,
        oracle_evals: cold_res.oracle_evals,
        all_specs_met: cold_res.all_specs_met,
        certified_all: false,
    });
    traces.push((circuit, warm_res));
}

fn bench_miller_opamp(
    rows: &mut Vec<SizingBenchRow>,
    traces: &mut Vec<(&'static str, SizingResult)>,
) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias = net.node("vbias");
    let inp = net.node("inp");
    let inn = net.node("inn");
    let tail = net.node("tail");
    let d1 = net.node("d1");
    let out1 = net.node("out1");
    let out = net.node("out");

    let w_in_sym = net.param("W_in");
    let w_2_sym = net.param("W_2");
    let c_c_sym = net.param("C_c");
    let i_bias_sym = net.param("I_bias");

    net.add_vsrc(vdd, GND, 1.8);
    let in_src = net.add_vsrc(inp, GND, 0.90);
    net.add_vsrc(inn, GND, 0.90);
    net.add_isrc(vdd, vbias, ElemValue::Sym(i_bias_sym));

    let m_bias = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Numeric(20.0e-6), 1.0e-6);
    let d_bias = net
        .add_ekv_mos_values(vbias, vbias, GND, GND, &m_bias)
        .unwrap();
    net.set_mos_name(d_bias, "mbias");

    let m_tail = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Numeric(40.0e-6), 1.0e-6);
    let d_tail = net
        .add_ekv_mos_values(tail, vbias, GND, GND, &m_tail)
        .unwrap();
    net.set_mos_name(d_tail, "mtail");

    let m_in = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Sym(w_in_sym), 0.5e-6);
    let d_in1 = net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.set_mos_name(d_in1, "m1");
    let d_in2 = net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
    net.set_mos_name(d_in2, "m2");

    let m_load = parametric_ekv_card(MosPolarity::Pmos, ElemValue::Numeric(25.0e-6), 0.5e-6);
    let d_l1 = net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.set_mos_name(d_l1, "m3");
    let d_l2 = net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
    net.set_mos_name(d_l2, "m4");

    let m_s2 = parametric_ekv_card(MosPolarity::Pmos, ElemValue::Sym(w_2_sym), 0.5e-6);
    let d_s2 = net.add_ekv_mos_values(out, out1, vdd, vdd, &m_s2).unwrap();
    net.set_mos_name(d_s2, "m6");

    let w2_id = net.arena().intern_sym(RegionKind::Base, w_2_sym);
    let r_match = net.arena().rat(RegionKind::Base, 4, 5);
    let w7_expr = net.arena().mul(RegionKind::Base, &[r_match, w2_id]);
    let m_s2_load = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Expr(w7_expr), 1.0e-6);
    let d_s2l = net
        .add_ekv_mos_values(out, vbias, GND, GND, &m_s2_load)
        .unwrap();
    net.set_mos_name(d_s2l, "m7");

    net.add_capacitor(out1, out, ElemValue::Sym(c_c_sym));
    net.add_capacitor(out, GND, 4.0e-12);

    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let ac_adj = dc_plan
        .compile_dc_ac_adjoint_plan_with_excitation(&net, &[out], Some(in_src))
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(in_src);
    let noise_plan = NoisePlan::compile(&net, ncfg).unwrap();

    let design_vars = vec![
        DesignVar::new("W_in", 5.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("W_2", 20.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("C_c", 1.0e-12, 100.0e-12, VarScale::Log),
        DesignVar::new("I_bias", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::ge("dc_gain_db", 50.0, 0.25),
        SpecTarget::ge("f_ugf", 18.0e6, 2.0e5),
        SpecTarget::ge("pm_deg", 60.0, 0.5),
        SpecTarget::le("inoise_v_rt_hz", 30.0e-9, 1.0e-9),
    ];
    let base_p = [40.0e-6, 120.0e-6, 2.5e-12, 80.0e-6];
    let mut req_warm = AnalogIcSizingRequest::new(out, GND, in_src, design_vars, specs, &base_p);
    req_warm.f_noise = Some(1.0e6);
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;

    let out_arena = Arena::new(4);
    push_pair(
        rows,
        traces,
        "2-Stage EKV Miller Op-Amp",
        "< 30.0 ms",
        || {
            size_analog_ic_from_plans(
                &net,
                &dc_plan,
                &ac_adj,
                Some(&noise_plan),
                &req_warm,
                &out_arena,
            )
            .unwrap()
        },
        || {
            size_analog_ic_from_plans(
                &net,
                &dc_plan,
                &ac_adj,
                Some(&noise_plan),
                &req_cold,
                &out_arena,
            )
            .unwrap()
        },
    );
}

fn bench_boost_ccm(rows: &mut Vec<SizingBenchRow>, traces: &mut Vec<(&'static str, SizingResult)>) {
    let period = 5.0e-6;
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let vout = net.node("vout");
    let d_sym = net.param("D");
    let l_sym = net.param("L");
    let c_sym = net.param("C");

    net.add_vsrc(vin_n, GND, v_in);
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, d_sym, 0.0, 5.0, 10.0);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);
    let l_idx = net.add_inductor(vin_n, sw, ElemValue::Sym(l_sym));
    net.add_smooth_switch(
        sw,
        GND,
        ctrl,
        GND,
        ElemValue::Numeric(0.05),
        ElemValue::Numeric(5.0e5),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.6),
    )
    .unwrap();
    net.add_diode(
        sw,
        vout,
        ElemValue::Numeric(1e-5),
        ElemValue::Numeric(0.025),
    )
    .unwrap();
    net.add_capacitor(vout, GND, ElemValue::Sym(c_sym));
    net.add_resistor(vout, GND, 15.0);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(256)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();

    let design_vars = vec![
        DesignVar::new("D", 0.15, 0.75, VarScale::Logit),
        DesignVar::new("L", 10.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("C", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("v_out", 24.0, 0.25),
        SpecTarget::le("delta_il", 0.80, 0.04),
        SpecTarget::le("delta_vo", 0.08, 0.005),
    ];
    let mut req_warm = PowerSizingRequest::new(v_in, vout, 1.0 / period, design_vars, specs, &[]);
    req_warm.inductor_elem_idx = Some(l_idx);
    req_warm.duty_param_name = Some("D".into());
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;

    let out_arena = Arena::new(4);
    push_pair(
        rows,
        traces,
        "Boost Converter (CCM)",
        "< 40.0 ms",
        || size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).unwrap(),
        || size_power_converter_from_plan(&net, &plan, &req_cold, &out_arena).unwrap(),
    );
}

fn bench_sepic_ccm(rows: &mut Vec<SizingBenchRow>, traces: &mut Vec<(&'static str, SizingResult)>) {
    let period = 5.0e-6;
    let v_in = 12.0;

    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let d_an = net.node("d_an");
    let vout = net.node("vout");
    let d_sym = net.param("D");
    let l1_sym = net.param("L_1");
    let c_o_sym = net.param("C_o");

    net.add_vsrc(vin_n, GND, v_in);
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, d_sym, 0.0, 5.0, 7.5);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);
    let l1_idx = net.add_inductor(vin_n, sw, ElemValue::Sym(l1_sym));
    net.add_smooth_switch(
        sw,
        GND,
        ctrl,
        GND,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.8),
    )
    .unwrap();
    net.add_capacitor(sw, d_an, 15.0e-6);
    net.add_inductor(d_an, GND, ElemValue::Sym(l1_sym));
    net.add_diode(
        d_an,
        vout,
        ElemValue::Numeric(5e-3),
        ElemValue::Numeric(5e-3),
    )
    .unwrap();
    net.add_capacitor(vout, GND, ElemValue::Sym(c_o_sym));
    net.add_resistor(vout, GND, 12.0);

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(160)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(1)
        .with_linear_solver(ShootingLinearSolver::DirectMonodromy);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();

    let design_vars = vec![
        DesignVar::new("D", 0.20, 0.80, VarScale::Logit),
        DesignVar::new("L_1", 20.0e-6, 600.0e-6, VarScale::Log),
        DesignVar::new("C_o", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("v_out", 18.0, 0.25),
        SpecTarget::le("delta_il", 0.70, 0.04),
        SpecTarget::le("delta_vo", 0.06, 0.005),
    ];
    let mut req_warm = PowerSizingRequest::new(v_in, vout, 1.0 / period, design_vars, specs, &[]);
    req_warm.inductor_elem_idx = Some(l1_idx);
    req_warm.duty_param_name = Some("D".into());
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;

    let out_arena = Arena::new(4);
    push_pair(
        rows,
        traces,
        "4th-Order SEPIC (CCM)",
        "< 60.0 ms",
        || size_power_converter_from_plan(&net, &plan, &req_warm, &out_arena).unwrap(),
        || size_power_converter_from_plan(&net, &plan, &req_cold, &out_arena).unwrap(),
    );
}

fn bench_lc_vco(rows: &mut Vec<SizingBenchRow>, traces: &mut Vec<(&'static str, SizingResult)>) {
    let l_nom = 2.5e-9_f64;
    let c_nom = 4.0e-12_f64;
    let r_tank = 1.0e3_f64;

    let mut net = NonlinearNetlist::new();
    let vt = net.node("vt");
    let l_sym = net.param("L_tank");
    let c_sym = net.param("C_tank");
    let g_sym = net.param("g_neg");

    net.add_inductor(vt, GND, ElemValue::Sym(l_sym));
    net.add_capacitor(vt, GND, ElemValue::Sym(c_sym));
    net.add_resistor(vt, GND, r_tank);

    let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
    let g_id = net.arena().intern_sym(RegionKind::Base, g_sym);
    let alpha3 = net.real_expr(0.5e-3).unwrap();
    let neg_gv = net.arena().neg(
        RegionKind::Base,
        net.arena().mul(RegionKind::Base, &[g_id, v0]),
    );
    let v3 = net
        .arena()
        .pow(RegionKind::Base, v0, net.arena().int(RegionKind::Base, 3));
    let cub_t = net.arena().mul(RegionKind::Base, &[alpha3, v3]);
    let i_neg = net.arena().add(RegionKind::Base, &[neg_gv, cub_t]);
    net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);

    let f0_nom = 1.0 / (TAU * (l_nom * c_nom).sqrt());
    let g_nom = 1.8e-3_f64;
    let amp0 = ((4.0 / 3.0) * (g_nom - 1.0 / r_tank) / 0.5e-3).sqrt();
    let v_unk = net.net().node_unknown(vt).unwrap();
    let harmonics = 5usize;
    let k = 2 * harmonics + 1;

    let mut cfg = AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
    let mut x_init = vec![0.0; net.unknowns() * k];
    x_init[v_unk * k + 1] = amp0;
    let l_br = if v_unk == 0 { 1 } else { 0 };
    x_init[l_br * k + 2] = amp0 / (TAU * f0_nom * l_nom);
    cfg.auto.startup = AutoStartup::Guess {
        f0_hz: f0_nom,
        x_init,
    };
    let plan = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();

    let design_vars = vec![
        DesignVar::new("L_tank", 1.0e-9, 6.0e-9, VarScale::Log),
        DesignVar::new("C_tank", 1.0e-12, 12.0e-12, VarScale::Log),
        DesignVar::new("g_neg", 1.15e-3, 4.0e-3, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::eq("f_osc", 2.0e9, 2.0e6),
        SpecTarget::le("phase_noise_dbc", -122.0, 0.25),
    ];
    let mut req_warm = OscSizingRequest::new(vt, GND, 2.0e9, 1.0e5, design_vars, specs, &[]);
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;

    let out_arena = Arena::new(4);
    push_pair(
        rows,
        traces,
        "LC VCO (2.0 GHz, PN)",
        "< 50.0 ms",
        || size_osc_leeson_from_plan(&net, &plan, &req_warm, &out_arena).unwrap(),
        || size_osc_leeson_from_plan(&net, &plan, &req_cold, &out_arena).unwrap(),
    );
}

fn bench_degenerated_lna(
    rows: &mut Vec<SizingBenchRow>,
    traces: &mut Vec<(&'static str, SizingResult)>,
) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let gate = net.node("gate");
    let src_n = net.node("src_n");
    let out = net.node("out");
    let r_load = 500.0;
    let r_s = 50.0;

    let rs_deg_sym = net.param("R_deg");
    let vg_dc_sym = net.param("V_bias");
    let w_sym = net.param("W_lna");

    net.add_vsrc(vdd, GND, 1.8);
    let rf_src = net.add_vsrc(vin, GND, ElemValue::Sym(vg_dc_sym));
    net.add_resistor(vin, gate, r_s);
    net.add_resistor(vdd, out, r_load);
    net.add_resistor(src_n, GND, ElemValue::Sym(rs_deg_sym));

    let mut m1 = EkvMosValues::with_geometry(40.0e-6, 0.5e-6, 2.0e-4, 0.45);
    m1.w = ElemValue::Sym(w_sym);
    m1.polarity = MosPolarity::Nmos;
    m1.lambda = ElemValue::Numeric(0.02);
    net.add_ekv_mos_values(out, gate, src_n, src_n, &m1)
        .unwrap();

    let v_tone = 5.0e-3_f64;
    let drive = RfDriveConvention::SeriesMatched { r_s };
    let pin_dbm = drive.peak_v_to_dbm(v_tone);
    let out_probe_idx = net.net().node_unknown(out).unwrap();
    let mut cfg = TwoToneHbConfig::new(100.0e6, 101.0e6, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, v_tone),
            TwoToneSource::cos(rf_src, 0, 1, v_tone),
        ]);
    cfg.abs_tol_v = 1e-13;
    cfg.rel_tol_v = 1e-13;
    let hb2_plan = TwoToneHbPlan::compile(&net, &cfg).unwrap();
    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();

    let design_vars = vec![
        DesignVar::new("R_deg", 50.0, 180.0, VarScale::Log),
        DesignVar::new("V_bias", 0.75, 1.05, VarScale::Linear),
        DesignVar::new("W_lna", 25.0e-6, 80.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::ge("gain_db", 3.0, 0.25),
        SpecTarget::ge("iip3_dbm", 10.0, 0.25),
    ];
    let mut req_warm = RfIip3SizingRequest::new(
        out,
        rf_src,
        out_probe_idx,
        r_load,
        pin_dbm,
        design_vars,
        specs,
        &[],
    );
    req_warm.drive = drive;
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;

    let out_arena = Arena::new(4);
    push_pair(
        rows,
        traces,
        "Degenerated EKV LNA (IIP3)",
        "< 50.0 ms",
        || size_rf_iip3_from_plan(&net, &hb2_plan, Some(&dc_plan), &req_warm, &out_arena).unwrap(),
        || size_rf_iip3_from_plan(&net, &hb2_plan, Some(&dc_plan), &req_cold, &out_arena).unwrap(),
    );
}

fn main() {
    let mut rows = Vec::new();
    let mut traces = Vec::new();
    bench_miller_opamp(&mut rows, &mut traces);
    bench_boost_ccm(&mut rows, &mut traces);
    bench_sepic_ccm(&mut rows, &mut traces);
    bench_lc_vco(&mut rows, &mut traces);
    bench_degenerated_lna(&mut rows, &mut traces);

    println!("=== Batch A2b: Symbolic-to-Sizing Reverse Synthesis & L-BFGS-B (median 15 runs, release) ===");
    println!(
        "{:<26} | {:<26} | {:>9} | {:>7} | {:>7} | {:>7} | {:>5} | {:>5} | {:>5} | {:>4} | {:>9}",
        "Circuit",
        "Mode",
        "Wall (ms)",
        "Warm ms",
        "Opt ms",
        "Rec ms",
        "Iters",
        "Evals",
        "Specs",
        "Cert",
        "Gate"
    );
    println!("{}", "-".repeat(134));
    for r in &rows {
        println!(
            "{:<26} | {:<26} | {:>9.3} | {:>7.3} | {:>7.3} | {:>7.3} | {:>5} | {:>5} | {:>5} | {:>4} | {:>9}",
            r.circuit,
            r.mode,
            r.med_wall_ms,
            r.warm_start_ms,
            r.opt_ms,
            r.recertify_ms,
            r.lbfgsb_iters,
            r.oracle_evals,
            r.all_specs_met,
            r.certified_all,
            r.target_ms
        );
    }
    println!();

    println!("=== Stage-1 Symbolic Inversion Trace & Final Optimum ===");
    for (circuit, res) in &traces {
        println!("--- {circuit} ---");
        println!("  init_params: {:?}", res.init_params);
        println!("  opt_params:  {:?}", res.opt_params);
        for st in &res.symbolic_trace {
            println!(
                "  [trace] metric={} | eq=${}$ | solved {} = ${}$ -> {:.6e} (clamped={})",
                st.metric,
                st.formula_latex,
                st.solved_var,
                st.solved_expr_latex,
                st.value,
                st.clamped
            );
        }
        for m in &res.metrics {
            println!(
                "  [metric] {} ({:?} {:.6e}): init={:.6e} -> final={:.6e} (met={})",
                m.metric, m.sense, m.target, m.init_value, m.final_value, m.satisfied
            );
        }
        for (i, rep) in res.final_reports.iter().enumerate() {
            println!(
                "  [recert {i}] regime={} | cert={} | rel={:.2e} | err_db={:?} | latex=${}$",
                rep.active_regime.tag(),
                rep.certified,
                rep.rel_error,
                rep.err_db,
                rep.latex
            );
        }
    }
}
