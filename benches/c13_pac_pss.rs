//! Batch C13 throughput & overhead benchmarks:
//! 1. 120-FET multi-flavor EKV HB charge-half templating compile closure;
//! 2. RF Mixer HB-PAC sweep (64 freqs, H=7 & H=15) forward vs coupled HB->PAC VJP;
//! 3. LC VCO & 5-stage CMOS EKV Ring Oscillator Autonomous PSS (cold/warm & 64-pt sweep).
//!
//! Run with `cargo +1.100.1 bench --bench c13_pac_pss`.

use std::hint::black_box;
use std::time::Instant;

use zym_circuit::{
    AutoStartup, AutonomousHbConfig, AutonomousHbPlan, AutonomousPnoiseConfig,
    AutonomousPnoisePlan, EkvMosValues, ElemValue, HarmonicBalancePlan, HbConfig, HbLinearSolver,
    HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, MosPolarity, NonlinearNetlist, GND,
};
use zym_core::{ExprId, RegionKind};

fn bench_120_fet_hb_compile() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_sine(vin, GND, 0.9, 0.1, 1.0e9, 0.0, 0.0, 0.0);

    let mut prev = vin;
    for stage in 0..60 {
        let out = net.node(&format!("n_{stage}"));
        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = (4.0e-6 + 0.1e-6 * (stage % 3) as f64).into();
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = (0.45 + 0.02 * (stage % 2) as f64).into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 2.0e-15.into();
        nmos.cbs = 2.0e-15.into();

        let mut pmos = nmos.clone();
        pmos.polarity = MosPolarity::Pmos;
        pmos.w = (8.0e-6 + 0.2e-6 * (stage % 3) as f64).into();
        pmos.kp = 1.2e-4.into();

        net.add_ekv_mos_values(out, prev, GND, GND, &nmos).unwrap();
        net.add_ekv_mos_values(out, prev, vdd, vdd, &pmos).unwrap();
        net.add_capacitor(out, GND, 10.0e-15);
        prev = out;
    }

    let cfg = HbConfig::new(1.0e9, 3).with_linear_solver(HbLinearSolver::Gmres);
    let mut best = f64::INFINITY;
    let mut templated = false;
    let mut ssa_pair = (0usize, 0usize);
    for _ in 0..5 {
        let t0 = Instant::now();
        let hb = HarmonicBalancePlan::compile(&net, &cfg).unwrap();
        templated = hb.has_templated_charge();
        ssa_pair = hb.forward_program_ssa();
        best = best.min(t0.elapsed().as_secs_f64() * 1e3);
    }
    println!(
        "[C13.1] 120-FET 6-flavor EKV HB compile (H=3, templated_charge={templated}, dev_ssa={}, chg_ssa={}): {best:.2} ms",
        ssa_pair.0, ssa_pair.1
    );
}

fn sym(net: &mut NonlinearNetlist, name: &str) -> ExprId {
    let s = net.param(name);
    net.arena().intern_sym(RegionKind::Base, s)
}

fn bench_hb_pac(harmonics: usize) {
    let f_lo = 10.0e6;
    let mut net = NonlinearNetlist::new();
    let r_s = net.param("r_s");
    let c_if = net.param("c_if");
    let l_rf = net.param("l_rf");
    let is_e = sym(&mut net, "is");
    let cjo_e = sym(&mut net, "cjo");
    let w_e = sym(&mut net, "w");
    let v_lo_e = sym(&mut net, "v_lo");
    let v_bias_s = net.param("v_bias");

    let n_lo = net.node("n_lo");
    let n_bias = net.node("n_bias");
    let n_gate = net.node("n_gate");
    let n_rf = net.node("n_rf");
    let n_rf_l = net.node("n_rf_l");
    let n_drain = net.node("n_drain");
    let n_if = net.node("n_if");

    net.add_vsrc(n_bias, GND, ElemValue::Sym(v_bias_s));
    net.add_vsrc_sine_expr(n_lo, n_bias, ExprId::ZERO, v_lo_e, f_lo);
    net.add_resistor(n_lo, n_gate, 50.0);

    let rf_src = net.add_vsrc(n_rf, GND, 0.35);
    net.add_resistor(n_rf, n_rf_l, 50.0);
    net.add_inductor(n_rf_l, n_drain, ElemValue::Sym(l_rf));
    net.add_capacitor(n_drain, GND, 5.0e-12);

    let mut ekv = EkvMosValues::new();
    ekv.w = ElemValue::Expr(w_e);
    ekv.l = 0.5e-6.into();
    ekv.kp = 2.0e-4.into();
    ekv.vto = 0.45.into();
    ekv.cox = 8.5e-3.into();
    ekv.cbd = 2.0e-15.into();
    ekv.cbs = 2.0e-15.into();
    net.add_ekv_mos_values(n_drain, n_gate, GND, GND, &ekv)
        .unwrap();

    net.add_diode_with_cap(
        n_drain,
        n_if,
        is_e,
        net.arena().rat(RegionKind::Base, 25852, 1_000_000),
        cjo_e,
        net.arena().rat(RegionKind::Base, 7, 10),
        net.arena().rat(RegionKind::Base, 35, 100),
        net.arena().rat(RegionKind::Base, 1, 2),
        net.arena().rat(RegionKind::Base, 1, 10_000_000_000),
    )
    .unwrap();
    net.add_resistor(n_if, GND, ElemValue::Sym(r_s));
    net.add_capacitor(n_if, GND, ElemValue::Sym(c_if));

    let out_unk = net.net().node_unknown(n_if).unwrap();
    let cfg = HbPacConfig::new(f_lo, harmonics, vec![out_unk]).with_input_source(rf_src);
    let plan = HbPacPlan::compile(&net, &cfg).unwrap();
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "r_s" => 5.0e3,
            "c_if" => 10.0e-12,
            "l_rf" => 1.0e-6,
            "is" => 1.0e-13,
            "cjo" => 0.8e-12,
            "w" => 12.0e-6,
            "v_lo" => 0.35,
            "v_bias" => 0.75,
            _ => unreachable!(),
        })
        .collect();

    let n_freqs = 64usize;
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|i| f_lo + 0.5e6 + (i as f64) * 0.1e6)
        .collect();
    let k = plan.spectrum_len();
    let mut re = vec![0.0; n_freqs * k];
    let mut im = vec![0.0; n_freqs * k];
    let cot_re = vec![1.0; n_freqs * k];
    let cot_im = vec![0.5; n_freqs * k];
    let mut grads = vec![0.0; base.len()];

    // Warmup
    plan.solve_pac_into(&base, &freqs, &mut re, &mut im)
        .unwrap();
    plan.solve_pac_vjp_into(
        &base, &freqs, &cot_re, &cot_im, &mut re, &mut im, &mut grads,
    )
    .unwrap();

    let reps = 50usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        plan.solve_pac_into(&base, &freqs, &mut re, &mut im)
            .unwrap();
        black_box(&re);
    }
    let fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

    let t1 = Instant::now();
    for _ in 0..reps {
        plan.solve_pac_vjp_into(
            &base, &freqs, &cot_re, &cot_im, &mut re, &mut im, &mut grads,
        )
        .unwrap();
        black_box(&grads);
    }
    let vjp_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let overhead = (vjp_ms - fwd_ms).max(0.0);
    // 5-pt central FD across 8 params = 32 forward solves
    let fd5_ms = 32.0 * fwd_ms;
    println!(
        "[C13.2] RF Mixer HB-PAC (H={harmonics}, 64 freqs, 8 params): fwd={fwd_ms:.3} ms, coupled_vjp={vjp_ms:.3} ms (ratio={:.2}x, overhead={overhead:.3} ms, 5pt-FD est={fd5_ms:.1} ms, speedup={:.1}x)",
        vjp_ms / fwd_ms,
        fd5_ms / vjp_ms
    );
}

fn bench_autonomous_vco_and_ring() {
    // 1. LC VCO with reverse-biased varactor + 64-pt tuning sweep
    let mut net = NonlinearNetlist::new();
    let n_vdd = net.node("vdd");
    let n_tune = net.node("v_tune");
    let n_vp = net.node("vp");
    let n_vn = net.node("vn");
    let l_sym = net.param("l_val");
    let cjo_sym = net.param("cjo");
    let w_sym = net.param("w_val");
    let vtune_sym = net.param("v_tune");

    net.add_vsrc(n_vdd, GND, 1.2);
    net.add_vsrc(n_tune, GND, ElemValue::Sym(vtune_sym));
    net.add_inductor(n_vdd, n_vp, ElemValue::Sym(l_sym));
    net.add_inductor(n_vdd, n_vn, ElemValue::Sym(l_sym));
    net.add_resistor(n_vdd, n_vp, 1.5e3);
    net.add_resistor(n_vdd, n_vn, 1.5e3);
    net.add_capacitor(n_vp, GND, 1.2e-12);
    net.add_capacitor(n_vn, GND, 1.2e-12);
    net.add_junction_cap(n_tune, n_vp, ElemValue::Sym(cjo_sym), 0.7, 0.5, 0.5)
        .unwrap();
    net.add_junction_cap(n_tune, n_vn, ElemValue::Sym(cjo_sym), 0.7, 0.5, 0.5)
        .unwrap();

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = ElemValue::Sym(w_sym);
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 2.0e-15.into();
    nmos.cbs = 2.0e-15.into();
    net.add_ekv_mos_values(n_vp, n_vn, GND, GND, &nmos).unwrap();
    net.add_ekv_mos_values(n_vn, n_vp, GND, GND, &nmos).unwrap();

    let u_vp = net.net().node_unknown(n_vp).unwrap() as u32;
    let mut cfg = AutonomousHbConfig::new(1.0e9, 7).with_phase_unknown(u_vp);
    cfg.startup = AutoStartup::TransientFft {
        t_stop: Some(40.0e-9),
        n_steps: 4096,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };
    let cold_plan = AutonomousHbPlan::compile(&net, &cfg).unwrap();
    let base: Vec<f64> = cold_plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "l_val" => 10.0e-9,
            "cjo" => 1.5e-12,
            "w_val" => 35.0e-6,
            "v_tune" => 0.6,
            _ => unreachable!(),
        })
        .collect();

    let seed = cold_plan.solve_single(&base).unwrap();
    let t_cold0 = Instant::now();
    for _ in 0..5 {
        black_box(cold_plan.solve_single(&base).unwrap());
    }
    let cold_ms = t_cold0.elapsed().as_secs_f64() * 1e3 / 5.0;

    let mut warm_cfg = cfg.clone();
    warm_cfg.startup = AutoStartup::Guess {
        f0_hz: seed.f_osc_hz * 1.02,
        x_init: seed.spectrum.clone(),
    };
    let warm_plan = AutonomousHbPlan::compile(&net, &warm_cfg).unwrap();
    let mut spec = vec![0.0; warm_plan.total_unknowns()];
    let mut grad = vec![0.0; base.len()];
    warm_plan
        .solve_freq_grad_into(&base, &mut spec, &mut grad)
        .unwrap();

    let reps = 200usize;
    let t_w0 = Instant::now();
    for rep in 0..reps {
        let mut p = base.clone();
        p[0] = base[0] * (1.0 + 0.001 * ((rep % 2) as f64 + 1.0));
        black_box(warm_plan.solve_into(&p, &mut spec).unwrap());
    }
    let warm_ms = t_w0.elapsed().as_secs_f64() * 1e3 / reps as f64;

    let t_g0 = Instant::now();
    for rep in 0..reps {
        let mut p = base.clone();
        p[0] = base[0] * (1.0 + 0.001 * ((rep % 2) as f64 + 1.0));
        black_box(
            warm_plan
                .solve_freq_grad_into(&p, &mut spec, &mut grad)
                .unwrap(),
        );
    }
    let warm_fg_ms = t_g0.elapsed().as_secs_f64() * 1e3 / reps as f64;

    // 1 single transpose solve reusing cached LU (same params)
    let p_fixed = base.clone();
    warm_plan.solve_into(&p_fixed, &mut spec).unwrap();
    let t_c0 = Instant::now();
    for _ in 0..reps {
        black_box(
            warm_plan
                .solve_freq_grad_into(&p_fixed, &mut spec, &mut grad)
                .unwrap(),
        );
    }
    let cached_grad_ms = t_c0.elapsed().as_secs_f64() * 1e3 / reps as f64;

    // 64-pt varactor tuning sweep (f_osc + K_VCO)
    let vt_idx = cold_plan
        .param_names()
        .iter()
        .position(|s| s == "v_tune")
        .unwrap();
    let n_pts = 64usize;
    let mut corners = Vec::with_capacity(n_pts * base.len());
    for i in 0..n_pts {
        let mut row = base.clone();
        row[vt_idx] = 0.05 + 0.90 * (i as f64) / ((n_pts - 1) as f64);
        corners.extend_from_slice(&row);
    }
    let mut f_sweep = vec![0.0; n_pts];
    let mut g_sweep = vec![0.0; n_pts * base.len()];
    cold_plan
        .solve_sweep_freq_grad_into(&corners, n_pts, &mut f_sweep, &mut g_sweep)
        .unwrap();
    let t_sw = Instant::now();
    let sw_reps = 10usize;
    for _ in 0..sw_reps {
        black_box(
            warm_plan
                .solve_sweep_freq_grad_into(&corners, n_pts, &mut f_sweep, &mut g_sweep)
                .unwrap(),
        );
    }
    let sweep_ms = t_sw.elapsed().as_secs_f64() * 1e3 / sw_reps as f64;
    println!(
        "[C13.3] LC VCO Autonomous PSS (H=7): TransientFft cold={cold_ms:.2} ms, warm={warm_ms:.3} ms, warm+freq_grad={warm_fg_ms:.3} ms (cachedLU grad_only={cached_grad_ms:.3} ms), 64-pt (f_osc+K_VCO) sweep={sweep_ms:.2} ms"
    );

    // 2. 5-stage CMOS EKV Ring Oscillator
    let mut rnet = NonlinearNetlist::new();
    let vdd = rnet.node("vdd");
    rnet.add_vsrc(vdd, GND, 1.8);
    let nodes: Vec<_> = (0..5).map(|i| rnet.node(&format!("r{i}"))).collect();
    let mut rn = EkvMosValues::new();
    rn.polarity = MosPolarity::Nmos;
    rn.w = 6.0e-6.into();
    rn.l = 0.35e-6.into();
    rn.kp = 2.2e-4.into();
    rn.vto = 0.42.into();
    rn.cox = 8.5e-3.into();
    let mut rp = rn.clone();
    rp.polarity = MosPolarity::Pmos;
    rp.kp = 1.6e-4.into();
    for i in 0..5 {
        let inp = nodes[i];
        let out = nodes[(i + 1) % 5];
        rnet.add_ekv_mos_values(out, inp, GND, GND, &rn).unwrap();
        rnet.add_ekv_mos_values(out, inp, vdd, vdd, &rp).unwrap();
        rnet.add_capacitor(out, GND, 40.0e-15);
    }
    let ref_u = rnet.net().node_unknown(nodes[0]).unwrap() as u32;
    let mut rcfg = AutonomousHbConfig::new(250.0e6, 9).with_phase_unknown(ref_u);
    rcfg.startup = AutoStartup::TransientFft {
        t_stop: Some(25.0 / 250.0e6),
        n_steps: 4096,
        kick_node: Some(ref_u),
        kick_v: 50.0e-3,
    };
    let r_cold = AutonomousHbPlan::compile(&rnet, &rcfg).unwrap();
    let r_seed = r_cold.solve_single(&[]).unwrap();
    let tr_cold0 = Instant::now();
    for _ in 0..3 {
        black_box(r_cold.solve_single(&[]).unwrap());
    }
    let r_cold_ms = tr_cold0.elapsed().as_secs_f64() * 1e3 / 3.0;

    let mut r_warm_cfg = rcfg.clone();
    r_warm_cfg.startup = AutoStartup::Guess {
        f0_hz: r_seed.f_osc_hz * 1.01,
        x_init: r_seed.spectrum.clone(),
    };
    let r_warm = AutonomousHbPlan::compile(&rnet, &r_warm_cfg).unwrap();
    let mut r_spec = vec![0.0; r_warm.total_unknowns()];
    r_warm.solve_into(&[], &mut r_spec).unwrap();
    let tr_w0 = Instant::now();
    for _ in 0..20 {
        black_box(r_warm.solve_into(&[], &mut r_spec).unwrap());
    }
    let r_warm_ms = tr_w0.elapsed().as_secs_f64() * 1e3 / 20.0;
    println!(
        "[C13.4] 5-Stage CMOS EKV Ring Osc (H=9, f_osc={:.2} MHz): TransientFft cold={r_cold_ms:.2} ms, warm={r_warm_ms:.3} ms",
        r_seed.f_osc_hz * 1e-6
    );
}

fn bench_hb_pnoise(harmonics: usize) {
    let mut net = NonlinearNetlist::new();
    let f_lo = 10.0e6;
    let n_lo = net.node("n_lo");
    let n_bias = net.node("n_bias");
    let n_gate = net.node("n_gate");
    let n_rf = net.node("n_rf");
    let n_rf_l = net.node("n_rf_l");
    let n_drain = net.node("n_drain");
    let n_if = net.node("n_if");

    let r_s = net.param("r_s");
    let c_if = net.param("c_if");
    let l_rf = net.param("l_rf");
    let w_s = net.param("w");
    let w_e = net.arena().intern_sym(RegionKind::Base, w_s);
    let v_lo_s = net.param("v_lo");
    let v_lo_e = net.arena().intern_sym(RegionKind::Base, v_lo_s);
    let v_bias_s = net.param("v_bias");
    let kf_s = net.param("kf");
    let kf_e = net.arena().intern_sym(RegionKind::Base, kf_s);
    let ntnoi_s = net.param("ntnoi");
    let ntnoi_e = net.arena().intern_sym(RegionKind::Base, ntnoi_s);

    net.add_vsrc(n_bias, GND, ElemValue::Sym(v_bias_s));
    net.add_vsrc_sine_expr(n_lo, n_bias, ExprId::ZERO, v_lo_e, f_lo);
    net.add_resistor(n_lo, n_gate, 50.0);

    let rf_src = net.add_vsrc(n_rf, GND, 0.35);
    net.add_resistor(n_rf, n_rf_l, 50.0);
    net.add_inductor(n_rf_l, n_drain, ElemValue::Sym(l_rf));
    net.add_capacitor(n_drain, GND, 5.0e-12);

    let mut ekv = EkvMosValues::new();
    ekv.polarity = MosPolarity::Nmos;
    ekv.w = ElemValue::Expr(w_e);
    ekv.l = 0.5e-6.into();
    ekv.kp = 2.0e-4.into();
    ekv.vto = 0.45.into();
    ekv.cox = 8.5e-3.into();
    ekv.cbd = 4.0e-15.into();
    ekv.cbs = 4.0e-15.into();
    ekv.kf = ElemValue::Expr(kf_e);
    ekv.af = 1.0.into();
    ekv.ef = 1.2;
    ekv.ntnoi = ElemValue::Expr(ntnoi_e);
    net.add_ekv_mos_values(n_drain, n_gate, GND, GND, &ekv)
        .unwrap();

    net.add_diode_with_cap(
        n_drain,
        n_if,
        net.arena().rat(RegionKind::Base, 1, 10_000_000_000),
        net.arena().rat(RegionKind::Base, 25852, 1_000_000),
        net.arena().rat(RegionKind::Base, 4, 10_000_000_000_000),
        net.arena().rat(RegionKind::Base, 7, 10),
        net.arena().rat(RegionKind::Base, 1, 2),
        net.arena().rat(RegionKind::Base, 1, 2),
        net.arena().rat(RegionKind::Base, 1, 10_000_000_000),
    )
    .unwrap();
    net.add_resistor(n_if, GND, ElemValue::Sym(r_s));
    net.add_capacitor(n_if, GND, ElemValue::Sym(c_if));

    let cfg = HbPnoiseConfig::new(f_lo, harmonics, n_if, GND)
        .with_input_port(rf_src, -1, 50.0)
        .with_image_sideband(1);
    let plan = HbPnoisePlan::compile(&net, &cfg).unwrap();
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "r_s" => 500.0,
            "c_if" => 20.0e-12,
            "l_rf" => 2.0e-6,
            "w" => 25.0e-6,
            "v_lo" => 0.30,
            "v_bias" => 0.60,
            "kf" => 2.0e-23,
            "ntnoi" => 1.5,
            _ => unreachable!("unexpected {s}"),
        })
        .collect();

    let n_freqs = 64usize;
    let freqs: Vec<f64> = (0..n_freqs)
        .map(|i| 1.0e5 * (3.0e6f64 / 1.0e5).powf(i as f64 / (n_freqs - 1) as f64))
        .collect();
    let mut out_psd = vec![0.0; n_freqs];
    let mut out_ssb = vec![0.0; n_freqs];
    let mut out_dsb = vec![0.0; n_freqs];
    let mut grads = vec![0.0; base.len()];
    let psd_cot = vec![1.0; n_freqs];
    let ssb_cot = vec![0.5; n_freqs];

    // Warmup
    plan.solve_pnoise_into(
        &base,
        &freqs,
        &mut out_psd,
        &mut out_ssb,
        &mut out_dsb,
        &mut [],
        &mut [],
        None,
    )
    .unwrap();
    plan.solve_pnoise_vjp_into(
        &base,
        &freqs,
        &psd_cot,
        0.5,
        Some(&ssb_cot),
        None,
        &mut out_psd,
        &mut out_ssb,
        &mut out_dsb,
        &mut grads,
    )
    .unwrap();

    let reps = 20usize;
    let t0 = Instant::now();
    for _ in 0..reps {
        black_box(
            plan.solve_pnoise_into(
                &base,
                &freqs,
                &mut out_psd,
                &mut out_ssb,
                &mut out_dsb,
                &mut [],
                &mut [],
                None,
            )
            .unwrap(),
        );
    }
    let fwd_ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;

    let t1 = Instant::now();
    for _ in 0..reps {
        black_box(
            plan.solve_pnoise_vjp_into(
                &base,
                &freqs,
                &psd_cot,
                0.5,
                Some(&ssb_cot),
                None,
                &mut out_psd,
                &mut out_ssb,
                &mut out_dsb,
                &mut grads,
            )
            .unwrap(),
        );
    }
    let vjp_ms = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
    let fd5_ms = 32.0 * fwd_ms;
    println!(
        "[C13+.1] RF Mixer HB-PNOISE (H={harmonics}, 64 freqs, 8 params): fwd={fwd_ms:.3} ms, coupled_vjp={vjp_ms:.3} ms (ratio={:.2}x, 5pt-FD est={fd5_ms:.1} ms, speedup={:.1}x)",
        vjp_ms / fwd_ms,
        fd5_ms / vjp_ms
    );
}

fn bench_autonomous_pnoise_vco_and_ring() {
    let n_off = 32usize;
    let offsets: Vec<f64> = (0..n_off)
        .map(|i| 1.0e3 * (1.0e8f64 / 1.0e3).powf(i as f64 / (n_off - 1) as f64))
        .collect();
    let pn_cot = vec![0.0; n_off];
    let dbc_cot = vec![1.0 / n_off as f64; n_off];
    let fom_cot = vec![0.5 / n_off as f64; n_off];

    // 1. Cross-coupled EKV LC VCO (H=7, 8 params, 32 offsets, 64-pt sweep)
    {
        let mut net = NonlinearNetlist::new();
        let vdd = net.node("vdd");
        let vtune = net.node("vtune");
        let vp = net.node("vp");
        let vn = net.node("vn");

        let l_sym = net.param("l_val");
        let rt_sym = net.param("r_tank");
        let cjo_sym = net.param("cjo");
        let cjo_e = net.arena().intern_sym(RegionKind::Base, cjo_sym);
        let w_sym = net.param("w_mos");
        let w_e = net.arena().intern_sym(RegionKind::Base, w_sym);
        let vdd_sym = net.param("vdd_val");
        let vt_sym = net.param("vtune_val");
        let kf_sym = net.param("kf");
        let kf_e = net.arena().intern_sym(RegionKind::Base, kf_sym);
        let nt_sym = net.param("ntnoi");
        let nt_e = net.arena().intern_sym(RegionKind::Base, nt_sym);

        let vdd_src = net.add_vsrc(vdd, GND, ElemValue::Sym(vdd_sym));
        net.add_vsrc(vtune, GND, ElemValue::Sym(vt_sym));
        net.add_inductor(vdd, vp, ElemValue::Sym(l_sym));
        net.add_inductor(vdd, vn, ElemValue::Sym(l_sym));
        net.add_resistor(vdd, vp, ElemValue::Sym(rt_sym));
        net.add_resistor(vdd, vn, ElemValue::Sym(rt_sym));
        net.add_capacitor(vp, GND, 1.5e-12);
        net.add_capacitor(vn, GND, 1.5e-12);
        let is_d = net.arena().rat(RegionKind::Base, 1, 1_000_000_000_000_000);
        let nvt_d = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
        let vj_d = net.arena().rat(RegionKind::Base, 7, 10);
        let mj_d = net.arena().rat(RegionKind::Base, 1, 2);
        let fc_d = net.arena().rat(RegionKind::Base, 1, 2);
        let tt_d = net.arena().rat(RegionKind::Base, 1, 100_000_000_000);
        net.add_diode_with_cap(vtune, vp, is_d, nvt_d, cjo_e, vj_d, mj_d, fc_d, tt_d)
            .unwrap();
        net.add_diode_with_cap(vtune, vn, is_d, nvt_d, cjo_e, vj_d, mj_d, fc_d, tt_d)
            .unwrap();

        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = ElemValue::Expr(w_e);
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = 0.45.into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 4.0e-15.into();
        nmos.cbs = 4.0e-15.into();
        nmos.kf = ElemValue::Expr(kf_e);
        nmos.af = 1.0.into();
        nmos.ef = 1.15;
        nmos.ntnoi = ElemValue::Expr(nt_e);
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
        let cold = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
        let base: Vec<f64> = cold
            .param_names()
            .iter()
            .map(|s| match s.as_str() {
                "l_val" => 8.0e-9,
                "r_tank" => 1.2e3,
                "cjo" => 2.0e-12,
                "w_mos" => 35.0e-6,
                "vdd_val" => 1.2,
                "vtune_val" => 0.6,
                "kf" => 1.0e-23,
                "ntnoi" => 1.5,
                _ => unreachable!(),
            })
            .collect();
        let seed = cold.solve_single(&base, &offsets).unwrap();

        let mut warm_cfg = cfg;
        warm_cfg.auto.startup = AutoStartup::Guess {
            f0_hz: seed.summary.hb.f_osc_hz * 1.01,
            x_init: seed.spectrum.clone(),
        };
        let warm = AutonomousPnoisePlan::compile(&net, &warm_cfg).unwrap();
        let mut spec = vec![0.0; warm.total_unknowns()];
        let mut pn_lin = vec![0.0; n_off];
        let mut dbc = vec![0.0; n_off];
        let mut w_dbc = vec![0.0; n_off];
        let mut fl_dbc = vec![0.0; n_off];
        let mut fom = vec![0.0; n_off];
        let mut grads = vec![0.0; base.len()];

        // Warmup
        warm.solve_into(
            &base,
            &offsets,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut w_dbc,
            &mut fl_dbc,
            &mut fom,
            None,
        )
        .unwrap();
        warm.solve_pnoise_vjp_into(
            &base,
            &offsets,
            &pn_cot,
            Some(&dbc_cot),
            Some(&fom_cot),
            1.0e-9,
            None,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut fom,
            &mut grads,
        )
        .unwrap();

        let reps = 80usize;
        let t_f0 = Instant::now();
        for r in 0..reps {
            let mut p = base.clone();
            p[0] = base[0] * (1.0 + 0.001 * ((r % 2) as f64 + 1.0));
            black_box(
                warm.solve_into(
                    &p,
                    &offsets,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut w_dbc,
                    &mut fl_dbc,
                    &mut fom,
                    None,
                )
                .unwrap(),
            );
        }
        let warm_fwd_ms = t_f0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        let t_v0 = Instant::now();
        for r in 0..reps {
            let mut p = base.clone();
            p[0] = base[0] * (1.0 + 0.001 * ((r % 2) as f64 + 1.0));
            black_box(
                warm.solve_pnoise_vjp_into(
                    &p,
                    &offsets,
                    &pn_cot,
                    Some(&dbc_cot),
                    Some(&fom_cot),
                    1.0e-9,
                    None,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut fom,
                    &mut grads,
                )
                .unwrap(),
            );
        }
        let warm_vjp_ms = t_v0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        // Cached-LU VJP only (same params)
        warm.solve_into(
            &base,
            &offsets,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut w_dbc,
            &mut fl_dbc,
            &mut fom,
            None,
        )
        .unwrap();
        let t_c0 = Instant::now();
        for _ in 0..reps {
            black_box(
                warm.solve_pnoise_vjp_into(
                    &base,
                    &offsets,
                    &pn_cot,
                    Some(&dbc_cot),
                    Some(&fom_cot),
                    1.0e-9,
                    None,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut fom,
                    &mut grads,
                )
                .unwrap(),
            );
        }
        let cached_vjp_ms = t_c0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        // 64-pt V_tune phase-noise sweep
        let n_pts = 64usize;
        let vt_idx = warm
            .param_names()
            .iter()
            .position(|s| s == "vtune_val")
            .unwrap();
        let mut corners = Vec::with_capacity(n_pts * base.len());
        for i in 0..n_pts {
            let mut row = base.clone();
            row[vt_idx] = 0.1 + 0.8 * (i as f64) / ((n_pts - 1) as f64);
            corners.extend_from_slice(&row);
        }
        let mut f_sw = vec![0.0; n_pts];
        let mut dbc_sw = vec![0.0; n_pts * n_off];
        let mut fom_sw = vec![0.0; n_pts * n_off];
        warm.solve_sweep_into(
            &corners,
            n_pts,
            &offsets,
            &mut f_sw,
            &mut dbc_sw,
            Some(&mut fom_sw),
        )
        .unwrap();
        let t_s0 = Instant::now();
        for _ in 0..10 {
            black_box(
                warm.solve_sweep_into(
                    &corners,
                    n_pts,
                    &offsets,
                    &mut f_sw,
                    &mut dbc_sw,
                    Some(&mut fom_sw),
                )
                .unwrap(),
            );
        }
        let sw_ms = t_s0.elapsed().as_secs_f64() * 1e3 / 10.0;

        println!(
            "[C13+.2] LC VCO Autonomous PPV (H=7, 32 offsets, 8 params): warm_fwd={warm_fwd_ms:.3} ms, warm_vjp={warm_vjp_ms:.3} ms (ratio={:.2}x), cachedLU_vjp={cached_vjp_ms:.3} ms, 64-pt V_tune sweep={sw_ms:.2} ms",
            warm_vjp_ms / warm_fwd_ms
        );
    }

    // 2. 5-stage CMOS EKV Ring Oscillator (H=7, 4 params, 32 offsets)
    {
        let mut net = NonlinearNetlist::new();
        let vdd_s = net.param("vdd_val");
        let wn_s = net.param("w_n");
        let wn_e = net.arena().intern_sym(RegionKind::Base, wn_s);
        let kf_s = net.param("kf");
        let kf_e = net.arena().intern_sym(RegionKind::Base, kf_s);
        let nt_s = net.param("ntnoi");
        let nt_e = net.arena().intern_sym(RegionKind::Base, nt_s);

        let vdd = net.node("vdd");
        let vdd_src = net.add_vsrc(vdd, GND, ElemValue::Sym(vdd_s));
        let nodes: Vec<_> = (0..5).map(|i| net.node(&format!("n{i}"))).collect();

        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = ElemValue::Expr(wn_e);
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = 0.40.into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 4.0e-15.into();
        nmos.cbs = 4.0e-15.into();
        nmos.kf = ElemValue::Expr(kf_e);
        nmos.ntnoi = ElemValue::Expr(nt_e);

        let mut pmos = nmos.clone();
        pmos.polarity = MosPolarity::Pmos;
        pmos.w = 12.0e-6.into();
        pmos.kp = 1.2e-4.into();

        for i in 0..5 {
            let inp = nodes[i];
            let out = nodes[(i + 1) % 5];
            net.add_ekv_mos_values(out, inp, GND, GND, &nmos).unwrap();
            net.add_ekv_mos_values(out, inp, vdd, vdd, &pmos).unwrap();
            net.add_capacitor(out, GND, 40.0e-15);
        }

        let u0 = net.net().node_unknown(nodes[0]).unwrap() as u32;
        let mut cfg = AutonomousPnoiseConfig::new(2.0e9, 7)
            .with_phase_unknown(u0)
            .with_supply_sources(vec![vdd_src]);
        cfg.auto.startup = AutoStartup::TransientFft {
            t_stop: Some(8.0e-9),
            n_steps: 4096,
            kick_node: Some(u0),
            kick_v: 50.0e-3,
        };
        let cold = AutonomousPnoisePlan::compile(&net, &cfg).unwrap();
        let base: Vec<f64> = cold
            .param_names()
            .iter()
            .map(|s| match s.as_str() {
                "vdd_val" => 1.8,
                "w_n" => 6.0e-6,
                "kf" => 1.0e-23,
                "ntnoi" => 1.4,
                _ => unreachable!(),
            })
            .collect();
        let seed = cold.solve_single(&base, &offsets).unwrap();

        let mut warm_cfg = cfg;
        warm_cfg.auto.startup = AutoStartup::Guess {
            f0_hz: seed.summary.hb.f_osc_hz * 1.01,
            x_init: seed.spectrum.clone(),
        };
        let warm = AutonomousPnoisePlan::compile(&net, &warm_cfg).unwrap();
        let mut spec = vec![0.0; warm.total_unknowns()];
        let mut pn_lin = vec![0.0; n_off];
        let mut dbc = vec![0.0; n_off];
        let mut w_dbc = vec![0.0; n_off];
        let mut fl_dbc = vec![0.0; n_off];
        let mut fom = vec![0.0; n_off];
        let mut grads = vec![0.0; base.len()];

        warm.solve_into(
            &base,
            &offsets,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut w_dbc,
            &mut fl_dbc,
            &mut fom,
            None,
        )
        .unwrap();
        warm.solve_pnoise_vjp_into(
            &base,
            &offsets,
            &pn_cot,
            Some(&dbc_cot),
            Some(&fom_cot),
            0.0,
            None,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut fom,
            &mut grads,
        )
        .unwrap();

        let reps = 40usize;
        let t_f0 = Instant::now();
        for r in 0..reps {
            let mut p = base.clone();
            p[0] = base[0] * (1.0 + 0.001 * ((r % 2) as f64 + 1.0));
            black_box(
                warm.solve_into(
                    &p,
                    &offsets,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut w_dbc,
                    &mut fl_dbc,
                    &mut fom,
                    None,
                )
                .unwrap(),
            );
        }
        let warm_fwd_ms = t_f0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        let t_v0 = Instant::now();
        for r in 0..reps {
            let mut p = base.clone();
            p[0] = base[0] * (1.0 + 0.001 * ((r % 2) as f64 + 1.0));
            black_box(
                warm.solve_pnoise_vjp_into(
                    &p,
                    &offsets,
                    &pn_cot,
                    Some(&dbc_cot),
                    Some(&fom_cot),
                    0.0,
                    None,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut fom,
                    &mut grads,
                )
                .unwrap(),
            );
        }
        let warm_vjp_ms = t_v0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        warm.solve_into(
            &base,
            &offsets,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut w_dbc,
            &mut fl_dbc,
            &mut fom,
            None,
        )
        .unwrap();
        let t_c0 = Instant::now();
        for _ in 0..reps {
            black_box(
                warm.solve_pnoise_vjp_into(
                    &base,
                    &offsets,
                    &pn_cot,
                    Some(&dbc_cot),
                    Some(&fom_cot),
                    0.0,
                    None,
                    &mut spec,
                    &mut pn_lin,
                    &mut dbc,
                    &mut fom,
                    &mut grads,
                )
                .unwrap(),
            );
        }
        let cached_vjp_ms = t_c0.elapsed().as_secs_f64() * 1e3 / reps as f64;

        println!(
            "[C13+.3] 5-Stage CMOS EKV Ring PPV (H=7, f_osc={:.2} MHz, 32 offsets, 4 params): warm_fwd={warm_fwd_ms:.3} ms, warm_vjp={warm_vjp_ms:.3} ms (ratio={:.2}x), cachedLU_vjp={cached_vjp_ms:.3} ms",
            seed.summary.hb.f_osc_hz * 1e-6,
            warm_vjp_ms / warm_fwd_ms
        );
    }
}

fn main() {
    bench_120_fet_hb_compile();
    bench_hb_pac(7);
    bench_hb_pac(15);
    bench_autonomous_vco_and_ring();
    bench_hb_pnoise(7);
    bench_hb_pnoise(15);
    bench_autonomous_pnoise_vco_and_ring();
}
