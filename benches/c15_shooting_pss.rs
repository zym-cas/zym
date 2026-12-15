//! Batch C15 Shooting PSS benchmarks:
//! 1. High-Q 500 kHz Buck CCM (L=10 uH, C=47 uF, 7 symbolic params):
//!    DirectMonodromy vs Gmres forward + VJP, 5-pt FD speedup, vs 500-cycle NonlinearTransientPlan;
//! 2. Boost DCM (BDF2 + Rannacher, 7 params) & Isolated Flyback (K + S + Diode, 5 params):
//!    1-corner forward + VJP and 64-corner solve_batch_into / solve_sweep_into;
//! 3. 50-FET templated EKV CMOS switched stage (Gmres):
//!    compile time, JIT SSA op counts, forward & VJP latency.
//!
//! Run with:
//! - 1t:  `ZYM_NUM_THREADS=1 RAYON_NUM_THREADS=1 cargo +1.100.1 bench --bench c15_shooting_pss`
//! - 16t: `cargo +1.100.1 bench --bench c15_shooting_pss`

use std::f64::consts::PI;
use std::hint::black_box;
use std::time::Instant;

use zym_circuit::{
    EkvMosValues, ElemValue, InitialCondition, MosPolarity, NonlinearNetlist,
    NonlinearTransientPlan, ShootingLinearSolver, ShootingPssConfig, ShootingPssPlan, SimdMode,
    TransientConfig, TransientMethod, GND,
};
use zym_core::{FunKind, RegionKind};

fn median_ms(samples: &[f64]) -> f64 {
    let mut s = samples.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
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

fn build_buck_ccm(period: f64) -> (NonlinearNetlist, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let l_mid = net.node("l_mid");
    let vout = net.node("vout");
    let c_esr_n = net.node("c_esr");

    let p_vin = net.param("v_in");
    let p_l = net.param("l_val");
    let p_c = net.param("c_val");
    let p_esr = net.param("r_esr");
    let p_load = net.param("r_load");
    let p_ron = net.param("r_on");
    let p_duty = net.param("duty");

    net.add_vsrc(vin_n, GND, ElemValue::Sym(p_vin));
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, p_duty, 0.0, 5.0, 28.0);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);
    net.add_smooth_switch(
        vin_n,
        sw,
        ctrl,
        GND,
        ElemValue::Sym(p_ron),
        ElemValue::Numeric(1.0e6),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.25),
    )
    .unwrap();
    net.add_diode_with_cap(
        GND,
        sw,
        ElemValue::Numeric(2.0e-7),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(30.0e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1.0e-9),
    )
    .unwrap();
    net.add_inductor(sw, l_mid, ElemValue::Sym(p_l));
    net.add_resistor(l_mid, vout, 0.03);
    net.add_resistor(vout, c_esr_n, ElemValue::Sym(p_esr));
    net.add_capacitor(c_esr_n, GND, ElemValue::Sym(p_c));
    net.add_resistor(vout, GND, ElemValue::Sym(p_load));

    let vout_u = net.net().node_unknown(vout).unwrap();
    // params: [v_in, l_val, c_val, r_esr, r_load, r_on, duty]
    let params = vec![12.0, 10.0e-6, 47.0e-6, 0.015, 3.3, 0.04, 0.32];
    (net, vout_u, params)
}

fn bench_buck_high_q() {
    let period = 2.0e-6; // 500 kHz
    let (net, vout_u, params) = build_buck_ccm(period);
    let n_p = params.len();

    let mut direct_fwd = 0.0;
    let mut direct_vjp = 0.0;
    for &(label, solver) in &[
        ("DirectMonodromy", ShootingLinearSolver::DirectMonodromy),
        ("Gmres", ShootingLinearSolver::Gmres),
    ] {
        let mut cfg = ShootingPssConfig::new(period)
            .with_steps_per_period(128)
            .with_method(TransientMethod::Trapezoidal)
            .with_rannacher_steps(2)
            .with_pre_shoot_cycles(2)
            .with_linear_solver(solver);
        cfg.abs_tol_v = 1e-11;
        cfg.rel_tol_v = 1e-11;
        cfg.step_abs_tol_i = 1e-12;
        cfg.max_shooting_iters = 50;

        let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
        let stride = plan.traj_len();
        let mut traj = vec![0.0; stride];
        let mut cot = vec![0.0; stride];
        plan.period_mean_cotangent_into(vout_u, &mut cot).unwrap();
        let mut trajs_vjp = vec![0.0; stride];
        let mut grads = vec![0.0; n_p];

        assert!(
            plan.solve_single_into(&params, &mut traj)
                .unwrap()
                .converged
        );
        assert_eq!(
            plan.solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
                .unwrap()
                .converged,
            1
        );

        let mut f_samples = Vec::with_capacity(9);
        let mut v_samples = Vec::with_capacity(9);
        let mut vf_samples = Vec::with_capacity(9);
        for _ in 0..9 {
            let t0 = Instant::now();
            let r = plan.solve_single_into(&params, &mut traj).unwrap();
            black_box(r.converged);
            f_samples.push(t0.elapsed().as_secs_f64() * 1e3);

            let t1 = Instant::now();
            let rv = plan
                .solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
                .unwrap();
            black_box((rv.converged, grads[0]));
            v_samples.push(t1.elapsed().as_secs_f64() * 1e3);

            let t2 = Instant::now();
            let _ = plan.solve_single_into(&params, &mut traj).unwrap();
            plan.solve_vjp_from_traj_into(&params, 1, &traj, &cot, &mut grads)
                .unwrap();
            black_box(grads[0]);
            vf_samples.push(t2.elapsed().as_secs_f64() * 1e3);
        }
        let fwd_ms = median_ms(&f_samples);
        let vjp_ms = median_ms(&v_samples);
        let vft_ms = median_ms(&vf_samples);
        let fd5_ms = 4.0 * n_p as f64 * fwd_ms;
        if solver == ShootingLinearSolver::DirectMonodromy {
            direct_fwd = fwd_ms;
            direct_vjp = vjp_ms;
        }
        println!(
            "[C15.1 Buck CCM 500kHz L=10uH C=47uF | {label:<15}] fwd={fwd_ms:.3} ms, solve_vjp={vjp_ms:.3} ms ({:.2}x), fwd+vjp_from_traj={vft_ms:.3} ms, 5pt-FD est={fd5_ms:.1} ms ({:.1}x VJP speedup)",
            vjp_ms / fwd_ms,
            fd5_ms / vjp_ms,
        );
    }

    // Naive 500-cycle NonlinearTransientPlan comparison (64,000 steps)
    let tran_cfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::DcOp,
        max_newton_iters: 60,
        abs_tol_v: 1e-9,
        rel_tol_v: 1e-6,
        abs_tol_i: 1e-11,
        ..TransientConfig::default()
    };
    let tran_plan = NonlinearTransientPlan::compile(&net, tran_cfg).unwrap();
    let n_cycles = 500usize;
    let n_steps = n_cycles * 128;
    let mut tran_out = vec![0.0; n_steps + 1];
    let _ = tran_plan
        .solve_fixed_step_into(
            &params,
            1,
            None,
            n_cycles as f64 * period,
            n_steps,
            &[vout_u],
            &mut tran_out,
            SimdMode::Auto,
        )
        .unwrap();
    let mut t_samples = Vec::with_capacity(3);
    for _ in 0..3 {
        let t0 = Instant::now();
        let st = tran_plan
            .solve_fixed_step_into(
                &params,
                1,
                None,
                n_cycles as f64 * period,
                n_steps,
                &[vout_u],
                &mut tran_out,
                SimdMode::Auto,
            )
            .unwrap();
        black_box(st.converged);
        t_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let tran_ms = median_ms(&t_samples);
    println!(
        "[C15.1 Naive 500-cyc Transient (64,000 steps)] tran={tran_ms:.2} ms | Shooting Direct speedup={:.1}x fwd, {:.1}x fwd+VJP",
        tran_ms / direct_fwd,
        tran_ms / direct_vjp,
    );
}

fn bench_boost_dcm() {
    let period = 5.0e-6; // 200 kHz
    let mut net = NonlinearNetlist::new();
    let time_sym = net.time_symbol_id();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let sw = net.node("sw");
    let l_mid = net.node("l_mid");
    let vout = net.node("vout");
    let c_esr_n = net.node("c_esr");

    let p_vin = net.param("v_in");
    let p_l = net.param("l_val");
    let p_c = net.param("c_val");
    let p_esr = net.param("r_esr");
    let p_load = net.param("r_load");
    let p_ron = net.param("r_on");
    let p_duty = net.param("duty");

    net.add_vsrc(vin_n, GND, ElemValue::Sym(p_vin));
    let gate_expr = smooth_gate_expr(&mut net, time_sym, period, p_duty, 0.0, 5.0, 28.0);
    net.add_vsrc_expr(ctrl, GND, gate_expr, time_sym);
    net.add_inductor(vin_n, l_mid, ElemValue::Sym(p_l));
    net.add_resistor(l_mid, sw, 0.04);
    net.add_smooth_switch(
        sw,
        GND,
        ctrl,
        GND,
        ElemValue::Sym(p_ron),
        ElemValue::Numeric(5.0e5),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.3),
    )
    .unwrap();
    net.add_diode_with_cap(
        sw,
        vout,
        ElemValue::Numeric(2e-7),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(25e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1e-9),
    )
    .unwrap();
    net.add_resistor(vout, c_esr_n, ElemValue::Sym(p_esr));
    net.add_capacitor(c_esr_n, GND, ElemValue::Sym(p_c));
    net.add_resistor(vout, GND, ElemValue::Sym(p_load));

    let vout_u = net.net().node_unknown(vout).unwrap();
    let base = vec![5.0, 3.0e-6, 15.0e-6, 0.05, 90.0, 0.08, 0.35];
    let n_p = base.len();

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(128)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(2);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    cfg.step_abs_tol_i = 1e-12;
    cfg.max_shooting_iters = 50;

    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let stride = plan.traj_len();
    let mut traj = vec![0.0; stride];
    let mut cot = vec![0.0; stride];
    plan.period_mean_cotangent_into(vout_u, &mut cot).unwrap();
    let mut trajs_vjp = vec![0.0; stride];
    let mut grads = vec![0.0; n_p];

    assert!(plan.solve_single_into(&base, &mut traj).unwrap().converged);
    assert_eq!(
        plan.solve_vjp_into(&base, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap()
            .converged,
        1
    );

    let mut f_s = Vec::with_capacity(7);
    let mut v_s = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = Instant::now();
        let r = plan.solve_single_into(&base, &mut traj).unwrap();
        black_box(r.converged);
        f_s.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let rv = plan
            .solve_vjp_into(&base, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap();
        black_box((rv.converged, grads[0]));
        v_s.push(t1.elapsed().as_secs_f64() * 1e3);
    }

    // 64-corner ordered load/duty sweep: solve_batch_into vs solve_sweep_into
    let n_c = 64usize;
    let mut corners = Vec::with_capacity(n_c * n_p);
    for i in 0..n_c {
        let frac = i as f64 / (n_c - 1) as f64;
        let mut row = base.clone();
        row[4] = 60.0 + 60.0 * frac; // r_load 60..120 Ohm (DCM)
        row[6] = 0.28 + 0.12 * frac; // duty 0.28..0.40
        corners.extend_from_slice(&row);
    }
    let mut out_batch = vec![0.0; n_c * stride];
    let mut out_sweep = vec![0.0; n_c * stride];
    assert_eq!(
        plan.solve_batch_into(&corners, n_c, &mut out_batch)
            .unwrap()
            .converged,
        n_c
    );
    assert_eq!(
        plan.solve_sweep_into(&corners, n_c, &mut out_sweep)
            .unwrap()
            .converged,
        n_c
    );

    let mut b_s = Vec::with_capacity(5);
    let mut s_s = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let rb = plan
            .solve_batch_into(&corners, n_c, &mut out_batch)
            .unwrap();
        black_box(rb.converged);
        b_s.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let rs = plan
            .solve_sweep_into(&corners, n_c, &mut out_sweep)
            .unwrap();
        black_box(rs.converged);
        s_s.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let f_ms = median_ms(&f_s);
    let v_ms = median_ms(&v_s);
    println!(
        "[C15.2 Boost DCM (BDF2, 128 steps)] 1c fwd={:.3} ms, VJP={:.3} ms ({:.2}x) | 64c batch={:.2} ms, sweep={:.2} ms",
        f_ms,
        v_ms,
        v_ms / f_ms,
        median_ms(&b_s),
        median_ms(&s_s),
    );
}

fn bench_flyback_k() {
    let period = 4.0e-6;
    let mut net = NonlinearNetlist::new();
    let vin_n = net.node("vin");
    let ctrl = net.node("ctrl");
    let lp_sw = net.node("lp_sw");
    let sec_hi = net.node("sec_hi");
    let sec_d = net.node("sec_d");
    let vout = net.node("vout");

    let p_lp = net.param("l_p");
    let p_ls = net.param("l_s");
    let p_k = net.param("k_cpl");
    let p_c = net.param("c_out");
    let p_rl = net.param("r_load");

    net.add_vsrc(vin_n, GND, 12.0);
    net.add_vsrc_pulse(
        ctrl,
        GND,
        0.0,
        5.0,
        0.04 * period,
        0.02 * period,
        0.02 * period,
        0.38 * period,
        period,
    );
    let lp_idx = net.add_inductor(vin_n, lp_sw, ElemValue::Sym(p_lp));
    net.add_smooth_switch(
        lp_sw,
        GND,
        ctrl,
        GND,
        ElemValue::Numeric(0.1),
        ElemValue::Numeric(1.0e5),
        ElemValue::Numeric(2.5),
        ElemValue::Numeric(0.3),
    )
    .unwrap();
    net.add_resistor(lp_sw, vin_n, 2.0e3);

    let ls_idx = net.add_inductor(GND, sec_d, ElemValue::Sym(p_ls));
    net.add_mutual_inductance(lp_idx, ls_idx, ElemValue::Sym(p_k))
        .unwrap();
    net.add_resistor(sec_d, sec_hi, 0.05);
    net.add_diode_with_cap(
        sec_hi,
        vout,
        ElemValue::Numeric(2e-7),
        ElemValue::Numeric(0.035),
        ElemValue::Numeric(30e-12),
        ElemValue::Numeric(0.6),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(0.5),
        ElemValue::Numeric(1e-9),
    )
    .unwrap();
    net.add_capacitor(vout, GND, ElemValue::Sym(p_c));
    net.add_resistor(vout, GND, ElemValue::Sym(p_rl));

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(96)
        .with_min_edge_steps(4)
        .with_method(TransientMethod::Bdf2)
        .with_rannacher_steps(2)
        .with_pre_shoot_cycles(3);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    cfg.step_abs_tol_i = 1e-12;
    cfg.max_shooting_iters = 80;

    let plan = ShootingPssPlan::compile(&net, &cfg).unwrap();
    let vout_u = net.net().node_unknown(vout).unwrap();
    let base = vec![60.0e-6, 15.0e-6, 0.985, 4.7e-6, 20.0];
    let n_p = base.len();
    let stride = plan.traj_len();
    let mut traj = vec![0.0; stride];
    let mut cot = vec![0.0; stride];
    plan.period_mean_cotangent_into(vout_u, &mut cot).unwrap();
    let mut trajs_vjp = vec![0.0; stride];
    let mut grads = vec![0.0; n_p];

    assert!(plan.solve_single_into(&base, &mut traj).unwrap().converged);
    assert_eq!(
        plan.solve_vjp_into(&base, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap()
            .converged,
        1
    );

    let mut f_s = Vec::with_capacity(7);
    let mut v_s = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = Instant::now();
        let r = plan.solve_single_into(&base, &mut traj).unwrap();
        black_box(r.converged);
        f_s.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let rv = plan
            .solve_vjp_into(&base, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap();
        black_box((rv.converged, grads[0]));
        v_s.push(t1.elapsed().as_secs_f64() * 1e3);
    }

    let n_c = 64usize;
    let mut corners = Vec::with_capacity(n_c * n_p);
    for i in 0..n_c {
        let frac = i as f64 / (n_c - 1) as f64;
        let mut row = base.clone();
        row[2] = 0.980 + 0.015 * frac; // k_cpl
        row[4] = 15.0 + 15.0 * frac; // r_load
        corners.extend_from_slice(&row);
    }
    let mut out_batch = vec![0.0; n_c * stride];
    let mut out_sweep = vec![0.0; n_c * stride];
    assert_eq!(
        plan.solve_batch_into(&corners, n_c, &mut out_batch)
            .unwrap()
            .converged,
        n_c
    );
    assert_eq!(
        plan.solve_sweep_into(&corners, n_c, &mut out_sweep)
            .unwrap()
            .converged,
        n_c
    );

    let mut b_s = Vec::with_capacity(5);
    let mut s_s = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let rb = plan
            .solve_batch_into(&corners, n_c, &mut out_batch)
            .unwrap();
        black_box(rb.converged);
        b_s.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let rs = plan
            .solve_sweep_into(&corners, n_c, &mut out_sweep)
            .unwrap();
        black_box(rs.converged);
        s_s.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let f_ms = median_ms(&f_s);
    let v_ms = median_ms(&v_s);
    println!(
        "[C15.3 Isolated Flyback (K+S+D, 96 steps)] 1c fwd={:.3} ms, VJP={:.3} ms ({:.2}x) | 64c batch={:.2} ms, sweep={:.2} ms",
        f_ms,
        v_ms,
        v_ms / f_ms,
        median_ms(&b_s),
        median_ms(&s_s),
    );
}

fn bench_50_fet_ekv() {
    let period = 1.0e-6;
    let n_fets = 50usize;
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let clk = net.node("clk");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_pulse(
        clk, GND, 0.0, 1.8, 0.05e-6, 0.03e-6, 0.03e-6, 0.44e-6, period,
    );

    let w_n = net.param("w_n");
    let r_stage = net.param("r_stage");
    let mut n_card = EkvMosValues::new();
    n_card.polarity = MosPolarity::Nmos;
    n_card.w = ElemValue::Sym(w_n);
    n_card.l = 180e-9.into();
    n_card.kp = 2.4e-4.into();
    n_card.vto = 0.45.into();
    n_card.lambda = 0.04.into();
    n_card.cox = 8.5e-3.into();
    n_card.cgdo = 2.0e-15.into();
    n_card.cgso = 3.0e-15.into();

    let mut stage_nodes = Vec::with_capacity(n_fets + 1);
    stage_nodes.push(clk);
    for i in 1..=n_fets {
        stage_nodes.push(net.node(&format!("st_{i}")));
    }
    for i in 0..n_fets {
        let prev = stage_nodes[i];
        let next = stage_nodes[i + 1];
        net.add_ekv_mos_values(next, prev, GND, GND, &n_card)
            .unwrap();
        net.add_resistor(vdd, next, ElemValue::Sym(r_stage));
        net.add_capacitor(next, GND, 2.5e-12);
    }

    let mut cfg = ShootingPssConfig::new(period)
        .with_steps_per_period(32)
        .with_min_edge_steps(2)
        .with_method(TransientMethod::Trapezoidal)
        .with_rannacher_steps(2)
        .with_linear_solver(ShootingLinearSolver::Auto);
    cfg.abs_tol_v = 1e-11;
    cfg.rel_tol_v = 1e-11;
    cfg.step_abs_tol_i = 1e-12;
    cfg.gmres_tol = 1e-12;

    let mut comp_s = Vec::with_capacity(5);
    let mut plan_opt = None;
    for _ in 0..5 {
        let t0 = Instant::now();
        let p = ShootingPssPlan::compile(&net, &cfg).unwrap();
        comp_s.push(t0.elapsed().as_secs_f64() * 1e3);
        plan_opt = Some(p);
    }
    let plan = plan_opt.unwrap();
    let ops = plan.jit_op_counts();
    let params = vec![2.0e-6, 4.0e3];
    let last_u = net.net().node_unknown(stage_nodes[n_fets]).unwrap();
    let stride = plan.traj_len();
    let mut traj = vec![0.0; stride];
    let mut cot = vec![0.0; stride];
    plan.period_mean_cotangent_into(last_u, &mut cot).unwrap();
    let mut trajs_vjp = vec![0.0; stride];
    let mut grads = vec![0.0; plan.num_params()];

    assert!(
        plan.solve_single_into(&params, &mut traj)
            .unwrap()
            .converged
    );
    assert_eq!(
        plan.solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap()
            .converged,
        1
    );

    let mut f_s = Vec::with_capacity(7);
    let mut v_s = Vec::with_capacity(7);
    for _ in 0..7 {
        let t0 = Instant::now();
        let r = plan.solve_single_into(&params, &mut traj).unwrap();
        black_box(r.converged);
        f_s.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let rv = plan
            .solve_vjp_into(&params, 1, &cot, &mut trajs_vjp, &mut grads)
            .unwrap();
        black_box((rv.converged, grads[0]));
        v_s.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let f_ms = median_ms(&f_s);
    let v_ms = median_ms(&v_s);
    println!(
        "[C15.4 50-FET Templated EKV (Gmres, unk={}, steps=32, ssa=({}, {}, {}))] compile={:.2} ms | fwd={:.3} ms, VJP={:.3} ms ({:.2}x)",
        plan.unknowns(),
        ops.0,
        ops.1,
        ops.2,
        median_ms(&comp_s),
        f_ms,
        v_ms,
        v_ms / f_ms,
    );
}

fn main() {
    let threads = zym_core::configured_num_threads();
    println!("=== Batch C15 Shooting PSS Benchmarks (threads={threads}) ===");
    bench_buck_high_q();
    bench_boost_dcm();
    bench_flyback_k();
    bench_50_fet_ekv();
}
