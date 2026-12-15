use std::time::Instant;

use zym_circuit::{
    AutoStartup, AutonomousHbConfig, AutonomousHbPlan, EkvMosValues, ElemValue,
    HarmonicBalancePlan, HbConfig, HbLinearSolver, InitialCondition, MosPolarity, NonlinearNetlist,
    NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod, GND,
};

fn build_lc_vco(use_varactor: bool) -> (NonlinearNetlist, u32, u32) {
    let mut net = NonlinearNetlist::new();
    let n_vdd = net.node("vdd");
    let n_tune = net.node("v_tune");
    let n_vp = net.node("vp");
    let n_vn = net.node("vn");

    let l_sym = net.param("l_val");
    let cjo_sym = net.param("cjo");
    let w_sym = net.param("w_val");
    let vdd_sym = net.param("vdd");
    let vtune_sym = net.param("v_tune");

    net.add_vsrc(n_vdd, GND, ElemValue::Sym(vdd_sym));
    net.add_vsrc(n_tune, GND, ElemValue::Sym(vtune_sym));

    // Symmetric tank inductors + tank parallel loss resistors
    net.add_inductor(n_vdd, n_vp, ElemValue::Sym(l_sym));
    net.add_inductor(n_vdd, n_vn, ElemValue::Sym(l_sym));
    net.add_resistor(n_vdd, n_vp, 1.5e3);
    net.add_resistor(n_vdd, n_vn, 1.5e3);

    // Fixed tank capacitance + optional nonlinear depletion varactor Q(V_tune)
    net.add_capacitor(n_vp, GND, 1.2e-12);
    net.add_capacitor(n_vn, GND, 1.2e-12);
    if use_varactor {
        let vj = 0.7;
        let m_exp = 0.5;
        let fc = 0.5;
        net.add_junction_cap(n_tune, n_vp, ElemValue::Sym(cjo_sym), vj, m_exp, fc)
            .expect("vp varactor");
        net.add_junction_cap(n_tune, n_vn, ElemValue::Sym(cjo_sym), vj, m_exp, fc)
            .expect("vn varactor");
    } else {
        net.add_capacitor(n_vp, n_tune, ElemValue::Sym(cjo_sym));
        net.add_capacitor(n_vn, n_tune, ElemValue::Sym(cjo_sym));
    }

    // Cross-coupled NMOS pair (drain, gate, source, bulk)
    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = ElemValue::Sym(w_sym);
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.lambda = 0.02.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 2.0e-15.into();
    nmos.cbs = 2.0e-15.into();
    net.add_ekv_mos_values(n_vp, n_vn, GND, GND, &nmos)
        .expect("m1");
    net.add_ekv_mos_values(n_vn, n_vp, GND, GND, &nmos)
        .expect("m2");

    let u_vp = net.net().node_unknown(n_vp).unwrap() as u32;
    let u_vn = net.net().node_unknown(n_vn).unwrap() as u32;
    (net, u_vp, u_vn)
}

fn build_cmos_ring_osc(stages: usize) -> (NonlinearNetlist, u32) {
    let mut net = NonlinearNetlist::new();
    let n_vdd = net.node("vdd");
    let vdd_sym = net.param("vdd");
    let w_sym = net.param("w_n");
    let c_load_sym = net.param("c_load");

    net.add_vsrc(n_vdd, GND, ElemValue::Sym(vdd_sym));
    let nodes: Vec<_> = (0..stages).map(|i| net.node(&format!("n{i}"))).collect();

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = ElemValue::Sym(w_sym);
    nmos.l = 0.35e-6.into();
    nmos.kp = 2.2e-4.into();
    nmos.vto = 0.42.into();
    nmos.lambda = 0.03.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 3.0e-15.into();
    nmos.cbs = 3.0e-15.into();

    let mut pmos = EkvMosValues::new();
    pmos.polarity = MosPolarity::Pmos;
    pmos.w = ElemValue::Sym(w_sym);
    pmos.l = 0.35e-6.into();
    pmos.kp = 1.6e-4.into();
    pmos.vto = 0.42.into();
    pmos.lambda = 0.03.into();
    pmos.cox = 8.5e-3.into();
    pmos.cbd = 3.0e-15.into();
    pmos.cbs = 3.0e-15.into();

    for i in 0..stages {
        let inp = nodes[i];
        let out = nodes[(i + 1) % stages];
        net.add_ekv_mos_values(out, inp, GND, GND, &nmos)
            .expect("nmos");
        net.add_ekv_mos_values(out, inp, n_vdd, n_vdd, &pmos)
            .expect("pmos");
        net.add_capacitor(out, GND, ElemValue::Sym(c_load_sym));
    }

    let ref_u = net.net().node_unknown(nodes[0]).unwrap() as u32;
    (net, ref_u)
}

fn fd5(mut eval: impl FnMut(&[f64]) -> f64, base: &[f64], idx: usize, rel_step: f64) -> f64 {
    let h = base[idx].abs().max(1e-30) * rel_step;
    let mut p = base.to_vec();
    p[idx] = base[idx] - 2.0 * h;
    let fm2 = eval(&p);
    p[idx] = base[idx] - h;
    let fm1 = eval(&p);
    p[idx] = base[idx] + h;
    let fp1 = eval(&p);
    p[idx] = base[idx] + 2.0 * h;
    let fp2 = eval(&p);
    (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
}

#[test]
fn lc_vco_varactor_autonomous_pss_sweep_and_exact_adjoints() {
    let (net, u_vp, _u_vn) = build_lc_vco(true);
    let mut cfg = AutonomousHbConfig::new(1.0e9, 7).with_phase_unknown(u_vp);
    cfg.startup = AutoStartup::TransientFft {
        t_stop: Some(40.0e-9),
        n_steps: 4096,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };
    cfg.abs_tol_i = 1e-12;
    cfg.abs_tol_v = 1e-11;

    let plan = AutonomousHbPlan::compile(&net, &cfg).expect("compile lc vco");
    let names = plan.param_names().to_vec();
    let base: Vec<f64> = names
        .iter()
        .map(|name| match name.as_str() {
            "l_val" => 10.0e-9,
            "cjo" => 1.5e-12,
            "w_val" => 35.0e-6,
            "vdd" => 1.2,
            "v_tune" => 0.6,
            other => panic!("unexpected param {other}"),
        })
        .collect();

    let res = plan.solve_single(&base).expect("lc vco solve");
    assert!(
        res.converged,
        "LC VCO failed to converge: res={:.3e}",
        res.residual_inf
    );
    assert!(
        res.residual_inf < 1e-11,
        "residual_inf = {:.3e}",
        res.residual_inf
    );
    let k = plan.spectrum_len();
    let s1 = res.spectrum[u_vp as usize * k + 2];
    let c1 = res.spectrum[u_vp as usize * k + 1];
    assert!(s1.abs() < 1e-14, "phase constraint s1={s1:.3e}");
    assert!(c1 > 0.1, "oscillation collapsed: c1={c1:.3e}");
    println!(
        "LC VCO: f_osc = {:.6} MHz, |V_vp,1| = {:.4} V, iters = {}, res = {:.2e}",
        res.f_osc_hz * 1e-6,
        c1,
        res.iterations,
        res.residual_inf
    );

    // Cross-validate against long transient settling
    let mut tran_cfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::DcOp,
        ..TransientConfig::default()
    };
    let dc_guess = {
        let mut ic = vec![0.0; plan.unknowns()];
        for u in 0..plan.unknowns() {
            ic[u] = res.spectrum[u * k];
        }
        ic[u_vp as usize] += 20.0e-3;
        ic
    };
    tran_cfg.ic = InitialCondition::Explicit(dc_guess);
    let tran = NonlinearTransientPlan::compile(&net, tran_cfg).expect("tran");
    let t_stop = 80.0e-9;
    let n_steps = 8192usize;
    let dt = t_stop / n_steps as f64;
    let (wave, stats) = tran
        .solve_fixed_step(
            &base,
            1,
            None,
            t_stop,
            n_steps,
            &[u_vp as usize],
            SimdMode::Off,
        )
        .expect("tran solve");
    assert_eq!(stats.failed, 0);
    let lo = wave[n_steps * 3 / 4..]
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let hi = wave[n_steps * 3 / 4..]
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let mid = 0.5 * (lo + hi);
    let mut crossings = Vec::new();
    for s in n_steps / 2..n_steps {
        let v0 = wave[s] - mid;
        let v1 = wave[s + 1] - mid;
        if v0 <= 0.0 && v1 > 0.0 {
            crossings.push((s as f64 + (-v0 / (v1 - v0))) * dt);
        }
    }
    assert!(crossings.len() >= 3);
    let period_tran = crossings[crossings.len() - 1] - crossings[crossings.len() - 2];
    let f_tran = 1.0 / period_tran;
    let f_rel_diff = (res.f_osc_hz - f_tran).abs() / res.f_osc_hz;
    println!(
        "  vs transient f_tran = {:.6} MHz (rel={f_rel_diff:.3e})",
        f_tran * 1e-6
    );
    assert!(
        f_rel_diff < 2e-3,
        "f_osc vs transient rel diff = {f_rel_diff:.3e}"
    );

    // Warm-started Guess solver
    let mut warm_cfg = cfg.clone();
    warm_cfg.startup = AutoStartup::Guess {
        f0_hz: res.f_osc_hz * 1.02,
        x_init: res.spectrum.clone(),
    };
    let warm_plan = AutonomousHbPlan::compile(&net, &warm_cfg).expect("warm plan");
    let mut spec_buf = vec![0.0; plan.total_unknowns()];
    let mut grad_f = vec![0.0; base.len()];

    // Verify df_osc / dp (including K_VCO = df_osc / dV_tune) vs 5-pt FD to < 1e-8
    let sum_f = warm_plan
        .solve_freq_grad_into(&base, &mut spec_buf, &mut grad_f)
        .expect("freq grad");
    assert!(sum_f.converged);
    assert!((sum_f.f_osc_hz - res.f_osc_hz).abs() / res.f_osc_hz < 1e-12);

    let eval_f = |p: &[f64]| -> f64 {
        let mut s = vec![0.0; warm_plan.total_unknowns()];
        let st = warm_plan.solve_into(p, &mut s).expect("fd f");
        assert!(st.converged);
        st.f_osc_hz
    };
    for (i, name) in names.iter().enumerate() {
        let fd = fd5(eval_f, &base, i, 1e-4);
        let scale = grad_f[i].abs().max(fd.abs());
        assert!(scale > 0.0);
        let rel = (grad_f[i] - fd).abs() / scale;
        println!(
            "  df_osc/d{name:<7}: adj={:.10e} fd5={fd:.10e} rel={rel:.3e}",
            grad_f[i]
        );
        assert!(rel < 1e-8, "df_osc/d{name} rel={rel:.3e}");
    }

    // Verify oscillation amplitude + harmonic VJP via solve_vjp_into: L = |V_1|^2 = c1^2 + s1^2
    let mut x_bar = vec![0.0; warm_plan.total_unknowns()];
    x_bar[u_vp as usize * k + 1] = 2.0 * spec_buf[u_vp as usize * k + 1];
    x_bar[u_vp as usize * k + 2] = 2.0 * spec_buf[u_vp as usize * k + 2];
    let mut grad_amp = vec![0.0; base.len()];
    warm_plan
        .solve_vjp_into(&base, &x_bar, 0.0, &mut spec_buf, &mut grad_amp)
        .expect("amp vjp");
    let eval_amp2 = |p: &[f64]| -> f64 {
        let mut s = vec![0.0; warm_plan.total_unknowns()];
        let st = warm_plan.solve_into(p, &mut s).expect("fd amp");
        assert!(st.converged);
        let c = s[u_vp as usize * k + 1];
        let si = s[u_vp as usize * k + 2];
        c * c + si * si
    };
    for (i, name) in names.iter().enumerate() {
        let fd = fd5(eval_amp2, &base, i, 1e-4);
        let scale = grad_amp[i].abs().max(fd.abs());
        assert!(scale > 0.0);
        let rel = (grad_amp[i] - fd).abs() / scale;
        println!(
            "  d|V1|^2/d{name:<7}: adj={:.10e} fd5={fd:.10e} rel={rel:.3e}",
            grad_amp[i]
        );
        assert!(rel < 1e-8, "d|V1|^2/d{name} rel={rel:.3e}");
    }

    // Sequential 16-pt V_tune varactor tuning sweep: V_tune up => reverse bias down (since V_vp ~ Vdd = 1.2) => C_j increases => f_osc increases as V_tune drops or rises?
    // Since Q_var is between vp (~1.2V) and v_tune (0.0..1.0V), increasing V_tune REDUCES reverse bias (V_vp - V_tune), INCREASING C_j, so f_osc strictly DECREASES and K_VCO < 0!
    let vtune_idx = names.iter().position(|s| s == "v_tune").unwrap();
    let n_pts = 16usize;
    let mut sweep_corners = Vec::with_capacity(n_pts * base.len());
    for i in 0..n_pts {
        let mut row = base.clone();
        row[vtune_idx] = 0.05 + 0.90 * (i as f64) / ((n_pts - 1) as f64);
        sweep_corners.extend_from_slice(&row);
    }
    let mut f_sweep = vec![0.0; n_pts];
    let mut g_sweep = vec![0.0; n_pts * base.len()];
    let ok = plan
        .solve_sweep_freq_grad_into(&sweep_corners, n_pts, &mut f_sweep, &mut g_sweep)
        .expect("sweep");
    assert_eq!(ok, n_pts);
    for i in 0..n_pts {
        let kvco = g_sweep[i * base.len() + vtune_idx];
        assert!(kvco < 0.0, "expected K_VCO < 0 at pt {i}, got {kvco}");
        if i > 0 {
            assert!(f_sweep[i] < f_sweep[i - 1], "f_osc not monotone decreasing");
        }
    }
}

fn check_ring_oscillator(stages: usize, f_hint: f64) {
    let (net, ref_u) = build_cmos_ring_osc(stages);
    let mut cfg = AutonomousHbConfig::new(f_hint, 9).with_phase_unknown(ref_u);
    cfg.startup = AutoStartup::TransientFft {
        t_stop: Some(25.0 / f_hint),
        n_steps: 4096,
        kick_node: Some(ref_u),
        kick_v: 50.0e-3,
    };
    cfg.abs_tol_i = 1e-12;
    cfg.abs_tol_v = 1e-11;

    let plan = AutonomousHbPlan::compile(&net, &cfg).expect("ring compile");
    let names = plan.param_names().to_vec();
    let base: Vec<f64> = names
        .iter()
        .map(|name| match name.as_str() {
            "vdd" => 1.8,
            "w_n" => 6.0e-6,
            "c_load" => 40.0e-15,
            other => panic!("unexpected {other}"),
        })
        .collect();

    let res = plan.solve_single(&base).expect("ring solve");
    assert!(
        res.converged && res.residual_inf < 1e-11,
        "{stages}-stage ring failed: conv={} res={:.3e}",
        res.converged,
        res.residual_inf
    );
    let k = plan.spectrum_len();
    assert!(res.spectrum[ref_u as usize * k + 2].abs() < 1e-14);
    assert!(res.spectrum[ref_u as usize * k + 1] > 0.2);

    let mut warm_cfg = cfg.clone();
    warm_cfg.startup = AutoStartup::Guess {
        f0_hz: res.f_osc_hz,
        x_init: res.spectrum.clone(),
    };
    let warm_plan = AutonomousHbPlan::compile(&net, &warm_cfg).expect("warm ring");
    let mut spec = vec![0.0; plan.total_unknowns()];
    let mut grads = vec![0.0; base.len()];
    warm_plan
        .solve_freq_grad_into(&base, &mut spec, &mut grads)
        .expect("ring freq grad");

    let eval_f = |p: &[f64]| -> f64 {
        let mut s = vec![0.0; warm_plan.total_unknowns()];
        let st = warm_plan.solve_into(p, &mut s).expect("ring fd");
        assert!(st.converged);
        st.f_osc_hz
    };
    for (i, name) in names.iter().enumerate() {
        let fd = fd5(eval_f, &base, i, 1e-4);
        let rel = (grads[i] - fd).abs() / grads[i].abs().max(fd.abs());
        println!(
            "  {stages}-stage ring df/d{name:<7}: adj={:.10e} fd5={fd:.10e} rel={rel:.3e}",
            grads[i]
        );
        assert!(rel < 1e-8, "{stages}-stage ring df/d{name} rel={rel:.3e}");
    }
}

#[test]
fn cmos_ring_oscillators_3_and_5_stage_pss_and_adjoints() {
    check_ring_oscillator(3, 450.0e6);
    check_ring_oscillator(5, 250.0e6);
}

#[test]
fn one_hundred_twenty_fet_hb_charge_templating_closure_under_half_second() {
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

        net.add_ekv_mos_values(out, prev, GND, GND, &nmos)
            .expect("nmos");
        net.add_ekv_mos_values(out, prev, vdd, vdd, &pmos)
            .expect("pmos");
        net.add_capacitor(out, GND, 10.0e-15);
        prev = out;
    }

    let t0 = Instant::now();
    let cfg = HbConfig::new(1.0e9, 3).with_linear_solver(HbLinearSolver::Gmres);
    let hb = HarmonicBalancePlan::compile(&net, &cfg).expect("120-fet hb");
    let elapsed = t0.elapsed().as_secs_f64();
    assert!(hb.has_templated_charge());
    println!("120-FET multi-flavor EKV HB compile: {elapsed:.3} s");
    #[cfg(not(debug_assertions))]
    assert!(
        elapsed < 0.5,
        "120-FET HB compile took {elapsed:.3} s (>= 0.5 s)"
    );
}
