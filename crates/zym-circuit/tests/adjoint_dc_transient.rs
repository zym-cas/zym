//! Temporary DC adjoint correctness probe (will grow into the full C7 suite).

use zym_circuit::{DcSolveConfig, NonlinearDcPlan, NonlinearNetlist, SimdMode, GND};

const VT: f64 = 0.025_852;

fn parametrized_diode() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let a = net.node("a");
    let p_vdd = net.param("vdd");
    let p_r = net.param("r");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    net.add_vsrc(vdd, GND, p_vdd);
    net.add_resistor(vdd, a, p_r);
    net.add_diode(a, GND, p_is, p_nvt).expect("diode");
    (net, a.0 as usize - 1)
}

#[test]
fn dc_vjp_matches_finite_differences() {
    let (net, probe) = parametrized_diode();
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let n = plan.unknowns();
    assert_eq!(plan.param_count(), 4);
    let cfg = DcSolveConfig {
        max_iters: 200,
        abs_tol_v: 1e-12,
        rel_tol_v: 1e-12,
        abs_tol_i: 1e-14,
        ..Default::default()
    };
    let base = [2.0, 500.0, 1e-13, 0.9 * VT];
    let dloss = [1.0];

    for mode in [SimdMode::Off, SimdMode::Avx2, SimdMode::Avx512] {
        if !mode.is_available() {
            continue;
        }
        let mut probes = [0.0f64];
        let mut grads = [0.0f64; 4];
        let r = plan
            .solve_batch_vjp_into(&base, &[probe], &dloss, &mut probes, &mut grads, &cfg, mode)
            .expect("vjp");
        assert_eq!(r.failed, 0, "{mode:?}: {r:?}");
        for (i, &p) in base.iter().enumerate() {
            let delta: f64 = 1e-4;
            let mut plus = base;
            let mut minus = base;
            plus[i] = p * delta.exp();
            minus[i] = p * (-delta).exp();
            let mut xp = vec![0.0; n];
            let mut xm = vec![0.0; n];
            let rp = plan
                .solve_batch_into(&plus, 1, &mut xp, &cfg, SimdMode::Off)
                .expect("plus");
            let rm = plan
                .solve_batch_into(&minus, 1, &mut xm, &cfg, SimdMode::Off)
                .expect("minus");
            let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
            println!(
                "  p{i} plus {:e} minus {:e} res {:e}/{:e} failed {}/{}",
                xp[probe], xm[probe], rp.max_residual, rm.max_residual, rp.failed, rm.failed
            );
            let rel = (grads[i] - fd).abs() / fd.abs().max(1e-12);
            println!(
                "{mode:?} p{i}: vjp {:e} fd {:e} rel {:e}",
                grads[i], fd, rel
            );
            assert!(rel < 1e-6, "{mode:?} param {i}: rel {rel:e}");
        }
        assert!(
            (probes[0] - plan.solve_single(&base, &cfg, SimdMode::Off).unwrap()[probe]).abs()
                < 1e-12
        );
        assert_eq!(n, 3);
    }

    let mut probes = [0.0f64];
    let mut sens = [0.0f64; 4];
    let r = plan
        .solve_batch_sensitivities_into(
            &base,
            &[probe],
            &mut probes,
            &mut sens,
            &cfg,
            SimdMode::Off,
        )
        .expect("sens");
    assert_eq!(r.failed, 0);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
        let xm = plan
            .solve_single(&minus, &cfg, SimdMode::Off)
            .expect("minus");
        let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
        let rel = (sens[i] - fd).abs() / fd.abs().max(1e-12);
        println!("sens p{i}: {:e} fd {:e} rel {:e}", sens[i], fd, rel);
        assert!(rel < 1e-6, "sens param {i}: rel {rel:e}");
    }
}

fn rc_net() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let p_v0 = net.param("v0");
    let p_r = net.param("r");
    let p_c = net.param("c");
    net.add_vsrc(vin, GND, p_v0);
    net.add_resistor(vin, out, p_r);
    net.add_capacitor(out, GND, p_c);
    (net, out.0 as usize - 1)
}

fn rc_loss(values: &[f64], n_steps: usize, w: &[f64]) -> f64 {
    let mut loss = 0.0;
    for (n, &coeff) in w.iter().enumerate().take(n_steps + 1) {
        loss += coeff * values[n];
    }
    loss
}

#[test]
fn transient_vjp_matches_fd_rc_all_methods_ics() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let (net, probe) = rc_net();
    let base = [1.0, 1000.0, 1e-9];
    let n_steps = 80usize;
    let h = 1e-8;
    let t_stop = h * n_steps as f64;
    let weights: Vec<f64> = (0..=n_steps)
        .map(|n| 1.0 / (1.0 + n as f64) + if n == 0 { 0.25 } else { 0.0 })
        .collect();

    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        for ic in [
            InitialCondition::Zero,
            InitialCondition::Explicit(vec![0.0, 0.0, 0.0]),
            InitialCondition::DcOp,
        ] {
            let cfg = TransientConfig {
                method,
                ic: ic.clone(),
                max_newton_iters: 60,
                abs_tol_v: 1e-13,
                rel_tol_v: 1e-13,
                abs_tol_i: 1e-15,
                ..Default::default()
            };
            let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
            let (values, stats) = plan
                .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("forward");
            assert_eq!(stats.failed, 0, "{method:?}/{ic:?}: {stats:?}");
            // Only the probe column: stride = n_steps+1.
            let loss = rc_loss(&values, n_steps, &weights);
            assert!(loss.is_finite());
            let dloss: Vec<f64> = weights.clone();
            let (probes, grads, vstats) = plan
                .solve_fixed_step_vjp(
                    &base,
                    t_stop,
                    n_steps,
                    &[probe],
                    &dloss,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("vjp");
            assert_eq!(vstats.failed, 0, "{method:?}/{ic:?}: {vstats:?}");
            for (n, &w) in weights.iter().enumerate() {
                assert!(
                    (probes[n] - values[n]).abs() < 1e-14,
                    "{method:?}/{ic:?} step {n}: probes {} vs {}",
                    probes[n],
                    values[n]
                );
                let _ = w;
            }
            for (i, &p) in base.iter().enumerate() {
                let delta: f64 = 1e-4;
                let mut plus = base;
                let mut minus = base;
                plus[i] = p * delta.exp();
                minus[i] = p * (-delta).exp();
                let (vp, rp) = plan
                    .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                    .expect("plus");
                let (vm, rm) = plan
                    .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                    .expect("minus");
                assert_eq!(rp.failed, 0);
                assert_eq!(rm.failed, 0);
                let fd = (rc_loss(&vp, n_steps, &weights) - rc_loss(&vm, n_steps, &weights))
                    / (2.0 * delta)
                    / p;
                let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
                let err = (grads[i] - fd).abs();
                let tol = 2e-6 * fd.abs().max(scale);
                println!(
                    "{method:?}/{ic:?} p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
                    grads[i], fd, err
                );
                assert!(
                    err <= tol,
                    "{method:?}/{ic:?} param {i}: err {err:e} > {tol:e}"
                );
            }
        }
    }
}

#[test]
fn transient_vjp_two_step_backward_euler() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};
    let (net, probe) = rc_net();
    let base = [1.0, 1000.0, 1e-9];
    let n_steps = 2usize;
    let h = 1e-8;
    let cfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::Zero,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let dloss = vec![0.0, 0.0, 0.5];
    let (probes, grads, stats) = plan
        .solve_fixed_step_vjp(&base, h, n_steps, &[probe], &dloss, &cfg, SimdMode::Off)
        .expect("vjp");
    assert_eq!(stats.failed, 0, "{stats:?}");
    assert!(probes.len() == 3);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let (vp, _) = plan
            .solve_fixed_step(&plus, 1, None, h, n_steps, &[probe], SimdMode::Off)
            .unwrap();
        let (vm, _) = plan
            .solve_fixed_step(&minus, 1, None, h, n_steps, &[probe], SimdMode::Off)
            .unwrap();
        let fd = 0.5 * (vp[2] - vm[2]) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
        assert!(err <= 2e-6 * fd.abs().max(scale), "p{i}: {err:e}");
    }
}

fn rlc_net() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let a = net.node("a");
    let b = net.node("b");
    let p_v0 = net.param("v0");
    let p_r = net.param("r");
    let p_l = net.param("l");
    let p_c = net.param("c");
    net.add_vsrc(vin, GND, p_v0);
    net.add_resistor(vin, a, p_r);
    net.add_inductor(a, b, p_l);
    net.add_capacitor(b, GND, p_c);
    (net, b.0 as usize - 1)
}

#[test]
fn transient_vjp_rlc_inductor_sign_all_methods() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let (net, probe) = rlc_net();
    let base = [1.0, 10.0, 1e-7, 1e-9];
    let n_steps = 120usize;
    let t_stop = 2e-7;
    let weights: Vec<f64> = (0..=n_steps)
        .map(|n| ((n * 37 % 101) as f64 + 1.0) * 0.01)
        .collect();

    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        for ic in [InitialCondition::Zero, InitialCondition::DcOp] {
            let cfg = TransientConfig {
                method,
                ic: ic.clone(),
                max_newton_iters: 80,
                abs_tol_v: 1e-13,
                rel_tol_v: 1e-13,
                abs_tol_i: 1e-15,
                ..Default::default()
            };
            let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
            let (values, stats) = plan
                .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("forward");
            assert_eq!(stats.failed, 0, "{method:?}/{ic:?}: {stats:?}");
            let loss_of =
                |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };
            let loss = loss_of(&values);
            assert!(loss.is_finite());
            let (probes, grads, vstats) = plan
                .solve_fixed_step_vjp(
                    &base,
                    t_stop,
                    n_steps,
                    &[probe],
                    &weights,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("vjp");
            assert_eq!(vstats.failed, 0, "{method:?}/{ic:?}: {vstats:?}");
            let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
            for (n, &value) in values.iter().enumerate() {
                assert!((probes[n] - value).abs() < 1e-13);
            }
            for (i, &p) in base.iter().enumerate() {
                let delta: f64 = 1e-4;
                let mut plus = base;
                let mut minus = base;
                plus[i] = p * delta.exp();
                minus[i] = p * (-delta).exp();
                let (vp, _) = plan
                    .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                    .expect("plus");
                let (vm, _) = plan
                    .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                    .expect("minus");
                let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
                let err = (grads[i] - fd).abs();
                let tol = 3e-6 * fd.abs().max(scale);
                println!(
                    "{method:?}/{ic:?} p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
                    grads[i], fd, err
                );
                assert!(
                    err <= tol,
                    "{method:?}/{ic:?} param {i}: err {err:e} > {tol:e}"
                );
            }
        }
    }
}

#[test]
fn transient_vjp_symbolic_waveform_expr() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};
    use zym_core::{FunKind, RegionKind};

    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let out = net.node("out");
    let s_v0 = net.param("v0");
    let s_tau = net.param("tau");
    let s_r = net.param("r");
    let s_c = net.param("c");
    let t_sym = net.time_symbol();
    let expr = {
        let arena = net.arena();
        let base = RegionKind::Base;
        let t = arena.intern_sym(base, t_sym);
        let v0 = arena.intern_sym(base, s_v0);
        let tau_inv = arena.pow(base, arena.intern_sym(base, s_tau), arena.int(base, -1));
        let neg_t_over_tau = arena.mul(base, &[arena.int(base, -1), t, tau_inv]);
        let envelope = arena.intern_fun(base, FunKind::Exp, &[neg_t_over_tau]);
        arena.mul(base, &[v0, envelope])
    };
    net.add_vsrc_waveform(
        src,
        GND,
        zym_circuit::Waveform::Expr {
            expr,
            time_sym: t_sym,
        },
    );
    net.add_resistor(src, out, s_r);
    net.add_capacitor(out, GND, s_c);
    let probe = out.0 as usize - 1;
    let base = [2.0, 3e-8, 200.0, 1e-10];
    let t_stop = 1e-7;
    let n_steps = 100usize;
    let weights: Vec<f64> = (0..=n_steps).map(|n| 1.0 + 0.01 * (n % 7) as f64).collect();
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 60,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let (_values, stats) = plan
        .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("forward");
    assert_eq!(stats.failed, 0, "{stats:?}");
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };
    let (_, grads, vstats) = plan
        .solve_fixed_step_vjp(
            &base,
            t_stop,
            n_steps,
            &[probe],
            &weights,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
    assert_eq!(vstats.failed, 0, "{vstats:?}");
    let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let (vp, _) = plan
            .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("plus");
        let (vm, _) = plan
            .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("minus");
        let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        let tol = 3e-6 * fd.abs().max(scale);
        println!(
            "expr p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
            grads[i], fd, err
        );
        assert!(err <= tol, "expr param {i}: err {err:e} > {tol:e}");
    }
}

#[test]
fn transient_vjp_diode_rectifier_all_methods() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let out = net.node("out");
    let p_r = net.param("r");
    let p_c = net.param("c");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    net.add_vsrc_sine(src, GND, 0.0, 1.0, 2e6, 0.0, 0.0, 0.0);
    net.add_resistor(src, out, p_r);
    net.add_diode(out, GND, p_is, p_nvt).expect("diode");
    net.add_capacitor(out, GND, p_c);
    let probe = out.0 as usize - 1;
    let base = [50.0, 1e-10, 1e-13, 0.9 * VT];
    let t_stop = 2e-6;
    let n_steps = 200usize;
    let weights: Vec<f64> = (0..=n_steps)
        .map(|n| 1.0 + 0.05 * (n % 11) as f64)
        .collect();
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };

    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        let cfg = TransientConfig {
            method,
            ic: InitialCondition::Zero,
            max_newton_iters: 80,
            abs_tol_v: 1e-13,
            rel_tol_v: 1e-13,
            abs_tol_i: 1e-15,
            ..Default::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
        let (values, stats) = plan
            .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("forward");
        assert_eq!(stats.failed, 0, "{method:?}: {stats:?}");
        let (_, grads, vstats) = plan
            .solve_fixed_step_vjp(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &weights,
                &cfg,
                SimdMode::Off,
            )
            .expect("vjp");
        assert_eq!(vstats.failed, 0, "{method:?}: {vstats:?}");
        let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
        for (i, &p) in base.iter().enumerate() {
            let delta: f64 = 1e-4;
            let mut plus = base;
            let mut minus = base;
            plus[i] = p * delta.exp();
            minus[i] = p * (-delta).exp();
            let (vp, rp) = plan
                .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("plus");
            let (vm, rm) = plan
                .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("minus");
            assert_eq!(rp.failed, 0);
            assert_eq!(rm.failed, 0);
            let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
            let err = (grads[i] - fd).abs();
            let tol = 3e-5 * fd.abs().max(scale);
            println!(
                "diode {method:?} p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
                grads[i], fd, err
            );
            assert!(
                err <= tol,
                "diode {method:?} param {i}: err {err:e} > {tol:e}"
            );
        }
        let _ = values;
    }
}

#[test]
fn transient_vjp_cmos_inverter_dcop() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let out = net.node("out");
    let p_vdd = net.param("vdd");
    let p_bn = net.param("beta_n");
    let p_bp = net.param("beta_p");
    let p_vthn = net.param("vth_n");
    let p_vthp = net.param("vth_p");
    let p_cl = net.param("c_load");
    net.add_vsrc(vdd, GND, p_vdd);
    net.add_vsrc_pulse(vin, GND, 0.0, 1.8, 1e-9, 1e-10, 1e-10, 5e-9, 20e-9);
    net.add_mosfet_smooth(out, vin, GND, p_bn, p_vthn, 0.02, 0.05)
        .expect("nmos");
    net.add_pmos_smooth(out, vin, vdd, p_bp, p_vthp, 0.02, 0.05)
        .expect("pmos");
    net.add_capacitor(out, GND, p_cl);
    let probe = out.0 as usize - 1;
    let base = [1.8, 1e-3, 4e-4, 0.45, 0.45, 1e-14];
    let t_stop = 8e-9;
    let n_steps = 160usize;
    let weights: Vec<f64> = (0..=n_steps).map(|n| 1.0 + 0.1 * (n % 5) as f64).collect();
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let (values, stats) = plan
        .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("forward");
    assert_eq!(stats.failed, 0, "{stats:?}");
    assert!(values[0] > 1.5, "initial out {}", values[0]);
    let (_, grads, vstats) = plan
        .solve_fixed_step_vjp(
            &base,
            t_stop,
            n_steps,
            &[probe],
            &weights,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
    assert_eq!(vstats.failed, 0, "{vstats:?}");
    let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let (vp, rp) = plan
            .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("plus");
        let (vm, rm) = plan
            .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("minus");
        assert_eq!(rp.failed, 0);
        assert_eq!(rm.failed, 0);
        let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        let tol = 5e-5 * fd.abs().max(scale);
        println!(
            "cmos p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
            grads[i], fd, err
        );
        assert!(err <= tol, "cmos param {i}: err {err:e} > {tol:e}");
    }
}

#[test]
fn transient_vjp_ring_oscillator_explicit() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let stages = 5usize;
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let p_vdd = net.param("vdd");
    let p_bn = net.param("beta_n");
    let p_bp = net.param("beta_p");
    let p_cl = net.param("c_load");
    net.add_vsrc(vdd, GND, p_vdd);
    let outputs: Vec<_> = (0..stages).map(|_| net.add_node()).collect();
    for stage in 0..stages {
        let input = if stage == 0 {
            outputs[stages - 1]
        } else {
            outputs[stage - 1]
        };
        let out = outputs[stage];
        net.add_mosfet_smooth(out, input, GND, p_bn, 0.45, 0.02, 0.05)
            .expect("nmos");
        net.add_pmos_smooth(out, input, vdd, p_bp, 0.45, 0.02, 0.05)
            .expect("pmos");
        net.add_capacitor(out, GND, p_cl);
    }
    let n = net.unknowns();
    let mut ic = vec![0.0f64; n];
    ic[outputs[0].0 as usize - 1] = 0.6;
    let probe = outputs[0].0 as usize - 1;
    let base = [1.8, 1e-3, 4e-4, 1e-13];
    let t_stop = 8e-9;
    let n_steps = 320usize;
    let weights: Vec<f64> = (0..=n_steps)
        .map(|n| 1.0 + 0.02 * (n % 13) as f64)
        .collect();
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };

    for method in [TransientMethod::Trapezoidal, TransientMethod::Bdf2] {
        let cfg = TransientConfig {
            method,
            ic: InitialCondition::Explicit(ic.clone()),
            max_newton_iters: 80,
            abs_tol_v: 1e-13,
            rel_tol_v: 1e-13,
            abs_tol_i: 1e-15,
            ..Default::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
        let (values, stats) = plan
            .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("forward");
        assert_eq!(stats.failed, 0, "{method:?}: {stats:?}");
        assert_eq!(stats.fallback_steps, 0, "{method:?}: {stats:?}");
        let (_, grads, vstats) = plan
            .solve_fixed_step_vjp(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &weights,
                &cfg,
                SimdMode::Off,
            )
            .expect("vjp");
        assert_eq!(vstats.failed, 0, "{method:?}: {vstats:?}");
        let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
        for (i, &p) in base.iter().enumerate() {
            let delta: f64 = 1e-5;
            let mut plus = base;
            let mut minus = base;
            plus[i] = p * delta.exp();
            minus[i] = p * (-delta).exp();
            let (vp, rp) = plan
                .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("plus");
            let (vm, rm) = plan
                .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("minus");
            assert_eq!(rp.failed, 0);
            assert_eq!(rm.failed, 0);
            let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
            let err = (grads[i] - fd).abs();
            let tol = 5e-5 * fd.abs().max(scale);
            println!(
                "ring {method:?} p{i}: vjp {:.8e} fd {:.8e} err {:.2e}",
                grads[i], fd, err
            );
            assert!(
                err <= tol,
                "ring {method:?} param {i}: err {err:e} > {tol:e}"
            );
        }
        let _ = values;
    }
}

#[test]
fn dc_adjoint_simd_parity_odd_corner_counts() {
    let (net, probe) = parametrized_diode();
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let cfg = DcSolveConfig::default();
    for &n_corners in &[1usize, 3, 4, 7, 8, 9, 17] {
        let mut corners = Vec::with_capacity(n_corners * 4);
        let mut dloss = Vec::with_capacity(n_corners);
        for i in 0..n_corners {
            let t = i as f64 / (n_corners.max(2) - 1) as f64;
            corners.extend_from_slice(&[
                1.5 + 1.5 * t,
                200.0 * (20.0f64).powf(t),
                1e-13 * (10.0f64).powf(t),
                VT * (0.85 + 0.3 * t),
            ]);
            dloss.push(1.0 + 0.1 * i as f64);
        }
        let mut ref_probes = vec![0.0; n_corners];
        let mut ref_grads = vec![0.0; n_corners * 4];
        plan.solve_batch_vjp_into(
            &corners,
            &[probe],
            &dloss,
            &mut ref_probes,
            &mut ref_grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("scalar vjp");
        let mut ref_sens = vec![0.0; n_corners * 4];
        plan.solve_batch_sensitivities_into(
            &corners,
            &[probe],
            &mut ref_probes,
            &mut ref_sens,
            &cfg,
            SimdMode::Off,
        )
        .expect("scalar sens");
        for mode in [SimdMode::Avx2, SimdMode::Avx512] {
            if !mode.is_available() {
                continue;
            }
            let mut probes = vec![0.0; n_corners];
            let mut grads = vec![0.0; n_corners * 4];
            plan.solve_batch_vjp_into(
                &corners,
                &[probe],
                &dloss,
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("simd vjp");
            let mut sens = vec![0.0; n_corners * 4];
            plan.solve_batch_sensitivities_into(
                &corners,
                &[probe],
                &mut probes,
                &mut sens,
                &cfg,
                mode,
            )
            .expect("simd sens");
            for i in 0..n_corners * 4 {
                let gerr = (grads[i] - ref_grads[i]).abs();
                let gscale = ref_grads[i].abs().max(1.0);
                assert!(
                    gerr <= 1e-10 * gscale,
                    "{mode:?} n={n_corners} grad[{i}] {} vs {} err {gerr:e}",
                    grads[i],
                    ref_grads[i]
                );
                let serr = (sens[i] - ref_sens[i]).abs();
                let sscale = ref_sens[i].abs().max(1.0);
                assert!(
                    serr <= 1e-10 * sscale,
                    "{mode:?} n={n_corners} sens[{i}] {} vs {} err {serr:e}",
                    sens[i],
                    ref_sens[i]
                );
            }
            for i in 0..n_corners {
                assert!((probes[i] - ref_probes[i]).abs() < 1e-11);
            }
        }
    }
}

#[test]
fn transient_vjp_simd_parity_odd_corner_counts() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let (net, probe) = rc_net();
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::Zero,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let n_steps = 40usize;
    let t_stop = 4e-7;
    let stride = n_steps + 1;
    for &n_corners in &[1usize, 3, 4, 7, 8, 9, 17] {
        let mut corners = Vec::with_capacity(n_corners * 3);
        let mut dloss = Vec::with_capacity(n_corners * stride);
        for i in 0..n_corners {
            let t = i as f64 / (n_corners.max(2) - 1) as f64;
            corners.extend_from_slice(&[
                1.0 + 0.2 * t,
                500.0 * (4.0f64).powf(t),
                1e-9 * (4.0f64).powf(t),
            ]);
            for n in 0..=n_steps {
                dloss.push(0.01 * (1 + (i + n) % 7) as f64);
            }
        }
        let mut ref_probes = vec![0.0; n_corners * stride];
        let mut ref_grads = vec![0.0; n_corners * 3];
        plan.solve_fixed_step_vjp_into(
            &corners,
            t_stop,
            n_steps,
            &[probe],
            &dloss,
            &mut ref_probes,
            &mut ref_grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("scalar vjp");
        for mode in [SimdMode::Avx2, SimdMode::Avx512] {
            if !mode.is_available() {
                continue;
            }
            let mut probes = vec![0.0; n_corners * stride];
            let mut grads = vec![0.0; n_corners * 3];
            plan.solve_fixed_step_vjp_into(
                &corners,
                t_stop,
                n_steps,
                &[probe],
                &dloss,
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("simd vjp");
            for i in 0..n_corners * 3 {
                let err = (grads[i] - ref_grads[i]).abs();
                let scale = ref_grads[i].abs().max(1.0);
                assert!(
                    err <= 1e-10 * scale,
                    "{mode:?} n={n_corners} grad[{i}] {} vs {} err {err:e}",
                    grads[i],
                    ref_grads[i]
                );
            }
            for i in 0..n_corners * stride {
                assert!(
                    (probes[i] - ref_probes[i]).abs() < 1e-11,
                    "{mode:?} n={n_corners} probe[{i}]"
                );
            }
        }
    }
}

#[test]
fn differentiable_cmos_sizing_demo() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let sw = net.node("sw");
    let out = net.node("out");
    let p_r = net.param("r");
    let p_c = net.param("c");
    let p_bn = net.param("beta_n");
    let p_bp = net.param("beta_p");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_pulse(vin, GND, 0.0, 1.8, 0.5e-9, 50e-12, 50e-12, 2e-9, 8e-9);
    net.add_mosfet_smooth(sw, vin, GND, p_bn, 0.45, 0.02, 0.05)
        .expect("nmos");
    net.add_pmos_smooth(sw, vin, vdd, p_bp, 0.45, 0.02, 0.05)
        .expect("pmos");
    net.add_resistor(sw, out, p_r);
    net.add_capacitor(out, GND, p_c);
    let probe = out.0 as usize - 1;
    let t_stop = 4e-9;
    let n_steps = 80usize;
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 60,
        abs_tol_v: 1e-12,
        rel_tol_v: 1e-12,
        abs_tol_i: 1e-14,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");

    let golden = [220.0, 2.2e-14, 1.2e-3, 5.0e-4];
    let (target, tstats) = plan
        .solve_fixed_step(&golden, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("target");
    assert_eq!(tstats.failed, 0, "target: {tstats:?}");
    let stride = n_steps + 1;

    // Optimise in log-parameter space so every iterate stays physical.
    let mut logp = [
        400.0f64.ln(),
        1.0e-14f64.ln(),
        5.0e-4f64.ln(),
        1.0e-3f64.ln(),
    ];
    let mut m = [0.0f64; 4];
    let mut v = [0.0f64; 4];
    let beta1 = 0.9;
    let beta2 = 0.999;
    let eps = 1e-8;
    let lr = 0.08;
    let mut history = Vec::new();
    let mut grads = vec![0.0f64; 4];
    let mut probes = vec![0.0f64; stride];
    let mut dloss = vec![0.0f64; stride];
    for iter in 0..40usize {
        let params = [logp[0].exp(), logp[1].exp(), logp[2].exp(), logp[3].exp()];
        let (values, stats) = plan
            .solve_fixed_step(&params, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("forward");
        assert_eq!(stats.failed, 0, "iter {iter}: {stats:?}");
        let mut loss = 0.0;
        for n in 0..stride {
            let diff = values[n] - target[n];
            loss += diff * diff;
            dloss[n] = 2.0 * diff / stride as f64;
        }
        loss /= stride as f64;
        history.push(loss);
        let vstats = plan
            .solve_fixed_step_vjp_into(
                &params,
                t_stop,
                n_steps,
                &[probe],
                &dloss,
                &mut probes,
                &mut grads,
                &cfg,
                SimdMode::Off,
            )
            .expect("vjp");
        assert_eq!(vstats.failed, 0, "iter {iter}: {vstats:?}");
        // Chain rule from p to log(p).
        let t = iter as f64 + 1.0;
        for j in 0..4 {
            let g = grads[j] * params[j];
            m[j] = beta1 * m[j] + (1.0 - beta1) * g;
            v[j] = beta2 * v[j] + (1.0 - beta2) * g * g;
            let mhat = m[j] / (1.0 - beta1.powf(t));
            let vhat = v[j] / (1.0 - beta2.powf(t));
            logp[j] -= lr * mhat / (vhat.sqrt() + eps);
        }
    }
    let initial = history[0];
    let final_loss = *history.last().unwrap();
    println!(
        "sizing loss {initial:.6e} -> {final_loss:.6e} ({:.1}x) params {:?}",
        initial / final_loss,
        [logp[0].exp(), logp[1].exp(), logp[2].exp(), logp[3].exp()]
    );
    for (i, &l) in history.iter().enumerate() {
        if i % 5 == 0 || i + 1 == history.len() {
            println!("  iter {i:2}: {l:.6e}");
        }
    }
    assert!(
        initial / final_loss > 100.0,
        "loss only dropped {:.2}x ({initial:e} -> {final_loss:e})",
        initial / final_loss
    );
}

#[test]
fn dc_vjp_cmos_inverter_and_ten_stage_chain() {
    use zym_circuit::GND;

    // --- single CMOS inverter ---
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let out = net.node("out");
    let p_vdd = net.param("vdd");
    let p_vin = net.param("vin0");
    let p_bn = net.param("beta_n");
    let p_vthn = net.param("vth_n");
    let p_bp = net.param("beta_p");
    let p_vthp = net.param("vth_p");
    net.add_vsrc(vdd, GND, p_vdd);
    net.add_vsrc(vin, GND, p_vin);
    net.add_mosfet_smooth(out, vin, GND, p_bn, p_vthn, 0.02, 0.05)
        .expect("nmos");
    net.add_pmos_smooth(out, vin, vdd, p_bp, p_vthp, 0.02, 0.05)
        .expect("pmos");
    let probe = out.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("inverter plan");
    let cfg = DcSolveConfig {
        max_iters: 100,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let base = [1.8, 0.9, 1e-3, 0.45, 4e-4, 0.45];
    let dloss = [1.0];
    let mut probes = [0.0f64];
    let mut grads = [0.0f64; 6];
    let res = plan
        .solve_batch_vjp_into(
            &base,
            &[probe],
            &dloss,
            &mut probes,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("inverter vjp");
    assert_eq!(res.failed, 0, "{res:?}");
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
        let xm = plan
            .solve_single(&minus, &cfg, SimdMode::Off)
            .expect("minus");
        let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
        assert!(err <= 3e-6 * fd.abs().max(scale), "inv p{i}: {err:e}");
    }

    // --- 10-stage CMOS analog chain ---
    let stages = 10usize;
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let p_vdd = net.param("vdd");
    let p_vin = net.param("vin0");
    net.add_vsrc(vdd, GND, p_vdd);
    net.add_vsrc(vin, GND, p_vin);
    let mut prev = vin;
    for stage in 0..stages {
        let node = net.add_node();
        let bn = net.param(&format!("bn{stage}"));
        let bp = net.param(&format!("bp{stage}"));
        net.add_mosfet_smooth(node, prev, GND, bn, 0.45, 0.02, 0.05)
            .expect("nmos");
        net.add_pmos_smooth(node, prev, vdd, bp, 0.45, 0.02, 0.05)
            .expect("pmos");
        prev = node;
    }
    let probe = prev.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("chain plan");
    let n_params = plan.param_count();
    assert_eq!(n_params, 22);
    let mut base = vec![1.8, 0.9];
    for _ in 0..stages {
        base.push(1e-3);
        base.push(4e-4);
    }
    let mut probes = [0.0f64];
    let mut grads = vec![0.0f64; n_params];
    let res = plan
        .solve_batch_vjp_into(
            &base,
            &[probe],
            &dloss,
            &mut probes,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("chain vjp");
    assert_eq!(res.failed, 0, "{res:?}");
    let mut sens = vec![0.0f64; n_params];
    let res = plan
        .solve_batch_sensitivities_into(
            &base,
            &[probe],
            &mut probes,
            &mut sens,
            &cfg,
            SimdMode::Off,
        )
        .expect("chain sens");
    assert_eq!(res.failed, 0, "{res:?}");
    let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
    for i in 0..n_params {
        let delta: f64 = 1e-4;
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus[i] *= delta.exp();
        minus[i] *= (-delta).exp();
        let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
        let xm = plan
            .solve_single(&minus, &cfg, SimdMode::Off)
            .expect("minus");
        let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / base[i];
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 3e-6 * fd.abs().max(scale),
            "chain vjp p{i}: err {err:e} fd {fd:e}"
        );
        let err = (sens[i] - fd).abs();
        assert!(
            err <= 3e-6 * fd.abs().max(scale),
            "chain sens p{i}: err {err:e} fd {fd:e}"
        );
    }
}

#[test]
fn dc_vjp_bjt_is_and_bf() {
    use zym_circuit::GND;

    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let vin = net.node("vin");
    let vout = net.node("vout");
    let p_vin = net.param("vin0");
    let p_is = net.param("is");
    let p_bf = net.param("bf");
    net.add_vsrc(vcc, GND, 5.0);
    net.add_vsrc(vin, GND, p_vin);
    net.add_resistor(vcc, vout, 2000.0);
    net.add_bjt_ebers_moll(vout, vin, GND, p_is, p_bf, 1.0, VT)
        .expect("bjt");
    let probe = vout.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("bjt plan");
    let cfg = DcSolveConfig::default();
    let base = [0.65, 1e-15, 100.0];
    let dloss = [1.0];
    let mut probes = [0.0f64];
    let mut grads = [0.0f64; 3];
    let res = plan
        .solve_batch_vjp_into(
            &base,
            &[probe],
            &dloss,
            &mut probes,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("bjt vjp");
    assert_eq!(res.failed, 0, "{res:?}");
    let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
        let xm = plan
            .solve_single(&minus, &cfg, SimdMode::Off)
            .expect("minus");
        let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 3e-6 * fd.abs().max(scale),
            "bjt p{i}: err {err:e} fd {fd:e}"
        );
    }
}

#[test]
fn transient_vjp_explicit_per_corner_ic() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let (net, probe) = rc_net();
    let n_corners = 3usize;
    let n = net.unknowns();
    let mut ic = vec![0.0f64; n_corners * n];
    for corner in 0..n_corners {
        ic[corner * n + probe] = 0.2 + 0.3 * corner as f64;
    }
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::Explicit(ic),
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let n_steps = 20usize;
    let stride = n_steps + 1;
    let t_stop = 2e-7;
    let mut corners = Vec::new();
    for i in 0..n_corners {
        corners.extend_from_slice(&[1.0, 800.0 + 100.0 * i as f64, 1e-9]);
    }
    let mut dloss = vec![0.0f64; n_corners * stride];
    for i in 0..dloss.len() {
        dloss[i] = 0.01 * (1 + i % 3) as f64;
    }
    let mut ref_probes = vec![0.0f64; n_corners * stride];
    let mut ref_grads = vec![0.0f64; n_corners * 3];
    plan.solve_fixed_step_vjp_into(
        &corners,
        t_stop,
        n_steps,
        &[probe],
        &dloss,
        &mut ref_probes,
        &mut ref_grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("scalar vjp");
    for corner in 0..n_corners {
        assert!(
            (ref_probes[corner * stride] - (0.2 + 0.3 * corner as f64)).abs() < 1e-14,
            "explicit step-0 probe corner {corner}: {}",
            ref_probes[corner * stride]
        );
    }
    for mode in [SimdMode::Avx2, SimdMode::Avx512] {
        if !mode.is_available() {
            continue;
        }
        let mut probes = vec![0.0f64; n_corners * stride];
        let mut grads = vec![0.0f64; n_corners * 3];
        plan.solve_fixed_step_vjp_into(
            &corners,
            t_stop,
            n_steps,
            &[probe],
            &dloss,
            &mut probes,
            &mut grads,
            &cfg,
            mode,
        )
        .expect("simd vjp");
        for i in 0..n_corners * 3 {
            let scale = ref_grads[i].abs().max(1.0);
            assert!(
                (grads[i] - ref_grads[i]).abs() <= 1e-10 * scale,
                "{mode:?} explicit grad[{i}]: {} vs {}",
                grads[i],
                ref_grads[i]
            );
        }
        for i in 0..n_corners * stride {
            assert!((probes[i] - ref_probes[i]).abs() < 1e-11);
        }
    }
}

#[test]
fn transient_vjp_bjt_is_and_bf() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let vin = net.node("vin");
    let vout = net.node("vout");
    let p_r = net.param("r");
    let p_is = net.param("is");
    let p_bf = net.param("bf");
    net.add_vsrc(vcc, GND, 5.0);
    net.add_vsrc_pulse(vin, GND, 0.0, 0.7, 1e-9, 1e-10, 1e-10, 10e-9, 40e-9);
    net.add_resistor(vcc, vout, p_r);
    net.add_bjt_ebers_moll(vout, vin, GND, p_is, p_bf, 1.0, VT)
        .expect("bjt");
    let probe = vout.0 as usize - 1;
    let base = [2000.0, 1e-15, 100.0];
    let t_stop = 4e-9;
    let n_steps = 80usize;
    let stride = n_steps + 1;
    let weights: Vec<f64> = (0..=n_steps).map(|n| 1.0 + 0.02 * (n % 9) as f64).collect();
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let (values, stats) = plan
        .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("forward");
    assert_eq!(stats.failed, 0, "{stats:?}");
    let (_, grads, vstats) = plan
        .solve_fixed_step_vjp(
            &base,
            t_stop,
            n_steps,
            &[probe],
            &weights,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
    assert_eq!(vstats.failed, 0, "{vstats:?}");
    let scale = grads.iter().fold(0.0f64, |a, &g| a.max(g.abs())).max(1e-9);
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let (vp, rp) = plan
            .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("plus");
        let (vm, rm) = plan
            .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("minus");
        assert_eq!(rp.failed, 0);
        assert_eq!(rm.failed, 0);
        let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 3e-6 * fd.abs().max(scale),
            "bjt transient p{i}: err {err:e} fd {fd:e}"
        );
    }
    let _ = values;
    let _ = stride;
}

#[test]
fn transient_mse_vjp_matches_manual_loss_and_vjp() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let (net, probe) = rc_net();
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::Zero,
        max_newton_iters: 60,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    let base = [1.0, 1000.0, 1e-9];
    let n_steps = 60usize;
    let stride = n_steps + 1;
    let t_stop = 6e-7;
    let (values, _) = plan
        .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("forward");
    let target: Vec<f64> = values
        .iter()
        .enumerate()
        .map(|(i, v)| v - 0.01 * ((i % 5) as f64 - 2.0))
        .collect();
    let n = stride as f64;
    let mut dloss = vec![0.0; stride];
    let mut loss = 0.0;
    for i in 0..stride {
        let diff = values[i] - target[i];
        loss += diff * diff;
        dloss[i] = 2.0 * diff / n;
    }
    loss /= n;
    let mut manual_probes = vec![0.0; stride];
    let mut manual_grads = vec![0.0; 3];
    plan.solve_fixed_step_vjp_into(
        &base,
        t_stop,
        n_steps,
        &[probe],
        &dloss,
        &mut manual_probes,
        &mut manual_grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("manual vjp");

    for mode in [SimdMode::Off, SimdMode::Avx2, SimdMode::Avx512] {
        if !mode.is_available() {
            continue;
        }
        let mut mse_loss = [0.0f64];
        let mut probes = vec![0.0; stride];
        let mut grads = vec![0.0; 3];
        let stats = plan
            .solve_fixed_step_mse_vjp_into(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &target,
                &mut mse_loss,
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("mse vjp");
        assert_eq!(stats.failed, 0, "{mode:?}: {stats:?}");
        assert!((mse_loss[0] - loss).abs() < 1e-14);
        for i in 0..stride {
            assert!((probes[i] - manual_probes[i]).abs() < 1e-13);
        }
        for i in 0..3 {
            let scale = manual_grads[i].abs().max(1.0);
            assert!(
                (grads[i] - manual_grads[i]).abs() <= 1e-11 * scale,
                "{mode:?} grad[{i}]: {} vs {}",
                grads[i],
                manual_grads[i]
            );
        }
    }
}

#[test]
fn dc_vjp_multiple_params_on_one_resistor_device() {
    use zym_core::RegionKind;

    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let a = net.node("a");
    let p_g0 = net.param("g0");
    let p_g1 = net.param("g1");
    net.add_vsrc(vdd, GND, 1.0);
    net.add_resistor(vdd, a, 1000.0);
    let expr = {
        let arena = net.arena();
        let base = RegionKind::Base;
        let g0 = arena.intern_sym(base, p_g0);
        let g1 = arena.intern_sym(base, p_g1);
        let v = arena.intern_sym(base, net.port_symbol(0));
        // I = (g0 * g1) * v: a two-parameter resistive element with
        // conductance g0*g1 between node `a` and ground.
        arena.mul(base, &[g0, g1, v])
    };
    net.add_nonlinear_current(a, GND, &[(a, GND)], expr);
    let probe = a.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let cfg = DcSolveConfig::default();
    let base = [0.01, 0.02];
    let mut probes = [0.0f64];
    let mut grads = [0.0f64; 2];
    let res = plan
        .solve_batch_vjp_into(
            &base,
            &[probe],
            &[1.0],
            &mut probes,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
    assert_eq!(res.failed, 0, "{res:?}");
    for (i, &p) in base.iter().enumerate() {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = p * delta.exp();
        minus[i] = p * (-delta).exp();
        let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
        let xm = plan
            .solve_single(&minus, &cfg, SimdMode::Off)
            .expect("minus");
        let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
        let scale = grads
            .iter()
            .fold(0.0f64, |acc, &g| acc.max(g.abs()))
            .max(1e-9);
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 2e-6 * fd.abs().max(scale),
            "param {i}: vjp {} fd {fd} err {err:e}",
            grads[i]
        );
    }
}

fn product_expr(
    net: &NonlinearNetlist,
    a: zym_core::SymbolId,
    b: zym_core::SymbolId,
) -> zym_core::ExprId {
    use zym_core::RegionKind;
    let arena = net.arena();
    let base = RegionKind::Base;
    let sa = arena.intern_sym(base, a);
    let sb = arena.intern_sym(base, b);
    arena.mul(base, &[sa, sb])
}

#[test]
fn dc_vjp_multi_parameter_resistor_element() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let a = net.node("a");
    let p0 = net.param("r0");
    let p1 = net.param("r1");
    net.add_vsrc(vdd, GND, 1.0);
    let expr = product_expr(&net, p0, p1);
    net.add_resistor(vdd, a, zym_circuit::ElemValue::Expr(expr));
    net.add_resistor(a, GND, 1000.0);
    let probe = a.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let cfg = DcSolveConfig::default();
    let base = [500.0, 2.0];
    let mut reference: Option<(f64, [f64; 2])> = None;
    for mode in [SimdMode::Off, SimdMode::Avx2, SimdMode::Avx512] {
        if !mode.is_available() {
            continue;
        }
        let mut probes = [0.0f64];
        let mut grads = [0.0f64; 2];
        let res = plan
            .solve_batch_vjp_into(&base, &[probe], &[1.0], &mut probes, &mut grads, &cfg, mode)
            .expect("vjp");
        assert_eq!(res.failed, 0, "{mode:?}");
        if let Some((ref_probe, ref_grads)) = reference {
            assert!((probes[0] - ref_probe).abs() < 1e-12);
            for i in 0..2 {
                let scale = ref_grads[i].abs().max(1.0);
                assert!(
                    (grads[i] - ref_grads[i]).abs() <= 1e-10 * scale,
                    "{mode:?} grad[{i}] {} vs {}",
                    grads[i],
                    ref_grads[i]
                );
            }
        } else {
            reference = Some((probes[0], grads));
        }
        for (i, &p) in base.iter().enumerate() {
            let delta: f64 = 1e-4;
            let mut plus = base;
            let mut minus = base;
            plus[i] = p * delta.exp();
            minus[i] = p * (-delta).exp();
            let xp = plan.solve_single(&plus, &cfg, SimdMode::Off).expect("plus");
            let xm = plan
                .solve_single(&minus, &cfg, SimdMode::Off)
                .expect("minus");
            let fd = (xp[probe] - xm[probe]) / (2.0 * delta) / p;
            let scale = grads
                .iter()
                .fold(0.0f64, |acc, &g| acc.max(g.abs()))
                .max(1e-9);
            assert!(
                (grads[i] - fd).abs() <= 2e-6 * fd.abs().max(scale),
                "{mode:?} param {i}: vjp {} fd {fd}",
                grads[i]
            );
        }
    }
}

#[test]
fn transient_vjp_multi_parameter_rlc_elements() {
    use zym_circuit::{InitialCondition, NonlinearTransientPlan, TransientConfig, TransientMethod};

    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let a = net.node("a");
    let b = net.node("b");
    let r0 = net.param("r0");
    let r1 = net.param("r1");
    let l0 = net.param("l0");
    let l1 = net.param("l1");
    let c0 = net.param("c0");
    let c1 = net.param("c1");
    net.add_vsrc(src, GND, 1.0);
    let rexpr = product_expr(&net, r0, r1);
    let lexpr = {
        let arena = net.arena();
        let base = zym_core::RegionKind::Base;
        let sa = arena.intern_sym(base, l0);
        let sb = arena.intern_sym(base, l1);
        arena.mul(base, &[sa, sb])
    };
    let cexpr = {
        let arena = net.arena();
        let base = zym_core::RegionKind::Base;
        let sa = arena.intern_sym(base, c0);
        let sb = arena.intern_sym(base, c1);
        arena.mul(base, &[sa, sb])
    };
    net.add_resistor(src, a, zym_circuit::ElemValue::Expr(rexpr));
    net.add_inductor(a, b, zym_circuit::ElemValue::Expr(lexpr));
    net.add_capacitor(b, GND, zym_circuit::ElemValue::Expr(cexpr));
    let probe = b.0 as usize - 1;
    let base = [5.0, 2.0, 1e-4, 1e-3, 2e-10, 5.0];
    let t_stop = 2e-7;
    let n_steps = 100usize;
    let weights: Vec<f64> = (0..=n_steps).map(|n| 1.0 + 0.01 * (n % 7) as f64).collect();
    let loss_of = |v: &[f64]| -> f64 { v.iter().zip(weights.iter()).map(|(x, w)| x * w).sum() };
    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        let cfg = TransientConfig {
            method,
            ic: InitialCondition::Zero,
            max_newton_iters: 80,
            abs_tol_v: 1e-13,
            rel_tol_v: 1e-13,
            abs_tol_i: 1e-15,
            ..Default::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
        let (values, stats) = plan
            .solve_fixed_step(&base, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
            .expect("forward");
        assert_eq!(stats.failed, 0, "{method:?}: {stats:?}");
        let (_, grads, vstats) = plan
            .solve_fixed_step_vjp(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &weights,
                &cfg,
                SimdMode::Off,
            )
            .expect("vjp");
        assert_eq!(vstats.failed, 0, "{method:?}: {vstats:?}");
        let scale = grads
            .iter()
            .fold(0.0f64, |acc, &g| acc.max(g.abs()))
            .max(1e-9);
        for (i, &p) in base.iter().enumerate() {
            let delta: f64 = 1e-4;
            let mut plus = base;
            let mut minus = base;
            plus[i] = p * delta.exp();
            minus[i] = p * (-delta).exp();
            let (vp, rp) = plan
                .solve_fixed_step(&plus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("plus");
            let (vm, rm) = plan
                .solve_fixed_step(&minus, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
                .expect("minus");
            assert_eq!(rp.failed, 0);
            assert_eq!(rm.failed, 0);
            let fd = (loss_of(&vp) - loss_of(&vm)) / (2.0 * delta) / p;
            let err = (grads[i] - fd).abs();
            assert!(
                err <= 5e-5 * fd.abs().max(scale),
                "{method:?} param {i}: vjp {} fd {fd} err {err:e}",
                grads[i]
            );
        }
        let _ = values;
    }
}
