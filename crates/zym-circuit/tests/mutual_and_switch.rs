//! Batch C12: mutual inductance `K` and smooth switch `S` correctness.

use zym_circuit::{
    solve_semi_symbolic, transfer_function, AcPlanConfig, Netlist, NodeId, SparseAcPlan,
    SymbolicSolveConfig, GND,
};
use zym_core::{Arena, ExprId, RegionKind};

const B: RegionKind = RegionKind::Base;

fn number(arena: &Arena, value: f64) -> ExprId {
    let (num, den) = zym_circuit::netlist::rationalize_f64(value).unwrap();
    arena.rat(B, num as i64, den as i64)
}

#[test]
fn symbolic_transformer_open_circuit_ratio() {
    let arena = Arena::new(2);
    let k = arena.symbol("k");
    let mut net2 = Netlist::new();
    let vin = net2.node("vin");
    let out2 = net2.node("out");
    let a = net2.add_inductor(vin, GND, arena.symbol("L1"));
    let b = net2.add_inductor(out2, GND, arena.symbol("L2"));
    net2.add_vsrc(vin, GND, 1i64);
    net2.add_resistor(out2, GND, arena.symbol("RL"));
    net2.add_mutual_inductance(a, b, k).unwrap();

    let s = arena.symbol("s");
    let h = transfer_function(
        &arena,
        &net2,
        out2,
        GND,
        s,
        ExprId::ONE,
        SymbolicSolveConfig::default(),
    )
    .unwrap();
    let values = [
        ("s", 1000.0),
        ("L1", 1e-3),
        ("L2", 4e-3),
        ("RL", 1e12),
        ("k", 0.5),
    ];
    let mut pairs = Vec::new();
    for (name, value) in values {
        let sym = arena.symbol(name);
        pairs.push((sym, number(&arena, value)));
    }
    let substituted = zym_rules::subs(&arena, h.expr, &pairs);
    let got = zym_jit::eval_f64(&arena, substituted).unwrap();
    // Open-circuit ideal transformer: V2/V1 = k*sqrt(L2/L1) = 1.0.
    assert!((got - 1.0).abs() < 1e-9, "H = {got}");
    let _ = out2;
}

#[test]
fn sparse_ac_transformer_ratio_and_semi_symbolic() {
    let mut net = Netlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let l1 = net.add_inductor(vin, GND, 1e-3);
    let l2 = net.add_inductor(out, GND, 4e-3);
    net.add_vsrc(vin, GND, 1i64);
    net.add_resistor(out, GND, 1e12);
    net.add_mutual_inductance(l1, l2, 0.5).unwrap();
    let plan = SparseAcPlan::compile(&net, AcPlanConfig::new(out, GND)).unwrap();
    for &f in &[10.0f64, 1e3, 1e6] {
        let h = plan.solve_omega(std::f64::consts::TAU * f).unwrap();
        // R is large: |H| ~= k*sqrt(L2/L1) = 1.
        assert!((h[0] - 1.0).abs() < 1e-6, "re {} im {}", h[0], h[1]);
        assert!(h[1].abs() < 1e-6, "im {}", h[1]);
    }
    // Semi-symbolic must agree on the same numeric netlist.
    let arena = Arena::new(2);
    let transfer = solve_semi_symbolic(&arena, &net, out, GND).unwrap();
    assert!(transfer.order() >= 1);
    // At low frequency the exact transfer tends to k*sqrt(L2/L1).
    let s = [0.0, 1e-3];
    let mut num = [0.0, 0.0];
    let mut den = [0.0, 0.0];
    for coeff in transfer.numer.iter().rev() {
        let v: f64 = coeff.to_string().parse().unwrap();
        num = [
            num[0] * s[0] - num[1] * s[1] + v,
            num[0] * s[1] + num[1] * s[0],
        ];
    }
    for coeff in transfer.denom.iter().rev() {
        let v: f64 = coeff.to_string().parse().unwrap();
        den = [
            den[0] * s[0] - den[1] * s[1] + v,
            den[0] * s[1] + den[1] * s[0],
        ];
    }
    let d = den[0] * den[0] + den[1] * den[1];
    let re = (num[0] * den[0] + num[1] * den[1]) / d;
    assert!((re - 1.0).abs() < 1e-6, "H(0.001j) re {re}");
}

#[test]
fn mutual_spd_validation() {
    let mut net = Netlist::new();
    let a = net.add_inductor(NodeId(1), GND, 1.0);
    let b = net.add_inductor(NodeId(2), GND, 1.0);
    let c = net.add_inductor(NodeId(3), GND, 1.0);
    assert!(net.add_mutual_inductance(a, a, 0.5).is_err());
    assert!(net.add_mutual_inductance(a, b, 1.0).is_err());
    assert!(net.add_mutual_inductance(a, b, -1.0).is_err());
    net.add_mutual_inductance(a, b, 0.9).unwrap();
    assert!(net.add_mutual_inductance(b, a, 0.5).is_err());
    // Three-winding matrix with k_ab = k_ac = k_bc = 0.9 is not SPD.
    assert!(net.add_mutual_inductance(a, c, 0.9).is_err());
    assert!(net.add_mutual_inductance(b, c, 0.9).is_err());
}

fn fd5(mut f: impl FnMut(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x - 2.0 * h) - 8.0 * f(x - h) + 8.0 * f(x + h) - f(x + 2.0 * h)) / (12.0 * h)
}

#[test]
fn transformer_transient_adjoint_matches_five_point_fd() {
    use zym_circuit::{
        InitialCondition, NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod,
    };
    let mut net = zym_circuit::NonlinearNetlist::new();
    let vin = net.node("vin");
    let p = net.node("p");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    let rl = net.param("RL");
    net.add_vsrc_sine(vin, GND, 0.0, 1.0, 1e5, 0.0, 0.0, 0.0);
    net.add_resistor(vin, p, 50.0);
    let a = net.add_inductor(p, GND, zym_circuit::ElemValue::Sym(l1));
    let b = net.add_inductor(s, GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, b, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, GND, zym_circuit::ElemValue::Sym(rl));
    net.add_diode(s, GND, 1e-14, 0.025_864_8).unwrap();
    let base = [0.95, 1e-3, 4e-3, 1e3];
    let tstop = 2e-5;
    let n_steps = 200;
    let probe = [s.0 as usize - 1];
    let ics = [
        InitialCondition::DcOp,
        InitialCondition::Zero,
        InitialCondition::Explicit(vec![0.0; net.unknowns()]),
    ];
    for ic in ics {
        for method in [
            TransientMethod::BackwardEuler,
            TransientMethod::Trapezoidal,
            TransientMethod::Bdf2,
        ] {
            let cfg = TransientConfig {
                method,
                ic: ic.clone(),
                max_newton_iters: 120,
                rel_tol_v: 1e-8,
                abs_tol_v: 1e-11,
                abs_tol_i: 1e-13,
                ..TransientConfig::default()
            };
            let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).unwrap();
            let (v, _) = plan
                .solve_fixed_step(&base, 1, None, tstop, n_steps, &probe, SimdMode::Off)
                .unwrap();
            let target: Vec<f64> = v.iter().map(|x| 0.5 * x + 0.1).collect();
            let mut loss = [0.0f64];
            let mut out = vec![0.0; n_steps + 1];
            let mut grads = vec![0.0; 4];
            plan.solve_fixed_step_mse_vjp_into(
                &base,
                tstop,
                n_steps,
                &probe,
                &target,
                &mut loss,
                &mut out,
                &mut grads,
                &cfg,
                SimdMode::Off,
            )
            .unwrap();
            for i in 0..4 {
                let h = 1e-4 * base[i];
                let fd = fd5(
                    |x| {
                        let mut p = base;
                        p[i] = x;
                        let (vals, _) = plan
                            .solve_fixed_step(&p, 1, None, tstop, n_steps, &probe, SimdMode::Off)
                            .unwrap();
                        vals.iter()
                            .zip(target.iter())
                            .map(|(a, t)| (a - t) * (a - t))
                            .sum::<f64>()
                            / vals.len() as f64
                    },
                    base[i],
                    h,
                );
                let rel = (fd - grads[i]).abs() / fd.abs().max(1e-14);
                assert!(
                    rel < 1e-8,
                    "{method:?} {ic:?} param {i}: fd {fd} vs adjoint {} rel {rel}",
                    grads[i]
                );
            }
        }
    }
}

#[test]
fn transformer_coupled_dc_ac_adjoint_matches_five_point_fd() {
    use zym_circuit::{DcSolveConfig, SimdMode};
    let mut net = zym_circuit::NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let b = net.node("b");
    let c = net.node("c");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    let rl = net.param("RL");
    net.add_vsrc(vcc, GND, 5.0);
    let a = net.add_inductor(vcc, c, zym_circuit::ElemValue::Sym(l1));
    let l2e = net.add_inductor(s, GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, l2e, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, GND, zym_circuit::ElemValue::Sym(rl));
    net.add_diode(s, GND, 1e-14, 0.025_864_8).unwrap();
    net.add_vsrc(b, GND, 0.65);
    net.add_bjt_ebers_moll(c, b, GND, 1e-16, 100.0, 1.0, 0.025_864_8)
        .unwrap();
    let base = [0.95, 1e-3, 4e-3, 1e3];
    let plan = net.compile_dc_ac_adjoint_plan(&[s]).unwrap();
    let omega = std::f64::consts::TAU * 1e4;
    let cfg = DcSolveConfig::default();
    let h = |corners: &[f64]| -> (f64, f64) {
        let mut out_dc = [0.0];
        let mut re = [0.0];
        let mut im = [0.0];
        let mut grads = [0.0; 4];
        plan.solve_dc_ac_vjp_into(
            corners,
            1,
            &[omega],
            &[0.0],
            &[0.0],
            None,
            &mut out_dc,
            &mut re,
            &mut im,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .unwrap();
        (re[0], im[0])
    };
    let (base_re, base_im) = h(&base);
    let mut out_dc = [0.0];
    let mut re = [0.0];
    let mut im = [0.0];
    let mut grads = [0.0; 4];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &[omega],
        &[1.0],
        &[0.0],
        None,
        &mut out_dc,
        &mut re,
        &mut im,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    for i in 0..4 {
        let step = 1e-4 * base[i];
        let fd = fd5(
            |x| {
                let mut p = base;
                p[i] = x;
                h(&p).0
            },
            base[i],
            step,
        );
        let rel = (fd - grads[i]).abs() / fd.abs().max(1e-14);
        assert!(
            rel < 1e-8,
            "param {i}: fd {fd} vs adjoint {} rel {rel} (H={base_re}+j{base_im})",
            grads[i]
        );
    }
}

#[test]
fn transformer_coupled_noise_adjoint_matches_five_point_fd() {
    use zym_circuit::noise::{NoiseConfig, NoisePlan};
    use zym_circuit::{DcSolveConfig, SimdMode};
    let mut net = zym_circuit::NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let b = net.node("b");
    let c = net.node("c");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    let rl = net.param("RL");
    net.add_vsrc(vcc, GND, 5.0);
    let a = net.add_inductor(vcc, c, zym_circuit::ElemValue::Sym(l1));
    let l2e = net.add_inductor(s, GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, l2e, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, GND, zym_circuit::ElemValue::Sym(rl));
    net.add_diode(s, GND, 1e-14, 0.025_864_8).unwrap();
    net.add_vsrc(b, GND, 0.65);
    net.add_bjt_ebers_moll(c, b, GND, 1e-16, 100.0, 1.0, 0.025_864_8)
        .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(c, GND)).unwrap();
    let base = [0.95, 1e-3, 4e-3, 1e3];
    let freqs = [1e3, 1e4, 1e5, 1e6];
    let cfg = DcSolveConfig::default();
    let mut cot = vec![0.0; freqs.len()];
    cot[3] = 1.0;
    let icot = vec![0.0; freqs.len()];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut gain = vec![0.0; freqs.len()];
    let mut grads = vec![0.0; 4];
    plan.solve_noise_vjp_into(
        &base,
        1,
        &freqs,
        &cot,
        &icot,
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    for i in 0..4 {
        let h = 1e-4 * base[i];
        let fd = fd5(
            |x| {
                let mut p = base;
                p[i] = x;
                let (o, _, _, _) = plan
                    .solve_noise(&p, 1, &freqs, &cfg, SimdMode::Off)
                    .unwrap();
                o[3]
            },
            base[i],
            h,
        );
        let rel = (fd - grads[i]).abs() / fd.abs().max(1e-30);
        assert!(
            rel < 1e-8,
            "param {i}: fd {fd} vs adjoint {} rel {rel}",
            grads[i]
        );
    }
}
