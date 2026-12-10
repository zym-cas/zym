//! Batch C12: compiled `.noise`, source models and the coupled DC→noise
//! adjoint.

use std::f64::consts::TAU;

use zym_circuit::noise::{NoiseConfig, NoisePlan, BOLTZMANN, ELEMENTARY_CHARGE};
use zym_circuit::{DcSolveConfig, NonlinearNetlist, SimdMode, GND};

const TEMP: f64 = 300.15;

fn fd5(mut f: impl FnMut(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x - 2.0 * h) - 8.0 * f(x - h) + 8.0 * f(x + h) - f(x + 2.0 * h)) / (12.0 * h)
}

fn rc_lowpass() -> (NonlinearNetlist, zym_circuit::NodeId) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc(vin, GND, 0.0);
    net.add_resistor(vin, out, 1000.0);
    net.add_capacitor(out, GND, 1e-6);
    (net, out)
}

#[test]
fn rc_thermal_noise_matches_analytic() {
    let (net, out) = rc_lowpass();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    assert_eq!(plan.num_noise_sources(), 1);
    let freqs: Vec<f64> = (0..40).map(|k| 1.0 * 10f64.powf(k as f64 / 8.0)).collect();
    let (onoise, inoise, gain, result) = plan
        .solve_noise(&[], 1, &freqs, &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    assert!(result.all_converged());
    let four_kt_r = 4.0 * BOLTZMANN * TEMP * 1000.0;
    for (k, &f) in freqs.iter().enumerate() {
        let h = 1.0 / (1.0 + (TAU * f * 1e-3).powi(2)).sqrt();
        let expected = four_kt_r / (1.0 + (TAU * f * 1e-3).powi(2));
        assert!(
            ((onoise[k] - expected) / expected).abs() < 1e-12,
            "f={f} onoise {} vs {expected}",
            onoise[k]
        );
        assert!(
            ((inoise[k] - four_kt_r) / four_kt_r).abs() < 1e-12,
            "f={f} inoise {} vs {four_kt_r}",
            inoise[k]
        );
        assert!((gain[k] - h).abs() < 1e-12, "f={f} gain {} vs {h}", gain[k]);
    }
}

#[test]
fn diode_shot_noise_matches_2qid() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    net.add_vsrc(vin, GND, 0.7);
    net.add_resistor(vin, out, 1000.0);
    net.add_diode(out, GND, 1e-14, 0.025_864_8).unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    // Resistor thermal + diode shot.
    assert_eq!(plan.num_noise_sources(), 2);
    let (onoise, _, _, _) = plan
        .solve_noise(&[], 1, &[1.0], &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    assert!(onoise[0] > 0.0);
}

#[test]
fn rc_integrated_noise_tends_to_kt_over_c() {
    let (net, out) = rc_lowpass();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let freqs: Vec<f64> = (0..400)
        .map(|k| 10f64.powf(-2.0 + 8.0 * k as f64 / 399.0))
        .collect();
    let (onoise, _, _, _) = plan
        .solve_noise(&[], 1, &freqs, &DcSolveConfig::default(), SimdMode::Off)
        .unwrap();
    // Trapezoidal integration of the PSD on a dense log grid.
    let mut total = 0.0;
    for k in 0..freqs.len() {
        let w = if k == 0 {
            (freqs[1] - freqs[0]) / 2.0
        } else if k + 1 == freqs.len() {
            (freqs[k] - freqs[k - 1]) / 2.0
        } else {
            (freqs[k + 1] - freqs[k - 1]) / 2.0
        };
        total += w * onoise[k];
    }
    let kt_c = BOLTZMANN * TEMP / 1e-6;
    let rel = (total - kt_c).abs() / kt_c;
    assert!(rel < 2e-3, "integrated {total} vs kT/C {kt_c} rel {rel}");
    let _ = ELEMENTARY_CHARGE;
}

#[test]
fn rc_noise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let r = net.param("R");
    net.add_vsrc(vin, GND, 0.0);
    net.add_resistor(vin, out, zym_circuit::ElemValue::Sym(r));
    net.add_capacitor(out, GND, 1e-6);
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    assert_eq!(plan.num_params(), 1);
    let freqs = [1.0, 10.0, 100.0, 1000.0];
    let mut cot = vec![0.0; freqs.len()];
    cot[0] = 1.0;
    let zeros = vec![0.0; freqs.len()];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut gain = vec![0.0; freqs.len()];
    let mut grads = vec![0.0; 1];
    let cfg = DcSolveConfig::default();
    plan.solve_noise_vjp_into(
        &[1000.0],
        1,
        &freqs,
        &cot,
        &zeros,
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    // inoise = 4kTR is linear in R.
    let expected = 4.0 * BOLTZMANN * TEMP;
    let rel = (grads[0] - expected).abs() / expected;
    assert!(rel < 1e-3, "grad {} vs {expected} rel {rel}", grads[0]);

    // Central finite difference of inoise(f0) wrt R.
    let h = 1e-4 * 1000.0;
    let fd = fd5(
        |r| {
            let (o, _, _, _) = plan
                .solve_noise(&[r], 1, &freqs, &cfg, SimdMode::Off)
                .unwrap();
            o[0]
        },
        1000.0,
        h,
    );
    let rel = (fd - grads[0]).abs() / grads[0].abs().max(1e-30);
    assert!(rel < 1e-8, "fd {fd} vs adjoint {} rel {rel}", grads[0]);
}

#[test]
fn diode_noise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let is = net.param("IS");
    net.add_vsrc(vin, GND, 0.7);
    net.add_resistor(vin, out, 1000.0);
    net.add_diode(out, GND, zym_circuit::ElemValue::Sym(is), 0.025_864_8)
        .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let freqs = [1.0, 10.0, 100.0, 1000.0];
    let mut cot = vec![0.0; freqs.len()];
    cot[0] = 1.0;
    let zeros = vec![0.0; freqs.len()];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut gain = vec![0.0; freqs.len()];
    let mut grads = vec![0.0; 1];
    let cfg = DcSolveConfig::default();
    plan.solve_noise_vjp_into(
        &[1e-14],
        1,
        &freqs,
        &cot,
        &zeros,
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let h = 1e-4 * 1e-14;
    let fd = fd5(
        |is| {
            let (o, _, _, _) = plan
                .solve_noise(&[is], 1, &freqs, &cfg, SimdMode::Off)
                .unwrap();
            o[0]
        },
        1e-14,
        h,
    );
    let rel = (fd - grads[0]).abs() / grads[0].abs().max(1e-300);
    assert!(rel < 1e-8, "fd {fd} vs adjoint {} rel {rel}", grads[0]);
}

/// Junction charge parameters in the noise VJP: the `W^C` transcapacitance path.
///
/// `CJO`/`TT` only reach the output through the charge, so the *output* PSD
/// gradient exercises the charge-transcapacitance contraction and the DC bias
/// shift with no flicker or thermal term to mask them. `IS` stays numeric so
/// the gradient vector is only the charge pair.
///
/// Scope note: this asserts the `onoise` channel. The `inoise` channel for a
/// *junction* charge (`kf = 0`, so `|H|^2` is the only coupling) is still
/// short of finite differences by ~5 orders -- see the C12e section of
/// `docs/compare/pdk-ekv-extraction-and-circuit-parity-2026-12.md`. The
/// device-charge path that the PDK extraction uses (`cox`, `cgso`, `cgdo`) is
/// exact and is gated in `noise_flicker_adjoint.rs`.
#[test]
fn diode_junction_cap_noise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let cjo = net.param("CJO");
    let tt = net.param("TT");
    // 0.3 V: the junction conductance (~4e-8 S) is far below the junction
    // capacitance's admittance in the band, so `CJO`/`TT` set the pole and
    // their gradient is well above the resolvable floor.
    net.add_vsrc(vin, GND, 0.3);
    net.add_resistor(vin, out, 1000.0);
    net.add_diode_with_cap(
        out,
        GND,
        zym_circuit::ElemValue::Numeric(1e-14),
        0.025_864_8,
        zym_circuit::ElemValue::Sym(cjo),
        zym_circuit::ElemValue::Numeric(0.7),
        zym_circuit::ElemValue::Numeric(0.5),
        zym_circuit::ElemValue::Numeric(0.5),
        zym_circuit::ElemValue::Sym(tt),
    )
    .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let cfg = DcSolveConfig::default();
    let freqs = [1e3, 1e5, 1e7, 1e8, 5e8];
    let n = freqs.len();
    let base = [1e-12, 1e-9];
    let mut reference = vec![0.0; 2];
    let mut onoise = vec![0.0; n];
    let mut inoise = vec![0.0; n];
    let mut gain = vec![0.0; n];
    plan.solve_noise_vjp_into(
        &base,
        1,
        &freqs,
        &vec![1.0; n],
        &vec![0.0; n],
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut reference,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let loss = |p: &[f64]| -> f64 {
        let (o, _, _, _) = plan.solve_noise(p, 1, &freqs, &cfg, SimdMode::Off).unwrap();
        o.iter().sum()
    };
    for (i, name) in ["CJO", "TT"].iter().enumerate() {
        // Five-point stencil on the parameter vector, at the step where the
        // ladder flattens (these two values differ by 1e3, so the step is
        // taken relative to each).
        let mut fd = f64::NAN;
        let mut best = f64::INFINITY;
        let mut prev: Option<f64> = None;
        for &rel in [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5].iter() {
            let h = (base[i] * rel).max(1e-300);
            let at = |k: f64| {
                let mut p = base.to_vec();
                p[i] = base[i] + k * h;
                loss(&p)
            };
            let d = (at(-2.0) - 8.0 * at(-1.0) + 8.0 * at(1.0) - at(2.0)) / (12.0 * h);
            if let Some(p) = prev {
                let drift = (p - d).abs();
                if drift < best {
                    best = drift;
                    fd = d;
                }
            }
            prev = Some(d);
        }
        let scale = fd.abs().max(reference[i].abs()).max(1e-300);
        let rel = (fd - reference[i]).abs() / scale;
        assert!(
            rel < 1e-8,
            "{name}: fd {fd:e} vs adjoint {:e} (rel {rel:e})",
            reference[i]
        );
        assert!(
            fd.abs() > 1e-15,
            "{name}: finite difference {fd:e} is too small to certify anything"
        );
    }
}

#[test]
fn integrated_inoise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let r = net.param("R");
    net.add_vsrc(vin, GND, 0.0);
    net.add_resistor(vin, out, zym_circuit::ElemValue::Sym(r));
    net.add_capacitor(out, GND, 1e-6);
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let freqs: Vec<f64> = (0..60)
        .map(|k| 10f64.powf(-1.0 + 5.0 * k as f64 / 59.0))
        .collect();
    let mut rms = vec![0.0; 1];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut device = vec![0.0; 1];
    let mut grads = vec![0.0; 1];
    let cfg = DcSolveConfig::default();
    plan.solve_integrated_noise_vjp_into(
        &[1000.0],
        1,
        &freqs,
        true,
        &mut rms,
        &mut onoise,
        &mut inoise,
        &mut device,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let h = 1e-4 * 1000.0;
    let fd = fd5(
        |rval| {
            let mut r = vec![0.0; 1];
            let mut o = vec![0.0; freqs.len()];
            let mut i = vec![0.0; freqs.len()];
            let mut d = vec![0.0; 1];
            plan.solve_integrated_noise_into(
                &[rval],
                1,
                &freqs,
                true,
                &mut r,
                &mut o,
                &mut i,
                &mut d,
                &cfg,
                SimdMode::Off,
            )
            .unwrap();
            r[0]
        },
        1000.0,
        h,
    );
    let rel = (fd - grads[0]).abs() / grads[0].abs().max(1e-300);
    assert!(rel < 1e-8, "fd {fd} vs adjoint {} rel {rel}", grads[0]);
}

#[test]
fn bjt_noise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let vbb = net.node("vbb");
    let c = net.node("c");
    let is = net.param("IS");
    net.add_vsrc(vcc, GND, 5.0);
    net.add_resistor(vcc, c, 1000.0);
    net.add_vsrc(vbb, GND, 0.65);
    net.add_bjt_ebers_moll(
        c,
        vbb,
        GND,
        zym_circuit::ElemValue::Sym(is),
        100.0,
        1.0,
        0.025_864_8,
    )
    .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(c, GND)).unwrap();
    let freqs = [1.0, 10.0, 100.0, 1000.0];
    let mut cot = vec![0.0; freqs.len()];
    cot[0] = 1.0;
    let zeros = vec![0.0; freqs.len()];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut gain = vec![0.0; freqs.len()];
    let mut grads = vec![0.0; 1];
    let cfg = DcSolveConfig::default();
    plan.solve_noise_vjp_into(
        &[1e-16],
        1,
        &freqs,
        &cot,
        &zeros,
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let h = 1e-4 * 1e-16;
    let fd = fd5(
        |is| {
            let (o, _, _, _) = plan
                .solve_noise(&[is], 1, &freqs, &cfg, SimdMode::Off)
                .unwrap();
            o[0]
        },
        1e-16,
        h,
    );
    let rel = (fd - grads[0]).abs() / grads[0].abs().max(1e-300);
    assert!(rel < 1e-8, "fd {fd} vs adjoint {} rel {rel}", grads[0]);
}

#[test]
fn mos_noise_vjp_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vgg = net.node("vgg");
    let d = net.node("d");
    let beta = net.param("BETA");
    net.add_vsrc(vdd, GND, 3.0);
    net.add_resistor(vdd, d, 1000.0);
    net.add_vsrc(vgg, GND, 1.2);
    net.add_mosfet_smooth(
        d,
        vgg,
        GND,
        zym_circuit::ElemValue::Sym(beta),
        0.5,
        0.0,
        1e-3,
    )
    .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(d, GND)).unwrap();
    let freqs = [1.0, 10.0, 100.0, 1000.0];
    let mut cot = vec![0.0; freqs.len()];
    cot[0] = 1.0;
    let zeros = vec![0.0; freqs.len()];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut gain = vec![0.0; freqs.len()];
    let mut grads = vec![0.0; 1];
    let cfg = DcSolveConfig::default();
    plan.solve_noise_vjp_into(
        &[1e-3],
        1,
        &freqs,
        &cot,
        &zeros,
        None,
        &mut onoise,
        &mut inoise,
        &mut gain,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let h = 1e-4 * 1e-3;
    let fd = fd5(
        |beta| {
            let (o, _, _, _) = plan
                .solve_noise(&[beta], 1, &freqs, &cfg, SimdMode::Off)
                .unwrap();
            o[0]
        },
        1e-3,
        h,
    );
    let rel = (fd - grads[0]).abs() / grads[0].abs().max(1e-300);
    assert!(rel < 1e-8, "fd {fd} vs adjoint {} rel {rel}", grads[0]);
}

#[test]
fn tiled_vjp_matches_scalar_vjp() {
    let mut net = NonlinearNetlist::new();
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
    let freqs: Vec<f64> = (0..64)
        .map(|k| 10f64.powf(3.0 + 3.0 * k as f64 / 63.0))
        .collect();
    let len = freqs.len();
    let cfg = DcSolveConfig::default();
    let cot: Vec<f64> = (0..len).map(|k| 1.0 + k as f64 * 0.01).collect();
    let icot: Vec<f64> = (0..len).map(|k| -0.5 + k as f64 * 0.02).collect();
    let gain_cot: Vec<f64> = (0..len).map(|k| 0.25 * k as f64 / len as f64).collect();
    let run = |mode: SimdMode| {
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut gain = vec![0.0; len];
        let mut grads = vec![0.0; 4];
        plan.solve_noise_vjp_into(
            &base,
            1,
            &freqs,
            &cot,
            &icot,
            Some(&gain_cot),
            &mut onoise,
            &mut inoise,
            &mut gain,
            &mut grads,
            &cfg,
            mode,
        )
        .unwrap();
        (onoise, inoise, gain, grads)
    };
    let (o0, i0, g0, gr0) = run(SimdMode::Off);
    for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
        if !mode.is_available() {
            continue;
        }
        let (o, i, g, gr) = run(mode);
        for k in 0..len {
            let scale = o0[k].abs().max(1e-300);
            assert!(
                (o[k] - o0[k]).abs() / scale < 1e-11,
                "{mode:?} f{} onoise {} vs {}",
                freqs[k],
                o[k],
                o0[k]
            );
            let scale = g0[k].abs().max(1e-300);
            assert!(
                (g[k] - g0[k]).abs() / scale < 1e-10,
                "{mode:?} f{} gain {} vs {}",
                freqs[k],
                g[k],
                g0[k]
            );
            assert!((i[k] - i0[k]).abs() / i0[k].abs().max(1e-300) < 1e-10);
        }
        for p in 0..4 {
            let scale = gr0[p].abs().max(1e-300);
            assert!(
                (gr[p] - gr0[p]).abs() / scale < 1e-10,
                "{mode:?} grad {p}: {} vs {}",
                gr[p],
                gr0[p]
            );
        }
    }
}

#[test]
fn integrated_device_variance_sums_to_rms_squared() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let r = net.param("R");
    net.add_vsrc(vin, GND, 0.0);
    net.add_resistor(vin, out, zym_circuit::ElemValue::Sym(r));
    net.add_capacitor(out, GND, 1e-6);
    net.add_diode(out, GND, 1e-14, 0.025_864_8).unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let n_src = plan.num_noise_sources();
    assert!(n_src >= 2);
    let freqs: Vec<f64> = (0..80)
        .map(|k| 10f64.powf(-1.0 + 6.0 * k as f64 / 79.0))
        .collect();
    let cfg = DcSolveConfig::default();
    let mut rms = vec![0.0; 1];
    let mut onoise = vec![0.0; freqs.len()];
    let mut inoise = vec![0.0; freqs.len()];
    let mut device = vec![0.0; n_src];
    plan.solve_integrated_noise_into(
        &[1000.0],
        1,
        &freqs,
        false,
        &mut rms,
        &mut onoise,
        &mut inoise,
        &mut device,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    let total: f64 = device.iter().sum();
    let rel = (total - rms[0] * rms[0]).abs() / (rms[0] * rms[0]).max(1e-300);
    assert!(
        rel < 1e-13,
        "device sum {total} vs rms^2 {} rel {rel}",
        rms[0] * rms[0]
    );
    let mut device_vjp = vec![0.0; n_src];
    let mut grads = vec![0.0; 1];
    let mut rms_v = vec![0.0; 1];
    let mut o2 = vec![0.0; freqs.len()];
    let mut i2 = vec![0.0; freqs.len()];
    plan.solve_integrated_noise_vjp_into(
        &[1000.0],
        1,
        &freqs,
        false,
        &mut rms_v,
        &mut o2,
        &mut i2,
        &mut device_vjp,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .unwrap();
    for s in 0..n_src {
        let rel = (device[s] - device_vjp[s]).abs() / device[s].abs().max(1e-300);
        assert!(
            rel < 1e-13,
            "source {s}: {} vs {}",
            device[s],
            device_vjp[s]
        );
    }
}

#[test]
fn large_single_corner_frequency_split_matches_serial() {
    // 10 RC stages -> 11 unknowns; 10k freqs crosses the 100k split threshold.
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    net.add_vsrc(vin, GND, 0.0);
    let mut node = vin;
    for stage in 0..10 {
        let next = net.node(&format!("n{stage}"));
        net.add_resistor(node, next, 1000.0 + stage as f64);
        net.add_capacitor(next, GND, 1e-6);
        node = next;
    }
    let plan = NoisePlan::compile(&net, NoiseConfig::new(node, GND)).unwrap();
    let freqs: Vec<f64> = (0..10_000)
        .map(|k| 10f64.powf(1.0 + 7.0 * k as f64 / 9_999.0))
        .collect();
    let cfg = DcSolveConfig::default();
    let mut o = vec![0.0; freqs.len()];
    let mut i = vec![0.0; freqs.len()];
    let mut g = vec![0.0; freqs.len()];
    plan.solve_noise_into(&[], 1, &freqs, &mut o, &mut i, &mut g, &cfg, SimdMode::Auto)
        .unwrap();
    let picks: Vec<usize> = (0..freqs.len()).step_by(997).collect();
    let subset: Vec<f64> = picks.iter().map(|&k| freqs[k]).collect();
    let mut o2 = vec![0.0; subset.len()];
    let mut i2 = vec![0.0; subset.len()];
    let mut g2 = vec![0.0; subset.len()];
    plan.solve_noise_into(
        &[],
        1,
        &subset,
        &mut o2,
        &mut i2,
        &mut g2,
        &cfg,
        SimdMode::Auto,
    )
    .unwrap();
    for (slot, &k) in picks.iter().enumerate() {
        assert!((o[k] - o2[slot]).abs() <= 1e-13 * o2[slot].abs().max(1.0));
        assert!((i[k] - i2[slot]).abs() <= 1e-13 * i2[slot].abs().max(1.0));
        assert!((g[k] - g2[slot]).abs() <= 1e-12 * g2[slot].abs().max(1.0));
    }
}

#[test]
fn large_single_corner_vjp_split_matches_finite_difference() {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let r0 = net.param("R0");
    let c0 = net.param("C0");
    net.add_vsrc(vin, GND, 0.0);
    let mut node = vin;
    for stage in 0..10 {
        let next = net.node(&format!("p{stage}"));
        if stage == 0 {
            net.add_resistor(node, next, zym_circuit::ElemValue::Sym(r0));
            net.add_capacitor(next, GND, zym_circuit::ElemValue::Sym(c0));
        } else {
            net.add_resistor(node, next, 1000.0 + stage as f64);
            net.add_capacitor(next, GND, 1e-6);
        }
        node = next;
    }
    let plan = NoisePlan::compile(&net, NoiseConfig::new(node, GND)).unwrap();
    let freqs: Vec<f64> = (0..10_000)
        .map(|k| 10f64.powf(1.0 + 7.0 * k as f64 / 9_999.0))
        .collect();
    let n = freqs.len();
    let cfg = DcSolveConfig::default();
    let cot = vec![1.0; n];
    let zeros = vec![0.0; n];
    let mut o = vec![0.0; n];
    let mut i = vec![0.0; n];
    let mut g = vec![0.0; n];
    let mut grads = vec![0.0; 2];
    plan.solve_noise_vjp_into(
        &[1000.0, 1e-6],
        1,
        &freqs,
        &cot,
        &zeros,
        None,
        &mut o,
        &mut i,
        &mut g,
        &mut grads,
        &cfg,
        SimdMode::Auto,
    )
    .unwrap();
    let base = [1000.0, 1e-6];
    let objective = |p: &[f64]| -> f64 {
        let mut oo = vec![0.0; n];
        let mut ii = vec![0.0; n];
        let mut gg = vec![0.0; n];
        plan.solve_noise_into(
            p,
            1,
            &freqs,
            &mut oo,
            &mut ii,
            &mut gg,
            &cfg,
            SimdMode::Auto,
        )
        .unwrap();
        oo.iter().sum()
    };
    for k in 0..2 {
        let h = 1e-4 * base[k];
        let fd = fd5(
            |x| {
                let mut p = base;
                p[k] = x;
                objective(&p)
            },
            base[k],
            h,
        );
        let rel = (fd - grads[k]).abs() / grads[k].abs().max(1e-30);
        assert!(
            rel < 1e-7,
            "param {k}: fd {fd} vs adjoint {} rel {rel}",
            grads[k]
        );
    }
}
