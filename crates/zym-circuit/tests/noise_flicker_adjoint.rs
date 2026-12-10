//! Flicker-noise and charge-parameter adjoints of `NoisePlan`.
//!
//! Two independent defects surfaced in Batch C12d and are pinned here:
//!
//! 1. every previous noise-VJP test built its device with `flicker == 0`, so
//!    neither `W_flicker` nor the flicker source partials were ever
//!    differentiated. On a card carrying `KF > 0, AF != 1` the gradient of the
//!    *input-referred* noise disagreed with finite differences;
//! 2. `d(inoise)/dθ` for a reactive θ is `onoise/|H|^2`, so it needs both the
//!    PSD derivative *and* the `|H|^2` derivative. The second travels through
//!    the charge/transcapacitance contraction (`W^C`) and the DC bias shift,
//!    and it was wrong:
//!
//!    * `x_bar` accumulated every corner's node partial onto corner 0, which
//!      left every multi-corner gradient wrong while a single-corner sweep
//!      (the PDK extraction harness) looked perfect;
//!    * the portable partial-frequency-tile Pass-2 contraction reused the
//!      shared `z`/`v` buffers, which by then held only the *last* lane, so
//!      every lane was paired with the last lane's probe.
//!
//! These fixtures keep `cox`, `kf`, `af` and `ntnoi` symbolic, so the charge
//! model and the flicker source are differentiable at the same time.

use zym_circuit::ekv::{EkvMosValues, EKV_DEFAULT_UT, EPS_OX};
use zym_circuit::noise::{NoiseConfig, NoisePlan};
use zym_circuit::{DcSolveConfig, ElemValue, NonlinearNetlist, SimdMode, GND};

const UT: f64 = EKV_DEFAULT_UT;

/// Parameters of the common-source fixture, in declaration order.
const PARAMS: [&str; 19] = [
    "vg", "rl", "cl", "w", "l", "kp", "vto", "n", "lam", "gamma", "phi", "dvt", "dbeta", "cox",
    "kf", "af", "ntnoi", "cgso", "cgdo",
];

/// EKV common-source amplifier with every noise and charge parameter symbolic.
///
/// The gate source is added first, so it is both the AC excitation and the
/// `.noise` input reference: `inoise = onoise / |H|^2` is the small-signal
/// input-referred density.
fn cs_amp(ef: f64) -> (NonlinearNetlist, NoisePlan) {
    let mut net = NonlinearNetlist::new();
    let vg = net.node("vg");
    let vdd = net.node("vdd");
    let out = net.node("out");
    let p_vg = net.param("vg");
    let p_rl = net.param("rl");
    let p_cl = net.param("cl");
    net.add_vsrc(vg, GND, ElemValue::Sym(p_vg));
    net.add_vsrc(vdd, GND, 1.8);
    net.add_resistor(vdd, out, ElemValue::Sym(p_rl));
    net.add_capacitor(out, GND, ElemValue::Sym(p_cl));
    let mut v = EkvMosValues::new();
    v.w = ElemValue::Sym(net.param("w"));
    v.l = ElemValue::Sym(net.param("l"));
    v.kp = ElemValue::Sym(net.param("kp"));
    v.vto = ElemValue::Sym(net.param("vto"));
    v.n = ElemValue::Sym(net.param("n"));
    v.lambda = ElemValue::Sym(net.param("lam"));
    v.gamma = ElemValue::Sym(net.param("gamma"));
    v.phi = ElemValue::Sym(net.param("phi"));
    v.dvt = ElemValue::Sym(net.param("dvt"));
    v.dbeta = ElemValue::Sym(net.param("dbeta"));
    v.cox = ElemValue::Sym(net.param("cox"));
    v.kf = ElemValue::Sym(net.param("kf"));
    v.af = ElemValue::Sym(net.param("af"));
    v.ef = ef;
    v.ntnoi = ElemValue::Sym(net.param("ntnoi"));
    // Overlap capacitances: these become `cgso * w` element expressions, so
    // their gradient travels through the expression-partial path.
    v.cgso = ElemValue::Sym(net.param("cgso"));
    v.cgdo = ElemValue::Sym(net.param("cgdo"));
    v.ut = ElemValue::Numeric(UT);
    net.add_ekv_mos_values(out, vg, GND, GND, &v).expect("ekv");
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).expect("noise");
    (net, plan)
}

fn base_point(names: &[String]) -> Vec<f64> {
    names
        .iter()
        .map(|name| match name.as_str() {
            "vg" => 0.8,
            "rl" => 10_000.0,
            "cl" => 1e-12,
            "w" => 20e-6,
            "l" => 1e-6,
            "kp" => 1e-4,
            "vto" => 0.5,
            "n" => 1.3,
            "lam" => 0.02,
            "gamma" => 0.35,
            "phi" => 0.7,
            "dvt" => 0.01,
            "dbeta" => 0.05,
            "cox" => EPS_OX / 1e-7,
            "kf" => 1e-26,
            "af" => 1.3,
            "ntnoi" => 3.5,
            "cgso" => 4e-10,
            "cgdo" => 4e-10,
            other => panic!("unexpected parameter {other}"),
        })
        .collect()
}

/// Natural magnitude for parameters that may legitimately be zero.
fn magnitude(name: &str) -> f64 {
    match name {
        "kf" => 1e-27,
        "cox" => EPS_OX / 1e-7,
        "cl" => 1e-12,
        "w" => 20e-6,
        "l" => 1e-6,
        "kp" => 1e-4,
        "cgso" | "cgdo" => 4e-10,
        _ => 0.0,
    }
}

const LADDER: [f64; 7] = [1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5];

/// Five-point central difference, returning the value at the flattest step.
fn fd5(f: &mut dyn FnMut(&[f64]) -> f64, base: &[f64], i: usize, scale: f64) -> f64 {
    let mut ds = Vec::with_capacity(LADDER.len());
    for &rel in LADDER.iter() {
        let step = (base[i].abs().max(scale) * rel).max(1e-300);
        let mut p = base.to_vec();
        p[i] = base[i] - 2.0 * step;
        let fm2 = f(&p);
        p[i] = base[i] - step;
        let fm1 = f(&p);
        p[i] = base[i] + step;
        let fp1 = f(&p);
        p[i] = base[i] + 2.0 * step;
        let fp2 = f(&p);
        ds.push((fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * step));
    }
    let mut best = (f64::INFINITY, 0usize);
    for k in 0..ds.len() - 1 {
        let drift = (ds[k] - ds[k + 1]).abs();
        if drift < best.0 {
            best = (drift, k);
        }
    }
    ds[best.1]
}

/// Band-integrated `inoise` with unit cotangents.
fn band_loss(plan: &NoisePlan, freqs: &[f64], cfg: &DcSolveConfig, params: &[f64]) -> f64 {
    let (_, inoise, _, _) = plan
        .solve_noise(params, 1, freqs, cfg, SimdMode::Off)
        .expect("noise");
    inoise.iter().sum()
}

/// `d(band inoise)/d params` through the compiled reverse sweep.
fn band_grads(
    plan: &NoisePlan,
    freqs: &[f64],
    n_params: usize,
    cfg: &DcSolveConfig,
    params: &[f64],
    paired: bool,
    simd: SimdMode,
) -> Vec<f64> {
    let n = freqs.len();
    if paired {
        // Populate the single-corner forward cache first: the VJP must then
        // reuse it rather than take the cold path.
        let _ = plan.solve_noise(params, 1, freqs, cfg, simd).expect("warm");
    }
    let mut on = vec![0.0; n];
    let mut ino = vec![0.0; n];
    let mut gain = vec![0.0; n];
    let mut grads = vec![0.0; n_params];
    plan.solve_noise_vjp_into(
        params,
        1,
        freqs,
        &vec![0.0; n],
        &vec![1.0; n],
        None,
        &mut on,
        &mut ino,
        &mut gain,
        &mut grads,
        cfg,
        simd,
    )
    .expect("noise vjp");
    grads
}

/// A gradient is *resolvable* when moving the parameter by its natural
/// magnitude changes the loss by more than `1e-9` relative. Below that the
/// finite difference is pure rounding noise and a relative comparison is
/// meaningless (`n` moves a 1e-11 loss by 1e-26, `cl` by 1e-25).
fn resolvable(fd: f64, name: &str, value: f64, loss: f64) -> bool {
    let step = value.abs().max(magnitude(name));
    step > 0.0 && fd.abs() * step > 1e-9 * loss.abs()
}

/// Asserts five-point FD parity across every backend and both cache paths, and
/// returns the parameters whose gradient was resolvable.
fn assert_fd_parity(label: &str, ef: f64, freqs: &[f64]) -> Vec<String> {
    let (_, plan) = cs_amp(ef);
    let names: Vec<String> = plan.param_names().to_vec();
    assert_eq!(names, PARAMS, "fixture parameter order");
    let params = base_point(&names);
    let cfg = DcSolveConfig::default();
    let loss = band_loss(&plan, freqs, &cfg, &params);
    assert!(loss > 0.0 && loss.is_finite(), "{label}: loss {loss:e}");
    let reference = band_grads(
        &plan,
        freqs,
        names.len(),
        &cfg,
        &params,
        false,
        SimdMode::Off,
    );
    let mut covered = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let fd = fd5(
            &mut |p| band_loss(&plan, freqs, &cfg, p),
            &params,
            i,
            magnitude(name),
        );
        let scale = fd.abs().max(reference[i].abs());
        let rel = (reference[i] - fd).abs() / scale.max(1e-300);
        let usable = resolvable(fd, name, params[i], loss);
        println!(
            "{label}: {name:7} adj={:+.6e} fd={fd:+.6e} rel={rel:.2e}{}",
            reference[i],
            if usable {
                ""
            } else {
                " (below the resolvable floor)"
            }
        );
        if usable {
            covered.push(name.clone());
            assert!(
                rel < 1e-8,
                "{label}: {name} adjoint {:e} vs fd {fd:e} (rel {rel:e})",
                reference[i]
            );
        }
    }
    // The ISA backends and the paired cache path must reproduce the scalar
    // result: this is what pins the partial-tile and lane-staging fixes.
    for simd in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
        if !simd.is_available() {
            continue;
        }
        for paired in [false, true] {
            let got = band_grads(&plan, freqs, names.len(), &cfg, &params, paired, simd);
            for (i, name) in names.iter().enumerate() {
                // Only components that carry signal: an all-but-zero gradient
                // differs between widths purely by summation order.
                if !resolvable(reference[i], name, params[i], loss) {
                    continue;
                }
                let scale = reference[i].abs().max(got[i].abs()).max(1e-300);
                let rel = (reference[i] - got[i]).abs() / scale;
                assert!(
                    rel < 1e-9,
                    "{label}: {name} {simd:?} paired={paired} {:.6e} vs scalar {:.6e}",
                    got[i],
                    reference[i]
                );
            }
        }
    }
    covered
}

#[test]
fn ekv_flicker_vjp_matches_five_point_fd() {
    // 1 Hz .. 1 kHz: flicker dominates, `S_1/f = KF |I|^AF / (C_ox W L f^EF)`.
    let covered = assert_fd_parity("flicker ef=1", 1.0, &[1.0, 10.0, 100.0, 1e3]);
    for name in ["kf", "af", "cox", "w", "l", "vg"] {
        assert!(covered.iter().any(|c| c == name), "not resolvable: {name}");
    }
    // `f^-EF` is a separate kernel bucket.
    let covered = assert_fd_parity("flicker ef=0.85", 0.85, &[1.0, 10.0, 100.0, 1e3]);
    for name in ["kf", "af", "cox", "ntnoi"] {
        assert!(covered.iter().any(|c| c == name), "not resolvable: {name}");
    }
}

#[test]
fn ekv_capacitance_band_vjp_matches_five_point_fd() {
    // 10 MHz .. 500 MHz: past the pole, so `C_ox` (through `C_gs`) shapes
    // `|H|` and the input-referred normalisation dominates.
    let covered = assert_fd_parity("cap band", 1.0, &[1e7, 5e7, 1e8, 5e8]);
    for name in ["cox", "w", "l", "vg", "ntnoi"] {
        assert!(covered.iter().any(|c| c == name), "not resolvable: {name}");
    }
}

/// A `[n_corners * n_params]` corner matrix with corner `c`'s parameters
/// replaced by `p`.
fn corners_with(base: &[Vec<f64>], c: usize, p: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(base.len() * base[0].len());
    for (i, row) in base.iter().enumerate() {
        if i == c {
            out.extend_from_slice(p);
        } else {
            out.extend_from_slice(row);
        }
    }
    out
}

#[test]
fn ekv_noise_vjp_multicorner_matches_scalar_and_fd() {
    let (_, plan) = cs_amp(1.0);
    let names: Vec<String> = plan.param_names().to_vec();
    let base = base_point(&names);
    let cfg = DcSolveConfig::default();
    // 17 corners: an odd count, so the last block is a partial one.
    let n_corners = 17usize;
    let mut rows = Vec::with_capacity(n_corners);
    for c in 0..n_corners {
        let mut p = base.clone();
        for (k, name) in names.iter().enumerate() {
            match name.as_str() {
                "w" => p[k] *= 1.0 + 0.01 * c as f64,
                "cl" => p[k] *= (2.0f64).powf(c as f64 / 8.0),
                "vg" => p[k] += 0.002 * c as f64,
                _ => {}
            }
        }
        rows.push(p);
    }
    let corners: Vec<f64> = rows.iter().flatten().copied().collect();
    let nf = 5usize;
    let freqs: Vec<f64> = (0..nf).map(|k| 10f64.powf(1.0 + 1.5 * k as f64)).collect();
    let len = n_corners * nf;
    // *Non-uniform* cotangents: a corner/frequency-independent weighting is
    // blind to any corner-offset mistake in the cotangent read (uniform values
    // are invariant under the wrong index), and was exactly why the earlier
    // multi-corner tests passed while Phase C in the PDK harness did not.
    let cot_on: Vec<f64> = (0..len).map(|k| 0.01 * ((k % 5) as f64)).collect();
    let cot_in: Vec<f64> = (0..len)
        .map(|k| 1.0 + 0.1 * ((k % 7) as f64) + 0.01 * (k / nf) as f64)
        .collect();
    let mut on = vec![0.0; len];
    let mut ino = vec![0.0; len];
    let mut gain = vec![0.0; len];
    let mut reference = vec![0.0; n_corners * names.len()];
    plan.solve_noise_vjp_into(
        &corners,
        n_corners,
        &freqs,
        &cot_on,
        &cot_in,
        None,
        &mut on,
        &mut ino,
        &mut gain,
        &mut reference,
        &cfg,
        SimdMode::Off,
    )
    .expect("scalar vjp");

    for simd in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
        if !simd.is_available() {
            continue;
        }
        let mut grads = vec![0.0; n_corners * names.len()];
        plan.solve_noise_vjp_into(
            &corners, n_corners, &freqs, &cot_on, &cot_in, None, &mut on, &mut ino, &mut gain,
            &mut grads, &cfg, simd,
        )
        .expect("simd vjp");
        for c in 0..n_corners {
            for (i, name) in names.iter().enumerate() {
                let idx = c * names.len() + i;
                let biggest = reference.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                if reference[idx].abs() < 1e-12 * biggest {
                    // Negligible component: widths differ only by summation
                    // order, and a relative test would be comparing noise.
                    continue;
                }
                let scale = reference[idx].abs().max(grads[idx].abs()).max(1e-300);
                let rel = (reference[idx] - grads[idx]).abs() / scale;
                assert!(
                    rel < 1e-9,
                    "corner {c} {name} {simd:?}: {:.6e} vs {:.6e} (rel {rel:e})",
                    grads[idx],
                    reference[idx]
                );
            }
        }
    }

    // The per-corner finite-difference check uses flat cotangents: an uneven
    // weighting makes the loss stiffer in `w`, and the five-point ladder's
    // step selection then loses more to truncation than this gate allows.
    let cot_on = vec![0.0; len];
    let cot_in = vec![1.0; len];
    let mut reference = vec![0.0; n_corners * names.len()];
    plan.solve_noise_vjp_into(
        &corners,
        n_corners,
        &freqs,
        &cot_on,
        &cot_in,
        None,
        &mut on,
        &mut ino,
        &mut gain,
        &mut reference,
        &cfg,
        SimdMode::Off,
    )
    .expect("scalar vjp");

    // The scalar multi-corner gradient must match finite differences at
    // *every* probed corner, not just corner 0: that is the check the `x_bar`
    // corner-offset bug failed.
    let loss_at = |c: usize, p: &[f64]| -> f64 {
        let corners = corners_with(&rows, c, p);
        let mut o = vec![0.0; len];
        let mut i = vec![0.0; len];
        let mut g = vec![0.0; len];
        let mut gr = vec![0.0; n_corners * names.len()];
        plan.solve_noise_vjp_into(
            &corners,
            n_corners,
            &freqs,
            &cot_on,
            &cot_in,
            None,
            &mut o,
            &mut i,
            &mut g,
            &mut gr,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
        i.iter().sum()
    };
    for c in [0usize, 1, 8, 16] {
        let l0 = loss_at(c, &rows[c]);
        for name in ["w", "l", "vg", "cox", "kf"] {
            let i = names.iter().position(|n| n == name).unwrap();
            let fd = fd5(&mut |p| loss_at(c, p), &rows[c].clone(), i, magnitude(name));
            let idx = c * names.len() + i;
            let scale = fd.abs().max(reference[idx].abs());
            let rel = (reference[idx] - fd).abs() / scale.max(1e-300);
            if resolvable(fd, name, rows[c][i], l0) {
                assert!(
                    rel < 1e-7,
                    "corner {c} {name}: adj {:e} vs fd {fd:e} (rel {rel:e})",
                    reference[idx]
                );
            }
        }
    }
}
