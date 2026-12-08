//! Coupled DC→AC total-derivative adjoint: correctness against central FD.

use zym_circuit::spice::{parse_spice, SpiceParseConfig};
use zym_circuit::{DcSolveConfig, NodeId, NonlinearDcPlan, SimdMode};

const BJT_DECK: &str = "\
* coupled dc-ac adjoint bjt ce
.param rc=2k cje=2p cjc=1p rb=1k vbb=0.65 is=1e-14 bf=100 tf=0.5n vcc=5
Vb b0 0 DC {vbb} AC 1
VCC vcc 0 {vcc}
Rb b0 b {rb}
Q1 c b 0 QN
Rc vcc c {rc}
.model QN NPN(IS={is} BF={bf} BR=2 NF=1.0 CJE={cje} VJE=0.75 MJE=0.33 CJC={cjc} VJC=0.75 MJC=0.33 TF={tf})
.end
";

fn base_values(plan: &zym_circuit::CoupledDcAcAdjointPlan) -> Vec<f64> {
    plan.param_names()
        .iter()
        .map(|name| match name.as_str() {
            "rc" => 2000.0,
            "cje" => 2e-12,
            "cjc" => 1e-12,
            "rb" => 1e3,
            "vbb" => 0.65,
            "vcc" => 5.0,
            "is" => 1e-14,
            "bf" => 100.0,
            "tf" => 0.5e-9,
            other => panic!("unexpected parameter {other}"),
        })
        .collect()
}

/// Relative step per parameter for the 5-point central reference.
fn tight_cfg() -> DcSolveConfig {
    DcSolveConfig {
        abs_tol_v: 1e-15,
        rel_tol_v: 1e-14,
        abs_tol_i: 1e-18,
        gmin: 0.0,
        ..Default::default()
    }
}

fn fd_rel_step(name: &str) -> f64 {
    match name {
        "vbb" => 1e-4,
        "cje" | "tf" => 1e-2,
        "cjc" | "vcc" => 3e-3,
        _ => 1e-3,
    }
}

/// Five-point central difference from `f(-2h), f(-h), f(h), f(2h)`.
fn fd5(fm2: f64, fm1: f64, fp1: f64, fp2: f64, h: f64) -> f64 {
    (fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h)
}

fn forward_mag(
    net: &zym_circuit::NonlinearNetlist,
    params: &[f64],
    probe: NodeId,
    omegas: &[f64],
) -> Vec<f64> {
    let tight = tight_cfg();
    let plan = NonlinearDcPlan::compile(net).expect("dc plan");
    let sol = plan
        .solve_single(params, &tight, SimdMode::Off)
        .expect("dc");
    let ac = plan
        .linearize_ac_plan(
            &sol,
            params,
            zym_circuit::AcPlanConfig::new(probe, zym_circuit::GND),
        )
        .expect("ac");
    ac.sweep(omegas)
        .expect("sweep")
        .into_iter()
        .map(|z| (z[0] * z[0] + z[1] * z[1]).sqrt())
        .collect()
}

#[test]
fn bjt_coupled_vjp_matches_central_fd() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let omegas = [
        2.0 * std::f64::consts::PI * 1e4,
        2.0 * std::f64::consts::PI * 4.31e6,
    ];
    let nf = omegas.len();
    let cfg = tight_cfg();
    let zero = vec![0.0f64; nf];
    let mut dc_out = vec![0.0f64; 1];
    let mut hre = vec![0.0f64; nf];
    let mut him = vec![0.0f64; nf];
    let mut grads = vec![0.0f64; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc_out,
        &mut hre,
        &mut him,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("forward + zero cotangent");
    let mut u = vec![0.0f64; nf];
    let mut v = vec![0.0f64; nf];
    for k in 0..nf {
        let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt();
        u[k] = hre[k] / mag;
        v[k] = him[k] / mag;
    }
    let mut grads = vec![0.0f64; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &u,
        &v,
        None,
        &mut dc_out,
        &mut hre,
        &mut him,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("coupled vjp");

    // Five-point central FD of sum_k |H_k|.
    for (p, name) in plan.param_names().iter().enumerate() {
        let h = base[p] * fd_rel_step(name);
        let eval = |off: f64| {
            let mut q = base.clone();
            q[p] += off;
            forward_mag(&circuit.netlist, &q, probe, &omegas)
                .iter()
                .sum::<f64>()
        };
        let fd = fd5(eval(-2.0 * h), eval(-h), eval(h), eval(2.0 * h), h);
        let rel = (grads[p] - fd).abs() / fd.abs().max(1e-300);
        assert!(
            rel < 1e-8,
            "{name}: coupled={:.12e} fd={fd:.12e} rel={rel:.3e}",
            grads[p]
        );
    }
}

fn forward_complex(
    net: &zym_circuit::NonlinearNetlist,
    params: &[f64],
    probe: NodeId,
    omegas: &[f64],
) -> Vec<[f64; 2]> {
    let tight = tight_cfg();
    let plan = NonlinearDcPlan::compile(net).expect("dc plan");
    let sol = plan
        .solve_single(params, &tight, SimdMode::Off)
        .expect("dc");
    let ac = plan
        .linearize_ac_plan(
            &sol,
            params,
            zym_circuit::AcPlanConfig::new(probe, zym_circuit::GND),
        )
        .expect("ac");
    ac.sweep(omegas).expect("sweep")
}

#[test]
fn bjt_coupled_sensitivities_match_central_fd() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let omegas = [
        2.0 * std::f64::consts::PI * 1e4,
        2.0 * std::f64::consts::PI * 4.31e6,
    ];
    let nf = omegas.len();
    let np = base.len();
    let mut dc = vec![0.0; 1];
    let mut ac_re = vec![0.0; nf];
    let mut ac_im = vec![0.0; nf];
    let mut sens_re = vec![0.0; nf * np];
    let mut sens_im = vec![0.0; nf * np];
    let mut mag_sens = vec![0.0; nf * np];
    plan.solve_dc_ac_sensitivities_into(
        &base,
        1,
        &omegas,
        &mut dc,
        &mut ac_re,
        &mut ac_im,
        &mut sens_re,
        &mut sens_im,
        Some(&mut mag_sens),
        &tight_cfg(),
        SimdMode::Off,
    )
    .expect("sensitivities");

    let mut fd_mags = vec![0.0f64; nf * np];
    for (p, name) in plan.param_names().iter().enumerate() {
        let h = base[p] * fd_rel_step(name);
        let eval = |off: f64| {
            let mut q = base.clone();
            q[p] += off;
            forward_complex(&circuit.netlist, &q, probe, &omegas)
        };
        let fm2 = eval(-2.0 * h);
        let fm1 = eval(-h);
        let fp1 = eval(h);
        let fp2 = eval(2.0 * h);
        for k in 0..nf {
            let fd_re = fd5(fm2[k][0], fm1[k][0], fp1[k][0], fp2[k][0], h);
            let fd_im = fd5(fm2[k][1], fm1[k][1], fp1[k][1], fp2[k][1], h);
            let slot = k * np + p;
            let err = ((sens_re[slot] - fd_re).powi(2) + (sens_im[slot] - fd_im).powi(2)).sqrt();
            let scale = (fd_re * fd_re + fd_im * fd_im).sqrt().max(1e-300);
            assert!(
                err / scale < 1e-8,
                "{name} f={k}: dH=({:.9e},{:.9e}) fd=({fd_re:.9e},{fd_im:.9e}) rel={:.2e}",
                sens_re[slot],
                sens_im[slot],
                err / scale
            );
            let mag = (ac_re[k] * ac_re[k] + ac_im[k] * ac_im[k]).sqrt();
            let formula = (ac_re[k] * sens_re[slot] + ac_im[k] * sens_im[slot]) / mag;
            assert!(
                (mag_sens[slot] - formula).abs() <= 1e-12 * formula.abs().max(1e-300),
                "{name} f={k}: d|H| identity {:.9e} vs {formula:.9e}",
                mag_sens[slot]
            );
            fd_mags[slot] = (ac_re[k] * fd_re + ac_im[k] * fd_im) / mag;
        }
    }
    // The magnitude gradient is a near-zero difference for some parameters, so
    // compare each component against that frequency's gradient scale.
    for k in 0..nf {
        let scale = (0..np)
            .map(|p| fd_mags[k * np + p].abs())
            .fold(0.0f64, f64::max)
            .max(1e-300);
        for (p, name) in plan.param_names().iter().enumerate() {
            let slot = k * np + p;
            assert!(
                (mag_sens[slot] - fd_mags[slot]).abs() <= 1e-8 * scale,
                "{name} f={k}: d|H|={:.9e} fd={:.9e}",
                mag_sens[slot],
                fd_mags[slot]
            );
        }
    }
}

#[test]
fn bjt_bias_coupling_captures_cjc_drift() {
    // C10 gap: the fixed-bias AC stamp overstates d|H(-3dB)|/dRc because
    // C_JC(V_ce) moves with the operating point. The coupled total derivative
    // must reproduce the exact correction against a fixed-bias reference.
    let names = ["rc", "cje", "cjc", "rb", "vbb", "is", "bf", "tf", "vcc"];
    let config = SpiceParseConfig {
        symbolic_params: names.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let cfg = tight_cfg();
    let omegas = [2.0 * std::f64::consts::PI * 4.313_048_5e6];
    let nf = 1;
    let np = base.len();
    let mut dc = vec![0.0; 1];
    let mut ac_re = vec![0.0; nf];
    let mut ac_im = vec![0.0; nf];
    let mut sens_re = vec![0.0; nf * np];
    let mut sens_im = vec![0.0; nf * np];
    let mut mag_sens = vec![0.0; nf * np];
    plan.solve_dc_ac_sensitivities_into(
        &base,
        1,
        &omegas,
        &mut dc,
        &mut ac_re,
        &mut ac_im,
        &mut sens_re,
        &mut sens_im,
        Some(&mut mag_sens),
        &cfg,
        SimdMode::Off,
    )
    .expect("sensitivities");

    // Fixed-bias reference: perturb Rc, keep x* fixed, re-linearise the AC
    // system at the unperturbed operating point.
    let dc_plan = NonlinearDcPlan::compile(&circuit.netlist).expect("dc plan");
    let x_star = dc_plan
        .solve_single(&base, &cfg, SimdMode::Off)
        .expect("dc");
    let mag_at = |params: &[f64]| -> f64 {
        let ac = dc_plan
            .linearize_ac_plan(
                &x_star,
                params,
                zym_circuit::AcPlanConfig::new(probe, zym_circuit::GND),
            )
            .expect("ac");
        let z = ac.sweep(&omegas).expect("sweep")[0];
        (z[0] * z[0] + z[1] * z[1]).sqrt()
    };
    let h = base[0] * 1e-3;
    let at = |off: f64| {
        let mut q = base.clone();
        q[0] += off;
        mag_at(&q)
    };
    let fixed = fd5(at(-2.0 * h), at(-h), at(h), at(2.0 * h), h);
    let total = mag_sens[0];
    let correction = fixed / total - 1.0;
    assert!(
        (correction - 0.058_25).abs() < 5e-4,
        "C_JC bias coupling: fixed={fixed:.12e} total={total:.12e} correction={correction:.6}"
    );
    // The bias-only parameters must be non-zero and exact (they are halved or
    // zero in the fixed-bias stamp).
    assert!(mag_sens[3].abs() > 1e-6, "d|H|/dRb = {}", mag_sens[3]);
    assert!(mag_sens[4].abs() > 1e-6, "d|H|/dVbb = {}", mag_sens[4]);
}

#[test]
fn bjt_coupled_vjp_real_imag_components() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let omegas = [2.0 * std::f64::consts::PI * 1e4];
    let cfg = DcSolveConfig::default();
    let mut dc = vec![0.0; 1];
    let mut ar = vec![0.0; 1];
    let mut ai = vec![0.0; 1];
    for (want_re, want_im) in [(1.0, 0.0), (0.0, 1.0)] {
        let mut g = vec![0.0; base.len()];
        plan.solve_dc_ac_vjp_into(
            &base,
            1,
            &omegas,
            &[want_re],
            &[want_im],
            None,
            &mut dc,
            &mut ar,
            &mut ai,
            &mut g,
            &cfg,
            SimdMode::Off,
        )
        .expect("vjp");
        for (p, name) in plan.param_names().iter().enumerate() {
            let h = base[p] * 1e-4;
            let mut fp = base.clone();
            fp[p] += h;
            let mut fm = base.clone();
            fm[p] -= h;
            let plus = forward_complex(&circuit.netlist, &fp, probe, &omegas);
            let minus = forward_complex(&circuit.netlist, &fm, probe, &omegas);
            let fd = if want_re != 0.0 {
                (plus[0][0] - minus[0][0]) / (2.0 * h)
            } else {
                (plus[0][1] - minus[0][1]) / (2.0 * h)
            };
            eprintln!(
                "{name} {}: vjp={:.10e} fd={fd:.10e}",
                if want_re != 0.0 { "Re" } else { "Im" },
                g[p]
            );
        }
    }
}

#[test]
fn bode_mse_losses_match_manual_vjp() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let omegas = [
        2.0 * std::f64::consts::PI * 1e4,
        2.0 * std::f64::consts::PI * 4.31e6,
    ];
    let nf = omegas.len();
    let cfg = DcSolveConfig::default();
    let zero = vec![0.0; nf];
    let mut dc = vec![0.0; 1];
    let mut hre = vec![0.0; nf];
    let mut him = vec![0.0; nf];
    let mut grads0 = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut grads0,
        &cfg,
        SimdMode::Off,
    )
    .expect("forward");
    let weights = [1.0, 0.5];

    for kind in [
        zym_circuit::BodeLossKind::ComplexMse,
        zym_circuit::BodeLossKind::MagDbMse,
        zym_circuit::BodeLossKind::MagLinearMse,
    ] {
        let mut tre = vec![0.0; nf];
        let mut tim = vec![0.0; nf];
        let mut tlin = vec![0.0; nf];
        let mut tdb = vec![0.0; nf];
        for k in 0..nf {
            tre[k] = 1.1 * hre[k] + 0.01;
            tim[k] = 1.1 * him[k] - 0.02;
            let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt();
            tlin[k] = mag * 0.9;
            tdb[k] = 20.0 * mag.log10() + 1.0;
        }
        let (target_re, target_im) = match kind {
            zym_circuit::BodeLossKind::ComplexMse => (&tre, Some(&tim)),
            zym_circuit::BodeLossKind::MagDbMse => (&tdb, None),
            zym_circuit::BodeLossKind::MagLinearMse => (&tlin, None),
        };
        let mut loss = vec![0.0; 1];
        let mut dc2 = vec![0.0; 1];
        let mut ar = vec![0.0; nf];
        let mut ai = vec![0.0; nf];
        let mut grads = vec![0.0; base.len()];
        plan.solve_dc_ac_bode_mse_vjp_into(
            &base,
            1,
            &omegas,
            kind,
            target_re,
            target_im.map(|v| v.as_slice()),
            Some(&weights),
            &mut loss,
            &mut dc2,
            &mut ar,
            &mut ai,
            &mut grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("bode loss vjp");

        // Manual loss + cotangents.
        let mut u = vec![0.0; nf];
        let mut v = vec![0.0; nf];
        let mut manual_loss = 0.0;
        for k in 0..nf {
            let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt().max(1e-300);
            let w = weights[k];
            let (uk, vk, l) = match kind {
                zym_circuit::BodeLossKind::ComplexMse => {
                    let er = hre[k] - tre[k];
                    let ei = him[k] - tim[k];
                    (w * 2.0 * er, w * 2.0 * ei, w * (er * er + ei * ei))
                }
                zym_circuit::BodeLossKind::MagDbMse => {
                    let e = 20.0 * mag.log10() - tdb[k];
                    let dm = w * 2.0 * e * 20.0 / std::f64::consts::LN_10 / mag;
                    (dm * hre[k] / mag, dm * him[k] / mag, w * e * e)
                }
                zym_circuit::BodeLossKind::MagLinearMse => {
                    let e = mag - tlin[k];
                    let dm = w * 2.0 * e;
                    (dm * hre[k] / mag, dm * him[k] / mag, w * e * e)
                }
            };
            u[k] = uk;
            v[k] = vk;
            manual_loss += l;
        }
        let mut gman = vec![0.0; base.len()];
        plan.solve_dc_ac_vjp_into(
            &base,
            1,
            &omegas,
            &u,
            &v,
            None,
            &mut dc2,
            &mut ar,
            &mut ai,
            &mut gman,
            &cfg,
            SimdMode::Off,
        )
        .expect("manual vjp");
        assert!(
            (loss[0] - manual_loss).abs() <= 1e-12 * manual_loss.abs().max(1e-300),
            "{kind:?} loss {:.12e} vs {manual_loss:.12e}",
            loss[0]
        );
        for p in 0..base.len() {
            let scale = gman[p].abs().max(1e-300);
            assert!(
                (grads[p] - gman[p]).abs() / scale < 1e-12,
                "{kind:?} grad {p}: {:.12e} vs {:.12e}",
                grads[p],
                gman[p]
            );
        }
    }
}

#[test]
fn coupled_vjp_batch_and_simd_modes_match() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let omegas = [
        2.0 * std::f64::consts::PI * 1e3,
        2.0 * std::f64::consts::PI * 1e5,
        2.0 * std::f64::consts::PI * 4.31e6,
    ];
    // Seven corners: perturb rc and rb, keep the rest fixed.
    let mut corners = Vec::new();
    for i in 0..7 {
        let mut p = base.clone();
        p[0] *= 1.0 + 0.03 * i as f64;
        p[3] *= 1.0 - 0.02 * i as f64;
        corners.extend_from_slice(&p);
    }
    let n_corners = 7;
    let nf = omegas.len();
    let n_params = base.len();
    let cot_re = vec![0.1f64; n_corners * nf];
    let cot_im = vec![-0.05f64; n_corners * nf];
    let cfg = DcSolveConfig::default();
    let run = |mode: SimdMode| {
        let mut dc = vec![0.0; n_corners];
        let mut ar = vec![0.0; n_corners * nf];
        let mut ai = vec![0.0; n_corners * nf];
        let mut g = vec![0.0; n_corners * n_params];
        plan.solve_dc_ac_vjp_into(
            &corners, n_corners, &omegas, &cot_re, &cot_im, None, &mut dc, &mut ar, &mut ai,
            &mut g, &cfg, mode,
        )
        .expect("batch vjp");
        (dc, ar, ai, g)
    };
    let reference = run(SimdMode::Off);
    for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
        if mode == SimdMode::Avx2 && !std::arch::is_x86_feature_detected!("avx2") {
            continue;
        }
        if mode == SimdMode::Avx512 && !std::arch::is_x86_feature_detected!("avx512f") {
            continue;
        }
        let got = run(mode);
        for case in 0..n_corners {
            let scale = reference.3[case * n_params..(case + 1) * n_params]
                .iter()
                .fold(0.0f64, |m, v| m.max(v.abs()))
                .max(1e-30);
            for m in 0..n_params {
                let a = reference.3[case * n_params + m];
                let b = got.3[case * n_params + m];
                assert!(
                    (a - b).abs() <= 1e-10 * scale,
                    "{mode:?} case {case} param {m}: {a:.12e} vs {b:.12e}"
                );
            }
        }
    }
    // Per-corner single solves must match the batch.
    for case in 0..n_corners {
        let p = &corners[case * n_params..(case + 1) * n_params];
        let mut dc = vec![0.0; 1];
        let mut ar = vec![0.0; nf];
        let mut ai = vec![0.0; nf];
        let mut g = vec![0.0; n_params];
        plan.solve_dc_ac_vjp_into(
            p,
            1,
            &omegas,
            &cot_re[case * nf..(case + 1) * nf],
            &cot_im[case * nf..(case + 1) * nf],
            None,
            &mut dc,
            &mut ar,
            &mut ai,
            &mut g,
            &cfg,
            SimdMode::Off,
        )
        .expect("single vjp");
        for m in 0..n_params {
            let scale = reference.3[case * n_params + m].abs().max(1e-30);
            assert!(
                (g[m] - reference.3[case * n_params + m]).abs() <= 1e-10 * scale,
                "case {case} param {m}: single {:.12e} vs batch {:.12e}",
                g[m],
                reference.3[case * n_params + m]
            );
        }
    }
}

fn mos_coupled_netlist() -> zym_circuit::NonlinearNetlist {
    use zym_circuit::{ElemValue, NonlinearNetlist};
    let mut net = NonlinearNetlist::new();
    let g = net.node("g");
    let d = net.node("d");
    let vdd = net.node("vdd");
    let beta = net.param("beta_n");
    let vth = net.param("vth_n");
    let lambda = net.param("lambda");
    let rd = net.param("rd");
    let vgg = net.param("vgg");
    let vddp = net.param("vdd");
    let cox = net.param("cox");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("mj");
    // Vgg is first so the compiled AC plan uses it as the unit excitation.
    net.add_vsrc(g, zym_circuit::GND, ElemValue::Sym(vgg));
    net.add_vsrc(vdd, zym_circuit::GND, ElemValue::Sym(vddp));
    net.add_resistor(vdd, d, ElemValue::Sym(rd));
    net.add_mosfet_smooth(
        d,
        g,
        zym_circuit::GND,
        ElemValue::Sym(beta),
        ElemValue::Sym(vth),
        ElemValue::Sym(lambda),
        1e-3,
    )
    .expect("mos");
    net.add_gate_charge(
        g,
        zym_circuit::GND,
        d,
        ElemValue::Sym(cox),
        ElemValue::from(0.0),
    )
    .expect("gate charge");
    net.add_junction_cap(
        zym_circuit::GND,
        d,
        ElemValue::Sym(cjo),
        ElemValue::Sym(vj),
        ElemValue::Sym(m),
        ElemValue::from(0.5),
    )
    .expect("cbd");
    net
}

#[test]
fn mos_gate_charge_coupled_vjp_matches_fd() {
    let mut net = mos_coupled_netlist();
    let probe = net.node("d");
    let plan = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let values: std::collections::HashMap<&str, f64> = [
        ("beta_n", 2.2e-3),
        ("vth_n", 0.45),
        ("lambda", 0.05),
        ("rd", 1.5e3),
        ("vgg", 0.9),
        ("vdd", 1.8),
        ("cox", 2e-12),
        ("cjo", 0.5e-12),
        ("vj", 0.8),
        ("mj", 0.5),
        ("vfb", 0.0),
    ]
    .into_iter()
    .collect();
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|n| {
            *values
                .get(n.as_str())
                .unwrap_or_else(|| panic!("param {n}"))
        })
        .collect();
    let omegas = [
        2.0 * std::f64::consts::PI * 1e3,
        2.0 * std::f64::consts::PI * 1e7,
    ];
    let nf = omegas.len();
    let zero = vec![0.0; nf];
    let cfg = tight_cfg();
    let mut dc = vec![0.0; 1];
    let mut hre = vec![0.0; nf];
    let mut him = vec![0.0; nf];
    let mut grad0 = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut grad0,
        &cfg,
        SimdMode::Off,
    )
    .expect("forward");
    let mut u = vec![0.0; nf];
    let mut v = vec![0.0; nf];
    for k in 0..nf {
        let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt();
        u[k] = hre[k] / mag;
        v[k] = him[k] / mag;
    }
    let mut grads = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &u,
        &v,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("vjp");
    let mut fds = vec![0.0f64; base.len()];
    for (p, name) in plan.param_names().iter().enumerate() {
        let rel = match name.as_str() {
            "vth_n" | "vgg" | "vdd" => 1e-4,
            "cox" | "cjo" => 1e-2,
            _ => 1e-3,
        };
        let h = if base[p] == 0.0 { 1e-4 } else { base[p] * rel };
        let eval = |off: f64| {
            let mut q = base.clone();
            q[p] += off;
            forward_mag(&net, &q, probe, &omegas).iter().sum::<f64>()
        };
        let fd = fd5(eval(-2.0 * h), eval(-h), eval(h), eval(2.0 * h), h);
        fds[p] = fd;
        let _ = name;
    }
    let scale = fds.iter().fold(0.0f64, |m, v| m.max(v.abs())).max(1e-300);
    for (p, name) in plan.param_names().iter().enumerate() {
        let fd = fds[p];
        if fd.abs() > 1e-9 * scale {
            let err = (grads[p] - fd).abs() / fd.abs();
            assert!(
                err < 1e-8,
                "{name}: vjp={:.10e} fd={fd:.10e} rel={err:.2e}",
                grads[p]
            );
        } else {
            // Structurally zero gradient (e.g. the gate charge does not reach
            // the drain): the VJP must be zero to the same scale.
            assert!(
                grads[p].abs() <= 1e-8 * scale,
                "{name}: vjp={:.10e} but fd={fd:.10e}",
                grads[p]
            );
        }
    }
}

fn diode_tank_netlist() -> zym_circuit::NonlinearNetlist {
    use zym_circuit::{ElemValue, NonlinearNetlist};
    use zym_core::RegionKind;
    let mut net = NonlinearNetlist::new();
    let in_n = net.node("in");
    let n = net.node("n");
    let out = net.node("out");
    let vbias = net.param("vbias");
    let r = net.param("r");
    let l = net.param("l");
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    let tt = net.param("tt");
    let cjo2 = net.param("cjo2");
    let vj2 = net.param("vj2");
    let m2 = net.param("m2");
    let c = net.param("c");
    net.add_vsrc(in_n, zym_circuit::GND, ElemValue::Sym(vbias));
    net.add_resistor(in_n, n, ElemValue::Sym(r));
    net.add_inductor(n, out, ElemValue::Sym(l));
    net.add_capacitor(out, zym_circuit::GND, ElemValue::Sym(c));
    net.add_diode_with_cap(
        out,
        zym_circuit::GND,
        ElemValue::Sym(is),
        ElemValue::Sym(nvt),
        ElemValue::Sym(cjo),
        ElemValue::Sym(vj),
        ElemValue::Sym(m),
        ElemValue::from(0.5),
        ElemValue::Sym(tt),
    )
    .expect("diode");
    net.add_junction_cap(
        out,
        zym_circuit::GND,
        ElemValue::Sym(cjo2),
        ElemValue::Sym(vj2),
        ElemValue::Sym(m2),
        ElemValue::from(0.5),
    )
    .expect("varactor");
    // Behavioral B current: 1 mS * tanh(V(out)/0.1).
    let v = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
    let scaled = net.arena().mul(
        RegionKind::Base,
        &[v, net.arena().rat(RegionKind::Base, 1, 10)],
    );
    let tanh = net
        .arena()
        .intern_fun(RegionKind::Base, zym_core::FunKind::Tanh, &[scaled]);
    let coeff = net.arena().rat(RegionKind::Base, 1, 1000);
    let cur = net.arena().mul(RegionKind::Base, &[coeff, tanh]);
    net.add_nonlinear_current(out, zym_circuit::GND, &[(out, zym_circuit::GND)], cur);
    net
}

#[test]
fn diode_varactor_b_source_coupled_vjp_matches_fd() {
    let mut net = diode_tank_netlist();
    let probe = net.node("out");
    let plan = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let values: std::collections::HashMap<&str, f64> = [
        ("vbias", 0.35),
        ("r", 50.0),
        ("l", 100e-9),
        ("is", 1e-14),
        ("nvt", 0.025_864_917),
        ("cjo", 2e-12),
        ("vj", 0.7),
        ("m", 0.333),
        ("tt", 1e-9),
        ("cjo2", 5e-12),
        ("vj2", 0.7),
        ("m2", 0.45),
        ("c", 2e-12),
    ]
    .into_iter()
    .collect();
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|n| {
            *values
                .get(n.as_str())
                .unwrap_or_else(|| panic!("param {n}"))
        })
        .collect();
    let omegas = [
        2.0 * std::f64::consts::PI * 1e6,
        2.0 * std::f64::consts::PI * 5e7,
        2.0 * std::f64::consts::PI * 2e8,
    ];
    let nf = omegas.len();
    let zero = vec![0.0; nf];
    let cfg = tight_cfg();
    let mut dc = vec![0.0; 1];
    let mut hre = vec![0.0; nf];
    let mut him = vec![0.0; nf];
    let mut g0 = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut g0,
        &cfg,
        SimdMode::Off,
    )
    .expect("forward");
    let mut u = vec![0.0; nf];
    let mut v = vec![0.0; nf];
    for k in 0..nf {
        let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt();
        u[k] = hre[k] / mag;
        v[k] = him[k] / mag;
    }
    // Combined DC + AC loss: |H| + 2 * V_dc.
    let dc_cot = [2.0f64];
    let mut grads = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &u,
        &v,
        Some(&dc_cot),
        &mut dc,
        &mut hre,
        &mut him,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("combined vjp");
    let dpl = NonlinearDcPlan::compile(&net).expect("plan");
    let fwd = |params: &[f64]| -> f64 {
        let sol = dpl.solve_single(params, &cfg, SimdMode::Off).expect("dc");
        let ac = dpl
            .linearize_ac_plan(
                &sol,
                params,
                zym_circuit::AcPlanConfig::new(probe, zym_circuit::GND),
            )
            .expect("ac");
        let h: f64 = ac
            .sweep(&omegas)
            .expect("sweep")
            .into_iter()
            .map(|z| (z[0] * z[0] + z[1] * z[1]).sqrt())
            .sum();
        h + 2.0 * sol[probe.0 as usize - 1]
    };
    for (p, name) in plan.param_names().iter().enumerate() {
        let rel = match name.as_str() {
            "vbias" | "nvt" => 1e-4,
            "is" => 3e-3,
            "vj" | "vj2" | "m" | "m2" => 1e-3,
            "cjo" | "cjo2" | "c" | "l" | "tt" | "r" => 3e-3,
            _ => 1e-3,
        };
        let h = base[p] * rel;
        let eval = |off: f64| {
            let mut q = base.clone();
            q[p] += off;
            fwd(&q)
        };
        let fd = fd5(eval(-2.0 * h), eval(-h), eval(h), eval(2.0 * h), h);
        let rel_err = (grads[p] - fd).abs() / fd.abs().max(1e-300);
        assert!(
            rel_err < 1e-8,
            "{name}: vjp={:.10e} fd={fd:.10e} rel={rel_err:.2e}",
            grads[p]
        );
    }
}

#[test]
fn multi_parameter_linear_elements_match_fd() {
    use zym_circuit::ElemValue;
    use zym_core::RegionKind;
    let mut net = zym_circuit::NonlinearNetlist::new();
    let in_n = net.node("in");
    let out = net.node("out");
    let r0 = net.param("r0");
    let r1 = net.param("r1");
    let c0 = net.param("c0");
    let c1 = net.param("c1");
    let l0 = net.param("l0");
    let l1 = net.param("l1");
    let a = net.arena();
    let rk = RegionKind::Base;
    let r_expr = a.mul(rk, &[a.intern_sym(rk, r0), a.intern_sym(rk, r1)]);
    let c_expr = a.mul(rk, &[a.intern_sym(rk, c0), a.intern_sym(rk, c1)]);
    let l_expr = a.mul(rk, &[a.intern_sym(rk, l0), a.intern_sym(rk, l1)]);
    net.add_vsrc(in_n, zym_circuit::GND, ElemValue::from(1.0));
    net.add_resistor(in_n, out, ElemValue::Expr(r_expr));
    net.add_capacitor(out, zym_circuit::GND, ElemValue::Expr(c_expr));
    net.add_inductor(out, zym_circuit::GND, ElemValue::Expr(l_expr));
    let probe = out;
    let plan = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let names = plan.param_names();
    let values: std::collections::HashMap<&str, f64> = [
        ("r0", 100.0),
        ("r1", 10.0),
        ("c0", 1e-9),
        ("c1", 2.0),
        ("l0", 1e-6),
        ("l1", 3.0),
    ]
    .into_iter()
    .collect();
    let base: Vec<f64> = names
        .iter()
        .map(|n| {
            *values
                .get(n.as_str())
                .unwrap_or_else(|| panic!("param {n}"))
        })
        .collect();
    let omegas = [
        2.0 * std::f64::consts::PI * 1e5,
        2.0 * std::f64::consts::PI * 1e7,
    ];
    let nf = omegas.len();
    let zero = vec![0.0; nf];
    let cfg = tight_cfg();
    let mut dc = vec![0.0; 1];
    let mut hre = vec![0.0; nf];
    let mut him = vec![0.0; nf];
    let mut g0 = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut g0,
        &cfg,
        SimdMode::Off,
    )
    .expect("forward");
    let mut u = vec![0.0; nf];
    let mut v = vec![0.0; nf];
    for k in 0..nf {
        let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt();
        u[k] = hre[k] / mag;
        v[k] = him[k] / mag;
    }
    let mut grads = vec![0.0; base.len()];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &u,
        &v,
        None,
        &mut dc,
        &mut hre,
        &mut him,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("vjp");
    for (p, name) in names.iter().enumerate() {
        let h = if base[p] == 0.0 { 1e-6 } else { base[p] * 1e-4 };
        let eval = |off: f64| {
            let mut q = base.clone();
            q[p] += off;
            forward_mag(&net, &q, probe, &omegas).iter().sum::<f64>()
        };
        let fd = fd5(eval(-2.0 * h), eval(-h), eval(h), eval(2.0 * h), h);
        let rel = (grads[p] - fd).abs() / fd.abs().max(1e-300);
        assert!(
            rel < 1e-8,
            "{name}: vjp={:.10e} fd={fd:.10e} rel={rel:.2e}",
            grads[p]
        );
    }
}

#[test]
fn coupled_vjp_simd_parity_across_odd_shapes() {
    let config = SpiceParseConfig {
        symbolic_params: vec![
            "rc".into(),
            "cje".into(),
            "cjc".into(),
            "rb".into(),
            "vbb".into(),
            "vcc".into(),
            "is".into(),
            "bf".into(),
            "tf".into(),
        ],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base = base_values(&plan);
    let cfg = DcSolveConfig::default();
    let run = |n_corners: usize, n_freq: usize, mode: SimdMode| {
        let omegas: Vec<f64> = (0..n_freq)
            .map(|k| 2.0 * std::f64::consts::PI * 1e3 * 1.31f64.powi(k as i32))
            .collect();
        let mut corners = Vec::with_capacity(n_corners * base.len());
        for case in 0..n_corners {
            for (p, &v) in base.iter().enumerate() {
                corners.push(v * (1.0 + 1e-3 * ((case * 7 + p) as f64)));
            }
        }
        let ac_len = n_corners * n_freq;
        let cot_re: Vec<f64> = (0..ac_len).map(|i| 0.1 + 1e-3 * i as f64).collect();
        let cot_im: Vec<f64> = (0..ac_len).map(|i| -0.05 - 1e-3 * i as f64).collect();
        let mut dc = vec![0.0; n_corners];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut grads = vec![0.0; n_corners * base.len()];
        plan.solve_dc_ac_vjp_into(
            &corners, n_corners, &omegas, &cot_re, &cot_im, None, &mut dc, &mut ar, &mut ai,
            &mut grads, &cfg, mode,
        )
        .expect("vjp");
        (dc, ar, ai, grads)
    };
    let compare = |a: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>),
                   b: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>),
                   label: &str| {
        for (x, y) in a.3.iter().zip(&b.3) {
            assert!(
                (x - y).abs() <= 1e-10 * x.abs().max(1.0),
                "{label}: {x:.12e} vs {y:.12e}"
            );
        }
        for (x, y) in a.1.iter().zip(&b.1) {
            assert!((x - y).abs() <= 1e-10 * x.abs().max(1.0), "{label} ac_re");
        }
        for (x, y) in a.2.iter().zip(&b.2) {
            assert!((x - y).abs() <= 1e-10 * x.abs().max(1.0), "{label} ac_im");
        }
        for (x, y) in a.0.iter().zip(&b.0) {
            assert!((x - y).abs() <= 1e-10 * x.abs().max(1.0), "{label} dc");
        }
    };
    for &n_corners in &[1usize, 3, 4, 7, 8, 9, 17] {
        let reference = run(n_corners, 5, SimdMode::Off);
        for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
            if !mode.is_available() {
                continue;
            }
            compare(
                &reference,
                &run(n_corners, 5, mode),
                &format!("{n_corners} corners {mode:?}"),
            );
        }
    }
    for &n_freq in &[1usize, 3, 5, 8, 9, 17, 64] {
        let reference = run(3, n_freq, SimdMode::Off);
        for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
            if !mode.is_available() {
                continue;
            }
            compare(
                &reference,
                &run(3, n_freq, mode),
                &format!("{n_freq} freqs {mode:?}"),
            );
        }
    }
}

#[test]
fn ground_first_linear_elements_contribute() {
    use zym_circuit::{ElemValue, NonlinearNetlist};
    let mut net = NonlinearNetlist::new();
    let in_n = net.node("in");
    let out = net.node("out");
    let r = net.param("r");
    let c = net.param("c");
    let r2 = net.param("r2");
    net.add_vsrc(in_n, zym_circuit::GND, ElemValue::from(1.0));
    net.add_resistor(in_n, out, ElemValue::Sym(r));
    // Both terminals written with ground first: the stamp must still exist.
    net.add_capacitor(zym_circuit::GND, out, ElemValue::Sym(c));
    net.add_resistor(zym_circuit::GND, out, ElemValue::Sym(r2));
    let plan = net
        .compile_dc_ac_adjoint_plan(&[out])
        .expect("coupled plan");
    let base = vec![1e3, 1e-9, 1e4];
    let omegas = [2.0 * std::f64::consts::PI * 1e5];
    let zero = [0.0];
    let mut dc = vec![0.0; 1];
    let mut ar = vec![0.0; 1];
    let mut ai = vec![0.0; 1];
    let mut g0 = vec![0.0; 3];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &zero,
        &zero,
        None,
        &mut dc,
        &mut ar,
        &mut ai,
        &mut g0,
        &DcSolveConfig::default(),
        SimdMode::Off,
    )
    .expect("forward");
    let mag = (ar[0] * ar[0] + ai[0] * ai[0]).sqrt();
    let mut g = vec![0.0; 3];
    plan.solve_dc_ac_vjp_into(
        &base,
        1,
        &omegas,
        &[ar[0] / mag],
        &[ai[0] / mag],
        None,
        &mut dc,
        &mut ar,
        &mut ai,
        &mut g,
        &DcSolveConfig::default(),
        SimdMode::Off,
    )
    .expect("vjp");
    for (p, name) in plan.param_names().iter().enumerate() {
        let h = base[p] * 1e-3;
        let eval = |offset: f64| {
            let mut q = base.clone();
            q[p] += offset;
            let mut d = vec![0.0; 1];
            let mut rr = vec![0.0; 1];
            let mut ii = vec![0.0; 1];
            let mut gg = vec![0.0; 3];
            plan.solve_dc_ac_vjp_into(
                &q,
                1,
                &omegas,
                &zero,
                &zero,
                None,
                &mut d,
                &mut rr,
                &mut ii,
                &mut gg,
                &tight_cfg(),
                SimdMode::Off,
            )
            .expect("forward");
            (rr[0] * rr[0] + ii[0] * ii[0]).sqrt()
        };
        let fd = fd5(eval(-2.0 * h), eval(-h), eval(h), eval(2.0 * h), h);
        let rel = (g[p] - fd).abs() / fd.abs().max(1e-300);
        assert!(rel < 1e-8, "{name}: vjp={} fd={fd} rel={rel}", g[p]);
    }
}
