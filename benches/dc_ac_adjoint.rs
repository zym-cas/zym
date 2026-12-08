//! Batch C11: compiled O(1) coupled DC→AC total-derivative adjoint.
//!
//! Custom harness (no criterion) so exact release numbers are printed.
//! The benchmark measures every backend in one process; run it twice to cover
//! both thread counts:
//!
//! ```bash
//! cargo bench --bench dc_ac_adjoint
//! RAYON_NUM_THREADS=1 cargo bench --bench dc_ac_adjoint
//! ```

use std::time::Instant;

use zym_circuit::{AcPlanConfig, DcSolveConfig, ElemValue, NonlinearNetlist, SimdMode, GND};

const MODES: [(&str, SimdMode); 4] = [
    ("scalar", SimdMode::Off),
    ("avx2", SimdMode::Avx2),
    ("avx512", SimdMode::Avx512),
    ("auto", SimdMode::Auto),
];

fn best<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn reps() -> usize {
    match std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(1) => 3,
        _ => 5,
    }
}

fn base_params(names: &[String]) -> Vec<f64> {
    names
        .iter()
        .map(|name| match name.as_str() {
            "vgg" => 0.9,
            "vdd" => 1.8,
            "vj1" | "vj2" | "vj" => 0.8,
            "mj1" | "mj2" | "mj" => 0.5,
            "cox" => 2e-12,
            "cjo" => 0.5e-12,
            "cjo1" | "cjo2" => 0.5e-12,
            name if name.starts_with("vth") => 0.45,
            name if name.starts_with("lambda") => 0.05,
            name if name.starts_with("beta") => 5.5e-3,
            name if name.starts_with("rd") => 1.5e3,
            name if name.starts_with("cox") => 2e-12,
            name if name.starts_with("cjo") => 0.5e-12,
            other => panic!("no base value for {other}"),
        })
        .collect()
}

fn two_stage_miller() -> NonlinearNetlist {
    let mut net = NonlinearNetlist::new();
    let g = net.node("g");
    let d1 = net.node("d1");
    let d2 = net.node("d2");
    let vdd = net.node("vdd");
    let names = [
        "beta1", "vth1", "lambda1", "rd1", "cox1", "cjo1", "vj1", "mj1", "beta2", "vth2",
        "lambda2", "rd2", "cox2", "cjo2", "vj2", "mj2", "vgg", "vdd",
    ];
    let p: Vec<_> = names.iter().map(|n| net.param(n)).collect();
    let sym = |i: usize| ElemValue::Sym(p[i]);
    net.add_vsrc(g, GND, sym(16));
    net.add_vsrc(vdd, GND, sym(17));
    net.add_resistor(vdd, d1, sym(3));
    net.add_mosfet_smooth(d1, g, GND, sym(0), sym(1), sym(2), 1e-3)
        .unwrap();
    net.add_gate_charge(g, GND, d1, sym(4), ElemValue::from(0.0))
        .unwrap();
    net.add_junction_cap(GND, d1, sym(5), sym(6), sym(7), ElemValue::from(0.5))
        .unwrap();
    net.add_capacitor(d1, d2, ElemValue::from(1e-12));
    net.add_resistor(vdd, d2, sym(11));
    net.add_mosfet_smooth(d2, d1, GND, sym(8), sym(9), sym(10), 1e-3)
        .unwrap();
    net.add_gate_charge(d1, GND, d2, sym(12), ElemValue::from(0.0))
        .unwrap();
    net.add_junction_cap(GND, d2, sym(13), sym(14), sym(15), ElemValue::from(0.5))
        .unwrap();
    net
}

fn ten_stage_chain() -> NonlinearNetlist {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let mut prev = net.node("in");
    let mut names = vec!["vgg".to_string(), "vdd".to_string()];
    for _ in 0..10 {
        names.push(format!("beta{}", names.len()));
        names.push(format!("rd{}", names.len()));
    }
    names.push("cox".into());
    names.push("cjo".into());
    names.push("vj".into());
    names.push("mj".into());
    let p: Vec<_> = names.iter().map(|n| net.param(n)).collect();
    net.add_vsrc(prev, GND, ElemValue::Sym(p[0]));
    net.add_vsrc(vdd, GND, ElemValue::Sym(p[1]));
    let n = p.len();
    let cox = ElemValue::Sym(p[n - 4]);
    let cjo = ElemValue::Sym(p[n - 3]);
    let vj = ElemValue::Sym(p[n - 2]);
    let mj = ElemValue::Sym(p[n - 1]);
    let mut beta_base = 2;
    for stage in 0..10 {
        let d = net.node(&format!("d{stage}"));
        net.add_resistor(vdd, d, ElemValue::Sym(p[beta_base + 1]));
        net.add_mosfet_smooth(
            d,
            prev,
            GND,
            ElemValue::Sym(p[beta_base]),
            ElemValue::from(0.45),
            ElemValue::from(0.05),
            1e-3,
        )
        .unwrap();
        net.add_gate_charge(prev, GND, d, cox, ElemValue::from(0.0))
            .unwrap();
        net.add_junction_cap(GND, d, cjo, vj, mj, ElemValue::from(0.5))
            .unwrap();
        prev = d;
        beta_base += 2;
    }
    net
}

fn main() {
    let cfg = DcSolveConfig::default();
    let reps = reps();
    println!("threads = {}", zym_core::configured_num_threads());

    // ------------------------------------------------------------------
    // 1. Single-corner 2-stage Miller CMOS amplifier, 256 frequencies.
    // ------------------------------------------------------------------
    let mut net = two_stage_miller();
    let probe = net.node("d2");
    let dc_plan = zym_circuit::NonlinearDcPlan::compile(&net).expect("dc plan");
    let base = base_params(
        &dc_plan
            .param_names()
            .iter()
            .map(|n| n.to_string())
            .collect::<Vec<_>>(),
    );
    let template = dc_plan
        .compile_ac_template(AcPlanConfig::new(probe, GND))
        .expect("ac template");
    let n_freq = 256;
    let omegas: Vec<f64> = (0..n_freq)
        .map(|k| 2.0 * std::f64::consts::PI * 1e3 * 1.1f64.powi(k as i32))
        .collect();
    let coupled = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let fd_calls = 2 * coupled.num_params() + 1;

    println!(
        "\n== 1 corner x {n_freq} freqs, {} params, {} stamps ==",
        coupled.num_params(),
        coupled.num_stamps()
    );
    println!(
        "overhead = (forward+VJP) / forward, with `forward` the compiled coupled pass;\n\
         `vs plain` is the same VJP against a standalone `dc_then_ac` sweep."
    );
    println!(
        "{:<8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "mode", "fwd ms", "cpl fwd", "cpl+vjp", "overhead", "vs plain", "FD x"
    );

    for (name, mode) in MODES {
        if !mode.is_available() {
            continue;
        }
        let mut values = vec![0.0; template.value_count()];
        let mut hre = vec![0.0; n_freq];
        let mut him = vec![0.0; n_freq];
        let solve_forward = |values: &mut [f64], hre: &mut [f64], him: &mut [f64]| {
            let sol = dc_plan.solve_single(&base, &cfg, mode).expect("dc");
            template
                .linearize_values_into(&sol, &base, mode, values)
                .expect("linearize");
            template
                .ac_plan()
                .sweep_corners_into_with_mode(values, 1, &omegas, hre, him, mode)
                .expect("ac");
        };
        solve_forward(&mut values, &mut hre, &mut him);
        let forward_s = best(reps, || solve_forward(&mut values, &mut hre, &mut him));

        let mut dc = vec![0.0; 1];
        let mut ar = vec![0.0; n_freq];
        let mut ai = vec![0.0; n_freq];
        let mut grads = vec![0.0; coupled.num_params()];
        let zero = vec![0.0; n_freq];
        let mut cot_re = vec![0.0; n_freq];
        let mut cot_im = vec![0.0; n_freq];
        for k in 0..n_freq {
            let mag = (hre[k] * hre[k] + him[k] * him[k]).sqrt().max(1e-300);
            cot_re[k] = hre[k] / mag;
            cot_im[k] = him[k] / mag;
        }
        let mut vjp = |cot_re: &[f64], cot_im: &[f64], grads: &mut [f64]| {
            coupled
                .solve_dc_ac_vjp_into(
                    &base, 1, &omegas, cot_re, cot_im, None, &mut dc, &mut ar, &mut ai, grads,
                    &cfg, mode,
                )
                .expect("coupled vjp");
        };
        vjp(&zero, &zero, &mut grads);
        let coupled_fwd_s = best(reps, || vjp(&zero, &zero, &mut grads));
        vjp(&cot_re, &cot_im, &mut grads);
        let vjp_s = best(reps, || vjp(&cot_re, &cot_im, &mut grads));
        println!(
            "{:<8} {:>10.4} {:>10.4} {:>10.4} {:>9.3}x {:>9.3}x {:>9.1}x",
            name,
            forward_s * 1e3,
            coupled_fwd_s * 1e3,
            vjp_s * 1e3,
            vjp_s / coupled_fwd_s,
            vjp_s / forward_s,
            fd_calls as f64 * forward_s / vjp_s
        );
    }

    // ------------------------------------------------------------------
    // 2. Batch PVT: 256 corners x 64 frequencies, 10-stage chain.
    // ------------------------------------------------------------------
    let mut net = ten_stage_chain();
    let probe = net.node("d9");
    let dc_plan = zym_circuit::NonlinearDcPlan::compile(&net).expect("dc plan");
    let names: Vec<String> = dc_plan.param_names().to_vec();
    let base = base_params(&names);
    let template = dc_plan
        .compile_ac_template(AcPlanConfig::new(probe, GND))
        .expect("ac template");
    let n_corners = 256;
    let n_freq = 64;
    let omegas: Vec<f64> = (0..n_freq)
        .map(|k| 2.0 * std::f64::consts::PI * 1e3 * 1.15f64.powi(k as i32))
        .collect();
    let mut corners = Vec::with_capacity(n_corners * base.len());
    for case in 0..n_corners {
        for (p, &v) in base.iter().enumerate() {
            let wobble = 1.0 + 0.02 * (((case * 37 + p * 11) % 97) as f64 / 97.0 - 0.5);
            corners.push(v * wobble);
        }
    }
    let coupled = net
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let fd_calls = 2 * coupled.num_params() + 1;

    println!(
        "\n== {n_corners} corners x {n_freq} freqs, {} params, {} stamps, 10-stage chain ==",
        coupled.num_params(),
        coupled.num_stamps()
    );
    println!(
        "overhead = (forward+VJP) / forward, with `forward` the compiled coupled pass;\n\
         `vs plain` is the same VJP against a standalone `dc_then_ac` sweep."
    );
    println!(
        "{:<8} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "mode", "fwd ms", "cpl fwd", "cpl+vjp", "overhead", "vs plain", "FD x"
    );

    for (name, mode) in MODES {
        if !mode.is_available() {
            continue;
        }
        let mut x = vec![0.0; n_corners * dc_plan.unknowns()];
        let mut values = vec![0.0; n_corners * template.value_count()];
        let mut hre = vec![0.0; n_corners * n_freq];
        let mut him = vec![0.0; n_corners * n_freq];
        let forward_batch =
            |x: &mut [f64], values: &mut [f64], hre: &mut [f64], him: &mut [f64]| {
                dc_plan
                    .solve_batch_into(&corners, n_corners, x, &cfg, mode)
                    .expect("dc batch");
                template
                    .linearize_values_batch(x, &corners, n_corners, mode, values)
                    .expect("linearize batch");
                template
                    .ac_plan()
                    .sweep_corners_into_with_mode(values, n_corners, &omegas, hre, him, mode)
                    .expect("ac batch");
            };
        forward_batch(&mut x, &mut values, &mut hre, &mut him);
        let forward_s = best(reps, || {
            forward_batch(&mut x, &mut values, &mut hre, &mut him)
        });

        let mut dc = vec![0.0; n_corners];
        let mut ar = vec![0.0; n_corners * n_freq];
        let mut ai = vec![0.0; n_corners * n_freq];
        let mut grads = vec![0.0; n_corners * coupled.num_params()];
        let zero = vec![0.0; n_corners * n_freq];
        let mut cot_re = vec![0.0; n_corners * n_freq];
        let mut cot_im = vec![0.0; n_corners * n_freq];
        for case in 0..n_corners {
            for k in 0..n_freq {
                let idx = case * n_freq + k;
                let mag = (hre[idx] * hre[idx] + him[idx] * him[idx])
                    .sqrt()
                    .max(1e-300);
                cot_re[idx] = hre[idx] / mag;
                cot_im[idx] = him[idx] / mag;
            }
        }
        let mut vjp = |cot_re: &[f64], cot_im: &[f64], grads: &mut [f64]| {
            coupled
                .solve_dc_ac_vjp_into(
                    &corners, n_corners, &omegas, cot_re, cot_im, None, &mut dc, &mut ar, &mut ai,
                    grads, &cfg, mode,
                )
                .expect("coupled batch vjp");
        };
        vjp(&zero, &zero, &mut grads);
        let coupled_fwd_s = best(reps, || vjp(&zero, &zero, &mut grads));
        vjp(&cot_re, &cot_im, &mut grads);
        let vjp_s = best(reps, || vjp(&cot_re, &cot_im, &mut grads));
        println!(
            "{:<8} {:>10.4} {:>10.4} {:>10.4} {:>9.3}x {:>9.3}x {:>9.1}x",
            name,
            forward_s * 1e3,
            coupled_fwd_s * 1e3,
            vjp_s * 1e3,
            vjp_s / coupled_fwd_s,
            vjp_s / forward_s,
            fd_calls as f64 * forward_s / vjp_s
        );
    }
}
