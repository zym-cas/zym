//! Batch C9 A/B: compiled lockstep Harmonic Balance (periodic steady state)
//! and its exact frequency-domain adjoint.
//!
//! Custom harness (no criterion) so exact release numbers are printed.
//!
//! ```bash
//! cargo bench --bench harmonic_balance
//! RAYON_NUM_THREADS=1 cargo bench --bench harmonic_balance
//! RAYON_NUM_THREADS=16 cargo bench --bench harmonic_balance
//! ```

use std::time::Instant;

use zym_circuit::{
    HarmonicBalancePlan, HbConfig, HbLinearSolver, InitialCondition, NonlinearNetlist,
    NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod, GND,
};
use zym_core::{ExprId, RegionKind};

fn best<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let start = Instant::now();
        f();
        best = best.min(start.elapsed().as_secs_f64());
    }
    best
}

fn ms(seconds: f64) -> f64 {
    seconds * 1e3
}

/// Best-of repetitions: long single-threaded runs need only a couple.
fn reps() -> usize {
    match std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(1) => 2,
        _ => 5,
    }
}

fn threads() -> usize {
    match std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    {
        Some(n) if n > 0 => n,
        _ => std::thread::available_parallelism().map_or(1, |n| n.get()),
    }
}

fn mode_name(mode: SimdMode) -> &'static str {
    match mode {
        SimdMode::Off => "scalar",
        SimdMode::Avx2 => "avx2",
        SimdMode::Avx512 => "avx512",
        SimdMode::Auto => "auto",
    }
}

fn modes() -> Vec<SimdMode> {
    let mut out = vec![SimdMode::Off];
    if SimdMode::Avx2.is_available() {
        out.push(SimdMode::Avx2);
    }
    if SimdMode::Avx512.is_available() {
        out.push(SimdMode::Avx512);
    }
    out.push(SimdMode::Auto);
    out
}

fn plan(
    net: &NonlinearNetlist,
    f0: f64,
    harmonics: usize,
    solver: HbLinearSolver,
    mode: SimdMode,
) -> HarmonicBalancePlan {
    let config = HbConfig::new(f0, harmonics)
        .with_linear_solver(solver)
        .with_simd(mode);
    HarmonicBalancePlan::compile(net, &config).expect("harmonic balance plan")
}

/// Expression of a parameter symbol.
fn expr(net: &mut NonlinearNetlist, name: &str) -> ExprId {
    let sym = net.param(name);
    net.arena().intern_sym(RegionKind::Base, sym)
}

// ----------------------------------------------------------------------
// 1. High-Q varactor-tuned RF tank (Q = 50 at 1 GHz)
// ----------------------------------------------------------------------

const F0_TANK: f64 = 100.0e6;

/// `I_amp` into a parallel `L || R_p || C` tank with a reverse-biased varactor
/// diode. At 100 MHz `R_p / (w L) = 50`: the ringing envelope decays with a
/// 16-cycle time constant, so the transient needs ~100 cycles to settle.
fn varactor_tank() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let tank = net.node("tank");
    let bias = net.node("vbias");
    let p_bias = net.param("vbias");
    let p_iamp = net.param("iamp");
    net.add_vsrc(bias, GND, p_bias);
    let i_amp = net.arena().intern_sym(RegionKind::Base, p_iamp);
    net.add_isrc_sine_expr(GND, tank, ExprId::ZERO, i_amp, F0_TANK);
    let l = net.param("l");
    let rp = net.param("rp");
    let cf = net.param("cf");
    net.add_inductor(tank, GND, l);
    net.add_resistor(tank, GND, rp);
    net.add_capacitor(tank, GND, cf);
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    net.add_diode_with_cap(tank, bias, is, nvt, cjo, vj, m, 0.5, 0.0)
        .expect("varactor");
    (net, tank.0 as usize - 1)
}

fn tank_corner(plan: &HarmonicBalancePlan) -> Vec<f64> {
    // Reverse bias 5 V: C_var(-5 V) = 51 pF * 0.389 = 19.8 pF, which with the
    // 5.3 pF fixed capacitor resonates with 100 nH at 100 MHz; 300 uA into
    // 3.14 kOhm swings ~0.9 V.
    plan.param_names()
        .iter()
        .map(|name| match name.as_str() {
            "vbias" => 5.0,
            "iamp" => 300.0e-6,
            "l" => 100.0e-9,
            "rp" => 3.14e3,
            "cf" => 5.3e-12,
            "cjo" => 51.0e-12,
            "vj" => 0.7,
            "m" => 0.45,
            "is" => 1.0e-15,
            "nvt" => 2.0 * 0.025_852,
            other => panic!("unexpected tank parameter '{other}'"),
        })
        .collect()
}

fn bench_tank() {
    println!("\n=== 1. High-Q varactor tank (Q = 50, 100 MHz): HB vs transient settling ===");
    let (net, probe) = varactor_tank();
    let harmonics = 15usize;
    let hb = plan(
        &net,
        F0_TANK,
        harmonics,
        HbLinearSolver::Auto,
        SimdMode::Auto,
    );
    assert_eq!(hb.num_samples(), 64, "H = 15 defaults to M = 64");
    let params = tank_corner(&hb);
    println!(
        "  circuit: {} unknowns, {} devices, {} charges, K = {}, M = {}",
        hb.unknowns(),
        hb.device_count(),
        hb.charge_count(),
        hb.spectrum_len(),
        hb.num_samples()
    );
    let amplitude = |spectrum: &[f64]| hb.harmonic_mag_phase(spectrum, probe, 1).0;
    let x = hb.solve_single(&params).expect("hb solve");
    let hb_amp = amplitude(&x);
    let (hb_thd, _) = (hb.thd(&x, probe), ());
    println!(
        "  HB: |V_1| = {hb_amp:.6} V, THD = {:.3e}, residual {:.2e}, {:.3} ms",
        hb_thd,
        hb.residual_inf_norm(&x, &params).expect("residual"),
        ms(best(reps(), || {
            hb.solve_single(&params).expect("hb solve");
        }))
    );

    // Transient: step until the last period matches the HB waveform to 1 %.
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        ..Default::default()
    };
    let tran = NonlinearTransientPlan::compile(&net, cfg).expect("tran");
    let steps_per_period = 512usize;
    let mut settled = None;
    for periods in [8usize, 16, 32, 64, 96, 128, 192, 256] {
        let steps = periods * steps_per_period;
        let (values, stats) = tran
            .solve_fixed_step(
                &params,
                1,
                None,
                periods as f64 / F0_TANK,
                steps,
                &[probe],
                SimdMode::Auto,
            )
            .expect("tran");
        assert_eq!(stats.failed, 0, "{stats:?}");
        let last = &values[steps + 1 - steps_per_period..=steps];
        // Fundamental phasor of the last period.
        let n = steps_per_period as f64;
        let mut c1 = 0.0;
        let mut s1 = 0.0;
        for (i, &v) in last.iter().enumerate() {
            let angle = 2.0 * std::f64::consts::PI * i as f64 / n;
            c1 += 2.0 / n * v * angle.cos();
            s1 += 2.0 / n * v * angle.sin();
        }
        let amp = c1.hypot(s1);
        let error = (amp - hb_amp).abs() / hb_amp;
        println!(
            "  transient {periods:3} periods ({steps:6} steps): |V_1| = {amp:.6} V \
             ({:.2} % from HB)",
            error * 1e2
        );
        if error < 0.002 {
            settled = Some(periods);
            break;
        }
    }
    let periods = settled.expect("the transient never settled within 0.2 % of HB");
    let steps = periods * steps_per_period;
    println!("  settled after {periods} cycles ({steps} BDF-2 steps at {steps_per_period}/period)");
    // Every backend mode: single-corner HB against the settled transient run.
    println!(
        "  {:7} {:>10} {:>12} {:>9} {:>10}",
        "backend", "HB (ms)", "transient", "speedup", "|V1| (V)"
    );
    let mut worst_deviation = 0.0f64;
    for &mode in &modes() {
        let hb_mode = plan(&net, F0_TANK, harmonics, HbLinearSolver::Auto, mode);
        let x_mode = hb_mode.solve_single(&params).expect("hb solve");
        let amp_mode = hb_mode.harmonic_mag_phase(&x_mode, probe, 1).0;
        worst_deviation = worst_deviation.max((amp_mode - hb_amp).abs() / hb_amp);
        let hb_time = best(reps(), || {
            hb_mode.solve_single(&params).expect("hb solve");
        });
        let tran_time = best(reps(), || {
            tran.solve_fixed_step(
                &params,
                1,
                None,
                periods as f64 / F0_TANK,
                steps,
                &[probe],
                mode,
            )
            .expect("tran");
        });
        println!(
            "  {:7} {:10.3} {:12.3} {:8.1}x {:10.6}",
            mode_name(mode),
            ms(hb_time),
            ms(tran_time),
            tran_time / hb_time,
            amp_mode
        );
    }
    assert!(
        worst_deviation < 1e-9,
        "the backends disagree on |V1| by {worst_deviation:e}"
    );
}

// ----------------------------------------------------------------------
// 2. RF diode clipper / mixer with junction charge
// ----------------------------------------------------------------------

const F0_RF: f64 = 1.0e6;

/// Series `R`, diode with the full depletion + diffusion charge, shunt `C`,
/// driven by a symbolic-amplitude sine.
fn clipper() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let voff = expr(&mut net, "voff");
    let amp = expr(&mut net, "amp");
    net.add_vsrc_sine_expr(vin, GND, voff, amp, F0_RF);
    let r = net.param("r");
    net.add_resistor(vin, out, r);
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    let tt = net.param("tt");
    net.add_diode_with_cap(out, GND, is, nvt, cjo, vj, m, 0.5, tt)
        .expect("diode");
    let c = net.param("c");
    net.add_capacitor(out, GND, c);
    (net, out.0 as usize - 1)
}

const CLIPPER_BASE: [(&str, f64); 10] = [
    ("amp", 2.0),
    ("voff", 0.05),
    ("r", 50.0),
    ("is", 1.0e-12),
    ("nvt", 2.0 * 0.025_852),
    ("cjo", 1.0e-12),
    ("vj", 0.7),
    ("m", 0.35),
    ("tt", 0.5e-9),
    ("c", 1.0e-9),
];

fn clipper_corners(plan: &HarmonicBalancePlan, cases: usize) -> Vec<f64> {
    let names: Vec<String> = plan.param_names().to_vec();
    let mut out = Vec::with_capacity(cases * names.len());
    for case in 0..cases {
        let t = case as f64 / cases as f64;
        let wobble = 1.0 + 0.2 * ((case * 37) % 17) as f64 / 17.0 - 0.1;
        for name in &names {
            let base = CLIPPER_BASE
                .iter()
                .find(|(n, _)| n == name)
                .unwrap_or_else(|| panic!("unexpected parameter '{name}'"))
                .1;
            let value = match name.as_str() {
                "amp" => 0.5 + 7.5 * t,    // 0.5 .. 8 V drive
                "voff" => -0.1 + 0.2 * t,  // bias
                "is" => 1.0e-12 * wobble,  // saturation current
                "tt" => 0.5e-9 * wobble,   // transit time
                "cjo" => 1.0e-12 * wobble, // junction capacitance
                _ => base,
            };
            out.push(value);
        }
    }
    out
}

fn bench_clipper(n_corners: usize) {
    println!(
        "\n=== 2. RF diode clipper / mixer (H = 15, M = 64) x {n_corners} PVT / Pin corners ==="
    );
    let (net, probe) = clipper();
    let corners = {
        let probe_plan = plan(&net, F0_RF, 15, HbLinearSolver::Auto, SimdMode::Auto);
        clipper_corners(&probe_plan, n_corners)
    };
    let n_params = {
        let p = HarmonicBalancePlan::compile(&net, &HbConfig::new(F0_RF, 15)).expect("probe plan");
        p.param_count()
    };
    let mut d_loss = vec![0.0f64; n_corners * 31];
    for case in 0..n_corners {
        // d |V_1| / d(coefficients): the fundamental cosine / sine weights.
        d_loss[case * 31 + 1] = 1.0;
        d_loss[case * 31 + 2] = 1.0;
    }
    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        for &mode in &modes() {
            let p = plan(&net, F0_RF, 15, solver, mode);
            let mut out = vec![0.0f64; n_corners * p.solution_len()];
            let mut probes = vec![0.0f64; n_corners * p.spectrum_len()];
            let mut grads = vec![0.0f64; n_corners * n_params];
            let forward = best(reps(), || {
                let result = p
                    .solve_batch_into(&corners, n_corners, &mut out)
                    .expect("forward");
                assert_eq!(result.failed, 0, "{result:?}");
            });
            let adjoint = best(reps(), || {
                let result = p
                    .solve_batch_vjp_into(&corners, &[probe], &d_loss, &mut probes, &mut grads)
                    .expect("vjp");
                assert_eq!(result.failed, 0, "{result:?}");
            });
            let fd = forward * n_params as f64;
            println!(
                "  {:7} {:12} forward {:8.3} ms | fwd+VJP {:8.3} ms | overhead {:.2}x | \
                 FD baseline {:9.2} ms | speedup {:6.1}x",
                mode_name(mode),
                match solver {
                    HbLinearSolver::DirectSparse => "direct",
                    _ => "gmres",
                },
                ms(forward),
                ms(adjoint),
                adjoint / forward,
                ms(fd),
                fd / adjoint
            );
        }
    }
}

// ----------------------------------------------------------------------
// 3. Two-stage CMOS RF amplifier with gate charges
// ----------------------------------------------------------------------

fn cmos_amplifier() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let n1 = net.node("n1");
    let out = net.node("out");
    let p_vdd = net.param("vdd");
    net.add_vsrc(vdd, GND, p_vdd);
    let vbias = expr(&mut net, "vbias");
    let amp = expr(&mut net, "amp");
    net.add_vsrc_sine_expr(vin, GND, vbias, amp, F0_RF);
    for (stage, (drain, load)) in [(n1, "r1"), (out, "r2")].into_iter().enumerate() {
        let gate = if stage == 0 { vin } else { n1 };
        let beta = net.param(&format!("beta{}", stage + 1));
        let vth = net.param(&format!("vth{}", stage + 1));
        net.add_mosfet_smooth(drain, gate, GND, beta, vth, 0.02, 0.05)
            .expect("nmos");
        let cox = net.param(&format!("cox{}", stage + 1));
        net.add_gate_charge(gate, GND, drain, cox, -0.4)
            .expect("gate charge");
        let load = net.param(load);
        net.add_resistor(drain, vdd, load);
        let c = net.param(&format!("c{}", stage + 1));
        net.add_capacitor(drain, GND, c);
    }
    (net, out.0 as usize - 1)
}

fn amplifier_corners(plan: &HarmonicBalancePlan, cases: usize) -> Vec<f64> {
    let names: Vec<String> = plan.param_names().to_vec();
    let mut out = Vec::with_capacity(cases * names.len());
    for case in 0..cases {
        let t = case as f64 / cases as f64;
        let wobble = 1.0 + 0.1 * ((case * 29) % 13) as f64 / 13.0 - 0.05;
        for name in &names {
            let value = match name.as_str() {
                "vdd" => 3.3 + 0.2 * t,
                "vbias" => 0.95 + 0.1 * t,
                "amp" => 0.05 + 0.15 * t,
                "r1" => 5.0e3 * wobble,
                "r2" => 680.0 * wobble,
                "beta1" => 2.0e-3 * wobble,
                "beta2" => 3.0e-3 * wobble,
                "vth1" => 0.5 + 0.02 * t,
                "vth2" => 0.5 - 0.02 * t,
                "cox1" => 2.0e-13 * wobble,
                "cox2" => 1.5e-13 * wobble,
                "c1" => 0.2e-12,
                "c2" => 0.15e-12,
                other => panic!("unexpected parameter '{other}'"),
            };
            out.push(value);
        }
    }
    out
}

fn bench_amplifier(cases: usize) {
    println!("\n=== 3. Two-stage CMOS RF amplifier with gate charges x {cases} corners ===");
    let (net, probe) = cmos_amplifier();
    for harmonics in [7usize, 15] {
        println!("  -- H = {harmonics} --");
        let reference = plan(
            &net,
            F0_RF,
            harmonics,
            HbLinearSolver::DirectSparse,
            SimdMode::Auto,
        );
        println!(
            "     {} unknowns, {} devices, {} charges, K = {}, M = {}",
            reference.unknowns(),
            reference.device_count(),
            reference.charge_count(),
            reference.spectrum_len(),
            reference.num_samples()
        );
        let corners = amplifier_corners(&reference, cases);
        for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
            for &mode in &modes() {
                let p = plan(&net, F0_RF, harmonics, solver, mode);
                let (k, n_params) = (p.spectrum_len(), p.param_count());
                let mut out = vec![0.0f64; cases * p.solution_len()];
                // `d|V1|/d(coefficients)` of the output node.
                let mut d_loss = vec![0.0f64; cases * k];
                for case in 0..cases {
                    d_loss[case * k + 1] = 1.0;
                    d_loss[case * k + 2] = 1.0;
                }
                let mut probes = vec![0.0f64; cases * k];
                let mut grads = vec![0.0f64; cases * n_params];
                let forward = best(reps(), || {
                    let result = p
                        .solve_batch_into(&corners, cases, &mut out)
                        .expect("forward");
                    assert_eq!(result.failed, 0, "{result:?}");
                });
                let adjoint = best(reps(), || {
                    let result = p
                        .solve_batch_vjp_into(&corners, &[probe], &d_loss, &mut probes, &mut grads)
                        .expect("vjp");
                    assert_eq!(result.failed, 0, "{result:?}");
                });
                let fd = forward * n_params as f64;
                println!(
                    "     {:7} {:6} forward {:7.3} ms | fwd+VJP {:7.3} ms | overhead {:.2}x | \
                     FD baseline {:8.2} ms | speedup {:5.1}x | {:6.2} us/corner",
                    mode_name(mode),
                    if solver == HbLinearSolver::DirectSparse {
                        "direct"
                    } else {
                        "gmres"
                    },
                    ms(forward),
                    ms(adjoint),
                    adjoint / forward,
                    ms(fd),
                    fd / adjoint,
                    ms(forward) * 1e3 / cases as f64
                );
            }
        }
    }
}

// ----------------------------------------------------------------------
// 4. 50-node RF filter ladder + nonlinear active stage
// ----------------------------------------------------------------------

fn rf_filter(stages: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let p_amp = net.param("amp");
    let amp = net.arena().intern_sym(RegionKind::Base, p_amp);
    net.add_vsrc_sine_expr(vin, GND, ExprId::ZERO, amp, F0_RF);
    let r = net.param("r");
    let c = net.param("c");
    let mut prev = vin;
    for _ in 0..stages {
        let node = net.add_node();
        net.add_resistor(prev, node, r);
        net.add_capacitor(node, GND, c);
        prev = node;
    }
    // Nonlinear active stage: a diode clipper plus a load resistor.
    let is = net.param("is");
    let nvt = net.param("nvt");
    let cjo = net.param("cjo");
    let vj = net.param("vj");
    let m = net.param("m");
    let tt = net.param("tt");
    net.add_diode_with_cap(prev, GND, is, nvt, cjo, vj, m, 0.5, tt)
        .expect("diode");
    let rl = net.param("rl");
    net.add_resistor(prev, GND, rl);
    (net, prev.0 as usize - 1)
}

fn filter_corners(plan: &HarmonicBalancePlan, cases: usize) -> Vec<f64> {
    let names: Vec<String> = plan.param_names().to_vec();
    let mut out = Vec::with_capacity(cases * names.len());
    for case in 0..cases {
        let t = case as f64 / cases as f64;
        let wobble = 1.0 + 0.1 * ((case * 19) % 11) as f64 / 11.0 - 0.05;
        for name in &names {
            out.push(match name.as_str() {
                "amp" => 0.5 + 2.0 * t,
                "r" => 10.0 * wobble,
                "c" => 10.0e-12 * wobble,
                "is" => 1.0e-12,
                "nvt" => 2.0 * 0.025_852,
                "cjo" => 1.0e-12 * wobble,
                "vj" => 0.7,
                "m" => 0.35,
                "tt" => 0.5e-9,
                "rl" => 1.0e3,
                other => panic!("unexpected parameter '{other}'"),
            });
        }
    }
    out
}

fn bench_filter(stages: usize, cases: usize) {
    println!(
        "\n=== 4. {stages}-node RF filter ladder + nonlinear stage (H = 15) x {cases} corners ==="
    );
    let (net, _probe) = rf_filter(stages);
    let reference = plan(
        &net,
        F0_RF,
        15,
        HbLinearSolver::DirectSparse,
        SimdMode::Auto,
    );
    println!(
        "  {} unknowns, K = {}, M = {}, N*K = {}",
        reference.unknowns(),
        reference.spectrum_len(),
        reference.num_samples(),
        reference.unknowns() * reference.spectrum_len()
    );
    let corners = filter_corners(&reference, cases);
    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        for &mode in &modes() {
            let p = plan(&net, F0_RF, 15, solver, mode);
            let mut out = vec![0.0f64; cases * p.solution_len()];
            let forward = best(reps(), || {
                let result = p
                    .solve_batch_into(&corners, cases, &mut out)
                    .expect("forward");
                assert_eq!(result.failed, 0, "{result:?}");
            });
            println!(
                "  {:7} {:6} forward {:8.3} ms | {:6.2} us/corner",
                mode_name(mode),
                if solver == HbLinearSolver::DirectSparse {
                    "direct"
                } else {
                    "gmres"
                },
                ms(forward),
                ms(forward) * 1e3 / cases as f64
            );
        }
    }
}

// ----------------------------------------------------------------------
// 5. Lockstep scaling: 1 .. 64 corners of the clipper
// ----------------------------------------------------------------------

fn bench_lockstep() {
    println!("\n=== 5. Lockstep scaling: clipper (H = 15), one fixed set of 8 corner rows ===");
    let (net, _probe) = clipper();
    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        for &mode in &modes() {
            let p = plan(&net, F0_RF, 15, solver, mode);
            // The same eight `Pin` rows repeated, so only the corner count and
            // the block decomposition change between runs.
            let rows = clipper_corners(&p, 8);
            let counts: &[usize] = if threads() == 1 {
                &[1, 8, 64]
            } else {
                &[1, 8, 64, 512]
            };
            for &cases in counts {
                let copies = cases.div_ceil(8);
                let mut corners = Vec::with_capacity(cases * p.param_count());
                for copy in 0..copies {
                    let _ = copy;
                    corners.extend_from_slice(&rows);
                }
                corners.truncate(cases * p.param_count());
                let mut out = vec![0.0f64; cases * p.solution_len()];
                let forward = best(reps(), || {
                    let result = p
                        .solve_batch_into(&corners, cases, &mut out)
                        .expect("forward");
                    assert_eq!(result.failed, 0, "{result:?}");
                });
                println!(
                    "  {:7} {:6} {:3} corner(s) {:9.3} ms | {:6.2} us/corner | lanes {}",
                    mode_name(mode),
                    if solver == HbLinearSolver::DirectSparse {
                        "direct"
                    } else {
                        "gmres"
                    },
                    cases,
                    ms(forward),
                    ms(forward) * 1e3 / cases as f64,
                    p.lanes()
                );
            }
        }
    }
}

// ----------------------------------------------------------------------
// 6. Ordered RF power sweep: warm-started `solve_sweep_into`
// ----------------------------------------------------------------------

fn bench_sweep(n_corners: usize) {
    println!("\n=== 6. Ordered Pin sweep vs unordered batch (H = 15, M = 64) x {n_corners} ===");
    let (net, _probe) = clipper();
    let base = {
        let p = plan(&net, F0_RF, 15, HbLinearSolver::Auto, SimdMode::Auto);
        let names = p.param_names().to_vec();
        names
            .iter()
            .map(|name| {
                CLIPPER_BASE
                    .iter()
                    .find(|(n, _)| n == name)
                    .map(|(_, v)| *v)
                    .expect("clipper parameter")
            })
            .collect::<Vec<f64>>()
    };
    let sweep_index = {
        let p = plan(&net, F0_RF, 15, HbLinearSolver::Auto, SimdMode::Auto);
        p.param_names()
            .iter()
            .position(|n| n == "amp")
            .expect("amp parameter")
    };
    // One ordered `Pin` ramp, so the batch and the sweep solve the same rows.
    let sweep: Vec<f64> = (0..n_corners)
        .map(|case| 0.5 + 7.5 * case as f64 / (n_corners - 1) as f64)
        .collect();
    let corners: Vec<f64> = sweep
        .iter()
        .flat_map(|&amp| {
            let mut row = base.clone();
            row[sweep_index] = amp;
            row
        })
        .collect();
    for solver in [HbLinearSolver::DirectSparse] {
        for &mode in &modes() {
            let p = plan(&net, F0_RF, 15, solver, mode);
            let index = p
                .param_names()
                .iter()
                .position(|n| n == "amp")
                .expect("amp parameter");
            assert_eq!(index, sweep_index);
            let mut batch_out = vec![0.0f64; n_corners * p.solution_len()];
            let mut sweep_out = vec![0.0f64; n_corners * p.solution_len()];
            let batch = best(reps(), || {
                let result = p
                    .solve_batch_into(&corners, n_corners, &mut batch_out)
                    .expect("forward");
                assert_eq!(result.failed, 0, "{result:?}");
            });
            let ordered = best(reps(), || {
                let result = p
                    .solve_sweep_into(index, &sweep, &base, &mut sweep_out)
                    .expect("sweep");
                assert_eq!(result.failed, 0, "{result:?}");
            });
            let mut gap = 0.0f64;
            for (a, b) in batch_out.iter().zip(sweep_out.iter()) {
                gap = gap.max((a - b).abs());
            }
            assert!(gap < 1e-10, "sweep differs from the batch by {gap:e}");
            println!(
                "  {:7} {:6} batch {:8.3} ms | sweep {:8.3} ms | {:6.2} us/point | \
                 speedup {:5.2}x | sweep-vs-batch {gap:.1e}",
                mode_name(mode),
                if solver == HbLinearSolver::DirectSparse {
                    "direct"
                } else {
                    "gmres"
                },
                ms(batch),
                ms(ordered),
                ms(ordered) * 1e3 / n_corners as f64,
                batch / ordered,
            );
        }
    }
}

fn main() {
    println!("Harmonic Balance A/B (release, {} thread(s))", threads());
    // `ZYM_HB_SECTIONS=2,4,5` runs a subset while iterating on one stage.
    let wanted: Option<Vec<u32>> = std::env::var("ZYM_HB_SECTIONS")
        .ok()
        .map(|v| v.split(',').filter_map(|s| s.trim().parse().ok()).collect());
    let run = |section: u32| match &wanted {
        Some(list) => list.contains(&section),
        None => true,
    };
    if run(1) {
        bench_tank();
    }
    if run(2) {
        bench_clipper(1000);
    }
    if run(3) {
        bench_amplifier(256);
    }
    if run(4) {
        bench_filter(50, 64);
    }
    if run(5) {
        bench_lockstep();
    }
    if run(6) {
        bench_sweep(1000);
    }
}
