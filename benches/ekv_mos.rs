//! Batch C12b/C12d throughput: four-terminal EKV MOSFET across transient, PVT
//! DC+AC+noise adjoints and harmonic balance, measured twice -- with the
//! pre-C12d defaults and with all five C12d short-channel terms active -- so
//! the bypass overhead is a measured number rather than a claim.
//!
//! Run with `cargo +1.100.1 bench --bench ekv_mos`.
//! Set `RAYON_NUM_THREADS=1` or `16` to record the 1t / 16t rows.

use std::time::Instant;

use zym_circuit::ekv::{EkvMosValues, EPS_OX};
use zym_circuit::hb::{HarmonicBalancePlan, HbConfig, HbLinearSolver};
use zym_circuit::noise::{NoiseConfig, NoisePlan};
use zym_circuit::{
    DcSolveConfig, ElemValue, InitialCondition, NodeId, NonlinearDcPlan, NonlinearNetlist,
    NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod, GND,
};

fn ekv_values(net: &mut NonlinearNetlist) -> EkvMosValues {
    let mut values = EkvMosValues::new();
    values.w = ElemValue::Sym(net.param("w"));
    values.l = ElemValue::Sym(net.param("l"));
    values.kp = ElemValue::Sym(net.param("kp"));
    values.vto = ElemValue::Sym(net.param("vto"));
    values.n = ElemValue::Sym(net.param("n"));
    values.lambda = ElemValue::Sym(net.param("lam"));
    values.dvt = ElemValue::Sym(net.param("dvt"));
    values.dbeta = ElemValue::Sym(net.param("dbeta"));
    values.cox = ElemValue::Sym(net.param("cox"));
    values.ut = ElemValue::Numeric(zym_circuit::ekv::EKV_DEFAULT_UT);
    values
}

/// Short-channel level applied to a device template.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ScLevel {
    /// Every extension at its bypass value: the pre-C12d graph.
    Off,
    /// The five C12d empirical terms only.
    C12d,
    /// C12d plus the C12f core EKV 2.6/3.0 terms (`n0`, `ucrit`, `dl`, `dlc`).
    C12f,
}

/// Applies one short-channel level to a device template.
fn apply_short_channel(values: &mut EkvMosValues, level: ScLevel) {
    if level == ScLevel::Off {
        return;
    }
    values.dibl = ElemValue::Numeric(0.03);
    values.theta = ElemValue::Numeric(0.4);
    values.lambda_clm = ElemValue::Numeric(0.15);
    values.v_clm = ElemValue::Numeric(0.3);
    values.ntnoi = ElemValue::Numeric(3.5);
    if level == ScLevel::C12f {
        values.n0 = ElemValue::Numeric(1.25);
        values.ucrit = ElemValue::Numeric(3e6);
        values.dl = ElemValue::Numeric(25e-9);
        values.dlc = ElemValue::Numeric(20e-9);
        values.gamma = ElemValue::Numeric(0.35);
        values.phi = ElemValue::Numeric(0.7);
    }
}

/// Nine EKV PVT / Pelgrom device parameters plus any trailing per-corner
/// parameters (`cl`, `vg`, ...) in registration order.
fn corner_values(n: usize, extras: &[fn(usize, usize) -> f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for c in 0..n {
        let scale = 1.0 + 0.01 * c as f64;
        out.extend([
            20e-6 * scale,
            1e-6 * scale,
            1e-4 * scale,
            0.5 * scale,
            1.3 + 0.001 * c as f64,
            0.02 * scale,
            0.01 * (c as f64 / n as f64),
            0.05 * scale,
            EPS_OX / 1e-7,
        ]);
        for extra in extras {
            out.push(extra(c, n));
        }
    }
    out
}

/// Five-stage EKV CMOS chain (10 devices) driven by a clock step.
fn ekv_ring_chain(stages: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let clk = net.node("clk");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_pulse(
        clk,
        GND,
        0.0,
        1.8,
        0.0,
        20e-12,
        20e-12,
        f64::INFINITY,
        1.0 / 2e9,
    );
    let p_cl = net.param("cl");
    let mut nmos = EkvMosValues::new();
    nmos.w = ElemValue::Numeric(4e-6);
    nmos.l = ElemValue::Numeric(1e-6);
    nmos.kp = ElemValue::Numeric(1e-4);
    nmos.vto = ElemValue::Numeric(0.45);
    nmos.n = ElemValue::Numeric(1.3);
    nmos.cox = ElemValue::Numeric(EPS_OX / 1e-7);
    nmos.ut = ElemValue::Numeric(zym_circuit::ekv::EKV_DEFAULT_UT);
    let mut pmos = nmos.clone();
    pmos.polarity = zym_circuit::MosPolarity::Pmos;
    pmos.w = ElemValue::Numeric(8e-6);
    let mut node = clk;
    for stage in 0..stages {
        let next = net.node(&format!("n{stage}"));
        net.add_ekv_mos_values(next, node, GND, GND, &nmos)
            .expect("nmos");
        net.add_ekv_mos_values(next, node, vdd, vdd, &pmos)
            .expect("pmos");
        net.add_capacitor(next, GND, ElemValue::Sym(p_cl));
        node = next;
    }
    (net, node.0 as usize - 1)
}

/// EKV differential pair with 1000 PVT + Pelgrom corners.
fn ekv_diff_pair(level: ScLevel) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let tail = net.node("tail");
    let g1 = net.node("g1");
    let g2 = net.node("g2");
    let o1 = net.node("o1");
    let o2 = net.node("o2");
    net.add_vsrc(vdd, GND, 1.8);
    let p_vg = net.param("vg");
    net.add_vsrc(g1, GND, p_vg);
    net.add_vsrc(g2, GND, p_vg);
    net.add_resistor(vdd, o1, 10_000.0);
    net.add_resistor(vdd, o2, 10_000.0);
    net.add_resistor(tail, GND, 2_000.0);
    let mut values = ekv_values(&mut net);
    values.cox = ElemValue::Numeric(EPS_OX / 1e-7);
    apply_short_channel(&mut values, level);
    net.add_ekv_mos_values(o1, g1, tail, tail, &values)
        .expect("m1");
    net.add_ekv_mos_values(o2, g2, tail, tail, &values)
        .expect("m2");
    net.add_capacitor(o1, GND, 1e-12);
    (net, o1.0 as usize - 1)
}

/// Two-stage EKV RF amplifier for harmonic balance.
fn ekv_rf_amp() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let o1 = net.node("o1");
    let o2 = net.node("o2");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_sine(vin, GND, 0.8, 0.02, 1.0e8, 0.0, 0.0, 0.0);
    net.add_resistor(vdd, o1, 4_700.0);
    net.add_resistor(vdd, o2, 4_700.0);
    let mut values = ekv_values(&mut net);
    values.cox = ElemValue::Numeric(EPS_OX / 1e-7);
    let mut stage2 = values.clone();
    stage2.w = ElemValue::Numeric(40e-6);
    net.add_ekv_mos_values(o1, vin, GND, GND, &values)
        .expect("m1");
    net.add_ekv_mos_values(o2, o1, GND, GND, &stage2)
        .expect("m2");
    net.add_capacitor(o2, GND, 1e-12);
    (net, o2.0 as usize - 1)
}

fn main() {
    let modes = [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ];
    println!(
        "threads={} simd_avx2={} simd_avx512={}",
        zym_core::configured_num_threads(),
        SimdMode::Avx2.is_available(),
        SimdMode::Avx512.is_available()
    );

    // ------------------------------------------------------------------
    // 1. Five-stage EKV CMOS chain transient: 256 corners x 500 steps.
    // ------------------------------------------------------------------
    {
        let (net, probe) = ekv_ring_chain(5);
        let cfg = TransientConfig {
            method: TransientMethod::Bdf2,
            ic: InitialCondition::DcOp,
            ..Default::default()
        };
        let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("transient");
        let n_corners = 256usize;
        let n_steps = 500usize;
        // Only the load capacitor is symbolic in the chain netlist.
        let corners = vec![1e-12; n_corners];
        let n_params = plan.param_count();
        let mut values = vec![0.0; n_corners * (n_steps + 1)];
        let dloss = vec![1.0; n_corners * (n_steps + 1)];
        let mut grads = vec![0.0; n_corners * n_params];
        println!(
            "\nEKV 5-stage CMOS chain transient: {n_corners} corners x {n_steps} steps, \
             {n_params} params, {} unknowns",
            plan.unknowns()
        );
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let _ = plan
                .solve_fixed_step_into(
                    &corners,
                    n_corners,
                    None,
                    5.0e-9,
                    n_steps,
                    &[probe],
                    &mut values,
                    mode,
                )
                .expect("warm");
            let _ = plan.solve_fixed_step_vjp_into(
                &corners,
                5.0e-9,
                n_steps,
                &[probe],
                &dloss,
                &mut values,
                &mut grads,
                &cfg,
                mode,
            );
            let reps = 8;
            let t0 = Instant::now();
            for _ in 0..reps {
                plan.solve_fixed_step_into(
                    &corners,
                    n_corners,
                    None,
                    5.0e-9,
                    n_steps,
                    &[probe],
                    &mut values,
                    mode,
                )
                .expect("forward");
            }
            let fwd = t0.elapsed().as_secs_f64() / reps as f64;
            // The VJP is one corner-block at a time in this API.
            let t1 = Instant::now();
            for _ in 0..reps {
                plan.solve_fixed_step_vjp_into(
                    &corners,
                    5.0e-9,
                    n_steps,
                    &[probe],
                    &dloss,
                    &mut values,
                    &mut grads,
                    &cfg,
                    mode,
                )
                .expect("vjp");
            }
            let vjp = t1.elapsed().as_secs_f64() / reps as f64;
            println!(
                "  {mode:?}: forward {:.2} ms, forward+VJP {:.2} ms ({:.2}x), \
                 {:.1} Msamples/s",
                fwd * 1e3,
                vjp * 1e3,
                vjp / fwd,
                (n_corners * n_steps) as f64 / fwd / 1e6
            );
        }
    }

    // ------------------------------------------------------------------
    // 2. EKV differential amplifier: 1000 PVT + Pelgrom corners,
    //    DC + AC + input-referred noise throughput.
    // ------------------------------------------------------------------
    for level in [ScLevel::Off, ScLevel::C12d, ScLevel::C12f] {
        let (net, probe) = ekv_diff_pair(level);
        let dc = NonlinearDcPlan::compile(&net).expect("dc");
        let n_corners = 1000usize;
        let corners = corner_values(n_corners, &[|c, n| 0.8 + 0.01 * c as f64 / n as f64]);
        let n_params = dc.param_count();
        let coupled = net
            .compile_dc_ac_adjoint_plan(&[NodeId(probe as u32 + 1)])
            .expect("coupled");
        let noise = NoisePlan::compile(&net, NoiseConfig::new(NodeId(probe as u32 + 1), GND))
            .expect("noise");
        let omegas = [
            2.0 * std::f64::consts::PI * 1e6,
            2.0 * std::f64::consts::PI * 1e8,
        ];
        let freqs: Vec<f64> = (0..32)
            .map(|k| 10f64.powf(3.0 + 6.0 * k as f64 / 31.0))
            .collect();
        let mut sol = vec![0.0; 8 * dc.unknowns()];
        let mut iters = vec![0usize; 8];
        let mut res = vec![f64::INFINITY; 8];
        let mut conv = vec![false; 8];
        let mut dc_out = vec![0.0; 8];
        let mut hre = vec![0.0; 8 * omegas.len()];
        let mut him = vec![0.0; 8 * omegas.len()];
        let mut grads = vec![0.0; 8 * n_params];
        let zero = vec![0.0; 8 * omegas.len()];
        let mut onoise = vec![0.0; 8 * freqs.len()];
        let mut inoise = vec![0.0; 8 * freqs.len()];
        let mut gain = vec![0.0; 8 * freqs.len()];
        println!(
            "\nEKV differential pair ({}): {n_corners} PVT+Pelgrom corners, \
             {n_params} params, DC + 2-point AC + {}-point noise",
            match level {
                ScLevel::Off => "pre-C12d defaults",
                ScLevel::C12d => "C12d short channel",
                ScLevel::C12f => "C12f core EKV 2.6/3.0",
            },
            freqs.len()
        );
        let dcfg = DcSolveConfig::default();
        for mode in modes {
            if !mode.is_available() {
                continue;
            }
            let cases = match mode {
                SimdMode::Off => 1,
                SimdMode::Avx2 => 4,
                _ => 8,
            };
            let c = &corners[..cases * n_params];
            let reps = 64;
            // Warm.
            let _ = dc.solve_batch_into_with_status(
                c, cases, None, &mut sol, &mut iters, &mut res, &mut conv, &dcfg, mode,
            );
            let t0 = Instant::now();
            for _ in 0..reps {
                let _ = dc
                    .solve_batch_into_with_status(
                        c, cases, None, &mut sol, &mut iters, &mut res, &mut conv, &dcfg, mode,
                    )
                    .expect("dc");
            }
            let dc_ms = t0.elapsed().as_secs_f64() / reps as f64 * 1e3;
            let _ = coupled.solve_dc_ac_vjp_into(
                c,
                cases,
                &omegas,
                &zero,
                &zero,
                None,
                &mut dc_out,
                &mut hre,
                &mut him,
                &mut grads,
                &dcfg,
                mode,
            );
            let t1 = Instant::now();
            for _ in 0..(reps / 4) {
                coupled
                    .solve_dc_ac_vjp_into(
                        c,
                        cases,
                        &omegas,
                        &zero,
                        &zero,
                        None,
                        &mut dc_out,
                        &mut hre,
                        &mut him,
                        &mut grads,
                        &dcfg,
                        mode,
                    )
                    .expect("dc-ac vjp");
            }
            let ac_ms = t1.elapsed().as_secs_f64() / (reps / 4) as f64 * 1e3;
            let _ = noise.solve_noise_into(
                c,
                cases,
                &freqs,
                &mut onoise,
                &mut inoise,
                &mut gain,
                &dcfg,
                mode,
            );
            let t2 = Instant::now();
            for _ in 0..(reps / 4) {
                noise
                    .solve_noise_into(
                        c,
                        cases,
                        &freqs,
                        &mut onoise,
                        &mut inoise,
                        &mut gain,
                        &dcfg,
                        mode,
                    )
                    .expect("noise");
            }
            let noise_ms = t2.elapsed().as_secs_f64() / (reps / 4) as f64 * 1e3;
            println!(
                "  {mode:?}: DC {dc_ms:.3} ms, DC→AC+VJP {ac_ms:.3} ms, noise {noise_ms:.3} ms, \
                 {:.2} corner-us total",
                (dc_ms + ac_ms + noise_ms) * 1e3 / cases as f64
            );
        }
    }

    // ------------------------------------------------------------------
    // 3. EKV two-stage RF amplifier: HB H = 15, 256 corners.
    // ------------------------------------------------------------------
    {
        let (net, probe) = ekv_rf_amp();
        let cfg = HbConfig {
            f0: 1.0e8,
            harmonics: 15,
            linear_solver: HbLinearSolver::Auto,
            ..Default::default()
        };
        let plan = HarmonicBalancePlan::compile(&net, &cfg).expect("hb");
        let n_corners = 256usize;
        // Only the load capacitor is symbolic in the chain netlist.
        let corners = corner_values(n_corners, &[]);
        let n_params = plan.param_count();
        let len = plan.solution_len();
        let k = len / plan.unknowns();
        let mut spectra = vec![0.0; n_corners * len];
        let dloss: Vec<f64> = (0..n_corners * k)
            .map(|j| 1.0 - 0.1 * (j % k) as f64)
            .collect();
        let mut probes = vec![0.0; n_corners * k];
        let mut grads = vec![0.0; n_corners * n_params];
        println!(
            "\nEKV 2-stage RF amp HB: H=15, {n_corners} corners, {n_params} params, \
             {} unknowns",
            plan.unknowns()
        );
        let t0 = Instant::now();
        let r = plan
            .solve_batch_into(&corners, n_corners, &mut spectra)
            .expect("hb");
        let fwd = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let rv = plan
            .solve_batch_vjp_into(&corners, &[probe], &dloss, &mut probes, &mut grads)
            .expect("hb vjp");
        let vjp = t1.elapsed().as_secs_f64();
        println!(
            "  forward {:.2} ms ({:.2} ms/corner, failed {}), forward+VJP {:.2} ms ({:.2}x)",
            fwd * 1e3,
            fwd * 1e3 / n_corners as f64,
            r.failed,
            vjp * 1e3,
            vjp / fwd
        );
        println!("  vjp failed {}", rv.failed);
    }
}
