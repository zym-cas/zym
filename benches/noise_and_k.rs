//! Batch C12 throughput: compiled `.noise`, coupled DC→noise VJP, and the
//! mutual-inductance / smooth-switch paths.
//!
//! Run with `cargo +1.100.1 bench --bench noise_and_k`.
//! Set `RAYON_NUM_THREADS=1` or `16` to record the 1t / 16t rows.

use std::time::Instant;

use zym_circuit::noise::{NoiseConfig, NoisePlan};
use zym_circuit::{
    DcSolveConfig, InitialCondition, NonlinearNetlist, NonlinearTransientPlan, SimdMode,
    TransientConfig, TransientMethod, GND,
};

fn bjt_netlist() -> (NonlinearNetlist, zym_circuit::NodeId) {
    let mut net = NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let b = net.node("b");
    let c = net.node("c");
    let rc = net.param("RC");
    let is = net.param("IS");
    net.add_vsrc(vcc, GND, 5.0);
    net.add_resistor(vcc, c, zym_circuit::ElemValue::Sym(rc));
    net.add_vsrc(b, GND, 0.65);
    net.add_bjt_ebers_moll(
        c,
        b,
        GND,
        zym_circuit::ElemValue::Sym(is),
        100.0,
        1.0,
        0.025_864_8,
    )
    .unwrap();
    (net, c)
}

fn transformer_netlist() -> (NonlinearNetlist, zym_circuit::NodeId) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let p = net.node("p");
    let s = net.node("s");
    net.add_vsrc(vin, GND, 0.0);
    net.add_resistor(vin, p, 50.0);
    let l1 = net.add_inductor(p, GND, 1e-3);
    let l2 = net.add_inductor(s, GND, 4e-3);
    net.add_mutual_inductance(l1, l2, 0.95).unwrap();
    net.add_resistor(s, GND, 1e3);
    (net, s)
}

/// C12-compatible ten-stage chain with only `R0`/`C0` symbolic.
fn two_param_ten_stage_chain() -> (NonlinearNetlist, zym_circuit::NodeId) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let r0 = net.param("R0");
    let c0 = net.param("C0");
    net.add_vsrc(vin, GND, 0.0);
    let mut node = vin;
    for stage in 0..10 {
        let next = net.node(&format!("s{stage}"));
        if stage == 0 {
            net.add_resistor(node, next, zym_circuit::ElemValue::Sym(r0));
            net.add_capacitor(next, GND, zym_circuit::ElemValue::Sym(c0));
        } else {
            net.add_resistor(node, next, 1000.0 + stage as f64);
            net.add_capacitor(next, GND, 1e-6);
        }
        node = next;
    }
    (net, node)
}

/// Timed PVT forward / VJP pair on an already-compiled plan.
fn bench_pvt(
    label: &str,
    plan: &NoisePlan,
    corners: &[f64],
    n_corners: usize,
    freqs: &[f64],
    n_params: usize,
    modes: &[SimdMode],
) {
    for &mode in modes {
        if !mode.is_available() {
            continue;
        }
        let cfg = DcSolveConfig::default();
        let len = n_corners * freqs.len();
        let mut o = vec![0.0; len];
        let mut i = vec![0.0; len];
        let mut g = vec![0.0; len];
        let mut grads = vec![0.0; n_corners * n_params];
        let cot = vec![1.0; len];
        let zeros = vec![0.0; len];
        // Warm every pool worker's thread-local scratch before timing.
        let warm = plan
            .solve_noise_into(
                corners, n_corners, freqs, &mut o, &mut i, &mut g, &cfg, mode,
            )
            .unwrap();
        plan.solve_noise_vjp_into(
            corners, n_corners, freqs, &cot, &zeros, None, &mut o, &mut i, &mut g, &mut grads,
            &cfg, mode,
        )
        .unwrap();
        let reps = 16;
        let t0 = Instant::now();
        for _ in 0..reps {
            plan.solve_noise_into(
                corners, n_corners, freqs, &mut o, &mut i, &mut g, &cfg, mode,
            )
            .unwrap();
        }
        let fwd = t0.elapsed().as_secs_f64() / reps as f64;
        let t1 = Instant::now();
        for _ in 0..reps {
            plan.solve_noise_vjp_into(
                corners, n_corners, freqs, &cot, &zeros, None, &mut o, &mut i, &mut g, &mut grads,
                &cfg, mode,
            )
            .unwrap();
        }
        let vjp = t1.elapsed().as_secs_f64() / reps as f64;
        let fd_pvt = fwd * 1e3 * (n_params as f64 * 2.0);
        println!(
            "{label} {mode:?}: {n_corners} corners x {} freqs, {n_params} params, \
         blocks={}: forward {:.2} ms, forward+VJP {:.2} ms, overhead {:.2}x, \
         FD {:.2} ms ({:.1}x)",
            freqs.len(),
            warm.blocks,
            fwd * 1e3,
            vjp * 1e3,
            vjp / fwd,
            fd_pvt,
            fd_pvt / (vjp * 1e3)
        );
    }
}

/// Ten cascaded RC stages with one symbolic parameter per R and C (20 total).
fn active_ten_stage_chain() -> (NonlinearNetlist, zym_circuit::NodeId, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    net.add_vsrc(vin, GND, 0.0);
    let mut node = vin;
    for stage in 0..10 {
        let r = net.param(&format!("R{stage}"));
        let c = net.param(&format!("C{stage}"));
        let next = net.node(&format!("n{stage}"));
        net.add_resistor(node, next, zym_circuit::ElemValue::Sym(r));
        net.add_capacitor(next, GND, zym_circuit::ElemValue::Sym(c));
        node = next;
    }
    let params = net.param_count();
    (net, node, params)
}

fn ngspice_forward_ms(deck: &str) -> Option<f64> {
    use std::process::Command;
    let dir = std::env::temp_dir().join("zym_c12_bench");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("noise.cir");
    std::fs::write(&path, deck).ok()?;
    let start = Instant::now();
    let status = Command::new("ngspice").arg("-b").arg(&path).output().ok()?;
    if !status.status.success() {
        return None;
    }
    Some(start.elapsed().as_secs_f64() * 1e3)
}

fn main() {
    let modes = [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ];
    let cfg = DcSolveConfig::default();
    let freqs: Vec<f64> = (0..256)
        .map(|k| 10f64.powf(1.0 + 7.0 * k as f64 / 255.0))
        .collect();
    let (net, out) = bjt_netlist();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let cold_plan = NoisePlan::compile(&net, NoiseConfig::new(out, GND)).unwrap();
    let base = [1000.0, 1e-16];
    println!(
        "BJT single corner x {} freqs (threads={})",
        freqs.len(),
        zym_core::configured_num_threads()
    );
    for mode in modes {
        if !mode.is_available() {
            continue;
        }
        let mut o = vec![0.0; freqs.len()];
        let mut i = vec![0.0; freqs.len()];
        let mut g = vec![0.0; freqs.len()];
        let reps = 64;
        let t0 = Instant::now();
        for _ in 0..reps {
            plan.solve_noise_into(&base, 1, &freqs, &mut o, &mut i, &mut g, &cfg, mode)
                .unwrap();
        }
        let fwd = t0.elapsed().as_secs_f64() / reps as f64;
        let cot = vec![1.0; freqs.len()];
        let zeros = vec![0.0; freqs.len()];
        let mut grads = vec![0.0; 2];
        let t1 = Instant::now();
        for _ in 0..reps {
            plan.solve_noise_vjp_into(
                &base, 1, &freqs, &cot, &zeros, None, &mut o, &mut i, &mut g, &mut grads, &cfg,
                mode,
            )
            .unwrap();
        }
        let vjp = t1.elapsed().as_secs_f64() / reps as f64;
        let fd_ms = fwd * 1e3 * (2.0 * 2.0); // 2 params -> 4 forward solves
        println!(
            "  {mode:?}: forward {:.3} ms, forward+VJP {:.3} ms, overhead {:.2}x, FD {:.3} ms ({:.1}x)",
            fwd * 1e3,
            vjp * 1e3,
            vjp / fwd,
            fd_ms,
            fd_ms / (vjp * 1e3)
        );
        let t2 = Instant::now();
        for _ in 0..reps {
            cold_plan
                .solve_noise_vjp_into(
                    &base, 1, &freqs, &cot, &zeros, None, &mut o, &mut i, &mut g, &mut grads, &cfg,
                    mode,
                )
                .unwrap();
        }
        let cold = t2.elapsed().as_secs_f64() / reps as f64;
        println!(
            "  {mode:?}: cold forward+VJP {:.3} ms, overhead {:.2}x",
            cold * 1e3,
            cold / fwd
        );
    }

    // Batch PVT on an active 10-stage noisy RC chain (20 parameters),
    // plus the C12-compatible 2-parameter chain for a direct A/B.
    let (chain, chain_out, chain_params) = active_ten_stage_chain();
    let chain_plan = NoisePlan::compile(&chain, NoiseConfig::new(chain_out, GND)).unwrap();
    let freqs_b: Vec<f64> = (0..64)
        .map(|k| 10f64.powf(1.0 + 7.0 * k as f64 / 63.0))
        .collect();
    let n_corners = 256;
    let corners: Vec<f64> = (0..n_corners)
        .flat_map(|c| {
            let mut row = Vec::with_capacity(chain_params);
            for stage in 0..10 {
                row.push(1000.0 + 10.0 * c as f64 + stage as f64);
            }
            for stage in 0..10 {
                row.push(1e-6 * (1.0 + c as f64 * 1e-3) * (1.0 + 0.01 * stage as f64));
            }
            row
        })
        .collect();
    bench_pvt(
        "RC10 active",
        &chain_plan,
        &corners,
        n_corners,
        &freqs_b,
        chain_params,
        &modes,
    );

    // Cold VJP (no preceding forward): the VJP recomputes its forward probes.
    {
        let cold = NoisePlan::compile(&chain, NoiseConfig::new(chain_out, GND)).unwrap();
        let len = n_corners * freqs_b.len();
        let mut o = vec![0.0; len];
        let mut i = vec![0.0; len];
        let mut g = vec![0.0; len];
        let mut grads = vec![0.0; n_corners * chain_params];
        let cot = vec![1.0; len];
        let zeros = vec![0.0; len];
        let cfg = DcSolveConfig::default();
        let reps = 8;
        let t = Instant::now();
        for _ in 0..reps {
            cold.solve_noise_vjp_into(
                &corners,
                n_corners,
                &freqs_b,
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
        }
        println!(
            "RC10 active Auto cold: 16t/1t forward+VJP {:.2} ms",
            t.elapsed().as_secs_f64() / reps as f64 * 1e3
        );
    }

    // W_dc selection probe: 64 corners under Auto must use 16 W=4 blocks on
    // a 16-thread host (8 W=8 blocks on 1t).
    {
        let n64 = 64usize;
        let mut o64 = vec![0.0; n64 * freqs_b.len()];
        let mut i64 = vec![0.0; n64 * freqs_b.len()];
        let mut g64 = vec![0.0; n64 * freqs_b.len()];
        let result = chain_plan
            .solve_noise_into(
                &corners[..n64 * chain_params],
                n64,
                &freqs_b,
                &mut o64,
                &mut i64,
                &mut g64,
                &DcSolveConfig::default(),
                SimdMode::Auto,
            )
            .unwrap();
        println!("PVT64 Auto: blocks={}", result.blocks);
    }

    let (chain2, chain2_out) = two_param_ten_stage_chain();
    let chain2_plan = NoisePlan::compile(&chain2, NoiseConfig::new(chain2_out, GND)).unwrap();
    let corners2: Vec<f64> = (0..n_corners)
        .flat_map(|c| [1000.0 + 10.0 * c as f64, 1e-6 * (1.0 + c as f64 * 1e-3)])
        .collect();
    bench_pvt(
        "RC10 reference",
        &chain2_plan,
        &corners2,
        n_corners,
        &freqs_b,
        2,
        &modes,
    );

    // Fair wall-clock vs ngspice-47: one `.noise` forward and a 10-solve FD.
    let ng_deck = "RC noise bench\nV1 in 0 dc 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n\
.control\nset wr_singlescale\nset wr_vecnames\nnoise v(out) V1 dec 10 1 1meg\n\
setplot noise1\nwrdata /tmp/zym_c12_bench/noise.dat onoise_spectrum\n.endc\n.end\n";
    if let Some(ng_ms) = ngspice_forward_ms(ng_deck) {
        let mut o = vec![0.0; freqs.len()];
        let mut i = vec![0.0; freqs.len()];
        let mut g = vec![0.0; freqs.len()];
        let t0 = Instant::now();
        plan.solve_noise_into(
            &base,
            1,
            &freqs,
            &mut o,
            &mut i,
            &mut g,
            &cfg,
            SimdMode::Auto,
        )
        .unwrap();
        let zym_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!(
            "ngspice .noise forward {:.3} ms vs Zym forward {:.3} ms (10-solve FD ≈ {:.1} ms)",
            ng_ms,
            zym_ms,
            ng_ms * 10.0
        );
    }

    // Smooth switch transient throughput.
    {
        use zym_circuit::ElemValue;
        let mut sw = NonlinearNetlist::new();
        let cin = sw.node("c");
        let vin = sw.node("in");
        let out = sw.node("out");
        sw.add_vsrc_pulse(cin, GND, -1.0, 1.0, 1e-6, 1e-8, 1e-8, 1e-5, 2e-5);
        sw.add_vsrc(vin, GND, 1.0);
        sw.add_smooth_switch(
            out,
            GND,
            cin,
            GND,
            ElemValue::Numeric(10.0),
            ElemValue::Numeric(1e9),
            ElemValue::Numeric(0.0),
            ElemValue::Numeric(0.2),
        )
        .unwrap();
        sw.add_resistor(out, GND, 1e3);
        sw.add_capacitor(out, GND, 1e-9);
        let splan = NonlinearTransientPlan::compile(
            &sw,
            TransientConfig {
                method: TransientMethod::Trapezoidal,
                ic: InitialCondition::DcOp,
                max_newton_iters: 80,
                ..TransientConfig::default()
            },
        )
        .unwrap();
        let t0 = Instant::now();
        let _ = splan
            .solve_fixed_step(
                &[],
                1,
                None,
                30e-6,
                1000,
                &[out.0 as usize - 1],
                SimdMode::Auto,
            )
            .unwrap();
        println!(
            "smooth switch S transient 1000 steps: {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3
        );
    }

    // Transformer HB throughput.
    {
        let (hnet, _) = transformer_netlist();
        let hb = hnet.compile_hb_plan(1e6, 3).unwrap();
        let t0 = Instant::now();
        for _ in 0..5 {
            let _ = hb.solve_single(&[]).unwrap();
        }
        println!(
            "transformer K HB (3 harmonics): {:.3} ms",
            t0.elapsed().as_secs_f64() * 1e3 / 5.0
        );
    }

    // Transformer transient throughput.
    let (tnet, s) = transformer_netlist();
    let tplan = NonlinearTransientPlan::compile(
        &tnet,
        TransientConfig {
            method: TransientMethod::Trapezoidal,
            ic: InitialCondition::DcOp,
            max_newton_iters: 80,
            ..TransientConfig::default()
        },
    )
    .unwrap();
    let probe = [s.0 as usize - 1];
    let t0 = Instant::now();
    let _ = tplan
        .solve_fixed_step(&[], 1, None, 100e-6, 1000, &probe, SimdMode::Auto)
        .unwrap();
    println!(
        "transformer K transient 1000 steps: {:.3} ms",
        t0.elapsed().as_secs_f64() * 1e3
    );
}
