//! Batch C7 A/B: nonlinear DC adjoint + transient discrete adjoint.
//!
//! Custom harness (no criterion) so exact release numbers are printed.
//!
//! ```bash
//! cargo bench --bench adjoint_dc_transient
//! RAYON_NUM_THREADS=1 cargo bench --bench adjoint_dc_transient
//! RAYON_NUM_THREADS=16 cargo bench --bench adjoint_dc_transient
//! ```

use std::time::Instant;

use zym_circuit::{
    DcSolveConfig, InitialCondition, NonlinearDcPlan, NonlinearNetlist, NonlinearTransientPlan,
    SimdMode, TransientConfig, TransientMethod, GND,
};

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

// ----------------------------------------------------------------------
// 10-stage CMOS analog chain (22 symbolic parameters)
// ----------------------------------------------------------------------

fn cmos_chain(stages: usize) -> (NonlinearDcPlan, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let p_vdd = net.param("vdd");
    let p_vin = net.param("vin0");
    net.add_vsrc(vdd, GND, p_vdd);
    net.add_vsrc(vin, GND, p_vin);
    let mut prev = vin;
    for stage in 0..stages {
        let out = net.add_node();
        let bn = net.param(&format!("bn{stage}"));
        let bp = net.param(&format!("bp{stage}"));
        net.add_mosfet_smooth(out, prev, GND, bn, 0.45, 0.02, 0.05)
            .expect("nmos");
        net.add_pmos_smooth(out, prev, vdd, bp, 0.45, 0.02, 0.05)
            .expect("pmos");
        prev = out;
    }
    let probe = prev.0 as usize - 1;
    let plan = NonlinearDcPlan::compile(&net).expect("chain plan");
    let n_params = plan.param_count();
    (plan, probe, n_params)
}

fn chain_corners(n_corners: usize, n_params: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_corners * n_params);
    for case in 0..n_corners {
        let t = case as f64 / n_corners as f64;
        out.push(1.6 + 0.4 * t); // vdd
        out.push(0.8 + 0.2 * t); // vin0
        for stage in 0..(n_params - 2) / 2 {
            let wobble = 1.0 + 0.2 * ((case * 37 + stage * 11) % 17) as f64 / 17.0 - 0.1;
            out.push(1e-3 * wobble);
            out.push(4e-4 * wobble);
        }
    }
    out
}

#[allow(dead_code)]
fn bench_dc() {
    println!("\n=== Nonlinear DC adjoint: 10-stage CMOS chain, 22 params x 1000 corners ===");
    let (plan, probe, n_params) = cmos_chain(10);
    let n_corners = 1000usize;
    let corners = chain_corners(n_corners, n_params);
    let cfg = DcSolveConfig::default();
    let mut probes = vec![0.0; n_corners];
    let mut grads = vec![0.0; n_corners * n_params];
    let dloss = vec![1.0f64; n_corners];
    for &mode in &modes() {
        let mut sol = vec![0.0; n_corners * plan.unknowns()];
        let forward = best(5, || {
            plan.solve_batch_into(&corners, n_corners, &mut sol, &cfg, mode)
                .expect("forward");
        });
        let vjp = best(5, || {
            plan.solve_batch_vjp_into(
                &corners,
                &[probe],
                &dloss,
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("vjp");
        });
        // The finite-difference baseline is exactly `n_params` forward batches
        // (one per parameter); measure one batch and multiply.
        let fd = forward * n_params as f64;
        println!(
            "  {:7} forward {:8.3} ms | fwd+VJP {:8.3} ms | overhead {:.2}x | FD baseline {:9.2} ms | speedup {:6.1}x",
            mode_name(mode),
            ms(forward),
            ms(vjp),
            vjp / forward,
            ms(fd),
            fd / vjp
        );
    }
}

// ----------------------------------------------------------------------
// 5-stage CMOS ring oscillator (26 symbolic parameters)
// ----------------------------------------------------------------------

fn ring_plan(method: TransientMethod) -> (NonlinearTransientPlan, usize, usize) {
    let stages = 5usize;
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let p_vdd = net.param("vdd");
    net.add_vsrc(vdd, GND, p_vdd);
    let outs: Vec<_> = (0..stages).map(|_| net.add_node()).collect();
    for stage in 0..stages {
        let gate = if stage == 0 {
            outs[stages - 1]
        } else {
            outs[stage - 1]
        };
        let bn = net.param(&format!("bn{stage}"));
        let vthn = net.param(&format!("vthn{stage}"));
        let bp = net.param(&format!("bp{stage}"));
        let vthp = net.param(&format!("vthp{stage}"));
        let c = net.param(&format!("cl{stage}"));
        net.add_mosfet_smooth(outs[stage], gate, GND, bn, vthn, 0.02, 0.05)
            .expect("nmos");
        net.add_pmos_smooth(outs[stage], gate, vdd, bp, vthp, 0.02, 0.05)
            .expect("pmos");
        net.add_capacitor(outs[stage], GND, c);
    }
    let n = net.unknowns();
    let mut ic = vec![0.0f64; n];
    ic[outs[0].0 as usize - 1] = 0.6;
    let cfg = TransientConfig {
        method,
        ic: InitialCondition::Explicit(ic),
        ..Default::default()
    };
    let probe = outs[0].0 as usize - 1;
    let plan = NonlinearTransientPlan::compile(&net, cfg).expect("ring plan");
    let n_params = plan.param_count();
    (plan, probe, n_params)
}

fn ring_corners(n_corners: usize, n_params: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_corners * n_params);
    for case in 0..n_corners {
        let t = case as f64 / n_corners as f64;
        out.push(1.7 + 0.2 * t);
        for stage in 0..(n_params - 1) / 5 {
            let wobble = 1.0 + 0.2 * ((case * 29 + stage * 7) % 13) as f64 / 13.0 - 0.1;
            out.push(1e-3 * wobble);
            out.push(0.45 - 0.02 * t);
            out.push(4e-4 / wobble);
            out.push(0.45 + 0.02 * t);
            out.push(1e-13 * wobble);
        }
    }
    out
}

fn bench_ring(method: TransientMethod, n_corners: usize) {
    println!(
        "\n=== Transient discrete adjoint: 5-stage CMOS ring, {} params x {} corners x 500 steps ({method:?}) ===",
        ring_plan(method).2,
        n_corners
    );
    let (plan, probe, n_params) = ring_plan(method);
    let corners = ring_corners(n_corners, n_params);
    let n_steps = 500usize;
    let stride = n_steps + 1;
    let t_stop = 5e-9;
    let mut dloss = vec![0.01f64; n_corners * stride];
    for i in 0..dloss.len() {
        dloss[i] *= 1.0 + (i % 7) as f64;
    }
    let mut probes = vec![0.0; n_corners * stride];
    let mut grads = vec![0.0; n_corners * n_params];
    let cfg = plan.config().clone();
    for &mode in &modes() {
        let forward = best(5, || {
            plan.solve_fixed_step_into(
                &corners,
                n_corners,
                None,
                t_stop,
                n_steps,
                &[probe],
                &mut probes,
                mode,
            )
            .expect("forward");
        });
        let vjp = best(5, || {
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
            .expect("vjp");
        });
        let fd = forward * n_params as f64;
        println!(
            "  {:7} forward {:8.3} ms | fwd+VJP {:8.3} ms | overhead {:.2}x | FD baseline {:9.2} ms | speedup {:6.1}x",
            mode_name(mode),
            ms(forward),
            ms(vjp),
            vjp / forward,
            ms(fd),
            fd / vjp
        );
    }
}

// ----------------------------------------------------------------------
// 100-node RC-diode line (102 symbolic parameters)
// ----------------------------------------------------------------------

fn rc_diode_line(stages: usize) -> (NonlinearTransientPlan, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let p_vdd = net.param("vdd");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-13, 1e-13, 1e9, 0.0);
    let mut prev = src;
    let mut last = src;
    for stage in 0..stages {
        let node = net.add_node();
        let r = net.param(&format!("r{}", stage % 25));
        let c = net.param(&format!("c{}", stage % 25));
        net.add_resistor(prev, node, r);
        net.add_diode(node, GND, p_is, p_nvt).expect("diode");
        net.add_capacitor(node, GND, c);
        prev = node;
        last = node;
    }
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::Zero,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg).expect("line plan");
    let _ = p_vdd;
    let n_params = plan.param_count();
    (plan, last.0 as usize - 1, n_params)
}

fn line_corners(n_corners: usize, n_params: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_corners * n_params);
    for case in 0..n_corners {
        let t = case as f64 / n_corners as f64;
        out.push(1.0 + 0.2 * t); // vdd (registered but unused by the pulse)
        out.push(1e-13);
        out.push(0.025852);
        for stage in 0..(n_params - 3) / 2 {
            let wobble = 1.0 + 0.2 * ((case * 19 + stage * 5) % 11) as f64 / 11.0 - 0.1;
            out.push(25.0 * wobble);
            out.push(1e-13 * wobble);
        }
    }
    out
}

fn bench_line(method: TransientMethod, n_corners: usize) {
    let (plan, probe, n_params) = rc_diode_line(100);
    println!(
        "\n=== Transient discrete adjoint: 100-node RC-diode line, {} params x {} corners x 500 steps ({method:?}) ===",
        n_params, n_corners
    );
    let corners = line_corners(n_corners, n_params);
    let n_steps = 500usize;
    let stride = n_steps + 1;
    let t_stop = 5e-10;
    let mut dloss = vec![0.01f64; n_corners * stride];
    for i in 0..dloss.len() {
        dloss[i] *= 1.0 + (i % 5) as f64;
    }
    let mut probes = vec![0.0; n_corners * stride];
    let mut grads = vec![0.0; n_corners * n_params];
    let cfg = plan.config().clone();
    for &mode in &modes() {
        let forward = best(5, || {
            plan.solve_fixed_step_into(
                &corners,
                n_corners,
                None,
                t_stop,
                n_steps,
                &[probe],
                &mut probes,
                mode,
            )
            .expect("forward");
        });
        let vjp = best(5, || {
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
            .expect("vjp");
        });
        let fd = forward * n_params as f64;
        println!(
            "  {:7} forward {:8.3} ms | fwd+VJP {:8.3} ms | overhead {:.2}x | FD baseline {:9.2} ms | speedup {:6.1}x",
            mode_name(mode),
            ms(forward),
            ms(vjp),
            vjp / forward,
            ms(fd),
            fd / vjp
        );
    }
}

fn trace_line_256() {
    let (plan, probe, n_params) = rc_diode_line(100);
    let n_corners = 256usize;
    let corners = line_corners(n_corners, n_params);
    let n_steps = 500usize;
    let stride = n_steps + 1;
    let t_stop = 5e-10;
    let mut dloss = vec![0.01f64; n_corners * stride];
    for i in 0..dloss.len() {
        dloss[i] *= 1.0 + (i % 5) as f64;
    }
    let mut probes = vec![0.0; n_corners * stride];
    let mut grads = vec![0.0; n_corners * n_params];
    let cfg = plan.config().clone();
    let (fwd_insn, rev_insn, exps, rev_outs) = plan.adjoint_program_stats();
    let (lin_rows, reac_rows, rhs_rows) = plan.param_static_stats();
    let (native_avx2, native_avx512) = plan.adjoint_native_kernels();
    println!(
        "program: fwd {fwd_insn} insns | rev {rev_insn} insns ({exps} exp / {} diodes, {rev_outs} outs) | static rows lin {lin_rows} reac {reac_rows} rhs {rhs_rows} | native avx2={native_avx2} avx512={native_avx512}",
        plan.device_count()
    );
    println!("\n=== STAGE TRACE: 100-node line, 53 params x 256 corners x 500 steps (Bdf2) ===");
    for &mode in &modes() {
        // Warm every thread-local buffer and the native kernel.
        for _ in 0..2 {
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
            .expect("warm vjp");
        }
        zym_circuit::transient::adjoint_trace_reset();
        let start = Instant::now();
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
        .expect("traced vjp");
        let wall = start.elapsed().as_secs_f64() * 1e3;
        let tr = zym_circuit::transient::adjoint_trace_snapshot();
        let f = 1e-6;
        println!(
            "  {:7} wall {:8.2} ms | fwd+traj {:7.2} | prog {:7.2} | stamp+fac {:7.2} | rhs {:7.2} | trans {:7.2} | accum {:7.2} | dcop {:7.2} | blocks {}",
            mode_name(mode),
            wall,
            tr.fwd_traj_ns as f64 * f,
            tr.rev_prog_ns as f64 * f,
            tr.rev_stamp_factor_ns as f64 * f,
            tr.rev_rhs_ns as f64 * f,
            tr.rev_transpose_ns as f64 * f,
            tr.rev_accum_ns as f64 * f,
            tr.dcop_ns as f64 * f,
            tr.blocks
        );
    }
}

fn main() {
    println!("Batch C7 differentiable circuit benchmarks");
    println!("threads={}", zym_core::configured_num_threads());
    if std::env::var_os("ZYM_ADJOINT_TRACE_ONLY").is_some() {
        trace_line_256();
        return;
    }
    bench_dc();
    bench_ring(TransientMethod::Bdf2, 64);
    bench_ring(TransientMethod::Bdf2, 256);
    bench_ring(TransientMethod::Trapezoidal, 64);
    bench_ring(TransientMethod::Trapezoidal, 256);
    bench_line(TransientMethod::Bdf2, 64);
    bench_line(TransientMethod::Bdf2, 256);
    bench_line(TransientMethod::Trapezoidal, 64);
    bench_line(TransientMethod::Trapezoidal, 256);
    if std::env::var_os("ZYM_ADJOINT_TRACE").is_some() {
        trace_line_256();
    }
}
