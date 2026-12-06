//! Batch C8: SPICE `.cir` frontend throughput and nonlinear-charge
//! transient / discrete-adjoint performance.
//!
//! Custom harness (no criterion) so exact release numbers are printed.
//!
//! ```bash
//! cargo bench --bench spice_nlcap
//! RAYON_NUM_THREADS=16 cargo bench --bench spice_nlcap
//! ```

use std::collections::BTreeMap;
use std::time::Instant;

use zym_circuit::spice::{parse_spice, SpiceParseConfig};
use zym_circuit::{
    InitialCondition, NonlinearNetlist, NonlinearTransientPlan, SimdMode, TransientConfig,
    TransientMethod, GND,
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
// 1. SPICE parse + flatten throughput
// ----------------------------------------------------------------------

/// A hierarchical deck with exactly `stages * 10` elements.
fn generated_deck(stages: usize) -> String {
    let mut deck = String::from("* generated 1000-element hierarchical deck\n");
    deck.push_str(".param rb=25 nvb=1e-13 cjb=4p\n");
    deck.push_str(".model dnl D(IS={nvb} N=1.0 CJO={cjb} VJ=0.7 M=0.33 TT=1n)\n");
    deck.push_str(".subckt cell in out tail\n");
    deck.push_str("R1 in n1 {rb}\nR2 n1 n2 {rb}\nR3 n2 n3 {rb}\n");
    deck.push_str("D1 n1 tail dnl\nD2 n2 tail dnl\nD3 n3 tail dnl\n");
    deck.push_str("C1 n1 tail 1p\nC2 n2 tail 1p\nC3 n3 tail 1p\n");
    deck.push_str("R4 n3 out {rb}\n");
    deck.push_str(".ends\n");
    deck.push_str("V1 src 0 PULSE(0 1 0 1n 1n 5n 10n)\n");
    let mut prev = "src".to_string();
    for stage in 0..stages {
        let out = format!("n{stage}");
        deck.push_str(&format!("X{stage} {prev} {out} 0 cell\n"));
        prev = out;
    }
    deck.push_str(".tran 10p 10n\n.end\n");
    deck
}

fn bench_parse() {
    let stages = 100;
    let deck = generated_deck(stages);
    let elements = stages * 10 + 1;
    let config = SpiceParseConfig::default();
    let circuit = parse_spice(&deck, &config).expect("parse");
    // Linear elements plus nonlinear current devices.
    let count = |c: &zym_circuit::spice::SpiceCircuit| {
        c.netlist.net().elements().len() + c.netlist.devices().len() + c.netlist.charge_count()
    };
    let parsed_elements = count(&circuit);
    assert!(parsed_elements >= elements, "{parsed_elements}");
    let seconds = best(5, || {
        let circuit = parse_spice(&deck, &config).expect("parse");
        std::hint::black_box(count(&circuit));
    });
    println!(
        "SPICE parse+flatten: {elements} elements ({stages} hierarchical instances), \
         {:.3} ms  (target < 2 ms)",
        ms(seconds)
    );
}

// ----------------------------------------------------------------------
// 2. RC-diode line with / without junction charges
// ----------------------------------------------------------------------

/// 100-node RC line: `R -- D(+Q) -- C` per stage, no charges when
/// `with_charges = false` (the exact C7+ topology).
fn diode_line(
    stages: usize,
    with_charges: bool,
    method: TransientMethod,
) -> (NonlinearTransientPlan, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    let p_cjo = net.param("cjo");
    let p_vj = net.param("vj");
    let p_m = net.param("m");
    let p_tt = net.param("tt");
    let p_c = net.param("c");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0);
    let mut prev = src;
    let mut last = src;
    for _ in 0..stages {
        let node = net.add_node();
        net.add_resistor(prev, node, 25.0);
        if with_charges {
            net.add_diode_with_cap(node, GND, p_is, p_nvt, p_cjo, p_vj, p_m, 0.5, p_tt)
                .expect("diode with cap");
        } else {
            net.add_diode(node, GND, p_is, p_nvt).expect("diode");
            net.add_capacitor(node, GND, p_c);
        }
        prev = node;
        last = node;
    }
    let cfg = TransientConfig {
        method,
        ic: InitialCondition::DcOp,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg).expect("plan");
    let n_params = plan.param_count();
    (plan, last.0 as usize - 1, n_params)
}

fn corners(count: usize, n_params: usize) -> Vec<f64> {
    let base = [1e-13, 0.025_852, 4e-12, 0.7, 0.333, 5e-9, 1e-13];
    let mut out = Vec::with_capacity(count * n_params);
    for case in 0..count {
        let scale = 1.0 + 0.02 * (case % 16) as f64;
        for index in 0..n_params {
            out.push(base[index % base.len()] * if index == 2 || index == 5 { scale } else { 1.0 });
        }
    }
    out
}

/// Opcode histogram of one fused programme.
fn opcode_histogram(program: &zym_jit::FlatProgram) -> BTreeMap<&'static str, usize> {
    let mut out = BTreeMap::new();
    for ins in &program.instrs {
        if let Some(op) = ins.op_kind() {
            *out.entry(op.name()).or_insert(0) += 1;
        }
    }
    out
}

/// Forces one ISA to compile (bypassing the auto gate) and reports success.
fn native_status(program: &zym_jit::FlatProgram, isa: zym_jit::NativeIsa) -> bool {
    program.native.set_isa_override(Some(isa));
    let ok = program.native.get_or_compile(program, false).is_some();
    program.native.set_isa_override(None);
    ok
}

fn print_program_ir(label: &str, program: &zym_jit::FlatProgram) {
    let histogram = opcode_histogram(program);
    let mut parts = Vec::new();
    for (name, count) in &histogram {
        parts.push(format!("{name}:{count}"));
    }
    println!(
        "  {label}: {} instrs, {} consts, {} outputs | {}",
        program.instrs.len(),
        program.consts.len(),
        program.output_slots.len(),
        parts.join(" ")
    );
    let avx2 = native_status(program, zym_jit::NativeIsa::Avx2);
    let avx512 = native_status(program, zym_jit::NativeIsa::Avx512);
    let auto = program.native.get_or_compile_auto(program, false).is_some();
    println!("  {label}: native avx2={avx2} avx512={avx512} auto (interpreter tier)={auto}");
}

fn print_charge_plan_ir() {
    let (plan, _probe, _n_params) = diode_line(100, true, TransientMethod::Bdf2);
    println!("IR on the 100-node R + D(Cjo,Vj,M,TT) line (BDF-2):");
    print_program_ir("fwd_prog", plan.program());
    print_program_ir("rev_prog", plan.adjoint_flat_program());
    let (fwd, rev, exps, outs) = plan.adjoint_program_stats();
    println!(
        "  adjoint stats: fwd_instrs={fwd} rev_instrs={rev} rev_exp={exps} rev_outputs={outs}"
    );
    println!(
        "  plan native: fwd={:?} rev={:?}",
        plan.forward_native_kernels(),
        plan.adjoint_native_kernels()
    );
}

fn run_charge_bench(method: TransientMethod) {
    let cases = 256usize;
    let steps = 500usize;
    let stride = steps + 1;
    let (plan, probe, n_params) = diode_line(100, true, method);
    let corner_values = corners(cases, n_params);
    let t_stop = 5e-9;
    let mut values = vec![0.0f64; cases * stride];
    let mut probes = vec![0.0f64; cases * stride];
    let mut grads = vec![0.0f64; cases * n_params];
    let dloss = vec![0.01f64; cases * stride];
    let mut stats = plan
        .solve_fixed_step_into(
            &corner_values,
            cases,
            None,
            t_stop,
            steps,
            &[probe],
            &mut values,
            SimdMode::Auto,
        )
        .expect("forward");
    assert_eq!(stats.failed, 0, "{stats:?}");
    let cfg = plan.config().clone();
    for mode in modes() {
        let forward = best(2, || {
            stats = plan
                .solve_fixed_step_into(
                    &corner_values,
                    cases,
                    None,
                    t_stop,
                    steps,
                    &[probe],
                    &mut values,
                    mode,
                )
                .expect("forward");
        });
        let combined = best(2, || {
            stats = plan
                .solve_fixed_step_vjp_into(
                    &corner_values,
                    t_stop,
                    steps,
                    &[probe],
                    &dloss,
                    &mut probes,
                    &mut grads,
                    &cfg,
                    mode,
                )
                .expect("vjp");
        });
        let ratio = combined / forward;
        let fd = forward * (2.0 * n_params as f64 + 1.0);
        println!(
            "  {:14?} {:>7}  fwd {:7.2} ms   fwd+vjp {:7.2} ms   ratio {:.3}x   FD {:8.1} ms   speedup {:.1}x",
            method,
            mode_name(mode),
            ms(forward),
            ms(combined),
            ratio,
            ms(fd),
            fd / combined
        );
    }
}

/// The exact C7+ 100-node RC-diode line (53 parameters, `InitialCondition::
/// Zero`, 5e-10 s), so the charge-engine branch predictor is measured on an
/// unchanged workload.
fn c7_line(method: TransientMethod) -> (NonlinearTransientPlan, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    net.param("vdd");
    let p_is = net.param("is");
    let p_nvt = net.param("nvt");
    net.add_vsrc_pulse(src, GND, 0.0, 1.0, 0.0, 1e-13, 1e-13, 1e9, 0.0);
    let mut prev = src;
    let mut last = src;
    for stage in 0..100usize {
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
        method,
        ic: InitialCondition::Zero,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg).expect("line plan");
    let n_params = plan.param_count();
    (plan, last.0 as usize - 1, n_params)
}

fn c7_corners(n_corners: usize, n_params: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_corners * n_params);
    for case in 0..n_corners {
        let t = case as f64 / n_corners as f64;
        out.push(1.0 + 0.2 * t);
        out.push(1e-13);
        out.push(0.025_852);
        for stage in 0..(n_params - 3) / 2 {
            let wobble = 1.0 + 0.2 * ((case * 19 + stage * 5) % 11) as f64 / 11.0 - 0.1;
            out.push(25.0 * wobble);
            out.push(1e-13 * wobble);
        }
    }
    out
}

fn run_zero_regression_bench(method: TransientMethod) {
    let cases = 256usize;
    let steps = 500usize;
    let stride = steps + 1;
    let (plan, probe, n_params) = c7_line(method);
    let corner_values = c7_corners(cases, n_params);
    let t_stop = 5e-10;
    let mut values = vec![0.0f64; cases * stride];
    let mut probes = vec![0.0f64; cases * stride];
    let mut grads = vec![0.0f64; cases * n_params];
    let mut dloss = vec![0.01f64; cases * stride];
    for (index, value) in dloss.iter_mut().enumerate() {
        *value *= 1.0 + (index % 5) as f64;
    }
    let cfg = plan.config().clone();
    for mode in modes() {
        let forward = best(2, || {
            plan.solve_fixed_step_into(
                &corner_values,
                cases,
                None,
                t_stop,
                steps,
                &[probe],
                &mut values,
                mode,
            )
            .expect("forward");
        });
        let combined = best(2, || {
            plan.solve_fixed_step_vjp_into(
                &corner_values,
                t_stop,
                steps,
                &[probe],
                &dloss,
                &mut probes,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("vjp");
        });
        println!(
            "  {:14?} {:>7}  fwd {:7.2} ms   fwd+vjp {:7.2} ms   ratio {:.3}x  \
             (C7+ line, no nonlinear charges)",
            method,
            mode_name(mode),
            ms(forward),
            ms(combined),
            combined / forward
        );
    }
}

fn trace_charge_vjp(mode: SimdMode) {
    let cases = 256usize;
    let steps = 500usize;
    let stride = steps + 1;
    let (plan, probe, n_params) = diode_line(100, true, TransientMethod::Bdf2);
    let corner_values = corners(cases, n_params);
    let mut probes = vec![0.0f64; cases * stride];
    let mut grads = vec![0.0f64; cases * n_params];
    let dloss = vec![0.01f64; cases * stride];
    let cfg = plan.config().clone();
    // Warm the plan and the thread-local scratch, then measure one pass.
    for _ in 0..2 {
        plan.solve_fixed_step_vjp_into(
            &corner_values,
            5e-9,
            steps,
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
    plan.solve_fixed_step_vjp_into(
        &corner_values,
        5e-9,
        steps,
        &[probe],
        &dloss,
        &mut probes,
        &mut grads,
        &cfg,
        mode,
    )
    .expect("vjp");
    let t = zym_circuit::transient::adjoint_trace_snapshot();
    println!(
        "  trace {:>7}: fwd {:8.3} ms | fwd prog {:8.3} | fwd charge {:7.3} | fwd react {:6.3} | \
         fwd stamp+LU {:8.3} | rev_prog {:7.3} | stamp+factor {:7.3} | rhs {:6.3} | \
         transpose {:6.3} | accum {:6.3} | rev charge {:6.3} | fwd other {:6.3} | dcop {:5.3} |
         static {:5.3} ms",
        mode_name(mode),
        ms(t.fwd_traj_ns as f64 * 1e-9),
        ms(t.fwd_prog_ns as f64 * 1e-9),
        ms(t.fwd_charge_ns as f64 * 1e-9),
        ms(t.fwd_react_ns as f64 * 1e-9),
        ms(t.fwd_stamp_lu_ns as f64 * 1e-9),
        ms(t.rev_prog_ns as f64 * 1e-9),
        ms(t.rev_stamp_factor_ns as f64 * 1e-9),
        ms(t.rev_rhs_ns as f64 * 1e-9),
        ms(t.rev_transpose_ns as f64 * 1e-9),
        ms(t.rev_accum_ns as f64 * 1e-9),
        ms(t.rev_charge_ns as f64 * 1e-9),
        ms(t.fwd_other_ns as f64 * 1e-9),
        ms(t.dcop_ns as f64 * 1e-9),
        ms(t.static_contract_ns as f64 * 1e-9)
    );
}

fn main() {
    println!("threads: {}", zym_core::configured_num_threads());
    println!("\n== 1. SPICE parse + flatten ==");
    bench_parse();

    print_charge_plan_ir();

    println!("\n== 2. nonlinear-charge transient + discrete adjoint ==");
    println!("   100-node RC-diode line, 256 corners x 500 steps");
    for method in [TransientMethod::Bdf2, TransientMethod::Trapezoidal] {
        run_charge_bench(method);
    }

    if std::env::var_os("ZYM_ADJOINT_TRACE").is_some() {
        println!("\n== 2b. adjoint stage trace (BDF-2, 256 corners x 500 steps) ==");
        for mode in modes() {
            trace_charge_vjp(mode);
        }
    }

    println!("\n== 3. zero-regression check (no charge elements) ==");
    for method in [TransientMethod::Bdf2, TransientMethod::Trapezoidal] {
        run_zero_regression_bench(method);
    }
}
