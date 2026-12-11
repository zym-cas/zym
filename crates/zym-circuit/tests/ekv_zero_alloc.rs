//! EKV MOSFET hot loops allocate zero bytes after warm-up: DC Newton,
//! transient, harmonic balance, coupled DC→AC adjoint, `.noise` and the
//! compiled operating-point extractor.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_circuit::ekv::{EkvMosValues, MosOpPoint};
use zym_circuit::hb::{HarmonicBalancePlan, HbConfig, HbLinearSolver};
use zym_circuit::noise::{NoiseConfig, NoisePlan};
use zym_circuit::{
    DcSolveConfig, ElemValue, InitialCondition, NonlinearDcPlan, NonlinearNetlist,
    NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod, GND,
};

struct CountingAllocator;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc(layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ACTIVE.load(Ordering::Relaxed) {
            ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        }
        System.realloc(ptr, layout, new_size)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure(f: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Relaxed);
    f();
    ACTIVE.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn warm_until_zero(mut run: impl FnMut() -> usize) -> usize {
    for _ in 0..64 {
        if run() == 0 {
            return 0;
        }
    }
    run()
}

//: Registration order. The last five are the C12d smooth short-channel
//: extensions and the last four the C12f core EKV 2.6/3.0 terms, so every hot
//: loop is measured with the whole physics stack *active*.
const PARAMS: [&str; 20] = [
    "vg", "cl", "w", "l", "kp", "vto", "n", "lam", "dvt", "dbeta", "cox", "dibl", "theta", "lclm",
    "vclm", "ntnoi", "n0", "ucrit", "dl", "dlc",
];

fn base_values() -> Vec<f64> {
    // Registration order: `vg`, `cl`, then the EKV device parameters.
    vec![
        0.8,
        1e-12,
        20e-6,
        1e-6,
        1e-4,
        0.5,
        1.3,
        0.02,
        0.01,
        0.05,
        zym_circuit::ekv::EPS_OX / 1e-7,
        0.03,
        0.4,
        0.15,
        0.3,
        3.5,
        1.25,
        3e6,
        25e-9,
        20e-9,
    ]
}

/// EKV common-source stage with symbolic geometry / process / mismatch
/// parameters and a sinusoidal drive.
fn ekv_stage() -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vg = net.node("vg");
    let vin = net.node("vin");
    let out = net.node("out");
    let p_vg = net.param("vg");
    let p_cl = net.param("cl");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vg, GND, p_vg);
    net.add_vsrc_sine(vin, vg, 0.0, 0.01, 1.0e8, 0.0, 0.0, 0.0);
    net.add_resistor(vdd, out, 10_000.0);
    net.add_capacitor(out, GND, p_cl);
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
    values.kf = ElemValue::Numeric(1e-26);
    values.ut = ElemValue::Numeric(zym_circuit::ekv::EKV_DEFAULT_UT);
    values.dibl = ElemValue::Sym(net.param("dibl"));
    values.theta = ElemValue::Sym(net.param("theta"));
    values.lambda_clm = ElemValue::Sym(net.param("lclm"));
    values.v_clm = ElemValue::Sym(net.param("vclm"));
    values.ntnoi = ElemValue::Sym(net.param("ntnoi"));
    values.n0 = ElemValue::Sym(net.param("n0"));
    values.ucrit = ElemValue::Sym(net.param("ucrit"));
    values.dl = ElemValue::Sym(net.param("dl"));
    values.dlc = ElemValue::Sym(net.param("dlc"));
    net.add_ekv_mos_values(out, vin, GND, GND, &values)
        .expect("ekv");
    let probe = out.0 as usize - 1;
    (net, probe)
}

/// One full SIMD block per mode: the lockstep hot loop the engine keeps
/// allocation-free (multi-block batches pay a one-off pool dispatch).
fn cases_for(mode: SimdMode) -> usize {
    match mode {
        SimdMode::Off => 1,
        SimdMode::Avx2 => 4,
        SimdMode::Avx512 => 8,
        SimdMode::Auto => 8,
    }
}

fn corners(n: usize) -> Vec<f64> {
    let base = base_values();
    let mut out = Vec::with_capacity(n * base.len());
    for c in 0..n {
        let scale = 1.0 + 0.01 * c as f64;
        for (i, &v) in base.iter().enumerate() {
            out.push(match PARAMS[i] {
                "vg" => v + 0.002 * c as f64,
                "cl" => v,
                _ => v * scale,
            });
        }
    }
    out
}

#[test]
fn ekv_hot_loops_allocate_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (net, out_node) = ekv_stage();
    let plan = NonlinearDcPlan::compile(&net).expect("dc plan");
    let names = plan.param_names().to_vec();
    assert_eq!(names, PARAMS.to_vec());
    let cfg = DcSolveConfig::default();
    // DC batch (one full lockstep block per mode).
    {
        let mut sol = vec![0.0; 8 * plan.unknowns()];
        let mut iterations = vec![0usize; 8];
        let mut residuals = vec![f64::INFINITY; 8];
        let mut converged = vec![false; 8];
        for mode in [
            SimdMode::Off,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Auto,
        ] {
            if !mode.is_available() {
                continue;
            }
            let cases = cases_for(mode);
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    let fallbacks = plan
                        .solve_batch_into_with_status(
                            &c,
                            cases,
                            None,
                            &mut sol,
                            &mut iterations,
                            &mut residuals,
                            &mut converged,
                            &cfg,
                            mode,
                        )
                        .expect("dc");
                    assert_eq!(fallbacks, 0, "{mode:?} used the cold fallback");
                    assert!(converged[..cases].iter().all(|&ok| ok), "{mode:?}");
                })
            });
            assert_eq!(allocations, 0, "DC {mode:?} allocated {allocations}");
        }
        // Operating-point extraction reads the compiled programmes only.
        let c0 = base_values();
        let x = &sol[..plan.unknowns()];
        let mut ops = vec![MosOpPoint::default(); 8];
        let mut flat = vec![0.0; 8 * MosOpPoint::FLAT_FIELDS.len()];
        let allocations = warm_until_zero(|| {
            measure(|| {
                plan.extract_mos_op_batch_into(x, &c0, 1, &mut ops)
                    .expect("op");
            })
        });
        assert_eq!(
            allocations, 0,
            "operating-point extraction allocated {allocations}"
        );
        let allocations = warm_until_zero(|| {
            measure(|| {
                plan.mos_op_flat_into(x, &c0, &mut flat).expect("flat");
            })
        });
        assert_eq!(allocations, 0, "flat export allocated {allocations}");
    }
    // Transient.
    {
        let tcfg = TransientConfig {
            method: TransientMethod::Bdf2,
            ic: InitialCondition::DcOp,
            ..Default::default()
        };
        let tplan = NonlinearTransientPlan::compile(&net, tcfg.clone()).expect("transient");
        let n_steps = 24usize;
        let mut values = vec![0.0; 8 * (n_steps + 1)];
        for mode in [
            SimdMode::Off,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Auto,
        ] {
            if !mode.is_available() {
                continue;
            }
            let cases = cases_for(mode);
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    tplan
                        .solve_fixed_step_into(
                            &c,
                            cases,
                            None,
                            2.4e-9,
                            n_steps,
                            &[out_node],
                            &mut values,
                            mode,
                        )
                        .expect("transient");
                })
            });
            assert_eq!(allocations, 0, "transient {mode:?} allocated {allocations}");
        }
    }
    // Harmonic balance.
    {
        let hcfg = HbConfig {
            f0: 1.0e8,
            harmonics: 5,
            linear_solver: HbLinearSolver::Auto,
            ..Default::default()
        };
        let hplan = HarmonicBalancePlan::compile(&net, &hcfg).expect("hb");
        let len = hplan.solution_len();
        let mut spectra = vec![0.0; 4 * len];
        for cases in [1usize, 4] {
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    hplan.solve_batch_into(&c, cases, &mut spectra).expect("hb");
                })
            });
            assert_eq!(allocations, 0, "HB {cases} cases allocated {allocations}");
        }
    }
    // Coupled DC→AC adjoint.
    {
        let plan = net
            .compile_dc_ac_adjoint_plan(&[zym_circuit::NodeId(out_node as u32 + 1)])
            .expect("coupled");
        let omegas = [1e6, 1e8, 1e10];
        let nf = omegas.len();
        let mut dc = vec![0.0; 8];
        let mut hre = vec![0.0; 8 * nf];
        let mut him = vec![0.0; 8 * nf];
        let mut grads = vec![0.0; 8 * PARAMS.len()];
        let zero_re = vec![0.0; 8 * nf];
        let zero_im = vec![0.0; 8 * nf];
        for mode in [
            SimdMode::Off,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Auto,
        ] {
            if !mode.is_available() {
                continue;
            }
            let cases = cases_for(mode);
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    plan.solve_dc_ac_vjp_into(
                        &c, cases, &omegas, &zero_re, &zero_im, None, &mut dc, &mut hre, &mut him,
                        &mut grads, &cfg, mode,
                    )
                    .expect("dc-ac vjp");
                })
            });
            assert_eq!(
                allocations, 0,
                "DC-A AC adjoint {mode:?} allocated {allocations}"
            );
        }
    }
    // Noise.
    {
        let nplan = NoisePlan::compile(
            &net,
            NoiseConfig {
                out_p: zym_circuit::NodeId(out_node as u32 + 1),
                out_n: GND,
                input_source: Some(2),
                temp_k: 300.15,
            },
        )
        .expect("noise");
        let freqs: Vec<f64> = (0..16)
            .map(|k| 10f64.powf(3.0 + 6.0 * k as f64 / 15.0))
            .collect();
        let len = 8 * freqs.len();
        let mut onoise = vec![0.0; len];
        let mut inoise = vec![0.0; len];
        let mut gain = vec![0.0; len];
        for mode in [
            SimdMode::Off,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Auto,
        ] {
            if !mode.is_available() {
                continue;
            }
            let cases = cases_for(mode);
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    nplan
                        .solve_noise_into(
                            &c,
                            cases,
                            &freqs,
                            &mut onoise,
                            &mut inoise,
                            &mut gain,
                            &cfg,
                            mode,
                        )
                        .expect("noise");
                })
            });
            assert_eq!(allocations, 0, "noise {mode:?} allocated {allocations}");
        }
        // `.noise` VJP: the reverse sweep through the same compiled plan.
        let mut cot_o = vec![0.0; len];
        let cot_i = vec![1.0e-3; len];
        for k in 0..len {
            cot_o[k] = 1.0e-6 * (k as f64 + 1.0);
        }
        let mut vjp_grads = vec![0.0; 8 * PARAMS.len()];
        for mode in [
            SimdMode::Off,
            SimdMode::Avx2,
            SimdMode::Avx512,
            SimdMode::Auto,
        ] {
            if !mode.is_available() {
                continue;
            }
            let cases = cases_for(mode);
            let c = corners(cases);
            let allocations = warm_until_zero(|| {
                measure(|| {
                    nplan
                        .solve_noise_vjp_into(
                            &c,
                            cases,
                            &freqs,
                            &cot_o,
                            &cot_i,
                            None,
                            &mut onoise,
                            &mut inoise,
                            &mut gain,
                            &mut vjp_grads,
                            &cfg,
                            mode,
                        )
                        .expect("noise vjp");
                })
            });
            assert_eq!(allocations, 0, "noise vjp {mode:?} allocated {allocations}");
        }
    }
}

// ----------------------------------------------------------------------
// Multi-flavor device templating (Batch C12h, Section 2.3)
// ----------------------------------------------------------------------

/// A six-device circuit mixing three threshold flavors and two widths, each
/// device carrying its own mismatch parameter. Six devices of one equation
/// shape, so the template engine packs them into a single SIMD lane group when
/// there is one corner, and folds them corner-wise when there are several.
fn multi_flavor_stage() -> (NonlinearNetlist, usize) {
    multi_flavor_stage_n(50)
}

/// `n` devices mixing three threshold flavors, each with its own Pelgrom
/// mismatch, all of one equation shape. Section 2.3 specifies 50.
fn multi_flavor_stage_n(n_dev: usize) -> (NonlinearNetlist, usize) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let g = net.node("g");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(g, GND, 0.9);
    for i in 0..n_dev {
        net.param(&format!("dvt_{i}"));
    }
    net.param("w_ref");
    for i in 0..n_dev {
        let d = net.node(&format!("d{i}"));
        net.add_resistor(d, vdd, 10_000.0);
        net.add_capacitor(d, GND, 1e-12);
        let mut values = EkvMosValues::new();
        // Three flavors and two widths, all of the same equation shape.
        values.vto = ElemValue::Numeric(0.30 + 0.05 * (i % 3) as f64);
        values.w = ElemValue::Sym(net.param("w_ref"));
        values.l = ElemValue::Numeric(0.5e-6);
        values.kp = ElemValue::Numeric(2.05e-4);
        values.n = ElemValue::Numeric(1.3);
        values.lambda = ElemValue::Numeric(0.037);
        values.cox = ElemValue::Numeric(8.5e-3);
        values.kf = ElemValue::Numeric(1e-26);
        values.ut = ElemValue::Numeric(zym_circuit::ekv::EKV_DEFAULT_UT);
        values.dibl = ElemValue::Numeric(0.008);
        values.theta = ElemValue::Numeric(0.059);
        values.lambda_clm = ElemValue::Numeric(0.0048);
        values.v_clm = ElemValue::Numeric(0.5);
        values.ntnoi = ElemValue::Numeric(1.0);
        values.n0 = ElemValue::Numeric(1.0);
        values.ucrit = ElemValue::Numeric(1e9);
        values.dl = ElemValue::Numeric(0.0);
        values.dlc = ElemValue::Numeric(0.0);
        values.dvt = ElemValue::Sym(net.param(&format!("dvt_{i}")));
        net.add_ekv_mos_values(d, g, GND, GND, &values)
            .expect("ekv");
    }
    let probe = net.node(&format!("d{}", n_dev - 1)).0 as usize - 1;
    (net, probe)
}

/// Templating must not introduce allocations: the lane buffers, port gather and
/// per-instance slot resolution all live in thread-local scratch.
#[test]
fn templated_multi_flavor_hot_loops_allocate_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (net, probe) = multi_flavor_stage();
    assert_eq!(
        net.mos_devices().len(),
        50,
        "Section 2.3 specifies 50 devices"
    );
    let plan = NonlinearDcPlan::compile(&net).expect("plan");
    let names: Vec<String> = plan.param_names().to_vec();
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n == "w_ref" { 5e-6 } else { 0.0 })
        .collect();
    let cfg = DcSolveConfig::default();
    let n = plan.unknowns();

    for &cases in &[1usize, 4, 8] {
        let mut corners = Vec::with_capacity(cases * base.len());
        for c in 0..cases {
            for (i, &v) in base.iter().enumerate() {
                corners.push(if names[i] == "w_ref" {
                    v * (1.0 + 0.01 * c as f64)
                } else {
                    v + 0.001 * c as f64
                });
            }
        }
        let mut out = vec![0.0f64; cases * n];
        // `solve_batch_into` allocates its three per-case status vectors on
        // every call (a pre-existing convenience wrapper); the status-taking
        // entry point takes them from the caller, which is what the hot loop
        // actually uses.
        let mut iterations = vec![0usize; cases];
        let mut residuals = vec![f64::INFINITY; cases];
        let mut converged = vec![false; cases];
        let allocations = warm_until_zero(|| {
            measure(|| {
                plan.solve_batch_into_with_status(
                    &corners,
                    cases,
                    None,
                    &mut out,
                    &mut iterations,
                    &mut residuals,
                    &mut converged,
                    &cfg,
                    SimdMode::Auto,
                )
                .expect("solve");
            })
        });
        assert_eq!(
            allocations, 0,
            "templated DC solve at {cases} corner(s) allocated {allocations}"
        );
    }

    // The forward evaluation is what the cross-flavor lane packing feeds, and
    // the operating-point extractor reads it directly.
    let mut sol = vec![0.0f64; n];
    plan.solve_single_into(&base, &mut sol, &cfg, SimdMode::Auto)
        .expect("solve single");
    let n_outs = plan.output_count();
    let mut outs = vec![0.0f64; n_outs];
    let allocs = warm_until_zero(|| {
        measure(|| {
            plan.eval_outputs_into(&sol, &base, 1, SimdMode::Auto, &mut outs)
                .expect("eval");
        })
    });
    assert_eq!(allocs, 0, "templated forward eval allocated {allocs}");

    let mut ops = vec![MosOpPoint::default(); plan.mos_device_count()];
    let allocs = warm_until_zero(|| {
        measure(|| {
            plan.extract_mos_op_into(&sol, &base, &mut ops)
                .expect("ops");
        })
    });
    assert_eq!(
        allocs, 0,
        "templated extract_mos_op_into allocated {allocs}"
    );
    let _ = probe;
    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
}

/// Section 2.3, second half: the *whole* solver surface at 1 and 16 corners on
/// the templated multi-flavor circuit.
///
/// The other zero-allocation suites each cover one solver on a non-templated
/// deck. This one pins the property the batch is actually about: with shape
/// templating on, the fused programmes, the charge/PSD programmes and the
/// per-instance slot resolution all run out of thread-local scratch, for every
/// solver and for both packing axes.
#[test]
fn templated_multi_flavor_all_solvers_allocate_nothing() {
    use zym_circuit::hb::{HarmonicBalancePlan, HbConfig};
    use zym_circuit::transient::{NonlinearTransientPlan, TransientConfig};

    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    std::env::set_var("ZYM_DEVICE_TEMPLATES", "1");
    let (net, probe) = multi_flavor_stage();
    let dc_plan = NonlinearDcPlan::compile(&net).expect("dc plan");
    let names: Vec<String> = dc_plan.param_names().to_vec();
    let base: Vec<f64> = names
        .iter()
        .map(|n| if n == "w_ref" { 5e-6 } else { 0.0 })
        .collect();
    let corner_rows = |cases: usize| -> Vec<f64> {
        let mut corners = Vec::with_capacity(cases * base.len());
        for c in 0..cases {
            for (i, &v) in base.iter().enumerate() {
                corners.push(if names[i] == "w_ref" {
                    v * (1.0 + 0.01 * c as f64)
                } else {
                    v + 0.001 * c as f64
                });
            }
        }
        corners
    };

    // ---- coupled DC -> AC VJP ----
    let coupled = net
        .compile_dc_ac_adjoint_plan(&[zedef_probe(&net, probe)])
        .expect("coupled plan");
    let omegas = [2.0 * std::f64::consts::PI * 1.0e3];
    for cases in [1usize, 16] {
        let corners = corner_rows(cases);
        let ac_len = cases * omegas.len() * coupled.num_probes();
        let z = vec![0.0f64; ac_len];
        let cot = vec![1.0f64; ac_len];
        let mut dc = vec![0.0f64; cases * coupled.num_probes()];
        let mut re = vec![0.0f64; ac_len];
        let mut im = vec![0.0f64; ac_len];
        let mut grads = vec![0.0f64; cases * base.len()];
        let cfg = DcSolveConfig::default();
        let allocs = warm_until_zero(|| {
            measure(|| {
                coupled
                    .solve_dc_ac_vjp_into(
                        &corners,
                        cases,
                        &omegas,
                        &cot,
                        &z,
                        None,
                        &mut dc,
                        &mut re,
                        &mut im,
                        &mut grads,
                        &cfg,
                        SimdMode::Auto,
                    )
                    .expect("coupled vjp");
            })
        });
        assert_eq!(
            allocs, 0,
            "templated coupled VJP at {cases} corner(s) allocated {allocs}"
        );
    }

    // ---- noise forward + VJP ----
    let noise = NoisePlan::compile(&net, NoiseConfig::new(zedef_probe(&net, probe), GND))
        .expect("noise plan");
    let freqs = [1.0e3, 1.0e5];
    for cases in [1usize, 16] {
        let corners = corner_rows(cases);
        let nf = freqs.len();
        let mut onoise = vec![0.0f64; cases * nf];
        let mut inoise = vec![0.0f64; cases * nf];
        let mut gain = vec![0.0f64; cases * nf];
        let mut grads = vec![0.0f64; cases * base.len()];
        let cot_on = vec![1.0f64; cases * nf];
        let cot_in = vec![0.0f64; cases * nf];
        let cfg = DcSolveConfig::default();
        let allocs = warm_until_zero(|| {
            measure(|| {
                noise
                    .solve_noise_vjp_into(
                        &corners,
                        cases,
                        &freqs,
                        &cot_on,
                        &cot_in,
                        None,
                        &mut onoise,
                        &mut inoise,
                        &mut gain,
                        &mut grads,
                        &cfg,
                        SimdMode::Auto,
                    )
                    .expect("noise vjp");
            })
        });
        assert_eq!(
            allocs, 0,
            "templated noise VJP at {cases} corner(s) allocated {allocs}"
        );
    }

    // ---- transient BDF-2 VJP ----
    let transient =
        NonlinearTransientPlan::compile(&net, TransientConfig::default()).expect("transient plan");
    let n_steps = 4usize;
    let tprobe = zedef_unknown(&net, probe);
    let cfg = TransientConfig::default();
    let mut grads = vec![0.0f64; base.len()];
    let mut samples = vec![0.0f64; n_steps + 1];
    let mut d_loss = vec![0.0f64; n_steps + 1];
    d_loss[n_steps] = 1.0;
    let allocs = warm_until_zero(|| {
        measure(|| {
            transient
                .solve_fixed_step_vjp_into(
                    &base,
                    2e-9,
                    n_steps,
                    &[tprobe],
                    &d_loss,
                    &mut samples,
                    &mut grads,
                    &cfg,
                    SimdMode::Auto,
                )
                .expect("transient vjp");
        })
    });
    assert_eq!(allocs, 0, "templated transient VJP allocated {allocs}");

    // ---- harmonic balance VJP ----
    let hb = HarmonicBalancePlan::compile(&net, &HbConfig::new(1.0e7, 1)).expect("hb plan");
    let k = hb.spectrum_len();
    let d_loss: Vec<f64> = (0..k).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let mut hb_probes = vec![0.0f64; k];
    let mut grads = vec![0.0f64; base.len()];
    let allocs = warm_until_zero(|| {
        measure(|| {
            hb.solve_batch_vjp_into(&base, &[tprobe], &d_loss, &mut hb_probes, &mut grads)
                .expect("hb vjp");
        })
    });
    assert_eq!(allocs, 0, "templated HB VJP allocated {allocs}");

    std::env::remove_var("ZYM_DEVICE_TEMPLATES");
}

/// Node id of the probe node from its unknown index.
fn zedef_probe(net: &NonlinearNetlist, unknown: usize) -> zym_circuit::NodeId {
    let mut found = zym_circuit::NodeId(0);
    for node in 0..net.net().nodes() {
        let id = zym_circuit::NodeId(node);
        if net.net().node_unknown(id) == Some(unknown) {
            found = id;
            break;
        }
    }
    found
}

/// Unknown index of a node.
fn zedef_unknown(net: &NonlinearNetlist, node: usize) -> usize {
    net.net()
        .node_unknown(zym_circuit::NodeId(node as u32))
        .expect("node is an unknown")
}
