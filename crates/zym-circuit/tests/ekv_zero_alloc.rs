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
