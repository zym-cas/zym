//! Coupled DC→AC adjoint hot loops perform zero heap allocations.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_circuit::spice::{parse_spice, SpiceParseConfig};
use zym_circuit::{BodeLossKind, DcSolveConfig, SimdMode};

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

const BJT_DECK: &str = "\
* coupled dc-ac adjoint zero alloc
.param rc=2k cje=2p cjc=1p rb=1k
Vb b0 0 DC 0.65 AC 1
VCC vcc 0 5
Rb b0 b {rb}
Q1 c b 0 QN
Rc vcc c {rc}
.model QN NPN(IS=1e-14 BF=100 BR=2 NF=1.0 CJE={cje} VJE=0.75 MJE=0.33 CJC={cjc} VJC=0.75 MJC=0.33 TF=0.5n)
.end
";

fn measure(f: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Relaxed);
    f();
    ACTIVE.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

/// Pool workers start lazily and allocate their thread-local scratch on the
/// first task they claim. Repeat the measured call until every worker has
/// been woken once, then take the next (allocation-free) call as the result.
fn warm_until_zero(mut run: impl FnMut() -> usize) -> usize {
    for _ in 0..64 {
        let allocations = run();
        if allocations == 0 {
            return 0;
        }
    }
    run()
}

#[test]
fn coupled_dc_ac_adjoint_hot_loops_allocate_nothing() {
    let _guard = TEST_LOCK.lock().unwrap();
    let config = SpiceParseConfig {
        symbolic_params: vec!["rc".into(), "cje".into(), "cjc".into(), "rb".into()],
        ..Default::default()
    };
    let circuit = parse_spice(BJT_DECK, &config).expect("parse");
    let probe = circuit.node_id("c").expect("c");
    let plan = circuit
        .netlist
        .compile_dc_ac_adjoint_plan(&[probe])
        .expect("coupled plan");
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|name| match name.as_str() {
            "rc" => 2000.0,
            "cje" => 2e-12,
            "cjc" => 1e-12,
            "rb" => 1e3,
            other => panic!("unexpected parameter {other}"),
        })
        .collect();
    let modes = [
        SimdMode::Off,
        SimdMode::Avx2,
        SimdMode::Avx512,
        SimdMode::Auto,
    ];
    for &(n_corners, n_freq) in &[(1usize, 64usize), (64usize, 16usize)] {
        let mut corners = Vec::with_capacity(n_corners * base.len());
        for case in 0..n_corners {
            for (p, &v) in base.iter().enumerate() {
                corners.push(v * (1.0 + 1e-3 * ((case + p) as f64)));
            }
        }
        let omegas: Vec<f64> = (0..n_freq)
            .map(|k| 2.0 * std::f64::consts::PI * 1e3 * 1.3f64.powi(k as i32))
            .collect();
        let ac_len = n_corners * n_freq;
        let cot_re = vec![0.1f64; ac_len];
        let cot_im = vec![-0.05f64; ac_len];
        let targets_re = vec![10.0f64; ac_len];
        let weights = vec![1.0f64; ac_len];
        let cfg = DcSolveConfig::default();
        let mut dc = vec![0.0; n_corners];
        let mut ar = vec![0.0; ac_len];
        let mut ai = vec![0.0; ac_len];
        let mut grads = vec![0.0; n_corners * base.len()];
        let sens_len = ac_len * base.len();
        let mut sens_re = vec![0.0; sens_len];
        let mut sens_im = vec![0.0; sens_len];
        let mut mag_sens = vec![0.0; sens_len];
        let mut losses = vec![0.0; n_corners];
        for mode in modes {
            // VJP.
            plan.solve_dc_ac_vjp_into(
                &corners, n_corners, &omegas, &cot_re, &cot_im, None, &mut dc, &mut ar, &mut ai,
                &mut grads, &cfg, mode,
            )
            .expect("warm vjp");
            let allocs = warm_until_zero(|| {
                measure(|| {
                    plan.solve_dc_ac_vjp_into(
                        &corners, n_corners, &omegas, &cot_re, &cot_im, None, &mut dc, &mut ar,
                        &mut ai, &mut grads, &cfg, mode,
                    )
                    .expect("vjp");
                })
            });
            assert_eq!(allocs, 0, "vjp {mode:?} {n_corners}x{n_freq}");

            // Sensitivities.
            plan.solve_dc_ac_sensitivities_into(
                &corners,
                n_corners,
                &omegas,
                &mut dc,
                &mut ar,
                &mut ai,
                &mut sens_re,
                &mut sens_im,
                Some(&mut mag_sens),
                &cfg,
                mode,
            )
            .expect("warm sensitivities");
            let allocs = warm_until_zero(|| {
                measure(|| {
                    plan.solve_dc_ac_sensitivities_into(
                        &corners,
                        n_corners,
                        &omegas,
                        &mut dc,
                        &mut ar,
                        &mut ai,
                        &mut sens_re,
                        &mut sens_im,
                        Some(&mut mag_sens),
                        &cfg,
                        mode,
                    )
                    .expect("sensitivities");
                })
            });
            assert_eq!(allocs, 0, "sensitivities {mode:?} {n_corners}x{n_freq}");

            // Fused Bode MSE.
            plan.solve_dc_ac_bode_mse_vjp_into(
                &corners,
                n_corners,
                &omegas,
                BodeLossKind::MagDbMse,
                &targets_re,
                None,
                Some(&weights),
                &mut losses,
                &mut dc,
                &mut ar,
                &mut ai,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("warm bode");
            let allocs = warm_until_zero(|| {
                measure(|| {
                    plan.solve_dc_ac_bode_mse_vjp_into(
                        &corners,
                        n_corners,
                        &omegas,
                        BodeLossKind::MagDbMse,
                        &targets_re,
                        None,
                        Some(&weights),
                        &mut losses,
                        &mut dc,
                        &mut ar,
                        &mut ai,
                        &mut grads,
                        &cfg,
                        mode,
                    )
                    .expect("bode mse");
                })
            });
            assert_eq!(allocs, 0, "bode {mode:?} {n_corners}x{n_freq}");
        }
    }
}

#[test]
fn transformer_mutual_coupled_ac_vjp_allocates_nothing() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut net = zym_circuit::NonlinearNetlist::new();
    let vcc = net.node("vcc");
    let b = net.node("b");
    let c = net.node("c");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    net.add_vsrc(vcc, zym_circuit::GND, 5.0);
    let a = net.add_inductor(vcc, c, zym_circuit::ElemValue::Sym(l1));
    let b2 = net.add_inductor(s, zym_circuit::GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, b2, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, zym_circuit::GND, 1e3);
    net.add_vsrc(b, zym_circuit::GND, 0.65);
    net.add_bjt_ebers_moll(c, b, zym_circuit::GND, 1e-16, 100.0, 1.0, 0.025_864_8)
        .unwrap();
    let plan = net
        .compile_dc_ac_adjoint_plan(&[s])
        .expect("compile coupled plan");
    let base = [0.95, 1e-3, 4e-3];
    let omegas = [1e3, 1e4, 1e5, 1e6];
    let cot_re = [1.0, 0.0, 0.0, 0.0];
    let cot_im = [0.0; 4];
    let mut dc = [0.0];
    let mut ar = [0.0; 4];
    let mut ai = [0.0; 4];
    let mut grads = [0.0; 3];
    let cfg = DcSolveConfig::default();
    let run = |dc: &mut [f64], ar: &mut [f64], ai: &mut [f64], grads: &mut [f64]| {
        plan.solve_dc_ac_vjp_into(
            &base,
            1,
            &omegas,
            &cot_re,
            &cot_im,
            None,
            dc,
            ar,
            ai,
            grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("coupled vjp");
    };
    for _ in 0..3 {
        run(&mut dc, &mut ar, &mut ai, &mut grads);
    }
    let mut allocations = 1usize;
    for _ in 0..64 {
        ALLOCATIONS.store(0, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::SeqCst);
        run(&mut dc, &mut ar, &mut ai, &mut grads);
        ACTIVE.store(false, Ordering::SeqCst);
        allocations = ALLOCATIONS.load(Ordering::Relaxed);
        if allocations == 0 {
            break;
        }
    }
    assert_eq!(
        allocations, 0,
        "mutual coupled AC VJP allocated {allocations}"
    );
}
