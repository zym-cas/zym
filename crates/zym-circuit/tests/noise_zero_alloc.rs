//! Compiled `.noise` forward and coupled DC→noise VJP hot loops perform zero
//! heap allocations after warm-up.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use zym_circuit::spice::{parse_spice, SpiceParseConfig};
use zym_circuit::{DcSolveConfig, SimdMode};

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

const DECK: &str = "\
* noise zero alloc
.param rc=1k is=1e-14
V1 in 0 dc 0.7 ac 1
R1 in d {rc}
D1 d 0 DM
.model DM D(IS={is} N=1 RS=0 CJO=1p KF=1e-16 AF=1)
.noise v(d) V1 dec 8 1 1meg
.end
";

fn measure(f: impl FnOnce()) -> usize {
    ALLOCATIONS.store(0, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Relaxed);
    f();
    ACTIVE.store(false, Ordering::Relaxed);
    ALLOCATIONS.load(Ordering::Relaxed)
}

fn warm_until_zero(mut run: impl FnMut() -> usize) -> usize {
    for _ in 0..64 {
        let allocations = run();
        if allocations == 0 {
            return 0;
        }
    }
    run()
}

/// A diode with a flicker source that is *active* (`KF > 0`, `AF != 1`) and a
/// general `1/f^EF` bucket (`EF = 0.85`), which is a separate kernel path from
/// the `ef == 1.0` one.
const DECK_EF_NONUNIT: &str = "\
* noise zero alloc (general 1/f^EF bucket)
.param rc=1k is=1e-14
V1 in 0 dc 0.7 ac 1
R1 in d {rc}
D1 d 0 DM
.model DM D(IS={is} N=1 RS=0 CJO=1p KF=1e-16 AF=1.2 EF=0.85)
.noise v(d) V1 dec 8 1 1meg
.end
";

#[test]
fn noise_forward_and_vjp_allocate_nothing() {
    noise_paths_allocate_nothing(DECK);
}

#[test]
fn noise_forward_and_vjp_allocate_nothing_general_flicker() {
    noise_paths_allocate_nothing(DECK_EF_NONUNIT);
}

fn noise_paths_allocate_nothing(deck: &'static str) {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let circuit = parse_spice(
        deck,
        &SpiceParseConfig {
            symbolic_params: vec!["rc".into(), "is".into()],
            temp_k: 300.15,
            ..SpiceParseConfig::default()
        },
    )
    .unwrap();
    let plan = circuit.compile_noise_plan().unwrap();
    let base_freqs = circuit.noise_frequencies().unwrap();
    let cfg = DcSolveConfig::default();
    for (n_corners, n_freq) in [(1usize, 64usize), (64, 16)] {
        let freqs: Vec<f64> = (0..n_freq)
            .map(|k| 10f64.powf(6.0 * k as f64 / (n_freq.max(2) - 1) as f64))
            .collect();
        let _ = &base_freqs;
        let corners: Vec<f64> = (0..n_corners)
            .flat_map(|c| [1000.0 + c as f64, 1e-14])
            .collect();
        let len = n_corners * n_freq;
        let n_src = plan.num_noise_sources();
        for mode in [
            SimdMode::Off,
            SimdMode::Auto,
            SimdMode::Avx2,
            SimdMode::Avx512,
        ] {
            if !mode.is_available() {
                continue;
            }
            let mut onoise = vec![0.0; len];
            let mut inoise = vec![0.0; len];
            let mut gain = vec![0.0; len];
            let mut rms = vec![0.0; n_corners];
            let mut device = vec![0.0; n_corners * n_src];
            let mut grads = vec![0.0; n_corners * 2];
            let cot_on = vec![1.0; len];
            let cot_in = vec![0.0; len];
            let mut run = || {
                measure(|| {
                    plan.solve_noise_into(
                        &corners,
                        n_corners,
                        &freqs,
                        &mut onoise,
                        &mut inoise,
                        &mut gain,
                        &cfg,
                        mode,
                    )
                    .unwrap();
                    plan.solve_integrated_noise_into(
                        &corners,
                        n_corners,
                        &freqs,
                        false,
                        &mut rms,
                        &mut onoise,
                        &mut inoise,
                        &mut device,
                        &cfg,
                        mode,
                    )
                    .unwrap();
                    plan.solve_noise_vjp_into(
                        &corners,
                        n_corners,
                        &freqs,
                        &cot_on,
                        &cot_in,
                        None,
                        &mut onoise,
                        &mut inoise,
                        &mut gain,
                        &mut grads,
                        &cfg,
                        mode,
                    )
                    .unwrap();
                    plan.solve_integrated_noise_vjp_into(
                        &corners,
                        n_corners,
                        &freqs,
                        false,
                        &mut rms,
                        &mut onoise,
                        &mut inoise,
                        &mut device,
                        &mut grads,
                        &cfg,
                        mode,
                    )
                    .unwrap();
                })
            };
            assert_eq!(
                warm_until_zero(&mut run),
                0,
                "mode {mode:?} corners {n_corners} freqs {n_freq} allocated"
            );
        }
    }
}

#[test]
fn transformer_mutual_noise_vjp_allocates_nothing() {
    use zym_circuit::noise::{NoiseConfig, NoisePlan};
    use zym_circuit::NonlinearNetlist;
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let p = net.node("p");
    let s = net.node("s");
    let k = net.param("k");
    let l1 = net.param("L1");
    let l2 = net.param("L2");
    net.add_vsrc(vin, zym_circuit::GND, 0.0);
    net.add_resistor(vin, p, 50.0);
    let a = net.add_inductor(p, zym_circuit::GND, zym_circuit::ElemValue::Sym(l1));
    let b = net.add_inductor(s, zym_circuit::GND, zym_circuit::ElemValue::Sym(l2));
    net.add_mutual_inductance(a, b, zym_circuit::ElemValue::Sym(k))
        .unwrap();
    net.add_resistor(s, zym_circuit::GND, 1e3);
    net.add_diode(s, zym_circuit::GND, 1e-14, 0.025_864_8)
        .unwrap();
    let plan = NoisePlan::compile(&net, NoiseConfig::new(s, zym_circuit::GND)).unwrap();
    let base = [0.95, 1e-3, 4e-3];
    let freqs = [1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];
    let cfg = DcSolveConfig::default();
    let cot = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let zeros = [0.0; 8];
    let mut o = [0.0; 8];
    let mut i = [0.0; 8];
    let mut g = [0.0; 8];
    let mut grads = [0.0; 3];
    let run = |o: &mut [f64], i: &mut [f64], g: &mut [f64], grads: &mut [f64]| {
        plan.solve_noise_vjp_into(
            &base,
            1,
            &freqs,
            &cot,
            &zeros,
            None,
            o,
            i,
            g,
            grads,
            &cfg,
            SimdMode::Off,
        )
        .unwrap();
    };
    for _ in 0..3 {
        run(&mut o, &mut i, &mut g, &mut grads);
    }
    let mut allocations = 1usize;
    for _ in 0..64 {
        ALLOCATIONS.store(0, Ordering::Relaxed);
        ACTIVE.store(true, Ordering::SeqCst);
        run(&mut o, &mut i, &mut g, &mut grads);
        ACTIVE.store(false, Ordering::SeqCst);
        allocations = ALLOCATIONS.load(Ordering::Relaxed);
        if allocations == 0 {
            break;
        }
    }
    assert_eq!(allocations, 0, "mutual noise VJP allocated {allocations}");
}
