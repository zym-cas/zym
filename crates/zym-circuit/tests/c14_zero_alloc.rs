//! Batch C14 zero-allocation gate: proves 0 heap allocations after warm-up
//! for `TwoToneHbPlan` (`solve_batch_into`, `solve_sweep_into`,
//! `solve_batch_vjp_into`, `solve_vjp_from_spectrum_into`) across
//! `Scalar / AVX2 / AVX-512 / Auto`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

use zym_circuit::{
    EkvMosValues, ElemValue, MosPolarity, NonlinearNetlist, SimdMode, TwoToneHbConfig,
    TwoToneHbPlan, TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::RegionKind;

static TEST_LOCK: Mutex<()> = Mutex::new(());

struct CountingAllocator;

static COUNT_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ENABLED.load(Ordering::Relaxed) {
            ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    COUNT_ENABLED.store(true, Ordering::SeqCst);
    let out = f();
    COUNT_ENABLED.store(false, Ordering::SeqCst);
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    (out, count)
}

fn modes_to_test() -> Vec<SimdMode> {
    let mut modes = vec![SimdMode::Off, SimdMode::Auto];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            modes.push(SimdMode::Avx2);
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma")
        {
            modes.push(SimdMode::Avx512);
        }
    }
    modes
}

fn build_templated_ekv_amp(mode: SimdMode) -> (TwoToneHbPlan, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias_n = net.node("vbias_n");
    let rf_in = net.node("rf_in");
    let gate = net.node("gate");
    let drain = net.node("drain");
    let out = net.node("out");

    let v_bias = net.param("v_bias");
    let _v_rf1 = net.param("v_rf1");
    let _v_rf2 = net.param("v_rf2");
    let r_load = net.param("r_load");

    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vbias_n, GND, ElemValue::Sym(v_bias));
    let rf_src = net.add_vsrc(rf_in, vbias_n, 0.0);
    net.add_resistor(rf_in, gate, 50.0);

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = 60.0e-6.into();
    nmos.l = 0.18e-6.into();
    nmos.kp = 2.4e-4.into();
    nmos.vto = 0.42.into();
    nmos.cox = 9.0e-3.into();
    nmos.cbd = 20.0e-15.into();
    nmos.cbs = 20.0e-15.into();
    net.add_ekv_mos_values(drain, gate, GND, GND, &nmos)
        .expect("nmos");

    net.add_inductor(vdd, drain, 2.2e-9);
    net.add_capacitor(drain, GND, 1.9e-12);
    net.add_capacitor(drain, out, 100.0e-12);
    net.add_resistor(out, GND, ElemValue::Sym(r_load));

    let out_unk = net.net().node_unknown(out).unwrap();
    let syms = net.param_symbols().to_vec();
    let cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 3 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(syms[1])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[2])),
        ])
        .with_simd(mode);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("compile ekv amp");
    let base = vec![0.70, 0.03, 0.03, 50.0];
    (plan, out_unk, base)
}

fn build_diode_mixer(mode: SimdMode) -> (TwoToneHbPlan, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let lo_in = net.node("lo_in");
    let rf_in = net.node("rf_in");
    let mix = net.node("mix");
    let out = net.node("out");

    let _v_lo = net.param("v_lo");
    let _v_rf = net.param("v_rf");
    let r_if = net.param("r_if");

    let lo_src = net.add_vsrc(lo_in, GND, 0.45);
    net.add_resistor(lo_in, mix, 50.0);
    let rf_src = net.add_vsrc(rf_in, GND, 0.0);
    net.add_resistor(rf_in, mix, 50.0);
    let is = net.arena().rat(RegionKind::Base, 1, 1_000_000_000_000);
    let vt = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    net.add_diode_with_cap(mix, out, is, vt, 200e-15, 0.7, 0.35, 0.5, 20e-12)
        .expect("diode");
    net.add_resistor(out, GND, ElemValue::Sym(r_if));
    net.add_capacitor(out, GND, 2.0e-12);

    let out_unk = net.net().node_unknown(out).unwrap();
    let syms = net.param_symbols().to_vec();
    let cfg = TwoToneHbConfig::new(1.0e9, 100.0e6, TwoToneTruncation::Box { h1: 5, h2: 2 })
        .with_tone_sources(vec![
            TwoToneSource::cos(lo_src, 1, 0, ElemValue::Sym(syms[0])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[1])),
        ])
        .with_simd(mode);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("compile mixer");
    let base = vec![0.35, 0.03, 200.0];
    (plan, out_unk, base)
}

fn verify_plan_zero_alloc(plan: &TwoToneHbPlan, out_unk: usize, base: &[f64], label: &str) {
    let n_hb = plan.total_unknowns();
    let k = plan.spectrum_len();
    let np = plan.param_count();

    // 1. Single-corner solve_batch_into + solve_vjp_from_spectrum_into + solve_batch_vjp_into
    let mut spec1 = vec![0.0; n_hb];
    let mut cot_full = vec![0.0; n_hb];
    cot_full[out_unk * k + 1] = 1.0;
    let mut grad1 = vec![0.0; np];
    let mut d_loss1 = vec![0.0; k];
    d_loss1[1] = 1.0;
    let mut probe1 = vec![0.0; k];

    for _ in 0..3 {
        let r = plan.solve_batch_into(base, 1, &mut spec1).unwrap();
        assert!(r.all_converged(), "{label} 1-corner fwd failed");
        plan.solve_vjp_from_spectrum_into(base, 1, &spec1, &cot_full, &mut grad1)
            .unwrap();
        let rv = plan
            .solve_batch_vjp_into(base, &[out_unk], &d_loss1, &mut probe1, &mut grad1)
            .unwrap();
        assert!(rv.all_converged(), "{label} 1-corner vjp failed");
    }

    let (r_fwd1, a_fwd1) = measure_allocs(|| plan.solve_batch_into(base, 1, &mut spec1).unwrap());
    assert!(r_fwd1.all_converged());
    assert_eq!(
        a_fwd1, 0,
        "{label} 1-corner solve_batch_into allocated {a_fwd1}"
    );

    let (_, a_vjp_spec) = measure_allocs(|| {
        plan.solve_vjp_from_spectrum_into(base, 1, &spec1, &cot_full, &mut grad1)
            .unwrap()
    });
    assert_eq!(
        a_vjp_spec, 0,
        "{label} 1-corner solve_vjp_from_spectrum_into allocated {a_vjp_spec}"
    );

    let (r_vjp1, a_vjp1) = measure_allocs(|| {
        plan.solve_batch_vjp_into(base, &[out_unk], &d_loss1, &mut probe1, &mut grad1)
            .unwrap()
    });
    assert!(r_vjp1.all_converged());
    assert_eq!(
        a_vjp1, 0,
        "{label} 1-corner solve_batch_vjp_into allocated {a_vjp1}"
    );

    // 2. Multi-corner batch: warm all pool workers first (`WARM_BLOCKS * w`),
    //    then measure 16-corner batch forward + VJP.
    let w = plan.lanes().max(1);
    let n_warm = 64 * w;
    {
        let mut warm_c = Vec::with_capacity(n_warm * np);
        for i in 0..n_warm {
            let mut row = base.to_vec();
            row[1] *= 0.8 + 0.005 * (i % 16) as f64;
            warm_c.extend_from_slice(&row);
        }
        let mut warm_s = vec![0.0; n_warm * n_hb];
        let warm_dl = vec![1.0; n_warm * k];
        let mut warm_p = vec![0.0; n_warm * k];
        let mut warm_g = vec![0.0; n_warm * np];
        for _ in 0..2 {
            plan.solve_batch_into(&warm_c, n_warm, &mut warm_s).unwrap();
            plan.solve_batch_vjp_into(&warm_c, &[out_unk], &warm_dl, &mut warm_p, &mut warm_g)
                .unwrap();
        }
    }

    let n_multi = 16usize;
    let mut corners = Vec::with_capacity(n_multi * np);
    for i in 0..n_multi {
        let mut row = base.to_vec();
        row[1] *= 0.8 + 0.03 * i as f64;
        corners.extend_from_slice(&row);
    }
    let mut spec_m = vec![0.0; n_multi * n_hb];
    let d_loss_m = vec![1.0; n_multi * k];
    let mut probe_m = vec![0.0; n_multi * k];
    let mut grad_m = vec![0.0; n_multi * np];

    for _ in 0..2 {
        let r = plan
            .solve_batch_into(&corners, n_multi, &mut spec_m)
            .unwrap();
        assert!(r.all_converged());
        let rv = plan
            .solve_batch_vjp_into(&corners, &[out_unk], &d_loss_m, &mut probe_m, &mut grad_m)
            .unwrap();
        assert!(rv.all_converged());
    }
    let (r_fwd_m, a_fwd_m) = measure_allocs(|| {
        plan.solve_batch_into(&corners, n_multi, &mut spec_m)
            .unwrap()
    });
    assert!(r_fwd_m.all_converged());
    assert_eq!(
        a_fwd_m, 0,
        "{label} multi-corner solve_batch_into allocated {a_fwd_m}"
    );

    let (r_vjp_m, a_vjp_m) = measure_allocs(|| {
        plan.solve_batch_vjp_into(&corners, &[out_unk], &d_loss_m, &mut probe_m, &mut grad_m)
            .unwrap()
    });
    assert!(r_vjp_m.all_converged());
    assert_eq!(
        a_vjp_m, 0,
        "{label} multi-corner solve_batch_vjp_into allocated {a_vjp_m}"
    );

    // 3. Ordered sweep (`solve_sweep_into`) — both sequential (12 pts) and chunked (128 pts)
    for n_sweep in [12usize, 128usize] {
        let mut sw_corners = Vec::with_capacity(n_sweep * np);
        for i in 0..n_sweep {
            let mut row = base.to_vec();
            row[1] = 0.005 + 0.0005 * i as f64;
            sw_corners.extend_from_slice(&row);
        }
        let mut sw_out = vec![0.0; n_sweep * n_hb];
        for _ in 0..4 {
            let r = plan
                .solve_sweep_into(&sw_corners, n_sweep, &mut sw_out)
                .unwrap();
            assert!(r.all_converged());
        }
        let (r_sw, a_sw) = measure_allocs(|| {
            plan.solve_sweep_into(&sw_corners, n_sweep, &mut sw_out)
                .unwrap()
        });
        assert!(r_sw.all_converged());
        assert_eq!(
            a_sw, 0,
            "{label} solve_sweep_into ({n_sweep} pts) allocated {a_sw}"
        );
    }
}

#[test]
fn two_tone_hb_zero_alloc_across_simd_modes() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for mode in modes_to_test() {
        let (ekv_plan, ekv_out, ekv_base) = build_templated_ekv_amp(mode);
        verify_plan_zero_alloc(&ekv_plan, ekv_out, &ekv_base, &format!("EKV-{mode:?}"));

        let (mix_plan, mix_out, mix_base) = build_diode_mixer(mode);
        verify_plan_zero_alloc(&mix_plan, mix_out, &mix_base, &format!("Mixer-{mode:?}"));
    }
}
