use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

use zym_circuit::{
    AutoStartup, AutonomousHbConfig, AutonomousHbPlan, AutonomousPnoiseConfig,
    AutonomousPnoisePlan, EkvMosValues, ElemValue, HbConfig, HbLinearSolver, HbPacConfig,
    HbPacPlan, HbPnoiseConfig, HbPnoisePlan, MosPolarity, NonlinearNetlist, GND,
};
use zym_core::RegionKind;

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

fn build_pac_test_netlist(solver: HbLinearSolver) -> (NonlinearNetlist, HbPacPlan, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let r_s = net.param("r_s");
    let c_if = net.param("c_if");
    let n_lo = net.node("n_lo");
    let n_rf = net.node("n_rf");
    let n_if = net.node("n_if");
    net.add_vsrc_sine(n_lo, GND, 0.35, 0.35, 10.0e6, 0.0, 0.0, 0.0);
    let rf_src = net.add_vsrc(n_rf, GND, 0.0);
    net.add_resistor(n_rf, n_lo, 50.0);
    let is = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    let nvt = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    let cjo = net.arena().rat(RegionKind::Base, 5, 10_000_000_000_000);
    let vj = net.arena().rat(RegionKind::Base, 7, 10);
    let mj = net.arena().rat(RegionKind::Base, 1, 2);
    let fc = net.arena().rat(RegionKind::Base, 1, 2);
    let tt = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    net.add_diode_with_cap(n_lo, n_if, is, nvt, cjo, vj, mj, fc, tt)
        .expect("diode");
    net.add_resistor(n_if, GND, ElemValue::Sym(r_s));
    net.add_capacitor(n_if, GND, ElemValue::Sym(c_if));

    let out_unk = net.net().node_unknown(n_if).unwrap();
    let mut cfg = HbPacConfig::new(10.0e6, 5, vec![out_unk]).with_input_source(rf_src);
    cfg.hb = HbConfig::new(10.0e6, 5).with_linear_solver(solver);
    let plan = HbPacPlan::compile(&net, &cfg).expect("pac compile");
    let base: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "r_s" => 500.0,
            "c_if" => 10.0e-12,
            _ => unreachable!(),
        })
        .collect();
    (net, plan, base)
}

#[test]
fn hb_pac_forward_pxf_and_vjp_zero_alloc_after_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        let (_net, plan, params) = build_pac_test_netlist(solver);
        let freqs = [11.0e6, 12.0e6, 13.0e6];
        let k = plan.spectrum_len();
        let mut re = vec![0.0; freqs.len() * k];
        let mut im = vec![0.0; freqs.len() * k];
        let cot_re = vec![1.0; freqs.len() * k];
        let cot_im = vec![0.5; freqs.len() * k];
        let mut grads = vec![0.0; params.len()];
        let n_u = plan.unknowns();
        let mut pxf_re = vec![0.0; freqs.len() * n_u * k];
        let mut pxf_im = vec![0.0; freqs.len() * n_u * k];

        // Warmup
        plan.solve_pac_into(&params, &freqs, &mut re, &mut im)
            .expect("warm fwd");
        plan.solve_pac_pxf_into(&params, &freqs, 0, -1, &mut pxf_re, &mut pxf_im)
            .expect("warm pxf");
        plan.solve_pac_vjp_into(
            &params, &freqs, &cot_re, &cot_im, &mut re, &mut im, &mut grads,
        )
        .expect("warm vjp");

        let (r1, a_fwd) = measure_allocs(|| plan.solve_pac_into(&params, &freqs, &mut re, &mut im));
        r1.expect("fwd");
        assert_eq!(
            a_fwd, 0,
            "HbPac {solver:?} solve_pac_into allocated {a_fwd} times"
        );

        let (r2, a_pxf) = measure_allocs(|| {
            plan.solve_pac_pxf_into(&params, &freqs, 0, -1, &mut pxf_re, &mut pxf_im)
        });
        r2.expect("pxf");
        assert_eq!(
            a_pxf, 0,
            "HbPac {solver:?} solve_pac_pxf_into allocated {a_pxf} times"
        );

        let (r3, a_vjp) = measure_allocs(|| {
            plan.solve_pac_vjp_into(
                &params, &freqs, &cot_re, &cot_im, &mut re, &mut im, &mut grads,
            )
        });
        r3.expect("vjp");
        assert_eq!(
            a_vjp, 0,
            "HbPac {solver:?} solve_pac_vjp_into allocated {a_vjp} times"
        );
    }
}

#[test]
fn autonomous_pss_solve_freq_grad_and_vjp_zero_alloc_after_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut net = NonlinearNetlist::new();
    let n_vdd = net.node("vdd");
    let n_vp = net.node("vp");
    let n_vn = net.node("vn");
    let l_sym = net.param("l_val");
    let c_sym = net.param("c_val");
    net.add_vsrc(n_vdd, GND, 1.2);
    net.add_inductor(n_vdd, n_vp, ElemValue::Sym(l_sym));
    net.add_inductor(n_vdd, n_vn, ElemValue::Sym(l_sym));
    net.add_resistor(n_vdd, n_vp, 1.5e3);
    net.add_resistor(n_vdd, n_vn, 1.5e3);
    net.add_capacitor(n_vp, GND, ElemValue::Sym(c_sym));
    net.add_capacitor(n_vn, GND, ElemValue::Sym(c_sym));

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = 35.0e-6.into();
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.cox = 8.5e-3.into();
    net.add_ekv_mos_values(n_vp, n_vn, GND, GND, &nmos)
        .expect("m1");
    net.add_ekv_mos_values(n_vn, n_vp, GND, GND, &nmos)
        .expect("m2");

    let u_vp = net.net().node_unknown(n_vp).unwrap() as u32;
    let mut cfg = AutonomousHbConfig::new(1.0e9, 5).with_phase_unknown(u_vp);
    cfg.startup = AutoStartup::TransientFft {
        t_stop: Some(35.0e-9),
        n_steps: 2048,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };
    let cold_plan = AutonomousHbPlan::compile(&net, &cfg).expect("cold");
    let base: Vec<f64> = cold_plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "l_val" => 10.0e-9,
            "c_val" => 2.5e-12,
            _ => unreachable!(),
        })
        .collect();
    let seed = cold_plan.solve_single(&base).expect("seed");
    assert!(seed.converged);

    let mut warm_cfg = cfg.clone();
    warm_cfg.startup = AutoStartup::Guess {
        f0_hz: seed.f_osc_hz * 1.005,
        x_init: seed.spectrum.clone(),
    };
    let plan = AutonomousHbPlan::compile(&net, &warm_cfg).expect("warm");
    let mut spec = vec![0.0; plan.total_unknowns()];
    let mut grads = vec![0.0; base.len()];
    let x_bar = vec![1.0; plan.total_unknowns()];

    // Warmup with both nominal and slightly perturbed parameter vectors
    plan.solve_into(&base, &mut spec).expect("warm1");
    plan.solve_freq_grad_into(&base, &mut spec, &mut grads)
        .expect("warm2");
    plan.solve_vjp_into(&base, &x_bar, 1.0, &mut spec, &mut grads)
        .expect("warm3");

    let mut p2 = base.clone();
    p2[0] *= 1.01;
    let (r_solve, a_solve) = measure_allocs(|| plan.solve_into(&p2, &mut spec));
    assert!(r_solve.expect("solve").converged);
    assert_eq!(
        a_solve, 0,
        "AutonomousHbPlan::solve_into allocated {a_solve} times"
    );

    let (r_fg, a_fg) = measure_allocs(|| plan.solve_freq_grad_into(&p2, &mut spec, &mut grads));
    assert!(r_fg.expect("fg").converged);
    assert_eq!(
        a_fg, 0,
        "AutonomousHbPlan::solve_freq_grad_into allocated {a_fg} times"
    );

    let (r_vjp, a_vjp) =
        measure_allocs(|| plan.solve_vjp_into(&p2, &x_bar, 1.0, &mut spec, &mut grads));
    assert!(r_vjp.expect("vjp").converged);
    assert_eq!(
        a_vjp, 0,
        "AutonomousHbPlan::solve_vjp_into allocated {a_vjp} times"
    );
}

#[test]
fn hb_pnoise_forward_and_vjp_zero_alloc_after_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        let mut net = NonlinearNetlist::new();
        let r_s = net.param("r_s");
        let c_if = net.param("c_if");
        let n_lo = net.node("n_lo");
        let n_rf = net.node("n_rf");
        let n_if = net.node("n_if");
        net.add_vsrc_sine(n_lo, GND, 0.35, 0.35, 10.0e6, 0.0, 0.0, 0.0);
        let rf_src = net.add_vsrc(n_rf, GND, 0.0);
        net.add_resistor(n_rf, n_lo, 50.0);
        let is = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
        let nvt = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
        let cjo = net.arena().rat(RegionKind::Base, 5, 10_000_000_000_000);
        let vj = net.arena().rat(RegionKind::Base, 7, 10);
        let mj = net.arena().rat(RegionKind::Base, 1, 2);
        let fc = net.arena().rat(RegionKind::Base, 1, 2);
        let tt = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
        net.add_diode_with_cap(n_lo, n_if, is, nvt, cjo, vj, mj, fc, tt)
            .expect("diode");
        net.add_resistor(n_if, GND, ElemValue::Sym(r_s));
        net.add_capacitor(n_if, GND, ElemValue::Sym(c_if));

        let cfg = HbPnoiseConfig::new(10.0e6, 5, n_if, GND)
            .with_linear_solver(solver)
            .with_input_port(rf_src, -1, 50.0)
            .with_image_sideband(1);
        let plan = HbPnoisePlan::compile(&net, &cfg).expect("pnoise compile");
        let params: Vec<f64> = plan
            .param_names()
            .iter()
            .map(|s| match s.as_str() {
                "r_s" => 500.0,
                "c_if" => 10.0e-12,
                _ => unreachable!(),
            })
            .collect();
        let freqs = [1.0e5, 5.0e5, 1.0e6];
        let nf = freqs.len();
        let n_src = plan.num_noise_sources();
        let mut psd = vec![0.0; nf];
        let mut ssb = vec![0.0; nf];
        let mut dsb = vec![0.0; nf];
        let mut gr = vec![0.0; nf];
        let mut gi = vec![0.0; nf];
        let mut dev = vec![0.0; nf * n_src];
        let cot = vec![1.0; nf];
        let ssb_cot = vec![0.5; nf];
        let mut grads = vec![0.0; params.len()];

        plan.solve_pnoise_into(
            &params,
            &freqs,
            &mut psd,
            &mut ssb,
            &mut dsb,
            &mut gr,
            &mut gi,
            Some(&mut dev),
        )
        .expect("warm fwd");
        plan.solve_pnoise_vjp_into(
            &params,
            &freqs,
            &cot,
            1.0,
            Some(&ssb_cot),
            None,
            &mut psd,
            &mut ssb,
            &mut dsb,
            &mut grads,
        )
        .expect("warm vjp");

        let (r1, a_fwd) = measure_allocs(|| {
            plan.solve_pnoise_into(
                &params,
                &freqs,
                &mut psd,
                &mut ssb,
                &mut dsb,
                &mut gr,
                &mut gi,
                Some(&mut dev),
            )
        });
        assert!(r1.expect("fwd") >= 0.0);
        assert_eq!(
            a_fwd, 0,
            "HbPnoisePlan {solver:?} solve_pnoise_into allocated {a_fwd} times"
        );

        let (r2, a_vjp) = measure_allocs(|| {
            plan.solve_pnoise_vjp_into(
                &params,
                &freqs,
                &cot,
                1.0,
                Some(&ssb_cot),
                None,
                &mut psd,
                &mut ssb,
                &mut dsb,
                &mut grads,
            )
        });
        assert!(r2.expect("vjp") >= 0.0);
        assert_eq!(
            a_vjp, 0,
            "HbPnoisePlan {solver:?} solve_pnoise_vjp_into allocated {a_vjp} times"
        );
    }
}

#[test]
fn autonomous_pnoise_forward_and_vjp_zero_alloc_after_warmup() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut net = NonlinearNetlist::new();
    let n_vdd = net.node("vdd");
    let n_vp = net.node("vp");
    let n_vn = net.node("vn");
    let l_sym = net.param("l_val");
    let c_sym = net.param("c_val");
    let vdd_src = net.add_vsrc(n_vdd, GND, 1.2);
    net.add_inductor(n_vdd, n_vp, ElemValue::Sym(l_sym));
    net.add_inductor(n_vdd, n_vn, ElemValue::Sym(l_sym));
    net.add_resistor(n_vdd, n_vp, 1.5e3);
    net.add_resistor(n_vdd, n_vn, 1.5e3);
    net.add_capacitor(n_vp, GND, ElemValue::Sym(c_sym));
    net.add_capacitor(n_vn, GND, ElemValue::Sym(c_sym));

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = 35.0e-6.into();
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.cox = 8.5e-3.into();
    nmos.kf = 1.0e-23.into();
    net.add_ekv_mos_values(n_vp, n_vn, GND, GND, &nmos)
        .expect("m1");
    net.add_ekv_mos_values(n_vn, n_vp, GND, GND, &nmos)
        .expect("m2");

    let u_vp = net.net().node_unknown(n_vp).unwrap() as u32;
    let mut cold_cfg = AutonomousHbConfig::new(1.0e9, 5).with_phase_unknown(u_vp);
    cold_cfg.startup = AutoStartup::TransientFft {
        t_stop: Some(35.0e-9),
        n_steps: 2048,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };
    let cold_plan = AutonomousHbPlan::compile(&net, &cold_cfg).expect("cold");
    let base: Vec<f64> = cold_plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "l_val" => 10.0e-9,
            "c_val" => 2.5e-12,
            _ => unreachable!(),
        })
        .collect();
    let seed = cold_plan.solve_single(&base).expect("seed");
    assert!(seed.converged);

    let mut cfg = AutonomousPnoiseConfig::new(1.0e9, 5)
        .with_phase_unknown(u_vp)
        .with_supply_sources(vec![vdd_src]);
    cfg.auto.startup = AutoStartup::Guess {
        f0_hz: seed.f_osc_hz * 1.005,
        x_init: seed.spectrum.clone(),
    };
    let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("compile");
    let offsets = [1.0e4, 1.0e6, 1.0e7];
    let noff = offsets.len();
    let n_src = plan.num_noise_sources();
    let mut spec = vec![0.0; plan.total_unknowns()];
    let mut pn_lin = vec![0.0; noff];
    let mut dbc = vec![0.0; noff];
    let mut wdbc = vec![0.0; noff];
    let mut fdbc = vec![0.0; noff];
    let mut fom = vec![0.0; noff];
    let mut dev = vec![0.0; noff * n_src];
    let mut grads = vec![0.0; base.len()];
    let cot_lin = vec![1.0e12; noff];
    let cot_dbc = vec![0.5; noff];
    let cot_fom = vec![0.25; noff];

    plan.solve_into(
        &base,
        &offsets,
        &mut spec,
        &mut pn_lin,
        &mut dbc,
        &mut wdbc,
        &mut fdbc,
        &mut fom,
        Some(&mut dev),
    )
    .expect("warm fwd");
    plan.solve_pnoise_vjp_into(
        &base,
        &offsets,
        &cot_lin,
        Some(&cot_dbc),
        Some(&cot_fom),
        1.0e-9,
        None,
        &mut spec,
        &mut pn_lin,
        &mut dbc,
        &mut fom,
        &mut grads,
    )
    .expect("warm vjp");

    let mut p2 = base.clone();
    p2[0] *= 1.01;
    let (r1, a_fwd) = measure_allocs(|| {
        plan.solve_into(
            &p2,
            &offsets,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut wdbc,
            &mut fdbc,
            &mut fom,
            Some(&mut dev),
        )
    });
    assert!(r1.expect("fwd").hb.converged);
    assert_eq!(
        a_fwd, 0,
        "AutonomousPnoisePlan::solve_into allocated {a_fwd} times"
    );

    let (r2, a_vjp) = measure_allocs(|| {
        plan.solve_pnoise_vjp_into(
            &p2,
            &offsets,
            &cot_lin,
            Some(&cot_dbc),
            Some(&cot_fom),
            1.0e-9,
            None,
            &mut spec,
            &mut pn_lin,
            &mut dbc,
            &mut fom,
            &mut grads,
        )
    });
    assert!(r2.expect("vjp").hb.converged);
    assert_eq!(
        a_vjp, 0,
        "AutonomousPnoisePlan::solve_pnoise_vjp_into allocated {a_vjp} times"
    );
}
