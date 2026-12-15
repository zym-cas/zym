//! Batch C14 Two-Tone Harmonic Balance benchmarks:
//! 1. Closely spaced 2.400 / 2.401 GHz EKV CMOS LNA/PA (Diamond H=5, K=61):
//!    1-corner forward vs forward+VJP, 5-pt FD speedup, and 64-pt P_in sweep (solve_sweep_into vs solve_batch_into);
//! 2. Strong-LO + RF Mixer (Box H1=7, H2=3, K=105): 1-corner and 64-corner forward vs VJP;
//! 3. 60-FET multi-flavor templated EKV Two-Tone HB compile time & SSA op counts.
//!
//! Run with:
//! - 1t:  `ZYM_NUM_THREADS=1 RAYON_NUM_THREADS=1 cargo +1.100.1 bench --bench c14_two_tone_hb`
//! - 16t: `cargo +1.100.1 bench --bench c14_two_tone_hb`

use std::hint::black_box;
use std::time::Instant;

use zym_circuit::{
    EkvMosValues, ElemValue, MosPolarity, NonlinearNetlist, SimdMode, TwoToneHbConfig,
    TwoToneHbPlan, TwoToneSource, TwoToneTruncation, GND,
};
use zym_core::RegionKind;

fn simd_modes() -> Vec<(&'static str, SimdMode)> {
    let mut modes = vec![("Scalar", SimdMode::Off)];
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            modes.push(("AVX2", SimdMode::Avx2));
        }
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512dq")
            && std::arch::is_x86_feature_detected!("fma")
        {
            modes.push(("AVX-512", SimdMode::Avx512));
        }
    }
    modes.push(("Auto", SimdMode::Auto));
    modes
}

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

fn build_ekv_rf_amp() -> (NonlinearNetlist, usize, usize, Vec<f64>) {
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
    let l_tank = net.param("l_tank");
    let c_tank = net.param("c_tank");
    let w_fet = net.param("w_fet");
    let c_j0 = net.param("c_j0");

    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc(vbias_n, GND, ElemValue::Sym(v_bias));
    let rf_src = net.add_vsrc(rf_in, vbias_n, 0.0);
    net.add_resistor(rf_in, gate, 50.0);

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = ElemValue::Sym(w_fet);
    nmos.l = 0.18e-6.into();
    nmos.kp = 2.4e-4.into();
    nmos.vto = 0.42.into();
    nmos.cox = 9.0e-3.into();
    nmos.lambda = 0.06.into();
    nmos.cbd = ElemValue::Sym(c_j0);
    nmos.cbs = ElemValue::Sym(c_j0);
    net.add_ekv_mos_values(drain, gate, GND, GND, &nmos)
        .expect("ekv nmos");

    net.add_inductor(vdd, drain, ElemValue::Sym(l_tank));
    net.add_capacitor(drain, GND, ElemValue::Sym(c_tank));
    net.add_capacitor(drain, out, 100.0e-12);
    net.add_resistor(out, GND, ElemValue::Sym(r_load));

    let out_unk = net.net().node_unknown(out).unwrap();
    let base = vec![
        0.72,     // v_bias
        0.04,     // v_rf1
        0.04,     // v_rf2
        50.0,     // r_load
        2.2e-9,   // l_tank
        1.9e-12,  // c_tank
        80.0e-6,  // w_fet
        30.0e-15, // c_j0
    ];
    (net, rf_src, out_unk, base)
}

fn build_mixer() -> (NonlinearNetlist, usize, usize, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let lo_in = net.node("lo_in");
    let rf_in = net.node("rf_in");
    let mix = net.node("mix");
    let out = net.node("out");

    let v_lo = net.param("v_lo");
    let v_rf = net.param("v_rf");
    let r_lo = net.param("r_lo");
    let r_if = net.param("r_if");
    let c_if = net.param("c_if");

    let lo_src = net.add_vsrc(lo_in, GND, 0.30);
    let rf_src = net.add_vsrc(rf_in, GND, 0.0);
    net.add_resistor(lo_in, mix, ElemValue::Sym(r_lo));
    net.add_resistor(rf_in, mix, 200.0);
    let _ = (v_lo, v_rf);

    let is_c = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    let vt_c = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    net.add_diode_with_cap(mix, out, is_c, vt_c, 0.3e-12, 0.7, 0.5, 0.5, 40.0e-12)
        .expect("mixer diode");
    net.add_resistor(out, GND, ElemValue::Sym(r_if));
    net.add_capacitor(out, GND, ElemValue::Sym(c_if));

    let out_unk = net.net().node_unknown(out).unwrap();
    let base = vec![0.32, 0.02, 50.0, 400.0, 20.0e-12];
    (net, lo_src, rf_src, out_unk, base)
}

fn bench_ekv_rf_amp(mode_name: &str, mode: SimdMode) {
    let (net, rf_src, out_unk, base) = build_ekv_rf_amp();
    let syms = net.param_symbols().to_vec();
    let cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(syms[1])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[2])),
        ])
        .with_simd(mode);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("ekv amp compile");
    let n_hb = plan.total_unknowns();
    let n_p = plan.param_names().len();
    assert_eq!(plan.spectrum_len(), 61);

    // Warm-up 1 corner + VJP
    let mut spec = vec![0.0; n_hb];
    let mut cot = vec![0.0; n_hb];
    let mut grads = vec![0.0; n_p];
    plan.solve_single_into(&base, &mut spec).unwrap();
    plan.oip3_cotangent_into(&spec, out_unk, &mut cot).unwrap();
    plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot, &mut grads)
        .unwrap();

    // 1-corner forward timing
    let mut fwd_samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        let info = plan.solve_single_into(&base, &mut spec).unwrap();
        black_box(info.converged);
        fwd_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let fwd_ms = median_ms(fwd_samples);

    // 1-corner forward + VJP timing
    let mut fwd_vjp_samples = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        let info = plan.solve_single_into(&base, &mut spec).unwrap();
        plan.oip3_cotangent_into(&spec, out_unk, &mut cot).unwrap();
        plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot, &mut grads)
            .unwrap();
        black_box((info.converged, grads[0]));
        fwd_vjp_samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let fwd_vjp_ms = median_ms(fwd_vjp_samples);
    let vjp_only_ms = (fwd_vjp_ms - fwd_ms).max(0.0);
    let fd5_ms = (4 * n_p) as f64 * fwd_ms;
    let fd5_speedup = fd5_ms / fwd_vjp_ms;

    // 64-pt ordered P_in compression sweep (5 mV -> ~550 mV)
    let n_pts = 64usize;
    let mut corners = Vec::with_capacity(n_pts * n_p);
    for i in 0..n_pts {
        let amp = 0.010 * (1.076f64).powi(i as i32);
        let mut row = base.clone();
        row[1] = amp;
        row[2] = amp;
        corners.extend_from_slice(&row);
    }
    let mut sweep_out = vec![0.0; n_pts * n_hb];
    let mut batch_out = vec![0.0; n_pts * n_hb];
    // Warm-up
    let res_sw = plan
        .solve_sweep_into(&corners, n_pts, &mut sweep_out)
        .unwrap();
    let res_bt = plan
        .solve_batch_into(&corners, n_pts, &mut batch_out)
        .unwrap();
    assert_eq!(res_sw.converged, n_pts);
    assert_eq!(res_bt.converged, n_pts);

    let mut sw_samples = Vec::with_capacity(5);
    let mut bt_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let r = plan
            .solve_sweep_into(&corners, n_pts, &mut sweep_out)
            .unwrap();
        black_box(r.converged);
        sw_samples.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let r2 = plan
            .solve_batch_into(&corners, n_pts, &mut batch_out)
            .unwrap();
        black_box(r2.converged);
        bt_samples.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let sweep_ms = median_ms(sw_samples);
    let batch_ms = median_ms(bt_samples);

    println!(
        "[C14.1 EKV LNA Diamond H=5 K=61 | {mode_name:<7}] 1c fwd={fwd_ms:.3} ms, fwd+VJP={fwd_vjp_ms:.3} ms (VJP={vjp_only_ms:.3} ms, {fd5_speedup:.1}x vs 5-pt FD) | 64-pt sweep={sweep_ms:.2} ms vs batch={batch_ms:.2} ms ({:.2}x)",
        batch_ms / sweep_ms.max(1e-6)
    );
}

fn bench_mixer(mode_name: &str, mode: SimdMode) {
    let (net, lo_src, rf_src, out_unk, base) = build_mixer();
    let syms = net.param_symbols().to_vec();
    let cfg = TwoToneHbConfig::new(1.0e9, 10.0e6, TwoToneTruncation::Box { h1: 7, h2: 3 })
        .with_tone_sources(vec![
            TwoToneSource::cos(lo_src, 1, 0, ElemValue::Sym(syms[0])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[1])),
        ])
        .with_simd(mode);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("mixer compile");
    let n_hb = plan.total_unknowns();
    let n_p = plan.param_names().len();
    assert_eq!(plan.spectrum_len(), 105);

    let mut spec = vec![0.0; n_hb];
    let mut cot = vec![0.0; n_hb];
    let slot_11 = plan.tone_slot(1, 1).unwrap();
    let mut grads = vec![0.0; n_p];
    // Warm-up
    plan.solve_single_into(&base, &mut spec).unwrap();
    cot[out_unk * plan.spectrum_len() + slot_11.cos_idx] = 1.0;
    plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot, &mut grads)
        .unwrap();

    let mut fwd_1c = Vec::with_capacity(9);
    let mut vjp_1c = Vec::with_capacity(9);
    for _ in 0..9 {
        let t0 = Instant::now();
        let r = plan.solve_single_into(&base, &mut spec).unwrap();
        black_box(r.converged);
        fwd_1c.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let r2 = plan.solve_single_into(&base, &mut spec).unwrap();
        let b_idx = out_unk * plan.spectrum_len();
        cot.fill(0.0);
        cot[b_idx + slot_11.cos_idx] = 2.0 * spec[b_idx + slot_11.cos_idx];
        cot[b_idx + slot_11.sin_idx.unwrap()] = 2.0 * spec[b_idx + slot_11.sin_idx.unwrap()];
        plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot, &mut grads)
            .unwrap();
        black_box((r2.converged, grads[0]));
        vjp_1c.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let fwd_1c_ms = median_ms(fwd_1c);
    let vjp_1c_ms = median_ms(vjp_1c);

    // 64 corners batch vs batch VJP
    let n_c = 64usize;
    let mut corners = Vec::with_capacity(n_c * n_p);
    for i in 0..n_c {
        let frac = i as f64 / (n_c - 1) as f64;
        let mut row = base.clone();
        row[0] = 0.25 + 0.14 * frac;
        row[1] = 0.01 + 0.03 * frac;
        corners.extend_from_slice(&row);
    }
    let k = plan.spectrum_len();
    let mut batch_out = vec![0.0; n_c * n_hb];
    let mut d_loss = vec![0.0; n_c * k];
    for c in 0..n_c {
        d_loss[c * k + slot_11.cos_idx] = 1.0;
    }
    let mut out_probes = vec![0.0; n_c * k];
    let mut batch_grads = vec![0.0; n_c * n_p];
    // Warm-up
    assert_eq!(
        plan.solve_batch_into(&corners, n_c, &mut batch_out)
            .unwrap()
            .converged,
        n_c
    );
    assert_eq!(
        plan.solve_batch_vjp_into(
            &corners,
            &[out_unk],
            &d_loss,
            &mut out_probes,
            &mut batch_grads
        )
        .unwrap()
        .converged,
        n_c
    );

    let mut bt_samples = Vec::with_capacity(5);
    let mut bt_vjp_samples = Vec::with_capacity(5);
    for _ in 0..5 {
        let t0 = Instant::now();
        let r = plan
            .solve_batch_into(&corners, n_c, &mut batch_out)
            .unwrap();
        black_box(r.converged);
        bt_samples.push(t0.elapsed().as_secs_f64() * 1e3);

        let t1 = Instant::now();
        let r2 = plan
            .solve_batch_vjp_into(
                &corners,
                &[out_unk],
                &d_loss,
                &mut out_probes,
                &mut batch_grads,
            )
            .unwrap();
        black_box((r2.converged, batch_grads[0]));
        bt_vjp_samples.push(t1.elapsed().as_secs_f64() * 1e3);
    }
    let bt_ms = median_ms(bt_samples);
    let bt_vjp_ms = median_ms(bt_vjp_samples);

    println!(
        "[C14.2 Mixer Box(7,3) K=105 | {mode_name:<7}] 1c fwd={fwd_1c_ms:.3} ms, fwd+VJP={vjp_1c_ms:.3} ms ({:.2}x overhead) | 64c batch={bt_ms:.2} ms, batch+VJP={bt_vjp_ms:.2} ms ({:.2}x)",
        vjp_1c_ms / fwd_1c_ms,
        bt_vjp_ms / bt_ms,
    );
}

fn bench_60_fet_compile() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    net.add_vsrc(vdd, GND, 1.8);
    let rf_src = net.add_vsrc(vin, GND, 0.9);
    for stage in 0..30 {
        let prev = if stage == 0 {
            vin
        } else {
            net.node(&format!("n_{}", stage - 1))
        };
        let out = net.node(&format!("n_{stage}"));
        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = (4.0e-6 + 0.1e-6 * (stage % 3) as f64).into();
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = (0.45 + 0.02 * (stage % 2) as f64).into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 2.0e-15.into();
        nmos.cbs = 2.0e-15.into();

        let mut pmos = nmos.clone();
        pmos.polarity = MosPolarity::Pmos;
        pmos.w = (8.0e-6 + 0.2e-6 * (stage % 3) as f64).into();
        pmos.kp = 1.2e-4.into();

        net.add_ekv_mos_values(out, prev, GND, GND, &nmos).unwrap();
        net.add_ekv_mos_values(out, prev, vdd, vdd, &pmos).unwrap();
        net.add_capacitor(out, GND, 10.0e-15);
    }

    let cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 3 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, ElemValue::numeric(0.05)),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::numeric(0.05)),
        ]);

    let mut samples = Vec::with_capacity(5);
    let mut ops = (0usize, 0usize, 0usize);
    let mut unk = 0usize;
    let mut k = 0usize;
    for _ in 0..5 {
        let t0 = Instant::now();
        let plan = TwoToneHbPlan::compile(&net, &cfg).expect("60-fet compile");
        ops = plan.jit_op_counts();
        unk = plan.unknowns();
        k = plan.spectrum_len();
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let ms = median_ms(samples);
    println!(
        "[C14.3 60-FET 6-flavor EKV compile (Diamond H=3, unk={unk}, K={k}, cur_ssa={}, chg_ssa={}, src_ssa={})]: {ms:.2} ms",
        ops.0, ops.1, ops.2
    );
}

fn main() {
    let threads = zym_core::configured_num_threads();
    println!("=== Batch C14 Two-Tone HB Benchmarks (threads={threads}) ===");
    for (name, mode) in simd_modes() {
        bench_ekv_rf_amp(name, mode);
    }
    for (name, mode) in simd_modes() {
        bench_mixer(name, mode);
    }
    bench_60_fet_compile();
}
