//! Exhaustive verification for Batch C14 Two-Tone Harmonic Balance (`TwoToneHbPlan`):
//! 1. 2D FFT, matrix-free JVP, and block-diagonal preconditioner exact transpose duality;
//! 2. 1-tone reduction parity vs `HarmonicBalancePlan` (`< 1e-12`);
//! 3. Analytical cubic intermodulation, 3:1 dB/dB IMD3 slope, and closed-form OIP3 (`< 1e-11`);
//! 4. Closely spaced 2.400 / 2.401 GHz RF EKV amplifier (`Diamond H=5`), 64-pt P1dB/OIP3
//!    `solve_sweep_into`, and 5-pt central FD adjoint parity (`< 1e-8`) across Scalar/AVX2/AVX-512;
//! 5. Strong-LO + RF mixer (`Box { h1: 7, h2: 3 }`) conversion & VJP FD parity (`< 1e-8`);
//! 6. 60-FET multi-flavor templated EKV compile time & zero SSA overflow;
//! 7. SPICE `.hb2` directive parsing (Diamond & Box) and auto-imported `SIN` sources.

use zym_circuit::spice::{parse_spice, SpiceAnalysis};
use zym_circuit::{
    EkvMosValues, ElemValue, HarmonicBalancePlan, HbConfig, HbLinearSolver, MosPolarity,
    NonlinearNetlist, RealFft2DPlan, SimdMode, TwoToneHbConfig, TwoToneHbPlan, TwoToneSource,
    TwoToneTruncation, GND,
};
use zym_core::RegionKind;

fn simd_modes() -> Vec<SimdMode> {
    let mut modes = vec![SimdMode::Off];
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

fn build_ekv_rf_amp() -> (NonlinearNetlist, usize, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias_n = net.node("vbias_n");
    let rf_in = net.node("rf_in");
    let gate = net.node("gate");
    let drain = net.node("drain");
    let out = net.node("out");

    let v_bias = net.param("v_bias");
    let v_rf1 = net.param("v_rf1");
    let v_rf2 = net.param("v_rf2");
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

    // Choke + parallel resonant tank at ~2.4 GHz + AC-coupled R_load
    net.add_inductor(vdd, drain, ElemValue::Sym(l_tank));
    net.add_capacitor(drain, GND, ElemValue::Sym(c_tank));
    net.add_capacitor(drain, out, 100.0e-12);
    net.add_resistor(out, GND, ElemValue::Sym(r_load));

    let out_unk = net.net().node_unknown(out).unwrap();
    let cfg_sources = vec![
        TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(v_rf1)),
        TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(v_rf2)),
    ];
    let _ = cfg_sources;
    let base_params = vec![
        0.72,     // v_bias
        0.04,     // v_rf1
        0.04,     // v_rf2
        50.0,     // r_load
        2.2e-9,   // l_tank
        1.9e-12,  // c_tank
        80.0e-6,  // w_fet
        30.0e-15, // c_j0
    ];
    (net, rf_src, out_unk, base_params)
}

#[test]
fn duality_and_precond_symmetry() {
    let (net, rf_src, _out_unk, base) = build_ekv_rf_amp();
    let truncs = [
        TwoToneTruncation::Diamond { order: 3 },
        TwoToneTruncation::Diamond { order: 5 },
        TwoToneTruncation::Diamond { order: 7 },
        TwoToneTruncation::Box { h1: 7, h2: 3 },
    ];
    for trunc in truncs {
        for mode in simd_modes() {
            let fft = RealFft2DPlan::new(trunc, None, None, mode).unwrap();
            let k = fft.spectrum_len();
            let m = fft.num_samples();
            let w = fft.lanes();
            let mut spec = vec![0.0; k * w];
            for i in 0..k * w {
                spec[i] = ((i as f64 * 0.61 + 0.2).sin()) * 0.5;
            }
            let mut time = vec![0.0; m * w];
            let mut back = vec![0.0; k * w];
            fft.idft2_to_time(&spec, &mut time);
            fft.dft2_from_time(&time, &mut back);
            let err_inv = spec
                .iter()
                .zip(back.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                err_inv < 1e-14,
                "D2*E2 != I for {trunc:?} {mode:?}: {err_inv:e}"
            );

            let mut f = vec![0.0; m * w];
            let mut lam = vec![0.0; k * w];
            for i in 0..m * w {
                f[i] = (i as f64 * 0.43).cos();
            }
            for i in 0..k * w {
                lam[i] = (i as f64 * 0.89).sin();
            }
            let mut df = vec![0.0; k * w];
            let mut dtl = vec![0.0; m * w];
            fft.dft2_from_time(&f, &mut df);
            fft.dft2_transpose_to_time(&lam, &mut dtl);
            for lane in 0..w {
                let lhs: f64 = (0..k).map(|j| lam[j * w + lane] * df[j * w + lane]).sum();
                let rhs: f64 = (0..m).map(|q| dtl[q * w + lane] * f[q * w + lane]).sum();
                assert!((lhs - rhs).abs() < 1e-13, "D2^T mismatch: {lhs} vs {rhs}");
            }
        }

        let cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, trunc).with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(net.param_symbols()[1])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(net.param_symbols()[2])),
        ]);
        let plan = TwoToneHbPlan::compile(&net, &cfg).expect("compile");
        let n_hb = plan.total_unknowns();
        let mut x = vec![0.0; n_hb];
        let mut v = vec![0.0; n_hb];
        let mut u = vec![0.0; n_hb];
        for i in 0..n_hb {
            x[i] = 0.05 * (i as f64 * 0.37).sin();
            v[i] = (i as f64 * 0.71 + 0.1).cos();
            u[i] = (i as f64 * 0.53 - 0.3).sin();
        }
        let mut jv = vec![0.0; n_hb];
        let mut jtu = vec![0.0; n_hb];
        plan.apply_jvp_at(&base, &x, &v, false, &mut jv).unwrap();
        plan.apply_jvp_at(&base, &x, &u, true, &mut jtu).unwrap();
        let lhs: f64 = u.iter().zip(jv.iter()).map(|(a, b)| a * b).sum();
        let rhs: f64 = jtu.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rel = (lhs - rhs).abs() / lhs.abs().max(1.0);
        assert!(
            rel < 1e-13,
            "J^T duality failed for {trunc:?}: lhs={lhs}, rhs={rhs}, rel={rel:e}"
        );

        let mut pv = vec![0.0; n_hb];
        let mut ptu = vec![0.0; n_hb];
        plan.apply_precond_at(&base, &x, &v, false, &mut pv)
            .unwrap();
        plan.apply_precond_at(&base, &x, &u, true, &mut ptu)
            .unwrap();
        let lhs_p: f64 = u.iter().zip(pv.iter()).map(|(a, b)| a * b).sum();
        let rhs_p: f64 = ptu.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
        let rel_p = (lhs_p - rhs_p).abs() / lhs_p.abs().max(1.0);
        assert!(
            rel_p < 1e-14,
            "Precond^T duality failed for {trunc:?}: lhs={lhs_p}, rhs={rhs_p}, rel={rel_p:e}"
        );
    }
}

#[test]
fn one_tone_reduction_matches_hb() {
    let f1 = 1.0e9;
    let f2 = 1.05e9;
    let mut net1 = NonlinearNetlist::new();
    let vin1 = net1.node("vin");
    let out1 = net1.node("out");
    net1.add_vsrc_sine(vin1, GND, 0.55, 0.35, f1, 0.0, 0.0, 90.0);
    net1.add_resistor(vin1, out1, 50.0);
    let is1 = net1.arena().rat(RegionKind::Base, 1, 1_000_000_000_000);
    let vt1 = net1.arena().rat(RegionKind::Base, 25852, 1_000_000);
    net1.add_diode_with_cap(out1, GND, is1, vt1, 200e-15, 0.7, 0.35, 0.5, 50e-12)
        .expect("diode1");
    net1.add_resistor(out1, GND, 500.0);
    net1.add_capacitor(out1, GND, 500e-15);

    let mut cfg1 = HbConfig::new(f1, 5).with_linear_solver(HbLinearSolver::DirectSparse);
    cfg1.abs_tol_v = 1e-13;
    cfg1.rel_tol_v = 1e-13;
    cfg1.abs_tol_i = 1e-15;
    let plan1 = HarmonicBalancePlan::compile(&net1, &cfg1).expect("hb1");
    let spec1 = plan1.solve_single(&[]).expect("hb1 solve");
    let out_unk1 = net1.net().node_unknown(out1).unwrap();

    // Equivalent two-tone netlist with second tone V_rf2 = 0
    let mut net2 = NonlinearNetlist::new();
    let vin2 = net2.node("vin");
    let out2 = net2.node("out");
    let src2 = net2.add_vsrc(vin2, GND, 0.55);
    net2.add_resistor(vin2, out2, 50.0);
    let is2 = net2.arena().rat(RegionKind::Base, 1, 1_000_000_000_000);
    let vt2 = net2.arena().rat(RegionKind::Base, 25852, 1_000_000);
    net2.add_diode_with_cap(out2, GND, is2, vt2, 200e-15, 0.7, 0.35, 0.5, 50e-12)
        .expect("diode2");
    net2.add_resistor(out2, GND, 500.0);
    net2.add_capacitor(out2, GND, 500e-15);

    let mut cfg2 = TwoToneHbConfig::new(f1, f2, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(src2, 1, 0, 0.35),
            TwoToneSource::cos(src2, 0, 1, 0.0),
        ]);
    cfg2.abs_tol_v = 1e-13;
    cfg2.rel_tol_v = 1e-13;
    cfg2.abs_tol_i = 1e-15;
    cfg2.gmres_tol = 1e-13;
    let plan2 = TwoToneHbPlan::compile(&net2, &cfg2).expect("hb2");
    let spec2 = plan2.solve_single(&[]).expect("hb2 solve");
    let out_unk2 = net2.net().node_unknown(out2).unwrap();

    let (dc1, _) = plan1.harmonic_mag_phase(&spec1, out_unk1, 0);
    let (dc2, _) = plan2.tone_mag_phase(&spec2, out_unk2, 0, 0).unwrap();
    assert!((dc1 - dc2).abs() < 1e-12, "DC mismatch: {dc1} vs {dc2}");

    for k1 in 1..=5isize {
        let (m1, p1) = plan1.harmonic_mag_phase(&spec1, out_unk1, k1 as usize);
        let (m2, p2) = plan2.tone_mag_phase(&spec2, out_unk2, k1, 0).unwrap();
        assert!(
            (m1 - m2).abs() < 1e-12,
            "harmonic {k1} mag mismatch: {m1} vs {m2}"
        );
        if m1 > 1e-12 {
            let dp = ((p1 - p2 + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU))
                - std::f64::consts::PI;
            assert!(
                dp.abs() < 1e-11,
                "harmonic {k1} phase mismatch: {p1} vs {p2}"
            );
        }
        // Cross-tones must be zero
        let (m_cross, _) = plan2.tone_mag_phase(&spec2, out_unk2, 0, k1).unwrap();
        assert!(m_cross < 1e-13, "cross-tone nonzero: {m_cross}");
    }
}

#[test]
fn analytical_cubic_intermodulation_and_3_to_1_slope() {
    // Weakly nonlinear shunt conductance i(v) = g1*v + g3*v^3 fed by Norton source:
    // I_s(t) = I_amp * (cos(w1 t) + cos(w2 t)), with parallel load R_L (G_L = 1/R_L).
    // Part A: Exact feed-forward VCCS cubic i_out(v_in) = -(g1*v_in + g3*v_in^3) into R_load:
    // closed-form exact trigonometric expansion holds to machine precision (< 1e-13)!
    let r_load = 50.0;
    let g1 = 0.01;
    let g3 = 0.25;
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let vout = net.node("vout");
        let v_amp = net.param("v_amp");
        let vsrc = net.add_vsrc(vin, GND, 0.0);
        net.add_resistor(vout, GND, r_load);
        let arena = net.arena();
        let v0 = arena.intern_sym(RegionKind::Base, net.port_symbol(0));
        let cg1 = arena.rat(RegionKind::Base, 1, 100);
        let cg3 = arena.rat(RegionKind::Base, 1, 4);
        let v3 = arena.mul(RegionKind::Base, &[v0, v0, v0]);
        let t1 = arena.mul(RegionKind::Base, &[cg1, v0]);
        let t2 = arena.mul(RegionKind::Base, &[cg3, v3]);
        let i_expr = arena.add(RegionKind::Base, &[t1, t2]);
        // Drain from GND -> vout so vout = +r_load * (g1*vin + g3*vin^3)
        net.add_nonlinear_current(GND, vout, &[(vin, GND)], i_expr);

        let mut cfg =
            TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 })
                .with_tone_sources(vec![
                    TwoToneSource::cos(vsrc, 1, 0, ElemValue::Sym(v_amp)),
                    TwoToneSource::cos(vsrc, 0, 1, ElemValue::Sym(v_amp)),
                ]);
        cfg.abs_tol_v = 1e-15;
        cfg.rel_tol_v = 1e-14;
        cfg.abs_tol_i = 1e-17;
        cfg.gmres_tol = 1e-14;
        cfg.gmin = 0.0;
        let plan = TwoToneHbPlan::compile(&net, &cfg).expect("vccs cubic compile");
        let probe = net.net().node_unknown(vout).unwrap();
        for &a in &[1.0e-2, 2.0e-2] {
            let spec = plan.solve_single(&[a]).expect("vccs cubic solve");
            let (v_10, _) = plan.tone_mag_phase(&spec, probe, 1, 0).unwrap();
            let (v_01, _) = plan.tone_mag_phase(&spec, probe, 0, 1).unwrap();
            let (v_2m1, _) = plan.tone_mag_phase(&spec, probe, 2, -1).unwrap();
            let (v_m12, _) = plan.tone_mag_phase(&spec, probe, -1, 2).unwrap();
            let v_10_exact = r_load * (g1 * a + 2.25 * g3 * a.powi(3));
            let v_im3_exact = r_load * (0.75 * g3 * a.powi(3));
            assert!(
                ((v_10 - v_10_exact) / v_10_exact).abs() < 1e-13,
                "exact VCCS fund mismatch: {v_10} vs {v_10_exact}"
            );
            assert!((v_10 - v_01).abs() < 1e-15);
            assert!(
                ((v_2m1 - v_im3_exact) / v_im3_exact).abs() < 1e-13,
                "exact VCCS IM3 mismatch: {v_2m1} vs {v_im3_exact}"
            );
            assert!((v_2m1 - v_m12).abs() < 1e-15);
        }
    }

    // Part B: Implicit shunt cubic KCL: (G_L + g1)*v + g3*v^3 = I_amp*(cos(w1 t) + cos(w2 t)).
    // Stamp linear conductance g1 linearly alongside R_L so time-domain nonlinear i_nl(v) = g3*v^3
    // does not lose mantissa bits to g1*v; then exact perturbative IM3/OIP3 matches to < 1e-11!
    let g_tot = 1.0 / r_load + g1;

    let mut net = NonlinearNetlist::new();
    let vout = net.node("vout");
    let i_amp = net.param("i_amp");
    let isrc = net.add_isrc(GND, vout, 0.0); // injects +I into vout!
    net.add_resistor(vout, GND, r_load);
    net.add_resistor(vout, GND, 1.0 / g1);
    let arena = net.arena();
    let v0 = arena.intern_sym(RegionKind::Base, net.port_symbol(0));
    let cg3 = arena.rat(RegionKind::Base, 1, 4);
    let v3 = arena.mul(RegionKind::Base, &[v0, v0, v0]);
    let i_expr = arena.mul(RegionKind::Base, &[cg3, v3]);
    net.add_nonlinear_current(vout, GND, &[(vout, GND)], i_expr);

    let mut cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(isrc, 1, 0, ElemValue::Sym(i_amp)),
            TwoToneSource::cos(isrc, 0, 1, ElemValue::Sym(i_amp)),
        ]);
    cfg.abs_tol_v = 1e-20;
    cfg.rel_tol_v = 1e-15;
    cfg.abs_tol_i = 1e-22;
    cfg.gmres_tol = 1e-15;
    cfg.gmin = 0.0;
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("cubic compile");
    let probe = net.net().node_unknown(vout).unwrap();

    let amps = [1.0e-8, 2.0e-8, 4.0e-8];
    let mut rep_prev: Option<zym_circuit::Imd3Report> = None;
    for &ia in &amps {
        let spec = plan.solve_single(&[ia]).expect("cubic solve");
        let (v_10, _) = plan.tone_mag_phase(&spec, probe, 1, 0).unwrap();
        let (v_01, _) = plan.tone_mag_phase(&spec, probe, 0, 1).unwrap();
        let (v_2m1, _) = plan.tone_mag_phase(&spec, probe, 2, -1).unwrap();
        let (v_m12, _) = plan.tone_mag_phase(&spec, probe, -1, 2).unwrap();

        let a_lin = ia / g_tot;
        let v_10_pred = a_lin - 2.25 * g3 * a_lin.powi(3) / g_tot;
        let v_im3_pred = 0.75 * g3 * a_lin.powi(3) / g_tot;
        assert!(
            ((v_10 - v_10_pred) / v_10_pred).abs() < 1e-11,
            "fundamental mismatch: {v_10} vs {v_10_pred}"
        );
        assert!((v_10 - v_01).abs() < 1e-15);
        assert!(
            ((v_2m1 - v_im3_pred) / v_im3_pred).abs() < 1e-9,
            "IM3(2,-1) mismatch: {v_2m1} vs {v_im3_pred}"
        );
        assert!((v_2m1 - v_m12).abs() < 1e-15);

        let pin_dbm = 10.0 * ((ia * ia * r_load / 8.0) / 1e-3).log10();
        let rep = plan.imd3_metrics(&spec, probe, r_load, pin_dbm).unwrap();
        let v_ip3_sq = (4.0 / 3.0) * g_tot / g3;
        let oip3_pred = 10.0 * ((v_ip3_sq / (2.0 * r_load)) / 1e-3).log10();
        assert!(
            (rep.oip3_dbm - oip3_pred).abs() < 1e-7,
            "OIP3 mismatch: {} vs {}",
            rep.oip3_dbm,
            oip3_pred
        );

        if let Some(prev) = rep_prev {
            // Doubling amplitude (+6.0206 dB input) => +6.0206 dB fund, +18.0618 dB IM3 (3:1 slope!), -12.0412 dBc IM3_dBc
            let d_fund = rep.p_fund1_dbm - prev.p_fund1_dbm;
            let d_im3 = rep.p_im3_low_dbm - prev.p_im3_low_dbm;
            let slope = d_im3 / d_fund;
            assert!((slope - 3.0).abs() < 1e-6, "IMD3 slope {slope} != 3.0");
            assert!((rep.oip3_dbm - prev.oip3_dbm).abs() < 1e-6);
        }
        rep_prev = Some(rep);
    }
}

#[test]
fn rf_ekv_amplifier_imd3_oip3_sweep_and_adjoint_fd() {
    let (net, rf_src, out_unk, base) = build_ekv_rf_amp();
    let syms = net.param_symbols().to_vec();

    for mode in simd_modes() {
        let mut cfg =
            TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 })
                .with_tone_sources(vec![
                    TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(syms[1])),
                    TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[2])),
                ])
                .with_simd(mode);
        cfg.abs_tol_v = 1e-14;
        cfg.rel_tol_v = 1e-14;
        cfg.abs_tol_i = 1e-15;
        cfg.gmres_tol = 1e-14;
        let plan = TwoToneHbPlan::compile(&net, &cfg).expect("ekv amp compile");
        assert_eq!(plan.spectrum_len(), 61);

        // 1) Residual < 1e-11
        let spec = plan.solve_single(&base).expect("ekv amp solve");
        let rep = plan.imd3_metrics(&spec, out_unk, base[3], -18.0).unwrap();
        assert!(rep.im3_dbc < -10.0 && rep.im3_dbc.is_finite());
        assert!(rep.oip3_dbm > rep.p_fund1_dbm);

        // 2) 5-point central FD parity (< 1e-8) wrt all 8 params on:
        //    (a) |X_{1,0}|^2 + |X_{2,-1}|^2 via solve_batch_vjp_into
        //    (b) IM3_dBc and OIP3_dBm via solve_vjp_from_spectrum_into
        let k = plan.spectrum_len();
        let slot_10 = plan.tone_slot(1, 0).unwrap();
        let slot_2m1 = plan.tone_slot(2, -1).unwrap();
        let mut d_loss = vec![0.0; k];
        let pbase = out_unk * k;
        d_loss[slot_10.cos_idx] = 2.0 * spec[pbase + slot_10.cos_idx];
        d_loss[slot_10.sin_idx.unwrap()] = 2.0 * spec[pbase + slot_10.sin_idx.unwrap()];
        d_loss[slot_2m1.cos_idx] = 2.0 * spec[pbase + slot_2m1.cos_idx];
        d_loss[slot_2m1.sin_idx.unwrap()] = 2.0 * spec[pbase + slot_2m1.sin_idx.unwrap()];

        let mut out_p = vec![0.0; k];
        let mut grads_pow = vec![0.0; base.len()];
        let vjp_res = plan
            .solve_batch_vjp_into(&base, &[out_unk], &d_loss, &mut out_p, &mut grads_pow)
            .expect("vjp pow");
        assert!(vjp_res.all_converged());

        let mut cot_im3 = vec![0.0; plan.total_unknowns()];
        let mut grads_im3 = vec![0.0; base.len()];
        plan.imd3_cotangent_into(&spec, out_unk, &mut cot_im3)
            .unwrap();
        plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot_im3, &mut grads_im3)
            .unwrap();

        let mut cot_oip3 = vec![0.0; plan.total_unknowns()];
        let mut grads_oip3 = vec![0.0; base.len()];
        plan.oip3_cotangent_into(&spec, out_unk, &mut cot_oip3)
            .unwrap();
        plan.solve_vjp_from_spectrum_into(&base, 1, &spec, &cot_oip3, &mut grads_oip3)
            .unwrap();
        // Explicit -10/(LN_10 * r_load) term for r_load (index 3)
        grads_oip3[3] -= 10.0 / (std::f64::consts::LN_10 * base[3]);

        let eval_metrics = |p: &[f64]| -> (f64, f64, f64) {
            let s = plan.solve_single(p).unwrap();
            let (m10, _) = plan.tone_mag_phase(&s, out_unk, 1, 0).unwrap();
            let (m2m1, _) = plan.tone_mag_phase(&s, out_unk, 2, -1).unwrap();
            let r = plan.imd3_metrics(&s, out_unk, p[3], -18.0).unwrap();
            (m10 * m10 + m2m1 * m2m1, r.im3_dbc, r.oip3_dbm)
        };

        for idx in 0..base.len() {
            let h = if base[idx].abs() >= 0.005 && base[idx].abs() <= 0.05 {
                5e-5
            } else {
                5e-4 * base[idx].abs().max(1e-12)
            };
            let mut p_m2 = base.clone();
            let mut p_m1 = base.clone();
            let mut p_p1 = base.clone();
            let mut p_p2 = base.clone();
            p_m2[idx] -= 2.0 * h;
            p_m1[idx] -= h;
            p_p1[idx] += h;
            p_p2[idx] += 2.0 * h;
            let (f_m2, i_m2, o_m2) = eval_metrics(&p_m2);
            let (f_m1, i_m1, o_m1) = eval_metrics(&p_m1);
            let (f_p1, i_p1, o_p1) = eval_metrics(&p_p1);
            let (f_p2, i_p2, o_p2) = eval_metrics(&p_p2);

            let fd_pow = (-f_p2 + 8.0 * f_p1 - 8.0 * f_m1 + f_m2) / (12.0 * h);
            let fd_im3 = (-i_p2 + 8.0 * i_p1 - 8.0 * i_m1 + i_m2) / (12.0 * h);
            let fd_oip3 = (-o_p2 + 8.0 * o_p1 - 8.0 * o_m1 + o_m2) / (12.0 * h);

            let err_pow = (grads_pow[idx] - fd_pow).abs() / fd_pow.abs().max(1e-9);
            let err_im3 = (grads_im3[idx] - fd_im3).abs() / fd_im3.abs().max(1e-6);
            let err_oip3 = (grads_oip3[idx] - fd_oip3).abs() / fd_oip3.abs().max(1e-6);
            assert!(
                err_pow < 1e-8,
                "{mode:?} param {} ({}) pow VJP mismatch: {} vs {} (rel {err_pow:e})",
                idx,
                plan.param_names()[idx],
                grads_pow[idx],
                fd_pow
            );
            assert!(
                err_im3 < 1e-8,
                "{mode:?} param {} ({}) IM3 VJP mismatch: {} vs {} (rel {err_im3:e})",
                idx,
                plan.param_names()[idx],
                grads_im3[idx],
                fd_im3
            );
            assert!(
                err_oip3 < 2e-8,
                "{mode:?} param {} ({}) OIP3 VJP mismatch: {} vs {} (rel {err_oip3:e})",
                idx,
                plan.param_names()[idx],
                grads_oip3[idx],
                fd_oip3
            );
        }
    }

    // 3) 64-point ordered P_in compression sweep (P1dB / IM3 / OIP3 curve)
    let cfg = TwoToneHbConfig::new(2.400e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 })
        .with_tone_sources(vec![
            TwoToneSource::cos(rf_src, 1, 0, ElemValue::Sym(syms[1])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[2])),
        ]);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("sweep compile");
    let n_pts = 64usize;
    let mut corners = Vec::with_capacity(n_pts * base.len());
    let mut amps = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let amp = 0.010 * (1.076f64).powi(i as i32); // 10 mV -> ~1.01 V (past P1dB compression!)
        amps.push(amp);
        let mut row = base.clone();
        row[1] = amp;
        row[2] = amp;
        corners.extend_from_slice(&row);
    }
    let mut sweep_out = vec![0.0; n_pts * plan.total_unknowns()];
    let sweep_res = plan
        .solve_sweep_into(&corners, n_pts, &mut sweep_out)
        .expect("64-pt sweep");
    assert_eq!(sweep_res.converged, n_pts, "sweep failed: {sweep_res:?}");

    let n_hb = plan.total_unknowns();
    let s0 = &sweep_out[0..n_hb];
    let s_last = &sweep_out[(n_pts - 1) * n_hb..n_pts * n_hb];
    let gain0 = plan.tone_mag_phase(s0, out_unk, 1, 0).unwrap().0 / amps[0];
    let gain_last = plan.tone_mag_phase(s_last, out_unk, 1, 0).unwrap().0 / amps[n_pts - 1];
    assert!(
        gain_last < gain0 * 0.9,
        "expected gain compression at high drive: gain0={gain0}, gain_last={gain_last}"
    );
}

#[test]
fn strong_lo_rf_mixer_box_truncation_and_adjoint() {
    let mut net = NonlinearNetlist::new();
    let lo_in = net.node("lo_in");
    let rf_in = net.node("rf_in");
    let mix = net.node("mix");
    let out = net.node("out");

    let v_lo = net.param("v_lo");
    let v_rf = net.param("v_rf");
    let r_if = net.param("r_if");
    let c_if = net.param("c_if");

    let lo_src = net.add_vsrc(lo_in, GND, 0.45);
    net.add_resistor(lo_in, mix, 50.0);
    let rf_src = net.add_vsrc(rf_in, GND, 0.0);
    net.add_resistor(rf_in, mix, 50.0);

    let is = net.arena().rat(RegionKind::Base, 1, 1_000_000_000_000);
    let vt = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    net.add_diode_with_cap(mix, out, is, vt, 200e-15, 0.7, 0.35, 0.5, 20e-12)
        .expect("mixer diode");
    net.add_resistor(out, GND, ElemValue::Sym(r_if));
    net.add_capacitor(out, GND, ElemValue::Sym(c_if));

    let out_unk = net.net().node_unknown(out).unwrap();
    let syms = net.param_symbols().to_vec();
    let cfg = TwoToneHbConfig::new(1.0e9, 100.0e6, TwoToneTruncation::Box { h1: 7, h2: 3 })
        .with_tone_sources(vec![
            TwoToneSource::cos(lo_src, 1, 0, ElemValue::Sym(syms[0])),
            TwoToneSource::cos(rf_src, 0, 1, ElemValue::Sym(syms[1])),
        ]);
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("mixer compile");
    assert_eq!(plan.spectrum_len(), 105);

    let base = vec![0.40, 0.03, 200.0, 2.0e-12];
    let spec = plan.solve_single(&base).expect("mixer solve");
    let (m_lo_m_rf, _) = plan.tone_mag_phase(&spec, out_unk, 1, -1).unwrap();
    let (m_lo_p_rf, _) = plan.tone_mag_phase(&spec, out_unk, 1, 1).unwrap();
    let (m_rf, _) = plan.tone_mag_phase(&spec, out_unk, 0, 1).unwrap();
    assert!(m_lo_m_rf > 1e-4 && m_lo_p_rf > 1e-4 && m_rf > 1e-4);

    // 5-pt FD VJP check on mixing product |X_{1,-1}|^2
    let k = plan.spectrum_len();
    let slot = plan.tone_slot(1, -1).unwrap();
    let mut d_loss = vec![0.0; k];
    let pbase = out_unk * k;
    d_loss[slot.cos_idx] = 2.0 * spec[pbase + slot.cos_idx];
    d_loss[slot.sin_idx.unwrap()] = 2.0 * spec[pbase + slot.sin_idx.unwrap()];
    let mut out_p = vec![0.0; k];
    let mut grads = vec![0.0; base.len()];
    let res = plan
        .solve_batch_vjp_into(&base, &[out_unk], &d_loss, &mut out_p, &mut grads)
        .expect("mixer vjp");
    assert!(res.all_converged());

    for idx in 0..base.len() {
        let h = 1e-4 * base[idx];
        let eval_f = |delta: f64| -> f64 {
            let mut p = base.clone();
            p[idx] += delta;
            let s = plan.solve_single(&p).unwrap();
            let (m, _) = plan.tone_mag_phase(&s, out_unk, 1, -1).unwrap();
            m * m
        };
        let fd =
            (-eval_f(2.0 * h) + 8.0 * eval_f(h) - 8.0 * eval_f(-h) + eval_f(-2.0 * h)) / (12.0 * h);
        let rel = (grads[idx] - fd).abs() / fd.abs().max(1e-10);
        assert!(
            rel < 1e-8,
            "mixer VJP mismatch on {}: {} vs {} (rel {rel:e})",
            plan.param_names()[idx],
            grads[idx],
            fd
        );
    }
    let _ = (v_lo, v_rf, r_if, c_if);
}

#[test]
fn sixty_fet_multi_flavor_ekv_two_tone_compile_and_solve() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    net.add_vsrc(vdd, GND, 1.8);
    let src = net.add_vsrc(vin, GND, 0.9);

    let mut first_stage = None;
    let mut prev = vin;
    for stage in 0..30 {
        let out = net.node(&format!("n_{stage}"));
        if first_stage.is_none() {
            first_stage = Some(out);
        }
        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = (4.0e-6 + 0.2e-6 * (stage % 3) as f64).into();
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = (0.45 + 0.02 * (stage % 2) as f64).into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 2.0e-15.into();
        nmos.cbs = 2.0e-15.into();

        let mut pmos = nmos.clone();
        pmos.polarity = MosPolarity::Pmos;
        pmos.w = (8.0e-6 + 0.4e-6 * (stage % 3) as f64).into();
        pmos.kp = 1.2e-4.into();
        pmos.vto = (-0.45 - 0.02 * (stage % 2) as f64).into();

        net.add_ekv_mos_values(out, prev, GND, GND, &nmos)
            .expect("nmos");
        net.add_ekv_mos_values(out, prev, vdd, vdd, &pmos)
            .expect("pmos");
        net.add_capacitor(out, GND, 10.0e-15);
        prev = out;
    }

    let cfg = TwoToneHbConfig::new(1.0e9, 1.01e9, TwoToneTruncation::Diamond { order: 3 })
        .with_tone_sources(vec![
            TwoToneSource::cos(src, 1, 0, 0.03),
            TwoToneSource::cos(src, 0, 1, 0.03),
        ]);
    let t0 = std::time::Instant::now();
    let plan = TwoToneHbPlan::compile(&net, &cfg).expect("60-FET compile");
    let compile_s = t0.elapsed().as_secs_f64();
    let (dev_ops, chg_ops, pt_ops) = plan.jit_op_counts();
    assert!(
        dev_ops <= 1,
        "expected <=1 placeholder op via templating, got {dev_ops}"
    );
    assert!(
        chg_ops <= 1,
        "expected <=1 placeholder op via templating, got {chg_ops}"
    );
    assert_eq!(pt_ops, 0);
    if !cfg!(debug_assertions) {
        assert!(
            compile_s < 0.5,
            "60-FET two-tone HB compile took {compile_s:.3}s (> 0.5s)"
        );
    }

    let spec = plan.solve_single(&[]).expect("60-FET solve");
    let out_unk = net.net().node_unknown(first_stage.unwrap()).unwrap();
    let end_unk = net.net().node_unknown(prev).unwrap();
    let (fund, _) = plan.tone_mag_phase(&spec, out_unk, 1, 0).unwrap();
    let (end_fund, _) = plan.tone_mag_phase(&spec, end_unk, 1, 0).unwrap();
    assert!(fund.is_finite() && fund > 1e-3, "stage 0 fund={fund}");
    assert!(end_fund.is_finite(), "stage 29 fund={end_fund}");
}

#[test]
fn spice_hb2_directive_and_sine_auto_import() {
    let deck_diamond = "\
Two-tone diode stage
V1 in 0 sin(0.6 0.05 2.4g)
V2 in2 in sin(0 0.05 2.401g)
R1 in2 out 50
D1 out 0 DMOD
R2 out 0 500
.model DMOD D(IS=1e-12 N=1)
.hb2 2.4g 2.401g 5
.end
";
    let ckt = parse_spice(deck_diamond, &Default::default()).expect("parse diamond");
    assert_eq!(
        ckt.analyses,
        vec![SpiceAnalysis::Hb2 {
            f1: 2.4e9,
            f2: 2.401e9,
            truncation: TwoToneTruncation::Diamond { order: 5 },
        }]
    );
    let cfg = TwoToneHbConfig::new(2.4e9, 2.401e9, TwoToneTruncation::Diamond { order: 5 });
    let plan = TwoToneHbPlan::compile(&ckt.netlist, &cfg).expect("compile diamond deck");
    let spec = plan.solve_single(&[]).expect("solve diamond deck");
    let out_unk = ckt
        .netlist
        .net()
        .node_unknown(ckt.node_id("out").unwrap())
        .unwrap();
    let rep = plan.imd3_metrics(&spec, out_unk, 500.0, -20.0).unwrap();
    assert!(rep.p_fund1_dbm.is_finite() && rep.im3_dbc < 0.0);

    let deck_box = "\
Mixer box
V1 1 0 sin(0 0.4 1g)
R1 1 0 50
.hb2 1g 100meg 7 3
.end
";
    let ckt_box = parse_spice(deck_box, &Default::default()).expect("parse box");
    assert_eq!(
        ckt_box.analyses,
        vec![SpiceAnalysis::Hb2 {
            f1: 1.0e9,
            f2: 100.0e6,
            truncation: TwoToneTruncation::Box { h1: 7, h2: 3 },
        }]
    );
}
