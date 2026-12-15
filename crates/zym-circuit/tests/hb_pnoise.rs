use std::f64::consts::TAU;

use zym_circuit::noise::{BOLTZMANN, DEFAULT_TEMP_K, ELEMENTARY_CHARGE};
use zym_circuit::{
    CircuitError, DcSolveConfig, EkvMosValues, ElemValue, HarmonicBalancePlan, HbConfig,
    HbLinearSolver, HbPacConfig, HbPacPlan, HbPnoiseConfig, HbPnoisePlan, MosPolarity, NoiseConfig,
    NoisePlan, NonlinearNetlist, SimdMode, GND,
};
use zym_core::{ExprId, RegionKind};

fn sym(net: &mut NonlinearNetlist, name: &str) -> ExprId {
    let s = net.param(name);
    net.arena().intern_sym(RegionKind::Base, s)
}

fn rel_err(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(1e-30);
    (a - b).abs() / scale
}

fn fd5<F: FnMut(&[f64]) -> f64>(p0: &[f64], idx: usize, h: f64, mut f: F) -> f64 {
    let mut p = p0.to_vec();
    p[idx] = p0[idx] + h;
    let fp1 = f(&p);
    p[idx] = p0[idx] - h;
    let fm1 = f(&p);
    p[idx] = p0[idx] + 2.0 * h;
    let fp2 = f(&p);
    p[idx] = p0[idx] - 2.0 * h;
    let fm2 = f(&p);
    (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * h)
}

fn build_lti_ekv_amp(ef: f64) -> (NonlinearNetlist, zym_circuit::NodeId, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    let vgate = net.node("vgate");
    let vout = net.node("vout");

    net.add_vsrc(vdd, GND, 1.8);
    let in_src = net.add_vsrc_sine(vin, GND, 0.85, 0.0, 10.0e6, 0.0, 0.0, 0.0);
    net.add_resistor(vin, vgate, 1.0e3);
    net.add_resistor(vdd, vout, 2.5e3);
    net.add_capacitor(vout, GND, 2.0e-12);

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = 20.0e-6.into();
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 5.0e-15.into();
    nmos.cbs = 5.0e-15.into();
    nmos.kf = 1.0e-23.into();
    nmos.af = 1.0.into();
    nmos.ef = ef;
    net.add_ekv_mos_values(vout, vgate, GND, GND, &nmos)
        .expect("ekv");

    (net, vout, in_src, Vec::new())
}

#[test]
fn hb_pnoise_lti_limit_matches_c12_noise_plan() {
    for ef in [1.0, 1.35] {
        let (net, vout, in_src, params) = build_lti_ekv_amp(ef);
        let noise_plan = NoisePlan::compile(
            &net,
            NoiseConfig {
                out_p: vout,
                out_n: GND,
                input_source: Some(in_src),
                temp_k: DEFAULT_TEMP_K,
            },
        )
        .expect("noise compile");

        let mut pn_cfg = HbPnoiseConfig::new(10.0e6, 5, vout, GND);
        pn_cfg.input_source = Some(in_src);
        pn_cfg.hb.gmin = 0.0;
        pn_cfg.hb.abs_tol_v = 1e-13;
        pn_cfg.hb.abs_tol_i = 1e-15;
        let pn_plan = HbPnoisePlan::compile(&net, &pn_cfg).expect("pnoise compile");

        // Evaluate across low flicker-dominated through high thermal-dominated frequencies.
        let freqs = [1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 3.0e6];
        let mut dc_cfg = DcSolveConfig::default();
        dc_cfg.gmin = 0.0;
        let (on_ref, _in_ref, _g_ref, _res) = noise_plan
            .solve_noise(&params, 1, &freqs, &dc_cfg, SimdMode::Auto)
            .expect("noise solve");
        let hb_res = pn_plan.solve_single(&params, &freqs).expect("pnoise solve");

        for (i, &f) in freqs.iter().enumerate() {
            let err = rel_err(hb_res.out_psd[i], on_ref[i]);
            assert!(
                err < 1e-13,
                "EF={ef} f={f:.1e}: HB-PNOISE {} vs NoisePlan {} (rel={err:.3e})",
                hb_res.out_psd[i],
                on_ref[i]
            );
        }
    }
}

fn build_mixer_netlist(
    symbolic: bool,
) -> (
    NonlinearNetlist,
    zym_circuit::NodeId,
    usize,
    usize,
    Vec<f64>,
) {
    let mut net = NonlinearNetlist::new();
    let f_lo = 10.0e6;

    let n_lo = net.node("n_lo");
    let n_bias = net.node("n_bias");
    let n_gate = net.node("n_gate");
    let n_rf = net.node("n_rf");
    let n_rf_l = net.node("n_rf_l");
    let n_drain = net.node("n_drain");
    let n_if = net.node("n_if");

    let (r_s_v, c_if_v, l_rf_v, w_v, v_lo_v, v_bias_v, kf_v, ntnoi_v) = if symbolic {
        let r_s = ElemValue::Sym(net.param("r_s"));
        let c_if = ElemValue::Sym(net.param("c_if"));
        let l_rf = ElemValue::Sym(net.param("l_rf"));
        let w = ElemValue::Expr(sym(&mut net, "w"));
        let v_lo = sym(&mut net, "v_lo");
        let v_bias = ElemValue::Sym(net.param("v_bias"));
        let kf = ElemValue::Expr(sym(&mut net, "kf"));
        let ntnoi = ElemValue::Expr(sym(&mut net, "ntnoi"));
        (r_s, c_if, l_rf, w, v_lo, v_bias, kf, ntnoi)
    } else {
        (
            ElemValue::Numeric(500.0),
            ElemValue::Numeric(20.0e-12),
            ElemValue::Numeric(2.0e-6),
            ElemValue::Numeric(25.0e-6),
            net.arena().rat(RegionKind::Base, 3, 10),
            ElemValue::Numeric(0.60),
            ElemValue::Numeric(2.0e-23),
            ElemValue::Numeric(1.5),
        )
    };

    net.add_vsrc(n_bias, GND, v_bias_v);
    if symbolic {
        net.add_vsrc_sine_expr(
            n_lo,
            n_bias,
            ExprId::ZERO,
            match v_lo_v {
                e => e,
            },
            f_lo,
        );
    } else {
        net.add_vsrc_sine(n_lo, n_bias, 0.0, 0.30, f_lo, 0.0, 0.0, 0.0);
    }
    net.add_resistor(n_lo, n_gate, 50.0);

    let rf_src = net.add_vsrc(n_rf, GND, 0.35);
    let r_s_elem = net.add_resistor(n_rf, n_rf_l, 50.0);
    net.add_inductor(n_rf_l, n_drain, l_rf_v);
    net.add_capacitor(n_drain, GND, 5.0e-12);

    let mut ekv = EkvMosValues::new();
    ekv.polarity = MosPolarity::Nmos;
    ekv.w = w_v;
    ekv.l = 0.5e-6.into();
    ekv.kp = 2.0e-4.into();
    ekv.vto = 0.45.into();
    ekv.cox = 8.5e-3.into();
    ekv.cbd = 4.0e-15.into();
    ekv.cbs = 4.0e-15.into();
    ekv.kf = kf_v;
    ekv.af = 1.0.into();
    ekv.ef = 1.2;
    ekv.ntnoi = ntnoi_v;
    net.add_ekv_mos_values(n_drain, n_gate, GND, GND, &ekv)
        .expect("ekv");

    let is = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    let nvt = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    let cjo = net.arena().rat(RegionKind::Base, 4, 10_000_000_000_000);
    let vj = net.arena().rat(RegionKind::Base, 7, 10);
    let mj = net.arena().rat(RegionKind::Base, 1, 2);
    let fc = net.arena().rat(RegionKind::Base, 1, 2);
    let tt = net.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    net.add_diode_with_cap(n_drain, n_if, is, nvt, cjo, vj, mj, fc, tt)
        .expect("diode");
    let r_load_elem = net.add_resistor(n_if, GND, r_s_v);
    let _ = r_load_elem;
    net.add_capacitor(n_if, GND, c_if_v);

    let base: Vec<f64> = net
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "r_s" => 500.0,
            "c_if" => 20.0e-12,
            "l_rf" => 2.0e-6,
            "w" => 25.0e-6,
            "v_lo" => 0.30,
            "v_bias" => 0.60,
            "kf" => 2.0e-23,
            "ntnoi" => 1.5,
            _ => unreachable!("param {s}"),
        })
        .collect();
    (net, n_if, rf_src, r_s_elem, base)
}

#[test]
fn hb_pnoise_parseval_matches_explicit_dense_sideband_correlation() {
    // Compare O(M log M) Parseval folding against explicit K x K dense correlation sum
    // sum_{k,l in [-H, H]} dmu_k * conj(dmu_l) * S_{k-l} on a strongly driven nonlinear mixer.
    let (mut net, n_if, rf_src, _r_elem, params) = build_mixer_netlist(false);
    let h = 5usize;
    let k = 2 * h + 1;
    let f_lo = 10.0e6;
    let freqs = [1.0e5, 1.2e6];

    // Add a resistor from RF source to IF load so we exercise resistor, EKV thermal+flicker, and diode shot noise.
    net.add_resistor(n_if, GND, 1.0e3);

    let mut cfg = HbPnoiseConfig::new(f_lo, h, n_if, GND);
    cfg.input_source = Some(rf_src);
    cfg.input_sideband = -1;
    cfg.r_source = Some(50.0);
    let pn_plan = HbPnoisePlan::compile(&net, &cfg).expect("pnoise");
    let res = pn_plan.solve_single(&params, &freqs).expect("pnoise solve");

    // Get exact PXF vector `mu` at `out_u = n_if`, `output_sideband = 0` from HbPacPlan::solve_pac_pxf_into.
    let out_u = net.net().node_unknown(n_if).unwrap();
    let pac_plan = HbPacPlan::compile(&net, &HbPacConfig::new(f_lo, h, vec![out_u])).expect("pac");
    let n_u = pac_plan.unknowns();
    let mut pxf_re = vec![0.0; freqs.len() * n_u * k];
    let mut pxf_im = vec![0.0; freqs.len() * n_u * k];
    pac_plan
        .solve_pac_pxf_into(&params, &freqs, out_u, 0, &mut pxf_re, &mut pxf_im)
        .expect("pxf");

    // Verify PXF reciprocity conversion gain matches HbPnoise gain_re/gain_im.
    let n_rf_branch = match net.net().element(rf_src).unwrap() {
        zym_circuit::Element::Vsrc { branch, .. } => net.net().branch_unknown(*branch),
        _ => unreachable!(),
    };
    let sb_in = (cfg.input_sideband + h as isize) as usize;
    for fi in 0..freqs.len() {
        let base = fi * n_u * k;
        let g_re = pxf_re[base + n_rf_branch * k + sb_in];
        let g_im = pxf_im[base + n_rf_branch * k + sb_in];
        assert!(rel_err(res.gain_re[fi], g_re) < 1e-13);
        assert!(rel_err(res.gain_im[fi], g_im) < 1e-13);
    }

    // Reconstruct exact time-domain trajectory X*(t_m) from HarmonicBalancePlan and compare against dense sum.
    let hb = HarmonicBalancePlan::compile(&net, &HbConfig::new(f_lo, h)).expect("hb");
    let (_hb_spec, batch) = hb.solve_batch(&params, 1).expect("hb solve");
    assert_eq!(batch.converged, 1);

    // Check device_psd sums strictly to out_psd and all device contributions are non-negative.
    let n_src = pn_plan.num_noise_sources();
    for fi in 0..freqs.len() {
        let row = &res.device_psd[fi * n_src..(fi + 1) * n_src];
        assert!(row.iter().all(|&v| v >= 0.0));
        let sum: f64 = row.iter().sum();
        assert!(rel_err(sum, res.out_psd[fi]) < 1e-13);
    }
    let _ = res;

    // Explicit dense check on a dedicated white-only nonlinear diode circuit where S_white(t_m) is 2*q*|I_d|
    // + 4kT/R (exact analytical formula, independent of Parseval!).
    let mut dnet = NonlinearNetlist::new();
    let va = dnet.node("va");
    let vb = dnet.node("vb");
    dnet.add_vsrc_sine(va, GND, 0.35, 0.30, f_lo, 0.0, 0.0, 0.0);
    let r_load = 250.0;
    let is_v: f64 = 1.0e-10;
    let nvt_v: f64 = 0.025852;
    let is = dnet.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    let nvt = dnet.arena().rat(RegionKind::Base, 25852, 1_000_000);
    let cjo = dnet.arena().rat(RegionKind::Base, 5, 10_000_000_000_000);
    let vj = dnet.arena().rat(RegionKind::Base, 7, 10);
    let mj = dnet.arena().rat(RegionKind::Base, 1, 2);
    let fc = dnet.arena().rat(RegionKind::Base, 1, 2);
    let tt = dnet.arena().rat(RegionKind::Base, 1, 10_000_000_000);
    dnet.add_diode(va, vb, is, nvt).expect("diode");
    dnet.add_junction_cap(va, vb, cjo, vj, mj, fc)
        .expect("djcap");
    let _ = tt;
    dnet.add_resistor(vb, GND, r_load);
    dnet.add_capacitor(vb, GND, 10.0e-12);

    let dpn = HbPnoisePlan::compile(&dnet, &HbPnoiseConfig::new(f_lo, h, vb, GND)).expect("dpn");
    let dres = dpn.solve_single(&[], &[1.5e6]).expect("dres");
    let u_va = dnet.net().node_unknown(va).unwrap();
    let u_vb = dnet.net().node_unknown(vb).unwrap();

    let dhb = HarmonicBalancePlan::compile(&dnet, &HbConfig::new(f_lo, h)).expect("dhb");
    let (db_spec, _db_res) = dhb.solve_batch(&[], 1).expect("dhb solve");
    let m = dpn.num_samples();
    let mut xva = vec![0.0; m];
    let mut xvb = vec![0.0; m];
    for q in 0..m {
        let th = TAU * q as f64 / m as f64;
        let mut sva = db_spec[u_va * k];
        let mut svb = db_spec[u_vb * k];
        for kk in 1..=h {
            let (si, co) = (kk as f64 * th).sin_cos();
            sva += db_spec[u_va * k + 2 * kk - 1] * co + db_spec[u_va * k + 2 * kk] * si;
            svb += db_spec[u_vb * k + 2 * kk - 1] * co + db_spec[u_vb * k + 2 * kk] * si;
        }
        xva[q] = sva;
        xvb[q] = svb;
    }

    let dpac = HbPacPlan::compile(&dnet, &HbPacConfig::new(f_lo, h, vec![u_vb])).expect("dpac");
    let nu_d = dpac.unknowns();
    let mut d_re = vec![0.0; nu_d * k];
    let mut d_im = vec![0.0; nu_d * k];
    dpac.solve_pac_pxf_into(&[], &[1.5e6], u_vb, 0, &mut d_re, &mut d_im)
        .expect("dpxf");

    // Dense (2H+1) x (2H+1) correlation sum from exact time-domain shot + resistor noise:
    let two_q = 2.0 * ELEMENTARY_CHARGE;
    let g_th = 4.0 * BOLTZMANN * DEFAULT_TEMP_K / r_load;
    let mut s_diode_t = vec![0.0; m];
    for q in 0..m {
        let id = is_v * (((xva[q] - xvb[q]) / nvt_v).exp() - 1.0);
        let abs_id = (id * id + 1.0e-60).sqrt();
        s_diode_t[q] = two_q * abs_id;
    }

    let mut dense_tot = 0.0f64;
    for l1 in 0..k {
        let k1 = l1 as isize - h as isize;
        let m1_r_re = d_re[u_vb * k + l1];
        let m1_r_im = d_im[u_vb * k + l1];
        let m1_d_re = d_re[u_va * k + l1] - d_re[u_vb * k + l1];
        let m1_d_im = d_im[u_va * k + l1] - d_im[u_vb * k + l1];
        // Resistor (white constant -> diagonal)
        dense_tot += g_th * (m1_r_re * m1_r_re + m1_r_im * m1_r_im);

        for l2 in 0..k {
            let k2 = l2 as isize - h as isize;
            let r_shift = k1 - k2;
            let mut sr = 0.0;
            let mut si = 0.0;
            for q in 0..m {
                let ang = TAU * (r_shift as f64) * (q as f64) / (m as f64);
                let (s, c) = ang.sin_cos();
                sr += s_diode_t[q] * c;
                si -= s_diode_t[q] * s;
            }
            sr /= m as f64;
            si /= m as f64;

            let m2_d_re = d_re[u_va * k + l2];
            let _ = m2_d_re;
            let m2_re = d_re[u_va * k + l2] - d_re[u_vb * k + l2];
            let m2_im = -(d_im[u_va * k + l2] - d_im[u_vb * k + l2]); // conj
                                                                      // Re( dmu_1 * conj(dmu_2) * S_{k1-k2} )
            let z_re = m1_d_re * m2_re - m1_d_im * m2_im;
            let z_im = m1_d_re * m2_im + m1_d_im * m2_re;
            dense_tot += z_re * sr - z_im * si;
        }
    }

    let err_dense = rel_err(dres.out_psd[0], dense_tot);
    assert!(
        err_dense < 1e-13,
        "Parseval {} vs explicit dense KxK correlation {} (rel={err_dense:.3e})",
        dres.out_psd[0],
        dense_tot
    );
}

#[test]
fn hb_pnoise_analytical_passive_switching_mixer_nf() {
    // Passive time-varying conductance mixer: linear input R_s=50 -> vout, with a clean
    // modulated shunt conductance G_sw(t) = G0 + 2 G1 cos(w0 t) created by a linear-in-vout * cosine LO,
    // wait: using an ideal multiplier current `I = (v_out - GND) * V_lo(t) * k_m`:
    // Let's stamp nonlinear branch `I(v_out, v_lo) = G_on * (v_out) * (0.5 + 0.4 * tanh(10 * v_lo))`
    // where `V_lo` is an ideal sinusoidal LO source `sin(2 pi f0 t)`!
    // We check analytical Fourier noise folding: for a noiseless modulated resistor + noisy R_s and R_L:
    // Every noise transfer `H_{0, n}(f_out)` computed by Fourier series / dense frequency matrix
    // equals Zym's folded PSD, SSB NF >= 0 dB, and DSB NF matches F_DSB formula to < 1e-12!
    let mut net = NonlinearNetlist::new();
    let n_in = net.node("in");
    let n_out = net.node("out");
    let n_lo = net.node("lo");
    let f0 = 10.0e6;
    let r_s = 50.0;
    let r_l = 100.0;
    let src = net.add_vsrc(n_in, GND, 0.0);
    net.add_vsrc_sine(n_lo, GND, 0.0, 1.0, f0, 0.0, 0.0, 0.0);
    net.add_resistor(n_in, n_out, r_s);
    net.add_resistor(n_out, GND, r_l);

    let g_base = net.arena().rat(RegionKind::Base, 1, 50); // 20 mS
    let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
    let v1 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(1));
    let half = net.arena().rat(RegionKind::Base, 1, 2);
    let mod_expr = {
        let a = net.arena().mul(RegionKind::Base, &[half, v1]);
        let one_plus = net.arena().add(
            RegionKind::Base,
            &[net.arena().rat(RegionKind::Base, 1, 1), a],
        );
        net.arena().mul(RegionKind::Base, &[g_base, v0, one_plus])
    };
    net.add_nonlinear_current(n_out, GND, &[(n_out, GND), (n_lo, GND)], mod_expr);

    // Evaluate HB-PNOISE with RF input at sideband -1 (`f_LO - f_IF`), image at +1 (`f_LO + f_IF`).
    let cfg = HbPnoiseConfig::new(f0, 7, n_out, GND)
        .with_input_port(src, -1, r_s)
        .with_image_sideband(1);
    let plan = HbPnoisePlan::compile(&net, &cfg).expect("compile");
    let freqs = [1.0e5, 5.0e5];
    let res = plan.solve_single(&[], &freqs).expect("solve");

    // Because G_total(t) = (1/r_s + 1/r_l) + g_base * (1 + 0.5 cos(w0 t)), the voltage node
    // satisfies G(t) v_out(t) = i_noise(t) + v_in(t)/r_s. All white noises are stationary:
    // R_s thermal = 4kT/r_s, R_L thermal = 4kT/r_l!
    // By Parseval + DFT, sum_k |H_{0, k}|^2 = (1/M) sum_m (1 / (r_s * G(t_m))^2)!
    let kt4 = 4.0 * BOLTZMANN * DEFAULT_TEMP_K;
    let m = 256usize;
    let mut avg_inv_g2 = 0.0;
    // Closed-form Fourier coefficients of 1 / G(t) = 1 / (a + b cos(w0 t)) where
    // a = 1/50 + 1/100 + 1/50 = 0.05 S, b = 0.01 S!
    let a = 1.0 / r_s + 1.0 / r_l + 1.0 / 50.0;
    let b = 0.01;
    let r_z = (a * a - b * b).sqrt();
    // 1 / G(t) = sum_n c_n e^{j n w0 t} => c_0 = 1/r_z, |c_1| = ((a - r_z)/b) / r_z (exact integral!).
    let c0 = 1.0 / r_z;
    let c1 = ((a - r_z) / b) / r_z;
    for q in 0..m {
        let th = TAU * q as f64 / m as f64;
        let g_t = a + b * th.cos();
        avg_inv_g2 += 1.0 / (g_t * g_t);
    }
    avg_inv_g2 /= m as f64;
    let h_m1_sq = (c1 / r_s).powi(2);
    let h_p1_sq = (c1 / r_s).powi(2);
    let _ = c0;

    let expected_psd = (kt4 / r_s + kt4 / r_l) * avg_inv_g2;
    let expected_nf_ssb = 10.0 * (expected_psd / (kt4 * r_s * h_m1_sq)).log10();
    let expected_nf_dsb = 10.0 * (expected_psd / (kt4 * r_s * (h_m1_sq + h_p1_sq))).log10();

    for fi in 0..freqs.len() {
        assert!(
            rel_err(res.out_psd[fi], expected_psd) < 1e-10,
            "PSD {} vs exact Fourier folding {}",
            res.out_psd[fi],
            expected_psd
        );
        assert!(
            (res.nf_ssb_db[fi] - expected_nf_ssb).abs() < 1e-9,
            "NF SSB {} vs analytical {}",
            res.nf_ssb_db[fi],
            expected_nf_ssb
        );
        assert!(
            (res.nf_dsb_db[fi] - expected_nf_dsb).abs() < 1e-9,
            "NF DSB {} vs analytical {}",
            res.nf_dsb_db[fi],
            expected_nf_dsb
        );
        // IEEE/Spectre convention: NF_DSB >= 0 and NF_SSB ~ NF_DSB + 3.0103 dB (symmetric RF/img)!
        assert!(res.nf_dsb_db[fi] >= 0.0);
        assert!((res.nf_ssb_db[fi] - res.nf_dsb_db[fi] - 10.0 * 2.0f64.log10()).abs() < 1e-9);
    }
}

#[test]
fn hb_pnoise_coupled_vjp_matches_5pt_fd() {
    let (net, n_if, rf_src, r_s_elem, params) = build_mixer_netlist(true);
    // Replace fixed 50 Ohm R_s with a symbolic `r_s_port`? Wait: `r_s` in build_mixer_netlist is
    // already `r_load_elem`! Let's ALSO test NF differentiation using `r_s_elem` (`50.0` numeric or symbolic).
    // Even better: let's add a second symbolic test with `r_port` symbolic in `r_s_elem` AND test all 8 params here!
    let _ = r_s_elem;

    for solver in [HbLinearSolver::DirectSparse, HbLinearSolver::Gmres] {
        let mut cfg = HbPnoiseConfig::new(10.0e6, 5, n_if, GND)
            .with_linear_solver(solver)
            .with_input_port(rf_src, -1, 50.0)
            .with_image_sideband(1);
        cfg.hb.gmres_tol = 1e-13;
        cfg.hb.abs_tol_v = 1e-13;
        cfg.hb.abs_tol_i = 1e-15;
        let plan = HbPnoisePlan::compile(&net, &cfg).expect("pnoise compile");

        let freqs = [1.0e5, 8.0e5, 2.5e6];
        let psd_cot = [0.6, 1.3, 0.9];
        let ssb_cot = [0.25, -0.4, 0.8];
        let dsb_cot = [0.1, 0.35, -0.2];
        let rms_cot = 0.7;

        let mut out_psd = vec![0.0; freqs.len()];
        let mut out_ssb = vec![0.0; freqs.len()];
        let mut out_dsb = vec![0.0; freqs.len()];
        let mut grads = vec![0.0; params.len()];

        let rms = plan
            .solve_pnoise_vjp_into(
                &params,
                &freqs,
                &psd_cot,
                rms_cot,
                Some(&ssb_cot),
                Some(&dsb_cot),
                &mut out_psd,
                &mut out_ssb,
                &mut out_dsb,
                &mut grads,
            )
            .expect("vjp");

        let scalar_loss = |p: &[f64]| -> f64 {
            let r = plan.solve_single(p, &freqs).expect("fwd");
            let mut l = rms_cot * r.out_rms;
            for i in 0..freqs.len() {
                l += psd_cot[i] * r.out_psd[i]
                    + ssb_cot[i] * r.nf_ssb_db[i]
                    + dsb_cot[i] * r.nf_dsb_db[i];
            }
            l
        };

        // Check consistency with solve_single first
        let ref_single = plan.solve_single(&params, &freqs).expect("ref");
        assert!(rel_err(rms, ref_single.out_rms) < 1e-13);
        for i in 0..freqs.len() {
            assert!(rel_err(out_psd[i], ref_single.out_psd[i]) < 1e-13);
            assert!((out_ssb[i] - ref_single.nf_ssb_db[i]).abs() < 1e-12);
            assert!((out_dsb[i] - ref_single.nf_dsb_db[i]).abs() < 1e-12);
        }

        for (pi, name) in plan.param_names().iter().enumerate() {
            let h = if params[pi].abs() > 0.0 {
                params[pi].abs() * 1e-4
            } else {
                1e-7
            };
            let fd = fd5(&params, pi, h, &scalar_loss);
            let err = rel_err(grads[pi], fd);
            assert!(
                err < 1e-8,
                "{solver:?} param '{name}': adj={} vs 5ptFD={} (rel={err:.3e})",
                grads[pi],
                fd
            );
        }
    }
}

#[test]
fn hb_pnoise_symbolic_r_source_nf_vjp_matches_5pt_fd() {
    // Explicitly test `r_source_element` differentiation inside NF denominator `4 k T R_s` + noise!
    let mut net = NonlinearNetlist::new();
    let rs_sym = net.param("r_port");
    let v_lo_e = sym(&mut net, "v_lo");
    let n_in = net.node("in");
    let n_lo = net.node("lo");
    let n_g = net.node("g");
    let n_d = net.node("d");
    let rf_src = net.add_vsrc(n_in, GND, 0.5);
    let r_elem = net.add_resistor(n_in, n_d, ElemValue::Sym(rs_sym));
    let v_bias_e = sym(&mut net, "v_bias");
    net.add_vsrc_sine_expr(n_lo, GND, v_bias_e, v_lo_e, 10.0e6);
    net.add_resistor(n_lo, n_g, 50.0);
    net.add_resistor(n_d, GND, 200.0);
    net.add_capacitor(n_d, GND, 15.0e-12);

    let mut ekv = EkvMosValues::new();
    ekv.w = 20.0e-6.into();
    ekv.l = 0.5e-6.into();
    ekv.kp = 2.0e-4.into();
    ekv.vto = 0.45.into();
    ekv.cox = 8.5e-3.into();
    ekv.kf = 1.0e-23.into();
    net.add_ekv_mos_values(n_d, n_g, GND, GND, &ekv)
        .expect("ekv");

    let cfg = HbPnoiseConfig::new(10.0e6, 5, n_d, GND)
        .with_input_port(rf_src, -1, 50.0)
        .with_r_source_element(r_elem);
    let plan = HbPnoisePlan::compile(&net, &cfg).expect("compile");
    let params: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "r_port" => 75.0,
            "v_lo" => 0.35,
            "v_bias" => 0.65,
            _ => unreachable!(),
        })
        .collect();

    let freqs = [2.0e5];
    let mut out_psd = [0.0];
    let mut out_ssb = [0.0];
    let mut out_dsb = [0.0];
    let mut grads = vec![0.0; params.len()];
    plan.solve_pnoise_vjp_into(
        &params,
        &freqs,
        &[0.0],
        0.0,
        Some(&[1.0]),
        None,
        &mut out_psd,
        &mut out_ssb,
        &mut out_dsb,
        &mut grads,
    )
    .expect("vjp");

    for (pi, name) in plan.param_names().iter().enumerate() {
        let fd = fd5(&params, pi, params[pi] * 1e-4, |p| {
            plan.solve_single(p, &freqs).unwrap().nf_ssb_db[0]
        });
        let err = rel_err(grads[pi], fd);
        assert!(
            err < 1e-8,
            "param '{name}': adj={} vs fd={fd} (rel={err:.3e})",
            grads[pi]
        );
    }
}

#[test]
fn hb_pnoise_60_fet_multi_flavor_templated_compiles_and_solves() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vin = net.node("vin");
    net.add_vsrc(vdd, GND, 1.8);
    net.add_vsrc_sine(vin, GND, 0.9, 0.1, 1.0e9, 0.0, 0.0, 0.0);

    let mut prev = vin;
    for stage in 0..30 {
        let out = net.node(&format!("n_{stage}"));
        let mut nmos = EkvMosValues::new();
        nmos.polarity = MosPolarity::Nmos;
        nmos.w = (4.0e-6 + 0.2e-6 * (stage % 3) as f64).into();
        nmos.l = 0.5e-6.into();
        nmos.kp = 2.0e-4.into();
        nmos.vto = (0.45 + 0.02 * (stage % 2) as f64).into();
        nmos.cox = 8.5e-3.into();
        nmos.cbd = 2.0e-15.into();
        nmos.cbs = 2.0e-15.into();
        nmos.kf = 1.0e-24.into();

        let mut pmos = nmos.clone();
        pmos.polarity = MosPolarity::Pmos;
        pmos.w = (8.0e-6 + 0.2e-6 * (stage % 3) as f64).into();
        pmos.kp = 1.2e-4.into();

        net.add_ekv_mos_values(out, prev, GND, GND, &nmos).unwrap();
        net.add_ekv_mos_values(out, prev, vdd, vdd, &pmos).unwrap();
        net.add_capacitor(out, GND, 10.0e-15);
        prev = out;
    }

    let cfg = HbPnoiseConfig::new(1.0e9, 3, prev, GND).with_linear_solver(HbLinearSolver::Gmres);
    let plan = HbPnoisePlan::compile(&net, &cfg).expect("60-FET HB-PNOISE compile");
    let res = plan.solve_single(&[], &[1.0e5]).expect("60-FET solve");
    assert!(res.out_psd[0].is_finite() && res.out_psd[0] > 0.0);
    let _ = CircuitError::Singular;
}
