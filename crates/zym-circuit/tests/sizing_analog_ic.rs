use std::time::Instant;

use zym_circuit::approx::{
    invert_ekv_id_for_gm_w, invert_ekv_w_for_gm_id, size_analog_ic_from_plans,
    AnalogIcSizingRequest, DesignVar, SpecTarget, VarScale,
};
use zym_circuit::{
    DcSolveConfig, EkvMosValues, ElemValue, MosPolarity, NoiseConfig, NoisePlan, NonlinearDcPlan,
    NonlinearNetlist, SimdMode, GND,
};
use zym_core::Arena;

fn parametric_ekv_card(polarity: MosPolarity, w: ElemValue, l: f64) -> EkvMosValues {
    let mut m = EkvMosValues::with_geometry(20.0e-6, l, 1.8e-4, 0.45);
    m.w = w;
    m.l = ElemValue::Numeric(l);
    m.polarity = polarity;
    m.lambda = ElemValue::Numeric(0.05);
    m.cox = ElemValue::Numeric(8.5e-3);
    m.cgso = ElemValue::Numeric(2.0e-10);
    m.cgdo = ElemValue::Numeric(2.0e-10);
    m.kf = ElemValue::Numeric(1.0e-24);
    m.af = ElemValue::Numeric(1.0);
    m
}

fn build_miller_opamp() -> (NonlinearNetlist, usize, zym_circuit::NodeId) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vbias = net.node("vbias");
    let inp = net.node("inp");
    let inn = net.node("inn");
    let tail = net.node("tail");
    let d1 = net.node("d1");
    let out1 = net.node("out1");
    let out = net.node("out");

    let w_in_sym = net.param("W_in");
    let w_2_sym = net.param("W_2");
    let c_c_sym = net.param("C_c");
    let i_bias_sym = net.param("I_bias");

    net.add_vsrc(vdd, GND, 1.8);
    let in_src = net.add_vsrc(inp, GND, 0.90);
    net.add_vsrc(inn, GND, 0.90);
    // Reference tail current pushed into diode-connected mirror `vbias` -> `GND`
    net.add_isrc(vdd, vbias, ElemValue::Sym(i_bias_sym));

    let m_bias = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Numeric(20.0e-6), 1.0e-6);
    let d_bias = net
        .add_ekv_mos_values(vbias, vbias, GND, GND, &m_bias)
        .unwrap();
    net.set_mos_name(d_bias, "mbias");

    let m_tail = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Numeric(40.0e-6), 1.0e-6);
    let d_tail = net
        .add_ekv_mos_values(tail, vbias, GND, GND, &m_tail)
        .unwrap();
    net.set_mos_name(d_tail, "mtail");

    let m_in = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Sym(w_in_sym), 0.5e-6);
    let d_in1 = net.add_ekv_mos_values(d1, inp, tail, GND, &m_in).unwrap();
    net.set_mos_name(d_in1, "m1");
    let d_in2 = net.add_ekv_mos_values(out1, inn, tail, GND, &m_in).unwrap();
    net.set_mos_name(d_in2, "m2");

    let m_load = parametric_ekv_card(MosPolarity::Pmos, ElemValue::Numeric(25.0e-6), 0.5e-6);
    let d_l1 = net.add_ekv_mos_values(d1, d1, vdd, vdd, &m_load).unwrap();
    net.set_mos_name(d_l1, "m3");
    let d_l2 = net.add_ekv_mos_values(out1, d1, vdd, vdd, &m_load).unwrap();
    net.set_mos_name(d_l2, "m4");

    let m_s2 = parametric_ekv_card(MosPolarity::Pmos, ElemValue::Sym(w_2_sym), 0.5e-6);
    let d_s2 = net.add_ekv_mos_values(out, out1, vdd, vdd, &m_s2).unwrap();
    net.set_mos_name(d_s2, "m6");

    // Match systematic offset: (W/L)_7 / (W/L)_bias == (W/L)_6 / (W/L)_4 => W_7 = 0.8 * W_2
    let w2_id = net.arena().intern_sym(zym_core::RegionKind::Base, w_2_sym);
    let r_match = net.arena().rat(zym_core::RegionKind::Base, 4, 5);
    let w7_expr = net
        .arena()
        .mul(zym_core::RegionKind::Base, &[r_match, w2_id]);
    let m_s2_load = parametric_ekv_card(MosPolarity::Nmos, ElemValue::Expr(w7_expr), 1.0e-6);
    let d_s2l = net
        .add_ekv_mos_values(out, vbias, GND, GND, &m_s2_load)
        .unwrap();
    net.set_mos_name(d_s2l, "m7");

    net.add_capacitor(out1, out, ElemValue::Sym(c_c_sym));
    net.add_capacitor(out, GND, 4.0e-12);

    (net, in_src, out)
}

fn median_ms_of_15(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut t = [0.0f64; 15];
    for s in &mut t {
        let t0 = Instant::now();
        f();
        *s = t0.elapsed().as_secs_f64() * 1e3;
    }
    t.sort_by(|a, b| a.total_cmp(b));
    t[7]
}

#[test]
fn ekv_gm_id_inverse_mappers_roundtrip_all_regions() {
    let kp = 1.8e-4_f64;
    let n_eff = 1.3_f64;
    let ut = 0.02585_f64;
    let l_val = 0.5e-6_f64;

    // Exact forward EKV saturation model: gm = (I_spec / (n * U_T)) * sqrt(IC) * (1 - exp(-sqrt(IC)))
    let forward_gm = |w: f64, id: f64| -> (f64, f64) {
        let ispec = 2.0 * n_eff * kp * (w / l_val) * ut * ut;
        let ic = id / ispec;
        let s = ic.sqrt();
        let gm = (id / (n_eff * ut)) * ((-s).exp_m1().abs() / s);
        (gm, ic)
    };

    // Cover weak (IC ~ 0.05), moderate (IC ~ 1.0), and strong (IC ~ 20.0) inversion
    for (w_ref, id_ref, label) in [
        (200.0e-6, 4.5e-6, "weak"),
        (40.0e-6, 18.0e-6, "moderate"),
        (10.0e-6, 90.0e-6, "strong"),
    ] {
        let (gm_target, ic_ref) = forward_gm(w_ref, id_ref);
        let w_inv = invert_ekv_w_for_gm_id(kp, n_eff, ut, gm_target, id_ref, l_val)
            .unwrap_or_else(|| panic!("invert_ekv_w_for_gm_id failed in {label} (IC={ic_ref})"));
        let rel_w = (w_inv - w_ref).abs() / w_ref;
        assert!(
            rel_w < 1e-6,
            "{label} (IC={ic_ref:.3}): W mismatch {w_inv:.6e} vs {w_ref:.6e} (rel={rel_w:.3e})"
        );

        let id_inv = invert_ekv_id_for_gm_w(kp, n_eff, ut, gm_target, w_ref, l_val)
            .unwrap_or_else(|| panic!("invert_ekv_id_for_gm_w failed in {label} (IC={ic_ref})"));
        let rel_id = (id_inv - id_ref).abs() / id_ref;
        assert!(
            rel_id < 1e-6,
            "{label} (IC={ic_ref:.3}): Id mismatch {id_inv:.6e} vs {id_ref:.6e} (rel={rel_id:.3e})"
        );
    }
}

#[test]
fn miller_opamp_gradient_accuracy_and_warm_vs_cold_sizing() {
    let (net, in_src, out) = build_miller_opamp();
    let dc_plan = NonlinearDcPlan::compile(&net).unwrap();
    let ac_adj = dc_plan
        .compile_dc_ac_adjoint_plan_with_excitation(&net, &[out], Some(in_src))
        .unwrap();
    let mut ncfg = NoiseConfig::new(out, GND);
    ncfg.input_source = Some(in_src);
    let noise_plan = NoisePlan::compile(&net, ncfg).unwrap();

    // 1. Check coupled DC+AC + Noise VJP accuracy vs central FD on all 4 design vars
    let base_p = [40.0e-6, 120.0e-6, 2.5e-12, 80.0e-6];
    let dc_cfg = DcSolveConfig::default();
    let omegas = [std::f64::consts::TAU * 10.0, std::f64::consts::TAU * 1.2e7];
    let mut dc_v = [0.0f64; 1];
    let mut ar = [0.0f64; 2];
    let mut ai = [0.0f64; 2];
    let mut grads_ac = [0.0f64; 4];
    ac_adj
        .solve_dc_ac_vjp_into(
            &base_p,
            1,
            &omegas,
            &[1.0, 0.7],
            &[0.0, -0.3],
            None,
            &mut dc_v,
            &mut ar,
            &mut ai,
            &mut grads_ac,
            &dc_cfg,
            SimdMode::Off,
        )
        .unwrap();
    for k in 0..4 {
        let h = base_p[k] * 1e-5;
        let eval_f = |v: f64| -> f64 {
            let mut p = base_p;
            p[k] = v;
            let mut d = [0.0f64; 1];
            let mut r = [0.0f64; 2];
            let mut im = [0.0f64; 2];
            let mut g = [0.0f64; 4];
            ac_adj
                .solve_dc_ac_vjp_into(
                    &p,
                    1,
                    &omegas,
                    &[0.0, 0.0],
                    &[0.0, 0.0],
                    None,
                    &mut d,
                    &mut r,
                    &mut im,
                    &mut g,
                    &dc_cfg,
                    SimdMode::Off,
                )
                .unwrap();
            1.0 * r[0] + 0.7 * r[1] - 0.3 * im[1]
        };
        let fd = (eval_f(base_p[k] + h) - eval_f(base_p[k] - h)) / (2.0 * h);
        let rel = (grads_ac[k] - fd).abs() / fd.abs().max(1e-12);
        assert!(
            rel < 1e-4,
            "AC adjoint mismatch p[{k}]: {} vs {fd}",
            grads_ac[k]
        );
    }

    // 1b. Check NoisePlan spot noise VJP accuracy vs central FD on all 4 design vars
    let f_noise = 1.0e6_f64;
    let mut n_out = [0.0f64; 1];
    let mut n_in = [0.0f64; 1];
    let mut n_g = [0.0f64; 1];
    let mut grads_n = [0.0f64; 4];
    noise_plan
        .solve_noise_vjp_into(
            &base_p,
            1,
            &[f_noise],
            &[0.0],
            &[1.0],
            None,
            &mut n_out,
            &mut n_in,
            &mut n_g,
            &mut grads_n,
            &dc_cfg,
            SimdMode::Off,
        )
        .unwrap();
    for k in 0..4 {
        let h = base_p[k] * 1e-5;
        let eval_noise = |v: f64| -> f64 {
            let mut p = base_p;
            p[k] = v;
            let mut o = [0.0f64; 1];
            let mut ni = [0.0f64; 1];
            let mut g = [0.0f64; 1];
            noise_plan
                .solve_noise_into(
                    &p,
                    1,
                    &[f_noise],
                    &mut o,
                    &mut ni,
                    &mut g,
                    &dc_cfg,
                    SimdMode::Off,
                )
                .unwrap();
            ni[0]
        };
        let fd = (eval_noise(base_p[k] + h) - eval_noise(base_p[k] - h)) / (2.0 * h);
        let rel = (grads_n[k] - fd).abs() / fd.abs().max(1e-24);
        assert!(
            rel < 1e-4,
            "Noise VJP mismatch p[{k}]: {} vs {fd} (rel={rel:.3e})",
            grads_n[k]
        );
    }

    // 1c. Check IFT f_ugf and pm_deg adjoint gradients (via single `solve_dc_ac_vjp_into`) vs central FD
    {
        let mut ac_cfg = zym_circuit::AcPlanConfig::new(out, GND);
        ac_cfg.excitation = Some(in_src);
        let ac_tpl = dc_plan.compile_ac_template(ac_cfg).unwrap();
        let ac_plan = ac_tpl.ac_plan();
        let eval_ugf_pm = |p: &[f64]| -> (f64, f64, f64, f64, f64, f64, f64) {
            let mut dc_x = vec![0.0f64; dc_plan.unknowns()];
            dc_plan
                .solve_single_into(p, &mut dc_x, &dc_cfg, SimdMode::Off)
                .unwrap();
            let mut lv = vec![0.0f64; ac_tpl.value_count()];
            ac_tpl
                .linearize_values_into(&dc_x, p, SimdMode::Off, &mut lv)
                .unwrap();
            let eval_one = |w: f64| -> (f64, f64) {
                let mut r = [0.0f64; 1];
                let mut im = [0.0f64; 1];
                ac_plan
                    .sweep_corners_into(&lv, 1, &[w], &mut r, &mut im)
                    .unwrap();
                (r[0], im[0])
            };
            // Bracket |H(w)| = 1 cleanly between 1 MHz and 200 MHz
            let mut w_lo = std::f64::consts::TAU * 1.0e6;
            let mut w_hi = std::f64::consts::TAU * 2.0e8;
            for _ in 0..48 {
                let wm = (w_lo * w_hi).sqrt();
                let (rm, im) = eval_one(wm);
                if rm.hypot(im) >= 1.0 {
                    w_lo = wm;
                } else {
                    w_hi = wm;
                }
            }
            let w_u = (w_lo * w_hi).sqrt();
            let (ru, iu) = eval_one(w_u);
            let phi_u = iu.atan2(ru);
            let pm_deg = 180.0 + phi_u * (180.0 / std::f64::consts::PI);
            let eps = 1e-5;
            let (rm, imm) = eval_one(w_u * (1.0 - eps));
            let (rp, imp) = eval_one(w_u * (1.0 + eps));
            let dw = 2.0 * eps * w_u;
            let dg_dw = (rp.hypot(imp).ln() - rm.hypot(imm).ln()) / dw;
            let dphi_dw = (rm * imp - imm * rp).atan2(rm * rp + imm * imp) / dw;
            (
                w_u / std::f64::consts::TAU,
                pm_deg,
                w_u,
                dg_dw,
                dphi_dw,
                ru,
                iu,
            )
        };
        let (_, _, w_u, dg_dw, dphi_dw, ru, iu) = eval_ugf_pm(&base_p);
        let deg_per_rad = 180.0 / std::f64::consts::PI;
        let m2u = ru * ru + iu * iu;
        // Check f_ugf IFT gradient
        let g_bar_f = -1.0 / (std::f64::consts::TAU * dg_dw);
        let mut g_f = [0.0f64; 4];
        ac_adj
            .solve_dc_ac_vjp_into(
                &base_p,
                1,
                &[w_u],
                &[(g_bar_f * ru) / m2u],
                &[(g_bar_f * iu) / m2u],
                None,
                &mut dc_v,
                &mut [0.0],
                &mut [0.0],
                &mut g_f,
                &dc_cfg,
                SimdMode::Off,
            )
            .unwrap();
        // Check pm_deg IFT gradient
        let g_bar_p = -deg_per_rad * (dphi_dw / dg_dw);
        let phi_bar_p = deg_per_rad;
        let mut g_p = [0.0f64; 4];
        ac_adj
            .solve_dc_ac_vjp_into(
                &base_p,
                1,
                &[w_u],
                &[(g_bar_p * ru - phi_bar_p * iu) / m2u],
                &[(g_bar_p * iu + phi_bar_p * ru) / m2u],
                None,
                &mut dc_v,
                &mut [0.0],
                &mut [0.0],
                &mut g_p,
                &dc_cfg,
                SimdMode::Off,
            )
            .unwrap();
        for k in 0..4 {
            let h = base_p[k] * 1e-5;
            let mut pp = base_p;
            pp[k] += h;
            let mut pm = base_p;
            pm[k] -= h;
            let (fp, pmp, ..) = eval_ugf_pm(&pp);
            let (fm, pmm, ..) = eval_ugf_pm(&pm);
            let fd_f = (fp - fm) / (2.0 * h);
            let fd_p = (pmp - pmm) / (2.0 * h);
            let rel_f = (g_f[k] - fd_f).abs() / fd_f.abs().max(1e-12);
            let rel_p = (g_p[k] - fd_p).abs() / fd_p.abs().max(1e-12);
            assert!(
                rel_f < 1e-4,
                "IFT f_ugf gradient mismatch p[{k}]: {} vs {fd_f} (rel={rel_f:.3e})",
                g_f[k]
            );
            assert!(
                rel_p < 1e-4,
                "IFT pm_deg gradient mismatch p[{k}]: {} vs {fd_p} (rel={rel_p:.3e})",
                g_p[k]
            );
        }
    }

    // 2. Closed-loop simultaneous Gain + UGF + PM + Noise sizing (Warm vs Cold A/B)
    let design_vars = vec![
        DesignVar::new("W_in", 5.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("W_2", 20.0e-6, 400.0e-6, VarScale::Log),
        DesignVar::new("C_c", 1.0e-12, 100.0e-12, VarScale::Log),
        DesignVar::new("I_bias", 10.0e-6, 400.0e-6, VarScale::Log),
    ];
    let specs = vec![
        SpecTarget::ge("dc_gain_db", 50.0, 0.25),
        SpecTarget::ge("f_ugf", 18.0e6, 2.0e5),
        SpecTarget::ge("pm_deg", 60.0, 0.5),
        SpecTarget::le("inoise_v_rt_hz", 30.0e-9, 1.0e-9),
    ];

    let out_arena = Arena::new(4);
    let mut req_warm = AnalogIcSizingRequest::new(
        out,
        GND,
        in_src,
        design_vars.clone(),
        specs.clone(),
        &base_p,
    );
    req_warm.f_noise = Some(1.0e6);
    req_warm.config.use_symbolic_warm_start = true;
    req_warm.config.recertify_final = true;

    let res_warm = size_analog_ic_from_plans(
        &net,
        &dc_plan,
        &ac_adj,
        Some(&noise_plan),
        &req_warm,
        &out_arena,
    )
    .expect("warm sizing");
    assert!(
        res_warm.all_specs_met,
        "warm sizing did not meet all specs: metrics={:#?} | opt={:?}",
        res_warm.metrics, res_warm.opt_params
    );
    assert!(
        !res_warm.symbolic_trace.is_empty(),
        "expected non-empty symbolic_trace"
    );
    assert!(
        res_warm
            .symbolic_trace
            .iter()
            .any(|s| s.solved_var == "W_in" || s.solved_var == "I_bias"),
        "expected EKV-mapped variable (W_in or I_bias) in symbolic_trace: {:?}",
        res_warm
            .symbolic_trace
            .iter()
            .map(|s| (&s.metric, &s.solved_var, s.value))
            .collect::<Vec<_>>()
    );
    assert!(
        !res_warm.final_reports.is_empty() && res_warm.final_reports.iter().all(|r| r.certified),
        "expected all final_reports certified: {:?}",
        res_warm
            .final_reports
            .iter()
            .map(|r| (r.certified, r.rel_error, &r.latex))
            .collect::<Vec<_>>()
    );

    let mut req_cold = req_warm.clone();
    req_cold.config.use_symbolic_warm_start = false;
    req_cold.config.recertify_final = false;
    let res_cold = size_analog_ic_from_plans(
        &net,
        &dc_plan,
        &ac_adj,
        Some(&noise_plan),
        &req_cold,
        &out_arena,
    )
    .expect("cold sizing");
    assert!(
        res_warm.lbfgsb_iters <= res_cold.lbfgsb_iters,
        "warm ({} iters) should not exceed cold ({} iters)",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );

    // Release latency target (< 30 ms median of 15)
    let med_ms = median_ms_of_15(|| {
        let _ = size_analog_ic_from_plans(
            &net,
            &dc_plan,
            &ac_adj,
            Some(&noise_plan),
            &req_warm,
            &out_arena,
        )
        .unwrap();
    });
    #[cfg(not(debug_assertions))]
    assert!(
        med_ms < 30.0,
        "Analog IC borrowed sizing median exceeded 30 ms: {med_ms:.2} ms (warm iters={}, cold iters={})",
        res_warm.lbfgsb_iters,
        res_cold.lbfgsb_iters
    );
    #[cfg(debug_assertions)]
    assert!(med_ms < 2000.0, "unexpectedly slow: {med_ms:.2} ms");
}
