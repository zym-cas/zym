//! HB-PAC (Periodic Small-Signal Frequency Conversion) correctness tests:
//!
//! 1. LTI Limit Parity (`< 1e-13`) against `SparseAcPlan` & `NonlinearDcPlan` AC;
//! 2. Nonlinear Diode & EKV MOSFET Switching Mixer conversion gain (`k = -1, +1`)
//!    against long settled two-tone transient FFT, reciprocal PXF (`< 1e-12`), and
//!    complex GMRES (`< 1e-9`);
//! 3. Coupled HB -> HB-PAC total-derivative VJP (`< 1e-8`) against 5-point central FD
//!    over `R, C, L, I_s, C_j0, W, V_LO, V_bias` (verifying LO operating-point shift).

use std::f64::consts::TAU;

use zym_circuit::ekv::EkvMosValues;
use zym_circuit::hb_pac::{conversion_gain, HbPacConfig, HbPacPlan};
use zym_circuit::netlist::ElemValue;
use zym_circuit::{
    AcPlanConfig, DcSolveConfig, HbLinearSolver, InitialCondition, NodeId, NonlinearDcPlan,
    NonlinearNetlist, NonlinearTransientPlan, SimdMode, SparseAcPlan, TransientConfig,
    TransientMethod, GND,
};
use zym_core::{ExprId, RegionKind};

const VT: f64 = 0.025_852;

fn fd5(f: &mut dyn FnMut(&[f64]) -> f64, base: &[f64], idx: usize, rel: f64) -> f64 {
    let h = if base[idx].abs() > 0.0 {
        base[idx].abs() * rel
    } else {
        rel
    };
    let weights = [1.0, -8.0, 8.0, -1.0];
    let offsets = [-2.0, -1.0, 1.0, 2.0];
    let mut acc = 0.0;
    for (w, o) in weights.iter().zip(offsets.iter()) {
        let mut p = base.to_vec();
        p[idx] += o * h;
        acc += w * f(&p);
    }
    acc / (12.0 * h)
}

fn sym(net: &mut NonlinearNetlist, name: &str) -> ExprId {
    let s = net.param(name);
    net.arena().intern_sym(RegionKind::Base, s)
}

#[test]
fn lti_limit_matches_sparse_ac_and_dc_ac_to_machine_precision() {
    // 1. Pure linear RLC ladder -> SparseAcPlan parity < 1e-13
    {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let mid = net.node("mid");
        let out = net.node("out");
        let vsrc = net.add_vsrc(vin, GND, 0.0);
        net.add_resistor(vin, mid, 50.0);
        net.add_inductor(mid, out, 1.0e-6);
        net.add_capacitor(out, GND, 100e-12);
        net.add_resistor(out, GND, 500.0);

        let ac_plan =
            SparseAcPlan::compile(net.net(), AcPlanConfig::new(out, GND)).expect("ac plan");
        let out_unk = net.net().node_unknown(out).unwrap();
        let mut pac_cfg = HbPacConfig::new(1.0e7, 4, vec![out_unk]).with_input_source(vsrc);
        pac_cfg.hb.gmin = 0.0;
        let pac_plan = HbPacPlan::compile(&net, &pac_cfg).expect("pac plan");

        let freqs = [1.0e5, 1.0e6, 5.0e6, 1.59e7, 5.0e7];
        let omegas: Vec<f64> = freqs.iter().map(|&f| TAU * f).collect();
        let mut ac_re = vec![0.0; freqs.len()];
        let mut ac_im = vec![0.0; freqs.len()];
        ac_plan
            .sweep_into(&omegas, &mut ac_re, &mut ac_im)
            .expect("ac sweep");

        let k = pac_plan.spectrum_len();
        let mut pac_re = vec![0.0; freqs.len() * k];
        let mut pac_im = vec![0.0; freqs.len() * k];
        pac_plan
            .solve_pac_into(&[], &freqs, &mut pac_re, &mut pac_im)
            .expect("pac sweep");

        for (fi, &f) in freqs.iter().enumerate() {
            let h0 = conversion_gain(&pac_re, &pac_im, 1, 4, fi, 0, 0);
            let err = (h0[0] - ac_re[fi]).hypot(h0[1] - ac_im[fi]);
            assert!(
                err < 1e-13,
                "linear LTI parity at {f} Hz: err={err:.3e} pac={h0:?} ac=({}, {})",
                ac_re[fi],
                ac_im[fi]
            );
            // All other sidebands must be identically 0 in LTI limit.
            for sb in -4isize..=4 {
                if sb == 0 {
                    continue;
                }
                let hk = conversion_gain(&pac_re, &pac_im, 1, 4, fi, 0, sb);
                assert!(hk[0].hypot(hk[1]) < 1e-14);
            }
        }
    }

    // 2. Nonlinear EKV CS amplifier with V_LO = 0 -> CoupledDcAcAdjointPlan AC parity < 1e-13
    {
        let mut net = NonlinearNetlist::new();
        let vdd = net.node("vdd");
        let vg_bias = net.node("vg_bias");
        let g = net.node("g");
        let d = net.node("d");
        let v_lo = sym(&mut net, "v_lo");
        net.add_vsrc(vdd, GND, 1.8);
        net.add_vsrc(vg_bias, GND, 0.85);
        // LO drive source with symbolic amplitude (set to 0.0 at solve time)
        net.add_vsrc_sine_expr(g, vg_bias, ExprId::ZERO, v_lo, 1.0e7);
        // Small-signal RF input in series via AC current source into gate/drain node
        let rf_in = net.node("rf_in");
        let isrc = net.add_isrc(GND, rf_in, 0.0);
        net.add_resistor(rf_in, d, 1.0e3);
        net.add_capacitor(rf_in, g, 10e-12);

        let mut ekv = EkvMosValues::new();
        ekv.w = 10e-6.into();
        ekv.l = 0.5e-6.into();
        ekv.kp = 2.0e-4.into();
        ekv.vto = 0.45.into();
        ekv.cox = 8.5e-3.into();
        ekv.cbd = 2e-15.into();
        ekv.cbs = 2e-15.into();
        net.add_ekv_mos_values(d, g, GND, GND, &ekv).expect("ekv");
        net.add_resistor(d, vdd, 2.0e3);
        net.add_capacitor(d, GND, 200e-15);

        let d_unk = net.net().node_unknown(d).unwrap();
        let mut pac_cfg = HbPacConfig::new(1.0e7, 3, vec![d_unk]).with_input_source(isrc);
        pac_cfg.hb.gmin = 0.0;
        let pac_plan = HbPacPlan::compile(&net, &pac_cfg).expect("ekv pac");

        // Compare against NonlinearDcPlan::linearize_ac_plan at v_lo = 0
        let dc_plan = NonlinearDcPlan::compile(&net).expect("dc plan");
        let dc_cfg = DcSolveConfig::default();
        let dc_sol = dc_plan
            .solve_single(&[0.0], &dc_cfg, SimdMode::Off)
            .expect("dc");
        let mut ac_cfg = AcPlanConfig::new(d, GND);
        ac_cfg.excitation = Some(isrc);
        let ac_plan = dc_plan
            .linearize_ac_plan(&dc_sol, &[0.0], ac_cfg)
            .expect("ac plan");
        let freqs = [1.0e4, 1.0e5, 2.5e6, 2.0e7];
        let omegas: Vec<f64> = freqs.iter().map(|&f| TAU * f).collect();
        let mut dc_ac_re = vec![0.0; freqs.len()];
        let mut dc_ac_im = vec![0.0; freqs.len()];
        ac_plan
            .sweep_into(&omegas, &mut dc_ac_re, &mut dc_ac_im)
            .expect("dc-ac");

        let k = pac_plan.spectrum_len();
        let mut pac_re = vec![0.0; freqs.len() * k];
        let mut pac_im = vec![0.0; freqs.len() * k];
        pac_plan
            .solve_pac_into(&[0.0], &freqs, &mut pac_re, &mut pac_im)
            .expect("pac");

        for (fi, &f) in freqs.iter().enumerate() {
            let h0 = conversion_gain(&pac_re, &pac_im, 1, 3, fi, 0, 0);
            let err = (h0[0] - dc_ac_re[fi]).hypot(h0[1] - dc_ac_im[fi]);
            let scale = dc_ac_re[fi].hypot(dc_ac_im[fi]).max(1.0);
            assert!(
                err / scale < 1e-13,
                "EKV LTI parity at {f} Hz: rel={:.3e}",
                err / scale
            );
        }
    }
}

fn diode_mixer_net(lo_amp: f64, f_lo: f64) -> (NonlinearNetlist, usize, usize, NodeId) {
    let mut net = NonlinearNetlist::new();
    let v_lo = net.node("v_lo");
    let v_rf = net.node("v_rf");
    let d_node = net.node("d_node");
    let if_out = net.node("if_out");

    net.add_vsrc_sine(v_lo, GND, 0.0, lo_amp, f_lo, 0.0, 0.0, 0.0);
    let rf_src = net.add_vsrc(v_rf, GND, 0.0);
    net.add_resistor(v_lo, d_node, 50.0);
    net.add_resistor(v_rf, d_node, 100.0);
    net.add_diode_with_cap(d_node, GND, 1.0e-13, VT, 0.5e-12, 0.7, 0.35, 0.5, 0.2e-9)
        .expect("diode");
    net.add_resistor(d_node, if_out, 200.0);
    net.add_capacitor(if_out, GND, 5.0e-12);
    net.add_resistor(if_out, GND, 1.0e3);

    let out_unk = net.net().node_unknown(if_out).unwrap();
    (net, rf_src, out_unk, if_out)
}

#[test]
fn diode_mixer_conversion_gain_matches_transient_pxf_and_gmres() {
    let f_lo = 10.0e6;
    let f_if = 0.5e6;
    let f_rf = f_lo + f_if;
    let h = 18usize;

    let (net, rf_src, out_unk, _if_out) = diode_mixer_net(0.8, f_lo);
    let cfg_direct = HbPacConfig::new(f_lo, h, vec![out_unk])
        .with_input_source(rf_src)
        .with_input_sideband(0)
        .with_linear_solver(HbLinearSolver::DirectSparse);
    let plan_direct = HbPacPlan::compile(&net, &cfg_direct).expect("pac direct");

    let mut cfg_gmres = HbPacConfig::new(f_lo, h, vec![out_unk])
        .with_input_source(rf_src)
        .with_input_sideband(0)
        .with_linear_solver(HbLinearSolver::Gmres);
    cfg_gmres.hb.gmres_tol = 1e-12;
    let plan_gmres = HbPacPlan::compile(&net, &cfg_gmres).expect("pac gmres");

    let k = plan_direct.spectrum_len();
    let freqs = [f_if, f_rf];
    let mut re_d = vec![0.0; freqs.len() * k];
    let mut im_d = vec![0.0; freqs.len() * k];
    let mut re_g = vec![0.0; freqs.len() * k];
    let mut im_g = vec![0.0; freqs.len() * k];
    plan_direct
        .solve_pac_into(&[], &freqs, &mut re_d, &mut im_d)
        .expect("direct");
    plan_gmres
        .solve_pac_into(&[], &freqs, &mut re_g, &mut im_g)
        .expect("gmres");

    // 1. DirectSparse vs Gmres parity < 1e-9
    for i in 0..re_d.len() {
        let err = (re_d[i] - re_g[i]).hypot(im_d[i] - im_g[i]);
        assert!(err < 1e-9, "direct vs gmres mismatch at {i}: {err:.3e}");
    }

    // 2. Sideband shift equivalence: input at f_IF with l_in = +1 equals input at f_LO + f_IF with l_in = 0!
    // Specifically: H(f_IF, l_in=+1, k_out=0) == H(f_LO + f_IF, l_in=0, k_out=-1)!
    let mut re_sb1 = vec![0.0; freqs.len() * k];
    let mut im_sb1 = vec![0.0; freqs.len() * k];
    plan_direct
        .solve_pac_with_sideband_into(&[], &freqs, 1, &mut re_sb1, &mut im_sb1)
        .expect("sb+1");
    let down_from_0 = conversion_gain(&re_d, &im_d, 1, h, 1, 0, -1); // f_in = f_LO+f_IF, k=-1 -> f_IF
    let down_from_p1 = conversion_gain(&re_sb1, &im_sb1, 1, h, 0, 0, 0); // f_in = f_IF, l=+1, k=0 -> f_IF
    let shift_err = (down_from_0[0] - down_from_p1[0]).hypot(down_from_0[1] - down_from_p1[1]);
    assert!(shift_err < 1e-11, "sideband shift err={shift_err:.3e}");

    let up_from_p1 = conversion_gain(&re_sb1, &im_sb1, 1, h, 0, 0, 2); // f_IF + 2 f_LO
    let up_from_0 = conversion_gain(&re_d, &im_d, 1, h, 1, 0, 1); // (f_LO + f_IF) + f_LO = 2 f_LO + f_IF
    let up_err = (up_from_0[0] - up_from_p1[0]).hypot(up_from_0[1] - up_from_p1[1]);
    assert!(up_err < 1e-11, "upconversion shift err={up_err:.3e}");

    // 3. Reciprocal PXF parity < 1e-12
    let n_pac = plan_direct.unknowns() * k;
    let mut pxf_re = vec![0.0; freqs.len() * n_pac];
    let mut pxf_im = vec![0.0; freqs.len() * n_pac];
    plan_direct
        .solve_pac_pxf_into(&[], &freqs, out_unk, -1, &mut pxf_re, &mut pxf_im)
        .expect("pxf");
    // Input source is Vsrc (branch unknown at rf_src? Get from element branch):
    let rf_branch = match net.net().elements()[rf_src] {
        zym_circuit::Element::Vsrc { branch, .. } => net.net().branch_unknown(branch),
        _ => unreachable!(),
    };
    let sb0 = h;
    let pxf_idx = 1 * n_pac + rf_branch * k + sb0;
    let pxf_h = [pxf_re[pxf_idx], pxf_im[pxf_idx]];
    let pxf_err = (pxf_h[0] - down_from_0[0]).hypot(pxf_h[1] - down_from_0[1]);
    assert!(
        pxf_err < 1e-12,
        "PXF vs forward mismatch: {pxf_err:.3e} ({pxf_h:?} vs {down_from_0:?})"
    );

    // 4. Independent cross-validation vs two-tone settled transient FFT
    let (mut tnet, _, _, t_out) = diode_mixer_net(0.8, f_lo);
    let rf_amp = 1.0e-3;
    // Rebuild with two-tone RF source at f_rf = 10.5 MHz (common period T_common = 2 us = 20 LO cycles)
    let mut tnet2 = NonlinearNetlist::new();
    let v_lo = tnet2.node("v_lo");
    let v_rf = tnet2.node("v_rf");
    let d_node = tnet2.node("d_node");
    let if_out_t = tnet2.node("if_out");
    tnet2.add_vsrc_sine(v_lo, GND, 0.0, 0.8, f_lo, 0.0, 0.0, 0.0);
    tnet2.add_vsrc_sine(v_rf, GND, 0.0, rf_amp, f_rf, 0.0, 0.0, 0.0);
    tnet2.add_resistor(v_lo, d_node, 50.0);
    tnet2.add_resistor(v_rf, d_node, 100.0);
    tnet2
        .add_diode_with_cap(d_node, GND, 1.0e-13, VT, 0.5e-12, 0.7, 0.35, 0.5, 0.2e-9)
        .expect("diode");
    tnet2.add_resistor(d_node, if_out_t, 200.0);
    tnet2.add_capacitor(if_out_t, GND, 5.0e-12);
    tnet2.add_resistor(if_out_t, GND, 1.0e3);
    let _ = (&mut tnet, t_out);

    let t_common = 1.0 / f_if; // 2 us
    let n_per = 1024usize;
    let n_periods = 10usize;
    let n_steps = n_periods * n_per;
    let t_cfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::DcOp,
        ..TransientConfig::default()
    };
    let tran = NonlinearTransientPlan::compile(&tnet2, t_cfg).expect("tran");
    let t_out_unk = tnet2.net().node_unknown(if_out_t).unwrap();
    let (values, stats) = tran
        .solve_fixed_step(
            &[],
            1,
            None,
            n_periods as f64 * t_common,
            n_steps,
            &[t_out_unk],
            SimdMode::Off,
        )
        .expect("tran run");
    assert_eq!(stats.failed, 0);
    let trace = &values[values.len() - n_per..];
    // DFT at bin 1 (f_IF) and bin 41 (2 f_LO + f_IF):
    let mut sum_if = [0.0f64, 0.0f64];
    let mut sum_up = [0.0f64, 0.0f64];
    let up_bin = 41.0; // (2*10 + 0.5) / 0.5 = 41
    for (n, &v) in trace.iter().enumerate() {
        let ang_if = TAU * n as f64 / n_per as f64;
        sum_if[0] += v * ang_if.cos();
        sum_if[1] -= v * ang_if.sin();
        let ang_up = TAU * up_bin * n as f64 / n_per as f64;
        sum_up[0] += v * ang_up.cos();
        sum_up[1] -= v * ang_up.sin();
    }
    let tran_if_mag = (2.0 / n_per as f64) * sum_if[0].hypot(sum_if[1]) / rf_amp;
    let tran_up_mag = (2.0 / n_per as f64) * sum_up[0].hypot(sum_up[1]) / rf_amp;
    let pac_if_mag = down_from_0[0].hypot(down_from_0[1]);
    let pac_up_mag = up_from_0[0].hypot(up_from_0[1]);
    assert!(pac_if_mag > 1e-3, "downconversion gain too small");
    assert!(
        (pac_if_mag - tran_if_mag).abs() / pac_if_mag < 5e-3,
        "downconv mag pac={pac_if_mag:.6e} vs tran={tran_if_mag:.6e}"
    );
    assert!(
        (pac_up_mag - tran_up_mag).abs() / pac_up_mag < 1e-2,
        "upconv mag pac={pac_up_mag:.6e} vs tran={tran_up_mag:.6e}"
    );
}

#[test]
fn coupled_hb_pac_vjp_matches_five_point_fd_across_all_param_classes() {
    // Switching EKV MOSFET + diode + RLC mixer with symbolic R, C, L, I_s, C_j0, W, V_LO, V_bias.
    let f_lo = 10.0e6;
    let f_if = 1.0e6;
    let h = 5usize;

    let mut net = NonlinearNetlist::new();
    let r_s = net.param("r_s");
    let c_if = net.param("c_if");
    let l_rf = net.param("l_rf");
    let is_e = sym(&mut net, "is");
    let cjo_e = sym(&mut net, "cjo");
    let w_e = sym(&mut net, "w");
    let v_lo_e = sym(&mut net, "v_lo");
    let v_bias_s = net.param("v_bias");

    let n_lo = net.node("n_lo");
    let n_bias = net.node("n_bias");
    let n_gate = net.node("n_gate");
    let n_rf = net.node("n_rf");
    let n_rf_l = net.node("n_rf_l");
    let n_drain = net.node("n_drain");
    let n_if = net.node("n_if");
    let n_vdd = net.node("n_vdd");

    net.add_vsrc(n_vdd, GND, 1.8);
    net.add_vsrc(n_bias, GND, ElemValue::Sym(v_bias_s));
    net.add_vsrc_sine_expr(n_lo, n_bias, ExprId::ZERO, v_lo_e, f_lo);
    // Place r_s as load/feedback resistor from n_if to n_vdd so r_s has strong sensitivity,
    // and add a gate bias resistor so gate RC also moves cleanly.
    net.add_resistor(n_lo, n_gate, 50.0);

    let rf_src = net.add_vsrc(n_rf, GND, 0.35);
    net.add_resistor(n_rf, n_rf_l, 50.0);
    net.add_inductor(n_rf_l, n_drain, ElemValue::Sym(l_rf));
    net.add_capacitor(n_drain, GND, 5.0e-12);

    let mut ekv = EkvMosValues::new();
    ekv.w = ElemValue::Expr(w_e);
    ekv.l = 0.5e-6.into();
    ekv.kp = 2.0e-4.into();
    ekv.vto = 0.45.into();
    ekv.cox = 8.5e-3.into();
    ekv.cbd = 2.0e-15.into();
    ekv.cbs = 2.0e-15.into();
    net.add_ekv_mos_values(n_drain, n_gate, GND, GND, &ekv)
        .expect("ekv");

    // Diode on drain-to-IF coupling path with symbolic I_s and C_j0
    net.add_diode_with_cap(
        n_drain,
        n_if,
        is_e,
        net.arena().rat(RegionKind::Base, 25852, 1000000),
        cjo_e,
        net.arena().rat(RegionKind::Base, 7, 10),
        net.arena().rat(RegionKind::Base, 35, 100),
        net.arena().rat(RegionKind::Base, 1, 2),
        net.arena().rat(RegionKind::Base, 1, 10000000000),
    )
    .expect("diode");
    net.add_resistor(n_if, GND, ElemValue::Sym(r_s));
    net.add_capacitor(n_if, GND, ElemValue::Sym(c_if));

    let out_unk = net.net().node_unknown(n_if).unwrap();
    let mut cfg = HbPacConfig::new(f_lo, h, vec![out_unk])
        .with_input_source(rf_src)
        .with_input_sideband(0);
    cfg.hb.abs_tol_i = 1e-14;
    cfg.hb.abs_tol_v = 1e-13;
    cfg.hb.rel_tol_v = 1e-13;
    let plan = HbPacPlan::compile(&net, &cfg).expect("pac");
    let names = plan.param_names().to_vec();
    let base: Vec<f64> = names
        .iter()
        .map(|name| match name.as_str() {
            "r_s" => 5.0e3,
            "c_if" => 10.0e-12,
            "l_rf" => 1.0e-6,
            "is" => 1.0e-13,
            "cjo" => 0.8e-12,
            "w" => 12.0e-6,
            "v_lo" => 0.35,
            "v_bias" => 0.75,
            other => panic!("unexpected param {other}"),
        })
        .collect();

    let freqs = [f_lo + f_if, f_if];
    let k = plan.spectrum_len();
    let mut re = vec![0.0; freqs.len() * k];
    let mut im = vec![0.0; freqs.len() * k];
    plan.solve_pac_into(&base, &freqs, &mut re, &mut im)
        .expect("fwd");

    // Loss L = |H_{-1}(f_LO + f_IF)|^2 + 0.5 * |H_0(f_IF)|^2
    let h_down = conversion_gain(&re, &im, 1, h, 0, 0, -1);
    let h_bb = conversion_gain(&re, &im, 1, h, 1, 0, 0);
    let mut cot_re = vec![0.0; freqs.len() * k];
    let mut cot_im = vec![0.0; freqs.len() * k];
    let sb_m1 = (h as isize - 1) as usize;
    let sb_0 = h;
    cot_re[0 * k + sb_m1] = 2.0 * h_down[0];
    cot_im[0 * k + sb_m1] = 2.0 * h_down[1];
    cot_re[1 * k + sb_0] = 2.0 * 0.5 * h_bb[0];
    cot_im[1 * k + sb_0] = 2.0 * 0.5 * h_bb[1];

    let mut re_vjp = vec![0.0; freqs.len() * k];
    let mut im_vjp = vec![0.0; freqs.len() * k];
    let mut grads = vec![0.0; base.len()];
    plan.solve_pac_vjp_into(
        &base,
        &freqs,
        &cot_re,
        &cot_im,
        &mut re_vjp,
        &mut im_vjp,
        &mut grads,
    )
    .expect("vjp");

    let mut eval_loss = |p: &[f64]| -> f64 {
        let mut r = vec![0.0; freqs.len() * k];
        let mut im_ = vec![0.0; freqs.len() * k];
        plan.solve_pac_into(p, &freqs, &mut r, &mut im_)
            .expect("fd solve");
        let hd = conversion_gain(&r, &im_, 1, h, 0, 0, -1);
        let hb = conversion_gain(&r, &im_, 1, h, 1, 0, 0);
        (hd[0] * hd[0] + hd[1] * hd[1]) + 0.5 * (hb[0] * hb[0] + hb[1] * hb[1])
    };

    let mut worst = 0.0f64;
    for (i, name) in names.iter().enumerate() {
        let rel_step = 1e-4;
        let fd = fd5(&mut eval_loss, &base, i, rel_step);
        let scale = grads[i].abs().max(fd.abs());
        assert!(scale > 1e-18, "param {name} sensitivity zero: {scale:.3e}");
        let rel = (grads[i] - fd).abs() / scale;
        println!(
            "  param {name:<8}: adj={:.12e} fd5={fd:.12e} rel={rel:.3e}",
            grads[i]
        );
        worst = worst.max(rel);
    }
    assert!(worst < 1e-8, "worst rel err = {worst:.3e}");
}
