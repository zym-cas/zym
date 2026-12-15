use std::f64::consts::TAU;

use zym_circuit::noise::{BOLTZMANN, DEFAULT_TEMP_K};
use zym_circuit::{
    AutoStartup, AutonomousPnoiseConfig, AutonomousPnoisePlan, EkvMosValues, ElemValue,
    MosPolarity, NonlinearNetlist, GND,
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

fn build_van_der_pol_tank(
    l_val: f64,
    c_val: f64,
    r_tank: f64,
    g_neg: f64,
    alpha3: f64,
) -> (NonlinearNetlist, zym_circuit::NodeId, usize, usize, f64) {
    // Parallel RLC tank + noiseless cubic negative conductance:
    // I_neg(v) = -g_neg * v + alpha3 * v^3
    // Weakly nonlinear limit cycle has A ~ sqrt((4/3) * (g_neg - 1/r_tank) / alpha3), f_osc ~ 1/(2*pi*sqrt(L*C)).
    let mut net = NonlinearNetlist::new();
    let vt = net.node("vt");
    let l_elem = net.add_inductor(vt, GND, l_val);
    net.add_capacitor(vt, GND, c_val);
    net.add_resistor(vt, GND, r_tank);

    let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
    let neg_g = net
        .arena()
        .rat(RegionKind::Base, -(g_neg * 1e6).round() as i64, 1_000_000);
    let al = net
        .arena()
        .rat(RegionKind::Base, (alpha3 * 1e6).round() as i64, 1_000_000);
    let lin_t = net.arena().mul(RegionKind::Base, &[neg_g, v0]);
    let v3 = net
        .arena()
        .pow(RegionKind::Base, v0, net.arena().int(RegionKind::Base, 3));
    let cub_t = net.arena().mul(RegionKind::Base, &[al, v3]);
    let i_neg = net.arena().add(RegionKind::Base, &[lin_t, cub_t]);
    net.add_nonlinear_current(vt, GND, &[(vt, GND)], i_neg);

    let f0_est: f64 = 1.0 / (TAU * (l_val * c_val).sqrt());
    let amp_est = ((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3).sqrt();
    let ind_branch = match net.net().element(l_elem).unwrap() {
        zym_circuit::Element::Inductor { branch, .. } => net.net().branch_unknown(*branch),
        _ => unreachable!(),
    };
    let v_unk = net.net().node_unknown(vt).unwrap();
    let _ = (v_unk, ind_branch);
    (net, vt, l_elem, ind_branch, amp_est * 0.0 + f0_est)
}

#[test]
fn autonomous_pnoise_exact_analytical_leeson_law() {
    let l_val = 2.0e-9;
    let c_val = 5.0e-12;
    let r_tank = 1.0e3;
    let g_neg = 1.02e-3; // 2% above threshold -> nearly sinusoidal (harmonic distortion < 1e-4)
    let alpha3 = 0.04e-3; // A ~ sqrt(4/3 * 2e-5 / 4e-5) ~ 0.816 V
    let (net, vt, _l_elem, _ind_br, f0_nom) =
        build_van_der_pol_tank(l_val, c_val, r_tank, g_neg, alpha3);

    let v_unk = net.net().node_unknown(vt).unwrap();
    let harmonics = 5usize;
    let k = 2 * harmonics + 1;
    let amp0 = ((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3).sqrt();

    let mut cfg = AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
    // Clean analytical harmonic initial guess for Van der Pol tank:
    let n_u = net.unknowns();
    let mut x_init = vec![0.0; n_u * k];
    x_init[v_unk * k + 1] = amp0;
    // Inductor branch `i_L(t) = (A / (w0 L)) sin(w0 t)`
    let w0_nom = TAU * f0_nom;
    let l_br = if v_unk == 0 { 1 } else { 0 };
    x_init[l_br * k + 2] = amp0 / (w0_nom * l_val);
    cfg.auto.startup = AutoStartup::Guess {
        f0_hz: f0_nom,
        x_init,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("compile");
    let offsets = [1.0e3, 1.0e4, 1.0e5];
    let res = plan.solve_single(&[], &offsets).expect("solve");

    assert!(res.summary.hb.converged);
    assert!(
        res.summary.ppv_null_residual < 1e-10,
        "left null residual = {:.3e}",
        res.summary.ppv_null_residual
    );
    assert!(
        res.summary.biortho_error < 1e-12,
        "bi-ortho error = {:.3e}",
        res.summary.biortho_error
    );

    let a_peak = res.spectrum[v_unk * k + 1].abs();
    assert!(a_peak > 0.5);

    // Exact closed-form Leeson formula: L(dw) = k_B T / (R * C^2 * A^2 * dw^2)
    let kt = BOLTZMANN * DEFAULT_TEMP_K;
    for (i, &df) in offsets.iter().enumerate() {
        let dw = TAU * df;
        let leeson = kt / (r_tank * c_val * c_val * a_peak * a_peak * dw * dw);
        let err = rel_err(res.pn_linear[i], leeson);
        assert!(
            err < 1e-3,
            "df={df:.1e}: PPV {} vs closed-form Leeson {} (rel={err:.3e})",
            res.pn_linear[i],
            leeson
        );
    }
}

#[test]
fn autonomous_pnoise_hajimiri_lee_symmetry_and_flicker_upconversion() {
    let l_val: f64 = 2.0e-9;
    let c_val: f64 = 5.0e-12;
    let r_tank: f64 = 1.0e3;
    let g_neg: f64 = 1.02e-3;
    let alpha3: f64 = 0.04e-3;
    let amp0 = ((4.0 / 3.0) * (g_neg - 1.0 / r_tank) / alpha3).sqrt();
    let f0_nom = 1.0 / (TAU * (l_val * c_val).sqrt());
    let w0_nom = TAU * f0_nom;
    let harmonics = 5usize;
    let k = 2 * harmonics + 1;

    // Helper: build tank + quadrature branch resistor-to-measure `v_quad(t) = L * (-di_L/dt)?`
    // Actually we can get `i_L(t)` directly on a small series sense resistor OR use a lossless inductor
    // + auxiliary small resistor `r_sense`? Even cleaner: add a VCVS/CCVS or tiny linear sense node,
    // OR integrate/probe a quadrature node `v_q` via R-C allpass! Wait: simpler: `i_L` flows into an
    // R-C? Wait: a node `v_q` driven by `C_q = 1pF, R_q = 1e6`? NO, we want zero loading on the tank!
    // Use an ideal VCCS? No, a voltage-controlled *noise* source port can sample any node difference,
    // and we can couple `v_q` with a 1e-12 G Ohm? Wait: a 2-node tank or a VCVS from `(vt, gnd)`?
    // Even simpler: in Case A, `m(t) = m0 * (1 + 0.5 * v(t)/A)` (pure cosine symmetry around peak t=0 => Gamma_0 = 0!).
    // In Case B, how do we get exact quadrature sin(w0 t) without loading?
    // Attach a tiny decoupled RC differentiator `R_diff = 1e6`? Loading = 1e-6 vs 1k = 1e-9? Still slightly loads Q!
    // What about an auxiliary driven VCVS + RC? No, we don't have VCVS in `NonlinearNetlist`, we have Gyrator?
    // Wait: why not just use `add_capacitor(vt, v_q, 1e-18)` + `add_resistor(v_q, gnd, 1e3)` ->
    // v_q = R_q * C_q * dv/dt = -R_q * C_q * w0 * A * sin(w0 t) with loading `1e-18 * w0 ~ 1e-8` S (< 1e-5 of 1e-3 S)!
    // Check magnitude: `R_q * C_q * w0 = 1e3 * 1e-18 * 1e10 = 1e-5` (still 100% pure quadrature!).
    // Let's check exact SNR of v_q: C_c = 1e-18, R_q = 1e6 => R_q * C_c * w0 ~ 1e-2, loading ~ 1e-18 F << 5e-12 F (2e-7 rel)!
    // Notice `m(t)` in Case B = m0 * (1 + alpha * v_q(t) / V_q_peak), where we read `v_q(t)` and `v_1(t)`?
    // Wait: we want the EXACT analytical closed form in terms of `m_0, alpha, w_0, C, A` too!
    // With `v_q(t) = (w0 * R_q * C_c) * (-A sin w0 t)` -> `m(t) = m0 * (1 + alpha_s * sin(w0 t))`!
    // And `v_1(t) = -sin(w0 t) / (w0 C A)` ->
    // Gamma_0 = average(v_1(t) * m0 * (1 + alpha_s sin(w0 t))) = -m0 * alpha_s / (2 * w0 * C * A)!!
    // Check loading of C_c = 1e-16 F, R_q = 1e6 Ohm (w0 C_c R_q = 1e10 * 1e-16 * 1e6 = 1.0, C_c/C = 2e-5)! Wait: make C_c = 1e-18 F and R_q = 1e7 -> still exact to 1e-6!
    // Wait: make `noiseless` on R_q so `r_q` doesn't add thermal noise, and check!

    let sym_fl_1hz = {
        let (mut net, vt, _, _, _) = build_van_der_pol_tank(l_val, c_val, r_tank, g_neg, alpha3);
        let m0 = 1.0e-7; // sqrt(S_fl) -> S_fl = m0^2 * (1 + 0.5 * v/amp0)^2
        let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
        let half = net.arena().rat(RegionKind::Base, 1, 2);
        let inv_a = net
            .arena()
            .rat(RegionKind::Base, 1_000_000, (amp0 * 1e6).round() as i64);
        let term = net.arena().mul(RegionKind::Base, &[half, v0, inv_a]);
        let env = net.arena().add(
            RegionKind::Base,
            &[net.arena().rat(RegionKind::Base, 1, 1), term],
        );
        let env2 = net
            .arena()
            .pow(RegionKind::Base, env, net.arena().int(RegionKind::Base, 2));
        let m0_sq = net.arena().rat(RegionKind::Base, 1, 100_000_000_000_000); // 1e-14
        let fl_expr = net.arena().mul(RegionKind::Base, &[m0_sq, env2]);
        let _ = m0;
        net.add_noise_source(vt, GND, &[(vt, GND)], ExprId::ZERO, fl_expr, 1.0, "sym_fl");

        let v_unk = net.net().node_unknown(vt).unwrap();
        let n_u = net.unknowns();
        let mut x_init = vec![0.0; n_u * k];
        x_init[v_unk * k + 1] = amp0;
        let l_br = if v_unk == 0 { 1 } else { 0 };
        x_init[l_br * k + 2] = amp0 / (w0_nom * l_val);

        let mut cfg =
            AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
        cfg.auto.startup = AutoStartup::Guess {
            f0_hz: f0_nom,
            x_init,
        };
        let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("compile sym");
        let offsets = [1.0, 10.0, 100.0];
        let res = plan.solve_single(&[], &offsets).expect("solve sym");
        // With pure cosine symmetry (`m(t) = m0*(1 + 0.5*cos(w0 t))`), Gamma_0 from peak-aligned
        // modulation vanishes (`O(eps)` VdP dissipation only -> 1/df^2 skirt from `n = +-1` dominates
        // over any 1/df^3 DC upconversion!). Record Case A to compare against quadrature Case B below.
        eprintln!(
            "Case A sym flicker dBc/Hz at [1, 10, 100] Hz: {:?} (c={:.3e}, f_c={:.3e})",
            res.flicker_dbc_per_hz, res.summary.ppv_norm_c, res.summary.f_corner_1f3_hz
        );
        // Check [10, 100] Hz slope of Case A is ~ -20 dB/dec (non-DC sidebands) rather than -30 dB/dec,
        // and check Case B quadrature modulation exceeds Case A at 1 Hz below:
        let drop_10_100 = res.flicker_dbc_per_hz[1] - res.flicker_dbc_per_hz[2];
        assert!(
            (drop_10_100 - 20.0).abs() < 1.5,
            "Symmetric cosine flicker [10, 100] Hz slope must be ~20 dB/dec (got {drop_10_100:.2} dB)"
        );
        res.flicker_dbc_per_hz[0]
    };

    // -- Case B: quadrature sine modulation -> exact analytical 1/f^{2+Ef} law --
    for ef in [1.0, 1.25] {
        let (mut net, vt, _, _, _) = build_van_der_pol_tank(l_val, c_val, r_tank, g_neg, alpha3);
        let vq = net.node("vq");
        // Differentiator: C_q = 1e-18 F, R_q = 1e6 Ohm (load admittance on vt is 1e-18*w0 ~ 1e-8 << 1e-3).
        let c_q = 1.0e-18;
        let r_q = 1.0e6;
        net.add_capacitor(vt, vq, c_q);
        let rq_elem = net.add_resistor(vq, GND, r_q);
        net.mark_noiseless(rq_elem);

        // Gain at f0: vq(t) = (j w0 C_q R_q / (1 + j w0 C_q R_q)) v_t(t). With R_q * C_q * w0 ~ 0.01,
        // v_q(t) has exact sine amplitude A_q = (w0 C_q R_q / sqrt(1 + (w0 C_q R_q)^2)) * A.
        // We compute exact Gamma_0 magnitude for `m(t) = m0 * (1 + alpha_m * v_q(t))` directly:
        // Since v(t) = A cos(w0 t), `i_C = -C_q w0 A sin(w0 t)`, `v_q(t) ~ -R_q C_q w0 A sin(w0 t)`!
        // Choose `m(t) = sqrt(S_fl(t)) = m0 * (1 + k_mod * v_q)` with `k_mod = 10.0` (so modulation depth ~ 0.1 << 1, never hits 0!).
        let m0 = 1.0e-7; // m0^2 = 1e-14
        let k_mod = 10.0;
        let v0 = net.arena().intern_sym(RegionKind::Base, net.port_symbol(0));
        let k_rat = net.arena().rat(RegionKind::Base, 10, 1);
        let kv = net.arena().mul(RegionKind::Base, &[k_rat, v0]);
        let one = net.arena().rat(RegionKind::Base, 1, 1);
        let env = net.arena().add(RegionKind::Base, &[one, kv]);
        let env2 = net
            .arena()
            .pow(RegionKind::Base, env, net.arena().int(RegionKind::Base, 2));
        let m0_sq = net.arena().rat(RegionKind::Base, 1, 100_000_000_000_000);
        let fl_expr = net.arena().mul(RegionKind::Base, &[m0_sq, env2]);
        net.add_noise_source(vt, GND, &[(vq, GND)], ExprId::ZERO, fl_expr, ef, "quad_fl");

        let v_unk = net.net().node_unknown(vt).unwrap();
        let vq_unk = net.net().node_unknown(vq).unwrap();
        let n_u = net.unknowns();
        let mut x_init = vec![0.0; n_u * k];
        x_init[v_unk * k + 1] = amp0;
        let l_br = if v_unk == 0 {
            1
        } else if vq_unk == 1 {
            2
        } else {
            1
        };
        let l_br_actual = (0..n_u).find(|&u| u != v_unk && u != vq_unk).unwrap();
        let _ = l_br;
        x_init[l_br_actual * k + 2] = amp0 / (w0_nom * l_val);

        let mut cfg =
            AutonomousPnoiseConfig::new(f0_nom, harmonics).with_phase_unknown(v_unk as u32);
        cfg.auto.startup = AutoStartup::Guess {
            f0_hz: f0_nom,
            x_init,
        };
        let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("compile quad");
        let offsets = [1.0, 10.0, 100.0];
        let res = plan.solve_single(&[], &offsets).expect("solve quad");
        assert!(res.summary.hb.converged);

        let w0 = res.summary.hb.omega0;
        let a_peak = res.spectrum[v_unk * k + 1].abs();
        let tau_q = w0 * r_q * c_q;
        // Exact phasor of v_q(t) = Re{ (j tau_q / (1 + j tau_q)) A e^{j w0 t} }
        // Sine component of v_q(t) = -(tau_q / (1 + tau_q^2)) A sin(w0 t)!
        let sin_vq = -(tau_q / (1.0 + tau_q * tau_q)) * a_peak;
        // Average of v_1(t) * m(t) where v_1(t) ~ -sin(w0 t)/(w0 C A) and m(t) = m0 * (1 + k_mod * sin_vq * sin(w0 t)):
        let gamma0_ana = -(m0 * k_mod * sin_vq) / (2.0 * w0 * c_val * a_peak);

        for (i, &df) in offsets.iter().enumerate() {
            let dw = TAU * df;
            let l_fl_ana = 0.5 * (w0 * w0 * gamma0_ana * gamma0_ana) / (dw * dw * df.powf(ef));
            let l_fl_num = 10.0f64.powf(res.flicker_dbc_per_hz[i] / 10.0);
            let err = rel_err(l_fl_num, l_fl_ana);
            if i == 0 && (ef - 1.0).abs() < 1e-12 {
                eprintln!(
                    "Case B quad flicker dBc/Hz at 1 Hz: {:.2} vs Case A sym {:.2}",
                    res.flicker_dbc_per_hz[0], sym_fl_1hz
                );
                assert!(
                    res.flicker_dbc_per_hz[0] - sym_fl_1hz > 50.0,
                    "Quadrature modulation must exceed symmetric cosine at 1 Hz by >50 dB (quad={:.2}, sym={:.2})",
                    res.flicker_dbc_per_hz[0],
                    sym_fl_1hz
                );
            }
            assert!(
                err < 2e-3,
                "EF={ef} df={df}: flicker PPV {l_fl_num:.6e} vs Hajimiri-Lee {l_fl_ana:.6e} (rel={err:.3e})"
            );
        }
    }
}

fn build_ekv_lc_vco(symbolic: bool) -> (NonlinearNetlist, zym_circuit::NodeId, usize, Vec<f64>) {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let vtune = net.node("vtune");
    let vp = net.node("vp");
    let vn = net.node("vn");

    let (l_e, r_t_e, cjo_e, w_e, vdd_e, vtune_e, kf_e, ntnoi_e) = if symbolic {
        (
            ElemValue::Sym(net.param("l_val")),
            ElemValue::Sym(net.param("r_tank")),
            sym(&mut net, "cjo"),
            ElemValue::Expr(sym(&mut net, "w_mos")),
            ElemValue::Sym(net.param("vdd_val")),
            ElemValue::Sym(net.param("vtune_val")),
            ElemValue::Expr(sym(&mut net, "kf")),
            ElemValue::Expr(sym(&mut net, "ntnoi")),
        )
    } else {
        (
            ElemValue::Numeric(8.0e-9),
            ElemValue::Numeric(1.2e3),
            net.arena().rat(RegionKind::Base, 2, 1_000_000_000_000),
            ElemValue::Numeric(35.0e-6),
            ElemValue::Numeric(1.2),
            ElemValue::Numeric(0.6),
            ElemValue::Numeric(1.0e-23),
            ElemValue::Numeric(1.5),
        )
    };

    let vdd_src = net.add_vsrc(vdd, GND, vdd_e);
    net.add_vsrc(vtune, GND, vtune_e);
    net.add_inductor(vdd, vp, l_e);
    net.add_inductor(vdd, vn, l_e);
    net.add_resistor(vdd, vp, r_t_e);
    net.add_resistor(vdd, vn, r_t_e);
    net.add_capacitor(vp, GND, 1.5e-12);
    net.add_capacitor(vn, GND, 1.5e-12);

    // Reverse-biased varactor diodes: anode at vtune, cathode at vp / vn (reverse bias = VDD - Vtune).
    let is_d = net.arena().rat(RegionKind::Base, 1, 1_000_000_000_000);
    let nvt_d = net.arena().rat(RegionKind::Base, 25852, 1_000_000);
    let vj_d = net.arena().rat(RegionKind::Base, 7, 10);
    let mj_d = net.arena().rat(RegionKind::Base, 1, 2);
    let fc_d = net.arena().rat(RegionKind::Base, 1, 2);
    let tt_d = net.arena().rat(RegionKind::Base, 1, 100_000_000_000);
    net.add_diode_with_cap(vtune, vp, is_d, nvt_d, cjo_e, vj_d, mj_d, fc_d, tt_d)
        .expect("var_p");
    net.add_diode_with_cap(vtune, vn, is_d, nvt_d, cjo_e, vj_d, mj_d, fc_d, tt_d)
        .expect("var_n");

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = w_e;
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.45.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 4.0e-15.into();
    nmos.cbs = 4.0e-15.into();
    nmos.kf = kf_e;
    nmos.af = 1.0.into();
    nmos.ef = 1.15;
    nmos.ntnoi = ntnoi_e;
    net.add_ekv_mos_values(vp, vn, GND, GND, &nmos).expect("m1");
    net.add_ekv_mos_values(vn, vp, GND, GND, &nmos).expect("m2");

    let base: Vec<f64> = net
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "l_val" => 8.0e-9,
            "r_tank" => 1.2e3,
            "cjo" => 2.0e-12,
            "w_mos" => 35.0e-6,
            "vdd_val" => 1.2,
            "vtune_val" => 0.6,
            "kf" => 1.0e-23,
            "ntnoi" => 1.5,
            _ => unreachable!("param {s}"),
        })
        .collect();
    (net, vp, vdd_src, base)
}

#[test]
fn autonomous_pnoise_ekv_lc_vco_and_exact_5pt_fd_vjp() {
    let (net, vp, vdd_src, params) = build_ekv_lc_vco(true);
    let u_vp = net.net().node_unknown(vp).unwrap() as u32;
    let mut cfg = AutonomousPnoiseConfig::new(1.0e9, 7)
        .with_phase_unknown(u_vp)
        .with_supply_sources(vec![vdd_src]);
    cfg.auto.startup = AutoStartup::TransientFft {
        t_stop: Some(40.0e-9),
        n_steps: 4096,
        kick_node: Some(u_vp),
        kick_v: 20.0e-3,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("compile vco");
    let offsets = [1.0e4, 1.0e6, 1.0e7];
    let res = plan.solve_single(&params, &offsets).expect("solve vco");

    assert!(res.summary.hb.converged);
    assert!(
        res.summary.ppv_null_residual < 1e-6,
        "VCO H=7 ppv_null_residual = {:.3e}, hb_res_inf = {:.3e}, iters = {}",
        res.summary.ppv_null_residual,
        res.summary.hb.residual_inf,
        res.summary.hb.iterations
    );
    eprintln!(
        "VCO H=7: ppv_null_residual = {:.3e}, biortho_error = {:.3e}",
        res.summary.ppv_null_residual, res.summary.biortho_error
    );
    assert!(res.summary.biortho_error < 1e-12);
    assert!(res.summary.f_corner_1f3_hz > 1.0e3);
    assert!(res.summary.p_dc_w > 0.0);

    let n_src = plan.num_noise_sources();
    for oi in 0..offsets.len() {
        let row = &res.device_pn[oi * n_src..(oi + 1) * n_src];
        assert!(row.iter().all(|&v| v >= 0.0));
        let sum: f64 = row.iter().sum();
        assert!(rel_err(sum, res.pn_linear[oi]) < 1e-12);
    }

    // Joint loss combining linear L(df), dBc/Hz, FoM, and f_osc across flicker + white offsets!
    let pn_lin_cot = [1.0e10, 0.0, 1.0e14];
    let dbc_cot = [0.3, -0.7, 0.25];
    let fom_cot = [0.15, 0.85, -0.1];
    let f_osc_cot = 1.0e-9;

    let mut spectrum = vec![0.0; plan.total_unknowns()];
    let mut pn_lin = vec![0.0; offsets.len()];
    let mut dbc = vec![0.0; offsets.len()];
    let mut fom = vec![0.0; offsets.len()];
    let mut grads = vec![0.0; params.len()];

    let summary = plan
        .solve_pnoise_vjp_into(
            &params,
            &offsets,
            &pn_lin_cot,
            Some(&dbc_cot),
            Some(&fom_cot),
            f_osc_cot,
            None,
            &mut spectrum,
            &mut pn_lin,
            &mut dbc,
            &mut fom,
            &mut grads,
        )
        .expect("vjp vco");
    assert!(summary.hb.converged);

    let loss_fn = |p: &[f64]| -> f64 {
        let r = plan.solve_single(p, &offsets).unwrap();
        let mut l = f_osc_cot * r.summary.hb.f_osc_hz;
        for i in 0..offsets.len() {
            l += pn_lin_cot[i] * r.pn_linear[i]
                + dbc_cot[i] * r.dbc_per_hz[i]
                + fom_cot[i] * r.fom_db[i];
        }
        l
    };

    for (pi, name) in plan.param_names().iter().enumerate() {
        let h = params[pi].abs() * 1e-4;
        let fd = fd5(&params, pi, h, &loss_fn);
        let err = rel_err(grads[pi], fd);
        assert!(
            err < 1e-8,
            "LC VCO param '{name}': adj={} vs 5ptFD={fd} (rel={err:.3e})",
            grads[pi]
        );
    }
}

#[test]
fn autonomous_pnoise_ring_oscillator_5stage_vjp() {
    let mut net = NonlinearNetlist::new();
    let vdd_e = ElemValue::Sym(net.param("vdd_val"));
    let w_n_e = ElemValue::Expr(sym(&mut net, "w_n"));
    let kf_e = ElemValue::Expr(sym(&mut net, "kf"));
    let ntnoi_e = ElemValue::Expr(sym(&mut net, "ntnoi"));

    let vdd = net.node("vdd");
    let vdd_src = net.add_vsrc(vdd, GND, vdd_e);
    let nodes: Vec<_> = (0..5).map(|i| net.node(&format!("n{i}"))).collect();

    let mut nmos = EkvMosValues::new();
    nmos.polarity = MosPolarity::Nmos;
    nmos.w = w_n_e;
    nmos.l = 0.5e-6.into();
    nmos.kp = 2.0e-4.into();
    nmos.vto = 0.40.into();
    nmos.cox = 8.5e-3.into();
    nmos.cbd = 4.0e-15.into();
    nmos.cbs = 4.0e-15.into();
    nmos.kf = kf_e;
    nmos.ntnoi = ntnoi_e;

    let mut pmos = nmos.clone();
    pmos.polarity = MosPolarity::Pmos;
    pmos.w = 12.0e-6.into();
    pmos.kp = 1.2e-4.into();

    for i in 0..5 {
        let in_n = nodes[i];
        let out_n = nodes[(i + 1) % 5];
        net.add_ekv_mos_values(out_n, in_n, GND, GND, &nmos)
            .expect("nmos");
        net.add_ekv_mos_values(out_n, in_n, vdd, vdd, &pmos)
            .expect("pmos");
        net.add_capacitor(out_n, GND, 40.0e-15);
    }

    let u0 = net.net().node_unknown(nodes[0]).unwrap() as u32;
    let mut cfg = AutonomousPnoiseConfig::new(2.0e9, 7)
        .with_phase_unknown(u0)
        .with_supply_sources(vec![vdd_src]);
    cfg.auto.abs_tol_v = 1e-13;
    cfg.auto.abs_tol_i = 1e-15;
    cfg.auto.rel_tol_v = 1e-12;
    cfg.auto.startup = AutoStartup::TransientFft {
        t_stop: Some(8.0e-9),
        n_steps: 4096,
        kick_node: Some(u0),
        kick_v: 50.0e-3,
    };

    let plan = AutonomousPnoisePlan::compile(&net, &cfg).expect("ring compile");
    let params: Vec<f64> = plan
        .param_names()
        .iter()
        .map(|s| match s.as_str() {
            "vdd_val" => 1.8,
            "w_n" => 6.0e-6,
            "kf" => 1.0e-23,
            "ntnoi" => 1.4,
            _ => unreachable!(),
        })
        .collect();
    let offsets = [1.0e4, 1.0e6];
    let res = plan.solve_single(&params, &offsets).expect("ring solve");
    assert!(res.summary.hb.converged);
    assert!(
        res.summary.ppv_null_residual < 1e-6,
        "Ring H=7 ppv_null_residual = {:.3e}, hb_res_inf = {:.3e}, iters = {}",
        res.summary.ppv_null_residual,
        res.summary.hb.residual_inf,
        res.summary.hb.iterations
    );
    eprintln!(
        "Ring H=7: ppv_null_residual = {:.3e}, biortho_error = {:.3e}",
        res.summary.ppv_null_residual, res.summary.biortho_error
    );
    assert!(res.summary.biortho_error < 1e-11);
    let n_src = plan.num_noise_sources();
    for oi in 0..offsets.len() {
        let sum: f64 = res.device_pn[oi * n_src..(oi + 1) * n_src].iter().sum();
        assert!(rel_err(sum, res.pn_linear[oi]) < 1e-12);
    }

    let mut spectrum = vec![0.0; plan.total_unknowns()];
    let mut pn_lin = vec![0.0; offsets.len()];
    let mut dbc = vec![0.0; offsets.len()];
    let mut fom = vec![0.0; offsets.len()];
    let mut grads = vec![0.0; params.len()];
    let dbc_cot = [0.6, 0.4];
    plan.solve_pnoise_vjp_into(
        &params,
        &offsets,
        &[0.0, 0.0],
        Some(&dbc_cot),
        Some(&[0.0, 0.5]),
        0.0,
        None,
        &mut spectrum,
        &mut pn_lin,
        &mut dbc,
        &mut fom,
        &mut grads,
    )
    .expect("ring vjp");

    for (pi, name) in plan.param_names().iter().enumerate() {
        let step = if name == "ntnoi" {
            params[pi] * 1e-3
        } else {
            params[pi] * 1e-4
        };
        let fd = fd5(&params, pi, step, |p| {
            let r = plan.solve_single(p, &offsets).unwrap();
            0.6 * r.dbc_per_hz[0] + 0.4 * r.dbc_per_hz[1] + 0.5 * r.fom_db[1]
        });
        let err = rel_err(grads[pi], fd);
        assert!(
            err < 1e-8,
            "5-stage ring param '{name}': adj={} vs 5ptFD={fd} (rel={err:.3e})",
            grads[pi]
        );
    }
}
