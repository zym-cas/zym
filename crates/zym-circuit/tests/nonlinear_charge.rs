//! Charge-conserving nonlinear capacitors: conservation, AC linearization and
//! exact discrete-adjoint finite-difference parity.
//!
//! The engine represents a nonlinear capacitance as a *charge* `Q(v_1, ...,
//! v_m; p)` and differentiates the charge, never a capacitance: every
//! integrator's companion current is a linear combination of stored `Q`
//! samples. A closed voltage trajectory therefore integrates to
//! `Q(v_N) - Q(v_0)` exactly, and the discrete adjoint of that companion model
//! is exact by construction.

use zym_circuit::{
    AcPlanConfig, DcSolveConfig, Element, InitialCondition, NodeId, NonlinearDcPlan,
    NonlinearNetlist, NonlinearTransientPlan, SimdMode, TransientConfig, TransientMethod, GND,
};
use zym_core::{ExprId, RegionKind};

const VT: f64 = 0.025_852_020_4;

/// The exact `C-infinity` depletion charge the engine builds, reproduced here
/// so the finite-difference checks differentiate the same function.
fn junction_q(vd: f64, cjo: f64, vj: f64, m: f64, fc: f64) -> f64 {
    let delta = 1e-5 * vj;
    let fcvj = fc * vj;
    let u = fcvj - vd;
    let u_plus = 0.5 * (u + (u * u + delta * delta).sqrt());
    let vclamp = fcvj - u_plus;
    let z = vd - fcvj;
    let v_ex = 0.5 * (z + (z * z + delta * delta).sqrt());
    let y = vclamp / vj;
    let dep = if (m - 1.0).abs() <= 1e-12 {
        -cjo * vj * (1.0 - y).ln()
    } else {
        cjo * vj / (1.0 - m) * (1.0 - (1.0 - y).powf(1.0 - m))
    };
    let cfc = cjo * (1.0 - fc).powf(-m);
    let cfc_p = m * cjo / vj * (1.0 - fc).powf(-m - 1.0);
    dep + cfc * v_ex + 0.5 * cfc_p * v_ex * v_ex
}

/// `Q(V) = C0 (V + 0.3 V^2 + 0.1 V^2 V)` on the element's own port symbol.
fn polynomial_charge(net: &NonlinearNetlist) -> ExprId {
    let a = net.arena();
    let rk = RegionKind::Base;
    let v = a.intern_sym(rk, net.port_symbol(0));
    let v2 = a.mul(rk, &[v, v]);
    let v3 = a.mul(rk, &[v2, v]);
    let c03 = a.rat(rk, 3, 10);
    let c01 = a.rat(rk, 1, 10);
    let c0 = a.rat(rk, 1, 1_000_000_000);
    let inner = a.add(rk, &[v, a.mul(rk, &[c03, v2]), a.mul(rk, &[c01, v3])]);
    a.mul(rk, &[c0, inner])
}

fn polynomial_q(v: f64) -> f64 {
    1e-9 * (v + 0.3 * v * v + 0.1 * v * v * v)
}

/// A voltage source forcing `v(t) = sin(2 pi 1e5 t)` across a single nonlinear
/// charge, so the source branch current is exactly `-i_Q`.
fn driven_charge_plan(
    method: TransientMethod,
    add_charge: impl Fn(&mut NonlinearNetlist, NodeId, NodeId) -> usize,
) -> (NonlinearTransientPlan, usize, usize) {
    let mut net = NonlinearNetlist::new();
    let node = net.node("n");
    net.add_vsrc_sine(node, GND, 0.0, 1.0, 1.0e5, 0.0, 0.0, 0.0);
    add_charge(&mut net, node, GND);
    let branch = net
        .net()
        .elements()
        .iter()
        .find_map(|element| match element {
            Element::Vsrc { branch, .. } => Some(net.net().branch_unknown(*branch)),
            _ => None,
        })
        .expect("voltage source branch");
    let cfg = TransientConfig {
        method,
        ic: InitialCondition::Zero,
        ..Default::default()
    };
    (
        NonlinearTransientPlan::compile(&net, cfg).expect("plan"),
        node.0 as usize - 1,
        branch,
    )
}

#[test]
fn polynomial_varactor_charge_is_conserved_exactly() {
    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        let (plan, node, branch) = driven_charge_plan(method, |net, p, n| {
            let q = polynomial_charge(net);
            net.add_nonlinear_charge(p, n, &[(p, n)], q)
        });
        let n_steps = 400;
        let t_stop = 1.0 / 1.0e5; // exactly one period
        let (values, stats) = plan
            .solve_fixed_step(
                &[],
                1,
                None,
                t_stop,
                n_steps,
                &[node, branch],
                SimdMode::Off,
            )
            .expect("solve");
        assert_eq!(stats.failed, 0, "{method:?}: {stats:?}");
        let stride = n_steps + 1;
        let h = t_stop / n_steps as f64;
        let mut sum = 0.0f64;
        for step in 1..=n_steps {
            sum += h * -values[stride + step];
        }
        let endpoint = polynomial_q(values[n_steps]) - polynomial_q(values[0]);
        assert!(
            (sum - endpoint).abs() < 1e-13,
            "{method:?}: discrete integral {sum:e} vs endpoint charge {endpoint:e}"
        );
        assert!(sum.abs() < 1e-13, "{method:?}: loop integral {sum:e}");
    }
}

#[test]
fn junction_cap_charge_is_conserved_exactly() {
    let (cjo, vj, m, fc) = (10e-12, 0.7, 0.5, 0.5);
    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        let (plan, _, branch) = driven_charge_plan(method, |net, p, n| {
            net.add_junction_cap(p, n, cjo, vj, m, fc).expect("cap")
        });
        let n_steps = 500;
        let t_stop = 1.0 / 1.0e5;
        let (values, stats) = plan
            .solve_fixed_step(&[], 1, None, t_stop, n_steps, &[branch], SimdMode::Off)
            .expect("solve");
        assert_eq!(stats.failed, 0, "{method:?}: {stats:?}");
        let h = t_stop / n_steps as f64;
        let mut sum = 0.0f64;
        for step in 1..=n_steps {
            sum += h * -values[step];
        }
        assert!(sum.abs() < 1e-13, "{method:?}: loop integral {sum:e}");
        let q0 = junction_q(0.0, cjo, vj, m, fc);
        assert!(q0.abs() < 1e-20, "Q(0) must vanish, got {q0:e}");
    }
}

/// AC admittance of a bias-driven diode + junction charge.
///
/// A series bias resistor `R` sized so that the DC drop is exactly the
/// Shockley current leaves the operating point at the requested `v_bias`; the
/// AC source is then a short, so `H = Z/(R+Z)` and `Y = (1/H - 1)/R` recovers
/// the exact `g_d + jw C(V*)` of the linearized device.
#[test]
fn junction_cap_ac_linearization_matches_analytic_and_fd() {
    let (cjo, vj, m, fc) = (4e-12, 0.7, 0.333, 0.5);
    let is = 2.52e-9;
    let nvt = 1.752 * VT;
    for v_bias in [-2.0, 0.0, 0.3, 0.5, 0.9] {
        let mut net = NonlinearNetlist::new();
        let src = net.node("src");
        let node = net.node("n");
        let i_bias = is * ((v_bias / nvt).exp() - 1.0);
        let r_bias = if i_bias.abs() > 1e-14 {
            (v_bias / i_bias).abs().max(1e-3)
        } else {
            1.0e3
        };
        // v_src - v* = R * I_diode(v*) leaves the operating point exactly at
        // the requested bias.
        let v_src = v_bias + r_bias * i_bias;
        net.add_vsrc(src, GND, v_src);
        net.add_resistor(src, node, r_bias);
        net.add_diode(node, GND, is, nvt).expect("diode");
        net.add_junction_cap(node, GND, cjo, vj, m, fc)
            .expect("junction cap");
        let dc = NonlinearDcPlan::compile(&net).expect("dc plan");
        let cfg = DcSolveConfig {
            gmin: 0.0,
            ..DcSolveConfig::default()
        };
        let (sol, result) = dc
            .solve_batch(&[], 1, &cfg, SimdMode::Off)
            .expect("dc solve");
        assert!(result.all_converged(), "bias {v_bias}: {result:?}");
        let v_star = sol[1];
        assert!(
            (v_star - v_bias).abs() < 1e-6,
            "bias {v_bias}: operating point {v_star}"
        );

        let template = dc
            .compile_ac_template(AcPlanConfig::new(node, GND))
            .expect("ac template");
        let mut values = vec![0.0f64; template.value_count()];
        template
            .linearize_values_into(&sol, &[], SimdMode::Off, &mut values)
            .expect("linearize");
        let omega = 2.0 * std::f64::consts::PI * 1.0e7;
        let mut re = vec![0.0f64; 1];
        let mut im = vec![0.0f64; 1];
        template
            .ac_plan()
            .sweep_corners_into(&values, 1, &[omega], &mut re, &mut im)
            .expect("sweep");
        // H = V(node) = Z / (R + Z), Z = 1/Y  =>  Y = (1/H - 1)/R.
        let (h_re, h_im) = (re[0], im[0]);
        let den = h_re * h_re + h_im * h_im;
        let inv_re = h_re / den;
        let inv_im = -h_im / den;
        let r = r_bias;
        let y_re = (inv_re - 1.0) / r;
        let y_im = inv_im / r;

        let g_d = is / nvt * (v_star / nvt).exp();
        // Analytic capacitance from the exact SPICE charge integral, with the
        // linear continuation above Fc*Vj.
        let analytic_c = if v_star < fc * vj {
            cjo * (1.0 - v_star / vj).powf(-m)
        } else {
            cjo * (1.0 - fc).powf(-m)
                + m * cjo / vj * (1.0 - fc).powf(-m - 1.0) * (v_star - fc * vj)
        };
        // Central finite difference of the engine's own charge.
        let delta = 1e-6;
        let fd_c = (junction_q(v_star + delta, cjo, vj, m, fc)
            - junction_q(v_star - delta, cjo, vj, m, fc))
            / (2.0 * delta);
        // The reverse-bias conductance underflows to ~1e-27, so compare against
        // the admittance scale rather than a meaningless relative error.
        let y_scale = g_d.abs() + (y_im / omega).abs() * omega;
        assert!(
            (y_re - g_d).abs() <= 1e-8 * y_scale,
            "bias {v_bias}: Re(Y)={y_re:e} vs g_d={g_d:e}"
        );
        assert!(
            ((y_im / omega - analytic_c) / analytic_c).abs() < 1e-11,
            "bias {v_bias}: C={:e} vs analytic {analytic_c:e}",
            y_im / omega
        );
        assert!(
            ((y_im / omega - fd_c) / fd_c).abs() < 1e-8,
            "bias {v_bias}: C={:e} vs fd {fd_c:e}",
            y_im / omega
        );
    }
}

/// A three-terminal `Q_g(V_gs, V_gd)` transcapacitance: with both channel
/// terminals held at 0 V the gate sees `jw dQ/dV_g`, and the multi-port stamps
/// (rows at the gate, columns at the source *and* drain) must sum correctly.
#[test]
fn multi_terminal_gate_charge_ac_linearization() {
    let cox = 2e-12;
    let v_bias = 0.4;
    let mut net = NonlinearNetlist::new();
    let g = net.node("g");
    let s = net.node("s");
    let d = net.node("d");
    // Q(vgs, vgd) = cox * (vgs + 0.5 vgd + 0.1 vgs vgd)
    let q = {
        let a = net.arena();
        let rk = RegionKind::Base;
        let v0 = a.intern_sym(rk, net.port_symbol(0));
        let v1 = a.intern_sym(rk, net.port_symbol(1));
        let half = a.rat(rk, 1, 2);
        let tenth = a.rat(rk, 1, 10);
        let co = a.rat(rk, 2, 1_000_000_000_000);
        let inner = a.add(
            rk,
            &[
                v0,
                a.mul(rk, &[half, v1]),
                a.mul(rk, &[tenth, a.mul(rk, &[v0, v1])]),
            ],
        );
        a.mul(rk, &[co, inner])
    };
    net.add_vsrc(s, GND, 0.0);
    net.add_vsrc(d, GND, 0.0);
    // SPICE drives current from N+ to N-: N+=GND injects +v_bias/R into g.
    let drive = net.add_isrc(GND, g, v_bias);
    net.add_resistor(g, GND, 1.0);
    net.add_nonlinear_charge(g, GND, &[(g, s), (g, d)], q);
    let dc = NonlinearDcPlan::compile(&net).expect("dc plan");
    let (sol, result) = dc
        .solve_batch(&[], 1, &DcSolveConfig::default(), SimdMode::Off)
        .expect("dc solve");
    assert!(result.all_converged(), "{result:?}");
    assert!((sol[0] - v_bias).abs() < 1e-9, "gate {}", sol[0]);
    let template = dc
        .compile_ac_template(AcPlanConfig {
            excitation: Some(drive),
            ..AcPlanConfig::new(g, GND)
        })
        .expect("ac template");
    let mut values = vec![0.0f64; template.value_count()];
    template
        .linearize_values_into(&sol, &[], SimdMode::Off, &mut values)
        .expect("linearize");
    let omega = 1.0e7;
    let mut re = vec![0.0; 1];
    let mut im = vec![0.0; 1];
    template
        .ac_plan()
        .sweep_corners_into(&values, 1, &[omega], &mut re, &mut im)
        .expect("sweep");
    // H = V(g) = 1 / (1/R + jw C).
    let (h_re, h_im) = (re[0], im[0]);
    let den = h_re * h_re + h_im * h_im;
    let y_re = h_re / den;
    let y_im = -h_im / den;
    // dQ/dVg at (vgs, vgd) = (v, v): cox*(1 + 0.5 + 0.2 v).
    let c = cox * (1.5 + 0.2 * v_bias);
    assert!((y_re - 1.0).abs() < 1e-8, "Re(Y)={y_re}");
    assert!(
        ((y_im / omega - c) / c).abs() < 1e-8,
        "C={:e} vs analytic {c:e}",
        y_im / omega
    );
}

// ----------------------------------------------------------------------
// Exact discrete adjoint: finite-difference parity and SIMD parity
// ----------------------------------------------------------------------

/// Half-wave rectifier with a full diode capacitance model:
/// `sin -> R -> out -> D(Is, nVt) + Q_depl(Cjo, Vj, M) + Q_diff(TT)`.
fn rectifier_plan(
    method: TransientMethod,
    ic: InitialCondition,
    cfg_tight: bool,
) -> (NonlinearTransientPlan, usize) {
    let mut net = NonlinearNetlist::new();
    let vin = net.node("vin");
    let out = net.node("out");
    let p_r = net.param("R");
    let p_cjo = net.param("Cjo");
    let p_vj = net.param("Vj");
    let p_m = net.param("M");
    let p_is = net.param("Is");
    let p_tt = net.param("TT");
    net.add_vsrc_sine(vin, GND, 0.3, 1.2, 1.0e6, 0.0, 0.0, 0.0);
    net.add_resistor(vin, out, p_r);
    net.add_diode_with_cap(out, GND, p_is, 1.0 * VT, p_cjo, p_vj, p_m, 0.5, p_tt)
        .expect("diode with cap");
    let base = rectifier_params();
    let mut corners = vec![0.0f64; net.param_count()];
    for (i, name) in net.param_names().iter().enumerate() {
        corners[i] = base
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, v)| v)
            .unwrap_or(1.0);
    }
    let _ = corners;
    let mut cfg = TransientConfig {
        method,
        ic,
        max_newton_iters: 80,
        ..Default::default()
    };
    if cfg_tight {
        cfg.abs_tol_v = 1e-13;
        cfg.rel_tol_v = 1e-13;
        cfg.abs_tol_i = 1e-15;
    }
    (
        NonlinearTransientPlan::compile(&net, cfg).expect("plan"),
        out.0 as usize - 1,
    )
}

fn rectifier_params() -> Vec<(&'static str, f64)> {
    vec![
        ("R", 100.0),
        ("Cjo", 5e-12),
        ("Vj", 0.7),
        ("M", 0.5),
        ("Is", 1e-12),
        ("TT", 5e-9),
    ]
}

fn corner_from(plan: &NonlinearTransientPlan, values: &[(&str, f64)]) -> Vec<f64> {
    let mut out = vec![0.0f64; plan.param_names().len()];
    for &(name, value) in values {
        let index = plan
            .param_names()
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| panic!("parameter {name} missing"));
        out[index] = value;
    }
    out
}

fn mse(loss: &[f64]) -> f64 {
    loss[0]
}

#[test]
fn charge_adjoint_fd_parity_all_methods_and_ics() {
    let n_steps = 48usize;
    let t_stop = 1.6e-6; // 8 periods of 200 kHz-ish drive at 1 MHz
    for method in [
        TransientMethod::BackwardEuler,
        TransientMethod::Trapezoidal,
        TransientMethod::Bdf2,
    ] {
        // Build once to learn the unknown count for an explicit IC.
        let (probe_plan, _) = rectifier_plan(method, InitialCondition::Zero, true);
        let n_unknowns = probe_plan.unknowns();
        let ics = [
            InitialCondition::Zero,
            InitialCondition::Explicit(vec![0.05; n_unknowns]),
            InitialCondition::DcOp,
        ];
        for ic in ics {
            let (plan, probe) = rectifier_plan(method, ic.clone(), true);
            let base = corner_from(&plan, &rectifier_params());
            let target_params = corner_from(
                &plan,
                &[
                    ("R", 140.0),
                    ("Cjo", 6e-12),
                    ("Vj", 0.65),
                    ("M", 0.42),
                    ("Is", 1.4e-12),
                    ("TT", 7e-9),
                ],
            );
            let cfg = plan.config().clone();
            let stride = n_steps + 1;
            let target = plan
                .solve_fixed_step(
                    &target_params,
                    1,
                    None,
                    t_stop,
                    n_steps,
                    &[probe],
                    SimdMode::Off,
                )
                .expect("target")
                .0;
            let mut loss = vec![0.0f64; 1];
            let mut probes = vec![0.0f64; stride];
            let mut grads = vec![0.0f64; plan.param_count()];
            plan.solve_fixed_step_mse_vjp_into(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &target,
                &mut loss,
                &mut probes,
                &mut grads,
                &cfg,
                SimdMode::Off,
            )
            .expect("mse vjp");
            // The fused loss must equal the manual MSE of the returned probes.
            let mut manual = 0.0f64;
            for (p, t) in probes.iter().zip(target.iter()) {
                manual += (p - t) * (p - t);
            }
            manual /= stride as f64;
            assert!(
                (mse(&loss) - manual).abs() < 1e-12,
                "{method:?}/{ic:?}: loss {} vs manual {manual}",
                loss[0]
            );

            // Manual cotangent -> plain VJP must reproduce the same gradient.
            let mut dloss = vec![0.0f64; stride];
            for (k, (p, t)) in probes.iter().zip(target.iter()).enumerate() {
                dloss[k] = 2.0 * (p - t) / stride as f64;
            }
            let mut probes2 = vec![0.0f64; stride];
            let mut grads2 = vec![0.0f64; plan.param_count()];
            plan.solve_fixed_step_vjp_into(
                &base,
                t_stop,
                n_steps,
                &[probe],
                &dloss,
                &mut probes2,
                &mut grads2,
                &cfg,
                SimdMode::Off,
            )
            .expect("vjp");
            for (i, (a, b)) in grads.iter().zip(grads2.iter()).enumerate() {
                let scale = grads.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-12);
                assert!(
                    (a - b).abs() <= 1e-12 * scale,
                    "{method:?}/{ic:?} p{i}: mse {a:e} vs vjp {b:e}"
                );
            }

            // Central finite differences of the forward MSE.
            let scale = grads.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-12);
            for (i, &p) in base.iter().enumerate() {
                let delta: f64 = 1e-4;
                let mut plus = base.clone();
                let mut minus = base.clone();
                plus[i] = p * delta.exp();
                minus[i] = p * (-delta).exp();
                let mut lp = vec![0.0f64; 1];
                let mut pp = vec![0.0f64; stride];
                let mut gg = vec![0.0f64; plan.param_count()];
                plan.solve_fixed_step_mse_vjp_into(
                    &plus,
                    t_stop,
                    n_steps,
                    &[probe],
                    &target,
                    &mut lp,
                    &mut pp,
                    &mut gg,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("plus");
                let mut lm = vec![0.0f64; 1];
                let mut pm = vec![0.0f64; stride];
                plan.solve_fixed_step_mse_vjp_into(
                    &minus,
                    t_stop,
                    n_steps,
                    &[probe],
                    &target,
                    &mut lm,
                    &mut pm,
                    &mut gg,
                    &cfg,
                    SimdMode::Off,
                )
                .expect("minus");
                let fd = (lp[0] - lm[0]) / (2.0 * delta) / p;
                let err = (grads[i] - fd).abs();
                assert!(
                    err <= 1e-8 * fd.abs().max(scale),
                    "{method:?}/{ic:?} p{i} ({:?}): vjp {:.10e} fd {:.10e} err {err:.2e}",
                    plan.param_names()[i],
                    grads[i],
                    fd
                );
            }
        }
    }
}

/// CMOS inverter with multi-terminal Meyer-style gate charges:
/// the `n = 0` (DcOp) charge adjoint term `eta_0` is non-zero here because the
/// gate charges depend on the operating point and on `C_ox`.
#[test]
fn mos_gate_charge_adjoint_fd_parity_with_dc_op() {
    let mut net = NonlinearNetlist::new();
    let vdd = net.node("vdd");
    let input = net.node("in");
    let out = net.node("out");
    let p_bn = net.param("beta_n");
    let p_bp = net.param("beta_p");
    let p_cox = net.param("Cox");
    net.add_vsrc(vdd, GND, 1.2);
    net.add_vsrc_sine(input, GND, 0.6, 0.4, 1.0e7, 0.0, 0.0, 0.0);
    net.add_capacitor(out, GND, 10e-15);
    net.add_mosfet_smooth(out, input, GND, p_bn, 0.4, 0.02, 1e-3)
        .expect("nmos");
    net.add_pmos_smooth(out, input, vdd, p_bp, 0.45, 0.02, 1e-3)
        .expect("pmos");
    net.add_gate_charge(input, GND, out, p_cox, 0.05)
        .expect("nmos gate charge");
    net.add_gate_charge(input, vdd, out, p_cox, 0.05)
        .expect("pmos gate charge");
    let base = [1e-3f64, 5e-4, 2e-12];
    let target_params = [0.8e-3, 6.5e-4, 3e-12];
    let cfg = TransientConfig {
        method: TransientMethod::Trapezoidal,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    assert_eq!(plan.param_count(), 3);
    let probe = out.0 as usize - 1;
    let n_steps = 64usize;
    let t_stop = 6.4e-9; // a few inverter delays
    let stride = n_steps + 1;
    let target = plan
        .solve_fixed_step(
            &corner_from(
                &plan,
                &[
                    ("beta_n", target_params[0]),
                    ("beta_p", target_params[1]),
                    ("Cox", target_params[2]),
                ],
            ),
            1,
            None,
            t_stop,
            n_steps,
            &[probe],
            SimdMode::Off,
        )
        .expect("target")
        .0;
    let mut loss = vec![0.0; 1];
    let mut probes = vec![0.0; stride];
    let mut grads = vec![0.0; 3];
    plan.solve_fixed_step_mse_vjp_into(
        &base,
        t_stop,
        n_steps,
        &[probe],
        &target,
        &mut loss,
        &mut probes,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("vjp");
    assert!(grads.iter().all(|g| g.is_finite()), "{grads:?}");
    let scale = grads.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-15);
    for i in 0..3 {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = base[i] * delta.exp();
        minus[i] = base[i] * (-delta).exp();
        let mut lp = vec![0.0; 1];
        let mut pp = vec![0.0; stride];
        let mut gg = vec![0.0; 3];
        plan.solve_fixed_step_mse_vjp_into(
            &plus,
            t_stop,
            n_steps,
            &[probe],
            &target,
            &mut lp,
            &mut pp,
            &mut gg,
            &cfg,
            SimdMode::Off,
        )
        .expect("plus");
        let mut lm = vec![0.0; 1];
        let mut pm = vec![0.0; stride];
        plan.solve_fixed_step_mse_vjp_into(
            &minus,
            t_stop,
            n_steps,
            &[probe],
            &target,
            &mut lm,
            &mut pm,
            &mut gg,
            &cfg,
            SimdMode::Off,
        )
        .expect("minus");
        let fd = (lp[0] - lm[0]) / (2.0 * delta) / base[i];
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 1e-8 * fd.abs().max(scale),
            "p{i}: vjp {:.10e} fd {:.10e} err {err:.2e}",
            grads[i],
            fd
        );
    }
}

/// Varactor-tuned resonant tank: `R`, `L`, `C0` and the quadratic charge
/// coefficient `alpha` all enter through different adjoint paths.
#[test]
fn varactor_tank_adjoint_fd_parity() {
    let mut net = NonlinearNetlist::new();
    let src = net.node("src");
    let out = net.node("out");
    let p_r = net.param("R");
    let p_l = net.param("L");
    let p_c0 = net.param("C0");
    let p_a = net.param("alpha");
    net.add_vsrc_sine(src, GND, 0.0, 0.35, 1.0e7, 0.0, 0.0, 0.0);
    net.add_resistor(src, out, p_r);
    net.add_inductor(out, GND, p_l);
    let q = {
        let a = net.arena();
        let rk = RegionKind::Base;
        let v = a.intern_sym(rk, net.port_symbol(0));
        let c0 = a.intern_sym(rk, p_c0);
        let alpha = a.intern_sym(rk, p_a);
        let v2 = a.mul(rk, &[v, v]);
        a.mul(rk, &[c0, a.add(rk, &[v, a.mul(rk, &[alpha, v2])])])
    };
    net.add_nonlinear_charge(out, GND, &[(out, GND)], q);
    let base = [20.0f64, 50e-9, 2e-12, 0.25];
    let target = [26.0f64, 46e-9, 2.3e-12, 0.32];
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let plan = NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan");
    assert_eq!(plan.param_count(), 4);
    let probe = out.0 as usize - 1;
    let n_steps = 96usize;
    let t_stop = 9.6e-8;
    let stride = n_steps + 1;
    let tgt = plan
        .solve_fixed_step(&target, 1, None, t_stop, n_steps, &[probe], SimdMode::Off)
        .expect("target")
        .0;
    let mut loss = vec![0.0; 1];
    let mut probes = vec![0.0; stride];
    let mut grads = vec![0.0; 4];
    plan.solve_fixed_step_mse_vjp_into(
        &base,
        t_stop,
        n_steps,
        &[probe],
        &tgt,
        &mut loss,
        &mut probes,
        &mut grads,
        &cfg,
        SimdMode::Off,
    )
    .expect("vjp");
    assert!(grads.iter().all(|g| g.is_finite()), "{grads:?}");
    let scale = grads.iter().fold(0.0f64, |m, g| m.max(g.abs())).max(1e-15);
    for i in 0..4 {
        let delta: f64 = 1e-4;
        let mut plus = base;
        let mut minus = base;
        plus[i] = base[i] * delta.exp();
        minus[i] = base[i] * (-delta).exp();
        let mut lp = vec![0.0; 1];
        let mut pp = vec![0.0; stride];
        let mut gg = vec![0.0; 4];
        plan.solve_fixed_step_mse_vjp_into(
            &plus,
            t_stop,
            n_steps,
            &[probe],
            &tgt,
            &mut lp,
            &mut pp,
            &mut gg,
            &cfg,
            SimdMode::Off,
        )
        .expect("plus");
        let mut lm = vec![0.0; 1];
        let mut pm = vec![0.0; stride];
        plan.solve_fixed_step_mse_vjp_into(
            &minus,
            t_stop,
            n_steps,
            &[probe],
            &tgt,
            &mut lm,
            &mut pm,
            &mut gg,
            &cfg,
            SimdMode::Off,
        )
        .expect("minus");
        let fd = (lp[0] - lm[0]) / (2.0 * delta) / base[i];
        let err = (grads[i] - fd).abs();
        assert!(
            err <= 1e-8 * fd.abs().max(scale),
            "p{i}: vjp {:.10e} fd {:.10e} err {err:.2e}",
            grads[i],
            fd
        );
    }
}

/// Odd corner counts exercise every partial-lane path of the `W = 4` and
/// `W = 8` charge kernels; all backends must agree to `< 1e-10`.
#[test]
fn charge_adjoint_simd_parity_odd_corners() {
    let cfg = TransientConfig {
        method: TransientMethod::Bdf2,
        ic: InitialCondition::DcOp,
        max_newton_iters: 80,
        abs_tol_v: 1e-13,
        rel_tol_v: 1e-13,
        abs_tol_i: 1e-15,
        ..Default::default()
    };
    let (plan, probe) = {
        let mut net = NonlinearNetlist::new();
        let vin = net.node("vin");
        let out = net.node("out");
        let p_r = net.param("R");
        let p_cjo = net.param("Cjo");
        let p_vj = net.param("Vj");
        let p_m = net.param("M");
        let p_is = net.param("Is");
        let p_tt = net.param("TT");
        net.add_vsrc_sine(vin, GND, 0.3, 1.2, 1.0e6, 0.0, 0.0, 0.0);
        net.add_resistor(vin, out, p_r);
        net.add_diode_with_cap(out, GND, p_is, 1.0 * VT, p_cjo, p_vj, p_m, 0.5, p_tt)
            .expect("diode with cap");
        (
            NonlinearTransientPlan::compile(&net, cfg.clone()).expect("plan"),
            out.0 as usize - 1,
        )
    };
    let n_params = plan.param_count();
    let n_steps = 24usize;
    let t_stop = 8e-7;
    let stride = n_steps + 1;
    let base_single = corner_from(&plan, &rectifier_params());
    let target_single = corner_from(
        &plan,
        &[
            ("R", 140.0),
            ("Cjo", 6e-12),
            ("Vj", 0.65),
            ("M", 0.42),
            ("Is", 1.4e-12),
            ("TT", 7e-9),
        ],
    );
    for n_corners in [1usize, 3, 7, 8, 9, 17] {
        let mut corners = Vec::with_capacity(n_corners * n_params);
        let mut targets_corners = Vec::with_capacity(n_corners * n_params);
        for k in 0..n_corners {
            let s = 1.0 + 0.05 * k as f64;
            for i in 0..n_params {
                corners.push(base_single[i] * s);
                targets_corners.push(target_single[i] * (2.0 - s));
            }
        }
        let target = plan
            .solve_fixed_step(
                &targets_corners,
                n_corners,
                None,
                t_stop,
                n_steps,
                &[probe],
                SimdMode::Off,
            )
            .expect("target")
            .0;
        let mut scalar_grads = vec![0.0f64; n_corners * n_params];
        let mut scalar_loss = vec![0.0f64; n_corners];
        let mut probes = vec![0.0f64; n_corners * stride];
        plan.solve_fixed_step_mse_vjp_into(
            &corners,
            t_stop,
            n_steps,
            &[probe],
            &target,
            &mut scalar_loss,
            &mut probes,
            &mut scalar_grads,
            &cfg,
            SimdMode::Off,
        )
        .expect("scalar");
        for mode in [SimdMode::Avx2, SimdMode::Avx512, SimdMode::Auto] {
            if !mode.is_available() {
                continue;
            }
            let mut grads = vec![0.0f64; n_corners * n_params];
            let mut loss = vec![0.0f64; n_corners];
            let mut p2 = vec![0.0f64; n_corners * stride];
            plan.solve_fixed_step_mse_vjp_into(
                &corners,
                t_stop,
                n_steps,
                &[probe],
                &target,
                &mut loss,
                &mut p2,
                &mut grads,
                &cfg,
                mode,
            )
            .expect("simd");
            let scale = scalar_grads
                .iter()
                .fold(0.0f64, |m, g| m.max(g.abs()))
                .max(1e-12);
            for (a, b) in scalar_grads.iter().zip(grads.iter()) {
                assert!(
                    (a - b).abs() <= 1e-10 * scale,
                    "{n_corners} corners {mode:?}: {a:e} vs {b:e}"
                );
            }
            for (a, b) in scalar_loss.iter().zip(loss.iter()) {
                assert!(
                    (a - b).abs() <= 1e-10 * a.abs().max(1e-30),
                    "{n_corners} corners {mode:?} loss: {a:e} vs {b:e}"
                );
            }
        }
    }
}
