"""Batch C13 Python end-to-end verification: HB-PAC, Autonomous PSS, SPICE & SciPy L-BFGS-B VCO sizing."""

import time
import numpy as np
from scipy.optimize import minimize

import zym


def test_spice_hbpac_and_pss_directives():
    pac_deck = """\
* Diode mixer with .hbpac
Vlo nlo 0 SIN(0.35 0.35 10MEG)
Rlo nlo mid 50
Vrf nrf 0 0.0
Rrf nrf mid 1k
D1 mid nif DMOD
Rl nif 0 500
Cif nif 0 10p
.model DMOD D(IS=1e-10 CJO=0.5p TT=100p)
.hbpac 10MEG 5 lin 16 1MEG 3MEG src=Vrf sb=0
.end
"""
    ckt_pac = zym.parse_spice(pac_deck)
    analyses = ckt_pac.analyses()
    assert any(isinstance(a, tuple) and a[0] == "hbpac" for a in analyses)
    u_if = ckt_pac.node_id("nif") - 1
    pac = ckt_pac.compile_hb_pac_plan([u_if])
    assert pac.harmonics == 5
    re, im = pac.solve_pac([], np.array([1.0e6, 2.0e6]))
    g_down = zym.conversion_gain(re, im, pac.num_probes, pac.harmonics, 0, 0, -1)
    assert np.hypot(*g_down) > 1e-3

    vco_deck = """\
* Differential LC VCO with .pss
Vdd vdd 0 1.2
L1 vdd vp 10n
L2 vdd vn 10n
Rp1 vdd vp 1.5k
Rp2 vdd vn 1.5k
Cp1 vp 0 2.0p
Cp2 vn 0 2.0p
M1 vp vn 0 0 NMOS W=35u L=0.5u
M2 vn vp 0 0 NMOS W=35u L=0.5u
.model NMOS NMOS(VTO=0.45 KP=2e-4)
.pss 1G 5 phase=vp
.end
"""
    ckt_vco = zym.parse_spice(vco_deck)
    assert any(isinstance(a, tuple) and a[0] == "pss" for a in ckt_vco.analyses())
    u_vp = ckt_vco.node_id("vp") - 1
    pss = ckt_vco.compile_autonomous_hb_plan(
        t_stop=40e-9, n_steps=4096, kick_node=u_vp, kick_v=20e-3
    )
    res = pss.solve_single([])
    assert res["converged"]
    assert res["residual_inf"] < 1e-11
    assert 0.8e9 < res["f_osc_hz"] < 1.3e9


def test_hb_pac_conversion_gain_and_coupled_vjp():
    net = zym.NonlinearNetlist()
    n_lo = net.node("n_lo")
    n_bias = net.node("n_bias")
    n_mid = net.node("n_mid")
    n_rf = net.node("n_rf")
    n_if = net.node("n_if")

    net.add_vsrc(n_bias, 0, "v_bias")
    net.add_vsrc_sine_expr(n_lo, n_bias, 0.0, "v_lo", 10.0e6)
    net.add_resistor(n_lo, n_mid, 50.0)
    rf_src = net.add_vsrc(n_rf, 0, 0.0)
    net.add_resistor(n_rf, n_mid, 1000.0)
    net.add_diode_with_cap(n_mid, n_if, "is", 0.025852, 0.5e-12, 0.7, 0.5, 0.5, 1e-10)
    net.add_resistor(n_if, 0, "r_s")
    net.add_capacitor(n_if, 0, "c_if")

    u_if = n_if - 1
    pac = net.compile_hb_pac_plan(
        10.0e6, 5, [u_if], input_source=rf_src, abs_tol_v=1e-13, rel_tol_v=1e-13, abs_tol_i=1e-14
    )
    names = pac.param_names
    p0 = {
        "r_s": 500.0,
        "c_if": 10.0e-12,
        "is": 1.0e-10,
        "v_lo": 0.35,
        "v_bias": 0.35,
    }
    base = np.array([p0[n] for n in names], dtype=np.float64)
    freqs = np.array([11.0e6], dtype=np.float64)
    k = pac.spectrum_len
    re = np.zeros(k, dtype=np.float64)
    im = np.zeros(k, dtype=np.float64)
    pac.solve_pac_into(base, freqs, re, im)

    h = pac.harmonics
    sb_m1 = h - 1
    hd_re, hd_im = zym.conversion_gain(re, im, 1, h, 0, 0, -1)
    assert np.hypot(hd_re, hd_im) > 1e-3

    cot_re = np.zeros(k, dtype=np.float64)
    cot_im = np.zeros(k, dtype=np.float64)
    cot_re[sb_m1] = 2.0 * hd_re
    cot_im[sb_m1] = 2.0 * hd_im
    re_vjp = np.zeros(k, dtype=np.float64)
    im_vjp = np.zeros(k, dtype=np.float64)
    grads = np.zeros(len(names), dtype=np.float64)
    pac.solve_pac_vjp_into(base, freqs, cot_re, cot_im, re_vjp, im_vjp, grads)

    def eval_loss(p):
        r, i_ = pac.solve_pac(p, freqs)
        gr, gi = zym.conversion_gain(r, i_, 1, h, 0, 0, -1)
        return gr * gr + gi * gi

    for idx, name in enumerate(names):
        step = abs(base[idx]) * 1e-4
        fd_vals = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            pp = base.copy()
            pp[idx] += mult * step
            fd_vals.append(eval_loss(pp))
        fd = (fd_vals[0] - 8.0 * fd_vals[1] + 8.0 * fd_vals[2] - fd_vals[3]) / (12.0 * step)
        rel = abs(grads[idx] - fd) / max(abs(grads[idx]), abs(fd))
        assert rel < 1e-7, f"param {name}: adj={grads[idx]:.8e} fd5={fd:.8e} rel={rel:.3e}"


def test_scipy_lbfgsb_vco_frequency_and_swing_sizing():
    net = zym.NonlinearNetlist()
    n_vdd = net.node("vdd")
    n_tune = net.node("v_tune")
    n_vp = net.node("vp")
    n_vn = net.node("vn")

    net.add_vsrc(n_vdd, 0, 1.2)
    net.add_vsrc(n_tune, 0, 0.6)
    net.add_inductor(n_vdd, n_vp, "l_val")
    net.add_inductor(n_vdd, n_vn, "l_val")
    net.add_resistor(n_vdd, n_vp, 1.5e3)
    net.add_resistor(n_vdd, n_vn, 1.5e3)
    net.add_capacitor(n_vp, 0, 1.0e-12)
    net.add_capacitor(n_vn, 0, 1.0e-12)
    net.add_junction_cap(n_tune, n_vp, "cjo", 0.7, 0.5, 0.5)
    net.add_junction_cap(n_tune, n_vn, "cjo", 0.7, 0.5, 0.5)

    kw = dict(w="w_val", l=0.5e-6, kp=2.0e-4, vto=0.45, cox=8.5e-3, cbd=2e-15, cbs=2e-15)
    net.add_ekv_mos(n_vp, n_vn, 0, 0, **kw)
    net.add_ekv_mos(n_vn, n_vp, 0, 0, **kw)

    u_vp = n_vp - 1
    cold = net.compile_autonomous_hb_plan(
        1.0e9, 5, phase_unknown=u_vp, t_stop=40e-9, n_steps=4096, kick_node=u_vp, kick_v=20e-3
    )
    names = cold.param_names
    p_init_map = {"l_val": 10.0e-9, "cjo": 1.5e-12, "w_val": 35.0e-6}
    p_init = np.array([p_init_map[n] for n in names], dtype=np.float64)
    seed = cold.solve_single(p_init)
    assert seed["converged"]

    warm = net.compile_autonomous_hb_plan(
        seed["f_osc_hz"], 5, phase_unknown=u_vp, f0_guess=seed["f_osc_hz"], x_init=seed["spectrum"]
    )
    f_target = 1.15e9
    amp2_target = 1.44**2  # interior target ~1.44 V fundamental amplitude on vp
    idx_c1 = u_vp * warm.spectrum_len + 1
    idx_s1 = u_vp * warm.spectrum_len + 2

    spec = np.zeros(warm.total_unknowns, dtype=np.float64)
    grads = np.zeros(len(names), dtype=np.float64)
    x_bar = np.zeros(warm.total_unknowns, dtype=np.float64)

    def obj_and_grad(u):
        p = p_init * np.exp(u)
        summary = warm.solve_freq_grad_into(p, spec, grads)
        assert summary["converged"]
        c1, s1 = spec[idx_c1], spec[idx_s1]
        amp2 = c1 * c1 + s1 * s1
        df = (summary["f_osc_hz"] - f_target) / f_target
        da = (amp2 - amp2_target) / amp2_target
        loss = 0.5 * (df * df + 0.25 * da * da)

        x_bar.fill(0.0)
        d_da = 0.25 * da / amp2_target
        x_bar[idx_c1] = d_da * 2.0 * c1
        x_bar[idx_s1] = d_da * 2.0 * s1
        f_bar = df / f_target
        warm.solve_vjp_into(p, x_bar, f_bar, spec, grads)
        return float(loss), grads * p

    t0 = time.perf_counter()
    opt = minimize(
        obj_and_grad,
        np.zeros(len(names)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.7, 0.7)] * len(names),
        options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 30},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert opt.success
    assert opt.nit < 15, f"L-BFGS-B took {opt.nit} iterations"
    p_opt = p_init * np.exp(opt.x)
    fin = cold.solve_single(p_opt)
    assert fin["converged"]
    f_err = abs(fin["f_osc_hz"] - f_target) / f_target
    print(f"\nSciPy L-BFGS-B VCO sizing: {opt.nit} iters in {elapsed_ms:.2f} ms, f_osc={fin['f_osc_hz']*1e-9:.6f} GHz (rel err={f_err:.2e})")
    assert f_err < 1e-6, f"freq rel err {f_err:.3e}"
