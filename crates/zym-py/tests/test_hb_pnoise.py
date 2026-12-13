"""Batch C13+ Python end-to-end verification: HB-PNOISE, Autonomous PPV Phase Noise & SciPy VCO optimization."""

import subprocess
import sys
import time
import numpy as np
from scipy.optimize import minimize

import zym


def test_spice_pnoise_directive_and_driven_lti():
    deck = """\
* Passive mixer with .pnoise
Vlo nlo nbias SIN(0 0.35 10MEG)
Vbias nbias 0 0.35
Rlo nlo mid 50
Vrf nrf 0 0.0
Rrf nrf mid 1k
D1 mid nif DMOD
Rl nif 0 500
Cif nif 0 10p
.model DMOD D(IS=1e-10 CJO=0.5p TT=100p)
.hb 10MEG 5
.pnoise V(nif) dec 4 100k 2MEG src=Vrf rs=1k insb=-1 imgsb=1
.end
"""
    ckt = zym.parse_spice(deck)
    analyses = ckt.analyses()
    assert any(isinstance(a, tuple) and a[0] == "pnoise" for a in analyses)
    freqs = ckt.pnoise_frequencies()
    assert freqs is not None and len(freqs) > 0

    pn = ckt.compile_hb_pnoise_plan()
    res = pn.solve_single([], np.asarray(freqs, dtype=np.float64))
    assert np.all(np.isfinite(res["out_psd"]))
    assert np.all(np.asarray(res["out_psd"]) > 0.0)
    assert np.all(np.isfinite(res["nf_ssb_db"]))
    assert np.all(np.isfinite(res["nf_dsb_db"]))
    assert len(res["device_names"]) == pn.num_noise_sources


def test_hb_pnoise_mixer_nf_and_vjp():
    net = zym.NonlinearNetlist()
    f_lo = 10.0e6
    n_lo = net.node("n_lo")
    n_bias = net.node("n_bias")
    n_gate = net.node("n_gate")
    n_rf = net.node("n_rf")
    n_drain = net.node("n_drain")
    n_if = net.node("n_if")

    net.add_vsrc(n_bias, 0, "v_bias")
    net.add_vsrc_sine_expr(n_lo, n_bias, 0.0, "v_lo", f_lo)
    net.add_resistor(n_lo, n_gate, 50.0)

    rf_src = net.add_vsrc(n_rf, 0, 0.35)
    net.add_resistor(n_rf, n_drain, 50.0)
    net.add_capacitor(n_drain, 0, 5.0e-12)

    net.add_ekv_mos(
        n_drain,
        n_gate,
        0,
        0,
        w="w_mos",
        l=0.5e-6,
        kp=2.0e-4,
        vto=0.45,
        cox=8.5e-3,
        cbd=4.0e-15,
        cbs=4.0e-15,
        kf="kf",
        af=1.0,
        ef=1.2,
        ntnoi="ntnoi",
    )
    net.add_diode_with_cap(n_drain, n_if, 1.0e-10, 0.025852, 4.0e-13, 0.7, 0.5, 0.5, 1.0e-10)
    net.add_resistor(n_if, 0, "r_s")
    net.add_capacitor(n_if, 0, "c_if")

    plan = net.compile_hb_pnoise_plan(
        f_lo,
        5,
        n_if,
        0,
        input_source=rf_src,
        input_sideband=-1,
        image_sideband=1,
        r_source=50.0,
        abs_tol_v=1e-13,
        rel_tol_v=1e-13,
        abs_tol_i=1e-15,
    )
    p0 = {
        "r_s": 500.0,
        "c_if": 20.0e-12,
        "w_mos": 25.0e-6,
        "v_lo": 0.30,
        "v_bias": 0.60,
        "kf": 2.0e-23,
        "ntnoi": 1.5,
    }
    names = plan.param_names
    base = np.array([p0[n] for n in names], dtype=np.float64)
    freqs = np.array([1.0e5, 8.0e5, 2.5e6], dtype=np.float64)

    res = plan.solve_single(base, freqs)
    assert len(res["device_names"]) == plan.num_noise_sources
    dev_psd = np.asarray(res["device_psd"]).reshape(len(freqs), plan.num_noise_sources)
    assert np.allclose(dev_psd.sum(axis=1), res["out_psd"], rtol=1e-12)

    out_psd_buf = np.zeros_like(freqs)
    out_ssb_buf = np.zeros_like(freqs)
    out_dsb_buf = np.zeros_like(freqs)
    rms_buf = plan.solve_pnoise_into(
        base,
        freqs,
        out_psd_buf,
        out_nf_ssb_db=out_ssb_buf,
        out_nf_dsb_db=out_dsb_buf,
    )
    assert abs(rms_buf - res["out_rms"]) / res["out_rms"] < 1e-13

    psd_cot = np.array([0.7, 1.2, 0.8], dtype=np.float64)
    ssb_cot = np.array([0.3, -0.5, 0.9], dtype=np.float64)
    dsb_cot = np.array([0.2, 0.4, -0.25], dtype=np.float64)
    rms_cot = 0.65
    grads = np.zeros(len(names), dtype=np.float64)
    plan.solve_pnoise_vjp_into(
        base,
        freqs,
        psd_cot,
        out_psd_buf,
        grads,
        rms_cot=rms_cot,
        nf_ssb_db_cot=ssb_cot,
        nf_dsb_db_cot=dsb_cot,
        out_nf_ssb_db=out_ssb_buf,
        out_nf_dsb_db=out_dsb_buf,
    )

    def eval_loss(p):
        r = plan.solve_single(p, freqs)
        return float(
            rms_cot * r["out_rms"]
            + np.dot(psd_cot, r["out_psd"])
            + np.dot(ssb_cot, r["nf_ssb_db"])
            + np.dot(dsb_cot, r["nf_dsb_db"])
        )

    for idx, name in enumerate(names):
        step = abs(base[idx]) * 1e-4
        vals = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            pp = base.copy()
            pp[idx] += mult * step
            vals.append(eval_loss(pp))
        fd5 = (vals[0] - 8.0 * vals[1] + 8.0 * vals[2] - vals[3]) / (12.0 * step)
        rel = abs(grads[idx] - fd5) / max(abs(grads[idx]), abs(fd5), 1e-30)
        assert rel < 1e-7, f"mixer param {name}: adj={grads[idx]:.8e} fd5={fd5:.8e} rel={rel:.3e}"


def test_autonomous_pnoise_vco_sweep_and_vjp():
    net = zym.NonlinearNetlist()
    vdd = net.node("vdd")
    vtune = net.node("vtune")
    vp = net.node("vp")
    vn = net.node("vn")

    vdd_src = net.add_vsrc(vdd, 0, "vdd_val")
    net.add_vsrc(vtune, 0, "vtune_val")
    net.add_inductor(vdd, vp, "l_val")
    net.add_inductor(vdd, vn, "l_val")
    net.add_resistor(vdd, vp, "r_tank")
    net.add_resistor(vdd, vn, "r_tank")
    net.add_capacitor(vp, 0, 1.5e-12)
    net.add_capacitor(vn, 0, 1.5e-12)
    net.add_junction_cap(vtune, vp, "cjo", 0.7, 0.5, 0.5)
    net.add_junction_cap(vtune, vn, "cjo", 0.7, 0.5, 0.5)

    kw = dict(
        w="w_mos",
        l=0.5e-6,
        kp=2.0e-4,
        vto=0.45,
        cox=8.5e-3,
        cbd=4.0e-15,
        cbs=4.0e-15,
        kf="kf",
        af=1.0,
        ef=1.15,
        ntnoi="ntnoi",
    )
    net.add_ekv_mos(vp, vn, 0, 0, **kw)
    net.add_ekv_mos(vn, vp, 0, 0, **kw)

    u_vp = vp - 1
    plan = net.compile_autonomous_pnoise_plan(
        1.0e9,
        7,
        phase_unknown=u_vp,
        t_stop=40.0e-9,
        n_steps=4096,
        kick_node=u_vp,
        kick_v=20.0e-3,
        supply_sources=[vdd_src],
    )
    p0 = {
        "l_val": 8.0e-9,
        "r_tank": 1.2e3,
        "cjo": 2.0e-12,
        "w_mos": 35.0e-6,
        "vdd_val": 1.2,
        "vtune_val": 0.6,
        "kf": 1.0e-23,
        "ntnoi": 1.5,
    }
    names = plan.param_names
    base = np.array([p0[n] for n in names], dtype=np.float64)
    offsets = np.array([1.0e4, 1.0e6, 1.0e7], dtype=np.float64)

    res = plan.solve_single(base, offsets)
    assert res["converged"]
    assert res["f_corner_1f3_hz"] > 1.0e3
    assert res["p_dc_w"] > 0.0
    dev_pn = np.asarray(res["device_pn"]).reshape(len(offsets), plan.num_noise_sources)
    assert np.allclose(dev_pn.sum(axis=1), res["pn_linear"], rtol=1e-12)

    # Check warm-started sweep
    n_corners = 4
    corners = np.tile(base, (n_corners, 1))
    vt_idx = names.index("vtune_val")
    corners[:, vt_idx] = np.linspace(0.2, 0.8, n_corners)
    sw_f = np.zeros(n_corners, dtype=np.float64)
    sw_dbc = np.zeros(n_corners * len(offsets), dtype=np.float64)
    sw_fom = np.zeros(n_corners * len(offsets), dtype=np.float64)
    conv_cnt = plan.solve_sweep_into(corners.ravel(), n_corners, offsets, sw_f, sw_dbc, out_fom_db=sw_fom)
    assert conv_cnt == n_corners
    assert np.all(np.diff(sw_f) < 0.0)  # V(vp) > V_tune -> higher V_tune reduces reverse bias -> larger C_j -> lower f_osc

    # Check exact VJP vs 5-pt FD
    pn_cot = np.array([1.0e10, 0.0, 1.0e14], dtype=np.float64)
    dbc_cot = np.array([0.3, -0.7, 0.25], dtype=np.float64)
    fom_cot = np.array([0.15, 0.85, -0.1], dtype=np.float64)
    f_osc_cot = 1.0e-9
    spec = np.zeros(plan.total_unknowns, dtype=np.float64)
    pn_out = np.zeros_like(offsets)
    dbc_out = np.zeros_like(offsets)
    fom_out = np.zeros_like(offsets)
    grads = np.zeros(len(names), dtype=np.float64)

    plan.solve_pnoise_vjp_into(
        base,
        offsets,
        pn_cot,
        spec,
        pn_out,
        grads,
        dbc_cot=dbc_cot,
        fom_cot=fom_cot,
        f_osc_cot=f_osc_cot,
        out_dbc=dbc_out,
        out_fom_db=fom_out,
    )

    def eval_loss(p):
        r = plan.solve_single(p, offsets)
        return float(
            f_osc_cot * r["f_osc_hz"]
            + np.dot(pn_cot, r["pn_linear"])
            + np.dot(dbc_cot, r["dbc_per_hz"])
            + np.dot(fom_cot, r["fom_db"])
        )

    for idx, name in enumerate(names):
        step = abs(base[idx]) * 1e-4
        vals = []
        for mult in (-2.0, -1.0, 1.0, 2.0):
            pp = base.copy()
            pp[idx] += mult * step
            vals.append(eval_loss(pp))
        fd5 = (vals[0] - 8.0 * vals[1] + 8.0 * vals[2] - vals[3]) / (12.0 * step)
        rel = abs(grads[idx] - fd5) / max(abs(grads[idx]), abs(fd5), 1e-30)
        assert rel < 1e-7, f"VCO param {name}: adj={grads[idx]:.8e} fd5={fd5:.8e} rel={rel:.3e}"


def test_scipy_lbfgsb_vco_phase_noise_and_frequency_sizing():
    net = zym.NonlinearNetlist()
    vdd = net.node("vdd")
    vtune = net.node("vtune")
    vp = net.node("vp")
    vn = net.node("vn")
    ntail = net.node("ntail")
    vbias = net.node("vbias")

    vdd_src = net.add_vsrc(vdd, 0, 1.5)
    net.add_vsrc(vtune, 0, 0.5)
    net.add_vsrc(vbias, 0, 0.80)
    net.add_inductor(vdd, vp, "l_val")
    net.add_inductor(vdd, vn, "l_val")
    net.add_resistor(vdd, vp, 1.2e3)
    net.add_resistor(vdd, vn, 1.2e3)
    net.add_capacitor(vp, 0, 0.4e-12)
    net.add_capacitor(vn, 0, 0.4e-12)
    net.add_junction_cap(vtune, vp, "cjo", 0.7, 0.5, 0.5)
    net.add_junction_cap(vtune, vn, "cjo", 0.7, 0.5, 0.5)

    core_kw = dict(
        w="w_core",
        l=0.5e-6,
        kp=2.0e-4,
        vto=0.45,
        cox=8.5e-3,
        cbd=3.0e-15,
        cbs=3.0e-15,
        kf=1.0e-23,
        af=1.0,
        ef=1.0,
        ntnoi=1.5,
    )
    tail_kw = dict(
        w="w_tail",
        l=0.5e-6,
        kp=2.0e-4,
        vto=0.45,
        cox=8.5e-3,
        cbd=3.0e-15,
        cbs=3.0e-15,
        kf=1.0e-23,
        af=1.0,
        ef=1.0,
        ntnoi=1.5,
    )
    net.add_ekv_mos(vp, vn, ntail, 0, **core_kw)
    net.add_ekv_mos(vn, vp, ntail, 0, **core_kw)
    net.add_ekv_mos(ntail, vbias, 0, 0, **tail_kw)
    net.add_capacitor(ntail, 0, 0.2e-12)

    u_vp = vp - 1
    cold = net.compile_autonomous_pnoise_plan(
        2.0e9,
        5,
        phase_unknown=u_vp,
        t_stop=30.0e-9,
        n_steps=4096,
        kick_node=u_vp,
        kick_v=30.0e-3,
        supply_sources=[vdd_src],
    )
    names = cold.param_names
    p0_map = {"l_val": 4.5e-9, "cjo": 1.2e-12, "w_core": 25.0e-6, "w_tail": 60.0e-6}
    p_init = np.array([p0_map[n] for n in names], dtype=np.float64)
    offsets = np.array([1.0e6], dtype=np.float64)

    seed = cold.solve_single(p_init, offsets)
    assert seed["converged"]
    pn0_dbc = seed["dbc_per_hz"][0]

    warm = net.compile_autonomous_pnoise_plan(
        seed["f_osc_hz"],
        5,
        phase_unknown=u_vp,
        f0_guess=seed["f_osc_hz"],
        x_init=seed["spectrum"],
        supply_sources=[vdd_src],
    )

    f_target = 2.40e9
    k_spec = warm.spectrum_len
    idx_c1 = u_vp * k_spec + 1
    idx_s1 = u_vp * k_spec + 2
    swing_target = 1.0  # minimum differential/tank fundamental swing constraint ~ 1.0 V

    spec = np.zeros(warm.total_unknowns, dtype=np.float64)
    pn_lin = np.zeros(1, dtype=np.float64)
    dbc_out = np.zeros(1, dtype=np.float64)
    fom_out = np.zeros(1, dtype=np.float64)
    grads = np.zeros(len(names), dtype=np.float64)
    x_bar = np.zeros(warm.total_unknowns, dtype=np.float64)
    zero_cot = np.zeros(1, dtype=np.float64)
    one_cot = np.ones(1, dtype=np.float64)

    def obj_and_grad(u):
        p = p_init * np.exp(u)
        summary = warm.solve_into(
            p,
            offsets,
            spec,
            pn_lin,
            out_dbc=dbc_out,
        )
        assert summary["converged"]
        dbc_val = dbc_out[0]
        f_val = summary["f_osc_hz"]
        c1, s1 = spec[idx_c1], spec[idx_s1]
        amp = np.hypot(c1, s1)

        # Normalize L(1 MHz) objective + tight frequency lock + swing floor penalty
        df = (f_val - f_target) / f_target
        swing_short = max(0.0, swing_target - amp)
        loss = (dbc_val - pn0_dbc) + 1.0e6 * df * df + 50.0 * swing_short * swing_short

        x_bar.fill(0.0)
        if swing_short > 0.0 and amp > 0.0:
            da = -100.0 * swing_short / amp
            x_bar[idx_c1] = da * c1
            x_bar[idx_s1] = da * s1
        f_bar = 2.0e6 * df / f_target

        warm.solve_pnoise_vjp_into(
            p,
            offsets,
            zero_cot,
            spec,
            pn_lin,
            grads,
            dbc_cot=one_cot,
            f_osc_cot=f_bar,
            x_bar=x_bar,
            out_dbc=dbc_out,
            out_fom_db=fom_out,
        )
        return float(loss), grads * p

    t0 = time.perf_counter()
    opt = minimize(
        obj_and_grad,
        np.zeros(len(names)),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-0.7, 0.7)] * len(names),
        options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 60},
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    assert opt.success, f"L-BFGS-B did not converge: {opt.message}"

    p_opt = p_init * np.exp(opt.x)
    fin = cold.solve_single(p_opt, offsets)
    assert fin["converged"]
    f_err = abs(fin["f_osc_hz"] - f_target) / f_target
    amp_fin = float(np.hypot(fin["spectrum"][idx_c1], fin["spectrum"][idx_s1]))
    gain_dbc = pn0_dbc - fin["dbc_per_hz"][0]
    print(
        f"\nSciPy L-BFGS-B VCO Phase-Noise Sizing: {opt.nit} iters in {elapsed_ms:.2f} ms, "
        f"f_osc={fin['f_osc_hz']*1e-9:.6f} GHz (err={f_err:.2e}), "
        f"L(1MHz): {pn0_dbc:.2f} -> {fin['dbc_per_hz'][0]:.2f} dBc/Hz (-{gain_dbc:.2f} dB), swing={amp_fin:.3f} V"
    )
    assert f_err < 1e-5, f"freq rel err {f_err:.3e}"
    assert amp_fin >= 0.95 * swing_target
    assert gain_dbc > 1.5, f"expected >= 1.5 dB phase-noise improvement, got {gain_dbc:.2f} dB"


def test_no_sympy_mpmath_runtime_imports():
    subprocess.check_call(
        [
            sys.executable,
            "-c",
            "import sys, zym; assert 'sympy' not in sys.modules and 'mpmath' not in sys.modules",
        ]
    )
