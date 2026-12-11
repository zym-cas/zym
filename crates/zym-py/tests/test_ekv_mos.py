"""Batch C12b: four-terminal C-infinity smooth EKV MOSFET + operating-point
extraction, and a differentiable analog OTA/LNA joint sizing demo."""

import math

import numpy as np
import pytest

import zym

EPS_OX = 3.9 * 8.854214871e-12
UT = 1.38064852e-23 * 300.15 / 1.6021766208e-19


def ekv_deck(**overrides):
    params = dict(
        w="20u",
        l="1u",
        kp="1e-4",
        vto="0.5",
        n="1.3",
        lam="0.02",
        cox=str(EPS_OX / 1e-7),
        vg="0.9",
        rl="10k",
        cl="1p",
    )
    params.update({k: str(v) for k, v in overrides.items()})
    return f"""EKV common source
.param w={params['w']} l={params['l']} kp={params['kp']} vto={params['vto']}
.param nm={params['n']} lam={params['lam']} cox={params['cox']}
.param vg={params['vg']} rl={params['rl']} cl={params['cl']}
Vin g 0 DC {{vg}} AC 1
Vdd vdd 0 1.8
Rl vdd out {{rl}}
Cl out 0 {{cl}}
M1 out g 0 0 EKN W={{w}} L={{l}}
.model EKN NMOS(LEVEL=44 VTO={{vto}} KP={{kp}} N={{nm}} LAMBDA={{lam}} COX={{cox}} CGSO=1e-10 CGDO=1e-10)
.noise v(out) Vin dec 8 1k 1g
.end
"""


PARAMS = ["w", "l", "kp", "vto", "nm", "lam", "cox", "vg", "rl", "cl"]


def base_values():
    return np.array(
        [20e-6, 1e-6, 1e-4, 0.5, 1.3, 0.02, EPS_OX / 1e-7, 0.9, 1e4, 1e-12]
    )


def test_spice_level_44_parses_and_extracts_the_op_point():
    circuit = zym.parse_spice(ekv_deck(), symbolic_params=PARAMS, temp_k=300.15)
    names = circuit.param_names
    assert names == PARAMS
    plan = circuit.compile_dc_plan()
    assert plan.num_mos_devices == 1
    values = base_values()
    dc = plan.solve_single(values)
    ops = plan.extract_mos_op(dc, values)
    assert len(ops) == 1
    op = ops[0]
    assert op["name"].lower() == "m1"
    assert op["kind"] == "ekv"
    assert op["polarity"] == "nmos"
    assert 10e-6 < op["id"] < 1e-3
    assert op["gm"] > 0 and op["gmb"] > 0
    assert op["gm_over_id"] == pytest.approx(op["gm"] / abs(op["id"]), rel=1e-12)
    assert op["ro"] * op["gds"] == pytest.approx(1.0, rel=1e-9)
    assert op["cgs"] > 0 and op["cgd"] > 0
    # The drain row completes the Ward-Dutton matrix; the gate/drain rows
    # reconstruct the hybrid-pi model exactly.
    assert "cdg" in op and "cdd" in op
    assert op["inversion_coeff"] is not None and op["inversion_coeff"] > 1
    assert op["region"] in ("StrongInversionSat", "StrongInversionTriode")
    d = plan.mos_op_dict(dc, values)
    assert d[f"{op['name']}_gm"] == pytest.approx(op["gm"], rel=1e-12)
    assert d[f"{op['name']}_ro"] == pytest.approx(op["ro"], rel=1e-9)
    flat = plan.mos_op_flat(dc, values)
    assert len(flat) == 15
    assert len(plan.mos_op_names()) == 15


def test_gm_over_id_curve_spans_weak_moderate_and_strong_inversion():
    circuit = zym.parse_spice(ekv_deck(), symbolic_params=PARAMS, temp_k=300.15)
    plan = circuit.compile_dc_plan()
    values = base_values()
    dc = plan.solve_single(values)
    n = plan.unknowns
    gate = circuit.node_id("g") - 1
    drain = circuit.node_id("out") - 1
    ratios = []
    regions = []
    for vg in [0.2, 0.35, 0.45, 0.55, 0.7, 0.9, 1.2, 1.6]:
        x = np.array(dc)
        x[gate] = vg
        x[drain] = 1.2
        op = plan.extract_mos_op(x, values)[0]
        ratios.append(op["gm_over_id"])
        regions.append(op["region"])
    # gm/Id is monotonically decreasing from weak to strong inversion and
    # approaches 1/(n U_T) in deep subthreshold.
    assert all(r1 > r2 for r1, r2 in zip(ratios, ratios[1:]))
    assert ratios[0] == pytest.approx(1.0 / (1.3 * UT), rel=0.08)
    assert ratios[-1] < 0.25 * ratios[0]
    assert "WeakInversion" in regions
    assert "StrongInversionSat" in regions


def test_ekv_pmos_and_mismatch_are_exposed():
    deck = """EKV pmos pair
.param dv=0.01
Vdd vdd 0 1.8
Vin g 0 0.9
Rl out 0 10k
M1 out g vdd vdd EKP W=10u L=1u DVT={dv}
M2 out g vdd vdd EKP W=10u L=1u
.model EKP PMOS(LEVEL=EKV VTO=-0.5 KP=1e-4 COX=3.45e-4)
.end
"""
    circuit = zym.parse_spice(deck, symbolic_params=["dv"], temp_k=300.15)
    assert circuit.mos_device_names == ["M1", "M2"]
    plan = circuit.compile_dc_plan()
    ops = plan.extract_mos_op(plan.solve_single([0.01]), [0.01])
    assert all(op["polarity"] == "pmos" for op in ops)
    assert all(op["id"] < 0 for op in ops)
    # The +10 mV threshold offset lowers the mismatched device's current.
    assert ops[0]["id"] > ops[1]["id"]
    ops0 = plan.extract_mos_op(plan.solve_single([0.0]), [0.0])
    assert ops0[0]["id"] == pytest.approx(ops0[1]["id"], rel=1e-12)


def test_ekv_ota_joint_gain_bandwidth_noise_sizing():
    """Differentiable joint sizing of an EKV common-source OTA stage.

    One compiled DC plan, one coupled DC→AC adjoint plan and one noise plan
    give the exact gradients of the bias point, the AC gain/bandwidth and the
    input-referred noise, so a NumPy Adam loop converges in milliseconds.
    """
    circuit = zym.parse_spice(ekv_deck(), symbolic_params=PARAMS, temp_k=300.15)
    out = circuit.node_id("out")
    dc_plan = circuit.compile_dc_plan()
    ac_plan = circuit.compile_dc_ac_adjoint_plan([out])
    noise_plan = circuit.compile_noise_plan()
    freq = np.logspace(3, 9, 25)
    omegas = 2.0 * math.pi * np.array([1e4, 1e7, 1e9])
    idx = {name: i for i, name in enumerate(PARAMS)}
    x = base_values()
    probe = out - 1
    v_target = 1.2
    gain_target = 6.0

    def loss_and_grad(x):
        dc = dc_plan.solve_single(x)
        op = dc_plan.extract_mos_op(dc, x)[0]
        v_out = dc[probe]
        # DC bias: keep the drain at 1.0 V through the load.
        dc_loss = (v_out - v_target) ** 2
        dc_vjp = dc_plan.solve_batch_vjp(x, [probe], np.array([2.0 * (v_out - v_target)]))
        grads = np.array(dc_vjp["param_grads"]).reshape(len(PARAMS)).copy()
        # AC gain / bandwidth: magnitude MSE against (8, 0.7 * 8, 0).
        ac = ac_plan.solve_vjp(
            x, 1, omegas, np.zeros(3), np.zeros(3), None
        )
        mag0 = math.hypot(ac["ac_re"][0], ac["ac_im"][0])
        targets = np.array([gain_target, 0.7 * gain_target, 0.0])
        bode = ac_plan.solve_bode_mse_vjp(
            x,
            1,
            omegas,
            "mag_linear_mse",
            targets,
            None,
            np.array([1.0, 1.0, 0.0]),
        )
        ac_loss = float(np.array(bode["losses"])[0])
        grads = grads + np.array(bode["param_grads"]).reshape(len(PARAMS))
        # Input-referred integrated noise.
        rms, _, _, noise_grads = noise_plan.solve_integrated_noise_vjp(
            x, 1, freq, input_referred=True
        )
        noise_loss = 1e-6 * float(rms[0])
        grads = grads + 1e-6 * np.array(noise_grads).reshape(len(PARAMS))
        assert np.all(np.isfinite(grads))
        return dc_loss + ac_loss + noise_loss, op, rms[0], mag0, grads

    initial, _, _, mag0, _ = loss_and_grad(x)
    # Optimise in log space (all sizing knobs are positive quantities).
    y = np.log(x)
    adam_m = np.zeros_like(y)
    adam_v = np.zeros_like(y)
    lr = 0.05
    for step in range(60):
        loss, _, _, _, grads = loss_and_grad(x)
        direction = grads * x
        adam_m = 0.9 * adam_m + 0.1 * direction
        adam_v = 0.999 * adam_v + 0.001 * direction**2
        m_hat = adam_m / (1 - 0.9 ** (step + 1))
        v_hat = adam_v / (1 - 0.999 ** (step + 1))
        y = y - lr * m_hat / (np.sqrt(v_hat) + 1e-12)
        x = np.exp(y)
        x[idx["w"]] = np.clip(x[idx["w"]], 1e-6, 1e-3)
        x[idx["l"]] = np.clip(x[idx["l"]], 0.1e-6, 20e-6)
        x[idx["vg"]] = np.clip(x[idx["vg"]], 0.3, 1.4)
        x[idx["rl"]] = np.clip(x[idx["rl"]], 1e2, 1e6)
        y = np.log(x)
    final, op, rms, mag_final, _ = loss_and_grad(x)
    assert np.isfinite(final)
    assert final < initial, f"loss {initial} -> {final}"
    # The stage moved towards the requested gain target.
    assert mag_final > 0.9 * gain_target or abs(mag_final - gain_target) < abs(
        mag0 - gain_target
    )
    assert rms > 0.0 and op["gm"] > 0.0


def test_pelgrom_offset_variance_is_one_adjoint_pass():
    """`sigma_Vos^2 = sum_i (dV_out/d Delta V_T,i)^2 sigma_dvt^2` from the DC
    adjoint, in one reverse pass per device."""
    deck = """EKV differential pair
Vdd vdd 0 1.8
Vin1 g1 0 0.9
Vin2 g2 0 0.9
R1 vdd o1 10k
R2 vdd o2 10k
M1 o1 g1 0 0 EKN W=50u L=1u DVT={dv}
M2 o2 g2 0 0 EKN W=50u L=1u
.model EKN NMOS(LEVEL=44 VTO=0.5 KP=1e-4 COX=3.45e-4)
.end
"""
    circuit = zym.parse_spice(deck, symbolic_params=["dv"], temp_k=300.15)
    assert circuit.mos_device_names == ["M1", "M2"]
    plan = circuit.compile_dc_plan()
    out = circuit.node_id("o1") - 1
    sens = plan.solve_batch_vjp(np.array([0.0]), [out], np.array([1.0]))
    dvt_gain = float(np.array(sens["param_grads"])[0])
    assert dvt_gain > 0.0
    # A threshold offset on the input device lowers its current, so the
    # loaded drain rises: the offset gain is finite and positive.
    sigma_dvt = 2e-3
    sigma_vos = abs(dvt_gain) * sigma_dvt
    assert 0.0 < sigma_vos < 0.5


def test_c12f_core_short_channel_terms_are_exposed():
    """`n0`, `ucrit`, `dl`, `dlc` survive the Python binding round trip."""
    import numpy as np
    import zym

    def build(**extra):
        net = zym.NonlinearNetlist()
        d = net.node("d")
        g = net.node("g")
        net.add_vsrc(d, 0, 1.8)
        net.add_vsrc(g, 0, 0.8)
        net.add_ekv_mos(
            d, g, 0, 0,
            w=20e-6, l=1e-6, kp=1e-4, vto=0.5, n=1.3, cox=3.45e-3,
            gamma=0.35, phi=0.7, **extra,
        )
        plan = net.compile_dc_plan()
        return float(plan.extract_mos_op(plan.solve_single([]), [])[0]["gds"])

    base = build()
    # Defaults are a no-op: `n0 = 1`, `ucrit = dl = 0`.
    assert build(n0=1.0, ucrit=0.0, dl=0.0) == base
    # Velocity saturation lowers the saturation current through g_ds.
    assert build(ucrit=3e6) != base
    # `dl` shortens the electrical channel, raising the current.
    assert build(dl=25e-9) != base
    # `n0` shifts the slope factor in the body-effect form.
    assert build(n0=1.25) != base
    # And the bias really is a finite number in every case.
    for kw in ({"ucrit": 3e6}, {"dl": 25e-9}, {"n0": 1.25}, {"dlc": 5e-9}):
        assert np.isfinite(build(**kw))


def test_c12f_parameters_parse_from_a_level44_card():
    """The `.model` parser accepts `N0`, `UCRIT`, `DL` and `DLC`."""
    import zym

    deck = """C12f core EKV card
Vdd vdd 0 1.8
Vg g 0 0.9
M1 vdd g 0 0 EKN W=20u L=1u
.model EKN NMOS(LEVEL=44 VTO=0.5 KP=1e-4 COX=3.45e-3 GAMMA=0.35
+ PHI=0.7 N0=1.25 UCRIT=3e6 DL=25n DLC=20n)
.end
"""
    circuit = zym.parse_spice(deck, temp_k=300.15)
    plan = circuit.compile_dc_plan()
    op = plan.extract_mos_op(plan.solve_single([]), [])
    assert len(op) == 1 and op[0]["gds"] > 0.0


def test_width_string_must_name_a_parameter():
    """A string width is a parameter *name*; arithmetic strings are rejected.

    A per-corner parameter is referenced by name. Passing an arithmetic string
    such as `"w*0.25"` used to register a brand-new parameter that defaulted to
    zero, silently turning the device off. It now raises instead, so a typo can
    never masquerade as a valid design.
    """
    import zym

    net = zym.NonlinearNetlist()
    net.add_param("w_ref")
    d, g = net.node("d"), net.node("g")
    net.add_vsrc(net.node("vdd"), 0, 1.8)
    net.add_vsrc(g, 0, 0.9)
    net.add_resistor(d, net.node("vdd"), 1e4)

    kwargs = dict(
        l=0.5e-6, kp=2e-4, vto=0.35, n=1.3, lambda_expr=0.03,
        ut=0.02585, cox=8.5e-3, cgso=1e-10, cgdo=1e-10, cgbo=1e-10,
        cbd=1e-15, cbs=1e-15, pb=0.8, mj=0.5,
    )
    for bad in ("w*0.25", "0.25*w", "w ref", "w-ref", ""):
        with pytest.raises(ValueError):
            net.add_ekv_mos(d, g, 0, 0, w=bad, name="bad", **kwargs)
    # A bare identifier is still accepted.
    net.add_ekv_mos(d, g, 0, 0, w="w_ref", name="ok", **kwargs)
    assert "w_ref" in list(net.param_names)


def test_affine_width_expression_has_exact_adjoint_gradients():
    """`w = 0.25 * w_ref` compiles, solves and matches finite differences.

    The affine form is what the device-template engine recognises as
    `ParamBinding::Affine`; here it is exercised through the public Python API,
    where it must behave exactly like any other symbolic width.
    """
    import math

    import zym

    def build():
        net = zym.NonlinearNetlist()
        for name in ("w_ref", "dvt_0"):
            net.add_param(name)
        d, g = net.node("d"), net.node("g")
        net.add_vsrc(net.node("vdd"), 0, 1.8)
        net.add_vsrc(g, 0, 0.9)
        net.add_resistor(d, net.node("vdd"), 1e4)
        # Build `0.25 * w_ref` as a real symbolic expression.
        ctx = zym.Context()
        w_sym = ctx.symbol("w_ref")
        w_expr = w_sym * 0.25
        net.add_ekv_mos(
            d, g, 0, 0, w=w_expr, l=0.5e-6, kp=2e-4, vto=0.35, n=1.3,
            lambda_expr=0.03, ut=0.02585, cox=8.5e-3, cgso=1e-10, cgdo=1e-10,
            cgbo=1e-10, cbd=1e-15, cbs=1e-15, pb=0.8, mj=0.5, name="m1",
        )
        return net, d

    net, d = build()
    plan = net.compile_dc_plan()
    names = list(net.param_names)
    base = np.zeros(len(names))
    base[names.index("w_ref")] = 4e-5
    base[names.index("dvt_0")] = 0.0
    probe = d - 1
    v = plan.solve_batch(np.ascontiguousarray(base), 1)["solutions"][probe]
    assert np.isfinite(v)

    # Adjoint gradient of V(d) wrt w_ref must match central differences.
    out = np.zeros(1)
    grad = np.zeros(len(names))
    plan.solve_batch_vjp_into(
        np.ascontiguousarray(base), [probe], np.array([1.0]), out, grad, tol=1e-11
    )
    # Five-point central difference over a relative-step ladder. A 1e-6 relative
    # step on a 40 um width is 40 pm, far below the DC solver's resolution; the
    # ladder picks the step that has actually converged, which is what makes the
    # `1e-8` gate meaningful rather than a measure of the step.
    iw = names.index("w_ref")
    ladder = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5]
    ds = []
    for rel_step in ladder:
        h = base[iw] * rel_step
        p2 = base.copy()
        p2[iw] = base[iw] - 2.0 * h
        fm2 = plan.solve_batch(np.ascontiguousarray(p2), 1, tol=1e-11)["solutions"][probe]
        p2[iw] = base[iw] - h
        fm1 = plan.solve_batch(np.ascontiguousarray(p2), 1, tol=1e-11)["solutions"][probe]
        p2[iw] = base[iw] + h
        fp1 = plan.solve_batch(np.ascontiguousarray(p2), 1, tol=1e-11)["solutions"][probe]
        p2[iw] = base[iw] + 2.0 * h
        fp2 = plan.solve_batch(np.ascontiguousarray(p2), 1, tol=1e-11)["solutions"][probe]
        ds.append((fm2 - 8.0 * fm1 + 8.0 * fp1 - fp2) / (12.0 * h))
    best = min(
        range(len(ds) - 1),
        key=lambda k: abs(ds[k] - ds[k + 1]) / max(abs(ds[k]), abs(ds[k + 1]), 1e-300),
    )
    fd = (16.0 * ds[best + 1] - ds[best]) / 15.0
    rel = abs(grad[iw] - fd) / max(abs(fd), 1e-30)
    # `tol=1e-11` tightens the Newton solve the adjoint linearises around; both
    # the reference and the VJP use it, so the gate is the specified `1e-8`.
    assert rel < 1e-8, f"affine width adjoint rel = {rel:.3e}"


def test_affine_threshold_expression_has_exact_adjoint_gradients():
    """`vto = 0.58 + dvt_1` is a `ParamBinding::Affine` with a non-zero offset.

    Section 2.4 names this form explicitly. It differs from the width case in
    that the offset carries the process nominal, so the chain rule must apply
    only the `scale` (1.0 here) and never the offset; getting that wrong shifts
    every gradient by a constant multiple.
    """
    import math

    import zym

    net = zym.NonlinearNetlist()
    net.add_param("dvt_1")
    d, g = net.node("d"), net.node("g")
    net.add_vsrc(net.node("vdd"), 0, 1.8)
    net.add_vsrc(g, 0, 0.9)
    net.add_resistor(d, net.node("vdd"), 1e4)

    ctx = zym.Context()
    vto_expr = ctx.symbol("dvt_1") + 0.58
    net.add_ekv_mos(
        d, g, 0, 0, w=4e-5, l=1e-6, kp=1e-4, vto=vto_expr, n=1.3,
        lambda_expr=0.03, ut=0.02585, cox=8.5e-3, cgso=1e-10, cgdo=1e-10,
        cgbo=1e-10, cbd=1e-15, cbs=1e-15, pb=0.8, mj=0.5, name="m1",
    )

    plan = net.compile_dc_plan()
    names = list(net.param_names)
    base = np.zeros(len(names))
    base[names.index("dvt_1")] = 0.0
    probe = d - 1
    v = plan.solve_batch(np.ascontiguousarray(base), 1)["solutions"][probe]
    assert np.isfinite(v)

    out = np.zeros(1)
    grad = np.zeros(len(names))
    plan.solve_batch_vjp_into(
        np.ascontiguousarray(base), [probe], np.array([1.0]), out, grad, tol=1e-11
    )
    h = 1e-7
    plus = base.copy()
    plus[names.index("dvt_1")] += h
    minus = base.copy()
    minus[names.index("dvt_1")] -= h
    vp = plan.solve_batch(np.ascontiguousarray(plus), 1)["solutions"][probe]
    vm = plan.solve_batch(np.ascontiguousarray(minus), 1)["solutions"][probe]
    fd = (vp - vm) / (2.0 * h)
    rel = abs(grad[names.index("dvt_1")] - fd) / max(abs(fd), 1e-30)
    assert rel < 1e-6, f"affine vto adjoint rel = {rel:.3e}"


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
