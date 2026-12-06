"""Batch C7: zero-copy DC / transient discrete-adjoint sensitivities.

The tests use only NumPy and the public ``zym`` extension surface.
"""

import numpy as np

import zym

VT = 0.025852


def _rel_err(got, want):
    return abs(got - want) / max(abs(want), abs(got), 1e-30)


def _diode_plan():
    net = zym.NonlinearNetlist()
    vdd = net.node("vdd")
    a = net.node("a")
    net.add_param("vdd")
    net.add_param("r")
    net.add_param("is")
    net.add_param("nvt")
    net.add_vsrc(vdd, 0, "vdd")
    net.add_resistor(vdd, a, "r")
    net.add_diode(a, 0, "is", "nvt")
    return net, net.compile_dc_plan(), a


def test_dc_vjp_and_sensitivities_match_finite_difference_zero_copy():
    _, plan, a = _diode_plan()
    probe = a - 1
    base = np.array([2.0, 500.0, 1e-13, 0.9 * VT], dtype=np.float64)
    corners = base.reshape(1, 4)
    dloss = np.array([1.0], dtype=np.float64)

    probes = np.zeros(1, dtype=np.float64)
    grads = np.zeros(4, dtype=np.float64)
    stats = plan.solve_batch_vjp_into(corners, [probe], dloss, probes, grads)
    assert stats["failed"] == 0

    sens_probes = np.zeros(1, dtype=np.float64)
    sens = np.zeros(4, dtype=np.float64)
    sstats = plan.solve_batch_sensitivities_into(
        corners, [probe], sens_probes, sens
    )
    assert sstats["failed"] == 0
    assert probes[0] == sens_probes[0]

    # Central differences in log-parameter space (the diode's Is sensitivity is
    # ~1e11, so a linear difference loses all significant digits).
    delta = 1e-4
    for i in range(4):
        plus = base.copy()
        minus = base.copy()
        plus[i] = base[i] * np.exp(delta)
        minus[i] = base[i] * np.exp(-delta)
        xp = plan.solve_single(np.ascontiguousarray(plus))
        xm = plan.solve_single(np.ascontiguousarray(minus))
        fd = (xp[probe] - xm[probe]) / (2.0 * delta) / base[i]
        assert _rel_err(grads[i], fd) < 1e-8, (i, grads[i], fd)
        assert _rel_err(sens[i], fd) < 1e-8, (i, sens[i], fd)

    # The allocating wrappers agree with the zero-copy path.
    out = plan.solve_batch_vjp(corners, [probe], dloss)
    assert np.allclose(out["probes"], probes, atol=0, rtol=1e-15)
    assert np.allclose(out["param_grads"], grads, atol=0, rtol=1e-15)
    out = plan.solve_batch_sensitivities(corners, [probe])
    assert np.allclose(out["sensitivities"], sens, atol=0, rtol=1e-15)


def _rc_transient_plan():
    net = zym.NonlinearNetlist()
    src = net.node("src")
    out = net.node("out")
    net.add_param("v0")
    net.add_param("r")
    net.add_param("c")
    net.add_vsrc(src, 0, "v0")
    net.add_resistor(src, out, "r")
    net.add_capacitor(out, 0, "c")
    plan = net.compile_transient_plan(method="bdf2", ic="zero")
    return plan, out


def test_transient_vjp_matches_finite_difference_zero_copy():
    plan, out = _rc_transient_plan()
    probe = out - 1
    base = np.array([1.0, 1000.0, 1e-9], dtype=np.float64)
    corners = base.reshape(1, 3)
    n_steps = 80
    t_stop = 8e-7
    weights = np.array(
        [1.0 / (1.0 + n) + (0.25 if n == 0 else 0.0) for n in range(n_steps + 1)],
        dtype=np.float64,
    )
    dloss = weights.reshape(1, 1, n_steps + 1)
    values = plan.solve_fixed_step(corners.reshape(-1), t_stop, n_steps, [probe])["values"]
    values = np.asarray(values).reshape(n_steps + 1)

    probes = np.zeros((1, 1, n_steps + 1), dtype=np.float64)
    grads = np.zeros((1, 3), dtype=np.float64)
    stats = plan.solve_fixed_step_vjp_into(
        corners, t_stop, n_steps, [probe], dloss, probes, grads
    )
    assert stats["failed"] == 0
    assert np.allclose(probes.reshape(-1), values, atol=1e-14)

    def loss(values):
        return float(np.dot(values, weights))

    delta = 1e-4
    for i in range(3):
        plus = base.copy()
        minus = base.copy()
        plus[i] = base[i] * np.exp(delta)
        minus[i] = base[i] * np.exp(-delta)
        vp = plan.solve_fixed_step(plus, t_stop, n_steps, [probe])["values"]
        vm = plan.solve_fixed_step(minus, t_stop, n_steps, [probe])["values"]
        fd = (loss(np.asarray(vp)) - loss(np.asarray(vm))) / (2.0 * delta) / base[i]
        assert _rel_err(grads[0, i], fd) < 1e-8, (i, grads[0, i], fd)

    alloc = plan.solve_fixed_step_vjp(corners, t_stop, n_steps, [probe], dloss)
    assert np.allclose(alloc["param_grads"], grads, atol=0, rtol=1e-14)


def test_python_differentiable_sizing_adam():
    net = zym.NonlinearNetlist()
    vdd = net.node("vdd")
    vin = net.node("vin")
    sw = net.node("sw")
    out = net.node("out")
    net.add_param("r")
    net.add_param("c")
    net.add_param("beta_n")
    net.add_param("beta_p")
    net.add_vsrc(vdd, 0, 1.8)
    net.add_vsrc_pulse(vin, 0, 0.0, 1.8, 0.5e-9, 50e-12, 50e-12, 2e-9, 8e-9)
    net.add_mosfet_smooth(sw, vin, 0, "beta_n", 0.45, 0.02, 0.05)
    net.add_pmos_smooth(sw, vin, vdd, "beta_p", 0.45, 0.02, 0.05)
    net.add_resistor(sw, out, "r")
    net.add_capacitor(out, 0, "c")
    plan = net.compile_transient_plan(method="bdf2", ic="dc", abs_tol_v=1e-12,
                                      rel_tol_v=1e-12, abs_tol_i=1e-14)
    probe = out - 1
    t_stop = 4e-9
    n_steps = 80
    stride = n_steps + 1

    golden = np.array([220.0, 2.2e-14, 1.2e-3, 5.0e-4], dtype=np.float64)
    target = np.asarray(
        plan.solve_fixed_step(golden, t_stop, n_steps, [probe])["values"],
        dtype=np.float64,
    ).reshape(stride)

    logp = np.log(np.array([400.0, 1.0e-14, 5.0e-4, 1.0e-3]))
    m = np.zeros(4)
    v = np.zeros(4)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr = 0.08
    losses = []
    probes = np.zeros((1, 1, stride), dtype=np.float64)
    grads = np.zeros((1, 4), dtype=np.float64)
    loss_buf = np.zeros(1, dtype=np.float64)
    for step in range(40):
        params = np.exp(logp)
        stats = plan.solve_fixed_step_mse_vjp_into(
            params.reshape(1, 4),
            t_stop,
            n_steps,
            [probe],
            target,
            loss_buf,
            probes,
            grads,
        )
        assert stats["failed"] == 0
        losses.append(float(loss_buf[0]))
        g = grads[0] * params
        t = step + 1
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * g * g
        mhat = m / (1.0 - beta1**t)
        vhat = v / (1.0 - beta2**t)
        logp -= lr * mhat / (np.sqrt(vhat) + eps)

    ratio = losses[0] / losses[-1]
    assert ratio > 100.0, (losses[0], losses[-1], ratio)
