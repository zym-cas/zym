"""Coupled DC→AC total-derivative adjoint: zero-copy parity and sizing."""

from __future__ import annotations

import numpy as np
import pytest

import zym


DECK = """* coupled dc-ac adjoint bjt ce
.param rc=2k cje=2p cjc=1p rb=1k vbb=0.65 bf=100
Vb b0 0 DC {vbb} AC 1
VCC vcc 0 5
Rb b0 b {rb}
Q1 c b 0 QN
Rc vcc c {rc}
.model QN NPN(IS=1e-14 BF={bf} BR=2 NF=1.0 CJE={cje} VJE=0.75 MJE=0.33 CJC={cjc} VJC=0.75 MJC=0.33 TF=0.5n)
.end
"""

NAMES = ["rc", "cje", "cjc", "rb", "vbb", "bf"]
BASE = np.array([2000.0, 2e-12, 1e-12, 1e3, 0.65, 100.0])


def make_plan():
    circuit = zym.parse_spice(DECK, symbolic_params=NAMES)
    return circuit.compile_dc_ac_adjoint_plan([circuit.node_id("c")])


def forward(plan, params, omegas):
    n = len(omegas)
    res = plan.solve_vjp(params, 1, omegas, np.zeros(n), np.zeros(n))
    return res["ac_re"] + 1j * res["ac_im"]


def test_zero_copy_matches_allocating():
    plan = make_plan()
    assert plan.num_params == len(NAMES)
    assert plan.param_names() == NAMES
    omegas = 2 * np.pi * np.array([1e4, 1e6, 4.31e6])
    n = len(omegas)
    h = forward(plan, BASE, omegas)
    u = np.real(h) / np.abs(h)
    v = np.imag(h) / np.abs(h)

    alloc = plan.solve_vjp(BASE, 1, omegas, u, v)
    dc = np.zeros(1)
    ar = np.zeros(n)
    ai = np.zeros(n)
    grads = np.zeros(len(NAMES))
    stats = plan.solve_vjp_into(
        BASE, 1, omegas, u, v, None, dc, ar, ai, grads, gmin=1e-12
    )
    assert stats["failed"] == 0
    np.testing.assert_allclose(dc, alloc["dc"], rtol=0, atol=0)
    np.testing.assert_allclose(ar, alloc["ac_re"], rtol=0, atol=0)
    np.testing.assert_allclose(ai, alloc["ac_im"], rtol=0, atol=0)
    np.testing.assert_allclose(grads, alloc["param_grads"], rtol=0, atol=0)

    # Aliasing an output onto an input must be rejected.
    with pytest.raises(ValueError):
        plan.solve_vjp_into(
            BASE, 1, omegas, u, v, None, ar, ar, ai, grads
        )

    # Full sensitivities agree with the VJP for both components.
    sens = plan.solve_sensitivities(BASE, 1, omegas, magnitude=True)
    for slot_freq in range(n):
        sel = slice(slot_freq * len(NAMES), (slot_freq + 1) * len(NAMES))
        # Real cotangent at one frequency.
        cre = np.zeros(n)
        cre[slot_freq] = 1.0
        cim = np.zeros(n)
        g = plan.solve_vjp(BASE, 1, omegas, cre, cim)["param_grads"]
        np.testing.assert_allclose(
            sens["sens_re"][sel], g, rtol=1e-12, atol=1e-12
        )
        cim[slot_freq] = 1.0
        cre[slot_freq] = 0.0
        g = plan.solve_vjp(BASE, 1, omegas, cre, cim)["param_grads"]
        np.testing.assert_allclose(
            sens["sens_im"][sel], g, rtol=1e-12, atol=1e-12
        )
        mag = np.hypot(sens["ac_re"][slot_freq], sens["ac_im"][slot_freq])
        formula = (
            sens["ac_re"][slot_freq] * sens["sens_re"][sel]
            + sens["ac_im"][slot_freq] * sens["sens_im"][sel]
        ) / mag
        np.testing.assert_allclose(
            sens["mag_sens"][sel], formula, rtol=1e-12, atol=1e-12
        )


def test_gradients_match_forward_fd():
    plan = make_plan()
    omegas = 2 * np.pi * np.array([1e4, 4.31e6])
    h = forward(plan, BASE, omegas)
    mag = np.abs(h)
    u = np.real(h) / mag
    v = np.imag(h) / mag
    grads = plan.solve_vjp(BASE, 1, omegas, u, v)["param_grads"]
    deltas = {"rc": 1e-3, "cje": 1e-3, "cjc": 1e-3, "rb": 1e-4, "vbb": 1e-5, "bf": 1e-3}
    for i, name in enumerate(NAMES):
        step = BASE[i] * deltas[name]
        plus = BASE.copy()
        plus[i] += step
        minus = BASE.copy()
        minus[i] -= step
        fd = (np.abs(forward(plan, plus, omegas)).sum()
              - np.abs(forward(plan, minus, omegas)).sum()) / (2 * step)
        rel = abs(grads[i] - fd) / max(abs(fd), 1e-300)
        assert rel < 2e-5, f"{name}: adjoint {grads[i]} vs FD {fd} rel {rel}"


def test_differentiable_bias_bandwidth_sizing():
    """Adam on bias, load and BF reduces the Bode MSE by >100x."""
    plan = make_plan()
    omegas = 2 * np.pi * np.array([1e4, 1e6, 4.31e6, 1e7])
    # Reachable sizing target: higher gain, lower corner, different bias.
    target_params = np.array([3000.0, 1.2e-12, 2.5e-12, 800.0, 0.655, 150.0])
    target = 20 * np.log10(np.abs(forward(plan, target_params, omegas)))

    p = BASE.copy()
    scale = np.abs(BASE)
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    losses = []
    first_grad = None
    for _ in range(100):
        res = plan.solve_bode_mse_vjp(p, 1, omegas, "mag_db_mse", target)
        loss = float(res["losses"][0])
        losses.append(loss)
        g = np.asarray(res["param_grads"], dtype=float).reshape(-1)
        if first_grad is None:
            first_grad = g.copy()
        # Normalized Adam: parameters differ by 15 orders of magnitude.
        gn = g / np.maximum(np.abs(g), 1e-300)
        m = 0.9 * m + 0.1 * gn
        v = 0.999 * v + 0.001 * gn * gn
        p = p - 0.01 * scale * m / (np.sqrt(v) + 1e-8)
        # Physical bounds.
        p = np.maximum(p, 1e-15)
        p[4] = np.clip(p[4], 0.55, 0.75)  # vbb
        p[5] = np.clip(p[5], 10.0, 1e4)  # bf
    assert first_grad is not None and abs(first_grad[4]) > 1e-3, (
        "bias gradient dLoss/dVbb should be nonzero"
    )
    assert abs(first_grad[3]) > 1e-3, "dLoss/dRb should be nonzero"
    assert losses[-1] * 100.0 < losses[0], (
        f"Bode MSE only {losses[0]} -> {losses[-1]}"
    )
