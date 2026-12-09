"""Batch C12: compiled .noise, mutual inductance K and smooth switch S."""

import math

import numpy as np
import pytest

import zym


def test_rc_noise_plan_matches_ktr():
    deck = """RC noise
V1 in 0 dc 0 ac 1
R1 in out 1k
C1 out 0 1u
.noise v(out) V1 dec 10 1 1meg
.end
"""
    c = zym.parse_spice(deck, temp_k=300.15)
    plan = c.compile_noise_plan()
    freqs = c.noise_frequencies()
    onoise, inoise, gain = plan.solve_noise([], 1, freqs)
    assert len(onoise) == len(freqs)
    kt = 1.38064852e-23 * 300.15
    # inoise is 4kTR for the RC low-pass.
    assert np.allclose(inoise, 4 * kt * 1000.0, rtol=1e-12)
    assert plan.num_noise_sources == 1
    assert plan.noise_source_names


def test_transformer_mutual_and_switch_builders():
    net = zym.Netlist()
    a = net.node("a")
    b = net.node("b")
    g = 0
    l1 = net.add_inductor(a, g, 1e-3)
    l2 = net.add_inductor(b, g, 4e-3)
    net.add_mutual_inductance(l1, l2, 0.95)
    net.add_vsrc(a, g, 1)
    net.add_resistor(b, g, 1e3)
    ac = net.compile_ac_plan(b, g)
    h = ac.solve_omega(2 * math.pi * 1e6)
    assert abs(h[0]) > 0

    nl = zym.NonlinearNetlist()
    c = nl.node("c")
    o = nl.node("o")
    nl.add_smooth_switch(o, 0, c, 0, 10.0, 1e9, 0.0, 0.2)
    dc = nl.compile_dc_plan()
    # Control at 0 V sits above the 0 V threshold: the switch is on.
    sol = dc.solve_single([], gmin=1e-12)
    assert len(sol) == nl.num_unknowns


def test_noise_vjp_adam_sizing_loop():
    deck = """BJT noise sizing
.param rc=1k
VCC vcc 0 5
RC vcc c {rc}
VBB b 0 dc 0.65 ac 1
Q1 c b 0 QM
.model QM NPN(IS=1e-16 BF=100)
.noise v(c) VBB dec 4 1k 1meg
.end
"""
    c = zym.parse_spice(deck, symbolic_params=["rc"], temp_k=300.15)
    plan = c.compile_noise_plan()
    freqs = c.noise_frequencies()
    x = 1000.0
    lr = 5e-3
    objective0 = None
    for _ in range(50):
        rms, onoise, inoise, grads = plan.solve_integrated_noise_vjp(
            [x], 1, freqs, input_referred=True
        )
        if objective0 is None:
            objective0 = rms[0]
        x -= lr * grads[0] / max(abs(grads[0]), 1e-30) * 4000.0
        x = max(x, 10.0)
    rms, _, _, _ = plan.solve_integrated_noise_vjp(
        [x], 1, freqs, input_referred=True
    )
    assert rms[0] < objective0
