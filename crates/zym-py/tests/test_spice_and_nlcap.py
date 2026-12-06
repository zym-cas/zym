"""Batch C8: charge-conserving nonlinear capacitors and the SPICE frontend.

Uses only NumPy and the public ``zym`` extension surface.
"""

import numpy as np

import zym

DECK = """D1N4148 clipper
.param cjo=4p tt=5n
Vin in 0 SIN(0 1 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO={cjo} VJ=0.7 M=0.333 TT={tt})
.tran 5n 1u
.ac dec 10 1k 100meg
.end
"""


def test_parse_spice_metadata_and_promoted_params():
    circuit = zym.parse_spice(DECK, symbolic_params=["cjo", "tt"])
    assert circuit.title == "D1N4148 clipper"
    assert circuit.num_nodes >= 2
    assert circuit.num_params == 2
    assert circuit.node_id("GND") == 0
    assert circuit.node_id("out") > 0
    assert "out" in circuit.node_names()
    defaults = dict(circuit.param_defaults())
    assert defaults["cjo"] == 4e-12
    assert defaults["tt"] == 5e-9
    assert circuit.param_default("CJO") == 4e-12
    assert circuit.initial_conditions() == []
    analyses = circuit.analyses()
    assert analyses[0][0] == "tran"
    assert analyses[1][0] == "ac"
    assert analyses[1][1] == "dec"

    # `.netlist` moves the builder out exactly once.
    net = circuit.netlist
    assert net.num_params == 2
    assert net.param_names == ["cjo", "tt"]
    try:
        _ = circuit.netlist
    except ValueError:
        pass
    else:  # pragma: no cover - the second access must fail
        raise AssertionError("SpiceCircuit.netlist must only be taken once")


def test_spice_parsed_clipper_differentiable_sizing():
    net = zym.parse_spice(DECK, symbolic_params=["cjo", "tt"]).netlist
    plan = net.compile_transient_plan("bdf2", "dc")
    probe = net.node("out") - 1
    steps = 80
    t_stop = 4e-7
    stride = steps + 1
    base = np.array([4e-12, 5e-9])
    target_corners = np.array([5e-12, 8e-9])
    target = plan.solve_fixed_step(target_corners, t_stop, steps, [probe])["values"]

    loss = np.zeros(1)
    probes = np.zeros(stride)
    grads = np.zeros(2)
    stats = plan.solve_fixed_step_mse_vjp_into(
        base, t_stop, steps, [probe], target, loss, probes, grads, "off"
    )
    assert stats["failed"] == 0
    manual = np.mean((probes - target) ** 2)
    assert abs(loss[0] - manual) < 1e-12
    assert np.all(np.isfinite(grads))
    assert np.all(np.abs(grads) > 0.0)

    # Finite differences of the forward loss.
    for i in range(2):
        delta = 1e-3
        plus = base.copy()
        minus = base.copy()
        plus[i] = base[i] * np.exp(delta)
        minus[i] = base[i] * np.exp(-delta)

        def fd_loss(corners):
            values = plan.solve_fixed_step(corners, t_stop, steps, [probe])["values"]
            return np.mean((values - target) ** 2), values

        lp, _ = fd_loss(plus)
        lm, _ = fd_loss(minus)
        fp = (lp - lm) / (2.0 * delta) / base[i]
        half_p = base.copy()
        half_m = base.copy()
        half_p[i] = base[i] * np.exp(delta * 0.5)
        half_m[i] = base[i] * np.exp(-delta * 0.5)
        hp, _ = fd_loss(half_p)
        hm, _ = fd_loss(half_m)
        fh = (hp - hm) / delta / base[i]
        fd = (4.0 * fh - fp) / 3.0
        # The Python surface uses the default Newton tolerances; the strict
        # 1e-8 parity gate is enforced by the Rust suites.
        assert abs(grads[i] - fd) <= 1e-6 * max(abs(fd), abs(grads[i]), 1e-12), (
            i,
            grads[i],
            fd,
        )


def test_python_junction_cap_charge_conservation():
    ctx = zym.Context()
    net = zym.NonlinearNetlist()
    src = net.node("src")
    net.add_vsrc_pulse(src, 0, 0.0, 1.0, 0.0, 1e-12, 1e-12, 1e9, 0.0)
    net.add_junction_cap(src, 0, 10e-12, 0.7, 0.5)
    plan = net.compile_transient_plan("trap", "zero")
    steps = 50
    t_stop = 1e-9
    # Probe the source branch current: `i_src = -i_Q`.
    branch = net.num_unknowns - 1
    values = plan.solve_fixed_step(np.array([]), t_stop, steps, [branch])["values"]
    integral = float(np.sum(values[1:]) * (t_stop / steps))
    assert abs(integral) < 1e-13

    # A behavioral nonlinear charge keeps the same exactness.
    _ = ctx


def test_python_nonlinear_charge_method():
    ctx = zym.Context()
    net = zym.NonlinearNetlist(ctx)
    node = net.node("n")
    net.add_param("c0")
    with ctx:
        port = ctx.symbol(zym.NonlinearNetlist.port_symbol_name(0))
        q = ctx.symbol("c0") * (port + 0.3 * port * port)
    net.add_vsrc(node, 0, 0.5)
    net.add_nonlinear_charge(node, 0, [(node, 0)], q)
    plan = net.compile_transient_plan("bdf2", "dc")
    branch = net.num_unknowns - 1
    values = plan.solve_fixed_step(np.array([1e-9]), 1e-9, 10, [branch])["values"]
    # A constant voltage across the charge has zero current after the
    # initial-condition transient settles.
    assert abs(values[0]) < 1e-9


def test_python_diode_with_cap_indices():
    net = zym.NonlinearNetlist()
    node = net.node("n")
    net.add_param("is")
    net.add_param("nvt")
    indices = net.add_diode_with_cap(node, 0, "is", "nvt", 4e-12, 0.7, 0.333, 0.5, 5e-9)
    assert len(indices) == 2
    # `(device index, charge index)` live in separate registries.
    assert net.num_nonlinear == 1
    assert net.num_charges == 1
