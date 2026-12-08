"""Compiled lockstep Harmonic Balance (periodic steady state) and its exact
frequency-domain adjoint.

Run with ``pytest -s`` to see the adjoint-vs-finite-difference timings.
"""

import time

import numpy as np
import pytest

import zym

F0 = 1.0e6
VT = 0.025852

#: Electrical parameters of the diode clipper, by name.
CLIPPER = {
    "amp": 2.0,  # sine amplitude (V)
    "voff": 0.05,  # sine offset (V)
    "r": 50.0,  # series resistor (ohm)
    "is": 1.0e-12,  # diode saturation current (A)
    "nvt": 2.0 * VT,  # diode thermal voltage n*VT (V)
    "cjo": 1.0e-12,  # zero-bias junction capacitance (F)
    "vj": 0.7,  # built-in potential (V)
    "m": 0.35,  # grading coefficient
    "tt": 0.5e-9,  # transit time (s)
    "c": 1.0e-9,  # shunt capacitance (F)
}

SOLVERS = ("direct_sparse", "gmres")


def simd_modes():
    """`'off'` and `'auto'` everywhere, `'avx2'` where the CPU has it."""
    modes = ["off", "auto"]
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            if "avx2" in cpuinfo.read():
                modes.append("avx2")
    except OSError:
        pass
    return tuple(modes)


def build_clipper(net):
    """Series R, diode with junction charge, shunt C, symbolic sine drive."""
    vin = net.node("vin")
    out = net.node("out")
    net.add_vsrc_sine_expr(vin, 0, "voff", "amp", F0)
    net.add_resistor(vin, out, "r")
    net.add_diode_with_cap(out, 0, "is", "nvt", "cjo", "vj", "m", 0.5, "tt")
    net.add_capacitor(out, 0, "c")
    return out


def clipper(harmonics=7, linear_solver="auto", mode="auto", **tolerances):
    net = zym.NonlinearNetlist()
    out = build_clipper(net)
    plan = net.compile_hb_plan(
        F0, harmonics, linear_solver=linear_solver, mode=mode, **tolerances
    )
    return net, plan, out


def corner(plan, **overrides):
    """CLIPPER values in the plan's parameter order."""
    values = dict(CLIPPER)
    values.update(overrides)
    return np.array([values[name] for name in plan.param_names], dtype=np.float64)


def probe_row(spectrum, plan, probe):
    """Packed `[c_0, c_1, s_1, ..., c_H, s_H]` spectrum of one unknown."""
    return np.asarray(spectrum).reshape(-1, plan.spectrum_len)[probe]


def full_spectrum(plan, row, probe):
    """A one-probe spectrum padded to the plan's `solution_len`."""
    k = plan.spectrum_len
    return np.concatenate([np.zeros(probe * k), row, np.zeros(plan.solution_len - (probe + 1) * k)])


def coefficients(row, num_harmonics):
    """`(c, s)` cosine / sine coefficient arrays of one packed spectrum."""
    c = np.zeros(num_harmonics + 1)
    s = np.zeros(num_harmonics + 1)
    c[0] = row[0]
    c[1:] = row[1::2]
    s[1:] = row[2::2]
    return c, s


def thd_and_cotangent(row, num_harmonics):
    """THD of one packed spectrum and `dTHD / d(coefficient)`."""
    c, s = coefficients(row, num_harmonics)
    distortion = np.sqrt(np.sum(c[2:] ** 2 + s[2:] ** 2))
    fundamental = np.hypot(c[1], s[1])
    thd = distortion / fundamental
    d = np.zeros(row.size)
    for h in range(2, num_harmonics + 1):
        d[2 * h - 1] = c[h] / (distortion * fundamental)
        d[2 * h] = s[h] / (distortion * fundamental)
    d[1] = -thd * c[1] / fundamental**2
    d[2] = -thd * s[1] / fundamental**2
    return thd, d


def thd_of_row(plan, row, probe):
    return plan.thd(full_spectrum(plan, row, probe), probe)


def test_linear_lowpass_matches_the_analytic_transfer():
    net = zym.NonlinearNetlist()
    vin = net.node("vin")
    out = net.node("out")
    net.add_vsrc_sine_expr(vin, 0, 0.0, "amp", F0)
    net.add_resistor(vin, out, "r")
    net.add_capacitor(out, 0, "c")
    plan = net.compile_hb_plan(F0, 6, gmin=0.0)
    assert plan.unknowns == 3
    assert plan.num_harmonics == 6
    assert plan.spectrum_len == 13
    assert plan.solution_len == 3 * 13
    assert plan.num_samples == 32
    assert plan.fundamental == F0
    # `auto` resolves to the direct sparse solver on a small linear circuit.
    assert plan.linear_solver == "direct_sparse"
    assert not plan.is_matrix_free
    assert plan.num_devices == 0
    assert plan.num_waveforms == 1
    assert plan.time_step == pytest.approx(1.0 / (32 * F0), rel=1e-15)
    assert plan.param_names == ["amp", "r", "c"]
    times = np.asarray(plan.sample_times())
    assert times.shape == (plan.num_samples,)
    assert np.allclose(times, np.arange(plan.num_samples) * plan.time_step, atol=0, rtol=1e-15)
    into = np.zeros(plan.num_samples)
    plan.sample_times_into(into)
    assert np.array_equal(into, times)

    amp, r, c = 2.0, 1.0e3, 470e-12
    x = np.asarray(plan.solve_single([amp, r, c]))
    # `amp * sin(w t)` has phasor `-j amp`: `(c_1, s_1) = (0, amp)`.
    source = probe_row(x, plan, vin - 1)
    assert source[1] == pytest.approx(0.0, abs=1e-12)
    assert source[2] == pytest.approx(amp, rel=1e-12, abs=0.0)
    assert np.max(np.abs(source[0:1])) < 1e-12
    assert np.max(np.abs(source[3:])) < 1e-12
    # H = 1 / (1 + j w R C); the phasor is `V = c_1 - j s_1`.
    h = 1.0 / (1.0 + 1j * 2 * np.pi * F0 * r * c)
    v = h * (-1j * amp)
    probe = out - 1
    row = probe_row(x, plan, probe)
    assert row[1] == pytest.approx(v.real, rel=1e-9, abs=1e-13)
    assert row[2] == pytest.approx(-v.imag, rel=1e-9, abs=1e-13)
    # A linear circuit generates nothing else.
    assert abs(row[0]) < 1e-12
    assert np.max(np.abs(row[3:])) < 1e-12
    assert plan.thd(x, probe) < 1e-12
    magnitude, phase = plan.harmonic_mag_phase(x, probe, 1)
    assert magnitude == pytest.approx(amp * abs(h), rel=1e-9)
    assert phase == pytest.approx(np.angle(v), abs=1e-8)
    assert plan.harmonic_dbm(x, probe, 1) == pytest.approx(
        10 * np.log10(magnitude**2 / 100e-3), rel=1e-8
    )
    assert plan.harmonic_dbm(x, probe, 1, 75.0) == pytest.approx(
        10 * np.log10(magnitude**2 / 150e-3), rel=1e-8
    )
    assert plan.harmonic_mag_phase(x, probe, 0) == (pytest.approx(0.0, abs=1e-12), 0.0)
    # A list is accepted where a buffer is expected.
    assert np.array_equal(np.asarray(plan.solve_single((amp, r, c))), x)


def test_zero_copy_batch_matches_allocating_and_single_solves():
    _, plan, out = clipper()
    probe = out - 1
    amplitudes = [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]
    corners = np.array([corner(plan, amp=a) for a in amplitudes])
    out_buf = np.full((len(amplitudes), plan.solution_len), np.nan)
    stats = plan.solve_batch_into(corners, len(amplitudes), out_buf)
    assert stats["cases"] == len(amplitudes)
    assert stats["converged"] == len(amplitudes)
    assert stats["failed"] == 0
    assert stats["converged_mask"] == [True] * len(amplitudes)
    assert stats["iterations"].shape == (len(amplitudes),)
    assert np.all(stats["iterations"] >= 2)
    assert np.all(stats["residuals"] < 1e-9)
    assert not np.any(np.isnan(out_buf))

    batch = plan.solve_batch(corners, len(amplitudes))
    assert batch["solutions"].shape == (len(amplitudes) * plan.solution_len,)
    assert np.allclose(batch["solutions"].reshape(out_buf.shape), out_buf, atol=0, rtol=1e-13)
    # The cold single solves land on the same periodic steady state.
    for i in range(len(amplitudes)):
        single = np.asarray(plan.solve_single(corners[i]))
        assert np.allclose(single, out_buf[i], atol=1e-10, rtol=1e-9)
        into = np.zeros(plan.solution_len)
        single_stats = plan.solve_single_into(corners[i], into)
        assert single_stats["failed"] == 0
        assert single_stats["iterations"].shape == (1,)
        assert np.array_equal(into, single)
    # Distortion grows with the drive; the small drive is nearly linear.
    thds = [plan.thd(out_buf[i], probe) for i in range(len(amplitudes))]
    assert thds == sorted(thds)
    assert thds[0] < 1e-3
    assert thds[-1] > 0.2


def test_nonlinear_spectra_cross_validate_against_the_transient():
    # 15 harmonics: enough of the hard-clipped waveform that the comparison
    # measures the two engines rather than the harmonic truncation.
    _, plan, out = clipper(harmonics=15)
    probe = out - 1
    params = corner(plan)
    row = probe_row(plan.solve_single(params), plan, probe)
    top = np.max(np.abs(row))

    # Periodic steady state of the very same circuit through the transient
    # engine, then a Fourier analysis of its last complete period.
    net = zym.NonlinearNetlist()
    out_t = build_clipper(net)
    tran = net.compile_transient_plan(
        method="bdf2",
        ic="dc",
        abs_tol_v=1e-12,
        rel_tol_v=1e-12,
        abs_tol_i=1e-14,
    )
    periods, per = 16, 2048
    values = tran.solve_fixed_step(
        params, periods / F0, periods * per, [out_t - 1]
    )["values"]
    last = values[-(per + 1) : -1]
    sample = np.arange(per)
    assert abs(row[0] - np.mean(last)) < 5e-5 * top
    for h in (1, 2, 3, 4):
        angle = 2 * np.pi * h * sample / per
        c_h = 2 * np.mean(last * np.cos(angle))
        s_h = 2 * np.mean(last * np.sin(angle))
        assert abs(row[2 * h - 1] - c_h) < 2e-4 * top, (h, row[2 * h - 1], c_h)
        assert abs(row[2 * h] - s_h) < 2e-4 * top, (h, row[2 * h], s_h)
    # ... and the band-limited HB waveform is that period (the truncated
    # harmonics above 15 show up only near the sharp knee).
    times = sample / (per * F0)
    synthesised = row[0] + sum(
        row[2 * h - 1] * np.cos(2 * np.pi * h * F0 * times)
        + row[2 * h] * np.sin(2 * np.pi * h * F0 * times)
        for h in range(1, plan.num_harmonics + 1)
    )
    assert np.max(np.abs(synthesised - last)) < 1e-2 * top

    # Seven harmonics truncate the sharp knee: a far larger gap.
    _, coarse, coarse_out = clipper(harmonics=7)
    coarse_row = probe_row(coarse.solve_single(params), coarse, coarse_out - 1)
    angle = 2 * np.pi * sample / per
    reference = (2 * np.mean(last * np.cos(2 * angle)), 2 * np.mean(last * np.sin(2 * angle)))

    def gap(r):
        return abs(r[3] - reference[0]) + abs(r[4] - reference[1])

    assert gap(coarse_row) > 5 * gap(row)


def fd_sensitivities(plan, base, probe):
    """`d(probe spectrum) / d(param)` by Richardson-extrapolated central
    differences (`O(h^4)`), one relative percent per step."""
    k = plan.spectrum_len
    step = 1.0e-2

    def at(q, sign, relative):
        p = base[q]
        delta = p * np.expm1(sign * relative) if p != 0.0 else sign * relative
        plus = base.copy()
        plus[q] = p + delta
        return probe_row(plan.solve_single(plus), plan, probe), delta

    out = np.zeros((base.size, k))
    for q in range(base.size):
        cp, cp_d = at(q, 1.0, step)
        cm, cm_d = at(q, -1.0, step)
        fp, fp_d = at(q, 1.0, step / 2.0)
        fm, fm_d = at(q, -1.0, step / 2.0)
        coarse = (cp - cm) / (cp_d - cm_d)
        fine = (fp - fm) / (fp_d - fm_d)
        out[q] = (4.0 * fine - coarse) / 3.0
    return out


def test_exact_adjoint_matches_finite_differences():
    tolerances = dict(abs_tol_i=1e-14, abs_tol_v=1e-13, rel_tol_v=1e-12)
    _, plan, out = clipper(harmonics=7, linear_solver="direct_sparse", **tolerances)
    probe = out - 1
    base = corner(plan)
    n, k = plan.num_params, plan.spectrum_len

    probes = np.zeros((1, k))
    sens = np.zeros((1, k, n))
    stats = plan.solve_batch_sensitivities_into(base.reshape(1, n), [probe], probes, sens)
    assert stats["failed"] == 0
    assert np.array_equal(probes[0], probe_row(plan.solve_single(base), plan, probe))

    truth = fd_sensitivities(plan, base, probe)
    worst = 0.0
    for q in range(n):
        scale = np.max(np.abs(truth[q]))
        assert scale > 1e-9, plan.param_names[q]
        for j in range(k):
            adj = sens[0, j, q]
            error = abs(adj - truth[q, j]) / scale
            # Roundoff floor of a difference of two solves: ~1e-14 of the
            # spectrum over the induced change `scale * p * step`.
            floor = 1e-14 / (scale * abs(base[q]) * 1.0e-2)
            assert error < 1e-5 + floor, (
                plan.param_names[q], j, adj, truth[q, j], error, floor,
            )
            worst = max(worst, min(error, 1e-6))
    assert worst < 1e-5

    # The VJP is the same Jacobian contracted with a cotangent.
    weights = np.arange(k) / 3.0 - 2.0
    vjp_probes = np.zeros((1, k))
    grads = np.zeros((1, n))
    stats = plan.solve_batch_vjp_into(
        base.reshape(1, n), [probe], weights.reshape(1, k), vjp_probes, grads
    )
    assert stats["cases"] == 1 and stats["failed"] == 0
    assert np.array_equal(vjp_probes[0], probes[0])
    want = weights @ sens[0]
    for q in range(n):
        scale = np.max(np.abs(truth[q]))
        assert abs(grads[0, q] - want[q]) < 1e-9 * scale, plan.param_names[q]

    # Transpose GMRES reaches the same gradient.
    _, gmres, gmres_out = clipper(
        harmonics=7, linear_solver="gmres", gmres_tol=1e-12, **tolerances
    )
    gmres_grads = np.zeros((1, n))
    gmres_probes = np.zeros((1, k))
    gmres_stats = gmres.solve_batch_vjp_into(
        base.reshape(1, n), [gmres_out - 1], weights.reshape(1, k), gmres_probes, gmres_grads
    )
    assert gmres_stats["failed"] == 0
    top = np.max(np.abs(grads))
    assert np.max(np.abs(gmres_grads - grads)) < 1e-8 * top
    # The allocating wrappers agree bit for bit.
    alloc = plan.solve_batch_vjp(base, [probe], weights)
    assert np.array_equal(alloc["param_grads"], grads[0])
    alloc = plan.solve_batch_sensitivities(base, [probe])
    assert np.array_equal(alloc["sensitivities"].reshape(k, n), sens[0])


def test_vjp_batches_are_consistent_per_corner():
    _, plan, out = clipper()
    probe = out - 1
    n, k = plan.num_params, plan.spectrum_len
    amplitudes = [0.5, 2.0, 5.0]
    corners = np.array([corner(plan, amp=a) for a in amplitudes])
    cotangents, spectra = [], []
    for i in range(len(amplitudes)):
        row = probe_row(plan.solve_single(corners[i]), plan, probe)
        thd, d = thd_and_cotangent(row, plan.num_harmonics)
        # The NumPy THD formula is the plan's.
        assert thd_of_row(plan, row, probe) == pytest.approx(thd, rel=1e-12)
        cotangents.append(d)
        spectra.append(row)

    probes = np.zeros((len(amplitudes), k))
    grads = np.zeros((len(amplitudes), n))
    stats = plan.solve_batch_vjp_into(corners, [probe], np.array(cotangents), probes, grads)
    assert stats["failed"] == 0
    assert np.allclose(probes, spectra, atol=1e-12, rtol=1e-12)
    # Per corner: the same gradient as a one-corner batch and as the full
    # Jacobian contracted with the cotangent.
    sens = np.zeros((1, k, n))
    single = np.zeros((1, n))
    one = np.zeros((1, k))
    for i in range(len(amplitudes)):
        plan.solve_batch_vjp_into(
            corners[i : i + 1], [probe], np.array([cotangents[i]]), one, single
        )
        assert np.allclose(single[0], grads[i], atol=1e-12, rtol=1e-9)
        plan.solve_batch_sensitivities_into(corners[i : i + 1], [probe], one, sens)
        assert np.allclose(cotangents[i] @ sens[0], grads[i], atol=1e-12, rtol=1e-9)

    # `dTHD/dp` really is a gradient: a central finite difference agrees.
    def thd_of(params):
        return thd_of_row(plan, probe_row(plan.solve_single(params), plan, probe), probe)

    base = corners[1]
    scale = np.max(np.abs(grads[1]))
    for q in range(n):
        h = 1e-3 * abs(base[q])
        step = np.zeros(n)
        step[q] = h
        fd = (thd_of(base + step) - thd_of(base - step)) / (2 * h)
        assert abs(fd - grads[1, q]) < 1e-6 * scale + 1e-4 * abs(fd), (
            plan.param_names[q], fd, grads[1, q]
        )


SPICE_CLIPPER = """\
* D1N4148 clipper at 1 MHz with a live sine amplitude / offset
.param amp=2 voff=0.05
Vin in 0 SIN({voff} {amp} 1meg)
R1 in out 100
D1 out 0 D1N4148
.model D1N4148 D(IS=2.52n N=1.752 CJO=4p VJ=0.7 M=0.333 TT=5n)
.hb 1meg 7
.end
"""


def test_spice_hb_deck_uses_the_directive():
    circuit = zym.parse_spice(SPICE_CLIPPER, symbolic_params=["amp", "voff"])
    assert circuit.analyses() == [("hb", F0, 7)]
    assert circuit.param_default("amp") == 2.0
    plan = circuit.compile_hb_plan()
    assert plan.fundamental == F0 and plan.num_harmonics == 7
    assert plan.param_names == ["amp", "voff"]
    probe = circuit.node_id("out") - 1
    x = np.asarray(plan.solve_single([2.0, 0.05]))
    assert 0.1 < plan.thd(x, probe) < 0.3

    # The hand-built twin gives the same spectrum, and explicit arguments
    # override the directive.
    net = zym.NonlinearNetlist()
    vin = net.node("vin")
    out = net.node("out")
    net.add_param("amp")
    net.add_param("voff")
    net.add_vsrc_sine_expr(vin, 0, "voff", "amp", F0)
    net.add_resistor(vin, out, 100.0)
    net.add_diode_with_cap(
        out, 0, 2.52e-9, 1.752 * 0.025_864_917_007_157_463, 4.0e-12, 0.7, 0.333, 0.5, 5.0e-9
    )
    twin = net.compile_hb_plan(F0, 7)
    assert np.allclose(plan.solve_single([2.0, 0.05]), twin.solve_single([2.0, 0.05]), atol=1e-11)
    overridden = circuit.compile_hb_plan(f0=2.0e6, harmonics=3)
    assert overridden.fundamental == 2.0e6 and overridden.num_harmonics == 3

    # The live amplitude stays differentiable through the deck ...
    grads = np.zeros((1, 2))
    probes = np.zeros((1, plan.spectrum_len))
    cotangent = np.zeros(plan.spectrum_len)
    cotangent[3] = 1.0  # d(c_2) / dp
    stats = plan.solve_batch_vjp_into(
        np.array([[2.0, 0.05]]), [probe], cotangent.reshape(1, -1), probes, grads
    )
    assert stats["failed"] == 0
    def c2(amp):
        return probe_row(plan.solve_single([amp, 0.05]), plan, probe)[3]

    # A plain 1 % central difference carries its own O(h^2) truncation error.
    assert grads[0, 0] == pytest.approx((c2(2.02) - c2(1.98)) / 0.04, rel=1e-4)

    # ... a static deck keeps the host-evaluated SINE with the same solution
    # ...
    static_deck = SPICE_CLIPPER.replace("{voff} {amp}", "0.05 2").replace(
        ".param amp=2 voff=0.05\n", ""
    )
    static_plan = zym.parse_spice(static_deck).compile_hb_plan()
    assert static_plan.num_params == 0
    assert np.allclose(static_plan.solve_single(), x, atol=1e-11)
    # ... and `.op` on the live deck sees the offset.
    dc = np.asarray(circuit.compile_dc_plan().solve_single([2.0, 0.05]))
    assert dc[circuit.node_id("in") - 1] == pytest.approx(0.05, abs=1e-12)


def test_shape_and_aliasing_errors_are_reported():
    _, plan, out = clipper()
    n = plan.num_params
    k = plan.spectrum_len
    probe = out - 1
    base = corner(plan)
    solution = np.zeros(plan.solution_len)
    cotangent = np.zeros((1, k))
    with pytest.raises(ValueError, match="expected 10 parameter values, got 3"):
        plan.solve_single(np.zeros(3))
    with pytest.raises(ValueError, match="expected 20 parameter values, got 11"):
        plan.solve_batch_into(np.zeros(n + 1), 2, np.zeros(2 * plan.solution_len))
    with pytest.raises(ValueError, match="output buffer needs"):
        plan.solve_batch_into(base, 1, np.zeros(plan.solution_len - 1))
    with pytest.raises(ValueError, match="output buffer needs"):
        plan.solve_single_into(base, np.zeros(3))
    with pytest.raises(ValueError, match="whole number of 10-value corner rows"):
        plan.solve_batch_vjp_into(
            np.zeros(n + 1), [probe], cotangent, np.zeros((1, k)), np.zeros((1, n))
        )
    with pytest.raises(ValueError, match="d_loss needs"):
        plan.solve_batch_vjp_into(
            base.reshape(1, n),
            [probe],
            np.zeros((1, k - 1)),
            np.zeros((1, k)),
            np.zeros((1, n)),
        )
    with pytest.raises(ValueError, match="probe 99 is outside"):
        plan.harmonic_mag_phase(solution, 99, 1)
    with pytest.raises(ValueError, match="harmonic 8 exceeds"):
        plan.harmonic_mag_phase(solution, probe, 8)
    with pytest.raises(ValueError, match="spectrum needs"):
        plan.thd(np.zeros(3), probe)
    with pytest.raises(ValueError, match="output buffer needs"):
        plan.reconstruct_waveform_into(solution, probe, np.zeros(3))
    # Inputs may not overlap an output, and outputs may not overlap each
    # other; disjoint views of one array are fine.
    with pytest.raises(ValueError, match="overlaps input"):
        shared = np.zeros(plan.solution_len)
        plan.solve_batch_into(shared[:n], 1, shared)
    with pytest.raises(ValueError, match="overlaps input"):
        shared = np.zeros(k)
        plan.solve_batch_vjp_into(base, [probe], shared, shared.reshape(1, k), np.zeros((1, n)))
    with pytest.raises(ValueError, match="overlaps output"):
        shared = np.zeros(k)
        plan.solve_batch_vjp_into(
            base, [probe], cotangent, shared.reshape(1, k), shared[:n].reshape(1, n)
        )
    disjoint = np.zeros(n + plan.solution_len)
    disjoint[:n] = base
    plan.solve_batch_into(disjoint[:n], 1, disjoint[n:])
    assert np.allclose(disjoint[n:], plan.solve_single(base), atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError, match="spectrum buffer is too short"):
        plan.residual_into(np.zeros(3), base, solution)
    with pytest.raises(ValueError, match="expected 10 parameter values, got 3"):
        plan.residual_into(solution, np.zeros(3), np.zeros(plan.solution_len))
    with pytest.raises(ValueError, match="output buffer needs"):
        plan.residual_into(solution, base, np.zeros(3))
    with pytest.raises(ValueError, match="sweep parameter 99 out of range"):
        plan.solve_sweep_into(99, [1.0], base, solution)
    with pytest.raises(ValueError, match="expected 10 base parameters, got 9"):
        plan.solve_sweep_into(0, [1.0], base[:-1], solution)

    empty = zym.NonlinearNetlist()
    with pytest.raises(ValueError, match="finite and positive"):
        empty.compile_hb_plan(0.0, 7)
    with pytest.raises(ValueError, match="at least 1"):
        empty.compile_hb_plan(F0, 0)
    with pytest.raises(ValueError, match="linear_solver must be"):
        empty.compile_hb_plan(F0, 7, linear_solver="cholesky")
    with pytest.raises(ValueError, match="mode must be"):
        empty.compile_hb_plan(F0, 7, mode="sse")
    with pytest.raises(ValueError, match=r"\.hb needs `f0 nharm`"):
        zym.parse_spice("V1 in 0 1\n.hb 1meg\n.end\n")
    with pytest.raises(ValueError, match="finite and positive"):
        zym.parse_spice("V1 in 0 1\n.hb 0 7\n.end\n")
    with pytest.raises(ValueError, match="at least 1"):
        zym.parse_spice("V1 in 0 1\n.hb 1meg 0\n.end\n")
    with pytest.raises(ValueError, match="needs f0 and harmonics"):
        zym.parse_spice("V1 in 0 1\n.op\n.end\n").compile_hb_plan()
    # (the first line of a deck is its title, as in every SPICE dialect)
    with pytest.raises(ValueError, match="t_delay"):
        zym.parse_spice(
            "* delayed live sine\nV1 in 0 SIN(0 {amp} 1meg 1n)\nR1 in 0 1k\n",
            symbolic_params=["amp"],
        )


def test_sweep_matches_the_batch_and_reports_iterations():
    _, plan, out = clipper()
    i_amp = plan.param_names.index("amp")
    amplitudes = np.linspace(0.5, 6.0, 19)
    base = corner(plan, amp=0.0)
    out_buf = np.full((amplitudes.size, plan.solution_len), np.nan)
    stats = plan.solve_sweep_into(i_amp, amplitudes, base, out_buf)
    assert stats["cases"] == amplitudes.size
    assert stats["failed"] == 0
    assert stats["iterations"].shape == (amplitudes.size,)
    assert stats["converged_mask"] == [True] * amplitudes.size
    assert not np.any(np.isnan(out_buf))
    corners = np.array([corner(plan, amp=a) for a in amplitudes])
    cold = plan.solve_batch_into(corners, amplitudes.size, np.zeros_like(out_buf))
    assert np.allclose(
        out_buf,
        np.asarray(plan.solve_batch(corners, amplitudes.size)["solutions"]).reshape(out_buf.shape),
        atol=1e-10,
        rtol=1e-9,
    )
    # Warm-starting from the previous sweep point never costs more Newton
    # iterations than the cold batch.
    assert stats["avg_iterations"] <= cold["avg_iterations"]
    alloc = plan.solve_sweep(i_amp, amplitudes, base)
    assert np.array_equal(alloc["solutions"].reshape(out_buf.shape), out_buf)
    assert plan.solve_sweep(i_amp, [0.5], base)["solutions"].shape == (plan.solution_len,)


def test_solvers_and_simd_modes_agree():
    _, reference, out = clipper(harmonics=7, linear_solver="direct_sparse", mode="off")
    probe = out - 1
    amplitudes = [0.5, 2.0, 5.0]
    corners = np.array([corner(reference, amp=a) for a in amplitudes])
    spectra = np.asarray(
        reference.solve_batch(corners, len(amplitudes))["solutions"]
    ).reshape(len(amplitudes), -1)
    weights = np.ones((len(amplitudes), reference.spectrum_len))
    grads = np.asarray(reference.solve_batch_vjp(corners, [probe], weights)["param_grads"])
    for solver in SOLVERS:
        for mode in simd_modes():
            _, plan, other = clipper(harmonics=7, linear_solver=solver, mode=mode)
            assert other == out
            assert plan.linear_solver == solver
            assert plan.is_matrix_free == (solver == "gmres")
            assert plan.lanes >= 1
            got = np.asarray(
                plan.solve_batch(corners, len(amplitudes))["solutions"]
            ).reshape(spectra.shape)
            assert np.allclose(got, spectra, atol=1e-9, rtol=1e-9), (solver, mode)
            got_grads = np.asarray(
                plan.solve_batch_vjp(corners, [probe], weights)["param_grads"]
            )
            assert np.allclose(got_grads, grads, atol=1e-8, rtol=1e-7), (solver, mode)


def test_waveform_reconstruction_sample_times_and_residual():
    _, plan, out = clipper(harmonics=7)
    probe = out - 1
    params = corner(plan)
    x = np.asarray(plan.solve_single(params))
    row = probe_row(x, plan, probe)
    times = np.asarray(plan.sample_times())
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(plan.time_step * (plan.num_samples - 1), rel=1e-15)
    wave = np.asarray(plan.reconstruct_waveform(x, probe))
    analytic = row[0] + sum(
        row[2 * h - 1] * np.cos(2 * np.pi * h * F0 * times)
        + row[2 * h] * np.sin(2 * np.pi * h * F0 * times)
        for h in range(1, plan.num_harmonics + 1)
    )
    assert np.max(np.abs(wave - analytic)) < 1e-12
    into = np.full(plan.num_samples + 5, np.nan)
    plan.reconstruct_waveform_into(x, probe, into)
    assert np.array_equal(into[: plan.num_samples], wave)
    assert np.isnan(into[plan.num_samples:]).all()
    # The reconstructed source waveform is the sine itself (`vin` is unknown 0).
    source = np.asarray(plan.reconstruct_waveform(x, 0))
    assert np.max(
        np.abs(source - (CLIPPER["voff"] + CLIPPER["amp"] * np.sin(2 * np.pi * F0 * times)))
    ) < 1e-9
    # The residual of a converged solution is at the solver tolerance ...
    residual = np.zeros(plan.solution_len)
    plan.residual_into(x, params, residual)
    assert plan.residual_inf_norm(x, params) == pytest.approx(
        np.max(np.abs(residual)), rel=1e-6, abs=1e-20
    )
    assert np.max(np.abs(residual)) < 1e-11
    # ... and a perturbed spectrum has a much larger one.
    bad = x + 1e-3 * np.cos(np.arange(x.size))
    assert plan.residual_inf_norm(bad, params) > 1e-6
    # THD is scale invariant and NaN without a fundamental.
    assert plan.thd(2.0 * x, probe) == pytest.approx(plan.thd(x, probe), rel=1e-12)
    assert np.isnan(plan.thd(np.zeros(plan.solution_len), probe))


def test_numpy_adam_reduces_thd_ten_fold():
    """Pure-NumPy Adam on the clipper's design parameters, driven by the
    exact adjoint: 60 steps cut THD by more than 10x while the output
    fundamental stays within 20 % of where it started."""
    # The scalar backend keeps the trajectory identical on every machine.
    _, plan, out = clipper(
        harmonics=7,
        linear_solver="direct_sparse",
        mode="off",
        abs_tol_i=1e-14,
        abs_tol_v=1e-13,
        rel_tol_v=1e-12,
    )
    probe = out - 1
    names = list(plan.param_names)
    # Optimise the electrical design parameters in log space; the drive
    # (`amp`, `voff`) stays fixed and the bounds keep the design realistic.
    design = ["r", "c", "is", "nvt", "cjo", "vj", "m", "tt"]
    index = np.array([names.index(name) for name in design])
    start = np.array([CLIPPER[name] for name in design])
    lo = start * np.array([1.0, 1.0, 1.0e-3, 0.9, 0.5, 0.95, 0.9, 0.5])
    hi = start * np.array([20.0, 20.0, 2.0, 1.1, 2.0, 1.05, 1.1, 2.0])
    base = corner(plan)
    k = plan.spectrum_len
    probes = np.zeros((1, k))
    grads = np.zeros((1, plan.num_params))
    # THD alone has a degenerate optimum (shrink the signal), so the loss
    # keeps the fundamental within a +-20 % band around its starting value.
    band, weight = 0.2, 50.0

    def evaluate(logp, want_grad, v1_start=None):
        params = base.copy()
        params[index] = np.exp(logp)
        row = probe_row(plan.solve_single(params), plan, probe)
        thd, cotangent = thd_and_cotangent(row, plan.num_harmonics)
        if not want_grad:
            return thd, np.hypot(row[1], row[2]), None
        # d(loss) / d(coefficient) by NumPy, then one exact adjoint VJP.
        ratio = np.hypot(row[1], row[2]) / v1_start
        loss = thd + weight * (
            max(0.0, ratio - (1.0 + band)) ** 2 + max(0.0, (1.0 - band) - ratio) ** 2
        )
        d_loss_d_v1 = (
            weight
            * (2.0 * max(0.0, ratio - (1.0 + band)) - 2.0 * max(0.0, (1.0 - band) - ratio))
            / v1_start
        )
        v1 = np.hypot(row[1], row[2])
        cotangent[1] += d_loss_d_v1 * row[1] / v1
        cotangent[2] += d_loss_d_v1 * row[2] / v1
        stats = plan.solve_batch_vjp_into(
            params.reshape(1, -1), [probe], cotangent.reshape(1, -1), probes, grads
        )
        assert stats["failed"] == 0
        # Chain rule back to log space, restricted to the design parameters.
        return loss, v1, grads[0, index] * np.exp(logp)

    logp = np.log(start)
    first_thd, v1_start, _ = evaluate(logp, False)
    m = np.zeros(len(design))
    v = np.zeros(len(design))
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr = 0.1
    losses = []
    best = (np.inf, logp)
    for step in range(60):
        loss, _, grad = evaluate(logp, True, v1_start)
        losses.append(loss)
        best = min(best, (loss, logp))
        t = step + 1
        m = beta1 * m + (1.0 - beta1) * grad
        v = beta2 * v + (1.0 - beta2) * grad * grad
        logp = np.clip(
            logp - lr * (m / (1.0 - beta1**t)) / (np.sqrt(v / (1.0 - beta2**t)) + eps),
            np.log(lo),
            np.log(hi),
        )
    last_thd, v1_end, _ = evaluate(best[1], False)
    ratio = first_thd / last_thd
    assert losses[-1] < losses[0]
    assert ratio > 10.0, (first_thd, last_thd, ratio)
    assert 0.78 <= v1_end / v1_start <= 1.22, v1_end / v1_start
    final = np.exp(best[1])
    assert np.all(final >= lo * 0.999) and np.all(final <= hi * 1.001)

    # The forward THD agrees with the NumPy formula at the optimum.
    params = base.copy()
    params[index] = final
    c, s = coefficients(probe_row(plan.solve_single(params), plan, probe), plan.num_harmonics)
    assert last_thd == pytest.approx(
        np.sqrt(np.sum(c[2:] ** 2 + s[2:] ** 2)) / np.hypot(c[1], s[1]), rel=1e-12
    )

    # Informational: one adjoint gradient against the central
    # finite-difference stencil (2 * len(design) + 1 forward solves).
    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        evaluate(best[1], True, v1_start)
    adjoint_s = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        evaluate(best[1], False)
        for q in range(len(design)):
            for sign in (1.0, -1.0):
                moved = best[1].copy()
                moved[q] += sign * 1e-4
                evaluate(moved, False)
    fd_s = (time.perf_counter() - t0) / reps
    print(
        f"\nTHD {first_thd:.4f} -> {last_thd:.5f} ({ratio:.1f}x lower), |V1| x"
        f"{v1_end / v1_start:.3f}; adjoint gradient {adjoint_s * 1e3:.3f} ms vs central "
        f"FD {fd_s * 1e3:.3f} ms ({fd_s / adjoint_s:.1f}x)"
    )
    # 17 forward solves never beat one forward solve plus one transpose solve.
    assert fd_s > 2.0 * adjoint_s
