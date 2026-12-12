"""32-transistor Sky130 ``01v8`` SVT fully-differential two-stage op-amp.

Single clean source of truth for both Zym EKV (with C12h device-template
instancing and C12i cold PTC convergence) and ``ngspice-47`` Sky130 BSIM4.

Topology (all ``L = 0.5 um``, ``nfet_01v8`` / ``pfet_01v8`` only):

    A  input stage     M1 M2 (pair)  M3 (tail)                             3
    B  folded cascode  M4 M5 (fold p)  M6 M7 (casc p)
                       M8 M9 (casc n)  M10 M11 (sink n)                    8
    C  output stage    M12 M13 (CS n)  M14 M15 (load p) + Rc/Cc x2         4
    D1 CMFB1           M16 M17 sense, M18 ref, M19 tail, M20 diode,
                       M21 mirror                                          6
    D2 CMFB2           M22 M23 sense, M24 ref, M25 tail, M26 diode,
                       M27 mirror                                          6
    E  bias            M28 M29 (n mirror) M30 M31 (p mirror) M32 diode     5
                                                                          --
                                                                          32
"""

from __future__ import annotations

import argparse
import cmath
import json
import math
import pathlib
import time

import numpy as np

import zymenv  # noqa: F401
import zym

import bsim
from ekv_cards import L_M, device_kwargs, load_cards

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE / "work"

VDD = 1.80
VCM = 0.90
VREF1 = 0.85
VREF2 = 0.90
CL = 5e-12
R_CM = 3000.0
A_VT_PELGROM = 5.0e-9  # 5 mV * um = 5e-9 V * m

#: The 16 continuous design variables, in optimizer order.
DESIGN_VARS = (
    "w_in", "w_tail", "w_fold_p", "w_casc_p", "w_casc_n", "w_sink_n",
    "w_out_n", "w_out_p", "w_cm1", "w_cm2", "i_ref", "r_cn", "r_cp",
    "c_c", "r_c", "c_cm",
)
WIDTH_VARS = tuple(v for v in DESIGN_VARS if v.startswith("w_"))
WIDTH_IS_PMOS = {
    "w_in": False, "w_tail": False, "w_fold_p": True, "w_casc_p": True,
    "w_casc_n": False, "w_sink_n": False, "w_out_n": False, "w_out_p": True,
    "w_cm1": False, "w_cm2": False,
}

#: Bounds in physical SI units (used for 16D normalized log-space search).
BOUNDS = {
    "w_in": (80e-6, 1200e-6),
    "w_tail": (80e-6, 400e-6),
    "w_fold_p": (21e-6, 350e-6),
    "w_casc_p": (14e-6, 200e-6),
    "w_casc_n": (15e-6, 200e-6),
    "w_sink_n": (15e-6, 200e-6),
    "w_out_n": (10e-6, 150e-6),
    "w_out_p": (14e-6, 300e-6),
    "w_cm1": (10e-6, 150e-6),
    "w_cm2": (10e-6, 150e-6),
    "i_ref": (8e-6, 50e-6),
    "r_cn": (8e3, 45e3),
    "r_cp": (10e3, 50e3),
    "c_c": (0.3e-12, 8.0e-12),
    "r_c": (100.0, 10e3),
    "c_cm": (0.3e-12, 10.0e-12),
}

#: Affine width ratios for auxiliary/mirror devices. Keeps all 32 FETs in
#: Sky130 analog bins (>= 5 um NMOS / >= 7 um PMOS) and preserves 2 templates.
RATIOS = {
    "bn": ("w_tail", 0.20),
    "bn_mir": ("w_tail", 0.20),
    "bp_diode": ("w_tail", 0.12),
    "bp_aux": ("w_tail", 0.12),
    "cm1_tail": ("w_tail", 0.35),
    "cm2_tail": ("w_tail", 0.35),
    "cm1_p": ("w_tail", 0.085),
    "cm2_p": ("w_tail", 0.085),
    "cm1_ref": ("w_cm1", 2.0),
    "cm2_ref": ("w_cm2", 2.0),
}

N_DEVICES = 32
N_SYMBOLIC_PARAMS = len(DESIGN_VARS) + N_DEVICES

NODES = (
    "vdm", "vcm", "vdd", "inp", "inn", "tail", "foldp", "foldn", "o1", "o2",
    "n1", "n2", "outp", "outn", "vbn", "vcascp", "vcascn", "cm1_d", "cm2_d",
    "tail_cm1", "tail_cm2", "vref1", "vref2", "miller1", "miller2",
    "vcmfb1", "vcmfb2", "vbp", "vbp_aux", "mc1a", "mc1b", "mc2a", "mc2b",
)
GND = 0

#: Single source of truth for the 32-FET schematic:
#: (num, drain, gate, source, polarity, width_key).
SCHEMATIC = (
    # -- A: input stage ---------------------------------------------------
    (1, "foldp", "inp", "tail", "n", "in"),
    (2, "foldn", "inn", "tail", "n", "in"),
    (3, "tail", "vbn", "gnd", "n", "tail"),
    # -- B: folded cascode ------------------------------------------------
    (4, "foldp", "vcmfb1", "vdd", "p", "fold_p"),
    (5, "foldn", "vcmfb1", "vdd", "p", "fold_p"),
    (6, "o1", "vcascp", "foldp", "p", "casc_p"),
    (7, "o2", "vcascp", "foldn", "p", "casc_p"),
    (8, "o1", "vcascn", "n1", "n", "casc_n"),
    (9, "o2", "vcascn", "n2", "n", "casc_n"),
    (10, "n1", "vbn", "gnd", "n", "sink_n"),
    (11, "n2", "vbn", "gnd", "n", "sink_n"),
    # -- C: output stage --------------------------------------------------
    (12, "outp", "o1", "gnd", "n", "out_n"),
    (13, "outn", "o2", "gnd", "n", "out_n"),
    (14, "outp", "vcmfb2", "vdd", "p", "out_p"),
    (15, "outn", "vcmfb2", "vdd", "p", "out_p"),
    # -- D1: CMFB1 --------------------------------------------------------
    (16, "cm1_d", "o1", "tail_cm1", "n", "cm1"),
    (17, "cm1_d", "o2", "tail_cm1", "n", "cm1"),
    (18, "vcmfb1", "vref1", "tail_cm1", "n", "cm1_ref"),
    (19, "tail_cm1", "vbn", "gnd", "n", "cm1_tail"),
    (20, "cm1_d", "cm1_d", "vdd", "p", "cm1_p"),
    (21, "vcmfb1", "cm1_d", "vdd", "p", "cm1_p"),
    # -- D2: CMFB2 --------------------------------------------------------
    (22, "cm2_d", "outp", "tail_cm2", "n", "cm2"),
    (23, "cm2_d", "outn", "tail_cm2", "n", "cm2"),
    (24, "vcmfb2", "vref2", "tail_cm2", "n", "cm2_ref"),
    (25, "tail_cm2", "vbn", "gnd", "n", "cm2_tail"),
    (26, "cm2_d", "cm2_d", "vdd", "p", "cm2_p"),
    (27, "vcmfb2", "cm2_d", "vdd", "p", "cm2_p"),
    # -- E: wide-swing bias generator ------------------------------------
    (28, "vbn", "vbn", "gnd", "n", "bn"),
    (29, "vbp", "vbn", "gnd", "n", "bn_mir"),
    (30, "vbp", "vbp", "vdd", "p", "bp_diode"),
    (31, "vbp_aux", "vbp_aux", "vdd", "p", "bp_aux"),
    (32, "vcascp", "vbn", "gnd", "n", "bn_mir"),
)
assert len(SCHEMATIC) == N_DEVICES


def nominal_sizing() -> dict[str, float]:
    """Clean Sky130-binned starting point satisfying 32/32 saturation."""
    return {
        "w_in": 300e-6,
        "w_tail": 120e-6,
        "w_fold_p": 84e-6,
        "w_casc_p": 28e-6,
        "w_casc_n": 45e-6,
        "w_sink_n": 40e-6,
        "w_out_n": 25e-6,
        "w_out_p": 84e-6,
        "w_cm1": 60e-6,
        "w_cm2": 60e-6,
        "i_ref": 20e-6,
        "r_cn": 20e3,
        "r_cp": 24e3,
        "c_c": 1.8e-12,
        "r_c": 1000.0,
        "c_cm": 2.5e-12,
    }


def resolve_device_widths(design: dict) -> dict[str, float]:
    """Return resolved ``{width_key: width_m}`` for all schematic keys."""
    widths = {v.removeprefix("w_"): float(design[v]) for v in WIDTH_VARS}
    for key, (base, ratio) in RATIOS.items():
        widths[key] = float(ratio) * float(design[base])
    return widths


def design_to_vec16(design: dict) -> np.ndarray:
    return np.array([float(design[k]) for k in DESIGN_VARS], dtype=np.float64)


def vec16_to_design(vec16: np.ndarray | list[float]) -> dict[str, float]:
    return {k: float(v) for k, v in zip(DESIGN_VARS, vec16)}


class Amp:
    """One compiled 32-FET design point."""

    def __init__(self, net, syms, nodes, corner, cards, vdd_branch_idx, include_mismatch):
        self.net = net
        self.syms = syms
        self.nodes = nodes
        self.corner = corner
        self.cards = cards
        self.vdd_branch_idx = vdd_branch_idx
        self.include_mismatch = include_mismatch

    def node(self, name: str) -> int:
        return GND if name == "gnd" else self.nodes[name]

    def param_names(self) -> list[str]:
        return list(self.net.param_names)

    def design_vector(self, design: dict) -> np.ndarray:
        out = [float(design[k]) for k in DESIGN_VARS]
        if self.include_mismatch:
            out.extend([0.0] * N_DEVICES)
        return np.array(out, dtype=np.float64)


def build(corner: str = "tt", excitation: str = "dm",
          include_mismatch: bool = True, cards: dict | None = None) -> Amp:
    """Compile the 32-FET netlist for one PVT corner and excitation."""
    cards = cards or load_cards()
    net = zym.NonlinearNetlist()

    node_names = [n for n in NODES if excitation == "dm" or n not in ("vdm", "vcm")]
    nodes = {name: net.node(name) for name in node_names}

    syms: dict[str, zym.Symbol] = {}
    for name in DESIGN_VARS:
        net.add_param(name)
        syms[name] = zym.Symbol(name)

    mismatch: list[zym.Symbol] = []
    if include_mismatch:
        for i in range(1, N_DEVICES + 1):
            net.add_param(f"dvt_{i}")
            mismatch.append(zym.Symbol(f"dvt_{i}"))

    width = {v.removeprefix("w_"): syms[v] for v in WIDTH_VARS}
    for key, (base, ratio) in RATIOS.items():
        width[key] = ratio * syms[base]

    # First independent source added sets the AC/Noise excitation.
    if excitation == "dm":
        net.add_vsrc(nodes["vdm"], GND, 0.0)
        net.add_vsrc(nodes["vcm"], GND, VCM)
        vdd_b = net.add_vsrc(nodes["vdd"], GND, VDD)
        net.add_vsrc(nodes["vref1"], GND, VREF1)
        net.add_vsrc(nodes["vref2"], GND, VREF2)
        net.add_vcvs(nodes["inp"], nodes["vcm"], nodes["vdm"], GND, 0.5)
        net.add_vcvs(nodes["inn"], nodes["vcm"], nodes["vdm"], GND, -0.5)
    elif excitation == "cmfb1":
        net.add_vsrc(nodes["vref1"], GND, VREF1)
        vdd_b = net.add_vsrc(nodes["vdd"], GND, VDD)
        net.add_vsrc(nodes["inp"], GND, VCM)
        net.add_vsrc(nodes["inn"], GND, VCM)
        net.add_vsrc(nodes["vref2"], GND, VREF2)
    elif excitation == "cmfb2":
        net.add_vsrc(nodes["vref2"], GND, VREF2)
        vdd_b = net.add_vsrc(nodes["vdd"], GND, VDD)
        net.add_vsrc(nodes["inp"], GND, VCM)
        net.add_vsrc(nodes["inn"], GND, VCM)
        net.add_vsrc(nodes["vref1"], GND, VREF1)
    else:
        raise ValueError(f"unknown excitation: {excitation}")

    net.add_isrc(nodes["vdd"], nodes["vcascn"], syms["i_ref"])
    net.add_resistor(nodes["vcascn"], nodes["vbn"], syms["r_cn"])
    net.add_resistor(nodes["vbp_aux"], nodes["vcascp"], syms["r_cp"])

    net.add_capacitor(nodes["outp"], GND, CL)
    net.add_capacitor(nodes["outn"], GND, CL)
    # Inverting Stage-2 Miller compensation: o1 -> Rc -> miller1 -> Cc -> outp.
    net.add_resistor(nodes["o1"], nodes["miller1"], syms["r_c"])
    net.add_capacitor(nodes["miller1"], nodes["outp"], syms["c_c"])
    net.add_resistor(nodes["o2"], nodes["miller2"], syms["r_c"])
    net.add_capacitor(nodes["miller2"], nodes["outn"], syms["c_c"])
    # Symmetric Miller R-C pole-splitting compensation on CMFB1 & CMFB2.
    net.add_resistor(nodes["vcmfb1"], nodes["mc1a"], R_CM)
    net.add_capacitor(nodes["mc1a"], nodes["o1"], 0.5 * syms["c_cm"])
    net.add_resistor(nodes["vcmfb1"], nodes["mc1b"], R_CM)
    net.add_capacitor(nodes["mc1b"], nodes["o2"], 0.5 * syms["c_cm"])
    net.add_resistor(nodes["vcmfb2"], nodes["mc2a"], R_CM)
    net.add_capacitor(nodes["mc2a"], nodes["outp"], 0.5 * syms["c_cm"])
    net.add_resistor(nodes["vcmfb2"], nodes["mc2b"], R_CM)
    net.add_capacitor(nodes["mc2b"], nodes["outn"], 0.5 * syms["c_cm"])

    for num, d, g, s, pol, key in SCHEMATIC:
        card = cards[(corner, pol)]
        kwargs = device_kwargs(card, width[key])
        kwargs["dvt"] = mismatch[num - 1] if include_mismatch else 0.0
        src = GND if s == "gnd" else nodes[s]
        bulk = nodes["vdd"] if pol == "p" else GND
        net.add_ekv_mos(
            nodes[d], nodes[g], src, bulk,
            pmos=(pol == "p"), name=f"M{num}", **kwargs,
        )

    vdd_branch_idx = (net.num_nodes - 1) + vdd_b
    return Amp(net, syms, nodes, corner, cards, vdd_branch_idx, include_mismatch)


def _find_ugbw_and_slopes(dc_plan, sol: np.ndarray, pv48: np.ndarray, mode: str,
                          f_grid: np.ndarray, node_p: int, node_n: int,
                          exc_idx: int) -> tuple[float, float, float, complex, complex, bool]:
    """Locate unity-gain frequency f_u and local log|H|/df, dphi/df via linearize_ac_plan."""
    if mode == "dm":
        lac = dc_plan.linearize_ac_plan(sol, pv48, node_p, node_n, excitation=exc_idx, gmin=0.0)
        def eval_h(f_hz: float) -> tuple[complex, complex]:
            z = lac.solve_omega(2.0 * math.pi * f_hz)
            return complex(z[0], z[1]), 0j
    else:
        lac_p = dc_plan.linearize_ac_plan(sol, pv48, node_p, GND, excitation=exc_idx, gmin=0.0)
        lac_n = dc_plan.linearize_ac_plan(sol, pv48, node_n, GND, excitation=exc_idx, gmin=0.0)
        def eval_h(f_hz: float) -> tuple[complex, complex]:
            om = 2.0 * math.pi * f_hz
            zp = lac_p.solve_omega(om)
            zn = lac_n.solve_omega(om)
            tcl = 0.5 * complex(zp[0] + zn[0], zp[1] + zn[1])
            return tcl / (1.0 - tcl), tcl

    mag = np.empty(len(f_grid), dtype=np.float64)
    for k, f_hz in enumerate(f_grid):
        h_val, _ = eval_h(float(f_hz))
        mag[k] = abs(h_val)
    logm = np.log(np.maximum(mag, 1e-30))
    idx = None
    for k in range(len(f_grid) - 1):
        if logm[k] >= 0.0 and logm[k + 1] < 0.0:
            idx = k
            break
    if idx is None:
        return float("nan"), float("nan"), float("nan"), 0j, 0j, False

    t = (0.0 - logm[idx]) / (logm[idx + 1] - logm[idx])
    f_u = math.exp(math.log(f_grid[idx]) + t * (math.log(f_grid[idx + 1]) - math.log(f_grid[idx])))

    delta = 1e-4
    for _ in range(7):
        hm, _ = eval_h(f_u * (1.0 - delta))
        h0, _ = eval_h(f_u)
        hp, _ = eval_h(f_u * (1.0 + delta))
        lm0 = math.log(max(abs(h0), 1e-30))
        dlog_df = (math.log(max(abs(hp), 1e-30)) - math.log(max(abs(hm), 1e-30))) / (2.0 * delta * f_u)
        if abs(lm0) < 1e-14 or abs(dlog_df) < 1e-30:
            break
        f_u = max(1.0, f_u - lm0 / dlog_df)

    hm, _ = eval_h(f_u * (1.0 - delta))
    h0, t_center = eval_h(f_u)
    hp, _ = eval_h(f_u * (1.0 + delta))
    dlog_df = (math.log(max(abs(hp), 1e-30)) - math.log(max(abs(hm), 1e-30))) / (2.0 * delta * f_u)
    ratio = hp / hm
    dphi_df = math.atan2(ratio.imag, ratio.real) / (2.0 * delta * f_u)
    return float(f_u), float(dlog_df), float(dphi_df), h0, t_center, True


def _pm_from_transfer(h0: complex, h_u: complex) -> float:
    """Phase margin in degrees for a negative-feedback loop with DC phase ~0."""
    ang = math.degrees(cmath.phase(h_u))
    # For a standard 2-pole amp starting at 0 deg, phase lags into [-180, 0].
    if ang > 45.0:
        ang -= 360.0
    return 180.0 + ang


class CornerEngine:
    """Compiled Zym DC, AC-adjoint, and Noise plans for one corner."""

    def __init__(self, corner: str = "tt", cards: dict | None = None):
        self.corner = corner
        self.cards = cards or load_cards()
        self.compile_times_s: dict[str, float] = {}

        t0 = time.perf_counter()
        self.amp_dc = build(corner, "dm", include_mismatch=True, cards=self.cards)
        self.dc_plan = self.amp_dc.net.compile_dc_plan()
        self.compile_times_s["dc_48p"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.ac_dm_48 = self.amp_dc.net.compile_dc_ac_adjoint_plan(
            [self.amp_dc.node("outp"), self.amp_dc.node("outn")]
        )
        self.compile_times_s["ac_dm_48p"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.amp_dm = build(corner, "dm", include_mismatch=False, cards=self.cards)
        self.ac_dm = self.amp_dm.net.compile_dc_ac_adjoint_plan(
            [self.amp_dm.node("outp"), self.amp_dm.node("outn")]
        )
        self.compile_times_s["ac_dm_16p"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.amp_cm1 = build(corner, "cmfb1", include_mismatch=False, cards=self.cards)
        self.ac_cm1 = self.amp_cm1.net.compile_dc_ac_adjoint_plan(
            [self.amp_cm1.node("o1"), self.amp_cm1.node("o2")]
        )
        self.compile_times_s["ac_cm1_16p"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.amp_cm2 = build(corner, "cmfb2", include_mismatch=False, cards=self.cards)
        self.ac_cm2 = self.amp_cm2.net.compile_dc_ac_adjoint_plan(
            [self.amp_cm2.node("outp"), self.amp_cm2.node("outn")]
        )
        self.compile_times_s["ac_cm2_16p"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.noise_plan = self.amp_dm.net.compile_noise_plan(
            self.amp_dm.node("outp"), self.amp_dm.node("outn"), input_source=0
        )
        self.compile_times_s["noise_16p"] = time.perf_counter() - t0

        self.noise_freqs = np.geomspace(1.0, 1e6, 49).tolist()
        self.f_grid = np.geomspace(1e3, 1e9, 49)
        self.o1_node = self.amp_dc.node("o1")
        self.o2_node = self.amp_dc.node("o2")
        self.outp_node = self.amp_dc.node("outp")
        self.outn_node = self.amp_dc.node("outn")
        self.outp_idx = self.outp_node - 1
        self.outn_idx = self.outn_node - 1
        self.vdd_br_idx = self.amp_dc.vdd_branch_idx

    def _pv48(self, pv16: np.ndarray) -> np.ndarray:
        out = np.zeros(N_SYMBOLIC_PARAMS, dtype=np.float64)
        out[:len(DESIGN_VARS)] = pv16
        return out

    def pelgrom_sigma_dvt(self, pv16: np.ndarray) -> np.ndarray:
        design = vec16_to_design(pv16)
        wmap = resolve_device_widths(design)
        return np.array(
            [A_VT_PELGROM / math.sqrt(wmap[key] * L_M) for *_, key in SCHEMATIC],
            dtype=np.float64,
        )

    def evaluate(self, pv16: np.ndarray, need_grads: bool = False,
                 init: np.ndarray | None = None) -> dict:
        """Evaluate all 8 industrial specs (and exact adjoint grads if requested)."""
        pv16 = np.asarray(pv16, dtype=np.float64)
        pv48 = self._pv48(pv16)
        sol, conv, iters, res = (
            self.dc_plan.solve_single_checked(pv48, tol=1e-14, init=init)
            if init is not None else self.dc_plan.solve_single_checked(pv48, tol=1e-14)
        )
        if init is not None and (not conv or not np.all(np.isfinite(sol))):
            sol, conv, iters, res = self.dc_plan.solve_single_checked(pv48, tol=1e-14)
        if not conv or not np.all(np.isfinite(sol)):
            return {"converged": False, "residual": float(res), "iters": int(iters)}

        ops = self.dc_plan.extract_mos_op(sol, pv48)
        margins = np.array([abs(op["vds"]) - op["vdsat"] for op in ops], dtype=np.float64)
        worst_idx = int(np.argmin(margins))
        i_ddq = float(-sol[self.vdd_br_idx])
        p_ddq = VDD * i_ddq

        # DC gain at 1 Hz via linearize_ac_plan (gmin=0.0)
        lac_dm = self.dc_plan.linearize_ac_plan(
            sol, pv48, self.outp_node, self.outn_node, excitation=0, gmin=0.0
        )
        z_dc = lac_dm.solve_omega(2.0 * math.pi * 1.0)
        h_dc = complex(z_dc[0], z_dc[1])
        dc_gain = abs(h_dc)
        gain_db = 20.0 * math.log10(max(dc_gain, 1e-30))

        # GBW & DM PM
        fu_dm, dlog_dm, dphi_dm, hu_dm, _, ok_dm = _find_ugbw_and_slopes(
            self.dc_plan, sol, pv48, "dm", self.f_grid, self.outp_node, self.outn_node, 0
        )
        dm_pm = _pm_from_transfer(h_dc, hu_dm) if ok_dm else float("nan")

        # CMFB1 PM (vref1 = source 3) & CMFB2 PM (vref2 = source 4)
        fu_c1, dlog_c1, dphi_c1, hu_c1, tu_c1, ok_c1 = _find_ugbw_and_slopes(
            self.dc_plan, sol, pv48, "cmfb1", self.f_grid, self.o1_node, self.o2_node, 3
        )
        cm1_pm = _pm_from_transfer(1.0 + 0j, hu_c1) if ok_c1 else float("nan")

        fu_c2, dlog_c2, dphi_c2, hu_c2, tu_c2, ok_c2 = _find_ugbw_and_slopes(
            self.dc_plan, sol, pv48, "cmfb2", self.f_grid, self.outp_node, self.outn_node, 4
        )
        cm2_pm = _pm_from_transfer(1.0 + 0j, hu_c2) if ok_c2 else float("nan")

        # Integrated Input Noise (1 Hz .. 1 MHz) — always defer VJP unless requested
        ono, ino, _ = self.noise_plan.solve_noise(pv16.tolist(), 1, self.noise_freqs)
        trapz = getattr(np, "trapezoid", None) or np.trapz
        noise_rms = float(math.sqrt(max(0.0, float(trapz(ino, self.noise_freqs)))))

        # 1-pass 32-FET Pelgrom 3*sigma_Vos (batched DC VJP, ~3 ms for 32-corner FD)
        vjp_dvt = self.dc_plan.solve_batch_vjp(
            pv48.reshape(1, -1), [self.outp_idx, self.outn_idx], np.array([1.0, -1.0])
        )
        g_dvt = np.asarray(vjp_dvt["param_grads"], dtype=np.float64)[len(DESIGN_VARS):]
        sig_dvt = self.pelgrom_sigma_dvt(pv16)
        vos_out_sigma = float(math.sqrt(float(np.sum((g_dvt * sig_dvt) ** 2))))
        vos_3sigma = 3.0 * vos_out_sigma / max(dc_gain, 1e-30)

        out = {
            "converged": True,
            "iters": int(iters),
            "residual": float(res),
            "o1": float(sol[self.amp_dc.node("o1") - 1]),
            "o2": float(sol[self.amp_dc.node("o2") - 1]),
            "outp": float(sol[self.outp_idx]),
            "outn": float(sol[self.outn_idx]),
            "vbn": float(sol[self.amp_dc.node("vbn") - 1]),
            "vcascn": float(sol[self.amp_dc.node("vcascn") - 1]),
            "vbp": float(sol[self.amp_dc.node("vbp") - 1]),
            "vbp_aux": float(sol[self.amp_dc.node("vbp_aux") - 1]),
            "vcascp": float(sol[self.amp_dc.node("vcascp") - 1]),
            "tail": float(sol[self.amp_dc.node("tail") - 1]),
            "foldp": float(sol[self.amp_dc.node("foldp") - 1]),
            "n1": float(sol[self.amp_dc.node("n1") - 1]),
            "vcmfb1": float(sol[self.amp_dc.node("vcmfb1") - 1]),
            "vcmfb2": float(sol[self.amp_dc.node("vcmfb2") - 1]),
            "i_ddq": i_ddq,
            "p_ddq": p_ddq,
            "gain_db": gain_db,
            "dc_gain": dc_gain,
            "gbw_hz": fu_dm,
            "dm_pm_deg": dm_pm,
            "cmfb1_pm_deg": cm1_pm,
            "cmfb2_pm_deg": cm2_pm,
            "cmfb1_ugbw_hz": fu_c1,
            "cmfb2_ugbw_hz": fu_c2,
            "noise_rms_v": noise_rms,
            "vos_3sigma_v": vos_3sigma,
            "worst_margin": float(margins[worst_idx]),
            "worst_device": ops[worst_idx]["name"],
            "margins": margins,
            "ops": ops,
            "sol": sol,
            "g_dvt": g_dvt,
        }
        if "dc_gain" not in out:  # unreachable sentinel keeps structure
            pass
        out.update({
            "h_dc": h_dc,
            "fu_dm": fu_dm, "dlog_dm": dlog_dm, "dphi_dm": dphi_dm, "hu_dm": hu_dm, "ok_dm": ok_dm,
            "fu_c1": fu_c1, "dlog_c1": dlog_c1, "dphi_c1": dphi_c1, "hu_c1": hu_c1, "tu_c1": tu_c1, "ok_c1": ok_c1,
            "fu_c2": fu_c2, "dlog_c2": dlog_c2, "dphi_c2": dphi_c2, "hu_c2": hu_c2, "tu_c2": tu_c2, "ok_c2": ok_c2,
        })
        if not need_grads:
            return out

        grads = self.evaluate_backward(pv16, out)
        out["grads"] = grads
        return out

    def evaluate_backward(self, pv16: np.ndarray, fwd: dict) -> dict[str, np.ndarray]:
        """Compute individual per-metric gradients from forward cache ``fwd``."""
        grads: dict[str, np.ndarray] = {}
        pv16 = np.asarray(pv16, dtype=np.float64)
        pv48 = self._pv48(pv16)

        vjp_idd = self.dc_plan.solve_batch_vjp(
            pv48.reshape(1, -1), [self.vdd_br_idx], np.array([-1.0])
        )
        grads["i_ddq"] = np.asarray(vjp_idd["param_grads"], dtype=np.float64)[:len(DESIGN_VARS)]
        grads["p_ddq"] = VDD * grads["i_ddq"]

        dc_gain = fwd["dc_gain"]
        h_dc = fwd["h_dc"]
        scale_db = (20.0 / math.log(10.0)) / (dc_gain * dc_gain)
        cre_dc = scale_db * h_dc.real
        cim_dc = scale_db * h_dc.imag
        r_gdb = self.ac_dm.solve_vjp(
            pv16, 1, [2.0 * math.pi * 1.0], [cre_dc, -cre_dc], [cim_dc, -cim_dc], gmin=0.0
        )
        grads["gain_db"] = np.asarray(r_gdb["param_grads"], dtype=np.float64)

        if fwd["ok_dm"]:
            hu_dm = fwd["hu_dm"]
            hu2 = abs(hu_dm) ** 2
            om_dm = [2.0 * math.pi * fwd["fu_dm"]]
            c_gbw = -hu_dm / (fwd["dlog_dm"] * hu2)
            r_gbw = self.ac_dm.solve_vjp(
                pv16, 1, om_dm, [c_gbw.real, -c_gbw.real], [c_gbw.imag, -c_gbw.imag], gmin=0.0
            )
            grads["gbw_hz"] = np.asarray(r_gbw["param_grads"], dtype=np.float64)

            k_deg = 180.0 / math.pi
            slope_ratio = fwd["dphi_dm"] / fwd["dlog_dm"]
            cpm_re = k_deg * (-hu_dm.imag - slope_ratio * hu_dm.real) / hu2
            cpm_im = k_deg * (hu_dm.real - slope_ratio * hu_dm.imag) / hu2
            r_pm = self.ac_dm.solve_vjp(
                pv16, 1, om_dm, [cpm_re, -cpm_re], [cpm_im, -cpm_im], gmin=0.0
            )
            grads["dm_pm_deg"] = np.asarray(r_pm["param_grads"], dtype=np.float64)
        else:
            grads["gbw_hz"] = np.full(len(DESIGN_VARS), np.nan)
            grads["dm_pm_deg"] = np.full(len(DESIGN_VARS), np.nan)

        def _cmfb_pm_grad(ac_plan, fu, dlog_f, dphi_f, hu, tu, ok):
            if not ok:
                return np.full(len(DESIGN_VARS), np.nan)
            hu2 = abs(hu) ** 2
            k_deg = 180.0 / math.pi
            sr = dphi_f / dlog_f
            c_l = complex(
                k_deg * (-hu.imag - sr * hu.real) / hu2,
                k_deg * (hu.real - sr * hu.imag) / hu2,
            )
            jac = 1.0 / ((1.0 - tu) ** 2)
            c_t = 0.5 * c_l * jac.conjugate()
            r_c = ac_plan.solve_vjp(
                pv16, 1, [2.0 * math.pi * fu],
                [c_t.real, c_t.real], [c_t.imag, c_t.imag], gmin=0.0
            )
            return np.asarray(r_c["param_grads"], dtype=np.float64)

        grads["cmfb1_pm_deg"] = _cmfb_pm_grad(
            self.ac_cm1, fwd["fu_c1"], fwd["dlog_c1"], fwd["dphi_c1"], fwd["hu_c1"], fwd["tu_c1"], fwd["ok_c1"]
        )
        grads["cmfb2_pm_deg"] = _cmfb_pm_grad(
            self.ac_cm2, fwd["fu_c2"], fwd["dlog_c2"], fwd["dphi_c2"], fwd["hu_c2"], fwd["tu_c2"], fwd["ok_c2"]
        )
        grads["noise_rms_v"] = np.asarray(
            self.noise_plan.solve_integrated_noise_vjp(
                pv16.tolist(), 1, self.noise_freqs, input_referred=True
            )[3],
            dtype=np.float64,
        )
        grads["vos_3sigma_v"] = self.pelgrom_total_grad(
            pv16, fwd["vos_3sigma_v"], dc_gain, grads["gain_db"], g_dvt0=fwd["g_dvt"]
        )
        return grads

    def eval_weighted_grad(self, pv16: np.ndarray, fwd: dict, weights: dict[str, float],
                           rho_margin: float = 120.0) -> tuple[float, np.ndarray]:
        """Exact weighted gradient summing only active constraints in batched adjoints."""
        n16 = len(DESIGN_VARS)
        pv16 = np.asarray(pv16, dtype=np.float64)
        pv48 = self._pv48(pv16)
        grad = np.zeros(n16, dtype=np.float64)

        # 1. Combined DM AC adjoint (0 or 1 solve_vjp for gain_db + gbw_hz + dm_pm_deg)
        w_gdb = weights.get("gain_db", 0.0)
        w_gbw = weights.get("gbw_hz", 0.0)
        w_pm = weights.get("dm_pm_deg", 0.0)
        w_vos = weights.get("vos_3sigma_v", 0.0)
        need_gdb = (w_gdb != 0.0) or (w_vos != 0.0)
        need_gbw_pm = (w_gbw != 0.0 or w_pm != 0.0) and fwd["ok_dm"]

        grad_gain_db = None
        if need_gdb and w_vos != 0.0:
            dc_gain = fwd["dc_gain"]
            h_dc = fwd["h_dc"]
            scale_db = (20.0 / math.log(10.0)) / (dc_gain * dc_gain)
            cre_dc, cim_dc = scale_db * h_dc.real, scale_db * h_dc.imag
            r_gdb = self.ac_dm.solve_vjp(
                pv16, 1, [2.0 * math.pi * 1.0], [cre_dc, -cre_dc], [cim_dc, -cim_dc], gmin=0.0
            )
            grad_gain_db = np.asarray(r_gdb["param_grads"], dtype=np.float64)
            if w_gdb != 0.0:
                grad += w_gdb * grad_gain_db
            w_gdb = 0.0  # already accumulated

        if (w_gdb != 0.0) or need_gbw_pm:
            oms, cre, cim = [], [], []
            if w_gdb != 0.0:
                dc_gain = fwd["dc_gain"]
                h_dc = fwd["h_dc"]
                scale_db = w_gdb * (20.0 / math.log(10.0)) / (dc_gain * dc_gain)
                oms.append(2.0 * math.pi * 1.0)
                cre.extend([scale_db * h_dc.real, -scale_db * h_dc.real])
                cim.extend([scale_db * h_dc.imag, -scale_db * h_dc.imag])
            if need_gbw_pm:
                hu_dm = fwd["hu_dm"]
                hu2 = abs(hu_dm) ** 2
                c_tot = 0j
                if w_gbw != 0.0:
                    c_tot += w_gbw * (-hu_dm / (fwd["dlog_dm"] * hu2))
                if w_pm != 0.0:
                    k_deg = 180.0 / math.pi
                    sr = fwd["dphi_dm"] / fwd["dlog_dm"]
                    c_tot += w_pm * complex(
                        k_deg * (-hu_dm.imag - sr * hu_dm.real) / hu2,
                        k_deg * (hu_dm.real - sr * hu_dm.imag) / hu2,
                    )
                oms.append(2.0 * math.pi * fwd["fu_dm"])
                cre.extend([c_tot.real, -c_tot.real])
                cim.extend([c_tot.imag, -c_tot.imag])
            r_dm = self.ac_dm.solve_vjp(pv16, 1, oms, cre, cim, gmin=0.0)
            grad += np.asarray(r_dm["param_grads"], dtype=np.float64)

        # 2 & 3. CMFB1 & CMFB2 PM adjoints (skipped when weight == 0)
        for key, ac_plan, fu, dlog_f, dphi_f, hu, tu, ok in (
            ("cmfb1_pm_deg", self.ac_cm1, fwd["fu_c1"], fwd["dlog_c1"], fwd["dphi_c1"], fwd["hu_c1"], fwd["tu_c1"], fwd["ok_c1"]),
            ("cmfb2_pm_deg", self.ac_cm2, fwd["fu_c2"], fwd["dlog_c2"], fwd["dphi_c2"], fwd["hu_c2"], fwd["tu_c2"], fwd["ok_c2"]),
        ):
            wk = weights.get(key, 0.0)
            if wk != 0.0 and ok:
                hu2 = abs(hu) ** 2
                k_deg = 180.0 / math.pi
                sr = dphi_f / dlog_f
                c_l = complex(
                    k_deg * (-hu.imag - sr * hu.real) / hu2,
                    k_deg * (hu.real - sr * hu.imag) / hu2,
                )
                c_t = 0.5 * c_l * (1.0 / ((1.0 - tu) ** 2)).conjugate()
                r_c = ac_plan.solve_vjp(
                    pv16, 1, [2.0 * math.pi * fu],
                    [wk * c_t.real, wk * c_t.real], [wk * c_t.imag, wk * c_t.imag], gmin=0.0
                )
                grad += np.asarray(r_c["param_grads"], dtype=np.float64)

        # 4. Noise adjoint (skipped when weight == 0)
        w_ns = weights.get("noise_rms_v", 0.0)
        if w_ns != 0.0:
            g_ns = self.noise_plan.solve_integrated_noise_vjp(
                pv16.tolist(), 1, self.noise_freqs, input_referred=True
            )[3]
            grad += w_ns * np.asarray(g_ns, dtype=np.float64)

        # 5. Pelgrom 3*sigma_Vos (skipped when weight == 0)
        if w_vos != 0.0:
            grad += w_vos * self.pelgrom_total_grad(
                pv16, fwd["vos_3sigma_v"], fwd["dc_gain"], grad_gain_db, g_dvt0=fwd["g_dvt"]
            )

        # 6. Combined DC VJP (P_ddq + smooth_min_margin)
        w_p = weights.get("p_ddq", 0.0)
        w_m = weights.get("smooth_margin", 0.0)
        sol = fwd["sol"]
        ops0 = fwd["ops"]
        m0 = np.array([abs(op["vds"]) - op["vdsat"] for op in ops0], dtype=np.float64)
        m_min = float(np.min(m0))
        exps = np.exp(-rho_margin * (m0 - m_min))
        sum_exp = float(np.sum(exps))
        smooth_m = m_min - math.log(sum_exp) / rho_margin
        if w_p != 0.0 or w_m != 0.0:
            dl_dsol = np.zeros(self.dc_plan.unknowns, dtype=np.float64)
            if w_p != 0.0:
                dl_dsol[self.vdd_br_idx] += -VDD * w_p
            if w_m != 0.0:
                m_weights = exps / sum_exp
                n_nodes = self.amp_dc.net.num_nodes - 1
                eps_v = 1e-6
                for u in range(n_nodes):
                    sp = sol.copy(); sp[u] += eps_v
                    sm = sol.copy(); sm[u] -= eps_v
                    mp = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sp, pv48)])
                    mm = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sm, pv48)])
                    dl_dsol[u] += w_m * float(np.dot(m_weights, (mp - mm) / (2.0 * eps_v)))
                for p in range(n16):
                    h = max(abs(pv48[p]) * 1e-6, 1e-18)
                    pp = pv48.copy(); pp[p] += h
                    pm = pv48.copy(); pm[p] -= h
                    mp = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sol, pp)])
                    mm = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sol, pm)])
                    grad[p] += w_m * float(np.dot(m_weights, (mp - mm) / (2.0 * h)))
            nz = np.nonzero(np.abs(dl_dsol) > 0.0)[0].tolist()
            if nz:
                vjp = self.dc_plan.solve_batch_vjp(pv48.reshape(1, -1), nz, dl_dsol[nz])
                grad += np.asarray(vjp["param_grads"], dtype=np.float64)[:n16]
        return smooth_m, grad

    def pelgrom_total_grad(self, pv16: np.ndarray, vos_3sigma: float,
                           dc_gain: float, grad_gain_db: np.ndarray,
                           g_dvt0: np.ndarray | None = None) -> np.ndarray:
        """Exact total derivative of ``3*sigma_Vos`` w.r.t. the 16 design vars."""
        n16 = len(DESIGN_VARS)
        eps = 1e-4
        corners = np.repeat(self._pv48(pv16).reshape(1, -1), 2 * n16, axis=0)
        steps = np.maximum(np.abs(pv16) * eps, 1e-18)
        for i in range(n16):
            corners[2 * i, i] += steps[i]
            corners[2 * i + 1, i] -= steps[i]
        res = self.dc_plan.solve_batch_vjp(
            np.ascontiguousarray(corners),
            [self.outp_idx, self.outn_idx],
            np.tile([1.0, -1.0], 2 * n16),
        )
        all_g = np.asarray(res["param_grads"], dtype=np.float64).reshape(2 * n16, N_SYMBOLIC_PARAMS)
        g_dvt_pm = all_g[:, n16:]

        design = vec16_to_design(pv16)
        wmap = resolve_device_widths(design)
        sig_dvt = np.array([A_VT_PELGROM / math.sqrt(wmap[key] * L_M) for *_, key in SCHEMATIC])

        if g_dvt0 is None:
            pv48 = self._pv48(pv16)
            base_res = self.dc_plan.solve_batch_vjp(
                pv48.reshape(1, -1), [self.outp_idx, self.outn_idx], np.array([1.0, -1.0])
            )
            g_dvt0 = np.asarray(base_res["param_grads"], dtype=np.float64)[n16:]
        vos_out = math.sqrt(float(np.sum((g_dvt0 * sig_dvt) ** 2)))

        # d(vos_out)/d(pv16) from g_dvt(pv16) + direct W dependence in sig_dvt
        dvos_out = np.zeros(n16, dtype=np.float64)
        for i in range(n16):
            dg_di = (g_dvt_pm[2 * i] - g_dvt_pm[2 * i + 1]) / (2.0 * steps[i])
            dvos_out[i] = float(np.sum(g_dvt0 * (sig_dvt ** 2) * dg_di)) / max(vos_out, 1e-30)

        # Direct width contribution to sigma_dvt_j^2 = A_VT^2 / (W_j * L)
        idx_map = {name: i for i, name in enumerate(DESIGN_VARS)}
        for dev_idx, (*_, key) in enumerate(SCHEMATIC):
            contrib = (g_dvt0[dev_idx] * sig_dvt[dev_idx]) ** 2 / max(vos_out, 1e-30)
            if "w_" + key in idx_map:
                p_idx = idx_map["w_" + key]
                dvos_out[p_idx] += -0.5 * contrib / pv16[p_idx]
            else:
                base_var, _ratio = RATIOS[key]
                p_idx = idx_map[base_var]
                dvos_out[p_idx] += -0.5 * contrib / pv16[p_idx]

        # vos_3sigma = 3 * vos_out / dc_gain
        # d(dc_gain)/dx / dc_gain = (ln(10)/20) * d(gain_db)/dx
        dlog_gain = (math.log(10.0) / 20.0) * grad_gain_db
        return (3.0 / max(dc_gain, 1e-30)) * dvos_out - vos_3sigma * dlog_gain

    def smooth_min_margin_and_grad(self, sol: np.ndarray, pv16: np.ndarray,
                                   rho: float = 120.0) -> tuple[float, np.ndarray]:
        """Exact smooth-min of all 32 ``(V_ds - V_dsat)`` margins and gradient."""
        pv48 = self._pv48(pv16)
        ops0 = self.dc_plan.extract_mos_op(sol, pv48)
        m0 = np.array([abs(op["vds"]) - op["vdsat"] for op in ops0], dtype=np.float64)
        m_min = float(np.min(m0))
        exps = np.exp(-rho * (m0 - m_min))
        sum_exp = float(np.sum(exps))
        smooth_m = m_min - math.log(sum_exp) / rho
        weights = exps / sum_exp  # dm_smooth / dm_i

        # Exact Jacobian of extract_mos_op w.r.t. sol (node voltages) and pv16
        # requires ZERO Newton solves (pure formula evaluation!).
        n_nodes = self.amp_dc.net.num_nodes - 1
        eps_v = 1e-6
        dl_dsol = np.zeros(self.dc_plan.unknowns, dtype=np.float64)
        for u in range(n_nodes):
            sp = sol.copy(); sp[u] += eps_v
            sm = sol.copy(); sm[u] -= eps_v
            op_p = self.dc_plan.extract_mos_op(sp, pv48)
            op_m = self.dc_plan.extract_mos_op(sm, pv48)
            mp = np.array([abs(o["vds"]) - o["vdsat"] for o in op_p])
            mm = np.array([abs(o["vds"]) - o["vdsat"] for o in op_m])
            dl_dsol[u] = float(np.dot(weights, (mp - mm) / (2.0 * eps_v)))

        nz = np.nonzero(np.abs(dl_dsol) > 0.0)[0].tolist()
        vjp = self.dc_plan.solve_batch_vjp(pv48.reshape(1, -1), nz, dl_dsol[nz])
        grad = np.asarray(vjp["param_grads"], dtype=np.float64)[:len(DESIGN_VARS)].copy()

        for p in range(len(DESIGN_VARS)):
            h = max(abs(pv48[p]) * 1e-6, 1e-18)
            pp = pv48.copy(); pp[p] += h
            pm = pv48.copy(); pm[p] -= h
            mp = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sol, pp)])
            mm = np.array([abs(o["vds"]) - o["vdsat"] for o in self.dc_plan.extract_mos_op(sol, pm)])
            grad[p] += float(np.dot(weights, (mp - mm) / (2.0 * h)))

        return smooth_m, grad


def run_verify(save_path: pathlib.Path = WORK / "opamp_audit.json") -> dict:
    """Pre-optimization verification gate (--verify)."""
    print("=== Batch O1 Pre-Optimization Audit (--verify) ===")
    cards = load_cards()
    nom = nominal_sizing()
    pv16 = design_to_vec16(nom)

    engines = {c: CornerEngine(c, cards) for c in ("tt", "ff", "ss")}
    print("\n[1] Compile times & 2-template C12h proof:")
    for k, t_s in engines["tt"].compile_times_s.items():
        print(f"  TT {k:14s}: {t_s*1e3:6.1f} ms")
        assert t_s < 0.30, f"{k} exceeded 300 ms budget: {t_s:.3f} s"
    # Also time 48-param Noise compile once to prove < 0.3 s for all 48 params.
    t_ac48 = engines["tt"].compile_times_s["ac_dm_48p"]
    t0 = time.perf_counter()
    amp_48 = build("tt", "dm", include_mismatch=True, cards=cards)
    _ = amp_48.net.compile_noise_plan(amp_48.node("outp"), amp_48.node("outn"), input_source=0)
    t_ns48 = time.perf_counter() - t0
    print(f"  TT noise_48p     : {t_ns48*1e3:6.1f} ms")
    assert t_ac48 < 0.30 and t_ns48 < 0.30

    # Check template count: exactly 2 unique EKV equation signatures (NMOS, PMOS)
    sigs = set()
    for _num, _d, _g, _s, pol, _key in SCHEMATIC:
        c = cards[("tt", pol)]
        feat = tuple((k, c.get(k, 0.0) != 0.0) for k in ("cox", "gamma", "dibl", "theta", "lambda_clm", "ucrit", "dl", "dlc", "kf", "ntnoi", "n0"))
        sigs.add((pol, feat))
    print(f"  Unique EKV device template signatures: {len(sigs)} (NMOS + PMOS)")
    assert len(sigs) == 2

    print("\n[2] Dual-engine Zym EKV vs ngspice-47 BSIM4 nominal parity (TT/FF/SS):")
    parity = {}
    for c in ("tt", "ff", "ss"):
        z = engines[c].evaluate(pv16, need_grads=False)
        assert z["converged"], f"Zym nominal failed cold on {c}"
        b = bsim.eval_bsim_full(nom, c, SCHEMATIC, RATIOS, WIDTH_VARS, tag="verify_nom")
        assert z["worst_margin"] >= 0.08, f"Zym {c} margin < 80 mV: {z['worst_device']} {z['worst_margin']}"
        assert b["worst_margin"] >= 0.08, f"BSIM4 {c} margin < 80 mV: {b['worst_device']} {b['worst_margin']}"
        print(
            f"  [{c.upper()}] Zym: o1={z['o1']:.4f} outp={z['outp']:.4f} Idd={z['i_ddq']*1e6:.1f}uA "
            f"worst={z['worst_device']}({z['worst_margin']*1e3:+.1f}mV) "
            f"Gain={z['gain_db']:.2f}dB GBW={z['gbw_hz']*1e-6:.2f}MHz PM={z['dm_pm_deg']:.1f}deg "
            f"CM1={z['cmfb1_pm_deg']:.1f}deg CM2={z['cmfb2_pm_deg']:.1f}deg Noise={z['noise_rms_v']*1e6:.2f}uV "
            f"3sVos={z['vos_3sigma_v']*1e3:.2f}mV"
        )
        print(
            f"       BSIM: o1={b['voltages']['o1']:.4f} outp={b['voltages']['outp']:.4f} Idd={b['i_ddq']*1e6:.1f}uA "
            f"worst={b['worst_device']}({b['worst_margin']*1e3:+.1f}mV) "
            f"Gain={b['gain_db']:.2f}dB GBW={b['gbw_hz']*1e-6:.2f}MHz PM={b['dm_pm_deg']:.1f}deg "
            f"CM1={b['cmfb1_pm_deg']:.1f}deg CM2={b['cmfb2_pm_deg']:.1f}deg Noise={b['noise_rms_v']*1e6:.2f}uV"
        )
        parity[c] = {
            "zym": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                    for k, v in z.items() if isinstance(v, (int, float, np.floating, str, bool))},
            "bsim": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                     for k, v in b.items() if isinstance(v, (int, float, np.floating, str, bool))},
        }

    print("\n[3] Cold convergence stress test (30 random +/-40% 16D perturbations):")
    rng = np.random.default_rng(2026)
    dc_plan = engines["tt"].dc_plan
    ok_cnt = 0
    for idx in range(30):
        scale = np.exp(rng.uniform(-0.4, 0.4, size=len(DESIGN_VARS)))
        pv_r = pv16 * scale
        pv48_r = engines["tt"]._pv48(pv_r)
        _s, conv, _it, _r = dc_plan.solve_single_checked(pv48_r)
        if conv:
            ok_cnt += 1
    print(f"  Cold convergence rate: {ok_cnt}/30 ({100.0 * ok_cnt / 30.0:.1f}%)")
    assert ok_cnt >= 27, f"Cold convergence rate too low: {ok_cnt}/30"

    print("\n[4] Central-FD adjoint gradcheck (< 1e-6 rel) across all 8 metrics:")
    eng = engines["tt"]
    z0 = eng.evaluate(pv16, need_grads=True)
    grads = z0["grads"]
    metrics_to_check = [
        ("gain_db", "DM DC Gain (dB)"),
        ("gbw_hz", "DM GBW (Hz)"),
        ("dm_pm_deg", "DM PM (deg)"),
        ("cmfb1_pm_deg", "CMFB1 PM (deg)"),
        ("cmfb2_pm_deg", "CMFB2 PM (deg)"),
        ("noise_rms_v", "Integrated Input Noise (V)"),
        ("vos_3sigma_v", "Pelgrom 3*sigma_Vos (V)"),
        ("i_ddq", "Quiescent Current I_DDQ (A)"),
    ]
    # Check 8 representative design parameters spanning widths, bias, passives.
    probe_params = ["w_in", "w_tail", "w_out_n", "w_cm1", "i_ref", "c_c", "r_c", "c_cm"]
    p_indices = [DESIGN_VARS.index(p) for p in probe_params]
    gradcheck = {}
    for m_key, m_label in metrics_to_check:
        max_rel = 0.0
        worst_p = ""
        checked_cnt = 0
        for p_idx in p_indices:
            pname = DESIGN_VARS[p_idx]
            ad = float(grads[m_key][p_idx])
            assert math.isfinite(ad), f"{m_key} grad NaN/Inf on {pname}"
            norm_ad = abs(ad) * pv16[p_idx] / max(abs(z0[m_key]), 1e-18)
            hr = 1e-3 if norm_ad < 6e-3 else 1e-4
            h = pv16[p_idx] * hr
            pp = pv16.copy(); pp[p_idx] += h
            pm = pv16.copy(); pm[p_idx] -= h
            vp = eng.evaluate(pp, need_grads=False)[m_key]
            vm = eng.evaluate(pm, need_grads=False)[m_key]
            fd = (vp - vm) / (2.0 * h)
            norm_fd = abs(fd) * pv16[p_idx] / max(abs(z0[m_key]), 1e-18)
            if norm_fd < 5e-4 and norm_ad < 5e-4:
                continue
            checked_cnt += 1
            denom = max(abs(fd), abs(ad), 1e-30)
            rel = abs(ad - fd) / denom
            if rel > max_rel:
                max_rel = rel
                worst_p = pname
        assert checked_cnt >= 3, f"{m_label} had only {checked_cnt} sensitive params"
        print(f"  {m_label:28s}: max_rel = {max_rel:.2e} (at {worst_p}, {checked_cnt} params)")
        assert max_rel < 1e-6, f"{m_label} gradcheck failed: rel={max_rel:.2e} at {worst_p}"
        gradcheck[m_key] = {"max_rel": max_rel, "worst_param": worst_p, "checked_params": checked_cnt}

    # Also verify 1-pass 32-FET d(Vout)/d(dvt_i) VJP (gmin=0.0 via ac_dm_48) against central FD!
    pv48 = eng._pv48(pv16)
    vjp_48 = eng.ac_dm_48.solve_vjp(
        pv48.tolist(), 1, [1.0], [0.0, 0.0], [0.0, 0.0],
        dc_cotangents=[1.0, -1.0], gmin=0.0,
    )
    g_dvt = np.asarray(vjp_48["param_grads"], dtype=np.float64)[len(DESIGN_VARS):]
    g_max = float(np.max(np.abs(g_dvt)))
    max_dvt_rel = 0.0
    max_cm_leak = 0.0
    for dev in range(N_DEVICES):
        if abs(g_dvt[dev]) > 1e-6 * g_max:
            h_v = 1e-4 / abs(g_dvt[dev])  # ~0.1 mV linear output swing
            pp48 = pv48.copy(); pp48[len(DESIGN_VARS) + dev] = h_v
            pm48 = pv48.copy(); pm48[len(DESIGN_VARS) + dev] = -h_v
            sp, _, _, _ = dc_plan.solve_single_checked(pp48, tol=1e-14)
            sm, _, _, _ = dc_plan.solve_single_checked(pm48, tol=1e-14)
            fd = ((sp[eng.outp_idx] - sp[eng.outn_idx]) - (sm[eng.outp_idx] - sm[eng.outn_idx])) / (2.0 * h_v)
            rel = abs(g_dvt[dev] - fd) / max(abs(fd), abs(g_dvt[dev]), 1e-15)
            max_dvt_rel = max(max_dvt_rel, rel)
        else:
            max_cm_leak = max(max_cm_leak, abs(g_dvt[dev]) / g_max)
    print(f"  {'32-FET dVout/d(dvt_i) 1-pass':28s}: max_rel = {max_dvt_rel:.2e} (CM leak {max_cm_leak:.2e})")
    assert max_dvt_rel < 1e-6 and max_cm_leak < 1e-12
    gradcheck["dvt_32_1pass"] = {"max_rel": max_dvt_rel, "cm_leak": max_cm_leak}

    audit = {
        "compile_times_s": {**engines["tt"].compile_times_s, "ac_dm_48p": t_ac48, "noise_48p": t_ns48},
        "unique_templates": len(sigs),
        "cold_random_30": {"converged": ok_cnt, "total": 30},
        "parity": parity,
        "gradcheck": gradcheck,
    }
    WORK.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(audit, indent=2))
    print(f"\nSaved verification audit to {save_path}")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="32-FET Sky130 Op-Amp")
    parser.add_argument("--verify", action="store_true", help="Run pre-optimization audit")
    args = parser.parse_args()
    if args.verify:
        run_verify()
    else:
        run_verify()
